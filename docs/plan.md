# Plan

Written 2026-09-30. Numbers are cited to the sibling repos; "est." marks
back-of-envelope figures that measurement should replace.

## Scope

This project owns application work only: the frontier-model runtime and tools, and our llama.cpp patches (ggml-vulkan as a Vulkan application). Kernel, Mesa/panvk, finch-compiler and system-image changes belong to their teams; we design around what they expose and file requests.

## Goal

1. One phone: a >100B-parameter Chinese MoE model (Qwen3-235B-A22B), weights
   streamed from UFS, with CPU, GPU and TPU all doing real work, zero-copy.
2. Later: the same runtime across the k3s cluster (41 phones), where a
   remote phone is just another expert store.

## Per-phone budget

| Resource | Value | Source |
|---|---|---|
| DRAM | 12 GB spec, ~10 GB usable (est.; carveouts + ~1.1 GB CMA pools). **Measure MemTotal.** | junkyard-boot-img dts |
| DRAM bandwidth | ~34 GB/s (clpeak, open 33.9 / closed 34.7) | jboot-mainline `gpu-perf-investigation.md` |
| Flash | UFS 3.1, 2.0 GB/s sequential on mainline; random unmeasured | jboot-mainline `mainline-port-audit.md:112` |
| GPU | G710 MC7: fp16, int8 dot (4x8 packed), no coop-matrix, 32 KB shared, ≤4 GiB/buffer, **non-coherent** | mesa `panvk_vX_physical_device.c` |
| GPU speed (Qwen2.5-0.5B Q4_K_M, vs libmali 161.6–162.4 pp512 / 32.0 tg64) | defaults (`exp/wls-offsets`, no knobs, simple_ondemand): pp512 ≈136, tg64 ≈27.6 (84–86%). Full TEMP knob set + GPU pinned 848 MHz + `MESA_SHADER_CACHE_DISABLE=true`: pp512 ≈159–161 (~99%), tg64 ≈38.6–39.3 (**1.2×**) | GPU team, 2026-09-30; phone `/run/usb-evidence/gpuwork/bench.log` (defaults) |
| TPU | int8 only; FC in-width 1024–4096; FC out-width 64/128 refused; ≤~158 graph regs/context; weights baked into executables; ~0.24 ms/dispatch @1066 MHz | tensor-tpu `RESULTS.md`, `research/compiler-re.md` |
| Thermal | fanless; battery present on dev units — stop runs at ~45 °C battery; stock trips untouched | |

Decode is flash-bound: est. ~0.3–0.4 tok/s for Qwen3-235B at Q2–Q3 (~5–6 GB
of expert reads/token at 2 GB/s, before cache hits).

### GPU benchmarking rules (from the GPU team)

* Always report the Mesa branch, knobs, GPU clock and governor with a number.
* Knob set for best results: `PAN_SSBO_ROUND`/`PAN_SSBO_ALIGN64` (64-byte descriptor rounding, decode 28 -> 36.5),
  `PAN_LOAD_MLP` + `PAN_LOAD_HOIST` (decode -> 38.5), `PAN_TASK_INC1_MIN_THREADS=128` (+ `_BALANCE`) (prefill -> 159),
  `PAN_WLS_WRAP` (prefill -> 161). Pin 848 MHz with `set_freq` (userspace governor; writing devfreq min/max deadlocks).
* An intermittent GPU fault ends runs longer than about 25 minutes, possibly linked to frequency switching. Keep GPU runs
  under ~20 min or pinned.
* Gaps that remain with every knob on: pp2048 ~1.09x (Br=8 flash-attention spills), q6_K matmul 1.10-1.17x.
  Qwen3 Q4_K_M experts mix Q4_K and **Q6_K**, so the q6_K gap hits streamed experts directly.
* Streamed-expert pools already give 64-byte aligned address and size, the property the SSBO knob enforces.

## Division of labour

| Unit | Decode | Prefill |
|---|---|---|
| TPU | expert predictor (int8 low-rank nets, weights baked in — the shape finch supports today) → prefetch lookahead | stretch: expert matmuls via weight-patchable executables |
| GPU | attention, KV cache, resident/shared weights | main compute engine |
| CPU | io_uring O_DIRECT reads, router, cache, expert matmuls on arriving weights | assist; keep flash busy |

Qwen3-235B chosen over DeepSeek because hidden = 4096 matches finch's max FC
input width; experts are 4096→1536→4096.

Predictor shape constraint: finch refuses FC output widths 64/128, so no
rank-128 bottleneck and no bare 128-expert head — use rank ≥256 and predict
several layers per head (k × 128 outputs).

## Zero-copy memory

One hugetlb memfd → udmabuf → a single dma-buf seen by all three:

* io_uring O_DIRECT from UFS writes into it (system dma-heap mmap is PFN-map
  and can't be an O_DIRECT target — to verify).
* GPU imports it via `EXT_external_memory_dma_buf` (panvk supports it).
* TPU imports it via PRIME. That is driver work owned by the TPU/kernel team (request it); AOSP
  janeiro already has `EDGETPU_MAP_DMABUF`). TPU IOVA window ~1.75 GiB.

Kernel: `CONFIG_UDMABUF` is now on in the phone's slot-A kernel (kernel team, 2026-09-30). Access to `/dev/udmabuf` (root:kvm) is the image owners' call.

### Coherency (treat the GPU as non-coherent, permanently)

* The GPU is non-coherent in both the mainline and AOSP DTs. Our DT notes say
  the G710 reaches DRAM on a path that bypasses the CCI, and in June,
  coherent mode gave stale/torn reads. Making it coherent is **not** in the plan.
* This design needs little from coherency: experts are written by UFS DMA,
  never by the CPU. Refilling a slot needs a GPU L2 invalidate (host→shader
  barrier) before first use. CPU-written data (resident load, KB-sized
  activations) is flushed explicitly.
* TPU coherency is configured (SysReg shareability + `IOMMU_CACHE`, no cache
  maintenance) but has never been tested directly. Until a targeted test passes,
  handoff buffers use `DMA_BUF_IOCTL_SYNC`.

### 64-byte alignment (GPU decode fast path)

Every GPU buffer descriptor must be 64-byte aligned in address and size; a
misaligned descriptor falls onto the slow load path (up to 1.6× slower
decode kernel).
* Expert slots are page-aligned; the relaid model file puts each expert
  bundle on a 4 KiB boundary, with gate/up/down 64-byte-aligned and padded
  (stock GGUF only guarantees 32).
* (GPU team's call, not ours) panvk could report `minStorageBufferOffsetAlignment = 64` (graduate
  `PAN_SSBO_ALIGN64`), and all allocations, imports included, get
  padding for size rounding (`PAN_SSBO_ROUND`).
* Assert on misaligned descriptors in the allocator/import path.

## Phases

0. **Measure on the phone.**
   * MemTotal and free space on /userdata.
   * fio at 1–16 MB blocks, QD 1–32, io_uring O_DIRECT.
   * CPU vs panvk baselines.
   * flash→GPU slot-reuse test, with and without the barrier.
   * TPU coherency test, with the shareability-cleared control.
   * `GPU_COHERENCY_FEATURES` readout.
   * aligned vs misaligned imported-buffer benchmark.
   * battery-temperature logger that stops the run at ~45 °C.
1. Qwen3-30B-A3B baseline (CPU, panvk).
2. Qwen3-235B naive mmap baseline.
3. Expert streaming. 3a: train predictors from router traces. 3b: run them on the TPU.
4. CPU/GPU/TPU pipeline with overlap; stretch: TPU prefill experts.
5. Cluster: fleet to mainline, llama.cpp RPC pipeline first, then a remote expert store.

## Off-phone work (status 2026-09-30; see [results.md](results.md))

1. Router traces + predictor training — `tools/trace`, `tools/predictor`. **Done** for Qwen3-30B-A3B.
2. Cache simulator — `tools/sim`. **Done.**
3. GGUF relayout tool (4 KiB bundles, 64 B sub-alignment) — `tools/relayout`. **Done**, verified.
4. Streaming runtime in llama.cpp — `runtime/`, the llama.cpp fork (third_party/llama.cpp). **CPU path done** (bitwise-identical output); Vulkan import and cgroup phone emulation still to do. Emulate the phone with a ~10 GB memory
   cgroup and 2 GB/s io.max on NVMe; test zero-copy on the Intel iGPU
   (UMA, but coherent, so it can't reproduce the Mali coherency problems).
5. Phase-0 test kit — `phase0/`. **Scripts done** (guard, sysinfo, fio, baseline bench); aarch64 cross-build and coherency/alignment tests still to do.
6. Driver-side needs (owned by the kernel, GPU and TPU teams; we only request them): accel PRIME import + mmap, `/dev/udmabuf` access, panvk alignment defaults.

## Far future: architectures that would suit phones (parked 2026-10-06)

Not pursued now (needs training); kept as a record of what tonight's measurements point to:

* **Pre-gated, locality-trained routing:** routers that decide a layer ahead and are trained to reuse experts
  across neighbouring tokens. Post-hoc cache-aware routing already gave +33% decode on an untrained model.
  A small MoE trained with and without a locality penalty would test it.
* **Multi-token prediction heads** (DeepSeek-V3 style): trained acceptance (~85-90%) clears the ~75-80%
  break-even our speculative-decoding simulation found, amortising each expert load over 2-3 tokens.
* **Ternary / ~1.6-bit weights trained from scratch:** fewer flash bytes and cheaper CPU math.
* **Shallower, wider models with parallel attention/FFN blocks:** fewer sequential steps and fewer network
  round trips per token in an expert-parallel cluster.
* **Memory layers** (small reads from a large table in flash) instead of 7 MB experts.

Rough ceiling with all of these: ~5-10 tok/s for one user on one phone, 10-20+ on a wired cluster, for a
~200B-class model. Today's 235B: 0.67 tok/s on one Fold, ~3-5 tok/s estimated for a wired cluster.

## Watch list: TurboQuant KV-cache compression (noted 2026-11-04)

[TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
(Google Research, ICLR 2026): training-free vector quantization (random rotation, PolarQuant on coordinate
pairs, a 1-bit QJL correction for the residual). Reported: 3-bit KV cache with no measurable accuracy loss on
LongBench / needle-in-a-haystack (Gemma, Mistral, Llama-3.1-8B), >= 6x less KV memory, up to 8x faster
attention logits on H100. It compresses the KV cache and search embeddings, not weights.

* **Today: negligible.** Qwen3-235B's KV is ~96 KB/token at q8_0 (4 KV heads x 128 x 94 layers), ~200 MB at
  our 2048-token server context; 3 bits frees ~120 MB, 1-2% more expert pool. Attention is a small share of
  decode time at this context.
* **Matters for long context.** At 32k tokens the q8_0 KV is ~3 GB (half the expert pool); at 3 bits
  ~1.1 GB. This is what would make long chats or documents, or several concurrent users, fit on one Fold.
  If llama.cpp gains a TurboQuant-style KV type: a config change plus a quality check (not yet checked
  whether it exists).
* **Weights (separate idea, untested).** Rotation-based weight quantization (QuIP#, QuaRot) reaches ~2 bits
  with less loss than Q2_K, i.e. fewer flash bytes per expert. Caveats: decode is now ~60% compute / ~40%
  flash wait, and IQ2-family formats ran 1.4-2.8x slower than Q2_K on the phone CPU. Only worth it with a
  kernel no costlier than Q2_K's.

## Watch list: MatMul-free ternary LM on Loihi 2 (noted 2026-12-20)

UC Santa Cruz (Eshraghian group) MatMul-free LM, first a June 2024 arXiv preprint; now reported running on
Intel Loihi 2 at ~2.5 W for ~100 words/s, ~96% less energy than GPU transformers (the team's own numbers;
press says Nature Computational Science, 2026-12-16, not yet checked against the paper). Weights are ternary
(-1/0/+1), so matmuls become adds; the 2024 preprint also swaps attention for a recurrent token mixer (no KV
cache). The models must be trained this way from scratch, and the 2024 ones were a few billion parameters at most.

* **Today: nothing to apply.** No ternary model exists near Qwen3-235B / Qwen4-35B-A3B quality, and none of
  our platforms has a neuromorphic chip.
* **Why it would suit us:** ~1.6 bits/weight vs ~2.6-3 for UD-Q2_K_XL is ~40% fewer flash bytes per expert,
  and add-only math cuts the compute share of decode (~60%, see above). llama.cpp already has ternary types
  (TQ1_0 / TQ2_0); their speed on the phone CPU is unmeasured (IQ2 formats ran slower than Q2_K).
* **Trigger:** a released ternary (or MatMul-free) MoE with a small active parameter count. Then: pack it with
  estore and compare against Q2_K experts. See the parked "Ternary / ~1.6-bit weights" item above.

## Watch list: Loyal Puli 1.5, a ternary fine-tune of a 30B (noted 2026-12-29)

[Loyal Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) (2026-12-24): Meta's Muse Glimmer 1.5 30B
(27.85B parameters, 52 layers, apparently dense) fine-tuned so the attention and MLP projections are ternary
(25.0B weights, 5.59 GB); K/V and the output head stay 4-bit, embeddings 3-bit. 6.98 GB in all (~2.0 bits per
parameter), 131K context. Loyal's own benchmarks keep 81-99% of the base model's scores (90% on average over 7);
against the 16-bit GGUF, TQ1_G has 99.4% top-1 agreement and mean KL 0.0002.

* **It shows ternary can be reached after training.** A fine-tune, not training from scratch, kept ~90% of a
  30B's quality. That brings the parked "ternary weights" item closer for MoEs too (no ternary MoE released yet).
* **A poor fit for estore as it is.** Dense, so every token reads the whole 7 GB: it fits in the Fold's RAM
  with no streaming, but at roughly 2-4 tok/s by bandwidth (estimate, not measured), against ~1.5 GB per token
  for Qwen3-30B-A3B at Q4.
* **Runtime:** the ternary GGUF (TQ1_G, 7.6 GB) needs Loyal's patch on llama.cpp b13449, with CPU and Metal
  kernels only: no Vulkan, no ARM or phone numbers published (x86 32 cores: 10 tok/s; M5 Max: 40.7 tok/s).
  The Q4_K_M-Q8_0 GGUFs need a llama.cpp with `muse-glimmer` support (added 2026-08).
* **Licence:** Loyal's changes are under the "No Anthropic License v1.0" (base model Apache 2.0): Anthropic may
  not use it, nobody may use it or its outputs to train, evaluate or improve Claude, and serving it requires the
  line "Powered by Loyal Puli 1.5 by Loyal". Fine for lab use; keep its outputs out of anything that rates Claude.
* **Worth a test if wanted:** TQ1_G CPU speed on the Fold against Qwen3-30B-A3B; port the patch to our fork first.
