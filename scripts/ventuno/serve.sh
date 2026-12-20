#!/bin/sh
# llama-server on the Arduino VENTUNO Q (IQ-8275, 14 GiB RAM, eMMC only), Qwen3-30B-A3B Q4_K_M streamed with estore.
# Best measured config (2026-12-19): 11 GB pool, cache-aware routing (gamma 1), 4 threads on the A78C cores (CPUs 0-3).
# Runs as an ordinary user: udmabuf export fails on this kernel anyway (size_limit_mb 64), and the CPU path doesn't need it.
# Key: $FM_API_KEY, or the file $ROOT/api-key.
ROOT=${FM_ROOT:-$HOME/frontier-model}; cd "$ROOT" || exit 1
KEY=${FM_API_KEY:-$(cat "$ROOT/api-key" 2>/dev/null)}
[ -n "$KEY" ] || { echo "set FM_API_KEY or write $ROOT/api-key" >&2; exit 1; }
exec env FM_ESTORE_STATS=1 FM_ESTORE_PACK=models/q30b.pack FM_ESTORE_POOL_GB=${POOL:-11} FM_CACHE_ROUTE=${CACHE_ROUTE:-1} \
  taskset -c 0-3 build-es/bin/llama-server \
  -m models/sparse/Qwen3-30B-A3B-Q4_K_M.gguf \
  -ot "_exps=CPU" -nr --no-op-offload --no-host -lm mmap -ngl 0 -c ${CTX:-8192} -ub 128 -np 1 -ctk q8_0 -ctv q8_0 -t 4 -tb 4 \
  --host 0.0.0.0 --port ${PORT:-8080} --api-key "$KEY" --alias qwen3-30b-a3b
