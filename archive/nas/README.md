# NAS archive of the large data

Traces, TPU predictors, quality logits and model packs are not in git. They were moved to the NAS
(`junkyard/frontier-model/`) in October 2026, and each local copy was deleted only after the NAS reported
the same MD5 (Synology `user.synology.md5` xattr).

| File | What |
|---|---|
| `MANIFEST.md5`, `MANIFEST.sha256` | checksums of every archived file |
| `frontier-model-data.tar.zst.sha256` | SHA-256 of the data archive |
| `copy-log.txt` | the copy job's log: each file copied, verified on the NAS, then deleted locally |

On the NAS:

| File | Contents |
|---|---|
| `frontier-model-data.tar.zst` (27.4 GB) | `traces/` (routing traces, predictor checkpoints and TPU packages), model metadata, quality-comparison logits (`quality-logits/`) |
| `frontier-model-sparse-ggufs.tar` (9.3 GB) | `models/q235b-q2xl-sparse/` and `models/q235b-sparse/`, holes preserved (extract with `tar -xSf`) |
| `models/q235b-q2xl.pack` (+ `.idx`, `.json`, `.gib-sha256`) | Qwen3-235B UD-Q2_K_XL expert pack |
| `models/q235b.pack` (+ `.idx`, `.json`) | Qwen3-235B Q3_K_M expert pack |
| `models/q30b.pack` (+ `.idx`, `.json`) | Qwen3-30B-A3B expert pack |

The GGUFs themselves were not archived: they are on Hugging Face (checksums in `models/q235b-q2xl/hf-sha256.txt`
and `models/q235b/expected.sha256`, which stay local and in the data archive).
