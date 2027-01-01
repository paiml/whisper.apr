# CRUX-WER 0.4.0 Baseline Receipts

Baseline CRUX-WER measurements captured on `main` commit `5045d47d1c3981d1c9c4a7d2ce39f9ba2c5ee087` using `scripts/crux_wer.sh` against the tracked 6-clip manifest [`crux/clips.toml`](../../clips.toml).

All receipts passed `oracle_self_check: "PASS"` (`0.00%` WER on self-comparison) and SHA-256 verification across all 6 tracked clips (`96` reference words total). The installed `whisper-apr` binary (`--features cli,realizar-gpu`, CPU mode) was built at `b8700c86a7ed` (zero Rust code delta through `5045d47d1c39`).

## Summary

| Receipt | Arch | Engine | Model | Pooled WER | `sub` / `del` / `ins` | `jfk` | `silence-5s` | `test-speech-3s` | `test-30s` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [`x86_64-cpu-base.json`](./x86_64-cpu-base.json) | `x86_64` CPU | `whisper-apr` | `base.apr` | **64.58%** | 14 / 48 / 0 | 0.00% | 0.00% | 37.50% | 95.00% |
| [`x86_64-cpu-base.json`](./x86_64-cpu-base.json) | `x86_64` CPU | `whisper.cpp` | `ggml-base.bin` | **68.75%** | 5 / 59 / 2 | 0.00% | 100.00% | 37.50% | 98.33% |
| [`x86_64-cpu-parakeet-tdt-int4.json`](./x86_64-cpu-parakeet-tdt-int4.json) | `x86_64` CPU | `whisper-apr` | `parakeet-tdt-0.6b-v3-int4.apr` | **4.17%** | 1 / 3 / 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| [`aarch64-cpu-base.json`](./aarch64-cpu-base.json) | `aarch64` CPU | `whisper-apr` | `base.apr` | **64.58%** | 14 / 48 / 0 | 0.00% | 0.00% | 37.50% | 95.00% |
| [`aarch64-cpu-parakeet-tdt-int4.json`](./aarch64-cpu-parakeet-tdt-int4.json) | `aarch64` CPU | `whisper-apr` | `parakeet-tdt-0.6b-v3-int4.apr` | **4.17%** | 1 / 3 / 0 | 0.00% | 0.00% | 0.00% | 0.00% |

## Key Findings

- **Like-for-like Whisper `base` parity**: `whisper-apr` (`64.58%`) outperforms `whisper.cpp` (`68.75%`) on the same 6-clip manifest, with `0.00%` WER on both `jfk` and `silence-5s` (where `whisper.cpp` hallucinates a word). Both `base` models under-decode the 20x repeated phrase in `test-30s`.
- **Parakeet TDT 0.6B v3 INT4**: `whisper-apr` reaches `4.17%` pooled WER (`sub=1, del=3, ins=0`) with `0.00%` WER on `test-speech-3s`, `test-30s`, `silence-5s`, and `jfk`.
- **Cross-architecture determinism**: `x86_64` and `aarch64` CPU runs produce identical per-clip `(sub, del, ins, wer_pct)` across all 6 clips for both models.
