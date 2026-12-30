# WAPR-HF-SHOWCASE-001: Public Hugging Face Showcase Release Specification

- **Status**: Draft / Gate-Ready
- **Refs**: `paiml/whisper.apr#250`, `paiml/whisper.apr#91`, `paiml/whisper.apr#248`, `paiml/whisper.apr#249`, `paiml/aprender-lean`
- **Headline**: **The First Kernel-Checked, Zero-Python INT4 Speech Model**
- **Primary Model Repo**: `paiml/parakeet-tdt-0.6b-v3-code-apr` (`CC-BY-4.0`)
- **Public Eval Repo**: `paiml/tech-asr-eval-v1` (`MIT` / `CC-BY-4.0`)
- **Pre-Publish Gate**: `scripts/verify_hf_release_bundle.sh`

---

## 1. Executive Summary & 3-Pillar Architecture

`WAPR-HF-SHOWCASE-001` defines the public release contract, provenance boundary, and automated pre-publish verification bar for PAIML's flagship sovereign speech release on Hugging Face: **the first kernel-checked, zero-Python INT4 speech model**.

The showcase rests on three tightly bound pillars:

| Pillar | Repository / Artifact | Guarantee |
| :--- | :--- | :--- |
| **Pillar 1: Formal Verification** | `paiml/aprender-lean` (`AprenderLeanCore.Speech.*`) | 5 pure core Lean 4 (`v4.38.0-rc2`, `autoImplicit = false`, zero Mathlib, zero `sorry`) modules kernel-checking TDT termination, monotonic DTW optimality, streaming chunk-cursor bounds, LoRA/INT4 byte budgets, and the 4-gate public release policy. |
| **Pillar 2: Zero-Python INT4 Model** | `paiml/parakeet-tdt-0.6b-v3-code-apr` (`int4-qat.apr`) | Single-file `.apr` (`Q4_K` INT4 QAT, `<= 350 MiB`) executed end-to-end in pure Rust (`whisper.apr` + `aprender` + `trueno`) with zero Python runtime, zero PyTorch/ONNX, and full `CC-BY-4.0` + NVIDIA upstream attribution. |
| **Pillar 3: Public Eval & Receipts** | `paiml/tech-asr-eval-v1`, `BLAKE3SUMS.txt`, `CERTIFICATES.json` | Reproducible public technical-speech evaluation suite, cryptographic BLAKE3 artifact receipts, and machine-readable `CERTIFICATES.json` binding the `.apr` binary digest to the Lean 4 proof commit and theorem inventory. |

---

## 2. Pillar 1 — `AprenderLeanCore.Speech.*` Proof Binding (`CERTIFICATES.json`)

Every public release bundle MUST include `CERTIFICATES.json` binding the published `.apr` model digest to the exact upstream `paiml/aprender-lean` commit and Lean toolchain (`leanprover/lean4:v4.38.0-rc2`). All five modules below MUST compile with `0` warnings, `0` `sorry`, and standard Lean axioms only (`propext`, `Quot.sound`, `Classical.choice`):

1. **`AprenderLeanCore.Speech.TdtDecode`** (`WAPR-TDT-001`, `#248`):
   - Proves `tdt_step_frame_le_total`, `tdt_step_frame_mono`, `tdt_blank_strict_progress`, `tdt_step_sym_lt_maxSym`, and `tdt_measure_decreases` using termination measure `(totalFrames - frame) * maxSym + (maxSym - symCount)`.
2. **`AprenderLeanCore.Speech.MonotonicDtw`** (`whisper-align-dtw-v1`, `#236`):
   - Proves `prefixArgmin_earliest`, `dp_le_pathCost`, `backtrack_monotonic`, `backtrack_cost`, `optimalPath_global_min`, `clampedStart_bound`, and `clampedStart_strict_mono`.
3. **`AprenderLeanCore.Speech.ChunkCursor`** (`PV-WAPR-003`):
   - Proves `chunk_never_exceeds_encoder_limit`, `cursor_strictly_advances`, and `cursor_never_overshoots`.
4. **`AprenderLeanCore.Speech.LoraAdapter`** (`WAPR-TDT-002`, `#249`):
   - Composes with `AprenderLeanCore.Quantize` (`AprenderLean.Core.QuantFormat` and `numBlocks`) to prove rank-`r` zero-init identity (`loraRankForward_zero_up_eq_base`), speaker adapter isolation (`loraRankForward_speaker_isolation`), and `Q4_K`/`Q4_0` byte-budget positivity and monotonicity (`loraQuantBytes_q4k_pos`, `loraQuantBytes_q40_pos`, `loraQuantBytes_mono_rank`, `totalModelBytes_mono_rank`).
5. **`AprenderLeanCore.Speech.ReleaseGate`** (`WAPR-HF-SHOWCASE-001`, `#250`):
   - Composes with `AprenderLeanCore.AprCode.AirGapPolicy` (`AprenderLean.Core.AprCode.PV001`) to prove `private_speaker_always_blocked`, `gpl_always_blocked`, `oversized_int4_blocked`, `missing_cert_blocked`, `airgap_telemetry_blocked`, and `clean_public_release_allowed`.

### Required `CERTIFICATES.json` Schema

```json
{
  "spec": "WAPR-HF-SHOWCASE-001",
  "repo": "paiml/parakeet-tdt-0.6b-v3-code-apr",
  "lean_repo": "paiml/aprender-lean",
  "lean_commit": "0123456789abcdef0123456789abcdef01234567",
  "lean_toolchain": "leanprover/lean4:v4.38.0-rc2",
  "model_blake3": "0000000000000000000000000000000000000000000000000000000000000000",
  "theorem_count": 27,
  "sorry_count": 0,
  "telemetry_enabled": false,
  "modules": [
    "AprenderLeanCore.Speech.TdtDecode",
    "AprenderLeanCore.Speech.MonotonicDtw",
    "AprenderLeanCore.Speech.ChunkCursor",
    "AprenderLeanCore.Speech.LoraAdapter",
    "AprenderLeanCore.Speech.ReleaseGate"
  ]
}
```

---

## 3. Pillar 2 — Model Artifact & Attribution (`paiml/parakeet-tdt-0.6b-v3-code-apr`)

- **Upstream Base**: `nvidia/parakeet-tdt-0.6b-v3` (NVIDIA, `CC-BY-4.0`).
- **License**: `CC-BY-4.0` (must be declared in `README.md` YAML frontmatter and body).
- **Mandatory Attribution**: `README.md` MUST explicitly credit **NVIDIA** and link `nvidia/parakeet-tdt-0.6b-v3` under `CC-BY-4.0`, stating that the `.apr` weights are a quantized INT4 QAT conversion executed via pure-Rust `whisper.apr`.
- **Artifact Budget**: `int4-qat.apr` MUST be non-empty (`> 0` bytes) and MUST NOT exceed **350 MiB** (`367,001,600` bytes).
- **Zero-Python Runtime**: Inference requires only the `whisper-apr` Rust binary (or WASM target). No Python interpreter, Conda environment, or C++ runtime wrapper is shipped or required.

---

## 4. Pillar 3 — Public Evaluation Dataset (`paiml/tech-asr-eval-v1`)

- **Scope**: Public technical-speech evaluation clips (software engineering, Rust/ML terminology, CLI commands, and calibrated silence fixtures for hallucination testing).
- **Provenance**: 100% public, permissively licensed (`MIT` / `CC-BY-4.0`) or synthetically generated / explicitly consented public recordings.
- **Reproducibility**: All evaluation numbers cited in the model card MUST be backed by finalized hardware receipts and matching `BLAKE3SUMS.txt` entries. Unresolved placeholders such as `[PENDING_HW_RECEIPT]` are strictly forbidden at publish time.

---

## 5. `Privacy Policy` Public / Private Data Wall

To prevent accidental publication of private speaker recordings or personalized speaker LoRA adapters (`WAPR-TDT-002`):

1. **Hard Classification**: Every dataset and adapter is classified as either `DataOrigin.publicPermissive` or `DataOrigin.privateSpeaker`.
2. **Unconditional Block**: `AprenderLeanCore.Speech.ReleaseGate.private_speaker_always_blocked` proves that `m.origin = .privateSpeaker → allowPublicRelease m = false`.
3. **Mechanical Enforcement**: `scripts/verify_hf_release_bundle.sh` scans all bundle filenames and text/metadata files and halts immediately if any private speaker token (`private_speaker`, `privateSpeaker`, `private_lora`, `speaker_lora`, `speaker_private`, `PRIVATE-SPEAKER`) is detected.
4. **Private Storage Only**: Private speaker adapters stay strictly on local air-gapped storage and are never staged in any Hugging Face upload directory.

---

## 6. The 4-Gate Public Release Bar

A release bundle `<bundle_dir>` is cleared for `huggingface-cli upload` / `apr publish` **if and only if** all four gates pass:

| Gate | Requirement | Formal Proof | Mechanical Check (`verify_hf_release_bundle.sh`) |
| :--- | :--- | :--- | :--- |
| **Gate 1: Data Wall** | Non-empty bundle; zero symlinks; zero `Privacy Policy` private speaker tokens or adapters at any directory depth. | `private_speaker_always_blocked` | Anti-vacuity file count `>= 1` + symlink rejection (`-type l`) + unbounded-depth filename & text/license content scan for private speaker tokens. |
| **Gate 2: License & Attribution** | Permissive license (`CC-BY-4.0` / `MIT` / `Apache-2.0`), zero GPL/copyleft strings, zero Python/ONNX/PyTorch runtime artifacts, explicit YAML frontmatter `license:` plus NVIDIA `nvidia/parakeet-tdt-0.6b-v3` + `CC-BY-4.0` attribution (for `model` bundles). | `gpl_always_blocked` | Rejects GPL/AGPL/LGPL strings (including `LICENSE*`/`NOTICE*`/`COPYING*`) and `*.py`/`requirements*.txt`/`*.onnx`/`*.pt`/`*.pth`/`*.whl`; validates `README.md` YAML frontmatter `license:` and `model` vs `eval` attribution. |
| **Gate 3: Size & Receipts** | For `model` bundles: `int4-qat.apr` exists, `0 < size <= 350 MiB` (`367001600` bytes). For all bundles: `BLAKE3SUMS.txt` valid 64-hex format listing required artifacts (verified via `b3sum` when available); zero `[PENDING_HW_RECEIPT]` markers. | `oversized_int4_blocked` | Exact byte-size check + `BLAKE3SUMS.txt` schema/entry/`b3sum --check` validation + unbounded-depth pending-marker grep. |
| **Gate 4: Proof Cert & Air-Gap** | `CERTIFICATES.json` present, binds required provenance fields (`spec`, `repo`, `lean_repo`, `lean_commit`, `lean_toolchain`, `model_blake3`, `theorem_count`), all 5 exact quoted `AprenderLeanCore.Speech.*` modules, exact integer `"sorry_count": 0`, `"telemetry_enabled": false`. | `missing_cert_blocked`, `airgap_telemetry_blocked`, `clean_public_release_allowed` | Validates `CERTIFICATES.json` required fields, exact quoted module bindings, unique integer zero-sorry assertion, and unique zero-telemetry assertion. |

---

## 7. Pre-Publish Verification Protocol

Before pushing any artifact to `paiml/parakeet-tdt-0.6b-v3-code-apr` (`--bundle-type model`, default) or `paiml/tech-asr-eval-v1` (`--bundle-type eval`), run both the verifier's own self-test and the bundle check:

```bash
scripts/verify_hf_release_bundle.sh --self-test
scripts/verify_hf_release_bundle.sh --bundle-type model /path/to/staged-model-bundle
scripts/verify_hf_release_bundle.sh --bundle-type eval /path/to/staged-eval-bundle
```

All commands MUST exit `0`. Any non-zero exit code halts publication immediately (Jidoka stop-the-line).
