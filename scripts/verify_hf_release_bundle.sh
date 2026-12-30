#!/usr/bin/env bash
# WAPR-HF-SHOWCASE-001 Pre-Publish Release Bundle Verifier (Refs #250, #91)
# Pure POSIX/bash + coreutils (zero Python). Enforces the 4-Gate Release Bar
# matching AprenderLeanCore.Speech.ReleaseGate.
#
# Usage:
#   scripts/verify_hf_release_bundle.sh --self-test
#   scripts/verify_hf_release_bundle.sh [--bundle-type model|eval] <bundle_dir>

set -euo pipefail

readonly MAX_INT4_BYTES=367001600 # 350 MiB = 350 * 1024 * 1024
SELF_TEST_TMP_ROOT=""

usage() {
  printf 'Usage: %s [--self-test | [--bundle-type model|eval] <bundle_dir>]\n' "$0" >&2
}

cleanup_self_test_tmp() {
  if [[ -n "${SELF_TEST_TMP_ROOT:-}" && "${SELF_TEST_TMP_ROOT}" != "/" && -d "${SELF_TEST_TMP_ROOT}" ]]; then
    rm -rf -- "${SELF_TEST_TMP_ROOT:?}"
  fi
}

fail_gate() {
  local gate="$1"
  local msg="$2"
  printf 'FAIL [%s]: %s\n' "$gate" "$msg" >&2
  return 1
}

file_size_bytes() {
  local path="$1"
  if stat -c '%s' -- "$path" >/dev/null 2>&1; then
    stat -c '%s' -- "$path"
  else
    wc -c < "$path" | tr -d '[:space:]'
  fi
}

is_scannable_text_file() {
  local base="${1##*/}"
  local lower="${base,,}"
  case "$lower" in
    license*|notice*|copying*|\
    *.md|*.txt|*.json|*.yaml|*.yml|*.toml|*.csv|*.tsv|\
    *.sh|*.js|*.ts|*.html|*.rs|*.lean)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

has_frontmatter_license() {
  local readme_path="$1"
  awk '
    NR == 1 {
      if ($0 != "---") { exit }
      in_fm = 1
      next
    }
    in_fm && $0 == "---" {
      closed = 1
      in_fm = 0
      exit
    }
    in_fm && $0 ~ /^license:[[:space:]]*[^[:space:]]+/ {
      found = 1
    }
    END {
      if (closed && found) exit 0
      exit 1
    }
  ' "$readme_path"
}

verify_bundle() {
  local bundle_dir="$1"
  local bundle_type="${2:-model}"
  local errors=0

  case "$bundle_type" in
    model|eval) ;;
    *)
      fail_gate "CLI" "invalid bundle type: ${bundle_type} (expected model or eval)" || true
      return 2
      ;;
  esac

  if [[ ! -d "$bundle_dir" ]]; then
    fail_gate "ANTI-VACUITY" "bundle directory does not exist: ${bundle_dir}" || true
    return 1
  fi

  # Gate 1: Reject any symlink anywhere inside bundle_dir (refuse-rather-than-guess).
  local sym
  while IFS= read -r -d '' sym; do
    fail_gate "GATE-1-SYMLINK" "symlink prohibited in release bundle: ${sym#./}" || true
    errors=$((errors + 1))
  done < <(cd -- "$bundle_dir" && find . -type l -print0)

  # Unbounded single-pass walk: Anti-vacuity, Gate 1 Data Wall, Gate 2 License/Runtime, Gate 3 Pending Receipts.
  local file_count=0
  local rel full base lower
  local private_pattern='private_speaker|privateSpeaker|private_lora|speaker_lora|speaker_private|PRIVATE-SPEAKER'
  local gpl_pattern='GPLv2|GPLv3|GPL v2|GPL v3|GPL-2|GPL-3|GNU General Public License|GNU Lesser General Public License|GNU Affero|AGPL|LGPL'

  while IFS= read -r -d '' rel; do
    rel="${rel#./}"
    file_count=$((file_count + 1))
    full="${bundle_dir}/${rel}"
    base="${rel##*/}"
    lower="${base,,}"

    if grep -Eiq -e "$private_pattern" <<< "$rel"; then
      fail_gate "GATE-1-DATA-WALL" "private speaker filename detected: ${rel}" || true
      errors=$((errors + 1))
    fi

    case "$lower" in
      *.py|requirements*.txt|*.onnx|*.pt|*.pth|*.whl)
        fail_gate "GATE-2-RUNTIME" "prohibited runtime artifact in bundle: ${rel}" || true
        errors=$((errors + 1))
        ;;
      *) ;;
    esac

    if is_scannable_text_file "$base"; then
      if grep -Eiq -e "$private_pattern" -- "$full"; then
        fail_gate "GATE-1-DATA-WALL" "private speaker token leak in ${rel}" || true
        errors=$((errors + 1))
      fi
      if grep -Eiq -e "$gpl_pattern" -- "$full"; then
        fail_gate "GATE-2-LICENSE" "prohibited GPL/copyleft license string in ${rel}" || true
        errors=$((errors + 1))
      fi
      if grep -Fq -e "[PENDING_HW_RECEIPT]" -- "$full"; then
        fail_gate "GATE-3-RECEIPT" "unresolved [PENDING_HW_RECEIPT] marker in ${rel}" || true
        errors=$((errors + 1))
      fi
    fi
  done < <(cd -- "$bundle_dir" && find . -type f -print0)

  if [[ "$file_count" -eq 0 ]]; then
    fail_gate "ANTI-VACUITY" "bundle directory contains 0 files: ${bundle_dir}" || true
    return 1
  fi

  local readme_path="${bundle_dir}/README.md"
  if [[ ! -f "$readme_path" ]]; then
    fail_gate "GATE-2-ATTRIBUTION" "missing README.md in ${bundle_dir}" || true
    errors=$((errors + 1))
  else
    if ! has_frontmatter_license "$readme_path"; then
      fail_gate "GATE-2-ATTRIBUTION" "README.md missing YAML frontmatter license declaration" || true
      errors=$((errors + 1))
    fi
    if [[ "$bundle_type" == "model" ]]; then
      if ! grep -Fq -e "CC-BY-4.0" -- "$readme_path"; then
        fail_gate "GATE-2-ATTRIBUTION" "README.md missing CC-BY-4.0 license declaration" || true
        errors=$((errors + 1))
      fi
      if ! grep -Eiq -e "NVIDIA" -- "$readme_path"; then
        fail_gate "GATE-2-ATTRIBUTION" "README.md missing mandatory NVIDIA upstream attribution" || true
        errors=$((errors + 1))
      fi
      if ! grep -Fq -e "nvidia/parakeet-tdt-0.6b-v3" -- "$readme_path"; then
        fail_gate "GATE-2-ATTRIBUTION" "README.md missing nvidia/parakeet-tdt-0.6b-v3 upstream attribution" || true
        errors=$((errors + 1))
      fi
    else
      if ! grep -Eiq -e "MIT|CC-BY-4.0|Apache-2\.0" -- "$readme_path"; then
        fail_gate "GATE-2-ATTRIBUTION" "eval README.md missing permissive license declaration" || true
        errors=$((errors + 1))
      fi
    fi
  fi

  # Gate 3: INT4 Artifact Size Budget (<= 350 MiB, model bundles only) & BLAKE3SUMS.txt
  if [[ "$bundle_type" == "model" ]]; then
    local model_path="${bundle_dir}/int4-qat.apr"
    if [[ ! -f "$model_path" ]]; then
      fail_gate "GATE-3-INT4-SIZE" "missing int4-qat.apr in ${bundle_dir}" || true
      errors=$((errors + 1))
    else
      local model_bytes
      model_bytes="$(file_size_bytes "$model_path")"
      if [[ "$model_bytes" -le 0 ]]; then
        fail_gate "GATE-3-INT4-SIZE" "int4-qat.apr is empty (0 bytes)" || true
        errors=$((errors + 1))
      elif [[ "$model_bytes" -gt "$MAX_INT4_BYTES" ]]; then
        fail_gate "GATE-3-INT4-SIZE" "int4-qat.apr exceeds 350 MiB budget (${model_bytes} > ${MAX_INT4_BYTES})" || true
        errors=$((errors + 1))
      fi
    fi
  fi

  local sums_path="${bundle_dir}/BLAKE3SUMS.txt"
  if [[ ! -s "$sums_path" ]]; then
    fail_gate "GATE-3-BLAKE3" "missing or empty BLAKE3SUMS.txt in ${bundle_dir}" || true
    errors=$((errors + 1))
  fi

  # Gate 4: Lean Proof Certificate & Air-Gap Telemetry Gate
  local cert_path="${bundle_dir}/CERTIFICATES.json"
  if [[ ! -s "$cert_path" ]]; then
    fail_gate "GATE-4-CERT" "missing or empty CERTIFICATES.json in ${bundle_dir}" || true
    errors=$((errors + 1))
  else
    local mod
    for mod in \
      "AprenderLeanCore.Speech.TdtDecode" \
      "AprenderLeanCore.Speech.MonotonicDtw" \
      "AprenderLeanCore.Speech.ChunkCursor" \
      "AprenderLeanCore.Speech.LoraAdapter" \
      "AprenderLeanCore.Speech.ReleaseGate"; do
      if ! grep -Fq "$mod" "$cert_path"; then
        fail_gate "GATE-4-CERT" "CERTIFICATES.json missing required Lean module ${mod}" || true
        errors=$((errors + 1))
      fi
    done

    if ! grep -Eq '"sorry_count"[[:space:]]*:[[:space:]]*0([^0-9]|$)' "$cert_path"; then
      fail_gate "GATE-4-CERT" "CERTIFICATES.json must assert \"sorry_count\": 0" || true
      errors=$((errors + 1))
    fi

    if grep -Eq '"telemetry_enabled"[[:space:]]*:[[:space:]]*true' "$cert_path" \
      || ! grep -Eq '"telemetry_enabled"[[:space:]]*:[[:space:]]*false' "$cert_path"; then
      fail_gate "GATE-4-AIRGAP" "CERTIFICATES.json must assert \"telemetry_enabled\": false" || true
      errors=$((errors + 1))
    fi
  fi

  if [[ "$errors" -gt 0 ]]; then
    return 1
  fi

  printf 'PASS: %s cleared all 4 WAPR-HF-SHOWCASE-001 release gates (%s files checked)\n' \
    "$bundle_dir" "$file_count"
  return 0
}

make_valid_bundle() {
  local dir="$1"
  mkdir -p "$dir"

  cat > "${dir}/README.md" <<'EOF'
---
license: cc-by-4.0
base_model: nvidia/parakeet-tdt-0.6b-v3
datasets:
  - paiml/tech-asr-eval-v1
---

# paiml/parakeet-tdt-0.6b-v3-code-apr

The First Kernel-Checked, Zero-Python INT4 Speech Model.

- License: CC-BY-4.0
- Upstream Attribution: Derived from NVIDIA `nvidia/parakeet-tdt-0.6b-v3` (CC-BY-4.0).
- Evaluation Suite: `paiml/tech-asr-eval-v1` (public permissive).
EOF

  truncate -s 4096 "${dir}/int4-qat.apr"

  cat > "${dir}/BLAKE3SUMS.txt" <<'EOF'
0000000000000000000000000000000000000000000000000000000000000001  int4-qat.apr
0000000000000000000000000000000000000000000000000000000000000002  CERTIFICATES.json
0000000000000000000000000000000000000000000000000000000000000003  README.md
EOF

  cat > "${dir}/CERTIFICATES.json" <<'EOF'
{
  "spec": "WAPR-HF-SHOWCASE-001",
  "repo": "paiml/parakeet-tdt-0.6b-v3-code-apr",
  "lean_repo": "paiml/aprender-lean",
  "lean_toolchain": "leanprover/lean4:v4.38.0-rc2",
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
EOF
}

assert_must_fail() {
  local label="$1"
  local dir="$2"
  if verify_bundle "$dir" >/dev/null 2>&1; then
    printf 'SELF-TEST FAIL: negative case "%s" unexpectedly PASSED\n' "$label" >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected failure): %s\n' "$label"
  return 0
}

run_self_test() {
  SELF_TEST_TMP_ROOT="$(mktemp -d)"
  if [[ -z "$SELF_TEST_TMP_ROOT" || "$SELF_TEST_TMP_ROOT" == "/" || ! -d "$SELF_TEST_TMP_ROOT" ]]; then
    printf 'SELF-TEST FAIL: mktemp -d produced invalid path\n' >&2
    return 1
  fi
  trap cleanup_self_test_tmp EXIT

  local tmp_root="$SELF_TEST_TMP_ROOT"

  # Positive case: known-good bundle MUST pass.
  local good_dir="${tmp_root}/good"
  make_valid_bundle "$good_dir"
  if ! verify_bundle "$good_dir" >/dev/null; then
    printf 'SELF-TEST FAIL: known-good bundle failed verification\n' >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected success): known-good bundle\n'

  # Negative 1: empty dir (anti-vacuity).
  local bad_empty="${tmp_root}/bad-empty"
  mkdir -p "$bad_empty"
  assert_must_fail "1-empty-dir-anti-vacuity" "$bad_empty"

  # Negative 2: private speaker token leak (Privacy Policy).
  local bad_private="${tmp_root}/bad-private"
  make_valid_bundle "$bad_private"
  printf '\nadapter: private_lora_v1\n' >> "${bad_private}/README.md"
  assert_must_fail "2-private-speaker-token-leak" "$bad_private"

  # Negative 3: GPL license string.
  local bad_gpl="${tmp_root}/bad-gpl"
  make_valid_bundle "$bad_gpl"
  printf '\nLicensed under GPL-3.0\n' >> "${bad_gpl}/README.md"
  assert_must_fail "3-gpl-license-string" "$bad_gpl"

  # Negative 4: int4-qat.apr > 350 MiB (sparse 367001601 bytes).
  local bad_oversized="${tmp_root}/bad-oversized"
  make_valid_bundle "$bad_oversized"
  truncate -s 367001601 "${bad_oversized}/int4-qat.apr"
  assert_must_fail "4-oversized-int4-gt-350mib" "$bad_oversized"

  # Negative 5: missing CC-BY-4.0 / NVIDIA attribution.
  local bad_attr="${tmp_root}/bad-missing-attribution"
  make_valid_bundle "$bad_attr"
  printf '# Model Card\nNo license or upstream credit.\n' > "${bad_attr}/README.md"
  assert_must_fail "5-missing-cc-by-4-nvidia-attribution" "$bad_attr"

  # Negative 6: missing CERTIFICATES.json / BLAKE3SUMS.txt.
  local bad_missing_cert="${tmp_root}/bad-missing-receipts"
  make_valid_bundle "$bad_missing_cert"
  rm -f "${bad_missing_cert}/CERTIFICATES.json" "${bad_missing_cert}/BLAKE3SUMS.txt"
  assert_must_fail "6-missing-certificates-and-blake3sums" "$bad_missing_cert"

  # Negative 7: unresolved [PENDING_HW_RECEIPT] marker.
  local bad_pending="${tmp_root}/bad-pending-marker"
  make_valid_bundle "$bad_pending"
  printf '\nWER: [PENDING_HW_RECEIPT]\n' >> "${bad_pending}/README.md"
  assert_must_fail "7-unresolved-pending-hw-receipt" "$bad_pending"

  cleanup_self_test_tmp
  SELF_TEST_TMP_ROOT=""
  trap - EXIT
  printf 'SELF-TEST COMPLETE: 1 positive + 7 negative assertions passed\n'
  return 0
}

main() {
  local bundle_type="model"
  local bundle_dir=""
  local self_test=0

  if [[ "$#" -eq 0 ]]; then
    usage
    return 2
  fi

  while [[ "$#" -gt 0 ]]; do
    case "$1" in
      --self-test)
        self_test=1
        shift
        ;;
      --bundle-type)
        if [[ "$#" -lt 2 ]]; then
          printf 'FAIL [CLI]: --bundle-type requires a value (model|eval)\n' >&2
          usage
          return 2
        fi
        bundle_type="$2"
        shift 2
        ;;
      --bundle-type=*)
        bundle_type="${1#*=}"
        shift
        ;;
      -h|--help)
        usage
        return 0
        ;;
      --)
        shift
        if [[ "$#" -gt 0 ]]; then
          bundle_dir="$1"
          shift
        fi
        ;;
      -*)
        printf 'FAIL [CLI]: unknown option: %s\n' "$1" >&2
        usage
        return 2
        ;;
      *)
        if [[ -n "$bundle_dir" ]]; then
          printf 'FAIL [CLI]: unexpected extra argument: %s\n' "$1" >&2
          usage
          return 2
        fi
        bundle_dir="$1"
        shift
        ;;
    esac
  done

  if [[ "$self_test" -eq 1 ]]; then
    if [[ -n "$bundle_dir" ]]; then
      printf 'FAIL [CLI]: --self-test does not accept a bundle directory\n' >&2
      usage
      return 2
    fi
    run_self_test
    return $?
  fi

  if [[ -z "$bundle_dir" ]]; then
    usage
    return 2
  fi

  verify_bundle "$bundle_dir" "$bundle_type"
}

main "$@"
