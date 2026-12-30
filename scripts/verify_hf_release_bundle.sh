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
  ' < "$readme_path"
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
      if ! grep -Eiq -e '(^|[^[:alnum:]_-])(MIT|CC-BY-4\.0|Apache-2\.0)([^[:alnum:]_-]|$)' -- "$readme_path"; then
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
  else
    local sum_line sum_target sum_non_empty=0 sum_bad_fmt=0
    local sum_has_readme=0 sum_has_cert=0 sum_has_model=0
    while IFS= read -r sum_line || [[ -n "$sum_line" ]]; do
      [[ -z "$sum_line" ]] && continue
      sum_non_empty=$((sum_non_empty + 1))
      if ! grep -Eq -e '^[0-9a-f]{64}  .+' <<< "$sum_line"; then
        fail_gate "GATE-3-BLAKE3" "malformed BLAKE3SUMS.txt line: ${sum_line}" || true
        sum_bad_fmt=1
        errors=$((errors + 1))
        continue
      fi
      sum_target="${sum_line#*  }"
      sum_target="${sum_target#./}"
      case "$sum_target" in
        README.md) sum_has_readme=1 ;;
        CERTIFICATES.json) sum_has_cert=1 ;;
        int4-qat.apr) sum_has_model=1 ;;
        *) ;;
      esac
    done < "$sums_path"

    if [[ "$sum_non_empty" -eq 0 ]]; then
      fail_gate "GATE-3-BLAKE3" "BLAKE3SUMS.txt contains no checksum entries" || true
      errors=$((errors + 1))
    fi
    if [[ "$sum_has_readme" -eq 0 ]]; then
      fail_gate "GATE-3-BLAKE3" "BLAKE3SUMS.txt missing required README.md entry" || true
      errors=$((errors + 1))
    fi
    if [[ "$sum_has_cert" -eq 0 ]]; then
      fail_gate "GATE-3-BLAKE3" "BLAKE3SUMS.txt missing required CERTIFICATES.json entry" || true
      errors=$((errors + 1))
    fi
    if [[ "$bundle_type" == "model" && "$sum_has_model" -eq 0 ]]; then
      fail_gate "GATE-3-BLAKE3" "BLAKE3SUMS.txt missing required int4-qat.apr entry" || true
      errors=$((errors + 1))
    fi
    if [[ "$sum_bad_fmt" -eq 0 ]] && command -v b3sum >/dev/null 2>&1; then
      if ! (cd -- "$bundle_dir" && b3sum --check BLAKE3SUMS.txt >/dev/null 2>&1); then
        fail_gate "GATE-3-BLAKE3" "b3sum digest verification failed for BLAKE3SUMS.txt" || true
        errors=$((errors + 1))
      fi
    fi
  fi

  # Gate 4: Lean Proof Certificate & Air-Gap Telemetry Gate
  local cert_path="${bundle_dir}/CERTIFICATES.json"
  if [[ ! -s "$cert_path" ]]; then
    fail_gate "GATE-4-CERT" "missing or empty CERTIFICATES.json in ${bundle_dir}" || true
    errors=$((errors + 1))
  else
    local req_field
    for req_field in spec repo lean_repo lean_toolchain; do
      if ! grep -Eq -e "\"${req_field}\"[[:space:]]*:[[:space:]]*\"[^\"]+\"" -- "$cert_path"; then
        fail_gate "GATE-4-CERT" "CERTIFICATES.json missing required string field \"${req_field}\"" || true
        errors=$((errors + 1))
      fi
    done

    if ! grep -Eq -e '"lean_commit"[[:space:]]*:[[:space:]]*"[0-9a-fA-F]{7,40}"' -- "$cert_path"; then
      fail_gate "GATE-4-CERT" "CERTIFICATES.json missing valid \"lean_commit\" hex SHA" || true
      errors=$((errors + 1))
    fi

    if [[ "$bundle_type" == "model" ]]; then
      if ! grep -Eq -e '"model_blake3"[[:space:]]*:[[:space:]]*"[0-9a-f]{64}"' -- "$cert_path"; then
        fail_gate "GATE-4-CERT" "CERTIFICATES.json missing 64-hex \"model_blake3\" digest" || true
        errors=$((errors + 1))
      fi
    elif ! grep -Eq -e '"model_blake3"[[:space:]]*:[[:space:]]*"[^"]+"' -- "$cert_path"; then
      fail_gate "GATE-4-CERT" "CERTIFICATES.json missing \"model_blake3\" field" || true
      errors=$((errors + 1))
    fi

    if ! grep -Eq -e '"theorem_count"[[:space:]]*:[[:space:]]*[1-9][0-9]*([[:space:]]*([^0-9.a-zA-Z_]|$))' -- "$cert_path"; then
      fail_gate "GATE-4-CERT" "CERTIFICATES.json missing positive integer \"theorem_count\"" || true
      errors=$((errors + 1))
    fi

    local mod
    for mod in \
      "AprenderLeanCore.Speech.TdtDecode" \
      "AprenderLeanCore.Speech.MonotonicDtw" \
      "AprenderLeanCore.Speech.ChunkCursor" \
      "AprenderLeanCore.Speech.LoraAdapter" \
      "AprenderLeanCore.Speech.ReleaseGate"; do
      if ! grep -Fq -e "\"${mod}\"" -- "$cert_path"; then
        fail_gate "GATE-4-CERT" "CERTIFICATES.json missing exact quoted Lean module \"${mod}\"" || true
        errors=$((errors + 1))
      fi
    done

    local sorry_key_count
    sorry_key_count="$(awk '{ c += gsub(/"sorry_count"[[:space:]]*:/, "&") } END { print c + 0 }' < "$cert_path")"
    if [[ "$sorry_key_count" -ne 1 ]] \
      || ! grep -Eq -e '"sorry_count"[[:space:]]*:[[:space:]]*0([[:space:]]*([^0-9.a-zA-Z_]|$))' -- "$cert_path"; then
      fail_gate "GATE-4-CERT" "CERTIFICATES.json must assert unique integer \"sorry_count\": 0" || true
      errors=$((errors + 1))
    fi

    local telemetry_key_count
    telemetry_key_count="$(awk '{ c += gsub(/"telemetry_enabled"[[:space:]]*:/, "&") } END { print c + 0 }' < "$cert_path")"
    if [[ "$telemetry_key_count" -ne 1 ]] \
      || grep -Eq -e '"telemetry_enabled"[[:space:]]*:[[:space:]]*true' -- "$cert_path" \
      || ! grep -Eq -e '"telemetry_enabled"[[:space:]]*:[[:space:]]*false([[:space:]]*([^0-9a-zA-Z_]|$))' -- "$cert_path"; then
      fail_gate "GATE-4-AIRGAP" "CERTIFICATES.json must assert unique \"telemetry_enabled\": false" || true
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

write_blake3sums() {
  local dir="$1"
  local btype="${2:-model}"
  if command -v b3sum >/dev/null 2>&1; then
    if [[ "$btype" == "model" ]]; then
      (cd -- "$dir" && b3sum int4-qat.apr CERTIFICATES.json README.md > BLAKE3SUMS.txt)
    else
      (cd -- "$dir" && b3sum CERTIFICATES.json README.md > BLAKE3SUMS.txt)
    fi
  else
    if [[ "$btype" == "model" ]]; then
      cat > "${dir}/BLAKE3SUMS.txt" <<'EOF'
0000000000000000000000000000000000000000000000000000000000000001  int4-qat.apr
0000000000000000000000000000000000000000000000000000000000000002  CERTIFICATES.json
0000000000000000000000000000000000000000000000000000000000000003  README.md
EOF
    else
      cat > "${dir}/BLAKE3SUMS.txt" <<'EOF'
0000000000000000000000000000000000000000000000000000000000000002  CERTIFICATES.json
0000000000000000000000000000000000000000000000000000000000000003  README.md
EOF
    fi
  fi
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

  local model_hash="0000000000000000000000000000000000000000000000000000000000000001"
  if command -v b3sum >/dev/null 2>&1; then
    model_hash="$(b3sum --no-names "${dir}/int4-qat.apr")"
  fi

  cat > "${dir}/CERTIFICATES.json" <<EOF
{
  "spec": "WAPR-HF-SHOWCASE-001",
  "repo": "paiml/parakeet-tdt-0.6b-v3-code-apr",
  "lean_repo": "paiml/aprender-lean",
  "lean_commit": "0123456789abcdef0123456789abcdef01234567",
  "lean_toolchain": "leanprover/lean4:v4.38.0-rc2",
  "model_blake3": "${model_hash}",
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
EOF

  write_blake3sums "$dir" "model"
}

make_valid_eval_bundle() {
  local dir="$1"
  mkdir -p "$dir"
  cat > "${dir}/README.md" <<'EOF'
---
license: mit
---
# paiml/tech-asr-eval-v1
Public technical-speech evaluation suite (MIT).
EOF
  cat > "${dir}/CERTIFICATES.json" <<'EOF'
{
  "spec": "WAPR-HF-SHOWCASE-001",
  "repo": "paiml/tech-asr-eval-v1",
  "lean_repo": "paiml/aprender-lean",
  "lean_commit": "0123456789abcdef0123456789abcdef01234567",
  "lean_toolchain": "leanprover/lean4:v4.38.0-rc2",
  "model_blake3": "n/a",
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
EOF
  write_blake3sums "$dir" "eval"
}

assert_must_fail() {
  local label="$1"
  local dir="$2"
  local expected_gate="$3"
  local btype="${4:-model}"
  local out
  if out="$(verify_bundle "$dir" "$btype" 2>&1)"; then
    printf 'SELF-TEST FAIL: negative case "%s" unexpectedly PASSED\n' "$label" >&2
    return 1
  fi
  if ! grep -Fq -e "FAIL [${expected_gate}]:" <<< "$out"; then
    printf 'SELF-TEST FAIL: negative case "%s" did not emit FAIL [%s]:\n%s\n' "$label" "$expected_gate" "$out" >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected %s): %s\n' "$expected_gate" "$label"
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
  local d

  # Positive 1 & 2: known-good model and evaluation bundles MUST pass.
  d="${tmp_root}/good-model"
  make_valid_bundle "$d"
  if ! verify_bundle "$d" "model" >/dev/null; then
    printf 'SELF-TEST FAIL: known-good model bundle failed verification\n' >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected success): known-good model bundle\n'

  d="${tmp_root}/good-eval"
  make_valid_eval_bundle "$d"
  if ! verify_bundle "$d" "eval" >/dev/null; then
    printf 'SELF-TEST FAIL: known-good evaluation bundle failed verification\n' >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected success): known-good evaluation bundle\n'

  # Negative 1: empty dir (anti-vacuity).
  d="${tmp_root}/bad-empty"; mkdir -p "$d"
  assert_must_fail "01-empty-dir" "$d" "ANTI-VACUITY"

  # Negative 2: symlink inside bundle.
  d="${tmp_root}/bad-symlink"; make_valid_bundle "$d"
  ln -s /etc/hosts "${d}/leak.txt"
  assert_must_fail "02-symlink" "$d" "GATE-1-SYMLINK"

  # Negative 3: depth-5 private speaker file.
  d="${tmp_root}/bad-depth5"; make_valid_bundle "$d"
  mkdir -p "${d}/a/b/c/d"
  printf 'token: private_speaker_01\n' > "${d}/a/b/c/d/notes.txt"
  assert_must_fail "03-depth-5-private-file" "$d" "GATE-1-DATA-WALL"

  # Negative 4: private speaker filename.
  d="${tmp_root}/bad-priv-name"; make_valid_bundle "$d"
  printf 'ok\n' > "${d}/private_lora_v1.bin"
  assert_must_fail "04-private-filename" "$d" "GATE-1-DATA-WALL"

  # Negative 5: GPLv3 inside LICENSE.
  d="${tmp_root}/bad-gpl-license"; make_valid_bundle "$d"
  printf 'Licensed under GPLv3\n' > "${d}/LICENSE"
  assert_must_fail "05-gpl-inside-license" "$d" "GATE-2-LICENSE"

  # Negative 6: prohibited Python runtime artifact.
  d="${tmp_root}/bad-py-artifact"; make_valid_bundle "$d"
  printf 'print("hi")\n' > "${d}/infer.py"
  assert_must_fail "06-python-runtime-artifact" "$d" "GATE-2-RUNTIME"

  # Negative 7: oversized int4-qat.apr (> 350 MiB).
  d="${tmp_root}/bad-oversized"; make_valid_bundle "$d"
  truncate -s 367001601 "${d}/int4-qat.apr"
  assert_must_fail "07-oversized-model" "$d" "GATE-3-INT4-SIZE"

  # Negative 8: 0-byte int4-qat.apr.
  d="${tmp_root}/bad-zero-model"; make_valid_bundle "$d"
  : > "${d}/int4-qat.apr"; write_blake3sums "$d" "model"
  assert_must_fail "08-zero-byte-model" "$d" "GATE-3-INT4-SIZE"

  # Negative 9: missing CC-BY-4.0.
  d="${tmp_root}/bad-no-ccby"; make_valid_bundle "$d"
  printf -- '---\nlicense: apache-2.0\n---\nDerived from NVIDIA nvidia/parakeet-tdt-0.6b-v3.\n' > "${d}/README.md"
  write_blake3sums "$d" "model"
  assert_must_fail "09-missing-cc-by-4" "$d" "GATE-2-ATTRIBUTION"

  # Negative 10: missing NVIDIA.
  d="${tmp_root}/bad-no-nvidia"; make_valid_bundle "$d"
  printf -- '---\nlicense: cc-by-4.0\n---\nLicense: CC-BY-4.0. Model: parakeet-tdt-0.6b-v3.\n' > "${d}/README.md"
  write_blake3sums "$d" "model"
  assert_must_fail "10-missing-nvidia" "$d" "GATE-2-ATTRIBUTION"

  # Negative 11: missing nvidia/parakeet-tdt-0.6b-v3.
  d="${tmp_root}/bad-no-parakeet-id"; make_valid_bundle "$d"
  printf -- '---\nlicense: cc-by-4.0\n---\nLicense: CC-BY-4.0. Upstream: NVIDIA.\n' > "${d}/README.md"
  write_blake3sums "$d" "model"
  assert_must_fail "11-missing-parakeet-model-id" "$d" "GATE-2-ATTRIBUTION"

  # Negative 12: missing YAML frontmatter license.
  d="${tmp_root}/bad-no-fm"; make_valid_bundle "$d"
  printf '# Model Card\nCC-BY-4.0 NVIDIA nvidia/parakeet-tdt-0.6b-v3\n' > "${d}/README.md"
  write_blake3sums "$d" "model"
  assert_must_fail "12-missing-frontmatter-license" "$d" "GATE-2-ATTRIBUTION"

  # Negative 13: missing CERTIFICATES.json only.
  d="${tmp_root}/bad-no-cert"; make_valid_bundle "$d"
  rm -f "${d}/CERTIFICATES.json"
  assert_must_fail "13-missing-certificates-json" "$d" "GATE-4-CERT"

  # Negative 14: missing BLAKE3SUMS.txt only.
  d="${tmp_root}/bad-no-sums"; make_valid_bundle "$d"
  rm -f "${d}/BLAKE3SUMS.txt"
  assert_must_fail "14-missing-blake3sums-txt" "$d" "GATE-3-BLAKE3"

  # Negative 15: malformed BLAKE3SUMS.txt.
  d="${tmp_root}/bad-sums-fmt"; make_valid_bundle "$d"
  printf 'not-a-blake3-hash  README.md\n' > "${d}/BLAKE3SUMS.txt"
  assert_must_fail "15-bad-blake3sums-txt" "$d" "GATE-3-BLAKE3"

  # Negative 16: sorry_count: 1.
  d="${tmp_root}/bad-sorry-1"; make_valid_bundle "$d"
  sed -i 's/"sorry_count": 0/"sorry_count": 1/' "${d}/CERTIFICATES.json"
  write_blake3sums "$d" "model"
  assert_must_fail "16-sorry-count-1" "$d" "GATE-4-CERT"

  # Negative 17: fractional sorry_count: 0.5.
  d="${tmp_root}/bad-sorry-frac"; make_valid_bundle "$d"
  sed -i 's/"sorry_count": 0/"sorry_count": 0.5/' "${d}/CERTIFICATES.json"
  write_blake3sums "$d" "model"
  assert_must_fail "17-sorry-count-0.5" "$d" "GATE-4-CERT"

  # Negative 18: duplicate sorry_count key.
  d="${tmp_root}/bad-sorry-dup"; make_valid_bundle "$d"
  sed -i 's/"sorry_count": 0,/"sorry_count": 0,\n  "sorry_count": 2,/' "${d}/CERTIFICATES.json"
  write_blake3sums "$d" "model"
  assert_must_fail "18-sorry-count-duplicate" "$d" "GATE-4-CERT"

  # Negative 19: telemetry_enabled: true.
  d="${tmp_root}/bad-telemetry"; make_valid_bundle "$d"
  sed -i 's/"telemetry_enabled": false/"telemetry_enabled": true/' "${d}/CERTIFICATES.json"
  write_blake3sums "$d" "model"
  assert_must_fail "19-telemetry-enabled-true" "$d" "GATE-4-AIRGAP"

  # Negative 20: missing Lean module (substring spoof).
  d="${tmp_root}/bad-mod"; make_valid_bundle "$d"
  sed -i 's/TdtDecode/TdtDecode_DISABLED/' "${d}/CERTIFICATES.json"
  write_blake3sums "$d" "model"
  assert_must_fail "20-missing-lean-module" "$d" "GATE-4-CERT"

  # Negative 21: unresolved [PENDING_HW_RECEIPT] at depth 5.
  d="${tmp_root}/bad-pending"; make_valid_bundle "$d"
  mkdir -p "${d}/a/b/c/d"
  printf 'WER: [PENDING_HW_RECEIPT]\n' > "${d}/a/b/c/d/report.md"
  assert_must_fail "21-pending-hw-receipt" "$d" "GATE-3-RECEIPT"

  # Negative 22: unknown CLI flag must exit 2.
  local cli_rc=0
  bash "$0" --self-tests >/dev/null 2>&1 || cli_rc=$?
  if [[ "$cli_rc" -ne 2 ]]; then
    printf 'SELF-TEST FAIL: unknown CLI flag exited %s (expected 2)\n' "$cli_rc" >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected exit 2): 22-unknown-cli-flag\n'

  # Negative 23: dataset README containing only "commit"/"limit" must not match MIT.
  d="${tmp_root}/bad-dataset-mit-substr"; make_valid_eval_bundle "$d"
  printf -- '---\nlicense: proprietary\n---\nThis commit has a strict limit.\n' > "${d}/README.md"
  write_blake3sums "$d" "eval"
  assert_must_fail "23-dataset-mit-substring" "$d" "GATE-2-ATTRIBUTION" "eval"

  # Negative 24: -- followed by extra --help must exit 2 (never exit 0).
  cli_rc=0
  bash "$0" -- "${tmp_root}/bad-dataset-mit-substr" --help >/dev/null 2>&1 || cli_rc=$?
  if [[ "$cli_rc" -ne 2 ]]; then
    printf 'SELF-TEST FAIL: -- <dir> --help exited %s (expected 2)\n' "$cli_rc" >&2
    return 1
  fi
  printf 'SELF-TEST PASS (expected exit 2): 24-dashdash-trailing-help\n'

  cleanup_self_test_tmp
  SELF_TEST_TMP_ROOT=""
  trap - EXIT
  printf 'SELF-TEST COMPLETE: 2 positive + 24 negative assertions passed\n'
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
        if [[ -n "$bundle_dir" || "$#" -gt 1 ]]; then
          printf 'FAIL [CLI]: unexpected extra argument after --\n' >&2
          usage
          return 2
        fi
        if [[ "$#" -eq 1 ]]; then
          bundle_dir="$1"
        fi
        break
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
