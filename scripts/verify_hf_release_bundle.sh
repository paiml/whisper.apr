#!/usr/bin/env bash
# WAPR-HF-SHOWCASE-001 Pre-Publish Release Bundle Verifier (Refs #250, #91)
# Pure POSIX/bash + coreutils (zero Python). Enforces the 4-Gate Release Bar
# matching AprenderLeanCore.Speech.ReleaseGate.
#
# Usage:
#   scripts/verify_hf_release_bundle.sh --self-test
#   scripts/verify_hf_release_bundle.sh <bundle_dir>

set -euo pipefail

readonly MAX_INT4_BYTES=367001600 # 350 MiB = 350 * 1024 * 1024

usage() {
  printf 'Usage: %s [--self-test | <bundle_dir>]\n' "$0" >&2
}

fail_gate() {
  local gate="$1"
  local msg="$2"
  printf 'FAIL [%s]: %s\n' "$gate" "$msg" >&2
  return 1
}

file_size_bytes() {
  local path="$1"
  if stat -c '%s' "$path" >/dev/null 2>&1; then
    stat -c '%s' "$path"
  else
    wc -c < "$path" | tr -d '[:space:]'
  fi
}

verify_bundle() {
  local bundle_dir="$1"
  local errors=0

  if [[ ! -d "$bundle_dir" ]]; then
    fail_gate "ANTI-VACUITY" "bundle directory does not exist: ${bundle_dir}" || true
    return 1
  fi

  # Anti-vacuity: empty directory must fail loudly.
  local file_count
  file_count="$(find "$bundle_dir" -maxdepth 4 -type f | wc -l | tr -d '[:space:]')"
  if [[ "$file_count" -eq 0 ]]; then
    fail_gate "ANTI-VACUITY" "bundle directory contains 0 files: ${bundle_dir}" || true
    return 1
  fi

  # Gate 1: Privacy Policy Public/Private Data Wall (filenames + text/metadata content)
  local private_pattern='private_speaker|privateSpeaker|private_lora|speaker_lora|speaker_private|PRIVATE-SPEAKER'
  if find "$bundle_dir" -maxdepth 4 -type f | grep -Eiq "$private_pattern"; then
    fail_gate "GATE-1-DATA-WALL" "private speaker filename detected under ${bundle_dir}" || true
    errors=$((errors + 1))
  fi

  local f
  while IFS= read -r f; do
    case "$f" in
      *.md|*.txt|*.json|*.yaml|*.yml|*.toml|*.csv|*.tsv|LICENSE|NOTICE)
        if grep -Eiq "$private_pattern" "$f"; then
          fail_gate "GATE-1-DATA-WALL" "private speaker token leak in ${f}" || true
          errors=$((errors + 1))
        fi
        ;;
    esac
  done < <(find "$bundle_dir" -maxdepth 4 -type f)

  # Gate 2: License & NVIDIA CC-BY-4.0 Attribution
  local gpl_pattern='GNU General Public License|GNU Affero|GPL-2|GPL-3|AGPL|LGPL'
  while IFS= read -r f; do
    case "$f" in
      *.md|*.txt|*.json|*.yaml|*.yml|*.toml|LICENSE|NOTICE)
        if grep -Eiq "$gpl_pattern" "$f"; then
          fail_gate "GATE-2-LICENSE" "prohibited GPL/copyleft license string in ${f}" || true
          errors=$((errors + 1))
        fi
        ;;
    esac
  done < <(find "$bundle_dir" -maxdepth 4 -type f)

  local readme_path="${bundle_dir}/README.md"
  if [[ ! -f "$readme_path" ]]; then
    fail_gate "GATE-2-ATTRIBUTION" "missing README.md in ${bundle_dir}" || true
    errors=$((errors + 1))
  else
    if ! grep -Fq "CC-BY-4.0" "$readme_path"; then
      fail_gate "GATE-2-ATTRIBUTION" "README.md missing CC-BY-4.0 license declaration" || true
      errors=$((errors + 1))
    fi
    if ! grep -Eiq "NVIDIA" "$readme_path"; then
      fail_gate "GATE-2-ATTRIBUTION" "README.md missing mandatory NVIDIA upstream attribution" || true
      errors=$((errors + 1))
    fi
  fi

  # Gate 3: INT4 Artifact Size Budget (<= 350 MiB), BLAKE3SUMS.txt & Pending Markers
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

  local sums_path="${bundle_dir}/BLAKE3SUMS.txt"
  if [[ ! -s "$sums_path" ]]; then
    fail_gate "GATE-3-BLAKE3" "missing or empty BLAKE3SUMS.txt in ${bundle_dir}" || true
    errors=$((errors + 1))
  fi

  while IFS= read -r f; do
    case "$f" in
      *.md|*.txt|*.json|*.yaml|*.yml|*.toml)
        if grep -Fq "[PENDING_HW_RECEIPT]" "$f"; then
          fail_gate "GATE-3-RECEIPT" "unresolved [PENDING_HW_RECEIPT] marker in ${f}" || true
          errors=$((errors + 1))
        fi
        ;;
    esac
  done < <(find "$bundle_dir" -maxdepth 4 -type f)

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

main() {
  if [[ "$#" -ne 1 ]]; then
    usage
    return 2
  fi

  case "$1" in
    -h|--help)
      usage
      return 0
      ;;
    *)
      verify_bundle "$1"
      ;;
  esac
}

main "$@"
