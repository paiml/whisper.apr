#!/usr/bin/env bash
# verify_release_tag.sh — Enforce crate release tag hygiene:
#   (a) tag commit is an ancestor of main
#   (b) tag version equals Cargo.toml [package] version at the tagged commit
#   (c) crates.io does not already hold that version
# Pure Bash + AWK + git + curl (zero Python). Never deletes or mutates tags.
set -euo pipefail
export LC_ALL=C

TAG=""
MAIN_REF="origin/main"
REPO_DIR="."
CARGO_TOML=""
CRATE_NAME=""
CRATES_IO_URL="https://crates.io/api/v1/crates"
CRATES_IO_STATUS=""
SELF_TEST=0

declare -a CLEANUP_DIRS=()

cleanup() {
  local dir=""
  for dir in "${CLEANUP_DIRS[@]}"; do
    if [ -n "$dir" ] && [ "$dir" != "/" ] && [ -d "$dir" ]; then
      rm -rf -- "$dir"
    fi
  done
}
trap cleanup EXIT

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  scripts/verify_release_tag.sh --self-test
  scripts/verify_release_tag.sh --tag <vX.Y.Z> [OPTIONS]

Options:
  --tag <name>              Git tag name to verify (vX.Y.Z or v-<crate>-X.Y.Z)
  --main-ref <ref>          Main branch ref for ancestry check (default: origin/main)
  --repo-dir <dir>          Git repository root (default: .)
  --cargo-toml <path>       Explicit Cargo.toml override (default: Cargo.toml at tagged commit)
  --crate <name>            Crate name override (default: parsed from tag or Cargo.toml)
  --crates-io-url <url>     Base crates.io API URL (default: https://crates.io/api/v1/crates)
  --crates-io-status <code> Deterministic HTTP status override for offline tests (e.g. 404, 200)
  --self-test               Run built-in 4-fixture case table (off-main, mismatch, published, green)
  -h, --help                Show this help message
EOF
}

extract_cargo_field_stdin() {
  local field="$1"
  awk -v key="$field" '
    BEGIN { in_pkg = 0 }
    /^[[:space:]]*\[package\][[:space:]]*$/ { in_pkg = 1; next }
    /^[[:space:]]*\[/ { in_pkg = 0; next }
    in_pkg {
      line = $0
      sub(/[[:space:]]*#.*/, "", line)
      if (line ~ "^[[:space:]]*" key "[[:space:]]*=") {
        sub(/^[[:space:]]*[^=]+=[[:space:]]*/, "", line)
        sub(/[[:space:]]+$/, "", line)
        if (substr(line, 1, 1) == "\"" && substr(line, length(line), 1) == "\"") {
          print substr(line, 2, length(line) - 2)
          exit 0
        }
      }
    }
  '
}

verify_tag() {
  [ -n "$TAG" ] || die "--tag <name> is required"

  local parsed_crate=""
  local tag_ver=""
  if [[ "$TAG" =~ ^v-([a-z][a-z0-9_-]*)-([0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?)$ ]]; then
    parsed_crate="${BASH_REMATCH[1]}"
    tag_ver="${BASH_REMATCH[2]}"
  elif [[ "$TAG" =~ ^v([0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?)$ ]]; then
    parsed_crate=""
    tag_ver="${BASH_REMATCH[1]}"
  else
    die "tag '$TAG' does not match crate release format vX.Y.Z or v-<crate>-X.Y.Z"
  fi

  # (a) Tag commit must exist as a git tag and be an ancestor of main
  local tag_commit=""
  tag_commit="$(git -C "$REPO_DIR" rev-parse --verify "refs/tags/${TAG}^{commit}" 2>/dev/null)" \
    || die "tag 'refs/tags/$TAG' not found in repository '$REPO_DIR'"
  local main_commit=""
  main_commit="$(git -C "$REPO_DIR" rev-parse --verify "${MAIN_REF}^{commit}" 2>/dev/null)" \
    || die "main ref '$MAIN_REF' not found in repository '$REPO_DIR'"

  if ! git -C "$REPO_DIR" merge-base --is-ancestor "$tag_commit" "$main_commit"; then
    die "tag '$TAG' ($tag_commit) is NOT an ancestor of '$MAIN_REF' ($main_commit)"
  fi

  # (b) Tag version must match Cargo.toml [package] version at the tagged commit
  local toml_content=""
  if [ -n "$CARGO_TOML" ]; then
    [ -f "$CARGO_TOML" ] || die "Cargo.toml not found: $CARGO_TOML"
    toml_content="$(cat "$CARGO_TOML")"
  else
    toml_content="$(git -C "$REPO_DIR" show "${tag_commit}:Cargo.toml" 2>/dev/null)" \
      || die "Cargo.toml not found at tagged commit '$tag_commit'"
  fi

  local cargo_ver=""
  cargo_ver="$(printf '%s\n' "$toml_content" | extract_cargo_field_stdin "version")"
  [ -n "$cargo_ver" ] || die "could not extract [package] version from Cargo.toml"

  local cargo_name=""
  cargo_name="$(printf '%s\n' "$toml_content" | extract_cargo_field_stdin "name")"

  local crate="${CRATE_NAME:-$parsed_crate}"
  if [ -z "$crate" ]; then
    crate="$cargo_name"
  fi
  [ -n "$crate" ] || die "could not determine crate name from tag or Cargo.toml"
  if [[ ! "$crate" =~ ^[A-Za-z][A-Za-z0-9_-]*$ ]]; then
    die "invalid crate name: '$crate'"
  fi
  if [ -n "$parsed_crate" ] && [ -n "$cargo_name" ] && [ "$parsed_crate" != "$cargo_name" ]; then
    die "tag crate '$parsed_crate' != Cargo.toml crate '$cargo_name'"
  fi

  if [ "$tag_ver" != "$cargo_ver" ]; then
    die "tag version '$tag_ver' != Cargo.toml version '$cargo_ver'"
  fi

  # (c) crates.io must not already hold this version
  local http_status="$CRATES_IO_STATUS"
  if [ -z "$http_status" ]; then
    local url="${CRATES_IO_URL%/}/${crate}/${tag_ver}"
    http_status="$(curl --connect-timeout 10 --max-time 30 -sS -o /dev/null -w '%{http_code}' \
      -A 'whisper-apr-verify-release-tag' "$url")" \
      || die "failed to query crates.io API at '$url' (failing closed)"
  fi

  case "$http_status" in
    404)
      ;;
    200)
      die "crates.io already holds ${crate}==${tag_ver} (HTTP 200)"
      ;;
    *)
      die "unexpected crates.io HTTP status '$http_status' for ${crate}==${tag_ver} (failing closed)"
      ;;
  esac

  printf 'PASS: tag=%s commit=%s crate=%s version=%s (ancestor of %s, crates.io unpublished)\n' \
    "$TAG" "${tag_commit:0:12}" "$crate" "$tag_ver" "$MAIN_REF"
}

assert_fails_with() {
  local label="$1"
  local expected_substr="$2"
  shift 2
  local err_out=""
  if err_out="$("$@" 2>&1)"; then
    die "${label} failed: expected non-zero exit"
  fi
  if [[ "$err_out" != *"$expected_substr"* ]]; then
    die "${label} failed: expected error containing '${expected_substr}', got: ${err_out}"
  fi
}

run_self_test() {
  local work=""
  work="$(mktemp -d "${TMPDIR:-/tmp}/verify-release-tag-selftest.XXXXXX")"
  CLEANUP_DIRS+=("$work")

  local repo="${work}/repo"
  mkdir -p "$repo"
  git -C "$repo" init -q -b main
  git -C "$repo" config core.hooksPath /dev/null
  git -C "$repo" config user.email "selftest@example.invalid"
  git -C "$repo" config user.name "Self Test"

  cat > "${repo}/Cargo.toml" <<'EOF'
[package]
name = "whisper-apr"
version = "0.4.0"
edition = "2021"
EOF
  git -C "$repo" add Cargo.toml
  git -C "$repo" commit -q -m "release 0.4.0"
  git -C "$repo" tag v0.4.0
  git -C "$repo" tag v0.4.1

  # Create an unmerged side branch with matching Cargo.toml version so ONLY ancestry fails
  git -C "$repo" checkout -q -b side-branch
  cat > "${repo}/Cargo.toml" <<'EOF'
[package]
name = "whisper-apr"
version = "0.4.0-side"
edition = "2021"
EOF
  git -C "$repo" add Cargo.toml
  git -C "$repo" commit -q -m "off-main release"
  git -C "$repo" tag v0.4.0-side
  git -C "$repo" checkout -q main

  local self_bin="${BASH_SOURCE[0]}"

  # 1. Off-main tag fixture -> MUST FAIL specifically on ancestry
  assert_fails_with "self-test 1 (off-main)" "NOT an ancestor" \
    bash "$self_bin" --repo-dir "$repo" --main-ref main --tag v0.4.0-side --crates-io-status 404

  # 2. Version-mismatch fixture -> MUST FAIL specifically on version mismatch
  assert_fails_with "self-test 2 (version-mismatch)" "!= Cargo.toml version" \
    bash "$self_bin" --repo-dir "$repo" --main-ref main --tag v0.4.1 --crates-io-status 404

  # 3. Already-published crates.io fixture -> MUST FAIL specifically on crates.io duplicate
  assert_fails_with "self-test 3 (already-published)" "already holds" \
    bash "$self_bin" --repo-dir "$repo" --main-ref main --tag v0.4.0 --crates-io-status 200

  # 4. Green fixture -> MUST PASS
  bash "$self_bin" --repo-dir "$repo" --main-ref main --tag v0.4.0 \
    --crates-io-status 404 >/dev/null

  printf 'PASS: verify_release_tag.sh --self-test (4/4 fixtures passed)\n'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --self-test) SELF_TEST=1; shift ;;
    --tag) [ $# -ge 2 ] || die "--tag requires a value"; TAG="$2"; shift 2 ;;
    --main-ref) [ $# -ge 2 ] || die "--main-ref requires a value"; MAIN_REF="$2"; shift 2 ;;
    --repo-dir) [ $# -ge 2 ] || die "--repo-dir requires a value"; REPO_DIR="$2"; shift 2 ;;
    --cargo-toml) [ $# -ge 2 ] || die "--cargo-toml requires a value"; CARGO_TOML="$2"; shift 2 ;;
    --crate) [ $# -ge 2 ] || die "--crate requires a value"; CRATE_NAME="$2"; shift 2 ;;
    --crates-io-url) [ $# -ge 2 ] || die "--crates-io-url requires a value"; CRATES_IO_URL="$2"; shift 2 ;;
    --crates-io-status) [ $# -ge 2 ] || die "--crates-io-status requires a value"; CRATES_IO_STATUS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then
  run_self_test
else
  verify_tag
fi
