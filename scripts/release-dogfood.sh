#!/usr/bin/env bash
# release-dogfood.sh — Published-crate dogfood gate for whisper-apr.
# Installs the published crate from crates.io into an isolated root, verifies
# its reported version, runs the CRUX-WER harness on the pinned clip set, and
# refuses loudly on any missing version, mismatch, or vacuous receipt.
# Pure Bash + AWK + coreutils (zero Python).
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VERSION=""
CLIPS_FILE="${REPO_ROOT}/crux/clips.toml"
CRUX_SCRIPT="${REPO_ROOT}/scripts/crux_wer.sh"
ENGINES="whisper-apr"
APR_MODEL=""
CPP_BIN="whisper-cli"
CPP_BIN_SET=0
CPP_MODEL=""
OUT_DIR=""
USE_GPU=0
MAX_WER=""
CARGO_BIN="cargo"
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
  scripts/release-dogfood.sh --self-test
  scripts/release-dogfood.sh <version> [OPTIONS]

Arguments:
  <version>            Published crates.io SemVer to install (e.g. 0.4.0)

Options:
  --clips <file>       TOML clip manifest (default: crux/clips.toml)
  --crux-script <path> Path to crux_wer.sh (default: scripts/crux_wer.sh)
  --engines <csv>      Engines passed to crux_wer.sh (default: whisper-apr)
  --apr-model <path>   Path to .apr model file (required when whisper-apr is enabled)
  --cpp-bin <path>     Path to whisper-cli binary (default: whisper-cli)
  --cpp-model <path>   Path to ggml model file (optional)
  --out <dir>          Output directory for receipt.json (required unless --self-test)
  --gpu                Install with cli,realizar-gpu and pass --gpu to crux_wer.sh
  --max-wer <float>    Pass --max-wer threshold to crux_wer.sh
  --cargo-bin <path>   Cargo executable override (default: cargo)
  --self-test          Run built-in negative, anti-vacuity, and positive self-tests
  -h, --help           Show this help message
EOF
}

validate_semver() {
  local ver="$1"
  if [[ ! "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
    die "invalid SemVer version: '$ver'"
  fi
}

verify_binary_version() {
  local bin_path="$1"
  local expected_ver="$2"
  local ver_out=""
  ver_out="$("$bin_path" --version 2>&1)" || die "failed to run '$bin_path --version'"
  if ! printf '%s\n' "$ver_out" | awk -v v="$expected_ver" '
    {
      for (i = 1; i <= NF; i++) {
        if ($i == v) { found = 1 }
      }
    }
    END { exit(found ? 0 : 1) }
  '; then
    die "installed binary version mismatch: expected '$expected_ver', got '$ver_out'"
  fi
}

verify_receipt_non_vacuous() {
  local receipt="$1"
  if [ ! -f "$receipt" ] || [ ! -s "$receipt" ]; then
    die "anti-vacuity failure: missing or empty CRUX receipt at '$receipt'"
  fi
  if ! awk '
    BEGIN { buf = "" }
    { buf = buf $0 " " }
    END {
      if (buf ~ /"clips"[[:space:]]*:[[:space:]]*\[[[:space:]]*\{[^]]*"(id|clip_id)"[[:space:]]*:[[:space:]]*"[^"]+"/) {
        exit 0
      }
      exit 1
    }
  ' "$receipt"; then
    die "anti-vacuity failure: CRUX receipt '$receipt' has zero clip entries"
  fi
}

run_dogfood() {
  [ -n "$VERSION" ] || die "missing required <version> argument"
  validate_semver "$VERSION"
  [ -n "$OUT_DIR" ] || die "--out <dir> is required"
  [ -f "$CLIPS_FILE" ] || die "clips manifest not found: $CLIPS_FILE"
  [ -x "$CRUX_SCRIPT" ] || die "CRUX harness not executable or missing: $CRUX_SCRIPT"

  if [[ ",${ENGINES}," == *",whisper-apr,"* ]]; then
    [ -n "$APR_MODEL" ] || die "--apr-model <path> is required when whisper-apr is enabled"
    [ -f "$APR_MODEL" ] || die "APR model file not found: $APR_MODEL"
  elif [ -n "$APR_MODEL" ] && [ ! -f "$APR_MODEL" ]; then
    die "APR model file not found: $APR_MODEL"
  fi

  local features="cli"
  if [ "$USE_GPU" -eq 1 ]; then
    features="cli,realizar-gpu"
  fi

  local tmp_root=""
  tmp_root="$(mktemp -d "${TMPDIR:-/tmp}/whisper-dogfood.XXXXXX")"
  CLEANUP_DIRS+=("$tmp_root")

  local cargo_exec="$CARGO_BIN"
  if [[ "$cargo_exec" == */* ]]; then
    cargo_exec="$(cd "$(dirname "$cargo_exec")" && pwd)/$(basename "$cargo_exec")"
  fi

  printf 'Installing published crate whisper-apr==%s (features=%s) into isolated root...\n' \
    "$VERSION" "$features"
  if ! (cd "$tmp_root" && "$cargo_exec" install --locked whisper-apr --version "=${VERSION}" \
    --root "$tmp_root" --features "$features"); then
    die "refused: cargo install failed for whisper-apr==$VERSION (version not published or build failed)"
  fi

  local installed_bin="${tmp_root}/bin/whisper-apr"
  if [ ! -x "$installed_bin" ]; then
    die "refused: installed binary missing at '$installed_bin'"
  fi

  verify_binary_version "$installed_bin" "$VERSION"

  # Write into a fresh staging directory so a stale receipt in OUT_DIR can never pass anti-vacuity.
  local stage_out="${tmp_root}/crux-out"
  mkdir -p "$stage_out"

  local -a crux_args=(
    --clips "$CLIPS_FILE"
    --engines "$ENGINES"
    --apr-bin "$installed_bin"
    --out "$stage_out"
  )
  if [ -n "$APR_MODEL" ]; then
    crux_args+=(--apr-model "$APR_MODEL")
  fi
  if [ "$CPP_BIN_SET" -eq 1 ] || [ -n "$CPP_MODEL" ]; then
    crux_args+=(--cpp-bin "$CPP_BIN")
  fi
  if [ -n "$CPP_MODEL" ]; then
    crux_args+=(--cpp-model "$CPP_MODEL")
  fi
  if [ "$USE_GPU" -eq 1 ]; then
    crux_args+=(--gpu)
  fi
  if [ -n "$MAX_WER" ]; then
    crux_args+=(--max-wer "$MAX_WER")
  fi

  "$CRUX_SCRIPT" "${crux_args[@]}"
  verify_receipt_non_vacuous "${stage_out}/receipt.json"

  mkdir -p "$OUT_DIR"
  cp "${stage_out}/receipt.json" "${OUT_DIR}/receipt.json"
  printf 'PASS: dogfood verified whisper-apr==%s -> %s/receipt.json\n' "$VERSION" "$OUT_DIR"
}

run_self_test() {
  local work=""
  work="$(mktemp -d "${TMPDIR:-/tmp}/whisper-dogfood-selftest.XXXXXX")"
  CLEANUP_DIRS+=("$work")

  local mock_clips="${work}/clips.toml"
  local mock_model="${work}/model.apr"
  local mock_cargo="${work}/mock-cargo"
  local mock_crux="${work}/mock-crux.sh"
  local out_dir="${work}/out"

  printf '[[clips]]\nid = "smoke"\n' > "$mock_clips"
  printf 'APR2' > "$mock_model"

  cat > "$mock_cargo" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
ver=""
root=""
locked=0
while [ $# -gt 0 ]; do
  case "$1" in
    --locked) locked=1; shift ;;
    --version) ver="$2"; shift 2 ;;
    --root) root="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ "$locked" -ne 1 ]; then
  printf 'error: expected --locked\n' >&2
  exit 2
fi
if [[ "$ver" != =* ]]; then
  printf 'error: expected exact version pin (=X.Y.Z), got %s\n' "$ver" >&2
  exit 2
fi
exact_ver="${ver#=}"
if [ "$exact_ver" = "99.99.99" ]; then
  printf 'error: could not find `whisper-apr` in registry with version `=99.99.99`\n' >&2
  exit 101
fi
mkdir -p "${root}/bin"
reported_ver="$exact_ver"
if [ "${MOCK_FORCE_VER:-}" != "" ]; then
  reported_ver="$MOCK_FORCE_VER"
fi
cat > "${root}/bin/whisper-apr" <<BIN
#!/usr/bin/env bash
printf 'whisper-apr %s\n' "${reported_ver}"
BIN
chmod +x "${root}/bin/whisper-apr"
EOF
  chmod +x "$mock_cargo"

  cat > "$mock_crux" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ "${MOCK_RECEIPT_MODE:-ok}" = "missing" ]; then
  exit 0
fi
mkdir -p "$out"
if [ "${MOCK_RECEIPT_MODE:-ok}" = "zero_clips" ]; then
  printf '{"id":"run-1","clips":[]}\n' > "${out}/receipt.json"
  exit 0
fi
printf '{"clips":[{"id":"smoke","wer":0.0}]}\n' > "${out}/receipt.json"
EOF
  chmod +x "$mock_crux"

  local self_bin="${BASH_SOURCE[0]}"

  # 1. Missing version arg -> FAIL
  if bash "$self_bin" --out "$out_dir" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 1 failed: missing version should fail"
  fi

  # 2. Malformed version -> FAIL
  if bash "$self_bin" "not-a-semver" --out "$out_dir" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 2 failed: malformed version should fail"
  fi

  # 3. Unpublished registry version (positive control) -> FAIL
  if bash "$self_bin" "99.99.99" --out "$out_dir" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 3 failed: unpublished version must be refused"
  fi

  # 4. Version mismatch in installed binary -> FAIL
  if MOCK_FORCE_VER="0.3.3" bash "$self_bin" "0.4.0" --out "$out_dir" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 4 failed: installed binary version mismatch must fail"
  fi

  # 5. Anti-vacuity: crux exits 0 without writing receipt.json (even when stale receipt exists in --out) -> FAIL
  local out_dir_stale="${work}/out-stale"
  mkdir -p "$out_dir_stale"
  printf '{"clips":[{"id":"stale","wer":0.0}]}\n' > "${out_dir_stale}/receipt.json"
  if MOCK_RECEIPT_MODE="missing" bash "$self_bin" "0.4.0" --out "$out_dir_stale" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 5 failed: stale receipt must not defeat missing-receipt anti-vacuity"
  fi

  # 6. Anti-vacuity: zero-clip receipt with top-level id -> FAIL
  local out_dir_zero="${work}/out-zero"
  if MOCK_RECEIPT_MODE="zero_clips" bash "$self_bin" "0.4.0" --out "$out_dir_zero" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 6 failed: zero-clip receipt must fail anti-vacuity"
  fi

  # 7. Missing required --apr-model -> FAIL
  local out_dir_nomodel="${work}/out-nomodel"
  if bash "$self_bin" "0.4.0" --out "$out_dir_nomodel" --clips "$mock_clips" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null 2>&1; then
    die "self-test 7 failed: missing --apr-model must fail"
  fi

  # 8. Green path -> PASS
  local out_dir_green="${work}/out-green"
  bash "$self_bin" "0.4.0" --out "$out_dir_green" --clips "$mock_clips" --apr-model "$mock_model" --crux-script "$mock_crux" --cargo-bin "$mock_cargo" >/dev/null
  verify_receipt_non_vacuous "${out_dir_green}/receipt.json"

  printf 'PASS: release-dogfood.sh --self-test (8/8 assertions passed)\n'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --self-test) SELF_TEST=1; shift ;;
    --clips) [ $# -ge 2 ] || die "--clips requires a value"; CLIPS_FILE="$2"; shift 2 ;;
    --crux-script) [ $# -ge 2 ] || die "--crux-script requires a value"; CRUX_SCRIPT="$2"; shift 2 ;;
    --engines) [ $# -ge 2 ] || die "--engines requires a value"; ENGINES="$2"; shift 2 ;;
    --apr-model) [ $# -ge 2 ] || die "--apr-model requires a value"; APR_MODEL="$2"; shift 2 ;;
    --cpp-bin) [ $# -ge 2 ] || die "--cpp-bin requires a value"; CPP_BIN="$2"; CPP_BIN_SET=1; shift 2 ;;
    --cpp-model) [ $# -ge 2 ] || die "--cpp-model requires a value"; CPP_MODEL="$2"; shift 2 ;;
    --out) [ $# -ge 2 ] || die "--out requires a value"; OUT_DIR="$2"; shift 2 ;;
    --gpu) USE_GPU=1; shift ;;
    --max-wer) [ $# -ge 2 ] || die "--max-wer requires a value"; MAX_WER="$2"; shift 2 ;;
    --cargo-bin) [ $# -ge 2 ] || die "--cargo-bin requires a value"; CARGO_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *)
      if [ -z "$VERSION" ]; then
        VERSION="$1"
        shift
      else
        die "unexpected positional argument: $1"
      fi
      ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then
  run_self_test
else
  run_dogfood
fi
