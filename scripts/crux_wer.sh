#!/usr/bin/env bash
# crux_wer.sh — Deterministic CRUX-WER evaluation harness for whisper.apr vs whisper.cpp.
# Bash + AWK + coreutils (zero Python).
# Usage:
#   scripts/crux_wer.sh --self-test
#   scripts/crux_wer.sh --clips crux/clips.toml --engines whisper-apr[,whisper.cpp] \
#     --apr-model <path> [--cpp-model <path>] [--out <dir>] [--gpu] [--max-wer <pct>]
set -euo pipefail
export LC_ALL=C

CLIPS_FILE="crux/clips.toml"
ENGINES="whisper-apr,whisper.cpp"
OUT_DIR=""
APR_BIN="whisper-apr"
APR_MODEL=""
CPP_BIN="whisper-cli"
CPP_MODEL=""
USE_GPU=0
MAX_WER=""
SELF_TEST=0
_SELF_TEST_TMP=""

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  scripts/crux_wer.sh --self-test
  scripts/crux_wer.sh [OPTIONS]

Options:
  --clips <file>       TOML clip manifest (default: crux/clips.toml)
  --engines <csv>      Comma-separated engines: whisper-apr,whisper.cpp (default: both)
  --out <dir>          Output directory for receipt.json (required unless --self-test)
  --apr-bin <path>     Path to whisper-apr binary (default: whisper-apr)
  --apr-model <path>   Path to .apr model file (required when whisper-apr is enabled)
  --cpp-bin <path>     Path to whisper-cli binary (default: whisper-cli)
  --cpp-model <path>   Path to ggml model file (required when whisper.cpp is enabled)
  --gpu                Pass --gpu to whisper-apr
  --max-wer <float>    Fail loudly if any clip WER (%) exceeds this threshold
  --self-test          Run built-in positive, negative, oracle, and anti-vacuity tests
  -h, --help           Show this help message
EOF
}

json_escape() {
  printf '%s' "$1" | awk '
    BEGIN { ORS = "" }
    {
      if (NR > 1) printf "\\n"
      gsub(/\\/, "\\\\\\\\")
      gsub(/"/, "\\\"")
      gsub(/\t/, "\\t")
      gsub(/\r/, "\\r")
      printf "%s", $0
    }
  '
}

# Parse crux/clips.toml into tab-separated records: id\tpath\tsha256\texpect_empty\treference
parse_clips_toml() {
  local file="$1"
  [ -f "$file" ] || die "clips manifest not found: $file"
  awk '
    function trim(s) {
      sub(/^[[:space:]]+/, "", s)
      sub(/[[:space:]]+$/, "", s)
      return s
    }
    function unquote(s) {
      s = trim(s)
      if (substr(s, 1, 1) == "\"" && substr(s, length(s), 1) == "\"") {
        s = substr(s, 2, length(s) - 2)
      }
      return s
    }
    function flush_clip() {
      if (!in_clip) return
      if (id == "" || path == "" || sha == "") {
        print "PARSE_ERR: incomplete clip entry (id/path/sha256 required)" > "/dev/stderr"
        exit 2
      }
      if (sha !~ /^[0-9a-fA-F]{64}$/) {
        print "PARSE_ERR: invalid sha256 hex format for clip " id > "/dev/stderr"
        exit 2
      }
      if (empty == "") empty = "false"
      if (empty != "true" && empty != "false") {
        print "PARSE_ERR: expect_empty must be true or false for clip " id > "/dev/stderr"
        exit 2
      }
      printf "%s\t%s\t%s\t%s\t%s\n", id, path, sha, empty, ref
      count++
      id = ""; path = ""; sha = ""; empty = ""; ref = ""
    }
    BEGIN { in_clip = 0; count = 0 }
    {
      line = $0
      sub(/\r$/, "", line)
      trimmed = trim(line)
      if (trimmed == "" || substr(trimmed, 1, 1) == "#") next
      if (trimmed == "[[clips]]") {
        flush_clip()
        in_clip = 1
        next
      }
      if (!in_clip) next
      eq = index(trimmed, "=")
      if (eq == 0) next
      key = trim(substr(trimmed, 1, eq - 1))
      val = trim(substr(trimmed, eq + 1))
      if (key == "id") id = unquote(val)
      else if (key == "path") path = unquote(val)
      else if (key == "sha256") sha = unquote(val)
      else if (key == "expect_empty") empty = unquote(val)
      else if (key == "reference") ref = unquote(val)
    }
    END {
      flush_clip()
      if (count == 0) {
        print "PARSE_ERR: zero clips found in manifest (anti-vacuity refusal)" > "/dev/stderr"
        exit 3
      }
    }
  ' "$file"
}

# Compute word-level Levenshtein WER between reference ($1) and hypothesis ($2),
# with expect_empty flag ($3 = true|false).
# Prints: ref_words sub del ins wer_pct
score_wer() {
  local ref_text="$1"
  local hyp_text="$2"
  local expect_empty="$3"
  CRUX_REF="$ref_text" CRUX_HYP="$hyp_text" CRUX_EXP_EMPTY="$expect_empty" awk -v sq="'" '
    function normalize(s, arr,    t, n, i, out_n) {
      t = tolower(s)
      gsub(/\[blank_audio\]/, " ", t)
      gsub(sq, "", t)
      gsub(/[^a-z0-9]+/, " ", t)
      sub(/^[ ]+/, "", t)
      sub(/[ ]+$/, "", t)
      if (t == "") return 0
      n = split(t, tmp, /[ ]+/)
      out_n = 0
      for (i = 1; i <= n; i++) {
        if (tmp[i] != "") {
          out_n++
          arr[out_n] = tmp[i]
        }
      }
      return out_n
    }
    BEGIN {
      rn = normalize(ENVIRON["CRUX_REF"], r)
      hn = normalize(ENVIRON["CRUX_HYP"], h)
      if (ENVIRON["CRUX_EXP_EMPTY"] == "true" || rn == 0) {
        if (hn == 0) {
          printf "0 0 0 0 0.00\n"
        } else {
          printf "0 0 0 %d 100.00\n", hn
        }
        exit 0
      }
      for (i = 0; i <= rn; i++) {
        d[i, 0] = i
        op[i, 0] = "D"
      }
      for (j = 0; j <= hn; j++) {
        d[0, j] = j
        op[0, j] = "I"
      }
      op[0, 0] = "M"
      for (i = 1; i <= rn; i++) {
        for (j = 1; j <= hn; j++) {
          cost = (r[i] == h[j]) ? 0 : 1
          best = d[i - 1, j - 1] + cost
          bop = (cost == 0) ? "M" : "S"
          if (d[i - 1, j] + 1 < best) {
            best = d[i - 1, j] + 1
            bop = "D"
          }
          if (d[i, j - 1] + 1 < best) {
            best = d[i, j - 1] + 1
            bop = "I"
          }
          d[i, j] = best
          op[i, j] = bop
        }
      }
      sub_c = 0; del_c = 0; ins_c = 0
      i = rn; j = hn
      while (i > 0 || j > 0) {
        a = op[i, j]
        if (a == "M") { i--; j-- }
        else if (a == "S") { sub_c++; i--; j-- }
        else if (a == "D") { del_c++; i-- }
        else { ins_c++; j-- }
      }
      wer = 100.0 * (sub_c + del_c + ins_c) / rn
      printf "%d %d %d %d %.2f\n", rn, sub_c, del_c, ins_c, wer
    }
  '
}

verify_clip_sha256() {
  local path="$1"
  local expected="$2"
  [ -f "$path" ] || die "clip file not found: $path"
  local actual
  actual=$(sha256sum "$path" | awk '{print $1}')
  if [ "$actual" != "$expected" ]; then
    die "SHA-256 mismatch for $path (expected $expected, got $actual)"
  fi
}

run_engine_clip() {
  local engine="$1"
  local clip_path="$2"
  local out_txt="$3"
  local err_log="$4"
  rm -f -- "$out_txt" "$err_log"
  if [ "$engine" = "whisper-apr" ]; then
    local gpu_args=()
    if [ "$USE_GPU" -eq 1 ]; then
      gpu_args+=(--gpu)
    fi
    "$APR_BIN" transcribe "${gpu_args[@]}" \
      --model-path "$APR_MODEL" \
      -o txt --output-file "$out_txt" \
      -f "$clip_path" </dev/null >/dev/null 2>"$err_log" || die "whisper-apr failed on $clip_path"
  elif [ "$engine" = "whisper.cpp" ]; then
    local prefix="${out_txt%.txt}"
    "$CPP_BIN" -m "$CPP_MODEL" -f "$clip_path" \
      -bs 1 -bo 1 -l en -nt -otxt -of "$prefix" \
      </dev/null >/dev/null 2>"$err_log" || die "whisper.cpp failed on $clip_path"
  else
    die "unsupported engine: $engine"
  fi
  [ -f "$out_txt" ] || die "engine $engine produced no output file for $clip_path"
}

run_harness() {
  [ -n "$OUT_DIR" ] || die "--out <dir> is required"
  if [ -n "$MAX_WER" ]; then
    case "$MAX_WER" in
      ''|*[!0-9.]*|*.*.*) die "--max-wer must be a non-negative number (got: $MAX_WER)" ;;
      .*) die "--max-wer must be a non-negative number (got: $MAX_WER)" ;;
    esac
  fi
  mkdir -p "$OUT_DIR"
  local receipt="${OUT_DIR}/receipt.json"
  rm -f -- "$receipt"

  local want_apr=0
  local want_cpp=0
  local IFS_SAVED="$IFS"
  IFS=','
  for eng in $ENGINES; do
    case "$eng" in
      whisper-apr) want_apr=1 ;;
      whisper.cpp) want_cpp=1 ;;
      *) die "unknown engine in --engines: $eng" ;;
    esac
  done
  IFS="$IFS_SAVED"
  if [ "$want_apr" -eq 0 ] && [ "$want_cpp" -eq 0 ]; then
    die "no engines selected"
  fi

  if [ "$want_apr" -eq 1 ]; then
    command -v "$APR_BIN" >/dev/null 2>&1 || die "whisper-apr binary not found: $APR_BIN"
    [ -n "$APR_MODEL" ] || die "--apr-model is required when whisper-apr is enabled"
    [ -f "$APR_MODEL" ] || die "apr model not found: $APR_MODEL"
  fi
  if [ "$want_cpp" -eq 1 ]; then
    command -v "$CPP_BIN" >/dev/null 2>&1 || die "whisper.cpp binary not found: $CPP_BIN"
    [ -n "$CPP_MODEL" ] || die "--cpp-model is required when whisper.cpp is enabled"
    [ -f "$CPP_MODEL" ] || die "cpp model not found: $CPP_MODEL"
  fi

  local parsed_file="${OUT_DIR}/clips.parsed.tsv"
  parse_clips_toml "$CLIPS_FILE" > "$parsed_file"
  local clip_count
  clip_count=$(wc -l < "$parsed_file" | awk '{print $1}')
  if [ "$clip_count" -eq 0 ]; then
    die "anti-vacuity refusal: 0 clips parsed from $CLIPS_FILE"
  fi

  # Verify every clip file and SHA-256 upfront (fail fast before running engines).
  while IFS=$'\t' read -r cid cpath csha _cempty _cref; do
    verify_clip_sha256 "$cpath" "$csha"
  done < "$parsed_file"

  local ts
  ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ") # bashrs disable-line=DET002
  local git_sha="unknown"
  if git rev-parse HEAD >/dev/null 2>&1; then
    git_sha=$(git rev-parse HEAD)
  fi

  local work_tmp="${OUT_DIR}/work"
  mkdir -p "$work_tmp"

  local entries_json=""
  local oracle_ok=1
  local ratchet_ok=1

  local engine_list=()
  if [ "$want_apr" -eq 1 ]; then engine_list+=("whisper-apr"); fi
  if [ "$want_cpp" -eq 1 ]; then engine_list+=("whisper.cpp"); fi

  for engine in "${engine_list[@]}"; do
    local tot_ref=0 tot_sub=0 tot_del=0 tot_ins=0
    local clip_json=""
    while IFS=$'\t' read -r cid cpath csha cempty cref; do
      local out_txt="${work_tmp}/${engine}_${cid}.txt"
      local err_log="${work_tmp}/${engine}_${cid}.err"
      local t0 t1 wall
      t0=$(date +%s.%N) # bashrs disable-line=DET002
      run_engine_clip "$engine" "$cpath" "$out_txt" "$err_log"
      t1=$(date +%s.%N) # bashrs disable-line=DET002
      wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')

      local hyp_text
      hyp_text=$(tr '\n' ' ' < "$out_txt")

      # Oracle self-check: scoring hypothesis against itself MUST yield 0.00% WER.
      local o_ref o_sub o_del o_ins o_wer
      read -r o_ref o_sub o_del o_ins o_wer <<< "$(score_wer "$hyp_text" "$hyp_text" "$cempty")"
      if [ "$o_wer" != "0.00" ] && [ "$cempty" != "true" ]; then
        oracle_ok=0
      fi
      if [ "$cempty" = "true" ]; then
        read -r _ _ _ _ o_wer <<< "$(score_wer "" "" "true")"
        if [ "$o_wer" != "0.00" ]; then
          oracle_ok=0
        fi
      fi

      local rn sc dc ic wer_pct
      read -r rn sc dc ic wer_pct <<< "$(score_wer "$cref" "$hyp_text" "$cempty")"
      tot_ref=$((tot_ref + rn))
      tot_sub=$((tot_sub + sc))
      tot_del=$((tot_del + dc))
      tot_ins=$((tot_ins + ic))

      if [ -n "$MAX_WER" ]; then
        local exceeds
        exceeds=$(awk -v w="$wer_pct" -v lim="$MAX_WER" 'BEGIN { print (w + 0.0 > lim + 0.0) ? 1 : 0 }')
        if [ "$exceeds" -eq 1 ]; then
          ratchet_ok=0
        fi
      fi

      local item
      item=$(printf '{"id":"%s","path":"%s","sha256":"%s","expect_empty":%s,"ref_words":%d,"sub":%d,"del":%d,"ins":%d,"wer_pct":%s,"wall_s":%s}' \
        "$(json_escape "$cid")" "$(json_escape "$cpath")" "$csha" "$cempty" \
        "$rn" "$sc" "$dc" "$ic" "$wer_pct" "$wall")
      if [ -n "$clip_json" ]; then
        clip_json="${clip_json},${item}"
      else
        clip_json="$item"
      fi
    done < "$parsed_file"

    local pooled_wer="0.00"
    local tot_err=$((tot_sub + tot_del + tot_ins))
    if [ "$tot_ref" -gt 0 ]; then
      pooled_wer=$(awk -v e="$tot_err" -v r="$tot_ref" 'BEGIN { printf "%.2f", 100.0 * e / r }')
    elif [ "$tot_err" -gt 0 ]; then
      pooled_wer="100.00"
    fi
    local eng_obj
    eng_obj=$(printf '"%s":{"pooled_wer_pct":%s,"ref_words":%d,"sub":%d,"del":%d,"ins":%d,"clips":[%s]}' \
      "$engine" "$pooled_wer" "$tot_ref" "$tot_sub" "$tot_del" "$tot_ins" "$clip_json")
    if [ -n "$entries_json" ]; then
      entries_json="${entries_json},${eng_obj}"
    else
      entries_json="$eng_obj"
    fi
  done

  local oracle_str="PASS"
  if [ "$oracle_ok" -ne 1 ]; then
    oracle_str="FAIL"
  fi

  printf '{"schema_version":1,"timestamp_utc":"%s","git_sha":"%s","clips_manifest":"%s","clip_count":%d,"oracle_self_check":"%s","engines":{%s}}\n' \
    "$ts" "$git_sha" "$(json_escape "$CLIPS_FILE")" "$clip_count" "$oracle_str" "$entries_json" > "$receipt"

  rm -f "$parsed_file"
  if [ "$oracle_ok" -ne 1 ]; then
    die "oracle self-check FAILED (identical text did not score 0.00% WER)"
  fi
  if [ "$ratchet_ok" -ne 1 ]; then
    die "WER ratchet FAILED (one or more clips exceeded --max-wer $MAX_WER)"
  fi
  printf 'CRUX-WER PASS: %d clips scored -> %s\n' "$clip_count" "$receipt"
}

cleanup_self_test_tmp() {
  local dir="${_SELF_TEST_TMP:-}"
  if [ -n "$dir" ] && [ "$dir" != "/" ] && [ -d "$dir" ]; then
    rm -rf -- "$dir"
  fi
}

run_self_test() {
  local tmp_dir
  tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/crux-wer-selftest.XXXXXX")
  _SELF_TEST_TMP="$tmp_dir"
  trap cleanup_self_test_tmp EXIT

  printf 'Running crux_wer.sh --self-test...\n'

  # 1. Positive control (oracle self-check): identical hyp == ref yields 0.00% WER.
  local r1
  r1=$(score_wer "The birch canoe slid on the smooth plank." "the birch canoe slid on the smooth plank" "false")
  [ "$r1" = "8 0 0 0 0.00" ] || die "self-test 1 (oracle) failed: got '$r1'"
  printf '  [PASS] 1/6 oracle self-check (0.00%% WER on identical text)\n'

  # 2. Negative control (planted wrong reference): WER > 0 and fails --max-wer 0.
  local r2
  r2=$(score_wer "The birch canoe slid on the smooth plank." "The wrong words appeared here completely" "false")
  local w2
  w2=$(printf '%s' "$r2" | awk '{print $5}')
  local gt0
  gt0=$(awk -v w="$w2" 'BEGIN { print (w + 0.0 > 0.0) ? 1 : 0 }')
  [ "$gt0" -eq 1 ] || die "self-test 2 (planted wrong ref) failed: got '$r2'"
  printf '  [PASS] 2/6 planted wrong reference produces WER > 0 (%s%%)\n' "$w2"

  # 3. Silence control: empty / [BLANK_AUDIO] -> 0.00%, hallucinated words -> 100.00%.
  local r3a r3b
  r3a=$(score_wer "" "[BLANK_AUDIO]" "true")
  r3b=$(score_wer "" "Thank you." "true")
  [ "$r3a" = "0 0 0 0 0.00" ] || die "self-test 3a (silence blank) failed: got '$r3a'"
  [ "$r3b" = "0 0 0 2 100.00" ] || die "self-test 3b (silence hallucination) failed: got '$r3b'"
  printf '  [PASS] 3/6 silence control (blank=0.00%%, hallucination=100.00%%)\n'

  # 4. Negative control (anti-vacuity): manifest with 0 clips must fail loudly.
  printf 'schema_version = 1\n' > "${tmp_dir}/empty.toml"
  if parse_clips_toml "${tmp_dir}/empty.toml" >/dev/null 2>&1; then
    die "self-test 4 (anti-vacuity) failed: empty manifest was accepted"
  fi
  printf '  [PASS] 4/6 anti-vacuity refuses 0-clip manifest\n'

  # 5. Negative control (SHA-256 mismatch): tampered clip must fail loudly.
  printf 'fake-wav-bytes' > "${tmp_dir}/clip.wav"
  if (verify_clip_sha256 "${tmp_dir}/clip.wav" "0000000000000000000000000000000000000000000000000000000000000000") >/dev/null 2>&1; then
    die "self-test 5 (sha256 mismatch) failed: tampered clip was accepted"
  fi
  printf '  [PASS] 5/6 SHA-256 mismatch refused loudly\n'

  # 6. End-to-end mock harness: PASS receipt, ratchet FAIL with exact message, and JSON backslash escaping.
  local esc
  esc=$(json_escape 'a\b"c')
  [ "$esc" = 'a\\b\"c' ] || die "self-test 6a (json_escape) failed: got '$esc'"
  if (verify_clip_sha256 "${tmp_dir}/does-not-exist.wav" "0000000000000000000000000000000000000000000000000000000000000000") >/dev/null 2>&1; then
    die "self-test 6b (missing file) failed: missing clip was accepted"
  fi
  local real_sha
  real_sha=$(sha256sum "${tmp_dir}/clip.wav" | awk '{print $1}')
  cat > "${tmp_dir}/mock_apr.sh" <<'MOCK'
#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--output-file" ]; then out="$2"; shift 2; else shift; fi
done
printf 'expected reference words\n' > "$out"
MOCK
  chmod +x "${tmp_dir}/mock_apr.sh"
  printf 'dummy-model' > "${tmp_dir}/dummy.apr"
  cat > "${tmp_dir}/good_ref.toml" <<TOML
schema_version = 1
[[clips]]
id = "mock-clip"
path = "${tmp_dir}/clip.wav"
sha256 = "${real_sha}"
reference = "expected reference words"
expect_empty = false
TOML
  "$0" --clips "${tmp_dir}/good_ref.toml" --engines whisper-apr \
      --apr-bin "${tmp_dir}/mock_apr.sh" --apr-model "${tmp_dir}/dummy.apr" \
      --out "${tmp_dir}/out_good" --max-wer 0 >/dev/null 2>&1 \
    || die "self-test 6c (e2e mock pass) failed"
  grep -q '"oracle_self_check":"PASS"' "${tmp_dir}/out_good/receipt.json" \
    || die "self-test 6c missing oracle_self_check PASS in receipt"
  grep -q '"pooled_wer_pct":0.00' "${tmp_dir}/out_good/receipt.json" \
    || die "self-test 6c missing pooled_wer_pct 0.00 in receipt"

  cat > "${tmp_dir}/bad_ref.toml" <<TOML
schema_version = 1
[[clips]]
id = "mock-clip"
path = "${tmp_dir}/clip.wav"
sha256 = "${real_sha}"
reference = "completely different reference"
expect_empty = false
TOML
  local ratchet_err=""
  if ratchet_err=$("$0" --clips "${tmp_dir}/bad_ref.toml" --engines whisper-apr \
      --apr-bin "${tmp_dir}/mock_apr.sh" --apr-model "${tmp_dir}/dummy.apr" \
      --out "${tmp_dir}/out_bad" --max-wer 0 2>&1); then
    die "self-test 6d (ratchet gate) failed: planted mismatch passed --max-wer 0"
  fi
  case "$ratchet_err" in
    *"WER ratchet FAILED"*) ;;
    *) die "self-test 6d failed for wrong reason: $ratchet_err" ;;
  esac
  printf '  [PASS] 6/6 json_escape, missing file, e2e receipt PASS, and exact WER ratchet FAIL\n'
  printf 'All 6 CRUX-WER self-tests PASSED.\n'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --clips)
      [ $# -ge 2 ] || die "--clips requires an argument"
      CLIPS_FILE="$2"; shift 2 ;;
    --engines)
      [ $# -ge 2 ] || die "--engines requires an argument"
      ENGINES="$2"; shift 2 ;;
    --out)
      [ $# -ge 2 ] || die "--out requires an argument"
      OUT_DIR="$2"; shift 2 ;;
    --apr-bin)
      [ $# -ge 2 ] || die "--apr-bin requires an argument"
      APR_BIN="$2"; shift 2 ;;
    --apr-model)
      [ $# -ge 2 ] || die "--apr-model requires an argument"
      APR_MODEL="$2"; shift 2 ;;
    --cpp-bin)
      [ $# -ge 2 ] || die "--cpp-bin requires an argument"
      CPP_BIN="$2"; shift 2 ;;
    --cpp-model)
      [ $# -ge 2 ] || die "--cpp-model requires an argument"
      CPP_MODEL="$2"; shift 2 ;;
    --gpu)
      USE_GPU=1; shift ;;
    --max-wer)
      [ $# -ge 2 ] || die "--max-wer requires an argument"
      MAX_WER="$2"; shift 2 ;;
    --self-test)
      SELF_TEST=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      die "unknown option: $1" ;;
  esac
done

if [ "$SELF_TEST" -eq 1 ]; then
  run_self_test
  exit 0
fi

run_harness
