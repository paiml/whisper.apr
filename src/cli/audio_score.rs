//! Uniform grammar pre-act audio readiness score (`whisper-apr audio score`, #161 UG-S3).
//!
//! Computes deterministic 0-to-100 per-dimension scores directly from the
//! `whisper-apr audio comply` ledger under schema `paiml-score/v1`:
//! - Deleting content from a passing fixture cannot raise any score.
//! - Any unmeasured dimension scores `0` (`measured: false`).
//! - Exit codes align to `0` (pass), `1` (fail), `2` (no verdict / unmeasured),
//!   and `3` (contract or self-test broken).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

use crate::cli::args::Args;
use crate::cli::audio_comply::{
    build_self_test_valid_apr, build_self_test_valid_wav, evaluate_comply_with_mask,
    is_rule_measured, AudioComplyArgs, ComplyEnv, ComplyReport, ComplyVerdict, ComplyViolation,
    CANONICAL_RULE_IDS,
};
use crate::cli::commands::{CliError, CliResult, CommandResult};
use crate::cli::surface::SurfaceFormat;

/// Monotonic counter to guarantee unique temporary directories during `--self-test`.
static SCORE_SELF_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

/// Arguments for `whisper-apr audio score`.
///
/// Per uniform grammar UG-S6, no flag may disable or weaken any rule.
#[derive(clap::Args, Debug, Clone)]
pub struct AudioScoreArgs {
    /// Target audio file to score (omit with `--self-test`).
    pub target: Option<PathBuf>,

    /// Path to the `.apr` model file to validate against the model contract.
    #[arg(long)]
    pub model: Option<PathBuf>,

    /// Planned output file path (validated without creating or writing).
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,

    /// Planned transcript output format (`txt`, `srt`, `vtt`, `json`, `json-full`, `csv`, `lrc`, `wts`, `md`).
    #[arg(long = "output-format", default_value = "txt")]
    pub output_format: String,

    /// Evaluate the GPU upload memory plan instead of CPU resident memory.
    #[arg(long)]
    pub gpu: bool,

    /// Output format (`human` or `json`).
    #[arg(long, value_enum, default_value_t = SurfaceFormat::Human)]
    pub format: SurfaceFormat,

    /// Run built-in scoring self-test against good, truncated, and unmeasured fixtures.
    #[arg(long)]
    pub self_test: bool,
}

impl AudioScoreArgs {
    /// Convert into [`AudioComplyArgs`] so scoring reads the exact comply ledger.
    #[must_use]
    pub fn to_comply_args(&self) -> AudioComplyArgs {
        AudioComplyArgs {
            target: self.target.clone(),
            model: self.model.clone(),
            output: self.output.clone(),
            output_format: self.output_format.clone(),
            gpu: self.gpu,
            format: self.format,
            self_test: false,
        }
    }
}

/// Score for a single uniform-grammar dimension (`0..=100`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScoreDimension {
    /// Stable dimension identifier matching the `comply` rule id.
    pub dimension: String,
    /// Achieved score (`0..=100`); always `0` when `measured == false`.
    pub score: u8,
    /// Maximum possible score (`100`).
    pub max_score: u8,
    /// Whether this dimension was actually measured.
    pub measured: bool,
    /// Whether this dimension passed its contract.
    pub passed: bool,
    /// Deterministic human-readable detail from the comply ledger.
    pub detail: String,
}

/// Deterministic `paiml-score/v1` report emitted by `whisper-apr audio score`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScoreReport {
    /// Schema identifier (`paiml-score/v1`).
    pub schema: String,
    /// Tool binary name (`whisper-apr`).
    pub tool: String,
    /// Crate version.
    pub version: String,
    /// Uniform grammar noun (`audio`).
    pub noun: String,
    /// Uniform grammar verb (`score`).
    pub verb: String,
    /// Target description.
    pub target: String,
    /// Overall verdict aligned to `0`/`1`/`2`/`3`.
    pub verdict: ComplyVerdict,
    /// Aligned uniform grammar exit code (`0`, `1`, `2`, or `3`).
    pub exit_code: u8,
    /// Aggregate integer score (`0..=100`) across all four canonical dimensions.
    pub overall_score: u8,
    /// Maximum possible aggregate score (`100`).
    pub max_score: u8,
    /// Per-dimension scores in canonical order.
    pub dimensions: Vec<ScoreDimension>,
    /// Violations carried directly from the `comply` ledger.
    pub violations: Vec<ComplyViolation>,
    /// Checks that only the transcription act itself can judge (UG-S4).
    pub after_act: Vec<String>,
}

fn unmeasured_dimension(id: &str, detail: &str) -> ScoreDimension {
    ScoreDimension {
        dimension: id.to_string(),
        score: 0,
        max_score: 100,
        measured: false,
        passed: false,
        detail: detail.to_string(),
    }
}

fn dimension_from_comply(comply: &ComplyReport, id: &str) -> ScoreDimension {
    if comply.verdict == ComplyVerdict::NoVerdict {
        return unmeasured_dimension(id, "not measured (no verdict)");
    }
    let Some(rule) = comply.rules.iter().find(|r| r.rule_id == id) else {
        return unmeasured_dimension(id, "not measured (absent from comply ledger)");
    };
    let measured = is_rule_measured(rule);
    let passed = measured && rule.passed;
    let score = if passed { 100 } else { 0 };
    ScoreDimension {
        dimension: id.to_string(),
        score,
        max_score: 100,
        measured,
        passed,
        detail: rule.detail.clone(),
    }
}

fn resolve_score_verdict(
    comply: &ComplyReport,
    dimensions: &[ScoreDimension],
) -> (ComplyVerdict, u8) {
    if comply.verdict == ComplyVerdict::Broken {
        return (ComplyVerdict::Broken, 3);
    }
    if comply.verdict == ComplyVerdict::NoVerdict {
        return (ComplyVerdict::NoVerdict, 2);
    }
    if !comply.violations.is_empty() || comply.exit_code == 1 {
        return (ComplyVerdict::Fail, 1);
    }
    if dimensions.iter().any(|d| !d.measured) {
        return (ComplyVerdict::NoVerdict, 2);
    }
    (ComplyVerdict::Pass, 0)
}

/// Compute a deterministic `paiml-score/v1` report from a [`ComplyReport`] ledger.
#[must_use]
pub fn score_from_comply(comply: &ComplyReport) -> ScoreReport {
    let dimensions: Vec<ScoreDimension> = CANONICAL_RULE_IDS
        .iter()
        .map(|id| dimension_from_comply(comply, id))
        .collect();
    let total: u32 = dimensions.iter().map(|d| u32::from(d.score)).sum();
    let overall_score = (total / (CANONICAL_RULE_IDS.len() as u32)) as u8;
    let (verdict, exit_code) = resolve_score_verdict(comply, &dimensions);

    ScoreReport {
        schema: "paiml-score/v1".to_string(),
        tool: comply.tool.clone(),
        version: comply.version.clone(),
        noun: comply.noun.clone(),
        verb: "score".to_string(),
        target: comply.target.clone(),
        verdict,
        exit_code,
        overall_score,
        max_score: 100,
        dimensions,
        violations: comply.violations.clone(),
        after_act: comply.after_act.clone(),
    }
}

/// Evaluate `whisper-apr audio score` with an explicit rule mask (used by
/// falsification tests to prove reverting any rule turns `--self-test` red).
pub(crate) fn evaluate_score_with_mask(
    args: &AudioScoreArgs,
    env: ComplyEnv,
    enabled_rules: [bool; 4],
) -> ScoreReport {
    let comply = evaluate_comply_with_mask(&args.to_comply_args(), env, enabled_rules);
    score_from_comply(&comply)
}

/// Evaluate `whisper-apr audio score` against a target with all rules active.
#[must_use]
pub fn evaluate_score(args: &AudioScoreArgs, env: ComplyEnv) -> ScoreReport {
    evaluate_score_with_mask(args, env, [true, true, true, true])
}

/// RAII temporary directory for score `--self-test` fixtures.
struct ScoreSelfTestDir(PathBuf);

impl ScoreSelfTestDir {
    fn create() -> CliResult<Self> {
        let seq = SCORE_SELF_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "whisper-apr-score-selftest-{}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).map_err(|e| {
            CliError::WriteError(format!(
                "failed to create score self-test directory '{}': {e}",
                dir.display()
            ))
        })?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScoreSelfTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ScoreSelfTestFixtures {
    _dir: ScoreSelfTestDir,
    good_apr: PathBuf,
    trunc_apr: PathBuf,
    missing_apr: PathBuf,
    good_wav: PathBuf,
    trunc_wav: PathBuf,
    missing_wav: PathBuf,
    good_out: PathBuf,
}

impl ScoreSelfTestFixtures {
    fn setup() -> Result<Self, String> {
        let dir = ScoreSelfTestDir::create().map_err(|e| e.to_string())?;
        let good_apr_bytes = build_self_test_valid_apr().map_err(|e| e.to_string())?;
        let good_wav_bytes = build_self_test_valid_wav();

        let trunc_apr_bytes = &good_apr_bytes[..good_apr_bytes.len() / 2];
        let trunc_wav_bytes = &good_wav_bytes[..20.min(good_wav_bytes.len())];

        let good_apr = dir.path().join("good.apr");
        let trunc_apr = dir.path().join("truncated.apr");
        let missing_apr = dir.path().join("missing.apr");
        let good_wav = dir.path().join("good.wav");
        let trunc_wav = dir.path().join("truncated.wav");
        let missing_wav = dir.path().join("missing.wav");
        let good_out = dir.path().join("transcript.txt");

        for (path, data) in [
            (&good_apr, good_apr_bytes.as_slice()),
            (&trunc_apr, trunc_apr_bytes),
            (&good_wav, good_wav_bytes.as_slice()),
            (&trunc_wav, trunc_wav_bytes),
        ] {
            std::fs::write(path, data)
                .map_err(|e| format!("failed to write fixture '{}': {e}", path.display()))?;
        }

        Ok(Self {
            _dir: dir,
            good_apr,
            trunc_apr,
            missing_apr,
            good_wav,
            trunc_wav,
            missing_wav,
            good_out,
        })
    }
}

fn push_self_test_check(
    dimensions: &mut Vec<ScoreDimension>,
    violations: &mut Vec<ComplyViolation>,
    id: &str,
    ok: bool,
    pass_msg: &str,
    fail_msg: String,
) {
    if ok {
        dimensions.push(ScoreDimension {
            dimension: id.to_string(),
            score: 100,
            max_score: 100,
            measured: true,
            passed: true,
            detail: pass_msg.to_string(),
        });
    } else {
        dimensions.push(ScoreDimension {
            dimension: id.to_string(),
            score: 0,
            max_score: 100,
            measured: true,
            passed: false,
            detail: fail_msg.clone(),
        });
        violations.push(ComplyViolation {
            rule_id: id.to_string(),
            message: fail_msg,
        });
    }
}

fn find_dim<'a>(report: &'a ScoreReport, id: &str) -> Option<&'a ScoreDimension> {
    report.dimensions.iter().find(|d| d.dimension == id)
}

fn check_good_and_audio_deletion(
    fixtures: &ScoreSelfTestFixtures,
    good_args: &AudioScoreArgs,
    ample_mem: ComplyEnv,
    enabled_rules: [bool; 4],
    dimensions: &mut Vec<ScoreDimension>,
    violations: &mut Vec<ComplyViolation>,
) -> u8 {
    let good = evaluate_score_with_mask(good_args, ample_mem, enabled_rules);
    let good_ok = good.exit_code == 0
        && good.overall_score == 100
        && good.dimensions.iter().all(|d| d.measured && d.score == 100);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_good_fixture",
        good_ok,
        "good fixture scored 100/100 across all 4 measured dimensions",
        format!(
            "expected good fixture score=100 exit=0, got score={} exit={} dims={:?}",
            good.overall_score, good.exit_code, good.dimensions
        ),
    );

    let trunc_wav_rep = evaluate_score_with_mask(
        &AudioScoreArgs {
            target: Some(fixtures.trunc_wav.clone()),
            ..good_args.clone()
        },
        ample_mem,
        enabled_rules,
    );
    let missing_wav_rep = evaluate_score_with_mask(
        &AudioScoreArgs {
            target: Some(fixtures.missing_wav.clone()),
            ..good_args.clone()
        },
        ample_mem,
        enabled_rules,
    );
    let audio_del_ok = trunc_wav_rep.overall_score < good.overall_score
        && missing_wav_rep.overall_score < good.overall_score
        && find_dim(&trunc_wav_rep, "audio_input").is_some_and(|d| d.score == 0)
        && find_dim(&missing_wav_rep, "audio_input").is_some_and(|d| d.score == 0);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_audio_deletion_monotonic",
        audio_del_ok,
        "deleting or truncating audio lowered audio_input to 0 and overall_score < 100",
        format!(
            "expected truncated/missing audio to lower score, got trunc={} missing={}",
            trunc_wav_rep.overall_score, missing_wav_rep.overall_score
        ),
    );
    good.overall_score
}

fn check_model_deletion(
    fixtures: &ScoreSelfTestFixtures,
    good_args: &AudioScoreArgs,
    good_score: u8,
    ample_mem: ComplyEnv,
    enabled_rules: [bool; 4],
    dimensions: &mut Vec<ScoreDimension>,
    violations: &mut Vec<ComplyViolation>,
) {
    let trunc_apr_rep = evaluate_score_with_mask(
        &AudioScoreArgs {
            model: Some(fixtures.trunc_apr.clone()),
            ..good_args.clone()
        },
        ample_mem,
        enabled_rules,
    );
    let missing_apr_rep = evaluate_score_with_mask(
        &AudioScoreArgs {
            model: Some(fixtures.missing_apr.clone()),
            ..good_args.clone()
        },
        ample_mem,
        enabled_rules,
    );
    let model_del_ok = trunc_apr_rep.overall_score < good_score
        && missing_apr_rep.overall_score < good_score
        && find_dim(&trunc_apr_rep, "model_contract").is_some_and(|d| d.score == 0)
        && find_dim(&missing_apr_rep, "memory_plan").is_some_and(|d| !d.measured && d.score == 0);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_model_deletion_monotonic",
        model_del_ok,
        "deleting or truncating model lowered model_contract to 0 and left memory_plan unmeasured=0",
        format!(
            "expected truncated/missing model to lower score, got trunc={} missing={}",
            trunc_apr_rep.overall_score, missing_apr_rep.overall_score
        ),
    );
}

fn check_memory_self_test_cases(
    good_args: &AudioScoreArgs,
    enabled_rules: [bool; 4],
    dimensions: &mut Vec<ScoreDimension>,
    violations: &mut Vec<ComplyViolation>,
) {
    let unmeasured_env = ComplyEnv {
        available_memory_bytes: None,
    };
    let unmeasured_rep = evaluate_score_with_mask(good_args, unmeasured_env, enabled_rules);
    let unmeasured_ok = unmeasured_rep.verdict == ComplyVerdict::NoVerdict
        && unmeasured_rep.exit_code == 2
        && find_dim(&unmeasured_rep, "memory_plan").is_some_and(|d| !d.measured && d.score == 0);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_unmeasured_scores_zero",
        unmeasured_ok,
        "unmeasured memory_plan scored 0 with exit code 2 (no_verdict)",
        format!(
            "expected unmeasured memory_plan=0 exit=2, got exit={} dims={:?}",
            unmeasured_rep.exit_code, unmeasured_rep.dimensions
        ),
    );

    let tiny_mem = ComplyEnv {
        available_memory_bytes: Some(1024),
    };
    let mem_fail_rep = evaluate_score_with_mask(good_args, tiny_mem, enabled_rules);
    let mem_fail_ok = mem_fail_rep.exit_code == 1
        && find_dim(&mem_fail_rep, "memory_plan").is_some_and(|d| d.measured && d.score == 0);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_memory_overflow_fault",
        mem_fail_ok,
        "memory overflow scored memory_plan=0 with exit code 1",
        format!(
            "expected memory overflow exit=1 memory_plan=0, got exit={} dims={:?}",
            mem_fail_rep.exit_code, mem_fail_rep.dimensions
        ),
    );
}

fn check_output_and_empty_cases(
    good_args: &AudioScoreArgs,
    ample_mem: ComplyEnv,
    enabled_rules: [bool; 4],
    dimensions: &mut Vec<ScoreDimension>,
    violations: &mut Vec<ComplyViolation>,
) {
    let bad_out_rep = evaluate_score_with_mask(
        &AudioScoreArgs {
            output_format: "bogus".to_string(),
            ..good_args.clone()
        },
        ample_mem,
        enabled_rules,
    );
    let out_fail_ok = bad_out_rep.exit_code == 1
        && find_dim(&bad_out_rep, "output_contract").is_some_and(|d| d.measured && d.score == 0);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_output_contract_fault",
        out_fail_ok,
        "invalid output format scored output_contract=0 with exit code 1",
        format!(
            "expected output fault exit=1 output_contract=0, got exit={} dims={:?}",
            bad_out_rep.exit_code, bad_out_rep.dimensions
        ),
    );

    let empty_rep = evaluate_score_with_mask(
        &AudioScoreArgs {
            target: None,
            model: None,
            output: None,
            output_format: "txt".to_string(),
            gpu: false,
            format: SurfaceFormat::Json,
            self_test: false,
        },
        ample_mem,
        enabled_rules,
    );
    let empty_ok = empty_rep.exit_code == 2
        && empty_rep.overall_score == 0
        && empty_rep
            .dimensions
            .iter()
            .all(|d| !d.measured && d.score == 0);
    push_self_test_check(
        dimensions,
        violations,
        "self_test_empty_target",
        empty_ok,
        "empty target scored 0 across all 4 unmeasured dimensions with exit code 2",
        format!(
            "expected empty target exit=2 score=0, got exit={} score={}",
            empty_rep.exit_code, empty_rep.overall_score
        ),
    );
}

/// Run the score self-test with an explicit rule mask (proves reverting any
/// single compliance rule turns `--self-test` red).
pub(crate) fn run_score_self_test_with_mask(enabled_rules: [bool; 4]) -> ScoreReport {
    let fixtures = match ScoreSelfTestFixtures::setup() {
        Ok(f) => f,
        Err(message) => {
            return ScoreReport {
                schema: "paiml-score/v1".to_string(),
                tool: "whisper-apr".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                noun: "audio".to_string(),
                verb: "score".to_string(),
                target: "self-test".to_string(),
                verdict: ComplyVerdict::Broken,
                exit_code: 3,
                overall_score: 0,
                max_score: 100,
                dimensions: Vec::new(),
                violations: vec![ComplyViolation {
                    rule_id: "self_test_setup".to_string(),
                    message,
                }],
                after_act: vec!["transcription_wer".to_string(), "rtf_latency".to_string()],
            };
        }
    };

    let ample_mem = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };
    let good_args = AudioScoreArgs {
        target: Some(fixtures.good_wav.clone()),
        model: Some(fixtures.good_apr.clone()),
        output: Some(fixtures.good_out.clone()),
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };

    let mut dimensions = Vec::with_capacity(7);
    let mut violations = Vec::new();
    let good_score = check_good_and_audio_deletion(
        &fixtures,
        &good_args,
        ample_mem,
        enabled_rules,
        &mut dimensions,
        &mut violations,
    );
    check_model_deletion(
        &fixtures,
        &good_args,
        good_score,
        ample_mem,
        enabled_rules,
        &mut dimensions,
        &mut violations,
    );
    check_memory_self_test_cases(&good_args, enabled_rules, &mut dimensions, &mut violations);
    check_output_and_empty_cases(
        &good_args,
        ample_mem,
        enabled_rules,
        &mut dimensions,
        &mut violations,
    );

    let (verdict, exit_code, overall_score) = if violations.is_empty() {
        (ComplyVerdict::Pass, 0, 100)
    } else {
        (ComplyVerdict::Broken, 3, 0)
    };

    ScoreReport {
        schema: "paiml-score/v1".to_string(),
        tool: "whisper-apr".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        noun: "audio".to_string(),
        verb: "score".to_string(),
        target: "self-test".to_string(),
        verdict,
        exit_code,
        overall_score,
        max_score: 100,
        dimensions,
        violations,
        after_act: vec!["transcription_wer".to_string(), "rtf_latency".to_string()],
    }
}

/// Run the built-in `--self-test` suite with all compliance rules enabled.
#[must_use]
pub fn run_score_self_test() -> ScoreReport {
    run_score_self_test_with_mask([true, true, true, true])
}

/// Render a [`ScoreReport`] as deterministic pretty-printed JSON (`paiml-score/v1`).
///
/// # Errors
/// Returns `CliError::InvalidArgument` if JSON serialization fails.
pub fn render_score_json(report: &ScoreReport) -> CliResult<String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| CliError::InvalidArgument(format!("failed to serialize score report: {e}")))
}

/// Render a [`ScoreReport`] as a deterministic human-readable report.
#[must_use]
pub fn render_score_human(report: &ScoreReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} {} {} {} (schema: {}, score: {}/{}, verdict: {}, exit_code: {}, target: {})",
        report.tool,
        report.version,
        report.noun,
        report.verb,
        report.schema,
        report.overall_score,
        report.max_score,
        report.verdict.as_str(),
        report.exit_code,
        if report.target.is_empty() {
            "<empty>"
        } else {
            &report.target
        }
    );
    for dim in &report.dimensions {
        let state = if !dim.measured {
            "UNMEASURED"
        } else if dim.passed {
            "PASS"
        } else {
            "FAIL"
        };
        let _ = writeln!(
            out,
            "  [{state:<10}] {:<24} {:>3}/{:<3} {}",
            dim.dimension, dim.score, dim.max_score, dim.detail
        );
    }
    if !report.violations.is_empty() {
        let _ = writeln!(out, "Violations ({}):", report.violations.len());
        for v in &report.violations {
            let _ = writeln!(out, "  - {}: {}", v.rule_id, v.message);
        }
    }
    out
}

/// Execute `whisper-apr audio score`.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if JSON serialization fails.
pub fn run_audio_score(args: &AudioScoreArgs, global: &Args) -> CliResult<CommandResult> {
    let report = if args.self_test {
        run_score_self_test()
    } else {
        evaluate_score(args, ComplyEnv::live())
    };

    let use_json = args.format == SurfaceFormat::Json || global.json;
    let rendered = if use_json {
        render_score_json(&report)?
    } else {
        render_score_human(&report)
    };

    println!("{rendered}");
    let res = if report.exit_code == 0 {
        CommandResult::success(rendered).with_exit_code(0)
    } else {
        CommandResult::failure(rendered).with_exit_code(report.exit_code)
    };
    Ok(res)
}

#[cfg(test)]
#[path = "audio_score_tests.rs"]
mod tests;
