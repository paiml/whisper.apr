//! Forced-alignment CLI subcommand (`whisper-apr align`, #236).
//!
//! Validates alignment CLI flags, loads reference text and 16 kHz mono audio,
//! delegates alignment through [`run_align_with_runner`], serializes the
//! [`AlignReport`] to deterministic JSON, and maps results to the documented
//! exit codes (`0` = all aligned, `1` = unclear/missing, `2` = invalid/error).

use std::io::{self, Write as IoWrite};
use std::path::{Path, PathBuf};

use clap::Parser;

use crate::cli::args::Args;
use crate::cli::commands::{load_audio_samples, CliError, CliResult, CommandResult};
use crate::error::WhisperResult;
#[cfg(feature = "std")]
use crate::timestamps::alignment::align_long::AlignLongConfig;
use crate::timestamps::alignment::align_output::{AlignReport, AlignThresholds};
#[cfg(feature = "std")]
use crate::timestamps::alignment::teacher_force::TeacherForceConfig;
#[cfg(feature = "std")]
use crate::WhisperApr;

/// Standard Whisper audio sample rate in Hz (`16_000`).
pub const ALIGN_SAMPLE_RATE: u32 = 16_000;
/// Maximum samples in a single 30-second Whisper alignment window (`480_000`).
pub const MAX_WINDOW_SAMPLES: usize = 30 * (ALIGN_SAMPLE_RATE as usize);
/// Default alignment window duration in seconds (`30.0`).
pub const DEFAULT_WINDOW_SECS: f32 = 30.0;
/// Maximum alignment window duration in seconds (`30.0`).
pub const MAX_WINDOW_SECS: f32 = 30.0;
/// Default overlap between consecutive alignment windows in seconds (`2.0`).
pub const DEFAULT_OVERLAP_SECS: f32 = 2.0;
/// Default minimum log-probability score for `Aligned` classification (`-1.0`).
pub const DEFAULT_MIN_ALIGNED_SCORE: f32 = -1.0;
/// Default minimum `score - best_other_score` margin for `Aligned` (`0.2`).
pub const DEFAULT_MIN_MARGIN: f32 = 0.2;
/// Default minimum log-probability score for `Unclear`; below this is `Missing` (`-5.0`).
pub const DEFAULT_MIN_UNCLEAR_SCORE: f32 = -5.0;
/// Default RMS frame energy threshold for speech presence and extra spans (`0.05`).
pub const DEFAULT_ENERGY_THRESHOLD: f32 = 0.05;
/// Default integer DTW cost scale (`10_000`).
pub const DEFAULT_COST_SCALE: i64 = 10_000;

/// Arguments for the `align` forced-alignment subcommand (#236).
#[derive(Parser, Debug, Clone, PartialEq)]
pub struct AlignArgs {
    /// Input audio file (WAV or supported audio format; decoded to 16 kHz mono).
    #[arg(long)]
    pub audio: PathBuf,

    /// Known reference text to align against the audio (mutually exclusive with `--text-file`).
    #[arg(long, conflicts_with = "text_file")]
    pub text: Option<String>,

    /// Path to a UTF-8 file containing the known reference text (mutually exclusive with `--text`).
    #[arg(long, conflicts_with = "text")]
    pub text_file: Option<PathBuf>,

    /// Path to a local `.apr` Whisper model file.
    #[arg(long)]
    pub model_path: Option<PathBuf>,

    /// Optional ISO-639-1 language code (e.g. `en`, `es`); defaults to `"en"`.
    #[arg(short, long)]
    pub language: Option<String>,

    /// Alignment window duration in seconds (`0 < window_secs <= 30.0`).
    #[arg(long, default_value_t = DEFAULT_WINDOW_SECS, allow_hyphen_values = true)]
    pub window_secs: f32,

    /// Overlap between consecutive windows in seconds (`0 <= overlap_secs < window_secs`).
    #[arg(long, default_value_t = DEFAULT_OVERLAP_SECS, allow_hyphen_values = true)]
    pub overlap_secs: f32,

    /// Output file path for the deterministic JSON alignment report (default: stdout).
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Minimum log-probability score required for `aligned` classification.
    #[arg(long, default_value_t = DEFAULT_MIN_ALIGNED_SCORE, allow_hyphen_values = true)]
    pub min_aligned_score: f32,

    /// Minimum `score - best_other_score` margin required for `aligned` classification.
    #[arg(long, default_value_t = DEFAULT_MIN_MARGIN, allow_hyphen_values = true)]
    pub min_margin: f32,

    /// Minimum log-probability score for `unclear`; below this is `missing`.
    #[arg(long, default_value_t = DEFAULT_MIN_UNCLEAR_SCORE, allow_hyphen_values = true)]
    pub min_unclear_score: f32,

    /// RMS frame energy threshold for speech presence and unmatched extra-span detection.
    #[arg(long, default_value_t = DEFAULT_ENERGY_THRESHOLD, allow_hyphen_values = true)]
    pub energy_threshold: f32,
}

/// Validated sample-level windowing parameters derived from CLI second flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedWindow {
    /// Window length in 16 kHz samples (`1..=MAX_WINDOW_SAMPLES`).
    pub window_samples: usize,
    /// Overlap length in 16 kHz samples (`< window_samples`).
    pub overlap_samples: usize,
}

/// Validate `window_secs` and `overlap_secs` and convert to 16 kHz sample counts.
///
/// Enforces finite values, `0 < window_secs <= 30.0`, `0 <= overlap_secs < window_secs`,
/// and non-degenerate rounded sample counts (`1 <= window_samples <= MAX_WINDOW_SAMPLES`
/// and `overlap_samples < window_samples`).
pub fn validate_window_secs(window_secs: f32, overlap_secs: f32) -> CliResult<ValidatedWindow> {
    if !window_secs.is_finite() || window_secs <= 0.0 || window_secs > MAX_WINDOW_SECS {
        return Err(CliError::InvalidArgument(format!(
            "--window-secs must be finite and in (0, {MAX_WINDOW_SECS}], got {window_secs}"
        )));
    }
    if !overlap_secs.is_finite() || overlap_secs < 0.0 || overlap_secs >= window_secs {
        return Err(CliError::InvalidArgument(format!(
            "--overlap-secs must be finite and in [0, window_secs), got {overlap_secs} (window_secs={window_secs})"
        )));
    }
    let sr = f64::from(ALIGN_SAMPLE_RATE);
    let window_samples = (f64::from(window_secs) * sr).round() as usize;
    let overlap_samples = (f64::from(overlap_secs) * sr).round() as usize;
    if window_samples == 0 || window_samples > MAX_WINDOW_SAMPLES {
        return Err(CliError::InvalidArgument(format!(
            "--window-secs ({window_secs}) converts to out-of-range sample count {window_samples}"
        )));
    }
    if overlap_samples >= window_samples {
        return Err(CliError::InvalidArgument(format!(
            "--overlap-secs ({overlap_secs}) converts to {overlap_samples} samples, which is not less than window_samples ({window_samples})"
        )));
    }
    Ok(ValidatedWindow {
        window_samples,
        overlap_samples,
    })
}

/// Validate classification and energy thresholds from [`AlignArgs`].
pub fn validate_thresholds(args: &AlignArgs) -> CliResult<AlignThresholds> {
    if !args.min_aligned_score.is_finite() {
        return Err(CliError::InvalidArgument(format!(
            "--min-aligned-score must be finite, got {}",
            args.min_aligned_score
        )));
    }
    if !args.min_margin.is_finite() {
        return Err(CliError::InvalidArgument(format!(
            "--min-margin must be finite, got {}",
            args.min_margin
        )));
    }
    if !args.min_unclear_score.is_finite() {
        return Err(CliError::InvalidArgument(format!(
            "--min-unclear-score must be finite, got {}",
            args.min_unclear_score
        )));
    }
    if args.min_unclear_score > args.min_aligned_score {
        return Err(CliError::InvalidArgument(format!(
            "--min-unclear-score ({}) must be <= --min-aligned-score ({})",
            args.min_unclear_score, args.min_aligned_score
        )));
    }
    if !args.energy_threshold.is_finite() || args.energy_threshold < 0.0 {
        return Err(CliError::InvalidArgument(format!(
            "--energy-threshold must be finite and >= 0.0, got {}",
            args.energy_threshold
        )));
    }
    Ok(AlignThresholds {
        min_aligned_score: args.min_aligned_score,
        min_margin: args.min_margin,
        min_unclear_score: args.min_unclear_score,
    })
}

/// Build a validated [`TeacherForceConfig`] from [`AlignArgs`].
#[cfg(feature = "std")]
pub fn build_teacher_force_config(args: &AlignArgs) -> CliResult<TeacherForceConfig> {
    let thresholds = validate_thresholds(args)?;
    Ok(TeacherForceConfig {
        alignment_heads: Vec::new(),
        thresholds,
        energy_threshold: args.energy_threshold,
        cost_scale: DEFAULT_COST_SCALE,
    })
}

/// Build a validated [`AlignLongConfig`] from [`AlignArgs`] and [`ValidatedWindow`].
#[cfg(feature = "std")]
pub fn build_align_long_config(
    args: &AlignArgs,
    win: ValidatedWindow,
) -> CliResult<AlignLongConfig> {
    Ok(AlignLongConfig {
        window_samples: win.window_samples,
        overlap_samples: win.overlap_samples,
        language: args.language.as_deref().map(|s| s.trim().to_string()),
        teacher_force: build_teacher_force_config(args)?,
    })
}

/// Resolve reference text from either `--text` or `--text-file` (mutually exclusive, non-empty).
pub fn resolve_reference_text(args: &AlignArgs) -> CliResult<String> {
    let raw = match (&args.text, &args.text_file) {
        (Some(_), Some(_)) => {
            return Err(CliError::InvalidArgument(
                "specify either --text or --text-file, not both".into(),
            ));
        }
        (None, None) => {
            return Err(CliError::InvalidArgument(
                "must specify either --text or --text-file".into(),
            ));
        }
        (Some(inline), None) => inline.clone(),
        (None, Some(path)) => {
            if !path.exists() {
                return Err(CliError::FileNotFound(path.display().to_string()));
            }
            crate::cli::fs_io::read_to_string(path)?
        }
    };
    if raw.split_whitespace().next().is_none() {
        return Err(CliError::InvalidArgument(
            "reference text must contain at least one non-whitespace word".into(),
        ));
    }
    Ok(raw)
}

/// Validate all [`AlignArgs`] fields and file preconditions.
pub fn validate_align_args(
    args: &AlignArgs,
) -> CliResult<(ValidatedWindow, AlignThresholds, String)> {
    let window = validate_window_secs(args.window_secs, args.overlap_secs)?;
    let thresholds = validate_thresholds(args)?;
    if let Some(lang) = &args.language {
        if lang.trim().is_empty() {
            return Err(CliError::InvalidArgument(
                "--language must not be empty".into(),
            ));
        }
    }
    let known_text = resolve_reference_text(args)?;
    if !args.audio.exists() {
        return Err(CliError::FileNotFound(args.audio.display().to_string()));
    }
    if let Some(model_path) = &args.model_path {
        if !model_path.exists() {
            return Err(CliError::FileNotFound(model_path.display().to_string()));
        }
    }
    Ok((window, thresholds, known_text))
}

/// Map an `align` command execution result to its documented process exit code:
/// - `0`: all reference words are `aligned`
/// - `1`: valid report with empty words or at least one `unclear` or `missing` word
/// - `2`: invalid arguments, I/O error, alignment error, or invalid report
#[must_use]
pub fn align_exit_code(result: &CliResult<CommandResult>) -> u8 {
    match result {
        Ok(res) => res.exit_code.unwrap_or(u8::from(!res.success)),
        Err(_) => 2,
    }
}

fn write_align_output_to<W: IoWrite>(
    json: &str,
    output_path: Option<&Path>,
    global: &Args,
    mut writer: W,
) -> CliResult<()> {
    let payload = if json.ends_with('\n') {
        json.to_string()
    } else {
        format!("{json}\n")
    };
    if let Some(path) = output_path {
        crate::cli::fs_io::write_bytes(path, &payload)?;
        if global.verbose && !global.quiet {
            eprintln!("[INFO] Alignment report written to: {}", path.display());
        }
    } else {
        writer.write_all(payload.as_bytes())?;
        writer.flush()?;
    }
    Ok(())
}

/// Validated alignment inputs loaded exactly once before model loading.
struct PreparedAlignInput {
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    window: ValidatedWindow,
    known_text: String,
    samples: Vec<f32>,
}

fn prepare_align_input(args: &AlignArgs) -> CliResult<PreparedAlignInput> {
    let (window, _thresholds, known_text) = validate_align_args(args)?;
    let audio_bytes = crate::cli::fs_io::read_bytes(&args.audio)?;
    let samples = load_audio_samples(&args.audio, &audio_bytes)?;
    if samples.is_empty() {
        return Err(CliError::InvalidArgument(
            "audio file contains zero samples".into(),
        ));
    }
    if samples.iter().any(|s| !s.is_finite()) {
        return Err(CliError::InvalidArgument(
            "audio file contains non-finite samples".into(),
        ));
    }
    Ok(PreparedAlignInput {
        window,
        known_text,
        samples,
    })
}

fn run_align_prepared<F, W>(
    args: &AlignArgs,
    global: &Args,
    prepared: &PreparedAlignInput,
    writer: W,
    runner: F,
) -> CliResult<CommandResult>
where
    F: FnOnce(&[f32], &str, Option<&str>, f32, f32) -> WhisperResult<AlignReport>,
    W: IoWrite,
{
    let language = args.language.as_deref().map(str::trim);
    let report = runner(
        &prepared.samples,
        &prepared.known_text,
        language,
        args.window_secs,
        args.overlap_secs,
    )?;
    let json = report.to_deterministic_json()?;
    let code = report.exit_code();
    if code >= 2 {
        return Err(CliError::InvalidArgument(
            "alignment report failed invariant validation".into(),
        ));
    }
    write_align_output_to(&json, args.output.as_deref(), global, writer)?;
    let result = if code == 0 {
        CommandResult::success(json).with_exit_code(0)
    } else {
        CommandResult::failure(json).with_exit_code(1)
    };
    Ok(result)
}

/// Execute the `align` subcommand with an injected alignment runner.
///
/// Validates all CLI arguments and input files once, decodes the audio to
/// 16 kHz mono finite `f32` samples, invokes `runner`, validates and serializes
/// the [`AlignReport`] to deterministic JSON, writes the report to `--output`
/// or stdout, and maps the exit code (`0` = all aligned, `1` = unclear/missing,
/// `2` = invalid/error).
pub fn run_align_with_runner<F>(
    args: &AlignArgs,
    global: &Args,
    runner: F,
) -> CliResult<CommandResult>
where
    F: FnOnce(&[f32], &str, Option<&str>, f32, f32) -> WhisperResult<AlignReport>,
{
    let prepared = prepare_align_input(args)?;
    run_align_prepared(args, global, &prepared, io::stdout(), runner)
}

/// Run the `align` subcommand.
///
/// Requires `--model-path` to point to a readable `.apr` model file, validates
/// and loads reference text and audio once before loading the model, and runs
/// multi-window forced alignment via [`WhisperApr::align_audio_with_language`].
#[cfg(feature = "std")]
pub fn run_align(args: &AlignArgs, global: &Args) -> CliResult<CommandResult> {
    let model_path = args.model_path.as_deref().ok_or_else(|| {
        CliError::InvalidArgument("--model-path is required for `whisper-apr align`".into())
    })?;
    let prepared = prepare_align_input(args)?;
    let long_cfg = build_align_long_config(args, prepared.window)?;
    let model_bytes = crate::cli::fs_io::read_bytes(model_path)?;
    let model = WhisperApr::load_from_apr(&model_bytes)?;
    run_align_prepared(
        args,
        global,
        &prepared,
        io::stdout(),
        |samples, known_text, lang, _win_s, _ovl_s| {
            model.align_audio_with_language(samples, known_text, lang, &long_cfg)
        },
    )
}

/// Run the `align` subcommand (requires the `std` feature).
#[cfg(not(feature = "std"))]
pub fn run_align(_args: &AlignArgs, _global: &Args) -> CliResult<CommandResult> {
    Err(CliError::InvalidArgument(
        "`whisper-apr align` requires the `std` feature".into(),
    ))
}

#[cfg(test)]
#[path = "align_cmd_tests.rs"]
mod tests;
