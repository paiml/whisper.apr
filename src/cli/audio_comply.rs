//! Uniform grammar pre-act audio compliance gate (`whisper-apr audio comply`, #161 UG-S2).
//!
//! Evaluates all four pre-act rules in a single pass without running the
//! transcription act, emitting every violation deterministically under schema
//! `paiml-comply/v1` with exit codes:
//! - `0`: pass
//! - `1`: fail (one or more compliance violations)
//! - `2`: no verdict (missing/empty target or nothing to judge)
//! - `3`: contract or tool broken (e.g. `--self-test` failure)

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Subcommand;
use serde::Serialize;
use serde_json::json;

use crate::audio::decode::{is_supported_extension, load_audio_file};
use crate::cli::args::Args;
use crate::cli::commands::{CliError, CliResult, CommandResult};
use crate::cli::gpu_fit::{available_memory_bytes, gpu_fit_refusal, gpu_upload_bytes_needed};
use crate::cli::surface::SurfaceFormat;
use crate::format::{
    metadata_to_model_config, precheck_apr_bytes, AprV2Metadata, AprV2ReaderRef, AprV2Writer,
    TensorDType,
};
use crate::model::{AudioFrontend, ModelConfig};
use aprender::format::AprV2DequantExt;

/// Canonical order of pre-act compliance rules / score dimensions.
pub(crate) const CANONICAL_RULE_IDS: [&str; 4] = [
    "model_contract",
    "audio_input",
    "memory_plan",
    "output_contract",
];

/// Prefix indicating a rule could not be measured (e.g. missing model sizing).
pub(crate) const UNMEASURED_PREFIX: &str = "unmeasured:";

/// Marker indicating host memory availability could not be read.
pub(crate) const MEMORY_UNREADABLE_MARKER: &str = "host memory availability unreadable";

/// Marker indicating a rule was reverted in a falsification mask.
pub(crate) const SKIPPED_RULE_MARKER: &str = "skipped (rule reverted)";

/// Canonical allowed output formats for transcription results.
const VALID_OUTPUT_FORMATS: &[&str] = &[
    "txt",
    "srt",
    "vtt",
    "json",
    "json-full",
    "csv",
    "lrc",
    "wts",
    "md",
];

/// Monotonic counter to guarantee unique temporary directories during `--self-test`.
static SELF_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

/// Arguments for the `audio` noun (`whisper-apr audio <verb>`).
#[derive(clap::Args, Debug, Clone)]
pub struct AudioArgs {
    /// Audio verb to execute (`comply`, `score`).
    #[command(subcommand)]
    pub action: AudioAction,
}

/// Supported verbs under `whisper-apr audio`.
#[derive(Subcommand, Debug, Clone)]
pub enum AudioAction {
    /// Check model, audio, memory plan, and output path/format before transcribing.
    Comply(AudioComplyArgs),
    /// Compute 0-100 per-dimension pre-act readiness score from the comply ledger.
    Score(crate::cli::audio_score::AudioScoreArgs),
}

/// Arguments for `whisper-apr audio comply`.
///
/// Per uniform grammar UG-S6, no flag may disable or weaken any compliance rule.
#[derive(clap::Args, Debug, Clone)]
pub struct AudioComplyArgs {
    /// Target audio file to check (omit with `--self-test`).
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

    /// Run built-in compliance self-test against good and planted-bad fixtures.
    #[arg(long)]
    pub self_test: bool,
}

/// Compliance verdict aligned to uniform grammar exit codes `0`/`1`/`2`/`3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ComplyVerdict {
    /// All compliance rules passed (`exit_code = 0`).
    Pass,
    /// One or more compliance rules failed (`exit_code = 1`).
    Fail,
    /// Nothing to judge or missing/empty target (`exit_code = 2`).
    NoVerdict,
    /// Contract or tool self-test failed (`exit_code = 3`).
    Broken,
}

impl ComplyVerdict {
    /// Canonical lowercase label for this verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::NoVerdict => "no_verdict",
            Self::Broken => "broken",
        }
    }
}

/// Outcome of a single compliance rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ComplyRuleResult {
    /// Stable rule identifier.
    pub rule_id: String,
    /// Whether this rule passed.
    pub passed: bool,
    /// Deterministic human-readable detail.
    pub detail: String,
}

/// A single compliance violation collected during evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ComplyViolation {
    /// Rule identifier that failed.
    pub rule_id: String,
    /// Actionable failure reason.
    pub message: String,
}

/// Deterministic `paiml-comply/v1` report emitted by `whisper-apr audio comply`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ComplyReport {
    /// Schema identifier (`paiml-comply/v1`).
    pub schema: String,
    /// Tool binary name (`whisper-apr`).
    pub tool: String,
    /// Crate version.
    pub version: String,
    /// Uniform grammar noun (`audio`).
    pub noun: String,
    /// Uniform grammar verb (`comply`).
    pub verb: String,
    /// Target description.
    pub target: String,
    /// Overall compliance verdict.
    pub verdict: ComplyVerdict,
    /// Aligned uniform grammar exit code (`0`, `1`, `2`, or `3`).
    pub exit_code: u8,
    /// Per-rule outcomes in canonical order.
    pub rules: Vec<ComplyRuleResult>,
    /// All violations found in a single pass.
    pub violations: Vec<ComplyViolation>,
    /// Checks that only the transcription act itself can judge (UG-S4).
    pub after_act: Vec<String>,
}

/// Host environment inputs for deterministic compliance evaluation.
#[derive(Debug, Clone, Copy)]
pub struct ComplyEnv {
    /// Available host memory in bytes (`None` if unreadable).
    pub available_memory_bytes: Option<u64>,
}

impl ComplyEnv {
    /// Inspect live host memory availability.
    #[must_use]
    pub fn live() -> Self {
        Self {
            available_memory_bytes: available_memory_bytes(),
        }
    }
}

/// Internal model sizing summary returned by `check_model_contract`.
#[derive(Debug, Clone, Copy, Default)]
struct ModelSizing {
    parameter_count: u64,
    file_bytes: u64,
}

fn new_report(
    target: String,
    verdict: ComplyVerdict,
    exit_code: u8,
    rules: Vec<ComplyRuleResult>,
    violations: Vec<ComplyViolation>,
) -> ComplyReport {
    ComplyReport {
        schema: "paiml-comply/v1".to_string(),
        tool: "whisper-apr".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        noun: "audio".to_string(),
        verb: "comply".to_string(),
        target,
        verdict,
        exit_code,
        rules,
        violations,
        after_act: vec!["transcription_wer".to_string(), "rtf_latency".to_string()],
    }
}

fn record_rule(
    rules: &mut Vec<ComplyRuleResult>,
    violations: &mut Vec<ComplyViolation>,
    rule_id: &str,
    result: Result<String, String>,
) {
    match result {
        Ok(detail) => rules.push(ComplyRuleResult {
            rule_id: rule_id.to_string(),
            passed: true,
            detail,
        }),
        Err(message) => {
            rules.push(ComplyRuleResult {
                rule_id: rule_id.to_string(),
                passed: false,
                detail: message.clone(),
            });
            violations.push(ComplyViolation {
                rule_id: rule_id.to_string(),
                message,
            });
        }
    }
}

fn is_empty_target(target: Option<&Path>) -> Option<String> {
    let Some(path) = target else {
        return Some("no target provided; pass an audio file path or --self-test".to_string());
    };
    if path.as_os_str().is_empty() {
        return Some("target path is empty".to_string());
    }
    if path.is_dir() {
        let has_audio = std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .any(|entry| {
                let p = entry.path();
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(is_supported_extension)
            });
        if !has_audio {
            return Some(format!(
                "target directory '{}' contains no supported audio files",
                path.display()
            ));
        }
    }
    None
}

fn read_model_file(path: &Path) -> Result<Vec<u8>, String> {
    if path.as_os_str().is_empty() {
        return Err("model path is empty".to_string());
    }
    if !path.exists() {
        return Err(format!("model file not found: {}", path.display()));
    }
    if !path.is_file() {
        return Err(format!(
            "model path is not a regular file: {}",
            path.display()
        ));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read model '{}': {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("model file is empty: {}", path.display()));
    }
    Ok(bytes)
}

fn expected_whisper_tensor_count(config: &ModelConfig) -> usize {
    let n_enc = config.n_audio_layer as usize;
    let n_dec = config.n_text_layer as usize;
    2 + 4 + (n_enc * 8) + (n_dec * 12) + 4
}

fn verify_apr_v2_inventory(
    reader: &AprV2ReaderRef<'_>,
    config: &ModelConfig,
) -> Result<usize, String> {
    let version = reader.header().version.0;
    if version > 2 {
        return Err(format!("unsupported APR header version {version}"));
    }
    let count = reader.header().tensor_count as usize;
    if count == 0 {
        return Err("APR file contains 0 tensors".to_string());
    }
    if config.audio_frontend == AudioFrontend::MelFilterbank
        && reader.get_tensor("encoder.conv1.weight").is_some()
    {
        let expected = expected_whisper_tensor_count(config);
        if count < expected {
            return Err(format!(
                "incomplete Whisper APR: {count} tensors (expected >= {expected})"
            ));
        }
    }
    Ok(count)
}

fn verify_tensor_shape(
    reader: &AprV2ReaderRef<'_>,
    candidates: &[&str],
    expected: &[usize],
    label: &str,
    required: bool,
) -> Result<(), String> {
    let found = candidates
        .iter()
        .find_map(|&name| reader.get_tensor(name).map(|entry| (name, entry)));
    match found {
        Some((name, entry)) if entry.shape.as_slice() != expected => Err(format!(
            "{label} ({name}) shape {:?} != expected {expected:?}",
            entry.shape
        )),
        None if required => Err(format!("missing required {label} tensor")),
        _ => Ok(()),
    }
}

fn verify_apr_v2_shapes(reader: &AprV2ReaderRef<'_>, config: &ModelConfig) -> Result<(), String> {
    let vocab = config.n_vocab as usize;
    let d_text = config.n_text_state as usize;
    let d_audio = config.n_audio_state as usize;
    let n_mels = config.n_mels as usize;

    verify_tensor_shape(
        reader,
        &[
            "decoder.embed_tokens.weight",
            "decoder.token_embedding.weight",
            "decoder.token_embedding",
        ],
        &[vocab, d_text],
        "token embedding",
        true,
    )?;
    verify_tensor_shape(
        reader,
        &["encoder.conv1.weight"],
        &[d_audio, n_mels, 3],
        "encoder conv1",
        false,
    )?;
    verify_tensor_shape(
        reader,
        &[
            "encoder.embed_positions.weight",
            "encoder.positional_embedding",
        ],
        &[config.n_audio_ctx as usize, d_audio],
        "encoder positional embedding",
        false,
    )?;
    verify_tensor_shape(
        reader,
        &[
            "decoder.embed_positions.weight",
            "decoder.positional_embedding",
        ],
        &[config.n_text_ctx as usize, d_text],
        "decoder positional embedding",
        false,
    )
}

fn scan_f32_raw_health(name: &str, raw: &[u8], expected_elems: usize) -> Result<(), String> {
    let expected_bytes = expected_elems.saturating_mul(4);
    if raw.len() != expected_bytes {
        return Err(format!(
            "tensor '{name}' byte length {} != expected {expected_bytes}",
            raw.len()
        ));
    }
    let mut any_nonzero = false;
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v.is_nan() {
            return Err(format!("tensor '{name}' contains NaN"));
        }
        if v.is_infinite() {
            return Err(format!("tensor '{name}' contains Inf"));
        }
        any_nonzero |= v != 0.0;
    }
    if !any_nonzero {
        return Err(format!("tensor '{name}' is all zeros"));
    }
    Ok(())
}

fn scan_f16_raw_health(name: &str, raw: &[u8], expected_elems: usize) -> Result<(), String> {
    let expected_bytes = expected_elems.saturating_mul(2);
    if raw.len() != expected_bytes {
        return Err(format!(
            "tensor '{name}' byte length {} != expected {expected_bytes}",
            raw.len()
        ));
    }
    let mut any_nonzero = false;
    for chunk in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (bits & 0x7C00) == 0x7C00 {
            let kind = if (bits & 0x03FF) != 0 { "NaN" } else { "Inf" };
            return Err(format!("tensor '{name}' contains {kind}"));
        }
        any_nonzero |= (bits & 0x7FFF) != 0;
    }
    if !any_nonzero {
        return Err(format!("tensor '{name}' is all zeros"));
    }
    Ok(())
}

fn scan_dequant_f32_health(
    reader: &AprV2ReaderRef<'_>,
    name: &str,
    expected_elems: usize,
) -> Result<(), String> {
    let data = reader
        .get_tensor_as_f32(name)
        .ok_or_else(|| format!("tensor '{name}' payload unreadable"))?;
    if data.len() != expected_elems {
        return Err(format!(
            "tensor '{name}' element count {} != expected {expected_elems}",
            data.len()
        ));
    }
    let mut any_nonzero = false;
    for &v in &data {
        if v.is_nan() {
            return Err(format!("tensor '{name}' contains NaN"));
        }
        if v.is_infinite() {
            return Err(format!("tensor '{name}' contains Inf"));
        }
        any_nonzero |= v != 0.0;
    }
    if !any_nonzero {
        return Err(format!("tensor '{name}' is all zeros"));
    }
    Ok(())
}

fn verify_single_tensor_health(reader: &AprV2ReaderRef<'_>, name: &str) -> Result<(), String> {
    let entry = reader
        .get_tensor(name)
        .ok_or_else(|| format!("tensor '{name}' missing from index"))?;
    let expected_elems = entry
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("tensor '{name}' shape overflow: {:?}", entry.shape))?;
    if expected_elems == 0 {
        return Err(format!("tensor '{name}' has 0 elements"));
    }
    let raw = reader
        .get_tensor_data(name)
        .ok_or_else(|| format!("tensor '{name}' raw payload missing"))?;
    if name.starts_with("__") {
        if raw.is_empty() {
            return Err(format!("metadata tensor '{name}' is empty"));
        }
        return Ok(());
    }
    match entry.dtype {
        TensorDType::F32 => scan_f32_raw_health(name, raw, expected_elems),
        TensorDType::F16 => scan_f16_raw_health(name, raw, expected_elems),
        _ => scan_dequant_f32_health(reader, name, expected_elems),
    }
}

fn verify_apr_v2_model_contract(
    reader: &AprV2ReaderRef<'_>,
    parameter_count: u64,
) -> Result<String, String> {
    let config = metadata_to_model_config(reader.metadata());
    let tensor_count = verify_apr_v2_inventory(reader, &config)?;
    verify_apr_v2_shapes(reader, &config)?;
    for name in reader.tensor_names() {
        verify_single_tensor_health(reader, name)?;
    }
    Ok(format!(
        "valid APR v2 ({tensor_count} tensors, {parameter_count} params, CRC32 + shapes + finite/non-zero verified)"
    ))
}

fn check_parakeet_model_contract(
    bytes: &[u8],
    file_bytes: u64,
) -> (Result<String, String>, ModelSizing) {
    let fallback_sizing = ModelSizing {
        parameter_count: 0,
        file_bytes,
    };
    match crate::format::parakeet_apr_io::read_parakeet_apr_bytes(bytes) {
        Ok(bundle) => {
            let f32_params: u64 = bundle
                .f32_tensors
                .iter()
                .map(|(_, shape, _)| {
                    shape
                        .iter()
                        .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
                })
                .fold(0u64, u64::saturating_add);
            let int4_params: u64 = bundle
                .int4_tensors
                .iter()
                .map(|(_, tensor)| {
                    tensor
                        .shape
                        .iter()
                        .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
                })
                .fold(0u64, u64::saturating_add);
            let parameter_count = f32_params.saturating_add(int4_params);
            (
                Ok(format!(
                    "valid Parakeet APR2_TDT ({}, {} tensors, {} params)",
                    bundle.metadata.arch, bundle.metadata.num_tensors, parameter_count
                )),
                ModelSizing {
                    parameter_count,
                    file_bytes,
                },
            )
        }
        Err(e) => (
            Err(format!("model Parakeet APR2_TDT parse failed: {e}")),
            fallback_sizing,
        ),
    }
}

fn check_apr_v2_model_contract(
    bytes: &[u8],
    file_bytes: u64,
) -> (Result<String, String>, ModelSizing) {
    let fallback_sizing = ModelSizing {
        parameter_count: 0,
        file_bytes,
    };
    if let Err(e) = precheck_apr_bytes(bytes) {
        return (
            Err(format!("model APR precheck failed: {e}")),
            fallback_sizing,
        );
    }
    let reader = match AprV2ReaderRef::from_bytes(bytes) {
        Ok(r) => r,
        Err(e) => return (Err(format!("model APR parse failed: {e}")), fallback_sizing),
    };

    let parameter_count: u64 = reader
        .tensor_names()
        .iter()
        .filter_map(|name| reader.get_tensor(name))
        .map(|entry| {
            entry
                .shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
        })
        .fold(0u64, u64::saturating_add);
    let sizing = ModelSizing {
        parameter_count,
        file_bytes,
    };

    let res = verify_apr_v2_model_contract(&reader, parameter_count);
    (res, sizing)
}

fn check_model_contract(model_path: Option<&Path>) -> (Result<String, String>, ModelSizing) {
    let Some(path) = model_path else {
        return (
            Err("model file is required (--model <path.apr>)".to_string()),
            ModelSizing::default(),
        );
    };
    let bytes = match read_model_file(path) {
        Ok(b) => b,
        Err(msg) => return (Err(msg), ModelSizing::default()),
    };
    let file_bytes = bytes.len() as u64;

    if bytes.starts_with(crate::format::parakeet_apr_io::PARAKEET_APR_MAGIC) {
        return check_parakeet_model_contract(&bytes, file_bytes);
    }

    #[cfg(feature = "converter")]
    if bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == 0x4655_4747
    {
        return (
            Ok(format!("valid GGUF model ({file_bytes} bytes)")),
            ModelSizing {
                parameter_count: 0,
                file_bytes,
            },
        );
    }

    check_apr_v2_model_contract(&bytes, file_bytes)
}

fn check_single_audio_file(
    target: &Path,
    offset_ms: u32,
    duration_ms: u32,
) -> Result<(String, usize, f64), String> {
    if !target.exists() {
        return Err(format!("audio file not found: {}", target.display()));
    }
    if !target.is_file() {
        return Err(format!(
            "audio target is not a regular file: {}",
            target.display()
        ));
    }
    let ext = target.extension().and_then(|e| e.to_str()).unwrap_or("");
    if !is_supported_extension(ext) {
        return Err(format!(
            "unsupported audio extension '.{ext}' for '{}'",
            target.display()
        ));
    }
    match load_audio_file(target) {
        Ok(samples) if samples.is_empty() => Err(format!(
            "audio file '{}' decoded to 0 samples (unknown duration)",
            target.display()
        )),
        Ok(samples) => {
            crate::cli::transcribe_options::select_range(&samples, offset_ms, duration_ms)
                .map_err(|e| e.to_string())?;
            let duration_secs = samples.len() as f64 / 16_000.0;
            Ok((ext.to_string(), samples.len(), duration_secs))
        }
        Err(e) => Err(format!(
            "failed to decode audio '{}': {e}",
            target.display()
        )),
    }
}

fn check_audio_directory(dir: &Path) -> Result<String, String> {
    let mut audio_files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read audio directory '{}': {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(is_supported_extension)
        })
        .collect();
    audio_files.sort();
    if audio_files.is_empty() {
        return Err(format!(
            "audio directory '{}' contains no supported audio files",
            dir.display()
        ));
    }
    let mut total_secs = 0.0_f64;
    for file in &audio_files {
        let (_, _, duration_secs) = check_single_audio_file(file, 0, 0)?;
        total_secs += duration_secs;
    }
    Ok(format!(
        "readable audio directory ({} file(s), {total_secs:.3}s total)",
        audio_files.len()
    ))
}

fn check_audio_input(target: &Path, offset_ms: u32, duration_ms: u32) -> Result<String, String> {
    if target.is_dir() {
        return check_audio_directory(target);
    }
    let (ext, sample_count, duration_secs) =
        check_single_audio_file(target, offset_ms, duration_ms)?;
    Ok(format!(
        "readable {ext} audio ({sample_count} samples, {duration_secs:.3}s)"
    ))
}

fn check_memory_plan(sizing: ModelSizing, gpu: bool, env: ComplyEnv) -> Result<String, String> {
    let need = if gpu {
        if sizing.parameter_count > 0 {
            gpu_upload_bytes_needed(sizing.parameter_count)
        } else {
            sizing.file_bytes.saturating_mul(2)
        }
    } else {
        sizing
            .parameter_count
            .saturating_mul(4)
            .max(sizing.file_bytes)
    };

    if need == 0 {
        return Ok(format!("{UNMEASURED_PREFIX} model sizing unavailable"));
    }

    let Some(avail) = env.available_memory_bytes else {
        return Ok(format!(
            "estimated need {need} bytes ({MEMORY_UNREADABLE_MARKER})"
        ));
    };

    if gpu {
        if let Some(refusal) = gpu_fit_refusal(need, Some(avail)) {
            return Err(refusal);
        }
        Ok(format!(
            "GPU plan fits ({need} bytes needed <= {avail} bytes available)"
        ))
    } else if need > avail {
        Err(format!(
            "CPU memory plan needs about {:.1} GB, but only {:.1} GB is available on this device",
            need as f64 / 1e9,
            avail as f64 / 1e9
        ))
    } else {
        Ok(format!(
            "CPU plan fits ({need} bytes needed <= {avail} bytes available)"
        ))
    }
}

fn validate_output_path(path: &Path, normalized_format: &str) -> Result<String, String> {
    if path.as_os_str().is_empty() {
        return Err("output path is empty".to_string());
    }
    if path.is_dir() {
        return Err(format!(
            "output path '{}' is an existing directory",
            path.display()
        ));
    }
    let missing_parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .filter(|p| !p.is_dir());
    if let Some(parent) = missing_parent {
        return Err(format!(
            "output parent directory does not exist: {}",
            parent.display()
        ));
    }
    Ok(format!(
        "valid output format '{normalized_format}' -> '{}'",
        path.display()
    ))
}

fn check_output_contract(output: Option<&Path>, output_format: &str) -> Result<String, String> {
    let normalized = output_format.trim().to_ascii_lowercase();
    if !VALID_OUTPUT_FORMATS.contains(&normalized.as_str()) {
        return Err(format!(
            "unsupported output format '{output_format}'; expected one of: {}",
            VALID_OUTPUT_FORMATS.join(", ")
        ));
    }

    match output {
        Some(path) => validate_output_path(path, &normalized),
        None => Ok(format!("valid output format '{normalized}' -> stdout")),
    }
}

/// Evaluate all four compliance rules in one pass with an explicit rule mask.
///
/// Production callers always pass `[true, true, true, true]`. The mask exists
/// strictly so unit tests can prove that reverting any single rule turns
/// `--self-test` red (#161 UG-S2).
pub(crate) fn evaluate_comply_with_mask(
    args: &AudioComplyArgs,
    env: ComplyEnv,
    enabled_rules: [bool; 4],
) -> ComplyReport {
    evaluate_comply_with_mask_and_range(args, env, enabled_rules, 0, 0)
}

fn evaluate_comply_with_mask_and_range(
    args: &AudioComplyArgs,
    env: ComplyEnv,
    enabled_rules: [bool; 4],
    offset_ms: u32,
    duration_ms: u32,
) -> ComplyReport {
    if let Some(reason) = is_empty_target(args.target.as_deref()) {
        let target_label = args
            .target
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        return new_report(
            target_label,
            ComplyVerdict::NoVerdict,
            2,
            Vec::new(),
            vec![ComplyViolation {
                rule_id: "target".to_string(),
                message: reason,
            }],
        );
    }

    let Some(target) = args.target.as_deref() else {
        return new_report(
            String::new(),
            ComplyVerdict::NoVerdict,
            2,
            Vec::new(),
            vec![ComplyViolation {
                rule_id: "target".to_string(),
                message: "no target provided".to_string(),
            }],
        );
    };

    let mut rules = Vec::with_capacity(4);
    let mut violations = Vec::new();

    // 1. Model contract
    let (model_res, sizing) = if enabled_rules[0] {
        check_model_contract(args.model.as_deref())
    } else {
        (
            Ok(SKIPPED_RULE_MARKER.to_string()),
            ModelSizing {
                parameter_count: 100_000,
                file_bytes: 400_000,
            },
        )
    };
    record_rule(&mut rules, &mut violations, "model_contract", model_res);

    // 2. Audio input contract
    let audio_res = if enabled_rules[1] {
        check_audio_input(target, offset_ms, duration_ms)
    } else {
        Ok(SKIPPED_RULE_MARKER.to_string())
    };
    record_rule(&mut rules, &mut violations, "audio_input", audio_res);

    // 3. Memory plan contract
    let mem_res = if enabled_rules[2] {
        check_memory_plan(sizing, args.gpu, env)
    } else {
        Ok(SKIPPED_RULE_MARKER.to_string())
    };
    record_rule(&mut rules, &mut violations, "memory_plan", mem_res);

    // 4. Output path & format contract
    let out_res = if enabled_rules[3] {
        check_output_contract(args.output.as_deref(), &args.output_format)
    } else {
        Ok(SKIPPED_RULE_MARKER.to_string())
    };
    record_rule(&mut rules, &mut violations, "output_contract", out_res);

    let (verdict, exit_code) = if violations.is_empty() {
        (ComplyVerdict::Pass, 0)
    } else {
        (ComplyVerdict::Fail, 1)
    };

    new_report(
        target.display().to_string(),
        verdict,
        exit_code,
        rules,
        violations,
    )
}

/// Return whether a compliance rule result represents an actual measurement.
///
/// Unmeasured rules (e.g. missing model sizing, unreadable host memory, or a
/// reverted rule) return `false` so `audio score` scores them as `0`.
#[must_use]
pub(crate) fn is_rule_measured(rule: &ComplyRuleResult) -> bool {
    !rule.detail.starts_with(UNMEASURED_PREFIX)
        && !rule.detail.contains(MEMORY_UNREADABLE_MARKER)
        && rule.detail != SKIPPED_RULE_MARKER
}

/// Evaluate `whisper-apr audio comply` against a target with all rules active.
#[must_use]
pub fn evaluate_comply(args: &AudioComplyArgs, env: ComplyEnv) -> ComplyReport {
    evaluate_comply_with_mask(args, env, [true, true, true, true])
}

/// RAII temporary directory for `--self-test` fixtures (no external crate required).
struct SelfTestDir(PathBuf);

impl SelfTestDir {
    fn create() -> CliResult<Self> {
        let seq = SELF_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "whisper-apr-comply-selftest-{}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).map_err(|e| {
            CliError::WriteError(format!(
                "failed to create self-test directory '{}': {e}",
                dir.display()
            ))
        })?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for SelfTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn alternating_values(len: usize, center: f32, delta: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            if i % 2 == 0 {
                center + delta
            } else {
                center - delta
            }
        })
        .collect()
}

/// Build a compact deterministic APR v2 fixture (~70 KB) that passes all 25
/// `AprValidator` checks.
pub(crate) fn build_self_test_valid_apr() -> CliResult<Vec<u8>> {
    let mut meta = AprV2Metadata::new("speech-recognition");
    meta.architecture = Some("whisper".to_string());
    meta.vocab_size = Some(16);
    meta.hidden_size = Some(8);
    meta.num_layers = Some(0);
    meta.num_heads = Some(2);
    meta.source = Some("self-test".to_string());
    meta.original_format = Some("safetensors".to_string());
    meta.custom.insert("n_audio_state".into(), json!(8));
    meta.custom.insert("n_audio_layer".into(), json!(0));
    meta.custom.insert("n_audio_head".into(), json!(2));
    meta.custom.insert("n_audio_ctx".into(), json!(1500));
    meta.custom.insert("n_text_ctx".into(), json!(448));
    meta.custom.insert("n_mels".into(), json!(80));
    meta.custom.insert("model_family".into(), json!("whisper"));

    let mut writer = AprV2Writer::new(meta);
    writer.add_f32_tensor(
        "decoder.token_embedding",
        vec![16, 8],
        &alternating_values(16 * 8, 0.0, 0.05),
    );
    writer.add_f32_tensor(
        "encoder.positional_embedding",
        vec![1500, 8],
        &alternating_values(1500 * 8, 0.0, 0.05),
    );
    writer.add_f32_tensor(
        "decoder.positional_embedding",
        vec![448, 8],
        &alternating_values(448 * 8, 0.0, 0.05),
    );
    writer.add_f32_tensor(
        "encoder.conv1.weight",
        vec![8, 80, 3],
        &alternating_values(8 * 80 * 3, 0.0, 0.05),
    );
    writer.add_f32_tensor("encoder.conv1.bias", vec![8], &[0.05_f32; 8]);
    writer.add_f32_tensor(
        "encoder.conv2.weight",
        vec![8, 8, 3],
        &alternating_values(8 * 8 * 3, 0.0, 0.05),
    );
    writer.add_f32_tensor("encoder.conv2.bias", vec![8], &[0.05_f32; 8]);
    writer.add_f32_tensor(
        "encoder.layer_norm.weight",
        vec![8],
        &alternating_values(8, 1.0, 0.05),
    );
    writer.add_f32_tensor("encoder.layer_norm.bias", vec![8], &[0.01_f32; 8]);
    writer.add_f32_tensor(
        "decoder.layer_norm.weight",
        vec![8],
        &alternating_values(8, 1.0, 0.05),
    );
    writer.add_f32_tensor("decoder.layer_norm.bias", vec![8], &[0.01_f32; 8]);

    writer
        .write()
        .map_err(|e| CliError::InvalidArgument(format!("failed to build self-test APR: {e}")))
}

/// Build a compact deterministic 16 kHz mono PCM16 WAV fixture (0.1s).
#[must_use]
pub(crate) fn build_self_test_valid_wav() -> Vec<u8> {
    let sample_rate: u32 = 16_000;
    let num_samples: u32 = 1_600;
    let data_bytes: u32 = num_samples * 2;
    let riff_size: u32 = 36 + data_bytes;

    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_samples {
        let sample: i16 = if (i / 16) % 2 == 0 { 4_000 } else { -4_000 };
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn check_self_test_case(
    rules: &mut Vec<ComplyRuleResult>,
    violations: &mut Vec<ComplyViolation>,
    id: &str,
    ok: bool,
    pass_msg: &str,
    fail_msg: String,
) {
    let result = if ok {
        Ok(pass_msg.to_string())
    } else {
        Err(fail_msg)
    };
    record_rule(rules, violations, id, result);
}

struct SelfTestFixtures {
    _dir: SelfTestDir,
    good_apr: PathBuf,
    bad_apr: PathBuf,
    good_wav: PathBuf,
    bad_audio: PathBuf,
    good_out: PathBuf,
}

impl SelfTestFixtures {
    fn setup() -> Result<Self, String> {
        let dir = SelfTestDir::create().map_err(|e| e.to_string())?;
        let good_apr_bytes = build_self_test_valid_apr().map_err(|e| e.to_string())?;
        let mut bad_apr_bytes = good_apr_bytes.clone();
        if let Some(byte) = bad_apr_bytes.last_mut() {
            *byte ^= 0xFF;
        }

        let good_apr = dir.path().join("good.apr");
        let bad_apr = dir.path().join("bad.apr");
        let good_wav = dir.path().join("good.wav");
        let bad_audio = dir.path().join("bad.xyz");
        let good_out = dir.path().join("transcript.txt");

        let wav_bytes = build_self_test_valid_wav();
        for (path, data) in [
            (&good_apr, good_apr_bytes.as_slice()),
            (&bad_apr, bad_apr_bytes.as_slice()),
            (&good_wav, wav_bytes.as_slice()),
            (&bad_audio, b"not audio".as_slice()),
        ] {
            std::fs::write(path, data)
                .map_err(|e| format!("failed to write fixture '{}': {e}", path.display()))?;
        }

        Ok(Self {
            _dir: dir,
            good_apr,
            bad_apr,
            good_wav,
            bad_audio,
            good_out,
        })
    }
}

/// Run the compliance self-test with an explicit rule mask (tests use this to
/// prove reverting any single rule turns `--self-test` red).
pub(crate) fn run_self_test_with_mask(enabled_rules: [bool; 4]) -> ComplyReport {
    let SelfTestFixtures {
        _dir,
        good_apr,
        bad_apr,
        good_wav,
        bad_audio,
        good_out,
    } = match SelfTestFixtures::setup() {
        Ok(f) => f,
        Err(message) => {
            return new_report(
                "self-test".to_string(),
                ComplyVerdict::Broken,
                3,
                Vec::new(),
                vec![ComplyViolation {
                    rule_id: "self_test_setup".to_string(),
                    message,
                }],
            );
        }
    };

    let ample_mem = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };
    let tiny_mem = ComplyEnv {
        available_memory_bytes: Some(1024),
    };

    let mut rules = Vec::with_capacity(7);
    let mut violations = Vec::new();

    // 1. Good fixture passes.
    let good_args = AudioComplyArgs {
        target: Some(good_wav.clone()),
        model: Some(good_apr.clone()),
        output: Some(good_out.clone()),
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };
    let good_rep = evaluate_comply_with_mask(&good_args, ample_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_good_fixture",
        good_rep.exit_code == 0 && good_rep.violations.is_empty(),
        "good fixture passed with 0 violations",
        format!(
            "expected good fixture to pass (exit 0), got exit={} violations={:?}",
            good_rep.exit_code, good_rep.violations
        ),
    );

    // 2. Planted model fault fails `model_contract`.
    let bad_model_args = AudioComplyArgs {
        model: Some(bad_apr.clone()),
        ..good_args.clone()
    };
    let bad_model_rep = evaluate_comply_with_mask(&bad_model_args, ample_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_model_fault",
        bad_model_rep.exit_code == 1
            && bad_model_rep
                .violations
                .iter()
                .any(|v| v.rule_id == "model_contract"),
        "planted model fault caught by model_contract",
        format!(
            "expected model_contract violation, got exit={} violations={:?}",
            bad_model_rep.exit_code, bad_model_rep.violations
        ),
    );

    // 3. Planted audio fault fails `audio_input`.
    let bad_audio_args = AudioComplyArgs {
        target: Some(bad_audio.clone()),
        ..good_args.clone()
    };
    let bad_audio_rep = evaluate_comply_with_mask(&bad_audio_args, ample_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_audio_fault",
        bad_audio_rep.exit_code == 1
            && bad_audio_rep
                .violations
                .iter()
                .any(|v| v.rule_id == "audio_input"),
        "planted audio fault caught by audio_input",
        format!(
            "expected audio_input violation, got exit={} violations={:?}",
            bad_audio_rep.exit_code, bad_audio_rep.violations
        ),
    );

    // 4. Planted memory overflow fails `memory_plan`.
    let bad_mem_rep = evaluate_comply_with_mask(&good_args, tiny_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_memory_fault",
        bad_mem_rep.exit_code == 1
            && bad_mem_rep
                .violations
                .iter()
                .any(|v| v.rule_id == "memory_plan"),
        "planted memory fault caught by memory_plan",
        format!(
            "expected memory_plan violation, got exit={} violations={:?}",
            bad_mem_rep.exit_code, bad_mem_rep.violations
        ),
    );

    // 5. Planted output format fault fails `output_contract`.
    let bad_out_args = AudioComplyArgs {
        output_format: "bogus".to_string(),
        ..good_args.clone()
    };
    let bad_out_rep = evaluate_comply_with_mask(&bad_out_args, ample_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_output_fault",
        bad_out_rep.exit_code == 1
            && bad_out_rep
                .violations
                .iter()
                .any(|v| v.rule_id == "output_contract"),
        "planted output fault caught by output_contract",
        format!(
            "expected output_contract violation, got exit={} violations={:?}",
            bad_out_rep.exit_code, bad_out_rep.violations
        ),
    );

    // 6. Three planted faults together report 3 violations in one pass.
    let multi_args = AudioComplyArgs {
        target: Some(bad_audio),
        model: Some(bad_apr),
        output_format: "bogus".to_string(),
        ..good_args
    };
    let multi_rep = evaluate_comply_with_mask(&multi_args, ample_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_three_faults",
        multi_rep.exit_code == 1 && multi_rep.violations.len() == 3,
        "three planted faults reported 3 violations in one pass",
        format!(
            "expected 3 violations (exit 1), got exit={} count={} violations={:?}",
            multi_rep.exit_code,
            multi_rep.violations.len(),
            multi_rep.violations
        ),
    );

    // 7. Empty target returns exit code 2 (no verdict).
    let empty_args = AudioComplyArgs {
        target: None,
        model: None,
        output: None,
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };
    let empty_rep = evaluate_comply_with_mask(&empty_args, ample_mem, enabled_rules);
    check_self_test_case(
        &mut rules,
        &mut violations,
        "self_test_empty_target",
        empty_rep.exit_code == 2 && empty_rep.verdict == ComplyVerdict::NoVerdict,
        "empty target returned exit code 2 (no_verdict)",
        format!(
            "expected exit 2 (no_verdict), got exit={} verdict={:?}",
            empty_rep.exit_code, empty_rep.verdict
        ),
    );

    let (verdict, exit_code) = if violations.is_empty() {
        (ComplyVerdict::Pass, 0)
    } else {
        (ComplyVerdict::Broken, 3)
    };

    new_report(
        "self-test".to_string(),
        verdict,
        exit_code,
        rules,
        violations,
    )
}

/// Run the built-in `--self-test` suite with all compliance rules enabled.
#[must_use]
pub fn run_self_test() -> ComplyReport {
    run_self_test_with_mask([true, true, true, true])
}

/// Render a [`ComplyReport`] as deterministic pretty-printed JSON (`paiml-comply/v1`).
///
/// # Errors
/// Returns `CliError::InvalidArgument` if JSON serialization fails.
pub fn render_comply_json(report: &ComplyReport) -> CliResult<String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| CliError::InvalidArgument(format!("failed to serialize comply report: {e}")))
}

/// Render a [`ComplyReport`] as a deterministic human-readable report.
#[must_use]
pub fn render_comply_human(report: &ComplyReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} {} {} {} (schema: {}, verdict: {}, exit_code: {}, target: {})",
        report.tool,
        report.version,
        report.noun,
        report.verb,
        report.schema,
        report.verdict.as_str(),
        report.exit_code,
        if report.target.is_empty() {
            "<empty>"
        } else {
            &report.target
        }
    );
    for rule in &report.rules {
        let status = if rule.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(out, "  [{status}] {:<24} {}", rule.rule_id, rule.detail);
    }
    if !report.violations.is_empty() {
        let _ = writeln!(out, "Violations ({}):", report.violations.len());
        for v in &report.violations {
            let _ = writeln!(out, "  - {}: {}", v.rule_id, v.message);
        }
    }
    if !report.after_act.is_empty() {
        let _ = writeln!(out, "After act: {}", report.after_act.join(", "));
    }
    out
}

/// Resolve the model file path an act command will load.
#[must_use]
pub(crate) fn resolve_act_model_path(
    model: crate::cli::args::ModelSize,
    model_path: Option<&Path>,
    cache_dir: Option<&Path>,
) -> PathBuf {
    if let Some(path) = model_path {
        return path.to_path_buf();
    }
    let base_dir =
        cache_dir.map_or_else(crate::cli::model_loader::get_cache_dir, Path::to_path_buf);
    base_dir.join(crate::cli::model_loader::get_model_filename(model))
}

/// Build [`AudioComplyArgs`] for `whisper-apr transcribe` (#161 UG-S4).
#[must_use]
pub(crate) fn comply_args_for_transcribe(
    args: &crate::cli::args::TranscribeArgs,
    use_gpu: bool,
    global: &Args,
) -> AudioComplyArgs {
    AudioComplyArgs {
        target: Some(args.input.clone()),
        model: Some(resolve_act_model_path(
            args.model,
            args.model_path.as_deref(),
            args.cache_dir.as_deref(),
        )),
        output: args.output.clone(),
        output_format: args.format.to_string(),
        gpu: use_gpu,
        format: if global.json {
            SurfaceFormat::Json
        } else {
            SurfaceFormat::Human
        },
        self_test: false,
    }
}

/// Build [`AudioComplyArgs`] for one entry of `whisper-apr batch` (#161 UG-S4).
#[must_use]
pub(crate) fn comply_args_for_batch_entry(
    input: &Path,
    args: &crate::cli::args::BatchArgs,
    global: &Args,
) -> AudioComplyArgs {
    AudioComplyArgs {
        target: Some(input.to_path_buf()),
        model: Some(resolve_act_model_path(
            args.model,
            None,
            args.cache_dir.as_deref(),
        )),
        output: None,
        output_format: args.format.to_string(),
        gpu: false,
        format: if global.json {
            SurfaceFormat::Json
        } else {
            SurfaceFormat::Human
        },
        self_test: false,
    }
}

/// Build [`AudioComplyArgs`] for `whisper-apr transcribe-folder` (#161 UG-S4).
#[must_use]
pub(crate) fn comply_args_for_folder(
    args: &crate::cli::args::TranscribeFolderArgs,
    global: &Args,
) -> AudioComplyArgs {
    AudioComplyArgs {
        target: Some(args.input_dir.clone()),
        model: Some(resolve_act_model_path(
            args.model,
            args.model_path.as_deref(),
            args.cache_dir.as_deref(),
        )),
        output: None,
        output_format: args.format.to_string(),
        gpu: args.gpu,
        format: if global.json {
            SurfaceFormat::Json
        } else {
            SurfaceFormat::Human
        },
        self_test: false,
    }
}

fn enforce_report(report: &ComplyReport, use_json: bool) -> CliResult<()> {
    if report.exit_code == 0 {
        return Ok(());
    }
    let rendered = if use_json {
        render_comply_json(report)?
    } else {
        render_comply_human(report)
    };
    Err(CliError::ComplianceFailed {
        exit_code: report.exit_code,
        report: rendered,
    })
}

/// Enforce `whisper-apr audio comply` with an explicit [`ComplyEnv`] before an act (#161 UG-S4).
///
/// Calls the exact same [`evaluate_comply`] function as `whisper-apr audio comply`.
/// Only `exit_code == 0` proceeds; any non-zero verdict returns
/// `CliError::ComplianceFailed` carrying the exact rendered `paiml-comply/v1` report.
///
/// # Errors
/// Returns `CliError::ComplianceFailed` when compliance does not exit `0`, or
/// `CliError::InvalidArgument` if JSON rendering fails.
pub fn enforce_audio_comply_with_env(
    args: &AudioComplyArgs,
    env: ComplyEnv,
    use_json: bool,
) -> CliResult<()> {
    let report = evaluate_comply(args, env);
    enforce_report(&report, use_json)
}

/// Enforce `whisper-apr audio comply` against the live host environment before an act (#161 UG-S4).
///
/// # Errors
/// Returns `CliError::ComplianceFailed` when compliance does not exit `0`, or
/// `CliError::InvalidArgument` if JSON rendering fails.
pub fn enforce_audio_comply(args: &AudioComplyArgs, global: &Args) -> CliResult<()> {
    enforce_audio_comply_with_env(args, ComplyEnv::live(), global.json)
}

/// Enforce `whisper-apr audio comply` including `--offset-t`/`--duration` range validation (#161 UG-S4).
///
/// # Errors
/// Returns `CliError::ComplianceFailed` when compliance does not exit `0`, or
/// `CliError::InvalidArgument` if JSON rendering fails.
pub(crate) fn enforce_audio_comply_with_range(
    args: &AudioComplyArgs,
    global: &Args,
    offset_ms: u32,
    duration_ms: u32,
) -> CliResult<()> {
    let report = evaluate_comply_with_mask_and_range(
        args,
        ComplyEnv::live(),
        [true, true, true, true],
        offset_ms,
        duration_ms,
    );
    enforce_report(&report, global.json)
}

/// Execute `whisper-apr audio <verb>`.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if JSON serialization fails.
pub fn run_audio(args: &AudioArgs, global: &Args) -> CliResult<CommandResult> {
    match &args.action {
        AudioAction::Comply(comply) => run_audio_comply(comply, global),
        AudioAction::Score(score) => crate::cli::audio_score::run_audio_score(score, global),
    }
}

/// Execute `whisper-apr audio comply`.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if JSON serialization fails.
pub fn run_audio_comply(args: &AudioComplyArgs, global: &Args) -> CliResult<CommandResult> {
    let report = if args.self_test {
        run_self_test()
    } else {
        evaluate_comply(args, ComplyEnv::live())
    };

    let use_json = args.format == SurfaceFormat::Json || global.json;
    let rendered = if use_json {
        render_comply_json(&report)?
    } else {
        render_comply_human(&report)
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
#[path = "audio_comply_tests.rs"]
mod tests;
