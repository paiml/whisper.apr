//! Fail-closed CLI argument specs, validation guards, and dispatch seam for
//! Parakeet-TDT conversion, transcription, and LoRA fine-tuning
//! (`WAPR-TDT-001`, `WAPR-TDT-002`).
//!
//! All argument validation runs before any model I/O or backend execution so
//! invalid paths, unknown quantization modes, non-finite hyperparameters,
//! holdout leakage, or private-speaker git-repository writes are rejected
//! immediately without silent defaults.

use core::fmt;
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Minimum public replay ratio required for public showcase fine-tuning.
pub const MIN_PUBLIC_SHOWCASE_REPLAY: f32 = 0.70;

/// Minimum allowed LoRA bottleneck rank.
pub const MIN_LORA_RANK: usize = 1;

/// Maximum allowed LoRA bottleneck rank.
pub const MAX_LORA_RANK: usize = 64;

/// Maximum allowed optimizer learning rate.
pub const MAX_LEARNING_RATE: f32 = 0.1;

/// Canonical mono audio sample rate (Hz) expected by TDT frontends.
pub const TDT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Quantization mode accepted by TDT conversion commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TdtQuantMode {
    /// Group-32 symmetric INT4 weight quantization (`int4_group32`).
    Int4Group32,
    /// IEEE-754 half-precision floating-point weights (`fp16`).
    Fp16,
    /// Full single-precision floating-point weights (`fp32`).
    Fp32,
}

impl TdtQuantMode {
    /// Strictly parses a CLI quantization mode string without silent fallback.
    ///
    /// Accepted case-insensitive spellings:
    /// - `"int4_group32"`, `"int4"`, `"q4_g32"` -> [`TdtQuantMode::Int4Group32`]
    /// - `"fp16"`, `"f16"` -> [`TdtQuantMode::Fp16`]
    /// - `"fp32"`, `"f32"` -> [`TdtQuantMode::Fp32`]
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "int4_group32" | "int4" | "q4_g32" => Ok(Self::Int4Group32),
            "fp16" | "f16" => Ok(Self::Fp16),
            "fp32" | "f32" => Ok(Self::Fp32),
            _ => Err("quant_mode must be one of: int4_group32, fp16, fp32"),
        }
    }

    /// Returns the canonical lowercase string identifier for this quantization mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int4Group32 => "int4_group32",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
        }
    }
}

impl fmt::Display for TdtQuantMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Raw CLI argument specification for converting a Parakeet-TDT checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TdtConvertSpec {
    /// Source checkpoint path (for example `.safetensors`).
    pub input_path: PathBuf,
    /// Destination `.apr` artifact path.
    pub output_path: PathBuf,
    /// Raw quantization mode string parsed strictly via [`TdtQuantMode::parse`].
    pub quant_mode: String,
    /// Target architecture tag (for example `"parakeet-tdt-0.6b-v3"`).
    pub arch: String,
    /// Optional SentencePiece vocabulary TSV path to embed or verify.
    pub vocab_path: Option<PathBuf>,
}

/// Validated, immutable execution plan for TDT checkpoint conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TdtConvertPlan {
    /// Validated source checkpoint path.
    pub input_path: PathBuf,
    /// Validated destination `.apr` path.
    pub output_path: PathBuf,
    /// Parsed quantization mode.
    pub quant: TdtQuantMode,
    /// Normalized architecture tag.
    pub arch: String,
    /// Optional validated vocabulary TSV path.
    pub vocab_path: Option<PathBuf>,
}

/// Raw CLI argument specification for TDT audio transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtTranscribeSpec {
    /// Path to the `.apr` TDT model file.
    pub model_path: PathBuf,
    /// Path to the input audio file.
    pub audio_path: PathBuf,
    /// Optional SentencePiece vocabulary TSV path for token decoding.
    pub vocab_path: Option<PathBuf>,
    /// Optional LoRA adapter path to apply during decoding.
    pub adapter_path: Option<PathBuf>,
    /// Maximum non-blank tokens emitted per encoder frame (`> 0`).
    pub max_symbols_per_step: usize,
    /// Duration of one subsampled encoder frame in seconds (`finite`, `> 0.0`).
    pub frame_shift_secs: f32,
    /// Non-negative finite hotword logit bias cap (`>= 0.0`).
    pub hotword_bias: f32,
}

/// Validated, immutable execution plan for TDT transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtTranscribePlan {
    /// Validated model file path.
    pub model_path: PathBuf,
    /// Validated audio file path.
    pub audio_path: PathBuf,
    /// Optional validated vocabulary path.
    pub vocab_path: Option<PathBuf>,
    /// Optional validated LoRA adapter path.
    pub adapter_path: Option<PathBuf>,
    /// Validated maximum non-blank emissions per frame.
    pub max_symbols_per_step: usize,
    /// Validated subsampled frame shift in seconds.
    pub frame_shift_secs: f32,
    /// Validated non-negative hotword logit bias cap.
    pub hotword_bias: f32,
}

/// Decoded transcript and frame summary returned by TDT transcription dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtCliTranscript {
    /// Decoded text when a vocabulary is supplied, or space-joined token IDs otherwise.
    pub text: String,
    /// Number of emitted non-blank transducer tokens.
    pub token_count: usize,
    /// Number of unpadded subsampled encoder frames processed.
    pub encoder_frames: usize,
    /// Input audio duration in seconds (`finite`, `>= 0.0`).
    pub duration_secs: f32,
}

/// Target speaker scope for TDT fine-tuning runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeakerScope {
    /// Private single-speaker adaptation identified by a non-empty speaker label.
    Private(String),
    /// Public showcase adaptation intended for open release.
    PublicShowcase,
}

impl SpeakerScope {
    /// Returns `true` if this scope represents private speaker data.
    pub const fn is_private(&self) -> bool {
        matches!(self, Self::Private(_))
    }

    /// Returns a stable human-readable label for the speaker scope.
    pub fn label(&self) -> String {
        match self {
            Self::Private(name) => format!("private:{}", name.trim()),
            Self::PublicShowcase => String::from("public_showcase"),
        }
    }
}

/// Raw CLI argument specification for a TDT LoRA fine-tuning invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtFinetuneSpec {
    /// Speaker scope controlling privacy and replay rules.
    pub scope: SpeakerScope,
    /// Path to the base `.apr` TDT model checkpoint.
    pub base_model: PathBuf,
    /// Output path where the trained adapter artifact will be written.
    pub adapter_out: PathBuf,
    /// LoRA bottleneck rank (`1..=64`).
    pub rank: usize,
    /// LoRA scaling factor (`finite`, `> 0.0`).
    pub alpha: f32,
    /// Total optimization steps (`> 0`).
    pub steps: usize,
    /// Optimizer learning rate (`finite`, `(0.0, 0.1]`).
    pub lr: f32,
    /// Fraction of public replay samples mixed into each batch (`[0.0, 1.0]`).
    pub public_replay_ratio: f32,
    /// Whether quantization-aware training (QAT) is enabled.
    pub quant_aware: bool,
    /// Training split take identifiers.
    pub train_ids: Vec<String>,
    /// Holdout evaluation split take identifiers.
    pub holdout_ids: Vec<String>,
}

/// Validated, immutable execution plan produced by [`build_tdt_finetune_plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct TdtFinetunePlan {
    /// Normalized speaker scope label.
    pub scope_label: String,
    /// Validated base model checkpoint path.
    pub base_model: PathBuf,
    /// Validated adapter output path.
    pub adapter_out: PathBuf,
    /// Validated LoRA rank.
    pub rank: usize,
    /// Validated LoRA scaling factor.
    pub alpha: f32,
    /// Validated optimization step count.
    pub steps: usize,
    /// Validated optimizer learning rate.
    pub lr: f32,
    /// Validated public replay ratio.
    pub public_replay_ratio: f32,
    /// Whether quantization-aware training is enabled.
    pub quant_aware: bool,
    /// Number of training split take identifiers.
    pub train_count: usize,
    /// Number of holdout split take identifiers.
    pub holdout_count: usize,
    /// Validated, deduplicated training split take identifiers.
    pub train_ids: Vec<String>,
    /// Validated, deduplicated holdout split take identifiers.
    pub holdout_ids: Vec<String>,
}

/// Top-level TDT CLI subcommand specification before validation.
#[derive(Debug, Clone, PartialEq)]
pub enum TdtCommand {
    /// Convert a checkpoint into an `.apr` TDT bundle.
    Convert(TdtConvertSpec),
    /// Transcribe audio using a TDT model.
    Transcribe(TdtTranscribeSpec),
    /// Fine-tune a TDT LoRA adapter with privacy and replay guards.
    Finetune(TdtFinetuneSpec),
}

/// Validated execution plan produced by [`validate_tdt_command`].
#[derive(Debug, Clone, PartialEq)]
pub enum TdtDispatchPlan {
    /// Validated conversion plan.
    Convert(TdtConvertPlan),
    /// Validated transcription plan.
    Transcribe(TdtTranscribePlan),
    /// Validated fine-tuning plan.
    Finetune(TdtFinetunePlan),
}

/// Structured result returned by a [`TdtBackend`] execution.
#[derive(Debug, Clone, PartialEq)]
pub enum TdtDispatchOutput {
    /// Summary of a completed checkpoint conversion.
    Converted {
        /// Destination `.apr` artifact path.
        output_path: PathBuf,
        /// Quantization mode written into the bundle.
        quant: TdtQuantMode,
        /// Number of tensors converted.
        num_tensors: usize,
    },
    /// Summary of a completed transcription run.
    Transcribed(TdtCliTranscript),
    /// Summary of a completed fine-tuning run.
    Finetuned {
        /// Immutable plan that was executed.
        plan: TdtFinetunePlan,
        /// Final finite non-negative training loss.
        final_loss: f32,
    },
}

/// Backend execution seam invoked by [`dispatch_tdt_command`] after validation succeeds.
pub trait TdtBackend {
    /// Executes a validated TDT checkpoint conversion plan.
    fn execute_convert(&mut self, plan: &TdtConvertPlan)
        -> Result<TdtDispatchOutput, &'static str>;

    /// Executes a validated TDT transcription plan.
    fn execute_transcribe(
        &mut self,
        plan: &TdtTranscribePlan,
    ) -> Result<TdtDispatchOutput, &'static str>;

    /// Executes a validated TDT fine-tuning plan.
    fn execute_finetune(
        &mut self,
        plan: &TdtFinetunePlan,
    ) -> Result<TdtDispatchOutput, &'static str>;
}

/// Validates that `path` is non-empty and not whitespace-only.
pub fn validate_non_empty_path(path: &Path, err: &'static str) -> Result<(), &'static str> {
    if path.as_os_str().is_empty() {
        return Err(err);
    }
    if let Some(text) = path.to_str() {
        if text.trim().is_empty() {
            return Err(err);
        }
    }
    Ok(())
}

fn validate_optional_path(path: Option<&Path>, err: &'static str) -> Result<(), &'static str> {
    if let Some(inner) = path {
        validate_non_empty_path(inner, err)?;
    }
    Ok(())
}

/// Validates a [`TdtConvertSpec`] and constructs an immutable [`TdtConvertPlan`].
pub fn validate_tdt_convert(spec: &TdtConvertSpec) -> Result<TdtConvertPlan, &'static str> {
    validate_non_empty_path(&spec.input_path, "input_path must not be empty")?;
    validate_non_empty_path(&spec.output_path, "output_path must not be empty")?;
    if spec.input_path == spec.output_path {
        return Err("output_path must differ from input_path");
    }
    let quant = TdtQuantMode::parse(&spec.quant_mode)?;
    let arch = spec.arch.trim();
    if arch.is_empty() {
        return Err("arch must not be empty");
    }
    validate_optional_path(
        spec.vocab_path.as_deref(),
        "vocab_path must not be empty when specified",
    )?;
    if spec.vocab_path.as_deref() == Some(spec.output_path.as_path()) {
        return Err("output_path must differ from vocab_path");
    }
    Ok(TdtConvertPlan {
        input_path: spec.input_path.clone(),
        output_path: spec.output_path.clone(),
        quant,
        arch: arch.to_string(),
        vocab_path: spec.vocab_path.clone(),
    })
}

/// Validates a [`TdtTranscribeSpec`] and constructs an immutable [`TdtTranscribePlan`].
pub fn validate_tdt_transcribe(
    spec: &TdtTranscribeSpec,
) -> Result<TdtTranscribePlan, &'static str> {
    validate_non_empty_path(&spec.model_path, "model_path must not be empty")?;
    validate_non_empty_path(&spec.audio_path, "audio_path must not be empty")?;
    validate_optional_path(
        spec.vocab_path.as_deref(),
        "vocab_path must not be empty when specified",
    )?;
    if spec.vocab_path.as_deref() == Some(spec.output_path.as_path()) {
        return Err("output_path must differ from vocab_path");
    }
    validate_optional_path(
        spec.adapter_path.as_deref(),
        "adapter_path must not be empty when specified",
    )?;
    if spec.max_symbols_per_step == 0 {
        return Err("max_symbols_per_step must be greater than 0");
    }
    if !spec.frame_shift_secs.is_finite() || spec.frame_shift_secs <= 0.0 {
        return Err("frame_shift_secs must be finite and greater than 0");
    }
    if !spec.hotword_bias.is_finite() || spec.hotword_bias < 0.0 {
        return Err("hotword_bias must be finite and non-negative");
    }
    Ok(TdtTranscribePlan {
        model_path: spec.model_path.clone(),
        audio_path: spec.audio_path.clone(),
        vocab_path: spec.vocab_path.clone(),
        adapter_path: spec.adapter_path.clone(),
        max_symbols_per_step: spec.max_symbols_per_step,
        frame_shift_secs: spec.frame_shift_secs,
        hotword_bias: spec.hotword_bias,
    })
}

/// Validates that all PCM samples are finite and returns the duration in seconds
/// at [`TDT_SAMPLE_RATE_HZ`].
pub fn validate_pcm_samples(pcm: &[f32]) -> Result<f32, &'static str> {
    if pcm.iter().any(|sample| !sample.is_finite()) {
        return Err("pcm samples must all be finite");
    }
    let duration_secs = pcm.len() as f32 / TDT_SAMPLE_RATE_HZ as f32;
    if !duration_secs.is_finite() {
        return Err("computed audio duration is not finite");
    }
    Ok(duration_secs)
}

/// Formats emitted token IDs as space-separated decimal integers for raw CLI output.
pub fn format_token_ids(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

fn normalize_lexical_path(path: &Path) -> Result<PathBuf, &'static str> {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::Normal(c) => out.push(c),
            Component::ParentDir => {
                if !out.pop() {
                    return Err("path traverses above root directory");
                }
            }
        }
    }
    Ok(out)
}

fn resolve_normalized_and_canonical(path: &Path) -> Result<(PathBuf, PathBuf), &'static str> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        let cwd = std::env::current_dir()
            .map_err(|_| "cannot resolve current working directory for adapter_out")?;
        cwd.join(path)
    };
    let normalized = normalize_lexical_path(&abs)?;
    let mut cur = normalized.clone();
    let mut suffix: Vec<OsString> = Vec::new();
    loop {
        match fs::symlink_metadata(&cur) {
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let name = cur
                    .file_name()
                    .ok_or("cannot resolve existing ancestor for adapter_out")?;
                suffix.push(name.to_os_string());
                if !cur.pop() {
                    return Err("cannot resolve existing ancestor for adapter_out");
                }
            }
            Err(_) => return Err("cannot inspect ancestor metadata for adapter_out"),
        }
    }
    let mut canonical =
        fs::canonicalize(&cur).map_err(|_| "cannot canonicalize ancestor for adapter_out")?;
    for part in suffix.into_iter().rev() {
        canonical.push(part);
    }
    Ok((normalized, canonical))
}

fn check_no_git_ancestor(path: &Path) -> Result<(), &'static str> {
    for ancestor in path.ancestors() {
        if ancestor.as_os_str().is_empty() {
            continue;
        }
        match fs::symlink_metadata(ancestor.join(".git")) {
            Ok(_) => {
                return Err("private speaker adapter_out must not reside inside a git repository");
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(
                    "cannot verify git repository boundary for private speaker adapter_out",
                );
            }
        }
    }
    Ok(())
}

/// Validates that the adapter output path is non-empty and, for private
/// speaker scopes, does not reside inside any git repository (including via
/// relative paths, `..` traversal, or symlinks).
pub fn validate_adapter_output_path(
    scope: &SpeakerScope,
    out_path: &Path,
) -> Result<(), &'static str> {
    validate_non_empty_path(out_path, "adapter_out path must not be empty")?;
    if !scope.is_private() {
        return Ok(());
    }
    let (normalized, canonical) = resolve_normalized_and_canonical(out_path)?;
    check_no_git_ancestor(&normalized)?;
    check_no_git_ancestor(&canonical)?;
    Ok(())
}

fn collect_non_empty_ids<'a>(
    ids: &'a [String],
    empty_list_err: &'static str,
    blank_item_err: &'static str,
    dup_item_err: &'static str,
) -> Result<(Vec<String>, HashSet<&'a str>), &'static str> {
    if ids.is_empty() {
        return Err(empty_list_err);
    }
    let mut set = HashSet::with_capacity(ids.len());
    let mut cleaned = Vec::with_capacity(ids.len());
    for id in ids {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err(blank_item_err);
        }
        if !set.insert(trimmed) {
            return Err(dup_item_err);
        }
        cleaned.push(trimmed.to_string());
    }
    Ok((cleaned, set))
}

/// Validates that `train_ids` and `holdout_ids` are both non-empty, contain no
/// blank or duplicate identifiers, and share no overlapping take identifiers.
pub fn validate_holdout_disjoint(
    train_ids: &[String],
    holdout_ids: &[String],
) -> Result<(), &'static str> {
    let (_train_vec, train_set) = collect_non_empty_ids(
        train_ids,
        "train_ids must not be empty",
        "train_ids must not contain empty identifiers",
        "train_ids must not contain duplicate identifiers",
    )?;
    let (_holdout_vec, holdout_set) = collect_non_empty_ids(
        holdout_ids,
        "holdout_ids must not be empty",
        "holdout_ids must not contain empty identifiers",
        "holdout_ids must not contain duplicate identifiers",
    )?;
    if train_set.is_disjoint(&holdout_set) {
        Ok(())
    } else {
        Err("train_ids and holdout_ids must be disjoint")
    }
}

/// Validates that `public_replay_ratio` is finite, within `[0.0, 1.0]`, and
/// meets the minimum threshold (`>= 0.70`) for [`SpeakerScope::PublicShowcase`].
pub fn validate_replay_policy(
    scope: &SpeakerScope,
    public_replay_ratio: f32,
) -> Result<(), &'static str> {
    if !public_replay_ratio.is_finite() || !(0.0..=1.0).contains(&public_replay_ratio) {
        return Err("public_replay_ratio must be finite and within [0.0, 1.0]");
    }
    if *scope == SpeakerScope::PublicShowcase && public_replay_ratio < MIN_PUBLIC_SHOWCASE_REPLAY {
        return Err("PublicShowcase scope requires public_replay_ratio >= 0.70");
    }
    Ok(())
}

/// Validates LoRA rank (`1..=64`), LoRA scaling factor (`finite`, `> 0.0`),
/// optimization steps (`> 0`), and learning rate (`finite`, `0.0 < lr <= 0.1`).
pub fn validate_hyperparams(
    rank: usize,
    alpha: f32,
    steps: usize,
    lr: f32,
) -> Result<(), &'static str> {
    if !(MIN_LORA_RANK..=MAX_LORA_RANK).contains(&rank) {
        return Err("rank must be within 1..=64");
    }
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err("alpha must be finite and greater than 0");
    }
    if steps == 0 {
        return Err("steps must be greater than 0");
    }
    if !lr.is_finite() || lr <= 0.0 || lr > MAX_LEARNING_RATE {
        return Err("lr must be finite and within (0.0, 0.1]");
    }
    Ok(())
}

/// Runs all fail-closed TDT fine-tuning validators and builds an immutable
/// [`TdtFinetunePlan`] if every check succeeds.
pub fn build_tdt_finetune_plan(spec: &TdtFinetuneSpec) -> Result<TdtFinetunePlan, &'static str> {
    if let SpeakerScope::Private(name) = &spec.scope {
        if name.trim().is_empty() {
            return Err("private speaker scope label must not be empty");
        }
    }
    validate_non_empty_path(&spec.base_model, "base_model path must not be empty")?;
    validate_adapter_output_path(&spec.scope, &spec.adapter_out)?;
    if spec.base_model == spec.adapter_out {
        return Err("adapter_out must differ from base_model");
    }
    let (train_ids, train_set) = collect_non_empty_ids(
        &spec.train_ids,
        "train_ids must not be empty",
        "train_ids must not contain empty identifiers",
        "train_ids must not contain duplicate identifiers",
    )?;
    let (holdout_ids, holdout_set) = collect_non_empty_ids(
        &spec.holdout_ids,
        "holdout_ids must not be empty",
        "holdout_ids must not contain empty identifiers",
        "holdout_ids must not contain duplicate identifiers",
    )?;
    if !train_set.is_disjoint(&holdout_set) {
        return Err("train_ids and holdout_ids must be disjoint");
    }
    validate_replay_policy(&spec.scope, spec.public_replay_ratio)?;
    validate_hyperparams(spec.rank, spec.alpha, spec.steps, spec.lr)?;
    let _total_examples = train_ids
        .len()
        .checked_add(holdout_ids.len())
        .ok_or("dataset split size overflow")?;

    Ok(TdtFinetunePlan {
        scope_label: spec.scope.label(),
        base_model: spec.base_model.clone(),
        adapter_out: spec.adapter_out.clone(),
        rank: spec.rank,
        alpha: spec.alpha,
        steps: spec.steps,
        lr: spec.lr,
        public_replay_ratio: spec.public_replay_ratio,
        quant_aware: spec.quant_aware,
        train_count: train_ids.len(),
        holdout_count: holdout_ids.len(),
        train_ids,
        holdout_ids,
    })
}

/// Validates any [`TdtCommand`] into an immutable [`TdtDispatchPlan`].
pub fn validate_tdt_command(cmd: &TdtCommand) -> Result<TdtDispatchPlan, &'static str> {
    match cmd {
        TdtCommand::Convert(spec) => validate_tdt_convert(spec).map(TdtDispatchPlan::Convert),
        TdtCommand::Transcribe(spec) => {
            validate_tdt_transcribe(spec).map(TdtDispatchPlan::Transcribe)
        }
        TdtCommand::Finetune(spec) => build_tdt_finetune_plan(spec).map(TdtDispatchPlan::Finetune),
    }
}

fn validate_dispatch_output(
    plan: &TdtDispatchPlan,
    output: &TdtDispatchOutput,
) -> Result<(), &'static str> {
    match (plan, output) {
        (TdtDispatchPlan::Convert(_), TdtDispatchOutput::Converted { .. }) => Ok(()),
        (TdtDispatchPlan::Transcribe(_), TdtDispatchOutput::Transcribed(transcript)) => {
            if !transcript.duration_secs.is_finite() || transcript.duration_secs < 0.0 {
                return Err("backend returned non-finite or negative transcript duration");
            }
            Ok(())
        }
        (TdtDispatchPlan::Finetune(_), TdtDispatchOutput::Finetuned { final_loss, .. }) => {
            if !final_loss.is_finite() || *final_loss < 0.0 {
                return Err("backend returned non-finite or negative final_loss");
            }
            Ok(())
        }
        _ => Err("backend returned mismatched output variant for TDT command"),
    }
}

/// Validates `cmd` fail-closed and dispatches the resulting immutable plan to `backend`.
///
/// If validation fails, `backend` is never invoked. Backend outputs are checked
/// for command-variant agreement and finite, non-negative numerical fields
/// before returning.
pub fn dispatch_tdt_command<B: TdtBackend>(
    cmd: &TdtCommand,
    backend: &mut B,
) -> Result<TdtDispatchOutput, &'static str> {
    let plan = validate_tdt_command(cmd)?;
    let output = match &plan {
        TdtDispatchPlan::Convert(convert_plan) => backend.execute_convert(convert_plan)?,
        TdtDispatchPlan::Transcribe(transcribe_plan) => {
            backend.execute_transcribe(transcribe_plan)?
        }
        TdtDispatchPlan::Finetune(finetune_plan) => backend.execute_finetune(finetune_plan)?,
    };
    validate_dispatch_output(&plan, &output)?;
    Ok(output)
}

#[cfg(test)]
#[path = "tdt_cmd_tests.rs"]
mod tests;
