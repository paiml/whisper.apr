//! `transcribe` options: the audio range (`--offset-t`, `--duration`) and the refusal of
//! options that nothing reads.
//!
//! An option that is accepted and ignored gives the user a normal exit and a wrong idea of
//! what was run. Every option therefore either has its effect or is refused before any
//! model is loaded.

use super::args::{
    Args, BackendArg, BenchmarkArgs, ModelSize, OutputFormatArg, SummarizeFormat, TranscribeArgs,
    TranslateArgs,
};
use super::commands::{CliError, CliResult};
use crate::format::ModelFamily;
use crate::tokenizer::special_tokens::SpecialTokens;
use crate::{TranscriptionResult, WhisperApr};

/// Samples in one millisecond of 16 kHz audio.
const SAMPLES_PER_MS: usize = 16;

/// The global flags that the messages of `transcribe` follow: `--no-prints` hides what
/// `--quiet` hides. It does not hide errors or the transcript.
pub(crate) fn message_flags(global: &Args, no_prints: bool) -> Args {
    Args {
        quiet: global.quiet || no_prints,
        verbose: global.verbose && !no_prints,
        ..global.clone()
    }
}

/// Options set on the command line that have no effect in this build.
///
/// Not listed, because the requested effect is what already happens: `--no-gpu` without
/// `--gpu`, `--no-fallback`, `--no-flash-attn`, and a numeric option set to
/// the value that means "off" (`--offset-n 0`, `--audio-ctx 0`, `--max-context=-1`,
/// `--processors 1`, `--speed 1`, `--temperature 0`). Greedy decoding never reads the
/// temperature; a beam search does, so `--temperature` is refused only without one.
fn unread_options(args: &TranscribeArgs) -> Vec<&'static str> {
    let txt = args.format == OutputFormatArg::Txt;
    let no_summary = !args.summarize;
    [
        ("--detect-language", args.detect_language),
        ("--offset-n", args.offset_n != 0),
        ("--max-context", args.max_context >= 0),
        ("--audio-ctx", args.audio_ctx != 0),
        ("--best-of", args.best_of.is_some()),
        (
            "--temperature without --beam-size",
            args.beam_size <= 0 && args.temperature > 0.0,
        ),
        ("--temperature-inc", args.temperature_inc.is_some()),
        ("--timestamps with txt output", args.timestamps && txt),
        (
            "--no-timestamps with timed output",
            args.no_timestamps && !txt,
        ),
        ("--entropy-thold", args.entropy_thold.is_some()),
        ("--logprob-thold", args.logprob_thold.is_some()),
        (
            "--no-speech-thold with --beam-size",
            args.beam_size > 0 && args.no_speech_thold.is_some(),
        ),
        ("--suppress-regex", !args.suppress_regex.is_empty()),
        ("--grammar", !args.grammar.is_empty()),
        ("--grammar-rule", !args.grammar_rule.is_empty()),
        ("--grammar-penalty", args.grammar_penalty.is_some()),
        ("--vad", args.vad),
        ("--vad-model", args.vad_model.is_some()),
        ("--vad-threshold", args.vad_threshold.is_some()),
        ("--vad-min-speech-ms", args.vad_min_speech_ms.is_some()),
        ("--vad-min-silence-ms", args.vad_min_silence_ms.is_some()),
        ("--vad-max-speech-s", args.vad_max_speech_s.is_some()),
        ("--vad-pad-ms", args.vad_pad_ms.is_some()),
        ("--vad-overlap", args.vad_overlap.is_some()),
        ("--processors", args.processors != 1),
        ("--no-gpu with --gpu", args.no_gpu && args.gpu),
        ("--flash-attn", args.flash_attn),
        ("--print-special", args.print_special),
        ("--colors", args.colors),
        ("--confidence", args.confidence),
        ("--progress", args.progress),
        ("--print-memory", args.print_memory),
        ("--hallucination-filter", args.hallucination_filter),
        ("--speed", (args.speed - 1.0).abs() > f32::EPSILON),
        ("--cache-dir", args.cache_dir.is_some()),
        ("--zram-optimized", args.zram_optimized),
        (
            "--lfm2-model without --summarize",
            no_summary && args.lfm2_model.is_some(),
        ),
        (
            "--summary-output without --summarize",
            no_summary && args.summary_output.is_some(),
        ),
        (
            "--summary-format without --summarize",
            no_summary && args.summary_format != SummarizeFormat::Json,
        ),
        ("--action-items", args.action_items),
        ("--key-points", args.key_points),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect()
}

/// Refuse options that would be ignored, before any audio or model is loaded.
///
/// # Errors
/// `InvalidArgument` naming every such option.
#[provable_contracts_macros::contract(
    "whisper-transcribe-options-v1",
    equation = "no_silent_option"
)]
pub(crate) fn reject_unread_options(args: &TranscribeArgs) -> CliResult<()> {
    let refused = unread_options(args);
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported: transcribe has no effect for it yet (whisper-apr#154). \
         Remove the option(s); the transcript is the same without them.",
        refused.join(", ")
    )))
}

/// Reason `large-v3-turbo` is refused for translation (openai/whisper README).
const TURBO_NO_TRANSLATE: &str = "this model was not trained to translate, use tiny to large-v3";

/// Kind of model for checking which options it can act on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    MultilingualWhisper,
    LargeV3Turbo,
    EnglishOnly,
    Moonshine,
    Other,
}

impl ModelKind {
    fn of(model: &WhisperApr) -> Self {
        let cfg = model.config();
        let specials = SpecialTokens::from_vocab_size(cfg.n_vocab as usize);
        let is_turbo = (cfg.n_vocab, cfg.n_audio_layer, cfg.n_text_layer) == (51866, 32, 4);
        match (cfg.model_family, specials) {
            (ModelFamily::Moonshine, _) => Self::Moonshine,
            (ModelFamily::Whisper, _) if is_turbo => Self::LargeV3Turbo,
            (ModelFamily::Whisper, Some(s)) if s.is_multilingual => Self::MultilingualWhisper,
            (ModelFamily::Whisper, Some(_)) => Self::EnglishOnly,
            _ => Self::Other,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Moonshine => "a Moonshine model",
            Self::EnglishOnly => "an English-only Whisper model",
            Self::LargeV3Turbo => "large-v3-turbo",
            Self::MultilingualWhisper | Self::Other => "this model",
        }
    }
}

/// Refuse options that the loaded model cannot act on.
///
/// `--language en` and the default `auto` ask for what an English model already does.
///
/// # Errors
/// `InvalidArgument` naming every such option.
pub(crate) fn reject_model_options(args: &TranscribeArgs, model: &WhisperApr) -> CliResult<()> {
    let kind = ModelKind::of(model);
    let other_language = !matches!(args.language.as_str(), "auto" | "en");
    let moonshine = [
        ("--no-speech-thold", args.no_speech_thold.is_some()),
        ("--prompt", !args.prompt.is_empty()),
        ("--translate", args.translate),
        ("--language", other_language),
    ];
    let english = [
        ("--translate", args.translate),
        ("--language", other_language),
    ];
    let turbo = [("--translate", args.translate)];
    let (reason, table): (&'static str, &[(&'static str, bool)]) = match kind {
        ModelKind::Moonshine => (
            "it decodes from a single start token and has no Whisper special tokens",
            &moonshine,
        ),
        ModelKind::EnglishOnly => ("it has no language or task tokens", &english),
        ModelKind::LargeV3Turbo => (TURBO_NO_TRANSLATE, &turbo),
        ModelKind::MultilingualWhisper | ModelKind::Other => return Ok(()),
    };
    let refused: Vec<_> = table
        .iter()
        .filter_map(|&(name, set)| set.then_some(name))
        .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported on {}: {reason}. Remove the option(s); the transcript is the same \
         without them.",
        refused.join(", "),
        kind.name()
    )))
}

/// Refuse `benchmark` options that have no effect, before any model is loaded.
pub(crate) fn reject_benchmark_options(args: &BenchmarkArgs) -> CliResult<()> {
    let whisper = [
        ("--backend", args.backend != BackendArg::Simd),
        ("--component without --lfm2", args.component != "all"),
        ("--seq-len without --lfm2", args.seq_len != 128),
        ("--full-size without --lfm2", args.full_size),
    ];
    let lfm2 = [
        ("--backend", args.backend != BackendArg::Simd),
        ("--model-path with --lfm2", args.model_path.is_some()),
        ("a Whisper model with --lfm2", args.model != ModelSize::Tiny),
    ];
    let (reason, table): (&'static str, &[(&'static str, bool)]) = if args.lfm2 {
        ("benchmark --lfm2 runs on CPU with its own config", &lfm2)
    } else {
        (
            "benchmark runs on CPU (simd); LFM2 options need --lfm2",
            &whisper,
        )
    };
    let refused: Vec<_> = table
        .iter()
        .filter_map(|&(name, set)| set.then_some(name))
        .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported: {reason} (whisper-apr#222).",
        refused.join(", ")
    )))
}

/// Refuse `translate` options that have no effect, before any audio or model is loaded.
///
/// # Errors
/// `InvalidArgument` when `--gpu` is set.
pub(crate) fn reject_translate_options(args: &TranslateArgs) -> CliResult<()> {
    if !args.gpu {
        return Ok(());
    }
    Err(CliError::InvalidArgument(
        "--gpu not supported: translate runs on the CPU (whisper-apr#222). \
         Remove --gpu, or use `transcribe --translate --gpu`."
            .to_string(),
    ))
}

/// Refuse a model that cannot translate.
///
/// # Errors
/// `InvalidArgument` when the model cannot translate.
pub(crate) fn require_translation(model: &WhisperApr) -> CliResult<()> {
    let kind = ModelKind::of(model);
    let reason = match kind {
        ModelKind::MultilingualWhisper => return Ok(()),
        ModelKind::LargeV3Turbo => TURBO_NO_TRANSLATE,
        ModelKind::EnglishOnly | ModelKind::Moonshine | ModelKind::Other => {
            "it has no translation task. Use a multilingual Whisper model"
        }
    };
    let msg = format!("{} cannot translate: {reason}.", kind.name());
    Err(CliError::InvalidArgument(msg))
}

/// The part of the audio that `--offset-t` and `--duration` select. A duration of 0, or one
/// that runs past the end, means "to the end".
///
/// # Errors
/// `InvalidArgument` when the offset is at or after the end of the audio.
pub(crate) fn select_range(samples: &[f32], offset_ms: u32, duration_ms: u32) -> CliResult<&[f32]> {
    let start = (offset_ms as usize).saturating_mul(SAMPLES_PER_MS);
    if offset_ms > 0 && start >= samples.len() {
        return Err(CliError::InvalidArgument(format!(
            "--offset-t {offset_ms} is at or after the end of the audio ({} ms)",
            samples.len() / SAMPLES_PER_MS
        )));
    }
    let end = match duration_ms {
        0 => samples.len(),
        ms => start
            .saturating_add((ms as usize).saturating_mul(SAMPLES_PER_MS))
            .min(samples.len()),
    };
    Ok(&samples[start..end])
}

/// Decode the selected range and put the cues back on the time line of the file.
///
/// # Errors
/// The error of `select_range` or of `decode`.
#[provable_contracts_macros::contract(
    "whisper-transcribe-options-v1",
    equation = "range_on_file_timeline"
)]
pub(crate) fn transcribe_range(
    samples: &[f32],
    offset_ms: u32,
    duration_ms: u32,
    decode: impl FnOnce(&[f32]) -> CliResult<TranscriptionResult>,
) -> CliResult<TranscriptionResult> {
    let mut result = decode(select_range(samples, offset_ms, duration_ms)?)?;
    let shift = offset_ms as f32 / 1000.0;
    for segment in &mut result.segments {
        segment.start += shift;
        segment.end += shift;
    }
    Ok(result)
}

#[cfg(test)]
#[path = "transcribe_options_tests.rs"]
mod tests;
