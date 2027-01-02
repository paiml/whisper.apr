//! `transcribe` options: the audio range (`--offset-t`, `--duration`) and the refusal of
//! options that nothing reads.
//!
//! An option that is accepted and ignored gives the user a normal exit and a wrong idea of
//! what was run. Every option therefore either has its effect or is refused before any
//! model is loaded.

use super::args::{
    Args, BatchArgs, DiagnoseArgs, OutputFormatArg, ParityArgs, RecordArgs, SummarizeFormat,
    TestArgs, TranscribeArgs, TranscribeFolderArgs,
};
use super::commands::{CliError, CliResult};
use crate::format::ModelFamily;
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
            "--draft-file with --beam-size",
            args.draft_file.is_some() && args.beam_size > 0,
        ),
        (
            "--draft-file with --temperature",
            args.draft_file.is_some() && args.temperature > 0.0,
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
        ("--word-thold", args.word_thold.is_some()),
        (
            "--split-on-word without --max-len",
            args.split_on_word && args.max_len == 0,
        ),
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
    if let Some(thold) = args.no_speech_thold {
        if !thold.is_finite() || !(0.0..=1.0).contains(&thold) {
            return Err(CliError::InvalidArgument(format!(
                "--no-speech-thold must be finite and in [0.0, 1.0], got {thold}"
            )));
        }
    }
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

/// Refuse `batch` options that have no effect in this build before any I/O or model load (#185).
///
/// `--parallel 1` asks for single-worker serial execution, which already happens.
/// `--cache-dir` is honoured by model loading.
///
/// # Errors
/// `InvalidArgument` naming every unread option.
pub(crate) fn reject_unread_batch_options(args: &BatchArgs) -> CliResult<()> {
    if args.parallel == Some(0) {
        return Err(CliError::InvalidArgument(
            "--parallel must be at least 1, got 0".to_string(),
        ));
    }
    let refused: Vec<&'static str> = [
        ("--zram-optimized", args.zram_optimized),
        (
            "--parallel",
            matches!(args.parallel, Some(workers) if workers > 1),
        ),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported: batch has no effect for it yet (whisper-apr#185, #154). \
         Remove the option(s); the batch run is the same without them.",
        refused.join(", ")
    )))
}

/// The global flags that `export` follows: subcommand `-v/--verbose` enables verbose
/// output alongside global `--verbose`, while respecting global `--quiet`.
pub(crate) fn export_effective_global(global: &Args, subcommand_verbose: bool) -> Args {
    Args {
        verbose: (global.verbose || subcommand_verbose) && !global.quiet,
        ..global.clone()
    }
}

/// Refuse `transcribe-folder` options that have no effect in this build before any I/O or model load (#185).
///
/// `--cache-dir` is honoured by model loading.
///
/// # Errors
/// `InvalidArgument` naming every unread option.
pub(crate) fn reject_unread_folder_options(args: &TranscribeFolderArgs) -> CliResult<()> {
    let refused: Vec<&'static str> = [
        ("--zram-optimized", args.zram_optimized),
        ("--gpu", args.gpu),
        ("--trace-anomalies", args.trace_anomalies),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported: transcribe-folder has no effect for it yet (whisper-apr#185, #154). \
         Remove the option(s); the run is the same without them.",
        refused.join(", ")
    )))
}

/// Refuse `test` options that have no effect in this build before running any backend test (#185).
///
/// # Errors
/// `InvalidArgument` naming every unread option.
pub(crate) fn reject_unread_test_options(args: &TestArgs) -> CliResult<()> {
    let refused: Vec<&'static str> = [
        ("--demo", args.demo.is_some()),
        ("--pipeline", args.pipeline.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported: test has no effect for it yet (whisper-apr#185, #154). \
         Remove the option(s); the backend smoke test is the same without them.",
        refused.join(", ")
    )))
}

/// Refuse `parity` options that have no effect or are out of range before any I/O or model load (#185).
///
/// `verify_text_parity()` checks text WER only and does not evaluate timestamps; the default
/// `--timestamp-tolerance 50` is accepted, while non-default overrides and `--include-hf` are
/// refused so they cannot silently pass without effect.
///
/// # Errors
/// `InvalidArgument` for invalid `--max-wer` or any unread option.
pub(crate) fn reject_unread_parity_options(args: &ParityArgs) -> CliResult<()> {
    if !args.max_wer.is_finite() || !(0.0..=1.0).contains(&args.max_wer) {
        return Err(CliError::InvalidArgument(format!(
            "--max-wer must be finite and in [0.0, 1.0], got {}",
            args.max_wer
        )));
    }
    let refused: Vec<&'static str> = [
        ("--include-hf", args.include_hf),
        ("--timestamp-tolerance", args.timestamp_tolerance_ms != 50),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported: parity has no effect for it yet (whisper-apr#185, #154). \
         Remove the option(s); the parity check is the same without them.",
        refused.join(", ")
    )))
}

/// Refuse invalid or unread `record` options before listing devices or starting capture (#185).
///
/// # Errors
/// `InvalidArgument` for `--sample-rate 0` or recording flags combined with `--list-devices`.
pub(crate) fn reject_unread_record_options(args: &RecordArgs) -> CliResult<()> {
    if args.sample_rate == 0 {
        return Err(CliError::InvalidArgument(
            "--sample-rate must be greater than 0, got 0".to_string(),
        ));
    }
    if !args.list_devices {
        return Ok(());
    }
    let refused: Vec<&'static str> = [
        ("--device", args.device.is_some()),
        ("--sample-rate", args.sample_rate != 16000),
        ("--duration", args.duration.is_some()),
        ("--output", args.output.is_some()),
        ("--live", args.live),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported with --list-devices: listing audio devices ignores capture options \
         (whisper-apr#185, #154). Remove the option(s) or omit --list-devices.",
        refused.join(", ")
    )))
}

/// Refuse `diagnose` options that have no effect without their required counterpart (#185).
///
/// # Errors
/// `InvalidArgument` if `--full` is passed without `--model`.
pub(crate) fn reject_unread_diagnose_options(args: &DiagnoseArgs) -> CliResult<()> {
    if args.full && args.model.is_none() {
        return Err(CliError::InvalidArgument(
            "--full without --model not supported: full model diagnostics require --model <PATH> \
             (whisper-apr#185, #154)."
                .to_string(),
        ));
    }
    Ok(())
}

/// Options set on the command line that a Moonshine model cannot act on.
///
/// Moonshine decodes from a single start token and has no `<|nospeech|>` token. `--language en`
/// and the default `auto` ask for what the English model already does.
fn moonshine_unread_options(args: &TranscribeArgs) -> Vec<&'static str> {
    let other_language = !matches!(args.language.as_str(), "auto" | "en");
    [
        ("--no-speech-thold", args.no_speech_thold.is_some()),
        ("--draft-file", args.draft_file.is_some()),
        ("--prompt", !args.prompt.is_empty()),
        ("--terms", args.terms.is_some()),
        ("--translate", args.translate),
        ("--language", other_language),
        ("--word-timestamps", args.word_timestamps),
        ("--max-len", args.max_len > 0),
        ("--split-on-word", args.split_on_word),
        ("-o wts", args.format == OutputFormatArg::Wts),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect()
}

fn parakeet_unread_word_options(args: &TranscribeArgs) -> Vec<&'static str> {
    [
        ("--word-timestamps", args.word_timestamps),
        ("--max-len", args.max_len > 0),
        ("--split-on-word", args.split_on_word),
        ("-o wts", args.format == OutputFormatArg::Wts),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect()
}

fn reject_missing_bpe_merges(args: &TranscribeArgs, has_terms: bool) -> CliResult<()> {
    let has_prompt = !args.prompt.is_empty();
    let has_hotwords = args.hotwords.iter().any(|h| !h.trim().is_empty());
    let refused: Vec<&'static str> = [
        ("--prompt", has_prompt),
        ("--hotwords", has_hotwords),
        ("--terms", has_terms),
        ("--draft-file", args.draft_file.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(CliError::InvalidArgument(format!(
        "{} not supported on a model without BPE merge rules: terms would split into single \
         bytes (whisper-apr#213). Use a model whose vocabulary includes BPE merges, or remove \
         the option(s).",
        refused.join(", ")
    )))
}

fn reject_overlong_prompt(
    effective_prompt: &str,
    flag_label: &str,
    model: &WhisperApr,
) -> CliResult<()> {
    if effective_prompt.is_empty() {
        return Ok(());
    }
    let max_prompt = (model.config().n_text_ctx as usize / 2).min(224);
    let tokens = model.tokenizer().encode(effective_prompt).map_err(|e| {
        CliError::InvalidArgument(format!("{flag_label} could not be tokenized: {e}"))
    })?;
    if tokens.len() > max_prompt {
        return Err(CliError::InvalidArgument(format!(
            "{flag_label} encodes to {} tokens, exceeding the {} token limit (whisper-apr#213); \
             shorten the prompt or terms list so terms are not silently dropped from the front.",
            tokens.len(),
            max_prompt
        )));
    }
    Ok(())
}

/// Refuse options that the loaded model cannot act on.
///
/// `terms` must be the already-loaded `--terms` entries (parsed once before model load)
/// so model validation and execution inspect the exact same entries without TOCTOU.
///
/// # Errors
/// `InvalidArgument` naming every such option.
pub(crate) fn reject_model_options(
    args: &TranscribeArgs,
    terms: &[super::terms_file::TermEntry],
    model: &WhisperApr,
) -> CliResult<()> {
    if model.config().model_family == ModelFamily::Moonshine {
        let refused = moonshine_unread_options(args);
        if refused.is_empty() {
            return Ok(());
        }
        return Err(CliError::InvalidArgument(format!(
            "{} not supported on a Moonshine model: it decodes from a single start token and \
             has no Whisper special tokens. Remove the option(s); the transcript is the same \
             without them.",
            refused.join(", ")
        )));
    }

    if model.is_parakeet() {
        if args.draft_file.is_some() {
            return Err(CliError::InvalidArgument(
                "--draft-file is not supported on a Parakeet model: script-as-draft verification \
                 requires a Whisper decoder."
                    .to_string(),
            ));
        }
        let refused = parakeet_unread_word_options(args);
        if !refused.is_empty() {
            return Err(CliError::InvalidArgument(format!(
                "{} not supported on a Parakeet model: word-level cross-attention alignment \
                 requires a Whisper model. Remove the option(s).",
                refused.join(", ")
            )));
        }
    }

    let has_prompt = !args.prompt.is_empty();
    let has_terms = !terms.is_empty();

    if !model.tokenizer().has_bpe_merges() {
        reject_missing_bpe_merges(args, has_terms)?;
    }

    let effective_prompt = if has_terms {
        super::terms_file::merge_terms_into_prompt(&args.prompt, terms)
    } else {
        args.prompt.clone()
    };
    let flag_label = match (has_prompt, has_terms) {
        (true, true) => "--prompt/--terms",
        (false, true) => "--terms",
        _ => "--prompt",
    };
    reject_overlong_prompt(&effective_prompt, flag_label, model)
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
        for word in &mut segment.words {
            word.start += shift;
            word.end += shift;
        }
    }
    Ok(result)
}

#[cfg(test)]
#[path = "transcribe_options_tests.rs"]
mod tests;
