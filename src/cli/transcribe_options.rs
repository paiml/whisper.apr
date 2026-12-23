//! `transcribe` options: the audio range (`--offset-t`, `--duration`).

use super::commands::{CliError, CliResult};
use crate::TranscriptionResult;

/// Samples in one millisecond of 16 kHz audio.
const SAMPLES_PER_MS: usize = 16;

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
