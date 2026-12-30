//! Post-window segment sanitization for long-form Whisper transcription.
//!
//! Applies chunk-level guards after window stitching:
//! - 30-second overlap-boundary word deduplication across adjacent segments.
//! - Trailing-silence outro and repetition hallucination suppression (`#224`).

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::inference::chunk_guards::{
    deduplicate_overlap_words, detect_trailing_silence_secs, is_hallucination_outro,
    ChunkGuardConfig,
};
use crate::Segment;

/// Sanitizes window-decoded segments by deduplicating overlap-boundary words
/// and suppressing trailing hallucination outros over silent tails.
#[must_use]
pub fn sanitize_window_segments(
    segments: Vec<Segment>,
    audio: &[f32],
    sample_rate: u32,
    cfg: &ChunkGuardConfig,
) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::with_capacity(segments.len());

    for mut seg in segments {
        if let Some(prev) = out.last() {
            seg.text = deduplicate_overlap_words(&prev.text, &seg.text, cfg.max_overlap_words);
            if seg.text.trim().is_empty() {
                continue;
            }
        }
        out.push(seg);
    }

    if detect_trailing_silence_secs(audio, sample_rate, cfg) >= cfg.trailing_silence_secs
        && out
            .last()
            .is_some_and(|last| is_hallucination_outro(&last.text))
    {
        out.pop();
    }

    out
}

#[cfg(test)]
#[path = "window_sanitize_tests.rs"]
mod tests;
