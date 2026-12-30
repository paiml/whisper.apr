//! Post-window segment sanitization for long-form Whisper transcription.
//!
//! Applies chunk-level guards after window stitching:
//! - `#187`: Per-segment silence suppression via `should_suppress_no_speech`.
//! - 30-second overlap-boundary word deduplication across overlapping/touching segments.
//! - `#224`: Trailing-silence outro and repetition hallucination stripping.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::inference::chunk_guards::{
    deduplicate_overlap_words_min_k, detect_trailing_silence_secs, should_suppress_no_speech,
    strip_trailing_outro, ChunkGuardConfig,
};
use crate::Segment;

/// Maximum gap (seconds) between adjacent segments to consider them at an overlap/chunk boundary.
const OVERLAP_TIME_TOLERANCE_SECS: f32 = 0.5;

/// Minimum shared words required before stripping overlap across segment boundaries.
const MIN_OVERLAP_WORDS: usize = 2;

/// Sanitizes window-decoded segments by suppressing silent segments (`#187`),
/// deduplicating overlap-boundary words, and stripping trailing hallucination
/// outros over silent tails (`#224`).
#[must_use]
pub fn sanitize_window_segments(
    segments: Vec<Segment>,
    audio: &[f32],
    sample_rate: u32,
    cfg: &ChunkGuardConfig,
) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::with_capacity(segments.len());
    let mut last_end: Option<f32> = None;

    for mut seg in segments {
        if is_silent_segment(&seg, audio, sample_rate, cfg) {
            continue;
        }
        let seg_end = seg.end;
        if let Some(prev) = out.last() {
            if is_near_boundary(last_end, seg.start)
                && dedup_segment_against_prev(prev, &mut seg, cfg)
            {
                last_end = Some(last_end.map_or(seg_end, |e| e.max(seg_end)));
                continue;
            }
        }
        last_end = Some(last_end.map_or(seg_end, |e| e.max(seg_end)));
        out.push(seg);
    }

    strip_silent_tail_outros(&mut out, audio, sample_rate, cfg);
    out
}

/// Returns `true` when `seg` spans audio suppressed by the `#187` no-speech gate.
fn is_silent_segment(
    seg: &Segment,
    audio: &[f32],
    sample_rate: u32,
    cfg: &ChunkGuardConfig,
) -> bool {
    segment_rms_energy(audio, sample_rate, seg.start, seg.end)
        .is_some_and(|rms| should_suppress_no_speech(0.0, rms, cfg))
}

/// Returns `true` when `seg_start` overlaps or touches `last_end` within tolerance.
fn is_near_boundary(last_end: Option<f32>, seg_start: f32) -> bool {
    last_end.is_some_and(|prev_end| seg_start <= prev_end + OVERLAP_TIME_TOLERANCE_SECS)
}

/// Deduplicates `seg` against `prev`; clears `seg.tokens` if mutated.
/// Returns `true` if `seg` became empty and should be dropped.
fn dedup_segment_against_prev(prev: &Segment, seg: &mut Segment, cfg: &ChunkGuardConfig) -> bool {
    let deduped = deduplicate_overlap_words_min_k(
        &prev.text,
        &seg.text,
        cfg.max_overlap_words,
        MIN_OVERLAP_WORDS,
    );
    if deduped != seg.text {
        seg.text = deduped;
        seg.tokens.clear();
    }
    seg.text.trim().is_empty()
}

/// Strips or pops trailing hallucination outro segments that overlap the silent tail (`#224`).
fn strip_silent_tail_outros(
    out: &mut Vec<Segment>,
    audio: &[f32],
    sample_rate: u32,
    cfg: &ChunkGuardConfig,
) {
    if !cfg.trailing_silence_secs.is_finite()
        || cfg.trailing_silence_secs <= 0.0
        || audio.is_empty()
        || sample_rate == 0
    {
        return;
    }
    let trailing_sil = detect_trailing_silence_secs(audio, sample_rate, cfg);
    if trailing_sil < cfg.trailing_silence_secs {
        return;
    }
    let audio_secs = audio.len() as f32 / sample_rate as f32;
    let silent_tail_start = (audio_secs - trailing_sil).max(0.0);
    while let Some(last) = out.last_mut() {
        if last.end <= silent_tail_start {
            break;
        }
        let stripped = strip_trailing_outro(&last.text);
        if stripped == last.text {
            break;
        }
        if stripped.trim().is_empty() {
            out.pop();
        } else {
            last.text = stripped;
            last.tokens.clear();
            break;
        }
    }
}

/// Computes RMS energy of `audio` over `[start, end]` seconds, returning `None`
/// if `audio` is empty, `sample_rate == 0`, or the interval covers zero samples.
fn segment_rms_energy(audio: &[f32], sample_rate: u32, start: f32, end: f32) -> Option<f32> {
    if audio.is_empty()
        || sample_rate == 0
        || !start.is_finite()
        || !end.is_finite()
        || end <= start
    {
        return None;
    }
    let sr = sample_rate as f32;
    let start_idx = ((start.max(0.0) * sr) as usize).min(audio.len());
    let end_idx = ((end.max(0.0) * sr) as usize).min(audio.len());
    if start_idx >= end_idx {
        return None;
    }
    let slice = &audio[start_idx..end_idx];
    let sum_sq: f64 = slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let mean_sq = sum_sq / (slice.len() as f64);
    if !mean_sq.is_finite() {
        return None;
    }
    Some(sqrt_f64(mean_sq) as f32)
}

#[cfg(feature = "std")]
fn sqrt_f64(x: f64) -> f64 {
    x.sqrt()
}

#[cfg(not(feature = "std"))]
fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut g = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1));
    for _ in 0..12 {
        g = 0.5 * (g + x / g);
    }
    g
}

#[cfg(test)]
#[path = "window_sanitize_tests.rs"]
mod tests;
