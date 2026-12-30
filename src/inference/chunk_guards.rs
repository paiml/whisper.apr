//! Chunk-level inference guards for long-form Whisper transcription.
//!
//! Provides clean-room guards addressing:
//! - `#187`: Silence / `no_speech_prob` chunk suppression gate.
//! - `#224`: Trailing-silence detection and outro/repetition hallucination stop.
//! - 30-second overlap-boundary word deduplication.

#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};

/// Known subtitle/video outro hallucination phrases (normalized lowercase).
const KNOWN_OUTROS: &[&str] = &[
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "thanks for listening",
];

/// Minimum consecutive repetitions of a trailing phrase to flag hallucination.
const MIN_TRAILING_REPEATS: usize = 3;

/// Configuration for Whisper chunk-level inference guards.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkGuardConfig {
    /// Minimum `no_speech_prob` required to trigger silence gating (default: `0.6`).
    pub no_speech_threshold: f32,
    /// Minimum RMS energy considered active speech (default: `0.005`).
    pub min_rms_energy: f32,
    /// Minimum trailing silence duration in seconds to flag silent tails (default: `1.5`).
    pub trailing_silence_secs: f32,
    /// Maximum overlapping words to strip across 30s chunk boundaries (default: `20`).
    pub max_overlap_words: usize,
}

impl Default for ChunkGuardConfig {
    fn default() -> Self {
        Self {
            no_speech_threshold: 0.6,
            min_rms_energy: 0.005,
            trailing_silence_secs: 1.5,
            max_overlap_words: 20,
        }
    }
}

/// Returns `true` when a chunk should be suppressed as non-speech (`#187`).
///
/// Suppresses when RMS energy is near-zero (`< cfg.min_rms_energy * 0.25`), or
/// when both `no_speech_prob >= cfg.no_speech_threshold` and
/// `rms_energy < cfg.min_rms_energy`. NaN/non-finite inputs are handled safely
/// without panicking.
#[must_use]
pub fn should_suppress_no_speech(
    no_speech_prob: f32,
    rms_energy: f32,
    cfg: &ChunkGuardConfig,
) -> bool {
    if !rms_energy.is_finite() || !cfg.min_rms_energy.is_finite() {
        return false;
    }
    if rms_energy < cfg.min_rms_energy * 0.25 {
        return true;
    }
    no_speech_prob.is_finite()
        && cfg.no_speech_threshold.is_finite()
        && no_speech_prob >= cfg.no_speech_threshold
        && rms_energy < cfg.min_rms_energy
}

/// Measures the duration (in seconds) of trailing silence at the end of `pcm` (`#224`).
///
/// Scans backwards in 20 ms frames and stops at the first frame whose RMS energy
/// reaches or exceeds `cfg.min_rms_energy`.
#[must_use]
pub fn detect_trailing_silence_secs(pcm: &[f32], sample_rate: u32, cfg: &ChunkGuardConfig) -> f32 {
    if pcm.is_empty()
        || sample_rate == 0
        || !cfg.min_rms_energy.is_finite()
        || cfg.min_rms_energy <= 0.0
    {
        return 0.0;
    }

    let frame_len = (sample_rate as usize / 50).max(1);
    let threshold_sq = cfg.min_rms_energy * cfg.min_rms_energy;
    let mut silent_samples: usize = 0;

    for frame in pcm.rchunks(frame_len) {
        let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
        let mean_sq = sum_sq / (frame.len() as f32);
        if mean_sq.is_finite() && mean_sq < threshold_sq {
            silent_samples += frame.len();
        } else {
            break;
        }
    }

    silent_samples as f32 / sample_rate as f32
}

/// Returns `true` if `text` matches a known outro hallucination or ends with a
/// phrase repeated at least 3 consecutive times (`#224`).
#[must_use]
pub fn is_hallucination_outro(text: &str) -> bool {
    let words = normalized_words(text);
    if words.is_empty() {
        return false;
    }

    let joined = words.join(" ");
    if KNOWN_OUTROS.iter().any(|outro| joined.contains(outro)) {
        return true;
    }

    has_repeated_trailing_phrase(&words)
}

/// Strips duplicated 30s overlap-boundary words (`1..=max_overlap_words`) from the
/// start of `next_chunk` when they match the tail of `prev_chunk`.
///
/// Matching is case- and punctuation-insensitive on normalized word tokens, while
/// the returned remainder preserves the exact original casing and punctuation of
/// `next_chunk`.
#[must_use]
pub fn deduplicate_overlap_words(
    prev_chunk: &str,
    next_chunk: &str,
    max_overlap_words: usize,
) -> String {
    let prev_norm: Vec<String> = prev_chunk.split_whitespace().map(normalize_token).collect();
    let next_raw: Vec<&str> = next_chunk.split_whitespace().collect();

    if prev_norm.is_empty() || next_raw.is_empty() || max_overlap_words == 0 {
        return String::from(next_chunk);
    }

    let next_norm: Vec<String> = next_raw.iter().copied().map(normalize_token).collect();
    let max_k = prev_norm.len().min(next_norm.len()).min(max_overlap_words);

    for k in (1..=max_k).rev() {
        if tokens_match_overlap(&prev_norm, &next_norm, k) {
            return next_raw[k..].join(" ");
        }
    }

    String::from(next_chunk)
}

/// Normalizes a whitespace-delimited token to lowercase alphanumeric text.
fn normalize_token(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
}

/// Extracts non-empty normalized word tokens from `text`.
fn normalized_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(normalize_token)
        .filter(|w| !w.is_empty())
        .collect()
}

/// Checks whether the final `MIN_TRAILING_REPEATS` segments of length `phrase_len` match.
fn has_repeated_trailing_phrase(words: &[String]) -> bool {
    let n = words.len();
    let max_phrase_len = n / MIN_TRAILING_REPEATS;

    for phrase_len in 1..=max_phrase_len {
        let tail = &words[n - phrase_len..n];
        let prev1 = &words[n - 2 * phrase_len..n - phrase_len];
        let prev2 = &words[n - 3 * phrase_len..n - 2 * phrase_len];
        if tail == prev1 && prev1 == prev2 {
            return true;
        }
    }

    false
}

/// Checks whether the last `k` normalized tokens of `prev` equal the first `k` of `next`.
fn tokens_match_overlap(prev: &[String], next: &[String], k: usize) -> bool {
    let start = prev.len() - k;
    prev[start..]
        .iter()
        .zip(&next[..k])
        .all(|(a, b)| !a.is_empty() && a == b)
}

#[cfg(test)]
#[path = "chunk_guards_tests.rs"]
mod tests;

/// Post-window transcript sanitizer wired into `transcribe_windows`.
#[path = "window_sanitize.rs"]
pub mod window_sanitize;
