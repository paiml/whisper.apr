//! Chunk-level inference guards for long-form Whisper transcription.
//!
//! Provides clean-room guards addressing:
//! - `#187`: Silence / `no_speech_prob` chunk suppression gate.
//! - `#224`: Trailing-silence detection and outro/repetition hallucination stop.
//! - 30-second overlap-boundary word deduplication.

#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};

/// Known subtitle/video outro hallucination phrases (word-anchored, lowercase).
const KNOWN_OUTROS: &[&[&str]] = &[
    &["thank", "you", "for", "watching"],
    &["thanks", "for", "watching"],
    &["please", "subscribe"],
    &["thanks", "for", "listening"],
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
    if !threshold_sq.is_finite() {
        return 0.0;
    }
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

    find_known_outro_word_start(&words).is_some()
        || repeated_trailing_phrase_start(&words).is_some()
}

/// Strips a trailing known outro or 3x repeated trailing phrase from `text` (`#224`).
///
/// Preserves legitimate leading speech in mixed segments and returns an empty
/// string when the entire segment is a hallucination outro or repetition.
#[must_use]
pub fn strip_trailing_outro(text: &str) -> String {
    let raw: Vec<&str> = text.split_whitespace().collect();
    let indexed: Vec<(usize, String)> = raw
        .iter()
        .enumerate()
        .filter_map(|(i, &tok)| {
            let norm = normalize_token(tok);
            (!norm.is_empty()).then_some((i, norm))
        })
        .collect();
    if indexed.is_empty() {
        return String::from(text);
    }

    let words: Vec<String> = indexed.iter().map(|(_, w)| w.clone()).collect();
    let cut_word_idx = match (
        find_known_outro_word_start(&words),
        repeated_trailing_phrase_start(&words),
    ) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return String::from(text),
    };

    if cut_word_idx == 0 {
        return String::new();
    }

    let mut raw_end = indexed[cut_word_idx].0;
    while raw_end > 0 && normalize_token(raw[raw_end - 1]).is_empty() {
        raw_end -= 1;
    }
    raw[..raw_end].join(" ")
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
    deduplicate_overlap_words_min_k(prev_chunk, next_chunk, max_overlap_words, 1)
}

/// Strips duplicated overlap-boundary words (`min_overlap_words..=max_overlap_words`)
/// from the start of `next_chunk`, ignoring standalone punctuation tokens.
#[must_use]
pub fn deduplicate_overlap_words_min_k(
    prev_chunk: &str,
    next_chunk: &str,
    max_overlap_words: usize,
    min_overlap_words: usize,
) -> String {
    let prev_norm = normalized_words(prev_chunk);
    let next_raw: Vec<&str> = next_chunk.split_whitespace().collect();
    let next_words: Vec<(usize, String)> = next_raw
        .iter()
        .enumerate()
        .filter_map(|(i, &tok)| {
            let norm = normalize_token(tok);
            (!norm.is_empty()).then_some((i, norm))
        })
        .collect();

    let min_k = min_overlap_words.max(1);
    let max_k = prev_norm.len().min(next_words.len()).min(max_overlap_words);
    if prev_norm.is_empty() || next_words.is_empty() || max_k < min_k {
        return String::from(next_chunk);
    }

    for k in (min_k..=max_k).rev() {
        if tokens_match_overlap(&prev_norm, &next_words, k) {
            if k == next_words.len() {
                return String::new();
            }
            let cut_idx = next_words[k - 1].0 + 1;
            return next_raw[cut_idx..].join(" ");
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

/// Finds the starting word index of the earliest word-anchored `KNOWN_OUTROS` match.
fn find_known_outro_word_start(words: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for outro in KNOWN_OUTROS {
        if outro.len() > words.len() {
            continue;
        }
        for start in 0..=words.len() - outro.len() {
            if words[start..start + outro.len()]
                .iter()
                .zip(outro.iter())
                .all(|(w, &o)| w == o)
            {
                earliest = Some(earliest.map_or(start, |cur| cur.min(start)));
                break;
            }
        }
    }
    earliest
}

/// Finds the starting word index of a trailing phrase repeated at least `MIN_TRAILING_REPEATS` times.
fn repeated_trailing_phrase_start(words: &[String]) -> Option<usize> {
    let n = words.len();
    let max_phrase_len = n / MIN_TRAILING_REPEATS;

    for phrase_len in 1..=max_phrase_len {
        let tail = &words[n - phrase_len..n];
        let prev1 = &words[n - 2 * phrase_len..n - phrase_len];
        let prev2 = &words[n - 3 * phrase_len..n - 2 * phrase_len];
        if tail == prev1 && prev1 == prev2 {
            let mut start = n - MIN_TRAILING_REPEATS * phrase_len;
            while start >= phrase_len && &words[start - phrase_len..start] == tail {
                start -= phrase_len;
            }
            return Some(start);
        }
    }

    None
}

/// Checks whether the last `k` normalized tokens of `prev` equal the first `k` of `next`.
fn tokens_match_overlap(prev: &[String], next: &[(usize, String)], k: usize) -> bool {
    let start = prev.len() - k;
    prev[start..]
        .iter()
        .zip(&next[..k])
        .all(|(a, (_, b))| !a.is_empty() && a == b)
}

#[cfg(test)]
#[path = "chunk_guards_tests.rs"]
mod tests;

/// Post-window transcript sanitizer wired into `transcribe_windows`.
#[path = "window_sanitize.rs"]
pub mod window_sanitize;
