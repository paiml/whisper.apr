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

/// Minimum cue span (seconds) and active-speech duration required before a
/// single edge-reaching cue is treated as suspiciously sparse (`#204`).
pub const SPARSE_WINDOW_MIN_SPAN_SECS: f32 = 8.0;

/// Maximum speech units per second below which a long edge-reaching cue is
/// considered suspiciously sparse (`#204`).
pub const SPARSE_WINDOW_MAX_WPS: f32 = 0.5;

/// Shorter retry window length (seconds) used for the single bounded retry
/// when a 30 s window stops early on active speech (`#204`).
pub const SPARSE_RETRY_WINDOW_SECS: usize = 20;

/// Upper bound on frame mean-square energy for normalized PCM (`<= 2.0` RMS),
/// rejecting non-PCM synthetic index buffers.
const MAX_NORMALIZED_PCM_MEAN_SQ: f32 = 4.0;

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

/// Measures the duration (in seconds) of active normalized PCM speech in `pcm` (`#204`).
///
/// Scans `pcm` in 20 ms frames and sums frames whose mean-square energy lies in
/// `[cfg.min_rms_energy^2, 4.0]`. Non-finite or out-of-range frames (`mean_sq > 4.0`)
/// are ignored so synthetic sample-index buffers are not mistaken for active speech.
#[must_use]
pub fn active_speech_duration_secs(pcm: &[f32], sample_rate: u32, cfg: &ChunkGuardConfig) -> f32 {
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

    let mut active_samples: usize = 0;
    for frame in pcm.chunks(frame_len) {
        let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
        let mean_sq = sum_sq / (frame.len() as f32);
        if mean_sq.is_finite() && mean_sq >= threshold_sq && mean_sq <= MAX_NORMALIZED_PCM_MEAN_SQ {
            active_samples += frame.len();
        }
    }

    active_samples as f32 / sample_rate as f32
}

/// Returns `true` when `ch` is a CJK ideograph or kana character.
const fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
    )
}

/// Counts speech units in `text` for density estimation (`#204`).
///
/// Space-delimited non-CJK words count as 1 unit each; CJK characters (which carry
/// no word spaces) contribute `(cjk_chars + 1) / 2` units so CJK cues are not
/// misclassified as single-word sparse cues.
#[must_use]
pub fn count_speech_units(text: &str) -> usize {
    let mut units: usize = 0;
    let mut cjk_chars: usize = 0;
    for token in text.split_whitespace() {
        let mut token_cjk = 0usize;
        let mut has_non_cjk_alnum = false;
        for ch in token.chars() {
            if is_cjk_char(ch) {
                token_cjk += 1;
            } else if ch.is_alphanumeric() {
                has_non_cjk_alnum = true;
            }
        }
        cjk_chars += token_cjk;
        if has_non_cjk_alnum {
            units += 1;
        }
    }
    units + cjk_chars.div_ceil(2)
}

/// Returns `true` when a single cue stretching to the window edge has implausibly
/// few speech units for both its claimed span and the window's active speech (`#204`).
#[must_use]
pub fn is_sparse_edge_cue(
    cue_span_secs: f32,
    reaches_edge: bool,
    cue_text: &str,
    window_secs: f32,
    pcm: &[f32],
    sample_rate: u32,
    cfg: &ChunkGuardConfig,
) -> bool {
    if !reaches_edge
        || !window_secs.is_finite()
        || window_secs <= SPARSE_RETRY_WINDOW_SECS as f32
        || !cue_span_secs.is_finite()
        || cue_span_secs < SPARSE_WINDOW_MIN_SPAN_SECS
    {
        return false;
    }

    let units = count_speech_units(cue_text) as f32;
    if units / cue_span_secs >= SPARSE_WINDOW_MAX_WPS {
        return false;
    }

    let active_secs = active_speech_duration_secs(pcm, sample_rate, cfg);
    active_secs >= SPARSE_WINDOW_MIN_SPAN_SECS && (units / active_secs) < SPARSE_WINDOW_MAX_WPS
}

#[cfg(test)]
#[path = "chunk_guards_tests.rs"]
mod tests;

/// Post-window transcript sanitizer wired into `transcribe_windows`.
#[path = "window_sanitize.rs"]
pub mod window_sanitize;
