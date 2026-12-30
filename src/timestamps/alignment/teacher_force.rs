//! Single-window CPU teacher-forced alignment over decoder logits and cross-attention (#236).
use super::align_output::{
    classify_word_state, detect_extra_spans, AlignReport, AlignThresholds, AlignedWord, WordState,
};
use super::dtw::{dtw_token_spans, scores_to_int_costs};
use crate::error::{WhisperError, WhisperResult};
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec, vec::Vec};
/// Standard Whisper audio sample rate (16 kHz).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// Samples per 50 Hz Whisper encoder frame (`16_000 / 50`).
pub const SAMPLES_PER_FRAME: u64 = 320;
/// Reference word and its half-open token range `[token_start, token_end)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordTokenSpan {
    /// Reference word text.
    pub word: String,
    /// Inclusive start index in `text_tokens`.
    pub token_start: usize,
    /// Exclusive end index in `text_tokens`.
    pub token_end: usize,
}
/// Configuration for single-window teacher-forced alignment.
#[derive(Debug, Clone)]
pub struct TeacherForceConfig {
    /// Selected `(layer, head)` pairs; empty averages all available heads.
    pub alignment_heads: Vec<(usize, usize)>,
    /// Word classification thresholds (`Aligned` / `Unclear` / `Missing`).
    pub thresholds: AlignThresholds,
    /// Frame energy threshold for speech presence and `ExtraSpan` detection.
    pub energy_threshold: f32,
    /// Integer scale for converting attention weights to DTW costs.
    pub cost_scale: i64,
}
/// Teacher-forced log-probability score and best competing token for one token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenScore {
    /// Log-probability of the expected reference token.
    pub expected_log_prob: f32,
    /// Vocabulary ID of the highest-scoring alternative token (`!= expected_token`).
    pub best_other_id: u32,
    /// Log-probability of `best_other_id`.
    pub best_other_log_prob: f32,
}
/// Inputs for a single teacher-forced alignment window (`n_frames == frame_energy.len()`).
pub struct TeacherForceInput<'a> {
    /// SHA-256 hex digest of the model.
    pub model_sha256: &'a str,
    /// Total sample count of the 16 kHz audio window.
    pub total_samples: u64,
    /// Flat row-major decoder logits `[seq_len * vocab_size]`.
    pub decoder_logits: &'a [f32],
    /// Vocabulary size (width of each logit row).
    pub vocab_size: usize,
    /// Prefix prompt length (`0` if `decoder_logits` is pre-sliced to `text_tokens`).
    pub prompt_len: usize,
    /// Reference text token IDs.
    pub text_tokens: &'a [u32],
    /// Word-to-token spans covering `text_tokens`.
    pub words: &'a [WordTokenSpan],
    /// Cross-attention weights `[layer][head][n_tokens * n_frames]`.
    pub cross_attn: &'a [Vec<Vec<f32>>],
    /// Per-frame energy values (length defines `n_frames`).
    pub frame_energy: &'a [f32],
}
fn err(msg: &str) -> WhisperError {
    WhisperError::Config(String::from(msg))
}
/// Compute log-probability of `expected_token` and the best competing token from a logit row.
pub fn score_token_logits(logits: &[f32], expected_token: u32) -> WhisperResult<TokenScore> {
    let exp = expected_token as usize;
    if logits.len() < 2 || exp >= logits.len() || logits.iter().any(|x| !x.is_finite()) {
        return Err(err("tf: invalid logits or token"));
    }
    let max_v = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let sum_e: f64 = logits.iter().map(|&x| (f64::from(x) - max_v).exp()).sum();
    let lse = max_v + sum_e.ln();
    let (mut bid, mut bv) = (0usize, f32::NEG_INFINITY);
    for (id, &v) in logits.iter().enumerate() {
        if id != exp && v > bv {
            (bid, bv) = (id, v);
        }
    }
    Ok(TokenScore {
        expected_log_prob: (f64::from(logits[exp]) - lse) as f32,
        best_other_id: bid as u32,
        best_other_log_prob: (f64::from(bv) - lse) as f32,
    })
}
/// Average selected `(layer, head)` cross-attention maps into `[n_tokens * n_frames]`.
pub fn average_alignment_heads(
    attn: &[Vec<Vec<f32>>],
    nt: usize,
    nf: usize,
    heads: &[(usize, usize)],
) -> WhisperResult<Vec<f32>> {
    let Some(len) = nt.checked_mul(nf).filter(|&n| n > 0) else {
        return Err(err("tf: bad shape"));
    };
    let mut sel: Vec<&[f32]> = Vec::new();
    for &(l, h) in heads {
        let Some(m) = attn.get(l).and_then(|ly| ly.get(h)) else {
            return Err(err("tf: bad head"));
        };
        sel.push(m);
    }
    if heads.is_empty() {
        sel.extend(attn.iter().flatten().map(Vec::as_slice));
    }
    if sel.is_empty() {
        return Err(err("tf: no alignment heads"));
    }
    let mut avg = vec![0.0f32; len];
    for map in &sel {
        if map.len() != len || map.iter().any(|x| !x.is_finite()) {
            return Err(err("tf: bad cross-attention map"));
        }
        for (acc, &val) in avg.iter_mut().zip(map.iter()) {
            *acc += val;
        }
    }
    for val in &mut avg {
        *val /= sel.len() as f32;
    }
    Ok(avg)
}
