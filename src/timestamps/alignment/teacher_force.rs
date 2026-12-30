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
fn build_word(
    inp: &TeacherForceInput<'_>,
    i: usize,
    ctx: (&[TokenScore], &[(usize, usize)], &TeacherForceConfig),
    lbl: &impl Fn(u32) -> String,
    al: &mut Vec<(usize, usize)>,
) -> WhisperResult<AlignedWord> {
    let ((sc, sp, cfg), w) = (ctx, &inp.words[i]);
    if w.token_start >= w.token_end || w.token_end > sc.len() {
        return Err(err("tf: invalid word token span"));
    }
    let sl = &sc[w.token_start..w.token_end];
    let n = sl.len() as f32;
    let score = sl.iter().map(|s| s.expected_log_prob).sum::<f32>() / n;
    let other = sl.iter().map(|s| s.best_other_log_prob).sum::<f32>() / n;
    let (fs, fe) = (sp[w.token_start].0, sp[w.token_end - 1].1);
    let et = cfg.energy_threshold;
    let speech = inp.frame_energy[fs..fe]
        .iter()
        .any(|&v| v.is_finite() && v >= et);
    let st = classify_word_state(score, other, speech, &cfg.thresholds);
    let (spf, tot) = (SAMPLES_PER_FRAME, inp.total_samples);
    let ss = (fs as u64).saturating_mul(spf).min(tot);
    let es = (fe as u64).saturating_mul(spf).min(tot);
    let keep = st != WordState::Missing && ss < es;
    if keep {
        al.push((fs, fe));
    }
    Ok(AlignedWord {
        index: i,
        word: w.word.clone(),
        start_sample: keep.then_some(ss),
        end_sample: keep.then_some(es),
        score,
        best_other: lbl(sl[0].best_other_id),
        best_other_score: other,
        state: if keep { st } else { WordState::Missing },
    })
}
/// Run single-window teacher-forced alignment and return a validated `AlignReport`.
pub fn align_teacher_forced(
    inp: &TeacherForceInput<'_>,
    cfg: &TeacherForceConfig,
    lbl: impl Fn(u32) -> String,
) -> WhisperResult<AlignReport> {
    let (nt, nf) = (inp.text_tokens.len(), inp.frame_energy.len());
    let (vs, bs, tot) = (
        inp.vocab_size,
        inp.prompt_len.saturating_sub(1),
        inp.total_samples,
    );
    let (mut al, mut words) = (Vec::new(), Vec::with_capacity(inp.words.len()));
    if !inp.words.is_empty() {
        let (mut sc, need) = (Vec::with_capacity(nt), (bs + nt).checked_mul(vs));
        if vs < 2 || need.is_none() || inp.decoder_logits.len() < need.unwrap_or(usize::MAX) {
            return Err(err("tf: decoder_logits too short"));
        }
        for (ix, &tok) in inp.text_tokens.iter().enumerate() {
            let row = &inp.decoder_logits[(bs + ix) * vs..(bs + ix + 1) * vs];
            sc.push(score_token_logits(row, tok)?);
        }
        let avg = average_alignment_heads(inp.cross_attn, nt, nf, &cfg.alignment_heads)?;
        let sp = dtw_token_spans(&scores_to_int_costs(&avg, cfg.cost_scale)?, nt, nf)?;
        for i in 0..inp.words.len() {
            words.push(build_word(inp, i, (&sc, &sp, cfg), &lbl, &mut al)?);
        }
    }
    let report = AlignReport {
        model_sha256: String::from(inp.model_sha256),
        sample_rate: WHISPER_SAMPLE_RATE,
        total_samples: tot,
        words,
        extra: detect_extra_spans(inp.frame_energy, &al, cfg.energy_threshold, 320, tot),
    };
    report.validate().map(|()| report)
}
#[cfg(test)]
#[path = "teacher_force_tests.rs"]
mod tests;
