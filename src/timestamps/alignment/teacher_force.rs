//! Single-window CPU teacher-forced alignment over decoder logits and cross-attention (#236).
use super::align_output::{
    classify_word_state, detect_extra_spans, AlignReport, AlignThresholds, AlignedWord, WordState,
};
use super::dtw::{dtw_token_spans, scores_to_int_costs};
use crate::error::{WhisperError, WhisperResult};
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
impl Default for TeacherForceConfig {
    fn default() -> Self {
        Self {
            alignment_heads: Vec::new(),
            thresholds: AlignThresholds {
                min_aligned_score: -1.0,
                min_margin: 0.2,
                min_unclear_score: -5.0,
            },
            energy_threshold: 0.05,
            cost_scale: 10_000,
        }
    }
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
    let log_sum = sum_e.ln();
    let (mut bid, mut bv) = (0usize, f32::NEG_INFINITY);
    for (id, &v) in logits.iter().enumerate() {
        if id != exp && v > bv {
            (bid, bv) = (id, v);
        }
    }
    let to_lp = |x: f32| ((f64::from(x) - max_v) - log_sum).clamp(f64::from(f32::MIN), 0.0) as f32;
    Ok(TokenScore {
        expected_log_prob: to_lp(logits[exp]),
        best_other_id: bid as u32,
        best_other_log_prob: to_lp(bv),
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
    let mut sum = vec![0.0f64; len];
    for map in &sel {
        if map.len() != len || map.iter().any(|x| !x.is_finite()) {
            return Err(err("tf: bad cross-attention map"));
        }
        for (acc, &val) in sum.iter_mut().zip(map.iter()) {
            *acc += f64::from(val);
        }
    }
    let denom = sel.len() as f64;
    Ok(sum.into_iter().map(|v| (v / denom) as f32).collect())
}
struct WordBuildCtx<'a> {
    scores: &'a [TokenScore],
    spans: &'a [(usize, usize)],
    avg: &'a [f32],
    nf: usize,
    cfg: &'a TeacherForceConfig,
}
fn trim_active_span(
    energy: &[f32],
    et: f32,
    avg: &[f32],
    nf: usize,
    toks: core::ops::Range<usize>,
    frames: (usize, usize),
) -> Option<(usize, usize)> {
    let (fs, fe) = frames;
    let is_active = |f: usize| energy[f].is_finite() && energy[f] >= et;
    let mut peak: Option<(usize, f64)> = None;
    for f in fs..fe {
        if !is_active(f) {
            continue;
        }
        let attn: f64 = toks.clone().map(|t| f64::from(avg[t * nf + f])).sum();
        let better = match peak {
            None => true,
            Some((_, best)) => attn > best,
        };
        if better {
            peak = Some((f, attn));
        }
    }
    let (peak_f, _) = peak?;
    let mut run_lo = peak_f;
    while run_lo > fs && is_active(run_lo - 1) {
        run_lo -= 1;
    }
    let mut run_hi = peak_f + 1;
    while run_hi < fe && is_active(run_hi) {
        run_hi += 1;
    }
    Some((run_lo, run_hi))
}
fn build_word(
    inp: &TeacherForceInput<'_>,
    i: usize,
    ctx: &WordBuildCtx<'_>,
    lbl: &impl Fn(u32) -> String,
    al: &mut Vec<(usize, usize)>,
) -> AlignedWord {
    let w = &inp.words[i];
    let sl = &ctx.scores[w.token_start..w.token_end];
    let n = sl.len() as f64;
    let score = (sl
        .iter()
        .map(|s| f64::from(s.expected_log_prob))
        .sum::<f64>()
        / n) as f32;
    let mut best_alt = sl[0];
    for &cand in &sl[1..] {
        if cand.best_other_log_prob > best_alt.best_other_log_prob {
            best_alt = cand;
        }
    }
    let other = best_alt.best_other_log_prob;
    let (fs, fe) = (ctx.spans[w.token_start].0, ctx.spans[w.token_end - 1].1);
    let active = trim_active_span(
        inp.frame_energy,
        ctx.cfg.energy_threshold,
        ctx.avg,
        ctx.nf,
        w.token_start..w.token_end,
        (fs, fe),
    );
    let st = classify_word_state(score, other, active.is_some(), &ctx.cfg.thresholds);
    let (spf, tot) = (SAMPLES_PER_FRAME, inp.total_samples);
    let (rlo, rhi) = active.unwrap_or((fs, fs));
    let ss = (rlo as u64).saturating_mul(spf).min(tot);
    let es = (rhi as u64).saturating_mul(spf).min(tot);
    let keep = st != WordState::Missing && active.is_some() && ss < es;
    if keep {
        al.push((rlo, rhi));
    }
    AlignedWord {
        index: i,
        word: w.word.clone(),
        start_sample: keep.then_some(ss),
        end_sample: keep.then_some(es),
        score,
        best_other: lbl(best_alt.best_other_id),
        best_other_score: other,
        state: if keep { st } else { WordState::Missing },
    }
}
fn validate_word_spans(words: &[WordTokenSpan], nt: usize) -> WhisperResult<()> {
    let mut prev_tok_end = 0usize;
    for w in words {
        if w.token_start < prev_tok_end || w.token_start >= w.token_end || w.token_end > nt {
            return Err(err("tf: invalid word token span"));
        }
        prev_tok_end = w.token_end;
    }
    Ok(())
}
fn score_tokens(
    logits: &[f32],
    tokens: &[u32],
    bs: usize,
    vs: usize,
) -> WhisperResult<Vec<TokenScore>> {
    let mut sc = Vec::with_capacity(tokens.len());
    for (ix, &tok) in tokens.iter().enumerate() {
        let row = &logits[(bs + ix) * vs..(bs + ix + 1) * vs];
        sc.push(score_token_logits(row, tok)?);
    }
    Ok(sc)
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
    if !cfg.energy_threshold.is_finite() || cfg.cost_scale <= 0 || vs < 2 {
        return Err(err("tf: invalid config or vocab_size"));
    }
    let need = bs.checked_add(nt).and_then(|rows| rows.checked_mul(vs));
    if !matches!(need, Some(n) if inp.decoder_logits.len() >= n) {
        return Err(err("tf: decoder_logits too short"));
    }
    let (mut al, mut words) = (Vec::new(), Vec::with_capacity(inp.words.len()));
    if !inp.words.is_empty() {
        validate_word_spans(inp.words, nt)?;
        let sc = score_tokens(inp.decoder_logits, inp.text_tokens, bs, vs)?;
        let avg = average_alignment_heads(inp.cross_attn, nt, nf, &cfg.alignment_heads)?;
        let sp = dtw_token_spans(&scores_to_int_costs(&avg, cfg.cost_scale)?, nt, nf)?;
        let ctx = WordBuildCtx {
            scores: &sc,
            spans: &sp,
            avg: &avg,
            nf,
            cfg,
        };
        for i in 0..inp.words.len() {
            words.push(build_word(inp, i, &ctx, &lbl, &mut al));
        }
    }
    let report = AlignReport {
        model_sha256: String::from(inp.model_sha256),
        sample_rate: WHISPER_SAMPLE_RATE,
        total_samples: tot,
        words,
        extra: detect_extra_spans(
            inp.frame_energy,
            &al,
            cfg.energy_threshold,
            SAMPLES_PER_FRAME,
            tot,
        ),
    };
    report.validate().map(|()| report)
}
#[cfg(test)]
#[path = "teacher_force_tests.rs"]
mod tests;
