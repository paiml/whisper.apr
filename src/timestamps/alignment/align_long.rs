//! Multi-window forced alignment over arbitrarily long audio (#236).
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec, vec::Vec};

use super::align_output::{detect_extra_spans, AlignReport, AlignedWord, ExtraSpan, WordState};
use super::align_window::{
    build_align_prompt, frame_rms_energy, tokenize_known_words, MAX_WINDOW_SAMPLES,
};
use super::teacher_force::{TeacherForceConfig, SAMPLES_PER_FRAME, WHISPER_SAMPLE_RATE};
use crate::error::{WhisperError, WhisperResult};
use crate::tokenizer::Tokenizer;
use crate::WhisperApr;

/// Configuration for multi-window forced alignment over arbitrarily long audio.
#[derive(Debug, Clone)]
pub struct AlignLongConfig {
    /// Window size in 16 kHz samples (`1..=MAX_WINDOW_SAMPLES`).
    pub window_samples: usize,
    /// Overlap between consecutive windows in samples (`< window_samples`).
    pub overlap_samples: usize,
    /// Optional ISO-639-1 language code (`None` defaults to `"en"`).
    pub language: Option<String>,
    /// Per-window teacher-forced alignment configuration.
    pub teacher_force: TeacherForceConfig,
}
impl Default for AlignLongConfig {
    fn default() -> Self {
        Self {
            window_samples: MAX_WINDOW_SAMPLES,
            overlap_samples: 32_000,
            language: None,
            teacher_force: TeacherForceConfig::default(),
        }
    }
}
fn cfg_err(msg: &str) -> WhisperError {
    WhisperError::Config(String::from(msg))
}
/// Partition `[0, total_samples)` into strictly advancing half-open `[start, end)` windows.
pub fn partition_audio_windows(
    total_samples: usize,
    window_samples: usize,
    overlap_samples: usize,
) -> WhisperResult<Vec<(usize, usize)>> {
    let (t, w, o) = (total_samples, window_samples, overlap_samples);
    if t == 0 || w == 0 || w > MAX_WINDOW_SAMPLES || o >= w {
        return Err(cfg_err("align: invalid windowing parameters"));
    }
    let (step, mut out, mut start) = (w - o, Vec::new(), 0usize);
    loop {
        let end = start.saturating_add(w).min(t);
        out.push((start, end));
        if end >= t {
            return Ok(out);
        }
        start = start.saturating_add(step);
    }
}
fn offset_word(
    w: &AlignedWord,
    idx: usize,
    off: u64,
    tot: u64,
    prev: &mut u64,
) -> WhisperResult<AlignedWord> {
    let mut out = w.clone();
    out.index = idx;
    if w.state == WordState::Missing {
        (out.start_sample, out.end_sample) = (None, None);
        return Ok(out);
    }
    let (Some(ls), Some(le)) = (w.start_sample, w.end_sample) else {
        return Err(cfg_err("align: non-missing word lacks span"));
    };
    let gs = ls
        .checked_add(off)
        .ok_or_else(|| cfg_err("align: stitched word start overflow"))?;
    let ge = le
        .checked_add(off)
        .ok_or_else(|| cfg_err("align: stitched word end overflow"))?;
    if gs < *prev || gs >= ge || ge > tot {
        return Err(cfg_err(
            "align: overlapping or out-of-bounds stitched word span",
        ));
    }
    (out.start_sample, out.end_sample, *prev) = (Some(gs), Some(ge), ge);
    Ok(out)
}
fn subtract_occ((a, b): (u64, u64), occ: &[(u64, u64)], out: &mut Vec<ExtraSpan>) {
    let mut cur = a;
    let mut push = |start_sample, end_sample| {
        out.push(ExtraSpan {
            start_sample,
            end_sample,
        });
    };
    for &(ws, we) in occ.iter().filter(|&&(ws, we)| we > a && ws < b) {
        if ws > cur {
            push(cur, ws);
        }
        cur = cur.max(we);
    }
    if cur < b {
        push(cur, b);
    }
}
fn merge_extra(raw: &mut [(u64, u64)], occ: &[(u64, u64)]) -> Vec<ExtraSpan> {
    raw.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for &(a, b) in raw.iter() {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let mut extra = Vec::new();
    for s in merged {
        subtract_occ(s, occ, &mut extra);
    }
    extra
}
fn collect_shifted_extras(
    extra: &[ExtraSpan],
    off: u64,
    tot: u64,
    raw_ex: &mut Vec<(u64, u64)>,
) -> WhisperResult<()> {
    for e in extra {
        let gs = e
            .start_sample
            .checked_add(off)
            .ok_or_else(|| cfg_err("align: extra span start overflow"))?;
        let ge = e
            .end_sample
            .checked_add(off)
            .ok_or_else(|| cfg_err("align: extra span end overflow"))?;
        if gs < ge && ge <= tot {
            raw_ex.push((gs, ge));
        }
    }
    Ok(())
}

/// Stitch per-window alignment reports into a single validated global `AlignReport`.
pub fn stitch_window_reports(
    reports: &[(usize, AlignReport)],
    total_samples: usize,
) -> WhisperResult<AlignReport> {
    let Some((_, first)) = reports.first().filter(|_| total_samples > 0) else {
        return Err(cfg_err("align: empty reports or zero samples"));
    };
    let tot = total_samples as u64;
    let (mut words, mut occ, mut raw_ex) = (Vec::new(), Vec::new(), Vec::new());
    let (mut prev, mut prev_win) = (0u64, 0usize);
    for (ri, (win_start, rep)) in reports.iter().enumerate() {
        rep.validate()?;
        let off = *win_start as u64;
        let win_end = off
            .checked_add(rep.total_samples)
            .ok_or_else(|| cfg_err("align: window end overflow"))?;
        if *win_start >= total_samples || win_end > tot || (ri > 0 && *win_start < prev_win) {
            return Err(cfg_err(
                "align: invalid, out-of-bounds, or non-monotonic window offset",
            ));
        }
        prev_win = *win_start;
        if rep.model_sha256 != first.model_sha256 || rep.sample_rate != first.sample_rate {
            return Err(cfg_err("align: header mismatch"));
        }
        for w in &rep.words {
            let shifted = offset_word(w, words.len(), off, tot, &mut prev)?;
            if let (Some(s), Some(e)) = (shifted.start_sample, shifted.end_sample) {
                occ.push((s, e));
            }
            words.push(shifted);
        }
        collect_shifted_extras(&rep.extra, off, tot, &mut raw_ex)?;
    }
    let report = AlignReport {
        model_sha256: first.model_sha256.clone(),
        sample_rate: first.sample_rate,
        total_samples: tot,
        words,
        extra: merge_extra(&mut raw_ex, &occ),
    };
    report.validate()?;
    Ok(report)
}

fn missing_word(index: usize, word: &str, tf: &TeacherForceConfig) -> AlignedWord {
    let score = if tf.thresholds.min_unclear_score.is_finite() {
        tf.thresholds.min_unclear_score - 1.0
    } else {
        -100.0
    };
    AlignedWord {
        index,
        word: String::from(word),
        start_sample: None,
        end_sample: None,
        score,
        best_other: String::new(),
        best_other_score: score,
        state: WordState::Missing,
    }
}

fn select_chunk_end(word_tok_lens: &[usize], cursor: usize, tok_cap: usize) -> usize {
    let mut end = cursor;
    let mut sum = 0usize;
    while end < word_tok_lens.len() {
        let Some(next) = sum.checked_add(word_tok_lens[end]) else {
            break;
        };
        if next > tok_cap {
            break;
        }
        sum = next;
        end += 1;
    }
    end
}

fn empty_window_report(
    model_sha: &str,
    slice: &[f32],
    active_frames: usize,
    tf: &TeacherForceConfig,
    words: Vec<AlignedWord>,
) -> AlignReport {
    let tot = slice.len() as u64;
    let extra = detect_extra_spans(
        &frame_rms_energy(slice, active_frames),
        &[],
        tf.energy_threshold,
        SAMPLES_PER_FRAME,
        tot,
    );
    AlignReport {
        model_sha256: String::from(model_sha),
        sample_rate: WHISPER_SAMPLE_RATE,
        total_samples: tot,
        words,
        extra,
    }
}

fn compute_commit_count(
    rep_words: &[AlignedWord],
    is_last: bool,
    eff_ws: usize,
    we: usize,
    next_ws: usize,
) -> usize {
    if is_last {
        return rep_words.len();
    }
    let handoff_global = next_ws + we.saturating_sub(next_ws) / 2;
    let handoff_local = handoff_global.saturating_sub(eff_ws) as u64;
    rep_words
        .iter()
        .rposition(|w| {
            w.state != WordState::Missing && w.end_sample.is_some_and(|e| e <= handoff_local)
        })
        .map_or(0, |k| k + 1)
}

fn append_missing_words(out: &mut Vec<AlignedWord>, words: &[&str], tf: &TeacherForceConfig) {
    for &w in words {
        out.push(missing_word(out.len(), w, tf));
    }
}

struct LongAlignCtx<'a> {
    model: &'a WhisperApr,
    model_sha: &'a str,
    words: &'a [&'a str],
    word_tok_lens: &'a [usize],
    language: Option<&'a str>,
    tf: &'a TeacherForceConfig,
    n_audio_ctx: usize,
    max_dec_tokens: usize,
    cursor: usize,
    last_global_end: usize,
}

fn align_single_window_step(
    ctx: &mut LongAlignCtx<'_>,
    slice: &[f32],
    eff_ws: usize,
    we: usize,
    next_ws: usize,
    is_last: bool,
) -> WhisperResult<AlignReport> {
    let nw = ctx.words.len();
    let active_frames = ((slice.len() as u64).div_ceil(SAMPLES_PER_FRAME) as usize)
        .min(ctx.n_audio_ctx)
        .max(1);
    let tok_cap = active_frames.min(ctx.max_dec_tokens);
    if ctx.cursor >= nw {
        return Ok(empty_window_report(
            ctx.model_sha,
            slice,
            active_frames,
            ctx.tf,
            Vec::new(),
        ));
    }
    let chunk_end = select_chunk_end(ctx.word_tok_lens, ctx.cursor, tok_cap);
    if chunk_end == ctx.cursor {
        let mut missing = Vec::new();
        if is_last {
            append_missing_words(&mut missing, &ctx.words[ctx.cursor..nw], ctx.tf);
            ctx.cursor = nw;
        }
        return Ok(empty_window_report(
            ctx.model_sha,
            slice,
            active_frames,
            ctx.tf,
            missing,
        ));
    }
    let chunk = ctx.words[ctx.cursor..chunk_end].join(" ");
    let rep = ctx
        .model
        .align_window_with_language(slice, &chunk, ctx.language, ctx.tf)?;
    let commit_count = compute_commit_count(&rep.words, is_last, eff_ws, we, next_ws);
    let mut committed: Vec<AlignedWord> = rep.words[..commit_count].to_vec();
    for (local_i, w) in committed.iter_mut().enumerate() {
        w.index = local_i;
        if let Some(le) = w.end_sample {
            ctx.last_global_end = ctx.last_global_end.max(eff_ws.saturating_add(le as usize));
        }
    }
    ctx.cursor += commit_count;
    if is_last && ctx.cursor < nw {
        append_missing_words(&mut committed, &ctx.words[ctx.cursor..nw], ctx.tf);
        ctx.cursor = nw;
    }
    Ok(AlignReport {
        model_sha256: rep.model_sha256,
        sample_rate: rep.sample_rate,
        total_samples: rep.total_samples,
        words: committed,
        extra: rep.extra,
    })
}

impl WhisperApr {
    /// Align arbitrarily long 16 kHz audio against known reference text across windows.
    pub fn align_audio(
        &self,
        audio: &[f32],
        known_text: &str,
        config: &AlignLongConfig,
    ) -> WhisperResult<AlignReport> {
        self.align_audio_with_language(audio, known_text, config.language.as_deref(), config)
    }

    /// Align arbitrarily long 16 kHz audio with an explicit optional ISO-639-1 language.
    pub fn align_audio_with_language(
        &self,
        audio: &[f32],
        known_text: &str,
        language: Option<&str>,
        config: &AlignLongConfig,
    ) -> WhisperResult<AlignReport> {
        if audio.is_empty() || audio.iter().any(|s| !s.is_finite()) {
            return Err(WhisperError::Audio(String::from("align: invalid audio")));
        }
        let Tokenizer::Bpe(bpe) = self.raw_tokenizer() else {
            return Err(WhisperError::Model(String::from(
                "align_audio requires Whisper BPE",
            )));
        };
        let (_, word_spans) = tokenize_known_words(bpe, known_text)?;
        let words: Vec<&str> = known_text.split_whitespace().collect();
        let word_tok_lens: Vec<usize> = word_spans
            .iter()
            .map(|s| s.token_end - s.token_start)
            .collect();
        let cfg = self.model_config();
        let prompt_len = build_align_prompt(cfg.n_vocab as usize, language)?.len();
        let max_dec_tokens = (cfg.n_text_ctx as usize).saturating_sub(prompt_len);
        let (n, tf) = (audio.len(), &config.teacher_force);
        let wins = partition_audio_windows(n, config.window_samples, config.overlap_samples)?;
        if wins.len() == 1 {
            return self.align_window_with_language(audio, known_text, language, tf);
        }
        let model_sha = self.model_sha256();
        let mut ctx = LongAlignCtx {
            model: self,
            model_sha: &model_sha,
            words: &words,
            word_tok_lens: &word_tok_lens,
            language,
            tf,
            n_audio_ctx: cfg.n_audio_ctx as usize,
            max_dec_tokens,
            cursor: 0,
            last_global_end: 0,
        };
        let mut window_reports: Vec<(usize, AlignReport)> = Vec::with_capacity(wins.len());
        for (wi, &(ws, we)) in wins.iter().enumerate() {
            let eff_ws = ws.max(ctx.last_global_end);
            if eff_ws >= we {
                continue;
            }
            let is_last = wi + 1 == wins.len();
            let next_ws = if is_last { we } else { wins[wi + 1].0 };
            let sub = align_single_window_step(
                &mut ctx,
                &audio[eff_ws..we],
                eff_ws,
                we,
                next_ws,
                is_last,
            )?;
            window_reports.push((eff_ws, sub));
        }
        stitch_window_reports(&window_reports, n)
    }
}
#[cfg(test)]
#[path = "align_long_tests.rs"]
mod tests;
