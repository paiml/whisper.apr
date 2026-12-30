//! Multi-window forced alignment over arbitrarily long audio (#236).
use super::align_output::{AlignReport, AlignedWord, ExtraSpan, WordState};
use super::align_window::MAX_WINDOW_SAMPLES;
use super::teacher_force::TeacherForceConfig;
use crate::error::{WhisperError, WhisperResult};
use crate::WhisperApr;

/// Configuration for multi-window forced alignment over arbitrarily long audio.
#[derive(Debug, Clone)]
pub struct AlignLongConfig {
    /// Window size in 16 kHz samples (`1..=MAX_WINDOW_SAMPLES`).
    pub window_samples: usize,
    /// Overlap between consecutive windows in samples (`< window_samples`).
    pub overlap_samples: usize,
    /// Per-window teacher-forced alignment configuration.
    pub teacher_force: TeacherForceConfig,
}
impl Default for AlignLongConfig {
    fn default() -> Self {
        Self {
            window_samples: MAX_WINDOW_SAMPLES,
            overlap_samples: 32_000,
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
    let gs = ls.saturating_add(off).min(tot).max(*prev);
    let ge = le.saturating_add(off).min(tot);
    if gs >= ge {
        return Err(cfg_err("align: overlapping stitched word span"));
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
        if *win_start >= total_samples || (ri > 0 && *win_start < prev_win) {
            return Err(cfg_err("align: invalid or non-monotonic window offset"));
        }
        prev_win = *win_start;
        if rep.model_sha256 != first.model_sha256 || rep.sample_rate != first.sample_rate {
            return Err(cfg_err("align: header mismatch"));
        }
        let off = *win_start as u64;
        for w in &rep.words {
            let shifted = offset_word(w, words.len(), off, tot, &mut prev)?;
            if let (Some(s), Some(e)) = (shifted.start_sample, shifted.end_sample) {
                occ.push((s, e));
            }
            words.push(shifted);
        }
        let sh = |x: u64| x.saturating_add(off).min(tot);
        raw_ex.extend(
            rep.extra
                .iter()
                .map(|e| (sh(e.start_sample), sh(e.end_sample)))
                .filter(|&(a, b)| a < b),
        );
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

fn word_rank(w: &AlignedWord) -> u8 {
    match w.state {
        WordState::Aligned => 2,
        WordState::Unclear => 1,
        WordState::Missing => 0,
    }
}

fn better_candidate(cand: &AlignedWord, best: &AlignedWord) -> bool {
    let (cr, br) = (word_rank(cand), word_rank(best));
    cr > br || (cr == br && cand.score > best.score)
}

fn window_word_range(wi: usize, nw: usize, nwin: usize) -> (usize, usize) {
    if nw <= 64 {
        return (0, nw);
    }
    let start = (wi as u128 * nw as u128 / nwin as u128) as usize;
    let end = (((wi + 1) as u128 * nw as u128).div_ceil(nwin as u128) as usize).min(nw);
    let halo = (nw / nwin).clamp(2, 16);
    (start.saturating_sub(halo), end.saturating_add(halo).min(nw))
}

fn shift_candidate(mut w: AlignedWord, gi: usize, off: u64, tot: u64) -> AlignedWord {
    w.index = gi;
    if let (Some(ls), Some(le)) = (w.start_sample, w.end_sample) {
        let gs = ls.saturating_add(off).min(tot);
        let ge = le.saturating_add(off).min(tot);
        if gs < ge {
            (w.start_sample, w.end_sample) = (Some(gs), Some(ge));
        } else {
            (w.state, w.start_sample, w.end_sample) = (WordState::Missing, None, None);
        }
    }
    w
}

fn merge_window_words(
    rep_words: Vec<AlignedWord>,
    w_lo: usize,
    off: u64,
    tot: u64,
    best_words: &mut [Option<AlignedWord>],
) {
    for (local_i, w) in rep_words.into_iter().enumerate() {
        let gi = w_lo + local_i;
        let shifted = shift_candidate(w, gi, off, tot);
        if best_words[gi]
            .as_ref()
            .map_or(true, |cur| better_candidate(&shifted, cur))
        {
            best_words[gi] = Some(shifted);
        }
    }
}

type SampleSpan = (u64, u64);

fn finalize_aligned_words(
    best_words: Vec<Option<AlignedWord>>,
) -> WhisperResult<(Vec<AlignedWord>, Vec<SampleSpan>)> {
    let (mut final_words, mut occ, mut prev) =
        (Vec::with_capacity(best_words.len()), Vec::new(), 0);
    for (gi, slot) in best_words.into_iter().enumerate() {
        let mut w = slot.ok_or_else(|| cfg_err("align: missing word slot"))?;
        w.index = gi;
        if w.state != WordState::Missing {
            if let (Some(s), Some(e)) = (w.start_sample, w.end_sample) {
                let gs = s.max(prev);
                if gs < e {
                    (w.start_sample, w.end_sample, prev) = (Some(gs), Some(e), e);
                    occ.push((gs, e));
                } else {
                    (w.state, w.start_sample, w.end_sample) = (WordState::Missing, None, None);
                }
            }
        }
        final_words.push(w);
    }
    Ok((final_words, occ))
}

impl WhisperApr {
    /// Align arbitrarily long 16 kHz audio against known reference text across windows.
    pub fn align_audio(
        &self,
        audio: &[f32],
        known_text: &str,
        config: &AlignLongConfig,
    ) -> WhisperResult<AlignReport> {
        if audio.is_empty() || audio.iter().any(|s| !s.is_finite()) {
            return Err(WhisperError::Audio(String::from("align: invalid audio")));
        }
        let words: Vec<&str> = known_text.split_whitespace().collect();
        if words.is_empty() {
            return Err(cfg_err("align: empty text"));
        }
        let (n, tf) = (audio.len(), &config.teacher_force);
        let wins = partition_audio_windows(n, config.window_samples, config.overlap_samples)?;
        if wins.len() == 1 {
            return self.align_window(audio, known_text, tf);
        }
        let (nw, nwin, tot) = (words.len(), wins.len(), n as u64);
        let mut best_words: Vec<Option<AlignedWord>> = vec![None; nw];
        let mut raw_ex: Vec<(u64, u64)> = Vec::new();
        let mut header: Option<(String, u32)> = None;
        for (wi, &(ws, we)) in wins.iter().enumerate() {
            let (w_lo, w_hi) = window_word_range(wi, nw, nwin);
            let chunk = words[w_lo..w_hi].join(" ");
            let rep = self.align_window(&audio[ws..we], &chunk, tf)?;
            if header.is_none() {
                header = Some((rep.model_sha256.clone(), rep.sample_rate));
            }
            let off = ws as u64;
            merge_window_words(rep.words, w_lo, off, tot, &mut best_words);
            let sh = |x: u64| x.saturating_add(off).min(tot);
            raw_ex.extend(
                rep.extra
                    .iter()
                    .map(|e| (sh(e.start_sample), sh(e.end_sample)))
                    .filter(|&(a, b)| a < b),
            );
        }
        let (model_sha256, sample_rate) =
            header.ok_or_else(|| cfg_err("align: no windows aligned"))?;
        let (final_words, occ) = finalize_aligned_words(best_words)?;
        let report = AlignReport {
            model_sha256,
            sample_rate,
            total_samples: tot,
            words: final_words,
            extra: merge_extra(&mut raw_ex, &occ),
        };
        report.validate()?;
        Ok(report)
    }
}
#[cfg(test)]
#[path = "align_long_tests.rs"]
mod tests;
