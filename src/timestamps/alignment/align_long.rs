//! Multi-window forced alignment over arbitrarily long audio (#236).
use super::align_output::{AlignReport, AlignThresholds, AlignedWord, ExtraSpan, WordState};
use super::align_window::MAX_WINDOW_SAMPLES;
use super::teacher_force::TeacherForceConfig;
use crate::error::{WhisperError, WhisperResult};
use crate::WhisperApr;
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};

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
fn offset_word(w: &AlignedWord, idx: usize, off: u64, tot: u64, prev: &mut u64) -> AlignedWord {
    let mut out = w.clone();
    out.index = idx;
    if let (Some(ls), Some(le)) = (w.start_sample, w.end_sample) {
        let gs = ls.saturating_add(off).min(tot).max(*prev);
        let ge = le.saturating_add(off).min(tot);
        if w.state != WordState::Missing && gs < ge {
            (out.start_sample, out.end_sample, *prev) = (Some(gs), Some(ge), ge);
            return out;
        }
    }
    (out.state, out.start_sample, out.end_sample) = (WordState::Missing, None, None);
    out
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
    let (mut words, mut occ, mut raw_ex, mut prev) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    for (win_start, rep) in reports {
        if rep.model_sha256 != first.model_sha256 || rep.sample_rate != first.sample_rate {
            return Err(cfg_err("align: header mismatch"));
        }
        let off = *win_start as u64;
        for w in &rep.words {
            let shifted = offset_word(w, words.len(), off, tot, &mut prev);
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
    let _ = report.exit_code();
    Ok(report)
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
        let total_dur: usize = wins.iter().map(|&(s, e)| e - s).sum();
        let (nw, nwin) = (words.len(), wins.len());
        let (mut cur, mut cum, mut reps) = (0usize, 0usize, Vec::with_capacity(nwin));
        for (wi, &(ws, we)) in wins.iter().enumerate() {
            if cur >= nw {
                break;
            }
            cum += we - ws;
            let rem = nwin - wi;
            let tgt = (cum as u128 * nw as u128 / total_dur as u128) as usize;
            let hi = nw.saturating_sub(rem - 1).max(cur + 1).min(nw);
            let end = if rem == 1 { nw } else { tgt.clamp(cur + 1, hi) };
            let chunk = words[cur..end].join(" ");
            reps.push((ws, self.align_window(&audio[ws..we], &chunk, tf)?));
            cur = end;
        }
        stitch_window_reports(&reps, n)
    }
}
#[cfg(test)]
#[path = "align_long_tests.rs"]
mod tests;
