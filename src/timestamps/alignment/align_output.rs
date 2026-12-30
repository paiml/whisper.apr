//! Deterministic output schema, invariants, and exit codes for `align` (#236).
use crate::error::{WhisperError, WhisperResult};
#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};
use core::fmt::Write as _;
type Span = (u64, u64);
use WordState::{Aligned, Missing, Unclear};
/// Alignment classification for a single reference word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordState {
    /// Word matched audio cleanly above score and margin thresholds.
    Aligned,
    /// Speech was present but score or margin was below the aligned threshold.
    Unclear,
    /// Word was not spoken in the audio (never carries an invented time).
    Missing,
}
impl WordState {
    /// Wire-format string label for JSON output.
    pub const fn as_str(self) -> &'static str {
        ["aligned", "unclear", "missing"][self as usize]
    }
}
/// Single reference word with whole-sample span and confidence scores.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedWord {
    /// Zero-based word index in the reference text.
    pub index: usize,
    /// Word token text.
    pub word: String,
    /// Inclusive start sample (`None` iff `Missing`).
    pub start_sample: Option<u64>,
    /// Exclusive end sample (`None` iff `Missing`).
    pub end_sample: Option<u64>,
    /// Alignment score for this word.
    pub score: f32,
    /// Best competing word token, or empty if none.
    pub best_other: String,
    /// Score of the best competing word token.
    pub best_other_score: f32,
    /// Word classification state.
    pub state: WordState,
}
/// Unmatched speech span in whole-sample coordinates `[start_sample, end_sample)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraSpan {
    /// Inclusive start sample.
    pub start_sample: u64,
    /// Exclusive end sample.
    pub end_sample: u64,
}
/// Complete forced-alignment report (`words` in reference order `0..N`, `extra` outside words).
#[derive(Debug, Clone, PartialEq)]
pub struct AlignReport {
    /// SHA-256 hex digest of the model.
    pub model_sha256: String,
    /// Audio sample rate in Hz.
    pub sample_rate: u32,
    /// Total sample count in the recording.
    pub total_samples: u64,
    /// Per-word alignment results in reference order (`0..N`).
    pub words: Vec<AlignedWord>,
    /// Unmatched speech spans outside aligned and unclear words.
    pub extra: Vec<ExtraSpan>,
}
/// Thresholds governing `Aligned`, `Unclear`, and `Missing` classification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignThresholds {
    /// Minimum score for `Aligned`.
    pub min_aligned_score: f32,
    /// Minimum `score - best_other_score` margin for `Aligned`.
    pub min_margin: f32,
    /// Minimum score for `Unclear`; below this is `Missing`.
    pub min_unclear_score: f32,
}
/// Classify a word into `Aligned`, `Unclear`, or `Missing`.
pub fn classify_word_state(sc: f32, ot: f32, sp: bool, th: &AlignThresholds) -> WordState {
    let bad_th =
        th.min_aligned_score.is_nan() || th.min_margin.is_nan() || th.min_unclear_score.is_nan();
    if !sp || bad_th || !sc.is_finite() || !ot.is_finite() || sc < th.min_unclear_score {
        Missing
    } else if sc >= th.min_aligned_score && (sc - ot) >= th.min_margin {
        Aligned
    } else {
        Unclear
    }
}
/// Detect contiguous high-energy frame runs outside aligned spans.
pub fn detect_extra_spans(
    eng: &[f32],
    aln: &[(usize, usize)],
    thr: f32,
    spf: u64,
    tot: u64,
) -> Vec<ExtraSpan> {
    let len = eng.len();
    if len == 0 || spf == 0 || tot == 0 || !thr.is_finite() {
        return Vec::new();
    }
    let mut cov = vec![false; len];
    for &(lo, hi) in aln {
        let (a, b) = (lo.min(len), hi.min(len));
        if a < b {
            cov[a..b].fill(true);
        }
    }
    let is_ex = |k: usize| !cov[k] && eng[k].is_finite() && eng[k] >= thr;
    let to_s = |fr: usize| (fr as u64).saturating_mul(spf).min(tot);
    let (mut spans, mut ix) = (Vec::new(), 0);
    while let Some(off) = (ix..len).find(|&k| is_ex(k)) {
        ix = (off..len).find(|&k| !is_ex(k)).unwrap_or(len);
        let (start_sample, end_sample) = (to_s(off), to_s(ix));
        if start_sample < end_sample {
            spans.push(ExtraSpan {
                start_sample,
                end_sample,
            });
        }
    }
    spans
}
fn check_word(ix: usize, wd: &AlignedWord, tot: u64, pr: &mut u64) -> WhisperResult<Option<Span>> {
    if wd.index != ix || !wd.score.is_finite() || !wd.best_other_score.is_finite() {
        return Err(WhisperError::Config(format!("align: bad word {ix}")));
    }
    match (wd.state, wd.start_sample, wd.end_sample) {
        (Missing, None, None) => Ok(None),
        (Aligned | Unclear, Some(st), Some(en)) if st < en && en <= tot && st >= *pr => {
            *pr = en;
            Ok(Some((st, en)))
        }
        _ => Err(WhisperError::Config(format!("align: bad span {ix}"))),
    }
}
fn check_extra(extra: &[ExtraSpan], occ: &[(u64, u64)], tot: u64) -> WhisperResult<()> {
    let mut prev = 0u64;
    for (ix, sp) in extra.iter().enumerate() {
        let (st, en) = (sp.start_sample, sp.end_sample);
        if st >= en || en > tot || st < prev || occ.iter().any(|&(ws, we)| st < we && ws < en) {
            return Err(WhisperError::Config(format!("align: bad extra {ix}")));
        }
        prev = en;
    }
    Ok(())
}
fn json_str(input: &str) -> String {
    let mut out = String::from("\"");
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
impl AlignReport {
    /// Enforce all `#236` output invariants.
    pub fn validate(&self) -> WhisperResult<()> {
        let sha_ok = self.model_sha256.len() == 64
            && self.model_sha256.bytes().all(|b| b.is_ascii_hexdigit());
        if !sha_ok || self.sample_rate == 0 {
            return Err(WhisperError::Config(String::from("align: bad header")));
        }
        let (mut occ, mut prev) = (Vec::with_capacity(self.words.len()), 0u64);
        for (ix, wd) in self.words.iter().enumerate() {
            occ.extend(check_word(ix, wd, self.total_samples, &mut prev)?);
        }
        check_extra(&self.extra, &occ, self.total_samples)
    }
    /// Exit code: `0` all aligned, `1` empty or any unclear/missing, `2` invalid report.
    pub fn exit_code(&self) -> u8 {
        let bad = self.words.is_empty() || self.words.iter().any(|w| w.state != WordState::Aligned);
        self.validate().map_or(2, |()| u8::from(bad))
    }
    /// Serialize to deterministic JSON with whole-integer sample offsets.
    pub fn to_deterministic_json(&self) -> WhisperResult<String> {
        self.validate()?;
        let opt = |v: Option<u64>| v.map_or_else(|| String::from("null"), |n| format!("{n}"));
        let fmt_w = |w: &AlignedWord| {
            let (ss, es) = (opt(w.start_sample), opt(w.end_sample));
            let (ww, bo) = (json_str(&w.word), json_str(&w.best_other));
            let (sc, os, st) = (w.score + 0.0, w.best_other_score + 0.0, w.state.as_str());
            format!("{{\"index\":{},\"word\":{ww},\"start_sample\":{ss},\"end_sample\":{es},\"score\":{sc},\"best_other\":{bo},\"best_other_score\":{os},\"state\":\"{st}\"}}", w.index)
        };
        let words: Vec<String> = self.words.iter().map(fmt_w).collect();
        let mut ex = Vec::with_capacity(self.extra.len());
        for s in &self.extra {
            let (st, en) = (s.start_sample, s.end_sample);
            ex.push(format!("{{\"start_sample\":{st},\"end_sample\":{en}}}"));
        }
        Ok(format!("{{\"model_sha256\":{},\"sample_rate\":{},\"total_samples\":{},\"words\":[{}],\"extra\":[{}]}}", json_str(&self.model_sha256), self.sample_rate, self.total_samples, words.join(","), ex.join(",")))
    }
}
#[cfg(test)]
#[path = "align_output_tests.rs"]
mod tests;
