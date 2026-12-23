//! What the decoder measures on one window (#187).
//!
//! The no-speech probability is read at the start-of-transcript position, as
//! OpenAI's `decoding.py` does, and not at the end of the prompt, as
//! whisper.cpp does: `<|nospeech|>` is the model's answer to
//! `<|startoftranscript|>`, before a language, a task or a previous-text prompt
//! can change what is expected next. Both are read before any token is
//! suppressed.

use crate::core_generated::log_sum_exp;
use crate::tokenizer::special_tokens::SpecialTokens;
use crate::{TranscribeOptions, TranscriptionResult};

/// Threshold of the no-speech probability when the options name none.
const NO_SPEECH_THOLD: f32 = 0.6;

/// The one rule for a window without speech (#187): the model says so and was
/// unsure of its own words. A first version, to be revised after measuring. A
/// window with a number missing is kept.
fn is_no_speech(no_speech_prob: Option<f32>, avg_logprob: Option<f32>, thold: f32) -> bool {
    no_speech_prob.is_some_and(|p| p > thold) && avg_logprob.is_some_and(|a| a < -1.0)
}

/// The two numbers of one window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct WindowStats {
    /// Probability of `<|nospeech|>`; `None` when the model has no such token.
    pub(crate) no_speech_prob: Option<f32>,
    /// Mean log probability of the chosen tokens.
    pub(crate) avg_logprob: Option<f32>,
}

/// One decoded window and what was measured on it.
#[derive(Debug)]
pub(crate) struct DecodedWindow {
    pub(crate) result: TranscriptionResult,
    pub(crate) stats: WindowStats,
    /// Whether the window's tokens ended with one closing time mark (#224).
    pub(crate) single_timestamp_ending: bool,
}

/// A window of which nothing was measured.
impl From<TranscriptionResult> for DecodedWindow {
    fn from(result: TranscriptionResult) -> Self {
        let stats = WindowStats::default();
        Self {
            result,
            stats,
            single_timestamp_ending: false,
        }
    }
}

/// `true` when `tokens` end with one closing time mark (#224): ignoring any
/// trailing `<|endoftext|>`, the last token is a time mark and the one before
/// it is text.
pub(crate) fn single_timestamp_ending(tokens: &[u32], n_vocab: usize) -> bool {
    let Some(sp) = SpecialTokens::from_vocab_size(n_vocab) else {
        return false;
    };
    let tokens = tokens.strip_suffix(&[sp.eot]).unwrap_or(tokens);
    let &[.., prev, last] = tokens else {
        return false;
    };
    prev < sp.eot && sp.is_timestamp(last)
}

impl DecodedWindow {
    /// Take the window that starts at `at_secs`, and with `--profile` print
    /// what was measured on it.
    pub(crate) fn reported(
        window: impl Into<Self>,
        at_secs: f32,
        options: &TranscribeOptions,
    ) -> Self {
        let window = window.into();
        #[cfg(feature = "std")]
        if options.profile {
            let show = |v: Option<f32>| v.map_or("n/a".to_string(), |v| format!("{v:.4}"));
            let WindowStats {
                no_speech_prob: p,
                avg_logprob: avg,
            } = window.stats;
            let (p, avg) = (show(p), show(avg));
            eprintln!("[PROFILE] window at {at_secs:.2}s: no_speech_prob={p} avg_logprob={avg}");
        }
        window
    }

    /// The words of the window, and `true` if it has no speech: it keeps none.
    pub(crate) fn heard(self, options: &TranscribeOptions) -> (TranscriptionResult, bool) {
        let thold = options.no_speech_thold.unwrap_or(NO_SPEECH_THOLD);
        let WindowStats {
            no_speech_prob,
            avg_logprob,
        } = self.stats;
        let silent = is_no_speech(no_speech_prob, avg_logprob, thold);
        let mut result = self.result;
        if silent {
            result.text.clear();
            result.segments.clear();
        }
        (result, silent)
    }
}

/// Log probability of `token` in `logits`, or `None` if it has none.
fn logprob(logits: &[f32], token: u32) -> Option<f32> {
    let lp = logits.get(token as usize)? - log_sum_exp(logits);
    lp.is_finite().then_some(lp)
}

/// Collects the numbers while the token loop runs.
#[derive(Default)]
pub(crate) struct StatsRecorder {
    specials: Option<SpecialTokens>,
    no_speech_prob: Option<f32>,
    /// The filtered logits the next token is chosen from.
    open: Option<Vec<f32>>,
    sum: f32,
    count: usize,
}

impl StatsRecorder {
    pub(crate) fn new(n_vocab: usize) -> Self {
        Self {
            specials: SpecialTokens::from_vocab_size(n_vocab),
            ..Self::default()
        }
    }

    /// `token` was fed to the decoder and gave `raw`, nothing suppressed yet.
    pub(crate) fn fed(&mut self, token: u32, raw: &[f32]) {
        if let Some(sp) = self.specials.as_ref().filter(|sp| sp.sot == token) {
            self.no_speech_prob = logprob(raw, sp.no_speech).map(f32::exp);
        }
    }

    /// The next token will be chosen from these logits.
    pub(crate) fn offered(&mut self, filtered: &[f32]) {
        self.open = Some(filtered.to_vec());
    }

    /// The last of `tokens` was chosen from the logits last offered, if it is
    /// not part of the prompt.
    pub(crate) fn chose_last(&mut self, tokens: &[u32], prompt_len: usize) {
        let Some(&token) = tokens.get(prompt_len..).and_then(<[u32]>::last) else {
            return;
        };
        if let Some(lp) = self.open.take().and_then(|l| logprob(&l, token)) {
            self.sum += lp;
            self.count += 1;
        }
    }

    /// The numbers of the window. Beam search (`beam`) goes back and forth
    /// between hypotheses, so its steps have no average here: the caller puts
    /// in the one of the winner.
    pub(crate) fn stats(&self, beam: bool) -> WindowStats {
        let average = (!beam && self.count > 0).then(|| self.sum / self.count as f32);
        WindowStats {
            no_speech_prob: self.no_speech_prob,
            avg_logprob: average,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made-up logits: every token 0, `token` raised to `logit`.
    fn peak(token: u32, logit: f32) -> Vec<f32> {
        let mut logits = vec![0.0; 51865];
        logits[token as usize] = logit;
        logits
    }

    #[test]
    fn no_speech_is_read_after_the_start_of_transcript_only() {
        let sp = SpecialTokens::multilingual();
        let mut rec = StatsRecorder::new(51865);
        rec.fed(sp.prev, &peak(sp.no_speech, 30.0));
        assert_eq!(rec.stats(false).no_speech_prob, None);
        rec.fed(sp.sot, &peak(sp.no_speech, 30.0));
        rec.fed(sp.transcribe, &peak(sp.no_speech, -30.0));
        assert!(rec.stats(false).no_speech_prob.is_some_and(|p| p > 0.99));
    }

    #[test]
    fn the_average_is_over_the_chosen_tokens() {
        let mut rec = StatsRecorder::new(51865);
        rec.offered(&peak(7, 40.0));
        rec.chose_last(&[9], 1); // the prompt: not chosen
        rec.chose_last(&[9, 7], 1); // log probability 0
        rec.offered(&[0.0, 0.0]);
        rec.chose_last(&[9, 7, 1], 1); // ln(1/2)
        let avg = rec.stats(false).avg_logprob.expect("two tokens");
        assert!((avg - 0.5_f32.ln() / 2.0).abs() < 1e-4, "{avg}");
        assert_eq!(rec.stats(true).avg_logprob, None);
    }

    #[test]
    fn single_timestamp_ending_matches_one_closing_mark_after_text() {
        for n_vocab in [51864, 51865, 51866] {
            let sp = SpecialTokens::for_vocab_size(n_vocab);
            let (m, eot) = (sp.timestamp_base, sp.eot);
            let check = |ts: &[u32], want: bool| {
                assert_eq!(single_timestamp_ending(ts, n_vocab), want, "{ts:?}");
                let s = [ts, &[eot][..]].concat();
                assert_eq!(single_timestamp_ending(&s, n_vocab), want, "{s:?}");
            };
            check(&[m, 100, m + 50], true);
            check(&[m, 100, m + 50, m + 50], false);
            check(&[m, 100], false);
            check(&[], false);
            check(&[m], false);
        }
        assert!(!single_timestamp_ending(&[50364, 100, 50414], 32_768));
    }
}
