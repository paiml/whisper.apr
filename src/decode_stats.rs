//! What the decoder measures on one window (#187).
//!
//! `no_speech_prob` is read from raw (unsuppressed) logits right after
//! `<|startoftranscript|>`, matching OpenAI Whisper's `decoding.py`.
//! `avg_logprob` is computed over the active filtered logits offered to the
//! greedy/sampling token chooser for each generated token.

use crate::core_generated::log_sum_exp;
use crate::error::{WhisperError, WhisperResult};
use crate::tokenizer::special_tokens::SpecialTokens;
use crate::{TranscribeOptions, TranscriptionResult};

/// Threshold of the no-speech probability when the options name none.
pub(crate) const NO_SPEECH_THOLD: f32 = 0.6;

/// Validate `no_speech_thold` in `[0.0, 1.0]` (finite), defaulting to [`NO_SPEECH_THOLD`].
///
/// # Errors
/// Returns [`WhisperError::Config`] if `thold` is `Some(v)` and `v` is non-finite or outside `[0.0, 1.0]`.
pub(crate) fn validate_no_speech_thold(thold: Option<f32>) -> WhisperResult<f32> {
    let v = thold.unwrap_or(NO_SPEECH_THOLD);
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(WhisperError::Config(format!(
            "no_speech_thold must be finite and in [0.0, 1.0], got {v}"
        )));
    }
    Ok(v)
}

/// The one rule for a window without speech (#187): the model says so and was
/// unsure of its own words. A window with a number missing or an invalid
/// threshold is kept (callers validate thresholds via [`validate_no_speech_thold`]).
fn is_no_speech(no_speech_prob: Option<f32>, avg_logprob: Option<f32>, thold: f32) -> bool {
    thold.is_finite()
        && (0.0..=1.0).contains(&thold)
        && no_speech_prob.is_some_and(|p| p > thold)
        && avg_logprob.is_some_and(|a| a < -1.0)
}

/// The two numbers of one window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct WindowStats {
    /// Probability of `<|nospeech|>`; `None` when the model has no such token.
    pub(crate) no_speech_prob: Option<f32>,
    /// Mean log probability of the chosen tokens (greedy, sampling, and winning beam hypothesis).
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

/// `true` when `tokens` end with one closing time mark after text, ignoring
/// one trailing `<|endoftext|>` (#224).
pub(crate) fn single_timestamp_ending(tokens: &[u32], n_vocab: usize) -> bool {
    SpecialTokens::from_vocab_size(n_vocab).is_some_and(|sp| {
        let body = tokens.strip_suffix(&[sp.eot]).unwrap_or(tokens);
        matches!(body, [.., prev, last] if *prev < sp.eot && sp.is_timestamp(*last))
    })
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
/// Log probability of `token` under `logits` (returns `None` if out of bounds or non-finite).
pub(crate) fn logprob(logits: &[f32], token: u32) -> Option<f32> {
    let lp = logits.get(token as usize)? - log_sum_exp(logits);
    lp.is_finite().then_some(lp)
}

/// Collects the numbers while the token loop runs.
#[derive(Default)]
pub(crate) struct StatsRecorder {
    specials: Option<SpecialTokens>,
    no_speech_prob: Option<f32>,
    /// The filtered logits offered at `offered_len`, awaiting the chosen token at `offered_len + 1`.
    open: Option<(Vec<f32>, usize)>,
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

    /// Whether raw logits from feeding `token` are needed for `no_speech_prob`.
    pub(crate) fn needs_raw_logits(&self, token: u32) -> bool {
        self.no_speech_prob.is_none() && self.specials.as_ref().is_some_and(|sp| sp.sot == token)
    }

    /// `token` was fed to the decoder and gave `raw`, nothing suppressed yet.
    /// Only records the first `<|startoftranscript|>` position.
    pub(crate) fn fed(&mut self, token: u32, raw: &[f32]) {
        if self.no_speech_prob.is_none() {
            if let Some(sp) = self.specials.as_ref().filter(|sp| sp.sot == token) {
                self.no_speech_prob = logprob(raw, sp.no_speech).map(f32::exp);
            }
        }
    }

    /// The next token will be chosen from these filtered logits after `prefix_len` tokens.
    pub(crate) fn offered(&mut self, filtered: &[f32], prefix_len: usize) {
        self.open = Some((filtered.to_vec(), prefix_len));
    }

    /// The last of `tokens` was chosen from the logits last offered, if it is
    /// not part of the prompt and matches `offered_len + 1`.
    pub(crate) fn chose_last(&mut self, tokens: &[u32], prompt_len: usize) {
        let Some((logits, offered_len)) = self.open.take() else {
            return;
        };
        if tokens.len() <= prompt_len || tokens.len() != offered_len + 1 {
            return;
        }
        if let Some(&token) = tokens.last() {
            if let Some(lp) = logprob(&logits, token) {
                self.sum += lp;
                self.count += 1;
            }
        }
    }

    /// Record a committed token's log-probability directly (used by script-as-draft verification).
    pub(crate) fn add_logprob(&mut self, lp: f32) {
        if lp.is_finite() {
            self.sum += lp;
            self.count += 1;
        }
    }

    /// The numbers of the window. Beam search (`beam`) goes back and forth
    /// between hypotheses, so its steps have no average.
    pub(crate) fn stats(&self, beam: bool) -> WindowStats {
        let average = (!beam && self.count > 0).then(|| self.sum / self.count as f32);
        WindowStats {
            no_speech_prob: self.no_speech_prob,
            avg_logprob: average,
        }
    }

    /// Build window stats pairing the recorded `no_speech_prob` with an externally
    /// computed winning-hypothesis `avg_logprob` (used by stateful beam search).
    pub(crate) fn stats_with_avg_logprob(&self, avg_logprob: Option<f32>) -> WindowStats {
        WindowStats {
            no_speech_prob: self.no_speech_prob,
            avg_logprob: avg_logprob.filter(|v| v.is_finite()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made-up logits of length `n_vocab`: every token 0, `token` raised to `logit`.
    fn peak_vocab(n_vocab: usize, token: u32, logit: f32) -> Vec<f32> {
        let mut logits = vec![0.0; n_vocab];
        logits[token as usize] = logit;
        logits
    }

    #[test]
    fn no_speech_is_read_once_across_whisper_vocabs_and_none_for_moonshine() {
        for (n_vocab, expected_no_speech) in [
            (51864, Some(50361_u32)), // English-only
            (51865, Some(50362_u32)), // Multilingual v1/v2
            (51866, Some(50363_u32)), // Multilingual v3 / large-v3-turbo
            (32768, None),            // Moonshine
        ] {
            let mut rec = StatsRecorder::new(n_vocab);
            if let Some(ns) = expected_no_speech {
                let sp = SpecialTokens::for_vocab_size(n_vocab);
                assert_eq!(sp.no_speech, ns, "vocab {n_vocab}");
                rec.fed(sp.prev, &peak_vocab(n_vocab, ns, 30.0));
                assert_eq!(rec.stats(false).no_speech_prob, None);
                rec.fed(sp.sot, &peak_vocab(n_vocab, ns, 30.0));
                // Second SOT must not overwrite the initial reading
                rec.fed(sp.sot, &peak_vocab(n_vocab, ns, -30.0));
                rec.fed(sp.transcribe, &peak_vocab(n_vocab, ns, -30.0));
                assert!(
                    rec.stats(false).no_speech_prob.is_some_and(|p| p > 0.99),
                    "vocab {n_vocab}"
                );
            } else {
                rec.fed(1, &vec![0.0; n_vocab]);
                assert_eq!(rec.stats(false).no_speech_prob, None);
            }
        }
    }

    #[test]
    fn the_average_is_over_chosen_tokens_and_ignores_early_exit() {
        let mut rec = StatsRecorder::new(51865);
        rec.offered(&peak_vocab(51865, 7, 40.0), 1);
        rec.chose_last(&[9], 1); // prompt only: not chosen
        rec.offered(&peak_vocab(51865, 7, 40.0), 1);
        rec.chose_last(&[9, 7], 1); // log probability ~0
        rec.offered(&[0.0, 0.0], 2);
        rec.chose_last(&[9, 7, 1], 1); // ln(1/2)
                                       // Early exit without appending a token must not re-score token 1
        rec.offered(&[0.0, 0.0], 3);
        rec.chose_last(&[9, 7, 1], 1);
        let avg = rec.stats(false).avg_logprob.expect("two tokens");
        assert!((avg - 0.5_f32.ln() / 2.0).abs() < 1e-4, "{avg}");
        assert_eq!(rec.stats(true).avg_logprob, None);
    }

    #[test]
    fn threshold_validation_and_boundaries() {
        assert_eq!(validate_no_speech_thold(None).expect("default"), 0.6);
        assert_eq!(validate_no_speech_thold(Some(0.0)).expect("zero"), 0.0);
        assert_eq!(validate_no_speech_thold(Some(1.0)).expect("one"), 1.0);
        for bad in [f32::NAN, -0.01, 1.01, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(validate_no_speech_thold(Some(bad)).is_err(), "bad={bad}");
            assert!(!is_no_speech(Some(0.9), Some(-2.0), bad), "bad={bad}");
        }
        // Strict inequalities: equality keeps the window; None keeps the window
        assert!(!is_no_speech(Some(0.6), Some(-1.5), 0.6));
        assert!(!is_no_speech(Some(0.9), Some(-1.0), 0.6));
        assert!(!is_no_speech(None, Some(-2.0), 0.6));
        assert!(!is_no_speech(Some(0.9), None, 0.6));
        assert!(is_no_speech(Some(0.61), Some(-1.01), 0.6));
    }

    #[test]
    fn logprob_handles_degenerate_logits() {
        assert_eq!(logprob(&[], 0), None);
        assert_eq!(logprob(&[0.0, 1.0], 5), None);
        assert_eq!(logprob(&[f32::NAN, 0.0], 0), None);
        assert_eq!(logprob(&[f32::INFINITY, 0.0], 0), None);
        assert_eq!(logprob(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 0), None);
        let lp = logprob(&[1000.0, 1000.0], 0).expect("shifted finite");
        assert!((lp - 0.5_f32.ln()).abs() < 1e-4, "{lp}");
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
            check(&[sp.sot, m + 50], false);
            check(&[m, 100], false);
            check(&[], false);
            check(&[m], false);
        }
        assert!(!single_timestamp_ending(&[50364, 100, 50414], 32_768));
    }

    #[test]
    fn test_stats_recorder_needs_raw_logits_only_for_first_sot() {
        let mut rec = StatsRecorder::new(51865);
        let sp = SpecialTokens::for_vocab_size(51865);
        assert!(rec.needs_raw_logits(sp.sot));
        assert!(!rec.needs_raw_logits(sp.transcribe));
        assert!(!rec.needs_raw_logits(sp.no_timestamps));
        rec.fed(sp.sot, &peak_vocab(51865, sp.no_speech, 10.0));
        assert!(!rec.needs_raw_logits(sp.sot));
        assert!(!rec.needs_raw_logits(sp.transcribe));

        // Moonshine (no Whisper special tokens) never needs raw logits
        let moon = StatsRecorder::new(32768);
        assert!(!moon.needs_raw_logits(1));
        assert!(!moon.needs_raw_logits(sp.sot));
    }
}
