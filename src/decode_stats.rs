//! What the decoder measures on one window (#187).
//!
//! The no-speech probability is read at the start-of-transcript position, as
//! OpenAI's `decoding.py` does, and not at the end of the prompt, as
//! whisper.cpp does: `<|nospeech|>` is the model's answer to
//! `<|startoftranscript|>`, before a language, a task or a previous-text prompt
//! can change what is expected next. It is read before any token is suppressed.

use crate::core_generated::log_sum_exp;
use crate::tokenizer::special_tokens::SpecialTokens;
use crate::{TranscribeOptions, TranscriptionResult};

/// The numbers of one window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct WindowStats {
    /// Probability of `<|nospeech|>`; `None` when the model has no such token.
    pub(crate) no_speech_prob: Option<f32>,
}

/// One decoded window and what was measured on it.
#[derive(Debug)]
pub(crate) struct DecodedWindow {
    pub(crate) result: TranscriptionResult,
    pub(crate) stats: WindowStats,
}

/// A window of which nothing was measured.
impl From<TranscriptionResult> for DecodedWindow {
    fn from(result: TranscriptionResult) -> Self {
        let stats = WindowStats::default();
        Self { result, stats }
    }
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
            let p = window.stats.no_speech_prob;
            let p = p.map_or("n/a".to_string(), |p| format!("{p:.4}"));
            eprintln!("[PROFILE] window at {at_secs:.2}s: no_speech_prob={p}");
        }
        window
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

    /// The numbers of the window.
    pub(crate) fn stats(&self) -> WindowStats {
        WindowStats {
            no_speech_prob: self.no_speech_prob,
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
        assert_eq!(rec.stats().no_speech_prob, None);
        rec.fed(sp.sot, &peak(sp.no_speech, 30.0));
        rec.fed(sp.transcribe, &peak(sp.no_speech, -30.0));
        assert!(rec.stats().no_speech_prob.is_some_and(|p| p > 0.99));
    }
}
