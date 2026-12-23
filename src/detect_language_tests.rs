//! An English-only model has no language tokens: it answers `en` without a
//! probability, because none was measured (#198).
//!
//! No model file: a model with no layers.

use super::WhisperApr;
use crate::model::ModelConfig;

/// The languages found in a second of silence, and how many have a probability.
fn detect(n_vocab: u32) -> (Vec<String>, usize) {
    let model = WhisperApr::from_config(ModelConfig {
        n_vocab,
        n_audio_state: 4,
        n_audio_head: 1,
        n_audio_layer: 0,
        n_text_ctx: 12,
        n_text_state: 4,
        n_text_head: 1,
        n_text_layer: 0,
        ..ModelConfig::tiny()
    });
    let second = vec![0.0; 16_000];
    let found = model.detect_language(&second).expect("detect");
    (found.languages, found.probabilities.len())
}

#[test]
fn an_english_only_model_answers_en_and_measures_nothing() {
    assert_eq!(detect(51864), (vec!["en".to_string()], 0));
}

#[test]
fn multilingual_models_still_measure() {
    for n_vocab in [51865, 51866] {
        let (languages, measured) = detect(n_vocab);
        assert!(languages.len() > 1, "{n_vocab}: {languages:?}");
        assert_eq!(measured, languages.len(), "{n_vocab}");
    }
}
