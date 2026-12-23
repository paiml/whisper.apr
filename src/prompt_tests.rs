//! The prompt conditions the decoder and is never part of its output (#213).
//!
//! No model file: a decoder with no layers, whose final norm is constant, gives
//! the same logits at every step, so it says `WORD` for as long as it may.

use crate::model::{Decoder, ModelConfig};
use crate::tokenizer::special_tokens::SpecialTokens;
use crate::{DecodingStrategy, TranscribeOptions, WhisperApr};

/// A text token that no prompt of these tests holds.
const WORD: u32 = 1000;

/// The new tokens and the numbers of one decode that starts from `start`.
fn decode(
    start: &[u32],
    strategy: DecodingStrategy,
) -> (Vec<u32>, crate::decode_stats::WindowStats) {
    let config = ModelConfig {
        n_text_ctx: 40,
        n_text_state: 4,
        n_text_head: 1,
        n_text_layer: 0,
        ..ModelConfig::tiny()
    };
    let mut decoder = Decoder::new(&config);
    decoder.token_embedding_mut()[WORD as usize * 4] = 20.0;
    decoder.ln_post_mut().weight.fill(0.0);
    decoder.ln_post_mut().bias[0] = 1.0;
    decoder.finalize_weights();
    let options = TranscribeOptions {
        strategy,
        hotwords: vec!["term".into()],
        ..TranscribeOptions::default()
    };
    let eot = SpecialTokens::multilingual().eot;
    // The term is the start of the prompt's words: not a word the model began.
    let term = |_: &str| Some(vec![1, 2]);
    WhisperApr::decode_features(&decoder, &config, eot, term, &[], start, &options).expect("decode")
}

fn plain_start() -> Vec<u32> {
    let sp = SpecialTokens::multilingual();
    vec![sp.sot, sp.lang_base, sp.transcribe]
}

/// A prompt that holds the 4-gram 1 2 3 4 three times.
fn prompted_start() -> Vec<u32> {
    let mut start = vec![SpecialTokens::multilingual().prev];
    start.extend([1, 2, 3, 4].repeat(3));
    start.extend(plain_start());
    start
}

#[test]
fn a_repeating_prompt_does_not_end_the_text_at_once() {
    let (said, _) = decode(&prompted_start(), DecodingStrategy::Greedy);
    assert!(
        said.iter().filter(|&&t| t == WORD).count() >= 12,
        "{said:?}"
    );
    // The loop guard still ends a loop in what the model itself says.
    assert_eq!(said.last(), Some(&SpecialTokens::multilingual().eot));
}

#[test]
fn the_prompt_and_the_start_tokens_are_not_returned() {
    let beam = DecodingStrategy::BeamSearch {
        beam_size: 1,
        temperature: 1.0,
        patience: 1.0,
    };
    for strategy in [DecodingStrategy::Greedy, beam] {
        let start = prompted_start();
        let (said, _) = decode(&start, strategy);
        assert!(!said.is_empty());
        assert!(!said.iter().any(|t| start.contains(t)), "{said:?}");
    }
}

#[test]
fn a_prompt_changes_neither_the_tokens_nor_the_numbers() {
    // This model does not listen, so only counting the prompt could differ.
    let prompted = decode(&prompted_start(), DecodingStrategy::Greedy);
    assert_eq!(prompted, decode(&plain_start(), DecodingStrategy::Greedy));
}
