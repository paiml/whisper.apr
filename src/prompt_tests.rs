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

/// The start tokens in a context of 448, with a prompt that encodes to `words`.
fn start_of(specials: SpecialTokens, options: &TranscribeOptions, words: u32) -> Vec<u32> {
    let encode = |_: &str| Some((0..words).collect());
    WhisperApr::build_initial_tokens(&specials, encode, options, 448)
}

#[test]
fn start_tokens_without_a_prompt() {
    let many = SpecialTokens::multilingual();
    let english = SpecialTokens::english_only();
    let mut options = TranscribeOptions::default();
    assert_eq!(start_of(many, &options, 9), [50258, 50259, 50359]);
    assert_eq!(start_of(english, &options, 9), [50257, 50358]);
    options.language = Some("de".into());
    options.task = crate::Task::Translate;
    options.prompt = Some(String::new());
    assert_eq!(start_of(many, &options, 9), [50258, 50261, 50358]);
    assert_eq!(start_of(english, &options, 9), [50257, 50357]);
}

#[test]
fn a_prompt_goes_before_the_start_and_is_cut_at_its_front() {
    let options = TranscribeOptions {
        prompt: Some("terms".into()),
        ..TranscribeOptions::default()
    };
    let english = SpecialTokens::english_only();
    assert_eq!(start_of(english, &options, 2), [50360, 0, 1, 50257, 50358]);
    let long = start_of(SpecialTokens::multilingual(), &options, 300);
    // <|startofprev|>, the last 224 of the prompt, three start tokens.
    assert_eq!(long.len(), 228);
    assert_eq!(long[..2], [50361, 76]);
    assert_eq!(long[224..], [299, 50258, 50259, 50359]);
}

#[cfg(feature = "cli")]
#[test]
fn a_cut_prompt_says_how_many_tokens_are_kept() {
    let whisper = WhisperApr::tiny();
    let kept = |prompt: String| {
        whisper.cut_prompt_len(&TranscribeOptions {
            prompt: Some(prompt),
            ..TranscribeOptions::default()
        })
    };
    assert_eq!(kept("a".repeat(300)), Some(224));
    assert_eq!(kept("a".into()), None);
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
