//! Speculative decoding ends at the decoder's own `<|endoftext|>` (#198).
//!
//! No model file: a decoder with no layers, whose final norm is constant, gives
//! the same logits at every step.

use crate::model::{Decoder, ModelConfig};
use crate::tokenizer::special_tokens::SpecialTokens;

/// What the default configuration generates from `<|startoftranscript|>` when the
/// decoder says `said` at every step.
fn generated(n_vocab: usize, said: u32) -> Vec<u32> {
    let mut decoder = Decoder::new(&ModelConfig {
        n_vocab: n_vocab as u32,
        n_text_ctx: 460,
        n_text_state: 4,
        n_text_head: 1,
        n_text_layer: 0,
        ..ModelConfig::tiny()
    });
    decoder.token_embedding_mut()[said as usize * 4] = 20.0;
    decoder.ln_post_mut().weight.fill(0.0);
    decoder.ln_post_mut().bias[0] = 1.0;
    decoder.finalize_weights();
    let config = Default::default();
    let sot = SpecialTokens::for_vocab_size(n_vocab).sot;
    let tokens = decoder.generate_speculative(&decoder, &[0.0; 4], &[sot], &config);
    tokens.expect("generate")
}

#[test]
fn every_vocabulary_ends_at_its_own_end_token() {
    for (n_vocab, sot, eot) in [
        (51864, 50257, 50256),
        (51865, 50258, 50257),
        (51866, 50258, 50257),
    ] {
        assert_eq!(generated(n_vocab, eot), [sot, eot], "n_vocab {n_vocab}");
    }
}

#[test]
fn a_multilingual_model_does_not_end_at_the_english_end_token() {
    for n_vocab in [51865, 51866] {
        let tokens = generated(n_vocab, 50256);
        assert!(tokens.len() > 2, "n_vocab {n_vocab}: {tokens:?}");
    }
}

/// A draft of the same size is what `generated` runs with.
#[test]
fn a_draft_of_another_vocabulary_is_refused() {
    let small = |n_vocab| {
        Decoder::new(&ModelConfig {
            n_vocab,
            n_text_state: 4,
            n_text_head: 1,
            n_text_layer: 0,
            ..ModelConfig::tiny()
        })
    };
    let config = Default::default();
    for (target, draft) in [(51864, 51865), (51865, 51864)] {
        let run = small(target).generate_speculative(&small(draft), &[0.0; 4], &[1], &config);
        let text = run.expect_err("two vocabularies").to_string();
        assert!(text.contains("51864") && text.contains("51865"), "{text}");
    }
}
