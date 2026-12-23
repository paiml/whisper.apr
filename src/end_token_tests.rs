//! Each vocabulary ends with its own `<|endoftext|>` (#198).
//!
//! No model file: a decoder with no layers, whose final norm is constant, gives
//! the same logits at every step.

use super::WhisperApr;
use crate::model::ModelConfig;
use crate::tokenizer::special_tokens::SpecialTokens;
use crate::tokenizer::{BpeTokenizer, Vocabulary};
use crate::TranscribeOptions;

const VOCABULARIES: [(usize, u32); 3] = [(51864, 50256), (51865, 50257), (51866, 50257)];

#[test]
fn the_decoder_stops_at_the_end_token_of_its_vocabulary() {
    for (n_vocab, eot) in VOCABULARIES {
        let mut model = WhisperApr::from_config(ModelConfig {
            n_vocab: n_vocab as u32,
            n_text_ctx: 12,
            n_text_state: 4,
            n_text_head: 1,
            n_text_layer: 0,
            n_audio_layer: 0,
            ..ModelConfig::tiny()
        });
        let first_time = SpecialTokens::for_vocab_size(n_vocab).timestamp_base;
        let embedding = model.decoder.token_embedding_mut();
        embedding[eot as usize * 4] = 20.0;
        embedding[first_time as usize * 4] = 10.0;
        model.decoder.ln_post_mut().weight.fill(0.0);
        model.decoder.ln_post_mut().bias[0] = 1.0;
        model.decoder.finalize_weights();
        let options = TranscribeOptions::default();
        let start = model.start_tokens(&options);

        let (said, _) = model.decode(&[], &start, &options).expect("decode");

        // The first step has to be a time; the second may end, and does.
        assert_eq!(said, [first_time, eot], "n_vocab {n_vocab}");
    }
}

/// `Hi`, then the end token at its id, and nothing after it.
fn named(eot: u32) -> Vocabulary {
    let mut vocab = Vocabulary::new();
    vocab.add_token(b"Hi".to_vec());
    for id in 1..eot {
        vocab.add_token(format!("#{id}").into_bytes());
    }
    vocab.add_token(b"<|endoftext|>".to_vec());
    vocab
}

/// `Hi`, then tokens without names up to the size of a whole vocabulary.
fn whole(n_vocab: usize) -> Vocabulary {
    let mut vocab = Vocabulary::new();
    vocab.add_token(b"Hi".to_vec());
    for id in 1..n_vocab {
        vocab.add_token(format!("#{id}").into_bytes());
    }
    vocab
}

#[test]
fn no_end_token_reaches_the_text() {
    for (n_vocab, eot) in VOCABULARIES {
        for vocab in [named(eot), whole(n_vocab)] {
            let size = vocab.len();
            assert_eq!(vocab.decode(&[0, eot]).as_deref(), Some("Hi"), "{size}");
            let tokenizer = BpeTokenizer::from_vocabulary(vocab);
            for skip_special in [false, true] {
                let text = tokenizer.decode_with_options(&[0, eot], skip_special);
                assert_eq!(text.expect("decode"), "Hi", "{size} {skip_special}");
            }
        }
    }
}
