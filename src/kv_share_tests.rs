//! The hypotheses of a beam read one copy of the cross-attention data (#197).

use crate::model::{Decoder, DecoderKVCache, ModelConfig};

const AUDIO: [f32; 8] = [0.5, -0.25, 0.125, 1.0, -1.0, 0.75, 0.25, -0.5];

fn decoder() -> Decoder {
    let mut decoder = Decoder::new(&ModelConfig {
        n_text_ctx: 8,
        n_text_state: 4,
        n_text_head: 1,
        n_text_layer: 2,
        ..ModelConfig::tiny()
    });
    // The weights start at zero: give every token its own.
    for (i, weight) in decoder.token_embedding_mut().iter_mut().enumerate() {
        *weight = (i % 7) as f32 - 3.0;
    }
    for block in decoder.blocks_mut() {
        for (i, weight) in block
            .self_attn_mut()
            .w_k_mut()
            .weight
            .iter_mut()
            .enumerate()
        {
            *weight = (i % 3) as f32 - 0.5;
        }
    }
    decoder.finalize_weights();
    decoder
}

/// Where the keys and values of each layer's cross-attention are.
fn cross_data(cache: &DecoderKVCache) -> Vec<(*const f32, *const f32)> {
    let layers = cache.cross_attn_cache.iter();
    layers
        .map(|layer| (layer.get_key().as_ptr(), layer.get_value().as_ptr()))
        .collect()
}

#[test]
fn a_branch_shares_the_cross_attention_and_not_the_self_attention() {
    let decoder = decoder();
    let mut first = decoder.create_kv_cache();
    decoder
        .forward_one(1, &AUDIO, &mut first)
        .expect("first token");
    let mut second = first.clone();
    decoder.forward_one(2, &AUDIO, &mut first).expect("first");
    decoder.forward_one(3, &AUDIO, &mut second).expect("second");

    assert_eq!(cross_data(&first), cross_data(&second));
    for (a, b) in first.self_attn_cache.iter().zip(&second.self_attn_cache) {
        assert_ne!(a.get_key().as_ptr(), b.get_key().as_ptr());
        assert_ne!(a.get_key(), b.get_key(), "each keeps its own tokens");
    }
}

#[test]
fn a_state_copied_before_the_audio_was_read_reads_it_itself() {
    let decoder = decoder();
    let mut first = decoder.create_kv_cache();
    let mut second = first.clone();
    let filled = decoder.forward_one(1, &AUDIO, &mut first).expect("first");

    assert!(!second.cross_attn_cached);
    assert!(second.cross_attn_cache.iter().all(|layer| layer.is_empty()));
    let own = decoder.forward_one(1, &AUDIO, &mut second).expect("second");
    assert_eq!(own, filled);
}
