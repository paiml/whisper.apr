use super::*;
use crate::model::lfm2::RotaryEmbedding;

#[test]
fn test_gqa_config_lfm2() {
    let config = GqaConfig::lfm2_2_6b();
    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.num_q_heads, 32);
    assert_eq!(config.num_kv_heads, 8);
    assert_eq!(config.head_dim, 64);
    assert_eq!(config.gqa_ratio(), 4);
    assert!(config.validate().is_ok());
}

#[test]
fn test_gqa_config_validation() {
    // Invalid: Q heads not divisible by KV heads
    let config = GqaConfig {
        hidden_size: 2048,
        num_q_heads: 32,
        num_kv_heads: 7, // Not divisible
        head_dim: 64,
        causal: true,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    assert!(config.validate().is_err());

    // Invalid: hidden_size not divisible by Q heads
    let config = GqaConfig {
        hidden_size: 2000, // Not divisible by 32
        num_q_heads: 32,
        num_kv_heads: 8,
        head_dim: 64,
        causal: true,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    assert!(config.validate().is_err());
}

#[test]
fn test_gqa_new() {
    let config = GqaConfig::lfm2_2_6b();
    let gqa = GroupedQueryAttention::new(config).expect("should create GQA");

    assert_eq!(gqa.kv_dim(), 8 * 64); // 512
    assert_eq!(gqa.w_q.len(), 2048 * 2048);
    assert_eq!(gqa.w_k.len(), 2048 * 512);
    assert_eq!(gqa.w_v.len(), 2048 * 512);
    assert_eq!(gqa.w_o.len(), 2048 * 2048);
}

#[test]
fn test_gqa_forward_shape() {
    let config = GqaConfig::lfm2_2_6b();
    let gqa = GroupedQueryAttention::new(config).expect("should create GQA");

    let seq_len = 4;
    let hidden_size = 2048;
    let input = vec![0.1f32; seq_len * hidden_size];

    let output = gqa
        .forward(&input, seq_len, None, None)
        .expect("forward should succeed");

    assert_eq!(output.len(), seq_len * hidden_size);
}

#[test]
fn test_gqa_forward_small() {
    // Small config for faster testing
    let config = GqaConfig {
        hidden_size: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 4,
        causal: true,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    let mut gqa = GroupedQueryAttention::new(config).expect("should create GQA");

    // Initialize with small random-ish weights
    for (i, w) in gqa.w_q.iter_mut().enumerate() {
        *w = ((i % 7) as f32 - 3.0) * 0.1;
    }
    for (i, w) in gqa.w_k.iter_mut().enumerate() {
        *w = ((i % 5) as f32 - 2.0) * 0.1;
    }
    for (i, w) in gqa.w_v.iter_mut().enumerate() {
        *w = ((i % 11) as f32 - 5.0) * 0.1;
    }
    for (i, w) in gqa.w_o.iter_mut().enumerate() {
        *w = ((i % 3) as f32 - 1.0) * 0.1;
    }

    let seq_len = 3;
    let hidden_size = 16;
    let input: Vec<f32> = (0..seq_len * hidden_size)
        .map(|i| (i as f32 * 0.01).sin())
        .collect();

    let output = gqa
        .forward(&input, seq_len, None, None)
        .expect("forward should succeed");

    assert_eq!(output.len(), seq_len * hidden_size);

    // Output should be different from input (transformation occurred)
    let diff: f32 = output
        .iter()
        .zip(input.iter())
        .map(|(o, i)| (o - i).abs())
        .sum();
    assert!(diff > 0.01, "Output should differ from input");
}

#[test]
fn test_kv_cache_new() {
    let cache = KvCache::new(100, 8, 64);
    assert_eq!(cache.cache_len, 0);
    assert_eq!(cache.max_len, 100);
    assert_eq!(cache.num_kv_heads, 8);
    assert_eq!(cache.head_dim, 64);
    assert_eq!(cache.k_cache.len(), 100 * 8 * 64);
}

#[test]
fn test_kv_cache_append() {
    let mut cache = KvCache::new(10, 2, 4);
    let kv_size = 2 * 4;

    let k = vec![1.0f32; kv_size * 3];
    let v = vec![2.0f32; kv_size * 3];

    cache.append(&k, &v, 3).expect("should append");
    assert_eq!(cache.cache_len, 3);

    // Append more
    let k2 = vec![3.0f32; kv_size * 2];
    let v2 = vec![4.0f32; kv_size * 2];
    cache.append(&k2, &v2, 2).expect("should append more");
    assert_eq!(cache.cache_len, 5);
}

#[test]
fn test_kv_cache_overflow() {
    let mut cache = KvCache::new(5, 2, 4);
    let kv_size = 2 * 4;

    let k = vec![1.0f32; kv_size * 6]; // Too many
    let v = vec![2.0f32; kv_size * 6];

    assert!(cache.append(&k, &v, 6).is_err());
}

#[test]
fn test_kv_cache_reset() {
    let mut cache = KvCache::new(10, 2, 4);
    let kv_size = 2 * 4;

    let k = vec![1.0f32; kv_size * 5];
    let v = vec![2.0f32; kv_size * 5];
    cache.append(&k, &v, 5).expect("should append");

    cache.reset();
    assert_eq!(cache.cache_len, 0);
}

#[test]
fn test_kv_cache_memory() {
    let cache = KvCache::new(100, 8, 64);
    let expected = 2 * 100 * 8 * 64 * 4; // 2 caches * elements * sizeof(f32)
    assert_eq!(cache.memory_bytes(), expected);
}

#[test]
fn test_gqa_cross_attention_shape() {
    // Moonshine-tiny-like config
    let config = GqaConfig {
        hidden_size: 288,
        num_q_heads: 8,
        num_kv_heads: 2,
        head_dim: 36,
        causal: false,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    let gqa = GroupedQueryAttention::new(config).expect("should create GQA");

    let dec_seq_len = 3;
    let enc_seq_len = 7;
    let hidden_size = 288;

    let decoder_hidden = vec![0.1f32; dec_seq_len * hidden_size];
    let encoder_output = vec![0.2f32; enc_seq_len * hidden_size];

    let output = gqa
        .forward_cross_attention(&decoder_hidden, &encoder_output, dec_seq_len, enc_seq_len)
        .expect("cross-attention should succeed");

    assert_eq!(output.len(), dec_seq_len * hidden_size);
}

#[test]
fn test_gqa_cross_attention_finite() {
    let config = GqaConfig {
        hidden_size: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 4,
        causal: false,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    let gqa = GroupedQueryAttention::new(config).expect("should create GQA");

    let dec_seq_len = 2;
    let enc_seq_len = 5;
    let hidden_size = 16;

    let decoder_hidden: Vec<f32> = (0..dec_seq_len * hidden_size)
        .map(|i| (i as f32 * 0.01).sin())
        .collect();
    let encoder_output: Vec<f32> = (0..enc_seq_len * hidden_size)
        .map(|i| (i as f32 * 0.02).cos())
        .collect();

    let output = gqa
        .forward_cross_attention(&decoder_hidden, &encoder_output, dec_seq_len, enc_seq_len)
        .expect("cross-attention should succeed");

    assert!(output.iter().all(|v| v.is_finite()));
}

#[test]
fn test_gqa_cross_attention_dimension_mismatch() {
    let config = GqaConfig {
        hidden_size: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 4,
        causal: false,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    let gqa = GroupedQueryAttention::new(config).expect("should create GQA");

    // Wrong decoder hidden size
    let decoder_hidden = vec![0.1f32; 3 * 15]; // 15 != 16
    let encoder_output = vec![0.2f32; 5 * 16];

    let result = gqa.forward_cross_attention(&decoder_hidden, &encoder_output, 3, 5);
    assert!(result.is_err());
}

// =========================================================================
// Cached projection method tests (WAPR-MOONSHINE-002)
// =========================================================================

/// Helper: create small GQA with deterministic weights for cached tests
fn make_small_gqa() -> GroupedQueryAttention {
    let config = GqaConfig {
        hidden_size: 16,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 4,
        causal: true,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    let mut gqa = GroupedQueryAttention::new(config).expect("create GQA");
    for (i, w) in gqa.w_q.iter_mut().enumerate() {
        *w = ((i % 7) as f32 - 3.0) * 0.1;
    }
    for (i, w) in gqa.w_k.iter_mut().enumerate() {
        *w = ((i % 5) as f32 - 2.0) * 0.1;
    }
    for (i, w) in gqa.w_v.iter_mut().enumerate() {
        *w = ((i % 11) as f32 - 5.0) * 0.1;
    }
    for (i, w) in gqa.w_o.iter_mut().enumerate() {
        *w = ((i % 3) as f32 - 1.0) * 0.1;
    }
    gqa
}

#[test]
fn test_project_qkv_single_shape() {
    let gqa = make_small_gqa();
    let hidden = vec![0.1_f32; 16];

    let (q, k, v) = gqa
        .project_qkv_single(&hidden, None, 0)
        .expect("project_qkv_single");

    // Q: num_q_heads * head_dim = 4 * 4 = 16
    assert_eq!(q.len(), 16);
    // K, V: num_kv_heads * head_dim = 2 * 4 = 8
    assert_eq!(k.len(), 8);
    assert_eq!(v.len(), 8);
}

#[test]
fn test_project_qkv_single_with_rope() {
    let gqa = make_small_gqa();
    let rope = RotaryEmbedding::new(crate::model::lfm2::rope::RopeConfig {
        head_dim: 4,
        base: 10000.0,
        max_seq_len: 100,
        rotary_dim: None,
    })
    .expect("rope");

    let hidden = vec![0.5_f32; 16];

    let (q0, k0, _v0) = gqa
        .project_qkv_single(&hidden, Some(&rope), 0)
        .expect("pos 0");
    let (q5, k5, _v5) = gqa
        .project_qkv_single(&hidden, Some(&rope), 5)
        .expect("pos 5");

    // Different positions should yield different Q and K (RoPE rotation)
    let q_diff: f32 = q0.iter().zip(q5.iter()).map(|(a, b)| (a - b).abs()).sum();
    let k_diff: f32 = k0.iter().zip(k5.iter()).map(|(a, b)| (a - b).abs()).sum();
    assert!(q_diff > 1e-4, "RoPE should change Q across positions");
    assert!(k_diff > 1e-4, "RoPE should change K across positions");
}

#[test]
fn test_project_qkv_single_wrong_size() {
    let gqa = make_small_gqa();
    let hidden = vec![0.1_f32; 15]; // wrong size
    assert!(gqa.project_qkv_single(&hidden, None, 0).is_err());
}

#[test]
fn test_attention_cached_shape() {
    let gqa = make_small_gqa();

    let q = vec![0.1_f32; 16]; // hidden_size
    let kv_dim = 8; // num_kv_heads * head_dim
    let cache_len = 5;
    let k_cache = vec![0.2_f32; cache_len * kv_dim];
    let v_cache = vec![0.3_f32; cache_len * kv_dim];

    let out = gqa
        .attention_cached(&q, &k_cache, &v_cache, cache_len)
        .expect("attention_cached");

    assert_eq!(out.len(), 16); // hidden_size
}

#[test]
fn test_attention_cached_finite() {
    let gqa = make_small_gqa();

    let q: Vec<f32> = (0..16).map(|i| (i as f32 * 0.1).sin()).collect();
    let kv_dim = 8;
    let cache_len = 3;
    let k_cache: Vec<f32> = (0..cache_len * kv_dim)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v_cache: Vec<f32> = (0..cache_len * kv_dim)
        .map(|i| (i as f32 * 0.03).sin())
        .collect();

    let out = gqa
        .attention_cached(&q, &k_cache, &v_cache, cache_len)
        .expect("attention_cached");

    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn test_attention_cached_wrong_q_size() {
    let gqa = make_small_gqa();
    let q = vec![0.1_f32; 15]; // wrong
    let k_cache = vec![0.2_f32; 8];
    let v_cache = vec![0.3_f32; 8];
    assert!(gqa.attention_cached(&q, &k_cache, &v_cache, 1).is_err());
}

#[test]
fn test_output_projection_shape() {
    let gqa = make_small_gqa();
    let attn_out = vec![0.1_f32; 16];
    let projected = gqa.output_projection(&attn_out);
    assert_eq!(projected.len(), 16);
}

#[test]
fn test_project_kv_shape() {
    let config = GqaConfig {
        hidden_size: 288,
        num_q_heads: 8,
        num_kv_heads: 2,
        head_dim: 36,
        causal: false,
        dropout: 0.0,
        pad_head_dim_to: None,
    };
    let gqa = GroupedQueryAttention::new(config).expect("create GQA");

    let enc_seq_len = 7;
    let encoder_out = vec![0.1_f32; enc_seq_len * 288];
    let (k, v) = gqa.project_kv(&encoder_out, enc_seq_len);

    // kv_dim = 2 * 36 = 72
    assert_eq!(k.len(), enc_seq_len * 72);
    assert_eq!(v.len(), enc_seq_len * 72);
}

#[test]
fn test_project_q_shape() {
    let gqa = make_small_gqa();
    let hidden = vec![0.2_f32; 16];
    let q = gqa.project_q(&hidden);
    assert_eq!(q.len(), 16); // hidden_size = num_q_heads * head_dim
}

#[test]
fn test_cached_vs_full_forward_consistency() {
    // Verify that cached single-token attention produces same result as
    // full forward for the same position
    let gqa = make_small_gqa();

    // Single token, no RoPE (position 0 with RoPE is identity anyway)
    let hidden = vec![0.3_f32; 16];

    // Full forward with seq_len=1 (no causal mask effect with 1 token)
    let full_out = gqa.forward(&hidden, 1, None, None).expect("full forward");

    // Cached path: project → attention_cached → output_projection
    let (q, k, v) = gqa.project_qkv_single(&hidden, None, 0).expect("project");
    let attn_out = gqa
        .attention_cached(&q, &k, &v, 1)
        .expect("attention_cached");
    let cached_out = gqa.output_projection(&attn_out);

    // Should match
    for (f, c) in full_out.iter().zip(cached_out.iter()) {
        assert!(
            (f - c).abs() < 1e-5,
            "cached vs full mismatch: {} vs {}",
            f,
            c
        );
    }
}
