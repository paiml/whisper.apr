#[cfg(any(feature = "cli", test))]
use super::dtype::{bf16_to_f32, half_to_f32};
use super::*;

#[test]
fn test_map_tensor_name_embeddings() {
    assert_eq!(map_tensor_name("model.embed_tokens.weight"), "embed.weight");
    assert_eq!(map_tensor_name("model.norm.weight"), "norm.weight");
    assert_eq!(map_tensor_name("lm_head.weight"), "lm_head.weight");
}

#[test]
fn test_map_tensor_name_attention() {
    assert_eq!(
        map_tensor_name("model.layers.0.self_attn.q_proj.weight"),
        "layers.0.attn.q.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.5.self_attn.k_proj.weight"),
        "layers.5.attn.k.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.29.self_attn.v_proj.weight"),
        "layers.29.attn.v.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.self_attn.o_proj.weight"),
        "layers.0.attn.o.weight"
    );
}

#[test]
fn test_map_tensor_name_attention_biases() {
    assert_eq!(
        map_tensor_name("model.layers.0.self_attn.q_proj.bias"),
        "layers.0.attn.q.bias"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.self_attn.k_proj.bias"),
        "layers.0.attn.k.bias"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.self_attn.v_proj.bias"),
        "layers.0.attn.v.bias"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.self_attn.o_proj.bias"),
        "layers.0.attn.o.bias"
    );
}

#[test]
fn test_map_tensor_name_ffn() {
    assert_eq!(
        map_tensor_name("model.layers.0.mlp.gate_proj.weight"),
        "layers.0.ffn.gate.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.mlp.up_proj.weight"),
        "layers.0.ffn.up.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.mlp.down_proj.weight"),
        "layers.0.ffn.down.weight"
    );
}

#[test]
fn test_map_tensor_name_ffn_biases() {
    assert_eq!(
        map_tensor_name("model.layers.0.mlp.gate_proj.bias"),
        "layers.0.ffn.gate.bias"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.mlp.up_proj.bias"),
        "layers.0.ffn.up.bias"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.mlp.down_proj.bias"),
        "layers.0.ffn.down.bias"
    );
}

#[test]
fn test_map_tensor_name_layernorm() {
    assert_eq!(
        map_tensor_name("model.layers.0.input_layernorm.weight"),
        "layers.0.ln1.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.post_attention_layernorm.weight"),
        "layers.0.ln2.weight"
    );
}

#[test]
fn test_map_tensor_name_layernorm_biases() {
    assert_eq!(
        map_tensor_name("model.layers.0.input_layernorm.bias"),
        "layers.0.ln1.bias"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.post_attention_layernorm.bias"),
        "layers.0.ln2.bias"
    );
}

#[test]
fn test_map_tensor_name_conv() {
    assert_eq!(
        map_tensor_name("model.layers.0.conv.weight"),
        "layers.0.conv.weight"
    );
    assert_eq!(
        map_tensor_name("model.layers.0.conv.bias"),
        "layers.0.conv.bias"
    );
}

#[test]
fn test_map_tensor_name_layer_unknown_suffix() {
    // Unknown suffix within a layer passes through as-is
    assert_eq!(
        map_tensor_name("model.layers.0.some_new_thing.weight"),
        "layers.0.some_new_thing.weight"
    );
}

#[test]
fn test_map_tensor_name_unknown() {
    // Unknown patterns pass through
    assert_eq!(
        map_tensor_name("some.unknown.tensor"),
        "some.unknown.tensor"
    );
}

#[test]
fn test_weight_mapping_new() {
    let mapping = WeightMapping::new("hf.name", "internal.name");
    assert_eq!(mapping.hf_pattern, "hf.name");
    assert_eq!(mapping.internal_pattern, "internal.name");
}

#[test]
fn test_lfm2_weight_mappings() {
    let mappings = lfm2_weight_mappings();
    assert!(!mappings.is_empty());
    assert!(mappings
        .iter()
        .any(|m| m.hf_pattern == "model.embed_tokens.weight"));
}

#[test]
fn test_conversion_stats_display() {
    let stats = ConversionStats {
        n_tensors: 100,
        n_params: 2_600_000_000,
        input_bytes: 5_200_000_000,
        output_bytes: 1_300_000_000,
        compression_ratio: 0.25,
    };

    let display = format!("{stats}");
    assert!(display.contains("100 tensors"));
    assert!(display.contains("4.0x compression"));
}

#[test]
fn test_half_to_f32_values() {
    // Test zero
    assert_eq!(half_to_f32(0x0000), 0.0);

    // Test one (0x3C00)
    let one = half_to_f32(0x3C00);
    assert!((one - 1.0).abs() < 1e-6);

    // Test negative one (0xBC00)
    let neg_one = half_to_f32(0xBC00);
    assert!((neg_one + 1.0).abs() < 1e-6);
}

#[test]
fn test_bf16_to_f32_values() {
    // bf16 1.0 = 0x3F80
    let one = bf16_to_f32(0x3F80);
    assert!((one - 1.0).abs() < 1e-6);

    // bf16 0.0 = 0x0000
    assert_eq!(bf16_to_f32(0x0000), 0.0);
}

// =========================================================================
// half_to_f32 edge cases for full branch coverage (PMAT-023)
// =========================================================================

#[test]
fn test_half_to_f32_subnormal() {
    // Subnormal: exp == 0, mant != 0
    // Smallest subnormal: 0x0001 = 2^(-14) * 2^(-10) = 2^(-24)
    let val = half_to_f32(0x0001);
    assert!(val > 0.0);
    assert!(val < 1e-6);

    // Larger subnormal: 0x0200 = 2^(-14) * 0.5 = 2^(-15)
    let val2 = half_to_f32(0x0200);
    assert!(val2 > val);
}

#[test]
fn test_half_to_f32_infinity_nan() {
    // Positive infinity: exp=31, mant=0 -> 0x7C00
    let inf = half_to_f32(0x7C00);
    assert!(inf.is_infinite());
    assert!(inf > 0.0);

    // Negative infinity: 0xFC00
    let neg_inf = half_to_f32(0xFC00);
    assert!(neg_inf.is_infinite());
    assert!(neg_inf < 0.0);

    // NaN: exp=31, mant!=0 -> 0x7C01
    let nan = half_to_f32(0x7C01);
    assert!(nan.is_nan());
}

#[test]
fn test_half_to_f32_negative_zero() {
    // Negative zero: sign=1, exp=0, mant=0 -> 0x8000
    let neg_zero = half_to_f32(0x8000);
    assert_eq!(neg_zero, 0.0);
    assert!(neg_zero.is_sign_negative());
}

#[test]
fn test_half_to_f32_negative_subnormal() {
    // Negative subnormal: sign=1, exp=0, mant!=0 -> 0x8001
    let val = half_to_f32(0x8001);
    assert!(val < 0.0);
    assert!(val > -1e-6);
}

#[test]
fn test_bf16_to_f32_negative() {
    // bf16 -1.0 = 0xBF80
    let neg_one = bf16_to_f32(0xBF80);
    assert!((neg_one + 1.0).abs() < 1e-6);
}

// =========================================================================
// ConversionStats Tests (WAPR-QA-003)
// =========================================================================

#[test]
fn test_conversion_stats_with_compression() {
    let stats = ConversionStats {
        n_tensors: 10,
        n_params: 1000,
        input_bytes: 4000,
        output_bytes: 2000,
        compression_ratio: 0.0,
    };
    let stats = stats.with_compression();
    assert!((stats.compression_ratio - 0.5).abs() < f32::EPSILON);
}

#[test]
fn test_conversion_stats_with_compression_zero_input() {
    let stats = ConversionStats {
        n_tensors: 0,
        n_params: 0,
        input_bytes: 0,
        output_bytes: 0,
        compression_ratio: 0.0,
    };
    let stats = stats.with_compression();
    // Should not divide by zero
    assert!((stats.compression_ratio - 0.0).abs() < f32::EPSILON);
}

#[test]
fn test_conversion_stats_display_with_compression() {
    let stats = ConversionStats {
        n_tensors: 5,
        n_params: 500,
        input_bytes: 1024 * 1024,
        output_bytes: 512 * 1024,
        compression_ratio: 0.5,
    };
    let display = format!("{stats}");
    assert!(display.contains("5 tensors"));
    assert!(display.contains("500 params"));
    assert!(display.contains("compression"));
}

// =========================================================================
// ConversionStats::with_compression additional coverage (WAPR-QA-005)
// =========================================================================

#[test]
fn test_conversion_stats_with_compression_high_ratio() {
    let stats = ConversionStats {
        n_tensors: 50,
        n_params: 1_000_000,
        input_bytes: 10_000,
        output_bytes: 1_000,
        compression_ratio: 0.0, // unset
    };
    let stats = stats.with_compression();
    assert!(
        (stats.compression_ratio - 0.1).abs() < f32::EPSILON,
        "expected 0.1, got {}",
        stats.compression_ratio
    );
}

#[test]
fn test_conversion_stats_with_compression_expansion() {
    // Output larger than input (expansion, not compression)
    let stats = ConversionStats {
        n_tensors: 1,
        n_params: 100,
        input_bytes: 100,
        output_bytes: 200,
        compression_ratio: 0.0,
    };
    let stats = stats.with_compression();
    assert!(
        (stats.compression_ratio - 2.0).abs() < f32::EPSILON,
        "expected 2.0 for expansion, got {}",
        stats.compression_ratio
    );
}

#[test]
fn test_conversion_stats_default_then_with_compression() {
    let stats = ConversionStats::default().with_compression();
    // Default has input_bytes=0, so compression_ratio stays 0
    assert!(
        (stats.compression_ratio - 0.0).abs() < f32::EPSILON,
        "default with zero input should yield 0.0 ratio"
    );
}

// =========================================================================
// Moonshine tensor name mapping tests (WAPR-MOONSHINE-011)
// =========================================================================

#[test]
fn test_moonshine_map_encoder_conv_stem() {
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.conv1.weight"),
        "encoder.conv1.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.conv2.weight"),
        "encoder.conv2.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.conv2.bias"),
        "encoder.conv2.bias"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.conv3.weight"),
        "encoder.conv3.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.conv3.bias"),
        "encoder.conv3.bias"
    );
}

#[test]
fn test_moonshine_map_encoder_norms() {
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.groupnorm.weight"),
        "encoder.groupnorm.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.groupnorm.bias"),
        "encoder.groupnorm.bias"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layer_norm.weight"),
        "encoder.layer_norm.weight"
    );
}

#[test]
fn test_moonshine_map_decoder_direct() {
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.embed_tokens.weight"),
        "decoder.token_embedding.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.norm.weight"),
        "decoder.ln_post.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("proj_out.weight"),
        "decoder.proj_out.weight"
    );
}

#[test]
fn test_moonshine_map_encoder_layer_attention() {
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.0.self_attn.q_proj.weight"),
        "encoder.blocks.0.attn.q.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.0.self_attn.k_proj.weight"),
        "encoder.blocks.0.attn.k.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.0.self_attn.v_proj.weight"),
        "encoder.blocks.0.attn.v.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.0.self_attn.o_proj.weight"),
        "encoder.blocks.0.attn.o.weight"
    );
}

#[test]
fn test_moonshine_map_encoder_layer_norms_mlp() {
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.2.input_layernorm.weight"),
        "encoder.blocks.2.ln1.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.2.post_attention_layernorm.weight"),
        "encoder.blocks.2.ln2.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.3.mlp.fc1.weight"),
        "encoder.blocks.3.ffn.fc1.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.3.mlp.fc1.bias"),
        "encoder.blocks.3.ffn.fc1.bias"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.3.mlp.fc2.weight"),
        "encoder.blocks.3.ffn.fc2.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.3.mlp.fc2.bias"),
        "encoder.blocks.3.ffn.fc2.bias"
    );
}

#[test]
fn test_moonshine_map_decoder_layer_self_attn() {
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.input_layernorm.weight"),
        "decoder.blocks.0.ln1.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.1.self_attn.q_proj.weight"),
        "decoder.blocks.1.attn.q.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.1.self_attn.k_proj.weight"),
        "decoder.blocks.1.attn.k.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.1.self_attn.v_proj.weight"),
        "decoder.blocks.1.attn.v.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.1.self_attn.o_proj.weight"),
        "decoder.blocks.1.attn.o.weight"
    );
}

#[test]
fn test_moonshine_map_decoder_layer_cross_attn() {
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.post_attention_layernorm.weight"),
        "decoder.blocks.0.ln_cross.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.encoder_attn.q_proj.weight"),
        "decoder.blocks.0.cross_attn.q.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.encoder_attn.k_proj.weight"),
        "decoder.blocks.0.cross_attn.k.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.encoder_attn.v_proj.weight"),
        "decoder.blocks.0.cross_attn.v.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.encoder_attn.o_proj.weight"),
        "decoder.blocks.0.cross_attn.o.weight"
    );
}

#[test]
fn test_moonshine_map_decoder_layer_ffn() {
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.5.final_layernorm.weight"),
        "decoder.blocks.5.ln2.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.5.mlp.fc1.weight"),
        "decoder.blocks.5.ffn.fc1.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.5.mlp.fc1.bias"),
        "decoder.blocks.5.ffn.fc1.bias"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.5.mlp.fc2.weight"),
        "decoder.blocks.5.ffn.fc2.weight"
    );
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.5.mlp.fc2.bias"),
        "decoder.blocks.5.ffn.fc2.bias"
    );
}

#[test]
fn test_moonshine_map_multi_digit_layer() {
    // Layer indices beyond single digits
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.11.self_attn.q_proj.weight"),
        "encoder.blocks.11.attn.q.weight"
    );
}

#[test]
fn test_moonshine_map_unknown_passthrough() {
    assert_eq!(
        map_moonshine_tensor_name("some.random.tensor"),
        "some.random.tensor"
    );
}

#[test]
fn test_moonshine_map_unknown_encoder_suffix_passthrough() {
    // Unknown suffix within encoder layer passes through as-is
    assert_eq!(
        map_moonshine_tensor_name("model.encoder.layers.0.unknown_thing.weight"),
        "encoder.blocks.0.unknown_thing.weight"
    );
}

#[test]
fn test_moonshine_map_unknown_decoder_suffix_passthrough() {
    // Unknown suffix within decoder layer passes through as-is
    assert_eq!(
        map_moonshine_tensor_name("model.decoder.layers.0.unknown_thing.weight"),
        "decoder.blocks.0.unknown_thing.weight"
    );
}

#[test]
fn test_moonshine_map_all_160_tensor_coverage() {
    // Verify coverage of the full Moonshine tiny tensor set:
    // 68 encoder tensors + 92 decoder tensors = 160 total
    // Encoder per-layer: 10 tensors * 6 layers = 60, + 8 direct = 68
    // Decoder per-layer: 15 tensors * 6 layers = 90, + 2 direct = 92

    let encoder_per_layer_suffixes = [
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "post_attention_layernorm.weight",
        "mlp.fc1.weight",
        "mlp.fc1.bias",
        "mlp.fc2.weight",
        "mlp.fc2.bias",
    ];

    let decoder_per_layer_suffixes = [
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "post_attention_layernorm.weight",
        "encoder_attn.q_proj.weight",
        "encoder_attn.k_proj.weight",
        "encoder_attn.v_proj.weight",
        "encoder_attn.o_proj.weight",
        "final_layernorm.weight",
        "mlp.fc1.weight",
        "mlp.fc1.bias",
        "mlp.fc2.weight",
        "mlp.fc2.bias",
    ];

    // Verify all encoder layers map without passthrough
    for layer in 0..6 {
        for suffix in &encoder_per_layer_suffixes {
            let hf = format!("model.encoder.layers.{layer}.{suffix}");
            let mapped = map_moonshine_tensor_name(&hf);
            assert!(
                !mapped.contains("self_attn")
                    && !mapped.contains("encoder_attn")
                    && !mapped.contains("input_layernorm")
                    && !mapped.contains("post_attention_layernorm")
                    && !mapped.contains("final_layernorm")
                    && !mapped.contains("mlp."),
                "encoder tensor {hf} was not properly mapped: {mapped}"
            );
        }
    }

    // Verify all decoder layers map without passthrough
    for layer in 0..6 {
        for suffix in &decoder_per_layer_suffixes {
            let hf = format!("model.decoder.layers.{layer}.{suffix}");
            let mapped = map_moonshine_tensor_name(&hf);
            assert!(
                !mapped.contains("self_attn")
                    && !mapped.contains("encoder_attn")
                    && !mapped.contains("input_layernorm")
                    && !mapped.contains("post_attention_layernorm")
                    && !mapped.contains("final_layernorm")
                    && !mapped.contains("mlp."),
                "decoder tensor {hf} was not properly mapped: {mapped}"
            );
        }
    }
}
