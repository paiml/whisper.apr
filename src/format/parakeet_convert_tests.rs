//! Unit tests for `parakeet_convert`.

use super::{
    build_parakeet_apr_metadata, dequantize_group32_int4, quantize_group32_int4, PackedInt4Tensor,
    ParakeetKeyMapper, ParakeetQuantMode, INT4_GROUP_SIZE,
};

#[test]
fn test_quant_mode_labels_and_bits() {
    assert_eq!(ParakeetQuantMode::Fp32.as_str(), "fp32");
    assert_eq!(ParakeetQuantMode::Fp32.bits_per_weight(), 32);
    assert_eq!(ParakeetQuantMode::Fp16.as_str(), "fp16");
    assert_eq!(ParakeetQuantMode::Fp16.bits_per_weight(), 16);
    assert_eq!(ParakeetQuantMode::Int8.as_str(), "int8");
    assert_eq!(ParakeetQuantMode::Int8.bits_per_weight(), 8);
    assert_eq!(ParakeetQuantMode::Int4Group32.as_str(), "int4_group32");
    assert_eq!(ParakeetQuantMode::Int4Group32.bits_per_weight(), 4);
}

#[test]
fn test_key_mapper_maps_all_four_prefixes() {
    assert_eq!(
        ParakeetKeyMapper::map_key("encoder.pre_encode.conv.0.weight")
            .expect("pre_encode key should map"),
        "parakeet.encoder.pre_encode.conv.0.weight"
    );
    assert_eq!(
        ParakeetKeyMapper::map_key("encoder.layers.0.self_attn.linear_q.weight")
            .expect("encoder layer key should map"),
        "parakeet.encoder.layers.0.self_attn.linear_q.weight"
    );
    assert_eq!(
        ParakeetKeyMapper::map_key("decoder.prediction.embed.weight")
            .expect("decoder prediction key should map"),
        "parakeet.predictor.embed.weight"
    );
    assert_eq!(
        ParakeetKeyMapper::map_key("joint.enc.weight").expect("joint key should map"),
        "parakeet.joint.enc.weight"
    );
}

#[test]
fn test_key_mapper_refuses_invalid_keys() {
    assert!(ParakeetKeyMapper::map_key("").is_err());
    assert!(ParakeetKeyMapper::map_key("encoder.layers..0.weight").is_err());
    assert!(ParakeetKeyMapper::map_key("../joint.enc.weight").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.enc/weight").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.enc\\weight").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.enc\0weight").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.enc weight").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.enc\tweight").is_err());
    assert!(ParakeetKeyMapper::map_key("unknown.prefix.weight").is_err());
    assert!(ParakeetKeyMapper::map_key("encoder.layers.").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.").is_err());
    assert!(ParakeetKeyMapper::map_key("joint.enc.").is_err());
}

#[test]
fn test_group32_int4_exact_nibble_packing_and_dequant_reference() {
    // Exact integer multiples of scale = 1.0 (max_abs = 7.0 => scale = 7.0 / 7.0 = 1.0).
    // Odd length (5) also verifies unused high nibble stays 0x8 (zero).
    let weights = [-7.0f32, -1.0, 0.0, 3.0, 7.0];
    let packed = quantize_group32_int4(&weights, vec![5]).expect("exact packing should succeed");
    assert_eq!(packed.group_size, INT4_GROUP_SIZE);
    assert_eq!(packed.scales, vec![1.0]);
    // Nibble encoding is q + 8:
    // idx 0: -7 -> 1 (low), idx 1: -1 -> 7 (high) => 0x71
    // idx 2:  0 -> 8 (low), idx 3:  3 -> 11 = 0xB (high) => 0xB8
    // idx 4:  7 -> 15 = 0xF (low), padding -> 8 (high) => 0x8F
    assert_eq!(packed.data, vec![0x71, 0xB8, 0x8F]);

    let restored = dequantize_group32_int4(&packed).expect("exact dequantize should succeed");
    assert_eq!(restored, weights.to_vec());
}

#[test]
fn test_group32_int4_round_trip_error_bound() {
    // 67 elements: 2 full groups of 32 + 1 partial odd-length group of 3.
    let weights: Vec<f32> = (0..67)
        .map(|i| {
            let centered = (i as f32) - 33.0;
            centered * 0.125
        })
        .collect();
    let max_abs = weights.iter().fold(0.0f32, |m, &w| m.max(w.abs()));

    let packed = quantize_group32_int4(&weights, vec![67]).expect("quantize should succeed");
    assert_eq!(packed.group_size, INT4_GROUP_SIZE);
    assert_eq!(packed.scales.len(), 3);
    assert_eq!(packed.data.len(), 34);

    let restored = dequantize_group32_int4(&packed).expect("dequantize should succeed");
    assert_eq!(restored.len(), weights.len());

    let tol = max_abs / 14.0 + 1e-5;
    for (orig, rec) in weights.iter().zip(restored.iter()) {
        assert!(
            (orig - rec).abs() < tol,
            "error exceeded bound: orig={orig}, rec={rec}, tol={tol}"
        );
    }
}

#[test]
fn test_group32_int4_zero_subnormal_and_mixed_zero_group() {
    let zeros = vec![0.0f32; 40];
    let packed = quantize_group32_int4(&zeros, vec![5, 8]).expect("zero tensor should quantize");
    assert_eq!(packed.scales, vec![0.0, 0.0]);
    let restored = dequantize_group32_int4(&packed).expect("zero tensor should dequantize");
    assert!(restored.iter().all(|&v| v == 0.0));

    // Subnormal weights whose scale underflows to 0.0 must remain finite and quantize cleanly to 0.
    let subnormals = [f32::from_bits(1), -f32::from_bits(1)];
    let packed_sub =
        quantize_group32_int4(&subnormals, vec![2]).expect("subnormals should quantize");
    assert_eq!(packed_sub.data, vec![0x88]);
    let restored_sub = dequantize_group32_int4(&packed_sub).expect("subnormals should dequantize");
    assert_eq!(restored_sub, vec![0.0, 0.0]);

    let mut mixed = vec![0.0f32; 64];
    mixed[32] = 7.0;
    mixed[63] = -7.0;
    let packed_mixed = quantize_group32_int4(&mixed, vec![2, 32]).expect("mixed should quantize");
    assert_eq!(packed_mixed.scales[0], 0.0);
    assert!((packed_mixed.scales[1] - 1.0).abs() < 1e-6);
    let restored_mixed = dequantize_group32_int4(&packed_mixed).expect("mixed should dequantize");
    assert_eq!(restored_mixed[0], 0.0);
    assert!((restored_mixed[32] - 7.0).abs() < 1e-6);
    assert!((restored_mixed[63] + 7.0).abs() < 1e-6);
}

#[test]
fn test_group32_int4_refuses_non_finite_overflow_and_shape_mismatch() {
    assert!(quantize_group32_int4(&[1.0, f32::NAN], vec![2]).is_err());
    assert!(quantize_group32_int4(&[1.0, f32::INFINITY], vec![2]).is_err());
    assert!(quantize_group32_int4(&[1.0, f32::NEG_INFINITY], vec![2]).is_err());
    assert!(quantize_group32_int4(&[1.0, 2.0, 3.0], vec![2, 2]).is_err());
    assert!(quantize_group32_int4(&[], vec![]).is_err());
    assert!(quantize_group32_int4(&[], vec![0, 4]).is_err());
    assert!(quantize_group32_int4(&[1.0], vec![usize::MAX, 2]).is_err());
}

#[test]
fn test_dequantize_group32_int4_bounds_and_invalid_scale_checks() {
    let bad_group = PackedInt4Tensor {
        shape: vec![2],
        group_size: 16,
        scales: vec![1.0],
        data: vec![0x88],
    };
    assert!(dequantize_group32_int4(&bad_group).is_err());

    let bad_scales = PackedInt4Tensor {
        shape: vec![33],
        group_size: 32,
        scales: vec![1.0],
        data: vec![0x88; 17],
    };
    assert!(dequantize_group32_int4(&bad_scales).is_err());

    let nan_scale = PackedInt4Tensor {
        shape: vec![2],
        group_size: 32,
        scales: vec![f32::NAN],
        data: vec![0x88],
    };
    assert!(dequantize_group32_int4(&nan_scale).is_err());

    let neg_scale = PackedInt4Tensor {
        shape: vec![2],
        group_size: 32,
        scales: vec![-1.0],
        data: vec![0x88],
    };
    assert!(dequantize_group32_int4(&neg_scale).is_err());

    let inf_overflow = PackedInt4Tensor {
        shape: vec![2],
        group_size: 32,
        scales: vec![f32::MAX / 2.0],
        data: vec![0x8F],
    };
    assert!(dequantize_group32_int4(&inf_overflow).is_err());

    let bad_data = PackedInt4Tensor {
        shape: vec![4],
        group_size: 32,
        scales: vec![1.0],
        data: vec![0x88],
    };
    assert!(dequantize_group32_int4(&bad_data).is_err());

    let bad_nibble = PackedInt4Tensor {
        shape: vec![2],
        group_size: 32,
        scales: vec![1.0],
        data: vec![0x80],
    };
    assert!(dequantize_group32_int4(&bad_nibble).is_err());

    let shape_overflow = PackedInt4Tensor {
        shape: vec![usize::MAX, 2],
        group_size: 32,
        scales: vec![1.0],
        data: vec![0x88],
    };
    assert!(dequantize_group32_int4(&shape_overflow).is_err());
}

#[test]
fn test_metadata_attribution_and_refusals() {
    let meta =
        build_parakeet_apr_metadata("parakeet-tdt-0.6b-v3", ParakeetQuantMode::Int4Group32, 412)
            .expect("valid metadata should succeed");
    assert_eq!(meta.arch, "parakeet-tdt-0.6b-v3");
    assert_eq!(meta.license, "CC-BY-4.0");
    assert_eq!(meta.attribution, "NVIDIA Parakeet-TDT-0.6B-v3 (CC-BY-4.0)");
    assert_eq!(meta.quant, "int4_group32");
    assert_eq!(meta.num_tensors, 412);

    assert!(build_parakeet_apr_metadata("", ParakeetQuantMode::Fp16, 10).is_err());
    assert!(build_parakeet_apr_metadata("   ", ParakeetQuantMode::Int8, 10).is_err());
    assert!(build_parakeet_apr_metadata("parakeet\n-tdt", ParakeetQuantMode::Int8, 10).is_err());
    assert!(
        build_parakeet_apr_metadata("parakeet-tdt-0.6b-v3", ParakeetQuantMode::Int8, 0).is_err()
    );
}
