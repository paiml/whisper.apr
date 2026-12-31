use super::{
    BatchNorm1dWeights, Conv2dStageWeights, ConvModuleWeights, ConvSubsampling8x,
    ConvSubsamplingWeights, DwSepConv2dWeights, FastConformerBlock, FastConformerBlockWeights,
    FastConformerConfig, FastConformerEncoder, FastConformerEncoderWeights, FeedForwardWeights,
    LayerNormWeights, LinearWeights, SelfAttentionWeights,
};

fn zero_linear(in_dim: usize, out_dim: usize) -> LinearWeights {
    LinearWeights {
        weight: vec![0.0; out_dim * in_dim],
        bias: vec![0.0; out_dim],
        in_dim,
        out_dim,
        #[cfg(feature = "std")]
        int4: None,
    }
}

fn identity_linear(dim: usize) -> LinearWeights {
    let mut weight = vec![0.0; dim * dim];
    for idx in 0..dim {
        weight[idx * dim + idx] = 1.0;
    }
    LinearWeights {
        weight,
        bias: vec![0.0; dim],
        in_dim: dim,
        out_dim: dim,
        #[cfg(feature = "std")]
        int4: None,
    }
}

fn unit_ln(dim: usize) -> LayerNormWeights {
    LayerNormWeights {
        weight: vec![1.0; dim],
        bias: vec![0.0; dim],
    }
}

fn unit_bn(dim: usize) -> BatchNorm1dWeights {
    BatchNorm1dWeights {
        weight: vec![1.0; dim],
        bias: vec![0.0; dim],
        running_mean: vec![0.0; dim],
        running_var: vec![1.0; dim],
        eps: 1e-5,
    }
}

fn zero_block_weights(cfg: FastConformerConfig) -> FastConformerBlockWeights {
    let d = cfg.d_model;
    let d_ff = d * cfg.ff_mult;
    let zero_ffn = || FeedForwardWeights {
        norm: unit_ln(d),
        up_proj: zero_linear(d, d_ff),
        down_proj: zero_linear(d_ff, d),
    };
    FastConformerBlockWeights {
        ffn1: zero_ffn(),
        attn: SelfAttentionWeights {
            norm: unit_ln(d),
            q_proj: zero_linear(d, d),
            k_proj: zero_linear(d, d),
            v_proj: zero_linear(d, d),
            pos_proj: zero_linear(d, d),
            out_proj: zero_linear(d, d),
            pos_bias_u: vec![0.0; d],
            pos_bias_v: vec![0.0; d],
        },
        conv: ConvModuleWeights {
            pre_norm: unit_ln(d),
            pw_in: zero_linear(d, d * 2),
            dw_weight: vec![0.0; d * cfg.conv_kernel],
            dw_bias: vec![0.0; d],
            batch_norm: unit_bn(d),
            pw_out: zero_linear(d, d),
        },
        ffn2: zero_ffn(),
        final_norm: unit_ln(d),
    }
}

#[test]
fn parakeet_tdt_06b_v3_config_validates_with_expected_dimensions() {
    let cfg = FastConformerConfig::parakeet_tdt_06b_v3();
    assert_eq!(cfg.n_mels, 128);
    assert_eq!(cfg.d_model, 1024);
    assert_eq!(cfg.n_layers, 24);
    assert_eq!(cfg.n_heads, 8);
    assert_eq!(cfg.ff_mult, 4);
    assert_eq!(cfg.conv_kernel, 9);
    assert_eq!(cfg.subsampling_factor, 8);
    assert!(cfg.validate().is_ok());
}

#[test]
fn tiny_test_config_validates_with_expected_dimensions() {
    let cfg = FastConformerConfig::tiny_test();
    assert_eq!(cfg.n_mels, 16);
    assert_eq!(cfg.d_model, 16);
    assert_eq!(cfg.n_layers, 2);
    assert_eq!(cfg.n_heads, 2);
    assert_eq!(cfg.ff_mult, 2);
    assert_eq!(cfg.conv_kernel, 3);
    assert_eq!(cfg.subsampling_factor, 8);
    assert!(cfg.validate().is_ok());
}

#[test]
fn subsampled_len_and_odd_n_mels_compute_exact_8x_reduction() {
    let cases = [
        (0_usize, 0_usize),
        (1, 1),
        (7, 1),
        (8, 1),
        (9, 2),
        (16, 2),
        (17, 3),
        (25, 4),
        (64, 8),
        (100, 13),
        (1000, 125),
        (1001, 126),
    ];
    for (input_frames, expected_frames) in cases {
        assert_eq!(
            ConvSubsampling8x::subsampled_len(input_frames),
            expected_frames
        );
    }

    for n_mels in [13_usize, 16, 17] {
        let sub = ConvSubsampling8x::new(n_mels, 16).expect("valid 8x subsampling config");
        for input_frames in [1_usize, 7, 8, 9, 16, 25] {
            let mel: Vec<f32> = (0..input_frames * n_mels)
                .map(|idx| (idx as f32) * 0.01)
                .collect();
            let (out, out_frames) = sub
                .forward(&mel, input_frames)
                .expect("valid mel forward pass");
            let expected = ConvSubsampling8x::subsampled_len(input_frames);
            assert_eq!(out_frames, expected);
            assert_eq!(out.len(), expected * 16);
            assert!(out.iter().all(|val| val.is_finite()));
        }
    }
}

#[test]
fn conv_subsampling_stage0_is_full_conv2d_and_matches_numerical_reference() {
    // n_mels = 4, d_model = 2 -> conv_ch = 2, ceil(4/8) = 1 -> out_proj is 2 -> 2.
    // Stage 0 has 2 distinct 3x3 filters:
    //   ch0 selects center pixel (kt=1, kf=1) with weight 1.0
    //   ch1 selects bottom-right neighbor (kt=2, kf=2) with weight 1.0
    // A rank-1 DwSep stage0 could NEVER separate center vs bottom-right across channels.
    let mut s0_w = vec![0.0_f32; 2 * 9];
    s0_w[4] = 1.0; // ch0: (kt=1, kf=1)
    s0_w[9 + 8] = 1.0; // ch1: (kt=2, kf=2)
    let mut dw_center = vec![0.0_f32; 2 * 9];
    dw_center[4] = 1.0;
    dw_center[9 + 4] = 1.0;
    let weights = ConvSubsamplingWeights {
        stage0: Conv2dStageWeights {
            in_channels: 1,
            out_channels: 2,
            weight: s0_w,
            bias: vec![0.0, 0.0],
        },
        stage1: DwSepConv2dWeights {
            in_channels: 2,
            out_channels: 2,
            dw_weight: dw_center.clone(),
            dw_bias: vec![0.0, 0.0],
            pw: identity_linear(2),
        },
        stage2: DwSepConv2dWeights {
            in_channels: 2,
            out_channels: 2,
            dw_weight: dw_center,
            dw_bias: vec![0.0, 0.0],
            pw: identity_linear(2),
        },
        out_proj: LinearWeights {
            weight: vec![1.0, 0.0, 0.0, 2.0],
            bias: vec![0.5, -0.25],
            in_dim: 2,
            out_dim: 2,
            #[cfg(feature = "std")]
            int4: None,
        },
    };
    let sub = ConvSubsampling8x::from_weights(4, 2, weights).expect("valid subsampling weights");
    // 2x4 mel grid: pixel (0,0) = 3.0, pixel (1,1) = 5.0, all others 0.0.
    // Stage 0 at (0,0): ch0 reads (0,0) = 3.0; ch1 reads (1,1) = 5.0.
    // Stages 1 & 2 center-select (0,0) with identity pw -> [3.0, 5.0].
    // out_proj -> [3.0 * 1.0 + 0.5, 5.0 * 2.0 - 0.25] = [3.5, 9.75].
    let mel = vec![3.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0];
    let (out, out_frames) = sub.forward(&mel, 2).expect("forward");
    assert_eq!(out_frames, 1);
    assert!((out[0] - 3.5).abs() < 1e-5, "got {}", out[0]);
    assert!((out[1] - 9.75).abs() < 1e-5, "got {}", out[1]);
}

#[test]
fn fastconformer_block_rel_pos_attention_is_not_permutation_equivariant() {
    let cfg = FastConformerConfig {
        n_mels: 8,
        d_model: 4,
        n_layers: 1,
        n_heads: 2,
        ff_mult: 2,
        conv_kernel: 3,
        subsampling_factor: 8,
    };
    let mut bw = zero_block_weights(cfg);
    // Activate only SelfAttention with identity Q/K/V/pos/out and non-zero pos_bias_v.
    bw.attn.q_proj = identity_linear(4);
    bw.attn.k_proj = identity_linear(4);
    bw.attn.v_proj = identity_linear(4);
    bw.attn.pos_proj = identity_linear(4);
    bw.attn.out_proj = identity_linear(4);
    bw.attn.pos_bias_v = vec![1.5, -1.0, 0.8, 1.2];
    let block = FastConformerBlock::from_weights(cfg, bw).expect("valid block weights");

    let f0 = [1.0_f32, -0.5, 0.25, 0.75];
    let f1 = [-0.8_f32, 1.2, -0.4, 0.3];
    let f2 = [0.2_f32, 0.4, -1.1, 0.9];
    let seq_abc: Vec<f32> = [f0, f1, f2].concat();
    let seq_bac: Vec<f32> = [f1, f0, f2].concat();

    let out_abc = block.forward(&seq_abc, 3).expect("abc forward");
    let out_bac = block.forward(&seq_bac, 3).expect("bac forward");
    // If attention were permutation-equivariant, frame 2 (same token f2) would be identical
    // regardless of swapping frames 0 and 1. Relative positional encoding distinguishes d=1 vs d=2.
    let diff: f32 = out_abc[8..12]
        .iter()
        .zip(&out_bac[8..12])
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff > 1e-3,
        "relative positional encoding must break permutation equivariance (diff={diff})"
    );
}

#[test]
fn fastconformer_block_batchnorm_and_macaron_half_step_match_reference() {
    let cfg = FastConformerConfig {
        n_mels: 8,
        d_model: 2,
        n_layers: 1,
        n_heads: 1,
        ff_mult: 1,
        conv_kernel: 3,
        subsampling_factor: 8,
    };
    // Test 1: BatchNorm1d affine + running stats in ConvModule (with zero FFN and attn).
    let mut bw = zero_block_weights(cfg);
    // pw_in maps [x0, x1] -> [1.0, 2.0, 0.0, 0.0] (via bias; sigmoid(0)=0.5 -> gated=[0.5, 1.0])
    bw.conv.pw_in.bias = vec![1.0, 2.0, 0.0, 0.0];
    // depthwise conv center tap = 1.0 -> [0.5, 1.0]
    bw.conv.dw_weight = vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    // BatchNorm1d: mean=[0.5, 0.0], var=[4.0, 1.0], eps=0.00001 (approx sqrt(4)=2, sqrt(1)=1),
    // weight=[2.0, 3.0], bias=[1.0, -1.0]
    // ch0: (0.5 - 0.5)/sqrt(4+1e-5)*2 + 1 = 1.0 -> silu(1.0)
    // ch1: (1.0 - 0.0)/sqrt(1+1e-5)*3 - 1 = 2.0 -> silu(2.0)
    bw.conv.batch_norm = BatchNorm1dWeights {
        weight: vec![2.0, 3.0],
        bias: vec![1.0, -1.0],
        running_mean: vec![0.5, 0.0],
        running_var: vec![4.0, 1.0],
        eps: 1e-5,
    };
    bw.conv.pw_out = identity_linear(2);
    // Final LN with weight=1, bias=0 normalizes [x0 + silu(1), x1 + silu(2)].
    let block = FastConformerBlock::from_weights(cfg, bw).expect("bn block");
    let out = block.forward(&[0.0, 0.0], 1).expect("bn forward");
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let bn0 = 1.0_f32;
    let bn1 = 1.0_f32 / (1.0_f32 + 1e-5).sqrt() * 3.0 - 1.0;
    let (h0, h1) = (silu(bn0), silu(bn1));
    let mean = 0.5 * (h0 + h1);
    let var = 0.5 * ((h0 - mean).powi(2) + (h1 - mean).powi(2));
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    assert!((out[0] - (h0 - mean) * inv_std).abs() < 1e-4);
    assert!((out[1] - (h1 - mean) * inv_std).abs() < 1e-4);

    // Test 2: Macaron 0.5 FFN scaling — non-zero input [2.0, 0.0] + 0.5 * [-4.0, 0.0] = [0.0, 0.0].
    // A buggy 1.0 factor would produce [-2.0, 0.0] -> LayerNorm [-1.0, +1.0] (off by ~1.0).
    let mut bw2 = zero_block_weights(cfg);
    bw2.ffn1.down_proj.bias = vec![-4.0, 0.0];
    let block2 = FastConformerBlock::from_weights(cfg, bw2).expect("ffn1 block");
    let out2 = block2.forward(&[2.0, 0.0], 1).expect("ffn1 forward");
    assert!(out2[0].abs() < 1e-4 && out2[1].abs() < 1e-4);

    // Same non-vacuous 0.5 Macaron check on ffn2.
    let mut bw3 = zero_block_weights(cfg);
    bw3.ffn2.down_proj.bias = vec![-4.0, 0.0];
    let block3 = FastConformerBlock::from_weights(cfg, bw3).expect("ffn2 block");
    let out3 = block3.forward(&[2.0, 0.0], 1).expect("ffn2 forward");
    assert!(out3[0].abs() < 1e-4 && out3[1].abs() < 1e-4);
}

#[test]
fn encoder_forward_and_from_weights_are_deterministic_and_validated() {
    let cfg = FastConformerConfig::tiny_test();
    let encoder = FastConformerEncoder::new(cfg).expect("tiny_test encoder should build");
    let n_frames = 25;
    let mel: Vec<f32> = (0..n_frames * cfg.n_mels)
        .map(|idx| ((idx % 19) as f32 - 9.0) * 0.1)
        .collect();

    let (first_out, first_frames) = encoder.forward(&mel, n_frames).expect("first forward");
    let (second_out, second_frames) = encoder.forward(&mel, n_frames).expect("second forward");
    assert_eq!(first_frames, 4);
    assert_eq!(first_frames, second_frames);
    assert_eq!(first_out.len(), first_frames * cfg.d_model);
    assert_eq!(first_out, second_out);
    assert!(first_out.iter().all(|val| val.is_finite()));

    // Validate FastConformerEncoder::from_weights rejects layer count mismatch and NaN weights.
    let small_cfg = FastConformerConfig {
        n_mels: 8,
        d_model: 2,
        n_layers: 1,
        n_heads: 1,
        ff_mult: 1,
        conv_kernel: 3,
        subsampling_factor: 8,
    };
    let good_sub = ConvSubsamplingWeights {
        stage0: Conv2dStageWeights {
            in_channels: 1,
            out_channels: 2,
            weight: vec![0.1; 18],
            bias: vec![0.0; 2],
        },
        stage1: DwSepConv2dWeights {
            in_channels: 2,
            out_channels: 2,
            dw_weight: vec![0.1; 18],
            dw_bias: vec![0.0; 2],
            pw: identity_linear(2),
        },
        stage2: DwSepConv2dWeights {
            in_channels: 2,
            out_channels: 2,
            dw_weight: vec![0.1; 18],
            dw_bias: vec![0.0; 2],
            pw: identity_linear(2),
        },
        out_proj: identity_linear(2),
    };
    let enc_w = FastConformerEncoderWeights {
        subsampling: good_sub.clone(),
        layers: vec![zero_block_weights(small_cfg)],
        final_norm: unit_ln(2),
    };
    let loaded = FastConformerEncoder::from_weights(small_cfg, enc_w).expect("valid encoder load");
    let (loaded_out, loaded_frames) = loaded.forward(&vec![0.2; 8 * 8], 8).expect("loaded fwd");
    assert_eq!(loaded_frames, 1);
    assert_eq!(loaded_out.len(), 2);

    // Wrong layer count rejected.
    let bad_layers = FastConformerEncoderWeights {
        subsampling: good_sub.clone(),
        layers: vec![],
        final_norm: unit_ln(2),
    };
    assert!(FastConformerEncoder::from_weights(small_cfg, bad_layers).is_err());

    // NaN weight rejected.
    let mut nan_sub = good_sub.clone();
    nan_sub.stage0.weight[0] = f32::NAN;
    let bad_nan = FastConformerEncoderWeights {
        subsampling: nan_sub,
        layers: vec![zero_block_weights(small_cfg)],
        final_norm: unit_ln(2),
    };
    assert!(FastConformerEncoder::from_weights(small_cfg, bad_nan).is_err());

    // Invalid BatchNorm1dWeights (negative running_var and non-positive eps) rejected.
    let mut neg_var_blk = zero_block_weights(small_cfg);
    neg_var_blk.conv.batch_norm.running_var = vec![-1.0, 1.0];
    assert!(FastConformerEncoder::from_weights(
        small_cfg,
        FastConformerEncoderWeights {
            subsampling: good_sub.clone(),
            layers: vec![neg_var_blk],
            final_norm: unit_ln(2),
        }
    )
    .is_err());
    let mut zero_eps_blk = zero_block_weights(small_cfg);
    zero_eps_blk.conv.batch_norm.eps = 0.0;
    assert!(FastConformerEncoder::from_weights(
        small_cfg,
        FastConformerEncoderWeights {
            subsampling: good_sub,
            layers: vec![zero_eps_blk],
            final_norm: unit_ln(2),
        }
    )
    .is_err());
}

#[test]
fn invalid_configs_overflows_and_non_finite_inputs_are_refused() {
    let base = FastConformerConfig::tiny_test();
    let bad_configs = [
        FastConformerConfig { n_mels: 0, ..base },
        FastConformerConfig { d_model: 0, ..base },
        FastConformerConfig {
            n_layers: 0,
            ..base
        },
        FastConformerConfig { n_heads: 0, ..base },
        FastConformerConfig { n_heads: 3, ..base },
        FastConformerConfig { ff_mult: 0, ..base },
        FastConformerConfig {
            conv_kernel: 0,
            ..base
        },
        FastConformerConfig {
            conv_kernel: 4,
            ..base
        },
        FastConformerConfig {
            subsampling_factor: 4,
            ..base
        },
        FastConformerConfig {
            d_model: usize::MAX / 2,
            n_heads: 1,
            ..base
        },
    ];
    for cfg in bad_configs {
        assert!(cfg.validate().is_err());
        assert!(FastConformerEncoder::new(cfg).is_err());
    }

    let sub = ConvSubsampling8x::new(base.n_mels, base.d_model).expect("sub");
    assert!(sub.forward(&[], 0).is_err());
    assert!(sub.forward(&[0.0; 10], 2).is_err());
    assert!(sub.forward(&[0.0; 16], usize::MAX).is_err());
    let mut nan_mel = vec![0.1_f32; 8 * base.n_mels];
    nan_mel[3] = f32::NAN;
    assert!(sub.forward(&nan_mel, 8).is_err());
    let mut inf_mel = vec![0.1_f32; 8 * base.n_mels];
    inf_mel[5] = f32::INFINITY;
    assert!(sub.forward(&inf_mel, 8).is_err());

    let encoder = FastConformerEncoder::new(base).expect("base encoder");
    assert!(encoder.forward(&[], 0).is_err());
    assert!(encoder.forward(&nan_mel, 8).is_err());
    assert!(encoder.forward(&inf_mel, 8).is_err());

    let block = FastConformerBlock::new(base, 1).expect("base block");
    assert!(block.forward(&[], 0).is_err());
    assert!(block.forward(&[0.0; 5], 1).is_err());
    assert!(block.forward(&[0.0; 16], usize::MAX).is_err());
    let mut nan_blk = vec![0.1_f32; base.d_model];
    nan_blk[0] = f32::NAN;
    assert!(block.forward(&nan_blk, 1).is_err());
    let mut inf_blk = vec![0.1_f32; base.d_model];
    inf_blk[1] = f32::NEG_INFINITY;
    assert!(block.forward(&inf_blk, 1).is_err());
}
