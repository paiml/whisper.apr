use super::{ConvSubsampling8x, FastConformerBlock, FastConformerConfig, FastConformerEncoder};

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
fn subsampled_len_computes_exact_8x_reduction() {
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

    let sub = ConvSubsampling8x::new(16, 16).expect("valid 8x subsampling config");
    for input_frames in [1_usize, 7, 8, 9, 16, 25] {
        let mel: Vec<f32> = (0..input_frames * 16)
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

#[test]
fn encoder_forward_produces_finite_exact_shape_on_tiny_test() {
    let cfg = FastConformerConfig::tiny_test();
    let encoder = FastConformerEncoder::new(cfg).expect("tiny_test encoder should build");
    let n_frames = 25;
    let mel: Vec<f32> = (0..n_frames * cfg.n_mels)
        .map(|idx| ((idx % 19) as f32 - 9.0) * 0.1)
        .collect();

    let (hidden, out_frames) = encoder
        .forward(&mel, n_frames)
        .expect("tiny_test forward should succeed");
    assert_eq!(out_frames, ConvSubsampling8x::subsampled_len(n_frames));
    assert_eq!(out_frames, 4);
    assert_eq!(hidden.len(), out_frames * cfg.d_model);
    assert!(hidden.iter().all(|val| val.is_finite()));
    assert!(hidden.iter().any(|&val| val.abs() > 1e-6));
}

#[test]
fn encoder_forward_is_deterministic_across_repeated_calls() {
    let cfg = FastConformerConfig::tiny_test();
    let encoder = FastConformerEncoder::new(cfg).expect("tiny_test encoder should build");
    let n_frames = 17;
    let mel: Vec<f32> = (0..n_frames * cfg.n_mels)
        .map(|idx| ((idx % 11) as f32 - 5.0) * 0.15)
        .collect();

    let (first_out, first_frames) = encoder
        .forward(&mel, n_frames)
        .expect("first forward pass should succeed");
    let (second_out, second_frames) = encoder
        .forward(&mel, n_frames)
        .expect("second forward pass should succeed");
    assert_eq!(first_frames, second_frames);
    assert_eq!(first_out, second_out);
}

#[test]
fn invalid_configs_and_inputs_are_refused() {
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
    ];
    for cfg in bad_configs {
        assert!(cfg.validate().is_err());
        assert!(FastConformerEncoder::new(cfg).is_err());
    }

    let encoder = FastConformerEncoder::new(base).expect("base encoder should build");
    assert!(encoder.forward(&[], 0).is_err());
    assert!(encoder.forward(&[0.0; 10], 2).is_err());

    let mut nan_mel = vec![0.1_f32; 8 * base.n_mels];
    nan_mel[3] = f32::NAN;
    assert!(encoder.forward(&nan_mel, 8).is_err());

    let mut inf_mel = vec![0.1_f32; 8 * base.n_mels];
    inf_mel[5] = f32::INFINITY;
    assert!(encoder.forward(&inf_mel, 8).is_err());

    let block = FastConformerBlock::new(base, 1).expect("base block should build");
    assert!(block.forward(&[], 0).is_err());
    assert!(block.forward(&[0.0; 5], 1).is_err());
}
