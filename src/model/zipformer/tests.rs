#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use super::{swoosh_l, swoosh_r, ZipformerConfig, ZipformerEncoder};

fn synth_mel(n_frames: usize, n_mels: usize) -> Vec<Vec<f32>> {
    (0..n_frames)
        .map(|frame_idx| {
            (0..n_mels)
                .map(|bin_idx| {
                    let phase = ((frame_idx * 7 + bin_idx * 3) % 19) as f32;
                    (phase - 9.0) * 0.1
                })
                .collect()
        })
        .collect()
}

#[test]
fn config_presets_validate() {
    let small = ZipformerConfig::icefall_streaming_small();
    assert_eq!(small.n_mels, 80);
    assert_eq!(small.d_model, 256);
    assert_eq!(small.downsampling_factors, vec![1, 2, 4, 8, 4, 2]);
    assert!((small.frame_shift_secs - 0.04).abs() < 1e-6);
    assert!(small.validate().is_ok());

    let tiny = ZipformerConfig::tiny_test();
    assert!(tiny.validate().is_ok());
}

#[test]
fn invalid_configs_are_refused() {
    let mut zero_mels = ZipformerConfig::tiny_test();
    zero_mels.n_mels = 0;
    assert!(zero_mels.validate().is_err());
    assert!(ZipformerEncoder::new(zero_mels).is_err());

    let mut zero_dim = ZipformerConfig::tiny_test();
    zero_dim.d_model = 0;
    assert!(zero_dim.validate().is_err());

    let mut overflow_mels = ZipformerConfig::tiny_test();
    overflow_mels.n_mels = usize::MAX;
    overflow_mels.d_model = 2;
    assert!(overflow_mels.validate().is_err());

    let mut overflow_dim = ZipformerConfig::tiny_test();
    overflow_dim.d_model = usize::MAX;
    assert!(overflow_dim.validate().is_err());

    let mut empty_factors = ZipformerConfig::tiny_test();
    empty_factors.downsampling_factors.clear();
    assert!(empty_factors.validate().is_err());

    let mut zero_factor = ZipformerConfig::tiny_test();
    zero_factor.downsampling_factors = vec![1, 0, 2];
    assert!(zero_factor.validate().is_err());

    let mut bad_shift = ZipformerConfig::tiny_test();
    bad_shift.frame_shift_secs = 0.0;
    assert!(bad_shift.validate().is_err());

    let mut nan_shift = ZipformerConfig::tiny_test();
    nan_shift.frame_shift_secs = f32::NAN;
    assert!(nan_shift.validate().is_err());
}

#[test]
fn swoosh_activations_exact_reference_and_nan_propagation() {
    // Exact reference points:
    // swoosh_r(x) = ln(1 + exp(x - 1)) - 0.08 * x - 0.31326168
    // swoosh_l(x) = ln(1 + exp(x - 4)) - 0.08 * x - 0.035
    let r_cases: [(f32, f32); 6] = [
        (-100.0, 8.0 - 0.313_261_68),
        (-1.0, 0.126_928_01 + 0.08 - 0.313_261_68),
        (0.0, 0.313_261_69 - 0.313_261_68),
        (1.0, 0.693_147_18 - 0.08 - 0.313_261_68),
        (20.0, 19.0 - 1.6 - 0.313_261_68),
        (100.0, 99.0 - 8.0 - 0.313_261_68),
    ];
    for (x, expected) in r_cases {
        let got = swoosh_r(x);
        assert!(got.is_finite(), "swoosh_r({x}) was non-finite: {got}");
        assert!(
            (got - expected).abs() < 1e-4,
            "swoosh_r({x}) = {got}, expected {expected}"
        );
    }

    let l_cases: [(f32, f32); 5] = [
        (-100.0, 8.0 - 0.035),
        (0.0, 0.018_149_93 - 0.035),
        (4.0, 0.693_147_18 - 0.32 - 0.035),
        (20.0, 16.0 - 1.6 - 0.035),
        (100.0, 96.0 - 8.0 - 0.035),
    ];
    for (x, expected) in l_cases {
        let got = swoosh_l(x);
        assert!(got.is_finite(), "swoosh_l({x}) was non-finite: {got}");
        assert!(
            (got - expected).abs() < 1e-4,
            "swoosh_l({x}) = {got}, expected {expected}"
        );
    }

    // NaN must propagate and never be silently swallowed.
    assert!(swoosh_r(f32::NAN).is_nan());
    assert!(swoosh_l(f32::NAN).is_nan());
}

#[test]
fn output_frames_exact_2x_reduction() {
    let enc = ZipformerEncoder::new(ZipformerConfig::tiny_test()).expect("valid tiny_test config");
    assert_eq!(enc.output_frames(0), 0);
    assert_eq!(enc.output_frames(1), 1);
    assert_eq!(enc.output_frames(2), 1);
    assert_eq!(enc.output_frames(3), 2);
    assert_eq!(enc.output_frames(16), 8);
    assert_eq!(enc.output_frames(17), 9);
    assert_eq!(enc.output_frames(100), 50);
}

#[test]
fn forward_shape_finiteness_determinism_and_non_triviality() {
    let cfg = ZipformerConfig::tiny_test();
    let enc = ZipformerEncoder::new(cfg.clone()).expect("valid tiny_test config");
    assert_eq!(enc.config(), &cfg);

    for n_frames in [1_usize, 5, 16, 19] {
        let mel = synth_mel(n_frames, cfg.n_mels);
        let out_a = enc.forward(&mel).expect("forward should succeed");
        let out_b = enc.forward(&mel).expect("repeated forward should succeed");
        assert_eq!(out_a.len(), enc.output_frames(n_frames));
        assert!(out_a.iter().all(|frame| frame.len() == cfg.d_model));
        assert!(out_a.iter().flatten().all(|val| val.is_finite()));
        assert_eq!(out_a, out_b);
        assert!(
            out_a.iter().flatten().any(|val| val.abs() > 1e-6),
            "output must be non-trivial"
        );
    }

    // Distinct mel inputs must produce distinct encoder representations.
    let mel_a = synth_mel(8, cfg.n_mels);
    let mel_b: Vec<Vec<f32>> = mel_a
        .iter()
        .map(|f| f.iter().map(|&v| -v + 0.5).collect())
        .collect();
    let out_a = enc.forward(&mel_a).expect("mel_a forward should succeed");
    let out_b = enc.forward(&mel_b).expect("mel_b forward should succeed");
    assert_ne!(out_a, out_b);
}

#[test]
fn forward_refuses_bad_shapes_and_non_finite_values() {
    let cfg = ZipformerConfig::tiny_test();
    let enc = ZipformerEncoder::new(cfg.clone()).expect("valid tiny_test config");

    assert!(enc.forward(&[]).is_err());

    let wrong_width = vec![vec![0.0_f32; cfg.n_mels + 1]; 4];
    assert!(enc.forward(&wrong_width).is_err());

    let mut with_nan = synth_mel(4, cfg.n_mels);
    with_nan[2][3] = f32::NAN;
    assert!(enc.forward(&with_nan).is_err());

    let mut with_inf = synth_mel(4, cfg.n_mels);
    with_inf[1][0] = f32::INFINITY;
    assert!(enc.forward(&with_inf).is_err());

    let mut with_neg_inf = synth_mel(4, cfg.n_mels);
    with_neg_inf[0][0] = f32::NEG_INFINITY;
    assert!(enc.forward(&with_neg_inf).is_err());

    // Extreme finite inputs that overflow intermediate dot products must fail closed.
    let huge = vec![vec![f32::MAX; cfg.n_mels]; 4];
    assert!(enc.forward(&huge).is_err());
}
