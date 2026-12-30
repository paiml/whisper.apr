use super::*;

fn sine_wave(freq_hz: f32, sample_rate: usize, num_samples: usize) -> Vec<f32> {
    (0..num_samples)
        .map(|idx| (2.0 * PI * freq_hz * idx as f32 / sample_rate as f32).sin())
        .collect()
}

fn peak_mel_bin(extractor: &NemoMelExtractor, freq_hz: f32) -> usize {
    let audio = sine_wave(freq_hz, extractor.config().sample_rate, 3200);
    let (features, n_frames) = extractor.extract_raw(&audio).unwrap();
    let n_mels = extractor.config().n_mels;
    let mid_frame = n_frames / 2;
    let frame = &features[mid_frame * n_mels..(mid_frame + 1) * n_mels];
    frame
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(idx, _)| idx)
}

#[test]
fn test_silence_produces_finite_normalized_output() {
    let extractor = NemoMelExtractor::new(NemoMelConfig::parakeet_128()).unwrap();
    let silence = vec![0.0_f32; 1600];
    let (features, n_frames) = extractor.extract(&silence).unwrap();
    assert_eq!(n_frames, 11);
    assert_eq!(features.len(), n_frames * 128);
    assert!(features.iter().all(|val| val.is_finite()));
    assert!(features.iter().all(|val| val.abs() < 1e-6));
}

#[test]
fn test_sine_440hz_vs_1khz_peak_bin_separation() {
    let extractor = NemoMelExtractor::new(NemoMelConfig::parakeet_128()).unwrap();
    let bin_440 = peak_mel_bin(&extractor, 440.0);
    let bin_1000 = peak_mel_bin(&extractor, 1000.0);
    assert!(
        bin_1000 > bin_440 + 5,
        "expected 1 kHz mel bin ({bin_1000}) well above 440 Hz mel bin ({bin_440})"
    );
}

#[test]
fn test_per_feature_normalization_mean_zero_std_one() {
    let extractor = NemoMelExtractor::new(NemoMelConfig::parakeet_128()).unwrap();
    let mut state: u32 = 0x1234_5678;
    let samples: Vec<f32> = (0..8000)
        .map(|idx| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (state >> 8) as f32 / (1_u32 << 24) as f32 * 2.0 - 1.0;
            let env = 0.2 + 0.8 * (4.0 * PI * idx as f32 / 16_000.0).sin().abs();
            noise * env
        })
        .collect();
    let (features, n_frames) = extractor.extract(&samples).unwrap();
    let n_mels = extractor.config().n_mels;
    assert!(n_frames > 20);
    for mel_idx in 0..n_mels {
        let mut mean = 0.0_f32;
        for frame_idx in 0..n_frames {
            mean += features[frame_idx * n_mels + mel_idx];
        }
        mean /= n_frames as f32;
        let mut var = 0.0_f32;
        for frame_idx in 0..n_frames {
            let diff = features[frame_idx * n_mels + mel_idx] - mean;
            var += diff * diff;
        }
        let std = (var / n_frames as f32).sqrt();
        assert!(mean.abs() < 1e-4, "mel {mel_idx} mean={mean}");
        assert!((std - 1.0).abs() < 1e-2, "mel {mel_idx} std={std}");
    }
}

#[test]
fn test_extract_is_deterministic() {
    let extractor = NemoMelExtractor::new(NemoMelConfig::parakeet_128()).unwrap();
    let wave = sine_wave(440.0, 16_000, 3200);
    let first = extractor.extract(&wave).unwrap();
    let second = extractor.extract(&wave).unwrap();
    assert_eq!(first, second);
}

#[test]
fn test_invalid_configs_and_inputs_refused() {
    let mut non_pow2 = NemoMelConfig::parakeet_128();
    non_pow2.n_fft = 400;
    assert!(NemoMelExtractor::new(non_pow2).is_err());

    let mut bad_win = NemoMelConfig::parakeet_128();
    bad_win.win_len = 600;
    assert!(NemoMelExtractor::new(bad_win).is_err());

    let mut bad_fmax = NemoMelConfig::parakeet_128();
    bad_fmax.fmax = 9000.0;
    assert!(NemoMelExtractor::new(bad_fmax).is_err());

    let mut bad_guard = NemoMelConfig::parakeet_128();
    bad_guard.log_zero_guard = 0.0;
    assert!(NemoMelExtractor::new(bad_guard).is_err());

    let extractor = NemoMelExtractor::new(NemoMelConfig::parakeet_128()).unwrap();
    assert!(extractor.extract(&[]).is_err());
    assert!(extractor.extract(&[0.0, f32::NAN, 0.1]).is_err());
}

#[test]
fn test_large_finite_audio_does_not_produce_nan() {
    let extractor = NemoMelExtractor::new(NemoMelConfig::parakeet_128()).unwrap();
    let loud: Vec<f32> = (0..1600)
        .map(|idx| if idx % 2 == 0 { 1e20_f32 } else { -1e20_f32 })
        .collect();
    let (feats, n_frames) = extractor.extract(&loud).unwrap();
    assert!(n_frames > 0);
    assert!(feats.iter().all(|val| val.is_finite()));
}

#[test]
fn test_normalize_per_feature_uses_bessel_ddof1() {
    let mut feats = vec![1.0_f32, 3.0];
    dsp::normalize_per_feature(&mut feats, 2, 1, 0.0);
    // Mean = 2.0, sample std (ddof=1) = sqrt(((1-2)^2 + (3-2)^2) / 1) = sqrt(2).
    let expected = 1.0_f32 / 2.0_f32.sqrt();
    assert!((feats[0] + expected).abs() < 1e-5);
    assert!((feats[1] - expected).abs() < 1e-5);
}

#[test]
fn test_normalize_per_feature_guards_non_positive_and_non_finite_eps() {
    for eps in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut feats = vec![3.5_f32; 6];
        dsp::normalize_per_feature(&mut feats, 3, 2, eps);
        assert!(
            feats.iter().all(|val| val.is_finite() && val.abs() < 1e-6),
            "constant frames with eps={eps} must stay finite and zero"
        );
    }
}
