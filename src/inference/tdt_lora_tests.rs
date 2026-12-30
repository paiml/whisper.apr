use super::*;

#[test]
fn test_rnnt_forward_backward_finite_difference_gradient() {
    let t_len = 3;
    let targets = [1_usize, 2];
    let vocab_size = 4;
    let blank_id = 0;
    let u_states = targets.len() + 1;
    let mut log_probs = vec![0.0_f32; t_len * u_states * vocab_size];
    for (idx, slot) in log_probs.iter_mut().enumerate() {
        let raw = ((idx as f32) * 0.37).sin() * 0.6 - 1.2;
        *slot = raw;
    }

    let (loss, grad) =
        rnnt_forward_backward(&log_probs, t_len, &targets, vocab_size, blank_id).unwrap();
    assert!(loss.is_finite());
    assert_eq!(grad.len(), log_probs.len());

    let eps = 1e-3_f32;
    for idx in 0..log_probs.len() {
        let mut plus = log_probs.clone();
        let mut minus = log_probs.clone();
        plus[idx] += eps;
        minus[idx] -= eps;
        let (loss_plus, _) =
            rnnt_forward_backward(&plus, t_len, &targets, vocab_size, blank_id).unwrap();
        let (loss_minus, _) =
            rnnt_forward_backward(&minus, t_len, &targets, vocab_size, blank_id).unwrap();
        let numerical = (loss_plus - loss_minus) / (2.0 * eps);
        let diff = (grad[idx] - numerical).abs();
        assert!(
            diff < 1e-3,
            "grad mismatch at idx {idx}: analytical={} numerical={} diff={diff}",
            grad[idx],
            numerical
        );
    }
}

#[test]
fn test_rnnt_empty_targets_and_validation() {
    let log_probs = [-0.2_f32, -1.5, -0.3, -1.2];
    let (loss, grad) = rnnt_forward_backward(&log_probs, 2, &[], 2, 0).unwrap();
    assert!((loss - 0.5).abs() < 1e-6);
    assert!((grad[0] + 1.0).abs() < 1e-6);
    assert!((grad[2] + 1.0).abs() < 1e-6);
    assert_eq!(grad[1], 0.0);
    assert_eq!(grad[3], 0.0);

    assert!(rnnt_forward_backward(&log_probs, 0, &[], 2, 0).is_err());
    assert!(rnnt_forward_backward(&log_probs, 2, &[0], 2, 0).is_err());
    assert!(rnnt_forward_backward(&log_probs, 2, &[3], 2, 0).is_err());
}

#[test]
fn test_lora_zero_init_exact_identity() {
    let adapter = TransducerLoraAdapter::new("speaker-a", 4, 3, 2, 8.0).unwrap();
    let input = [1.25_f32, -0.5, 2.0, 0.75];
    let base_out = [0.1_f32, -0.2, 0.3];
    let out = adapter.apply_residual(&input, &base_out);
    assert_eq!(out, base_out);
    for (lhs, rhs) in out.iter().zip(base_out.iter()) {
        assert_eq!((lhs - rhs).abs(), 0.0);
    }
}

#[test]
fn test_lora_nonzero_residual_scaling_linearity() {
    let mut adapter_a = TransducerLoraAdapter::new("speaker-a", 3, 2, 2, 4.0).unwrap();
    adapter_a.down = vec![1.0, 0.5, -0.5, 1.0, 0.25, -0.75];
    adapter_a.up = vec![0.5, -0.25, 0.75, 0.5];

    let mut adapter_b = adapter_a.clone();
    adapter_b.alpha = 12.0; // 3x scale

    let input = [2.0_f32, -1.0, 0.5];
    let base_out = [0.25_f32, -0.5];
    let out_a = adapter_a.apply_residual(&input, &base_out);
    let out_b = adapter_b.apply_residual(&input, &base_out);

    for idx in 0..base_out.len() {
        let delta_a = out_a[idx] - base_out[idx];
        let delta_b = out_b[idx] - base_out[idx];
        assert!(delta_a.abs() > 1e-4);
        assert!((delta_b - 3.0 * delta_a).abs() < 1e-5);
    }
}

#[test]
fn test_ste_int4_fake_quant_bounds_and_roundtrip() {
    let weights = [-0.7_f32, -0.31, 0.0, 0.42, 0.7, 1.4, -0.65, 0.21];
    let quant = ste_int4_fake_quant(&weights, 4);
    assert_eq!(quant.len(), weights.len());
    for (group_w, group_q) in weights.chunks(4).zip(quant.chunks(4)) {
        let max_abs = group_w.iter().fold(0.0_f32, |acc, &val| acc.max(val.abs()));
        let scale = max_abs / 7.0;
        for (&orig, &deq) in group_w.iter().zip(group_q.iter()) {
            assert!(deq.is_finite());
            assert!(deq.abs() <= max_abs + 1e-6);
            assert!((deq - orig).abs() <= 0.5 * scale + 1e-5);
            let level = (deq / scale).round();
            assert!((-7.0..=7.0).contains(&level));
        }
    }
    let zeros = ste_int4_fake_quant(&[0.0_f32; 4], 4);
    assert_eq!(zeros, vec![0.0; 4]);
}

#[test]
fn test_speaker_adapter_isolation() {
    let speaker_a = TransducerLoraAdapter::new("speaker-a", 4, 3, 2, 4.0).unwrap();
    let speaker_b = TransducerLoraAdapter::new("speaker-b", 4, 3, 2, 4.0).unwrap();
    assert_ne!(speaker_a.speaker_id, speaker_b.speaker_id);
    assert_ne!(speaker_a.down, speaker_b.down);

    let mut speaker_a_tuned = speaker_a;
    speaker_a_tuned.up = vec![0.5, -0.25, 0.1, 0.2, 0.3, -0.4];
    let input = [1.0_f32, -0.5, 0.25, 0.75];
    let base_out = [0.0_f32; 3];
    let out_speaker_a = speaker_a_tuned.apply_residual(&input, &base_out);
    let out_speaker_b = speaker_b.apply_residual(&input, &base_out);
    assert_ne!(out_speaker_a, out_speaker_b);
    assert_eq!(out_speaker_b, base_out);
}
