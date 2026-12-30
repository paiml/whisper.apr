use super::*;

#[test]
fn tdt_logspace_forward_backward_matches_finite_differences_without_nan() {
    let (t_len, targets, vocab_size, durations, blank_id) =
        (4, [1_usize, 2], 4, [0_usize, 1, 2], 0);
    let u_states = targets.len() + 1;
    let tok_lp: Vec<f32> = (0..t_len * u_states * vocab_size)
        .map(|i| -(((i as f32) * 0.37).sin().abs() * 0.6 + 0.5))
        .collect();
    let dur_lp: Vec<f32> = (0..t_len * u_states * durations.len())
        .map(|i| -(((i as f32) * 0.53).cos().abs() * 0.5 + 0.4))
        .collect();

    let out = tdt_forward_backward(
        &tok_lp, &dur_lp, t_len, &targets, vocab_size, &durations, blank_id,
    )
    .unwrap();
    assert!(out.loss.is_finite() && out.loss >= 0.0);
    assert!(out.token_grad.iter().all(|v| v.is_finite()));
    assert!(out.dur_grad.iter().all(|v| v.is_finite()));

    let eps = 1e-3_f32;
    for idx in 0..tok_lp.len() {
        let (mut p, mut m) = (tok_lp.clone(), tok_lp.clone());
        p[idx] += eps;
        m[idx] -= eps;
        let lp = tdt_forward_backward(
            &p, &dur_lp, t_len, &targets, vocab_size, &durations, blank_id,
        )
        .unwrap()
        .loss;
        let lm = tdt_forward_backward(
            &m, &dur_lp, t_len, &targets, vocab_size, &durations, blank_id,
        )
        .unwrap()
        .loss;
        assert!((out.token_grad[idx] - (lp - lm) / (2.0 * eps)).abs() < 2e-3);
    }
    for idx in 0..dur_lp.len() {
        let (mut p, mut m) = (dur_lp.clone(), dur_lp.clone());
        p[idx] += eps;
        m[idx] -= eps;
        let lp = tdt_forward_backward(
            &tok_lp, &p, t_len, &targets, vocab_size, &durations, blank_id,
        )
        .unwrap()
        .loss;
        let lm = tdt_forward_backward(
            &tok_lp, &m, t_len, &targets, vocab_size, &durations, blank_id,
        )
        .unwrap()
        .loss;
        assert!((out.dur_grad[idx] - (lp - lm) / (2.0 * eps)).abs() < 2e-3);
    }
    // Positive log-probs must be refused (prevents negative loss and +Inf->NaN).
    let mut bad_tok = tok_lp;
    bad_tok[0] = 0.25;
    assert!(tdt_forward_backward(
        &bad_tok, &dur_lp, t_len, &targets, vocab_size, &durations, blank_id
    )
    .is_err());
}

#[test]
fn test_rnnt_forward_backward_finite_difference_gradient() {
    let (t_len, targets, vocab_size, blank_id) = (3, [1_usize, 2], 4, 0);
    let u_states = targets.len() + 1;
    let log_probs: Vec<f32> = (0..t_len * u_states * vocab_size)
        .map(|idx| ((idx as f32) * 0.37).sin() * 0.6 - 1.2)
        .collect();
    let (loss, grad) =
        rnnt_forward_backward(&log_probs, t_len, &targets, vocab_size, blank_id).unwrap();
    assert!(loss.is_finite());
    assert_eq!(grad.len(), log_probs.len());

    let eps = 1e-3_f32;
    for idx in 0..log_probs.len() {
        let (mut plus, mut minus) = (log_probs.clone(), log_probs.clone());
        plus[idx] += eps;
        minus[idx] -= eps;
        let (lp, _) = rnnt_forward_backward(&plus, t_len, &targets, vocab_size, blank_id).unwrap();
        let (lm, _) = rnnt_forward_backward(&minus, t_len, &targets, vocab_size, blank_id).unwrap();
        assert!((grad[idx] - (lp - lm) / (2.0 * eps)).abs() < 1e-3);
    }
}

#[test]
fn test_tdt_terminal_non_blank_emission_and_overflow_safe_durations() {
    let (t_len, targets, vocab_size, durations, blank_id) = (1, [1_usize], 3, [1_usize], 0);
    let tok_lp = [-1.1_f32, -0.4, -2.0, -0.7, -1.5, -1.8];
    let dur_lp = [-0.6_f32, -0.9];
    let out = tdt_forward_backward(
        &tok_lp, &dur_lp, t_len, &targets, vocab_size, &durations, blank_id,
    )
    .unwrap();
    assert!(out.loss.is_finite() && (out.loss - 1.0).abs() < 1e-5);
    let eps = 1e-3_f32;
    for idx in 0..tok_lp.len() {
        let (mut p, mut m) = (tok_lp, tok_lp);
        p[idx] += eps;
        m[idx] -= eps;
        let lp = tdt_forward_backward(&p, &dur_lp, t_len, &targets, vocab_size, &durations, 0)
            .unwrap()
            .loss;
        let lm = tdt_forward_backward(&m, &dur_lp, t_len, &targets, vocab_size, &durations, 0)
            .unwrap()
            .loss;
        assert!((out.token_grad[idx] - (lp - lm) / (2.0 * eps)).abs() < 2e-3);
    }
    for idx in 0..dur_lp.len() {
        let (mut p, mut m) = (dur_lp, dur_lp);
        p[idx] += eps;
        m[idx] -= eps;
        let lp = tdt_forward_backward(&tok_lp, &p, t_len, &targets, vocab_size, &durations, 0)
            .unwrap()
            .loss;
        let lm = tdt_forward_backward(&tok_lp, &m, t_len, &targets, vocab_size, &durations, 0)
            .unwrap()
            .loss;
        assert!((out.dur_grad[idx] - (lp - lm) / (2.0 * eps)).abs() < 2e-3);
    }
    let big_durs = [1_usize, usize::MAX];
    let tok_big = vec![-0.8_f32; 2 * 2 * 3];
    let dur_big = vec![-0.5_f32; 2 * 2 * 2];
    let big_out = tdt_forward_backward(&tok_big, &dur_big, 2, &[1], 3, &big_durs, 0).unwrap();
    assert!(big_out.loss.is_finite());
    assert!(big_out.token_grad.iter().all(|v| v.is_finite()));
    assert!(big_out.dur_grad.iter().all(|v| v.is_finite()));
}

#[test]
fn test_tdt_extreme_negative_log_probs_grads_stay_finite() {
    let (t_len, targets, vocab_size, durations, blank_id) = (3, [1_usize, 2], 4, [0, 1, 2], 0);
    let states = t_len * (targets.len() + 1);
    for fill in [-1e30_f32, -100.0_f32] {
        let mut tok_lp = vec![fill; states * vocab_size];
        let mut dur_lp = vec![fill; states * durations.len()];
        if fill > -1e10 {
            tok_lp[1] = -80.0;
            dur_lp[0] = -80.0;
        }
        let out = tdt_forward_backward(
            &tok_lp, &dur_lp, t_len, &targets, vocab_size, &durations, blank_id,
        )
        .unwrap();
        assert!(out.loss.is_finite());
        assert!(out.token_grad.iter().all(|v| v.is_finite()));
        assert!(out.dur_grad.iter().all(|v| v.is_finite()));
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

    assert!(rnnt_forward_backward(&[0.1_f32, -1.0], 1, &[], 2, 0).is_err());
    assert!(rnnt_forward_backward(&log_probs, 0, &[], 2, 0).is_err());
    assert!(rnnt_forward_backward(&log_probs, 2, &[0], 2, 0).is_err());
    assert!(rnnt_forward_backward(&log_probs, 2, &[3], 2, 0).is_err());
}

#[test]
fn lora_zero_init_produces_bit_identical_logits_to_base() {
    let adapter = TransducerLoraAdapter::new("speaker-a", 4, 3, 2, 8.0).unwrap();
    assert_eq!(
        (adapter.in_dim(), adapter.out_dim(), adapter.rank()),
        (4, 3, 2)
    );
    let input = [1.25_f32, -0.5, 2.0, 0.75];
    let base_out = [0.1_f32, -0.2, 0.3];
    let out = adapter.apply_residual(&input, &base_out).unwrap();
    assert_eq!(out, base_out);
    // Shape mismatch must fail closed.
    assert!(adapter.apply_residual(&[1.0_f32; 2], &base_out).is_err());
    assert!(adapter.apply_residual(&input, &[0.0_f32; 2]).is_err());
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
    let out_a = adapter_a.apply_residual(&input, &base_out).unwrap();
    let out_b = adapter_b.apply_residual(&input, &base_out).unwrap();

    for idx in 0..base_out.len() {
        let delta_a = out_a[idx] - base_out[idx];
        let delta_b = out_b[idx] - base_out[idx];
        assert!(delta_a.abs() > 1e-4);
        assert!((delta_b - 3.0 * delta_a).abs() < 1e-5);
    }
}

#[test]
fn ste_int4_fake_quant_stays_in_signed_4bit_bounds_and_handles_zero_block() {
    let weights = [-0.7_f32, -0.31, 0.0, 0.42, 0.7, 1.4, -0.65, 0.21];
    let quant = ste_int4_fake_quant(&weights, 4).unwrap();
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
    assert_eq!(ste_int4_fake_quant(&[0.0_f32; 4], 4).unwrap(), vec![0.0; 4]);
    assert!(ste_int4_fake_quant(&weights, 0).is_err());
    assert!(ste_int4_fake_quant(&[1.0_f32, f32::NAN, 0.5, 0.2], 4).is_err());
}

#[test]
fn speaker_split_is_lesson_disjoint_and_adapter_does_not_mutate_base() {
    let takes = [
        ("t1", "lesson-1"),
        ("t2", "lesson-1"),
        ("t3", "lesson-2"),
        ("t4", "lesson-3"),
    ];
    let (train, holdout) = split_lesson_grouped_takes(&takes, 1).unwrap();
    assert_eq!(train, vec!["t1", "t2", "t3"]);
    assert_eq!(holdout, vec!["t4"]);
    assert!(split_lesson_grouped_takes(&takes, 0).is_err());
    assert!(split_lesson_grouped_takes(&takes, 3).is_err());

    let speaker_a = TransducerLoraAdapter::new("speaker-a", 4, 3, 2, 4.0).unwrap();
    let speaker_b = TransducerLoraAdapter::new("speaker-b", 4, 3, 2, 4.0).unwrap();
    assert_ne!(speaker_a.speaker_id, speaker_b.speaker_id);
    assert_ne!(speaker_a.down, speaker_b.down);

    let mut speaker_a_tuned = speaker_a;
    speaker_a_tuned.up = vec![0.5, -0.25, 0.1, 0.2, 0.3, -0.4];
    let input = [1.0_f32, -0.5, 0.25, 0.75];
    let base_out = [0.0_f32; 3];
    let out_speaker_a = speaker_a_tuned.apply_residual(&input, &base_out).unwrap();
    let out_speaker_b = speaker_b.apply_residual(&input, &base_out).unwrap();
    assert_ne!(out_speaker_a, out_speaker_b);
    assert_eq!(out_speaker_b, base_out);
}
