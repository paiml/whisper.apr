use std::collections::HashSet;

use super::*;

#[test]
fn test_deterministic_shuffled_split_reproducible_and_disjoint() {
    let ids: Vec<String> = (0..20)
        .map(|i| {
            let domain = if i < 10 { "spk_a" } else { "spk_b" };
            format!("{domain}_utt_{i:02}")
        })
        .collect();

    let (train1, holdout1) =
        deterministic_shuffled_split(&ids, 0.25, 42).expect("valid split should succeed");
    let (train2, holdout2) =
        deterministic_shuffled_split(&ids, 0.25, 42).expect("same seed must reproduce");
    let (train3, holdout3) =
        deterministic_shuffled_split(&ids, 0.25, 99).expect("different seed should succeed");

    assert_eq!(train1, train2);
    assert_eq!(holdout1, holdout2);
    assert_ne!((&train1, &holdout1), (&train3, &holdout3));
    assert_eq!(train1.len(), 15);
    assert_eq!(holdout1.len(), 5);

    let train_set: HashSet<&str> = train1.iter().map(String::as_str).collect();
    let holdout_set: HashSet<&str> = holdout1.iter().map(String::as_str).collect();
    assert!(train_set.is_disjoint(&holdout_set));
    assert_eq!(train_set.len() + holdout_set.len(), ids.len());

    // Shuffling before splitting ensures tail domain ("spk_b") appears in train, not starved into holdout.
    assert!(train1.iter().any(|id| id.starts_with("spk_b")));
    assert!(holdout1.iter().any(|id| id.starts_with("spk_a")));
}

#[test]
fn test_deterministic_shuffled_split_rejects_invalid_inputs() {
    let ids = vec!["a".to_string(), "b".to_string()];
    assert!(deterministic_shuffled_split(&ids, 0.0, 1).is_err());
    assert!(deterministic_shuffled_split(&ids, 1.0, 1).is_err());
    assert!(deterministic_shuffled_split(&ids, f32::NAN, 1).is_err());
    assert!(deterministic_shuffled_split(&ids, f32::INFINITY, 1).is_err());
    assert!(deterministic_shuffled_split(&["only_one".to_string()], 0.5, 1).is_err());
    let dup = vec!["a".to_string(), "a".to_string()];
    assert!(deterministic_shuffled_split(&dup, 0.5, 1).is_err());
}

#[test]
fn test_cosine_lr_endpoints_and_monotonic_decay() {
    let base = 1e-3_f32;
    let min = 1e-5_f32;
    assert!((cosine_lr(0, 100, base, min) - base).abs() < 1e-7);
    assert!((cosine_lr(100, 100, base, min) - min).abs() < 1e-7);
    assert!((cosine_lr(150, 100, base, min) - min).abs() < 1e-7);
    assert_eq!(cosine_lr(0, 10, f32::NAN, min), 0.0);
    assert_eq!(cosine_lr(0, 10, base, f32::INFINITY), 0.0);

    let mid = cosine_lr(50, 100, base, min);
    let expected_mid = 0.5 * (base + min);
    assert!((mid - expected_mid).abs() < 1e-6);

    let mut prev = base + 1.0;
    for step in 0..=100 {
        let lr = cosine_lr(step, 100, base, min);
        assert!((min..=base).contains(&lr));
        assert!(lr <= prev + 1e-7);
        prev = lr;
    }
}

#[test]
fn test_train_step_exact_adamw_first_step_reference() {
    // 2 -> 1 -> 2 LoRA adapter with alpha = 2.0 (scale = 2.0 / 1 = 2.0).
    let mut adapter = TransducerLoraAdapter::new("ref-spk", 2, 2, 1, 2.0).expect("valid adapter");
    adapter.down = vec![0.5, -1.0];
    adapter.up = vec![0.25, -0.5];
    let mut trainer = TdtLoraTrainer::new(&adapter);

    let input = [2.0_f32, 3.0];
    let target_grad = [1.0_f32, -2.0];
    let lr = 0.1_f32;
    let wd = 0.05_f32;

    // Analytical forward & backward reference:
    // hid = [2.0 * 0.5 + 3.0 * (-1.0)] = [-2.0]
    // g_up = scale * hid[0] * target_grad = 2.0 * (-2.0) * [1.0, -2.0] = [-4.0, 8.0]
    // g_h[0] = scale * (1.0 * 0.25 + (-2.0) * (-0.5)) = 2.0 * 1.25 = 2.5
    // g_down = input * g_h[0] = [5.0, 7.5]
    let exp_g_dn = [5.0_f32, 7.5];
    let exp_g_up = [-4.0_f32, 8.0];
    let exp_gnorm =
        (5.0_f64.powi(2) + 7.5_f64.powi(2) + (-4.0_f64).powi(2) + 8.0_f64.powi(2)).sqrt() as f32;

    let gnorm = trainer
        .train_step(&mut adapter, &input, &target_grad, lr, wd)
        .expect("reference step must succeed");
    assert!((gnorm - exp_gnorm).abs() < 1e-5);
    assert_eq!(trainer.state.step, 1);

    // Step 1 AdamW reference: m_1 = 0.1*g, v_1 = 0.001*g^2, m_hat = g, v_hat = g^2.
    let orig_dn = [0.5_f32, -1.0];
    let orig_up = [0.25_f32, -0.5];
    let decay = 1.0 - lr * wd;
    for i in 0..2 {
        let exp_m = 0.1 * exp_g_dn[i];
        let exp_v = 0.001 * exp_g_dn[i] * exp_g_dn[i];
        let exp_w = orig_dn[i] * decay - lr * exp_g_dn[i] / (exp_g_dn[i].abs() + 1e-8);
        assert!((trainer.state.m_down[i] - exp_m).abs() < 1e-6);
        assert!((trainer.state.v_down[i] - exp_v).abs() < 1e-6);
        assert!((adapter.down[i] - exp_w).abs() < 1e-6);
    }
    for j in 0..2 {
        let exp_m = 0.1 * exp_g_up[j];
        let exp_v = 0.001 * exp_g_up[j] * exp_g_up[j];
        let exp_w = orig_up[j] * decay - lr * exp_g_up[j] / (exp_g_up[j].abs() + 1e-8);
        assert!((trainer.state.m_up[j] - exp_m).abs() < 1e-6);
        assert!((trainer.state.v_up[j] - exp_v).abs() < 1e-6);
        assert!((adapter.up[j] - exp_w).abs() < 1e-6);
    }
}

#[test]
fn test_train_step_rejects_invalid_and_non_finite_atomically() {
    let mut adapter = TransducerLoraAdapter::new("spk-err", 3, 2, 2, 4.0).expect("valid adapter");
    let mut trainer = TdtLoraTrainer::new(&adapter);
    let snapshot_adapter = adapter.clone();
    let snapshot_state = trainer.state.clone();

    let good_in = [0.5_f32, -0.5, 0.25];
    let good_grad = [0.1_f32, -0.2];

    // Non-finite input / target_grad / lr / wd and negative lr / wd.
    assert!(trainer
        .train_step(&mut adapter, &[f32::NAN, 0.0, 0.0], &good_grad, 0.01, 0.0)
        .is_err());
    assert!(trainer
        .train_step(&mut adapter, &good_in, &[f32::INFINITY, 0.0], 0.01, 0.0)
        .is_err());
    assert!(trainer
        .train_step(&mut adapter, &good_in, &good_grad, -0.01, 0.0)
        .is_err());
    assert!(trainer
        .train_step(&mut adapter, &good_in, &good_grad, 0.01, -0.01)
        .is_err());
    assert!(trainer
        .train_step(&mut adapter, &good_in, &good_grad, f32::NAN, 0.0)
        .is_err());
    // Dimension mismatch.
    assert!(trainer
        .train_step(&mut adapter, &[0.5_f32, -0.5], &good_grad, 0.01, 0.0)
        .is_err());

    // State and adapter must remain untouched after all rejected calls.
    assert_eq!(adapter, snapshot_adapter);
    assert_eq!(trainer.state, snapshot_state);

    // Corrupted negative second moment must be rejected.
    trainer.state.v_down[0] = -1.0;
    assert!(trainer
        .train_step(&mut adapter, &good_in, &good_grad, 0.01, 0.0)
        .is_err());
    assert_eq!(adapter, snapshot_adapter);
}

#[test]
fn test_train_step_strictly_reduces_mse_loss_over_10_steps() {
    let mut adapter = TransducerLoraAdapter::new("speaker-a", 4, 3, 2, 4.0).expect("valid adapter");
    let mut trainer = TdtLoraTrainer::new(&adapter);

    let input = [0.5_f32, -1.0, 0.75, 0.25];
    let base_out = [0.1_f32, -0.2, 0.3];
    let target = [0.9_f32, 0.4, -0.5];

    let mse = |a: &TransducerLoraAdapter| -> f32 {
        let pred = a
            .apply_residual(&input, &base_out)
            .expect("apply_residual should succeed");
        pred.iter()
            .zip(&target)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / (target.len() as f32)
    };

    let initial_loss = mse(&adapter);
    let mut prev_loss = initial_loss;

    for step in 0..10 {
        let pred = adapter
            .apply_residual(&input, &base_out)
            .expect("apply_residual should succeed");
        let grad: Vec<f32> = pred
            .iter()
            .zip(&target)
            .map(|(p, t)| 2.0 * (p - t) / (target.len() as f32))
            .collect();
        let lr = cosine_lr(step, 10, 0.015, 0.002);
        let gnorm = trainer
            .train_step(&mut adapter, &input, &grad, lr, 0.01)
            .expect("train step should succeed");
        assert!(gnorm.is_finite() && gnorm > 0.0);

        let cur_loss = mse(&adapter);
        assert!(
            cur_loss < prev_loss,
            "step {step}: loss did not strictly decrease ({cur_loss} >= {prev_loss})"
        );
        prev_loss = cur_loss;
    }

    assert!(prev_loss < initial_loss * 0.85);
}

#[test]
fn test_lora_binary_roundtrip_and_corruption_refusals() {
    let mut adapter = TransducerLoraAdapter::new("speaker-b", 3, 2, 2, 8.0).expect("valid adapter");
    adapter.up = vec![0.125, -0.25, 0.5, -0.75];

    let bytes = serialize_lora_adapter(&adapter, "speaker_b_v1").expect("serialize should succeed");
    let (decoded, tag) = deserialize_lora_adapter(&bytes).expect("deserialize should succeed");
    assert_eq!(decoded, adapter);
    assert_eq!(tag, "speaker_b_v1");

    // Empty tag or non-finite weights must fail serialization.
    assert!(serialize_lora_adapter(&adapter, "").is_err());
    let mut nan_adapter = adapter.clone();
    nan_adapter.up[0] = f32::NAN;
    assert!(serialize_lora_adapter(&nan_adapter, "speaker_b_v1").is_err());

    // Corrupted payload byte must fail checksum.
    let mut bad_byte = bytes.clone();
    bad_byte[16] ^= 0x01;
    assert!(deserialize_lora_adapter(&bad_byte).is_err());

    // Bad magic must fail.
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(deserialize_lora_adapter(&bad_magic).is_err());

    // Truncated payload must fail.
    assert!(deserialize_lora_adapter(&bytes[..bytes.len() - 1]).is_err());
    assert!(deserialize_lora_adapter(&bytes[..8]).is_err());

    // Trailing byte must fail.
    let mut trailing = bytes;
    trailing.push(0x00);
    assert!(deserialize_lora_adapter(&trailing).is_err());

    // Crafted valid-checksum header claiming huge dimensions must fail without OOM.
    let mut crafted = b"WAPR_LORA_V1".to_vec();
    crafted.extend_from_slice(&1_u32.to_le_bytes());
    crafted.push(b't');
    crafted.extend_from_slice(&1_u32.to_le_bytes());
    crafted.push(b's');
    for dim in [100_000_u32, 100_000, 100_000] {
        crafted.extend_from_slice(&dim.to_le_bytes());
    }
    crafted.extend_from_slice(&1.0_f32.to_le_bytes());
    let csum = fnv1a_32(&crafted);
    crafted.extend_from_slice(&csum.to_le_bytes());
    assert!(deserialize_lora_adapter(&crafted).is_err());
}
