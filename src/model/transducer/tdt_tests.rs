use super::{TdtDecoder, TransducerConfig, TransducerToken};

fn small_config() -> TransducerConfig {
    TransducerConfig {
        vocab_size: 6,
        blank_id: 5,
        durations: vec![0, 1, 2, 3, 4],
        max_symbols_per_step: 4,
        frame_shift_secs: 0.08,
        max_hotword_bias: 5.0,
    }
}

fn one_hot(len: usize, hot_idx: usize, hot_val: f32) -> Vec<f32> {
    let mut logits = vec![-10.0_f32; len];
    logits[hot_idx] = hot_val;
    logits
}

#[test]
fn parakeet_tdt_v3_defaults_validate() {
    let cfg = TransducerConfig::parakeet_tdt_v3();
    assert_eq!(cfg.durations, vec![0, 1, 2, 3, 4]);
    assert_eq!(cfg.max_symbols_per_step, 10);
    assert!((cfg.frame_shift_secs - 0.08).abs() < 1e-6);
    assert!(cfg.validate().is_ok());
}

#[test]
fn tdt_frame_advance_clamps_to_encoder_length() {
    let cfg = small_config();
    let mut visited_frames = Vec::new();
    let tokens = TdtDecoder::decode_greedy(
        &cfg,
        10,
        |frame, _emitted| {
            visited_frames.push(frame);
            match frame {
                0 => Ok((one_hot(6, 1, 5.0), one_hot(5, 2, 5.0))), // d=2 -> frame 2
                2 => Ok((one_hot(6, 2, 5.0), one_hot(5, 4, 5.0))), // d=4 -> frame 6
                6 => Ok((one_hot(6, 3, 5.0), one_hot(5, 4, 5.0))), // d=4 -> frame 10
                _ => Ok((one_hot(6, 5, 5.0), one_hot(5, 1, 5.0))),
            }
        },
        None,
    )
    .expect("decode should succeed");

    assert_eq!(visited_frames, vec![0, 2, 6]);
    assert_eq!(tokens.len(), 3);
    assert_eq!(tokens[0].token_id, 1);
    assert_eq!((tokens[0].start_frame, tokens[0].end_frame), (0, 2));
    assert_eq!(tokens[1].token_id, 2);
    assert_eq!((tokens[1].start_frame, tokens[1].end_frame), (2, 6));
    assert_eq!(tokens[2].token_id, 3);
    assert_eq!((tokens[2].start_frame, tokens[2].end_frame), (6, 10));
    assert!((tokens[1].start_secs(cfg.frame_shift_secs) - 0.16).abs() < 1e-6);
    assert!((tokens[1].end_secs(cfg.frame_shift_secs) - 0.48).abs() < 1e-6);
    for tok in &tokens {
        assert!(tok.start_frame <= tok.end_frame);
        assert!(tok.log_prob.is_finite() && tok.log_prob <= 0.0);
    }
}

#[test]
fn tdt_blank_with_zero_duration_still_advances_one_frame() {
    let cfg = small_config();
    let mut visited_frames = Vec::new();
    let tokens = TdtDecoder::decode_greedy(
        &cfg,
        5,
        |frame, _emitted| {
            visited_frames.push(frame);
            // Predict blank (5) with duration index 0 (d=0) on every frame.
            Ok((one_hot(6, 5, 4.0), one_hot(5, 0, 4.0)))
        },
        None,
    )
    .expect("blank with d=0 must not stall");

    assert!(tokens.is_empty());
    assert_eq!(visited_frames, vec![0, 1, 2, 3, 4]);
}

#[test]
fn tdt_decode_terminates_under_adversarial_zero_duration_logits() {
    let cfg = TransducerConfig {
        max_symbols_per_step: 3,
        ..small_config()
    };
    let mut visited_frames = Vec::new();
    let tokens = TdtDecoder::decode_greedy(
        &cfg,
        4,
        |frame, emitted| {
            visited_frames.push(frame);
            // Always emit non-blank token with duration 0.
            let tok_idx = emitted.len() % 4;
            Ok((one_hot(6, tok_idx, 5.0), one_hot(5, 0, 5.0)))
        },
        None,
    )
    .expect("max_symbols_per_step must prevent infinite loop");

    // 4 frames * 3 symbols/frame = 12 emissions, exact frame progression.
    assert_eq!(tokens.len(), 12);
    assert_eq!(visited_frames, vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
    for tok in &tokens {
        assert!(tok.start_frame < tok.end_frame);
        assert!(tok.end_frame <= 4);
    }
}

#[test]
fn tdt_emitted_timestamps_are_monotonic_and_bounded() {
    let cfg = TransducerConfig::parakeet_tdt_v3();
    let n_frames = 1200;
    let mut last_frame = 0_usize;
    let tokens = TdtDecoder::decode_greedy(
        &cfg,
        n_frames,
        |frame, _emitted| {
            last_frame = frame;
            let mut tok_logits = vec![-5.0_f32; cfg.vocab_size];
            let mut dur_logits = vec![-5.0_f32; cfg.durations.len()];
            if frame % 10 == 0 {
                let target = (frame / 10) % 100;
                tok_logits[target] = 5.0;
                dur_logits[2] = 5.0; // skip 2 frames
            } else {
                tok_logits[cfg.blank_id as usize] = 5.0;
                dur_logits[4] = 5.0; // skip 4 frames
            }
            Ok((tok_logits, dur_logits))
        },
        None,
    )
    .expect("1200-frame decode should succeed");

    assert!(!tokens.is_empty());
    assert!(last_frame < n_frames);
    let mut prev_start = 0_usize;
    for tok in &tokens {
        assert!(tok.start_frame >= prev_start);
        assert!(tok.start_frame <= tok.end_frame);
        assert!(tok.end_frame <= n_frames);
        prev_start = tok.start_frame;
    }
    // Every 10th frame is reached: 0 -> 2 -> 6 -> 10 -> 12 -> 16 -> 20 ... (120 emissions).
    assert_eq!(tokens.len(), 120);
}

#[test]
fn tdt_greedy_decode_is_deterministic_across_runs_and_backends() {
    let cfg = small_config();
    let step = |frame: usize, emitted: &[u32]| {
        let mut tok_logits = vec![0.0_f32; cfg.vocab_size];
        // Deliberate ties between token 1 and token 2 on even frames; earliest index must win.
        if frame % 2 == 0 {
            tok_logits[1] = 3.0;
            tok_logits[2] = 3.0;
        } else {
            tok_logits[cfg.blank_id as usize] = 2.0 + (emitted.len() as f32) * 0.01;
        }
        let dur_logits = one_hot(cfg.durations.len(), 1, 2.0);
        Ok((tok_logits, dur_logits))
    };

    let run_a: Vec<TransducerToken> =
        TdtDecoder::decode_greedy(&cfg, 20, step, None).expect("run A");
    let run_b: Vec<TransducerToken> =
        TdtDecoder::decode_greedy(&cfg, 20, step, None).expect("run B");

    assert_eq!(run_a, run_b);
    assert_eq!(run_a.len(), 10);
    assert!(run_a.iter().all(|tok| tok.token_id == 1));
}

#[test]
fn tdt_hotword_bias_never_modifies_blank_and_respects_b_max() {
    let cfg = small_config();

    // Case 1: Boost non-blank token 3 over non-blank token 1 (blank is low).
    let mut boost_token_3 = |logits: &mut [f32], _emitted: &[u32]| {
        logits[3] += 5.0;
        // Attempt to suppress blank; decoder MUST restore blank_id logit.
        logits[5] -= 100.0;
    };
    let boosted = TdtDecoder::decode_greedy(
        &cfg,
        2,
        |_frame, _emitted| {
            let mut logits = vec![-10.0_f32; cfg.vocab_size];
            logits[1] = 2.0;
            logits[3] = 0.0;
            logits[5] = -1.0;
            Ok((logits, one_hot(5, 1, 3.0)))
        },
        Some(&mut boost_token_3),
    )
    .expect("boosted decode");
    assert_eq!(boosted.len(), 2);
    assert!(boosted.iter().all(|tok| tok.token_id == 3));

    // Case 2: Blank is winning strongly; even if bias tries to crush blank or inflate it,
    // blank logit is preserved so blank still wins when non-blank stays below blank.
    let mut hostile_bias = |logits: &mut [f32], _emitted: &[u32]| {
        logits[5] = -1_000.0; // must be ignored/restored
        logits[2] += 1.0; // still below blank (8.0)
    };
    let preserved = TdtDecoder::decode_greedy(
        &cfg,
        3,
        |_frame, _emitted| {
            let mut logits = vec![0.0_f32; cfg.vocab_size];
            logits[5] = 8.0;
            Ok((logits, one_hot(5, 1, 3.0)))
        },
        Some(&mut hostile_bias),
    )
    .expect("blank-preserving decode");
    assert!(preserved.is_empty());

    // Case 3: Hostile bias trying to inflate blank must also be reverted.
    let mut inflate_blank = |logits: &mut [f32], _emitted: &[u32]| {
        logits[5] = 1_000.0; // must be reverted
    };
    let non_blank = TdtDecoder::decode_greedy(
        &cfg,
        2,
        |_frame, _emitted| Ok((one_hot(6, 2, 5.0), one_hot(5, 1, 3.0))),
        Some(&mut inflate_blank),
    )
    .expect("blank-inflation-reverted decode");
    assert_eq!(non_blank.len(), 2);
    assert!(non_blank.iter().all(|tok| tok.token_id == 2));

    // Case 4: Non-blank bias exceeding B_max or negative/NaN must be clamped to [0, B_max].
    let capped_cfg = TransducerConfig {
        max_hotword_bias: 2.0,
        ..cfg
    };
    let mut excessive_bias = |logits: &mut [f32], _emitted: &[u32]| {
        logits[3] += 100.0; // exceeds B_max (2.0): clamped to 1.0 + 2.0 = 3.0
        logits[1] -= 100.0; // negative delta: clamped to 0.0 -> stays 5.0
        logits[2] = f32::NAN; // non-finite delta: neutralized to 0.0
        logits[5] += 100.0; // blank must remain unmodified
    };
    let capped = TdtDecoder::decode_greedy(
        &capped_cfg,
        2,
        |_frame, _emitted| {
            let mut logits = vec![-10.0_f32; capped_cfg.vocab_size];
            logits[1] = 5.0;
            logits[2] = 0.0;
            logits[3] = 1.0;
            logits[5] = -1.0;
            Ok((logits, one_hot(5, 1, 3.0)))
        },
        Some(&mut excessive_bias),
    )
    .expect("clamped B_max decode");
    assert_eq!(capped.len(), 2);
    assert!(capped.iter().all(|tok| tok.token_id == 1));
}

#[test]
fn invalid_config_and_step_outputs_are_refused() {
    let mut bad_vocab = small_config();
    bad_vocab.vocab_size = 0;
    assert!(bad_vocab.validate().is_err());

    let mut bad_blank = small_config();
    bad_blank.blank_id = 6;
    assert!(bad_blank.validate().is_err());

    let mut empty_durations = small_config();
    empty_durations.durations.clear();
    assert!(empty_durations.validate().is_err());

    let mut zero_max_sym = small_config();
    zero_max_sym.max_symbols_per_step = 0;
    assert!(zero_max_sym.validate().is_err());

    let mut bad_shift = small_config();
    bad_shift.frame_shift_secs = 0.0;
    assert!(bad_shift.validate().is_err());
    bad_shift.frame_shift_secs = f32::NAN;
    assert!(bad_shift.validate().is_err());

    let mut bad_bias = small_config();
    bad_bias.max_hotword_bias = -1.0;
    assert!(bad_bias.validate().is_err());
    bad_bias.max_hotword_bias = f32::NAN;
    assert!(bad_bias.validate().is_err());

    let cfg = small_config();
    // Zero frames returns empty without calling joint_step.
    let empty = TdtDecoder::decode_greedy(&cfg, 0, |_, _| Err("should not be called"), None)
        .expect("zero frames");
    assert!(empty.is_empty());

    // Mismatched logit lengths and NaN logits are refused.
    assert!(
        TdtDecoder::decode_greedy(&cfg, 1, |_, _| Ok((vec![0.0; 2], vec![0.0; 5])), None).is_err()
    );
    assert!(
        TdtDecoder::decode_greedy(&cfg, 1, |_, _| Ok((vec![0.0; 6], vec![0.0; 2])), None).is_err()
    );
    assert!(
        TdtDecoder::decode_greedy(&cfg, 1, |_, _| Ok((vec![f32::NAN; 6], vec![0.0; 5])), None)
            .is_err()
    );
}
