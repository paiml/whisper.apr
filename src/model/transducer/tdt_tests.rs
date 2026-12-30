use super::{TdtDecoder, TransducerConfig, TransducerToken};

fn small_config() -> TransducerConfig {
    TransducerConfig {
        vocab_size: 6,
        blank_id: 5,
        durations: vec![0, 1, 2, 3, 4],
        max_symbols_per_step: 4,
        frame_shift_secs: 0.08,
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
fn duration_skip_multi_frame_jumps() {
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
fn blank_with_duration_zero_still_advances_by_one() {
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
fn max_symbols_per_step_guards_repeated_zero_duration_emissions() {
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
fn continuous_1200_frame_zero_drop_decode() {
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

