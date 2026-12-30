use super::*;
use crate::timestamps::alignment::align_output::ExtraSpan;

fn synthetic_cfg() -> TeacherForceConfig {
    TeacherForceConfig {
        alignment_heads: vec![(0, 0), (1, 0)],
        thresholds: AlignThresholds {
            min_aligned_score: -0.5,
            min_margin: 0.5,
            min_unclear_score: -2.0,
        },
        energy_threshold: 0.3,
        cost_scale: 10_000,
    }
}

fn synthetic_label(id: u32) -> String {
    match id {
        0 => "zero".to_string(),
        1 => "alpha".to_string(),
        2 => "beta".to_string(),
        3 => "gamma".to_string(),
        _ => "other".to_string(),
    }
}

#[test]
fn score_token_logits_computes_exact_log_prob_and_best_other() {
    let logits = [0.0f32, 4.0, 1.0, 2.0];
    let sc = score_token_logits(&logits, 1).unwrap();
    assert!(sc.expected_log_prob < 0.0 && sc.expected_log_prob > -0.2);
    assert_eq!(sc.best_other_id, 3);
    assert!((sc.expected_log_prob - sc.best_other_log_prob - 2.0).abs() < 1e-5);

    // Refuses tiny vocab, out-of-range token, and non-finite logits.
    assert!(score_token_logits(&[1.0], 0).is_err());
    assert!(score_token_logits(&logits, 4).is_err());
    assert!(score_token_logits(&[0.0, f32::NAN], 0).is_err());
}

#[test]
fn average_alignment_heads_averages_selected_and_refuses_bad_shapes() {
    let h0 = vec![1.0, 0.0, 0.0, 1.0];
    let h1 = vec![0.6, 0.4, 0.2, 0.8];
    let attn = vec![vec![h0.clone()], vec![h1.clone()]];

    let avg = average_alignment_heads(&attn, 2, 2, &[(0, 0), (1, 0)]).unwrap();
    assert!((avg[0] - 0.8).abs() < 1e-6);
    assert!((avg[1] - 0.2).abs() < 1e-6);
    assert!((avg[2] - 0.1).abs() < 1e-6);
    assert!((avg[3] - 0.9).abs() < 1e-6);

    // Empty head list averages all heads identically.
    assert_eq!(average_alignment_heads(&attn, 2, 2, &[]).unwrap(), avg);
    // Refuses out-of-bounds head and mismatched lengths.
    assert!(average_alignment_heads(&attn, 2, 2, &[(2, 0)]).is_err());
    assert!(average_alignment_heads(&attn, 2, 3, &[]).is_err());
}

#[test]
fn align_teacher_forced_produces_valid_all_aligned_report_with_extra_span() {
    // 3 tokens (2 words: "alpha"=[0..1], "beta"=[1..3]) across 8 frames @ 320 samples/frame.
    // Frames 0..2 = alpha, 2..4 = beta, 4..6 = silence, 6..8 = extra unmatched speech.
    let vocab = 5;
    let tokens = [1u32, 2, 3];
    // prompt_len = 1 -> 1 prompt row + 2 extra rows; row t predicts tokens[t].
    let mut logits = vec![-2.0f32; 3 * vocab];
    logits[1] = 4.0;
    logits[vocab + 2] = 4.0;
    logits[2 * vocab + 3] = 4.0;

    let n_frames = 8;
    let mut map = vec![0.01f32; 3 * n_frames];
    map[0] = 0.95; // token 0 at frame 0
    map[n_frames + 2] = 0.95; // token 1 at frame 2
    map[2 * n_frames + 3] = 0.95; // token 2 at frame 3
    let cross_attn = vec![vec![map.clone()], vec![map]];
    let energy = [0.8, 0.8, 0.8, 0.8, 0.05, 0.05, 0.9, 0.9];
    let words = [
        WordTokenSpan {
            word: "alpha".to_string(),
            token_start: 0,
            token_end: 1,
        },
        WordTokenSpan {
            word: "beta".to_string(),
            token_start: 1,
            token_end: 3,
        },
    ];

    let sha = "b".repeat(64);
    let inp = TeacherForceInput {
        model_sha256: &sha,
        total_samples: (n_frames as u64) * SAMPLES_PER_FRAME,
        decoder_logits: &logits,
        vocab_size: vocab,
        prompt_len: 1,
        text_tokens: &tokens,
        words: &words,
        cross_attn: &cross_attn,
        frame_energy: &energy,
    };
    let report = align_teacher_forced(&inp, &synthetic_cfg(), synthetic_label).unwrap();
    assert_eq!(report.exit_code(), 0);
    assert_eq!(report.sample_rate, WHISPER_SAMPLE_RATE);
    assert_eq!(report.words.len(), 2);
    assert_eq!(report.words[0].start_sample, Some(0));
    assert_eq!(report.words[0].end_sample, Some(640));
    assert_eq!(report.words[1].start_sample, Some(640));
    assert_eq!(report.words[1].end_sample, Some(1_280));
    assert_eq!(
        report.extra,
        vec![ExtraSpan {
            start_sample: 1_920,
            end_sample: 2_560,
        }]
    );
    assert!(report.to_deterministic_json().is_ok());
}

#[test]
fn align_teacher_forced_marks_silent_word_missing_and_low_margin_unclear() {
    let vocab = 4;
    let tokens = [1u32, 2];
    // Token 0: silent -> Missing (must have None span).
    // Token 1: speech present, tied logits -> Unclear.
    let logits = [
        0.0f32, 4.0, 0.0, 0.0, // token 0 high prob but silent
        0.0, 2.0, 2.1, 0.0, // token 1 low margin (0.1 < 0.5) -> Unclear
    ];
    let n_frames = 6;
    let mut map = vec![0.01f32; 2 * n_frames];
    map[0] = 0.95; // token 0 -> frames 0..3
    map[n_frames + 3] = 0.95; // token 1 -> frames 3..6
    let cross_attn = vec![vec![map.clone()], vec![map]];
    let energy = [0.02, 0.02, 0.02, 0.85, 0.85, 0.85];
    let words = [
        WordTokenSpan {
            word: "alpha".to_string(),
            token_start: 0,
            token_end: 1,
        },
        WordTokenSpan {
            word: "beta".to_string(),
            token_start: 1,
            token_end: 2,
        },
    ];
    let sha = "c".repeat(64);
    let inp = TeacherForceInput {
        model_sha256: &sha,
        total_samples: (n_frames as u64) * SAMPLES_PER_FRAME,
        decoder_logits: &logits,
        vocab_size: vocab,
        prompt_len: 0,
        text_tokens: &tokens,
        words: &words,
        cross_attn: &cross_attn,
        frame_energy: &energy,
    };
    let report = align_teacher_forced(&inp, &synthetic_cfg(), synthetic_label).unwrap();
    assert_eq!(report.exit_code(), 1);
    assert_eq!(report.words[0].state, WordState::Missing);
    assert_eq!(report.words[0].start_sample, None);
    assert_eq!(report.words[0].end_sample, None);
    assert_eq!(report.words[1].state, WordState::Unclear);
    assert_eq!(report.words[1].start_sample, Some(960));
    assert_eq!(report.words[1].end_sample, Some(1_920));
}

#[test]
fn score_token_logits_avoids_cancellation_and_clamps_extreme_ranges() {
    let sc = score_token_logits(&[1e20_f32, 1e20_f32], 0).unwrap();
    let expected = -2.0_f32.ln();
    assert!((sc.expected_log_prob - expected).abs() < 1e-5);
    assert!((sc.best_other_log_prob - expected).abs() < 1e-5);

    let extreme = score_token_logits(&[-3.0e38_f32, 3.0e38_f32], 0).unwrap();
    assert!(extreme.expected_log_prob.is_finite());
    assert_eq!(extreme.expected_log_prob, f32::MIN);
    assert!(extreme.best_other_log_prob.is_finite());
}

#[test]
fn average_alignment_heads_accumulates_in_f64_without_overflow() {
    let attn = vec![
        vec![vec![2.0e38_f32, 2.0e38_f32]],
        vec![vec![2.0e38_f32, 2.0e38_f32]],
    ];
    let avg = average_alignment_heads(&attn, 1, 2, &[]).unwrap();
    assert!(avg.iter().all(|v| v.is_finite()));
    assert!((avg[0] - 2.0e38_f32).abs() < 1e32);
}

#[test]
fn align_teacher_forced_prompt_len_two_multitoken_best_other_and_clamping() {
    let vocab = 4;
    let tokens = [1u32, 2];
    // prompt_len = 2 -> bs = 1: row 0 is skipped prompt, rows 1..3 predict tokens[0..2].
    // Token 0: expected=1 (logit 5), best_other=0 (logit -1) -> low competitor.
    // Token 1: expected=2 (logit 5), best_other=3 (logit 3) -> higher competitor ("gamma").
    let logits = [
        9.0f32, 9.0, 9.0, 9.0, // skipped prompt row
        -1.0, 5.0, -5.0, -5.0, // token 0
        -5.0, -5.0, 5.0, 3.0, // token 1
    ];
    let n_frames = 4;
    let mut map = vec![0.01f32; 2 * n_frames];
    map[0] = 0.95;
    map[n_frames + 2] = 0.95;
    let cross_attn = vec![vec![map]];
    let energy = [0.8, 0.8, 0.8, 0.8];
    let words = [WordTokenSpan {
        word: "combo".to_string(),
        token_start: 0,
        token_end: 2,
    }];
    let sha = "d".repeat(64);
    let inp = TeacherForceInput {
        model_sha256: &sha,
        total_samples: 1_000, // non-multiple of 320 -> clamps end_sample
        decoder_logits: &logits,
        vocab_size: vocab,
        prompt_len: 2,
        text_tokens: &tokens,
        words: &words,
        cross_attn: &cross_attn,
        frame_energy: &energy,
    };
    let mut cfg = synthetic_cfg();
    cfg.alignment_heads.clear();
    let report = align_teacher_forced(&inp, &cfg, synthetic_label).unwrap();
    assert_eq!(report.words[0].start_sample, Some(0));
    assert_eq!(report.words[0].end_sample, Some(1_000));
    assert_eq!(report.words[0].best_other, "gamma");
    let tok1_sc = score_token_logits(&logits[2 * vocab..3 * vocab], 2).unwrap();
    assert!((report.words[0].best_other_score - tok1_sc.best_other_log_prob).abs() < 1e-6);
}

#[test]
fn align_teacher_forced_refuses_overflow_non_monotonic_words_and_bad_empty_config() {
    let sha = "e".repeat(64);
    let logits = [0.0f32, 4.0, 0.0, 4.0];
    let tokens = [1u32, 1];
    let attn = vec![vec![vec![0.9f32, 0.1, 0.1, 0.9]]];
    let energy = [0.8f32, 0.8];
    let words = [
        WordTokenSpan {
            word: "a".to_string(),
            token_start: 0,
            token_end: 2,
        },
        WordTokenSpan {
            word: "b".to_string(),
            token_start: 1,
            token_end: 2,
        },
    ];
    let mut cfg = synthetic_cfg();
    cfg.alignment_heads.clear();

    // Non-monotonic / overlapping WordTokenSpans are refused.
    let overlap = TeacherForceInput {
        model_sha256: &sha,
        total_samples: 640,
        decoder_logits: &logits,
        vocab_size: 2,
        prompt_len: 1,
        text_tokens: &tokens,
        words: &words,
        cross_attn: &attn,
        frame_energy: &energy,
    };
    assert!(align_teacher_forced(&overlap, &cfg, synthetic_label).is_err());

    // prompt_len = usize::MAX triggers checked_add overflow refusal.
    let overflow = TeacherForceInput {
        prompt_len: usize::MAX,
        words: &words[..1],
        ..overlap
    };
    assert!(align_teacher_forced(&overflow, &cfg, synthetic_label).is_err());

    // Empty words still validates vocab_size, cost_scale, energy_threshold, and logits bounds.
    let empty_ok = TeacherForceInput {
        model_sha256: &sha,
        total_samples: 640,
        decoder_logits: &[],
        vocab_size: 2,
        prompt_len: 0,
        text_tokens: &[],
        words: &[],
        cross_attn: &[],
        frame_energy: &energy,
    };
    let rep = align_teacher_forced(&empty_ok, &cfg, synthetic_label).unwrap();
    assert_eq!(rep.exit_code(), 1);
    assert_eq!(
        rep.extra,
        vec![ExtraSpan {
            start_sample: 0,
            end_sample: 640,
        }]
    );

    let bad_vocab = TeacherForceInput {
        vocab_size: 1,
        ..empty_ok
    };
    assert!(align_teacher_forced(&bad_vocab, &cfg, synthetic_label).is_err());

    let bad_logits = TeacherForceInput {
        text_tokens: &tokens,
        ..empty_ok
    };
    assert!(align_teacher_forced(&bad_logits, &cfg, synthetic_label).is_err());

    let mut bad_scale = cfg.clone();
    bad_scale.cost_scale = 0;
    assert!(align_teacher_forced(&empty_ok, &bad_scale, synthetic_label).is_err());

    let mut bad_thr = cfg;
    bad_thr.energy_threshold = f32::NAN;
    assert!(align_teacher_forced(&empty_ok, &bad_thr, synthetic_label).is_err());
}
#[test]
fn decoder_forward_with_cross_attention_feeds_align_teacher_forced_end_to_end() {
    use crate::model::{Decoder, ModelConfig};
    let mut cfg = ModelConfig::tiny();
    cfg.n_vocab = 32;
    cfg.n_text_ctx = 16;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 2;
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 2;
    let decoder = Decoder::new(&cfg);
    let tokens = [1u32, 2, 3];
    let n_frames = 5usize;
    let d_model = cfg.n_text_state as usize;
    let encoder_output: Vec<f32> = (0..(n_frames * d_model))
        .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
        .collect();
    let heads = [(1usize, 0usize), (1, 1)];
    let base_logits = decoder.forward(&tokens, &encoder_output).unwrap();
    let (logits, head_weights) = decoder
        .forward_with_cross_attention(&tokens, &encoder_output, &heads)
        .unwrap();
    assert_eq!(logits.len(), base_logits.len());
    for (a, b) in logits.iter().zip(base_logits.iter()) {
        assert!((a - b).abs() < 1e-5, "logit mismatch: {a} vs {b}");
    }
    assert_eq!(head_weights.len(), heads.len());
    for w in &head_weights {
        assert_eq!(w.len(), tokens.len() * n_frames);
        for row in w.chunks(n_frames) {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "row sum != 1.0: {sum}");
        }
    }
    // Out-of-range (layer, head) is refused.
    assert!(decoder
        .forward_with_cross_attention(&tokens, &encoder_output, &[(2, 0)])
        .is_err());
    assert!(decoder
        .forward_with_cross_attention(&tokens, &encoder_output, &[(0, 2)])
        .is_err());
    // Feed into align_teacher_forced and verify valid AlignReport.
    let cross_attn = vec![head_weights];
    let energy = vec![0.8f32; n_frames];
    let words = [
        WordTokenSpan {
            word: "alpha".to_string(),
            token_start: 0,
            token_end: 1,
        },
        WordTokenSpan {
            word: "beta".to_string(),
            token_start: 1,
            token_end: 3,
        },
    ];
    let sha = "d".repeat(64);
    let inp = TeacherForceInput {
        model_sha256: &sha,
        total_samples: (n_frames as u64) * SAMPLES_PER_FRAME,
        decoder_logits: &logits,
        vocab_size: cfg.n_vocab as usize,
        prompt_len: 0,
        text_tokens: &tokens,
        words: &words,
        cross_attn: &cross_attn,
        frame_energy: &energy,
    };
    let mut tf_cfg = synthetic_cfg();
    tf_cfg.alignment_heads.clear();
    let report = align_teacher_forced(&inp, &tf_cfg, synthetic_label).unwrap();
    assert!(report.validate().is_ok());
    assert_eq!(report.words.len(), 2);
}
