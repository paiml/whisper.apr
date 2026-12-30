use super::*;
#[cfg(not(feature = "std"))]
use alloc::string::ToString;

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
    assert_eq!(report.words[1].end_sample, Some(2_560));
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
