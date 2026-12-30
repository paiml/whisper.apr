use super::*;
#[cfg(not(feature = "std"))]
use alloc::string::ToString;

fn sample_word(
    index: usize,
    word: &str,
    span: Option<(u64, u64)>,
    score: f32,
    state: WordState,
) -> AlignedWord {
    AlignedWord {
        index,
        word: word.to_string(),
        start_sample: span.map(|(s, _)| s),
        end_sample: span.map(|(_, e)| e),
        score,
        best_other: "delta".to_string(),
        best_other_score: 0.1,
        state,
    }
}

fn valid_report() -> AlignReport {
    AlignReport {
        model_sha256: "a".repeat(64),
        sample_rate: 16_000,
        total_samples: 48_000,
        words: vec![
            sample_word(0, "alpha", Some((1_600, 8_000)), 0.92, WordState::Aligned),
            sample_word(1, "beta", Some((9_600, 19_200)), 0.87, WordState::Aligned),
            sample_word(2, "gamma", Some((24_000, 32_000)), 0.95, WordState::Aligned),
        ],
        extra: vec![ExtraSpan {
            start_sample: 35_200,
            end_sample: 41_600,
        }],
    }
}

#[test]
fn valid_all_aligned_report_returns_exit_code_zero() {
    let report = valid_report();
    assert!(report.validate().is_ok());
    assert_eq!(report.exit_code(), 0);
}

#[test]
fn unclear_missing_or_empty_reports_return_exit_code_one() {
    let mut unclear = valid_report();
    unclear.words[1].state = WordState::Unclear;
    assert!(unclear.validate().is_ok());
    assert_eq!(unclear.exit_code(), 1);

    let mut missing = valid_report();
    missing.words[1].state = WordState::Missing;
    missing.words[1].start_sample = None;
    missing.words[1].end_sample = None;
    assert!(missing.validate().is_ok());
    assert_eq!(missing.exit_code(), 1);

    let mut empty = valid_report();
    empty.words.clear();
    assert!(empty.validate().is_ok());
    assert_eq!(empty.exit_code(), 1);
}

#[test]
fn planted_invariant_violations_are_refused_with_exit_code_two() {
    // Missing word with an invented time.
    let mut bad = valid_report();
    bad.words[0].state = WordState::Missing;
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // Overlapping words: end(0) > start(1).
    let mut bad = valid_report();
    bad.words[1].start_sample = Some(7_999);
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // Empty/inverted span: start >= end.
    let mut bad = valid_report();
    bad.words[0].start_sample = Some(8_000);
    bad.words[0].end_sample = Some(8_000);
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // Span past total_samples.
    let mut bad = valid_report();
    bad.words[2].end_sample = Some(48_001);
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // Wrong word index.
    let mut bad = valid_report();
    bad.words[1].index = 9;
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // NaN score.
    let mut bad = valid_report();
    bad.words[0].score = f32::NAN;
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // ExtraSpan overlapping a word span.
    let mut bad = valid_report();
    bad.extra = vec![ExtraSpan {
        start_sample: 30_000,
        end_sample: 36_000,
    }];
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    // Empty model_sha256 or zero sample_rate.
    let mut bad = valid_report();
    bad.model_sha256 = "   ".to_string();
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);

    let mut bad = valid_report();
    bad.sample_rate = 0;
    assert!(bad.validate().is_err());
    assert_eq!(bad.exit_code(), 2);
}

#[test]
fn deterministic_json_is_byte_identical_and_escapes_strings() {
    let mut report = valid_report();
    report.words[0].word = "alpha\"quote\\slash\n".to_string();
    report.words[1].state = WordState::Missing;
    report.words[1].start_sample = None;
    report.words[1].end_sample = None;

    let first = report.to_deterministic_json().unwrap();
    let second = report.to_deterministic_json().unwrap();
    assert_eq!(first, second);
    assert!(first.contains("\"word\":\"alpha\\\"quote\\\\slash\\n\""));
    assert!(first.contains("\"start_sample\":null,\"end_sample\":null"));
    assert!(first.contains("\"state\":\"missing\""));
    assert!(first.contains("\"start_sample\":35200,\"end_sample\":41600"));
}

#[test]
fn classify_word_state_respects_thresholds_and_speech_presence() {
    let thr = AlignThresholds {
        min_aligned_score: 0.5,
        min_margin: 0.1,
        min_unclear_score: 0.15,
    };
    assert_eq!(
        classify_word_state(0.8, 0.2, true, &thr),
        WordState::Aligned
    );
    assert_eq!(
        classify_word_state(0.8, 0.75, true, &thr),
        WordState::Unclear
    );
    assert_eq!(
        classify_word_state(0.3, 0.1, true, &thr),
        WordState::Unclear
    );
    assert_eq!(
        classify_word_state(0.1, 0.0, true, &thr),
        WordState::Missing
    );
    assert_eq!(
        classify_word_state(0.9, 0.1, false, &thr),
        WordState::Missing
    );
    assert_eq!(
        classify_word_state(f32::NAN, 0.1, true, &thr),
        WordState::Missing
    );
}

#[test]
fn detect_extra_spans_finds_speech_between_and_after_words() {
    // 10 frames @ 320 samples/frame = 3200 samples.
    // Words occupy frames [1, 3) and [6, 8); speech energy at frames 4..5 and 9.
    let energy = [0.05, 0.9, 0.8, 0.05, 0.7, 0.65, 0.9, 0.85, 0.02, 0.6];
    let aligned = [(1, 3), (6, 8)];
    let extra = detect_extra_spans(&energy, &aligned, 0.5, 320, 3_200);
    assert_eq!(
        extra,
        vec![
            ExtraSpan {
                start_sample: 1_280,
                end_sample: 1_920,
            },
            ExtraSpan {
                start_sample: 2_880,
                end_sample: 3_200,
            },
        ]
    );
}
