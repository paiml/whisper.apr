use super::*;
#[cfg(not(feature = "std"))]
use alloc::vec;

fn synthetic_word(
    index: usize,
    word: &str,
    start: Option<u64>,
    end: Option<u64>,
    state: WordState,
) -> AlignedWord {
    AlignedWord {
        index,
        word: String::from(word),
        start_sample: start,
        end_sample: end,
        score: -0.2,
        best_other: String::from("other"),
        best_other_score: -2.0,
        state,
    }
}

fn synthetic_report(
    total_samples: u64,
    words: Vec<AlignedWord>,
    extra: Vec<ExtraSpan>,
) -> AlignReport {
    AlignReport {
        model_sha256: "a".repeat(64),
        sample_rate: 16_000,
        total_samples,
        words,
        extra,
    }
}

#[test]
fn partition_audio_windows_covers_short_exact_and_long_durations() {
    let def = AlignLongConfig::default();
    assert_eq!(def.window_samples, MAX_WINDOW_SAMPLES);
    assert_eq!(def.overlap_samples, 32_000);
    let win = def.window_samples;
    let ov = def.overlap_samples;

    // Short (< 30s): 10s
    let short = partition_audio_windows(160_000, win, ov).unwrap();
    assert_eq!(short, vec![(0, 160_000)]);

    // Exact 30s
    let exact = partition_audio_windows(480_000, win, ov).unwrap();
    assert_eq!(exact, vec![(0, 480_000)]);

    // 65s (1_040_000 samples)
    let w65 = partition_audio_windows(1_040_000, win, ov).unwrap();
    assert_eq!(
        w65,
        vec![(0, 480_000), (448_000, 928_000), (896_000, 1_040_000)]
    );

    // 180s (2_880_000 samples)
    let w180 = partition_audio_windows(2_880_000, win, ov).unwrap();
    assert_eq!(w180.len(), 7);
    assert_eq!(w180.first().copied(), Some((0, 480_000)));
    assert_eq!(w180.last().copied(), Some((2_688_000, 2_880_000)));
    for pair in w180.windows(2) {
        assert!(pair[0].0 < pair[1].0);
        assert!(pair[0].1 < pair[1].1);
        assert_eq!(pair[1].0 + ov, pair[0].1);
    }
}

#[test]
fn partition_audio_windows_refuses_invalid_arguments() {
    assert!(partition_audio_windows(0, MAX_WINDOW_SAMPLES, 0).is_err());
    assert!(partition_audio_windows(16_000, 0, 0).is_err());
    assert!(partition_audio_windows(16_000, MAX_WINDOW_SAMPLES + 1, 0).is_err());
    assert!(partition_audio_windows(16_000, 16_000, 16_000).is_err());
    assert!(partition_audio_windows(16_000, 16_000, 20_000).is_err());
}

#[test]
fn stitch_window_reports_two_and_three_windows_with_offsets_and_extra() {
    // 2-window synthetic stitch with overlap and ExtraSpan offsetting.
    let r0 = synthetic_report(
        16_000,
        vec![
            synthetic_word(0, "alpha", Some(320), Some(3_200), WordState::Aligned),
            synthetic_word(1, "beta", Some(6_400), Some(14_000), WordState::Aligned),
        ],
        vec![ExtraSpan {
            start_sample: 3_520,
            end_sample: 5_120,
        }],
    );
    let r1 = synthetic_report(
        16_000,
        vec![
            // Local [0, 3_200) -> global [12_800, 16_000) overlaps r0's beta ending at 14_000;
            // stitched start must be clamped to >= 14_000.
            synthetic_word(0, "gamma", Some(0), Some(3_200), WordState::Aligned),
            synthetic_word(1, "delta", Some(6_400), Some(12_800), WordState::Unclear),
        ],
        vec![ExtraSpan {
            start_sample: 13_120,
            end_sample: 15_360,
        }],
    );
    let stitched2 = stitch_window_reports(&[(0, r0), (12_800, r1)], 28_800).unwrap();
    assert!(stitched2.validate().is_ok());
    assert_eq!(stitched2.total_samples, 28_800);
    assert_eq!(stitched2.words.len(), 4);
    assert_eq!(stitched2.words[0].start_sample, Some(320));
    assert_eq!(stitched2.words[1].end_sample, Some(14_000));
    assert_eq!(stitched2.words[2].start_sample, Some(14_000));
    assert_eq!(stitched2.words[2].end_sample, Some(16_000));
    assert_eq!(stitched2.words[3].start_sample, Some(19_200));
    assert_eq!(stitched2.words[3].end_sample, Some(25_600));
    assert_eq!(
        stitched2.extra,
        vec![
            ExtraSpan {
                start_sample: 3_520,
                end_sample: 5_120
            },
            ExtraSpan {
                start_sample: 25_920,
                end_sample: 28_160
            },
        ]
    );
    assert_eq!(stitched2.exit_code(), 1); // delta is Unclear

    // 3-window synthetic stitch with Missing word and overlapping ExtraSpans.
    let w0 = synthetic_report(
        16_000,
        vec![synthetic_word(
            0,
            "one",
            Some(320),
            Some(4_800),
            WordState::Aligned,
        )],
        vec![ExtraSpan {
            start_sample: 12_800,
            end_sample: 15_000,
        }],
    );
    let w1 = synthetic_report(
        16_000,
        vec![synthetic_word(0, "two", None, None, WordState::Missing)],
        vec![ExtraSpan {
            start_sample: 640,
            end_sample: 3_200,
        }],
    );
    let w2 = synthetic_report(
        14_400,
        vec![synthetic_word(
            0,
            "three",
            Some(3_200),
            Some(9_600),
            WordState::Aligned,
        )],
        vec![ExtraSpan {
            start_sample: 10_240,
            end_sample: 13_440,
        }],
    );
    let stitched3 = stitch_window_reports(&[(0, w0), (12_800, w1), (25_600, w2)], 40_000).unwrap();
    assert!(stitched3.validate().is_ok());
    assert_eq!(stitched3.words.len(), 3);
    assert_eq!(stitched3.words[0].index, 0);
    assert_eq!(stitched3.words[1].index, 1);
    assert_eq!(stitched3.words[1].state, WordState::Missing);
    assert_eq!(stitched3.words[2].index, 2);
    assert_eq!(stitched3.words[2].start_sample, Some(28_800));
    assert_eq!(stitched3.words[2].end_sample, Some(35_200));
    assert_eq!(
        stitched3.extra,
        vec![
            ExtraSpan {
                start_sample: 12_800,
                end_sample: 16_000
            },
            ExtraSpan {
                start_sample: 35_840,
                end_sample: 39_040
            },
        ]
    );
}

#[test]
fn align_audio_multi_window_end_to_end_synthetic_tiny() {
    let model = WhisperApr::tiny();
    let cfg = AlignLongConfig {
        window_samples: 16_000,
        overlap_samples: 3_200,
        teacher_force: TeacherForceConfig::default(),
    };

    // Refuses empty, non-finite, and blank text.
    assert!(model.align_audio(&[], "alpha beta", &cfg).is_err());
    assert!(model
        .align_audio(&[0.0, f32::NAN, 0.0], "alpha beta", &cfg)
        .is_err());
    assert!(model.align_audio(&[0.1; 320], "   ", &cfg).is_err());

    // 2.5s synthetic audio (40_000 samples) -> 3 windows: [0,16000), [12800,28800), [25600,40000).
    let audio: Vec<f32> = (0..40_000)
        .map(|i| ((i as f32) * 0.08).sin() * 0.25)
        .collect();
    let text = "alpha beta gamma delta epsilon zeta";
    let report = model.align_audio(&audio, text, &cfg).unwrap();
    assert!(report.validate().is_ok());
    assert_eq!(report.total_samples, 40_000);
    assert_eq!(report.words.len(), 6);
    assert_eq!(report.words[0].word, "alpha");
    assert_eq!(report.words[5].word, "zeta");

    // words.len() < wins.len() (2 words across 3 windows): must scan all 3 windows.
    let short_text = model.align_audio(&audio, "alpha beta", &cfg).unwrap();
    assert!(short_text.validate().is_ok());
    assert_eq!(short_text.words.len(), 2);
    assert_eq!(short_text.total_samples, 40_000);
}

#[test]
fn stitch_window_reports_refuses_invalid_inputs_and_overlapping_collapse() {
    let w0 = synthetic_word(0, "alpha", Some(0), Some(1_000), WordState::Aligned);
    let r0 = synthetic_report(2_000, vec![w0.clone()], vec![]);
    // Empty reports & zero total_samples.
    assert!(stitch_window_reports(&[], 2_000).is_err());
    assert!(stitch_window_reports(&[(0, r0.clone())], 0).is_err());
    // Header mismatch.
    let mut bad_hdr = r0.clone();
    bad_hdr.model_sha256 = "b".repeat(64);
    assert!(stitch_window_reports(&[(0, r0.clone()), (1_000, bad_hdr)], 4_000).is_err());
    // Out-of-order & out-of-bounds win_start.
    assert!(stitch_window_reports(&[(1_000, r0.clone()), (500, r0.clone())], 4_000).is_err());
    assert!(stitch_window_reports(&[(4_000, r0.clone())], 4_000).is_err());
    // Inverted ExtraSpan rejected via rep.validate().
    let bad_extra = synthetic_report(
        2_000,
        vec![w0.clone()],
        vec![ExtraSpan {
            start_sample: 1_800,
            end_sample: 1_200,
        }],
    );
    assert!(stitch_window_reports(&[(0, bad_extra)], 2_000).is_err());
    // Overlapping word collapse (both windows place aligned word at [0, 1000)) refused.
    assert!(stitch_window_reports(&[(0, r0.clone()), (0, r0)], 2_000).is_err());
}
