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
