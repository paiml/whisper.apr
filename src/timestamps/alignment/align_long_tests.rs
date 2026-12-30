use super::*;
use crate::model::ModelConfig;
use crate::timestamps::alignment::align_output::AlignThresholds;
#[cfg(not(feature = "std"))]
use alloc::vec;

fn small_synthetic_model(n_vocab: u32) -> WhisperApr {
    let mut cfg = ModelConfig::tiny();
    cfg.n_vocab = n_vocab;
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 1;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 2;
    WhisperApr::from_config(cfg)
}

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
    assert!(def.language.is_none());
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
    // 2-window synthetic stitch with strictly non-overlapping global word spans and ExtraSpan offsetting.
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
            // Local [1_600, 3_200) -> global [14_400, 16_000), strictly >= r0's beta end 14_000.
            synthetic_word(0, "gamma", Some(1_600), Some(3_200), WordState::Aligned),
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
    assert_eq!(stitched2.words[2].start_sample, Some(14_400));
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
fn align_audio_multi_window_end_to_end_covers_aligned_leading_silence_trailing_and_lang() {
    let model = small_synthetic_model(51_865);
    let permissive_tf = TeacherForceConfig {
        alignment_heads: Vec::new(),
        thresholds: AlignThresholds {
            min_aligned_score: -100.0,
            min_margin: -100.0,
            min_unclear_score: -100.0,
        },
        energy_threshold: 0.05,
        cost_scale: 10_000,
    };
    let cfg = AlignLongConfig {
        window_samples: 16_000,
        overlap_samples: 3_200,
        language: None,
        teacher_force: permissive_tf,
    };

    // Refuses empty, non-finite, and blank text.
    assert!(model.align_audio(&[], "alpha beta", &cfg).is_err());
    assert!(model
        .align_audio(&[0.0, f32::NAN, 0.0], "alpha beta", &cfg)
        .is_err());
    assert!(model.align_audio(&[0.1; 320], "   ", &cfg).is_err());

    // 1. Multi-window synthetic burst produces actual aligned (non-Missing) monotonic spans.
    let audio: Vec<f32> = (0..40_000)
        .map(|i| ((i as f32) * 0.08).sin() * 0.25)
        .collect();
    let report = model
        .align_audio(&audio, "alpha beta gamma delta epsilon zeta", &cfg)
        .unwrap();
    assert!(report.validate().is_ok());
    assert_eq!(report.total_samples, 40_000);
    assert_eq!(report.words.len(), 6);
    assert!(report.words.iter().any(|w| w.state != WordState::Missing));

    // 2. Non-uniform long audio with nw > 64 (72 words) and pure leading silence window:
    // window 0 ([0, 16_000)) is silence so cursor must stay at 0 and words must distribute across
    // later active windows rather than cramming into Window 1.
    let mut lead_silence = vec![0.0f32; 16_000];
    lead_silence.extend((0..64_000).map(|i| ((i as f32) * 0.08).sin() * 0.25));
    let many_words: String = (0..72).map(|_| "a").collect::<Vec<_>>().join(" ");
    let rep_72 = model.align_audio(&lead_silence, &many_words, &cfg).unwrap();
    assert!(rep_72.validate().is_ok());
    assert_eq!(rep_72.words.len(), 72);
    assert!(
        rep_72.words[0].start_sample.is_some_and(|s| s >= 16_000),
        "first word after 16_000-sample leading silence must start >= 16_000, got {:?}",
        rep_72.words[0].start_sample
    );
    let mut buckets = std::collections::BTreeSet::new();
    for w in &rep_72.words {
        if let Some(s) = w.start_sample {
            buckets.insert(s / 16_000);
        }
    }
    assert!(
        buckets.len() >= 3,
        "words must distribute across >= 3 active 16k windows, got buckets {buckets:?}"
    );
    assert!(
        rep_72
            .words
            .iter()
            .any(|w| w.start_sample.is_some_and(|s| s >= 48_000)),
        "words must reach the final third (>= 48_000 samples)"
    );

    // 3. Short trailing window with multi-character words (where bare vs leading-space BPE lengths
    // can differ) must never overflow tok_cap and must succeed cleanly.
    let short_trail: Vec<f32> = (0..32_320)
        .map(|i| ((i as f32) * 0.08).sin() * 0.25)
        .collect();
    let multi_char_words: String = ["people", "important", "example", "alignment"]
        .iter()
        .cycle()
        .take(30)
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    let rep_trail = model
        .align_audio(&short_trail, &multi_char_words, &cfg)
        .unwrap();
    assert!(rep_trail.validate().is_ok());
    assert_eq!(rep_trail.words.len(), 30);
    assert_eq!(rep_trail.total_samples, 32_320);

    // 4. Multi-window language support: multilingual "es" succeeds; .en rejects "es".
    let rep_es = model
        .align_audio_with_language(&audio, "alpha beta", Some("es"), &cfg)
        .unwrap();
    assert!(rep_es.validate().is_ok());
    let en_model = small_synthetic_model(51_864);
    assert!(en_model
        .align_audio_with_language(&audio, "alpha beta", Some("es"), &cfg)
        .is_err());
    assert!(en_model
        .align_audio_with_language(&audio, "alpha beta", Some("en"), &cfg)
        .unwrap()
        .validate()
        .is_ok());
}

#[test]
fn select_chunk_end_respects_first_word_bpe_expansion_and_commit_stops_on_missing_runs() {
    // Blocker 2 direct regression: at cursor=1, bare word costs 3 tokens while leading-space
    // continuation costs 1 token. With tok_cap=4, only cursor=1 (3) + cursor=2 (1) = 4 fit,
    // NOT 4 words (which cont_tok_lens alone would wrongly allow).
    let first_lens = [1, 3, 2, 2, 2];
    let cont_lens = [1, 1, 1, 1, 1];
    assert_eq!(select_chunk_end(&first_lens, &cont_lens, 1, 4, 10), 3);
    assert_eq!(select_chunk_end(&first_lens, &cont_lens, 1, 2, 10), 1);

    // Blocker 1 direct regression: compute_commit_count must NOT jump over >=2 Missing future words.
    let w_ok = |i, e| synthetic_word(i, "ok", Some(0), Some(e), WordState::Aligned);
    let w_miss = |i| synthetic_word(i, "miss", None, None, WordState::Missing);
    // handoff_global = 12_800 + (16_000 - 12_800)/2 = 14_400 (eff_ws = 0).
    let two_missing = vec![w_ok(0, 4_000), w_miss(1), w_miss(2), w_ok(3, 10_000)];
    assert_eq!(
        compute_commit_count(&two_missing, false, 0, 16_000, 12_800),
        1
    );
    let single_missing = vec![w_ok(0, 4_000), w_miss(1), w_ok(2, 10_000)];
    assert_eq!(
        compute_commit_count(&single_missing, false, 0, 16_000, 12_800),
        3
    );
    let all_missing = vec![w_miss(0), w_miss(1)];
    assert_eq!(
        compute_commit_count(&all_missing, false, 0, 16_000, 12_800),
        0
    );
    let crossed_handoff = vec![w_ok(0, 4_000), w_ok(1, 15_000)];
    assert_eq!(
        compute_commit_count(&crossed_handoff, false, 0, 16_000, 12_800),
        1
    );
}

#[test]
fn stitch_window_reports_refuses_invalid_inputs_partial_overlap_and_oob_window() {
    let w0 = synthetic_word(0, "alpha", Some(0), Some(1_000), WordState::Aligned);
    let r0 = synthetic_report(2_000, vec![w0.clone()], vec![]);
    // Empty reports & zero total_samples.
    assert!(stitch_window_reports(&[], 2_000).is_err());
    assert!(stitch_window_reports(&[(0, r0.clone())], 0).is_err());
    // Header mismatch.
    let mut bad_hdr = r0.clone();
    bad_hdr.model_sha256 = "b".repeat(64);
    assert!(stitch_window_reports(&[(0, r0.clone()), (1_000, bad_hdr)], 4_000).is_err());
    // Out-of-order & out-of-bounds win_start, plus win_start + rep.total_samples > total_samples.
    assert!(stitch_window_reports(&[(1_000, r0.clone()), (500, r0.clone())], 4_000).is_err());
    assert!(stitch_window_reports(&[(4_000, r0.clone())], 4_000).is_err());
    assert!(stitch_window_reports(&[(1_500, r0.clone())], 3_000).is_err());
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
    // Complete overlap collapse refused.
    assert!(stitch_window_reports(&[(0, r0.clone()), (0, r0.clone())], 2_000).is_err());
    // Partial overlap (gs=500 < prev=1_000 < ge=1_500) must be rejected, never silently clamped.
    let partial = synthetic_report(
        2_000,
        vec![synthetic_word(
            0,
            "beta",
            Some(0),
            Some(1_000),
            WordState::Aligned,
        )],
        vec![],
    );
    assert!(stitch_window_reports(&[(0, r0), (500, partial)], 3_000).is_err());
}
