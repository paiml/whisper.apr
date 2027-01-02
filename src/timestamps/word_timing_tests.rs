use super::*;
use crate::{Segment, WordTimestamp};

fn make_word(word: &str, start: f32, end: f32, probability: f32) -> WordTimestamp {
    WordTimestamp {
        word: word.to_string(),
        start,
        end,
        probability,
    }
}

#[test]
fn align_words_in_span_produces_monotonic_in_segment_word_times() {
    // 2 words (1 token each), 100 frames (2.0s at 50 Hz), segment [0.20, 1.40].
    // Token 0 peaks at frame 20 (0.40s); Token 1 peaks at frame 55 (1.10s).
    let total_frames = 100;
    let mut avg_attn = vec![0.01_f32; 2 * total_frames];
    avg_attn[20] = 0.95;
    avg_attn[total_frames + 55] = 0.95;

    let words = align_words_in_span(
        &["hello", "world"],
        &avg_attn,
        &[(0, 1), (1, 2)],
        &[-0.1, -0.2],
        total_frames,
        0.20,
        1.40,
    )
    .expect("align words");

    assert_eq!(words.len(), 2);
    assert_eq!(words[0].word, "hello");
    assert_eq!(words[1].word, "world");
    assert!(words[0].start >= 0.20 && words[0].start <= words[0].end);
    assert!(words[0].end <= words[1].start);
    assert!(words[1].start <= words[1].end && words[1].end <= 1.40);
    assert!(words[0].probability > 0.8 && words[0].probability <= 1.0);
    assert!(words[1].probability > 0.7 && words[1].probability <= 1.0);

    let seg = Segment {
        start: 0.20,
        end: 1.40,
        text: "hello world".to_string(),
        tokens: Vec::new(),
        words,
    };
    validate_segment_words(&[seg]).expect("valid words");
}

#[test]
fn validate_segment_words_rejects_inverted_overlapping_out_of_bounds_and_nan() {
    let inverted = Segment {
        start: 0.0,
        end: 2.0,
        text: "bad".to_string(),
        tokens: Vec::new(),
        words: vec![make_word("bad", 1.2, 0.8, 0.9)],
    };
    assert!(validate_segment_words(&[inverted]).is_err());

    let overlapping = Segment {
        start: 0.0,
        end: 2.0,
        text: "a b".to_string(),
        tokens: Vec::new(),
        words: vec![make_word("a", 0.0, 1.0, 0.9), make_word("b", 0.8, 1.5, 0.9)],
    };
    assert!(validate_segment_words(&[overlapping]).is_err());

    let outside = Segment {
        start: 1.0,
        end: 2.0,
        text: "early".to_string(),
        tokens: Vec::new(),
        words: vec![make_word("early", 0.5, 1.5, 0.9)],
    };
    assert!(validate_segment_words(&[outside]).is_err());

    let nan_time = Segment {
        start: 0.0,
        end: 2.0,
        text: "nan".to_string(),
        tokens: Vec::new(),
        words: vec![make_word("nan", f32::NAN, 1.0, 0.9)],
    };
    assert!(validate_segment_words(&[nan_time]).is_err());

    let bad_prob = Segment {
        start: 0.0,
        end: 2.0,
        text: "prob".to_string(),
        tokens: Vec::new(),
        words: vec![make_word("prob", 0.0, 1.0, 1.5)],
    };
    assert!(validate_segment_words(&[bad_prob]).is_err());
}

#[test]
fn split_segments_by_max_len_1_split_on_word_emits_one_word_per_cue() {
    let seg = Segment {
        start: 0.0,
        end: 2.0,
        text: "Hello brave world".to_string(),
        tokens: Vec::new(),
        words: vec![
            make_word("Hello", 0.1, 0.5, 0.9),
            make_word("brave", 0.6, 1.1, 0.85),
            make_word("world", 1.2, 1.9, 0.95),
        ],
    };

    let split = split_segments_by_max_len(&[seg], 1, true);
    assert_eq!(split.len(), 3);
    assert_eq!(split[0].text, "Hello");
    assert!((split[0].start - 0.1).abs() < 1e-6);
    assert!((split[0].end - 0.5).abs() < 1e-6);
    assert_eq!(split[1].text, "brave");
    assert!((split[1].start - 0.6).abs() < 1e-6);
    assert!((split[1].end - 1.1).abs() < 1e-6);
    assert_eq!(split[2].text, "world");
    assert!((split[2].start - 1.2).abs() < 1e-6);
    assert!((split[2].end - 1.9).abs() < 1e-6);
    validate_segment_words(&split).expect("split cues valid");
}

#[test]
fn split_segments_by_max_len_packs_and_splits_characters_when_not_sow() {
    let seg = Segment {
        start: 0.0,
        end: 3.0,
        text: "hi elephant ok".to_string(),
        tokens: Vec::new(),
        words: vec![
            make_word("hi", 0.0, 0.4, 0.9),
            make_word("elephant", 1.0, 2.0, 0.8),
            make_word("ok", 2.2, 2.8, 0.9),
        ],
    };

    // With split_on_word = true and max_len = 11: "hi elephant" is 11 chars -> stays together, "ok" separate.
    let packed = split_segments_by_max_len(core::slice::from_ref(&seg), 11, true);
    assert_eq!(packed.len(), 2);
    assert_eq!(packed[0].text, "hi elephant");
    assert_eq!(packed[1].text, "ok");

    // With split_on_word = false and max_len = 4: "elephant" splits into "elep" [1.0, 1.5] and "hant" [1.5, 2.0].
    let char_split = split_segments_by_max_len(&[seg], 4, false);
    assert_eq!(char_split.len(), 4);
    assert_eq!(char_split[0].text, "hi");
    assert_eq!(char_split[1].text, "elep");
    assert!((char_split[1].start - 1.0).abs() < 1e-5);
    assert!((char_split[1].end - 1.5).abs() < 1e-5);
    assert_eq!(char_split[2].text, "hant");
    assert!((char_split[2].start - 1.5).abs() < 1e-5);
    assert!((char_split[2].end - 2.0).abs() < 1e-5);
    assert_eq!(char_split[3].text, "ok");
    validate_segment_words(&char_split).expect("char-split cues valid");
}

#[test]
fn timeline_helpers_preserve_word_invariants() {
    let mut words = vec![
        make_word("one", 0.2, 0.8, 0.9),
        make_word("two", 0.9, 1.6, 0.8),
    ];
    shift_and_clamp_words(&mut words, 0.0, 1.5, 10.0);
    assert!((words[0].start - 10.2).abs() < 1e-5);
    assert!((words[1].end - 11.5).abs() < 1e-5);

    let seg = Segment {
        start: 0.0,
        end: 10.0,
        text: "First sentence. Second sentence.".to_string(),
        tokens: Vec::new(),
        words: vec![
            make_word("First", 0.1, 1.0, 0.9),
            make_word("sentence.", 1.1, 2.5, 0.9),
            make_word("Second", 5.0, 6.2, 0.9),
            make_word("sentence.", 6.3, 8.0, 0.9),
        ],
    };
    let parts = crate::timestamps::split_long_segments(&[seg], 5.0);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].words.len(), 2);
    assert_eq!(parts[1].words.len(), 2);
    assert!((parts[0].start - 0.1).abs() < 1e-5);
    assert!((parts[0].end - 2.5).abs() < 1e-5);
    assert!((parts[1].start - 5.0).abs() < 1e-5);
    assert!((parts[1].end - 8.0).abs() < 1e-5);
    validate_segment_words(&parts).expect("partitioned sentences valid");
}

#[cfg(feature = "std")]
#[test]
fn populate_window_word_timestamps_end_to_end_on_synthetic_whisper() {
    use crate::model::ModelConfig;
    use crate::tokenizer::Tokenizer;
    use crate::WhisperApr;

    let mut cfg = ModelConfig::tiny();
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 1;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 2;
    let model = WhisperApr::from_config(cfg);
    let Tokenizer::Bpe(bpe) = model.raw_tokenizer() else {
        panic!("expected Whisper BPE tokenizer");
    };

    // 1.5s of audio -> 75 active frames at 50 Hz; synthetic encoder features [1500 * 16].
    let enc_frames = 100usize;
    let d_model = model.model_config().n_text_state as usize;
    let encoder_output = vec![0.05_f32; enc_frames * d_model];
    let mut segments = vec![Segment {
        start: 0.1,
        end: 1.4,
        text: "alpha beta gamma".to_string(),
        tokens: Vec::new(),
        words: Vec::new(),
    }];

    populate_window_word_timestamps(
        model.decoder(),
        model.model_config(),
        bpe,
        &encoder_output,
        24_000,
        Some("en"),
        &mut segments,
    )
    .expect("populate word timestamps");

    assert_eq!(segments[0].words.len(), 3);
    assert_eq!(segments[0].words[0].word, "alpha");
    assert_eq!(segments[0].words[1].word, "beta");
    assert_eq!(segments[0].words[2].word, "gamma");
    validate_segment_words(&segments).expect("end-to-end words satisfy all invariants");
}

#[cfg(feature = "std")]
#[test]
fn moonshine_model_refuses_word_timestamps_in_library_api() {
    use crate::{TranscribeOptions, WhisperApr};

    let model = WhisperApr::moonshine_tiny();
    let audio = vec![0.0_f32; 16_000];
    let opts = TranscribeOptions {
        word_timestamps: true,
        ..Default::default()
    };
    let err = model
        .transcribe(&audio, opts)
        .expect_err("Moonshine must refuse word_timestamps");
    assert!(
        err.to_string().contains("word_timestamps"),
        "unexpected error: {err}"
    );
}

#[test]
fn clamp_helpers_never_panic_on_inverted_or_nan_bounds() {
    let mut words = vec![
        make_word("a", f32::NAN, 1.5, 0.9),
        make_word("b", 2.0, f32::NAN, 0.8),
    ];
    shift_and_clamp_words(&mut words, 5.0, 2.0, f32::NAN);
    assert!(words
        .iter()
        .all(|w| w.start.is_finite() && w.end.is_finite()));
    assert!(words[0].start <= words[0].end && words[0].end <= words[1].start);

    let mut dst = vec![make_word("first", f32::NAN, f32::NAN, 0.9)];
    let src = vec![make_word("second", 3.0, 1.0, 0.8)];
    merge_words_monotonic(&mut dst, src, 4.0, 1.0);
    assert_eq!(dst.len(), 2);
    assert!(dst[1].start.is_finite() && dst[1].end.is_finite() && dst[1].start <= dst[1].end);

    let bad_word_seg = Segment {
        start: 0.0,
        end: 2.0,
        text: "elephant".to_string(),
        tokens: Vec::new(),
        words: vec![
            make_word("elephant", 2.0, 1.0, 0.9),
            make_word("giraffe", f32::NAN, 1.5, 0.9),
        ],
    };
    let split = split_segments_by_max_len(&[bad_word_seg], 4, false);
    assert_eq!(split.len(), 4);
    assert!(split
        .iter()
        .all(|s| s.start.is_finite() && s.end.is_finite() && s.start <= s.end));
}

#[test]
fn split_segments_by_max_len_skips_empty_and_whitespace_words() {
    let seg = Segment {
        start: 0.0,
        end: 2.0,
        text: "hi ok".to_string(),
        tokens: Vec::new(),
        words: vec![
            make_word("", 0.0, 0.1, 0.9),
            make_word("hi", 0.1, 0.5, 0.9),
            make_word("   ", 0.5, 0.6, 0.9),
            make_word("ok", 0.6, 1.0, 0.9),
            make_word("", 1.0, 1.1, 0.9),
        ],
    };
    let split = split_segments_by_max_len(&[seg], 10, true);
    assert_eq!(split.len(), 1);
    assert_eq!(split[0].text, "hi ok");
    assert_eq!(split[0].words.len(), 2);
    validate_segment_words(&split).expect("empty words skipped cleanly");
}

#[test]
fn split_long_segments_handles_cjk_no_whitespace_and_mismatched_words() {
    // CJK punctuation splits without whitespace: single spanning word splits cleanly.
    let cjk = Segment {
        start: 0.0,
        end: 10.0,
        text: "你好。世界。".to_string(),
        tokens: Vec::new(),
        words: vec![make_word("你好。世界。", 0.0, 6.0, 0.9)],
    };
    let cjk_parts = crate::timestamps::split_long_segments(&[cjk], 5.0);
    assert_eq!(cjk_parts.len(), 2);
    assert_eq!(cjk_parts[0].text, "你好。");
    assert_eq!(cjk_parts[0].words.len(), 1);
    assert_eq!(cjk_parts[0].words[0].word, "你好。");
    assert!((cjk_parts[0].start - 0.0).abs() < 1e-5);
    assert!((cjk_parts[0].end - 3.0).abs() < 1e-5);
    assert_eq!(cjk_parts[1].text, "世界。");
    assert_eq!(cjk_parts[1].words.len(), 1);
    assert_eq!(cjk_parts[1].words[0].word, "世界。");
    assert!((cjk_parts[1].start - 3.0).abs() < 1e-5);
    assert!((cjk_parts[1].end - 6.0).abs() < 1e-5);
    validate_segment_words(&cjk_parts).expect("CJK partitioned words valid");

    // Mismatched extra words: must NOT dump extra words into last sentence or drop words.
    let mismatched = Segment {
        start: 0.0,
        end: 10.0,
        text: "One. Two.".to_string(),
        tokens: Vec::new(),
        words: vec![
            make_word("One.", 0.0, 2.0, 0.9),
            make_word("Two.", 2.0, 4.0, 0.9),
            make_word("Extra", 4.0, 6.0, 0.9),
        ],
    };
    assert!(
        partition_words_for_sentences(&mismatched, &["One.".to_string(), "Two.".to_string()])
            .is_none()
    );
    let kept = crate::timestamps::split_long_segments(&[mismatched], 5.0);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].words.len(), 3);
}
