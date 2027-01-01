use super::*;

#[cfg(not(feature = "std"))]
use alloc::vec;

fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
    let diff = a - b;
    diff < tol && -diff < tol
}

#[test]
fn test_default_config_values() {
    let cfg = ChunkGuardConfig::default();
    assert!(approx_eq(cfg.no_speech_threshold, 0.6, f32::EPSILON));
    assert!(approx_eq(cfg.min_rms_energy, 0.005, f32::EPSILON));
    assert!(approx_eq(cfg.trailing_silence_secs, 1.5, f32::EPSILON));
    assert_eq!(cfg.max_overlap_words, 20);
}

#[test]
fn test_187_suppresses_high_no_speech_and_low_rms() {
    let cfg = ChunkGuardConfig::default();
    assert!(should_suppress_no_speech(0.85, 0.003, &cfg));
    assert!(should_suppress_no_speech(0.6, 0.0049, &cfg));
}

#[test]
fn test_187_suppresses_near_zero_rms_even_with_low_no_speech() {
    let cfg = ChunkGuardConfig::default();
    assert!(should_suppress_no_speech(0.1, 0.0, &cfg));
    assert!(should_suppress_no_speech(0.05, 0.001, &cfg));
}

#[test]
fn test_187_preserves_active_and_quiet_speech() {
    let cfg = ChunkGuardConfig::default();
    assert!(!should_suppress_no_speech(0.95, 0.02, &cfg));
    assert!(!should_suppress_no_speech(0.25, 0.003, &cfg));
    assert!(!should_suppress_no_speech(0.59, 0.004, &cfg));
}

#[test]
fn test_187_nan_and_non_finite_safe() {
    let cfg = ChunkGuardConfig::default();
    assert!(!should_suppress_no_speech(0.9, f32::NAN, &cfg));
    assert!(!should_suppress_no_speech(0.9, f32::INFINITY, &cfg));
    assert!(!should_suppress_no_speech(f32::NAN, 0.003, &cfg));
    assert!(should_suppress_no_speech(f32::NAN, 0.0, &cfg));
}

#[test]
fn test_224_detect_trailing_silence_duration() {
    let cfg = ChunkGuardConfig::default();
    let sr = 16_000_u32;
    let mut pcm = vec![0.1_f32; sr as usize * 2];
    pcm.extend(vec![0.0_f32; sr as usize * 2]);

    let tail = detect_trailing_silence_secs(&pcm, sr, &cfg);
    assert!(approx_eq(tail, 2.0, 0.05));
    assert!(tail >= cfg.trailing_silence_secs);
}

#[test]
fn test_224_detect_trailing_silence_active_speech_and_edges() {
    let cfg = ChunkGuardConfig::default();
    let sr = 16_000_u32;
    let speech = vec![0.05_f32; sr as usize];
    assert_eq!(detect_trailing_silence_secs(&speech, sr, &cfg), 0.0);
    assert_eq!(detect_trailing_silence_secs(&[], sr, &cfg), 0.0);
    assert_eq!(detect_trailing_silence_secs(&speech, 0, &cfg), 0.0);
}

#[test]
fn test_224_known_outro_hallucinations() {
    assert!(is_hallucination_outro("Thank you for watching!"));
    assert!(is_hallucination_outro("Thanks for watching."));
    assert!(is_hallucination_outro("Please subscribe to the channel."));
    assert!(is_hallucination_outro(
        "That wraps up the demo. Thank you for watching!"
    ));
    assert!(!is_hallucination_outro(
        "Thank you for reviewing the pull request."
    ));
    assert!(!is_hallucination_outro(""));
}

#[test]
fn test_224_repeated_trailing_phrase_detection() {
    assert!(is_hallucination_outro("we finished, yes, yes, yes."));
    assert!(is_hallucination_outro("good night, good night, good night"));
    assert!(is_hallucination_outro(
        "see you soon see you soon see you soon"
    ));
    assert!(!is_hallucination_outro("very very clear audio"));
    assert!(!is_hallucination_outro(
        "the quick brown fox jumps over the lazy dog"
    ));
}

#[test]
fn test_overlap_dedup_two_words() {
    let prev = "We measured the throughput across four cores";
    let next = "four cores and recorded zero regressions.";
    assert_eq!(
        deduplicate_overlap_words(prev, next, 20),
        "and recorded zero regressions."
    );
}

#[test]
fn test_overlap_dedup_eight_words() {
    let prev = "Intro text before the boundary one two three four five six seven eight";
    let next = "one two three four five six seven eight Next Sentence Starts Here!";
    assert_eq!(
        deduplicate_overlap_words(prev, next, 20),
        "Next Sentence Starts Here!"
    );
}

#[test]
fn test_overlap_dedup_fifteen_words() {
    let overlap = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15";
    let prev = "prefix a b c w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15";
    let next = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 Tail Word!";
    assert_eq!(overlap.split_whitespace().count(), 15);
    assert_eq!(deduplicate_overlap_words(prev, next, 20), "Tail Word!");
}

#[test]
fn test_overlap_dedup_case_and_punctuation_preserves_remainder() {
    let prev = "First chunk ends with Hello, World.";
    let next = "hello world! Next, Keep Exact-Case & Punctuation?";
    assert_eq!(
        deduplicate_overlap_words(prev, next, 20),
        "Next, Keep Exact-Case & Punctuation?"
    );
}

#[test]
fn test_overlap_dedup_no_overlap_preserves_next_chunk() {
    let prev = "Completely unrelated first chunk.";
    let next = "Brand New Second Chunk!";
    assert_eq!(
        deduplicate_overlap_words(prev, next, 20),
        "Brand New Second Chunk!"
    );
}

#[test]
fn test_overlap_dedup_full_duplicate_returns_empty() {
    let prev = "Trailing context alpha beta gamma.";
    let next = "Alpha, beta gamma!";
    assert_eq!(deduplicate_overlap_words(prev, next, 20), "");
}

#[test]
fn test_overlap_dedup_ignores_standalone_punctuation() {
    assert_eq!(
        deduplicate_overlap_words("hello world ...", "- hello world and more", 20),
        "and more"
    );
    assert_eq!(
        deduplicate_overlap_words("hello world ...", "- hello world", 20),
        ""
    );
    assert_eq!(
        deduplicate_overlap_words("bonjour !", "- bonjour monde", 20),
        "monde"
    );
}

#[test]
fn test_overlap_dedup_min_k_prevents_single_word_strip() {
    assert_eq!(
        deduplicate_overlap_words_min_k("...check this.", "This is the main loop.", 20, 2),
        "This is the main loop."
    );
    assert_eq!(
        deduplicate_overlap_words_min_k("...is that right?", "Right.", 20, 2),
        "Right."
    );
    assert_eq!(
        deduplicate_overlap_words_min_k("end with two words", "two words continue here", 20, 2),
        "continue here"
    );
}

#[test]
fn test_224_outro_word_boundary_anchored_and_strip() {
    assert!(!is_hallucination_outro("Please subscribed yesterday."));
    assert!(!is_hallucination_outro("Please subscriber count rose."));
    assert_eq!(strip_trailing_outro("Thank you for watching!"), "");
    assert_eq!(
        strip_trailing_outro("That wraps up the demo. Thank you for watching!"),
        "That wraps up the demo."
    );
    assert_eq!(
        strip_trailing_outro("That is all. bye bye bye"),
        "That is all."
    );
    assert_eq!(
        strip_trailing_outro("see you soon see you soon see you soon"),
        ""
    );
    assert_eq!(
        strip_trailing_outro("Normal closing remark."),
        "Normal closing remark."
    );
}

#[test]
fn test_224_detect_trailing_silence_extreme_min_rms_overflow_guard() {
    let cfg = ChunkGuardConfig {
        min_rms_energy: 1.0e20,
        ..ChunkGuardConfig::default()
    };
    let speech = vec![0.1_f32; 16_000];
    assert_eq!(detect_trailing_silence_secs(&speech, 16_000, &cfg), 0.0);
}

#[test]
fn test_204_active_speech_duration_and_non_pcm_guard() {
    let cfg = ChunkGuardConfig::default();
    let sr = 16_000_u32;
    let mut pcm = vec![0.05_f32; sr as usize * 10];
    pcm.extend(vec![0.0_f32; sr as usize * 20]);
    assert!(approx_eq(
        active_speech_duration_secs(&pcm, sr, &cfg),
        10.0,
        0.05
    ));
    assert_eq!(active_speech_duration_secs(&[], sr, &cfg), 0.0);
    assert_eq!(active_speech_duration_secs(&pcm, 0, &cfg), 0.0);

    // Out-of-range synthetic sample-index buffers are rejected as non-PCM.
    let index_buf: Vec<f32> = (0..sr as usize * 10).map(|i| i as f32).collect();
    assert_eq!(active_speech_duration_secs(&index_buf, sr, &cfg), 0.0);
}

#[test]
fn test_204_count_speech_units_latin_and_cjk() {
    assert_eq!(count_speech_units(""), 0);
    assert_eq!(count_speech_units("   ...  "), 0);
    assert_eq!(count_speech_units("The letter ran as follows."), 5);
    assert_eq!(count_speech_units("今日は晴れです。"), 4);
}

#[test]
fn test_204_is_sparse_edge_cue_boundaries() {
    let cfg = ChunkGuardConfig::default();
    let sr = 16_000_u32;
    let active_30s = vec![0.05_f32; sr as usize * 30];

    // 5 words over 29.98 s on 30 s active speech reaching edge -> sparse
    assert!(is_sparse_edge_cue(
        29.98,
        true,
        "The letter ran as follows.",
        30.0,
        &active_30s,
        sr,
        &cfg
    ));

    // Normal density (>= 0.5 wps: 16 words in 30 s) -> NOT sparse
    assert!(!is_sparse_edge_cue(
        29.98,
        true,
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen",
        30.0,
        &active_30s,
        sr,
        &cfg
    ));

    // Not reaching edge -> NOT sparse
    assert!(!is_sparse_edge_cue(
        25.0,
        false,
        "The letter ran as follows.",
        30.0,
        &active_30s,
        sr,
        &cfg
    ));

    // Window <= 20 s -> NOT sparse
    assert!(!is_sparse_edge_cue(
        19.9,
        true,
        "The letter ran as follows.",
        20.0,
        &active_30s[..sr as usize * 20],
        sr,
        &cfg
    ));

    // Short span < 8 s -> NOT sparse
    assert!(!is_sparse_edge_cue(
        7.5,
        true,
        "Hello.",
        30.0,
        &active_30s,
        sr,
        &cfg
    ));

    // Mostly silent (2 s active + 28 s silence) -> NOT sparse
    let mut mostly_silent = vec![0.05_f32; sr as usize * 2];
    mostly_silent.extend(vec![0.0_f32; sr as usize * 28]);
    assert!(!is_sparse_edge_cue(
        29.98,
        true,
        "The letter ran as follows.",
        30.0,
        &mostly_silent,
        sr,
        &cfg
    ));
}
