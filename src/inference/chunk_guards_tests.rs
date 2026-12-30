use super::*;

#[cfg(not(feature = "std"))]
use alloc::vec;

#[test]
fn test_default_config_values() {
    let cfg = ChunkGuardConfig::default();
    assert!((cfg.no_speech_threshold - 0.6).abs() < f32::EPSILON);
    assert!((cfg.min_rms_energy - 0.005).abs() < f32::EPSILON);
    assert!((cfg.trailing_silence_secs - 1.5).abs() < f32::EPSILON);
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
    assert!((tail - 2.0).abs() < 0.05);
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
