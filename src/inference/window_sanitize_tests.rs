use super::*;

#[cfg(not(feature = "std"))]
use alloc::{string::ToString, vec};

const SR: u32 = 16_000;

fn seg(start: f32, end: f32, text: &str) -> Segment {
    Segment {
        start,
        end,
        text: text.to_string(),
        tokens: vec![],
        words: Vec::new(),
    }
}

fn silent_tail(speech_secs: usize, silence_secs: usize) -> Vec<f32> {
    let mut pcm = vec![0.05_f32; SR as usize * speech_secs];
    pcm.extend(vec![0.0_f32; SR as usize * silence_secs]);
    pcm
}

#[test]
fn test_multi_window_overlap_dedup_and_empty_drop() {
    let cfg = ChunkGuardConfig::default();
    let audio = vec![0.05_f32; SR as usize * 60];
    let segments = vec![
        seg(0.0, 29.0, "The quick brown fox jumps over the lazy dog."),
        seg(29.0, 32.0, "over the lazy dog!"),
        seg(30.0, 58.0, "the lazy dog and runs into the forest."),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].text, "The quick brown fox jumps over the lazy dog.");
    assert_eq!(out[1].text, "and runs into the forest.");
}

#[test]
fn test_trailing_silence_suppresses_outro_and_repeats() {
    let cfg = ChunkGuardConfig::default();
    let audio = silent_tail(28, 3);
    let outro = vec![
        seg(0.0, 27.5, "Welcome to the architecture overview."),
        seg(27.5, 30.0, "Thank you for watching!"),
    ];
    let out = sanitize_window_segments(outro, &audio, SR, &cfg);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "Welcome to the architecture overview.");

    let repeat = vec![
        seg(0.0, 27.0, "That concludes the benchmark run."),
        seg(27.0, 30.0, "see you soon see you soon see you soon"),
    ];
    let out_rep = sanitize_window_segments(repeat, &audio, SR, &cfg);
    assert_eq!(out_rep.len(), 1);
    assert_eq!(out_rep[0].text, "That concludes the benchmark run.");
}

#[test]
fn test_real_speech_on_silent_tail_preserved() {
    let cfg = ChunkGuardConfig::default();
    let audio = silent_tail(28, 3);
    let segments = vec![
        seg(0.0, 14.0, "First sentence in the recording."),
        seg(14.0, 27.5, "Final genuine remark before pause."),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 2);
    assert_eq!(out[1].text, "Final genuine remark before pause.");
}

#[test]
fn test_normal_speech_and_active_outro_preserved() {
    let cfg = ChunkGuardConfig::default();
    let audio = vec![0.05_f32; SR as usize * 30];
    let segments = vec![
        seg(0.0, 15.0, "Let us walk through the decoder."),
        seg(15.0, 30.0, "Thank you for watching!"),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].text, "Let us walk through the decoder.");
    assert_eq!(out[1].text, "Thank you for watching!");
}

#[test]
fn test_single_shared_word_not_stripped_across_sentences() {
    let cfg = ChunkGuardConfig::default();
    let audio = vec![0.05_f32; SR as usize * 30];
    let segments = vec![
        seg(0.0, 5.0, "Please check this."),
        seg(5.0, 10.0, "This is the main loop."),
        seg(12.0, 16.0, "Wait, is that right?"),
        seg(16.0, 17.0, "Right."),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 4);
    assert_eq!(out[1].text, "This is the main loop.");
    assert_eq!(out[3].text, "Right.");
}

#[test]
fn test_overlap_dedup_clears_stale_tokens_and_skips_distant_segments() {
    let cfg = ChunkGuardConfig::default();
    let audio = vec![0.05_f32; SR as usize * 60];
    let mut s1 = seg(0.0, 10.0, "We repeat alpha beta");
    s1.tokens = vec![1, 2, 3];
    let mut s2 = seg(10.2, 20.0, "alpha beta continues now");
    s2.tokens = vec![4, 5, 6];
    let mut s3 = seg(25.0, 35.0, "continues now far later");
    s3.tokens = vec![7, 8, 9];

    let out = sanitize_window_segments(vec![s1, s2, s3], &audio, SR, &cfg);
    assert_eq!(out.len(), 3);
    assert_eq!(out[1].text, "continues now");
    assert!(
        out[1].tokens.is_empty(),
        "mutated segment must clear tokens"
    );
    assert_eq!(out[2].text, "continues now far later");
    assert_eq!(out[2].tokens, vec![7, 8, 9]);
}

#[test]
fn test_187_silent_segment_suppressed_in_sanitize() {
    let cfg = ChunkGuardConfig::default();
    let mut audio = vec![0.05_f32; SR as usize * 15];
    audio.extend(vec![0.0_f32; SR as usize * 15]);
    let segments = vec![
        seg(0.0, 14.0, "Genuine spoken content."),
        seg(16.0, 28.0, "Hallucinated text during silence."),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "Genuine spoken content.");
}

#[test]
fn test_224_mixed_outro_preserves_leading_speech_and_clears_tokens() {
    let cfg = ChunkGuardConfig::default();
    let audio = silent_tail(28, 3);
    let mut mixed = seg(
        26.0,
        30.0,
        "That wraps up the demo. Thank you for watching!",
    );
    mixed.tokens = vec![10, 20, 30];
    let out = sanitize_window_segments(vec![mixed], &audio, SR, &cfg);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "That wraps up the demo.");
    assert!(out[0].tokens.is_empty());
}

#[test]
fn test_224_active_outro_before_silent_tail_preserved() {
    let cfg = ChunkGuardConfig::default();
    let audio = silent_tail(55, 5);
    let segments = vec![
        seg(0.0, 50.0, "Main presentation content."),
        seg(50.0, 55.0, "Thank you for watching!"),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 2);
    assert_eq!(out[1].text, "Thank you for watching!");
}

#[test]
fn test_224_multiple_hallucinated_outros_over_silent_tail_all_popped() {
    let cfg = ChunkGuardConfig::default();
    // Low-level noise (0.002) is below min_rms_energy (0.005) so it counts as
    // trailing silence, yet above min_rms_energy * 0.25 (0.00125) so #187 keeps
    // the segments for the #224 multi-segment outro loop to strip.
    let mut audio = vec![0.05_f32; SR as usize * 27];
    audio.extend(vec![0.002_f32; SR as usize * 6]);
    let segments = vec![
        seg(0.0, 26.5, "Actual technical summary."),
        seg(27.5, 29.5, "Thank you for watching!"),
        seg(29.5, 32.0, "Please subscribe."),
    ];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "Actual technical summary.");
}

#[test]
fn test_224_zero_trailing_silence_threshold_does_not_suppress() {
    let cfg = ChunkGuardConfig {
        trailing_silence_secs: 0.0,
        ..ChunkGuardConfig::default()
    };
    let audio = vec![0.05_f32; SR as usize * 10];
    let segments = vec![seg(0.0, 10.0, "Thank you for watching!")];
    let out = sanitize_window_segments(segments, &audio, SR, &cfg);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].text, "Thank you for watching!");
}
