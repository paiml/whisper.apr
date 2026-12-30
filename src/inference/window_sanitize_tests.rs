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
