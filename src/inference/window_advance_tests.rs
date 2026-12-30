//! Synthetic unit tests for #204 early-stop window advancement in `transcribe_windows`.

use crate::{Segment, TranscribeOptions, TranscriptionResult, WhisperApr};

fn synth_audio(seconds: usize) -> Vec<f32> {
    vec![0.1f32; seconds * 16_000]
}

#[test]
fn conservative_untimed_advance_never_jumps_full_30s() {
    let win = WhisperApr::CHUNK_SAMPLES; // 480_000 (30 s)
    let short = WhisperApr::conservative_untimed_advance("alpha beta gamma", win);
    assert!(short >= WhisperApr::MIN_ADVANCE_SAMPLES);
    assert!(short <= win / 2);

    let long_text = "word ".repeat(200);
    let capped = WhisperApr::conservative_untimed_advance(&long_text, win);
    assert_eq!(capped, win / 2);
}

#[test]
fn transcribe_windows_early_stop_4s_and_12s_do_not_drop_passages() {
    let audio = synth_audio(45);
    let mut starts_seen = Vec::new();
    let res = WhisperApr::transcribe_windows(&audio, &TranscribeOptions::default(), |win, _| {
        let len = win.len();
        let idx = starts_seen.len();
        starts_seen.push(len);
        let seg = match idx {
            0 => Segment {
                start: 0.0,
                end: 4.0,
                text: "first sentence".into(),
                tokens: vec![],
            },
            1 => Segment {
                start: 0.0,
                end: 12.0,
                text: "second passage".into(),
                tokens: vec![],
            },
            _ => Segment {
                start: 0.0,
                end: len as f32 / 16_000.0,
                text: "final part".into(),
                tokens: vec![],
            },
        };
        Ok(TranscriptionResult {
            text: seg.text.clone(),
            language: "en".into(),
            segments: vec![seg],
            profiling: None,
        })
    })
    .expect("synthetic transcribe_windows must succeed");

    assert!(res.text.contains("first sentence"));
    assert!(res.text.contains("second passage"));
    assert!(res.text.contains("final part"));
    assert!(starts_seen.len() >= 3);
}

#[test]
fn transcribe_windows_untimed_early_stop_does_not_skip_30s() {
    let audio = synth_audio(45);
    let mut calls = 0usize;
    let res = WhisperApr::transcribe_windows(&audio, &TranscribeOptions::default(), |_, _| {
        calls += 1;
        Ok(TranscriptionResult {
            text: format!("part{calls}"),
            language: "en".into(),
            segments: vec![],
            profiling: None,
        })
    })
    .expect("synthetic untimed window must succeed");

    // 45s audio with conservative advance must visit >= 3 windows (not jump 0 -> 30s -> done in 2).
    assert!(calls >= 3, "expected >= 3 calls, got {calls}");
    assert!(res.text.contains("part1"));
    assert!(res.text.contains("part2"));
}

#[test]
fn transcribe_windows_true_silence_advances_full_stride() {
    let audio = synth_audio(60);
    let mut calls = 0usize;
    let res = WhisperApr::transcribe_windows(&audio, &TranscribeOptions::default(), |_, _| {
        calls += 1;
        Ok(TranscriptionResult {
            text: String::new(),
            language: "en".into(),
            segments: vec![],
            profiling: None,
        })
    })
    .expect("silent windows must succeed");

    assert!(res.text.is_empty());
    assert!(
        calls <= 3,
        "true silence should advance full stride, got {calls}"
    );
}
