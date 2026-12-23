//! The window loop is shared by every backend (contract
//! `whisper-chunk-advance-v1`).
//!
//! No model is loaded. The audio carries its own sample index.

use crate::{Segment, TranscribeOptions, TranscriptionResult, WhisperApr};

const RATE: f32 = 16_000.0;

fn audio(secs: usize) -> Vec<f32> {
    (0..secs * 16_000).map(|i| i as f32).collect()
}

fn result(segments: Vec<Segment>) -> TranscriptionResult {
    TranscriptionResult {
        text: segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        language: "en".to_string(),
        segments,
        profiling: None,
    }
}

/// One word per second, named after the second it is spoken in: "s0 s1 .. s69".
/// A second that is decoded twice or never shows up in the text.
fn words_in(window: &[f32]) -> Vec<String> {
    let from = (window[0] / RATE).round() as usize;
    (from..from + window.len() / 16_000)
        .map(|s| format!("s{s}"))
        .collect()
}

fn assert_every_second_once(out: &TranscriptionResult, secs: usize) {
    let want: Vec<String> = (0..secs).map(|s| format!("s{s}")).collect();
    assert_eq!(out.text, want.join(" "), "text");
    let cues: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(cues.join(" "), want.join(" "), "cues");
    for pair in out.segments.windows(2) {
        assert!(pair[1].start >= pair[0].end - 0.01, "{pair:?} overlap");
    }
}

/// The loop ends when a cue is kept to the edge and a tail of under a second with no
/// speech follows. An advance of "what was covered" alone would be zero there.
#[test]
fn a_silent_short_tail_ends_the_loop() {
    let recording = &audio(31)[..(30.7 * RATE) as usize];
    let mut windows = 0;
    let out = WhisperApr::transcribe_windows(recording, &TranscribeOptions::default(), |w, _| {
        windows += 1;
        assert!(windows < 10, "the loop does not end");
        if w[0] > 0.0 {
            return Ok(result(vec![]));
        }
        Ok(result(vec![Segment {
            start: 0.0,
            end: 30.0,
            text: words_in(w).join(" "),
            tokens: vec![],
        }]))
    })
    .expect("the stand-in decoder never fails");
    assert_every_second_once(&out, 30);
}
