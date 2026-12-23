//! The window loop is shared by every backend (contract
//! `whisper-chunk-advance-v1`, FALSIFY-CHUNKGAP-007..012).
//!
//! No model is loaded. The audio carries its own sample index, so the stand-in
//! decoder below knows which window it was handed and can answer the way
//! Whisper does: it closes the sentences that end inside the window and stops.

use crate::{Segment, TranscribeOptions, TranscriptionResult, WhisperApr, WhisperError};

const RATE: f32 = 16_000.0;

/// `(start, end, text)` in seconds. Sentences run across 30 s and 60 s, where a
/// loop with a constant stride cuts them.
const SPEECH: &[(f32, f32, &str)] = &[
    (0.5, 9.0, "alpha"),
    (9.5, 18.0, "bravo"),
    (18.5, 26.0, "charlie"),
    (26.0, 33.0, "delta"),
    (33.5, 42.0, "echo"),
    (42.5, 52.5, "foxtrot"),
    (52.5, 61.0, "golf"),
    (61.5, 69.0, "hotel"),
];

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

/// Every sentence that starts and ends inside the window, in window-local time.
fn closed_sentences(window: &[f32]) -> TranscriptionResult {
    let from = window[0] / RATE;
    let to = from + window.len() as f32 / RATE;
    result(
        SPEECH
            .iter()
            .filter(|&&(start, end, _)| start >= from - 0.01 && end <= to)
            .map(|&(start, end, text)| Segment {
                start: (start - from).max(0.0),
                end: end - from,
                text: text.to_string(),
                tokens: vec![],
            })
            .collect(),
    )
}

/// FALSIFY-CHUNKGAP-007 — a sentence that runs across a window edge is decoded
/// again by the next window. A constant 30 s stride loses "delta" and "golf".
#[test]
fn no_sentence_is_lost_at_a_window_edge() {
    let out =
        WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |window, _| {
            Ok(closed_sentences(window))
        })
        .expect("the stand-in decoder never fails");

    let want: Vec<&str> = SPEECH.iter().map(|s| s.2).collect();
    let cues: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(cues, want, "every sentence once, in order");
    assert_eq!(out.text, want.join(" "), "the text agrees with the cues");
    for (cue, &(start, end, text)) in out.segments.iter().zip(SPEECH) {
        assert!(
            (cue.start - start).abs() < 0.01 && (cue.end - end).abs() < 0.01,
            "{text}: cue {:.2}..{:.2}, spoken {start:.2}..{end:.2}",
            cue.start,
            cue.end
        );
    }
}

/// The caller's options reach every window, and each window fits the encoder.
#[test]
fn every_window_gets_the_options_and_fits_the_encoder() {
    let options = TranscribeOptions {
        hotwords: vec!["trueno".to_string()],
        repetition_penalty: true,
        ..TranscribeOptions::default()
    };
    let mut windows = 0;
    WhisperApr::transcribe_windows(&audio(70), &options, |window, opts| {
        windows += 1;
        assert!(window.len() <= 30 * 16_000);
        assert_eq!(opts.language.as_deref(), Some("en"));
        assert_eq!(opts.hotwords, ["trueno"]);
        assert!(opts.repetition_penalty);
        Ok(closed_sentences(window))
    })
    .expect("the stand-in decoder never fails");
    assert!(windows >= 3, "70 s needs at least 3 windows, ran {windows}");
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

/// FALSIFY-CHUNKGAP-009 — a failed window fails the run. Returning what the
/// other windows produced would be a transcript with a silent hole.
#[test]
fn a_failed_window_fails_the_run() {
    let mut windows = 0;
    let out =
        WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |window, _| {
            windows += 1;
            if windows == 2 {
                return Err(WhisperError::Inference("window 2".to_string()));
            }
            Ok(closed_sentences(window))
        });
    assert!(out.is_err());
    assert_eq!(windows, 2, "no window runs after the failure");
}
