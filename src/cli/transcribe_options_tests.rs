//! Falsifiers for `whisper-transcribe-options-v1`. No model file is needed.
//!
//! The range tests decode with a stand-in that hears one word per second of audio, numbered
//! by the sample values, so a wrong range or shift shows up in the words or cue times.

use super::*;
use crate::cli::{run, Args};
use crate::Segment;

const SECOND: usize = 16_000;

/// 1.5 s of speech.
const WAV: &str = "demos/test-audio/test-speech-1.5s.wav";

/// Audio in which every sample of second `n` has the value `n`.
fn counted_audio(secs: usize) -> Vec<f32> {
    (0..secs * SECOND).map(|i| (i / SECOND) as f32).collect()
}

/// One cue per second, on the time line of the samples it was given.
fn hear(samples: &[f32]) -> CliResult<TranscriptionResult> {
    let cue = |(i, second): (usize, &[f32])| Segment {
        start: i as f32,
        end: i as f32 + second.len() as f32 / SECOND as f32,
        text: format!("word{}", second[0]),
        tokens: Vec::new(),
    };
    let segments: Vec<Segment> = samples.chunks(SECOND).enumerate().map(cue).collect();
    let words: Vec<&str> = segments.iter().map(|s| s.text.as_str()).collect();
    Ok(TranscriptionResult {
        text: words.join(" "),
        language: "en".to_string(),
        segments,
        profiling: None,
    })
}

fn cues(offset_ms: u32, duration_ms: u32) -> Vec<(String, f32, f32)> {
    let result = transcribe_range(&counted_audio(10), offset_ms, duration_ms, hear);
    let segments = result.expect("range inside the audio").segments;
    segments
        .into_iter()
        .map(|s| (s.text, s.start, s.end))
        .collect()
}

fn run_error(input: &str, extra: &[&str]) -> String {
    let mut argv = vec!["whisper-apr", "--quiet", "transcribe", "-f", input];
    argv.extend_from_slice(extra);
    match run(<Args as clap::Parser>::try_parse_from(argv).expect("parse")) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected an error for {extra:?}"),
    }
}

/// FALSIFY-TOPT-001
#[test]
fn offset_and_duration_select_the_range_and_keep_file_time() {
    assert_eq!(
        cues(3_000, 2_000),
        vec![
            ("word3".to_string(), 3.0, 4.0),
            ("word4".to_string(), 4.0, 5.0)
        ]
    );
}

#[test]
fn a_part_second_offset_is_not_rounded() {
    let first = cues(2_500, 1_000).remove(0);
    assert_eq!(first, ("word2".to_string(), 2.5, 3.5));
}

#[test]
fn no_range_is_the_whole_audio_and_a_long_duration_stops_at_the_end() {
    assert_eq!(cues(0, 0).len(), 10);
    assert_eq!(cues(0, u32::MAX).len(), 10);
    assert_eq!(cues(9_000, 60_000), vec![("word9".to_string(), 9.0, 10.0)]);
}

/// FALSIFY-TOPT-002: checked before the model is loaded, so no model is needed to see it.
#[test]
fn an_offset_past_the_end_is_refused() {
    let no_model = ["--model-path", "/nonexistent/model.apr"];
    let msg = run_error(WAV, &[&no_model[..], &["--offset-t", "5000"]].concat());
    assert!(msg.contains("--offset-t 5000"), "{msg}");

    let msg = run_error(WAV, &[&no_model[..], &["--offset-t", "500"]].concat());
    assert!(
        !msg.contains("--offset-t"),
        "a valid offset was refused: {msg}"
    );
}
