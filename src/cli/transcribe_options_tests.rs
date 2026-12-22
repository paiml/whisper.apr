//! Falsifiers for `whisper-transcribe-options-v1`. No model file is needed.
//!
//! The range tests decode with a stand-in that hears one word per second of audio and reads
//! which second it is from the sample values, so a wrong range or a wrong shift shows up
//! in the words or in the cue times.

use super::*;
use crate::cli::args::{Args, Command};
use crate::cli::commands::run_transcribe;
use crate::Segment;
use std::path::Path;

const SECOND: usize = 16_000;

/// Audio in which every sample of second `n` has the value `n`.
fn counted_audio(secs: usize) -> Vec<f32> {
    (0..secs * SECOND).map(|i| (i / SECOND) as f32).collect()
}

/// One cue per second, on the time line of the samples it was given.
fn hear(samples: &[f32]) -> CliResult<TranscriptionResult> {
    let segments: Vec<Segment> = samples
        .chunks(SECOND)
        .enumerate()
        .map(|(i, second)| Segment {
            start: i as f32,
            end: i as f32 + second.len() as f32 / SECOND as f32,
            text: format!("word{}", second[0]),
            tokens: Vec::new(),
        })
        .collect();
    Ok(TranscriptionResult {
        text: segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        language: "en".to_string(),
        segments,
        profiling: None,
    })
}

fn cues(offset_ms: u32, duration_ms: u32) -> Vec<(String, f32, f32)> {
    transcribe_range(&counted_audio(10), offset_ms, duration_ms, hear)
        .expect("range inside the audio")
        .segments
        .into_iter()
        .map(|s| (s.text, s.start, s.end))
        .collect()
}

fn parse(input: &Path, extra: &[&str]) -> TranscribeArgs {
    let mut argv = vec!["transcribe", "-f", input.to_str().expect("utf-8 path")];
    argv.extend_from_slice(extra);
    <TranscribeArgs as clap::Parser>::try_parse_from(argv).expect("parse transcribe args")
}

/// One second of silence: 16 kHz, mono, 16-bit PCM.
fn one_second_wav() -> Vec<u8> {
    let data = 2 * SECOND as u32;
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&[1, 0, 1, 0]);
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&32_000_u32.to_le_bytes());
    wav.extend_from_slice(&[2, 0, 16, 0]);
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data.to_le_bytes());
    wav.resize(44 + data as usize, 0);
    wav
}

fn run_error(input: &Path, extra: &[&str]) -> String {
    let global = Args {
        command: Command::Tui,
        verbose: false,
        quiet: true,
        json: false,
        trace: None,
        no_color: false,
    };
    match run_transcribe(parse(input, extra), &global) {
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
    let dir = tempfile::tempdir().expect("temp dir");
    let wav = dir.path().join("one-second.wav");
    std::fs::write(&wav, one_second_wav()).expect("write wav");

    let no_model = ["--model-path", "/nonexistent/model.apr"];
    let msg = run_error(&wav, &[&no_model[..], &["--offset-t", "5000"]].concat());
    assert!(msg.contains("--offset-t 5000"), "{msg}");

    let msg = run_error(&wav, &[&no_model[..], &["--offset-t", "500"]].concat());
    assert!(
        !msg.contains("--offset-t"),
        "a valid offset was refused: {msg}"
    );
}

/// FALSIFY-TOPT-003
#[test]
fn every_unread_option_is_refused_by_name() {
    let missing = Path::new("/nonexistent/options.wav");
    let cases: &[&[&str]] = &[
        &["--detect-language"],
        &["--offset-n", "1"],
        &["--max-context", "16"],
        &["--audio-ctx", "512"],
        &["--best-of", "2"],
        &["--temperature", "0.2"],
        &["--temperature-inc", "0.2"],
        &["--timestamps"],
        &["--no-timestamps", "-o", "srt"],
        &["--entropy-thold", "2.4"],
        &["--logprob-thold=-1.0"],
        &["--no-speech-thold", "0.6"],
        &["--suppress-regex", "x"],
        &["--grammar", "x"],
        &["--grammar-rule", "x"],
        &["--grammar-penalty", "100"],
        &["--vad"],
        &["--vad-model", "x"],
        &["--vad-threshold", "0.5"],
        &["--vad-min-speech-ms", "250"],
        &["--vad-min-silence-ms", "100"],
        &["--vad-max-speech-s", "30"],
        &["--vad-pad-ms", "30"],
        &["--vad-overlap", "0.1"],
        &["--processors", "2"],
        &["--no-gpu", "--gpu"],
        &["--flash-attn"],
        &["--print-special"],
        &["--colors"],
        &["--confidence"],
        &["--progress"],
        &["--print-memory"],
        &["--hallucination-filter"],
        &["--speed", "1.5"],
        &["--cache-dir", "x"],
        &["--zram-optimized"],
    ];
    let accepted: Vec<_> = cases
        .iter()
        .filter(|case| {
            let name = case[0].split('=').next().expect("option name");
            let msg = run_error(missing, case);
            !(msg.contains(name) && msg.contains("not supported"))
        })
        .collect();
    assert!(accepted.is_empty(), "accepted and ignored: {accepted:?}");
}

/// FALSIFY-TOPT-004
#[test]
fn options_that_have_their_effect_are_not_refused() {
    let missing = Path::new("/nonexistent/options.wav");
    let cases: &[&[&str]] = &[
        &[],
        &["--no-gpu"],
        &["--no-prints"],
        &["--no-fallback"],
        &["--no-flash-attn"],
        &["--no-timestamps"],
        &["--timestamps", "-o", "srt"],
        &["--processors", "1", "--speed", "1.0"],
        &["--offset-n", "0", "--audio-ctx", "0", "--max-context=-1"],
        &["--offset-t", "1000", "--duration", "1000"],
        &["--temperature", "0"],
        &["--temperature", "0.2", "--beam-size", "5"],
        &["--prompt", "x", "--hotwords", "x", "--beam-size", "5"],
        &["--language", "en", "--translate", "--profile"],
    ];
    for case in cases {
        let msg = run_error(missing, case);
        assert!(!msg.contains("not supported"), "{case:?} refused: {msg}");
    }
}
