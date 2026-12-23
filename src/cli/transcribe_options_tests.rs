//! Falsifiers for `whisper-transcribe-options-v1`. No model file is needed.
//!
//! The range tests decode with a stand-in that hears one word per second of audio, numbered
//! by the sample values, so a wrong range or shift shows up in the words or cue times.

use super::*;
use crate::cli::{run, Args};
use crate::model::ModelConfig;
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

/// FALSIFY-TOPT-003
#[test]
fn every_unread_option_is_refused_by_name() {
    let missing = "/nonexistent/options.wav";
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
        &["--no-speech-thold", "0.6", "--beam-size", "5"],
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
        &["--lfm2-model", "x"],
        &["--summary-output", "x"],
        &["--summary-format", "text"],
        &["--action-items"],
        &["--key-points"],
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
    let missing = "/nonexistent/options.wav";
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
        &["--no-speech-thold", "0.6"],
        &["--temperature", "0.2", "--beam-size", "5"],
        &["--prompt", "x", "--hotwords", "x", "--beam-size", "5"],
        &["--language", "en", "--translate", "--profile"],
        &["--summarize", "--lfm2-model", "x", "--summary-output", "x"],
        &["--summarize", "--summary-format", "text"],
    ];
    for case in cases {
        let msg = run_error(missing, case);
        assert!(!msg.contains("not supported"), "{case:?} refused: {msg}");
    }
}

#[test]
fn no_prints_asks_for_quiet_messages() {
    let flags = |extra: &[&str], no_prints: bool| {
        let argv = [&["whisper-apr"][..], extra, &["transcribe", "-f", WAV]].concat();
        let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
        let messages = message_flags(&given, no_prints);
        (messages.quiet, messages.verbose)
    };
    assert_eq!(flags(&[], true), (true, false));
    assert_eq!(flags(&["--verbose"], true), (true, false));
    assert_eq!(flags(&["--verbose"], false), (false, true));
    assert_eq!(flags(&["--quiet"], false), (true, false));
}

/// A model with no layers, and what `reject_model_options` says to `extra` on it.
fn model_refusal(config: ModelConfig, extra: &[&str]) -> Option<String> {
    let model = crate::WhisperApr::from_config(ModelConfig {
        n_audio_layer: 0,
        n_text_layer: 0,
        ..config
    });
    let argv = [&["whisper-apr", "transcribe", "-f", WAV][..], extra].concat();
    let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
    let crate::cli::args::Command::Transcribe(args) = given.command else {
        panic!("not transcribe")
    };
    reject_model_options(&args, &model)
        .err()
        .map(|e| e.to_string())
}

/// Options a Moonshine model cannot act on: it decodes from one start token and
/// has no `<|nospeech|>` (#187).
const NOT_FOR_MOONSHINE: &[&[&str]] = &[
    &["--no-speech-thold", "0.6"],
    &["--prompt", "x"],
    &["--translate"],
    &["--language", "de"],
];

#[test]
fn a_moonshine_model_refuses_what_it_cannot_act_on() {
    for case in NOT_FOR_MOONSHINE {
        let message = model_refusal(ModelConfig::moonshine_tiny(), case)
            .unwrap_or_else(|| panic!("accepted and ignored: {case:?}"));
        for part in [case[0], "not supported", "Moonshine"] {
            assert!(message.contains(part), "{case:?}: {message}");
        }
        assert_eq!(
            model_refusal(ModelConfig::tiny(), case),
            None,
            "a Whisper model acts on {case:?}"
        );
    }
}

#[test]
fn a_moonshine_model_takes_the_defaults_and_english() {
    let cases: &[&[&str]] = &[
        &[],
        &["--language", "en"],
        &["--language", "auto"],
        &["--prompt", ""],
        &["--hotwords", "x", "--beam-size", "5"],
    ];
    for case in cases {
        let message = model_refusal(ModelConfig::moonshine_tiny(), case);
        assert_eq!(message, None, "{case:?}");
    }
}

/// A Whisper vocabulary without language and task tokens (#198).
fn english_only() -> ModelConfig {
    ModelConfig {
        n_vocab: 51864,
        ..ModelConfig::tiny()
    }
}

#[test]
fn an_english_only_model_refuses_translation_and_other_languages() {
    for case in [&["--translate"][..], &["--language", "de"]] {
        let message = model_refusal(english_only(), case)
            .unwrap_or_else(|| panic!("accepted and ignored: {case:?}"));
        for part in [case[0], "not supported", "English-only"] {
            assert!(message.contains(part), "{case:?}: {message}");
        }
    }
}

#[test]
fn an_english_only_model_takes_what_it_acts_on() {
    let cases: &[&[&str]] = &[
        &[],
        &["--language", "en"],
        &["--language", "auto"],
        &["--prompt", "x"],
        &["--no-speech-thold", "0.6"],
    ];
    for case in cases {
        assert_eq!(model_refusal(english_only(), case), None, "{case:?}");
    }
}

#[test]
fn translate_names_the_kind_of_model_it_refuses() {
    for (config, kind) in [
        (english_only(), "English-only"),
        (ModelConfig::moonshine_tiny(), "Moonshine"),
    ] {
        let model = crate::WhisperApr::from_config(ModelConfig {
            n_audio_layer: 0,
            n_text_layer: 0,
            ..config
        });
        let message = require_translation(&model).expect_err("cannot translate");
        let message = message.to_string();
        assert!(message.contains(kind), "{message}");
    }
}

/// What `--translate` gets from both commands on a model of this shape, without weights
/// and with small dimensions.
fn translate_refusals(shape: ModelConfig) -> [Option<String>; 2] {
    let model = crate::WhisperApr::from_config(ModelConfig {
        n_audio_state: 4,
        n_audio_head: 1,
        n_text_ctx: 12,
        n_text_state: 4,
        n_text_head: 1,
        ..shape
    });
    let argv = ["whisper-apr", "transcribe", "-f", WAV, "--translate"];
    let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
    let crate::cli::args::Command::Transcribe(args) = given.command else {
        panic!("not transcribe")
    };
    [
        reject_model_options(&args, &model).err(),
        require_translation(&model).err(),
    ]
    .map(|error| error.map(|e| e.to_string()))
}

/// large-v3-turbo has the vocabulary of large-v3 but was not trained to translate.
#[test]
fn the_turbo_model_refuses_translation_in_both_commands() {
    for message in translate_refusals(ModelConfig::large_v3_turbo()) {
        let message = message.expect("turbo answers in the original language");
        for part in ["not trained to translate", "tiny to large-v3"] {
            assert!(message.contains(part), "{message}");
        }
    }
}

#[test]
fn large_v3_still_translates() {
    let large_v3 = ModelConfig {
        n_vocab: 51866,
        ..ModelConfig::large()
    };
    assert_eq!(translate_refusals(large_v3), [None, None]);
}
