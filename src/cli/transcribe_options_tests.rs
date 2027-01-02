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
        words: vec![crate::WordTimestamp {
            word: format!("word{}", second[0]),
            start: i as f32,
            end: i as f32 + second.len() as f32 / SECOND as f32,
            probability: 1.0,
        }],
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
        &["--no-speech-thold", "0.6", "--beam-size", "5"],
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

/// A zero-layer model built from `config`, optionally with a BPE merge rule so
/// prompt/hotword checks treat it as a real Whisper vocabulary.
fn model_with_options(config: ModelConfig, with_bpe_merge: bool) -> crate::WhisperApr {
    let model = crate::WhisperApr::from_config(ModelConfig {
        n_audio_layer: 0,
        n_text_layer: 0,
        ..config
    });
    if with_bpe_merge {
        let mut vocab = crate::tokenizer::Vocabulary::with_base_tokens();
        vocab.add_merge(b"a".to_vec(), b"b".to_vec());
        model.with_tokenizer(crate::tokenizer::Tokenizer::Bpe(
            crate::tokenizer::BpeTokenizer::new(vocab),
        ))
    } else {
        model
    }
}

/// What `reject_model_options` says to `extra` on `model`.
fn refusal_on(model: &crate::WhisperApr, extra: &[&str]) -> Option<String> {
    let argv = [&["whisper-apr", "transcribe", "-f", WAV][..], extra].concat();
    let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
    let crate::cli::args::Command::Transcribe(args) = given.command else {
        panic!("not transcribe")
    };
    let terms = match args.terms.as_deref() {
        Some(path) => match super::super::terms_file::load_terms_file(path) {
            Ok(entries) => entries,
            Err(e) => return Some(e.to_string()),
        },
        None => Vec::new(),
    };
    reject_model_options(&args, &terms, model)
        .err()
        .map(|e| e.to_string())
}

/// A model with no layers, and what `reject_model_options` says to `extra` on it.
fn model_refusal(config: ModelConfig, extra: &[&str]) -> Option<String> {
    let model = model_with_options(config, false);
    refusal_on(&model, extra)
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
    let whisper = model_with_options(ModelConfig::tiny(), true);
    for case in NOT_FOR_MOONSHINE {
        let message = model_refusal(ModelConfig::moonshine_tiny(), case)
            .unwrap_or_else(|| panic!("accepted and ignored: {case:?}"));
        for part in [case[0], "not supported", "Moonshine"] {
            assert!(message.contains(part), "{case:?}: {message}");
        }
        assert_eq!(
            refusal_on(&whisper, case),
            None,
            "a Whisper model acts on {case:?}"
        );
    }
}

#[test]
fn whisper_without_bpe_merges_refuses_prompt_and_hotwords() {
    let no_merges = model_with_options(ModelConfig::tiny(), false);
    assert!(!no_merges.tokenizer().has_bpe_merges());

    // Without --prompt or --hotwords (or with empty values), model is accepted.
    for ok_case in [&[][..], &["--prompt", ""], &["--hotwords", ""]] {
        assert_eq!(refusal_on(&no_merges, ok_case), None, "{ok_case:?}");
    }

    let prompt_msg = refusal_on(&no_merges, &["--prompt", "trueno"]).expect("must refuse --prompt");
    assert!(
        prompt_msg.contains("--prompt") && prompt_msg.contains("BPE merge"),
        "{prompt_msg}"
    );

    let hw_msg = refusal_on(&no_merges, &["--hotwords", "trueno"]).expect("must refuse --hotwords");
    assert!(
        hw_msg.contains("--hotwords") && hw_msg.contains("BPE merge"),
        "{hw_msg}"
    );

    let both_msg =
        refusal_on(&no_merges, &["--prompt", "a", "--hotwords", "b"]).expect("must refuse both");
    assert!(
        both_msg.contains("--prompt") && both_msg.contains("--hotwords"),
        "{both_msg}"
    );
}

#[test]
fn whisper_with_bpe_merges_checks_prompt_token_limit() {
    let whisper = model_with_options(ModelConfig::tiny(), true);
    assert!(whisper.tokenizer().has_bpe_merges());

    assert_eq!(refusal_on(&whisper, &["--prompt", "ab"]), None);
    assert_eq!(refusal_on(&whisper, &["--hotwords", "ab"]), None);

    // Exact 224-token boundary passes ('c' has no merge so 1 byte = 1 token).
    let at_limit = "c".repeat(224);
    assert_eq!(refusal_on(&whisper, &["--prompt", &at_limit]), None);

    // 225 tokens exceeds the 224-token limit and is refused with counts.
    let over_limit = "c".repeat(225);
    let msg = refusal_on(&whisper, &["--prompt", &over_limit]).expect("must refuse 225 tokens");
    assert!(
        msg.contains("--prompt") && msg.contains("225") && msg.contains("224"),
        "{msg}"
    );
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

#[test]
fn invalid_no_speech_thold_is_refused() {
    let given = <Args as clap::Parser>::try_parse_from(["whisper-apr", "transcribe", "-f", WAV])
        .expect("parse");
    let crate::cli::args::Command::Transcribe(base) = given.command else {
        panic!("not transcribe")
    };
    for bad in [f32::NAN, -0.1, 1.1, f32::INFINITY, f32::NEG_INFINITY] {
        let mut args = base.clone();
        args.no_speech_thold = Some(bad);
        assert!(
            reject_unread_options(&args).is_err(),
            "expected err for {bad}"
        );
    }
    for ok in [0.0, 0.6, 1.0] {
        let mut args = base.clone();
        args.no_speech_thold = Some(ok);
        assert!(reject_unread_options(&args).is_ok(), "expected ok for {ok}");
    }
}

#[test]
fn terms_file_guards_moonshine_bpe_merges_and_token_limit() {
    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let small_guard = TempFileGuard(dir.join(format!("wapr_terms_small_{pid}.txt")));
    let over_guard = TempFileGuard(dir.join(format!("wapr_terms_over_{pid}.txt")));
    std::fs::write(&small_guard.0, "# terms\nab\nrm -r = \"r m dash r\"\n").expect("write small");
    std::fs::write(&over_guard.0, format!("{}\n", "c".repeat(225))).expect("write over");

    let small_str = small_guard.0.to_string_lossy().into_owned();
    let over_str = over_guard.0.to_string_lossy().into_owned();

    // Moonshine refuses --terms
    let moonshine_msg = model_refusal(ModelConfig::moonshine_tiny(), &["--terms", &small_str])
        .expect("moonshine must refuse --terms");
    assert!(moonshine_msg.contains("--terms"), "{moonshine_msg}");

    // Whisper without BPE merges refuses --terms
    let no_merges = model_with_options(ModelConfig::tiny(), false);
    let no_merge_msg =
        refusal_on(&no_merges, &["--terms", &small_str]).expect("must refuse --terms");
    assert!(
        no_merge_msg.contains("--terms") && no_merge_msg.contains("BPE merge"),
        "{no_merge_msg}"
    );

    // Whisper with BPE merges accepts valid --terms within limit
    let whisper = model_with_options(ModelConfig::tiny(), true);
    assert_eq!(refusal_on(&whisper, &["--terms", &small_str]), None);

    // Over-limit --terms alone is refused with counts
    let over_msg = refusal_on(&whisper, &["--terms", &over_str]).expect("must refuse >224 tokens");
    assert!(
        over_msg.contains("--terms") && over_msg.contains("225") && over_msg.contains("224"),
        "{over_msg}"
    );

    // Combined --prompt + --terms exceeding 224 tokens is refused
    let near_limit = "c".repeat(222);
    let combo_msg = refusal_on(&whisper, &["--prompt", &near_limit, "--terms", &small_str])
        .expect("must refuse combined >224 tokens");
    assert!(
        combo_msg.contains("--prompt/--terms") && combo_msg.contains("224"),
        "{combo_msg}"
    );
}

#[test]
fn moonshine_refuses_word_timestamp_flags_and_transcribe_range_shifts_words() {
    for extra in [
        &["--word-timestamps"][..],
        &["--max-len", "1", "--split-on-word"][..],
        &["-o", "wts"][..],
    ] {
        let msg = model_refusal(ModelConfig::moonshine_tiny(), extra)
            .unwrap_or_else(|| panic!("moonshine must refuse {extra:?}"));
        assert!(
            msg.contains("not supported on a Moonshine model"),
            "unexpected message for {extra:?}: {msg}"
        );
    }

    let shifted = transcribe_range(&counted_audio(10), 3_000, 2_000, hear).expect("shifted range");
    assert_eq!(shifted.segments.len(), 2);
    assert!((shifted.segments[0].words[0].start - 3.0).abs() < 1e-5);
    assert!((shifted.segments[0].words[0].end - 4.0).abs() < 1e-5);
    assert!((shifted.segments[1].words[0].start - 4.0).abs() < 1e-5);
    assert!((shifted.segments[1].words[0].end - 5.0).abs() < 1e-5);
}

#[test]
fn parakeet_unread_word_options_refuses_word_timestamp_flags() {
    let parse_t = |extra: &[&str]| {
        let mut argv = vec!["whisper-apr", "transcribe", "-f", WAV];
        argv.extend_from_slice(extra);
        match <Args as clap::Parser>::try_parse_from(argv)
            .expect("parse")
            .command
        {
            crate::cli::Command::Transcribe(t) => t,
            other => panic!("expected Transcribe, got {other:?}"),
        }
    };
    assert!(parakeet_unread_word_options(&parse_t(&[])).is_empty());
    assert_eq!(
        parakeet_unread_word_options(&parse_t(&["--word-timestamps"])),
        vec!["--word-timestamps"]
    );
    assert_eq!(
        parakeet_unread_word_options(&parse_t(&["--max-len", "1", "--split-on-word"])),
        vec!["--max-len", "--split-on-word"]
    );
    assert_eq!(
        parakeet_unread_word_options(&parse_t(&["-o", "wts"])),
        vec!["-o wts"]
    );
}

fn run_subcommand_error(argv: &[&str]) -> String {
    match run(<Args as clap::Parser>::try_parse_from(argv).expect("parse")) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected an error for {argv:?}"),
    }
}

#[test]
fn batch_refuses_unread_options_and_accepts_cache_dir_and_parallel_one() {
    let zram_msg = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "batch",
        "/nonexistent/a.wav",
        "--zram-optimized",
    ]);
    assert!(
        zram_msg.contains("--zram-optimized") && zram_msg.contains("not supported"),
        "{zram_msg}"
    );

    let zero_msg = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "batch",
        "/nonexistent/a.wav",
        "--parallel",
        "0",
    ]);
    assert!(
        zero_msg.contains("--parallel must be at least 1") && !zero_msg.contains("not supported"),
        "{zero_msg}"
    );

    let par_msg = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "batch",
        "/nonexistent/a.wav",
        "--parallel",
        "4",
    ]);
    assert!(
        par_msg.contains("--parallel") && par_msg.contains("not supported"),
        "{par_msg}"
    );

    let multi_msg = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "batch",
        "/nonexistent/a.wav",
        "--zram-optimized",
        "--parallel",
        "4",
    ]);
    assert!(
        multi_msg.contains("--zram-optimized, --parallel") && multi_msg.contains("not supported"),
        "{multi_msg}"
    );

    let ok_gate = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "batch",
        "/nonexistent/a.wav",
        "--parallel",
        "1",
        "--cache-dir",
        "/tmp/whisper-custom-cache",
    ]);
    assert!(
        !ok_gate.contains("not supported") && ok_gate.contains("No audio files found"),
        "expected --parallel 1 and --cache-dir to reach audio discovery: {ok_gate}"
    );
}

#[test]
fn transcribe_folder_refuses_unread_options_and_accepts_cache_dir() {
    for (flag, extra) in [
        ("--zram-optimized", &["--zram-optimized"][..]),
        ("--gpu", &["--gpu"][..]),
        ("--trace-anomalies", &["--trace-anomalies"][..]),
    ] {
        let mut argv = vec![
            "whisper-apr",
            "--quiet",
            "transcribe-folder",
            "--input-dir",
            "/nonexistent/in",
            "--output-dir",
            "/nonexistent/out",
        ];
        argv.extend_from_slice(extra);
        let msg = run_subcommand_error(&argv);
        assert!(
            msg.contains(flag) && msg.contains("not supported"),
            "unexpected message for {flag}: {msg}"
        );
    }

    let multi_msg = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "transcribe-folder",
        "--input-dir",
        "/nonexistent/in",
        "--output-dir",
        "/nonexistent/out",
        "--zram-optimized",
        "--gpu",
        "--trace-anomalies",
    ]);
    assert!(
        multi_msg.contains("--zram-optimized, --gpu, --trace-anomalies")
            && multi_msg.contains("not supported"),
        "{multi_msg}"
    );

    let ok_gate = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "transcribe-folder",
        "--input-dir",
        "/nonexistent/in",
        "--output-dir",
        "/nonexistent/out",
        "--cache-dir",
        "/tmp/whisper-custom-cache",
    ]);
    assert!(
        !ok_gate.contains("not supported") && ok_gate.contains("/nonexistent/in"),
        "expected --cache-dir to reach input-dir check: {ok_gate}"
    );
}

#[test]
fn batch_and_transcribe_folder_consult_custom_cache_dir_for_model_loading() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let root = std::env::temp_dir().join(format!(
        "wapr_185_cache_probe_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _guard = TempDirGuard(root.clone());
    let cache_dir = root.join("cache");
    let input_dir = root.join("in");
    let output_dir = root.join("out");
    std::fs::create_dir_all(&cache_dir).expect("create cache_dir");
    std::fs::create_dir_all(&input_dir).expect("create input_dir");
    std::fs::create_dir_all(&output_dir).expect("create output_dir");

    // Place a non-empty sentinel file at the exact model filename inside --cache-dir.
    // If --cache-dir is honored, load_model_from_path reads this sentinel and fails
    // with an APR format/magic error (never "not cached" / auto-download / default cache).
    let probe_model = cache_dir.join(crate::cli::model_loader::get_model_filename(
        crate::cli::args::ModelSize::Tiny,
    ));
    std::fs::write(&probe_model, b"NOT_A_VALID_APR_PROBE_185").expect("write probe model");
    std::fs::copy(WAV, input_dir.join("clip.wav")).expect("copy wav");

    let cache_str = cache_dir.to_string_lossy().into_owned();
    let in_str = input_dir.to_string_lossy().into_owned();
    let out_str = output_dir.to_string_lossy().into_owned();

    // 1. Batch forwarding chain: BatchArgs -> build_batch_transcribe_args -> run_transcribe_internal
    let parsed_batch = <Args as clap::Parser>::try_parse_from([
        "whisper-apr",
        "--quiet",
        "batch",
        WAV,
        "--model",
        "tiny",
        "--cache-dir",
        &cache_str,
    ])
    .expect("parse batch");
    let crate::cli::args::Command::Batch(ref batch_args) = parsed_batch.command else {
        panic!("expected batch command");
    };
    let t_args =
        crate::cli::commands::build_batch_transcribe_args(std::path::Path::new(WAV), batch_args);
    assert_eq!(t_args.cache_dir.as_deref(), Some(cache_dir.as_path()));
    let batch_err = match crate::cli::commands::run_transcribe_internal(&t_args, &parsed_batch) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("sentinel probe model must fail APR parsing"),
    };
    assert!(
        !batch_err.contains("not cached") && !batch_err.contains("auto-download"),
        "batch ignored --cache-dir and fell back to cache miss/download: {batch_err}"
    );
    assert!(
        batch_err.to_lowercase().contains("magic")
            || batch_err.to_lowercase().contains("format")
            || batch_err.to_lowercase().contains("apr"),
        "expected APR format error from --cache-dir probe, got: {batch_err}"
    );

    // 2. transcribe-folder end-to-end: run_transcribe_folder -> load_folder_whisper_model
    let folder_err = run_subcommand_error(&[
        "whisper-apr",
        "--quiet",
        "transcribe-folder",
        "--input-dir",
        &in_str,
        "--output-dir",
        &out_str,
        "--model",
        "tiny",
        "--cache-dir",
        &cache_str,
    ]);
    assert!(
        !folder_err.contains("not cached") && !folder_err.contains("auto-download"),
        "transcribe-folder ignored --cache-dir and fell back to cache miss/download: {folder_err}"
    );
    assert!(
        folder_err.to_lowercase().contains("magic")
            || folder_err.to_lowercase().contains("format")
            || folder_err.to_lowercase().contains("apr"),
        "expected APR format error from --cache-dir probe, got: {folder_err}"
    );
}

#[test]
fn no_speech_thold_with_beam_size_accepted_and_range_validated() {
    let parse_transcribe = |extra: &[&str]| -> crate::cli::args::TranscribeArgs {
        let argv = [&["whisper-apr", "transcribe", "-f", WAV][..], extra].concat();
        let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
        let crate::cli::args::Command::Transcribe(args) = given.command else {
            panic!("not transcribe");
        };
        args
    };

    let valid = parse_transcribe(&["--no-speech-thold", "0.6", "--beam-size", "5"]);
    reject_unread_options(&valid).expect(
        "--no-speech-thold 0.6 --beam-size 5 must be accepted now that beam records avg_logprob",
    );

    let invalid = parse_transcribe(&["--no-speech-thold", "1.5", "--beam-size", "5"]);
    let err = reject_unread_options(&invalid)
        .expect_err("out-of-range --no-speech-thold with --beam-size must still fail")
        .to_string();
    assert!(
        err.contains("--no-speech-thold") && err.contains("[0.0, 1.0]"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_subcommand_refuses_unread_demo_and_pipeline_options() {
    let parse_test = |extra: &[&str]| -> crate::cli::args::TestArgs {
        let argv = [&["whisper-apr", "test"][..], extra].concat();
        let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
        let crate::cli::args::Command::Test(args) = given.command else {
            panic!("not test");
        };
        args
    };

    reject_unread_test_options(&parse_test(&[])).expect("default test args must be accepted");

    let err_demo = run_subcommand_error(&["whisper-apr", "test", "--demo", "jfk"]);
    assert!(
        err_demo.contains("--demo"),
        "expected --demo in error: {err_demo}"
    );

    let err_pipeline = run_subcommand_error(&["whisper-apr", "test", "--pipeline", "encoder"]);
    assert!(
        err_pipeline.contains("--pipeline"),
        "expected --pipeline in error: {err_pipeline}"
    );

    let err_both =
        run_subcommand_error(&["whisper-apr", "test", "--demo", "jfk", "--pipeline", "all"]);
    assert!(
        err_both.contains("--demo") && err_both.contains("--pipeline"),
        "expected both options in error: {err_both}"
    );
}

#[test]
fn parity_refuses_unread_options_and_validates_max_wer() {
    let parse_parity = |extra: &[&str]| -> crate::cli::args::ParityArgs {
        let argv = [&["whisper-apr", "parity", "-f", WAV][..], extra].concat();
        let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
        let crate::cli::args::Command::Parity(args) = given.command else {
            panic!("not parity");
        };
        args
    };

    reject_unread_parity_options(&parse_parity(&[])).expect("default parity args must be accepted");
    reject_unread_parity_options(&parse_parity(&[
        "--max-wer",
        "0.0",
        "--timestamp-tolerance",
        "50",
    ]))
    .expect("boundary max-wer 0.0 and default timestamp-tolerance 50 must be accepted");
    reject_unread_parity_options(&parse_parity(&["--max-wer", "1.0"]))
        .expect("boundary max-wer 1.0 must be accepted");

    let err_hf = run_subcommand_error(&["whisper-apr", "parity", "-f", WAV, "--include-hf"]);
    assert!(
        err_hf.contains("--include-hf"),
        "expected --include-hf refusal before file check: {err_hf}"
    );

    let err_ts = run_subcommand_error(&[
        "whisper-apr",
        "parity",
        "-f",
        WAV,
        "--timestamp-tolerance",
        "10",
    ]);
    assert!(
        err_ts.contains("--timestamp-tolerance"),
        "expected --timestamp-tolerance refusal before file check: {err_ts}"
    );

    for bad_wer in [-0.1_f64, 1.1, f64::NAN, f64::INFINITY] {
        let mut args = parse_parity(&[]);
        args.max_wer = bad_wer;
        let err = reject_unread_parity_options(&args)
            .expect_err("invalid --max-wer must fail")
            .to_string();
        assert!(
            err.contains("--max-wer") && err.contains("[0.0, 1.0]"),
            "unexpected --max-wer error for {bad_wer}: {err}"
        );
    }
}

#[test]
fn record_refuses_zero_sample_rate_and_unread_flags_with_list_devices() {
    let parse_record = |extra: &[&str]| -> crate::cli::args::RecordArgs {
        let argv = [&["whisper-apr", "record"][..], extra].concat();
        let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
        let crate::cli::args::Command::Record(args) = given.command else {
            panic!("not record");
        };
        args
    };

    reject_unread_record_options(&parse_record(&["--list-devices"]))
        .expect("default --list-devices must be accepted");
    reject_unread_record_options(&parse_record(&[
        "--duration",
        "5",
        "--sample-rate",
        "48000",
    ]))
    .expect("non-list-devices capture args must pass validation to NotImplemented");

    let err_zero = run_subcommand_error(&["whisper-apr", "record", "--sample-rate", "0"]);
    assert!(
        err_zero.contains("--sample-rate"),
        "expected --sample-rate 0 error: {err_zero}"
    );

    for (flag, extra) in [
        ("--device", &["--list-devices", "--device", "hw:0"][..]),
        (
            "--sample-rate",
            &["--list-devices", "--sample-rate", "48000"][..],
        ),
        ("--duration", &["--list-devices", "--duration", "5"][..]),
        ("--output", &["--list-devices", "--output", "out.wav"][..]),
        ("--live", &["--list-devices", "--live"][..]),
    ] {
        let argv = [&["whisper-apr", "record"][..], extra].concat();
        let err = run_subcommand_error(&argv);
        assert!(
            err.contains(flag) && err.contains("--list-devices"),
            "expected {flag} refusal with --list-devices, got: {err}"
        );
    }
}

#[test]
fn diagnose_refuses_full_without_model() {
    let parse_diagnose = |extra: &[&str]| -> crate::cli::args::DiagnoseArgs {
        let argv = [&["whisper-apr", "diagnose"][..], extra].concat();
        let given = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
        let crate::cli::args::Command::Diagnose(args) = given.command else {
            panic!("not diagnose");
        };
        args
    };

    reject_unread_diagnose_options(&parse_diagnose(&[]))
        .expect("default diagnose args must be accepted");
    reject_unread_diagnose_options(&parse_diagnose(&["--full", "--model", "tiny.apr"]))
        .expect("diagnose --full --model must be accepted");

    let err = run_subcommand_error(&["whisper-apr", "diagnose", "--full"]);
    assert!(
        err.contains("--full") && err.contains("--model"),
        "expected --full without --model error: {err}"
    );
}

#[test]
fn export_effective_global_honors_subcommand_verbose_and_respects_quiet() {
    let base = <Args as clap::Parser>::try_parse_from(["whisper-apr", "tui"]).expect("parse");
    assert!(!export_effective_global(&base, false).verbose);
    assert!(export_effective_global(&base, true).verbose);

    let quiet =
        <Args as clap::Parser>::try_parse_from(["whisper-apr", "--quiet", "tui"]).expect("parse");
    assert!(!export_effective_global(&quiet, true).verbose);
}
