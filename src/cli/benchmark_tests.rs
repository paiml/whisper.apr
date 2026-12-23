//! `benchmark` times the model it names, and `test` says that it has none (#222).
//!
//! No model file is needed: a path that holds no model.

use crate::cli::{run, Args};

const WAV: &str = "demos/test-audio/test-speech-1.5s.wav";

fn outcome(argv: &[&str]) -> Result<String, String> {
    let argv = [&["whisper-apr", "--quiet"][..], argv].concat();
    let args = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
    run(args)
        .map(|done| done.message)
        .map_err(|e| e.to_string())
}

#[test]
fn benchmark_reads_the_model_file_and_fails_as_transcribe_does() {
    let dir = tempfile::tempdir().expect("tempdir");
    let junk = dir.path().join("junk.apr");
    std::fs::write(&junk, b"not a model").expect("write");
    let path = junk.to_str().expect("utf-8 path");
    let transcribed = outcome(&["transcribe", "-f", WAV, "--model-path", path]);
    let timed = outcome(&["benchmark", "--model-path", path, "--iterations", "1"]);
    assert!(transcribed.is_err());
    assert_eq!(timed, transcribed);
}

#[test]
fn benchmark_refuses_what_it_does_not_use() {
    let cases: &[(&[&str], &str)] = &[
        (&["--backend", "cuda"], "--backend"),
        (&["--backend", "wasm"], "--backend"),
        (&["--backend", "all"], "--backend"),
        (&["--component", "gqa"], "--component"),
        (&["--seq-len", "64"], "--seq-len"),
        (&["--full-size"], "--full-size"),
        (&["--lfm2", "--backend", "cuda"], "--backend"),
        (&["--lfm2", "--model-path", "x.apr"], "--model-path"),
    ];
    for (extra, name) in cases {
        let argv = [&["benchmark"][..], extra].concat();
        let message = outcome(&argv).expect_err("an option without effect");
        assert!(message.contains(name), "{extra:?}: {message}");
        assert!(message.contains("not supported"), "{extra:?}: {message}");
    }
}

#[test]
fn test_says_that_it_runs_without_weights() {
    let message = outcome(&["test"]).expect("the code runs");
    assert!(message.contains("without weights"), "{message}");
}
