//! `translate` loads a model the way `transcribe` does (#222).
//!
//! No model file is needed: a path that holds no model, and models with no layers.

use super::transcribe_options::require_translation;
use crate::cli::{run, Args};
use crate::model::ModelConfig;
use crate::WhisperApr;

const WAV: &str = "demos/test-audio/test-speech-1.5s.wav";

fn error_of(argv: &[&str]) -> Option<String> {
    let argv = [&["whisper-apr", "--quiet"][..], argv].concat();
    let args = <Args as clap::Parser>::try_parse_from(argv).expect("parse");
    run(args).err().map(|e| e.to_string())
}

#[test]
fn translate_reads_the_model_file_and_fails_as_transcribe_does() {
    let dir = tempfile::tempdir().expect("tempdir");
    let junk = dir.path().join("junk.apr");
    std::fs::write(&junk, b"not a model").expect("write");
    let missing = dir.path().join("missing.apr");
    for path in [junk, missing] {
        let path = path.to_str().expect("utf-8 path");
        let extra = ["-f", WAV, "--model-path", path];
        let transcribed = error_of(&[&["transcribe"][..], &extra].concat());
        let translated = error_of(&[&["translate"][..], &extra].concat());
        assert!(transcribed.is_some(), "{path}");
        assert_eq!(translated, transcribed, "{path}");
    }
}

#[test]
fn translate_refuses_gpu_which_it_does_not_use() {
    let message = error_of(&["translate", "-f", WAV, "--gpu"]).expect("--gpu did nothing");
    assert!(message.contains("--gpu"), "{message}");
    assert!(message.contains("not supported"), "{message}");
}

#[test]
fn a_model_that_cannot_translate_is_refused() {
    let check = |config: ModelConfig| {
        require_translation(&WhisperApr::from_config(ModelConfig {
            n_audio_layer: 0,
            n_text_layer: 0,
            ..config
        }))
        .map_err(|e| e.to_string())
    };
    let english = ModelConfig {
        n_vocab: 51864,
        ..ModelConfig::tiny()
    };
    for config in [english, ModelConfig::moonshine_tiny()] {
        let message = check(config).expect_err("it would only transcribe");
        assert!(message.contains("cannot translate"), "{message}");
    }
    assert_eq!(check(ModelConfig::tiny()), Ok(()));
}
