//! Release probe (epic #89, row R6): runs the built program and checks what it writes.
//!
//! `make clean-room-p1` runs it on a locked release build. The tests that need the
//! tiny model read `WHISPER_PROBE_MODEL` and fail, never skip, without it.
#![cfg(feature = "cli")]
#![allow(clippy::expect_used, clippy::panic)]

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_whisper-apr");
const VERSION: &str = env!("CARGO_PKG_VERSION");
const SHORT_CLIP: &str = "demos/test-audio/test-speech-1.5s.wav";
const SHORT_CLIP_TEXT: &str = "The birds can use";
const SILENCE_CLIP: &str = "demos/test-audio/silence-5s.wav";

/// What the program's standard output must be.
enum Expect<'a> {
    /// The `--version` line of this version.
    Version(&'a str),
    /// These words, without regard to case and punctuation.
    Words(&'a str),
    /// No word. A whole tag such as `[MUSIC]` is not one.
    NoWord,
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Split the text into its `[...]` tags and everything else.
fn split_tags(text: &str) -> (Vec<String>, String) {
    let (mut tags, mut other, mut rest) = (Vec::new(), String::new(), text);
    while let Some(open) = rest.find('[') {
        let Some(len) = rest[open..].find(']') else {
            break;
        };
        other.push_str(&rest[..open]);
        other.push(' ');
        tags.push(rest[open..=open + len].to_string());
        rest = &rest[open + len + 1..];
    }
    other.push_str(rest);
    (tags, other)
}

/// Compare the output with what is expected. `Ok` holds the tags a silent input gave.
fn verdict(expect: &Expect<'_>, got: &str) -> Result<Vec<String>, String> {
    let (tags, ok, wanted) = match expect {
        Expect::Version(v) => {
            let line = format!("whisper-apr {v}");
            (Vec::new(), got.trim() == line, line)
        }
        Expect::Words(text) => (Vec::new(), words(got) == words(text), (*text).to_string()),
        Expect::NoWord => {
            let (tags, other) = split_tags(got);
            (tags, words(&other).is_empty(), "no word".to_string())
        }
    };
    if ok {
        Ok(tags)
    } else {
        Err(format!("expected {wanted:?}, got {got:?}"))
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("the program starts")
}

fn check(name: &str, expect: &Expect<'_>, args: &[&str]) {
    let out = run(args);
    assert!(
        out.status.success(),
        "{name}: {}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    match verdict(expect, &String::from_utf8_lossy(&out.stdout)) {
        // The release receipt names every tag that silence gave.
        Ok(tags) => println!("release probe: {name}: ok, tags {tags:?}"),
        Err(why) => panic!("{name}: {why}"),
    }
}

fn model() -> String {
    let path = std::env::var("WHISPER_PROBE_MODEL")
        .expect("WHISPER_PROBE_MODEL must name the tiny .apr model");
    assert!(
        Path::new(&path).is_file(),
        "WHISPER_PROBE_MODEL: no file at {path}"
    );
    path
}

fn transcribe(name: &str, expect: &Expect<'_>, clip: &str) {
    let model = model();
    let args = ["transcribe", "-f", clip, "--model-path", &model];
    let options = ["-l", "en", "-o", "txt", "--no-timestamps"];
    check(name, expect, &[&args[..], &options[..]].concat());
}

/// A WAV of zeros: PCM and mono share the second number, block 2 and 16 bits the last.
fn silent_wav(seconds: u32) -> Vec<u8> {
    let data_len = seconds * 32_000;
    let le = u32::to_le_bytes;
    let fields = [16, 0x0001_0001, 16_000, 32_000, 0x0010_0002];
    let fmt = fields.map(le).concat();
    let (riff, data) = (le(36 + data_len), le(data_len));
    let mut wav = [&b"RIFF"[..], &riff, b"WAVEfmt ", &fmt, b"data", &data].concat();
    wav.resize(wav.len() + data_len as usize, 0);
    wav
}

#[test]
fn version_is_the_one_in_cargo_toml() {
    check("--version", &Expect::Version(VERSION), &["--version"]);
}

#[test]
#[ignore = "needs no model; red until the error names the file, so only the probe runs it"]
fn a_missing_model_is_an_error_that_names_it() {
    let model = "no-such-model.apr";
    let out = run(&["transcribe", "-f", SHORT_CLIP, "--model-path", model]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "a missing model must end non-zero");
    assert!(stderr.contains(model), "{model} is not named: {stderr}");
}

#[test]
#[ignore = "needs the model in WHISPER_PROBE_MODEL"]
fn the_short_clip_gives_its_text() {
    transcribe("short clip", &Expect::Words(SHORT_CLIP_TEXT), SHORT_CLIP);
}

#[test]
#[ignore = "needs the model in WHISPER_PROBE_MODEL"]
fn silence_of_5_seconds_gives_no_word() {
    transcribe("silence 5 s", &Expect::NoWord, SILENCE_CLIP);
}

#[test]
#[ignore = "needs the model in WHISPER_PROBE_MODEL"]
fn silence_of_45_seconds_gives_no_word() {
    let mut file = tempfile::Builder::new()
        .suffix(".wav")
        .tempfile()
        .expect("temporary file");
    file.write_all(&silent_wav(45)).expect("write the silence");
    let path = file.path().to_string_lossy().into_owned();
    transcribe("silence 45 s", &Expect::NoWord, &path);
}

#[test]
fn a_wrong_or_empty_text_is_red() {
    let got = " The birds can use\n";
    assert!(verdict(&Expect::Words(SHORT_CLIP_TEXT), got).is_ok());
    assert!(verdict(&Expect::Words("The bees can use"), got).is_err());
    assert!(verdict(&Expect::Words(SHORT_CLIP_TEXT), "").is_err());
}

#[test]
fn a_word_on_silence_is_red_and_a_whole_tag_is_named() {
    assert_eq!(verdict(&Expect::NoWord, " \n"), Ok(Vec::new()));
    assert_eq!(
        verdict(&Expect::NoWord, " [MUSIC] [BLANK_AUDIO]."),
        Ok(vec!["[MUSIC]".to_string(), "[BLANK_AUDIO]".to_string()])
    );
    for got in ["you", "[MUSIC] you", "you [MUSIC]", "[MUSIC"] {
        assert!(verdict(&Expect::NoWord, got).is_err(), "{got:?}");
    }
}

#[test]
fn a_wrong_version_is_red() {
    assert!(verdict(&Expect::Version("1.2.3"), "whisper-apr 1.2.3\n").is_ok());
    assert!(verdict(&Expect::Version("1.2.4"), "whisper-apr 1.2.3\n").is_err());
    assert!(verdict(&Expect::Version("1.2.3"), "whisper-apr 1.2.30\n").is_err());
}
