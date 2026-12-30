#![cfg(feature = "cli")]
//! Subprocess CLI integration tests for `whisper-apr align` (#236).
//!
//! Verifies real `main()` process exit codes (`2` on invalid arguments /
//! corrupt inputs / clap parse errors) and strict stdout/stderr separation.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "whisper_apr_align_bin_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_pcm16_wav(path: &Path, samples: &[i16]) {
    let data_bytes = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&16_000u32.to_le_bytes());
    buf.extend_from_slice(&32_000u32.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, buf).expect("write wav fixture");
}

#[test]
fn align_bin_missing_model_path_exits_2_with_clean_stdout_and_stderr() {
    let dir = TempDir::new("missing_model");
    let wav = dir.path().join("tone.wav");
    write_pcm16_wav(&wav, &vec![1000i16; 1600]);

    let out = Command::new(env!("CARGO_BIN_EXE_whisper-apr"))
        .args(["align", "--audio"])
        .arg(&wav)
        .args(["--text", "hello world"])
        .output()
        .expect("spawn whisper-apr");

    assert_eq!(out.status.code(), Some(2));
    assert!(
        out.stdout.is_empty(),
        "stdout must be empty on error, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Error:") && stderr.contains("--model-path"),
        "stderr must report missing --model-path, got: {stderr}"
    );
}

#[test]
fn align_bin_clap_parse_error_exits_2_with_empty_stdout() {
    let out = Command::new(env!("CARGO_BIN_EXE_whisper-apr"))
        .args(["align", "--definitely-unknown-flag"])
        .output()
        .expect("spawn whisper-apr");

    assert_eq!(out.status.code(), Some(2));
    assert!(out.stdout.is_empty(), "stdout must be empty on parse error");
    assert!(
        !out.stderr.is_empty(),
        "stderr must be non-empty on parse error"
    );
}

#[test]
fn align_bin_validates_audio_before_model_and_exits_2_on_corrupt_model() {
    let dir = TempDir::new("audio_before_model");
    let empty_wav = dir.path().join("empty.wav");
    write_pcm16_wav(&empty_wav, &[]);
    let corrupt_apr = dir.path().join("corrupt.apr");
    fs::write(&corrupt_apr, b"not-an-apr-file").expect("write corrupt apr");

    let empty_out = Command::new(env!("CARGO_BIN_EXE_whisper-apr"))
        .args(["align", "--audio"])
        .arg(&empty_wav)
        .args(["--text", "hello", "--model-path"])
        .arg(&corrupt_apr)
        .output()
        .expect("spawn whisper-apr");

    assert_eq!(empty_out.status.code(), Some(2));
    assert!(empty_out.stdout.is_empty());
    let empty_err = String::from_utf8_lossy(&empty_out.stderr);
    assert!(
        empty_err.contains("zero samples"),
        "empty audio must fail before corrupt .apr load, got: {empty_err}"
    );

    let valid_wav = dir.path().join("valid.wav");
    write_pcm16_wav(&valid_wav, &vec![500i16; 1600]);
    let corrupt_out = Command::new(env!("CARGO_BIN_EXE_whisper-apr"))
        .args(["align", "--audio"])
        .arg(&valid_wav)
        .args(["--text", "hello", "--model-path"])
        .arg(&corrupt_apr)
        .output()
        .expect("spawn whisper-apr");

    assert_eq!(corrupt_out.status.code(), Some(2));
    assert!(corrupt_out.stdout.is_empty());
    assert!(!corrupt_out.stderr.is_empty());
}
