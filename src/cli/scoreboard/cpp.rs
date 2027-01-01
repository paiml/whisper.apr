//! `whisper.cpp` comparator engine runner for `score --set --cpp-bin --cpp-model` (#182, #95).
//!
//! Invokes `whisper-cli` directly (no shell) with deterministic greedy settings
//! (`-bs 1 -bo 1 -nf -l <lang> -osrt -of <prefix>`, plus `--no-gpu` on CPU),
//! computes SHA-256 digests of both the binary and GGML model file, and parses
//! the generated `.srt` output for word error and cue timing comparison.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::cli::commands::{load_audio_samples, CliError, CliResult};
use crate::timestamps::alignment::align_window::sha256_file_hex;

use super::parse_srt_cues;
use super::transcribe::{ClipTranscriber, DecodeSettings, TranscribedClip};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temp directory removed automatically on drop.
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create() -> CliResult<Self> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("wapr-cpp-score-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Resolves a binary path either directly (if it contains a path separator) or via `PATH`.
pub(super) fn resolve_binary(bin: &Path) -> CliResult<PathBuf> {
    if bin.components().count() > 1 {
        if bin.is_file() {
            return Ok(bin.to_path_buf());
        }
        return Err(CliError::FileNotFound(bin.display().to_string()));
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(CliError::FileNotFound(bin.display().to_string()))
}

/// Builds the exact deterministic greedy CLI arguments matching `whisper-apr` (#95).
#[must_use]
pub(super) fn build_cpp_args(
    model_path: &Path,
    audio_path: &Path,
    out_prefix: &Path,
    use_gpu: bool,
    language: &str,
) -> Vec<OsString> {
    let mut args: Vec<OsString> = vec![
        OsString::from("-m"),
        model_path.as_os_str().to_os_string(),
        OsString::from("-f"),
        audio_path.as_os_str().to_os_string(),
        OsString::from("-bs"),
        OsString::from("1"),
        OsString::from("-bo"),
        OsString::from("1"),
        OsString::from("-nf"),
        OsString::from("-l"),
        OsString::from(language),
        OsString::from("-osrt"),
        OsString::from("-of"),
        out_prefix.as_os_str().to_os_string(),
    ];
    if !use_gpu {
        args.push(OsString::from("--no-gpu"));
    }
    args
}

/// Comparator transcriber invoking `whisper.cpp` (`whisper-cli`) per clip.
pub(super) struct WhisperCppTranscriber {
    bin_path: PathBuf,
    model_path: PathBuf,
    model_label: String,
    backend: String,
    binary_sha256: String,
    model_sha256: String,
    settings: DecodeSettings,
    use_gpu: bool,
}

impl WhisperCppTranscriber {
    /// Resolves binary + model paths and computes their SHA-256 provenance digests.
    pub(super) fn open(
        bin_path: &Path,
        model_path: &Path,
        use_gpu: bool,
        language: Option<&str>,
    ) -> CliResult<Self> {
        let resolved_bin = resolve_binary(bin_path)?;
        if !model_path.is_file() {
            return Err(CliError::FileNotFound(model_path.display().to_string()));
        }
        let binary_sha256 = sha256_file_hex(&resolved_bin)?;
        let model_sha256 = sha256_file_hex(model_path)?;
        let lang = language.unwrap_or("en");
        let backend = if use_gpu {
            "whisper.cpp-gpu".to_owned()
        } else {
            "whisper.cpp-cpu".to_owned()
        };
        Ok(Self {
            bin_path: resolved_bin,
            model_path: model_path.to_path_buf(),
            model_label: model_path.display().to_string(),
            backend,
            binary_sha256,
            model_sha256,
            settings: DecodeSettings::greedy(lang),
            use_gpu,
        })
    }
}

impl ClipTranscriber for WhisperCppTranscriber {
    fn engine_name(&self) -> &'static str {
        "whisper.cpp"
    }

    fn model_label(&self) -> &str {
        &self.model_label
    }

    fn backend(&self) -> &str {
        &self.backend
    }

    fn model_load_ms(&self) -> f64 {
        0.0
    }

    fn binary_sha256(&self) -> Option<&str> {
        Some(&self.binary_sha256)
    }

    fn model_sha256(&self) -> Option<&str> {
        Some(&self.model_sha256)
    }

    fn settings(&self) -> DecodeSettings {
        self.settings.clone()
    }

    fn peak_memory_bytes(&self) -> Option<u64> {
        // whisper.cpp runs as a child subprocess; parent /proc/self/status VmHWM
        // does not measure child peak RSS, so report None (not_measured).
        None
    }

    fn transcribe_clip(&mut self, audio_path: &Path) -> CliResult<TranscribedClip> {
        let bytes = crate::cli::fs_io::read_bytes(audio_path)?;
        let samples = load_audio_samples(audio_path, &bytes)?;
        let audio_secs = samples.len() as f64 / 16_000.0;

        let tmp = TempDirGuard::create()?;
        let out_prefix = tmp.path().join("out");
        let argv = build_cpp_args(
            &self.model_path,
            audio_path,
            &out_prefix,
            self.use_gpu,
            &self.settings.language,
        );

        let start = Instant::now();
        let output = Command::new(&self.bin_path)
            .args(&argv)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| {
                CliError::InvalidArgument(format!(
                    "failed to spawn whisper.cpp '{}': {e}",
                    self.bin_path.display()
                ))
            })?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.0;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let snippet = stderr.trim();
            return Err(CliError::InvalidArgument(format!(
                "whisper.cpp exited with {} on {}: {}",
                output.status,
                audio_path.display(),
                if snippet.is_empty() {
                    "(no stderr)"
                } else {
                    snippet
                }
            )));
        }

        let srt_path = tmp.path().join("out.srt");
        if !srt_path.is_file() {
            return Err(CliError::InvalidArgument(format!(
                "whisper.cpp exited 0 on {} but produced no SRT file at {}",
                audio_path.display(),
                srt_path.display()
            )));
        }
        let srt_content = crate::cli::fs_io::read_to_string(&srt_path)?;
        let cues = parse_srt_cues(&srt_content).map_err(|block| {
            CliError::InvalidArgument(format!(
                "whisper.cpp produced invalid SRT cue block {block} for {}",
                audio_path.display()
            ))
        })?;
        let text = cues
            .iter()
            .flat_map(|c| c.words.iter().map(String::as_str))
            .collect::<Vec<&str>>()
            .join(" ");

        Ok(TranscribedClip {
            text,
            cues,
            wall_ms,
            audio_secs,
        })
    }
}
