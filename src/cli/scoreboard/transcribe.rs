//! Live `whisper-apr` transcription runner for `score --set --model` (#182).
//!
//! Loads the model once, transcribes every audio clip in a set list, and records
//! wall time, audio duration, real-time factor (RTF), peak process RSS memory
//! (`VmHWM`), and the actual compute backend used.

use std::path::Path;
use std::time::Instant;

use crate::cli::args::Args;
use crate::cli::commands::{load_audio_samples, CliError, CliResult};
use crate::{DecodingStrategy, Task, TranscribeOptions, WhisperApr};

use super::{normalize_words, TimedCue};

/// Per-clip speed metrics recorded during `score --set --model`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RunMetrics {
    /// Wall-clock decode time for this clip in milliseconds
    pub(super) wall_ms: f64,
    /// Audio duration in seconds (16 kHz samples / 16000.0)
    pub(super) audio_secs: f64,
    /// Real-time factor (`wall_secs / audio_secs`); `None` when audio duration is 0 or non-finite
    pub(super) rtf: Option<f64>,
}

impl RunMetrics {
    /// Constructs per-clip metrics, computing RTF fail-closed (`None` when unmeasurable).
    #[must_use]
    pub(super) fn new(wall_ms: f64, audio_secs: f64) -> Self {
        Self {
            wall_ms,
            audio_secs,
            rtf: compute_rtf(wall_ms, audio_secs),
        }
    }

    /// Formats a human-readable suffix appended to a scored row line.
    #[must_use]
    pub(super) fn format_suffix(&self) -> String {
        let rtf_str = self
            .rtf
            .map_or_else(|| "not_measured".to_owned(), |r| format!("{r:.3}"));
        format!(
            "; wall {:.0}ms, audio {:.2}s, RTF {rtf_str}",
            self.wall_ms, self.audio_secs
        )
    }
}

/// Matching greedy decode settings recorded by every engine (#95, #182).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(super) struct DecodeSettings {
    /// Decoding strategy (`"greedy"`)
    pub(super) strategy: &'static str,
    /// Beam size (`1` for greedy)
    pub(super) beam_size: u32,
    /// Best-of candidates (`1` for greedy)
    pub(super) best_of: u32,
    /// Disable temperature fallback (`true` for deterministic greedy comparison)
    pub(super) no_fallback: bool,
    /// Language code (`"en"`, `"auto"`, etc.)
    pub(super) language: String,
}

impl DecodeSettings {
    /// Standard deterministic greedy settings shared by `whisper-apr` and `whisper.cpp`.
    #[must_use]
    pub(super) fn greedy(language: &str) -> Self {
        Self {
            strategy: "greedy",
            beam_size: 1,
            best_of: 1,
            no_fallback: true,
            language: language.to_owned(),
        }
    }
}

/// Set-level engine, backend, speed, and peak memory summary.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct EngineRun {
    /// Engine identifier (e.g., `"whisper-apr"`, `"whisper.cpp"`)
    pub(super) name: String,
    /// Model path or identifier
    pub(super) model: String,
    /// Actual compute backend used (e.g., `"cpu-simd-parallel"`, `"cuda:RTX 4090"`, `"whisper.cpp-cpu"`)
    pub(super) backend: String,
    /// SHA-256 hex digest of the engine binary (64 lowercase hex chars), if readable
    pub(super) binary_sha256: Option<String>,
    /// SHA-256 hex digest of the model file (64 lowercase hex chars), if readable
    pub(super) model_sha256: Option<String>,
    /// Matching decode settings used by this engine
    pub(super) settings: DecodeSettings,
    /// One-time model load (and optional GPU warmup) time in milliseconds
    pub(super) model_load_ms: f64,
    /// Total decode wall-clock time across all clips in milliseconds
    pub(super) wall_ms: f64,
    /// Total audio duration across all clips in seconds
    pub(super) audio_secs: f64,
    /// Pooled real-time factor (`total_wall_secs / total_audio_secs`)
    pub(super) rtf: Option<f64>,
    /// Process peak resident set size (`VmHWM`) in bytes; `None` if unreadable or external subprocess
    pub(super) peak_memory_bytes: Option<u64>,
}

impl EngineRun {
    /// Formats a single-line human-readable summary of engine, backend, hashes, settings, speed, and memory.
    #[must_use]
    pub(super) fn format_summary_line(&self) -> String {
        let rtf_str = self
            .rtf
            .map_or_else(|| "not_measured".to_owned(), |r| format!("{r:.3}"));
        let mem_str = self.peak_memory_bytes.map_or_else(
            || "not_measured".to_owned(),
            |b| format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)),
        );
        let bin_hash: String = self.binary_sha256.as_deref().map_or_else(
            || "not_measured".to_owned(),
            |h| h.chars().take(12).collect(),
        );
        let model_hash: String = self.model_sha256.as_deref().map_or_else(
            || "not_measured".to_owned(),
            |h| h.chars().take(12).collect(),
        );
        format!(
            "ENGINE {} | model={} | backend={} | wall={:.0}ms | audio={:.2}s | RTF={} | peak_mem={} | model_load={:.0}ms | bin_sha256={} | model_sha256={} | settings={}(bs={},bo={},nf={},lang={})",
            self.name,
            self.model,
            self.backend,
            self.wall_ms,
            self.audio_secs,
            rtf_str,
            mem_str,
            self.model_load_ms,
            bin_hash,
            model_hash,
            self.settings.strategy,
            self.settings.beam_size,
            self.settings.best_of,
            self.settings.no_fallback,
            self.settings.language
        )
    }
}

/// Output of transcribing a single audio clip.
#[derive(Debug, Clone)]
pub(super) struct TranscribedClip {
    /// Raw hypothesis text
    pub(super) text: String,
    /// Timed segment cues (used for timing error against `.srt` references)
    pub(super) cues: Vec<TimedCue>,
    /// Wall-clock decode time in milliseconds
    pub(super) wall_ms: f64,
    /// Audio duration in seconds
    pub(super) audio_secs: f64,
}

/// Abstraction over live model transcription so `score --set --model` is unit-testable.
pub(super) trait ClipTranscriber {
    /// Engine name (default: `"whisper-apr"`)
    fn engine_name(&self) -> &'static str {
        "whisper-apr"
    }

    /// Model path or label recorded in the report
    fn model_label(&self) -> &str;

    /// Actual compute backend used during transcription
    fn backend(&self) -> &str;

    /// One-time model load time in milliseconds
    fn model_load_ms(&self) -> f64;

    /// SHA-256 hex digest of the engine binary, if available
    fn binary_sha256(&self) -> Option<&str> {
        None
    }

    /// SHA-256 hex digest of the model file, if available
    fn model_sha256(&self) -> Option<&str> {
        None
    }

    /// Matching decode settings used by this engine
    fn settings(&self) -> DecodeSettings {
        DecodeSettings::greedy("en")
    }

    /// Peak RSS memory in bytes for this engine, or `None` when not measurable
    fn peak_memory_bytes(&self) -> Option<u64> {
        read_peak_memory_bytes()
    }

    /// Transcribe a single audio file and return text, timed cues, and timing metrics
    fn transcribe_clip(&mut self, audio_path: &Path) -> CliResult<TranscribedClip>;
}

/// Computes real-time factor (`wall_secs / audio_secs`), returning `None` when unmeasurable.
#[must_use]
pub(super) fn compute_rtf(wall_ms: f64, audio_secs: f64) -> Option<f64> {
    if audio_secs > 0.0 && audio_secs.is_finite() && wall_ms >= 0.0 && wall_ms.is_finite() {
        Some((wall_ms / 1000.0) / audio_secs)
    } else {
        None
    }
}

/// Parses `VmHWM:` (peak RSS in kB) from Linux `/proc/self/status` contents.
#[must_use]
pub(super) fn parse_vm_hwm_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb_str = rest.split_whitespace().next()?;
            let kb: u64 = kb_str.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Reads the current process peak RSS (`VmHWM`) in bytes from `/proc/self/status`.
///
/// Returns `None` on platforms without `/proc/self/status` or if unreadable (never `0`).
#[must_use]
pub(super) fn read_peak_memory_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_vm_hwm_bytes(&status)
}

/// Returns the compiled CPU backend name reflecting active SIMD and parallelism features.
#[must_use]
pub(super) fn cpu_backend_name() -> &'static str {
    if cfg!(all(feature = "simd", feature = "parallel")) {
        "cpu-simd-parallel"
    } else if cfg!(feature = "simd") {
        "cpu-simd"
    } else if cfg!(feature = "parallel") {
        "cpu-parallel"
    } else {
        "cpu"
    }
}

enum LoadedEngine {
    Cpu(Box<WhisperApr>),
    #[cfg(feature = "realizar-gpu")]
    Cuda(Box<crate::cuda::WhisperCuda>),
}

/// Live `whisper-apr` transcriber for `score --set --model`.
pub(super) struct WhisperAprTranscriber {
    engine: LoadedEngine,
    model_label: String,
    backend: String,
    binary_sha256: Option<String>,
    model_sha256: Option<String>,
    settings: DecodeSettings,
    model_load_ms: f64,
    language: Option<String>,
}

impl WhisperAprTranscriber {
    /// Loads the model once and initializes the requested CPU or CUDA backend.
    ///
    /// Fails closed if the model file is missing or if `use_gpu` is requested without
    /// working CUDA support (never silently falls back to CPU).
    pub(super) fn open(
        model_path: &Path,
        use_gpu: bool,
        language: Option<&str>,
        global: &Args,
    ) -> CliResult<Self> {
        if !model_path.exists() {
            return Err(CliError::FileNotFound(model_path.display().to_string()));
        }

        #[cfg(not(feature = "realizar-gpu"))]
        if use_gpu {
            return Err(CliError::InvalidArgument(
                "GPU decoding requires the `realizar-gpu` feature".to_owned(),
            ));
        }

        let binary_sha256 = std::env::current_exe()
            .ok()
            .and_then(|p| crate::timestamps::alignment::align_window::sha256_file_hex(&p).ok());
        let model_sha256 = Some(crate::timestamps::alignment::align_window::sha256_file_hex(
            model_path,
        )?);

        let load_start = Instant::now();
        let whisper = crate::cli::model_loader::load_model_from_path(model_path)
            .map_err(|e| CliError::InvalidArgument(e.to_string()))?;

        let (engine, backend) = init_backend(whisper, use_gpu, global)?;
        let model_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

        let lang_str = language.unwrap_or("en");
        let resolved_lang = match lang_str {
            "auto" => None,
            other => Some(other.to_owned()),
        };

        Ok(Self {
            engine,
            model_label: model_path.display().to_string(),
            backend,
            binary_sha256,
            model_sha256,
            settings: DecodeSettings::greedy(lang_str),
            model_load_ms,
            language: resolved_lang,
        })
    }
}

fn init_backend(
    whisper: WhisperApr,
    use_gpu: bool,
    global: &Args,
) -> CliResult<(LoadedEngine, String)> {
    #[cfg(feature = "realizar-gpu")]
    if use_gpu {
        if crate::cli::gpu_fit::is_shared_memory_device() {
            #[cfg(feature = "std")]
            let need = if let Some((weight_bytes, max_layer_bytes)) =
                whisper.parakeet_gpu_fp16_weight_bytes()
            {
                crate::cli::gpu_fit::parakeet_gpu_upload_bytes_needed(weight_bytes, max_layer_bytes)
            } else {
                crate::cli::gpu_fit::gpu_upload_bytes_needed(
                    whisper.config().parameter_count() as u64
                )
            };
            #[cfg(not(feature = "std"))]
            let need = crate::cli::gpu_fit::gpu_upload_bytes_needed(
                whisper.config().parameter_count() as u64,
            );
            if let Some(msg) = crate::cli::gpu_fit::gpu_fit_refusal(
                need,
                crate::cli::gpu_fit::available_memory_bytes(),
            ) {
                return Err(CliError::InvalidArgument(msg));
            }
        }
        let mut cuda_model = whisper
            .try_into_cuda(0)
            .map_err(|(_m, e)| CliError::InvalidArgument(e.to_string()))?;
        cuda_model
            .warmup()
            .map_err(|e| CliError::InvalidArgument(e.to_string()))?;
        let dev = cuda_model.device_name().trim().to_owned();
        let backend = if dev.is_empty() {
            "cuda".to_owned()
        } else {
            format!("cuda:{dev}")
        };
        if global.verbose {
            eprintln!("[INFO] Scoreboard backend: {backend}");
        }
        return Ok((LoadedEngine::Cuda(Box::new(cuda_model)), backend));
    }

    let _ = (use_gpu, global);
    Ok((
        LoadedEngine::Cpu(Box::new(whisper)),
        cpu_backend_name().to_owned(),
    ))
}

impl ClipTranscriber for WhisperAprTranscriber {
    fn model_label(&self) -> &str {
        &self.model_label
    }

    fn backend(&self) -> &str {
        &self.backend
    }

    fn model_load_ms(&self) -> f64 {
        self.model_load_ms
    }

    fn binary_sha256(&self) -> Option<&str> {
        self.binary_sha256.as_deref()
    }

    fn model_sha256(&self) -> Option<&str> {
        self.model_sha256.as_deref()
    }

    fn settings(&self) -> DecodeSettings {
        self.settings.clone()
    }

    fn transcribe_clip(&mut self, audio_path: &Path) -> CliResult<TranscribedClip> {
        let bytes = crate::cli::fs_io::read_bytes(audio_path)?;
        let samples = load_audio_samples(audio_path, &bytes)?;
        let audio_secs = samples.len() as f64 / 16_000.0;

        let options = TranscribeOptions {
            language: self.language.clone(),
            task: Task::Transcribe,
            strategy: DecodingStrategy::Greedy,
            ..Default::default()
        };

        let decode_start = Instant::now();
        let result = match &mut self.engine {
            LoadedEngine::Cpu(whisper) => whisper.transcribe(&samples, options)?,
            #[cfg(feature = "realizar-gpu")]
            LoadedEngine::Cuda(cuda_model) => cuda_model
                .transcribe_gpu(&samples, options)
                .map_err(|e| CliError::InvalidArgument(e.to_string()))?,
        };
        let wall_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

        let cues = result
            .segments
            .iter()
            .filter_map(|seg| {
                let words = normalize_words(&seg.text);
                if words.is_empty() {
                    return None;
                }
                Some(TimedCue {
                    start_secs: f64::from(seg.start),
                    end_secs: f64::from(seg.end),
                    words,
                })
            })
            .collect();

        Ok(TranscribedClip {
            text: result.text,
            cues,
            wall_ms,
            audio_secs,
        })
    }
}
