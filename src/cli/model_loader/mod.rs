// `cli` is now in default features (#55); items below are reachable only under
// the converter / phase3-encryption feature combos and lint as dead code
// when only `cli` is on. This is pre-existing technical debt — file follow-up.
#![allow(dead_code)]

//! Model loading and caching for whisper-apr CLI
//!
//! This module handles automatic downloading of Whisper and Moonshine models
//! from HuggingFace when no local model path is provided.
//!
//! # Cache Location
//!
//! Models are cached in `~/.cache/whisper-apr/models/` following XDG conventions.
//!
//! # Supported Models
//!
//! - `openai/whisper-tiny` → tiny.apr
//! - `openai/whisper-base` → base.apr
//! - `openai/whisper-small` → small.apr
//! - `openai/whisper-medium` → medium.apr
//! - `openai/whisper-large-v3` → large.apr
//! - `usefulsensors/moonshine-tiny` → moonshine-tiny.apr
//! - `usefulsensors/moonshine-base` → moonshine-base.apr

use std::path::PathBuf;

use super::args::ModelSize;
use crate::WhisperApr;

#[cfg(feature = "converter")]
mod download;
#[cfg(feature = "converter")]
mod safetensors_convert;
#[cfg(feature = "converter")]
mod vocab;

#[cfg(test)]
mod tests;

/// GGUF magic bytes: "GGUF" in little-endian = 0x46554747
pub(super) const GGUF_MAGIC: u32 = 0x4655_4747;

/// Model loader error
#[derive(Debug, thiserror::Error)]
pub enum ModelLoaderError {
    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Model load error
    #[error("Model load error: {0}")]
    ModelLoad(#[from] crate::WhisperError),

    /// Download error
    #[error("Download error: {0}")]
    Download(String),

    /// Cache error
    #[error("Cache error: {0}")]
    Cache(String),
}

/// Result type for model loader operations
pub type ModelLoaderResult<T> = Result<T, ModelLoaderError>;

/// HuggingFace repository IDs for Whisper and Moonshine models
pub(super) fn get_hf_repo_id(size: ModelSize) -> &'static str {
    match size {
        ModelSize::Tiny => "openai/whisper-tiny",
        ModelSize::Base => "openai/whisper-base",
        ModelSize::Small => "openai/whisper-small",
        ModelSize::Medium => "openai/whisper-medium",
        ModelSize::Large => "openai/whisper-large-v3",
        ModelSize::LargeV3Turbo => "openai/whisper-large-v3-turbo",
        ModelSize::MoonshineTiny => "usefulsensors/moonshine-tiny",
        ModelSize::MoonshineBase => "usefulsensors/moonshine-base",
    }
}

/// Get the filename for a model size
pub(super) fn get_model_filename(size: ModelSize) -> &'static str {
    match size {
        ModelSize::Tiny => "tiny.apr",
        ModelSize::Base => "base.apr",
        ModelSize::Small => "small.apr",
        ModelSize::Medium => "medium.apr",
        ModelSize::Large => "large.apr",
        ModelSize::LargeV3Turbo => "large-v3-turbo.apr",
        ModelSize::MoonshineTiny => "moonshine-tiny.apr",
        ModelSize::MoonshineBase => "moonshine-base.apr",
    }
}

/// Get the cache directory for whisper-apr models
pub fn get_cache_dir() -> PathBuf {
    // Follow XDG conventions
    if let Ok(xdg_cache) = std::env::var("XDG_CACHE_HOME") {
        PathBuf::from(xdg_cache).join("whisper-apr").join("models")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home)
            .join(".cache")
            .join("whisper-apr")
            .join("models")
    } else {
        // Fallback to current directory
        PathBuf::from(".cache").join("whisper-apr").join("models")
    }
}

/// Get the cache path for a specific model size
pub fn get_model_cache_path(size: ModelSize) -> PathBuf {
    get_cache_dir().join(get_model_filename(size))
}

/// Check if a model is already cached
pub fn is_model_cached(size: ModelSize) -> bool {
    let path = get_model_cache_path(size);
    path.exists() && path.metadata().map(|m| m.len() > 0).unwrap_or(false)
}

/// Print an info message to stderr when verbose mode is enabled.
pub(super) fn log_verbose(verbose: bool, msg: &str) {
    if verbose {
        eprintln!("[INFO] {msg}");
    }
}

/// Load a model from a file path, auto-detecting APR vs GGUF format.
///
/// Uses memory-mapped I/O for APR files to avoid copying the entire model
/// into userspace memory. The OS pages in data on demand from the page cache,
/// matching whisper.cpp's mmap-based loading strategy.
pub(super) fn load_model_from_path(path: &std::path::Path) -> ModelLoaderResult<WhisperApr> {
    let file = crate::cli::fs_io::open_file(path)?;
    let meta = file
        .metadata()
        .map_err(|e| crate::cli::fs_io::with_path(path, &e))?;
    if meta.is_dir() {
        return Err(ModelLoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{}: is a directory", path.display()),
        )));
    }

    // SAFETY: The file is opened read-only and not modified during the lifetime
    // of the mmap. The mmap is used only within this function scope.
    let mmap =
        unsafe { memmap2::Mmap::map(&file).map_err(|e| crate::cli::fs_io::with_path(path, &e))? };
    let bytes: &[u8] = &mmap;

    // Check for GGUF magic in first 4 bytes
    #[cfg(feature = "converter")]
    if bytes.len() >= 4 {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic == GGUF_MAGIC {
            let apr_bytes =
                crate::format::load_gguf_whisper(path).map_err(ModelLoaderError::ModelLoad)?;
            return WhisperApr::load_from_apr(&apr_bytes).map_err(ModelLoaderError::from);
        }
    }

    WhisperApr::load_from_apr(bytes).map_err(ModelLoaderError::from)
}

/// Load a model from an explicit path or from `cache_dir`.
///
/// When `allow_download` is `false`, missing models fail closed without
/// touching the host cache or network (even if `converter` is enabled).
pub(crate) fn load_model_from_cache_dir(
    size: ModelSize,
    model_path: Option<&std::path::Path>,
    cache_dir: &std::path::Path,
    allow_download: bool,
    verbose: bool,
) -> ModelLoaderResult<WhisperApr> {
    if let Some(path) = model_path {
        if verbose {
            eprintln!("[INFO] Loading model from: {}", path.display());
        }
        return load_model_from_path(path);
    }

    let cache_path = cache_dir.join(get_model_filename(size));
    if cache_path.exists() && cache_path.metadata().map(|m| m.len() > 0).unwrap_or(false) {
        if verbose {
            eprintln!("[INFO] Loading cached model: {}", cache_path.display());
        }
        return load_model_from_path(&cache_path);
    }

    #[cfg(feature = "converter")]
    {
        if allow_download {
            if verbose {
                eprintln!("[INFO] Model not cached, downloading...");
            }
            let downloaded_path = download::download_model(size, verbose)?;
            return load_model_from_path(&downloaded_path);
        }
        Err(ModelLoaderError::Download(format!(
            "Model {:?} not cached in {} and auto-download is disabled; pass --model-path <FILE.apr>.",
            size,
            cache_dir.display()
        )))
    }

    #[cfg(not(feature = "converter"))]
    {
        let _ = allow_download;
        Err(ModelLoaderError::Download(format!(
            "Model {:?} not cached; auto-download needs the 'converter' feature (off by default to keep deps small). \
             Reinstall with `cargo install whisper-apr --features converter`, or pass --model-path <FILE.apr>.",
            size
        )))
    }
}

/// Download and convert a model from HuggingFace Hub into the local `.apr` cache.
#[cfg(feature = "converter")]
pub(crate) fn download_model(size: ModelSize, verbose: bool) -> ModelLoaderResult<PathBuf> {
    download::download_model(size, verbose)
}

/// Load a model, downloading from HuggingFace if not cached
///
/// # Arguments
///
/// * `size` - Model size to load
/// * `model_path` - Optional explicit path to .apr file
/// * `verbose` - Whether to print progress messages
///
/// # Returns
///
/// Loaded WhisperApr model with weights
pub fn load_or_download_model(
    size: ModelSize,
    model_path: Option<&std::path::Path>,
    verbose: bool,
) -> ModelLoaderResult<WhisperApr> {
    load_model_from_cache_dir(size, model_path, &get_cache_dir(), true, verbose)
}
