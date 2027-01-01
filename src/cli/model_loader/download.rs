//! HuggingFace Hub download orchestration for `model_loader`.

use std::path::PathBuf;

use crate::cli::args::ModelSize;

use super::safetensors_convert::{
    convert_moonshine_safetensors_to_apr, convert_safetensors_to_apr,
};
use super::{
    get_hf_repo_id, get_model_cache_path, log_verbose, ModelLoaderError, ModelLoaderResult,
};

/// Download a model from HuggingFace Hub
///
/// Downloads SafeTensors weights and converts them to .apr format.
/// Whisper models include mel filterbank and vocabulary embedding.
/// Moonshine models use their own tensor name mapping (no mel/vocab).
pub(super) fn download_model(size: ModelSize, verbose: bool) -> ModelLoaderResult<PathBuf> {
    use hf_hub::api::sync::Api;

    let repo_id = get_hf_repo_id(size);
    let cache_path = get_model_cache_path(size);

    log_verbose(
        verbose,
        &format!("Downloading model from HuggingFace: {repo_id}"),
    );

    // Ensure cache directory exists
    if let Some(parent) = cache_path.parent() {
        crate::cli::fs_io::create_dir_all(parent)?;
    }

    let api = Api::new().map_err(|e| ModelLoaderError::Download(e.to_string()))?;
    let repo = api.model(repo_id.to_string());

    let safetensors_path = download_hf_file(&repo, "model.safetensors", "model", verbose)?;

    // Moonshine uses SafeTensors with different tensor naming and no mel/vocab
    if size.is_moonshine() {
        let tokenizer_path = download_hf_file(&repo, "tokenizer.json", "tokenizer", verbose)?;
        convert_moonshine_safetensors_to_apr(
            &safetensors_path,
            &tokenizer_path,
            &cache_path,
            size,
            verbose,
        )?;
        return Ok(cache_path);
    }

    let vocab_path = download_hf_file(&repo, "vocab.json", "vocab", verbose)?;
    let preprocessor_path = download_hf_file(
        &repo,
        "preprocessor_config.json",
        "preprocessor_config",
        verbose,
    )?;

    convert_safetensors_to_apr(
        &safetensors_path,
        &vocab_path,
        &preprocessor_path,
        &cache_path,
        size,
        verbose,
    )?;

    Ok(cache_path)
}

/// Download a single file from a HuggingFace repo with optional verbose logging.
fn download_hf_file(
    repo: &hf_hub::api::sync::ApiRepo,
    filename: &str,
    label: &str,
    verbose: bool,
) -> ModelLoaderResult<PathBuf> {
    let path = repo
        .get(filename)
        .map_err(|e| ModelLoaderError::Download(format!("Failed to download {label}: {e}")))?;
    log_verbose(verbose, &format!("Downloaded {filename}"));
    Ok(path)
}
