//! SafeTensors-to-APR conversion helpers for Whisper and Moonshine models.

use std::path::Path;

use crate::cli::args::ModelSize;
use crate::format::{build_whisper_metadata, AprV2Writer, MelFilterbankData, TensorDType};
use crate::model::ModelConfig;

use super::vocab::{load_moonshine_vocabulary, load_vocabulary_from_json};
use super::{get_hf_repo_id, ModelLoaderError, ModelLoaderResult};

/// Shape + data pair extracted during Moonshine tensor conversion.
type TensorShapeData = (Vec<usize>, Vec<f32>);

/// Map `ModelSize` to its `ModelConfig`.
fn model_config_for_size(size: ModelSize) -> ModelConfig {
    match size {
        ModelSize::Tiny => ModelConfig::tiny(),
        ModelSize::Base => ModelConfig::base(),
        ModelSize::Small => ModelConfig::small(),
        ModelSize::Medium => ModelConfig::medium(),
        ModelSize::Large => ModelConfig::large(),
        ModelSize::LargeV3Turbo => ModelConfig::large_v3_turbo(),
        ModelSize::MoonshineTiny => ModelConfig::moonshine_tiny(),
        ModelSize::MoonshineBase => ModelConfig::moonshine_base(),
    }
}

/// Convert a safetensors tensor view to f32 data, returning None for unsupported dtypes
fn convert_tensor_to_f32(tensor: &safetensors::tensor::TensorView<'_>) -> Option<Vec<f32>> {
    match tensor.dtype() {
        safetensors::Dtype::F32 => Some(
            tensor
                .data()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ),
        safetensors::Dtype::F16 => Some(
            tensor
                .data()
                .chunks(2)
                .map(|b| {
                    let bits = u16::from_le_bytes([b[0], b[1]]);
                    half::f16::from_bits(bits).to_f32()
                })
                .collect(),
        ),
        safetensors::Dtype::BF16 => Some(
            tensor
                .data()
                .chunks(2)
                .map(|b| {
                    let bits = u16::from_le_bytes([b[0], b[1]]);
                    half::bf16::from_bits(bits).to_f32()
                })
                .collect(),
        ),
        _ => None,
    }
}

/// Embed Whisper mel filterbank and BPE vocabulary into `writer`.
fn embed_whisper_mel_and_vocab(
    writer: &mut AprV2Writer,
    preprocessor_path: &Path,
    vocab_path: &Path,
    verbose: bool,
) {
    if let Ok(mel_filterbank) = load_mel_filters_from_preprocessor(preprocessor_path, verbose) {
        if verbose {
            eprintln!(
                "[INFO] Embedding mel filterbank: {} x {} = {} values",
                mel_filterbank.n_mels,
                mel_filterbank.n_freqs,
                mel_filterbank.data.len()
            );
        }
        writer.add_f32_tensor(
            "__mel_filters__",
            vec![
                mel_filterbank.n_mels as usize,
                mel_filterbank.n_freqs as usize,
            ],
            &mel_filterbank.data,
        );
    }

    if let Ok(vocab) = load_vocabulary_from_json(vocab_path, verbose) {
        if verbose {
            eprintln!("[INFO] Embedding vocabulary with {} tokens", vocab.len());
        }
        let vocab_bytes = vocab.to_bytes();
        writer.add_tensor(
            "__vocab__",
            TensorDType::U8,
            vec![vocab_bytes.len()],
            vocab_bytes,
        );
    } else if verbose {
        eprintln!("[WARN] Failed to load vocabulary, using base tokens");
    }
}

/// Convert Whisper SafeTensors to .apr format.
pub(super) fn convert_safetensors_to_apr(
    safetensors_path: &Path,
    vocab_path: &Path,
    preprocessor_path: &Path,
    apr_path: &Path,
    size: ModelSize,
    verbose: bool,
) -> ModelLoaderResult<()> {
    use safetensors::SafeTensors;

    if verbose {
        eprintln!("[INFO] Converting to .apr format...");
    }

    let data = crate::cli::fs_io::read_bytes(safetensors_path)?;
    let tensors =
        SafeTensors::deserialize(&data).map_err(|e| ModelLoaderError::Download(e.to_string()))?;

    let config = model_config_for_size(size);
    let source = format!("hf://{}", get_hf_repo_id(size));
    let metadata = build_whisper_metadata(&config, &source);
    let mut writer = AprV2Writer::new(metadata);

    embed_whisper_mel_and_vocab(&mut writer, preprocessor_path, vocab_path, verbose);

    for (name, tensor) in tensors.tensors() {
        let Some(f32_data) = convert_tensor_to_f32(&tensor) else {
            if verbose {
                eprintln!("[WARN] Skipping tensor {name} with unsupported dtype");
            }
            continue;
        };

        let our_name = map_tensor_name(&name);
        let shape: Vec<usize> = tensor.shape().to_vec();
        writer.add_f32_tensor(our_name, shape, &f32_data);
    }

    let apr_data = writer
        .write()
        .map_err(|e| ModelLoaderError::Download(format!("Failed to write APR: {e}")))?;
    crate::format::precheck_apr_bytes(&apr_data)
        .map_err(|e| ModelLoaderError::Download(format!("Generated APR failed validation: {e}")))?;
    crate::cli::fs_io::write_bytes(apr_path, apr_data)?;

    if verbose {
        eprintln!("[INFO] Saved model to: {}", apr_path.display());
    }

    Ok(())
}

/// Convert Moonshine SafeTensors to .apr format.
///
/// Moonshine models use different tensor naming, no mel filterbank,
/// and BPE tokenizer from tokenizer.json. Tied embeddings
/// (`proj_out` = `embed_tokens`) are handled by cloning.
pub(super) fn convert_moonshine_safetensors_to_apr(
    safetensors_path: &Path,
    tokenizer_path: &Path,
    apr_path: &Path,
    size: ModelSize,
    verbose: bool,
) -> ModelLoaderResult<()> {
    use safetensors::SafeTensors;

    if verbose {
        eprintln!("[INFO] Converting Moonshine SafeTensors to .apr format...");
    }

    let data = crate::cli::fs_io::read_bytes(safetensors_path)?;
    let tensors =
        SafeTensors::deserialize(&data).map_err(|e| ModelLoaderError::Download(e.to_string()))?;

    let config = match size {
        ModelSize::MoonshineTiny => ModelConfig::moonshine_tiny(),
        ModelSize::MoonshineBase => ModelConfig::moonshine_base(),
        _ => unreachable!("only called for Moonshine models"),
    };

    let source = format!("hf://{}", get_hf_repo_id(size));
    let metadata = build_whisper_metadata(&config, &source);
    let mut writer = AprV2Writer::new(metadata);

    embed_moonshine_vocab(&mut writer, tokenizer_path, verbose);

    let (has_proj_out, embed_tokens_data) =
        convert_moonshine_tensors(&tensors, &mut writer, verbose);

    if !has_proj_out {
        if let Some((shape, data)) = embed_tokens_data {
            if verbose {
                eprintln!("[INFO] Tied embeddings: cloning embed_tokens -> proj_out");
            }
            writer.add_f32_tensor("decoder.proj_out.weight", shape, &data);
        }
    }

    let apr_data = writer
        .write()
        .map_err(|e| ModelLoaderError::Download(format!("Failed to write APR: {e}")))?;
    crate::format::precheck_apr_bytes(&apr_data)
        .map_err(|e| ModelLoaderError::Download(format!("Generated APR failed validation: {e}")))?;
    crate::cli::fs_io::write_bytes(apr_path, apr_data)?;

    if verbose {
        eprintln!("[INFO] Saved Moonshine model to: {}", apr_path.display());
    }

    Ok(())
}

/// Embed Moonshine vocabulary into APR writer from tokenizer.json as binary tensor.
fn embed_moonshine_vocab(writer: &mut AprV2Writer, tokenizer_path: &Path, verbose: bool) {
    if let Ok(vocab) = load_moonshine_vocabulary(tokenizer_path, verbose) {
        if verbose {
            eprintln!(
                "[INFO] Embedding Moonshine vocabulary with {} tokens",
                vocab.len()
            );
        }
        let vocab_bytes = vocab.to_bytes();
        writer.add_tensor(
            "__vocab__",
            TensorDType::U8,
            vec![vocab_bytes.len()],
            vocab_bytes,
        );
    } else if verbose {
        eprintln!("[WARN] Failed to load Moonshine tokenizer, vocab not embedded");
    }
}

/// Convert all Moonshine tensors, returning `(has_proj_out, embed_tokens_data)`.
fn convert_moonshine_tensors(
    tensors: &safetensors::SafeTensors<'_>,
    writer: &mut AprV2Writer,
    verbose: bool,
) -> (bool, Option<TensorShapeData>) {
    use crate::format::map_moonshine_tensor_name;

    let mut embed_tokens_data: Option<TensorShapeData> = None;
    let mut has_proj_out = false;

    for (name, tensor) in tensors.tensors() {
        let Some(f32_data) = convert_tensor_to_f32(&tensor) else {
            if verbose {
                eprintln!("[WARN] Skipping tensor {name} with unsupported dtype");
            }
            continue;
        };

        let our_name = map_moonshine_tensor_name(&name);
        let shape: Vec<usize> = tensor.shape().to_vec();

        if our_name == "decoder.proj_out.weight" {
            has_proj_out = true;
        }
        if our_name == "decoder.token_embedding.weight" {
            embed_tokens_data = Some((shape.clone(), f32_data.clone()));
        }

        writer.add_f32_tensor(our_name, shape, &f32_data);
    }

    (has_proj_out, embed_tokens_data)
}

/// Map HuggingFace tensor names to our internal format by stripping the `model.` prefix.
fn map_tensor_name(hf_name: &str) -> String {
    if let Some(stripped) = hf_name.strip_prefix("model.") {
        stripped.to_string()
    } else {
        hf_name.to_string()
    }
}

/// Load mel filters from HuggingFace `preprocessor_config.json`.
fn load_mel_filters_from_preprocessor(
    preprocessor_path: &Path,
    verbose: bool,
) -> ModelLoaderResult<MelFilterbankData> {
    let json_str = crate::cli::fs_io::read_to_string(preprocessor_path)?;
    let config: serde_json::Value =
        serde_json::from_str(&json_str).map_err(|e| ModelLoaderError::Download(e.to_string()))?;

    let mel_filters_value = config
        .get("mel_filters")
        .ok_or_else(|| ModelLoaderError::Download("mel_filters not found in config".to_string()))?;

    let mel_filters_2d: Vec<Vec<f64>> = serde_json::from_value(mel_filters_value.clone())
        .map_err(|e| ModelLoaderError::Download(format!("Failed to parse mel_filters: {e}")))?;

    let n_mels = mel_filters_2d.len();
    let n_freqs = mel_filters_2d.first().map_or(0, Vec::len);

    if verbose {
        eprintln!(
            "[INFO] Loaded mel filters from preprocessor_config.json: {} x {}",
            n_mels, n_freqs
        );
    }

    let data: Vec<f32> = mel_filters_2d
        .into_iter()
        .flat_map(|row| row.into_iter().map(|v| v as f32))
        .collect();

    Ok(MelFilterbankData {
        n_mels: n_mels as u32,
        n_freqs: n_freqs as u32,
        data,
    })
}
