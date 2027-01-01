//! Multi-shard SafeTensors loader (`ShardedSafeTensorsLoader`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use safetensors::SafeTensors;

use crate::error::{WhisperError, WhisperResult};
use crate::format::apr2::{Apr2Writer, Lfm2Config, QuantConfig};

use super::dtype::decode_tensor_view_f32;
use super::mapping::map_tensor_name;

/// Loader for sharded HuggingFace safetensors models
///
/// Handles models split across multiple files (e.g., `model-00001-of-00002.safetensors`).
#[derive(Debug)]
pub struct ShardedSafeTensorsLoader {
    /// Base directory containing shards
    base_dir: PathBuf,
    /// Tensor name to shard file mapping
    tensor_to_shard: HashMap<String, String>,
    /// All tensor names
    tensor_names: Vec<String>,
}

impl ShardedSafeTensorsLoader {
    /// Load sharded safetensors from a directory
    ///
    /// # Errors
    /// Returns error if directory is missing required files
    pub fn load(dir: impl AsRef<Path>) -> WhisperResult<Self> {
        let dir = dir.as_ref().to_path_buf();

        let index_path = dir.join("model.safetensors.index.json");
        if !index_path.exists() {
            return Err(WhisperError::Format(
                "Directory missing model.safetensors.index.json".to_string(),
            ));
        }

        let index_content = std::fs::read_to_string(&index_path)?;
        let index: serde_json::Value = serde_json::from_str(&index_content)
            .map_err(|e| WhisperError::Format(format!("Invalid index.json: {e}")))?;

        let weight_map = index
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| WhisperError::Format("Missing weight_map in index.json".to_string()))?;

        let mut tensor_to_shard = HashMap::new();
        let mut tensor_names = Vec::new();

        for (tensor_name, shard_file) in weight_map {
            if let Some(shard) = shard_file.as_str() {
                tensor_to_shard.insert(tensor_name.clone(), shard.to_string());
                tensor_names.push(tensor_name.clone());
            }
        }

        tensor_names.sort();

        Ok(Self {
            base_dir: dir,
            tensor_to_shard,
            tensor_names,
        })
    }

    /// Get list of tensor names
    #[must_use]
    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    /// Get total parameter count from metadata
    #[must_use]
    pub fn total_params(&self) -> Option<u64> {
        let index_path = self.base_dir.join("model.safetensors.index.json");
        let content = std::fs::read_to_string(&index_path).ok()?;
        let index: serde_json::Value = serde_json::from_str(&content).ok()?;
        index
            .get("metadata")
            .and_then(|m| m.get("total_parameters"))
            .and_then(|p| p.as_u64())
    }

    /// Get tensor data as f32
    ///
    /// # Errors
    /// Returns error if tensor not found or conversion fails
    pub fn get_tensor_f32(&self, name: &str) -> WhisperResult<(Vec<usize>, Vec<f32>)> {
        let shard_file = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| WhisperError::Format(format!("Tensor not found: {name}")))?;

        let shard_path = self.base_dir.join(shard_file);
        let shard_data = std::fs::read(&shard_path)?;

        let tensors = SafeTensors::deserialize(&shard_data)
            .map_err(|e| WhisperError::Format(format!("safetensors parse error: {e}")))?;

        let tensor = tensors
            .tensor(name)
            .map_err(|e| WhisperError::Format(format!("tensor not found: {name}: {e}")))?;

        decode_tensor_view_f32(&tensor)
    }

    /// Convert to APR2 format
    ///
    /// # Arguments
    /// * `config` - LFM2 model configuration
    /// * `quant` - Quantization configuration
    /// * `quantize` - Whether to quantize weights
    ///
    /// # Errors
    /// Returns error if conversion fails
    pub fn to_apr2(
        &self,
        config: Lfm2Config,
        quant: QuantConfig,
        quantize: bool,
    ) -> WhisperResult<Apr2Writer> {
        let mut writer = Apr2Writer::lfm2(config, quant);

        for hf_name in &self.tensor_names {
            let internal_name = map_tensor_name(hf_name);
            let (shape, f32_data) = self.get_tensor_f32(hf_name)?;

            if quantize {
                writer.add_int8_quantized(&internal_name, shape, &f32_data);
            } else {
                writer.add_f32(&internal_name, shape, &f32_data);
            }
        }

        Ok(writer)
    }
}
