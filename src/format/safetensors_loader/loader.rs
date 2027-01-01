//! Single-file SafeTensors loader (`SafeTensorsLoader`).

use std::path::Path;

use safetensors::SafeTensors;

use crate::error::{WhisperError, WhisperResult};
use crate::format::apr2::{Apr2Writer, Lfm2Config, QuantConfig};

use super::dtype::decode_tensor_view_f32;
use super::mapping::map_tensor_name;
use super::sharded::ShardedSafeTensorsLoader;

/// SafeTensors file loader
#[derive(Debug)]
pub struct SafeTensorsLoader {
    /// Raw file data
    data: Vec<u8>,
    /// Tensor metadata cache
    tensor_names: Vec<String>,
}

impl SafeTensorsLoader {
    /// Load safetensors from a path (file or directory)
    ///
    /// If path is a directory, loads sharded safetensors using index.json.
    /// If path is a file, loads single safetensors file.
    ///
    /// # Errors
    /// Returns error if file cannot be read or parsed
    pub fn load(path: impl AsRef<Path>) -> WhisperResult<Self> {
        let path = path.as_ref();

        if path.is_dir() {
            return Self::load_directory(path);
        }

        let data = std::fs::read(path)?;

        let tensors = SafeTensors::deserialize(&data)
            .map_err(|e| WhisperError::Format(format!("safetensors parse error: {e}")))?;

        let tensor_names: Vec<String> = tensors.names().into_iter().map(String::from).collect();

        Ok(Self { data, tensor_names })
    }

    /// Load safetensors from a directory with sharded files
    ///
    /// # Errors
    /// Returns error if directory is missing required files or points to a sharded model
    fn load_directory(dir: &Path) -> WhisperResult<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        if !index_path.exists() {
            return Err(WhisperError::Format(
                "Directory missing model.safetensors.index.json. Use ShardedSafeTensorsLoader for sharded models.".to_string(),
            ));
        }

        let sharded = ShardedSafeTensorsLoader::load(dir)?;

        Err(WhisperError::Format(format!(
            "This is a sharded model with {} tensors across multiple files. Use ShardedSafeTensorsLoader::load() instead.",
            sharded.tensor_names().len()
        )))
    }

    /// Get list of tensor names
    #[must_use]
    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_names
    }

    /// Get tensor data as f32
    ///
    /// # Errors
    /// Returns error if tensor not found or conversion fails
    pub fn get_tensor_f32(&self, name: &str) -> WhisperResult<(Vec<usize>, Vec<f32>)> {
        let tensors = SafeTensors::deserialize(&self.data)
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
    /// * `quantize` - Whether to quantize weights to int8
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

    /// Get default LFM2 model configuration.
    #[must_use]
    pub fn default_lfm2_config() -> Lfm2Config {
        Lfm2Config::lfm2_2_6b()
    }

    /// Calculate total number of parameters across all tensors.
    ///
    /// # Errors
    /// Returns error if tensors cannot be parsed
    pub fn total_params(&self) -> WhisperResult<u64> {
        let tensors = SafeTensors::deserialize(&self.data)
            .map_err(|e| WhisperError::Format(format!("safetensors parse error: {e}")))?;

        let mut total: u64 = 0;
        for name in tensors.names() {
            if let Ok(tensor) = tensors.tensor(name) {
                let shape = tensor.shape();
                let params: u64 = shape.iter().map(|&d| d as u64).product();
                total = total.saturating_add(params);
            }
        }

        Ok(total)
    }
}
