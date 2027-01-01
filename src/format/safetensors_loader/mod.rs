//! SafeTensors Loader for HuggingFace Models
//!
//! This module provides utilities for loading model weights from HuggingFace
//! safetensors format and converting them to APR2 format.
//!
//! # Usage
//!
//! ```rust,ignore
//! use whisper_apr::format::safetensors_loader::SafeTensorsLoader;
//!
//! let loader = SafeTensorsLoader::load("model.safetensors")?;
//! let weights = loader.get_tensor("model.embed_tokens.weight")?;
//! ```
//!
//! # Spec Reference
//!
//! See `docs/specifications/1.0-whisper-apr.md` Section 18.8 for conversion pipeline.

#[cfg(any(feature = "cli", test))]
mod dtype;
#[cfg(feature = "cli")]
mod loader;
mod mapping;
#[cfg(feature = "cli")]
mod sharded;
mod stats;

#[cfg(test)]
mod tests;

#[cfg(feature = "cli")]
pub use loader::SafeTensorsLoader;
pub use mapping::{
    lfm2_weight_mappings, map_moonshine_tensor_name, map_tensor_name, WeightMapping,
};
#[cfg(feature = "cli")]
pub use sharded::ShardedSafeTensorsLoader;
pub use stats::ConversionStats;
