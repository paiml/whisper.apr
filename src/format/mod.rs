//! APR Model Format (v2)
//!
//! Canonical APR format implementation using `aprender::format::v2`.
//!
//! # Format Overview
//!
//! The APR format is designed for efficient streaming from network or disk
//! with 64-byte alignment for zero-copy mmap access.
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │ Header (64 bytes, 64-byte aligned)                          │
//! │   - Magic: "APR\0" (4 bytes) - ONE format, no versioning    │
//! │   - Version: major.minor (2 bytes)                          │
//! │   - Flags (2 bytes)                                         │
//! │   - Tensor count (4 bytes)                                  │
//! │   - Metadata offset (8 bytes)                               │
//! │   - Metadata size (4 bytes)                                 │
//! │   - Tensor index offset (8 bytes)                           │
//! │   - Data offset (8 bytes)                                   │
//! │   - Checksum (4 bytes)                                      │
//! │   - Reserved (20 bytes, zero-padded)                        │
//! ├─────────────────────────────────────────────────────────────┤
//! │ JSON Metadata (variable, padded to 64-byte boundary)        │
//! ├─────────────────────────────────────────────────────────────┤
//! │ Tensor Index (sorted by name, 64-byte aligned entries)      │
//! ├─────────────────────────────────────────────────────────────┤
//! │ Tensor Data (each tensor 64-byte aligned)                   │
//! ├─────────────────────────────────────────────────────────────┤
//! │ Footer Checksum (4 bytes)                                   │
//! └─────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Example: Creating model with AprV2Writer
//!
//! ```rust,ignore
//! use whisper_apr::format::{AprV2Writer, build_whisper_metadata};
//! use whisper_apr::model::ModelConfig;
//!
//! let config = ModelConfig::tiny();
//! let meta = build_whisper_metadata(&config, "test");
//! let mut writer = AprV2Writer::new(meta);
//! writer.add_f32_tensor("encoder.conv1.weight", vec![384, 80, 3], &weights);
//! let bytes = writer.write()?;
//! ```

pub mod apr2;
pub mod apraudio;
mod compress;
pub mod export;
#[cfg(all(feature = "cli", feature = "converter"))]
pub mod gguf_loader;
pub mod parakeet_apr_io;
pub mod parakeet_convert;
pub mod parakeet_safetensors;
pub mod safetensors_loader;
pub mod validation;
pub mod whisper_metadata;

// Re-export canonical APR v2 format from aprender
pub use aprender::format::v2::{
    align_64, align_up, AprV2Flags, AprV2Header, AprV2Metadata, AprV2Reader, AprV2ReaderRef,
    AprV2Writer, TensorDType, TensorIndexEntry, ALIGNMENT, HEADER_SIZE_V2, LZ4_BLOCK_SIZE,
    MAGIC_V2, MAX_METADATA_SIZE, MAX_TENSOR_NAME_LEN, VERSION_V2,
};

pub use apr2::{
    Apr2Header, Apr2Quantization, Apr2Reader, Apr2TensorData, Apr2TensorDescriptor, Apr2Writer,
    FfnActivation, LayerType, Lfm2Config, Lfm2WasmConfig, ModelFamily, QuantConfig, APR2_VERSION,
    MAGIC_APR2,
};
pub use compress::Decompressor;
#[cfg(all(feature = "cli", feature = "converter"))]
pub use gguf_loader::{load_gguf_whisper, map_gguf_whisper_tensor_name};
#[cfg(feature = "cli")]
pub use safetensors_loader::SafeTensorsLoader;
pub use safetensors_loader::{
    map_moonshine_tensor_name, map_tensor_name, ConversionStats, WeightMapping,
};
pub use validation::{
    quick_validate, validate_apr_bytes, AprValidator, TensorStats, ValidationCheck,
    ValidationReport,
};
#[cfg(any(feature = "converter", test))]
pub use whisper_metadata::{build_whisper_metadata, create_test_apr};
pub use whisper_metadata::{metadata_to_model_config, MelFilterbankData};

/// Compile-time slice-by-8 CRC32 (IEEE, reflected, polynomial `0xEDB8_8320`) lookup tables.
///
/// Computed entirely in `const` context (no runtime init, MSRV-safe — no
/// `LazyLock`). Slice-by-8 processes eight bytes per iteration with zero
/// `unsafe` code, speeding up `precheck_apr_bytes` over large `.apr` model
/// files while remaining bit-for-bit identical to the 1-byte table.
const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            j += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
};

/// CRC32 (IEEE) checksum for APR2 format compatibility.
///
/// Slice-by-8 table-driven implementation. Bit-for-bit identical output to
/// the textbook bitwise and 1-byte table implementations.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][(lo >> 24) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(hi >> 24) as usize];
    }
    for &byte in chunks.remainder() {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLES[0][idx];
    }
    !crc
}

/// Refuse an APR artifact before parsing. Shared by every `.apr` reader.
///
/// - A v1 (`APR1`) artifact is refused by version, naming it incompatible (#94).
/// - A CRC32 trailer that does not match the body is refused as corruption.
///   The reader does not verify the trailer itself, so this check must run.
///
/// # Errors
/// Returns `WhisperError::Format` for a v1 artifact or a checksum mismatch.
pub fn precheck_apr_bytes(data: &[u8]) -> crate::error::WhisperResult<()> {
    if data.len() >= 4 && &data[..4] == b"APR1" {
        return Err(crate::error::WhisperError::Format(
            "incompatible APR version 1 (APR1 magic): this build reads APR v2 (APR\\0); \
             re-convert the model with the current converter"
                .to_string(),
        ));
    }
    // Only a v2 header (`APR\0`) carries the trailer checked here. Anything else
    // is left to the reader, which refuses it with its own magic error.
    if data.len() >= 8 && &data[..4] == b"APR\0" {
        let (body, trailer) = data.split_at(data.len() - 4);
        let stored = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let computed = crc32(body);
        if stored != computed {
            return Err(crate::error::WhisperError::Format(format!(
                "checksum mismatch: stored {stored:#010x}, computed {computed:#010x}; file is corrupt"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod precheck_tests;

#[cfg(test)]
mod crc32_tests;
