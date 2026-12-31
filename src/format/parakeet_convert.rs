//! Clean-room Parakeet-TDT (`parakeet-tdt-0.6b-v3`) to APR v2 conversion helpers.

#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};

/// Fixed group size for symmetric group-32 INT4 weight quantization.
pub const INT4_GROUP_SIZE: usize = 32;

/// Target quantization mode for Parakeet APR conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParakeetQuantMode {
    /// 32-bit IEEE floating-point weights (unquantized).
    Fp32,
    /// 16-bit IEEE floating-point weights.
    Fp16,
    /// 8-bit symmetric integer weights.
    Int8,
    /// 4-bit symmetric per-32-element group quantized weights.
    Int4Group32,
}

impl ParakeetQuantMode {
    /// Canonical string label for APR metadata.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Int4Group32 => "int4_group32",
        }
    }

    /// Nominal bit width per weight element.
    #[must_use]
    pub const fn bits_per_weight(&self) -> u8 {
        match self {
            Self::Fp32 => 32,
            Self::Fp16 => 16,
            Self::Int8 => 8,
            Self::Int4Group32 => 4,
        }
    }
}

/// Maps NVIDIA `parakeet-tdt-0.6b-v3` `.safetensors` keys into APR tensor names.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParakeetKeyMapper;

const KEY_PREFIX_MAP: [(&str, &str); 9] = [
    ("encoder.pre_encode.", "parakeet.encoder.pre_encode."),
    ("encoder.subsampling.", "parakeet.encoder.subsampling."),
    ("encoder.layers.", "parakeet.encoder.layers."),
    ("encoder_projector.", "parakeet.joint.enc_proj."),
    ("decoder.prediction.", "parakeet.predictor."),
    ("decoder.embedding.", "parakeet.predictor.embedding."),
    ("decoder.lstm.", "parakeet.predictor.lstm."),
    ("decoder.decoder_projector.", "parakeet.joint.pred_proj."),
    ("joint.", "parakeet.joint."),
];

impl ParakeetKeyMapper {
    /// Remap a Parakeet safetensors key into its canonical APR tensor key.
    pub fn map_key(src: &str) -> Result<String, &'static str> {
        if src.is_empty()
            || src.contains("..")
            || src
                .chars()
                .any(|c| c.is_whitespace() || c.is_control() || c == '/' || c == '\\')
        {
            return Err("invalid Parakeet tensor key");
        }
        let (dst, rest) = KEY_PREFIX_MAP
            .iter()
            .find_map(|(s, d)| src.strip_prefix(s).map(|r| (*d, r)))
            .ok_or("unknown Parakeet tensor key prefix")?;
        if rest.is_empty() || rest.ends_with('.') {
            return Err("tensor key suffix must not be empty or end with '.'");
        }
        Ok(format!("{dst}{rest}"))
    }
}

/// Packed symmetric per-group INT4 tensor (`[-7, 7]` stored as `u8` nibbles `q + 8`).
#[derive(Debug, Clone, PartialEq)]
pub struct PackedInt4Tensor {
    /// Logical tensor shape.
    pub shape: Vec<usize>,
    /// Number of elements per quantization scale group (32).
    pub group_size: usize,
    /// Per-group scale factors (`max_abs / 7.0`, or `0.0` for all-zero groups).
    pub scales: Vec<f32>,
    /// Packed nibble payload: 2 weights per byte (low nibble = even, high = odd).
    pub data: Vec<u8>,
}

fn checked_shape_numel(shape: &[usize]) -> Result<usize, &'static str> {
    let total = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("tensor shape product overflow")?;
    if shape.is_empty() || total == 0 {
        return Err("tensor shape must be non-empty and non-zero");
    }
    Ok(total)
}

fn quantize_nibble(value: f32, scale: f32) -> u8 {
    if scale == 0.0 || !scale.is_finite() {
        return 8;
    }
    let scaled = value / scale;
    if !scaled.is_finite() {
        return 8;
    }
    let s = scaled.clamp(-7.0, 7.0);
    let r = if s >= 0.0 { s + 0.5 } else { s - 0.5 };
    ((r as i32).clamp(-7, 7) + 8) as u8
}

/// Quantize FP32 weights into symmetric per-32-group packed INT4 (`[-7, 7]` as `q + 8`).
pub fn quantize_group32_int4(
    weights: &[f32],
    shape: Vec<usize>,
) -> Result<PackedInt4Tensor, &'static str> {
    let total = checked_shape_numel(&shape)?;
    if weights.len() != total || !weights.iter().all(|w| w.is_finite()) {
        return Err("weights must be finite and match tensor shape");
    }
    let mut scales = Vec::with_capacity(total.div_ceil(INT4_GROUP_SIZE));
    let mut data = vec![0x88u8; total.div_ceil(2)];
    for (g_idx, group) in weights.chunks(INT4_GROUP_SIZE).enumerate() {
        let mut max_abs = 0.0f32;
        for &w in group {
            let abs_w = if w < 0.0 { -w } else { w };
            if abs_w > max_abs {
                max_abs = abs_w;
            }
        }
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        scales.push(scale);
        let base = g_idx
            .checked_mul(INT4_GROUP_SIZE)
            .ok_or("INT4 group index overflow")?;
        for (offset, &w) in group.iter().enumerate() {
            let idx = base
                .checked_add(offset)
                .ok_or("INT4 element index overflow")?;
            let shift = (idx & 1) * 4;
            let nib = (quantize_nibble(w, scale) & 0x0F) << shift;
            let byte = data
                .get_mut(idx / 2)
                .ok_or("INT4 output buffer out of bounds")?;
            *byte = (*byte & !(0x0Fu8 << shift)) | nib;
        }
    }
    Ok(PackedInt4Tensor {
        shape,
        group_size: INT4_GROUP_SIZE,
        scales,
        data,
    })
}

/// Dequantize a packed per-32-group INT4 tensor back to FP32 values.
pub fn dequantize_group32_int4(tensor: &PackedInt4Tensor) -> Result<Vec<f32>, &'static str> {
    if tensor.group_size != INT4_GROUP_SIZE {
        return Err("unsupported INT4 group_size (expected 32)");
    }
    let total = checked_shape_numel(&tensor.shape)?;
    if tensor.scales.len() != total.div_ceil(INT4_GROUP_SIZE)
        || !tensor.scales.iter().all(|s| s.is_finite() && *s >= 0.0)
        || tensor.data.len() != total.div_ceil(2)
    {
        return Err("packed tensor buffers do not match shape or contain invalid scales");
    }
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let byte = *tensor
            .data
            .get(idx / 2)
            .ok_or("packed INT4 payload out of bounds")?;
        let nib = (byte >> ((idx & 1) * 4)) & 0x0F;
        if nib == 0 {
            return Err("invalid INT4 nibble value 0");
        }
        let scale = *tensor
            .scales
            .get(idx / INT4_GROUP_SIZE)
            .ok_or("packed INT4 scale index out of bounds")?;
        let val = ((i32::from(nib) - 8) as f32) * scale;
        if !val.is_finite() {
            return Err("dequantized INT4 value overflowed to non-finite");
        }
        out.push(val);
    }
    Ok(out)
}

/// APR provenance metadata for a converted Parakeet-TDT model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetAprMetadata {
    /// Model architecture identifier (e.g. `"parakeet-tdt-0.6b-v3"`).
    pub arch: String,
    /// Upstream license identifier (`"CC-BY-4.0"`).
    pub license: String,
    /// Required upstream attribution string.
    pub attribution: String,
    /// Quantization mode label.
    pub quant: String,
    /// Total number of tensors written into the APR container.
    pub num_tensors: usize,
}

/// Build validated APR provenance metadata for a converted Parakeet-TDT model.
pub fn build_parakeet_apr_metadata(
    arch: &str,
    quant: ParakeetQuantMode,
    num_tensors: usize,
) -> Result<ParakeetAprMetadata, &'static str> {
    if arch.trim().is_empty() || arch.chars().any(char::is_control) || num_tensors == 0 {
        return Err(
            "arch must be non-empty without control chars and num_tensors must be positive",
        );
    }
    Ok(ParakeetAprMetadata {
        arch: String::from(arch),
        license: String::from("CC-BY-4.0"),
        attribution: String::from("NVIDIA Parakeet-TDT-0.6B-v3 (CC-BY-4.0)"),
        quant: String::from(quant.as_str()),
        num_tensors,
    })
}

#[cfg(test)]
#[path = "parakeet_convert_tests.rs"]
mod tests;
