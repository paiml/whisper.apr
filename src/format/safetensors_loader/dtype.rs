//! Shared SafeTensors floating-point dtype decoding helpers (`F32`, `F16`, `BF16`).

#[cfg(feature = "cli")]
use crate::error::{WhisperError, WhisperResult};

/// Decode a `safetensors::tensor::TensorView` into `(shape, f32_data)`.
///
/// # Errors
/// Returns error if the tensor uses an unsupported dtype.
#[cfg(feature = "cli")]
pub(super) fn decode_tensor_view_f32(
    tensor: &safetensors::tensor::TensorView<'_>,
) -> WhisperResult<(Vec<usize>, Vec<f32>)> {
    let shape: Vec<usize> = tensor.shape().to_vec();
    let raw_data = tensor.data();

    let f32_data = match tensor.dtype() {
        safetensors::Dtype::F32 => raw_data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        safetensors::Dtype::F16 => raw_data
            .chunks_exact(2)
            .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        safetensors::Dtype::BF16 => raw_data
            .chunks_exact(2)
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        other => {
            return Err(WhisperError::Format(format!(
                "unsupported dtype: {other:?}"
            )));
        }
    };

    Ok((shape, f32_data))
}

/// Convert half-precision (f16) bits to f32 (IEEE 754).
#[inline]
pub(super) fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 1u32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e += 1;
            }
            sign | ((127 - 15 + 1 - e) << 23) | ((f & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert bfloat16 bits to f32.
#[inline]
pub(super) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
