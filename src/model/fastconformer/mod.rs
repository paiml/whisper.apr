//! FastConformer acoustic encoder with 8x convolutional subsampling (`WAPR-TDT-001`).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

pub mod block;
pub mod conv_subsampling;

pub use block::FastConformerBlock;
pub use conv_subsampling::ConvSubsampling8x;

/// Configuration for the FastConformer acoustic encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastConformerConfig {
    /// Number of input mel-spectrogram frequency bins.
    pub n_mels: usize,
    /// Hidden model dimension (`d_model`).
    pub d_model: usize,
    /// Number of stacked [`FastConformerBlock`] layers.
    pub n_layers: usize,
    /// Number of multi-head self-attention heads.
    pub n_heads: usize,
    /// Feed-forward expansion multiplier.
    pub ff_mult: usize,
    /// Depthwise 1D convolution kernel size (must be odd).
    pub conv_kernel: usize,
    /// Total temporal subsampling factor (8 for 3 stride-2 stages).
    pub subsampling_factor: usize,
}

impl FastConformerConfig {
    /// Production configuration for Parakeet-TDT 0.6B v3.
    #[must_use]
    pub const fn parakeet_tdt_06b_v3() -> Self {
        Self {
            n_mels: 128,
            d_model: 1024,
            n_layers: 24,
            n_heads: 8,
            ff_mult: 4,
            conv_kernel: 9,
            subsampling_factor: 8,
        }
    }

    /// Compact configuration for fast deterministic unit tests.
    #[must_use]
    pub const fn tiny_test() -> Self {
        Self {
            n_mels: 16,
            d_model: 16,
            n_layers: 2,
            n_heads: 2,
            ff_mult: 2,
            conv_kernel: 3,
            subsampling_factor: 8,
        }
    }

    /// Validate architectural invariants (`# Errors`: invalid dims, even kernel, or factor != 8).
    pub fn validate(&self) -> Result<(), &'static str> {
        let dims = [
            self.n_mels,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.ff_mult,
        ];
        if dims.contains(&0) {
            return Err("n_mels, d_model, n_layers, n_heads, and ff_mult must be > 0");
        }
        if self.d_model % self.n_heads != 0 {
            return Err("n_heads must divide d_model evenly");
        }
        if self.conv_kernel == 0 || self.conv_kernel % 2 == 0 || self.subsampling_factor != 8 {
            return Err("conv_kernel must be odd > 0 and subsampling_factor must be 8");
        }
        Ok(())
    }
}

/// FastConformer acoustic encoder (`ConvSubsampling8x` + stacked blocks + final `LayerNorm`).
#[derive(Debug, Clone)]
pub struct FastConformerEncoder {
    config: FastConformerConfig,
    subsampling: ConvSubsampling8x,
    layers: Vec<FastConformerBlock>,
    final_norm: NormParams,
}

impl FastConformerEncoder {
    /// Build a [`FastConformerEncoder`] (`# Errors`: returns an error if `config` is invalid).
    pub fn new(config: FastConformerConfig) -> Result<Self, &'static str> {
        config.validate()?;
        let subsampling = ConvSubsampling8x::new(config.n_mels, config.d_model)?;
        let layers = (0..config.n_layers)
            .map(|idx| FastConformerBlock::new(config, idx as u64 + 1))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            config,
            subsampling,
            layers,
            final_norm: NormParams::new(config.d_model),
        })
    }

    /// Return the encoder configuration.
    #[must_use]
    pub const fn config(&self) -> FastConformerConfig {
        self.config
    }

    /// Encode `[n_frames, n_mels]` mel frames into `(hidden, out_frames)` (`# Errors`: bad shape/NaN).
    pub fn forward(&self, mel: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize), &'static str> {
        let expected = n_frames.checked_mul(self.config.n_mels);
        if n_frames == 0 || expected != Some(mel.len()) {
            return Err("mel length must equal n_frames * n_mels with n_frames > 0");
        }
        if !mel.iter().all(|val| val.is_finite()) {
            return Err("mel input contains non-finite values");
        }
        let (mut hidden, out_frames) = self.subsampling.forward(mel, n_frames)?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, out_frames)?;
        }
        Ok((self.final_norm.apply(&hidden), out_frames))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct NormParams(Vec<f32>, Vec<f32>);

impl NormParams {
    pub(crate) fn new(dim: usize) -> Self {
        Self(vec![1.0; dim], vec![0.0; dim])
    }

    pub(crate) fn apply(&self, input: &[f32]) -> Vec<f32> {
        let (dim, mut out) = (self.0.len(), Vec::with_capacity(input.len()));
        let inv_dim = 1.0 / (dim as f32);
        for frame in input.chunks_exact(dim) {
            let mean = frame.iter().copied().sum::<f32>() * inv_dim;
            let var = frame.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_dim;
            let inv_std = 1.0 / sqrt_f32(var + 1e-5);
            let iter = frame.iter().zip(&self.0).zip(&self.1);
            out.extend(iter.map(|((&val, &wgt), &bia)| (val - mean) * inv_std * wgt + bia));
        }
        out
    }
}

pub(crate) fn sigmoid(val: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-val.clamp(-60.0, 60.0)))
}

pub(crate) fn silu(val: f32) -> f32 {
    val * sigmoid(val)
}

pub(crate) fn exp_f32(val: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        val.exp()
    }
    #[cfg(not(feature = "std"))]
    {
        let clamped = val.clamp(-88.0, 88.0);
        let scaled = clamped * core::f32::consts::LOG2_E;
        let whole = (scaled + if scaled >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let rem = clamped - (whole as f32) * core::f32::consts::LN_2;
        let poly = 1.0 + rem * (1.0 + rem * (0.5 + rem * (0.166_666_67 + rem * 0.041_666_668)));
        poly * f32::from_bits(((whole + 127).clamp(1, 254) as u32) << 23)
    }
}

pub(crate) fn sqrt_f32(val: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        val.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if val <= 0.0 {
            return 0.0;
        }
        let mut est = f32::from_bits((val.to_bits() >> 1) + 0x1FC0_0000);
        for _ in 0..5 {
            est = 0.5 * (est + val / est);
        }
        est
    }
}

#[cfg(test)]
mod tests;
