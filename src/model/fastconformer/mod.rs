//! FastConformer acoustic encoder with 8x convolutional subsampling (`WAPR-TDT-001`).

pub mod block;
pub mod conv_subsampling;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod weights;

pub use block::FastConformerBlock;
pub use conv_subsampling::ConvSubsampling8x;
pub use weights::{
    BatchNorm1dWeights, Conv2dStageWeights, ConvModuleWeights, ConvSubsamplingWeights,
    DwSepConv2dWeights, FastConformerBlockWeights, FastConformerEncoderWeights, FeedForwardWeights,
    LayerNormWeights, LinearWeights, SelfAttentionWeights,
};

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

    /// Validate architectural invariants (`# Errors`: invalid dims, overflow, even kernel, or factor != 8).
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
        let d_ff = self
            .d_model
            .checked_mul(self.ff_mult)
            .ok_or("d_model * ff_mult overflow")?;
        self.d_model
            .checked_mul(2)
            .and_then(|d2| d2.checked_mul(self.d_model))
            .and_then(|_| self.d_model.checked_mul(self.conv_kernel))
            .and_then(|_| self.d_model.checked_mul(self.d_model))
            .and_then(|_| self.d_model.checked_mul(d_ff))
            .ok_or("fastconformer weight dimension overflow")?;
        let conv_ch = self.d_model.min(256);
        self.n_mels
            .div_ceil(8)
            .checked_mul(conv_ch)
            .and_then(|proj_in| proj_in.checked_mul(self.d_model))
            .ok_or("subsampling projection dimension overflow")?;
        Ok(())
    }
}

/// FastConformer acoustic encoder (`ConvSubsampling8x` + stacked blocks + optional final `LayerNorm`).
#[derive(Debug, Clone)]
pub struct FastConformerEncoder {
    config: FastConformerConfig,
    subsampling: ConvSubsampling8x,
    layers: Vec<FastConformerBlock>,
    final_norm: Option<NormParams>,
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
            final_norm: Some(NormParams::new(config.d_model)),
        })
    }

    /// Build a [`FastConformerEncoder`] from validated trained weights.
    ///
    /// # Errors
    /// Returns an error if `config`, layer count, or any weight tensor is invalid.
    pub fn from_weights(
        config: FastConformerConfig,
        weights: FastConformerEncoderWeights,
    ) -> Result<Self, &'static str> {
        Self::from_weights_with_final_norm(config, weights, true)
    }

    /// Build a [`FastConformerEncoder`] from validated trained weights, optionally
    /// omitting the post-stack `final_norm` (HuggingFace `ParakeetForTDT` applies
    /// per-layer `norm_out` with no extra final encoder norm).
    ///
    /// # Errors
    /// Returns an error if `config`, layer count, or any weight tensor is invalid.
    pub fn from_weights_with_final_norm(
        config: FastConformerConfig,
        weights: FastConformerEncoderWeights,
        apply_final_norm: bool,
    ) -> Result<Self, &'static str> {
        config.validate()?;
        if weights.layers.len() != config.n_layers {
            return Err("encoder layer weight count mismatch");
        }
        let subsampling =
            ConvSubsampling8x::from_weights(config.n_mels, config.d_model, weights.subsampling)?;
        let layers = weights
            .layers
            .into_iter()
            .map(|layer_w| FastConformerBlock::from_weights(config, layer_w))
            .collect::<Result<Vec<_>, _>>()?;
        let final_norm = if apply_final_norm {
            Some(NormParams::from_weights(
                weights.final_norm,
                config.d_model,
            )?)
        } else {
            None
        };
        Ok(Self {
            config,
            subsampling,
            layers,
            final_norm,
        })
    }

    /// Return the encoder configuration.
    #[must_use]
    pub const fn config(&self) -> FastConformerConfig {
        self.config
    }

    /// Total FP16 weight bytes and largest single projection size (in bytes) uploaded
    /// to GPU for this encoder's linear layers.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn fp16_weight_bytes_and_max(&self) -> (u64, u64) {
        let (mut total, mut max_layer) = self.subsampling.fp16_weight_bytes_and_max();
        for layer in &self.layers {
            let (lt, lm) = layer.fp16_weight_bytes_and_max();
            total = total.saturating_add(lt);
            max_layer = max_layer.max(lm);
        }
        (total, max_layer)
    }

    #[cfg(feature = "cuda")]
    pub(crate) const fn subsampling(&self) -> &ConvSubsampling8x {
        &self.subsampling
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn layers(&self) -> &[FastConformerBlock] {
        &self.layers
    }

    #[cfg(feature = "cuda")]
    pub(crate) const fn final_norm(&self) -> Option<&NormParams> {
        self.final_norm.as_ref()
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
        let rel_pos = block::rel_pos_sinusoidal(out_frames, self.config.d_model);
        for layer in &self.layers {
            hidden = layer.forward_with_rel_pos(&hidden, out_frames, &rel_pos)?;
        }
        let out = match &self.final_norm {
            Some(norm) => norm.apply(&hidden),
            None => hidden,
        };
        if !out.iter().all(|val| val.is_finite()) {
            return Err("non-finite encoder output");
        }
        Ok((out, out_frames))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct NormParams(Vec<f32>, Vec<f32>);

impl NormParams {
    pub(crate) fn new(dim: usize) -> Self {
        Self(vec![1.0; dim], vec![0.0; dim])
    }

    pub(crate) fn from_weights(
        weights: LayerNormWeights,
        dim: usize,
    ) -> Result<Self, &'static str> {
        weights.validate(dim)?;
        Ok(Self(weights.weight, weights.bias))
    }

    pub(crate) fn apply(&self, input: &[f32]) -> Vec<f32> {
        let dim = self.0.len();
        let inv_dim = 1.0 / (dim as f32);
        let mut out = vec![0.0_f32; input.len()];
        #[cfg(feature = "parallel")]
        if input.len() >= dim.saturating_mul(16) {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(dim)
                .zip(input.par_chunks_exact(dim))
                .for_each(|(dst, frame)| self.apply_frame(frame, dst, inv_dim));
            return out;
        }
        for (dst, frame) in out.chunks_exact_mut(dim).zip(input.chunks_exact(dim)) {
            self.apply_frame(frame, dst, inv_dim);
        }
        out
    }

    fn apply_frame(&self, frame: &[f32], dst: &mut [f32], inv_dim: f32) {
        let mean = frame.iter().copied().sum::<f32>() * inv_dim;
        let var = frame.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_dim;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        for ((out_val, &val), (&wgt, &bia)) in
            dst.iter_mut().zip(frame).zip(self.0.iter().zip(&self.1))
        {
            *out_val = (val - mean) * inv_std * wgt + bia;
        }
    }
}

pub(crate) fn sigmoid(val: f32) -> f32 {
    1.0 / (1.0 + (-val.clamp(-60.0, 60.0)).exp())
}

pub(crate) fn silu(val: f32) -> f32 {
    val * sigmoid(val)
}

#[cfg(test)]
mod tests;
