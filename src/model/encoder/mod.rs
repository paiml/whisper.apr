//! Transformer encoder
//!
//! Implements the audio encoder for both Whisper and Moonshine models.
//!
//! # Whisper Architecture
//! 1. Two 1D convolutions on mel spectrogram
//! 2. Sinusoidal positional encoding
//! 3. N transformer encoder blocks (MHA + GELU FFN)
//!
//! # Moonshine Architecture
//! 1. Learned conv stem (handled externally by `audio::ConvStem`)
//! 2. RoPE positional encoding (applied per-block, not additive)
//! 3. N transformer encoder blocks (MHA + GELU MLP FFN)

mod block;
mod conv;
mod forward;
#[cfg(feature = "realizar-inference")]
mod fused;
mod layers;
#[cfg(test)]
mod tests;

pub use block::EncoderBlock;
pub use conv::{Conv1d, ConvFrontend};
#[cfg(feature = "realizar-inference")]
pub use fused::FusedFFN;
pub use layers::{FeedForward, LayerNorm};

use super::moonshine::MoonshineEncoderBlock;
use super::{AttentionType, AudioFrontend, ModelConfig, PositionalEncoding};
use crate::model::lfm2::layer::LayerNormNoBias;
use crate::model::lfm2::rope::{RopeConfig, RotaryEmbedding};

/// Transformer encoder for audio features
///
/// Supports both Whisper (mel + sinusoidal PE + MHA + GELU) and
/// Moonshine (conv stem + RoPE + MHA + GELU MLP) architectures.
#[derive(Debug, Clone)]
pub struct Encoder {
    /// Number of layers
    n_layers: usize,
    /// Hidden state dimension
    d_model: usize,
    /// Number of attention heads
    n_heads: usize,
    /// Number of mel channels
    n_mels: usize,
    /// Convolutional frontend (Whisper only; None for Moonshine)
    conv_frontend: Option<ConvFrontend>,
    /// Whisper encoder blocks (empty for Moonshine)
    blocks: Vec<EncoderBlock>,
    /// Moonshine encoder blocks (empty for Whisper)
    moonshine_blocks: Vec<MoonshineEncoderBlock>,
    /// Rotary position embedding (Moonshine only; None for Whisper)
    rope: Option<RotaryEmbedding>,
    /// Final layer norm (Whisper — learned affine LayerNorm)
    ln_post: LayerNorm,
    /// Final layer norm (Moonshine — LayerNorm without bias)
    ln_post_rms: Option<LayerNormNoBias>,
    /// Sinusoidal positional embeddings (Whisper only; empty for Moonshine/RoPE)
    positional_embedding: Vec<f32>,
    /// Maximum sequence length (0 = variable for Moonshine)
    max_len: usize,
    /// Audio frontend type
    audio_frontend: AudioFrontend,
    /// Positional encoding type
    positional_encoding: PositionalEncoding,
}

impl Encoder {
    /// Create a new encoder from model configuration
    ///
    /// Dispatches based on `config.audio_frontend` and `config.positional_encoding`:
    /// - Whisper: creates ConvFrontend + sinusoidal PE
    /// - Moonshine: no ConvFrontend (ConvStem is external), no sinusoidal PE (RoPE per-block)
    #[must_use]
    pub fn new(config: &ModelConfig) -> Self {
        Self::new_inner(config, false)
    }

    /// Create an encoder with deferred Whisper linear weight buffers for `.apr` loading.
    #[must_use]
    pub fn new_unloaded(config: &ModelConfig) -> Self {
        Self::new_inner(config, true)
    }

    fn new_inner(config: &ModelConfig, unloaded: bool) -> Self {
        let n_layers = config.n_audio_layer as usize;
        let d_model = config.n_audio_state as usize;
        let n_heads = config.n_audio_head as usize;
        let d_ff = d_model * 4;
        let max_len = config.n_audio_ctx as usize;
        let n_mels = config.n_mels as usize;

        // Whisper: conv frontend projects mel → d_model; Moonshine: ConvStem does this externally
        let conv_frontend = match config.audio_frontend {
            AudioFrontend::MelFilterbank => Some(ConvFrontend::new(n_mels, d_model)),
            AudioFrontend::LearnedConv => None,
        };

        // Dispatch block creation based on attention type
        let (blocks, moonshine_blocks, rope) = match config.attention_type {
            AttentionType::Mha => {
                // Whisper: standard MHA + GELU blocks
                let whisper_blocks: Vec<EncoderBlock> = (0..n_layers)
                    .map(|_| {
                        if unloaded {
                            EncoderBlock::new_unloaded(d_model, n_heads, d_ff)
                        } else {
                            EncoderBlock::new(d_model, n_heads, d_ff)
                        }
                    })
                    .collect();
                (whisper_blocks, Vec::new(), None)
            }
            AttentionType::Gqa { kv_heads } => {
                let Some((moon_blocks, rope_emb)) =
                    Self::build_moonshine_blocks(n_layers, d_model, n_heads, kv_heads as usize)
                else {
                    return Self::fallback_encoder(config);
                };
                (Vec::new(), moon_blocks, Some(rope_emb))
            }
        };

        // Whisper: fixed sinusoidal PE; Moonshine: RoPE applied within each attention layer
        let positional_embedding = match config.positional_encoding {
            PositionalEncoding::Sinusoidal => Self::create_positional_embedding(max_len, d_model),
            PositionalEncoding::Rotary => Vec::new(),
        };

        // Moonshine uses LayerNorm(bias=False) for final norm; Whisper uses LayerNorm
        let ln_post_rms = if rope.is_some() {
            Some(LayerNormNoBias::new(d_model))
        } else {
            None
        };

        Self {
            n_layers,
            d_model,
            n_heads,
            n_mels,
            conv_frontend,
            blocks,
            moonshine_blocks,
            rope,
            ln_post: LayerNorm::new(d_model),
            ln_post_rms,
            positional_embedding,
            max_len,
            audio_frontend: config.audio_frontend,
            positional_encoding: config.positional_encoding,
        }
    }

    /// Build Moonshine GQA encoder blocks and partial-RoPE embedding.
    fn build_moonshine_blocks(
        n_layers: usize,
        d_model: usize,
        n_heads: usize,
        kv_heads: usize,
    ) -> Option<(Vec<MoonshineEncoderBlock>, RotaryEmbedding)> {
        let head_dim = d_model / n_heads;
        // HF Moonshine config: intermediate_size = 4 * hidden_size
        let intermediate_size = d_model * 4;
        let mut moon_blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            moon_blocks.push(
                MoonshineEncoderBlock::new(d_model, n_heads, kv_heads, intermediate_size).ok()?,
            );
        }
        // Moonshine partial_rotary_factor=0.9: rotate first 32 of 36 head dims
        let rotary_dim = (head_dim as f64 * 0.9).floor() as usize;
        let rotary_dim = rotary_dim - (rotary_dim % 2);
        // RoPE uses padded head_dim (36→40) so it accepts padded Q/K
        let padded_hd = head_dim.div_ceil(8) * 8;
        let rope_emb = RotaryEmbedding::new(RopeConfig {
            head_dim: padded_hd,
            base: 10000.0,
            max_seq_len: 2048,
            rotary_dim: Some(rotary_dim),
        })
        .ok()?;
        Some((moon_blocks, rope_emb))
    }

    /// Fallback encoder when Moonshine block creation fails (should not happen with valid config)
    fn fallback_encoder(config: &ModelConfig) -> Self {
        let d_model = config.n_audio_state as usize;
        let max_len = config.n_audio_ctx as usize;
        Self {
            n_layers: config.n_audio_layer as usize,
            d_model,
            n_heads: config.n_audio_head as usize,
            n_mels: config.n_mels as usize,
            conv_frontend: None,
            blocks: Vec::new(),
            moonshine_blocks: Vec::new(),
            rope: None,
            ln_post: LayerNorm::new(d_model),
            ln_post_rms: None,
            positional_embedding: Vec::new(),
            max_len,
            audio_frontend: config.audio_frontend,
            positional_encoding: config.positional_encoding,
        }
    }

    /// Create sinusoidal positional embeddings
    fn create_positional_embedding(max_len: usize, d_model: usize) -> Vec<f32> {
        let mut pe = vec![0.0_f32; max_len * d_model];

        for pos in 0..max_len {
            for i in 0..d_model / 2 {
                let angle = pos as f32 / 10000_f32.powf(2.0 * i as f32 / d_model as f32);
                pe[pos * d_model + 2 * i] = angle.sin();
                pe[pos * d_model + 2 * i + 1] = angle.cos();
            }
        }

        debug_assert_eq!(
            pe.len(),
            max_len * d_model,
            "positional embedding size must be max_len × d_model"
        );
        debug_assert!(
            pe.iter().all(|x| x.is_finite()),
            "all positional embedding values must be finite"
        );
        pe
    }

    /// Get number of layers
    #[must_use]
    pub const fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Get model dimension
    #[must_use]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    /// Get number of attention heads
    #[must_use]
    pub const fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Get maximum sequence length
    #[must_use]
    pub const fn max_len(&self) -> usize {
        self.max_len
    }

    /// Get positional embedding reference
    #[must_use]
    pub fn positional_embedding(&self) -> &[f32] {
        &self.positional_embedding
    }

    /// Get mutable positional embedding reference
    pub fn positional_embedding_mut(&mut self) -> &mut [f32] {
        &mut self.positional_embedding
    }

    /// Get encoder blocks reference
    #[must_use]
    pub fn blocks(&self) -> &[EncoderBlock] {
        &self.blocks
    }

    /// Get mutable encoder blocks reference
    pub fn blocks_mut(&mut self) -> &mut [EncoderBlock] {
        &mut self.blocks
    }

    /// Get layer norm reference
    #[must_use]
    pub fn ln_post(&self) -> &LayerNorm {
        &self.ln_post
    }

    /// Get mutable layer norm reference
    pub fn ln_post_mut(&mut self) -> &mut LayerNorm {
        &mut self.ln_post
    }

    /// Get number of mel channels
    #[must_use]
    pub const fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Get convolutional frontend reference (Whisper only)
    #[must_use]
    pub fn conv_frontend(&self) -> Option<&ConvFrontend> {
        self.conv_frontend.as_ref()
    }

    /// Get mutable convolutional frontend reference (Whisper only)
    pub fn conv_frontend_mut(&mut self) -> Option<&mut ConvFrontend> {
        self.conv_frontend.as_mut()
    }

    /// Get Moonshine encoder blocks reference
    #[must_use]
    pub fn moonshine_blocks(&self) -> &[MoonshineEncoderBlock] {
        &self.moonshine_blocks
    }

    /// Get mutable Moonshine encoder blocks reference
    pub fn moonshine_blocks_mut(&mut self) -> &mut [MoonshineEncoderBlock] {
        &mut self.moonshine_blocks
    }

    /// Get RoPE embedding reference (Moonshine only)
    #[must_use]
    pub fn rope(&self) -> Option<&RotaryEmbedding> {
        self.rope.as_ref()
    }

    /// Get Moonshine final layer norm reference
    #[must_use]
    pub fn ln_post_rms(&self) -> Option<&LayerNormNoBias> {
        self.ln_post_rms.as_ref()
    }

    /// Get mutable Moonshine final layer norm reference (for loading weights)
    pub fn ln_post_rms_mut(&mut self) -> Option<&mut LayerNormNoBias> {
        self.ln_post_rms.as_mut()
    }

    /// Get audio frontend type
    #[must_use]
    pub const fn audio_frontend(&self) -> AudioFrontend {
        self.audio_frontend
    }

    /// Get positional encoding type
    #[must_use]
    pub const fn positional_encoding(&self) -> PositionalEncoding {
        self.positional_encoding
    }

    /// Finalize all weights by caching transposed/pre-computed data
    pub fn finalize_weights(&mut self) {
        // Cache transposed conv frontend weights (avoid reshape+transpose per forward call)
        if let Some(ref mut frontend) = self.conv_frontend {
            frontend.finalize_weights();
        }
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            use rayon::prelude::*;
            self.blocks
                .par_iter_mut()
                .for_each(EncoderBlock::finalize_weights);
        }
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        for block in &mut self.blocks {
            block.finalize_weights();
        }
        // Moonshine blocks use MHA/MLP which don't have weight finalization;
        // no additional work needed for moonshine_blocks.
    }
}

/// Batched encoder output with padding information
#[derive(Debug, Clone)]
pub struct BatchEncoderOutput {
    /// Padded features (batch_size × max_seq_len × d_model) flattened
    pub features: Vec<f32>,
    /// Actual sequence length for each item
    pub seq_lengths: Vec<usize>,
    /// Maximum sequence length (for padding)
    pub max_seq_len: usize,
    /// Batch size
    pub batch_size: usize,
    /// Model dimension
    pub d_model: usize,
}

impl BatchEncoderOutput {
    /// Get features for a specific batch item (unpadded)
    #[must_use]
    pub fn get(&self, batch_idx: usize) -> Option<Vec<f32>> {
        if batch_idx >= self.batch_size {
            return None;
        }

        let seq_len = self.seq_lengths[batch_idx];
        let mut features = Vec::with_capacity(seq_len * self.d_model);

        for t in 0..seq_len {
            for d in 0..self.d_model {
                let idx = batch_idx * self.max_seq_len * self.d_model + t * self.d_model + d;
                features.push(self.features[idx]);
            }
        }

        Some(features)
    }

    /// Check if empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.batch_size == 0
    }

    /// Get the total number of tokens
    #[must_use]
    pub fn total_tokens(&self) -> usize {
        self.seq_lengths.iter().sum()
    }
}
