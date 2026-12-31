//! Grouped Query Attention (GQA) Implementation
//!
//! GQA is a memory-efficient attention variant where multiple query heads
//! share key-value heads. LFM2 uses 32 query heads with 8 KV heads (4:1 ratio).
//!
//! # Memory Savings
//!
//! With GQA ratio of 4:
//! - KV cache reduced by 4x compared to Multi-Head Attention
//! - Enables longer context windows in constrained memory (WASM)
//!
//! # References
//!
//! - "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
//!   https://arxiv.org/abs/2305.13245

use crate::error::{WhisperError, WhisperResult};

/// Grouped Query Attention configuration
#[derive(Debug, Clone)]
pub struct GqaConfig {
    /// Hidden dimension
    pub hidden_size: usize,
    /// Number of query attention heads
    pub num_q_heads: usize,
    /// Number of key-value heads (shared across query head groups)
    pub num_kv_heads: usize,
    /// Head dimension (hidden_size / num_q_heads)
    pub head_dim: usize,
    /// Whether to use causal masking
    pub causal: bool,
    /// Dropout probability (0.0 = no dropout)
    pub dropout: f32,
    /// Pad head_dim to next multiple of this value for aligned computation.
    /// HuggingFace Moonshine uses `pad_head_dim_to_multiple_of=8` (36→40).
    /// `None` means no padding.
    pub pad_head_dim_to: Option<usize>,
}

impl GqaConfig {
    /// Create config for LFM2-2.6B
    #[must_use]
    pub fn lfm2_2_6b() -> Self {
        Self {
            hidden_size: 2048,
            num_q_heads: 32,
            num_kv_heads: 8,
            head_dim: 64, // 2048 / 32
            causal: true,
            dropout: 0.0,
            pad_head_dim_to: None,
        }
    }

    /// GQA ratio (query heads per KV head)
    #[must_use]
    pub const fn gqa_ratio(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }

    /// Head dimension after padding (rounds up to next multiple of `pad_head_dim_to`)
    #[must_use]
    pub fn padded_head_dim(&self) -> usize {
        match self.pad_head_dim_to {
            Some(multiple) if multiple > 0 => self.head_dim.div_ceil(multiple) * multiple,
            _ => self.head_dim,
        }
    }

    /// Validate configuration
    ///
    /// # Errors
    /// Returns error if configuration is invalid
    pub fn validate(&self) -> WhisperResult<()> {
        if self.num_q_heads % self.num_kv_heads != 0 {
            return Err(WhisperError::Model(format!(
                "num_q_heads ({}) must be divisible by num_kv_heads ({})",
                self.num_q_heads, self.num_kv_heads
            )));
        }
        if self.hidden_size % self.num_q_heads != 0 {
            return Err(WhisperError::Model(format!(
                "hidden_size ({}) must be divisible by num_q_heads ({})",
                self.hidden_size, self.num_q_heads
            )));
        }
        if self.head_dim != self.hidden_size / self.num_q_heads {
            return Err(WhisperError::Model(format!(
                "head_dim ({}) != hidden_size / num_q_heads ({})",
                self.head_dim,
                self.hidden_size / self.num_q_heads
            )));
        }
        Ok(())
    }
}

/// Grouped Query Attention layer
///
/// Implements efficient attention where multiple query heads share KV heads.
#[derive(Debug, Clone)]
pub struct GroupedQueryAttention {
    /// Configuration
    pub config: GqaConfig,
    /// Query projection weights [hidden_size, hidden_size]
    pub w_q: Vec<f32>,
    /// Key projection weights [hidden_size, kv_dim]
    pub w_k: Vec<f32>,
    /// Value projection weights [hidden_size, kv_dim]
    pub w_v: Vec<f32>,
    /// Output projection weights [hidden_size, hidden_size]
    pub w_o: Vec<f32>,
    /// Query bias (optional)
    pub b_q: Option<Vec<f32>>,
    /// Key bias (optional)
    pub b_k: Option<Vec<f32>>,
    /// Value bias (optional)
    pub b_v: Option<Vec<f32>>,
    /// Output bias (optional)
    pub b_o: Option<Vec<f32>>,
}

impl GroupedQueryAttention {
    /// Create new GQA layer with given config
    ///
    /// # Errors
    /// Returns error if config is invalid
    pub fn new(config: GqaConfig) -> WhisperResult<Self> {
        config.validate()?;

        let hidden_size = config.hidden_size;
        let kv_dim = config.num_kv_heads * config.head_dim;

        Ok(Self {
            config,
            w_q: vec![0.0; hidden_size * hidden_size],
            w_k: vec![0.0; hidden_size * kv_dim],
            w_v: vec![0.0; hidden_size * kv_dim],
            w_o: vec![0.0; hidden_size * hidden_size],
            b_q: None,
            b_k: None,
            b_v: None,
            b_o: None,
        })
    }

    /// KV dimension (num_kv_heads * head_dim)
    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.config.num_kv_heads * self.config.head_dim
    }

    /// Forward pass through GQA
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [seq_len, hidden_size]
    /// * `seq_len` - Sequence length
    /// * `position_ids` - Position IDs for RoPE (optional)
    /// * `kv_cache` - Optional KV cache for incremental decoding
    /// * `rope` - Optional RoPE embedding for position encoding
    ///
    /// # Returns
    /// Output tensor [seq_len, hidden_size]
    fn project(
        input: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        seq_len: usize,
        in_features: usize,
        out_features: usize,
    ) -> Vec<f32> {
        if cfg!(feature = "simd") {
            crate::simd::matmul_raw(input, weight, bias, seq_len, in_features, out_features)
        } else {
            let mut output = vec![0.0f32; seq_len * out_features];
            for i in 0..seq_len {
                for j in 0..out_features {
                    let mut sum = 0.0f32;
                    for k in 0..in_features {
                        sum += input[i * in_features + k] * weight[j * in_features + k];
                    }
                    if let Some(b) = bias {
                        sum += b[j];
                    }
                    output[i * out_features + j] = sum;
                }
            }
            output
        }
    }

    /// Project input through Q weights.
    fn q_proj(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        Self::project(
            input,
            &self.w_q,
            self.b_q.as_deref(),
            seq_len,
            self.config.hidden_size,
            self.config.hidden_size,
        )
    }

    /// Project input through K weights.
    fn k_proj(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        Self::project(
            input,
            &self.w_k,
            self.b_k.as_deref(),
            seq_len,
            self.config.hidden_size,
            self.kv_dim(),
        )
    }

    /// Project input through V weights.
    fn v_proj(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        Self::project(
            input,
            &self.w_v,
            self.b_v.as_deref(),
            seq_len,
            self.config.hidden_size,
            self.kv_dim(),
        )
    }

    /// Project input through output weights.
    fn out_proj(&self, input: &[f32], seq_len: usize) -> Vec<f32> {
        Self::project(
            input,
            &self.w_o,
            self.b_o.as_deref(),
            seq_len,
            self.config.hidden_size,
            self.config.hidden_size,
        )
    }

    /// Project Q/K/V from inputs, applying head padding if needed.
    ///
    /// Q is projected from `q_input`, K/V from `kv_input` (same for self-attn, different for cross-attn).
    /// Returns `(Q, K, V, q_stride, kv_padded_dim)`.
    fn project_and_pad_qkv(
        &self,
        q_input: &[f32],
        kv_input: &[f32],
        q_seq_len: usize,
        kv_seq_len: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize) {
        let kv_dim = self.kv_dim();
        let head_dim = self.config.head_dim;
        let padded_hd = self.config.padded_head_dim();
        let num_q_heads = self.config.num_q_heads;
        let hidden_size = self.config.hidden_size;

        let q_raw = self.q_proj(q_input, q_seq_len);
        let k_raw = self.k_proj(kv_input, kv_seq_len);
        let v_raw = self.v_proj(kv_input, kv_seq_len);

        if padded_hd == head_dim {
            (q_raw, k_raw, v_raw, hidden_size, kv_dim)
        } else {
            let q = Self::pad_heads(&q_raw, q_seq_len, num_q_heads, head_dim, padded_hd);
            let k = Self::pad_heads(
                &k_raw,
                kv_seq_len,
                self.config.num_kv_heads,
                head_dim,
                padded_hd,
            );
            let v = Self::pad_heads(
                &v_raw,
                kv_seq_len,
                self.config.num_kv_heads,
                head_dim,
                padded_hd,
            );
            (
                q,
                k,
                v,
                num_q_heads * padded_hd,
                self.config.num_kv_heads * padded_hd,
            )
        }
    }

    /// Strip head padding from attention output and apply output projection.
    fn unpad_and_out_proj(&self, attn_output: Vec<f32>, seq_len: usize) -> Vec<f32> {
        let head_dim = self.config.head_dim;
        let padded_hd = self.config.padded_head_dim();
        let input = if padded_hd == head_dim {
            attn_output
        } else {
            Self::unpad_heads(
                &attn_output,
                seq_len,
                self.config.num_q_heads,
                head_dim,
                padded_hd,
            )
        };
        self.out_proj(&input, seq_len)
    }

    /// Zero-pad each head's dimension from `head_dim` to `padded_hd`
    ///
    /// Input layout: `[seq_len, num_heads * head_dim]` (contiguous)
    /// Output layout: `[seq_len, num_heads * padded_hd]` (zero-filled gaps)
    fn pad_heads(
        data: &[f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        padded_hd: usize,
    ) -> Vec<f32> {
        let in_stride = num_heads * head_dim;
        let out_stride = num_heads * padded_hd;
        let mut out = vec![0.0_f32; seq_len * out_stride];
        for s in 0..seq_len {
            for h in 0..num_heads {
                let src = s * in_stride + h * head_dim;
                let dst = s * out_stride + h * padded_hd;
                out[dst..dst + head_dim].copy_from_slice(&data[src..src + head_dim]);
                // dst + head_dim .. dst + padded_hd remains zero
            }
        }
        out
    }

    /// Strip padding from each head's dimension back to `head_dim`
    ///
    /// Input layout: `[seq_len, num_heads * padded_hd]`
    /// Output layout: `[seq_len, num_heads * head_dim]`
    fn unpad_heads(
        data: &[f32],
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        padded_hd: usize,
    ) -> Vec<f32> {
        let in_stride = num_heads * padded_hd;
        let out_stride = num_heads * head_dim;
        let mut out = vec![0.0_f32; seq_len * out_stride];
        for s in 0..seq_len {
            for h in 0..num_heads {
                let src = s * in_stride + h * padded_hd;
                let dst = s * out_stride + h * head_dim;
                out[dst..dst + head_dim].copy_from_slice(&data[src..src + head_dim]);
            }
        }
        out
    }
}

mod attention;
mod kv_cache;
pub use kv_cache::KvCache;

#[cfg(test)]
mod tests;
