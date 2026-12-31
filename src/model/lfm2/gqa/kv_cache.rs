//! KV cache and single-token cached attention for GQA.

use super::super::rope::RotaryEmbedding;
use super::GroupedQueryAttention;
use crate::error::{WhisperError, WhisperResult};

impl GroupedQueryAttention {
    /// Project a single position to Q, K, V with optional RoPE (incremental decoding)
    ///
    /// For self-attention: applies RoPE to Q and K at the given position offset.
    /// For cross-attention: call with `rope = None`.
    ///
    /// # Arguments
    /// * `hidden` - Single hidden state `[hidden_size]`
    /// * `rope` - Optional RoPE embedding (for self-attention)
    /// * `position` - Position offset for RoPE
    ///
    /// # Returns
    /// `(Q, K, V)` where Q is `[num_q_heads * head_dim]`, K and V are `[kv_dim]`
    ///
    /// # Errors
    /// Returns error if dimensions are invalid or position exceeds RoPE max
    pub fn project_qkv_single(
        &self,
        hidden: &[f32],
        rope: Option<&RotaryEmbedding>,
        position: usize,
    ) -> WhisperResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hidden_size = self.config.hidden_size;

        if hidden.len() != hidden_size {
            return Err(WhisperError::Model(format!(
                "hidden length {} != hidden_size {}",
                hidden.len(),
                hidden_size
            )));
        }

        // Project Q, K, V and pad heads if needed
        let (mut q, mut k, v, _, _) = self.project_and_pad_qkv(hidden, hidden, 1, 1);

        // Apply RoPE if provided (self-attention path) — operates on padded dims
        if let Some(rope_emb) = rope {
            q = rope_emb.forward(&q, 1, self.config.num_q_heads, position)?;
            k = rope_emb.forward(&k, 1, self.config.num_kv_heads, position)?;
        }

        Ok((q, k, v))
    }

    /// Compute attention for a single query against cached K/V with GQA expansion
    ///
    /// Each query head maps to a KV head via `kv_head = q_head / gqa_ratio`.
    /// No causal mask needed — single Q always attends to all cached positions.
    ///
    /// # Arguments
    /// * `q` - Query vector `[num_q_heads * head_dim]` (single position)
    /// * `k_cache` - Cached keys `[cache_len * kv_dim]`
    /// * `v_cache` - Cached values `[cache_len * kv_dim]`
    /// * `cache_len` - Number of positions in cache
    ///
    /// # Returns
    /// Attention output `[hidden_size]` (concatenated head outputs)
    ///
    /// # Errors
    /// Returns error if dimensions are invalid
    pub fn attention_cached(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        cache_len: usize,
    ) -> WhisperResult<Vec<f32>> {
        let num_q_heads = self.config.num_q_heads;
        let padded_hd = self.config.padded_head_dim();

        // Use padded dimensions for Q stride and KV stride
        let q_total = num_q_heads * padded_hd;
        let kv_padded_dim = self.config.num_kv_heads * padded_hd;

        if q.len() != q_total {
            return Err(WhisperError::Model(format!(
                "q length {} != num_q_heads * padded_head_dim ({})",
                q.len(),
                q_total
            )));
        }
        if k_cache.len() != cache_len * kv_padded_dim {
            return Err(WhisperError::Model(format!(
                "k_cache length {} != cache_len * kv_padded_dim ({})",
                k_cache.len(),
                cache_len * kv_padded_dim
            )));
        }

        let mut output = vec![0.0_f32; q_total];
        if cfg!(feature = "simd") {
            self.attention_cached_simd(q, k_cache, v_cache, cache_len, &mut output);
        } else {
            self.attention_cached_scalar(q, k_cache, v_cache, cache_len, &mut output);
        }
        Ok(output)
    }

    fn attention_cached_simd(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        cache_len: usize,
        output: &mut [f32],
    ) {
        let head_dim = self.config.head_dim;
        let padded_hd = self.config.padded_head_dim();
        let gqa_ratio = self.config.gqa_ratio();
        let kv_padded_dim = self.config.num_kv_heads * padded_hd;
        let k_heads: Vec<Vec<f32>> = (0..self.config.num_kv_heads)
            .map(|h| Self::extract_head(k_cache, cache_len, kv_padded_dim, h, padded_hd))
            .collect();
        let v_heads: Vec<Vec<f32>> = (0..self.config.num_kv_heads)
            .map(|h| Self::extract_head(v_cache, cache_len, kv_padded_dim, h, padded_hd))
            .collect();
        let needs_correction = padded_hd != head_dim;
        let correction = if needs_correction {
            (padded_hd as f32 / head_dim as f32).sqrt()
        } else {
            1.0
        };

        for q_head in 0..self.config.num_q_heads {
            let kv_head = q_head / gqa_ratio;
            let q_offset = q_head * padded_hd;
            let q_slice = &q[q_offset..q_offset + padded_hd];
            let head_out = if needs_correction {
                let q_corr: Vec<f32> = q_slice.iter().map(|&val| val * correction).collect();
                crate::simd::scaled_dot_product_attention_single(
                    &q_corr,
                    &k_heads[kv_head],
                    &v_heads[kv_head],
                    padded_hd,
                    None,
                )
            } else {
                crate::simd::scaled_dot_product_attention_single(
                    q_slice,
                    &k_heads[kv_head],
                    &v_heads[kv_head],
                    padded_hd,
                    None,
                )
            };
            output[q_offset..q_offset + padded_hd].copy_from_slice(&head_out);
        }
    }

    fn attention_cached_scalar(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        cache_len: usize,
        output: &mut [f32],
    ) {
        let padded_hd = self.config.padded_head_dim();
        let gqa_ratio = self.config.gqa_ratio();
        let kv_padded_dim = self.config.num_kv_heads * padded_hd;
        let scale = 1.0 / (self.config.head_dim as f32).sqrt();
        for q_head in 0..self.config.num_q_heads {
            let kv_head = q_head / gqa_ratio;
            let off = q_head * padded_hd;
            Self::scalar_head_step(
                &q[off..off + padded_hd],
                k_cache,
                v_cache,
                &mut output[off..off + padded_hd],
                cache_len,
                kv_padded_dim,
                kv_head,
                padded_hd,
                scale,
                None,
            );
        }
    }

    /// Apply output projection W_o to attention output
    ///
    /// If head_dim padding is active, unpads before projecting.
    ///
    /// # Arguments
    /// * `attn_out` - Concatenated head output `[num_q_heads * padded_head_dim]`
    ///
    /// # Returns
    /// Projected output `[hidden_size]`
    pub fn output_projection(&self, attn_out: &[f32]) -> Vec<f32> {
        self.unpad_and_out_proj(attn_out.to_vec(), 1)
    }

    /// Project encoder output to K, V for cross-attention caching
    ///
    /// Called once per encoder output to populate cross-attention cache.
    /// If head_dim padding is active, returns padded K/V.
    ///
    /// # Arguments
    /// * `encoder_out` - Encoder hidden states `[enc_seq_len * hidden_size]`
    /// * `enc_seq_len` - Encoder sequence length
    ///
    /// # Returns
    /// `(K, V)` both `[enc_seq_len * padded_kv_dim]`
    pub fn project_kv(&self, encoder_out: &[f32], enc_seq_len: usize) -> (Vec<f32>, Vec<f32>) {
        let (_, k, v, _, _) =
            self.project_and_pad_qkv(encoder_out, encoder_out, enc_seq_len, enc_seq_len);
        (k, v)
    }

    /// Project decoder hidden state to Q only (for cross-attention)
    ///
    /// If head_dim padding is active, returns padded Q.
    ///
    /// # Arguments
    /// * `hidden` - Single decoder hidden state `[hidden_size]`
    ///
    /// # Returns
    /// Query vector `[num_q_heads * padded_head_dim]`
    pub fn project_q(&self, hidden: &[f32]) -> Vec<f32> {
        let (q, _, _, _, _) = self.project_and_pad_qkv(hidden, hidden, 1, 1);
        q
    }
}

/// KV Cache for incremental decoding
#[derive(Debug, Clone)]
pub struct KvCache {
    /// Cached key states [cache_len, num_kv_heads, head_dim]
    pub k_cache: Vec<f32>,
    /// Cached value states [cache_len, num_kv_heads, head_dim]
    pub v_cache: Vec<f32>,
    /// Current cache length
    pub cache_len: usize,
    /// Maximum cache length
    pub max_len: usize,
    /// Number of KV heads
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
}

impl KvCache {
    /// Create new KV cache
    #[must_use]
    pub fn new(max_len: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let size = max_len * num_kv_heads * head_dim;
        Self {
            k_cache: vec![0.0; size],
            v_cache: vec![0.0; size],
            cache_len: 0,
            max_len,
            num_kv_heads,
            head_dim,
        }
    }

    /// Append new KV states to cache
    ///
    /// # Errors
    /// Returns error if cache is full
    pub fn append(&mut self, k: &[f32], v: &[f32], new_len: usize) -> WhisperResult<()> {
        if self.cache_len + new_len > self.max_len {
            return Err(WhisperError::Model(format!(
                "KV cache overflow: {} + {} > {}",
                self.cache_len, new_len, self.max_len
            )));
        }

        let kv_size = self.num_kv_heads * self.head_dim;
        let offset = self.cache_len * kv_size;

        self.k_cache[offset..offset + new_len * kv_size].copy_from_slice(k);
        self.v_cache[offset..offset + new_len * kv_size].copy_from_slice(v);
        self.cache_len += new_len;

        Ok(())
    }

    /// Reset cache to empty
    pub fn reset(&mut self) {
        self.cache_len = 0;
    }

    /// Memory usage in bytes
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        2 * self.k_cache.len() * std::mem::size_of::<f32>()
    }
}

// =============================================================================
// Tests
// =============================================================================
