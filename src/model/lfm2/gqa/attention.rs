//! GQA forward and multi-head attention kernels.

use super::super::rope::RotaryEmbedding;
use super::{GroupedQueryAttention, KvCache};
use crate::error::{WhisperError, WhisperResult};

impl GroupedQueryAttention {
    ///
    /// # Errors
    /// Returns error if dimensions are invalid
    #[allow(clippy::too_many_lines)]
    pub fn forward(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        _position_ids: Option<&[usize]>,
        _kv_cache: Option<&mut KvCache>,
    ) -> WhisperResult<Vec<f32>> {
        self.forward_with_rope(hidden_states, seq_len, None)
    }

    /// Forward pass through GQA with optional RoPE
    ///
    /// # Arguments
    /// * `hidden_states` - Input tensor [seq_len, hidden_size]
    /// * `seq_len` - Sequence length
    /// * `rope` - Optional RoPE embedding for position encoding
    ///
    /// # Returns
    /// Output tensor [seq_len, hidden_size]
    ///
    /// # Errors
    /// Returns error if dimensions are invalid
    #[allow(clippy::too_many_lines)]
    pub fn forward_with_rope(
        &self,
        hidden_states: &[f32],
        seq_len: usize,
        rope: Option<&RotaryEmbedding>,
    ) -> WhisperResult<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        let num_q_heads = self.config.num_q_heads;
        let head_dim = self.config.head_dim;
        let padded_hd = self.config.padded_head_dim();

        // Validate input shape
        if hidden_states.len() != seq_len * hidden_size {
            return Err(WhisperError::Model(format!(
                "hidden_states length {} != seq_len * hidden_size ({})",
                hidden_states.len(),
                seq_len * hidden_size
            )));
        }

        // Project Q, K, V and pad heads if needed
        let (mut q, mut k, v, q_stride, kv_padded_dim) =
            self.project_and_pad_qkv(hidden_states, hidden_states, seq_len, seq_len);

        // Apply RoPE to Q and K if provided (operates on padded dim)
        if let Some(rope_emb) = rope {
            q = rope_emb.forward(&q, seq_len, num_q_heads, 0)?;
            k = rope_emb.forward(&k, seq_len, self.config.num_kv_heads, 0)?;
        }

        // Compute attention using shared GQA attention helper
        let attn_output = self.compute_gqa_attention(
            &q,
            &k,
            &v,
            seq_len,
            seq_len,
            q_stride,
            kv_padded_dim,
            padded_hd,
            head_dim,
            self.config.causal,
        );

        // Unpad and output projection
        Ok(self.unpad_and_out_proj(attn_output, seq_len))
    }

    /// Cross-attention forward pass (WAPR-MOONSHINE-003)
    ///
    /// Q is projected from decoder hidden states, K/V from encoder output.
    /// No causal masking. No RoPE (cross-attention spans different position spaces).
    ///
    /// # Arguments
    /// * `decoder_hidden` - Decoder hidden states [dec_seq_len, hidden_size]
    /// * `encoder_output` - Encoder output [enc_seq_len, hidden_size]
    /// * `dec_seq_len` - Decoder sequence length
    /// * `enc_seq_len` - Encoder sequence length
    ///
    /// # Returns
    /// Output tensor [dec_seq_len, hidden_size]
    ///
    /// # Errors
    /// Returns error if dimensions are invalid
    pub fn forward_cross_attention(
        &self,
        decoder_hidden: &[f32],
        encoder_output: &[f32],
        dec_seq_len: usize,
        enc_seq_len: usize,
    ) -> WhisperResult<Vec<f32>> {
        let hidden_size = self.config.hidden_size;
        let head_dim = self.config.head_dim;
        let padded_hd = self.config.padded_head_dim();

        // Validate input shapes
        if decoder_hidden.len() != dec_seq_len * hidden_size {
            return Err(WhisperError::Model(format!(
                "decoder_hidden length {} != dec_seq_len * hidden_size ({})",
                decoder_hidden.len(),
                dec_seq_len * hidden_size
            )));
        }
        if encoder_output.len() != enc_seq_len * hidden_size {
            return Err(WhisperError::Model(format!(
                "encoder_output length {} != enc_seq_len * hidden_size ({})",
                encoder_output.len(),
                enc_seq_len * hidden_size
            )));
        }

        // Q from decoder, K/V from encoder (with head padding if needed)
        let (q, k, v, q_stride, kv_padded_dim) =
            self.project_and_pad_qkv(decoder_hidden, encoder_output, dec_seq_len, enc_seq_len);

        // Compute attention using shared GQA attention helper (no causal mask)
        let attn_output = self.compute_gqa_attention(
            &q,
            &k,
            &v,
            dec_seq_len,
            enc_seq_len,
            q_stride,
            kv_padded_dim,
            padded_hd,
            head_dim,
            false,
        );

        // Unpad and output projection
        Ok(self.unpad_and_out_proj(attn_output, dec_seq_len))
    }

    /// Unified linear projection: dispatches to SIMD matmul or scalar fallback.
    /// and cross-attention (q_seq_len != kv_seq_len, no causal mask).
    /// Routes through SIMD SDPA when the `simd` feature is enabled, otherwise
    /// falls back to a scalar per-head per-position loop.
    #[allow(clippy::too_many_arguments)]
    fn compute_gqa_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_seq_len: usize,
        kv_seq_len: usize,
        q_stride: usize,
        kv_padded_dim: usize,
        padded_hd: usize,
        head_dim: usize,
        causal: bool,
    ) -> Vec<f32> {
        let num_q_heads = self.config.num_q_heads;
        let gqa_ratio = self.config.gqa_ratio();
        let mut attn_output = vec![0.0f32; q_seq_len * q_stride];

        if cfg!(feature = "simd") {
            self.attention_simd(
                q,
                k,
                v,
                &mut attn_output,
                q_seq_len,
                kv_seq_len,
                q_stride,
                kv_padded_dim,
                padded_hd,
                head_dim,
                num_q_heads,
                gqa_ratio,
                causal,
            );
        } else {
            Self::attention_scalar(
                q,
                k,
                v,
                &mut attn_output,
                q_seq_len,
                kv_seq_len,
                q_stride,
                kv_padded_dim,
                padded_hd,
                head_dim,
                num_q_heads,
                gqa_ratio,
                causal,
            );
        }

        attn_output
    }

    /// SIMD attention path: per-head scaled dot-product attention via trueno
    #[allow(clippy::too_many_arguments)]
    fn attention_simd(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        attn_output: &mut [f32],
        q_seq_len: usize,
        kv_seq_len: usize,
        q_stride: usize,
        kv_padded_dim: usize,
        padded_hd: usize,
        head_dim: usize,
        num_q_heads: usize,
        gqa_ratio: usize,
        causal: bool,
    ) {
        let mask = if causal {
            Some(Self::build_causal_mask(q_seq_len))
        } else {
            None
        };

        // Pre-extract K/V per KV head (shared across Q heads in same group)
        let k_heads: Vec<Vec<f32>> = (0..self.config.num_kv_heads)
            .map(|kv_head| Self::extract_head(k, kv_seq_len, kv_padded_dim, kv_head, padded_hd))
            .collect();
        let v_heads: Vec<Vec<f32>> = (0..self.config.num_kv_heads)
            .map(|kv_head| Self::extract_head(v, kv_seq_len, kv_padded_dim, kv_head, padded_hd))
            .collect();

        for q_head in 0..num_q_heads {
            let kv_head = q_head / gqa_ratio;
            let mut q_head_data = Self::extract_head(q, q_seq_len, q_stride, q_head, padded_hd);

            // Correct scaling: SDPA uses 1/sqrt(padded_hd) but we need 1/sqrt(head_dim)
            if padded_hd != head_dim {
                let correction = (padded_hd as f32 / head_dim as f32).sqrt();
                for val in &mut q_head_data {
                    *val *= correction;
                }
            }

            let head_out = crate::simd::scaled_dot_product_attention(
                &q_head_data,
                &k_heads[kv_head],
                &v_heads[kv_head],
                q_seq_len,
                padded_hd,
                mask.as_deref(),
            );

            Self::insert_head(
                attn_output,
                &head_out,
                q_seq_len,
                q_stride,
                q_head,
                padded_hd,
            );
        }
    }

    /// Compute softmax weights and accumulate weighted V rows for one query head/position.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scalar_head_step(
        q_vec: &[f32],
        k: &[f32],
        v: &[f32],
        out_slice: &mut [f32],
        kv_len: usize,
        kv_stride: usize,
        kv_head: usize,
        padded_hd: usize,
        scale: f32,
        causal_limit: Option<usize>,
    ) {
        let mut scores = Vec::with_capacity(kv_len);
        for seq_j in 0..kv_len {
            if causal_limit.is_some_and(|limit| seq_j > limit) {
                scores.push(f32::NEG_INFINITY);
                continue;
            }
            let k_off = seq_j * kv_stride + kv_head * padded_hd;
            let dot: f32 = q_vec
                .iter()
                .zip(&k[k_off..k_off + padded_hd])
                .map(|(qi, ki)| qi * ki)
                .sum();
            scores.push(dot * scale);
        }
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp_scores: Vec<f32> = scores.iter().map(|s| (s - max_score).exp()).collect();
        let sum_exp: f32 = exp_scores.iter().sum();
        let inv_n = 1.0 / kv_len as f32;
        for (seq_j, &exp_s) in exp_scores.iter().enumerate() {
            let weight = if sum_exp > 0.0 {
                exp_s / sum_exp
            } else {
                inv_n
            };
            if weight.abs() < 1e-10 {
                continue;
            }
            let v_off = seq_j * kv_stride + kv_head * padded_hd;
            for (dst, &v_val) in out_slice.iter_mut().zip(&v[v_off..v_off + padded_hd]) {
                *dst += weight * v_val;
            }
        }
    }

    /// Scalar attention fallback: per-head per-position loop
    #[allow(clippy::too_many_arguments)]
    fn attention_scalar(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        attn_output: &mut [f32],
        q_seq_len: usize,
        kv_seq_len: usize,
        q_stride: usize,
        kv_padded_dim: usize,
        padded_hd: usize,
        head_dim: usize,
        num_q_heads: usize,
        gqa_ratio: usize,
        causal: bool,
    ) {
        let scale = 1.0 / (head_dim as f32).sqrt();
        for q_head in 0..num_q_heads {
            let kv_head = q_head / gqa_ratio;
            for seq_i in 0..q_seq_len {
                let off = seq_i * q_stride + q_head * padded_hd;
                Self::scalar_head_step(
                    &q[off..off + padded_hd],
                    k,
                    v,
                    &mut attn_output[off..off + padded_hd],
                    kv_seq_len,
                    kv_padded_dim,
                    kv_head,
                    padded_hd,
                    scale,
                    causal.then_some(seq_i),
                );
            }
        }
    }

    /// Extract contiguous per-head tensor from interleaved multi-head format
    ///
    /// Input layout: `[seq_len, num_heads * head_dim]` (interleaved)
    /// Output layout: `[seq_len, head_dim]` (contiguous for one head)
    pub(super) fn extract_head(
        data: &[f32],
        seq_len: usize,
        stride: usize,
        head_idx: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(seq_len * head_dim);
        for s in 0..seq_len {
            let offset = s * stride + head_idx * head_dim;
            out.extend_from_slice(&data[offset..offset + head_dim]);
        }
        out
    }

    /// Insert per-head result back into interleaved multi-head format
    fn insert_head(
        output: &mut [f32],
        head_data: &[f32],
        seq_len: usize,
        stride: usize,
        head_idx: usize,
        head_dim: usize,
    ) {
        for s in 0..seq_len {
            let dst = s * stride + head_idx * head_dim;
            let src = s * head_dim;
            output[dst..dst + head_dim].copy_from_slice(&head_data[src..src + head_dim]);
        }
    }

    /// Build causal attention mask `[seq_len, seq_len]`
    ///
    /// `mask[i][j] = 0.0` if j <= i (attend), `NEG_INFINITY` if j > i (masked)
    fn build_causal_mask(seq_len: usize) -> Vec<f32> {
        let mut mask = vec![0.0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        mask
    }
}
