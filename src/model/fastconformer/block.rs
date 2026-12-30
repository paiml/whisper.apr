//! FastConformer Macaron block (`0.5 FFN -> MHSA -> Depthwise Conv -> 0.5 FFN -> LayerNorm`).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use super::conv_subsampling::{init_weights, LinearLayer};
use super::{exp_f32, sigmoid, silu, sqrt_f32, FastConformerConfig, NormParams};

#[derive(Debug, Clone)]
struct FeedForward(NormParams, LinearLayer, LinearLayer);

impl FeedForward {
    fn new(dim: usize, d_ff: usize, seed: u64) -> Self {
        Self(
            NormParams::new(dim),
            LinearLayer::new(dim, d_ff, seed),
            LinearLayer::new(d_ff, dim, seed.wrapping_add(13)),
        )
    }

    fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut hidden = self.1.apply(&self.0.apply(input));
        for val in &mut hidden {
            *val = silu(*val);
        }
        self.2.apply(&hidden)
    }
}

#[derive(Debug, Clone)]
struct SelfAttention(NormParams, [LinearLayer; 4], usize);

impl SelfAttention {
    fn new(dim: usize, n_heads: usize, seed: u64) -> Self {
        let proj = [0, 23, 47, 71].map(|off| LinearLayer::new(dim, dim, seed.wrapping_add(off)));
        Self(NormParams::new(dim), proj, n_heads)
    }

    fn forward(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let normed = self.0.apply(input);
        let qkv = [0, 1, 2].map(|idx| self.1[idx].apply(&normed));
        let head_dim = dim / self.2;
        let mut context = vec![0.0_f32; n_frames * dim];
        let mut scores = vec![0.0_f32; n_frames];
        for head_idx in 0..self.2 {
            let offset = head_idx * head_dim;
            for q_idx in 0..n_frames {
                attend_query(
                    &qkv,
                    &mut context,
                    &mut scores,
                    (q_idx, offset, dim, head_dim),
                );
            }
        }
        self.1[3].apply(&context)
    }
}

fn attend_query(
    qkv: &[Vec<f32>; 3],
    context: &mut [f32],
    scores: &mut [f32],
    (q_idx, offset, dim, head_dim): (usize, usize, usize, usize),
) {
    let (scale, q_base) = (1.0 / sqrt_f32(head_dim as f32), q_idx * dim + offset);
    let q_seg = qkv[0].get(q_base..q_base + head_dim).unwrap_or(&[]);
    let mut max_score = f32::NEG_INFINITY;
    for (k_idx, slot) in scores.iter_mut().enumerate() {
        let k_base = k_idx * dim + offset;
        let k_seg = qkv[1].get(k_base..k_base + head_dim).unwrap_or(&[]);
        *slot = q_seg
            .iter()
            .zip(k_seg)
            .map(|(&lhs, &rhs)| lhs * rhs)
            .sum::<f32>()
            * scale;
        max_score = max_score.max(*slot);
    }
    let mut sum_exp = 0.0_f32;
    for slot in scores.iter_mut() {
        *slot = exp_f32(*slot - max_score);
        sum_exp += *slot;
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    for (k_idx, &w_raw) in scores.iter().enumerate() {
        let (prob, v_base) = (w_raw * inv_sum, k_idx * dim + offset);
        let dst = context
            .get_mut(q_base..q_base + head_dim)
            .unwrap_or(&mut []);
        let src = qkv[2].get(v_base..v_base + head_dim).unwrap_or(&[]);
        for (acc, &val) in dst.iter_mut().zip(src) {
            *acc += prob * val;
        }
    }
}

#[derive(Debug, Clone)]
struct ConvModule([NormParams; 2], [LinearLayer; 2], Vec<f32>, Vec<f32>, usize);

impl ConvModule {
    fn new(dim: usize, kernel: usize, seed: u64) -> Self {
        let scale = 1.0 / sqrt_f32(kernel as f32);
        let norms = [NormParams::new(dim), NormParams::new(dim)];
        let pw = [
            LinearLayer::new(dim, dim * 2, seed),
            LinearLayer::new(dim, dim, seed.wrapping_add(59)),
        ];
        let dw_w = init_weights(dim * kernel, scale, seed.wrapping_add(31));
        Self(norms, pw, dw_w, vec![0.0; dim], kernel)
    }

    fn forward(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let expanded = self.1[0].apply(&self.0[0].apply(input));
        let mut gated = Vec::with_capacity(expanded.len() / 2);
        for frame in expanded.chunks_exact(dim * 2) {
            let (lhs, rhs) = frame.split_at(dim);
            gated.extend(lhs.iter().zip(rhs).map(|(&val, &gate)| val * sigmoid(gate)));
        }
        let mut normed = self.0[1].apply(&self.depthwise_conv1d(&gated, n_frames, dim));
        for val in &mut normed {
            *val = silu(*val);
        }
        self.1[1].apply(&normed)
    }

    fn depthwise_conv1d(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let (pad, kernel, mut out) = (self.4 / 2, self.4, Vec::with_capacity(input.len()));
        for frame_idx in 0..n_frames {
            for ch_idx in 0..dim {
                let mut acc = self.3.get(ch_idx).copied().unwrap_or(0.0);
                for k_idx in 0..kernel {
                    if let Some(src_t) = (frame_idx + k_idx)
                        .checked_sub(pad)
                        .filter(|&pos| pos < n_frames)
                    {
                        let sample = input.get(src_t * dim + ch_idx).copied().unwrap_or(0.0);
                        acc += sample * self.2.get(ch_idx * kernel + k_idx).copied().unwrap_or(0.0);
                    }
                }
                out.push(acc);
            }
        }
        out
    }
}

/// Single FastConformer Macaron encoder block.
#[derive(Debug, Clone)]
pub struct FastConformerBlock {
    d_model: usize,
    ffn: [FeedForward; 2],
    attn: SelfAttention,
    conv: ConvModule,
    final_norm: NormParams,
}

impl FastConformerBlock {
    /// Build a [`FastConformerBlock`] (`# Errors`: returns an error if `config` is invalid).
    pub fn new(config: FastConformerConfig, seed: u64) -> Result<Self, &'static str> {
        config.validate()?;
        let (dim, base) = (config.d_model, seed.wrapping_mul(1009));
        let ffn =
            [1, 301].map(|off| FeedForward::new(dim, dim * config.ff_mult, base.wrapping_add(off)));
        Ok(Self {
            d_model: dim,
            ffn,
            attn: SelfAttention::new(dim, config.n_heads, base.wrapping_add(101)),
            conv: ConvModule::new(dim, config.conv_kernel, base.wrapping_add(201)),
            final_norm: NormParams::new(dim),
        })
    }

    /// Run one Macaron block over `[n_frames, d_model]` (`# Errors`: mismatched length/zero frames).
    pub fn forward(&self, input: &[f32], n_frames: usize) -> Result<Vec<f32>, &'static str> {
        let dim = self.d_model;
        if n_frames == 0 || input.len() != n_frames * dim {
            return Err("block input length must match n_frames * d_model");
        }
        let mut hidden = Vec::from(input);
        let ffn0_out = self.ffn[0].forward(&hidden);
        add_scaled(&mut hidden, &ffn0_out, 0.5);
        let attn_out = self.attn.forward(&hidden, n_frames, dim);
        add_scaled(&mut hidden, &attn_out, 1.0);
        let conv_out = self.conv.forward(&hidden, n_frames, dim);
        add_scaled(&mut hidden, &conv_out, 1.0);
        let ffn1_out = self.ffn[1].forward(&hidden);
        add_scaled(&mut hidden, &ffn1_out, 0.5);
        Ok(self.final_norm.apply(&hidden))
    }
}

fn add_scaled(dst: &mut [f32], delta: &[f32], scale: f32) {
    for (acc, &addend) in dst.iter_mut().zip(delta) {
        *acc += scale * addend;
    }
}
