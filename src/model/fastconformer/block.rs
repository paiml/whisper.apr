//! FastConformer Macaron block (`0.5 FFN -> RelPos MHSA -> Depthwise Conv -> 0.5 FFN -> LN`).

use super::conv_subsampling::{init_weights, LinearLayer};
use super::weights::{
    check_finite, BatchNorm1dWeights, ConvModuleWeights, FastConformerBlockWeights,
    FeedForwardWeights, SelfAttentionWeights,
};
use super::{sigmoid, silu, FastConformerConfig, NormParams};

#[derive(Debug, Clone)]
struct FeedForward {
    norm: NormParams,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl FeedForward {
    fn new(dim: usize, d_ff: usize, seed: u64) -> Result<Self, &'static str> {
        Ok(Self {
            norm: NormParams::new(dim),
            up_proj: LinearLayer::new(dim, d_ff, seed)?,
            down_proj: LinearLayer::new(d_ff, dim, seed.wrapping_add(13))?,
        })
    }

    fn from_weights(
        weights: FeedForwardWeights,
        dim: usize,
        d_ff: usize,
    ) -> Result<Self, &'static str> {
        Ok(Self {
            norm: NormParams::from_weights(weights.norm, dim)?,
            up_proj: LinearLayer::from_weights(weights.up_proj, dim, d_ff)?,
            down_proj: LinearLayer::from_weights(weights.down_proj, d_ff, dim)?,
        })
    }

    fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut hidden = self.up_proj.apply(&self.norm.apply(input));
        for val in &mut hidden {
            *val = silu(*val);
        }
        self.down_proj.apply(&hidden)
    }

    #[cfg(feature = "cuda")]
    fn forward_with_linear<F>(
        &self,
        input: &[f32],
        up_idx: usize,
        down_idx: usize,
        linear_fn: &mut F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        let mut hidden = linear_fn(up_idx, &self.norm.apply(input))?;
        for val in &mut hidden {
            *val = silu(*val);
        }
        linear_fn(down_idx, &hidden)
    }
}

/// Sinusoidal Transformer-XL relative position encodings for offsets `-(n-1)..=(n-1)`.
fn rel_pos_sinusoidal(n_frames: usize, dim: usize) -> Vec<f32> {
    let total_pos = 2 * n_frames - 1;
    let mut out = vec![0.0_f32; total_pos * dim];
    let center = (n_frames - 1) as isize;
    for pos_idx in 0..total_pos {
        let rel = (pos_idx as isize - center) as f32;
        let row_base = pos_idx * dim;
        for pair in 0..dim.div_ceil(2) {
            let exponent = (2 * pair) as f32 / (dim as f32);
            let angle = rel / 10_000.0_f32.powf(exponent);
            let col = 2 * pair;
            out[row_base + col] = angle.sin();
            if col + 1 < dim {
                out[row_base + col + 1] = angle.cos();
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
struct SelfAttention {
    norm: NormParams,
    qkv_out: [LinearLayer; 4],
    pos_proj: LinearLayer,
    pos_bias_u: Vec<f32>,
    pos_bias_v: Vec<f32>,
    n_heads: usize,
}

impl SelfAttention {
    fn new(dim: usize, n_heads: usize, seed: u64) -> Result<Self, &'static str> {
        let scale = 1.0 / (dim as f32).sqrt();
        Ok(Self {
            norm: NormParams::new(dim),
            qkv_out: [
                LinearLayer::new(dim, dim, seed)?,
                LinearLayer::new(dim, dim, seed.wrapping_add(23))?,
                LinearLayer::new(dim, dim, seed.wrapping_add(47))?,
                LinearLayer::new(dim, dim, seed.wrapping_add(71))?,
            ],
            pos_proj: LinearLayer::new(dim, dim, seed.wrapping_add(97))?,
            pos_bias_u: init_weights(dim, scale, seed.wrapping_add(113)),
            pos_bias_v: init_weights(dim, scale, seed.wrapping_add(131)),
            n_heads,
        })
    }

    fn from_weights(
        weights: SelfAttentionWeights,
        dim: usize,
        n_heads: usize,
    ) -> Result<Self, &'static str> {
        if weights.pos_bias_u.len() != dim || weights.pos_bias_v.len() != dim {
            return Err("self-attention positional bias length mismatch");
        }
        check_finite(&weights.pos_bias_u, "non-finite pos_bias_u")?;
        check_finite(&weights.pos_bias_v, "non-finite pos_bias_v")?;
        Ok(Self {
            norm: NormParams::from_weights(weights.norm, dim)?,
            qkv_out: [
                LinearLayer::from_weights(weights.q_proj, dim, dim)?,
                LinearLayer::from_weights(weights.k_proj, dim, dim)?,
                LinearLayer::from_weights(weights.v_proj, dim, dim)?,
                LinearLayer::from_weights(weights.out_proj, dim, dim)?,
            ],
            pos_proj: LinearLayer::from_weights(weights.pos_proj, dim, dim)?,
            pos_bias_u: weights.pos_bias_u,
            pos_bias_v: weights.pos_bias_v,
            n_heads,
        })
    }

    fn forward(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let normed = self.norm.apply(input);
        let qkv = [0, 1, 2].map(|idx| self.qkv_out[idx].apply(&normed));
        let pos_proj = self.pos_proj.apply(&rel_pos_sinusoidal(n_frames, dim));
        let context = self.compute_context(&qkv, &pos_proj, n_frames, dim);
        self.qkv_out[3].apply(&context)
    }

    #[cfg(feature = "cuda")]
    fn forward_with_linear<F>(
        &self,
        input: &[f32],
        n_frames: usize,
        dim: usize,
        linear_fn: &mut F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        let normed = self.norm.apply(input);
        let q = linear_fn(2, &normed)?;
        let k = linear_fn(3, &normed)?;
        let v = linear_fn(4, &normed)?;
        let pos_proj = linear_fn(5, &rel_pos_sinusoidal(n_frames, dim))?;
        let context = self.compute_context(&[q, k, v], &pos_proj, n_frames, dim);
        linear_fn(6, &context)
    }

    fn compute_context(
        &self,
        qkv: &[Vec<f32>; 3],
        pos_proj: &[f32],
        n_frames: usize,
        dim: usize,
    ) -> Vec<f32> {
        let head_dim = dim / self.n_heads;
        let mut context = vec![0.0_f32; n_frames * dim];
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let head_outs: Vec<Vec<f32>> = (0..self.n_heads)
                .into_par_iter()
                .map(|head_idx| {
                    let offset = head_idx * head_dim;
                    let biases = (
                        &self.pos_bias_u[offset..offset + head_dim],
                        &self.pos_bias_v[offset..offset + head_dim],
                    );
                    let mut h_ctx = vec![0.0_f32; n_frames * head_dim];
                    let mut scores = vec![0.0_f32; n_frames];
                    for q_idx in 0..n_frames {
                        attend_query_head(
                            qkv,
                            pos_proj,
                            biases,
                            &mut h_ctx[q_idx * head_dim..(q_idx + 1) * head_dim],
                            &mut scores,
                            (q_idx, n_frames, offset, dim, head_dim),
                        );
                    }
                    h_ctx
                })
                .collect();
            for (head_idx, h_ctx) in head_outs.into_iter().enumerate() {
                let offset = head_idx * head_dim;
                for q_idx in 0..n_frames {
                    let dst = &mut context[q_idx * dim + offset..q_idx * dim + offset + head_dim];
                    dst.copy_from_slice(&h_ctx[q_idx * head_dim..(q_idx + 1) * head_dim]);
                }
            }
            context
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut scores = vec![0.0_f32; n_frames];
            for head_idx in 0..self.n_heads {
                let offset = head_idx * head_dim;
                let biases = (
                    &self.pos_bias_u[offset..offset + head_dim],
                    &self.pos_bias_v[offset..offset + head_dim],
                );
                for q_idx in 0..n_frames {
                    attend_query(
                        qkv,
                        pos_proj,
                        biases,
                        &mut context,
                        &mut scores,
                        (q_idx, n_frames, offset, dim, head_dim),
                    );
                }
            }
            context
        }
    }
}

fn rel_attn_score(
    q_seg: &[f32],
    k_seg: &[f32],
    p_seg: &[f32],
    bias_u: &[f32],
    bias_v: &[f32],
    scale: f32,
) -> f32 {
    let mut content = 0.0_f32;
    let mut positional = 0.0_f32;
    for idx in 0..q_seg.len() {
        content += (q_seg[idx] + bias_u[idx]) * k_seg[idx];
        positional += (q_seg[idx] + bias_v[idx]) * p_seg[idx];
    }
    (content + positional) * scale
}

#[cfg(feature = "parallel")]
fn attend_query_head(
    qkv: &[Vec<f32>; 3],
    pos_proj: &[f32],
    (bias_u, bias_v): (&[f32], &[f32]),
    dst: &mut [f32],
    scores: &mut [f32],
    (q_idx, n_frames, offset, dim, head_dim): (usize, usize, usize, usize, usize),
) {
    let (scale, q_base) = (1.0 / (head_dim as f32).sqrt(), q_idx * dim + offset);
    let q_seg = &qkv[0][q_base..q_base + head_dim];
    let mut max_score = f32::NEG_INFINITY;
    for (k_idx, slot) in scores.iter_mut().enumerate() {
        let k_base = k_idx * dim + offset;
        let rel_idx = (n_frames - 1) + q_idx - k_idx;
        let p_base = rel_idx * dim + offset;
        *slot = rel_attn_score(
            q_seg,
            &qkv[1][k_base..k_base + head_dim],
            &pos_proj[p_base..p_base + head_dim],
            bias_u,
            bias_v,
            scale,
        );
        max_score = max_score.max(*slot);
    }
    let mut sum_exp = 0.0_f32;
    for slot in scores.iter_mut() {
        *slot = (*slot - max_score).exp();
        sum_exp += *slot;
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    for (k_idx, &w_raw) in scores.iter().enumerate() {
        let (prob, v_base) = (w_raw * inv_sum, k_idx * dim + offset);
        let src = &qkv[2][v_base..v_base + head_dim];
        for (acc, &val) in dst.iter_mut().zip(src) {
            *acc += prob * val;
        }
    }
}

#[cfg(not(feature = "parallel"))]
fn attend_query(
    qkv: &[Vec<f32>; 3],
    pos_proj: &[f32],
    (bias_u, bias_v): (&[f32], &[f32]),
    context: &mut [f32],
    scores: &mut [f32],
    (q_idx, n_frames, offset, dim, head_dim): (usize, usize, usize, usize, usize),
) {
    let (scale, q_base) = (1.0 / (head_dim as f32).sqrt(), q_idx * dim + offset);
    let q_seg = &qkv[0][q_base..q_base + head_dim];
    let mut max_score = f32::NEG_INFINITY;
    for (k_idx, slot) in scores.iter_mut().enumerate() {
        let k_base = k_idx * dim + offset;
        let rel_idx = (n_frames - 1) + q_idx - k_idx;
        let p_base = rel_idx * dim + offset;
        *slot = rel_attn_score(
            q_seg,
            &qkv[1][k_base..k_base + head_dim],
            &pos_proj[p_base..p_base + head_dim],
            bias_u,
            bias_v,
            scale,
        );
        max_score = max_score.max(*slot);
    }
    let mut sum_exp = 0.0_f32;
    for slot in scores.iter_mut() {
        *slot = (*slot - max_score).exp();
        sum_exp += *slot;
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    for (k_idx, &w_raw) in scores.iter().enumerate() {
        let (prob, v_base) = (w_raw * inv_sum, k_idx * dim + offset);
        let dst = &mut context[q_base..q_base + head_dim];
        let src = &qkv[2][v_base..v_base + head_dim];
        for (acc, &val) in dst.iter_mut().zip(src) {
            *acc += prob * val;
        }
    }
}

#[derive(Debug, Clone)]
struct BatchNorm1dParams {
    weight: Vec<f32>,
    bias: Vec<f32>,
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
    eps: f32,
}

impl BatchNorm1dParams {
    fn new(dim: usize) -> Self {
        Self {
            weight: vec![1.0; dim],
            bias: vec![0.0; dim],
            running_mean: vec![0.0; dim],
            running_var: vec![1.0; dim],
            eps: 1e-5,
        }
    }

    fn from_weights(weights: BatchNorm1dWeights, dim: usize) -> Result<Self, &'static str> {
        weights.validate(dim)?;
        Ok(Self {
            weight: weights.weight,
            bias: weights.bias,
            running_mean: weights.running_mean,
            running_var: weights.running_var,
            eps: weights.eps,
        })
    }

    fn apply(&self, input: &[f32]) -> Vec<f32> {
        let dim = self.weight.len();
        let inv_std: Vec<f32> = self
            .running_var
            .iter()
            .map(|&var| 1.0 / (var + self.eps).sqrt())
            .collect();
        let mut out = Vec::with_capacity(input.len());
        for frame in input.chunks_exact(dim) {
            for ch in 0..dim {
                let norm = (frame[ch] - self.running_mean[ch]) * inv_std[ch];
                out.push(norm * self.weight[ch] + self.bias[ch]);
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct ConvModule {
    pre_norm: NormParams,
    pw_in: LinearLayer,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    batch_norm: BatchNorm1dParams,
    pw_out: LinearLayer,
    kernel: usize,
}

impl ConvModule {
    fn new(dim: usize, kernel: usize, seed: u64) -> Result<Self, &'static str> {
        let dw_len = dim.checked_mul(kernel).ok_or("conv dw weight overflow")?;
        let expand_dim = dim.checked_mul(2).ok_or("conv glu dim overflow")?;
        let scale = 1.0 / (kernel as f32).sqrt();
        Ok(Self {
            pre_norm: NormParams::new(dim),
            pw_in: LinearLayer::new(dim, expand_dim, seed)?,
            dw_weight: init_weights(dw_len, scale, seed.wrapping_add(31)),
            dw_bias: vec![0.0; dim],
            batch_norm: BatchNorm1dParams::new(dim),
            pw_out: LinearLayer::new(dim, dim, seed.wrapping_add(59))?,
            kernel,
        })
    }

    fn from_weights(
        weights: ConvModuleWeights,
        dim: usize,
        kernel: usize,
    ) -> Result<Self, &'static str> {
        let dw_len = dim.checked_mul(kernel).ok_or("conv dw weight overflow")?;
        let expand_dim = dim.checked_mul(2).ok_or("conv glu dim overflow")?;
        if weights.dw_weight.len() != dw_len || weights.dw_bias.len() != dim {
            return Err("conv module depthwise weight or bias length mismatch");
        }
        check_finite(&weights.dw_weight, "non-finite conv dw_weight")?;
        check_finite(&weights.dw_bias, "non-finite conv dw_bias")?;
        Ok(Self {
            pre_norm: NormParams::from_weights(weights.pre_norm, dim)?,
            pw_in: LinearLayer::from_weights(weights.pw_in, dim, expand_dim)?,
            dw_weight: weights.dw_weight,
            dw_bias: weights.dw_bias,
            batch_norm: BatchNorm1dParams::from_weights(weights.batch_norm, dim)?,
            pw_out: LinearLayer::from_weights(weights.pw_out, dim, dim)?,
            kernel,
        })
    }

    fn forward(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let expanded = self.pw_in.apply(&self.pre_norm.apply(input));
        let normed = self.post_pw_in(&expanded, n_frames, dim);
        self.pw_out.apply(&normed)
    }

    #[cfg(feature = "cuda")]
    fn forward_with_linear<F>(
        &self,
        input: &[f32],
        n_frames: usize,
        dim: usize,
        linear_fn: &mut F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        let expanded = linear_fn(7, &self.pre_norm.apply(input))?;
        let normed = self.post_pw_in(&expanded, n_frames, dim);
        linear_fn(8, &normed)
    }

    fn post_pw_in(&self, expanded: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let mut gated = Vec::with_capacity(expanded.len() / 2);
        for frame in expanded.chunks_exact(dim * 2) {
            let (lhs, rhs) = frame.split_at(dim);
            gated.extend(lhs.iter().zip(rhs).map(|(&val, &gate)| val * sigmoid(gate)));
        }
        let mut normed = self
            .batch_norm
            .apply(&self.depthwise_conv1d(&gated, n_frames, dim));
        for val in &mut normed {
            *val = silu(*val);
        }
        normed
    }

    fn depthwise_conv1d(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let (pad, kernel, mut out) = (
            self.kernel / 2,
            self.kernel,
            Vec::with_capacity(input.len()),
        );
        for frame_idx in 0..n_frames {
            for ch_idx in 0..dim {
                let mut acc = self.dw_bias[ch_idx];
                for k_idx in 0..kernel {
                    if let Some(src_t) = (frame_idx + k_idx)
                        .checked_sub(pad)
                        .filter(|&pos| pos < n_frames)
                    {
                        acc +=
                            input[src_t * dim + ch_idx] * self.dw_weight[ch_idx * kernel + k_idx];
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
        let d_ff = dim
            .checked_mul(config.ff_mult)
            .ok_or("d_model * ff_mult overflow")?;
        Ok(Self {
            d_model: dim,
            ffn: [
                FeedForward::new(dim, d_ff, base.wrapping_add(1))?,
                FeedForward::new(dim, d_ff, base.wrapping_add(301))?,
            ],
            attn: SelfAttention::new(dim, config.n_heads, base.wrapping_add(101))?,
            conv: ConvModule::new(dim, config.conv_kernel, base.wrapping_add(201))?,
            final_norm: NormParams::new(dim),
        })
    }

    /// Build a [`FastConformerBlock`] from validated trained weights.
    ///
    /// # Errors
    /// Returns an error if `config` or any weight shape/value is invalid.
    pub fn from_weights(
        config: FastConformerConfig,
        weights: FastConformerBlockWeights,
    ) -> Result<Self, &'static str> {
        config.validate()?;
        let dim = config.d_model;
        let d_ff = dim
            .checked_mul(config.ff_mult)
            .ok_or("d_model * ff_mult overflow")?;
        Ok(Self {
            d_model: dim,
            ffn: [
                FeedForward::from_weights(weights.ffn1, dim, d_ff)?,
                FeedForward::from_weights(weights.ffn2, dim, d_ff)?,
            ],
            attn: SelfAttention::from_weights(weights.attn, dim, config.n_heads)?,
            conv: ConvModule::from_weights(weights.conv, dim, config.conv_kernel)?,
            final_norm: NormParams::from_weights(weights.final_norm, dim)?,
        })
    }

    /// Run one Macaron block over `[n_frames, d_model]` (`# Errors`: mismatched length/zero/NaN).
    pub fn forward(&self, input: &[f32], n_frames: usize) -> Result<Vec<f32>, &'static str> {
        let dim = self.d_model;
        let expected = n_frames
            .checked_mul(dim)
            .ok_or("block input length overflow")?;
        if n_frames == 0 || input.len() != expected {
            return Err("block input length must match n_frames * d_model");
        }
        if !input.iter().all(|val| val.is_finite()) {
            return Err("block input contains non-finite values");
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
        let out = self.final_norm.apply(&hidden);
        if !out.iter().all(|val| val.is_finite()) {
            return Err("non-finite block output");
        }
        Ok(out)
    }

    #[cfg(feature = "std")]
    pub(crate) fn fp16_weight_bytes_and_max(&self) -> (u64, u64) {
        let sizes = [
            self.ffn[0].up_proj.fp16_weight_bytes(),
            self.ffn[0].down_proj.fp16_weight_bytes(),
            self.attn.qkv_out[0].fp16_weight_bytes(),
            self.attn.qkv_out[1].fp16_weight_bytes(),
            self.attn.qkv_out[2].fp16_weight_bytes(),
            self.attn.pos_proj.fp16_weight_bytes(),
            self.attn.qkv_out[3].fp16_weight_bytes(),
            self.conv.pw_in.fp16_weight_bytes(),
            self.conv.pw_out.fp16_weight_bytes(),
            self.ffn[1].up_proj.fp16_weight_bytes(),
            self.ffn[1].down_proj.fp16_weight_bytes(),
        ];
        sizes.into_iter().fold((0_u64, 0_u64), |(tot, mx), sz| {
            (tot.saturating_add(sz), mx.max(sz))
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn linear_layers(&self) -> [&LinearLayer; 11] {
        [
            &self.ffn[0].up_proj,
            &self.ffn[0].down_proj,
            &self.attn.qkv_out[0],
            &self.attn.qkv_out[1],
            &self.attn.qkv_out[2],
            &self.attn.pos_proj,
            &self.attn.qkv_out[3],
            &self.conv.pw_in,
            &self.conv.pw_out,
            &self.ffn[1].up_proj,
            &self.ffn[1].down_proj,
        ]
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_with_linear<F>(
        &self,
        input: &[f32],
        n_frames: usize,
        mut linear_fn: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        let dim = self.d_model;
        let expected = n_frames
            .checked_mul(dim)
            .ok_or_else(|| "block input length overflow".to_string())?;
        if n_frames == 0 || input.len() != expected {
            return Err("block input length must match n_frames * d_model".to_string());
        }
        if !input.iter().all(|val| val.is_finite()) {
            return Err("block input contains non-finite values".to_string());
        }
        let mut hidden = Vec::from(input);
        let ffn0_out = self.ffn[0].forward_with_linear(&hidden, 0, 1, &mut linear_fn)?;
        add_scaled(&mut hidden, &ffn0_out, 0.5);
        let attn_out = self
            .attn
            .forward_with_linear(&hidden, n_frames, dim, &mut linear_fn)?;
        add_scaled(&mut hidden, &attn_out, 1.0);
        let conv_out = self
            .conv
            .forward_with_linear(&hidden, n_frames, dim, &mut linear_fn)?;
        add_scaled(&mut hidden, &conv_out, 1.0);
        let ffn1_out = self.ffn[1].forward_with_linear(&hidden, 9, 10, &mut linear_fn)?;
        add_scaled(&mut hidden, &ffn1_out, 0.5);
        let out = self.final_norm.apply(&hidden);
        if !out.iter().all(|val| val.is_finite()) {
            return Err("non-finite block output".to_string());
        }
        Ok(out)
    }
}

fn add_scaled(dst: &mut [f32], delta: &[f32], scale: f32) {
    for (acc, &addend) in dst.iter_mut().zip(delta) {
        *acc += scale * addend;
    }
}
