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
        silu_inplace(&mut hidden);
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
        silu_inplace(&mut hidden);
        linear_fn(down_idx, &hidden)
    }
}

fn silu_inplace(buf: &mut [f32]) {
    #[cfg(feature = "parallel")]
    if buf.len() >= 16_384 {
        use rayon::prelude::*;
        buf.par_chunks_mut(4096).for_each(|chunk| {
            for val in chunk {
                *val = silu(*val);
            }
        });
        return;
    }
    for val in buf {
        *val = silu(*val);
    }
}

/// Sinusoidal Transformer-XL relative position encodings for offsets `-(n-1)..=(n-1)`.
pub(crate) fn rel_pos_sinusoidal(n_frames: usize, dim: usize) -> Vec<f32> {
    let total_pos = 2 * n_frames - 1;
    let n_pairs = dim.div_ceil(2);
    let inv_freqs: Vec<f32> = (0..n_pairs)
        .map(|pair| 1.0 / 10_000.0_f32.powf((2 * pair) as f32 / (dim as f32)))
        .collect();
    let mut out = vec![0.0_f32; total_pos * dim];
    let center = (n_frames - 1) as isize;
    for (pos_idx, row) in out.chunks_exact_mut(dim).enumerate() {
        let rel = (pos_idx as isize - center) as f32;
        for (pair, &inv_freq) in inv_freqs.iter().enumerate() {
            let (s, c) = (rel * inv_freq).sin_cos();
            let col = 2 * pair;
            row[col] = s;
            if col + 1 < dim {
                row[col + 1] = c;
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

    fn forward(&self, input: &[f32], n_frames: usize, dim: usize, rel_pos: &[f32]) -> Vec<f32> {
        let normed = self.norm.apply(input);
        let qkv = [0, 1, 2].map(|idx| self.qkv_out[idx].apply(&normed));
        let pos_proj = self.pos_proj.apply(rel_pos);
        let context = self.compute_context(&qkv, &pos_proj, n_frames, dim);
        self.qkv_out[3].apply(&context)
    }

    #[cfg(feature = "cuda")]
    fn forward_with_linear<F>(
        &self,
        input: &[f32],
        n_frames: usize,
        dim: usize,
        rel_pos: &[f32],
        linear_fn: &mut F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        let normed = self.norm.apply(input);
        let q = linear_fn(2, &normed)?;
        let k = linear_fn(3, &normed)?;
        let v = linear_fn(4, &normed)?;
        let pos_proj = linear_fn(5, rel_pos)?;
        let context = self.compute_context(&[q, k, v], &pos_proj, n_frames, dim);
        linear_fn(6, &context)
    }

    fn compute_head_context(
        &self,
        qkv: &[Vec<f32>; 3],
        pos_proj: &[f32],
        head_idx: usize,
        n_frames: usize,
        dim: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let offset = head_idx * head_dim;
        let total_pos = 2 * n_frames - 1;
        let k_head = pack_head_slice(&qkv[1], n_frames, dim, offset, head_dim);
        let v_head = pack_head_slice(&qkv[2], n_frames, dim, offset, head_dim);
        let p_head = pack_head_slice(pos_proj, total_pos, dim, offset, head_dim);
        let bias_u = &self.pos_bias_u[offset..offset + head_dim];
        let bias_v = &self.pos_bias_v[offset..offset + head_dim];
        let packed = PackedHeadKpv {
            k: &k_head,
            p: &p_head,
            v: &v_head,
            bias_u,
            bias_v,
            n_frames,
            dim,
            offset,
            head_dim,
        };
        let mut h_ctx = vec![0.0_f32; n_frames * head_dim];
        #[cfg(feature = "parallel")]
        if n_frames >= 32 {
            use rayon::prelude::*;
            const Q_CHUNK: usize = 16;
            h_ctx
                .par_chunks_mut(Q_CHUNK * head_dim)
                .enumerate()
                .for_each(|(chunk_idx, chunk_dst)| {
                    let q_start = chunk_idx * Q_CHUNK;
                    let mut scores = vec![0.0_f32; n_frames];
                    for (local_q, dst) in chunk_dst.chunks_exact_mut(head_dim).enumerate() {
                        attend_query_packed(&qkv[0], &packed, q_start + local_q, dst, &mut scores);
                    }
                });
            return h_ctx;
        }
        let mut scores = vec![0.0_f32; n_frames];
        for (q_idx, dst) in h_ctx.chunks_exact_mut(head_dim).enumerate() {
            attend_query_packed(&qkv[0], &packed, q_idx, dst, &mut scores);
        }
        h_ctx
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
        let head_outs: Vec<Vec<f32>> = {
            use rayon::prelude::*;
            (0..self.n_heads)
                .into_par_iter()
                .map(|head_idx| {
                    self.compute_head_context(qkv, pos_proj, head_idx, n_frames, dim, head_dim)
                })
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let head_outs: Vec<Vec<f32>> = (0..self.n_heads)
            .map(|head_idx| {
                self.compute_head_context(qkv, pos_proj, head_idx, n_frames, dim, head_dim)
            })
            .collect();
        for (head_idx, h_ctx) in head_outs.into_iter().enumerate() {
            let offset = head_idx * head_dim;
            for (q_idx, src) in h_ctx.chunks_exact(head_dim).enumerate() {
                let dst = &mut context[q_idx * dim + offset..q_idx * dim + offset + head_dim];
                dst.copy_from_slice(src);
            }
        }
        context
    }
}

struct PackedHeadKpv<'a> {
    k: &'a [f32],
    p: &'a [f32],
    v: &'a [f32],
    bias_u: &'a [f32],
    bias_v: &'a [f32],
    n_frames: usize,
    dim: usize,
    offset: usize,
    head_dim: usize,
}

fn pack_head_slice(
    src: &[f32],
    n_rows: usize,
    dim: usize,
    offset: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut packed = vec![0.0_f32; n_rows * head_dim];
    for (row_idx, dst) in packed.chunks_exact_mut(head_dim).enumerate() {
        let base = row_idx * dim + offset;
        dst.copy_from_slice(&src[base..base + head_dim]);
    }
    packed
}

fn attend_query_packed(
    q_all: &[f32],
    packed: &PackedHeadKpv<'_>,
    q_idx: usize,
    dst: &mut [f32],
    scores: &mut [f32],
) {
    let head_dim = packed.head_dim;
    let n_frames = packed.n_frames;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_base = q_idx * packed.dim + packed.offset;
    let q_seg = &q_all[q_base..q_base + head_dim];

    let mut qu_stack = [0.0_f32; 256];
    let mut qv_stack = [0.0_f32; 256];
    let mut qu_heap = Vec::new();
    let mut qv_heap = Vec::new();
    let (qu, qv): (&mut [f32], &mut [f32]) = if head_dim <= 256 {
        (&mut qu_stack[..head_dim], &mut qv_stack[..head_dim])
    } else {
        qu_heap.resize(head_dim, 0.0);
        qv_heap.resize(head_dim, 0.0);
        (&mut qu_heap, &mut qv_heap)
    };
    for idx in 0..head_dim {
        qu[idx] = q_seg[idx] + packed.bias_u[idx];
        qv[idx] = q_seg[idx] + packed.bias_v[idx];
    }

    let mut max_score = f32::NEG_INFINITY;
    for (k_idx, slot) in scores.iter_mut().enumerate() {
        let k_row = &packed.k[k_idx * head_dim..(k_idx + 1) * head_dim];
        let rel_idx = (n_frames - 1) + q_idx - k_idx;
        let p_row = &packed.p[rel_idx * head_dim..(rel_idx + 1) * head_dim];
        let score =
            (crate::simd::dot_nalloc(qu, k_row) + crate::simd::dot_nalloc(qv, p_row)) * scale;
        *slot = score;
        max_score = max_score.max(score);
    }

    let mut sum_exp = 0.0_f32;
    for slot in scores.iter_mut() {
        *slot = (*slot - max_score).exp();
        sum_exp += *slot;
    }
    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    for (k_idx, &w_raw) in scores.iter().enumerate() {
        let prob = w_raw * inv_sum;
        let v_row = &packed.v[k_idx * head_dim..(k_idx + 1) * head_dim];
        for (acc, &val) in dst.iter_mut().zip(v_row) {
            *acc += prob * val;
        }
    }
}

#[derive(Debug, Clone)]
struct BatchNorm1dParams {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl BatchNorm1dParams {
    fn new(dim: usize) -> Self {
        Self {
            scale: vec![1.0 / (1.0_f32 + 1e-5).sqrt(); dim],
            shift: vec![0.0; dim],
        }
    }

    fn from_weights(weights: &BatchNorm1dWeights, dim: usize) -> Result<Self, &'static str> {
        weights.validate(dim)?;
        let mut scale = Vec::with_capacity(dim);
        let mut shift = Vec::with_capacity(dim);
        for ch in 0..dim {
            let sc = weights.weight[ch] / (weights.running_var[ch] + weights.eps).sqrt();
            let sh = weights.bias[ch] - weights.running_mean[ch] * sc;
            scale.push(sc);
            shift.push(sh);
        }
        Ok(Self { scale, shift })
    }
}

fn transpose_dw1d_weight(dw_weight: &[f32], dim: usize, kernel: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; kernel * dim];
    for ch in 0..dim {
        let src_base = ch * kernel;
        for k in 0..kernel {
            out[k * dim + ch] = dw_weight[src_base + k];
        }
    }
    out
}

#[derive(Debug, Clone)]
struct ConvModule {
    pre_norm: NormParams,
    pw_in: LinearLayer,
    dw_weight_k_ch: Vec<f32>,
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
        let dw_weight = init_weights(dw_len, scale, seed.wrapping_add(31));
        Ok(Self {
            pre_norm: NormParams::new(dim),
            pw_in: LinearLayer::new(dim, expand_dim, seed)?,
            dw_weight_k_ch: transpose_dw1d_weight(&dw_weight, dim, kernel),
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
        let dw_weight_k_ch = transpose_dw1d_weight(&weights.dw_weight, dim, kernel);
        Ok(Self {
            pre_norm: NormParams::from_weights(weights.pre_norm, dim)?,
            pw_in: LinearLayer::from_weights(weights.pw_in, dim, expand_dim)?,
            dw_weight_k_ch,
            dw_bias: weights.dw_bias,
            batch_norm: BatchNorm1dParams::from_weights(&weights.batch_norm, dim)?,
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
        let mut gated = vec![0.0_f32; n_frames * dim];
        #[cfg(feature = "parallel")]
        if n_frames >= 16 {
            use rayon::prelude::*;
            gated
                .par_chunks_exact_mut(dim)
                .zip(expanded.par_chunks_exact(dim * 2))
                .for_each(|(dst, frame)| {
                    let (lhs, rhs) = frame.split_at(dim);
                    for ((out_val, &val), &gate) in dst.iter_mut().zip(lhs).zip(rhs) {
                        *out_val = val * sigmoid(gate);
                    }
                });
            return self.depthwise_conv1d_bn_silu(&gated, n_frames, dim);
        }
        for (dst, frame) in gated
            .chunks_exact_mut(dim)
            .zip(expanded.chunks_exact(dim * 2))
        {
            let (lhs, rhs) = frame.split_at(dim);
            for ((out_val, &val), &gate) in dst.iter_mut().zip(lhs).zip(rhs) {
                *out_val = val * sigmoid(gate);
            }
        }
        self.depthwise_conv1d_bn_silu(&gated, n_frames, dim)
    }

    fn depthwise_conv1d_bn_silu(&self, input: &[f32], n_frames: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; input.len()];
        #[cfg(feature = "parallel")]
        if n_frames >= 16 {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(dim)
                .enumerate()
                .for_each(|(frame_idx, out_frame)| {
                    self.convolve_bn_silu_frame(input, n_frames, dim, frame_idx, out_frame);
                });
            return out;
        }
        for (frame_idx, out_frame) in out.chunks_exact_mut(dim).enumerate() {
            self.convolve_bn_silu_frame(input, n_frames, dim, frame_idx, out_frame);
        }
        out
    }

    fn convolve_bn_silu_frame(
        &self,
        input: &[f32],
        n_frames: usize,
        dim: usize,
        frame_idx: usize,
        out_frame: &mut [f32],
    ) {
        let pad = self.kernel / 2;
        out_frame.copy_from_slice(&self.dw_bias);
        for k_idx in 0..self.kernel {
            if let Some(src_t) = (frame_idx + k_idx)
                .checked_sub(pad)
                .filter(|&pos| pos < n_frames)
            {
                let src_slice = &input[src_t * dim..(src_t + 1) * dim];
                let w_slice = &self.dw_weight_k_ch[k_idx * dim..(k_idx + 1) * dim];
                for ((acc, &x), &w) in out_frame.iter_mut().zip(src_slice).zip(w_slice) {
                    *acc += x * w;
                }
            }
        }
        for ((val, &sc), &sh) in out_frame
            .iter_mut()
            .zip(&self.batch_norm.scale)
            .zip(&self.batch_norm.shift)
        {
            *val = silu(*val * sc + sh);
        }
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
        let expected = n_frames
            .checked_mul(self.d_model)
            .ok_or("block input length overflow")?;
        if n_frames == 0 || input.len() != expected {
            return Err("block input length must match n_frames * d_model");
        }
        let rel_pos = rel_pos_sinusoidal(n_frames, self.d_model);
        self.forward_with_rel_pos(input, n_frames, &rel_pos)
    }

    pub(crate) fn forward_with_rel_pos(
        &self,
        input: &[f32],
        n_frames: usize,
        rel_pos: &[f32],
    ) -> Result<Vec<f32>, &'static str> {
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
        let attn_out = self.attn.forward(&hidden, n_frames, dim, rel_pos);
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
        rel_pos: &[f32],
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
        let attn_out =
            self.attn
                .forward_with_linear(&hidden, n_frames, dim, rel_pos, &mut linear_fn)?;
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
