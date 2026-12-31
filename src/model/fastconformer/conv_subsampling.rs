//! 8x convolutional subsampling for FastConformer (`WAPR-TDT-001`).
//!
//! Matches NeMo FastConformer `dw_striding`: Stage 0 is a standard `Conv2d(1, C, k=3, s=2, p=1)`,
//! followed by two depthwise-separable `DwSepConv2d(C, C, k=3, s=2, p=1)` stages and linear proj.

use super::weights::{
    Conv2dStageWeights, ConvSubsamplingWeights, DwSepConv2dWeights, LinearWeights,
};

const KERNEL_SIZE: usize = 3;
const KERNEL_AREA: usize = KERNEL_SIZE * KERNEL_SIZE;

#[derive(Debug, Clone)]
enum LinearStorage {
    Fp32 {
        weight: Vec<f32>,
        bias: Vec<f32>,
    },
    #[cfg(feature = "std")]
    Int4(crate::model::transducer::int4_linear::Int4LinearBlock),
}

#[derive(Debug, Clone)]
pub(crate) struct LinearLayer {
    storage: LinearStorage,
    in_dim: usize,
    out_dim: usize,
}

impl LinearLayer {
    pub(crate) fn new(in_dim: usize, out_dim: usize, seed: u64) -> Result<Self, &'static str> {
        let len = out_dim
            .checked_mul(in_dim)
            .ok_or("linear weight size overflow")?;
        let scale = 1.0 / (in_dim.max(1) as f32).sqrt();
        Ok(Self {
            storage: LinearStorage::Fp32 {
                weight: init_weights(len, scale, seed),
                bias: vec![0.0; out_dim],
            },
            in_dim,
            out_dim,
        })
    }

    pub(crate) fn from_weights(
        weights: LinearWeights,
        exp_in: usize,
        exp_out: usize,
    ) -> Result<Self, &'static str> {
        weights.validate(exp_in, exp_out)?;
        #[cfg(feature = "std")]
        if let Some(block) = weights.int4 {
            return Ok(Self {
                storage: LinearStorage::Int4(block),
                in_dim: weights.in_dim,
                out_dim: weights.out_dim,
            });
        }
        Ok(Self {
            storage: LinearStorage::Fp32 {
                weight: weights.weight,
                bias: weights.bias,
            },
            in_dim: weights.in_dim,
            out_dim: weights.out_dim,
        })
    }

    #[cfg(feature = "std")]
    pub(crate) const fn fp16_weight_bytes(&self) -> u64 {
        (self.in_dim as u64)
            .saturating_mul(self.out_dim as u64)
            .saturating_mul(2)
    }

    #[cfg(feature = "cuda")]
    pub(crate) const fn in_dim(&self) -> usize {
        self.in_dim
    }

    #[cfg(feature = "cuda")]
    pub(crate) const fn out_dim(&self) -> usize {
        self.out_dim
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn to_f16_weights_and_bias(&self) -> Result<(Vec<u16>, Vec<f32>), &'static str> {
        match &self.storage {
            LinearStorage::Int4(block) => {
                let w = block.dequantize_to_f16()?;
                let b = block
                    .bias_slice()
                    .map_or_else(|| vec![0.0_f32; self.out_dim], <[f32]>::to_vec);
                Ok((w, b))
            }
            LinearStorage::Fp32 { weight, bias } => {
                let w = weight
                    .iter()
                    .map(|&v| crate::model::transducer::int4_linear::f32_to_f16(v))
                    .collect();
                Ok((w, bias.clone()))
            }
        }
    }

    pub(crate) fn apply(&self, input: &[f32]) -> Vec<f32> {
        match &self.storage {
            #[cfg(feature = "std")]
            LinearStorage::Int4(block) => block.apply_batch(input),
            LinearStorage::Fp32 { weight, bias } => {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    let n_rows = input.len() / self.in_dim;
                    if n_rows >= 8 {
                        let mut out = vec![0.0_f32; n_rows * self.out_dim];
                        out.par_chunks_exact_mut(self.out_dim)
                            .zip(input.par_chunks_exact(self.in_dim))
                            .for_each(|(out_row, row)| {
                                for ((dst, w_row), &bia) in out_row
                                    .iter_mut()
                                    .zip(weight.chunks_exact(self.in_dim))
                                    .zip(bias)
                                {
                                    *dst = crate::simd::dot_nalloc(row, w_row) + bia;
                                }
                            });
                        return out;
                    }
                }
                let mut out = Vec::with_capacity((input.len() / self.in_dim) * self.out_dim);
                for row in input.chunks_exact(self.in_dim) {
                    for (w_row, &bia) in weight.chunks_exact(self.in_dim).zip(bias) {
                        out.push(crate::simd::dot_nalloc(row, w_row) + bia);
                    }
                }
                out
            }
        }
    }
}

pub(crate) fn init_weights(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(((((state >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0) * scale);
    }
    out
}

fn relu_finite_inplace(buf: &mut [f32]) -> Result<(), &'static str> {
    for val in buf.iter_mut() {
        if !val.is_finite() {
            return Err("non-finite activation in conv subsampling");
        }
        if *val < 0.0 {
            *val = 0.0;
        }
    }
    Ok(())
}

/// Standard 2D convolution (`k=3, s=2, p=1`) + ReLU for Stage 0 (`1 -> conv_ch`).
#[derive(Debug, Clone)]
struct Conv2dStage {
    in_channels: usize,
    out_channels: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv2dStage {
    fn new(in_channels: usize, out_channels: usize, seed: u64) -> Result<Self, &'static str> {
        let len = out_channels
            .checked_mul(in_channels)
            .and_then(|val| val.checked_mul(KERNEL_AREA))
            .ok_or("conv2d weight size overflow")?;
        let fan_in = in_channels
            .checked_mul(KERNEL_AREA)
            .ok_or("conv2d fan_in overflow")?;
        let scale = 1.0 / (fan_in.max(1) as f32).sqrt();
        Ok(Self {
            in_channels,
            out_channels,
            weight: init_weights(len, scale, seed),
            bias: vec![0.0; out_channels],
        })
    }

    fn from_weights(
        weights: Conv2dStageWeights,
        exp_in: usize,
        exp_out: usize,
    ) -> Result<Self, &'static str> {
        weights.validate(exp_in, exp_out)?;
        Ok(Self {
            in_channels: weights.in_channels,
            out_channels: weights.out_channels,
            weight: weights.weight,
            bias: weights.bias,
        })
    }

    fn forward(
        &self,
        input: &[f32],
        n_frames: usize,
        n_freq: usize,
    ) -> Result<(Vec<f32>, usize, usize), &'static str> {
        let (out_frames, out_freq) = (n_frames.div_ceil(2), n_freq.div_ceil(2));
        let cap = out_frames
            .checked_mul(out_freq)
            .and_then(|val| val.checked_mul(self.out_channels))
            .ok_or("conv2d output size overflow")?;
        let mut out = Vec::with_capacity(cap);
        for out_t in 0..out_frames {
            for out_f in 0..out_freq {
                self.convolve_pixel(input, n_frames, n_freq, out_t, out_f, &mut out);
            }
        }
        relu_finite_inplace(&mut out)?;
        Ok((out, out_frames, out_freq))
    }

    fn convolve_pixel(
        &self,
        input: &[f32],
        n_frames: usize,
        n_freq: usize,
        out_t: usize,
        out_f: usize,
        out: &mut Vec<f32>,
    ) {
        let (in_ch, base_t, base_f) = (self.in_channels, out_t * 2, out_f * 2);
        let oc_stride = in_ch * KERNEL_AREA;
        for oc in 0..self.out_channels {
            let mut acc = self.bias[oc];
            let oc_base = oc * oc_stride;
            for kt in 0..KERNEL_SIZE {
                let Some(in_t) = (base_t + kt).checked_sub(1).filter(|&idx| idx < n_frames) else {
                    continue;
                };
                for kf in 0..KERNEL_SIZE {
                    let Some(in_f) = (base_f + kf).checked_sub(1).filter(|&idx| idx < n_freq)
                    else {
                        continue;
                    };
                    let in_base = (in_t * n_freq + in_f) * in_ch;
                    let k_off = kt * KERNEL_SIZE + kf;
                    for ic in 0..in_ch {
                        acc +=
                            input[in_base + ic] * self.weight[oc_base + ic * KERNEL_AREA + k_off];
                    }
                }
            }
            out.push(acc);
        }
    }
}

#[derive(Debug, Clone)]
struct DwSepConv2dStage {
    in_channels: usize,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    pw_proj: LinearLayer,
}

impl DwSepConv2dStage {
    fn new(in_channels: usize, out_channels: usize, seed: u64) -> Result<Self, &'static str> {
        let dw_len = in_channels
            .checked_mul(KERNEL_AREA)
            .ok_or("dwsep weight size overflow")?;
        let scale = 1.0 / (KERNEL_AREA as f32).sqrt();
        Ok(Self {
            in_channels,
            dw_weight: init_weights(dw_len, scale, seed),
            dw_bias: vec![0.0; in_channels],
            pw_proj: LinearLayer::new(in_channels, out_channels, seed.wrapping_add(17))?,
        })
    }

    fn from_weights(
        weights: DwSepConv2dWeights,
        exp_in: usize,
        exp_out: usize,
    ) -> Result<Self, &'static str> {
        weights.validate(exp_in, exp_out)?;
        let pw_proj = LinearLayer::from_weights(weights.pw, exp_in, exp_out)?;
        Ok(Self {
            in_channels: weights.in_channels,
            dw_weight: weights.dw_weight,
            dw_bias: weights.dw_bias,
            pw_proj,
        })
    }

    fn forward(
        &self,
        input: &[f32],
        n_frames: usize,
        n_freq: usize,
    ) -> Result<(Vec<f32>, usize, usize), &'static str> {
        let (out_frames, out_freq) = (n_frames.div_ceil(2), n_freq.div_ceil(2));
        let cap = out_frames
            .checked_mul(out_freq)
            .and_then(|val| val.checked_mul(self.in_channels))
            .ok_or("dwsep output size overflow")?;
        let mut dw_out = Vec::with_capacity(cap);
        for out_t in 0..out_frames {
            for out_f in 0..out_freq {
                self.convolve_pixel(input, n_frames, n_freq, out_t, out_f, &mut dw_out);
            }
        }
        let mut pw_out = self.pw_proj.apply(&dw_out);
        relu_finite_inplace(&mut pw_out)?;
        Ok((pw_out, out_frames, out_freq))
    }

    #[cfg(feature = "cuda")]
    fn forward_dw_only(
        &self,
        input: &[f32],
        n_frames: usize,
        n_freq: usize,
    ) -> Result<(Vec<f32>, usize, usize), &'static str> {
        let (out_frames, out_freq) = (n_frames.div_ceil(2), n_freq.div_ceil(2));
        let cap = out_frames
            .checked_mul(out_freq)
            .and_then(|val| val.checked_mul(self.in_channels))
            .ok_or("dwsep output size overflow")?;
        let mut dw_out = Vec::with_capacity(cap);
        for out_t in 0..out_frames {
            for out_f in 0..out_freq {
                self.convolve_pixel(input, n_frames, n_freq, out_t, out_f, &mut dw_out);
            }
        }
        Ok((dw_out, out_frames, out_freq))
    }

    fn convolve_pixel(
        &self,
        input: &[f32],
        n_frames: usize,
        n_freq: usize,
        out_t: usize,
        out_f: usize,
        out: &mut Vec<f32>,
    ) {
        let (ch_count, base_t, base_f) = (self.in_channels, out_t * 2, out_f * 2);
        for ch_idx in 0..ch_count {
            let mut acc = self.dw_bias[ch_idx];
            for kt in 0..KERNEL_SIZE {
                let Some(in_t) = (base_t + kt).checked_sub(1).filter(|&idx| idx < n_frames) else {
                    continue;
                };
                for kf in 0..KERNEL_SIZE {
                    let Some(in_f) = (base_f + kf).checked_sub(1).filter(|&idx| idx < n_freq)
                    else {
                        continue;
                    };
                    let in_pos = (in_t * n_freq + in_f) * ch_count + ch_idx;
                    let w_pos = ch_idx * KERNEL_AREA + kt * KERNEL_SIZE + kf;
                    acc += input[in_pos] * self.dw_weight[w_pos];
                }
            }
            out.push(acc);
        }
    }
}

/// Three stride-2 2D conv stages (`Conv2d` + 2x `DwSepConv2d`, `T -> ceil(T / 8)`) + linear proj.
#[derive(Debug, Clone)]
pub struct ConvSubsampling8x {
    n_mels: usize,
    d_model: usize,
    stage0: Conv2dStage,
    stage1: DwSepConv2dStage,
    stage2: DwSepConv2dStage,
    out_proj: LinearLayer,
}

impl ConvSubsampling8x {
    /// Construct an 8x convolutional subsampling frontend mapping `n_mels` to `d_model`.
    ///
    /// # Errors
    /// Returns an error if `n_mels == 0`, `d_model == 0`, or derived sizes overflow.
    pub fn new(n_mels: usize, d_model: usize) -> Result<Self, &'static str> {
        if n_mels == 0 || d_model == 0 {
            return Err("n_mels and d_model must be > 0");
        }
        let conv_ch = d_model.min(256);
        let proj_in = n_mels
            .div_ceil(8)
            .checked_mul(conv_ch)
            .ok_or("subsampling projection size overflow")?;
        Ok(Self {
            n_mels,
            d_model,
            stage0: Conv2dStage::new(1, conv_ch, 101)?,
            stage1: DwSepConv2dStage::new(conv_ch, conv_ch, 202)?,
            stage2: DwSepConv2dStage::new(conv_ch, conv_ch, 303)?,
            out_proj: LinearLayer::new(proj_in, d_model, 404)?,
        })
    }

    /// Construct an 8x convolutional subsampling frontend from validated trained weights.
    ///
    /// # Errors
    /// Returns an error if any dimension mismatches or any weight is non-finite.
    pub fn from_weights(
        n_mels: usize,
        d_model: usize,
        weights: ConvSubsamplingWeights,
    ) -> Result<Self, &'static str> {
        if n_mels == 0 || d_model == 0 {
            return Err("n_mels and d_model must be > 0");
        }
        let conv_ch = d_model.min(256);
        let proj_in = n_mels
            .div_ceil(8)
            .checked_mul(conv_ch)
            .ok_or("subsampling projection size overflow")?;
        let stage0 = Conv2dStage::from_weights(weights.stage0, 1, conv_ch)?;
        let stage1 = DwSepConv2dStage::from_weights(weights.stage1, conv_ch, conv_ch)?;
        let stage2 = DwSepConv2dStage::from_weights(weights.stage2, conv_ch, conv_ch)?;
        let out_proj = LinearLayer::from_weights(weights.out_proj, proj_in, d_model)?;
        Ok(Self {
            n_mels,
            d_model,
            stage0,
            stage1,
            stage2,
            out_proj,
        })
    }

    /// Exact subsampled output frame count after three stride-2 stages (`ceil(n_frames / 8)`).
    #[must_use]
    pub const fn subsampled_len(n_frames: usize) -> usize {
        n_frames.div_ceil(8)
    }

    /// Output model dimension (`d_model`).
    #[must_use]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    /// Run 3 stride-2 conv stages and project each frame to `d_model`.
    ///
    /// # Errors
    /// Returns an error if `n_frames == 0`, length mismatches, or inputs/activations are non-finite.
    pub fn forward(&self, mel: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize), &'static str> {
        let expected = n_frames
            .checked_mul(self.n_mels)
            .ok_or("mel length overflow")?;
        if n_frames == 0 || mel.len() != expected {
            return Err("mel length must equal n_frames * n_mels with n_frames > 0");
        }
        if !mel.iter().all(|val| val.is_finite()) {
            return Err("mel input contains non-finite values");
        }
        let (buf_1, frames_1, freq_1) = self.stage0.forward(mel, n_frames, self.n_mels)?;
        let (buf_2, frames_2, freq_2) = self.stage1.forward(&buf_1, frames_1, freq_1)?;
        let (buf_3, frames_3, _freq_3) = self.stage2.forward(&buf_2, frames_2, freq_2)?;
        let out = self.out_proj.apply(&buf_3);
        if !out.iter().all(|val| val.is_finite()) {
            return Err("non-finite subsampling output");
        }
        Ok((out, frames_3))
    }

    #[cfg(feature = "std")]
    pub(crate) fn fp16_weight_bytes_and_max(&self) -> (u64, u64) {
        let sizes = [
            self.stage1.pw_proj.fp16_weight_bytes(),
            self.stage2.pw_proj.fp16_weight_bytes(),
            self.out_proj.fp16_weight_bytes(),
        ];
        sizes.into_iter().fold((0_u64, 0_u64), |(tot, mx), sz| {
            (tot.saturating_add(sz), mx.max(sz))
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn linear_layers(&self) -> [&LinearLayer; 3] {
        [&self.stage1.pw_proj, &self.stage2.pw_proj, &self.out_proj]
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_with_linear<F>(
        &self,
        mel: &[f32],
        n_frames: usize,
        mut linear_fn: F,
    ) -> Result<(Vec<f32>, usize), String>
    where
        F: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        let expected = n_frames
            .checked_mul(self.n_mels)
            .ok_or_else(|| "mel length overflow".to_string())?;
        if n_frames == 0 || mel.len() != expected {
            return Err("mel length must equal n_frames * n_mels with n_frames > 0".to_string());
        }
        if !mel.iter().all(|val| val.is_finite()) {
            return Err("mel input contains non-finite values".to_string());
        }
        let (buf_1, frames_1, freq_1) = self
            .stage0
            .forward(mel, n_frames, self.n_mels)
            .map_err(str::to_string)?;
        let (dw_1, frames_2, freq_2) = self
            .stage1
            .forward_dw_only(&buf_1, frames_1, freq_1)
            .map_err(str::to_string)?;
        let mut buf_2 = linear_fn(0, &dw_1)?;
        relu_finite_inplace(&mut buf_2).map_err(str::to_string)?;
        let (dw_2, frames_3, _freq_3) = self
            .stage2
            .forward_dw_only(&buf_2, frames_2, freq_2)
            .map_err(str::to_string)?;
        let mut buf_3 = linear_fn(1, &dw_2)?;
        relu_finite_inplace(&mut buf_3).map_err(str::to_string)?;
        let out = linear_fn(2, &buf_3)?;
        if !out.iter().all(|val| val.is_finite()) {
            return Err("non-finite subsampling output".to_string());
        }
        Ok((out, frames_3))
    }
}
