//! 8x depthwise-separable 2D convolutional subsampling for FastConformer (`WAPR-TDT-001`).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use super::sqrt_f32;

const KERNEL_SIZE: usize = 3;
const KERNEL_AREA: usize = KERNEL_SIZE * KERNEL_SIZE;

#[derive(Debug, Clone)]
pub(crate) struct LinearLayer {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl LinearLayer {
    pub(crate) fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let scale = 1.0 / sqrt_f32(in_dim.max(1) as f32);
        Self {
            weight: init_weights(out_dim * in_dim, scale, seed),
            bias: vec![0.0; out_dim],
            in_dim,
            out_dim,
        }
    }

    pub(crate) fn apply(&self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity((input.len() / self.in_dim) * self.out_dim);
        for row in input.chunks_exact(self.in_dim) {
            for (w_row, &bia) in self.weight.chunks_exact(self.in_dim).zip(&self.bias) {
                let acc: f32 = row.iter().zip(w_row).map(|(&lhs, &rhs)| lhs * rhs).sum();
                out.push(acc + bia);
            }
        }
        out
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

#[derive(Debug, Clone)]
struct DwSepConv2dStage {
    in_channels: usize,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    pw_proj: LinearLayer,
}

impl DwSepConv2dStage {
    fn new(in_channels: usize, out_channels: usize, seed: u64) -> Self {
        let scale = 1.0 / sqrt_f32(KERNEL_AREA as f32);
        Self {
            in_channels,
            dw_weight: init_weights(in_channels * KERNEL_AREA, scale, seed),
            dw_bias: vec![0.0; in_channels],
            pw_proj: LinearLayer::new(in_channels, out_channels, seed.wrapping_add(17)),
        }
    }

    fn forward(&self, input: &[f32], n_frames: usize, n_freq: usize) -> (Vec<f32>, usize, usize) {
        let (out_frames, out_freq) = (n_frames.div_ceil(2), n_freq.div_ceil(2));
        let mut dw_out = Vec::with_capacity(out_frames * out_freq * self.in_channels);
        for out_t in 0..out_frames {
            for out_f in 0..out_freq {
                self.convolve_pixel(input, n_frames, n_freq, out_t, out_f, &mut dw_out);
            }
        }
        let mut pw_out = self.pw_proj.apply(&dw_out);
        for val in &mut pw_out {
            *val = val.max(0.0);
        }
        (pw_out, out_frames, out_freq)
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
            let mut acc = self.dw_bias.get(ch_idx).copied().unwrap_or(0.0);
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
                    let sample = input.get(in_pos).copied().unwrap_or(0.0);
                    let weight = self.dw_weight.get(w_pos).copied().unwrap_or(0.0);
                    acc += sample * weight;
                }
            }
            out.push(acc);
        }
    }
}

/// Three stride-2 depthwise-separable 2D conv stages (`T -> ceil(T / 8)`) plus linear projection.
#[derive(Debug, Clone)]
pub struct ConvSubsampling8x {
    n_mels: usize,
    d_model: usize,
    stages: [DwSepConv2dStage; 3],
    out_proj: LinearLayer,
}

impl ConvSubsampling8x {
    /// Construct an 8x convolutional subsampling frontend mapping `n_mels` to `d_model`.
    ///
    /// # Errors
    /// Returns an error if `n_mels == 0` or `d_model == 0`.
    pub fn new(n_mels: usize, d_model: usize) -> Result<Self, &'static str> {
        if n_mels == 0 || d_model == 0 {
            return Err("n_mels and d_model must be > 0");
        }
        let conv_ch = d_model.min(256);
        let stages = [
            DwSepConv2dStage::new(1, conv_ch, 101),
            DwSepConv2dStage::new(conv_ch, conv_ch, 202),
            DwSepConv2dStage::new(conv_ch, conv_ch, 303),
        ];
        let out_proj = LinearLayer::new(n_mels.div_ceil(8) * conv_ch, d_model, 404);
        Ok(Self {
            n_mels,
            d_model,
            stages,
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

    /// Run 3 stride-2 depthwise-separable conv stages and project each frame to `d_model`.
    ///
    /// # Errors
    /// Returns an error if `n_frames == 0` or `mel.len() != n_frames * n_mels`.
    pub fn forward(&self, mel: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize), &'static str> {
        let expected = n_frames
            .checked_mul(self.n_mels)
            .ok_or("mel length overflow")?;
        if n_frames == 0 || mel.len() != expected {
            return Err("mel length must equal n_frames * n_mels with n_frames > 0");
        }
        let (buf_1, frames_1, freq_1) = self.stages[0].forward(mel, n_frames, self.n_mels);
        let (buf_2, frames_2, freq_2) = self.stages[1].forward(&buf_1, frames_1, freq_1);
        let (buf_3, frames_3, _freq_3) = self.stages[2].forward(&buf_2, frames_2, freq_2);
        Ok((self.out_proj.apply(&buf_3), frames_3))
    }
}
