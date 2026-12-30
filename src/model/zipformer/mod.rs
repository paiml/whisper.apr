//! Zipformer2 multi-scale U-Net acoustic encoder (`WAPR-WASM-001`).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// Configuration for the Zipformer2 multi-scale acoustic encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct ZipformerConfig {
    /// Number of input mel-spectrogram frequency bins.
    pub n_mels: usize,
    /// Hidden model dimension (`d_model`).
    pub d_model: usize,
    /// Per-stage temporal downsampling factors for the U-Net stack.
    pub downsampling_factors: Vec<usize>,
    /// Output frame shift in seconds after initial 2x subsampling.
    pub frame_shift_secs: f32,
}

impl ZipformerConfig {
    /// Streaming small configuration matching Apache-2.0 `k2-fsa/icefall` layout.
    #[must_use]
    pub fn icefall_streaming_small() -> Self {
        Self {
            n_mels: 80,
            d_model: 256,
            downsampling_factors: vec![1, 2, 4, 8, 4, 2],
            frame_shift_secs: 0.04,
        }
    }

    /// Compact configuration for fast deterministic unit tests.
    #[must_use]
    pub fn tiny_test() -> Self {
        Self {
            n_mels: 16,
            d_model: 16,
            downsampling_factors: vec![1, 2, 4, 2],
            frame_shift_secs: 0.04,
        }
    }

    /// Validate architectural invariants.
    ///
    /// # Errors
    /// Returns an error if dimensions are zero or overflow, `downsampling_factors` is empty
    /// or contains zero, or `frame_shift_secs` is not finite and positive.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.n_mels == 0 || self.d_model == 0 {
            return Err("n_mels and d_model must be > 0");
        }
        let _ = self
            .n_mels
            .checked_mul(self.d_model)
            .ok_or("n_mels * d_model overflow")?;
        let _ = self
            .d_model
            .checked_mul(self.d_model)
            .ok_or("d_model * d_model overflow")?;
        if self.downsampling_factors.is_empty() || self.downsampling_factors.contains(&0) {
            return Err("downsampling_factors must be non-empty and all >= 1");
        }
        if !self.frame_shift_secs.is_finite() || self.frame_shift_secs <= 0.0 {
            return Err("frame_shift_secs must be finite and > 0");
        }
        Ok(())
    }
}

/// Zipformer2 SwooshR activation: `ln(1 + exp(x - 1)) - 0.08 * x - 0.31326168`.
#[must_use]
pub fn swoosh_r(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    softplus_f32(x - 1.0) - 0.08 * x - 0.313_261_68
}

/// Zipformer2 SwooshL activation: `ln(1 + exp(x - 4)) - 0.08 * x - 0.035`.
#[must_use]
pub fn swoosh_l(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    softplus_f32(x - 4.0) - 0.08 * x - 0.035
}

/// Zipformer2 multi-scale U-Net acoustic encoder.
#[derive(Debug, Clone)]
pub struct ZipformerEncoder {
    cfg: ZipformerConfig,
    stem: Vec<f32>,
    stages: Vec<Vec<f32>>,
}

impl ZipformerEncoder {
    /// Build a [`ZipformerEncoder`] from a validated [`ZipformerConfig`].
    ///
    /// # Errors
    /// Returns an error if `cfg` fails validation or weight dimensions overflow.
    pub fn new(cfg: ZipformerConfig) -> Result<Self, &'static str> {
        cfg.validate()?;
        let stem = init_weights(cfg.n_mels, cfg.d_model, 0x5A1F_0001)?;
        let mut stages = Vec::with_capacity(cfg.downsampling_factors.len());
        for idx in 0..cfg.downsampling_factors.len() {
            stages.push(init_weights(
                cfg.d_model,
                cfg.d_model,
                0x5A1F_0100_u64.wrapping_add(idx as u64),
            )?);
        }
        Ok(Self { cfg, stem, stages })
    }

    /// Return the encoder configuration.
    #[must_use]
    pub fn config(&self) -> &ZipformerConfig {
        &self.cfg
    }

    /// Exact output frame count after initial 2x Conv2d subsampling (`ceil(mel_frames / 2)`).
    #[must_use]
    pub fn output_frames(&self, mel_frames: usize) -> usize {
        mel_frames.div_ceil(2)
    }

    /// Encode `[T, n_mels]` mel frames into `[ceil(T / 2), d_model]`.
    ///
    /// # Errors
    /// Returns an error if `mel` is empty, any frame width differs from `n_mels`,
    /// any input value is non-finite, or an intermediate activation overflows to non-finite.
    pub fn forward(&self, mel: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, &'static str> {
        if mel.is_empty() || mel.iter().any(|frame| frame.len() != self.cfg.n_mels) {
            return Err("mel must be non-empty with every frame width == n_mels");
        }
        if mel.iter().flatten().any(|val| !val.is_finite()) {
            return Err("mel input contains non-finite values");
        }
        let out_len = self.output_frames(mel.len());
        let (n_mels, dim) = (self.cfg.n_mels, self.cfg.d_model);
        let mut hidden = project_swoosh(&avg_pool(mel, 2), &self.stem, (n_mels, dim))?;
        for (stage_idx, &factor) in self.cfg.downsampling_factors.iter().enumerate() {
            let pooled = avg_pool(&hidden, factor);
            let proj = project_swoosh(&pooled, &self.stages[stage_idx], (dim, dim))?;
            add_residual_checked(&mut hidden, &linear_upsample(&proj, out_len))?;
        }
        Ok(hidden)
    }
}

fn add_residual_checked(dst: &mut [Vec<f32>], src: &[Vec<f32>]) -> Result<(), &'static str> {
    for (dst_f, src_f) in dst.iter_mut().zip(src) {
        for (d, &s) in dst_f.iter_mut().zip(src_f) {
            *d += s;
            if !d.is_finite() {
                return Err("non-finite residual activation");
            }
        }
    }
    Ok(())
}

fn avg_pool(frames: &[Vec<f32>], factor: usize) -> Vec<Vec<f32>> {
    if factor <= 1 || frames.is_empty() {
        return frames.to_vec();
    }
    let dim = frames.first().map_or(0, Vec::len);
    frames
        .chunks(factor)
        .map(|chunk| {
            let inv = 1.0 / (chunk.len() as f32);
            (0..dim)
                .map(|ch| chunk.iter().map(|fr| fr[ch]).sum::<f32>() * inv)
                .collect()
        })
        .collect()
}

fn project_swoosh(
    frames: &[Vec<f32>],
    wgt: &[f32],
    dims: (usize, usize),
) -> Result<Vec<Vec<f32>>, &'static str> {
    let (in_dim, out_dim) = dims;
    let expected = out_dim.checked_mul(in_dim).ok_or("weight size overflow")?;
    if in_dim == 0 || wgt.len() != expected {
        return Err("weight buffer size mismatch");
    }
    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        let mut out_frame = Vec::with_capacity(out_dim);
        for row in wgt.chunks_exact(in_dim) {
            let dot: f32 = frame.iter().zip(row).map(|(&val, &wt)| val * wt).sum();
            let act = swoosh_r(dot);
            if !act.is_finite() {
                return Err("non-finite SwooshR activation");
            }
            out_frame.push(act);
        }
        out.push(out_frame);
    }
    Ok(out)
}

fn linear_upsample(frames: &[Vec<f32>], target_len: usize) -> Vec<Vec<f32>> {
    if target_len == 0 {
        return Vec::new();
    }
    let src_len = frames.len();
    if src_len == target_len {
        return frames.to_vec();
    }
    if src_len <= 1 {
        return vec![frames.first().cloned().unwrap_or_default(); target_len];
    }
    let scale = ((src_len - 1) as f32) / ((target_len - 1).max(1) as f32);
    (0..target_len)
        .map(|dst_idx| {
            let pos = (dst_idx as f32) * scale;
            let lo = (pos as usize).min(src_len - 1);
            let hi = lo.saturating_add(1).min(src_len - 1);
            let frac = (pos - (lo as f32)).clamp(0.0, 1.0);
            frames[lo]
                .iter()
                .zip(&frames[hi])
                .map(|(&lhs, &rhs)| lhs * (1.0 - frac) + rhs * frac)
                .collect()
        })
        .collect()
}

fn init_weights(in_dim: usize, out_dim: usize, seed: u64) -> Result<Vec<f32>, &'static str> {
    if in_dim == 0 || out_dim == 0 {
        return Err("weight dimensions must be > 0");
    }
    let total = out_dim.checked_mul(in_dim).ok_or("weight size overflow")?;
    let (scale, mut st) = (0.25 / (in_dim as f32), seed.wrapping_mul(0x9E37_79B9) | 1);
    let mut weights = Vec::with_capacity(total);
    for _ in 0..total {
        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        weights.push(((((st >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0) * scale);
    }
    Ok(weights)
}

#[cfg(feature = "std")]
fn softplus_f32(val: f32) -> f32 {
    if val.is_nan() {
        return f32::NAN;
    }
    if val > 20.0 {
        return val;
    }
    if val < -20.0 {
        return val.exp();
    }
    if val >= 0.0 {
        val + (-val).exp().ln_1p()
    } else {
        val.exp().ln_1p()
    }
}

#[cfg(not(feature = "std"))]
fn exp_f32_no_std(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= -87.0 {
        return 0.0;
    }
    if x >= 88.0 {
        return f32::INFINITY;
    }
    const INV_LN2: f32 = 1.442_695_04_f32;
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;
    let kf = x * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let r = (x - (k as f32) * LN2_HI) - (k as f32) * LN2_LO;
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * ((1.0 / 6.0)
                    + r * ((1.0 / 24.0) + r * ((1.0 / 120.0) + r * (1.0 / 720.0))))));
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    poly * pow2
}

#[cfg(not(feature = "std"))]
fn softplus_f32(val: f32) -> f32 {
    if val.is_nan() {
        return f32::NAN;
    }
    if val > 20.0 {
        return val;
    }
    if val < -20.0 {
        return exp_f32_no_std(val);
    }
    let (base, arg) = if val >= 0.0 { (val, -val) } else { (0.0, val) };
    let exp_v = exp_f32_no_std(arg);
    let ratio = exp_v / (2.0 + exp_v);
    let sq = ratio * ratio;
    base + 2.0
        * ratio
        * (1.0 + sq * (0.333_333_34 + sq * (0.2 + sq * (0.142_857_15 + sq * 0.111_111_11))))
}

#[cfg(test)]
mod tests;
