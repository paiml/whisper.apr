//! Pure-Rust DSP kernels for `nemo_mel`: Slaney filterbank, radix-2 FFT, normalization.

use core::f32::consts::PI;

use super::NemoMelConfig;

const F_SP: f32 = 200.0 / 3.0;
const MIN_LOG_HZ: f32 = 1000.0;
const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
const LOG_STEP: f32 = 0.068_751_78; // ln(6.4) / 27.0

fn hz_to_mel(hz: f32) -> f32 {
    if hz < MIN_LOG_HZ {
        hz / F_SP
    } else {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOG_STEP
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    if mel < MIN_LOG_MEL {
        mel * F_SP
    } else {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * LOG_STEP).exp()
    }
}

pub(super) fn build_slaney_filterbank(cfg: &NemoMelConfig) -> Vec<f32> {
    let (n_bins, points) = (cfg.n_fft / 2 + 1, cfg.n_mels + 2);
    let (mel_min, mel_max) = (hz_to_mel(cfg.fmin), hz_to_mel(cfg.fmax));
    let edges: Vec<f32> = (0..points)
        .map(|idx| {
            let frac = idx as f32 / (points - 1) as f32;
            mel_to_hz(mel_min + frac * (mel_max - mel_min))
        })
        .collect();
    let bin_hz = cfg.sample_rate as f32 / cfg.n_fft as f32;
    let mut bank = vec![0.0_f32; cfg.n_mels * n_bins];
    for (mel_idx, row) in bank.chunks_exact_mut(n_bins).enumerate() {
        let (lo, mid, hi) = (edges[mel_idx], edges[mel_idx + 1], edges[mel_idx + 2]);
        let enorm = 2.0 / (hi - lo).max(f32::EPSILON);
        for (bin_idx, slot) in row.iter_mut().enumerate() {
            let freq = bin_idx as f32 * bin_hz;
            let up = (freq - lo) / (mid - lo).max(f32::EPSILON);
            let dn = (hi - freq) / (hi - mid).max(f32::EPSILON);
            *slot = up.min(dn).max(0.0) * enorm;
        }
    }
    bank
}

pub(super) fn preemphasis_and_pad(samples: &[f32], preemph: f32, pad: usize) -> Vec<f32> {
    let mut padded = vec![0.0_f32; samples.len() + 2 * pad];
    padded[pad] = samples[0];
    for (dst, pair) in padded[pad + 1..pad + samples.len()]
        .iter_mut()
        .zip(samples.windows(2))
    {
        *dst = pair[1] - preemph * pair[0];
    }
    padded
}

pub(super) fn fft_radix2_in_place(real: &mut [f32], imag: &mut [f32]) {
    let len = real.len();
    let shift = usize::BITS - len.trailing_zeros();
    for idx in 0..len {
        let rev = idx.reverse_bits() >> shift;
        if idx < rev {
            real.swap(idx, rev);
            imag.swap(idx, rev);
        }
    }
    let mut stage = 2;
    while stage <= len {
        let (half, step) = (stage / 2, -2.0 * PI / stage as f32);
        for start in (0..len).step_by(stage) {
            for off in 0..half {
                let (tw_im, tw_re) = (step * off as f32).sin_cos();
                let (even, odd) = (start + off, start + off + half);
                let prod_re = tw_re * real[odd] - tw_im * imag[odd];
                let prod_im = tw_re * imag[odd] + tw_im * real[odd];
                real[odd] = real[even] - prod_re;
                imag[odd] = imag[even] - prod_im;
                real[even] += prod_re;
                imag[even] += prod_im;
            }
        }
        stage <<= 1;
    }
}

pub(super) fn normalize_per_feature(
    features: &mut [f32],
    n_frames: usize,
    n_mels: usize,
    eps: f32,
) {
    if n_frames <= 1 || n_mels == 0 {
        features.fill(0.0);
        return;
    }
    let safe_eps = if eps.is_finite() && eps > 0.0 {
        f64::from(eps)
    } else {
        1e-10
    };
    let inv_n = 1.0 / n_frames as f64;
    let inv_ddof = 1.0 / (n_frames - 1) as f64;
    for mel_idx in 0..n_mels {
        let mean = features
            .chunks_exact(n_mels)
            .map(|row| f64::from(row[mel_idx]))
            .sum::<f64>()
            * inv_n;
        let var = features
            .chunks_exact(n_mels)
            .map(|row| (f64::from(row[mel_idx]) - mean).powi(2))
            .sum::<f64>()
            * inv_ddof;
        let inv_std = 1.0 / (var.max(0.0).sqrt() + safe_eps);
        for row in features.chunks_exact_mut(n_mels) {
            row[mel_idx] = ((f64::from(row[mel_idx]) - mean) * inv_std) as f32;
        }
    }
}
