//! 128-bin NeMo/Parakeet-TDT log-mel spectrogram frontend (`WAPR-TDT-001`).

use core::f32::consts::PI;

#[path = "nemo_mel_dsp.rs"]
mod dsp;

/// Configuration for the NeMo/Parakeet-TDT log-mel frontend.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoMelConfig {
    /// Input audio sample rate in Hz.
    pub sample_rate: usize,
    /// FFT size (power of two >= 2).
    pub n_fft: usize,
    /// Analysis window length in samples (`1..=n_fft`).
    pub win_len: usize,
    /// Frame hop length in samples.
    pub hop_len: usize,
    /// Number of mel filterbank bins.
    pub n_mels: usize,
    /// Pre-emphasis coefficient in `[0.0, 1.0)`.
    pub preemph: f32,
    /// Additive guard before `ln(e + log_zero_guard)`.
    pub log_zero_guard: f32,
    /// Stabilizer added to per-feature std during normalization.
    pub norm_eps: f32,
    /// Minimum filterbank frequency in Hz.
    pub fmin: f32,
    /// Maximum filterbank frequency in Hz (`<= sample_rate / 2`).
    pub fmax: f32,
}

impl NemoMelConfig {
    /// Parakeet-TDT 128-bin log-mel preset (16 kHz, 512 FFT, 400 win, 160 hop).
    #[must_use]
    pub fn parakeet_128() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_len: 400,
            hop_len: 160,
            n_mels: 128,
            preemph: 0.97,
            log_zero_guard: 2.0_f32.powi(-24),
            norm_eps: 1e-5,
            fmin: 0.0,
            fmax: 8000.0,
        }
    }

    /// Validate all configuration invariants.
    pub fn validate(&self) -> Result<(), &'static str> {
        let dims = [self.sample_rate, self.hop_len, self.n_mels, self.win_len];
        if dims.contains(&0) || self.n_fft < 2 || !self.n_fft.is_power_of_two() {
            return Err("invalid sample_rate, hop_len, n_mels, win_len, or n_fft");
        }
        if self.win_len > self.n_fft {
            return Err("win_len must be <= n_fft");
        }
        self.validate_floats()
    }

    fn validate_floats(&self) -> Result<(), &'static str> {
        let floats = [
            self.preemph,
            self.log_zero_guard,
            self.norm_eps,
            self.fmin,
            self.fmax,
        ];
        if !floats.iter().all(|val| val.is_finite()) {
            return Err("config float fields must be finite");
        }
        if !(0.0..1.0).contains(&self.preemph) || self.log_zero_guard <= 0.0 || self.norm_eps <= 0.0
        {
            return Err("invalid preemph, log_zero_guard, or norm_eps");
        }
        let nyquist = 0.5 * self.sample_rate as f32;
        if self.fmin < 0.0 || self.fmax <= self.fmin || self.fmax > nyquist {
            return Err("frequency bounds must satisfy 0 <= fmin < fmax <= nyquist");
        }
        Ok(())
    }
}

impl Default for NemoMelConfig {
    fn default() -> Self {
        Self::parakeet_128()
    }
}

/// Precomputed NeMo/Parakeet-TDT log-mel spectrogram extractor.
#[derive(Debug, Clone)]
pub struct NemoMelExtractor {
    config: NemoMelConfig,
    window: Vec<f32>,
    filterbank: Vec<f32>,
}

impl NemoMelExtractor {
    /// Build an extractor with periodic Hann window and Slaney mel filterbank.
    pub fn new(config: NemoMelConfig) -> Result<Self, &'static str> {
        config.validate()?;
        let denom = config.win_len as f32;
        let window = (0..config.win_len)
            .map(|idx| 0.5 - 0.5 * (2.0 * PI * idx as f32 / denom).cos())
            .collect();
        let filterbank = dsp::build_slaney_filterbank(&config);
        Ok(Self {
            config,
            window,
            filterbank,
        })
    }

    /// Return the active frontend configuration.
    #[must_use]
    pub fn config(&self) -> &NemoMelConfig {
        &self.config
    }

    /// Return the flattened `[n_mels * (n_fft / 2 + 1)]` Slaney mel filterbank.
    #[must_use]
    pub fn filterbank(&self) -> &[f32] {
        &self.filterbank
    }

    /// Compute unnormalized log-mel features in `[n_frames * n_mels]` row-major layout.
    pub fn extract_raw(&self, samples: &[f32]) -> Result<(Vec<f32>, usize), &'static str> {
        if samples.is_empty() || samples.iter().any(|val| !val.is_finite()) {
            return Err("samples must be non-empty and finite");
        }
        let cfg = &self.config;
        let padded = dsp::preemphasis_and_pad(samples, cfg.preemph, cfg.n_fft / 2);
        let n_frames = 1 + (padded.len() - cfg.n_fft) / cfg.hop_len;
        let (n_bins, left) = (cfg.n_fft / 2 + 1, (cfg.n_fft - cfg.win_len) / 2);
        let mut features = vec![0.0_f32; n_frames * cfg.n_mels];
        let mut real = vec![0.0_f32; cfg.n_fft];
        let mut imag = vec![0.0_f32; cfg.n_fft];
        let mut power = vec![0.0_f64; n_bins];
        for (frame_idx, out_row) in features.chunks_exact_mut(cfg.n_mels).enumerate() {
            let start = frame_idx * cfg.hop_len + left;
            real.fill(0.0);
            imag.fill(0.0);
            for (dst, (&sig, &win)) in real[left..left + cfg.win_len]
                .iter_mut()
                .zip(padded[start..start + cfg.win_len].iter().zip(&self.window))
            {
                *dst = sig * win;
            }
            dsp::fft_radix2_in_place(&mut real, &mut imag);
            for (slot, (&re, &im)) in power.iter_mut().zip(real.iter().zip(&imag)) {
                let re64 = f64::from(re);
                let im64 = f64::from(im);
                *slot = re64 * re64 + im64 * im64;
            }
            for (fb_row, slot) in self.filterbank.chunks_exact(n_bins).zip(out_row.iter_mut()) {
                let energy: f64 = fb_row
                    .iter()
                    .zip(&power)
                    .filter(|&(&wt, _)| wt != 0.0)
                    .map(|(&wt, &pw)| f64::from(wt) * pw)
                    .sum();
                *slot = (energy + f64::from(cfg.log_zero_guard)).ln() as f32;
            }
        }
        Ok((features, n_frames))
    }

    /// Compute normalized log-mel features in `[n_frames * n_mels]` row-major layout.
    pub fn extract(&self, samples: &[f32]) -> Result<(Vec<f32>, usize), &'static str> {
        let (mut features, n_frames) = self.extract_raw(samples)?;
        dsp::normalize_per_feature(
            &mut features,
            n_frames,
            self.config.n_mels,
            self.config.norm_eps,
        );
        Ok((features, n_frames))
    }
}

#[cfg(test)]
#[path = "nemo_mel_tests.rs"]
mod tests;
