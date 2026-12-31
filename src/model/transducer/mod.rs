//! Token-and-Duration Transducer (TDT) greedy decoder (`WAPR-TDT-001`).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
#[cfg(feature = "std")]
pub mod hotwords;
#[cfg(feature = "std")]
pub mod int4_linear;
#[cfg(feature = "std")]
pub mod joint;
#[cfg(feature = "std")]
mod lstm;
#[cfg(feature = "std")]
pub mod parakeet_loader;
#[cfg(feature = "std")]
pub mod parakeet_runtime;
#[cfg(feature = "std")]
pub mod windowing;

/// Configuration for Token-and-Duration Transducer (TDT) decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct TransducerConfig {
    /// Vocabulary size including the blank token.
    pub vocab_size: usize,
    /// Token ID representing the transducer blank symbol.
    pub blank_id: u32,
    /// Allowed frame-skip durations predicted by the TDT duration head.
    pub durations: Vec<usize>,
    /// Maximum non-blank emissions allowed on a single encoder frame.
    pub max_symbols_per_step: usize,
    /// Duration of one subsampled encoder frame in seconds.
    pub frame_shift_secs: f32,
    /// Maximum allowed positive hotword logit bias (`B_max >= 0`, finite).
    pub max_hotword_bias: f32,
}

impl TransducerConfig {
    /// Default configuration for Parakeet-TDT-v3 (8x subsampling at 10ms hop).
    #[must_use]
    pub fn parakeet_tdt_v3() -> Self {
        Self {
            vocab_size: 8193,
            blank_id: 8192,
            durations: vec![0, 1, 2, 3, 4],
            max_symbols_per_step: 10,
            frame_shift_secs: 0.08,
            max_hotword_bias: 5.0,
        }
    }

    /// Validate all configuration invariants before decoding.
    pub fn validate(&self) -> Result<(), &'static str> {
        let blank_idx = usize::try_from(self.blank_id).map_err(|_| "blank_id out of range")?;
        if self.vocab_size == 0 || blank_idx >= self.vocab_size {
            return Err("vocab_size must be > 0 and blank_id < vocab_size");
        }
        if self.durations.is_empty() || self.max_symbols_per_step == 0 {
            return Err("durations must be non-empty and max_symbols_per_step > 0");
        }
        if !self.frame_shift_secs.is_finite() || self.frame_shift_secs <= 0.0 {
            return Err("frame_shift_secs must be finite and > 0");
        }
        if !self.max_hotword_bias.is_finite() || self.max_hotword_bias < 0.0 {
            return Err("max_hotword_bias must be finite and >= 0");
        }
        Ok(())
    }
}

/// A single non-blank token emitted by [`TdtDecoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransducerToken {
    /// Emitted non-blank vocabulary token ID.
    pub token_id: u32,
    /// Inclusive start encoder frame index.
    pub start_frame: usize,
    /// Exclusive end encoder frame index (`start_frame <= end_frame`).
    pub end_frame: usize,
    /// Log-probability of the emitted token at the decoding step.
    pub log_prob: f32,
}

impl TransducerToken {
    /// Start timestamp in seconds for the given `frame_shift` (seconds per frame).
    #[must_use]
    pub fn start_secs(&self, frame_shift: f32) -> f32 {
        self.start_frame as f32 * frame_shift
    }

    /// End timestamp in seconds for the given `frame_shift` (seconds per frame).
    #[must_use]
    pub fn end_secs(&self, frame_shift: f32) -> f32 {
        self.end_frame as f32 * frame_shift
    }
}

/// Optional hotword logit-bias callback applied strictly to non-blank logits.
pub type HotwordBiasFn<'a> = &'a mut dyn FnMut(&mut [f32], &[u32]);

/// Greedy Token-and-Duration Transducer (TDT) decoder.
#[derive(Debug, Clone, Copy, Default)]
pub struct TdtDecoder;

impl TdtDecoder {
    /// Run deterministic greedy TDT decoding over `n_frames` encoder frames.
    ///
    /// `joint_step(frame, emitted_ids)` returns `(token_logits, duration_logits)`.
    /// Optional `hotword_bias` is applied strictly to non-blank logits (blank is restored).
    pub fn decode_greedy<F>(
        config: &TransducerConfig,
        n_frames: usize,
        mut joint_step: F,
        mut hotword_bias: Option<HotwordBiasFn<'_>>,
    ) -> Result<Vec<TransducerToken>, &'static str>
    where
        F: FnMut(usize, &[u32]) -> Result<(Vec<f32>, Vec<f32>), &'static str>,
    {
        config.validate()?;
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let blank_idx = usize::try_from(config.blank_id).map_err(|_| "blank_id out of range")?;
        let max_syms = config.max_symbols_per_step;
        let (mut tokens, mut emitted_ids) = (Vec::new(), Vec::new());
        let (mut frame, mut symbols) = (0_usize, 0_usize);
        while frame < n_frames {
            let (mut token_logits, duration_logits) = joint_step(frame, &emitted_ids)?;
            if token_logits.len() != config.vocab_size
                || duration_logits.len() != config.durations.len()
            {
                return Err("joint_step logits length mismatch");
            }
            if let Some(hook) = hotword_bias.as_deref_mut() {
                apply_bias(
                    &mut token_logits,
                    blank_idx,
                    config.max_hotword_bias,
                    &emitted_ids,
                    hook,
                );
            }
            let token_idx = argmax(&token_logits)?;
            let dur_idx = argmax(&duration_logits)?;
            let &duration = config.durations.get(dur_idx).ok_or("bad duration index")?;
            let token_id = u32::try_from(token_idx).map_err(|_| "token_id exceeds u32")?;

            if token_id == config.blank_id {
                frame = frame.saturating_add(duration.max(1)).min(n_frames);
                symbols = 0;
            } else {
                let end_frame = frame.saturating_add(duration.max(1)).min(n_frames);
                tokens.push(TransducerToken {
                    token_id,
                    start_frame: frame,
                    end_frame,
                    log_prob: log_prob_at(&token_logits, token_idx),
                });
                emitted_ids.push(token_id);
                (frame, symbols) = step_frame(frame, duration, symbols, max_syms, n_frames);
            }
        }
        Ok(tokens)
    }
}

fn apply_bias(
    logits: &mut [f32],
    blank_idx: usize,
    max_bias: f32,
    emitted: &[u32],
    hook: &mut dyn FnMut(&mut [f32], &[u32]),
) {
    let original = logits.to_vec();
    hook(logits, emitted);
    for (idx, (slot, &orig)) in logits.iter_mut().zip(&original).enumerate() {
        if idx == blank_idx {
            *slot = orig;
        } else {
            let delta = *slot - orig;
            let clamped = if delta.is_nan() {
                0.0
            } else {
                delta.clamp(0.0, max_bias)
            };
            *slot = orig + clamped;
        }
    }
}

fn step_frame(frame: usize, dur: usize, syms: usize, max: usize, lim: usize) -> (usize, usize) {
    if dur > 0 {
        return (frame.saturating_add(dur).min(lim), 0);
    }
    let next_syms = syms.saturating_add(1);
    if next_syms >= max {
        (frame.saturating_add(1).min(lim), 0)
    } else {
        (frame, next_syms)
    }
}

fn argmax(logits: &[f32]) -> Result<usize, &'static str> {
    let (mut best_idx, mut best_val) = (0_usize, f32::NEG_INFINITY);
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            return Err("NaN encountered in logits");
        }
        if val > best_val {
            (best_idx, best_val) = (idx, val);
        }
    }
    Ok(best_idx)
}

#[cfg(feature = "std")]
fn log_prob_at(logits: &[f32], idx: usize) -> f32 {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let Some(&best) = logits.get(idx).filter(|_| max_val.is_finite()) else {
        return f32::NEG_INFINITY;
    };
    let sum_exp: f32 = logits.iter().map(|&val| (val - max_val).exp()).sum();
    (best - max_val) - sum_exp.ln()
}

#[cfg(not(feature = "std"))]
fn log_prob_at(logits: &[f32], idx: usize) -> f32 {
    logits.get(idx).copied().unwrap_or(f32::NEG_INFINITY)
}
#[cfg(all(test, feature = "std"))]
mod joint_tests;
#[cfg(test)]
mod tdt_tests;
