//! RNN-T/TDT forward-backward lattice loss and per-speaker LoRA/QAT adapters (`WAPR-TDT-002`).

use std::collections::BTreeSet;

#[path = "tdt_lattice.rs"]
mod lattice;

pub use lattice::{rnnt_forward_backward, tdt_forward_backward, TdtLossOutput};

/// Per-speaker low-rank adaptation (LoRA) weights for transducer linear projections.
#[derive(Debug, Clone, PartialEq)]
pub struct TransducerLoraAdapter {
    /// Speaker identifier owning this adapter.
    pub speaker_id: String,
    rank: usize,
    /// LoRA scaling numerator (`scale = alpha / rank`).
    pub alpha: f32,
    in_dim: usize,
    out_dim: usize,
    /// Down-projection matrix `[in_dim * rank]` in row-major order.
    pub down: Vec<f32>,
    /// Up-projection matrix `[rank * out_dim]` in row-major order (zero-initialized).
    pub up: Vec<f32>,
}

impl TransducerLoraAdapter {
    /// Create a zero-output-at-step-0 per-speaker LoRA adapter (`up` zero-initialized).
    pub fn new(
        speaker_id: impl Into<String>,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self, &'static str> {
        let speaker_id = speaker_id.into();
        if speaker_id.is_empty() || in_dim == 0 || out_dim == 0 || rank == 0 {
            return Err("speaker_id must be non-empty and dimensions/rank must be positive");
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err("alpha must be finite and positive");
        }
        let seed = speaker_id.bytes().fold(0x811c_9dc5_u32, |acc, byte| {
            acc.wrapping_mul(0x0100_0193) ^ u32::from(byte)
        });
        let bound = (1.0 / in_dim as f32).sqrt();
        let down = (0..in_dim * rank)
            .map(|idx| {
                let mix = seed.wrapping_add((idx as u32).wrapping_mul(0x9e37_79b9));
                let unit = (mix % 2001) as f32 / 1000.0 - 1.0;
                unit * bound
            })
            .collect();
        Ok(Self {
            speaker_id,
            rank,
            alpha,
            in_dim,
            out_dim,
            down,
            up: vec![0.0_f32; rank * out_dim],
        })
    }

    /// Return the immutable low-rank bottleneck dimension.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Return the immutable input feature dimension.
    #[must_use]
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Return the immutable output feature dimension.
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Return the LoRA residual scaling factor `alpha / rank`.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Compute `base_out + (alpha / rank) * (input @ down @ up)`.
    ///
    /// Fails closed on dimension or weight-buffer mismatch.
    pub fn apply_residual(
        &self,
        input: &[f32],
        base_out: &[f32],
    ) -> Result<Vec<f32>, &'static str> {
        if input.len() != self.in_dim || base_out.len() != self.out_dim {
            return Err("input or base_out length does not match adapter dimensions");
        }
        if self.down.len() != self.in_dim * self.rank || self.up.len() != self.rank * self.out_dim {
            return Err("adapter weight buffer length mismatch");
        }
        let mut out = base_out.to_vec();
        let mut hidden = vec![0.0_f32; self.rank];
        for (&inp, down_row) in input.iter().zip(self.down.chunks_exact(self.rank)) {
            for (hid, &wt) in hidden.iter_mut().zip(down_row) {
                *hid += inp * wt;
            }
        }
        let scale = self.scale();
        for (&hid, up_row) in hidden.iter().zip(self.up.chunks_exact(self.out_dim)) {
            let scaled = hid * scale;
            for (dst, &wt) in out.iter_mut().zip(up_row) {
                *dst += scaled * wt;
            }
        }
        Ok(out)
    }
}

/// Symmetric per-group INT4 (`[-7, 7]`) straight-through fake quantization for QAT.
///
/// Fails closed if `group_size == 0` or any input weight is non-finite.
pub fn ste_int4_fake_quant(weight: &[f32], group_size: usize) -> Result<Vec<f32>, &'static str> {
    if group_size == 0 {
        return Err("group_size must be > 0");
    }
    if weight.iter().any(|val| !val.is_finite()) {
        return Err("weight must contain only finite values");
    }
    let mut out = Vec::with_capacity(weight.len());
    for group in weight.chunks(group_size) {
        let max_abs = group.iter().fold(0.0_f32, |acc, &val| acc.max(val.abs()));
        if max_abs <= f32::MIN_POSITIVE {
            out.resize(out.len() + group.len(), 0.0);
            continue;
        }
        let scale = max_abs / 7.0;
        for &val in group {
            out.push((val / scale).round().clamp(-7.0, 7.0) * scale);
        }
    }
    Ok(out)
}

/// Partition `(take_id, lesson_id)` pairs into lesson-disjoint `(train, holdout)` take IDs.
pub fn split_lesson_grouped_takes(
    takes: &[(&str, &str)],
    holdout_lessons: usize,
) -> Result<(Vec<String>, Vec<String>), &'static str> {
    let lessons: Vec<&str> = takes
        .iter()
        .map(|&(_, lesson)| lesson)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if holdout_lessons == 0 || holdout_lessons >= lessons.len() {
        return Err("holdout_lessons must be in 1..unique_lessons");
    }
    let holdout_set: BTreeSet<&str> = lessons
        .iter()
        .rev()
        .take(holdout_lessons)
        .copied()
        .collect();
    let (mut train, mut holdout) = (Vec::new(), Vec::new());
    for &(take_id, lesson_id) in takes {
        if holdout_set.contains(lesson_id) {
            holdout.push(take_id.to_string());
        } else {
            train.push(take_id.to_string());
        }
    }
    Ok((train, holdout))
}

#[cfg(test)]
#[path = "tdt_lora_tests.rs"]
mod tests;
