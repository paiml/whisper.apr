//! Token-and-Duration Transducer (TDT) joint network, LoRA adapter, and LSTM predictor (`WAPR-TDT-001`).

use super::int4_linear::Int4LinearBlock;
pub use super::lstm::{LstmLayer, LstmPredictor, LstmState};

/// Low-Rank Adaptation (`LoRA`) residual adapter computing `(alpha / rank) * B(A(x))`.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtLoraAdapter {
    a_weight: Vec<f32>,
    b_weight: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    alpha: f32,
}

impl TdtLoraAdapter {
    /// Construct a validated [`TdtLoraAdapter`] (`a_weight: [rank, in_dim]`, `b_weight: [out_dim, rank]`).
    ///
    /// # Errors
    /// Fails on zero dimensions, invalid `alpha`, length mismatch, overflow, or non-finite weights.
    pub fn new(
        a_weight: Vec<f32>,
        b_weight: Vec<f32>,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
    ) -> Result<Self, &'static str> {
        if in_dim == 0 || out_dim == 0 || rank == 0 {
            return Err("LoRA in_dim, out_dim, and rank must be > 0");
        }
        if !alpha.is_finite() || alpha < 0.0 {
            return Err("LoRA alpha must be finite and >= 0");
        }
        let a_len = rank.checked_mul(in_dim).ok_or("LoRA A matrix overflow")?;
        let b_len = out_dim.checked_mul(rank).ok_or("LoRA B matrix overflow")?;
        if a_weight.len() != a_len || b_weight.len() != b_len {
            return Err("LoRA A or B weight length mismatch");
        }
        if !a_weight.iter().all(|val| val.is_finite())
            || !b_weight.iter().all(|val| val.is_finite())
        {
            return Err("non-finite LoRA weight");
        }
        Ok(Self {
            a_weight,
            b_weight,
            in_dim,
            out_dim,
            rank,
            alpha,
        })
    }

    /// Scaling factor `alpha / rank`.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Compute `(alpha / rank) * B(A(input))`.
    ///
    /// # Errors
    /// Fails on input length mismatch or non-finite input/output values.
    pub fn apply(&self, input: &[f32]) -> Result<Vec<f32>, &'static str> {
        if input.len() != self.in_dim {
            return Err("LoRA input length mismatch");
        }
        if !input.iter().all(|val| val.is_finite()) {
            return Err("non-finite LoRA input");
        }
        let mut hidden = Vec::with_capacity(self.rank);
        for row in self.a_weight.chunks_exact(self.in_dim) {
            let acc: f32 = row.iter().zip(input).map(|(&lhs, &rhs)| lhs * rhs).sum();
            if !acc.is_finite() {
                return Err("non-finite LoRA intermediate activation");
            }
            hidden.push(acc);
        }
        let scale = self.scale();
        let mut out = Vec::with_capacity(self.out_dim);
        for row in self.b_weight.chunks_exact(self.rank) {
            let acc: f32 = row.iter().zip(&hidden).map(|(&lhs, &rhs)| lhs * rhs).sum();
            let scaled = acc * scale;
            if !scaled.is_finite() {
                return Err("non-finite LoRA output");
            }
            out.push(scaled);
        }
        Ok(out)
    }
}

/// Token-and-Duration Transducer (TDT) joint network with INT4 linear blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtJointNetwork {
    enc_proj: Int4LinearBlock,
    pred_proj: Int4LinearBlock,
    out_proj: Int4LinearBlock,
    vocab_size: usize,
    num_durations: usize,
}

impl TdtJointNetwork {
    /// Construct a [`TdtJointNetwork`] and verify projection dimensions.
    ///
    /// # Errors
    /// Fails if projection dims mismatch or `out_proj.out_dim() != vocab_size + num_durations`.
    pub fn new(
        enc_proj: Int4LinearBlock,
        pred_proj: Int4LinearBlock,
        out_proj: Int4LinearBlock,
        vocab_size: usize,
        num_durations: usize,
    ) -> Result<Self, &'static str> {
        if vocab_size == 0 || num_durations == 0 {
            return Err("vocab_size and num_durations must be > 0");
        }
        if enc_proj.out_dim() != pred_proj.out_dim() || out_proj.in_dim() != enc_proj.out_dim() {
            return Err("joint projection dimension mismatch");
        }
        let total = vocab_size
            .checked_add(num_durations)
            .ok_or("joint output dimension overflow")?;
        if out_proj.out_dim() != total {
            return Err("out_proj out_dim must equal vocab_size + num_durations");
        }
        Ok(Self {
            enc_proj,
            pred_proj,
            out_proj,
            vocab_size,
            num_durations,
        })
    }

    /// Vocabulary size (token logit count).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of TDT duration classes (duration logit count).
    #[must_use]
    pub const fn num_durations(&self) -> usize {
        self.num_durations
    }

    /// Project an encoder frame (`[d_model] -> [joint_dim]`).
    ///
    /// # Errors
    /// Fails on input length mismatch or non-finite values.
    pub fn project_encoder(&self, enc_frame: &[f32]) -> Result<Vec<f32>, &'static str> {
        self.enc_proj.matvec(enc_frame)
    }

    /// Project a predictor output (`[pred_dim] -> [joint_dim]`).
    ///
    /// # Errors
    /// Fails on input length mismatch or non-finite values.
    pub fn project_predictor(&self, pred_out: &[f32]) -> Result<Vec<f32>, &'static str> {
        self.pred_proj.matvec(pred_out)
    }

    /// Combine projected encoder and predictor hidden vectors via `ReLU(enc_h + pred_h)`.
    ///
    /// # Errors
    /// Fails on length mismatch or non-finite activations.
    pub fn combine_projected(enc_h: &[f32], pred_h: &[f32]) -> Result<Vec<f32>, &'static str> {
        if enc_h.len() != pred_h.len() {
            return Err("joint projected vector length mismatch");
        }
        let mut combined = Vec::with_capacity(enc_h.len());
        for (&enc_val, &pred_val) in enc_h.iter().zip(pred_h.iter()) {
            let sum = enc_val + pred_val;
            if !sum.is_finite() {
                return Err("non-finite joint hidden activation");
            }
            combined.push(if sum > 0.0 { sum } else { 0.0 });
        }
        Ok(combined)
    }

    /// Compute `out_proj(ReLU(enc_h + pred_h)) + lora_delta` from cached projections.
    ///
    /// # Errors
    /// Fails on dimension mismatch or non-finite values.
    pub fn forward_projected(
        &self,
        enc_h: &[f32],
        pred_h: &[f32],
        lora_delta: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        let combined = Self::combine_projected(enc_h, pred_h)?;
        let logits = self.out_proj.matvec(&combined)?;
        self.split_logits(logits, lora_delta)
    }

    /// Exact FP16 weight bytes for the joint output projection (`in_dim * out_dim * 2`).
    #[must_use]
    pub const fn out_proj_fp16_weight_bytes(&self) -> u64 {
        (self.out_proj.in_dim() as u64)
            .saturating_mul(self.out_proj.out_dim() as u64)
            .saturating_mul(2)
    }

    #[cfg(feature = "cuda")]
    pub(crate) const fn out_proj(&self) -> &Int4LinearBlock {
        &self.out_proj
    }

    pub(crate) fn split_logits_pub(
        &self,
        logits: Vec<f32>,
        delta: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        self.split_logits(logits, delta)
    }

    fn compute_combined(
        &self,
        enc_frame: &[f32],
        pred_out: &[f32],
    ) -> Result<Vec<f32>, &'static str> {
        let enc_hidden = self.project_encoder(enc_frame)?;
        let pred_hidden = self.project_predictor(pred_out)?;
        Self::combine_projected(&enc_hidden, &pred_hidden)
    }

    fn split_logits(
        &self,
        mut logits: Vec<f32>,
        delta: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        if !logits.iter().all(|val| val.is_finite()) {
            return Err("non-finite joint output logits");
        }
        if let Some(adj_slice) = delta {
            if adj_slice.len() != logits.len() {
                return Err("lora_delta length mismatch");
            }
            for (slot, &adj) in logits.iter_mut().zip(adj_slice.iter()) {
                if !adj.is_finite() {
                    return Err("non-finite lora_delta value");
                }
                *slot += adj;
                if !slot.is_finite() {
                    return Err("non-finite joint output after lora_delta");
                }
            }
        }
        let duration_logits = logits.split_off(self.vocab_size);
        debug_assert_eq!(duration_logits.len(), self.num_durations);
        Ok((logits, duration_logits))
    }

    /// Compute `out_proj(ReLU(enc_proj(enc_frame) + pred_proj(pred_out))) + lora_delta`
    /// and split into `(token_logits[vocab_size], duration_logits[num_durations])`.
    ///
    /// # Errors
    /// Fails on input or `lora_delta` length mismatch or non-finite values.
    pub fn forward(
        &self,
        enc_frame: &[f32],
        pred_out: &[f32],
        lora_delta: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        let combined = self.compute_combined(enc_frame, pred_out)?;
        let logits = self.out_proj.matvec(&combined)?;
        self.split_logits(logits, lora_delta)
    }

    /// Compute `out_proj(h) + (alpha / rank) * B(A(h))` where `h = ReLU(enc_proj(e) + pred_proj(p))`.
    ///
    /// # Errors
    /// Fails on dimension mismatch or non-finite values.
    pub fn forward_with_lora(
        &self,
        enc_frame: &[f32],
        pred_out: &[f32],
        lora: Option<&TdtLoraAdapter>,
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        let combined = self.compute_combined(enc_frame, pred_out)?;
        let logits = self.out_proj.matvec(&combined)?;
        let delta = match lora {
            Some(adapter) => Some(adapter.apply(&combined)?),
            None => None,
        };
        self.split_logits(logits, delta.as_deref())
    }
}
