//! Token-and-Duration Transducer (TDT) joint network and LSTM predictor (`WAPR-TDT-001`).

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use super::int4_linear::Int4LinearBlock;
pub use super::lstm::{LstmLayer, LstmPredictor, LstmState};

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
        let enc_hidden = self.enc_proj.matvec(enc_frame)?;
        let pred_hidden = self.pred_proj.matvec(pred_out)?;
        let combined: Vec<f32> = enc_hidden
            .iter()
            .zip(pred_hidden.iter())
            .map(|(&enc_val, &pred_val)| (enc_val + pred_val).max(0.0))
            .collect();
        let mut logits = self.out_proj.matvec(&combined)?;
        if let Some(delta) = lora_delta {
            if delta.len() != logits.len() {
                return Err("lora_delta length mismatch");
            }
            for (slot, &adj) in logits.iter_mut().zip(delta.iter()) {
                if !adj.is_finite() {
                    return Err("non-finite lora_delta value");
                }
                *slot += adj;
            }
        }
        let duration_logits = logits.split_off(self.vocab_size);
        debug_assert_eq!(duration_logits.len(), self.num_durations);
        Ok((logits, duration_logits))
    }
}
