//! Cross-attention softmax weights, exposed for word-level alignment (#176).

use super::MultiHeadAttention;
use crate::error::{WhisperError, WhisperResult};

impl MultiHeadAttention {
    /// Softmax attention weights of a cross-attention pass, `[head][query][key]`.
    ///
    /// `x` is the (already normed) decoder input (`seq_len x d_model`) and
    /// `context` the encoder output (`kv_len x d_model`). No causal mask: a
    /// query may look at every audio frame, as in the regular cross pass.
    ///
    /// # Errors
    /// Returns an error when `x` or `context` is not a whole number of rows.
    pub fn cross_attention_weights(
        &self,
        x: &[f32],
        context: &[f32],
    ) -> WhisperResult<Vec<Vec<Vec<f32>>>> {
        let (d_model, d_head) = (self.d_model(), self.d_head());
        if x.len() % d_model != 0 || context.len() % d_model != 0 {
            return Err(WhisperError::Model("cross-attention size mismatch".into()));
        }
        let (seq_len, kv_len) = (x.len() / d_model, context.len() / d_model);
        let q = self.w_q().forward(x, seq_len)?;
        let k = self.w_k().forward(context, kv_len)?;
        let row = |t: &[f32], r: usize, head: usize| {
            let start = r * d_model + head * d_head;
            t[start..start + d_head].to_vec()
        };

        Ok((0..self.n_heads())
            .map(|head| {
                (0..seq_len)
                    .map(|qi| {
                        softmax(&scores(
                            &row(&q, qi, head),
                            kv_len,
                            |ki| row(&k, ki, head),
                            self.scale(),
                        ))
                    })
                    .collect()
            })
            .collect())
    }
}

fn scores(q: &[f32], kv_len: usize, key: impl Fn(usize) -> Vec<f32>, scale: f32) -> Vec<f32> {
    (0..kv_len)
        .map(|ki| q.iter().zip(key(ki)).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect()
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let inv = if sum > 1e-10 { 1.0 / sum } else { 0.0 };
    exps.into_iter().map(|e| e * inv).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 8;

    fn hadamard_row(r: usize) -> Vec<f32> {
        (0..D)
            .map(|c| {
                if (r & c).count_ones() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect()
    }

    fn scaled_identity(scale: f32) -> Vec<f32> {
        (0..D * D)
            .map(|i| if i / D == i % D { scale } else { 0.0 })
            .collect()
    }

    #[test]
    fn weights_have_head_query_key_shape_and_rows_sum_to_one() {
        let attn = MultiHeadAttention::new(2, D);
        let x: Vec<f32> = (1..=3).flat_map(hadamard_row).collect();
        let context: Vec<f32> = (0..D).flat_map(hadamard_row).collect();
        let weights = attn.cross_attention_weights(&x, &context).expect("weights");
        assert_eq!(
            (weights.len(), weights[0].len(), weights[0][0].len()),
            (2, 3, D)
        );
        for row in weights.iter().flatten() {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn a_query_peaks_on_the_key_frame_that_matches_it() {
        let mut attn = MultiHeadAttention::new(1, D);
        attn.set_query_weight(&scaled_identity(3.0));
        attn.set_key_weight(&scaled_identity(3.0));
        let context: Vec<f32> = (0..D).flat_map(hadamard_row).collect();
        let weights = attn
            .cross_attention_weights(&hadamard_row(3), &context)
            .expect("weights");
        let row = &weights[0][0];
        assert!(row[3] > 0.9, "weight on matching frame {}", row[3]);
    }

    #[test]
    fn ragged_input_is_refused() {
        let attn = MultiHeadAttention::new(2, D);
        assert!(attn.cross_attention_weights(&[0.0; 5], &[0.0; D]).is_err());
        assert!(attn.cross_attention_weights(&[0.0; D], &[0.0; 5]).is_err());
    }
}
