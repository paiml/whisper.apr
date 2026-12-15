//! Decoder passes that expose cross-attention weights for word timestamps (#176).
//!
//! Word timestamps need to know which audio frames each text token attended
//! to. The cached decode loop never keeps those weights, so the trace here
//! re-runs the decoder over the final token sequence and records them.

use super::{Decoder, DecoderBlock};
use crate::error::{WhisperError, WhisperResult};

impl Decoder {
    /// Embed token IDs to vectors
    pub(super) fn embed_tokens(&self, tokens: &[u32]) -> WhisperResult<Vec<f32>> {
        let seq_len = tokens.len();
        let mut embeddings = vec![0.0_f32; seq_len * self.d_model];

        for (pos, &token) in tokens.iter().enumerate() {
            let token_idx = token as usize;
            if token_idx >= self.n_vocab {
                return Err(WhisperError::Model(format!(
                    "token {} out of vocabulary range {}",
                    token, self.n_vocab
                )));
            }

            let emb_start = token_idx * self.d_model;
            let out_start = pos * self.d_model;

            embeddings[out_start..out_start + self.d_model]
                .copy_from_slice(&self.token_embedding[emb_start..emb_start + self.d_model]);
        }

        Ok(embeddings)
    }
}

impl DecoderBlock {
    /// Same as [`forward`](Self::forward), plus the cross-attention softmax
    /// weights (`[head][token][frame]`) of this block.
    ///
    /// # Errors
    /// Returns an error if any sub-layer rejects its input.
    pub fn forward_with_cross_weights(
        &self,
        x: &[f32],
        encoder_output: &[f32],
        causal_mask: Option<&[f32]>,
    ) -> WhisperResult<(Vec<f32>, Vec<Vec<Vec<f32>>>)> {
        let normed = self.ln1.forward(x)?;
        let attn_out = self.self_attn.forward(&normed, causal_mask)?;
        let mut residual: Vec<f32> = x.iter().zip(attn_out.iter()).map(|(a, b)| a + b).collect();

        let normed = self.ln2.forward(&residual)?;
        let weights = self
            .cross_attn
            .cross_attention_weights(&normed, encoder_output)?;
        let cross_out = self
            .cross_attn
            .forward_cross_dispatch(&normed, encoder_output, None)?;
        for (r, c) in residual.iter_mut().zip(cross_out.iter()) {
            *r += c;
        }

        let normed = self.ln3.forward(&residual)?;
        let ffn_out = self.ffn.forward(&normed)?;
        for (r, f) in residual.iter_mut().zip(ffn_out.iter()) {
            *r += f;
        }
        Ok((residual, weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MultiHeadAttention;

    const D: usize = 8;

    fn wavy(len: usize, phase: f32) -> Vec<f32> {
        (0..len).map(|i| (i as f32 * 0.37 + phase).sin()).collect()
    }

    fn block() -> DecoderBlock {
        let mut block = DecoderBlock::new(D, 2, 4 * D);
        let weight: Vec<f32> = wavy(D * D, 1.0).iter().map(|w| w * 0.3).collect();
        block.cross_attn_mut().set_query_weight(&weight);
        block.cross_attn_mut().set_key_weight(&wavy(D * D, 2.0));
        block
    }

    #[test]
    fn traced_block_output_equals_the_plain_block_forward() {
        let (x, frames) = (wavy(3 * D, 0.0), wavy(5 * D, 3.0));
        let mask = MultiHeadAttention::causal_mask(3);
        let block = block();
        let plain = block.forward(&x, &frames, Some(&mask)).expect("plain");
        let (traced, weights) = block
            .forward_with_cross_weights(&x, &frames, Some(&mask))
            .expect("traced");
        assert_eq!(plain, traced);
        assert_eq!(
            (weights.len(), weights[0].len(), weights[0][0].len()),
            (2, 3, 5)
        );
    }

    #[test]
    fn embed_tokens_refuses_an_out_of_vocabulary_id() {
        let decoder = Decoder::new(&crate::model::ModelConfig {
            n_vocab: 16,
            n_text_state: D as u32,
            n_text_head: 2,
            n_text_layer: 1,
            ..crate::model::ModelConfig::tiny()
        });
        assert!(decoder.embed_tokens(&[15]).is_ok());
        assert!(decoder.embed_tokens(&[16]).is_err());
    }
}
