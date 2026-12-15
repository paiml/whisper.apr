//! Decoder passes that expose cross-attention weights for word timestamps (#176).
//!
//! Word timestamps need to know which audio frames each text token attended
//! to. The cached decode loop never keeps those weights, so the trace here
//! re-runs the decoder over the final token sequence and records them.

use super::{Decoder, DecoderBlock};
use crate::error::{WhisperError, WhisperResult};
use crate::model::MultiHeadAttention;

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

impl Decoder {
    /// Cross-attention weights for `tokens` over `encoder_output`, as
    /// `[layer][head][token][frame]`, for the decoder `layers` listed.
    ///
    /// Runs the whole sequence in one pass with the causal mask, so row `i`
    /// is what the model attended to at token `i`. Layers past the last one
    /// requested are not computed. Whisper (MHA) only.
    ///
    /// # Errors
    /// Returns an error for an empty or over-long sequence, an encoder output
    /// that is not a whole number of rows, a Moonshine decoder, or a layer
    /// index past the end of the decoder.
    pub fn cross_attention_trace(
        &self,
        tokens: &[u32],
        encoder_output: &[f32],
        layers: &[usize],
    ) -> WhisperResult<Vec<Vec<Vec<Vec<f32>>>>> {
        let seq_len = tokens.len();
        let bad_len = seq_len == 0 || seq_len > self.max_len;
        if bad_len || encoder_output.len() % self.d_model != 0 || self.rope.is_some() {
            return Err(WhisperError::Model(format!(
                "cross-attention trace needs a Whisper decoder, 1..={} tokens and whole encoder rows",
                self.max_len
            )));
        }
        if let Some(&bad) = layers.iter().find(|&&l| l >= self.blocks.len()) {
            return Err(WhisperError::Model(format!("layer {bad} out of range")));
        }

        let mut x = self.embed_tokens(tokens)?;
        for (v, p) in x.iter_mut().zip(&self.positional_embedding) {
            *v += p;
        }
        let causal_mask = MultiHeadAttention::causal_mask(seq_len);
        let last = layers.iter().max().map_or(0, |m| m + 1);
        let mut by_layer = vec![Vec::new(); self.blocks.len()];
        for (index, block) in self.blocks.iter().enumerate().take(last) {
            let (next, weights) =
                block.forward_with_cross_weights(&x, encoder_output, Some(&causal_mask))?;
            x = next;
            by_layer[index] = weights;
        }
        Ok(layers.iter().map(|&l| by_layer[l].clone()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 8;

    fn mini_config() -> crate::model::ModelConfig {
        crate::model::ModelConfig {
            n_vocab: 16,
            n_text_ctx: 16,
            n_text_state: D as u32,
            n_text_head: 2,
            n_text_layer: 2,
            ..crate::model::ModelConfig::tiny()
        }
    }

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

    /// Token `k` embeds as Hadamard row `k % 8`; query and key projections
    /// are 3x identity, so a token's cross-attention peaks on the audio frame
    /// holding the same row.
    fn aligned_decoder() -> Decoder {
        let mut decoder = Decoder::new(&mini_config());
        for k in 0..16 {
            decoder.token_embedding_mut()[k * D..(k + 1) * D].copy_from_slice(&hadamard_row(k % D));
        }
        let triple: Vec<f32> = (0..D * D)
            .map(|i| if i / D == i % D { 3.0 } else { 0.0 })
            .collect();
        for block in decoder.blocks_mut() {
            block.cross_attn_mut().set_query_weight(&triple);
            block.cross_attn_mut().set_key_weight(&triple);
        }
        decoder
    }

    /// Eight audio frames: frame `j` holds Hadamard row `j`.
    fn frames() -> Vec<f32> {
        (0..D).flat_map(hadamard_row).collect()
    }

    #[test]
    fn trace_has_layer_head_token_frame_shape_and_rows_sum_to_one() {
        let trace = aligned_decoder()
            .cross_attention_trace(&[1, 2, 3], &frames(), &[0, 1])
            .expect("trace");
        assert_eq!((trace.len(), trace[0].len(), trace[0][0].len()), (2, 2, 3));
        for row in trace.iter().flatten().flatten() {
            assert_eq!(row.len(), D);
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn each_token_attends_to_the_frame_that_matches_it() {
        let trace = aligned_decoder()
            .cross_attention_trace(&[1, 2, 3, 5], &frames(), &[0])
            .expect("trace");
        for (token_row, frame) in [1usize, 2, 3, 5].into_iter().enumerate() {
            // Mean over heads: one head sees half of each row and cannot
            // tell rows 1 and 5 apart, the other head can.
            let mean: Vec<f32> = (0..D)
                .map(|f| trace[0].iter().map(|h| h[token_row][f]).sum::<f32>() / 2.0)
                .collect();
            let peak = (0..D)
                .max_by(|&a, &b| mean[a].total_cmp(&mean[b]))
                .expect("peak");
            assert_eq!(peak, frame, "token row {token_row}");
            assert!(mean[peak] > 0.5, "peak weight {}", mean[peak]);
        }
    }

    #[test]
    fn only_the_requested_layers_come_back_in_request_order() {
        let decoder = aligned_decoder();
        let both = decoder
            .cross_attention_trace(&[1, 2], &frames(), &[1, 0])
            .expect("both");
        let first = decoder
            .cross_attention_trace(&[1, 2], &frames(), &[0])
            .expect("first");
        assert_eq!(both.len(), 2);
        assert_eq!(both[1], first[0]);
    }

    #[test]
    fn bad_inputs_are_refused() {
        let decoder = aligned_decoder();
        assert!(decoder.cross_attention_trace(&[], &frames(), &[0]).is_err());
        assert!(decoder
            .cross_attention_trace(&[1], &frames(), &[2])
            .is_err());
        assert!(decoder
            .cross_attention_trace(&[1], &[0.0; 5], &[0])
            .is_err());
        assert!(decoder
            .cross_attention_trace(&[1; 17], &frames(), &[0])
            .is_err());
    }
}
