//! Transformer encoder forward passes and batched output

use super::{BatchEncoderOutput, Encoder};
use crate::error::{WhisperError, WhisperResult};
use crate::model::PositionalEncoding;

impl Encoder {
    /// Forward pass through encoder
    ///
    /// Input: features already projected to d_model dimension
    /// - Whisper: output of conv_frontend (mel → d_model)
    /// - Moonshine: output of ConvStem (raw audio → d_model)
    pub fn forward(&self, features: &[f32]) -> WhisperResult<Vec<f32>> {
        let seq_len = features.len() / self.d_model;

        if features.len() % self.d_model != 0 {
            return Err(WhisperError::Model("input size mismatch".into()));
        }
        // Whisper has fixed max_len; Moonshine has variable (max_len=0)
        if self.max_len > 0 && seq_len > self.max_len {
            return Err(WhisperError::Model(format!(
                "sequence length {} exceeds max {}",
                seq_len, self.max_len
            )));
        }

        let mut x = features.to_vec();

        // Dispatch based on model type
        if self.rope.is_some() {
            // Moonshine path: MHA + GELU MLP with RoPE per-block
            let rope = self
                .rope
                .as_ref()
                .ok_or_else(|| WhisperError::Model("Moonshine encoder requires RoPE".into()))?;
            for block in &self.moonshine_blocks {
                x = block.forward(&x, seq_len, rope)?;
            }
        } else {
            // Whisper path: sinusoidal PE + MHA + GELU
            if self.positional_encoding == PositionalEncoding::Sinusoidal {
                for pos in 0..seq_len {
                    for d in 0..self.d_model {
                        x[pos * self.d_model + d] +=
                            self.positional_embedding[pos * self.d_model + d];
                    }
                }
            }
            for block in &self.blocks {
                x = block.forward(&x)?;
            }
        }

        debug_assert!(
            x.iter().all(|v| v.is_finite()),
            "encoder output must be finite before final layer norm"
        );

        // Final layer norm: RmsNorm for Moonshine, LayerNorm for Whisper
        if let Some(ref rms) = self.ln_post_rms {
            rms.forward(&x, seq_len)
        } else {
            self.ln_post.forward(&x)
        }
    }

    /// Forward pass with BrickProfiler instrumentation (WAPR-PROFILE-001 Gap 1)
    ///
    /// Records per-operator timing and CPU cycles into the trueno `BrickProfiler`
    /// via O(1) `BrickId`-indexed arrays. Category breakdown (Norm/Attention/FFN)
    /// available via `profiler.category_stats()` after this call.
    #[cfg(feature = "realizar-inference")]
    pub fn forward_profiled(
        &self,
        features: &[f32],
        profiler: &mut trueno::BrickProfiler,
        tracer: Option<&mut realizar::InferenceTracer>,
    ) -> WhisperResult<Vec<f32>> {
        let seq_len = features.len() / self.d_model;

        if features.len() % self.d_model != 0 {
            return Err(WhisperError::Model("input size mismatch".into()));
        }
        if self.max_len > 0 && seq_len > self.max_len {
            return Err(WhisperError::Model(format!(
                "sequence length {} exceeds max {}",
                seq_len, self.max_len
            )));
        }

        let mut x = features.to_vec();

        // Whisper path only (Moonshine uses moonshine_blocks, not instrumented here)
        if self.positional_encoding == PositionalEncoding::Sinusoidal {
            for pos in 0..seq_len {
                for d in 0..self.d_model {
                    x[pos * self.d_model + d] += self.positional_embedding[pos * self.d_model + d];
                }
            }
        }

        // WAPR-PROFILE-001 Gap 5: Per-block InferenceTracer events
        if let Some(tracer) = tracer {
            for (layer_idx, block) in self.blocks.iter().enumerate() {
                tracer.start_step(realizar::TraceStep::TransformerBlock);
                x = block.forward_profiled(&x, profiler)?;
                tracer.trace_layer(layer_idx, 0, Some(&x), seq_len, self.d_model);
            }
        } else {
            for block in &self.blocks {
                x = block.forward_profiled(&x, profiler)?;
            }
        }

        debug_assert!(
            x.iter().all(|v| v.is_finite()),
            "encoder output must be finite before final layer norm"
        );

        self.ln_post.forward(&x)
    }

    /// Forward pass with BrickProfiler instrumentation (WAPR-PROFILE-001 Gap 1)
    ///
    /// Version without InferenceTracer when realizar-inference feature is disabled.
    #[cfg(not(feature = "realizar-inference"))]
    pub fn forward_profiled(
        &self,
        features: &[f32],
        profiler: &mut trueno::BrickProfiler,
    ) -> WhisperResult<Vec<f32>> {
        let seq_len = features.len() / self.d_model;

        if features.len() % self.d_model != 0 {
            return Err(WhisperError::Model("input size mismatch".into()));
        }
        if self.max_len > 0 && seq_len > self.max_len {
            return Err(WhisperError::Model(format!(
                "sequence length {} exceeds max {}",
                seq_len, self.max_len
            )));
        }

        let mut x = features.to_vec();

        if self.positional_encoding == PositionalEncoding::Sinusoidal {
            for pos in 0..seq_len {
                for d in 0..self.d_model {
                    x[pos * self.d_model + d] += self.positional_embedding[pos * self.d_model + d];
                }
            }
        }

        for block in &self.blocks {
            x = block.forward_profiled(&x, profiler)?;
        }

        debug_assert!(
            x.iter().all(|v| v.is_finite()),
            "encoder output must be finite before final layer norm"
        );

        self.ln_post.forward(&x)
    }

    /// Forward from mel spectrogram with BrickProfiler (WAPR-PROFILE-001 Gap 1)
    ///
    /// Records conv frontend timing via `BrickId::Embedding` (Other category),
    /// then delegates to `forward_profiled()` for encoder blocks.
    #[cfg(feature = "realizar-inference")]
    pub fn forward_mel_profiled(
        &self,
        mel: &[f32],
        profiler: &mut trueno::BrickProfiler,
        mut tracer: Option<&mut realizar::InferenceTracer>,
    ) -> WhisperResult<Vec<f32>> {
        if mel.len() % self.n_mels != 0 {
            return Err(WhisperError::Model(format!(
                "mel size {} not divisible by n_mels {}",
                mel.len(),
                self.n_mels
            )));
        }

        let frontend = self.conv_frontend.as_ref().ok_or_else(|| {
            WhisperError::Model(
                "forward_mel requires conv frontend (not available for Moonshine)".into(),
            )
        })?;

        // WAPR-PROFILE-001 Gap 5: Trace embed step (conv frontend)
        if let Some(ref mut t) = tracer {
            t.start_step(realizar::TraceStep::Embed);
        }

        // Profile conv_frontend via BrickId::Embedding (Other category)
        let c0 = trueno::brick::cpu_cycles();
        let timer = profiler.start_brick(trueno::BrickId::Embedding);
        let conv_output = frontend.forward(mel)?;
        let c1 = trueno::brick::cpu_cycles();
        let mel_frames = (mel.len() / self.n_mels) as u64;
        profiler.stop_brick(timer, mel_frames);
        let stats = profiler.brick_stats_mut(trueno::BrickId::Embedding);
        let cycles = c1.wrapping_sub(c0);
        stats.total_cycles += cycles;
        stats.min_cycles = stats.min_cycles.min(cycles);
        stats.max_cycles = stats.max_cycles.max(cycles);

        // Trace embed output
        if let Some(ref mut t) = tracer {
            let hidden_dim = self.d_model;
            let token_count = conv_output.len() / hidden_dim;
            t.trace_embed(token_count, hidden_dim, Some(&conv_output));
        }

        self.forward_profiled(&conv_output, profiler, tracer)
    }

    /// Forward from mel spectrogram with BrickProfiler (WAPR-PROFILE-001 Gap 1)
    ///
    /// Version without InferenceTracer when realizar-inference feature is disabled.
    #[cfg(not(feature = "realizar-inference"))]
    pub fn forward_mel_profiled(
        &self,
        mel: &[f32],
        profiler: &mut trueno::BrickProfiler,
    ) -> WhisperResult<Vec<f32>> {
        if mel.len() % self.n_mels != 0 {
            return Err(WhisperError::Model(format!(
                "mel size {} not divisible by n_mels {}",
                mel.len(),
                self.n_mels
            )));
        }

        let frontend = self.conv_frontend.as_ref().ok_or_else(|| {
            WhisperError::Model(
                "forward_mel requires conv frontend (not available for Moonshine)".into(),
            )
        })?;

        // Profile conv_frontend via BrickId::Embedding (Other category)
        let c0 = trueno::brick::cpu_cycles();
        let timer = profiler.start_brick(trueno::BrickId::Embedding);
        let conv_output = frontend.forward(mel)?;
        let c1 = trueno::brick::cpu_cycles();
        let mel_frames = (mel.len() / self.n_mels) as u64;
        profiler.stop_brick(timer, mel_frames);
        let stats = profiler.brick_stats_mut(trueno::BrickId::Embedding);
        let cycles = c1.wrapping_sub(c0);
        stats.total_cycles += cycles;
        stats.min_cycles = stats.min_cycles.min(cycles);
        stats.max_cycles = stats.max_cycles.max(cycles);

        self.forward_profiled(&conv_output, profiler)
    }

    /// Forward pass from raw mel spectrogram (Whisper path only)
    ///
    /// # Errors
    /// Returns error if mel size is invalid or conv frontend is not available (Moonshine)
    pub fn forward_mel(&self, mel: &[f32]) -> WhisperResult<Vec<f32>> {
        if mel.len() % self.n_mels != 0 {
            return Err(WhisperError::Model(format!(
                "mel size {} not divisible by n_mels {}",
                mel.len(),
                self.n_mels
            )));
        }

        let frontend = self.conv_frontend.as_ref().ok_or_else(|| {
            WhisperError::Model(
                "forward_mel requires conv frontend (not available for Moonshine)".into(),
            )
        })?;
        let conv_output = frontend.forward(mel)?;
        self.forward(&conv_output)
    }

    /// Forward pass for a batch of feature sequences
    ///
    /// For Whisper: input is mel spectrograms (processed through conv frontend + encoder)
    /// For Moonshine: input is pre-projected features (processed through encoder blocks)
    pub fn forward_batch(&self, batch: &[Vec<f32>]) -> WhisperResult<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(batch.len());

        for features in batch {
            let encoded = if self.conv_frontend.is_some() {
                // Whisper: route through mel → conv frontend → encoder
                self.forward_mel(features)?
            } else {
                // Moonshine: features already projected to d_model, go straight through encoder blocks
                self.forward(features)?
            };
            results.push(encoded);
        }

        Ok(results)
    }

    /// Forward pass for batch with padding
    pub fn forward_batch_padded(&self, batch: &[Vec<f32>]) -> WhisperResult<BatchEncoderOutput> {
        let encoded = self.forward_batch(batch)?;

        let seq_lengths: Vec<usize> = encoded.iter().map(|e| e.len() / self.d_model).collect();
        let max_seq_len = seq_lengths.iter().copied().max().unwrap_or(0);

        let batch_size = encoded.len();
        let total_size = batch_size * max_seq_len * self.d_model;
        let mut padded = vec![0.0_f32; total_size];

        for (batch_idx, features) in encoded.iter().enumerate() {
            let seq_len = features.len() / self.d_model;
            for t in 0..seq_len {
                for d in 0..self.d_model {
                    let src_idx = t * self.d_model + d;
                    let dst_idx = batch_idx * max_seq_len * self.d_model + t * self.d_model + d;
                    padded[dst_idx] = features[src_idx];
                }
            }
        }

        Ok(BatchEncoderOutput {
            features: padded,
            seq_lengths,
            max_seq_len,
            batch_size,
            d_model: self.d_model,
        })
    }

    /// Forward pass with activation probing (Moonshine path only)
    ///
    /// Records activation snapshots at each encoder block boundary
    /// and the final layer norm output.
    ///
    /// # Errors
    /// Returns error on dimension mismatch or if RoPE is unavailable
    pub fn forward_probed(
        &self,
        features: &[f32],
        probe: &mut crate::probe::ActivationProbe,
    ) -> WhisperResult<Vec<f32>> {
        let seq_len = features.len() / self.d_model;

        if features.len() % self.d_model != 0 {
            return Err(WhisperError::Model("input size mismatch".into()));
        }
        if self.max_len > 0 && seq_len > self.max_len {
            return Err(WhisperError::Model(format!(
                "sequence length {} exceeds max {}",
                seq_len, self.max_len
            )));
        }

        let mut x = features.to_vec();

        if self.rope.is_some() {
            // Moonshine path: probed block-by-block
            let rope = self
                .rope
                .as_ref()
                .ok_or_else(|| WhisperError::Model("Moonshine encoder requires RoPE".into()))?;
            for (i, block) in self.moonshine_blocks.iter().enumerate() {
                x = block.forward_probed(&x, seq_len, rope, i, probe)?;
            }
        } else {
            // Whisper path: sinusoidal PE + blocks (no per-block probing)
            if self.positional_encoding == PositionalEncoding::Sinusoidal {
                for pos in 0..seq_len {
                    for d in 0..self.d_model {
                        x[pos * self.d_model + d] +=
                            self.positional_embedding[pos * self.d_model + d];
                    }
                }
            }
            for block in &self.blocks {
                x = block.forward(&x)?;
            }
        }

        // Final layer norm
        let result = if let Some(ref rms) = self.ln_post_rms {
            rms.forward(&x, seq_len)?
        } else {
            self.ln_post.forward(&x)?
        };
        probe.record("encoder.ln_post_out", &result, &[seq_len, self.d_model]);

        Ok(result)
    }
}
