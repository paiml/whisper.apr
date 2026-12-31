//! End-to-end Parakeet-TDT acoustic-to-token runtime (`WAPR-TDT-001`).

use crate::audio::nemo_mel::{NemoMelConfig, NemoMelExtractor};
use crate::format::parakeet_safetensors::ParakeetVocab;
use crate::model::fastconformer::{ConvSubsampling8x, FastConformerConfig, FastConformerEncoder};

use super::int4_linear::Int4LinearBlock;
use super::joint::{LstmLayer, LstmPredictor, TdtJointNetwork};
use super::{HotwordBiasFn, TdtDecoder, TransducerConfig, TransducerToken};

/// Default time-axis bucketing multiple to avoid variable-seqlen JIT jitter.
pub const DEFAULT_BUCKET_MULTIPLE: usize = 32;

/// Output of an end-to-end Parakeet-TDT transcription pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ParakeetTranscript {
    /// Emitted non-blank transducer tokens with frame-aligned boundaries.
    pub tokens: Vec<TransducerToken>,
    /// Number of unpadded subsampled encoder frames decoded.
    pub encoder_frames: usize,
    /// Number of mel frames after bucketing/zero-padding.
    pub padded_mel_frames: usize,
    /// Input audio duration in seconds.
    pub duration_secs: f32,
}

/// Zero-pad the mel time axis to the next multiple of `multiple` (empty input -> empty).
#[must_use]
pub fn bucket_mel_frames(frames: &[Vec<f32>], multiple: usize) -> Vec<Vec<f32>> {
    if frames.is_empty() {
        return Vec::new();
    }
    let step = multiple.max(1);
    let target = frames
        .len()
        .div_ceil(step)
        .checked_mul(step)
        .unwrap_or(frames.len());
    let n_mels = frames.first().map_or(0, Vec::len);
    let mut padded = Vec::with_capacity(target);
    padded.extend(frames.iter().cloned());
    padded.resize_with(target, || vec![0.0_f32; n_mels]);
    padded
}

/// End-to-end Parakeet-TDT model: NeMo mel -> FastConformer -> LSTM + TDT joint -> decoder.
#[derive(Debug, Clone)]
pub struct ParakeetTdtModel {
    mel_config: NemoMelConfig,
    mel_extractor: NemoMelExtractor,
    encoder: FastConformerEncoder,
    predictor: LstmPredictor,
    joint: TdtJointNetwork,
    decoder_config: TransducerConfig,
    bucket_multiple: usize,
    vocab: Option<ParakeetVocab>,
}

impl ParakeetTdtModel {
    /// Construct a validated [`ParakeetTdtModel`].
    ///
    /// # Errors
    /// Returns an error if `mel_config` or `decoder_config` is invalid, `bucket_multiple == 0`,
    /// `mel_config.n_mels != encoder.config().n_mels`, or joint dimensions mismatch `decoder_config`.
    pub fn new(
        mel_config: NemoMelConfig,
        encoder: FastConformerEncoder,
        predictor: LstmPredictor,
        joint: TdtJointNetwork,
        decoder_config: TransducerConfig,
        bucket_multiple: usize,
    ) -> Result<Self, &'static str> {
        mel_config.validate()?;
        decoder_config.validate()?;
        if bucket_multiple == 0 || mel_config.n_mels != encoder.config().n_mels {
            return Err("invalid bucket_multiple or mel/encoder n_mels mismatch");
        }
        if joint.vocab_size() != decoder_config.vocab_size
            || joint.num_durations() != decoder_config.durations.len()
        {
            return Err("joint dimensions must match decoder_config");
        }
        let mel_extractor = NemoMelExtractor::new(mel_config.clone())?;
        Ok(Self {
            mel_config,
            mel_extractor,
            encoder,
            predictor,
            joint,
            decoder_config,
            bucket_multiple,
            vocab: None,
        })
    }

    /// Build a compact deterministic Parakeet-TDT model for end-to-end tests.
    ///
    /// # Errors
    /// Returns an error if any internal component fails dimension validation.
    pub fn tiny_test() -> Result<Self, &'static str> {
        let enc_cfg = FastConformerConfig::tiny_test();
        let durations = vec![0, 1, 2, 3, 4];
        let mel = NemoMelConfig {
            n_mels: enc_cfg.n_mels,
            ..NemoMelConfig::parakeet_128()
        };
        let (vocab, pred_dim, joint_dim) = (8_usize, 8_usize, 12_usize);
        let hop_subsampled = mel
            .hop_len
            .checked_mul(enc_cfg.subsampling_factor)
            .ok_or("frame shift numerator overflow")?;
        let shift = hop_subsampled as f32 / mel.sample_rate as f32;
        let blank_id = u32::try_from(vocab - 1).map_err(|_| "blank_id exceeds u32")?;
        let dec = TransducerConfig {
            vocab_size: vocab,
            blank_id,
            durations: durations.clone(),
            max_symbols_per_step: 4,
            frame_shift_secs: shift,
            max_hotword_bias: 5.0,
        };
        let encoder = FastConformerEncoder::new(enc_cfg)?;
        let predictor = build_tiny_predictor(vocab, pred_dim)?;
        let joint_out = vocab
            .checked_add(durations.len())
            .ok_or("joint output dimension overflow")?;
        let joint = TdtJointNetwork::new(
            det_block(joint_dim, enc_cfg.d_model, 11)?,
            det_block(joint_dim, pred_dim, 23)?,
            det_block(joint_out, joint_dim, 37)?,
            vocab,
            durations.len(),
        )?;
        Self::new(mel, encoder, predictor, joint, dec, DEFAULT_BUCKET_MULTIPLE)
    }

    /// Return the active [`NemoMelConfig`].
    #[must_use]
    pub const fn mel_config(&self) -> &NemoMelConfig {
        &self.mel_config
    }

    /// Return the active [`TransducerConfig`].
    #[must_use]
    pub const fn decoder_config(&self) -> &TransducerConfig {
        &self.decoder_config
    }

    /// Return the mel-frame bucketing multiple.
    #[must_use]
    pub const fn bucket_multiple(&self) -> usize {
        self.bucket_multiple
    }

    /// Attach a SentencePiece vocabulary for text and segment decoding.
    #[must_use]
    pub fn with_vocab(mut self, vocab: ParakeetVocab) -> Self {
        self.vocab = Some(vocab);
        self
    }

    /// Return the attached vocabulary, if any.
    #[must_use]
    pub const fn vocab(&self) -> Option<&ParakeetVocab> {
        self.vocab.as_ref()
    }

    /// Decode emitted transducer tokens into full text and timed [`crate::Segment`] cues
    /// suitable for SRT/VTT/JSON output.
    #[must_use]
    pub fn decode_to_segments(
        &self,
        transcript: &ParakeetTranscript,
    ) -> (String, Vec<crate::Segment>) {
        let Some(vocab) = self.vocab.as_ref() else {
            let ids: Vec<u32> = transcript.tokens.iter().map(|t| t.token_id).collect();
            let text = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
            return (text, Vec::new());
        };
        let shift = self.decoder_config.frame_shift_secs;
        let blank = self.decoder_config.blank_id;
        let all_ids: Vec<u32> = transcript.tokens.iter().map(|t| t.token_id).collect();
        let full_text = vocab.decode_ids(&all_ids, blank);
        let segments = group_tokens_into_segments(&transcript.tokens, vocab, blank, shift);
        (full_text, segments)
    }

    /// Run `PCM -> NemoMelExtractor -> bucket -> FastConformer -> TDT greedy decode`.
    ///
    /// Recordings longer than 30 seconds are automatically split at low-RMS energy
    /// valleys in `[20s, 30s]` (falling back to 30s windows with 2s overlap and
    /// midpoint deduplication) to keep attention `O(T)` in recording length.
    ///
    /// # Errors
    /// Returns an error if `pcm` contains non-finite values, or if mel extraction,
    /// encoder forward pass, predictor step, joint network, or TDT decoding fails.
    pub fn transcribe_pcm(
        &self,
        pcm: &[f32],
        mut hotword_bias: Option<HotwordBiasFn<'_>>,
    ) -> Result<ParakeetTranscript, &'static str> {
        if pcm.is_empty() {
            return Ok(ParakeetTranscript {
                tokens: Vec::new(),
                encoder_frames: 0,
                padded_mel_frames: 0,
                duration_secs: 0.0,
            });
        }
        if !pcm.iter().all(|val| val.is_finite()) {
            return Err("pcm contains non-finite values");
        }
        let sr = self.mel_config.sample_rate;
        let duration_secs = pcm.len() as f32 / sr as f32;
        if !duration_secs.is_finite() {
            return Err("audio duration is non-finite");
        }
        let windows = super::windowing::plan_audio_windows(pcm, sr);
        if windows.len() == 1 {
            return self.transcribe_single_window(pcm, duration_secs, hotword_bias);
        }
        let mut all_tokens = Vec::new();
        let mut total_enc_frames = 0_usize;
        let mut total_padded_mel = 0_usize;
        for win in &windows {
            let slice = &pcm[win.start_sample..win.end_sample];
            let win_dur = slice.len() as f32 / sr as f32;
            let part = match hotword_bias.as_mut() {
                Some(cb) => {
                    let mut reborrow = |logits: &mut [f32], emitted: &[u32]| cb(logits, emitted);
                    self.transcribe_single_window(slice, win_dur, Some(&mut reborrow))?
                }
                None => self.transcribe_single_window(slice, win_dur, None)?,
            };
            total_enc_frames = total_enc_frames.saturating_add(part.encoder_frames);
            total_padded_mel = total_padded_mel.saturating_add(part.padded_mel_frames);
            all_tokens.extend(super::windowing::merge_window_tokens(
                &part.tokens,
                win,
                sr,
                self.decoder_config.frame_shift_secs,
            ));
        }
        Ok(ParakeetTranscript {
            tokens: all_tokens,
            encoder_frames: total_enc_frames,
            padded_mel_frames: total_padded_mel,
            duration_secs,
        })
    }

    fn transcribe_single_window(
        &self,
        pcm: &[f32],
        duration_secs: f32,
        hotword_bias: Option<HotwordBiasFn<'_>>,
    ) -> Result<ParakeetTranscript, &'static str> {
        let (mel_flat, raw_frames) = self.mel_extractor.extract(pcm)?;
        if raw_frames == 0 {
            return Ok(ParakeetTranscript {
                tokens: Vec::new(),
                encoder_frames: 0,
                padded_mel_frames: 0,
                duration_secs,
            });
        }
        let n_mels = self.mel_config.n_mels;
        let expected_mel = raw_frames
            .checked_mul(n_mels)
            .ok_or("mel feature length overflow")?;
        if mel_flat.len() != expected_mel {
            return Err("mel feature length mismatch");
        }
        let mel_rows: Vec<Vec<f32>> = mel_flat.chunks_exact(n_mels).map(<[f32]>::to_vec).collect();
        let padded_rows = bucket_mel_frames(&mel_rows, self.bucket_multiple);
        let padded_mel_frames = padded_rows.len();
        let padded_cap = padded_mel_frames
            .checked_mul(n_mels)
            .ok_or("padded mel length overflow")?;
        let mut padded_flat = Vec::with_capacity(padded_cap);
        for row in &padded_rows {
            padded_flat.extend_from_slice(row);
        }
        let (enc_hidden, padded_enc) = self.encoder.forward(&padded_flat, padded_mel_frames)?;
        let encoder_frames = ConvSubsampling8x::subsampled_len(raw_frames).min(padded_enc);
        let tokens = self.decode_encoder_frames(&enc_hidden, encoder_frames, hotword_bias)?;
        Ok(ParakeetTranscript {
            tokens,
            encoder_frames,
            padded_mel_frames,
            duration_secs,
        })
    }

    fn decode_encoder_frames(
        &self,
        enc_hidden: &[f32],
        encoder_frames: usize,
        hotword_bias: Option<HotwordBiasFn<'_>>,
    ) -> Result<Vec<TransducerToken>, &'static str> {
        let d_model = self.encoder.config().d_model;
        let init = self.predictor.init_state();
        let (mut pred_out, mut pred_state) =
            self.predictor.step(self.decoder_config.blank_id, &init)?;
        let mut pred_len = 0_usize;
        TdtDecoder::decode_greedy(
            &self.decoder_config,
            encoder_frames,
            |frame, emitted_ids| {
                while pred_len < emitted_ids.len() {
                    let &tok_id = emitted_ids
                        .get(pred_len)
                        .ok_or("emitted token index out of bounds")?;
                    (pred_out, pred_state) = self.predictor.step(tok_id, &pred_state)?;
                    pred_len += 1;
                }
                let start = frame
                    .checked_mul(d_model)
                    .ok_or("encoder frame offset overflow")?;
                let end = start
                    .checked_add(d_model)
                    .ok_or("encoder frame end overflow")?;
                let enc_frame = enc_hidden
                    .get(start..end)
                    .ok_or("encoder frame out of bounds")?;
                self.joint.forward(enc_frame, &pred_out, None)
            },
            hotword_bias,
        )
    }
}

fn build_tiny_predictor(vocab: usize, dim: usize) -> Result<LstmPredictor, &'static str> {
    let gate = dim.checked_mul(4).ok_or("LSTM gate dim overflow")?;
    let embed_len = vocab.checked_mul(dim).ok_or("embedding table overflow")?;
    let l0 = LstmLayer::new(det_block(gate, dim, 5)?, det_block(gate, dim, 7)?)?;
    let l1 = LstmLayer::new(det_block(gate, dim, 13)?, det_block(gate, dim, 17)?)?;
    LstmPredictor::new(det_weights(embed_len, 0.2, 3), vocab, dim, vec![l0, l1])
}

fn det_block(out_d: usize, in_d: usize, seed: usize) -> Result<Int4LinearBlock, &'static str> {
    let len = out_d.checked_mul(in_d).ok_or("block weight len overflow")?;
    let weights = det_weights(len, 0.2, seed);
    let bias = det_weights(out_d, 0.1, seed.wrapping_add(1));
    Int4LinearBlock::from_f32(&weights, Some(&bias), out_d, in_d, 4)
}

fn det_weights(len: usize, scale: f32, seed: usize) -> Vec<f32> {
    let step = scale / 9.0;
    (0..len)
        .map(|idx| {
            let mixed = idx.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17)) % 19;
            (mixed as f32 - 9.0) * step
        })
        .collect()
}

fn flush_segment(
    buf: &mut Vec<TransducerToken>,
    vocab: &ParakeetVocab,
    blank_id: u32,
    frame_shift: f32,
    out: &mut Vec<crate::Segment>,
) {
    if buf.is_empty() {
        return;
    }
    let ids: Vec<u32> = buf.iter().map(|t| t.token_id).collect();
    let text = vocab.decode_ids(&ids, blank_id);
    if !text.is_empty() {
        let start = buf[0].start_secs(frame_shift);
        let end = buf[buf.len() - 1].end_secs(frame_shift).max(start);
        out.push(crate::Segment {
            start,
            end,
            text,
            tokens: ids,
        });
    }
    buf.clear();
}

fn group_tokens_into_segments(
    tokens: &[TransducerToken],
    vocab: &ParakeetVocab,
    blank_id: u32,
    frame_shift: f32,
) -> Vec<crate::Segment> {
    const MAX_PAUSE_SECS: f32 = 0.8;
    const MAX_TOKENS_PER_CUE: usize = 24;
    let mut segments = Vec::new();
    let mut cur: Vec<TransducerToken> = Vec::new();
    for &tok in tokens {
        let piece = vocab.token(tok.token_id).unwrap_or("");
        let starts_word = piece.starts_with('\u{2581}');
        if let Some(prev) = cur.last() {
            let gap = tok.start_secs(frame_shift) - prev.end_secs(frame_shift);
            if gap >= MAX_PAUSE_SECS || (cur.len() >= MAX_TOKENS_PER_CUE && starts_word) {
                flush_segment(&mut cur, vocab, blank_id, frame_shift, &mut segments);
            }
        }
        cur.push(tok);
        let ends_sentence = piece.ends_with('.') || piece.ends_with('?') || piece.ends_with('!');
        if ends_sentence {
            flush_segment(&mut cur, vocab, blank_id, frame_shift, &mut segments);
        }
    }
    flush_segment(&mut cur, vocab, blank_id, frame_shift, &mut segments);
    segments
}

#[cfg(test)]
#[path = "parakeet_runtime_tests.rs"]
mod tests;
