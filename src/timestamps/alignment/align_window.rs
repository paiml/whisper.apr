//! Single-window end-to-end forced alignment API on `WhisperApr` (#236).
use super::align_output::AlignReport;
use super::teacher_force::{
    align_teacher_forced, TeacherForceConfig, TeacherForceInput, WordTokenSpan, SAMPLES_PER_FRAME,
    WHISPER_SAMPLE_RATE,
};
use crate::error::{WhisperError, WhisperResult};
use crate::tokenizer::{special_tokens, BpeTokenizer, Tokenizer};
use crate::WhisperApr;
#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};

/// Maximum samples in a single 30-second Whisper alignment window (`30 * 16_000`).
pub const MAX_WINDOW_SAMPLES: usize = 30 * (WHISPER_SAMPLE_RATE as usize);
const LANG_EN_TOKEN: u32 = 50_259;

/// Return standard Whisper alignment `(layer, head)` pairs for known geometries.
///
/// Falls back to all heads in `(n_layers / 2)..n_layers` for custom geometries,
/// or an empty `Vec` if `n_layers == 0 || n_heads == 0`.
pub fn default_alignment_heads(n_layers: usize, n_heads: usize) -> Vec<(usize, usize)> {
    if n_layers == 0 || n_heads == 0 {
        return Vec::new();
    }
    match (n_layers, n_heads) {
        (4, 6) => vec![(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
        (6, 8) => vec![
            (3, 1),
            (4, 2),
            (4, 3),
            (4, 7),
            (5, 1),
            (5, 2),
            (5, 4),
            (5, 6),
        ],
        (12, 12) => [
            [(5, 3), (5, 9), (8, 0), (8, 4), (8, 7)],
            [(8, 8), (9, 0), (9, 7), (9, 9), (10, 5)],
        ]
        .concat(),
        (24, 16) => vec![(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
        (32, 20) => [
            [(7, 0), (10, 17), (12, 18), (13, 12), (16, 1)],
            [(17, 7), (19, 11), (21, 4), (24, 1), (25, 6)],
        ]
        .concat(),
        (4, 20) => vec![(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)],
        _ => ((n_layers / 2)..n_layers)
            .flat_map(|l| (0..n_heads).map(move |h| (l, h)))
            .collect(),
    }
}

/// Split known reference text by whitespace and encode each word into contiguous token spans.
pub fn tokenize_known_words(
    tokenizer: &BpeTokenizer,
    text: &str,
) -> WhisperResult<(Vec<u32>, Vec<WordTokenSpan>)> {
    let (mut tokens, mut spans) = (Vec::new(), Vec::new());
    for (idx, word) in text.split_whitespace().enumerate() {
        let piece = if idx == 0 {
            String::from(word)
        } else {
            format!(" {word}")
        };
        let ids = tokenizer.encode(&piece)?;
        if ids.is_empty() {
            return Err(WhisperError::Tokenizer(format!(
                "align: empty tokens for '{word}'"
            )));
        }
        let token_start = tokens.len();
        tokens.extend_from_slice(&ids);
        spans.push(WordTokenSpan {
            word: String::from(word),
            token_start,
            token_end: tokens.len(),
        });
    }
    if spans.is_empty() {
        return Err(WhisperError::Config(String::from(
            "align: known_text is empty",
        )));
    }
    Ok((tokens, spans))
}

/// Compute per-frame RMS energy over `SAMPLES_PER_FRAME` (320) sample windows.
pub fn frame_rms_energy(audio: &[f32], n_frames: usize) -> Vec<f32> {
    let spf = SAMPLES_PER_FRAME as usize;
    let mut energy = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let start = f.saturating_mul(spf);
        if start >= audio.len() {
            energy.push(0.0);
            continue;
        }
        let slice = &audio[start..start.saturating_add(spf).min(audio.len())];
        let mean_sq = slice.iter().map(|&x| x * x).sum::<f32>() / slice.len() as f32;
        energy.push(mean_sq.sqrt());
    }
    energy
}

fn slice_heads(raw: &[Vec<f32>], p: usize, nt: usize, ef: usize, af: usize) -> Vec<Vec<f32>> {
    raw.iter()
        .map(|w| {
            let mut out = Vec::with_capacity(nt * af);
            for t in 0..nt {
                let s = (p + t) * ef;
                out.extend_from_slice(&w[s..s + af]);
            }
            out
        })
        .collect()
}

impl WhisperApr {
    /// Align a single `<= 30s` 16 kHz audio window against known reference text.
    pub fn align_window(
        &self,
        audio: &[f32],
        known_text: &str,
        config: &TeacherForceConfig,
    ) -> WhisperResult<AlignReport> {
        if audio.is_empty() || audio.len() > MAX_WINDOW_SAMPLES {
            return Err(WhisperError::Audio(format!(
                "align: bad audio len {}",
                audio.len()
            )));
        }
        if audio.iter().any(|s| !s.is_finite()) {
            return Err(WhisperError::Audio(String::from("align: non-finite audio")));
        }
        let Tokenizer::Bpe(bpe) = self.raw_tokenizer() else {
            return Err(WhisperError::Model(String::from(
                "align_window requires Whisper BPE",
            )));
        };
        let (word_tokens, words) = tokenize_known_words(bpe, known_text)?;
        let enc_out = self.encode(&self.compute_mel(audio)?)?;
        let cfg = self.model_config();
        let enc_frames = enc_out.len() / (cfg.n_text_state as usize);
        let active = ((audio.len() as u64).div_ceil(SAMPLES_PER_FRAME) as usize)
            .min(enc_frames)
            .max(1);
        let heads = if config.alignment_heads.is_empty() {
            default_alignment_heads(cfg.n_text_layer as usize, cfg.n_text_head as usize)
        } else {
            config.alignment_heads.clone()
        };
        let mut seq = vec![
            special_tokens::SOT,
            LANG_EN_TOKEN,
            special_tokens::TRANSCRIBE,
            special_tokens::NO_TIMESTAMPS,
        ];
        seq.extend_from_slice(&word_tokens);
        let (logits, raw) = self
            .decoder()
            .forward_with_cross_attention(&seq, &enc_out, &heads)?;
        let cross_attn = vec![slice_heads(&raw, 4, word_tokens.len(), enc_frames, active)];
        let frame_energy = frame_rms_energy(audio, active);
        let mut tf_cfg = config.clone();
        tf_cfg.alignment_heads.clear();
        let inp = TeacherForceInput {
            model_sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            total_samples: audio.len() as u64,
            decoder_logits: &logits,
            vocab_size: cfg.n_vocab as usize,
            prompt_len: 4,
            text_tokens: &word_tokens,
            words: &words,
            cross_attn: &cross_attn,
            frame_energy: &frame_energy,
        };
        align_teacher_forced(&inp, &tf_cfg, |id| bpe.decode(&[id]).unwrap_or_default())
    }
}

#[cfg(test)]
#[path = "align_window_tests.rs"]
mod tests;
