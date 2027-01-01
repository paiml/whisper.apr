//! Single-window end-to-end forced alignment API on `WhisperApr` (#236).
#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};
use core::fmt::Write as _;

use super::align_output::AlignReport;
use super::teacher_force::{
    align_teacher_forced, TeacherForceConfig, TeacherForceInput, WordTokenSpan, SAMPLES_PER_FRAME,
    WHISPER_SAMPLE_RATE,
};
use crate::error::{WhisperError, WhisperResult};
use crate::model::LayerNorm;
use crate::tokenizer::{special_tokens, BpeTokenizer, Tokenizer};
use crate::WhisperApr;

/// Maximum samples in a single 30-second Whisper alignment window (`30 * 16_000`).
pub const MAX_WINDOW_SAMPLES: usize = 30 * (WHISPER_SAMPLE_RATE as usize);

/// Build the causal decoder prompt for forced alignment (`.en` vs multilingual).
pub fn build_align_prompt(vocab_size: usize, language: Option<&str>) -> WhisperResult<Vec<u32>> {
    let specials = special_tokens::SpecialTokens::for_vocab_size(vocab_size);
    if !specials.is_multilingual {
        if let Some(lang) = language.filter(|&l| l != "en") {
            return Err(WhisperError::Config(format!(
                "align: English-only model does not support language '{lang}'"
            )));
        }
        return Ok(vec![specials.sot, specials.no_timestamps]);
    }
    let lang = language.unwrap_or("en");
    let offset = special_tokens::language_offset(lang)
        .ok_or_else(|| WhisperError::Config(format!("align: unsupported language '{lang}'")))?;
    Ok(vec![
        specials.sot,
        specials.lang_base + offset,
        specials.transcribe,
        specials.no_timestamps,
    ])
}

/// Constant-memory streaming FIPS 180-4 SHA-256 hasher.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], chunk: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut va, mut vb, mut vc, mut vd, mut ve, mut vf, mut vg, mut vh] = *state;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
            let ch = (ve & vf) ^ ((!ve) & vg);
            let t1 = vh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
            let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
            let t2 = s0.wrapping_add(maj);
            vh = vg;
            vg = vf;
            vf = ve;
            ve = vd.wrapping_add(t1);
            vd = vc;
            vc = vb;
            vb = va;
            va = t1.wrapping_add(t2);
        }
        for (dst, add) in state.iter_mut().zip([va, vb, vc, vd, ve, vf, vg, vh]) {
            *dst = dst.wrapping_add(add);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        let mut chunks = data.chunks_exact(64);
        for chunk in &mut chunks {
            Self::compress_block(&mut self.state, chunk);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn update_u64(&mut self, v: u64) {
        self.update(&v.to_le_bytes());
    }

    fn update_f32s(&mut self, vals: &[f32]) {
        self.update_u64(vals.len() as u64);
        let mut tmp = [0u8; 64];
        let mut chunks = vals.chunks_exact(16);
        for chunk in &mut chunks {
            for (i, &v) in chunk.iter().enumerate() {
                tmp[i * 4..(i + 1) * 4].copy_from_slice(&v.to_bits().to_le_bytes());
            }
            self.update(&tmp);
        }
        for &v in chunks.remainder() {
            self.update(&v.to_bits().to_le_bytes());
        }
    }

    fn update_u16s(&mut self, vals: &[u16]) {
        self.update_u64(vals.len() as u64);
        let mut tmp = [0u8; 64];
        let mut chunks = vals.chunks_exact(32);
        for chunk in &mut chunks {
            for (i, &v) in chunk.iter().enumerate() {
                tmp[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
            }
            self.update(&tmp);
        }
        for &v in chunks.remainder() {
            self.update(&v.to_le_bytes());
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            Self::compress_block(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.buf);
        let mut hex = String::with_capacity(64);
        for word in self.state {
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest returned as 64 lowercase hex characters.
#[cfg(test)]
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

/// Streams a regular file in 64 KiB heap chunks and returns its 64-char lowercase SHA-256 hex digest.
///
/// Fails closed on non-regular files (directories, FIFOs, character devices such as `/dev/zero`),
/// uses `O_NONBLOCK` on Linux/macOS to prevent blocking on a TOCTOU FIFO swap, validates the opened
/// file descriptor via `fstat`, and retries reads interrupted by `EINTR`.
#[cfg(feature = "cli")]
pub(crate) fn sha256_file_hex(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::{Error, ErrorKind, Read};

    let pre_meta = std::fs::metadata(path)?;
    if !pre_meta.is_file() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!("{}: not a regular file", path.display()),
        ));
    }

    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "powerpc64",
            target_arch = "s390x"
        )
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NONBLOCK is 0o4000 (0x800) on these Linux architectures.
        opts.custom_flags(0o4000);
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NONBLOCK is 0x0004 on macOS.
        opts.custom_flags(0x0004);
    }

    let mut file = opts.open(path)?;
    let fd_meta = file.metadata()?;
    if !fd_meta.is_file() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!(
                "{}: opened descriptor is not a regular file",
                path.display()
            ),
        ));
    }

    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 65_536];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(hasher.finalize_hex())
}

fn hash_layer_norm(h: &mut Sha256, ln: &LayerNorm) {
    h.update_f32s(&ln.weight);
    h.update_f32s(&ln.bias);
}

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

fn slice_heads(
    raw: &[Vec<f32>],
    p: usize,
    nt: usize,
    ef: usize,
    af: usize,
) -> WhisperResult<Vec<Vec<f32>>> {
    if ef == 0 || af == 0 || af > ef {
        return Err(WhisperError::Model(String::from(
            "align: invalid cross-attention frame dimensions",
        )));
    }
    let need = p
        .checked_add(nt)
        .and_then(|rows| rows.checked_mul(ef))
        .ok_or_else(|| WhisperError::Model(String::from("align: cross-attention size overflow")))?;
    let mut out_heads = Vec::with_capacity(raw.len());
    for w in raw {
        if w.len() < need {
            return Err(WhisperError::Model(String::from(
                "align: cross-attention map shorter than causal sequence",
            )));
        }
        let mut out = Vec::with_capacity(nt * af);
        for t in 0..nt {
            let s = (p + t) * ef;
            out.extend_from_slice(&w[s..s + af]);
        }
        out_heads.push(out);
    }
    Ok(out_heads)
}

impl WhisperApr {
    /// Deterministic 64-char hex SHA-256 fingerprint of this model's geometry and all weights.
    #[must_use]
    pub fn model_sha256(&self) -> String {
        let mut h = Sha256::new();
        let cfg = self.model_config();
        for val in [
            cfg.n_vocab,
            cfg.n_audio_ctx,
            cfg.n_audio_state,
            cfg.n_audio_head,
            cfg.n_audio_layer,
            cfg.n_text_ctx,
            cfg.n_text_state,
            cfg.n_text_head,
            cfg.n_text_layer,
            cfg.n_mels,
        ] {
            h.update(&val.to_le_bytes());
        }
        let enc = self.encoder();
        match enc.conv_frontend() {
            Some(cf) => {
                h.update(&[1u8]);
                h.update_f32s(&cf.conv1.weight);
                h.update_f32s(&cf.conv1.bias);
                h.update_f32s(&cf.conv2.weight);
                h.update_f32s(&cf.conv2.bias);
            }
            None => h.update(&[0u8]),
        }
        h.update_f32s(enc.positional_embedding());
        h.update_u64(enc.blocks().len() as u64);
        for blk in enc.blocks() {
            hash_layer_norm(&mut h, &blk.ln1);
            blk.self_attn.hash_weights(&mut |b| h.update(b));
            hash_layer_norm(&mut h, &blk.ln2);
            blk.ffn.fc1.hash_weights(&mut |b| h.update(b));
            blk.ffn.fc2.hash_weights(&mut |b| h.update(b));
        }
        hash_layer_norm(&mut h, enc.ln_post());
        match enc.ln_post_rms() {
            Some(rms) => {
                h.update(&[1u8]);
                h.update_f32s(&rms.weight);
            }
            None => h.update(&[0u8]),
        }

        let dec = self.decoder();
        h.update_f32s(dec.token_embedding());
        match dec.token_embedding_f16() {
            Some(f16s) => {
                h.update(&[1u8]);
                h.update_u16s(f16s);
            }
            None => h.update(&[0u8]),
        }
        h.update_f32s(dec.positional_embedding());
        h.update_u64(dec.blocks().len() as u64);
        for blk in dec.blocks() {
            hash_layer_norm(&mut h, &blk.ln1);
            blk.self_attn.hash_weights(&mut |b| h.update(b));
            hash_layer_norm(&mut h, &blk.ln2);
            blk.cross_attn.hash_weights(&mut |b| h.update(b));
            hash_layer_norm(&mut h, &blk.ln3);
            blk.ffn.fc1.hash_weights(&mut |b| h.update(b));
            blk.ffn.fc2.hash_weights(&mut |b| h.update(b));
        }
        hash_layer_norm(&mut h, dec.ln_post());
        match dec.ln_post_rms() {
            Some(rms) => {
                h.update(&[1u8]);
                h.update_f32s(&rms.weight);
            }
            None => h.update(&[0u8]),
        }
        h.finalize_hex()
    }

    /// Align a single `<= 30s` 16 kHz audio window against known reference text.
    pub fn align_window(
        &self,
        audio: &[f32],
        known_text: &str,
        config: &TeacherForceConfig,
    ) -> WhisperResult<AlignReport> {
        self.align_window_with_language(audio, known_text, None, config)
    }

    /// Align a single `<= 30s` 16 kHz audio window with an explicit optional ISO-639-1 language.
    pub fn align_window_with_language(
        &self,
        audio: &[f32],
        known_text: &str,
        language: Option<&str>,
        config: &TeacherForceConfig,
    ) -> WhisperResult<AlignReport> {
        let model_sha = self.model_sha256();
        self.align_window_with_sha(audio, known_text, language, config, &model_sha)
    }

    pub(crate) fn align_window_with_sha(
        &self,
        audio: &[f32],
        known_text: &str,
        language: Option<&str>,
        config: &TeacherForceConfig,
        model_sha: &str,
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
        let d_model = cfg.n_text_state as usize;
        let enc_frames = if d_model == 0 {
            0
        } else {
            enc_out.len() / d_model
        };
        if enc_frames == 0 {
            return Err(WhisperError::Model(String::from(
                "align: encoder produced zero frames",
            )));
        }
        let active = ((audio.len() as u64).div_ceil(SAMPLES_PER_FRAME) as usize)
            .min(enc_frames)
            .max(1);
        let heads = if config.alignment_heads.is_empty() {
            default_alignment_heads(cfg.n_text_layer as usize, cfg.n_text_head as usize)
        } else {
            config.alignment_heads.clone()
        };
        let prompt = build_align_prompt(cfg.n_vocab as usize, language)?;
        let prompt_len = prompt.len();
        let mut seq = prompt;
        seq.extend_from_slice(&word_tokens);
        let (logits, raw) = self
            .decoder()
            .forward_with_cross_attention(&seq, &enc_out, &heads)?;
        // Causal shift: position (prompt_len - 1) predicts word_tokens[0], and
        // position (prompt_len - 1 + t) predicts word_tokens[t] for both logits and cross-attn.
        let causal_start = prompt_len.saturating_sub(1);
        let vocab = cfg.n_vocab as usize;
        let logit_start = causal_start
            .checked_mul(vocab)
            .ok_or_else(|| WhisperError::Model(String::from("align: logit offset overflow")))?;
        let logit_end = causal_start
            .checked_add(word_tokens.len())
            .and_then(|rows| rows.checked_mul(vocab))
            .ok_or_else(|| WhisperError::Model(String::from("align: logit end overflow")))?;
        if logits.len() < logit_end {
            return Err(WhisperError::Model(String::from(
                "align: decoder logits shorter than causal sequence",
            )));
        }
        let causal_logits = &logits[logit_start..logit_end];
        let cross_attn = vec![slice_heads(
            &raw,
            causal_start,
            word_tokens.len(),
            enc_frames,
            active,
        )?];
        let frame_energy = frame_rms_energy(audio, active);
        let mut tf_cfg = config.clone();
        tf_cfg.alignment_heads.clear();
        let inp = TeacherForceInput {
            model_sha256: model_sha,
            total_samples: audio.len() as u64,
            decoder_logits: causal_logits,
            vocab_size: vocab,
            prompt_len: 0,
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
