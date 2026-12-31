//! `.apraudio` 64-byte aligned BLAKE3-verified audio shard format (`PV-WAPR-002`).
//!
//! Layout (all multi-byte integers little-endian):
//! - `[0..8]`   : Magic `b"APRAUD01"`
//! - `[8..12]`  : `version: u32` (`1`)
//! - `[12..16]` : `sample_rate: u32` (`> 0`)
//! - `[16..18]` : `channels: u16` (`>= 1`)
//! - `[18..20]` : `bits_per_sample: u16` (`16` = PCM i16, `32` = IEEE f32)
//! - `[20..24]` : `flags: u32` (`0` in v1)
//! - `[24..32]` : `payload_len: u64` (exact byte length after header)
//! - `[32..64]` : `payload_blake3: [u8; 32]` (BLAKE3-256 of payload bytes)

#[cfg(not(feature = "std"))]
use alloc::{format, vec::Vec};

use crate::error::{WhisperError, WhisperResult};

/// Fixed 64-byte header size for `.apraudio` shards.
pub const APRAUDIO_HEADER_SIZE: usize = 64;
/// 8-byte magic identifying `.apraudio` v1 shards.
pub const APRAUDIO_MAGIC: [u8; 8] = *b"APRAUD01";
/// Current `.apraudio` format version.
pub const APRAUDIO_VERSION: u32 = 1;

// Pure-Rust BLAKE3-256 implementation (official BLAKE3 spec, zero external dependencies).
const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;
const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn g(
    state: &mut [u32; 16],
    idx_a: usize,
    idx_b: usize,
    idx_c: usize,
    idx_d: usize,
    mx: u32,
    my: u32,
) {
    state[idx_a] = state[idx_a].wrapping_add(state[idx_b]).wrapping_add(mx);
    state[idx_d] = (state[idx_d] ^ state[idx_a]).rotate_right(16);
    state[idx_c] = state[idx_c].wrapping_add(state[idx_d]);
    state[idx_b] = (state[idx_b] ^ state[idx_c]).rotate_right(12);
    state[idx_a] = state[idx_a].wrapping_add(state[idx_b]).wrapping_add(my);
    state[idx_d] = (state[idx_d] ^ state[idx_a]).rotate_right(8);
    state[idx_c] = state[idx_c].wrapping_add(state[idx_d]);
    state[idx_b] = (state[idx_b] ^ state[idx_c]).rotate_right(7);
}

fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
}

fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    for r in 0..7 {
        round(&mut s, &m);
        if r < 6 {
            let mut next = [0u32; 16];
            for (i, &p) in MSG_PERM.iter().enumerate() {
                next[i] = m[p];
            }
            m = next;
        }
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

fn words_from_block(block: &[u8]) -> [u32; 16] {
    let mut buf = [0u8; BLOCK_LEN];
    buf[..block.len()].copy_from_slice(block);
    let mut words = [0u32; 16];
    for (w, c) in words.iter_mut().zip(buf.chunks_exact(4)) {
        *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    words
}

fn first_8_words(state: [u32; 16]) -> [u32; 8] {
    let mut out = [0u32; 8];
    out.copy_from_slice(&state[..8]);
    out
}

fn parent_block(left: [u32; 8], right: [u32; 8]) -> [u32; 16] {
    let mut m = [0u32; 16];
    m[..8].copy_from_slice(&left);
    m[8..].copy_from_slice(&right);
    m
}

fn compress_chunk(chunk: &[u8], chunk_counter: u64, is_root: bool) -> [u32; 8] {
    if chunk.is_empty() {
        let flags = CHUNK_START | CHUNK_END | if is_root { ROOT } else { 0 };
        return first_8_words(compress(&IV, &[0u32; 16], chunk_counter, 0, flags));
    }
    let mut cv = IV;
    let total_blocks = chunk.len().div_ceil(BLOCK_LEN);
    for (idx, block) in chunk.chunks(BLOCK_LEN).enumerate() {
        let mut flags = 0u32;
        if idx == 0 {
            flags |= CHUNK_START;
        }
        if idx + 1 == total_blocks {
            flags |= CHUNK_END;
            if is_root {
                flags |= ROOT;
            }
        }
        let words = words_from_block(block);
        cv = first_8_words(compress(
            &cv,
            &words,
            chunk_counter,
            block.len() as u32,
            flags,
        ));
    }
    cv
}

/// Compute the official 32-byte BLAKE3-256 digest of `input`.
#[must_use]
pub fn blake3_256(input: &[u8]) -> [u8; 32] {
    let root_cv = if input.len() <= CHUNK_LEN {
        compress_chunk(input, 0, true)
    } else {
        let mut stack = [[0u32; 8]; 54];
        let mut stack_len = 0usize;
        let last_idx = input.len().div_ceil(CHUNK_LEN) - 1;
        for (i, chunk) in input.chunks(CHUNK_LEN).enumerate() {
            let mut cv = compress_chunk(chunk, i as u64, false);
            if i < last_idx {
                let mut total = (i as u64) + 1;
                while total & 1 == 0 {
                    stack_len -= 1;
                    let left = stack[stack_len];
                    cv = first_8_words(compress(
                        &IV,
                        &parent_block(left, cv),
                        0,
                        BLOCK_LEN as u32,
                        PARENT,
                    ));
                    total >>= 1;
                }
            }
            stack[stack_len] = cv;
            stack_len += 1;
        }
        stack_len -= 1;
        let mut right = stack[stack_len];
        while stack_len > 0 {
            stack_len -= 1;
            let left = stack[stack_len];
            let flags = PARENT | if stack_len == 0 { ROOT } else { 0 };
            right = first_8_words(compress(
                &IV,
                &parent_block(left, right),
                0,
                BLOCK_LEN as u32,
                flags,
            ));
        }
        right
    };
    let mut digest = [0u8; 32];
    for (dst, &w) in digest.chunks_exact_mut(4).zip(root_cv.iter()) {
        dst.copy_from_slice(&w.to_le_bytes());
    }
    digest
}

/// Parsed 64-byte header of an `.apraudio` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AprAudioHeader {
    /// Format version (`1`).
    pub version: u32,
    /// Sample rate in Hz (`> 0`).
    pub sample_rate: u32,
    /// Interleaved audio channels (`>= 1`).
    pub channels: u16,
    /// Bits per sample (`16` = PCM i16, `32` = IEEE f32).
    pub bits_per_sample: u16,
    /// Reserved flags (`0` in v1).
    pub flags: u32,
    /// Exact payload length in bytes.
    pub payload_len: u64,
    /// BLAKE3-256 digest of the payload bytes.
    pub payload_blake3: [u8; 32],
}

impl AprAudioHeader {
    /// Parse and validate a 64-byte `.apraudio` header.
    ///
    /// # Errors
    /// Returns [`WhisperError::Format`] if any header invariant is violated.
    pub fn parse(bytes: &[u8]) -> WhisperResult<Self> {
        if bytes.len() < APRAUDIO_HEADER_SIZE {
            return Err(WhisperError::Format(format!(
                "apraudio header truncated: {} < {APRAUDIO_HEADER_SIZE}",
                bytes.len()
            )));
        }
        if bytes[0..8] != APRAUDIO_MAGIC {
            return Err(WhisperError::Format("invalid apraudio magic".into()));
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != APRAUDIO_VERSION {
            return Err(WhisperError::Format(format!(
                "unsupported apraudio version: {version}"
            )));
        }
        let sample_rate = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let channels = u16::from_le_bytes([bytes[16], bytes[17]]);
        let bits_per_sample = u16::from_le_bytes([bytes[18], bytes[19]]);
        let flags = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let payload_len = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        if sample_rate == 0 || channels == 0 || !matches!(bits_per_sample, 16 | 32) || flags != 0 {
            return Err(WhisperError::Format(format!(
                "invalid apraudio params: sr={sample_rate}, ch={channels}, bps={bits_per_sample}, flags={flags}"
            )));
        }
        let mut payload_blake3 = [0u8; 32];
        payload_blake3.copy_from_slice(&bytes[32..64]);
        Ok(Self {
            version,
            sample_rate,
            channels,
            bits_per_sample,
            flags,
            payload_len,
            payload_blake3,
        })
    }

    /// Serialize this header into its exact 64-byte representation.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; APRAUDIO_HEADER_SIZE] {
        let mut out = [0u8; APRAUDIO_HEADER_SIZE];
        out[0..8].copy_from_slice(&APRAUDIO_MAGIC);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.sample_rate.to_le_bytes());
        out[16..18].copy_from_slice(&self.channels.to_le_bytes());
        out[18..20].copy_from_slice(&self.bits_per_sample.to_le_bytes());
        out[20..24].copy_from_slice(&self.flags.to_le_bytes());
        out[24..32].copy_from_slice(&self.payload_len.to_le_bytes());
        out[32..64].copy_from_slice(&self.payload_blake3);
        out
    }

    /// Bytes per interleaved audio frame (`channels * (bits_per_sample / 8)`).
    #[must_use]
    pub const fn frame_bytes(&self) -> usize {
        (self.channels as usize) * ((self.bits_per_sample / 8) as usize)
    }
}

/// Verified zero-copy reader over a 64-byte-header `.apraudio` shard.
#[derive(Debug, Clone, Copy)]
pub struct AprAudioShardReader<'a> {
    header: AprAudioHeader,
    payload: &'a [u8],
}

impl<'a> AprAudioShardReader<'a> {
    /// Parse a shard and verify exact length, frame alignment, and BLAKE3-256 integrity.
    ///
    /// # Errors
    /// Returns [`WhisperError::Format`] on header error, length/alignment mismatch, or digest mismatch.
    pub fn from_bytes(data: &'a [u8]) -> WhisperResult<Self> {
        let header = AprAudioHeader::parse(data)?;
        let expected_len =
            APRAUDIO_HEADER_SIZE
                .checked_add(usize::try_from(header.payload_len).map_err(|_| {
                    WhisperError::Format("apraudio payload_len overflows usize".into())
                })?)
                .ok_or_else(|| WhisperError::Format("apraudio total length overflow".into()))?;
        if data.len() != expected_len {
            return Err(WhisperError::Format(format!(
                "apraudio length mismatch: got {}, expected {expected_len}",
                data.len()
            )));
        }
        let payload = &data[APRAUDIO_HEADER_SIZE..];
        let frame_bytes = header.frame_bytes();
        if payload.len() % frame_bytes != 0 {
            return Err(WhisperError::Format(format!(
                "apraudio payload {} is not aligned to {frame_bytes}-byte frames",
                payload.len()
            )));
        }
        let actual = blake3_256(payload);
        if actual != header.payload_blake3 {
            return Err(WhisperError::Format(
                "apraudio BLAKE3 checksum mismatch".into(),
            ));
        }
        Ok(Self { header, payload })
    }

    /// Parsed header metadata.
    #[must_use]
    pub const fn header(&self) -> &AprAudioHeader {
        &self.header
    }

    /// Raw verified PCM payload bytes.
    #[must_use]
    pub const fn payload(&self) -> &'a [u8] {
        self.payload
    }

    /// Number of audio frames in the shard.
    #[must_use]
    pub const fn num_frames(&self) -> usize {
        self.payload.len() / self.header.frame_bytes()
    }

    /// Decode interleaved samples to normalized `f32` (`[-1.0, 1.0]` for i16 PCM).
    #[must_use]
    pub fn samples_f32(&self) -> Vec<f32> {
        match self.header.bits_per_sample {
            16 => self
                .payload
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect(),
            _ => self
                .payload
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        }
    }
}

fn encode_shard(
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    payload: &[u8],
) -> WhisperResult<Vec<u8>> {
    if sample_rate == 0 || channels == 0 || !matches!(bits_per_sample, 16 | 32) {
        return Err(WhisperError::Format(
            "invalid apraudio encoding parameters".into(),
        ));
    }
    let frame_bytes = (channels as usize) * ((bits_per_sample / 8) as usize);
    if payload.len() % frame_bytes != 0 {
        return Err(WhisperError::Format("unaligned apraudio payload".into()));
    }
    let header = AprAudioHeader {
        version: APRAUDIO_VERSION,
        sample_rate,
        channels,
        bits_per_sample,
        flags: 0,
        payload_len: payload.len() as u64,
        payload_blake3: blake3_256(payload),
    };
    let mut out = Vec::with_capacity(APRAUDIO_HEADER_SIZE + payload.len());
    out.extend_from_slice(&header.to_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Encode 16-bit PCM samples into a verified `.apraudio` shard.
///
/// # Errors
/// Returns [`WhisperError::Format`] if `sample_rate == 0`, `channels == 0`, or sample count is not divisible by `channels`.
pub fn write_apraudio_i16(
    sample_rate: u32,
    channels: u16,
    samples: &[i16],
) -> WhisperResult<Vec<u8>> {
    let mut payload = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    encode_shard(sample_rate, channels, 16, &payload)
}

/// Encode 32-bit float PCM samples into a verified `.apraudio` shard.
///
/// # Errors
/// Returns [`WhisperError::Format`] if `sample_rate == 0`, `channels == 0`, or sample count is not divisible by `channels`.
pub fn write_apraudio_f32(
    sample_rate: u32,
    channels: u16,
    samples: &[f32],
) -> WhisperResult<Vec<u8>> {
    let mut payload = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    encode_shard(sample_rate, channels, 32, &payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::{string::String, vec};

    fn to_hex(bytes: &[u8; 32]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn blake3_matches_official_vectors_single_and_multi_chunk() {
        assert_eq!(
            to_hex(&blake3_256(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            to_hex(&blake3_256(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        for (len, expected) in [
            (
                1usize,
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            ),
            (
                64,
                "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
            ),
            (
                1024,
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            ),
            (
                2048,
                "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
            ),
            (
                3072,
                "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2",
            ),
        ] {
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            assert_eq!(
                to_hex(&blake3_256(&data)),
                expected,
                "mismatch at len={len}"
            );
        }
    }

    #[test]
    fn apraudio_roundtrip_i16_and_f32_and_detects_corruption() {
        let i16_samples = [0i16, 16384, -16384, 32767];
        let shard = write_apraudio_i16(16_000, 1, &i16_samples).expect("encode i16");
        assert_eq!(shard.len(), APRAUDIO_HEADER_SIZE + 8);
        let reader = AprAudioShardReader::from_bytes(&shard).expect("read i16");
        assert_eq!(reader.num_frames(), 4);
        assert!((reader.samples_f32()[1] - 0.5).abs() < 1e-6);

        let mut corrupted = shard.clone();
        corrupted[APRAUDIO_HEADER_SIZE + 3] ^= 0x01;
        assert!(AprAudioShardReader::from_bytes(&corrupted).is_err());

        let f32_samples = [0.25f32, -0.5, 0.75, -0.125];
        let f32_shard = write_apraudio_f32(16_000, 2, &f32_samples).expect("encode f32");
        let f32_reader = AprAudioShardReader::from_bytes(&f32_shard).expect("read f32");
        assert_eq!(f32_reader.num_frames(), 2);
        assert_eq!(f32_reader.samples_f32(), f32_samples);
    }

    #[test]
    fn apraudio_rejects_malformed_headers_and_lengths() {
        assert!(AprAudioShardReader::from_bytes(&[0u8; 32]).is_err());
        let mut valid = write_apraudio_i16(16_000, 1, &[1, 2]).expect("valid");
        valid.push(0);
        assert!(AprAudioShardReader::from_bytes(&valid).is_err());
        valid.pop();
        valid[0] = b'X';
        assert!(AprAudioShardReader::from_bytes(&valid).is_err());
        assert!(write_apraudio_i16(0, 1, &[1]).is_err());
        assert!(write_apraudio_i16(16_000, 0, &[1]).is_err());
        assert!(write_apraudio_i16(16_000, 2, &[1]).is_err());
    }
}
