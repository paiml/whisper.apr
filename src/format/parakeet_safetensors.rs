//! Clean-room `.safetensors` reader and SentencePiece vocab decoder for Parakeet-TDT.

use super::parakeet_convert as pc;
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};
use pc::{PackedInt4Tensor, ParakeetAprMetadata, ParakeetKeyMapper, ParakeetQuantMode};

type Res<T> = Result<T, &'static str>;

const MAX_JSON_DEPTH: usize = 64;

/// Supported floating-point element dtypes in a `.safetensors` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorDtype {
    /// 32-bit IEEE-754 float (`"F32"`).
    F32,
    /// 16-bit IEEE-754 half float (`"F16"`).
    F16,
    /// 16-bit brain float (`"BF16"`).
    Bf16,
}

impl SafetensorDtype {
    /// Width of one tensor element in bytes.
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

/// Parsed tensor descriptor from a `.safetensors` JSON header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorEntry {
    /// Original tensor key.
    pub name: String,
    /// Element storage dtype.
    pub dtype: SafetensorDtype,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Inclusive byte offset relative to `data_base`.
    pub data_start: usize,
    /// Exclusive byte offset relative to `data_base`.
    pub data_end: usize,
}

fn take_str<'a>(s: &mut &'a str) -> Res<&'a str> {
    let r = s
        .trim_start()
        .strip_prefix('"')
        .ok_or("expected JSON string")?;
    let mut esc = false;
    for (i, b) in r.bytes().enumerate() {
        if b == b'"' && !esc {
            *s = &r[i + 1..];
            return Ok(&r[..i]);
        }
        esc = b == b'\\' && !esc;
    }
    Err("unterminated JSON string")
}

fn take_obj<'a>(s: &mut &'a str) -> Res<&'a str> {
    let start = s
        .trim_start()
        .strip_prefix('{')
        .ok_or("expected '{' in JSON")?;
    let mut cur = start;
    let mut depth = 1usize;
    while let Some(c) = cur.chars().next() {
        if c == '"' {
            let _ = take_str(&mut cur)?;
            continue;
        }
        cur = &cur[c.len_utf8()..];
        if c == '{' {
            depth = depth.checked_add(1).ok_or("JSON nesting overflow")?;
            if depth > MAX_JSON_DEPTH {
                return Err("JSON nesting depth exceeded");
            }
        } else if c == '}' {
            depth = depth.checked_sub(1).ok_or("unbalanced JSON braces")?;
            if depth == 0 {
                let inner_len = start
                    .len()
                    .checked_sub(cur.len())
                    .and_then(|n| n.checked_sub(1))
                    .ok_or("JSON object slice underflow")?;
                *s = cur;
                return Ok(&start[..inner_len]);
            }
        }
    }
    Err("unterminated JSON object")
}

fn take_usize_array(s: &mut &str) -> Res<Vec<usize>> {
    let after_open = s
        .trim_start()
        .strip_prefix('[')
        .ok_or("expected '[' for JSON array")?;
    let (raw, rest) = after_open
        .split_once(']')
        .ok_or("unterminated JSON array")?;
    *s = rest;
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            return Err("empty element in JSON integer array");
        }
        let val = trimmed
            .parse::<usize>()
            .map_err(|_| "invalid unsigned integer in JSON array")?;
        out.push(val);
    }
    Ok(out)
}

fn expect_comma_or_end(s: &mut &str) -> Res<bool> {
    *s = s.trim_start();
    if s.is_empty() {
        return Ok(false);
    }
    let rest = s
        .strip_prefix(',')
        .ok_or("expected ',' between JSON fields")?;
    *s = rest.trim_start();
    if s.is_empty() {
        return Err("trailing comma in JSON object");
    }
    Ok(true)
}

fn parse_dtype(label: &str) -> Res<SafetensorDtype> {
    match label {
        "F32" => Ok(SafetensorDtype::F32),
        "F16" => Ok(SafetensorDtype::F16),
        "BF16" => Ok(SafetensorDtype::Bf16),
        _ => Err("unsupported safetensors dtype"),
    }
}

fn checked_byte_len(shape: &[usize], dtype: SafetensorDtype) -> Res<usize> {
    shape
        .iter()
        .try_fold(dtype.element_bytes(), |acc, &d| acc.checked_mul(d))
        .ok_or("tensor byte size overflow")
}

fn parse_entry(mut body: &str, name: &str, base: usize, file_len: usize) -> Res<SafetensorEntry> {
    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    while !body.trim().is_empty() {
        let key = take_str(&mut body)?;
        body = body
            .trim_start()
            .strip_prefix(':')
            .ok_or("expected ':' in tensor entry")?;
        match key {
            "dtype" if dtype.is_none() => dtype = Some(parse_dtype(take_str(&mut body)?)?),
            "shape" if shape.is_none() => shape = Some(take_usize_array(&mut body)?),
            "data_offsets" if offsets.is_none() => offsets = Some(take_usize_array(&mut body)?),
            _ => return Err("unexpected or duplicate field in tensor entry"),
        }
        if !expect_comma_or_end(&mut body)? {
            break;
        }
    }
    let dtype = dtype.ok_or("missing dtype field")?;
    let shape = shape.ok_or("missing shape field")?;
    let offsets = offsets.ok_or("missing data_offsets field")?;
    let (data_start, data_end) = validate_entry_offsets(&offsets, &shape, dtype, base, file_len)?;
    Ok(SafetensorEntry {
        name: String::from(name),
        dtype,
        shape,
        data_start,
        data_end,
    })
}

fn validate_entry_offsets(
    offsets: &[usize],
    shape: &[usize],
    dtype: SafetensorDtype,
    base: usize,
    file_len: usize,
) -> Res<(usize, usize)> {
    let [start, end] = *offsets else {
        return Err("invalid tensor data_offsets");
    };
    if start > end {
        return Err("invalid tensor data_offsets");
    }
    let abs_start = base
        .checked_add(start)
        .ok_or("tensor start offset overflow")?;
    let abs_end = base.checked_add(end).ok_or("tensor end offset overflow")?;
    if abs_start > abs_end || abs_end > file_len {
        return Err("tensor data_offsets out of bounds");
    }
    let span = end
        .checked_sub(start)
        .ok_or("tensor offset span underflow")?;
    if span != checked_byte_len(shape, dtype)? {
        return Err("tensor data_offsets span does not match shape and dtype");
    }
    Ok((start, end))
}

/// Parse a `.safetensors` binary header and return `(entries, data_base)`.
pub fn parse_safetensors_header(
    bytes: &[u8],
) -> Result<(Vec<SafetensorEntry>, usize), &'static str> {
    let h = bytes
        .get(..8)
        .ok_or("safetensors buffer shorter than 8 bytes")?;
    let raw = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]];
    let len = usize::try_from(u64::from_le_bytes(raw)).map_err(|_| "header length overflow")?;
    if len == 0 {
        return Err("empty safetensors header");
    }
    let base = 8usize.checked_add(len).ok_or("header offset overflow")?;
    let hdr_bytes = bytes
        .get(8..base)
        .ok_or("truncated safetensors header payload")?;
    let mut hdr = core::str::from_utf8(hdr_bytes).map_err(|_| "non-UTF-8 safetensors header")?;
    let mut body = take_obj(&mut hdr)?;
    if !hdr.trim().is_empty() {
        return Err("trailing data after safetensors JSON header");
    }
    let mut entries: Vec<SafetensorEntry> = Vec::new();
    while !body.trim().is_empty() {
        let key = take_str(&mut body)?;
        body = body
            .trim_start()
            .strip_prefix(':')
            .ok_or("expected ':' in safetensors header")?;
        let blk = take_obj(&mut body)?;
        if key != "__metadata__" {
            if entries.iter().any(|e| e.name == key) {
                return Err("duplicate tensor key in safetensors header");
            }
            entries.push(parse_entry(blk, key, base, bytes.len())?);
        }
        if !expect_comma_or_end(&mut body)? {
            break;
        }
    }
    Ok((entries, base))
}

/// Convert an IEEE-754 binary16 bit pattern to `f32`.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 31);
    let frac = u32::from(bits & 1023);
    let shift = frac.leading_zeros().saturating_sub(21);
    f32::from_bits(match (exp, frac) {
        (0, 0) => sign,
        (0, frac) => sign | ((113 - shift) << 23) | (((frac << shift) & 1023) << 13),
        (31, frac) => sign | (0xFF << 23) | (frac << 13),
        (exp, frac) => sign | ((exp + 112) << 23) | (frac << 13),
    })
}

/// Convert a bfloat16 bit pattern to `f32`.
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn decode_finite_f32_slice(raw: &[u8], dtype: SafetensorDtype, count: usize) -> Res<Vec<f32>> {
    let mut out = Vec::with_capacity(count);
    let elem_bytes = dtype.element_bytes();
    for chunk in raw.chunks_exact(elem_bytes) {
        let val = match dtype {
            SafetensorDtype::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            SafetensorDtype::F16 => f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
            SafetensorDtype::Bf16 => bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
        };
        if !val.is_finite() {
            return Err("non-finite tensor value");
        }
        out.push(val);
    }
    Ok(out)
}

/// Extract a tensor payload from a `.safetensors` buffer as finite IEEE-754 `f32` values.
pub fn extract_tensor_f32(
    bytes: &[u8],
    base: usize,
    entry: &SafetensorEntry,
) -> Result<Vec<f32>, &'static str> {
    if entry.data_start > entry.data_end {
        return Err("inverted tensor data_offsets");
    }
    let need = checked_byte_len(&entry.shape, entry.dtype)?;
    let start = base
        .checked_add(entry.data_start)
        .ok_or("tensor start offset overflow")?;
    let end = base
        .checked_add(entry.data_end)
        .ok_or("tensor end offset overflow")?;
    let raw = bytes
        .get(start..end)
        .ok_or("tensor payload out of bounds")?;
    if raw.len() != need {
        return Err("tensor payload byte size mismatch");
    }
    let count = need / entry.dtype.element_bytes();
    decode_finite_f32_slice(raw, entry.dtype, count)
}

/// SentencePiece vocabulary table for Parakeet-TDT token decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetVocab(Vec<String>);

impl ParakeetVocab {
    /// Parse a `\t`-separated SentencePiece `.vocab` TSV table.
    pub fn from_vocab_tsv(tsv: &str) -> Result<Self, &'static str> {
        let mut tokens = Vec::new();
        for line in tsv.lines() {
            if line.is_empty() {
                continue;
            }
            let piece = line.split('\t').next().unwrap_or(line);
            if piece.is_empty() {
                return Err("empty token piece in vocab TSV");
            }
            tokens.push(String::from(piece));
        }
        if tokens.is_empty() {
            return Err("empty vocab TSV");
        }
        Ok(Self(tokens))
    }

    /// Number of token entries in the vocabulary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the vocabulary contains no tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Look up the raw SentencePiece token string for `id`.
    #[must_use]
    pub fn token(&self, id: u32) -> Option<&str> {
        usize::try_from(id)
            .ok()
            .and_then(|idx| self.0.get(idx))
            .map(String::as_str)
    }

    /// Decode token IDs into text, mapping `▁` (U+2581) to spaces and skipping `blank_id`.
    #[must_use]
    pub fn decode_ids(&self, ids: &[u32], blank_id: u32) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == blank_id {
                continue;
            }
            if let Some(piece) = self.token(id) {
                out.extend(piece.chars().map(|c| if c == '\u{2581}' { ' ' } else { c }));
            }
        }
        String::from(out.trim_start_matches(' '))
    }
}

/// Converted Parakeet-TDT tensor payload and validated APR provenance metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertedParakeetBundle {
    /// Validated APR v2 provenance metadata (`CC-BY-4.0`).
    pub metadata: ParakeetAprMetadata,
    /// Unquantized FP32 tensors `(apr_key, shape, values)`.
    pub f32_tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    /// Group-32 INT4 quantized tensors `(apr_key, packed)`.
    pub int4_tensors: Vec<(String, PackedInt4Tensor)>,
}

/// Parse, remap, and convert a Parakeet-TDT `.safetensors` buffer into an APR bundle.
pub fn convert_safetensors_buffer(
    bytes: &[u8],
    quant: ParakeetQuantMode,
    arch: &str,
) -> Result<ConvertedParakeetBundle, &'static str> {
    let (entries, base) = parse_safetensors_header(bytes)?;
    let metadata = pc::build_parakeet_apr_metadata(arch, quant, entries.len())?;
    let (mut f32_tensors, mut int4_tensors) = (Vec::new(), Vec::new());
    for entry in entries {
        let apr_key = ParakeetKeyMapper::map_key(&entry.name)?;
        let values = extract_tensor_f32(bytes, base, &entry)?;
        if quant == ParakeetQuantMode::Int4Group32 {
            int4_tensors.push((apr_key, pc::quantize_group32_int4(&values, entry.shape)?));
        } else {
            f32_tensors.push((apr_key, entry.shape, values));
        }
    }
    Ok(ConvertedParakeetBundle {
        metadata,
        f32_tensors,
        int4_tensors,
    })
}

#[cfg(test)]
#[path = "parakeet_safetensors_tests.rs"]
mod tests;
