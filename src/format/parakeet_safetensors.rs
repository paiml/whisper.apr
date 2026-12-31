//! Clean-room `.safetensors` reader and SentencePiece vocab decoder for Parakeet-TDT.

use super::parakeet_convert as pc;
#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};
use pc::{PackedInt4Tensor, ParakeetAprMetadata, ParakeetKeyMapper, ParakeetQuantMode};

type Res<T> = Result<T, &'static str>;

const MAX_JSON_DEPTH: usize = 64;

/// Supported element dtypes in a `.safetensors` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorDtype {
    /// 32-bit IEEE-754 float (`"F32"`).
    F32,
    /// 16-bit IEEE-754 half float (`"F16"`).
    F16,
    /// 16-bit brain float (`"BF16"`).
    Bf16,
    /// 64-bit signed integer (`"I64"`, e.g. PyTorch `num_batches_tracked` counters).
    I64,
}

impl SafetensorDtype {
    /// Width of one tensor element in bytes.
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::I64 => 8,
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

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn trim_json_ws_start(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_json_ws(bytes[i]) {
        i += 1;
    }
    &s[i..]
}

fn trim_json_ws(s: &str) -> &str {
    let s = trim_json_ws_start(s);
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 && is_json_ws(bytes[end - 1]) {
        end -= 1;
    }
    &s[..end]
}

fn parse_hex4(s: &str) -> Res<(u16, &str)> {
    let bytes = s.as_bytes();
    if bytes.len() < 4 {
        return Err("truncated \\uXXXX escape in JSON string");
    }
    if !bytes[..4].iter().all(u8::is_ascii_hexdigit) {
        return Err("invalid hex digit in \\uXXXX escape");
    }
    let val = u16::from_str_radix(&s[..4], 16).map_err(|_| "invalid \\uXXXX escape")?;
    Ok((val, &s[4..]))
}

fn decode_unicode_escape(s: &str) -> Res<(char, &str)> {
    let (hi, rest) = parse_hex4(s)?;
    if (0xD800..=0xDBFF).contains(&hi) {
        let after_prefix = rest
            .strip_prefix("\\u")
            .ok_or("missing low surrogate in JSON string")?;
        let (lo, rest2) = parse_hex4(after_prefix)?;
        if !(0xDC00..=0xDFFF).contains(&lo) {
            return Err("invalid low surrogate in JSON string");
        }
        let cp = 0x10000u32 + ((u32::from(hi - 0xD800) << 10) | u32::from(lo - 0xDC00));
        let ch = char::from_u32(cp).ok_or("invalid surrogate scalar value")?;
        return Ok((ch, rest2));
    }
    if (0xDC00..=0xDFFF).contains(&hi) {
        return Err("lone low surrogate in JSON string");
    }
    let ch = char::from_u32(u32::from(hi)).ok_or("invalid unicode escape")?;
    Ok((ch, rest))
}

fn decode_escape(s: &str) -> Res<(char, &str)> {
    let Some(esc) = s.chars().next() else {
        return Err("unterminated escape in JSON string");
    };
    let rest = &s[esc.len_utf8()..];
    match esc {
        '"' => Ok(('"', rest)),
        '\\' => Ok(('\\', rest)),
        '/' => Ok(('/', rest)),
        'b' => Ok(('\u{0008}', rest)),
        'f' => Ok(('\u{000C}', rest)),
        'n' => Ok(('\n', rest)),
        'r' => Ok(('\r', rest)),
        't' => Ok(('\t', rest)),
        'u' => decode_unicode_escape(rest),
        _ => Err("invalid JSON escape sequence"),
    }
}

fn take_str(s: &mut &str) -> Res<String> {
    let mut cur = trim_json_ws_start(s)
        .strip_prefix('"')
        .ok_or("expected JSON string")?;
    let mut out = String::new();
    while let Some(c) = cur.chars().next() {
        cur = &cur[c.len_utf8()..];
        if c == '"' {
            *s = cur;
            return Ok(out);
        }
        if (c as u32) <= 0x1F {
            return Err("unescaped control character in JSON string");
        }
        if c == '\\' {
            let (decoded, next) = decode_escape(cur)?;
            out.push(decoded);
            cur = next;
        } else {
            out.push(c);
        }
    }
    Err("unterminated JSON string")
}

fn take_obj<'a>(s: &mut &'a str) -> Res<&'a str> {
    let start = trim_json_ws_start(s)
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

fn parse_json_usize(raw: &str) -> Res<usize> {
    let trimmed = trim_json_ws(raw);
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return Err("empty element in JSON integer array");
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err("leading zero in JSON integer");
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return Err("invalid unsigned integer in JSON array");
    }
    trimmed
        .parse::<usize>()
        .map_err(|_| "unsigned integer overflow in JSON array")
}

fn take_usize_array(s: &mut &str) -> Res<Vec<usize>> {
    let after_open = trim_json_ws_start(s)
        .strip_prefix('[')
        .ok_or("expected '[' for JSON array")?;
    let (raw, rest) = after_open
        .split_once(']')
        .ok_or("unterminated JSON array")?;
    *s = rest;
    if trim_json_ws(raw).is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in raw.split(',') {
        out.push(parse_json_usize(item)?);
    }
    Ok(out)
}

fn expect_comma_or_end(s: &mut &str) -> Res<bool> {
    *s = trim_json_ws_start(s);
    if s.is_empty() {
        return Ok(false);
    }
    let rest = s
        .strip_prefix(',')
        .ok_or("expected ',' between JSON fields")?;
    *s = trim_json_ws_start(rest);
    if s.is_empty() {
        return Err("trailing comma in JSON object");
    }
    Ok(true)
}

fn validate_metadata_obj(mut body: &str) -> Res<()> {
    let mut seen_keys: Vec<String> = Vec::new();
    while !trim_json_ws(body).is_empty() {
        let key = take_str(&mut body)?;
        if seen_keys.iter().any(|k| k == &key) {
            return Err("duplicate key in __metadata__ object");
        }
        seen_keys.push(key);
        body = trim_json_ws_start(body)
            .strip_prefix(':')
            .ok_or("expected ':' in __metadata__ object")?;
        let _val = take_str(&mut body)?;
        if !expect_comma_or_end(&mut body)? {
            break;
        }
    }
    Ok(())
}

fn parse_dtype(label: &str) -> Res<SafetensorDtype> {
    match label {
        "F32" => Ok(SafetensorDtype::F32),
        "F16" => Ok(SafetensorDtype::F16),
        "BF16" => Ok(SafetensorDtype::Bf16),
        "I64" => Ok(SafetensorDtype::I64),
        _ => Err("unsupported safetensors dtype"),
    }
}

fn checked_byte_len(shape: &[usize], dtype: SafetensorDtype) -> Res<usize> {
    shape
        .iter()
        .try_fold(dtype.element_bytes(), |acc, &d| acc.checked_mul(d))
        .ok_or("tensor byte size overflow")
}

fn parse_entry(mut body: &str, name: String, base: usize, file_len: usize) -> Res<SafetensorEntry> {
    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    while !trim_json_ws(body).is_empty() {
        let key = take_str(&mut body)?;
        body = trim_json_ws_start(body)
            .strip_prefix(':')
            .ok_or("expected ':' in tensor entry")?;
        match key.as_str() {
            "dtype" if dtype.is_none() => dtype = Some(parse_dtype(&take_str(&mut body)?)?),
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
        name,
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

fn validate_non_overlapping_offsets(entries: &[SafetensorEntry]) -> Res<()> {
    let mut spans: Vec<(usize, usize)> = entries
        .iter()
        .filter(|e| e.data_start < e.data_end)
        .map(|e| (e.data_start, e.data_end))
        .collect();
    spans.sort_unstable_by_key(|&(start, end)| (start, end));
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err("overlapping tensor data_offsets in safetensors header");
        }
    }
    Ok(())
}

fn parse_header_entries(mut body: &str, base: usize, file_len: usize) -> Res<Vec<SafetensorEntry>> {
    let mut seen_metadata = false;
    let mut entries: Vec<SafetensorEntry> = Vec::new();
    while !trim_json_ws(body).is_empty() {
        let key = take_str(&mut body)?;
        body = trim_json_ws_start(body)
            .strip_prefix(':')
            .ok_or("expected ':' in safetensors header")?;
        let blk = take_obj(&mut body)?;
        if key == "__metadata__" {
            if seen_metadata {
                return Err("duplicate __metadata__ key in safetensors header");
            }
            seen_metadata = true;
            validate_metadata_obj(blk)?;
        } else {
            if entries.iter().any(|e| e.name == key) {
                return Err("duplicate tensor key in safetensors header");
            }
            entries.push(parse_entry(blk, key, base, file_len)?);
        }
        if !expect_comma_or_end(&mut body)? {
            break;
        }
    }
    validate_non_overlapping_offsets(&entries)?;
    Ok(entries)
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
    let body = take_obj(&mut hdr)?;
    if !trim_json_ws(hdr).is_empty() {
        return Err("trailing data after safetensors JSON header");
    }
    let entries = parse_header_entries(body, base, bytes.len())?;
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
    if dtype == SafetensorDtype::I64 {
        return Err("cannot decode I64 tensor as f32");
    }
    let mut out = Vec::with_capacity(count);
    let elem_bytes = dtype.element_bytes();
    for chunk in raw.chunks_exact(elem_bytes) {
        let val = match dtype {
            SafetensorDtype::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            SafetensorDtype::F16 => f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
            SafetensorDtype::Bf16 => bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])),
            SafetensorDtype::I64 => return Err("cannot decode I64 tensor as f32"),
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
    ///
    /// Strips at most one trailing EOF newline (`\r\n` or `\n`) and rejects any
    /// blank line so SentencePiece token IDs can never silently shift.
    pub fn from_vocab_tsv(tsv: &str) -> Result<Self, &'static str> {
        let trimmed = tsv
            .strip_suffix("\r\n")
            .or_else(|| tsv.strip_suffix('\n'))
            .unwrap_or(tsv);
        if trimmed.is_empty() {
            return Err("empty vocab TSV");
        }
        let mut tokens = Vec::new();
        for raw_line in trimmed.split('\n') {
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if line.is_empty() {
                return Err("blank line in vocab TSV");
            }
            let piece = line.split('\t').next().unwrap_or(line);
            if piece.is_empty() {
                return Err("empty token piece in vocab TSV");
            }
            tokens.push(String::from(piece));
        }
        Ok(Self(tokens))
    }

    /// Parse a HuggingFace `tokenizer.json` file (extracting `model.vocab` piece->id map).
    #[cfg(any(feature = "cli", feature = "converter"))]
    pub fn from_hf_tokenizer_json(json_str: &str) -> Result<Self, &'static str> {
        let root: serde_json::Value =
            serde_json::from_str(json_str).map_err(|_| "invalid tokenizer.json")?;
        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(serde_json::Value::as_object)
            .ok_or("missing model.vocab object in tokenizer.json")?;
        if vocab_obj.is_empty() {
            return Err("empty model.vocab in tokenizer.json");
        }
        let mut pairs: Vec<(usize, String)> = Vec::with_capacity(vocab_obj.len());
        for (piece, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or("invalid token id in tokenizer.json")?;
            pairs.push((id, piece.clone()));
        }
        pairs.sort_unstable_by_key(|(id, _)| *id);
        let mut tokens = Vec::with_capacity(pairs.len());
        for (expected_id, (id, piece)) in pairs.into_iter().enumerate() {
            if id != expected_id {
                return Err("non-contiguous token ids in tokenizer.json");
            }
            tokens.push(piece);
        }
        Ok(Self(tokens))
    }

    /// Build a vocabulary directly from pre-validated piece strings.
    pub fn from_pieces(pieces: Vec<String>) -> Result<Self, &'static str> {
        if pieces.is_empty() {
            return Err("vocab pieces must not be empty");
        }
        Ok(Self(pieces))
    }

    /// Borrow the underlying token piece slice.
    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        &self.0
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

fn keep_f32_in_int4_mode(apr_key: &str, shape: &[usize]) -> bool {
    shape.len() < 2
        || apr_key.ends_with(".bias_u")
        || apr_key.ends_with(".bias_v")
        || apr_key.ends_with(".embedding.weight")
        || apr_key.contains(".depthwise_conv.")
        || apr_key.contains(".subsampling.layers.")
}

/// Parse, remap, and convert a Parakeet-TDT `.safetensors` buffer into an APR bundle.
///
/// Only [`ParakeetQuantMode::Fp32`] and [`ParakeetQuantMode::Int4Group32`] are supported;
/// [`ParakeetQuantMode::Fp16`] and [`ParakeetQuantMode::Int8`] are rejected fail-closed so
/// FP32 payloads are never mislabeled.
pub fn convert_safetensors_buffer(
    bytes: &[u8],
    quant: ParakeetQuantMode,
    arch: &str,
) -> Result<ConvertedParakeetBundle, &'static str> {
    if matches!(quant, ParakeetQuantMode::Fp16 | ParakeetQuantMode::Int8) {
        return Err("unsupported Parakeet quantization mode (only Fp32 and Int4Group32 supported)");
    }
    let (entries, base) = parse_safetensors_header(bytes)?;
    let (mut f32_tensors, mut int4_tensors) = (Vec::new(), Vec::new());
    for entry in entries {
        if entry.dtype == SafetensorDtype::I64 && entry.name.ends_with(".num_batches_tracked") {
            continue;
        }
        let apr_key = ParakeetKeyMapper::map_key(&entry.name)?;
        let values = extract_tensor_f32(bytes, base, &entry)?;
        match quant {
            ParakeetQuantMode::Int4Group32 if !keep_f32_in_int4_mode(&apr_key, &entry.shape) => {
                int4_tensors.push((apr_key, pc::quantize_group32_int4(&values, entry.shape)?));
            }
            ParakeetQuantMode::Int4Group32 | ParakeetQuantMode::Fp32 => {
                f32_tensors.push((apr_key, entry.shape, values));
            }
            ParakeetQuantMode::Fp16 | ParakeetQuantMode::Int8 => {
                return Err(
                    "unsupported Parakeet quantization mode (only Fp32 and Int4Group32 supported)",
                );
            }
        }
    }
    let total = f32_tensors
        .len()
        .checked_add(int4_tensors.len())
        .ok_or("tensor count overflow")?;
    let metadata = pc::build_parakeet_apr_metadata(arch, quant, total)?;
    Ok(ConvertedParakeetBundle {
        metadata,
        f32_tensors,
        int4_tensors,
    })
}

#[cfg(test)]
#[path = "parakeet_safetensors_tests.rs"]
mod tests;
