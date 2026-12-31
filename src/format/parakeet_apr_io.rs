//! Clean-room Parakeet-TDT `APR2_TDT` binary serializer and fail-closed loader (`no_std`-compatible).

#[cfg(not(feature = "std"))]
use alloc::{string::String, vec::Vec};

type Res<T> = Result<T, &'static str>;

/// 8-byte magic header identifying a Parakeet-TDT APR v2 container.
pub const PARAKEET_APR_MAGIC: &[u8; 8] = b"APR2_TDT";
/// Supported binary container format version (v1: tensors only).
pub const PARAKEET_APR_VERSION: u32 = 1;
/// Binary container format version v2 (tensors + embedded SentencePiece vocabulary).
pub const PARAKEET_APR_VERSION_V2: u32 = 2;
/// Group size (weights per scale factor) for packed symmetric INT4 tensors.
pub const INT4_GROUP_SIZE: usize = 32;

const REQUIRED_LICENSE: &str = "CC-BY-4.0";
const MIN_HEADER_AND_TRAILER_BYTES: usize = 16;
/// Minimum serialized size of a valid non-empty FP32 tensor entry:
/// 4+1 (name) + 4+8 (rank-1 shape) + 4+4 (1 f32 value).
const MIN_F32_ENTRY_BYTES: usize = 25;
/// Minimum serialized size of a valid non-empty INT4 tensor entry:
/// 4+1 (name) + 4+8 (rank-1 shape) + 4 (group_size) + 4+4 (1 scale) + 4+1 (1 data byte).
const MIN_INT4_ENTRY_BYTES: usize = 34;

/// Provenance and architecture metadata stored in an `APR2_TDT` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetAprMetadata {
    /// Model architecture identifier (for example, `"parakeet-tdt-0.6b-v3"`).
    pub arch: String,
    /// Required license identifier (`"CC-BY-4.0"`).
    pub license: String,
    /// Upstream model attribution string.
    pub attribution: String,
    /// Quantization descriptor (for example, `"int4_g32"` or `"fp16"`).
    pub quant: String,
    /// Total tensor count (`f32_tensors.len() + int4_tensors.len()`).
    pub num_tensors: usize,
}

/// Packed symmetric 4-bit quantized tensor stored in an `APR2_TDT` payload.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedInt4Tensor {
    /// Logical tensor dimensions (all > 0).
    pub shape: Vec<usize>,
    /// Number of elements sharing each per-group scale factor (must equal [`INT4_GROUP_SIZE`]).
    pub group_size: usize,
    /// Finite, non-negative per-group scale factors (`ceil(numel / group_size)`).
    pub scales: Vec<f32>,
    /// Packed 4-bit nibbles, 2 values per byte (`ceil(numel / 2)`).
    pub data: Vec<u8>,
}

/// Complete in-memory bundle of Parakeet-TDT metadata, FP32/INT4 tensors, and optional vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub struct ParakeetAprBundle {
    /// Header metadata including license and attribution provenance.
    pub metadata: ParakeetAprMetadata,
    /// Unquantized FP32 tensors as `(name, shape, row_major_values)`.
    pub f32_tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    /// Group-quantized INT4 tensors as `(name, packed_tensor)`.
    pub int4_tensors: Vec<(String, PackedInt4Tensor)>,
    /// Optional embedded vocabulary pieces (written in v2; empty in v1).
    pub vocab: Vec<String>,
}

/// Compute a 32-bit FNV-1a checksum over `data`.
#[must_use]
pub fn fnv1a_32(data: &[u8]) -> u32 {
    data.iter().fold(0x811c_9dc5_u32, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    })
}

fn ensure(cond: bool, msg: &'static str) -> Res<()> {
    cond.then_some(()).ok_or(msg)
}

fn validate_metadata(meta: &ParakeetAprMetadata, total_tensors: usize) -> Res<()> {
    ensure(!meta.arch.trim().is_empty(), "arch must be non-empty")?;
    ensure(meta.license == REQUIRED_LICENSE, "license not CC-BY-4.0")?;
    ensure(!meta.attribution.trim().is_empty(), "attribution empty")?;
    ensure(!meta.quant.trim().is_empty(), "quant must be non-empty")?;
    ensure(meta.num_tensors == total_tensors, "num_tensors mismatch")
}

fn checked_shape_numel(shape: &[usize]) -> Res<usize> {
    let total = shape
        .iter()
        .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or("shape overflow")?;
    ensure(!shape.is_empty() && total > 0, "shape must be non-empty")?;
    Ok(total)
}

fn validate_f32_tensor(name: &str, shape: &[usize], values: &[f32]) -> Res<()> {
    ensure(!name.trim().is_empty(), "f32 tensor name must be non-empty")?;
    let total = checked_shape_numel(shape)?;
    ensure(total == values.len(), "f32 tensor length mismatch")?;
    ensure(
        values.iter().all(|val| val.is_finite()),
        "f32 tensor contains non-finite values",
    )
}

fn validate_int4_tensor(name: &str, packed: &PackedInt4Tensor) -> Res<()> {
    ensure(
        !name.trim().is_empty(),
        "int4 tensor name must be non-empty",
    )?;
    let total = checked_shape_numel(&packed.shape)?;
    ensure(
        packed.group_size == INT4_GROUP_SIZE,
        "unsupported int4 group_size",
    )?;
    ensure(
        packed.scales.len() == total.div_ceil(INT4_GROUP_SIZE),
        "int4 scales length mismatch",
    )?;
    ensure(
        packed.scales.iter().all(|&sc| sc.is_finite() && sc >= 0.0),
        "int4 scales must be finite and >= 0",
    )?;
    ensure(
        packed.data.len() == total.div_ceil(2),
        "int4 packed data length mismatch",
    )
}

fn push_u32(out: &mut Vec<u8>, val: usize) -> Res<()> {
    let narrow = u32::try_from(val).map_err(|_| "length exceeds u32")?;
    out.extend_from_slice(&narrow.to_le_bytes());
    Ok(())
}

fn push_str(out: &mut Vec<u8>, text: &str) -> Res<()> {
    push_u32(out, text.len())?;
    out.extend_from_slice(text.as_bytes());
    Ok(())
}

fn push_shape(out: &mut Vec<u8>, shape: &[usize]) -> Res<()> {
    push_u32(out, shape.len())?;
    for &dim in shape {
        let wide = u64::try_from(dim).map_err(|_| "dimension exceeds u64")?;
        out.extend_from_slice(&wide.to_le_bytes());
    }
    Ok(())
}

fn push_f32s(out: &mut Vec<u8>, values: &[f32]) -> Res<()> {
    push_u32(out, values.len())?;
    for &val in values {
        ensure(val.is_finite(), "non-finite f32 value")?;
        out.extend_from_slice(&val.to_le_bytes());
    }
    Ok(())
}

/// Serialize a validated Parakeet-TDT bundle into an `APR2_TDT` binary payload with FNV-1a trailer.
///
/// # Errors
/// Returns an error if metadata provenance/license is invalid, any tensor shape/length mismatches,
/// any float or scale is non-finite (or negative for scales), or a length exceeds `u32::MAX`.
pub fn write_parakeet_apr_bytes(bundle: &ParakeetAprBundle) -> Res<Vec<u8>> {
    let (meta, f32s, int4s) = (&bundle.metadata, &bundle.f32_tensors, &bundle.int4_tensors);
    let total = f32s
        .len()
        .checked_add(int4s.len())
        .ok_or("tensor count overflow")?;
    validate_metadata(meta, total)?;
    let version = if bundle.vocab.is_empty() {
        PARAKEET_APR_VERSION
    } else {
        PARAKEET_APR_VERSION_V2
    };
    let mut out = Vec::new();
    out.extend_from_slice(PARAKEET_APR_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    for field in [&meta.arch, &meta.license, &meta.attribution, &meta.quant] {
        push_str(&mut out, field)?;
    }
    push_u32(&mut out, meta.num_tensors)?;
    push_u32(&mut out, f32s.len())?;
    for (name, shape, values) in f32s {
        validate_f32_tensor(name, shape, values)?;
        push_str(&mut out, name)?;
        push_shape(&mut out, shape)?;
        push_f32s(&mut out, values)?;
    }
    push_u32(&mut out, int4s.len())?;
    for (name, packed) in int4s {
        validate_int4_tensor(name, packed)?;
        push_str(&mut out, name)?;
        push_shape(&mut out, &packed.shape)?;
        push_u32(&mut out, packed.group_size)?;
        push_f32s(&mut out, &packed.scales)?;
        push_u32(&mut out, packed.data.len())?;
        out.extend_from_slice(&packed.data);
    }
    if !bundle.vocab.is_empty() {
        push_u32(&mut out, bundle.vocab.len())?;
        for piece in &bundle.vocab {
            push_str(&mut out, piece)?;
        }
    }
    out.extend_from_slice(&fnv1a_32(&out).to_le_bytes());
    Ok(out)
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> Res<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or("offset overflow")?;
        let slice = self.buf.get(self.pos..end).ok_or("truncated APR")?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Res<u32> {
        let raw = self.take(4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn read_usize(&mut self) -> Res<usize> {
        usize::try_from(self.read_u32()?).map_err(|_| "length exceeds usize")
    }

    fn read_str(&mut self) -> Res<String> {
        let len = self.read_usize()?;
        let text = core::str::from_utf8(self.take(len)?).map_err(|_| "bad utf8")?;
        Ok(String::from(text))
    }

    fn read_shape(&mut self) -> Res<Vec<usize>> {
        let rank = self.read_usize()?;
        let byte_len = rank.checked_mul(8).ok_or("shape byte length overflow")?;
        let raw = self.take(byte_len)?;
        let mut shape = Vec::with_capacity(rank);
        for chunk in raw.chunks_exact(8) {
            let wide = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            shape.push(usize::try_from(wide).map_err(|_| "dimension exceeds usize")?);
        }
        Ok(shape)
    }

    fn read_f32s(&mut self) -> Res<Vec<f32>> {
        let count = self.read_usize()?;
        let byte_len = count.checked_mul(4).ok_or("f32 byte length overflow")?;
        let raw = self.take(byte_len)?;
        let mut values = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ensure(val.is_finite(), "non-finite f32 in APR payload")?;
            values.push(val);
        }
        Ok(values)
    }

    fn read_list<T>(
        &mut self,
        min_entry_bytes: usize,
        mut read_one: impl FnMut(&mut Self) -> Res<T>,
    ) -> Res<Vec<T>> {
        let count = self.read_usize()?;
        let min_bytes = count
            .checked_mul(min_entry_bytes)
            .ok_or("entry count overflow")?;
        ensure(min_bytes <= self.remaining(), "entry count exceeds buffer")?;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(read_one(self)?);
        }
        Ok(items)
    }
}

fn read_f32_entry(cur: &mut Cursor<'_>) -> Res<(String, Vec<usize>, Vec<f32>)> {
    let name = cur.read_str()?;
    let shape = cur.read_shape()?;
    let values = cur.read_f32s()?;
    validate_f32_tensor(&name, &shape, &values)?;
    Ok((name, shape, values))
}

fn read_int4_entry(cur: &mut Cursor<'_>) -> Res<(String, PackedInt4Tensor)> {
    let name = cur.read_str()?;
    let shape = cur.read_shape()?;
    let group_size = cur.read_usize()?;
    let scales = cur.read_f32s()?;
    let data_len = cur.read_usize()?;
    let data = cur.take(data_len)?.to_vec();
    let packed = PackedInt4Tensor {
        shape,
        group_size,
        scales,
        data,
    };
    validate_int4_tensor(&name, &packed)?;
    Ok((name, packed))
}

/// Deserialize and fail-closed validate an `APR2_TDT` binary buffer into a [`ParakeetAprBundle`].
///
/// # Errors
/// Returns an error if the buffer is too short, the FNV-1a checksum mismatches, the magic/version
/// is unsupported, any header/length overflows or exceeds remaining bytes, any float is non-finite,
/// trailing bytes remain, or metadata/tensor invariants fail.
pub fn read_parakeet_apr_bytes(bytes: &[u8]) -> Res<ParakeetAprBundle> {
    ensure(
        bytes.len() >= MIN_HEADER_AND_TRAILER_BYTES,
        "APR buffer too short",
    )?;
    let (body, trailer) = bytes.split_at(bytes.len() - 4);
    let stored = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    ensure(stored == fnv1a_32(body), "APR checksum mismatch")?;
    let mut cur = Cursor { buf: body, pos: 0 };
    ensure(cur.take(8)? == PARAKEET_APR_MAGIC, "bad APR magic")?;
    let version = cur.read_u32()?;
    ensure(
        version == PARAKEET_APR_VERSION || version == PARAKEET_APR_VERSION_V2,
        "bad APR version",
    )?;
    let metadata = ParakeetAprMetadata {
        arch: cur.read_str()?,
        license: cur.read_str()?,
        attribution: cur.read_str()?,
        quant: cur.read_str()?,
        num_tensors: cur.read_usize()?,
    };
    let f32_tensors = cur.read_list(MIN_F32_ENTRY_BYTES, read_f32_entry)?;
    let int4_tensors = cur.read_list(MIN_INT4_ENTRY_BYTES, read_int4_entry)?;
    let vocab = if version == PARAKEET_APR_VERSION_V2 {
        cur.read_list(4, Cursor::read_str)?
    } else {
        Vec::new()
    };
    ensure(cur.pos == body.len(), "trailing bytes in APR payload")?;
    let total = f32_tensors
        .len()
        .checked_add(int4_tensors.len())
        .ok_or("tensor count overflow")?;
    validate_metadata(&metadata, total)?;
    Ok(ParakeetAprBundle {
        metadata,
        f32_tensors,
        int4_tensors,
        vocab,
    })
}

#[cfg(test)]
#[path = "parakeet_apr_io_tests.rs"]
mod tests;
