//! Packed symmetric 4-bit (`[-7, 7]`) per-group quantized linear layer (`WAPR-TDT-001`).

const NIBBLE_OFFSET: i8 = 8;
const MAX_QUANT: f32 = 7.0;

/// Linear projection whose weights stay packed as symmetric INT4 nibbles in RAM.
#[derive(Debug, Clone, PartialEq)]
pub struct Int4LinearBlock {
    packed_weights: Vec<u8>,
    scales: Vec<f32>,
    bias: Option<Vec<f32>>,
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
}

impl Int4LinearBlock {
    /// Quantize row-major FP32 `weights` (`[out_dim, in_dim]`) into packed INT4 nibbles.
    ///
    /// # Errors
    /// Fails on zero dims/group size, length mismatch, or non-finite weights/bias.
    pub fn from_f32(
        weights: &[f32],
        bias: Option<&[f32]>,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<Self, &'static str> {
        if out_dim == 0 || in_dim == 0 || group_size == 0 {
            return Err("out_dim, in_dim, and group_size must be > 0");
        }
        let expected = out_dim.checked_mul(in_dim).ok_or("weight size overflow")?;
        if weights.len() != expected {
            return Err("weights length must equal out_dim * in_dim");
        }
        let owned_bias = validate_bias(bias, out_dim)?;
        let mut packed_weights = Vec::with_capacity(out_dim * in_dim.div_ceil(2));
        let mut scales = Vec::with_capacity(out_dim * in_dim.div_ceil(group_size));
        for row in weights.chunks_exact(in_dim) {
            pack_row(row, group_size, &mut packed_weights, &mut scales)?;
        }
        Ok(Self {
            packed_weights,
            scales,
            bias: owned_bias,
            out_dim,
            in_dim,
            group_size,
        })
    }

    /// Construct directly from pre-packed row-major INT4 nibbles and per-group scales
    /// (zero FP32 weight dequantization on load).
    ///
    /// # Errors
    /// Fails on zero dims/group size, length mismatch, or non-finite/negative scales or bias.
    pub fn from_packed(
        packed_weights: Vec<u8>,
        scales: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<Self, &'static str> {
        if out_dim == 0 || in_dim == 0 || group_size == 0 {
            return Err("out_dim, in_dim, and group_size must be > 0");
        }
        let row_bytes = in_dim.div_ceil(2);
        let groups_per_row = in_dim.div_ceil(group_size);
        let expected_bytes = out_dim
            .checked_mul(row_bytes)
            .ok_or("packed weight size overflow")?;
        let expected_scales = out_dim
            .checked_mul(groups_per_row)
            .ok_or("scale table size overflow")?;
        if packed_weights.len() != expected_bytes || scales.len() != expected_scales {
            return Err("packed INT4 weight or scale length mismatch");
        }
        if !scales.iter().all(|&sc| sc.is_finite() && sc >= 0.0) {
            return Err("packed INT4 scales must be finite and >= 0");
        }
        if let Some(ref b) = bias {
            if b.len() != out_dim || b.iter().any(|val| !val.is_finite()) {
                return Err("invalid or non-finite bias");
            }
        }
        Ok(Self {
            packed_weights,
            scales,
            bias,
            out_dim,
            in_dim,
            group_size,
        })
    }

    /// Construct directly from a flat `APR2_TDT` INT4 tensor when `in_dim % group_size == 0`
    /// (in which case flat nibbles and scales match row-major layout byte-for-byte).
    ///
    /// # Errors
    /// Fails if `in_dim % group_size != 0` or any dimension/length/scale/bias check fails.
    pub fn from_packed_flat(
        flat_data: &[u8],
        flat_scales: &[f32],
        bias: Option<Vec<f32>>,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<Self, &'static str> {
        if group_size == 0 || in_dim % group_size != 0 || in_dim % 2 != 0 {
            return Err("from_packed_flat requires even in_dim divisible by group_size");
        }
        Self::from_packed(
            flat_data.to_vec(),
            flat_scales.to_vec(),
            bias,
            out_dim,
            in_dim,
            group_size,
        )
    }

    /// Construct directly from owned flat `APR2_TDT` INT4 buffers with zero clone.
    ///
    /// # Errors
    /// Fails if `in_dim % group_size != 0` or any dimension/length/scale/bias check fails.
    pub fn from_packed_flat_owned(
        flat_data: Vec<u8>,
        flat_scales: Vec<f32>,
        bias: Option<Vec<f32>>,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<Self, &'static str> {
        if group_size == 0 || in_dim % group_size != 0 || in_dim % 2 != 0 {
            return Err("from_packed_flat_owned requires even in_dim divisible by group_size");
        }
        Self::from_packed(flat_data, flat_scales, bias, out_dim, in_dim, group_size)
    }

    /// Batch matrix-vector multiply over `[n_rows, in_dim]` -> `[n_rows, out_dim]`
    /// using L1-tiled multi-frame GEMM (dequantizing each 32-weight INT4 block once
    /// across up to 16 frames) with optional `rayon` parallelism.
    #[must_use]
    pub fn apply_batch(&self, input: &[f32]) -> Vec<f32> {
        let n_rows = input.len() / self.in_dim;
        if n_rows == 0 {
            return Vec::new();
        }
        if self.group_size == 32 && self.in_dim % 32 == 0 && n_rows >= 2 {
            return self.apply_batch_tiled_g32(input, n_rows);
        }
        let row_bytes = self.in_dim.div_ceil(2);
        let groups_per_row = self.in_dim.div_ceil(self.group_size);
        let mut out = vec![0.0_f32; n_rows * self.out_dim];
        for (out_row, row) in out
            .chunks_exact_mut(self.out_dim)
            .zip(input.chunks_exact(self.in_dim))
        {
            for (row_idx, dst) in out_row.iter_mut().enumerate() {
                let b_start = row_idx * row_bytes;
                let s_start = row_idx * groups_per_row;
                let row_packed = &self.packed_weights[b_start..b_start + row_bytes];
                let row_scales = &self.scales[s_start..s_start + groups_per_row];
                let base = self
                    .bias
                    .as_ref()
                    .and_then(|vec| vec.get(row_idx).copied())
                    .unwrap_or(0.0);
                *dst = base + row_dot(row_packed, row_scales, row, self.group_size);
            }
        }
        out
    }

    fn apply_batch_tiled_g32(&self, input: &[f32], n_rows: usize) -> Vec<f32> {
        const TILE_M: usize = 16;
        let row_bytes = self.in_dim / 2;
        let groups_per_row = self.in_dim / 32;
        let out_dim = self.out_dim;
        let in_dim = self.in_dim;
        let mut out = vec![0.0_f32; n_rows * out_dim];

        for tile_start in (0..n_rows).step_by(TILE_M) {
            let b_len = (n_rows - tile_start).min(TILE_M);
            let tile_in = &input[tile_start * in_dim..(tile_start + b_len) * in_dim];
            let tile_cols = compute_tile_columns_g32(
                &self.packed_weights,
                &self.scales,
                self.bias.as_deref(),
                tile_in,
                b_len,
                out_dim,
                in_dim,
                row_bytes,
                groups_per_row,
            );
            // Scatter `[out_dim, b_len]` into `[b_len, out_dim]` in `out`.
            for (o, col) in tile_cols.chunks_exact(b_len).enumerate() {
                for (t, &val) in col.iter().enumerate() {
                    out[(tile_start + t) * out_dim + o] = val;
                }
            }
        }
        out
    }

    /// Fused nibble-unpack `W * input (+ bias)` with zero FP32 weight expansion.
    ///
    /// # Errors
    /// Fails if `input.len() != in_dim` or `input` contains non-finite values.
    pub fn matvec(&self, input: &[f32]) -> Result<Vec<f32>, &'static str> {
        if input.len() != self.in_dim {
            return Err("input length mismatch");
        }
        if input.iter().any(|val| !val.is_finite()) {
            return Err("non-finite input value");
        }
        let row_bytes = self.in_dim.div_ceil(2);
        let groups_per_row = self.in_dim.div_ceil(self.group_size);
        let expected_packed = self.out_dim.checked_mul(row_bytes);
        let expected_scales = self.out_dim.checked_mul(groups_per_row);
        if expected_packed != Some(self.packed_weights.len())
            || expected_scales != Some(self.scales.len())
        {
            return Err("packed weight or scale slice out of bounds");
        }
        let compute_row = |row_idx: usize| -> f32 {
            let b_start = row_idx * row_bytes;
            let s_start = row_idx * groups_per_row;
            let row_packed = &self.packed_weights[b_start..b_start + row_bytes];
            let row_scales = &self.scales[s_start..s_start + groups_per_row];
            let base = self
                .bias
                .as_ref()
                .and_then(|vec| vec.get(row_idx).copied())
                .unwrap_or(0.0);
            base + row_dot(row_packed, row_scales, input, self.group_size)
        };
        #[cfg(feature = "parallel")]
        if self.out_dim >= 512 {
            use rayon::prelude::*;
            return Ok((0..self.out_dim).into_par_iter().map(compute_row).collect());
        }
        Ok((0..self.out_dim).map(compute_row).collect())
    }

    /// Total heap bytes for packed nibbles, per-group scales, and optional bias.
    #[must_use]
    pub fn packed_bytes(&self) -> usize {
        let f32_size = core::mem::size_of::<f32>();
        let bias_bytes = self.bias.as_ref().map_or(0, |vec| vec.len() * f32_size);
        self.packed_weights.len() + self.scales.len() * f32_size + bias_bytes
    }

    /// Input feature dimension.
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Output feature dimension.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Number of input weights sharing one symmetric scale factor.
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.group_size
    }

    /// Optional bias vector (`[out_dim]`).
    #[must_use]
    pub fn bias_slice(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// Dequantize packed INT4 weights into row-major IEEE-754 FP16 bits (`[out_dim, in_dim]`).
    ///
    /// # Errors
    /// Returns an error if dimensions are zero, size overflows, or packed/scale slices do not
    /// match `(out_dim, in_dim, group_size)`.
    pub fn dequantize_to_f16(&self) -> Result<Vec<u16>, &'static str> {
        if self.in_dim == 0 || self.out_dim == 0 || self.group_size == 0 {
            return Err("invalid zero dimension or group_size in INT4 block");
        }
        let total_elems = self
            .out_dim
            .checked_mul(self.in_dim)
            .ok_or("dequantize_to_f16 output size overflow")?;
        let row_bytes = self.in_dim.div_ceil(2);
        let groups_per_row = self.in_dim.div_ceil(self.group_size);
        let expected_packed = self.out_dim.checked_mul(row_bytes);
        let expected_scales = self.out_dim.checked_mul(groups_per_row);
        if expected_packed != Some(self.packed_weights.len())
            || expected_scales != Some(self.scales.len())
        {
            return Err("packed weight or scale slice out of bounds");
        }
        let in_dim = self.in_dim;
        let group_size = self.group_size;
        let packed = &self.packed_weights;
        let scales = &self.scales;
        let mut out = vec![0_u16; total_elems];

        let deq_row = |row_idx: usize, dst: &mut [u16]| {
            let row_packed = &packed[row_idx * row_bytes..(row_idx + 1) * row_bytes];
            let row_scales = &scales[row_idx * groups_per_row..(row_idx + 1) * groups_per_row];
            for (g, &scale) in row_scales.iter().enumerate() {
                let start = g * group_size;
                let end = (start + group_size).min(in_dim);
                if scale == 0.0 {
                    continue;
                }
                for (offset, slot) in dst[start..end].iter_mut().enumerate() {
                    let col = start + offset;
                    let byte = row_packed[col / 2];
                    let nibble = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    *slot = f32_to_f16(NIBBLE_LUT[nibble as usize] * scale);
                }
            }
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(in_dim)
                .enumerate()
                .for_each(|(row_idx, dst)| deq_row(row_idx, dst));
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (row_idx, dst) in out.chunks_exact_mut(in_dim).enumerate() {
                deq_row(row_idx, dst);
            }
        }
        Ok(out)
    }
}

/// Convert an `f32` value to IEEE-754 binary16 bits (round-to-nearest-even),
/// clamping finite magnitudes above `65504.0` to `±65504.0` to avoid FP16 Inf.
#[must_use]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        return f32_subnormal_to_f16(sign, unbiased, mant);
    }
    f32_normal_to_f16(sign, unbiased, mant)
}

#[inline]
fn f32_subnormal_to_f16(sign: u16, unbiased: i32, mant: u32) -> u16 {
    let full_mant = mant | 0x0080_0000;
    let shift = (-14 - unbiased + 13) as u32;
    let half = 1_u32 << (shift - 1);
    let rem = full_mant & ((1_u32 << shift) - 1);
    let mut q = full_mant >> shift;
    if rem > half || (rem == half && (q & 1) != 0) {
        q += 1;
    }
    sign | (q as u16)
}

#[inline]
fn f32_normal_to_f16(sign: u16, unbiased: i32, mant: u32) -> u16 {
    let h_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
    }
    if h_mant == 0x0400 {
        let next_exp = h_exp + 1;
        return sign
            | if next_exp >= 31 {
                0x7BFF
            } else {
                (next_exp as u16) << 10
            };
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

fn validate_bias(bias: Option<&[f32]>, out_dim: usize) -> Result<Option<Vec<f32>>, &'static str> {
    let Some(slice) = bias else {
        return Ok(None);
    };
    if slice.len() != out_dim || slice.iter().any(|val| !val.is_finite()) {
        return Err("invalid or non-finite bias");
    }
    Ok(Some(slice.to_vec()))
}

fn pack_row(
    row: &[f32],
    group_size: usize,
    packed_out: &mut Vec<u8>,
    scales_out: &mut Vec<f32>,
) -> Result<(), &'static str> {
    let mut nibbles = Vec::with_capacity(row.len());
    for group in row.chunks(group_size) {
        let mut max_abs = 0.0_f32;
        for &val in group {
            if !val.is_finite() {
                return Err("non-finite weight value");
            }
            max_abs = max_abs.max(f32::from_bits(val.to_bits() & 0x7FFF_FFFF));
        }
        scales_out.push(max_abs / MAX_QUANT);
        let inv_scale = if max_abs > 0.0 {
            MAX_QUANT / max_abs
        } else {
            0.0
        };
        nibbles.extend(group.iter().map(|&val| quantize_nibble(val, inv_scale)));
    }
    for pair in nibbles.chunks(2) {
        let low = pair.first().copied().unwrap_or(8);
        let high = pair.get(1).copied().unwrap_or(8);
        packed_out.push((low & 0x0F) | ((high & 0x0F) << 4));
    }
    Ok(())
}

fn row_dot(row_packed: &[u8], row_scales: &[f32], input: &[f32], group_size: usize) -> f32 {
    if group_size == 32 && input.len() % 32 == 0 {
        return row_dot_g32(row_packed, row_scales, input);
    }
    let mut total = 0.0_f32;
    for (group_idx, &scale) in row_scales.iter().enumerate() {
        let start = group_idx * group_size;
        let end = (start + group_size).min(input.len());
        let mut group_acc = 0.0_f32;
        for (offset, &inp_val) in input[start..end].iter().enumerate() {
            let col = start + offset;
            let byte = row_packed.get(col / 2).copied().unwrap_or(0x88);
            let nibble = if col % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let quant = i8::try_from(nibble).unwrap_or(NIBBLE_OFFSET) - NIBBLE_OFFSET;
            group_acc += f32::from(quant) * inp_val;
        }
        total += group_acc * scale;
    }
    total
}

const NIBBLE_LUT: [f32; 16] = [
    -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
];

#[inline]
fn unpack_g32(bytes16: &[u8], deq: &mut [f32; 32]) {
    for (j, &byte) in bytes16.iter().enumerate() {
        deq[2 * j] = NIBBLE_LUT[(byte & 0x0F) as usize];
        deq[2 * j + 1] = NIBBLE_LUT[(byte >> 4) as usize];
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_tile_columns_g32(
    packed_weights: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    tile_in: &[f32],
    b_len: usize,
    out_dim: usize,
    in_dim: usize,
    row_bytes: usize,
    groups_per_row: usize,
) -> Vec<f32> {
    let mut tile_cols = vec![0.0_f32; out_dim * b_len];
    let compute_one = |out_idx: usize, dst: &mut [f32]| {
        let base = bias.and_then(|b| b.get(out_idx).copied()).unwrap_or(0.0);
        dst.fill(base);
        let row_packed = &packed_weights[out_idx * row_bytes..(out_idx + 1) * row_bytes];
        let row_scales = &scales[out_idx * groups_per_row..(out_idx + 1) * groups_per_row];
        let mut deq = [0.0_f32; 32];
        for (g, (&scale, bytes16)) in row_scales
            .iter()
            .zip(row_packed.chunks_exact(16))
            .enumerate()
        {
            if scale == 0.0 {
                continue;
            }
            unpack_g32(bytes16, &mut deq);
            let col_off = g * 32;
            for (t, acc) in dst.iter_mut().enumerate() {
                let inp32 = &tile_in[t * in_dim + col_off..t * in_dim + col_off + 32];
                *acc += crate::simd::dot_nalloc(&deq, inp32) * scale;
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        tile_cols
            .par_chunks_exact_mut(b_len)
            .enumerate()
            .for_each(|(out_idx, dst)| compute_one(out_idx, dst));
        tile_cols
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (out_idx, dst) in tile_cols.chunks_exact_mut(b_len).enumerate() {
            compute_one(out_idx, dst);
        }
        tile_cols
    }
}

#[inline]
fn row_dot_g32(row_packed: &[u8], row_scales: &[f32], input: &[f32]) -> f32 {
    let mut total = 0.0_f32;
    let mut deq = [0.0_f32; 32];
    for ((&scale, bytes16), inp32) in row_scales
        .iter()
        .zip(row_packed.chunks_exact(16))
        .zip(input.chunks_exact(32))
    {
        if scale == 0.0 {
            continue;
        }
        unpack_g32(bytes16, &mut deq);
        total += crate::simd::dot_nalloc(&deq, inp32) * scale;
    }
    total
}

fn quantize_nibble(val: f32, inv_scale: f32) -> u8 {
    let scaled = (val * inv_scale).clamp(-MAX_QUANT, MAX_QUANT);
    let shifted = if scaled >= 0.0 {
        scaled + 0.5
    } else {
        scaled - 0.5
    };
    #[allow(clippy::cast_possible_truncation)]
    let quant = (shifted as i8).clamp(-7, 7);
    u8::try_from(quant + NIBBLE_OFFSET).unwrap_or(8)
}

#[cfg(test)]
mod tiled_tests {
    use super::*;

    #[test]
    fn tiled_apply_batch_matches_matvec_across_batch_sizes() {
        let (out_dim, in_dim) = (17, 64);
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.07)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32 - 8.0) * 0.05).collect();
        let block = Int4LinearBlock::from_f32(&weights, Some(&bias), out_dim, in_dim, 32)
            .expect("from_f32");

        // Verify zero-clone from_packed_flat_owned produces identical block.
        let owned = Int4LinearBlock::from_packed_flat_owned(
            block.packed_weights.clone(),
            block.scales.clone(),
            block.bias.clone(),
            out_dim,
            in_dim,
            32,
        )
        .expect("from_packed_flat_owned");
        assert_eq!(owned, block);

        for n_rows in [1, 7, 16, 17, 33] {
            let input: Vec<f32> = (0..n_rows * in_dim)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.11)
                .collect();
            let batch_out = block.apply_batch(&input);
            assert_eq!(batch_out.len(), n_rows * out_dim);
            for r in 0..n_rows {
                let single = block
                    .matvec(&input[r * in_dim..(r + 1) * in_dim])
                    .expect("matvec");
                for c in 0..out_dim {
                    let diff = (batch_out[r * out_dim + c] - single[c]).abs();
                    assert!(diff < 1e-4, "n_rows={n_rows} r={r} c={c} diff={diff}");
                }
            }
        }
    }

    #[test]
    fn f32_to_f16_matches_ieee754_vectors_and_clamps_overflow() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16(-65504.0), 0xFBFF);
        assert_eq!(f32_to_f16(100_000.0), 0x7BFF);
        assert_eq!(f32_to_f16(-100_000.0), 0xFBFF);
        assert_eq!(f32_to_f16(65520.0), 0x7BFF);
        assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);
        // Exponent -25: exact 2^-25 is tie between 0 and 2^-24 -> rounds to even (0x0000);
        // strictly above 2^-25 rounds up to smallest FP16 subnormal (0x0001 / 0x8001).
        assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2.0_f32.powi(-25) * 1.0001), 0x0001);
        assert_eq!(f32_to_f16(-2.0_f32.powi(-25) * 1.0001), 0x8001);
        assert_eq!(f32_to_f16(2.0_f32.powi(-26)), 0x0000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert_ne!(f32_to_f16(f32::NAN) & 0x03FF, 0);
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let val = (mant as f32) * 2.0_f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    #[test]
    fn dequantize_to_f16_matches_int4_matvec() {
        let (out_dim, in_dim) = (9, 64);
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.09)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|i| i as f32 * 0.02).collect();
        let block = Int4LinearBlock::from_f32(&weights, Some(&bias), out_dim, in_dim, 32)
            .expect("from_f32");
        assert_eq!(block.bias_slice(), Some(bias.as_slice()));

        let f16_w = block.dequantize_to_f16().expect("dequantize_to_f16");
        assert_eq!(f16_w.len(), out_dim * in_dim);

        let inp: Vec<f32> = (0..in_dim).map(|i| (i as f32 - 32.0) * 0.05).collect();
        let expected = block.matvec(&inp).expect("matvec");
        for o in 0..out_dim {
            let mut acc = bias[o];
            for k in 0..in_dim {
                acc += f16_bits_to_f32(f16_w[o * in_dim + k]) * inp[k];
            }
            let diff = (acc - expected[o]).abs();
            assert!(diff < 1e-2, "row={o} diff={diff}");
        }

        // Malformed / zero-dim / truncated blocks must return Err rather than panicking.
        let zero_in = Int4LinearBlock {
            packed_weights: Vec::new(),
            scales: Vec::new(),
            bias: None,
            out_dim: 4,
            in_dim: 0,
            group_size: 32,
        };
        assert!(zero_in.dequantize_to_f16().is_err());

        let truncated = Int4LinearBlock {
            packed_weights: vec![0; 2],
            scales: vec![1.0; 2],
            bias: None,
            out_dim: 4,
            in_dim: 32,
            group_size: 32,
        };
        assert!(truncated.dequantize_to_f16().is_err());
    }
}
