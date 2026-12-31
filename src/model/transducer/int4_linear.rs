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
        let mut output = Vec::with_capacity(self.out_dim);
        for row_idx in 0..self.out_dim {
            let b_start = row_idx * row_bytes;
            let s_start = row_idx * groups_per_row;
            let row_packed = self
                .packed_weights
                .get(b_start..b_start + row_bytes)
                .ok_or("packed weight slice out of bounds")?;
            let row_scales = self
                .scales
                .get(s_start..s_start + groups_per_row)
                .ok_or("scale slice out of bounds")?;
            let base = self
                .bias
                .as_ref()
                .and_then(|vec| vec.get(row_idx).copied())
                .unwrap_or(0.0);
            output.push(base + row_dot(row_packed, row_scales, input, self.group_size));
        }
        Ok(output)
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
}
