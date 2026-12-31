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

    /// Batch matrix-vector multiply over `[n_rows, in_dim]` -> `[n_rows, out_dim]`
    /// with zero FP32 weight expansion and optional `rayon` parallelism.
    #[must_use]
    pub fn apply_batch(&self, input: &[f32]) -> Vec<f32> {
        let row_bytes = self.in_dim.div_ceil(2);
        let groups_per_row = self.in_dim.div_ceil(self.group_size);
        let n_rows = input.len() / self.in_dim;
        let compute_row = |out_row: &mut [f32], row: &[f32]| {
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
        };
        let mut out = vec![0.0_f32; n_rows * self.out_dim];
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            if n_rows >= 4 {
                out.par_chunks_exact_mut(self.out_dim)
                    .zip(input.par_chunks_exact(self.in_dim))
                    .for_each(|(out_row, row)| compute_row(out_row, row));
                return out;
            }
        }
        for (out_row, row) in out
            .chunks_exact_mut(self.out_dim)
            .zip(input.chunks_exact(self.in_dim))
        {
            compute_row(out_row, row);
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
        for (j, &byte) in bytes16.iter().enumerate() {
            let lo = f32::from((byte & 0x0F) as i8 - NIBBLE_OFFSET);
            let hi = f32::from((byte >> 4) as i8 - NIBBLE_OFFSET);
            deq[2 * j] = lo;
            deq[2 * j + 1] = hi;
        }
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
