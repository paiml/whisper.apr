//! Quantized (fp16, int8, int4) SIMD vector operations

use super::dot;

/// Dequantize a row of fp16 (u16 bits) values into an f32 buffer.
///
/// Converts IEEE 754 half-precision values stored as u16 bit patterns
/// into f32. The output buffer must be at least as long as the input.
///
/// This is the inner loop of fp16 inference: dequantize one weight row
/// into a thread-local f32 buffer that stays in L1 cache, then SIMD dot.
pub fn dequant_f16_row(f16_data: &[u16], out: &mut [f32]) {
    debug_assert!(
        out.len() >= f16_data.len(),
        "output buffer too small: {} < {}",
        out.len(),
        f16_data.len()
    );

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
            // SAFETY: We've confirmed F16C+AVX are available. Pointer math is
            // bounds-checked by the chunk sizes and the debug_assert above.
            unsafe {
                dequant_f16_row_f16c(f16_data, out);
            }
            return;
        }
    }

    // Scalar fallback
    for (o, &bits) in out.iter_mut().zip(f16_data.iter()) {
        *o = half::f16::from_bits(bits).to_f32();
    }
}

/// F16C+AVX-accelerated fp16→f32 conversion (8 values per instruction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c", enable = "avx")]
unsafe fn dequant_f16_row_f16c(f16_data: &[u16], out: &mut [f32]) {
    use std::arch::x86_64::{_mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128};
    let n = f16_data.len();
    let chunks = n / 8;
    let remainder = n % 8;

    let src = f16_data.as_ptr();
    let dst = out.as_mut_ptr();

    for i in 0..chunks {
        let offset = i * 8;
        // SAFETY: fn is `#[target_feature(enable = "f16c", enable = "avx")]`, so the F16C
        // (`_mm256_cvtph_ps`) and AVX load/store intrinsics are valid on the running CPU.
        // `offset < chunks * 8 <= n`, so the 128-bit unaligned read from `src + offset`
        // (8 u16 = 16 bytes) and the 256-bit store to `dst + offset` (8 f32 = 32 bytes)
        // stay within `f16_data` and `out` respectively (out.len() >= f16_data.len()).
        unsafe {
            let half8 = _mm_loadu_si128(src.add(offset).cast());
            let float8 = _mm256_cvtph_ps(half8);
            _mm256_storeu_ps(dst.add(offset), float8);
        }
    }

    let base = chunks * 8;
    for j in 0..remainder {
        // SAFETY: `base + j < base + remainder == n`, so both the read from
        // `src + base + j` and the write to `dst + base + j` are in bounds of
        // `f16_data` and `out` (out.len() >= f16_data.len()).
        unsafe {
            *dst.add(base + j) = half::f16::from_bits(*src.add(base + j)).to_f32();
        }
    }
}

/// Compute dot product of an fp16 weight row with an f32 input vector.
///
/// Dequantizes the fp16 row into the provided f32 buffer, then computes
/// the SIMD dot product. The buffer should be reused across rows to stay
/// in L1 cache.
///
/// # Arguments
/// * `a_f16` - Weight row stored as fp16 bit patterns (u16)
/// * `b` - Input vector (f32)
/// * `buf` - Scratch buffer for dequantized f32 values (must be >= a_f16.len())
#[must_use]
pub fn dot_f16(a_f16: &[u16], b: &[f32], buf: &mut [f32]) -> f32 {
    assert_eq!(a_f16.len(), b.len(), "dot_f16 requires equal lengths");

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU features verified at runtime. Lengths are equal per debug_assert.
            return unsafe { dot_f16_fused_f16c(a_f16, b) };
        }
    }

    // Scalar fallback: dequant then dot
    dequant_f16_row(a_f16, buf);
    dot(&buf[..a_f16.len()], b)
}

/// Fused fp16 dot product: load fp16, convert to f32 in register, FMA accumulate.
/// Single pass through memory — halves DRAM reads vs f32 dot.
///
/// # Safety
/// Caller must ensure CPU supports `f16c`, `avx`, and `fma`. Both slices must have `a_f16.len() <= b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c", enable = "avx", enable = "fma")]
pub unsafe fn dot_f16_fused_f16c(a_f16: &[u16], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm_loadu_si128,
    };

    let n = a_f16.len();
    let a_ptr = a_f16.as_ptr();
    let b_ptr = b.as_ptr();

    let mut acc0: __m256 = _mm256_setzero_ps();
    let mut acc1: __m256 = _mm256_setzero_ps();
    let mut acc2: __m256 = _mm256_setzero_ps();
    let mut acc3: __m256 = _mm256_setzero_ps();

    let mut i = 0;

    // Main loop: 32 elements per iteration (4 × 8)
    while i + 32 <= n {
        // SAFETY: Pointer offsets are within bounds based on loop condition
        unsafe {
            let h0 = _mm_loadu_si128(a_ptr.add(i).cast());
            let a0 = _mm256_cvtph_ps(h0);
            let b0 = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);

            let h1 = _mm_loadu_si128(a_ptr.add(i + 8).cast());
            let a1 = _mm256_cvtph_ps(h1);
            let b1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);

            let h2 = _mm_loadu_si128(a_ptr.add(i + 16).cast());
            let a2 = _mm256_cvtph_ps(h2);
            let b2 = _mm256_loadu_ps(b_ptr.add(i + 16));
            acc2 = _mm256_fmadd_ps(a2, b2, acc2);

            let h3 = _mm_loadu_si128(a_ptr.add(i + 24).cast());
            let a3 = _mm256_cvtph_ps(h3);
            let b3 = _mm256_loadu_ps(b_ptr.add(i + 24));
            acc3 = _mm256_fmadd_ps(a3, b3, acc3);
        }
        i += 32;
    }

    // Handle remaining 8-element chunks
    while i + 8 <= n {
        // SAFETY: Pointer offsets are within bounds based on loop condition
        unsafe {
            let h0 = _mm_loadu_si128(a_ptr.add(i).cast());
            let a0 = _mm256_cvtph_ps(h0);
            let b0 = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        }
        i += 8;
    }

    // SAFETY: AVX/FMA intrinsic usage is valid within this context
    unsafe {
        acc0 = _mm256_add_ps(acc0, acc1);
        acc2 = _mm256_add_ps(acc2, acc3);
        acc0 = _mm256_add_ps(acc0, acc2);

        let mut sum_buf = [0.0_f32; 8];
        _mm256_storeu_ps(sum_buf.as_mut_ptr(), acc0);
        let mut result = sum_buf[0]
            + sum_buf[1]
            + sum_buf[2]
            + sum_buf[3]
            + sum_buf[4]
            + sum_buf[5]
            + sum_buf[6]
            + sum_buf[7];

        while i < n {
            let a_val = half::f16::from_bits(*a_ptr.add(i)).to_f32();
            let b_val = *b_ptr.add(i);
            result += a_val * b_val;
            i += 1;
        }

        result
    }
}

// =========================================================================
// INT8 Symmetric Per-Row Quantization (pv:int8-symmetric-quant-v1)
// =========================================================================

/// Quantize a single row of f32 weights to symmetric INT8.
///
/// Returns (quantized_row, scale) where scale = max(|row|) / 127.
/// The original value can be recovered as: `w_f32 ≈ w_i8 * scale`.
pub fn quant_f32_row_to_i8(row: &[f32]) -> (Vec<i8>, f32) {
    let abs_max = row.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    if abs_max == 0.0 {
        return (vec![0i8; row.len()], 0.0);
    }
    let scale = abs_max / 127.0;
    let inv_scale = 127.0 / abs_max;
    let quantized: Vec<i8> = row
        .iter()
        .map(|&v| (v * inv_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

/// Compute dot product of an INT8 weight row with an f32 input vector.
///
/// `dot_i8(w_i8, x, scale) = scale * Σ(w_i8[i] * x[i])`
///
/// The INT8 values are widened to f32 and accumulated, then multiplied by scale once.
/// This halves memory bandwidth vs fp16 (1 byte/weight vs 2 bytes/weight).
#[must_use]
pub fn dot_i8(a_i8: &[i8], b: &[f32], scale: f32) -> f32 {
    assert_eq!(a_i8.len(), b.len(), "dot_i8 requires equal lengths");

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: avx2 and fma are confirmed present at runtime immediately above, which
            // satisfies the `#[target_feature]` precondition of `dot_i8_avx2`. The
            // `debug_assert_eq!` guarantees a_i8.len() == b.len() for the in-bounds loads.
            return unsafe { dot_i8_avx2(a_i8, b, scale) };
        }
    }

    dot_i8_scalar(a_i8, b, scale)
}

/// Scalar fallback for INT8 dot product.
fn dot_i8_scalar(a_i8: &[i8], b: &[f32], scale: f32) -> f32 {
    let mut sum = 0.0_f32;
    for (&a, &x) in a_i8.iter().zip(b.iter()) {
        sum += (a as f32) * x;
    }
    sum * scale
}

/// AVX2+FMA accelerated INT8 dot product.
///
/// Loads 8 i8 values at a time, sign-extends to i32 via VPMOVSXBD, converts to f32,
/// then FMA-accumulates with the input vector. Final horizontal sum scaled by row scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_avx2(a_i8: &[i8], b: &[f32], scale: f32) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm_loadl_epi64,
    };

    let n = a_i8.len();
    let mut i = 0;

    // SAFETY: fn is `#[target_feature(enable = "avx2", enable = "fma")]` and `dot_i8` only
    // calls it after runtime avx2/fma detection, so every intrinsic is CPU-supported. The
    // `i + 16 <= n` / `i + 8 <= n` guards keep each `_mm_loadl_epi64` (8 i8 = 8 bytes) read
    // from `a_i8 + i` and each `_mm256_loadu_ps` (8 f32 = 32 bytes) read from `b + i` within
    // bounds (n == a_i8.len() == b.len() per the caller's debug_assert). `_mm256_storeu_ps`
    // targets a local 8-f32 `buf`, and the scalar tail uses safe iterator indexing.
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        // Process 16 elements per iteration (2 × 8)
        while i + 16 <= n {
            // First 8: load i8 → i32 → f32, FMA with input
            let i8_0 = _mm_loadl_epi64(a_i8.as_ptr().add(i).cast());
            let i32_0 = _mm256_cvtepi8_epi32(i8_0);
            let f32_0 = _mm256_cvtepi32_ps(i32_0);
            let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(f32_0, b0, acc0);

            // Second 8
            let i8_1 = _mm_loadl_epi64(a_i8.as_ptr().add(i + 8).cast());
            let i32_1 = _mm256_cvtepi8_epi32(i8_1);
            let f32_1 = _mm256_cvtepi32_ps(i32_1);
            let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            acc1 = _mm256_fmadd_ps(f32_1, b1, acc1);

            i += 16;
        }

        // Remainder: 8 at a time
        while i + 8 <= n {
            let i8_r = _mm_loadl_epi64(a_i8.as_ptr().add(i).cast());
            let i32_r = _mm256_cvtepi8_epi32(i8_r);
            let f32_r = _mm256_cvtepi32_ps(i32_r);
            let br = _mm256_loadu_ps(b.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(f32_r, br, acc0);
            i += 8;
        }

        acc0 = _mm256_add_ps(acc0, acc1);

        let mut buf = [0.0_f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc0);
        let mut sum = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];

        // Scalar tail
        while i < n {
            sum += (a_i8[i] as f32) * b[i];
            i += 1;
        }

        sum * scale
    }
}

/// Quantize a single row of f32 weights to symmetric INT4 with per-group scales.
///
/// Packs 2 weights per byte (lower nibble, upper nibble).
/// Returns (quantized_row, scales) where each scale corresponds to a group.
pub fn quant_f32_row_to_i4(row: &[f32], group_size: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(
        row.len() % group_size,
        0,
        "row len must be multiple of group_size"
    );
    let mut packed = Vec::with_capacity(row.len() / 2);
    let mut scales = Vec::with_capacity(row.len() / group_size);

    for chunk in row.chunks(group_size) {
        let abs_max = chunk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let scale = if abs_max == 0.0 { 0.0 } else { abs_max / 7.0 };
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

        scales.push(scale);

        for pair in chunk.chunks(2) {
            let v0 = pair[0];
            let v1 = if pair.len() > 1 { pair[1] } else { 0.0 };

            let q0 = (v0 * inv_scale).round().clamp(-8.0, 7.0) as i8;
            let q1 = (v1 * inv_scale).round().clamp(-8.0, 7.0) as i8;

            let packed_byte = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
            packed.push(packed_byte);
        }
    }
    (packed, scales)
}

/// Compute dot product of an INT4 weight row with an f32 input vector.
///
/// Unpacks 2×i4 → i8 and uses the existing INT8 dot product path per group.
#[must_use]
pub fn dot_i4(a_i4: &[u8], scales: &[f32], b: &[f32], group_size: usize) -> f32 {
    assert_eq!(a_i4.len() * 2, b.len(), "dot_i4 requires equal lengths");
    assert_eq!(
        b.len() % group_size,
        0,
        "b len must be multiple of group_size"
    );

    let mut sum = 0.0;
    // Buffer for unpacked i8 values for one group
    let mut i8_buf = vec![0i8; group_size];

    for (group_idx, (b_chunk, &scale)) in b.chunks(group_size).zip(scales.iter()).enumerate() {
        let a_chunk = &a_i4[group_idx * (group_size / 2)..(group_idx + 1) * (group_size / 2)];

        for (i, &byte) in a_chunk.iter().enumerate() {
            // Sign extend lower nibble
            let q0 = ((byte << 4) as i8) >> 4;
            // Sign extend upper nibble
            let q1 = (byte as i8) >> 4;

            i8_buf[i * 2] = q0;
            i8_buf[i * 2 + 1] = q1;
        }

        sum += dot_i8(&i8_buf, b_chunk, scale);
    }
    sum
}

/// Quantize f32 values to fp16, returning u16 bit patterns.
///
/// Uses IEEE 754 half-precision format via the `half` crate.
/// Values outside fp16 range are clamped to ±inf.
#[must_use]
pub fn quant_f32_to_f16(f32_data: &[f32]) -> Vec<u16> {
    f32_data
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect()
}
