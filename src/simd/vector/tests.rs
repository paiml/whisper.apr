use super::*;

const EPSILON: f32 = 1e-4;

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < EPSILON
}

fn vec_approx_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| approx_eq(*x, *y))
}

#[test]
fn test_dot_product() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![5.0, 6.0, 7.0, 8.0];
    let result = dot(&a, &b);
    assert!(approx_eq(result, 70.0)); // 1*5 + 2*6 + 3*7 + 4*8 = 70
}

#[test]
fn test_add() {
    let a = vec![1.0, 2.0, 3.0];
    let b = vec![4.0, 5.0, 6.0];
    let result = add(&a, &b);
    assert!(vec_approx_eq(&result, &[5.0, 7.0, 9.0]));
}

#[test]
fn test_sub() {
    let a = vec![5.0, 7.0, 9.0];
    let b = vec![1.0, 2.0, 3.0];
    let result = sub(&a, &b);
    assert!(vec_approx_eq(&result, &[4.0, 5.0, 6.0]));
}

#[test]
fn test_mul() {
    let a = vec![1.0, 2.0, 3.0];
    let b = vec![4.0, 5.0, 6.0];
    let result = mul(&a, &b);
    assert!(vec_approx_eq(&result, &[4.0, 10.0, 18.0]));
}

#[test]
fn test_scale() {
    let a = vec![1.0, 2.0, 3.0];
    let result = scale(&a, 2.0);
    assert!(vec_approx_eq(&result, &[2.0, 4.0, 6.0]));
}

#[test]
fn test_sum() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    assert!(approx_eq(sum(&a), 10.0));
}

#[test]
fn test_mean() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    assert!(approx_eq(mean(&a), 2.5));
}

#[test]
fn test_mean_empty() {
    let a: Vec<f32> = vec![];
    assert!(approx_eq(mean(&a), 0.0));
}

#[test]
fn test_variance() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    // mean = 3, var = ((1-3)² + (2-3)² + (3-3)² + (4-3)² + (5-3)²) / 5 = 10/5 = 2
    assert!(approx_eq(variance(&a), 2.0));
}

#[test]
fn test_std_dev() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    assert!(approx_eq(std_dev(&a), 2.0_f32.sqrt()));
}

#[test]
fn test_max() {
    let a = vec![1.0, 5.0, 3.0, 2.0];
    assert!(approx_eq(max(&a), 5.0));
}

#[test]
fn test_min() {
    let a = vec![1.0, 5.0, 3.0, 2.0];
    assert!(approx_eq(min(&a), 1.0));
}

#[test]
fn test_argmax() {
    let a = vec![1.0, 5.0, 3.0, 2.0];
    assert_eq!(argmax(&a), 1);
}

// =========================================================================
// Additional Coverage Tests
// =========================================================================

#[test]
fn test_scale_inplace() {
    let mut a = vec![1.0, 2.0, 3.0, 4.0];
    scale_inplace(&mut a, 2.0);
    assert!(vec_approx_eq(&a, &[2.0, 4.0, 6.0, 8.0]));
}

#[test]
fn test_scale_inplace_zero() {
    let mut a = vec![1.0, 2.0, 3.0];
    scale_inplace(&mut a, 0.0);
    assert!(vec_approx_eq(&a, &[0.0, 0.0, 0.0]));
}

#[test]
fn test_axpy() {
    let x = vec![1.0, 2.0, 3.0];
    let mut y = vec![10.0, 20.0, 30.0];
    axpy(2.0, &x, &mut y);
    // y = y + 2*x = [10+2, 20+4, 30+6] = [12, 24, 36]
    assert!(vec_approx_eq(&y, &[12.0, 24.0, 36.0]));
}

#[test]
fn test_axpy_zero_scalar() {
    let x = vec![1.0, 2.0, 3.0];
    let mut y = vec![10.0, 20.0, 30.0];
    axpy(0.0, &x, &mut y);
    // y should be unchanged
    assert!(vec_approx_eq(&y, &[10.0, 20.0, 30.0]));
}

#[test]
fn test_add_inplace() {
    let x = vec![1.0, 2.0, 3.0];
    let mut y = vec![10.0, 20.0, 30.0];
    add_inplace(&x, &mut y);
    assert!(vec_approx_eq(&y, &[11.0, 22.0, 33.0]));
}

#[test]
fn test_broadcast_add_inplace() {
    let mut matrix = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
    let vec = vec![10.0, 20.0, 30.0];
    broadcast_add_inplace(&mut matrix, &vec, 2, 3);
    // Row 0: [1+10, 2+20, 3+30] = [11, 22, 33]
    // Row 1: [4+10, 5+20, 6+30] = [14, 25, 36]
    assert!(vec_approx_eq(
        &matrix,
        &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
    ));
}

#[test]
fn test_max_element() {
    let a = vec![1.0, 5.0, 3.0, 2.0];
    assert!(approx_eq(max_element(&a), 5.0));
}

#[test]
fn test_max_empty() {
    let a: Vec<f32> = vec![];
    assert_eq!(max(&a), f32::NEG_INFINITY);
}

#[test]
fn test_min_empty() {
    let a: Vec<f32> = vec![];
    assert_eq!(min(&a), f32::INFINITY);
}

#[test]
fn test_argmax_empty() {
    let a: Vec<f32> = vec![];
    assert_eq!(argmax(&a), 0);
}

#[test]
fn test_variance_empty() {
    let a: Vec<f32> = vec![];
    assert!(approx_eq(variance(&a), 0.0));
}

#[test]
fn test_dot_empty() {
    let a: Vec<f32> = vec![];
    let b: Vec<f32> = vec![];
    assert!(approx_eq(dot(&a, &b), 0.0));
}

#[test]
fn test_sum_empty() {
    let a: Vec<f32> = vec![];
    assert!(approx_eq(sum(&a), 0.0));
}

#[test]
fn test_scale_empty() {
    let a: Vec<f32> = vec![];
    let result = scale(&a, 2.0);
    assert!(result.is_empty());
}

#[test]
fn test_add_empty() {
    let a: Vec<f32> = vec![];
    let b: Vec<f32> = vec![];
    let result = add(&a, &b);
    assert!(result.is_empty());
}

#[test]
fn test_sub_empty() {
    let a: Vec<f32> = vec![];
    let b: Vec<f32> = vec![];
    let result = sub(&a, &b);
    assert!(result.is_empty());
}

#[test]
fn test_mul_empty() {
    let a: Vec<f32> = vec![];
    let b: Vec<f32> = vec![];
    let result = mul(&a, &b);
    assert!(result.is_empty());
}

// =========================================================================
// fp16 Tests
// =========================================================================

#[test]
fn test_dequant_f16_row() {
    let f32_vals = [1.0_f32, 2.0, 3.0, 4.0];
    let f16_bits: Vec<u16> = f32_vals
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    let mut out = vec![0.0_f32; 4];
    dequant_f16_row(&f16_bits, &mut out);
    for (a, &b) in out.iter().zip(f32_vals.iter()) {
        assert!(approx_eq(*a, b));
    }
}

#[test]
fn test_dot_f16() {
    let a_f32 = [1.0_f32, 2.0, 3.0, 4.0];
    let b = [5.0_f32, 6.0, 7.0, 8.0];
    let a_f16: Vec<u16> = a_f32
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    let mut buf = vec![0.0_f32; 4];
    let result = dot_f16(&a_f16, &b, &mut buf);
    // 1*5 + 2*6 + 3*7 + 4*8 = 70
    assert!(approx_eq(result, 70.0));
}

#[test]
fn test_quant_f32_to_f16_roundtrip() {
    let original = vec![0.0_f32, 1.0, -1.0, 0.5, 65504.0];
    let f16_bits = quant_f32_to_f16(&original);
    assert_eq!(f16_bits.len(), original.len());

    // Round-trip: f32 -> f16 -> f32
    let mut recovered = vec![0.0_f32; original.len()];
    dequant_f16_row(&f16_bits, &mut recovered);

    for (a, &b) in recovered.iter().zip(original.iter()) {
        assert!(approx_eq(*a, b));
    }
}

#[test]
fn test_quant_f32_to_f16_empty() {
    let result = quant_f32_to_f16(&[]);
    assert!(result.is_empty());
}

// === pv:avx2-fma-dot-v1 property tests ===

#[test]
fn pv_dot_fma_scalar_equivalence() {
    use std::f32::consts::PI;
    for len in [1, 7, 8, 15, 16, 31, 32, 63, 64, 128, 384, 1536] {
        let a: Vec<f32> = (0..len).map(|i| (i as f32 * 0.01 * PI).sin()).collect();
        let b: Vec<f32> = (0..len).map(|i| (i as f32 * 0.017 + 0.3).cos()).collect();
        let scalar = dot_scalar(&a, &b);
        let nalloc = dot_nalloc(&a, &b);
        let diff = (scalar - nalloc).abs();
        let tol = len as f32 * f32::EPSILON * scalar.abs().max(1.0);
        assert!(
            diff < tol,
            "len={len}: scalar={scalar}, nalloc={nalloc}, diff={diff}, tol={tol}"
        );
    }
}

#[test]
fn pv_dot_empty_and_unit() {
    assert_eq!(dot_nalloc(&[], &[]), 0.0);
    assert_eq!(dot_nalloc(&[3.0], &[7.0]), 21.0);
}

#[test]
fn pv_dot_commutativity() {
    let a: Vec<f32> = (0..384).map(|i| (i as f32 * 0.1).sin()).collect();
    let b: Vec<f32> = (0..384).map(|i| (i as f32 * 0.2).cos()).collect();
    let ab = dot_nalloc(&a, &b);
    let ba = dot_nalloc(&b, &a);
    assert!((ab - ba).abs() < 1e-6, "ab={ab}, ba={ba}");
}

#[test]
fn pv_dot_self_non_negative() {
    let a: Vec<f32> = (0..384).map(|i| (i as f32 - 192.0) * 0.01).collect();
    assert!(dot_nalloc(&a, &a) >= 0.0);
}

#[test]
fn pv_dot_nan_propagation() {
    let a = [f32::NAN, 1.0];
    let b = [1.0, 1.0];
    assert!(dot_nalloc(&a, &b).is_nan());
}

// === pv:online-softmax-v1 property tests ===

fn softmax_standard(scores: &[f32]) -> Vec<f32> {
    let max_s = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

#[test]
fn pv_softmax_online_matches_standard() {
    for len in [1, 2, 6, 64, 384, 448, 1500] {
        let scores: Vec<f32> = (0..len)
            .map(|i| i as f32 * 0.1 - len as f32 * 0.05)
            .collect();
        let reference = softmax_standard(&scores);
        let mut online = vec![0.0_f32; len];
        softmax_online_inplace(&scores, &mut online);
        for (i, (&r, &o)) in reference.iter().zip(online.iter()).enumerate() {
            let diff = (r - o).abs();
            assert!(
                diff < 1e-5,
                "len={len}, i={i}: ref={r}, online={o}, diff={diff}"
            );
        }
    }
}

#[test]
fn pv_softmax_sum_to_one() {
    for len in [1, 6, 64, 1500] {
        let scores: Vec<f32> = (0..len).map(|i| i as f32 * 0.3 - 5.0).collect();
        let mut weights = vec![0.0_f32; len];
        softmax_online_inplace(&scores, &mut weights);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "len={len}: sum={sum}");
    }
}

#[test]
fn pv_softmax_positivity() {
    // Range limited to avoid f32 underflow: exp(-80) ≈ 1.8e-35 > 0, but exp(-200) = 0.0
    let scores = [-20.0_f32, -10.0, 0.0, 10.0, 20.0];
    let mut weights = vec![0.0_f32; 5];
    softmax_online_inplace(&scores, &mut weights);
    for (i, &w) in weights.iter().enumerate() {
        assert!(w > 0.0, "i={i}: weight={w} should be positive");
    }
}

#[test]
fn pv_softmax_order_preservation() {
    let scores = [1.0_f32, 3.0, 2.0, 5.0, 4.0];
    let mut weights = vec![0.0_f32; 5];
    softmax_online_inplace(&scores, &mut weights);
    assert!(weights[3] > weights[1]); // 5.0 > 3.0
    assert!(weights[1] > weights[2]); // 3.0 > 2.0
    assert!(weights[2] > weights[0]); // 2.0 > 1.0
}

#[test]
fn pv_softmax_shift_invariance() {
    let scores = [1.0_f32, 2.0, 3.0, 4.0];
    let shifted: Vec<f32> = scores.iter().map(|&s| s + 1000.0).collect();
    let mut w1 = vec![0.0_f32; 4];
    let mut w2 = vec![0.0_f32; 4];
    softmax_online_inplace(&scores, &mut w1);
    softmax_online_inplace(&shifted, &mut w2);
    for (i, (&a, &b)) in w1.iter().zip(w2.iter()).enumerate() {
        assert!((a - b).abs() < 1e-6, "i={i}: w1={a}, w2={b}");
    }
}

#[test]
fn pv_softmax_single_element() {
    let mut w = [0.0_f32];
    softmax_online_inplace(&[42.0], &mut w);
    assert_eq!(w[0], 1.0);
}

// === pv:int8-symmetric-quant-v1 property tests ===

#[test]
fn pv_i8q_roundtrip_accuracy() {
    // Quantize → dequant should be within tolerance
    let row: Vec<f32> = (0..384).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
    let (q, scale) = quant_f32_row_to_i8(&row);
    for (i, (&orig, &qi)) in row.iter().zip(q.iter()).enumerate() {
        let recovered = qi as f32 * scale;
        let diff = (orig - recovered).abs();
        // Tolerance: scale / 127 ≈ quantization step
        assert!(
            diff < scale + 1e-6,
            "i={i}: orig={orig}, recovered={recovered}, diff={diff}"
        );
    }
}

#[test]
fn pv_i8q_zero_row() {
    let row = vec![0.0_f32; 64];
    let (q, scale) = quant_f32_row_to_i8(&row);
    assert_eq!(scale, 0.0);
    assert!(q.iter().all(|&v| v == 0));
}

#[test]
fn pv_i8q_range_bounded() {
    let row: Vec<f32> = (0..384).map(|i| i as f32 * 0.1 - 19.2).collect();
    let (q, _scale) = quant_f32_row_to_i8(&row);
    for &v in &q {
        assert!((-127..=127).contains(&v), "i8 value {v} out of range");
    }
}

#[test]
fn pv_i8q_dot_scalar_equivalence() {
    use std::f32::consts::PI;
    for len in [1, 8, 16, 64, 384, 1536] {
        let weights: Vec<f32> = (0..len)
            .map(|i| (i as f32 * 0.01 * PI).sin() * 0.3)
            .collect();
        let input: Vec<f32> = (0..len).map(|i| (i as f32 * 0.017 + 0.3).cos()).collect();

        // Reference: f32 dot product
        let ref_dot: f32 = weights.iter().zip(input.iter()).map(|(w, x)| w * x).sum();

        // INT8 dot product
        let (q, scale) = quant_f32_row_to_i8(&weights);
        let i8_dot = dot_i8(&q, &input, scale);

        let diff = (ref_dot - i8_dot).abs();
        // Tolerance scales with vector length (accumulation error) and quantization error
        let tol = len as f32 * scale * 0.5 + 1e-4;
        assert!(
            diff < tol,
            "len={len}: ref={ref_dot}, i8={i8_dot}, diff={diff}, tol={tol}"
        );
    }
}

#[test]
fn pv_i8q_dot_empty() {
    assert_eq!(dot_i8(&[], &[], 1.0), 0.0);
}

#[test]
fn pv_i8q_scale_positive() {
    let row: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let (_q, scale) = quant_f32_row_to_i8(&row);
    assert!(scale > 0.0, "scale should be positive for non-zero row");
}
