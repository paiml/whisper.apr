use super::int4_linear::Int4LinearBlock;
use super::joint::{LstmLayer, LstmPredictor, TdtJointNetwork};
use super::{TdtDecoder, TransducerConfig};

fn deterministic_weights(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    let step = 17 + (seed % 7) * 2;
    (0..len)
        .map(|idx| {
            let mixed = ((idx.wrapping_mul(step).wrapping_add(seed.wrapping_mul(11))) % 31) as f32;
            (mixed - 15.0) / 15.0 * scale
        })
        .collect()
}

fn fp32_matvec(weights: &[f32], bias: Option<&[f32]>, input: &[f32], out_dim: usize) -> Vec<f32> {
    let in_dim = input.len();
    let mut output = Vec::with_capacity(out_dim);
    for row_idx in 0..out_dim {
        let mut acc = bias.map_or(0.0, |slice| slice[row_idx]);
        let row_start = row_idx * in_dim;
        for col_idx in 0..in_dim {
            acc += weights[row_start + col_idx] * input[col_idx];
        }
        output.push(acc);
    }
    output
}

fn build_two_layer_predictor(
    vocab_size: usize,
    embed_dim: usize,
    hidden_dim: usize,
    group_size: usize,
) -> LstmPredictor {
    let embeddings = deterministic_weights(vocab_size * embed_dim, 3, 0.5);
    let layer0_in = Int4LinearBlock::from_f32(
        &deterministic_weights(4 * hidden_dim * embed_dim, 5, 0.4),
        Some(&deterministic_weights(4 * hidden_dim, 7, 0.1)),
        4 * hidden_dim,
        embed_dim,
        group_size,
    )
    .expect("layer0 input_proj");
    let layer0_hid = Int4LinearBlock::from_f32(
        &deterministic_weights(4 * hidden_dim * hidden_dim, 11, 0.4),
        None,
        4 * hidden_dim,
        hidden_dim,
        group_size,
    )
    .expect("layer0 hidden_proj");
    let layer1_in = Int4LinearBlock::from_f32(
        &deterministic_weights(4 * hidden_dim * hidden_dim, 13, 0.4),
        Some(&deterministic_weights(4 * hidden_dim, 17, 0.1)),
        4 * hidden_dim,
        hidden_dim,
        group_size,
    )
    .expect("layer1 input_proj");
    let layer1_hid = Int4LinearBlock::from_f32(
        &deterministic_weights(4 * hidden_dim * hidden_dim, 19, 0.4),
        None,
        4 * hidden_dim,
        hidden_dim,
        group_size,
    )
    .expect("layer1 hidden_proj");
    let layer0 = LstmLayer::new(layer0_in, layer0_hid).expect("layer0");
    let layer1 = LstmLayer::new(layer1_in, layer1_hid).expect("layer1");
    LstmPredictor::new(embeddings, vocab_size, embed_dim, vec![layer0, layer1]).expect("predictor")
}

#[test]
fn int4_linear_round_trip_accuracy_and_memory_reduction() {
    let out_dim = 16;
    let in_dim = 64;
    let group_size = 32;
    let weights = deterministic_weights(out_dim * in_dim, 2, 0.75);
    let bias = deterministic_weights(out_dim, 9, 0.2);
    let input = deterministic_weights(in_dim, 4, 0.5);

    let block = Int4LinearBlock::from_f32(&weights, Some(&bias), out_dim, in_dim, group_size)
        .expect("quantize block");
    let quant_out = block.matvec(&input).expect("int4 matvec");
    let ref_out = fp32_matvec(&weights, Some(&bias), &input, out_dim);

    assert_eq!(quant_out.len(), out_dim);
    let max_err = quant_out
        .iter()
        .zip(ref_out.iter())
        .map(|(&q_val, &r_val)| (q_val - r_val).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 0.35,
        "INT4 matvec max error {max_err} exceeded tolerance"
    );

    let fp32_bytes = out_dim * in_dim * core::mem::size_of::<f32>();
    assert!(
        block.packed_bytes() < fp32_bytes / 4,
        "packed_bytes {} should be < fp32_bytes/4 ({})",
        block.packed_bytes(),
        fp32_bytes / 4
    );
}

#[test]
fn lstm_predictor_state_evolution_and_finite_outputs() {
    let predictor = build_two_layer_predictor(8, 6, 8, 4);
    let init = predictor.init_state();
    assert_eq!(init.h.len(), 2);
    assert_eq!(init.c.len(), 2);
    assert!(init.h[0].iter().all(|&val| val == 0.0));

    let (out1, state1) = predictor.step(1, &init).expect("step 1");
    let (out2, state2) = predictor.step(3, &state1).expect("step 2");

    assert_eq!(out1.len(), 8);
    assert_eq!(out2.len(), 8);
    assert!(out1.iter().all(|val| val.is_finite()));
    assert!(out2.iter().all(|val| val.is_finite()));
    assert_ne!(state1.h, init.h);
    assert_ne!(state1.c, init.c);
    assert_ne!(state2.h, state1.h);
    assert_ne!(out1, out2);

    // Out-of-range token ID must be rejected.
    assert!(predictor.step(8, &init).is_err());
}
