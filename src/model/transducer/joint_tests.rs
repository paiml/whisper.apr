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

#[test]
fn tdt_joint_network_lora_additive_residual_exact_equality() {
    let enc_dim = 8;
    let pred_dim = 8;
    let joint_dim = 12;
    let vocab_size = 6;
    let num_durations = 5;
    let total_out = vocab_size + num_durations;

    let enc_proj = Int4LinearBlock::from_f32(
        &deterministic_weights(joint_dim * enc_dim, 1, 0.5),
        None,
        joint_dim,
        enc_dim,
        4,
    )
    .expect("enc_proj");
    let pred_proj = Int4LinearBlock::from_f32(
        &deterministic_weights(joint_dim * pred_dim, 2, 0.5),
        None,
        joint_dim,
        pred_dim,
        4,
    )
    .expect("pred_proj");
    let out_proj = Int4LinearBlock::from_f32(
        &deterministic_weights(total_out * joint_dim, 3, 0.5),
        Some(&deterministic_weights(total_out, 4, 0.2)),
        total_out,
        joint_dim,
        4,
    )
    .expect("out_proj");
    let joint =
        TdtJointNetwork::new(enc_proj, pred_proj, out_proj, vocab_size, num_durations).expect("jn");

    let enc_frame = deterministic_weights(enc_dim, 5, 0.6);
    let pred_out = deterministic_weights(pred_dim, 6, 0.6);
    let zero_delta = vec![0.0_f32; total_out];

    let (tok_none, dur_none) = joint.forward(&enc_frame, &pred_out, None).expect("no lora");
    let (tok_zero, dur_zero) = joint
        .forward(&enc_frame, &pred_out, Some(&zero_delta))
        .expect("zero lora");
    assert_eq!(tok_none, tok_zero);
    assert_eq!(dur_none, dur_zero);

    let mut nonzero_delta = vec![0.0_f32; total_out];
    nonzero_delta[2] = 1.5;
    nonzero_delta[vocab_size + 3] = -0.75;
    let (tok_adj, dur_adj) = joint
        .forward(&enc_frame, &pred_out, Some(&nonzero_delta))
        .expect("nonzero lora");
    assert!((tok_adj[2] - (tok_none[2] + 1.5)).abs() < 1e-6);
    assert!((dur_adj[3] - (dur_none[3] - 0.75)).abs() < 1e-6);
    assert!(joint
        .forward(&enc_frame, &pred_out, Some(&[0.0; 2]))
        .is_err());
}

#[test]
fn end_to_end_predictor_joint_decode_greedy() {
    let vocab_size = 6;
    let blank_id = 5_u32;
    let num_durations = 5;
    let enc_dim = 4;
    let pred_dim = 4;
    let joint_dim = 4;
    let total_out = vocab_size + num_durations;

    let predictor = build_two_layer_predictor(vocab_size, 4, pred_dim, 4);
    let enc_proj = Int4LinearBlock::from_f32(
        &deterministic_weights(joint_dim * enc_dim, 21, 0.2),
        None,
        joint_dim,
        enc_dim,
        4,
    )
    .expect("enc_proj");
    let pred_proj = Int4LinearBlock::from_f32(
        &deterministic_weights(joint_dim * pred_dim, 23, 0.2),
        None,
        joint_dim,
        pred_dim,
        4,
    )
    .expect("pred_proj");
    // Bias joint output strongly toward non-blank token 2 with duration index 2 (d=2).
    let mut out_bias = vec![-2.0_f32; total_out];
    out_bias[2] = 6.0;
    out_bias[vocab_size + 2] = 6.0;
    let out_proj = Int4LinearBlock::from_f32(
        &deterministic_weights(total_out * joint_dim, 29, 0.05),
        Some(&out_bias),
        total_out,
        joint_dim,
        4,
    )
    .expect("out_proj");
    let joint = TdtJointNetwork::new(enc_proj, pred_proj, out_proj, vocab_size, num_durations)
        .expect("joint");

    let config = TransducerConfig {
        vocab_size,
        blank_id,
        durations: vec![0, 1, 2, 3, 4],
        max_symbols_per_step: 4,
        frame_shift_secs: 0.08,
        max_hotword_bias: 5.0,
    };
    let enc_frames: Vec<Vec<f32>> = (0..6)
        .map(|frame| deterministic_weights(enc_dim, frame + 1, 0.3))
        .collect();

    let mut pred_state = predictor.init_state();
    let (mut pred_out, next_state) = predictor.step(blank_id, &pred_state).expect("bos step");
    pred_state = next_state;
    let mut last_emitted_len = 0_usize;

    let tokens = TdtDecoder::decode_greedy(
        &config,
        enc_frames.len(),
        |frame, emitted| {
            if emitted.len() > last_emitted_len {
                let last_tok = *emitted.last().expect("emitted non-empty");
                let (new_out, new_state) = predictor.step(last_tok, &pred_state)?;
                pred_out = new_out;
                pred_state = new_state;
                last_emitted_len = emitted.len();
            }
            joint.forward(&enc_frames[frame], &pred_out, None)
        },
        None,
    )
    .expect("end-to-end greedy TDT decode");

    // 6 frames with d=2 skips -> frames 0, 2, 4 -> 3 emitted tokens of id 2.
    assert_eq!(tokens.len(), 3);
    assert!(tokens.iter().all(|tok| tok.token_id == 2));
    assert_eq!((tokens[0].start_frame, tokens[0].end_frame), (0, 2));
    assert_eq!((tokens[1].start_frame, tokens[1].end_frame), (2, 4));
    assert_eq!((tokens[2].start_frame, tokens[2].end_frame), (4, 6));
}
