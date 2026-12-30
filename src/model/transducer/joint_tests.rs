use super::int4_linear::Int4LinearBlock;
use super::joint::{LstmLayer, LstmPredictor, TdtJointNetwork, TdtLoraAdapter};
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

fn fp32_lstm_step(
    w_in: &[f32],
    b_in: Option<&[f32]>,
    w_hid: &[f32],
    input: &[f32],
    prev_h: &[f32],
    prev_c: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let h_dim = prev_h.len();
    let g_in = fp32_matvec(w_in, b_in, input, 4 * h_dim);
    let g_hid = fp32_matvec(w_hid, None, prev_h, 4 * h_dim);
    let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
    let (mut next_h, mut next_c) = (Vec::with_capacity(h_dim), Vec::with_capacity(h_dim));
    for idx in 0..h_dim {
        let i_g = sig(g_in[idx] + g_hid[idx]);
        let f_g = sig(g_in[h_dim + idx] + g_hid[h_dim + idx]);
        let c_g = (g_in[2 * h_dim + idx] + g_hid[2 * h_dim + idx]).tanh();
        let o_g = sig(g_in[3 * h_dim + idx] + g_hid[3 * h_dim + idx]);
        let cell = f_g * prev_c[idx] + i_g * c_g;
        next_c.push(cell);
        next_h.push(o_g * cell.tanh());
    }
    (next_h, next_c)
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
fn int4_linear_round_trip_edge_cases_and_error_paths() {
    // Standard divisible case + memory reduction.
    let (out_dim, in_dim, group_size) = (16, 64, 32);
    let weights = deterministic_weights(out_dim * in_dim, 2, 0.75);
    let bias = deterministic_weights(out_dim, 9, 0.2);
    let input = deterministic_weights(in_dim, 4, 0.5);
    let block = Int4LinearBlock::from_f32(&weights, Some(&bias), out_dim, in_dim, group_size)
        .expect("quantize block");
    let quant_out = block.matvec(&input).expect("int4 matvec");
    let ref_out = fp32_matvec(&weights, Some(&bias), &input, out_dim);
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
    assert!(block.packed_bytes() < fp32_bytes / 4);

    // Odd in_dim (13), partial group (13 % 8 != 0), group_size > in_dim (5 < 16), bias: None.
    for (o_d, i_d, g_s) in [(5_usize, 13_usize, 8_usize), (4, 5, 16)] {
        let w = deterministic_weights(o_d * i_d, 3, 0.6);
        let x = deterministic_weights(i_d, 5, 0.5);
        let blk = Int4LinearBlock::from_f32(&w, None, o_d, i_d, g_s).expect("edge block");
        let got = blk.matvec(&x).expect("edge matvec");
        let exp = fp32_matvec(&w, None, &x, o_d);
        let err = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(err < 0.25, "edge ({o_d},{i_d},{g_s}) err={err}");
    }

    // All-zero weight group (max_abs == 0.0).
    let zero_blk = Int4LinearBlock::from_f32(&[0.0; 12], None, 3, 4, 2).expect("zero block");
    assert_eq!(zero_blk.matvec(&[1.0, -2.0, 3.0, -4.0]).unwrap(), [0.0; 3]);

    // Error paths: zero dims, length mismatch, NaN/Inf weights, bias, and input.
    assert!(Int4LinearBlock::from_f32(&[0.0; 4], None, 0, 4, 2).is_err());
    assert!(Int4LinearBlock::from_f32(&[0.0; 4], None, 2, 0, 2).is_err());
    assert!(Int4LinearBlock::from_f32(&[0.0; 4], None, 2, 2, 0).is_err());
    assert!(Int4LinearBlock::from_f32(&[0.0; 3], None, 2, 2, 2).is_err());
    assert!(Int4LinearBlock::from_f32(&[f32::NAN, 0.0, 0.0, 0.0], None, 2, 2, 2).is_err());
    assert!(Int4LinearBlock::from_f32(&[0.0; 4], Some(&[f32::INFINITY, 0.0]), 2, 2, 2).is_err());
    assert!(zero_blk.matvec(&[1.0, 2.0]).is_err());
    assert!(zero_blk.matvec(&[f32::NAN, 0.0, 0.0, 0.0]).is_err());
}

#[test]
fn lstm_layer_and_predictor_match_fp32_reference() {
    let (in_dim, h_dim) = (4, 3);
    let w_in = deterministic_weights(4 * h_dim * in_dim, 5, 0.5);
    let b_in = deterministic_weights(4 * h_dim, 7, 0.2);
    let w_hid = deterministic_weights(4 * h_dim * h_dim, 11, 0.5);
    let inp_blk = Int4LinearBlock::from_f32(&w_in, Some(&b_in), 4 * h_dim, in_dim, 2).unwrap();
    let hid_blk = Int4LinearBlock::from_f32(&w_hid, None, 4 * h_dim, h_dim, 2).unwrap();
    let layer = LstmLayer::new(inp_blk, hid_blk).expect("layer");

    let x = vec![0.4, -0.6, 0.8, -0.2];
    let prev_h = vec![0.2, -0.3, 0.5];
    let prev_c = vec![-0.4, 0.7, 0.1];
    let (got_h, got_c) = layer.step(&x, &prev_h, &prev_c).expect("step");
    let (ref_h, ref_c) = fp32_lstm_step(&w_in, Some(&b_in), &w_hid, &x, &prev_h, &prev_c);

    for idx in 0..h_dim {
        assert!(
            (got_h[idx] - ref_h[idx]).abs() < 0.06,
            "h[{idx}] mismatch: got={} ref={}",
            got_h[idx],
            ref_h[idx]
        );
        assert!(
            (got_c[idx] - ref_c[idx]).abs() < 0.08,
            "c[{idx}] mismatch: got={} ref={}",
            got_c[idx],
            ref_c[idx]
        );
    }

    let predictor = build_two_layer_predictor(8, 6, 8, 4);
    let init = predictor.init_state();
    let (out1, state1) = predictor.step(1, &init).expect("step 1");
    let (out2, state2) = predictor.step(3, &state1).expect("step 2");
    assert_ne!(state1.h, init.h);
    assert_ne!(state2.h, state1.h);
    assert_ne!(out1, out2);
    assert!(predictor.step(8, &init).is_err());
}

#[test]
fn tdt_joint_network_numerical_reference_lora_adapter_and_errors() {
    let (enc_dim, pred_dim, joint_dim, vocab_size, num_durations) = (4, 4, 4, 4, 3);
    let total_out = vocab_size + num_durations;
    let w_enc = deterministic_weights(joint_dim * enc_dim, 1, 0.5);
    let w_pred = deterministic_weights(joint_dim * pred_dim, 2, 0.5);
    let w_out = deterministic_weights(total_out * joint_dim, 3, 0.5);
    let b_out = deterministic_weights(total_out, 4, 0.2);

    let enc_proj = Int4LinearBlock::from_f32(&w_enc, None, joint_dim, enc_dim, 2).unwrap();
    let pred_proj = Int4LinearBlock::from_f32(&w_pred, None, joint_dim, pred_dim, 2).unwrap();
    let out_proj =
        Int4LinearBlock::from_f32(&w_out, Some(&b_out), total_out, joint_dim, 2).unwrap();
    let joint = TdtJointNetwork::new(
        enc_proj.clone(),
        pred_proj.clone(),
        out_proj.clone(),
        vocab_size,
        num_durations,
    )
    .expect("joint");

    let enc_frame = vec![0.5, -0.3, 0.8, 0.2];
    let pred_out = vec![-0.4, 0.6, 0.1, -0.7];
    let (tok_base, dur_base) = joint.forward(&enc_frame, &pred_out, None).expect("base");

    // Verify exact FP32 reference: out_proj(ReLU(enc_proj(e) + pred_proj(p))).
    let ref_e = enc_proj.matvec(&enc_frame).unwrap();
    let ref_p = pred_proj.matvec(&pred_out).unwrap();
    let ref_h: Vec<f32> = ref_e
        .iter()
        .zip(&ref_p)
        .map(|(&a, &b)| (a + b).max(0.0))
        .collect();
    let ref_logits = out_proj.matvec(&ref_h).unwrap();
    assert_eq!(tok_base, &ref_logits[..vocab_size]);
    assert_eq!(dur_base, &ref_logits[vocab_size..]);

    // Verify TdtLoraAdapter: out_proj(h) + (alpha / rank) * B(A(h)).
    let rank = 2;
    let alpha = 4.0_f32;
    let a_w = vec![1.0, 0.0, 0.5, -0.5, 0.0, 1.0, -0.25, 0.25];
    let b_w = deterministic_weights(total_out * rank, 13, 0.4);
    let lora = TdtLoraAdapter::new(a_w.clone(), b_w.clone(), joint_dim, total_out, rank, alpha)
        .expect("valid lora");
    let (tok_lora, dur_lora) = joint
        .forward_with_lora(&enc_frame, &pred_out, Some(&lora))
        .expect("forward_with_lora");
    let a_h = fp32_matvec(&a_w, None, &ref_h, rank);
    let b_ah = fp32_matvec(&b_w, None, &a_h, total_out);
    let scale = alpha / (rank as f32);
    for idx in 0..vocab_size {
        assert!((tok_lora[idx] - (tok_base[idx] + scale * b_ah[idx])).abs() < 1e-5);
    }
    for idx in 0..num_durations {
        assert!((dur_lora[idx] - (dur_base[idx] + scale * b_ah[vocab_size + idx])).abs() < 1e-5);
    }

    // Error paths: validation, non-finite lora_delta, extreme +Inf + (-Inf) = NaN hidden rejection.
    assert!(
        TdtJointNetwork::new(enc_proj.clone(), pred_proj.clone(), out_proj.clone(), 0, 3).is_err()
    );
    assert!(
        TdtJointNetwork::new(enc_proj.clone(), pred_proj.clone(), out_proj.clone(), 4, 0).is_err()
    );
    assert!(TdtJointNetwork::new(enc_proj.clone(), pred_proj.clone(), out_proj, 3, 3).is_err());
    assert!(joint
        .forward(&enc_frame, &pred_out, Some(&[f32::NAN; 7]))
        .is_err());
    assert!(joint
        .forward(&enc_frame, &pred_out, Some(&[0.0; 2]))
        .is_err());
    assert!(TdtLoraAdapter::new(vec![0.0; 4], vec![0.0; 4], 2, 2, 2, -1.0).is_err());
    assert!(TdtLoraAdapter::new(vec![f32::NAN; 4], vec![0.0; 4], 2, 2, 2, 1.0).is_err());

    // Extreme finite inputs causing (+Inf) + (-Inf) = NaN in hidden sum must return Err (not 0.0!).
    let sum_proj = Int4LinearBlock::from_f32(&[1.0, 1.0, 0.0, 0.0], None, 2, 2, 2).unwrap();
    let out2 = Int4LinearBlock::from_f32(&[1.0, 0.0, 0.0, 1.0], None, 2, 2, 2).unwrap();
    let enc_h = sum_proj.matvec(&[f32::MAX, f32::MAX]).unwrap();
    let pred_h = sum_proj.matvec(&[-f32::MAX, -f32::MAX]).unwrap();
    assert!(enc_h[0].is_infinite() && enc_h[0].is_sign_positive());
    assert!(pred_h[0].is_infinite() && pred_h[0].is_sign_negative());
    let extreme_joint = TdtJointNetwork::new(sum_proj.clone(), sum_proj, out2, 1, 1).unwrap();
    assert_eq!(
        extreme_joint.forward(&[f32::MAX, f32::MAX], &[-f32::MAX, -f32::MAX], None),
        Err("non-finite joint hidden activation")
    );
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

    assert_eq!(tokens.len(), 3);
    assert!(tokens.iter().all(|tok| tok.token_id == 2));
    assert_eq!((tokens[0].start_frame, tokens[0].end_frame), (0, 2));
    assert_eq!((tokens[1].start_frame, tokens[1].end_frame), (2, 4));
    assert_eq!((tokens[2].start_frame, tokens[2].end_frame), (4, 6));
}
