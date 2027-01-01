//! Unit tests for the end-to-end Parakeet-TDT runtime (`WAPR-TDT-001`).

use crate::audio::nemo_mel::NemoMelConfig;
use crate::model::fastconformer::{ConvSubsampling8x, FastConformerConfig, FastConformerEncoder};

use super::super::int4_linear::Int4LinearBlock;
use super::super::joint::{LstmLayer, LstmPredictor, TdtJointNetwork};
use super::super::TransducerConfig;
use super::{bucket_mel_frames, ParakeetTdtModel, DEFAULT_BUCKET_MULTIPLE};

fn synthetic_pcm(n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|idx| {
            let t = idx as f32 / 16_000.0;
            0.3 * (2.0 * core::f32::consts::PI * 440.0 * t).sin()
                + 0.15 * (2.0 * core::f32::consts::PI * 880.0 * t).cos()
        })
        .collect()
}

fn tiny_components() -> (
    NemoMelConfig,
    FastConformerEncoder,
    LstmPredictor,
    TdtJointNetwork,
    TransducerConfig,
) {
    let enc_cfg = FastConformerConfig::tiny_test();
    let mel = NemoMelConfig {
        n_mels: enc_cfg.n_mels,
        ..NemoMelConfig::parakeet_128()
    };
    let (vocab, pred_dim, joint_dim) = (8_usize, 8_usize, 12_usize);
    let durations = vec![0, 1, 2, 3, 4];
    let encoder = FastConformerEncoder::new(enc_cfg).expect("encoder");
    let block = |out_d: usize, in_d: usize| {
        Int4LinearBlock::from_f32(&vec![0.05; out_d * in_d], None, out_d, in_d, 4).expect("block")
    };
    let l0 = LstmLayer::new(block(pred_dim * 4, pred_dim), block(pred_dim * 4, pred_dim))
        .expect("lstm layer");
    let predictor = LstmPredictor::new(vec![0.1; vocab * pred_dim], vocab, pred_dim, vec![l0])
        .expect("predictor");
    let joint = TdtJointNetwork::new(
        block(joint_dim, enc_cfg.d_model),
        block(joint_dim, pred_dim),
        block(vocab + durations.len(), joint_dim),
        vocab,
        durations.len(),
    )
    .expect("joint");
    let dec = TransducerConfig {
        vocab_size: vocab,
        blank_id: (vocab - 1) as u32,
        durations,
        max_symbols_per_step: 4,
        frame_shift_secs: 0.08,
        max_hotword_bias: 5.0,
    };
    (mel, encoder, predictor, joint, dec)
}

#[test]
fn bucket_mel_frames_empty_returns_empty() {
    let out = bucket_mel_frames(&[], DEFAULT_BUCKET_MULTIPLE);
    assert!(out.is_empty());
}

#[test]
fn bucket_mel_frames_aligns_and_zero_pads() {
    let n_mels = 4;
    let one_frame = vec![vec![1.0, 2.0, 3.0, 4.0]];
    let padded_one = bucket_mel_frames(&one_frame, 32);
    assert_eq!(padded_one.len(), 32);
    assert_eq!(padded_one[0], vec![1.0, 2.0, 3.0, 4.0]);
    for row in &padded_one[1..] {
        assert_eq!(row.as_slice(), &[0.0; 4]);
    }

    let exact_32: Vec<Vec<f32>> = (0..32).map(|idx| vec![idx as f32; n_mels]).collect();
    let padded_exact = bucket_mel_frames(&exact_32, 32);
    assert_eq!(padded_exact.len(), 32);
    assert_eq!(padded_exact, exact_32);

    let thirty_three: Vec<Vec<f32>> = (0..33).map(|idx| vec![idx as f32; n_mels]).collect();
    let padded_64 = bucket_mel_frames(&thirty_three, 32);
    assert_eq!(padded_64.len(), 64);
    assert_eq!(&padded_64[..33], thirty_three.as_slice());
    for row in &padded_64[33..] {
        assert_eq!(row.as_slice(), &[0.0; 4]);
    }
}

#[test]
fn bucket_mel_frames_zero_multiple_does_not_panic() {
    let frames = vec![vec![0.5, -0.5]; 5];
    let out = bucket_mel_frames(&frames, 0);
    assert_eq!(out, frames);
}

#[test]
fn model_new_rejects_invalid_configs_and_mismatches() {
    let (mel, enc, pred, joint, dec) = tiny_components();
    assert!(ParakeetTdtModel::new(
        mel.clone(),
        enc.clone(),
        pred.clone(),
        joint.clone(),
        dec.clone(),
        0
    )
    .is_err());

    let mut bad_mel = mel.clone();
    bad_mel.n_mels = enc.config().n_mels + 1;
    assert!(ParakeetTdtModel::new(
        bad_mel,
        enc.clone(),
        pred.clone(),
        joint.clone(),
        dec.clone(),
        32
    )
    .is_err());

    let mut nan_mel = mel.clone();
    nan_mel.preemph = f32::NAN;
    assert!(ParakeetTdtModel::new(
        nan_mel,
        enc.clone(),
        pred.clone(),
        joint.clone(),
        dec.clone(),
        32
    )
    .is_err());

    let mut bad_vocab = dec.clone();
    bad_vocab.vocab_size += 1;
    assert!(ParakeetTdtModel::new(
        mel.clone(),
        enc.clone(),
        pred.clone(),
        joint.clone(),
        bad_vocab,
        32
    )
    .is_err());

    let mut bad_durs = dec.clone();
    bad_durs.durations.push(5);
    assert!(ParakeetTdtModel::new(
        mel.clone(),
        enc.clone(),
        pred.clone(),
        joint.clone(),
        bad_durs,
        32
    )
    .is_err());

    let mut nan_shift = dec;
    nan_shift.frame_shift_secs = f32::NAN;
    assert!(ParakeetTdtModel::new(mel, enc, pred, joint, nan_shift, 32).is_err());
}

#[test]
fn transcribe_empty_pcm_returns_empty_transcript() {
    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    assert_eq!(model.bucket_multiple(), DEFAULT_BUCKET_MULTIPLE);
    assert_eq!(
        model.mel_config().n_mels,
        FastConformerConfig::tiny_test().n_mels
    );
    let transcript = model.transcribe_pcm(&[], None).expect("empty pcm");
    assert!(transcript.tokens.is_empty());
    assert_eq!(transcript.encoder_frames, 0);
    assert_eq!(transcript.padded_mel_frames, 0);
    assert_eq!(transcript.duration_secs, 0.0);
}

#[test]
fn transcribe_non_finite_pcm_is_rejected() {
    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    assert!(model
        .transcribe_pcm(&[0.0_f32, f32::NAN, 0.1], None)
        .is_err());
    assert!(model
        .transcribe_pcm(&[0.0_f32, f32::INFINITY, 0.1], None)
        .is_err());
    assert!(model
        .transcribe_pcm(&[f32::NEG_INFINITY, 0.0_f32], None)
        .is_err());
}

#[test]
fn transcribe_pcm_e2e_deterministic_with_finite_timestamps() {
    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    let pcm = synthetic_pcm(4_000); // 0.25 s at 16 kHz
    let first = model.transcribe_pcm(&pcm, None).expect("first pass");
    let second = model.transcribe_pcm(&pcm, None).expect("second pass");
    assert_eq!(first, second);
    assert_eq!(first.padded_mel_frames % DEFAULT_BUCKET_MULTIPLE, 0);
    assert!(first.padded_mel_frames >= DEFAULT_BUCKET_MULTIPLE);
    // 4000 samples with hop_len=160 and reflect-pad n_fft/2=256 yields 26 raw mel frames -> ceil(26/8)=4
    let expected_raw_frames = 1 + 4_000 / model.mel_config().hop_len;
    assert_eq!(
        first.encoder_frames,
        ConvSubsampling8x::subsampled_len(expected_raw_frames)
    );
    assert!(first.encoder_frames <= first.padded_mel_frames.div_ceil(8));
    assert!((first.duration_secs - 0.25).abs() < 1e-6);

    let cfg = model.decoder_config();
    for tok in &first.tokens {
        assert_ne!(tok.token_id, cfg.blank_id);
        assert!(tok.start_frame <= tok.end_frame);
        assert!(tok.end_frame <= first.encoder_frames);
        assert!(tok.log_prob.is_finite());
        let start_s = tok.start_secs(cfg.frame_shift_secs);
        let end_s = tok.end_secs(cfg.frame_shift_secs);
        assert!(start_s.is_finite() && end_s.is_finite());
        assert!(0.0 <= start_s && start_s <= end_s);
    }
}

#[test]
fn transcribe_pcm_forwards_hotword_bias_with_blank_protection() {
    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    let pcm = synthetic_pcm(1_600); // 0.10 s at 16 kHz
    let target_id = 3_usize;
    let blank_idx = model.decoder_config().blank_id as usize;
    let mut bias_calls = 0_usize;
    let mut bias_fn = |logits: &mut [f32], _emitted: &[u32]| {
        bias_calls += 1;
        if let Some(slot) = logits.get_mut(target_id) {
            *slot += 100.0;
        }
        // Attempt to bias blank; TdtDecoder must restore blank logit to its original value.
        if let Some(blank_slot) = logits.get_mut(blank_idx) {
            *blank_slot += 1_000.0;
        }
    };
    let transcript = model
        .transcribe_pcm(&pcm, Some(&mut bias_fn))
        .expect("biased pass");
    assert!(bias_calls > 0, "hotword_bias hook must be invoked");
    assert!(
        !transcript.tokens.is_empty(),
        "strong non-blank bias should emit target tokens"
    );
    let cfg = model.decoder_config();
    for tok in &transcript.tokens {
        assert_eq!(tok.token_id, target_id as u32);
        assert_ne!(tok.token_id, cfg.blank_id);
        assert!(tok.start_frame <= tok.end_frame);
        assert!(tok.end_frame <= transcript.encoder_frames);
        assert!(tok.log_prob.is_finite());
        let start_s = tok.start_secs(cfg.frame_shift_secs);
        let end_s = tok.end_secs(cfg.frame_shift_secs);
        assert!(start_s.is_finite() && end_s.is_finite());
        assert!(0.0 <= start_s && start_s <= end_s);
    }
}

#[test]
fn transcribe_pcm_short_inputs_and_zero_duration_termination() {
    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    for &len in &[1_usize, 80, 159, 255] {
        let pcm = synthetic_pcm(len);
        let out = model
            .transcribe_pcm(&pcm, None)
            .expect("very short non-empty pcm must succeed");
        assert!(out.duration_secs.is_finite() && out.duration_secs > 0.0);
        assert_eq!(out.padded_mel_frames % DEFAULT_BUCKET_MULTIPLE, 0);
    }

    // Force non-blank emissions on every step while keeping duration logits untouched;
    // greedy TDT decoding must still terminate within encoder_frames * max_symbols_per_step.
    let pcm = synthetic_pcm(1_600);
    let target_id = 1_usize;
    let mut step_count = 0_usize;
    let mut bias_fn = |logits: &mut [f32], _emitted: &[u32]| {
        step_count += 1;
        if let Some(slot) = logits.get_mut(target_id) {
            *slot += 50.0;
        }
    };
    let out = model
        .transcribe_pcm(&pcm, Some(&mut bias_fn))
        .expect("termination under repeated non-blank bias");
    assert!(step_count > 0);
    assert!(!out.tokens.is_empty());
    let max_possible = out.encoder_frames * model.decoder_config().max_symbols_per_step;
    assert!(
        out.tokens.len() <= max_possible,
        "emitted {} tokens, exceeding max_symbols_per_step bound {}",
        out.tokens.len(),
        max_possible
    );
}

#[test]
fn backend_joint_out_error_propagates_instead_of_falling_back() {
    struct FailingJointBackend;
    impl super::ParakeetBackend<String> for FailingJointBackend {
        fn encode(
            &mut self,
            encoder: &FastConformerEncoder,
            mel: &[f32],
            n_frames: usize,
        ) -> Result<(Vec<f32>, usize), String> {
            encoder.forward(mel, n_frames).map_err(str::to_string)
        }

        fn joint_out(&mut self, _combined: &[f32]) -> Result<Option<Vec<f32>>, String> {
            Err("simulated cuda joint failure".to_string())
        }
    }

    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    let (total_bytes, max_layer_bytes) = model.gpu_fp16_weight_bytes();
    assert!(total_bytes > 0);
    assert!(max_layer_bytes > 0 && max_layer_bytes <= total_bytes);

    let pcm = synthetic_pcm(1_600);
    let err = model
        .transcribe_pcm_with_backend(&pcm, None, &mut FailingJointBackend)
        .expect_err("joint_out Err must propagate instead of falling back to CPU");
    assert_eq!(err, "simulated cuda joint failure");
}

#[test]
fn default_bucket_multiple_avoids_unmasked_tail_padding() {
    assert_eq!(DEFAULT_BUCKET_MULTIPLE, 1);
    let model = ParakeetTdtModel::tiny_test().expect("tiny test model");
    assert_eq!(model.bucket_multiple(), 1);
    // 4000 samples with hop_len=160 yields 26 raw mel frames (not a multiple of 32).
    let pcm = synthetic_pcm(4_000);
    let expected_raw_frames = 1 + 4_000 / model.mel_config().hop_len;
    assert_ne!(expected_raw_frames % 32, 0);
    let out = model.transcribe_pcm(&pcm, None).expect("default pass");
    assert_eq!(out.padded_mel_frames, expected_raw_frames);

    // Explicit bucket_multiple > 1 still pads to the requested multiple.
    let explicit = ParakeetTdtModel::new(
        model.mel_config().clone(),
        model.encoder.clone(),
        model.predictor.clone(),
        model.joint.clone(),
        model.decoder_config().clone(),
        32,
    )
    .expect("explicit bucket_multiple=32 model");
    let padded = explicit.transcribe_pcm(&pcm, None).expect("padded pass");
    assert_eq!(padded.padded_mel_frames, 32);
}
