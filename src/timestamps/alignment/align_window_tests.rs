use super::*;
use crate::model::ModelConfig;
use crate::timestamps::alignment::align_output::AlignThresholds;
#[cfg(not(feature = "std"))]
use alloc::string::ToString;

fn synthetic_tf_config() -> TeacherForceConfig {
    TeacherForceConfig {
        alignment_heads: Vec::new(),
        thresholds: AlignThresholds {
            min_aligned_score: -1.0,
            min_margin: 0.2,
            min_unclear_score: -5.0,
        },
        energy_threshold: 0.05,
        cost_scale: 10_000,
    }
}

#[test]
fn default_alignment_heads_covers_standard_and_custom_geometries() {
    let cases = [
        (4, 6),
        (6, 8),
        (12, 12),
        (24, 16),
        (32, 20),
        (4, 20),
        (2, 3),
    ];
    for (layers, heads) in cases {
        let got = default_alignment_heads(layers, heads);
        assert!(!got.is_empty(), "empty heads for ({layers}, {heads})");
        for &(l, h) in &got {
            assert!(l < layers, "layer {l} >= {layers}");
            assert!(h < heads, "head {h} >= {heads}");
        }
    }
    assert!(default_alignment_heads(0, 6).is_empty());
    assert!(default_alignment_heads(4, 0).is_empty());
}

#[test]
fn frame_rms_energy_distinguishes_silence_and_synthetic_burst() {
    // Frame 0: silence (320 zeros); Frame 1: constant 0.5; Frame 2: past audio end.
    let mut audio = vec![0.0f32; 320];
    audio.extend(vec![0.5f32; 320]);
    let energy = frame_rms_energy(&audio, 3);
    assert_eq!(energy.len(), 3);
    assert_eq!(energy[0], 0.0);
    assert!((energy[1] - 0.5).abs() < 1e-6);
    assert_eq!(energy[2], 0.0);
}

#[test]
fn tokenize_known_words_splits_and_refuses_empty_text() {
    let tok = BpeTokenizer::with_base_tokens();
    let (ids, spans) = tokenize_known_words(&tok, "alpha beta gamma").unwrap();
    assert!(!ids.is_empty());
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].word, "alpha");
    assert_eq!(spans[1].word, "beta");
    assert_eq!(spans[2].word, "gamma");
    assert_eq!(spans[0].token_start, 0);
    assert_eq!(spans[0].token_end, spans[1].token_start);
    assert_eq!(spans[1].token_end, spans[2].token_start);
    assert_eq!(spans[2].token_end, ids.len());

    assert!(tokenize_known_words(&tok, "").is_err());
    assert!(tokenize_known_words(&tok, "   \t\n  ").is_err());
}

#[test]
fn align_window_refuses_invalid_audio_and_runs_synthetic_end_to_end() {
    let mut cfg = ModelConfig::tiny();
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 1;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 2;
    let model = WhisperApr::from_config(cfg);
    let tf_cfg = synthetic_tf_config();

    // Refuses empty, non-finite, and > 30s audio.
    assert!(model.align_window(&[], "alpha beta", &tf_cfg).is_err());
    assert!(model
        .align_window(&[0.0, f32::NAN, 0.0], "alpha beta", &tf_cfg)
        .is_err());
    assert!(model
        .align_window(&vec![0.0f32; MAX_WINDOW_SAMPLES + 1], "alpha beta", &tf_cfg)
        .is_err());

    // Synthetic 0.5s sine-like burst (8000 samples = 25 frames).
    let audio: Vec<f32> = (0..8_000)
        .map(|i| ((i as f32) * 0.1).sin() * 0.25)
        .collect();
    let report = model.align_window(&audio, "alpha beta", &tf_cfg).unwrap();
    assert!(report.validate().is_ok());
    assert_eq!(report.words.len(), 2);
    assert_eq!(report.words[0].word, "alpha");
    assert_eq!(report.words[1].word, "beta");
    assert_eq!(report.total_samples, 8_000);
    assert_eq!(report.model_sha256, model.model_sha256());

    // Refuses +/-Inf audio; accepts 1-sample finite audio without panicking.
    assert!(model
        .align_window(&[f32::INFINITY, 0.0], "alpha", &tf_cfg)
        .is_err());
    assert!(model
        .align_window(&[f32::NEG_INFINITY, 0.0], "alpha", &tf_cfg)
        .is_err());
    // 1-sample audio (1 frame): refuses >1-token text cleanly, succeeds for 1-token text.
    assert!(model.align_window(&[0.0], "alpha", &tf_cfg).is_err());
    let one_sample = model.align_window(&[0.0], "a", &tf_cfg).unwrap();
    assert_eq!(one_sample.total_samples, 1);
}

#[test]
fn build_align_prompt_handles_english_only_and_multilingual_models() {
    // English-only vocab (51864): [SOT, NO_TIMESTAMPS] (len 2).
    let en = build_align_prompt(51_864, None).unwrap();
    assert_eq!(en.len(), 2);
    assert_eq!(build_align_prompt(51_864, Some("en")).unwrap(), en);
    assert!(build_align_prompt(51_864, Some("es")).is_err());

    // Multilingual vocab (51865): [SOT, lang, TRANSCRIBE, NO_TIMESTAMPS] (len 4).
    let multi_en = build_align_prompt(51_865, None).unwrap();
    let multi_es = build_align_prompt(51_865, Some("es")).unwrap();
    assert_eq!(multi_en.len(), 4);
    assert_eq!(multi_es.len(), 4);
    assert_ne!(multi_en[1], multi_es[1]);
    assert!(build_align_prompt(51_865, Some("zz_invalid")).is_err());
}

#[test]
fn causal_slice_heads_uses_prompt_len_minus_one_and_refuses_empty_encoder() {
    // Sequence length 6 (prompt_len=4 + 2 word tokens), ef=3 frames, af=2 active.
    // Row 3 (prompt_len - 1) must align word_token 0; row 4 must align word_token 1.
    let mut raw_head = vec![0.0f32; 6 * 3];
    raw_head[3 * 3] = 0.91;
    raw_head[3 * 3 + 1] = 0.09;
    raw_head[4 * 3] = 0.12;
    raw_head[4 * 3 + 1] = 0.88;
    raw_head[5 * 3] = 0.55; // EOT step must NOT be selected for word_token 1
    let sliced = slice_heads(&[raw_head], 3, 2, 3, 2).unwrap();
    assert_eq!(sliced[0], vec![0.91, 0.09, 0.12, 0.88]);
    assert!(slice_heads(&[vec![0.0; 18]], 3, 2, 0, 1).is_err());
    assert!(slice_heads(&[vec![0.0; 6]], 3, 2, 3, 2).is_err());

    // Empty encoder_output must return Err, never panic.
    let mut cfg = ModelConfig::tiny();
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 1;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 1;
    let model = WhisperApr::from_config(cfg);
    assert!(model
        .decoder()
        .forward_with_cross_attention(&[50_258, 1], &[], &[(0, 0)])
        .is_err());
}

#[test]
fn model_sha256_is_real_64_hex_and_distinguishes_models() {
    let tiny = WhisperApr::tiny().model_sha256();
    let base = WhisperApr::base().model_sha256();
    assert_eq!(tiny.len(), 64);
    assert_eq!(base.len(), 64);
    assert!(tiny.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(tiny, "0".repeat(64));
    assert_ne!(tiny, base);
    assert_eq!(tiny, WhisperApr::tiny().model_sha256());
}
