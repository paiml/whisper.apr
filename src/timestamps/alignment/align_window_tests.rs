use super::*;
use crate::model::ModelConfig;
use crate::timestamps::alignment::align_output::AlignThresholds;
use crate::timestamps::alignment::teacher_force::score_token_logits;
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

fn small_synthetic_config(n_vocab: u32) -> ModelConfig {
    let mut cfg = ModelConfig::tiny();
    cfg.n_vocab = n_vocab;
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 1;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 2;
    cfg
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
    let model = WhisperApr::from_config(small_synthetic_config(51_865));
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
fn align_window_e2e_verifies_causal_logit_shift_and_en_non_en_languages() {
    // Build a small multilingual model with distinct positional embeddings at row 3 vs row 4
    // so causal row (prompt_len - 1 = 3) and shifted row (prompt_len = 4) have distinct scores.
    let mut model = WhisperApr::from_config(small_synthetic_config(51_865));
    let d_model = 16usize;
    let tok_a = match model.raw_tokenizer() {
        Tokenizer::Bpe(bpe) => bpe.encode("a").unwrap()[0] as usize,
        _ => unreachable!(),
    };
    {
        let emb = model.decoder_mut().token_embedding_mut();
        emb[tok_a * d_model] = 3.0;
        let pos = model.decoder_mut().positional_embedding_mut();
        // Position 3 (prompt_len - 1) strongly aligns with tok_a; position 4 opposes it.
        pos[3 * d_model] = 4.0;
        pos[4 * d_model] = -4.0;
        model.decoder_mut().finalize_weights();
    }
    let audio: Vec<f32> = (0..3_200)
        .map(|i| ((i as f32) * 0.1).sin() * 0.25)
        .collect();
    let tf_cfg = synthetic_tf_config();
    let report = model
        .align_window_with_language(&audio, "a b", Some("en"), &tf_cfg)
        .unwrap();

    // Independently compute decoder logits and verify report.words[0].score == row (prompt_len - 1).
    let bpe = match model.raw_tokenizer() {
        Tokenizer::Bpe(b) => b,
        _ => unreachable!(),
    };
    let (word_tokens, _) = tokenize_known_words(bpe, "a b").unwrap();
    let enc_out = model.encode(&model.compute_mel(&audio).unwrap()).unwrap();
    let prompt = build_align_prompt(51_865, Some("en")).unwrap();
    let prompt_len = prompt.len();
    let mut seq = prompt;
    seq.extend_from_slice(&word_tokens);
    let heads = default_alignment_heads(2, 2);
    let (logits, _) = model
        .decoder()
        .forward_with_cross_attention(&seq, &enc_out, &heads)
        .unwrap();
    let vocab = 51_865usize;
    let causal_row = &logits[(prompt_len - 1) * vocab..prompt_len * vocab];
    let wrong_row = &logits[prompt_len * vocab..(prompt_len + 1) * vocab];
    let expected_causal = score_token_logits(causal_row, word_tokens[0])
        .unwrap()
        .expected_log_prob;
    let wrong_shifted = score_token_logits(wrong_row, word_tokens[0])
        .unwrap()
        .expected_log_prob;
    assert!(
        (expected_causal - wrong_shifted).abs() > 1e-2,
        "test fixture must distinguish causal row ({expected_causal}) from shifted row ({wrong_shifted})"
    );
    assert!(
        (report.words[0].score - expected_causal).abs() < 1e-5,
        "align_window score {} != causal row score {}",
        report.words[0].score,
        expected_causal
    );

    // Multilingual non-EN language ("es") E2E succeeds; invalid language fails.
    let rep_es = model
        .align_window_with_language(&audio, "a b", Some("es"), &tf_cfg)
        .unwrap();
    assert!(rep_es.validate().is_ok());
    assert!(model
        .align_window_with_language(&audio, "a b", Some("zz_invalid"), &tf_cfg)
        .is_err());

    // English-only (.en, n_vocab=51864) E2E succeeds for None/Some("en") and rejects Some("es").
    let en_model = WhisperApr::from_config(small_synthetic_config(51_864));
    assert!(en_model
        .align_window_with_language(&audio, "a b", None, &tf_cfg)
        .unwrap()
        .validate()
        .is_ok());
    assert!(en_model
        .align_window_with_language(&audio, "a b", Some("en"), &tf_cfg)
        .unwrap()
        .validate()
        .is_ok());
    assert!(en_model
        .align_window_with_language(&audio, "a b", Some("es"), &tf_cfg)
        .is_err());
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
    let model = WhisperApr::from_config(small_synthetic_config(51_865));
    assert!(model
        .decoder()
        .forward_with_cross_attention(&[50_258, 1], &[], &[(0, 0)])
        .is_err());
}

#[test]
fn model_sha256_matches_fips_vectors_and_hashes_all_model_weights() {
    // FIPS 180-4 SHA-256 test vectors.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // Same-geometry models differing only in tail token_embedding (> index 64),
    // encoder block weights, or decoder block weights must produce distinct digests.
    let base_model = WhisperApr::from_config(small_synthetic_config(51_865));
    let base_sha = base_model.model_sha256();
    assert_eq!(base_sha.len(), 64);
    assert!(base_sha.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        base_sha,
        WhisperApr::from_config(small_synthetic_config(51_865)).model_sha256()
    );

    let mut tail_emb = WhisperApr::from_config(small_synthetic_config(51_865));
    let last_idx = tail_emb.decoder().token_embedding().len() - 1;
    assert!(last_idx > 64);
    tail_emb.decoder_mut().token_embedding_mut()[last_idx] += 0.25;
    let tail_sha = tail_emb.model_sha256();
    assert_ne!(base_sha, tail_sha);

    let mut enc_mut = WhisperApr::from_config(small_synthetic_config(51_865));
    enc_mut.encoder_mut().blocks_mut()[0].ln1.weight[0] += 0.5;
    let enc_sha = enc_mut.model_sha256();
    assert_ne!(base_sha, enc_sha);
    assert_ne!(tail_sha, enc_sha);

    let mut dec_mut = WhisperApr::from_config(small_synthetic_config(51_865));
    dec_mut.decoder_mut().blocks_mut()[0].ln3.bias[0] += 0.5;
    let dec_sha = dec_mut.model_sha256();
    assert_ne!(base_sha, dec_sha);
    assert_ne!(enc_sha, dec_sha);
}
