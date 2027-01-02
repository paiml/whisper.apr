//! Unit and falsification tests for W2X-14 Script-as-Draft (`I-17`, `#243`).

use super::*;
use crate::inference::GreedyDecoder;
use crate::model::{Decoder, ModelConfig};

const EOT: u32 = 31;
const VOCAB: usize = 32;

/// Deterministic stateful oracle whose next-token logits depend on the full
/// prefix (proving any mismatch or stale prefix is caught immediately).
fn oracle_logits(prefix: &[u32], target_seq: &[u32]) -> Vec<f32> {
    let mut logits = vec![-10.0_f32; VOCAB];
    let gen_len = prefix.len().saturating_sub(1);
    let matches_target = prefix
        .iter()
        .skip(1)
        .zip(target_seq.iter())
        .all(|(a, b)| a == b);

    let next_tok = if matches_target {
        target_seq.get(gen_len).copied().unwrap_or(EOT)
    } else {
        // Deliberately diverge deterministically if caller ever feeds a wrong token
        let hash = prefix
            .iter()
            .fold(7u32, |acc, &t| acc.wrapping_mul(31).wrapping_add(t));
        (hash % 29) + 1
    };
    logits[next_tok as usize] = 10.0;
    logits
}

fn oracle_chunk_fn<'a>(
    target_seq: &'a [u32],
) -> impl FnMut(&[u32], &[u32]) -> WhisperResult<Vec<Vec<f32>>> + 'a {
    move |accepted_prefix: &[u32], chunk: &[u32]| {
        let mut prefix = accepted_prefix.to_vec();
        let mut rows = Vec::with_capacity(chunk.len() + 1);
        rows.push(oracle_logits(&prefix, target_seq));
        for &tok in chunk {
            prefix.push(tok);
            rows.push(oracle_logits(&prefix, target_seq));
        }
        Ok(rows)
    }
}

fn greedy_baseline(initial: &[u32], target_seq: &[u32], max_tokens: usize) -> Vec<u32> {
    let greedy = GreedyDecoder::new(max_tokens);
    greedy
        .decode(|prefix| Ok(oracle_logits(prefix, target_seq)), initial, EOT)
        .expect("greedy baseline")
}

#[test]
fn empty_draft_is_bit_equal_to_plain_greedy() {
    let target: Vec<u32> = (1..=20).collect();
    let initial = [0u32];
    let expected = greedy_baseline(&initial, &target, 64);

    let verifier = ScriptDraftDecoder::new(ScriptDraftConfig::new(64).with_chunk_size(8));
    let res = verifier
        .decode(oracle_chunk_fn(&target), &initial, &[], EOT)
        .expect("empty draft decode");

    assert_eq!(res.tokens, expected);
    assert_eq!(res.stats.draft_tokens_proposed, 0);
    assert_eq!(res.stats.acceptance_rate(), 0.0);
    assert_eq!(res.stats.greedy_fallback_steps, target.len() + 1);
}

#[test]
fn exact_draft_achieves_100_percent_acceptance_with_chunk_speedup() {
    let target: Vec<u32> = (1..=24).collect();
    let initial = [0u32];
    let expected = greedy_baseline(&initial, &target, 64);

    let verifier = ScriptDraftDecoder::new(ScriptDraftConfig::new(64).with_chunk_size(8));
    let res = verifier
        .decode(oracle_chunk_fn(&target), &initial, &target, EOT)
        .expect("exact draft decode");

    assert_eq!(res.tokens, expected);
    assert_eq!(res.stats.draft_tokens_rejected, 0);
    assert!(
        (res.stats.acceptance_rate() - 1.0).abs() < f64::EPSILON,
        "expected 100% acceptance, got {}",
        res.stats.acceptance_rate()
    );
    assert!(
        res.stats.chunks_verified < target.len() / 4,
        "expected chunked speedup (< {} calls), got {}",
        target.len() / 4,
        res.stats.chunks_verified
    );
}

#[test]
fn perturbed_drafts_5_10_20_100_percent_match_greedy_exactly_and_realign() {
    let target: Vec<u32> = (1..=20).chain(1..=20).collect(); // 40 tokens
    let initial = [0u32];
    let expected = greedy_baseline(&initial, &target, 64);

    // 5% substitution (2 of 40 changed)
    let mut draft_5 = target.clone();
    draft_5[7] = 28;
    draft_5[27] = 29;

    // 10% mixed (2 substitutions + 1 deletion + 1 insertion)
    let mut draft_10 = target.clone();
    draft_10[5] = 27;
    draft_10.remove(14);
    draft_10.insert(24, 26);
    draft_10[33] = 25;

    // 20% mixed perturbations
    let mut draft_20 = target.clone();
    for idx in [3, 8, 13, 18, 23, 28, 33, 38] {
        draft_20[idx] = 29;
    }

    // 100% adversarial unrelated draft
    let draft_100: Vec<u32> = vec![29; 40];

    let verifier = ScriptDraftDecoder::new(ScriptDraftConfig::new(64).with_chunk_size(8));

    for (label, draft, min_accept) in [
        ("5pct", &draft_5, 0.70),
        ("10pct", &draft_10, 0.55),
        ("20pct", &draft_20, 0.40),
        ("100pct_adversarial", &draft_100, 0.0),
    ] {
        let res = verifier
            .decode(oracle_chunk_fn(&target), &initial, draft, EOT)
            .expect("perturbed decode");
        assert_eq!(
            res.tokens, expected,
            "I-17 violation on {label}: output differed from plain greedy"
        );
        assert!(
            res.stats.acceptance_rate() >= min_accept,
            "expected realignment acceptance >= {min_accept} on {label}, got {}",
            res.stats.acceptance_rate()
        );
    }
}

#[test]
fn eot_mid_chunk_and_max_tokens_boundaries_stop_cleanly() {
    let target: Vec<u32> = vec![1, 2, 3];
    let initial = [0u32];
    // Draft continues well past EOT
    let long_draft: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

    let verifier = ScriptDraftDecoder::new(ScriptDraftConfig::new(32).with_chunk_size(8));
    let res = verifier
        .decode(oracle_chunk_fn(&target), &initial, &long_draft, EOT)
        .expect("eot mid-chunk");
    assert_eq!(res.tokens, vec![0, 1, 2, 3, EOT]);

    // Tight max_tokens cap mid-chunk (initial=1 + 4 generated = 5 total)
    let long_target: Vec<u32> = (1..=20).collect();
    let capped = ScriptDraftDecoder::new(ScriptDraftConfig::new(5).with_chunk_size(8));
    let capped_res = capped
        .decode(oracle_chunk_fn(&long_target), &initial, &long_target, EOT)
        .expect("max_tokens cap");
    assert_eq!(capped_res.tokens, vec![0, 1, 2, 3, 4]);
}

fn tiny_test_decoder() -> Decoder {
    let mut cfg = ModelConfig::tiny();
    cfg.n_audio_layer = 1;
    cfg.n_text_layer = 2;
    cfg.n_audio_state = 16;
    cfg.n_text_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_text_head = 2;
    cfg.n_vocab = VOCAB as u32;
    cfg.n_text_ctx = 64;
    let mut dec = Decoder::new(&cfg);
    // Give non-zero deterministic token embeddings so logits vary meaningfully per token.
    for (i, val) in dec.token_embedding_mut().iter_mut().enumerate() {
        *val = (((i * 17 + 3) % 19) as f32 - 9.0) * 0.05;
    }
    dec.finalize_weights();
    dec
}

#[test]
fn real_decoder_kv_truncate_and_script_draft_match_greedy_exactly() {
    let decoder = tiny_test_decoder();
    let encoder_output: Vec<f32> = (0..4 * 16)
        .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.04)
        .collect();
    let initial = [0u32, 1u32];

    // 1. Prove DecoderKVCache::truncate preserves cross_attn_cached and gives bit-identical logits.
    let mut cache_trunc = decoder.create_kv_cache();
    let mut cache_fresh = decoder.create_kv_cache();
    for tok in [0u32, 1, 2, 3, 4] {
        let _ = decoder
            .forward_one(tok, &encoder_output, &mut cache_trunc)
            .expect("fill cache_trunc");
    }
    assert_eq!(cache_trunc.seq_len(), 5);
    assert!(cache_trunc.cross_attn_cached);
    cache_trunc.truncate(2);
    assert_eq!(cache_trunc.seq_len(), 2);
    assert!(
        cache_trunc.cross_attn_cached,
        "truncate must keep cross-attention cached"
    );

    for tok in [0u32, 1] {
        let _ = decoder
            .forward_one(tok, &encoder_output, &mut cache_fresh)
            .expect("fill cache_fresh");
    }
    let logits_trunc = decoder
        .forward_one(7, &encoder_output, &mut cache_trunc)
        .expect("logits after truncate");
    let logits_fresh = decoder
        .forward_one(7, &encoder_output, &mut cache_fresh)
        .expect("logits on fresh cache");
    assert_eq!(logits_trunc, logits_fresh);

    // 2. Compute plain greedy decoding on the real Decoder (14 total tokens).
    let mut greedy_cache = decoder.create_kv_cache();
    let _ = decoder
        .forward_one(initial[0], &encoder_output, &mut greedy_cache)
        .expect("prefill 0");
    let mut expected = initial.to_vec();
    while expected.len() < 14 {
        let last = *expected.last().expect("non-empty");
        let logits = decoder
            .forward_one(last, &encoder_output, &mut greedy_cache)
            .expect("greedy step");
        let next = ScriptDraftDecoder::argmax(&logits);
        expected.push(next);
        if next == EOT {
            break;
        }
    }

    let verifier = ScriptDraftDecoder::new(ScriptDraftConfig::new(14).with_chunk_size(4));
    let exact_draft: Vec<u32> = expected[initial.len()..].to_vec();
    let mut perturbed_draft = exact_draft.clone();
    if perturbed_draft.len() >= 4 {
        perturbed_draft[1] = (perturbed_draft[1] + 5) % (EOT - 1);
        perturbed_draft[3] = (perturbed_draft[3] + 7) % (EOT - 1);
    }

    for (label, draft) in [
        ("empty", Vec::new()),
        ("exact", exact_draft),
        ("perturbed", perturbed_draft),
    ] {
        let res = verifier
            .decode_with_decoder(&decoder, &encoder_output, &initial, &draft, EOT, |_, _| {})
            .expect("decode_with_decoder");
        assert_eq!(
            res.tokens, expected,
            "real Decoder parity failed on {label} draft"
        );
    }
}

#[test]
fn invalid_inputs_fail_closed() {
    let verifier = ScriptDraftDecoder::new(ScriptDraftConfig::new(16));

    let empty_init = verifier.decode(|_, _| Ok(vec![vec![0.0; VOCAB]]), &[], &[1, 2], EOT);
    assert!(empty_init.is_err(), "empty initial_tokens must fail closed");

    let short_rows = verifier.decode(|_, _| Ok(vec![vec![0.0; VOCAB]]), &[0], &[1, 2, 3], EOT);
    assert!(
        short_rows.is_err(),
        "short verifier logit rows must fail closed"
    );
}
