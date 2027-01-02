//! Unit and falsification tests for per-hypothesis stateful beam search (`#197`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::*;
use crate::error::WhisperError;
use crate::model::{Decoder, DecoderKVCache, ModelConfig};

const VOCAB: usize = 32;
const SOT: u32 = 1;
const EOT: u32 = 31;

/// Stand-in incremental decoder state mirroring `WhisperApr::decode_features`:
/// only tokens at `tokens[processed..]` are fed, and if `tokens.len() <= processed`
/// (the shared-cache failure mode from #197) all logits stay at `-inf`.
#[derive(Debug, Clone, Default)]
struct IncrementalStandInState {
    processed: usize,
    history: Vec<u32>,
}

/// Stand-in step where the globally optimal sequence starts with the second-best
/// token (`20`) rather than the greedy winner (`10`).
fn second_best_prefix_step(
    tokens: &[u32],
    state: &mut IncrementalStandInState,
) -> WhisperResult<Vec<f32>> {
    let mut logits = vec![f32::NEG_INFINITY; VOCAB];
    if tokens.len() <= state.processed {
        return Ok(logits);
    }
    for &tok in &tokens[state.processed..] {
        state.history.push(tok);
    }
    state.processed = tokens.len();

    assert_eq!(
        state.history.as_slice(),
        tokens,
        "per-hypothesis state diverged from token prefix"
    );

    // Default low background so softmax has finite mass on all tokens.
    logits.fill(-10.0);

    match state.history.as_slice() {
        [SOT] => {
            // Greedy winner 10 beats 20 at step 0, but only slightly.
            logits[10] = 2.0;
            logits[20] = 1.6;
        }
        [SOT, 10] => {
            // Path starting with 10 is flat/uncertain at step 1 -> low log-prob.
            logits[11] = 0.0;
            logits[12] = -0.1;
            logits[13] = -0.1;
            logits[14] = -0.1;
        }
        [SOT, 20] => {
            // Path starting with 20 has a sharp, high-probability continuation.
            logits[21] = 6.0;
        }
        [SOT, 10, 11] | [SOT, 20, 21] => {
            logits[EOT as usize] = 8.0;
        }
        _ => {
            logits[EOT as usize] = 0.0;
        }
    }

    Ok(logits)
}

#[test]
fn test_beam_with_state_finds_second_best_prefix_winner() {
    let initial = [SOT];

    let greedy = BeamSearchDecoder::new(1, 10);
    let greedy_tokens = greedy
        .decode_with_state(
            IncrementalStandInState::default(),
            second_best_prefix_step,
            &initial,
            EOT,
        )
        .expect("greedy stateful decode");
    assert_eq!(
        greedy_tokens,
        vec![SOT, 10, 11, EOT],
        "beam_size=1 must follow the greedy first token"
    );

    let beam = BeamSearchDecoder::new(2, 10);
    let beam_tokens = beam
        .decode_with_state(
            IncrementalStandInState::default(),
            second_best_prefix_step,
            &initial,
            EOT,
        )
        .expect("beam_size=2 stateful decode");
    assert_eq!(
        beam_tokens,
        vec![SOT, 20, 21, EOT],
        "beam_size=2 must recover the globally optimal sequence starting with the 2nd-best token"
    );
}

/// Non-Markovian stand-in state whose logits depend on an accumulated rolling
/// hash of every token fed to it; any cross-hypothesis contamination immediately
/// perturbs the emitted logits.
#[derive(Debug, Clone)]
struct NonMarkovianState {
    processed: usize,
    acc: u64,
    fed_tokens: Vec<u32>,
}

impl Default for NonMarkovianState {
    fn default() -> Self {
        Self {
            processed: 0,
            acc: 0x9E37_79B9_7F4A_7C15,
            fed_tokens: Vec::new(),
        }
    }
}

fn non_markovian_step(tokens: &[u32], state: &mut NonMarkovianState) -> WhisperResult<Vec<f32>> {
    if tokens.len() <= state.processed {
        return Ok(vec![f32::NEG_INFINITY; VOCAB]);
    }
    for &tok in &tokens[state.processed..] {
        state.acc = state
            .acc
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(u64::from(tok) + 1);
        state.fed_tokens.push(tok);
    }
    state.processed = tokens.len();

    let mut logits = vec![-6.0_f32; VOCAB];
    let step = state.fed_tokens.len();
    for (idx, slot) in logits.iter_mut().enumerate().take(VOCAB - 1).skip(2) {
        let mixed = state.acc.wrapping_add((idx as u64).wrapping_mul(1_000_003));
        let bucket = (mixed >> 24) % 97;
        *slot = (bucket as f32) * 0.04;
    }
    if step >= 5 {
        logits[EOT as usize] = 5.0;
    }
    Ok(logits)
}

#[test]
fn test_beam_with_state_per_hypothesis_matches_solo_decode_logits() {
    let beam = BeamSearchDecoder::new(3, 8);
    let initial = [SOT, 2];
    let mut recorded: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();

    let _best = beam
        .decode_with_state(
            NonMarkovianState::default(),
            |tokens, state| {
                let logits = non_markovian_step(tokens, state)?;
                recorded.push((tokens.to_vec(), logits.clone()));
                Ok(logits)
            },
            &initial,
            EOT,
        )
        .expect("non-Markovian beam decode");

    let multi_step_count = recorded
        .iter()
        .filter(|(prefix, _)| prefix.len() > initial.len())
        .count();
    assert!(
        multi_step_count >= 4,
        "anti-vacuity: expected >= 4 multi-step hypothesis expansions, got {multi_step_count}"
    );

    for (prefix, beam_logits) in &recorded {
        let mut solo_state = NonMarkovianState::default();
        let solo_logits = non_markovian_step(prefix, &mut solo_state).expect("solo step");
        let beam_bits: Vec<u32> = beam_logits.iter().map(|x| x.to_bits()).collect();
        let solo_bits: Vec<u32> = solo_logits.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            beam_bits, solo_bits,
            "hypothesis {prefix:?} logits differed from solo decode"
        );
    }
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
    cfg.n_text_ctx = 32;
    let mut dec = Decoder::new(&cfg);
    for (i, val) in dec.token_embedding_mut().iter_mut().enumerate() {
        *val = (((i * 17 + 3) % 19) as f32 - 9.0) * 0.05;
    }
    dec.finalize_weights();
    dec
}

#[derive(Clone)]
struct KvDecodeState {
    cache: DecoderKVCache,
    processed: usize,
}

fn forward_incremental_kv(
    decoder: &Decoder,
    encoder_output: &[f32],
    tokens: &[u32],
    state: &mut KvDecodeState,
) -> WhisperResult<Vec<f32>> {
    let mut logits = vec![f32::NEG_INFINITY; VOCAB];
    if tokens.len() <= state.processed {
        return Ok(logits);
    }
    for &tok in &tokens[state.processed..] {
        logits = decoder.forward_one(tok, encoder_output, &mut state.cache)?;
    }
    state.processed = tokens.len();
    Ok(logits)
}

#[test]
fn test_beam_with_state_real_decoder_kv_cache_parity() {
    let decoder = tiny_test_decoder();
    let encoder_output: Vec<f32> = (0..4 * 16)
        .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.04)
        .collect();
    let initial = [SOT, 2];

    let beam = BeamSearchDecoder::new(3, 6);
    let initial_state = KvDecodeState {
        cache: decoder.create_kv_cache(),
        processed: 0,
    };

    let mut recorded: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();
    let best = beam
        .decode_with_state(
            initial_state,
            |tokens, state| {
                let logits = forward_incremental_kv(&decoder, &encoder_output, tokens, state)?;
                recorded.push((tokens.to_vec(), logits.clone()));
                Ok(logits)
            },
            &initial,
            EOT,
        )
        .expect("real Decoder KV-cache beam decode");

    assert!(best.len() > initial.len());
    let expanded_multi = recorded
        .iter()
        .filter(|(prefix, _)| prefix.len() > initial.len())
        .count();
    assert!(
        expanded_multi >= 3,
        "anti-vacuity: expected >= 3 multi-step expansions on real Decoder, got {expanded_multi}"
    );

    for (prefix, beam_logits) in &recorded {
        let mut solo_state = KvDecodeState {
            cache: decoder.create_kv_cache(),
            processed: 0,
        };
        let solo_logits =
            forward_incremental_kv(&decoder, &encoder_output, prefix, &mut solo_state)
                .expect("solo Decoder forward_one");
        let beam_bits: Vec<u32> = beam_logits.iter().map(|x| x.to_bits()).collect();
        let solo_bits: Vec<u32> = solo_logits.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            beam_bits, solo_bits,
            "real Decoder KV cache contaminated for hypothesis {prefix:?}"
        );
    }
}

struct CountingState {
    clones: Arc<AtomicUsize>,
}

impl Clone for CountingState {
    fn clone(&self) -> Self {
        self.clones.fetch_add(1, Ordering::SeqCst);
        Self {
            clones: Arc::clone(&self.clones),
        }
    }
}

#[test]
fn test_beam_with_state_clone_efficiency() {
    // Case A: beam_size=1 never clones state across multiple steps (moved in place).
    let clones_a = Arc::new(AtomicUsize::new(0));
    let greedy = BeamSearchDecoder::new(1, 6);
    let _ = greedy
        .decode_with_state(
            CountingState {
                clones: Arc::clone(&clones_a),
            },
            |tokens, _state| {
                let mut logits = vec![-5.0_f32; VOCAB];
                let next = if tokens.len() >= 5 { EOT } else { 4 };
                logits[next as usize] = 5.0;
                Ok(logits)
            },
            &[SOT],
            EOT,
        )
        .expect("beam_size=1 counting decode");
    assert_eq!(
        clones_a.load(Ordering::SeqCst),
        0,
        "single-child beam must move state with 0 clones"
    );

    // Case B: beam_size=3 splits single root into 3 surviving children at step 0,
    // which must perform exactly 2 clones (not 3 and not 9), then stops at max_tokens=2.
    let clones_b = Arc::new(AtomicUsize::new(0));
    let split = BeamSearchDecoder::new(3, 2);
    let _ = split
        .decode_with_state(
            CountingState {
                clones: Arc::clone(&clones_b),
            },
            |_tokens, _state| {
                let mut logits = vec![-10.0_f32; VOCAB];
                logits[5] = 3.0;
                logits[6] = 2.9;
                logits[7] = 2.8;
                Ok(logits)
            },
            &[SOT],
            EOT,
        )
        .expect("beam_size=3 split decode");
    assert_eq!(
        clones_b.load(Ordering::SeqCst),
        2,
        "3 surviving children from 1 parent must clone exactly k-1=2 times"
    );
}

#[test]
fn test_beam_nbest_with_state_and_error_propagation() {
    let beam = BeamSearchDecoder::new(2, 10);
    let nbest = beam
        .decode_nbest_with_state(
            IncrementalStandInState::default(),
            second_best_prefix_step,
            &[SOT],
            EOT,
            2,
        )
        .expect("nbest stateful decode");
    assert_eq!(nbest.len(), 2);
    assert_eq!(nbest[0], vec![SOT, 20, 21, EOT]);
    assert_eq!(nbest[1], vec![SOT, 10, 11, EOT]);

    let err = beam
        .decode_with_state(
            IncrementalStandInState::default(),
            |_tokens, _state| Err(WhisperError::Inference("boom".into())),
            &[SOT],
            EOT,
        )
        .expect_err("step_fn error must propagate");
    assert!(err.to_string().contains("boom"));
}

#[test]
fn test_beam_outcome_avg_logprob_unscaled_and_temperature_invariant() {
    let initial = [SOT];
    let beam_unscaled = BeamSearchDecoder::new(2, 10);
    let outcome_t0 = beam_unscaled
        .decode_with_state_outcome(
            IncrementalStandInState::default(),
            second_best_prefix_step,
            &initial,
            EOT,
        )
        .expect("beam_size=2 outcome at temperature=0");
    assert_eq!(outcome_t0.tokens, vec![SOT, 20, 21, EOT]);

    // Recompute exact expected unscaled avg_logprob along the winning path [SOT] -> 20 -> 21 -> EOT.
    let mut manual_sum = 0.0_f32;
    let mut state = IncrementalStandInState::default();
    for (prefix, chosen) in [
        (&[SOT][..], 20_u32),
        (&[SOT, 20][..], 21_u32),
        (&[SOT, 20, 21][..], EOT),
    ] {
        let logits = second_best_prefix_step(prefix, &mut state).expect("manual step");
        let lps = beam_unscaled.log_softmax(&logits);
        manual_sum += lps[chosen as usize];
    }
    let expected_avg = manual_sum / 3.0;
    let actual_avg = outcome_t0
        .avg_logprob
        .expect("winning beam with 3 generated tokens must have avg_logprob");
    assert!(
        (actual_avg - expected_avg).abs() < 1e-5,
        "avg_logprob mismatch: actual={actual_avg} expected={expected_avg}"
    );
    assert!(
        (outcome_t0.score - manual_sum).abs() < 1e-5,
        "at temperature=0, score must equal unscaled logprob sum"
    );

    // With temperature > 0, search score is temperature-scaled, while avg_logprob
    // remains the unscaled mean log probability of the winning hypothesis.
    let beam_temp = BeamSearchDecoder::new(2, 10).with_temperature(0.5);
    let outcome_t = beam_temp
        .decode_with_state_outcome(
            IncrementalStandInState::default(),
            second_best_prefix_step,
            &initial,
            EOT,
        )
        .expect("beam_size=2 outcome at temperature=0.5");
    assert_eq!(outcome_t.tokens, vec![SOT, 20, 21, EOT]);
    let actual_avg_t = outcome_t
        .avg_logprob
        .expect("temperature-scaled beam must still report unscaled avg_logprob");
    assert!(
        (actual_avg_t - expected_avg).abs() < 1e-5,
        "temperature-scaled avg_logprob must match unscaled mean: actual={actual_avg_t} expected={expected_avg}"
    );
    assert!(
        (outcome_t.score - outcome_t0.score).abs() > 1e-3,
        "anti-vacuity: temperature=0.5 should change temperature-scaled search score"
    );
}

#[test]
fn test_beam_outcome_avg_logprob_none_when_no_tokens_generated() {
    let beam = BeamSearchDecoder::new(2, 1);
    let outcome = beam
        .decode_with_state_outcome(
            IncrementalStandInState::default(),
            second_best_prefix_step,
            &[SOT],
            EOT,
        )
        .expect("zero-generation beam decode");
    assert_eq!(outcome.tokens, vec![SOT]);
    assert_eq!(outcome.avg_logprob, None);
}
