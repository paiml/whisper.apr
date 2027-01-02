//! Lossless Script-as-Draft speculative verification (`W2X-14`, `WAPR-2X-001 I-17`, `#243`).
//!
//! Accepts any arbitrary draft token sequence (such as a prepared script read
//! aloud) and verifies chunks of draft tokens against the decoder's own greedy
//! argmax predictions:
//! - A draft token is kept **only** when the decoder's greedy argmax equals that
//!   draft token.
//! - At the first mismatch, the decoder emits its own greedy token, rolls back
//!   speculative KV state, and realigns the draft cursor so slips of the tongue,
//!   insertions, deletions, and substitutions stay faithful to plain greedy decoding.
//! - With an empty draft, output is bit-identical to plain greedy decoding.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::error::{WhisperError, WhisperResult};
use crate::model::{Decoder, DecoderKVCache};

/// Configuration for [`ScriptDraftDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScriptDraftConfig {
    /// Maximum total sequence length (including `initial_tokens`).
    pub max_tokens: usize,
    /// Number of draft tokens proposed per verification chunk (clamped to `>= 1`).
    pub chunk_size: usize,
    /// Forward search window in `draft_tokens` when realigning after a mismatch.
    pub realign_window: usize,
    /// Bounded lookback in `draft_tokens` when realigning after an insertion.
    pub realign_lookback: usize,
}

impl Default for ScriptDraftConfig {
    fn default() -> Self {
        Self {
            max_tokens: 448,
            chunk_size: 8,
            realign_window: 16,
            realign_lookback: 2,
        }
    }
}

impl ScriptDraftConfig {
    /// Create a configuration with the given `max_tokens` limit and default chunking.
    #[must_use]
    pub const fn new(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            chunk_size: 8,
            realign_window: 16,
            realign_lookback: 2,
        }
    }

    /// Set the draft verification chunk size (clamped to at least 1).
    #[must_use]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = if chunk_size == 0 { 1 } else { chunk_size };
        self
    }

    /// Set the forward realignment window after a mismatch.
    #[must_use]
    pub const fn with_realign_window(mut self, realign_window: usize) -> Self {
        self.realign_window = realign_window;
        self
    }

    /// Set the bounded lookback window for insertion realignment.
    #[must_use]
    pub const fn with_realign_lookback(mut self, realign_lookback: usize) -> Self {
        self.realign_lookback = realign_lookback;
        self
    }
}

/// Telemetry collected during a [`ScriptDraftDecoder`] run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScriptDraftStats {
    /// Number of verification calls made (chunked + plain greedy fallback).
    pub chunks_verified: usize,
    /// Number of plain greedy steps run when draft was empty or exhausted.
    pub greedy_fallback_steps: usize,
    /// Total draft tokens proposed across all chunks.
    pub draft_tokens_proposed: usize,
    /// Total draft tokens accepted because greedy argmax matched.
    pub draft_tokens_accepted: usize,
    /// Total draft mismatches where the decoder's own greedy token was emitted.
    pub draft_tokens_rejected: usize,
    /// Bonus greedy tokens emitted immediately after a fully accepted draft chunk.
    pub bonus_tokens: usize,
    /// Number of cursor realignments triggered by a mismatch or bonus divergence.
    pub realignments: usize,
}

impl ScriptDraftStats {
    /// Fraction of proposed draft tokens accepted (`0.0` if none were proposed).
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_tokens_proposed == 0 {
            0.0
        } else {
            self.draft_tokens_accepted as f64 / self.draft_tokens_proposed as f64
        }
    }
}

/// Output of [`ScriptDraftDecoder::decode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptDraftResult {
    /// Full decoded token sequence (including `initial_tokens`).
    pub tokens: Vec<u32>,
    /// Verification and acceptance telemetry.
    pub stats: ScriptDraftStats,
}

/// Outcome of verifying a single proposed draft chunk.
enum ChunkOutcome {
    /// Hit `eot_token` or `max_tokens` — decoding is complete.
    Finished,
    /// Diverged at a draft position; decoder's greedy token was emitted and cursor realigned.
    Diverged,
    /// All proposed draft tokens matched; bonus row `rows[chunk.len()]` may be emitted.
    AllAccepted,
}

fn find_pair_in_range(draft: &[u32], start: usize, end: usize, pair: [u32; 2]) -> Option<usize> {
    if end <= start + 1 {
        return None;
    }
    let last_start = end - 1;
    (start..last_start).find(|&pos| draft[pos] == pair[0] && draft[pos + 1] == pair[1])
}

fn find_token_in_range(draft: &[u32], start: usize, end: usize, token: u32) -> Option<usize> {
    (start..end).find(|&pos| draft[pos] == token)
}

fn search_pair_preferred(
    draft: &[u32],
    cursor: usize,
    back_start: usize,
    fwd_end: usize,
    pair: [u32; 2],
) -> Option<usize> {
    find_pair_in_range(draft, cursor, fwd_end, pair)
        .or_else(|| find_pair_in_range(draft, back_start, cursor.min(fwd_end), pair))
        .map(|pos| (pos + 2).min(draft.len()))
}

fn search_token_preferred(
    draft: &[u32],
    cursor: usize,
    back_start: usize,
    fwd_end: usize,
    token: u32,
) -> Option<usize> {
    find_token_in_range(draft, cursor, fwd_end, token)
        .or_else(|| find_token_in_range(draft, back_start, cursor.min(fwd_end), token))
        .map(|pos| (pos + 1).min(draft.len()))
}

/// Lossless speculative verifier for arbitrary draft token sequences (`W2X-14`, `I-17`).
#[derive(Debug, Clone, Copy)]
pub struct ScriptDraftDecoder {
    config: ScriptDraftConfig,
}

/// Mutable state carried across rounds of [`ScriptDraftDecoder::decode`].
struct DecodeState<'a> {
    draft_tokens: &'a [u32],
    eot_token: u32,
    tokens: Vec<u32>,
    cursor: usize,
    stats: ScriptDraftStats,
}

impl ScriptDraftDecoder {
    /// Create a new script-as-draft verifier.
    #[must_use]
    pub const fn new(config: ScriptDraftConfig) -> Self {
        Self { config }
    }

    /// Return the active configuration.
    #[must_use]
    pub const fn config(&self) -> ScriptDraftConfig {
        self.config
    }

    /// Deterministic greedy argmax matching `GreedyDecoder` tie-breaking exactly.
    #[must_use]
    pub fn argmax(logits: &[f32]) -> u32 {
        let mut max_idx = 0usize;
        let mut max_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > max_val {
                max_val = val;
                max_idx = idx;
            }
        }
        max_idx as u32
    }

    /// Realign `cursor` within `draft_tokens` after emitting `emitted` tokens.
    ///
    /// Prefers a 2-token suffix match in `[cursor .. cursor + window)` (then
    /// bounded lookback `[cursor - lookback .. cursor)` for insertions), falls
    /// back to a 1-token match, and otherwise advances `cursor` by 1 to recover
    /// cleanly from 1-to-1 substitutions.
    #[must_use]
    pub fn realign_cursor(
        draft_tokens: &[u32],
        cursor: usize,
        emitted: &[u32],
        window: usize,
        lookback: usize,
    ) -> usize {
        if draft_tokens.is_empty() || cursor >= draft_tokens.len() {
            return draft_tokens.len();
        }
        let fwd_end = cursor.saturating_add(window).min(draft_tokens.len());
        let back_start = cursor.saturating_sub(lookback);
        let pair_hit = emitted.len().checked_sub(2).and_then(|i| {
            let pair = [emitted[i], emitted[i + 1]];
            search_pair_preferred(draft_tokens, cursor, back_start, fwd_end, pair)
        });
        let single_hit = emitted.last().and_then(|&last| {
            search_token_preferred(draft_tokens, cursor, back_start, fwd_end, last)
        });

        pair_hit
            .or(single_hit)
            .unwrap_or_else(|| cursor.saturating_add(1).min(draft_tokens.len()))
    }

    fn verify_single_draft_token(
        &self,
        draft_tok: u32,
        logits: &[f32],
        state: &mut DecodeState<'_>,
    ) -> Option<ChunkOutcome> {
        let greedy_tok = Self::argmax(logits);
        if greedy_tok == state.eot_token {
            state.tokens.push(state.eot_token);
            return Some(ChunkOutcome::Finished);
        }
        if greedy_tok != draft_tok {
            state.tokens.push(greedy_tok);
            state.stats.draft_tokens_rejected += 1;
            state.cursor = Self::realign_cursor(
                state.draft_tokens,
                state.cursor,
                &state.tokens,
                self.config.realign_window,
                self.config.realign_lookback,
            );
            state.stats.realignments += 1;
            return Some(ChunkOutcome::Diverged);
        }
        state.tokens.push(greedy_tok);
        state.cursor += 1;
        state.stats.draft_tokens_accepted += 1;
        (state.tokens.len() >= self.config.max_tokens).then_some(ChunkOutcome::Finished)
    }

    fn verify_draft_chunk(
        &self,
        chunk: &[u32],
        rows: &[Vec<f32>],
        state: &mut DecodeState<'_>,
    ) -> ChunkOutcome {
        for (i, &draft_tok) in chunk.iter().enumerate() {
            if let Some(outcome) = self.verify_single_draft_token(draft_tok, &rows[i], state) {
                return outcome;
            }
        }
        ChunkOutcome::AllAccepted
    }

    fn emit_bonus_or_greedy(
        &self,
        bonus_logits: &[f32],
        chunk_empty: bool,
        state: &mut DecodeState<'_>,
    ) -> bool {
        let next_tok = Self::argmax(bonus_logits);
        state.tokens.push(next_tok);
        if chunk_empty {
            state.stats.greedy_fallback_steps += 1;
        } else {
            state.stats.bonus_tokens += 1;
        }
        if next_tok == state.eot_token || state.tokens.len() >= self.config.max_tokens {
            return true;
        }
        if state.cursor < state.draft_tokens.len() {
            if state.draft_tokens[state.cursor] == next_tok {
                state.cursor += 1;
            } else {
                state.cursor = Self::realign_cursor(
                    state.draft_tokens,
                    state.cursor,
                    &state.tokens,
                    self.config.realign_window,
                    self.config.realign_lookback,
                );
                state.stats.realignments += 1;
            }
        }
        false
    }

    fn decode_one_round<F>(
        &self,
        verify_chunk_fn: &mut F,
        state: &mut DecodeState<'_>,
    ) -> WhisperResult<bool>
    where
        F: FnMut(&[u32], &[u32]) -> WhisperResult<Vec<Vec<f32>>>,
    {
        let remaining_budget = self.config.max_tokens - state.tokens.len();
        let draft_remaining = state.draft_tokens.len().saturating_sub(state.cursor);
        let chunk_len = self
            .config
            .chunk_size
            .max(1)
            .min(remaining_budget)
            .min(draft_remaining);
        let chunk = &state.draft_tokens[state.cursor..state.cursor + chunk_len];

        let rows = verify_chunk_fn(&state.tokens, chunk)?;
        if rows.len() <= chunk.len() {
            return Err(WhisperError::Model(format!(
                "script-as-draft verifier returned {} logit rows for chunk of length {} (need >= {})",
                rows.len(),
                chunk.len(),
                chunk.len() + 1
            )));
        }

        state.stats.chunks_verified += 1;
        state.stats.draft_tokens_proposed += chunk.len();

        match self.verify_draft_chunk(chunk, &rows, state) {
            ChunkOutcome::Finished => Ok(true),
            ChunkOutcome::Diverged => Ok(false),
            ChunkOutcome::AllAccepted if state.tokens.len() >= self.config.max_tokens => Ok(true),
            ChunkOutcome::AllAccepted => {
                Ok(self.emit_bonus_or_greedy(&rows[chunk.len()], chunk.is_empty(), state))
            }
        }
    }

    /// Run lossless script-as-draft verification using a chunk logits closure.
    ///
    /// `verify_chunk_fn(accepted_prefix, chunk)` must return at least
    /// `chunk.len() + 1` logit rows, where `rows[i]` is the next-token logit
    /// vector after `accepted_prefix ++ chunk[..i]`.
    ///
    /// # Errors
    /// Returns [`WhisperError::Model`] if `initial_tokens` is empty, if
    /// `verify_chunk_fn` fails, or if `verify_chunk_fn` returns fewer than
    /// `chunk.len() + 1` logit rows.
    pub fn decode<F>(
        &self,
        mut verify_chunk_fn: F,
        initial_tokens: &[u32],
        draft_tokens: &[u32],
        eot_token: u32,
    ) -> WhisperResult<ScriptDraftResult>
    where
        F: FnMut(&[u32], &[u32]) -> WhisperResult<Vec<Vec<f32>>>,
    {
        if initial_tokens.is_empty() {
            return Err(WhisperError::Model(
                "script-as-draft requires at least one initial token".into(),
            ));
        }

        let mut state = DecodeState {
            draft_tokens,
            eot_token,
            tokens: initial_tokens.to_vec(),
            cursor: 0,
            stats: ScriptDraftStats::default(),
        };

        while state.tokens.len() < self.config.max_tokens {
            if self.decode_one_round(&mut verify_chunk_fn, &mut state)? {
                break;
            }
        }

        Ok(ScriptDraftResult {
            tokens: state.tokens,
            stats: state.stats,
        })
    }

    /// Run lossless script-as-draft verification directly against a [`Decoder`]
    /// using [`DecoderKVCache::truncate`] so accepted prefix KV states and
    /// cross-attention are preserved across chunk rollbacks.
    ///
    /// # Errors
    /// Returns [`WhisperError::Model`] if `initial_tokens` is empty or any
    /// decoder forward step fails.
    pub fn decode_with_decoder<P>(
        &self,
        decoder: &Decoder,
        encoder_output: &[f32],
        initial_tokens: &[u32],
        draft_tokens: &[u32],
        eot_token: u32,
        mut process_logits: P,
    ) -> WhisperResult<ScriptDraftResult>
    where
        P: FnMut(&[u32], &mut [f32]),
    {
        if initial_tokens.is_empty() {
            return Err(WhisperError::Model(
                "script-as-draft requires at least one initial token".into(),
            ));
        }

        let mut cache = decoder.create_kv_cache();
        let mut scratch_prefix = Vec::with_capacity(self.config.max_tokens);

        self.decode(
            |accepted_prefix, chunk| {
                verify_chunk_with_kv_cache(
                    decoder,
                    encoder_output,
                    &mut cache,
                    &mut scratch_prefix,
                    accepted_prefix,
                    chunk,
                    &mut process_logits,
                )
            },
            initial_tokens,
            draft_tokens,
            eot_token,
        )
    }
}

fn verify_chunk_with_kv_cache<P>(
    decoder: &Decoder,
    encoder_output: &[f32],
    cache: &mut DecoderKVCache,
    scratch_prefix: &mut Vec<u32>,
    accepted_prefix: &[u32],
    chunk: &[u32],
    process_logits: &mut P,
) -> WhisperResult<Vec<Vec<f32>>>
where
    P: FnMut(&[u32], &mut [f32]),
{
    let target_cached = accepted_prefix.len() - 1;
    cache.truncate(target_cached);
    while cache.seq_len() < target_cached {
        let tok = accepted_prefix[cache.seq_len()];
        let _ = decoder.forward_one(tok, encoder_output, cache)?;
    }

    scratch_prefix.clear();
    scratch_prefix.extend_from_slice(accepted_prefix);

    let mut rows = Vec::with_capacity(chunk.len() + 1);
    let last_accepted = accepted_prefix[target_cached];
    let mut first_logits = decoder.forward_one(last_accepted, encoder_output, cache)?;
    process_logits(scratch_prefix, &mut first_logits);
    rows.push(first_logits);

    for &draft_tok in chunk {
        let mut logits = decoder.forward_one(draft_tok, encoder_output, cache)?;
        scratch_prefix.push(draft_tok);
        process_logits(scratch_prefix, &mut logits);
        rows.push(logits);
    }

    Ok(rows)
}

#[cfg(test)]
#[path = "script_draft_tests.rs"]
mod tests;
