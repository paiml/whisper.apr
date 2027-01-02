//! Beam search decoding
//!
//! Higher quality decoding with configurable beam width.
//!
//! # Algorithm
//!
//! Beam search maintains K (beam_size) candidates at each step,
//! expanding each with top-K next tokens and keeping the best K overall.
//! This explores more of the search space than greedy decoding.
//!
//! # Example
//!
//! ```rust,ignore
//! use whisper_apr::inference::BeamSearchDecoder;
//!
//! let decoder = BeamSearchDecoder::new(5, 448);
//! let tokens = decoder.decode(&logits_fn, &initial_tokens);
//! ```

use crate::error::WhisperResult;

#[cfg(test)]
mod state_tests;
#[cfg(test)]
mod tests;

/// A hypothesis paired with its independent per-beam decoder state.
struct StatefulHypothesis<S> {
    hyp: Hypothesis,
    /// Cumulative unscaled log probability across generated tokens (matches `StatsRecorder`).
    unscaled_logprob_sum: f32,
    state: S,
}

/// Candidate hypothesis referencing its parent beam index before state cloning.
struct PendingCandidate {
    hyp: Hypothesis,
    unscaled_logprob_sum: f32,
    parent_idx: usize,
}

/// Completed hypothesis paired with its cumulative unscaled log probability.
struct ScoredHypothesis {
    hyp: Hypothesis,
    unscaled_logprob_sum: f32,
}

/// Winning hypothesis tokens and log-probability statistics from beam search.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamSearchOutcome {
    /// Winning token sequence (including `initial_tokens`).
    pub tokens: Vec<u32>,
    /// Cumulative search score of the winning hypothesis (temperature-scaled if `temperature > 0`).
    pub score: f32,
    /// Mean unscaled log probability across generated tokens (`tokens[initial_tokens.len()..]`),
    /// or `None` when no tokens were generated or the sum is non-finite.
    pub avg_logprob: Option<f32>,
}

/// A single hypothesis in beam search
#[derive(Debug, Clone)]
pub struct Hypothesis {
    /// Token sequence
    pub tokens: Vec<u32>,
    /// Log probability score
    pub score: f32,
    /// Whether this hypothesis is complete (ended with EOT)
    pub is_complete: bool,
}

impl Hypothesis {
    /// Create new hypothesis
    fn new(tokens: Vec<u32>, score: f32) -> Self {
        Self {
            tokens,
            score,
            is_complete: false,
        }
    }

    /// Length-normalized score for comparison
    fn normalized_score(&self, length_penalty: f32) -> f32 {
        // Score normalized by sequence length to avoid bias toward shorter sequences
        let len = self.tokens.len() as f32;
        self.score / len.powf(length_penalty)
    }
}

/// Beam search decoder for token generation
///
/// Explores multiple hypotheses in parallel for better results.
#[derive(Debug, Clone)]
pub struct BeamSearchDecoder {
    /// Number of beams
    beam_size: usize,
    /// Maximum tokens to generate
    max_tokens: usize,
    /// Temperature for logit scaling
    temperature: f32,
    /// Patience factor for early stopping
    patience: f32,
    /// Length penalty (alpha in length normalization)
    length_penalty: f32,
}

impl BeamSearchDecoder {
    /// Create a new beam search decoder
    ///
    /// # Arguments
    /// * `beam_size` - Number of beams (default: 5)
    /// * `max_tokens` - Maximum tokens to generate
    #[must_use]
    pub const fn new(beam_size: usize, max_tokens: usize) -> Self {
        Self {
            beam_size,
            max_tokens,
            temperature: 0.0,
            patience: 1.0,
            length_penalty: 1.0,
        }
    }

    /// Set temperature
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set patience factor for early stopping
    #[must_use]
    pub const fn with_patience(mut self, patience: f32) -> Self {
        self.patience = patience;
        self
    }

    /// Set length penalty (higher values favor longer sequences)
    #[must_use]
    pub const fn with_length_penalty(mut self, length_penalty: f32) -> Self {
        self.length_penalty = length_penalty;
        self
    }

    /// Get beam size
    #[must_use]
    pub const fn beam_size(&self) -> usize {
        self.beam_size
    }

    /// Get maximum tokens
    #[must_use]
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Get temperature
    #[must_use]
    pub const fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Get patience factor
    #[must_use]
    pub const fn patience(&self) -> f32 {
        self.patience
    }

    /// Get length penalty
    #[must_use]
    pub const fn length_penalty(&self) -> f32 {
        self.length_penalty
    }

    /// Run beam search decoding
    ///
    /// # Arguments
    /// * `logits_fn` - Function that takes tokens and returns logits
    /// * `initial_tokens` - Initial tokens (e.g., [SOT, language, task])
    /// * `eot_token` - End-of-transcription token ID (model-specific)
    ///
    /// # Returns
    /// Best token sequence found
    ///
    /// # Errors
    /// Returns an error if `logits_fn` fails or no valid hypothesis is produced.
    pub fn decode<F>(
        &self,
        mut logits_fn: F,
        initial_tokens: &[u32],
        eot_token: u32,
    ) -> WhisperResult<Vec<u32>>
    where
        F: FnMut(&[u32]) -> WhisperResult<Vec<f32>>,
    {
        self.decode_with_state(
            (),
            |tokens, ()| logits_fn(tokens),
            initial_tokens,
            eot_token,
        )
    }

    /// Run beam search decoding with independent per-hypothesis decoder state.
    ///
    /// Each active beam owns its own `S` instance (for example, a decoder KV
    /// cache and processed-token cursor). State is mutated in place for that
    /// hypothesis during expansion and cloned only when multiple surviving
    /// children branch from the same parent; pruned hypotheses never clone.
    ///
    /// # Arguments
    /// * `initial_state` - Initial decoder state shared as the root of the search
    /// * `step_fn` - Function that advances one hypothesis's state and returns next-token logits
    /// * `initial_tokens` - Initial tokens (e.g., `[SOT, language, task]`)
    /// * `eot_token` - End-of-transcription token ID (model-specific)
    ///
    /// # Returns
    /// Best token sequence found
    ///
    /// # Errors
    /// Returns an error if `step_fn` fails or no valid hypothesis is produced.
    pub fn decode_with_state<S, F>(
        &self,
        initial_state: S,
        step_fn: F,
        initial_tokens: &[u32],
        eot_token: u32,
    ) -> WhisperResult<Vec<u32>>
    where
        S: Clone,
        F: FnMut(&[u32], &mut S) -> WhisperResult<Vec<f32>>,
    {
        self.decode_with_state_outcome(initial_state, step_fn, initial_tokens, eot_token)
            .map(|outcome| outcome.tokens)
    }

    /// Run beam search decoding with independent per-hypothesis decoder state and
    /// return the winning hypothesis together with its mean unscaled log probability.
    ///
    /// # Errors
    /// Returns an error if `step_fn` fails or no valid hypothesis is produced.
    pub fn decode_with_state_outcome<S, F>(
        &self,
        initial_state: S,
        step_fn: F,
        initial_tokens: &[u32],
        eot_token: u32,
    ) -> WhisperResult<BeamSearchOutcome>
    where
        S: Clone,
        F: FnMut(&[u32], &mut S) -> WhisperResult<Vec<f32>>,
    {
        let completed = self.run_stateful_search_scored(
            initial_state,
            step_fn,
            initial_tokens,
            eot_token,
            true,
        )?;
        let best = completed
            .into_iter()
            .next()
            .ok_or_else(|| crate::error::WhisperError::Inference("no valid hypothesis".into()))?;
        let generated = best.hyp.tokens.len().saturating_sub(initial_tokens.len());
        let avg_logprob = (generated > 0 && best.unscaled_logprob_sum.is_finite())
            .then(|| best.unscaled_logprob_sum / generated as f32);
        Ok(BeamSearchOutcome {
            tokens: best.hyp.tokens,
            score: best.hyp.score,
            avg_logprob,
        })
    }

    /// Sort scored hypotheses descending by length-normalized score.
    fn sort_scored_hypotheses(&self, hypotheses: &mut [ScoredHypothesis]) {
        hypotheses.sort_by(|a, b| {
            b.hyp
                .normalized_score(self.length_penalty)
                .partial_cmp(&a.hyp.normalized_score(self.length_penalty))
                .unwrap_or(core::cmp::Ordering::Equal)
        });
    }

    /// Sort pending candidates descending by length-normalized score and keep top `beam_size`.
    fn prune_candidates(&self, candidates: &mut Vec<PendingCandidate>) {
        candidates.sort_by(|a, b| {
            b.hyp
                .normalized_score(self.length_penalty)
                .partial_cmp(&a.hyp.normalized_score(self.length_penalty))
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        candidates.truncate(self.beam_size);
    }

    /// Run stateful beam search and return all completed hypotheses with unscaled logprob sums,
    /// sorted best-first.
    fn run_stateful_search_scored<S, F>(
        &self,
        initial_state: S,
        mut step_fn: F,
        initial_tokens: &[u32],
        eot_token: u32,
        early_stop: bool,
    ) -> WhisperResult<Vec<ScoredHypothesis>>
    where
        S: Clone,
        F: FnMut(&[u32], &mut S) -> WhisperResult<Vec<f32>>,
    {
        let mut hypotheses = vec![StatefulHypothesis {
            hyp: Hypothesis::new(initial_tokens.to_vec(), 0.0),
            unscaled_logprob_sum: 0.0,
            state: initial_state,
        }];
        let mut completed: Vec<ScoredHypothesis> = Vec::new();

        while hypotheses
            .iter()
            .map(|h| h.hyp.tokens.len())
            .min()
            .unwrap_or(self.max_tokens)
            < self.max_tokens
        {
            let mut all_candidates = self.expand_stateful_step(
                &mut hypotheses,
                &mut step_fn,
                eot_token,
                &mut completed,
            )?;
            self.prune_candidates(&mut all_candidates);
            hypotheses = Self::materialize_next_beams(hypotheses, all_candidates);

            if hypotheses.is_empty()
                || (early_stop && self.should_stop_early_stateful(&completed, &hypotheses))
            {
                break;
            }
        }

        completed.extend(
            hypotheses
                .into_iter()
                .filter(|entry| !entry.hyp.is_complete)
                .map(|entry| ScoredHypothesis {
                    hyp: entry.hyp,
                    unscaled_logprob_sum: entry.unscaled_logprob_sum,
                }),
        );
        self.sort_scored_hypotheses(&mut completed);
        Ok(completed)
    }

    /// Expand every active hypothesis by one step using its own mutable state.
    fn expand_stateful_step<S, F>(
        &self,
        hypotheses: &mut [StatefulHypothesis<S>],
        step_fn: &mut F,
        eot_token: u32,
        completed: &mut Vec<ScoredHypothesis>,
    ) -> WhisperResult<Vec<PendingCandidate>>
    where
        F: FnMut(&[u32], &mut S) -> WhisperResult<Vec<f32>>,
    {
        let mut all_candidates = Vec::new();
        for (parent_idx, entry) in hypotheses.iter_mut().enumerate() {
            if entry.hyp.is_complete || entry.hyp.tokens.len() >= self.max_tokens {
                continue;
            }

            let logits = step_fn(&entry.hyp.tokens, &mut entry.state)?;
            let log_probs = self.log_softmax(&logits);
            let unscaled_log_probs =
                (self.temperature > 0.0).then(|| Self::log_softmax_unscaled(&logits));
            let top_k = Self::top_k_indices(&log_probs, self.beam_size);

            for (token, log_prob) in top_k {
                let mut new_tokens = entry.hyp.tokens.clone();
                new_tokens.push(token);
                let mut new_hyp = Hypothesis::new(new_tokens, entry.hyp.score + log_prob);
                let unscaled_lp = unscaled_log_probs
                    .as_ref()
                    .and_then(|u| u.get(token as usize).copied())
                    .unwrap_or(log_prob);
                let next_unscaled = entry.unscaled_logprob_sum + unscaled_lp;

                if token == eot_token {
                    new_hyp.is_complete = true;
                    completed.push(ScoredHypothesis {
                        hyp: new_hyp,
                        unscaled_logprob_sum: next_unscaled,
                    });
                } else {
                    all_candidates.push(PendingCandidate {
                        hyp: new_hyp,
                        unscaled_logprob_sum: next_unscaled,
                        parent_idx,
                    });
                }
            }
        }
        Ok(all_candidates)
    }

    /// Pair surviving candidates with their parent states, moving on last use
    /// and cloning only when multiple surviving children share a parent.
    fn materialize_next_beams<S: Clone>(
        hypotheses: Vec<StatefulHypothesis<S>>,
        candidates: Vec<PendingCandidate>,
    ) -> Vec<StatefulHypothesis<S>> {
        let mut uses = vec![0usize; hypotheses.len()];
        for cand in &candidates {
            uses[cand.parent_idx] += 1;
        }
        let mut states: Vec<Option<S>> = hypotheses.into_iter().map(|h| Some(h.state)).collect();
        let mut next = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let idx = cand.parent_idx;
            uses[idx] -= 1;
            let state = if uses[idx] == 0 {
                states[idx].take()
            } else {
                states[idx].clone()
            };
            if let Some(state) = state {
                next.push(StatefulHypothesis {
                    hyp: cand.hyp,
                    unscaled_logprob_sum: cand.unscaled_logprob_sum,
                    state,
                });
            }
        }
        next
    }

    /// Early-stopping check over stateful active hypotheses.
    fn should_stop_early_stateful<S>(
        &self,
        completed: &[ScoredHypothesis],
        candidates: &[StatefulHypothesis<S>],
    ) -> bool {
        if completed.is_empty() || candidates.is_empty() {
            return false;
        }

        let best_completed = completed
            .iter()
            .map(|h| h.hyp.normalized_score(self.length_penalty))
            .fold(f32::NEG_INFINITY, f32::max);

        let worst_candidate = candidates
            .iter()
            .map(|entry| entry.hyp.normalized_score(self.length_penalty))
            .fold(f32::INFINITY, f32::min);

        best_completed > worst_candidate * self.patience
    }

    /// Compute unscaled log softmax of logits.
    fn log_softmax_unscaled(logits: &[f32]) -> Vec<f32> {
        let max_val = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        // Degenerate case: all logits are -inf or NaN (e.g., all tokens suppressed)
        // Return uniform distribution to avoid NaN propagation
        if !max_val.is_finite() {
            let uniform = -(logits.len() as f32).ln();
            return vec![uniform; logits.len()];
        }

        let log_sum_exp = logits
            .iter()
            .map(|&x| (x - max_val).exp())
            .sum::<f32>()
            .ln()
            + max_val;

        let log_probs: Vec<f32> = logits.iter().map(|&x| x - log_sum_exp).collect();

        debug_assert_eq!(
            log_probs.len(),
            logits.len(),
            "log_softmax output must match input length"
        );
        debug_assert!(
            log_probs.iter().all(|x| !x.is_nan() && *x != f32::INFINITY),
            "log probabilities must not be NaN or +inf"
        );

        log_probs
    }

    /// Compute log softmax of logits
    ///
    /// Numerically stable: handles degenerate cases where all logits are
    /// suppressed to `-inf` (e.g., after token suppression) by returning
    /// uniform log-probabilities.
    pub(crate) fn log_softmax(&self, logits: &[f32]) -> Vec<f32> {
        if self.temperature > 0.0 {
            let scaled: Vec<f32> = logits.iter().map(|&x| x / self.temperature).collect();
            Self::log_softmax_unscaled(&scaled)
        } else {
            Self::log_softmax_unscaled(logits)
        }
    }

    /// Get top K indices by value
    pub(crate) fn top_k_indices(values: &[f32], k: usize) -> Vec<(u32, f32)> {
        // Create index-value pairs
        let mut indexed: Vec<(usize, f32)> =
            values.iter().enumerate().map(|(i, &v)| (i, v)).collect();

        // Partial sort to get top K
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        indexed
            .into_iter()
            .take(k)
            .map(|(i, v)| (i as u32, v))
            .collect()
    }

    /// Check if we should stop early based on patience
    #[cfg(test)]
    pub(crate) fn should_stop_early(
        &self,
        completed: &[Hypothesis],
        candidates: &[Hypothesis],
    ) -> bool {
        if completed.is_empty() || candidates.is_empty() {
            return false;
        }

        // Get best completed score
        let best_completed = completed
            .iter()
            .map(|h| h.normalized_score(self.length_penalty))
            .fold(f32::NEG_INFINITY, f32::max);

        // Get worst candidate score (upper bound on what we could achieve)
        let worst_candidate = candidates
            .iter()
            .map(|h| h.normalized_score(self.length_penalty))
            .fold(f32::INFINITY, f32::min);

        // Stop if best completed is better than worst candidate by patience factor
        best_completed > worst_candidate * self.patience
    }

    /// Get N-best hypotheses from beam search
    ///
    /// # Errors
    /// Returns an error if `logits_fn` fails.
    pub fn decode_nbest<F>(
        &self,
        mut logits_fn: F,
        initial_tokens: &[u32],
        eot_token: u32,
        n: usize,
    ) -> WhisperResult<Vec<Vec<u32>>>
    where
        F: FnMut(&[u32]) -> WhisperResult<Vec<f32>>,
    {
        self.decode_nbest_with_state(
            (),
            |tokens, ()| logits_fn(tokens),
            initial_tokens,
            eot_token,
            n,
        )
    }

    /// Get N-best hypotheses from beam search with independent per-hypothesis state.
    ///
    /// # Arguments
    /// * `initial_state` - Initial decoder state shared as the root of the search
    /// * `step_fn` - Function that advances one hypothesis's state and returns next-token logits
    /// * `initial_tokens` - Initial tokens (e.g., `[SOT, language, task]`)
    /// * `eot_token` - End-of-transcription token ID (model-specific)
    /// * `n` - Maximum number of top hypotheses to return
    ///
    /// # Returns
    /// Up to `n` highest-scoring token sequences ordered best-first.
    ///
    /// # Errors
    /// Returns an error if `step_fn` fails.
    pub fn decode_nbest_with_state<S, F>(
        &self,
        initial_state: S,
        step_fn: F,
        initial_tokens: &[u32],
        eot_token: u32,
        n: usize,
    ) -> WhisperResult<Vec<Vec<u32>>>
    where
        S: Clone,
        F: FnMut(&[u32], &mut S) -> WhisperResult<Vec<f32>>,
    {
        let completed = self.run_stateful_search_scored(
            initial_state,
            step_fn,
            initial_tokens,
            eot_token,
            false,
        )?;
        Ok(completed
            .into_iter()
            .take(n)
            .map(|s| s.hyp.tokens)
            .collect())
    }
}

impl Default for BeamSearchDecoder {
    fn default() -> Self {
        Self::new(5, 448)
    }
}
