//! Per-hypothesis prefix KV cache for incremental beam search (#197).
//!
//! Stores `(token_prefix, cache)` entries for the active beam step and the
//! immediately preceding step so each hypothesis clones only its own parent
//! prefix cache and feeds only newly appended token(s), while bounding memory
//! to at most two decode steps.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Per-hypothesis prefix KV cache for incremental beam search (#197).
#[derive(Debug, Clone)]
pub struct PrefixKvCache<C> {
    entries: Vec<(Vec<u32>, C)>,
    max_seen_len: usize,
}

impl<C> Default for PrefixKvCache<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C> PrefixKvCache<C> {
    /// Create an empty prefix cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            max_seen_len: 0,
        }
    }

    /// Number of cached prefix entries currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache holds no prefix entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Evaluate `tokens` by cloning the longest strictly-shorter cached prefix
    /// and stepping only the remaining suffix tokens.
    ///
    /// # Errors
    /// Propagates any error returned by `step`.
    pub fn eval<F, E>(
        &mut self,
        tokens: &[u32],
        make_empty: impl FnOnce() -> C,
        mut step: F,
    ) -> Result<Vec<f32>, E>
    where
        C: Clone,
        F: FnMut(&mut C, u32) -> Result<Vec<f32>, E>,
    {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let (mut cache, start_idx) = match self
            .entries
            .iter()
            .filter(|(prefix, _)| prefix.len() < tokens.len() && tokens.starts_with(prefix))
            .max_by_key(|(prefix, _)| prefix.len())
        {
            Some((prefix, cached)) => (cached.clone(), prefix.len()),
            None => (make_empty(), 0),
        };

        let mut logits = Vec::new();
        for &token in tokens.iter().skip(start_idx) {
            logits = step(&mut cache, token)?;
        }

        if tokens.len() > self.max_seen_len {
            self.max_seen_len = tokens.len();
            self.entries
                .retain(|(prefix, _)| prefix.len() + 1 >= tokens.len());
        }

        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|(prefix, _)| prefix.as_slice() == tokens)
        {
            slot.1 = cache;
        } else {
            self.entries.push((tokens.to_vec(), cache));
        }

        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::WhisperResult;
    use crate::inference::{BeamSearchDecoder, GreedyDecoder};
    #[cfg(not(feature = "std"))]
    use alloc::vec;

    fn stateful_step(history: &mut Vec<u32>, token: u32) -> WhisperResult<Vec<f32>> {
        history.push(token);
        let mut logits = vec![-10.0_f32; 64];
        match history.as_slice() {
            // Step 1: token 10 beats token 20 (greedy chooses 10)
            [1] => {
                logits[10] = 2.0;
                logits[20] = 1.5;
            }
            // Branch 10 has a weak continuation (30 -> eot=2)
            [1, 10] => {
                logits[30] = 0.0;
                logits[31] = -0.1;
            }
            [1, 10, 30] => {
                logits[2] = 0.0;
                logits[32] = -0.1;
            }
            // Branch 20 has a much stronger continuation (40 -> eot=2)
            [1, 20] => {
                logits[40] = 10.0;
                logits[41] = -5.0;
            }
            [1, 20, 40] => {
                logits[2] = 10.0;
                logits[42] = -5.0;
            }
            _ => {
                logits[2] = 0.0;
            }
        }
        Ok(logits)
    }

    #[test]
    fn beam_search_with_prefix_cache_finds_sequence_starting_with_second_best_token() {
        let mut greedy_cache = PrefixKvCache::<Vec<u32>>::new();
        let greedy = GreedyDecoder::new(8)
            .decode(|t| greedy_cache.eval(t, Vec::new, stateful_step), &[1], 2)
            .expect("greedy decode");
        assert_eq!(greedy, vec![1, 10, 30, 2]);

        let mut beam_cache = PrefixKvCache::<Vec<u32>>::new();
        let beam = BeamSearchDecoder::new(2, 8)
            .decode(|t| beam_cache.eval(t, Vec::new, stateful_step), &[1], 2)
            .expect("beam decode");
        assert_eq!(
            beam,
            vec![1, 20, 40, 2],
            "beam search must find the globally best sequence starting with 2nd-best token 20"
        );
        assert!(
            beam_cache.len() <= 4,
            "prefix cache must stay bounded to <= 2 * beam_size, got {}",
            beam_cache.len()
        );
    }

    #[test]
    fn prefix_cache_matches_fresh_single_hypothesis_logits_and_bounds_memory() {
        let mut cache = PrefixKvCache::<Vec<u32>>::new();
        let sequences: &[&[u32]] = &[
            &[1],
            &[1, 10],
            &[1, 20],
            &[1, 20, 40],
            &[1, 10, 30],
            &[1, 20, 40, 2],
            &[1, 10, 30, 2],
        ];
        for &seq in sequences {
            let beam_logits = cache.eval(seq, Vec::new, stateful_step).expect("beam eval");
            let mut alone_hist = Vec::new();
            let mut alone_logits = Vec::new();
            for &tok in seq {
                alone_logits = stateful_step(&mut alone_hist, tok).expect("alone eval");
            }
            assert_eq!(beam_logits, alone_logits, "mismatch for seq {seq:?}");
        }
        assert!(
            cache.len() <= 4,
            "expected <= 4 entries after pruning, got {}",
            cache.len()
        );
    }
}
