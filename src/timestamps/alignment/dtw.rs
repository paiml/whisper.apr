//! Exact integer-cost monotonic DTW path search for forced alignment (#236, #176).
//!
//! Pure, deterministic dynamic programming over a `[n_tokens, n_frames]` integer
//! cost matrix. Shared between `align` (#236) and word-timestamp alignment (#176).

#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};

use crate::error::{WhisperError, WhisperResult};

/// Largest integer exactly representable in `f64` (`2^53 - 1`).
const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_991.0;

fn cfg_err(msg: impl Into<String>) -> WhisperError {
    WhisperError::Config(msg.into())
}

/// Validate matrix dimensions and verify `n_tokens * n_frames == costs.len()`.
fn validate_matrix(costs: &[i64], n_tokens: usize, n_frames: usize) -> WhisperResult<()> {
    if n_tokens == 0 || n_frames == 0 {
        return Err(cfg_err("dtw: n_tokens and n_frames must be positive"));
    }
    let expected = n_tokens
        .checked_mul(n_frames)
        .ok_or_else(|| cfg_err("dtw: n_tokens * n_frames overflows usize"))?;
    if costs.len() != expected {
        return Err(cfg_err(format!(
            "dtw: cost length {} != {}x{}",
            costs.len(),
            n_tokens,
            n_frames
        )));
    }
    Ok(())
}

/// Convert finite float weights or scores into integer DTW costs `-round(w * scale)`.
///
/// Higher weights map to lower costs. Refuses `scale <= 0`, non-finite weights,
/// and any scaled value exceeding exact `f64` integer range.
pub fn scores_to_int_costs(weights: &[f32], scale: i64) -> WhisperResult<Vec<i64>> {
    if scale <= 0 || scale > MAX_EXACT_F64_INT as i64 {
        return Err(cfg_err(format!(
            "dtw: scale must be in 1..={}, got {scale}",
            MAX_EXACT_F64_INT as i64
        )));
    }
    let scale_f = scale as f64;
    let mut costs = Vec::with_capacity(weights.len());
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(cfg_err(format!("dtw: non-finite weight at index {idx}")));
        }
        let scaled = f64::from(w) * scale_f;
        if !scaled.is_finite() || !(-MAX_EXACT_F64_INT..=MAX_EXACT_F64_INT).contains(&scaled) {
            return Err(cfg_err(format!("dtw: cost overflow at index {idx}")));
        }
        let trunc_i = scaled as i64;
        let frac = scaled - (trunc_i as f64);
        let rounded = if frac >= 0.5 {
            trunc_i + 1
        } else if frac <= -0.5 {
            trunc_i - 1
        } else {
            trunc_i
        };
        costs.push(-rounded);
    }
    Ok(costs)
}

/// Find the provably lowest-cost monotonic path `0 <= p[0] <= ... <= p[T-1] < F`.
///
/// Ties are broken deterministically in favor of the earliest frame index.
/// Refuses empty dimensions, mismatched matrix lengths, and integer overflow.
pub fn dtw_monotonic_path(
    costs: &[i64],
    n_tokens: usize,
    n_frames: usize,
) -> WhisperResult<Vec<usize>> {
    validate_matrix(costs, n_tokens, n_frames)?;
    let mut prev_dp = costs[..n_frames].to_vec();
    let mut curr_dp = vec![0i64; n_frames];
    let mut backptr = vec![0usize; n_tokens * n_frames];

    for t in 1..n_tokens {
        let row = &costs[t * n_frames..(t + 1) * n_frames];
        let bp_row = &mut backptr[t * n_frames..(t + 1) * n_frames];
        let (mut best_cost, mut best_frame) = (prev_dp[0], 0usize);
        for f in 0..n_frames {
            if prev_dp[f] < best_cost {
                best_cost = prev_dp[f];
                best_frame = f;
            }
            curr_dp[f] = best_cost.checked_add(row[f]).ok_or_else(|| {
                WhisperError::Inference(format!("dtw: cost overflow at ({t}, {f})"))
            })?;
            bp_row[f] = best_frame;
        }
        core::mem::swap(&mut prev_dp, &mut curr_dp);
    }

    let mut end_frame = 0usize;
    let mut end_cost = prev_dp[0];
    for (f, &c) in prev_dp.iter().enumerate().skip(1) {
        if c < end_cost {
            end_cost = c;
            end_frame = f;
        }
    }

    let mut path = vec![0usize; n_tokens];
    let mut frame = end_frame;
    for t in (0..n_tokens).rev() {
        path[t] = frame;
        if t > 0 {
            frame = backptr[t * n_frames + frame];
        }
    }
    Ok(path)
}

/// Verify path monotonicity and bounds, returning the exact integer path cost.
pub fn dtw_path_cost(
    costs: &[i64],
    n_tokens: usize,
    n_frames: usize,
    path: &[usize],
) -> WhisperResult<i64> {
    validate_matrix(costs, n_tokens, n_frames)?;
    if path.len() != n_tokens {
        return Err(cfg_err(format!(
            "dtw: path len {} != n_tokens {}",
            path.len(),
            n_tokens
        )));
    }
    let mut total = 0i64;
    let mut prev = 0usize;
    for (t, &frame) in path.iter().enumerate() {
        if frame >= n_frames {
            return Err(cfg_err(format!("dtw: path[{t}]={frame} >= {n_frames}")));
        }
        if t > 0 && frame < prev {
            return Err(cfg_err(format!("dtw: non-monotonic path at token {t}")));
        }
        prev = frame;
        total = total
            .checked_add(costs[t * n_frames + frame])
            .ok_or_else(|| WhisperError::Inference(format!("dtw: cost overflow at token {t}")))?;
    }
    Ok(total)
}

/// Convert the optimal monotonic path into non-overlapping half-open frame spans.
///
/// Requires `n_tokens <= n_frames`. Every returned span `(start, end)` satisfies
/// `0 <= start < end <= n_frames` and `spans[i].1 <= spans[i + 1].0`.
pub fn dtw_token_spans(
    costs: &[i64],
    n_tokens: usize,
    n_frames: usize,
) -> WhisperResult<Vec<(usize, usize)>> {
    validate_matrix(costs, n_tokens, n_frames)?;
    if n_tokens > n_frames {
        return Err(cfg_err(format!(
            "dtw: {n_tokens} tokens exceed {n_frames} frames"
        )));
    }
    let path = dtw_monotonic_path(costs, n_tokens, n_frames)?;
    let mut starts = Vec::with_capacity(n_tokens);
    for (i, &p) in path.iter().enumerate() {
        let max_start = n_frames - (n_tokens - i);
        let min_start = if i == 0 { 0 } else { starts[i - 1] + 1 };
        starts.push(p.max(min_start).min(max_start));
    }
    Ok((0..n_tokens)
        .map(|i| {
            let end = if i + 1 < n_tokens {
                starts[i + 1]
            } else {
                n_frames
            };
            (starts[i], end)
        })
        .collect())
}

#[cfg(test)]
#[path = "dtw_tests.rs"]
mod tests;
