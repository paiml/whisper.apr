use super::*;

/// Exhaustively enumerate all monotonic paths `0 <= p[0] <= ... <= p[T-1] < F`
/// and return `(min_cost, earliest_best_path)`.
fn brute_force_best(costs: &[i64], n_tokens: usize, n_frames: usize) -> (i64, Vec<usize>) {
    fn recurse(
        costs: &[i64],
        n_tokens: usize,
        n_frames: usize,
        t: usize,
        min_frame: usize,
        acc: i64,
        cur: &mut Vec<usize>,
        best: &mut Option<(i64, Vec<usize>)>,
    ) {
        if t == n_tokens {
            match best {
                None => *best = Some((acc, cur.clone())),
                Some((best_cost, best_path)) => {
                    if acc < *best_cost {
                        *best_cost = acc;
                        *best_path = cur.clone();
                    }
                }
            }
            return;
        }
        for f in min_frame..n_frames {
            cur.push(f);
            recurse(
                costs,
                n_tokens,
                n_frames,
                t + 1,
                f,
                acc + costs[t * n_frames + f],
                cur,
                best,
            );
            cur.pop();
        }
    }

    let mut cur = Vec::with_capacity(n_tokens);
    let mut best = None;
    recurse(costs, n_tokens, n_frames, 0, 0, 0, &mut cur, &mut best);
    best.expect("non-empty monotonic search space")
}

/// Deterministic PRNG (xorshift64) for synthetic cost matrix generation.
fn synthetic_costs(seed: u64, n_tokens: usize, n_frames: usize) -> Vec<i64> {
    let mut state = seed.max(1);
    let mut out = Vec::with_capacity(n_tokens * n_frames);
    for _ in 0..(n_tokens * n_frames) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let val = (state % 41) as i64 - 20;
        out.push(val);
    }
    out
}

#[test]
fn dtw_matches_exhaustive_brute_force_across_small_matrices() {
    for n_tokens in 1..=4 {
        for n_frames in 1..=6 {
            for seed in 1..=8u64 {
                let costs = synthetic_costs(
                    seed * 97 + (n_tokens * 13 + n_frames) as u64,
                    n_tokens,
                    n_frames,
                );
                let path = dtw_monotonic_path(&costs, n_tokens, n_frames).unwrap();
                let dp_cost = dtw_path_cost(&costs, n_tokens, n_frames, &path).unwrap();
                let (bf_cost, _) = brute_force_best(&costs, n_tokens, n_frames);
                assert_eq!(
                    dp_cost, bf_cost,
                    "DP cost mismatch for {n_tokens}x{n_frames} seed {seed}"
                );
            }
        }
    }
}

#[test]
fn dtw_is_deterministic_across_repeated_calls() {
    let costs = synthetic_costs(42, 5, 12);
    let first = dtw_monotonic_path(&costs, 5, 12).unwrap();
    for _ in 0..5 {
        let again = dtw_monotonic_path(&costs, 5, 12).unwrap();
        assert_eq!(first, again);
    }
}

#[test]
fn dtw_breaks_ties_in_favor_of_earliest_frame() {
    // All equal costs: earliest monotonic path is [0, 0, 0].
    let flat = vec![5i64; 3 * 4];
    let path = dtw_monotonic_path(&flat, 3, 4).unwrap();
    assert_eq!(path, vec![0, 0, 0]);

    // Two equal-cost optima at frames 1 and 3 for single token: picks 1.
    let single = vec![10, 2, 8, 2, 9];
    assert_eq!(dtw_monotonic_path(&single, 1, 5).unwrap(), vec![1]);
}

#[test]
fn dtw_token_spans_enforce_strict_non_overlap_and_bounds() {
    for n_tokens in 1..=4 {
        for n_frames in n_tokens..=7 {
            for seed in 1..=5u64 {
                let costs = synthetic_costs(seed * 31 + n_tokens as u64, n_tokens, n_frames);
                let spans = dtw_token_spans(&costs, n_tokens, n_frames).unwrap();
                assert_eq!(spans.len(), n_tokens);
                for (i, &(start, end)) in spans.iter().enumerate() {
                    assert!(start < end, "empty span at {i}: ({start}, {end})");
                    assert!(end <= n_frames, "span exceeds frames: {end} > {n_frames}");
                    if i > 0 {
                        assert!(
                            spans[i - 1].1 <= start,
                            "overlap at {i}: {} > {start}",
                            spans[i - 1].1
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dtw_token_spans_handles_all_tied_and_tight_paths() {
    // All zeros -> monotonic path [0, 0, 0] projected onto 3 frames -> [(0,1),(1,2),(2,3)].
    let flat = vec![0i64; 3 * 3];
    assert_eq!(
        dtw_token_spans(&flat, 3, 3).unwrap(),
        vec![(0, 1), (1, 2), (2, 3)]
    );

    // Path pinned at end [2, 2] in 3 frames -> [(1, 2), (2, 3)].
    let end_pinned = vec![10, 10, 0, 10, 10, 0];
    assert_eq!(
        dtw_token_spans(&end_pinned, 2, 3).unwrap(),
        vec![(1, 2), (2, 3)]
    );
}

#[test]
fn scores_to_int_costs_converts_and_refuses_invalid_inputs() {
    let costs = scores_to_int_costs(&[0.0, 0.5, 1.0, -0.25], 1000).unwrap();
    assert_eq!(costs, vec![0, -500, -1000, 250]);

    assert!(scores_to_int_costs(&[0.5], 0).is_err());
    assert!(scores_to_int_costs(&[0.5], -10).is_err());
    assert!(scores_to_int_costs(&[f32::NAN], 100).is_err());
    assert!(scores_to_int_costs(&[f32::INFINITY], 100).is_err());
    assert!(scores_to_int_costs(&[f32::NEG_INFINITY], 100).is_err());
    assert!(scores_to_int_costs(&[1e20], 1000).is_err());
    assert!(scores_to_int_costs(&[1.0], (1_i64 << 53) + 1).is_err());

    // Exact on odd integers in [2^52, 2^53 - 1] (no IEEE-754 +0.5 double-rounding).
    let odd_large_scale = (1_i64 << 52) + 1;
    assert_eq!(
        scores_to_int_costs(&[1.0, -1.0], odd_large_scale).unwrap(),
        vec![-odd_large_scale, odd_large_scale]
    );
    // Halfway ties round away from zero.
    assert_eq!(scores_to_int_costs(&[0.5, -0.5], 1).unwrap(), vec![-1, 1]);
}

#[test]
fn dtw_refuses_invalid_dimensions_lengths_and_paths() {
    assert!(dtw_monotonic_path(&[], 0, 4).is_err());
    assert!(dtw_monotonic_path(&[], 2, 0).is_err());
    assert!(dtw_monotonic_path(&[1, 2, 3], 2, 2).is_err());
    assert!(dtw_token_spans(&[0; 6], 3, 2).is_err());

    // Overflow in cumulative cost.
    assert!(dtw_monotonic_path(&[i64::MAX, i64::MAX], 2, 1).is_err());

    // Path validation refusals.
    let costs = vec![1, 2, 3, 4];
    assert!(dtw_path_cost(&costs, 2, 2, &[0]).is_err());
    assert!(dtw_path_cost(&costs, 2, 2, &[0, 2]).is_err());
    assert!(dtw_path_cost(&costs, 2, 2, &[1, 0]).is_err());
}
