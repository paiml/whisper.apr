//! Monotonic token boundaries from cross-attention via dynamic time warping.

/// Monotonic `(start_frame, end_frame)` per token. Cost is the negated,
/// per-frame z-scored attention; a token starts where the cheapest path first
/// reaches its row and ends where the next begins (the last at `num_frames`).
pub(super) fn boundaries(averaged: &[Vec<f32>], num_frames: usize) -> Vec<(usize, usize)> {
    let n = averaged.len();
    let f = num_frames;
    if n == 0 || f == 0 {
        return vec![(0, 0); n];
    }
    let cost = cost_matrix(averaged, f);
    let step = fill(&cost, n, f);
    let first = backtrace(&step, n, f);
    (0..n)
        .map(|k| (first[k], first.get(k + 1).copied().unwrap_or(f)))
        .collect()
}

/// Negated attention, z-scored over tokens for each frame (`n * f`, row-major).
fn cost_matrix(averaged: &[Vec<f32>], f: usize) -> Vec<f32> {
    let n = averaged.len();
    let mut cost = vec![0.0f32; n * f];
    for j in 0..f {
        let col: Vec<f32> = averaged
            .iter()
            .map(|row| row.get(j).copied().filter(|v| v.is_finite()).unwrap_or(0.0))
            .collect();
        let mean = col.iter().sum::<f32>() / n as f32;
        let var = col.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let std = var.sqrt().max(1e-6);
        for (i, v) in col.iter().enumerate() {
            cost[i * f + j] = -(v - mean) / std;
        }
    }
    cost
}

/// Fill the accumulated-cost table; returns the step taken into each cell
/// (0 = diagonal, 1 = same frame, next token, 2 = same token, next frame).
/// Column 0 and row 0 have one predecessor each, so their steps are forced
/// (1 and 2) instead of compared: with non-finite costs a comparison could
/// pick a step that leaves the table and underflows the backtrace.
fn fill(cost: &[f32], n: usize, f: usize) -> Vec<u8> {
    let mut acc = vec![f32::INFINITY; n * f];
    let mut step = vec![0u8; n * f];
    acc[0] = cost[0];
    for i in 0..n {
        for j in 0..f {
            if i == 0 && j == 0 {
                continue;
            }
            let prev = |di: usize, dj: usize| {
                if i >= di && j >= dj {
                    acc[(i - di) * f + (j - dj)]
                } else {
                    f32::INFINITY
                }
            };
            let (best, s) = if j == 0 {
                (prev(1, 0), 1)
            } else if i == 0 {
                (prev(0, 1), 2)
            } else {
                cheapest_step(prev(1, 1), prev(1, 0), prev(0, 1))
            };
            acc[i * f + j] = best + cost[i * f + j];
            step[i * f + j] = s;
        }
    }
    step
}

/// Pick the cheapest of the three predecessors of an interior cell (i > 0,
/// j > 0); ties prefer diagonal, then down. Boundary cells never reach here.
fn cheapest_step(diag: f32, down: f32, right: f32) -> (f32, u8) {
    if diag <= down && diag <= right {
        (diag, 0)
    } else if down <= right {
        (down, 1)
    } else {
        (right, 2)
    }
}

/// Walk back from `(n-1, f-1)`; the first frame at which each token row
/// is reached.
fn backtrace(step: &[u8], n: usize, f: usize) -> Vec<usize> {
    let mut first = vec![0usize; n];
    let (mut i, mut j) = (n - 1, f - 1);
    while i > 0 || j > 0 {
        first[i] = j;
        match step[i * f + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    first[0] = 0;
    first
}
