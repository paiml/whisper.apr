//! Log-space RNN-T/TDT forward-backward lattice loss and exact analytical gradient.

struct LatticeSpec<'a> {
    log_probs: &'a [f32],
    t_len: usize,
    targets: &'a [usize],
    vocab_size: usize,
    blank_id: usize,
    u_states: usize,
}

impl LatticeSpec<'_> {
    fn validate(&self) -> Result<(), &'static str> {
        if self.t_len == 0 || self.vocab_size == 0 || self.blank_id >= self.vocab_size {
            return Err("t_len and vocab_size must be positive with blank_id < vocab_size");
        }
        let expected = self
            .t_len
            .checked_mul(self.u_states)
            .and_then(|count| count.checked_mul(self.vocab_size))
            .ok_or("lattice dimensions overflow")?;
        if self.log_probs.len() != expected {
            return Err("log_probs length does not match [t_len, targets.len()+1, vocab_size]");
        }
        if self
            .targets
            .iter()
            .any(|&tok| tok >= self.vocab_size || tok == self.blank_id)
        {
            return Err("targets must be in 0..vocab_size and distinct from blank_id");
        }
        if self
            .log_probs
            .iter()
            .any(|val| !val.is_finite() || *val > 0.0)
        {
            return Err("log_probs must be finite and <= 0.0");
        }
        Ok(())
    }

    fn lp(&self, state: usize, tok: usize) -> f32 {
        self.log_probs[state * self.vocab_size + tok]
    }
}

/// Compute exact log-space RNN-T/TDT negative log-likelihood and analytical gradient.
///
/// `log_probs` has row-major shape `[t_len, targets.len() + 1, vocab_size]`.
/// Returns `(loss, grad)` where `grad` has the same shape as `log_probs` and equals
/// `d(-log P(y|x)) / d(log_probs)`.
pub fn rnnt_forward_backward(
    log_probs: &[f32],
    t_len: usize,
    targets: &[usize],
    vocab_size: usize,
    blank_id: usize,
) -> Result<(f32, Vec<f32>), &'static str> {
    let spec = LatticeSpec {
        log_probs,
        t_len,
        targets,
        vocab_size,
        blank_id,
        u_states: targets.len() + 1,
    };
    spec.validate()?;
    let alpha = compute_alpha(&spec);
    let beta = compute_beta(&spec);
    let term_state = (t_len - 1) * spec.u_states + targets.len();
    let log_prob = alpha[term_state] + spec.lp(term_state, blank_id);
    if !log_prob.is_finite() {
        return Err("non-finite lattice log-probability");
    }
    let grad = compute_grad(&spec, &alpha, &beta, log_prob);
    Ok((-log_prob, grad))
}

fn log_sum_exp(lhs: f32, rhs: f32) -> f32 {
    if lhs.is_infinite() && lhs.is_sign_negative() {
        return rhs;
    }
    if rhs.is_infinite() && rhs.is_sign_negative() {
        return lhs;
    }
    let top = lhs.max(rhs);
    top + ((lhs - top).exp() + (rhs - top).exp()).ln()
}

fn compute_alpha(spec: &LatticeSpec<'_>) -> Vec<f32> {
    let mut alpha = vec![f32::NEG_INFINITY; spec.t_len * spec.u_states];
    alpha[0] = 0.0;
    for t_idx in 0..spec.t_len {
        for u_idx in 0..spec.u_states {
            let state = t_idx * spec.u_states + u_idx;
            let mut acc = alpha[state];
            if t_idx > 0 {
                let prev = state - spec.u_states;
                acc = log_sum_exp(acc, alpha[prev] + spec.lp(prev, spec.blank_id));
            }
            if u_idx > 0 {
                let prev = state - 1;
                acc = log_sum_exp(acc, alpha[prev] + spec.lp(prev, spec.targets[u_idx - 1]));
            }
            alpha[state] = acc;
        }
    }
    alpha
}

fn compute_beta(spec: &LatticeSpec<'_>) -> Vec<f32> {
    let u_len = spec.targets.len();
    let mut beta = vec![f32::NEG_INFINITY; spec.t_len * spec.u_states];
    let term_state = (spec.t_len - 1) * spec.u_states + u_len;
    beta[term_state] = spec.lp(term_state, spec.blank_id);
    for t_idx in (0..spec.t_len).rev() {
        for u_idx in (0..spec.u_states).rev() {
            let state = t_idx * spec.u_states + u_idx;
            let mut acc = beta[state];
            if t_idx + 1 < spec.t_len {
                let next = state + spec.u_states;
                acc = log_sum_exp(acc, beta[next] + spec.lp(state, spec.blank_id));
            }
            if u_idx < u_len {
                let next = state + 1;
                acc = log_sum_exp(acc, beta[next] + spec.lp(state, spec.targets[u_idx]));
            }
            beta[state] = acc;
        }
    }
    beta
}

fn compute_grad(spec: &LatticeSpec<'_>, alpha: &[f32], beta: &[f32], log_prob: f32) -> Vec<f32> {
    let u_len = spec.targets.len();
    let mut grad = vec![0.0_f32; spec.log_probs.len()];
    for t_idx in 0..spec.t_len {
        for u_idx in 0..spec.u_states {
            let state = t_idx * spec.u_states + u_idx;
            let base = state * spec.vocab_size;
            if t_idx + 1 < spec.t_len {
                let next = state + spec.u_states;
                let log_post = alpha[state] + spec.lp(state, spec.blank_id) + beta[next] - log_prob;
                grad[base + spec.blank_id] = -log_post.exp();
            } else if u_idx == u_len {
                let log_post = alpha[state] + spec.lp(state, spec.blank_id) - log_prob;
                grad[base + spec.blank_id] = -log_post.exp();
            }
            if u_idx < u_len {
                let tok = spec.targets[u_idx];
                let log_post = alpha[state] + spec.lp(state, tok) + beta[state + 1] - log_prob;
                grad[base + tok] = -log_post.exp();
            }
        }
    }
    grad
}

/// Output of log-space Token-and-Duration Transducer (TDT) forward-backward.
#[derive(Debug, Clone, PartialEq)]
pub struct TdtLossOutput {
    /// Negative log-likelihood `-log P(y | x) >= 0.0`.
    pub loss: f32,
    /// Analytical gradient w.r.t. `token_log_probs` `[t_len, targets.len()+1, vocab_size]`.
    pub token_grad: Vec<f32>,
    /// Analytical gradient w.r.t. `dur_log_probs` `[t_len, targets.len()+1, durations.len()]`.
    pub dur_grad: Vec<f32>,
}

struct TdtSpec<'a> {
    tok_lp: &'a [f32],
    dur_lp: &'a [f32],
    t_len: usize,
    targets: &'a [usize],
    vocab_size: usize,
    durations: &'a [usize],
    blank_id: usize,
    u_states: usize,
}

impl TdtSpec<'_> {
    fn validate(&self) -> Result<(), &'static str> {
        if self.t_len == 0
            || self.vocab_size == 0
            || self.blank_id >= self.vocab_size
            || self.durations.is_empty()
        {
            return Err(
                "t_len, vocab_size, durations must be non-empty with blank_id < vocab_size",
            );
        }
        let states = self
            .t_len
            .checked_mul(self.u_states)
            .ok_or("tdt state count overflow")?;
        let tok_expected = states
            .checked_mul(self.vocab_size)
            .ok_or("tdt token tensor overflow")?;
        let dur_expected = states
            .checked_mul(self.durations.len())
            .ok_or("tdt duration tensor overflow")?;
        if self.tok_lp.len() != tok_expected || self.dur_lp.len() != dur_expected {
            return Err("tdt log_probs length mismatch");
        }
        if self
            .targets
            .iter()
            .any(|&tok| tok >= self.vocab_size || tok == self.blank_id)
        {
            return Err("targets must be in 0..vocab_size and distinct from blank_id");
        }
        if self.tok_lp.iter().any(|v| !v.is_finite() || *v > 0.0)
            || self.dur_lp.iter().any(|v| !v.is_finite() || *v > 0.0)
        {
            return Err("tdt log_probs must be finite and <= 0.0");
        }
        Ok(())
    }

    fn tok(&self, state: usize, idx: usize) -> f32 {
        self.tok_lp[state * self.vocab_size + idx]
    }

    fn dur(&self, state: usize, idx: usize) -> f32 {
        self.dur_lp[state * self.durations.len() + idx]
    }
}

/// Compute exact log-space TDT negative log-likelihood and analytical gradients
/// over factorized token `[T, U+1, V]` and duration `[T, U+1, |D|]` log-probs.
