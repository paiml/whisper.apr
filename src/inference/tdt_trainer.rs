//! TDT LoRA trainer loop, deterministic split, cosine LR, `.lora` I/O (`WAPR-TDT-002`).

use crate::inference::tdt_lora::TransducerLoraAdapter;
use std::collections::HashSet;

type Res<T> = Result<T, &'static str>;
type Split = (Vec<String>, Vec<String>);
const LORA_MAGIC: &[u8; 12] = b"WAPR_LORA_V1";

fn fnv1a_32(d: &[u8]) -> u32 {
    d.iter().fold(0x811c_9dc5_u32, |h, &b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

/// SplitMix64 Fisher-Yates shuffle before splitting `ids` into non-empty `(train, holdout)`.
///
/// # Errors
/// Returns an error if `ids.len() < 2`, `holdout_frac` is not in `(0.0, 1.0)`,
/// or `ids` contains duplicate entries.
pub fn deterministic_shuffled_split(ids: &[String], holdout_frac: f32, seed: u64) -> Res<Split> {
    if !holdout_frac.is_finite() || holdout_frac <= 0.0 || holdout_frac >= 1.0 || ids.len() < 2 {
        return Err("need >= 2 ids and holdout_frac in (0.0, 1.0)");
    }
    if ids.iter().collect::<HashSet<_>>().len() != ids.len() {
        return Err("duplicate ids are not allowed");
    }
    let (mut out, mut s) = (ids.to_vec(), seed);
    for i in (1..out.len()).rev() {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        out.swap(i, ((z ^ (z >> 31)) as usize) % (i + 1));
    }
    let n_hold = ((out.len() as f64) * f64::from(holdout_frac)).round() as usize;
    let clamped = n_hold.clamp(1, out.len() - 1);
    let holdout = out.split_off(out.len() - clamped);
    Ok((out, holdout))
}

/// Smooth cosine learning-rate decay clamped to `[min_lr, base_lr]`.
#[must_use]
pub fn cosine_lr(step: usize, total_steps: usize, base_lr: f32, min_lr: f32) -> f32 {
    if !base_lr.is_finite() || !min_lr.is_finite() {
        return 0.0;
    }
    let (lo, hi) = (min_lr.min(base_lr), min_lr.max(base_lr));
    if total_steps == 0 || step >= total_steps {
        return lo;
    }
    let progress = (step as f64) / (total_steps as f64);
    let cos = 0.5 * (1.0 + (core::f64::consts::PI * progress).cos());
    let lr = (f64::from(min_lr) + (f64::from(base_lr) - f64::from(min_lr)) * cos) as f32;
    if lr.is_finite() {
        lr.clamp(lo, hi)
    } else {
        lo
    }
}

/// Bias-corrected AdamW optimizer state for [`TransducerLoraAdapter`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdamWState {
    /// Completed optimization steps.
    pub step: u32,
    /// First moment for `down` projection weights.
    pub m_down: Vec<f32>,
    /// Second moment for `down` projection weights.
    pub v_down: Vec<f32>,
    /// First moment for `up` projection weights.
    pub m_up: Vec<f32>,
    /// Second moment for `up` projection weights.
    pub v_up: Vec<f32>,
}

/// Analytical gradient + bias-corrected AdamW trainer for [`TransducerLoraAdapter`].
#[derive(Debug, Clone)]
pub struct TdtLoraTrainer {
    /// Optimizer moment state.
    pub state: AdamWState,
}

fn validate_train_inputs(
    a: &TransducerLoraAdapter,
    st: &AdamWState,
    input: &[f32],
    target_grad: &[f32],
    lr: f32,
    wd: f32,
) -> Res<(usize, usize)> {
    let (id, od, r, sc) = (a.in_dim(), a.out_dim(), a.rank(), a.scale());
    if id == 0 || od == 0 || r == 0 || lr < 0.0 || wd < 0.0 {
        return Err("invalid adapter dimensions or hyperparameters");
    }
    let dn = id.checked_mul(r).ok_or("down matrix dimension overflow")?;
    let up = r.checked_mul(od).ok_or("up matrix dimension overflow")?;
    let ok_len = (input.len(), target_grad.len(), a.down.len(), a.up.len()) == (id, od, dn, up)
        && (
            st.m_down.len(),
            st.v_down.len(),
            st.m_up.len(),
            st.v_up.len(),
        ) == (dn, dn, up, up);
    let slices: [&[f32]; 9] = [
        &[lr, wd, sc],
        input,
        target_grad,
        &a.down,
        &a.up,
        &st.m_down,
        &st.v_down,
        &st.m_up,
        &st.v_up,
    ];
    let ok_fin = slices.iter().all(|xs| all_finite(xs));
    let ok_v = st.v_down.iter().chain(&st.v_up).all(|&v| v >= 0.0);
    if !ok_len || !ok_fin || !ok_v {
        return Err("invalid or non-finite train_step inputs");
    }
    Ok((dn, up))
}

fn compute_lora_grads(
    a: &TransducerLoraAdapter,
    input: &[f32],
    target_grad: &[f32],
    dn: usize,
    up: usize,
) -> Res<(Vec<f32>, Vec<f32>, f32)> {
    let (od, r, sc) = (a.out_dim(), a.rank(), a.scale());
    let (mut hid, mut g_h) = (vec![0.0_f32; r], vec![0.0_f32; r]);
    let (mut g_dn, mut g_up) = (vec![0.0_f32; dn], vec![0.0_f32; up]);
    for (&x, row) in input.iter().zip(a.down.chunks_exact(r)) {
        hid.iter_mut().zip(row).for_each(|(h, &w)| *h += x * w);
    }
    if !all_finite(&hid) {
        return Err("non-finite hidden activation");
    }
    for (((&h, dh), ug), uw) in hid
        .iter()
        .zip(&mut g_h)
        .zip(g_up.chunks_exact_mut(od))
        .zip(a.up.chunks_exact(od))
    {
        for ((gu, &tg), &w) in ug.iter_mut().zip(target_grad).zip(uw) {
            *gu = sc * h * tg;
            *dh += sc * tg * w;
        }
    }
    for (&x, row) in input.iter().zip(g_dn.chunks_exact_mut(r)) {
        row.iter_mut().zip(&g_h).for_each(|(g, &dh)| *g = x * dh);
    }
    if !all_finite(&g_h) || !all_finite(&g_dn) || !all_finite(&g_up) {
        return Err("non-finite grad");
    }
    let gnorm = g_dn
        .iter()
        .chain(&g_up)
        .map(|&g| f64::from(g) * f64::from(g))
        .sum::<f64>()
        .sqrt() as f32;
    gnorm
        .is_finite()
        .then_some((g_dn, g_up, gnorm))
        .ok_or("non-finite grad")
}

fn adamw_update_buffer(
    w: &[f32],
    g: &[f32],
    m: &[f32],
    v: &[f32],
    params: (f32, f32, f32, f32),
) -> Res<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let (lr, wd, bc1, bc2) = params;
    let decay = 1.0 - lr * wd;
    if !decay.is_finite() {
        return Err("non-finite weight decay factor");
    }
    let mut next_w = Vec::with_capacity(w.len());
    let mut next_m = Vec::with_capacity(m.len());
    let mut next_v = Vec::with_capacity(v.len());
    for (((&wi, &gi), &mi), &vi) in w.iter().zip(g).zip(m).zip(v) {
        let nm = 0.9 * mi + 0.1 * gi;
        let nv = 0.999 * vi + 0.001 * gi * gi;
        if !nm.is_finite() || !nv.is_finite() || nv < 0.0 {
            return Err("non-finite AdamW moment");
        }
        let nw = wi * decay - lr * (nm / bc1) / ((nv / bc2).sqrt() + 1e-8);
        if !nw.is_finite() {
            return Err("non-finite weight");
        }
        next_w.push(nw);
        next_m.push(nm);
        next_v.push(nv);
    }
    Ok((next_w, next_m, next_v))
}

impl TdtLoraTrainer {
    /// Create a trainer with zero-initialized AdamW moments matching `a`.
    #[must_use]
    pub fn new(a: &TransducerLoraAdapter) -> Self {
        let (d, u) = (vec![0.0; a.down.len()], vec![0.0; a.up.len()]);
        let state = AdamWState {
            step: 0,
            m_down: d.clone(),
            v_down: d,
            m_up: u.clone(),
            v_up: u,
        };
        Self { state }
    }

    /// Compute analytical LoRA gradients, apply bias-corrected AdamW, return L2 gradient norm.
    ///
    /// Atomic on error: if any check fails, neither `a` nor `self.state` is modified.
    ///
    /// # Errors
    /// Returns an error if dimensions mismatch, dimensions overflow, any input/weight/moment/gradient
    /// is non-finite, `lr < 0.0`, `wd < 0.0`, or the step counter overflows.
    pub fn train_step(
        &mut self,
        a: &mut TransducerLoraAdapter,
        input: &[f32],
        target_grad: &[f32],
        lr: f32,
        wd: f32,
    ) -> Res<f32> {
        let (dn, up) = validate_train_inputs(a, &self.state, input, target_grad, lr, wd)?;
        let (g_dn, g_up, gnorm) = compute_lora_grads(a, input, target_grad, dn, up)?;
        let next_step = self
            .state
            .step
            .checked_add(1)
            .ok_or("step counter overflow")?;
        let t = i32::try_from(next_step).unwrap_or(i32::MAX);
        let params = (lr, wd, 1.0 - 0.9_f32.powi(t), 1.0 - 0.999_f32.powi(t));
        let (next_down, next_md, next_vd) = adamw_update_buffer(
            &a.down,
            &g_dn,
            &self.state.m_down,
            &self.state.v_down,
            params,
        )?;
        let (next_up, next_mu, next_vu) =
            adamw_update_buffer(&a.up, &g_up, &self.state.m_up, &self.state.v_up, params)?;

        a.down = next_down;
        a.up = next_up;
        self.state.step = next_step;
        self.state.m_down = next_md;
        self.state.v_down = next_vd;
        self.state.m_up = next_mu;
        self.state.v_up = next_vu;
        Ok(gnorm)
    }
}

fn checked_lora_weight_bytes(id: usize, od: usize, r: usize) -> Res<(usize, usize, usize)> {
    let dn = id.checked_mul(r).ok_or("down matrix dimension overflow")?;
    let up = r.checked_mul(od).ok_or("up matrix dimension overflow")?;
    let bytes = dn
        .checked_add(up)
        .and_then(|n| n.checked_mul(4))
        .ok_or("weight byte size overflow")?;
    Ok((dn, up, bytes))
}

/// Serialize a [`TransducerLoraAdapter`] and `speaker_tag` to `.lora` bytes with FNV-1a checksum.
///
/// # Errors
/// Returns an error if `tag` or `speaker_id` is empty, dimensions are zero or overflow,
/// `alpha` is non-positive/non-finite, weight lengths mismatch, or any weight is non-finite.
pub fn serialize_lora_adapter(a: &TransducerLoraAdapter, tag: &str) -> Res<Vec<u8>> {
    let (id, od, r) = (a.in_dim(), a.out_dim(), a.rank());
    let bad_meta = tag.is_empty()
        || a.speaker_id.is_empty()
        || id == 0
        || od == 0
        || r == 0
        || !a.alpha.is_finite()
        || a.alpha <= 0.0;
    if bad_meta {
        return Err("invalid speaker_tag or adapter metadata");
    }
    let (dn, up, weight_bytes) = checked_lora_weight_bytes(id, od, r)?;
    if (a.down.len(), a.up.len()) != (dn, up) || !all_finite(&a.down) || !all_finite(&a.up) {
        return Err("invalid speaker_tag or adapter weights");
    }
    let total_bytes = LORA_MAGIC
        .len()
        .checked_add(tag.len())
        .and_then(|n| n.checked_add(a.speaker_id.len()))
        .and_then(|n| n.checked_add(28))
        .and_then(|n| n.checked_add(weight_bytes))
        .ok_or("serialized payload size overflow")?;
    let mut buf = Vec::with_capacity(total_bytes);
    buf.extend_from_slice(LORA_MAGIC);
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| "overflow");
    for s in [tag, a.speaker_id.as_str()] {
        buf.extend_from_slice(&to_u32(s.len())?.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    for d in [id, od, r] {
        buf.extend_from_slice(&to_u32(d)?.to_le_bytes());
    }
    for &w in std::iter::once(&a.alpha).chain(&a.down).chain(&a.up) {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf.extend_from_slice(&fnv1a_32(&buf).to_le_bytes());
    Ok(buf)
}

fn take<'a>(c: &mut &'a [u8], n: usize) -> Res<&'a [u8]> {
    if c.len() < n {
        return Err("truncated .lora");
    }
    let (h, t) = c.split_at(n);
    *c = t;
    Ok(h)
}

fn read_u32(c: &mut &[u8]) -> Res<u32> {
    take(c, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_nonempty_str(c: &mut &[u8]) -> Res<String> {
    let n = usize::try_from(read_u32(c)?).map_err(|_| "string length overflow")?;
    let s = std::str::from_utf8(take(c, n)?).map_err(|_| "invalid utf-8")?;
    (!s.is_empty()).then(|| s.to_owned()).ok_or("empty string")
}

/// Deserialize and integrity-verify a `.lora` payload, returning `(adapter, speaker_tag)`.
///
/// # Errors
/// Returns an error if magic is invalid, payload is truncated or has trailing bytes,
/// checksum verification fails, UTF-8/metadata is invalid, dimensions overflow, or weights are non-finite.
pub fn deserialize_lora_adapter(bytes: &[u8]) -> Res<(TransducerLoraAdapter, String)> {
    if bytes.len() < 16 || &bytes[..12] != LORA_MAGIC {
        return Err("invalid .lora magic or truncated header");
    }
    let (body, tail) = bytes.split_at(bytes.len() - 4);
    if fnv1a_32(body) != u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) {
        return Err("checksum mismatch in .lora payload");
    }
    let mut c = &body[12..];
    let (tag, spk) = (read_nonempty_str(&mut c)?, read_nonempty_str(&mut c)?);
    let id = usize::try_from(read_u32(&mut c)?).map_err(|_| "dim overflow")?;
    let od = usize::try_from(read_u32(&mut c)?).map_err(|_| "dim overflow")?;
    let r = usize::try_from(read_u32(&mut c)?).map_err(|_| "dim overflow")?;
    let (_, _, weight_bytes) = checked_lora_weight_bytes(id, od, r)?;
    let expected_remaining = weight_bytes.checked_add(4).ok_or("overflow")?;
    if c.len() != expected_remaining {
        return Err("payload length does not match declared dimensions");
    }
    let alpha = f32::from_bits(read_u32(&mut c)?);
    let mut a = TransducerLoraAdapter::new(spk, id, od, r, alpha)?;
    for w in a.down.iter_mut().chain(&mut a.up) {
        let v = f32::from_bits(read_u32(&mut c)?);
        *w = v.is_finite().then_some(v).ok_or("non-finite weight")?;
    }
    c.is_empty().then_some((a, tag)).ok_or("trailing bytes")
}

#[cfg(test)]
#[path = "tdt_trainer_tests.rs"]
mod tests;
