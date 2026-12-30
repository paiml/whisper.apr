//! Multi-layer INT4 LSTM prediction network (`WAPR-TDT-001`).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use super::int4_linear::Int4LinearBlock;

/// Hidden and cell state tensors for a multi-layer LSTM predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct LstmState {
    /// Per-layer hidden states `h[layer][hidden_dim]`.
    pub h: Vec<Vec<f32>>,
    /// Per-layer cell states `c[layer][hidden_dim]`.
    pub c: Vec<Vec<f32>>,
}

/// Single LSTM layer backed by INT4-quantized input and recurrent projections.
#[derive(Debug, Clone, PartialEq)]
pub struct LstmLayer {
    input_proj: Int4LinearBlock,
    hidden_proj: Int4LinearBlock,
    hidden_dim: usize,
}

impl LstmLayer {
    /// Build an LSTM layer from 4-gate (`i, f, g, o`) projections.
    /// # Errors
    /// Fails if gate dimensions are zero, not divisible by 4, or mismatched.
    pub fn new(inp: Int4LinearBlock, hid: Int4LinearBlock) -> Result<Self, &'static str> {
        let gate_dim = inp.out_dim();
        if gate_dim == 0 || gate_dim % 4 != 0 || hid.out_dim() != gate_dim {
            return Err("LSTM projections must share non-zero out_dim divisible by 4");
        }
        let hidden_dim = gate_dim / 4;
        if hid.in_dim() != hidden_dim {
            return Err("LSTM hidden_proj in_dim must equal hidden_dim");
        }
        Ok(Self {
            input_proj: inp,
            hidden_proj: hid,
            hidden_dim,
        })
    }

    /// Advance the LSTM cell by one step, returning `(next_h, next_c)`.
    /// # Errors
    /// Fails if input or state dimensions mismatch or contain non-finite values.
    pub fn step(
        &self,
        input: &[f32],
        prev_h: &[f32],
        prev_c: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), &'static str> {
        let stride = self.hidden_dim;
        if prev_h.len() != stride || prev_c.len() != stride {
            return Err("LSTM state length mismatch");
        }
        if prev_c.iter().any(|val| !val.is_finite()) {
            return Err("non-finite LSTM cell state");
        }
        let gates_in = self.input_proj.matvec(input)?;
        let gates_hid = self.hidden_proj.matvec(prev_h)?;
        let (mut next_h, mut next_c) = (Vec::with_capacity(stride), Vec::with_capacity(stride));
        for idx in 0..stride {
            let inp_g = sigmoid(gates_in[idx] + gates_hid[idx]);
            let fgt_g = sigmoid(gates_in[stride + idx] + gates_hid[stride + idx]);
            let cel_g = tanh_f32(gates_in[2 * stride + idx] + gates_hid[2 * stride + idx]);
            let out_g = sigmoid(gates_in[3 * stride + idx] + gates_hid[3 * stride + idx]);
            let cell = fgt_g * prev_c[idx] + inp_g * cel_g;
            next_c.push(cell);
            next_h.push(out_g * tanh_f32(cell));
        }
        Ok((next_h, next_c))
    }
}

/// Multi-layer (2-layer) LSTM prediction network with token embedding lookup.
#[derive(Debug, Clone, PartialEq)]
pub struct LstmPredictor {
    embeddings: Vec<f32>,
    vocab_size: usize,
    embed_dim: usize,
    layers: Vec<LstmLayer>,
}

impl LstmPredictor {
    /// Construct an [`LstmPredictor`] from row-major embeddings and stacked layers.
    /// # Errors
    /// Fails on invalid dimensions, non-finite embeddings, or layer dim mismatch.
    pub fn new(
        embeddings: Vec<f32>,
        vocab_size: usize,
        embed_dim: usize,
        layers: Vec<LstmLayer>,
    ) -> Result<Self, &'static str> {
        if vocab_size == 0 || embed_dim == 0 || layers.is_empty() {
            return Err("vocab_size, embed_dim, and layer count must be > 0");
        }
        let expected = vocab_size.checked_mul(embed_dim).ok_or("embed overflow")?;
        if embeddings.len() != expected || embeddings.iter().any(|val| !val.is_finite()) {
            return Err("invalid or non-finite embedding table");
        }
        let mut expected_in = embed_dim;
        for layer in &layers {
            if layer.input_proj.in_dim() != expected_in {
                return Err("LSTM layer input_dim mismatch");
            }
            expected_in = layer.hidden_dim;
        }
        Ok(Self {
            embeddings,
            vocab_size,
            embed_dim,
            layers,
        })
    }

    /// Create a zero-initialized [`LstmState`] matching the predictor's layers.
    #[must_use]
    pub fn init_state(&self) -> LstmState {
        let h: Vec<Vec<f32>> = self
            .layers
            .iter()
            .map(|layer| vec![0.0_f32; layer.hidden_dim])
            .collect();
        LstmState { c: h.clone(), h }
    }

    /// Run one autoregressive predictor step for `token_id`.
    /// # Errors
    /// Fails if `token_id` is out of range or `state` layer count mismatches.
    pub fn step(
        &self,
        token_id: u32,
        state: &LstmState,
    ) -> Result<(Vec<f32>, LstmState), &'static str> {
        let token_idx = usize::try_from(token_id).map_err(|_| "token_id out of range")?;
        if token_idx >= self.vocab_size {
            return Err("token_id exceeds vocab_size");
        }
        if state.h.len() != self.layers.len() || state.c.len() != self.layers.len() {
            return Err("LstmState layer count mismatch");
        }
        let start = token_idx * self.embed_dim;
        let mut act = self
            .embeddings
            .get(start..start + self.embed_dim)
            .ok_or("embedding lookup out of bounds")?
            .to_vec();
        let (mut next_h, mut next_c) = (Vec::new(), Vec::new());
        for (idx, layer) in self.layers.iter().enumerate() {
            let (layer_h, layer_c) = layer.step(&act, &state.h[idx], &state.c[idx])?;
            act.clone_from(&layer_h);
            next_h.push(layer_h);
            next_c.push(layer_c);
        }
        let next_state = LstmState {
            h: next_h,
            c: next_c,
        };
        Ok((act, next_state))
    }
}

fn sigmoid(val: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-val.clamp(-88.0, 88.0)))
}

fn tanh_f32(val: f32) -> f32 {
    let clamped = val.clamp(-44.0, 44.0);
    let exp_neg = exp_f32(-2.0 * f32::from_bits(clamped.to_bits() & 0x7FFF_FFFF));
    let sign = if clamped < 0.0 { -1.0 } else { 1.0 };
    sign * (1.0 - exp_neg) / (1.0 + exp_neg)
}

#[cfg(feature = "std")]
fn exp_f32(val: f32) -> f32 {
    val.exp()
}

#[cfg(not(feature = "std"))]
fn exp_f32(val: f32) -> f32 {
    let scaled = val * core::f32::consts::LOG2_E;
    let bias = if scaled >= 0.0 { 0.5 } else { -0.5 };
    #[allow(clippy::cast_possible_truncation)]
    let pow_k = ((scaled + bias) as i32).clamp(-126, 127);
    let rem = val - f32::from(i8::try_from(pow_k).unwrap_or(0)) * core::f32::consts::LN_2;
    let poly = 1.0 + rem * (1.0 + rem * (0.5 + rem * (1.0 / 6.0 + rem / 24.0)));
    f32::from_bits(u32::try_from(pow_k + 127).unwrap_or(127) << 23) * poly
}
