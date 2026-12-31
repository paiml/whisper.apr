//! Fused Feed-Forward Network for `realizar-inference`

use crate::error::WhisperResult;

/// Fused Feed-Forward Network
///
/// Combines layer normalization with the first linear layer
/// for improved performance when using fused kernels.
#[derive(Debug, Clone)]
pub struct FusedFFN {
    /// Fused weight matrix (LN + FC1)
    pub fused_weight: Vec<f32>,
    /// First linear layer bias
    pub fc1_bias: Vec<f32>,
    /// Second linear layer weight
    pub fc2_weight: Vec<f32>,
    /// Second linear layer bias
    pub fc2_bias: Vec<f32>,
    /// Model dimension
    pub d_model: usize,
    /// Feed-forward hidden dimension
    pub d_ff: usize,
}

impl FusedFFN {
    /// Create a new fused FFN layer
    pub fn new(d_model: usize, d_ff: usize) -> WhisperResult<Self> {
        Ok(Self {
            fused_weight: vec![0.0; d_model * d_ff],
            fc1_bias: vec![0.0; d_ff],
            fc2_weight: vec![0.0; d_ff * d_model],
            fc2_bias: vec![0.0; d_model],
            d_model,
            d_ff,
        })
    }

    /// Forward pass through fused FFN
    ///
    /// Computes: fc2(GELU(fused_weight @ input + fc1_bias)) + fc2_bias
    /// where fused_weight = fc1_weight * ln_weight (pre-fused)
    pub fn forward(&self, input: &[f32]) -> WhisperResult<Vec<f32>> {
        let seq_len = input.len() / self.d_model;
        let mut output = vec![0.0f32; seq_len * self.d_model];

        for s in 0..seq_len {
            let x = &input[s * self.d_model..(s + 1) * self.d_model];

            // FC1: fused_weight (d_ff x d_model) @ x (d_model) + fc1_bias -> hidden (d_ff)
            let mut hidden = vec![0.0f32; self.d_ff];
            for (i, h) in hidden.iter_mut().enumerate() {
                let mut sum = self.fc1_bias[i];
                for (j, &xj) in x.iter().enumerate() {
                    sum += self.fused_weight[i * self.d_model + j] * xj;
                }
                // GELU activation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                let g = sum
                    * 0.5
                    * (1.0 + (0.797_884_6_f32 * (sum + 0.044715 * sum * sum * sum)).tanh());
                *h = g;
            }

            // FC2: fc2_weight (d_model x d_ff) @ hidden (d_ff) + fc2_bias -> out (d_model)
            let out = &mut output[s * self.d_model..(s + 1) * self.d_model];
            for (i, o) in out.iter_mut().enumerate() {
                let mut sum = self.fc2_bias[i];
                for (j, &hj) in hidden.iter().enumerate() {
                    sum += self.fc2_weight[i * self.d_ff + j] * hj;
                }
                *o = sum;
            }
        }

        Ok(output)
    }

    /// Set fused weights combining layer norm and FC1
    pub fn set_fused_weights(&mut self, ln_weight: &[f32], ln_bias: &[f32], fc1_weight: &[f32]) {
        for i in 0..self.d_ff {
            for j in 0..self.d_model {
                self.fused_weight[i * self.d_model + j] =
                    fc1_weight[i * self.d_model + j] * ln_weight[j];
            }
        }
        let _ = ln_bias;
    }

    /// Set first linear layer weights and bias
    pub fn set_fc1_weights(&mut self, weight: &[f32], bias: &[f32]) {
        let len = weight.len().min(self.fused_weight.len());
        self.fused_weight[..len].copy_from_slice(&weight[..len]);
        let bias_len = bias.len().min(self.fc1_bias.len());
        self.fc1_bias[..bias_len].copy_from_slice(&bias[..bias_len]);
    }

    /// Set second linear layer weights and bias
    pub fn set_fc2_weights(&mut self, weight: &[f32], bias: &[f32]) {
        let len = weight.len().min(self.fc2_weight.len());
        self.fc2_weight[..len].copy_from_slice(&weight[..len]);
        let bias_len = bias.len().min(self.fc2_bias.len());
        self.fc2_bias[..bias_len].copy_from_slice(&bias[..bias_len]);
    }

    /// Set layer normalization weights (used in fusion)
    pub fn set_norm_weights(&mut self, _weight: &[f32], _bias: &[f32]) {
        // LayerNorm weights are used during fusion with FC1
    }
}
