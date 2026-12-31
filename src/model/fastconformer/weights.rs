//! Validated weight structs for loading trained FastConformer parameters (`WAPR-TDT-001`).

const KERNEL_AREA: usize = 9;

pub(crate) fn check_finite(slice: &[f32], msg: &'static str) -> Result<(), &'static str> {
    if slice.iter().all(|val| val.is_finite()) {
        Ok(())
    } else {
        Err(msg)
    }
}

/// Dense linear projection weights (`[out_dim, in_dim]`) and bias (`[out_dim]`),
/// optionally backed by a packed INT4 block (zero FP32 weight expansion in RAM).
#[derive(Debug, Clone)]
pub struct LinearWeights {
    /// Row-major weight matrix of length `out_dim * in_dim` (empty when `int4` is `Some`).
    pub weight: Vec<f32>,
    /// Bias vector of length `out_dim` (empty when `int4` is `Some`).
    pub bias: Vec<f32>,
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Optional packed INT4 weight block (takes precedence over `weight`/`bias`).
    #[cfg(feature = "std")]
    pub int4: Option<crate::model::transducer::int4_linear::Int4LinearBlock>,
}

impl LinearWeights {
    /// Construct packed INT4 linear weights with zero FP32 weight allocation.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn from_int4(block: crate::model::transducer::int4_linear::Int4LinearBlock) -> Self {
        let in_dim = block.in_dim();
        let out_dim = block.out_dim();
        Self {
            weight: Vec::new(),
            bias: Vec::new(),
            in_dim,
            out_dim,
            int4: Some(block),
        }
    }

    /// Validate dimensions and finiteness against expected `(exp_in, exp_out)`.
    pub fn validate(&self, exp_in: usize, exp_out: usize) -> Result<(), &'static str> {
        if self.in_dim == 0 || self.out_dim == 0 {
            return Err("linear layer dimensions must be > 0");
        }
        if self.in_dim != exp_in || self.out_dim != exp_out {
            return Err("linear layer dimension mismatch");
        }
        #[cfg(feature = "std")]
        if let Some(ref block) = self.int4 {
            if block.in_dim() != exp_in || block.out_dim() != exp_out {
                return Err("packed INT4 linear layer dimension mismatch");
            }
            return Ok(());
        }
        let expected = self
            .out_dim
            .checked_mul(self.in_dim)
            .ok_or("linear weight size overflow")?;
        if self.weight.len() != expected || self.bias.len() != self.out_dim {
            return Err("linear weight or bias length mismatch");
        }
        check_finite(&self.weight, "non-finite linear weight")?;
        check_finite(&self.bias, "non-finite linear bias")
    }
}

/// Layer normalization affine parameters (`[dim]`).
#[derive(Debug, Clone)]
pub struct LayerNormWeights {
    /// Scale weights (`gamma`) of length `dim`.
    pub weight: Vec<f32>,
    /// Shift biases (`beta`) of length `dim`.
    pub bias: Vec<f32>,
}

impl LayerNormWeights {
    /// Validate length and finiteness against `dim`.
    pub fn validate(&self, dim: usize) -> Result<(), &'static str> {
        if dim == 0 || self.weight.len() != dim || self.bias.len() != dim {
            return Err("layer norm parameter length mismatch");
        }
        check_finite(&self.weight, "non-finite layer norm weight")?;
        check_finite(&self.bias, "non-finite layer norm bias")
    }
}

/// BatchNorm1d inference parameters (affine + running statistics).
#[derive(Debug, Clone)]
pub struct BatchNorm1dWeights {
    /// Affine scale (`gamma`) of length `dim`.
    pub weight: Vec<f32>,
    /// Affine shift (`beta`) of length `dim`.
    pub bias: Vec<f32>,
    /// Running channel mean of length `dim`.
    pub running_mean: Vec<f32>,
    /// Running channel variance (`>= 0.0`) of length `dim`.
    pub running_var: Vec<f32>,
    /// Numerical stability epsilon (`> 0.0`).
    pub eps: f32,
}

impl BatchNorm1dWeights {
    /// Validate lengths, finiteness, `running_var >= 0.0`, and `eps > 0.0`.
    pub fn validate(&self, dim: usize) -> Result<(), &'static str> {
        let len_ok = dim > 0
            && self.weight.len() == dim
            && self.bias.len() == dim
            && self.running_mean.len() == dim
            && self.running_var.len() == dim;
        if !len_ok {
            return Err("batch norm parameter length mismatch");
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err("batch norm eps must be finite and > 0");
        }
        check_finite(&self.weight, "non-finite batch norm weight")?;
        check_finite(&self.bias, "non-finite batch norm bias")?;
        check_finite(&self.running_mean, "non-finite batch norm running_mean")?;
        if !self
            .running_var
            .iter()
            .all(|&var| var.is_finite() && var >= 0.0)
        {
            return Err("batch norm running_var must be finite and >= 0");
        }
        Ok(())
    }
}

/// Standard 2D convolution stage weights (`k=3, s=2, p=1`, shape `[out_ch, in_ch, 3, 3]`).
#[derive(Debug, Clone)]
pub struct Conv2dStageWeights {
    /// Input channel count.
    pub in_channels: usize,
    /// Output channel count.
    pub out_channels: usize,
    /// Row-major weights of length `out_channels * in_channels * 9`.
    pub weight: Vec<f32>,
    /// Output channel biases of length `out_channels`.
    pub bias: Vec<f32>,
}

impl Conv2dStageWeights {
    /// Validate channels, weight length, and finiteness.
    pub fn validate(&self, exp_in: usize, exp_out: usize) -> Result<(), &'static str> {
        if self.in_channels == 0 || self.out_channels == 0 {
            return Err("conv2d channels must be > 0");
        }
        if self.in_channels != exp_in || self.out_channels != exp_out {
            return Err("conv2d channel mismatch");
        }
        let expected = self
            .out_channels
            .checked_mul(self.in_channels)
            .and_then(|val| val.checked_mul(KERNEL_AREA))
            .ok_or("conv2d weight size overflow")?;
        if self.weight.len() != expected || self.bias.len() != self.out_channels {
            return Err("conv2d weight or bias length mismatch");
        }
        check_finite(&self.weight, "non-finite conv2d weight")?;
        check_finite(&self.bias, "non-finite conv2d bias")
    }
}

/// Depthwise-separable 2D convolution stage weights (`k=3, s=2, p=1` + pointwise linear).
#[derive(Debug, Clone)]
pub struct DwSepConv2dWeights {
    /// Input channel count.
    pub in_channels: usize,
    /// Output channel count.
    pub out_channels: usize,
    /// Depthwise 3x3 weights of length `in_channels * 9`.
    pub dw_weight: Vec<f32>,
    /// Depthwise biases of length `in_channels`.
    pub dw_bias: Vec<f32>,
    /// Pointwise projection (`in_channels -> out_channels`).
    pub pw: LinearWeights,
}

impl DwSepConv2dWeights {
    /// Validate depthwise and pointwise weights.
    pub fn validate(&self, exp_in: usize, exp_out: usize) -> Result<(), &'static str> {
        if self.in_channels == 0 || self.out_channels == 0 {
            return Err("dwsep conv2d channels must be > 0");
        }
        if self.in_channels != exp_in || self.out_channels != exp_out {
            return Err("dwsep conv2d channel mismatch");
        }
        let expected = self
            .in_channels
            .checked_mul(KERNEL_AREA)
            .ok_or("dwsep weight size overflow")?;
        if self.dw_weight.len() != expected || self.dw_bias.len() != self.in_channels {
            return Err("dwsep depthwise weight or bias length mismatch");
        }
        check_finite(&self.dw_weight, "non-finite dwsep depthwise weight")?;
        check_finite(&self.dw_bias, "non-finite dwsep depthwise bias")?;
        self.pw.validate(self.in_channels, self.out_channels)
    }
}

/// Complete weights for [`super::ConvSubsampling8x`].
#[derive(Debug, Clone)]
pub struct ConvSubsamplingWeights {
    /// Stage 0 standard `Conv2d(1, conv_ch, k=3, s=2, p=1)`.
    pub stage0: Conv2dStageWeights,
    /// Stage 1 depthwise-separable `DwSepConv2d(conv_ch, conv_ch, k=3, s=2, p=1)`.
    pub stage1: DwSepConv2dWeights,
    /// Stage 2 depthwise-separable `DwSepConv2d(conv_ch, conv_ch, k=3, s=2, p=1)`.
    pub stage2: DwSepConv2dWeights,
    /// Output projection (`ceil(n_mels / 8) * conv_ch -> d_model`).
    pub out_proj: LinearWeights,
}

/// Weights for one Macaron feed-forward half-step module.
#[derive(Debug, Clone)]
pub struct FeedForwardWeights {
    /// Pre-norm parameters (`d_model`).
    pub norm: LayerNormWeights,
    /// Up-projection (`d_model -> d_ff`).
    pub up_proj: LinearWeights,
    /// Down-projection (`d_ff -> d_model`).
    pub down_proj: LinearWeights,
}

/// Weights for Transformer-XL relative positional multi-head self-attention.
#[derive(Debug, Clone)]
pub struct SelfAttentionWeights {
    /// Pre-norm parameters (`d_model`).
    pub norm: LayerNormWeights,
    /// Query projection (`d_model -> d_model`).
    pub q_proj: LinearWeights,
    /// Key projection (`d_model -> d_model`).
    pub k_proj: LinearWeights,
    /// Value projection (`d_model -> d_model`).
    pub v_proj: LinearWeights,
    /// Relative position projection (`d_model -> d_model`).
    pub pos_proj: LinearWeights,
    /// Output projection (`d_model -> d_model`).
    pub out_proj: LinearWeights,
    /// Content-dependent positional bias `u` of length `d_model` (`[n_heads, head_dim]`).
    pub pos_bias_u: Vec<f32>,
    /// Position-dependent positional bias `v` of length `d_model` (`[n_heads, head_dim]`).
    pub pos_bias_v: Vec<f32>,
}

/// Weights for the Conformer depthwise convolution module with `BatchNorm1d`.
#[derive(Debug, Clone)]
pub struct ConvModuleWeights {
    /// Pre-norm parameters (`d_model`).
    pub pre_norm: LayerNormWeights,
    /// Pointwise GLU expansion (`d_model -> 2 * d_model`).
    pub pw_in: LinearWeights,
    /// Depthwise 1D convolution weights of length `d_model * conv_kernel`.
    pub dw_weight: Vec<f32>,
    /// Depthwise 1D convolution biases of length `d_model`.
    pub dw_bias: Vec<f32>,
    /// Post-depthwise `BatchNorm1d` parameters (`d_model`).
    pub batch_norm: BatchNorm1dWeights,
    /// Pointwise output projection (`d_model -> d_model`).
    pub pw_out: LinearWeights,
}

/// Complete weights for one [`super::FastConformerBlock`].
#[derive(Debug, Clone)]
pub struct FastConformerBlockWeights {
    /// First Macaron half-step FFN.
    pub ffn1: FeedForwardWeights,
    /// Relative-position multi-head self-attention.
    pub attn: SelfAttentionWeights,
    /// Depthwise convolution module.
    pub conv: ConvModuleWeights,
    /// Second Macaron half-step FFN.
    pub ffn2: FeedForwardWeights,
    /// Post-block layer norm.
    pub final_norm: LayerNormWeights,
}

/// Complete weights for [`super::FastConformerEncoder`].
#[derive(Debug, Clone)]
pub struct FastConformerEncoderWeights {
    /// 8x convolutional subsampling frontend weights.
    pub subsampling: ConvSubsamplingWeights,
    /// Per-layer block weights (`layers.len() == config.n_layers`).
    pub layers: Vec<FastConformerBlockWeights>,
    /// Final encoder layer norm (`d_model`).
    pub final_norm: LayerNormWeights,
}
