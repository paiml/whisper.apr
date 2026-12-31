//! Real-checkpoint weight loader: `APR2_TDT` [`ParakeetAprBundle`] -> [`ParakeetTdtModel`].
//!
//! Supports official HuggingFace `nvidia/parakeet-tdt-0.6b-v3` (`ParakeetForTDT`)
//! checkpoints converted into `APR2_TDT` v1/v2 bundles (FP32 or group-32 INT4).

use std::collections::HashMap;

use crate::audio::nemo_mel::NemoMelConfig;
use crate::format::parakeet_apr_io::{
    read_parakeet_apr_bytes, PackedInt4Tensor as IoInt4Tensor, ParakeetAprBundle,
};
use crate::format::parakeet_convert::{dequantize_group32_int4, PackedInt4Tensor as ConvInt4};
use crate::format::parakeet_safetensors::ParakeetVocab;
use crate::model::fastconformer::{
    BatchNorm1dWeights, Conv2dStageWeights, ConvModuleWeights, ConvSubsamplingWeights,
    DwSepConv2dWeights, FastConformerBlockWeights, FastConformerConfig, FastConformerEncoder,
    FastConformerEncoderWeights, FeedForwardWeights, LayerNormWeights, LinearWeights,
    SelfAttentionWeights,
};

use super::int4_linear::Int4LinearBlock;
use super::joint::{LstmLayer, LstmPredictor, TdtJointNetwork};
use super::parakeet_runtime::{ParakeetTdtModel, DEFAULT_BUCKET_MULTIPLE};
use super::TransducerConfig;

const BATCH_NORM_EPS: f32 = 1e-5;
const INT4_GROUP_SIZE: usize = 32;

enum OwnedTensor {
    F32(Vec<usize>, Vec<f32>),
    Int4(IoInt4Tensor),
}

struct TensorIndex {
    map: HashMap<String, OwnedTensor>,
}

impl TensorIndex {
    fn from_bundle(bundle: ParakeetAprBundle) -> (Self, Vec<String>) {
        let mut map = HashMap::with_capacity(bundle.f32_tensors.len() + bundle.int4_tensors.len());
        for (name, shape, values) in bundle.f32_tensors {
            map.insert(name, OwnedTensor::F32(shape, values));
        }
        for (name, packed) in bundle.int4_tensors {
            map.insert(name, OwnedTensor::Int4(packed));
        }
        (Self { map }, bundle.vocab)
    }

    fn take_f32(&mut self, name: &str) -> Result<Vec<f32>, &'static str> {
        match self.map.remove(name).ok_or("missing Parakeet tensor")? {
            OwnedTensor::F32(_, vals) => Ok(vals),
            OwnedTensor::Int4(packed) => {
                let conv = ConvInt4 {
                    shape: packed.shape,
                    group_size: packed.group_size,
                    scales: packed.scales,
                    data: packed.data,
                };
                dequantize_group32_int4(&conv)
            }
        }
    }

    fn take_opt_f32(&mut self, name: &str, default_len: usize) -> Result<Vec<f32>, &'static str> {
        if self.map.contains_key(name) {
            self.take_f32(name)
        } else {
            Ok(vec![0.0_f32; default_len])
        }
    }

    fn get_shape(&self, name: &str) -> Result<&[usize], &'static str> {
        match self.map.get(name).ok_or("missing Parakeet tensor")? {
            OwnedTensor::F32(shape, _) => Ok(shape),
            OwnedTensor::Int4(packed) => Ok(&packed.shape),
        }
    }

    fn layer_norm(&mut self, prefix: &str) -> Result<LayerNormWeights, &'static str> {
        Ok(LayerNormWeights {
            weight: self.take_f32(&format!("{prefix}.weight"))?,
            bias: self.take_f32(&format!("{prefix}.bias"))?,
        })
    }

    fn linear(
        &mut self,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<LinearWeights, &'static str> {
        let weight_key = format!("{prefix}.weight");
        let bias_key = format!("{prefix}.bias");
        if matches!(
            self.map.get(weight_key.as_str()),
            Some(OwnedTensor::Int4(p)) if p.group_size == 0
        ) {
            return Err("invalid INT4 group_size");
        }
        let is_aligned_int4 = matches!(
            self.map.get(weight_key.as_str()),
            Some(OwnedTensor::Int4(p))
                if p.group_size != 0 && in_dim % p.group_size == 0 && in_dim % 2 == 0
        );
        if is_aligned_int4 {
            let Some(OwnedTensor::Int4(packed)) = self.map.remove(weight_key.as_str()) else {
                return Err("missing Parakeet tensor");
            };
            let opt_bias = if self.map.contains_key(bias_key.as_str()) {
                Some(self.take_f32(&bias_key)?)
            } else {
                None
            };
            let block = Int4LinearBlock::from_packed_flat_owned(
                packed.data,
                packed.scales,
                opt_bias,
                out_dim,
                in_dim,
                packed.group_size,
            )?;
            return Ok(LinearWeights::from_int4(block));
        }
        Ok(LinearWeights {
            weight: self.take_f32(&weight_key)?,
            bias: self.take_opt_f32(&bias_key, out_dim)?,
            in_dim,
            out_dim,
            int4: None,
        })
    }

    fn int4_linear(
        &mut self,
        weight_key: &str,
        bias_key: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Int4LinearBlock, &'static str> {
        let bias = self.take_f32(bias_key)?;
        if matches!(
            self.map.get(weight_key),
            Some(OwnedTensor::Int4(p)) if p.group_size == 0
        ) {
            return Err("invalid INT4 group_size");
        }
        let is_aligned_int4 = matches!(
            self.map.get(weight_key),
            Some(OwnedTensor::Int4(p))
                if p.group_size != 0 && in_dim % p.group_size == 0 && in_dim % 2 == 0
        );
        if is_aligned_int4 {
            let Some(OwnedTensor::Int4(packed)) = self.map.remove(weight_key) else {
                return Err("missing Parakeet tensor");
            };
            return Int4LinearBlock::from_packed_flat_owned(
                packed.data,
                packed.scales,
                Some(bias),
                out_dim,
                in_dim,
                packed.group_size,
            );
        }
        let weight = self.take_f32(weight_key)?;
        Int4LinearBlock::from_f32(&weight, Some(&bias), out_dim, in_dim, INT4_GROUP_SIZE)
    }
}

/// Permute subsampling linear projection columns from PyTorch `[C, F]` to
/// `ConvSubsampling8x`'s `[F, C]` NHWC flatten order.
pub(crate) fn permute_cf_to_fc_columns(
    weight: &[f32],
    out_dim: usize,
    conv_ch: usize,
    freq_out: usize,
) -> Result<Vec<f32>, &'static str> {
    let in_dim = conv_ch
        .checked_mul(freq_out)
        .ok_or("subsampling projection in_dim overflow")?;
    let expected = out_dim
        .checked_mul(in_dim)
        .ok_or("subsampling projection size overflow")?;
    if weight.len() != expected {
        return Err("subsampling linear weight length mismatch");
    }
    let mut permuted = vec![0.0_f32; expected];
    for row in 0..out_dim {
        let src_base = row * in_dim;
        let dst_base = row * in_dim;
        for c in 0..conv_ch {
            for f in 0..freq_out {
                permuted[dst_base + f * conv_ch + c] = weight[src_base + c * freq_out + f];
            }
        }
    }
    Ok(permuted)
}

fn load_subsampling(
    idx: &mut TensorIndex,
    cfg: FastConformerConfig,
) -> Result<ConvSubsamplingWeights, &'static str> {
    let p = "parakeet.encoder.subsampling";
    let conv_ch = cfg.d_model.min(256);
    let freq_out = cfg.n_mels.div_ceil(8);
    let proj_in = conv_ch * freq_out;

    let stage0 = Conv2dStageWeights {
        in_channels: 1,
        out_channels: conv_ch,
        weight: idx.take_f32(&format!("{p}.layers.0.weight"))?,
        bias: idx.take_f32(&format!("{p}.layers.0.bias"))?,
    };
    let stage1 = DwSepConv2dWeights {
        in_channels: conv_ch,
        out_channels: conv_ch,
        dw_weight: idx.take_f32(&format!("{p}.layers.2.weight"))?,
        dw_bias: idx.take_f32(&format!("{p}.layers.2.bias"))?,
        pw: idx.linear(&format!("{p}.layers.3"), conv_ch, conv_ch)?,
    };
    let stage2 = DwSepConv2dWeights {
        in_channels: conv_ch,
        out_channels: conv_ch,
        dw_weight: idx.take_f32(&format!("{p}.layers.5.weight"))?,
        dw_bias: idx.take_f32(&format!("{p}.layers.5.bias"))?,
        pw: idx.linear(&format!("{p}.layers.6"), conv_ch, conv_ch)?,
    };
    let raw_linear = idx.take_f32(&format!("{p}.linear.weight"))?;
    let out_proj = LinearWeights {
        weight: permute_cf_to_fc_columns(&raw_linear, cfg.d_model, conv_ch, freq_out)?,
        bias: idx.take_f32(&format!("{p}.linear.bias"))?,
        in_dim: proj_in,
        out_dim: cfg.d_model,
        int4: None,
    };
    Ok(ConvSubsamplingWeights {
        stage0,
        stage1,
        stage2,
        out_proj,
    })
}

fn load_block(
    idx: &mut TensorIndex,
    layer: usize,
    cfg: FastConformerConfig,
) -> Result<FastConformerBlockWeights, &'static str> {
    let p = format!("parakeet.encoder.layers.{layer}");
    let dim = cfg.d_model;
    let d_ff = dim * cfg.ff_mult;

    let ffn1 = FeedForwardWeights {
        norm: idx.layer_norm(&format!("{p}.norm_feed_forward1"))?,
        up_proj: idx.linear(&format!("{p}.feed_forward1.linear1"), dim, d_ff)?,
        down_proj: idx.linear(&format!("{p}.feed_forward1.linear2"), d_ff, dim)?,
    };
    let attn = SelfAttentionWeights {
        norm: idx.layer_norm(&format!("{p}.norm_self_att"))?,
        q_proj: idx.linear(&format!("{p}.self_attn.q_proj"), dim, dim)?,
        k_proj: idx.linear(&format!("{p}.self_attn.k_proj"), dim, dim)?,
        v_proj: idx.linear(&format!("{p}.self_attn.v_proj"), dim, dim)?,
        pos_proj: idx.linear(&format!("{p}.self_attn.relative_k_proj"), dim, dim)?,
        out_proj: idx.linear(&format!("{p}.self_attn.o_proj"), dim, dim)?,
        pos_bias_u: idx.take_f32(&format!("{p}.self_attn.bias_u"))?,
        pos_bias_v: idx.take_f32(&format!("{p}.self_attn.bias_v"))?,
    };
    let conv = ConvModuleWeights {
        pre_norm: idx.layer_norm(&format!("{p}.norm_conv"))?,
        pw_in: idx.linear(&format!("{p}.conv.pointwise_conv1"), dim, dim * 2)?,
        dw_weight: idx.take_f32(&format!("{p}.conv.depthwise_conv.weight"))?,
        dw_bias: idx.take_opt_f32(&format!("{p}.conv.depthwise_conv.bias"), dim)?,
        batch_norm: BatchNorm1dWeights {
            weight: idx.take_f32(&format!("{p}.conv.norm.weight"))?,
            bias: idx.take_f32(&format!("{p}.conv.norm.bias"))?,
            running_mean: idx.take_f32(&format!("{p}.conv.norm.running_mean"))?,
            running_var: idx.take_f32(&format!("{p}.conv.norm.running_var"))?,
            eps: BATCH_NORM_EPS,
        },
        pw_out: idx.linear(&format!("{p}.conv.pointwise_conv2"), dim, dim)?,
    };
    let ffn2 = FeedForwardWeights {
        norm: idx.layer_norm(&format!("{p}.norm_feed_forward2"))?,
        up_proj: idx.linear(&format!("{p}.feed_forward2.linear1"), dim, d_ff)?,
        down_proj: idx.linear(&format!("{p}.feed_forward2.linear2"), d_ff, dim)?,
    };
    let final_norm = idx.layer_norm(&format!("{p}.norm_out"))?;
    Ok(FastConformerBlockWeights {
        ffn1,
        attn,
        conv,
        ffn2,
        final_norm,
    })
}

fn load_predictor(idx: &mut TensorIndex) -> Result<(LstmPredictor, usize, usize), &'static str> {
    let [vocab_size, pred_dim] = *idx.get_shape("parakeet.predictor.embedding.weight")? else {
        return Err("predictor embedding weight must be 2D");
    };
    let embeddings = idx.take_f32("parakeet.predictor.embedding.weight")?;
    let gate_dim = pred_dim
        .checked_mul(4)
        .ok_or("predictor gate dim overflow")?;
    let mut layers = Vec::with_capacity(2);
    for layer_idx in 0..2 {
        let inp = idx.int4_linear(
            &format!("parakeet.predictor.lstm.weight_ih_l{layer_idx}"),
            &format!("parakeet.predictor.lstm.bias_ih_l{layer_idx}"),
            gate_dim,
            pred_dim,
        )?;
        let hid = idx.int4_linear(
            &format!("parakeet.predictor.lstm.weight_hh_l{layer_idx}"),
            &format!("parakeet.predictor.lstm.bias_hh_l{layer_idx}"),
            gate_dim,
            pred_dim,
        )?;
        layers.push(LstmLayer::new(inp, hid)?);
    }
    let predictor = LstmPredictor::new(embeddings, vocab_size, pred_dim, layers)?;
    Ok((predictor, vocab_size, pred_dim))
}

fn load_joint(
    idx: &mut TensorIndex,
    enc_dim: usize,
    pred_dim: usize,
    vocab_size: usize,
    num_durations: usize,
) -> Result<TdtJointNetwork, &'static str> {
    let [joint_dim, shape_enc_in] = *idx.get_shape("parakeet.joint.enc_proj.weight")? else {
        return Err("joint enc_proj weight must be 2D");
    };
    if shape_enc_in != enc_dim {
        return Err("joint enc_proj in_dim mismatch");
    }
    let enc_proj = idx.int4_linear(
        "parakeet.joint.enc_proj.weight",
        "parakeet.joint.enc_proj.bias",
        joint_dim,
        enc_dim,
    )?;
    let pred_proj = idx.int4_linear(
        "parakeet.joint.pred_proj.weight",
        "parakeet.joint.pred_proj.bias",
        joint_dim,
        pred_dim,
    )?;
    let out_dim = vocab_size
        .checked_add(num_durations)
        .ok_or("joint out_dim overflow")?;
    let out_proj = idx.int4_linear(
        "parakeet.joint.head.weight",
        "parakeet.joint.head.bias",
        out_dim,
        joint_dim,
    )?;
    TdtJointNetwork::new(enc_proj, pred_proj, out_proj, vocab_size, num_durations)
}

impl ParakeetTdtModel {
    /// Reconstruct a trained [`ParakeetTdtModel`] by consuming an `APR2_TDT` bundle
    /// with zero tensor buffer cloning.
    ///
    /// # Errors
    /// Returns an error if required tensors are missing, shapes mismatch, or any weight is invalid.
    pub fn from_apr_bundle_owned(bundle: ParakeetAprBundle) -> Result<Self, &'static str> {
        let (mut idx, vocab) = TensorIndex::from_bundle(bundle);
        let enc_cfg = FastConformerConfig::parakeet_tdt_06b_v3();
        let subsampling = load_subsampling(&mut idx, enc_cfg)?;
        let mut layers = Vec::with_capacity(enc_cfg.n_layers);
        for layer_i in 0..enc_cfg.n_layers {
            layers.push(load_block(&mut idx, layer_i, enc_cfg)?);
        }
        let dummy_norm = LayerNormWeights {
            weight: vec![1.0; enc_cfg.d_model],
            bias: vec![0.0; enc_cfg.d_model],
        };
        let enc_weights = FastConformerEncoderWeights {
            subsampling,
            layers,
            final_norm: dummy_norm,
        };
        let encoder =
            FastConformerEncoder::from_weights_with_final_norm(enc_cfg, enc_weights, false)?;
        let (predictor, vocab_size, pred_dim) = load_predictor(&mut idx)?;
        let dec_cfg = TransducerConfig {
            vocab_size,
            blank_id: u32::try_from(vocab_size.saturating_sub(1))
                .map_err(|_| "blank_id exceeds u32")?,
            ..TransducerConfig::parakeet_tdt_v3()
        };
        let joint = load_joint(
            &mut idx,
            enc_cfg.d_model,
            pred_dim,
            vocab_size,
            dec_cfg.durations.len(),
        )?;
        let mut model = Self::new(
            NemoMelConfig::parakeet_128(),
            encoder,
            predictor,
            joint,
            dec_cfg,
            DEFAULT_BUCKET_MULTIPLE,
        )?;
        if !vocab.is_empty() {
            model = model.with_vocab(ParakeetVocab::from_pieces(vocab)?);
        }
        Ok(model)
    }

    /// Reconstruct a trained [`ParakeetTdtModel`] from a borrowed `APR2_TDT` bundle.
    ///
    /// # Errors
    /// Returns an error if required tensors are missing, shapes mismatch, or any weight is invalid.
    pub fn from_apr_bundle(bundle: &ParakeetAprBundle) -> Result<Self, &'static str> {
        Self::from_apr_bundle_owned(bundle.clone())
    }

    /// Deserialize an `APR2_TDT` binary buffer and construct a trained [`ParakeetTdtModel`]
    /// with zero duplicate tensor copies.
    ///
    /// # Errors
    /// Returns an error if checksum/header validation fails or model weights are invalid.
    pub fn load_from_apr(bytes: &[u8]) -> Result<Self, &'static str> {
        let bundle = read_parakeet_apr_bytes(bytes)?;
        Self::from_apr_bundle_owned(bundle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permute_cf_to_fc_columns_maps_channel_freq_correctly() {
        // out_dim=1, conv_ch=2, freq_out=3
        // Source [C=2, F=3]: [c0f0, c0f1, c0f2, c1f0, c1f1, c1f2]
        let src = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let dst = permute_cf_to_fc_columns(&src, 1, 2, 3).expect("permute");
        // Expected [F=3, C=2]: [c0f0, c1f0, c0f1, c1f1, c0f2, c1f2]
        assert_eq!(dst, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn zero_group_size_int4_tensor_fails_closed_without_panic() {
        use crate::format::parakeet_apr_io::ParakeetAprMetadata;

        let bundle = ParakeetAprBundle {
            metadata: ParakeetAprMetadata {
                arch: "parakeet-tdt-0.6b-v3".into(),
                license: "CC-BY-4.0".into(),
                attribution: "test".into(),
                quant: "int4".into(),
                num_tensors: 2,
            },
            f32_tensors: vec![("layer.bias".into(), vec![4], vec![0.0_f32; 4])],
            int4_tensors: vec![(
                "layer.weight".into(),
                IoInt4Tensor {
                    shape: vec![4, 4],
                    group_size: 0,
                    scales: vec![1.0],
                    data: vec![0_u8; 8],
                },
            )],
            vocab: Vec::new(),
        };
        let (mut idx1, _) = TensorIndex::from_bundle(bundle.clone());
        assert!(idx1.linear("layer", 4, 4).is_err());
        let (mut idx2, _) = TensorIndex::from_bundle(bundle);
        assert!(idx2
            .int4_linear("layer.weight", "layer.bias", 4, 4)
            .is_err());
    }
}
