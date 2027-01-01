//! Tensor name mappings from HuggingFace SafeTensors conventions to internal APR2 names.

/// Weight name mapping from HuggingFace to internal format
#[derive(Debug, Clone)]
pub struct WeightMapping {
    /// HuggingFace tensor name pattern
    pub hf_pattern: String,
    /// Internal tensor name pattern
    pub internal_pattern: String,
}

impl WeightMapping {
    /// Create a new weight mapping
    #[must_use]
    pub fn new(hf: impl Into<String>, internal: impl Into<String>) -> Self {
        Self {
            hf_pattern: hf.into(),
            internal_pattern: internal.into(),
        }
    }
}

/// LFM2 weight mappings from HuggingFace naming convention
#[must_use]
pub fn lfm2_weight_mappings() -> Vec<WeightMapping> {
    vec![
        WeightMapping::new("model.embed_tokens.weight", "embed.weight"),
        WeightMapping::new("model.norm.weight", "norm.weight"),
        WeightMapping::new("lm_head.weight", "lm_head.weight"),
    ]
}

/// Map an LFM2 layer suffix (`self_attn.*`, `mlp.*`, layernorms, conv) to internal naming.
fn map_lfm2_layer_suffix(suffix: &str) -> &str {
    match suffix {
        "self_attn.q_proj.weight" => "attn.q.weight",
        "self_attn.k_proj.weight" => "attn.k.weight",
        "self_attn.v_proj.weight" => "attn.v.weight",
        "self_attn.o_proj.weight" => "attn.o.weight",
        "self_attn.q_proj.bias" => "attn.q.bias",
        "self_attn.k_proj.bias" => "attn.k.bias",
        "self_attn.v_proj.bias" => "attn.v.bias",
        "self_attn.o_proj.bias" => "attn.o.bias",
        "mlp.gate_proj.weight" => "ffn.gate.weight",
        "mlp.up_proj.weight" => "ffn.up.weight",
        "mlp.down_proj.weight" => "ffn.down.weight",
        "mlp.gate_proj.bias" => "ffn.gate.bias",
        "mlp.up_proj.bias" => "ffn.up.bias",
        "mlp.down_proj.bias" => "ffn.down.bias",
        "input_layernorm.weight" => "ln1.weight",
        "post_attention_layernorm.weight" => "ln2.weight",
        "input_layernorm.bias" => "ln1.bias",
        "post_attention_layernorm.bias" => "ln2.bias",
        "conv.weight" => "conv.weight",
        "conv.bias" => "conv.bias",
        other => other,
    }
}

/// Convert HuggingFace tensor name to internal format
///
/// # Examples
///
/// ```rust,ignore
/// let internal = map_tensor_name("model.layers.0.self_attn.q_proj.weight");
/// assert_eq!(internal, "layers.0.attn.q.weight");
/// ```
#[must_use]
pub fn map_tensor_name(hf_name: &str) -> String {
    match hf_name {
        "model.embed_tokens.weight" => return "embed.weight".to_string(),
        "model.norm.weight" => return "norm.weight".to_string(),
        "lm_head.weight" => return "lm_head.weight".to_string(),
        _ => {}
    }

    if let Some((layer_num, suffix)) = split_layer_suffix(hf_name, "model.layers.") {
        let mapped_suffix = map_lfm2_layer_suffix(suffix);
        return format!("layers.{layer_num}.{mapped_suffix}");
    }

    hf_name.to_string()
}

/// Convert Moonshine HuggingFace tensor name to internal format
///
/// Maps 160 tensor names from `usefulsensors/moonshine-*` SafeTensors to
/// the internal naming used by `core_generated.rs` weight loading.
#[must_use]
pub fn map_moonshine_tensor_name(hf_name: &str) -> String {
    if let Some(mapped) = map_moonshine_direct(hf_name) {
        return mapped;
    }

    if let Some((layer_num, suffix)) = split_layer_suffix(hf_name, "model.encoder.layers.") {
        let mapped = map_moonshine_encoder_suffix(suffix);
        return format!("encoder.blocks.{layer_num}.{mapped}");
    }

    if let Some((layer_num, suffix)) = split_layer_suffix(hf_name, "model.decoder.layers.") {
        let mapped = map_moonshine_decoder_suffix(suffix);
        return format!("decoder.blocks.{layer_num}.{mapped}");
    }

    hf_name.to_string()
}

/// Direct (non-layer) Moonshine tensor name mappings.
fn map_moonshine_direct(hf_name: &str) -> Option<String> {
    let mapped = match hf_name {
        "model.encoder.conv1.weight" => "encoder.conv1.weight",
        "model.encoder.conv2.weight" => "encoder.conv2.weight",
        "model.encoder.conv2.bias" => "encoder.conv2.bias",
        "model.encoder.conv3.weight" => "encoder.conv3.weight",
        "model.encoder.conv3.bias" => "encoder.conv3.bias",
        "model.encoder.groupnorm.weight" => "encoder.groupnorm.weight",
        "model.encoder.groupnorm.bias" => "encoder.groupnorm.bias",
        "model.encoder.layer_norm.weight" => "encoder.layer_norm.weight",
        "model.decoder.embed_tokens.weight" => "decoder.token_embedding.weight",
        "model.decoder.norm.weight" => "decoder.ln_post.weight",
        "proj_out.weight" => "decoder.proj_out.weight",
        _ => return None,
    };
    Some(mapped.into())
}

/// Split `prefix{layer_num}.{suffix}` into `(layer_num, suffix)`.
fn split_layer_suffix<'a>(name: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let rest = name.strip_prefix(prefix)?;
    let dot_pos = rest.find('.')?;
    Some((&rest[..dot_pos], &rest[dot_pos + 1..]))
}

/// Map Moonshine encoder layer suffix to internal naming.
fn map_moonshine_encoder_suffix(suffix: &str) -> &str {
    match suffix {
        "input_layernorm.weight" => "ln1.weight",
        "self_attn.q_proj.weight" => "attn.q.weight",
        "self_attn.k_proj.weight" => "attn.k.weight",
        "self_attn.v_proj.weight" => "attn.v.weight",
        "self_attn.o_proj.weight" => "attn.o.weight",
        "post_attention_layernorm.weight" => "ln2.weight",
        "mlp.fc1.weight" => "ffn.fc1.weight",
        "mlp.fc1.bias" => "ffn.fc1.bias",
        "mlp.fc2.weight" => "ffn.fc2.weight",
        "mlp.fc2.bias" => "ffn.fc2.bias",
        other => other,
    }
}

/// Map Moonshine decoder layer suffix to internal naming.
fn map_moonshine_decoder_suffix(suffix: &str) -> &str {
    match suffix {
        "input_layernorm.weight" => "ln1.weight",
        "self_attn.q_proj.weight" => "attn.q.weight",
        "self_attn.k_proj.weight" => "attn.k.weight",
        "self_attn.v_proj.weight" => "attn.v.weight",
        "self_attn.o_proj.weight" => "attn.o.weight",
        "post_attention_layernorm.weight" => "ln_cross.weight",
        "encoder_attn.q_proj.weight" => "cross_attn.q.weight",
        "encoder_attn.k_proj.weight" => "cross_attn.k.weight",
        "encoder_attn.v_proj.weight" => "cross_attn.v.weight",
        "encoder_attn.o_proj.weight" => "cross_attn.o.weight",
        "final_layernorm.weight" => "ln2.weight",
        "mlp.fc1.weight" => "ffn.fc1.weight",
        "mlp.fc1.bias" => "ffn.fc1.bias",
        "mlp.fc2.weight" => "ffn.fc2.weight",
        "mlp.fc2.bias" => "ffn.fc2.bias",
        other => other,
    }
}
