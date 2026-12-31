//! Dump tensor names from HuggingFace safetensors file
//!
//! Usage: cargo run --release --example dump_hf_tensors -- <path_to_safetensors>

use realizar::safetensors::{SafetensorsDtype, SafetensorsModel};
use std::fs;

fn f16_to_f32(bits: u16) -> f32 {
    // Simple f16 to f32 conversion
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x3ff;

    if exp == 0 {
        // Subnormal or zero
        let val = (frac as f32) / 1024.0 * 2.0_f32.powi(-14);
        if sign == 1 {
            -val
        } else {
            val
        }
    } else if exp == 31 {
        // Inf or NaN
        if frac == 0 {
            if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        } else {
            f32::NAN
        }
    } else {
        // Normal
        let val = (1.0 + (frac as f32) / 1024.0) * 2.0_f32.powi(exp as i32 - 15);
        if sign == 1 {
            -val
        } else {
            val
        }
    }
}

fn get_tensor_mean(model: &SafetensorsModel, name: &str) -> Option<f32> {
    let info = model.tensors.get(name)?;
    let start = info.data_offsets[0];
    let end = info.data_offsets[1];
    let data = &model.data[start..end];

    match info.dtype {
        SafetensorsDtype::F16 => {
            let vals: Vec<f32> = data
                .chunks(2)
                .map(|b| {
                    let bits = u16::from_le_bytes([b[0], b[1]]);
                    f16_to_f32(bits)
                })
                .collect();
            Some(vals.iter().sum::<f32>() / vals.len() as f32)
        }
        SafetensorsDtype::F32 => {
            let vals: Vec<f32> = data
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Some(vals.iter().sum::<f32>() / vals.len() as f32)
        }
        _ => None,
    }
}

fn is_layer_norm_tensor(name: &str) -> bool {
    name.contains("layer_norm") || name.contains("ln_") || name.contains(".ln.")
}

fn is_final_layer_norm_tensor(name: &str) -> bool {
    (name.contains("encoder.layer_norm")
        || name.contains("decoder.layer_norm")
        || name.ends_with(".ln.weight")
        || name.ends_with(".ln.bias")
        || name.ends_with("ln_post.weight")
        || name.ends_with("ln_post.bias"))
        && !name.contains("layers")
}

fn print_layer_norms(model: &SafetensorsModel, names: &[&String]) {
    println!("=== Layer Norm Tensors ===\n");
    for name in names.iter().filter(|n| is_layer_norm_tensor(n)) {
        if let Some(info) = model.tensors.get(*name) {
            let shape: Vec<_> = info.shape.iter().map(|d| d.to_string()).collect();
            let mean = get_tensor_mean(model, name).unwrap_or(0.0);
            let flag = if mean.abs() > 5.0 { " <-- CHECK!" } else { "" };
            println!("{}: [{}] mean={:.4}{}", name, shape.join(", "), mean, flag);
        }
    }
}

fn print_final_layer_norms(model: &SafetensorsModel, names: &[&String]) {
    println!("\n=== Final LayerNorm (encoder/decoder) ===\n");
    for name in names.iter().filter(|n| is_final_layer_norm_tensor(n)) {
        if let Some(info) = model.tensors.get(*name) {
            let shape: Vec<_> = info.shape.iter().map(|d| d.to_string()).collect();
            let mean = get_tensor_mean(model, name).unwrap_or(0.0);
            println!("{}: [{}] mean={:.6}", name, shape.join(", "), mean);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("HF_MODEL_PATH").ok())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Usage: dump_hf_tensors <path_to_safetensors> (or set HF_MODEL_PATH)",
            )
        })?;

    println!("=== HuggingFace Tensor Names ===");
    println!("File: {}\n", path);

    let data = fs::read(&path)?;
    let model = SafetensorsModel::from_bytes(&data)?;

    let mut names: Vec<&String> = model.tensors.keys().collect();
    names.sort();

    println!("Total tensors: {}\n", names.len());

    print_layer_norms(&model, &names);
    print_final_layer_norms(&model, &names);

    Ok(())
}
