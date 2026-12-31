//! Clap CLI subcommands for Parakeet-TDT (`whisper-apr tdt convert`).

use std::path::PathBuf;

use clap::{Args as ClapArgs, Subcommand};

use crate::cli::commands::{CliError, CliResult, CommandResult};
use crate::format::parakeet_apr_io::{
    write_parakeet_apr_bytes, PackedInt4Tensor as IoInt4, ParakeetAprBundle, ParakeetAprMetadata,
};
use crate::format::parakeet_convert::ParakeetQuantMode;
use crate::format::parakeet_safetensors::{convert_safetensors_buffer, ParakeetVocab};

/// Top-level `whisper-apr tdt` arguments.
#[derive(ClapArgs, Debug, Clone)]
pub struct TdtCliArgs {
    /// TDT subcommand (`convert`).
    #[command(subcommand)]
    pub action: TdtCliAction,
}

/// Supported `whisper-apr tdt` subcommands.
#[derive(Subcommand, Debug, Clone)]
pub enum TdtCliAction {
    /// Convert a HuggingFace Parakeet-TDT `.safetensors` checkpoint + `tokenizer.json`
    /// (or `.vocab` TSV) into a self-contained `APR2_TDT` `.apr` bundle.
    Convert(TdtConvertCliArgs),
}

/// Arguments for `whisper-apr tdt convert`.
#[derive(ClapArgs, Debug, Clone)]
pub struct TdtConvertCliArgs {
    /// Path to source `model.safetensors` checkpoint.
    #[arg(long)]
    pub input: PathBuf,

    /// Destination `.apr` bundle path.
    #[arg(long)]
    pub output: PathBuf,

    /// Quantization mode (`int4_group32` or `fp32`).
    #[arg(long, default_value = "int4_group32")]
    pub quant: String,

    /// Architecture tag stored in APR metadata.
    #[arg(long, default_value = "parakeet-tdt-0.6b-v3")]
    pub arch: String,

    /// Path to HuggingFace `tokenizer.json` or SentencePiece `.vocab` TSV to embed.
    #[arg(long)]
    pub vocab: Option<PathBuf>,
}

fn parse_quant_mode(raw: &str) -> CliResult<ParakeetQuantMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "int4_group32" | "int4" | "q4_g32" => Ok(ParakeetQuantMode::Int4Group32),
        "fp32" | "f32" => Ok(ParakeetQuantMode::Fp32),
        _ => Err(CliError::InvalidArgument(format!(
            "unsupported --quant '{raw}' (expected int4_group32 or fp32)"
        ))),
    }
}

fn load_vocab_pieces(path: &PathBuf) -> CliResult<Vec<String>> {
    if !path.is_file() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let text = std::fs::read_to_string(path)?;
    let vocab = if path.extension().and_then(|e| e.to_str()) == Some("json") {
        ParakeetVocab::from_hf_tokenizer_json(&text)
    } else {
        ParakeetVocab::from_vocab_tsv(&text)
    }
    .map_err(|e| CliError::InvalidArgument(format!("invalid vocab {}: {e}", path.display())))?;
    Ok(vocab.as_slice().to_vec())
}

/// Execute `whisper-apr tdt ...`.
///
/// # Errors
/// Returns an error if input/vocab files are missing or invalid, conversion fails, or writing fails.
pub fn run_tdt(args: &TdtCliArgs, global: &crate::cli::args::Args) -> CliResult<CommandResult> {
    match &args.action {
        TdtCliAction::Convert(cfg) => run_tdt_convert(cfg, global),
    }
}

fn run_tdt_convert(
    cfg: &TdtConvertCliArgs,
    global: &crate::cli::args::Args,
) -> CliResult<CommandResult> {
    if !cfg.input.is_file() {
        return Err(CliError::FileNotFound(cfg.input.display().to_string()));
    }
    if cfg.input == cfg.output {
        return Err(CliError::InvalidArgument(
            "--output must differ from --input".to_string(),
        ));
    }
    let quant = parse_quant_mode(&cfg.quant)?;
    let vocab = cfg
        .vocab
        .as_ref()
        .map(load_vocab_pieces)
        .transpose()?
        .unwrap_or_default();

    let raw = std::fs::read(&cfg.input)?;
    let converted = convert_safetensors_buffer(&raw, quant, &cfg.arch)
        .map_err(|e| CliError::InvalidArgument(format!("safetensors conversion failed: {e}")))?;
    let int4_tensors = converted
        .int4_tensors
        .into_iter()
        .map(|(name, t)| {
            (
                name,
                IoInt4 {
                    shape: t.shape,
                    group_size: t.group_size,
                    scales: t.scales,
                    data: t.data,
                },
            )
        })
        .collect();
    let bundle = ParakeetAprBundle {
        metadata: ParakeetAprMetadata {
            arch: converted.metadata.arch,
            license: converted.metadata.license,
            attribution: converted.metadata.attribution,
            quant: converted.metadata.quant,
            num_tensors: converted.metadata.num_tensors,
        },
        f32_tensors: converted.f32_tensors,
        int4_tensors,
        vocab,
    };
    let apr_bytes = write_parakeet_apr_bytes(&bundle)
        .map_err(|e| CliError::InvalidArgument(format!("APR2_TDT serialization failed: {e}")))?;
    std::fs::write(&cfg.output, &apr_bytes)?;

    let summary = format!(
        "Converted {} -> {} ({} bytes, {} f32 + {} int4 tensors, {} vocab pieces, quant={})",
        cfg.input.display(),
        cfg.output.display(),
        apr_bytes.len(),
        bundle.f32_tensors.len(),
        bundle.int4_tensors.len(),
        bundle.vocab.len(),
        bundle.metadata.quant,
    );
    if !global.quiet {
        println!("{summary}");
    }
    Ok(CommandResult::success(summary))
}
