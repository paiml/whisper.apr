//! APR format conversion subcommands (`import`, `merge`, `export`).

use std::time::Instant;

use aprender::format::{
    apr_export, format_size, ExportFormat, ExportOptions, ImportOptions, MergeOptions,
    MergeStrategy,
};

use super::super::apr_args::{AprExportArgs, AprImportArgs, AprMergeArgs};
use super::super::args::Args;
use super::super::commands::{CliError, CliResult, CommandResult};

pub(super) fn run_import(args: &AprImportArgs, global: &Args) -> CliResult<CommandResult> {
    let start = Instant::now();

    let arch = match args.arch.as_deref() {
        Some("llama") => aprender::format::Architecture::Llama,
        Some("whisper") => aprender::format::Architecture::Whisper,
        Some("bert") => aprender::format::Architecture::Bert,
        Some("qwen2" | "qwen") => aprender::format::Architecture::Qwen2,
        Some("auto") | None => aprender::format::Architecture::Auto,
        Some(other) => {
            return Err(CliError::InvalidArgument(format!(
                "Unknown architecture: {other}. Valid: auto, llama, whisper, bert, qwen2"
            )));
        }
    };

    let quantize = match args.quantize.as_deref() {
        Some("q4_0" | "int4") => Some(aprender::format::QuantizationType::Int4),
        Some("q8_0" | "int8") => Some(aprender::format::QuantizationType::Int8),
        Some("fp16") => Some(aprender::format::QuantizationType::Fp16),
        Some("q4k" | "q4_k") => Some(aprender::format::QuantizationType::Q4K),
        None => None,
        Some(other) => {
            return Err(CliError::InvalidArgument(format!(
                "Unknown quantization: {other}. Valid: q4_0, q8_0, fp16, q4k"
            )));
        }
    };

    let options = ImportOptions {
        architecture: arch,
        quantize,
        ..ImportOptions::default()
    };

    if !global.quiet {
        eprintln!("Importing {} -> {}", args.source, args.output.display());
    }

    let report = aprender::format::apr_import(&args.source, &args.output, options)
        .map_err(|e| CliError::InvalidArgument(e.to_string()))?;

    let elapsed = start.elapsed();

    let checks_passed = report
        .checks
        .iter()
        .filter(|c| matches!(c.status, aprender::format::CheckStatus::Pass))
        .count();
    let checks_total = report.checks.len();

    if global.json {
        let json = serde_json::json!({
            "total_score": report.total_score,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "output": args.output.display().to_string(),
            "duration_ms": elapsed.as_millis(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        println!(
            "Import complete: score {}/100, {checks_passed}/{checks_total} checks passed",
            report.total_score
        );
        println!("Output: {}", args.output.display());
        println!("Duration: {:.1}s", elapsed.as_secs_f64());
    }

    Ok(CommandResult::success(format!(
        "Imported to {} (score {}/100)",
        args.output.display(),
        report.total_score
    )))
}

pub(super) fn run_merge(args: &AprMergeArgs, global: &Args) -> CliResult<CommandResult> {
    let start = Instant::now();

    let strategy: MergeStrategy = args
        .strategy
        .parse()
        .map_err(|e: String| CliError::InvalidArgument(e))?;

    let weights = args.weights.as_ref().map(|w| {
        w.split(',')
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .collect::<Vec<f32>>()
    });

    let options = MergeOptions {
        strategy,
        weights,
        ..Default::default()
    };

    if !global.quiet {
        eprintln!(
            "Merging {} models with {strategy:?} strategy -> {}",
            args.files.len(),
            args.output.display()
        );
    }

    let report = aprender::format::apr_merge(&args.files, args.output.clone(), options)
        .map_err(|e| CliError::InvalidArgument(e.to_string()))?;

    let elapsed = start.elapsed();

    if global.json {
        let json = serde_json::json!({
            "model_count": report.model_count,
            "tensor_count": report.tensor_count,
            "output_size": report.output_size,
            "strategy": format!("{:?}", report.strategy),
            "duration_ms": elapsed.as_millis(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        println!(
            "Merged {} models ({} tensors, {})",
            report.model_count,
            report.tensor_count,
            format_size(report.output_size as u64)
        );
        println!("Strategy: {:?}", report.strategy);
        println!("Duration: {:.1}s", elapsed.as_secs_f64());
    }

    Ok(CommandResult::success(format!(
        "Merged {} models to {}",
        report.model_count,
        args.output.display()
    )))
}
// ============================================================================
// Tier 3 — Rosetta (delegated to rosetta.rs)
// ============================================================================
pub(super) fn run_export(args: &AprExportArgs, global: &Args) -> CliResult<CommandResult> {
    let format = parse_validated_export_format(&args.format)?;

    let options = ExportOptions {
        format,
        quantize: None,
        include_tokenizer: false,
        include_config: false,
        ..Default::default()
    };

    if !global.quiet {
        eprintln!(
            "Exporting {} -> {} (format: {})",
            args.input.display(),
            args.output.display(),
            args.format
        );
    }

    let report = apr_export(&args.input, &args.output, options)
        .map_err(|e| CliError::InvalidArgument(e.to_string()))?;

    if global.json {
        let json = serde_json::json!({
            "input": args.input.display().to_string(),
            "output": args.output.display().to_string(),
            "format": args.format,
            "original_size": report.original_size,
            "exported_size": report.exported_size,
            "tensor_count": report.tensor_count,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        println!("Export complete: {}", args.output.display());
        println!("  Format: {}", args.format);
        println!("  Original: {}", format_size(report.original_size as u64));
        println!("  Exported: {}", format_size(report.exported_size as u64));
        println!("  Tensors: {}", report.tensor_count);
    }

    Ok(CommandResult::success(format!(
        "Exported {} tensors to {}",
        report.tensor_count,
        args.output.display()
    )))
}
/// Validate that `source` is an existing sharded model directory with an index file.
///
/// Combines the directory-exists, is-sharded, and has-index checks into a single
/// guard so callers can use one early-return instead of three.
pub(super) fn validate_sharded_source(source: &std::path::Path) -> CliResult<std::path::PathBuf> {
    use aprender::format::sharded::is_sharded_model;

    if !source.exists() {
        return Err(CliError::InvalidArgument(format!(
            "Source directory not found: {}",
            source.display()
        )));
    }

    if !is_sharded_model(source) {
        return Err(CliError::InvalidArgument(format!(
            "Not a sharded model directory: {} \
             (need model.safetensors.index.json or multiple .safetensors files)",
            source.display()
        )));
    }

    let index_path = source.join("model.safetensors.index.json");
    if !index_path.exists() {
        return Err(CliError::InvalidArgument(
            "No model.safetensors.index.json found".to_string(),
        ));
    }

    Ok(index_path)
}

/// Extract and validate a non-empty password from an optional CLI argument.
/// Parse and validate an export format string, returning a supported [`ExportFormat`].
pub(super) fn parse_validated_export_format(format_str: &str) -> CliResult<ExportFormat> {
    let format = format_str
        .parse::<ExportFormat>()
        .map_err(CliError::InvalidArgument)?;

    if !format.is_supported() {
        return Err(CliError::InvalidArgument(format!(
            "Export format '{}' is not yet supported. Supported: safetensors, gguf",
            format_str
        )));
    }

    Ok(format)
}
