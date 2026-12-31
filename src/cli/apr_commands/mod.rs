//! APR subcommand implementations
//!
//! Delegates to aprender's format library for model inspection,
//! linting, diffing, conversion, and diagnostics.

mod inspect;
mod model_pull;
mod phase3;
mod probe;
mod rosetta;
mod transform;
mod validate;

use std::time::Instant;

use aprender::format::RosettaStone;
#[cfg(test)]
#[allow(unused_imports)]
use aprender::format::{
    apr_export, diff_models, format_size, hexdump::TreeNode, lint_model_file, list_tensors,
    model_family::build_default_registry, CanaryFile, DiffOptions, ExportFormat, ExportOptions,
    TensorCanary, TensorListOptions,
};

#[cfg(test)]
#[allow(unused_imports)]
use inspect::{
    extract_layers_from_tensors, infer_layer_type, insert_tensor_path, print_diff_text,
    print_lint_text, truncate_tree,
};
use inspect::{run_diff, run_flow, run_hex, run_inspect, run_lint, run_tensors, run_tree};
use model_pull::{run_pull, run_pull_list};
#[allow(unused_imports)]
use phase3::{
    run_decrypt, run_encrypt, run_he_inspect, run_import_sharded, run_profile, run_quantize,
    run_sign, run_verify_sig,
};
use rosetta::run_rosetta;
#[cfg(test)]
#[allow(unused_imports)]
use transform::parse_validated_export_format;
use transform::{run_export, run_import, run_merge, validate_sharded_source};
#[cfg(test)]
#[allow(unused_imports)]
use validate::{
    check_layout_contracts, is_quantized_dtype, run_family_check, run_family_identify,
    validate_embedding_consistency, validate_tensor_shapes,
};
use validate::{
    run_canary, run_compare, run_contract, run_f16_audit, run_family, run_golden, run_validate,
};

use super::apr_args::{AprAction, AprArgs};
use super::commands::{CliError, CliResult, CommandResult};

/// Dispatch apr subcommand with timing and quiet-mode support.
///
/// When `--verbose` is set, prints elapsed wall-clock time to stderr.
/// When `--quiet` is set, suppresses aprender debug output by temporarily
/// redirecting stderr for the duration of the subcommand.
pub fn run_apr(args: &AprArgs, global: &super::args::Args) -> CliResult<CommandResult> {
    let start = Instant::now();

    let result = dispatch_apr(args, global);

    if global.verbose {
        let elapsed = start.elapsed();
        eprintln!(
            "[timing] apr {} completed in {:.3}s",
            subcommand_name(&args.action),
            elapsed.as_secs_f64()
        );
    }

    result
}

/// Return the subcommand name for timing display
fn subcommand_name(action: &AprAction) -> &'static str {
    match action {
        AprAction::Inspect(_) => "inspect",
        AprAction::Tensors(_) => "tensors",
        AprAction::Hex(_) => "hex",
        AprAction::Tree(_) => "tree",
        AprAction::Flow(_) => "flow",
        AprAction::Lint(_) => "lint",
        AprAction::Diff(_) => "diff",
        AprAction::Import(_) => "import",
        AprAction::Merge(_) => "merge",
        AprAction::Rosetta(_) => "rosetta",
        AprAction::Canary(_) => "canary",
        AprAction::Golden(_) => "golden",
        AprAction::Validate(_) => "validate",
        AprAction::Contract(_) => "contract",
        AprAction::Family(_) => "family",
        AprAction::Compare(_) => "compare",
        AprAction::Export(_) => "export",
        AprAction::F16Audit(_) => "f16-audit",
        AprAction::Sign(_) => "sign",
        AprAction::VerifySig(_) => "verify-sig",
        AprAction::Encrypt(_) => "encrypt",
        AprAction::Decrypt(_) => "decrypt",
        AprAction::Quantize(_) => "quantize",
        AprAction::ImportSharded(_) => "import-sharded",
        AprAction::HeInspect(_) => "he-inspect",
        AprAction::Profile(_) => "profile",
        AprAction::Probe(_) => "probe",
        AprAction::Parity(_) => "parity",
        AprAction::ConfigCheck(_) => "config-check",
        AprAction::Pull(_) => "pull",
        AprAction::PullList(_) => "ls",
    }
}

fn dispatch_apr(args: &AprArgs, global: &super::args::Args) -> CliResult<CommandResult> {
    match &args.action {
        AprAction::Inspect(a) => run_inspect(a, global),
        AprAction::Tensors(a) => run_tensors(a, global),
        AprAction::Hex(a) => run_hex(a),
        AprAction::Tree(a) => run_tree(a),
        AprAction::Flow(a) => run_flow(a),
        AprAction::Lint(a) => run_lint(a, global),
        AprAction::Diff(a) => run_diff(a, global),
        AprAction::Import(a) => run_import(a, global),
        AprAction::Merge(a) => run_merge(a, global),
        AprAction::Rosetta(a) => run_rosetta(a, global),
        AprAction::Canary(a) => run_canary(a, global),
        AprAction::Golden(a) => run_golden(a, global),
        AprAction::Validate(a) => run_validate(a, global),
        AprAction::Contract(a) => run_contract(a, global),
        AprAction::Family(a) => run_family(a, global),
        AprAction::Compare(a) => run_compare(a, global),
        AprAction::Export(a) => run_export(a, global),
        AprAction::F16Audit(a) => run_f16_audit(a, global),
        AprAction::Sign(a) => phase3::run_sign(a, global),
        AprAction::VerifySig(a) => phase3::run_verify_sig(a, global),
        AprAction::Encrypt(a) => phase3::run_encrypt(a, global),
        AprAction::Decrypt(a) => phase3::run_decrypt(a, global),
        AprAction::Quantize(a) => phase3::run_quantize(a, global),
        AprAction::ImportSharded(a) => phase3::run_import_sharded(a, global),
        AprAction::HeInspect(a) => phase3::run_he_inspect(a, global),
        AprAction::Profile(a) => phase3::run_profile(a, global),
        AprAction::Probe(a) => probe::run_probe(a, global),
        AprAction::Parity(a) => probe::run_parity(a, global),
        AprAction::ConfigCheck(a) => probe::run_config_check(a, global),
        AprAction::Pull(a) => run_pull(a),
        AprAction::PullList(a) => run_pull_list(a),
    }
}

// ============================================================================
// Helpers
// ============================================================================

/// Inspect a model file via RosettaStone, returning the report or a
/// user-friendly [`CliError`].
fn inspect_model(path: &std::path::Path) -> CliResult<aprender::format::InspectionReport> {
    let rosetta = RosettaStone::new();
    rosetta
        .inspect(path)
        .map_err(|e| format_model_error(&e, path))
}

/// Extract and validate a non-empty password from an optional CLI argument.
#[cfg(feature = "format-encryption")]
fn require_password(password: Option<&str>) -> CliResult<String> {
    let pw = password.unwrap_or("").to_string();
    if pw.is_empty() {
        return Err(CliError::InvalidArgument(
            "Password required (use --password)".to_string(),
        ));
    }
    Ok(pw)
}

/// RTF performance tier thresholds and labels, ordered by ascending RTF bound.
const RTF_TIERS: &[(f64, &str)] = &[
    (1.0, "\n  [EXCELLENT] RTF <= 1.0x (faster than real-time)"),
    (2.0, "\n  [PASS] RTF <= 2.0x (meets tiny model target)"),
    (4.0, "\n  [WARN] RTF > 2.0x (above target for tiny model)"),
];

/// Default label when RTF exceeds all tier thresholds.
const RTF_SLOW_LABEL: &str = "\n  [SLOW] RTF > 4.0x (optimization needed)";

/// Classify RTF into a human-readable performance tier label.
fn rtf_tier_label(rtf: f64) -> &'static str {
    RTF_TIERS
        .iter()
        .find(|(bound, _)| rtf <= *bound)
        .map_or(RTF_SLOW_LABEL, |(_, label)| label)
}

/// Produce actionable error messages for model format failures
fn format_model_error(e: &aprender::error::AprenderError, path: &std::path::Path) -> CliError {
    let msg = e.to_string();

    // Unrecognized magic — not a valid APR file
    if msg.contains("Invalid magic") {
        // Detect old APR v1 magic (APRN = 0x4150524e)
        if msg.contains("4150524e") {
            return CliError::UnsupportedFormat(format!(
                "{}: APR v1 format is no longer supported. \
                 Re-convert the model with the latest converter.",
                path.display()
            ));
        }
        return CliError::UnsupportedFormat(format!(
            "{}: not a valid APR file (invalid magic number). \
             Re-download or re-convert the model.",
            path.display()
        ));
    }

    // Truncated GGUF files
    if msg.contains("exceeds file size") {
        return CliError::InvalidArgument(format!(
            "{}: File appears truncated or corrupt. {}",
            path.display(),
            msg
        ));
    }

    CliError::InvalidArgument(format!("{}: {msg}", path.display()))
}

#[cfg(test)]
mod tests;
