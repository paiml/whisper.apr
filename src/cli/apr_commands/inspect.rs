//! APR inspection subcommands (`inspect`, `tensors`, `hex`, `tree`, `flow`, `lint`, `diff`).

use std::fs;

use aprender::format::hexdump::{
    data_flow_diagram, hex_dump, tree_view, HexDumpConfig, LayerInfo, TreeNode,
};
use aprender::format::{
    diff_models, format_size, lint_model_file, list_tensors, DiffOptions, RosettaStone,
    TensorListOptions,
};

use super::super::apr_args::{
    AprDiffArgs, AprFlowArgs, AprHexArgs, AprInspectArgs, AprLintArgs, AprTensorsArgs, AprTreeArgs,
};
use super::super::args::Args;
use super::super::commands::{CliError, CliResult, CommandResult};
use super::inspect_model;

pub(super) fn run_inspect(args: &AprInspectArgs, global: &Args) -> CliResult<CommandResult> {
    let report = inspect_model(&args.file)?;

    if global.json {
        let json = serde_json::json!({
            "format": format!("{}", report.format),
            "file_size": report.file_size,
            "total_params": report.total_params,
            "architecture": report.architecture,
            "quantization": report.quantization,
            "metadata": report.metadata,
            "tensor_count": report.tensors.len(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        print!("{report}");
    }

    Ok(CommandResult::success(format!(
        "Inspected {} ({} tensors, {} params)",
        args.file.display(),
        report.tensors.len(),
        report.total_params
    )))
}

pub(super) fn run_tensors(args: &AprTensorsArgs, global: &Args) -> CliResult<CommandResult> {
    let options = TensorListOptions {
        compute_stats: args.stats,
        filter: args.filter.clone(),
        limit: args.limit,
    };

    let result =
        list_tensors(&args.file, options).map_err(|e| CliError::InvalidArgument(e.to_string()))?;

    if global.json {
        let tensors: Vec<serde_json::Value> = result
            .tensors
            .iter()
            .map(|t| {
                let mut obj = serde_json::json!({
                    "name": t.name,
                    "shape": t.shape,
                    "dtype": t.dtype,
                    "size_bytes": t.size_bytes,
                });
                if let Some(mean) = t.mean {
                    obj["mean"] = serde_json::json!(mean);
                }
                if let Some(std) = t.std {
                    obj["std"] = serde_json::json!(std);
                }
                if let Some(min) = t.min {
                    obj["min"] = serde_json::json!(min);
                }
                if let Some(max) = t.max {
                    obj["max"] = serde_json::json!(max);
                }
                obj
            })
            .collect();

        let json = serde_json::json!({
            "file": result.file,
            "format_version": result.format_version,
            "tensor_count": result.tensor_count,
            "total_size_bytes": result.total_size_bytes,
            "tensors": tensors,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        println!(
            "File: {} ({})",
            result.file,
            format_size(result.total_size_bytes as u64)
        );
        println!("Format: {}", result.format_version);
        println!("Tensors: {}", result.tensor_count);
        println!();

        for t in &result.tensors {
            print!("  {:60} {:?}  {}", t.name, t.shape, t.dtype);
            if let (Some(mean), Some(std)) = (t.mean, t.std) {
                print!("  mean={mean:.4} std={std:.4}");
            }
            if let (Some(min), Some(max)) = (t.min, t.max) {
                print!("  [{min:.4}, {max:.4}]");
            }
            println!();
        }
    }

    Ok(CommandResult::success(format!(
        "Listed {} tensors ({})",
        result.tensor_count,
        format_size(result.total_size_bytes as u64)
    )))
}

pub(super) fn run_hex(args: &AprHexArgs) -> CliResult<CommandResult> {
    if let Some(tensor_name) = &args.tensor {
        // Hex dump a specific tensor
        let rosetta = RosettaStone::new();
        let data = rosetta
            .load_tensor_f32(&args.file, tensor_name)
            .map_err(|e| CliError::InvalidArgument(e.to_string()))?;

        let config = HexDumpConfig {
            max_bytes: args.limit,
            ..HexDumpConfig::default()
        };
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let dump = hex_dump(&bytes, &config);

        println!(
            "Tensor: {tensor_name} ({} floats, {} bytes)",
            data.len(),
            data.len() * 4
        );
        println!("{dump}");
    } else {
        // Hex dump raw file bytes
        let data = fs::read(&args.file)
            .map_err(|e| CliError::FileNotFound(format!("{}: {e}", args.file.display())))?;

        let limit = args.limit.min(data.len());
        let config = HexDumpConfig {
            max_bytes: limit,
            ..HexDumpConfig::default()
        };
        let dump = hex_dump(&data[..limit], &config);

        println!(
            "File: {} ({} bytes, showing first {limit})",
            args.file.display(),
            data.len()
        );
        println!("{dump}");
    }

    Ok(CommandResult::success("Hex dump complete"))
}

pub(super) fn run_tree(args: &AprTreeArgs) -> CliResult<CommandResult> {
    let report = inspect_model(&args.file)?;

    // Build tree from tensor names (e.g., "model.layers.0.attention.query.weight")
    let mut root = TreeNode::new(
        args.file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model"),
        format!("{}", report.format),
    );

    for tensor in &report.tensors {
        let parts: Vec<&str> = tensor.name.split('.').collect();
        insert_tensor_path(&mut root, &parts, tensor, args.sizes);
    }

    // Apply depth limit if specified
    if let Some(max_depth) = args.depth {
        truncate_tree(&mut root, 0, max_depth);
    }

    let output = tree_view(&root);
    println!("{output}");

    Ok(CommandResult::success(format!(
        "Tree view: {} tensors",
        report.tensors.len()
    )))
}

pub(super) fn run_flow(args: &AprFlowArgs) -> CliResult<CommandResult> {
    let report = inspect_model(&args.file)?;

    // Extract layer info from tensor names
    let layers = extract_layers_from_tensors(&report.tensors, args.layer);
    let diagram = data_flow_diagram(&layers);

    println!("{diagram}");

    Ok(CommandResult::success(format!(
        "Data flow: {} layers",
        layers.len()
    )))
}

pub(super) fn run_lint(args: &AprLintArgs, global: &Args) -> CliResult<CommandResult> {
    let report =
        lint_model_file(&args.file).map_err(|e| CliError::InvalidArgument(e.to_string()))?;

    if global.json {
        let issues: Vec<serde_json::Value> = report
            .issues
            .iter()
            .map(|i| {
                serde_json::json!({
                    "level": format!("{:?}", i.level),
                    "category": format!("{:?}", i.category),
                    "message": i.message,
                    "suggestion": i.suggestion,
                })
            })
            .collect();

        let json = serde_json::json!({
            "passed": report.passed(),
            "info_count": report.info_count,
            "warn_count": report.warn_count,
            "error_count": report.error_count,
            "total_issues": report.total_issues(),
            "issues": issues,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
    } else {
        print_lint_text(&report);
    }

    let status = if report.passed() { "passed" } else { "failed" };
    Ok(CommandResult::success(format!(
        "Lint {status}: {} issues",
        report.total_issues()
    )))
}

pub(super) fn run_diff(args: &AprDiffArgs, global: &Args) -> CliResult<CommandResult> {
    let mut options = DiffOptions::default();
    if let Some(filter) = &args.filter {
        options = options.with_filter(filter);
    }

    let report = diff_models(&args.file1, &args.file2, options)
        .map_err(|e| CliError::InvalidArgument(e.to_string()))?;

    if global.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        print_diff_text(&report);
    }

    Ok(CommandResult::success(format!(
        "Diff: {} differences",
        report.diff_count()
    )))
}

/// Format lint report output for the text (non-JSON) path.
///
/// Separates the "passed" vs "failed with issues" branches to keep the caller
/// free of multi-way if-else chains.
pub(super) fn print_lint_text(report: &aprender::format::LintReport) {
    if report.passed() {
        println!("PASS: No warnings or errors found\n");
        return;
    }

    println!(
        "LINT: {} issues ({} errors, {} warnings, {} info)\n",
        report.total_issues(),
        report.error_count,
        report.warn_count,
        report.info_count
    );

    for issue in &report.issues {
        let level = match issue.level {
            aprender::format::LintLevel::Info => "INFO",
            aprender::format::LintLevel::Warn => "WARN",
            aprender::format::LintLevel::Error => "ERROR",
        };
        println!("  [{level}] {}", issue.message);
        if let Some(suggestion) = &issue.suggestion {
            println!("         Suggestion: {suggestion}");
        }
    }
}

/// Format diff report output for the text (non-JSON) path.
///
/// Separates the "identical" vs "has differences" branches.
pub(super) fn print_diff_text(report: &aprender::format::DiffReport) {
    if report.is_identical() {
        println!("Models are identical");
        return;
    }

    println!("{}", report.summary());
    println!();

    let max_display = 20;
    let total = report.differences.len();
    let shown = total.min(max_display);

    for entry in report.differences.iter().take(max_display) {
        println!(
            "  [{:?}] {}: {} vs {}",
            entry.category, entry.field, entry.value1, entry.value2
        );
    }

    if total > max_display {
        println!(
            "\n  ... and {} more differences (use --json for full output)",
            total - max_display
        );
    }

    if shown < total {
        // Group remaining by category for a summary
        let mut category_counts = std::collections::HashMap::new();
        for entry in report.differences.iter().skip(max_display) {
            *category_counts
                .entry(format!("{:?}", entry.category))
                .or_insert(0usize) += 1;
        }
        let mut categories: Vec<_> = category_counts.into_iter().collect();
        categories.sort_by(|a, b| b.1.cmp(&a.1));
        print!("  Summary: ");
        let parts: Vec<String> = categories
            .iter()
            .map(|(cat, count)| format!("{count} {cat}"))
            .collect();
        println!("{}", parts.join(", "));
    }
}

/// Insert a tensor into the tree based on its dot-separated path
pub(super) fn insert_tensor_path(
    node: &mut TreeNode,
    parts: &[&str],
    tensor: &aprender::format::TensorInfo,
    show_sizes: bool,
) {
    if parts.is_empty() {
        return;
    }

    if parts.len() == 1 {
        // Leaf node — the tensor itself
        let label = if show_sizes {
            format!("{} ({})", parts[0], format_size(tensor.size_bytes as u64))
        } else {
            parts[0].to_string()
        };
        let leaf = TreeNode::tensor(label, tensor.shape.clone(), &tensor.dtype);
        node.add_child(leaf);
        return;
    }

    // Find or create intermediate node
    let name = parts[0];
    let rest = parts.get(1..).unwrap_or(&[]);
    if let Some(i) = node.children.iter().position(|c| c.name == name) {
        insert_tensor_path(&mut node.children[i], rest, tensor, show_sizes);
    } else {
        let mut child = TreeNode::new(name, "group");
        insert_tensor_path(&mut child, rest, tensor, show_sizes);
        node.add_child(child);
    }
}

/// Truncate tree at a maximum depth
pub(super) fn truncate_tree(node: &mut TreeNode, current_depth: usize, max_depth: usize) {
    if current_depth >= max_depth {
        let count = node.count_nodes() - 1;
        if count > 0 {
            node.children.clear();
            node.name = format!("{} ({count} items)", node.name);
        }
        return;
    }

    for child in &mut node.children {
        truncate_tree(child, current_depth + 1, max_depth);
    }
}

/// Extract layer information from tensor names for flow diagram.
///
/// Groups tensors by their path prefix (up to 3 dot-separated components for
/// deeper paths, e.g. `decoder.layers.0`) and aggregates total parameters
/// per group. Within each group, the layer type is inferred from the first
/// tensor's name.
pub(super) fn extract_layers_from_tensors(
    tensors: &[aprender::format::TensorInfo],
    layer_filter: Option<usize>,
) -> Vec<LayerInfo> {
    use std::collections::BTreeMap;

    // Group tensors by layer prefix
    let mut groups: BTreeMap<String, Vec<&aprender::format::TensorInfo>> = BTreeMap::new();

    for tensor in tensors {
        let parts: Vec<&str> = tensor.name.split('.').collect();

        // Apply layer filter — only include tensors from the specified layer index
        if let Some(filter_idx) = layer_filter {
            let filter_str = filter_idx.to_string();
            if !parts.iter().any(|p| *p == filter_str) {
                continue;
            }
        }

        // Use up to 3 components for grouping (e.g., "decoder.layers.0")
        // but fall back to fewer for short paths
        let depth = parts.len().clamp(1, 3);
        let layer_name = if parts.len() <= depth {
            parts[0].to_string()
        } else {
            parts[..depth].join(".")
        };

        groups.entry(layer_name).or_default().push(tensor);
    }

    groups
        .into_iter()
        .map(|(name, group_tensors)| {
            // Infer layer type from the group's tensor names
            let all_names: Vec<&str> = group_tensors.iter().map(|t| t.name.as_str()).collect();
            let layer_type = infer_layer_type(&all_names);

            // Aggregate parameters
            let total_params: usize = group_tensors
                .iter()
                .map(|t| t.shape.iter().product::<usize>())
                .sum();

            // Use first tensor's shape as representative
            let shape = group_tensors[0].shape.clone();

            LayerInfo::new(&name, layer_type, shape.clone(), shape, total_params)
        })
        .collect()
}

/// Layer type inference table: (keywords, label) pairs checked in priority order.
const LAYER_TYPE_TABLE: &[(&[&str], &str)] = &[
    (&["attention", "attn", "self_attn"], "Attention"),
    (&["ffn", "mlp", "fc"], "FFN"),
    (&["norm", "ln", "layer_norm"], "LayerNorm"),
    (&["embed", "token", "wte"], "Embedding"),
    (&["conv"], "Conv"),
    (&["proj", "head", "lm_head"], "Projection"),
];

/// Infer a human-readable layer type from tensor name patterns
pub(super) fn infer_layer_type(names: &[&str]) -> &'static str {
    let joined = names.join(" ");
    for (keywords, label) in LAYER_TYPE_TABLE {
        if keywords.iter().any(|kw| joined.contains(kw)) {
            return label;
        }
    }
    "Linear"
}
