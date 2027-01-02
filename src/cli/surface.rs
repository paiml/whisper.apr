//! Uniform grammar CLI surface introspection (`whisper-apr surface`, #161 UG-S1).
//!
//! Emits a deterministic inventory of every CLI command, flag, and declared
//! verb intent (`ask`, `observe`, `plan`, `act`, `change`, `repair`) by
//! introspecting the live `clap::Command` tree and failing closed if any
//! registered command lacks an explicit intent classification.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use clap::{Arg, Command as ClapCommand, CommandFactory, ValueEnum};
use serde::Serialize;

use crate::cli::args::Args;
use crate::cli::commands::{CliError, CliResult, CommandResult};

/// Output format for `whisper-apr surface`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceFormat {
    /// Human-readable aligned table.
    #[default]
    Human,
    /// Machine-readable deterministic JSON (`paiml-surface/v1`).
    Json,
}

/// Arguments for `whisper-apr surface`.
#[derive(clap::Args, Debug, Clone)]
pub struct SurfaceArgs {
    /// Output format (`human` or `json`).
    #[arg(long, value_enum, default_value_t = SurfaceFormat::Human)]
    pub format: SurfaceFormat,
}

/// Declared uniform-grammar intent for every CLI verb (#161 UG-S1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum VerbIntent {
    /// Read-only question, check, validation, diagnostic, or surface query.
    Ask,
    /// Read-only measurement, listing, inspection, diff, benchmark, or score.
    Observe,
    /// Dry-run viability, layout, or contract planning check.
    Plan,
    /// Primary execution (transcription, translation, serving, streaming, alignment).
    Act,
    /// Mutating artifact creation, download, conversion, export, signing, or quantization.
    Change,
    /// Repair or self-healing action.
    Repair,
}

impl VerbIntent {
    /// Canonical lowercase label for this verb intent.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Observe => "observe",
            Self::Plan => "plan",
            Self::Act => "act",
            Self::Change => "change",
            Self::Repair => "repair",
        }
    }
}

/// Metadata for a single CLI flag or positional argument.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SurfaceFlag {
    /// Stable clap argument identifier.
    pub id: String,
    /// Short flag form (e.g. `"-f"`), if any.
    pub short: Option<String>,
    /// Long flag form (e.g. `"--file"`), if any.
    pub long: Option<String>,
    /// Whether this argument is positional.
    pub positional: bool,
    /// Whether this argument is required.
    pub required: bool,
    /// Whether this argument takes a value.
    pub takes_value: bool,
    /// Declared default values, if any.
    pub default_values: Vec<String>,
    /// Enumerated possible values, if any.
    pub possible_values: Vec<String>,
    /// Help summary text.
    pub help: String,
}

/// Sunset date for deprecated uniform-grammar command aliases (#161 UG-S6).
pub const ALIAS_SUNSET_DATE: &str = "2027-01-31";

/// Metadata for a concrete leaf CLI command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SurfaceCommand {
    /// Subcommand path tokens (e.g. `["model", "download"]`).
    pub path: Vec<String>,
    /// Canonical invocation string (e.g. `"whisper-apr model download"`).
    pub command: String,
    /// Registered command aliases, sorted deterministically.
    pub aliases: Vec<String>,
    /// Canonical replacement command if this entry is a deprecated alias (#161 UG-S6).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias_of: Option<String>,
    /// Sunset date (`YYYY-MM-DD`) until which a deprecated alias is retained (#161 UG-S6).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias_until: Option<String>,
    /// Declared verb intent.
    pub intent: VerbIntent,
    /// Command summary description.
    pub about: String,
    /// Command-specific positional arguments and flags.
    pub flags: Vec<SurfaceFlag>,
}

/// Complete deterministic CLI surface report (`paiml-surface/v1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SurfaceReport {
    /// Schema identifier (`paiml-surface/v1`).
    pub schema: String,
    /// Root binary name (`whisper-apr`).
    pub tool: String,
    /// Crate version.
    pub version: String,
    /// Default noun for the uniform grammar (`audio`).
    pub default_noun: String,
    /// Global flags accepted across commands.
    pub global_flags: Vec<SurfaceFlag>,
    /// Every concrete leaf command registered in the CLI, sorted by path.
    pub commands: Vec<SurfaceCommand>,
}

/// Exhaustive, fail-closed verb intent classification for every leaf CLI path.
///
/// Returns `None` for any unknown or newly added command so callers fail loud
/// rather than guessing an intent.
#[must_use]
pub fn classify_command_intent(path: &str) -> Option<VerbIntent> {
    match path {
        // Ask: read-only checks, validations, diagnostics, surface introspection
        "audio comply" | "surface" | "diagnose" | "validate" | "selftest" | "apr lint"
        | "apr validate" | "apr f16-audit" | "apr verify-sig" | "apr he-inspect"
        | "apr rosetta verify" => Some(VerbIntent::Ask),

        // Observe: read-only measurements, inspections, diffs, listings, scores
        "audio score"
        | "test"
        | "benchmark"
        | "parity"
        | "score"
        | "transcript score"
        | "model list"
        | "model info"
        | "apr inspect"
        | "apr tensors"
        | "apr hex"
        | "apr tree"
        | "apr flow"
        | "apr diff"
        | "apr canary"
        | "apr golden"
        | "apr compare"
        | "apr profile"
        | "apr probe"
        | "apr parity"
        | "apr ls"
        | "apr family identify"
        | "apr rosetta inspect"
        | "apr rosetta diff"
        | "apr rosetta fingerprint" => Some(VerbIntent::Observe),

        // Plan: dry-run viability, layout, and contract checks
        "model wasm-check" | "apr contract" | "apr config-check" | "apr family check" => {
            Some(VerbIntent::Plan)
        }

        // Act: inference, streaming, serving, recording, interactive execution
        "transcribe" | "translate" | "summarize" | "stream" | "serve" | "record" | "batch"
        | "transcribe-folder" | "tui" | "command" | "align" => Some(VerbIntent::Act),

        // Change: artifact downloads, conversions, exports, signing, encryption, quantization
        "model download"
        | "model convert"
        | "quantize"
        | "convert"
        | "export"
        | "apr import"
        | "apr import-sharded"
        | "apr merge"
        | "apr export"
        | "apr sign"
        | "apr encrypt"
        | "apr decrypt"
        | "apr quantize"
        | "apr pull"
        | "apr rosetta convert" => Some(VerbIntent::Change),
        #[cfg(feature = "std")]
        "tdt convert" => Some(VerbIntent::Change),

        _ => None,
    }
}

/// Canonical list of every leaf command path classified by [`classify_command_intent`].
///
/// Used by unit tests to enforce a strict 1-to-1 bijection between the clap
/// command tree and the intent classification table.
#[must_use]
pub fn known_intent_paths() -> Vec<&'static str> {
    let mut paths = vec![
        "align",
        "apr canary",
        "apr compare",
        "apr config-check",
        "apr contract",
        "apr decrypt",
        "apr diff",
        "apr encrypt",
        "apr export",
        "apr f16-audit",
        "apr family check",
        "apr family identify",
        "apr flow",
        "apr golden",
        "apr he-inspect",
        "apr hex",
        "apr import",
        "apr import-sharded",
        "apr inspect",
        "apr lint",
        "apr ls",
        "apr merge",
        "apr parity",
        "apr probe",
        "apr profile",
        "apr pull",
        "apr quantize",
        "apr rosetta convert",
        "apr rosetta diff",
        "apr rosetta fingerprint",
        "apr rosetta inspect",
        "apr rosetta verify",
        "apr sign",
        "apr tensors",
        "apr tree",
        "apr validate",
        "apr verify-sig",
        "audio comply",
        "audio score",
        "batch",
        "benchmark",
        "command",
        "convert",
        "diagnose",
        "export",
        "model convert",
        "model download",
        "model info",
        "model list",
        "model wasm-check",
        "parity",
        "quantize",
        "record",
        "score",
        "selftest",
        "serve",
        "stream",
        "summarize",
        "surface",
        "test",
        "transcribe",
        "transcribe-folder",
        "transcript score",
        "translate",
        "tui",
        "validate",
    ];
    #[cfg(feature = "std")]
    paths.push("tdt convert");
    paths.sort_unstable();
    paths
}

fn extract_flag(arg: &Arg) -> SurfaceFlag {
    let default_values = arg
        .get_default_values()
        .iter()
        .map(|v| v.to_string_lossy().into_owned())
        .collect();
    let possible_values = arg
        .get_possible_values()
        .into_iter()
        .filter(|v| !v.is_hide_set())
        .map(|v| v.get_name().to_string())
        .collect();

    SurfaceFlag {
        id: arg.get_id().as_str().to_string(),
        short: arg.get_short().map(|c| format!("-{c}")),
        long: arg.get_long().map(|l| format!("--{l}")),
        positional: arg.is_positional(),
        required: arg.is_required_set(),
        takes_value: arg.get_action().takes_values(),
        default_values,
        possible_values,
        help: arg.get_help().map(ToString::to_string).unwrap_or_default(),
    }
}

fn extract_flags(cmd: &ClapCommand, include_global: bool) -> Vec<SurfaceFlag> {
    let mut positioned: Vec<(bool, usize, String, String, String, SurfaceFlag)> = cmd
        .get_arguments()
        .filter(|arg| {
            let id = arg.get_id().as_str();
            if matches!(id, "help" | "version") || arg.is_hide_set() {
                return false;
            }
            include_global || !arg.is_global_set()
        })
        .map(|arg| {
            let flag = extract_flag(arg);
            let is_flag = !flag.positional;
            let pos_idx = arg.get_index().unwrap_or(usize::MAX);
            let long_key = flag.long.clone().unwrap_or_default();
            let short_key = flag.short.clone().unwrap_or_default();
            let id_key = flag.id.clone();
            (is_flag, pos_idx, long_key, short_key, id_key, flag)
        })
        .collect();

    positioned.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });

    positioned.into_iter().map(|entry| entry.5).collect()
}

fn collect_leaf_paths(cmd: &ClapCommand, prefix: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
    let children: Vec<&ClapCommand> = cmd
        .get_subcommands()
        .filter(|sub| sub.get_name() != "help")
        .collect();

    if children.is_empty() {
        if !prefix.is_empty() {
            out.push(prefix.clone());
        }
        return;
    }

    for sub in children {
        prefix.push(sub.get_name().to_string());
        collect_leaf_paths(sub, prefix, out);
        prefix.pop();
    }
}

fn collect_surface_commands(
    tool: &str,
    cmd: &ClapCommand,
    prefix: &mut Vec<String>,
    out: &mut Vec<SurfaceCommand>,
) -> CliResult<()> {
    let children: Vec<&ClapCommand> = cmd
        .get_subcommands()
        .filter(|sub| sub.get_name() != "help")
        .collect();

    if children.is_empty() {
        if prefix.is_empty() {
            return Ok(());
        }
        let joined = prefix.join(" ");
        let intent = classify_command_intent(&joined).ok_or_else(|| {
            CliError::InvalidArgument(format!(
                "unclassified CLI command '{joined}': add an explicit VerbIntent in src/cli/surface.rs"
            ))
        })?;
        let mut aliases: Vec<String> = cmd.get_all_aliases().map(ToString::to_string).collect();
        if joined == "transcript score" {
            aliases.push("score".to_string());
        }
        aliases.sort();
        aliases.dedup();
        let (alias_of, alias_until) = if joined == "score" {
            (
                Some(format!("{tool} transcript score")),
                Some(ALIAS_SUNSET_DATE.to_string()),
            )
        } else {
            (None, None)
        };
        out.push(SurfaceCommand {
            path: prefix.clone(),
            command: format!("{tool} {joined}"),
            aliases,
            alias_of,
            alias_until,
            intent,
            about: cmd.get_about().map(ToString::to_string).unwrap_or_default(),
            flags: extract_flags(cmd, false),
        });
        return Ok(());
    }

    for sub in children {
        prefix.push(sub.get_name().to_string());
        collect_surface_commands(tool, sub, prefix, out)?;
        prefix.pop();
    }
    Ok(())
}

/// Build a [`SurfaceReport`] from an explicit `clap::Command` tree.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if any registered leaf command lacks an
/// explicit [`VerbIntent`] classification.
pub fn build_surface_report_from_command(root: &ClapCommand) -> CliResult<SurfaceReport> {
    let tool = root.get_name().to_string();
    let global_flags = extract_flags(root, true);
    let mut commands = Vec::new();
    let mut prefix = Vec::new();
    collect_surface_commands(&tool, root, &mut prefix, &mut commands)?;
    commands.sort_by(|a, b| a.path.cmp(&b.path));

    Ok(SurfaceReport {
        schema: "paiml-surface/v1".to_string(),
        tool,
        version: env!("CARGO_PKG_VERSION").to_string(),
        default_noun: "audio".to_string(),
        global_flags,
        commands,
    })
}

/// Build the [`SurfaceReport`] for the live `whisper-apr` CLI.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if any registered leaf command lacks an
/// explicit [`VerbIntent`] classification.
pub fn build_surface_report() -> CliResult<SurfaceReport> {
    let root = Args::command();
    build_surface_report_from_command(&root)
}

/// Verify that `report` matches every leaf command in `root` and that every
/// listed command answers `--help`.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if any command in `root` is unlisted in
/// `report`, if any listed command is absent from `root`, or if any listed
/// command fails to answer `--help`.
pub fn verify_surface_coverage(report: &SurfaceReport, root: &ClapCommand) -> CliResult<()> {
    let mut actual_paths = Vec::new();
    let mut prefix = Vec::new();
    collect_leaf_paths(root, &mut prefix, &mut actual_paths);

    let actual_set: BTreeSet<String> = actual_paths.iter().map(|p| p.join(" ")).collect();
    let listed_set: BTreeSet<String> = report.commands.iter().map(|c| c.path.join(" ")).collect();

    let missing: Vec<String> = actual_set.difference(&listed_set).cloned().collect();
    if !missing.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "unlisted CLI command(s) missing from surface report: {}",
            missing.join(", ")
        )));
    }

    let extra: Vec<String> = listed_set.difference(&actual_set).cloned().collect();
    if !extra.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "surface report lists unknown CLI command(s): {}",
            extra.join(", ")
        )));
    }

    let bin = root.get_name();
    for cmd in &report.commands {
        let mut argv: Vec<&str> = Vec::with_capacity(cmd.path.len() + 2);
        argv.push(bin);
        for segment in &cmd.path {
            argv.push(segment.as_str());
        }
        argv.push("--help");

        match root.clone().try_get_matches_from(argv) {
            Err(err) if err.kind() == clap::error::ErrorKind::DisplayHelp => {}
            Err(err) => {
                return Err(CliError::InvalidArgument(format!(
                    "listed command '{}' failed --help check: {err}",
                    cmd.command
                )));
            }
            Ok(_) => {
                return Err(CliError::InvalidArgument(format!(
                    "listed command '{}' did not exit with DisplayHelp on --help",
                    cmd.command
                )));
            }
        }
    }

    Ok(())
}

/// Return the one-line deprecation notice for a renamed or aliased command (#161 UG-S6).
#[must_use]
pub fn alias_notice_line(invoked: &str) -> Option<String> {
    let canonical = match invoked {
        "score" => "whisper-apr transcript score",
        "server" => "whisper-apr serve",
        "folder" => "whisper-apr transcribe-folder",
        "bench" => "whisper-apr benchmark",
        "doctor" => "whisper-apr diagnose",
        _ => return None,
    };
    Some(format!(
        "Notice: 'whisper-apr {invoked}' is an alias for '{canonical}' (kept until {ALIAS_SUNSET_DATE})."
    ))
}

fn is_global_standalone_flag(tok: &str) -> bool {
    matches!(
        tok,
        "-v" | "--verbose" | "-q" | "--quiet" | "--json" | "--no-color"
    ) || tok.starts_with("--trace=")
}

fn find_invoked_subcommand<S: AsRef<str>>(argv: &[S]) -> Option<&str> {
    let mut iter = argv.iter().skip(1);
    while let Some(raw) = iter.next() {
        let tok = raw.as_ref();
        if tok == "--trace" {
            let _ = iter.next();
        } else if !is_global_standalone_flag(tok) {
            return (!tok.starts_with('-')).then_some(tok);
        }
    }
    None
}

/// Detect whether raw CLI arguments invoked a clap-collapsed alias (`server`, `folder`,
/// `bench`, `doctor`) and return its one-line notice (#161 UG-S6).
///
/// Intentionally skips `score` because `Command::Score` emits its notice during `run()`,
/// ensuring both library and binary invocations emit exactly one line.
#[must_use]
pub fn detect_clap_alias_notice<S: AsRef<str>>(argv: &[S]) -> Option<String> {
    match find_invoked_subcommand(argv)? {
        tok @ ("server" | "folder" | "bench" | "doctor") => alias_notice_line(tok),
        _ => None,
    }
}

const RULE_BYPASS_PREFIXES: &[&str] = &[
    "no-comply",
    "no-check",
    "no-validate",
    "no-verify",
    "skip-comply",
    "skip-check",
    "skip-verify",
    "skip-validate",
    "skip-rule",
    "bypass",
    "waive",
    "ignore-comply",
    "ignore-rule",
    "disable-rule",
    "disable-comply",
    "force",
];

fn is_protected_uniform_command(cmd: &SurfaceCommand) -> bool {
    cmd.intent == VerbIntent::Act
        || matches!(
            cmd.path.join(" ").as_str(),
            "audio comply" | "audio score" | "transcript score" | "score"
        )
}

fn is_rule_bypass_flag(flag: &SurfaceFlag) -> bool {
    let long_norm = flag
        .long
        .as_deref()
        .map(|s| s.trim_start_matches('-').to_ascii_lowercase());
    let id_norm = flag.id.replace('_', "-").to_ascii_lowercase();
    RULE_BYPASS_PREFIXES.iter().any(|pattern| {
        long_norm
            .as_deref()
            .is_some_and(|l| l == *pattern || l.starts_with(&format!("{pattern}-")))
            || id_norm == *pattern
            || id_norm.starts_with(&format!("{pattern}-"))
    })
}

/// Enforce UG-S6: no flag on `comply`, `score`, or any `act` verb may switch a rule off.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if any protected command exposes a rule-bypass flag.
pub fn verify_no_rule_bypass_flags(report: &SurfaceReport) -> CliResult<()> {
    for cmd in &report.commands {
        if !is_protected_uniform_command(cmd) {
            continue;
        }
        for flag in &cmd.flags {
            if is_rule_bypass_flag(flag) {
                let label = flag.long.as_deref().unwrap_or(flag.id.as_str());
                return Err(CliError::InvalidArgument(format!(
                    "UG-S6 violation: protected command '{}' exposes rule-bypass flag '{label}'",
                    cmd.command
                )));
            }
        }
    }
    Ok(())
}

/// Render a [`SurfaceReport`] as deterministic pretty-printed JSON.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if JSON serialization fails.
pub fn render_surface_json(report: &SurfaceReport) -> CliResult<String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| CliError::InvalidArgument(format!("failed to serialize surface report: {e}")))
}

/// Render a [`SurfaceReport`] as a deterministic human-readable table.
#[must_use]
pub fn render_surface_human(report: &SurfaceReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} {} (schema: {}, default_noun: {}, commands: {}, global_flags: {})",
        report.tool,
        report.version,
        report.schema,
        report.default_noun,
        report.commands.len(),
        report.global_flags.len()
    );
    let _ = writeln!(
        out,
        "{:<34} {:<8} {:>5}  ABOUT",
        "COMMAND", "INTENT", "FLAGS"
    );
    for cmd in &report.commands {
        let _ = writeln!(
            out,
            "{:<34} {:<8} {:>5}  {}",
            cmd.command,
            cmd.intent.as_str(),
            cmd.flags.len(),
            cmd.about
        );
    }
    out
}

/// Execute `whisper-apr surface`.
///
/// # Errors
/// Returns `CliError::InvalidArgument` if command surface introspection or
/// JSON serialization fails.
pub fn run_surface(args: &SurfaceArgs, global: &Args) -> CliResult<CommandResult> {
    let report = build_surface_report()?;
    let use_json = args.format == SurfaceFormat::Json || global.json;
    let rendered = if use_json {
        render_surface_json(&report)?
    } else {
        render_surface_human(&report)
    };
    println!("{rendered}");
    Ok(CommandResult::success(rendered))
}

#[cfg(test)]
#[path = "surface_tests.rs"]
mod tests;
