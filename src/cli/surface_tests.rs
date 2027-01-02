//! Unit and falsification tests for `whisper-apr surface` (#161 UG-S1).

use std::collections::BTreeSet;

use clap::{Command as ClapCommand, CommandFactory, Parser};

use super::*;
use crate::cli::args::{Args, Command};

#[test]
fn surface_covers_all_commands_with_bijection() {
    let report = build_surface_report().expect("every CLI command must have a declared intent");
    assert!(
        !report.commands.is_empty(),
        "surface report must list concrete CLI commands"
    );

    let report_paths: BTreeSet<String> = report.commands.iter().map(|c| c.path.join(" ")).collect();
    let known_paths: BTreeSet<String> = known_intent_paths()
        .into_iter()
        .map(ToString::to_string)
        .collect();

    assert_eq!(
        report_paths, known_paths,
        "surface report paths must match known_intent_paths() 1-to-1"
    );

    for path in &known_paths {
        assert!(
            classify_command_intent(path).is_some(),
            "known path '{path}' must map to a VerbIntent"
        );
    }
}

#[test]
fn every_listed_command_answers_help() {
    let root = Args::command();
    let report = build_surface_report_from_command(&root).expect("build surface report");
    verify_surface_coverage(&report, &root)
        .expect("every listed command must answer --help and match the CLI tree");

    for cmd in &report.commands {
        let mut argv = vec!["whisper-apr".to_string()];
        argv.extend(cmd.path.iter().cloned());
        argv.push("--help".to_string());
        let err = root
            .clone()
            .try_get_matches_from(argv)
            .expect_err("command --help must exit via DisplayHelp");
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::DisplayHelp,
            "expected DisplayHelp for '{}'",
            cmd.command
        );
    }
}

#[test]
fn unlisted_command_fails_coverage_check() {
    let root = Args::command();
    let mut report = build_surface_report_from_command(&root).expect("build surface report");

    // Plant 1: drop one command from the report -> verify_surface_coverage must fail.
    let dropped = report.commands.pop().expect("non-empty command list");
    let err = verify_surface_coverage(&report, &root)
        .expect_err("dropping a command from surface report must fail coverage verification");
    assert!(
        err.to_string().contains(&dropped.path.join(" ")),
        "error should name the unlisted command '{}', got: {err}",
        dropped.path.join(" ")
    );

    // Plant 2: add an unclassified subcommand to the clap tree -> both build and verify must fail.
    let extended_root = root.subcommand(ClapCommand::new("phantom-unlisted-cmd"));
    let build_err = build_surface_report_from_command(&extended_root)
        .expect_err("unclassified subcommand must fail build_surface_report_from_command");
    assert!(
        build_err.to_string().contains("phantom-unlisted-cmd"),
        "build error should name the unclassified command, got: {build_err}"
    );

    let full_report = build_surface_report().expect("build full report");
    let verify_err = verify_surface_coverage(&full_report, &extended_root)
        .expect_err("unlisted subcommand in CLI tree must fail verify_surface_coverage");
    assert!(
        verify_err.to_string().contains("phantom-unlisted-cmd"),
        "verify error should name the unlisted command, got: {verify_err}"
    );
}

#[test]
fn surface_json_is_deterministic_and_valid() {
    let report = build_surface_report().expect("build surface report");
    let json1 = render_surface_json(&report).expect("render json 1");
    let json2 = render_surface_json(&report).expect("render json 2");
    assert_eq!(json1, json2, "surface JSON output must be deterministic");

    let parsed: serde_json::Value = serde_json::from_str(&json1).expect("valid JSON");
    assert_eq!(parsed["schema"], "paiml-surface/v1");
    assert_eq!(parsed["tool"], "whisper-apr");
    assert_eq!(parsed["default_noun"], "audio");

    let allowed_intents = ["ask", "observe", "plan", "act", "change", "repair"];
    let commands = parsed["commands"]
        .as_array()
        .expect("commands must be a JSON array");
    assert!(
        commands.len() > 30,
        "expected >30 leaf commands, got {}",
        commands.len()
    );
    for cmd in commands {
        let intent = cmd["intent"]
            .as_str()
            .expect("each command must declare a string intent");
        assert!(
            allowed_intents.contains(&intent),
            "unexpected intent '{intent}' for {}",
            cmd["command"]
        );
        assert!(
            cmd["flags"].is_array(),
            "each command must expose a flags array"
        );
    }

    // Spot-check representative commands and their flags.
    let find_cmd = |path: &[&str]| {
        report
            .commands
            .iter()
            .find(|c| c.path.iter().map(String::as_str).eq(path.iter().copied()))
            .unwrap_or_else(|| panic!("missing expected command {path:?}"))
    };

    let transcribe = find_cmd(&["transcribe"]);
    assert_eq!(transcribe.intent, VerbIntent::Act);
    assert!(
        transcribe
            .flags
            .iter()
            .any(|f| f.long.as_deref() == Some("--file")),
        "transcribe must list --file"
    );

    let surface = find_cmd(&["surface"]);
    assert_eq!(surface.intent, VerbIntent::Ask);
    assert!(
        surface
            .flags
            .iter()
            .any(|f| f.long.as_deref() == Some("--format")),
        "surface must list --format"
    );

    let model_dl = find_cmd(&["model", "download"]);
    assert_eq!(model_dl.intent, VerbIntent::Change);

    let apr_inspect = find_cmd(&["apr", "inspect"]);
    assert_eq!(apr_inspect.intent, VerbIntent::Observe);
}

#[test]
fn surface_cli_parses_format_and_global_json_alias() {
    let default_args =
        Args::try_parse_from(["whisper-apr", "surface"]).expect("parse default surface");
    let Command::Surface(s_default) = &default_args.command else {
        panic!("expected Command::Surface");
    };
    assert_eq!(s_default.format, SurfaceFormat::Human);
    assert!(!default_args.json);

    let json_args = Args::try_parse_from(["whisper-apr", "surface", "--format", "json"])
        .expect("parse surface --format json");
    let Command::Surface(s_json) = &json_args.command else {
        panic!("expected Command::Surface");
    };
    assert_eq!(s_json.format, SurfaceFormat::Json);
    let json_res = run_surface(s_json, &json_args).expect("run_surface json");
    assert!(json_res.success);
    assert!(json_res.message.contains("\"paiml-surface/v1\""));

    let global_json_args =
        Args::try_parse_from(["whisper-apr", "--json", "surface"]).expect("parse --json surface");
    let Command::Surface(s_global) = &global_json_args.command else {
        panic!("expected Command::Surface");
    };
    assert!(global_json_args.json);
    let alias_res = run_surface(s_global, &global_json_args).expect("run_surface --json");
    assert!(alias_res.success);
    assert!(alias_res.message.contains("\"paiml-surface/v1\""));

    let human_args = Args::try_parse_from(["whisper-apr", "surface", "--format", "human"])
        .expect("parse surface --format human");
    let Command::Surface(s_human) = &human_args.command else {
        panic!("expected Command::Surface");
    };
    let human_res = run_surface(s_human, &human_args).expect("run_surface human");
    assert!(human_res.success);
    assert!(human_res.message.contains("whisper-apr surface"));
}
