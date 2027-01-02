//! Unit and falsification tests for `whisper-apr audio comply` (#161 UG-S2).

use std::path::PathBuf;

use clap::Parser;
use tempfile::TempDir;

use super::*;
use crate::cli::args::{Args, Command};

#[test]
fn self_test_passes_with_all_rules_enabled() {
    let report = run_self_test();
    assert_eq!(
        report.verdict,
        ComplyVerdict::Pass,
        "self-test failed: {:?}",
        report.violations
    );
    assert_eq!(report.exit_code, 0);
    assert!(report.violations.is_empty());
    assert_eq!(report.schema, "paiml-comply/v1");
}

#[test]
fn reverting_any_one_rule_turns_self_test_red() {
    let rule_names = [
        "model_contract",
        "audio_input",
        "memory_plan",
        "output_contract",
    ];
    for (idx, name) in rule_names.iter().enumerate() {
        let mut mask = [true, true, true, true];
        mask[idx] = false;
        let report = run_self_test_with_mask(mask);
        assert_eq!(
            report.verdict,
            ComplyVerdict::Broken,
            "reverting rule '{name}' must turn --self-test red"
        );
        assert_eq!(
            report.exit_code, 3,
            "reverting rule '{name}' must exit 3 (broken), got {}",
            report.exit_code
        );
        assert!(
            !report.violations.is_empty(),
            "reverting rule '{name}' must record at least one self-test failure"
        );
    }
}

#[test]
fn three_planted_faults_report_three_violations_in_one_pass() {
    let dir = TempDir::new().expect("tempdir");
    let mut bad_apr = build_self_test_valid_apr().expect("build valid apr");
    let last = bad_apr.len() - 1;
    bad_apr[last] ^= 0xFF;

    let bad_apr_path = dir.path().join("corrupt.apr");
    let bad_audio_path = dir.path().join("bad.xyz");
    std::fs::write(&bad_apr_path, &bad_apr).expect("write bad apr");
    std::fs::write(&bad_audio_path, b"not audio").expect("write bad audio");

    let args = AudioComplyArgs {
        target: Some(bad_audio_path),
        model: Some(bad_apr_path),
        output: Some(dir.path().join("out.txt")),
        output_format: "bogus".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };

    let report = evaluate_comply(
        &args,
        ComplyEnv {
            available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
        },
    );
    assert_eq!(report.verdict, ComplyVerdict::Fail);
    assert_eq!(report.exit_code, 1);
    assert_eq!(
        report.violations.len(),
        3,
        "expected 3 violations in one pass, got {:?}",
        report.violations
    );

    let ids: Vec<&str> = report
        .violations
        .iter()
        .map(|v| v.rule_id.as_str())
        .collect();
    assert_eq!(
        ids,
        vec!["model_contract", "audio_input", "output_contract"]
    );
}

#[test]
fn empty_target_exits_2() {
    let env = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };

    // Case 1: None
    let none_args = AudioComplyArgs {
        target: None,
        model: None,
        output: None,
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };
    let rep_none = evaluate_comply(&none_args, env);
    assert_eq!(rep_none.verdict, ComplyVerdict::NoVerdict);
    assert_eq!(rep_none.exit_code, 2);

    // Case 2: empty PathBuf
    let empty_path_args = AudioComplyArgs {
        target: Some(PathBuf::new()),
        ..none_args.clone()
    };
    let rep_empty = evaluate_comply(&empty_path_args, env);
    assert_eq!(rep_empty.verdict, ComplyVerdict::NoVerdict);
    assert_eq!(rep_empty.exit_code, 2);

    // Case 3: empty directory
    let dir = TempDir::new().expect("tempdir");
    let empty_dir_args = AudioComplyArgs {
        target: Some(dir.path().to_path_buf()),
        ..none_args
    };
    let rep_dir = evaluate_comply(&empty_dir_args, env);
    assert_eq!(rep_dir.verdict, ComplyVerdict::NoVerdict);
    assert_eq!(rep_dir.exit_code, 2);
}

#[test]
fn two_runs_produce_identical_bytes() {
    let dir = TempDir::new().expect("tempdir");
    let good_apr = dir.path().join("good.apr");
    let good_wav = dir.path().join("good.wav");
    let good_out = dir.path().join("out.srt");
    std::fs::write(&good_apr, build_self_test_valid_apr().expect("apr")).expect("write apr");
    std::fs::write(&good_wav, build_self_test_valid_wav()).expect("write wav");

    let env = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };
    let args = AudioComplyArgs {
        target: Some(good_wav),
        model: Some(good_apr),
        output: Some(good_out.clone()),
        output_format: "srt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };

    let rep1 = evaluate_comply(&args, env);
    let rep2 = evaluate_comply(&args, env);
    assert_eq!(rep1, rep2);
    assert_eq!(rep1.exit_code, 0);
    assert!(
        !good_out.exists(),
        "audio comply must not create or write the output file"
    );

    let json1 = render_comply_json(&rep1).expect("json 1");
    let json2 = render_comply_json(&rep2).expect("json 2");
    assert_eq!(json1, json2, "two runs must produce identical JSON bytes");

    let parsed: serde_json::Value = serde_json::from_str(&json1).expect("valid JSON");
    assert_eq!(parsed["schema"], "paiml-comply/v1");
    assert_eq!(parsed["verdict"], "pass");
    assert_eq!(parsed["exit_code"], 0);

    let human1 = render_comply_human(&rep1);
    let human2 = render_comply_human(&rep2);
    assert_eq!(
        human1, human2,
        "two runs must produce identical human bytes"
    );
}

#[test]
fn cli_parses_audio_comply_and_global_json_alias() {
    let parsed = Args::try_parse_from([
        "whisper-apr",
        "audio",
        "comply",
        "--self-test",
        "--format",
        "json",
    ])
    .expect("parse audio comply --self-test --format json");
    let Command::Audio(audio_args) = &parsed.command else {
        panic!("expected Command::Audio");
    };
    let res = run_audio(audio_args, &parsed).expect("run_audio");
    assert!(res.success);
    assert_eq!(res.exit_code, Some(0));
    assert!(res.message.contains("\"paiml-comply/v1\""));

    let global_json =
        Args::try_parse_from(["whisper-apr", "--json", "audio", "comply", "--self-test"])
            .expect("parse --json audio comply --self-test");
    let Command::Audio(audio_global) = &global_json.command else {
        panic!("expected Command::Audio");
    };
    let res_global = run_audio(audio_global, &global_json).expect("run_audio --json");
    assert_eq!(res_global.exit_code, Some(0));
    assert!(res_global.message.contains("\"paiml-comply/v1\""));

    let unknown = Args::try_parse_from(["whisper-apr", "audio", "comply", "--no-such-flag"])
        .expect_err("unknown flag must fail");
    assert_eq!(unknown.exit_code(), 2);
}
