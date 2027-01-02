//! Unit and falsification tests for `whisper-apr audio score` (#161 UG-S3).

use std::path::PathBuf;

use clap::{CommandFactory, Parser};
use tempfile::TempDir;

use super::*;
use crate::cli::args::{Args, Command};
use crate::cli::audio_comply::run_audio;

fn ample_env() -> ComplyEnv {
    ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    }
}

fn setup_good_fixture(dir: &TempDir) -> (AudioScoreArgs, Vec<u8>, Vec<u8>) {
    let apr_bytes = build_self_test_valid_apr().expect("build valid apr");
    let wav_bytes = build_self_test_valid_wav();
    let apr_path = dir.path().join("good.apr");
    let wav_path = dir.path().join("good.wav");
    let out_path = dir.path().join("out.txt");
    std::fs::write(&apr_path, &apr_bytes).expect("write good apr");
    std::fs::write(&wav_path, &wav_bytes).expect("write good wav");

    let args = AudioScoreArgs {
        target: Some(wav_path),
        model: Some(apr_path),
        output: Some(out_path),
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };
    (args, apr_bytes, wav_bytes)
}

#[test]
fn good_fixture_scores_100_across_all_four_dimensions() {
    let dir = TempDir::new().expect("tempdir");
    let (args, _, _) = setup_good_fixture(&dir);

    let report = evaluate_score(&args, ample_env());
    assert_eq!(report.schema, "paiml-score/v1");
    assert_eq!(report.noun, "audio");
    assert_eq!(report.verb, "score");
    assert_eq!(report.verdict, ComplyVerdict::Pass);
    assert_eq!(report.exit_code, 0);
    assert_eq!(report.overall_score, 100);
    assert_eq!(report.max_score, 100);
    assert_eq!(report.dimensions.len(), 4);
    assert!(report.violations.is_empty());
    assert!(!report.after_act.is_empty());
    for dim in &report.dimensions {
        assert!(dim.measured, "dimension {} must be measured", dim.dimension);
        assert!(dim.passed, "dimension {} must pass", dim.dimension);
        assert_eq!(dim.score, 100);
        assert_eq!(dim.max_score, 100);
    }
}

#[test]
fn deleting_content_from_good_fixture_never_raises_score() {
    let dir = TempDir::new().expect("tempdir");
    let (good_args, apr_bytes, wav_bytes) = setup_good_fixture(&dir);
    let baseline = evaluate_score(&good_args, ample_env());
    assert_eq!(baseline.overall_score, 100);

    let empty_wav = dir.path().join("empty.wav");
    let half_wav = dir.path().join("half.wav");
    let missing_wav = dir.path().join("missing.wav");
    std::fs::write(&empty_wav, []).expect("write empty wav");
    std::fs::write(&half_wav, &wav_bytes[..20]).expect("write truncated wav");

    let empty_apr = dir.path().join("empty.apr");
    let half_apr = dir.path().join("half.apr");
    let flipped_apr = dir.path().join("flipped.apr");
    let missing_apr = dir.path().join("missing.apr");
    std::fs::write(&empty_apr, []).expect("write empty apr");
    std::fs::write(&half_apr, &apr_bytes[..apr_bytes.len() / 2]).expect("write half apr");
    let mut corrupt = apr_bytes;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xFF;
    std::fs::write(&flipped_apr, &corrupt).expect("write flipped apr");

    let variants: Vec<(&str, AudioScoreArgs)> = vec![
        (
            "empty_wav",
            AudioScoreArgs {
                target: Some(empty_wav),
                ..good_args.clone()
            },
        ),
        (
            "half_wav",
            AudioScoreArgs {
                target: Some(half_wav),
                ..good_args.clone()
            },
        ),
        (
            "missing_wav",
            AudioScoreArgs {
                target: Some(missing_wav),
                ..good_args.clone()
            },
        ),
        (
            "empty_apr",
            AudioScoreArgs {
                model: Some(empty_apr),
                ..good_args.clone()
            },
        ),
        (
            "half_apr",
            AudioScoreArgs {
                model: Some(half_apr),
                ..good_args.clone()
            },
        ),
        (
            "flipped_apr",
            AudioScoreArgs {
                model: Some(flipped_apr),
                ..good_args.clone()
            },
        ),
        (
            "missing_apr",
            AudioScoreArgs {
                model: Some(missing_apr),
                ..good_args.clone()
            },
        ),
        (
            "missing_output_parent",
            AudioScoreArgs {
                output: Some(dir.path().join("no_such_dir").join("out.txt")),
                ..good_args
            },
        ),
    ];

    for (label, variant_args) in variants {
        let rep = evaluate_score(&variant_args, ample_env());
        assert!(
            rep.overall_score < baseline.overall_score,
            "deleting/corrupting content ({label}) must lower score below {}, got {}",
            baseline.overall_score,
            rep.overall_score
        );
        for (dim, base_dim) in rep.dimensions.iter().zip(baseline.dimensions.iter()) {
            assert!(
                dim.score <= base_dim.score,
                "variant {label} raised dimension {} from {} to {}",
                dim.dimension,
                base_dim.score,
                dim.score
            );
        }
    }
}

#[test]
fn not_measured_dimensions_always_score_zero() {
    let dir = TempDir::new().expect("tempdir");
    let (good_args, _, _) = setup_good_fixture(&dir);

    // Case 1: unreadable host memory -> memory_plan unmeasured, score=0, exit 2.
    let unmeasured = evaluate_score(
        &good_args,
        ComplyEnv {
            available_memory_bytes: None,
        },
    );
    assert_eq!(unmeasured.verdict, ComplyVerdict::NoVerdict);
    assert_eq!(unmeasured.exit_code, 2);
    assert_eq!(unmeasured.overall_score, 75);
    let mem_dim = unmeasured
        .dimensions
        .iter()
        .find(|d| d.dimension == "memory_plan")
        .expect("memory_plan dimension");
    assert!(!mem_dim.measured);
    assert_eq!(mem_dim.score, 0);

    // Case 2: missing model -> model_contract fails AND memory_plan is unmeasured (0, not 100).
    let no_model = evaluate_score(
        &AudioScoreArgs {
            model: None,
            ..good_args
        },
        ample_env(),
    );
    assert_eq!(no_model.verdict, ComplyVerdict::Fail);
    assert_eq!(no_model.exit_code, 1);
    let mem_no_model = no_model
        .dimensions
        .iter()
        .find(|d| d.dimension == "memory_plan")
        .expect("memory_plan dimension");
    assert!(!mem_no_model.measured);
    assert_eq!(mem_no_model.score, 0);

    // Case 3: empty targets (None, empty PathBuf, empty dir) -> all 4 unmeasured, score=0, exit 2.
    let empty_dir = TempDir::new().expect("empty dir");
    for target in [
        None,
        Some(PathBuf::new()),
        Some(empty_dir.path().to_path_buf()),
    ] {
        let rep = evaluate_score(
            &AudioScoreArgs {
                target,
                model: None,
                output: None,
                output_format: "txt".to_string(),
                gpu: false,
                format: SurfaceFormat::Json,
                self_test: false,
            },
            ample_env(),
        );
        assert_eq!(rep.verdict, ComplyVerdict::NoVerdict);
        assert_eq!(rep.exit_code, 2);
        assert_eq!(rep.overall_score, 0);
        assert_eq!(rep.dimensions.len(), 4);
        assert!(rep.dimensions.iter().all(|d| !d.measured && d.score == 0));
    }
}

#[test]
fn partial_failures_score_deterministically() {
    let dir = TempDir::new().expect("tempdir");
    let (good_args, _, _) = setup_good_fixture(&dir);

    // 1 fault (output_contract) -> 75
    let one_fault = evaluate_score(
        &AudioScoreArgs {
            output_format: "bogus".to_string(),
            ..good_args.clone()
        },
        ample_env(),
    );
    assert_eq!(one_fault.overall_score, 75);
    assert_eq!(one_fault.exit_code, 1);

    // 2 faults (output_contract + memory_plan) -> 50
    let two_faults = evaluate_score(
        &AudioScoreArgs {
            output_format: "bogus".to_string(),
            ..good_args.clone()
        },
        ComplyEnv {
            available_memory_bytes: Some(1024),
        },
    );
    assert_eq!(two_faults.overall_score, 50);
    assert_eq!(two_faults.exit_code, 1);

    // model + audio + output faults (memory_plan also unmeasured=0) -> 0
    let all_zero = evaluate_score(
        &AudioScoreArgs {
            target: Some(dir.path().join("bad.xyz")),
            model: None,
            output_format: "bogus".to_string(),
            ..good_args
        },
        ample_env(),
    );
    assert_eq!(all_zero.overall_score, 0);
    assert_eq!(all_zero.exit_code, 1);
}

#[test]
fn two_runs_produce_identical_bytes_and_human_output_names_schema() {
    let dir = TempDir::new().expect("tempdir");
    let (args, _, _) = setup_good_fixture(&dir);

    let rep1 = evaluate_score(&args, ample_env());
    let rep2 = evaluate_score(&args, ample_env());
    assert_eq!(rep1, rep2);

    let json1 = render_score_json(&rep1).expect("json 1");
    let json2 = render_score_json(&rep2).expect("json 2");
    assert_eq!(json1, json2, "two runs must produce identical JSON bytes");

    let human = render_score_human(&rep1);
    assert!(human.contains("paiml-score/v1"));
    assert!(human.contains("score: 100/100"));
}

#[test]
fn self_test_passes_and_reverting_any_rule_turns_it_red() {
    let pass = run_score_self_test();
    assert_eq!(
        pass.verdict,
        ComplyVerdict::Pass,
        "score self-test failed: {:?}",
        pass.violations
    );
    assert_eq!(pass.exit_code, 0);
    assert_eq!(pass.overall_score, 100);
    assert_eq!(pass.schema, "paiml-score/v1");

    for (idx, name) in CANONICAL_RULE_IDS.iter().enumerate() {
        let mut mask = [true, true, true, true];
        mask[idx] = false;
        let rep = run_score_self_test_with_mask(mask);
        assert_eq!(
            rep.verdict,
            ComplyVerdict::Broken,
            "reverting rule '{name}' must turn audio score --self-test red"
        );
        assert_eq!(
            rep.exit_code, 3,
            "reverting rule '{name}' must exit 3 (broken), got {}",
            rep.exit_code
        );
        assert!(!rep.violations.is_empty());
    }
}

#[test]
fn cli_parses_audio_score_enforces_exit_2_on_unknown_flag_and_has_no_disable_flags() {
    let parsed = Args::try_parse_from([
        "whisper-apr",
        "audio",
        "score",
        "--self-test",
        "--format",
        "json",
    ])
    .expect("parse audio score --self-test --format json");
    let Command::Audio(audio_args) = &parsed.command else {
        panic!("expected Command::Audio");
    };
    let res = run_audio(audio_args, &parsed).expect("run_audio score");
    assert!(res.success);
    assert_eq!(res.exit_code, Some(0));
    assert!(res.message.contains("\"paiml-score/v1\""));

    let unknown = Args::try_parse_from(["whisper-apr", "audio", "score", "--unknown-flag"])
        .expect_err("unknown flag must fail");
    assert_eq!(unknown.exit_code(), 2);

    let root = Args::command();
    let audio_cmd = root
        .get_subcommands()
        .find(|c| c.get_name() == "audio")
        .expect("audio subcommand");
    let score_cmd = audio_cmd
        .get_subcommands()
        .find(|c| c.get_name() == "score")
        .expect("score subcommand");
    for arg in score_cmd.get_arguments() {
        let long = arg.get_long().unwrap_or("");
        for forbidden in ["skip", "no-check", "ignore", "force", "disable"] {
            assert!(
                !long.contains(forbidden),
                "audio score must not expose rule-disabling flag --{long}"
            );
        }
    }
}
