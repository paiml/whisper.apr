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

#[test]
fn act_transcribe_refusal_matches_audio_comply_report_byte_for_byte() {
    let dir = TempDir::new().expect("tempdir");
    let mut bad_apr = build_self_test_valid_apr().expect("build valid apr");
    let last = bad_apr.len() - 1;
    bad_apr[last] ^= 0xFF;

    let bad_apr_path = dir.path().join("corrupt.apr");
    let bad_audio_path = dir.path().join("bad.xyz");
    let bad_out_path = dir.path().join("no-such-subdir").join("out.txt");
    std::fs::write(&bad_apr_path, &bad_apr).expect("write bad apr");
    std::fs::write(&bad_audio_path, b"not audio").expect("write bad audio");

    let apr_str = bad_apr_path.to_string_lossy().into_owned();
    let audio_str = bad_audio_path.to_string_lossy().into_owned();
    let out_str = bad_out_path.to_string_lossy().into_owned();
    let fixed_env = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };

    for use_json in [true, false] {
        let mut comply_argv = vec!["whisper-apr"];
        let mut act_argv = vec!["whisper-apr"];
        if use_json {
            comply_argv.push("--json");
            act_argv.push("--json");
        }
        comply_argv.extend_from_slice(&[
            "audio",
            "comply",
            &audio_str,
            "--model",
            &apr_str,
            "--output",
            &out_str,
            "--output-format",
            "txt",
        ]);
        act_argv.extend_from_slice(&[
            "transcribe",
            "-f",
            &audio_str,
            "--model-path",
            &apr_str,
            "--output-file",
            &out_str,
            "--format",
            "txt",
        ]);

        let parsed_comply = Args::try_parse_from(comply_argv).expect("parse audio comply");
        let Command::Audio(audio_args) = &parsed_comply.command else {
            panic!("expected Command::Audio");
        };
        let AudioAction::Comply(ref direct_comply_args) = audio_args.action else {
            panic!("expected AudioAction::Comply");
        };
        let comply_res = run_audio(audio_args, &parsed_comply).expect("run_audio comply");
        assert_eq!(comply_res.exit_code, Some(1));

        let parsed_act = Args::try_parse_from(act_argv).expect("parse transcribe");
        let Command::Transcribe(t_args) = &parsed_act.command else {
            panic!("expected Command::Transcribe");
        };

        // 1. Deterministic fixed-env byte-for-byte parity (immune to live /proc/meminfo jitter)
        let fixed_direct = evaluate_comply(direct_comply_args, fixed_env);
        let expected_fixed = if use_json {
            render_comply_json(&fixed_direct).expect("render fixed json")
        } else {
            render_comply_human(&fixed_direct)
        };
        let act_comply_args = comply_args_for_transcribe(t_args, false, &parsed_act);
        let fixed_err = enforce_audio_comply_with_env(&act_comply_args, fixed_env, use_json)
            .expect_err("fixed-env gate must refuse");
        match fixed_err {
            CliError::ComplianceFailed { exit_code, report } => {
                assert_eq!(exit_code, fixed_direct.exit_code);
                assert_eq!(
                    report, expected_fixed,
                    "pre-act gate report must match audio comply byte-for-byte (json={use_json})"
                );
            }
            other => panic!("expected ComplianceFailed, got {other:?}"),
        }

        // 2. End-to-end live run_transcribe refusal matches run_audio_comply
        let err = crate::cli::commands::run_transcribe(t_args.clone(), &parsed_act)
            .expect_err("transcribe must refuse when comply fails");
        match err {
            CliError::ComplianceFailed { exit_code, report } => {
                assert_eq!(exit_code, 1);
                if use_json {
                    let act_val: serde_json::Value =
                        serde_json::from_str(&report).expect("valid act comply JSON");
                    let direct_val: serde_json::Value =
                        serde_json::from_str(&comply_res.message).expect("valid comply JSON");
                    assert_eq!(act_val["schema"], "paiml-comply/v1");
                    assert_eq!(act_val["verdict"], direct_val["verdict"]);
                    assert_eq!(act_val["exit_code"], direct_val["exit_code"]);
                    assert_eq!(act_val["target"], direct_val["target"]);
                    assert_eq!(act_val["violations"], direct_val["violations"]);
                    assert_eq!(
                        act_val["after_act"],
                        serde_json::json!(["transcription_wer", "rtf_latency"])
                    );
                    let rule_status = |v: &serde_json::Value| -> Vec<(String, bool)> {
                        v["rules"]
                            .as_array()
                            .expect("rules array")
                            .iter()
                            .map(|r| {
                                (
                                    r["rule_id"].as_str().expect("rule_id").to_string(),
                                    r["passed"].as_bool().expect("passed"),
                                )
                            })
                            .collect()
                    };
                    assert_eq!(rule_status(&act_val), rule_status(&direct_val));
                } else {
                    assert!(
                        report.contains("After act: transcription_wer, rtf_latency"),
                        "human report must list after_act: {report}"
                    );
                    assert!(report.contains("Violations (3):"), "{report}");
                }
            }
            other => panic!("expected ComplianceFailed, got {other:?}"),
        }
    }
}

#[test]
fn act_batch_and_transcribe_folder_refuse_with_comply_report_and_write_nothing() {
    let dir = TempDir::new().expect("tempdir");
    let cache_dir = dir.path().join("cache");
    let input_dir = dir.path().join("in");
    let output_dir = dir.path().join("out");
    std::fs::create_dir_all(&cache_dir).expect("create cache");
    std::fs::create_dir_all(&input_dir).expect("create in");
    std::fs::create_dir_all(&output_dir).expect("create out");

    let wav_path = input_dir.join("clip.wav");
    std::fs::write(&wav_path, build_self_test_valid_wav()).expect("write wav");
    let bad_model = cache_dir.join(crate::cli::model_loader::get_model_filename(
        crate::cli::args::ModelSize::Tiny,
    ));
    std::fs::write(&bad_model, b"CORRUPT_APR_UG_S4").expect("write corrupt model");

    let wav_str = wav_path.to_string_lossy().into_owned();
    let cache_str = cache_dir.to_string_lossy().into_owned();
    let in_str = input_dir.to_string_lossy().into_owned();
    let out_str = output_dir.to_string_lossy().into_owned();

    // 1. batch
    let parsed_batch = Args::try_parse_from([
        "whisper-apr",
        "--json",
        "batch",
        &wav_str,
        "--model",
        "tiny",
        "--cache-dir",
        &cache_str,
        "--output-dir",
        &out_str,
    ])
    .expect("parse batch");
    let Command::Batch(b_args) = &parsed_batch.command else {
        panic!("expected Command::Batch");
    };
    let batch_err = crate::cli::commands::run_batch(b_args.clone(), &parsed_batch)
        .expect_err("batch must refuse corrupt model");
    match batch_err {
        CliError::ComplianceFailed { exit_code, report } => {
            assert_eq!(exit_code, 1);
            let parsed: serde_json::Value = serde_json::from_str(&report).expect("batch JSON");
            assert_eq!(parsed["schema"], "paiml-comply/v1");
            assert!(report.contains("model_contract"));
            assert_eq!(
                parsed["after_act"],
                serde_json::json!(["transcription_wer", "rtf_latency"])
            );
        }
        other => panic!("expected ComplianceFailed from batch, got {other:?}"),
    }

    // 2. transcribe-folder
    let parsed_folder = Args::try_parse_from([
        "whisper-apr",
        "--json",
        "transcribe-folder",
        "--input-dir",
        &in_str,
        "--output-dir",
        &out_str,
        "--model",
        "tiny",
        "--cache-dir",
        &cache_str,
    ])
    .expect("parse transcribe-folder");
    let Command::TranscribeFolder(tf_args) = &parsed_folder.command else {
        panic!("expected Command::TranscribeFolder");
    };
    let folder_err = crate::cli::commands::run_transcribe_folder(tf_args.clone(), &parsed_folder)
        .expect_err("transcribe-folder must refuse corrupt model");
    match folder_err {
        CliError::ComplianceFailed { exit_code, report } => {
            assert_eq!(exit_code, 1);
            let parsed: serde_json::Value = serde_json::from_str(&report).expect("folder JSON");
            assert_eq!(parsed["schema"], "paiml-comply/v1");
            assert!(report.contains("model_contract"));
            assert_eq!(
                parsed["after_act"],
                serde_json::json!(["transcription_wer", "rtf_latency"])
            );
        }
        other => panic!("expected ComplianceFailed from transcribe-folder, got {other:?}"),
    }

    // Anti-act assertion: zero output files written
    let written: Vec<_> = std::fs::read_dir(&output_dir)
        .expect("read output_dir")
        .filter_map(Result::ok)
        .collect();
    assert!(
        written.is_empty(),
        "refused act must not write any output files, found {written:?}"
    );
}

#[test]
fn act_transcribe_folder_empty_dir_exits_2_no_verdict() {
    let dir = TempDir::new().expect("tempdir");
    let empty_in = dir.path().join("empty_in");
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&empty_in).expect("create empty_in");
    std::fs::create_dir_all(&out_dir).expect("create out");

    let in_str = empty_in.to_string_lossy().into_owned();
    let out_str = out_dir.to_string_lossy().into_owned();
    let parsed = Args::try_parse_from([
        "whisper-apr",
        "--json",
        "transcribe-folder",
        "--input-dir",
        &in_str,
        "--output-dir",
        &out_str,
    ])
    .expect("parse transcribe-folder");
    let Command::TranscribeFolder(tf_args) = &parsed.command else {
        panic!("expected Command::TranscribeFolder");
    };
    let err = crate::cli::commands::run_transcribe_folder(tf_args.clone(), &parsed)
        .expect_err("empty folder must refuse with exit 2");
    match err {
        CliError::ComplianceFailed { exit_code, report } => {
            assert_eq!(exit_code, 2);
            let parsed_json: serde_json::Value =
                serde_json::from_str(&report).expect("valid comply JSON");
            assert_eq!(parsed_json["verdict"], "no_verdict");
            assert_eq!(parsed_json["exit_code"], 2);
        }
        other => panic!("expected ComplianceFailed(exit_code=2), got {other:?}"),
    }
}

#[test]
fn audio_comply_accepts_valid_directory_and_parakeet_apr() {
    let dir = TempDir::new().expect("tempdir");
    let audio_dir = dir.path().join("audio");
    std::fs::create_dir_all(&audio_dir).expect("create audio dir");
    let wav_path = audio_dir.join("clip.wav");
    std::fs::write(&wav_path, build_self_test_valid_wav()).expect("write wav");

    let good_apr = dir.path().join("good.apr");
    std::fs::write(&good_apr, build_self_test_valid_apr().expect("valid apr")).expect("write apr");

    let env = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };

    // 1. Directory target with valid Whisper APR passes
    let dir_args = AudioComplyArgs {
        target: Some(audio_dir),
        model: Some(good_apr),
        output: None,
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };
    let dir_rep = evaluate_comply(&dir_args, env);
    assert_eq!(
        dir_rep.exit_code, 0,
        "valid directory must comply: {:?}",
        dir_rep.violations
    );

    // 2. Valid Parakeet APR2_TDT bundle passes
    let bundle = crate::format::parakeet_apr_io::ParakeetAprBundle {
        metadata: crate::format::parakeet_apr_io::ParakeetAprMetadata {
            arch: "parakeet-tdt-0.6b-v3".to_string(),
            license: "CC-BY-4.0".to_string(),
            attribution: "NVIDIA NeMo".to_string(),
            quant: "fp32".to_string(),
            num_tensors: 1,
        },
        f32_tensors: vec![(
            "encoder.w".to_string(),
            vec![2, 2],
            vec![0.1, 0.2, 0.3, 0.4],
        )],
        int4_tensors: Vec::new(),
        vocab: vec!["<blk>".to_string(), "hi".to_string()],
    };
    let parakeet_bytes =
        crate::format::parakeet_apr_io::write_parakeet_apr_bytes(&bundle).expect("write parakeet");
    let parakeet_path = dir.path().join("parakeet.apr");
    std::fs::write(&parakeet_path, &parakeet_bytes).expect("write parakeet file");

    let pk_args = AudioComplyArgs {
        target: Some(wav_path),
        model: Some(parakeet_path),
        output: None,
        output_format: "txt".to_string(),
        gpu: false,
        format: SurfaceFormat::Json,
        self_test: false,
    };
    let pk_rep = evaluate_comply(&pk_args, env);
    assert_eq!(
        pk_rep.exit_code, 0,
        "valid Parakeet APR2_TDT must comply: {:?}",
        pk_rep.violations
    );
}

fn build_whisper_fixture_with_ln_means(
    enc_ln_mean: f32,
    dec_ln_mean: f32,
    use_hf_names: bool,
    vocab_rows: usize,
    extra_f16_bits: Option<&[u16]>,
) -> Vec<u8> {
    let mut meta = AprV2Metadata::new("speech-recognition");
    meta.architecture = Some("whisper".to_string());
    meta.vocab_size = Some(16);
    meta.hidden_size = Some(8);
    meta.num_layers = Some(0);
    meta.num_heads = Some(2);
    meta.custom.insert("n_audio_state".into(), json!(8));
    meta.custom.insert("n_audio_layer".into(), json!(0));
    meta.custom.insert("n_audio_head".into(), json!(2));
    meta.custom.insert("n_audio_ctx".into(), json!(1500));
    meta.custom.insert("n_text_ctx".into(), json!(448));
    meta.custom.insert("n_mels".into(), json!(80));
    meta.custom.insert("model_family".into(), json!("whisper"));

    let mut writer = AprV2Writer::new(meta);
    let tok_name = if use_hf_names {
        "decoder.embed_tokens.weight"
    } else {
        "decoder.token_embedding"
    };
    let enc_pos_name = if use_hf_names {
        "encoder.embed_positions.weight"
    } else {
        "encoder.positional_embedding"
    };
    let dec_pos_name = if use_hf_names {
        "decoder.embed_positions.weight"
    } else {
        "decoder.positional_embedding"
    };

    writer.add_f32_tensor(
        tok_name,
        vec![vocab_rows, 8],
        &vec![0.05_f32; vocab_rows * 8],
    );
    writer.add_f32_tensor(enc_pos_name, vec![1500, 8], &vec![0.02_f32; 1500 * 8]);
    writer.add_f32_tensor(dec_pos_name, vec![448, 8], &vec![0.02_f32; 448 * 8]);
    writer.add_f32_tensor(
        "encoder.conv1.weight",
        vec![8, 80, 3],
        &vec![0.03_f32; 8 * 80 * 3],
    );
    writer.add_f32_tensor("encoder.conv1.bias", vec![8], &[0.01_f32; 8]);
    writer.add_f32_tensor(
        "encoder.conv2.weight",
        vec![8, 8, 3],
        &vec![0.03_f32; 8 * 8 * 3],
    );
    writer.add_f32_tensor("encoder.conv2.bias", vec![8], &[0.01_f32; 8]);
    writer.add_f32_tensor("encoder.layer_norm.weight", vec![8], &[enc_ln_mean; 8]);
    writer.add_f32_tensor("encoder.layer_norm.bias", vec![8], &[0.01_f32; 8]);
    writer.add_f32_tensor("decoder.layer_norm.weight", vec![8], &[dec_ln_mean; 8]);
    writer.add_f32_tensor("decoder.layer_norm.bias", vec![8], &[0.01_f32; 8]);
    writer.add_tensor("__vocab__", TensorDType::U8, vec![4], vec![1, 2, 3, 4]);

    if let Some(bits) = extra_f16_bits {
        let mut raw = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            raw.extend_from_slice(&b.to_le_bytes());
        }
        writer.add_tensor(
            "decoder.extra_f16.weight",
            TensorDType::F16,
            vec![bits.len()],
            raw,
        );
    }

    writer.write().expect("serialize fixture")
}

#[test]
fn real_whisper_ln_means_and_hf_names_pass_comply() {
    let dir = TempDir::new().expect("tempdir");
    let wav_path = dir.path().join("ok.wav");
    std::fs::write(&wav_path, build_self_test_valid_wav()).expect("write wav");

    // Mirrors real OpenAI Whisper distributions: encoder LN mean=0.40 (large-v3-turbo),
    // decoder LN mean=11.1 (tiny), HF tensor names, __vocab__ U8 tensor, and valid F16 weights (1.0 = 0x3C00).
    let apr_bytes = build_whisper_fixture_with_ln_means(
        0.40,
        11.1,
        true,
        16,
        Some(&[0x3C00, 0x3800, 0xBC00, 0x4000]),
    );
    let apr_path = dir.path().join("real-dist.apr");
    std::fs::write(&apr_path, &apr_bytes).expect("write apr");

    let rep = evaluate_comply(
        &AudioComplyArgs {
            target: Some(wav_path),
            model: Some(apr_path),
            output: None,
            output_format: "txt".to_string(),
            gpu: false,
            format: SurfaceFormat::Json,
            self_test: false,
        },
        ComplyEnv {
            available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
        },
    );
    assert_eq!(
        rep.verdict,
        ComplyVerdict::Pass,
        "real Whisper LN means (0.40 / 11.1) must pass comply: {:?}",
        rep.violations
    );
    assert_eq!(rep.exit_code, 0);
}

#[test]
fn corrupt_crc32_nan_inf_all_zero_and_bad_shape_fail_closed() {
    let dir = TempDir::new().expect("tempdir");
    let wav_path = dir.path().join("ok.wav");
    std::fs::write(&wav_path, build_self_test_valid_wav()).expect("write wav");
    let env = ComplyEnv {
        available_memory_bytes: Some(8 * 1024 * 1024 * 1024),
    };

    let run_case = |label: &str, bytes: Vec<u8>, needle: &str| {
        let path = dir.path().join(format!("{label}.apr"));
        std::fs::write(&path, bytes).expect("write case apr");
        let rep = evaluate_comply(
            &AudioComplyArgs {
                target: Some(wav_path.clone()),
                model: Some(path),
                output: None,
                output_format: "txt".to_string(),
                gpu: false,
                format: SurfaceFormat::Json,
                self_test: false,
            },
            env,
        );
        assert_eq!(rep.verdict, ComplyVerdict::Fail, "{label} must fail");
        assert_eq!(rep.exit_code, 1, "{label} must exit 1");
        let msg = rep
            .violations
            .iter()
            .find(|v| v.rule_id == "model_contract")
            .map(|v| v.message.as_str())
            .unwrap_or("");
        assert!(
            msg.contains(needle),
            "{label}: expected '{needle}' in violation, got: {msg}"
        );
    };

    // 1. Corrupt CRC32 trailer
    let mut bad_crc = build_whisper_fixture_with_ln_means(0.40, 11.1, true, 16, None);
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xFF;
    run_case("corrupt_crc32", bad_crc, "precheck");

    // 2. F32 NaN
    run_case(
        "f32_nan",
        build_whisper_fixture_with_ln_means(f32::NAN, 11.1, true, 16, None),
        "NaN",
    );

    // 3. F32 Inf
    run_case(
        "f32_inf",
        build_whisper_fixture_with_ln_means(0.40, f32::INFINITY, true, 16, None),
        "Inf",
    );

    // 4. F16 NaN (0x7E00) and F16 Inf (0x7C00)
    run_case(
        "f16_nan",
        build_whisper_fixture_with_ln_means(0.40, 11.1, true, 16, Some(&[0x3C00, 0x7E00])),
        "NaN",
    );
    run_case(
        "f16_inf",
        build_whisper_fixture_with_ln_means(0.40, 11.1, true, 16, Some(&[0x3C00, 0x7C00])),
        "Inf",
    );

    // 5. All-zero tensor
    run_case(
        "all_zero",
        build_whisper_fixture_with_ln_means(0.0, 11.1, true, 16, None),
        "all zeros",
    );

    // 6. Wrong token embedding vocab shape ([15, 8] vs vocab_size=16)
    run_case(
        "bad_vocab_shape",
        build_whisper_fixture_with_ln_means(0.40, 11.1, true, 15, None),
        "token embedding",
    );
}
