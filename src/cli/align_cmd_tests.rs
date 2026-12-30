use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;

use super::*;
use crate::cli::args::{Args, Command};
use crate::error::WhisperError;
use crate::timestamps::alignment::align_output::{AlignedWord, ExtraSpan, WordState};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "whisper_apr_align_cmd_{label}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_pcm16_wav(path: &Path, samples: &[f32], sample_rate: u32) {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32 + data_bytes;
    let byte_rate = sample_rate * 2;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, buf).expect("write wav fixture");
}

fn valid_sha256() -> String {
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string()
}

fn quiet_global_args(align: AlignArgs) -> Args {
    Args {
        command: Command::Align(align),
        verbose: false,
        quiet: true,
        json: false,
        trace: None,
        no_color: true,
    }
}

fn base_align_args(audio: PathBuf) -> AlignArgs {
    AlignArgs {
        audio,
        text: Some("hello world".to_string()),
        text_file: None,
        model_path: None,
        language: Some("en".to_string()),
        window_secs: DEFAULT_WINDOW_SECS,
        overlap_secs: DEFAULT_OVERLAP_SECS,
        output: None,
        min_aligned_score: DEFAULT_MIN_ALIGNED_SCORE,
        min_margin: DEFAULT_MIN_MARGIN,
        min_unclear_score: DEFAULT_MIN_UNCLEAR_SCORE,
        energy_threshold: DEFAULT_ENERGY_THRESHOLD,
    }
}

#[test]
fn clap_parses_minimal_align_with_exact_defaults() {
    let parsed = Args::try_parse_from([
        "whisper-apr",
        "align",
        "--audio",
        "clip.wav",
        "--text",
        "hello world",
    ])
    .expect("minimal align args should parse");

    let Command::Align(a) = parsed.command else {
        panic!("expected Command::Align");
    };
    assert_eq!(a.audio, PathBuf::from("clip.wav"));
    assert_eq!(a.text.as_deref(), Some("hello world"));
    assert_eq!(a.text_file, None);
    assert_eq!(a.model_path, None);
    assert_eq!(a.language, None);
    assert_eq!(a.window_secs, 30.0);
    assert_eq!(a.overlap_secs, 2.0);
    assert_eq!(a.output, None);
    assert_eq!(a.min_aligned_score, -1.0);
    assert_eq!(a.min_margin, 0.2);
    assert_eq!(a.min_unclear_score, -5.0);
    assert_eq!(a.energy_threshold, 0.05);
}

#[test]
fn clap_parses_all_flags_including_negative_thresholds() {
    let parsed = Args::try_parse_from([
        "whisper-apr",
        "align",
        "--audio",
        "speech.wav",
        "--text-file",
        "script.txt",
        "--model-path",
        "tiny.apr",
        "--language",
        "es",
        "--window-secs",
        "15.0",
        "--overlap-secs",
        "1.5",
        "--output",
        "report.json",
        "--min-aligned-score",
        "-0.75",
        "--min-margin",
        "0.35",
        "--min-unclear-score",
        "-4.25",
        "--energy-threshold",
        "0.02",
    ])
    .expect("full align args should parse");

    let Command::Align(a) = parsed.command else {
        panic!("expected Command::Align");
    };
    assert_eq!(a.audio, PathBuf::from("speech.wav"));
    assert_eq!(a.text, None);
    assert_eq!(a.text_file, Some(PathBuf::from("script.txt")));
    assert_eq!(a.model_path, Some(PathBuf::from("tiny.apr")));
    assert_eq!(a.language.as_deref(), Some("es"));
    assert_eq!(a.window_secs, 15.0);
    assert_eq!(a.overlap_secs, 1.5);
    assert_eq!(a.output, Some(PathBuf::from("report.json")));
    assert_eq!(a.min_aligned_score, -0.75);
    assert_eq!(a.min_margin, 0.35);
    assert_eq!(a.min_unclear_score, -4.25);
    assert_eq!(a.energy_threshold, 0.02);
}

#[test]
fn clap_rejects_both_text_and_text_file() {
    let err = Args::try_parse_from([
        "whisper-apr",
        "align",
        "--audio",
        "clip.wav",
        "--text",
        "hello",
        "--text-file",
        "script.txt",
    ]);
    assert!(err.is_err(), "clap must reject --text with --text-file");
}

#[test]
fn validate_window_secs_exact_conversions_and_rejections() {
    assert_eq!(
        validate_window_secs(30.0, 2.0).expect("30s / 2s"),
        ValidatedWindow {
            window_samples: 480_000,
            overlap_samples: 32_000,
        }
    );
    assert_eq!(
        validate_window_secs(15.0, 0.0).expect("15s / 0s"),
        ValidatedWindow {
            window_samples: 240_000,
            overlap_samples: 0,
        }
    );
    assert_eq!(
        validate_window_secs(0.5, 0.25).expect("0.5s / 0.25s"),
        ValidatedWindow {
            window_samples: 8_000,
            overlap_samples: 4_000,
        }
    );

    let bad_cases = [
        (0.0, 0.0),
        (-1.0, 0.0),
        (30.001, 2.0),
        (f32::NAN, 0.0),
        (f32::INFINITY, 0.0),
        (f32::NEG_INFINITY, 0.0),
        (1e-9, 0.0),
        (10.0, -0.01),
        (10.0, 10.0),
        (10.0, 12.0),
        (10.0, f32::NAN),
        (10.0, f32::INFINITY),
        (1.0, 0.999_999_9),
    ];
    for (win, ovl) in bad_cases {
        assert!(
            validate_window_secs(win, ovl).is_err(),
            "expected error for window_secs={win}, overlap_secs={ovl}"
        );
    }
}

#[test]
fn validate_thresholds_rejects_non_finite_and_incoherent_values() {
    let dir = TempTestDir::new("thresholds");
    let audio = dir.path().join("a.wav");

    let valid = base_align_args(audio.clone());
    let th = validate_thresholds(&valid).expect("default thresholds valid");
    assert_eq!(th.min_aligned_score, -1.0);
    assert_eq!(th.min_margin, 0.2);
    assert_eq!(th.min_unclear_score, -5.0);

    #[cfg(feature = "std")]
    {
        let tf = build_teacher_force_config(&valid).expect("default TeacherForceConfig valid");
        assert!(tf.alignment_heads.is_empty());
        assert_eq!(tf.thresholds, th);
        assert_eq!(tf.energy_threshold, 0.05);
        assert_eq!(tf.cost_scale, 10_000);
    }

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut a = base_align_args(audio.clone());
        a.min_aligned_score = bad_val;
        assert!(validate_thresholds(&a).is_err());

        let mut a = base_align_args(audio.clone());
        a.min_margin = bad_val;
        assert!(validate_thresholds(&a).is_err());

        let mut a = base_align_args(audio.clone());
        a.min_unclear_score = bad_val;
        assert!(validate_thresholds(&a).is_err());

        let mut a = base_align_args(audio.clone());
        a.energy_threshold = bad_val;
        assert!(validate_thresholds(&a).is_err());
    }

    let mut inverted = base_align_args(audio.clone());
    inverted.min_unclear_score = -0.5;
    inverted.min_aligned_score = -1.0;
    assert!(validate_thresholds(&inverted).is_err());

    let mut neg_energy = base_align_args(audio.clone());
    neg_energy.energy_threshold = -0.001;
    assert!(validate_thresholds(&neg_energy).is_err());

    let mut zero_energy = base_align_args(audio);
    zero_energy.energy_threshold = 0.0;
    assert!(validate_thresholds(&zero_energy).is_ok());
}

#[test]
fn resolve_reference_text_enforces_exclusivity_and_non_empty() {
    let dir = TempTestDir::new("text");
    let audio = dir.path().join("a.wav");
    let text_file = dir.path().join("ref.txt");
    fs::write(&text_file, "  alpha beta  \n").expect("write ref.txt");

    let mut both = base_align_args(audio.clone());
    both.text_file = Some(text_file.clone());
    assert!(matches!(
        resolve_reference_text(&both),
        Err(CliError::InvalidArgument(_))
    ));

    let mut neither = base_align_args(audio.clone());
    neither.text = None;
    assert!(matches!(
        resolve_reference_text(&neither),
        Err(CliError::InvalidArgument(_))
    ));

    let mut blank_inline = base_align_args(audio.clone());
    blank_inline.text = Some("   \t\n ".to_string());
    assert!(matches!(
        resolve_reference_text(&blank_inline),
        Err(CliError::InvalidArgument(_))
    ));

    let mut missing_file = base_align_args(audio.clone());
    missing_file.text = None;
    missing_file.text_file = Some(dir.path().join("does_not_exist.txt"));
    assert!(matches!(
        resolve_reference_text(&missing_file),
        Err(CliError::FileNotFound(_))
    ));

    let empty_file = dir.path().join("empty.txt");
    fs::write(&empty_file, "   \n").expect("write empty.txt");
    let mut blank_file = base_align_args(audio.clone());
    blank_file.text = None;
    blank_file.text_file = Some(empty_file);
    assert!(matches!(
        resolve_reference_text(&blank_file),
        Err(CliError::InvalidArgument(_))
    ));

    let mut from_file = base_align_args(audio);
    from_file.text = None;
    from_file.text_file = Some(text_file);
    assert_eq!(
        resolve_reference_text(&from_file).expect("text file resolves"),
        "  alpha beta  \n"
    );
}

#[test]
fn run_align_with_runner_all_aligned_writes_deterministic_json_and_exits_0() {
    let dir = TempTestDir::new("exit0");
    let wav_path = dir.path().join("tone.wav");
    let out_path = dir.path().join("report.json");
    let samples_in: Vec<f32> = (0..16_000)
        .map(|i| ((i as f32) * 0.01).sin() * 0.5)
        .collect();
    write_pcm16_wav(&wav_path, &samples_in, ALIGN_SAMPLE_RATE);

    let mut args = base_align_args(wav_path);
    args.language = Some(" en ".to_string());
    args.window_secs = 20.0;
    args.overlap_secs = 1.5;
    args.output = Some(out_path.clone());
    let global = quiet_global_args(args.clone());

    let expected_report = AlignReport {
        model_sha256: valid_sha256(),
        sample_rate: ALIGN_SAMPLE_RATE,
        total_samples: 16_000,
        words: vec![
            AlignedWord {
                index: 0,
                word: "hello".to_string(),
                start_sample: Some(320),
                end_sample: Some(6_400),
                score: -0.25,
                best_other: "halo".to_string(),
                best_other_score: -1.5,
                state: WordState::Aligned,
            },
            AlignedWord {
                index: 1,
                word: "world".to_string(),
                start_sample: Some(6_720),
                end_sample: Some(12_800),
                score: -0.125,
                best_other: "word".to_string(),
                best_other_score: -2.0,
                state: WordState::Aligned,
            },
        ],
        extra: vec![ExtraSpan {
            start_sample: 13_120,
            end_sample: 15_680,
        }],
    };
    let expected_json = expected_report
        .to_deterministic_json()
        .expect("expected report json");
    let report_for_runner = expected_report.clone();

    let res = run_align_with_runner(&args, &global, |audio, text, lang, win, ovl| {
        assert_eq!(audio.len(), 16_000);
        assert_eq!(text, "hello world");
        assert_eq!(lang, Some("en"));
        assert_eq!(win, 20.0);
        assert_eq!(ovl, 1.5);
        Ok(report_for_runner)
    });

    assert_eq!(align_exit_code(&res), 0);
    let cmd_res = res.expect("run_align_with_runner succeeds");
    assert!(cmd_res.success);
    assert_eq!(cmd_res.exit_code, Some(0));
    assert_eq!(cmd_res.message, expected_json);

    let disk_json = fs::read_to_string(&out_path).expect("output json written");
    assert_eq!(disk_json, format!("{expected_json}\n"));
}

#[test]
fn run_align_with_runner_unclear_and_missing_words_exit_1_and_still_write_json() {
    let dir = TempTestDir::new("exit1");
    let wav_path = dir.path().join("tone.wav");
    let out_path = dir.path().join("report.json");
    write_pcm16_wav(&wav_path, &vec![0.1f32; 8_000], ALIGN_SAMPLE_RATE);

    let mut args = base_align_args(wav_path);
    args.output = Some(out_path.clone());
    let global = quiet_global_args(args.clone());

    let report = AlignReport {
        model_sha256: valid_sha256(),
        sample_rate: ALIGN_SAMPLE_RATE,
        total_samples: 8_000,
        words: vec![
            AlignedWord {
                index: 0,
                word: "hello".to_string(),
                start_sample: Some(320),
                end_sample: Some(3_200),
                score: -1.5,
                best_other: "halo".to_string(),
                best_other_score: -1.6,
                state: WordState::Unclear,
            },
            AlignedWord {
                index: 1,
                word: "world".to_string(),
                start_sample: None,
                end_sample: None,
                score: -6.0,
                best_other: String::new(),
                best_other_score: -6.0,
                state: WordState::Missing,
            },
        ],
        extra: Vec::new(),
    };
    let expected_json = report.to_deterministic_json().expect("valid report json");

    let res = run_align_with_runner(&args, &global, |_, _, _, _, _| Ok(report));
    assert_eq!(align_exit_code(&res), 1);
    let cmd_res = res.expect("unclear/missing returns Ok with exit_code 1");
    assert!(!cmd_res.success);
    assert_eq!(cmd_res.exit_code, Some(1));
    assert_eq!(cmd_res.message, expected_json);
    assert!(expected_json.contains("\"start_sample\":null,\"end_sample\":null"));
    assert!(expected_json.contains("\"state\":\"unclear\""));
    assert!(expected_json.contains("\"state\":\"missing\""));
    assert_eq!(
        fs::read_to_string(&out_path).expect("output written on exit 1"),
        format!("{expected_json}\n")
    );
}

#[test]
fn run_align_with_runner_invalid_report_or_runner_error_exits_2_without_writing() {
    let dir = TempTestDir::new("exit2");
    let wav_path = dir.path().join("tone.wav");
    let out_path = dir.path().join("should_not_exist.json");
    write_pcm16_wav(&wav_path, &vec![0.1f32; 4_000], ALIGN_SAMPLE_RATE);

    let mut args = base_align_args(wav_path);
    args.output = Some(out_path.clone());
    let global = quiet_global_args(args.clone());

    let bad_report = AlignReport {
        model_sha256: "not-a-valid-sha".to_string(),
        sample_rate: ALIGN_SAMPLE_RATE,
        total_samples: 4_000,
        words: Vec::new(),
        extra: Vec::new(),
    };
    let res_bad = run_align_with_runner(&args, &global, |_, _, _, _, _| Ok(bad_report));
    assert_eq!(align_exit_code(&res_bad), 2);
    assert!(!out_path.exists(), "invalid report must not write output");

    let res_err = run_align_with_runner(&args, &global, |_, _, _, _, _| {
        Err(WhisperError::Inference("synthetic failure".to_string()))
    });
    assert_eq!(align_exit_code(&res_err), 2);
    assert!(!out_path.exists(), "runner error must not write output");
}

#[test]
fn run_align_with_runner_rejects_missing_files_and_empty_language_before_runner() {
    let dir = TempTestDir::new("precond");
    let missing_wav = dir.path().join("missing.wav");
    let args = base_align_args(missing_wav);
    let global = quiet_global_args(args.clone());

    let res = run_align_with_runner(&args, &global, |_, _, _, _, _| {
        panic!("runner must not be called when audio file is missing");
    });
    assert!(matches!(res, Err(CliError::FileNotFound(_))));
    assert_eq!(align_exit_code(&res), 2);

    let real_wav = dir.path().join("real.wav");
    write_pcm16_wav(&real_wav, &vec![0.05f32; 1_600], ALIGN_SAMPLE_RATE);

    let mut bad_lang = base_align_args(real_wav.clone());
    bad_lang.language = Some("   ".to_string());
    let res_lang = run_align_with_runner(&bad_lang, &global, |_, _, _, _, _| {
        panic!("runner must not be called with blank language");
    });
    assert!(matches!(res_lang, Err(CliError::InvalidArgument(_))));
    assert_eq!(align_exit_code(&res_lang), 2);

    let mut missing_model = base_align_args(real_wav);
    missing_model.model_path = Some(dir.path().join("missing.apr"));
    let res_model = run_align_with_runner(&missing_model, &global, |_, _, _, _, _| {
        panic!("runner must not be called with missing model_path");
    });
    assert!(matches!(res_model, Err(CliError::FileNotFound(_))));
    assert_eq!(align_exit_code(&res_model), 2);
}

#[test]
fn run_align_with_runner_reads_text_file_end_to_end() {
    let dir = TempTestDir::new("textfile_e2e");
    let wav_path = dir.path().join("tone.wav");
    let txt_path = dir.path().join("script.txt");
    write_pcm16_wav(&wav_path, &vec![0.2f32; 3_200], ALIGN_SAMPLE_RATE);
    fs::write(&txt_path, "one two\n").expect("write script.txt");

    let mut args = base_align_args(wav_path);
    args.text = None;
    args.text_file = Some(txt_path);
    let global = quiet_global_args(args.clone());

    let res = run_align_with_runner(&args, &global, |_audio, text, _lang, _win, _ovl| {
        assert_eq!(text, "one two\n");
        Ok(AlignReport {
            model_sha256: valid_sha256(),
            sample_rate: ALIGN_SAMPLE_RATE,
            total_samples: 3_200,
            words: vec![
                AlignedWord {
                    index: 0,
                    word: "one".to_string(),
                    start_sample: Some(0),
                    end_sample: Some(1_600),
                    score: -0.1,
                    best_other: "won".to_string(),
                    best_other_score: -1.2,
                    state: WordState::Aligned,
                },
                AlignedWord {
                    index: 1,
                    word: "two".to_string(),
                    start_sample: Some(1_600),
                    end_sample: Some(3_200),
                    score: -0.2,
                    best_other: "to".to_string(),
                    best_other_score: -1.5,
                    state: WordState::Aligned,
                },
            ],
            extra: Vec::new(),
        })
    });
    assert_eq!(align_exit_code(&res), 0);
}

#[cfg(feature = "std")]
#[test]
fn run_align_with_runner_e2e_synthetic_whisper_model() {
    use crate::model::ModelConfig;

    let mut cfg = ModelConfig::tiny();
    cfg.n_vocab = 51_865;
    cfg.n_audio_state = 16;
    cfg.n_audio_head = 2;
    cfg.n_audio_layer = 1;
    cfg.n_text_state = 16;
    cfg.n_text_head = 2;
    cfg.n_text_layer = 2;
    let model = WhisperApr::from_config(cfg);
    let expected_sha = model.model_sha256();
    assert_eq!(expected_sha.len(), 64);
    assert!(expected_sha
        .bytes()
        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

    let dir = TempTestDir::new("e2e_synthetic");
    let wav_path = dir.path().join("speech.wav");
    let total_samples = 24_000usize;
    let samples_in: Vec<f32> = (0..total_samples)
        .map(|i| ((i as f32) * 0.08).sin() * 0.25)
        .collect();
    write_pcm16_wav(&wav_path, &samples_in, ALIGN_SAMPLE_RATE);

    // 1. Default strict thresholds on untrained synthetic weights -> valid JSON report with exit 1.
    let out_strict = dir.path().join("strict.json");
    let mut strict_args = base_align_args(wav_path.clone());
    strict_args.text = Some("alpha beta".to_string());
    strict_args.window_secs = 1.0;
    strict_args.overlap_secs = 0.25;
    strict_args.output = Some(out_strict.clone());
    let strict_global = quiet_global_args(strict_args.clone());
    let strict_win = validate_window_secs(strict_args.window_secs, strict_args.overlap_secs)
        .expect("valid window");
    let strict_cfg =
        build_align_long_config(&strict_args, strict_win).expect("valid AlignLongConfig");
    assert_eq!(strict_cfg.window_samples, 16_000);
    assert_eq!(strict_cfg.overlap_samples, 4_000);
    assert_eq!(strict_cfg.language.as_deref(), Some("en"));

    let res_strict = run_align_with_runner(
        &strict_args,
        &strict_global,
        |samples, known_text, lang, _w, _o| {
            model.align_audio_with_language(samples, known_text, lang, &strict_cfg)
        },
    );
    assert_eq!(align_exit_code(&res_strict), 1);
    let strict_cmd = res_strict.expect("strict synthetic alignment returns Ok with exit 1");
    assert!(!strict_cmd.success);
    assert_eq!(strict_cmd.exit_code, Some(1));
    assert_eq!(
        fs::read_to_string(&out_strict).expect("strict json written"),
        format!("{}\n", strict_cmd.message)
    );

    let strict_json: serde_json::Value =
        serde_json::from_str(&strict_cmd.message).expect("strict output is valid JSON");
    assert_eq!(
        strict_json["model_sha256"].as_str(),
        Some(expected_sha.as_str())
    );
    assert_eq!(
        strict_json["sample_rate"].as_u64(),
        Some(u64::from(ALIGN_SAMPLE_RATE))
    );
    assert_eq!(
        strict_json["total_samples"].as_u64(),
        Some(total_samples as u64)
    );
    let strict_words = strict_json["words"]
        .as_array()
        .expect("words array present");
    assert_eq!(strict_words.len(), 2);
    assert_eq!(strict_words[0]["index"].as_u64(), Some(0));
    assert_eq!(strict_words[0]["word"].as_str(), Some("alpha"));
    assert_eq!(strict_words[1]["index"].as_u64(), Some(1));
    assert_eq!(strict_words[1]["word"].as_str(), Some("beta"));

    // 2. Permissive thresholds -> all words classify as `aligned`, deterministic JSON, exit 0.
    let out_ok = dir.path().join("aligned.json");
    let mut ok_args = base_align_args(wav_path);
    ok_args.text = Some("alpha beta".to_string());
    ok_args.window_secs = 1.0;
    ok_args.overlap_secs = 0.25;
    ok_args.min_aligned_score = -100.0;
    ok_args.min_margin = -100.0;
    ok_args.min_unclear_score = -200.0;
    ok_args.energy_threshold = 0.0;
    ok_args.output = Some(out_ok.clone());
    let ok_global = quiet_global_args(ok_args.clone());
    let ok_win =
        validate_window_secs(ok_args.window_secs, ok_args.overlap_secs).expect("valid window");
    let ok_cfg = build_align_long_config(&ok_args, ok_win).expect("valid AlignLongConfig");

    let res_ok =
        run_align_with_runner(&ok_args, &ok_global, |samples, known_text, lang, _w, _o| {
            model.align_audio_with_language(samples, known_text, lang, &ok_cfg)
        });
    assert_eq!(align_exit_code(&res_ok), 0);
    let ok_cmd = res_ok.expect("permissive synthetic alignment returns Ok with exit 0");
    assert!(ok_cmd.success);
    assert_eq!(ok_cmd.exit_code, Some(0));
    assert_eq!(
        fs::read_to_string(&out_ok).expect("aligned json written"),
        format!("{}\n", ok_cmd.message)
    );

    let ok_json: serde_json::Value =
        serde_json::from_str(&ok_cmd.message).expect("aligned output is valid JSON");
    assert_eq!(
        ok_json["model_sha256"].as_str(),
        Some(expected_sha.as_str())
    );
    let ok_words = ok_json["words"].as_array().expect("words array present");
    assert_eq!(ok_words.len(), 2);
    for (idx, expected_word) in ["alpha", "beta"].iter().enumerate() {
        assert_eq!(ok_words[idx]["index"].as_u64(), Some(idx as u64));
        assert_eq!(ok_words[idx]["word"].as_str(), Some(*expected_word));
        assert_eq!(ok_words[idx]["state"].as_str(), Some("aligned"));
        let start = ok_words[idx]["start_sample"]
            .as_u64()
            .expect("aligned word has start_sample");
        let end = ok_words[idx]["end_sample"]
            .as_u64()
            .expect("aligned word has end_sample");
        assert!(start <= end && end <= total_samples as u64);
    }
}

#[test]
fn run_align_rejects_omitted_and_corrupt_model_path() {
    let dir = TempTestDir::new("missing_model_path");
    let wav_path = dir.path().join("tone.wav");
    write_pcm16_wav(&wav_path, &vec![0.1f32; 1_600], ALIGN_SAMPLE_RATE);

    let args_omitted = base_align_args(wav_path.clone());
    assert!(args_omitted.model_path.is_none());
    let global = quiet_global_args(args_omitted.clone());
    let res_omitted = run_align(&args_omitted, &global);
    assert!(
        matches!(res_omitted, Err(CliError::InvalidArgument(_))),
        "run_align must return InvalidArgument when --model-path is omitted"
    );
    assert_eq!(align_exit_code(&res_omitted), 2);

    #[cfg(feature = "std")]
    {
        let bad_apr = dir.path().join("corrupt.apr");
        fs::write(&bad_apr, b"not-a-valid-apr-model").expect("write corrupt apr fixture");
        let mut args_corrupt = base_align_args(wav_path);
        args_corrupt.model_path = Some(bad_apr);
        let global_corrupt = quiet_global_args(args_corrupt.clone());
        let res_corrupt = run_align(&args_corrupt, &global_corrupt);
        assert!(
            matches!(res_corrupt, Err(CliError::Whisper(_))),
            "run_align must return Whisper error for corrupt .apr bytes"
        );
        assert_eq!(align_exit_code(&res_corrupt), 2);
    }
}

#[test]
fn write_align_output_to_emits_json_even_with_quiet_and_normalizes_newline() {
    let dir = TempTestDir::new("stdout_quiet_newline");
    let wav_path = dir.path().join("tone.wav");
    write_pcm16_wav(&wav_path, &vec![0.1f32; 1_600], ALIGN_SAMPLE_RATE);

    let args = base_align_args(wav_path);
    let quiet_global = quiet_global_args(args.clone());
    let mut loud_global = quiet_global_args(args);
    loud_global.quiet = false;

    let raw_json = "{\"ok\":true}";
    let mut buf_quiet = Vec::new();
    write_align_output_to(raw_json, None, &quiet_global, &mut buf_quiet)
        .expect("quiet stdout write must succeed");
    assert_eq!(
        String::from_utf8(buf_quiet).expect("utf8"),
        "{\"ok\":true}\n",
        "--quiet must never suppress primary JSON on stdout"
    );

    let mut buf_loud = Vec::new();
    write_align_output_to("{\"ok\":true}\n", None, &loud_global, &mut buf_loud)
        .expect("loud stdout write must succeed");
    assert_eq!(
        String::from_utf8(buf_loud).expect("utf8"),
        "{\"ok\":true}\n",
        "existing trailing newline must not be doubled"
    );

    let out_path = dir.path().join("report.json");
    let mut file_stdout_buf = Vec::new();
    write_align_output_to(
        raw_json,
        Some(&out_path),
        &quiet_global,
        &mut file_stdout_buf,
    )
    .expect("file output write must succeed");
    assert!(
        file_stdout_buf.is_empty(),
        "--output must write 0 bytes to stdout"
    );
    assert_eq!(
        fs::read_to_string(&out_path).expect("read output"),
        "{\"ok\":true}\n",
        "--output must match stdout single-newline normalization"
    );

    let mut verbose_global = loud_global;
    verbose_global.verbose = true;
    let out_path_verbose = dir.path().join("report_verbose.json");
    let mut verbose_stdout_buf = Vec::new();
    write_align_output_to(
        raw_json,
        Some(&out_path_verbose),
        &verbose_global,
        &mut verbose_stdout_buf,
    )
    .expect("verbose file output write must succeed");
    assert!(
        verbose_stdout_buf.is_empty(),
        "verbose --output must keep stdout empty (diagnostics go to stderr)"
    );
    assert_eq!(
        fs::read_to_string(&out_path_verbose).expect("read verbose output"),
        "{\"ok\":true}\n"
    );
}

#[test]
fn run_align_validates_audio_before_loading_model_and_reads_text_file_once() {
    let dir = TempTestDir::new("single_read_and_audio_first");
    let empty_wav = dir.path().join("empty.wav");
    write_pcm16_wav(&empty_wav, &[], ALIGN_SAMPLE_RATE);

    let bad_apr = dir.path().join("corrupt.apr");
    fs::write(&bad_apr, b"not-a-valid-apr-model").expect("write corrupt apr");

    let mut args = base_align_args(empty_wav);
    args.model_path = Some(bad_apr);
    let global = quiet_global_args(args.clone());
    let res = run_align(&args, &global);
    assert!(
        matches!(res, Err(CliError::InvalidArgument(ref msg)) if msg.contains("zero samples")),
        "empty audio must fail before loading corrupt .apr model, got: {res:?}"
    );

    let wav_path = dir.path().join("valid.wav");
    write_pcm16_wav(&wav_path, &vec![0.1f32; 1_600], ALIGN_SAMPLE_RATE);
    let text_file = dir.path().join("once.txt");
    fs::write(&text_file, "hello world").expect("write text file");

    let mut once_args = base_align_args(wav_path);
    once_args.text = None;
    once_args.text_file = Some(text_file.clone());
    let prepared = prepare_align_input(&once_args).expect("prepare_align_input succeeds");
    fs::remove_file(&text_file).expect("remove text_file after single read");

    let mut stdout_buf = Vec::new();
    let global_once = quiet_global_args(once_args.clone());
    let res_once = run_align_prepared(
        &once_args,
        &global_once,
        &prepared,
        &mut stdout_buf,
        |_samples, known_text, _lang, _w, _o| {
            assert_eq!(known_text, "hello world");
            Ok(AlignReport {
                model_sha256: valid_sha256(),
                sample_rate: ALIGN_SAMPLE_RATE,
                total_samples: 1_600,
                words: vec![],
                extra: vec![],
            })
        },
    )
    .expect("run_align_prepared must not re-read text_file");
    assert_eq!(res_once.exit_code, Some(1));
    assert!(
        String::from_utf8(stdout_buf).expect("utf8").ends_with('\n'),
        "run_align_prepared must write JSON with trailing newline to writer"
    );
}

#[test]
fn prepare_align_input_rejects_zero_samples_and_resamples_stereo_44100_wav() {
    let dir = TempTestDir::new("audio_edge_cases");
    let stereo_44k = dir.path().join("stereo_44100.wav");
    let num_frames: u32 = 4_410;
    let channels: u16 = 2;
    let sample_rate: u32 = 44_100;
    let data_bytes = num_frames * u32::from(channels) * 2;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes());
    buf.extend_from_slice(&(channels * 2).to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..num_frames {
        let v = ((i as f32 * 0.01).sin() * 16_000.0) as i16;
        buf.extend_from_slice(&v.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&stereo_44k, buf).expect("write stereo 44.1kHz wav");

    let args = base_align_args(stereo_44k);
    let prepared = prepare_align_input(&args).expect("stereo 44.1kHz wav must resample cleanly");
    assert!(
        (1_550..=1_650).contains(&prepared.samples.len()),
        "0.1s at 44.1kHz should resample to ~1600 samples at 16kHz, got {}",
        prepared.samples.len()
    );
    assert!(prepared.samples.iter().all(|s| s.is_finite()));
}
