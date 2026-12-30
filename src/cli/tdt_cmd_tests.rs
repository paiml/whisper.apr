//! Unit tests for TDT CLI argument specs, validators, and dispatch seam
//! (`WAPR-TDT-001`, `WAPR-TDT-002`).

use super::*;
use std::fs;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("whisper_apr_tdt_cmd_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn speaker_a() -> SpeakerScope {
    SpeakerScope::Private("speaker-a".to_string())
}

fn speaker_b() -> SpeakerScope {
    SpeakerScope::Private("speaker-b".to_string())
}

fn sample_convert_spec() -> TdtConvertSpec {
    TdtConvertSpec {
        input_path: PathBuf::from("models/parakeet.safetensors"),
        output_path: PathBuf::from("models/parakeet.apr"),
        quant_mode: "int4_group32".to_string(),
        arch: "parakeet-tdt-0.6b-v3".to_string(),
        vocab_path: Some(PathBuf::from("models/vocab.tsv")),
    }
}

fn sample_transcribe_spec() -> TdtTranscribeSpec {
    TdtTranscribeSpec {
        model_path: PathBuf::from("models/parakeet.apr"),
        audio_path: PathBuf::from("audio/sample.wav"),
        vocab_path: Some(PathBuf::from("models/vocab.tsv")),
        adapter_path: None,
        max_symbols_per_step: 10,
        frame_shift_secs: 0.08,
        hotword_bias: 5.0,
    }
}

fn sample_finetune_spec(scope: SpeakerScope, out: PathBuf) -> TdtFinetuneSpec {
    TdtFinetuneSpec {
        scope,
        base_model: PathBuf::from("models/parakeet.apr"),
        adapter_out: out,
        rank: 16,
        alpha: 32.0,
        steps: 500,
        lr: 1e-3,
        public_replay_ratio: 0.75,
        quant_aware: true,
        train_ids: vec!["take_001".to_string(), "take_002".to_string()],
        holdout_ids: vec!["take_003".to_string()],
    }
}

struct MockBackend {
    convert_calls: usize,
    transcribe_calls: usize,
    finetune_calls: usize,
    override_duration: Option<f32>,
    override_loss: Option<f32>,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            convert_calls: 0,
            transcribe_calls: 0,
            finetune_calls: 0,
            override_duration: None,
            override_loss: None,
        }
    }

    fn total_calls(&self) -> usize {
        self.convert_calls + self.transcribe_calls + self.finetune_calls
    }
}

impl TdtBackend for MockBackend {
    fn execute_convert(
        &mut self,
        plan: &TdtConvertPlan,
    ) -> Result<TdtDispatchOutput, &'static str> {
        self.convert_calls += 1;
        Ok(TdtDispatchOutput::Converted {
            output_path: plan.output_path.clone(),
            quant: plan.quant,
            num_tensors: 42,
        })
    }

    fn execute_transcribe(
        &mut self,
        _plan: &TdtTranscribePlan,
    ) -> Result<TdtDispatchOutput, &'static str> {
        self.transcribe_calls += 1;
        Ok(TdtDispatchOutput::Transcribed(TdtCliTranscript {
            text: "hello world".to_string(),
            token_count: 2,
            encoder_frames: 12,
            duration_secs: self.override_duration.unwrap_or(0.96),
        }))
    }

    fn execute_finetune(
        &mut self,
        plan: &TdtFinetunePlan,
    ) -> Result<TdtDispatchOutput, &'static str> {
        self.finetune_calls += 1;
        Ok(TdtDispatchOutput::Finetuned {
            plan: plan.clone(),
            final_loss: self.override_loss.unwrap_or(0.125),
        })
    }
}

#[test]
fn quant_mode_parse_is_strict_and_canonical() {
    assert_eq!(
        TdtQuantMode::parse("int4_group32"),
        Ok(TdtQuantMode::Int4Group32)
    );
    assert_eq!(TdtQuantMode::parse(" INT4 "), Ok(TdtQuantMode::Int4Group32));
    assert_eq!(TdtQuantMode::parse("q4_g32"), Ok(TdtQuantMode::Int4Group32));
    assert_eq!(TdtQuantMode::parse("fp16"), Ok(TdtQuantMode::Fp16));
    assert_eq!(TdtQuantMode::parse("F16"), Ok(TdtQuantMode::Fp16));
    assert_eq!(TdtQuantMode::parse("fp32"), Ok(TdtQuantMode::Fp32));
    assert_eq!(TdtQuantMode::parse("f32"), Ok(TdtQuantMode::Fp32));

    assert_eq!(TdtQuantMode::Int4Group32.as_str(), "int4_group32");
    assert_eq!(TdtQuantMode::Fp16.to_string(), "fp16");
    assert_eq!(TdtQuantMode::Fp32.to_string(), "fp32");

    for bad in ["", "   ", "int8", "q4_k", "bf16", "auto"] {
        assert!(
            TdtQuantMode::parse(bad).is_err(),
            "expected error for {bad:?}"
        );
    }
}

#[test]
fn convert_spec_validation_accepts_valid_and_rejects_invalid() {
    let valid = sample_convert_spec();
    let plan = validate_tdt_convert(&valid).expect("valid convert spec");
    assert_eq!(
        plan.input_path,
        PathBuf::from("models/parakeet.safetensors")
    );
    assert_eq!(plan.output_path, PathBuf::from("models/parakeet.apr"));
    assert_eq!(plan.quant, TdtQuantMode::Int4Group32);
    assert_eq!(plan.arch, "parakeet-tdt-0.6b-v3");
    assert_eq!(plan.vocab_path, Some(PathBuf::from("models/vocab.tsv")));

    let mut trimmed = valid.clone();
    trimmed.arch = "  parakeet-tdt-0.6b-v3  ".to_string();
    trimmed.quant_mode = "FP16".to_string();
    trimmed.vocab_path = None;
    let plan_fp16 = validate_tdt_convert(&trimmed).expect("trimmed fp16 convert spec");
    assert_eq!(plan_fp16.quant, TdtQuantMode::Fp16);
    assert_eq!(plan_fp16.arch, "parakeet-tdt-0.6b-v3");
    assert!(plan_fp16.vocab_path.is_none());

    let mut empty_in = valid.clone();
    empty_in.input_path = PathBuf::new();
    assert!(validate_tdt_convert(&empty_in).is_err());

    let mut blank_in = valid.clone();
    blank_in.input_path = PathBuf::from("   ");
    assert!(validate_tdt_convert(&blank_in).is_err());

    let mut empty_out = valid.clone();
    empty_out.output_path = PathBuf::new();
    assert!(validate_tdt_convert(&empty_out).is_err());

    let mut same_io = valid.clone();
    same_io.output_path = same_io.input_path.clone();
    assert!(validate_tdt_convert(&same_io).is_err());

    let mut bad_quant = valid.clone();
    bad_quant.quant_mode = "int8".to_string();
    assert!(validate_tdt_convert(&bad_quant).is_err());

    let mut bad_arch = valid.clone();
    bad_arch.arch = "   ".to_string();
    assert!(validate_tdt_convert(&bad_arch).is_err());

    let mut empty_vocab = valid;
    empty_vocab.vocab_path = Some(PathBuf::from("  "));
    assert!(validate_tdt_convert(&empty_vocab).is_err());
}

#[test]
fn transcribe_spec_validation_accepts_boundaries_and_rejects_invalid() {
    let mut boundary = sample_transcribe_spec();
    boundary.max_symbols_per_step = 1;
    boundary.hotword_bias = 0.0;
    boundary.adapter_path = Some(PathBuf::from("adapters/speaker.apr"));
    let plan = validate_tdt_transcribe(&boundary).expect("boundary transcribe spec");
    assert_eq!(plan.max_symbols_per_step, 1);
    assert_eq!(plan.hotword_bias, 0.0);
    assert_eq!(plan.frame_shift_secs, 0.08);
    assert_eq!(
        plan.adapter_path,
        Some(PathBuf::from("adapters/speaker.apr"))
    );

    let valid = sample_transcribe_spec();

    let mut empty_model = valid.clone();
    empty_model.model_path = PathBuf::new();
    assert!(validate_tdt_transcribe(&empty_model).is_err());

    let mut empty_audio = valid.clone();
    empty_audio.audio_path = PathBuf::from(" ");
    assert!(validate_tdt_transcribe(&empty_audio).is_err());

    let mut empty_vocab = valid.clone();
    empty_vocab.vocab_path = Some(PathBuf::new());
    assert!(validate_tdt_transcribe(&empty_vocab).is_err());

    let mut empty_adapter = valid.clone();
    empty_adapter.adapter_path = Some(PathBuf::from("  "));
    assert!(validate_tdt_transcribe(&empty_adapter).is_err());

    let mut zero_syms = valid.clone();
    zero_syms.max_symbols_per_step = 0;
    assert!(validate_tdt_transcribe(&zero_syms).is_err());

    for bad_shift in [0.0_f32, -0.08, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut s = valid.clone();
        s.frame_shift_secs = bad_shift;
        assert!(validate_tdt_transcribe(&s).is_err());
    }

    for bad_bias in [-0.01_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut s = valid.clone();
        s.hotword_bias = bad_bias;
        assert!(validate_tdt_transcribe(&s).is_err());
    }
}

#[test]
fn pcm_validation_and_token_formatting() {
    assert_eq!(validate_pcm_samples(&[]), Ok(0.0));
    let quarter_sec = vec![0.25_f32; 4_000];
    let dur = validate_pcm_samples(&quarter_sec).expect("valid 0.25s pcm");
    assert!((dur - 0.25).abs() < 1e-6);

    let one_sec = vec![-0.5_f32; 16_000];
    let dur_one = validate_pcm_samples(&one_sec).expect("valid 1.0s pcm");
    assert!((dur_one - 1.0).abs() < 1e-6);

    assert!(validate_pcm_samples(&[0.0, f32::NAN, 0.1]).is_err());
    assert!(validate_pcm_samples(&[f32::INFINITY]).is_err());
    assert!(validate_pcm_samples(&[0.0, f32::NEG_INFINITY]).is_err());

    assert_eq!(format_token_ids(&[]), "");
    assert_eq!(format_token_ids(&[42]), "42");
    assert_eq!(format_token_ids(&[1, 20, 300]), "1 20 300");
}

#[test]
fn speaker_scope_privacy_and_labels() {
    assert!(speaker_a().is_private());
    assert!(speaker_b().is_private());
    assert!(!SpeakerScope::PublicShowcase.is_private());

    assert_eq!(speaker_a().label(), "private:speaker-a");
    assert_eq!(
        SpeakerScope::Private("  speaker-c  ".to_string()).label(),
        "private:speaker-c"
    );
    assert_eq!(SpeakerScope::PublicShowcase.label(), "public_showcase");
}

#[test]
fn adapter_path_enforces_non_empty_and_git_repo_privacy_guard() {
    assert!(validate_adapter_output_path(&speaker_a(), Path::new("")).is_err());
    assert!(validate_adapter_output_path(&speaker_a(), Path::new("   ")).is_err());
    assert!(validate_adapter_output_path(&SpeakerScope::PublicShowcase, Path::new("")).is_err());

    let tmp_git = TempDirGuard::new("git_guard");
    fs::create_dir_all(tmp_git.path().join(".git")).expect("create .git marker");
    let nested = tmp_git.path().join("adapters").join("speaker.apr");

    for scope in [speaker_a(), speaker_b()] {
        assert!(validate_adapter_output_path(&scope, &nested).is_err());
    }
    assert!(validate_adapter_output_path(&SpeakerScope::PublicShowcase, &nested).is_ok());

    let tmp_clean = TempDirGuard::new("clean_dir");
    let out = tmp_clean.path().join("speaker_a_adapter.apr");
    assert!(validate_adapter_output_path(&speaker_a(), &out).is_ok());
}

#[test]
fn holdout_disjoint_validation_checks_empty_blank_and_trimmed_overlap() {
    let train = vec!["t1".to_string(), "t2".to_string()];
    let holdout = vec!["t3".to_string()];
    assert!(validate_holdout_disjoint(&train, &holdout).is_ok());

    assert!(validate_holdout_disjoint(&[], &holdout).is_err());
    assert!(validate_holdout_disjoint(&train, &[]).is_err());
    assert!(validate_holdout_disjoint(&["  ".to_string()], &holdout).is_err());
    assert!(validate_holdout_disjoint(&train, &[String::new()]).is_err());

    let exact_overlap = vec!["t2".to_string(), "t4".to_string()];
    assert!(validate_holdout_disjoint(&train, &exact_overlap).is_err());

    let padded_overlap = vec![" t1 ".to_string()];
    assert!(validate_holdout_disjoint(&train, &padded_overlap).is_err());
}

#[test]
fn replay_policy_validation_checks_bounds_and_showcase_threshold() {
    assert!(validate_replay_policy(&speaker_a(), 0.0).is_ok());
    assert!(validate_replay_policy(&speaker_a(), 1.0).is_ok());
    assert!(validate_replay_policy(&SpeakerScope::PublicShowcase, 0.70).is_ok());
    assert!(validate_replay_policy(&SpeakerScope::PublicShowcase, 0.85).is_ok());

    assert!(validate_replay_policy(&SpeakerScope::PublicShowcase, 0.69).is_err());
    assert!(validate_replay_policy(&speaker_a(), -0.01).is_err());
    assert!(validate_replay_policy(&speaker_a(), 1.01).is_err());
    assert!(validate_replay_policy(&speaker_a(), f32::NAN).is_err());
    assert!(validate_replay_policy(&speaker_a(), f32::INFINITY).is_err());
    assert!(validate_replay_policy(&speaker_a(), f32::NEG_INFINITY).is_err());
}

#[test]
fn hyperparams_validation_checks_rank_alpha_steps_and_lr() {
    assert!(validate_hyperparams(1, f32::MIN_POSITIVE, 1, 0.1).is_ok());
    assert!(validate_hyperparams(64, 32.0, 1000, 1e-4).is_ok());

    assert!(validate_hyperparams(0, 16.0, 10, 1e-3).is_err());
    assert!(validate_hyperparams(65, 16.0, 10, 1e-3).is_err());

    for bad_alpha in [0.0_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(validate_hyperparams(8, bad_alpha, 10, 1e-3).is_err());
    }

    assert!(validate_hyperparams(8, 16.0, 0, 1e-3).is_err());

    for bad_lr in [
        0.0_f32,
        -1e-3,
        0.11,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(validate_hyperparams(8, 16.0, 10, bad_lr).is_err());
    }
}

#[test]
fn build_finetune_plan_succeeds_and_fails_closed() {
    let tmp = TempDirGuard::new("plan_build");
    let out = tmp.path().join("adapter.apr");
    let spec = sample_finetune_spec(speaker_a(), out.clone());

    let plan = build_tdt_finetune_plan(&spec).expect("valid finetune spec");
    assert_eq!(plan.scope_label, "private:speaker-a");
    assert_eq!(plan.base_model, PathBuf::from("models/parakeet.apr"));
    assert_eq!(plan.adapter_out, out);
    assert_eq!(plan.rank, 16);
    assert_eq!(plan.alpha, 32.0);
    assert_eq!(plan.steps, 500);
    assert_eq!(plan.lr, 1e-3);
    assert_eq!(plan.public_replay_ratio, 0.75);
    assert!(plan.quant_aware);
    assert_eq!(plan.train_count, 2);
    assert_eq!(plan.holdout_count, 1);

    let bad_empty_scope =
        sample_finetune_spec(SpeakerScope::Private("  ".to_string()), out.clone());
    assert!(build_tdt_finetune_plan(&bad_empty_scope).is_err());

    let mut bad_base = sample_finetune_spec(speaker_a(), out.clone());
    bad_base.base_model = PathBuf::new();
    assert!(build_tdt_finetune_plan(&bad_base).is_err());

    let mut same_paths = sample_finetune_spec(speaker_a(), out.clone());
    same_paths.base_model = out.clone();
    assert!(build_tdt_finetune_plan(&same_paths).is_err());

    let mut bad_replay = sample_finetune_spec(SpeakerScope::PublicShowcase, out.clone());
    bad_replay.public_replay_ratio = 0.50;
    assert!(build_tdt_finetune_plan(&bad_replay).is_err());

    let mut bad_overlap = sample_finetune_spec(speaker_a(), out.clone());
    bad_overlap.holdout_ids.push("take_001".to_string());
    assert!(build_tdt_finetune_plan(&bad_overlap).is_err());

    let mut bad_alpha = sample_finetune_spec(speaker_a(), out);
    bad_alpha.alpha = 0.0;
    assert!(build_tdt_finetune_plan(&bad_alpha).is_err());
}

#[test]
fn dispatch_executes_valid_commands_and_never_invokes_backend_on_invalid() {
    let tmp = TempDirGuard::new("dispatch");
    let out = tmp.path().join("adapter.apr");
    let mut backend = MockBackend::new();

    let convert_out =
        dispatch_tdt_command(&TdtCommand::Convert(sample_convert_spec()), &mut backend)
            .expect("convert dispatch");
    assert_eq!(
        convert_out,
        TdtDispatchOutput::Converted {
            output_path: PathBuf::from("models/parakeet.apr"),
            quant: TdtQuantMode::Int4Group32,
            num_tensors: 42,
        }
    );
    assert_eq!(backend.convert_calls, 1);

    let transcribe_out = dispatch_tdt_command(
        &TdtCommand::Transcribe(sample_transcribe_spec()),
        &mut backend,
    )
    .expect("transcribe dispatch");
    assert_eq!(
        transcribe_out,
        TdtDispatchOutput::Transcribed(TdtCliTranscript {
            text: "hello world".to_string(),
            token_count: 2,
            encoder_frames: 12,
            duration_secs: 0.96,
        })
    );
    assert_eq!(backend.transcribe_calls, 1);

    let finetune_out = dispatch_tdt_command(
        &TdtCommand::Finetune(sample_finetune_spec(speaker_a(), out.clone())),
        &mut backend,
    )
    .expect("finetune dispatch");
    match finetune_out {
        TdtDispatchOutput::Finetuned { plan, final_loss } => {
            assert_eq!(plan.adapter_out, out);
            assert!((final_loss - 0.125).abs() < 1e-6);
        }
        other => panic!("unexpected dispatch output: {other:?}"),
    }
    assert_eq!(backend.finetune_calls, 1);

    // Fail-closed: backend must never be called when validation rejects the spec.
    let mut untouched = MockBackend::new();
    let mut bad_convert = sample_convert_spec();
    bad_convert.quant_mode = "bogus".to_string();
    assert!(dispatch_tdt_command(&TdtCommand::Convert(bad_convert), &mut untouched).is_err());

    let mut bad_transcribe = sample_transcribe_spec();
    bad_transcribe.frame_shift_secs = f32::NAN;
    assert!(dispatch_tdt_command(&TdtCommand::Transcribe(bad_transcribe), &mut untouched).is_err());

    let mut bad_finetune = sample_finetune_spec(speaker_a(), tmp.path().join("bad.apr"));
    bad_finetune.lr = f32::NAN;
    assert!(dispatch_tdt_command(&TdtCommand::Finetune(bad_finetune), &mut untouched).is_err());
    assert_eq!(untouched.total_calls(), 0);
}

#[test]
fn dispatch_rejects_non_finite_or_negative_backend_metrics() {
    let tmp = TempDirGuard::new("bad_metrics");
    let out = tmp.path().join("adapter.apr");

    for bad_dur in [f32::NAN, f32::INFINITY, -0.5] {
        let mut backend = MockBackend::new();
        backend.override_duration = Some(bad_dur);
        let res = dispatch_tdt_command(
            &TdtCommand::Transcribe(sample_transcribe_spec()),
            &mut backend,
        );
        assert!(res.is_err());
    }

    for bad_loss in [f32::NAN, f32::INFINITY, -0.01] {
        let mut backend = MockBackend::new();
        backend.override_loss = Some(bad_loss);
        let res = dispatch_tdt_command(
            &TdtCommand::Finetune(sample_finetune_spec(speaker_a(), out.clone())),
            &mut backend,
        );
        assert!(res.is_err());
    }
}

#[cfg(unix)]
#[test]
fn adapter_path_blocks_symlink_and_dotdot_traversal_into_git_repo() {
    use std::os::unix::fs::symlink;

    let tmp = TempDirGuard::new("symlink_git_guard");
    let repo_root = tmp.path().join("repo");
    let repo_sub = repo_root.join("nested");
    let clean_dir = tmp.path().join("clean");
    fs::create_dir_all(repo_root.join(".git")).expect("create .git dir");
    fs::create_dir_all(&repo_sub).expect("create repo subdir");
    fs::create_dir_all(&clean_dir).expect("create clean dir");

    let link_path = clean_dir.join("link_to_repo_sub");
    symlink(&repo_sub, &link_path).expect("create symlink into git repo");

    // Symlink target resides inside a git repo even though lexical path does not.
    let via_symlink = link_path.join("adapter.lora");
    assert!(validate_adapter_output_path(&speaker_a(), &via_symlink).is_err());

    // Symlink followed by `..` resolves to repo_root/adapter.lora in POSIX and must be rejected.
    let via_symlink_dotdot = link_path.join("../adapter.lora");
    assert!(validate_adapter_output_path(&speaker_a(), &via_symlink_dotdot).is_err());

    // Parent traversal (..) into a git repo must also be rejected.
    let via_dotdot = clean_dir.join("../repo/nested/adapter.lora");
    assert!(validate_adapter_output_path(&speaker_a(), &via_dotdot).is_err());

    // Existing clean regular file outside any git repo must be allowed (no ENOTDIR false reject).
    let existing_clean_file = clean_dir.join("existing_adapter.lora");
    fs::write(&existing_clean_file, b"prev").expect("create existing clean regular file");
    assert!(validate_adapter_output_path(&speaker_a(), &existing_clean_file).is_ok());

    // Public showcase scope remains allowed.
    assert!(validate_adapter_output_path(&SpeakerScope::PublicShowcase, &via_symlink).is_ok());
}

#[test]
fn finetune_plan_preserves_validated_ids_and_rejects_duplicates() {
    let tmp = TempDirGuard::new("finetune_ids_dedup");
    let out = tmp.path().join("adapter.lora");

    let mut dup_train = sample_finetune_spec(speaker_a(), out.clone());
    dup_train.train_ids = vec!["t1".to_string(), " t1 ".to_string()];
    assert!(build_tdt_finetune_plan(&dup_train).is_err());

    let mut dup_holdout = sample_finetune_spec(speaker_a(), out.clone());
    dup_holdout.holdout_ids = vec!["h1".to_string(), "h1".to_string()];
    assert!(build_tdt_finetune_plan(&dup_holdout).is_err());

    let mut clean = sample_finetune_spec(speaker_a(), out);
    clean.train_ids = vec![" t1 ".to_string(), "t2".to_string()];
    clean.holdout_ids = vec![" h1 ".to_string()];
    let plan = build_tdt_finetune_plan(&clean).expect("valid finetune plan");
    assert_eq!(plan.train_ids, vec!["t1".to_string(), "t2".to_string()]);
    assert_eq!(plan.holdout_ids, vec!["h1".to_string()]);
    assert_eq!(plan.train_count, 2);
    assert_eq!(plan.holdout_count, 1);
}

#[test]
fn dispatch_rejects_mismatched_backend_output_variant() {
    struct MismatchedBackend;

    impl TdtBackend for MismatchedBackend {
        fn execute_convert(
            &mut self,
            _plan: &TdtConvertPlan,
        ) -> Result<TdtDispatchOutput, &'static str> {
            Ok(TdtDispatchOutput::Transcribed(TdtCliTranscript {
                text: "wrong".to_string(),
                token_count: 1,
                encoder_frames: 1,
                duration_secs: 0.1,
            }))
        }

        fn execute_transcribe(
            &mut self,
            _plan: &TdtTranscribePlan,
        ) -> Result<TdtDispatchOutput, &'static str> {
            Ok(TdtDispatchOutput::Converted {
                output_path: PathBuf::from("/tmp/wrong.apr"),
                tensor_count: 1,
                quant: TdtQuantMode::Int4Group32,
            })
        }

        fn execute_finetune(
            &mut self,
            _plan: &TdtFinetunePlan,
        ) -> Result<TdtDispatchOutput, &'static str> {
            Ok(TdtDispatchOutput::Converted {
                output_path: PathBuf::from("/tmp/wrong.apr"),
                tensor_count: 1,
                quant: TdtQuantMode::Int4Group32,
            })
        }
    }

    let tmp = TempDirGuard::new("mismatch_variant");
    let out = tmp.path().join("adapter.lora");
    let mut bad = MismatchedBackend;

    assert!(dispatch_tdt_command(&TdtCommand::Convert(sample_convert_spec()), &mut bad).is_err());
    assert!(
        dispatch_tdt_command(&TdtCommand::Transcribe(sample_transcribe_spec()), &mut bad).is_err()
    );
    assert!(dispatch_tdt_command(
        &TdtCommand::Finetune(sample_finetune_spec(speaker_a(), out)),
        &mut bad
    )
    .is_err());
}
