//! Unit tests for `translate`, `benchmark`, and `test` CLI commands (#222).
//!
//! Verifies that:
//! - `translate` and `benchmark` never silently fall back to an unweighted `WhisperApr::tiny()`
//! - both fail cleanly when no model file exists or when `--model-path` points to a missing/corrupt file
//! - `benchmark` refuses unsupported/unused `--backend` values and ineffective options
//! - `test` explicitly reports that it runs an unweighted synthetic pipeline smoke test

use std::fs;
use std::path::{Path, PathBuf};

use crate::cli::args::{
    Args, BackendArg, BenchmarkArgs, Command, ModelSize, OutputFormatArg, TestArgs, TranslateArgs,
};
use crate::cli::commands::{
    execute_whisper_decode, run_benchmark, run_benchmark_in_cache, run_test, run_translate,
    run_translate_in_cache, run_whisper_benchmark_iterations, CliError,
};
use crate::{TranscribeOptions, WhisperApr};

fn quiet_global_args() -> Args {
    Args {
        command: Command::Tui,
        verbose: false,
        quiet: true,
        json: false,
        trace: None,
        no_color: false,
    }
}

/// Write a minimal valid 16 kHz, 16-bit mono PCM WAV file containing `num_samples` zero samples.
fn write_silent_wav(path: &Path, num_samples: usize) {
    let data_bytes = (num_samples * 2) as u32;
    let riff_size = 36u32 + data_bytes;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // NumChannels = 1
    wav.extend_from_slice(&16000u32.to_le_bytes()); // SampleRate = 16000
    wav.extend_from_slice(&32000u32.to_le_bytes()); // ByteRate = 16000 * 1 * 2
    wav.extend_from_slice(&2u16.to_le_bytes()); // BlockAlign = 2
    wav.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample = 16
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    wav.resize(44 + data_bytes as usize, 0);
    fs::write(path, wav).expect("write test wav file");
}

fn default_benchmark_args() -> BenchmarkArgs {
    BenchmarkArgs {
        model: ModelSize::Tiny,
        model_path: None,
        backend: BackendArg::Simd,
        iterations: 1,
        lfm2: false,
        component: "all".to_string(),
        seq_len: 128,
        full_size: false,
    }
}

#[test]
fn test_translate_missing_model_path_returns_error() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let wav_path = dir.path().join("sample.wav");
    write_silent_wav(&wav_path, 1600);
    let missing_model = dir.path().join("missing-model.apr");

    let args = TranslateArgs {
        input: wav_path,
        model: ModelSize::Base,
        model_path: Some(missing_model),
        output: None,
        format: OutputFormatArg::Txt,
        gpu: false,
        threads: None,
    };

    let result = run_translate(args, &quiet_global_args());
    assert!(
        matches!(result, Err(CliError::InvalidArgument(_))),
        "expected InvalidArgument error for missing model file, got: {result:?}"
    );
}

#[test]
fn test_translate_corrupt_model_path_fails_to_load() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let wav_path = dir.path().join("sample.wav");
    write_silent_wav(&wav_path, 1600);

    let corrupt_model = dir.path().join("corrupt.apr");
    fs::write(&corrupt_model, b"not a valid apr model header or weights")
        .expect("write corrupt apr");

    let args = TranslateArgs {
        input: wav_path,
        model: ModelSize::Tiny,
        model_path: Some(corrupt_model),
        output: None,
        format: OutputFormatArg::Txt,
        gpu: false,
        threads: None,
    };

    let result = run_translate(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                !msg.is_empty(),
                "model load error message should be non-empty"
            );
        }
        other => panic!("expected model load error for corrupt --model-path, got: {other:?}"),
    }
}

#[test]
#[cfg(not(feature = "converter"))]
fn test_translate_uncached_model_returns_error() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let empty_cache = tempfile::tempdir().expect("create isolated empty cache dir");
    let wav_path = dir.path().join("sample.wav");
    write_silent_wav(&wav_path, 1600);

    let args = TranslateArgs {
        input: wav_path,
        model: ModelSize::LargeV3Turbo,
        model_path: None,
        output: None,
        format: OutputFormatArg::Txt,
        gpu: false,
        threads: None,
    };

    let result = run_translate_in_cache(args, &quiet_global_args(), empty_cache.path(), false);
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.contains("not cached") || msg.contains("--model-path"),
                "expected clear uncached model error, got: {msg}"
            );
        }
        other => panic!("expected InvalidArgument error for uncached model, got: {other:?}"),
    }
}

#[test]
#[cfg(not(any(feature = "realizar-gpu", feature = "webgpu")))]
fn test_translate_gpu_refused_without_gpu_feature() {
    let args = TranslateArgs {
        input: PathBuf::from("nonexistent.wav"),
        model: ModelSize::Base,
        model_path: None,
        output: None,
        format: OutputFormatArg::Txt,
        gpu: true,
        threads: None,
    };

    let result = run_translate(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.contains("GPU"),
                "expected GPU refusal message, got: {msg}"
            );
        }
        other => panic!("expected GPU refusal error, got: {other:?}"),
    }
}

#[test]
fn test_benchmark_missing_model_path_returns_error() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let mut args = default_benchmark_args();
    args.model_path = Some(dir.path().join("missing-bench.apr"));

    let result = run_benchmark(args, &quiet_global_args());
    assert!(
        matches!(result, Err(CliError::InvalidArgument(_))),
        "expected InvalidArgument error for missing model file, got: {result:?}"
    );
}

#[test]
fn test_benchmark_corrupt_model_path_fails_to_load() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let corrupt_model = dir.path().join("corrupt-bench.apr");
    fs::write(&corrupt_model, b"invalid apr payload for benchmark").expect("write corrupt apr");

    let mut args = default_benchmark_args();
    args.model_path = Some(corrupt_model);

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                !msg.is_empty(),
                "model load error message should be non-empty"
            );
        }
        other => panic!("expected model load error for corrupt --model-path, got: {other:?}"),
    }
}

#[test]
#[cfg(not(feature = "converter"))]
fn test_benchmark_uncached_model_returns_error() {
    let empty_cache = tempfile::tempdir().expect("create isolated empty cache dir");
    let mut args = default_benchmark_args();
    args.model = ModelSize::LargeV3Turbo;

    let result = run_benchmark_in_cache(args, &quiet_global_args(), empty_cache.path(), false);
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.contains("not cached") || msg.contains("--model-path"),
                "expected clear uncached model error, got: {msg}"
            );
        }
        other => panic!("expected InvalidArgument error for uncached model, got: {other:?}"),
    }
}

#[test]
fn test_benchmark_refuses_wasm_backend() {
    let mut args = default_benchmark_args();
    args.backend = BackendArg::Wasm;

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.to_lowercase().contains("wasm"),
                "expected wasm refusal message, got: {msg}"
            );
        }
        other => panic!("expected InvalidArgument for wasm backend, got: {other:?}"),
    }
}

#[test]
fn test_benchmark_refuses_all_backend() {
    let mut args = default_benchmark_args();
    args.backend = BackendArg::All;

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.to_lowercase().contains("all"),
                "expected 'all' backend refusal message, got: {msg}"
            );
        }
        other => panic!("expected InvalidArgument for all backend, got: {other:?}"),
    }
}

#[test]
#[cfg(not(feature = "realizar-gpu"))]
fn test_benchmark_refuses_cuda_backend_without_feature() {
    let mut args = default_benchmark_args();
    args.backend = BackendArg::Cuda;

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.to_lowercase().contains("cuda"),
                "expected cuda refusal message, got: {msg}"
            );
        }
        other => panic!("expected InvalidArgument for cuda backend, got: {other:?}"),
    }
}

#[test]
fn test_benchmark_refuses_zero_iterations() {
    let mut args = default_benchmark_args();
    args.iterations = 0;

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.contains("iterations"),
                "expected iterations error, got: {msg}"
            );
        }
        other => panic!("expected InvalidArgument for 0 iterations, got: {other:?}"),
    }
}

#[test]
fn test_benchmark_refuses_lfm2_flags_without_lfm2() {
    let mut args = default_benchmark_args();
    args.component = "gqa".to_string();
    args.seq_len = 256;
    args.full_size = true;

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(msg.contains("--component"), "missing --component in: {msg}");
            assert!(msg.contains("--seq-len"), "missing --seq-len in: {msg}");
            assert!(msg.contains("--full-size"), "missing --full-size in: {msg}");
        }
        other => panic!("expected InvalidArgument for LFM2 flags without --lfm2, got: {other:?}"),
    }
}

#[test]
fn test_benchmark_refuses_ineffective_flags_with_lfm2() {
    let mut args = default_benchmark_args();
    args.lfm2 = true;
    args.model_path = Some(PathBuf::from("unused.apr"));
    args.backend = BackendArg::Wasm;

    let result = run_benchmark(args, &quiet_global_args());
    match result {
        Err(CliError::InvalidArgument(msg)) => {
            assert!(
                msg.contains("--model-path"),
                "missing --model-path in: {msg}"
            );
            assert!(msg.contains("--backend"), "missing --backend in: {msg}");
        }
        other => panic!("expected InvalidArgument for ineffective --lfm2 flags, got: {other:?}"),
    }
}

#[test]
fn test_run_test_reports_unweighted_synthetic_smoke_test() {
    let args = TestArgs {
        backend: BackendArg::Wasm,
        demo: None,
        pipeline: None,
    };

    let result = run_test(args, &quiet_global_args()).expect("run_test should succeed");
    assert!(result.success);
    assert!(
        result.message.contains("unweighted") && result.message.contains("synthetic"),
        "expected run_test message to explicitly disclose unweighted synthetic model, got: {}",
        result.message
    );
}

#[test]
#[cfg(not(feature = "realizar-gpu"))]
fn test_execute_whisper_decode_fails_closed_when_gpu_requested_without_realizar_gpu() {
    let res = execute_whisper_decode(
        WhisperApr::tiny(),
        &[],
        TranscribeOptions::default(),
        true,
        &quiet_global_args(),
    );
    assert!(
        matches!(res, Err(CliError::InvalidArgument(ref msg)) if msg.contains("realizar-gpu")),
        "execute_whisper_decode must fail closed when use_gpu=true without realizar-gpu, got: {res:?}"
    );
}

#[test]
fn test_run_whisper_benchmark_iterations_fails_closed_on_non_simd_cpu_backend() {
    let res = run_whisper_benchmark_iterations(
        WhisperApr::tiny(),
        BackendArg::Wasm,
        &[],
        &TranscribeOptions::default(),
        1,
        &quiet_global_args(),
    );
    assert!(
        matches!(res, Err(CliError::InvalidArgument(ref msg)) if msg.contains("not supported")),
        "run_whisper_benchmark_iterations must fail closed on non-SIMD backend, got: {res:?}"
    );
}
