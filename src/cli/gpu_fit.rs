//! Up-front memory check for `transcribe --gpu` (whisper.apr#145).
//!
//! On a shared-memory device (Jetson Orin Nano class, 8 GB) the CUDA upload of
//! large-v3-turbo ran the device out of memory after the host copy of the weights
//! had already taken its share. The check here refuses before the upload starts and
//! names the memory the upload needs, instead of letting the OOM killer end the run.
//!
//! The estimate is deliberately simple and stated as one: FP32 weights, counted
//! twice. The device copy is one W; the upload also builds a transposed host copy
//! of the same size while the original is still resident, so the upload needs about
//! 2 W of free memory on top of what the process already holds.

#![cfg_attr(not(feature = "realizar-gpu"), allow(dead_code))]

/// Bytes per FP32 weight.
const F32_BYTES: u64 = 4;

/// Fixed scratch + cuBLAS workspace headroom for Parakeet-TDT FP16 GPU upload
/// (32 MiB device+host activation/output scratch + 256 MiB cuBLAS/CUDA context overhead).
const PARAKEET_SCRATCH_AND_CUBLAS_HEADROOM_BYTES: u64 = 288 * 1024 * 1024;

/// Free memory the GPU upload needs, in bytes: the FP32 weights, twice.
pub fn gpu_upload_bytes_needed(parameter_count: u64) -> u64 {
    parameter_count.saturating_mul(F32_BYTES).saturating_mul(2)
}

/// Free memory the Parakeet-TDT FP16 GPU upload needs on a shared-memory device:
/// all uploaded FP16 weights + peak host staging copy for the largest single layer
/// + activation/output scratch buffers + cuBLAS workspace/context headroom.
pub fn parakeet_gpu_upload_bytes_needed(fp16_weight_bytes: u64, max_layer_bytes: u64) -> u64 {
    fp16_weight_bytes
        .saturating_add(max_layer_bytes)
        .saturating_add(PARAKEET_SCRATCH_AND_CUBLAS_HEADROOM_BYTES)
}

/// True when the device-tree model string names a Jetson. Jetsons are the
/// shared-memory devices of #145: the GPU allocates from the same RAM the host
/// check reads. On a discrete GPU the weights live in VRAM, so the host check
/// does not apply there and must not refuse.
pub fn device_tree_model_is_jetson(model: &str) -> bool {
    model.contains("Jetson")
}

/// True on a shared-memory (Jetson) device, read from `/proc/device-tree/model`.
pub fn is_shared_memory_device() -> bool {
    std::fs::read_to_string("/proc/device-tree/model")
        .map(|m| device_tree_model_is_jetson(&m))
        .unwrap_or(false)
}

/// Parse `MemAvailable` (kB in `/proc/meminfo`) into bytes.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kb.checked_mul(1024)
}

/// Free memory now, in bytes. `None` where `/proc/meminfo` is not readable,
/// in which case the check does not refuse.
pub fn available_memory_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available(&meminfo)
}

/// The refusal message when `need` bytes will not fit in `available`, or `None`
/// when the upload may proceed. Unknown availability never refuses.
pub fn gpu_fit_refusal(need: u64, available: Option<u64>) -> Option<String> {
    let available = available?;
    if need <= available {
        return None;
    }
    Some(format!(
        "GPU upload needs about {:.1} GB of free memory, but only {:.1} GB is available \
         on this device. Run without --gpu, or use a device with more memory.",
        need as f64 / 1e9,
        available as f64 / 1e9,
    ))
}

/// Selected inference backend for `whisper-apr transcribe` (#228).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSelection {
    /// Explicit `--gpu`: strict, returns an error if the card cannot be used.
    ExplicitGpu,
    /// Auto-selected GPU for a measured cell; falls back to CPU if upload or
    /// warm-up fails before decoding starts.
    AutoGpu,
    /// Run on CPU, with an optional one-line notice explaining why auto-GPU
    /// stayed on the processor and how to enable the card (`--gpu`).
    Cpu {
        /// Optional one-line notice naming the unmeasured reason and `--gpu`.
        notice: Option<String>,
    },
}

/// Inputs that govern automatic GPU selection (#228).
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub struct AutoGpuInput<'a> {
    /// User passed `--gpu`.
    pub gpu_flag: bool,
    /// User passed `--no-gpu`.
    pub no_gpu_flag: bool,
    /// Build has `realizar-gpu` and a CUDA device is available.
    pub cuda_available: bool,
    /// Host is a shared-memory device (measured for auto-GPU).
    pub shared_memory_device: bool,
    /// Loaded model variant.
    pub model_type: crate::ModelType,
    /// Requested language (`""` or `"auto"` means auto-detect).
    pub language: &'a str,
    /// True when no non-empty `--hotwords` were supplied.
    pub hotwords_empty: bool,
    /// True when output format is plain text (`txt`).
    pub is_txt_format: bool,
    /// Beam size (`<= 1` means greedy).
    pub beam_size: i32,
    /// True when `--prompt` is empty.
    pub prompt_empty: bool,
    /// True when `--translate` is requested.
    pub translate: bool,
}

/// Choose GPU vs CPU backend according to #228 measured auto-GPU rules.
///
/// - `--gpu` stays strict (`ExplicitGpu`).
/// - `--no-gpu` or absence of CUDA stays on CPU silently.
/// - Without a flag on a machine with CUDA, auto-selects GPU only in cells
///   measured faster with identical text (`Tiny` / `LargeV3Turbo`, shared-memory
///   device, auto language, greedy, plain `txt`, no prompt/hotwords/translate).
///   Otherwise stays on CPU with one line explaining why and how to pass `--gpu`.
#[must_use]
pub fn select_gpu_backend(input: &AutoGpuInput<'_>) -> GpuSelection {
    if input.gpu_flag {
        return GpuSelection::ExplicitGpu;
    }
    if input.no_gpu_flag || !input.cuda_available {
        return GpuSelection::Cpu { notice: None };
    }

    let mut reasons: Vec<String> = Vec::new();
    if !input.shared_memory_device {
        reasons.push("discrete GPU is not measured for auto-GPU".to_string());
    }
    if !matches!(
        input.model_type,
        crate::ModelType::Tiny | crate::ModelType::LargeV3Turbo
    ) {
        reasons.push(format!(
            "model {:?} is not measured for auto-GPU",
            input.model_type
        ));
    }
    if !(input.language.is_empty() || input.language.eq_ignore_ascii_case("auto")) {
        reasons.push(format!(
            "explicit language '{}' is not measured for auto-GPU",
            input.language
        ));
    }
    if !input.hotwords_empty {
        reasons.push("--hotwords is not measured for auto-GPU".to_string());
    }
    if !input.is_txt_format {
        reasons.push("non-txt output format is not measured for auto-GPU".to_string());
    }
    if input.beam_size > 1 {
        reasons.push("beam search is not measured for auto-GPU".to_string());
    }
    if !input.prompt_empty {
        reasons.push("--prompt is not measured for auto-GPU".to_string());
    }
    if input.translate {
        reasons.push("--translate is not measured for auto-GPU".to_string());
    }

    if reasons.is_empty() {
        GpuSelection::AutoGpu
    } else {
        GpuSelection::Cpu {
            notice: Some(format!(
                "[INFO] Using CPU ({}) — pass --gpu to enable GPU",
                reasons.join("; ")
            )),
        }
    }
}

/// Run GPU init + warm-up + decode with pre-decode CPU fallback for auto-GPU (#228).
///
/// - When `strict_gpu` is `true` (`--gpu`), upload/init or warm-up errors return
///   `Err` immediately with no CPU fallback.
/// - When `strict_gpu` is `false` (auto-GPU), upload/init or warm-up errors
///   recover the CPU model, call `on_fallback`, and run `decode_cpu` before
///   any audio is decoded.
/// - Once warm-up succeeds and `decode_gpu` starts, errors are returned directly:
///   the backend never switches in the middle of a file.
#[allow(clippy::too_many_arguments)]
pub fn run_with_gpu_fallback<
    M,
    G,
    T,
    E,
    FInit,
    FWarmup,
    FRecover,
    FDecodeGpu,
    FDecodeCpu,
    FNotice,
>(
    strict_gpu: bool,
    model: M,
    init_gpu: FInit,
    warmup_gpu: FWarmup,
    recover_cpu: FRecover,
    decode_gpu: FDecodeGpu,
    decode_cpu: FDecodeCpu,
    mut on_fallback: FNotice,
) -> Result<T, E>
where
    FInit: FnOnce(M) -> Result<G, (M, E)>,
    FWarmup: FnOnce(&mut G) -> Result<(), E>,
    FRecover: FnOnce(G) -> M,
    FDecodeGpu: FnOnce(G) -> Result<T, E>,
    FDecodeCpu: FnOnce(M) -> Result<T, E>,
    FNotice: FnMut(&str, &E),
{
    let mut gpu = match init_gpu(model) {
        Ok(gpu) => gpu,
        Err((model, err)) => {
            if strict_gpu {
                return Err(err);
            }
            on_fallback("GPU upload/init failed", &err);
            return decode_cpu(model);
        }
    };

    if let Err(err) = warmup_gpu(&mut gpu) {
        if strict_gpu {
            return Err(err);
        }
        on_fallback("GPU warmup failed", &err);
        let model = recover_cpu(gpu);
        return decode_cpu(model);
    }

    decode_gpu(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelType;

    const GB: u64 = 1_000_000_000;

    fn measured_input() -> AutoGpuInput<'static> {
        AutoGpuInput {
            gpu_flag: false,
            no_gpu_flag: false,
            cuda_available: true,
            shared_memory_device: true,
            model_type: ModelType::LargeV3Turbo,
            language: "auto",
            hotwords_empty: true,
            is_txt_format: true,
            beam_size: -1,
            prompt_empty: true,
            translate: false,
        }
    }

    #[test]
    fn auto_gpu_selects_gpu_for_measured_tiny_and_turbo_cells() {
        assert_eq!(select_gpu_backend(&measured_input()), GpuSelection::AutoGpu);
        let tiny = AutoGpuInput {
            model_type: ModelType::Tiny,
            ..measured_input()
        };
        assert_eq!(select_gpu_backend(&tiny), GpuSelection::AutoGpu);
    }

    #[test]
    fn explicit_gpu_and_no_gpu_flags_always_win() {
        let explicit = AutoGpuInput {
            gpu_flag: true,
            shared_memory_device: false,
            model_type: ModelType::Medium,
            translate: true,
            ..measured_input()
        };
        assert_eq!(select_gpu_backend(&explicit), GpuSelection::ExplicitGpu);

        let no_gpu = AutoGpuInput {
            no_gpu_flag: true,
            ..measured_input()
        };
        assert_eq!(
            select_gpu_backend(&no_gpu),
            GpuSelection::Cpu { notice: None }
        );

        let no_cuda = AutoGpuInput {
            cuda_available: false,
            ..measured_input()
        };
        assert_eq!(
            select_gpu_backend(&no_cuda),
            GpuSelection::Cpu { notice: None }
        );
    }

    #[test]
    fn unmeasured_axes_stay_on_cpu_with_single_line_notice_naming_reason_and_gpu_flag() {
        let cases: [(&str, AutoGpuInput<'static>, &str); 11] = [
            (
                "discrete",
                AutoGpuInput {
                    shared_memory_device: false,
                    ..measured_input()
                },
                "discrete GPU",
            ),
            (
                "base",
                AutoGpuInput {
                    model_type: ModelType::Base,
                    ..measured_input()
                },
                "Base",
            ),
            (
                "small",
                AutoGpuInput {
                    model_type: ModelType::Small,
                    ..measured_input()
                },
                "Small",
            ),
            (
                "medium",
                AutoGpuInput {
                    model_type: ModelType::Medium,
                    ..measured_input()
                },
                "Medium",
            ),
            (
                "large_v3",
                AutoGpuInput {
                    model_type: ModelType::LargeV3,
                    ..measured_input()
                },
                "LargeV3",
            ),
            (
                "language",
                AutoGpuInput {
                    language: "en",
                    ..measured_input()
                },
                "explicit language",
            ),
            (
                "hotwords",
                AutoGpuInput {
                    hotwords_empty: false,
                    ..measured_input()
                },
                "--hotwords",
            ),
            (
                "subtitle",
                AutoGpuInput {
                    is_txt_format: false,
                    ..measured_input()
                },
                "non-txt",
            ),
            (
                "beam",
                AutoGpuInput {
                    beam_size: 5,
                    ..measured_input()
                },
                "beam search",
            ),
            (
                "prompt",
                AutoGpuInput {
                    prompt_empty: false,
                    ..measured_input()
                },
                "--prompt",
            ),
            (
                "translate",
                AutoGpuInput {
                    translate: true,
                    ..measured_input()
                },
                "--translate",
            ),
        ];

        for (label, input, expected_reason) in cases {
            match select_gpu_backend(&input) {
                GpuSelection::Cpu { notice: Some(line) } => {
                    assert!(
                        !line.contains('\n'),
                        "{label}: notice must be one line: {line}"
                    );
                    assert!(
                        line.contains(expected_reason),
                        "{label}: notice must name reason '{expected_reason}': {line}"
                    );
                    assert!(
                        line.contains("--gpu"),
                        "{label}: notice must explain how to enable GPU: {line}"
                    );
                }
                other => panic!("{label}: expected Cpu with notice, got {other:?}"),
            }
        }
    }

    #[test]
    fn auto_gpu_falls_back_to_cpu_on_upload_and_warmup_errors_before_decode() {
        let mut notices = Vec::new();
        let res: Result<&str, &str> = run_with_gpu_fallback(
            false,
            "cpu_model",
            |m| Err((m, "oom")),
            |_: &mut &str| unreachable!("warmup must not run on init failure"),
            |_| unreachable!("recover must not run on init failure"),
            |_| unreachable!("decode_gpu must not run on init failure"),
            |m| {
                assert_eq!(m, "cpu_model");
                Ok("cpu_ok_after_init_fail")
            },
            |stage, err| notices.push(format!("{stage}: {err}")),
        );
        assert_eq!(res, Ok("cpu_ok_after_init_fail"));
        assert_eq!(notices.len(), 1);
        assert!(notices[0].contains("upload/init"));

        let mut warmup_notices = Vec::new();
        let res2: Result<&str, &str> = run_with_gpu_fallback(
            false,
            "cpu_model",
            |m| Ok(m),
            |_| Err("ptx compile failed"),
            |g| g,
            |_| unreachable!("decode_gpu must not run on warmup failure"),
            |m| {
                assert_eq!(m, "cpu_model");
                Ok("cpu_ok_after_warmup_fail")
            },
            |stage, err| warmup_notices.push(format!("{stage}: {err}")),
        );
        assert_eq!(res2, Ok("cpu_ok_after_warmup_fail"));
        assert_eq!(warmup_notices.len(), 1);
        assert!(warmup_notices[0].contains("warmup"));
    }

    #[test]
    fn auto_gpu_never_switches_to_cpu_mid_file_and_strict_gpu_never_falls_back() {
        let mut cpu_called = false;
        let mid_file: Result<&str, &str> = run_with_gpu_fallback(
            false,
            "cpu_model",
            |m| Ok(m),
            |_| Ok(()),
            |g| g,
            |_| Err("mid-file cuda error"),
            |_| {
                cpu_called = true;
                Ok("must_not_run")
            },
            |_, _| panic!("no fallback notice after warmup succeeded"),
        );
        assert_eq!(mid_file, Err("mid-file cuda error"));
        assert!(!cpu_called, "must never switch to CPU mid-file");

        let strict_init: Result<&str, &str> = run_with_gpu_fallback(
            true,
            "cpu_model",
            |m| Err((m, "no device")),
            |_: &mut &str| Ok(()),
            |g| g,
            |_| Ok("gpu"),
            |_| unreachable!("strict --gpu must never fall back on init failure"),
            |_, _| unreachable!("strict --gpu must not emit fallback notice"),
        );
        assert_eq!(strict_init, Err("no device"));

        let strict_warmup: Result<&str, &str> = run_with_gpu_fallback(
            true,
            "cpu_model",
            |m| Ok(m),
            |_| Err("warmup failed"),
            |g| g,
            |_| Ok("gpu"),
            |_| unreachable!("strict --gpu must never fall back on warmup failure"),
            |_, _| unreachable!("strict --gpu must not emit fallback notice"),
        );
        assert_eq!(strict_warmup, Err("warmup failed"));
    }

    #[test]
    fn parses_mem_available_in_bytes() {
        let meminfo = "MemTotal:        7800000 kB\nMemFree:          100000 kB\nMemAvailable:    2000000 kB\n";
        assert_eq!(parse_mem_available(meminfo), Some(2_000_000 * 1024));
    }

    #[test]
    fn missing_mem_available_is_none() {
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: x kB\n"), None);
    }

    #[test]
    fn fits_when_need_is_within_available() {
        assert!(gpu_fit_refusal(3 * GB, Some(3 * GB)).is_none());
        assert!(gpu_fit_refusal(GB, Some(6 * GB)).is_none());
    }

    #[test]
    fn refuses_and_names_the_need_when_it_does_not_fit() {
        let msg = gpu_fit_refusal(6_500_000_000, Some(3_900_000_000)).expect("must refuse");
        assert!(msg.contains("6.5 GB"), "names the need: {msg}");
        assert!(msg.contains("3.9 GB"), "names the available: {msg}");
        assert!(msg.contains("without --gpu"), "says what to do: {msg}");
    }

    #[test]
    fn unknown_availability_does_not_refuse() {
        assert!(gpu_fit_refusal(10 * GB, None).is_none());
    }

    #[test]
    fn jetson_model_string_is_shared_memory() {
        assert!(device_tree_model_is_jetson(
            "NVIDIA Jetson Orin Nano Developer Kit"
        ));
        assert!(!device_tree_model_is_jetson("Dell PowerEdge R750"));
    }

    #[test]
    fn huge_parameter_count_saturates_instead_of_wrapping() {
        assert_eq!(gpu_upload_bytes_needed(u64::MAX), u64::MAX);
    }

    #[test]
    fn need_is_two_fp32_copies_of_the_parameters() {
        assert_eq!(gpu_upload_bytes_needed(1_000), 8_000);
    }

    #[test]
    fn parakeet_upload_bytes_includes_weights_staging_and_cublas_headroom() {
        let weights = 1_268_000_000_u64;
        let max_layer = 16_777_216_u64;
        let need = parakeet_gpu_upload_bytes_needed(weights, max_layer);
        assert!(
            need > weights + max_layer + 256 * 1024 * 1024,
            "need={need} must cover weights + staging + cuBLAS headroom"
        );
        assert_eq!(
            parakeet_gpu_upload_bytes_needed(u64::MAX, max_layer),
            u64::MAX
        );
    }
}
