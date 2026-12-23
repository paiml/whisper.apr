//! Gather runtime `Facts` for GPU selection in `transcribe`.

#![cfg_attr(not(any(test, feature = "realizar-gpu")), allow(dead_code))]

use super::args::TranscribeArgs;
use super::gpu_choice::Model;
use crate::format::{ModelFamily, TensorDType};
use crate::model::ModelConfig;

#[cfg(any(test, feature = "realizar-gpu"))]
use super::{
    args::OutputFormatArg,
    gpu_choice::{Choice, Facts},
    gpu_fit,
};

/// Classify a loaded model for GPU selection.
pub(crate) fn model_kind(c: &ModelConfig, weight_dtype: Option<TensorDType>) -> Model {
    let is_f32 = weight_dtype == Some(TensorDType::F32);
    let layers = (c.n_audio_layer, c.n_text_layer);
    let shape = (c.n_vocab, layers, c.n_audio_state);
    match (c.model_family, is_f32, shape) {
        (ModelFamily::Moonshine, _, _) => Model::Moonshine,
        (ModelFamily::Whisper, true, (51865, (4, 4), 384)) => Model::Tiny,
        (ModelFamily::Whisper, true, (51866, (32, 4), 1280)) => Model::Turbo,
        _ => Model::OtherWhisper,
    }
}

/// True when an unmeasured decoding or range option differs from its default.
fn other_options(args: &TranscribeArgs) -> bool {
    args.temperature.abs() > 0.0
        || args.repetition_penalty
        || args.no_speech_thold.is_some()
        || args.offset_t != 0
        || args.duration != 0
}

/// Assemble non-hardware `Facts` from parsed arguments, model config, and stored weight type.
#[cfg(any(test, feature = "realizar-gpu"))]
pub(crate) fn facts_from(
    args: &TranscribeArgs,
    cfg: &ModelConfig,
    weight_dtype: Option<TensorDType>,
) -> Facts {
    Facts {
        gpu: args.gpu,
        no_gpu: args.no_gpu,
        built: true,
        need_bytes: gpu_fit::gpu_upload_bytes_needed(cfg.parameter_count() as u64),
        model: model_kind(cfg, weight_dtype),
        greedy: args.beam_size <= 0,
        translate: args.translate,
        prompt: !args.prompt.is_empty(),
        profile: args.profile,
        language: args.language != "auto",
        hotwords: args.hotwords.iter().any(|h| !h.is_empty()),
        timed_output: args.format != OutputFormatArg::Txt,
        other_options: other_options(args),
    }
}

/// Assemble non-hardware `Facts` for `transcribe` without touching the card.
#[cfg(feature = "realizar-gpu")]
pub(crate) fn collect(args: &TranscribeArgs, model: &crate::WhisperApr) -> Facts {
    facts_from(args, model.config(), model.weight_dtype())
}

/// Map a [`Choice`] into `(use_card, stderr_line)` respecting `quiet`, or a refusal message.
#[cfg(any(test, feature = "realizar-gpu"))]
pub(crate) fn plan_choice(choice: Choice, quiet: bool) -> Result<(bool, Option<String>), String> {
    match choice {
        Choice::Card => Ok((true, None)),
        Choice::Cpu(line) => Ok((false, line.filter(|_| !quiet))),
        Choice::Refuse(msg) => Err(msg),
    }
}

/// Probe CUDA and host memory; creates `CudaContext` only without `--gpu` and with a device.
#[cfg(feature = "realizar-gpu")]
pub(crate) fn probe_card(gpu: bool) -> super::gpu_choice::CardFacts {
    use trueno_gpu::driver::{classify_device_memory, CudaContext, DeviceMemoryClass};
    let device = realizar::cuda::CudaExecutor::is_available();
    let unified = !gpu
        && device
        && CudaContext::new(0)
            .and_then(|ctx| classify_device_memory(&ctx))
            .is_ok_and(|c| c == DeviceMemoryClass::UnifiedMemory);
    let read_free = unified || (gpu && gpu_fit::is_shared_memory_device());
    super::gpu_choice::CardFacts {
        device,
        unified,
        free_bytes: read_free.then(gpu_fit::available_memory_bytes).flatten(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::{Args, Command};
    use crate::cli::gpu_choice::{choose, CardFacts};
    use crate::cli::gpu_start::{decode_started, start_card};
    use clap::Parser;
    use TensorDType::{AprQ8, F16, F32};

    const GOOD_CARD: CardFacts = CardFacts {
        device: true,
        unified: true,
        free_bytes: Some(32_000_000_000),
    };

    fn decide(
        extra: &[&str],
        cfg: &ModelConfig,
        dt: Option<TensorDType>,
        card: CardFacts,
    ) -> Result<(bool, Option<String>), String> {
        let argv = [&["whisper-apr", "transcribe", "-f", "a.wav"][..], extra].concat();
        let parsed = Args::try_parse_from(argv).map_err(|e| e.to_string())?;
        let Command::Transcribe(t) = parsed.command else {
            return Err("not transcribe".into());
        };
        plan_choice(choose(&facts_from(&t, cfg, dt), || card), parsed.quiet)
    }

    #[test]
    fn model_kind_table() {
        let tiny_en = ModelConfig {
            n_vocab: 51864,
            ..ModelConfig::tiny()
        };
        let cases = [
            (ModelConfig::tiny(), Some(F32), Model::Tiny),
            (tiny_en, Some(F32), Model::OtherWhisper),
            (ModelConfig::tiny(), Some(F16), Model::OtherWhisper),
            (ModelConfig::tiny(), Some(AprQ8), Model::OtherWhisper),
            (ModelConfig::large_v3_turbo(), Some(F32), Model::Turbo),
            (ModelConfig::tiny(), None, Model::OtherWhisper),
            (ModelConfig::base(), Some(F32), Model::OtherWhisper),
            (ModelConfig::moonshine_tiny(), None, Model::Moonshine),
        ];
        for (cfg, dtype, expected) in cases {
            assert_eq!(model_kind(&cfg, dtype), expected);
        }
    }

    #[test]
    fn other_options_table() {
        let check = |extra: &[&str], expected: bool| {
            let argv = [&["transcribe", "-f", "a.wav"][..], extra].concat();
            let got = TranscribeArgs::try_parse_from(argv).map(|a| other_options(&a));
            assert_eq!(got.ok(), Some(expected), "{extra:?}");
        };
        check(&[], false);
        check(&["--temperature", "0.2"], true);
        check(&["--repetition-penalty"], true);
        check(&["--no-speech-thold", "0.5"], true);
        check(&["--offset-t", "100"], true);
        check(&["--duration", "500"], true);
    }

    #[test]
    fn default_args_reach_card_for_tiny_and_turbo() {
        let up = |_| Ok::<_, String>("g");
        for cfg in [&ModelConfig::tiny(), &ModelConfig::large_v3_turbo()] {
            let plan = decide(&[], cfg, Some(F32), GOOD_CARD);
            assert_eq!(plan, Ok((true, None)));
            let ran = plan.and_then(|(use_gpu, _)| {
                if !use_gpu {
                    return Ok("cpu");
                }
                let s = start_card("m", false, up, |_| Ok(()), || Ok("m"))?;
                decode_started(s, (), |_| {}, |g, ()| Ok(g), |_, ()| Ok("cpu"))
            });
            assert_eq!(ran, Ok("g"));
        }
    }

    #[test]
    fn each_deviation_uses_cpu_and_quiet_hides_line() {
        let tiny = ModelConfig::tiny();
        let cpu = |extra: &[&str], cfg: &ModelConfig, dt, card, want_line| {
            let got = decide(extra, cfg, dt, card);
            let ok = matches!(&got, Ok((false, l)) if l.is_some() == want_line);
            assert!(ok, "{extra:?}: {got:?}");
        };
        let f = |extra: &[&str], line| cpu(extra, &tiny, Some(F32), GOOD_CARD, line);
        f(&["--no-gpu"], false);
        f(&["--beam-size", "5"], true);
        f(&["--translate"], true);
        f(&["--prompt", "x"], true);
        f(&["--profile"], true);
        f(&["--language", "en"], true);
        f(&["--hotwords", "x"], true);
        f(&["--format", "json"], true);
        f(&["--format", "srt"], true);
        f(&["--temperature", "0.2"], true);
        f(&["--offset-t", "100"], true);
        f(&["--quiet", "--prompt", "x"], false);
        cpu(&[], &ModelConfig::base(), Some(F32), GOOD_CARD, true);
        cpu(&[], &tiny, Some(F16), GOOD_CARD, true);
        let card_case = |edit: fn(&mut CardFacts)| {
            let mut c = GOOD_CARD;
            edit(&mut c);
            cpu(&[], &tiny, Some(F32), c, true);
        };
        card_case(|c| c.device = false);
        card_case(|c| c.unified = false);
        card_case(|c| c.free_bytes = None);
        card_case(|c| c.free_bytes = Some(500_000_000));
    }
}
