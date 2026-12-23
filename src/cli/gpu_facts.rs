//! Gather runtime `Facts` for GPU selection in `transcribe`.

#![cfg_attr(not(any(test, feature = "realizar-gpu")), allow(dead_code))]

use super::args::TranscribeArgs;
use super::gpu_choice::Model;
use crate::format::{ModelFamily, TensorDType};
use crate::model::ModelConfig;

#[cfg(feature = "realizar-gpu")]
use super::{args::OutputFormatArg, gpu_choice::Facts, gpu_fit};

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

/// Assemble non-hardware `Facts` for `transcribe` without touching the card.
#[cfg(feature = "realizar-gpu")]
pub(crate) fn collect(args: &TranscribeArgs, model: &crate::WhisperApr) -> Facts {
    let cfg = model.config();
    Facts {
        gpu: args.gpu,
        no_gpu: args.no_gpu,
        built: true,
        need_bytes: gpu_fit::gpu_upload_bytes_needed(cfg.parameter_count() as u64),
        model: model_kind(cfg, model.weight_dtype()),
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
    use clap::Parser;
    use TensorDType::{AprQ8, F16, F32};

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
}
