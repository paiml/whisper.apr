//! Decide whether `transcribe` runs on the graphics card or the CPU.

#![cfg_attr(not(any(test, feature = "realizar-gpu")), allow(dead_code))]

use super::gpu_fit::gpu_fit_refusal;

const NO_DEV: &str = "using the CPU: no CUDA device";
const MOON: &str = "using the CPU: the GPU cannot run this model";
const MODEL: &str =
    "using the CPU: the GPU is not the default for this model yet; --gpu turns it on";
const DISCRETE: &str =
    "using the CPU: the GPU is not the default on cards with their own memory yet; --gpu turns it on";
const OPT: &str =
    "using the CPU: the GPU is not the default with these options yet; --gpu turns it on";

/// Model kind relevant to GPU selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Model {
    /// Whisper tiny.
    Tiny,
    /// Whisper large-v3-turbo.
    Turbo,
    /// Any other Whisper model size.
    #[default]
    OtherWhisper,
    /// Moonshine model (CPU only).
    Moonshine,
}

/// Runtime facts used to choose between the graphics card and the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct Facts {
    /// `--gpu` flag was set.
    pub(crate) gpu: bool,
    /// `--no-gpu` flag was set.
    pub(crate) no_gpu: bool,
    /// Binary has the GPU feature.
    pub(crate) built: bool,
    /// A CUDA device answers.
    pub(crate) device: bool,
    /// The device shares memory with the host.
    pub(crate) unified: bool,
    /// Bytes the GPU upload needs.
    pub(crate) need_bytes: u64,
    /// Available bytes for the upload, or `None` when unknown.
    pub(crate) free_bytes: Option<u64>,
    /// Loaded model kind.
    pub(crate) model: Model,
    /// Decoding uses greedy search.
    pub(crate) greedy: bool,
    /// `--translate` flag was set.
    pub(crate) translate: bool,
    /// `--prompt` was supplied.
    pub(crate) prompt: bool,
    /// `--profile` flag was set.
    pub(crate) profile: bool,
    /// A source language was set (`--language` is not `auto`).
    pub(crate) language: bool,
    /// `--hotwords` was given.
    pub(crate) hotwords: bool,
    /// Output format is timed (`--format` is not `txt`).
    pub(crate) timed_output: bool,
    /// Another decoding or range option differs from its default.
    pub(crate) other_options: bool,
}

/// Outcome of the GPU selection decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Choice {
    /// Run on the graphics card.
    Card,
    /// Run on the CPU; `Some` holds a one-line notice for stderr.
    Cpu(Option<String>),
    /// Refuse to run with this error text.
    Refuse(String),
}

/// Choose whether `transcribe` runs on the graphics card, on the CPU, or refuses.
pub(crate) fn choose(f: &Facts) -> Choice {
    match (f.gpu, f.no_gpu) {
        (true, true) => Choice::Refuse("cannot use --gpu and --no-gpu together".into()),
        (false, true) => Choice::Cpu(None),
        (true, false) => strict(f),
        (false, false) => default(f),
    }
}

fn strict(f: &Facts) -> Choice {
    let err = if !f.built {
        "GPU requested but whisper-apr was not compiled with the 'realizar-gpu' feature"
    } else if !f.device {
        "GPU requested but no CUDA device is available"
    } else if f.model == Model::Moonshine {
        "GPU requested but Moonshine is CPU-only: the card path needs a Whisper model"
    } else {
        return gpu_fit_refusal(f.need_bytes, f.free_bytes).map_or(Choice::Card, Choice::Refuse);
    };
    Choice::Refuse(err.into())
}

fn default(f: &Facts) -> Choice {
    if !f.built {
        return Choice::Cpu(None);
    }
    [
        (!f.device, NO_DEV),
        (f.model == Model::Moonshine, MOON),
        (f.model == Model::OtherWhisper, MODEL),
        (!f.unified, DISCRETE),
        (!f.greedy, OPT),
        (f.translate, OPT),
        (f.prompt, OPT),
        (f.profile, OPT),
        (f.language, OPT),
        (f.hotwords, OPT),
        (f.timed_output, OPT),
        (f.other_options, OPT),
    ]
    .into_iter()
    .find_map(|(hit, msg)| hit.then(|| String::from(msg)))
    .or_else(|| {
        let free = gpu_fit_refusal(f.need_bytes, f.free_bytes).and(f.free_bytes)?;
        let (n, a) = (f.need_bytes as f64 / 1e9, free as f64 / 1e9);
        Some(format!(
            "using the CPU: GPU upload needs about {n:.1} GB free, only {a:.1} GB is available"
        ))
    })
    .map_or(Choice::Card, |msg| Choice::Cpu(Some(msg)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOW: Option<u64> = Some(3_900_000_000);

    fn at(gpu: bool, edit: impl FnOnce(&mut Facts)) -> Choice {
        let mut f = Facts {
            gpu,
            built: true,
            device: true,
            unified: true,
            need_bytes: 6_500_000_000,
            free_bytes: Some(8_000_000_000),
            model: Model::Tiny,
            greedy: true,
            ..Facts::default()
        };
        edit(&mut f);
        choose(&f)
    }

    #[test]
    fn gpu_choice_table() {
        let cpu = |s: &str| Choice::Cpu(Some(s.into()));
        let no_dev = Choice::Refuse("GPU requested but no CUDA device is available".into());
        let fit = gpu_fit_refusal(6_500_000_000, LOW).map(Choice::Refuse);
        let pair = |e: fn(&mut Facts), d, g| assert_eq!((at(false, e), at(true, e)), (d, g));
        let soft = |e: fn(&mut Facts), d| pair(e, d, Choice::Card);
        let refuse_has = |e: fn(&mut Facts), parts: &[&str]| {
            let g = at(true, e);
            let ok = matches!(&g, Choice::Refuse(m) if parts.iter().all(|&p| m.contains(p)));
            assert!(ok, "{g:?}");
        };
        pair(|_| {}, Choice::Card, Choice::Card);
        assert_eq!(at(false, |f| f.no_gpu = true), Choice::Cpu(None));
        refuse_has(|f| f.no_gpu = true, &["--gpu", "--no-gpu"]);
        assert_eq!(at(false, |f| f.built = false), Choice::Cpu(None));
        refuse_has(|f| f.built = false, &["GPU", "realizar-gpu"]);
        pair(|f| f.device = false, cpu(NO_DEV), no_dev);
        assert_eq!(at(false, |f| f.model = Model::Moonshine), cpu(MOON));
        refuse_has(|f| f.model = Model::Moonshine, &["Moonshine", "Whisper"]);
        assert_eq!(Some(at(true, |f| f.free_bytes = LOW)), fit);
        assert_eq!(at(false, |f| f.model = Model::Turbo), Choice::Card);
        soft(|f| f.free_bytes = None, Choice::Card);
        soft(|f| f.model = Model::OtherWhisper, cpu(MODEL));
        soft(|f| f.unified = false, cpu(DISCRETE));
        soft(|f| f.greedy = false, cpu(OPT));
        soft(|f| f.translate = true, cpu(OPT));
        soft(|f| f.prompt = true, cpu(OPT));
        soft(|f| f.profile = true, cpu(OPT));
        soft(|f| f.language = true, cpu(OPT));
        soft(|f| f.hotwords = true, cpu(OPT));
        soft(|f| f.timed_output = true, cpu(OPT));
        soft(|f| f.other_options = true, cpu(OPT));
        let oom = at(false, |f| f.free_bytes = LOW);
        let ok = matches!(&oom, Choice::Cpu(Some(m)) if !m.contains('\n')
            && !m.contains("Run without --gpu")
            && ["using the CPU", "6.5 GB", "3.9 GB"].iter().all(|&p| m.contains(p)));
        assert!(ok, "{oom:?}");
    }

    #[test]
    fn first_reason_wins() {
        let c = |e: fn(&mut Facts), s: &str| assert_eq!(at(false, e), Choice::Cpu(Some(s.into())));
        let r = at(false, |f| (f.built, f.device) = (false, false));
        assert_eq!(r, Choice::Cpu(None));
        c(|f| (f.device, f.model) = (false, Model::Moonshine), NO_DEV);
        c(|f| (f.model, f.unified) = (Model::Moonshine, false), MOON);
        c(|f| (f.model, f.unified) = (Model::default(), false), MODEL);
        c(|f| (f.unified, f.prompt) = (false, true), DISCRETE);
        c(|f| (f.prompt, f.free_bytes) = (true, LOW), OPT);
    }

    #[test]
    fn default_facts_never_pick_card() {
        assert_eq!(choose(&Facts::default()), Choice::Cpu(None));
        let with_gpu = Facts {
            gpu: true,
            ..Facts::default()
        };
        assert_ne!(choose(&with_gpu), Choice::Card);
    }
}
