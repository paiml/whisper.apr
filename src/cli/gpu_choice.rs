//! Decide whether `transcribe` runs on the graphics card or the CPU.

#![cfg_attr(not(any(test, feature = "realizar-gpu")), allow(dead_code))]

use super::gpu_fit::gpu_fit_refusal;

const NO_DEV: &str = "using the CPU: no CUDA device";
const NO_MEM: &str = "using the CPU: free memory is not known";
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

/// Measured peak process memory in bytes, checked against post-load `MemAvailable` (conservative).
const fn peak_bytes(model: Model) -> u64 {
    match model {
        Model::Tiny => 800_000_000,
        Model::Turbo => 14_100_000_000,
        Model::OtherWhisper | Model::Moonshine => u64::MAX,
    }
}

/// Graphics card and host-memory facts, queried only when earlier checks allow the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct CardFacts {
    /// A CUDA device answers.
    pub(crate) device: bool,
    /// The device shares memory with the host.
    pub(crate) unified: bool,
    /// `MemAvailable` read after model load (conservative: part of peak is already held).
    pub(crate) free_bytes: Option<u64>,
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
    /// Bytes the GPU upload needs.
    pub(crate) need_bytes: u64,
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
pub(crate) fn choose(f: &Facts, card: impl FnOnce() -> CardFacts) -> Choice {
    match (f.gpu, f.no_gpu) {
        (true, true) => Choice::Refuse("cannot use --gpu and --no-gpu together".into()),
        (false, true) => Choice::Cpu(None),
        (true, false) => strict(f, card),
        (false, false) => default(f, card),
    }
}

fn strict(f: &Facts, card: impl FnOnce() -> CardFacts) -> Choice {
    let err = if !f.built {
        "GPU requested but whisper-apr was not compiled with the 'realizar-gpu' feature"
    } else if f.model == Model::Moonshine {
        "GPU requested but Moonshine is CPU-only: the card path needs a Whisper model"
    } else {
        let c = card();
        if c.device {
            let r = gpu_fit_refusal(f.need_bytes, c.free_bytes);
            return r.map_or(Choice::Card, Choice::Refuse);
        }
        "GPU requested but no CUDA device is available"
    };
    Choice::Refuse(err.into())
}

fn default(f: &Facts, card: impl FnOnce() -> CardFacts) -> Choice {
    if !f.built {
        return Choice::Cpu(None);
    }
    [
        (f.model == Model::Moonshine, MOON),
        (f.model == Model::OtherWhisper, MODEL),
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
    .or_else(|| default_card(f.model, card()))
    .map_or(Choice::Card, |msg| Choice::Cpu(Some(msg)))
}

fn default_card(model: Model, c: CardFacts) -> Option<String> {
    [
        (!c.device, NO_DEV),
        (!c.unified, DISCRETE),
        (c.free_bytes.is_none(), NO_MEM),
    ]
    .into_iter()
    .find_map(|(hit, msg)| hit.then(|| String::from(msg)))
    .or_else(|| {
        let need = peak_bytes(model);
        let free = c.free_bytes.filter(|&free| free < need)?;
        let (n, a) = (need as f64 / 1e9, free as f64 / 1e9);
        Some(format!(
            "using the CPU: the run needs about {n:.1} GB of memory, only {a:.1} GB is available"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOW: Option<u64> = Some(3_900_000_000);

    fn base(gpu: bool) -> Facts {
        Facts {
            gpu,
            built: true,
            need_bytes: 6_500_000_000,
            model: Model::Tiny,
            greedy: true,
            ..Facts::default()
        }
    }

    fn at_both(gpu: bool, edit: impl FnOnce(&mut Facts, &mut CardFacts)) -> Choice {
        let mut f = base(gpu);
        let mut c = CardFacts {
            device: true,
            unified: true,
            free_bytes: Some(16_000_000_000),
        };
        edit(&mut f, &mut c);
        choose(&f, || c)
    }

    #[test]
    fn gpu_choice_table() {
        let cpu = |s: &str| Choice::Cpu(Some(s.into()));
        let no_dev = Choice::Refuse("GPU requested but no CUDA device is available".into());
        let fit = gpu_fit_refusal(6_500_000_000, LOW).map(Choice::Refuse);
        let at = |g, e: fn(&mut Facts)| at_both(g, |f, _| e(f));
        let ac = |g, e: fn(&mut CardFacts)| at_both(g, |_, c| e(c));
        let pair = |e: fn(&mut Facts), d, g| assert_eq!((at(false, e), at(true, e)), (d, g));
        let soft = |e: fn(&mut Facts), d| pair(e, d, Choice::Card);
        let card = |e: fn(&mut CardFacts), d, g| assert_eq!((ac(false, e), ac(true, e)), (d, g));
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
        card(|c| c.device = false, cpu(NO_DEV), no_dev);
        assert_eq!(at(false, |f| f.model = Model::Moonshine), cpu(MOON));
        refuse_has(|f| f.model = Model::Moonshine, &["Moonshine", "Whisper"]);
        assert_eq!(Some(ac(true, |c| c.free_bytes = LOW)), fit);
        assert_eq!(at(false, |f| f.model = Model::Turbo), Choice::Card);
        card(|c| c.free_bytes = None, cpu(NO_MEM), Choice::Card);
        soft(|f| f.model = Model::OtherWhisper, cpu(MODEL));
        card(|c| c.unified = false, cpu(DISCRETE), Choice::Card);
        soft(|f| f.greedy = false, cpu(OPT));
        soft(|f| f.translate = true, cpu(OPT));
        soft(|f| f.prompt = true, cpu(OPT));
        soft(|f| f.profile = true, cpu(OPT));
        soft(|f| f.language = true, cpu(OPT));
        soft(|f| f.hotwords = true, cpu(OPT));
        soft(|f| f.timed_output = true, cpu(OPT));
        soft(|f| f.other_options = true, cpu(OPT));
        let oom = at_both(false, |f, c| (f.model, c.free_bytes) = (Model::Turbo, LOW));
        let ok = matches!(&oom, Choice::Cpu(Some(m)) if !m.contains('\n')
            && !m.contains("Run without --gpu")
            && ["using the CPU", "14.1 GB", "3.9 GB"].iter().all(|&p| m.contains(p)));
        assert!(ok, "{oom:?}");
        let want = "using the CPU: the run needs about 0.8 GB of memory, only 0.5 GB is available";
        assert_eq!(ac(false, |c| c.free_bytes = Some(500_000_000)), cpu(want));
    }

    #[test]
    fn first_reason_wins() {
        let c = |e: fn(&mut Facts, &mut CardFacts), s: &str| {
            assert_eq!(at_both(false, e), Choice::Cpu(Some(s.into())));
        };
        let r = at_both(false, |f, c| (f.built, c.device) = (false, false));
        assert_eq!(r, Choice::Cpu(None));
        c(|f, _| (f.model, f.prompt) = (Model::Moonshine, true), MOON);
        c(|f, _| (f.model, f.prompt) = (Model::default(), true), MODEL);
        c(|f, c| (f.prompt, c.device) = (true, false), OPT);
        c(|_, c| (c.device, c.unified) = (false, false), NO_DEV);
        c(|_, c| (c.unified, c.free_bytes) = (false, None), DISCRETE);
    }

    #[test]
    fn default_facts_never_pick_card() {
        assert_eq!(
            choose(&Facts::default(), CardFacts::default),
            Choice::Cpu(None)
        );
        let with_gpu = Facts {
            gpu: true,
            ..Facts::default()
        };
        assert_ne!(choose(&with_gpu, CardFacts::default), Choice::Card);
        assert_ne!(choose(&base(false), CardFacts::default), Choice::Card);
    }

    #[test]
    fn card_is_asked_only_when_needed() {
        let asked = |gpu, edit: fn(&mut Facts)| {
            let (mut f, hit) = (base(gpu), std::cell::Cell::new(false));
            edit(&mut f);
            let _ = choose(&f, || (hit.set(true), CardFacts::default()).1);
            hit.get()
        };
        assert!(!asked(true, |f| f.no_gpu = true) && !asked(false, |f| f.no_gpu = true));
        assert!(!asked(false, |f| f.built = false) && !asked(true, |f| f.built = false));
        assert!(!asked(false, |f| f.model = Model::Moonshine));
        assert!(!asked(true, |f| f.model = Model::Moonshine));
        assert!(!asked(false, |f| f.model = Model::OtherWhisper));
        assert!(!asked(false, |f| f.prompt = true));
        assert!(asked(false, |_| {}) && asked(true, |_| {}));
    }
}
