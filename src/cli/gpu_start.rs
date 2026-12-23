//! Start the graphics card before decoding, with fallback to CPU on the default path.

use std::fmt;

/// Result of starting the graphics card before decoding.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Started<G, C> {
    /// Upload and warm-up succeeded; decode on this card.
    Card(G),
    /// Start failed on the default path; emit the notice and decode on the reloaded CPU model.
    Cpu(C, String),
}

/// Upload and warm up the card before decoding. On failure: with `strict` (`--gpu`) return the
/// error without reloading; otherwise drop any card, reload the CPU model, and return `Cpu`.
pub(crate) fn start_card<C, G, E: fmt::Display>(
    model: C,
    strict: bool,
    upload: impl FnOnce(C) -> Result<G, E>,
    warmup: impl FnOnce(&mut G) -> Result<(), E>,
    reload: impl FnOnce() -> Result<C, E>,
) -> Result<Started<G, C>, E> {
    match upload(model).and_then(|mut card| warmup(&mut card).map(|()| card)) {
        Ok(card) => Ok(Started::Card(card)),
        Err(err) if strict => Err(err),
        Err(err) => Ok(Started::Cpu(
            reload()?,
            format!("using the CPU: the GPU failed to start: {err}"),
        )),
    }
}

/// Decode on the started card, or emit the fallback notice and decode on the reloaded CPU model.
/// A card decode error is returned directly and never falls back.
pub(crate) fn decode_started<C, G, I, T, E>(
    started: Started<G, C>,
    input: I,
    on_notice: impl FnOnce(&str),
    on_card: impl FnOnce(G, I) -> Result<T, E>,
    on_cpu: impl FnOnce(C, I) -> Result<T, E>,
) -> Result<T, E> {
    match started {
        Started::Card(card) => on_card(card, input),
        Started::Cpu(model, notice) => {
            on_notice(&notice);
            on_cpu(model, input)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_started, start_card, Started};
    use crate::{TranscribeOptions, TranscriptionResult, WhisperApr, WhisperError};
    use std::cell::Cell;

    #[derive(Debug, PartialEq, Eq)]
    struct Cpu(&'static str);
    #[derive(Debug, PartialEq, Eq)]
    struct Card;

    type Step = Result<(), &'static str>;
    type Out = (Result<Started<Card, Cpu>, &'static str>, usize, usize);

    fn run(strict: bool, up: Step, warm: Step, rel: Step) -> Out {
        let [w, r] = [0; 2].map(Cell::new);
        let up_fn = |_| up.map(|()| Card);
        let warm_fn = |_: &mut Card| (w.set(w.get() + 1), warm).1;
        let rel_fn = || (r.set(r.get() + 1), rel.map(|()| Cpu("reloaded"))).1;
        let out = start_card(Cpu("init"), strict, up_fn, warm_fn, rel_fn);
        (out, w.get(), r.get())
    }

    #[test]
    fn start_and_fallback_paths() {
        let notice = |r| format!("using the CPU: the GPU failed to start: {r}");
        let cpu = |r| Ok(Started::Cpu(Cpu("reloaded"), notice(r)));
        let (ok, up_e, wm_e, io) = (Ok(()), Err("no ctx"), Err("ptx"), Err("io"));
        assert_eq!(run(false, up_e, ok, ok), (cpu("no ctx"), 0, 1));
        assert_eq!(run(true, up_e, ok, ok), (Err("no ctx"), 0, 0));
        assert_eq!(run(false, ok, wm_e, ok), (cpu("ptx"), 1, 1));
        assert_eq!(run(true, ok, wm_e, ok), (Err("ptx"), 1, 0));
        assert_eq!(run(false, up_e, ok, io), (Err("io"), 0, 1));
        assert_eq!(run(false, ok, wm_e, io), (Err("io"), 1, 1));
        assert_eq!(run(false, ok, ok, ok), (Ok(Started::Card(Card)), 1, 0));
        assert_eq!(run(true, ok, ok, ok), (Ok(Started::Card(Card)), 1, 0));
        let mut seen = String::new();
        let out = run(false, up_e, ok, ok).0.and_then(|s| {
            let on_n = |n: &str| seen.push_str(n);
            decode_started(s, "in", on_n, |_, _| Err("card"), |m, i| Ok((m.0, i)))
        });
        assert_eq!((out, seen), (Ok(("reloaded", "in")), notice("no ctx")));
    }

    #[test]
    fn first_window_failure_never_reloads_or_yields_transcript() {
        let audio = vec![0.0_f32; 35 * 16_000];
        let err = |s: &str| WhisperError::Inference(s.into());
        for (strict, secs) in [(false, 1), (false, 35), (true, 1), (true, 35)] {
            let [rel, not, cpu, win] = [0; 4].map(Cell::new);
            let rel_fn = || (rel.set(rel.get() + 1), Ok(Cpu("reloaded"))).1;
            let s = start_card(Cpu("init"), strict, |_| Ok(Card), |_| Ok(()), rel_fn);
            let on_card = |_, opts: TranscribeOptions| {
                WhisperApr::transcribe_windows(&audio[..secs * 16_000], &opts, |_, _| {
                    win.set(win.get() + 1);
                    Err::<TranscriptionResult, _>(err("win0"))
                })
            };
            let on_cpu = |_, _| (cpu.set(cpu.get() + 1), Err(err("cpu"))).1;
            let res = s.and_then(|st| {
                let opts = TranscribeOptions::default();
                decode_started(st, opts, |_| not.set(not.get() + 1), on_card, on_cpu)
            });
            let ok = matches!(&res, Err(WhisperError::Inference(m)) if m == "win0");
            assert!(ok, "strict={strict}, secs={secs}: {res:?}");
            assert_eq!([&rel, &not, &cpu, &win].map(Cell::get), [0, 0, 0, 1]);
        }
    }
}
