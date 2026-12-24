# WAPR-WASM-001 — the browser mode, rebuilt from zero on aprender's test and present crates

- Status: PROPOSED v0.2, for review · 2026-12-24 · owner: Noah Gift
- Parent: #92 (the browser gets the same answer). Related: #215 (live profile in the browser), #223 (streaming), `WAPR-2X-001`.
- Drop at `docs/specifications/WAPR-WASM-001-wasm-from-zero.md`. Run: `Implement docs/specifications/WAPR-WASM-001-wasm-from-zero.md`
- Read at: whisper.apr `c40e7e9` (0.3.3) and aprender `844f1db0` (0.83.0), both on 2026-12-24.
- Marks: `[V]` read at the source named · `[C]` computed here · `[O]` owner's decision · `[X]` third party, never a claim · `[A]` estimate · `[U]` not measured; the row that measures it is named.

---

## ELI5

**Goal.** A new browser mode with four jobs: transcribe a dropped file, caption the microphone live, check a booth take against its script, and run a public demo page. Tiny and base models, on WASM SIMD. Every line covered. One browser test for every call the page can make. No hand-written JavaScript.

**The answer.** Delete the old mode first `[O]`. Then build a new crate in three layers, so that almost every line runs on a native build where coverage can see it.

**Why from zero.** The old mode was never checked against the native text (#92). Its streaming returns no text (#223). Its tests ride on an old crate and a checked-in Playwright tree. And llvm-cov cannot see a wasm32 build, so its coverage was never measured.

**How 100% becomes possible.**

- **Engine.** The same library the native build uses. No browser code in it. Its text must equal the native text.
- **App core.** Pure Rust: a state, messages, one update function, and a view built from `aprender-present` widgets. It runs natively, so llvm-cov counts every line.
- **Shell.** Generated only. Each exported call is a one-line forwarder into the core, and each has one browser test run by `probador`.

**First step.** One deletion and two measurements: remove the old mode, prove the aprender crates can be used from this repo, and build an empty shell to set the size and speed bars.

**What stops the line.** Browser text that differs from native · a job that needs hand-written JavaScript · an aprender crate this repo cannot depend on · a tiny model that cannot keep up with speech · native output changed by the deletion.

**Done when.** Every bar below is met, or a receipt closes the job it belongs to.

| Bar | Today | Target |
|---|---|---|
| Lines of the old mode in `src/wasm` | 9,632 in 28 files `[V]` | 0 |
| Tracked files under `demos/` | 719, of them 558 in `node_modules` `[V]` | 0 in `node_modules`; the two old sites gone |
| Hand-written JavaScript | 0 outside `node_modules` `[V]` | 0 anywhere |
| Line coverage of the browser mode | not measured `[U]` | 100.00% |
| Exported calls with a browser test | not measured `[U]` | N of N, counted by a tool |
| Public WAV and PCM clips where browser text equals native text | not measured `[U]` (#92) | all, for tiny and base |
| Jobs that work | 0 proven | 4 |

---

## §0 Operating assumptions

1. **Decisions of 2026-12-24** `[O]`. All four jobs are in the first release. Tiny and base, WASM SIMD only. `WW-00` deletes the old mode after `whisper.apr 0.4.0` is tagged (milestone due 28 December), as the first pull request after 0.4.0, toward `v0.7.0 — Browser Parity` (moving `demos/test-audio/` clips into existing `test_data/`). `WW-21` decodes WAV and PCM first (compressed formats deferred). 100% means every line plus one browser test per export.
2. **Words.** An *export* is a function the page can call. The *shell* is everything that only exists on wasm32. The *core* is everything else in the new crate.
3. **No WebGPU, no threads, in this release.** Threads need two response headers that a host may not send. WebGPU makes headless tests harder. Both are later specs.
4. **Tools.** `aprender-present-*` for the page, `aprender-test-*` for the tests: the `probador` CLI and the generator in `aprender-test-js-gen`. No Node, no Playwright, no `node_modules`.
5. **Nothing was benchmarked for this spec.** Sizes come from the repo. Everything else is computed and marked.
6. **Guide coverage.** The project guide holds nothing on this mode. This spec is grounded in HEAD and the open tickets.
7. **Audio and text never leave the tab.** A profile of `WAPR-2X-001` is read from the user's machine and stays there.
8. **Native is not touched.** The deletion and the new crate change no native output.

---

## §1 Ground truth (frozen 2026-12-24; W0 re-derives it)

### 1.1 What exists

| # | Fact `[V]` | Source |
|---|---|---|
| G1 | The old mode is 28 files and 9,632 lines in `src/wasm`, behind the `wasm` and `wasm-threads` features of the one crate | `git ls-files src/wasm`; `Cargo.toml` |
| G2 | `demos/` tracks 719 files: 558 in `node_modules`, 45 in the two sites, 31 in tests | `git ls-files demos` |
| G3 | The browser tests depend on `jugar-probar` 1.0 from crates.io, not on `aprender-test` | `Cargo.toml` |
| G4 | No receipt has a browser leg. Browser text against native text is unmeasured | #92 |
| G5 | Streaming sessions return no text or lose audio, in the browser and natively. The shared code is `src/audio/streaming.rs`, which stays | #223 |
| G6 | llvm-cov makes no coverage data for wasm32 | `CLAUDE.md` |
| G7 | The site interactive.paiml.com has no Cargo dependency that names whisper. Deleting the old mode breaks nothing there | its `Cargo.toml` files, read 2026-12-24 |
| G8 | A macOS app is built from the old mode by `scripts/build-macos.sh`. It breaks with the deletion | that script |
| G9 | An older deploy spec is marked ACTIVE. It asks for a payload under 40 MB and peak memory under 200 MB | `docs/specifications/deploy-interactive-paiml-tiniest-model.md` |
| G10 | aprender 0.83.0 holds `aprender-present-core`, `-layout`, `-widgets`, `-lib`, `-test`, and `aprender-test`, `-lib`, `-cli` (`probador`), `-js-gen`. Whether this repo can depend on them from crates.io is `[U]`; WW-01 | aprender `crates/` |
| G11 | The repo already forbids Node servers and asks for `probador` | `CLAUDE.md` |

### 1.2 What the models cost `[C]`

| Model | Weights | As 8-bit | As f16 | Arithmetic to keep up with speech |
|---|---|---|---|---|
| tiny | 37.1 M | 37 MB | 74 MB | 1.5 to 1.6 GFLOP/s |
| base | 71.7 M | 72 MB | 143 MB | 3.5 to 3.7 GFLOP/s |

- Sizes follow the layer counts in `CLAUDE.md`; biases and norms are left out.
- One 30 s window of tiny costs 4.5 to 4.8 × 10¹⁰ FLOPs, at 71 to 110 tokens a window.
- **The kill line for live captions.** If the reference browser cannot sustain 1.6 GFLOP/s on tiny, live captions cannot keep up on SIMD alone. WW-02 measures it.
- Tiny at 8 bits is 37 MB. With G9's 40 MB payload that leaves 3 MB for everything else.

### 1.3 Five whys, for a browser mode nobody could trust

1. Why was the text never compared? No harness ran the wasm32 build on the clips (#92).
2. Why not? The browser tests lived in a second world: Node, Playwright and an old test crate.
3. Why did coverage not catch it? llvm-cov cannot see wasm32, and the mode's logic sat behind `wasm-bindgen` where a native test could not reach it.
4. Why was the logic there? One crate, one feature flag: page logic and browser glue grew in the same files.
5. Why does a rewrite fix that? A separate crate can forbid browser types in its core. Then the core is plain Rust, and plain Rust can be covered.

### 1.4 The three layers

| Layer | Holds | May use | Proved by |
|---|---|---|---|
| Engine | mel, encoder, decoder, windows, word rules, scoring | the `whisper-apr` library, no browser types | same text as native on every public WAV and PCM clip |
| Core | state, messages, update, view, audio decode, caption cues, the booth check | the engine, `aprender-present` types, no `web-sys`, no `js-sys` | 100.00% of lines on a native build |
| Shell | exports, events in, drawing out, the microphone feed | `wasm-bindgen` and generated code only | one `probador` browser test per export |

The core's compile rule is the poka-yoke: it does not build if it names a browser type.

---

## §2 Invariants (each has a falsifier in §9)

| # | Invariant |
|---|---|
| **I-1** | **Publishing: clean-room CI on the tag is the hard gate, named first.** No row publishes a crate or a model |
| **I-2** | **Same text.** On every public WAV and PCM clip, for tiny and base, greedy, the browser text equals the native text. A difference reports the first step that diverges |
| **I-3** | **Every line.** `cargo llvm-cov --fail-under-lines 100` passes on the new crate, native build. No line is excluded by a comment or a config |
| **I-4** | **Every export.** A tool lists the exports from the built bindings and the exports the browser tests call. The two lists are equal |
| **I-5** | **The shell is thin.** An export is one forwarding call. A shell function with a branch is refused |
| **I-6** | **No hand-written JavaScript.** No `.js` or `.ts` is authored. No inline handler, no `javascript:` URL. Generated files are listed with their hashes |
| **I-7** | **No Node.** No `node_modules`, no `package.json`, no Playwright. `probador` serves and tests |
| **I-8** | **Nothing leaves the tab.** The network log of every test holds static files and the model only. No request carries audio, text or a profile |
| **I-9** | **Bars live in the tree.** Size, memory and speed thresholds are in a contract file, never in prose (#92 R3) |
| **I-10** | **Native is unchanged.** Native transcripts on the public set are bit-equal before and after every row here |
| **I-11** | **The old mode is gone.** No file, feature, dependency or doc line of it remains, and no file here imports from it |
| **I-12** | **SIMD only.** No WebGPU and no thread code is compiled into the first release |
| **I-13** | **Time adds up.** The page reports download, compile, load, mel, encoder and decoder, covering at least 95% of the wall. This is #215's row, not a second profiler |

---

## §3 Rows (one ticket per session; the selector takes the first row whose "done when" fails at `origin/main`)

K̂ is in minutes `[A]`.

**W0 — Cut and measure.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **WW-00** | **Delete the old mode** `[O]`. Starts after `whisper.apr 0.4.0` is tagged (milestone due 28 December), as the first pull request after 0.4.0, toward `v0.7.0 — Browser Parity`. First move `demos/test-audio/` clips into existing `test_data/`; then delete `src/wasm`, the two sites and `node_modules` under `demos/`, the `wasm` and `wasm-threads` features, `jugar-probar`, `scripts/build-macos.sh`, and every Makefile, CI, `CLAUDE.md` and README line that names them. Move the old browser specs to `docs/specifications/archive/`. One PR per tree | a search for each old path finds nothing. Native tests pass. Native transcripts are bit-equal (I-10). The README says the browser mode is being rebuilt | 120 |
| **WW-01** | **Can this repo use the crates?** In a scratch crate, depend on the `aprender-present-*` and `aprender-test-*` crates of G10 from crates.io, for wasm32 and native | both targets build, versions are pinned. If a crate is not published: STOP `not-published` | 60 |
| **WW-02** | **Set the bars.** Build an empty shell with the engine and tiny. Record `.wasm` size, payload, peak memory, load time, and times real time for tiny and base in the reference browser | the thresholds are in a contract file (I-9). Live captions read OPEN or CLOSED against §1.2 | 90 |

**W1 — The engine in the browser.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **WW-10** | **A new crate.** `whisper-apr-web`, with a core that cannot name a browser type (§1.4) and a shell of exports | the compile rule rejects a planted `web-sys` import in the core | 180 |
| **WW-11** | **Same text.** `probador` runs the wasm32 build headless on every public WAV and PCM clip, tiny and base | I-2 holds. This is #92 R1 and R2 | 120 |

**W2 — The core, at 100% on a native build.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **WW-20** | **State and view.** Idle, loading, ready, working, done, failed. One update function. The view is `aprender-present` widgets | I-3 holds. No message sequence panics (property test). Every state is reached by a test | 180 |
| **WW-21** | **Audio in, by our own decoder.** Decode WAV and PCM files in Rust (not with the browser's decoder) so the samples equal the native ones; compressed formats (MP3/M4A/FLAC) are deferred unless a job requires them (`aprender-core::audio::codec` is currently a stub, `aprender#133`; whisper.apr itself decodes these formats through `symphonia`, feature-gated, `src/audio/decode.rs`) | samples are equal to the native decode on every public WAV and PCM clip | 120 |
| **WW-22** | **The microphone feed.** The browser needs a small script on its audio thread. It is generated by `aprender-test-js-gen`, never written by hand | the generated file is listed with its hash (I-6). A planted hand edit fails the build | 180 |

**W3 — The four jobs.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **WW-30** | **Drop a file.** Text, SRT and VTT out | the three outputs equal the native CLI's for the same file and model | 120 |
| **WW-31** | **Booth check.** A take and its script in; word errors and the missed words out, by the scoreboard's rules. The author's profile is read from his machine | the numbers equal `whisper-apr score` for the same take. I-8 holds | 120 |
| **WW-32** | **Live captions.** Needs #223 repaired in `src/audio/streaming.rs`. Feed the microphone in steps | the live text of a recorded clip equals its offline text, and the lag stays under the bar set in WW-02 | 240 |
| **WW-33** | **The public page.** Ships through the site's own repo and maintainers, as a verified bundle. The site's page budget decides how the model is fetched | the page transcribes a public clip with tiny, and the site's own gates pass | 120 |

**W4 — Gates that stay.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **WW-40** | **Wire the gates.** Coverage, export list, zero JavaScript, no Node, same text, network log, bars | each gate is seen RED on its plant of §9, then GREEN, in CI | 120 |

---

## §4 How to measure

- **Reference browser.** Headless Chrome on the host that runs `probador` in CI (D-1). Its name and version go in every receipt.
- **Public clips.** The clips in `demos/test-audio/` move into existing `test_data/` during WW-00, and the 40 LibriSpeech recordings of #224 are added.
- **Coverage.** Native build of `whisper-apr-web` only. The shell is excluded by the target, not by a comment: it does not exist on a native build.
- **Export list.** Read from the generated bindings, not typed by hand.
- **Each row.** `pmat query` the seam. Write the falsifier and see it RED. Make the smallest change. Feature branch, PR.
- **Tickets.** The maintainer opens them under #92. #215 and #223 keep their own tickets. Workers file findings, never issues.

---

## §5 Definitions of done

| Phase | Done when |
|---|---|
| W0 | the old mode is gone, the crates are usable, the bars are in the tree |
| W1 | browser text equals native text on every public WAV and PCM clip |
| W2 | 100.00% of lines; N of N exports |
| W3 | 4 jobs work, or a receipt closes one |
| W4 | 7 gates run on every PR |

---

## §6 Budget and where the work runs

- K̂ **1,770** = W0 270 + W1 300 + W2 480 + W3 600 + W4 120. K **1,947** (1.1 × K̂). Andon at **1,558** (0.8 × K). All `[A]`.
- Per row: K = ⌈1.1 · K̂⌉, andon at 0.8 · K. At andon: WIP commit, draft PR, `PARTIAL(andon)`, list what is left.
- Where the work runs `[O]`: pure Rust `whisper-apr-web` core/engine code runs in the automated build and test (as aprender's BEAT-2X-001 §6 states it); `WW-00` clip moves, browser audio test runs, and reviews of audio-touching changes run on the maintainers' own machines, returning numbers only.

---

## §7 STOP conditions (stop and report; never work around)

| Stop | When |
|---|---|
| `not-published` | a crate of G10 cannot be used from this repo. Publishing it is the owner's call (I-1) |
| `text-differs` | I-2 fails. No job ships on a browser that writes other words |
| `needs-js` | a job cannot be done without hand-written JavaScript. Stop; do not write it |
| `live-too-slow` | tiny cannot keep up with speech in the reference browser. Live captions close for this release; the other three jobs go on |
| `native-changed` | I-10 fails. Revert the row |
| `too-big` | the payload cannot meet the bar set in WW-02 or the site's page budget. The public page waits; the other jobs go on |
| `needs-owner` | any decision of Appendix A where the default is not wanted |
| always | a waiver, a coverage exclusion, Node, a publish of a crate or model, a force-push, a re-tag, a hand install on a host |

Every stop names the other work that continues.

---

## §8 Final report schema

```
WAPR-WASM-001 | row=<WW-nn> | verdict=<MERGED|STOP(reason)|NOOP> | main=<sha> | PR=<url>
cover:   lines=<pct> exports_tested=<n>/<n> handwritten_js=<n> node_files=<n>
text:    clips=<n> equal=<n> first_divergence=<clip:step|-> models=<tiny,base>
bars:    wasm_gz=<kB> payload=<MB> peak_mem=<MB> load=<ms> tiny_x_rt=<v> base_x_rt=<v> lag=<ms>
safety:  requests_with_audio=<n> native_bit_equal=<yes|no>
jobs:    file=<ok|closed> live=<ok|closed> booth=<ok|closed> page=<ok|closed>
next:    <row id>
```

---

## §9 Falsifiers (each plant is seen RED before the row may merge)

| Invariant | Plant that must go RED | Control that must stay GREEN |
|---|---|---|
| I-2 | a browser build with one decoder constant changed | the unchanged build |
| I-3 | one untested line added to the core | the same line with its test |
| I-4 | a new export with no browser test | the same export, tested |
| I-5 | an `if` inside a shell function | the same logic moved to the core |
| I-6 | a hand-written `.js` file; a hand edit of a generated file | generated files with matching hashes |
| I-7 | a `package.json` | none |
| I-8 | a test page that posts one audio chunk | the same page, no request |
| I-9 | a threshold changed in prose only | the same change in the contract file |
| I-10 | a row that changes one native transcript | bit-equal transcripts |
| I-11 | one old file restored | none |
| I-12 | a `wgpu` import in the new crate | none |
| I-13 | a profile whose stages cover 60% of the wall | one that covers 96% |

**What would prove this spec wrong**

- "Three layers make 100% possible": the shell cannot be kept to one-line forwarders, so real logic stays where llvm-cov cannot see it.
- "No hand-written JavaScript": the generator cannot express the microphone script.
- "Tiny keeps up": the reference browser sustains less than 1.6 GFLOP/s.
- "Delete first costs nothing native": one native transcript changes after WW-00.
- "Same text": tiny or base writes different words on wasm32 than natively, and the cause is arithmetic, not a defect.

---

## Appendix A — owner decisions (the default is what this spec assumes)

| # | Question | Default | What the default costs |
|---|---|---|---|
| D-1 | Which machine and browser set the speed bar? | **Decided 2026-12-24:** Headless Chrome on the CI host that runs `probador` `[O]` | A laptop may be slower; the bar is not a promise for phones |
| D-2 | What replaces the macOS app that WW-00 breaks? | **Decided 2026-12-24:** Nothing, until the new mode ships `[O]`. The release page says so | No desktop download for a while |
| D-3 | How does the public page fetch a 37 MB model inside the site's page budget? | **Decided 2026-12-24:** The site's own repo and maintainers decide `[O]` | The public page may land last |
| D-4 | When do threads and WebGPU come back? | **Decided 2026-12-24:** A later spec, after WW-40 `[O]` | Base stays slow in the browser |

## Appendix B — sources

- Tickets #92, #215, #223, #224 and `CLAUDE.md`, `Cargo.toml` of this repo at `c40e7e9`.
- aprender `crates/` at `844f1db0`.
