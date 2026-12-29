# WAPR-2X-001 — whisper.apr at 2×: speed against whisper.cpp, and half the word errors for each author

- Status: PROPOSED v0.4, for review · 2026-12-28 · owner: Noah Gift
- Parents: #91 (speed, measured against whisper.cpp), #90 (parity), #182 (scoreboard). This spec adds no epic.
- Drop at `docs/specifications/WAPR-2X-001-speed-and-per-author-accuracy.md`. Run: `Implement docs/specifications/WAPR-2X-001-speed-and-per-author-accuracy.md`
- Read at: whisper.apr `c40e7e9` (0.3.3) and aprender `844f1db0`, both on 2026-12-24. Sibling: aprender's `BEAT-2X-001`. This spec borrows its rules.
- Marks: `[V]` read at the source named · `[C]` computed here · `[O]` owner's decision · `[X]` third party, never a claim · `[A]` estimate · `[U]` not measured; the row that measures it is named.

---

## ELI5

**Goal.** Two things. Transcribe at twice whisper.cpp's speed where physics allows it. Halve the word errors on each of the two course authors' recordings, with a profile built from that author's recordings only.

**The answer.** Speed: probably, but we start far behind. Today the card runs the audio encoder and the CPU writes the words. A 79 s recording takes about 79 s. The chip allows 150 to 900 times real time. Accuracy: not by training first. The decode loop invents and drops words today. Fix the loop, then the terms, then the leftovers. Train weights only if errors remain.

**How we win.**

- **Speed.** Write the words on the card. Load the model once. When a draft text is supplied, verify many draft tokens per decoder pass against greedy decoding without changing a single word. Then decode many 30 s windows per read of the decoder.
- **Accuracy.** A ladder, cheapest rung first: the loop, a term list per author, a fix map per author, and last a LoRA adapter per author.

**First step.** Two measurements and no engine code: whisper.cpp at its best on the ARM64 machine with a graphics card, and today's word errors for each author on a sealed set.

**Where we stand.** No clean number exists on either side. Speed was measured on busy hosts. Accuracy was measured on public clips only. No Whisper trainer is merged on aprender's `main` yet. W4 here remains gated behind L0–L2 and takes a trainer's output only as an unmerged `.apr` sidecar adapter if errors remain.

**What stops the line.** whisper.cpp past a kill line · a faster path that writes other words · a base that is already as clean as its truth · a row of one author in the other's set · a profile that hurts a public clip · private audio or text in this repo.

**Done when.** Each cell below has a 2× receipt, or a receipt that closes it.

| Cell | The trick | Against | 2× possible? | Odds `[A]` |
|---|---|---|---|---|
| **S1** Long recording, one window at a time, GB10 | write the words on the card | whisper.cpp | Unknown until W2X-00 | Fair |
| **S2** Long recording, windows batched, GB10 | many windows per read of the decoder | whisper.cpp | Likely | Fair |
| **T1** A take of 60 s or less, load included | load once, stay warm | whisper.cpp | Unknown until W2X-00 | — |
| **A** Word errors, each author | fix the loop, then terms, then fixes | whisper-apr today | Yes, if today's error is 7% or more and the truth is clean | Fair |
| **K** Names and code terms, each author | a term list per author | whisper-apr today | Yes | Good |

## Purpose and terms posture

- An author's audio builds that author's profile and nothing else. A profile changes what the recogniser writes. It never makes speech.
- A script is a label because the author read it aloud. Text written by a second engine is never a training target. It may score unscripted speech only, and that score is labelled `agent` (I-15).
- Training data stays on our hosts. No hosted-model output is a training target.
- Public wording names the rival's version, flags, model file, host and date.

---

## §0 Operating assumptions

1. **2× speed means half the time of whisper.cpp's best mode.** Same host, same audio, same weights, and word errors no worse.
2. **2× accuracy means half the word errors of whisper-apr at the W0 commit,** on the author's sealed set, as an upper bound (I-8).
3. **Words.** *Times real time* is audio seconds over wall seconds; higher is faster. The repo's RTF is its inverse. A *window* is 30 s of audio. A *profile* is one author's term list, prompt, fix map and, later, adapter.
4. **Hosts.** The ARM64 machine with a graphics card (GB10) first, called "the ARM64 machine" below. A second machine with an older card (sm_89) second, as #91 has it. The browser mode is rebuilt from zero under its own spec, `WAPR-WASM-001`.
5. **Model.** large-v3-turbo. Other sizes are out of scope.
6. **Authors.** Two profiles, `author-1` and `author-2`. The private store says who they are (I-14). Solo recordings only, until speaker labels carry voice information (#123).
7. **Nothing was benchmarked for this spec.** Numbers come from the tickets named. Everything else is computed and marked.
8. **Guide coverage.** The project guide holds no speech data. This spec is grounded in HEAD and in the open tickets.
9. **Decisions of 2026-12-24** `[O]`. Speed is measured against whisper.cpp on the same host, parity first. The truth is booth scripts. No person checks by ear; unscripted speech is scored against a second local engine and labelled so. Tuning is terms and fixes first, and LoRA only if needed. No Whisper trainer is merged on aprender's `main` yet. W4 takes a trainer's output only as an unmerged `.apr` sidecar adapter if L0–L2 leave UCB95 > 0.5 and over half of the errors left are class 3 (§1.5). The second author's yes to his profile is on record (D-1). The shared one-pass fix map lives in `whisper.apr` (public crate) and the separate tool (G12) calls it. Read-only `W2X-00` and `W2X-01` may start as soon as the ARM64 machine is free; all W1 and W3 code PRs wait until after `whisper.apr 0.4.0` is tagged (milestone due 28 December).
10. **No Python** (`CLAUDE.md`), beyond the one-shot reference extraction it already allows.

---

## §1 Ground truth (frozen 2026-12-24; W0 re-derives it; never quote as current)

### 1.1 Where we stand

| What | Today `[V]` | Source |
|---|---|---|
| large-v3-turbo, 79 s recording, card, load included | 75 to 81 s: about 1.0 times real time | #228, busy host |
| The same on the CPU | 268 to 284 s: 0.28 times real time | #228 |
| Model load | 24.3 s | #206, busy host |
| A 1.5 s clip on the card | 34 to 35 s | #228 |
| 30 s of speech with `--gpu` | 83.6 s of inference for 71 tokens | #206, busy host |
| whisper.cpp on the same host | not measured | #91 R1 |
| Invented last word, 40 LibriSpeech recordings | 10 of 40; whisper.cpp greedy 4 of 40 | #224 |
| Word errors on either author's recordings | not measured | W2X-04 |

The two `--gpu` numbers do not agree: 51 s for 79 s of speech in #228 once the load is taken off, 83.6 s for 30 s in #206. Both hosts were busy. That spread is the first finding.

### 1.2 The kill line

For speed: **if whisper.cpp already runs at more than half the ceiling, 2× cannot exist.** For accuracy: **if today's error is under twice the truth's own error, 2× cannot be shown.**

| Cell | Ceiling or floor `[C]` | Kill line | Rival or base today | State |
|---|---|---|---|---|
| **S1** · GB10 · one window at a time | 151 to 216 times real time | 75 to 108 | whisper.cpp `[U]` W2X-00 | UNMEASURED |
| **S2** · GB10 · windows batched | 798 to 924 times real time | 399 to 462 | whisper.cpp `[U]` W2X-00 | UNMEASURED |
| **T1** · GB10 · 60 s take, load included | S1's ceiling; the load itself is 6.7 ms at memory speed | half of that | whisper.cpp `[U]` W2X-00 | UNMEASURED |
| **A** · word errors · `author-1`, `author-2` | floor: the truth's own error `[U]` W2X-03 | twice the floor | today `[U]` W2X-04 | UNMEASURED |
| **K** · term errors · `author-1`, `author-2` | the same rule | twice the floor | today `[U]` W2X-04 | UNMEASURED |
| S1, S2, T1 on the second machine | no matmul peak on file `[U]` | — | — | UNMEASURED |

How the ceilings are made:

- **Sizes.** The encoder holds 634.6 M weights and the decoder 171.8 M, from the layer counts in `src/model/mod.rs:227` `[V]`.
- **Encoder.** One window costs 2.27 × 10¹² FLOPs. At the GB10's BF16 peak of 99.8 TFLOPS `[X]` that is 23.2 ms. Reading its f16 weights once adds 5.3 ms at 241.24 GB/s (the figure aprender's contracts use).
- **One token, one stream.** It reads 344 MB of decoder weights and 31 MB of cross-attention cache: 1.55 ms.
- **One token in a large batch.** The weights are shared. The cache is not: 0.131 ms.
- **Tokens per window.** 71 measured (#206), up to 110 for fast speech `[A]`.
- **Not counted:** the mel step, activation moves, sampling. So each ceiling is an upper bound.

We are 100 to 900 times under these ceilings. Parity with whisper.cpp is engineering, not physics.

### 1.3 Five whys, for 79 s of work on a 79 s recording

1. Why so slow on a card? The card runs the encoder. The CPU loop writes the words (#206).
2. Why the CPU? On purpose, since #103. The card's decoder path (`WHISPER_GPU_DECODER_OFFLOAD`) is experimental, and nobody has shown that it writes the same text.
3. Why 24 s to load? `[U]`. W2X-01 splits it. At memory speed 1.61 GB of f16 weights read in 6.7 ms `[C]`.
4. Why did nobody see it? No project host transcribes on the card (#162), and no receipt races whisper.cpp (#91 R1).
5. Why no receipt? The scoreboard cannot run both engines yet (#182, items 3 and 4).

### 1.4 Where word errors come from

| Class | What | Evidence | Rung that removes it |
|---|---|---|---|
| 1. The loop | invented words in silence and at the end; words lost or repeated at window edges; a lost passage; beam search that does not search | #187, #224, #183, #204, #197 | L0 |
| 2. Terms | names and code terms written wrong. `--prompt` and `--hotwords` both fail by code reading | #213 | L1 |
| 3. The rest | words the model mishears in this voice | none yet | L2, then L3 |

The share of each class, per author, is `[U]`. W2X-04 measures it. That share decides how far up the ladder anyone needs to go.

### 1.5 The ladder `[O]`

| Rung | What | Built from | Gate to climb |
|---|---|---|---|
| **L0** | the loop tickets of v0.4.0 and v0.5.0 | nothing from an author | merged, and the 40-recording count is no worse than whisper.cpp's |
| **L1** | a term list and prompt per author, used while decoding | scripts of the author's train split | #213 is fixed and the term cell is scored |
| **L2** | a fix map per author, applied after decoding in one pass | errors on the author's train split | each rule was seen 3 times or more and is right 98% of the time on the dev split `[A]` |
| **L3** | a LoRA adapter per author | audio and scripts of the author's train split | after L2 the upper bound of the ratio is still above 0.5, and over half of the errors left are class 3 |

### 1.6 How many test minutes prove a halving

Minutes of speech needed before the upper 95% bound of the error ratio can fall to 0.5 `[C]`. The model: errors as counts, 150 words a minute, and twice the variance for errors that come in clumps `[A]`.

| Today's word error | True ratio 0.33 | 0.40 | 0.45 |
|---|---|---|---|
| 4% | 14 | 51 | 235 |
| 7% | 8 | 29 | 135 |
| 10% | 5 | 20 | 94 |
| 15% | 4 | 13 | 63 |

About 30 minutes is enough only if today's error is 7% or more and the true ratio is 0.40 or better. W2X-04 measures the base first, then sizes the sealed set from this table.

### 1.7 Facts at HEAD that change the plan

| # | Fact `[V]` | Source |
|---|---|---|
| G1 | `--gpu` runs the encoder on the card and the decoder on the CPU. The program prints that this path may be slower than the CPU | #206 |
| G2 | No project host transcribes on the card. The builds lack the GPU features and the batch script never passes `--gpu` | #162 |
| G3 | `whisper-apr score` counts word errors, split into substituted, lost and invented, and pools a set with a 95% range from resampling whole files. Running the engines, the whisper.cpp leg, timing error and the baseline gate are open | #182 |
| G4 | The ground-truth tests skip themselves where the model is absent, CI included | #91 |
| G5 | Both term aids fail by code reading. Nothing is measured | #213 |
| G6 | No Whisper trainer is merged on aprender's `main` yet. The "domain adapter" here is a term list | `src/vocabulary/adapter/mod.rs` |
| G7 | `transcribe_batch` exists. Whether it batches on the card is `[U]` | `src/core_generated.rs:2708` |
| G8 | Speaker labels carry no voice information | #123 |
| G9 | The repo's rule: no private audio, text, names or ids here | #182 |
| G10 | The whisper.cpp comparator is not pinned in this repo | #91 |
| G11 | `THRESHOLDS.md` sets speed thresholds for tiny, base and small. It has none for large-v3-turbo | `THRESHOLDS.md` |
| G12 | A separate tool already scores a booth take against its script, and applies one correction map in one pass. Whether that map is per author is `[U]` | that tool's own rules and source, not in this repository |

---

## §2 Invariants (each has a falsifier in §9)

| # | Invariant |
|---|---|
| **I-1** | **Publishing: clean-room CI on the tag is the hard gate, named first.** No row publishes a crate, a model or an adapter |
| **I-2** | **Kill line.** No engine row merges while its cell reads CLOSED or UNMEASURED. W2X-10 and W2X-11 are exempt: they pay on their own |
| **I-3** | **Best against best.** whisper.cpp's number is the winner of a recorded sweep (§4), on a build no more than 14 days old |
| **I-4** | **Physics veto.** A rate above a §1.2 ceiling voids the receipt, ours or theirs |
| **I-5** | **Same work.** Same audio hash, the same source weights for both engines, the full audio context, the same word rules |
| **I-6** | **Same answers.** A faster path writes the same text as the CPU decoder on the public set. On an author set its word errors are not worse beyond the range |
| **I-7** | **Fair race.** Runs alternate. The host is idle and the GPU lock is held. CV ≤ 5% |
| **I-8** | **2× means the bound.** Speed: LCB95 of the paired ratio is at least 2.0. Accuracy: UCB95 of new errors over old is at most 0.5, paired by recording, resampling whole recordings with a fixed seed |
| **I-9** | **Time adds up.** Every speed receipt splits the wall into load, mel, encoder, decoder, windows and output, and covers at least 95% of it |
| **I-10** | **Isolation.** A profile is built from its author's train split only. No recording of one author is in the other's manifest. Manifests carry hashes |
| **I-11** | **Sealed truth.** Train, dev and test are split by whole session. The test split is held-out scripted sessions. It is scored by receipt rows alone, each scoring is logged, and there are at most 3 per author per release `[A]` |
| **I-12** | **Do no harm.** With any profile on, word errors on the public set do not rise beyond the range, and terms written that were not said do not rise at all |
| **I-13** | **A profile comes off.** With no profile the output is bit-equal to the base. An adapter is never merged into the base weights |
| **I-14** | **Private stays private.** No private audio, text, names or ids in this repo (G9). A receipt from an author set carries numbers and hashes only |
| **I-15** | **The truth has a kind.** Every score names its truth: `script` or `agent`. A 2× claim stands on `script` truth only. An `agent` score is agreement with a second local engine: reported, never claimed. A score with no kind is refused |
| **I-16** | **No Python. No new release gate** beyond those #91 already plans |
| **I-17** | **Lossless draft verification.** When a draft text is supplied (W2X-14), a draft token is kept only where the decoder's own greedy argmax equals that token; at the first mismatch the decoder emits its own greedy token, decodes normally, and realigns to the draft. Output must equal plain greedy decoding word for word (preserving slips of the tongue). One differing word fails the row |

---

## §3 Rows (one ticket per session; the selector takes the first row whose "done when" fails at `origin/main`)

K̂ is in minutes `[A]`.

**W0 — Measure. No engine code.**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **W2X-00** | **whisper.cpp at its best, on the ARM64 machine.** Pin a commit. Run the sweep of §4 on large-v3-turbo. Time the public long set, and a 60 s clip with load. Count its reads of the decoder per window, to learn whether it batches | one receipt with every config and the winner. S1, S2 and T1 read OPEN or CLOSED | 60 |
| **W2X-01** | **whisper-apr at HEAD, split.** Quiet host. `--gpu` and CPU. Load, mel, encoder, decoder, windows. Run the card's decoder path once and compare its text with the CPU's | the split covers 95%. The two `--gpu` numbers of §1.1 are explained | 90 |
| **W2X-02** | **What each author has.** On the host that mounts the recordings: minutes by kind (scripted solo, unscripted solo, joint). Build train, dev and test manifests by whole session, with hashes | one manifest per author in the private store. The report holds counts only. The `author-2` half waits on D-1 | 120 |
| **W2X-03** | **How clean is the truth?** No person listens `[O]`. Run two engines on the scripted dev split: whisper-apr, and whisper.cpp with large-v3 and beam 5. Count the words where the two agree with each other and not with the script | a floor per author: an estimate of how far speech drifts from its script `[A]` | 60 |
| **W2X-04** | **Today's errors, per author.** whisper-apr at the W0 commit and whisper.cpp's winner, on dev: word errors, term errors, lost and invented words, each with a range. Split the errors by the classes of §1.4. Size the sealed set from §1.6: held-out scripted sessions. For unscripted speech, record agreement with the second engine, labelled `agent` | A and K read OPEN or CLOSED for each author. The class shares are on file | 120 |

**W1 — Speed (S1, S2, T1).**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **W2X-10** | **Write the words on the card.** This is #206. Decide between repairing `WHISPER_GPU_DECODER_OFFLOAD` or using `aprender-serve` decoder kernels after `W2X-01` profiles parity and wall split | #206's own bar: a 276 s recording in under 60 s on the card, load included, with the CPU decoder's text | 240 |
| **W2X-11** | **Load once.** Find the 24 s (W2X-01), then cut it: target `mmap` + pre-packed `.apr` weights first before adding any warm daemon | a 60 s take, load included, takes no longer than whisper.cpp's winner | 120 |
| **W2X-14** | **Script as draft.** Accept any draft text (such as a prepared script read aloud) and verify chunks of draft tokens in one decoder pass instead of one token per pass. Rule (I-17): keep a word only where the model itself would have written it under greedy decoding; at the first difference decode normally, then find the place in the draft again so slips of the tongue stay in the transcript. Works with any draft text; with no draft, output is bit-equal to plain greedy decoding | output equals plain greedy decoding word for word on the public 40-recording set under four drafts: the known text, and the known text with 5%, 10%, and 20% of words changed (zero word differences across all four runs; one difference fails the row), plus measured decoder speedup on the ARM64 machine | 180 |
| **W2X-12** | **Batch the windows.** Cut at silences, decode many windows per step. I-6 decides whether a cut is allowed | the long set runs at twice the W2X-00 winner or better, with the same text as one window at a time | 240 |
| **W2X-13** | **Speed receipt** | LCB95 ≥ 2.0 against whisper.cpp's best mode on the long set, and word errors no worse | 60 |

**W2 — The loop (L0).** No new rows. The work is #183, #204, #187, #224 and #197. This spec only gates on them: all merged, and the 40-recording count no higher than whisper.cpp's.

**W3 — Profiles (L1, L2).**

| Row | Work | Done when | K̂ |
|---|---|---|---|
| **W2X-30** | **One switch.** `--profile <dir>` reads `terms.txt`, `prompt.txt`, `fixes.tsv`, optional `.apr` LoRA sidecar adapter (pinned by `base_model_sha256`, unmerged per I-13; `.safetensors` import deferred), and a manifest: author id, base model hash, train manifest hash | a profile whose base hash differs is refused. With no profile the output is bit-equal to today's | 120 |
| **W2X-31** | **Terms (L1).** Needs the five repairs of #213. The list is mined from the train scripts: identifiers, and words the base wrote wrong 3 times or more | K's ratio on dev, with its range. I-12 holds | 180 |
| **W2X-32** | **Fixes (L2).** One map, one pass, mined from train errors, gated on dev. Pure one-pass TSV parser and applier live in `whisper.apr` (public crate) and the separate tool (G12) calls it; do not start a second | every rule passes the gate of §1.5. I-12 holds | 180 |
| **W2X-33** | **Accuracy receipts.** A and K on each author's sealed set. The swap test and the public set (§9) | UCB95 ≤ 0.5 for each cell and author, or a receipt that closes it | 90 |

**W4 — Held: a LoRA adapter per author (L3).** No budget here until W2X-33 exists and the gate of §1.5 opens for an author. No Whisper trainer is merged on aprender's `main` yet. When W4 opens, in order:

- A trainer checked by our own means: its teacher-forced logits equal the decoder's on the same audio and tokens, and its gradients match finite differences on the tiny model.
- A learning curve on 25, 50 and 100% of the train split. Dev error must fall at each step, or the row stops.
- The adapter is one canonical `.apr` LoRA sidecar file per author inside `--profile <dir>`, pinned to `base_model_sha256` and applied at runtime without merging into base weights (I-13); `.safetensors` import is deferred.

---

## §4 How to measure

**whisper.cpp sweep.** Read the flags from `whisper-cli -h` at the raced commit and record them. Axes: beam size 1 and 5 · best-of · temperature fallback on and off · flash attention · VAD on and off · threads and processors · card on. A shortened audio context is not the same work (I-5).

**Sets.**

- **Public:** the 40 LibriSpeech recordings of #224, and the clips in `demos/test-audio/` (in `test_data/` once `WW-00` has moved them). These are the only sets CI may use.
- **Per author:** train, dev and test, split by whole session. All three are scripted takes. Unscripted speech is a fourth list, scored as `agent` only.
- **Private store (D-2):** `authors/<id>/` holds `manifest.json`, `profile/` and `receipts/`. Audio stays where it is and is named by hash.

**Protocol.**

1. Hold the host's GPU lock. Check the host is idle.
2. Race `whisper-apr` against itself first. It must read 1.00 inside its own interval.
3. Alternate the engines. At least 15 pairs, or 10 with a bootstrap bound.
4. One word-rule set for both engines: the scoreboard's.
5. Record flags, build, model hash, backend really used, load and the time split.

**Each row.** `pmat query` the seam. Write the falsifier and see it RED. Make the smallest change. Commit the receipt. Feature branch, PR.

**Tickets.** The maintainer opens them: W0 and W1 under #91, scoring under #182, W3 under one new parent in v0.8.0. Workers file findings, never issues.

---

## §5 Definitions of done

| Phase | Done when |
|---|---|
| W0 | 0 cells read UNMEASURED on the ARM64 machine |
| W1 | S1, S2 and T1 each have LCB95 ≥ 2.0, or a receipt that closes them |
| W2 | the five loop tickets are merged |
| W3 | A and K have UCB95 ≤ 0.5 for each author, or a receipt that closes them |
| Claim | every receipt is in its store. The race is re-run every 14 days. A claim comes down on the first bound that fails |

---

## §6 Budget and where the work runs

- K̂ **1,860** = W0 450 + W1 840 + W3 570. K **2,046** (1.1 × K̂). Andon at **1,637** (0.8 × K). All `[A]`. W2 is budgeted in its own tickets. W4 has none.
- Per row: K = ⌈1.1 · K̂⌉, andon at 0.8 · K. At andon: WIP commit, draft PR, `PARTIAL(andon)`, list what is left.
- Where the work runs `[O]`: pure Rust engine, profile, and CLI code run in the automated build and test (as BEAT-2X-001 §6 states it); audio measurements (`W0`/`W3`) run on the maintainers' own machines, and reviews of audio-touching changes run separately, returning numbers and hashes only.
- Sequencing `[O]`: read-only `W2X-00` and `W2X-01` measurements may start as soon as the ARM64 machine is free; all W1 and W3 code PRs wait until after `whisper.apr 0.4.0` is tagged (milestone due 28 December).
- No row needs a person's ears `[O]`.

---

## §7 STOP conditions (stop and report; never work around)

| Stop | When |
|---|---|
| `rival-fast` | whisper.cpp's winner is past a kill line. That cell closes. Parity is the headline there |
| `text-differs` | I-6 or I-17 fails. The fast path stays off by default |
| `clean-already` | an author's base error is under twice the floor. A closes for that author; say so |
| `no-consent` | an author withdraws his yes (D-1). His rows stop and his profile is deleted |
| `leak` | a test recording is found in a train or dev manifest. Void the receipts and rebuild the split |
| `harm` | I-12 fails. That rung stays off |
| `private-in-repo` | private audio, text, a name or an id is about to be committed here |
| `needs-owner` | any decision of Appendix A where the default is not wanted |
| always | a waiver, a threshold with no basis, Python, a publish of a crate, model or adapter, a force-push, a re-tag, a hand install on a host |

Every stop names the other work that continues.

---

## §8 Final report schema

```
WAPR-2X-001 | row=<W2X-nn> | verdict=<MERGED|STOP(reason)|NOOP> | main=<sha> | PR=<url>
cell:    <S1|S2|T1|A|K> author=<author-1|author-2|-> ceiling_or_floor=<v> kill=<v> rival_or_base=<v> state=<OPEN|CLOSED|UNMEASURED>
rival:   build=<id> age_days=<n> configs=<n> winner=<flags>
speed:   apr=<x_rt> rival=<x_rt> ratio_med=<v> lcb95=<v> pairs=<n> cv=<v> self_race=<v> backend=<used>
split:   load=<ms> mel=<ms> enc=<ms> dec=<ms> windows=<n> covered=<pct>
errors:  truth=<script|agent> words=<n> wer_base=<v> wer_new=<v> ratio=<v> ucb95=<v> terms_ratio=<v> lost=<n> invented=<n>
safety:  public_wer_delta=<v> unsaid_terms_delta=<n> swap=<own|other> sealed_runs=<n>/3
next:    <row id>
```

---

## §9 Falsifiers (each plant is seen RED before the row may merge)

| Invariant | Plant that must go RED | Control that must stay GREEN |
|---|---|---|
| I-2 | an engine PR whose cell reads UNMEASURED | the same PR with the cell OPEN |
| I-3 | a rival receipt with one config; a build 15 days old | a full sweep on a build 3 days old |
| I-4 | a receipt at 1,000 times real time on GB10 | one at 100 |
| I-5 | a second model hash; a shortened audio context | the same hash, full context |
| I-6 | a card path that drops one sentence | the CPU decoder's text |
| I-7 | `whisper-apr` against itself with a 20% sleep planted | the same, clean: 1.00 inside its interval |
| I-8 | ratio 0.48 with an upper bound of 0.55 | ratio 0.40 with an upper bound of 0.49 |
| I-9 | a receipt whose split covers 60% | one that covers 96% |
| I-10 | one recording hash in both authors' manifests | disjoint manifests |
| I-11 | a fourth scoring of the sealed set; a session on both sides of a split | the third scoring; a clean split |
| I-12 | a term list that writes an unsaid term on a public clip | the same list with that term removed |
| I-13 | a profile that leaves a trace when turned off | bit-equal output with no profile |
| I-14 | a receipt that carries one line of transcript | numbers and hashes only |
| I-15 | a score with no truth kind | the same score, kind stated |
| I-17 | a draft verifier that keeps one draft word where greedy argmax disagrees (one word differs from plain greedy decoding on a 0%, 5%, 10%, or 20% perturbed public draft) | exact word-for-word equality with plain greedy decoding across 0%, 5%, 10%, and 20% perturbed public drafts |

**What would prove this spec wrong**

- S1 or S2: whisper.cpp's best mode on the ARM64 machine runs past 75 times real time one window at a time, or past 399 batched.
- "The CPU decoder is the cost": W2X-01 shows the decoder under half of the wall.
- A: today's error is under twice the floor. Or, after L2, the bound is still above 0.5 and class 3 is under half of what is left. Then neither terms nor an adapter is the answer.
- "Per author" itself: on the swap test the other author's profile scores as well as his own. Then one shared profile is enough, and the isolation buys privacy, not accuracy.
- The ladder's order: an adapter trained before L0 beats L0 to L2 on the sealed set.

---

## Appendix A — owner decisions (the default is what this spec assumes)

| # | Question | Default | What the default costs |
|---|---|---|---|
| D-1 | Has the second author agreed that his recordings build his profile? | **Decided 2026-12-24: yes** `[O]` | Both authors' rows may run |
| D-2 | Where do manifests, profiles and author receipts live? | **Decided 2026-12-24: private repo** `[O]` (`authors/<id>/`; audio stays where it is, named by hash) | Nothing. This repo cannot hold them (G9) |
| D-3 | Who checks the minutes by ear? | **Decided 2026-12-24: no one** `[O]`. Scripts are the truth | The 2× claim covers scripted speech only. The floor is an estimate (W2X-03). Unscripted speech gets an `agent` score, not a claim |
| D-4 | May a known author's profile be on by default in the separate tool that scores a take (G12)? | **Decided 2026-12-24: no** `[O]`. Opt-in until W2X-33 has receipts | One flag per run |

## Appendix B — sources `[X]`

- GB10 matmul peak (99.8 TFLOPS BF16): [StorageReview, DGX Spark](https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops)
- whisper.cpp command-line options at 1.8.3 (`-bs`, `-bo`, `-nf`, `-fa`, `--vad`): [Debian sources, examples/cli/README.md](https://sources.debian.org/src/whisper.cpp/1.8.3%2Bdfsg-2/examples/cli/README.md)
