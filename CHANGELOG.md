# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- `benchmark` now loads the named model or `--model-path` (like `transcribe`) instead of an empty
  tiny model, runs on CPU, and refuses unsupported options (`--backend` other than `simd`, LFM2
  options without `--lfm2`, Whisper model options with `--lfm2`); `test` now states that it runs
  without weights and only checks that the code runs. (#222)
- `translate` and `transcribe --translate` now refuse `large-v3-turbo` (accepted before, though it
  was not trained to translate and returned the original language). Use `tiny` to `large-v3`. (#222)
- Needs Rust 1.91; `rust-version` wrongly said 1.75. The `aprender` 0.82 crates require 1.91.
- README: commands and code that failed are corrected (examples, browser and streaming snippets,
  `probe`, `config-check`, `make wasm`, the API names) (Refs #133).
- README: comparison table, benchmark numbers, old quality scores, dependency versions and the
  `.apr` layout are removed or corrected (Refs #133).
- **BREAKING:** `WhisperCuda::transcribe` is removed; it cut its input to 30 s. Use `transcribe_gpu`.
- **BREAKING (build-only): `cli` is now in default features.** `cargo install whisper-apr` (and
  `cargo install --path .` from a checkout) lands the `whisper-apr` binary on PATH without
  requiring `--features cli`. Library-only consumers (e.g. WASM targets) should opt out with
  `default-features = false` and pick the subset they need (e.g. `["std", "simd", "parallel"]`).
  Closes [#55](https://github.com/paiml/whisper.apr/issues/55).
- **BREAKING (target name): the `whisper-apr-cli` bin alias was removed.** Both targets pointed
  at the same source file (`src/bin/whisper-apr-cli.rs`), generating a `cargo` build-target
  collision warning and confusing users about which name to invoke. The canonical name is
  `whisper-apr`, matching the crate name and `default-run`. Users invoking the old alias should
  switch to the canonical name.
- **`transcribe` uses the graphics card by default** in a build with the GPU feature, for tiny and
  large-v3-turbo (f32) on a card that shares memory with the host, with greedy decoding, language
  detection, plain text and no other option. The output may come from another path than before;
  `--no-gpu` keeps the CPU. One line on stderr says that the card is used (#228).

### Removed
- `WhisperCuda::transcribe_cuda`, `encode_cuda` and `decode_cuda`. In spite of their names and
  documentation they ran on the CPU. Use `WhisperCuda::transcribe_gpu`. (#202)

### Fixed
- Speculative decoding (`Decoder::generate_speculative`) now uses the decoder's own
  `<|endoftext|>` token instead of 50257 on English-only models, and refuses draft and target
  decoders with different vocabulary sizes. (#198)
- `transcribe` refuses `--translate` and `--language` (other than `en` or `auto`) on an
  English-only Whisper model, which has no language or task tokens; `translate` now names the kind
  of model it refuses (Moonshine or English-only Whisper). (#198)
- `translate` now loads the model chosen by `--model` or `--model-path` through the same loader as
  `transcribe`, instead of running an empty tiny model. It refuses `--gpu` (not supported by
  `translate`) and models that cannot translate (Moonshine and English-only Whisper). (#222)
- `WhisperApr::detect_language` returns `["en"]` with empty probabilities on English-only models
  without running the model; they have no language tokens, so it used to read other tokens as
  languages. (#198)
- `transcribe` refuses `--no-speech-thold`, `--prompt`, `--translate` and `--language` (other than
  `en` or `auto`) on a Moonshine model: it decodes from one start token and has no Whisper special
  tokens, so those options had no effect there. (#187)
- `LinearWeights::forward` returns an error for quantized weights; it panicked. (#202)
- `warmup()` uploads and runs the encoder only. It also put the decoder weights and caches on the
  card, which `transcribe --gpu` never used. `WHISPER_GPU_DECODER_OFFLOAD` no longer does
  anything. (#202)
- `--beam-size 1` chooses the same tokens as greedy decoding. Rounding could make it choose
  others. (#197)
- Beam search holds the cross-attention data of the audio once, not once for every hypothesis.
  `DecoderKVCache::cross_attn_cache` now holds each layer in an `Arc`. (#197)
- Beam search no longer returns a text cut off because of an unlikely early end. It stops after
  `beam_size * patience` hypotheses have ended and compares them by the average log probability
  of the tokens they added. (#197)
- `--beam-size` above 1 decodes each hypothesis with its own cache. All shared one, so the search
  did not search. (#197)
- English-only models (`*.en`) stop at their own end token on the CPU, and `<|endoftext|>` no longer
  shows up in their text. (#198)
- The text of `--prompt` no longer stands at the start of the transcript and of its segments
  (#213). It also no longer counts as a loop: a prompt that repeats four tokens three times
  ended the text at once.
- `--prompt` now works with `--gpu`, which ignored it (#213). `transcribe` warns when a prompt
  is too long and says how many tokens are kept. A Moonshine model takes no prompt; with one,
  the program stopped with a panic.
- `--gpu` no longer loses the sentence that runs across a 30 s window edge. The CUDA pipeline had
  its own window loop with a fixed 30 s step; it now runs the same loop as the CPU pipeline
  (`WhisperApr::transcribe_windows`), which starts the next window at the last closed segment.
- Long audio no longer repeats up to 5 s of words after a window: the next window starts where the
  last kept cue ends. The advance used to be capped at 25 s, also when a kept cue ended later.
- No cue ends after the end of the audio, also for recordings shorter than 30 s. The text is the
  words of the kept cues.
- Time tokens use the model's own `<|0.00|>` (#188). The v2 id gave cue times 0.02 s late on
  large-v3 and turbo, where it also took `<|notimestamps|>` for a time, and 0.02 s early on
  English-only models. With `--gpu`, English-only models now get the timestamp rules too.
  **Breaking:** `timestamps::extract_segments` and `WhisperApr::apply_timestamp_rules` take the
  model's `SpecialTokens`.
- With `--profile`, each window prints its no-speech probability and the average log
  probability of its tokens (#187), so that they can be measured on real audio.
- A window is dropped when its no-speech probability is above `--no-speech-thold` (0.6, read
  now) and its average log probability is below -1.0 (#187). Under beam search the option is refused.
  **Breaking:** `TranscribeOptions` has a new field `no_speech_thold`.
- `load_audio_samples` now preserves `CliError::UnsupportedFormat` and `CliError::NotImplemented`
  through the symphonia → ffmpeg fallback chain, instead of wrapping every failure as
  `InvalidArgument`. The fallback was added later for HE-AAC codecs symphonia can't handle, but
  it masked the structural error variants the test suite asserts on. Three latent
  `test_load_audio_*` tests (no_extension / unsupported_format / unknown_extension) now pass
  under the default lint config (#55).
- `transcribe --offset-t` and `--duration` were accepted and ignored. They now select the part of
  the audio to transcribe, and cue times stay times in the input file (#154).
- `transcribe` options that nothing reads (for example `--vad`, `--logprob-thold`, `--best-of`)
  are refused by name before a model is loaded, like the word options in #176. Their clap
  defaults are gone where the default described behaviour that does not exist (#154).
- `transcribe --no-prints` was accepted and ignored. It now hides the messages `--quiet` hides;
  the transcript is still printed (#154).
- The locked dependencies move off an unsound release and two yanked ones: rustix 1.1.4 to 1.1.6
  (RUSTSEC-2026-0486), chacha20 to 0.10.2 and pin-project-lite to 0.2.19.
- The GPU feature set (`cli,realizar-gpu`) did not compile; the aprender crates move to 0.82 (#201).
  **Breaking:** public functions return types of those crates (`WhisperCuda::tracer` and
  `tracer_mut`, `simd::matrix::take_blis_profiler`), so code that names these types from 0.75 no
  longer compiles.
- **Breaking:** these `TranscribeArgs` fields are now `Option` and have no default: `best_of`,
  `temperature_inc`, `word_thold`, `entropy_thold`, `logprob_thold`, `no_speech_thold`,
  `grammar_penalty`, `vad_threshold`, `vad_min_speech_ms`, `vad_min_silence_ms`, `vad_pad_ms` and
  `vad_overlap`. `ScoreArgs::input` is now `Option<PathBuf>`, and `ScoreArgs` has the new public
  fields `set`, `reference` and `reference_kind`.
- With `--gpu`, a card whose warm-up fails now ends the run with that error; it was shown only with
  `-v` and the run went on (#228).

### Added
- `--hotwords` CLI flag for comma-separated logit biasing during decoding (WAPR-170). Boosts
  domain-specific vocabulary (e.g. `--hotwords "Databricks,PySpark,SparkSQL"`) without the
  hallucination risk of `--prompt`. Safe with all model sizes including tiny/base. The existing
  `HotwordBooster` engine applies logit biasing during decoding — this flag exposes it to CLI users.
- `whisper-apr score --reference <text|srt> --reference-kind <human-checked|agent-corrected|script|other-engine>`
  reports the total word error rate of `-f` against a reference, with the word rules in the help. The
  line also splits the errors into substituted, lost (in the reference only) and invented (in the scored
  text only). Without `--reference` the output is unchanged (#182).
- `whisper-apr score --set <list.tsv> --reference-kind <kind>` scores many files in one run: one line per
  file, in list order, then one TOTAL line that pools all errors over all reference words, with a 95%
  range found by resampling whole files (10,000 draws, fixed seed). Each list row is
  `<scored path><TAB><reference path>` (#182).
- `--json` with `score --reference` or `--set` prints the report as JSON, with the reference kind and
  the word rules; a value that is not measured is `null` (#182).
- `score --reference` and `score --set` print the longest run of lost words; the TOTAL line names the
  file that holds it (#182).
- A build with the GPU feature says on stderr why `transcribe` runs on the CPU, not with `--quiet`
  (#228).

### Changed
- `--prompt` flag now includes warning about hallucination risk with tiny/base models (<100M params).
  With these models, `--prompt` feeds forced decoder tokens via `<|startofprev|>`, causing a degenerate
  loop during silence segments where the model regurgitates the prompt as literal subtitle text. Prefer
  `--hotwords` for domain vocabulary biasing.
- `make install` builds with `--locked`, so it uses the dependency versions in `Cargo.lock`. It no
  longer deletes other `whisper-apr` files in your `PATH`; it prints each path and the command to
  remove it (#201).

## [0.3.2] - 2026-07-05

### Fixed
- **WASM / minimal-feature builds now compile.** `cargo build --target wasm32-unknown-unknown
  --no-default-features --features wasm` (and any `default-features = false, features = ["std"]`
  library consumer) failed to compile because `simd::optimized::tiled_matmul_into` and
  `simd::matrix::{matmul, matmul_with_prepacked}` called `rayon` (`current_num_threads`,
  `into_par_iter`, `par_chunks_mut`) without `#[cfg(feature = "parallel")]` guards, but `rayon`
  is gated behind the `parallel` feature (not implied by `std`/`wasm`). Each site now gates the
  parallel path and adds a single-threaded serial fallback, matching the other SIMD functions.
  (The wasm/minimal build still emits a few benign dead-code / unused-import warnings from
  feature-gated and generated code — pre-existing and non-blocking; this release fixes the hard
  compile *errors* that previously stopped the build entirely.)

### Changed
- `make build-wasm` now builds with `--no-default-features` (it previously used the default
  feature set, which pulls wasm-incompatible deps — masking the breakage above).
- Auto-download error message in `load_or_download_model` is now actionable (points to
  `cargo install whisper-apr --features converter` or `--model-path`), and the README no longer
  implies the default install auto-downloads models (it requires the `converter` feature, kept
  opt-in to preserve the small default dependency tree).

### Added
- `make check-features` — a feature-matrix regression guard that compiles the crate for wasm and
  the minimal `std`-only library config. Wired into `make tier2` so this class of feature-gating
  regression is caught before merge (Jidoka: build quality in).

## [0.3.1] - 2026-07-05

### Changed
- **Dependencies consolidated onto the aprender monorepo.** `trueno` → `aprender-compute`,
  `trueno-gpu` → `aprender-gpu`, `realizar` → `aprender-serve`, and `provable-contracts-macros`
  → `aprender-contracts-macros`, all unified at `0.51`. Library names are unchanged, so there is
  no source or public-API change. Removes three duplicate `trueno` versions and the legacy `0.29`
  line.
- `hf-hub` now uses the `ureq`/rustls backend (`default-features = false, features = ["ureq"]`),
  dropping `reqwest`, `native-tls`, and `openssl` from the dependency tree.

### Removed
- **`apr-cli` dependency dropped.** The default `cli` feature pulled it in only to proxy
  `apr pull` / `apr ls`, but it transitively dragged in ~230 crates (batuta/orchestrate →
  arrow+parquet, tonic, axum, rusqlite, opentelemetry, reqwest, a wgpu stack, and the `quick-xml`
  advisories). `apr pull` / `apr ls` are reimplemented on the in-tree `ModelDownloader` (new
  `cli::apr_commands::model_pull` module) under a provable-contracts contract with offline
  falsification tests. Net effect: `Cargo.lock` **809 → 567** crates.

### Fixed
- Eliminated the `quick-xml` `RUSTSEC-2026-0194` / `RUSTSEC-2026-0195` advisories at the source
  (they arrived transitively via `apr-cli`), rather than suppressing them in `audit.toml`.
- Removed `panic = "abort"` from the release profile, restoring stack unwinding in release builds.

## [0.2.2] - 2025-01-26

### Changed
- Switched to crates.io dependencies for reproducible builds
  - trueno 0.14.3, trueno-gpu 0.4.12, aprender 0.24.1, realizar 0.6.10
- Fixed `realizar-gpu` feature to enable both `gpu` and `cuda` features
- Fixed CUDA module import in core_generated.rs

### Removed
- Removed `inference-monitoring` feature due to cyclic dependency with entrenar

## [0.2.1] - 2025-01-26

### Changed
- Refactored 20+ modules into modular directory structure (file.rs → file/{mod.rs, tests.rs})
- Improved code organization for TDG (Technical Debt Grade) scoring
- Split test code from implementation across all major modules

### Modules Refactored
- `audio/mel`, `audio/vad`, `audio/wav`, `audio/resampler`, `audio/ring_buffer`
- `backend/selector`, `backend/traits`
- `cli/parity`, `cli/output`
- `diarization/detection`, `diarization/clustering`, `diarization/embedding`, `diarization/segmentation`
- `format/compress`, `format/validation`
- `gpu/detect`, `gpu/pipeline`
- `inference/beam`, `inference/streaming`
- `memory/mmap`
- `model/lfm2/model`, `model/lfm2/tokenizer`
- `publish`
- `timestamps/alignment`, `timestamps/interpolation`, `timestamps/boundaries`
- `vocabulary/adapter`, `vocabulary/hotwords`, `vocabulary/trie`
- `wasm/capabilities`, `wasm/timestamps`, `wasm/worker`

## [0.2.0] - 2025-01-09

### Added
- LFM2-2.6B-Transcript Post-Transcription Benchmark (GitHub Issue #10) (#10)
- WAPR-182: Phase 3 - Transcription in Worker (#6)
- WAPR-181: Phase 2 - Model Loading in Worker (#2)
- WAPR-180: Phase 1 - Async Worker Foundation (#1)
- WAPR-184: Probar GUI & Pixel Regression Tests (#5)
- WAPR-183: Phase 4 - Robustness & Testing (#4)
- SIMD-optimized Conv1d with im2col transformation
- SIMD-optimized LayerNorm with batch processing
- SIMD-optimized attention with unified dispatch pattern
- Transposed weight caching for LinearWeights (Phase 2 memory optimization)
- `finalize_weights()` method cascade through Encoder/Decoder/Attention/FeedForward
- Flash Attention implementation with O(n) memory (Phase 3 attention optimization)
- `FlashAttentionConfig` struct for configurable block-based attention
- `forward_cross_flash()` and `forward_cross_auto()` methods in MultiHeadAttention
- SIMD helpers: `max_element()`, `scale_inplace()`, `axpy()`, `add_inplace()`
- `CircularKVBuffer` for memory-efficient sliding window KV caching (Phase 3)
- Streaming attention support: `forward_streaming()` and `forward_self_streaming()` methods
- End-to-end transcription benchmarks with Flash Attention comparison (Sprint 4)
- Streaming attention benchmarks for incremental decoding (Sprint 4)
- Regression test suite for SIMD optimizations (Sprint 4)
- Public exports for Flash Attention API (`flash_attention`, `flash_attention_simd`, `FlashAttentionConfig`)
- Custom vocabulary fine-tuning support (WAPR-170 to WAPR-173)
- Improved word-level timestamps (WAPR-160 to WAPR-163)
- Speaker diarization foundation (WAPR-150 to WAPR-153)
- WebGPU backend for matrix operations (WAPR-130 to WAPR-143)

### Changed
- Unified SIMD dispatch pattern using `cfg!(feature = "simd")`
- Refactored complex functions to reduce cyclomatic complexity
- Improved code organization in demo applications

### Fixed
- Input size mismatch errors in encoder/decoder
- SATD violations in GPU detection code

## [0.1.0] - 2024-01-01

### Added
- Initial release of whisper.apr
- Pure Rust implementation of OpenAI Whisper
- WASM-first architecture with `wasm32-unknown-unknown` target
- WASM SIMD 128-bit intrinsics support via trueno
- Mel spectrogram computation with 80-mel filterbank
- Audio resampling to 16kHz
- BPE tokenization with 51,865 token vocabulary
- Greedy and beam search decoding strategies
- .apr model format with LZ4 compression
- Support for tiny, base, and small model sizes

[Unreleased]: https://github.com/paiml/whisper.apr/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/paiml/whisper.apr/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/paiml/whisper.apr/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/paiml/whisper.apr/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/paiml/whisper.apr/releases/tag/v0.1.0
