//! Core whisper types and implementations
#![allow(clippy::all, clippy::pedantic, clippy::restriction, clippy::nursery)]

// Re-import crate modules for use in this module
#[cfg(feature = "realizar-gpu")]
use crate::cuda;
use crate::decode_stats::{DecodedWindow, StatsRecorder, WindowStats};
use crate::{
    audio, detection, error, format, inference, model, progress, timestamps, tokenizer, vad,
};
use aprender::format::AprV2DequantExt;
pub use error::{WhisperError, WhisperResult};
/// Log of the sum of exponentials, computed without overflow. `-inf` when empty or all masked.
pub(crate) fn log_sum_exp(xs: &[f32]) -> f32 {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return max;
    }
    max + xs.iter().map(|x| (x - max).exp()).sum::<f32>().ln()
}

/// Whisper model configuration
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    /// Tiny model (~39M parameters, ~40MB WASM)
    Tiny,
    /// Tiny English-only model (~39M parameters, ~40MB WASM)
    TinyEn,
    /// Base model (~74M parameters, ~75MB WASM)
    Base,
    /// Base English-only model (~74M parameters, ~75MB WASM)
    BaseEn,
    /// Small model (~244M parameters, ~250MB WASM)
    Small,
    /// Small English-only model (~244M parameters, ~250MB WASM)
    SmallEn,
    /// Medium model (~769M parameters, ~1.5GB WASM)
    Medium,
    /// Medium English-only model (~769M parameters, ~1.5GB WASM)
    MediumEn,
    /// Large model (~1.5B parameters, ~3GB WASM)
    Large,
    /// Large v1 model (~1.5B parameters, ~3GB WASM)
    LargeV1,
    /// Large v2 model (~1.5B parameters, ~3GB WASM)
    LargeV2,
    /// Large v3 model (~1.5B parameters, ~3GB WASM)
    LargeV3,
    /// Large v3 turbo model (~809M parameters, 32 enc + 4 dec layers)
    LargeV3Turbo,
}

/// Decoding strategy for transcription
#[derive(Debug, Clone, Copy, Default)]
pub enum DecodingStrategy {
    /// Fast, memory-efficient greedy decoding
    #[default]
    Greedy,
    /// Higher quality beam search
    BeamSearch {
        /// Number of beams (default: 5)
        beam_size: usize,
        /// Temperature for sampling (default: 0.0)
        temperature: f32,
        /// Patience factor (default: 1.0)
        patience: f32,
    },
    /// Sampling with temperature
    Sampling {
        /// Temperature for sampling (default: 1.0)
        temperature: f32,
        /// Top-k filtering (default: None)
        top_k: Option<usize>,
        /// Top-p (nucleus) filtering (default: None)
        top_p: Option<f32>,
    },
}

/// Task type for transcription
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Task {
    /// Transcribe in original language
    #[default]
    Transcribe,
    /// Translate to English
    Translate,
}

/// Options for transcription
#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions {
    /// Language code (e.g., "en", "es") or "auto" for detection.
    /// On a Moonshine model this is not refused; it has no effect and only labels the result.
    pub language: Option<String>,
    /// Task type (transcribe or translate).
    /// On a Moonshine model this is not refused and has no effect.
    pub task: Task,
    /// Decoding strategy
    pub strategy: DecodingStrategy,
    /// Whether to include word-level timestamps
    pub word_timestamps: bool,
    /// Enable detailed performance profiling (WAPR-PERF-004)
    pub profile: bool,
    /// Initial prompt text to condition the decoder (WAPR-173).
    /// Guides vocabulary and style. Tokenized and prepended to decoder input.
    /// On a Moonshine model this is not refused and has no effect.
    pub prompt: Option<String>,
    /// Hotwords to boost during decoding (WAPR-170).
    /// Each string is tokenized and biased positively in the logit space.
    pub hotwords: Vec<String>,
    /// Re-enable the legacy per-token repetition penalty (-2.0 per recent
    /// occurrence) and the trigram block (-10 on a completed trigram).
    /// Off by default (#107): the reference decoder applies neither.
    pub repetition_penalty: bool,
    /// No-speech probability above which a window of low average log
    /// probability is dropped (#187); `None` means 0.6. Works for greedy, sampling,
    /// and beam search. A Moonshine model has no `<|nospeech|>` token, so the
    /// value has no effect there.
    pub no_speech_thold: Option<f32>,
    /// Optional prepared script or draft text for lossless greedy verification (`W2X-14`, `#243`).
    /// Active only under `DecodingStrategy::Greedy`; output is guaranteed identical to plain greedy decoding.
    pub draft_text: Option<String>,
}

/// A single word with start/end timestamps (seconds) and alignment probability (#176).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "cli", derive(serde::Serialize, serde::Deserialize))]
pub struct WordTimestamp {
    /// Word text (trimmed of surrounding whitespace)
    pub word: String,
    /// Start time in seconds
    pub start: f32,
    /// End time in seconds (`start <= end`)
    pub end: f32,
    /// Alignment probability in `[0.0, 1.0]`
    pub probability: f32,
}

/// A timestamped segment of transcription
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "cli", derive(serde::Serialize, serde::Deserialize))]
pub struct Segment {
    /// Start time in seconds
    pub start: f32,
    /// End time in seconds
    pub end: f32,
    /// Transcribed text
    pub text: String,
    /// Token IDs
    pub tokens: Vec<u32>,
    /// Word-level timestamps, populated when `TranscribeOptions::word_timestamps` is true (#176)
    #[cfg_attr(feature = "cli", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub words: Vec<WordTimestamp>,
}

/// Performance profiling statistics (WAPR-PERF-004)
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "cli", derive(serde::Serialize, serde::Deserialize))]
pub struct ProfilingStats {
    /// Total inference time in milliseconds
    pub total_ms: f64,
    /// Timing breakdown by component (Audio, Encoder, Decoder)
    pub breakdown: std::collections::HashMap<String, f64>,
    /// WAPR-PROFILE-001 Gap 5: Structured Chrome Trace JSON from InferenceTracer
    #[cfg_attr(feature = "cli", serde(skip_serializing_if = "Option::is_none"))]
    pub trace_json: Option<String>,
}

/// Result of transcription
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "cli", derive(serde::Serialize, serde::Deserialize))]
pub struct TranscriptionResult {
    /// Full transcribed text
    pub text: String,
    /// Detected or specified language
    pub language: String,
    /// Timestamped segments
    pub segments: Vec<Segment>,
    /// Performance profiling data (if enabled)
    #[cfg_attr(feature = "cli", serde(skip_serializing_if = "Option::is_none"))]
    pub profiling: Option<ProfilingStats>,
}

/// Result of batch transcription (WAPR-083)
#[derive(Debug, Clone)]
pub struct BatchTranscriptionResult {
    /// Individual transcription results
    pub results: Vec<TranscriptionResult>,
    /// Total processing time in seconds
    pub total_duration_secs: f32,
}

impl BatchTranscriptionResult {
    /// Get number of transcriptions
    #[must_use]
    pub fn len(&self) -> usize {
        self.results.len()
    }

    /// Check if empty
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Get result by index
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&TranscriptionResult> {
        self.results.get(index)
    }

    /// Iterate over results
    pub fn iter(&self) -> impl Iterator<Item = &TranscriptionResult> {
        self.results.iter()
    }

    /// Get all texts
    #[must_use]
    pub fn texts(&self) -> Vec<&str> {
        self.results.iter().map(|r| r.text.as_str()).collect()
    }
}

/// Options for LFM2 summarization (Phase 3 API - Section 18.5)
///
/// Configures how the LFM2 model generates summaries from transcribed text.
pub struct SummarizeOptions<'a> {
    /// LFM2 model for text generation
    pub model: &'a model::lfm2::Lfm2,
    /// Tokenizer for encoding/decoding text
    pub tokenizer: &'a model::lfm2::Lfm2Tokenizer,
    /// Maximum tokens to generate (default: 256)
    pub max_tokens: usize,
    /// Sampling temperature (0.0 = greedy, default: 0.3)
    pub temperature: f32,
}

impl<'a> SummarizeOptions<'a> {
    /// Create new summarization options with default parameters
    ///
    /// # Arguments
    /// * `model` - LFM2 model for generation
    /// * `tokenizer` - Tokenizer for encoding/decoding
    #[must_use]
    pub fn new(model: &'a model::lfm2::Lfm2, tokenizer: &'a model::lfm2::Lfm2Tokenizer) -> Self {
        Self {
            model,
            tokenizer,
            max_tokens: 256,
            temperature: 0.3,
        }
    }

    /// Set maximum tokens to generate
    #[must_use]
    pub const fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Set sampling temperature
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }
}

/// Result of transcription with summarization (Phase 3 API - Section 18.5)
///
/// Contains both the original transcription and the LFM2-generated summary.
#[derive(Debug, Clone)]
pub struct TranscribeSummaryResult {
    /// Original transcription result
    pub transcription: TranscriptionResult,
    /// LFM2-generated summary
    pub summary: String,
    /// Generation statistics (if available)
    pub generation_stats: Option<model::lfm2::GenerationStats>,
}

impl TranscribeSummaryResult {
    /// Get the transcript text
    #[must_use]
    pub fn transcript(&self) -> &str {
        &self.transcription.text
    }

    /// Get the summary text
    #[must_use]
    pub fn summary(&self) -> &str {
        &self.summary
    }

    /// Check if summary was generated
    #[must_use]
    pub fn has_summary(&self) -> bool {
        !self.summary.is_empty()
    }
}

/// Main Whisper ASR engine
///
/// This is the primary interface for transcription. It handles:
/// - Audio preprocessing (resampling, mel spectrogram)
/// - Encoder forward pass (audio → features)
/// - Decoder forward pass (features → tokens)
/// - Token decoding to text
///
/// # Example
///
/// ```rust,ignore
/// use whisper_apr::{WhisperApr, TranscribeOptions};
///
/// // Load model from .apr file
/// let whisper = WhisperApr::from_config(model_config)?;
///
/// // Transcribe audio (16kHz mono f32)
/// let result = whisper.transcribe(&audio, TranscribeOptions::default())?;
/// println!("{}", result.text);
/// ```
#[derive(Debug, Clone)]
pub struct WhisperApr {
    /// Model configuration
    config: model::ModelConfig,
    /// Audio encoder
    encoder: model::Encoder,
    /// Text decoder
    decoder: model::Decoder,
    /// Tokenizer (BPE for Whisper, SentencePiece for Moonshine)
    tokenizer: tokenizer::Tokenizer,
    /// Mel filterbank (None for Moonshine models)
    mel_filters: Option<audio::MelFilterbank>,
    /// Learned conv stem for Moonshine (None for Whisper models)
    conv_stem: Option<audio::ConvStem>,
    /// Resampler for non-16kHz audio
    resampler: Option<audio::SincResampler>,
    /// Whether trained weights have been loaded
    weights_loaded: bool,
    /// Optional Parakeet-TDT runtime loaded from an `APR2_TDT` bundle (`WAPR-TDT-001`)
    #[cfg(feature = "std")]
    parakeet: Option<Box<model::transducer::parakeet_runtime::ParakeetTdtModel>>,
}

impl WhisperApr {
    /// Create a new Whisper instance from model configuration
    ///
    /// Note: This creates the model structure but doesn't load weights.
    /// Use `load_weights` to load weights from an .apr file.
    #[must_use]
    pub fn from_config(config: model::ModelConfig) -> Self {
        let encoder = model::Encoder::new(&config);
        let decoder = model::Decoder::new(&config);
        let tokenizer = if config.model_family == format::ModelFamily::Moonshine {
            tokenizer::Tokenizer::SentencePiece(
                tokenizer::SentencePieceTokenizer::moonshine_default(),
            )
        } else {
            tokenizer::Tokenizer::Bpe(tokenizer::BpeTokenizer::with_base_tokens())
        };

        // Dispatch audio frontend based on model config
        let (mel_filters, conv_stem) = match config.audio_frontend {
            model::AudioFrontend::MelFilterbank => (
                Some(audio::MelFilterbank::new(&audio::MelConfig {
                    n_mels: config.n_mels as usize,
                    ..audio::MelConfig::whisper()
                })),
                None,
            ),
            model::AudioFrontend::LearnedConv => (
                None,
                Some(audio::ConvStem::new(config.n_audio_state as usize)),
            ),
        };

        Self {
            config,
            encoder,
            decoder,
            tokenizer,
            mel_filters,
            conv_stem,
            resampler: None,
            weights_loaded: false,
            #[cfg(feature = "std")]
            parakeet: None,
        }
    }

    /// Returns `true` when this instance is backed by a Parakeet-TDT (`APR2_TDT`) model.
    #[must_use]
    pub const fn is_parakeet(&self) -> bool {
        #[cfg(feature = "std")]
        {
            self.parakeet.is_some()
        }
        #[cfg(not(feature = "std"))]
        {
            false
        }
    }

    /// Replace the tokenizer in tests (e.g. to supply a BPE vocabulary with merge rules).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_tokenizer(mut self, tokenizer: tokenizer::Tokenizer) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// Create a tiny model configuration
    #[must_use]
    pub fn tiny() -> Self {
        Self::from_config(model::ModelConfig::tiny())
    }

    /// Create a base model configuration
    #[must_use]
    pub fn base() -> Self {
        Self::from_config(model::ModelConfig::base())
    }

    /// Create a small model configuration
    #[must_use]
    pub fn small() -> Self {
        Self::from_config(model::ModelConfig::small())
    }

    /// Create a medium model configuration
    #[must_use]
    pub fn medium() -> Self {
        Self::from_config(model::ModelConfig::medium())
    }

    /// Create a large model configuration
    #[must_use]
    pub fn large() -> Self {
        Self::from_config(model::ModelConfig::large())
    }

    /// Create a Moonshine tiny model configuration
    #[must_use]
    pub fn moonshine_tiny() -> Self {
        Self::from_config(model::ModelConfig::moonshine_tiny())
    }

    /// Create a Moonshine base model configuration
    #[must_use]
    pub fn moonshine_base() -> Self {
        Self::from_config(model::ModelConfig::moonshine_base())
    }

    /// Get model configuration
    #[must_use]
    pub const fn config(&self) -> &model::ModelConfig {
        &self.config
    }

    /// Get model type
    #[must_use]
    pub const fn model_type(&self) -> ModelType {
        self.config.model_type
    }

    /// Chunk size for long audio processing (30 seconds at 16kHz)
    const CHUNK_SAMPLES: usize = 30 * audio::SAMPLE_RATE as usize; // 480,000 samples

    /// Overlap between chunks (5 seconds at 16kHz)
    const OVERLAP_SAMPLES: usize = 5 * audio::SAMPLE_RATE as usize; // 80,000 samples

    /// Smallest advance a window may make (1 second at 16kHz).
    ///
    /// Only a floor to keep the window loop O(duration) when a decode
    /// degenerates to almost nothing. The sliver it steps over is still at the
    /// head of the next 30s window, so the encoder never stops seeing it.
    const MIN_ADVANCE_SAMPLES: usize = audio::SAMPLE_RATE as usize; // 16,000 samples

    /// Maximum subtitle segment duration (seconds) for SRT output
    const MAX_SUBTITLE_SECS: f32 = 10.0;

    /// A segment that ends within this of a non-last window's edge may have
    /// been cut by the window; the next window decodes it again (#105).
    const WINDOW_EDGE_SECS: f32 = 1.0;

    /// Slack when deciding a re-decoded segment is already on the timeline.
    const SEEK_TOLERANCE_SECS: f32 = 0.05;

    /// Rest under 1.0 s after one closing time mark on the last window is not decoded (#224).
    const SINGLE_TIMESTAMP_TAIL_SAMPLES: usize = audio::SAMPLE_RATE as usize;

    /// Transcribe audio samples
    ///
    /// Automatically handles long audio by chunking with 5-second overlap.
    /// For audio ≤30 seconds, processes in a single pass.
    /// For audio >30 seconds, uses chunked streaming with overlap.
    ///
    /// # Arguments
    /// * `audio` - Audio samples (mono, 16kHz, f32 normalized to [-1, 1])
    /// * `options` - Transcription options
    ///
    /// # Returns
    /// Transcription result with text and segments
    ///
    /// # Errors
    /// Returns error if transcription fails
    pub fn transcribe(
        &self,
        audio: &[f32],
        options: TranscribeOptions,
    ) -> WhisperResult<TranscriptionResult> {
        if options.word_timestamps {
            #[cfg(feature = "std")]
            let is_parakeet = self.parakeet.is_some();
            #[cfg(not(feature = "std"))]
            let is_parakeet = false;
            if is_parakeet
                || self.config.model_family != format::ModelFamily::Whisper
                || !matches!(self.tokenizer, tokenizer::Tokenizer::Bpe(_))
            {
                return Err(WhisperError::Config(
                    "word_timestamps requires a Whisper model with BPE cross-attention alignment \
                     (not supported on Moonshine or Parakeet)"
                        .into(),
                ));
            }
        }
        #[cfg(feature = "std")]
        if let Some(ref parakeet) = self.parakeet {
            return Self::transcribe_parakeet_with(parakeet, audio, options, |pcm, bias| {
                parakeet
                    .transcribe_pcm(pcm, bias)
                    .map_err(|e| error::WhisperError::Inference(e.to_string()))
            });
        }
        Self::transcribe_windows(audio, &options, |window, window_options| {
            self.transcribe_single_chunk(window, window_options.clone())
        })
    }

    /// Shared Parakeet hotword-boosting + pronunciation-replacement wrapper used by
    /// both CPU `WhisperApr::transcribe` and CUDA `WhisperCuda::transcribe_gpu`.
    #[cfg(feature = "std")]
    pub(crate) fn transcribe_parakeet_with<F>(
        parakeet: &model::transducer::parakeet_runtime::ParakeetTdtModel,
        audio: &[f32],
        options: TranscribeOptions,
        run_pcm: F,
    ) -> WhisperResult<TranscriptionResult>
    where
        F: FnOnce(
            &[f32],
            Option<model::transducer::HotwordBiasFn<'_>>,
        )
            -> WhisperResult<model::transducer::parakeet_runtime::ParakeetTranscript>,
    {
        let (written_terms, pronunciations) =
            model::transducer::hotwords::parse_hotword_entries(&options.hotwords);
        let booster = (!written_terms.is_empty())
            .then(|| {
                parakeet.vocab().map(|vocab| {
                    model::transducer::hotwords::TdtHotwordBooster::from_terms(
                        vocab,
                        &written_terms,
                        model::transducer::hotwords::DEFAULT_TDT_HOTWORD_BIAS,
                        parakeet.decoder_config().blank_id,
                    )
                })
            })
            .flatten();
        let mut hook = |logits: &mut [f32], emitted: &[u32]| {
            if let Some(ref b) = booster {
                b.apply_bias(logits, emitted);
            }
        };
        let bias_opt: Option<model::transducer::HotwordBiasFn<'_>> =
            if booster.as_ref().is_some_and(|b| !b.is_empty()) {
                Some(&mut hook)
            } else {
                None
            };
        let out = run_pcm(audio, bias_opt)?;
        let (mut text, mut segments) = parakeet.decode_to_segments(&out);
        Self::apply_parakeet_pronunciations(&mut text, &mut segments, &pronunciations);
        let language = options.language.unwrap_or_else(|| "en".to_string());
        Ok(TranscriptionResult {
            text,
            language,
            segments,
            profiling: None,
        })
    }

    #[cfg(feature = "std")]
    fn apply_parakeet_pronunciations(
        text: &mut String,
        segments: &mut [Segment],
        pronunciations: &[(String, String)],
    ) {
        if pronunciations.is_empty() {
            return;
        }
        *text = model::transducer::hotwords::apply_pronunciation_replacements(text, pronunciations);
        for seg in segments {
            seg.text = model::transducer::hotwords::apply_pronunciation_replacements(
                &seg.text,
                pronunciations,
            );
        }
    }

    /// Transcribe a single chunk of audio (≤30 seconds)
    ///
    /// Internal method for processing audio that fits in a single chunk.
    /// Segments of one decoded window, from its timestamp tokens.
    fn segments_from_decode(&self, tokens: &[u32]) -> Vec<Segment> {
        let Some(specials) =
            tokenizer::special_tokens::SpecialTokens::from_vocab_size(self.config.n_vocab as usize)
        else {
            return Vec::new();
        };
        let eot = self.eot_token();
        Self::segments_from_tokens(tokens, &specials, |ts| {
            self.tokenizer.decode_with_eot(ts, eot).ok()
        })
    }

    fn attach_word_timestamps(
        &self,
        enabled: bool,
        audio: &[f32],
        audio_features: &[f32],
        generated: &[u32],
        text: &str,
        language: &str,
        segments: &mut Vec<Segment>,
    ) -> WhisperResult<()> {
        if !enabled {
            return Ok(());
        }
        if segments.is_empty() && !text.trim().is_empty() {
            segments.push(Segment {
                start: 0.0,
                end: audio.len() as f32 / audio::SAMPLE_RATE as f32,
                text: text.trim().to_string(),
                tokens: generated.to_vec(),
                words: Vec::new(),
            });
        }
        #[cfg(feature = "std")]
        if !segments.is_empty() {
            let tokenizer::Tokenizer::Bpe(bpe) = self.raw_tokenizer() else {
                return Err(WhisperError::Config(
                    "word_timestamps requires a Whisper BPE tokenizer".into(),
                ));
            };
            timestamps::word_timing::populate_window_word_timestamps(
                &self.decoder,
                &self.config,
                bpe,
                audio_features,
                audio.len(),
                Some(language),
                segments,
            )?;
        }
        #[cfg(not(feature = "std"))]
        if !segments.is_empty() {
            let _ = (audio_features, language);
            return Err(WhisperError::Config(
                "word_timestamps requires the std feature".into(),
            ));
        }
        Ok(())
    }

    fn transcribe_single_chunk(
        &self,
        audio: &[f32],
        options: TranscribeOptions,
    ) -> WhisperResult<DecodedWindow> {
        #[cfg(feature = "std")]
        let start_total = if options.profile {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // 1-2. Compute audio features (BrickProfiler: sovereign profiling)
        #[cfg(feature = "std")]
        let start_audio = start_total.map(|_| std::time::Instant::now());

        #[cfg(feature = "std")]
        let mut mel_ms: Option<f64> = None;

        // WAPR-PROFILE-001 Gap 1: trueno BrickProfiler for encoder instrumentation
        #[cfg(feature = "std")]
        let mut brick_profiler: Option<trueno::BrickProfiler> = if options.profile {
            Some(trueno::BrickProfiler::enabled())
        } else {
            None
        };

        // WAPR-PROFILE-001 Gap 1: Page fault tracking for encoder pass
        #[cfg(feature = "std")]
        let mut page_faults: Option<(u64, u64)> = None;

        // WAPR-PROFILE-001 Gap 4: BlisProfiler stats from encoder GEMM calls
        #[cfg(feature = "std")]
        let mut blis_profiler_stats: Option<trueno::blis::BlisProfiler> = None;

        // WAPR-PROFILE-001 Gap 5: InferenceTracer for structured Chrome Trace JSON
        #[cfg(all(feature = "std", feature = "realizar-inference"))]
        let mut inference_tracer: Option<realizar::InferenceTracer> = if options.profile {
            let config = realizar::TraceConfig::enabled();
            let mut tracer = realizar::InferenceTracer::new(config);
            tracer.set_model_info(realizar::ModelInfo {
                name: format!("{:?}", self.config.model_type),
                num_layers: self.config.n_audio_layer as usize,
                hidden_dim: self.config.n_audio_state as usize,
                vocab_size: self.config.n_vocab as usize,
                num_heads: self.config.n_audio_head as usize,
                quant_type: Some("f32".into()),
            });
            Some(tracer)
        } else {
            None
        };

        let audio_features = match self.config.audio_frontend {
            model::AudioFrontend::MelFilterbank => {
                #[cfg(feature = "std")]
                let mel_start = std::time::Instant::now();

                let mel = self.compute_mel(audio)?;

                #[cfg(feature = "std")]
                {
                    mel_ms = Some(mel_start.elapsed().as_secs_f64() * 1000.0);
                }

                // WAPR-PROFILE-001 Gap 1+4+5: BrickProfiler + BlisProfiler + InferenceTracer
                #[cfg(feature = "std")]
                if let Some(ref mut profiler) = brick_profiler {
                    // Gap 4: Enable BLIS profiling for GEMM hierarchy stats
                    crate::simd::enable_blis_profiling();
                    let (pf_minor_before, pf_major_before) = trueno::brick::get_page_faults();
                    #[cfg(feature = "realizar-inference")]
                    let features =
                        self.encode_profiled(&mel, profiler, inference_tracer.as_mut())?;
                    #[cfg(not(feature = "realizar-inference"))]
                    let features = self.encode_profiled(&mel, profiler)?;
                    // Gap 4: Harvest BLIS profiler stats after encoder pass
                    blis_profiler_stats = crate::simd::take_blis_profiler();
                    let (pf_minor_after, pf_major_after) = trueno::brick::get_page_faults();
                    page_faults = Some((
                        pf_minor_after.saturating_sub(pf_minor_before),
                        pf_major_after.saturating_sub(pf_major_before),
                    ));
                    features
                } else {
                    self.encode(&mel)?
                }

                #[cfg(not(feature = "std"))]
                self.encode(&mel)?
            }
            model::AudioFrontend::LearnedConv => {
                let stem = self
                    .conv_stem
                    .as_ref()
                    .ok_or_else(|| WhisperError::Model("Moonshine requires ConvStem".into()))?;
                let stem_out = stem.forward(audio)?;
                self.encoder.forward(&stem_out)?
            }
        };

        #[cfg(feature = "std")]
        let enc_ms = start_audio.map(|s| s.elapsed().as_secs_f64() * 1000.0);

        // 3. Determine language
        let language = options.language.clone().unwrap_or_else(|| "en".to_string());

        // 4. Get initial tokens based on task, with optional prompt conditioning
        let initial_tokens =
            self.build_initial_tokens(&language, options.task, options.prompt.as_deref());

        // 5. Decode tokens
        #[cfg(feature = "std")]
        let start_dec = start_total.map(|_| std::time::Instant::now());
        let (tokens, stats) = self.decode(&audio_features, &initial_tokens, &options)?;
        #[cfg(feature = "std")]
        let dec_ms = start_dec.map(|s| s.elapsed().as_secs_f64() * 1000.0);

        // 6. Convert generated tokens (excluding initial prompt/SOT prefix) to text (#213, #198)
        let generated = Self::strip_initial_prefix(&tokens, initial_tokens.len());
        let text = self
            .tokenizer
            .decode_with_eot(generated, self.eot_token())?;

        // 7. Extract segments with timestamps from generated tokens only
        let mut segments = self.segments_from_decode(generated);
        self.attach_word_timestamps(
            options.word_timestamps,
            audio,
            &audio_features,
            generated,
            &text,
            &language,
            &mut segments,
        )?;
        let single_timestamp_ending =
            crate::decode_stats::single_timestamp_ending(generated, self.config.n_vocab as usize);

        // 8. Build result with profiling from BrickProfiler (sovereign tooling)
        #[cfg(feature = "std")]
        let profiling = start_total.map(|st| {
            let mut breakdown = std::collections::HashMap::new();
            let pairs: &[(&str, Option<f64>)] = &[
                ("mel_ms", mel_ms),
                ("audio_ms", enc_ms),
                ("decoder_ms", dec_ms),
            ];
            for &(key, val) in pairs {
                if let Some(ms) = val {
                    breakdown.insert(key.to_string(), ms);
                }
            }
            // encoder_ms = audio_ms minus mel_ms (pure encoder time)
            if let Some(audio) = enc_ms {
                let enc_total = audio - mel_ms.unwrap_or(0.0);
                breakdown.insert("encoder_ms".to_string(), enc_total);
            }
            // WAPR-PROFILE-001 Gap 1: BrickProfiler category breakdown
            if let Some(ref profiler) = brick_profiler {
                let cats = profiler.category_stats();
                let total_prof_ns = profiler.total_ns();
                // Category percentages
                let norm_ns = cats[trueno::BrickCategory::Norm as usize].total_ns;
                let attn_ns = cats[trueno::BrickCategory::Attention as usize].total_ns;
                let ffn_ns = cats[trueno::BrickCategory::Ffn as usize].total_ns;
                let other_ns = cats[trueno::BrickCategory::Other as usize].total_ns;
                breakdown.insert("brick_norm_ms".to_string(), norm_ns as f64 / 1_000_000.0);
                breakdown.insert("brick_attn_ms".to_string(), attn_ns as f64 / 1_000_000.0);
                breakdown.insert("brick_ffn_ms".to_string(), ffn_ns as f64 / 1_000_000.0);
                breakdown.insert("brick_other_ms".to_string(), other_ns as f64 / 1_000_000.0);
                breakdown.insert("brick_total_ns".to_string(), total_prof_ns as f64);
                // Per-BrickId stats with cycles
                for &brick_id in &[
                    trueno::BrickId::LayerNorm,
                    trueno::BrickId::AttentionScore,
                    trueno::BrickId::GateProjection,
                    trueno::BrickId::Embedding,
                ] {
                    let stats = profiler.brick_stats(brick_id);
                    if stats.count > 0 {
                        let name = brick_id.name();
                        breakdown.insert(
                            format!("brick_{name}_ms"),
                            stats.total_ns as f64 / 1_000_000.0,
                        );
                        breakdown.insert(format!("brick_{name}_count"), stats.count as f64);
                        breakdown.insert(
                            format!("brick_{name}_cycles_per_elem"),
                            stats.cycles_per_element(),
                        );
                        let diagnosis = stats.diagnose_from_cycles();
                        // Encode diagnosis as numeric: 0=insufficient, 1=memory, 2=compute, 3=throttled, 4=balanced
                        let diag_code = match diagnosis {
                            "memory-bound (low IPC, likely cache misses)" => 1.0,
                            "compute-bound (efficient)" => 2.0,
                            "throttled or context-switched" => 3.0,
                            "balanced" => 4.0,
                            _ => 0.0,
                        };
                        breakdown.insert(format!("brick_{name}_bottleneck"), diag_code);
                    }
                }
                // Page fault data
                if let Some((minor, major)) = page_faults {
                    breakdown.insert("page_faults_minor".to_string(), minor as f64);
                    breakdown.insert("page_faults_major".to_string(), major as f64);
                }
            }
            // WAPR-PROFILE-001 Gap 4: BlisProfiler GEMM hierarchy stats
            if let Some(ref blis) = blis_profiler_stats {
                breakdown.insert("blis_macro_gflops".to_string(), blis.macro_stats.gflops());
                breakdown.insert(
                    "blis_macro_calls".to_string(),
                    blis.macro_stats.count as f64,
                );
                breakdown.insert(
                    "blis_macro_ns".to_string(),
                    blis.macro_stats.total_ns as f64,
                );
                breakdown.insert("blis_midi_gflops".to_string(), blis.midi_stats.gflops());
                breakdown.insert("blis_midi_calls".to_string(), blis.midi_stats.count as f64);
                breakdown.insert("blis_micro_gflops".to_string(), blis.micro_stats.gflops());
                breakdown.insert(
                    "blis_micro_calls".to_string(),
                    blis.micro_stats.count as f64,
                );
                breakdown.insert("blis_pack_ns".to_string(), blis.pack_stats.total_ns as f64);
                breakdown.insert("blis_pack_calls".to_string(), blis.pack_stats.count as f64);
                breakdown.insert("blis_total_gflops".to_string(), blis.total_gflops());
                // Pack overhead as percentage of macro time
                if blis.macro_stats.total_ns > 0 {
                    let pack_pct =
                        blis.pack_stats.total_ns as f64 / blis.macro_stats.total_ns as f64 * 100.0;
                    breakdown.insert("blis_pack_pct".to_string(), pack_pct);
                }
            }
            // WAPR-PROFILE-001 Gap 5: Generate Chrome Trace JSON from InferenceTracer
            #[cfg(feature = "realizar-inference")]
            let trace_json = inference_tracer.as_ref().map(|t| t.to_json());
            #[cfg(not(feature = "realizar-inference"))]
            let trace_json: Option<String> = None;

            ProfilingStats {
                total_ms: st.elapsed().as_secs_f64() * 1000.0,
                breakdown,
                trace_json,
            }
        });

        #[cfg(not(feature = "std"))]
        let profiling = None;

        let result = TranscriptionResult {
            text,
            language,
            segments,
            profiling,
        };
        Ok(DecodedWindow {
            result,
            stats,
            single_timestamp_ending,
        })
    }

    /// The audio windows `transcribe_windows` will hand to the encoder.
    ///
    /// Pure and model-free ON PURPOSE. The bug this replaces produced 35s
    /// windows for a 30s encoder, and no test could see it: the only chunking
    /// test asserted the value of `CHUNK_SAMPLES`, which was always correct.
    /// The defect was in what the loop DID with it. A boundary calculation
    /// that cannot be inspected without loading a 277MB model is a boundary
    /// calculation nothing will check.
    ///
    /// Every returned window satisfies `end - start <= CHUNK_SAMPLES`, which
    /// is the encoder's hard limit (1500 mel frames = 30s).
    #[must_use]
    pub fn chunk_windows(audio_len: usize) -> Vec<(usize, usize)> {
        let chunk_size = Self::CHUNK_SAMPLES;
        let min_tail = audio::SAMPLE_RATE as usize / 2; // 0.5s

        if audio_len <= chunk_size {
            return if audio_len == 0 {
                Vec::new()
            } else {
                vec![(0, audio_len)]
            };
        }
        let mut out = Vec::new();
        let mut offset = 0;
        while offset < audio_len {
            let end = (offset + chunk_size).min(audio_len);
            let window = end - offset;
            if window < min_tail {
                break;
            }
            out.push((offset, end));
            if end == audio_len {
                break;
            }
            // The plan a fully-transcribed run produces: a window that decodes
            // end to end is followed by the next one without overlap. Shares
            // `window_advance` with the real loop so the plan and the loop cannot
            // drift apart.
            offset += Self::window_advance(window, window);
        }
        out
    }

    /// How far the window loop may advance after a decode that placed
    /// `covered_samples` of a `window_samples`-long window on the timeline.
    ///
    /// Whisper terminates a 30s window early all the time — it emits
    /// `<|17.00|><|endoftext|>` and stops with 13s of the window still
    /// untranscribed. The loop used to advance by a constant
    /// `CHUNK_SAMPLES - OVERLAP_SAMPLES` (25s) regardless, so those 13s were
    /// never handed to the model again: on a 52s recording the emitted
    /// timeline jumped 17.00 -> 25.00 with 59% of that window voiced, and on a
    /// 193s recording 36.00 -> 50.00 with 67% voiced (issue #84). The 5s
    /// overlap could only ever paper over a 5s shortfall.
    ///
    /// The rule is the one the reference implementation uses: seek to where the
    /// decode actually got, never past it.
    ///
    /// * `covered == 0` — the decode ran over the whole window and put nothing
    ///   on the timeline. That audio was examined and rejected, not skipped, so
    ///   the stride applies.
    /// * otherwise — advance by the covered span: the next window starts where the
    ///   last kept cue ends. A cap at the step made it start up to 5 s earlier, in
    ///   the middle of a kept cue, and those words were emitted twice. Floored at
    ///   `MIN_ADVANCE_SAMPLES` so the loop cannot crawl.
    ///
    /// Contract `window_advance`, FALSIFY-CHUNKGAP-001/002/003/012.
    #[must_use]
    #[provable_contracts_macros::contract("whisper-chunk-advance-v1", equation = "window_advance")]
    pub fn window_advance(window_samples: usize, covered_samples: usize) -> usize {
        let step = Self::CHUNK_SAMPLES - Self::OVERLAP_SAMPLES;
        if covered_samples == 0 {
            return step.min(window_samples);
        }
        let floor = Self::MIN_ADVANCE_SAMPLES.min(window_samples);
        covered_samples.max(floor)
    }

    /// How much of a `window_samples`-long window these segments put on the
    /// timeline, in window-local samples.
    ///
    /// This is the number `window_advance` needs and the number nothing used
    /// to compute: the loop knew how wide the window was and never asked how
    /// far the decode got inside it.
    #[must_use]
    pub fn covered_samples(segments: &[Segment], window_samples: usize) -> usize {
        let secs = segments
            .iter()
            .fold(0.0f32, |acc, seg| acc.max(seg.end))
            .max(0.0);
        ((secs * audio::SAMPLE_RATE as f32) as usize).min(window_samples)
    }

    /// Words to drop from the head of a window's text because the previous
    /// window already transcribed them.
    ///
    /// `overlap_samples` is the *measured* overlap — how far the previous
    /// decode reached past this window's start — not `OVERLAP_SAMPLES`. Read
    /// as the constant, this dropped words that were never said twice: seven
    /// of them from the flat text of the 52s recording in issue #84, because
    /// the window before it had stopped 13s short and there was no overlap at
    /// all to trim.
    #[must_use]
    pub fn overlap_skip_words(
        word_count: usize,
        overlap_samples: usize,
        window_samples: usize,
    ) -> usize {
        if overlap_samples == 0 || window_samples == 0 {
            return 0;
        }
        let ratio = overlap_samples as f32 / window_samples as f32;
        let skip = ((word_count as f32) * ratio * 0.8) as usize;
        skip.min(word_count)
    }

    /// Move a window's segments onto the absolute timeline.
    ///
    /// A window's decode cannot describe audio the window does not contain,
    /// but nothing stopped it from claiming to: the model will emit
    /// `<|3.00|>` inside a 1.38s tail window, which put cues at 54.2s on a
    /// 52.58s recording. Segments beyond the window are dropped, and one
    /// straddling the edge is clamped to it.
    #[must_use]
    pub fn place_window_segments(
        segments: Vec<Segment>,
        window_secs: f32,
        time_offset: f32,
    ) -> Vec<Segment> {
        segments
            .into_iter()
            .filter(|seg| seg.start < window_secs)
            .map(|mut seg| {
                seg.end = seg.end.min(window_secs);
                timestamps::word_timing::shift_and_clamp_words(
                    &mut seg.words,
                    seg.start,
                    seg.end,
                    time_offset,
                );
                seg.start += time_offset;
                seg.end += time_offset;
                seg
            })
            .collect()
    }

    /// Settle one window's segments onto the absolute timeline (#105).
    ///
    /// Like the reference seek, the timeline is only extended from `decoded_until`
    /// (absolute seconds), the end of the last closed segment:
    ///
    /// * segments that end at or before `decoded_until` are the same speech
    ///   again and are dropped;
    /// * in a window that is not the last, a segment reaching the window edge
    ///   may be cut off, so it is dropped with everything after it and the
    ///   seek point moves to its start, and the next window decodes it again.
    ///   The first segment is never dropped, so the seek always moves forward.
    ///
    /// Returns the kept segments (absolute times) and the new seek point.
    #[must_use]
    pub fn seek_window_segments(
        segments: Vec<Segment>,
        window_secs: f32,
        time_offset: f32,
        is_last_window: bool,
        decoded_until: f32,
    ) -> (Vec<Segment>, f32) {
        let mut kept: Vec<Segment> =
            Self::place_window_segments(segments, window_secs, time_offset)
                .into_iter()
                .filter(|seg| seg.end > decoded_until + Self::SEEK_TOLERANCE_SECS)
                .collect();

        if !is_last_window {
            let edge = time_offset + window_secs - Self::WINDOW_EDGE_SECS;
            if let Some(cut) = kept.iter().position(|seg| seg.end > edge) {
                if cut > 0 {
                    let seek = decoded_until.max(kept[cut].start);
                    kept.truncate(cut);
                    return (kept, seek);
                }
            }
        }

        let seek = kept
            .last()
            .map_or(decoded_until, |seg| decoded_until.max(seg.end));
        (kept, seek)
    }

    /// Advance after a timed window: finish the last window on one closing mark with
    /// under 1.0 s left (#224), otherwise follow `window_advance`.
    fn next_window_advance(window: usize, covered: f32, last: bool, single: bool) -> usize {
        let covered = if covered.is_finite() {
            covered.max(0.0)
        } else {
            0.0
        };
        let rounded = (covered.round() as usize).min(window);
        if last && single && window - rounded < Self::SINGLE_TIMESTAMP_TAIL_SAMPLES {
            window
        } else {
            Self::window_advance(window, (covered as usize).min(window))
        }
    }

    /// Sums speech units across a slice of segments (`#204`).
    fn total_speech_units(segments: &[Segment]) -> usize {
        segments
            .iter()
            .map(|s| inference::chunk_guards::count_speech_units(&s.text))
            .sum()
    }

    /// Attempts a single bounded 20 s retry for a sparse edge-reaching single cue (`#204`).
    ///
    /// Returns `Some((kept, seek, retry_len, retry_last, retry_single))` only when the
    /// retry is non-silent, emits timed segments, and yields strictly more speech units.
    #[allow(clippy::too_many_arguments)]
    fn try_sparse_window_retry<W: Into<DecodedWindow>>(
        audio: &[f32],
        offset: usize,
        window: &[f32],
        time_offset: f32,
        decoded_until: f32,
        primary_cue: &Segment,
        options: &TranscribeOptions,
        guard_cfg: &inference::chunk_guards::ChunkGuardConfig,
        decode_window: &mut impl FnMut(&[f32], &TranscribeOptions) -> WhisperResult<W>,
    ) -> WhisperResult<Option<(Vec<Segment>, f32, usize, bool, bool)>> {
        const SPARSE_RETRY_SAMPLES: usize =
            inference::chunk_guards::SPARSE_RETRY_WINDOW_SECS * audio::SAMPLE_RATE as usize;
        let sample_rate = audio::SAMPLE_RATE as f32;
        let window_secs = window.len() as f32 / sample_rate;
        if window.len() <= SPARSE_RETRY_SAMPLES
            || !inference::chunk_guards::is_sparse_edge_cue(
                primary_cue.end - primary_cue.start,
                primary_cue.end > time_offset + window_secs - Self::WINDOW_EDGE_SECS,
                &primary_cue.text,
                window_secs,
                window,
                audio::SAMPLE_RATE,
                guard_cfg,
            )
        {
            return Ok(None);
        }

        let retry_end = offset + SPARSE_RETRY_SAMPLES;
        let retry_window = &audio[offset..retry_end];
        let retry_secs = retry_window.len() as f32 / sample_rate;
        let retry_last = retry_end >= audio.len();
        let retry_measured =
            DecodedWindow::reported(decode_window(retry_window, options)?, time_offset, options);
        let retry_single = retry_measured.single_timestamp_ending;
        let (retry_decoded, retry_silent) = retry_measured.heard(options);
        if retry_silent || retry_decoded.segments.is_empty() {
            return Ok(None);
        }

        let (retry_kept, retry_seek) = Self::seek_window_segments(
            retry_decoded.segments,
            retry_secs,
            time_offset,
            retry_last,
            decoded_until,
        );
        let primary_units = inference::chunk_guards::count_speech_units(&primary_cue.text);
        if Self::total_speech_units(&retry_kept) > primary_units {
            Ok(Some((
                retry_kept,
                retry_seek,
                retry_window.len(),
                retry_last,
                retry_single,
            )))
        } else {
            Ok(None)
        }
    }

    /// Decodes the trailing slice after a standalone 20–30 s sparse retry (`#204`).
    fn decode_standalone_tail<W: Into<DecodedWindow>>(
        audio: &[f32],
        tail_offset: usize,
        retry_seek: f32,
        options: &TranscribeOptions,
        decode_window: &mut impl FnMut(&[f32], &TranscribeOptions) -> WhisperResult<W>,
    ) -> WhisperResult<Vec<Segment>> {
        if audio.len().saturating_sub(tail_offset) < audio::SAMPLE_RATE as usize / 2 {
            return Ok(Vec::new());
        }
        let sample_rate = audio::SAMPLE_RATE as f32;
        let tail = &audio[tail_offset..];
        let tail_time = tail_offset as f32 / sample_rate;
        let tail_secs = tail.len() as f32 / sample_rate;
        let tail_measured =
            DecodedWindow::reported(decode_window(tail, options)?, tail_time, options);
        let (tail_decoded, tail_silent) = tail_measured.heard(options);
        if tail_decoded.segments.is_empty() && (tail_silent || !tail_decoded.text.trim().is_empty())
        {
            return Ok(Self::untimed_cues(&tail_decoded.text, tail_secs, tail_time));
        }
        let (tail_kept, _) = Self::seek_window_segments(
            tail_decoded.segments,
            tail_secs,
            tail_time,
            true,
            retry_seek,
        );
        Ok(tail_kept)
    }

    /// Single-window path (`audio.len() <= CHUNK_SAMPLES`), including the bounded 20 s
    /// sparse-cue retry + tail decode for standalone 20–30 s clips (`#204`).
    fn transcribe_single_window<W: Into<DecodedWindow>>(
        audio: &[f32],
        options: &TranscribeOptions,
        guard_cfg: &inference::chunk_guards::ChunkGuardConfig,
        decode_window: &mut impl FnMut(&[f32], &TranscribeOptions) -> WhisperResult<W>,
    ) -> WhisperResult<TranscriptionResult> {
        let sample_rate = audio::SAMPLE_RATE as f32;
        let window = DecodedWindow::reported(decode_window(audio, options)?, 0.0, options);
        let (mut decoded, silent) = window.heard(options);
        let audio_secs = audio.len() as f32 / sample_rate;
        let timed_cues = decoded.segments.len();
        decoded.segments = if decoded.segments.is_empty() {
            Self::untimed_cues(&decoded.text, audio_secs, 0.0)
        } else {
            Self::place_window_segments(decoded.segments, audio_secs, 0.0)
        };
        if !silent && timed_cues == 1 && decoded.segments.len() == 1 {
            if let Some((mut all_segments, retry_seek, retry_len, _, retry_single)) =
                Self::try_sparse_window_retry(
                    audio,
                    0,
                    audio,
                    0.0,
                    0.0,
                    &decoded.segments[0],
                    options,
                    guard_cfg,
                    decode_window,
                )?
            {
                let tail_offset = Self::next_window_advance(
                    retry_len,
                    retry_seek.max(0.0) * sample_rate,
                    false,
                    retry_single,
                );
                let tail_kept = Self::decode_standalone_tail(
                    audio,
                    tail_offset,
                    retry_seek,
                    options,
                    decode_window,
                )?;
                all_segments.extend(tail_kept);
                let all_segments =
                    inference::chunk_guards::window_sanitize::sanitize_window_segments(
                        all_segments,
                        audio,
                        audio::SAMPLE_RATE,
                        guard_cfg,
                    );
                let text = Self::text_of(&all_segments);
                let segments = timestamps::split_long_segments(
                    &Self::stitch_segments(all_segments),
                    Self::MAX_SUBTITLE_SECS,
                );
                return Ok(TranscriptionResult {
                    text,
                    language: decoded.language,
                    segments,
                    profiling: None,
                });
            }
        }
        if decoded.segments.len() < timed_cues {
            decoded.text = Self::text_of(&decoded.segments);
        }
        Ok(decoded)
    }

    /// Transcribe audio of any length, one encoder window at a time, for
    /// `WhisperApr::transcribe` and `WhisperCuda::transcribe_gpu`. `decode_window`
    /// transcribes one window and returns its segments
    /// in window-local seconds.
    ///
    /// The CPU and the CUDA pipeline each used to have their own loop. The CPU copy
    /// was fixed for issues #84 and #105 and the CUDA copy was not: it kept a
    /// constant 30 s stride and lost the speech between the last closed segment
    /// and the window edge. There is one loop now, so there is one advance rule.
    ///
    /// The window is `CHUNK_SAMPLES` and not `CHUNK_SAMPLES + OVERLAP_SAMPLES`:
    /// the encoder accepts at most 1500 frames (30 s).
    ///
    /// When the final window ends with one closing time mark and under 1.0 s
    /// (`SINGLE_TIMESTAMP_TAIL_SAMPLES`) remains after it, no further window is
    /// decoded (#224). Every other case advances as before.
    ///
    /// Contract `timeline_coverage`, FALSIFY-CHUNKGAP-007..012.
    ///
    /// # Errors
    /// Returns the first error of `decode_window`; no partial transcript.
    #[provable_contracts_macros::contract(
        "whisper-chunk-advance-v1",
        equation = "timeline_coverage"
    )]
    pub(crate) fn transcribe_windows<W: Into<DecodedWindow>>(
        audio: &[f32],
        options: &TranscribeOptions,
        mut decode_window: impl FnMut(&[f32], &TranscribeOptions) -> WhisperResult<W>,
    ) -> WhisperResult<TranscriptionResult> {
        let _ = crate::decode_stats::validate_no_speech_thold(options.no_speech_thold)?;
        let guard_cfg = inference::chunk_guards::ChunkGuardConfig::default();
        let sample_rate = audio::SAMPLE_RATE as f32;

        // Audio that fits one window is decoded as it is. The decoder can still
        // claim 30 s of speech for a 2 s recording, so its cues are bounded too.
        // The text stays as the model wrote it unless bounding drops a cue or a
        // sparse edge-reaching cue triggers one bounded 20 s retry (#204).
        if audio.len() <= Self::CHUNK_SAMPLES {
            return Self::transcribe_single_window(audio, options, &guard_cfg, &mut decode_window);
        }

        // One language for the whole recording.
        let language = options.language.clone().unwrap_or_else(|| "en".to_string());
        let window_options = TranscribeOptions {
            language: Some(language.clone()),
            ..options.clone()
        };

        let mut all_segments: Vec<Segment> = Vec::new();
        // Absolute time (seconds) the timeline has reached: the end of the last
        // closed segment. Everything before it is emitted; the next window
        // decodes from here (#105).
        let mut decoded_until = 0.0_f32;

        let mut offset = 0;
        while offset < audio.len() {
            let window_end = (offset + Self::CHUNK_SAMPLES).min(audio.len());
            let window = &audio[offset..window_end];
            // Skip very short final windows (less than 0.5 seconds)
            if window.len() < audio::SAMPLE_RATE as usize / 2 {
                break;
            }

            let time_offset = offset as f32 / sample_rate;
            let decoded = decode_window(window, &window_options)?;
            let measured = DecodedWindow::reported(decoded, time_offset, &window_options);
            let single = measured.single_timestamp_ending;
            let (decoded, silent) = measured.heard(&window_options);

            // Settle this window onto the timeline: drop the audio the earlier
            // windows already emitted (the overlap), and hand a segment cut at
            // the window edge to the next window.
            let window_secs = window.len() as f32 / sample_rate;
            if decoded.segments.is_empty() && (silent || !decoded.text.trim().is_empty()) {
                // No timestamps or no speech, so no cue boundary to start again from:
                // the whole window is taken, and the next one starts where it ended.
                all_segments.extend(Self::untimed_cues(&decoded.text, window_secs, time_offset));
                offset = window_end;
                decoded_until = offset as f32 / sample_rate;
                continue;
            }
            let last = window_end >= audio.len();
            let (mut kept, mut seek) = Self::seek_window_segments(
                decoded.segments,
                window_secs,
                time_offset,
                last,
                decoded_until,
            );
            let mut used_window_len = window.len();
            let mut used_last = last;
            let mut used_single = single;

            // #204: If a single cue claims a long span to the window edge with
            // implausibly few words on active speech, retry once on a shorter
            // 20 s window and keep the retry only when it yields more words.
            if !silent && kept.len() == 1 {
                if let Some((retry_kept, retry_seek, retry_len, retry_last, retry_single)) =
                    Self::try_sparse_window_retry(
                        audio,
                        offset,
                        window,
                        time_offset,
                        decoded_until,
                        &kept[0],
                        &window_options,
                        &guard_cfg,
                        &mut decode_window,
                    )?
                {
                    kept = retry_kept;
                    seek = retry_seek;
                    used_window_len = retry_len;
                    used_last = retry_last;
                    used_single = retry_single;
                }
            }

            all_segments.extend(kept);

            // Advance to where the timeline now ends, never past what the
            // decode covered. A constant stride here is what dropped 8s and
            // 14s of speech in issue #84.
            let covered = (seek - time_offset).max(0.0) * sample_rate;
            decoded_until = seek;
            offset += Self::next_window_advance(used_window_len, covered, used_last, used_single);
        }

        let all_segments = inference::chunk_guards::window_sanitize::sanitize_window_segments(
            all_segments,
            audio,
            audio::SAMPLE_RATE,
            &guard_cfg,
        );
        // The text is the kept cues, so the two agree.
        let text = Self::text_of(&all_segments);
        // Merge overlapping segments, then split long ones at sentence
        // boundaries for proper subtitles.
        let segments = timestamps::split_long_segments(
            &Self::stitch_segments(all_segments),
            Self::MAX_SUBTITLE_SECS,
        );

        Ok(TranscriptionResult {
            text,
            language,
            segments,
            profiling: None,
        })
    }

    /// Cues for a window that was decoded without timestamps: its whole text over its
    /// whole length, split at sentence ends. The times inside it are estimates.
    fn untimed_cues(text: &str, window_secs: f32, time_offset: f32) -> Vec<Segment> {
        let text = text.trim();
        if text.is_empty() {
            return Vec::new();
        }
        let whole = Segment {
            start: time_offset,
            end: time_offset + window_secs,
            text: text.to_string(),
            tokens: vec![],
            words: vec![],
        };
        timestamps::split_long_segments(&[whole], Self::MAX_SUBTITLE_SECS)
    }

    /// Whether `ch` belongs to a CJK / full-width block where adjacent cues are
    /// joined without inserting an ASCII space (#229).
    const fn is_cjk_no_space_boundary(ch: char) -> bool {
        matches!(
            ch,
            '\u{3000}'..='\u{303F}' // CJK Symbols and Punctuation (。、「」『』)
            | '\u{3040}'..='\u{309F}' // Hiragana
            | '\u{30A0}'..='\u{30FF}' // Katakana
            | '\u{31F0}'..='\u{31FF}' // Katakana Phonetic Extensions
            | '\u{3400}'..='\u{4DBF}' // CJK Unified Ideographs Extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
            | '\u{F900}'..='\u{FAFF}' // CJK Compatibility Ideographs
            | '\u{FF00}'..='\u{FFEF}' // Halfwidth and Fullwidth Forms (！？（）)
        )
    }

    /// Join the cue texts without inserting spaces between CJK cues while keeping
    /// a single space between Latin/non-CJK cues (#229).
    fn text_of(segments: &[Segment]) -> String {
        let mut out = String::new();
        for seg in segments {
            let piece = seg.text.trim();
            if piece.is_empty() {
                continue;
            }
            if !out.is_empty() {
                let prev_cjk = out
                    .chars()
                    .next_back()
                    .is_some_and(Self::is_cjk_no_space_boundary);
                let next_cjk = piece
                    .chars()
                    .next()
                    .is_some_and(Self::is_cjk_no_space_boundary);
                if !(prev_cjk || next_cjk) {
                    out.push(' ');
                }
            }
            out.push_str(piece);
        }
        out
    }

    /// Stitch per-window segments onto one timeline.
    ///
    /// Combines segments that overlap in time.
    #[must_use]
    pub fn stitch_segments(segments: Vec<Segment>) -> Vec<Segment> {
        if segments.is_empty() {
            return segments;
        }

        let mut merged: Vec<Segment> = Vec::with_capacity(segments.len());
        let mut current = segments[0].clone();

        for seg in segments.into_iter().skip(1) {
            // Only a real overlap is merged. Touching segments are separate cues;
            // merging them with a tolerance produced 39 s cues (#105).
            if seg.start < current.end {
                // Merge: extend end time and concatenate text
                current.end = current.end.max(seg.end);
                if !seg.text.is_empty() {
                    if !current.text.is_empty() {
                        current.text.push(' ');
                    }
                    current.text.push_str(&seg.text);
                }
                current.tokens.extend(seg.tokens);
                timestamps::word_timing::merge_words_monotonic(
                    &mut current.words,
                    seg.words,
                    current.start,
                    current.end,
                );
            } else {
                // No overlap: push current and start new
                merged.push(current);
                current = seg;
            }
        }

        // Don't forget the last segment
        merged.push(current);

        merged
    }

    /// Run a probed forward pass through the full pipeline
    ///
    /// Orchestrates: audio → ConvStem → Encoder → Decoder with activation
    /// probing at every checkpoint. For Moonshine models uses the probed
    /// path end-to-end; for Whisper models the probed path covers encoder
    /// and decoder boundaries.
    ///
    /// # Arguments
    /// * `audio` - Raw audio samples (mono, 16kHz)
    /// * `tokens` - Decoder input token IDs (e.g. SOT)
    /// * `probe` - Activation probe for recording snapshots
    ///
    /// # Returns
    /// Decoder logits [seq_len, n_vocab]
    ///
    /// # Errors
    /// Returns error if any pipeline stage fails
    pub fn forward_probed(
        &self,
        audio: &[f32],
        tokens: &[u32],
        probe: &mut crate::probe::ActivationProbe,
    ) -> WhisperResult<Vec<f32>> {
        // Compute audio features with probing
        let audio_features = match self.config.audio_frontend {
            model::AudioFrontend::MelFilterbank => {
                let mel = self.compute_mel(audio)?;
                self.encoder.forward_probed(&mel, probe)?
            }
            model::AudioFrontend::LearnedConv => {
                let stem = self
                    .conv_stem
                    .as_ref()
                    .ok_or_else(|| WhisperError::Model("Moonshine requires ConvStem".into()))?;
                let stem_out = stem.forward_probed(audio, probe)?;
                self.encoder.forward_probed(&stem_out, probe)?
            }
        };

        // Decode with probing
        self.decoder.forward_probed(tokens, &audio_features, probe)
    }

    /// Get the end-of-transcription token ID for the current model (#198).
    pub(crate) fn eot_token(&self) -> u32 {
        if self.config.model_family == format::ModelFamily::Moonshine {
            2 // SentencePiece EOS token
        } else {
            tokenizer::special_tokens::SpecialTokens::from_vocab_size(self.config.n_vocab as usize)
                .map_or(tokenizer::special_tokens::EOT, |s| s.eot)
        }
    }

    /// Compute mel spectrogram from audio
    ///
    /// Pads or truncates audio to exactly 30 seconds (480,000 samples at 16kHz)
    /// before computing mel spectrogram to match Whisper's expected input.
    /// The output is always exactly 3000 frames x 80 mel bins.
    pub fn compute_mel(&self, audio: &[f32]) -> WhisperResult<Vec<f32>> {
        let mel_fb = self.mel_filters.as_ref().ok_or_else(|| {
            WhisperError::Audio("mel filterbank not available (Moonshine model?)".into())
        })?;
        let mel = mel_fb
            .compute(&audio::pad_or_trim(audio, Self::CHUNK_SAMPLES))
            .map_err(|e| WhisperError::Audio(e.to_string()))?;

        // Mel spectrogram is computed as [frames, mels] = [3000, 80]
        // Our Conv1d expects (seq_len × in_channels) = (frames × mels)
        // which matches the mel layout, so no transpose needed
        Ok(mel)
    }

    /// Encode audio features (mel spectrogram -> encoder features)
    pub fn encode(&self, mel: &[f32]) -> WhisperResult<Vec<f32>> {
        // Use forward_mel to process mel spectrogram through conv frontend
        self.encoder.forward_mel(mel)
    }

    /// Encode with BrickProfiler instrumentation (WAPR-PROFILE-001 Gap 1)
    ///
    /// Records conv_frontend and per-block operator timing via trueno::BrickProfiler.
    /// Category breakdown available via `profiler.category_stats()` after this call.
    #[cfg(feature = "realizar-inference")]
    pub fn encode_profiled(
        &self,
        mel: &[f32],
        profiler: &mut trueno::BrickProfiler,
        tracer: Option<&mut realizar::InferenceTracer>,
    ) -> WhisperResult<Vec<f32>> {
        self.encoder.forward_mel_profiled(mel, profiler, tracer)
    }

    /// Encode with BrickProfiler instrumentation (WAPR-PROFILE-001 Gap 1)
    ///
    /// Version without InferenceTracer when realizar-inference feature is disabled.
    #[cfg(not(feature = "realizar-inference"))]
    pub fn encode_profiled(
        &self,
        mel: &[f32],
        profiler: &mut trueno::BrickProfiler,
    ) -> WhisperResult<Vec<f32>> {
        self.encoder.forward_mel_profiled(mel, profiler)
    }

    /// Get initial tokens for decoding
    ///
    /// Uses dynamic token lookup based on vocabulary size to support both
    /// English-only models (tiny.en, etc.) and multilingual models.
    fn get_initial_tokens(&self, language: &str, task: Task) -> Vec<u32> {
        // Moonshine: just BOS token (SentencePiece token 1)
        if self.config.model_family == format::ModelFamily::Moonshine {
            return vec![1]; // SentencePiece BOS
        }

        // Whisper: SOT + language + task tokens
        use tokenizer::special_tokens::{self, SpecialTokens};

        // Get correct special tokens for this model's vocabulary size
        let specials = SpecialTokens::for_vocab_size(self.config.n_vocab as usize);

        let mut tokens = vec![specials.sot];

        // Add language token (defaults to English if unknown)
        // For multilingual models, language tokens start at lang_base
        // For English-only models, we skip the language token
        if specials.is_multilingual {
            let lang_offset = special_tokens::language_offset(language).unwrap_or(0);
            tokens.push(specials.lang_base + lang_offset);
        }

        // Add task token
        match task {
            Task::Transcribe => tokens.push(specials.transcribe),
            Task::Translate => tokens.push(specials.translate),
        }

        // Timestamp mode: do NOT push no_timestamps token
        // This enables the decoder to produce <|t.tt|> timestamp tokens
        // which are needed for proper SRT/VTT segment timing

        tokens
    }

    /// Strip the decoder's initial prompt/control prefix before detokenization (#213).
    pub(crate) fn strip_initial_prefix(tokens: &[u32], initial_len: usize) -> &[u32] {
        let start = initial_len.min(tokens.len());
        &tokens[start..]
    }

    /// Prepend `<|startofprev|> + truncated_prompt` before a base SOT sequence (#213).
    pub(crate) fn prepend_prompt_tokens(
        mut base: Vec<u32>,
        prompt_tokens: &[u32],
        prev_token: u32,
        max_prompt: usize,
    ) -> Vec<u32> {
        if prompt_tokens.is_empty() || max_prompt == 0 {
            return base;
        }
        let truncated = if prompt_tokens.len() > max_prompt {
            &prompt_tokens[prompt_tokens.len() - max_prompt..]
        } else {
            prompt_tokens
        };
        let mut prefix = Vec::with_capacity(1 + truncated.len() + base.len());
        prefix.push(prev_token);
        prefix.extend_from_slice(truncated);
        prefix.append(&mut base);
        prefix
    }

    /// Register a hotword and its leading-space BPE variant (deduplicated) (#213).
    pub(crate) fn register_hotword_variants(
        booster: &mut crate::vocabulary::HotwordBooster,
        word: &str,
        encode_word: &impl Fn(&str) -> Option<Vec<u32>>,
    ) {
        let trimmed = word.trim();
        if trimmed.is_empty() {
            return;
        }
        let bare = encode_word(trimmed).filter(|t| !t.is_empty());
        let with_space = format!(" {trimmed}");
        let spaced = encode_word(&with_space).filter(|t| !t.is_empty());
        if let Some(ref b) = bare {
            booster.add_hotword_with_tokens_default(trimmed, b.clone());
        }
        if let Some(s) = spaced {
            if bare.as_ref() != Some(&s) {
                booster.add_hotword_with_tokens_default(trimmed, s);
            }
        }
    }

    /// Build initial tokens with optional prompt conditioning (WAPR-173, #213).
    ///
    /// When a prompt is provided, tokenizes it and prepends via the
    /// `<|startofprev|>` token to condition the decoder on domain vocabulary.
    fn build_initial_tokens(&self, language: &str, task: Task, prompt: Option<&str>) -> Vec<u32> {
        let tokens = self.get_initial_tokens(language, task);

        let prompt_text = match prompt {
            Some(p) if !p.is_empty() => p,
            _ => return tokens,
        };

        let prompt_tokens = match self.tokenizer.encode(prompt_text) {
            Ok(t) if !t.is_empty() => t,
            _ => return tokens,
        };

        let max_prompt = (self.config.n_text_ctx as usize / 2).min(224);
        let prev_token =
            tokenizer::special_tokens::SpecialTokens::for_vocab_size(self.config.n_vocab as usize)
                .prev;
        Self::prepend_prompt_tokens(tokens, &prompt_tokens, prev_token, max_prompt)
    }

    /// Detect language from audio
    ///
    /// Analyzes the first few seconds of audio to detect the spoken language.
    ///
    /// # Arguments
    /// * `audio` - Audio samples (mono, 16kHz, f32 normalized to [-1, 1])
    ///
    /// # Returns
    /// Language probabilities for detected languages
    ///
    /// # Errors
    /// Returns error if detection fails
    pub fn detect_language(&self, audio: &[f32]) -> WhisperResult<detection::LanguageProbs> {
        // 1. Compute mel spectrogram
        let mel = self.compute_mel(audio)?;

        // 2. Encode audio features
        let audio_features = self.encode(&mel)?;

        // 3. Create logits function
        let n_vocab = self.config.n_vocab as usize;
        let logits_fn = |tokens: &[u32]| -> WhisperResult<Vec<f32>> {
            let all_logits = self.decoder.forward(tokens, &audio_features)?;
            let seq_len = tokens.len();
            let last_start = (seq_len - 1) * n_vocab;

            if all_logits.len() >= last_start + n_vocab {
                Ok(all_logits[last_start..last_start + n_vocab].to_vec())
            } else {
                let mut padded = vec![f32::NEG_INFINITY; n_vocab];
                let available = all_logits.len().saturating_sub(last_start);
                if available > 0 {
                    padded[..available].copy_from_slice(&all_logits[last_start..]);
                }
                Ok(padded)
            }
        };

        // 4. Detect language
        let detector = detection::LanguageDetector::new();
        detector.detect(logits_fn)
    }

    /// Timestamped segments from the token stream. Empty when the decoder emitted no
    /// timestamps: `transcribe_windows` then makes the cues from the text.
    pub(crate) fn segments_from_tokens(
        tokens: &[u32],
        specials: &tokenizer::special_tokens::SpecialTokens,
        decode: impl Fn(&[u32]) -> Option<String>,
    ) -> Vec<Segment> {
        if timestamps::has_timestamps_with_specials(tokens, specials) {
            timestamps::extract_segments_with_specials(tokens, specials, decode)
        } else {
            Vec::new()
        }
    }

    /// Decode tokens from audio features
    ///
    /// Uses KV cache for O(n) incremental decoding instead of O(n²) full recomputation.
    fn decode(
        &self,
        audio_features: &[f32],
        initial_tokens: &[u32],
        options: &TranscribeOptions,
    ) -> WhisperResult<(Vec<u32>, WindowStats)> {
        Self::decode_features(
            &self.decoder,
            &self.config,
            self.eot_token(),
            |word| self.tokenizer.encode(word).ok(),
            audio_features,
            initial_tokens,
            options,
        )
    }

    /// Build a hotword booster from text hotwords (WAPR-170, #213).
    pub(crate) fn build_hotword_booster(
        hotwords: &[String],
        encode_word: impl Fn(&str) -> Option<Vec<u32>>,
    ) -> Option<crate::vocabulary::HotwordBooster> {
        if hotwords.is_empty() {
            return None;
        }
        let mut booster = crate::vocabulary::HotwordBooster::new();
        for word in hotwords {
            Self::register_hotword_variants(&mut booster, word, &encode_word);
        }
        (!booster.is_empty()).then_some(booster)
    }

    /// Single-hypothesis incremental token-generation loop shared by CPU and CUDA
    /// pipelines (whisper.apr#103, #206).
    ///
    /// `step_token(token, need_logits)` advances the decoder state by one token and
    /// returns `Ok(Some(logits))` when `need_logits` is true, or `Ok(None)` when the
    /// caller only needs the KV cache updated (intermediate prompt/prefill tokens).
    pub(crate) fn decode_features_with_stepper<F>(
        config: &model::ModelConfig,
        eot: u32,
        hotword_booster: Option<&crate::vocabulary::HotwordBooster>,
        initial_tokens: &[u32],
        options: &TranscribeOptions,
        step_token: F,
    ) -> WhisperResult<(Vec<u32>, WindowStats)>
    where
        F: FnMut(u32, bool) -> WhisperResult<Option<Vec<f32>>>,
    {
        use std::cell::RefCell;

        let n_vocab = config.n_vocab as usize;
        let max_tokens = config.n_text_ctx as usize;

        let whisper_specials = (config.model_family != format::ModelFamily::Moonshine)
            .then(|| tokenizer::special_tokens::SpecialTokens::from_vocab_size(n_vocab))
            .flatten();
        let suppressor = inference::WhisperTokenSuppressor::new()
            .with_timestamp_suppression(false)
            .with_vocab_size(n_vocab);

        let recorder = RefCell::new(StatsRecorder::new(n_vocab));
        let processed = RefCell::new(0usize);
        let stepper = RefCell::new(step_token);

        let apply_post_processors = |tokens: &[u32], logits: &mut [f32]| {
            suppressor.apply(logits);

            if let Some(specials) = whisper_specials {
                Self::apply_timestamp_rules_with_specials(
                    logits,
                    tokens,
                    initial_tokens.len(),
                    &specials,
                );
            }

            if let Some(booster) = hotword_booster {
                let generated_ctx = Self::strip_initial_prefix(tokens, initial_tokens.len());
                booster.apply_bias(logits, generated_ctx);
            }

            Self::suppress_repetitions(logits, tokens, eot, n_vocab, options.repetition_penalty);
        };

        let logits_fn = |tokens: &[u32]| -> WhisperResult<Vec<f32>> {
            let seq_len = tokens.len();
            let already_processed = *processed.borrow();
            recorder
                .borrow_mut()
                .chose_last(tokens, initial_tokens.len());

            // Process only the tokens we haven't seen yet; skip the expensive
            // vocab projection for intermediate prompt tokens whose logits are unused.
            let mut logits = vec![f32::NEG_INFINITY; n_vocab];
            let end = seq_len.min(tokens.len());
            let start = already_processed.min(end);
            let pending = &tokens[start..end];
            let pending_len = pending.len();

            for (idx, &token) in pending.iter().enumerate() {
                let need_logits =
                    idx + 1 == pending_len || recorder.borrow().needs_raw_logits(token);
                let maybe_logits = (stepper.borrow_mut())(token, need_logits)?;
                if need_logits {
                    logits = maybe_logits.ok_or_else(|| {
                        WhisperError::Inference(
                            "decoder stepper returned None when logits were requested".into(),
                        )
                    })?;
                    recorder.borrow_mut().fed(token, &logits);
                }
            }

            *processed.borrow_mut() = seq_len;

            apply_post_processors(tokens, &mut logits);
            recorder.borrow_mut().offered(&logits, tokens.len());

            Ok(logits)
        };

        let tokens = match options.strategy {
            DecodingStrategy::Greedy | DecodingStrategy::BeamSearch { .. } => {
                let decoder = inference::GreedyDecoder::new(max_tokens);
                decoder.decode(logits_fn, initial_tokens, eot)
            }
            DecodingStrategy::Sampling { temperature, .. } => {
                let decoder =
                    inference::GreedyDecoder::new(max_tokens).with_temperature(temperature);
                decoder.decode(logits_fn, initial_tokens, eot)
            }
        }?;

        let mut recorder = recorder.into_inner();
        recorder.chose_last(&tokens, initial_tokens.len());
        let stats = recorder.stats(false);
        Ok((tokens, stats))
    }

    /// The one token-generation loop, shared by the CPU and CUDA pipelines
    /// (whisper.apr#103: a second loop in the CUDA path returned empty text).
    pub(crate) fn decode_features(
        model_decoder: &model::Decoder,
        config: &model::ModelConfig,
        eot: u32,
        encode_word: impl Fn(&str) -> Option<Vec<u32>>,
        audio_features: &[f32],
        initial_tokens: &[u32],
        options: &TranscribeOptions,
    ) -> WhisperResult<(Vec<u32>, WindowStats)> {
        let n_vocab = config.n_vocab as usize;
        let max_tokens = config.n_text_ctx as usize;

        // Build hotword booster from text hotwords (WAPR-170, #213)
        let hotword_booster = Self::build_hotword_booster(&options.hotwords, &encode_word);

        if let DecodingStrategy::BeamSearch {
            beam_size,
            temperature,
            patience,
        } = options.strategy
        {
            let whisper_specials = (config.model_family != format::ModelFamily::Moonshine)
                .then(|| tokenizer::special_tokens::SpecialTokens::from_vocab_size(n_vocab))
                .flatten();
            let suppressor = inference::WhisperTokenSuppressor::new()
                .with_timestamp_suppression(false)
                .with_vocab_size(n_vocab);
            let apply_post_processors = |tokens: &[u32], logits: &mut [f32]| {
                suppressor.apply(logits);
                if let Some(specials) = whisper_specials {
                    Self::apply_timestamp_rules_with_specials(
                        logits,
                        tokens,
                        initial_tokens.len(),
                        &specials,
                    );
                }
                if let Some(ref booster) = hotword_booster {
                    let generated_ctx = Self::strip_initial_prefix(tokens, initial_tokens.len());
                    booster.apply_bias(logits, generated_ctx);
                }
                Self::suppress_repetitions(
                    logits,
                    tokens,
                    eot,
                    n_vocab,
                    options.repetition_penalty,
                );
            };
            let mut recorder = StatsRecorder::new(n_vocab);
            let outcome = Self::decode_beam_with_state(
                model_decoder,
                audio_features,
                initial_tokens,
                eot,
                n_vocab,
                max_tokens,
                beam_size,
                temperature,
                patience,
                &mut recorder,
                apply_post_processors,
            )?;
            return Ok((
                outcome.tokens,
                recorder.stats_with_avg_logprob(outcome.avg_logprob),
            ));
        }

        if matches!(options.strategy, DecodingStrategy::Greedy) {
            if let Some(draft_tokens) = options
                .draft_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .and_then(&encode_word)
                .filter(|v| !v.is_empty())
            {
                let whisper_specials = (config.model_family != format::ModelFamily::Moonshine)
                    .then(|| tokenizer::special_tokens::SpecialTokens::from_vocab_size(n_vocab))
                    .flatten();
                let suppressor = inference::WhisperTokenSuppressor::new()
                    .with_timestamp_suppression(false)
                    .with_vocab_size(n_vocab);
                let apply_post_processors = |tokens: &[u32], logits: &mut [f32]| {
                    suppressor.apply(logits);
                    if let Some(specials) = whisper_specials {
                        Self::apply_timestamp_rules_with_specials(
                            logits,
                            tokens,
                            initial_tokens.len(),
                            &specials,
                        );
                    }
                    if let Some(ref booster) = hotword_booster {
                        let generated_ctx =
                            Self::strip_initial_prefix(tokens, initial_tokens.len());
                        booster.apply_bias(logits, generated_ctx);
                    }
                    Self::suppress_repetitions(
                        logits,
                        tokens,
                        eot,
                        n_vocab,
                        options.repetition_penalty,
                    );
                };
                let mut recorder = StatsRecorder::new(n_vocab);
                let tokens = Self::decode_greedy_with_script_draft(
                    model_decoder,
                    audio_features,
                    initial_tokens,
                    &draft_tokens,
                    eot,
                    max_tokens,
                    &mut recorder,
                    apply_post_processors,
                )?;
                return Ok((tokens, recorder.stats(false)));
            }
        }

        // Single-hypothesis incremental KV cache (O(n) instead of O(n²))
        let mut cache = model_decoder.create_kv_cache();
        // Pre-allocate decoder scratch buffers (PMAT-014 O1)
        let mut scratch = model_decoder.create_decoder_scratch();

        Self::decode_features_with_stepper(
            config,
            eot,
            hotword_booster.as_ref(),
            initial_tokens,
            options,
            |token, need_logits| {
                if need_logits {
                    let logits = model_decoder.forward_one_with_scratch(
                        token,
                        audio_features,
                        &mut cache,
                        &mut scratch,
                    )?;
                    Ok(Some(logits))
                } else {
                    model_decoder.forward_one_cache_only(
                        token,
                        audio_features,
                        &mut cache,
                        &mut scratch,
                    )?;
                    Ok(None)
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_beam_with_state<P>(
        model_decoder: &model::Decoder,
        audio_features: &[f32],
        initial_tokens: &[u32],
        eot: u32,
        n_vocab: usize,
        max_tokens: usize,
        beam_size: usize,
        temperature: f32,
        patience: f32,
        recorder: &mut StatsRecorder,
        mut apply_post_processors: P,
    ) -> WhisperResult<inference::BeamSearchOutcome>
    where
        P: FnMut(&[u32], &mut [f32]),
    {
        #[derive(Clone)]
        struct BeamHypothesisState {
            cache: model::DecoderKVCache,
            processed: usize,
        }

        let initial_state = BeamHypothesisState {
            cache: model_decoder.create_kv_cache(),
            processed: 0,
        };
        let mut scratch = model_decoder.create_decoder_scratch();
        let decoder = inference::BeamSearchDecoder::new(beam_size, max_tokens)
            .with_temperature(temperature)
            .with_patience(patience);

        decoder.decode_with_state_outcome(
            initial_state,
            |tokens, state| {
                if tokens.is_empty() {
                    return Ok(vec![f32::NEG_INFINITY; n_vocab]);
                }
                let mut logits = vec![f32::NEG_INFINITY; n_vocab];
                let pending = tokens.get(state.processed..).unwrap_or(&[]);
                let pending_len = pending.len();
                for (idx, &token) in pending.iter().enumerate() {
                    let need_logits = idx + 1 == pending_len || recorder.needs_raw_logits(token);
                    if need_logits {
                        logits = model_decoder.forward_one_with_scratch(
                            token,
                            audio_features,
                            &mut state.cache,
                            &mut scratch,
                        )?;
                        recorder.fed(token, &logits);
                    } else {
                        model_decoder.forward_one_cache_only(
                            token,
                            audio_features,
                            &mut state.cache,
                            &mut scratch,
                        )?;
                    }
                }
                state.processed = tokens.len();
                apply_post_processors(tokens, &mut logits);
                Ok(logits)
            },
            initial_tokens,
            eot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_greedy_with_script_draft<P>(
        model_decoder: &model::Decoder,
        audio_features: &[f32],
        initial_tokens: &[u32],
        draft_tokens: &[u32],
        eot: u32,
        max_tokens: usize,
        recorder: &mut StatsRecorder,
        mut apply_post_processors: P,
    ) -> WhisperResult<Vec<u32>>
    where
        P: FnMut(&[u32], &mut [f32]),
    {
        let mut cache = model_decoder.create_kv_cache();
        let mut scratch = model_decoder.create_decoder_scratch();
        let mut scratch_prefix = Vec::with_capacity(max_tokens);
        let mut step_lps: Vec<Option<f32>> = vec![None; max_tokens];

        let verifier =
            inference::ScriptDraftDecoder::new(inference::ScriptDraftConfig::new(max_tokens));
        let res = verifier.decode(
            |accepted_prefix, chunk| {
                let target_cached = accepted_prefix.len() - 1;
                cache.truncate(target_cached);
                while cache.seq_len() < target_cached {
                    let tok = accepted_prefix[cache.seq_len()];
                    if recorder.needs_raw_logits(tok) {
                        let raw = model_decoder.forward_one_with_scratch(
                            tok,
                            audio_features,
                            &mut cache,
                            &mut scratch,
                        )?;
                        recorder.fed(tok, &raw);
                    } else {
                        model_decoder.forward_one_cache_only(
                            tok,
                            audio_features,
                            &mut cache,
                            &mut scratch,
                        )?;
                    }
                }

                scratch_prefix.clear();
                scratch_prefix.extend_from_slice(accepted_prefix);

                let mut rows = Vec::with_capacity(chunk.len() + 1);
                let last_accepted = accepted_prefix[target_cached];
                let mut first = model_decoder.forward_one_with_scratch(
                    last_accepted,
                    audio_features,
                    &mut cache,
                    &mut scratch,
                )?;
                recorder.fed(last_accepted, &first);
                apply_post_processors(&scratch_prefix, &mut first);
                if let Some(slot) = step_lps.get_mut(scratch_prefix.len()) {
                    let chosen = inference::ScriptDraftDecoder::argmax(&first);
                    *slot = crate::decode_stats::logprob(&first, chosen);
                }
                rows.push(first);

                for &draft_tok in chunk {
                    let mut logits = model_decoder.forward_one_with_scratch(
                        draft_tok,
                        audio_features,
                        &mut cache,
                        &mut scratch,
                    )?;
                    recorder.fed(draft_tok, &logits);
                    scratch_prefix.push(draft_tok);
                    apply_post_processors(&scratch_prefix, &mut logits);
                    if let Some(slot) = step_lps.get_mut(scratch_prefix.len()) {
                        let chosen = inference::ScriptDraftDecoder::argmax(&logits);
                        *slot = crate::decode_stats::logprob(&logits, chosen);
                    }
                    rows.push(logits);
                }
                Ok(rows)
            },
            initial_tokens,
            draft_tokens,
            eot,
        )?;

        for pos in initial_tokens.len()..res.tokens.len() {
            if let Some(lp) = step_lps.get(pos).copied().flatten() {
                recorder.add_logprob(lp);
            }
        }
        Ok(res.tokens)
    }

    /// Apply n-gram repetition suppression to logits
    ///
    /// The per-token penalty and trigram block run only when `legacy_penalty`
    /// is set (#107). Forced EOT on degenerate 4-gram loops and the unigram
    /// frequency cap always run.
    /// Whisper `ApplyTimestampRules` (and `SuppressBlank`) on one step's logits (#106).
    ///
    /// Uses the v2 (51865) `TIMESTAMP_BASE` constant for backwards compatibility.
    /// Prefer [`Self::apply_timestamp_rules_with_specials`] so large-v3/turbo (51866)
    /// and English-only (51864) models use their own `timestamp_base` (#188).
    pub fn apply_timestamp_rules(
        logits: &mut [f32],
        tokens: &[u32],
        sample_begin: usize,
        eot: u32,
    ) {
        Self::apply_timestamp_rules_with_base(
            logits,
            tokens,
            sample_begin,
            eot,
            tokenizer::special_tokens::TIMESTAMP_BASE,
        );
    }

    /// Whisper `ApplyTimestampRules` (and `SuppressBlank`) using the model's
    /// vocabulary-specific [`tokenizer::special_tokens::SpecialTokens`] (#106, #188).
    pub fn apply_timestamp_rules_with_specials(
        logits: &mut [f32],
        tokens: &[u32],
        sample_begin: usize,
        specials: &tokenizer::special_tokens::SpecialTokens,
    ) {
        Self::apply_timestamp_rules_with_base(
            logits,
            tokens,
            sample_begin,
            specials.eot,
            specials.timestamp_base,
        );
    }

    fn apply_timestamp_rules_with_base(
        logits: &mut [f32],
        tokens: &[u32],
        sample_begin: usize,
        eot: u32,
        timestamp_base: u32,
    ) {
        const MAX_INITIAL_TIMESTAMP_IDX: usize = 50; // 1.00 s at 0.02 s per index
        const SPACE_TOKEN: usize = 220;

        let ts_base = timestamp_base as usize;
        let eot = eot as usize;
        let n = logits.len();
        if ts_base >= n || eot >= ts_base {
            return;
        }
        let seq = tokens.get(sample_begin..).unwrap_or(&[]);
        let is_ts = |t: u32| t as usize >= ts_base;
        let last_is_ts = seq.last().is_some_and(|&t| is_ts(t));
        let penult_is_ts = seq.len() < 2 || is_ts(seq[seq.len() - 2]);

        // Timestamps come in pairs: a lone one is followed by a timestamp or
        // EOT, a pair by text.
        if last_is_ts {
            if penult_is_ts {
                logits[ts_base..].fill(f32::NEG_INFINITY);
            } else {
                logits[..eot].fill(f32::NEG_INFINITY);
            }
        }

        // First step: a timestamp no later than 1.00 s, and no blank or EOT.
        if seq.is_empty() {
            logits[..ts_base].fill(f32::NEG_INFINITY);
            let max_initial_end = (ts_base + MAX_INITIAL_TIMESTAMP_IDX + 1).min(n);
            logits[max_initial_end..].fill(f32::NEG_INFINITY);
            logits[eot] = f32::NEG_INFINITY;
            if SPACE_TOKEN < n {
                logits[SPACE_TOKEN] = f32::NEG_INFINITY;
            }
        }

        // Timestamps never go backwards.
        if let Some(last_ts) = seq.iter().rev().copied().find(|&t| is_ts(t)) {
            let last_ts = last_ts as usize;
            let lower = if last_is_ts && !penult_is_ts {
                last_ts
            } else {
                last_ts + 1
            };
            logits[ts_base..lower.min(n)].fill(f32::NEG_INFINITY);
        }

        // When the timestamps together beat the best text/EOT token, the step
        // is a timestamp.
        let ts_mass = log_sum_exp(&logits[ts_base..]);
        let best_text = logits[..=eot]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if ts_mass > best_text {
            logits[..ts_base].fill(f32::NEG_INFINITY);
        }
    }

    fn suppress_repetitions(
        logits: &mut [f32],
        tokens: &[u32],
        eot_id: u32,
        n_vocab: usize,
        legacy_penalty: bool,
    ) {
        // Filter to only text tokens (exclude special tokens)
        // Whisper BPE: text tokens are < EOT (50257); specials are >= EOT
        // SentencePiece (Moonshine): text tokens are > EOS (2); specials are 0=unk,1=BOS,2=EOS
        let text_tokens: Vec<u32> = if eot_id <= 3 {
            tokens.iter().copied().filter(|&t| t > eot_id).collect()
        } else {
            tokens.iter().copied().filter(|&t| t < eot_id).collect()
        };

        if legacy_penalty {
            // Token-level penalty: penalize recently-seen tokens
            let window_start = text_tokens.len().saturating_sub(50);
            for &prev_tok in &text_tokens[window_start..] {
                if (prev_tok as usize) < n_vocab {
                    logits[prev_tok as usize] -= 2.0;
                }
            }

            // Trigram blocking: if (prev2, prev1, X) already appeared, suppress X
            if text_tokens.len() >= 3 {
                let prev2 = text_tokens[text_tokens.len() - 2];
                let prev1 = text_tokens[text_tokens.len() - 1];
                for w in text_tokens[..text_tokens.len() - 2].windows(3) {
                    if w[0] == prev2 && w[1] == prev1 && (w[2] as usize) < n_vocab {
                        logits[w[2] as usize] -= 10.0;
                    }
                }
            }
        }

        Self::suppress_degenerate_loops(logits, &text_tokens, eot_id, n_vocab);
    }

    /// Detect and suppress degenerate repetition loops (4-gram and unigram frequency)
    fn suppress_degenerate_loops(
        logits: &mut [f32],
        text_tokens: &[u32],
        eot_id: u32,
        n_vocab: usize,
    ) {
        // Force EOT if any 4-gram repeats 3+ times
        if text_tokens.len() >= 12 {
            let mut fourgram_counts = std::collections::HashMap::<[u32; 4], u32>::new();
            for w in text_tokens.windows(4) {
                *fourgram_counts.entry([w[0], w[1], w[2], w[3]]).or_insert(0) += 1;
            }
            if fourgram_counts.values().any(|&c| c >= 3) && (eot_id as usize) < n_vocab {
                logits[eot_id as usize] = 100.0;
                return;
            }
        }

        // Unigram frequency cap: suppress tokens dominating recent output
        if text_tokens.len() >= 80 {
            let window = &text_tokens[text_tokens.len() - 80..];
            let mut freq = std::collections::HashMap::<u32, u32>::new();
            for &t in window {
                *freq.entry(t).or_insert(0) += 1;
            }
            for (&tok, &count) in &freq {
                if count >= 8 && (tok as usize) < n_vocab {
                    logits[tok as usize] -= (count as f32 - 7.0) * 3.0;
                }
            }
            if freq.len() as f32 / 80.0 < 0.35 && (eot_id as usize) < n_vocab {
                logits[eot_id as usize] = 100.0;
            }
        }
    }

    /// Set resampler for non-16kHz audio
    ///
    /// # Errors
    /// Returns error if resampler creation fails
    pub fn set_resampler(&mut self, input_rate: u32) -> WhisperResult<()> {
        if input_rate == audio::SAMPLE_RATE {
            self.resampler = None;
        } else {
            self.resampler = Some(audio::SincResampler::new(input_rate, audio::SAMPLE_RATE)?);
        }
        Ok(())
    }

    /// Resample audio if needed
    ///
    /// # Errors
    /// Returns error if resampling fails
    pub fn resample(&self, audio: &[f32]) -> WhisperResult<Vec<f32>> {
        self.resampler
            .as_ref()
            .map_or_else(|| Ok(audio.to_vec()), |resampler| resampler.resample(audio))
    }

    /// Get the tokenizer
    #[must_use]
    pub const fn tokenizer(&self) -> &tokenizer::Tokenizer {
        &self.tokenizer
    }

    /// Get estimated memory usage in bytes
    #[must_use]
    pub fn memory_size(&self) -> usize {
        // Rough estimate based on model parameters
        let params = match self.config.model_type {
            ModelType::Tiny | ModelType::TinyEn => 39_000_000,
            ModelType::Base | ModelType::BaseEn => 74_000_000,
            ModelType::Small | ModelType::SmallEn => 244_000_000,
            ModelType::Medium | ModelType::MediumEn => 769_000_000,
            ModelType::Large | ModelType::LargeV1 | ModelType::LargeV2 | ModelType::LargeV3 => {
                1_550_000_000
            }
            ModelType::LargeV3Turbo => 809_000_000,
        };
        params * 4 // 4 bytes per f32 parameter
    }

    /// Check if model has trained weights loaded
    ///
    /// Returns true if weights have been loaded via `load_from_apr`,
    /// false if using default/uninitialized weights from `from_config`.
    #[must_use]
    pub fn has_weights(&self) -> bool {
        self.weights_loaded
    }

    /// Load model weights from .apr file bytes
    ///
    /// Loads weights into encoder and decoder from an .apr format file.
    ///
    /// # Arguments
    /// * `data` - Raw .apr file bytes
    ///
    /// # Returns
    /// A new WhisperApr instance with loaded weights
    ///
    /// # Errors
    /// Returns error if file format is invalid or weights cannot be loaded
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let data = std::fs::read("model.apr")?;
    /// let whisper = WhisperApr::load_from_apr(&data)?;
    /// ```
    pub fn load_from_apr(data: &[u8]) -> WhisperResult<Self> {
        Self::load_from_apr_with_progress(data, &mut progress::null_callback)
    }

    /// Load model weights from .apr file bytes with progress callback
    ///
    /// Loads weights into encoder and decoder from an .apr format file,
    /// reporting progress via the callback.
    ///
    /// # Arguments
    /// * `data` - Raw .apr file bytes
    /// * `callback` - Progress callback function
    ///
    /// # Returns
    /// A new WhisperApr instance with loaded weights
    ///
    /// # Errors
    /// Returns error if file format is invalid or weights cannot be loaded
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let data = std::fs::read("model.apr")?;
    /// let whisper = WhisperApr::load_from_apr_with_progress(&data, &mut |p| {
    ///     println!("{}% - {}", p.percent(), p.display_message());
    /// })?;
    /// ```
    pub fn load_from_apr_with_progress(
        data: &[u8],
        callback: progress::ProgressCallback<'_>,
    ) -> WhisperResult<Self> {
        // Create progress tracker for model loading phases
        let mut tracker = progress::ProgressTracker::model_loading();

        // Phase 1: Parsing header
        callback(&tracker.to_progress());
        #[cfg(feature = "std")]
        if data.starts_with(format::parakeet_apr_io::PARAKEET_APR_MAGIC) {
            let parakeet =
                model::transducer::parakeet_runtime::ParakeetTdtModel::load_from_apr(data)
                    .map_err(|e| error::WhisperError::Format(e.to_string()))?;
            let mut shell = Self::from_config(model::ModelConfig::tiny());
            shell.weights_loaded = true;
            shell.parakeet = Some(Box::new(parakeet));
            tracker.complete();
            callback(&tracker.to_progress());
            return Ok(shell);
        }
        // #94 + checksum: refuse v1 by version and a corrupt trailer before parsing.
        format::precheck_apr_bytes(data)?;
        let reader = format::AprV2ReaderRef::from_bytes(data)
            .map_err(|e| error::WhisperError::Format(e.to_string()))?;
        let config = format::metadata_to_model_config(reader.metadata());
        tracker.next_phase();

        let is_f16 = reader
            .tensor_names()
            .iter()
            .find(|n| n.ends_with(".weight") && !n.starts_with("__"))
            .and_then(|n| reader.get_tensor(n))
            .map_or(false, |t| t.dtype == format::TensorDType::F16);

        // Phase 2: Loading encoder
        callback(&tracker.to_progress());
        let mut encoder = model::Encoder::new_unloaded(&config);
        if is_f16 {
            Self::load_encoder_weights_f16(&reader, &mut encoder, &mut tracker, callback);
        } else {
            Self::load_encoder_weights(&reader, &mut encoder, &mut tracker, callback);
        }
        // Finalize encoder - cache transposed weights for fast forward
        // (For fp16 models, encoder weights are loaded as f32 via dequant — finalize still needed)
        encoder.finalize_weights();
        tracker.next_phase();

        // Phase 3: Loading decoder
        callback(&tracker.to_progress());
        let mut decoder = model::Decoder::new_unloaded(&config);
        if is_f16 {
            // fp16 model: load decoder weights as raw fp16 u16 for fast inference
            Self::load_decoder_weights_f16(&reader, &mut decoder, &mut tracker, callback);
        } else {
            Self::load_decoder_weights(&reader, &mut decoder, &mut tracker, callback);
            // Convert decoder f32 weights to fp16 — halves memory bandwidth for
            // memory-bound single-token inference and enables fused QKV projection
            decoder.convert_to_f16();
        }
        // Finalize decoder once — cache transposed embeddings + fuse QKV for fast inference
        decoder.finalize_weights();
        tracker.next_phase();

        // Phase 4: Loading vocabulary
        callback(&tracker.to_progress());
        // Moonshine uses SentencePiece, Whisper uses BPE
        let tokenizer = Self::build_tokenizer(&config, &reader);
        tracker.next_phase();

        // Phase 5: Initializing audio frontend
        callback(&tracker.to_progress());
        let (mel_filters, conv_stem) = match config.audio_frontend {
            model::AudioFrontend::MelFilterbank => {
                let mel_config = audio::MelConfig {
                    n_mels: config.n_mels as usize,
                    ..audio::MelConfig::whisper()
                };
                let mf = Self::read_mel_filterbank(&reader).map_or_else(
                    || audio::MelFilterbank::new(&mel_config),
                    |fb| audio::MelFilterbank::from_filters(fb.data, &mel_config),
                );
                (Some(mf), None)
            }
            model::AudioFrontend::LearnedConv => {
                let d_model = config.n_audio_state as usize;
                let mut stem = audio::ConvStem::new(d_model);
                Self::load_conv_stem_weights(&reader, &mut stem);
                (None, Some(stem))
            }
        };
        tracker.complete();
        callback(&tracker.to_progress());

        Ok(Self {
            config,
            encoder,
            decoder,
            tokenizer,
            mel_filters,
            conv_stem,
            resampler: None,
            weights_loaded: true,
            #[cfg(feature = "std")]
            parakeet: None,
        })
    }

    /// Build tokenizer from APR reader and config
    fn build_tokenizer(
        config: &model::ModelConfig,
        reader: &format::AprV2ReaderRef<'_>,
    ) -> tokenizer::Tokenizer {
        if config.model_family == format::ModelFamily::Moonshine {
            let mut sp = tokenizer::SentencePieceTokenizer::moonshine_default();
            if let Some(vocab) = Self::read_vocabulary(reader) {
                Self::populate_sentencepiece(&mut sp, &vocab);
            }
            tokenizer::Tokenizer::SentencePiece(sp)
        } else {
            tokenizer::Tokenizer::Bpe(Self::read_vocabulary(reader).map_or_else(
                tokenizer::BpeTokenizer::with_base_tokens,
                tokenizer::BpeTokenizer::from_vocabulary,
            ))
        }
    }

    /// Read vocabulary from __vocab__ tensor
    fn read_vocabulary(reader: &format::AprV2ReaderRef<'_>) -> Option<tokenizer::Vocabulary> {
        let raw = reader.get_tensor_data("__vocab__")?;
        tokenizer::Vocabulary::from_bytes(raw)
    }

    /// Read mel filterbank from __mel_filters__ tensor
    fn read_mel_filterbank(
        reader: &format::AprV2ReaderRef<'_>,
    ) -> Option<format::MelFilterbankData> {
        let data = reader.get_tensor_as_f32("__mel_filters__")?;
        let entry = reader.get_tensor("__mel_filters__")?;
        let shape = &entry.shape;
        if shape.len() == 2 {
            Some(format::MelFilterbankData::new(
                shape[0] as u32,
                shape[1] as u32,
                data,
            ))
        } else {
            None
        }
    }

    /// Load tensor as raw fp16 u16 bit patterns (only when stored as `TensorDType::F16`).
    fn load_f16_raw(reader: &format::AprV2ReaderRef<'_>, name: &str) -> Option<Vec<u16>> {
        let entry = reader.get_tensor(name)?;
        if entry.dtype != format::TensorDType::F16 {
            return None;
        }
        let raw = reader.get_tensor_data(name)?;
        Some(
            raw.chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect(),
        )
    }

    /// Dequantize a raw fp16 slice into an owned `Vec<f32>` (parallel for large tensors).
    fn dequant_f16_to_f32_vec(f16_data: &[u16]) -> Vec<f32> {
        let mut out = vec![0.0_f32; f16_data.len()];
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        if f16_data.len() >= 65_536 {
            use rayon::prelude::*;
            out.par_chunks_mut(4096)
                .zip(f16_data.par_chunks(4096))
                .for_each(|(dst, src)| crate::simd::dequant_f16_row(src, dst));
            return out;
        }
        crate::simd::dequant_f16_row(f16_data, &mut out);
        out
    }

    /// Populate SentencePiece tokenizer from APR vocabulary
    fn populate_sentencepiece(
        sp: &mut tokenizer::SentencePieceTokenizer,
        vocab: &tokenizer::Vocabulary,
    ) {
        for id in 0..vocab.len() as u32 {
            if let Some(bytes) = vocab.get_bytes(id) {
                if let Ok(piece) = core::str::from_utf8(bytes) {
                    if !piece.is_empty() {
                        sp.add_piece(id, piece);
                    }
                }
            }
        }
    }

    /// Load encoder weights from .apr reader
    fn load_encoder_weights(
        reader: &format::AprV2ReaderRef<'_>,
        encoder: &mut model::Encoder,
        tracker: &mut progress::ProgressTracker,
        callback: progress::ProgressCallback<'_>,
    ) {
        let n_layers = encoder.n_layers();

        // Load convolutional frontend weights (Whisper only; Moonshine uses learned conv stem)
        if let Some(conv_frontend) = encoder.conv_frontend_mut() {
            // Conv1: mel -> hidden (n_mels x d_model with kernel_size=3)
            if let Some(weight) = reader.get_tensor_as_f32("encoder.conv1.weight") {
                let target = conv_frontend.conv1.weight_mut();
                let len = weight.len().min(target.len());
                target[..len].copy_from_slice(&weight[..len]);
            }
            if let Some(bias) = reader.get_tensor_as_f32("encoder.conv1.bias") {
                let target = conv_frontend.conv1.bias_mut();
                let len = bias.len().min(target.len());
                target[..len].copy_from_slice(&bias[..len]);
            }

            // Conv2: hidden -> hidden with stride 2
            if let Some(weight) = reader.get_tensor_as_f32("encoder.conv2.weight") {
                let target = conv_frontend.conv2.weight_mut();
                let len = weight.len().min(target.len());
                target[..len].copy_from_slice(&weight[..len]);
            }
            if let Some(bias) = reader.get_tensor_as_f32("encoder.conv2.bias") {
                let target = conv_frontend.conv2.bias_mut();
                let len = bias.len().min(target.len());
                target[..len].copy_from_slice(&bias[..len]);
            }
        }

        // Load positional embedding if available (HF uses embed_positions.weight)
        let pe_result = reader
            .get_tensor_as_f32("encoder.embed_positions.weight")
            .or_else(|| reader.get_tensor_as_f32("encoder.positional_embedding"));
        if let Some(pe) = pe_result {
            let target = encoder.positional_embedding_mut();
            let len = pe.len().min(target.len());
            target[..len].copy_from_slice(&pe[..len]);
        }

        // Load encoder block weights — dispatch Whisper vs Moonshine
        if !encoder.moonshine_blocks().is_empty() {
            // Moonshine encoder: MHA + GELU MLP + LayerNorm(no bias)
            for layer_idx in 0..n_layers {
                let progress = layer_idx as f32 / n_layers as f32;
                tracker.update_phase_progress(progress);
                callback(&tracker.to_progress());

                let block = &mut encoder.moonshine_blocks_mut()[layer_idx];

                // Pre-attention LayerNorm (weight-only)
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("encoder.blocks.{layer_idx}.ln1"),
                    &mut block.ln1,
                );

                // MHA self-attention
                Self::load_gqa_weights(
                    reader,
                    &format!("encoder.blocks.{layer_idx}.attn"),
                    &mut block.self_attn,
                );

                // Pre-FFN LayerNorm (weight-only)
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("encoder.blocks.{layer_idx}.ln2"),
                    &mut block.ln2,
                );

                // MLP FFN (fc1 → GELU → fc2)
                Self::load_mlp_weights(
                    reader,
                    &format!("encoder.blocks.{layer_idx}.ffn"),
                    &mut block.ffn,
                );
            }
        } else {
            // Whisper encoder: MHA + GELU + LayerNorm (HuggingFace naming: encoder.layers.N.*)
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            {
                use rayon::prelude::*;
                let _ = n_layers;
                tracker.update_phase_progress(0.0);
                callback(&tracker.to_progress());
                encoder
                    .blocks_mut()
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(layer_idx, block)| {
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("encoder.layers.{layer_idx}.self_attn_layer_norm"),
                            &mut block.ln1,
                        );
                        Self::load_attention_weights(
                            reader,
                            &format!("encoder.layers.{layer_idx}.self_attn"),
                            &mut block.self_attn,
                        );
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("encoder.layers.{layer_idx}.final_layer_norm"),
                            &mut block.ln2,
                        );
                        Self::load_ffn_weights(
                            reader,
                            &format!("encoder.layers.{layer_idx}"),
                            &mut block.ffn,
                        );
                        block.ensure_weights_allocated();
                    });
                tracker.update_phase_progress(1.0);
                callback(&tracker.to_progress());
            }
            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            for layer_idx in 0..n_layers {
                let progress = layer_idx as f32 / n_layers as f32;
                tracker.update_phase_progress(progress);
                callback(&tracker.to_progress());

                let block = &mut encoder.blocks_mut()[layer_idx];

                // Self-attention layer norm (before attention)
                Self::load_layer_norm_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.self_attn_layer_norm"),
                    &mut block.ln1,
                );

                // Self-attention
                Self::load_attention_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.self_attn"),
                    &mut block.self_attn,
                );

                // Final layer norm (before FFN)
                Self::load_layer_norm_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.final_layer_norm"),
                    &mut block.ln2,
                );

                // Feed-forward network
                Self::load_ffn_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}"),
                    &mut block.ffn,
                );
                block.ensure_weights_allocated();
            }
        }

        // Load encoder final layer norm — dispatch by model type
        if let Some(ln) = encoder.ln_post_rms_mut() {
            // Moonshine: LayerNorm(bias=False) (weight-only)
            Self::load_layernorm_nobias_weights(reader, "encoder.layer_norm", ln);
        } else {
            // Whisper: affine LayerNorm (weight + bias)
            Self::load_layer_norm_weights(reader, "encoder.layer_norm", encoder.ln_post_mut());
        }
    }

    fn load_encoder_weights_f16(
        reader: &crate::format::AprV2ReaderRef<'_>,
        encoder: &mut crate::model::Encoder,
        tracker: &mut crate::progress::ProgressTracker,
        callback: &mut dyn FnMut(&crate::progress::Progress),
    ) {
        let n_layers = encoder.n_layers();

        if let Some(conv_frontend) = encoder.conv_frontend_mut() {
            if let Some(weight) = reader.get_tensor_as_f32("encoder.conv1.weight") {
                let target = conv_frontend.conv1.weight_mut();
                let len = weight.len().min(target.len());
                target[..len].copy_from_slice(&weight[..len]);
            }
            if let Some(bias) = reader.get_tensor_as_f32("encoder.conv1.bias") {
                let target = conv_frontend.conv1.bias_mut();
                let len = bias.len().min(target.len());
                target[..len].copy_from_slice(&bias[..len]);
            }
            if let Some(weight) = reader.get_tensor_as_f32("encoder.conv2.weight") {
                let target = conv_frontend.conv2.weight_mut();
                let len = weight.len().min(target.len());
                target[..len].copy_from_slice(&weight[..len]);
            }
            if let Some(bias) = reader.get_tensor_as_f32("encoder.conv2.bias") {
                let target = conv_frontend.conv2.bias_mut();
                let len = bias.len().min(target.len());
                target[..len].copy_from_slice(&bias[..len]);
            }
        }

        let pe_result = reader
            .get_tensor_as_f32("encoder.embed_positions.weight")
            .or_else(|| reader.get_tensor_as_f32("encoder.positional_embedding"));
        if let Some(pe) = pe_result {
            let target = encoder.positional_embedding_mut();
            let len = pe.len().min(target.len());
            target[..len].copy_from_slice(&pe[..len]);
        }

        if encoder.moonshine_blocks_mut().len() > 0 {
            for layer_idx in 0..n_layers {
                let progress = layer_idx as f32 / n_layers as f32;
                tracker.update_phase_progress(progress);
                callback(&tracker.to_progress());
                let block = &mut encoder.moonshine_blocks_mut()[layer_idx];
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.pre_attn_layer_norm"),
                    &mut block.ln1,
                );
                Self::load_gqa_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.attn"),
                    &mut block.self_attn,
                );
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.pre_mlp_layer_norm"),
                    &mut block.ln2,
                );
                Self::load_mlp_weights(
                    reader,
                    &format!("encoder.blocks.{layer_idx}.ffn"),
                    &mut block.ffn,
                );
            }
        } else {
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            {
                use rayon::prelude::*;
                let _ = n_layers;
                tracker.update_phase_progress(0.0);
                callback(&tracker.to_progress());
                encoder
                    .blocks_mut()
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(layer_idx, block)| {
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("encoder.layers.{layer_idx}.self_attn_layer_norm"),
                            &mut block.ln1,
                        );
                        Self::load_attention_weights_f16(
                            reader,
                            &format!("encoder.layers.{layer_idx}.self_attn"),
                            &mut block.self_attn,
                        );
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("encoder.layers.{layer_idx}.final_layer_norm"),
                            &mut block.ln2,
                        );
                        Self::load_ffn_weights_f16(
                            reader,
                            &format!("encoder.layers.{layer_idx}"),
                            &mut block.ffn,
                        );
                        block.ensure_weights_allocated();
                    });
                tracker.update_phase_progress(1.0);
                callback(&tracker.to_progress());
            }
            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            for layer_idx in 0..n_layers {
                let progress = layer_idx as f32 / n_layers as f32;
                tracker.update_phase_progress(progress);
                callback(&tracker.to_progress());
                let block = &mut encoder.blocks_mut()[layer_idx];
                Self::load_layer_norm_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.self_attn_layer_norm"),
                    &mut block.ln1,
                );
                Self::load_attention_weights_f16(
                    reader,
                    &format!("encoder.layers.{layer_idx}.self_attn"),
                    &mut block.self_attn,
                );
                Self::load_layer_norm_weights(
                    reader,
                    &format!("encoder.layers.{layer_idx}.final_layer_norm"),
                    &mut block.ln2,
                );
                Self::load_ffn_weights_f16(
                    reader,
                    &format!("encoder.layers.{layer_idx}"),
                    &mut block.ffn,
                );
                block.ensure_weights_allocated();
            }
        }

        if let Some(ln) = encoder.ln_post_rms_mut() {
            Self::load_layernorm_nobias_weights(reader, "encoder.layer_norm", ln);
        } else {
            Self::load_layer_norm_weights(reader, "encoder.layer_norm", encoder.ln_post_mut());
        }
    }

    /// Load decoder weights from .apr reader
    fn load_decoder_weights(
        reader: &format::AprV2ReaderRef<'_>,
        decoder: &mut model::Decoder,
        tracker: &mut progress::ProgressTracker,
        callback: progress::ProgressCallback<'_>,
    ) {
        let n_layers = decoder.n_layers();

        // Load token embedding if available
        // Whisper HF: decoder.embed_tokens.weight
        // Moonshine APR: decoder.token_embedding.weight
        // Legacy: decoder.token_embedding
        let te_result = reader
            .get_tensor_as_f32("decoder.embed_tokens.weight")
            .or_else(|| reader.get_tensor_as_f32("decoder.token_embedding.weight"))
            .or_else(|| reader.get_tensor_as_f32("decoder.token_embedding"));
        if let Some(te) = te_result {
            decoder.set_token_embedding_owned(te);
        } else {
            decoder.ensure_token_embedding_allocated();
        }

        // Load positional embedding if available (HF uses embed_positions.weight)
        let pe_result = reader
            .get_tensor_as_f32("decoder.embed_positions.weight")
            .or_else(|| reader.get_tensor_as_f32("decoder.positional_embedding"));
        if let Some(pe) = pe_result {
            let target = decoder.positional_embedding_mut();
            let len = pe.len().min(target.len());
            target[..len].copy_from_slice(&pe[..len]);
        }

        // Load decoder block weights — dispatch Whisper vs Moonshine
        if !decoder.moonshine_blocks().is_empty() {
            // Moonshine decoder: MHA self-attn + MHA cross-attn + SiLU gated MLP + LayerNorm(no bias)
            for layer_idx in 0..n_layers {
                let progress = layer_idx as f32 / n_layers as f32;
                tracker.update_phase_progress(progress);
                callback(&tracker.to_progress());

                let block = &mut decoder.moonshine_blocks_mut()[layer_idx];

                // Pre-self-attention LayerNorm (weight-only)
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("decoder.blocks.{layer_idx}.ln1"),
                    &mut block.ln1,
                );

                // MHA self-attention (causal, with RoPE)
                Self::load_gqa_weights(
                    reader,
                    &format!("decoder.blocks.{layer_idx}.attn"),
                    &mut block.self_attn,
                );

                // Pre-cross-attention LayerNorm (weight-only)
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("decoder.blocks.{layer_idx}.ln_cross"),
                    &mut block.ln_cross,
                );

                // MHA cross-attention (Q from decoder, KV from encoder)
                Self::load_gqa_weights(
                    reader,
                    &format!("decoder.blocks.{layer_idx}.cross_attn"),
                    &mut block.cross_attn,
                );

                // Pre-FFN LayerNorm (weight-only)
                Self::load_layernorm_nobias_weights(
                    reader,
                    &format!("decoder.blocks.{layer_idx}.ln2"),
                    &mut block.ln2,
                );

                // Gated MLP FFN (fc1[→2x] → SiLU gate → fc2)
                Self::load_gated_mlp_weights(
                    reader,
                    &format!("decoder.blocks.{layer_idx}.ffn"),
                    &mut block.ffn,
                );
            }

            // Load Moonshine final LayerNorm(bias=False) (weight-only)
            if let Some(ln) = decoder.ln_post_rms_mut() {
                Self::load_layernorm_nobias_weights(reader, "decoder.ln_post", ln);
            }
        } else {
            // Whisper decoder: MHA + GELU + LayerNorm
            #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
            {
                use rayon::prelude::*;
                let _ = n_layers;
                tracker.update_phase_progress(0.0);
                callback(&tracker.to_progress());
                decoder
                    .blocks_mut()
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(layer_idx, block)| {
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("decoder.layers.{layer_idx}.self_attn_layer_norm"),
                            &mut block.ln1,
                        );
                        Self::load_attention_weights(
                            reader,
                            &format!("decoder.layers.{layer_idx}.self_attn"),
                            &mut block.self_attn,
                        );
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("decoder.layers.{layer_idx}.encoder_attn_layer_norm"),
                            &mut block.ln2,
                        );
                        Self::load_attention_weights(
                            reader,
                            &format!("decoder.layers.{layer_idx}.encoder_attn"),
                            &mut block.cross_attn,
                        );
                        Self::load_layer_norm_weights(
                            reader,
                            &format!("decoder.layers.{layer_idx}.final_layer_norm"),
                            &mut block.ln3,
                        );
                        Self::load_ffn_weights(
                            reader,
                            &format!("decoder.layers.{layer_idx}"),
                            &mut block.ffn,
                        );
                        block.ensure_weights_allocated();
                    });
                tracker.update_phase_progress(1.0);
                callback(&tracker.to_progress());
            }
            #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
            for layer_idx in 0..n_layers {
                let progress = layer_idx as f32 / n_layers as f32;
                tracker.update_phase_progress(progress);
                callback(&tracker.to_progress());

                let block = &mut decoder.blocks_mut()[layer_idx];

                // Layer norm 1 (before self-attention)
                Self::load_layer_norm_weights(
                    reader,
                    &format!("decoder.layers.{layer_idx}.self_attn_layer_norm"),
                    &mut block.ln1,
                );

                // Self-attention
                Self::load_attention_weights(
                    reader,
                    &format!("decoder.layers.{layer_idx}.self_attn"),
                    &mut block.self_attn,
                );

                // Layer norm 2 (before cross-attention)
                Self::load_layer_norm_weights(
                    reader,
                    &format!("decoder.layers.{layer_idx}.encoder_attn_layer_norm"),
                    &mut block.ln2,
                );

                // Cross-attention
                Self::load_attention_weights(
                    reader,
                    &format!("decoder.layers.{layer_idx}.encoder_attn"),
                    &mut block.cross_attn,
                );

                // Layer norm 3 (before FFN)
                Self::load_layer_norm_weights(
                    reader,
                    &format!("decoder.layers.{layer_idx}.final_layer_norm"),
                    &mut block.ln3,
                );

                // Feed-forward network
                Self::load_ffn_weights(
                    reader,
                    &format!("decoder.layers.{layer_idx}"),
                    &mut block.ffn,
                );
                block.ensure_weights_allocated();
            }

            // Load Whisper final layer norm
            Self::load_layer_norm_weights(reader, "decoder.layer_norm", decoder.ln_post_mut());
        }
    }

    /// Load decoder weights from fp16 .apr reader
    ///
    /// For fp16 models, decoder linear layer weights are loaded as raw u16 fp16
    /// bit patterns (no dequant) for the fp16 inference path. Token embeddings
    /// stored as fp16 are loaded directly as raw u16 for `project_to_vocab` and
    /// dequantized once into f32 for embedding lookup (avoiding f16->f32->f16
    /// re-quantization). LayerNorm weights/biases are loaded as f32.
    fn load_decoder_weights_f16(
        reader: &format::AprV2ReaderRef<'_>,
        decoder: &mut model::Decoder,
        tracker: &mut progress::ProgressTracker,
        callback: progress::ProgressCallback<'_>,
    ) {
        let n_layers = decoder.n_layers();

        // Token embedding: preserve raw fp16 directly when stored as F16
        let te_name = [
            "decoder.embed_tokens.weight",
            "decoder.token_embedding.weight",
            "decoder.token_embedding",
        ]
        .into_iter()
        .find(|name| reader.get_tensor(name).is_some());
        if let Some(name) = te_name {
            if let Some(f16_emb) = Self::load_f16_raw(reader, name) {
                let f32_emb = Self::dequant_f16_to_f32_vec(&f16_emb);
                decoder.set_token_embedding_owned(f32_emb);
                decoder.set_token_embedding_f16_owned(f16_emb);
            } else if let Some(te) = reader.get_tensor_as_f32(name) {
                decoder.set_token_embedding_owned(te);
                decoder.convert_embeddings_to_f16();
            } else {
                decoder.ensure_token_embedding_allocated();
            }
        } else {
            decoder.ensure_token_embedding_allocated();
        }

        // Positional embedding (f32 — small, need full precision)
        let pe_result = reader
            .get_tensor_as_f32("decoder.embed_positions.weight")
            .or_else(|| reader.get_tensor_as_f32("decoder.positional_embedding"));
        if let Some(pe) = pe_result {
            let target = decoder.positional_embedding_mut();
            let len = pe.len().min(target.len());
            target[..len].copy_from_slice(&pe[..len]);
        }

        // Whisper decoder blocks: load weights as fp16, biases/norms as f32
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            use rayon::prelude::*;
            let _ = n_layers;
            tracker.update_phase_progress(0.0);
            callback(&tracker.to_progress());
            decoder
                .blocks_mut()
                .par_iter_mut()
                .enumerate()
                .for_each(|(layer_idx, block)| {
                    Self::load_layer_norm_weights(
                        reader,
                        &format!("decoder.layers.{layer_idx}.self_attn_layer_norm"),
                        &mut block.ln1,
                    );
                    Self::load_attention_weights_f16(
                        reader,
                        &format!("decoder.layers.{layer_idx}.self_attn"),
                        &mut block.self_attn,
                    );
                    Self::load_layer_norm_weights(
                        reader,
                        &format!("decoder.layers.{layer_idx}.encoder_attn_layer_norm"),
                        &mut block.ln2,
                    );
                    Self::load_attention_weights_f16(
                        reader,
                        &format!("decoder.layers.{layer_idx}.encoder_attn"),
                        &mut block.cross_attn,
                    );
                    Self::load_layer_norm_weights(
                        reader,
                        &format!("decoder.layers.{layer_idx}.final_layer_norm"),
                        &mut block.ln3,
                    );
                    Self::load_ffn_weights_f16(
                        reader,
                        &format!("decoder.layers.{layer_idx}"),
                        &mut block.ffn,
                    );
                    block.ensure_weights_allocated();
                });
            tracker.update_phase_progress(1.0);
            callback(&tracker.to_progress());
        }
        #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
        for layer_idx in 0..n_layers {
            let progress = layer_idx as f32 / n_layers as f32;
            tracker.update_phase_progress(progress);
            callback(&tracker.to_progress());

            let block = &mut decoder.blocks_mut()[layer_idx];

            // LayerNorms: always f32 (small, need precision)
            Self::load_layer_norm_weights(
                reader,
                &format!("decoder.layers.{layer_idx}.self_attn_layer_norm"),
                &mut block.ln1,
            );

            // Self-attention: weights as fp16
            Self::load_attention_weights_f16(
                reader,
                &format!("decoder.layers.{layer_idx}.self_attn"),
                &mut block.self_attn,
            );

            Self::load_layer_norm_weights(
                reader,
                &format!("decoder.layers.{layer_idx}.encoder_attn_layer_norm"),
                &mut block.ln2,
            );

            // Cross-attention: weights as fp16
            Self::load_attention_weights_f16(
                reader,
                &format!("decoder.layers.{layer_idx}.encoder_attn"),
                &mut block.cross_attn,
            );

            Self::load_layer_norm_weights(
                reader,
                &format!("decoder.layers.{layer_idx}.final_layer_norm"),
                &mut block.ln3,
            );

            // FFN: weights as fp16
            Self::load_ffn_weights_f16(
                reader,
                &format!("decoder.layers.{layer_idx}"),
                &mut block.ffn,
            );
            block.ensure_weights_allocated();
        }

        // Final layer norm (f32)
        Self::load_layer_norm_weights(reader, "decoder.layer_norm", decoder.ln_post_mut());
    }

    /// Load layer norm weights
    fn load_layer_norm_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        ln: &mut model::LayerNorm,
    ) {
        if let Some(weight) = reader.get_tensor_as_f32(&format!("{prefix}.weight")) {
            let len = weight.len().min(ln.weight.len());
            ln.weight[..len].copy_from_slice(&weight[..len]);
        }
        if let Some(bias) = reader.get_tensor_as_f32(&format!("{prefix}.bias")) {
            let len = bias.len().min(ln.bias.len());
            ln.bias[..len].copy_from_slice(&bias[..len]);
        }
    }

    /// Load attention weights (HuggingFace naming: q_proj, k_proj, v_proj, out_proj)
    fn load_attention_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        attn: &mut model::MultiHeadAttention,
    ) {
        // Load query, key, value projections - weights and biases
        if let Some(q_weight) = reader.get_tensor_as_f32(&format!("{prefix}.q_proj.weight")) {
            attn.set_query_weight_owned(q_weight);
        }
        if let Some(q_bias) = reader.get_tensor_as_f32(&format!("{prefix}.q_proj.bias")) {
            attn.set_query_bias(&q_bias);
        }
        if let Some(k_weight) = reader.get_tensor_as_f32(&format!("{prefix}.k_proj.weight")) {
            attn.set_key_weight_owned(k_weight);
        }
        if let Some(k_bias) = reader.get_tensor_as_f32(&format!("{prefix}.k_proj.bias")) {
            attn.set_key_bias(&k_bias);
        }
        if let Some(v_weight) = reader.get_tensor_as_f32(&format!("{prefix}.v_proj.weight")) {
            attn.set_value_weight_owned(v_weight);
        }
        if let Some(v_bias) = reader.get_tensor_as_f32(&format!("{prefix}.v_proj.bias")) {
            attn.set_value_bias(&v_bias);
        }
        if let Some(out_weight) = reader.get_tensor_as_f32(&format!("{prefix}.out_proj.weight")) {
            attn.set_out_weight_owned(out_weight);
        }
        if let Some(out_bias) = reader.get_tensor_as_f32(&format!("{prefix}.out_proj.bias")) {
            attn.set_out_bias(&out_bias);
        }
    }

    /// Load feed-forward network weights (HuggingFace naming: fc1, fc2)
    fn load_ffn_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        ffn: &mut model::FeedForward,
    ) {
        if let Some(fc1_weight) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.weight")) {
            ffn.fc1.set_weight_owned(fc1_weight);
        }
        if let Some(fc1_bias) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.bias")) {
            ffn.fc1.set_bias(&fc1_bias);
        }
        if let Some(fc2_weight) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.weight")) {
            ffn.fc2.set_weight_owned(fc2_weight);
        }
        if let Some(fc2_bias) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.bias")) {
            ffn.fc2.set_bias(&fc2_bias);
        }
    }

    /// Load attention weights as raw fp16 (u16 bit patterns) for fp16 models.
    ///
    /// Biases are loaded as f32 (negligible size). Weights are loaded as raw u16
    /// to enable the fp16 inference path (tiled_matvec_f16), falling back to f32
    /// if a mixed-dtype file stores a projection as f32.
    fn load_attention_weights_f16(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        attn: &mut model::MultiHeadAttention,
    ) {
        // Weights: load as raw fp16 u16 bit patterns (owned, zero clone)
        let q_name = format!("{prefix}.q_proj.weight");
        if let Some(q_weight) = Self::load_f16_raw(reader, &q_name) {
            attn.set_query_weight_f16_owned(q_weight);
        } else if let Some(q_weight) = reader.get_tensor_as_f32(&q_name) {
            attn.set_query_weight_owned(q_weight);
        }
        let k_name = format!("{prefix}.k_proj.weight");
        if let Some(k_weight) = Self::load_f16_raw(reader, &k_name) {
            attn.set_key_weight_f16_owned(k_weight);
        } else if let Some(k_weight) = reader.get_tensor_as_f32(&k_name) {
            attn.set_key_weight_owned(k_weight);
        }
        let v_name = format!("{prefix}.v_proj.weight");
        if let Some(v_weight) = Self::load_f16_raw(reader, &v_name) {
            attn.set_value_weight_f16_owned(v_weight);
        } else if let Some(v_weight) = reader.get_tensor_as_f32(&v_name) {
            attn.set_value_weight_owned(v_weight);
        }
        let out_name = format!("{prefix}.out_proj.weight");
        if let Some(out_weight) = Self::load_f16_raw(reader, &out_name) {
            attn.set_out_weight_f16_owned(out_weight);
        } else if let Some(out_weight) = reader.get_tensor_as_f32(&out_name) {
            attn.set_out_weight_owned(out_weight);
        }
        // Biases: always load as f32 (negligible size, needed at full precision)
        if let Some(q_bias) = reader.get_tensor_as_f32(&format!("{prefix}.q_proj.bias")) {
            attn.set_query_bias(&q_bias);
        }
        if let Some(k_bias) = reader.get_tensor_as_f32(&format!("{prefix}.k_proj.bias")) {
            attn.set_key_bias(&k_bias);
        }
        if let Some(v_bias) = reader.get_tensor_as_f32(&format!("{prefix}.v_proj.bias")) {
            attn.set_value_bias(&v_bias);
        }
        if let Some(out_bias) = reader.get_tensor_as_f32(&format!("{prefix}.out_proj.bias")) {
            attn.set_out_bias(&out_bias);
        }
    }

    /// Load feed-forward network weights as raw fp16 for fp16 models.
    ///
    /// Biases are loaded as f32 (negligible size).
    fn load_ffn_weights_f16(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        ffn: &mut model::FeedForward,
    ) {
        let fc1_name = format!("{prefix}.fc1.weight");
        if let Some(fc1_weight) = Self::load_f16_raw(reader, &fc1_name) {
            ffn.fc1.set_weight_f16_owned(fc1_weight);
        } else if let Some(fc1_weight) = reader.get_tensor_as_f32(&fc1_name) {
            ffn.fc1.set_weight_owned(fc1_weight);
        }
        if let Some(fc1_bias) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.bias")) {
            ffn.fc1.set_bias(&fc1_bias);
        }
        let fc2_name = format!("{prefix}.fc2.weight");
        if let Some(fc2_weight) = Self::load_f16_raw(reader, &fc2_name) {
            ffn.fc2.set_weight_f16_owned(fc2_weight);
        } else if let Some(fc2_weight) = reader.get_tensor_as_f32(&fc2_name) {
            ffn.fc2.set_weight_owned(fc2_weight);
        }
        if let Some(fc2_bias) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.bias")) {
            ffn.fc2.set_bias(&fc2_bias);
        }
    }

    /// Load RMS norm weights (LFM2: single weight vector, no bias)
    #[allow(dead_code)]
    fn load_rms_norm_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        rms: &mut model::lfm2::layer::RmsNorm,
    ) {
        if let Some(weight) = reader.get_tensor_as_f32(&format!("{prefix}.weight")) {
            let len = weight.len().min(rms.weight.len());
            rms.weight[..len].copy_from_slice(&weight[..len]);
        }
    }

    /// Load LayerNorm (no bias) weights (Moonshine: weight-only LayerNorm)
    fn load_layernorm_nobias_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        ln: &mut model::lfm2::layer::LayerNormNoBias,
    ) {
        if let Some(weight) = reader.get_tensor_as_f32(&format!("{prefix}.weight")) {
            let len = weight.len().min(ln.weight.len());
            ln.weight[..len].copy_from_slice(&weight[..len]);
        }
    }

    /// Load GQA attention weights (Moonshine: q, k, v, o projections)
    fn load_gqa_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        gqa: &mut model::lfm2::gqa::GroupedQueryAttention,
    ) {
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.q.weight")) {
            let len = w.len().min(gqa.w_q.len());
            gqa.w_q[..len].copy_from_slice(&w[..len]);
        }
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.k.weight")) {
            let len = w.len().min(gqa.w_k.len());
            gqa.w_k[..len].copy_from_slice(&w[..len]);
        }
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.v.weight")) {
            let len = w.len().min(gqa.w_v.len());
            gqa.w_v[..len].copy_from_slice(&w[..len]);
        }
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.o.weight")) {
            let len = w.len().min(gqa.w_o.len());
            gqa.w_o[..len].copy_from_slice(&w[..len]);
        }
    }

    /// Load MLP FFN weights (Moonshine: fc1 → activation → fc2)
    fn load_mlp_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        ffn: &mut model::lfm2::mlp::MlpFfn,
    ) {
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.weight")) {
            let len = w.len().min(ffn.fc1.len());
            ffn.fc1[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.bias")) {
            ffn.b1 = Some(b);
        }
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.weight")) {
            let len = w.len().min(ffn.fc2.len());
            ffn.fc2[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.bias")) {
            ffn.b2 = Some(b);
        }
    }

    /// Load gated MLP FFN weights (Moonshine decoder: fc1[→2x] → SiLU gate → fc2)
    fn load_gated_mlp_weights(
        reader: &format::AprV2ReaderRef<'_>,
        prefix: &str,
        ffn: &mut model::lfm2::mlp::GatedMlpFfn,
    ) {
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.weight")) {
            let len = w.len().min(ffn.fc1.len());
            ffn.fc1[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32(&format!("{prefix}.fc1.bias")) {
            ffn.b1 = Some(b);
        }
        if let Some(w) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.weight")) {
            let len = w.len().min(ffn.fc2.len());
            ffn.fc2[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32(&format!("{prefix}.fc2.bias")) {
            ffn.b2 = Some(b);
        }
    }

    /// Load conv stem weights (Moonshine: conv1, conv2, conv3 + GroupNorm + LayerNorm)
    fn load_conv_stem_weights(reader: &format::AprV2ReaderRef<'_>, stem: &mut audio::ConvStem) {
        // Conv1 (no bias — weight only)
        if let Some(w) = reader.get_tensor_as_f32("encoder.conv1.weight") {
            let target = stem.conv1.weight_mut();
            let len = w.len().min(target.len());
            target[..len].copy_from_slice(&w[..len]);
        }

        // Conv2 (weight + bias)
        if let Some(w) = reader.get_tensor_as_f32("encoder.conv2.weight") {
            let target = stem.conv2.weight_mut();
            let len = w.len().min(target.len());
            target[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32("encoder.conv2.bias") {
            let target = stem.conv2.bias_mut();
            let len = b.len().min(target.len());
            target[..len].copy_from_slice(&b[..len]);
        }

        // Conv3 (weight + bias)
        if let Some(w) = reader.get_tensor_as_f32("encoder.conv3.weight") {
            let target = stem.conv3.weight_mut();
            let len = w.len().min(target.len());
            target[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32("encoder.conv3.bias") {
            let target = stem.conv3.bias_mut();
            let len = b.len().min(target.len());
            target[..len].copy_from_slice(&b[..len]);
        }

        // GroupNorm after conv1 (weight + bias)
        if let Some(w) = reader.get_tensor_as_f32("encoder.groupnorm.weight") {
            let len = w.len().min(stem.groupnorm.weight.len());
            stem.groupnorm.weight[..len].copy_from_slice(&w[..len]);
        }
        if let Some(b) = reader.get_tensor_as_f32("encoder.groupnorm.bias") {
            let len = b.len().min(stem.groupnorm.bias.len());
            stem.groupnorm.bias[..len].copy_from_slice(&b[..len]);
        }

        // Note: encoder.layer_norm is NOT in the conv stem — it's the post-encoder-blocks
        // norm, loaded into encoder.ln_post_rms by load_moonshine_encoder_weights().
    }

    /// Get mutable encoder reference (for testing/loading)
    pub fn encoder_mut(&mut self) -> &mut model::Encoder {
        &mut self.encoder
    }

    /// Get mutable decoder reference (for testing/loading)
    pub fn decoder_mut(&mut self) -> &mut model::Decoder {
        &mut self.decoder
    }

    /// Get immutable encoder reference
    pub fn encoder(&self) -> &model::Encoder {
        &self.encoder
    }

    /// Get immutable decoder reference
    pub fn decoder(&self) -> &model::Decoder {
        &self.decoder
    }

    /// Get model configuration (crate-internal).
    pub(crate) fn model_config(&self) -> &model::ModelConfig {
        &self.config
    }

    /// Get unified tokenizer (crate-internal).
    pub(crate) fn raw_tokenizer(&self) -> &tokenizer::Tokenizer {
        &self.tokenizer
    }

    /// Convert to CUDA-accelerated model.
    ///
    /// Consumes self and returns a `WhisperCuda` wrapper for GPU inference.
    ///
    /// # Arguments
    /// * `device_ordinal` - GPU device index (0 for first GPU)
    ///
    /// # Errors
    /// Returns error if CUDA is not available or device doesn't exist.
    #[cfg(feature = "realizar-gpu")]
    pub fn into_cuda(self, device_ordinal: i32) -> WhisperResult<cuda::WhisperCuda> {
        self.try_into_cuda(device_ordinal).map_err(|(_, err)| err)
    }

    /// Exact FP16 GPU weight upload size `(total_weight_bytes, max_single_layer_bytes)`
    /// when backed by a Parakeet-TDT model, or `None` for Whisper/Moonshine models.
    #[cfg(all(feature = "realizar-gpu", feature = "std"))]
    #[must_use]
    pub(crate) fn parakeet_gpu_fp16_weight_bytes(&self) -> Option<(u64, u64)> {
        self.parakeet.as_ref().map(|p| p.gpu_fp16_weight_bytes())
    }

    /// Try to move this model onto CUDA, returning `self` intact on failure (#228).
    #[cfg(feature = "realizar-gpu")]
    pub(crate) fn try_into_cuda(
        self,
        device_ordinal: i32,
    ) -> Result<cuda::WhisperCuda, (Self, WhisperError)> {
        let Some(mel_filters) = self.mel_filters else {
            return Err((
                self,
                WhisperError::Audio("CUDA requires mel filterbank (Whisper model)".into()),
            ));
        };
        let bpe_tokenizer = match self.tokenizer {
            tokenizer::Tokenizer::Bpe(bpe) => bpe,
            other @ tokenizer::Tokenizer::SentencePiece(_) => {
                return Err((
                    Self {
                        mel_filters: Some(mel_filters),
                        tokenizer: other,
                        ..self
                    },
                    WhisperError::Model("CUDA backend requires Whisper BPE tokenizer".into()),
                ));
            }
        };
        let conv_stem = self.conv_stem;
        let resampler = self.resampler;
        let weights_loaded = self.weights_loaded;
        #[cfg(feature = "std")]
        {
            cuda::WhisperCuda::try_new_with_components_and_parakeet(
                self.encoder,
                self.decoder,
                self.config,
                bpe_tokenizer,
                mel_filters,
                self.parakeet,
                device_ordinal,
            )
            .map_err(|(encoder, decoder, config, bpe, mel, parakeet, err)| {
                (
                    Self {
                        config,
                        encoder,
                        decoder,
                        tokenizer: tokenizer::Tokenizer::Bpe(bpe),
                        mel_filters: Some(mel),
                        conv_stem,
                        resampler,
                        weights_loaded,
                        parakeet,
                    },
                    err,
                )
            })
        }
        #[cfg(not(feature = "std"))]
        {
            cuda::WhisperCuda::try_new_with_components(
                self.encoder,
                self.decoder,
                self.config,
                bpe_tokenizer,
                mel_filters,
                device_ordinal,
            )
            .map_err(|(encoder, decoder, config, bpe, mel, err)| {
                (
                    Self {
                        config,
                        encoder,
                        decoder,
                        tokenizer: tokenizer::Tokenizer::Bpe(bpe),
                        mel_filters: Some(mel),
                        conv_stem,
                        resampler,
                        weights_loaded,
                    },
                    err,
                )
            })
        }
    }

    /// Reconstruct a CPU `WhisperApr` preserving an optional Parakeet runtime (#228, #248).
    #[cfg(all(feature = "realizar-gpu", feature = "std"))]
    pub(crate) fn from_cuda_components_with_parakeet(
        encoder: model::Encoder,
        decoder: model::Decoder,
        config: model::ModelConfig,
        tokenizer: tokenizer::BpeTokenizer,
        mel_filters: audio::MelFilterbank,
        parakeet: Option<Box<model::transducer::parakeet_runtime::ParakeetTdtModel>>,
        weights_loaded: bool,
    ) -> Self {
        Self {
            config,
            encoder,
            decoder,
            tokenizer: tokenizer::Tokenizer::Bpe(tokenizer),
            mel_filters: Some(mel_filters),
            conv_stem: None,
            resampler: None,
            weights_loaded,
            parakeet,
        }
    }

    /// Get conv stem reference (Moonshine models)
    #[must_use]
    pub const fn conv_stem(&self) -> Option<&audio::ConvStem> {
        self.conv_stem.as_ref()
    }

    /// Get mel filters reference (Whisper models)
    #[must_use]
    pub const fn mel_filters(&self) -> Option<&audio::MelFilterbank> {
        self.mel_filters.as_ref()
    }

    // =========================================================================
    // Batch Transcription API (WAPR-083)
    // =========================================================================

    /// Transcribe a batch of audio samples
    ///
    /// Processes multiple audio segments in parallel for improved throughput.
    /// Each audio segment is transcribed independently with the same options.
    ///
    /// # Arguments
    /// * `audio_batch` - Batch of audio samples (each: mono, 16kHz, f32 normalized)
    /// * `options` - Transcription options (applied to all segments)
    ///
    /// # Returns
    /// Batch transcription result with individual results for each segment
    ///
    /// # Errors
    /// Returns error if any transcription fails
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let audio_segments = vec![audio1, audio2, audio3];
    /// let result = whisper.transcribe_batch(&audio_segments, TranscribeOptions::default())?;
    /// for (i, text) in result.texts().iter().enumerate() {
    ///     println!("Segment {}: {}", i, text);
    /// }
    /// ```
    pub fn transcribe_batch(
        &self,
        audio_batch: &[Vec<f32>],
        options: TranscribeOptions,
    ) -> WhisperResult<BatchTranscriptionResult> {
        if audio_batch.is_empty() {
            return Err(WhisperError::Audio("empty batch".into()));
        }

        let start_time = std::time::Instant::now();
        let mut results = Vec::with_capacity(audio_batch.len());

        // Process each audio segment
        for audio in audio_batch {
            let result = self.transcribe(audio, options.clone())?;
            results.push(result);
        }

        let total_duration_secs = start_time.elapsed().as_secs_f32();

        Ok(BatchTranscriptionResult {
            results,
            total_duration_secs,
        })
    }

    /// Transcribe a batch using the batch preprocessor for efficiency
    ///
    /// Uses `BatchPreprocessor` for efficient mel spectrogram computation
    /// across all audio segments before decoding.
    ///
    /// # Arguments
    /// * `batch` - Pre-constructed audio batch
    /// * `options` - Transcription options
    ///
    /// # Returns
    /// Batch transcription result
    ///
    /// # Errors
    /// Returns error if preprocessing or transcription fails
    pub fn transcribe_audio_batch(
        &self,
        batch: &audio::AudioBatch,
        options: TranscribeOptions,
    ) -> WhisperResult<BatchTranscriptionResult> {
        if batch.is_empty() {
            return Err(WhisperError::Audio("empty batch".into()));
        }

        let start_time = std::time::Instant::now();

        // Use batch preprocessor for efficient mel computation
        let preprocessor = audio::BatchPreprocessor::new(audio::MelConfig::default());
        let mel_result = preprocessor.process_batch(batch)?;

        let mut results = Vec::with_capacity(batch.len());
        let language = options.language.clone().unwrap_or_else(|| "en".to_string());

        // Process each mel spectrogram
        for mel in &mel_result.mels {
            // Encode audio features
            let audio_features = self.encode(mel)?;

            // Get initial tokens (with optional prompt conditioning, #213)
            let initial_tokens =
                self.build_initial_tokens(&language, options.task, options.prompt.as_deref());

            // Decode
            let (tokens, _) = self.decode(&audio_features, &initial_tokens, &options)?;

            // Strip initial prompt/control prefix before segment & text extraction (#213)
            let generated = Self::strip_initial_prefix(&tokens, initial_tokens.len());

            // Extract segments
            let segments = self.segments_from_decode(generated);

            // Convert to text
            let text = self
                .tokenizer
                .decode_with_eot(generated, self.eot_token())?;

            results.push(TranscriptionResult {
                text,
                language: language.clone(),
                segments,
                profiling: None,
            });
        }

        let total_duration_secs = start_time.elapsed().as_secs_f32();

        Ok(BatchTranscriptionResult {
            results,
            total_duration_secs,
        })
    }

    /// Create an audio batch from a slice of audio segments
    #[must_use]
    pub fn create_audio_batch(audio_segments: &[Vec<f32>]) -> audio::AudioBatch {
        let mut batch = audio::AudioBatch::with_default_config();
        for segment in audio_segments {
            batch.add_segment(segment.clone());
        }
        batch
    }

    /// Transcribe with batch encoder for improved throughput
    ///
    /// Uses batched encoder forward pass for efficient processing of
    /// multiple audio segments.
    ///
    /// # Arguments
    /// * `audio_batch` - Batch of audio samples
    /// * `options` - Transcription options
    ///
    /// # Returns
    /// Batch transcription result
    ///
    /// # Errors
    /// Returns error if transcription fails
    pub fn transcribe_batch_optimized(
        &self,
        audio_batch: &[Vec<f32>],
        options: TranscribeOptions,
    ) -> WhisperResult<BatchTranscriptionResult> {
        if audio_batch.is_empty() {
            return Err(WhisperError::Audio("empty batch".into()));
        }

        let start_time = std::time::Instant::now();

        // Compute mel spectrograms for all segments
        let mut mels = Vec::with_capacity(audio_batch.len());
        for audio in audio_batch {
            let mel = self.compute_mel(audio)?;
            mels.push(mel);
        }

        // Use batch encoder
        let encoder_outputs = self.encoder.forward_batch(&mels)?;

        let mut results = Vec::with_capacity(audio_batch.len());
        let language = options.language.clone().unwrap_or_else(|| "en".to_string());

        // Decode each encoder output
        for features in &encoder_outputs {
            let initial_tokens =
                self.build_initial_tokens(&language, options.task, options.prompt.as_deref());
            let (tokens, _) = self.decode(features, &initial_tokens, &options)?;

            let generated = Self::strip_initial_prefix(&tokens, initial_tokens.len());

            let segments = self.segments_from_decode(generated);

            let text = self
                .tokenizer
                .decode_with_eot(generated, self.eot_token())?;

            results.push(TranscriptionResult {
                text,
                language: language.clone(),
                segments,
                profiling: None,
            });
        }

        let total_duration_secs = start_time.elapsed().as_secs_f32();

        Ok(BatchTranscriptionResult {
            results,
            total_duration_secs,
        })
    }

    // =========================================================================
    // VAD-Triggered Transcription (WAPR-093)
    // =========================================================================

    /// Transcribe audio using VAD to detect and transcribe only speech segments
    ///
    /// This method uses Voice Activity Detection to:
    /// 1. Detect speech segments in the audio
    /// 2. Transcribe only the detected speech (skipping silence)
    /// 3. Combine results with accurate timestamps
    ///
    /// # Arguments
    /// * `audio` - Audio samples (mono, 16kHz, f32 normalized to [-1, 1])
    /// * `options` - Transcription options
    /// * `vad_config` - Optional VAD configuration (uses default if None)
    ///
    /// # Returns
    /// VAD transcription result with speech segments and timestamps
    ///
    /// # Errors
    /// Returns error if transcription fails
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use whisper_apr::{WhisperApr, TranscribeOptions};
    ///
    /// let whisper = WhisperApr::tiny();
    /// let result = whisper.transcribe_with_vad(&audio, TranscribeOptions::default(), None)?;
    ///
    /// for segment in &result.segments {
    ///     println!("[{:.2}s - {:.2}s] {}", segment.start, segment.end, segment.text);
    /// }
    /// ```
    pub fn transcribe_with_vad(
        &self,
        audio: &[f32],
        options: TranscribeOptions,
        vad_config: Option<vad::VadConfig>,
    ) -> WhisperResult<VadTranscriptionResult> {
        let start_time = std::time::Instant::now();

        // Create VAD detector
        let config = vad_config.unwrap_or_default();
        let mut vad = vad::VoiceActivityDetector::new(config);

        // Detect speech segments
        let speech_segments = vad.detect(audio);

        if speech_segments.is_empty() {
            return Ok(VadTranscriptionResult {
                text: String::new(),
                language: options.language.unwrap_or_else(|| "en".to_string()),
                segments: Vec::new(),
                speech_segments: Vec::new(),
                total_duration_secs: start_time.elapsed().as_secs_f32(),
                speech_duration_secs: 0.0,
            });
        }

        // Extract speech audio segments
        let sample_rate = audio::SAMPLE_RATE as f32;
        let mut speech_audios = Vec::with_capacity(speech_segments.len());
        let mut speech_duration = 0.0f32;

        for segment in &speech_segments {
            let start_sample = (segment.start * sample_rate) as usize;
            let end_sample = ((segment.end * sample_rate) as usize).min(audio.len());

            if end_sample > start_sample {
                speech_audios.push((
                    segment.start,
                    segment.end,
                    audio[start_sample..end_sample].to_vec(),
                ));
                speech_duration += segment.duration();
            }
        }

        // Transcribe each speech segment
        let mut all_segments = Vec::new();
        let mut full_text = String::new();
        let language = options.language.clone().unwrap_or_else(|| "en".to_string());

        for (seg_start, seg_end, speech_audio) in &speech_audios {
            // Transcribe this segment
            let result = self.transcribe(speech_audio, options.clone())?;

            // Create segment with corrected timestamps
            let segment = VadSpeechSegment {
                start: *seg_start,
                end: *seg_end,
                text: result.text.clone(),
                tokens: result
                    .segments
                    .first()
                    .map(|s| s.tokens.clone())
                    .unwrap_or_default(),
            };

            if !full_text.is_empty() {
                full_text.push(' ');
            }
            full_text.push_str(&result.text);

            all_segments.push(segment);
        }

        let total_duration_secs = start_time.elapsed().as_secs_f32();

        Ok(VadTranscriptionResult {
            text: full_text,
            language,
            segments: all_segments,
            speech_segments: speech_segments
                .into_iter()
                .map(|s| (s.start, s.end))
                .collect(),
            total_duration_secs,
            speech_duration_secs: speech_duration,
        })
    }

    /// Transcribe audio with custom silence detector configuration
    ///
    /// Similar to `transcribe_with_vad` but uses silence detection for
    /// segmenting audio based on silence gaps.
    ///
    /// # Arguments
    /// * `audio` - Audio samples (mono, 16kHz, f32 normalized to [-1, 1])
    /// * `options` - Transcription options
    /// * `silence_config` - Optional silence detection configuration
    ///
    /// # Returns
    /// VAD transcription result
    ///
    /// # Errors
    /// Returns error if transcription fails
    pub fn transcribe_with_silence_detection(
        &self,
        audio: &[f32],
        options: TranscribeOptions,
        silence_config: Option<vad::SilenceConfig>,
    ) -> WhisperResult<VadTranscriptionResult> {
        let start_time = std::time::Instant::now();

        // Create silence detector
        let config = silence_config.unwrap_or_default();
        let mut detector = vad::SilenceDetector::new(config, audio::SAMPLE_RATE);

        // Detect silence segments
        let frame_size = 480; // 30ms at 16kHz
        let silence_segments = detector.detect(audio, frame_size);

        // Convert silence segments to speech segments (invert)
        let speech_segments = self.invert_silence_segments(&silence_segments, audio.len());

        if speech_segments.is_empty() {
            return Ok(VadTranscriptionResult {
                text: String::new(),
                language: options.language.unwrap_or_else(|| "en".to_string()),
                segments: Vec::new(),
                speech_segments: Vec::new(),
                total_duration_secs: start_time.elapsed().as_secs_f32(),
                speech_duration_secs: 0.0,
            });
        }

        // Extract and transcribe speech segments
        let sample_rate = audio::SAMPLE_RATE as f32;
        let mut all_segments = Vec::new();
        let mut full_text = String::new();
        let mut speech_duration = 0.0f32;
        let language = options.language.clone().unwrap_or_else(|| "en".to_string());

        for (start, end) in &speech_segments {
            let start_sample = (start * sample_rate) as usize;
            let end_sample = ((end * sample_rate) as usize).min(audio.len());

            if end_sample > start_sample {
                let speech_audio = &audio[start_sample..end_sample];
                let result = self.transcribe(speech_audio, options.clone())?;

                let segment = VadSpeechSegment {
                    start: *start,
                    end: *end,
                    text: result.text.clone(),
                    tokens: result
                        .segments
                        .first()
                        .map(|s| s.tokens.clone())
                        .unwrap_or_default(),
                };

                if !full_text.is_empty() {
                    full_text.push(' ');
                }
                full_text.push_str(&result.text);

                speech_duration += end - start;
                all_segments.push(segment);
            }
        }

        let total_duration_secs = start_time.elapsed().as_secs_f32();

        Ok(VadTranscriptionResult {
            text: full_text,
            language,
            segments: all_segments,
            speech_segments,
            total_duration_secs,
            speech_duration_secs: speech_duration,
        })
    }

    /// Invert silence segments to get speech segments
    fn invert_silence_segments(
        &self,
        silence_segments: &[vad::SilenceSegment],
        audio_len: usize,
    ) -> Vec<(f32, f32)> {
        let _ = self; // Method for consistency with transcription pipeline
        let sample_rate = audio::SAMPLE_RATE as f32;
        let total_duration = audio_len as f32 / sample_rate;
        let mut speech_segments = Vec::new();
        let mut current_pos = 0.0f32;

        for silence in silence_segments {
            if silence.start > current_pos {
                speech_segments.push((current_pos, silence.start));
            }
            current_pos = silence.end;
        }

        // Add final speech segment if there's audio after last silence
        if current_pos < total_duration {
            speech_segments.push((current_pos, total_duration));
        }

        speech_segments
    }

    // =========================================================================
    // Streaming Transcription API (WAPR-101)
    // =========================================================================

    /// Transcribe audio with partial results for real-time streaming
    ///
    /// This method enables real-time transcription by returning partial results
    /// as audio is being accumulated. It's designed for use with the
    /// `StreamingProcessor` and emits interim transcriptions.
    ///
    /// # Arguments
    /// * `partial_audio` - Partial audio buffer (may be incomplete utterance)
    /// * `options` - Transcription options
    /// * `is_final` - Whether this is the final audio chunk
    ///
    /// # Returns
    /// Partial transcription result
    ///
    /// # Errors
    /// Returns error if transcription fails
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use whisper_apr::{WhisperApr, TranscribeOptions};
    ///
    /// let whisper = WhisperApr::tiny();
    ///
    /// // Get partial result during streaming
    /// let partial = whisper.transcribe_partial(&audio_buffer, TranscribeOptions::default(), false)?;
    /// println!("Partial: {}", partial.text);
    ///
    /// // Get final result
    /// let final_result = whisper.transcribe_partial(&audio_buffer, TranscribeOptions::default(), true)?;
    /// println!("Final: {}", final_result.text);
    /// ```
    pub fn transcribe_partial(
        &self,
        partial_audio: &[f32],
        options: TranscribeOptions,
        is_final: bool,
    ) -> WhisperResult<PartialTranscriptionResult> {
        let start_time = std::time::Instant::now();

        // Skip if audio is too short (less than 0.5s)
        let min_samples = (audio::SAMPLE_RATE as f32 * 0.5) as usize;
        if partial_audio.len() < min_samples {
            return Ok(PartialTranscriptionResult {
                text: String::new(),
                language: options.language.unwrap_or_else(|| "en".to_string()),
                is_final,
                confidence: 0.0,
                duration_secs: partial_audio.len() as f32 / audio::SAMPLE_RATE as f32,
                processing_time_secs: start_time.elapsed().as_secs_f32(),
            });
        }

        // Transcribe the partial audio
        let result = self.transcribe(partial_audio, options)?;

        let processing_time = start_time.elapsed().as_secs_f32();

        Ok(PartialTranscriptionResult {
            text: result.text,
            language: result.language,
            is_final,
            confidence: 1.0, // Placeholder - could add proper confidence scoring
            duration_secs: partial_audio.len() as f32 / audio::SAMPLE_RATE as f32,
            processing_time_secs: processing_time,
        })
    }

    /// Create a streaming transcription session
    ///
    /// Returns a `StreamingSession` that manages the streaming processor
    /// and provides partial results as audio is pushed.
    ///
    /// # Arguments
    /// * `options` - Transcription options to use for all partial and final results
    /// * `input_sample_rate` - Sample rate of the input audio
    ///
    /// # Returns
    /// A new streaming session
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use whisper_apr::{WhisperApr, TranscribeOptions};
    ///
    /// let whisper = WhisperApr::tiny();
    /// let mut session = whisper.create_streaming_session(
    ///     TranscribeOptions::default(),
    ///     44100, // Input sample rate from microphone
    /// );
    ///
    /// // Push audio chunks as they arrive
    /// loop {
    ///     let audio_chunk = get_audio_from_microphone();
    ///     if let Some(partial) = session.push(&audio_chunk)? {
    ///         println!("Partial: {}", partial.text);
    ///     }
    ///     if session.has_chunk() {
    ///         let final_result = session.finalize()?;
    ///         println!("Final: {}", final_result.text);
    ///         break;
    ///     }
    /// }
    /// ```
    #[must_use]
    pub fn create_streaming_session(
        &self,
        options: TranscribeOptions,
        input_sample_rate: u32,
    ) -> StreamingSession<'_> {
        let streaming_config = audio::StreamingConfig::with_sample_rate(input_sample_rate);
        let processor = audio::StreamingProcessor::new(streaming_config);

        StreamingSession {
            whisper: self,
            processor,
            options,
            last_partial_text: String::new(),
        }
    }

    /// Transcribe audio and summarize the result using LFM2
    ///
    /// This unified API combines Whisper ASR with LFM2 summarization
    /// in a single operation, implementing the Phase 3 API from spec Section 18.5.
    ///
    /// # Arguments
    /// * `audio` - Audio samples (mono, 16kHz, f32 normalized to [-1, 1])
    /// * `transcribe_options` - Transcription options
    /// * `summarize_options` - LFM2 summarization options
    ///
    /// # Returns
    /// Combined result with transcription and summary
    ///
    /// # Errors
    /// Returns error if transcription or summarization fails
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use whisper_apr::{WhisperApr, TranscribeOptions, SummarizeOptions, model::lfm2::{Lfm2, Lfm2Tokenizer}};
    ///
    /// let whisper = WhisperApr::tiny();
    /// let lfm2 = Lfm2::lfm2_2_6b()?;
    /// let tokenizer = Lfm2Tokenizer::new();
    ///
    /// let result = whisper.transcribe_and_summarize(
    ///     &audio_samples,
    ///     TranscribeOptions::default(),
    ///     SummarizeOptions::new(&lfm2, &tokenizer),
    /// )?;
    ///
    /// println!("Transcript: {}", result.transcription.text);
    /// println!("Summary: {}", result.summary);
    /// ```
    pub fn transcribe_and_summarize(
        &self,
        audio: &[f32],
        transcribe_options: TranscribeOptions,
        summarize_options: SummarizeOptions<'_>,
    ) -> WhisperResult<TranscribeSummaryResult> {
        // Step 1: Transcribe audio
        let transcription = self.transcribe(audio, transcribe_options)?;

        // Skip summarization for empty transcripts
        if transcription.text.trim().is_empty() {
            return Ok(TranscribeSummaryResult {
                transcription,
                summary: String::new(),
                generation_stats: None,
            });
        }

        // Step 2: Tokenize transcript for LFM2
        let input_tokens = summarize_options.tokenizer.encode(&transcription.text);

        // Step 3: Generate summary
        let (output_tokens, stats) = summarize_options.model.generate_with_stats(
            &input_tokens,
            summarize_options.max_tokens,
            summarize_options.temperature,
            Some(|_token: u32, _idx: usize| true), // Continue generating
        )?;

        // Step 4: Decode summary
        let summary = summarize_options.tokenizer.decode(&output_tokens);

        Ok(TranscribeSummaryResult {
            transcription,
            summary,
            generation_stats: Some(stats),
        })
    }
}

/// Result of partial transcription during streaming (WAPR-101)
#[derive(Debug, Clone)]
pub struct PartialTranscriptionResult {
    /// Transcribed text (may be incomplete)
    pub text: String,
    /// Detected or specified language
    pub language: String,
    /// Whether this is the final result
    pub is_final: bool,
    /// Confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// Duration of audio processed in seconds
    pub duration_secs: f32,
    /// Time taken to process in seconds
    pub processing_time_secs: f32,
}

impl PartialTranscriptionResult {
    /// Check if result has any text
    #[must_use]
    pub fn has_text(&self) -> bool {
        !self.text.is_empty()
    }

    /// Check if this is an empty interim result
    #[must_use]
    pub fn is_empty_interim(&self) -> bool {
        self.text.is_empty() && !self.is_final
    }

    /// Get real-time factor (processing time / audio duration)
    #[must_use]
    pub fn real_time_factor(&self) -> f32 {
        if self.duration_secs <= 0.0 {
            0.0
        } else {
            self.processing_time_secs / self.duration_secs
        }
    }
}

/// Streaming transcription session (WAPR-101)
///
/// Manages the streaming processor and provides partial results
/// as audio is accumulated.
#[derive(Debug)]
pub struct StreamingSession<'a> {
    /// Reference to the Whisper model
    whisper: &'a WhisperApr,
    /// Streaming processor
    processor: audio::StreamingProcessor,
    /// Transcription options
    options: TranscribeOptions,
    /// Last partial text (for deduplication)
    last_partial_text: String,
}

impl StreamingSession<'_> {
    /// Push audio samples and return any completed chunk(s) or partial result
    ///
    /// When pushed audio completes one or more chunks (including pushes longer
    /// than 30 seconds), every ready chunk is transcribed and concatenated into
    /// a final `PartialTranscriptionResult` (`is_final: true`) instead of
    /// stalling or dropping unread samples.
    ///
    /// # Arguments
    /// * `audio` - Audio samples at the configured input sample rate
    ///
    /// # Returns
    /// Optional transcription result (final if one or more chunks completed,
    /// interim partial if enough speech accumulated, or `None` for silence)
    ///
    /// # Errors
    /// Returns error if transcription fails
    pub fn push(&mut self, audio: &[f32]) -> WhisperResult<Option<PartialTranscriptionResult>> {
        let whisper = self.whisper;
        let options = self.options.clone();
        Self::push_processor_with_result(
            &mut self.processor,
            &mut self.last_partial_text,
            audio,
            |chunk, is_final| whisper.transcribe_partial(chunk, options.clone(), is_final),
        )
    }

    /// Push audio samples using a custom transcription closure
    ///
    /// Provides a model-free seam (analogous to `WhisperApr::transcribe_windows`)
    /// so callers and tests can verify multi-chunk streaming without loading
    /// full model weights.
    ///
    /// # Errors
    /// Returns any error returned by `transcribe`
    pub fn push_with<F>(
        &mut self,
        audio: &[f32],
        transcribe: F,
    ) -> WhisperResult<Option<PartialTranscriptionResult>>
    where
        F: FnMut(&[f32]) -> WhisperResult<String>,
    {
        let language = self.options.language.as_deref().unwrap_or("en");
        Self::push_processor_with(
            &mut self.processor,
            &mut self.last_partial_text,
            language,
            audio,
            transcribe,
        )
    }

    /// Push audio through a standalone `StreamingProcessor` using a custom
    /// transcription closure (model-free testable seam).
    ///
    /// # Errors
    /// Returns any error returned by `transcribe`
    pub(crate) fn push_processor_with<F>(
        processor: &mut audio::StreamingProcessor,
        last_partial_text: &mut String,
        language: &str,
        audio: &[f32],
        mut transcribe: F,
    ) -> WhisperResult<Option<PartialTranscriptionResult>>
    where
        F: FnMut(&[f32]) -> WhisperResult<String>,
    {
        let lang = language.to_string();
        Self::push_processor_with_result(processor, last_partial_text, audio, |chunk, is_final| {
            let text = transcribe(chunk)?;
            let duration_secs = chunk.len() as f32 / audio::SAMPLE_RATE as f32;
            Ok(PartialTranscriptionResult {
                text,
                language: lang.clone(),
                is_final,
                confidence: 1.0,
                duration_secs,
                processing_time_secs: 0.0,
            })
        })
    }

    /// Core streaming push loop shared by native and WASM sessions.
    pub(crate) fn push_processor_with_result<F>(
        processor: &mut audio::StreamingProcessor,
        last_partial_text: &mut String,
        audio: &[f32],
        mut transcribe: F,
    ) -> WhisperResult<Option<PartialTranscriptionResult>>
    where
        F: FnMut(&[f32], bool) -> WhisperResult<PartialTranscriptionResult>,
    {
        let mut combined: Option<PartialTranscriptionResult> = None;

        if audio.is_empty() {
            Self::drain_ready_chunks(processor, last_partial_text, &mut combined, &mut transcribe)?;
        } else {
            Self::push_audio_slices(
                processor,
                last_partial_text,
                audio,
                &mut combined,
                &mut transcribe,
            )?;
        }

        if combined.is_some() {
            return Ok(combined);
        }

        // Check for interim partial result when no full chunk completed
        if processor.has_partial() {
            if let Some(partial_audio) = processor.get_partial() {
                let result = transcribe(&partial_audio, false)?;
                if result.text != *last_partial_text {
                    result.text.clone_into(last_partial_text);
                    return Ok(Some(result));
                }
            }
        }

        Ok(None)
    }

    /// Feed `audio` in ring-buffer-sized slices, draining ready chunks fail-closed.
    fn push_audio_slices<F>(
        processor: &mut audio::StreamingProcessor,
        last_partial_text: &mut String,
        audio: &[f32],
        combined: &mut Option<PartialTranscriptionResult>,
        transcribe: &mut F,
    ) -> WhisperResult<()>
    where
        F: FnMut(&[f32], bool) -> WhisperResult<PartialTranscriptionResult>,
    {
        let mut offset = 0;
        while offset < audio.len() {
            if processor.input_available_write() == 0 {
                Self::drain_ready_chunks(processor, last_partial_text, combined, transcribe)?;
            }
            let avail = processor.input_available_write();
            if avail == 0 {
                return Err(crate::WhisperError::Audio(
                    "streaming input buffer is full and cannot drain".to_string(),
                ));
            }
            let end = offset.saturating_add(avail).min(audio.len());
            processor.push_audio(&audio[offset..end]);
            offset = end;
            Self::drain_ready_chunks(processor, last_partial_text, combined, transcribe)?;
        }
        Ok(())
    }

    /// Drain all ready chunks from `processor`, transcribing and merging each one.
    fn drain_ready_chunks<F>(
        processor: &mut audio::StreamingProcessor,
        last_partial_text: &mut String,
        combined: &mut Option<PartialTranscriptionResult>,
        transcribe: &mut F,
    ) -> WhisperResult<()>
    where
        F: FnMut(&[f32], bool) -> WhisperResult<PartialTranscriptionResult>,
    {
        loop {
            processor.process();
            if !processor.has_chunk() {
                break;
            }
            let Some(chunk) = processor.get_chunk() else {
                break;
            };
            if chunk.is_empty() {
                break;
            }
            let result = transcribe(&chunk, true)?;
            Self::merge_partial_result(combined, result);
            last_partial_text.clear();
        }
        Ok(())
    }

    /// Merge a newly transcribed chunk result into an accumulator.
    fn merge_partial_result(
        acc: &mut Option<PartialTranscriptionResult>,
        mut next: PartialTranscriptionResult,
    ) {
        let Some(existing) = acc.as_mut() else {
            next.text = next.text.trim().to_string();
            *acc = Some(next);
            return;
        };
        let next_trimmed = next.text.trim();
        if !next_trimmed.is_empty() {
            if !existing.text.trim().is_empty() {
                existing.text.push(' ');
            }
            existing.text.push_str(next_trimmed);
        }
        existing.is_final = existing.is_final || next.is_final;
        existing.duration_secs += next.duration_secs;
        existing.processing_time_secs += next.processing_time_secs;
        existing.confidence = next.confidence;
    }

    /// Check if a full chunk is ready
    #[must_use]
    pub fn has_chunk(&self) -> bool {
        self.processor.has_chunk()
    }

    /// Check for pending events
    #[must_use]
    pub fn has_events(&self) -> bool {
        self.processor.has_events()
    }

    /// Drain and return all pending events
    pub fn drain_events(&mut self) -> Vec<audio::StreamingEvent> {
        self.processor.drain_events()
    }

    /// Get the final transcription for the accumulated chunk
    ///
    /// # Returns
    /// Final transcription result
    ///
    /// # Errors
    /// Returns error if no chunk is ready or transcription fails
    pub fn finalize(&mut self) -> WhisperResult<PartialTranscriptionResult> {
        let chunk = self
            .processor
            .get_chunk()
            .ok_or_else(|| WhisperError::Audio("no chunk ready for finalization".into()))?;

        let result = self
            .whisper
            .transcribe_partial(&chunk, self.options.clone(), true)?;
        self.last_partial_text.clear();

        Ok(result)
    }

    /// Flush any remaining audio and get final result
    ///
    /// # Returns
    /// Optional final transcription if there was audio to process
    ///
    /// # Errors
    /// Returns error if transcription fails
    pub fn flush(&mut self) -> WhisperResult<Option<PartialTranscriptionResult>> {
        let whisper = self.whisper;
        let options = self.options.clone();
        Self::flush_processor_with_result(
            &mut self.processor,
            &mut self.last_partial_text,
            |chunk, is_final| whisper.transcribe_partial(chunk, options.clone(), is_final),
        )
    }

    /// Flush any remaining audio using a custom transcription closure
    ///
    /// # Errors
    /// Returns any error returned by `transcribe`
    pub fn flush_with<F>(
        &mut self,
        transcribe: F,
    ) -> WhisperResult<Option<PartialTranscriptionResult>>
    where
        F: FnMut(&[f32]) -> WhisperResult<String>,
    {
        let language = self.options.language.as_deref().unwrap_or("en");
        Self::flush_processor_with(
            &mut self.processor,
            &mut self.last_partial_text,
            language,
            transcribe,
        )
    }

    /// Flush a standalone `StreamingProcessor` using a custom transcription closure
    ///
    /// # Errors
    /// Returns any error returned by `transcribe`
    pub(crate) fn flush_processor_with<F>(
        processor: &mut audio::StreamingProcessor,
        last_partial_text: &mut String,
        language: &str,
        mut transcribe: F,
    ) -> WhisperResult<Option<PartialTranscriptionResult>>
    where
        F: FnMut(&[f32]) -> WhisperResult<String>,
    {
        let lang = language.to_string();
        Self::flush_processor_with_result(processor, last_partial_text, |chunk, is_final| {
            let text = transcribe(chunk)?;
            let duration_secs = chunk.len() as f32 / audio::SAMPLE_RATE as f32;
            Ok(PartialTranscriptionResult {
                text,
                language: lang.clone(),
                is_final,
                confidence: 1.0,
                duration_secs,
                processing_time_secs: 0.0,
            })
        })
    }

    /// Core streaming flush shared by native and WASM sessions.
    pub(crate) fn flush_processor_with_result<F>(
        processor: &mut audio::StreamingProcessor,
        last_partial_text: &mut String,
        mut transcribe: F,
    ) -> WhisperResult<Option<PartialTranscriptionResult>>
    where
        F: FnMut(&[f32], bool) -> WhisperResult<PartialTranscriptionResult>,
    {
        let mut combined: Option<PartialTranscriptionResult> = None;
        Self::drain_ready_chunks(processor, last_partial_text, &mut combined, &mut transcribe)?;

        if let Some(chunk) = processor.flush() {
            let result = transcribe(&chunk, true)?;
            Self::merge_partial_result(&mut combined, result);
            last_partial_text.clear();
        }

        Ok(combined)
    }

    /// Reset the session state
    pub fn reset(&mut self) {
        self.processor.reset();
        self.last_partial_text.clear();
    }

    /// Get streaming processor state
    #[must_use]
    pub fn state(&self) -> audio::ProcessorState {
        self.processor.state()
    }

    /// Get chunk progress (0.0 - 1.0)
    #[must_use]
    pub fn chunk_progress(&self) -> f32 {
        self.processor.chunk_progress()
    }

    /// Get partial duration in seconds
    #[must_use]
    pub fn partial_duration(&self) -> f32 {
        self.processor.partial_duration()
    }

    /// Set partial result threshold in seconds
    pub fn set_partial_threshold(&mut self, seconds: f32) {
        self.processor.set_partial_threshold(seconds);
    }
}

/// Result of VAD-triggered transcription (WAPR-093)
#[derive(Debug, Clone)]
pub struct VadTranscriptionResult {
    /// Full transcribed text (concatenated from all speech segments)
    pub text: String,
    /// Detected or specified language
    pub language: String,
    /// Transcribed speech segments with timestamps
    pub segments: Vec<VadSpeechSegment>,
    /// Raw speech segment timestamps (start, end) in seconds
    pub speech_segments: Vec<(f32, f32)>,
    /// Total processing time in seconds
    pub total_duration_secs: f32,
    /// Total speech duration in seconds (excludes silence)
    pub speech_duration_secs: f32,
}

impl VadTranscriptionResult {
    /// Get number of speech segments
    #[must_use]
    pub fn num_segments(&self) -> usize {
        self.segments.len()
    }

    /// Check if any speech was detected
    #[must_use]
    pub fn has_speech(&self) -> bool {
        !self.segments.is_empty()
    }

    /// Get silence ratio (0.0 = all speech, 1.0 = all silence)
    #[must_use]
    pub fn silence_ratio(&self, audio_duration: f32) -> f32 {
        if audio_duration <= 0.0 {
            return 1.0;
        }
        1.0 - (self.speech_duration_secs / audio_duration)
    }

    /// Get the first segment (if any)
    #[must_use]
    pub fn first_segment(&self) -> Option<&VadSpeechSegment> {
        self.segments.first()
    }

    /// Get the last segment (if any)
    #[must_use]
    pub fn last_segment(&self) -> Option<&VadSpeechSegment> {
        self.segments.last()
    }

    /// Iterate over segments
    pub fn iter(&self) -> impl Iterator<Item = &VadSpeechSegment> {
        self.segments.iter()
    }
}

/// A speech segment detected by VAD (WAPR-093)
#[derive(Debug, Clone)]
pub struct VadSpeechSegment {
    /// Start time in seconds
    pub start: f32,
    /// End time in seconds
    pub end: f32,
    /// Transcribed text for this segment
    pub text: String,
    /// Token IDs for this segment
    pub tokens: Vec<u32>,
}

impl VadSpeechSegment {
    /// Get duration of this segment
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.end - self.start
    }

    /// Check if segment has text
    #[must_use]
    pub fn has_text(&self) -> bool {
        !self.text.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_options() {
        let options = TranscribeOptions::default();
        assert!(options.language.is_none());
        assert_eq!(options.task, Task::Transcribe);
        assert!(!options.word_timestamps);
        assert!(options.prompt.is_none());
        assert!(options.hotwords.is_empty());
    }

    #[test]
    fn test_options_with_prompt() {
        let options = TranscribeOptions {
            prompt: Some("This lecture covers AWS, YAML, and Rust programming.".into()),
            ..TranscribeOptions::default()
        };
        assert_eq!(
            options.prompt.as_deref(),
            Some("This lecture covers AWS, YAML, and Rust programming.")
        );
    }

    #[test]
    fn test_options_with_hotwords() {
        let options = TranscribeOptions {
            hotwords: vec!["AWS".into(), "YAML".into(), "SIMD".into(), "Rust".into()],
            ..TranscribeOptions::default()
        };
        assert_eq!(options.hotwords.len(), 4);
        assert_eq!(options.hotwords[0], "AWS");
    }

    #[test]
    fn test_options_with_prompt_and_hotwords() {
        let options = TranscribeOptions {
            language: Some("en".into()),
            prompt: Some("Technical lecture on cloud computing".into()),
            hotwords: vec!["Kubernetes".into(), "Docker".into()],
            ..TranscribeOptions::default()
        };
        assert!(options.prompt.is_some());
        assert_eq!(options.hotwords.len(), 2);
        assert_eq!(options.language, Some("en".into()));
    }

    #[test]
    fn test_decoding_strategy_default() {
        let strategy = DecodingStrategy::default();
        assert!(matches!(strategy, DecodingStrategy::Greedy));
    }

    // =========================================================================
    // WhisperApr Tests
    // =========================================================================

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_tiny() {
        let whisper = WhisperApr::tiny();
        assert_eq!(whisper.model_type(), ModelType::Tiny);
        assert_eq!(whisper.config().n_audio_layer, 4);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_base() {
        let whisper = WhisperApr::base();
        assert_eq!(whisper.model_type(), ModelType::Base);
        assert_eq!(whisper.config().n_audio_layer, 6);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_memory_size() {
        let tiny = WhisperApr::tiny();
        let base = WhisperApr::base();

        assert!(tiny.memory_size() < base.memory_size());
        assert!(tiny.memory_size() > 100_000_000); // > 100MB
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_initial_tokens() {
        let whisper = WhisperApr::tiny();

        let tokens = whisper.get_initial_tokens("en", Task::Transcribe);
        assert_eq!(tokens[0], tokenizer::special_tokens::SOT);
        assert!(tokens.len() >= 3); // SOT, lang, task

        let translate_tokens = whisper.get_initial_tokens("es", Task::Translate);
        assert!(translate_tokens.contains(&tokenizer::special_tokens::TRANSLATE));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_set_resampler() {
        let mut whisper = WhisperApr::tiny();

        // No resampler by default
        assert!(whisper.resampler.is_none());

        // Set 44100 Hz resampler
        whisper.set_resampler(44100).expect("should succeed");
        assert!(whisper.resampler.is_some());

        // Setting 16000 should clear resampler
        whisper.set_resampler(16000).expect("should succeed");
        assert!(whisper.resampler.is_none());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_resample_passthrough() {
        let whisper = WhisperApr::tiny();
        let audio = vec![0.1, 0.2, 0.3, 0.4];

        // Without resampler, should return copy
        let resampled = whisper.resample(&audio).expect("should succeed");
        assert_eq!(resampled, audio);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_resample_with_resampler() {
        let mut whisper = WhisperApr::tiny();
        whisper.set_resampler(32000).expect("should succeed");

        // Generate a simple sine wave at 32kHz (0.5 second)
        let n_samples = 16000;
        let audio: Vec<f32> = (0..n_samples)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 32000.0).sin())
            .collect();

        let resampled = whisper.resample(&audio).expect("should succeed");

        // Should have approximately half as many samples (32kHz -> 16kHz)
        assert!(resampled.len() > n_samples / 3);
        assert!(resampled.len() < n_samples);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_tokenizer() {
        let whisper = WhisperApr::tiny();
        let tokenizer = whisper.tokenizer();

        // Tokenizer should be accessible (with base tokens we have 256)
        let vocab_size = tokenizer.vocab_size();
        assert!(
            vocab_size >= 256,
            "vocab_size should include base byte tokens"
        );
    }

    #[test]
    fn test_transcribe_options_with_language() {
        let options = TranscribeOptions {
            language: Some("es".to_string()),
            task: Task::Transcribe,
            strategy: DecodingStrategy::Greedy,
            word_timestamps: false,
            profile: false,
            ..Default::default()
        };

        assert_eq!(options.language, Some("es".to_string()));
    }

    #[test]
    fn test_transcribe_options_beam_search() {
        let options = TranscribeOptions {
            language: None,
            task: Task::Transcribe,
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 5,
                temperature: 0.0,
                patience: 1.0,
            },
            word_timestamps: false,
            profile: false,
            ..Default::default()
        };

        assert!(matches!(
            options.strategy,
            DecodingStrategy::BeamSearch { .. }
        ));
    }

    #[test]
    fn test_segment_struct() {
        let segment = Segment {
            start: 0.0,
            end: 2.5,
            text: "Hello world".to_string(),
            tokens: vec![1, 2, 3],
            words: Vec::new(),
        };

        assert!((segment.start - 0.0).abs() < f32::EPSILON);
        assert!((segment.end - 2.5).abs() < f32::EPSILON);
        assert_eq!(segment.text, "Hello world");
        assert_eq!(segment.tokens.len(), 3);
    }

    #[test]
    fn test_transcription_result_struct() {
        let result = TranscriptionResult {
            text: "Test transcription".to_string(),
            language: "en".to_string(),
            segments: vec![],
            profiling: None,
        };

        assert_eq!(result.text, "Test transcription");
        assert_eq!(result.language, "en");
        assert!(result.segments.is_empty());
    }

    // =========================================================================
    // Model Loading Tests
    // =========================================================================

    #[test]
    fn test_load_from_apr_basic() {
        // Create a minimal valid .apr file
        let data = format::create_test_apr();

        let result = WhisperApr::load_from_apr(&data);
        assert!(result.is_ok());

        let whisper = result.expect("should load");
        assert_eq!(whisper.model_type(), ModelType::Tiny);
    }

    #[test]
    fn test_load_from_apr_with_progress_callback() {
        let data = format::create_test_apr();

        let mut progress_updates = Vec::new();
        let mut callback = |p: &progress::Progress| {
            progress_updates.push(p.percent());
        };

        let result = WhisperApr::load_from_apr_with_progress(&data, &mut callback);
        assert!(result.is_ok());

        // Should have received multiple progress updates
        assert!(!progress_updates.is_empty());
    }

    #[test]
    fn test_load_from_apr_invalid_magic() {
        let mut data = format::create_test_apr();
        data[0] = b'X'; // Corrupt magic

        let result = WhisperApr::load_from_apr(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_load_from_apr_too_short() {
        let data = vec![b'A', b'P', b'R', b'1']; // Only magic, no header

        let result = WhisperApr::load_from_apr(&data);
        assert!(result.is_err());
    }

    // #94: a shipped v1 (APR1) artifact must be refused by version, naming it.
    #[test]
    fn test_load_from_apr_refuses_v1_artifact_by_version() {
        let mut data = b"APR1".to_vec();
        data.extend_from_slice(&[0u8; 256]);

        let err = WhisperApr::load_from_apr(&data)
            .err()
            .expect("v1 must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("incompatible") && msg.contains("version 1"),
            "refusal must name the version: {msg}"
        );
    }

    // #94 must-RED: a body byte changed under an unchanged CRC32 trailer must be
    // refused as a checksum failure, not by an incidental structural parse error.
    #[test]
    fn test_load_from_apr_refuses_corrupted_checksum() {
        let mut data = format::create_test_apr();
        assert!(
            format::precheck_apr_bytes(&data).is_ok(),
            "unmodified fixture must pass"
        );
        let body_last = data.len() - 5; // last body byte, just before the 4-byte CRC trailer
        data[body_last] ^= 0xFF;

        let err = WhisperApr::load_from_apr(&data)
            .err()
            .expect("a corrupted-checksum file must be refused");
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("checksum"),
            "refusal must name a checksum failure, got: {msg}"
        );
    }

    #[test]
    fn test_load_from_apr_f16_owned_and_bit_exact_embedding() {
        // Minimal 1-layer Whisper config with tiny dimensions for fast f16 round-trip verification
        let cfg = model::ModelConfig {
            model_type: ModelType::Tiny,
            n_vocab: 32,
            n_audio_ctx: 8,
            n_audio_state: 8,
            n_audio_head: 2,
            n_audio_layer: 1,
            n_text_ctx: 8,
            n_text_state: 8,
            n_text_head: 2,
            n_text_layer: 1,
            n_mels: 80,
            audio_frontend: model::AudioFrontend::MelFilterbank,
            positional_encoding: model::PositionalEncoding::Sinusoidal,
            ffn_activation: format::FfnActivation::Gelu,
            attention_type: model::AttentionType::Mha,
            model_family: format::ModelFamily::Whisper,
        };
        let meta = format::build_whisper_metadata(&cfg, "test-f16");
        let mut writer = format::AprV2Writer::new(meta);

        let f16_bytes = |bits: &[u16]| -> Vec<u8> {
            let mut out = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                out.extend_from_slice(&b.to_le_bytes());
            }
            out
        };
        let mk_f16 = |len: usize, seed: usize| -> Vec<u16> {
            (0..len)
                .map(|i| {
                    let v = (((i + seed) % 19) as f32 - 9.0) * 0.05;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };

        let d = cfg.n_audio_state as usize;
        let d_ff = d * 4;
        let n_vocab = cfg.n_vocab as usize;

        // First .weight tensor determines is_f16
        let emb_bits = mk_f16(n_vocab * d, 7);
        writer.add_tensor(
            "decoder.embed_tokens.weight",
            format::TensorDType::F16,
            vec![n_vocab, d],
            f16_bytes(&emb_bits),
        );

        // Encoder layer 0 f16 projections
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            writer.add_tensor(
                format!("encoder.layers.0.self_attn.{proj}.weight"),
                format::TensorDType::F16,
                vec![d, d],
                f16_bytes(&mk_f16(d * d, proj.len())),
            );
        }
        writer.add_tensor(
            "encoder.layers.0.fc1.weight",
            format::TensorDType::F16,
            vec![d_ff, d],
            f16_bytes(&mk_f16(d_ff * d, 11)),
        );
        writer.add_tensor(
            "encoder.layers.0.fc2.weight",
            format::TensorDType::F16,
            vec![d, d_ff],
            f16_bytes(&mk_f16(d * d_ff, 13)),
        );

        // Decoder layer 0 f16 projections
        for attn in ["self_attn", "encoder_attn"] {
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                writer.add_tensor(
                    format!("decoder.layers.0.{attn}.{proj}.weight"),
                    format::TensorDType::F16,
                    vec![d, d],
                    f16_bytes(&mk_f16(d * d, attn.len() + proj.len())),
                );
            }
        }
        writer.add_tensor(
            "decoder.layers.0.fc1.weight",
            format::TensorDType::F16,
            vec![d_ff, d],
            f16_bytes(&mk_f16(d_ff * d, 17)),
        );
        writer.add_tensor(
            "decoder.layers.0.fc2.weight",
            format::TensorDType::F16,
            vec![d, d_ff],
            f16_bytes(&mk_f16(d * d_ff, 19)),
        );

        let bytes = writer.write().expect("writer should succeed");
        let whisper = WhisperApr::load_from_apr(&bytes).expect("f16 apr should load");

        // Encoder & decoder weights stored as fp16 with empty f32 buffers
        let enc_blk = &whisper.encoder().blocks()[0];
        assert!(enc_blk.self_attn.w_q().weight.is_empty());
        assert!(enc_blk.self_attn.w_q().weight_f16().is_some());
        assert!(enc_blk.ffn.fc1.weight.is_empty());
        assert!(enc_blk.ffn.fc1.weight_f16().is_some());

        let dec_blk = &whisper.decoder().blocks()[0];
        assert!(dec_blk.self_attn.w_q().weight.is_empty());
        assert!(dec_blk.self_attn.w_q().weight_f16().is_some());
        assert!(dec_blk.self_attn.has_fused_qkv());
        assert!(dec_blk.cross_attn.has_fused_qkv());

        // Token embedding fp16 is bit-exact to the stored APR tensor (zero f16->f32->f16 re-quant)
        assert_eq!(
            whisper.decoder().token_embedding_f16(),
            Some(emb_bits.as_slice())
        );
        assert_eq!(whisper.decoder().token_embedding().len(), n_vocab * d);

        // Single-token and multi-token forward passes run cleanly with finite logits
        let enc_out = vec![0.1_f32; 4 * d];
        let logits_1 = whisper
            .decoder()
            .forward(&[1], &enc_out)
            .expect("single-token decode");
        assert_eq!(logits_1.len(), n_vocab);
        assert!(logits_1.iter().all(|v| v.is_finite()));

        let logits_2 = whisper
            .decoder()
            .forward(&[1, 2], &enc_out)
            .expect("multi-token decode");
        assert_eq!(logits_2.len(), 2 * n_vocab);
        assert!(logits_2.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_load_from_apr_partial_fixture_still_runnable() {
        // create_test_apr() has no layer weight tensors; ensure fallback allocation keeps it runnable
        let data = format::create_test_apr();
        let whisper = WhisperApr::load_from_apr(&data).expect("partial fixture should load");
        let enc_blk = &whisper.encoder().blocks()[0];
        assert!(!enc_blk.self_attn.w_q().weight.is_empty());
        let dec_blk = &whisper.decoder().blocks()[0];
        assert!(dec_blk.self_attn.w_q().weight_f16().is_some());
        assert_eq!(
            whisper.decoder().token_embedding().len(),
            whisper.decoder().n_vocab() * whisper.decoder().d_model()
        );
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_encoder_mut_accessor() {
        let mut whisper = WhisperApr::tiny();
        let encoder = whisper.encoder_mut();
        assert_eq!(encoder.n_layers(), 4);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_decoder_mut_accessor() {
        let mut whisper = WhisperApr::tiny();
        let decoder = whisper.decoder_mut();
        assert_eq!(decoder.n_layers(), 4);
    }

    // =========================================================================
    // Integration Tests - Full Pipeline
    // =========================================================================

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_full_pipeline_tiny_model() {
        // Create model
        let whisper = WhisperApr::tiny();
        assert_eq!(whisper.model_type(), ModelType::Tiny);

        // Verify model components
        assert_eq!(whisper.config().n_audio_layer, 4);
        assert_eq!(whisper.config().n_text_layer, 4);
        assert_eq!(whisper.config().n_audio_state, 384);
        assert_eq!(whisper.config().n_text_state, 384);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_full_pipeline_base_model() {
        // Create model
        let whisper = WhisperApr::base();
        assert_eq!(whisper.model_type(), ModelType::Base);

        // Verify model components
        assert_eq!(whisper.config().n_audio_layer, 6);
        assert_eq!(whisper.config().n_text_layer, 6);
        assert_eq!(whisper.config().n_audio_state, 512);
        assert_eq!(whisper.config().n_text_state, 512);
    }

    #[test]
    fn test_transcribe_options_all_strategies() {
        // Test greedy
        let opts_greedy = TranscribeOptions::default();
        assert!(matches!(opts_greedy.strategy, DecodingStrategy::Greedy));

        // Test beam search
        let opts_beam = TranscribeOptions {
            language: Some("en".to_string()),
            task: Task::Transcribe,
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 5,
                temperature: 0.0,
                patience: 1.0,
            },
            word_timestamps: false,
            profile: false,
            ..Default::default()
        };
        assert!(matches!(
            opts_beam.strategy,
            DecodingStrategy::BeamSearch { .. }
        ));

        // Test sampling
        let opts_sampling = TranscribeOptions {
            language: None,
            task: Task::Translate,
            strategy: DecodingStrategy::Sampling {
                temperature: 0.7,
                top_k: Some(50),
                top_p: Some(0.9),
            },
            word_timestamps: true,
            profile: false,
            ..Default::default()
        };
        assert!(matches!(
            opts_sampling.strategy,
            DecodingStrategy::Sampling { .. }
        ));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_memory_estimation_consistency() {
        let tiny = WhisperApr::tiny();
        let base = WhisperApr::base();

        // Base should require more memory
        assert!(base.config().weights_memory_mb() > tiny.config().weights_memory_mb());
        assert!(base.config().peak_memory_mb() > tiny.config().peak_memory_mb());
        assert!(base.config().parameter_count() > tiny.config().parameter_count());
    }

    #[test]
    fn test_simd_operations_integration() {
        use crate::simd;

        // Test that SIMD module is accessible and works
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![5.0, 6.0, 7.0, 8.0];

        // Vector operations
        let sum = simd::add(&a, &b);
        assert_eq!(sum.len(), 4);
        assert!((sum[0] - 6.0).abs() < 1e-5);
        assert!((sum[3] - 12.0).abs() < 1e-5);

        // Softmax
        let softmax = simd::softmax(&a);
        let sum_softmax: f32 = softmax.iter().sum();
        assert!((sum_softmax - 1.0).abs() < 1e-5);

        // Matrix operations
        let mat_a = vec![1.0, 2.0, 3.0, 4.0]; // 2x2
        let mat_b = vec![5.0, 6.0, 7.0, 8.0]; // 2x2
        let result = simd::matmul(&mat_a, &mat_b, 2, 2, 2);
        assert_eq!(result.len(), 4);
    }

    #[test]
    fn test_memory_pool_integration() {
        use crate::memory::{get_buffer, pool_stats, return_buffer, MemoryPool};

        // Create a pool
        let pool = MemoryPool::new();

        // Allocate and reuse buffers
        let buf1 = pool.get(1024);
        assert_eq!(buf1.len(), 1024);
        pool.return_buffer(buf1);

        let buf2 = pool.get(1024);
        assert_eq!(buf2.len(), 1024);

        // Should have hit the pool
        let stats = pool.stats();
        assert_eq!(stats.hits, 1);

        // Test thread-local pool
        let tlbuf = get_buffer(512);
        assert_eq!(tlbuf.len(), 512);
        return_buffer(tlbuf);

        let tl_stats = pool_stats();
        assert!(tl_stats.allocations > 0);
    }

    #[test]
    fn test_audio_resampling_integration() {
        use audio::SincResampler;

        // Create resampler 44100 -> 16000
        let resampler = SincResampler::new(44100, 16000).expect("resampler should work");

        // Generate test audio (440Hz sine wave at 44100 Hz, 100ms)
        let duration_ms = 100;
        let samples_at_44100 = (44100 * duration_ms) / 1000;
        let input: Vec<f32> = (0..samples_at_44100)
            .map(|i| {
                let t = i as f32 / 44100.0;
                (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();

        let output = resampler.resample(&input).expect("resample should work");

        // Output should be approximately 16000/44100 of input length
        let expected_len = (input.len() as f32 * 16000.0 / 44100.0) as usize;
        assert!(
            (output.len() as i32 - expected_len as i32).abs() < 10,
            "output len {} vs expected ~{}",
            output.len(),
            expected_len
        );
    }

    #[test]
    fn test_vad_integration() {
        use vad::VadConfig;

        // Test VAD config defaults
        let config = VadConfig::default();
        assert!(config.energy_threshold > 0.0);
        assert!(config.zcr_threshold > 0.0);
        assert!(config.min_speech_frames > 0);
    }

    // =========================================================================
    // VAD-Triggered Transcription Tests (WAPR-093)
    // =========================================================================

    #[test]
    fn test_vad_transcription_result_new() {
        let result = VadTranscriptionResult {
            text: "hello world".to_string(),
            language: "en".to_string(),
            segments: vec![],
            speech_segments: vec![],
            total_duration_secs: 1.0,
            speech_duration_secs: 0.5,
        };

        assert_eq!(result.text, "hello world");
        assert_eq!(result.language, "en");
        assert!(!result.has_speech());
        assert_eq!(result.num_segments(), 0);
    }

    #[test]
    fn test_vad_transcription_result_with_segments() {
        let result = VadTranscriptionResult {
            text: "hello world".to_string(),
            language: "en".to_string(),
            segments: vec![
                VadSpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    text: "hello".to_string(),
                    tokens: vec![1, 2],
                },
                VadSpeechSegment {
                    start: 1.5,
                    end: 2.5,
                    text: "world".to_string(),
                    tokens: vec![3, 4],
                },
            ],
            speech_segments: vec![(0.0, 1.0), (1.5, 2.5)],
            total_duration_secs: 3.0,
            speech_duration_secs: 2.0,
        };

        assert!(result.has_speech());
        assert_eq!(result.num_segments(), 2);
        assert!(result.first_segment().is_some());
        assert!(result.last_segment().is_some());
        assert_eq!(
            result.first_segment().map(|s| &s.text),
            Some(&"hello".to_string())
        );
        assert_eq!(
            result.last_segment().map(|s| &s.text),
            Some(&"world".to_string())
        );
    }

    #[test]
    fn test_vad_transcription_result_silence_ratio() {
        let result = VadTranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            segments: vec![],
            speech_segments: vec![],
            total_duration_secs: 1.0,
            speech_duration_secs: 0.5,
        };

        let ratio = result.silence_ratio(2.0);
        assert!((ratio - 0.75).abs() < 0.01); // 0.5 speech in 2.0 total = 0.75 silence
    }

    #[test]
    fn test_vad_transcription_result_silence_ratio_zero_duration() {
        let result = VadTranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            segments: vec![],
            speech_segments: vec![],
            total_duration_secs: 0.0,
            speech_duration_secs: 0.0,
        };

        let ratio = result.silence_ratio(0.0);
        assert!((ratio - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_vad_transcription_result_iter() {
        let result = VadTranscriptionResult {
            text: "a b".to_string(),
            language: "en".to_string(),
            segments: vec![
                VadSpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    text: "a".to_string(),
                    tokens: vec![1],
                },
                VadSpeechSegment {
                    start: 1.0,
                    end: 2.0,
                    text: "b".to_string(),
                    tokens: vec![2],
                },
            ],
            speech_segments: vec![(0.0, 1.0), (1.0, 2.0)],
            total_duration_secs: 2.0,
            speech_duration_secs: 2.0,
        };

        let texts: Vec<_> = result.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, vec!["a", "b"]);
    }

    #[test]
    fn test_vad_speech_segment_duration() {
        let segment = VadSpeechSegment {
            start: 1.5,
            end: 3.0,
            text: "test".to_string(),
            tokens: vec![1, 2, 3],
        };

        assert!((segment.duration() - 1.5).abs() < 0.01);
    }

    #[test]
    fn test_vad_speech_segment_has_text() {
        let with_text = VadSpeechSegment {
            start: 0.0,
            end: 1.0,
            text: "hello".to_string(),
            tokens: vec![1],
        };
        let empty = VadSpeechSegment {
            start: 0.0,
            end: 1.0,
            text: String::new(),
            tokens: vec![],
        };

        assert!(with_text.has_text());
        assert!(!empty.has_text());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_transcribe_with_vad_silence_only() {
        let whisper = WhisperApr::tiny();
        let silence = vec![0.0; 16000]; // 1 second of silence

        let result = whisper
            .transcribe_with_vad(&silence, TranscribeOptions::default(), None)
            .expect("should succeed");

        assert!(!result.has_speech());
        assert_eq!(result.num_segments(), 0);
        assert!(result.text.is_empty());
    }

    #[test]
    fn test_transcribe_with_silence_detection_config() {
        // Test that silence config can be created and used
        let config = vad::SilenceConfig::new()
            .with_min_silence_duration(0.3)
            .with_max_silence_duration(2.0)
            .with_silence_threshold(0.001);

        assert!((config.min_silence_duration - 0.3).abs() < 0.01);
        assert!((config.max_silence_duration - 2.0).abs() < 0.01);
        assert!((config.silence_threshold - 0.001).abs() < 0.001);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_invert_silence_segments_empty() {
        let whisper = WhisperApr::tiny();
        let audio_len = 16000; // 1 second

        let silence_segments: Vec<vad::SilenceSegment> = vec![];
        let speech = whisper.invert_silence_segments(&silence_segments, audio_len);

        // No silence means all speech
        assert_eq!(speech.len(), 1);
        assert!((speech[0].0 - 0.0).abs() < 0.01);
        assert!((speech[0].1 - 1.0).abs() < 0.01);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_invert_silence_segments_single() {
        let whisper = WhisperApr::tiny();
        let audio_len = 32000; // 2 seconds

        let silence_segments = vec![vad::SilenceSegment {
            start: 0.5,
            end: 1.5,
            noise_floor: 0.001,
        }];
        let speech = whisper.invert_silence_segments(&silence_segments, audio_len);

        // Speech at beginning and end, with silence in middle
        assert_eq!(speech.len(), 2);
        assert!((speech[0].0 - 0.0).abs() < 0.01); // Start
        assert!((speech[0].1 - 0.5).abs() < 0.01); // Before silence
        assert!((speech[1].0 - 1.5).abs() < 0.01); // After silence
        assert!((speech[1].1 - 2.0).abs() < 0.01); // End
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_invert_silence_segments_multiple() {
        let whisper = WhisperApr::tiny();
        let audio_len = 48000; // 3 seconds

        let silence_segments = vec![
            vad::SilenceSegment {
                start: 0.5,
                end: 1.0,
                noise_floor: 0.001,
            },
            vad::SilenceSegment {
                start: 2.0,
                end: 2.5,
                noise_floor: 0.001,
            },
        ];
        let speech = whisper.invert_silence_segments(&silence_segments, audio_len);

        // Speech: 0-0.5, 1.0-2.0, 2.5-3.0
        assert_eq!(speech.len(), 3);
    }

    #[test]
    fn test_tokenizer_integration() {
        use tokenizer::special_tokens;

        // Test special tokens are defined
        assert!(special_tokens::SOT > 0);
        assert!(special_tokens::EOT > 0);
        assert!(special_tokens::TRANSCRIBE > 0);
        assert!(special_tokens::TRANSLATE > 0);
        assert!(special_tokens::NO_TIMESTAMPS > 0);
    }

    #[test]
    fn test_inference_beam_search_integration() {
        use inference::BeamSearchDecoder;

        let decoder = BeamSearchDecoder::new(5, 448); // beam size 5, max tokens 448

        // Verify decoder was created
        assert_eq!(decoder.beam_size(), 5);
    }

    #[test]
    fn test_format_decompression_integration() {
        use format::Decompressor;

        // Create a decompressor
        let mut decompressor = Decompressor::new();

        // Test that decompressor can be created
        assert!(decompressor.is_empty());

        // Verify decompressor is usable (reset clears internal state)
        decompressor.reset();
        assert!(decompressor.is_empty());
    }

    #[test]
    fn test_timestamps_generation() {
        let segment = Segment {
            start: 1.5,
            end: 3.25,
            text: "This is a test".to_string(),
            tokens: vec![1, 2, 3, 4],
            words: Vec::new(),
        };

        // Duration calculation
        let duration = segment.end - segment.start;
        assert!((duration - 1.75).abs() < 1e-5);
    }

    #[test]
    fn test_language_detection_integration() {
        use detection::{is_supported, language_name};

        // Verify language support
        assert!(is_supported("en"));
        assert!(is_supported("es"));
        assert!(is_supported("ja"));
        assert!(!is_supported("invalid_lang"));

        // Verify language names
        assert_eq!(language_name("en"), Some("English"));
        assert_eq!(language_name("es"), Some("Spanish"));
        assert_eq!(language_name("zh"), Some("Chinese"));

        // Verify common supported languages have names
        // Note: Some less common languages may not have names defined
        for lang in &["en", "es", "fr", "de", "it", "ja", "zh", "ko", "pt", "ru"] {
            assert!(
                language_name(lang).is_some(),
                "language {} should have a name",
                lang
            );
        }
    }

    #[test]
    fn test_model_kv_cache_integration() {
        use model::{Decoder, ModelConfig};

        let config = ModelConfig::tiny();
        let decoder = Decoder::new(&config);

        // Get cache
        let cache = decoder.create_kv_cache();
        assert!(cache.self_attn_cache.iter().all(|c| c.is_empty()));
        assert!(cache.cross_attn_cache.iter().all(|c| c.is_empty()));
    }

    #[test]
    fn test_progress_tracking_integration() {
        use progress::{format_bytes, Progress};

        // Test progress creation
        let progress = Progress::new(50, 100);
        assert_eq!(progress.percent(), 50.0);
        assert_eq!(progress.current, 50);
        assert_eq!(progress.total, 100);

        // Test bytes formatting (exact format may vary)
        let kb_str = format_bytes(1024);
        assert!(kb_str.contains("KB"), "should contain KB: {}", kb_str);
        let mb_str = format_bytes(1024 * 1024);
        assert!(mb_str.contains("MB"), "should contain MB: {}", mb_str);
    }

    // =========================================================================
    // Additional Coverage Tests (WAPR-QA-001)
    // =========================================================================

    #[test]
    fn test_model_type_variants() {
        let tiny = ModelType::Tiny;
        let tiny_en = ModelType::TinyEn;
        let base = ModelType::Base;
        let base_en = ModelType::BaseEn;
        let small = ModelType::Small;

        // Test Debug
        assert!(format!("{tiny:?}").contains("Tiny"));
        assert!(format!("{tiny_en:?}").contains("TinyEn"));
        assert!(format!("{base:?}").contains("Base"));
        assert!(format!("{base_en:?}").contains("BaseEn"));
        assert!(format!("{small:?}").contains("Small"));

        // Test Clone
        let tiny_clone = tiny;
        assert_eq!(tiny_clone, ModelType::Tiny);

        // Test PartialEq
        assert_eq!(tiny, ModelType::Tiny);
        assert_ne!(tiny, base);
    }

    #[test]
    fn test_task_variants() {
        let transcribe = Task::Transcribe;
        let translate = Task::Translate;

        // Test Debug
        assert!(format!("{transcribe:?}").contains("Transcribe"));
        assert!(format!("{translate:?}").contains("Translate"));

        // Test Clone
        let transcribe_clone = transcribe;
        assert_eq!(transcribe_clone, Task::Transcribe);

        // Test PartialEq
        assert_eq!(transcribe, Task::Transcribe);
        assert_ne!(transcribe, translate);

        // Test Default
        assert_eq!(Task::default(), Task::Transcribe);
    }

    #[test]
    fn test_decoding_strategy_sampling() {
        let sampling = DecodingStrategy::Sampling {
            temperature: 0.8,
            top_k: Some(50),
            top_p: Some(0.9),
        };

        // Test Debug
        let debug_str = format!("{sampling:?}");
        assert!(debug_str.contains("Sampling"));

        // Test Clone
        let cloned = sampling.clone();
        assert!(matches!(cloned, DecodingStrategy::Sampling { .. }));
    }

    #[test]
    fn test_decoding_strategy_beam_search() {
        let beam = DecodingStrategy::BeamSearch {
            beam_size: 5,
            temperature: 0.0,
            patience: 1.0,
        };

        let debug_str = format!("{beam:?}");
        assert!(debug_str.contains("BeamSearch"));
    }

    #[test]
    fn test_transcribe_options_clone() {
        let options = TranscribeOptions {
            language: Some("fr".to_string()),
            task: Task::Translate,
            strategy: DecodingStrategy::Greedy,
            word_timestamps: true,
            profile: false,
            ..Default::default()
        };

        let cloned = options.clone();
        assert_eq!(cloned.language, Some("fr".to_string()));
        assert_eq!(cloned.task, Task::Translate);
        assert!(cloned.word_timestamps);
    }

    #[test]
    fn test_transcribe_options_debug() {
        let options = TranscribeOptions::default();
        let debug_str = format!("{options:?}");
        assert!(debug_str.contains("TranscribeOptions"));
    }

    #[test]
    fn test_segment_clone() {
        let segment = Segment {
            start: 1.0,
            end: 2.0,
            text: "test".to_string(),
            tokens: vec![1, 2],
            words: Vec::new(),
        };

        let cloned = segment.clone();
        assert_eq!(cloned.text, "test");
        assert_eq!(cloned.tokens, vec![1, 2]);
    }

    #[test]
    fn test_segment_debug() {
        let segment = Segment {
            start: 0.0,
            end: 1.0,
            text: "hello".to_string(),
            tokens: vec![],
            words: Vec::new(),
        };

        let debug_str = format!("{segment:?}");
        assert!(debug_str.contains("hello"));
    }

    #[test]
    fn test_transcription_result_clone() {
        let result = TranscriptionResult {
            text: "hello world".to_string(),
            language: "en".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 1.0,
                text: "hello".to_string(),
                tokens: vec![1],
                words: Vec::new(),
            }],
            profiling: None,
        };

        let cloned = result.clone();
        assert_eq!(cloned.text, "hello world");
        assert_eq!(cloned.segments.len(), 1);
    }

    #[test]
    fn test_transcription_result_debug() {
        let result = TranscriptionResult {
            text: "test".to_string(),
            language: "en".to_string(),
            segments: vec![],
            profiling: None,
        };

        let debug_str = format!("{result:?}");
        assert!(debug_str.contains("TranscriptionResult"));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_debug() {
        let whisper = WhisperApr::tiny();
        let debug_str = format!("{whisper:?}");
        assert!(debug_str.contains("WhisperApr"));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_memory_size_all_models() {
        let tiny = WhisperApr::tiny();
        let base = WhisperApr::base();

        // Tiny should be smaller than base
        assert!(tiny.memory_size() < base.memory_size());

        // Both should be non-zero
        assert!(tiny.memory_size() > 0);
        assert!(base.memory_size() > 0);
    }

    #[test]
    fn test_transcribe_options_sampling_strategy() {
        let options = TranscribeOptions {
            language: None,
            task: Task::Transcribe,
            strategy: DecodingStrategy::Sampling {
                temperature: 1.0,
                top_k: None,
                top_p: None,
            },
            word_timestamps: false,
            profile: false,
            ..Default::default()
        };

        assert!(matches!(
            options.strategy,
            DecodingStrategy::Sampling { .. }
        ));
    }

    #[test]
    fn test_transcribe_options_word_timestamps_enabled() {
        let options = TranscribeOptions {
            language: Some("en".to_string()),
            task: Task::Transcribe,
            strategy: DecodingStrategy::default(),
            word_timestamps: true,
            profile: false,
            ..Default::default()
        };

        assert!(options.word_timestamps);
    }

    // =========================================================================
    // v1.1 Extended Model Support - RED Tests (WAPR-070, WAPR-071)
    // =========================================================================

    #[test]
    fn test_model_type_small() {
        let small = ModelType::Small;
        assert!(format!("{small:?}").contains("Small"));
    }

    #[test]
    fn test_model_type_medium() {
        let medium = ModelType::Medium;
        assert!(format!("{medium:?}").contains("Medium"));
    }

    #[test]
    fn test_model_type_medium_en() {
        let medium_en = ModelType::MediumEn;
        assert!(format!("{medium_en:?}").contains("MediumEn"));
    }

    #[test]
    fn test_model_type_large() {
        let large = ModelType::Large;
        assert!(format!("{large:?}").contains("Large"));
    }

    #[test]
    fn test_model_type_large_v1() {
        let large_v1 = ModelType::LargeV1;
        assert!(format!("{large_v1:?}").contains("LargeV1"));
    }

    #[test]
    fn test_model_type_large_v2() {
        let large_v2 = ModelType::LargeV2;
        assert!(format!("{large_v2:?}").contains("LargeV2"));
    }

    #[test]
    fn test_model_type_large_v3() {
        let large_v3 = ModelType::LargeV3;
        assert!(format!("{large_v3:?}").contains("LargeV3"));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_small() {
        let whisper = WhisperApr::small();
        assert_eq!(whisper.model_type(), ModelType::Small);
        assert_eq!(whisper.config().n_audio_layer, 12);
        assert_eq!(whisper.config().n_audio_state, 768);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_medium() {
        let whisper = WhisperApr::medium();
        assert_eq!(whisper.model_type(), ModelType::Medium);
        assert_eq!(whisper.config().n_audio_layer, 24);
        assert_eq!(whisper.config().n_audio_state, 1024);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_large() {
        let whisper = WhisperApr::large();
        assert_eq!(whisper.model_type(), ModelType::Large);
        assert_eq!(whisper.config().n_audio_layer, 32);
        assert_eq!(whisper.config().n_audio_state, 1280);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_memory_size_all_extended_models() {
        let small = WhisperApr::small();
        let medium = WhisperApr::medium();
        let large = WhisperApr::large();

        // Verify size hierarchy
        assert!(small.memory_size() < medium.memory_size());
        assert!(medium.memory_size() < large.memory_size());

        // All should be non-zero
        assert!(small.memory_size() > 0);
        assert!(medium.memory_size() > 0);
        assert!(large.memory_size() > 0);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_extended_model_memory_size_estimates() {
        let small = WhisperApr::small();
        let medium = WhisperApr::medium();
        let large = WhisperApr::large();

        // Small: ~244M params * 4 bytes = ~976MB
        assert!(small.memory_size() > 900_000_000);
        assert!(small.memory_size() < 1_200_000_000);

        // Medium: ~769M params * 4 bytes = ~3GB
        assert!(medium.memory_size() > 2_500_000_000);
        assert!(medium.memory_size() < 3_500_000_000);

        // Large: ~1.5B params * 4 bytes = ~6GB
        assert!(large.memory_size() > 5_000_000_000);
        assert!(large.memory_size() < 7_000_000_000);
    }

    // =========================================================================
    // WAPR-083: Batch Transcription API Tests
    // =========================================================================

    #[test]
    fn test_batch_transcription_result_len() {
        let result = BatchTranscriptionResult {
            results: vec![
                TranscriptionResult {
                    text: "Hello".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
                TranscriptionResult {
                    text: "World".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
            ],
            total_duration_secs: 1.5,
        };

        assert_eq!(result.len(), 2);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_batch_transcription_result_empty() {
        let result = BatchTranscriptionResult {
            results: vec![],
            total_duration_secs: 0.0,
        };

        assert!(result.is_empty());
        assert_eq!(result.len(), 0);
    }

    #[test]
    fn test_batch_transcription_result_get() {
        let result = BatchTranscriptionResult {
            results: vec![
                TranscriptionResult {
                    text: "First".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
                TranscriptionResult {
                    text: "Second".to_string(),
                    language: "es".to_string(),
                    segments: vec![],
                    profiling: None,
                },
            ],
            total_duration_secs: 2.0,
        };

        assert!(result.get(0).is_some());
        assert_eq!(result.get(0).map(|r| r.text.as_str()), Some("First"));
        assert_eq!(result.get(1).map(|r| r.language.as_str()), Some("es"));
        assert!(result.get(2).is_none());
    }

    #[test]
    fn test_batch_transcription_result_texts() {
        let result = BatchTranscriptionResult {
            results: vec![
                TranscriptionResult {
                    text: "One".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
                TranscriptionResult {
                    text: "Two".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
                TranscriptionResult {
                    text: "Three".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
            ],
            total_duration_secs: 3.0,
        };

        let texts = result.texts();
        assert_eq!(texts, vec!["One", "Two", "Three"]);
    }

    #[test]
    fn test_batch_transcription_result_iter() {
        let result = BatchTranscriptionResult {
            results: vec![
                TranscriptionResult {
                    text: "A".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
                TranscriptionResult {
                    text: "B".to_string(),
                    language: "en".to_string(),
                    segments: vec![],
                    profiling: None,
                },
            ],
            total_duration_secs: 1.0,
        };

        let collected: Vec<&str> = result.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(collected, vec!["A", "B"]);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_transcribe_batch_empty() {
        let whisper = WhisperApr::tiny();
        let result = whisper.transcribe_batch(&[], TranscribeOptions::default());
        assert!(result.is_err());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_transcribe_audio_batch_empty() {
        let whisper = WhisperApr::tiny();
        let batch = audio::AudioBatch::with_default_config();
        let result = whisper.transcribe_audio_batch(&batch, TranscribeOptions::default());
        assert!(result.is_err());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_transcribe_batch_optimized_empty() {
        let whisper = WhisperApr::tiny();
        let result = whisper.transcribe_batch_optimized(&[], TranscribeOptions::default());
        assert!(result.is_err());
    }

    #[test]
    fn batch_pipelines_wire_build_initial_tokens_and_strip_initial_prefix() {
        let source = include_str!("core_generated.rs");
        for header in [
            "pub fn transcribe_audio_batch(",
            "pub fn transcribe_batch_optimized(",
        ] {
            let (_, rest) = source.split_once(header).expect(header);
            let (body, _) = rest.split_once("\n    }\n").expect(header);
            let code: String = body
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                code.contains(
                    "self.build_initial_tokens(&language, options.task, options.prompt.as_deref())"
                ),
                "{header} must pass options.prompt to build_initial_tokens"
            );
            assert!(
                code.contains("Self::strip_initial_prefix(&tokens, initial_tokens.len())"),
                "{header} must strip initial prompt prefix before segments/decoding"
            );
            assert!(
                !code.contains("self.get_initial_tokens("),
                "{header} must not bypass build_initial_tokens"
            );
        }
    }

    #[test]
    fn test_create_audio_batch() {
        let segments = vec![vec![0.1_f32, 0.2, 0.3], vec![0.4_f32, 0.5]];

        let batch = WhisperApr::create_audio_batch(&segments);
        assert_eq!(batch.len(), 2);
        assert!(!batch.is_empty());
    }

    #[test]
    fn test_create_audio_batch_empty() {
        let segments: Vec<Vec<f32>> = vec![];
        let batch = WhisperApr::create_audio_batch(&segments);
        assert!(batch.is_empty());
    }

    #[test]
    fn test_batch_transcription_result_duration() {
        let result = BatchTranscriptionResult {
            results: vec![],
            total_duration_secs: 5.25,
        };

        assert!((result.total_duration_secs - 5.25).abs() < f32::EPSILON);
    }

    // =========================================================================
    // WAPR-101: Streaming Transcription API Tests
    // =========================================================================

    #[test]
    fn test_partial_transcription_result_new() {
        let result = PartialTranscriptionResult {
            text: "hello".to_string(),
            language: "en".to_string(),
            is_final: false,
            confidence: 0.95,
            duration_secs: 1.5,
            processing_time_secs: 0.3,
        };

        assert_eq!(result.text, "hello");
        assert_eq!(result.language, "en");
        assert!(!result.is_final);
        assert!((result.confidence - 0.95).abs() < 0.01);
    }

    #[test]
    fn test_partial_transcription_result_has_text() {
        let with_text = PartialTranscriptionResult {
            text: "hello".to_string(),
            language: "en".to_string(),
            is_final: false,
            confidence: 1.0,
            duration_secs: 1.0,
            processing_time_secs: 0.1,
        };
        let empty = PartialTranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            is_final: false,
            confidence: 0.0,
            duration_secs: 0.5,
            processing_time_secs: 0.05,
        };

        assert!(with_text.has_text());
        assert!(!empty.has_text());
    }

    #[test]
    fn test_partial_transcription_result_is_empty_interim() {
        let empty_interim = PartialTranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            is_final: false,
            confidence: 0.0,
            duration_secs: 0.5,
            processing_time_secs: 0.05,
        };
        let empty_final = PartialTranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            is_final: true,
            confidence: 0.0,
            duration_secs: 0.5,
            processing_time_secs: 0.05,
        };
        let with_text = PartialTranscriptionResult {
            text: "hello".to_string(),
            language: "en".to_string(),
            is_final: false,
            confidence: 1.0,
            duration_secs: 1.0,
            processing_time_secs: 0.1,
        };

        assert!(empty_interim.is_empty_interim());
        assert!(!empty_final.is_empty_interim()); // Final, not interim
        assert!(!with_text.is_empty_interim()); // Has text
    }

    #[test]
    fn test_partial_transcription_result_real_time_factor() {
        let result = PartialTranscriptionResult {
            text: "hello".to_string(),
            language: "en".to_string(),
            is_final: false,
            confidence: 1.0,
            duration_secs: 2.0,
            processing_time_secs: 0.5,
        };

        // RTF = 0.5 / 2.0 = 0.25
        assert!((result.real_time_factor() - 0.25).abs() < 0.01);
    }

    #[test]
    fn test_partial_transcription_result_real_time_factor_zero_duration() {
        let result = PartialTranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            is_final: false,
            confidence: 0.0,
            duration_secs: 0.0,
            processing_time_secs: 0.0,
        };

        assert!((result.real_time_factor() - 0.0).abs() < 0.01);
    }

    #[test]
    fn test_partial_transcription_result_debug_clone() {
        let result = PartialTranscriptionResult {
            text: "test".to_string(),
            language: "en".to_string(),
            is_final: true,
            confidence: 0.9,
            duration_secs: 1.0,
            processing_time_secs: 0.1,
        };

        let debug_str = format!("{result:?}");
        assert!(debug_str.contains("PartialTranscriptionResult"));

        let cloned = result.clone();
        assert_eq!(cloned.text, "test");
        assert!(cloned.is_final);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_transcribe_partial_too_short() {
        let whisper = WhisperApr::tiny();
        let short_audio = vec![0.0; 4000]; // Only 0.25 seconds

        let result = whisper
            .transcribe_partial(&short_audio, TranscribeOptions::default(), false)
            .expect("should succeed with empty result");

        assert!(result.text.is_empty());
        assert!(!result.is_final);
        assert!((result.confidence - 0.0).abs() < 0.01);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_encode_3_second_chunk() {
        // This is what the realtime demo sends - 3 seconds of audio at 16kHz
        // Test that mel spectrogram can be encoded without "input size mismatch" error
        let whisper = WhisperApr::tiny();
        let audio = vec![0.0; 48000]; // 3 seconds at 16kHz

        // Compute mel spectrogram
        let mel = whisper
            .compute_mel(&audio)
            .expect("mel computation should succeed");

        // Encode should succeed without "input size mismatch" error
        let result = whisper.encode(&mel);
        assert!(
            result.is_ok(),
            "encode should succeed for 3s audio mel: {:?}",
            result.err()
        );

        // Verify output dimensions - should be (output_frames x d_model)
        let encoded = result.expect("encode should succeed");
        let d_model = whisper.config().n_text_state as usize; // 384 for tiny
        assert_eq!(
            encoded.len() % d_model,
            0,
            "encoded output should be multiple of d_model"
        );
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_create_streaming_session() {
        let whisper = WhisperApr::tiny();
        let session = whisper.create_streaming_session(TranscribeOptions::default(), 44100);

        assert_eq!(session.state(), audio::ProcessorState::WaitingForSpeech);
        assert!((session.chunk_progress() - 0.0).abs() < 0.01);
        assert!(!session.has_chunk());
        assert!(!session.has_events());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_reset() {
        let whisper = WhisperApr::tiny();
        let mut session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        // Push some audio
        session.push(&vec![0.1; 1000]).expect("push should work");

        // Reset
        session.reset();

        assert_eq!(session.state(), audio::ProcessorState::WaitingForSpeech);
        assert!((session.partial_duration() - 0.0).abs() < 0.01);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_set_partial_threshold() {
        let whisper = WhisperApr::tiny();
        let mut session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        session.set_partial_threshold(5.0);
        // Verify it was set (indirectly through behavior, not directly accessible)
        // The partial threshold affects when partial results are available
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_finalize_no_chunk() {
        let whisper = WhisperApr::tiny();
        let mut session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        let result = session.finalize();
        assert!(result.is_err());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_flush_empty() {
        let whisper = WhisperApr::tiny();
        let mut session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        let result = session.flush().expect("flush should work");
        assert!(result.is_none());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_drain_events() {
        let whisper = WhisperApr::tiny();
        let mut session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        // Reset emits an event
        session.reset();

        let events = session.drain_events();
        assert!(!events.is_empty());
        assert!(events
            .iter()
            .any(|e| matches!(e, audio::StreamingEvent::Reset)));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_push_silence() {
        let whisper = WhisperApr::tiny();
        let mut session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        // Push silence
        let result = session.push(&vec![0.0; 16000]).expect("push should work");
        assert!(result.is_none()); // No partial for silence
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_debug() {
        let whisper = WhisperApr::tiny();
        let session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        let debug_str = format!("{session:?}");
        assert!(debug_str.contains("StreamingSession"));
    }

    // =========================================================================
    // Additional Coverage Tests
    // =========================================================================

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_state() {
        let whisper = WhisperApr::tiny();
        let session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        // Initial state should be WaitingForSpeech
        let state = session.state();
        assert_eq!(state, audio::ProcessorState::WaitingForSpeech);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_chunk_progress() {
        let whisper = WhisperApr::tiny();
        let session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        let progress = session.chunk_progress();
        assert!(progress >= 0.0 && progress <= 1.0);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_streaming_session_partial_duration() {
        let whisper = WhisperApr::tiny();
        let session = whisper.create_streaming_session(TranscribeOptions::default(), 16000);

        let duration = session.partial_duration();
        assert!(duration >= 0.0);
    }

    #[test]
    fn test_partial_transcription_result_rtf_with_zero_processing() {
        let result = PartialTranscriptionResult {
            text: "test".to_string(),
            language: "en".to_string(),
            is_final: true,
            confidence: 0.9,
            duration_secs: 5.0,
            processing_time_secs: 0.0,
        };

        let rtf = result.real_time_factor();
        assert!(rtf >= 0.0);
    }

    #[test]
    fn test_vad_transcription_result_methods_empty() {
        let result = VadTranscriptionResult {
            text: "Hello world".to_string(),
            language: "en".to_string(),
            segments: vec![],
            speech_segments: vec![],
            total_duration_secs: 5.0,
            speech_duration_secs: 0.0,
        };

        assert_eq!(result.num_segments(), 0);
        assert!(!result.has_speech());
    }

    #[test]
    fn test_batch_transcription_result_defaults() {
        let result = BatchTranscriptionResult {
            results: vec![],
            total_duration_secs: 0.0,
        };

        assert_eq!(result.len(), 0);
        assert!(result.is_empty());
        assert!(result.get(0).is_none());
        assert!(result.texts().is_empty());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_config_accessors() {
        let whisper = WhisperApr::tiny();
        let config = whisper.config();

        assert!(config.n_vocab > 0);
        assert!(config.n_audio_ctx > 0);
        assert!(config.n_text_ctx > 0);
    }

    #[test]
    fn test_transcribe_options_all_fields() {
        let options = TranscribeOptions {
            language: Some("fr".to_string()),
            task: Task::Translate,
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 3,
                temperature: 0.2,
                patience: 1.5,
            },
            word_timestamps: true,
            profile: false,
            prompt: Some("domain-specific prompt".into()),
            hotwords: vec!["hotword1".into(), "hotword2".into()],
            repetition_penalty: true,
            no_speech_thold: None,
            draft_text: None,
        };

        assert_eq!(options.language, Some("fr".to_string()));
        assert_eq!(options.task, Task::Translate);
        assert!(options.word_timestamps);
    }

    #[test]
    fn test_segment_with_tokens() {
        let segment = Segment {
            text: "Hello".to_string(),
            start: 0.0,
            end: 1.0,
            tokens: vec![1, 2, 3, 4, 5],
            words: Vec::new(),
        };

        assert_eq!(segment.tokens.len(), 5);
        assert!((segment.end - segment.start - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_model_from_config() {
        let config = model::ModelConfig::tiny();
        let whisper = WhisperApr::from_config(config);

        assert_eq!(whisper.model_type(), ModelType::Tiny);
    }

    #[test]
    fn test_decoding_strategy_variants() {
        let greedy = DecodingStrategy::Greedy;
        assert!(matches!(greedy, DecodingStrategy::Greedy));

        let sampling = DecodingStrategy::Sampling {
            temperature: 0.5,
            top_k: Some(40),
            top_p: Some(0.9),
        };
        if let DecodingStrategy::Sampling {
            temperature,
            top_k,
            top_p,
        } = sampling
        {
            assert!((temperature - 0.5).abs() < f32::EPSILON);
            assert_eq!(top_k, Some(40));
            assert_eq!(top_p, Some(0.9));
        }
    }

    #[test]
    fn test_task_variants_eq() {
        assert_eq!(Task::Transcribe, Task::Transcribe);
        assert_ne!(Task::Transcribe, Task::Translate);
    }

    #[test]
    fn test_model_type_all_variants() {
        let variants = vec![
            ModelType::Tiny,
            ModelType::TinyEn,
            ModelType::Base,
            ModelType::BaseEn,
            ModelType::Small,
            ModelType::SmallEn,
            ModelType::Medium,
            ModelType::MediumEn,
            ModelType::Large,
            ModelType::LargeV1,
            ModelType::LargeV2,
            ModelType::LargeV3,
        ];

        for variant in variants {
            let debug_str = format!("{variant:?}");
            assert!(!debug_str.is_empty());
        }
    }

    #[test]
    fn test_vad_speech_segment_empty_text() {
        let segment = VadSpeechSegment {
            start: 0.0,
            end: 1.0,
            text: String::new(),
            tokens: vec![],
        };

        assert!(!segment.has_text());
        assert!((segment.duration() - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_transcription_result_empty() {
        let result = TranscriptionResult {
            text: String::new(),
            language: "en".to_string(),
            segments: vec![],
            profiling: None,
        };

        assert!(result.text.is_empty());
        assert!(result.segments.is_empty());
    }

    #[test]
    fn test_batch_transcription_result_iter_coverage() {
        let results = vec![
            TranscriptionResult {
                text: "First".to_string(),
                language: "en".to_string(),
                segments: vec![],
                profiling: None,
            },
            TranscriptionResult {
                text: "Second".to_string(),
                language: "en".to_string(),
                segments: vec![],
                profiling: None,
            },
        ];

        let batch = BatchTranscriptionResult {
            results,
            total_duration_secs: 1.0,
        };

        let mut count = 0;
        for result in batch.iter() {
            count += 1;
            assert!(!result.text.is_empty());
        }
        assert_eq!(count, 2);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_clone() {
        let whisper = WhisperApr::tiny();
        let cloned = whisper.clone();

        assert_eq!(whisper.model_type(), cloned.model_type());
        assert_eq!(whisper.memory_size(), cloned.memory_size());
    }

    #[test]
    fn test_vad_transcription_result_first_last_segment() {
        let result = VadTranscriptionResult {
            text: "hello world".to_string(),
            language: "en".to_string(),
            segments: vec![
                VadSpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    text: "hello".to_string(),
                    tokens: vec![1],
                },
                VadSpeechSegment {
                    start: 1.5,
                    end: 2.5,
                    text: "world".to_string(),
                    tokens: vec![2],
                },
            ],
            speech_segments: vec![(0.0, 1.0), (1.5, 2.5)],
            total_duration_secs: 3.0,
            speech_duration_secs: 2.0,
        };

        let first = result.first_segment().expect("first segment");
        assert_eq!(first.text, "hello");

        let last = result.last_segment().expect("last segment");
        assert_eq!(last.text, "world");
    }

    #[test]
    fn test_vad_transcription_result_iter_segments() {
        let result = VadTranscriptionResult {
            text: "test".to_string(),
            language: "en".to_string(),
            segments: vec![
                VadSpeechSegment {
                    start: 0.0,
                    end: 1.0,
                    text: "a".to_string(),
                    tokens: vec![1],
                },
                VadSpeechSegment {
                    start: 1.0,
                    end: 2.0,
                    text: "b".to_string(),
                    tokens: vec![2],
                },
            ],
            speech_segments: vec![(0.0, 1.0), (1.0, 2.0)],
            total_duration_secs: 2.0,
            speech_duration_secs: 2.0,
        };

        let mut count = 0;
        for segment in result.iter() {
            count += 1;
            assert!(segment.has_text());
        }
        assert_eq!(count, 2);
    }

    #[test]
    fn test_partial_transcription_result_methods() {
        let result = PartialTranscriptionResult {
            text: "hello".to_string(),
            language: "en".to_string(),
            is_final: false,
            confidence: 0.85,
            duration_secs: 2.0,
            processing_time_secs: 0.5,
        };

        assert!(result.has_text());
        assert!((result.real_time_factor() - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn test_partial_transcription_result_zero_duration() {
        let result = PartialTranscriptionResult {
            text: "".to_string(),
            language: "en".to_string(),
            is_final: true,
            confidence: 0.0,
            duration_secs: 0.0,
            processing_time_secs: 0.1,
        };

        assert!(!result.has_text());
        assert!((result.real_time_factor() - 0.0).abs() < f32::EPSILON);
    }

    // =========================================================================
    // Full E2E Integration Test with Real Model (SIMD-optimized path)
    // =========================================================================

    #[test]
    #[ignore = "Requires model file - run with --ignored"]
    fn test_e2e_transcribe_with_int8_model() {
        // Load the real int8 quantized model
        let model_path = std::path::Path::new("models/whisper-tiny-int8.apr");
        if !model_path.exists() {
            eprintln!(
                "Skipping E2E test: model file not found at {:?}",
                model_path
            );
            return;
        }

        let model_data = std::fs::read(model_path).expect("Failed to read model file");
        eprintln!("Loaded model: {} bytes", model_data.len());

        let whisper = WhisperApr::load_from_apr(&model_data).expect("Failed to load model");
        eprintln!("Model loaded: {:?}", whisper.model_type());

        // Generate 3 seconds of test audio (silence with a bit of noise)
        // This exercises the full pipeline without needing real speech
        let sample_rate = 16000;
        let duration_secs = 3.0;
        let num_samples = (sample_rate as f32 * duration_secs) as usize;

        // Generate low-amplitude noise (simulates silence/background)
        let audio: Vec<f32> = (0..num_samples)
            .map(|i| {
                // Very low amplitude noise
                let noise = ((i as f32 * 0.1).sin() * 0.001) + ((i as f32 * 0.37).cos() * 0.001);
                noise
            })
            .collect();

        eprintln!("Generated {} samples of test audio", audio.len());

        // Run transcription - this exercises the SIMD-optimized path:
        // - Mel spectrogram computation
        // - Encoder forward (uses SIMD)
        // - Decoder forward with SIMD matmul in project_to_vocab
        // - Quantized linear layers with SIMD matmul
        let start = std::time::Instant::now();
        let result = whisper.transcribe(&audio, TranscribeOptions::default());
        let elapsed = start.elapsed();

        eprintln!("Transcription completed in {:?}", elapsed);

        match result {
            Ok(transcription) => {
                eprintln!("Result: '{}'", transcription.text);
                eprintln!("Language: {}", transcription.language);
                eprintln!("Segments: {}", transcription.segments.len());

                // For silence, we expect empty or very short text
                // The main goal is verifying the pipeline doesn't crash
                assert!(
                    transcription.text.len() < 100,
                    "Unexpected long transcription for silence"
                );
            }
            Err(e) => {
                panic!("Transcription failed: {e:?}");
            }
        }

        // Verify reasonable performance (should be faster than real-time with SIMD)
        let rtf = elapsed.as_secs_f32() / duration_secs;
        eprintln!("Real-time factor: {rtf:.2}x");

        // With SIMD optimization, RTF should be reasonable (< 50x for debug build)
        assert!(rtf < 50.0, "RTF {rtf} is too slow, SIMD may not be working");
    }

    // =========================================================================
    // Unified Transcribe + Summarize API Tests (WAPR-LFM2-018)
    // =========================================================================

    #[test]
    fn test_summarize_options_default_params() {
        use model::lfm2::{Lfm2, Lfm2Tokenizer};

        // Create minimal LFM2 config for testing
        let config = format::apr2::Lfm2Config {
            hidden_size: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            vocab_size: 1000,
            max_seq_len: 512,
            rope_theta: 10000.0,
            conv_dimension: 32,
            layer_types: vec![
                format::apr2::LayerType::Convolution {
                    kernel_size: 4,
                    cache_len: 3,
                },
                format::apr2::LayerType::Attention { use_gqa: true },
            ],
        };
        let model = Lfm2::new(config).expect("Model creation should succeed");
        let tokenizer = Lfm2Tokenizer::new();

        let options = SummarizeOptions::new(&model, &tokenizer);

        assert_eq!(options.max_tokens, 256);
        assert!((options.temperature - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn test_summarize_options_builder() {
        use model::lfm2::{Lfm2, Lfm2Tokenizer};

        let config = format::apr2::Lfm2Config {
            hidden_size: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            vocab_size: 1000,
            max_seq_len: 512,
            rope_theta: 10000.0,
            conv_dimension: 32,
            layer_types: vec![
                format::apr2::LayerType::Convolution {
                    kernel_size: 4,
                    cache_len: 3,
                },
                format::apr2::LayerType::Attention { use_gqa: true },
            ],
        };
        let model = Lfm2::new(config).expect("Model creation should succeed");
        let tokenizer = Lfm2Tokenizer::new();

        let options = SummarizeOptions::new(&model, &tokenizer)
            .with_max_tokens(512)
            .with_temperature(0.7);

        assert_eq!(options.max_tokens, 512);
        assert!((options.temperature - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn test_transcribe_summary_result_accessors() {
        let transcription = TranscriptionResult {
            text: "Hello world".to_string(),
            language: "en".to_string(),
            segments: vec![],
            profiling: None,
        };

        let result = TranscribeSummaryResult {
            transcription,
            summary: "Summary text".to_string(),
            generation_stats: None,
        };

        assert_eq!(result.transcript(), "Hello world");
        assert_eq!(result.summary(), "Summary text");
        assert!(result.has_summary());
    }

    #[test]
    fn test_transcribe_summary_result_empty_summary() {
        let transcription = TranscriptionResult {
            text: "Hello world".to_string(),
            language: "en".to_string(),
            segments: vec![],
            profiling: None,
        };

        let result = TranscribeSummaryResult {
            transcription,
            summary: String::new(),
            generation_stats: None,
        };

        assert!(!result.has_summary());
    }

    #[test]
    #[ignore = "Slow test - run with --ignored"]
    fn test_transcribe_and_summarize_empty_audio() {
        use model::lfm2::{Lfm2, Lfm2Tokenizer};

        let whisper = WhisperApr::tiny();
        // Use larger max_seq_len to handle typical transcription output
        let config = format::apr2::Lfm2Config {
            hidden_size: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            vocab_size: 1000,
            max_seq_len: 2048, // Larger to handle transcription output
            rope_theta: 10000.0,
            conv_dimension: 32,
            layer_types: vec![
                format::apr2::LayerType::Convolution {
                    kernel_size: 4,
                    cache_len: 3,
                },
                format::apr2::LayerType::Attention { use_gqa: true },
            ],
        };
        let lfm2 = Lfm2::new(config).expect("Model creation should succeed");
        let tokenizer = Lfm2Tokenizer::new();

        // Empty audio (silence) should produce empty summary
        let audio = vec![0.0f32; 16000]; // 1 second of silence
        let transcribe_options = TranscribeOptions::default();
        let summarize_options = SummarizeOptions::new(&lfm2, &tokenizer).with_max_tokens(8); // Very short for speed

        let result = whisper
            .transcribe_and_summarize(&audio, transcribe_options, summarize_options)
            .expect("Should not fail");

        // For silence, transcription is typically empty or minimal
        // Summary should be empty if transcription is empty
        if result.transcription.text.trim().is_empty() {
            assert!(!result.has_summary());
        }
    }

    #[test]
    #[ignore = "Slow test - run with --ignored"]
    fn test_transcribe_and_summarize_integration() {
        use model::lfm2::{Lfm2, Lfm2Tokenizer};

        let whisper = WhisperApr::tiny();
        // Use larger max_seq_len to handle typical transcription output
        let config = format::apr2::Lfm2Config {
            hidden_size: 64,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            vocab_size: 1000,
            max_seq_len: 2048, // Larger to handle transcription output
            rope_theta: 10000.0,
            conv_dimension: 32,
            layer_types: vec![
                format::apr2::LayerType::Convolution {
                    kernel_size: 4,
                    cache_len: 3,
                },
                format::apr2::LayerType::Attention { use_gqa: true },
            ],
        };
        let lfm2 = Lfm2::new(config).expect("Model creation should succeed");
        let tokenizer = Lfm2Tokenizer::new();

        // Generate test audio (440Hz sine wave)
        let sample_rate = 16000;
        let duration_secs = 1.0;
        let num_samples = (sample_rate as f32 * duration_secs) as usize;
        let audio: Vec<f32> = (0..num_samples)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sample_rate as f32).sin())
            .collect();

        let transcribe_options = TranscribeOptions::default();
        let summarize_options = SummarizeOptions::new(&lfm2, &tokenizer).with_max_tokens(8); // Keep it short for test speed

        // This exercises the full pipeline
        let result =
            whisper.transcribe_and_summarize(&audio, transcribe_options, summarize_options);

        // The test validates that the pipeline doesn't crash
        // With synthetic weights, output quality is not meaningful
        assert!(result.is_ok());

        let result = result.expect("Should succeed");
        // Transcription always has a language
        assert_eq!(result.transcription.language, "en");
    }

    // =========================================================================
    // Chunked Transcription Tests (Phase 1 - WAPR-PERF-004)
    // =========================================================================

    #[test]
    fn test_chunk_constants() {
        // Verify chunk size matches spec: 30 seconds at 16kHz
        assert_eq!(WhisperApr::CHUNK_SAMPLES, 30 * 16000);

        // 5 seconds, not 2. The comment here said "2 seconds" while asserting
        // 5 — the same disagreement the `transcribe` doc carried.
        assert_eq!(WhisperApr::OVERLAP_SAMPLES, 5 * 16000);
    }

    /// THE regression. A 145s recording failed with
    /// "sequence length 1750 exceeds max 1500" because the loop built windows
    /// of `chunk_size + overlap` = 35s against a 30s encoder. 1750 mel frames
    /// is exactly 35s at 50 frames/s.
    #[test]
    fn no_window_exceeds_the_encoder_limit() {
        for secs in [31, 35, 60, 145, 600, 3600] {
            let len = secs * 16_000;
            let windows = WhisperApr::chunk_windows(len);
            assert!(!windows.is_empty(), "{secs}s produced no windows");
            for (start, end) in windows {
                assert!(
                    end - start <= WhisperApr::CHUNK_SAMPLES,
                    "{secs}s: window {start}..{end} is {:.1}s, over the 30s encoder limit",
                    (end - start) as f32 / 16_000.0
                );
            }
        }
    }

    /// FALSIFY-CHUNKGAP-012 — a window that was decoded to its end is followed by the
    /// next one: an overlap would decode, and emit, its last seconds twice. The old
    /// text merge that needed an overlap is gone; the text is the words of the cues.
    #[test]
    fn fully_decoded_windows_follow_each_other_without_overlap() {
        let windows = WhisperApr::chunk_windows(145 * 16_000);
        assert!(
            windows.len() >= 3,
            "expected several windows, got {}",
            windows.len()
        );
        for pair in windows.windows(2) {
            let (_, prev_end) = pair[0];
            let (next_start, _) = pair[1];
            if prev_end == 145 * 16_000 {
                continue; // final window is clamped
            }
            assert_eq!(prev_end, next_start, "the windows overlap or leave a gap");
        }
    }

    /// Full coverage: the windows must span the audio with no gap, or speech
    /// between two chunks is silently dropped.
    #[test]
    fn windows_cover_the_whole_audio_without_gaps() {
        let len = 145 * 16_000;
        let windows = WhisperApr::chunk_windows(len);
        assert_eq!(windows[0].0, 0, "first window must start at 0");
        assert_eq!(
            windows.last().unwrap().1,
            len,
            "last window must reach the end"
        );
        for pair in windows.windows(2) {
            assert!(
                pair[1].0 <= pair[0].1,
                "gap between windows: {:?} then {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    /// Anti-vacuity: short audio is still one pass, unchanged.
    #[test]
    fn short_audio_is_a_single_window() {
        assert_eq!(WhisperApr::chunk_windows(10 * 16_000), vec![(0, 160_000)]);
        assert_eq!(WhisperApr::chunk_windows(30 * 16_000), vec![(0, 480_000)]);
        assert!(WhisperApr::chunk_windows(0).is_empty());
    }

    // =========================================================================
    // Contract: chunk-advance-follows-the-decode (issue #84)
    //
    // "No audio span is skipped between windows." The window PLAN above covers
    // the audio with no gaps and always did — that is why nothing caught #84.
    // What is emitted is not the plan, it is the union of the spans each
    // window's decode actually reached, and Whisper terminates a 30s window
    // early all the time. These falsifiers are about that union.
    // =========================================================================

    /// Seconds of window-local coverage measured with `whisper-base.apr` on
    /// the two recordings in issue #84. Windows 30s wide throughout except the
    /// final short ones. Real numbers, not invented ones.
    const UH16K_COVERAGE_SECS: &[f32] = &[17.00, 27.20, 9.20, 1.38];
    const CLI16K_COVERAGE_SECS: &[f32] = &[
        26.64, 11.00, 25.84, 21.92, 24.32, 4.50, 29.60, 17.40, 27.36, 13.40, 0.85,
    ];

    fn segments_covering(secs: f32) -> Vec<Segment> {
        vec![Segment {
            start: 0.0,
            end: secs,
            text: "x".to_string(),
            tokens: vec![],
            words: Vec::new(),
        }]
    }

    /// Replay the window loop against a coverage oracle, returning
    /// `(offset, covered)` in samples for every window it runs.
    fn replay_windows(audio_len: usize, coverage_secs: &[f32]) -> Vec<(usize, usize)> {
        let min_tail = 16_000 / 2;
        let mut out = Vec::new();
        let mut offset = 0usize;
        let mut i = 0usize;
        while offset < audio_len && i < coverage_secs.len() {
            let end = (offset + WhisperApr::CHUNK_SAMPLES).min(audio_len);
            let window = end - offset;
            if window < min_tail {
                break;
            }
            let covered = WhisperApr::covered_samples(&segments_covering(coverage_secs[i]), window);
            out.push((offset, covered));
            offset += WhisperApr::window_advance(window, covered);
            i += 1;
        }
        out
    }

    /// FALSIFY-CHUNKGAP-001 — THE regression. A window that decoded 17s of its
    /// 30s must not advance 25s. Restoring `offset += step` fails here.
    #[test]
    fn window_advance_never_outruns_the_decode() {
        let step = WhisperApr::CHUNK_SAMPLES - WhisperApr::OVERLAP_SAMPLES;
        let mut short_rows = 0;
        // (window secs, covered secs) measured on the #84 recordings.
        for &(window_s, covered_s) in &[
            (30.0_f32, 17.00_f32), // uh16k window 0 -> the 8s gap
            (30.0, 11.00),         // cli16k window 1 -> the 14s gap
            (30.0, 4.50),
            (14.25, 13.40), // cli16k tail -> the 4.96s tail gap
            (10.58, 9.20),
        ] {
            let window = (window_s * 16_000.0) as usize;
            let covered = (covered_s * 16_000.0) as usize;
            let advance = WhisperApr::window_advance(window, covered);
            assert!(
                advance <= covered,
                "{covered_s}s decoded in a {window_s}s window advanced {:.2}s — \
                 {:.2}s of audio the model never reached is skipped",
                advance as f32 / 16_000.0,
                (advance - covered) as f32 / 16_000.0,
            );
            assert!(advance > 0, "the loop must make progress");
            if covered < step {
                short_rows += 1;
            }
        }
        // Anti-vacuity: the table must actually contain short decodes, or
        // "advance <= covered" is trivially satisfied by the step.
        assert_eq!(short_rows, 5, "every row must be a short decode");
    }

    /// FALSIFY-CHUNKGAP-002 — a decode that goes past the step advances by all of it, a
    /// decode with nothing in it by the step, and the loop always moves.
    #[test]
    fn the_advance_is_the_decoded_span_and_never_zero() {
        let step = WhisperApr::CHUNK_SAMPLES - WhisperApr::OVERLAP_SAMPLES;
        let window = WhisperApr::CHUNK_SAMPLES;
        assert_eq!(WhisperApr::window_advance(window, window), window);
        let covered = (28.6 * 16_000.0) as usize;
        assert_eq!(WhisperApr::window_advance(window, covered), covered);
        // A decode that produced nothing examined the whole window: stride.
        assert_eq!(WhisperApr::window_advance(window, 0), step);
        // ...but never past the end of a short final window.
        assert_eq!(WhisperApr::window_advance(10 * 16_000, 0), 10 * 16_000);
        // Progress floor keeps the loop O(duration) on a degenerate decode.
        assert_eq!(WhisperApr::window_advance(window, 100), 16_000);
    }

    /// FALSIFY-CHUNKGAP-003 — end to end over the real coverage profiles: the
    /// decoded spans must tile the audio with no hole and reach the last
    /// sample. With `offset += step` the uh16k replay leaves 17.00..25.00 and
    /// the cli16k replay leaves 36.00..50.00 and a 4.96s tail.
    #[test]
    fn decoded_spans_leave_no_hole_in_the_audio() {
        for (name, audio_secs, coverage) in [
            ("uh16k", 52.58_f32, UH16K_COVERAGE_SECS),
            ("cli16k", 193.40, CLI16K_COVERAGE_SECS),
        ] {
            let audio_len = (audio_secs * 16_000.0) as usize;
            let windows = replay_windows(audio_len, coverage);

            // Anti-vacuity: a run that produced no windows, one window, or no
            // decoded audio at all must not pass as "no holes".
            assert!(
                windows.len() >= 2,
                "{name}: expected a multi-window run, got {}",
                windows.len()
            );
            assert!(
                windows.iter().all(|&(_, covered)| covered > 0),
                "{name}: a window covered nothing"
            );
            assert!(
                windows.iter().any(|&(offset, covered)| offset + covered
                    < offset + WhisperApr::CHUNK_SAMPLES.min(audio_len)),
                "{name}: no window under-covered, so the profile cannot expose the bug"
            );

            let mut reached = 0usize;
            for &(offset, covered) in &windows {
                assert!(
                    offset <= reached,
                    "{name}: window starts at {:.2}s but the decode only reached {:.2}s — \
                     {:.2}s of audio is absent from the timeline",
                    offset as f32 / 16_000.0,
                    reached as f32 / 16_000.0,
                    (offset - reached) as f32 / 16_000.0,
                );
                reached = reached.max(offset + covered);
            }
            assert!(
                reached + 16_000 / 2 >= audio_len,
                "{name}: timeline stops at {:.2}s of {:.2}s — the tail is missing",
                reached as f32 / 16_000.0,
                audio_secs,
            );
        }
    }

    /// FALSIFY-CHUNKGAP-004 — the text merge trims the overlap that exists,
    /// not the one the constant advertises. `overlap_samples` came from
    /// `OVERLAP_SAMPLES` regardless of whether the previous window had reached
    /// this one, deleting words nobody said twice.
    #[test]
    fn text_merge_trims_only_the_overlap_that_is_really_there() {
        let window = WhisperApr::CHUNK_SAMPLES;
        // uh16k window 1: the window before it stopped 13s short, so nothing
        // overlaps and nothing may be dropped.
        assert_eq!(WhisperApr::overlap_skip_words(50, 0, window), 0);
        // Anti-vacuity: with a real overlap the heuristic still trims, so the
        // test cannot pass by making the function a constant zero.
        let real = WhisperApr::overlap_skip_words(50, WhisperApr::OVERLAP_SAMPLES, window);
        assert!(real > 0, "a genuine 5s overlap must still be trimmed");
        assert!(real <= 50, "cannot skip more words than exist");
        assert_eq!(WhisperApr::overlap_skip_words(0, 80_000, window), 0);
    }

    /// FALSIFY-CHUNKGAP-005 — a window cannot describe audio it does not
    /// contain. The 1.38s tail window of uh16k emitted `<|3.00|>`, putting
    /// cues at 54.2s on a 52.58s recording.
    #[test]
    fn segments_never_escape_their_window() {
        let segs = vec![
            Segment {
                start: 0.0,
                end: 1.0,
                text: "inside".to_string(),
                tokens: vec![],
                words: Vec::new(),
            },
            Segment {
                start: 1.0,
                end: 3.0,
                text: "straddles".to_string(),
                tokens: vec![],
                words: Vec::new(),
            },
            Segment {
                start: 1.9,
                end: 3.0,
                text: "outside".to_string(),
                tokens: vec![],
                words: Vec::new(),
            },
        ];
        let placed = WhisperApr::place_window_segments(segs, 1.38, 51.2);
        // Anti-vacuity: the in-window content survives, placed on the timeline.
        assert_eq!(placed.len(), 2, "in-window segments must be kept");
        assert_eq!(placed[0].text, "inside");
        assert!((placed[0].start - 51.2).abs() < 1e-3);
        for seg in &placed {
            assert!(
                seg.end <= 51.2 + 1.38 + 1e-3,
                "cue ends at {:.3}s, past the {:.3}s window it came from",
                seg.end,
                51.2 + 1.38
            );
        }
    }

    /// FALSIFY-CHUNKGAP-006 — coverage is measured, not assumed. Returns 0 for
    /// a decode that emitted nothing, and never exceeds the window.
    #[test]
    fn coverage_is_measured_from_the_segments() {
        let window = WhisperApr::CHUNK_SAMPLES;
        assert_eq!(WhisperApr::covered_samples(&[], window), 0);
        assert_eq!(
            WhisperApr::covered_samples(&segments_covering(17.0), window),
            17 * 16_000
        );
        // Anti-vacuity: a hallucinated over-long segment cannot inflate the
        // advance past the window it came from.
        assert_eq!(
            WhisperApr::covered_samples(&segments_covering(99.0), window),
            window
        );
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_short_audio_uses_single_chunk() {
        let _whisper = WhisperApr::tiny();

        // Audio shorter than 30 seconds should use single chunk
        let short_audio = vec![0.0_f32; 10 * 16000]; // 10 seconds
        assert!(short_audio.len() <= WhisperApr::CHUNK_SAMPLES);

        // This validates the transcribe method chooses single chunk path
        // (actual transcription requires loaded weights)
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_long_audio_uses_chunking() {
        let _whisper = WhisperApr::tiny();

        // Audio longer than 30 seconds should use chunked path
        let long_audio = vec![0.0_f32; 60 * 16000]; // 60 seconds
        assert!(long_audio.len() > WhisperApr::CHUNK_SAMPLES);

        // Validates that long audio triggers chunked transcription
        // (actual transcription requires loaded weights)
    }

    #[test]
    fn test_merge_overlapping_segments_empty() {
        let segments: Vec<Segment> = vec![];
        let merged = WhisperApr::stitch_segments(segments);
        assert!(merged.is_empty());
    }

    #[test]
    fn test_merge_overlapping_segments_single() {
        let segments = vec![Segment {
            start: 0.0,
            end: 5.0,
            text: "Hello".to_string(),
            tokens: vec![1, 2, 3],
            words: Vec::new(),
        }];
        let merged = WhisperApr::stitch_segments(segments);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "Hello");
    }

    #[test]
    fn test_merge_overlapping_segments_no_overlap() {
        let segments = vec![
            Segment {
                start: 0.0,
                end: 5.0,
                text: "Hello".to_string(),
                tokens: vec![1],
                words: Vec::new(),
            },
            Segment {
                start: 10.0,
                end: 15.0,
                text: "World".to_string(),
                tokens: vec![2],
                words: Vec::new(),
            },
        ];
        let merged = WhisperApr::stitch_segments(segments);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].text, "Hello");
        assert_eq!(merged[1].text, "World");
    }

    #[test]
    fn test_merge_overlapping_segments_with_overlap() {
        let segments = vec![
            Segment {
                start: 0.0,
                end: 5.0,
                text: "Hello".to_string(),
                tokens: vec![1],
                words: Vec::new(),
            },
            Segment {
                start: 4.9, // Overlaps with previous (within 0.1s tolerance)
                end: 10.0,
                text: "World".to_string(),
                tokens: vec![2],
                words: Vec::new(),
            },
        ];
        let merged = WhisperApr::stitch_segments(segments);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "Hello World");
        assert_eq!(merged[0].start, 0.0);
        assert_eq!(merged[0].end, 10.0);
        assert_eq!(merged[0].tokens, vec![1, 2]);
    }

    #[test]
    fn test_merge_overlapping_segments_multiple_overlaps() {
        let segments = vec![
            Segment {
                start: 0.0,
                end: 5.0,
                text: "A".to_string(),
                tokens: vec![1],
                words: Vec::new(),
            },
            Segment {
                start: 4.95,
                end: 10.0,
                text: "B".to_string(),
                tokens: vec![2],
                words: Vec::new(),
            },
            Segment {
                start: 9.95,
                end: 15.0,
                text: "C".to_string(),
                tokens: vec![3],
                words: Vec::new(),
            },
            Segment {
                start: 20.0, // Gap - no overlap
                end: 25.0,
                text: "D".to_string(),
                tokens: vec![4],
                words: Vec::new(),
            },
        ];
        let merged = WhisperApr::stitch_segments(segments);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].text, "A B C");
        assert_eq!(merged[0].end, 15.0);
        assert_eq!(merged[1].text, "D");
        assert_eq!(merged[1].start, 20.0);
    }

    fn seg(start: f32, end: f32, text: &str) -> Segment {
        Segment {
            start,
            end,
            text: text.to_string(),
            tokens: vec![],
            words: Vec::new(),
        }
    }

    /// #105 — the 5 s window overlap must not put the same phrase on the
    /// timeline twice.
    #[test]
    fn window_seek_never_emits_the_overlap_twice() {
        // Window 0 (0..30 s): "third" is cut at the window edge, so it is
        // left for the next window to decode.
        let w0 = vec![
            seg(0.0, 14.0, "first"),
            seg(14.0, 28.4, "second"),
            seg(28.4, 30.0, "third"),
        ];
        let (kept0, until0) = WhisperApr::seek_window_segments(w0, 30.0, 0.0, false, 0.0);
        let texts0: Vec<&str> = kept0.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts0, ["first", "second"]);
        assert!((until0 - 28.4).abs() < 1e-3, "seek point {until0}");

        // Window 1 starts at 25 s. Its local 0.9..3.4 is the same speech as
        // "second" (25.9..28.4 abs) and must not be emitted again.
        let w1 = vec![seg(0.9, 3.4, "second"), seg(3.4, 6.0, "third")];
        let (kept1, _) = WhisperApr::seek_window_segments(w1, 30.0, 25.0, false, until0);
        let texts1: Vec<&str> = kept1.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts1, ["third"]);
    }

    /// #105 — touching segments are two cues, not one 39 s blob.
    #[test]
    fn stitch_keeps_touching_segments_as_separate_cues() {
        let out =
            WhisperApr::stitch_segments(vec![seg(0.0, 5.0, "Hello"), seg(5.05, 10.0, "World")]);
        assert_eq!(out.len(), 2, "touching cues were concatenated: {out:?}");
        assert_eq!(out[0].text, "Hello");
        assert_eq!(out[1].text, "World");
    }

    fn argmax(xs: &[f32]) -> usize {
        let mut best = 0;
        for (i, &x) in xs.iter().enumerate() {
            if x > xs[best] {
                best = i;
            }
        }
        best
    }

    /// #106 — the first decoded step may only be a timestamp <= 1.0 s, never
    /// text or EOT (a full window decoded to "." + EOT before this rule).
    #[test]
    fn first_step_is_a_timestamp_not_text_or_eot() {
        let eot = tokenizer::special_tokens::EOT;
        let ts = tokenizer::special_tokens::TIMESTAMP_BASE;
        let mut logits = vec![0.0_f32; 51866];
        logits[13] = 10.0; // "."
        logits[eot as usize] = 9.0;
        logits[(ts + 20) as usize] = 1.0;
        let sot = [tokenizer::special_tokens::SOT, 50259, 50359, 50363];
        WhisperApr::apply_timestamp_rules(&mut logits, &sot, sot.len(), eot);
        let pick = argmax(&logits);
        assert!(
            (ts as usize..=ts as usize + 50).contains(&pick),
            "first step picked token {pick}, want a timestamp <= 1.0 s"
        );
    }

    /// #106 — after a lone timestamp the next token is a timestamp or EOT,
    /// and a later timestamp may not go backwards.
    #[test]
    fn timestamps_pair_and_never_decrease() {
        let eot = tokenizer::special_tokens::EOT;
        let ts = tokenizer::special_tokens::TIMESTAMP_BASE;
        let sot = [tokenizer::special_tokens::SOT, 50259, 50359, 50363];
        let mut tokens = sot.to_vec();
        tokens.extend_from_slice(&[ts + 100, 1000, ts + 200]); // lone ts after text
        let mut logits = vec![0.0_f32; 51866];
        logits[1000] = 10.0; // text where a timestamp is required
        logits[(ts + 150) as usize] = 9.0; // earlier than the last timestamp
        logits[(ts + 201) as usize] = 1.0;
        logits[eot as usize] = 0.5;
        WhisperApr::apply_timestamp_rules(&mut logits, &tokens, sot.len(), eot);
        let pick = argmax(&logits);
        assert!(
            pick == eot as usize || pick == (ts + 201) as usize,
            "picked {pick}; want EOT or a timestamp >= 4.00 s"
        );
    }

    /// #188 — `apply_timestamp_rules_with_specials` uses each vocabulary's own
    /// `timestamp_base` (50363 en-only, 50364 v2, 50365 v3/turbo) and `eot` so
    /// `<|0.00|>` is allowed on step 0 and `<|notimestamps|>` is never a time.
    #[test]
    fn apply_timestamp_rules_uses_vocab_timestamp_base_for_all_three_vocabs() {
        use tokenizer::special_tokens::SpecialTokens;

        let vocabs = [
            (
                "english_only_51864",
                51864usize,
                SpecialTokens::english_only(),
            ),
            (
                "multilingual_v2_51865",
                51865usize,
                SpecialTokens::multilingual(),
            ),
            (
                "multilingual_v3_51866",
                51866usize,
                SpecialTokens::multilingual_v3(),
            ),
        ];

        for (label, n_vocab, specials) in vocabs {
            let ts = specials.timestamp_base as usize;
            let no_ts = specials.no_timestamps as usize;
            let eot = specials.eot as usize;
            let sot = [specials.sot, specials.lang_base, specials.transcribe];

            // Step 0: only timestamps [0.00 s ..= 1.00 s] are allowed; <|notimestamps|> is masked.
            let mut logits = vec![0.0_f32; n_vocab];
            logits[no_ts] = 10.0;
            logits[ts] = 1.0;
            logits[ts + 50] = 0.5;
            logits[ts + 51] = 10.0;
            WhisperApr::apply_timestamp_rules_with_specials(
                &mut logits,
                &sot,
                sot.len(),
                &specials,
            );
            assert!(
                logits[no_ts].is_infinite() && logits[no_ts].is_sign_negative(),
                "{label}: <|notimestamps|> ({no_ts}) must be masked on step 0"
            );
            assert!(
                logits[ts].is_finite(),
                "{label}: <|0.00|> ({ts}) must remain finite on step 0"
            );
            assert!(
                logits[ts + 50].is_finite(),
                "{label}: <|1.00|> ({}) must remain finite on step 0",
                ts + 50
            );
            assert!(
                logits[ts + 51].is_infinite() && logits[ts + 51].is_sign_negative(),
                "{label}: <|1.02|> ({}) must be masked on step 0",
                ts + 51
            );
            assert_eq!(
                argmax(&logits),
                ts,
                "{label}: argmax on step 0 must pick <|0.00|> ({ts})"
            );

            // After a lone closing timestamp [sot, ts0, 100, ts0 + 50]: text (< eot)
            // is masked, while <|1.00|> (ts + 50) and EOT remain finite.
            let mut lone = sot.to_vec();
            lone.extend_from_slice(&[specials.timestamp_base, 100, specials.timestamp_base + 50]);
            let mut logits_lone = vec![-10.0_f32; n_vocab];
            logits_lone[100] = 5.0;
            logits_lone[eot] = 2.0;
            logits_lone[ts + 50] = 1.0;
            WhisperApr::apply_timestamp_rules_with_specials(
                &mut logits_lone,
                &lone,
                sot.len(),
                &specials,
            );
            assert!(
                logits_lone[100].is_infinite() && logits_lone[100].is_sign_negative(),
                "{label}: text token must be masked after lone closing timestamp"
            );
            assert!(
                logits_lone[eot].is_finite(),
                "{label}: EOT must remain finite"
            );
            assert!(
                logits_lone[ts + 50].is_finite(),
                "{label}: closing timestamp ({}) must remain finite",
                ts + 50
            );
            assert!(
                logits_lone[ts].is_infinite() && logits_lone[ts].is_sign_negative(),
                "{label}: earlier timestamp ({ts}) must be masked for monotonicity"
            );

            // After a pair [sot, ts0, 100, ts0 + 50, ts0 + 50]: all timestamps >= ts_base
            // are masked, text remains finite.
            let mut pair = lone;
            pair.push(specials.timestamp_base + 50);
            let mut logits_pair = vec![0.0_f32; n_vocab];
            logits_pair[100] = 2.0;
            logits_pair[ts + 60] = 5.0;
            WhisperApr::apply_timestamp_rules_with_specials(
                &mut logits_pair,
                &pair,
                sot.len(),
                &specials,
            );
            assert!(
                logits_pair[ts].is_infinite() && logits_pair[ts].is_sign_negative(),
                "{label}: timestamp token ({ts}) must be masked after a timestamp pair"
            );
            assert!(
                logits_pair[ts + 60].is_infinite() && logits_pair[ts + 60].is_sign_negative(),
                "{label}: later timestamp ({}) must be masked after a timestamp pair",
                ts + 60
            );
            assert!(
                logits_pair[100].is_finite(),
                "{label}: text must remain finite after pair"
            );

            // segments_from_tokens uses vocabulary-specific timestamp_base
            let decode = |t: &[u32]| (t == [100]).then(|| "hi".to_string());
            let segs = WhisperApr::segments_from_tokens(
                &[
                    specials.sot,
                    specials.timestamp_base,
                    100,
                    specials.timestamp_base + 50,
                ],
                &specials,
                decode,
            );
            assert_eq!(
                segs.len(),
                1,
                "{label}: segments_from_tokens expected 1 segment"
            );
            assert!(
                (segs[0].start - 0.0).abs() < 1e-6,
                "{label}: start must be 0.00s"
            );
            assert!(
                (segs[0].end - 1.0).abs() < 1e-6,
                "{label}: end must be 1.00s"
            );
            assert!(
                WhisperApr::segments_from_tokens(
                    &[specials.sot, specials.no_timestamps, 100, specials.eot],
                    &specials,
                    decode,
                )
                .is_empty(),
                "{label}: <|notimestamps|> must not produce segments"
            );
        }
    }

    #[test]
    fn test_chunk_boundary_calculation() {
        // Verify chunk boundaries are calculated correctly
        let total_samples = 90 * 16000; // 90 seconds
        let chunk_size = WhisperApr::CHUNK_SAMPLES; // 30 seconds
        let overlap = WhisperApr::OVERLAP_SAMPLES; // 5 seconds

        // First chunk: 0 to 35 seconds (30 + 5 overlap)
        let chunk1_end = (0 + chunk_size + overlap).min(total_samples);
        assert_eq!(chunk1_end, 35 * 16000);

        // Second chunk: 30 to 65 seconds
        let chunk2_start = chunk_size; // 30 seconds
        let chunk2_end = (chunk2_start + chunk_size + overlap).min(total_samples);
        assert_eq!(chunk2_end, 65 * 16000);

        // Third chunk: 60 to 90 seconds (no overflow)
        let chunk3_start = 2 * chunk_size; // 60 seconds
        let chunk3_end = (chunk3_start + chunk_size + overlap).min(total_samples);
        assert_eq!(chunk3_end, total_samples);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_falsification_point_25_long_audio_full_transcription() {
        // Falsification Point 25: Long audio fails
        // Test: 10+ minute audio should be processable
        // (Note: actual transcription requires loaded model)

        let _whisper = WhisperApr::tiny();

        // 10 minutes of audio at 16kHz
        let ten_minutes_samples = 10 * 60 * 16000;
        assert!(ten_minutes_samples > WhisperApr::CHUNK_SAMPLES);

        // Calculate expected number of chunks
        let expected_chunks =
            (ten_minutes_samples + WhisperApr::CHUNK_SAMPLES - 1) / WhisperApr::CHUNK_SAMPLES;
        assert_eq!(expected_chunks, 20); // 10 min / 30 sec = 20 chunks

        // Verify chunk iteration covers all audio
        let mut offset = 0;
        let mut chunk_count = 0;
        while offset < ten_minutes_samples {
            let chunk_end = (offset + WhisperApr::CHUNK_SAMPLES + WhisperApr::OVERLAP_SAMPLES)
                .min(ten_minutes_samples);
            let _chunk_len = chunk_end - offset;
            offset += WhisperApr::CHUNK_SAMPLES;
            chunk_count += 1;
        }
        assert_eq!(chunk_count, 20);
    }

    #[test]
    fn test_falsification_point_30_streaming_consistency() {
        // Falsification Point 30: Streaming broken
        // Test: Chunked input should produce consistent output

        // Verify overlap is sufficient for boundary handling
        // 5 second overlap gives ~10-15 words of context at normal speech rate
        let overlap_seconds = WhisperApr::OVERLAP_SAMPLES as f32 / 16000.0;
        assert!((overlap_seconds - 5.0).abs() < 0.01);

        // Typical speech: 2-3 words per second
        // 5 second overlap = 10-15 words of context
        let expected_overlap_words = overlap_seconds * 2.5;
        assert!(expected_overlap_words >= 10.0);
    }

    /// #197 — Real `model::Decoder` parity: with non-zero self-attention Q/K/V/O
    /// and positional embeddings, two distinct prefixes ending in the same token
    /// produce measurably distinct logits (proving KV-cache sensitivity), interleaved
    /// beam hypotheses match standalone fresh-cache decoding bit-for-bit, and
    /// `WhisperApr::decode_features` runs end-to-end with `BeamSearch { beam_size: 2 }`.
    #[test]
    fn beam_prefix_kv_cache_matches_standalone_decoder_logits_bit_exact() {
        let mut cfg = model::ModelConfig::tiny();
        cfg.n_vocab = 51865;
        cfg.n_audio_layer = 1;
        cfg.n_text_layer = 1;
        cfg.n_audio_state = 8;
        cfg.n_text_state = 8;
        cfg.n_audio_head = 1;
        cfg.n_text_head = 1;
        cfg.n_text_ctx = 8;

        let mut decoder = model::Decoder::new(&cfg);
        for (i, v) in decoder.token_embedding_mut().iter_mut().enumerate() {
            let tok = i / 8;
            let dim = i % 8;
            // Non-periodic per-token pattern so distinct tokens have well-separated
            // logits after LayerNorm (avoiding constant-shift ties under f32 log_softmax).
            let raw = ((tok.wrapping_mul(31) ^ dim.wrapping_mul(17)) % 53) as f32;
            *v = (raw - 26.0) * 0.05;
        }
        for (i, v) in decoder.positional_embedding_mut().iter_mut().enumerate() {
            *v = ((i % 11) as f32 - 5.0) * 0.04;
        }
        let make_mat = |seed: usize| -> Vec<f32> {
            (0..64)
                .map(|i| (((i * 7 + seed * 13) % 19) as f32 - 9.0) * 0.06)
                .collect()
        };
        {
            let attn = decoder.blocks_mut()[0].self_attn_mut();
            attn.w_q_mut().set_weight(&make_mat(1));
            attn.w_k_mut().set_weight(&make_mat(2));
            attn.w_v_mut().set_weight(&make_mat(3));
            attn.w_o_mut().set_weight(&make_mat(4));
        }
        decoder.finalize_weights();

        let audio_features: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let mut beam_cache = inference::PrefixKvCache::<model::DecoderKVCache>::new();
        let mut scratch = decoder.create_decoder_scratch();

        // Interleave two hypotheses in beam-search step order, ending in the SAME
        // token (21) after distinct prefixes ([1, 20] vs [1, 10]) to prove non-vacuity.
        let interleaved: &[&[u32]] = &[&[1], &[1, 10], &[1, 20], &[1, 20, 21], &[1, 10, 21]];
        let mut logits_1_20_21 = Vec::new();
        let mut logits_1_10_21 = Vec::new();
        for &seq in interleaved {
            let beam_logits = beam_cache
                .eval(
                    seq,
                    || decoder.create_kv_cache(),
                    |hyp_cache, tok| {
                        decoder.forward_one_with_scratch(
                            tok,
                            &audio_features,
                            hyp_cache,
                            &mut scratch,
                        )
                    },
                )
                .expect("beam forward_one");

            // Decode the exact same sequence alone with a fresh cache
            let mut alone_cache = decoder.create_kv_cache();
            let mut alone_scratch = decoder.create_decoder_scratch();
            let mut alone_logits = Vec::new();
            for &tok in seq {
                alone_logits = decoder
                    .forward_one_with_scratch(
                        tok,
                        &audio_features,
                        &mut alone_cache,
                        &mut alone_scratch,
                    )
                    .expect("alone forward_one");
            }

            assert_eq!(
                beam_logits, alone_logits,
                "interleaved beam logits diverged from standalone logits for seq {seq:?}"
            );
            assert!(
                beam_logits.iter().all(|v| v.is_finite()),
                "logits must all be finite for seq {seq:?}"
            );
            if seq == [1, 20, 21] {
                logits_1_20_21 = beam_logits;
            } else if seq == [1, 10, 21] {
                logits_1_10_21 = beam_logits;
            }
        }

        // Non-vacuity: distinct prefixes ending in the same token 21 MUST differ.
        assert_ne!(
            logits_1_20_21, logits_1_10_21,
            "KV-cache self-attention must distinguish [1, 20, 21] from [1, 10, 21]"
        );

        // End-to-end wiring check through WhisperApr::decode_features with beam_size = 2.
        let opts = TranscribeOptions {
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 2,
                temperature: 0.0,
                patience: 1.0,
            },
            ..Default::default()
        };
        let init = [
            tokenizer::special_tokens::SOT,
            tokenizer::special_tokens::LANG_BASE,
            tokenizer::special_tokens::TRANSCRIBE,
        ];
        let out = WhisperApr::decode_features(
            &decoder,
            &cfg,
            tokenizer::special_tokens::EOT,
            |_| None,
            &audio_features,
            &init,
            &opts,
        )
        .expect("decode_features beam search");
        assert!(
            out.0.starts_with(&init) && out.0.len() > init.len(),
            "expected beam decode output starting with SOT prefix, got {:?}",
            out.0
        );
    }

    fn make_tiny_nonzero_decoder() -> (model::ModelConfig, model::Decoder, Vec<f32>) {
        let mut cfg = model::ModelConfig::tiny();
        cfg.n_vocab = 51865;
        cfg.n_audio_layer = 1;
        cfg.n_text_layer = 1;
        cfg.n_audio_state = 8;
        cfg.n_text_state = 8;
        cfg.n_audio_head = 1;
        cfg.n_text_head = 1;
        cfg.n_text_ctx = 8;

        let mut decoder = model::Decoder::new(&cfg);
        for (i, v) in decoder.token_embedding_mut().iter_mut().enumerate() {
            let tok = i / 8;
            let dim = i % 8;
            // Non-periodic per-token pattern so distinct tokens have well-separated
            // logits after LayerNorm (avoiding constant-shift ties under f32 log_softmax).
            let raw = ((tok.wrapping_mul(31) ^ dim.wrapping_mul(17)) % 53) as f32;
            *v = (raw - 26.0) * 0.05;
        }
        for (i, v) in decoder.positional_embedding_mut().iter_mut().enumerate() {
            *v = ((i % 11) as f32 - 5.0) * 0.04;
        }
        let make_mat = |seed: usize| -> Vec<f32> {
            (0..64)
                .map(|i| (((i * 7 + seed * 13) % 19) as f32 - 9.0) * 0.06)
                .collect()
        };
        {
            let attn = decoder.blocks_mut()[0].self_attn_mut();
            attn.w_q_mut().set_weight(&make_mat(1));
            attn.w_k_mut().set_weight(&make_mat(2));
            attn.w_v_mut().set_weight(&make_mat(3));
            attn.w_o_mut().set_weight(&make_mat(4));
        }
        decoder.finalize_weights();
        let audio_features: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        (cfg, decoder, audio_features)
    }

    /// #197 — `WhisperApr::decode_features` routes `BeamSearch` through
    /// `BeamSearchDecoder::decode_with_state` with bounded per-hypothesis KV
    /// caches and records `no_speech_prob` from the initial SOT token.
    #[test]
    fn test_beam_decode_features_stateful_parity_and_no_speech_prob() {
        let (cfg, decoder, audio_features) = make_tiny_nonzero_decoder();
        let init = [
            tokenizer::special_tokens::SOT,
            tokenizer::special_tokens::LANG_BASE,
            tokenizer::special_tokens::TRANSCRIBE,
        ];
        let opts = TranscribeOptions {
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 2,
                temperature: 0.0,
                patience: 1.0,
            },
            ..Default::default()
        };

        let (tokens, stats) = WhisperApr::decode_features(
            &decoder,
            &cfg,
            tokenizer::special_tokens::EOT,
            |_| None,
            &audio_features,
            &init,
            &opts,
        )
        .expect("decode_features stateful beam search");

        assert!(
            tokens.starts_with(&init) && tokens.len() > init.len(),
            "expected stateful beam decode to extend initial prefix, got {tokens:?}"
        );
        let nsp = stats
            .no_speech_prob
            .expect("beam search must record no_speech_prob from initial SOT token");
        assert!(
            nsp.is_finite() && (0.0..=1.0).contains(&nsp),
            "no_speech_prob must be in [0, 1], got {nsp}"
        );
        let avg = stats
            .avg_logprob
            .expect("beam search must record winning-hypothesis avg_logprob");
        assert!(
            avg.is_finite() && avg <= 0.0,
            "beam search avg_logprob must be finite and <= 0.0, got {avg}"
        );
    }

    /// #197 — `BeamSearch { beam_size: 1 }` through `decode_with_state_outcome` matches
    /// `DecodingStrategy::Greedy` token-for-token and produces identical `no_speech_prob`
    /// and `avg_logprob`.
    #[test]
    fn test_beam_size_one_matches_greedy_in_decode_features() {
        let (cfg, decoder, audio_features) = make_tiny_nonzero_decoder();
        let init = [
            tokenizer::special_tokens::SOT,
            tokenizer::special_tokens::LANG_BASE,
            tokenizer::special_tokens::TRANSCRIBE,
        ];

        let greedy_opts = TranscribeOptions {
            strategy: DecodingStrategy::Greedy,
            ..Default::default()
        };
        let beam1_opts = TranscribeOptions {
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 1,
                temperature: 0.0,
                patience: 1.0,
            },
            ..Default::default()
        };

        let (greedy_tokens, greedy_stats) = WhisperApr::decode_features(
            &decoder,
            &cfg,
            tokenizer::special_tokens::EOT,
            |_| None,
            &audio_features,
            &init,
            &greedy_opts,
        )
        .expect("greedy decode_features");

        let (beam1_tokens, beam1_stats) = WhisperApr::decode_features(
            &decoder,
            &cfg,
            tokenizer::special_tokens::EOT,
            |_| None,
            &audio_features,
            &init,
            &beam1_opts,
        )
        .expect("beam_size=1 decode_features");

        assert_eq!(
            beam1_tokens, greedy_tokens,
            "beam_size=1 must match greedy decoding token-for-token"
        );
        assert_eq!(
            beam1_stats.no_speech_prob, greedy_stats.no_speech_prob,
            "beam_size=1 and greedy must record identical no_speech_prob"
        );
        let greedy_avg = greedy_stats.avg_logprob.expect("greedy avg_logprob");
        let beam1_avg = beam1_stats.avg_logprob.expect("beam1 avg_logprob");
        assert!(
            (beam1_avg - greedy_avg).abs() < 1e-4,
            "beam_size=1 avg_logprob ({beam1_avg}) must match greedy ({greedy_avg})"
        );
    }

    /// #197 / #187 — Beam search records both `no_speech_prob` and `avg_logprob`,
    /// enabling `DecodedWindow::heard` to drop a low-confidence silent window when
    /// `no_speech_prob > no_speech_thold` and keep it when the threshold is raised.
    #[test]
    fn test_beam_search_silence_gate_applies_no_speech_thold() {
        let (cfg, decoder, audio_features) = make_tiny_nonzero_decoder();
        let init = [
            tokenizer::special_tokens::SOT,
            tokenizer::special_tokens::LANG_BASE,
            tokenizer::special_tokens::TRANSCRIBE,
        ];
        let opts = TranscribeOptions {
            strategy: DecodingStrategy::BeamSearch {
                beam_size: 2,
                temperature: 0.0,
                patience: 1.0,
            },
            ..Default::default()
        };

        let (_tokens, stats) = WhisperApr::decode_features(
            &decoder,
            &cfg,
            tokenizer::special_tokens::EOT,
            |_| None,
            &audio_features,
            &init,
            &opts,
        )
        .expect("beam decode_features");

        let nsp = stats.no_speech_prob.expect("beam no_speech_prob");
        let avg = stats.avg_logprob.expect("beam avg_logprob");
        assert!(
            avg < -1.0,
            "untrained tiny decoder should have low confidence avg_logprob < -1.0, got {avg}"
        );

        let sample_result = || TranscriptionResult {
            text: "hallucinated".to_string(),
            language: "en".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 1.0,
                text: "hallucinated".to_string(),
                tokens: vec![1, 2],
                words: Vec::new(),
            }],
            profiling: None,
        };

        // Threshold below measured no_speech_prob drops the window.
        let low_thold = (nsp * 0.5).max(0.0);
        let drop_opts = TranscribeOptions {
            no_speech_thold: Some(low_thold),
            ..opts.clone()
        };
        let (dropped, was_silent) = DecodedWindow {
            result: sample_result(),
            stats,
            single_timestamp_ending: false,
        }
        .heard(&drop_opts);
        assert!(
            was_silent,
            "beam window must be dropped when nsp ({nsp}) > thold ({low_thold})"
        );
        assert!(dropped.text.is_empty() && dropped.segments.is_empty());

        // Threshold above measured no_speech_prob keeps the window.
        let high_thold = (nsp + (1.0 - nsp) * 0.5).min(1.0);
        let keep_opts = TranscribeOptions {
            no_speech_thold: Some(high_thold),
            ..opts
        };
        let (kept, was_silent_high) = DecodedWindow {
            result: sample_result(),
            stats,
            single_timestamp_ending: false,
        }
        .heard(&keep_opts);
        assert!(
            !was_silent_high,
            "beam window must be kept when nsp ({nsp}) <= thold ({high_thold})"
        );
        assert_eq!(kept.text, "hallucinated");
    }

    /// #198 — For each of the three Whisper vocabularies (51864 English-only,
    /// 51865 multilingual v2, 51866 large-v3/turbo), `eot_token()` returns that
    /// vocabulary's EOT (`50256` / `50257` / `50257`), the greedy decoder stops
    /// at that EOT, and neither `Vocabulary::decode_with_eot` nor
    /// `BpeTokenizer::decode_with_eot` lets the end token reach the text.
    #[test]
    fn eot_token_and_decoders_stop_at_vocab_eot_for_all_three_vocabs() {
        let cases = [
            ("english_only_51864", 51864u32, 50256u32),
            ("multilingual_v2_51865", 51865u32, 50257u32),
            ("multilingual_v3_51866", 51866u32, 50257u32),
        ];

        for (label, n_vocab, expected_eot) in cases {
            let mut cfg = model::ModelConfig::tiny();
            cfg.n_vocab = n_vocab;
            cfg.n_audio_layer = 1;
            cfg.n_text_layer = 1;
            cfg.n_audio_state = 8;
            cfg.n_text_state = 8;
            cfg.n_audio_head = 1;
            cfg.n_text_head = 1;
            let model = WhisperApr::from_config(cfg);
            let eot = model.eot_token();
            assert_eq!(eot, expected_eot, "{label}: eot_token mismatch");

            // Greedy decoder must stop immediately when logits pick `eot` (50256 on en-only).
            let decoder = inference::GreedyDecoder::new(16);
            let mut steps = 0usize;
            let decoded = decoder
                .decode(
                    |_| {
                        steps += 1;
                        let mut logits = vec![-10.0_f32; n_vocab as usize];
                        if steps == 1 {
                            logits[72] = 10.0; // 'H'
                        } else {
                            logits[eot as usize] = 10.0;
                        }
                        Ok(logits)
                    },
                    &[50258],
                    eot,
                )
                .expect("greedy decode");
            assert_eq!(
                steps, 2,
                "{label}: decoder must stop on EOT ({eot}) at step 2"
            );
            assert_eq!(decoded, vec![50258, 72, eot], "{label}: decoded tokens");

            // Even if token 50256 has literal bytes in the vocabulary table,
            // decode_with_eot must skip `eot` so "<|endoftext|>" never reaches text.
            let mut vocab = tokenizer::Vocabulary::with_base_tokens();
            while vocab.len() <= expected_eot as usize {
                let id = vocab.len();
                let bytes = if id == expected_eot as usize {
                    b"<|endoftext|>".to_vec()
                } else {
                    b"x".to_vec()
                };
                vocab.add_token(bytes);
            }
            let bpe = tokenizer::BpeTokenizer::new(vocab.clone());
            let tok = tokenizer::Tokenizer::Bpe(bpe.clone());
            let stream = [72u32, 105, eot]; // "Hi" + EOT
            assert_eq!(
                vocab.decode_with_eot(&stream, eot).as_deref(),
                Some("Hi"),
                "{label}: Vocabulary::decode_with_eot must omit EOT ({eot})"
            );
            assert_eq!(
                bpe.decode_with_eot(&stream, true, eot).expect("bpe decode"),
                "Hi",
                "{label}: BpeTokenizer::decode_with_eot must omit EOT ({eot})"
            );
            assert_eq!(
                tok.decode_with_eot(&stream, eot).expect("tok decode"),
                "Hi",
                "{label}: Tokenizer::decode_with_eot must omit EOT ({eot})"
            );
        }
    }

    // =========================================================================
    // Moonshine Integration Tests
    // =========================================================================

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_constructs() {
        let model = WhisperApr::moonshine_tiny();
        assert_eq!(model.config.n_audio_state, 288);
        assert_eq!(model.config.n_text_state, 288);
        assert_eq!(model.config.n_audio_layer, 6);
        assert_eq!(model.config.n_text_layer, 6);
        assert_eq!(model.config.n_audio_head, 8);
        assert_eq!(model.config.n_text_head, 8);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_encoder_has_moonshine_blocks() {
        let model = WhisperApr::moonshine_tiny();
        // Encoder should have Moonshine blocks, not Whisper blocks
        assert!(model.encoder.moonshine_blocks().len() > 0);
        assert!(model.encoder.blocks().is_empty());
        assert!(model.encoder.rope().is_some());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_decoder_has_moonshine_blocks() {
        let model = WhisperApr::moonshine_tiny();
        // Decoder should have Moonshine blocks, not Whisper blocks
        assert!(model.decoder.moonshine_blocks().len() > 0);
        assert!(model.decoder.blocks().is_empty());
        assert!(model.decoder.rope().is_some());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_has_sentencepiece_tokenizer() {
        let model = WhisperApr::moonshine_tiny();
        match model.tokenizer() {
            tokenizer::Tokenizer::SentencePiece(_) => {} // expected
            tokenizer::Tokenizer::Bpe(_) => panic!("Moonshine should use SentencePiece tokenizer"),
        }
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_has_conv_stem() {
        let model = WhisperApr::moonshine_tiny();
        assert!(model.conv_stem.is_some());
        assert!(model.mel_filters.is_none());
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_initial_tokens() {
        let model = WhisperApr::moonshine_tiny();
        let tokens = model.get_initial_tokens("en", crate::Task::Transcribe);
        // Moonshine: just BOS token (SentencePiece token 1)
        assert_eq!(tokens, vec![1]);
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_tiny_eot_token() {
        let model = WhisperApr::moonshine_tiny();
        assert_eq!(model.eot_token(), 2); // SentencePiece EOS
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_encoder_forward_shape() {
        let model = WhisperApr::moonshine_tiny();
        let d_model = 288;
        let seq_len = 7; // variable-length input

        // Simulate ConvStem output: [seq_len, d_model]
        let features = vec![0.1_f32; seq_len * d_model];
        let output = model.encoder.forward(&features).expect("encoder forward");

        // Output should have same shape (seq_len preserved through transformer blocks)
        assert_eq!(output.len(), seq_len * d_model);
        assert!(output.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_decoder_forward_shape() {
        let model = WhisperApr::moonshine_tiny();
        let d_model = 288;
        let n_vocab = model.config.n_vocab as usize;

        // Simulate encoder output
        let enc_seq_len = 7;
        let encoder_output = vec![0.1_f32; enc_seq_len * d_model];

        // Decode 2 tokens
        let tokens = vec![1_u32, 100];
        let logits = model
            .decoder
            .forward(&tokens, &encoder_output)
            .expect("decoder forward");

        // Output: [seq_len, n_vocab]
        assert_eq!(logits.len(), tokens.len() * n_vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_variable_length_input() {
        let model = WhisperApr::moonshine_tiny();
        let d_model = 288;

        // Test different sequence lengths (Moonshine supports variable-length)
        for seq_len in [3, 7, 15, 31] {
            let features = vec![0.1_f32; seq_len * d_model];
            let output = model.encoder.forward(&features).expect("encoder forward");
            assert_eq!(
                output.len(),
                seq_len * d_model,
                "seq_len={seq_len} output mismatch"
            );
        }
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_whisper_tiny_unaffected() {
        // Verify Whisper models still work correctly after Moonshine changes
        let model = WhisperApr::tiny();
        assert!(model.encoder.blocks().len() > 0);
        assert!(model.encoder.moonshine_blocks().is_empty());
        assert!(model.encoder.rope().is_none());
        assert!(model.decoder.blocks().len() > 0);
        assert!(model.decoder.moonshine_blocks().is_empty());
        assert!(model.decoder.rope().is_none());
        assert!(model.mel_filters.is_some());
        assert!(model.conv_stem.is_none());
        match model.tokenizer() {
            tokenizer::Tokenizer::Bpe(_) => {} // expected
            tokenizer::Tokenizer::SentencePiece(_) => {
                panic!("Whisper should use BPE tokenizer")
            }
        }
    }

    // ========================================================================
    // Falsification tests: would have caught bugs found during systematic review
    // ========================================================================

    #[test]
    fn test_moonshine_encoder_uses_rmsnorm_final() {
        // Regression: encoder must use RmsNorm (not LayerNorm) for Moonshine
        let config = model::ModelConfig::moonshine_tiny();
        let encoder = model::Encoder::new(&config);
        assert!(
            encoder.ln_post_rms().is_some(),
            "Moonshine encoder must use RmsNorm for final layer norm"
        );
    }

    #[test]
    fn test_whisper_encoder_uses_layernorm_final() {
        // Regression: Whisper should still use LayerNorm, not RmsNorm
        let config = model::ModelConfig::tiny();
        let encoder = model::Encoder::new(&config);
        assert!(
            encoder.ln_post_rms().is_none(),
            "Whisper encoder must use LayerNorm, not RmsNorm"
        );
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_decoder_forward_one_sets_cross_attn_cached() {
        // Regression: forward_one must set cross_attn_cached=true for Moonshine
        let model = WhisperApr::moonshine_tiny();
        let d_model = 288;
        let n_layers = model.decoder.n_layers();
        let max_len = model.decoder.max_len();
        let enc_seq_len = 7;
        let encoder_output = vec![0.1_f32; enc_seq_len * d_model];

        let mut cache = model::DecoderKVCache::new(n_layers, d_model, max_len);
        assert!(!cache.cross_attn_cached);

        // Process one token
        let _logits = model
            .decoder
            .forward_one(1, &encoder_output, &mut cache)
            .expect("forward_one");

        assert!(
            cache.cross_attn_cached,
            "cross_attn_cached must be true after forward_one for Moonshine"
        );
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_decoder_forward_one_cache_has_layers() {
        // Regression: cache must have layers even for fallback decoder
        let config = model::ModelConfig::moonshine_tiny();
        let decoder = model::Decoder::new(&config);

        // Verify that a valid Moonshine decoder has cache layers
        let cache =
            model::DecoderKVCache::new(decoder.n_layers(), decoder.d_model(), decoder.max_len());
        assert!(
            !cache.self_attn_cache.is_empty(),
            "Moonshine decoder cache must have at least 1 layer"
        );
    }

    #[test]
    fn test_moonshine_decoder_is_finalized() {
        // Regression: is_finalized must handle empty-block case correctly
        let config = model::ModelConfig::moonshine_tiny();
        let decoder = model::Decoder::new(&config);
        // Moonshine blocks don't have finalization — should report as finalized
        assert!(
            decoder.is_finalized(),
            "Moonshine decoder should be considered finalized"
        );
    }

    #[test]
    fn test_whisper_decoder_is_finalized_initially_false() {
        // Whisper decoder has blocks that need finalization
        let config = model::ModelConfig::tiny();
        let decoder = model::Decoder::new(&config);
        // Whisper blocks need finalize_weights() to be called
        assert!(
            !decoder.is_finalized(),
            "Whisper decoder should NOT be finalized before finalize_weights()"
        );
    }

    #[test]
    #[ignore = "Allocates large model - run with --ignored"]
    fn test_moonshine_decoder_forward_traced() {
        // Regression: forward_traced must produce traces for Moonshine blocks
        let model = WhisperApr::moonshine_tiny();
        let d_model = 288;
        let enc_seq_len = 7;
        let encoder_output = vec![0.1_f32; enc_seq_len * d_model];

        let (logits, trace) = model
            .decoder
            .forward_traced(&[1, 2], &encoder_output)
            .expect("forward_traced");

        // Should have layer traces for Moonshine blocks
        let layer_traces: Vec<_> = trace
            .iter()
            .filter(|(name, _)| name.starts_with("layer_"))
            .collect();
        assert!(
            !layer_traces.is_empty(),
            "forward_traced must produce layer traces for Moonshine"
        );

        assert!(!logits.is_empty());
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_moonshine_encoder_forward_batch_uses_forward() {
        // Regression: forward_batch must dispatch correctly for non-mel frontends
        let config = model::ModelConfig::moonshine_tiny();
        let encoder = model::Encoder::new(&config);
        let d_model = 288;

        // forward_batch with already-projected features (Moonshine path)
        let batch = vec![vec![0.1_f32; 7 * d_model], vec![0.1_f32; 5 * d_model]];
        let results = encoder.forward_batch(&batch).expect("forward_batch");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].len(), 7 * d_model);
        assert_eq!(results[1].len(), 5 * d_model);
    }
}

/// #107: the legacy repetition penalty and trigram block are off by default.
#[cfg(test)]
mod repetition_default_107 {
    use super::*;

    const EOT: u32 = 50257;
    const N_VOCAB: usize = 50300;

    /// Tokens 11,12,13 then the pair 11,12 again: a trigram completion of 13 is
    /// already on record, and tokens 11 and 12 recur in the recent window.
    const REPEATED: [u32; 5] = [11, 12, 13, 11, 12];

    #[test]
    fn test_107_repetition_penalty_is_off_in_default_options() {
        assert!(!TranscribeOptions::default().repetition_penalty);
    }

    #[test]
    fn test_107_default_decode_applies_no_repetition_penalty() {
        let mut logits = vec![0.0_f32; N_VOCAB];
        WhisperApr::suppress_repetitions(&mut logits, &REPEATED, EOT, N_VOCAB, false);
        assert_eq!(logits[11], 0.0, "cumulative penalty applied by default");
        assert_eq!(logits[12], 0.0, "cumulative penalty applied by default");
    }

    #[test]
    fn test_107_default_decode_applies_no_trigram_block() {
        let mut logits = vec![0.0_f32; N_VOCAB];
        WhisperApr::suppress_repetitions(&mut logits, &REPEATED, EOT, N_VOCAB, false);
        assert_eq!(logits[13], 0.0, "trigram block applied by default");
    }

    #[test]
    fn test_107_flag_enables_penalty_and_trigram_block() {
        let mut logits = vec![0.0_f32; N_VOCAB];
        WhisperApr::suppress_repetitions(&mut logits, &REPEATED, EOT, N_VOCAB, true);
        assert_eq!(logits[11], -4.0);
        assert_eq!(logits[12], -4.0);
        assert_eq!(logits[13], -12.0, "-2 penalty plus -10 trigram block");
    }
}

#[cfg(all(test, feature = "std"))]
mod parakeet_hotwords_wiring_tests {
    use super::*;

    #[test]
    fn parakeet_pronunciations_rewrite_text_and_segments() {
        let (_terms, pronunciations) = model::transducer::hotwords::parse_hotword_entries(&[
            "rm -r = \"r m dash r\"".to_string(),
            "trueno".to_string(),
        ]);
        let mut text = "Run R M dash R on café.".to_string();
        let mut segments = vec![Segment {
            start: 0.0,
            end: 2.0,
            text: "Run R M dash R on café.".to_string(),
            tokens: vec![1, 2],
            words: Vec::new(),
        }];
        WhisperApr::apply_parakeet_pronunciations(&mut text, &mut segments, &pronunciations);
        assert_eq!(text, "Run rm -r on café.");
        assert_eq!(segments[0].text, "Run rm -r on café.");
    }

    #[test]
    fn parakeet_transcribe_accepts_term_pronunciation_hotwords() {
        let tiny = model::transducer::parakeet_runtime::ParakeetTdtModel::tiny_test()
            .expect("tiny parakeet")
            .with_vocab(
                format::parakeet_safetensors::ParakeetVocab::from_pieces(vec![
                    "<unk>".into(),
                    "\u{2581}r".into(),
                    "\u{2581}m".into(),
                    "\u{2581}dash".into(),
                    "\u{2581}rm".into(),
                    "\u{2581}café".into(),
                    "\u{2581}ok".into(),
                    "<blank>".into(),
                ])
                .expect("vocab"),
            );
        let mut model = WhisperApr::from_config(model::ModelConfig::tiny());
        model.parakeet = Some(Box::new(tiny));
        let pcm = vec![0.0_f32; 1600];
        let opts = TranscribeOptions {
            hotwords: vec!["rm -r = \"r m dash r\"".to_string(), "E = é".to_string()],
            ..TranscribeOptions::default()
        };
        let res = model
            .transcribe(&pcm, opts)
            .expect("parakeet transcribe with pronunciation hotwords");
        assert_eq!(res.language, "en");
    }

    #[test]
    fn decode_features_script_draft_matches_greedy_tokens_and_stats_exactly() {
        let mut cfg = model::ModelConfig::tiny();
        cfg.n_audio_layer = 1;
        cfg.n_text_layer = 1;
        cfg.n_audio_state = 8;
        cfg.n_text_state = 8;
        cfg.n_audio_head = 2;
        cfg.n_text_head = 2;
        cfg.n_vocab = 51865;
        cfg.n_text_ctx = 14;

        let mut decoder = model::Decoder::new(&cfg);
        for (i, val) in decoder.token_embedding_mut().iter_mut().enumerate() {
            *val = (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05;
        }
        decoder.finalize_weights();

        let audio_features: Vec<f32> = (0..4 * 8)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let specials = tokenizer::special_tokens::SpecialTokens::for_vocab_size(51865);
        let initial = [
            specials.sot,
            specials.lang_base,
            specials.transcribe,
            specials.no_timestamps,
        ];
        let eot = specials.eot;

        let encode_word = |text: &str| -> Option<Vec<u32>> {
            let toks: Vec<u32> = text
                .split_whitespace()
                .filter_map(|w| w.parse::<u32>().ok())
                .collect();
            (!toks.is_empty()).then_some(toks)
        };

        let (greedy_tokens, greedy_stats) = WhisperApr::decode_features(
            &decoder,
            &cfg,
            eot,
            encode_word,
            &audio_features,
            &initial,
            &TranscribeOptions::default(),
        )
        .expect("greedy decode_features");
        assert!(greedy_stats.no_speech_prob.is_some());
        assert!(greedy_stats.avg_logprob.is_some());

        let exact_script: String = greedy_tokens[initial.len()..]
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");

        let mut perturbed: Vec<u32> = greedy_tokens[initial.len()..].to_vec();
        if perturbed.len() >= 4 {
            perturbed[1] = (perturbed[1] + 5) % 50000;
            perturbed.insert(2, 42);
            perturbed.remove(4.min(perturbed.len() - 1));
        }
        let perturbed_script: String = perturbed
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");

        for (label, script) in [
            ("exact", exact_script),
            ("perturbed", perturbed_script),
            ("adversarial", "100 200 300 400 500".to_string()),
        ] {
            let opts = TranscribeOptions {
                draft_text: Some(script),
                ..TranscribeOptions::default()
            };
            let (draft_tokens, draft_stats) = WhisperApr::decode_features(
                &decoder,
                &cfg,
                eot,
                encode_word,
                &audio_features,
                &initial,
                &opts,
            )
            .expect("script-draft decode_features");
            assert_eq!(
                draft_tokens, greedy_tokens,
                "decode_features script-draft tokens diverged on {label}"
            );
            assert_eq!(
                draft_stats.no_speech_prob, greedy_stats.no_speech_prob,
                "no_speech_prob diverged on {label}"
            );
            assert_eq!(
                draft_stats.avg_logprob, greedy_stats.avg_logprob,
                "avg_logprob diverged on {label}"
            );
        }
    }

    #[test]
    fn decode_features_with_stepper_matches_decode_features_and_skips_intermediate_prompt_logits() {
        let cfg = model::ModelConfig {
            n_vocab: 51865,
            n_audio_ctx: 4,
            n_audio_state: 8,
            n_audio_head: 2,
            n_audio_layer: 1,
            n_text_ctx: 20,
            n_text_state: 8,
            n_text_head: 2,
            n_text_layer: 1,
            ..model::ModelConfig::tiny()
        };

        let mut decoder = model::Decoder::new(&cfg);
        for (i, val) in decoder.token_embedding_mut().iter_mut().enumerate() {
            *val = (((i * 19 + 5) % 23) as f32 - 11.0) * 0.05;
        }
        decoder.finalize_weights();

        let audio_features: Vec<f32> = (0..4 * 8)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.04)
            .collect();
        let specials = tokenizer::special_tokens::SpecialTokens::for_vocab_size(51865);
        let initial = [
            specials.sot,
            specials.lang_base,
            specials.transcribe,
            specials.no_timestamps,
        ];
        let eot = specials.eot;
        let opts = TranscribeOptions::default();

        let (expected_tokens, expected_stats) = WhisperApr::decode_features(
            &decoder,
            &cfg,
            eot,
            |_| None,
            &audio_features,
            &initial,
            &opts,
        )
        .expect("decode_features baseline");

        let mut cache = decoder.create_kv_cache();
        let mut scratch = decoder.create_decoder_scratch();
        let mut calls: Vec<(u32, bool)> = Vec::new();
        let (stepper_tokens, stepper_stats) = WhisperApr::decode_features_with_stepper(
            &cfg,
            eot,
            None,
            &initial,
            &opts,
            |token, need_logits| {
                calls.push((token, need_logits));
                if need_logits {
                    let logits = decoder.forward_one_with_scratch(
                        token,
                        &audio_features,
                        &mut cache,
                        &mut scratch,
                    )?;
                    Ok(Some(logits))
                } else {
                    decoder.forward_one_cache_only(
                        token,
                        &audio_features,
                        &mut cache,
                        &mut scratch,
                    )?;
                    Ok(None)
                }
            },
        )
        .expect("decode_features_with_stepper");

        assert_eq!(stepper_tokens, expected_tokens);
        assert_eq!(stepper_stats.no_speech_prob, expected_stats.no_speech_prob);
        assert_eq!(stepper_stats.avg_logprob, expected_stats.avg_logprob);
        // SOT needs raw logits (StatsRecorder), intermediate lang/task tokens skip logits,
        // final prompt token needs logits.
        assert!(calls.len() >= initial.len());
        assert_eq!(calls[0], (specials.sot, true));
        assert_eq!(calls[1], (specials.lang_base, false));
        assert_eq!(calls[2], (specials.transcribe, false));
        assert_eq!(calls[3], (specials.no_timestamps, true));
    }

    #[test]
    fn decode_features_with_stepper_errors_when_stepper_returns_none_for_needed_logits() {
        let cfg = model::ModelConfig {
            n_vocab: 51865,
            n_audio_ctx: 4,
            n_audio_state: 8,
            n_audio_head: 2,
            n_audio_layer: 1,
            n_text_ctx: 12,
            n_text_state: 8,
            n_text_head: 2,
            n_text_layer: 1,
            ..model::ModelConfig::tiny()
        };
        let specials = tokenizer::special_tokens::SpecialTokens::for_vocab_size(51865);
        let initial = [specials.sot, specials.no_timestamps];
        let err = WhisperApr::decode_features_with_stepper(
            &cfg,
            specials.eot,
            None,
            &initial,
            &TranscribeOptions::default(),
            |_token, _need_logits| Ok(None),
        )
        .expect_err("must fail closed when stepper returns None for needed logits");
        assert!(
            err.to_string().contains("returned None"),
            "unexpected error: {err}"
        );
    }
}
