//! CLI module for whisper-apr
//!
//! This module provides the command-line interface implementation.
//! All logic is testable and separate from the binary entry point.
//!
//! # Design Principles (Toyota Way)
//!
//! - **Jidoka**: Stop on errors with clear, actionable feedback
//! - **Genchi Genbutsu**: Provide visibility into the transcription process
//! - **Kaizen**: Incremental, test-driven development
//!
//! # Architecture
//!
//! All logic lives in this module for testability. The binary (`src/bin/whisper-apr.rs`)
//! is a thin shell that only calls `cli::run()`.
//!
//! ```text
//! src/cli/
//! ├── mod.rs       # This file - module exports
//! ├── args.rs      # Argument parsing with clap
//! ├── commands.rs  # Command implementations
//! └── output.rs    # Output formatters (txt, srt, vtt, json)
//! ```

pub mod align_cmd;
pub mod apr_args;
pub mod apr_commands;
pub mod args;
pub mod audio_comply;
pub mod audio_score;
pub mod commands;
pub(crate) mod fs_io;
pub mod gpu_fit;
pub mod model_loader;
pub mod output;
pub mod parity;
pub mod scoreboard;
pub mod surface;
#[cfg(feature = "std")]
pub mod tdt_cli;
#[cfg(feature = "std")]
pub mod tdt_cmd;
pub(crate) mod terms_file;
pub(crate) mod transcribe_options;
#[cfg(test)]
mod translate_bench_tests;

pub use align_cmd::AlignArgs;
pub use args::{Args, Command, TranscriptAction, TranscriptArgs};
pub use audio_comply::{AudioAction, AudioArgs, AudioComplyArgs};
pub use audio_score::AudioScoreArgs;
pub use commands::{
    run, uniform_exit_code, CliError, CliResult, EXIT_BROKEN, EXIT_FAIL, EXIT_NO_VERDICT, EXIT_PASS,
};
pub use output::OutputFormat;
pub use parity::{
    calculate_wer, ParityBenchmark, ParityConfig, ParityError, ParityResult, ParityTest,
};
pub use surface::{SurfaceArgs, SurfaceFormat};
