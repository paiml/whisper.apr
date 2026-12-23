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

pub mod apr_args;
pub mod apr_commands;
pub mod args;
pub mod commands;
pub(crate) mod gpu_choice;
pub(crate) mod gpu_facts;
pub mod gpu_fit;
#[cfg(any(test, feature = "realizar-gpu"))]
pub(crate) mod gpu_start;
pub mod model_loader;
pub mod output;
pub mod parity;
pub mod scoreboard;
pub(crate) mod transcribe_options;

pub use args::{Args, Command};
pub use commands::{run, CliError, CliResult};
pub use output::OutputFormat;
pub use parity::{
    calculate_wer, ParityBenchmark, ParityConfig, ParityError, ParityResult, ParityTest,
};

#[cfg(test)]
mod translate_tests;

#[cfg(test)]
mod benchmark_tests;
