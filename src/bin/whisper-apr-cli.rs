//! whisper-apr CLI: Native command-line interface for whisper.apr
//!
//! This is a thin shell that delegates to library functions.
//! All logic lives in `whisper_apr::cli` for testability.
//!
//! # Design (Toyota Way - Jidoka)
//!
//! - Stop on errors with clear, actionable feedback
//! - All logic is testable in the library
//! - Binary is minimal, just parsing and dispatch
//!
//! See docs/specifications/cli-tui-spec.md for full specification.

use clap::Parser;
use whisper_apr::cli::{run, Args};

#[allow(clippy::disallowed_methods)] // process::exit is appropriate in main()
fn main() {
    // Before any thread starts: the GPU pipeline needs it (whisper.apr#103).
    #[cfg(feature = "realizar-gpu")]
    whisper_apr::cuda::force_deterministic_gemm();

    // Initialize tracing if enabled
    #[cfg(feature = "tracing")]
    init_tracing();

    // Parse arguments
    let args = Args::parse();
    let error_exit_code = if matches!(args.command, whisper_apr::cli::Command::Align(_)) {
        2
    } else {
        1
    };

    // Run CLI and handle errors with Jidoka principle
    match run(args) {
        Ok(result) => {
            if let Some(code) = result.exit_code {
                if code != 0 {
                    std::process::exit(i32::from(code));
                }
            } else if !result.success {
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(error_exit_code);
        }
    }
}

#[cfg(feature = "tracing")]
fn init_tracing() {
    use tracing_subscriber::prelude::*;
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_subscriber::EnvFilter::from_default_env())
        .init();
}
