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
use whisper_apr::cli::commands::CommandResult;
use whisper_apr::cli::{run, Args, CliResult, Command};

fn command_exit_code(is_align: bool, result: &CliResult<CommandResult>) -> u8 {
    whisper_apr::cli::uniform_exit_code(is_align, result)
}

#[allow(clippy::disallowed_methods)] // process::exit is appropriate in main()
fn main() {
    // Before any thread starts: the GPU pipeline needs it (whisper.apr#103).
    #[cfg(feature = "realizar-gpu")]
    whisper_apr::cuda::force_deterministic_gemm();

    // Initialize tracing if enabled
    #[cfg(feature = "tracing")]
    init_tracing();

    // Parse arguments
    let raw_args: Vec<String> = std::env::args().collect();
    let args = Args::parse_from(&raw_args);
    if let Some(notice) = whisper_apr::cli::surface::detect_clap_alias_notice(&raw_args) {
        eprintln!("{notice}");
    }
    let is_align = matches!(args.command, Command::Align(_));

    // Run CLI and handle errors with Jidoka principle
    let result = run(args);
    match &result {
        Err(whisper_apr::cli::CliError::ComplianceFailed { report, .. }) => println!("{report}"),
        Err(e) => eprintln!("Error: {e}"),
        Ok(_) => {}
    }
    let code = command_exit_code(is_align, &result);
    if code != 0 {
        std::process::exit(i32::from(code));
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

#[cfg(test)]
mod tests {
    use super::*;
    use whisper_apr::cli::CliError;

    #[test]
    fn command_exit_code_align_maps_0_1_2() {
        let ok0: CliResult<CommandResult> = Ok(CommandResult::success("{}").with_exit_code(0));
        let ok1: CliResult<CommandResult> = Ok(CommandResult::failure("{}").with_exit_code(1));
        let err: CliResult<CommandResult> = Err(CliError::InvalidArgument("bad".into()));
        assert_eq!(command_exit_code(true, &ok0), 0);
        assert_eq!(command_exit_code(true, &ok1), 1);
        assert_eq!(command_exit_code(true, &err), 2);
    }

    #[test]
    fn command_exit_code_uniform_grammar_maps_0_1_2_3() {
        let ok: CliResult<CommandResult> = Ok(CommandResult::success("ok"));
        let fail: CliResult<CommandResult> = Ok(CommandResult::failure("fail"));
        let not_found: CliResult<CommandResult> = Err(CliError::FileNotFound("missing.wav".into()));
        let invalid: CliResult<CommandResult> = Err(CliError::InvalidArgument("bad".into()));
        let broken: CliResult<CommandResult> = Err(CliError::NotImplemented("stub".into()));
        assert_eq!(command_exit_code(false, &ok), 0);
        assert_eq!(command_exit_code(false, &fail), 1);
        assert_eq!(command_exit_code(false, &not_found), 1);
        assert_eq!(command_exit_code(false, &invalid), 2);
        assert_eq!(command_exit_code(false, &broken), 3);
    }

    #[test]
    fn unknown_flag_exits_2_across_uniform_grammar_commands() {
        let cases: &[&[&str]] = &[
            &["whisper-apr", "--unknown-flag"],
            &["whisper-apr", "align", "--unknown-flag"],
            &["whisper-apr", "audio", "comply", "--unknown-flag"],
            &["whisper-apr", "audio", "score", "--unknown-flag"],
            &["whisper-apr", "surface", "--unknown-flag"],
            &["whisper-apr", "transcribe", "--unknown-flag"],
            &["whisper-apr", "transcript", "score", "--unknown-flag"],
        ];
        for argv in cases {
            let err = Args::try_parse_from(*argv).expect_err("unknown flag must fail clap parsing");
            assert_eq!(err.exit_code(), 2, "expected exit code 2 for {argv:?}");
        }
    }

    #[test]
    fn command_exit_code_compliance_failed_preserves_1_2_3() {
        for code in [1u8, 2, 3] {
            let err: CliResult<CommandResult> = Err(CliError::ComplianceFailed {
                exit_code: code,
                report: "{}".into(),
            });
            assert_eq!(command_exit_code(false, &err), code);
        }
    }
}
