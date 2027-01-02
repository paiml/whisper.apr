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
    if is_align {
        whisper_apr::cli::align_cmd::align_exit_code(result)
    } else {
        match result {
            Ok(res) => res.exit_code.unwrap_or(u8::from(!res.success)),
            Err(whisper_apr::cli::CliError::ComplianceFailed { exit_code, .. }) => *exit_code,
            Err(_) => 1,
        }
    }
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
    let args = Args::parse();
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
    fn command_exit_code_non_align_maps_0_1() {
        let ok: CliResult<CommandResult> = Ok(CommandResult::success("ok"));
        let fail: CliResult<CommandResult> = Ok(CommandResult::failure("fail"));
        let err: CliResult<CommandResult> = Err(CliError::InvalidArgument("bad".into()));
        assert_eq!(command_exit_code(false, &ok), 0);
        assert_eq!(command_exit_code(false, &fail), 1);
        assert_eq!(command_exit_code(false, &err), 1);
    }

    #[test]
    fn clap_parse_error_for_align_uses_exit_code_2() {
        let err = Args::try_parse_from(["whisper-apr", "align", "--unknown-flag"])
            .expect_err("unknown flag must fail clap parsing");
        assert_eq!(err.exit_code(), 2);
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
