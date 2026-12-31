//! File I/O helpers that always include the failing path while preserving
//! the underlying [`io::ErrorKind`] (#231).

use std::fs::{self, File};
use std::io;
use std::path::Path;

/// Wrap `err` with `path` in its display message while preserving `err.kind()`.
#[must_use]
pub fn with_path(path: &Path, err: &io::Error) -> io::Error {
    io::Error::new(err.kind(), format!("{}: {err}", path.display()))
}

/// Open `path` for reading, naming `path` in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming `path` with the original `io::ErrorKind`.
pub fn open_file(path: &Path) -> io::Result<File> {
    File::open(path).map_err(|e| with_path(path, &e))
}

/// Read all bytes from `path`, naming `path` in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming `path` with the original `io::ErrorKind`.
pub fn read_bytes(path: &Path) -> io::Result<Vec<u8>> {
    fs::read(path).map_err(|e| with_path(path, &e))
}

/// Read UTF-8 text from `path`, naming `path` in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming `path` with the original `io::ErrorKind`.
pub fn read_to_string(path: &Path) -> io::Result<String> {
    fs::read_to_string(path).map_err(|e| with_path(path, &e))
}

/// Write `contents` to `path`, naming `path` in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming `path` with the original `io::ErrorKind`.
pub fn write_bytes(path: &Path, contents: impl AsRef<[u8]>) -> io::Result<()> {
    fs::write(path, contents).map_err(|e| with_path(path, &e))
}

/// Create directory `path` and parents, naming `path` in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming `path` with the original `io::ErrorKind`.
pub fn create_dir_all(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path).map_err(|e| with_path(path, &e))
}

/// Rename `from` to `to`, naming both paths in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming both paths with the original `io::ErrorKind`.
pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("{} -> {}: {e}", from.display(), to.display()),
        )
    })
}

/// Read filesystem metadata for `path`, naming `path` in any error with `ErrorKind` preserved.
///
/// # Errors
/// Returns an `io::Error` naming `path` with the original `io::ErrorKind`.
pub fn metadata(path: &Path) -> io::Result<fs::Metadata> {
    fs::metadata(path).map_err(|e| with_path(path, &e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::Args;
    use crate::cli::commands::run;
    use clap::Parser;

    fn run_cli_expect_path(argv: &[&str], expected_path: &Path, label: &str) {
        let args = Args::try_parse_from(argv).unwrap_or_else(|e| panic!("{label}: parse: {e}"));
        let err = run(args).expect_err(&format!("{label}: expected CLI error"));
        let msg = err.to_string();
        let needle = expected_path.display().to_string();
        assert!(
            msg.contains(&needle),
            "{label}: error '{msg}' must contain path '{needle}'"
        );
    }

    #[test]
    fn helpers_name_path_and_preserve_error_kind_for_missing_and_directory() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing = tmp.path().join("does-not-exist.bin");
        let dir = tmp.path().join("a-folder");
        fs::create_dir_all(&dir).expect("mkdir");

        for (label, err) in [
            ("open_file missing", open_file(&missing).unwrap_err()),
            ("read_bytes missing", read_bytes(&missing).unwrap_err()),
            (
                "read_to_string missing",
                read_to_string(&missing).unwrap_err(),
            ),
            ("metadata missing", metadata(&missing).unwrap_err()),
            (
                "rename missing",
                rename(&missing, &tmp.path().join("dst")).unwrap_err(),
            ),
        ] {
            assert_eq!(err.kind(), io::ErrorKind::NotFound, "{label}: kind");
            assert!(
                err.to_string().contains(&missing.display().to_string()),
                "{label}: must name path: {err}"
            );
        }

        let raw_read_kind = fs::read(&dir).unwrap_err().kind();
        let raw_write_kind = fs::write(&dir, b"x").unwrap_err().kind();

        let e_read = read_bytes(&dir).unwrap_err();
        assert_eq!(e_read.kind(), raw_read_kind);
        assert!(e_read.to_string().contains(&dir.display().to_string()));

        let e_str = read_to_string(&dir).unwrap_err();
        assert_eq!(e_str.kind(), raw_read_kind);
        assert!(e_str.to_string().contains(&dir.display().to_string()));

        let e_write = write_bytes(&dir, b"x").unwrap_err();
        assert_eq!(e_write.kind(), raw_write_kind);
        assert!(e_write.to_string().contains(&dir.display().to_string()));

        let blocker = tmp.path().join("file-blocker");
        fs::write(&blocker, b"x").expect("write blocker");
        let blocked_dir = blocker.join("child");
        let e_mkdir = create_dir_all(&blocked_dir).unwrap_err();
        assert!(e_mkdir
            .to_string()
            .contains(&blocked_dir.display().to_string()));
    }

    #[test]
    fn cli_commands_name_missing_and_folder_paths_in_errors() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing = tmp.path().join("missing-input.wav");
        let dir = tmp.path().join("dir-as-file");
        fs::create_dir_all(&dir).expect("mkdir");
        let dummy_model = tmp.path().join("dummy.apr");
        fs::write(&dummy_model, crate::format::create_test_apr()).expect("write apr");
        let dummy_wav = tmp.path().join("dummy.wav");
        fs::write(&dummy_wav, b"RIFF").expect("write wav");

        let m = missing.to_str().expect("utf8");
        let d = dir.to_str().expect("utf8");
        let dm = dummy_model.to_str().expect("utf8");
        let dw = dummy_wav.to_str().expect("utf8");

        // transcribe: missing + folder
        run_cli_expect_path(
            &["whisper-apr", "-q", "transcribe", "-f", m],
            &missing,
            "transcribe missing",
        );
        run_cli_expect_path(
            &["whisper-apr", "-q", "transcribe", "-f", d],
            &dir,
            "transcribe folder",
        );

        // translate: missing + folder
        run_cli_expect_path(
            &["whisper-apr", "-q", "translate", "-f", m],
            &missing,
            "translate missing",
        );
        run_cli_expect_path(
            &["whisper-apr", "-q", "translate", "-f", d],
            &dir,
            "translate folder",
        );

        // summarize: missing + folder
        run_cli_expect_path(
            &["whisper-apr", "-q", "summarize", "-f", m],
            &missing,
            "summarize missing",
        );
        run_cli_expect_path(
            &["whisper-apr", "-q", "summarize", "-f", d],
            &dir,
            "summarize folder",
        );

        // validate: missing + folder
        run_cli_expect_path(
            &["whisper-apr", "-q", "validate", m],
            &missing,
            "validate missing",
        );
        run_cli_expect_path(
            &["whisper-apr", "-q", "validate", d],
            &dir,
            "validate folder",
        );

        // score: missing + folder
        run_cli_expect_path(
            &["whisper-apr", "-q", "score", "-f", m],
            &missing,
            "score missing",
        );
        run_cli_expect_path(
            &["whisper-apr", "-q", "score", "-f", d],
            &dir,
            "score folder",
        );

        // align: missing + folder
        run_cli_expect_path(
            &[
                "whisper-apr",
                "-q",
                "align",
                "--audio",
                m,
                "--text",
                "hello",
                "--model-path",
                dm,
            ],
            &missing,
            "align missing",
        );
        run_cli_expect_path(
            &[
                "whisper-apr",
                "-q",
                "align",
                "--audio",
                d,
                "--text",
                "hello",
                "--model-path",
                dm,
            ],
            &dir,
            "align folder",
        );

        // apr probe: missing + folder
        run_cli_expect_path(
            &["whisper-apr", "-q", "apr", "probe", m, dw],
            &missing,
            "apr probe missing",
        );
        run_cli_expect_path(
            &["whisper-apr", "-q", "apr", "probe", d, dw],
            &dir,
            "apr probe folder",
        );
    }
}
