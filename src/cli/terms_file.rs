//! Domain terms file loader for `transcribe --terms <FILE>` (#213).
//!
//! Each non-blank, non-`#` line defines one written term, optionally followed by
//! `= pronunciation` (with optional surrounding double quotes):
//!
//! ```text
//! # Comments and blank lines are ignored
//! trueno
//! aprender
//! rm -r = "r m dash r"
//! ```

use std::collections::HashSet;
use std::io::{ErrorKind, Read};
use std::path::Path;

use super::commands::{CliError, CliResult};

/// Maximum permitted `--terms` file size (256 KiB) to prevent unbounded memory reads.
pub(crate) const MAX_TERMS_FILE_BYTES: u64 = 256 * 1024;

/// One parsed entry from a `--terms` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TermEntry {
    /// Target written spelling of the term.
    pub term: String,
    /// Optional spoken pronunciation hint (kept for callers/diagnostics; never
    /// injected into the Whisper initial prompt).
    #[allow(dead_code)]
    pub pronunciation: Option<String>,
}

fn parse_pronunciation(
    raw_pron: &str,
    term: &str,
    source_label: &str,
    line_no: usize,
) -> CliResult<String> {
    let pron = if raw_pron.starts_with('"') || raw_pron.ends_with('"') {
        let Some(inner) = raw_pron.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
            return Err(CliError::InvalidArgument(format!(
                "{source_label}:{line_no}: invalid term entry for '{term}': unmatched quote in pronunciation"
            )));
        };
        inner.trim()
    } else {
        raw_pron
    };
    if pron.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "{source_label}:{line_no}: invalid term entry for '{term}': missing pronunciation after '='"
        )));
    }
    Ok(pron.to_string())
}

fn parse_term_line(trimmed: &str, source_label: &str, line_no: usize) -> CliResult<TermEntry> {
    let Some((lhs, rhs)) = trimmed.split_once('=') else {
        return Ok(TermEntry {
            term: trimmed.to_string(),
            pronunciation: None,
        });
    };
    let term = lhs.trim();
    if term.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "{source_label}:{line_no}: invalid term entry: missing term before '='"
        )));
    }
    let pron = parse_pronunciation(rhs.trim(), term, source_label, line_no)?;
    Ok(TermEntry {
        term: term.to_string(),
        pronunciation: Some(pron),
    })
}

/// Parse terms from `content`, attributing errors to `source_label`.
///
/// # Errors
/// Returns `InvalidArgument` if a line has an empty term, unmatched quote, or
/// empty pronunciation around `=`, or if the file yields no terms.
pub(crate) fn parse_terms_str(content: &str, source_label: &str) -> CliResult<Vec<TermEntry>> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut seen = HashSet::new();
    let mut entries = Vec::new();

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let entry = parse_term_line(trimmed, source_label, idx + 1)?;
        if seen.insert(entry.term.clone()) {
            entries.push(entry);
        }
    }

    if entries.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "terms file {source_label} has no terms"
        )));
    }

    Ok(entries)
}

/// Load a `--terms` file from disk, failing closed on missing, unreadable,
/// directory, oversized (>256 KiB), non-UTF-8, empty, or malformed files.
///
/// # Errors
/// Returns `FileNotFound` if `path` does not exist, `Io` on open/read failure,
/// or `InvalidArgument` on directory, oversized, non-UTF-8, empty, or malformed content.
pub(crate) fn load_terms_file(path: &Path) -> CliResult<Vec<TermEntry>> {
    let file = std::fs::File::open(path).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            CliError::FileNotFound(path.display().to_string())
        } else {
            CliError::Io(e)
        }
    })?;
    if file.metadata()?.is_dir() {
        return Err(CliError::InvalidArgument(format!(
            "terms path {} is a directory, expected a file",
            path.display()
        )));
    }
    let mut buf = Vec::new();
    file.take(MAX_TERMS_FILE_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_TERMS_FILE_BYTES {
        return Err(CliError::InvalidArgument(format!(
            "terms file {} exceeds {} byte limit",
            path.display(),
            MAX_TERMS_FILE_BYTES
        )));
    }
    let content = String::from_utf8(buf).map_err(|_| {
        CliError::InvalidArgument(format!("terms file {} is not valid UTF-8", path.display()))
    })?;
    parse_terms_str(&content, &path.display().to_string())
}

/// Merge written terms into an existing `--prompt` string (comma-separated).
///
/// Spoken pronunciations are intentionally excluded so the decoder is biased
/// toward the written spelling rather than phonetic words.
#[must_use]
pub(crate) fn merge_terms_into_prompt(existing_prompt: &str, entries: &[TermEntry]) -> String {
    if entries.is_empty() {
        return existing_prompt.to_string();
    }
    let joined: String = entries
        .iter()
        .map(|e| e.term.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    if existing_prompt.trim().is_empty() {
        joined
    } else {
        format!("{}, {joined}", existing_prompt.trim_end())
    }
}

/// Merge written terms into an existing `--hotwords` list, deduplicating while
/// preserving first-seen order.
#[must_use]
pub(crate) fn merge_terms_into_hotwords(existing: &[String], entries: &[TermEntry]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for word in existing {
        let trimmed = word.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    for entry in entries {
        if seen.insert(entry.term.clone()) {
            out.push(entry.term.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn parse_plain_comments_blank_bom_and_pronunciations() {
        let input = "\u{feff}# header comment\n  trueno  \n\naprender = ah-pren-der\nrm -r = \"r m dash r\"\ntrueno\n";
        let entries = parse_terms_str(input, "terms.txt").expect("parse");
        assert_eq!(
            entries,
            vec![
                TermEntry {
                    term: "trueno".to_string(),
                    pronunciation: None,
                },
                TermEntry {
                    term: "aprender".to_string(),
                    pronunciation: Some("ah-pren-der".to_string()),
                },
                TermEntry {
                    term: "rm -r".to_string(),
                    pronunciation: Some("r m dash r".to_string()),
                },
            ]
        );
    }

    #[test]
    fn parse_rejects_empty_and_malformed_lines() {
        assert!(parse_terms_str("# only comment\n   \n", "empty.txt").is_err());

        let missing_lhs = parse_terms_str("= spoken", "bad.txt").expect_err("empty lhs");
        assert!(missing_lhs.to_string().contains("bad.txt:1"));

        let missing_rhs = parse_terms_str("trueno =", "bad.txt").expect_err("empty rhs");
        assert!(missing_rhs.to_string().contains("bad.txt:1"));

        let empty_quotes = parse_terms_str("trueno = \"  \"", "bad.txt").expect_err("empty quotes");
        assert!(empty_quotes.to_string().contains("bad.txt:1"));

        let lone_quote = parse_terms_str("trueno = \"", "bad.txt").expect_err("lone quote");
        assert!(lone_quote.to_string().contains("unmatched quote"));

        let unclosed_quote =
            parse_terms_str("rm -r = \"r m dash r", "bad.txt").expect_err("unclosed quote");
        assert!(unclosed_quote.to_string().contains("unmatched quote"));
    }

    #[test]
    fn load_terms_file_missing_dir_oversized_and_valid() {
        let missing = Path::new("/nonexistent/whisper_apr_missing_terms_file.txt");
        assert!(matches!(
            load_terms_file(missing),
            Err(CliError::FileNotFound(_))
        ));

        let dir_err = load_terms_file(&std::env::temp_dir()).expect_err("directory must fail");
        assert!(matches!(dir_err, CliError::InvalidArgument(_)));

        let pid = std::process::id();
        let valid_guard =
            TempFileGuard(std::env::temp_dir().join(format!("wapr_terms_test_{pid}.txt")));
        std::fs::write(
            &valid_guard.0,
            "# list\nWhisperApr\nrm -r = \"r m dash r\"\n",
        )
        .expect("write");
        let loaded = load_terms_file(&valid_guard.0).expect("load");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].term, "WhisperApr");
        assert_eq!(loaded[1].term, "rm -r");
        assert_eq!(loaded[1].pronunciation.as_deref(), Some("r m dash r"));

        let big_guard =
            TempFileGuard(std::env::temp_dir().join(format!("wapr_terms_big_{pid}.txt")));
        let big_data = vec![b'a'; (MAX_TERMS_FILE_BYTES as usize) + 1];
        std::fs::write(&big_guard.0, &big_data).expect("write big");
        let big_err = load_terms_file(&big_guard.0).expect_err("oversized file must fail");
        assert!(big_err.to_string().contains("byte limit"), "{big_err}");
    }

    #[test]
    fn merge_prompt_and_hotwords_preserves_order_and_deduplicates() {
        let entries = vec![
            TermEntry {
                term: "trueno".to_string(),
                pronunciation: Some("true-eh-no".to_string()),
            },
            TermEntry {
                term: "rm -r".to_string(),
                pronunciation: Some("r m dash r".to_string()),
            },
        ];

        assert_eq!(merge_terms_into_prompt("", &entries), "trueno, rm -r");
        assert_eq!(
            merge_terms_into_prompt("Existing context.  ", &entries),
            "Existing context., trueno, rm -r"
        );
        assert_eq!(merge_terms_into_prompt("Only prompt", &[]), "Only prompt");

        let hw = merge_terms_into_hotwords(
            &[String::new(), " trueno ".to_string(), "CUDA".to_string()],
            &entries,
        );
        assert_eq!(hw, vec!["trueno", "CUDA", "rm -r"]);
    }
}
