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
use std::path::Path;

use super::commands::{CliError, CliResult};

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
    let raw_pron = rhs.trim();
    let pron = raw_pron
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .map_or(raw_pron, str::trim);
    if pron.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "{source_label}:{line_no}: invalid term entry for '{term}': missing pronunciation after '='"
        )));
    }
    Ok(TermEntry {
        term: term.to_string(),
        pronunciation: Some(pron.to_string()),
    })
}

/// Parse terms from `content`, attributing errors to `source_label`.
///
/// # Errors
/// Returns `InvalidArgument` if a line has an empty term or empty pronunciation
/// around `=`, or if the file yields no terms.
pub(crate) fn parse_terms_str(content: &str, source_label: &str) -> CliResult<Vec<TermEntry>> {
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
/// empty, or malformed files.
///
/// # Errors
/// Returns `FileNotFound` if `path` is not an existing file, `Io` on read
/// failure, or `InvalidArgument` on empty/malformed content.
pub(crate) fn load_terms_file(path: &Path) -> CliResult<Vec<TermEntry>> {
    if !path.is_file() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let content = std::fs::read_to_string(path)?;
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

    #[test]
    fn parse_plain_comments_blank_and_pronunciations() {
        let input = "\n# header comment\n  trueno  \n\naprender = ah-pren-der\nrm -r = \"r m dash r\"\ntrueno\n";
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
    }

    #[test]
    fn load_terms_file_missing_and_valid() {
        let missing = Path::new("/nonexistent/whisper_apr_missing_terms_file.txt");
        assert!(matches!(
            load_terms_file(missing),
            Err(CliError::FileNotFound(_))
        ));

        let path = std::env::temp_dir().join(format!("wapr_terms_test_{}.txt", std::process::id()));
        std::fs::write(&path, "# list\nWhisperApr\nrm -r = \"r m dash r\"\n").expect("write");
        let loaded = load_terms_file(&path).expect("load");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].term, "WhisperApr");
        assert_eq!(loaded[1].term, "rm -r");
        assert_eq!(loaded[1].pronunciation.as_deref(), Some("r m dash r"));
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
