//! The `--json` report of `score --reference`.

use serde::Serialize;

use crate::cli::commands::{CliError, CliResult};

use super::{kind_name, wer_percent, ReferenceKind, WordErrors};

/// The word rules, written in every report
const WORD_RULES: &str = "lowercase; apostrophes (' and U+2019) removed; hyphens, dashes, \
    slashes and underscores split words; a '.' or ',' between two digits stays in the number; \
    other punctuation separates words; numbers are not converted to words; in .srt files cue \
    numbers, timestamps and whole [TAG] words are dropped";

#[derive(Serialize)]
struct Head {
    reference_kind: String,
    word_rules: &'static str,
}

impl Head {
    fn new(kind: ReferenceKind) -> Self {
        Self {
            reference_kind: kind_name(kind),
            word_rules: WORD_RULES,
        }
    }
}

#[derive(Serialize)]
struct Counts {
    words: usize,
    substituted: usize,
    lost: usize,
    invented: usize,
    wer_percent: f64,
    longest_lost_run: usize,
}

impl Counts {
    fn new(errors: WordErrors, words: usize) -> Self {
        Self {
            words,
            substituted: errors.substituted,
            lost: errors.lost,
            invented: errors.invented,
            wer_percent: wer_percent(errors.total(), words),
            longest_lost_run: errors.longest_lost_run,
        }
    }
}

#[derive(Serialize)]
struct FileReport {
    #[serde(flatten)]
    head: Head,
    #[serde(flatten)]
    counts: Counts,
}

fn to_text<T: Serialize>(report: &T) -> CliResult<String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| CliError::InvalidArgument(format!("json serialization failed: {e}")))
}

/// The report of one scored file
pub(super) fn file_report(
    kind: ReferenceKind,
    errors: WordErrors,
    words: usize,
) -> CliResult<String> {
    to_text(&FileReport {
        head: Head::new(kind),
        counts: Counts::new(errors, words),
    })
}
