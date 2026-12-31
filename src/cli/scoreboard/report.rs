//! The `--json` reports of `score --reference` and `score --set`. A value that is not
//! measured is `null`.

use serde::Serialize;

use crate::cli::commands::{CliError, CliResult};

use super::set::{pooled, pooled_range, run_file, Scored};
use super::{kind_name, wer_percent, ReferenceKind, TermErrors, WordErrors};

/// The word rules, written in every report
const WORD_RULES: &str = "lowercase; apostrophes (' and U+2019) removed; a '.' or ',' \
    directly between two digits 0 to 9 stays in the number; every other character that is not a \
    letter or number (Unicode alphabetic or numeric) separates words, hyphens, dashes, slashes \
    and underscores among them; numbers are not converted to words; in .srt files cue numbers, \
    timestamps and whole [TAG] words are dropped";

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
struct TermsReport {
    occurrences: usize,
    errors: usize,
    error_rate_percent: Option<f64>,
}

#[derive(Serialize)]
struct FileReport {
    #[serde(flatten)]
    head: Head,
    #[serde(flatten)]
    counts: Counts,
    #[serde(skip_serializing_if = "Option::is_none")]
    terms: Option<TermsReport>,
}

#[derive(Serialize)]
struct Row<'a> {
    file: &'a str,
    #[serde(flatten)]
    counts: Counts,
}

#[derive(Serialize)]
struct Total<'a> {
    #[serde(flatten)]
    counts: Counts,
    longest_lost_run_file: Option<&'a str>,
}

#[derive(Serialize)]
struct Range {
    low_percent: f64,
    high_percent: f64,
}

#[derive(Serialize)]
struct SetReport<'a> {
    #[serde(flatten)]
    head: Head,
    rows: Vec<Row<'a>>,
    total: Total<'a>,
    range_95: Option<Range>,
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
    terms: Option<TermErrors>,
) -> CliResult<String> {
    to_text(&FileReport {
        head: Head::new(kind),
        counts: Counts::new(errors, words),
        terms: terms.map(|t| TermsReport {
            occurrences: t.occurrences,
            errors: t.errors,
            error_rate_percent: t.error_rate_percent(),
        }),
    })
}

/// The report of a set: every row, the pooled total and the range
pub(super) fn set_report(kind: ReferenceKind, rows: &[Scored]) -> CliResult<String> {
    let (errors, words) = pooled(rows);
    to_text(&SetReport {
        head: Head::new(kind),
        rows: rows
            .iter()
            .map(|r| Row {
                file: &r.name,
                counts: Counts::new(r.errors, r.words),
            })
            .collect(),
        total: Total {
            counts: Counts::new(errors, words),
            longest_lost_run_file: run_file(rows, errors.longest_lost_run),
        },
        range_95: pooled_range(rows).map(|(low_percent, high_percent)| Range {
            low_percent,
            high_percent,
        }),
    })
}
