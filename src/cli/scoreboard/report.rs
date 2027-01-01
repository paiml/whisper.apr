//! The `--json` reports of `score --reference` and `score --set`. A value that is not
//! measured is `null`.

use serde::Serialize;

use crate::cli::commands::{CliError, CliResult};

use super::set::{pooled, pooled_range, pooled_timing, run_file, Scored};
use super::transcribe::{DecodeSettings, EngineRun, RunMetrics};
use super::{kind_name, wer_percent, ReferenceKind, TermErrors, TimingMetrics, WordErrors};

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
struct TimingReport {
    matched_words: usize,
    mean_abs_error_ms: f64,
    median_abs_error_ms: f64,
    p95_abs_error_ms: f64,
    max_abs_error_ms: f64,
}

impl From<TimingMetrics> for TimingReport {
    fn from(m: TimingMetrics) -> Self {
        Self {
            matched_words: m.matched_words,
            mean_abs_error_ms: m.mean_abs_error_ms,
            median_abs_error_ms: m.median_abs_error_ms,
            p95_abs_error_ms: m.p95_abs_error_ms,
            max_abs_error_ms: m.max_abs_error_ms,
        }
    }
}

#[derive(Serialize)]
struct FileReport {
    #[serde(flatten)]
    head: Head,
    #[serde(flatten)]
    counts: Counts,
    #[serde(skip_serializing_if = "Option::is_none")]
    terms: Option<TermsReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<TimingReport>,
}

#[derive(Serialize)]
struct RunReport {
    wall_ms: f64,
    audio_secs: f64,
    rtf: Option<f64>,
}

impl From<RunMetrics> for RunReport {
    fn from(m: RunMetrics) -> Self {
        Self {
            wall_ms: m.wall_ms,
            audio_secs: m.audio_secs,
            rtf: m.rtf,
        }
    }
}

#[derive(Serialize)]
struct EngineReport<'a> {
    name: &'a str,
    model: &'a str,
    backend: &'a str,
    binary_sha256: Option<&'a str>,
    model_sha256: Option<&'a str>,
    settings: &'a DecodeSettings,
    model_load_ms: f64,
    wall_ms: f64,
    audio_secs: f64,
    rtf: Option<f64>,
    peak_memory_bytes: Option<u64>,
}

impl<'a> From<&'a EngineRun> for EngineReport<'a> {
    fn from(e: &'a EngineRun) -> Self {
        Self {
            name: &e.name,
            model: &e.model,
            backend: &e.backend,
            binary_sha256: e.binary_sha256.as_deref(),
            model_sha256: e.model_sha256.as_deref(),
            settings: &e.settings,
            model_load_ms: e.model_load_ms,
            wall_ms: e.wall_ms,
            audio_secs: e.audio_secs,
            rtf: e.rtf,
            peak_memory_bytes: e.peak_memory_bytes,
        }
    }
}

#[derive(Serialize)]
struct Row<'a> {
    file: &'a str,
    #[serde(flatten)]
    counts: Counts,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<TimingReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    run: Option<RunReport>,
}

#[derive(Serialize)]
struct Total<'a> {
    #[serde(flatten)]
    counts: Counts,
    longest_lost_run_file: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<TimingReport>,
}

#[derive(Serialize)]
struct SilentReport<'a> {
    expect_silent: bool,
    word_rules: &'static str,
    invented: usize,
    passed: bool,
    words: &'a [String],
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
    #[serde(skip_serializing_if = "Option::is_none")]
    engine: Option<EngineReport<'a>>,
    rows: Vec<Row<'a>>,
    total: Total<'a>,
    range_95: Option<Range>,
}

#[derive(Serialize)]
struct EngineSetBody<'a> {
    engine: EngineReport<'a>,
    rows: Vec<Row<'a>>,
    total: Total<'a>,
    range_95: Option<Range>,
}

#[derive(Serialize)]
struct CompareSetReport<'a> {
    #[serde(flatten)]
    head: Head,
    engines: Vec<EngineSetBody<'a>>,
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
    timing: Option<TimingMetrics>,
) -> CliResult<String> {
    to_text(&FileReport {
        head: Head::new(kind),
        counts: Counts::new(errors, words),
        terms: terms.map(|t| TermsReport {
            occurrences: t.occurrences,
            errors: t.errors,
            error_rate_percent: t.error_rate_percent(),
        }),
        timing: timing.map(TimingReport::from),
    })
}

/// The report of a set: every row, the pooled total and the range
pub(super) fn set_report(
    kind: ReferenceKind,
    rows: &[Scored],
    engine: Option<&EngineRun>,
) -> CliResult<String> {
    let (errors, words) = pooled(rows);
    to_text(&SetReport {
        head: Head::new(kind),
        engine: engine.map(EngineReport::from),
        rows: rows
            .iter()
            .map(|r| Row {
                file: &r.name,
                counts: Counts::new(r.errors, r.words),
                timing: r.timing.map(TimingReport::from),
                run: r.run.map(RunReport::from),
            })
            .collect(),
        total: Total {
            counts: Counts::new(errors, words),
            longest_lost_run_file: run_file(rows, errors.longest_lost_run),
            timing: pooled_timing(rows).map(TimingReport::from),
        },
        range_95: pooled_range(rows).map(|(low_percent, high_percent)| Range {
            low_percent,
            high_percent,
        }),
    })
}

/// The report of a multi-engine comparison on the same set
pub(super) fn compare_set_report(
    kind: ReferenceKind,
    runs: &[(Vec<Scored>, EngineRun)],
) -> CliResult<String> {
    let engines = runs
        .iter()
        .map(|(rows, eng)| {
            let (errors, words) = pooled(rows);
            EngineSetBody {
                engine: EngineReport::from(eng),
                rows: rows
                    .iter()
                    .map(|r| Row {
                        file: &r.name,
                        counts: Counts::new(r.errors, r.words),
                        timing: r.timing.map(TimingReport::from),
                        run: r.run.map(RunReport::from),
                    })
                    .collect(),
                total: Total {
                    counts: Counts::new(errors, words),
                    longest_lost_run_file: run_file(rows, errors.longest_lost_run),
                    timing: pooled_timing(rows).map(TimingReport::from),
                },
                range_95: pooled_range(rows).map(|(low_percent, high_percent)| Range {
                    low_percent,
                    high_percent,
                }),
            }
        })
        .collect();
    to_text(&CompareSetReport {
        head: Head::new(kind),
        engines,
    })
}

/// The report of `score --expect-silent --json`
pub(super) fn silent_report(words: &[String]) -> CliResult<String> {
    to_text(&SilentReport {
        expect_silent: true,
        word_rules: WORD_RULES,
        invented: words.len(),
        passed: words.is_empty(),
        words,
    })
}
