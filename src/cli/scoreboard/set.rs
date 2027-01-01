//! Scoring many files in one run (`score --set`): one row per file, then a pooled total.

use std::io::Write;
use std::path::Path;

use crate::cli::args::{Args, ScoreArgs};
use crate::cli::commands::{CliError, CliResult, CommandResult};

use super::baseline::{check_baseline, BaselineKind};
use super::{
    count_word_errors, matched_word_timing_errors_ms, read_words_and_cues,
    reference_file_words_and_cues, report, summary_line, summary_with_range, wer_percent,
    TimingMetrics, WordErrors,
};

/// Resamples drawn for the 95% range
const DRAWS: usize = 10_000;
/// Seed of the resampling; fixed, so the same list always prints the same range
const SEED: u64 = 0x5EED_0182;
/// Position of the 2.5th percentile among the sorted draws
const LOW_RANK: usize = DRAWS * 25 / 1000 - 1;
/// Position of the 97.5th percentile among the sorted draws
const HIGH_RANK: usize = DRAWS * 975 / 1000 - 1;

/// One scored file of a set
pub(super) struct Scored {
    pub(super) name: String,
    pub(super) errors: WordErrors,
    pub(super) words: usize,
    pub(super) timing: Option<TimingMetrics>,
    pub(super) timing_errors_ms: Vec<f64>,
}

/// Entry point of `score --set`.
///
/// # Errors
/// Returns an error for a list without files, a row without exactly two columns, a missing
/// file, an empty reference or a failed write. No row is skipped.
pub fn run_set(args: &ScoreArgs, global: &Args) -> CliResult<CommandResult> {
    run_set_to(args, global, &mut std::io::stdout().lock())
}

/// `run_set` with the writer that gets the printed lines.
pub(super) fn run_set_to(
    args: &ScoreArgs,
    global: &Args,
    out: &mut dyn Write,
) -> CliResult<CommandResult> {
    let list = args
        .set
        .as_deref()
        .ok_or_else(|| CliError::InvalidArgument("--set is required".into()))?;
    let kind = args
        .reference_kind
        .ok_or_else(|| CliError::InvalidArgument("--set needs --reference-kind".into()))?;
    let rows = score_list(list)?;
    let (errors, words) = pooled(&rows);
    let current_wer = wer_percent(errors.total(), words);
    if global.json {
        let report = report::set_report(kind, &rows)?;
        writeln!(out, "{report}")?;
        if let Some(base) = args.baseline.as_deref() {
            check_baseline(base, BaselineKind::Set, kind, current_wer)?;
        }
        return Ok(CommandResult::success(report));
    }
    let run_in = run_file(&rows, errors.longest_lost_run)
        .map_or_else(String::new, |name| format!(" in {name}"));
    for row in &rows {
        let mut row_line = summary_line(kind, row.errors, row.words);
        if let Some(tm) = row.timing {
            row_line.push_str(&tm.format_suffix());
        }
        writeln!(out, "{}: {row_line}", row.name)?;
    }
    let range = range_text(&rows);
    let mut line = summary_with_range("TOTAL WER", &range, kind, errors, words, &run_in);
    if let Some(tm) = pooled_timing(&rows) {
        line.push_str(&tm.format_suffix());
    }
    writeln!(out, "{line}")?;
    if let Some(base) = args.baseline.as_deref() {
        check_baseline(base, BaselineKind::Set, kind, current_wer)?;
    }
    Ok(CommandResult::success(line))
}

/// The errors and reference words of all rows together
pub(super) fn pooled(rows: &[Scored]) -> (WordErrors, usize) {
    let errors = rows
        .iter()
        .fold(WordErrors::default(), |sum, r| sum + r.errors);
    (errors, rows.iter().map(|r| r.words).sum())
}

/// Pooled timing metrics across all matched SRT words in the set
pub(super) fn pooled_timing(rows: &[Scored]) -> Option<TimingMetrics> {
    let mut all: Vec<f64> = rows
        .iter()
        .flat_map(|r| r.timing_errors_ms.iter().copied())
        .collect();
    TimingMetrics::from_errors_ms(&mut all)
}

/// The first file with the longest lost run; None when no word was lost
pub(super) fn run_file(rows: &[Scored], run: usize) -> Option<&str> {
    rows.iter()
        .find(|r| run > 0 && r.errors.longest_lost_run == run)
        .map(|r| r.name.as_str())
}

/// Scores every row of the list, in order. Any error stops the run before a line is printed.
pub(super) fn score_list(list: &Path) -> CliResult<Vec<Scored>> {
    if !list.exists() {
        return Err(CliError::FileNotFound(list.display().to_string()));
    }
    let dir = list.parent().unwrap_or_else(|| Path::new(""));
    let mut rows = Vec::new();
    let text = std::fs::read_to_string(list)
        .map_err(|e| std::io::Error::new(e.kind(), format!("list {}: {e}", list.display())))?;
    // Some editors start a UTF-8 file with a byte order mark; it is not part of row 1
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    for (number, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (scored, reference) = two_columns(line).ok_or_else(|| {
            CliError::InvalidArgument(format!(
                "{} line {}: expected <scored path><TAB><reference path>",
                list.display(),
                number + 1
            ))
        })?;
        let row = format!("{} line {}", list.display(), number + 1);
        rows.push(score_pair(dir, scored, reference, &row)?);
    }
    if rows.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "list {} has no files",
            list.display()
        )));
    }
    Ok(rows)
}

/// The two non-empty columns of a list row, or None
fn two_columns(line: &str) -> Option<(&str, &str)> {
    let columns: Vec<&str> = line.split('\t').collect();
    match columns.as_slice() {
        [scored, reference] if !scored.is_empty() && !reference.is_empty() => {
            Some((*scored, *reference))
        }
        _ => None,
    }
}

/// Adds the list row to a file error, and the file where the error lacks it; the kind stays
fn in_row<T>(result: CliResult<T>, path: &Path, row: &str) -> CliResult<T> {
    result.map_err(|error| match error {
        CliError::FileNotFound(_) => CliError::FileNotFound(format!("{} ({row})", path.display())),
        CliError::Io(e) => CliError::Io(std::io::Error::new(
            e.kind(),
            format!("{} ({row}): {e}", path.display()),
        )),
        // An empty reference or a broken SRT cue: the message already names the file
        CliError::InvalidArgument(m) => CliError::InvalidArgument(format!("{row}: {m}")),
        other => other,
    })
}

/// Scores one scored file against its reference. Relative paths are taken from the list
/// folder; the row name is the scored path exactly as the list wrote it.
fn score_pair(dir: &Path, scored: &str, reference: &str, row: &str) -> CliResult<Scored> {
    let path = dir.join(reference);
    let (reference_words, ref_cues) = in_row(reference_file_words_and_cues(&path), &path, row)?;
    let path = dir.join(scored);
    let (hypothesis, hyp_cues) = in_row(read_words_and_cues(&path), &path, row)?;
    let timing_errors_ms = match (&ref_cues, &hyp_cues) {
        (Some(r), Some(h)) => matched_word_timing_errors_ms(r, h),
        _ => Vec::new(),
    };
    let mut sorted_errors = timing_errors_ms.clone();
    let timing = TimingMetrics::from_errors_ms(&mut sorted_errors);
    Ok(Scored {
        name: scored.to_owned(),
        errors: count_word_errors(&reference_words, &hypothesis),
        words: reference_words.len(),
        timing,
        timing_errors_ms,
    })
}

/// The 95% range of the pooled rate: `DRAWS` draws of as many whole files as there are,
/// with replacement. None with fewer than two files, which have no spread to measure.
pub(super) fn pooled_range(rows: &[Scored]) -> Option<(f64, f64)> {
    if rows.len() < 2 {
        return None;
    }
    let mut rng = SplitMix64(SEED);
    let mut rates: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let (errors, words) = (0..rows.len()).fold((0, 0), |(e, w), _| {
                let row = &rows[rng.index(rows.len())];
                (e + row.errors.total(), w + row.words)
            });
            wer_percent(errors, words)
        })
        .collect();
    rates.sort_by(f64::total_cmp);
    Some((rates[LOW_RANK], rates[HIGH_RANK]))
}

/// The range part of the TOTAL line, with a leading space
fn range_text(rows: &[Scored]) -> String {
    match pooled_range(rows) {
        Some((low, high)) => format!(" (95% range {low:.1}% to {high:.1}%, {} files)", rows.len()),
        None => " (95% range not measured (1 file))".to_owned(),
    }
}

/// splitmix64: a small generator for picking files, so no dependency is needed
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// An index below `n` (`n` > 0), by multiply-shift
    fn index(&mut self, n: usize) -> usize {
        ((u128::from(self.next_u64()) * n as u128) >> 64) as usize
    }
}
