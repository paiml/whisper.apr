//! Scoring many files in one run (`score --set`): one row per file, then a pooled total.

use std::io::Write;
use std::path::Path;

use crate::cli::args::{Args, ScoreArgs};
use crate::cli::commands::{CliError, CliResult, CommandResult};

use super::{
    count_word_errors, read_words, reference_file_words, summary_line, summary_with_range,
    WordErrors,
};

/// One scored file of a set
pub(super) struct Scored {
    pub(super) name: String,
    pub(super) errors: WordErrors,
    pub(super) words: usize,
}

/// Entry point of `score --set`.
///
/// # Errors
/// Returns an error for `--json` (not supported yet), a list without files, a row without
/// exactly two columns, a missing file, an empty reference or a failed write. No row is skipped.
pub fn run_set(args: &ScoreArgs, global: &Args) -> CliResult<CommandResult> {
    run_set_to(args, global, &mut std::io::stdout().lock())
}

/// `run_set` with the writer that gets the printed lines.
pub(super) fn run_set_to(
    args: &ScoreArgs,
    global: &Args,
    out: &mut dyn Write,
) -> CliResult<CommandResult> {
    if global.json {
        return Err(CliError::InvalidArgument(
            "--json is not supported with --set yet".into(),
        ));
    }
    let list = args
        .set
        .as_deref()
        .ok_or_else(|| CliError::InvalidArgument("--set is required".into()))?;
    let kind = args
        .reference_kind
        .ok_or_else(|| CliError::InvalidArgument("--set needs --reference-kind".into()))?;
    let rows = score_list(list)?;
    let pooled = rows
        .iter()
        .fold(WordErrors::default(), |sum, r| sum + r.errors);
    let words: usize = rows.iter().map(|r| r.words).sum();
    for row in &rows {
        writeln!(
            out,
            "{}: {}",
            row.name,
            summary_line(kind, row.errors, row.words)
        )?;
    }
    let files = if rows.len() == 1 {
        ", 1 file,".to_owned()
    } else {
        format!(", {} files,", rows.len())
    };
    let line = summary_with_range("TOTAL WER", &files, kind, pooled, words);
    writeln!(out, "{line}")?;
    Ok(CommandResult::success(line))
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
    let reference_words = in_row(reference_file_words(&path), &path, row)?;
    let path = dir.join(scored);
    let hypothesis = in_row(read_words(&path), &path, row)?;
    Ok(Scored {
        name: scored.to_owned(),
        errors: count_word_errors(&reference_words, &hypothesis),
        words: reference_words.len(),
    })
}
