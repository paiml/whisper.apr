//! Scoring many files in one run (`score --set`): one row per file, then a pooled total.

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
/// exactly two columns, a missing file or an empty reference. No row is skipped.
pub fn run_set(args: &ScoreArgs, global: &Args) -> CliResult<CommandResult> {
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
        println!(
            "{}: {}",
            row.name,
            summary_line(kind, row.errors, row.words)
        );
    }
    let files = if rows.len() == 1 {
        ", 1 file,".to_owned()
    } else {
        format!(", {} files,", rows.len())
    };
    let line = summary_with_range("TOTAL WER", &files, kind, pooled, words);
    println!("{line}");
    Ok(CommandResult::success(line))
}

/// Scores every row of the list, in order. Any error stops the run before a line is printed.
pub(super) fn score_list(list: &Path) -> CliResult<Vec<Scored>> {
    if !list.exists() {
        return Err(CliError::FileNotFound(list.display().to_string()));
    }
    let dir = list.parent().unwrap_or_else(|| Path::new(""));
    let mut rows = Vec::new();
    for (number, line) in std::fs::read_to_string(list)?.lines().enumerate() {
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
        rows.push(score_pair(dir, scored, reference)?);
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

/// Scores one scored file against its reference. Relative paths are taken from the list
/// folder; the row name is the scored path exactly as the list wrote it.
fn score_pair(dir: &Path, scored: &str, reference: &str) -> CliResult<Scored> {
    let reference_words = reference_file_words(&dir.join(reference))?;
    let hypothesis = read_words(&dir.join(scored))?;
    Ok(Scored {
        name: scored.to_owned(),
        errors: count_word_errors(&reference_words, &hypothesis),
        words: reference_words.len(),
    })
}
