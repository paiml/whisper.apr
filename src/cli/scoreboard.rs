//! Scoreboard: total word error rate of a hypothesis against a reference (`score --reference`).
//!
//! The word rules are the same for every engine; see the `--reference` help text.

use std::fs;
use std::path::Path;

use clap::ValueEnum;

use super::args::{Args, ScoreArgs};
use super::commands::{parse_srt_entries, CliError, CliResult, CommandResult};
use super::parity::levenshtein_distance;

/// What the reference text is, stated in every report.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ReferenceKind {
    /// A person checked the text
    HumanChecked,
    /// An agent corrected the text and a person did not check every line
    AgentCorrected,
    /// The text is the script that was read aloud
    Script,
    /// Another speech engine produced the text
    OtherEngine,
}

/// Normalise text into words: lowercase, apostrophes removed, hyphens, dashes, slashes
/// and underscores split words, a '.' or ',' between two digits kept, other punctuation
/// separates words, numbers not converted.
#[must_use]
pub fn normalize_words(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Vec::new();
    let mut current = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c == '\'' || c == '\u{2019}' {
            continue;
        }
        let digit_number_sep = (c == '.' || c == ',') && digits_around(&chars, i);
        if c.is_alphanumeric() || digit_number_sep {
            current.extend(c.to_lowercase());
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// True when the characters on both sides of index `i` are ASCII digits
fn digits_around(chars: &[char], i: usize) -> bool {
    let before = i.checked_sub(1).and_then(|k| chars.get(k));
    before.is_some_and(char::is_ascii_digit) && chars.get(i + 1).is_some_and(char::is_ascii_digit)
}

/// Words of a reference or hypothesis file. For `.srt`, the cue text is taken
/// (cue numbers and timestamps are not text) and whole `[TAG]` words are removed.
#[must_use]
pub fn words_of(content: &str, is_srt: bool) -> Vec<String> {
    if !is_srt {
        return normalize_words(content);
    }
    let mut kept = String::new();
    for entry in parse_srt_entries(content) {
        for token in entry.text.split_whitespace() {
            if !(token.starts_with('[') && token.ends_with(']')) {
                kept.push_str(token);
                kept.push(' ');
            }
        }
    }
    normalize_words(&kept)
}

/// The one-line report: total word error rate, the reference kind and the error count
#[must_use]
pub fn summary_line(kind: ReferenceKind, errors: usize, reference_words: usize) -> String {
    let kind_name = kind
        .to_possible_value()
        .map_or_else(String::new, |v| v.get_name().to_owned());
    let wer = errors as f64 / reference_words as f64 * 100.0;
    format!("WER {wer:.1}% against {kind_name} text ({errors} errors in {reference_words} words)")
}

fn read_text(path: &Path) -> CliResult<String> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    Ok(fs::read_to_string(path)?)
}

fn is_srt(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"))
}

/// Entry point of `score` when `--reference` is given.
///
/// # Errors
/// Returns an error for `--json` (not supported yet), a missing file or an empty reference.
pub fn run_reference(args: &ScoreArgs, global: &Args) -> CliResult<CommandResult> {
    if global.json {
        return Err(CliError::InvalidArgument(
            "--json is not supported with --reference yet".into(),
        ));
    }
    let reference_path = args
        .reference
        .as_deref()
        .ok_or_else(|| CliError::InvalidArgument("--reference is required".into()))?;
    let kind = args
        .reference_kind
        .ok_or_else(|| CliError::InvalidArgument("--reference needs --reference-kind".into()))?;
    let reference = words_of(&read_text(reference_path)?, is_srt(reference_path));
    if reference.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "reference {} has no words after the word rules",
            reference_path.display()
        )));
    }
    let hypothesis = words_of(&read_text(&args.input)?, is_srt(&args.input));
    let errors = levenshtein_distance(&reference, &hypothesis);
    let line = summary_line(kind, errors, reference.len());
    println!("{line}");
    Ok(CommandResult::success(line))
}

#[cfg(test)]
mod tests;
