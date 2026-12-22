//! Scoreboard: total word error rate of a hypothesis against a reference (`score --reference`).
//!
//! The word rules are the same for every engine; see the `--reference` help text.

use std::fs;
use std::path::Path;

use clap::ValueEnum;

use super::args::{Args, ScoreArgs};
use super::commands::{parse_srt_timestamp_line, CliError, CliResult, CommandResult};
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

/// Text lines of one trimmed cue block, or `None` when the block cannot be read: an
/// optional number line, a timestamp line, then text holding no further timestamp line.
fn cue_text<'a, 'b>(block: &'a [&'b str]) -> Option<&'a [&'b str]> {
    let timed = match block.split_first() {
        Some((first, rest)) if first.bytes().all(|b| b.is_ascii_digit()) => rest,
        _ => block,
    };
    let (stamp, text) = timed.split_first()?;
    parse_srt_timestamp_line(stamp)?;
    let one_cue = text.iter().all(|l| parse_srt_timestamp_line(l).is_none());
    one_cue.then_some(text)
}

/// The text of every cue of an SRT file without whole `[TAG]` words.
/// `Err` holds the number, counted from 1, of the first block that cannot be read.
fn srt_text(content: &str) -> Result<String, usize> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let lines: Vec<&str> = content.lines().map(str::trim).collect();
    let blocks = lines.split(|l| l.is_empty()).filter(|b| !b.is_empty());
    let mut kept = String::new();
    for (i, block) in blocks.enumerate() {
        let text = cue_text(block).ok_or(i + 1)?;
        for token in text.iter().flat_map(|l| l.split_whitespace()) {
            if !(token.starts_with('[') && token.ends_with(']')) {
                kept.push_str(token);
                kept.push(' ');
            }
        }
    }
    Ok(kept)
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

/// Words of a reference or hypothesis file; `.srt` by extension, anything else is plain text
fn read_words(path: &Path) -> CliResult<Vec<String>> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let content = fs::read_to_string(path)?;
    let is_srt = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"));
    if !is_srt {
        return Ok(normalize_words(&content));
    }
    let text = srt_text(&content).map_err(|block| {
        CliError::InvalidArgument(format!(
            "{}: cannot read SRT cue block {block}",
            path.display()
        ))
    })?;
    Ok(normalize_words(&text))
}

/// Entry point of `score` when `--reference` is given.
///
/// # Errors
/// Returns an error for `--json` (not supported yet), a missing file, an unreadable SRT cue
/// or an empty reference.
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
    let reference = read_words(reference_path)?;
    if reference.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "reference {} has no words after the word rules",
            reference_path.display()
        )));
    }
    let hypothesis = read_words(&args.input)?;
    let errors = levenshtein_distance(&reference, &hypothesis);
    let line = summary_line(kind, errors, reference.len());
    println!("{line}");
    Ok(CommandResult::success(line))
}

#[cfg(test)]
mod tests;
