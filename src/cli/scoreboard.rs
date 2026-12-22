//! Scoreboard: total word error rate of a hypothesis against a reference (`score --reference`).
//!
//! The word rules are the same for every engine; see the `--reference` help text.

use std::fs;
use std::path::Path;

use clap::ValueEnum;

use super::args::{Args, ScoreArgs};
use super::commands::{parse_srt_entries, CliError, CliResult, CommandResult};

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

/// Word errors of one alignment, split by kind
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WordErrors {
    /// Reference words replaced by a different word in the scored text
    pub substituted: usize,
    /// Reference words missing from the scored text
    pub lost: usize,
    /// Scored words that are not in the reference
    pub invented: usize,
}

impl WordErrors {
    /// All word errors: substituted, lost and invented
    #[must_use]
    pub fn total(&self) -> usize {
        self.substituted + self.lost + self.invented
    }
}

/// Counts the word errors of `scored` against `reference`. The alignment has the fewest
/// errors and, among those, the fewest substitutions (most words matched), so the split
/// does not depend on order: `lost - invented` always equals `reference.len() -
/// scored.len()`. The total equals the Levenshtein distance of the two word lists.
#[must_use]
pub fn count_word_errors<T: PartialEq>(reference: &[T], scored: &[T]) -> WordErrors {
    let mut prev: Vec<WordErrors> = (0..=scored.len())
        .map(|invented| WordErrors {
            invented,
            ..WordErrors::default()
        })
        .collect();
    for (i, r) in reference.iter().enumerate() {
        let mut curr = vec![WordErrors {
            lost: i + 1,
            ..WordErrors::default()
        }];
        for (j, s) in scored.iter().enumerate() {
            curr.push(cheapest_cell(prev[j], prev[j + 1], curr[j], r == s));
        }
        prev = curr;
    }
    prev.last().copied().unwrap_or_default()
}

/// Best alignment ending at one cell of the edit table. `diagonal` ends one reference word
/// and one scored word earlier, `above` one reference word earlier (lost), `left` one scored
/// word earlier (invented). A pair of equal words costs nothing on the diagonal.
fn cheapest_cell(
    diagonal: WordErrors,
    above: WordErrors,
    left: WordErrors,
    same: bool,
) -> WordErrors {
    let diagonal = if same {
        diagonal
    } else {
        WordErrors {
            substituted: diagonal.substituted + 1,
            ..diagonal
        }
    };
    let lost = WordErrors {
        lost: above.lost + 1,
        ..above
    };
    let invented = WordErrors {
        invented: left.invented + 1,
        ..left
    };
    [diagonal, lost, invented]
        .into_iter()
        .min_by_key(|e| (e.total(), e.substituted))
        .unwrap_or_default()
}

/// The one-line report: total word error rate, the reference kind and the error counts
#[must_use]
pub fn summary_line(kind: ReferenceKind, errors: WordErrors, reference_words: usize) -> String {
    let kind_name = kind
        .to_possible_value()
        .map_or_else(String::new, |v| v.get_name().to_owned());
    let total = errors.total();
    let wer = total as f64 / reference_words as f64 * 100.0;
    let WordErrors {
        substituted,
        lost,
        invented,
    } = errors;
    format!(
        "WER {wer:.1}% against {kind_name} text ({total} errors in {reference_words} words: \
         {substituted} substituted, {lost} lost, {invented} invented)"
    )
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
    let errors = count_word_errors(&reference, &hypothesis);
    let line = summary_line(kind, errors, reference.len());
    println!("{line}");
    Ok(CommandResult::success(line))
}

#[cfg(test)]
mod tests;
