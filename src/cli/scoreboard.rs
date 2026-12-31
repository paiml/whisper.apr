//! Scoreboard: total word error rate of a hypothesis against a reference (`score --reference`).
//!
//! The word rules are the same for every engine; see the `--reference` help text.

use std::path::Path;

use clap::ValueEnum;

use super::args::{Args, ScoreArgs};
use super::commands::{parse_srt_timestamp_line, CliError, CliResult, CommandResult};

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
/// optional number line, a timestamp line, then text lines, none of which holds "-->".
fn cue_text<'a, 'b>(block: &'a [&'b str]) -> Option<&'a [&'b str]> {
    let timed = match block.split_first() {
        Some((first, rest)) if first.bytes().all(|b| b.is_ascii_digit()) => rest,
        _ => block,
    };
    let (stamp, text) = timed.split_first()?;
    parse_srt_timestamp_line(stamp)?;
    let one_cue = !text.iter().any(|l| l.contains("-->"));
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

/// Word errors of one alignment, split by kind
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WordErrors {
    /// Reference words replaced by a different word in the scored text
    pub substituted: usize,
    /// Reference words missing from the scored text
    pub lost: usize,
    /// Scored words that are not in the reference
    pub invented: usize,
    /// Most lost words that are neighbours in the reference; not one more kind of error
    pub longest_lost_run: usize,
}

impl WordErrors {
    /// All word errors: substituted, lost and invented
    #[must_use]
    pub fn total(&self) -> usize {
        self.substituted + self.lost + self.invented
    }
}

impl std::ops::Add for WordErrors {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            substituted: self.substituted + other.substituted,
            lost: self.lost + other.lost,
            invented: self.invented + other.invented,
            longest_lost_run: self.longest_lost_run.max(other.longest_lost_run),
        }
    }
}

/// One cell of the edit table
#[derive(Debug, Clone, Copy, Default)]
struct Cell {
    errors: WordErrors,
    /// Lost words at the end of the alignment
    run: usize,
}

impl Cell {
    /// Fewer errors are better, then fewer substitutions
    fn key(self) -> (usize, usize) {
        (self.errors.total(), self.errors.substituted)
    }

    /// The better of two alignments; of two equally good ones, the longer runs of both
    fn better(self, other: Self) -> Self {
        match self.key().cmp(&other.key()) {
            std::cmp::Ordering::Less => self,
            std::cmp::Ordering::Greater => other,
            std::cmp::Ordering::Equal => {
                let mut both = self;
                both.run = self.run.max(other.run);
                both.errors.longest_lost_run = self
                    .errors
                    .longest_lost_run
                    .max(other.errors.longest_lost_run);
                both
            }
        }
    }
}

/// Counts the word errors of `scored` against `reference`. The alignment has the fewest
/// errors and, among those, the fewest substitutions (most words matched), so the split
/// does not depend on order: `lost - invented` always equals `reference.len() -
/// scored.len()`. The total equals the Levenshtein distance of the two word lists. The
/// longest lost run is the largest one among all alignments that are equally good.
#[must_use]
pub fn count_word_errors<T: PartialEq>(reference: &[T], scored: &[T]) -> WordErrors {
    let mut prev: Vec<Cell> = (0..=scored.len())
        .map(|invented| {
            let mut cell = Cell::default();
            cell.errors.invented = invented;
            cell
        })
        .collect();
    for (i, r) in reference.iter().enumerate() {
        let mut first = Cell {
            run: i + 1,
            ..Cell::default()
        };
        first.errors.lost = i + 1;
        first.errors.longest_lost_run = i + 1;
        let mut curr = vec![first];
        for (j, s) in scored.iter().enumerate() {
            curr.push(cheapest_cell(prev[j], prev[j + 1], curr[j], r == s));
        }
        prev = curr;
    }
    prev.last().copied().unwrap_or_default().errors
}

/// Best alignment ending at one cell of the edit table. `diagonal` ends one reference word
/// and one scored word earlier, `above` one reference word earlier (lost), `left` one scored
/// word earlier (invented). A pair of equal words costs nothing on the diagonal. Only a
/// lost word lengthens the run of lost words; every other step ends it.
fn cheapest_cell(diagonal: Cell, above: Cell, left: Cell, same: bool) -> Cell {
    let mut pair = Cell { run: 0, ..diagonal };
    if !same {
        pair.errors.substituted += 1;
    }
    let mut lost = Cell {
        run: above.run + 1,
        ..above
    };
    lost.errors.lost += 1;
    lost.errors.longest_lost_run = lost.errors.longest_lost_run.max(lost.run);
    let mut invented = Cell { run: 0, ..left };
    invented.errors.invented += 1;
    pair.better(lost).better(invented)
}

/// The one-line report: total word error rate, the reference kind and the error counts
#[must_use]
pub fn summary_line(kind: ReferenceKind, errors: WordErrors, reference_words: usize) -> String {
    summary_with_range("WER", "", kind, errors, reference_words, "")
}

/// Word error rate in percent
fn wer_percent(errors: usize, reference_words: usize) -> f64 {
    errors as f64 / reference_words as f64 * 100.0
}

/// The reference kind as it is written on the command line
fn kind_name(kind: ReferenceKind) -> String {
    kind.to_possible_value()
        .map_or_else(String::new, |v| v.get_name().to_owned())
}

/// The summary line with `label` before the rate and `range` (text such as " (95% ...)")
/// after it, and `run_in` after the longest lost run; both empty give the line of
/// `summary_line`.
fn summary_with_range(
    label: &str,
    range: &str,
    kind: ReferenceKind,
    errors: WordErrors,
    reference_words: usize,
    run_in: &str,
) -> String {
    let kind_name = kind_name(kind);
    let total = errors.total();
    let wer = wer_percent(total, reference_words);
    let WordErrors {
        substituted,
        lost,
        invented,
        longest_lost_run,
    } = errors;
    format!(
        "{label} {wer:.1}%{range} against {kind_name} text ({total} errors in {reference_words} \
         words: {substituted} substituted, {lost} lost, {invented} invented; \
         longest lost run {longest_lost_run}{run_in})"
    )
}

/// Words of a reference or hypothesis file; `.srt` by extension, anything else is plain text
fn read_words(path: &Path) -> CliResult<Vec<String>> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let content = crate::cli::fs_io::read_to_string(path)?;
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

/// Words of a reference file; an error when there are none
fn reference_file_words(path: &Path) -> CliResult<Vec<String>> {
    let words = read_words(path)?;
    if words.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "reference {} has no words after the word rules",
            path.display()
        )));
    }
    Ok(words)
}

/// Entry point of `score` when `--reference` is given.
///
/// # Errors
/// Returns an error for a missing file, an unreadable SRT cue or an empty reference.
pub fn run_reference(args: &ScoreArgs, global: &Args) -> CliResult<CommandResult> {
    let reference_path = args
        .reference
        .as_deref()
        .ok_or_else(|| CliError::InvalidArgument("--reference is required".into()))?;
    let kind = args
        .reference_kind
        .ok_or_else(|| CliError::InvalidArgument("--reference needs --reference-kind".into()))?;
    let reference = reference_file_words(reference_path)?;
    let input = args
        .input
        .as_deref()
        .ok_or_else(|| CliError::InvalidArgument("-f is required with --reference".into()))?;
    let hypothesis = read_words(input)?;
    let errors = count_word_errors(&reference, &hypothesis);
    let term_errors = args
        .terms
        .as_deref()
        .map(|p| load_terms(p).map(|t| count_term_errors(&reference, &hypothesis, &t)))
        .transpose()?;
    let line = if global.json {
        report::file_report(kind, errors, reference.len(), term_errors)?
    } else {
        let mut s = summary_line(kind, errors, reference.len());
        if let Some(te) = term_errors {
            s.push_str(&te.format_suffix());
        }
        s
    };
    println!("{line}");
    if let Some(base) = args.baseline.as_deref() {
        baseline::check_baseline(
            base,
            baseline::BaselineKind::File,
            kind,
            wer_percent(errors.total(), reference.len()),
        )?;
    }
    Ok(CommandResult::success(line))
}

mod baseline;
mod report;
mod set;
mod terms;
pub use baseline::{check_baseline, load_baseline, Baseline, BaselineKind};
pub use set::run_set;
pub use terms::{count_term_errors, load_terms, TermErrors};

#[cfg(test)]
mod tests;
