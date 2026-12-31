//! Term-specific error scoring for `score --reference --terms <list>`.

use std::collections::HashSet;
use std::path::Path;

use crate::cli::commands::{CliError, CliResult};

use super::normalize_words;

/// Errors counted over occurrences of listed terms in the reference text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TermErrors {
    /// Listed term occurrences found in the reference text
    pub occurrences: usize,
    /// Occurrences where at least one reference word was substituted or lost
    pub errors: usize,
}

impl TermErrors {
    /// Term error rate in percent, or `None` when no listed term appeared in the reference.
    #[must_use]
    pub fn error_rate_percent(&self) -> Option<f64> {
        (self.occurrences > 0).then(|| self.errors as f64 / self.occurrences as f64 * 100.0)
    }

    /// Human-readable suffix appended to the text summary line.
    #[must_use]
    pub fn format_suffix(&self) -> String {
        self.error_rate_percent().map_or_else(
            || "; terms not_measured (0 occurrences)".to_string(),
            |p| format!("; terms {p:.1}% ({}/{})", self.errors, self.occurrences),
        )
    }
}

/// Load a list of terms (one per non-blank, non-`#` line), normalized with the shared word rules.
///
/// # Errors
/// Returns an error if the file does not exist, cannot be read, or yields no terms.
pub fn load_terms(path: &Path) -> CliResult<Vec<Vec<String>>> {
    if !path.is_file() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let content = std::fs::read_to_string(path)?;
    let (mut seen, mut terms) = (HashSet::new(), Vec::new());
    for raw in content.lines().map(str::trim) {
        if raw.is_empty() || raw.starts_with('#') {
            continue;
        }
        let words = normalize_words(raw);
        if !words.is_empty() && seen.insert(words.clone()) {
            terms.push(words);
        }
    }
    if terms.is_empty() {
        return Err(CliError::InvalidArgument(format!(
            "terms file {} has no terms",
            path.display()
        )));
    }
    Ok(terms)
}

fn aligned_reference_matches<T: PartialEq>(reference: &[T], scored: &[T]) -> Vec<bool> {
    let (m, n) = (reference.len(), scored.len());
    let mut dp = vec![vec![(0usize, 0usize); n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().skip(1) {
        row[0] = (i, 0);
    }
    for (j, cell) in dp[0].iter_mut().enumerate().skip(1) {
        *cell = (j, 0);
    }
    for i in 1..=m {
        for j in 1..=n {
            let ne = usize::from(reference[i - 1] != scored[j - 1]);
            let d = (dp[i - 1][j - 1].0 + ne, dp[i - 1][j - 1].1 + ne);
            let del = (dp[i - 1][j].0 + 1, dp[i - 1][j].1);
            let ins = (dp[i][j - 1].0 + 1, dp[i][j - 1].1);
            dp[i][j] = d.min(del).min(ins);
        }
    }
    let (mut matched, mut i, mut j) = (vec![false; m], m, n);
    while i > 0 {
        if j > 0 && reference[i - 1] == scored[j - 1] && dp[i][j] == dp[i - 1][j - 1] {
            matched[i - 1] = true;
            (i, j) = (i - 1, j - 1);
        } else if dp[i][j] == (dp[i - 1][j].0 + 1, dp[i - 1][j].1) {
            i -= 1;
        } else if j > 0 && dp[i][j] == (dp[i][j - 1].0 + 1, dp[i][j - 1].1) {
            j -= 1;
        } else {
            (i, j) = (i - 1, j.saturating_sub(1));
        }
    }
    matched
}

/// Count occurrences and errors of `terms` within `reference` when aligned against `scored`.
#[must_use]
pub fn count_term_errors(r: &[String], s: &[String], terms: &[Vec<String>]) -> TermErrors {
    let matched = aligned_reference_matches(r, s);
    let mut out = TermErrors::default();
    for t in terms.iter().filter(|t| !t.is_empty() && t.len() <= r.len()) {
        for i in 0..=(r.len() - t.len()) {
            if r[i..i + t.len()] == t[..] {
                out.occurrences += 1;
                out.errors += usize::from(!matched[i..i + t.len()].iter().all(|&ok| ok));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_scoring_and_validation() {
        let r = normalize_words("We built whisper apr using trueno and aprender");
        let s = normalize_words("We built whisper app using trueno and blender");
        let t = [
            normalize_words("whisper apr"),
            normalize_words("trueno"),
            normalize_words("aprender"),
        ];
        assert_eq!(
            count_term_errors(&r, &r, &t),
            TermErrors {
                occurrences: 3,
                errors: 0
            }
        );
        let err = count_term_errors(&r, &s, &t);
        assert_eq!(
            err,
            TermErrors {
                occurrences: 3,
                errors: 2
            }
        );
        assert!((err.error_rate_percent().expect("rate") - 200.0 / 3.0).abs() < 1e-6);
        let hw = normalize_words("hello world");
        let none = count_term_errors(&hw, &hw, &t);
        assert_eq!(none.error_rate_percent(), None);
        assert!(none.format_suffix().contains("not_measured"));
        assert!(load_terms(Path::new("/nonexistent/whisper_apr_missing_terms.txt")).is_err());
        let tmp = std::env::temp_dir().join(format!("wapr_empty_terms_{}.txt", std::process::id()));
        std::fs::write(&tmp, "# comment\n\n").expect("write");
        assert!(load_terms(&tmp).is_err());
        let _ = std::fs::remove_file(&tmp);
    }
}
