//! Cue timing alignment and error metrics for SRT-to-SRT scoring (#182).

use crate::cli::commands::parse_srt_timestamp_line;

use super::normalize_words;

/// One parsed SRT cue with its start/end timestamps (seconds) and normalized words.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedCue {
    /// Cue start time in seconds
    pub start_secs: f64,
    /// Cue end time in seconds
    pub end_secs: f64,
    /// Normalized words in the cue (whole `[TAG]` tokens dropped)
    pub words: Vec<String>,
}

/// Summary of word-level timing errors (milliseconds) over matched words.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimingMetrics {
    /// Number of aligned matched words used to compute timing error
    pub matched_words: usize,
    /// Mean absolute timing error in milliseconds
    pub mean_abs_error_ms: f64,
    /// Median (50th percentile) absolute timing error in milliseconds
    pub median_abs_error_ms: f64,
    /// 95th percentile absolute timing error in milliseconds
    pub p95_abs_error_ms: f64,
    /// Maximum absolute timing error in milliseconds
    pub max_abs_error_ms: f64,
}

impl TimingMetrics {
    /// Computes summary timing metrics from a slice of per-word absolute errors in ms.
    ///
    /// Returns `None` when `errors_ms` is empty (timing cannot be measured with 0 matched words).
    #[must_use]
    pub fn from_errors_ms(errors_ms: &mut [f64]) -> Option<Self> {
        if errors_ms.is_empty() {
            return None;
        }
        errors_ms.sort_by(f64::total_cmp);
        let n = errors_ms.len();
        let mean_abs_error_ms = errors_ms.iter().sum::<f64>() / n as f64;
        let median_abs_error_ms = if n % 2 == 1 {
            errors_ms[n / 2]
        } else {
            (errors_ms[n / 2 - 1] + errors_ms[n / 2]) * 0.5
        };
        let p95_idx = (95 * n).div_ceil(100).saturating_sub(1).min(n - 1);
        Some(Self {
            matched_words: n,
            mean_abs_error_ms,
            median_abs_error_ms,
            p95_abs_error_ms: errors_ms[p95_idx],
            max_abs_error_ms: errors_ms[n - 1],
        })
    }

    /// Formats a human-readable suffix appended to `score` summary lines.
    #[must_use]
    pub fn format_suffix(&self) -> String {
        format!(
            "; timing MAE {:.0}ms (median {:.0}ms, p95 {:.0}ms, max {:.0}ms over {} matched words)",
            self.mean_abs_error_ms,
            self.median_abs_error_ms,
            self.p95_abs_error_ms,
            self.max_abs_error_ms,
            self.matched_words
        )
    }
}

/// Drops whole `[TAG]` tokens from cue text lines and returns normalized words.
fn cue_normalized_words(text: &[&str]) -> Vec<String> {
    let mut kept = String::new();
    for token in text.iter().flat_map(|l| l.split_whitespace()) {
        let is_tag = token.starts_with('[') && token.ends_with(']');
        if !is_tag {
            kept.push_str(token);
            kept.push(' ');
        }
    }
    normalize_words(&kept)
}

/// Parses a single trimmed non-empty SRT cue block.
fn parse_cue_block(block: &[&str]) -> Option<TimedCue> {
    let timed = match block.split_first() {
        Some((first, rest)) if !first.is_empty() && first.bytes().all(|b| b.is_ascii_digit()) => {
            rest
        }
        _ => block,
    };
    let (stamp, text) = timed.split_first()?;
    let (start_secs, end_secs) = parse_srt_timestamp_line(stamp)?;
    let valid_span = start_secs.is_finite()
        && end_secs.is_finite()
        && start_secs >= 0.0
        && end_secs >= start_secs;
    if !valid_span || text.iter().any(|l| l.contains("-->")) {
        return None;
    }
    Some(TimedCue {
        start_secs,
        end_secs,
        words: cue_normalized_words(text),
    })
}

/// Parses an SRT document into timed cues, dropping whole `[TAG]` tokens.
///
/// # Errors
/// Returns `Err(block)` with the 1-based index of the first cue block that cannot be parsed
/// or has invalid timestamps (`!finite`, `start < 0`, or `end < start`).
pub fn parse_srt_cues(content: &str) -> Result<Vec<TimedCue>, usize> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let lines: Vec<&str> = content.lines().map(str::trim).collect();
    let blocks = lines.split(|l| l.is_empty()).filter(|b| !b.is_empty());
    blocks
        .enumerate()
        .map(|(i, block)| parse_cue_block(block).ok_or(i + 1))
        .collect()
}

/// Flattens timed cues into `(word, midpoint_secs)` pairs using uniform word interpolation
/// within each cue's `[start_secs, end_secs]` span.
fn flatten_timed_words(cues: &[TimedCue]) -> Vec<(&str, f64)> {
    let mut out = Vec::new();
    for cue in cues {
        let k = cue.words.len();
        if k == 0 {
            continue;
        }
        let span = cue.end_secs - cue.start_secs;
        for (idx, word) in cue.words.iter().enumerate() {
            let mid = cue.start_secs + span * ((idx as f64 + 0.5) / k as f64);
            out.push((word.as_str(), mid));
        }
    }
    out
}

/// Backtrace step in the word alignment table.
#[derive(Clone, Copy)]
enum Step {
    Match,
    Sub,
    Lost,
    Invented,
}

/// Chooses the cheapest alignment step ending at one DP cell.
fn best_step(
    diag_cost: (usize, usize),
    up_cost: (usize, usize),
    left_cost: (usize, usize),
    same: bool,
) -> ((usize, usize), Step) {
    let mut best = if same {
        diag_cost
    } else {
        (diag_cost.0 + 1, diag_cost.1 + 1)
    };
    let mut step = if same { Step::Match } else { Step::Sub };
    let lost = (up_cost.0 + 1, up_cost.1);
    if lost < best {
        best = lost;
        step = Step::Lost;
    }
    let inv = (left_cost.0 + 1, left_cost.1);
    if inv < best {
        best = inv;
        step = Step::Invented;
    }
    (best, step)
}

/// Reconstructs per-matched-word absolute timing errors (ms) from the DP backtrace table.
fn backtrace_errors(steps: &[Step], r_words: &[(&str, f64)], h_words: &[(&str, f64)]) -> Vec<f64> {
    let cols = h_words.len() + 1;
    let mut errors_ms = Vec::new();
    let (mut i, mut j) = (r_words.len(), h_words.len());
    while i > 0 || j > 0 {
        match steps[i * cols + j] {
            Step::Match => {
                errors_ms.push((r_words[i - 1].1 - h_words[j - 1].1).abs() * 1000.0);
                i -= 1;
                j -= 1;
            }
            Step::Sub => {
                i -= 1;
                j -= 1;
            }
            Step::Lost => i -= 1,
            Step::Invented => j -= 1,
        }
    }
    errors_ms.reverse();
    errors_ms
}

/// Computes per-matched-word absolute timing errors (ms) between reference and hypothesis cues.
///
/// Aligns normalized words with the same `(total_errors, substituted)` objective as
/// `count_word_errors` and records `|ref_mid - hyp_mid| * 1000.0` for every matched word pair.
#[must_use]
pub fn matched_word_timing_errors_ms(reference: &[TimedCue], hypothesis: &[TimedCue]) -> Vec<f64> {
    let r_words = flatten_timed_words(reference);
    let h_words = flatten_timed_words(hypothesis);
    let (m, n) = (r_words.len(), h_words.len());
    if m == 0 || n == 0 {
        return Vec::new();
    }

    let cols = n + 1;
    let mut steps = vec![Step::Invented; (m + 1) * cols];
    let mut prev: Vec<(usize, usize)> = (0..=n).map(|j| (j, 0)).collect();
    for i in 1..=m {
        let mut curr = vec![(i, 0); cols];
        steps[i * cols] = Step::Lost;
        for j in 1..=n {
            let same = r_words[i - 1].0 == h_words[j - 1].0;
            let (cost, step) = best_step(prev[j - 1], prev[j], curr[j - 1], same);
            curr[j] = cost;
            steps[i * cols + j] = step;
        }
        prev = curr;
    }
    backtrace_errors(&steps, &r_words, &h_words)
}

/// Computes aggregate timing metrics between reference and hypothesis SRT cues.
///
/// Returns `None` when no words match between reference and hypothesis.
#[must_use]
pub fn compute_timing_metrics(
    reference: &[TimedCue],
    hypothesis: &[TimedCue],
) -> Option<TimingMetrics> {
    let mut errors = matched_word_timing_errors_ms(reference, hypothesis);
    TimingMetrics::from_errors_ms(&mut errors)
}
