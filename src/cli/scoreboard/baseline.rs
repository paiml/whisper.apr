//! Baseline regression gate for `score --baseline <report.json>`.

use std::path::Path;

use serde::Deserialize;

use crate::cli::commands::{CliError, CliResult};

use super::{kind_name, ReferenceKind};

#[derive(Deserialize)]
struct Range {
    high_percent: f64,
}
#[derive(Deserialize)]
struct Total {
    wer_percent: f64,
}
#[derive(Deserialize)]
struct RawBaseline {
    reference_kind: String,
    wer_percent: Option<f64>,
    total: Option<Total>,
    range_95: Option<Range>,
}

/// Whether a baseline JSON came from a single-file or set report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind {
    /// Single-file report (`score --reference --json`)
    File,
    /// Multi-file set report (`score --set --json`)
    Set,
}

/// Parsed baseline threshold from a `score --json` report.
#[derive(Debug, Clone, PartialEq)]
pub struct Baseline {
    /// Report kind (`File` or `Set`)
    pub kind: BaselineKind,
    /// Reference kind stated in the baseline report
    pub reference_kind: String,
    /// Point WER percent in the baseline report
    pub wer_percent: f64,
    /// Maximum allowed WER percent (`range_95.high_percent` if present, else `wer_percent`)
    pub limit_percent: f64,
}

fn bad(m: String) -> CliError {
    CliError::InvalidArgument(m)
}

/// Parse a baseline JSON report produced by `score --reference --json` or `score --set --json`.
///
/// # Errors
/// Returns an error if the file is missing, unreadable, invalid/ambiguous JSON, or has invalid WER.
pub fn load_baseline(path: &Path) -> CliResult<Baseline> {
    if !path.is_file() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let d = path.display();
    let raw = std::fs::read_to_string(path)?;
    let p: RawBaseline =
        serde_json::from_str(&raw).map_err(|e| bad(format!("invalid baseline JSON {d}: {e}")))?;
    let (kind, wer, limit) = match (p.wer_percent, p.total) {
        (Some(w), None) if p.range_95.is_none() => (BaselineKind::File, w, w),
        (Some(_), None) => return Err(bad(format!("file baseline {d} must not have range_95"))),
        (None, Some(t)) => {
            let lim = p.range_95.map_or(t.wer_percent, |r| r.high_percent);
            (BaselineKind::Set, t.wer_percent, lim)
        }
        (Some(_), Some(_)) => return Err(bad(format!("ambiguous baseline {d}"))),
        (None, None) => return Err(bad(format!("baseline {d} lacks WER field"))),
    };
    if !wer.is_finite() || wer < 0.0 || !limit.is_finite() || limit < 0.0 {
        return Err(bad(format!("baseline {d} has non-finite or negative WER")));
    }
    Ok(Baseline {
        kind,
        reference_kind: p.reference_kind,
        wer_percent: wer,
        limit_percent: limit,
    })
}

/// Verify `current_wer` does not regress beyond the baseline limit (matching report & ref kinds).
///
/// # Errors
/// Returns an error if baseline loading fails, kinds differ, `current_wer` is invalid, or regressed.
pub fn check_baseline(
    path: &Path,
    expected: BaselineKind,
    kind: ReferenceKind,
    current_wer: f64,
) -> CliResult<()> {
    if !current_wer.is_finite() || current_wer < 0.0 {
        return Err(bad(format!("current WER {current_wer} is invalid")));
    }
    let (d, base, want) = (path.display(), load_baseline(path)?, kind_name(kind));
    if base.kind != expected {
        return Err(bad(format!(
            "baseline {d}: {:?}, need {expected:?}",
            base.kind
        )));
    }
    if base.reference_kind != want {
        return Err(bad(format!(
            "baseline {d}: '{}', need '{want}'",
            base.reference_kind
        )));
    }
    if !matches!(
        current_wer.partial_cmp(&base.limit_percent),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    ) {
        let (lim, pt) = (base.limit_percent, base.wer_percent);
        return Err(bad(format!(
            "WER {current_wer:.2}% > limit {lim:.2}% (base {pt:.2}% {d})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_baseline, load_baseline, BaselineKind, Path, ReferenceKind};
    use BaselineKind::{File, Set};
    use ReferenceKind::{HumanChecked as HC, Script as S};

    fn tmp(tag: &str, body: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("wapr_b_{}_{tag}.json", std::process::id()));
        std::fs::write(&p, body).expect("write tmp");
        p
    }

    #[test]
    fn baseline_gates_file_and_set_reports_and_rejects_bad_inputs() {
        let fp = tmp("file", r#"{"reference_kind":"script","wer_percent":10.0}"#);
        assert!(check_baseline(&fp, File, S, 10.0).is_ok());
        assert!(check_baseline(&fp, File, S, 10.1).is_err());
        assert!(check_baseline(&fp, Set, S, 5.0).is_err());
        assert!(check_baseline(&fp, File, HC, 5.0).is_err());
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
            assert!(check_baseline(&fp, File, S, v).is_err());
        }
        let _ = std::fs::remove_file(&fp);

        let sp = tmp(
            "set",
            r#"{"reference_kind":"human-checked","total":{"wer_percent":8.0},"range_95":{"low_percent":6.5,"high_percent":9.5}}"#,
        );
        assert!(check_baseline(&sp, Set, HC, 9.5).is_ok());
        assert!(check_baseline(&sp, Set, HC, 9.6).is_err());
        assert!(check_baseline(&sp, File, HC, 5.0).is_err());
        let _ = std::fs::remove_file(&sp);

        assert!(load_baseline(Path::new("/nonexistent/wapr_missing_base.json")).is_err());
        for (t, b) in [
            ("empty", r#"{"reference_kind":"script"}"#),
            ("syn", "{bad"),
            ("neg", r#"{"reference_kind":"script","wer_percent":-1.0}"#),
            (
                "both",
                r#"{"reference_kind":"script","wer_percent":5.0,"total":{"wer_percent":5.0}}"#,
            ),
            (
                "frng",
                r#"{"reference_kind":"script","wer_percent":5.0,"range_95":{"high_percent":6.0}}"#,
            ),
        ] {
            let p = tmp(t, b);
            assert!(load_baseline(&p).is_err(), "expected err for {t}");
            let _ = std::fs::remove_file(&p);
        }
    }
}
