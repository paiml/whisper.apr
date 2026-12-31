//! Baseline regression gate for `score --baseline <report.json>`.

use std::path::Path;

use serde::Deserialize;

use crate::cli::commands::{CliError, CliResult};

use super::{kind_name, ReferenceKind};

#[derive(Deserialize)]
struct BaselineRange {
    high_percent: f64,
}

#[derive(Deserialize)]
struct BaselineTotal {
    wer_percent: f64,
}

#[derive(Deserialize)]
struct BaselineJson {
    reference_kind: String,
    wer_percent: Option<f64>,
    total: Option<BaselineTotal>,
    range_95: Option<BaselineRange>,
}

/// Parsed baseline threshold from a `score --json` report.
#[derive(Debug, Clone, PartialEq)]
pub struct Baseline {
    /// Reference kind stated in the baseline report
    pub reference_kind: String,
    /// Point WER percent in the baseline report
    pub wer_percent: f64,
    /// Maximum allowed WER percent (`range_95.high_percent` if present, else `wer_percent`)
    pub limit_percent: f64,
}

/// Parse a baseline JSON report produced by `score --reference --json` or `score --set --json`.
///
/// # Errors
/// Returns an error if the file is missing, unreadable, invalid JSON, or missing finite WER fields.
pub fn load_baseline(path: &Path) -> CliResult<Baseline> {
    if !path.is_file() {
        return Err(CliError::FileNotFound(path.display().to_string()));
    }
    let raw = std::fs::read_to_string(path)?;
    let parsed: BaselineJson = serde_json::from_str(&raw).map_err(|e| {
        CliError::InvalidArgument(format!("invalid baseline JSON {}: {e}", path.display()))
    })?;
    let wer = parsed
        .total
        .map(|t| t.wer_percent)
        .or(parsed.wer_percent)
        .ok_or_else(|| {
            CliError::InvalidArgument(format!(
                "baseline {} has no wer_percent or total.wer_percent",
                path.display()
            ))
        })?;
    let limit = parsed.range_95.map_or(wer, |r| r.high_percent);
    if !wer.is_finite() || wer < 0.0 || !limit.is_finite() || limit < 0.0 {
        return Err(CliError::InvalidArgument(format!(
            "baseline {} has non-finite or negative WER",
            path.display()
        )));
    }
    Ok(Baseline {
        reference_kind: parsed.reference_kind,
        wer_percent: wer,
        limit_percent: limit,
    })
}

/// Verify `current_wer` does not regress beyond the baseline limit (and reference kinds match).
///
/// # Errors
/// Returns an error if the baseline cannot be loaded, kinds differ, or `current_wer > limit`.
pub fn check_baseline(path: &Path, kind: ReferenceKind, current_wer: f64) -> CliResult<()> {
    let base = load_baseline(path)?;
    let want_kind = kind_name(kind);
    if base.reference_kind != want_kind {
        return Err(CliError::InvalidArgument(format!(
            "baseline {} has reference_kind '{}', expected '{want_kind}'",
            path.display(),
            base.reference_kind
        )));
    }
    if current_wer > base.limit_percent {
        return Err(CliError::InvalidArgument(format!(
            "WER {current_wer:.1}% regressed beyond baseline limit {:.1}% (baseline {:.1}% from {})",
            base.limit_percent,
            base.wer_percent,
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_tmp(name: &str, body: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("wapr_base_{}_{name}.json", std::process::id()));
        std::fs::write(&p, body).expect("write tmp");
        p
    }

    #[test]
    fn baseline_gates_file_and_set_reports_and_rejects_bad_inputs() {
        let file_p = write_tmp("file", r#"{"reference_kind":"script","wer_percent":10.0}"#);
        assert!(check_baseline(&file_p, ReferenceKind::Script, 10.0).is_ok());
        assert!(check_baseline(&file_p, ReferenceKind::Script, 10.1).is_err());
        assert!(check_baseline(&file_p, ReferenceKind::HumanChecked, 5.0).is_err());
        let _ = std::fs::remove_file(&file_p);

        let set_p = write_tmp(
            "set",
            r#"{"reference_kind":"human-checked","total":{"wer_percent":8.0},"range_95":{"low_percent":6.5,"high_percent":9.5}}"#,
        );
        assert!(check_baseline(&set_p, ReferenceKind::HumanChecked, 9.5).is_ok());
        assert!(check_baseline(&set_p, ReferenceKind::HumanChecked, 9.6).is_err());
        let _ = std::fs::remove_file(&set_p);

        assert!(load_baseline(Path::new("/nonexistent/wapr_missing_base.json")).is_err());
        let bad_p = write_tmp("bad", r#"{"reference_kind":"script"}"#);
        assert!(load_baseline(&bad_p).is_err());
        let _ = std::fs::remove_file(&bad_p);
    }
}
