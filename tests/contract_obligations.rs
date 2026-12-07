//! Contract corpus integrity and falsification smoke tests.
//!
//! Verifies `contracts/` anti-vacuity (>= 14 YAML files), required non-empty
//! sections (`metadata`, `equations`, `falsification_tests`), and mutant-kill
//! rejection of missing/empty sections.

use std::fs;
use std::path::{Path, PathBuf};

const MIN_CONTRACT_COUNT: usize = 14;
const REQUIRED_SECTIONS: [&str; 3] = ["metadata", "equations", "falsification_tests"];

fn strip_section_header<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(prefix)?;
    (rest.is_empty() || rest.starts_with([' ', '\t'])).then_some(rest)
}

fn is_inline_non_empty(rest: &str) -> bool {
    let inline = rest.split('#').next().map_or("", str::trim);
    !inline.is_empty() && inline != "{}" && inline != "[]"
}

fn is_content_line(line: &str) -> bool {
    let trimmed = line.trim();
    !trimmed.is_empty() && !trimmed.starts_with('#')
}

fn has_non_empty_section(content: &str, section: &str) -> bool {
    let prefix = format!("{section}:");
    let mut lines = content.lines().map(|l| l.trim_end_matches('\r'));
    let Some(rest) = lines.find_map(|l| strip_section_header(l, &prefix)) else {
        return false;
    };
    is_inline_non_empty(rest)
        || lines
            .take_while(|l| !is_content_line(l) || l.starts_with([' ', '\t']))
            .any(|l| is_content_line(l) && l.starts_with([' ', '\t']))
}

fn validate_contract_yaml(name: &str, content: &str) -> Result<(), String> {
    REQUIRED_SECTIONS
        .into_iter()
        .find(|s| !has_non_empty_section(content, s))
        .map_or(Ok(()), |section| {
            Err(format!("{name}: missing or empty section `{section}:`"))
        })
}

fn collect_yaml_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        fs::read_dir(dir).map_err(|err| format!("failed to read {}: {err}", dir.display()))?;
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("yaml"))
        .collect();
    files.sort();
    Ok(files)
}

fn validate_contracts_dir(dir: &Path, min_count: usize) -> Result<usize, String> {
    let yaml_files = collect_yaml_files(dir)?;
    if yaml_files.len() < min_count {
        return Err(format!(
            "anti-vacuity: found {} YAML files in {}, expected >= {min_count}",
            yaml_files.len(),
            dir.display()
        ));
    }
    yaml_files.iter().try_for_each(|path| {
        let content = fs::read_to_string(path)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?");
        validate_contract_yaml(name, &content)
    })?;
    Ok(yaml_files.len())
}

#[test]
fn contracts_corpus_satisfies_required_sections_and_anti_vacuity() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("contracts");
    let count = validate_contracts_dir(&dir, MIN_CONTRACT_COUNT)?;
    assert!(count >= MIN_CONTRACT_COUNT);
    Ok(())
}

#[test]
fn validator_rejects_missing_or_empty_sections_mutant_kill() {
    let valid = "metadata:\n  version: \"1.0.0\"\nequations:\n  eq1:\n    formula: \"x\"\nfalsification_tests:\n  - id: FALSIFY-001\n";
    assert!(validate_contract_yaml("valid.yaml", valid).is_ok());

    let cases = [
        ("empty.yaml", ""),
        ("no-meta.yaml", "equations:\n  eq1:\n    formula: \"x\"\nfalsification_tests:\n  - id: FALSIFY-001\n"),
        ("no-eq.yaml", "metadata:\n  version: \"1.0.0\"\nfalsification_tests:\n  - id: FALSIFY-001\n"),
        ("empty-eq.yaml", "metadata:\n  version: \"1.0.0\"\nequations:\nfalsification_tests:\n  - id: FALSIFY-001\n"),
        ("empty-falsify.yaml", "metadata:\n  version: \"1.0.0\"\nequations:\n  eq1:\n    formula: \"x\"\nfalsification_tests: []\n"),
    ];
    for (name, yaml) in cases {
        assert!(validate_contract_yaml(name, yaml).is_err(), "{name}");
    }
}

#[test]
fn validator_rejects_empty_contracts_dir_anti_vacuity() -> Result<(), String> {
    let empty_dir = tempfile::tempdir().map_err(|err| err.to_string())?;
    assert!(validate_contracts_dir(empty_dir.path(), 1).is_err());
    Ok(())
}
