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

/// Strips a trailing `# ...` YAML comment outside single/double-quoted scalars.
fn strip_yaml_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let (mut in_single, mut in_double, mut escaped) = (false, false, false);
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' if in_double => escaped = true,
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'#' if !in_single
                && !in_double
                && (i == 0 || matches!(bytes[i - 1], b' ' | b'\t')) =>
            {
                return s[..i].trim();
            }
            _ => {}
        }
    }
    s.trim()
}

/// Strips leading YAML node properties (`&anchor`, `!tag`, `!!type`, `!<uri>`).
fn strip_yaml_node_properties(mut val: &str) -> &str {
    loop {
        val = val.trim_start();
        if val.starts_with('&') || val.starts_with('!') {
            match val.find([' ', '\t']) {
                Some(idx) => val = &val[idx..],
                None => return "",
            }
        } else {
            return val.trim();
        }
    }
}

fn is_empty_yaml_value(val: &str) -> bool {
    let v = strip_yaml_node_properties(val);
    if v.is_empty() || matches!(v, "~" | "null" | "Null" | "NULL" | "''" | "\"\"") {
        return true;
    }
    if let Some(inner) = v.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        return inner.trim().is_empty();
    }
    if let Some(inner) = v.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return inner.trim().is_empty();
    }
    false
}

fn is_block_scalar_indicator(val: &str) -> bool {
    let v = strip_yaml_node_properties(val);
    let Some(rest) = v.strip_prefix(['|', '>']) else {
        return false;
    };
    rest.bytes().all(|b| matches!(b, b'+' | b'-' | b'1'..=b'9'))
}

fn is_open_flow_collection(val: &str) -> bool {
    let v = strip_yaml_node_properties(val);
    (v.starts_with('[') && !v.ends_with(']')) || (v.starts_with('{') && !v.ends_with('}'))
}

fn is_blank_or_comment(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.is_empty() || trimmed.starts_with('#')
}

fn is_section_body_line(line: &str) -> bool {
    line.starts_with([' ', '\t'])
        || line == "-"
        || line.starts_with("- ")
        || line.starts_with("-\t")
}

fn strip_seq_marker(line: &str) -> &str {
    let t = line.trim();
    if t == "-" {
        ""
    } else if let Some(rest) = t.strip_prefix("- ").or_else(|| t.strip_prefix("-\t")) {
        rest
    } else {
        t
    }
}

fn line_has_non_empty_content(line: &str) -> bool {
    let stripped = strip_seq_marker(strip_yaml_comment(line));
    !is_empty_yaml_value(stripped)
}

fn collect_flow_collection<'a>(inline: &str, lines: impl Iterator<Item = &'a str>) -> String {
    let mut combined = String::from(strip_yaml_node_properties(inline));
    for l in lines.filter(|l| !is_blank_or_comment(l)) {
        let part = strip_yaml_comment(l);
        combined.push(' ');
        combined.push_str(part);
        if part.contains(']') || part.contains('}') {
            break;
        }
    }
    combined
}

fn has_non_empty_section(content: &str, section: &str) -> bool {
    let prefix = format!("{section}:");
    let mut lines = content.lines().map(|l| l.trim_end_matches('\r'));
    let Some(rest) = lines.find_map(|l| strip_section_header(l, &prefix)) else {
        return false;
    };
    let inline = strip_yaml_comment(rest);
    if is_open_flow_collection(inline) {
        return !is_empty_yaml_value(&collect_flow_collection(inline, lines));
    }
    if !is_empty_yaml_value(inline) && !is_block_scalar_indicator(inline) {
        return true;
    }
    lines
        .take_while(|l| is_blank_or_comment(l) || is_section_body_line(l))
        .any(|l| !is_blank_or_comment(l) && line_has_non_empty_content(l))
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
fn validator_accepts_valid_yaml_edge_cases() {
    let valid_cases = [
        (
            "standard.yaml",
            "metadata:\n  version: \"1.0.0\"\nequations:\n  eq1:\n    formula: \"x\"\nfalsification_tests:\n  - id: FALSIFY-001\n",
        ),
        (
            "col0-seq.yaml",
            "metadata:\n  version: \"1.0.0\"\nequations:\n  eq1:\n    formula: \"x\"\nfalsification_tests:\n- id: FALSIFY-001\n",
        ),
        (
            "quoted-hash.yaml",
            "metadata: \"#\"\nequations: |\n  x = 1\nfalsification_tests:\n- id: F-1\n",
        ),
        (
            "multiline-flow-nonempty.yaml",
            "metadata:\n  version: \"1.0.0\"\nequations: {\n  eq1: x\n}\nfalsification_tests: [\n  F-1\n]\n",
        ),
        (
            "crlf.yaml",
            "metadata:\r\n  version: \"1.0.0\"\r\nequations:\r\n  eq1: x\r\nfalsification_tests:\r\n  - id: F-1\r\n",
        ),
    ];
    for (name, yaml) in valid_cases {
        assert!(validate_contract_yaml(name, yaml).is_ok(), "{name}");
    }
}

#[test]
fn validator_rejects_missing_or_empty_sections_mutant_kill() {
    let base = "metadata:\n  version: \"1.0.0\"\nequations:\n  eq1:\n    formula: \"x\"\n";
    let invalid_cases = [
        ("empty.yaml", "".to_string()),
        (
            "no-meta.yaml",
            "equations:\n  eq1: x\nfalsification_tests:\n- id: F-1\n".to_string(),
        ),
        (
            "no-eq.yaml",
            "metadata:\n  v: 1\nfalsification_tests:\n- id: F-1\n".to_string(),
        ),
        (
            "empty-eq.yaml",
            "metadata:\n  v: 1\nequations:\nfalsification_tests:\n- id: F-1\n".to_string(),
        ),
        (
            "empty-list.yaml",
            format!("{base}falsification_tests: []\n"),
        ),
        (
            "spaced-list.yaml",
            format!("{base}falsification_tests: [ ]\n"),
        ),
        (
            "multiline-empty-list.yaml",
            format!("{base}falsification_tests: [\n]\n"),
        ),
        (
            "empty-map.yaml",
            format!("{base}falsification_tests: {{}}\n"),
        ),
        (
            "spaced-map.yaml",
            format!("{base}falsification_tests: {{ }}\n"),
        ),
        (
            "multiline-empty-map.yaml",
            format!("{base}falsification_tests: {{\n}}\n"),
        ),
        (
            "anchored-empty-list.yaml",
            format!("{base}falsification_tests: &a []\n"),
        ),
        (
            "tagged-empty-list.yaml",
            format!("{base}falsification_tests: !!seq []\n"),
        ),
        ("tilde-null.yaml", format!("{base}falsification_tests: ~\n")),
        (
            "null-lower.yaml",
            format!("{base}falsification_tests: null\n"),
        ),
        (
            "null-cap.yaml",
            format!("{base}falsification_tests: Null\n"),
        ),
        (
            "null-upper.yaml",
            format!("{base}falsification_tests: NULL\n"),
        ),
        (
            "empty-squote.yaml",
            format!("{base}falsification_tests: ''\n"),
        ),
        (
            "empty-dquote.yaml",
            format!("{base}falsification_tests: \"\"\n"),
        ),
        (
            "tab-comment.yaml",
            format!("{base}falsification_tests:\t# empty\n"),
        ),
        (
            "comment-only.yaml",
            format!("{base}falsification_tests:\n  # just a comment\n"),
        ),
        (
            "block-empty-map.yaml",
            format!("{base}falsification_tests:\n  {{}}\n"),
        ),
        (
            "block-empty-null.yaml",
            format!("{base}falsification_tests:\n  null\n"),
        ),
        ("bare-dash.yaml", format!("{base}falsification_tests:\n-\n")),
        (
            "dash-null.yaml",
            format!("{base}falsification_tests:\n- null\n"),
        ),
        (
            "dash-empty-map.yaml",
            format!("{base}falsification_tests:\n- {{}}\n"),
        ),
        (
            "empty-block-scalar.yaml",
            format!("{base}falsification_tests: |\n"),
        ),
        (
            "indented-header.yaml",
            format!("{base}  falsification_tests:\n    - id: F-1\n"),
        ),
        (
            "prefix-key.yaml",
            format!("{base}falsification_tests_extra:\n  - id: F-1\n"),
        ),
    ];
    for (name, yaml) in invalid_cases {
        assert!(validate_contract_yaml(name, &yaml).is_err(), "{name}");
    }
}

#[test]
fn validator_rejects_empty_contracts_dir_anti_vacuity() -> Result<(), String> {
    let empty_dir = tempfile::tempdir().map_err(|err| err.to_string())?;
    assert!(validate_contracts_dir(empty_dir.path(), 1).is_err());
    Ok(())
}
