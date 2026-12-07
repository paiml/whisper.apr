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

fn collect_flow_collection<'a>(
    inline: &str,
    lines: impl Iterator<Item = &'a str>,
) -> Option<String> {
    let opener = strip_yaml_node_properties(inline);
    let closer = if opener.starts_with('[') { ']' } else { '}' };
    let mut combined = String::from(opener);
    for l in lines.filter(|l| !is_blank_or_comment(l)) {
        let part = strip_yaml_comment(l);
        if !l.starts_with([' ', '\t']) && !part.starts_with(closer) {
            return None;
        }
        combined.push(' ');
        combined.push_str(part);
        if part.ends_with(closer) {
            return Some(combined);
        }
    }
    None
}

fn has_non_empty_section(content: &str, section: &str) -> bool {
    let prefix = format!("{section}:");
    let mut lines = content.lines().map(|l| l.trim_end_matches('\r'));
    let Some(rest) = lines.find_map(|l| strip_section_header(l, &prefix)) else {
        return false;
    };
    let inline = strip_yaml_comment(rest);
    if is_open_flow_collection(inline) {
        return collect_flow_collection(inline, lines).is_some_and(|c| !is_empty_yaml_value(&c));
    }
    if is_block_scalar_indicator(inline) {
        return lines
            .take_while(|l| l.trim().is_empty() || l.starts_with([' ', '\t']))
            .any(|l| !l.trim().is_empty());
    }
    if !is_empty_yaml_value(inline) {
        return true;
    }
    let mut body = lines.take_while(|l| is_blank_or_comment(l) || is_section_body_line(l));
    let Some(first) = body.find(|l| !is_blank_or_comment(l)) else {
        return false;
    };
    let first_val = strip_yaml_comment(first);
    if is_open_flow_collection(first_val) {
        return collect_flow_collection(first_val, body).is_some_and(|c| !is_empty_yaml_value(&c));
    }
    if is_block_scalar_indicator(first_val) {
        return body.any(|l| !l.trim().is_empty());
    }
    line_has_non_empty_content(first)
        || body.any(|l| !is_blank_or_comment(l) && line_has_non_empty_content(l))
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
            "block-scalar-hash.yaml",
            "metadata:\n  version: \"1.0.0\"\nequations: |\n  # literal hash inside block scalar\nfalsification_tests:\n- id: F-1\n",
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
            "unclosed-flow-list.yaml",
            format!("{base}falsification_tests: [\n"),
        ),
        (
            "unclosed-flow-bleed.yaml",
            "metadata:\n  v: 1\nequations: [\nfalsification_tests: [F-1]\n".to_string(),
        ),
        (
            "block-empty-scalar-indicator.yaml",
            format!("{base}falsification_tests:\n  |\n"),
        ),
        (
            "block-multiline-empty-list.yaml",
            format!("{base}falsification_tests:\n  [\n  ]\n"),
        ),
        (
            "block-multiline-empty-map.yaml",
            format!("{base}falsification_tests:\n  {{\n  }}\n"),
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

#[cfg(unix)]
#[test]
fn make_contracts_target_enforces_zero_files_missing_pv_and_success() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let orig_path = std::env::var("PATH").unwrap_or_default();
    let find_tool = |name: &str| {
        std::env::split_paths(&orig_path)
            .map(|d| d.join(name))
            .find(|p| p.is_file())
            .unwrap_or_else(|| panic!("`{name}` in PATH"))
    };
    let make_bin = find_tool("make");
    let makefile = Path::new(env!("CARGO_MANIFEST_DIR")).join("Makefile");
    let tmp = tempfile::tempdir().expect("tempdir");

    let tool_dir = tmp.path().join("sys-tools");
    fs::create_dir(&tool_dir).unwrap();
    for tool in ["sh", "bash", "grep"] {
        symlink(find_tool(tool), tool_dir.join(tool)).unwrap();
    }
    let sys_path = tool_dir.to_string_lossy().into_owned();

    let write_stub = |dir: &Path, body: &str| {
        fs::create_dir(dir).unwrap();
        let pv = dir.join("pv");
        fs::write(&pv, body).unwrap();
        fs::set_permissions(&pv, fs::Permissions::from_mode(0o755)).unwrap();
    };
    let run = |path_env: &str| {
        std::process::Command::new(&make_bin)
            .arg("-f")
            .arg(&makefile)
            .arg("contracts")
            .current_dir(tmp.path())
            .env("PATH", path_env)
            .output()
            .expect("spawn make")
    };

    // 1. Zero contract YAML files -> anti-vacuity failure
    let empty_out = run(&sys_path);
    assert!(!empty_out.status.success());
    assert!(String::from_utf8_lossy(&empty_out.stderr).contains("No contract YAML files"));

    // 2. Contract YAML present, pv missing -> missing-pv failure
    fs::create_dir(tmp.path().join("contracts")).unwrap();
    fs::write(tmp.path().join("contracts/sample.yaml"), "metadata: {}\n").unwrap();
    let no_pv = run(&sys_path);
    assert!(!no_pv.status.success());
    assert!(String::from_utf8_lossy(&no_pv.stderr).contains("pv CLI not found"));

    // 3. Pipe Viewer pv(1) stub -> identity guard failure
    let pipe_dir = tmp.path().join("bin-pipe");
    write_stub(
        &pipe_dir,
        "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'pv 1.6.6 - Andrew Wood'; fi\nexit 0\n",
    );
    let pipe_out = run(&format!("{}:{sys_path}", pipe_dir.display()));
    assert!(!pipe_out.status.success());
    assert!(String::from_utf8_lossy(&pipe_out.stderr).contains("provable-contracts-cli"));

    // 4. pv lint fails -> propagates failure
    let lint_fail = tmp.path().join("bin-lint-fail");
    write_stub(
        &lint_fail,
        "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'pv 0.76.0 (provable-contracts)'; exit 0; fi\nif [ \"$1\" = lint ]; then echo 'STUB_LINT_ERR' >&2; exit 1; fi\nexit 0\n",
    );
    let lf_out = run(&format!("{}:{sys_path}", lint_fail.display()));
    assert!(!lf_out.status.success());
    assert!(String::from_utf8_lossy(&lf_out.stderr).contains("STUB_LINT_ERR"));

    // 5. pv obligations fails -> propagates failure
    let ob_fail = tmp.path().join("bin-ob-fail");
    write_stub(
        &ob_fail,
        "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'pv 0.76.0 (provable-contracts)'; exit 0; fi\nif [ \"$1\" = obligations ]; then echo 'STUB_OB_ERR' >&2; exit 1; fi\nexit 0\n",
    );
    let of_out = run(&format!("{}:{sys_path}", ob_fail.display()));
    assert!(!of_out.status.success());
    assert!(String::from_utf8_lossy(&of_out.stderr).contains("STUB_OB_ERR"));

    // 6. Success path: logs both exact invocations (`lint contracts` and `obligations .`)
    let log = tmp.path().join("pv-calls.log");
    let ok_dir = tmp.path().join("bin-ok");
    write_stub(
        &ok_dir,
        &format!(
            "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'pv 0.76.0 (provable-contracts)'; exit 0; fi\nprintf '%s\\n' \"$*\" >> '{}'\nexit 0\n",
            log.display()
        ),
    );
    let ok = run(&format!("{}:{sys_path}", ok_dir.display()));
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert_eq!(
        fs::read_to_string(&log).unwrap().trim(),
        "lint contracts\nobligations ."
    );
}
