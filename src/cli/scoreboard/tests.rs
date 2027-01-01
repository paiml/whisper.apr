use super::set::{self, pooled_range, Scored};
use super::transcribe::ClipTranscriber;
use super::*;
use crate::cli::commands::{CliResult, CommandResult};
use crate::cli::parity::levenshtein_distance;
use crate::cli::{run, Args, CliError, Command};
use clap::Parser;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const FIRST: &str = "The quick brown fox jumps over the lazy dog.";
const SECOND: &str = "Nobody expected the speech recognizer to finish early.";
const REF: &str = "The quick brown fox jumps over the lazy dog. Nobody expected the speech recognizer to finish early.";

fn errors(reference: &str, hypothesis: &str) -> usize {
    levenshtein_distance(&normalize_words(reference), &normalize_words(hypothesis))
}

fn temp_file(name: &str, content: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scoreboard-test-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join(name);
    fs::write(&path, content).expect("write");
    path
}

fn parse(argv: &[&str]) -> Result<Args, clap::Error> {
    Args::try_parse_from(argv)
}

#[test]
fn identical_text_has_no_errors() {
    assert_eq!(errors(REF, REF), 0);
}

#[test]
fn deleted_sentence_is_all_errors() {
    assert_eq!(errors(REF, SECOND), normalize_words(FIRST).len());
}

#[test]
fn added_sentence_is_all_errors() {
    let hyp = format!("{REF} Extra words appear here now.");
    assert_eq!(errors(REF, &hyp), 5);
}

#[test]
fn misspelt_word_is_one_error() {
    assert_eq!(errors("the quick brown fox", "the quik brown fox"), 1);
}

#[test]
fn empty_hypothesis_is_one_hundred_percent() {
    let words = normalize_words(REF).len();
    assert_eq!(errors(REF, ""), words);
    assert_eq!(
        summary_line(ReferenceKind::Script, errs(0, words, 0), words),
        format!("WER 100.0% against script text ({words} errors in {words} words: 0 substituted, {words} lost, 0 invented; longest lost run {words})")
    );
}

#[test]
fn summary_line_states_kind_rate_and_counts() {
    assert_eq!(
        summary_line(ReferenceKind::AgentCorrected, errs(1, 1, 0), 30),
        "WER 6.7% against agent-corrected text (2 errors in 30 words: 1 substituted, 1 lost, 0 invented; longest lost run 1)"
    );
}

fn errs(substituted: usize, lost: usize, invented: usize) -> WordErrors {
    WordErrors {
        substituted,
        lost,
        invented,
        // In the cases that use this helper the lost words are neighbours
        longest_lost_run: lost,
    }
}

fn split(reference: &str, scored: &str) -> WordErrors {
    count_word_errors(&normalize_words(reference), &normalize_words(scored))
}

#[test]
#[rustfmt::skip] // one case per line
fn errors_are_split_by_kind() {
    let added = format!("{REF} Extra words appear here now.");
    let (first, all) = (normalize_words(FIRST).len(), normalize_words(REF).len());
    let cases = [
        ("deleted sentence is only lost words", REF, SECOND, errs(0, first, 0)),
        ("added sentence is only invented words", REF, added.as_str(), errs(0, 0, 5)),
        ("misspelt word is one substitution", "the quick brown fox", "the quik brown fox", errs(1, 0, 0)),
        ("swap, forward", "alpha beta gamma delta", "alpha beta xray", errs(1, 1, 0)),
        ("swap, backward", "alpha beta xray", "alpha beta gamma delta", errs(1, 0, 1)),
        ("empty scored text is all lost", REF, "", errs(0, all, 0)),
        // Two substitutions and one lost plus one invented both cost 2; the second has no substitution
        ("tie prefers fewer substitutions", "a b", "b a", errs(0, 1, 1)),
    ];
    for (name, reference, scored, expected) in cases {
        assert_eq!(split(reference, scored), expected, "{name}");
    }
}

#[test]
fn total_equals_levenshtein_and_split_keeps_word_counts() {
    let pairs = [
        ("a b c", "a x c"),
        ("a b", "b a"),
        ("alpha beta gamma", "alpha gamma"),
        ("kitten sat", "sitting sat on"),
        ("x y z", "p q r s"),
        ("a a b", "b a a"),
        ("one two", ""),
        ("", "three four"),
    ];
    for (reference, scored) in pairs {
        let (r, s) = (normalize_words(reference), normalize_words(scored));
        let errors = count_word_errors(&r, &s);
        assert_eq!(
            errors.total(),
            levenshtein_distance(&r, &s),
            "{reference:?} vs {scored:?}"
        );
        let lost_minus_invented = errors.lost as isize - errors.invented as isize;
        assert_eq!(lost_minus_invented, r.len() as isize - s.len() as isize);
    }
}

#[test]
fn summary_line_with_split_is_printed_to_the_user() {
    let errors = split("one two three", "one four");
    assert_eq!(
        summary_line(ReferenceKind::HumanChecked, errors, 3),
        "WER 66.7% against human-checked text (2 errors in 3 words: 1 substituted, 1 lost, 0 invented; longest lost run 1)"
    );
}

#[test]
fn longest_lost_run_counts_lost_words_that_are_neighbours() {
    let cases = [
        ("deleted sentence", REF, SECOND, 9),
        ("added sentence", FIRST, REF, 0),
        (
            "lost words apart",
            "one two three four five",
            "one three five",
            1,
        ),
        ("a substitution ends a run", "a b c d e", "a x e", 2),
        ("tied alignments give the longest run", "a x a y", "a", 3),
        ("tied alignments, the other way round", "y a x a", "a", 3),
    ];
    for (name, reference, scored, run) in cases {
        let line = summary_line(ReferenceKind::Script, split(reference, scored), 20);
        assert!(
            line.ends_with(&format!("; longest lost run {run})")),
            "{name}: {line}"
        );
    }
}

#[test]
fn set_total_names_the_first_file_with_the_longest_lost_run() {
    let dir = set_dir("lost-run");
    write_file(&dir, "a.txt", "one two three four");
    write_file(&dir, "a-hyp.txt", "one four");
    write_file(&dir, "b.txt", "red blue green gold pink");
    write_file(&dir, "b-hyp.txt", "red pink");
    let list = "a-hyp.txt\ta.txt\nb-hyp.txt\tb.txt\n./b-hyp.txt\tb.txt\n";
    let total = run_set_list(&dir, list).expect("run").message;
    assert!(
        total.ends_with("; longest lost run 3 in b-hyp.txt)"),
        "{total}"
    );
    let whole = run_set_list(&dir, "a.txt\ta.txt\n").expect("run").message;
    assert!(whole.ends_with("; longest lost run 0)"), "{whole}");
}

#[test]
fn word_rules() {
    let cases: &[(&str, &[&str])] = &[
        ("Don't stop", &["dont", "stop"]),
        ("don\u{2019}t", &["dont"]),
        ("state-of-the-art", &["state", "of", "the", "art"]),
        ("AC/DC", &["ac", "dc"]),
        ("snake_case_name", &["snake", "case", "name"]),
        ("a \u{2013} b \u{2014} c", &["a", "b", "c"]),
        (
            "pi is 3.5 and 1,000 items",
            &["pi", "is", "3.5", "and", "1,000", "items"],
        ),
        ("end.Next", &["end", "next"]),
        ("version 2.x", &["version", "2", "x"]),
        ("Costs $5, then 7%.", &["costs", "5", "then", "7"]),
        ("twenty 20 stays", &["twenty", "20", "stays"]),
        (
            "caf\u{e9} \u{dc}n\u{ef}code",
            &["caf\u{e9}", "\u{fc}n\u{ef}code"],
        ),
        ("", &[]),
        ("(...)", &[]),
    ];
    for (input, expected) in cases {
        assert_eq!(normalize_words(input), *expected, "input {input:?}");
    }
}

#[test]
fn missing_kind_is_refused_by_clap() {
    assert!(parse(&[
        "whisper-apr",
        "score",
        "-f",
        "a.srt",
        "--reference",
        "r.txt"
    ])
    .is_err_and(|e| e.to_string().contains("--reference-kind")));
    assert!(parse(&[
        "whisper-apr",
        "score",
        "-f",
        "a.srt",
        "--reference",
        "r.txt",
        "--reference-kind",
        "nope"
    ])
    .is_err_and(|e| e.to_string().contains("--reference-kind")));
}

#[test]
fn empty_reference_is_an_error() {
    let ref_path = temp_file("empty-ref.txt", "  ...  \n");
    let hyp_path = temp_file("empty-ref-hyp.txt", "hello there");
    let args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        hyp_path.to_str().expect("utf8"),
        "--reference",
        ref_path.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    assert!(matches!(run(args), Err(CliError::InvalidArgument(_))));
}

#[test]
fn missing_file_is_file_not_found() {
    let args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        "/nonexistent/hyp.srt",
        "--reference",
        "/nonexistent/ref.txt",
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    assert!(matches!(run(args), Err(CliError::FileNotFound(_))));
}

#[test]
fn json_with_reference_gives_every_field() {
    let hyp = temp_file("json-hyp.txt", SECOND);
    let reference = temp_file("json-ref.txt", REF);
    let args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "-f",
        hyp.to_str().expect("utf8"),
        "--reference",
        reference.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    let mut report = json(&run(args).expect("run").message);
    let rules = report["word_rules"].take();
    assert!(rules.as_str().is_some_and(|r| r.starts_with("lowercase")));
    let rate = report["wer_percent"].take().as_f64().expect("rate");
    assert!((rate - 900.0 / 17.0).abs() < 1e-9, "{rate}");
    let expected = serde_json::json!({
        "reference_kind": "script", "word_rules": null, "wer_percent": null,
        "words": 17, "substituted": 0, "lost": 9, "invented": 0, "longest_lost_run": 9
    });
    assert_eq!(report, expected);
}

fn json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).expect("json")
}

#[test]
fn json_of_a_set_has_rows_total_and_range() {
    let dir = set_dir("json-rows");
    write_file(&dir, "a.txt", "one two three four");
    write_file(&dir, "a \"q\".txt", "one four");
    write_file(&dir, "b.txt", "red blue green gold");
    let mut args = list_args(&dir, "a \"q\".txt\ta.txt\nb.txt\tb.txt\n");
    args.json = true;
    let Command::Score(score) = &args.command else {
        panic!("not the score command");
    };
    let mut out = Vec::new();
    set::run_set_to(score, &args, &mut out).expect("run");
    let report = json(&String::from_utf8(out).expect("utf8"));
    assert_eq!(
        report["rows"][0],
        serde_json::json!({
            "file": "a \"q\".txt", "words": 4, "substituted": 0, "lost": 2,
            "invented": 0, "wer_percent": 50.0, "longest_lost_run": 2
        })
    );
    assert_eq!(report["rows"][1]["file"], "b.txt");
    assert_eq!(
        report["total"],
        serde_json::json!({
            "words": 8, "substituted": 0, "lost": 2, "invented": 0, "wer_percent": 25.0,
            "longest_lost_run": 2, "longest_lost_run_file": "a \"q\".txt"
        })
    );
    // A quarter of the draws take one file twice, so the range ends are the two file rates
    assert_eq!(
        report["range_95"],
        serde_json::json!({ "low_percent": 0.0, "high_percent": 50.0 })
    );
}

#[test]
fn run_entry_with_reference_measures_and_succeeds() {
    let hyp = temp_file("entry-hyp.txt", SECOND);
    let reference = temp_file("entry-ref.txt", REF);
    let args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        hyp.to_str().expect("utf8"),
        "--reference",
        reference.to_str().expect("utf8"),
        "--reference-kind",
        "human-checked",
    ])
    .expect("parse");
    let result = run(args).expect("run");
    assert!(result.success);
    assert_eq!(
        result.message,
        "WER 52.9% against human-checked text (9 errors in 17 words: 0 substituted, 9 lost, 0 invented; longest lost run 9)"
    );
}

#[test]
fn old_path_without_reference_is_unchanged() {
    let srt = "1\n00:00:00,000 --> 00:00:03,000\nOne two three four five six seven eight nine ten eleven twelve.\n";
    let path = temp_file("old-path.srt", srt);
    let args = parse(&["whisper-apr", "score", "-f", path.to_str().expect("utf8")]).expect("parse");
    let result = run(args).expect("run");
    assert!(result.message.starts_with("Score: "), "{}", result.message);
}

#[test]
fn command_is_score() {
    let args = parse(&["whisper-apr", "score", "-f", "a.srt"]).expect("parse");
    assert!(matches!(args.command, Command::Score(_)));
}

/// Run `score --reference` on two files made from the given names and contents
fn score(hyp: (&str, &str), reference: (&str, &str)) -> Result<String, CliError> {
    let hyp = temp_file(hyp.0, hyp.1);
    let reference = temp_file(reference.0, reference.1);
    let args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        hyp.to_str().expect("utf8"),
        "--reference",
        reference.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    run(args).map(|r| r.message)
}

fn no_errors(words: usize) -> String {
    format!(
        "WER 0.0% against script text (0 errors in {words} words: \
         0 substituted, 0 lost, 0 invented; longest lost run 0)"
    )
}

/// Assert that the run was refused, naming the file and block and none of the text
fn assert_refused(result: Result<String, CliError>, file: &str, block: usize) {
    let Err(CliError::InvalidArgument(message)) = result else {
        panic!("expected a refusal, got {result:?}");
    };
    assert!(message.contains(file), "{message}");
    assert!(message.ends_with(&format!("block {block}")), "{message}");
    assert!(!message.contains("zebra"), "{message}");
}

#[test]
fn srt_against_same_plain_text_is_zero() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\n[MUSIC]\nHello there.\n\n2\n00:00:02,000 --> 00:00:04,000\nGeneral Kenobi [Swoosh]\n";
    let result = score(
        ("same.srt", srt),
        ("same.txt", "Hello there. General Kenobi"),
    );
    assert_eq!(result.expect("run"), no_errors(4));
}

#[test]
fn srt_blank_separator_with_spaces_splits_cues() {
    let srt =
        "1\n00:00:00,000 --> 00:00:02,000\nHello\n \n2\n00:00:02,000 --> 00:00:04,000\nWorld\n";
    let result = score(("spaced.srt", srt), ("spaced.txt", "Hello World"));
    assert_eq!(result.expect("run"), no_errors(2));
}

#[test]
fn srt_cue_without_number_is_read() {
    let srt = "00:00:00,000 --> 00:00:02,000\nHello there\n";
    let result = score(("unnumbered.srt", srt), ("unnumbered.txt", "Hello there"));
    assert_eq!(result.expect("run"), no_errors(2));
}

#[test]
fn srt_with_crlf_is_read() {
    let srt = "1\r\n00:00:00,000 --> 00:00:02,000\r\nHello\r\n\r\n2\r\n00:00:02,000 --> 00:00:04,000\r\nWorld\r\n";
    let result = score(("crlf.srt", srt), ("crlf.txt", "Hello World"));
    assert_eq!(result.expect("run"), no_errors(2));
}

#[test]
fn srt_cue_without_text_has_no_words() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\n\n2\n00:00:02,000 --> 00:00:04,000\nWorld\n";
    let result = score(("textless.srt", srt), ("textless.txt", "World"));
    assert_eq!(result.expect("run"), no_errors(1));
}

#[test]
fn srt_leading_byte_order_mark_is_allowed() {
    let srt = "\u{feff}1\n00:00:00,000 --> 00:00:02,000\nHello\n";
    let result = score(("bom.srt", srt), ("bom.txt", "Hello"));
    assert_eq!(result.expect("run"), no_errors(1));
}

#[test]
fn srt_junk_block_is_refused() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\nHello\n\nzebra zebra\nzebra\n";
    let result = score(("junk.srt", srt), ("junk.txt", "Hello"));
    assert_refused(result, "junk.srt", 2);
}

#[test]
fn srt_cues_without_separator_are_refused() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\nzebra\n2\n00:00:02,000 --> 00:00:04,000\nzebra\n";
    let result = score(("joined.srt", srt), ("joined.txt", "Hello"));
    assert_refused(result, "joined.srt", 1);
}

#[test]
fn srt_unreadable_reference_is_refused() {
    let srt = "zebra\n";
    let result = score(("good-hyp.txt", "Hello"), ("bad-ref.srt", srt));
    assert_refused(result, "bad-ref.srt", 1);
}

#[test]
fn srt_joined_cue_with_unparsed_timestamp_is_refused() {
    let stamp = "00:00:02,000 --> 00:00:04,000 X1:10 X2:20";
    assert!(crate::cli::commands::parse_srt_timestamp_line(stamp).is_none());
    let srt = format!("1\n00:00:00,000 --> 00:00:02,000\nzebra\n2\n{stamp}\nzebra\n");
    let result = score(("positioned.srt", &srt), ("positioned.txt", "Hello"));
    assert_refused(result, "positioned.srt", 1);
}

// score --set

fn set_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scoreboard-set-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn write_file(dir: &Path, name: &str, content: &str) {
    fs::write(dir.join(name), content).expect("write");
}

fn run_set_list(dir: &Path, list: &str) -> CliResult<CommandResult> {
    run(list_args(dir, list))
}

/// Run `score --set` and keep what it printed
fn run_set_captured(dir: &Path, list: &str) -> (CliResult<CommandResult>, String) {
    let args = list_args(dir, list);
    let Command::Score(score) = &args.command else {
        panic!("not the score command");
    };
    let mut out = Vec::new();
    let result = set::run_set_to(score, &args, &mut out);
    (result, String::from_utf8(out).expect("utf8"))
}

/// A writer whose reader is gone
struct ClosedPipe;

impl std::io::Write for ClosedPipe {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn set_write_error_is_an_error_of_the_command() {
    let dir = set_dir("closed-pipe");
    write_file(&dir, "a.txt", "one two three");
    let args = list_args(&dir, "a.txt\ta.txt\n");
    let Command::Score(score) = &args.command else {
        panic!("not the score command");
    };
    let result = set::run_set_to(score, &args, &mut ClosedPipe);
    assert!(
        matches!(&result, Err(CliError::Io(e)) if e.kind() == std::io::ErrorKind::BrokenPipe),
        "{result:?}"
    );
}

fn list_args(dir: &Path, list: &str) -> Args {
    write_file(dir, "list.tsv", list);
    let list_path = dir.join("list.tsv");
    let args = parse(&[
        "whisper-apr",
        "score",
        "--set",
        list_path.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    args
}

#[test]
fn set_total_is_pooled_not_mean_of_rates() {
    let dir = set_dir("pooled");
    write_file(&dir, "long.txt", "a b c d e f g h i j");
    write_file(&dir, "long-hyp.txt", "a b c d e f g h i j");
    write_file(&dir, "short.txt", "red blue");
    write_file(&dir, "short-hyp.txt", "green yellow");
    let (result, printed) =
        run_set_captured(&dir, "long-hyp.txt\tlong.txt\nshort-hyp.txt\tshort.txt\n");
    let result = result.expect("run");
    let lines: Vec<&str> = printed.lines().collect();
    assert_eq!(lines.len(), 3, "{printed}");
    assert!(lines[0].starts_with("long-hyp.txt: WER 0.0% "), "{printed}");
    assert!(
        lines[1].starts_with("short-hyp.txt: WER 100.0% "),
        "{printed}"
    );
    assert_eq!(lines[2], result.message);
    // Pooled 2 errors over 12 words is 16.7%; the mean of the file rates (0% and 100%) is 50%
    assert!(
        result.message.starts_with("TOTAL WER 16.7% (95% range "),
        "{}",
        result.message
    );
    assert!(result.message.contains("2 files"), "{}", result.message);
}

#[test]
fn set_row_names_are_the_paths_as_written() {
    let dir = set_dir("names");
    fs::create_dir_all(dir.join("a")).expect("mkdir");
    fs::create_dir_all(dir.join("b")).expect("mkdir");
    write_file(&dir.join("a"), "hyp.txt", "one two three");
    write_file(&dir.join("b"), "hyp.txt", "one two");
    write_file(&dir, "ref.txt", "one two three");
    write_file(
        &dir,
        "list.tsv",
        "a/hyp.txt\tref.txt\n./b/hyp.txt\tref.txt\n",
    );
    let rows = set::score_list(&dir.join("list.tsv")).expect("rows");
    let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["a/hyp.txt", "./b/hyp.txt"]);
}

#[test]
fn set_same_list_prints_the_same_range_twice() {
    let rows = [row(0, 10), row(5, 10), row(1, 20)];
    assert_eq!(pooled_range(&rows), pooled_range(&rows));
    let dir = set_dir("twice");
    write_file(&dir, "a.txt", "one two three");
    write_file(&dir, "b.txt", "four five");
    let list = "a.txt\ta.txt\nb.txt\tb.txt\n";
    let first = run_set_list(&dir, list).expect("run").message;
    let second = run_set_list(&dir, list).expect("run").message;
    assert_eq!(first, second);
}

#[test]
fn set_range_holds_the_pooled_value_for_a_mixed_set() {
    let rows = [row(0, 10), row(5, 10), row(1, 20)];
    let pooled = 6.0 / 40.0 * 100.0;
    let (low, high) = pooled_range(&rows).expect("range");
    assert!(low <= pooled && pooled <= high, "{low} {high}");
    assert!(low < high, "{low} {high}");
}

#[test]
fn set_identical_files_give_a_range_equal_to_their_rate() {
    let rows = [row(2, 10), row(2, 10), row(2, 10)];
    assert_eq!(pooled_range(&rows), Some((20.0, 20.0)));
}

#[test]
fn set_one_file_is_not_measured() {
    assert_eq!(pooled_range(&[row(2, 10)]), None);
    let dir = set_dir("one");
    write_file(&dir, "a.txt", "one two three");
    write_file(&dir, "a-hyp.txt", "one two three");
    let result = run_set_list(&dir, "a-hyp.txt\ta.txt\n").expect("run");
    assert!(
        result.message.contains("95% range not measured (1 file)"),
        "{}",
        result.message
    );
}

fn row(errors: usize, words: usize) -> Scored {
    Scored {
        name: String::new(),
        errors: WordErrors {
            substituted: errors,
            lost: 0,
            invented: 0,
            longest_lost_run: 0,
        },
        words,
        timing: None,
        timing_errors_ms: Vec::new(),
        run: None,
    }
}

#[test]
fn set_comments_and_blank_lines_are_ignored() {
    let dir = set_dir("comments");
    write_file(&dir, "a.txt", "one two three");
    write_file(&dir, "b.txt", "four five");
    let list = "# header\n\na.txt\ta.txt\n   \n# note\nb.txt\tb.txt\n";
    let result = run_set_list(&dir, list).expect("run");
    assert!(result.message.contains("2 files"), "{}", result.message);
}

#[test]
fn set_list_with_byte_order_mark_gives_the_same_rows() {
    let dir = set_dir("bom");
    write_file(&dir, "a.txt", "one two three");
    for list in ["a.txt\ta.txt\n", "# header\na.txt\ta.txt\n"] {
        let plain = run_set_list(&dir, list).expect("run").message;
        let marked = run_set_list(&dir, &format!("\u{feff}{list}")).expect("marked");
        assert_eq!(marked.message, plain);
    }
}

#[test]
fn set_missing_or_unreadable_file_names_the_row() {
    let dir = set_dir("row");
    write_file(&dir, "a.txt", "one two three");
    // Not UTF-8, so it exists and cannot be read as text
    fs::write(dir.join("binary.txt"), [0xff, 0x00]).expect("write");
    for file in ["gone.txt", "binary.txt"] {
        for row in [format!("{file}\ta.txt"), format!("a.txt\t{file}")] {
            let list = format!("# header\n{row}\n");
            let error = run_set_list(&dir, &list).expect_err("error").to_string();
            assert!(error.contains(file), "{error}");
            assert!(error.contains("list.tsv line 2"), "{error}");
        }
    }
}

#[test]
fn set_bad_content_names_the_row() {
    let dir = set_dir("content");
    write_file(&dir, "a.txt", "one two three");
    write_file(&dir, "blank.txt", "...");
    write_file(&dir, "broken.srt", "zebra\n");
    for (row, file) in [
        ("a.txt\tblank.txt", "blank.txt"),
        ("broken.srt\ta.txt", "broken.srt"),
    ] {
        let list = format!("# header\n{row}\n");
        let error = run_set_list(&dir, &list).expect_err("error").to_string();
        assert!(error.contains(file), "{error}");
        assert!(error.contains("list.tsv line 2"), "{error}");
    }
}

#[test]
fn set_unreadable_list_is_named() {
    let list = set_dir("binary-list").join("list.tsv");
    // Not UTF-8, so it exists and cannot be read as text
    fs::write(&list, [0xff, 0x00]).expect("write");
    let error = set::score_list(&list).err().expect("error").to_string();
    assert!(error.contains("list.tsv"), "{error}");
}

#[test]
fn set_bad_line_names_its_line_number() {
    let dir = set_dir("columns");
    write_file(&dir, "a.txt", "one two three");
    // The bad row is line 3: the comment and the good row before it are counted
    for bad in ["a.txt\tb.txt\textra", "a.txt"] {
        let list = format!("# header\na.txt\ta.txt\n{bad}\n");
        let (result, printed) = run_set_captured(&dir, &list);
        assert_eq!(printed, "", "the good row before the bad one was printed");
        let err = result.expect_err("error");
        assert!(
            matches!(&err, CliError::InvalidArgument(m) if m.contains("list.tsv line 3:")),
            "{err:?}"
        );
    }
}

#[test]
fn set_empty_list_is_an_error() {
    let dir = set_dir("empty");
    let err = run_set_list(&dir, "# nothing here\n\n").expect_err("error");
    assert!(
        matches!(&err, CliError::InvalidArgument(m) if m.contains("has no files")),
        "{err:?}"
    );
}

#[test]
fn set_missing_file_names_the_file() {
    let dir = set_dir("missing");
    write_file(&dir, "a.txt", "one two three");
    let err = run_set_list(&dir, "gone-hyp.txt\ta.txt\n").expect_err("error");
    assert!(
        matches!(&err, CliError::FileNotFound(p) if p.contains("gone-hyp.txt")),
        "{err:?}"
    );
}

#[test]
fn set_empty_reference_names_the_file() {
    let dir = set_dir("empty-ref");
    write_file(&dir, "a.txt", "one two three");
    write_file(&dir, "blank.txt", "  ...  \n");
    let err = run_set_list(&dir, "a.txt\tblank.txt\n").expect_err("error");
    assert!(
        matches!(&err, CliError::InvalidArgument(m) if m.contains("blank.txt")),
        "{err:?}"
    );
}

#[test]
fn set_empty_scored_file_is_all_lost() {
    let dir = set_dir("empty-scored");
    write_file(&dir, "ref.txt", "one two three");
    write_file(&dir, "silent.txt", "");
    let result = run_set_list(&dir, "silent.txt\tref.txt\n").expect("run");
    assert!(
        result.message.ends_with(
            "(3 errors in 3 words: 0 substituted, 3 lost, 0 invented; \
             longest lost run 3 in silent.txt)"
        ),
        "{}",
        result.message
    );
}

#[test]
fn set_flag_conflicts_are_refused_by_clap() {
    let refused: [&[&str]; 7] = [
        &[
            "whisper-apr",
            "score",
            "--set",
            "l.tsv",
            "-f",
            "a.srt",
            "--reference-kind",
            "script",
        ],
        &[
            "whisper-apr",
            "score",
            "--set",
            "l.tsv",
            "--reference",
            "r.txt",
            "--reference-kind",
            "script",
        ],
        &[
            "whisper-apr",
            "score",
            "--set",
            "l.tsv",
            "--min-score",
            "70",
            "--reference-kind",
            "script",
        ],
        &[
            "whisper-apr",
            "score",
            "--set",
            "l.tsv",
            "--duration",
            "3",
            "--reference-kind",
            "script",
        ],
        &["whisper-apr", "score", "--set", "l.tsv"],
        &["whisper-apr", "score"],
        &[
            "whisper-apr",
            "score",
            "--reference",
            "r.txt",
            "--set",
            "l.tsv",
            "--reference-kind",
            "script",
        ],
    ];
    for argv in refused {
        assert!(parse(argv).is_err(), "{argv:?}");
    }
}

#[test]
fn reference_kind_needs_reference_or_set() {
    let path = temp_file("kind.srt", "1\n00:00:00,000 --> 00:00:02,000\nHello\n");
    let argv = [
        "whisper-apr",
        "score",
        "-f",
        path.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ];
    let args = parse(&argv).expect("clap accepts the flag; run refuses it");
    let error = crate::cli::run(args).expect_err("refused").to_string();
    assert!(error.starts_with("Invalid argument: --reference-kind"));
}

#[test]
fn json_of_one_file_set_has_null_for_what_is_not_measured() {
    let dir = set_dir("json");
    write_file(&dir, "a.txt", "one two three");
    let list_path = dir.join("list.tsv");
    write_file(&dir, "list.tsv", "a.txt\ta.txt\n");
    let args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "--set",
        list_path.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    let report = json(&run(args).expect("run").message);
    assert!(report["range_95"].is_null(), "{report}");
    assert!(
        report["total"]["longest_lost_run_file"].is_null(),
        "{report}"
    );
    assert_eq!(report["total"]["longest_lost_run"], 0);
}

#[test]
fn set_unreadable_srt_cue_refuses_the_whole_set() {
    let dir = set_dir("unreadable-srt");
    write_file(&dir, "a.txt", "one two three");
    let broken = "1\n00:00:00,000 --> 00:00:02,000\nzebra\n\nzebra zebra\n";
    write_file(&dir, "broken.srt", broken);
    // The first row is good: a refusal must still give no result and no total
    let (result, printed) = run_set_captured(&dir, "a.txt\ta.txt\nbroken.srt\ta.txt\n");
    assert_eq!(printed, "", "the good row before the error was printed");
    assert_refused(result.map(|r| r.message), "broken.srt", 2);
}

#[test]
fn timing_identical_srt_cues_is_zero_ms() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\nhello world\n\n\
               2\n00:00:02,500 --> 00:00:04,500\nrust audio\n";
    let cues = parse_srt_cues(srt).expect("parse cues");
    let tm = compute_timing_metrics(&cues, &cues).expect("timing");
    assert_eq!(tm.matched_words, 4);
    assert!((tm.mean_abs_error_ms - 0.0).abs() < 1e-9);
    assert!((tm.median_abs_error_ms - 0.0).abs() < 1e-9);
    assert!((tm.p95_abs_error_ms - 0.0).abs() < 1e-9);
    assert!((tm.max_abs_error_ms - 0.0).abs() < 1e-9);
}

#[test]
fn timing_shifted_srt_cues_reports_exact_shift_ms() {
    let ref_srt = "1\n00:00:00,000 --> 00:00:02,000\nhello world\n\n\
                   2\n00:00:03,000 --> 00:00:05,000\ntesting timing\n";
    let hyp_srt = "1\n00:00:00,250 --> 00:00:02,250\nhello world\n\n\
                   2\n00:00:03,250 --> 00:00:05,250\ntesting timing\n";
    let ref_file = temp_file("timing-shift-ref.srt", ref_srt);
    let hyp_file = temp_file("timing-shift-hyp.srt", hyp_srt);

    let text_args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        hyp_file.to_str().expect("utf8"),
        "--reference",
        ref_file.to_str().expect("utf8"),
        "--reference-kind",
        "human-checked",
    ])
    .expect("parse text");
    let text_out = run(text_args).expect("run text").message;
    assert!(
        text_out
            .contains("timing MAE 250ms (median 250ms, p95 250ms, max 250ms over 4 matched words)"),
        "unexpected text: {text_out}"
    );

    let json_args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "-f",
        hyp_file.to_str().expect("utf8"),
        "--reference",
        ref_file.to_str().expect("utf8"),
        "--reference-kind",
        "human-checked",
    ])
    .expect("parse json");
    let report = json(&run(json_args).expect("run json").message);
    assert_eq!(report["timing"]["matched_words"], 4);
    assert!((report["timing"]["mean_abs_error_ms"].as_f64().expect("f64") - 250.0).abs() < 1e-6);
    assert!(
        (report["timing"]["median_abs_error_ms"]
            .as_f64()
            .expect("f64")
            - 250.0)
            .abs()
            < 1e-6
    );
    assert!((report["timing"]["p95_abs_error_ms"].as_f64().expect("f64") - 250.0).abs() < 1e-6);
    assert!((report["timing"]["max_abs_error_ms"].as_f64().expect("f64") - 250.0).abs() < 1e-6);
}

#[test]
fn timing_split_cue_interpolates_to_zero_ms() {
    let ref_cues = parse_srt_cues("1\n00:00:00,000 --> 00:00:02,000\nhello world\n").expect("ref");
    let hyp_cues = parse_srt_cues(
        "1\n00:00:00,000 --> 00:00:01,000\nhello\n\n\
         2\n00:00:01,000 --> 00:00:02,000\nworld\n",
    )
    .expect("hyp");
    let tm = compute_timing_metrics(&ref_cues, &hyp_cues).expect("timing");
    assert_eq!(tm.matched_words, 2);
    assert!(tm.max_abs_error_ms < 1e-9);
}

#[test]
fn timing_no_matched_words_is_not_measured() {
    let ref_file = temp_file(
        "timing-nomatch-ref.srt",
        "1\n00:00:00,000 --> 00:00:01,000\nalpha beta\n",
    );
    let hyp_file = temp_file(
        "timing-nomatch-hyp.srt",
        "1\n00:00:00,000 --> 00:00:01,000\ngamma delta\n",
    );
    let args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "-f",
        hyp_file.to_str().expect("utf8"),
        "--reference",
        ref_file.to_str().expect("utf8"),
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    let report = json(&run(args).expect("run").message);
    assert!(
        report.get("timing").is_none(),
        "expected omitted timing: {report}"
    );
}

#[test]
fn timing_reversed_srt_cue_is_refused() {
    let reversed = "1\n00:00:05,000 --> 00:00:02,000\nhello\n";
    assert_eq!(parse_srt_cues(reversed), Err(1));
}

#[test]
fn set_srt_pairs_report_per_row_and_pooled_timing_in_text_and_json() {
    let dir = set_dir("timing-set");
    write_file(
        &dir,
        "r1.srt",
        "1\n00:00:00,000 --> 00:00:02,000\none two\n",
    );
    write_file(
        &dir,
        "h1.srt",
        "1\n00:00:00,100 --> 00:00:02,100\none two\n",
    );
    write_file(
        &dir,
        "r2.srt",
        "1\n00:00:00,000 --> 00:00:02,000\nthree four\n",
    );
    write_file(
        &dir,
        "h2.srt",
        "1\n00:00:00,300 --> 00:00:02,300\nthree four\n",
    );

    let (res, printed) = run_set_captured(&dir, "h1.srt\tr1.srt\nh2.srt\tr2.srt\n");
    res.expect("text set run");
    assert!(
        printed.contains("h1.srt:") && printed.contains("timing MAE 100ms"),
        "{printed}"
    );
    assert!(
        printed.contains("h2.srt:") && printed.contains("timing MAE 300ms"),
        "{printed}"
    );
    assert!(
        printed.contains("TOTAL WER")
            && printed.contains(
                "timing MAE 200ms (median 200ms, p95 300ms, max 300ms over 4 matched words)"
            ),
        "{printed}"
    );

    let list_path = dir.join("list.tsv");
    let json_args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "--set",
        list_path.to_str().expect("utf8"),
        "--reference-kind",
        "human-checked",
    ])
    .expect("parse json set");
    let report = json(&run(json_args).expect("run json set").message);
    assert_eq!(report["rows"][0]["timing"]["matched_words"], 2);
    assert!(
        (report["rows"][0]["timing"]["mean_abs_error_ms"]
            .as_f64()
            .expect("f64")
            - 100.0)
            .abs()
            < 1e-6
    );
    assert!(
        (report["rows"][1]["timing"]["mean_abs_error_ms"]
            .as_f64()
            .expect("f64")
            - 300.0)
            .abs()
            < 1e-6
    );
    assert_eq!(report["total"]["timing"]["matched_words"], 4);
    assert!(
        (report["total"]["timing"]["mean_abs_error_ms"]
            .as_f64()
            .expect("f64")
            - 200.0)
            .abs()
            < 1e-6
    );
    assert!(
        (report["total"]["timing"]["max_abs_error_ms"]
            .as_f64()
            .expect("f64")
            - 300.0)
            .abs()
            < 1e-6
    );
}

#[test]
fn expect_silent_passes_on_empty_and_blank_audio_tag_srt() {
    let blank_srt = temp_file(
        "silent-blank.srt",
        "1\n00:00:00,000 --> 00:00:05,000\n[BLANK_AUDIO]\n",
    );
    let text_args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        blank_srt.to_str().expect("utf8"),
        "--expect-silent",
    ])
    .expect("parse text");
    let res = run(text_args).expect("blank audio passes");
    assert_eq!(res.message, "SILENT PASS (0 invented words)");

    let json_args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "-f",
        blank_srt.to_str().expect("utf8"),
        "--expect-silent",
    ])
    .expect("parse json");
    let report = json(&run(json_args).expect("json pass").message);
    assert_eq!(report["expect_silent"], true);
    assert_eq!(report["invented"], 0);
    assert_eq!(report["passed"], true);
    assert_eq!(report["words"], serde_json::json!([]));
    assert!(report["word_rules"].as_str().is_some_and(|s| !s.is_empty()));
}

#[test]
fn expect_silent_fails_on_planted_hallucinated_words() {
    let noisy_srt = temp_file(
        "silent-hallucinated.srt",
        "1\n00:00:00,000 --> 00:00:05,000\nThank you.\n",
    );
    let args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        noisy_srt.to_str().expect("utf8"),
        "--expect-silent",
    ])
    .expect("parse");
    let err = run(args).expect_err("hallucinated words must fail");
    assert!(
        err.to_string().contains("produced 2 invented words"),
        "unexpected error: {err}"
    );
}

#[test]
fn expect_silent_refuses_malformed_srt_and_missing_file() {
    let broken = temp_file("silent-broken.srt", "not a valid srt cue\n");
    let args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        broken.to_str().expect("utf8"),
        "--expect-silent",
    ])
    .expect("parse");
    let err = run(args).expect_err("malformed srt must fail");
    assert!(
        err.to_string().contains("cannot read SRT cue block 1"),
        "{err}"
    );

    let missing_args = parse(&[
        "whisper-apr",
        "score",
        "-f",
        "/nonexistent/wapr_silent_missing.srt",
        "--expect-silent",
    ])
    .expect("parse missing");
    assert!(matches!(run(missing_args), Err(CliError::FileNotFound(_))));
}

#[test]
fn expect_silent_conflicts_with_reference_and_set() {
    for argv in [
        &[
            "whisper-apr",
            "score",
            "-f",
            "a.srt",
            "--expect-silent",
            "--reference",
            "r.srt",
            "--reference-kind",
            "script",
        ][..],
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--expect-silent",
        ][..],
    ] {
        assert!(parse(argv).is_err(), "{argv:?}");
    }
}

// =========================================================================
// #182 Item 3: score --set --model live transcription, speed, memory & backend
// =========================================================================

struct MockTranscriber {
    model: String,
    backend: String,
    model_load_ms: f64,
    responses: std::collections::HashMap<String, CliResult<transcribe::TranscribedClip>>,
    calls: usize,
}

impl MockTranscriber {
    fn new(backend: &str) -> Self {
        Self {
            model: "models/mock-tiny.apr".to_owned(),
            backend: backend.to_owned(),
            model_load_ms: 42.0,
            responses: std::collections::HashMap::new(),
            calls: 0,
        }
    }

    fn with_clip(mut self, file_name: &str, clip: transcribe::TranscribedClip) -> Self {
        self.responses.insert(file_name.to_owned(), Ok(clip));
        self
    }

    fn with_err(mut self, file_name: &str, msg: &str) -> Self {
        self.responses.insert(
            file_name.to_owned(),
            Err(CliError::InvalidArgument(msg.to_owned())),
        );
        self
    }
}

impl transcribe::ClipTranscriber for MockTranscriber {
    fn model_label(&self) -> &str {
        &self.model
    }

    fn backend(&self) -> &str {
        &self.backend
    }

    fn model_load_ms(&self) -> f64 {
        self.model_load_ms
    }

    fn transcribe_clip(&mut self, audio_path: &Path) -> CliResult<transcribe::TranscribedClip> {
        self.calls += 1;
        let key = audio_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        match self.responses.get(key) {
            Some(Ok(clip)) => Ok(clip.clone()),
            Some(Err(e)) => Err(CliError::InvalidArgument(e.to_string())),
            None => Err(CliError::InvalidArgument(format!("unexpected clip: {key}"))),
        }
    }
}

#[test]
fn parse_vm_hwm_bytes_handles_valid_missing_and_malformed() {
    let status = "Name:\twhisper-apr\nVmPeak:\t  204800 kB\nVmHWM:\t  131072 kB\n";
    assert_eq!(transcribe::parse_vm_hwm_bytes(status), Some(131_072 * 1024));
    assert_eq!(transcribe::parse_vm_hwm_bytes("Name:\twhisper-apr\n"), None);
    assert_eq!(
        transcribe::parse_vm_hwm_bytes("VmHWM:\tnotanumber kB\n"),
        None
    );
    assert_eq!(
        transcribe::parse_vm_hwm_bytes("VmHWM:\t18446744073709551615 kB\n"),
        None
    );
    #[cfg(target_os = "linux")]
    assert!(transcribe::read_peak_memory_bytes().is_some_and(|b| b > 0));
}

#[test]
fn compute_rtf_handles_positive_zero_and_non_finite() {
    let rtf = transcribe::compute_rtf(500.0, 2.0).expect("positive duration");
    assert!((rtf - 0.25).abs() < 1e-9);
    assert_eq!(transcribe::compute_rtf(500.0, 0.0), None);
    assert_eq!(transcribe::compute_rtf(500.0, -1.0), None);
    assert_eq!(transcribe::compute_rtf(500.0, f64::NAN), None);
    assert_eq!(transcribe::compute_rtf(500.0, f64::INFINITY), None);
    assert_eq!(transcribe::compute_rtf(-10.0, 2.0), None);
}

#[test]
fn score_set_model_cli_parsing_and_conflicts() {
    let ok = parse(&[
        "whisper-apr",
        "score",
        "--set",
        "list.tsv",
        "--reference-kind",
        "human-checked",
        "--model",
        "tiny.apr",
        "--gpu",
        "--language",
        "en",
    ])
    .expect("valid --set --model args");
    let Command::Score(score) = ok.command else {
        panic!("expected Score");
    };
    assert_eq!(score.model.as_deref(), Some(Path::new("tiny.apr")));
    assert!(score.gpu);
    assert_eq!(score.language.as_deref(), Some("en"));

    for bad in [
        // --model requires --set
        &["whisper-apr", "score", "-f", "a.srt", "--model", "tiny.apr"][..],
        // --gpu requires --model
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--gpu",
        ][..],
        // --language requires --model
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--language",
            "en",
        ][..],
        // --model conflicts with --expect-silent
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--model",
            "tiny.apr",
            "--expect-silent",
        ][..],
    ] {
        assert!(parse(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn score_set_with_transcriber_records_wer_timing_speed_memory_and_backend() {
    let dir = TempDir::new().expect("tempdir");
    write_file(dir.path(), "clip1.wav", "dummy wav 1");
    write_file(dir.path(), "clip2.wav", "dummy wav 2");
    write_file(
        dir.path(),
        "ref1.srt",
        "1\n00:00:00,000 --> 00:00:02,000\nhello world\n",
    );
    write_file(
        dir.path(),
        "ref2.srt",
        "1\n00:00:00,000 --> 00:00:02,000\ngood morning rust\n",
    );
    write_file(
        dir.path(),
        "list.tsv",
        "clip1.wav\tref1.srt\nclip2.wav\tref2.srt\n",
    );

    let mut mock = MockTranscriber::new("cpu-simd-parallel")
        .with_clip(
            "clip1.wav",
            transcribe::TranscribedClip {
                text: "hello world".to_owned(),
                cues: vec![TimedCue {
                    start_secs: 0.1,
                    end_secs: 2.1,
                    words: vec!["hello".to_owned(), "world".to_owned()],
                }],
                wall_ms: 400.0,
                audio_secs: 2.0,
            },
        )
        .with_clip(
            "clip2.wav",
            transcribe::TranscribedClip {
                text: "good evening rust".to_owned(),
                cues: vec![TimedCue {
                    start_secs: 0.0,
                    end_secs: 2.0,
                    words: vec!["good".to_owned(), "evening".to_owned(), "rust".to_owned()],
                }],
                wall_ms: 600.0,
                audio_secs: 2.0,
            },
        );

    let list_path = dir.path().join("list.tsv");
    let list_str = list_path.to_str().expect("utf8");

    // Text mode
    let args = parse(&[
        "whisper-apr",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "human-checked",
    ])
    .expect("parse text");
    let Command::Score(score) = &args.command else {
        panic!("expected Score");
    };
    let mut out = Vec::new();
    set::run_set_with_transcriber(score, &args, Some(&mut mock), &mut out).expect("text run");
    let text = String::from_utf8(out).expect("utf8");
    assert_eq!(mock.calls, 2);
    assert!(text.contains("clip1.wav:"), "{text}");
    assert!(
        text.contains("wall 400ms, audio 2.00s, RTF 0.200"),
        "{text}"
    );
    assert!(
        text.contains("wall 600ms, audio 2.00s, RTF 0.300"),
        "{text}"
    );
    assert!(text.contains("TOTAL WER 20.0%"), "{text}");
    assert!(text.contains("timing MAE"), "{text}");
    assert!(
        text.contains("ENGINE whisper-apr | model=models/mock-tiny.apr | backend=cpu-simd-parallel | wall=1000ms | audio=4.00s | RTF=0.250"),
        "{text}"
    );

    // JSON mode
    let json_args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "human-checked",
    ])
    .expect("parse json");
    let Command::Score(json_score) = &json_args.command else {
        panic!("expected Score");
    };
    let mut json_out = Vec::new();
    set::run_set_with_transcriber(json_score, &json_args, Some(&mut mock), &mut json_out)
        .expect("json run");
    let parsed: serde_json::Value = serde_json::from_slice(&json_out).expect("valid json report");
    assert_eq!(parsed["engine"]["name"], "whisper-apr");
    assert_eq!(parsed["engine"]["model"], "models/mock-tiny.apr");
    assert_eq!(parsed["engine"]["backend"], "cpu-simd-parallel");
    assert_eq!(parsed["engine"]["model_load_ms"], 42.0);
    assert_eq!(parsed["engine"]["wall_ms"], 1000.0);
    assert_eq!(parsed["engine"]["audio_secs"], 4.0);
    assert!((parsed["engine"]["rtf"].as_f64().expect("rtf") - 0.25).abs() < 1e-9);
    #[cfg(target_os = "linux")]
    assert!(parsed["engine"]["peak_memory_bytes"]
        .as_u64()
        .is_some_and(|b| b > 0));
    assert_eq!(parsed["rows"][0]["run"]["wall_ms"], 400.0);
    assert_eq!(parsed["rows"][1]["run"]["wall_ms"], 600.0);
    assert!(parsed["total"]["timing"]["matched_words"]
        .as_u64()
        .is_some_and(|n| n > 0));
}

#[test]
fn score_set_with_transcriber_zero_duration_reports_null_rtf_not_zero() {
    let dir = TempDir::new().expect("tempdir");
    write_file(dir.path(), "empty.wav", "dummy");
    write_file(dir.path(), "ref.txt", "hello");
    write_file(dir.path(), "list.tsv", "empty.wav\tref.txt\n");

    let mut mock = MockTranscriber::new("cpu").with_clip(
        "empty.wav",
        transcribe::TranscribedClip {
            text: "hello".to_owned(),
            cues: Vec::new(),
            wall_ms: 15.0,
            audio_secs: 0.0,
        },
    );
    let list_path = dir.path().join("list.tsv");
    let list_str = list_path.to_str().expect("utf8");

    let args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    let Command::Score(score) = &args.command else {
        panic!("expected Score");
    };
    let mut out = Vec::new();
    set::run_set_with_transcriber(score, &args, Some(&mut mock), &mut out).expect("run");
    let parsed: serde_json::Value = serde_json::from_slice(&out).expect("json");
    assert!(parsed["rows"][0]["run"]["rtf"].is_null());
    assert!(parsed["engine"]["rtf"].is_null());
}

#[test]
fn score_set_with_transcriber_fails_closed_before_transcribing_on_missing_or_empty() {
    let dir = TempDir::new().expect("tempdir");
    write_file(dir.path(), "ok.wav", "dummy");
    write_file(dir.path(), "ref.txt", "hello world");
    write_file(dir.path(), "empty.txt", "   \n");
    write_file(
        dir.path(),
        "missing_audio.tsv",
        "ok.wav\tref.txt\nmissing.wav\tref.txt\n",
    );
    write_file(
        dir.path(),
        "empty_ref.tsv",
        "ok.wav\tref.txt\nok.wav\tempty.txt\n",
    );

    for list_name in ["missing_audio.tsv", "empty_ref.tsv"] {
        let mut mock = MockTranscriber::new("cpu");
        let list_path = dir.path().join(list_name);
        let args = parse(&[
            "whisper-apr",
            "score",
            "--set",
            list_path.to_str().expect("utf8"),
            "--reference-kind",
            "script",
        ])
        .expect("parse");
        let Command::Score(score) = &args.command else {
            panic!("expected Score");
        };
        let mut out = Vec::new();
        let err = set::run_set_with_transcriber(score, &args, Some(&mut mock), &mut out)
            .expect_err("must fail before transcribing");
        assert_eq!(mock.calls, 0, "must not transcribe on invalid list ({err})");
        assert!(out.is_empty(), "must print nothing on failure");
    }
}

#[test]
fn score_set_with_transcriber_fails_closed_on_engine_error_and_checks_baseline() {
    let dir = TempDir::new().expect("tempdir");
    write_file(dir.path(), "a.wav", "dummy");
    write_file(dir.path(), "b.wav", "dummy");
    write_file(dir.path(), "r.txt", "one two");
    write_file(dir.path(), "list.tsv", "a.wav\tr.txt\nb.wav\tr.txt\n");

    let mut failing = MockTranscriber::new("cpu")
        .with_clip(
            "a.wav",
            transcribe::TranscribedClip {
                text: "one two".to_owned(),
                cues: Vec::new(),
                wall_ms: 100.0,
                audio_secs: 1.0,
            },
        )
        .with_err("b.wav", "decode failed");

    let list_path = dir.path().join("list.tsv");
    let list_str = list_path.to_str().expect("utf8");
    let args = parse(&[
        "whisper-apr",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "script",
    ])
    .expect("parse");
    let Command::Score(score) = &args.command else {
        panic!("expected Score");
    };
    let mut out = Vec::new();
    assert!(set::run_set_with_transcriber(score, &args, Some(&mut failing), &mut out).is_err());
    assert!(out.is_empty(), "no partial output on engine failure");

    // Baseline check in --model mode
    write_file(
        dir.path(),
        "base.json",
        r#"{"reference_kind":"script","rows":[],"total":{"words":4,"substituted":0,"lost":0,"invented":0,"wer_percent":0.0,"longest_lost_run":0},"range_95":{"low_percent":0.0,"high_percent":5.0}}"#,
    );
    let base_path = dir.path().join("base.json");
    let mut worse = MockTranscriber::new("cpu")
        .with_clip(
            "a.wav",
            transcribe::TranscribedClip {
                text: "wrong two".to_owned(),
                cues: Vec::new(),
                wall_ms: 100.0,
                audio_secs: 1.0,
            },
        )
        .with_clip(
            "b.wav",
            transcribe::TranscribedClip {
                text: "wrong two".to_owned(),
                cues: Vec::new(),
                wall_ms: 100.0,
                audio_secs: 1.0,
            },
        );
    let base_args = parse(&[
        "whisper-apr",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "script",
        "--baseline",
        base_path.to_str().expect("utf8"),
    ])
    .expect("parse baseline");
    let Command::Score(base_score) = &base_args.command else {
        panic!("expected Score");
    };
    let mut base_out = Vec::new();
    assert!(
        set::run_set_with_transcriber(base_score, &base_args, Some(&mut worse), &mut base_out)
            .is_err()
    );
}

#[test]
fn whisper_apr_transcriber_open_refuses_missing_model_and_unavailable_gpu() {
    let args = parse(&["whisper-apr", "score", "-f", "a.srt"]).expect("parse");
    let missing = transcribe::WhisperAprTranscriber::open(
        Path::new("/nonexistent/wapr_missing_model.apr"),
        false,
        None,
        &args,
    );
    assert!(matches!(missing, Err(CliError::FileNotFound(_))));

    #[cfg(not(feature = "realizar-gpu"))]
    {
        let dir = TempDir::new().expect("tempdir");
        write_file(dir.path(), "stub.apr", "not a real model");
        let err = transcribe::WhisperAprTranscriber::open(
            &dir.path().join("stub.apr"),
            true,
            None,
            &args,
        )
        .err()
        .expect("gpu without feature must fail closed");
        assert!(err.to_string().contains("realizar-gpu"), "{err}");
    }
}

// =========================================================================
// #182 Item 4: whisper.cpp second engine, SHA-256 hashes, matching #95 settings
// =========================================================================

fn write_tiny_pcm_wav(path: &Path, duration_secs: f32) {
    let sample_rate: u32 = 16_000;
    let num_samples = (sample_rate as f32 * duration_secs) as u32;
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    wav.resize(44 + data_bytes as usize, 0);
    fs::write(path, wav).expect("write wav");
}

#[test]
fn sha256_file_hex_matches_fips_vectors() {
    use crate::timestamps::alignment::align_window::{sha256_file_hex, sha256_hex};

    let dir = TempDir::new().expect("tempdir");

    // 0, 3, 55, 56 (NIST 2-block), 63, 64, 65 byte padding boundaries
    let cases: &[(&str, &[u8], Option<&str>)] = &[
        (
            "empty.bin",
            b"",
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        ),
        (
            "abc.bin",
            b"abc",
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ),
        ("len55.bin", &[b'x'; 55], None),
        (
            "len56_nist.bin",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            Some("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
        ),
        ("len63.bin", &[b'y'; 63], None),
        ("len64.bin", &[b'z'; 64], None),
        ("len65.bin", &[b'w'; 65], None),
    ];
    for (name, bytes, expected_nist) in cases {
        let path = dir.path().join(name);
        fs::write(&path, bytes).expect("write fixture");
        let got = sha256_file_hex(&path).expect("hash fixture");
        assert_eq!(got, sha256_hex(bytes), "mismatch on {name}");
        if let Some(nist) = expected_nist {
            assert_eq!(got, *nist, "NIST mismatch on {name}");
        }
    }

    // Multi-chunk >64 KiB streaming (65,537 bytes)
    let multi_chunk: Vec<u8> = (0..65_537_usize).map(|i| (i % 251) as u8).collect();
    let multi_path = dir.path().join("chunk65537.bin");
    fs::write(&multi_path, &multi_chunk).expect("write multi_chunk");
    assert_eq!(
        sha256_file_hex(&multi_path).expect("multi_chunk sha"),
        sha256_hex(&multi_chunk)
    );

    // Official NIST 1,000,000 'a' long-message vector
    let million_a = vec![b'a'; 1_000_000];
    let million_path = dir.path().join("million_a.bin");
    fs::write(&million_path, &million_a).expect("write million_a");
    assert_eq!(
        sha256_file_hex(&million_path).expect("million_a sha"),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );

    // Non-regular files must be refused fail-closed without hanging
    let dir_err = sha256_file_hex(dir.path()).expect_err("directory must be rejected");
    assert_eq!(dir_err.kind(), std::io::ErrorKind::InvalidInput);

    #[cfg(unix)]
    {
        let dev_null = Path::new("/dev/null");
        let err = sha256_file_hex(dev_null).expect_err("/dev/null must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        let fifo = dir.path().join("test.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo must execute");
        assert!(status.success(), "mkfifo must succeed");
        let err = sha256_file_hex(&fifo).expect_err("FIFO must be rejected without blocking");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}

#[test]
fn build_cpp_args_enforces_matching_greedy_settings() {
    let cpu_args: Vec<String> = cpp::build_cpp_args(
        Path::new("ggml-tiny.bin"),
        Path::new("clip.wav"),
        Path::new("/tmp/out"),
        false,
        "en",
    )
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    assert_eq!(
        cpu_args,
        vec![
            "-m",
            "ggml-tiny.bin",
            "-f",
            "clip.wav",
            "-bs",
            "1",
            "-bo",
            "1",
            "-nf",
            "-l",
            "en",
            "-osrt",
            "-of",
            "/tmp/out",
            "--no-gpu",
        ]
    );

    let gpu_args: Vec<String> = cpp::build_cpp_args(
        Path::new("ggml-tiny.bin"),
        Path::new("clip.wav"),
        Path::new("/tmp/out"),
        true,
        "es",
    )
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    assert!(!gpu_args.iter().any(|a| a == "--no-gpu"));
    assert!(gpu_args.windows(2).any(|w| w == ["-l", "es"]));
}

#[test]
fn score_set_cpp_cli_parsing_and_conflicts() {
    // whisper.cpp alone
    let cpp_only = parse(&[
        "whisper-apr",
        "score",
        "--set",
        "list.tsv",
        "--reference-kind",
        "human-checked",
        "--cpp-bin",
        "whisper-cli",
        "--cpp-model",
        "ggml-tiny.bin",
        "--language",
        "en",
    ])
    .expect("valid cpp-only args");
    let Command::Score(s) = cpp_only.command else {
        panic!("expected Score");
    };
    assert_eq!(s.cpp_bin.as_deref(), Some(Path::new("whisper-cli")));
    assert_eq!(s.cpp_model.as_deref(), Some(Path::new("ggml-tiny.bin")));

    // Dual-engine: both --model and --cpp-bin/--cpp-model together
    let both = parse(&[
        "whisper-apr",
        "score",
        "--set",
        "list.tsv",
        "--reference-kind",
        "script",
        "--model",
        "tiny.apr",
        "--cpp-bin",
        "whisper-cli",
        "--cpp-model",
        "ggml-tiny.bin",
        "--gpu",
    ])
    .expect("valid dual-engine args");
    let Command::Score(s2) = both.command else {
        panic!("expected Score");
    };
    assert!(s2.model.is_some() && s2.cpp_bin.is_some() && s2.cpp_model.is_some() && s2.gpu);

    for bad in [
        // --cpp-bin without --cpp-model
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--cpp-bin",
            "whisper-cli",
        ][..],
        // --cpp-model without --cpp-bin
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--cpp-model",
            "ggml-tiny.bin",
        ][..],
        // --cpp-bin without --set
        &[
            "whisper-apr",
            "score",
            "-f",
            "a.srt",
            "--cpp-bin",
            "whisper-cli",
            "--cpp-model",
            "ggml-tiny.bin",
        ][..],
        // --cpp-bin with --expect-silent
        &[
            "whisper-apr",
            "score",
            "--set",
            "list.tsv",
            "--reference-kind",
            "script",
            "--cpp-bin",
            "whisper-cli",
            "--cpp-model",
            "ggml-tiny.bin",
            "--expect-silent",
        ][..],
    ] {
        assert!(parse(bad).is_err(), "{bad:?}");
    }
}

#[cfg(unix)]
#[test]
fn whisper_cpp_transcriber_end_to_end_hashes_settings_and_fail_closed() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().expect("tempdir");
    let wav_path = dir.path().join("clip.wav");
    write_tiny_pcm_wav(&wav_path, 1.0);
    write_file(
        dir.path(),
        "ref.srt",
        "1\n00:00:00,000 --> 00:00:01,000\nhello world\n",
    );
    write_file(dir.path(), "list.tsv", "clip.wav\tref.srt\n");
    let model_path = dir.path().join("ggml-tiny.bin");
    fs::write(&model_path, b"mock-ggml-weights").expect("write model");

    let args_log = dir.path().join("argv.log");
    let mock_bin = dir.path().join("mock-whisper-cli");
    let script = format!(
        "#!/bin/sh\nset -eu\nprintf '%s\\n' \"$@\" > \"{}\"\nout_prefix=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-of\" ]; then out_prefix=\"$2\"; shift 2; else shift; fi\ndone\nprintf '1\\n00:00:00,100 --> 00:00:01,100\\nhello world\\n' > \"${{out_prefix}}.srt\"\n",
        args_log.display()
    );
    fs::write(&mock_bin, script).expect("write script");
    fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755)).expect("chmod");

    let expected_bin_sha =
        crate::timestamps::alignment::align_window::sha256_file_hex(&mock_bin).expect("bin sha");
    let expected_model_sha =
        crate::timestamps::alignment::align_window::sha256_file_hex(&model_path)
            .expect("model sha");

    let list_path = dir.path().join("list.tsv");
    let args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "--set",
        list_path.to_str().expect("utf8"),
        "--reference-kind",
        "human-checked",
        "--cpp-bin",
        mock_bin.to_str().expect("utf8"),
        "--cpp-model",
        model_path.to_str().expect("utf8"),
    ])
    .expect("parse");
    let Command::Score(score) = &args.command else {
        panic!("expected Score");
    };
    let mut out = Vec::new();
    set::run_set_to(score, &args, &mut out).expect("cpp run");
    let parsed: serde_json::Value = serde_json::from_slice(&out).expect("json");
    assert_eq!(parsed["engine"]["name"], "whisper.cpp");
    assert_eq!(parsed["engine"]["backend"], "whisper.cpp-cpu");
    assert_eq!(parsed["engine"]["binary_sha256"], expected_bin_sha);
    assert_eq!(parsed["engine"]["model_sha256"], expected_model_sha);
    assert_eq!(parsed["engine"]["settings"]["strategy"], "greedy");
    assert_eq!(parsed["engine"]["settings"]["beam_size"], 1);
    assert_eq!(parsed["engine"]["settings"]["best_of"], 1);
    assert_eq!(parsed["engine"]["settings"]["no_fallback"], true);
    assert_eq!(parsed["engine"]["settings"]["language"], "en");
    assert!(parsed["engine"]["peak_memory_bytes"].is_null());
    assert_eq!(parsed["total"]["wer_percent"], 0.0);
    assert!(
        (parsed["total"]["timing"]["mean_abs_error_ms"]
            .as_f64()
            .expect("mae")
            - 100.0)
            .abs()
            < 1e-6
    );

    let logged = fs::read_to_string(&args_log).expect("read argv");
    for required_flag in ["-bs", "1", "-bo", "1", "-nf", "-osrt", "--no-gpu"] {
        assert!(
            logged.lines().any(|l| l == required_flag),
            "missing {required_flag} in:\n{logged}"
        );
    }

    // Non-zero exit fails closed
    let fail_bin = dir.path().join("fail-whisper-cli");
    fs::write(&fail_bin, "#!/bin/sh\necho 'boom' >&2\nexit 2\n").expect("write fail");
    fs::set_permissions(&fail_bin, fs::Permissions::from_mode(0o755)).expect("chmod fail");
    let mut fail_engine =
        cpp::WhisperCppTranscriber::open(&fail_bin, &model_path, false, None).expect("open fail");
    assert!(fail_engine.transcribe_clip(&wav_path).is_err());

    // Exit 0 without writing .srt fails closed (anti-vacuity)
    let noop_bin = dir.path().join("noop-whisper-cli");
    fs::write(&noop_bin, "#!/bin/sh\nexit 0\n").expect("write noop");
    fs::set_permissions(&noop_bin, fs::Permissions::from_mode(0o755)).expect("chmod noop");
    let mut noop_engine =
        cpp::WhisperCppTranscriber::open(&noop_bin, &model_path, false, None).expect("open noop");
    let err = noop_engine
        .transcribe_clip(&wav_path)
        .expect_err("missing srt must fail closed");
    assert!(err.to_string().contains("no SRT file"), "{err}");

    // Malformed SRT fails closed
    let bad_srt_bin = dir.path().join("bad-srt-whisper-cli");
    fs::write(
        &bad_srt_bin,
        "#!/bin/sh\nout_prefix=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-of\" ]; then out_prefix=\"$2\"; shift 2; else shift; fi\ndone\nprintf '1\\nnot-a-timestamp\\nhello\\n' > \"${out_prefix}.srt\"\n",
    )
    .expect("write bad srt");
    fs::set_permissions(&bad_srt_bin, fs::Permissions::from_mode(0o755)).expect("chmod bad srt");
    let mut bad_srt_engine =
        cpp::WhisperCppTranscriber::open(&bad_srt_bin, &model_path, false, None)
            .expect("open bad srt");
    assert!(bad_srt_engine.transcribe_clip(&wav_path).is_err());

    // --gpu with CPU-only stderr fails closed (never falsely labels CPU fallback as GPU)
    let mut gpu_fallback_engine =
        cpp::WhisperCppTranscriber::open(&mock_bin, &model_path, true, None)
            .expect("open gpu fallback");
    let gpu_err = gpu_fallback_engine
        .transcribe_clip(&wav_path)
        .expect_err("gpu fallback without stderr confirmation must fail closed");
    assert!(
        gpu_err
            .to_string()
            .contains("did not confirm GPU execution"),
        "{gpu_err}"
    );

    // --gpu with confirmed CUDA stderr succeeds and reports whisper.cpp-gpu
    let gpu_ok_bin = dir.path().join("gpu-ok-whisper-cli");
    fs::write(
        &gpu_ok_bin,
        "#!/bin/sh\necho 'whisper_init_with_params_no_state: use gpu = 1' >&2\necho 'ggml_cuda_init: found 1 CUDA devices' >&2\nout_prefix=\"\"\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = \"-of\" ]; then out_prefix=\"$2\"; shift 2; else shift; fi\ndone\nprintf '1\\n00:00:00,000 --> 00:00:01,000\\nhello world\\n' > \"${out_prefix}.srt\"\n",
    )
    .expect("write gpu ok");
    fs::set_permissions(&gpu_ok_bin, fs::Permissions::from_mode(0o755)).expect("chmod gpu ok");
    let mut gpu_ok_engine = cpp::WhisperCppTranscriber::open(&gpu_ok_bin, &model_path, true, None)
        .expect("open gpu ok");
    assert_eq!(gpu_ok_engine.backend(), "whisper.cpp-gpu");
    let gpu_clip = gpu_ok_engine
        .transcribe_clip(&wav_path)
        .expect("confirmed gpu run should pass");
    assert_eq!(gpu_clip.text, "hello world");

    // TempDirGuard creates 0o700 dir and cleans up on drop
    let created_path = {
        let guard = cpp::TempDirGuard::create().expect("create temp dir");
        let p = guard.path().to_path_buf();
        assert!(p.is_dir());
        let mode = fs::metadata(&p).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
        p
    };
    assert!(
        !created_path.exists(),
        "TempDirGuard must remove dir on drop"
    );

    // resolve_binary skips non-executable file and rejects missing binary/model
    let non_exec = dir.path().join("non-exec-bin");
    fs::write(&non_exec, "#!/bin/sh\nexit 0\n").expect("write non_exec");
    fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert!(matches!(
        cpp::resolve_binary(&non_exec),
        Err(CliError::FileNotFound(_))
    ));
    assert!(matches!(
        cpp::WhisperCppTranscriber::open(
            &mock_bin,
            Path::new("/nonexistent/ggml.bin"),
            false,
            None
        ),
        Err(CliError::FileNotFound(_))
    ));
    assert!(cpp::stderr_confirms_gpu(
        "whisper_init: use gpu    = 1\nggml_cuda_init: found 1 CUDA devices"
    ));
    assert!(cpp::stderr_confirms_gpu(
        "whisper_backend_init: using CUDA0 backend"
    ));
    assert!(cpp::stderr_confirms_gpu(
        "whisper_backend_init: using Metal backend"
    ));
    assert!(cpp::stderr_confirms_gpu(
        "whisper_backend_init: using Vulkan0 backend"
    ));
    assert!(!cpp::stderr_confirms_gpu(
        "whisper_init_with_params_no_state: use gpu    = 0\nggml_cuda_init: found 1 CUDA devices"
    ));
    assert!(!cpp::stderr_confirms_gpu(
        "ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected"
    ));
    assert!(!cpp::stderr_confirms_gpu(
        "ggml_cuda_init: found 0 CUDA devices"
    ));
    assert!(!cpp::stderr_confirms_gpu(
        "ggml_vulkan: no vulkan devices found"
    ));
    assert!(!cpp::stderr_confirms_gpu(
        "whisper_backend_init_gpu: failed to initialize CUDA backend\nwhisper_backend_init: using CPU backend"
    ));
    assert!(!cpp::stderr_confirms_gpu(
        "whisper_init_with_params_no_state: use gpu    = 1\n"
    ));
    assert!(!cpp::stderr_confirms_gpu("falling back to CPU"));
    assert!(!cpp::stderr_confirms_gpu(""));
}

#[test]
fn score_set_dual_engine_comparison_reports_both_engines_with_matching_settings() {
    struct NamedMock {
        engine: &'static str,
        inner: MockTranscriber,
        bin_sha: String,
        model_sha: String,
    }
    impl transcribe::ClipTranscriber for NamedMock {
        fn engine_name(&self) -> &'static str {
            self.engine
        }
        fn model_label(&self) -> &str {
            self.inner.model_label()
        }
        fn backend(&self) -> &str {
            self.inner.backend()
        }
        fn model_load_ms(&self) -> f64 {
            self.inner.model_load_ms()
        }
        fn binary_sha256(&self) -> Option<&str> {
            Some(&self.bin_sha)
        }
        fn model_sha256(&self) -> Option<&str> {
            Some(&self.model_sha)
        }
        fn transcribe_clip(&mut self, audio_path: &Path) -> CliResult<transcribe::TranscribedClip> {
            self.inner.transcribe_clip(audio_path)
        }
    }

    let dir = TempDir::new().expect("tempdir");
    write_file(dir.path(), "c1.wav", "dummy");
    write_file(dir.path(), "r1.txt", "alpha beta");
    write_file(dir.path(), "list.tsv", "c1.wav\tr1.txt\n");

    let mut apr = NamedMock {
        engine: "whisper-apr",
        inner: MockTranscriber::new("cpu-simd-parallel").with_clip(
            "c1.wav",
            transcribe::TranscribedClip {
                text: "alpha beta".to_owned(),
                cues: Vec::new(),
                wall_ms: 200.0,
                audio_secs: 1.0,
            },
        ),
        bin_sha: "a".repeat(64),
        model_sha: "b".repeat(64),
    };
    let mut cpp_mock = NamedMock {
        engine: "whisper.cpp",
        inner: MockTranscriber::new("whisper.cpp-cpu").with_clip(
            "c1.wav",
            transcribe::TranscribedClip {
                text: "alpha gamma".to_owned(),
                cues: Vec::new(),
                wall_ms: 300.0,
                audio_secs: 1.0,
            },
        ),
        bin_sha: "c".repeat(64),
        model_sha: "d".repeat(64),
    };

    let list_path = dir.path().join("list.tsv");
    let list_str = list_path.to_str().expect("utf8");

    // JSON comparison
    let json_args = parse(&[
        "whisper-apr",
        "--json",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "script",
    ])
    .expect("parse json");
    let Command::Score(json_score) = &json_args.command else {
        panic!("expected Score");
    };
    let mut json_out = Vec::new();
    let mut engines: Vec<&mut dyn transcribe::ClipTranscriber> = vec![&mut apr, &mut cpp_mock];
    set::run_set_with_engines(json_score, &json_args, &mut engines, &mut json_out)
        .expect("compare json");
    let parsed: serde_json::Value = serde_json::from_slice(&json_out).expect("json");
    let arr = parsed["engines"].as_array().expect("engines array");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["engine"]["name"], "whisper-apr");
    assert_eq!(arr[1]["engine"]["name"], "whisper.cpp");
    assert_eq!(arr[0]["engine"]["settings"], arr[1]["engine"]["settings"]);
    assert_eq!(arr[0]["engine"]["binary_sha256"], "a".repeat(64));
    assert_eq!(arr[1]["engine"]["binary_sha256"], "c".repeat(64));
    assert_eq!(arr[0]["total"]["wer_percent"], 0.0);
    assert_eq!(arr[1]["total"]["wer_percent"], 50.0);

    // Text comparison
    let text_args = parse(&[
        "whisper-apr",
        "score",
        "--set",
        list_str,
        "--reference-kind",
        "script",
    ])
    .expect("parse text");
    let Command::Score(text_score) = &text_args.command else {
        panic!("expected Score");
    };
    let mut text_out = Vec::new();
    let mut engines2: Vec<&mut dyn transcribe::ClipTranscriber> = vec![&mut apr, &mut cpp_mock];
    set::run_set_with_engines(text_score, &text_args, &mut engines2, &mut text_out)
        .expect("compare text");
    let text = String::from_utf8(text_out).expect("utf8");
    assert!(text.contains("=== ENGINE: whisper-apr ==="), "{text}");
    assert!(text.contains("=== ENGINE: whisper.cpp ==="), "{text}");
    assert!(text.contains("bin_sha256=aaaaaaaaaaaa"), "{text}");
    assert!(text.contains("bin_sha256=cccccccccccc"), "{text}");
    assert!(
        text.contains("settings=greedy(bs=1,bo=1,nf=true,lang=en)"),
        "{text}"
    );
}
