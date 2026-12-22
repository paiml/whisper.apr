use super::*;
use crate::cli::parity::levenshtein_distance;
use crate::cli::{run, Args, CliError, Command};
use clap::Parser;
use std::fs;
use std::path::PathBuf;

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
    let all_lost = WordErrors {
        lost: words,
        ..WordErrors::default()
    };
    assert_eq!(
        summary_line(ReferenceKind::Script, all_lost, words),
        format!("WER 100.0% against script text ({words} errors in {words} words: 0 substituted, {words} lost, 0 invented)")
    );
}

#[test]
fn summary_line_states_kind_rate_and_counts() {
    let errors = WordErrors {
        substituted: 1,
        lost: 1,
        invented: 0,
    };
    assert_eq!(
        summary_line(ReferenceKind::AgentCorrected, errors, 30),
        "WER 6.7% against agent-corrected text (2 errors in 30 words: 1 substituted, 1 lost, 0 invented)"
    );
}

fn split(reference: &str, scored: &str) -> WordErrors {
    count_word_errors(&normalize_words(reference), &normalize_words(scored))
}

#[test]
fn deleted_sentence_is_only_lost_words() {
    let errors = split(REF, SECOND);
    assert_eq!(
        errors,
        WordErrors {
            substituted: 0,
            lost: normalize_words(FIRST).len(),
            invented: 0,
        }
    );
}

#[test]
fn added_sentence_is_only_invented_words() {
    let hyp = format!("{REF} Extra words appear here now.");
    assert_eq!(
        split(REF, &hyp),
        WordErrors {
            substituted: 0,
            lost: 0,
            invented: 5,
        }
    );
}

#[test]
fn misspelt_word_is_one_substitution() {
    assert_eq!(
        split("the quick brown fox", "the quik brown fox"),
        WordErrors {
            substituted: 1,
            lost: 0,
            invented: 0,
        }
    );
}

#[test]
fn swapping_the_texts_swaps_lost_and_invented() {
    let forward = split("alpha beta gamma delta", "alpha beta xray");
    let backward = split("alpha beta xray", "alpha beta gamma delta");
    assert_eq!(
        forward,
        WordErrors {
            substituted: 1,
            lost: 1,
            invented: 0,
        }
    );
    assert_eq!(
        backward,
        WordErrors {
            substituted: 1,
            lost: 0,
            invented: 1,
        }
    );
}

#[test]
fn empty_scored_text_is_all_lost() {
    let words = normalize_words(REF).len();
    assert_eq!(
        split(REF, ""),
        WordErrors {
            substituted: 0,
            lost: words,
            invented: 0,
        }
    );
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
fn tie_prefers_the_alignment_with_fewer_substitutions() {
    // Two substitutions and one lost plus one invented both cost 2; the second has no substitution
    assert_eq!(
        split("a b", "b a"),
        WordErrors {
            substituted: 0,
            lost: 1,
            invented: 1,
        }
    );
}

#[test]
fn summary_line_with_split_is_printed_to_the_user() {
    let errors = split("one two three", "one four");
    assert_eq!(
        summary_line(ReferenceKind::HumanChecked, errors, 3),
        "WER 66.7% against human-checked text (2 errors in 3 words: 1 substituted, 1 lost, 0 invented)"
    );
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
fn srt_against_same_plain_text_is_zero() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\n[MUSIC]\nHello there.\n\n2\n00:00:02,000 --> 00:00:04,000\nGeneral Kenobi [Swoosh]\n";
    let plain = "Hello there. General Kenobi";
    let from_srt = words_of(srt, true);
    assert_eq!(from_srt, normalize_words(plain));
    assert_eq!(levenshtein_distance(&words_of(plain, false), &from_srt), 0);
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
    .is_err());
    assert!(parse(&[
        "whisper-apr",
        "score",
        "-f",
        "a.srt",
        "--reference-kind",
        "script"
    ])
    .is_err());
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
    .is_err());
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
fn json_with_reference_is_refused() {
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
    assert!(matches!(run(args), Err(CliError::InvalidArgument(_))));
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
    assert!(run(args).expect("run").success);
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
