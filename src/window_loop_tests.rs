//! The window loop `transcribe_windows`, which `WhisperApr::transcribe` and
//! `WhisperCuda::transcribe_gpu` call (contract
//! `whisper-chunk-advance-v1`, FALSIFY-CHUNKGAP-002, 007, 008, 009, 010, 011 and 012).
//!
//! No model is loaded. The audio carries its own sample index, so the stand-in
//! decoder below knows which window it was handed and can answer the way
//! Whisper does: it closes the sentences that end inside the window and stops.

use crate::decode_stats::{DecodedWindow, WindowStats};
use crate::{Segment, TranscribeOptions, TranscriptionResult, WhisperApr, WhisperError};

const RATE: f32 = 16_000.0;

/// `(start, end, text)` in seconds. Sentences run across 30 s and 60 s, where a
/// loop with a constant stride cuts them.
const SPEECH: &[(f32, f32, &str)] = &[
    (0.5, 9.0, "alpha"),
    (9.5, 18.0, "bravo"),
    (18.5, 26.0, "charlie"),
    (26.0, 33.0, "delta"),
    (33.5, 42.0, "echo"),
    (42.5, 52.5, "foxtrot"),
    (52.5, 61.0, "golf"),
    (61.5, 69.0, "hotel"),
];

fn audio(secs: usize) -> Vec<f32> {
    (0..secs * 16_000).map(|i| i as f32).collect()
}

fn result(segments: Vec<Segment>) -> TranscriptionResult {
    TranscriptionResult {
        text: segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        language: "en".to_string(),
        segments,
        profiling: None,
    }
}

/// Every sentence that starts and ends inside the window, in window-local time.
fn closed_sentences(window: &[f32]) -> TranscriptionResult {
    let from = window[0] / RATE;
    let to = from + window.len() as f32 / RATE;
    result(
        SPEECH
            .iter()
            .filter(|&&(start, end, _)| start >= from - 0.01 && end <= to)
            .map(|&(start, end, text)| Segment {
                start: (start - from).max(0.0),
                end: end - from,
                text: text.to_string(),
                tokens: vec![],
                words: Vec::new(),
            })
            .collect(),
    )
}

/// FALSIFY-CHUNKGAP-007 — a sentence that runs across a window edge is decoded
/// again by the next window. A constant 30 s stride loses "delta" and "golf".
#[test]
fn no_sentence_is_lost_at_a_window_edge() {
    let out =
        WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |window, _| {
            Ok(closed_sentences(window))
        })
        .expect("the stand-in decoder never fails");

    let want: Vec<&str> = SPEECH.iter().map(|s| s.2).collect();
    let cues: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(cues, want, "every sentence once, in order");
    assert_eq!(out.text, want.join(" "), "the text agrees with the cues");
    for (cue, &(start, end, text)) in out.segments.iter().zip(SPEECH) {
        assert!(
            (cue.start - start).abs() < 0.01 && (cue.end - end).abs() < 0.01,
            "{text}: cue {:.2}..{:.2}, spoken {start:.2}..{end:.2}",
            cue.start,
            cue.end
        );
    }
}

/// FALSIFY-CHUNKGAP-008 — the model can claim 30 s of speech inside a 2 s tail.
/// No cue may end after the audio does.
#[test]
fn no_cue_ends_after_the_audio() {
    let out =
        WhisperApr::transcribe_windows(&audio(32), &TranscribeOptions::default(), |window, _| {
            Ok(result(vec![Segment {
                start: 0.0,
                end: 30.0,
                text: format!("from {:.0}", window[0] / RATE),
                tokens: vec![],
                words: Vec::new(),
            }]))
        })
        .expect("the stand-in decoder never fails");

    assert!(!out.segments.is_empty());
    for cue in &out.segments {
        assert!(cue.end <= 32.0 + 1e-3, "cue ends at {:.2} of 32 s", cue.end);
    }
}

/// FALSIFY-CHUNKGAP-008, audio of one window: a cue that starts after the end is
/// dropped and one that crosses it is cut.
#[test]
fn no_cue_ends_after_a_short_recording() {
    let cue = |start, end| Segment {
        start,
        end,
        text: "a".to_string(),
        tokens: vec![],
        words: Vec::new(),
    };
    let out = WhisperApr::transcribe_windows(&audio(2), &TranscribeOptions::default(), |_, _| {
        Ok(result(vec![cue(0.0, 30.0), cue(20.0, 30.0)]))
    })
    .expect("the stand-in decoder never fails");
    assert_eq!(out.segments.len(), 1, "{:?}", out.segments);
    assert_eq!(out.text, "a", "the text has the words of the kept cue only");
    assert!((out.segments[0].end - 2.0).abs() < 1e-3);
}

/// The caller's options reach every window, and each window fits the encoder.
#[test]
fn every_window_gets_the_options_and_fits_the_encoder() {
    let options = TranscribeOptions {
        hotwords: vec!["trueno".to_string()],
        repetition_penalty: true,
        ..TranscribeOptions::default()
    };
    let mut windows = 0;
    WhisperApr::transcribe_windows(&audio(70), &options, |window, opts| {
        windows += 1;
        assert!(window.len() <= 30 * 16_000);
        assert_eq!(opts.language.as_deref(), Some("en"));
        assert_eq!(opts.hotwords, ["trueno"]);
        assert!(opts.repetition_penalty);
        Ok(closed_sentences(window))
    })
    .expect("the stand-in decoder never fails");
    assert!(windows >= 3, "70 s needs at least 3 windows, ran {windows}");
}

/// One word per second, named after the second it is spoken in: "s0 s1 .. s69".
/// A second that is decoded twice or never shows up in the text.
fn words_in(window: &[f32]) -> Vec<String> {
    let from = (window[0] / RATE).round() as usize;
    (from..from + window.len() / 16_000)
        .map(|s| format!("s{s}"))
        .collect()
}

fn assert_every_second_once(out: &TranscriptionResult, secs: usize) {
    let want: Vec<String> = (0..secs).map(|s| format!("s{s}")).collect();
    assert_eq!(out.text, want.join(" "), "text");
    let cues: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(cues.join(" "), want.join(" "), "cues");
    for pair in out.segments.windows(2) {
        assert!(pair[1].start >= pair[0].end - 0.01, "{pair:?} overlap");
    }
}

/// FALSIFY-CHUNKGAP-011 — a decode without timestamps (Moonshine models) has no
/// cue boundary to start again from, so its whole window is taken and the next
/// window starts where it ended (up to the 0.5 s tail guard). A 25 s advance says s25..s29 twice.
#[test]
fn an_untimed_decode_says_every_second_once() {
    for secs in [20, 31, 70] {
        let out = WhisperApr::transcribe_windows(
            &audio(secs),
            &TranscribeOptions::default(),
            |window, _| {
                Ok(TranscriptionResult {
                    text: words_in(window).join(" "),
                    ..result(vec![])
                })
            },
        )
        .expect("the stand-in decoder never fails");
        assert_every_second_once(&out, secs);
    }
}

/// FALSIFY-CHUNKGAP-011, with timestamps: one cue that runs to the window edge is
/// kept, so none of it may be decoded again.
#[test]
fn a_cue_kept_to_the_window_edge_is_said_once() {
    let out =
        WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |window, _| {
            Ok(result(vec![Segment {
                start: 0.0,
                end: window.len() as f32 / RATE,
                text: words_in(window).join(" "),
                tokens: vec![],
                words: Vec::new(),
            }]))
        })
        .expect("the stand-in decoder never fails");
    assert_every_second_once(&out, 70);
}

/// FALSIFY-CHUNKGAP-012 — a last cue that ends between 25 s and 29 s is kept, so the
/// next window starts at its end. With the advance capped at 25 s the last words of
/// the window were decoded and emitted a second time.
#[test]
fn a_kept_cue_is_not_decoded_again() {
    for cue_secs in [24, 25, 26, 27, 28, 29] {
        let out =
            WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |w, _| {
                let heard = &w[..w.len().min(cue_secs * RATE as usize)];
                Ok(result(vec![Segment {
                    start: 0.0,
                    end: heard.len() as f32 / RATE,
                    text: words_in(heard).join(" "),
                    tokens: vec![],
                    words: Vec::new(),
                }]))
            })
            .expect("the stand-in decoder never fails");
        assert_every_second_once(&out, 70);
    }
}

/// FALSIFY-CHUNKGAP-002 — every window starts after the one before it, also when the
/// last kept cue ends at or next to the window start and when nothing is heard.
#[test]
fn every_window_moves_the_loop_forward() {
    let cue = |start, end| Segment {
        start,
        end,
        text: "a".to_string(),
        tokens: vec![],
        words: Vec::new(),
    };
    // (the cues of every window, the most windows 70 s may take)
    for (heard, most) in [
        (vec![], 3),
        (vec![cue(0.0, 0.0)], 3),
        (vec![cue(0.0, 0.06)], 70),
        (vec![cue(0.0, 0.3), cue(0.3, 30.0)], 70),
    ] {
        let mut starts: Vec<f32> = Vec::new();
        WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |w, _| {
            starts.push(w[0]);
            assert!(starts.len() <= most, "{heard:?}: {starts:?}");
            Ok(result(heard.clone()))
        })
        .expect("the stand-in decoder never fails");
        assert!(starts.windows(2).all(|s| s[0] < s[1]), "{starts:?}");
        assert!(
            starts.last().is_some_and(|&s| s >= 40.0 * RATE),
            "stopped early"
        );
    }
}

/// The loop ends when a cue is kept to the edge and a tail of under a second with no
/// speech follows. An advance of "what was covered" alone would be zero there.
#[test]
fn a_silent_short_tail_ends_the_loop() {
    let recording = &audio(31)[..(30.7 * RATE) as usize];
    let mut windows = 0;
    let out = WhisperApr::transcribe_windows(recording, &TranscribeOptions::default(), |w, _| {
        windows += 1;
        assert!(windows < 10, "the loop does not end");
        if w[0] > 0.0 {
            return Ok(result(vec![]));
        }
        Ok(result(vec![Segment {
            start: 0.0,
            end: 30.0,
            text: words_in(w).join(" "),
            tokens: vec![],
            words: Vec::new(),
        }]))
    })
    .expect("the stand-in decoder never fails");
    assert_every_second_once(&out, 30);
}

/// Both pipelines get their segments here: a decode without timestamps has none,
/// and the window loop makes the cues.
#[test]
fn a_decode_without_timestamps_has_no_segments() {
    let decode = |_: &[u32]| Some("words".to_string());
    let specials = crate::tokenizer::special_tokens::SpecialTokens::multilingual();
    assert!(WhisperApr::segments_from_tokens(&[100, 101], &specials, decode).is_empty());
    let ts = specials.timestamp_base;
    assert_eq!(
        WhisperApr::segments_from_tokens(&[ts, 100, ts + 50], &specials, decode).len(),
        1
    );
}

/// FALSIFY-CHUNKGAP-009 — a failed window fails the run. Returning what the
/// other windows produced would be a transcript with a silent hole.
#[test]
fn a_failed_window_fails_the_run() {
    let mut windows = 0;
    let out =
        WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |window, _| {
            windows += 1;
            if windows == 2 {
                return Err(WhisperError::Inference("window 2".to_string()));
            }
            Ok(closed_sentences(window))
        });
    assert!(out.is_err());
    assert_eq!(windows, 2, "no window runs after the failure");
}

/// FALSIFY-CHUNKGAP-010 — the CUDA pipeline had its own copy of the loop, so the
/// fix for issue #84 never reached it. It needs a GPU to run, which CI does not
/// have, so this reads the source: the one-window decoder is named twice, at its
/// definition and in the closure given to the shared loop. A second loop has to
/// name it a third time, whatever it calls its variables.
#[test]
fn the_cuda_pipeline_uses_the_shared_window_loop() {
    let source = include_str!("cuda/impl_generated.rs");
    assert!(
        source.contains("WhisperApr::transcribe_windows("),
        "the CUDA pipeline does not call the shared window loop"
    );
    assert!(
        !source.contains("offset += "),
        "the CUDA pipeline advances an audio offset itself"
    );
    const ONE_WINDOW: &str = "transcribe_gpu_single_chunk";
    let code: String = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        code.matches(ONE_WINDOW).count(),
        2,
        "{ONE_WINDOW}: expected its definition and one call"
    );

    let (_, arguments) = code
        .split_once("WhisperApr::transcribe_windows(")
        .expect("the CUDA pipeline does not call the shared window loop");
    let mut depth = 1;
    let end = arguments
        .find(|c| {
            depth += i32::from(c == '(') - i32::from(c == ')');
            depth == 0
        })
        .expect("the call to the shared window loop is not closed");
    assert!(
        arguments[..end].contains(ONE_WINDOW),
        "the one call of {ONE_WINDOW} is not in the shared loop's closure"
    );
}

/// The words of `window`, with made-up numbers from the decoder.
fn measured(window: &[f32], no_speech_prob: f32, avg_logprob: f32) -> DecodedWindow {
    let result = TranscriptionResult {
        text: words_in(window).join(" "),
        ..result(vec![])
    };
    let stats = WindowStats {
        no_speech_prob: Some(no_speech_prob),
        avg_logprob: Some(avg_logprob),
    };
    DecodedWindow {
        result,
        stats,
        single_timestamp_ending: false,
    }
}

/// #187 — a silent start and a silent tail give no words, and the loop moves on
/// by the whole window.
#[test]
fn a_silent_start_and_tail_give_no_words() {
    let mut starts = Vec::new();
    let out = WhisperApr::transcribe_windows(&audio(70), &TranscribeOptions::default(), |w, _| {
        let from = (w[0] / RATE) as usize;
        starts.push(from);
        let prob = if from == 30 { 0.1 } else { 0.9 };
        Ok(measured(w, prob, -1.5))
    })
    .expect("the stand-in decoder never fails");
    let spoken: Vec<String> = (30..60).map(|s| format!("s{s}")).collect();
    assert_eq!(out.text, spoken.join(" "));
    assert_eq!(starts, [0, 30, 60]);
    assert!(out
        .segments
        .iter()
        .all(|s| s.start >= 30.0 && s.end <= 60.0));
}

/// #187 — on one short window: confident (quiet) speech is kept whatever the
/// probability says, and the caller's threshold changes the result.
#[test]
fn the_no_speech_rule_needs_both_numbers_and_takes_the_threshold() {
    let words = |thold, prob, avg| {
        let options = TranscribeOptions {
            no_speech_thold: thold,
            ..TranscribeOptions::default()
        };
        WhisperApr::transcribe_windows(&audio(2), &options, |w, _| Ok(measured(w, prob, avg)))
            .expect("the stand-in decoder never fails")
            .text
    };
    assert_eq!(words(None, 0.9, -0.5), "s0 s1", "quiet speech");
    assert_eq!(words(None, 0.5, -1.5), "s0 s1", "under 0.6");
    assert_eq!(words(None, 0.7, -1.5), "");
    assert_eq!(words(Some(0.8), 0.7, -1.5), "s0 s1");
    assert_eq!(words(Some(0.4), 0.5, -1.5), "");
}

/// #187 — silent window with timed segments clears segments, silent middle
/// window between spoken windows advances cleanly, all-silent yields empty,
/// and invalid no_speech_thold fails closed.
#[test]
fn silent_middle_window_clears_timed_segments_and_invalid_thold_errors() {
    // 85s: spoken 0-29s (advances to 29s), silent 29-59s (with hallucinated timed segment,
    // clears segments and advances 30s to 59s), spoken 59-85s
    let mut starts = Vec::new();
    let out = WhisperApr::transcribe_windows(&audio(85), &TranscribeOptions::default(), |w, _| {
        let from = (w[0] / RATE) as usize;
        starts.push(from);
        let seg = Segment {
            start: 0.0,
            end: (w.len() as f32 / RATE).min(29.0),
            text: format!("w{from}"),
            tokens: vec![],
            words: Vec::new(),
        };
        let prob = if from == 29 { 0.95 } else { 0.1 };
        Ok(DecodedWindow {
            result: result(vec![seg]),
            stats: WindowStats {
                no_speech_prob: Some(prob),
                avg_logprob: Some(-1.5),
            },
            single_timestamp_ending: false,
        })
    })
    .expect("valid threshold");
    assert_eq!(out.text, "w0 w59");
    assert_eq!(out.segments.len(), 2);
    assert_eq!(starts, [0, 29, 59]);

    // All-silent multi-window audio yields empty text and segments
    let all_silent =
        WhisperApr::transcribe_windows(&audio(65), &TranscribeOptions::default(), |w, _| {
            Ok(measured(w, 0.95, -1.5))
        })
        .expect("all silent");
    assert!(all_silent.text.is_empty() && all_silent.segments.is_empty());

    // Invalid thresholds fail closed before decoding
    for bad in [f32::NAN, -0.1, 1.1, f32::INFINITY, f32::NEG_INFINITY] {
        let opts = TranscribeOptions {
            no_speech_thold: Some(bad),
            ..TranscribeOptions::default()
        };
        assert!(
            WhisperApr::transcribe_windows(&audio(2), &opts, |w, _| Ok(measured(w, 0.9, -1.5)))
                .is_err(),
            "expected error for {bad}"
        );
    }
}

#[test]
fn a_tail_under_half_a_second_is_skipped() {
    let (buf, opts, mut base) = (audio(31), TranscribeOptions::default(), result(vec![]));
    base.text = "speech".into();
    for (secs, want) in [(30.4, 1), (30.6, 2)] {
        let mut calls = 0;
        let r = WhisperApr::transcribe_windows(&buf[..(secs * RATE) as usize], &opts, |_, _| {
            calls += 1;
            Ok(base.clone())
        });
        assert!(r.is_ok() && calls == want, "{secs}s: {calls}");
    }
}

/// One window of audio: the text stays as the model wrote it when every cue is kept.
#[test]
fn a_short_recording_keeps_the_text_of_the_model() {
    let said = "It costs 3.5 dollars.";
    let options = TranscribeOptions::default();
    let out = WhisperApr::transcribe_windows(&audio(15), &options, |_, _| {
        Ok(TranscriptionResult {
            text: said.to_string(),
            ..result(vec![])
        })
    })
    .expect("the stand-in decoder never fails");
    assert_eq!(out.text, said);
}

/// More than one window without times: the text of each window goes through the cues.
#[test]
fn a_long_untimed_recording_keeps_numbers_and_domains_whole() {
    let said = "It costs 3.5 dollars. See example.com today.";
    let options = TranscribeOptions::default();
    let out = WhisperApr::transcribe_windows(&audio(35), &options, |window, _| {
        let text = if window[0] == 0.0 { said } else { "" };
        Ok(TranscriptionResult {
            text: text.to_string(),
            ..result(vec![])
        })
    })
    .expect("the stand-in decoder never fails");
    assert_eq!(out.text, said);
    let cues: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(cues, ["It costs 3.5 dollars.", "See example.com today."]);
}

/// #229 — Over-30 s Chinese/Japanese recording WITHOUT time marks: cues split on
/// `。`/`！`/`？` (keeping `」`/`』`/`”`/`）`) and joined text adds no spaces.
#[test]
fn long_cjk_untimed_recording_splits_fullwidth_and_adds_no_spaces() {
    let options = TranscribeOptions::default();
    let w1 = "今日は晴れです。「本当？」そうです！";
    let w2 = "明日も晴れです。（確定。）";
    let mut call = 0usize;
    let out = WhisperApr::transcribe_windows(&audio(65), &options, |_, _| {
        call += 1;
        let text = match call {
            1 => w1,
            2 => w2,
            _ => "",
        };
        Ok(TranscriptionResult {
            text: text.to_string(),
            ..result(vec![])
        })
    })
    .expect("the stand-in decoder never fails");
    let cues: Vec<&str> = out.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(
        cues,
        [
            "今日は晴れです。",
            "「本当？」",
            "そうです！",
            "明日も晴れです。",
            "（確定。）"
        ]
    );
    assert_eq!(
        out.text,
        "今日は晴れです。「本当？」そうです！明日も晴れです。（確定。）"
    );
}

/// #229 — Over-30 s Chinese/Japanese recording WITH time marks: joined text
/// preserves exact model output with zero added spaces, while English keeps spaces.
#[test]
fn long_cjk_timed_recording_joins_without_spaces_and_english_keeps_spaces() {
    let seg = |start, end, text: &str| Segment {
        start,
        end,
        text: text.to_string(),
        tokens: vec![],
        words: Vec::new(),
    };
    let options = TranscribeOptions::default();
    let mut call = 0usize;
    let cjk = WhisperApr::transcribe_windows(&audio(65), &options, |_, _| {
        call += 1;
        let segs = match call {
            1 => vec![seg(0.0, 14.0, "第一句。"), seg(14.0, 28.0, "第二句！")],
            2 => vec![seg(0.0, 15.0, "「第三句？」"), seg(15.0, 25.0, "第四句。")],
            _ => vec![],
        };
        Ok(result(segs))
    })
    .expect("the stand-in decoder never fails");
    assert_eq!(cjk.text, "第一句。第二句！「第三句？」第四句。");

    let mut en_call = 0usize;
    let en = WhisperApr::transcribe_windows(&audio(65), &options, |_, _| {
        en_call += 1;
        let segs = match en_call {
            1 => vec![
                seg(0.0, 14.0, "First sentence."),
                seg(14.0, 28.0, "Second one."),
            ],
            2 => vec![
                seg(0.0, 15.0, "Third sentence."),
                seg(15.0, 25.0, "Fourth one."),
            ],
            _ => vec![],
        };
        Ok(result(segs))
    })
    .expect("the stand-in decoder never fails");
    assert_eq!(
        en.text,
        "First sentence. Second one. Third sentence. Fourth one."
    );
}

fn timed_window(end: f32, text: &str, single: bool) -> DecodedWindow {
    let mut w = DecodedWindow::from(result(vec![Segment {
        start: 0.0,
        end,
        text: text.to_string(),
        tokens: vec![],
        words: Vec::new(),
    }]));
    w.single_timestamp_ending = single;
    w
}

/// Run `28.40 s + tail_cs * 0.01 s`: window 1 ends at 28.40 s, window 2 at `mark_secs`.
fn last_window(tail_cs: usize, mark_secs: f32, single: bool) -> (usize, String) {
    let recording = &audio(60)[..(2840 + tail_cs) * 160];
    let mut windows = 0;
    let out = WhisperApr::transcribe_windows(recording, &TranscribeOptions::default(), |w, _| {
        windows += 1;
        let (end, text) = match windows {
            1 => (28.40, "a"),
            2 => (mark_secs, "b"),
            _ => (w.len() as f32 / RATE, "c"),
        };
        Ok(timed_window(end, text, single))
    })
    .expect("the stand-in decoder never fails");
    (windows, out.text)
}

#[test]
fn single_timestamp_ending_under_one_second_on_last_window_stops() {
    assert_eq!(last_window(1196, 11.36, true), (2, String::from("a b")));
}

#[test]
fn a_rest_of_exactly_one_second_is_still_decoded() {
    assert_eq!(last_window(1196, 10.96, true), (3, String::from("a b c")));
    assert_eq!(last_window(1236, 11.36, true), (3, String::from("a b c")));
}

#[test]
fn a_thirteen_second_rest_after_one_mark_is_still_decoded() {
    assert_eq!(last_window(3000, 17.0, true), (3, String::from("a b c")));
}

#[test]
fn two_closing_marks_still_decode_a_short_rest() {
    assert_eq!(last_window(1196, 11.36, false), (3, String::from("a b c")));
}

#[test]
fn a_short_rest_in_a_non_final_window_is_still_decoded() {
    let mut starts = Vec::new();
    let out = WhisperApr::transcribe_windows(&audio(45), &TranscribeOptions::default(), |w, _| {
        starts.push(w[0] / RATE);
        let (end, text) = match starts.len() {
            1 => (29.40, "first"),
            _ => (w.len() as f32 / RATE, "second"),
        };
        Ok(timed_window(end, text, true))
    })
    .expect("the stand-in decoder never fails");
    assert_eq!((starts.len(), out.text.as_str()), (2, "first second"));
    assert!((starts[1] - 29.40).abs() < 1e-3, "{starts:?}");
}

#[test]
fn an_untimed_window_still_decodes_a_short_rest() {
    let recording = &audio(31)[..3060 * 160];
    let mut windows = 0;
    let out = WhisperApr::transcribe_windows(recording, &TranscribeOptions::default(), |_, _| {
        windows += 1;
        let mut out = result(vec![]);
        out.text = String::from(if windows == 1 { "first" } else { "tail" });
        Ok(out)
    })
    .expect("the stand-in decoder never fails");
    assert_eq!((windows, out.text.as_str()), (2, "first tail"));
}

#[test]
fn both_pipelines_set_single_timestamp_ending() {
    const CALL: &str = "decode_stats::single_timestamp_ending(";
    let cpu = include_str!("core_generated.rs");
    let cuda = include_str!("cuda/impl_generated.rs");
    for (name, source, header) in [
        ("CPU", cpu, "fn transcribe_single_chunk("),
        ("CUDA", cuda, "fn transcribe_gpu_single_chunk("),
    ] {
        let (_, rest) = source.split_once(header).expect(name);
        let (body, _) = rest.split_once("\n    }\n").expect(name);
        let code: String = body
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(code.contains(CALL), "{name}");
        assert!(!code.contains("single_timestamp_ending: false"), "{name}");
        assert!(!code.contains("single_timestamp_ending: true"), "{name}");
    }
}

#[test]
fn non_final_advance_truncates_covered_samples_as_before() {
    let mut starts = Vec::new();
    WhisperApr::transcribe_windows(&audio(40), &TranscribeOptions::default(), |w, _| {
        starts.push(w[0] as usize);
        let end = if starts.len() == 1 { 16.38 } else { 30.0 };
        Ok(timed_window(end, "a", false))
    })
    .expect("the stand-in decoder never fails");
    assert_eq!(starts, [0, 262_079]);
}

/// Normalized active-speech PCM (`[-0.1, 0.1]`, RMS ~0.0707 >> 0.005) for `#204` tests.
fn active_audio(secs: usize) -> Vec<f32> {
    (0..secs * 16_000)
        .map(|i| 0.1 * ((i as f32) * 0.05).sin())
        .collect()
}

/// #204 — a 30 s active-speech window that emits one sparse cue to the window edge
/// is retried once on a 20 s window and recovers the passage.
#[test]
fn sparse_window_is_retried_and_recovers_passage() {
    let pcm = active_audio(65);
    let mut calls: Vec<usize> = Vec::new();
    let out = WhisperApr::transcribe_windows(&pcm, &TranscribeOptions::default(), |w, _| {
        calls.push(w.len());
        let secs = w.len() as f32 / RATE;
        if calls.len() == 1 {
            // 30 s decode stops early: 5 words claiming 29.98 s
            assert_eq!(w.len(), 30 * 16_000);
            return Ok(result(vec![Segment {
                start: 0.0,
                end: 29.98,
                text: "The letter ran as follows.".to_string(),
                tokens: vec![],
                words: Vec::new(),
            }]));
        }
        if calls.len() == 2 {
            // Bounded 20 s retry recovers the passage
            assert_eq!(w.len(), 20 * 16_000);
            return Ok(result(vec![
                Segment {
                    start: 0.0,
                    end: 9.0,
                    text: "The letter ran as follows and continued with many spoken words here."
                        .to_string(),
                    tokens: vec![],
                    words: Vec::new(),
                },
                Segment {
                    start: 9.0,
                    end: 18.0,
                    text: "Every sentence in the passage was recovered cleanly without loss."
                        .to_string(),
                    tokens: vec![],
                    words: Vec::new(),
                },
            ]));
        }
        // Subsequent windows decode normally at >= 1 word/sec
        let words: Vec<String> = (0..(secs as usize).max(1))
            .map(|i| format!("w{}_{i}", calls.len()))
            .collect();
        Ok(result(vec![Segment {
            start: 0.0,
            end: secs,
            text: words.join(" "),
            tokens: vec![],
            words: Vec::new(),
        }]))
    })
    .expect("stand-in decoder never fails");

    assert!(
        out.text
            .contains("Every sentence in the passage was recovered cleanly"),
        "expected recovered passage, got: {}",
        out.text
    );
    assert_eq!(calls[0], 30 * 16_000);
    assert_eq!(calls[1], 20 * 16_000);
    assert_eq!(
        calls.len(),
        4,
        "1 sparse + 1 retry + 2 remaining windows: {calls:?}"
    );
}

/// #204 — a normal active-speech window (>= 0.5 words/sec) is never retried.
#[test]
fn normal_window_is_not_retried() {
    let pcm = active_audio(65);
    let mut calls: Vec<usize> = Vec::new();
    let out = WhisperApr::transcribe_windows(&pcm, &TranscribeOptions::default(), |w, _| {
        calls.push(w.len());
        let secs = w.len() as f32 / RATE;
        let words: Vec<String> = (0..(secs as usize).max(1))
            .map(|i| format!("tok{}_{i}", calls.len()))
            .collect();
        Ok(result(vec![Segment {
            start: 0.0,
            end: secs,
            text: words.join(" "),
            tokens: vec![],
            words: Vec::new(),
        }]))
    })
    .expect("stand-in decoder never fails");

    assert_eq!(calls, [30 * 16_000, 30 * 16_000, 5 * 16_000]);
    assert!(out.text.contains("tok1_0") && out.text.contains("tok3_0"));
}

/// #204 — if the single 20 s retry is also sparse, the retry stops and the loop
/// moves on without looping or retrying a second time.
#[test]
fn second_sparse_answer_ends_retry() {
    let pcm = active_audio(65);
    let mut calls: Vec<usize> = Vec::new();
    let out = WhisperApr::transcribe_windows(&pcm, &TranscribeOptions::default(), |w, _| {
        calls.push(w.len());
        let secs = w.len() as f32 / RATE;
        Ok(result(vec![Segment {
            start: 0.0,
            end: secs,
            text: "The letter ran as follows.".to_string(),
            tokens: vec![],
            words: Vec::new(),
        }]))
    })
    .expect("stand-in decoder never fails");

    // Window 1 (30s) + 1 retry (20s), Window 2 (30s) + 1 retry (20s), Window 3 (5s, <=20s no retry)
    assert_eq!(
        calls,
        [
            30 * 16_000,
            20 * 16_000,
            30 * 16_000,
            20 * 16_000,
            5 * 16_000
        ]
    );
    assert!(out.text.contains("The letter ran as follows."));
}

/// #204 — a 30 s window with only 2 s of active speech and 28 s of silence is NOT
/// retried even when the cue spans 30 s with 5 words.
#[test]
fn sparse_window_with_mostly_silence_is_not_retried() {
    let mut pcm = vec![0.0_f32; 65 * 16_000];
    for (i, sample) in pcm[..2 * 16_000].iter_mut().enumerate() {
        *sample = 0.1 * ((i as f32) * 0.05).sin();
    }
    let mut calls: Vec<usize> = Vec::new();
    let _out = WhisperApr::transcribe_windows(&pcm, &TranscribeOptions::default(), |w, _| {
        calls.push(w.len());
        let secs = w.len() as f32 / RATE;
        Ok(result(vec![Segment {
            start: 0.0,
            end: secs,
            text: "The letter ran as follows.".to_string(),
            tokens: vec![],
            words: Vec::new(),
        }]))
    })
    .expect("stand-in decoder never fails");

    assert_eq!(calls, [30 * 16_000, 30 * 16_000, 5 * 16_000]);
}

/// #204 — standalone 30 s clip (`audio.len() == CHUNK_SAMPLES`, matching `--duration 30000`)
/// retries once on 20 s and decodes the remaining tail when sparse.
#[test]
fn standalone_30s_sparse_window_recovers_passage() {
    let pcm = active_audio(30);
    let mut calls: Vec<usize> = Vec::new();
    let out = WhisperApr::transcribe_windows(&pcm, &TranscribeOptions::default(), |w, _| {
        calls.push(w.len());
        match calls.len() {
            1 => Ok(result(vec![Segment {
                start: 0.0,
                end: 29.98,
                text: "The letter ran as follows.".to_string(),
                tokens: vec![],
                words: Vec::new(),
            }])),
            2 => Ok(result(vec![Segment {
                start: 0.0,
                end: 18.0,
                text: "The letter ran as follows and continued across the first eighteen seconds."
                    .to_string(),
                tokens: vec![],
                words: Vec::new(),
            }])),
            _ => Ok(result(vec![Segment {
                start: 0.0,
                end: w.len() as f32 / RATE,
                text: "Then the speaker finished the rest of the passage.".to_string(),
                tokens: vec![],
                words: Vec::new(),
            }])),
        }
    })
    .expect("stand-in decoder never fails");

    assert_eq!(
        calls.len(),
        3,
        "30s sparse + 20s retry + 12s tail: {calls:?}"
    );
    assert_eq!(calls[0], 30 * 16_000);
    assert_eq!(calls[1], 20 * 16_000);
    assert!(out.text.contains("first eighteen seconds"));
    assert!(out.text.contains("rest of the passage"));
}
