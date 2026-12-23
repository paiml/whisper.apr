//! Streaming session push seam tests (step a).

#![allow(clippy::expect_used)]

use crate::audio::{StreamingConfig, StreamingProcessor};
use crate::core_generated::{drain_streaming, push_streaming_audio, StreamingPushState};
use crate::{PartialTranscriptionResult, WhisperError};

const RATE: usize = 16_000;
const FRAME: usize = 480;

fn session(chunk: f32, buf: f32) -> (StreamingProcessor, StreamingPushState) {
    let mut cfg = StreamingConfig::custom_latency(chunk, 0.0, 0, buf).without_vad();
    cfg.input_sample_rate = RATE as u32;
    (StreamingProcessor::new(cfg), StreamingPushState::default())
}

fn partial(text: &str, is_final: bool) -> PartialTranscriptionResult {
    PartialTranscriptionResult {
        text: text.to_string(),
        language: "en".to_string(),
        is_final,
        confidence: 1.0,
        duration_secs: 0.0,
        processing_time_secs: 0.0,
    }
}

#[test]
fn full_chunk_is_decoded_as_final_by_push() {
    let (mut proc, mut state) = session(1.5, 10.0);
    let (audio, mut calls) = (vec![0.5_f32; 24_000], Vec::new());
    let res = push_streaming_audio(&mut proc, &mut state, &audio, |c, is_final| {
        calls.push((c.len(), is_final));
        Ok(partial("chunk", is_final))
    })
    .expect("push")
    .expect("push must return completed chunk");
    assert_eq!(calls, [(24_000, true)]);
    assert!(res.is_final && res.text == "chunk" && !proc.has_chunk());
}

#[test]
fn audio_pushed_after_full_chunk_is_not_lost() {
    const MARKER: f32 = 0.75;
    let (mut proc, mut state) = session(1.5, 10.0);
    let (mut first, second) = (vec![0.25_f32; 24_000], vec![MARKER; 11_200]);
    first.resize(28_800, MARKER);
    let count = |xs: &[f32]| xs.iter().filter(|&&s| s == MARKER).count();
    let mut kept = 0_usize;
    for slice in [&first[..], &second[..]] {
        push_streaming_audio(&mut proc, &mut state, slice, |c, is_final| {
            kept += if is_final { count(c) } else { 0 };
            Ok(partial("ok", is_final))
        })
        .expect("push");
    }
    kept += proc.flush().map_or(0, |tail| count(&tail));
    assert!(kept <= 16_000 && 16_000 - kept < FRAME, "kept {kept}");
}

#[test]
fn one_push_completing_several_chunks_returns_all_texts_in_order() {
    let (mut proc, mut state) = session(1.5, 10.0);
    let (mut audio, mut seen) = (vec![0.25_f32; 24_000], Vec::new());
    audio.resize(48_000, 0.5);
    audio.resize(72_000, 0.75);
    let res = push_streaming_audio(&mut proc, &mut state, &audio, |c, is_final| {
        let label = ["?", "one", "two", "three"][(c[0] * 4.0) as usize];
        seen.push((label, is_final));
        Ok(partial(label, is_final))
    })
    .expect("push")
    .expect("push must return joined chunk texts");
    assert_eq!(seen, [("one", true), ("two", true), ("three", true)]);
    assert!(res.is_final && res.text == "one two three", "{res:?}");
}

#[test]
fn single_push_longer_than_input_buffer_loses_nothing() {
    let audio: Vec<f32> = (0..20 * RATE)
        .map(|i| (i / RATE + 1) as f32 / 32.0)
        .collect();
    for chunk_secs in [3.0_f32, 9.0] {
        let (mut proc, mut state) = session(chunk_secs, 5.0);
        let mut seen = Vec::new();
        let out = push_streaming_audio(&mut proc, &mut state, &audio, |c, is_final| {
            if is_final {
                seen.extend_from_slice(c);
            }
            Ok(partial("ok", is_final))
        })
        .expect("push");
        seen.extend(proc.flush().into_iter().flatten().take_while(|&s| s != 0.0));
        assert!(seen.len() <= audio.len() && audio.len() - seen.len() < FRAME);
        assert_eq!(seen.as_slice(), &audio[..seen.len()], "{chunk_secs}");
        assert!(out.expect("20 s push must emit final chunks").is_final);
    }
}

#[test]
fn kept_texts_and_unfed_audio_survive_a_decode_error() {
    let step = core::cell::Cell::new(0_usize);
    let decode = |c: &[f32], is_final: bool| {
        step.set(step.get() + 1);
        if step.get() == 2 {
            return Err(WhisperError::Inference("boom".into()));
        }
        let mut r = partial(&format!("k{}", (c[0] * 4.0).round() as u32), is_final);
        (r.duration_secs, r.processing_time_secs) = (3.0, 0.1);
        Ok(r)
    };
    let (mut proc, mut state) = session(3.0, 5.0);
    let audio: Vec<f32> = (0..192_000)
        .map(|i| (i / 48_000 + 1) as f32 / 4.0)
        .collect();
    assert!(push_streaming_audio(&mut proc, &mut state, &audio, &decode).is_err());
    let res = push_streaming_audio(&mut proc, &mut state, &[], &decode)
        .expect("push")
        .expect("kept text and remaining chunks");
    assert!(res.is_final && res.text == "k1 k3 k4", "{res:?}");
    assert!((res.duration_secs - 9.0).abs() + (res.processing_time_secs - 0.3).abs() < 1e-3);
    step.set(0);
    assert!(push_streaming_audio(&mut proc, &mut state, &audio[..96_000], &decode).is_err());
    let flushed = drain_streaming(&mut proc, &mut state, &[], true, &decode)
        .expect("flush")
        .expect("kept text on flush");
    assert!(flushed.is_final && flushed.text == "k1", "{flushed:?}");
}

#[test]
fn partial_decode_error_loses_no_audio() {
    let (mut proc, mut state) = session(3.0, 5.0);
    proc.set_partial_threshold(1.0);
    let half = vec![0.5_f32; 24_000];
    let err = push_streaming_audio(&mut proc, &mut state, &half, |_, is_final| {
        assert!(!is_final);
        Err(WhisperError::Inference("partial boom".into()))
    });
    assert!(err.is_err() && state.last_partial_text.is_empty());
    let mut got_len = 0;
    let res = push_streaming_audio(&mut proc, &mut state, &half, |c, is_final| {
        got_len = c.len();
        Ok(partial("full", is_final))
    })
    .expect("push")
    .expect("completed chunk");
    assert!(res.is_final && res.text == "full" && got_len == 48_000);
}
