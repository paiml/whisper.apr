//! Streaming session push seam tests (step a).

#![allow(clippy::expect_used)]

use crate::audio::{StreamingConfig, StreamingProcessor};
use crate::core_generated::{push_streaming_audio, StreamingPushState};
use crate::{PartialTranscriptionResult, WhisperResult};

const RATE: usize = 16_000;
const FRAME: usize = 480;

fn session(chunk_secs: f32, buffer_secs: f32) -> (StreamingProcessor, StreamingPushState) {
    let mut cfg = StreamingConfig::with_sample_rate(RATE as u32)
        .without_vad()
        .chunk_duration(chunk_secs)
        .chunk_overlap(0.0)
        .min_speech_duration_ms(0);
    cfg.buffer_duration = buffer_secs;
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
fn full_chunk_is_decoded_as_final_by_push() -> WhisperResult<()> {
    let (mut proc, mut state) = session(1.5, 10.0);
    let (audio, mut calls) = (vec![0.5_f32; 24_000], Vec::new());
    let out = push_streaming_audio(&mut proc, &mut state, &audio, |c, is_final| {
        calls.push((c.len(), is_final));
        Ok(partial("chunk", is_final))
    })?;
    assert_eq!(calls, [(24_000, true)]);
    let res = out.expect("push must return completed chunk");
    assert!(res.is_final && res.text == "chunk" && !proc.has_chunk());
    Ok(())
}

#[test]
fn audio_pushed_after_full_chunk_is_not_lost() -> WhisperResult<()> {
    const MARKER: f32 = 0.75;
    let (mut proc, mut state) = session(1.5, 10.0);
    let (mut first, second) = (vec![0.25_f32; 24_000], vec![MARKER; 11_200]);
    first.resize(28_800, MARKER);
    let count = |xs: &[f32]| {
        xs.iter()
            .filter(|s| s.to_bits() == MARKER.to_bits())
            .count()
    };
    let mut kept = 0_usize;
    for slice in [&first[..], &second[..]] {
        push_streaming_audio(&mut proc, &mut state, slice, |c, is_final| {
            kept += if is_final { count(c) } else { 0 };
            Ok(partial("ok", is_final))
        })?;
    }
    kept += proc.flush().map_or(0, |tail| count(&tail));
    assert!(
        kept <= 16_000 && 16_000 - kept < FRAME,
        "kept {kept} of 16000"
    );
    Ok(())
}

#[test]
fn one_push_completing_several_chunks_returns_all_texts_in_order() -> WhisperResult<()> {
    let (mut proc, mut state) = session(1.5, 10.0);
    let (mut audio, mut seen) = (vec![0.25_f32; 24_000], Vec::new());
    audio.resize(48_000, 0.5);
    audio.resize(72_000, 0.75);
    let out = push_streaming_audio(&mut proc, &mut state, &audio, |c, is_final| {
        let label = [(0.25_f32, "one"), (0.5, "two"), (0.75, "three")]
            .into_iter()
            .find(|&(v, _)| c.first().is_some_and(|s| s.to_bits() == v.to_bits()))
            .map_or("unknown", |(_, name)| name);
        seen.push((label, is_final));
        Ok(partial(label, is_final))
    })?;
    assert_eq!(seen, [("one", true), ("two", true), ("three", true)]);
    let res = out.expect("push must return joined chunk texts");
    assert!(res.is_final && res.text == "one two three", "{res:?}");
    Ok(())
}

#[test]
fn single_push_longer_than_input_buffer_loses_nothing() -> WhisperResult<()> {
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
        })?;
        seen.extend(proc.flush().into_iter().flatten().take_while(|&s| s != 0.0));
        assert!(seen.len() <= audio.len() && audio.len() - seen.len() < FRAME);
        assert_eq!(
            seen.as_slice(),
            &audio[..seen.len()],
            "chunk_secs={chunk_secs}"
        );
        assert!(out.expect("20 s push must emit final chunks").is_final);
    }
    Ok(())
}
