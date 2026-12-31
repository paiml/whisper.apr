//! Unit tests for streaming session VAD, pre-trigger buffering, short utterances,
//! and multi-chunk (>30s) audio preservation.

use crate::audio::{ProcessorState, StreamingConfig, StreamingProcessor, SAMPLE_RATE};
use crate::error::WhisperError;
use crate::vad::{VadConfig, VadEvent, VadState, VoiceActivityDetector};
use crate::StreamingSession;

/// Generate voiced speech-like sine waveform at 16 kHz.
///
/// For `freq_hz = 120.0`, ZCR is ~0.015 (< 0.05) and RMS is `amplitude / sqrt(2)`.
fn voiced_waveform(samples: usize, freq_hz: f32, amplitude: f32) -> Vec<f32> {
    let two_pi = 2.0 * core::f32::consts::PI;
    (0..samples)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            amplitude * (two_pi * freq_hz * t).sin()
        })
        .collect()
}

/// Compute RMS energy of a slice.
fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|&x| x * x).sum();
    (sum / samples.len() as f32).sqrt()
}

#[test]
fn test_223_vad_voiced_low_zcr_and_stable_noise_floor() {
    let mut vad = VoiceActivityDetector::new(VadConfig::default());

    // Precede speech with quiet background noise below threshold
    let quiet_bg: Vec<f32> = (0..480)
        .map(|i| if i % 2 == 0 { 0.0004 } else { -0.0004 })
        .collect();
    for _ in 0..20 {
        let ev = vad.process_frame(&quiet_bg);
        assert_eq!(ev, VadEvent::Continue);
        assert_eq!(vad.state(), VadState::Silence);
    }

    // 120 Hz voiced speech has ZCR ~0.015 (< 0.05) and RMS ~0.177
    let voiced_frame = voiced_waveform(480, 120.0, 0.25);
    let zcr = VoiceActivityDetector::zero_crossing_rate(&voiced_frame);
    let energy = VoiceActivityDetector::frame_energy(&voiced_frame);
    assert!(
        zcr > 0.0 && zcr < 0.05,
        "expected voiced ZCR in (0, 0.05), got {zcr}"
    );
    assert!(energy > 0.15, "expected speech energy > 0.15, got {energy}");

    let mut started = false;
    for _ in 0..50 {
        if vad.process_frame(&voiced_frame) == VadEvent::SpeechStart {
            started = true;
        }
    }
    assert!(
        started,
        "voiced speech with low ZCR must trigger SpeechStart"
    );
    assert_eq!(
        vad.state(),
        VadState::Speech,
        "noise floor must not climb onto sustained speech"
    );

    // Verify noise floor does not climb during onset frames (before min_speech_frames)
    let mut onset_vad = VoiceActivityDetector::new(VadConfig::default().with_min_speech_frames(5));
    for frame_idx in 0..5 {
        let ev = onset_vad.process_frame(&voiced_frame);
        if frame_idx < 4 {
            assert_eq!(ev, VadEvent::Continue);
        } else {
            assert_eq!(
                ev,
                VadEvent::SpeechStart,
                "5th onset frame must trigger SpeechStart without noise floor climb"
            );
        }
    }

    // Negative paths: NaN, empty, pure DC, and high-ZCR hiss are rejected
    assert!((VoiceActivityDetector::frame_energy(&[]) - 0.0).abs() < f32::EPSILON);
    assert!((VoiceActivityDetector::frame_energy(&[f32::NAN; 480]) - 0.0).abs() < f32::EPSILON);
    assert!(!vad.is_speech_frame(f32::NAN, 0.15));
    assert!(!vad.is_speech_frame(0.3, f32::NAN));
    assert!(!vad.is_speech_frame(0.3, 0.0));
    assert!(!vad.is_speech_frame(0.3, 0.35));
}

#[test]
fn test_223_short_utterance_and_pre_trigger_onset_preserved() {
    let config = StreamingConfig {
        input_sample_rate: SAMPLE_RATE,
        output_sample_rate: SAMPLE_RATE,
        ..Default::default()
    };

    // Part A: 1.2s utterance (< 2s) flushed directly preserves onset marker
    let mut processor = StreamingProcessor::new(config.clone());
    let mut utterance = voiced_waveform(4_800, 150.0, 0.40); // 0.3s loud onset
    utterance.extend(voiced_waveform(14_400, 150.0, 0.15)); // 0.9s body

    processor.push_audio(&utterance);
    processor.process();

    let flushed = processor
        .flush()
        .expect("1.2s utterance must not be discarded on flush");
    assert_eq!(flushed.len(), config.chunk_samples());

    // First 0.5s of flushed chunk must contain the 0.40 amplitude onset
    let onset_peak = flushed[..8_000]
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    assert!(
        onset_peak > 0.35,
        "pre-trigger lookback must retain speech onset (peak={onset_peak})"
    );

    // Part B: 1.2s utterance followed by 1.5s pause transitions to ChunkReady (not discarded)
    let mut pause_processor = StreamingProcessor::new(config);
    pause_processor.push_audio(&utterance);
    pause_processor.push_audio(&vec![0.0; 24_000]); // 1.5s silence
    pause_processor.process();

    assert_eq!(
        pause_processor.state(),
        ProcessorState::ChunkReady,
        "short speech followed by pause must become ChunkReady"
    );
    let chunk = pause_processor
        .get_chunk()
        .expect("short speech chunk must be retrievable after pause");
    assert!(rms(&chunk[..19_200]) > 0.05, "chunk must contain speech");
}

#[test]
fn test_223_pure_silence_returns_none() {
    let config = StreamingConfig {
        input_sample_rate: SAMPLE_RATE,
        output_sample_rate: SAMPLE_RATE,
        ..Default::default()
    };

    // All-zero silence
    let mut processor = StreamingProcessor::new(config.clone());
    processor.push_audio(&vec![0.0; SAMPLE_RATE as usize * 5]);
    processor.process();
    assert_eq!(processor.state(), ProcessorState::WaitingForSpeech);
    assert!(!processor.has_chunk());
    assert!(processor.get_chunk().is_none());
    assert!(processor.flush().is_none());

    // Very low noise floor below energy threshold
    let mut low_noise_processor = StreamingProcessor::new(config);
    let quiet: Vec<f32> = (0..SAMPLE_RATE as usize * 5)
        .map(|i| if i % 2 == 0 { 0.0002 } else { -0.0002 })
        .collect();
    low_noise_processor.push_audio(&quiet);
    low_noise_processor.process();
    assert_eq!(
        low_noise_processor.state(),
        ProcessorState::WaitingForSpeech
    );
    assert!(!low_noise_processor.has_chunk());
    assert!(low_noise_processor.flush().is_none());
}

#[test]
fn test_223_long_stream_over_30s_drops_zero_speech_frames() {
    let config = StreamingConfig {
        input_sample_rate: SAMPLE_RATE,
        output_sample_rate: SAMPLE_RATE,
        chunk_duration: 30.0,
        chunk_overlap: 1.0,
        ..Default::default()
    };

    // Part A: Single 65s push -> 2 full 30s chunks + 1 flushed tail (~7s with 1s overlap)
    let audio_65s = voiced_waveform(SAMPLE_RATE as usize * 65, 150.0, 0.25);
    let mut single_push = StreamingProcessor::new(config.clone());
    single_push.push_audio(&audio_65s);

    let mut chunks = Vec::new();
    loop {
        single_push.process();
        if let Some(chunk) = single_push.get_chunk() {
            chunks.push(chunk);
        } else {
            break;
        }
    }
    if let Some(tail) = single_push.flush() {
        chunks.push(tail);
    }

    assert_eq!(
        chunks.len(),
        3,
        "65s speech must produce 3 chunks (30+29+6s)"
    );
    for (idx, chunk) in chunks.iter().enumerate() {
        assert!(
            chunk.len() >= config.chunk_samples(),
            "chunk {idx} len {} must be >= {}",
            chunk.len(),
            config.chunk_samples()
        );
        assert!(
            rms(chunk) > 0.04,
            "chunk {idx} must contain speech audio, rms={}",
            rms(chunk)
        );
    }
    // Tail chunk contains 1s overlap + 6s new speech (~112,000 non-zero samples)
    let tail_active = chunks[2].iter().filter(|&&s| s.abs() > 1e-4).count();
    assert!(
        tail_active >= 100_000,
        "tail chunk must preserve all 6s after 59s (active samples={tail_active})"
    );

    // Part B: 40s pushed in 1s increments -> 1 full 30s chunk + 1 flushed tail (~11s)
    let mut incremental = StreamingProcessor::new(config);
    let mut inc_chunks = Vec::new();
    for _ in 0..40 {
        let one_sec = voiced_waveform(SAMPLE_RATE as usize, 150.0, 0.25);
        incremental.push_audio(&one_sec);
        loop {
            incremental.process();
            if let Some(chunk) = incremental.get_chunk() {
                inc_chunks.push(chunk);
            } else {
                break;
            }
        }
    }
    if let Some(tail) = incremental.flush() {
        inc_chunks.push(tail);
    }

    assert_eq!(
        inc_chunks.len(),
        2,
        "40s incremental stream must produce 2 chunks"
    );
    assert!(rms(&inc_chunks[0]) > 0.10);
    assert!(rms(&inc_chunks[1]) > 0.05);
}

#[test]
fn test_223_streaming_session_seam_multi_chunk_and_silence() {
    let config = StreamingConfig {
        input_sample_rate: SAMPLE_RATE,
        output_sample_rate: SAMPLE_RATE,
        chunk_duration: 30.0,
        chunk_overlap: 1.0,
        ..Default::default()
    };

    // Part A: 65s single push through StreamingSession seam transcribes all ready chunks
    let mut processor = StreamingProcessor::new(config.clone());
    let mut last_partial = String::new();
    let mut chunk_count = 0usize;

    let audio_65s = voiced_waveform(SAMPLE_RATE as usize * 65, 150.0, 0.25);
    let push_res = StreamingSession::push_processor_with(
        &mut processor,
        &mut last_partial,
        "en",
        &audio_65s,
        |chunk| {
            assert!(!chunk.is_empty());
            chunk_count += 1;
            Ok(format!("seg-{chunk_count}"))
        },
    )
    .expect("push_processor_with should succeed");

    let push_res = push_res.expect("65s push must immediately emit completed chunks");
    assert!(push_res.is_final);
    assert_eq!(push_res.text, "seg-1 seg-2");
    assert_eq!(chunk_count, 2);

    let flush_res =
        StreamingSession::flush_processor_with(&mut processor, &mut last_partial, "en", |chunk| {
            assert!(!chunk.is_empty());
            chunk_count += 1;
            Ok(format!("seg-{chunk_count}"))
        })
        .expect("flush_processor_with should succeed");

    let flush_res = flush_res.expect("flush must emit remaining 6s tail");
    assert!(flush_res.is_final);
    assert_eq!(flush_res.text, "seg-3");
    assert_eq!(chunk_count, 3);

    // Part B: Pure silence returns None and never invokes transcriber
    let mut silence_proc = StreamingProcessor::new(config.clone());
    let mut silence_partial = String::new();
    let mut silence_calls = 0usize;

    let silent_push = StreamingSession::push_processor_with(
        &mut silence_proc,
        &mut silence_partial,
        "en",
        &vec![0.0; SAMPLE_RATE as usize * 5],
        |_| {
            silence_calls += 1;
            Ok("unexpected".to_string())
        },
    )
    .expect("silence push should succeed");
    assert!(silent_push.is_none());

    let silent_flush = StreamingSession::flush_processor_with(
        &mut silence_proc,
        &mut silence_partial,
        "en",
        |_| {
            silence_calls += 1;
            Ok("unexpected".to_string())
        },
    )
    .expect("silence flush should succeed");
    assert!(silent_flush.is_none());
    assert_eq!(
        silence_calls, 0,
        "transcriber must not be called on pure silence"
    );

    // Part C: Error propagation from transcriber closure
    let mut err_proc = StreamingProcessor::new(config);
    let mut err_partial = String::new();
    let audio_35s = voiced_waveform(SAMPLE_RATE as usize * 35, 150.0, 0.25);
    let err = StreamingSession::push_processor_with(
        &mut err_proc,
        &mut err_partial,
        "en",
        &audio_35s,
        |_| Err(WhisperError::Audio("injected error".into())),
    );
    assert!(err.is_err(), "transcriber error must propagate");
}

#[test]
fn test_223_flush_resets_vad_so_reused_session_ignores_pure_silence() {
    let config = StreamingConfig {
        input_sample_rate: SAMPLE_RATE,
        output_sample_rate: SAMPLE_RATE,
        chunk_duration: 30.0,
        chunk_overlap: 1.0,
        ..Default::default()
    };
    let mut processor = StreamingProcessor::new(config);
    let mut last_partial = String::new();

    // Speak 1.5s and flush while VAD is active in VadState::Speech.
    let speech = voiced_waveform(SAMPLE_RATE as usize * 3 / 2, 140.0, 0.25);
    let _ = StreamingSession::push_processor_with(
        &mut processor,
        &mut last_partial,
        "en",
        &speech,
        |_| Ok("  hello  ".to_string()),
    )
    .expect("speech push");
    let flushed =
        StreamingSession::flush_processor_with(&mut processor, &mut last_partial, "en", |_| {
            Ok("  hello  ".to_string())
        })
        .expect("speech flush")
        .expect("speech flush must emit chunk");
    assert_eq!(flushed.text, "hello");

    // Reuse the exact same processor for 5s of pure silence: must emit nothing.
    let mut silence_calls = 0usize;
    let silent_push = StreamingSession::push_processor_with(
        &mut processor,
        &mut last_partial,
        "en",
        &vec![0.0; SAMPLE_RATE as usize * 5],
        |_| {
            silence_calls += 1;
            Ok("phantom".to_string())
        },
    )
    .expect("post-flush silence push");
    assert!(silent_push.is_none());

    let silent_flush =
        StreamingSession::flush_processor_with(&mut processor, &mut last_partial, "en", |_| {
            silence_calls += 1;
            Ok("phantom".to_string())
        })
        .expect("post-flush silence flush");
    assert!(silent_flush.is_none());
    assert_eq!(
        silence_calls, 0,
        "reused session must not leak VadState::Speech into post-flush silence"
    );
}

#[test]
fn test_223_push_exceeding_ring_capacity_slices_cleanly_and_fails_closed_when_full() {
    let config = StreamingConfig {
        input_sample_rate: SAMPLE_RATE,
        output_sample_rate: SAMPLE_RATE,
        chunk_duration: 10.0,
        chunk_overlap: 1.0,
        buffer_duration: 5.0, // Ring buffer smaller than single push
        ..Default::default()
    };
    let mut processor = StreamingProcessor::new(config.clone());
    let mut last_partial = String::new();
    let mut calls = 0usize;

    // 25s push > 5s input ring buffer capacity: exercises multi-slice push + drain loop.
    let audio_25s = voiced_waveform(SAMPLE_RATE as usize * 25, 150.0, 0.25);
    let res = StreamingSession::push_processor_with(
        &mut processor,
        &mut last_partial,
        "en",
        &audio_25s,
        |_| {
            calls += 1;
            Ok(format!(" p{calls} "))
        },
    )
    .expect("multi-slice push must succeed")
    .expect("25s push with 10s chunks must emit final chunks");
    assert!(calls >= 2, "expected >=2 chunks, got {calls}");
    assert_eq!(res.text, "p1 p2");

    // Genuine full undrainable ring buffer: mark_error prevents process() from draining,
    // so input_available_write() stays 0 and push_processor_with must fail closed with
    // WhisperError::Audio instead of overwriting or spinning.
    let mut full_proc = StreamingProcessor::new(config);
    full_proc.mark_error("injected stall");
    let cap = full_proc.input_available_write();
    assert!(cap > 0);
    full_proc.push_audio(&vec![0.1_f32; cap]);
    assert_eq!(full_proc.input_available_write(), 0);
    let mut full_partial = String::new();
    let full_err = StreamingSession::push_processor_with(
        &mut full_proc,
        &mut full_partial,
        "en",
        &[0.2_f32; 16],
        |_| Ok("unexpected".to_string()),
    );
    assert!(
        matches!(full_err, Err(WhisperError::Audio(ref msg)) if msg.contains("full")),
        "expected WhisperError::Audio for full undrainable ring buffer, got: {full_err:?}"
    );

    // Non-finite / extreme overflow values in VAD frame_energy & is_speech_frame are rejected.
    let mut vad = VoiceActivityDetector::new(VadConfig::default());
    let inf_frame = vec![f32::INFINITY; 480];
    assert_eq!(vad.process_frame(&inf_frame), VadEvent::Continue);
    assert_eq!(vad.state(), VadState::Silence);
    let huge_frame = vec![1e20_f32; 480];
    assert_eq!(vad.process_frame(&huge_frame), VadEvent::Continue);
    assert_eq!(vad.state(), VadState::Silence);
}
