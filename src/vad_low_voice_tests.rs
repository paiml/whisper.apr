//! VAD low-fundamental voice behavior and non-speech guard tests (cause 2).

use crate::audio::{ProcessorState, StreamingProcessor};
use crate::vad::VoiceActivityDetector;

const RATE: usize = 16_000;
const FRAME: usize = 480;

fn white_noise(len: usize, amp: f32) -> Vec<f32> {
    let mut s = 0x1234_5678_u32;
    let step = |_| {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s as i32 as f32 / i32::MAX as f32) * amp
    };
    (0..len).map(step).collect()
}

fn stays_silent(audio: &[f32]) -> bool {
    let mut proc = StreamingProcessor::with_sample_rate(RATE as u32);
    proc.push_audio(audio);
    proc.process();
    proc.state() == ProcessorState::WaitingForSpeech && proc.flush().is_none()
}

fn voice_120hz(len: usize) -> Vec<f32> {
    let w = core::f32::consts::TAU * 120.0 / RATE as f32;
    let sample = |i| {
        let t = w * (i as f32 + 0.5);
        0.4 * t.sin() + 0.15 * (2.0 * t).sin() + 0.08 * (3.0 * t).sin() + 0.04 * (4.0 * t).sin()
    };
    (0..len).map(sample).collect()
}

fn zcr(f: &[f32]) -> f32 {
    f.windows(2)
        .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
        .count() as f32
        / (f.len() - 1) as f32
}

#[test]
fn low_120hz_voice_after_quiet_is_detected_and_kept() {
    let voice = voice_120hz(60 * FRAME);
    assert!(voice
        .chunks_exact(FRAME)
        .all(|f| (0.01..0.05).contains(&zcr(f))));
    let mut audio = vec![0.0_f32; 10 * FRAME];
    audio.extend_from_slice(&voice);
    let mut vad = VoiceActivityDetector::default();
    let vad_ok = !vad.detect(&audio).is_empty();
    let mut proc = StreamingProcessor::with_sample_rate(RATE as u32);
    proc.push_audio(&audio);
    proc.process();
    let kept = proc
        .flush()
        .is_some_and(|c| c.iter().any(|&s| s.abs() > 0.3));
    assert!(
        vad_ok && kept,
        "120 Hz voice dropped: vad={vad_ok} kept={kept}"
    );
}

#[test]
fn pure_silence_gives_nothing() {
    assert!(stays_silent(&[0.0_f32; 67 * FRAME]));
}

#[test]
fn steady_white_noise_low_and_high_gives_nothing() {
    assert!(stays_silent(&white_noise(67 * FRAME, 0.005)));
    assert!(stays_silent(&white_noise(67 * FRAME, 0.5)));
}

#[test]
fn hum_50hz_gives_nothing() {
    let w = core::f32::consts::TAU * 50.0 / RATE as f32;
    let hum: Vec<f32> = (0..67 * FRAME)
        .map(|i| 0.3 * (w * (i as f32 + 0.5)).sin())
        .collect();
    assert!(stays_silent(&hum));
}
