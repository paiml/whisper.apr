//! VAD short-word behavior and non-speech guard tests (cause 3).

use crate::audio::{ProcessorState, StreamingProcessor};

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

fn sine(len: usize, freq: f32, amp: f32) -> Vec<f32> {
    let w = core::f32::consts::TAU * freq / RATE as f32;
    (0..len)
        .map(|i| amp * (w * (i as f32 + 0.5)).sin())
        .collect()
}

fn stays_silent(audio: &[f32]) -> bool {
    let mut proc = StreamingProcessor::with_sample_rate(RATE as u32);
    proc.push_audio(audio);
    proc.process();
    proc.state() == ProcessorState::WaitingForSpeech && proc.flush().is_none()
}

#[test]
fn short_300ms_word_between_silences_is_kept() {
    let mut proc = StreamingProcessor::with_sample_rate(RATE as u32);
    proc.push_audio(&[0.0_f32; 5 * FRAME]);
    proc.push_audio(&sine(10 * FRAME, 1000.0, 0.5));
    proc.push_audio(&[0.0_f32; 5 * FRAME]);
    proc.process();
    let chunk = proc.flush().expect("0.3 s word must be handed out");
    assert!(chunk.iter().any(|&s| s.abs() > 0.35));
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
    assert!(stays_silent(&sine(67 * FRAME, 50.0, 0.3)));
}
