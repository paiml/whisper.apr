//! VAD steady-voice behavior and non-speech guard tests (cause 1).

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

// Control: passes today because 3 pre-trigger frames only lift 2 * noise_floor to ~0.29 * E_s.
#[test]
fn steady_loud_voice_after_quiet_noise_is_kept() {
    let mut proc = StreamingProcessor::with_sample_rate(RATE as u32);
    proc.push_audio(&white_noise(34 * FRAME, 0.01));
    proc.push_audio(&sine(100 * FRAME, 1000.0, 0.4));
    proc.process();
    assert_eq!(proc.state(), ProcessorState::AccumulatingSpeech);
    let chunk = proc.flush().expect("3 s steady voice must be kept");
    let kept = chunk.iter().filter(|&&s| s.abs() > 0.05).count();
    assert!(kept >= 44_800, "kept only {kept} voice samples (< 2.8 s)");
}

#[test]
fn steady_voice_after_loud_fricative_is_kept() {
    let mut proc = StreamingProcessor::with_sample_rate(RATE as u32);
    let voice = sine(100 * FRAME, 1000.0, 0.4);
    proc.push_audio(&white_noise(34 * FRAME, 0.01));
    proc.push_audio(&white_noise(20 * FRAME, 0.49));
    proc.push_audio(&voice);
    proc.process();
    assert_eq!(proc.state(), ProcessorState::AccumulatingSpeech);
    let chunk = proc.flush().expect("voice after fricative must be kept");
    let end = chunk.iter().rposition(|&s| s != 0.0).map_or(0, |i| i + 1);
    let want = &voice[voice.len() - 44_800..];
    assert!(
        end >= want.len() && &chunk[end - want.len()..end] == want,
        "kept only {end} samples"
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
    assert!(stays_silent(&sine(67 * FRAME, 50.0, 0.3)));
}
