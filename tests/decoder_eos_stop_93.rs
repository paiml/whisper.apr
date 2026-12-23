//! Regression tests for #93: whisper-apr must stop decoding at utterance end.
//!
//! Two defects combined to keep decoding past the end of short clips:
//! 1. `WhisperApr::compute_mel` did not pad short audio to Whisper's 30 s
//!    (480,000-sample / 3000-frame) window, so the encoder never saw trailing
//!    silence and the decoder looped on the speech.
//! 2. `WhisperApr::apply_timestamp_rules` excluded `EOT` from the non-timestamp
//!    max (`logits[..eot]` instead of `logits[..=eot]`) and computed timestamp
//!    probability mass before masking non-monotonic past timestamps. After any
//!    closing timestamp (`last_is_ts && !penult_is_ts`), `logits[..eot]` was
//!    already `-inf`, so `ts_mass > -inf` unconditionally wiped `logits[eot]`
//!    to `-inf` and prevented the decoder from ever stopping at EOT.

#![allow(clippy::expect_used)]

use whisper_apr::inference::{GreedyDecoder, WhisperTokenSuppressor};
use whisper_apr::tokenizer::special_tokens;
use whisper_apr::WhisperApr;

const N_MELS: usize = 80;
const FRAMES: usize = 3000;
const N_VOCAB: usize = 51865;
const V2: special_tokens::SpecialTokens = special_tokens::SpecialTokens::multilingual();

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv {
                (i, v)
            } else {
                (bi, bv)
            }
        })
        .0
}

#[test]
fn compute_mel_always_pads_or_trims_to_30s_window() {
    let w = WhisperApr::tiny();
    for (samples, what) in [
        (24_000, "1.5 s"),
        (48_000, "3.0 s"),
        (480_000, "30 s"),
        (640_000, "40 s"),
    ] {
        let mel = w.compute_mel(&vec![0.1_f32; samples]).expect("mel");
        assert_eq!(
            mel.len(),
            FRAMES * N_MELS,
            "{what} must give {FRAMES} frames ({} values)",
            FRAMES * N_MELS
        );
    }
}

#[test]
fn compute_mel_padded_tail_is_flat_silence_floor() {
    let w = WhisperApr::tiny();
    let audio: Vec<f32> = (0..24_000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
    let mel = w.compute_mel(&audio).expect("mel");
    assert_eq!(
        mel.len(),
        FRAMES * N_MELS,
        "short clip must pad to 3000 frames"
    );

    let last = &mel[(FRAMES - 1) * N_MELS..];
    assert_eq!(
        last,
        &mel[2000 * N_MELS..2001 * N_MELS],
        "every padded silence frame must be identical"
    );
    let floor = last[0];
    assert!(
        last.iter().all(|&v| (v - floor).abs() < 1e-6),
        "padded silence floor must be flat across mel bins"
    );
    let speech_max = mel[..150 * N_MELS].iter().copied().fold(f32::MIN, f32::max);
    assert!(
        speech_max > floor + 0.5,
        "speech energy ({speech_max}) must sit well above silence floor ({floor})"
    );
}

#[test]
fn apply_timestamp_rules_allows_eot_after_closing_timestamp() {
    let eot = special_tokens::EOT;
    let ts = special_tokens::TIMESTAMP_BASE;
    let sot = [special_tokens::SOT, 50259, 50359];

    // Utterance closed by <|1.50|> (ts + 75): model now predicts EOT strongly.
    let mut tokens = sot.to_vec();
    tokens.extend_from_slice(&[ts, 1000, 1001, ts + 75]);

    let mut logits = vec![0.0_f32; N_VOCAB];
    logits[eot as usize] = 12.0;

    WhisperApr::apply_timestamp_rules(&mut logits, &tokens, sot.len(), &V2);

    assert!(
        logits[eot as usize].is_finite(),
        "EOT logit must not be wiped to -inf after a closing timestamp"
    );
    assert_eq!(
        argmax(&logits),
        eot as usize,
        "strong EOT must win after a closing timestamp"
    );
}

#[test]
fn apply_timestamp_rules_masks_past_timestamps_before_mass_comparison() {
    let eot = special_tokens::EOT;
    let ts = special_tokens::TIMESTAMP_BASE;
    let sot = [special_tokens::SOT, 50259, 50359];

    // Closing timestamp near end of window: only ts+1450.. are monotonic.
    let mut tokens = sot.to_vec();
    tokens.extend_from_slice(&[ts, 1000, ts + 1450]);

    let mut logits = vec![-5.0_f32; N_VOCAB];
    // Invalid past timestamps have huge logits, valid future timestamps stay -5.0.
    logits[ts as usize..(ts + 1450) as usize].fill(10.0);
    logits[eot as usize] = 5.0;

    WhisperApr::apply_timestamp_rules(&mut logits, &tokens, sot.len(), &V2);

    assert_eq!(
        argmax(&logits),
        eot as usize,
        "masked past timestamps must not inflate ts_mass to override EOT"
    );
}

#[test]
fn apply_timestamp_rules_picks_timestamp_when_valid_ts_mass_beats_eot() {
    let eot = special_tokens::EOT;
    let ts = special_tokens::TIMESTAMP_BASE;
    let sot = [special_tokens::SOT, 50259, 50359];

    let mut tokens = sot.to_vec();
    tokens.extend_from_slice(&[ts, 1000, ts + 75]);

    let mut logits = vec![-10.0_f32; N_VOCAB];
    logits[eot as usize] = 1.0;
    logits[(ts + 75) as usize] = 15.0;

    WhisperApr::apply_timestamp_rules(&mut logits, &tokens, sot.len(), &V2);

    assert_eq!(
        argmax(&logits),
        (ts + 75) as usize,
        "valid timestamp must still beat EOT when its mass is higher"
    );
}

#[test]
fn greedy_decode_stops_at_eot_after_closing_timestamp() {
    let eot = special_tokens::EOT;
    let ts = special_tokens::TIMESTAMP_BASE;
    let sot = [special_tokens::SOT, 50259, 50359];
    let suppressor = WhisperTokenSuppressor::new()
        .with_timestamp_suppression(false)
        .with_vocab_size(N_VOCAB);

    // Scripted utterance: <|0.00|> 464 9009 460 779 <|1.50|> <|endoftext|>
    let scripted = [ts, 464, 9009, 460, 779, ts + 75, eot];

    let decoder = GreedyDecoder::new(32);
    let out = decoder
        .decode(
            |tokens| {
                let step = tokens.len() - sot.len();
                let mut logits = vec![-2.0_f32; N_VOCAB];
                let target = scripted.get(step).copied().unwrap_or(eot);
                logits[target as usize] = 12.0;
                suppressor.apply(&mut logits);
                WhisperApr::apply_timestamp_rules(&mut logits, tokens, sot.len(), &V2);
                Ok(logits)
            },
            &sot,
            eot,
        )
        .expect("greedy decode");

    let generated = &out[sot.len()..];
    assert_eq!(
        generated, &scripted,
        "decoder must stop at EOT after the closing timestamp instead of looping"
    );
}
