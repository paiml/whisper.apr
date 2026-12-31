//! Long-audio energy-valley windowing for Parakeet-TDT (`WAPR-TDT-001`).
//!
//! Keeps FastConformer self-attention `O(T)` in recording length by splitting
//! recordings longer than 30 seconds at low-RMS energy valleys in `[20s, 30s]`
//! (falling back to 30s windows with 2s overlap and timestamp-midpoint deduplication).

use super::TransducerToken;

/// Maximum duration (seconds) processed in a single encoder pass.
pub const SINGLE_PASS_MAX_SECS: usize = 30;
/// Lower bound (seconds) of the energy-valley search window.
pub const VALLEY_MIN_SECS: usize = 20;
/// Fallback overlap (seconds) when no quiet valley is found in `[20s, 30s]`.
pub const FALLBACK_OVERLAP_SECS: usize = 2;
/// RMS threshold below which a 200ms window is considered a clean speech pause.
pub const VALLEY_RMS_THRESHOLD: f32 = 0.015;

/// One planned audio slice for windowed Parakeet-TDT transcription.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioWindowPlan {
    /// Start sample index in the full recording.
    pub start_sample: usize,
    /// Exclusive end sample index in the full recording.
    pub end_sample: usize,
    /// Inclusive lower bound (seconds) of tokens kept from this window.
    pub keep_from_secs: f32,
    /// Exclusive upper bound (seconds) of tokens kept from this window (`None` = to end).
    pub keep_until_secs: Option<f32>,
}

fn rms_of(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = slice.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / slice.len() as f64).sqrt() as f32
}

/// Find the sample index with minimum 200ms RMS energy inside `[search_start, search_end)`.
fn find_energy_valley(
    pcm: &[f32],
    search_start: usize,
    search_end: usize,
    sample_rate: usize,
) -> (usize, f32) {
    let win = (sample_rate / 5).max(1); // 200ms
    let hop = (sample_rate / 10).max(1); // 100ms
    let mut best_mid = search_end;
    let mut best_rms = f32::INFINITY;
    let mut pos = search_start;
    while pos + win <= search_end {
        let rms = rms_of(&pcm[pos..pos + win]);
        if rms < best_rms {
            best_rms = rms;
            best_mid = pos + win / 2;
        }
        pos += hop;
    }
    (best_mid, best_rms)
}

/// Plan whole-recording windows for `pcm` at `sample_rate` Hz.
#[must_use]
pub fn plan_audio_windows(pcm: &[f32], sample_rate: usize) -> Vec<AudioWindowPlan> {
    let sr = sample_rate.max(1);
    let max_samples = SINGLE_PASS_MAX_SECS * sr;
    if pcm.len() <= max_samples {
        return vec![AudioWindowPlan {
            start_sample: 0,
            end_sample: pcm.len(),
            keep_from_secs: 0.0,
            keep_until_secs: None,
        }];
    }
    let min_samples = VALLEY_MIN_SECS * sr;
    let overlap_samples = FALLBACK_OVERLAP_SECS * sr;
    let mut plans = Vec::new();
    let mut start = 0_usize;
    let mut prev_keep_from = 0.0_f32;

    while start < pcm.len() {
        let remaining = pcm.len() - start;
        if remaining <= max_samples {
            plans.push(AudioWindowPlan {
                start_sample: start,
                end_sample: pcm.len(),
                keep_from_secs: prev_keep_from,
                keep_until_secs: None,
            });
            break;
        }
        let search_start = start + min_samples;
        let search_end = start + max_samples;
        let (valley_mid, valley_rms) = find_energy_valley(pcm, search_start, search_end, sr);
        if valley_rms <= VALLEY_RMS_THRESHOLD {
            let cut_secs = valley_mid as f32 / sr as f32;
            plans.push(AudioWindowPlan {
                start_sample: start,
                end_sample: valley_mid,
                keep_from_secs: prev_keep_from,
                keep_until_secs: Some(cut_secs),
            });
            start = valley_mid;
            prev_keep_from = cut_secs;
        } else {
            let next_start = search_end.saturating_sub(overlap_samples);
            let mid_secs = (next_start + overlap_samples / 2) as f32 / sr as f32;
            plans.push(AudioWindowPlan {
                start_sample: start,
                end_sample: search_end,
                keep_from_secs: prev_keep_from,
                keep_until_secs: Some(mid_secs),
            });
            start = next_start;
            prev_keep_from = mid_secs;
        }
    }
    plans
}

/// Shift local window tokens onto the full-recording frame timeline and filter to
/// `[keep_from_secs, keep_until_secs)`.
#[must_use]
pub fn merge_window_tokens(
    local_tokens: &[TransducerToken],
    window: &AudioWindowPlan,
    sample_rate: usize,
    frame_shift_secs: f32,
) -> Vec<TransducerToken> {
    if !frame_shift_secs.is_finite() || frame_shift_secs <= 0.0 {
        return Vec::new();
    }
    let start_secs = window.start_sample as f32 / sample_rate.max(1) as f32;
    let frame_offset = (start_secs / frame_shift_secs).round().max(0.0) as usize;
    let mut out = Vec::with_capacity(local_tokens.len());
    for &tok in local_tokens {
        let abs_start_secs = start_secs + tok.start_secs(frame_shift_secs);
        let after_min = abs_start_secs + 1e-4 >= window.keep_from_secs;
        let before_max = window
            .keep_until_secs
            .map_or(true, |limit| abs_start_secs < limit);
        if after_min && before_max {
            out.push(TransducerToken {
                token_id: tok.token_id,
                start_frame: tok.start_frame.saturating_add(frame_offset),
                end_frame: tok.end_frame.saturating_add(frame_offset),
                log_prob: tok.log_prob,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_audio_uses_single_window() {
        let pcm = vec![0.1_f32; 16_000 * 25];
        let plans = plan_audio_windows(&pcm, 16_000);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].start_sample, 0);
        assert_eq!(plans[0].end_sample, pcm.len());
        assert_eq!(plans[0].keep_until_secs, None);
    }

    #[test]
    fn energy_valley_split_cuts_at_silence_gap_in_20_to_30s() {
        let sr = 16_000;
        let mut pcm = vec![0.2_f32; sr * 45];
        // Place a clean 0.5s silence valley at 24.0s..24.5s.
        for s in &mut pcm[sr * 24..sr * 24 + sr / 2] {
            *s = 0.0;
        }
        let plans = plan_audio_windows(&pcm, sr);
        assert_eq!(plans.len(), 2);
        let cut = plans[0].end_sample as f32 / sr as f32;
        assert!(
            (24.0..=24.5).contains(&cut),
            "expected cut in 24..24.5s, got {cut}"
        );
        assert_eq!(plans[1].start_sample, plans[0].end_sample);
    }

    #[test]
    fn continuous_speech_falls_back_to_2s_overlap_and_deduplicates_tokens() {
        let sr = 16_000;
        let pcm = vec![0.25_f32; sr * 65];
        let plans = plan_audio_windows(&pcm, sr);
        assert_eq!(plans.len(), 3);
        // Window 0: [0, 30s), keep [0, 29s); Window 1: [28s, 58s), keep [29s, 57s)
        assert_eq!(plans[0].end_sample, 30 * sr);
        assert_eq!(plans[1].start_sample, 28 * sr);

        let tok_w0 = vec![
            TransducerToken {
                token_id: 1,
                start_frame: 350,
                end_frame: 355,
                log_prob: -0.1,
            }, // 28.0s -> keep
            TransducerToken {
                token_id: 2,
                start_frame: 368,
                end_frame: 370,
                log_prob: -0.1,
            }, // 29.44s -> drop
        ];
        let tok_w1 = vec![
            TransducerToken {
                token_id: 1,
                start_frame: 0,
                end_frame: 5,
                log_prob: -0.1,
            }, // 28.0s -> drop
            TransducerToken {
                token_id: 2,
                start_frame: 18,
                end_frame: 20,
                log_prob: -0.1,
            }, // 29.44s -> keep
        ];
        let kept0 = merge_window_tokens(&tok_w0, &plans[0], sr, 0.08);
        let kept1 = merge_window_tokens(&tok_w1, &plans[1], sr, 0.08);
        assert_eq!(kept0.len(), 1);
        assert_eq!(kept0[0].token_id, 1);
        assert_eq!(kept1.len(), 1);
        assert_eq!(kept1[0].token_id, 2);
        assert!(kept1[0].start_frame > kept0[0].start_frame);
    }

    #[test]
    fn merge_window_tokens_handles_non_positive_frame_shift() {
        let win = AudioWindowPlan {
            start_sample: 16_000,
            end_sample: 32_000,
            keep_from_secs: 0.0,
            keep_until_secs: None,
        };
        let toks = vec![TransducerToken {
            token_id: 1,
            start_frame: 0,
            end_frame: 1,
            log_prob: -0.1,
        }];
        assert!(merge_window_tokens(&toks, &win, 16_000, 0.0).is_empty());
        assert!(merge_window_tokens(&toks, &win, 16_000, -0.08).is_empty());
        assert!(merge_window_tokens(&toks, &win, 16_000, f32::NAN).is_empty());
    }
}
