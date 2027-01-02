//! Word-level timestamp alignment, validation, and segment splitting (#176).
//!
//! Aligns decoded segment words against encoder cross-attention via exact
//! integer-cost monotonic DTW, enforces monotonic in-segment bounds, and
//! implements `--max-len` / `--split-on-word` cue splitting without inventing
//! timestamps.

#[cfg(not(feature = "std"))]
use alloc::{format, string::String, string::ToString, vec, vec::Vec};

use crate::error::{WhisperError, WhisperResult};
use crate::timestamps::alignment::dtw::{dtw_token_spans, scores_to_int_costs};
use crate::{Segment, WordTimestamp};

/// Whisper encoder cross-attention frame rate (50 Hz = 20 ms/frame).
const FRAME_RATE_HZ: f32 = 50.0;
/// Integer cost scale for DTW over averaged cross-attention weights.
const DTW_COST_SCALE: i64 = 10_000;
/// Floating-point tolerance for invariant checks (0.1 ms).
const TIME_EPS: f32 = 1e-4;

fn validate_one_word(
    seg_idx: usize,
    seg: &Segment,
    word_idx: usize,
    w: &WordTimestamp,
    prev_end: f32,
) -> WhisperResult<f32> {
    if !w.start.is_finite() || !w.end.is_finite() || !w.probability.is_finite() {
        return Err(WhisperError::Inference(format!(
            "word_timestamps: non-finite value at segment {seg_idx} word {word_idx}"
        )));
    }
    if !(0.0..=1.0).contains(&w.probability) {
        return Err(WhisperError::Inference(format!(
            "word_timestamps: probability {} out of [0, 1] at segment {seg_idx} word {word_idx}",
            w.probability
        )));
    }
    if w.start > w.end + TIME_EPS {
        return Err(WhisperError::Inference(format!(
            "word_timestamps: inverted word '{}' [{}, {}] in segment {seg_idx}",
            w.word, w.start, w.end
        )));
    }
    if w.start + TIME_EPS < seg.start || w.end > seg.end + TIME_EPS {
        return Err(WhisperError::Inference(format!(
            "word_timestamps: word '{}' [{}, {}] outside segment {seg_idx} [{}, {}]",
            w.word, w.start, w.end, seg.start, seg.end
        )));
    }
    if w.start + TIME_EPS < prev_end {
        return Err(WhisperError::Inference(format!(
            "word_timestamps: non-monotonic word '{}' start {} < prev end {} in segment {seg_idx}",
            w.word, w.start, prev_end
        )));
    }
    Ok(prev_end.max(w.end))
}

fn validate_one_segment(seg_idx: usize, seg: &Segment) -> WhisperResult<()> {
    if seg.words.is_empty() {
        return Ok(());
    }
    if !seg.start.is_finite() || !seg.end.is_finite() || seg.start > seg.end + TIME_EPS {
        return Err(WhisperError::Inference(format!(
            "word_timestamps: invalid segment {seg_idx} bounds [{}, {}]",
            seg.start, seg.end
        )));
    }
    let mut prev_end = seg.start;
    for (word_idx, w) in seg.words.iter().enumerate() {
        prev_end = validate_one_word(seg_idx, seg, word_idx, w, prev_end)?;
    }
    Ok(())
}

/// Verify that every populated word timestamp is finite, monotonic, has
/// `start <= end`, lies within its parent segment `[start, end]`, and has
/// `probability` in `[0.0, 1.0]`.
///
/// # Errors
/// Returns `WhisperError::Inference` on the first invariant violation.
pub fn validate_segment_words(segments: &[Segment]) -> WhisperResult<()> {
    for (seg_idx, seg) in segments.iter().enumerate() {
        validate_one_segment(seg_idx, seg)?;
    }
    Ok(())
}

/// Align one segment's words inside `[seg_start, seg_end]` using monotonic DTW
/// over its averaged cross-attention slice `[n_tokens * total_frames]`.
pub(crate) fn align_words_in_span(
    words: &[&str],
    avg_attn: &[f32],
    word_token_spans: &[(usize, usize)],
    token_log_probs: &[f32],
    total_frames: usize,
    seg_start: f32,
    seg_end: f32,
) -> WhisperResult<Vec<WordTimestamp>> {
    if words.is_empty() {
        return Ok(Vec::new());
    }
    if words.len() != word_token_spans.len() || total_frames == 0 {
        return Err(WhisperError::Config(String::from(
            "word_timestamps: mismatched word/span dimensions",
        )));
    }
    let n_tokens = token_log_probs.len();
    if n_tokens == 0 || avg_attn.len() != n_tokens * total_frames {
        return Err(WhisperError::Config(String::from(
            "word_timestamps: invalid cross-attention dimensions",
        )));
    }

    let seg_lo = if seg_start.is_finite() {
        seg_start.max(0.0)
    } else {
        0.0
    };
    let seg_hi = if seg_end.is_finite() {
        seg_end.max(seg_lo)
    } else {
        seg_lo
    };

    let lo_frame =
        ((seg_lo * FRAME_RATE_HZ).floor().max(0.0) as usize).min(total_frames.saturating_sub(1));
    let hi_frame =
        ((seg_hi * FRAME_RATE_HZ).ceil().max(1.0) as usize).clamp(lo_frame + 1, total_frames);
    let seg_frames = hi_frame - lo_frame;

    let mut sliced = Vec::with_capacity(n_tokens * seg_frames);
    for t in 0..n_tokens {
        let row_start = t * total_frames + lo_frame;
        sliced.extend_from_slice(&avg_attn[row_start..row_start + seg_frames]);
    }

    let costs = scores_to_int_costs(&sliced, DTW_COST_SCALE)?;
    let tok_spans = dtw_token_spans(&costs, n_tokens, seg_frames)?;

    let mut out = Vec::with_capacity(words.len());
    let mut prev_end = seg_lo;
    for (&word, &(ts, te)) in words.iter().zip(word_token_spans.iter()) {
        if ts >= te || te > n_tokens {
            return Err(WhisperError::Config(String::from(
                "word_timestamps: invalid word token span",
            )));
        }
        let f_start = lo_frame + tok_spans[ts].0;
        let f_end = lo_frame + tok_spans[te - 1].1;
        let raw_start = (f_start as f32) / FRAME_RATE_HZ;
        let raw_end = (f_end as f32) / FRAME_RATE_HZ;
        let w_start = raw_start.clamp(prev_end, seg_hi);
        let w_end = raw_end.clamp(w_start, seg_hi);
        prev_end = w_end;

        let mean_lp = token_log_probs[ts..te].iter().copied().sum::<f32>() / (te - ts) as f32;
        let probability = if mean_lp.is_finite() {
            mean_lp.exp().clamp(0.0, 1.0)
        } else {
            0.0
        };

        out.push(WordTimestamp {
            word: word.to_string(),
            start: w_start,
            end: w_end,
            probability,
        });
    }
    Ok(out)
}

/// Shift and clamp window-local word timestamps onto the absolute timeline.
pub(crate) fn shift_and_clamp_words(
    words: &mut [WordTimestamp],
    seg_local_start: f32,
    seg_local_end: f32,
    time_offset: f32,
) {
    let mut prev_end = seg_local_start;
    for w in words {
        let s = w.start.clamp(prev_end, seg_local_end);
        let e = w.end.clamp(s, seg_local_end);
        prev_end = e;
        w.start = s + time_offset;
        w.end = e + time_offset;
    }
}

/// Append word timestamps from a merged segment while preserving monotonicity
/// and parent segment bounds `[seg_start, seg_end]`.
pub(crate) fn merge_words_monotonic(
    dst: &mut Vec<WordTimestamp>,
    src: Vec<WordTimestamp>,
    seg_start: f32,
    seg_end: f32,
) {
    let mut prev_end = dst
        .last()
        .map_or(seg_start, |w| w.end)
        .clamp(seg_start, seg_end);
    for mut w in src {
        w.start = w.start.clamp(prev_end, seg_end);
        w.end = w.end.clamp(w.start, seg_end);
        prev_end = w.end;
        dst.push(w);
    }
}

/// Partition a segment's word timestamps across split sentences so real word
/// boundaries are preserved instead of discarded.
pub(crate) fn partition_words_for_sentences(
    segment: &Segment,
    sentences: &[String],
) -> Option<Vec<Segment>> {
    if segment.words.is_empty() || sentences.len() <= 1 {
        return None;
    }
    let total_words = segment.words.len();
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(sentences.len());

    for (idx, sentence) in sentences.iter().enumerate() {
        let is_last = idx + 1 == sentences.len();
        let wanted = sentence.split_whitespace().count();
        let end_idx = if is_last {
            total_words
        } else {
            (cursor + wanted).min(total_words)
        };
        if cursor >= end_idx {
            return None;
        }
        let slice = segment.words[cursor..end_idx].to_vec();
        let start = slice.first().map_or(segment.start, |w| w.start);
        let end = slice.last().map_or(segment.end, |w| w.end);
        out.push(Segment {
            start,
            end,
            text: sentence.clone(),
            tokens: Vec::new(),
            words: slice,
        });
        cursor = end_idx;
    }
    Some(out)
}

/// Split segments to honour `--max-len` (characters) and `--split-on-word` (#176).
///
/// When `max_len == 0`, segments are returned unchanged. When `split_on_word`
/// is true, cues are cut strictly at word boundaries (a single word longer than
/// `max_len` becomes its own cue, so `--max-len 1 --split-on-word` produces one
/// word per cue with its exact word timestamps). When `split_on_word` is false,
/// a word exceeding `max_len` is split proportionally within its own
/// `[word.start, word.end]` span.
#[must_use]
pub fn split_segments_by_max_len(
    segments: &[Segment],
    max_len: usize,
    split_on_word: bool,
) -> Vec<Segment> {
    if max_len == 0 {
        return segments.to_vec();
    }
    let mut out = Vec::with_capacity(segments.len());
    for seg in segments {
        if seg.words.is_empty() {
            out.push(seg.clone());
            continue;
        }
        split_one_segment_by_words(seg, max_len, split_on_word, &mut out);
    }
    out
}

fn flush_word_cue(cur_words: &mut Vec<WordTimestamp>, out: &mut Vec<Segment>) {
    if cur_words.is_empty() {
        return;
    }
    let words = core::mem::take(cur_words);
    let start = words.first().map_or(0.0, |w| w.start);
    let end = words.last().map_or(start, |w| w.end);
    let text = words
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    out.push(Segment {
        start,
        end,
        text,
        tokens: Vec::new(),
        words,
    });
}

fn split_overlong_word(word: &WordTimestamp, max_len: usize, out: &mut Vec<Segment>) {
    let chars: Vec<char> = word.word.chars().collect();
    let total = chars.len();
    if total == 0 {
        return;
    }
    let duration = (word.end - word.start).max(0.0);
    let mut offset = 0usize;
    let mut prev_end = word.start;
    while offset < total {
        let next = (offset + max_len).min(total);
        let piece: String = chars[offset..next].iter().collect();
        let c_start = prev_end;
        let c_end = if next == total {
            word.end.max(c_start)
        } else {
            (word.start + duration * (next as f32 / total as f32)).clamp(c_start, word.end)
        };
        prev_end = c_end;
        let w = WordTimestamp {
            word: piece.clone(),
            start: c_start,
            end: c_end,
            probability: word.probability,
        };
        out.push(Segment {
            start: c_start,
            end: c_end,
            text: piece,
            tokens: Vec::new(),
            words: vec![w],
        });
        offset = next;
    }
}

fn split_one_segment_by_words(
    seg: &Segment,
    max_len: usize,
    split_on_word: bool,
    out: &mut Vec<Segment>,
) {
    let mut cur_words: Vec<WordTimestamp> = Vec::new();
    let mut cur_chars = 0usize;

    for word in &seg.words {
        let w_chars = word.word.chars().count();
        if !split_on_word && w_chars > max_len {
            flush_word_cue(&mut cur_words, out);
            cur_chars = 0;
            split_overlong_word(word, max_len, out);
            continue;
        }
        let needed = if cur_words.is_empty() {
            w_chars
        } else {
            cur_chars + 1 + w_chars
        };
        if !cur_words.is_empty() && needed > max_len {
            flush_word_cue(&mut cur_words, out);
            cur_chars = 0;
        }
        cur_chars = if cur_words.is_empty() {
            w_chars
        } else {
            cur_chars + 1 + w_chars
        };
        cur_words.push(word.clone());
    }
    flush_word_cue(&mut cur_words, out);
}

#[cfg(feature = "std")]
mod std_align {
    use super::{align_words_in_span, validate_segment_words};
    use crate::error::{WhisperError, WhisperResult};
    use crate::model::{Decoder, ModelConfig};
    use crate::timestamps::alignment::align_window::{
        build_align_prompt, default_alignment_heads, tokenize_known_words,
    };
    use crate::timestamps::alignment::teacher_force::{
        average_alignment_heads, score_token_logits, WordTokenSpan, SAMPLES_PER_FRAME,
    };
    use crate::tokenizer::BpeTokenizer;
    use crate::{Segment, WordTimestamp};

    fn slice_cross_attn_heads(
        raw: &[Vec<f32>],
        causal_start: usize,
        n_tokens: usize,
        enc_frames: usize,
        active_frames: usize,
    ) -> WhisperResult<Vec<Vec<f32>>> {
        let need = causal_start
            .checked_add(n_tokens)
            .and_then(|r| r.checked_mul(enc_frames))
            .ok_or_else(|| {
                WhisperError::Model(String::from("word_timestamps: attention size overflow"))
            })?;
        let mut out_heads = Vec::with_capacity(raw.len());
        for w in raw {
            if w.len() < need {
                return Err(WhisperError::Model(String::from(
                    "word_timestamps: cross-attention map shorter than causal sequence",
                )));
            }
            let mut sliced = Vec::with_capacity(n_tokens * active_frames);
            for t in 0..n_tokens {
                let row = (causal_start + t) * enc_frames;
                sliced.extend_from_slice(&w[row..row + active_frames]);
            }
            out_heads.push(sliced);
        }
        Ok(out_heads)
    }

    struct ForwardRun<'a> {
        decoder: &'a Decoder,
        encoder_output: &'a [f32],
        heads: &'a [(usize, usize)],
        prompt: &'a [u32],
        vocab: usize,
        enc_frames: usize,
        active_frames: usize,
    }

    impl ForwardRun<'_> {
        fn eval_tokens(&self, word_tokens: &[u32]) -> WhisperResult<(Vec<f32>, Vec<f32>)> {
            let mut seq = Vec::with_capacity(self.prompt.len() + word_tokens.len());
            seq.extend_from_slice(self.prompt);
            seq.extend_from_slice(word_tokens);

            let (logits, raw) =
                self.decoder
                    .forward_with_cross_attention(&seq, self.encoder_output, self.heads)?;
            let causal_start = self.prompt.len().saturating_sub(1);
            let nt = word_tokens.len();
            let logit_start = causal_start * self.vocab;
            let logit_end = (causal_start + nt) * self.vocab;
            if logits.len() < logit_end {
                return Err(WhisperError::Model(String::from(
                    "word_timestamps: decoder logits shorter than causal sequence",
                )));
            }
            let mut log_probs = Vec::with_capacity(nt);
            for (t, &tok) in word_tokens.iter().enumerate() {
                let row_s = logit_start + t * self.vocab;
                let score = score_token_logits(&logits[row_s..row_s + self.vocab], tok)?;
                log_probs.push(score.expected_log_prob);
            }
            let heads_sliced = slice_cross_attn_heads(
                &raw,
                causal_start,
                nt,
                self.enc_frames,
                self.active_frames,
            )?;
            let nested = [heads_sliced];
            let avg = average_alignment_heads(&nested, nt, self.active_frames, &[])?;
            Ok((avg, log_probs))
        }
    }

    fn align_chunked_segment(
        run: &ForwardRun<'_>,
        tokens: &[u32],
        spans: &[WordTokenSpan],
        max_word_tokens: usize,
        seg_start: f32,
        seg_end: f32,
    ) -> WhisperResult<Vec<WordTimestamp>> {
        let mut out = Vec::with_capacity(spans.len());
        let total_words = spans.len();
        let duration = (seg_end - seg_start).max(0.0);
        let mut w_idx = 0usize;
        let mut prev_end = seg_start;

        while w_idx < total_words {
            let chunk_tok_start = spans[w_idx].token_start;
            let mut w_end = w_idx;
            while w_end < total_words && spans[w_end].token_end - chunk_tok_start <= max_word_tokens
            {
                w_end += 1;
            }
            if w_end == w_idx {
                // Single word longer than remaining context: clamp its token slice.
                let tok_end = (chunk_tok_start + max_word_tokens).min(spans[w_idx].token_end);
                let sub_toks = &tokens[chunk_tok_start..tok_end];
                let (avg, lps) = run.eval_tokens(sub_toks)?;
                let c_hi = if w_idx + 1 == total_words {
                    seg_end
                } else {
                    (seg_start + duration * ((w_idx + 1) as f32 / total_words as f32))
                        .clamp(prev_end, seg_end)
                };
                let aligned = align_words_in_span(
                    &[spans[w_idx].word.as_str()],
                    &avg,
                    &[(0, sub_toks.len())],
                    &lps,
                    run.active_frames,
                    prev_end,
                    c_hi,
                )?;
                if let Some(last) = aligned.last() {
                    prev_end = last.end;
                }
                out.extend(aligned);
                w_idx += 1;
                continue;
            }
            let chunk_tok_end = spans[w_end - 1].token_end;
            let sub_toks = &tokens[chunk_tok_start..chunk_tok_end];
            let (avg, lps) = run.eval_tokens(sub_toks)?;
            let word_strs: Vec<&str> = spans[w_idx..w_end]
                .iter()
                .map(|s| s.word.as_str())
                .collect();
            let rel_spans: Vec<(usize, usize)> = spans[w_idx..w_end]
                .iter()
                .map(|s| {
                    (
                        s.token_start - chunk_tok_start,
                        s.token_end - chunk_tok_start,
                    )
                })
                .collect();
            let c_hi = if w_end == total_words {
                seg_end
            } else {
                (seg_start + duration * (w_end as f32 / total_words as f32))
                    .clamp(prev_end, seg_end)
            };
            let aligned = align_words_in_span(
                &word_strs,
                &avg,
                &rel_spans,
                &lps,
                run.active_frames,
                prev_end,
                c_hi,
            )?;
            if let Some(last) = aligned.last() {
                prev_end = last.end;
            }
            out.extend(aligned);
            w_idx = w_end;
        }
        Ok(out)
    }

    fn align_combined_segments(
        run: &ForwardRun<'_>,
        tokenized: Vec<(usize, Vec<u32>, Vec<WordTokenSpan>)>,
        total_tokens: usize,
        segments: &mut [Segment],
    ) -> WhisperResult<()> {
        let mut combined_tokens = Vec::with_capacity(total_tokens);
        let mut seg_ranges = Vec::with_capacity(tokenized.len());
        for (idx, toks, spans) in tokenized {
            let start_off = combined_tokens.len();
            combined_tokens.extend_from_slice(&toks);
            let end_off = combined_tokens.len();
            seg_ranges.push((idx, start_off, end_off, spans));
        }
        let (avg, lps) = run.eval_tokens(&combined_tokens)?;
        for (idx, tok_start, tok_end, spans) in seg_ranges {
            let seg = &mut segments[idx];
            let seg_avg = &avg[tok_start * run.active_frames..tok_end * run.active_frames];
            let seg_lps = &lps[tok_start..tok_end];
            let word_strs: Vec<&str> = spans.iter().map(|s| s.word.as_str()).collect();
            let rel_spans: Vec<(usize, usize)> =
                spans.iter().map(|s| (s.token_start, s.token_end)).collect();
            seg.words = align_words_in_span(
                &word_strs,
                seg_avg,
                &rel_spans,
                seg_lps,
                run.active_frames,
                seg.start,
                seg.end,
            )?;
        }
        Ok(())
    }

    /// Populate word-level timestamps for all non-empty segments in one decoded
    /// `<= 30s` window via teacher-forced cross-attention DTW (#176).
    pub(crate) fn populate_window_word_timestamps(
        decoder: &Decoder,
        config: &ModelConfig,
        bpe: &BpeTokenizer,
        encoder_output: &[f32],
        audio_len: usize,
        language: Option<&str>,
        segments: &mut [Segment],
    ) -> WhisperResult<()> {
        if segments.is_empty() {
            return Ok(());
        }
        let d_model = config.n_text_state as usize;
        let enc_frames = if d_model == 0 {
            0
        } else {
            encoder_output.len() / d_model
        };
        if enc_frames == 0 {
            return Err(WhisperError::Model(String::from(
                "word_timestamps: encoder produced zero frames",
            )));
        }
        let active_frames = ((audio_len as u64).div_ceil(SAMPLES_PER_FRAME) as usize)
            .min(enc_frames)
            .max(1);
        let heads =
            default_alignment_heads(config.n_text_layer as usize, config.n_text_head as usize);
        let prompt = build_align_prompt(config.n_vocab as usize, language)?;
        let max_word_tokens = (config.n_text_ctx as usize).saturating_sub(prompt.len());
        if max_word_tokens == 0 {
            return Err(WhisperError::Model(String::from(
                "word_timestamps: decoder context too small for alignment prompt",
            )));
        }

        let run = ForwardRun {
            decoder,
            encoder_output,
            heads: &heads,
            prompt: &prompt,
            vocab: config.n_vocab as usize,
            enc_frames,
            active_frames,
        };

        let mut tokenized: Vec<(usize, Vec<u32>, Vec<WordTokenSpan>)> = Vec::new();
        let mut total_tokens = 0usize;
        for (idx, seg) in segments.iter().enumerate() {
            if seg.text.trim().is_empty() {
                continue;
            }
            let (toks, spans) = tokenize_known_words(bpe, &seg.text)?;
            total_tokens += toks.len();
            tokenized.push((idx, toks, spans));
        }
        if tokenized.is_empty() {
            return Ok(());
        }

        if total_tokens <= max_word_tokens {
            align_combined_segments(&run, tokenized, total_tokens, segments)?;
        } else {
            for (idx, toks, spans) in tokenized {
                let seg = &mut segments[idx];
                seg.words = align_chunked_segment(
                    &run,
                    &toks,
                    &spans,
                    max_word_tokens,
                    seg.start,
                    seg.end,
                )?;
            }
        }

        validate_segment_words(segments)
    }
}

#[cfg(feature = "std")]
pub(crate) use std_align::populate_window_word_timestamps;

#[cfg(test)]
#[path = "word_timing_tests.rs"]
mod tests;
