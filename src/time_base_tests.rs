//! Time tokens use the model's own `<|0.00|>` (issue #188): 50363 on 51864,
//! 50364 on 51865 and 50365 on 51866. No model is loaded.

use crate::tokenizer::special_tokens::SpecialTokens;
use crate::WhisperApr;

const VOCABS: [usize; 3] = [51864, 51865, 51866];

fn words(_: &[u32]) -> Option<String> {
    Some("words".to_string())
}

#[test]
fn zero_is_a_cue_at_zero_seconds() {
    for n_vocab in VOCABS {
        let zero = SpecialTokens::for_vocab_size(n_vocab).timestamp_base;
        let cues = WhisperApr::segments_from_tokens(&[zero, 100, zero + 50], n_vocab, words);
        let times: Vec<(f32, f32)> = cues.iter().map(|c| (c.start, c.end)).collect();
        assert_eq!(times, [(0.0, 1.0)], "vocabulary {n_vocab}");
    }
}

#[test]
fn notimestamps_is_never_a_time() {
    for n_vocab in VOCABS {
        let sp = SpecialTokens::for_vocab_size(n_vocab);
        let (zero, none) = (sp.timestamp_base, sp.no_timestamps);
        let alone = WhisperApr::segments_from_tokens(&[none, 100], n_vocab, words);
        assert!(alone.is_empty(), "vocabulary {n_vocab}: {alone:?}");
        let tokens = [zero, 100, none, zero + 50];
        let cues = WhisperApr::segments_from_tokens(&tokens, n_vocab, words);
        assert_eq!(cues.len(), 1, "vocabulary {n_vocab}: {cues:?}");
        assert_eq!(cues[0].tokens, [100]);
    }
}

/// The first step may only be `<|0.00|>` to `<|1.00|>`.
#[test]
fn the_first_step_is_a_time_of_this_vocabulary() {
    for n_vocab in VOCABS {
        let sp = SpecialTokens::for_vocab_size(n_vocab);
        let mut logits = vec![0.0_f32; n_vocab];
        WhisperApr::apply_timestamp_rules(&mut logits, &[sp.sot], 1, &sp);
        let open: Vec<usize> = (0..n_vocab).filter(|&i| logits[i].is_finite()).collect();
        let zero = sp.timestamp_base as usize;
        let want: Vec<usize> = (zero..=zero + 50).collect();
        assert_eq!(open, want, "vocabulary {n_vocab}");
    }
}
