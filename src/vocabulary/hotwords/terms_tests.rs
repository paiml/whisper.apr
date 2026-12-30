//! Unit tests for #213 terms handling (`--prompt` stripping/conditioning and `--hotwords` BPE variants).

use crate::vocabulary::HotwordBooster;
use crate::WhisperApr;

#[test]
fn strip_initial_prefix_removes_prompt_and_sot_tokens() {
    let initial_len = 6; // [PREV, p0, p1, SOT, EN, TRANSCRIBE]
    let full = [50361, 100, 200, 50258, 50259, 50359, 42, 43, 50257];
    assert_eq!(
        WhisperApr::strip_initial_prefix(&full, initial_len),
        &[42, 43, 50257]
    );
    let empty: &[u32] = &[];
    assert_eq!(
        WhisperApr::strip_initial_prefix(&full[..4], initial_len),
        empty
    );
    assert_eq!(
        WhisperApr::strip_initial_prefix(&full[..6], initial_len),
        empty
    );
}

#[test]
fn prepend_prompt_tokens_adds_prev_and_truncates_tail() {
    let base = vec![50258, 50259, 50359];
    let prev = 50361;

    // Empty prompt leaves base unchanged
    assert_eq!(
        WhisperApr::prepend_prompt_tokens(base.clone(), &[], prev, 224),
        base
    );

    // Short prompt prepends PREV + prompt + base
    let out = WhisperApr::prepend_prompt_tokens(base.clone(), &[10, 20], prev, 224);
    assert_eq!(out, vec![50361, 10, 20, 50258, 50259, 50359]);

    // Over-budget prompt keeps the tail (most recent max_prompt tokens)
    let truncated = WhisperApr::prepend_prompt_tokens(base, &[1, 2, 3, 4, 5], prev, 2);
    assert_eq!(truncated, vec![50361, 4, 5, 50258, 50259, 50359]);
}

#[test]
fn register_hotword_variants_adds_bare_and_leading_space_deduplicated() {
    let mut booster = HotwordBooster::new();
    let encode = |s: &str| -> Option<Vec<u32>> {
        match s {
            "Rust" => Some(vec![10, 11]),
            " Rust" => Some(vec![20, 21]),
            "SAME" | " SAME" => Some(vec![30]),
            " spaced" => Some(vec![40]),
            _ => None,
        }
    };

    WhisperApr::register_hotword_variants(&mut booster, "Rust", &encode);
    WhisperApr::register_hotword_variants(&mut booster, "SAME", &encode);
    WhisperApr::register_hotword_variants(&mut booster, "   ", &encode);
    WhisperApr::register_hotword_variants(&mut booster, " spaced", &encode);

    let seqs: Vec<&[u32]> = booster
        .hotwords()
        .iter()
        .map(|h| h.tokens.as_slice())
        .collect();
    assert!(seqs.contains(&&[10u32, 11][..]));
    assert!(seqs.contains(&&[20u32, 21][..]));
    assert!(seqs.contains(&&[40u32][..]));
    assert_eq!(seqs.iter().filter(|&&s| s == [30u32]).count(), 1);
    assert_eq!(seqs.len(), 4);
}

#[test]
fn hotword_bias_ignores_prompt_prefix_and_boosts_generated_continuation() {
    let mut booster = HotwordBooster::new();
    booster.add_hotword_with_tokens("Cargo", vec![10, 11], 2.0);

    // Initial prefix happens to end with token 10, but nothing has been generated yet.
    let initial_tokens = [50361, 50258, 10];
    let generated_ctx = WhisperApr::strip_initial_prefix(&initial_tokens, initial_tokens.len());
    let mut logits_at_step0 = vec![0.0f32; 32];
    booster.apply_bias(&mut logits_at_step0, generated_ctx);
    assert!(logits_at_step0[11].abs() < f32::EPSILON);
    assert!(logits_at_step0[10] > 0.0);

    // Once token 10 is actually generated, continuation token 11 gets boosted.
    let with_gen = [50361, 50258, 10, 10];
    let generated_ctx1 = WhisperApr::strip_initial_prefix(&with_gen, initial_tokens.len());
    let mut logits_at_step1 = vec![0.0f32; 32];
    booster.apply_bias(&mut logits_at_step1, generated_ctx1);
    assert!(logits_at_step1[11] > 2.0);
}
