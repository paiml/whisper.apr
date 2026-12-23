//! `warmup()` prepares what `transcribe_gpu` uses on the card: the encoder (#202).
//!
//! Running it needs a card, which CI does not have, so this reads the source.

#[test]
fn warmup_uploads_and_runs_the_encoder_only() {
    let source = include_str!("cuda/impl_generated.rs");
    let (_, rest) = source.split_once("pub fn warmup(").expect("warmup");
    let (body, _) = rest.split_once("\n    }\n").expect("the end of warmup");

    assert!(body.contains("upload_encoder_weights_to_gpu"), "{body}");
    for of_the_decoder in ["decoder", "cross_kv", "DECODER"] {
        assert!(!body.contains(of_the_decoder), "{of_the_decoder}: {body}");
    }
}
