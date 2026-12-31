use super::*;

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_new() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    assert_eq!(encoder.n_layers(), 4);
    assert_eq!(encoder.d_model(), 384);
    assert_eq!(encoder.n_heads(), 6);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_positional_embedding_shape() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    assert_eq!(
        encoder.positional_embedding.len(),
        encoder.max_len * encoder.d_model
    );
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let input = vec![0.0_f32; 10 * 384];
    let output = encoder.forward(&input).expect("forward should succeed");
    assert_eq!(output.len(), 10 * 384);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_size_mismatch() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let input = vec![0.0_f32; 100];
    let result = encoder.forward(&input);
    assert!(result.is_err());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_too_long() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let input = vec![0.0_f32; 2000 * 384];
    let result = encoder.forward(&input);
    assert!(result.is_err());
}

#[test]
fn test_positional_embedding_sinusoidal() {
    let pe = Encoder::create_positional_embedding(100, 64);
    assert!(pe[0].abs() < 1e-5, "sin(0) should be 0");
    assert!((pe[1] - 1.0).abs() < 1e-5, "cos(0) should be 1");
}

#[test]
fn test_positional_embedding_different_positions() {
    let pe = Encoder::create_positional_embedding(100, 64);
    let pos0: Vec<f32> = pe[0..64].to_vec();
    let pos1: Vec<f32> = pe[64..128].to_vec();

    let diff: f32 = pos0
        .iter()
        .zip(pos1.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(diff > 0.1);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_positional_embedding() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let pe = encoder.positional_embedding();
    assert_eq!(pe.len(), encoder.max_len() * encoder.d_model());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_positional_embedding_mut() {
    let config = ModelConfig::tiny();
    let mut encoder = Encoder::new(&config);
    encoder.positional_embedding_mut()[0] = 100.0;
    assert!((encoder.positional_embedding()[0] - 100.0).abs() < f32::EPSILON);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_blocks() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    assert_eq!(encoder.blocks().len(), 4);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_blocks_mut() {
    let config = ModelConfig::tiny();
    let mut encoder = Encoder::new(&config);
    let blocks = encoder.blocks_mut();
    assert_eq!(blocks.len(), 4);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_ln_post() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let ln = encoder.ln_post();
    assert_eq!(ln.normalized_shape, encoder.d_model());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_ln_post_mut() {
    let config = ModelConfig::tiny();
    let mut encoder = Encoder::new(&config);
    encoder.ln_post_mut().weight[0] = 2.0;
    assert!((encoder.ln_post().weight[0] - 2.0).abs() < f32::EPSILON);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_n_mels() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    assert_eq!(encoder.n_mels(), 80);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_conv_frontend() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let frontend = encoder.conv_frontend().expect("Whisper has conv frontend");
    assert_eq!(frontend.n_mels, 80);
    assert_eq!(frontend.d_model, 384);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_conv_frontend_mut() {
    let config = ModelConfig::tiny();
    let mut encoder = Encoder::new(&config);
    encoder
        .conv_frontend_mut()
        .expect("Whisper has conv frontend")
        .conv1
        .bias_mut()[0] = 5.0;
    assert!(
        (encoder
            .conv_frontend()
            .expect("Whisper has conv frontend")
            .conv1
            .bias[0]
            - 5.0)
            .abs()
            < f32::EPSILON
    );
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_mel() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let mel = vec![0.0_f32; 100 * 80];
    let output = encoder.forward_mel(&mel).expect("forward_mel");
    let expected_frames = encoder
        .conv_frontend()
        .expect("Whisper has conv frontend")
        .output_length(100);
    assert_eq!(output.len(), expected_frames * encoder.d_model());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_mel_size_mismatch() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let mel = vec![0.0_f32; 123];
    let result = encoder.forward_mel(&mel);
    assert!(result.is_err());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_batch_empty() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let batch: Vec<Vec<f32>> = Vec::new();
    let results = encoder.forward_batch(&batch).expect("forward_batch");
    assert!(results.is_empty());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_batch_single() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let mel = vec![0.0_f32; 100 * 80];
    let batch = vec![mel];
    let results = encoder.forward_batch(&batch).expect("forward_batch");
    assert_eq!(results.len(), 1);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_encoder_forward_batch_padded_empty() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let batch: Vec<Vec<f32>> = Vec::new();
    let output = encoder.forward_batch_padded(&batch).expect("padded");
    assert!(output.is_empty());
    assert_eq!(output.batch_size, 0);
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_batch_encoder_output_get() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let mel1 = vec![0.1_f32; 100 * 80];
    let mel2 = vec![0.2_f32; 50 * 80];
    let batch = vec![mel1, mel2];

    let output = encoder.forward_batch_padded(&batch).expect("padded");
    assert!(output.get(0).is_some());
    assert!(output.get(1).is_some());
    assert!(output.get(2).is_none());
}

#[test]
#[ignore = "Allocates large model - run with --ignored"]
fn test_batch_encoder_output_total_tokens() {
    let config = ModelConfig::tiny();
    let encoder = Encoder::new(&config);
    let mel1 = vec![0.0_f32; 100 * 80];
    let mel2 = vec![0.0_f32; 50 * 80];
    let batch = vec![mel1, mel2];

    let output = encoder.forward_batch_padded(&batch).expect("padded");
    let total = output.total_tokens();
    let expected = output.seq_lengths.iter().sum::<usize>();
    assert_eq!(total, expected);
}
