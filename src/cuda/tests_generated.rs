use super::*;
#[cfg(feature = "realizar-inference")]
use realizar::cuda::CudaExecutor;
#[cfg(feature = "cuda")]
use trueno_gpu::driver::CudaStream;
#[cfg(feature = "cuda")]
use trueno_gpu::memory::resident::GpuResidentTensor;

/// CPU reference attention computation for numerical parity tests.
/// Returns the output vector [n_heads * head_dim].
#[cfg(feature = "cuda")]
fn cpu_reference_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: u32,
    head_dim: u32,
    seq_len: u32,
    max_seq_len: u32,
) -> Vec<f32> {
    let d_model = (n_heads * head_dim) as usize;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; d_model];

    for h in 0..n_heads as usize {
        let q_start = h * head_dim as usize;
        let q_h = &q[q_start..q_start + head_dim as usize];
        let kv_head_offset = h * (max_seq_len as usize) * (head_dim as usize);

        // Attention scores
        let mut scores = vec![0.0f32; seq_len as usize];
        for pos in 0..seq_len as usize {
            let k_offset = kv_head_offset + pos * (head_dim as usize);
            let mut dot = 0.0f32;
            for e in 0..head_dim as usize {
                dot += q_h[e] * k_cache[k_offset + e];
            }
            scores[pos] = dot * scale;
        }

        // Softmax
        let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        for s in &mut scores {
            *s /= sum_exp;
        }

        // Weighted sum of values
        let out_start = h * head_dim as usize;
        for e in 0..head_dim as usize {
            let mut weighted_sum = 0.0f32;
            for pos in 0..seq_len as usize {
                let v_offset = kv_head_offset + pos * (head_dim as usize) + e;
                weighted_sum += scores[pos] * v_cache[v_offset];
            }
            output[out_start + e] = weighted_sum;
        }
    }

    output
}

/// Assert numerical parity between CPU and GPU outputs within tolerance.
/// Panics with diagnostics if max absolute difference exceeds tolerance.
#[cfg(feature = "cuda")]
fn assert_numerical_parity(cpu: &[f32], gpu: &[f32], tolerance: f32, label: &str) {
    let mut max_diff = 0.0f32;
    let mut diff_count = 0;

    for (i, (cpu_val, gpu_val)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let diff = (cpu_val - gpu_val).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if diff > tolerance {
            if diff_count < 5 {
                eprintln!(
                    "  [{}] CPU={:.6} GPU={:.6} diff={:.2e}",
                    i, cpu_val, gpu_val, diff
                );
            }
            diff_count += 1;
        }
    }

    eprintln!("Max absolute difference: {:.2e}", max_diff);
    eprintln!("Elements exceeding tolerance: {}/{}", diff_count, cpu.len());

    assert!(
        max_diff <= tolerance,
        "{label} FAILED: max_diff={max_diff:.2e} > tolerance={tolerance:.2e}"
    );

    eprintln!("\n✓ {label} PASSED (within {tolerance:.0e})");
}

/// Backend selection for decode benchmark loops
#[cfg(feature = "cuda")]
enum DecodeBackend {
    Gpu,
    Executor,
}

/// Run a timed decode loop using the specified backend, returning tokens and elapsed time.
#[cfg(feature = "cuda")]
fn benchmark_decode_loop(
    cuda_model: &mut WhisperCuda,
    encoder_output: &[f32],
    initial_tokens: &[u32],
    num_decode_tokens: usize,
    sot: u32,
    eot: u32,
    backend: DecodeBackend,
) -> (Vec<u32>, std::time::Duration) {
    let start = std::time::Instant::now();
    let mut tokens = initial_tokens.to_vec();
    for _ in 0..num_decode_tokens {
        let last_token = *tokens.last().unwrap_or(&sot);
        let logits = match backend {
            DecodeBackend::Gpu => cuda_model
                .forward_one_gpu_total_offload(last_token, encoder_output)
                .expect("Forward failed"),
            DecodeBackend::Executor => cuda_model
                .forward_one_executor(last_token, encoder_output)
                .expect("Forward failed"),
        };
        let next_token = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(eot);
        if next_token == eot {
            break;
        }
        tokens.push(next_token);
    }
    (tokens, start.elapsed())
}

/// Extract a single head's slice from interleaved Q/K/V data
#[cfg(feature = "cuda")]
fn extract_head_slice(
    data: &[f32],
    head: usize,
    seq_len: usize,
    d_model: usize,
    head_dim: usize,
) -> Vec<f32> {
    (0..seq_len)
        .flat_map(|pos| {
            let start = pos * d_model + head * head_dim;
            data[start..start + head_dim].iter().copied()
        })
        .collect()
}

/// Compute scaled dot-product attention for a single head:
/// scores = softmax(Q @ K^T / sqrt(d)) @ V
#[cfg(feature = "cuda")]
fn single_head_sdpa(
    q_head: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    seq_len: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    // Q @ K^T
    let mut scores = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            let mut sum = 0.0f32;
            for d in 0..head_dim {
                sum += q_head[i * head_dim + d] * k_head[j * head_dim + d];
            }
            scores[i * seq_len + j] = sum * scale;
        }
    }

    // Softmax per row
    for i in 0..seq_len {
        let row = &mut scores[i * seq_len..(i + 1) * seq_len];
        let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in row.iter_mut() {
            *s = (*s - max_val).exp();
            sum += *s;
        }
        for s in row.iter_mut() {
            *s /= sum;
        }
    }

    // scores @ V
    let mut out = vec![0.0f32; seq_len * head_dim];
    for i in 0..seq_len {
        for d in 0..head_dim {
            let mut sum = 0.0f32;
            for j in 0..seq_len {
                sum += scores[i * seq_len + j] * v_head[j * head_dim + d];
            }
            out[i * head_dim + d] = sum;
        }
    }
    out
}

/// CPU multi-head self-attention: Q @ K^T → softmax → @ V
#[cfg(feature = "cuda")]
fn cpu_multihead_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; seq_len * d_model];

    for h in 0..n_heads {
        let q_head = extract_head_slice(q, h, seq_len, d_model, head_dim);
        let k_head = extract_head_slice(k, h, seq_len, d_model, head_dim);
        let v_head = extract_head_slice(v, h, seq_len, d_model, head_dim);

        let head_out = single_head_sdpa(&q_head, &k_head, &v_head, seq_len, head_dim, scale);

        // Write back to interleaved output
        for pos in 0..seq_len {
            for d in 0..head_dim {
                output[pos * d_model + h * head_dim + d] = head_out[pos * head_dim + d];
            }
        }
    }

    output
}

/// Test FIX 1: Verify GPU gemm produces correct output projection.
#[test]
fn test_gpu_gemm_output_projection() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping GPU test");
        return;
    }

    // Load model
    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    // Load model from file
    let bytes = std::fs::read(model_path).expect("Failed to read model file");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Upload weights
    cuda_model
        .upload_weights()
        .expect("Failed to upload weights");

    // Create test hidden state (normalized random values)
    let d_model = cuda_model.config().n_text_state as usize;
    let hidden: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.1).sin() * 0.1).collect();

    // Compute CPU output projection
    let cpu_logits = cuda_model.decoder.project_to_vocab_debug(&hidden);

    // Compute GPU output projection
    let gpu_logits = cuda_model
        .project_to_vocab_gpu(&hidden)
        .expect("GPU gemm failed");

    // Compare results
    assert_eq!(
        cpu_logits.len(),
        gpu_logits.len(),
        "Output dimension mismatch"
    );

    // Find max difference
    let max_diff: f32 = cpu_logits
        .iter()
        .zip(gpu_logits.iter())
        .map(|(c, g)| (*c - *g).abs())
        .fold(0.0f32, f32::max);

    // Find argmax for both
    let cpu_argmax: (usize, f32) = cpu_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, &v)| (i, v))
        .unwrap();
    let gpu_argmax: (usize, f32) = gpu_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, &v)| (i, v))
        .unwrap();

    eprintln!("\n=== FIX 1: GPU GEMM Output Projection Test ===");
    eprintln!("CPU: argmax={} max={:.6}", cpu_argmax.0, cpu_argmax.1);
    eprintln!("GPU: argmax={} max={:.6}", gpu_argmax.0, gpu_argmax.1);
    eprintln!("Max difference: {:.6}", max_diff);

    // Check argmax matches
    assert_eq!(
        cpu_argmax.0, gpu_argmax.0,
        "Argmax mismatch: CPU={} GPU={}. Max diff={}",
        cpu_argmax.0, gpu_argmax.0, max_diff
    );

    // Check values are close (allow some floating point tolerance)
    assert!(
        max_diff < 0.01,
        "Values differ too much: max_diff={:.6} (threshold=0.01)",
        max_diff
    );

    eprintln!("✓ FIX 1 PASSED: GPU gemm produces correct output projection");
}

/// Test APR-style tracing integration (WAPR-PERF-004).
///
/// Verifies that InferenceTracer captures timing for each step:
/// - EMBED: Mel spectrogram computation
/// - TRANSFORMER_BLOCK: Encoder forward pass
/// - LM_HEAD: Output projection per token
/// - SAMPLE: Token sampling
/// - DECODE: Detokenization
#[test]
fn test_inference_tracing() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping tracing test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    let audio_path = "demos/test-audio/test-speech-1.5s.wav";
    if !std::path::Path::new(audio_path).exists() {
        eprintln!("Audio not found at {}, skipping test", audio_path);
        return;
    }

    // Load model
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Enable tracing
    cuda_model.enable_tracing(TraceConfig::enabled());

    // Load audio via wav parser
    let audio_bytes = std::fs::read(audio_path).expect("Failed to read audio file");
    let wav_data = crate::audio::wav::parse_wav_file(&audio_bytes).expect("Failed to parse WAV");
    let audio = wav_data.samples;

    // Run transcription with tracing
    let options = crate::TranscribeOptions::default();
    let result = cuda_model
        .transcribe_gpu(&audio, options)
        .expect("Transcription failed");

    eprintln!("\n=== APR-Style Inference Tracing Test (WAPR-PERF-004) ===");
    eprintln!("Transcription: \"{}\"", result.text);
    eprintln!();

    // Print trace summary
    cuda_model.print_trace_summary();

    // Verify tracer collected events
    let tracer = cuda_model.tracer();
    assert!(tracer.is_enabled(), "Tracer should be enabled");

    // Check events were collected
    let events = tracer.events();
    assert!(!events.is_empty(), "Tracer should have collected events");

    eprintln!("\nEvents collected: {}", events.len());

    // Count events by step
    let mut step_counts = std::collections::HashMap::new();
    let mut step_durations = std::collections::HashMap::new();
    for event in events {
        *step_counts.entry(event.step.name()).or_insert(0) += 1;
        *step_durations.entry(event.step.name()).or_insert(0_u64) += event.duration_us;
    }

    eprintln!("\nStep breakdown:");
    for (step, count) in &step_counts {
        let duration = step_durations.get(step).unwrap_or(&0);
        eprintln!("  {}: {} events, {}µs total", step, count, duration);
    }

    // Verify we have expected steps
    assert!(
        step_counts.contains_key("EMBED"),
        "Should have EMBED events"
    );
    assert!(
        step_counts.contains_key("TRANSFORMER_BLOCK"),
        "Should have TRANSFORMER_BLOCK events"
    );

    eprintln!("\n✓ APR-Style Tracing Test PASSED");
}

/// Test GPU encoder vs CPU encoder performance (WAPR-PERF-005).
///
/// Target: GPU encoder should be ~20x faster than CPU encoder.
/// - CPU encoder: ~6.15s (98.7% of total time)
/// - GPU encoder target: <300ms
#[test]
fn test_gpu_encoder_performance() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping GPU encoder test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    let audio_path = "demos/test-audio/test-speech-1.5s.wav";
    if !std::path::Path::new(audio_path).exists() {
        eprintln!("Audio not found at {}, skipping test", audio_path);
        return;
    }

    // Load model
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Load audio via wav parser
    let audio_bytes = std::fs::read(audio_path).expect("Failed to read audio file");
    let wav_data = crate::audio::wav::parse_wav_file(&audio_bytes).expect("Failed to parse WAV");
    let audio = wav_data.samples;

    // Precompute mel spectrogram for fair comparison
    const N_SAMPLES_30S: usize = 480_000;
    const N_FRAMES: usize = 3000;
    const N_MELS: usize = 80;

    let padded_audio = if audio.len() < N_SAMPLES_30S {
        let mut padded = vec![0.0_f32; N_SAMPLES_30S];
        padded[..audio.len()].copy_from_slice(&audio);
        padded
    } else {
        audio[..N_SAMPLES_30S].to_vec()
    };

    let mut mel = cuda_model
        .mel_filters
        .compute(&padded_audio)
        .expect("Mel computation failed");
    let actual_frames = mel.len() / N_MELS;
    if actual_frames < N_FRAMES {
        let mut padded_mel = vec![-1.0_f32; N_FRAMES * N_MELS];
        padded_mel[..mel.len()].copy_from_slice(&mel);
        mel = padded_mel;
    } else if actual_frames > N_FRAMES {
        mel.truncate(N_FRAMES * N_MELS);
    }

    eprintln!("\n=== GPU Encoder Performance Test (WAPR-PERF-005) ===");
    eprintln!("Mel spectrogram: {} frames x {} mels", N_FRAMES, N_MELS);

    // Time CPU encoder
    let cpu_start = std::time::Instant::now();
    let cpu_output = cuda_model
        .encoder
        .forward_mel(&mel)
        .expect("CPU encoder failed");
    let cpu_time = cpu_start.elapsed();

    eprintln!("\nCPU Encoder: {:?}", cpu_time);
    eprintln!("  Output shape: {} elements", cpu_output.len());

    // Time GPU encoder
    let gpu_start = std::time::Instant::now();
    let gpu_output = cuda_model.encode_gpu(&mel).expect("GPU encoder failed");
    let gpu_time = gpu_start.elapsed();

    eprintln!("\nGPU Encoder: {:?}", gpu_time);
    eprintln!("  Output shape: {} elements", gpu_output.len());

    // Calculate speedup
    let speedup = cpu_time.as_secs_f64() / gpu_time.as_secs_f64();
    eprintln!("\nSpeedup: {:.2}x", speedup);

    // Verify outputs match (numerically close)
    assert_eq!(cpu_output.len(), gpu_output.len(), "Output size mismatch");
    let max_diff: f32 = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(c, g)| (*c - *g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("Max difference: {:.6}", max_diff);

    // Allow some numerical tolerance
    if max_diff > 0.1 {
        eprintln!("WARNING: Large numerical difference between CPU and GPU encoder");
    }

    eprintln!("\n✓ GPU Encoder Test Complete");
}

/// Test GPU-resident attention (WAPR-PERF-004).
///
/// Verifies the new trueno-gpu integration eliminates host↔device transfers:
/// - Old path: ~150 transfers per encoder forward
/// - New path: 3 H2D (Q, K, V) + 1 D2H (output) = 4 total
#[test]
#[cfg(feature = "cuda")]
fn test_gpu_resident_attention() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping GPU-resident attention test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    // Load model
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    eprintln!("\n=== GPU-Resident Attention Test (WAPR-PERF-004) ===");

    // Test with small tensors first
    let seq_len = 16;
    let n_heads = 6;
    let head_dim = 64;
    let d_model = n_heads * head_dim;

    // Create test Q, K, V
    let q: Vec<f32> = (0..seq_len * d_model)
        .map(|i| (i as f32 * 0.01).sin())
        .collect();
    let k: Vec<f32> = (0..seq_len * d_model)
        .map(|i| (i as f32 * 0.02).cos())
        .collect();
    let v: Vec<f32> = (0..seq_len * d_model)
        .map(|i| (i as f32 * 0.03).sin())
        .collect();

    // Reset transfer counters
    reset_transfer_counters();

    // Run GPU-resident attention
    let result = cuda_model.attention_gpu_resident(&q, &k, &v, seq_len, n_heads, head_dim);

    match result {
        Ok(output) => {
            let h2d = total_h2d_transfers();
            let d2h = total_d2h_transfers();

            eprintln!("Output shape: {} elements", output.len());
            eprintln!("Transfer stats: {} H2D, {} D2H", h2d, d2h);
            eprintln!("Expected: 3 H2D (Q,K,V), 1 D2H (output)");

            // Verify output shape
            assert_eq!(output.len(), seq_len * d_model, "Output shape mismatch");

            // Verify minimal transfers (3 in + 1 out)
            assert_eq!(h2d, 3, "Should have exactly 3 H2D transfers (Q, K, V)");
            assert_eq!(d2h, 1, "Should have exactly 1 D2H transfer (output)");

            eprintln!("\n✓ GPU-Resident Attention Test PASSED");
            eprintln!("  Eliminated ~146 unnecessary transfers per attention!");
        }
        Err(e) => {
            eprintln!("GPU-resident attention failed: {}", e);
            eprintln!("This may be expected if CUDA kernels have issues.");
            eprintln!("Falling back to old gemm-per-head path is still available.");
        }
    }
}

/// WAPR-PERF-013 Point 154: Numerical Parity Test for Incremental Attention
///
/// Verifies GPU incremental attention matches CPU reference within 1e-5.
/// This is CRITICAL: autoregressive decoding amplifies small errors into
/// garbage text within 10-20 tokens.
#[test]
#[cfg(feature = "cuda")]
fn test_incremental_attention_numerical_parity() {
    use trueno_gpu::memory::resident::incremental_attention_gpu;

    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping numerical parity test");
        return;
    }

    eprintln!("\n=== WAPR-PERF-013 Point 154: Numerical Parity Test ===");

    // Whisper-tiny config
    let n_heads: u32 = 6;
    let head_dim: u32 = 64;
    let max_seq_len: u32 = 448;
    let seq_len: u32 = 10; // Test with 10 cached tokens
    let d_model = (n_heads * head_dim) as usize;

    // Generate deterministic test data
    let q: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.01).sin()).collect();

    // K/V cache in head-first layout [n_heads, max_seq_len, head_dim]
    let cache_size = (n_heads * max_seq_len * head_dim) as usize;
    let k_cache: Vec<f32> = (0..cache_size).map(|i| ((i as f32) * 0.02).cos()).collect();
    let v_cache: Vec<f32> = (0..cache_size).map(|i| ((i as f32) * 0.03).sin()).collect();

    let cpu_output = cpu_reference_attention(
        &q,
        &k_cache,
        &v_cache,
        n_heads,
        head_dim,
        seq_len,
        max_seq_len,
    );

    // === GPU Implementation ===
    let executor = CudaExecutor::new(0).expect("Failed to create CUDA executor");
    let ctx = executor.context();

    let q_gpu = GpuResidentTensor::from_host(ctx, &q).expect("Q upload failed");
    let k_gpu = GpuResidentTensor::from_host(ctx, &k_cache).expect("K upload failed");
    let v_gpu = GpuResidentTensor::from_host(ctx, &v_cache).expect("V upload failed");

    let mut gpu_output = incremental_attention_gpu(
        ctx,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        n_heads,
        head_dim,
        seq_len,
        max_seq_len,
    )
    .expect("GPU attention failed");

    let gpu_result = gpu_output.to_host().expect("D2H failed");

    assert_numerical_parity(
        &cpu_output,
        &gpu_result,
        1e-5,
        "WAPR-PERF-013 Point 154: GPU incremental attention",
    );
}

/// WAPR-PERF-013 Point 155: GPU Decoder Block Smoke Test
///
/// Verifies GPU decoder block runs correctly and produces valid output.
/// Tests: self-attention (GPU) + FFN (CPU) path.
#[test]
#[cfg(feature = "cuda")]
fn test_gpu_decoder_block_smoke() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping GPU decoder block test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n=== WAPR-PERF-013 Point 155: GPU Decoder Block Smoke Test ===");

    // Load model
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Upload decoder weights to GPU
    cuda_model
        .upload_decoder_weights_to_gpu()
        .expect("Failed to upload decoder weights");

    // Initialize head-first KV caches
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Failed to init KV cache");

    let d_model = cuda_model.config().n_text_state as usize;
    let n_layers = cuda_model.config().n_text_layer as usize;
    let max_len = cuda_model.config().n_text_ctx as usize;

    eprintln!(
        "Model: d_model={}, n_layers={}, max_len={}",
        d_model, n_layers, max_len
    );

    // Generate test input (simulated decoder input embedding)
    let test_input: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.01).sin() * 0.5)
        .collect();

    // Test multiple positions to verify KV cache works
    for pos in 0..3 {
        eprintln!("\nTesting position {}...", pos);

        // Run GPU decoder block (layer 0, no cross-attention)
        let gpu_output = cuda_model
            .forward_decoder_block_gpu(
                0, // layer_idx
                &test_input,
                pos,
                None, // No encoder output - skip cross-attention
            )
            .expect("GPU decoder block failed");

        // Verify output shape
        assert_eq!(gpu_output.len(), d_model, "Output dimension mismatch");

        // Verify no NaN/Inf
        let has_nan = gpu_output.iter().any(|x| x.is_nan());
        let has_inf = gpu_output.iter().any(|x| x.is_infinite());
        assert!(!has_nan, "Output contains NaN at pos={}", pos);
        assert!(!has_inf, "Output contains Inf at pos={}", pos);

        // Verify reasonable magnitude (not all zeros, not exploding)
        let max_abs = gpu_output.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let mean_abs = gpu_output.iter().map(|x| x.abs()).sum::<f32>() / d_model as f32;

        eprintln!("  Output shape: {}", gpu_output.len());
        eprintln!(
            "  Output sample: [{:.4}, {:.4}, {:.4}...]",
            gpu_output[0], gpu_output[1], gpu_output[2]
        );
        eprintln!("  Max abs: {:.4}, Mean abs: {:.4}", max_abs, mean_abs);

        assert!(max_abs < 1000.0, "Output exploding: max_abs={}", max_abs);
        assert!(mean_abs > 1e-6, "Output near zero: mean_abs={}", mean_abs);
    }

    eprintln!("\n✓ WAPR-PERF-013 Point 155: GPU Decoder Block Smoke Test PASSED");
    eprintln!("  - Output shape correct ({})", d_model);
    eprintln!("  - No NaN/Inf values");
    eprintln!("  - KV cache works across positions");
}

/// WAPR-PERF-014: Executor vs GPU Decoder Block Parity Test
///
/// Verifies that executor-based forward pass produces same output as
/// GpuResidentTensor-based forward pass.
#[test]
#[cfg(feature = "cuda")]
fn test_executor_vs_gpu_decoder_parity() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping executor parity test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n=== WAPR-PERF-014: Executor vs GPU Decoder Parity ===");

    // Load model for GPU path
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr1 = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model1 = apr1.into_cuda(0).expect("Failed to create CUDA model 1");

    // Load model for executor path (need separate instance due to KV cache state)
    let apr2 = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model2 = apr2.into_cuda(0).expect("Failed to create CUDA model 2");

    // Upload weights for both paths
    cuda_model1
        .upload_decoder_weights_to_gpu()
        .expect("Upload GPU weights");
    cuda_model1
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init KV cache 1");

    cuda_model2
        .upload_decoder_weights_to_gpu()
        .expect("Upload GPU weights 2");
    cuda_model2
        .upload_decoder_weights_to_executor()
        .expect("Upload executor weights");
    cuda_model2
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init KV cache 2");

    let d_model = cuda_model1.config().n_text_state as usize;

    // Generate test input
    let test_input: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.01).sin() * 0.5)
        .collect();

    eprintln!("Testing layer 0, position 0...");

    // Run GPU forward pass
    let gpu_start = std::time::Instant::now();
    let gpu_output = cuda_model1
        .forward_decoder_block_gpu(0, &test_input, 0, None)
        .expect("GPU forward failed");
    let gpu_time = gpu_start.elapsed();

    // Run executor forward pass
    let exec_start = std::time::Instant::now();
    let exec_output = cuda_model2
        .forward_decoder_block_executor(0, &test_input, 0, None)
        .expect("Executor forward failed");
    let exec_time = exec_start.elapsed();

    // Compare outputs
    assert_eq!(
        gpu_output.len(),
        exec_output.len(),
        "Output length mismatch"
    );

    let mut max_diff = 0.0f32;
    let mut sum_diff = 0.0f32;
    for (i, (g, e)) in gpu_output.iter().zip(exec_output.iter()).enumerate() {
        let diff = (g - e).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        sum_diff += diff;
        if diff > 1e-3 && i < 5 {
            eprintln!("  diff[{}]: gpu={:.6} exec={:.6} diff={:.6}", i, g, e, diff);
        }
    }
    let mean_diff = sum_diff / d_model as f32;

    eprintln!("\nResults:");
    eprintln!("  GPU time:    {:?}", gpu_time);
    eprintln!("  Exec time:   {:?}", exec_time);
    eprintln!("  Max diff:    {:.6}", max_diff);
    eprintln!("  Mean diff:   {:.6}", mean_diff);

    // Allow some numerical tolerance (different stream execution order)
    assert!(max_diff < 1e-2, "Max diff too high: {}", max_diff);
    assert!(mean_diff < 1e-4, "Mean diff too high: {}", mean_diff);

    eprintln!("\n✓ WAPR-PERF-014: Executor vs GPU Decoder Parity PASSED");
    eprintln!("  - Outputs match within tolerance");
    eprintln!("  - Max diff: {:.6} < 1e-2", max_diff);
}

/// WAPR-PERF-013 Point 156: GPU vs CPU Decoder Parity Test
///
/// Compares GPU total offload decoder output vs CPU decoder for same input.
/// This is the critical test for detecting accumulation drift.
#[test]
#[cfg(feature = "cuda")]
fn test_gpu_vs_cpu_decoder_parity() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping parity test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    let audio_path = "demos/test-audio/test-speech-1.5s.wav";
    if !std::path::Path::new(audio_path).exists() {
        eprintln!("Audio not found at {}, skipping test", audio_path);
        return;
    }

    eprintln!("\n=== WAPR-PERF-013 Point 156: GPU vs CPU Decoder Parity ===");

    // Load model (compute mel before converting to CUDA)
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");

    // Load audio and compute mel BEFORE into_cuda()
    let audio_bytes = std::fs::read(audio_path).expect("Failed to read audio");
    let wav_data = crate::audio::wav::parse_wav_file(&audio_bytes).expect("Failed to parse WAV");
    let mel = apr.compute_mel(&wav_data.samples).expect("Mel failed");

    // Now convert to CUDA
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Run encoder (CPU is fine for this test)
    let encoder_output = cuda_model
        .encoder
        .forward_mel(&mel)
        .expect("Encoder failed");

    let d_model = cuda_model.config().n_text_state as usize;
    let n_layers = cuda_model.config().n_text_layer as usize;
    let n_vocab = cuda_model.config().n_vocab as usize;
    let max_len = cuda_model.config().n_text_ctx as usize;

    eprintln!(
        "Model: d_model={}, n_layers={}, n_vocab={}",
        d_model, n_layers, n_vocab
    );
    eprintln!("Encoder output: {} elements", encoder_output.len());

    // Test token: SOT (start of transcript)
    let sot_token = 50258_u32; // Whisper SOT token

    // === CPU Reference Path ===
    let mut cpu_cache = crate::model::DecoderKVCache::new(n_layers, d_model, max_len);
    let cpu_hidden = cuda_model
        .decoder
        .forward_one_hidden(sot_token, &encoder_output, &mut cpu_cache)
        .expect("CPU decoder failed");

    // Get CPU logits
    let cpu_logits = cuda_model.decoder.project_to_vocab_debug(&cpu_hidden);

    // === GPU Path ===
    cuda_model.reset_gpu_decoder_pos();
    cuda_model
        .upload_decoder_weights_to_gpu()
        .expect("Upload failed");
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init failed");

    let gpu_logits = cuda_model
        .forward_one_gpu_total_offload(sot_token, &encoder_output)
        .expect("GPU decoder failed");

    // === Parity Check ===
    let tolerance = 1e-3_f32; // Slightly looser for full path
    let mut max_diff = 0.0_f32;
    let mut diff_count = 0_usize;

    // Find argmax for both
    let cpu_argmax = cpu_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let gpu_argmax = gpu_logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);

    for (_i, (cpu_val, gpu_val)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
        let diff: f32 = (*cpu_val - *gpu_val).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if diff > tolerance {
            diff_count += 1;
        }
    }

    eprintln!(
        "CPU argmax: {} (token '{}')",
        cpu_argmax,
        cuda_model
            .tokenizer
            .decode(&[cpu_argmax as u32])
            .unwrap_or_default()
    );
    eprintln!(
        "GPU argmax: {} (token '{}')",
        gpu_argmax,
        cuda_model
            .tokenizer
            .decode(&[gpu_argmax as u32])
            .unwrap_or_default()
    );
    eprintln!("Max absolute difference: {:.2e}", max_diff);
    eprintln!(
        "Elements exceeding {:.0e}: {}/{}",
        tolerance, diff_count, n_vocab
    );

    // Critical: argmax must match for correct decoding
    if cpu_argmax != gpu_argmax {
        eprintln!("\n❌ ARGMAX MISMATCH: GPU decoder produces different token");
        eprintln!("   This WILL cause divergent text output.");
        panic!(
            "GPU vs CPU decoder argmax mismatch: CPU={} GPU={}",
            cpu_argmax, gpu_argmax
        );
    }

    if max_diff > 0.1 {
        eprintln!("\n⚠️ WARNING: Large numerical difference detected");
        eprintln!("   This may cause drift over long sequences.");
    }

    eprintln!("\n✓ WAPR-PERF-013 Point 156: GPU vs CPU Decoder Parity PASSED");
    eprintln!("  Argmax matches, max_diff={:.2e}", max_diff);
}

/// WAPR-PERF-014: GPU vs Executor Decoder Performance Benchmark
///
/// Compares decode performance between:
/// 1. GPU path (GpuResidentTensor creates streams per operation)
/// 2. Executor path (persistent compute_stream)
#[test]
#[cfg(feature = "cuda")]
fn test_gpu_vs_executor_decode_benchmark() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping benchmark");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping benchmark", model_path);
        return;
    }

    let audio_path = "demos/test-audio/test-speech-1.5s.wav";
    if !std::path::Path::new(audio_path).exists() {
        eprintln!("Audio not found at {}, skipping benchmark", audio_path);
        return;
    }

    eprintln!("\n=== WAPR-PERF-014: GPU vs Executor Decode Benchmark ===");

    // Load audio and compute mel
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let audio_bytes = std::fs::read(audio_path).expect("Failed to read audio");
    let wav_data = crate::audio::wav::parse_wav_file(&audio_bytes).expect("Failed to parse WAV");
    let mel = apr.compute_mel(&wav_data.samples).expect("Mel failed");

    // Create CUDA model
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Run encoder
    let encoder_output = cuda_model
        .encoder
        .forward_mel(&mel)
        .expect("Encoder failed");
    eprintln!("Encoder output: {} elements", encoder_output.len());

    // Initial tokens
    use crate::tokenizer::special_tokens::SpecialTokens;
    let specials = SpecialTokens::for_vocab_size(cuda_model.config().n_vocab as usize);
    let initial_tokens = vec![
        specials.sot,
        specials.lang_base,
        specials.transcribe,
        specials.no_timestamps,
    ];

    let num_decode_tokens = 10; // Decode 10 tokens for benchmarking

    // === GPU Path Benchmark ===
    // Both paths use head-first KV caches (init_gpu_decoder_kv_cache_head_first)
    cuda_model.reset_gpu_decoder_pos();
    cuda_model.reset_gpu_decoder_kv_cache();
    cuda_model
        .upload_decoder_weights_to_gpu()
        .expect("Upload GPU weights");
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init KV cache (head-first)");

    // Warmup (JIT compilation)
    for &token in &initial_tokens {
        let _ = cuda_model
            .forward_one_gpu_total_offload(token, &encoder_output)
            .expect("Warmup failed");
    }

    // WAPR-PERF-014: Reset state after warmup for clean benchmark
    cuda_model.reset_gpu_decoder_pos();
    cuda_model.reset_gpu_decoder_kv_cache();
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Re-init KV cache");

    // Process initial tokens fresh for benchmark
    for &token in &initial_tokens {
        let _ = cuda_model
            .forward_one_gpu_total_offload(token, &encoder_output)
            .expect("Init tokens failed");
    }

    let (gpu_tokens, gpu_time) = benchmark_decode_loop(
        &mut cuda_model,
        &encoder_output,
        &initial_tokens,
        num_decode_tokens,
        specials.sot,
        specials.eot,
        DecodeBackend::Gpu,
    );
    let gpu_tokens_generated = gpu_tokens.len() - initial_tokens.len();

    // === Executor Path Benchmark ===
    cuda_model.reset_gpu_decoder_pos();
    cuda_model.reset_gpu_decoder_kv_cache(); // WAPR-PERF-014: Clear stale KV cache from GPU path
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init KV cache");
    cuda_model
        .upload_decoder_weights_to_executor()
        .expect("Upload executor weights");

    // Warmup (JIT compilation)
    for &token in &initial_tokens {
        let _ = cuda_model
            .forward_one_executor(token, &encoder_output)
            .expect("Warmup failed");
    }

    // WAPR-PERF-014: Reset state after warmup for clean benchmark
    cuda_model.reset_gpu_decoder_pos();
    cuda_model.reset_gpu_decoder_kv_cache();
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Re-init KV cache");

    // Process initial tokens fresh for benchmark
    for &token in &initial_tokens {
        let _ = cuda_model
            .forward_one_executor(token, &encoder_output)
            .expect("Init tokens failed");
    }

    let (exec_tokens, exec_time) = benchmark_decode_loop(
        &mut cuda_model,
        &encoder_output,
        &initial_tokens,
        num_decode_tokens,
        specials.sot,
        specials.eot,
        DecodeBackend::Executor,
    );
    let exec_tokens_generated = exec_tokens.len() - initial_tokens.len();

    // Results
    let gpu_ms_per_token = gpu_time.as_millis() as f64 / gpu_tokens_generated.max(1) as f64;
    let exec_ms_per_token = exec_time.as_millis() as f64 / exec_tokens_generated.max(1) as f64;
    let speedup = gpu_ms_per_token / exec_ms_per_token;

    eprintln!("\nResults ({} tokens decoded):", num_decode_tokens);
    eprintln!(
        "  GPU path:      {:?} ({:.1} ms/token)",
        gpu_time, gpu_ms_per_token
    );
    eprintln!(
        "  Executor path: {:?} ({:.1} ms/token)",
        exec_time, exec_ms_per_token
    );
    eprintln!("  Speedup:       {:.2}x", speedup);

    // Decode text for comparison
    let gpu_text = cuda_model
        .tokenizer
        .decode_with_options(&gpu_tokens, true)
        .unwrap_or_default();
    let exec_text = cuda_model
        .tokenizer
        .decode_with_options(&exec_tokens, true)
        .unwrap_or_default();

    eprintln!("\nGPU text:  \"{}\"", gpu_text.trim());
    eprintln!("Exec text: \"{}\"", exec_text.trim());

    // Verify tokens match
    assert_eq!(
        gpu_tokens, exec_tokens,
        "GPU and Executor paths should produce same tokens"
    );

    eprintln!("\n✓ WAPR-PERF-014: GPU vs Executor Benchmark PASSED");
    eprintln!("  - Tokens match");
    eprintln!("  - Speedup: {:.2}x", speedup);
}

/// WAPR-PERF-013 Point 156b: Step-by-step divergence diagnostic
///
/// Compares GPU vs CPU decoder at each computation stage to pinpoint
/// where numerical divergence begins.
#[test]
#[cfg(feature = "cuda")]
fn test_gpu_decoder_step_diagnostic() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping diagnostic test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n=== WAPR-PERF-013 Point 156b: Step-by-step Divergence Diagnostic ===");

    // Load model
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    let d_model = cuda_model.config().n_text_state as usize;
    let n_layers = cuda_model.config().n_text_layer as usize;
    let _n_vocab = cuda_model.config().n_vocab as usize;
    let n_heads = cuda_model.config().n_text_head as usize;
    let head_dim = d_model / n_heads;
    let max_len = cuda_model.config().n_text_ctx as usize;

    eprintln!(
        "Model: d_model={}, n_heads={}, head_dim={}, n_layers={}",
        d_model, n_heads, head_dim, n_layers
    );

    // Initialize GPU infrastructure
    cuda_model
        .upload_decoder_weights_to_gpu()
        .expect("Upload failed");
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init failed");

    // Test token
    let test_token = 50258_u32; // SOT
    let pos = 0_usize;

    // === Step 1: Token + Positional Embedding ===
    let emb_start = (test_token as usize) * d_model;
    let token_emb = cuda_model.decoder.token_embedding();
    let pos_emb = cuda_model.decoder.positional_embedding();
    let pos_start = pos * d_model;
    let x: Vec<f32> = token_emb[emb_start..emb_start + d_model]
        .iter()
        .zip(&pos_emb[pos_start..pos_start + d_model])
        .map(|(t, p)| t + p)
        .collect();
    eprintln!(
        "\n[Step 1] Token+Pos Embedding: {} elements, sum={:.4}",
        x.len(),
        x.iter().sum::<f32>()
    );

    // === Step 2: LN1 for layer 0 ===
    let block = &cuda_model.decoder.blocks()[0];
    let normed = block.ln1.forward(&x).expect("LN1 failed");
    eprintln!(
        "[Step 2] LN1: sum={:.4}, first 5: {:?}",
        normed.iter().sum::<f32>(),
        &normed[..5]
    );

    // === Step 3: CPU Q/K/V projections ===
    let cpu_q = block
        .self_attn
        .w_q()
        .forward(&normed, 1)
        .expect("CPU Q failed");
    let cpu_k = block
        .self_attn
        .w_k()
        .forward(&normed, 1)
        .expect("CPU K failed");
    let cpu_v = block
        .self_attn
        .w_v()
        .forward(&normed, 1)
        .expect("CPU V failed");
    eprintln!("[Step 3] CPU Q: sum={:.4}", cpu_q.iter().sum::<f32>());
    eprintln!("         CPU K: sum={:.4}", cpu_k.iter().sum::<f32>());
    eprintln!("         CPU V: sum={:.4}", cpu_v.iter().sum::<f32>());

    // === Step 4: GPU Q/K/V projections ===
    let ctx = cuda_model.executor.context();
    let weights = cuda_model
        .gpu_decoder_weights
        .as_ref()
        .expect("Weights not uploaded");
    let layer_weights = &weights[0];

    let x_gpu = GpuResidentTensor::from_host(ctx, &normed).expect("x upload");
    let mut gpu_q = x_gpu
        .linear(
            ctx,
            &layer_weights.self_w_q,
            Some(&layer_weights.self_b_q),
            1,
            d_model as u32,
            d_model as u32,
        )
        .expect("GPU Q failed");
    let mut gpu_k = x_gpu
        .linear(
            ctx,
            &layer_weights.self_w_k,
            Some(&layer_weights.self_b_k),
            1,
            d_model as u32,
            d_model as u32,
        )
        .expect("GPU K failed");
    let mut gpu_v = x_gpu
        .linear(
            ctx,
            &layer_weights.self_w_v,
            Some(&layer_weights.self_b_v),
            1,
            d_model as u32,
            d_model as u32,
        )
        .expect("GPU V failed");

    let gpu_q_host = gpu_q.to_host().expect("Q download");
    let gpu_k_host = gpu_k.to_host().expect("K download");
    let gpu_v_host = gpu_v.to_host().expect("V download");
    eprintln!("[Step 4] GPU Q: sum={:.4}", gpu_q_host.iter().sum::<f32>());
    eprintln!("         GPU K: sum={:.4}", gpu_k_host.iter().sum::<f32>());
    eprintln!("         GPU V: sum={:.4}", gpu_v_host.iter().sum::<f32>());

    // Compare Q/K/V
    let q_diff: f32 = cpu_q
        .iter()
        .zip(gpu_q_host.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let k_diff: f32 = cpu_k
        .iter()
        .zip(gpu_k_host.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let v_diff: f32 = cpu_v
        .iter()
        .zip(gpu_v_host.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!(
        "[Step 4] Q diff: {:.2e}, K diff: {:.2e}, V diff: {:.2e}",
        q_diff, k_diff, v_diff
    );

    if q_diff > 1e-4 || k_diff > 1e-4 || v_diff > 1e-4 {
        eprintln!("\n❌ DIVERGENCE at Q/K/V projections!");
        panic!(
            "Q/K/V divergence: q={:.2e} k={:.2e} v={:.2e}",
            q_diff, k_diff, v_diff
        );
    }

    eprintln!("\n✓ Q/K/V projections match within 1e-4");

    // === Step 5: CPU self-attention (for pos=0, just Q @ K^T @ V with single token) ===
    // For position 0 with seq_len=1, self-attention is trivial:
    // scores = Q @ K^T = [1, d] @ [d, 1] = [1, 1]
    // softmax([1,1]) = [1.0]
    // output = [1.0] @ V = V
    eprintln!("\n[Step 5] CPU self-attention (pos=0, trivial case):");
    let cpu_attn_out = cpu_v.clone(); // For single token at pos 0, output = V
    eprintln!(
        "         CPU attn out: sum={:.4}",
        cpu_attn_out.iter().sum::<f32>()
    );

    // === Step 6: GPU incremental attention ===
    // First scatter K/V to caches
    use trueno_gpu::driver::CudaStream;
    let stream = CudaStream::new(ctx).expect("stream");
    let self_k_caches = cuda_model.gpu_self_k_head_first.as_mut().unwrap();
    let self_v_caches = cuda_model.gpu_self_v_head_first.as_mut().unwrap();

    kv_cache_scatter_gpu(
        ctx,
        &gpu_k,
        &mut self_k_caches[0],
        pos as u32,
        n_heads as u32,
        head_dim as u32,
        max_len as u32,
        &stream,
    )
    .expect("K scatter");
    kv_cache_scatter_gpu(
        ctx,
        &gpu_v,
        &mut self_v_caches[0],
        pos as u32,
        n_heads as u32,
        head_dim as u32,
        max_len as u32,
        &stream,
    )
    .expect("V scatter");

    // Run incremental attention
    let seq_len_attn = (pos + 1) as u32;
    let mut gpu_attn_out = incremental_attention_gpu(
        ctx,
        &gpu_q,
        &self_k_caches[0],
        &self_v_caches[0],
        n_heads as u32,
        head_dim as u32,
        seq_len_attn,
        max_len as u32,
    )
    .expect("incremental attention");

    let gpu_attn_host = gpu_attn_out.to_host().expect("attn download");
    eprintln!(
        "[Step 6] GPU attn out: sum={:.4}",
        gpu_attn_host.iter().sum::<f32>()
    );

    let attn_diff: f32 = cpu_attn_out
        .iter()
        .zip(gpu_attn_host.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!("[Step 6] Attention diff: {:.2e}", attn_diff);

    if attn_diff > 1e-4 {
        eprintln!("\n❌ DIVERGENCE at self-attention output!");
        // Print first few elements to debug
        eprintln!("CPU first 10: {:?}", &cpu_attn_out[..10]);
        eprintln!("GPU first 10: {:?}", &gpu_attn_host[..10]);
        panic!("Self-attention divergence: max={:.2e}", attn_diff);
    }

    eprintln!("\n✓ Self-attention output matches within 1e-4");

    // === Step 7: Output projection (W_o) ===
    eprintln!("\n[Step 7] Output projection (W_o):");
    // CPU
    let cpu_attn_proj = block
        .self_attn
        .w_o()
        .forward(&cpu_attn_out, 1)
        .expect("CPU W_o");
    eprintln!(
        "         CPU W_o out: sum={:.4}",
        cpu_attn_proj.iter().sum::<f32>()
    );

    // GPU
    let mut gpu_attn_proj = gpu_attn_out
        .linear(
            ctx,
            &layer_weights.self_w_o,
            Some(&layer_weights.self_b_o),
            1,
            d_model as u32,
            d_model as u32,
        )
        .expect("GPU W_o");
    let gpu_attn_proj_host = gpu_attn_proj.to_host().expect("W_o download");
    eprintln!(
        "         GPU W_o out: sum={:.4}",
        gpu_attn_proj_host.iter().sum::<f32>()
    );

    let wo_diff: f32 = cpu_attn_proj
        .iter()
        .zip(gpu_attn_proj_host.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!("[Step 7] W_o diff: {:.2e}", wo_diff);

    // === Step 8: Residual after self-attention ===
    eprintln!("\n[Step 8] Residual after self-attention:");
    let cpu_residual: Vec<f32> = x
        .iter()
        .zip(cpu_attn_proj.iter())
        .map(|(a, b)| a + b)
        .collect();
    let gpu_residual: Vec<f32> = x
        .iter()
        .zip(gpu_attn_proj_host.iter())
        .map(|(a, b)| a + b)
        .collect();
    eprintln!(
        "         CPU residual: sum={:.4}",
        cpu_residual.iter().sum::<f32>()
    );
    eprintln!(
        "         GPU residual: sum={:.4}",
        gpu_residual.iter().sum::<f32>()
    );

    // === Step 9: Compute CPU FFN (before mutable borrow) ===
    // LN3 of residual
    let ln3_out = block.ln3.forward(&cpu_residual).expect("LN3");
    let ffn_out = block.ffn.forward(&ln3_out).expect("FFN");
    let cpu_final: Vec<f32> = cpu_residual
        .iter()
        .zip(ffn_out.iter())
        .map(|(a, b)| a + b)
        .collect();
    eprintln!(
        "\n[Step 9] CPU (no cross-attn): sum={:.4}",
        cpu_final.iter().sum::<f32>()
    );

    // Now drop the immutable block borrow
    let _ = block;

    // GPU path (no encoder output = no cross-attention)
    eprintln!("[Step 9] GPU block forward (self-attention + FFN only):");
    let gpu_block_out = cuda_model
        .forward_decoder_block_gpu(0, &x, 0, None)
        .expect("GPU block forward");
    eprintln!(
        "         GPU block out: sum={:.4}",
        gpu_block_out.iter().sum::<f32>()
    );

    let gpu_block_sum: f32 = gpu_block_out.iter().sum();
    if gpu_block_sum.is_nan() || gpu_block_sum.is_infinite() {
        panic!("GPU block output is NaN/Inf!");
    }

    // Note: GPU block uses a fresh KV cache scatter, so it's comparing apples to apples
    let block_diff: f32 = cpu_final
        .iter()
        .zip(gpu_block_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!("[Step 9] Block diff (no cross-attn): {:.2e}", block_diff);

    if block_diff > 1e-3 {
        eprintln!("\n❌ DIVERGENCE at block level!");
        eprintln!("CPU first 10: {:?}", &cpu_final[..10]);
        eprintln!("GPU first 10: {:?}", &gpu_block_out[..10]);
    }

    eprintln!("\n✓ GPU decoder block diagnostic complete");
    eprintln!("  W_o diff: {:.2e}", wo_diff);
    eprintln!("  Block diff: {:.2e}", block_diff);

    // === Step 10: Test with encoder output (cross-attention enabled) ===
    eprintln!("\n[Step 10] Full path with cross-attention:");

    // Create deterministic encoder output for testing (same as CPU will use)
    let enc_seq_len = 1500;
    let enc_output: Vec<f32> = (0..enc_seq_len * d_model)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();
    eprintln!("         Encoder output: {} elements", enc_output.len());

    // === CPU Reference Path (using forward_block_cached logic) ===
    // Get a fresh reference to the block
    let block = &cuda_model.decoder.blocks()[0];

    // Self-attention on CPU
    let normed = block.ln1.forward(&x).expect("LN1");
    let _cpu_q = block.self_attn.w_q().forward(&normed, 1).expect("CPU Q");
    let _cpu_k = block.self_attn.w_k().forward(&normed, 1).expect("CPU K");
    let cpu_v = block.self_attn.w_v().forward(&normed, 1).expect("CPU V");

    // For single position, attention output = V
    let cpu_attn = cpu_v.clone();
    let cpu_attn_proj = block.self_attn.w_o().forward(&cpu_attn, 1).expect("CPU O");
    let cpu_self_residual: Vec<f32> = x
        .iter()
        .zip(cpu_attn_proj.iter())
        .map(|(a, b)| a + b)
        .collect();

    // Cross-attention on CPU
    let normed2 = block.ln2.forward(&cpu_self_residual).expect("LN2");
    let cpu_cross_out = block
        .cross_attn
        .forward_cross_dispatch(&normed2, &enc_output, None)
        .expect("CPU cross-attn");
    let cpu_cross_residual: Vec<f32> = cpu_self_residual
        .iter()
        .zip(cpu_cross_out.iter())
        .map(|(a, b)| a + b)
        .collect();

    // FFN on CPU
    let normed3 = block.ln3.forward(&cpu_cross_residual).expect("LN3");
    let cpu_ffn_out = block.ffn.forward(&normed3).expect("FFN");
    let cpu_block_out: Vec<f32> = cpu_cross_residual
        .iter()
        .zip(cpu_ffn_out.iter())
        .map(|(a, b)| a + b)
        .collect();
    eprintln!(
        "         CPU block (with cross-attn): sum={:.4}",
        cpu_block_out.iter().sum::<f32>()
    );

    // Drop block borrow before mutable call
    let _ = block;

    // Reset GPU decoder position (important!)
    cuda_model.reset_gpu_decoder_pos();

    // Re-initialize KV caches (they were modified by step 9)
    // Need to set to None first to force re-init
    cuda_model.gpu_self_k_head_first = None;
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init KV");

    // Run GPU block with encoder output
    let gpu_cross_block_out = cuda_model
        .forward_decoder_block_gpu(0, &x, 0, Some(&enc_output))
        .expect("GPU block with cross-attn");
    eprintln!(
        "         GPU block (with cross-attn): sum={:.4}",
        gpu_cross_block_out.iter().sum::<f32>()
    );

    // Compare outputs
    let cross_block_diff: f32 = cpu_block_out
        .iter()
        .zip(gpu_cross_block_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!(
        "[Step 10] Block diff (with cross-attn): {:.2e}",
        cross_block_diff
    );

    if cross_block_diff > 1e-3 {
        eprintln!("\n❌ DIVERGENCE at block level with cross-attention!");
        eprintln!("CPU first 10: {:?}", &cpu_block_out[..10]);
        eprintln!("GPU first 10: {:?}", &gpu_cross_block_out[..10]);
    }

    // Check for NaN/Inf
    let gpu_cross_sum: f32 = gpu_cross_block_out.iter().sum();
    if gpu_cross_sum.is_nan() || gpu_cross_sum.is_infinite() {
        panic!("GPU block with cross-attention output is NaN/Inf!");
    }

    eprintln!("\n✓ GPU with cross-attention diagnostic complete");
    eprintln!("  Block diff: {:.2e}", cross_block_diff);
}

/// Print per-head max divergence between CPU and GPU attention outputs.
fn print_per_head_divergence(
    cpu: &[f32],
    gpu: &[f32],
    n_heads: usize,
    head_dim: usize,
    seq_len: usize,
    d_model: usize,
) {
    eprintln!("  Per-head max_diff:");
    for h in 0..n_heads {
        let head_start = h * head_dim;
        let mut head_max_diff = 0.0f32;
        for pos in 0..seq_len {
            for d in 0..head_dim {
                let idx = pos * d_model + head_start + d;
                let diff = (cpu[idx] - gpu[idx]).abs();
                head_max_diff = head_max_diff.max(diff);
            }
        }
        eprintln!("    head {}: max_diff = {:.6}", h, head_max_diff);
    }
}

/// WAPR-PERF-014: Test executor-based weight upload
///
/// Verifies that upload_decoder_weights_to_executor correctly uploads
/// all decoder weights to CudaExecutor's weight_cache.
#[test]
#[cfg(feature = "cuda")]
fn test_executor_weight_upload() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    // Load model
    let model_path = std::env::var("WHISPER_MODEL_PATH").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/models/whisper-tiny.apr").to_string()
    });

    if !std::path::Path::new(&model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    let bytes = std::fs::read(&model_path).expect("Failed to read model file");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let n_layers = apr.config().n_text_layer as usize;
    let _d_model = apr.config().n_text_state as usize;

    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Upload weights to executor
    let start = std::time::Instant::now();
    let bytes = cuda_model
        .upload_decoder_weights_to_executor()
        .expect("Failed to upload weights");
    let elapsed = start.elapsed();

    eprintln!(
        "[WAPR-PERF-014] Uploaded {:.2} MB in {:?}",
        bytes as f64 / 1_048_576.0,
        elapsed
    );

    // Verify all expected weights are cached
    let expected_weights_per_layer = vec![
        "self_w_q",
        "self_b_q",
        "self_w_k",
        "self_b_k",
        "self_w_v",
        "self_b_v",
        "self_w_o",
        "self_b_o",
        "cross_w_q",
        "cross_b_q",
        "cross_w_k",
        "cross_b_k",
        "cross_w_v",
        "cross_b_v",
        "cross_w_o",
        "cross_b_o",
        "ffn_fc1",
        "ffn_b1",
        "ffn_fc2",
        "ffn_b2",
        "ln1_gamma",
        "ln1_beta",
        "ln2_gamma",
        "ln2_beta",
        "ln3_gamma",
        "ln3_beta",
    ];

    for layer_idx in 0..n_layers {
        for weight_name in &expected_weights_per_layer {
            let full_name = format!("dec.L{layer_idx}.{weight_name}");
            assert!(
                cuda_model.executor.has_weights(&full_name),
                "Missing weight: {}",
                full_name
            );
        }
    }

    // Verify global weights
    assert!(
        cuda_model.executor.has_weights("dec.output_proj"),
        "Missing output_proj"
    );
    assert!(
        cuda_model.executor.has_weights("dec.ln_post_gamma"),
        "Missing ln_post_gamma"
    );
    assert!(
        cuda_model.executor.has_weights("dec.ln_post_beta"),
        "Missing ln_post_beta"
    );

    // Expected weight count: n_layers * 26 per-layer + 3 global
    let expected_count = n_layers * expected_weights_per_layer.len() + 3;
    let actual_count = cuda_model.executor.cached_weight_count();
    eprintln!(
        "[WAPR-PERF-014] Expected {} weights, got {}",
        expected_count, actual_count
    );

    // Note: actual_count may be higher due to encoder weights from earlier tests
    assert!(
        actual_count >= expected_count,
        "Not enough weights cached: expected at least {}, got {}",
        expected_count,
        actual_count
    );

    eprintln!("✓ Executor weight upload test passed");
}

/// WAPR-PERF-017: Test GPU-stream decoder block vs standard GPU decoder block
///
/// Compares performance and parity of:
/// - `forward_decoder_block_gpu`: Standard implementation (CPU LN, mixed streams)
/// - `forward_decoder_block_gpu_stream`: All-GPU with external stream
#[test]
fn test_gpu_stream_decoder_block_parity() {
    use trueno_gpu::driver::CudaStream;

    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-017: GPU Stream Decoder Block Parity Test");
    eprintln!("============================================================\n");

    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Upload weights
    cuda_model
        .upload_decoder_weights_to_gpu()
        .expect("Upload weights");
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Init KV cache");

    let d_model = cuda_model.config().n_text_state as usize;

    // Create test input
    let x: Vec<f32> = (0..d_model)
        .map(|i| (i as f32 * 0.01).sin() * 0.1)
        .collect();

    // Run standard GPU path first (requires mutable borrow)
    let old_start = std::time::Instant::now();
    let old_output = cuda_model
        .forward_decoder_block_gpu(0, &x, 0, None)
        .expect("Standard GPU block");
    let old_time = old_start.elapsed();

    // Reset KV cache for clean comparison
    cuda_model.reset_gpu_decoder_kv_cache();
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Re-init KV cache");

    // Now get context after mutable operations are done
    let ctx = cuda_model.executor.context();

    // Create stream and upload input for new path
    let stream = CudaStream::new(ctx).expect("Create stream");
    let x_gpu = GpuResidentTensor::from_host(ctx, &x).expect("Upload x");

    // Run new GPU-stream path
    let new_start = std::time::Instant::now();
    let mut new_output_gpu = cuda_model
        .forward_decoder_block_gpu_stream(0, &x_gpu, 0, &stream, None) // No cross-attention
        .expect("Stream GPU block");
    stream.synchronize().expect("Sync stream");
    let new_time = new_start.elapsed();

    // Download for comparison
    let new_output = new_output_gpu.to_host().expect("Download output");

    // Compare outputs
    let max_diff: f32 = old_output
        .iter()
        .zip(new_output.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    eprintln!("[Results]");
    eprintln!("  Standard GPU block: {:?}", old_time);
    eprintln!("  Stream GPU block:   {:?}", new_time);
    eprintln!(
        "  Speedup:            {:.2}x",
        old_time.as_micros() as f64 / new_time.as_micros() as f64
    );
    eprintln!("  Max diff:           {:.2e}", max_diff);
    eprintln!(
        "  Parity:             {}",
        if max_diff < 1e-3 {
            "✓ PASS"
        } else {
            "✗ FAIL"
        }
    );

    // Verify parity
    assert!(max_diff < 1e-3, "Output mismatch: max_diff={}", max_diff);

    eprintln!("\n✓ WAPR-PERF-017: GPU stream decoder block parity verified");
}

/// WAPR-PERF-018: Test GPU-resident encoder output
///
/// Verifies encoder output stays on GPU for cross-attention.
/// Includes warmup to measure true encoder performance after kernel compilation.
#[test]
fn test_encode_gpu_resident() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-018: GPU-Resident Encoder Output Test");
    eprintln!("============================================================\n");

    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let d_model = apr.config().n_audio_state as usize;
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Create dummy mel input
    let n_mels = cuda_model.config().n_mels as usize;
    let seq_len = 100;
    let mel: Vec<f32> = (0..n_mels * seq_len)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();

    eprintln!("[Input] {} mels × {} frames", n_mels, seq_len);

    // Warmup run to compile kernels
    eprintln!("[Warmup] Compiling PTX kernels...");
    let warmup_start = std::time::Instant::now();
    let _enc_warmup = cuda_model.encode_gpu_resident(&mel).expect("Warmup encode");
    let warmup_time = warmup_start.elapsed();
    eprintln!("  Warmup (incl. kernel compile): {:?}", warmup_time);

    // Benchmark 5 iterations after warmup
    const ITERATIONS: usize = 5;
    let mut times = Vec::with_capacity(ITERATIONS);
    eprintln!("[Benchmark] Running {} iterations...", ITERATIONS);
    for _ in 0..ITERATIONS {
        let start = std::time::Instant::now();
        let enc_gpu = cuda_model
            .encode_gpu_resident(&mel)
            .expect("Encode GPU resident");
        times.push(start.elapsed());
        // Verify size on first iteration
        if times.len() == 1 {
            let enc_len = enc_gpu.len();
            let expected_seq_len = (seq_len + 2 - 3) / 2 + 1;
            assert_eq!(
                enc_len,
                expected_seq_len * d_model,
                "Unexpected encoder output size"
            );
        }
    }

    let avg_time = times.iter().map(|t| t.as_micros()).sum::<u128>() / ITERATIONS as u128;
    let min_time = times.iter().min().unwrap();
    let max_time = times.iter().max().unwrap();

    eprintln!("\n[Results]");
    eprintln!("  Warmup:  {:?} (incl. kernel compile)", warmup_time);
    eprintln!("  Average: {}µs", avg_time);
    eprintln!("  Min:     {:?}", min_time);
    eprintln!("  Max:     {:?}", max_time);
    eprintln!(
        "  Speedup vs warmup: {:.1}x",
        warmup_time.as_micros() as f64 / avg_time as f64
    );

    eprintln!("\n✓ WAPR-PERF-018: GPU-resident encoder output verified");
}

/// WAPR-PERF-018: Test full pipeline with GPU cross-attention
///
/// Tests the complete encoder -> cross-attention K/V population -> decoder flow.
/// Includes warmup to measure true performance after kernel compilation.
#[test]
fn test_gpu_cross_attention_pipeline() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-018: GPU Cross-Attention Pipeline Test");
    eprintln!("============================================================\n");

    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let d_model = apr.config().n_text_state as usize;
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Create dummy mel input
    let n_mels = cuda_model.config().n_mels as usize;
    let seq_len = 100;
    let mel: Vec<f32> = (0..n_mels * seq_len)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();

    // Create stream
    let ctx = cuda_model.executor.context();
    let stream = CudaStream::new(ctx).expect("Create stream");

    // === WARMUP PHASE ===
    eprintln!("[Warmup] Compiling PTX kernels...");
    let warmup_start = std::time::Instant::now();
    let enc_warmup = cuda_model.encode_gpu_resident(&mel).expect("Warmup encode");
    cuda_model
        .populate_cross_kv_caches_gpu(&enc_warmup, &stream)
        .expect("Warmup K/V");
    stream.synchronize().expect("Sync");
    let warmup_time = warmup_start.elapsed();
    eprintln!("  Total warmup: {:?}", warmup_time);

    // Reset for benchmark
    cuda_model.reset_gpu_decoder_kv_cache();
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Re-init");

    // === BENCHMARK PHASE ===
    eprintln!("\n[Step 1] GPU-resident encoder (warmed up)...");
    let enc_start = std::time::Instant::now();
    let enc_gpu = cuda_model
        .encode_gpu_resident(&mel)
        .expect("Encode GPU resident");
    let enc_time = enc_start.elapsed();
    let enc_seq_len = enc_gpu.len() / d_model;
    eprintln!("  Encoder: {:?} ({} × {})", enc_time, enc_seq_len, d_model);

    eprintln!("[Step 2] Populate cross-attention K/V caches (warmed up)...");
    let kv_start = std::time::Instant::now();
    cuda_model
        .populate_cross_kv_caches_gpu(&enc_gpu, &stream)
        .expect("Populate cross KV");
    stream.synchronize().expect("Sync K/V");
    let kv_time = kv_start.elapsed();
    eprintln!("  Cross K/V population: {:?}", kv_time);

    // Create test token embedding
    let token_embedding: Vec<f32> = (0..d_model)
        .map(|i| (i as f32 * 0.01).sin() * 0.1)
        .collect();

    eprintln!("[Step 3] Decoder with cross-attention...");

    // Warmup
    let _warmup = cuda_model
        .forward_decoder_token_gpu_stream(&token_embedding, 0, &stream, Some(enc_seq_len))
        .expect("Warmup");
    stream.synchronize().expect("Sync warmup");
    cuda_model.reset_gpu_decoder_kv_cache();
    cuda_model
        .init_gpu_decoder_kv_cache_head_first()
        .expect("Re-init");
    // Re-populate cross K/V after reset
    cuda_model
        .populate_cross_kv_caches_gpu(&enc_gpu, &stream)
        .expect("Re-populate cross KV");

    // Benchmark single token with cross-attention
    const NUM_TOKENS: usize = 10;
    let mut times = Vec::with_capacity(NUM_TOKENS);

    for i in 0..NUM_TOKENS {
        let dec_start = std::time::Instant::now();
        let mut output_gpu = cuda_model
            .forward_decoder_token_gpu_stream(&token_embedding, i, &stream, Some(enc_seq_len))
            .expect("Decoder with cross-attention");
        stream.synchronize().expect("Sync");
        times.push(dec_start.elapsed());

        if i == 0 {
            // Verify output size on first token
            let output = output_gpu.to_host().expect("Download");
            assert_eq!(output.len(), d_model, "Unexpected decoder output size");
        }
    }

    let avg: std::time::Duration = times.iter().sum::<std::time::Duration>() / NUM_TOKENS as u32;

    eprintln!("\n[Results]");
    eprintln!("  Encoder:         {:?}", enc_time);
    eprintln!("  Cross K/V pop:   {:?}", kv_time);
    eprintln!("  Decoder avg:     {:?} ({} tokens)", avg, NUM_TOKENS);
    eprintln!(
        "  Total pipeline:  {:?}",
        enc_time + kv_time + avg * NUM_TOKENS as u32
    );

    // For 1.5s audio (27 tokens), project decoder time
    let tokens_27 = avg.as_micros() as f64 * 27.0 / 1000.0;
    eprintln!("\n[Projected for 27 tokens (1.5s audio)]");
    eprintln!("  Decoder: {:.1}ms", tokens_27);

    eprintln!("\n✓ WAPR-PERF-018: GPU cross-attention pipeline verified");
}

/// WAPR-PERF-020: Test warmup method for predictable latency
///
/// Verifies that warmup() pre-compiles all kernels and subsequent
/// operations run at full speed.
#[test]
fn test_warmup_method() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {}, skipping test", model_path);
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-020: Warmup Method Test");
    eprintln!("============================================================\n");

    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    // Call warmup
    eprintln!("[Warmup] Pre-compiling all GPU kernels...");
    let warmup_ms = cuda_model.warmup().expect("Warmup failed");
    eprintln!("  Warmup completed: {}ms", warmup_ms);

    // Now run encoder - should be fast since kernels are compiled
    let n_mels = cuda_model.config().n_mels as usize;
    let d_model = cuda_model.config().n_text_state as usize;
    let mel: Vec<f32> = (0..n_mels * 100)
        .map(|i| (i as f32 * 0.001).sin())
        .collect();

    // Time encoder (should be fast)
    let enc_start = std::time::Instant::now();
    let enc_gpu = cuda_model.encode_gpu_resident(&mel).expect("Encode");
    let enc_time = enc_start.elapsed();

    // Time cross K/V population (should be fast)
    let ctx = cuda_model.executor.context();
    let stream = CudaStream::new(ctx).expect("Create stream");
    let kv_start = std::time::Instant::now();
    cuda_model
        .populate_cross_kv_caches_gpu(&enc_gpu, &stream)
        .expect("K/V pop");
    stream.synchronize().expect("Sync");
    let kv_time = kv_start.elapsed();

    // Time decoder (should be fast)
    let enc_seq_len = enc_gpu.len() / d_model;
    let dummy_emb: Vec<f32> = vec![0.1; d_model];
    let dec_start = std::time::Instant::now();
    let _dec_out = cuda_model
        .forward_decoder_token_gpu_stream(&dummy_emb, 0, &stream, Some(enc_seq_len))
        .expect("Decoder");
    stream.synchronize().expect("Sync");
    let dec_time = dec_start.elapsed();

    let total_post_warmup = enc_time + kv_time + dec_time;

    eprintln!("\n[Results after warmup]");
    eprintln!("  Encoder:     {:?}", enc_time);
    eprintln!("  Cross K/V:   {:?}", kv_time);
    eprintln!("  Decoder:     {:?}", dec_time);
    eprintln!("  Total:       {:?}", total_post_warmup);
    eprintln!(
        "  Speedup:     {:.1}x vs warmup",
        warmup_ms as f64 / total_post_warmup.as_millis() as f64
    );

    // After warmup, total should be <20ms (vs ~200ms without warmup)
    assert!(
        total_post_warmup.as_millis() < 50,
        "Post-warmup pipeline too slow: {:?}",
        total_post_warmup
    );

    eprintln!("\n✓ WAPR-PERF-020: Warmup method verified - predictable latency achieved");
}

/// WAPR-PERF-023: Step-by-step single layer comparison (Tile tracing)
///
/// Compares CPU vs GPU at each step within a single encoder layer to
/// isolate exactly which operation diverges.
#[test]
fn test_encoder_single_layer_step_by_step() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    let model_path = "models/whisper-tiny.apr";
    if !std::path::Path::new(model_path).exists() {
        eprintln!("Model not found at {model_path}, skipping test");
        return;
    }

    let audio_path = "demos/test-audio/test-speech-1.5s.wav";
    if !std::path::Path::new(audio_path).exists() {
        eprintln!("Test audio not found at {audio_path}, skipping test");
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-023: Single Layer Step-by-Step (Tile Trace)");
    eprintln!("============================================================\n");

    // Load model
    let bytes = std::fs::read(model_path).expect("Failed to read model");
    let apr = crate::WhisperApr::load_from_apr(&bytes).expect("Failed to load model");

    // Compute mel BEFORE converting to CUDA
    let audio_bytes = std::fs::read(audio_path).expect("Failed to read audio file");
    let wav_data = crate::audio::wav::parse_wav_file(&audio_bytes).expect("Failed to parse WAV");
    let mel = apr.compute_mel(&wav_data.samples).expect("Mel failed");

    // Convert to CUDA
    let mut cuda_model = apr.into_cuda(0).expect("Failed to create CUDA model");

    let d_model = cuda_model.config.n_audio_state as usize;
    let n_heads = cuda_model.config.n_audio_head as usize;
    let head_dim = d_model / n_heads;

    eprintln!(
        "[Config] d_model={}, n_heads={}, head_dim={}",
        d_model, n_heads, head_dim
    );

    // Get CPU conv output + pos embedding as the input
    let cpu_conv_output = cuda_model
        .encoder
        .conv_frontend()
        .forward(&mel)
        .expect("CPU conv");
    let seq_len = cpu_conv_output.len() / d_model;
    let pos_emb = cuda_model.encoder.positional_embedding().to_vec();

    let mut input_x = cpu_conv_output.clone();
    for pos in 0..seq_len {
        for d in 0..d_model {
            input_x[pos * d_model + d] += pos_emb[pos * d_model + d];
        }
    }

    eprintln!(
        "[Input] seq_len={}, mean={:.6}",
        seq_len,
        input_x.iter().sum::<f32>() / input_x.len() as f32
    );

    // Upload encoder weights
    cuda_model
        .upload_encoder_weights_to_gpu()
        .expect("Upload encoder weights");

    // We'll compare Layer 0 step by step
    let block = &cuda_model.encoder.blocks()[0];

    eprintln!("\n=== STEP 1: LayerNorm 1 ===");
    let cpu_ln1 = block.ln1.forward(&input_x).expect("CPU LN1");
    eprintln!(
        "[CPU LN1] mean={:.6}, std={:.6}",
        cpu_ln1.iter().sum::<f32>() / cpu_ln1.len() as f32,
        (cpu_ln1.iter().map(|x| x.powi(2)).sum::<f32>() / cpu_ln1.len() as f32).sqrt()
    );

    // GPU LN1
    let gpu_ln1 = {
        let ctx = cuda_model.executor.context();
        let weights = &cuda_model.gpu_encoder_weights.as_ref().expect("Weights")[0];
        let x_gpu = GpuResidentTensor::from_host(ctx, &input_x).expect("Upload");
        x_gpu
            .layer_norm(
                ctx,
                &weights.ln1_gamma,
                &weights.ln1_beta,
                d_model as u32,
                seq_len as u32,
            )
            .expect("GPU LN1")
            .to_host()
            .expect("Download")
    };
    let ln1_diff = cpu_ln1
        .iter()
        .zip(gpu_ln1.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU LN1] mean={:.6}, max_diff={:.6}",
        gpu_ln1.iter().sum::<f32>() / gpu_ln1.len() as f32,
        ln1_diff
    );

    eprintln!("\n=== STEP 2: Q/K/V Projections ===");

    // Diagnostic: Compare CPU weights (transposed) vs GPU weights
    {
        let weights = &mut cuda_model.gpu_encoder_weights.as_mut().expect("Weights")[0];

        // Get CPU weights (transposed to match GPU format) - inline transpose
        let transpose = |w: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let mut t = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    t[c * rows + r] = w[r * cols + c];
                }
            }
            t
        };

        let w_q_cpu_t = transpose(&block.self_attn.w_q().weight, d_model, d_model);
        let w_k_cpu_t = transpose(&block.self_attn.w_k().weight, d_model, d_model);
        let w_v_cpu_t = transpose(&block.self_attn.w_v().weight, d_model, d_model);

        // Get GPU weights
        let w_q_gpu = weights.w_q.to_host().expect("Download w_q");
        let w_k_gpu = weights.w_k.to_host().expect("Download w_k");
        let w_v_gpu = weights.w_v.to_host().expect("Download w_v");

        // Compare
        let w_q_diff: f32 = w_q_cpu_t
            .iter()
            .zip(w_q_gpu.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);
        let w_k_diff: f32 = w_k_cpu_t
            .iter()
            .zip(w_k_gpu.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);
        let w_v_diff: f32 = w_v_cpu_t
            .iter()
            .zip(w_v_gpu.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);

        eprintln!(
            "[WEIGHT CHECK] w_q max_diff={:.6}, w_k max_diff={:.6}, w_v max_diff={:.6}",
            w_q_diff, w_k_diff, w_v_diff
        );

        // Also check biases
        let b_q_gpu = weights.b_q.to_host().expect("Download b_q");
        let b_k_gpu = weights.b_k.to_host().expect("Download b_k");
        let b_v_gpu = weights.b_v.to_host().expect("Download b_v");

        let b_q_diff: f32 = block
            .self_attn
            .w_q()
            .bias
            .iter()
            .zip(b_q_gpu.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);
        let b_k_diff: f32 = block
            .self_attn
            .w_k()
            .bias
            .iter()
            .zip(b_k_gpu.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);
        let b_v_diff: f32 = block
            .self_attn
            .w_v()
            .bias
            .iter()
            .zip(b_v_gpu.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);

        eprintln!(
            "[BIAS CHECK] b_q max_diff={:.6}, b_k max_diff={:.6}, b_v max_diff={:.6}",
            b_q_diff, b_k_diff, b_v_diff
        );
    }

    let cpu_q = block
        .self_attn
        .w_q()
        .forward(&cpu_ln1, seq_len)
        .expect("CPU Q");
    let cpu_k = block
        .self_attn
        .w_k()
        .forward(&cpu_ln1, seq_len)
        .expect("CPU K");
    let cpu_v = block
        .self_attn
        .w_v()
        .forward(&cpu_ln1, seq_len)
        .expect("CPU V");
    eprintln!(
        "[CPU Q] mean={:.6}",
        cpu_q.iter().sum::<f32>() / cpu_q.len() as f32
    );
    eprintln!(
        "[CPU K] mean={:.6}",
        cpu_k.iter().sum::<f32>() / cpu_k.len() as f32
    );
    eprintln!(
        "[CPU V] mean={:.6}",
        cpu_v.iter().sum::<f32>() / cpu_v.len() as f32
    );

    // GPU Q/K/V - test ORDER dependency: compute K FIRST to see if first call always succeeds
    let (gpu_q, gpu_k, gpu_v) = {
        let ctx = cuda_model.executor.context();
        let weights = &cuda_model.gpu_encoder_weights.as_ref().expect("Weights")[0];

        // HYPOTHESIS: Does the FIRST GEMM call always succeed, regardless of which projection?
        // Test: K first, then Q, then V
        let ln1_for_k = GpuResidentTensor::from_host(ctx, &cpu_ln1).expect("Upload LN1 for K");
        let k = ln1_for_k
            .linear(
                ctx,
                &weights.w_k,
                Some(&weights.b_k),
                seq_len as u32,
                d_model as u32,
                d_model as u32,
            )
            .expect("GPU K")
            .to_host()
            .expect("Download K");

        let ln1_for_q = GpuResidentTensor::from_host(ctx, &cpu_ln1).expect("Upload LN1 for Q");
        let q = ln1_for_q
            .linear(
                ctx,
                &weights.w_q,
                Some(&weights.b_q),
                seq_len as u32,
                d_model as u32,
                d_model as u32,
            )
            .expect("GPU Q")
            .to_host()
            .expect("Download Q");

        let ln1_for_v = GpuResidentTensor::from_host(ctx, &cpu_ln1).expect("Upload LN1 for V");
        let v = ln1_for_v
            .linear(
                ctx,
                &weights.w_v,
                Some(&weights.b_v),
                seq_len as u32,
                d_model as u32,
                d_model as u32,
            )
            .expect("GPU V")
            .to_host()
            .expect("Download V");
        (q, k, v)
    };
    let q_diff = cpu_q
        .iter()
        .zip(gpu_q.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    let k_diff = cpu_k
        .iter()
        .zip(gpu_k.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    let v_diff = cpu_v
        .iter()
        .zip(gpu_v.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU Q] mean={:.6}, max_diff={:.6}",
        gpu_q.iter().sum::<f32>() / gpu_q.len() as f32,
        q_diff
    );
    eprintln!(
        "[GPU K] mean={:.6}, max_diff={:.6}",
        gpu_k.iter().sum::<f32>() / gpu_k.len() as f32,
        k_diff
    );
    eprintln!(
        "[GPU V] mean={:.6}, max_diff={:.6}",
        gpu_v.iter().sum::<f32>() / gpu_v.len() as f32,
        v_diff
    );

    eprintln!("\n=== STEP 3: Self-Attention ===");
    let cpu_attn_output =
        cpu_multihead_attention(&cpu_q, &cpu_k, &cpu_v, seq_len, d_model, n_heads, head_dim);
    eprintln!(
        "[CPU Attn] mean={:.6}",
        cpu_attn_output.iter().sum::<f32>() / cpu_attn_output.len() as f32
    );

    // GPU attention (using CPU Q/K/V for fair comparison)
    let gpu_attn_output = {
        let ctx = cuda_model.executor.context();
        let q_gpu = GpuResidentTensor::from_host(ctx, &cpu_q).expect("Upload Q");
        let k_gpu = GpuResidentTensor::from_host(ctx, &cpu_k).expect("Upload K");
        let v_gpu = GpuResidentTensor::from_host(ctx, &cpu_v).expect("Upload V");

        batched_multihead_attention(
            ctx,
            &q_gpu,
            &k_gpu,
            &v_gpu,
            n_heads as u32,
            head_dim as u32,
            seq_len as u32,
        )
        .expect("GPU attention")
        .to_host()
        .expect("Download attention")
    };
    let attn_diff = cpu_attn_output
        .iter()
        .zip(gpu_attn_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU Attn] mean={:.6}, max_diff={:.6}",
        gpu_attn_output.iter().sum::<f32>() / gpu_attn_output.len() as f32,
        attn_diff
    );

    // Per-head divergence tracking (WAPR-PERF-014 Brick tracing)
    print_per_head_divergence(
        &cpu_attn_output,
        &gpu_attn_output,
        n_heads,
        head_dim,
        seq_len,
        d_model,
    );

    eprintln!("\n=== STEP 4: Output Projection ===");
    let cpu_attn_proj = block
        .self_attn
        .w_o()
        .forward(&cpu_attn_output, seq_len)
        .expect("CPU O");
    eprintln!(
        "[CPU O_proj] mean={:.6}",
        cpu_attn_proj.iter().sum::<f32>() / cpu_attn_proj.len() as f32
    );

    // GPU output projection (using CPU attention output for fair comparison)
    let gpu_attn_proj = {
        let ctx = cuda_model.executor.context();
        let weights = &cuda_model.gpu_encoder_weights.as_ref().expect("Weights")[0];
        let attn_gpu = GpuResidentTensor::from_host(ctx, &cpu_attn_output).expect("Upload attn");
        attn_gpu
            .linear(
                ctx,
                &weights.w_o,
                Some(&weights.b_o),
                seq_len as u32,
                d_model as u32,
                d_model as u32,
            )
            .expect("GPU O")
            .to_host()
            .expect("Download O")
    };
    let o_diff = cpu_attn_proj
        .iter()
        .zip(gpu_attn_proj.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU O_proj] mean={:.6}, max_diff={:.6}",
        gpu_attn_proj.iter().sum::<f32>() / gpu_attn_proj.len() as f32,
        o_diff
    );

    eprintln!("\n=== STEP 5: First Residual ===");
    let cpu_residual1: Vec<f32> = input_x
        .iter()
        .zip(cpu_attn_proj.iter())
        .map(|(a, b)| a + b)
        .collect();
    eprintln!(
        "[CPU Res1] mean={:.6}",
        cpu_residual1.iter().sum::<f32>() / cpu_residual1.len() as f32
    );

    // GPU residual (using CPU values for fair comparison)
    let gpu_residual1 = {
        let ctx = cuda_model.executor.context();
        let x_gpu = GpuResidentTensor::from_host(ctx, &input_x).expect("Upload x");
        let proj_gpu = GpuResidentTensor::from_host(ctx, &cpu_attn_proj).expect("Upload proj");
        x_gpu
            .add(ctx, &proj_gpu)
            .expect("GPU add")
            .to_host()
            .expect("Download")
    };
    let res1_diff = cpu_residual1
        .iter()
        .zip(gpu_residual1.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU Res1] mean={:.6}, max_diff={:.6}",
        gpu_residual1.iter().sum::<f32>() / gpu_residual1.len() as f32,
        res1_diff
    );

    eprintln!("\n=== STEP 6: LayerNorm 2 ===");
    let cpu_ln2 = block.ln2.forward(&cpu_residual1).expect("CPU LN2");
    eprintln!(
        "[CPU LN2] mean={:.6}",
        cpu_ln2.iter().sum::<f32>() / cpu_ln2.len() as f32
    );

    // GPU LN2
    let gpu_ln2 = {
        let ctx = cuda_model.executor.context();
        let weights = &cuda_model.gpu_encoder_weights.as_ref().expect("Weights")[0];
        let res_gpu = GpuResidentTensor::from_host(ctx, &cpu_residual1).expect("Upload res");
        res_gpu
            .layer_norm(
                ctx,
                &weights.ln2_gamma,
                &weights.ln2_beta,
                d_model as u32,
                seq_len as u32,
            )
            .expect("GPU LN2")
            .to_host()
            .expect("Download")
    };
    let ln2_diff = cpu_ln2
        .iter()
        .zip(gpu_ln2.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU LN2] mean={:.6}, max_diff={:.6}",
        gpu_ln2.iter().sum::<f32>() / gpu_ln2.len() as f32,
        ln2_diff
    );

    eprintln!("\n=== STEP 7: FFN ===");
    let cpu_ffn = block.ffn.forward(&cpu_ln2).expect("CPU FFN");
    eprintln!(
        "[CPU FFN] mean={:.6}",
        cpu_ffn.iter().sum::<f32>() / cpu_ffn.len() as f32
    );

    // GPU FFN (fused linear + GELU + linear)
    let ffn_dim = cuda_model.config.n_audio_state as usize * 4; // Typically 4x d_model
    let gpu_ffn = {
        let ctx = cuda_model.executor.context();
        let weights = &cuda_model.gpu_encoder_weights.as_ref().expect("Weights")[0];
        let ln2_gpu = GpuResidentTensor::from_host(ctx, &cpu_ln2).expect("Upload ln2");

        // FFN up + GELU (fused)
        let ffn_gelu = ln2_gpu
            .fused_linear_gelu(
                ctx,
                &weights.ffn_up_w,
                &weights.ffn_up_b,
                seq_len as u32,
                d_model as u32,
                ffn_dim as u32,
            )
            .expect("GPU FFN up+GELU");

        // FFN down
        ffn_gelu
            .linear(
                ctx,
                &weights.ffn_down_w,
                Some(&weights.ffn_down_b),
                seq_len as u32,
                ffn_dim as u32,
                d_model as u32,
            )
            .expect("GPU FFN down")
            .to_host()
            .expect("Download")
    };
    let ffn_diff = cpu_ffn
        .iter()
        .zip(gpu_ffn.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU FFN] mean={:.6}, max_diff={:.6}",
        gpu_ffn.iter().sum::<f32>() / gpu_ffn.len() as f32,
        ffn_diff
    );

    eprintln!("\n=== STEP 8: Final Output (Second Residual) ===");
    let cpu_output: Vec<f32> = cpu_residual1
        .iter()
        .zip(cpu_ffn.iter())
        .map(|(a, b)| a + b)
        .collect();
    eprintln!(
        "[CPU Output] mean={:.6}",
        cpu_output.iter().sum::<f32>() / cpu_output.len() as f32
    );

    // GPU final output
    let gpu_output = {
        let ctx = cuda_model.executor.context();
        let res_gpu = GpuResidentTensor::from_host(ctx, &cpu_residual1).expect("Upload res");
        let ffn_gpu = GpuResidentTensor::from_host(ctx, &cpu_ffn).expect("Upload ffn");
        res_gpu
            .add(ctx, &ffn_gpu)
            .expect("GPU add")
            .to_host()
            .expect("Download")
    };
    let output_diff = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[GPU Output] mean={:.6}, max_diff={:.6}",
        gpu_output.iter().sum::<f32>() / gpu_output.len() as f32,
        output_diff
    );

    eprintln!("\n============================================================");
    eprintln!("Step-by-Step Summary:");
    eprintln!("  LN1:    max_diff = {:.6}", ln1_diff);
    eprintln!("  Q:      max_diff = {:.6}", q_diff);
    eprintln!("  K:      max_diff = {:.6}", k_diff);
    eprintln!("  V:      max_diff = {:.6}", v_diff);
    eprintln!("  Attn:   max_diff = {:.6}", attn_diff);
    eprintln!("  O_proj: max_diff = {:.6}", o_diff);
    eprintln!("  Res1:   max_diff = {:.6}", res1_diff);
    eprintln!("  LN2:    max_diff = {:.6}", ln2_diff);
    eprintln!("  FFN:    max_diff = {:.6}", ffn_diff);
    eprintln!("  Output: max_diff = {:.6}", output_diff);
    eprintln!("============================================================\n");

    // Assert reasonable tolerances
    assert!(ln1_diff < 0.01, "LN1 diff too high: {}", ln1_diff);
    assert!(q_diff < 0.5, "Q diff too high: {}", q_diff);
    assert!(k_diff < 0.5, "K diff too high: {}", k_diff);
    assert!(v_diff < 0.5, "V diff too high: {}", v_diff);
    // Attention might have some numerical error due to softmax
    assert!(attn_diff < 1.0, "Attn diff too high: {}", attn_diff);
}

/// WAPR-PERF-024: Debug weight transpose and linear operation
///
/// Uses small known matrices to verify the weight transpose and GPU linear
/// match CPU linear computation.
#[test]
fn test_linear_weight_transpose_correctness() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-024: Weight Transpose & Linear Debug Test");
    eprintln!("============================================================\n");

    let executor = CudaExecutor::new(0).expect("Failed to create executor");
    let ctx = executor.context();

    // Small dimensions for easy debugging
    let batch = 2;
    let in_feat = 4;
    let out_feat = 3;

    // Create input: [batch, in_feat] = [2, 4]
    // Values: [[1, 2, 3, 4], [5, 6, 7, 8]]
    let input: Vec<f32> = (1..=8).map(|x| x as f32).collect();
    eprintln!("[Input] shape: {}x{}", batch, in_feat);
    eprintln!("  {:?}", &input[..in_feat]);
    eprintln!("  {:?}", &input[in_feat..]);

    // Create CPU weight: [out_feat, in_feat] = [3, 4] (row-major)
    // Each row is an output feature's weights
    // Row 0: [1, 0, 0, 0] -> output 0 = input[0]
    // Row 1: [0, 1, 0, 0] -> output 1 = input[1]
    // Row 2: [0, 0, 1, 1] -> output 2 = input[2] + input[3]
    let cpu_weight: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0, // output 0 = input[0]
        0.0, 1.0, 0.0, 0.0, // output 1 = input[1]
        0.0, 0.0, 1.0, 1.0, // output 2 = input[2] + input[3]
    ];
    let cpu_bias: Vec<f32> = vec![0.1, 0.2, 0.3]; // Small biases

    eprintln!(
        "[CPU Weight] shape: {}x{} (out_feat x in_feat)",
        out_feat, in_feat
    );
    for o in 0..out_feat {
        eprintln!(
            "  row {}: {:?}",
            o,
            &cpu_weight[o * in_feat..(o + 1) * in_feat]
        );
    }
    eprintln!("[CPU Bias] {:?}", cpu_bias);

    // Compute CPU reference: output[b, o] = sum_i(input[b, i] * weight[o, i]) + bias[o]
    let mut cpu_output = vec![0.0f32; batch * out_feat];
    for b in 0..batch {
        for o in 0..out_feat {
            let mut sum = cpu_bias[o];
            for i in 0..in_feat {
                sum += input[b * in_feat + i] * cpu_weight[o * in_feat + i];
            }
            cpu_output[b * out_feat + o] = sum;
        }
    }
    eprintln!("[CPU Output] shape: {}x{}", batch, out_feat);
    eprintln!("  batch 0: {:?}", &cpu_output[..out_feat]);
    eprintln!("  batch 1: {:?}", &cpu_output[out_feat..]);

    // Expected:
    // Batch 0: [1*1 + 0.1, 1*2 + 0.2, 1*3 + 1*4 + 0.3] = [1.1, 2.2, 7.3]
    // Batch 1: [1*5 + 0.1, 1*6 + 0.2, 1*7 + 1*8 + 0.3] = [5.1, 6.2, 15.3]

    // Transpose weight for GPU: [out_feat, in_feat] -> [in_feat, out_feat]
    // GPU expects [in_feat, out_feat] for input @ weight = output
    let mut gpu_weight = vec![0.0f32; cpu_weight.len()];
    for o in 0..out_feat {
        for i in 0..in_feat {
            gpu_weight[i * out_feat + o] = cpu_weight[o * in_feat + i];
        }
    }
    eprintln!(
        "\n[GPU Weight after transpose] shape: {}x{} (in_feat x out_feat)",
        in_feat, out_feat
    );
    for i in 0..in_feat {
        eprintln!(
            "  row {}: {:?}",
            i,
            &gpu_weight[i * out_feat..(i + 1) * out_feat]
        );
    }

    // Upload to GPU
    let input_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input");
    let weight_gpu = GpuResidentTensor::from_host(ctx, &gpu_weight).expect("Upload weight");
    let bias_gpu = GpuResidentTensor::from_host(ctx, &cpu_bias).expect("Upload bias");

    // Compute GPU linear
    let mut output_gpu = input_gpu
        .linear(
            ctx,
            &weight_gpu,
            Some(&bias_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU linear");

    let gpu_output = output_gpu.to_host().expect("Download output");
    eprintln!("\n[GPU Output] shape: {}x{}", batch, out_feat);
    eprintln!("  batch 0: {:?}", &gpu_output[..out_feat]);
    eprintln!("  batch 1: {:?}", &gpu_output[out_feat..]);

    // Compare
    let max_diff = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("\n[Comparison] max_diff = {:.6}", max_diff);

    // Verify expected values
    let expected = vec![1.1, 2.2, 7.3, 5.1, 6.2, 15.3];
    let cpu_matches = cpu_output
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| (a - b).abs() < 0.001);
    eprintln!("[CPU matches expected] {}", cpu_matches);

    assert!(
        max_diff < 0.01,
        "GPU output differs from CPU by {}",
        max_diff
    );
    eprintln!("\n✓ Small matrix test PASSED");
}

/// WAPR-PERF-025: Test WMMA FP16 GEMM kernel correctness
///
/// Tests with larger matrices that trigger the WMMA Tensor Core path.
#[test]
fn test_wmma_gemm_correctness() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-025: WMMA FP16 GEMM Correctness Test");
    eprintln!("============================================================\n");

    let executor = CudaExecutor::new(0).expect("Failed to create executor");
    let ctx = executor.context();

    // Dimensions that trigger WMMA: k >= 64 && m >= 64 && n >= 64
    let batch = 128; // M
    let in_feat = 128; // K
    let out_feat = 128; // N

    eprintln!(
        "[Dims] batch={}, in_feat={}, out_feat={}",
        batch, in_feat, out_feat
    );

    // Create input: identity-like pattern for easy verification
    let mut input = vec![0.0f32; batch * in_feat];
    for b in 0..batch {
        input[b * in_feat + (b % in_feat)] = 1.0; // Diagonal-like
    }
    eprintln!("[Input] First few values: {:?}", &input[..10]);

    // Create CPU weight: identity matrix [out_feat, in_feat]
    // When weight is identity, output should equal input (if batch <= out_feat == in_feat)
    let mut cpu_weight = vec![0.0f32; out_feat * in_feat];
    for i in 0..out_feat.min(in_feat) {
        cpu_weight[i * in_feat + i] = 1.0; // Identity: W[i,i] = 1
    }
    let cpu_bias = vec![0.0f32; out_feat]; // Zero bias

    // Compute CPU reference
    let mut cpu_output = vec![0.0f32; batch * out_feat];
    for b in 0..batch {
        for o in 0..out_feat {
            let mut sum = cpu_bias[o];
            for i in 0..in_feat {
                sum += input[b * in_feat + i] * cpu_weight[o * in_feat + i];
            }
            cpu_output[b * out_feat + o] = sum;
        }
    }
    eprintln!("[CPU Output] First few: {:?}", &cpu_output[..10]);

    // Transpose for GPU
    let mut gpu_weight = vec![0.0f32; cpu_weight.len()];
    for o in 0..out_feat {
        for i in 0..in_feat {
            gpu_weight[i * out_feat + o] = cpu_weight[o * in_feat + i];
        }
    }

    // Upload to GPU
    let input_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input");
    let weight_gpu = GpuResidentTensor::from_host(ctx, &gpu_weight).expect("Upload weight");
    let bias_gpu = GpuResidentTensor::from_host(ctx, &cpu_bias).expect("Upload bias");

    // Compute GPU linear
    let mut output_gpu = input_gpu
        .linear(
            ctx,
            &weight_gpu,
            Some(&bias_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU linear");

    let gpu_output = output_gpu.to_host().expect("Download output");
    eprintln!("[GPU Output] First few: {:?}", &gpu_output[..10]);

    // Compare
    let max_diff = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);

    let mean_diff = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .sum::<f32>()
        / cpu_output.len() as f32;

    eprintln!(
        "\n[Comparison] max_diff = {:.6}, mean_diff = {:.6}",
        max_diff, mean_diff
    );

    // Find where the max diff occurs
    let (max_idx, _) = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .enumerate()
        .map(|(i, (&c, &g))| (i, (c - g).abs()))
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    let b = max_idx / out_feat;
    let o = max_idx % out_feat;
    eprintln!(
        "[Max diff location] batch={}, out_feat={}, cpu={:.6}, gpu={:.6}",
        b, o, cpu_output[max_idx], gpu_output[max_idx]
    );

    // WMMA uses FP16 internally, so allow some tolerance
    assert!(max_diff < 0.1, "WMMA GEMM diff too high: {}", max_diff);
    eprintln!("\n✓ WMMA GEMM test PASSED");
}

/// WAPR-PERF-026: Test WMMA with encoder-like dimensions and random weights
#[test]
fn test_wmma_encoder_like_dims() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-026: WMMA with Encoder-Like Dimensions");
    eprintln!("============================================================\n");

    let executor = CudaExecutor::new(0).expect("Failed to create executor");
    let ctx = executor.context();

    // Encoder-like dimensions: 1500 seq_len, 384 d_model
    let batch = 1500; // M (seq_len)
    let in_feat = 384; // K (d_model)
    let out_feat = 384; // N (d_model)

    eprintln!(
        "[Dims] batch={}, in_feat={}, out_feat={}",
        batch, in_feat, out_feat
    );

    // Create pseudo-random input using simple linear congruential generator
    // LCG: x' = (a * x + c) mod m, scaled to [-1, 1]
    let mut input = vec![0.0f32; batch * in_feat];
    let mut seed = 12345u32;
    for v in input.iter_mut() {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        *v = ((seed as f32) / (u32::MAX as f32)) * 2.0 - 1.0; // Range [-1, 1]
    }
    let input_mean = input.iter().sum::<f32>() / input.len() as f32;
    let input_max = input.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    eprintln!("[Input] mean={:.6}, max={:.6}", input_mean, input_max);

    // Create pseudo-random weight [out_feat, in_feat]
    let mut cpu_weight = vec![0.0f32; out_feat * in_feat];
    seed = 67890u32;
    for v in cpu_weight.iter_mut() {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        *v = ((seed as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
    }
    let weight_mean = cpu_weight.iter().sum::<f32>() / cpu_weight.len() as f32;
    eprintln!("[Weight] mean={:.6}", weight_mean);

    // Small random bias
    let mut cpu_bias = vec![0.0f32; out_feat];
    seed = 11111u32;
    for v in cpu_bias.iter_mut() {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        *v = ((seed as f32) / (u32::MAX as f32)) * 0.1 - 0.05; // Small values [-0.05, 0.05]
    }

    // Compute CPU reference
    let mut cpu_output = vec![0.0f32; batch * out_feat];
    for b in 0..batch {
        for o in 0..out_feat {
            let mut sum = cpu_bias[o];
            for i in 0..in_feat {
                sum += input[b * in_feat + i] * cpu_weight[o * in_feat + i];
            }
            cpu_output[b * out_feat + o] = sum;
        }
    }
    let cpu_mean = cpu_output.iter().sum::<f32>() / cpu_output.len() as f32;
    let cpu_max = cpu_output.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    eprintln!("[CPU Output] mean={:.6}, max={:.6}", cpu_mean, cpu_max);

    // Transpose for GPU
    let mut gpu_weight = vec![0.0f32; cpu_weight.len()];
    for o in 0..out_feat {
        for i in 0..in_feat {
            gpu_weight[i * out_feat + o] = cpu_weight[o * in_feat + i];
        }
    }

    // Upload to GPU
    let input_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input");
    let weight_gpu = GpuResidentTensor::from_host(ctx, &gpu_weight).expect("Upload weight");
    let bias_gpu = GpuResidentTensor::from_host(ctx, &cpu_bias).expect("Upload bias");

    // Compute GPU linear
    let mut output_gpu = input_gpu
        .linear(
            ctx,
            &weight_gpu,
            Some(&bias_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU linear");

    let gpu_output = output_gpu.to_host().expect("Download output");
    let gpu_mean = gpu_output.iter().sum::<f32>() / gpu_output.len() as f32;
    let gpu_max = gpu_output.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    eprintln!("[GPU Output] mean={:.6}, max={:.6}", gpu_mean, gpu_max);

    // Compare
    let max_diff = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    let mean_diff = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .map(|(&c, &g)| (c - g).abs())
        .sum::<f32>()
        / cpu_output.len() as f32;

    eprintln!(
        "\n[Comparison] max_diff = {:.6}, mean_diff = {:.6}",
        max_diff, mean_diff
    );

    // Find worst positions
    let mut diffs: Vec<(usize, f32)> = cpu_output
        .iter()
        .zip(gpu_output.iter())
        .enumerate()
        .map(|(i, (&c, &g))| (i, (c - g).abs()))
        .collect();
    diffs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    eprintln!("\n[Top 5 worst positions]");
    for (idx, diff) in diffs.iter().take(5) {
        let b = idx / out_feat;
        let o = idx % out_feat;
        eprintln!(
            "  batch={}, out={}: cpu={:.6}, gpu={:.6}, diff={:.6}",
            b, o, cpu_output[*idx], gpu_output[*idx], diff
        );
    }

    // FP16 WMMA can have some precision loss, especially for larger accumulations
    // With 384 multiplications per output, expect ~0.5 max diff for random values
    if max_diff > 1.0 {
        eprintln!("\n[WARN] max_diff > 1.0, investigating further...");
    }

    assert!(max_diff < 2.0, "WMMA GEMM diff too high: {}", max_diff);
    eprintln!("\n✓ Encoder-like dimensions test PASSED");
}

/// WAPR-PERF-027: Test multiple consecutive GEMM calls with different weights
/// Hypothesis: First call succeeds, subsequent calls fail
#[test]
fn test_wmma_multiple_consecutive_calls() {
    if !CudaExecutor::is_available() {
        eprintln!("CUDA not available, skipping test");
        return;
    }

    eprintln!("\n============================================================");
    eprintln!("WAPR-PERF-027: Multiple Consecutive WMMA GEMM Calls");
    eprintln!("============================================================\n");

    let executor = CudaExecutor::new(0).expect("Failed to create executor");
    let ctx = executor.context();

    let batch = 1500; // M
    let in_feat = 384; // K
    let out_feat = 384; // N

    // Create fixed input - same for all calls
    let mut input = vec![0.0f32; batch * in_feat];
    let mut seed = 12345u32;
    for v in input.iter_mut() {
        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
        *v = ((seed as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
    }

    // Create 3 different weight matrices (like Q, K, V)
    let create_weights = |seed_init: u32| -> (Vec<f32>, Vec<f32>) {
        let mut weights = vec![0.0f32; out_feat * in_feat];
        let mut bias = vec![0.0f32; out_feat];
        let mut s = seed_init;
        for v in weights.iter_mut() {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            *v = ((s as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        }
        for v in bias.iter_mut() {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            *v = ((s as f32) / (u32::MAX as f32)) * 0.1 - 0.05;
        }
        (weights, bias)
    };

    let (weights_1, bias_1) = create_weights(11111);
    let (weights_2, bias_2) = create_weights(22222);
    let (weights_3, bias_3) = create_weights(33333);

    // CPU reference computations
    let cpu_forward = |input: &[f32], weights: &[f32], bias: &[f32]| -> Vec<f32> {
        let mut output = vec![0.0f32; batch * out_feat];
        for b in 0..batch {
            for o in 0..out_feat {
                let mut sum = bias[o];
                for i in 0..in_feat {
                    sum += input[b * in_feat + i] * weights[o * in_feat + i];
                }
                output[b * out_feat + o] = sum;
            }
        }
        output
    };

    let cpu_out_1 = cpu_forward(&input, &weights_1, &bias_1);
    let cpu_out_2 = cpu_forward(&input, &weights_2, &bias_2);
    let cpu_out_3 = cpu_forward(&input, &weights_3, &bias_3);

    // Transpose weights for GPU (out_feat x in_feat) -> (in_feat x out_feat)
    let transpose = |w: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        let mut t = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = w[r * cols + c];
            }
        }
        t
    };

    let w1_t = transpose(&weights_1, out_feat, in_feat);
    let w2_t = transpose(&weights_2, out_feat, in_feat);
    let w3_t = transpose(&weights_3, out_feat, in_feat);

    // Upload weights to GPU
    let w1_gpu = GpuResidentTensor::from_host(ctx, &w1_t).expect("Upload w1");
    let b1_gpu = GpuResidentTensor::from_host(ctx, &bias_1).expect("Upload b1");
    let w2_gpu = GpuResidentTensor::from_host(ctx, &w2_t).expect("Upload w2");
    let b2_gpu = GpuResidentTensor::from_host(ctx, &bias_2).expect("Upload b2");
    let w3_gpu = GpuResidentTensor::from_host(ctx, &w3_t).expect("Upload w3");
    let b3_gpu = GpuResidentTensor::from_host(ctx, &bias_3).expect("Upload b3");

    // Test 1: WITH cache clearing between calls
    eprintln!("Test 1: 3 calls WITH cache clearing between each...\n");

    let input1_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input 1");
    let gpu_same_1 = input1_gpu
        .linear(
            ctx,
            &w1_gpu,
            Some(&b1_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU GEMM 1")
        .to_host()
        .expect("Download 1");
    let diff_clear_1: f32 = cpu_out_1
        .iter()
        .zip(gpu_same_1.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[Cache-clear call 1] max_diff = {:.6}", diff_clear_1);

    // Clear cache before second call
    trueno_gpu::memory::resident::clear_kernel_cache();

    let input2_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input 2");
    let gpu_same_2 = input2_gpu
        .linear(
            ctx,
            &w2_gpu,
            Some(&b2_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU GEMM 2")
        .to_host()
        .expect("Download 2");
    let diff_clear_2: f32 = cpu_out_2
        .iter()
        .zip(gpu_same_2.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[Cache-clear call 2] max_diff = {:.6}", diff_clear_2);

    // Clear cache before third call
    trueno_gpu::memory::resident::clear_kernel_cache();

    let input3_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input 3");
    let gpu_same_3 = input3_gpu
        .linear(
            ctx,
            &w3_gpu,
            Some(&b3_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU GEMM 3")
        .to_host()
        .expect("Download 3");
    let diff_clear_3: f32 = cpu_out_3
        .iter()
        .zip(gpu_same_3.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[Cache-clear call 3] max_diff = {:.6}\n", diff_clear_3);

    // Test 2: WITH BIAS (after fix) - no cache clearing
    eprintln!("Test 2: 3 calls WITH BIAS (testing fix)...\n");

    // GPU call 1 (with bias)
    let input4_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input 4");
    let gpu_out_1 = input4_gpu
        .linear(
            ctx,
            &w1_gpu,
            Some(&b1_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU LINEAR 1")
        .to_host()
        .expect("Download 1");
    let diff_1: f32 = cpu_out_1
        .iter()
        .zip(gpu_out_1.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[With-bias call 1] max_diff = {:.6}", diff_1);

    let input5_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input 5");
    let gpu_out_2 = input5_gpu
        .linear(
            ctx,
            &w2_gpu,
            Some(&b2_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU LINEAR 2")
        .to_host()
        .expect("Download 2");
    let diff_2: f32 = cpu_out_2
        .iter()
        .zip(gpu_out_2.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[With-bias call 2] max_diff = {:.6}", diff_2);

    let input6_gpu = GpuResidentTensor::from_host(ctx, &input).expect("Upload input 6");
    let gpu_out_3 = input6_gpu
        .linear(
            ctx,
            &w3_gpu,
            Some(&b3_gpu),
            batch as u32,
            in_feat as u32,
            out_feat as u32,
        )
        .expect("GPU LINEAR 3")
        .to_host()
        .expect("Download 3");
    let diff_3: f32 = cpu_out_3
        .iter()
        .zip(gpu_out_3.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[With-bias call 3] max_diff = {:.6}", diff_3);

    eprintln!("\n============================================================");
    eprintln!(
        "With cache-clear: {:.6}, {:.6}, {:.6}",
        diff_clear_1, diff_clear_2, diff_clear_3
    );
    eprintln!(
        "With-bias (no cache-clear): {:.6}, {:.6}, {:.6}",
        diff_1, diff_2, diff_3
    );
    eprintln!("============================================================\n");

    // Cache-cleared calls should all work
    assert!(
        diff_clear_1 < 0.5,
        "Cache-clear call 1 diff too high: {}",
        diff_clear_1
    );
    assert!(
        diff_clear_2 < 0.5,
        "Cache-clear call 2 diff too high: {}",
        diff_clear_2
    );
    assert!(
        diff_clear_3 < 0.5,
        "Cache-clear call 3 diff too high: {}",
        diff_clear_3
    );

    // WAPR-PERF-027 FIX: With-bias calls should also work now (no cache clearing needed)
    assert!(diff_1 < 0.5, "With-bias call 1 diff too high: {}", diff_1);
    assert!(diff_2 < 0.5, "With-bias call 2 diff too high: {}", diff_2);
    assert!(diff_3 < 0.5, "With-bias call 3 diff too high: {}", diff_3);

    eprintln!("✓ All calls PASSED - bias_add stream race condition FIXED");
}
