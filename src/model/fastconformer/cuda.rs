//! CUDA GPU acceleration for the FastConformer acoustic encoder (`WAPR-TDT-001`).
//!
//! Keeps all FastConformer linear projections (subsampling pointwise + 24 Macaron
//! layers x 11 projections) resident in VRAM as IEEE-754 FP16 matrices and executes
//! dense projections via cuBLAS FP16->FP32 Tensor Core HGEMM (`CUBLAS_COMPUTE_32F`)
//! with reusable device scratch buffers and zero `unsafe` in this crate.

use super::conv_subsampling::LinearLayer;
use super::FastConformerEncoder;
use crate::model::transducer::int4_linear::{f32_to_f16, Int4LinearBlock};
use trueno_gpu::driver::{CublasHandle, CudaContext, CudaStream, GemmOp, GpuBuffer};

/// Initial reusable scratch capacity in elements (2M elements = 4 MiB FP16 / 8 MiB FP32).
const INITIAL_SCRATCH_ELEMS: usize = 2 * 1024 * 1024;

struct GpuLinearLayer {
    weight_f16: GpuBuffer<u16>,
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl GpuLinearLayer {
    fn upload(ctx: &CudaContext, layer: &LinearLayer) -> Result<(Self, usize), String> {
        let (weights_f16, bias) = layer
            .to_f16_weights_and_bias()
            .map_err(|e| format!("failed to dequantize FastConformer FP16 weight: {e}"))?;
        let weight_f16 = GpuBuffer::from_host(ctx, &weights_f16)
            .map_err(|e| format!("failed to upload FastConformer FP16 weight: {e}"))?;
        let bytes = weight_f16.size_bytes();
        Ok((
            Self {
                weight_f16,
                bias,
                in_dim: layer.in_dim(),
                out_dim: layer.out_dim(),
            },
            bytes,
        ))
    }

    fn upload_int4(ctx: &CudaContext, block: &Int4LinearBlock) -> Result<(Self, usize), String> {
        let weights_f16 = block
            .dequantize_to_f16()
            .map_err(|e| format!("failed to dequantize joint FP16 weight: {e}"))?;
        let bias = block
            .bias_slice()
            .map_or_else(|| vec![0.0_f32; block.out_dim()], <[f32]>::to_vec);
        let weight_f16 = GpuBuffer::from_host(ctx, &weights_f16)
            .map_err(|e| format!("failed to upload joint FP16 weight: {e}"))?;
        let bytes = weight_f16.size_bytes();
        Ok((
            Self {
                weight_f16,
                bias,
                in_dim: block.in_dim(),
                out_dim: block.out_dim(),
            },
            bytes,
        ))
    }
}

/// GPU-resident FastConformer encoder state (FP16 weights + reusable scratch buffers).
pub struct FastConformerCuda {
    cublas: CublasHandle,
    stream: CudaStream,
    subsampling_linears: Vec<GpuLinearLayer>,
    layers: Vec<Vec<GpuLinearLayer>>,
    joint_out_proj: Option<GpuLinearLayer>,
    act_f16_buf: GpuBuffer<u16>,
    out_f32_buf: GpuBuffer<f32>,
    act_f16_host: Vec<u16>,
    total_weight_bytes: usize,
}

impl FastConformerCuda {
    /// Upload all FastConformer linear weights to VRAM as FP16 and initialize cuBLAS.
    ///
    /// # Errors
    /// Returns an error if CUDA stream/cuBLAS creation or VRAM allocation fails.
    pub fn from_encoder(ctx: &CudaContext, encoder: &FastConformerEncoder) -> Result<Self, String> {
        let stream = CudaStream::new(ctx)
            .map_err(|e| format!("FastConformer CUDA stream creation failed: {e}"))?;
        let cublas = CublasHandle::new_with_tensor_cores(ctx)
            .or_else(|_| CublasHandle::new(ctx))
            .map_err(|e| format!("FastConformer cuBLAS initialization failed: {e}"))?;
        cublas
            .set_stream(&stream)
            .map_err(|e| format!("FastConformer cuBLAS set_stream failed: {e}"))?;

        let mut total_weight_bytes = 0_usize;
        let sub_refs = encoder.subsampling().linear_layers();
        let mut subsampling_linears = Vec::with_capacity(sub_refs.len());
        for layer in sub_refs {
            let (gpu_layer, bytes) = GpuLinearLayer::upload(ctx, layer)?;
            total_weight_bytes = total_weight_bytes.saturating_add(bytes);
            subsampling_linears.push(gpu_layer);
        }

        let enc_layers = encoder.layers();
        let mut layers = Vec::with_capacity(enc_layers.len());
        for block in enc_layers {
            let block_refs = block.linear_layers();
            let mut gpu_block = Vec::with_capacity(block_refs.len());
            for layer in block_refs {
                let (gpu_layer, bytes) = GpuLinearLayer::upload(ctx, layer)?;
                total_weight_bytes = total_weight_bytes.saturating_add(bytes);
                gpu_block.push(gpu_layer);
            }
            layers.push(gpu_block);
        }

        let act_f16_buf = GpuBuffer::new(ctx, INITIAL_SCRATCH_ELEMS)
            .map_err(|e| format!("FastConformer activation scratch alloc failed: {e}"))?;
        let out_f32_buf = GpuBuffer::new(ctx, INITIAL_SCRATCH_ELEMS)
            .map_err(|e| format!("FastConformer output scratch alloc failed: {e}"))?;

        Ok(Self {
            cublas,
            stream,
            subsampling_linears,
            layers,
            joint_out_proj: None,
            act_f16_buf,
            out_f32_buf,
            act_f16_host: Vec::with_capacity(INITIAL_SCRATCH_ELEMS),
            total_weight_bytes,
        })
    }

    /// Upload the TDT joint network output projection (`[vocab+dur, joint_dim]`) to VRAM as FP16.
    ///
    /// # Errors
    /// Returns an error if VRAM allocation or upload fails.
    pub fn attach_joint_out_proj(
        &mut self,
        ctx: &CudaContext,
        block: &Int4LinearBlock,
    ) -> Result<(), String> {
        let (gpu_layer, bytes) = GpuLinearLayer::upload_int4(ctx, block)?;
        self.total_weight_bytes = self.total_weight_bytes.saturating_add(bytes);
        self.joint_out_proj = Some(gpu_layer);
        Ok(())
    }

    /// Run the GPU-resident TDT joint output projection on a single `[joint_dim]` vector.
    ///
    /// # Errors
    /// Returns an error if `joint_out_proj` was not attached or CUDA execution fails.
    pub fn run_joint_out_proj(
        &mut self,
        ctx: &CudaContext,
        combined: &[f32],
    ) -> Result<Vec<f32>, String> {
        let (in_dim, out_dim, w_ptr) = {
            let layer = self
                .joint_out_proj
                .as_ref()
                .ok_or_else(|| "joint_out_proj not uploaded to GPU".to_string())?;
            (layer.in_dim, layer.out_dim, layer.weight_f16.as_ptr())
        };
        let mut out = self.run_gemm_f16_to_f32(ctx, w_ptr, in_dim, out_dim, combined)?;
        if let Some(ref layer) = self.joint_out_proj {
            add_bias_rows(&mut out, &layer.bias, out_dim);
        }
        Ok(out)
    }

    /// Total GPU VRAM bytes occupied by uploaded FP16 weight matrices.
    #[must_use]
    pub const fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    /// Encode `[n_frames, n_mels]` mel frames on GPU into `(hidden, out_frames)`.
    ///
    /// # Errors
    /// Returns an error if input shape/finiteness is invalid or any CUDA call fails.
    pub fn forward(
        &mut self,
        ctx: &CudaContext,
        encoder: &FastConformerEncoder,
        mel: &[f32],
        n_frames: usize,
    ) -> Result<(Vec<f32>, usize), String> {
        let cfg = encoder.config();
        let expected = n_frames.checked_mul(cfg.n_mels);
        if n_frames == 0 || expected != Some(mel.len()) {
            return Err("mel length must equal n_frames * n_mels with n_frames > 0".to_string());
        }
        if !mel.iter().all(|val| val.is_finite()) {
            return Err("mel input contains non-finite values".to_string());
        }
        if self.layers.len() != encoder.layers().len() {
            return Err("FastConformerCuda layer count mismatch".to_string());
        }

        let (mut hidden, out_frames) =
            encoder
                .subsampling()
                .forward_with_linear(mel, n_frames, |idx, inp| {
                    self.run_subsampling_linear(ctx, idx, inp)
                })?;

        let rel_pos = super::block::rel_pos_sinusoidal(out_frames, cfg.d_model);
        for (layer_idx, block) in encoder.layers().iter().enumerate() {
            hidden =
                block.forward_with_linear(&hidden, out_frames, &rel_pos, |proj_idx, inp| {
                    self.run_layer_linear(ctx, layer_idx, proj_idx, inp)
                })?;
        }

        let out = match encoder.final_norm() {
            Some(norm) => norm.apply(&hidden),
            None => hidden,
        };
        if !out.iter().all(|val| val.is_finite()) {
            return Err("non-finite CUDA encoder output".to_string());
        }
        Ok((out, out_frames))
    }

    fn run_subsampling_linear(
        &mut self,
        ctx: &CudaContext,
        idx: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let (in_dim, out_dim, w_ptr) = {
            let layer = self
                .subsampling_linears
                .get(idx)
                .ok_or_else(|| format!("subsampling GPU linear index {idx} out of bounds"))?;
            (layer.in_dim, layer.out_dim, layer.weight_f16.as_ptr())
        };
        let mut out = self.run_gemm_f16_to_f32(ctx, w_ptr, in_dim, out_dim, input)?;
        let bias = &self.subsampling_linears[idx].bias;
        add_bias_rows(&mut out, bias, out_dim);
        Ok(out)
    }

    fn run_layer_linear(
        &mut self,
        ctx: &CudaContext,
        layer_idx: usize,
        proj_idx: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        let (in_dim, out_dim, w_ptr) = {
            let layer = self
                .layers
                .get(layer_idx)
                .and_then(|blk| blk.get(proj_idx))
                .ok_or_else(|| {
                    format!("layer GPU linear ({layer_idx}, {proj_idx}) out of bounds")
                })?;
            (layer.in_dim, layer.out_dim, layer.weight_f16.as_ptr())
        };
        let mut out = self.run_gemm_f16_to_f32(ctx, w_ptr, in_dim, out_dim, input)?;
        let bias = &self.layers[layer_idx][proj_idx].bias;
        add_bias_rows(&mut out, bias, out_dim);
        Ok(out)
    }

    fn run_gemm_f16_to_f32(
        &mut self,
        ctx: &CudaContext,
        weight_f16_ptr: u64,
        in_dim: usize,
        out_dim: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        if in_dim == 0 || out_dim == 0 || input.len() % in_dim != 0 {
            return Err("invalid FastConformer GPU linear input shape".to_string());
        }
        let n_rows = input.len() / in_dim;
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let out_elems = n_rows
            .checked_mul(out_dim)
            .ok_or_else(|| "GPU linear output size overflow".to_string())?;
        let m_i32 =
            i32::try_from(out_dim).map_err(|_| "out_dim exceeds i32 for cuBLAS".to_string())?;
        let n_i32 =
            i32::try_from(n_rows).map_err(|_| "n_rows exceeds i32 for cuBLAS".to_string())?;
        let k_i32 =
            i32::try_from(in_dim).map_err(|_| "in_dim exceeds i32 for cuBLAS".to_string())?;

        // Convert FP32 activations into reusable FP16 staging buffer.
        self.act_f16_host.clear();
        self.act_f16_host.resize(input.len(), 0);
        convert_f32_slice_to_f16(input, &mut self.act_f16_host);

        if self.act_f16_buf.len() < input.len() {
            self.act_f16_buf = GpuBuffer::new(ctx, input.len())
                .map_err(|e| format!("FastConformer activation scratch grow failed: {e}"))?;
        }
        if self.out_f32_buf.len() < out_elems {
            self.out_f32_buf = GpuBuffer::new(ctx, out_elems)
                .map_err(|e| format!("FastConformer output scratch grow failed: {e}"))?;
        }

        self.act_f16_buf
            .copy_from_host_at(&self.act_f16_host, 0)
            .map_err(|e| format!("FastConformer H2D activation copy failed: {e}"))?;

        // Row-major C[n_rows, out_dim] = X[n_rows, in_dim] @ W[out_dim, in_dim]^T
        // In column-major cuBLAS: C_col[out_dim, n_rows] = W_col^T @ X_col.
        self.cublas
            .gemm_f16_to_f32(
                GemmOp::Trans,
                GemmOp::NoTrans,
                m_i32,
                n_i32,
                k_i32,
                1.0,
                weight_f16_ptr,
                k_i32,
                self.act_f16_buf.as_ptr(),
                k_i32,
                0.0,
                self.out_f32_buf.as_ptr(),
                m_i32,
            )
            .map_err(|e| format!("FastConformer cuBLAS HGEMM failed: {e}"))?;

        self.stream
            .synchronize()
            .map_err(|e| format!("FastConformer CUDA stream sync failed: {e}"))?;

        let mut out = vec![0.0_f32; out_elems];
        self.out_f32_buf
            .copy_to_host_at(&mut out, 0)
            .map_err(|e| format!("FastConformer D2H output copy failed: {e}"))?;
        Ok(out)
    }
}

fn convert_f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    #[cfg(feature = "parallel")]
    if src.len() >= 16_384 {
        use rayon::prelude::*;
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(out, &val)| *out = f32_to_f16(val));
        return;
    }
    for (out, &val) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_f16(val);
    }
}

fn add_bias_rows(out: &mut [f32], bias: &[f32], out_dim: usize) {
    #[cfg(feature = "parallel")]
    if out.len() >= 16_384 {
        use rayon::prelude::*;
        out.par_chunks_exact_mut(out_dim).for_each(|row| {
            for (dst, &b) in row.iter_mut().zip(bias.iter()) {
                *dst += b;
            }
        });
        return;
    }
    for row in out.chunks_exact_mut(out_dim) {
        for (dst, &b) in row.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::fastconformer::FastConformerConfig;

    #[test]
    fn cuda_fastconformer_matches_cpu_on_tiny_test() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let cfg = FastConformerConfig::tiny_test();
        let encoder = FastConformerEncoder::new(cfg).expect("tiny encoder");
        let mut cuda_enc =
            FastConformerCuda::from_encoder(&ctx, &encoder).expect("from_encoder CUDA");
        assert!(cuda_enc.total_weight_bytes() > 0);

        let n_frames = 32;
        let mel: Vec<f32> = (0..n_frames * cfg.n_mels)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let (cpu_out, cpu_frames) = encoder.forward(&mel, n_frames).expect("cpu forward");
        let (gpu_out, gpu_frames) = cuda_enc
            .forward(&ctx, &encoder, &mel, n_frames)
            .expect("gpu forward");

        assert_eq!(gpu_frames, cpu_frames);
        assert_eq!(gpu_out.len(), cpu_out.len());
        let max_diff = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "CUDA FastConformer diverged from CPU: max_abs_diff={max_diff}"
        );
    }

    #[test]
    fn cuda_parakeet_tiny_transcribe_matches_cpu() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let model = crate::model::transducer::parakeet_runtime::ParakeetTdtModel::tiny_test()
            .expect("tiny parakeet model");
        let mut cuda_enc = model.build_cuda_encoder(&ctx).expect("build_cuda_encoder");
        let (expected_bytes, _max_layer) = model.gpu_fp16_weight_bytes();
        assert_eq!(cuda_enc.total_weight_bytes() as u64, expected_bytes);
        model
            .warmup_cuda_encoder(&mut cuda_enc, &ctx)
            .expect("warmup_cuda_encoder");

        let pcm: Vec<f32> = (0..16_000)
            .map(|i| ((i as f32) * 0.03).sin() * 0.25)
            .collect();
        let cpu = model.transcribe_pcm(&pcm, None).expect("cpu transcribe");
        let gpu = model
            .transcribe_pcm_cuda(&mut cuda_enc, &ctx, &pcm, None)
            .expect("gpu transcribe");

        assert_eq!(gpu.encoder_frames, cpu.encoder_frames);
        let cpu_ids: Vec<u32> = cpu.tokens.iter().map(|t| t.token_id).collect();
        let gpu_ids: Vec<u32> = gpu.tokens.iter().map(|t| t.token_id).collect();
        assert_eq!(
            gpu_ids, cpu_ids,
            "CUDA Parakeet token IDs diverged from CPU"
        );
    }
}
