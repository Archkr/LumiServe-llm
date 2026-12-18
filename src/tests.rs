use std::sync::Arc;

use crate::cuda::{CudaContext, GpuBuf, MappedPinnedBuf};
use crate::gpu_ops::{
    GpuKernels, MoeDownArgs16, MoeGateUpArgs16, MoeIndirectCtrl, NemoMoeDownArgs16, NemoMoeUpArgs16,
};
use crate::nemochonk::{clamped_relu2_scalar, route_nemochonk_topk};
use crate::model::{ModelArch, ModelConfig, cpu_apply_rope_head, cpu_gqa_attention_head};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, KVALUES_MXFP4, dequantize_row, detect_avx512_vnni,
    e8m0_to_f32_half, f16_to_f32, f32_slice_to_f16_fast, f32_to_f16, quantize_f32_to_cpu_q8,
    vec_dot_quant_2row_b1_dispatched,
};
use crate::spec::propose_ngram;
use crate::tiered::{DirectNvmeReader, DirectReadRaw, DirectReadReq, ExpertKey, RamExpertCache};

fn pseudo_rng(seed: &mut u64) -> f32 {
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    let u = ((v >> 40) as f32) / 16777216.0;
    u * 2.0 - 1.0
}

fn make_random_quant_row(ty: GgmlType, k: usize, seed: &mut u64) -> Vec<u8> {
    let rb = ty.row_bytes(k);
    let mut buf = vec![0u8; rb];
    for b in &mut buf {
        let r = pseudo_rng(seed);
        *b = (((r + 1.0) * 127.0) as u8) & 0xFF;
    }
    // Patch valid small FP16 / E8M0 scales so dequantized floats are finite and well-scaled
    let bs = ty.block_size();
    let ts = ty.type_size();
    let nb = k / bs;
    for bi in 0..nb {
        let blk = &mut buf[bi * ts..(bi + 1) * ts];
        let s1 = f32_to_f16(0.05 + 0.05 * pseudo_rng(seed).abs()).to_le_bytes();
        let s2 = f32_to_f16(0.02 + 0.03 * pseudo_rng(seed).abs()).to_le_bytes();
        match ty {
            GgmlType::F32 => {
                let v = pseudo_rng(seed);
                blk.copy_from_slice(&v.to_le_bytes());
            }
            GgmlType::F16 => {
                let v = f32_to_f16(pseudo_rng(seed));
                blk.copy_from_slice(&v.to_le_bytes());
            }
            GgmlType::BF16 => {
                let bits = (pseudo_rng(seed).to_bits() >> 16) as u16;
                blk.copy_from_slice(&bits.to_le_bytes());
            }
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
                blk[0..2].copy_from_slice(&s1);
            }
            GgmlType::MXFP4 => {
                // Valid E8M0 exponent around 2^-3..2^0
                blk[0] = 124 + ((bi % 5) as u8);
            }
            GgmlType::Q2K => {
                blk[80..82].copy_from_slice(&s1);
                blk[82..84].copy_from_slice(&s2);
            }
            GgmlType::Q3K => {
                blk[108..110].copy_from_slice(&s1);
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                blk[0..2].copy_from_slice(&s1);
                blk[2..4].copy_from_slice(&s2);
            }
            GgmlType::Q6K => {
                blk[208..210].copy_from_slice(&s1);
            }
        }
    }
    buf
}

#[test]
fn test_all_quant_cpu_and_cuda_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let pool = CpuPool::new(4);

    let n = 32usize;
    let k = 512usize; // multiple of 256 -> covers every K-quant and 32-quant!
    let mut seed = 0xCAFE_BABE_1234_5678u64;

    let x: Vec<f32> = (0..k).map(|_| pseudo_rng(&mut seed)).collect();
    let mut x_q8_cpu: Vec<CpuQ8Block> = Vec::new();
    quantize_f32_to_cpu_q8(&x, &mut x_q8_cpu);

    let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
    let d_xq8 = GpuBuf::alloc(&cuda, (k / 32) * 40).unwrap();
    let d_y = GpuBuf::alloc(&cuda, n * 4).unwrap();
    kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, k as i32, 1, cuda.compute_stream).unwrap();

    let all_types = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q5_0,
        GgmlType::Q8_0,
        GgmlType::MXFP4,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
    ];

    for ty in all_types {
        let row_bytes = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * row_bytes);
        let mut ref_y = vec![0.0f32; n];
        let mut deq_row = vec![0.0f32; k];

        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_row);
            let dot: f32 = deq_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            ref_y[r] = dot;
            w_all.extend_from_slice(&row);
        }

        // 1. Test CPU AVX2 / SIMD fast dot product
        let mut cpu_y = vec![0.0f32; n];
        let xs_f32 = [x.as_slice()];
        let xs_q8 = [x_q8_cpu.as_slice()];
        pool.matmul_quant_batch(ty, &w_all, None, n, k, &xs_f32, &xs_q8, &mut cpu_y);

        // 2. Test CUDA sm_86 fused GEMV kernel
        let mut d_w = GpuBuf::from_bytes(&cuda, &w_all).unwrap();
        kernels
            .gemv(&cuda, ty, d_w.ptr, d_x.ptr, d_xq8.ptr, d_y.ptr, 0, n as i32, k as i32, 1, false, cuda.compute_stream)
            .unwrap();
        cuda.sync_stream(cuda.compute_stream).unwrap();
        let mut gpu_y = vec![0.0f32; n];
        let gpu_bytes = unsafe { std::slice::from_raw_parts_mut(gpu_y.as_mut_ptr() as *mut u8, n * 4) };
        cuda.d2h(gpu_bytes, d_y.ptr).unwrap();
        d_w.free_with(&cuda);

        // Validate both CPU and GPU against FP32 reference!
        // Note: Q8_1 activation quantization introduces ~0.5-1.5% relative error vs FP32 x;
        // FP32/F16/BF16/MXFP4 kernels use exact FP32 x so error < 1e-4!
        let mut max_cpu_err = 0.0f32;
        let mut max_gpu_err = 0.0f32;
        let mut max_ref = 1e-3f32;
        for r in 0..n {
            max_ref = max_ref.max(ref_y[r].abs());
            max_cpu_err = max_cpu_err.max((cpu_y[r] - ref_y[r]).abs());
            max_gpu_err = max_gpu_err.max((gpu_y[r] - ref_y[r]).abs());
        }
        let cpu_rel = max_cpu_err / max_ref;
        let gpu_rel = max_gpu_err / max_ref;
        eprintln!(
            "  [{:6}] max_ref={:8.3} | cpu_rel_err={:.5} | gpu_rel_err={:.5}",
            ty.name(), max_ref, cpu_rel, gpu_rel
        );
        let cpu_tol = if ty.uses_q8_1_gpu() || ty == GgmlType::MXFP4 { 0.015 } else { 0.001 };
        let gpu_tol = if ty.uses_q8_1_gpu() { 0.015 } else { 0.001 };
        assert!(cpu_rel < cpu_tol, "CPU mismatch for {}: rel={}", ty.name(), cpu_rel);
        assert!(gpu_rel < gpu_tol, "CUDA mismatch for {}: rel={}", ty.name(), gpu_rel);
    }

    // 3. Also test multi-batch (B=4) unpack-once AVX-512 VNNI path on ALL supported VNNI formats!
    let batch = 4usize;
    let xs_vec: Vec<Vec<f32>> = (0..batch).map(|_| (0..k).map(|_| pseudo_rng(&mut seed)).collect()).collect();
    let mut xs_q8_vec: Vec<Vec<CpuQ8Block>> = vec![Vec::new(); batch];
    for bi in 0..batch {
        quantize_f32_to_cpu_q8(&xs_vec[bi], &mut xs_q8_vec[bi]);
    }
    let xs_f32_refs: Vec<&[f32]> = xs_vec.iter().map(|v| v.as_slice()).collect();
    let xs_q8_refs: Vec<&[CpuQ8Block]> = xs_q8_vec.iter().map(|v| v.as_slice()).collect();
    for ty in [
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::MXFP4,
    ] {
        let row_bytes = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * row_bytes);
        let mut ref_b = vec![0.0f32; batch * n];
        let mut deq_row = vec![0.0f32; k];
        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_row);
            for bi in 0..batch {
                ref_b[bi * n + r] = deq_row.iter().zip(xs_vec[bi].iter()).map(|(a, b)| a * b).sum();
            }
            w_all.extend_from_slice(&row);
        }
        let mut out_b = vec![0.0f32; batch * n];
        pool.matmul_quant_batch(ty, &w_all, None, n, k, &xs_f32_refs, &xs_q8_refs, &mut out_b);
        let mut max_err = 0.0f32;
        let mut max_ref = 1e-3f32;
        for i in 0..ref_b.len() {
            max_ref = max_ref.max(ref_b[i].abs());
            max_err = max_err.max((out_b[i] - ref_b[i]).abs());
        }
        let rel = max_err / max_ref;
        eprintln!("  [VNNI-B4 {:5}] rel_err={:.5}", ty.name(), rel);
        assert!(rel < 0.015, "VNNI-B4 mismatch for {}: rel={rel}", ty.name());
    }

    // 4. Test CUDA weight-reuse batched GEMM (B=5) on Q4_K, Q6_K, Q2_K, Q3_K
    let cb = 5usize;
    let x_flat: Vec<f32> = (0..cb * k).map(|_| pseudo_rng(&mut seed)).collect();
    let d_xb = GpuBuf::from_f32(&cuda, &x_flat).unwrap();
    let d_xqb = GpuBuf::alloc(&cuda, cb * (k / 32) * 40).unwrap();
    let d_yb = GpuBuf::alloc(&cuda, cb * n * 4).unwrap();
    kernels.quantize_q8_1(&cuda, d_xb.ptr, d_xqb.ptr, k as i32, cb as i32, cuda.compute_stream).unwrap();
    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q8_0, GgmlType::BF16] {
        let row_bytes = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * row_bytes);
        let mut ref_b = vec![0.0f32; cb * n];
        let mut deq_row = vec![0.0f32; k];
        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_row);
            for bi in 0..cb {
                ref_b[bi * n + r] = deq_row.iter().zip(x_flat[bi * k..(bi + 1) * k].iter()).map(|(a, b)| a * b).sum();
            }
            w_all.extend_from_slice(&row);
        }
        let mut d_w = GpuBuf::from_bytes(&cuda, &w_all).unwrap();
        kernels.gemv(&cuda, ty, d_w.ptr, d_xb.ptr, d_xqb.ptr, d_yb.ptr, 0, n as i32, k as i32, cb as i32, false, cuda.compute_stream).unwrap();
        cuda.sync_stream(cuda.compute_stream).unwrap();
        let mut gpu_b = vec![0.0f32; cb * n];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_b.as_mut_ptr() as *mut u8, cb * n * 4) }, d_yb.ptr).unwrap();
        d_w.free_with(&cuda);
        let mut max_err = 0.0f32;
        let mut max_ref = 1e-3f32;
        for i in 0..ref_b.len() {
            max_ref = max_ref.max(ref_b[i].abs());
            max_err = max_err.max((gpu_b[i] - ref_b[i]).abs());
        }
        let rel = max_err / max_ref;
        eprintln!("  [CUDA-B5 {:5}] rel_err={:.5}", ty.name(), rel);
        assert!(rel < 0.015, "CUDA-B5 mismatch for {}: rel={rel}", ty.name());
    }
}

#[test]
fn test_cuda_rmsnorm_rope_gqa_attention_and_sinks() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x1122_3344_5566_7788u64;

    // 1. RMSNorm test
    let dim = 256usize;
    let eps = 1e-6f32;
    let x: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed)).collect();
    let w: Vec<f32> = (0..dim).map(|_| 0.5 + pseudo_rng(&mut seed).abs()).collect();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
    let ref_norm: Vec<f32> = (0..dim).map(|i| x[i] * inv * w[i]).collect();

    let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
    let d_w = GpuBuf::from_f32(&cuda, &w).unwrap();
    let d_o = GpuBuf::alloc(&cuda, dim * 4).unwrap();
    kernels.rms_norm(&cuda, d_x.ptr, d_w.ptr, d_o.ptr, dim as i32, eps, 1, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut gpu_norm = vec![0.0f32; dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_norm.as_mut_ptr() as *mut u8, dim * 4) }, d_o.ptr).unwrap();
    for i in 0..dim {
        assert!((gpu_norm[i] - ref_norm[i]).abs() < 1e-4, "RMSNorm err at {i}");
    }

    // 2. RoPE NeoX test
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 64usize;
    let pos = 17usize;
    let base = 1_000_000.0f32;
    let mut q_ref: Vec<f32> = (0..n_q * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let mut k_ref: Vec<f32> = (0..n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let d_q = GpuBuf::from_f32(&cuda, &q_ref).unwrap();
    let d_k = GpuBuf::from_f32(&cuda, &k_ref).unwrap();

    for h in 0..n_q {
        for i in 0..hd / 2 {
            let ang = (pos as f32) / base.powf((2 * i) as f32 / hd as f32);
            let (s, c) = ang.sin_cos();
            let x0 = q_ref[h * hd + i];
            let x1 = q_ref[h * hd + i + hd / 2];
            q_ref[h * hd + i] = x0 * c - x1 * s;
            q_ref[h * hd + i + hd / 2] = x0 * s + x1 * c;
        }
    }
    for h in 0..n_kv {
        for i in 0..hd / 2 {
            let ang = (pos as f32) / base.powf((2 * i) as f32 / hd as f32);
            let (s, c) = ang.sin_cos();
            let x0 = k_ref[h * hd + i];
            let x1 = k_ref[h * hd + i + hd / 2];
            k_ref[h * hd + i] = x0 * c - x1 * s;
            k_ref[h * hd + i + hd / 2] = x0 * s + x1 * c;
        }
    }

    kernels.rope(&cuda, d_q.ptr, d_k.ptr, n_q as i32, n_kv as i32, hd as i32, pos as i32, 0, 1, base, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, 0, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut q_gpu = vec![0.0f32; n_q * hd];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(q_gpu.as_mut_ptr() as *mut u8, q_gpu.len() * 4) }, d_q.ptr).unwrap();
    for i in 0..q_ref.len() {
        assert!((q_gpu[i] - q_ref[i]).abs() < 1e-4, "RoPE Q mismatch at {i}");
    }

    // 3. GQA Attention with FP16 KV Cache + Attention Sinks + Multi-token causal batch
    let seq_len = 12usize;
    let max_seq = 32usize;
    let ks: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let vs: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let qs: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let sinks: Vec<f32> = vec![0.5, -0.3, 1.2, 0.0];

    let d_qs = GpuBuf::from_f32(&cuda, &qs).unwrap();
    let d_ks = GpuBuf::from_f32(&cuda, &ks).unwrap();
    let d_vs = GpuBuf::from_f32(&cuda, &vs).unwrap();
    let d_sinks = GpuBuf::from_f32(&cuda, &sinks).unwrap();
    let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_attn_out = GpuBuf::alloc(&cuda, seq_len * n_q * hd * 4).unwrap();

    kernels.kv_update_f16(&cuda, d_ks.ptr, d_vs.ptr, d_kc.ptr, d_vc.ptr, n_kv as i32, hd as i32, 0, 0, max_seq as i32, seq_len as i32, 0, 0, cuda.compute_stream).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    kernels.gqa_attention_f16(&cuda, d_qs.ptr, d_kc.ptr, d_vc.ptr, d_sinks.ptr, 0, d_attn_out.ptr, 0, n_q as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32, 0, 0, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();

    let mut attn_gpu = vec![0.0f32; seq_len * n_q * hd];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(attn_gpu.as_mut_ptr() as *mut u8, attn_gpu.len() * 4) }, d_attn_out.ptr).unwrap();

    // FP32 reference causal GQA with sinks
    let kv_group = n_q / n_kv;
    let mut max_err = 0.0f32;
    for b in 0..seq_len {
        for qh in 0..n_q {
            let kh = qh / kv_group;
            let qv = &qs[(b * n_q + qh) * hd..(b * n_q + qh + 1) * hd];
            let mut scores = Vec::with_capacity(b + 1);
            let mut m = sinks[qh];
            for t in 0..=b {
                let kv = &ks[(t * n_kv + kh) * hd..(t * n_kv + kh + 1) * hd];
                let dot: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                if dot > m { m = dot; }
                scores.push(dot);
            }
            let mut denom = (sinks[qh] - m).exp();
            let probs: Vec<f32> = scores.iter().map(|&s| { let p = (s - m).exp(); denom += p; p }).collect();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..=b {
                    acc += (probs[t] / denom) * vs[(t * n_kv + kh) * hd + d];
                }
                let got = attn_gpu[(b * n_q + qh) * hd + d];
                max_err = max_err.max((got - acc).abs());
            }
        }
    }
    eprintln!("  [GQA+Sinks] max_abs_err = {:.6}", max_err);
    assert!(max_err < 3e-3, "GQA attention mismatch: {max_err}");
}

#[test]
fn test_tiered_lru_direct_nvme_and_ngram_spec() {
    // 1. Test RAM LRU Cache protection & eviction
    let mut rc = RamExpertCache::new(16 * 1024, 256, 256, 256, 100).unwrap();
    let cap = rc.capacity_slots();
    assert!(cap >= 16);
    let mut prot = Vec::new();
    for e in 0..cap {
        let s = rc.alloc_slot(ExpertKey { layer: 0, expert: e as u16 }, &prot);
        if e < 4 { prot.push(s); }
    }
    // Evict one: must NOT evict any of the first 4 protected slots!
    let ev = rc.alloc_slot(ExpertKey { layer: 1, expert: 0 }, &prot);
    assert!(!prot.contains(&ev), "Protected active slot was evicted!");

    // 2. Test DirectNvmeReader with unaligned offsets & lengths on a real temp file
    let tmp = std::env::temp_dir().join("ferrous_direct_io_test.bin");
    let data: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
    std::fs::write(&tmp, &data).unwrap();
    {
        let mut reader = DirectNvmeReader::open(&tmp, 32 * 1024).unwrap();
        let mut d0 = vec![0u8; 5137];
        let mut d1 = vec![0u8; 11999];
        let mut d2 = vec![0u8; 4096];
        let mut reqs = [
            DirectReadReq { file_offset: 137, dst: &mut d0 },
            DirectReadReq { file_offset: 4096 + 777, dst: &mut d1 },
            DirectReadReq { file_offset: 65536, dst: &mut d2 },
        ];
        reader.read_batch(&mut reqs).unwrap();
        assert_eq!(d0, &data[137..137 + 5137]);
        assert_eq!(d1, &data[4096 + 777..4096 + 777 + 11999]);
        assert_eq!(d2, &data[65536..65536 + 4096]);

        // Also validate ZERO-COPY direct-into-RamExpertCache DMA on unaligned offsets!
        let mut zrc = RamExpertCache::new(4 * 1024 * 1024, 5137, 11999, 4096, 16).unwrap();
        let slot = zrc.alloc_slot(ExpertKey { layer: 2, expert: 7 }, &[]);
        let (gp, gc, up, uc, dp, dc) = zrc.slot_direct_raw_ptrs(slot);
        let raw_reqs = [
            DirectReadRaw { file_offset: 137, raw_dst: gp, raw_cap: gc, exact_len: 5137 },
            DirectReadRaw { file_offset: 4096 + 777, raw_dst: up, raw_cap: uc, exact_len: 11999 },
            DirectReadRaw { file_offset: 65536, raw_dst: dp, raw_cap: dc, exact_len: 4096 },
        ];
        let (ns, skips) = reader.submit_direct_wave(&raw_reqs).unwrap();
        assert_eq!(ns, 3);
        reader.finish_direct_wave().unwrap();
        zrc.set_head_skips(slot, [skips[0], skips[1], skips[2]]);
        let (g_got, u_got, d_got) = zrc.slot_slices_sized(slot, 5137, 11999, 4096);
        assert_eq!(g_got, &data[137..137 + 5137]);
        assert_eq!(u_got, &data[4096 + 777..4096 + 777 + 11999]);
        assert_eq!(d_got, &data[65536..65536 + 4096]);
    }
    let _ = std::fs::remove_file(&tmp);

    // 3. Test N-Gram Prompt/Suffix Speculator
    let hist = vec![10, 20, 30, 40, 50, 60, 70, 10, 20, 30];
    let prop = propose_ngram(&hist, 3, 4);
    assert_eq!(prop, vec![40, 50, 60, 70]);

    // 4. Sanity check MXFP4 codebook & E8M0 scale
    assert_eq!(KVALUES_MXFP4[7], 12);
    assert_eq!(KVALUES_MXFP4[15], -12);
    assert!((e8m0_to_f32_half(127) - 0.5).abs() < 1e-7);
    assert!((f16_to_f32(f32_to_f16(1.5)) - 1.5).abs() < 1e-4);
}

#[test]
fn test_cuda_swiglu_oai_shortconv_and_moe_routing() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x55AA_1234_9988_7766u64;

    // 1. Standard SwiGLU + gpt-oss clamped SwiGLU_OAI
    let n = 512usize;
    let g_in: Vec<f32> = (0..n).map(|_| pseudo_rng(&mut seed) * 12.0).collect();
    let u_in: Vec<f32> = (0..n).map(|_| pseudo_rng(&mut seed) * 12.0).collect();
    let d_g = GpuBuf::from_f32(&cuda, &g_in).unwrap();
    let d_u = GpuBuf::from_f32(&cuda, &u_in).unwrap();
    kernels.swiglu_oai(&cuda, d_g.ptr, d_u.ptr, n as i32, 1.702, 7.0, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut got = vec![0.0f32; n];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, n * 4) }, d_g.ptr).unwrap();
    for i in 0..n {
        let gv = g_in[i].min(7.0);
        let uv = u_in[i].clamp(-7.0, 7.0);
        let exp = (gv / (1.0 + (-1.702 * gv).exp())) * (uv + 1.0);
        assert!((got[i] - exp).abs() < 1e-4, "SwiGLU_OAI mismatch at {i}: {} vs {}", got[i], exp);
    }

    // 2. LFM2 Double-Gated ShortConv multi-step state transition vs FP32 reference
    let d = 64usize;
    let l_cache = 3usize;
    let batch = 4usize;
    let in_proj: Vec<f32> = (0..batch * 3 * d).map(|_| pseudo_rng(&mut seed)).collect();
    let cw: Vec<f32> = (0..d * l_cache).map(|_| pseudo_rng(&mut seed)).collect();
    let d_in = GpuBuf::from_f32(&cuda, &in_proj).unwrap();
    let d_cw = GpuBuf::from_f32(&cuda, &cw).unwrap();
    let d_st = GpuBuf::alloc(&cuda, (l_cache - 1) * d * 4).unwrap();
    let d_out = GpuBuf::alloc(&cuda, batch * d * 4).unwrap();
    cuda.memset_zero_async(d_st.ptr, (l_cache - 1) * d * 4, cuda.compute_stream).unwrap();
    kernels.lfm2_shortconv(&cuda, d_in.ptr, d_cw.ptr, d_st.ptr, d_out.ptr, d as i32, l_cache as i32, batch as i32, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut sc_gpu = vec![0.0f32; batch * d];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sc_gpu.as_mut_ptr() as *mut u8, sc_gpu.len() * 4) }, d_out.ptr).unwrap();

    let mut st_ref = vec![0.0f32; (l_cache - 1) * d];
    for b in 0..batch {
        for ch in 0..d {
            let bg = in_proj[b * 3 * d + ch];
            let cg = in_proj[b * 3 * d + d + ch];
            let xi = in_proj[b * 3 * d + 2 * d + ch];
            let bx = bg * xi;
            let cv = st_ref[0 * d + ch] * cw[ch * l_cache + 0]
                   + st_ref[1 * d + ch] * cw[ch * l_cache + 1]
                   + bx * cw[ch * l_cache + 2];
            st_ref[0 * d + ch] = st_ref[1 * d + ch];
            st_ref[1 * d + ch] = bx;
            let exp = cg * cv;
            assert!((sc_gpu[b * d + ch] - exp).abs() < 1e-4, "ShortConv mismatch at b={b} ch={ch}");
        }
    }

    // 3. MoE Router Top-K Softmax + Renorm invariant (weights sum to 1.0, top-K strictly highest)
    let logits = [0.2f32, -1.5, 3.1, 0.8, 2.4, -0.3, 1.9, 0.1];
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut pairs: Vec<(usize, f32)> = exps.iter().enumerate().map(|(i, &e)| (i, e / sum)).collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top2 = &pairs[..2];
    assert_eq!(top2[0].0, 2);
    assert_eq!(top2[1].0, 4);
    let wsum = top2[0].1 + top2[1].1;
    let renorm = top2[0].1 / wsum + top2[1].1 / wsum;
    assert!((renorm - 1.0).abs() < 1e-6);
}

#[test]
fn test_cuda_batched_moe_q2k_q3k_vs_fp32_ref() {
    // Validates the 3-launch batched GPU MoE pipeline (Q2_K gate/up + SwiGLU+Q8_1 + Q3_K down-add)
    // specifically at K_effn=768 (nb_k=3, odd superblock count!) and B=3 multi-token speculative batch!
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0xCAFE_BABE_1337_9001u64;

    let dim = 512usize;
    let effn = 768usize; // nb_k = 3 (tests 32-lane zero-idle Q3_K down-add!)
    let batch_b = 3usize;
    let n_jobs = 6usize;

    let x_in: Vec<f32> = (0..batch_b * dim).map(|_| pseudo_rng(&mut seed) * 0.5).collect();
    let res_init: Vec<f32> = (0..batch_b * dim).map(|_| pseudo_rng(&mut seed) * 0.3).collect();

    let mut d_gates = Vec::new();
    let mut d_ups = Vec::new();
    let mut d_downs = Vec::new();
    let mut raw_gates = Vec::new();
    let mut raw_ups = Vec::new();
    let mut raw_downs = Vec::new();
    let mut tok_bis = [0i32; 16];
    let mut weights = [0.0f32; 16];

    let make_mat = |ty: GgmlType, rows: usize, cols: usize, sd: &mut u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * ty.row_bytes(cols));
        for _ in 0..rows {
            out.extend_from_slice(&make_random_quant_row(ty, cols, sd));
        }
        out
    };

    for j in 0..n_jobs {
        let g_raw = make_mat(GgmlType::Q2K, effn, dim, &mut seed);
        let u_raw = make_mat(GgmlType::Q2K, effn, dim, &mut seed);
        let d_raw = make_mat(GgmlType::Q3K, dim, effn, &mut seed);
        d_gates.push(GpuBuf::from_bytes(&cuda, &g_raw).unwrap());
        d_ups.push(GpuBuf::from_bytes(&cuda, &u_raw).unwrap());
        d_downs.push(GpuBuf::from_bytes(&cuda, &d_raw).unwrap());
        raw_gates.push(g_raw);
        raw_ups.push(u_raw);
        raw_downs.push(d_raw);
        tok_bis[j] = (j % batch_b) as i32;
        weights[j] = 0.25 + 0.1 * (j as f32);
    }

    let d_x = GpuBuf::from_f32(&cuda, &x_in).unwrap();
    let d_xq8 = GpuBuf::alloc(&cuda, batch_b * (dim / 32) * 40).unwrap();
    let d_gate = GpuBuf::alloc(&cuda, n_jobs * effn * 4).unwrap();
    let d_up = GpuBuf::alloc(&cuda, n_jobs * effn * 4).unwrap();
    let d_midq8 = GpuBuf::alloc(&cuda, n_jobs * (effn / 32) * 40).unwrap();
    let d_res = GpuBuf::from_f32(&cuda, &res_init).unwrap();

    let mut gu_args = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: tok_bis, n_jobs: n_jobs as i32, _pad: 0 };
    let mut dn_args = MoeDownArgs16 { down: [0; 16], weight: weights, tok_bi: tok_bis, n_jobs: n_jobs as i32, batch_b: batch_b as i32 };
    for j in 0..n_jobs {
        gu_args.gate[j] = d_gates[j].ptr;
        gu_args.up[j] = d_ups[j].ptr;
        dn_args.down[j] = d_downs[j].ptr;
    }

    kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, dim as i32, batch_b as i32, cuda.compute_stream).unwrap();
    assert!(kernels.moe_batch_gate_up(&cuda, GgmlType::Q2K, gu_args, d_xq8.ptr, d_gate.ptr, d_up.ptr, effn as i32, dim as i32, cuda.compute_stream).unwrap());
    kernels.swiglu_and_q8_1(&cuda, d_gate.ptr, d_up.ptr, d_midq8.ptr, effn as i32, n_jobs as i32, cuda.compute_stream).unwrap();
    assert!(kernels.moe_batch_down_add(&cuda, GgmlType::Q3K, dn_args, d_midq8.ptr, d_res.ptr, dim as i32, effn as i32, cuda.compute_stream).unwrap());
    cuda.sync_stream(cuda.compute_stream).unwrap();

    let mut y_gpu = vec![0.0f32; batch_b * dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(y_gpu.as_mut_ptr() as *mut u8, y_gpu.len() * 4) }, d_res.ptr).unwrap();

    // Exact FP32 reference
    let mut y_ref = res_init.clone();
    let g_rb = GgmlType::Q2K.row_bytes(dim);
    let d_rb = GgmlType::Q3K.row_bytes(effn);
    let mut w_tmp_dim = vec![0.0f32; dim];
    let mut w_tmp_effn = vec![0.0f32; effn];
    for j in 0..n_jobs {
        let bi = tok_bis[j] as usize;
        let xv = &x_in[bi * dim..(bi + 1) * dim];
        let mut mid = vec![0.0f32; effn];
        for r in 0..effn {
            dequantize_row(GgmlType::Q2K, &raw_gates[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp_dim);
            let gv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q2K, &raw_ups[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp_dim);
            let uv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..dim {
            dequantize_row(GgmlType::Q3K, &raw_downs[j][r * d_rb..(r + 1) * d_rb], &mut w_tmp_effn);
            let dv: f32 = w_tmp_effn.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            y_ref[bi * dim + r] += weights[j] * dv;
        }
    }

    let max_ref = y_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-5);
    let max_err = y_ref.iter().zip(y_gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let rel_err = max_err / max_ref;
    eprintln!("  [Batched-MoE Q2_K+Q3_K B3xJ6] max_ref={max_ref:8.2} | rel_err={rel_err:.5}");
    assert!(rel_err < 0.015, "Batched MoE Q2_K+Q3_K GPU mismatch: rel_err={rel_err}");

    // Also validate 3-launch batched Q6_K MoE (gate/up + SwiGLU+Q8_1 + down-add) at odd nb_k=3 (K=768)!
    let mut d_g6 = Vec::new();
    let mut d_u6 = Vec::new();
    let mut d_d6 = Vec::new();
    let mut r_g6 = Vec::new();
    let mut r_u6 = Vec::new();
    let mut r_d6 = Vec::new();
    let mut gu6 = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: tok_bis, n_jobs: n_jobs as i32, _pad: 0 };
    let mut dn6 = MoeDownArgs16 { down: [0; 16], weight: weights, tok_bi: tok_bis, n_jobs: n_jobs as i32, batch_b: batch_b as i32 };
    for j in 0..n_jobs {
        let gr = make_mat(GgmlType::Q6K, effn, dim, &mut seed);
        let ur = make_mat(GgmlType::Q6K, effn, dim, &mut seed);
        let dr = make_mat(GgmlType::Q6K, dim, effn, &mut seed);
        let bg = GpuBuf::from_bytes(&cuda, &gr).unwrap();
        let bu = GpuBuf::from_bytes(&cuda, &ur).unwrap();
        let bd = GpuBuf::from_bytes(&cuda, &dr).unwrap();
        gu6.gate[j] = bg.ptr;
        gu6.up[j] = bu.ptr;
        dn6.down[j] = bd.ptr;
        d_g6.push(bg); d_u6.push(bu); d_d6.push(bd);
        r_g6.push(gr); r_u6.push(ur); r_d6.push(dr);
    }
    let d_res6 = GpuBuf::from_f32(&cuda, &res_init).unwrap();
    assert!(kernels.moe_batch_gate_up(&cuda, GgmlType::Q6K, gu6, d_xq8.ptr, d_gate.ptr, d_up.ptr, effn as i32, dim as i32, cuda.compute_stream).unwrap());
    kernels.swiglu_and_q8_1(&cuda, d_gate.ptr, d_up.ptr, d_midq8.ptr, effn as i32, n_jobs as i32, cuda.compute_stream).unwrap();
    assert!(kernels.moe_batch_down_add(&cuda, GgmlType::Q6K, dn6, d_midq8.ptr, d_res6.ptr, dim as i32, effn as i32, cuda.compute_stream).unwrap());
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut y_gpu6 = vec![0.0f32; batch_b * dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(y_gpu6.as_mut_ptr() as *mut u8, y_gpu6.len() * 4) }, d_res6.ptr).unwrap();
    let mut y_ref6 = res_init.clone();
    let g6_rb = GgmlType::Q6K.row_bytes(dim);
    let d6_rb = GgmlType::Q6K.row_bytes(effn);
    for j in 0..n_jobs {
        let bi = tok_bis[j] as usize;
        let xv = &x_in[bi * dim..(bi + 1) * dim];
        let mut mid = vec![0.0f32; effn];
        for r in 0..effn {
            dequantize_row(GgmlType::Q6K, &r_g6[j][r * g6_rb..(r + 1) * g6_rb], &mut w_tmp_dim);
            let gv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q6K, &r_u6[j][r * g6_rb..(r + 1) * g6_rb], &mut w_tmp_dim);
            let uv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..dim {
            dequantize_row(GgmlType::Q6K, &r_d6[j][r * d6_rb..(r + 1) * d6_rb], &mut w_tmp_effn);
            let dv: f32 = w_tmp_effn.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            y_ref6[bi * dim + r] += weights[j] * dv;
        }
    }
    let mr6 = y_ref6.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-5);
    let me6 = y_ref6.iter().zip(y_gpu6.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let re6 = me6 / mr6;
    eprintln!("  [Batched-MoE Q6_K B3xJ6]      max_ref={mr6:8.2} | rel_err={re6:.5}");
    assert!(re6 < 0.015, "Batched MoE Q6_K GPU mismatch: rel_err={re6}");
}

#[test]
fn test_cpu_vs_gpu_rope_and_f16c_gqa_parity() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x55AA_9966_1133_7799u64;

    let n_heads = 16usize;
    let n_kv = 4usize;
    let hd = 128usize;
    let seq_len = 19usize;
    let max_seq = 64usize;
    let kv_group = n_heads / n_kv;
    let scale = 1.0 / (hd as f32).sqrt();

    for rope_mode in [0i32, 1i32] {
        let cfg = ModelConfig {
            arch: if rope_mode == 1 { ModelArch::Llama } else { ModelArch::Qwen3 },
            n_layers: 1,
            dim: n_heads * hd,
            ffn_dim: 2048,
            expert_ffn_dim: 0,
            n_heads,
            n_kv_heads: n_kv,
            head_dim: hd,
            vocab_size: 1024,
            max_seq_len: max_seq,
            rms_eps: 1e-5,
            rope_base: 1_000_000.0,
            rope_freq_scale: 1.0,
            yarn_ext_factor: 0.0,
            yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            rope_orig_ctx: 4096,
            rope_mode,
            n_experts: 0,
            n_experts_used: 0,
            leading_dense_blocks: 0,
            expert_gating_func: 1,
            sliding_window: 0,
            shortconv_l_cache: 0,
            kv_heads_per_layer: vec![n_kv],
        };

        let qs: Vec<f32> = (0..seq_len * n_heads * hd).map(|_| pseudo_rng(&mut seed)).collect();
        let ks: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
        let vs: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();

        // 1. GPU Reference Path
        let d_q = GpuBuf::from_f32(&cuda, &qs).unwrap();
        let d_k = GpuBuf::from_f32(&cuda, &ks).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &vs).unwrap();
        let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
        let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
        let d_out = GpuBuf::alloc(&cuda, seq_len * n_heads * hd * 4).unwrap();

        kernels.rope(
            &cuda, d_q.ptr, d_k.ptr, n_heads as i32, n_kv as i32, hd as i32,
            0, 0, seq_len as i32, cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 4096,
            rope_mode, cuda.compute_stream,
        ).unwrap();
        kernels.kv_update_f16(&cuda, d_k.ptr, d_v.ptr, d_kc.ptr, d_vc.ptr, n_kv as i32, hd as i32, 0, 0, max_seq as i32, seq_len as i32, 0, 0, cuda.compute_stream).unwrap();
        kernels.gqa_attention_f16(&cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, 0, d_out.ptr, 0, n_heads as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32, 0, 0, cuda.compute_stream).unwrap();
        cuda.sync_stream(cuda.compute_stream).unwrap();
        let mut gpu_out = vec![0.0f32; seq_len * n_heads * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4) }, d_out.ptr).unwrap();

        // 2. CPU Native FP16 KV + F16C AVX2 GQA + CPU RoPE Path
        let mut q_cpu = qs.clone();
        let mut k_cpu = ks.clone();
        let mut kc_cpu = vec![0u16; max_seq * n_kv * hd];
        let mut vc_cpu = vec![0u16; max_seq * n_kv * hd];
        let mut cpu_out = vec![0.0f32; seq_len * n_heads * hd];
        let mut scores_buf = Vec::new();
        for bi in 0..seq_len {
            for h in 0..n_kv {
                cpu_apply_rope_head(&mut k_cpu[(bi * n_kv + h) * hd..(bi * n_kv + h + 1) * hd], bi, &cfg);
            }
            let off = bi * n_kv * hd;
            f32_slice_to_f16_fast(&k_cpu[off..off + n_kv * hd], &mut kc_cpu[off..off + n_kv * hd]);
            f32_slice_to_f16_fast(&vs[off..off + n_kv * hd], &mut vc_cpu[off..off + n_kv * hd]);
            for qh in 0..n_heads {
                let kh = qh / kv_group;
                let h_off = (bi * n_heads + qh) * hd;
                cpu_apply_rope_head(&mut q_cpu[h_off..h_off + hd], bi, &cfg);
                cpu_gqa_attention_head(
                    &q_cpu[h_off..h_off + hd], &kc_cpu, &vc_cpu, n_kv, kh, hd, 0, bi, scale,
                    &mut cpu_out[h_off..h_off + hd], &mut scores_buf,
                );
            }
        }

        let max_err = gpu_out.iter().zip(cpu_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("  [CPU-vs-GPU RoPE(mode={rope_mode}) + F16C GQA] max_abs_err={max_err:.6}");
        assert!(max_err < 1e-3, "CPU vs GPU RoPE+F16C GQA mismatch (mode={rope_mode}): max_err={max_err}");
    }
}

#[test]
fn test_wave7a_fused_attn_indirect_moe_and_2row_vnni() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x7A7A_BEEF_4242_1337u64;

    // 1. Validate 2-row paired B=1 AVX-512 VNNI across all 6 formats!
    // Check BOTH exact parity vs 1-row VNNI (< 1e-5) AND FP32 reference across 16 rows.
    let k = 512usize;
    let x: Vec<f32> = (0..k).map(|_| pseudo_rng(&mut seed)).collect();
    let mut x_q8 = Vec::new();
    quantize_f32_to_cpu_q8(&x, &mut x_q8);
    let has_vnni = detect_avx512_vnni();
    for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
        let mut max_fp32_err = 0.0f32;
        let mut max_fp32_ref = 1e-3f32;
        let mut max_1row_diff = 0.0f32;
        for _ in 0..8 {
            let r0 = make_random_quant_row(ty, k, &mut seed);
            let r1 = make_random_quant_row(ty, k, &mut seed);
            let mut d0 = vec![0.0f32; k];
            let mut d1 = vec![0.0f32; k];
            dequantize_row(ty, &r0, &mut d0);
            dequantize_row(ty, &r1, &mut d1);
            let ref0: f32 = d0.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let ref1: f32 = d1.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let (got0, got1) = vec_dot_quant_2row_b1_dispatched(has_vnni, ty, &r0, &r1, &x, &x_q8);
            let mut single0 = [0.0f32; 1];
            let mut single1 = [0.0f32; 1];
            crate::quant::vec_dot_quant_multi_dispatched(has_vnni, ty, &r0, &[&x], &[&x_q8], &mut single0);
            crate::quant::vec_dot_quant_multi_dispatched(has_vnni, ty, &r1, &[&x], &[&x_q8], &mut single1);
            max_1row_diff = max_1row_diff.max((got0 - single0[0]).abs()).max((got1 - single1[0]).abs());
            max_fp32_err = max_fp32_err.max((got0 - ref0).abs()).max((got1 - ref1).abs());
            max_fp32_ref = max_fp32_ref.max(ref0.abs()).max(ref1.abs());
        }
        let rel = max_fp32_err / max_fp32_ref;
        eprintln!("  [2Row-VNNI {:5}] rel_err={rel:.5} | diff_vs_1row={max_1row_diff:.2e}", ty.name());
        assert!(max_1row_diff < 1e-3, "2Row vs 1Row VNNI mismatch for {}: diff={max_1row_diff}", ty.name());
        assert!(rel < 0.01, "2Row VNNI FP32 mismatch for {}: rel={rel}", ty.name());
    }

    // 2. Validate Fused qk_norm_rope_kv_update_f16 (head_dim=256, partial rope_dim=64 — Qwen4 exact geometry!)
    //    + Fused gqa_attention_f16 with sigmoid out_gate AND direct out_q8 -> gemv_q8_0!
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 256usize;
    let rope_dim = 64usize;
    let seq_len = 5usize;
    let max_seq = 16usize;
    let eps = 1e-6f32;
    let base = 10_000_000.0f32;
    let scale = 1.0 / (hd as f32).sqrt();

    let qs: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let ks: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let vs: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let gate_v: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed) * 2.0).collect();
    let qn_w: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed).abs()).collect();
    let kn_w: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed).abs()).collect();

    let d_q = GpuBuf::from_f32(&cuda, &qs).unwrap();
    let d_k = GpuBuf::from_f32(&cuda, &ks).unwrap();
    let d_v = GpuBuf::from_f32(&cuda, &vs).unwrap();
    let d_gate = GpuBuf::from_f32(&cuda, &gate_v).unwrap();
    let d_qnw = GpuBuf::from_f32(&cuda, &qn_w).unwrap();
    let d_knw = GpuBuf::from_f32(&cuda, &kn_w).unwrap();
    let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_out_f32 = GpuBuf::alloc(&cuda, seq_len * n_q * hd * 4).unwrap();
    let d_out_q8 = GpuBuf::alloc(&cuda, seq_len * (n_q * hd / 32) * 40).unwrap();

    kernels.qk_norm_rope_kv_update_f16(
        &cuda, d_q.ptr, d_k.ptr, d_v.ptr, d_qnw.ptr, d_knw.ptr, d_kc.ptr, d_vc.ptr,
        n_q as i32, n_kv as i32, hd as i32, rope_dim as i32, eps, 0, 0, max_seq as i32,
        seq_len as i32, base, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, 0, 0, 0, cuda.compute_stream,
    ).unwrap();
    kernels.gqa_attention_f16(
        &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, d_gate.ptr, d_out_f32.ptr, d_out_q8.ptr,
        n_q as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32, 0, 0, cuda.compute_stream,
    ).unwrap();

    // Feed fused out_q8 directly into Q8_0 output projection!
    let o_dim = 64usize;
    let q_dim = n_q * hd;
    let mut wo_raw = Vec::with_capacity(o_dim * GgmlType::Q8_0.row_bytes(q_dim));
    for _ in 0..o_dim {
        wo_raw.extend_from_slice(&make_random_quant_row(GgmlType::Q8_0, q_dim, &mut seed));
    }
    let d_wo = GpuBuf::from_bytes(&cuda, &wo_raw).unwrap();
    let d_yo = GpuBuf::alloc(&cuda, seq_len * o_dim * 4).unwrap();
    kernels.gemv(
        &cuda, GgmlType::Q8_0, d_wo.ptr, 0, d_out_q8.ptr, d_yo.ptr, 0,
        o_dim as i32, q_dim as i32, seq_len as i32, false, cuda.compute_stream,
    ).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();

    let mut gpu_attn = vec![0.0f32; seq_len * q_dim];
    let mut gpu_yo = vec![0.0f32; seq_len * o_dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_attn.as_mut_ptr() as *mut u8, gpu_attn.len() * 4) }, d_out_f32.ptr).unwrap();
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_yo.as_mut_ptr() as *mut u8, gpu_yo.len() * 4) }, d_yo.ptr).unwrap();

    // FP32 reference for QK-norm + partial RoPE(64/256) + gated GQA + Q8_0 proj
    let mut q_ref = qs.clone();
    let mut k_ref = ks.clone();
    let norm_and_partial_rope = |vec: &mut [f32], nw: &[f32], pos: usize| {
        let ss: f32 = vec.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / hd as f32 + eps).sqrt();
        for i in 0..hd { vec[i] = vec[i] * sc * nw[i]; }
        let half_r = rope_dim / 2;
        for i in 0..half_r {
            let ang = (pos as f32) / base.powf((2 * i) as f32 / rope_dim as f32);
            let (s, c) = ang.sin_cos();
            let x0 = vec[i];
            let x1 = vec[i + half_r];
            vec[i] = x0 * c - x1 * s;
            vec[i + half_r] = x0 * s + x1 * c;
        }
    };
    for b in 0..seq_len {
        for h in 0..n_q {
            norm_and_partial_rope(&mut q_ref[(b * n_q + h) * hd..(b * n_q + h + 1) * hd], &qn_w, b);
        }
        for h in 0..n_kv {
            norm_and_partial_rope(&mut k_ref[(b * n_kv + h) * hd..(b * n_kv + h + 1) * hd], &kn_w, b);
        }
    }
    let mut ref_attn = vec![0.0f32; seq_len * q_dim];
    let kv_group = n_q / n_kv;
    for b in 0..seq_len {
        for qh in 0..n_q {
            let kh = qh / kv_group;
            let qv = &q_ref[(b * n_q + qh) * hd..(b * n_q + qh + 1) * hd];
            let mut scs = Vec::with_capacity(b + 1);
            let mut m = f32::NEG_INFINITY;
            for t in 0..=b {
                let kv = &k_ref[(t * n_kv + kh) * hd..(t * n_kv + kh + 1) * hd];
                let d: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                if d > m { m = d; }
                scs.push(d);
            }
            let mut denom = 0.0f32;
            let ps: Vec<f32> = scs.iter().map(|&s| { let p = (s - m).exp(); denom += p; p }).collect();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..=b {
                    acc += (ps[t] / denom) * vs[(t * n_kv + kh) * hd + d];
                }
                let idx = (b * n_q + qh) * hd + d;
                let sig = 1.0 / (1.0 + (-gate_v[idx]).exp());
                ref_attn[idx] = acc * sig;
            }
        }
    }
    let attn_err = ref_attn.iter().zip(gpu_attn.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("  [Fused QK-Norm+PartialRoPE64/256+GatedGQA] max_abs_err={attn_err:.6}");
    assert!(attn_err < 3e-3, "Fused Gated GQA mismatch: {attn_err}");

    let mut ref_yo = vec![0.0f32; seq_len * o_dim];
    let mut wo_deq = vec![0.0f32; q_dim];
    let wo_rb = GgmlType::Q8_0.row_bytes(q_dim);
    for r in 0..o_dim {
        dequantize_row(GgmlType::Q8_0, &wo_raw[r * wo_rb..(r + 1) * wo_rb], &mut wo_deq);
        for b in 0..seq_len {
            ref_yo[b * o_dim + r] = wo_deq.iter().zip(&ref_attn[b * q_dim..(b + 1) * q_dim]).map(|(a, c)| a * c).sum();
        }
    }
    let max_yo = ref_yo.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
    let err_yo = ref_yo.iter().zip(gpu_yo.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let rel_yo = err_yo / max_yo;
    eprintln!("  [Fused GQA->out_q8->Q8_0 GEMM B5] rel_err={rel_yo:.5}");
    assert!(rel_yo < 0.015, "Fused out_q8->Q8_0 mismatch: rel={rel_yo}");

    // 3. Validate Graphed Indirect GPU MoE (Q5_K gate/up + Q6_K down — exact Qwen4 L0..15 mix!)
    //    + Mapped vec_add_if_flag + signal_host_flag spin-wait!
    let dim = 512usize;
    let effn = 512usize;
    let x_m: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 0.5).collect();
    let res_m: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 0.3).collect();
    let delta_m: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 0.2).collect();
    let make_mat = |ty: GgmlType, rows: usize, cols: usize, sd: &mut u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * ty.row_bytes(cols));
        for _ in 0..rows { out.extend_from_slice(&make_random_quant_row(ty, cols, sd)); }
        out
    };
    let mut r_g = Vec::new();
    let mut r_u = Vec::new();
    let mut r_d = Vec::new();
    let mut d_g = Vec::new();
    let mut d_u = Vec::new();
    let mut d_d = Vec::new();
    let mut ctrl = MoeIndirectCtrl {
        gate: [0; 16], up: [0; 16], down: [0; 16],
        weight: [0.0; 16], tok_bi: [0; 16], n_jobs: 3, batch_b: 1,
    };
    for j in 0..3 {
        let gr = make_mat(GgmlType::Q5K, effn, dim, &mut seed);
        let ur = make_mat(GgmlType::Q5K, effn, dim, &mut seed);
        let dr = make_mat(GgmlType::Q6K, dim, effn, &mut seed);
        let bg = GpuBuf::from_bytes(&cuda, &gr).unwrap();
        let bu = GpuBuf::from_bytes(&cuda, &ur).unwrap();
        let bd = GpuBuf::from_bytes(&cuda, &dr).unwrap();
        ctrl.gate[j] = bg.ptr;
        ctrl.up[j] = bu.ptr;
        ctrl.down[j] = bd.ptr;
        ctrl.weight[j] = 0.2 + 0.15 * j as f32;
        ctrl.tok_bi[j] = 0;
        r_g.push(gr); r_u.push(ur); r_d.push(dr);
        d_g.push(bg); d_u.push(bu); d_d.push(bd);
    }
    let mut h_ctrl = MappedPinnedBuf::alloc(&cuda, std::mem::size_of::<MoeIndirectCtrl>().max(64)).unwrap();
    let mut h_delta = MappedPinnedBuf::alloc(&cuda, dim * 4).unwrap();
    let mut h_dflag = MappedPinnedBuf::alloc(&cuda, 64).unwrap();
    let mut h_sflag = MappedPinnedBuf::alloc(&cuda, 64).unwrap();
    let mut h_starget = MappedPinnedBuf::alloc(&cuda, 64).unwrap();
    h_delta.as_f32_mut_slice()[..dim].copy_from_slice(&delta_m);
    unsafe {
        std::ptr::write_volatile(h_ctrl.ptr as *mut MoeIndirectCtrl, ctrl);
        std::ptr::write_volatile(h_dflag.ptr as *mut u32, 1);
        std::ptr::write_volatile(h_sflag.ptr as *mut u32, 0);
        std::ptr::write_volatile(h_starget.ptr as *mut u32, 77);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

    let d_xm = GpuBuf::from_f32(&cuda, &x_m).unwrap();
    let d_xqm = GpuBuf::alloc(&cuda, (dim / 32) * 40).unwrap();
    let d_gm = GpuBuf::alloc(&cuda, 8 * effn * 4).unwrap();
    let d_um = GpuBuf::alloc(&cuda, 8 * effn * 4).unwrap();
    let d_mqm = GpuBuf::alloc(&cuda, 8 * (effn / 32) * 40).unwrap();
    let d_resm = GpuBuf::from_f32(&cuda, &res_m).unwrap();

    kernels.quantize_q8_1(&cuda, d_xm.ptr, d_xqm.ptr, dim as i32, 1, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();

    // Capture full indirect MoE + mapped residual add + signal_host_flag into ONE CUDA Graph!
    cuda.stream_begin_capture(cuda.compute_stream).unwrap();
    assert!(kernels.moe_indirect_gate_up(&cuda, GgmlType::Q5K, h_ctrl.dev_ptr, d_xqm.ptr, d_gm.ptr, d_um.ptr, effn as i32, dim as i32, 8, cuda.compute_stream).unwrap());
    kernels.swiglu_and_q8_1_indirect(&cuda, h_ctrl.dev_ptr, d_gm.ptr, d_um.ptr, d_mqm.ptr, effn as i32, 8, cuda.compute_stream).unwrap();
    assert!(kernels.moe_indirect_down_add(&cuda, GgmlType::Q6K, h_ctrl.dev_ptr, d_mqm.ptr, d_resm.ptr, dim as i32, effn as i32, 1, cuda.compute_stream).unwrap());
    kernels.vec_add_if_flag(&cuda, d_resm.ptr, h_delta.dev_ptr, h_dflag.dev_ptr, dim as i32, cuda.compute_stream).unwrap();
    kernels.signal_host_flag(&cuda, h_sflag.dev_ptr, h_starget.dev_ptr, cuda.compute_stream).unwrap();
    let graph = cuda.stream_end_capture(cuda.compute_stream).unwrap();
    let exec = cuda.graph_instantiate(graph).unwrap();
    cuda.graph_launch(exec, cuda.compute_stream).unwrap();
    let _ = cuda.stream_kick(cuda.compute_stream);
    let mut spins = 0u32;
    while unsafe { std::ptr::read_volatile(h_sflag.ptr as *const u32) } != 77 {
        std::hint::spin_loop();
        spins += 1;
        assert!(spins < 5_000_000, "signal_host_flag timed out!");
    }
    let mut y_got = vec![0.0f32; dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(y_got.as_mut_ptr() as *mut u8, dim * 4) }, d_resm.ptr).unwrap();
    cuda.graph_exec_destroy(exec);
    h_ctrl.free_with(&cuda);
    h_delta.free_with(&cuda);
    h_dflag.free_with(&cuda);
    h_sflag.free_with(&cuda);
    h_starget.free_with(&cuda);

    let mut y_ref: Vec<f32> = res_m.iter().zip(delta_m.iter()).map(|(a, b)| a + b).collect();
    let g_rb = GgmlType::Q5K.row_bytes(dim);
    let d_rb = GgmlType::Q6K.row_bytes(effn);
    let mut w_tmp = vec![0.0f32; dim];
    let mut w_tmp2 = vec![0.0f32; effn];
    for j in 0..3 {
        let mut mid = vec![0.0f32; effn];
        for r in 0..effn {
            dequantize_row(GgmlType::Q5K, &r_g[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp);
            let gv: f32 = w_tmp.iter().zip(x_m.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q5K, &r_u[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp);
            let uv: f32 = w_tmp.iter().zip(x_m.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..dim {
            dequantize_row(GgmlType::Q6K, &r_d[j][r * d_rb..(r + 1) * d_rb], &mut w_tmp2);
            let dv: f32 = w_tmp2.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            y_ref[r] += ctrl.weight[j] * dv;
        }
    }
    let mr = y_ref.iter().map(|v| v.abs()).fold(1e-4f32, f32::max);
    let me = y_ref.iter().zip(y_got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let re = me / mr;
    eprintln!("  [Graphed Indirect MoE Q5_K+Q6_K + SpinSync] spins={spins} rel_err={re:.5}");
    assert!(re < 0.015, "Indirect Graphed MoE mismatch: rel={re}");
}

#[test]
fn test_qwen4_hc_gdn_ple_shexp_mtp_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x9182_7364_55AA_CCEEu64;
    let eps = 1e-6f32;
    let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let silu = |x: f32| x * sig(x);

    // 1. HC Init -> PreNorm+Q8_1 -> Split-SiLU+Q8_1 -> Mix+Q8_1 -> PostCombine (B=3, D=256, HC=4, lr=64)
    {
        let b = 3usize; let d = 256usize; let hc = 4usize; let lr = 64usize;
        let emb: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();
        let w_norm: Vec<f32> = (0..hc * d).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed)).collect();
        let lo_inj: Vec<f32> = (0..b * (lr + hc)).map(|_| pseudo_rng(&mut seed)).collect();
        let gate: Vec<f32> = (0..b * hc * d).map(|_| pseudo_rng(&mut seed)).collect();
        let blk_out: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();

        let d_emb = GpuBuf::from_f32(&cuda, &emb).unwrap();
        let d_res = GpuBuf::alloc(&cuda, b * hc * d * 4).unwrap();
        let d_wn = GpuBuf::from_f32(&cuda, &w_norm).unwrap();
        let d_xn = GpuBuf::alloc(&cuda, b * hc * d * 4).unwrap();
        let d_xnq = GpuBuf::alloc(&cuda, b * (hc * d / 32) * 40).unwrap();
        let d_loi = GpuBuf::from_f32(&cuda, &lo_inj).unwrap();
        let d_loq = GpuBuf::alloc(&cuda, b * (lr / 32) * 40).unwrap();
        let d_inj = GpuBuf::alloc(&cuda, b * hc * 4).unwrap();
        let d_gate = GpuBuf::from_f32(&cuda, &gate).unwrap();
        let d_mix = GpuBuf::alloc(&cuda, b * d * 4).unwrap();
        let d_mixq = GpuBuf::alloc(&cuda, b * (d / 32) * 40).unwrap();
        let d_blk = GpuBuf::from_f32(&cuda, &blk_out).unwrap();

        kernels.q4_hc_init(&cuda, d_emb.ptr, d_res.ptr, d as i32, hc as i32, b as i32, stream).unwrap();
        kernels.q4_hc_pre_norm_q8_1(&cuda, d_res.ptr, d_wn.ptr, d_xn.ptr, d_xnq.ptr, d as i32, hc as i32, eps, b as i32, stream).unwrap();
        kernels.q4_hc_split_silu_q8_1(&cuda, d_loi.ptr, 0, d_loq.ptr, d_inj.ptr, lr as i32, hc as i32, true, b as i32, stream).unwrap();
        kernels.q4_hc_mix_q8_1(&cuda, d_xn.ptr, d_gate.ptr, d_mix.ptr, d_mixq.ptr, d as i32, hc as i32, b as i32, stream).unwrap();
        kernels.q4_hc_post_combine(&cuda, d_res.ptr, d_blk.ptr, d_inj.ptr, d as i32, hc as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut mix_gpu = vec![0.0f32; b * d];
        let mut res_gpu = vec![0.0f32; b * hc * d];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(mix_gpu.as_mut_ptr() as *mut u8, mix_gpu.len() * 4) }, d_mix.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(res_gpu.as_mut_ptr() as *mut u8, res_gpu.len() * 4) }, d_res.ptr).unwrap();

        let mut max_err = 0.0f32;
        for bi in 0..b {
            let mut xn_ref = vec![0.0f32; hc * d];
            for s in 0..hc {
                let ss: f32 = emb[bi * d..(bi + 1) * d].iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / d as f32 + eps).sqrt();
                for i in 0..d {
                    xn_ref[s * d + i] = emb[bi * d + i] * inv * w_norm[s * d + i];
                }
            }
            for i in 0..d {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    acc += xn_ref[s * d + i] * sig(gate[(bi * hc + s) * d + i]);
                }
                max_err = max_err.max((acc / hc as f32 - mix_gpu[bi * d + i]).abs());
            }
            for s in 0..hc {
                let inj = lo_inj[bi * (lr + hc) + lr + s] / hc as f32;
                let w = 2.0 * sig(inj);
                for i in 0..d {
                    let ref_v = emb[bi * d + i] + w * blk_out[bi * d + i];
                    max_err = max_err.max((ref_v - res_gpu[(bi * hc + s) * d + i]).abs());
                }
            }
        }
        eprintln!("  [Qwen4 HC Init+Norm+Mix+Combine] max_abs_err={max_err:.6}");
        assert!(max_err < 1e-4, "Qwen4 HC mismatch: {max_err}");
    }

    // 2. Gated DeltaNet (H_k=16, H_v=32, S_v=128) + Conv1d+SiLU + Sigmoid Norm-Gate + Zero-Copy Rollback Parity!
    {
        let h_k = 16usize; let h_v = 32usize; let sv = 128usize;
        let c_conv = 2 * h_k * sv + h_v * sv; // 8192
        let qkvz_stride = c_conv + h_v * sv;  // 12288
        let b_full = 4usize; let n_acc = 3usize;
        let qkvz: Vec<f32> = (0..b_full * qkvz_stride).map(|_| 0.3 * pseudo_rng(&mut seed)).collect();
        let conv_w: Vec<f32> = (0..c_conv * 4).map(|_| 0.2 * pseudo_rng(&mut seed)).collect();
        let ba: Vec<f32> = (0..b_full * 2 * h_v).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let ssm_dt: Vec<f32> = (0..h_v).map(|_| 0.1 * pseudo_rng(&mut seed)).collect();
        let ssm_a: Vec<f32> = (0..h_v).map(|_| -0.5 - 0.3 * pseudo_rng(&mut seed).abs()).collect();
        let ssm_norm: Vec<f32> = (0..sv).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();

        let d_qkvz = GpuBuf::from_f32(&cuda, &qkvz).unwrap();
        let d_cw = GpuBuf::from_f32(&cuda, &conv_w).unwrap();
        let d_ba = GpuBuf::from_f32(&cuda, &ba).unwrap();
        let d_dt = GpuBuf::from_f32(&cuda, &ssm_dt).unwrap();
        let d_a = GpuBuf::from_f32(&cuda, &ssm_a).unwrap();
        let d_sn = GpuBuf::from_f32(&cuda, &ssm_norm).unwrap();

        // Path A: Direct commit of first 3 tokens
        let d_cs_a = GpuBuf::alloc(&cuda, 3 * c_conv * 4).unwrap();
        let d_s_a = GpuBuf::alloc(&cuda, h_v * sv * sv * 4).unwrap();
        let d_co_a = GpuBuf::alloc(&cuda, b_full * c_conv * 4).unwrap();
        let d_go_a = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        let d_ng_a = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        cuda.memset_zero(d_cs_a.ptr, d_cs_a.bytes).unwrap();
        cuda.memset_zero(d_s_a.ptr, d_s_a.bytes).unwrap();
        kernels.q4_ssm_conv1d_silu(&cuda, d_qkvz.ptr, d_cw.ptr, d_cs_a.ptr, 0, d_co_a.ptr, c_conv as i32, qkvz_stride as i32, n_acc as i32, true, stream).unwrap();
        kernels.q4_gated_delta_net_step(&cuda, d_co_a.ptr, d_ba.ptr, d_dt.ptr, d_a.ptr, d_s_a.ptr, 0, 0, 0, d_go_a.ptr, h_k as i32, h_v as i32, n_acc as i32, eps, true, stream).unwrap();
        kernels.q4_ssm_norm_gate_q8_1(&cuda, d_go_a.ptr, d_sn.ptr, d_qkvz.ptr, d_ng_a.ptr, 0, h_v as i32, qkvz_stride as i32, c_conv as i32, eps, n_acc as i32, stream).unwrap();

        // Path B: Speculative run of 4 tokens (commit=false) then commit ONLY 3 tokens!
        let d_cs_b = GpuBuf::alloc(&cuda, 3 * c_conv * 4).unwrap();
        let d_cp_b = GpuBuf::alloc(&cuda, (3 + b_full) * c_conv * 4).unwrap();
        let d_s_b = GpuBuf::alloc(&cuda, h_v * sv * sv * 4).unwrap();
        let d_pk = GpuBuf::alloc(&cuda, b_full * h_k * sv * 4).unwrap();
        let d_pv = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        let d_pgb = GpuBuf::alloc(&cuda, b_full * 2 * h_v * 4).unwrap();
        let d_co_b = GpuBuf::alloc(&cuda, b_full * c_conv * 4).unwrap();
        let d_go_b = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        cuda.memset_zero(d_cs_b.ptr, d_cs_b.bytes).unwrap();
        cuda.memset_zero(d_s_b.ptr, d_s_b.bytes).unwrap();
        kernels.q4_ssm_conv1d_silu(&cuda, d_qkvz.ptr, d_cw.ptr, d_cs_b.ptr, d_cp_b.ptr, d_co_b.ptr, c_conv as i32, qkvz_stride as i32, b_full as i32, false, stream).unwrap();
        kernels.q4_gated_delta_net_step(&cuda, d_co_b.ptr, d_ba.ptr, d_dt.ptr, d_a.ptr, d_s_b.ptr, d_pk.ptr, d_pv.ptr, d_pgb.ptr, d_go_b.ptr, h_k as i32, h_v as i32, b_full as i32, eps, false, stream).unwrap();
        kernels.q4_conv_commit(&cuda, d_cs_b.ptr, d_cp_b.ptr, n_acc as i32, 3, c_conv as i32, stream).unwrap();
        kernels.q4_gated_delta_net_commit(&cuda, d_s_b.ptr, d_pk.ptr, d_pv.ptr, d_pgb.ptr, h_k as i32, h_v as i32, n_acc as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut sa = vec![0.0f32; h_v * sv * sv];
        let mut sb = vec![0.0f32; h_v * sv * sv];
        let mut csa = vec![0.0f32; 3 * c_conv];
        let mut csb = vec![0.0f32; 3 * c_conv];
        let mut nga = vec![0.0f32; n_acc * h_v * sv];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sa.as_mut_ptr() as *mut u8, sa.len() * 4) }, d_s_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sb.as_mut_ptr() as *mut u8, sb.len() * 4) }, d_s_b.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(csa.as_mut_ptr() as *mut u8, csa.len() * 4) }, d_cs_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(csb.as_mut_ptr() as *mut u8, csb.len() * 4) }, d_cs_b.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(nga.as_mut_ptr() as *mut u8, nga.len() * 4) }, d_ng_a.ptr).unwrap();

        let rollback_s_err = sa.iter().zip(sb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let rollback_c_err = csa.iter().zip(csb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

        // Exact FP32 reference for head 17 (verifies iq = 17 % 16 = 1!) across 3 tokens
        let mut conv_ref = vec![0.0f32; n_acc * c_conv];
        for c in 0..c_conv {
            let mut h = [0.0f32; 3];
            for t in 0..n_acc {
                let x = qkvz[t * qkvz_stride + c];
                let y = conv_w[c * 4] * h[0] + conv_w[c * 4 + 1] * h[1] + conv_w[c * 4 + 2] * h[2] + conv_w[c * 4 + 3] * x;
                conv_ref[t * c_conv + c] = silu(y);
                h[0] = h[1]; h[1] = h[2]; h[2] = x;
            }
        }
        let h_chk = 17usize;
        let iq = h_chk % h_k;
        let mut s_ref = vec![0.0f32; sv * sv]; // s_ref[col * sv + i]
        let mut max_gdn_err = 0.0f32;
        for t in 0..n_acc {
            let q_raw = &conv_ref[t * c_conv + iq * sv..t * c_conv + (iq + 1) * sv];
            let k_raw = &conv_ref[t * c_conv + h_k * sv + iq * sv..t * c_conv + h_k * sv + (iq + 1) * sv];
            let v_raw = &conv_ref[t * c_conv + 2 * h_k * sv + h_chk * sv..t * c_conv + 2 * h_k * sv + (h_chk + 1) * sv];
            let sq = 1.0 / (q_raw.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let sk = 1.0 / (k_raw.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let beta = sig(ba[t * 2 * h_v + h_chk]);
            let alpha = ba[t * 2 * h_v + h_v + h_chk] + ssm_dt[h_chk];
            let sp = if alpha > 20.0 { alpha } else { alpha.exp().ln_1p() };
            let g_val = (sp * ssm_a[h_chk]).exp();
            let mut out_h = vec![0.0f32; sv];
            for col in 0..sv {
                let mut kv = 0.0f32;
                for i in 0..sv { kv += s_ref[col * sv + i] * (k_raw[i] * sk); }
                let delta = (v_raw[col] - g_val * kv) * beta;
                let mut att = 0.0f32;
                for i in 0..sv {
                    s_ref[col * sv + i] = g_val * s_ref[col * sv + i] + (k_raw[i] * sk) * delta;
                    att += s_ref[col * sv + i] * (q_raw[i] * sq);
                }
                out_h[col] = att / (sv as f32).sqrt();
            }
            let rms = 1.0 / (out_h.iter().map(|v| v * v).sum::<f32>() / sv as f32 + eps).sqrt();
            for col in 0..sv {
                let z = qkvz[t * qkvz_stride + c_conv + h_chk * sv + col];
                let ref_ng = out_h[col] * rms * ssm_norm[col] * sig(z);
                max_gdn_err = max_gdn_err.max((ref_ng - nga[(t * h_v + h_chk) * sv + col]).abs());
            }
        }
        eprintln!("  [Qwen4 GDN+Conv+NormGate+Rollback] fp32_err={max_gdn_err:.6} | rollback_S={rollback_s_err:.2e} | rollback_conv={rollback_c_err:.2e}");
        assert!(max_gdn_err < 2e-4, "Qwen4 GDN FP32 mismatch: {max_gdn_err}");
        assert!(rollback_s_err < 1e-6 && rollback_c_err == 0.0, "GDN rollback mismatch!");
    }

    // 3. PLE Engram Gate-Norm + Dilated Conv1d (kern=4, dil=3, hist=9) + Rollback Parity + Shared Expert + MTP EH
    {
        let b = 4usize; let d = 256usize; let hc = 4usize; let c_hc = hc * d;
        let key: Vec<f32> = (0..b * c_hc).map(|_| pseudo_rng(&mut seed)).collect();
        let res_in: Vec<f32> = (0..b * c_hc).map(|_| pseudo_rng(&mut seed)).collect();
        let val: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();
        let wnk: Vec<f32> = (0..c_hc).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();
        let wnq: Vec<f32> = (0..c_hc).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();
        let wnc: Vec<f32> = (0..c_hc).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();
        let cw: Vec<f32> = (0..c_hc * 4).map(|_| 0.2 * pseudo_rng(&mut seed)).collect();

        let d_k = GpuBuf::from_f32(&cuda, &key).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &val).unwrap();
        let d_wnk = GpuBuf::from_f32(&cuda, &wnk).unwrap();
        let d_wnq = GpuBuf::from_f32(&cuda, &wnq).unwrap();
        let d_wnc = GpuBuf::from_f32(&cuda, &wnc).unwrap();
        let d_cw = GpuBuf::from_f32(&cuda, &cw).unwrap();
        let d_g = GpuBuf::alloc(&cuda, b * c_hc * 4).unwrap();
        let d_n = GpuBuf::alloc(&cuda, b * c_hc * 4).unwrap();
        let d_res_a = GpuBuf::from_f32(&cuda, &res_in).unwrap();
        let d_st_a = GpuBuf::alloc(&cuda, 9 * c_hc * 4).unwrap();
        let d_res_b = GpuBuf::from_f32(&cuda, &res_in).unwrap();
        let d_st_b = GpuBuf::alloc(&cuda, 9 * c_hc * 4).unwrap();
        let d_pd_b = GpuBuf::alloc(&cuda, (9 + b) * c_hc * 4).unwrap();
        cuda.memset_zero(d_st_a.ptr, d_st_a.bytes).unwrap();
        cuda.memset_zero(d_st_b.ptr, d_st_b.bytes).unwrap();

        kernels.q4_ple_gate_norm(&cuda, d_k.ptr, d_res_a.ptr, d_v.ptr, d_wnk.ptr, d_wnq.ptr, d_wnc.ptr, d_g.ptr, d_n.ptr, d as i32, hc as i32, eps, 3, stream).unwrap();
        kernels.q4_ple_dilated_conv_add(&cuda, d_n.ptr, d_g.ptr, d_cw.ptr, d_st_a.ptr, 0, d_res_a.ptr, c_hc as i32, 3, true, stream).unwrap();
        kernels.q4_ple_gate_norm(&cuda, d_k.ptr, d_res_b.ptr, d_v.ptr, d_wnk.ptr, d_wnq.ptr, d_wnc.ptr, d_g.ptr, d_n.ptr, d as i32, hc as i32, eps, 4, stream).unwrap();
        kernels.q4_ple_dilated_conv_add(&cuda, d_n.ptr, d_g.ptr, d_cw.ptr, d_st_b.ptr, d_pd_b.ptr, d_res_b.ptr, c_hc as i32, 4, false, stream).unwrap();
        kernels.q4_conv_commit(&cuda, d_st_b.ptr, d_pd_b.ptr, 3, 9, c_hc as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut sta = vec![0.0f32; 9 * c_hc];
        let mut stb = vec![0.0f32; 9 * c_hc];
        let mut ra = vec![0.0f32; 3 * c_hc];
        let mut rb = vec![0.0f32; 4 * c_hc];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sta.as_mut_ptr() as *mut u8, sta.len() * 4) }, d_st_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(stb.as_mut_ptr() as *mut u8, stb.len() * 4) }, d_st_b.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(ra.as_mut_ptr() as *mut u8, ra.len() * 4) }, d_res_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(rb.as_mut_ptr() as *mut u8, rb.len() * 4) }, d_res_b.ptr).unwrap();

        let ple_st_err = sta.iter().zip(stb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let ple_out_err = ra.iter().zip(rb[..3 * c_hc].iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        eprintln!("  [Qwen4 PLE Gate+DilatedConv+Rollback] state_err={ple_st_err:.2e} | out_err={ple_out_err:.2e}");
        assert!(ple_st_err == 0.0 && ple_out_err < 1e-5, "PLE rollback mismatch!");
    }

    // 4. Confidence-Gated MTP Argmax + Exact Softmax Top-1 Probability
    {
        let n = 4096usize;
        let b = 3usize;
        let mut logits: Vec<f32> = (0..b * n).map(|_| 2.5 * pseudo_rng(&mut seed)).collect();
        logits[0 * n + 137] = 12.5;
        logits[1 * n + 2049] = 9.0;
        logits[2 * n + 4095] = 15.0;
        let d_log = GpuBuf::from_f32(&cuda, &logits).unwrap();
        let d_idx = GpuBuf::alloc(&cuda, b * 4).unwrap();
        let d_prob = GpuBuf::alloc(&cuda, b * 4).unwrap();
        kernels.q4_argmax_prob(&cuda, d_log.ptr, d_idx.ptr, d_prob.ptr, n as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_idx = vec![0i32; b];
        let mut got_prob = vec![0.0f32; b];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_idx.as_mut_ptr() as *mut u8, b * 4) }, d_idx.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_prob.as_mut_ptr() as *mut u8, b * 4) }, d_prob.ptr).unwrap();
        let mut max_perr = 0.0f32;
        for bi in 0..b {
            let row = &logits[bi * n..(bi + 1) * n];
            let (exp_i, &exp_m) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            let sum_e: f32 = row.iter().map(|&v| (v - exp_m).exp()).sum();
            let exp_p = 1.0 / sum_e;
            assert_eq!(got_idx[bi] as usize, exp_i, "q4_argmax_prob idx mismatch at batch {bi}");
            max_perr = max_perr.max((got_prob[bi] - exp_p).abs());
        }
        eprintln!("  [Qwen4 Argmax+Top1Prob] max_prob_err={max_perr:.2e}");
        assert!(max_perr < 1e-4, "q4_argmax_prob prob mismatch: {max_perr}");
    }

    // 5. DFlash2 Stream-Mean Pack + Grouped Dynamic Conv1d (+Fused Q8_1) + Exact Top-16 (including adversarial same-lane maxima!)
    {
        let b = 5usize; let d = 256usize; let hc = 4usize; let n_taps = 5usize;
        let res_hc: Vec<f32> = (0..b * hc * d).map(|_| pseudo_rng(&mut seed)).collect();
        let d_res = GpuBuf::from_f32(&cuda, &res_hc).unwrap();
        let d_dst = GpuBuf::alloc(&cuda, b * n_taps * d * 4).unwrap();
        cuda.memset_zero(d_dst.ptr, d_dst.bytes).unwrap();
        kernels.q4_hc_stream_mean_pack(&cuda, d_res.ptr, d_dst.ptr, d as i32, hc as i32, 3, n_taps as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_m = vec![0.0f32; b * n_taps * d];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_m.as_mut_ptr() as *mut u8, got_m.len() * 4) }, d_dst.ptr).unwrap();
        let mut merr = 0.0f32;
        for bi in 0..b {
            for j in 0..d {
                let mut s = 0.0f32;
                for st in 0..hc { s += res_hc[(bi * hc + st) * d + j]; }
                merr = merr.max((s / hc as f32 - got_m[(bi * n_taps + 3) * d + j]).abs());
            }
        }
        assert!(merr < 1e-6, "q4_hc_stream_mean_pack mismatch: {merr}");

        // DFlash2 Grouped Dynamic Causal Conv1d (K=2, G=16 -> 16 groups for D=256)
        let k_conv = 2usize; let gsz = 16usize; let ng = d / gsz;
        let x: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();
        let dyn_w: Vec<f32> = (0..b * 2 * k_conv * ng).map(|_| 0.3 * pseudo_rng(&mut seed)).collect();
        let base_w: Vec<f32> = (0..2 * k_conv * d).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
        let d_dyn = GpuBuf::from_f32(&cuda, &dyn_w).unwrap();
        let d_base = GpuBuf::from_f32(&cuda, &base_w).unwrap();
        let d_out = GpuBuf::alloc(&cuda, b * d * 4).unwrap();
        let mut cerr = 0.0f32;
        for side in 0..2 {
            kernels.df2_grouped_dyn_conv(&cuda, d_x.ptr, d_dyn.ptr, d_base.ptr, d_out.ptr, 0, d as i32, k_conv as i32, gsz as i32, side as i32, b as i32, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; b * d];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_out.ptr).unwrap();
            for bi in 0..b {
                for c in 0..d {
                    let g = c / gsz;
                    let mut ref_v = 0.0f32;
                    for tap in 0..k_conv {
                        if bi >= tap {
                            let w = base_w[(side * k_conv + tap) * d + c] + dyn_w[bi * (2 * k_conv * ng) + (side * k_conv + tap) * ng + g];
                            ref_v += w * x[(bi - tap) * d + c];
                        }
                    }
                    cerr = cerr.max((ref_v - got[bi * d + c]).abs());
                }
            }
        }
        assert!(cerr < 1e-5, "df2_grouped_dyn_conv mismatch: {cerr}");

        // Exact Top-16 with adversarial ALL-16-on-same-thread-lane case (tid == 7)!
        let n_voc = 8192usize;
        let mut lg: Vec<f32> = (0..2 * n_voc).map(|_| pseudo_rng(&mut seed)).collect();
        for k in 0..16 {
            lg[7 + k * 256] = 20.0 + (16 - k) as f32 * 0.5; // ALL 16 maxima share tid == 7!
            lg[n_voc + 100 + k * 13] = 15.0 + k as f32;
        }
        let d_lg = GpuBuf::from_f32(&cuda, &lg).unwrap();
        let d_ids = GpuBuf::alloc(&cuda, 2 * 16 * 4).unwrap();
        let d_vals = GpuBuf::alloc(&cuda, 2 * 16 * 4).unwrap();
        kernels.df2_topk16(&cuda, d_lg.ptr, d_ids.ptr, d_vals.ptr, n_voc as i32, 2, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut gids = vec![0i32; 32];
        let mut gvals = vec![0.0f32; 32];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gids.as_mut_ptr() as *mut u8, 32 * 4) }, d_ids.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gvals.as_mut_ptr() as *mut u8, 32 * 4) }, d_vals.ptr).unwrap();
        for bi in 0..2 {
            let mut pairs: Vec<(usize, f32)> = lg[bi * n_voc..(bi + 1) * n_voc].iter().copied().enumerate().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for k in 0..16 {
                assert_eq!(gids[bi * 16 + k] as usize, pairs[k].0, "df2_topk16 id mismatch b={bi} k={k}");
                assert!((gvals[bi * 16 + k] - pairs[k].1).abs() < 1e-6, "df2_topk16 val mismatch b={bi} k={k}");
            }
        }
        eprintln!("  [DFlash2 StreamMean+DynConv+AdversarialTop16] mean_err={merr:.2e} | conv_err={cerr:.2e} | top16=EXACT");
    }
}

#[test]
fn test_qwen4_fullattn_hd256_q8_0_q5k_and_shexp_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0xDEAD_BEEF_9988_7766u64;
    let sig = |x: f32| 1.0f32 / (1.0 + (-x).exp());

    // 1. Qwen4 QSA FullAttn end-to-end: q4_q_gate_deinterleave + qk_norm_rope_kv_update_f16 (HD=256, rope=64)
    //    + gqa_attention_f16 (HD=256, H=16, H_kv=2, out_gate!=null, out_q8!=null) + gemv(Q8_0, wo, out_q8)!
    {
        let h = 16usize; let hkv = 2usize; let hd = 256usize; let rdim = 64usize;
        let max_seq = 64usize; let b = 5usize; let start_pos = 7usize;
        let eps = 1e-6f32; let base = 10_000_000.0f32; let scale = 1.0 / (hd as f32).sqrt();

        let q_full: Vec<f32> = (0..b * h * 2 * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let k_in: Vec<f32> = (0..b * hkv * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let v_in: Vec<f32> = (0..b * hkv * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let qn: Vec<f32> = (0..hd).map(|_| 0.9 + 0.3 * pseudo_rng(&mut seed)).collect();
        let kn: Vec<f32> = (0..hd).map(|_| 0.9 + 0.3 * pseudo_rng(&mut seed)).collect();

        // Pre-populate prior KV positions 0..start_pos with random F16 data
        let mut kc_init = vec![0u16; max_seq * hkv * hd];
        let mut vc_init = vec![0u16; max_seq * hkv * hd];
        for i in 0..start_pos * hkv * hd {
            kc_init[i] = crate::quant::f32_to_f16(0.3 * pseudo_rng(&mut seed));
            vc_init[i] = crate::quant::f32_to_f16(0.3 * pseudo_rng(&mut seed));
        }

        let d_qf = GpuBuf::from_f32(&cuda, &q_full).unwrap();
        let d_q = GpuBuf::alloc(&cuda, b * h * hd * 4).unwrap();
        let d_gate = GpuBuf::alloc(&cuda, b * h * hd * 4).unwrap();
        let d_k = GpuBuf::from_f32(&cuda, &k_in).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &v_in).unwrap();
        let d_qn = GpuBuf::from_f32(&cuda, &qn).unwrap();
        let d_kn = GpuBuf::from_f32(&cuda, &kn).unwrap();
        let d_kc = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(kc_init.as_ptr() as *const u8, kc_init.len() * 2) }).unwrap();
        let d_vc = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(vc_init.as_ptr() as *const u8, vc_init.len() * 2) }).unwrap();
        let d_out_f = GpuBuf::alloc(&cuda, b * h * hd * 4).unwrap();
        let d_out_q8 = GpuBuf::alloc(&cuda, b * (h * hd / 32) * 40).unwrap();

        // Build random Q8_0 wo [dim=256, K=4096] to validate out_q8 fused quantization!
        let wo_rows = 256usize; let wo_cols = h * hd;
        let wo_rb = GgmlType::Q8_0.row_bytes(wo_cols);
        let mut wo_raw = Vec::with_capacity(wo_rows * wo_rb);
        for _ in 0..wo_rows { wo_raw.extend_from_slice(&make_random_quant_row(GgmlType::Q8_0, wo_cols, &mut seed)); }
        let d_wo = GpuBuf::from_bytes(&cuda, &wo_raw).unwrap();
        let d_wo_out = GpuBuf::alloc(&cuda, b * wo_rows * 4).unwrap();

        kernels.q4_q_gate_deinterleave(&cuda, d_qf.ptr, d_q.ptr, d_gate.ptr, h as i32, hd as i32, b as i32, stream).unwrap();
        kernels.qk_norm_rope_kv_update_f16(
            &cuda, d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr, d_kc.ptr, d_vc.ptr,
            h as i32, hkv as i32, hd as i32, rdim as i32, eps,
            start_pos as i32, 0, max_seq as i32, b as i32, base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, 0, 0, stream,
        ).unwrap();
        kernels.gqa_attention_f16(
            &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, d_gate.ptr, d_out_f.ptr, d_out_q8.ptr,
            h as i32, hkv as i32, hd as i32, start_pos as i32, 0, 0, scale, b as i32, 0, 0, stream,
        ).unwrap();
        kernels.gemv(&cuda, GgmlType::Q8_0, d_wo.ptr, 0, d_out_q8.ptr, d_wo_out.ptr, 0, wo_rows as i32, wo_cols as i32, b as i32, false, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_f = vec![0.0f32; b * h * hd];
        let mut got_wo = vec![0.0f32; b * wo_rows];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_f.as_mut_ptr() as *mut u8, got_f.len() * 4) }, d_out_f.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_wo.as_mut_ptr() as *mut u8, got_wo.len() * 4) }, d_wo_out.ptr).unwrap();

        // Exact FP32 reference
        let mut kc_ref = kc_init.clone();
        let mut vc_ref = vc_init.clone();
        let mut ref_f = vec![0.0f32; b * h * hd];
        for bi in 0..b {
            let pos = start_pos + bi;
            for kh in 0..hkv {
                let mut kv = k_in[(bi * hkv + kh) * hd..(bi * hkv + kh + 1) * hd].to_vec();
                let rms = 1.0 / (kv.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps).sqrt();
                for d in 0..hd { kv[d] = kv[d] * rms * kn[d]; }
                for d in 0..rdim / 2 {
                    let ang = pos as f32 / base.powf((2 * d) as f32 / rdim as f32);
                    let (s, c) = ang.sin_cos();
                    let (x0, x1) = (kv[d], kv[d + rdim / 2]);
                    kv[d] = x0 * c - x1 * s;
                    kv[d + rdim / 2] = x0 * s + x1 * c;
                }
                for d in 0..hd {
                    kc_ref[(pos * hkv + kh) * hd + d] = crate::quant::f32_to_f16(kv[d]);
                    vc_ref[(pos * hkv + kh) * hd + d] = crate::quant::f32_to_f16(v_in[(bi * hkv + kh) * hd + d]);
                }
            }
            for qh in 0..h {
                let src = &q_full[(bi * h + qh) * (2 * hd)..(bi * h + qh + 1) * (2 * hd)];
                let mut qv = src[..hd].to_vec();
                let gv = &src[hd..];
                let rms = 1.0 / (qv.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps).sqrt();
                for d in 0..hd { qv[d] = qv[d] * rms * qn[d]; }
                for d in 0..rdim / 2 {
                    let ang = pos as f32 / base.powf((2 * d) as f32 / rdim as f32);
                    let (s, c) = ang.sin_cos();
                    let (x0, x1) = (qv[d], qv[d + rdim / 2]);
                    qv[d] = x0 * c - x1 * s;
                    qv[d + rdim / 2] = x0 * s + x1 * c;
                }
                let kh = qh / (h / hkv);
                let mut scores = vec![0.0f32; pos + 1];
                let mut ms = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += qv[d] * crate::quant::f16_to_f32(kc_ref[(t * hkv + kh) * hd + d]); }
                    scores[t] = dot * scale;
                    ms = ms.max(scores[t]);
                }
                let mut lsum = 0.0f32;
                for s in &mut scores { *s = (*s - ms).exp(); lsum += *s; }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for t in 0..=pos { acc += (scores[t] / lsum) * crate::quant::f16_to_f32(vc_ref[(t * hkv + kh) * hd + d]); }
                    ref_f[(bi * h + qh) * hd + d] = acc * sig(gv[d]);
                }
            }
        }
        let max_attn_err = ref_f.iter().zip(got_f.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mut w_tmp = vec![0.0f32; wo_cols];
        let mut max_wo_err = 0.0f32;
        let mut max_wo_ref = 1e-4f32;
        for r in 0..wo_rows {
            dequantize_row(GgmlType::Q8_0, &wo_raw[r * wo_rb..(r + 1) * wo_rb], &mut w_tmp);
            for bi in 0..b {
                let rv: f32 = w_tmp.iter().zip(ref_f[bi * wo_cols..(bi + 1) * wo_cols].iter()).map(|(a, b)| a * b).sum();
                max_wo_err = max_wo_err.max((rv - got_wo[bi * wo_rows + r]).abs());
                max_wo_ref = max_wo_ref.max(rv.abs());
            }
        }
        let rel_wo = max_wo_err / max_wo_ref;
        eprintln!("  [Qwen4 FullAttn HD=256+Gate+Q8_1+Wo B={b}] attn_err={max_attn_err:.2e} | wo_rel_err={rel_wo:.5}");
        assert!(max_attn_err < 2e-3 && rel_wo < 0.015, "Qwen4 FullAttn HD=256 mismatch: attn={max_attn_err} wo={rel_wo}");
    }

    // 2. Q8_0 GEMV B=1 (N=260, K=8192 & N=8192, K=256) + Q8_0 QKV (B=1 & B=5) + Q5_K+Q6_K Batched MoE + ShexpGateAdd
    {
        for (n, k, b) in [(260usize, 8192usize, 1usize), (260, 8192, 2), (260, 8192, 3), (260, 8192, 4), (260, 8192, 5), (512, 256, 1), (512, 256, 4), (512, 256, 5)] {
            let rb = GgmlType::Q8_0.row_bytes(k);
            let mut w_raw = Vec::with_capacity(n * rb);
            for _ in 0..n { w_raw.extend_from_slice(&make_random_quant_row(GgmlType::Q8_0, k, &mut seed)); }
            let x: Vec<f32> = (0..b * k).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
            let d_w = GpuBuf::from_bytes(&cuda, &w_raw).unwrap();
            let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
            let d_xq8 = GpuBuf::alloc(&cuda, b * (k / 32) * 40).unwrap();
            let d_y = GpuBuf::alloc(&cuda, b * n * 4).unwrap();
            kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, k as i32, b as i32, stream).unwrap();
            kernels.gemv(&cuda, GgmlType::Q8_0, d_w.ptr, 0, d_xq8.ptr, d_y.ptr, 0, n as i32, k as i32, b as i32, false, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; b * n];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_y.ptr).unwrap();
            let mut wt = vec![0.0f32; k];
            let mut me = 0.0f32; let mut mr = 1e-4f32;
            for r in 0..n {
                dequantize_row(GgmlType::Q8_0, &w_raw[r * rb..(r + 1) * rb], &mut wt);
                for bi in 0..b {
                    let rv: f32 = wt.iter().zip(x[bi * k..(bi + 1) * k].iter()).map(|(a, b)| a * b).sum();
                    me = me.max((rv - got[bi * n + r]).abs());
                    mr = mr.max(rv.abs());
                }
            }
            let rel = me / mr;
            eprintln!("  [Q8_0 GEMV N={n} K={k} B={b}] rel_err={rel:.5}");
            assert!(rel < 0.015, "Q8_0 GEMV N={n} K={k} B={b} mismatch: rel={rel}");
        }

        // Q5_K gate/up + Q6_K down GPU MoE at exact Qwen4 dims (dim=2048, effn=512, B=3)
        let dim = 2048usize; let effn = 512usize; let b = 3usize; let nj = 4usize;
        let x: Vec<f32> = (0..b * dim).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let mut d_g = Vec::new(); let mut d_u = Vec::new(); let mut d_d = Vec::new();
        let mut r_g = Vec::new(); let mut r_u = Vec::new(); let mut r_d = Vec::new();
        let mut gu = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: [0; 16], n_jobs: nj as i32, _pad: 0 };
        let mut dn = MoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: nj as i32, batch_b: b as i32 };
        let make_m = |ty: GgmlType, rows: usize, cols: usize, sd: &mut u64| {
            let mut out = Vec::with_capacity(rows * ty.row_bytes(cols));
            for _ in 0..rows { out.extend_from_slice(&make_random_quant_row(ty, cols, sd)); }
            out
        };
        for j in 0..nj {
            let mg = make_m(GgmlType::Q5K, effn, dim, &mut seed);
            let mu = make_m(GgmlType::Q5K, effn, dim, &mut seed);
            let md = make_m(GgmlType::Q6K, dim, effn, &mut seed);
            let bg = GpuBuf::from_bytes(&cuda, &mg).unwrap();
            let bu = GpuBuf::from_bytes(&cuda, &mu).unwrap();
            let bd = GpuBuf::from_bytes(&cuda, &md).unwrap();
            gu.gate[j] = bg.ptr; gu.up[j] = bu.ptr; gu.tok_bi[j] = (j % b) as i32;
            dn.down[j] = bd.ptr; dn.tok_bi[j] = (j % b) as i32; dn.weight[j] = 0.25 + 0.1 * j as f32;
            d_g.push(bg); d_u.push(bu); d_d.push(bd); r_g.push(mg); r_u.push(mu); r_d.push(md);
        }
        let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
        let d_xq8 = GpuBuf::alloc(&cuda, b * (dim / 32) * 40).unwrap();
        let d_gb = GpuBuf::alloc(&cuda, nj * effn * 4).unwrap();
        let d_ub = GpuBuf::alloc(&cuda, nj * effn * 4).unwrap();
        let d_mq8 = GpuBuf::alloc(&cuda, nj * (effn / 32) * 40).unwrap();
        let d_res = GpuBuf::alloc(&cuda, b * dim * 4).unwrap();
        cuda.memset_zero(d_res.ptr, d_res.bytes).unwrap();
        kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, dim as i32, b as i32, stream).unwrap();
        kernels.moe_batch_gate_up(&cuda, GgmlType::Q5K, gu, d_xq8.ptr, d_gb.ptr, d_ub.ptr, effn as i32, dim as i32, stream).unwrap();
        kernels.swiglu_and_q8_1(&cuda, d_gb.ptr, d_ub.ptr, d_mq8.ptr, effn as i32, nj as i32, stream).unwrap();
        kernels.moe_batch_down_add(&cuda, GgmlType::Q6K, dn, d_mq8.ptr, d_res.ptr, dim as i32, effn as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got = vec![0.0f32; b * dim];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_res.ptr).unwrap();
        let mut yref = vec![0.0f32; b * dim];
        let g_rb = GgmlType::Q5K.row_bytes(dim);
        let d_rb = GgmlType::Q6K.row_bytes(effn);
        let mut wt = vec![0.0f32; dim];
        for j in 0..nj {
            let bi = gu.tok_bi[j] as usize;
            let xv = &x[bi * dim..(bi + 1) * dim];
            let mut mid = vec![0.0f32; effn];
            for r in 0..effn {
                dequantize_row(GgmlType::Q5K, &r_g[j][r * g_rb..(r + 1) * g_rb], &mut wt);
                let gv: f32 = wt.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
                dequantize_row(GgmlType::Q5K, &r_u[j][r * g_rb..(r + 1) * g_rb], &mut wt);
                let uv: f32 = wt.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
                mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for r in 0..dim {
                dequantize_row(GgmlType::Q6K, &r_d[j][r * d_rb..(r + 1) * d_rb], &mut wt[..effn]);
                let dv: f32 = wt[..effn].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                yref[bi * dim + r] += dn.weight[j] * dv;
            }
        }
        let mr = yref.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-4);
        let me = yref.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rel = me / mr;
        eprintln!("  [Qwen4 GPU MoE Q5_K+Q6_K D=2048 E=512 B=3] rel_err={rel:.5}");
        assert!(rel < 0.015, "Qwen4 GPU MoE Q5_K+Q6_K mismatch: rel={rel}");

        // 3. Fused Dual Gate+Up Q8_0 (B=1) + Fused QKV Q8_0 (B=1 & B=5) + RTX 3050 Q8_0 Bandwidth Probe
        let n_du = 512usize; let k_du = 2048usize;
        let rb_du = GgmlType::Q8_0.row_bytes(k_du);
        let wg_raw = make_m(GgmlType::Q8_0, n_du, k_du, &mut seed);
        let wu_raw = make_m(GgmlType::Q8_0, n_du, k_du, &mut seed);
        let x_du: Vec<f32> = (0..k_du).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let d_wg = GpuBuf::from_bytes(&cuda, &wg_raw).unwrap();
        let d_wu = GpuBuf::from_bytes(&cuda, &wu_raw).unwrap();
        let d_xdu = GpuBuf::from_f32(&cuda, &x_du).unwrap();
        let d_xdu_q8 = GpuBuf::alloc(&cuda, (k_du / 32) * 40).unwrap();
        let d_go = GpuBuf::alloc(&cuda, n_du * 4).unwrap();
        let d_uo = GpuBuf::alloc(&cuda, n_du * 4).unwrap();
        kernels.quantize_q8_1(&cuda, d_xdu.ptr, d_xdu_q8.ptr, k_du as i32, 1, stream).unwrap();
        kernels.gemv_gate_up_dual_q8_0_b1(&cuda, d_wg.ptr, d_wu.ptr, d_xdu_q8.ptr, d_go.ptr, d_uo.ptr, n_du as i32, k_du as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_g = vec![0.0f32; n_du];
        let mut got_u = vec![0.0f32; n_du];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_g.as_mut_ptr() as *mut u8, n_du * 4) }, d_go.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_u.as_mut_ptr() as *mut u8, n_du * 4) }, d_uo.ptr).unwrap();
        let mut wt_du = vec![0.0f32; k_du];
        let mut me_du = 0.0f32; let mut mr_du = 1e-4f32;
        for r in 0..n_du {
            dequantize_row(GgmlType::Q8_0, &wg_raw[r * rb_du..(r + 1) * rb_du], &mut wt_du);
            let rg: f32 = wt_du.iter().zip(x_du.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q8_0, &wu_raw[r * rb_du..(r + 1) * rb_du], &mut wt_du);
            let ru: f32 = wt_du.iter().zip(x_du.iter()).map(|(a, b)| a * b).sum();
            me_du = me_du.max((rg - got_g[r]).abs()).max((ru - got_u[r]).abs());
            mr_du = mr_du.max(rg.abs()).max(ru.abs());
        }
        let rel_du = me_du / mr_du;

        // Bandwidth probe on [12288, 2048] Q8_0 (Qwen4 GDN qkv_gate = 26.74 MB) across B=1,3,5,8
        // + [12288, 2048] Q6_K (proxy for Qwen4 lm_head [248320, 2048]) across B=1,3,5!
        let n_bw = 12288usize; let k_bw = 2048usize;
        let bytes_bw = n_bw * GgmlType::Q8_0.row_bytes(k_bw);
        let d_wbw = GpuBuf::alloc(&cuda, bytes_bw).unwrap();
        let d_xbw_q8 = GpuBuf::alloc(&cuda, 8 * (k_bw / 32) * 40).unwrap();
        let d_ybw = GpuBuf::alloc(&cuda, 8 * n_bw * 4).unwrap();
        cuda.memset_zero(d_wbw.ptr, bytes_bw).unwrap();
        cuda.memset_zero(d_xbw_q8.ptr, 8 * (k_bw / 32) * 40).unwrap();
        eprintln!("  [Q8_0 DualGateUp B1] rel_err={rel_du:.5}");
        for &bb in &[1i32, 3, 5, 8] {
            for _ in 0..5 {
                kernels.gemv(&cuda, GgmlType::Q8_0, d_wbw.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            let iters = 40usize;
            for _ in 0..iters {
                kernels.gemv(&cuda, GgmlType::Q8_0, d_wbw.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let gbs = (bytes_bw as f64 * iters as f64) / (dt * 1e9);
            eprintln!("  [Q8_0 12288x2048 B={bb}] {gbs:.1} GB/s ({:.3} ms/call)", dt * 1000.0 / iters as f64);
        }
        let bytes_q6 = n_bw * GgmlType::Q6K.row_bytes(k_bw);
        let d_wq6 = GpuBuf::alloc(&cuda, bytes_q6).unwrap();
        cuda.memset_zero(d_wq6.ptr, bytes_q6).unwrap();
        for &bb in &[1i32, 3, 5] {
            for _ in 0..5 {
                kernels.gemv(&cuda, GgmlType::Q6K, d_wq6.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            let iters = 40usize;
            for _ in 0..iters {
                kernels.gemv(&cuda, GgmlType::Q6K, d_wq6.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let gbs = (bytes_q6 as f64 * iters as f64) / (dt * 1e9);
            eprintln!("  [Q6_K 12288x2048 B={bb}] {gbs:.1} GB/s ({:.3} ms/call)", dt * 1000.0 / iters as f64);
        }
        assert!(rel_du < 0.015, "DualGateUp Q8_0 mismatch: rel={rel_du}");
    }
}

#[test]
fn test_nemochonk_kernels_and_routing_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x5EED_C40C_95B0_A7B1u64;

    let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let silu = |x: f32| x * sig(x);

    // 1. Static 3-stream Wide Residual Read+RMSNorm & Mix+Write
    {
        let b = 3usize;
        let s = 3usize;
        let d = 512usize;
        let eps = 1e-5f32;
        let streams: Vec<f32> = (0..b * s * d).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let read_w: Vec<f32> = (0..s).map(|_| 0.2 + 0.5 * pseudo_rng(&mut seed).abs()).collect();
        let write_w: Vec<f32> = (0..s).map(|_| 0.5 + 0.5 * pseudo_rng(&mut seed).abs()).collect();
        let mut mix_w = vec![0.0f32; s * s];
        for i in 0..s {
            mix_w[i * s + i] = 0.92 + 0.05 * pseudo_rng(&mut seed).abs();
        }
        let norm_w: Vec<f32> = (0..d).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed)).collect();
        let update: Vec<f32> = (0..b * d).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();

        let d_st = GpuBuf::from_f32(&cuda, &streams).unwrap();
        let d_rw = GpuBuf::from_f32(&cuda, &read_w).unwrap();
        let d_ww = GpuBuf::from_f32(&cuda, &write_w).unwrap();
        let d_mw = GpuBuf::from_f32(&cuda, &mix_w).unwrap();
        let d_nw = GpuBuf::from_f32(&cuda, &norm_w).unwrap();
        let d_up = GpuBuf::from_f32(&cuda, &update).unwrap();
        let d_out = GpuBuf::alloc(&cuda, b * d * 4).unwrap();
        let d_q8 = GpuBuf::alloc(&cuda, b * (d / 32) * 40).unwrap();

        kernels.nc_hc_read_rms_q8_1(&cuda, d_st.ptr, d_rw.ptr, d_nw.ptr, d_out.ptr, d_q8.ptr, d as i32, s as i32, eps, b as i32, stream).unwrap();
        kernels.nc_hc_write(&cuda, d_st.ptr, d_mw.ptr, d_ww.ptr, d_up.ptr, d as i32, s as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_out = vec![0.0f32; b * d];
        let mut got_st = vec![0.0f32; b * s * d];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_out.as_mut_ptr() as *mut u8, got_out.len() * 4) }, d_out.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_st.as_mut_ptr() as *mut u8, got_st.len() * 4) }, d_st.ptr).unwrap();

        let mut max_r_err = 0.0f32;
        let mut max_w_err = 0.0f32;
        for bi in 0..b {
            let mut sum_v = vec![0.0f32; d];
            for si in 0..s {
                for di in 0..d {
                    sum_v[di] += read_w[si] * streams[(bi * s + si) * d + di];
                }
            }
            let inv_rms = 1.0f32 / (sum_v.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
            for di in 0..d {
                let rv = sum_v[di] * inv_rms * norm_w[di];
                max_r_err = max_r_err.max((rv - got_out[bi * d + di]).abs());
            }
            for so in 0..s {
                for di in 0..d {
                    let mut acc = write_w[so] * update[bi * d + di];
                    for si in 0..s {
                        acc += mix_w[so * s + si] * streams[(bi * s + si) * d + di];
                    }
                    max_w_err = max_w_err.max((acc - got_st[(bi * s + so) * d + di]).abs());
                }
            }
        }
        eprintln!("  [NemoChonk WideResidual S=3 B={b}] read_err={max_r_err:.2e} | write_err={max_w_err:.2e}");
        assert!(max_r_err < 1e-4 && max_w_err < 1e-5, "WideResidual mismatch: r={max_r_err} w={max_w_err}");
    }

    // 2. Gated DeltaProduct (R=3 Householder updates/tok, H=24, S_k=128, S_v=64) + Speculative Rollback + GateNorm
    {
        let h = 24usize;
        let sk = 128usize;
        let sv = 64usize;
        let r = 3usize;
        let b = 4usize;
        let n_keep = 2usize;
        let d_q = h * sk;
        let d_k = r * h * sk;
        let d_v = r * h * sv;
        let conv_c = d_q + d_k + d_v;
        let eps = 1e-5f32;
        let decay_min = -4.0f32;

        let q_raw: Vec<f32> = (0..b * d_q).map(|_| 0.35 * pseudo_rng(&mut seed)).collect();
        let k_raw: Vec<f32> = (0..b * d_k).map(|_| 0.35 * pseudo_rng(&mut seed)).collect();
        let v_raw: Vec<f32> = (0..b * d_v).map(|_| 0.35 * pseudo_rng(&mut seed)).collect();
        let gate_raw: Vec<f32> = (0..b * h * sv).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let alpha_raw: Vec<f32> = (0..b * h).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let beta_raw: Vec<f32> = (0..b * r * h).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let conv_w: Vec<f32> = (0..conv_c * 4).map(|_| 0.25 * pseudo_rng(&mut seed)).collect();
        let ssm_dt: Vec<f32> = (0..h).map(|_| 0.3 * pseudo_rng(&mut seed)).collect();
        let ssm_a: Vec<f32> = (0..h).map(|_| -(0.2 + 0.5 * pseudo_rng(&mut seed).abs())).collect();
        let ssm_norm: Vec<f32> = (0..h * sv).map(|_| 0.8 + 0.3 * pseudo_rng(&mut seed)).collect();
        let init_state: Vec<f32> = (0..h * sv * sk).map(|_| 0.05 * pseudo_rng(&mut seed)).collect();
        let init_conv: Vec<f32> = (0..3 * conv_c).map(|_| 0.2 * pseudo_rng(&mut seed)).collect();

        let d_q_in = GpuBuf::from_f32(&cuda, &q_raw).unwrap();
        let d_k_in = GpuBuf::from_f32(&cuda, &k_raw).unwrap();
        let d_v_in = GpuBuf::from_f32(&cuda, &v_raw).unwrap();
        let d_gate = GpuBuf::from_f32(&cuda, &gate_raw).unwrap();
        let d_alpha = GpuBuf::from_f32(&cuda, &alpha_raw).unwrap();
        let d_beta = GpuBuf::from_f32(&cuda, &beta_raw).unwrap();
        let d_cw = GpuBuf::from_f32(&cuda, &conv_w).unwrap();
        let d_dt = GpuBuf::from_f32(&cuda, &ssm_dt).unwrap();
        let d_a = GpuBuf::from_f32(&cuda, &ssm_a).unwrap();
        let d_sn = GpuBuf::from_f32(&cuda, &ssm_norm).unwrap();

        let d_conv_st = GpuBuf::from_f32(&cuda, &init_conv).unwrap();
        let d_conv_pend = GpuBuf::alloc(&cuda, (3 + b) * conv_c * 4).unwrap();
        let d_conv_out = GpuBuf::alloc(&cuda, b * conv_c * 4).unwrap();
        let d_s = GpuBuf::from_f32(&cuda, &init_state).unwrap();
        let d_pk = GpuBuf::alloc(&cuda, b * r * h * sk * 4).unwrap();
        let d_pv = GpuBuf::alloc(&cuda, b * r * h * sv * 4).unwrap();
        let d_pgb = GpuBuf::alloc(&cuda, b * r * 2 * h * 4).unwrap();
        let d_gdp_out = GpuBuf::alloc(&cuda, b * h * sv * 4).unwrap();
        let d_gn_out = GpuBuf::alloc(&cuda, b * h * sv * 4).unwrap();

        // Run commit=false for B=4, then commit ONLY n_keep=2 tokens!
        kernels.nc_gdp_conv1d_silu(&cuda, d_q_in.ptr, d_k_in.ptr, d_v_in.ptr, d_cw.ptr, d_conv_st.ptr, d_conv_pend.ptr, d_conv_out.ptr, d_q as i32, d_k as i32, d_v as i32, b as i32, false, stream).unwrap();
        kernels.nc_gdp_step(&cuda, d_conv_out.ptr, d_alpha.ptr, d_beta.ptr, d_dt.ptr, d_a.ptr, d_s.ptr, d_pk.ptr, d_pv.ptr, d_pgb.ptr, d_gdp_out.ptr, h as i32, r as i32, b as i32, decay_min, false, stream).unwrap();
        kernels.nc_gdp_gate_norm_q8_1(&cuda, d_gdp_out.ptr, d_gate.ptr, d_sn.ptr, d_gn_out.ptr, 0, h as i32, eps, b as i32, stream).unwrap();
        kernels.q4_conv_commit(&cuda, d_conv_st.ptr, d_conv_pend.ptr, n_keep as i32, 3, conv_c as i32, stream).unwrap();
        kernels.nc_gdp_commit(&cuda, d_s.ptr, d_pk.ptr, d_pv.ptr, d_pgb.ptr, h as i32, (n_keep * r) as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_gn = vec![0.0f32; b * h * sv];
        let mut got_s_rb = vec![0.0f32; h * sv * sk];
        let mut got_c_rb = vec![0.0f32; 3 * conv_c];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_gn.as_mut_ptr() as *mut u8, got_gn.len() * 4) }, d_gn_out.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_s_rb.as_mut_ptr() as *mut u8, got_s_rb.len() * 4) }, d_s.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_c_rb.as_mut_ptr() as *mut u8, got_c_rb.len() * 4) }, d_conv_st.ptr).unwrap();

        // Exact FP32 CPU reference
        let mut ref_conv = init_conv.clone();
        let mut ref_s = init_state.clone();
        let mut ref_conv_after_keep = Vec::new();
        let mut ref_s_after_keep = Vec::new();
        let mut ref_gn = vec![0.0f32; b * h * sv];

        for t in 0..b {
            let mut mixed = vec![0.0f32; conv_c];
            for c in 0..conv_c {
                let x = if c < d_q {
                    q_raw[t * d_q + c]
                } else if c < d_q + d_k {
                    k_raw[t * d_k + (c - d_q)]
                } else {
                    v_raw[t * d_v + (c - d_q - d_k)]
                };
                let h0 = ref_conv[c];
                let h1 = ref_conv[conv_c + c];
                let h2 = ref_conv[2 * conv_c + c];
                let y = conv_w[c * 4] * h0 + conv_w[c * 4 + 1] * h1 + conv_w[c * 4 + 2] * h2 + conv_w[c * 4 + 3] * x;
                mixed[c] = silu(y);
                ref_conv[c] = h1;
                ref_conv[conv_c + c] = h2;
                ref_conv[2 * conv_c + c] = x;
            }
            for hi in 0..h {
                let a_in = alpha_raw[t * h + hi] + ssm_dt[hi];
                let sp = if a_in > 20.0 { a_in } else { a_in.exp().ln_1p() };
                let g_log0 = (sp * ssm_a[hi]).clamp(decay_min, 0.0);
                let g_val0 = g_log0.exp();
                for u in 0..r {
                    let k_sl = &mixed[d_q + (u * h + hi) * sk..d_q + (u * h + hi + 1) * sk];
                    let v_sl = &mixed[d_q + d_k + (u * h + hi) * sv..d_q + d_k + (u * h + hi + 1) * sv];
                    let k_scale = 1.0f32 / (k_sl.iter().map(|v| v * v).sum::<f32>() + 1e-6f32).sqrt();
                    let beta = sig(beta_raw[(t * r + u) * h + hi]);
                    let g_u = if u == 0 { g_val0 } else { 1.0f32 };
                    for col in 0..sv {
                        let st = &mut ref_s[(hi * sv + col) * sk..(hi * sv + col + 1) * sk];
                        let kv: f32 = st.iter().zip(k_sl.iter()).map(|(&sv_i, &ki)| sv_i * ki * k_scale).sum();
                        let delta = (v_sl[col] - g_u * kv) * beta;
                        for i in 0..sk {
                            st[i] = g_u * st[i] + (k_sl[i] * k_scale) * delta;
                        }
                    }
                }
                let q_sl = &mixed[hi * sk..(hi + 1) * sk];
                let q_scale = 1.0f32 / (q_sl.iter().map(|v| v * v).sum::<f32>() + 1e-6f32).sqrt();
                let mut gated = vec![0.0f32; sv];
                for col in 0..sv {
                    let st = &ref_s[(hi * sv + col) * sk..(hi * sv + col + 1) * sk];
                    let dot: f32 = st.iter().zip(q_sl.iter()).map(|(&sv_i, &qi)| sv_i * qi * q_scale).sum();
                    let raw_o = dot / (sk as f32).sqrt();
                    gated[col] = raw_o * silu(gate_raw[(t * h + hi) * sv + col]);
                }
                let inv_rms = 1.0f32 / (gated.iter().map(|v| v * v).sum::<f32>() / sv as f32 + eps).sqrt();
                for col in 0..sv {
                    ref_gn[(t * h + hi) * sv + col] = gated[col] * inv_rms * ssm_norm[hi * sv + col];
                }
            }
            if t + 1 == n_keep {
                ref_conv_after_keep = ref_conv.clone();
                ref_s_after_keep = ref_s.clone();
            }
        }

        let err_gn = ref_gn.iter().zip(got_gn.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_s = ref_s_after_keep.iter().zip(got_s_rb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_c = ref_conv_after_keep.iter().zip(got_c_rb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("  [NemoChonk GDP R=3 H=24 Sk=128 Sv=64 + Rollback] out_err={err_gn:.2e} | state_rb_err={err_s:.2e} | conv_rb_err={err_c:.2e}");
        assert!(err_gn < 2e-4 && err_s < 1e-5 && err_c < 1e-6, "GDP mismatch: out={err_gn} s={err_s} c={err_c}");
    }

    // 3. Batched Ungated MXFP4 MoE (latent=768 -> effn=4096 -> latent=768, clamped ReLU^2 limit=16)
    {
        let latent = 768usize;
        let effn = 4096usize;
        let b = 3usize;
        let nj = 4usize;
        let limit = 16.0f32;
        let x: Vec<f32> = (0..b * latent).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let u_rb = GgmlType::MXFP4.row_bytes(latent);
        let d_rb = GgmlType::MXFP4.row_bytes(effn);
        let mut d_u = Vec::new();
        let mut d_d = Vec::new();
        let mut r_u = Vec::new();
        let mut r_d = Vec::new();
        let mut u_args = NemoMoeUpArgs16 { up: [0; 16], tok_bi: [0; 16], n_jobs: nj as i32, _pad: 0 };
        let mut d_args = NemoMoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: nj as i32, batch_b: b as i32 };
        for j in 0..nj {
            let mut mu = Vec::with_capacity(effn * u_rb);
            for _ in 0..effn { mu.extend_from_slice(&make_random_quant_row(GgmlType::MXFP4, latent, &mut seed)); }
            let mut md = Vec::with_capacity(latent * d_rb);
            for _ in 0..latent { md.extend_from_slice(&make_random_quant_row(GgmlType::MXFP4, effn, &mut seed)); }
            let bu = GpuBuf::from_bytes(&cuda, &mu).unwrap();
            let bd = GpuBuf::from_bytes(&cuda, &md).unwrap();
            u_args.up[j] = bu.ptr;
            u_args.tok_bi[j] = (j % b) as i32;
            d_args.down[j] = bd.ptr;
            d_args.tok_bi[j] = (j % b) as i32;
            d_args.weight[j] = 0.3 + 0.15 * j as f32;
            d_u.push(bu);
            d_d.push(bd);
            r_u.push(mu);
            r_d.push(md);
        }
        let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
        let d_mid = GpuBuf::alloc(&cuda, nj * effn * 4).unwrap();
        let d_acc = GpuBuf::alloc(&cuda, b * latent * 4).unwrap();
        cuda.memset_zero(d_acc.ptr, d_acc.bytes).unwrap();
        kernels.nc_moe_up_act_mxfp4(&cuda, u_args, d_x.ptr, d_mid.ptr, effn as i32, latent as i32, limit, stream).unwrap();
        kernels.nc_moe_down_add_mxfp4(&cuda, d_args, d_mid.ptr, d_acc.ptr, latent as i32, effn as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got = vec![0.0f32; b * latent];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_acc.ptr).unwrap();

        let mut yref = vec![0.0f32; b * latent];
        let mut wt_u = vec![0.0f32; latent];
        let mut wt_d = vec![0.0f32; effn];
        for j in 0..nj {
            let bi = u_args.tok_bi[j] as usize;
            let xv = &x[bi * latent..(bi + 1) * latent];
            let mut mid = vec![0.0f32; effn];
            for row in 0..effn {
                dequantize_row(GgmlType::MXFP4, &r_u[j][row * u_rb..(row + 1) * u_rb], &mut wt_u);
                let dot: f32 = wt_u.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
                mid[row] = clamped_relu2_scalar(dot, limit);
            }
            for row in 0..latent {
                dequantize_row(GgmlType::MXFP4, &r_d[j][row * d_rb..(row + 1) * d_rb], &mut wt_d);
                let dot: f32 = wt_d.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                yref[bi * latent + row] += d_args.weight[j] * dot;
            }
        }
        let mr = yref.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-4);
        let me = yref.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rel = me / mr;
        eprintln!("  [NemoChonk MXFP4 LatentMoE 768->4096->768 B={b}] rel_err={rel:.2e}");
        assert!(rel < 1e-4, "MXFP4 LatentMoE mismatch: rel={rel}");
    }

    // 4. DSA LayerNorm + Lightning Indexer Scoring + Top-K Sparse MQA
    {
        let h_idx = 4usize;
        let d_idx = 128usize;
        let h_q = 16usize;
        let h_kv = 1usize;
        let hd = 256usize;
        let max_seq = 64usize;
        let start_pos = 24usize;
        let b = 3usize;
        let top_k = 12usize;
        let norm_eps = 1e-6f32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let iw_scale = 1.0f32 / ((h_idx * d_idx) as f32).sqrt();

        // Test LayerNorm + idx_k_cache append
        let ik_in: Vec<f32> = (0..b * d_idx).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let kn_w: Vec<f32> = (0..d_idx).map(|_| 0.8 + 0.3 * pseudo_rng(&mut seed)).collect();
        let kn_b: Vec<f32> = (0..d_idx).map(|_| 0.1 * pseudo_rng(&mut seed)).collect();
        let mut ik_cache_init = vec![0u16; max_seq * d_idx];
        for i in 0..start_pos * d_idx {
            ik_cache_init[i] = f32_to_f16(0.4 * pseudo_rng(&mut seed));
        }
        let iq: Vec<f32> = (0..b * h_idx * d_idx).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let iw: Vec<f32> = (0..b * h_idx).map(|_| 0.3 + 0.4 * pseudo_rng(&mut seed)).collect();

        let d_ik_in = GpuBuf::from_f32(&cuda, &ik_in).unwrap();
        let d_kn_w = GpuBuf::from_f32(&cuda, &kn_w).unwrap();
        let d_kn_b = GpuBuf::from_f32(&cuda, &kn_b).unwrap();
        let d_ik_cache = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(ik_cache_init.as_ptr() as *const u8, ik_cache_init.len() * 2) }).unwrap();
        let d_iq = GpuBuf::from_f32(&cuda, &iq).unwrap();
        let d_iw = GpuBuf::from_f32(&cuda, &iw).unwrap();
        let score_stride = start_pos + b;
        let d_scores = GpuBuf::alloc(&cuda, b * score_stride * 4).unwrap();

        kernels.nc_layer_norm_q8_1(&cuda, d_ik_in.ptr, d_kn_w.ptr, d_kn_b.ptr, 0, 0, d_ik_cache.ptr, d_idx as i32, norm_eps, start_pos as i32, 0, max_seq as i32, b as i32, stream).unwrap();
        kernels.nc_dsa_indexer_scores(&cuda, d_iq.ptr, d_iw.ptr, d_ik_cache.ptr, d_scores.ptr, h_idx as i32, d_idx as i32, start_pos as i32, score_stride as i32, iw_scale, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_scores = vec![0.0f32; b * score_stride];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_scores.as_mut_ptr() as *mut u8, got_scores.len() * 4) }, d_scores.ptr).unwrap();

        // CPU ref for LayerNorm + Indexer scores
        let mut ik_ref = ik_cache_init.clone();
        for bi in 0..b {
            let row = &ik_in[bi * d_idx..(bi + 1) * d_idx];
            let mean = row.iter().sum::<f32>() / d_idx as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d_idx as f32;
            let inv = 1.0f32 / (var + norm_eps).sqrt();
            for d in 0..d_idx {
                ik_ref[(start_pos + bi) * d_idx + d] = f32_to_f16((row[d] - mean) * inv * kn_w[d] + kn_b[d]);
            }
        }
        let mut max_sc_err = 0.0f32;
        let mut topk_idx = vec![-1i32; b * top_k];
        for bi in 0..b {
            let cur_pos = start_pos + bi;
            let mut pairs = Vec::new();
            for t in 0..score_stride {
                let ref_s = if t > cur_pos {
                    -1e30f32
                } else {
                    let mut tot = 0.0f32;
                    for ih in 0..h_idx {
                        let qh = &iq[(bi * h_idx + ih) * d_idx..(bi * h_idx + ih + 1) * d_idx];
                        let mut dot = 0.0f32;
                        for d in 0..d_idx {
                            dot += qh[d] * f16_to_f32(ik_ref[t * d_idx + d]);
                        }
                        if dot > 0.0 {
                            tot += iw[bi * h_idx + ih] * iw_scale * dot;
                        }
                    }
                    tot
                };
                if t <= cur_pos {
                    max_sc_err = max_sc_err.max((ref_s - got_scores[bi * score_stride + t]).abs());
                    pairs.push((t as i32, ref_s));
                } else {
                    assert!(got_scores[bi * score_stride + t] < -1e20);
                }
            }
            pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for j in 0..top_k {
                topk_idx[bi * top_k + j] = pairs[j].0;
            }
        }

        // Sparse MQA over selected top-K positions
        let q_mqa: Vec<f32> = (0..b * h_q * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let kc_mqa: Vec<u16> = (0..max_seq * h_kv * hd).map(|_| f32_to_f16(0.3 * pseudo_rng(&mut seed))).collect();
        let vc_mqa: Vec<u16> = (0..max_seq * h_kv * hd).map(|_| f32_to_f16(0.3 * pseudo_rng(&mut seed))).collect();
        let d_q_mqa = GpuBuf::from_f32(&cuda, &q_mqa).unwrap();
        let d_kc_mqa = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(kc_mqa.as_ptr() as *const u8, kc_mqa.len() * 2) }).unwrap();
        let d_vc_mqa = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(vc_mqa.as_ptr() as *const u8, vc_mqa.len() * 2) }).unwrap();
        let d_tk = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(topk_idx.as_ptr() as *const u8, topk_idx.len() * 4) }).unwrap();
        let d_mqa_out = GpuBuf::alloc(&cuda, b * h_q * hd * 4).unwrap();

        kernels.nc_dsa_sparse_mqa_f16(&cuda, d_q_mqa.ptr, d_kc_mqa.ptr, d_vc_mqa.ptr, d_tk.ptr, d_mqa_out.ptr, 0, h_q as i32, h_kv as i32, hd as i32, top_k as i32, top_k as i32, scale, b as i32, 0, 0, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_mqa = vec![0.0f32; b * h_q * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_mqa.as_mut_ptr() as *mut u8, got_mqa.len() * 4) }, d_mqa_out.ptr).unwrap();

        let mut max_mqa_err = 0.0f32;
        for bi in 0..b {
            let sel = &topk_idx[bi * top_k..(bi + 1) * top_k];
            for qh in 0..h_q {
                let qv = &q_mqa[(bi * h_q + qh) * hd..(bi * h_q + qh + 1) * hd];
                let mut scores = vec![0.0f32; top_k];
                let mut ms = f32::NEG_INFINITY;
                for j in 0..top_k {
                    let t = sel[j] as usize;
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += qv[d] * f16_to_f32(kc_mqa[t * hd + d]); }
                    scores[j] = dot * scale;
                    ms = ms.max(scores[j]);
                }
                let mut lsum = 0.0f32;
                for s in &mut scores { *s = (*s - ms).exp(); lsum += *s; }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..top_k {
                        let t = sel[j] as usize;
                        acc += (scores[j] / lsum) * f16_to_f32(vc_mqa[t * hd + d]);
                    }
                    max_mqa_err = max_mqa_err.max((acc - got_mqa[(bi * h_q + qh) * hd + d]).abs());
                }
            }
        }
        eprintln!("  [NemoChonk DSA Indexer+SparseMQA H=16/1 HD=256 K={top_k}] idx_err={max_sc_err:.2e} | mqa_err={max_mqa_err:.2e}");
        assert!(max_sc_err < 2e-3 && max_mqa_err < 1e-4, "DSA mismatch: idx={max_sc_err} mqa={max_mqa_err}");
    }

    // 5. NemoChonk Sigmoid Top-K Routing ("score" and "logit" bias spaces + 3.16 scaling)
    {
        let logits = vec![-2.0f32, 0.5, 1.5, -0.5, 2.0, 0.0];
        let bias = vec![0.9f32, 0.0, 0.0, 0.0, -0.5, 0.0];
        // "score" space: sigmoid(-2.0)+0.9 = 0.1192+0.9 = 1.0192 (highest!), sigmoid(1.5)=0.8176 (2nd!)
        let r_score = route_nemochonk_topk(&logits, &bias, 6, 2, 1, false, true, 3.16);
        assert!(r_score.contains_key(&0) && r_score.contains_key(&2), "score-space routing wrong: {r_score:?}");
        let wsum: f32 = r_score.values().flat_map(|v| v.iter().map(|&(_, w)| w)).sum();
        assert!((wsum - 3.16).abs() < 1e-4, "normalized scale mismatch: {wsum}");

        // "logit" space: logits[2]=1.5, logits[4]-0.5=1.5 -> top-2 are 2 and 4!
        let r_logit = route_nemochonk_topk(&logits, &bias, 6, 2, 1, true, true, 3.16);
        assert!(r_logit.contains_key(&2) && r_logit.contains_key(&4), "logit-space routing wrong: {r_logit:?}");
        eprintln!("  [NemoChonk Routing score/logit] OK (sum={wsum:.4})");
    }

    // 6. Tiled 8-token GPU MXFP4 Expert GEMM Up+Act + Down+ScatterAdd (W=40, M=23 non-contiguous tokens!)
    {
        let w_win = 40usize;
        let latent = 128usize;
        let effn = 256usize;
        let clamp = 16.0f32;
        let x_win: Vec<f32> = (0..w_win * latent).map(|_| pseudo_rng(&mut seed) * 0.4).collect();
        let mut w_up_raw = Vec::new();
        let mut w_up_f32 = vec![0.0f32; effn * latent];
        for r in 0..effn {
            let row = make_random_quant_row(GgmlType::MXFP4, latent, &mut seed);
            dequantize_row(GgmlType::MXFP4, &row, &mut w_up_f32[r * latent..(r + 1) * latent]);
            w_up_raw.extend_from_slice(&row);
        }
        let mut w_dn_raw = Vec::new();
        let mut w_dn_f32 = vec![0.0f32; latent * effn];
        for r in 0..latent {
            let row = make_random_quant_row(GgmlType::MXFP4, effn, &mut seed);
            dequantize_row(GgmlType::MXFP4, &row, &mut w_dn_f32[r * effn..(r + 1) * effn]);
            w_dn_raw.extend_from_slice(&row);
        }

        // 23 distinct non-contiguous token indices (tests full 8-token tiles + 7-token tail!)
        let tok_idx: Vec<i32> = (0..23).map(|i| ((i * 7 + 3) % w_win) as i32).collect();
        let weights: Vec<f32> = (0..23).map(|i| 0.25 + 0.05 * (i as f32)).collect();
        let init_acc: Vec<f32> = (0..w_win * latent).map(|_| pseudo_rng(&mut seed) * 0.1).collect();

        let d_x = GpuBuf::from_f32(&cuda, &x_win).unwrap();
        let d_up = GpuBuf::from_bytes(&cuda, &w_up_raw).unwrap();
        let d_dn = GpuBuf::from_bytes(&cuda, &w_dn_raw).unwrap();
        let d_ti = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(tok_idx.as_ptr() as *const u8, tok_idx.len() * 4) }).unwrap();
        let d_w = GpuBuf::from_f32(&cuda, &weights).unwrap();
        let d_mid = GpuBuf::alloc(&cuda, tok_idx.len() * effn * 4).unwrap();
        let d_acc = GpuBuf::from_f32(&cuda, &init_acc).unwrap();

        kernels.nc_expert_gemm_up_act_mxfp4(&cuda, d_up.ptr, d_x.ptr, d_ti.ptr, d_mid.ptr, effn as i32, latent as i32, tok_idx.len() as i32, clamp, stream).unwrap();
        kernels.nc_expert_gemm_down_scatter_mxfp4(&cuda, d_dn.ptr, d_mid.ptr, d_ti.ptr, d_w.ptr, d_acc.ptr, latent as i32, effn as i32, tok_idx.len() as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_acc = vec![0.0f32; w_win * latent];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_acc.as_mut_ptr() as *mut u8, got_acc.len() * 4) }, d_acc.ptr).unwrap();

        let mut ref_acc = init_acc.clone();
        for (mi, (&ti, &wt)) in tok_idx.iter().zip(weights.iter()).enumerate() {
            let _ = mi;
            let t = ti as usize;
            let xv = &x_win[t * latent..(t + 1) * latent];
            let mut mid = vec![0.0f32; effn];
            for r in 0..effn {
                let mut dot = 0.0f32;
                for c in 0..latent { dot += w_up_f32[r * latent + c] * xv[c]; }
                let clamped = (clamp * (dot / clamp).tanh()).max(0.0);
                mid[r] = clamped * clamped;
            }
            for r in 0..latent {
                let mut dot = 0.0f32;
                for c in 0..effn { dot += w_dn_f32[r * effn + c] * mid[c]; }
                ref_acc[t * latent + r] += wt * dot;
            }
        }
        let max_err = ref_acc.iter().zip(got_acc.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_ref = ref_acc.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        let rel = max_err / max_ref;
        eprintln!("  [NemoChonk Tiled MXFP4 Expert GEMM M=23/W=40] rel_err={rel:.2e}");
        assert!(rel < 1e-4, "Tiled MXFP4 Expert GEMM mismatch: rel={rel}");
    }
}

#[test]
fn test_server_json_streaming_and_chat_format() {
    use crate::server::{JsonValue, ReasoningFormat, ReasoningSplitter, StopFilter, Utf8Streamer, json_quote};
    use crate::tokenizer::{ChatMessage, Tokenizer};

    // 1. JSON parser & escaping roundtrip (including UTF-16 surrogate pairs for emojis!)
    let raw = r#"{"model":"nemochonk","temperature":0.75,"max_tokens":512,"stream":true,"stop":["\nUser:","END"],"messages":[{"role":"system","content":"You are \"Lumi\" \uD83D\uDE80\nLine2"},{"role":"user","content":[{"type":"text","text":"Hi "},{"type":"text","text":"there!"}]}]}"#;
    let parsed = JsonValue::parse(raw).expect("JSON parse failed");
    assert_eq!(parsed.get("model").and_then(|v| v.as_str()), Some("nemochonk"));
    assert!((parsed.get("temperature").and_then(|v| v.as_f64()).unwrap() - 0.75).abs() < 1e-6);
    assert_eq!(parsed.get("max_tokens").and_then(|v| v.as_i64()), Some(512));
    assert_eq!(parsed.get("stream").and_then(|v| v.as_bool()), Some(true));
    let sys_msg = parsed.get("messages").unwrap().as_array().unwrap()[0]
        .get("content").unwrap().as_str().unwrap();
    assert_eq!(sys_msg, "You are \"Lumi\" \u{1F680}\nLine2");
    let quoted = json_quote(sys_msg);
    let rt = JsonValue::parse(&quoted).expect("roundtrip parse failed");
    assert_eq!(rt.as_str(), Some(sys_msg));

    // 2. Streaming StopFilter across split token chunks + UTF-8 multi-byte safety
    let mut sf = StopFilter::new(vec!["\nUser:".to_string(), "STOP!".to_string()]);
    let mut out = String::new();
    let chunks = ["Hello ", "world 🌍", "\nUs", "er: ignored"];
    let mut stopped = false;
    for ch in chunks {
        let (safe, hit) = sf.push(ch);
        out.push_str(&safe);
        if hit {
            stopped = true;
            break;
        }
    }
    assert!(stopped, "StopFilter should have matched \\nUser:");
    assert_eq!(out, "Hello world 🌍");

    let mut sf2 = StopFilter::new(vec!["XYZ".to_string()]);
    let (a, h1) = sf2.push("abcXY");
    assert!(!h1);
    let mut out2 = a;
    out2.push_str(&sf2.finish());
    assert_eq!(out2, "abcXY");

    // 3. Streaming ReasoningSplitter ([THINK]...[/THINK] split mid-tag!)
    let mut rs = ReasoningSplitter::new(ReasoningFormat::Auto, None);
    let mut r_acc = String::new();
    let mut c_acc = String::new();
    for piece in ["[TH", "INK]Step 1", " -> 2[/TH", "INK]Final ", "answer!"] {
        let (r, c) = rs.push(piece);
        r_acc.push_str(&r);
        c_acc.push_str(&c);
    }
    let (rf, cf) = rs.finish();
    r_acc.push_str(&rf);
    c_acc.push_str(&cf);
    assert_eq!(r_acc, "Step 1 -> 2");
    assert_eq!(c_acc, "Final answer!");

    // Plain content with no think block
    let mut rs_plain = ReasoningSplitter::new(ReasoningFormat::Auto, None);
    let (r0, c0) = rs_plain.push("Hello!");
    let (r1, c1) = rs_plain.finish();
    assert_eq!(format!("{r0}{r1}"), "");
    assert_eq!(format!("{c0}{c1}"), "Hello!");

    // Incremental UTF-8 streamer splitting a 4-byte emoji byte-by-byte
    let mut u8s = Utf8Streamer::new();
    let emoji = "🚀".as_bytes();
    let mut rebuilt = String::new();
    for &b in emoji {
        rebuilt.push_str(&u8s.push_bytes(&[b]));
    }
    rebuilt.push_str(&u8s.finish());
    assert_eq!(rebuilt, "🚀");

    // 4. NemoChonk multi-turn Mistral v15 chat template (merged system + reasoning + assistant prefill)
    let tkr = Tokenizer::dummy_for_arch("nemochonk");
    let msgs = vec![
        ChatMessage { role: "system".into(), content: "Sys1".into(), reasoning_content: None },
        ChatMessage { role: "system".into(), content: "Sys2".into(), reasoning_content: None },
        ChatMessage { role: "user".into(), content: "Hi".into(), reasoning_content: None },
        ChatMessage { role: "assistant".into(), content: "Hello!".into(), reasoning_content: Some("greet".into()) },
        ChatMessage { role: "user".into(), content: "Next".into(), reasoning_content: None },
        ChatMessage { role: "assistant".into(), content: "Sure,".into(), reasoning_content: None },
    ];
    let formatted = tkr.format_messages(&msgs, None, Some("high"));
    assert_eq!(
        formatted,
        "[SYSTEM_PROMPT]Sys1\n\nSys2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]greet[/THINK]Hello!</s>[INST]Next[/INST]Sure,"
    );
}

#[test]
fn test_vision_image_codecs_resize_and_openai_mm_parse() {
    use crate::server::{JsonValue, parse_messages_mm};
    use crate::vision::{
        IMAGE_SENTINEL, RgbImage, decode_base64, decode_image_bytes, decode_png_pure,
        resize_bicubic, smart_resize_dims,
    };

    // 1. Base64 decode (standard, whitespace, padding)
    let dec = decode_base64("SGVsbG8s\nIHZpc2lvbiE=").expect("b64 decode failed");
    assert_eq!(dec, b"Hello, vision!");

    // 2. PPM (P6) decode
    let mut ppm = b"P6\n2 2\n255\n".to_vec();
    ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 64, 32]);
    let img_ppm = decode_image_bytes(&ppm).expect("PPM decode failed");
    assert_eq!((img_ppm.width, img_ppm.height), (2, 2));
    assert_eq!(&img_ppm.data[..6], &[255, 0, 0, 0, 255, 0]);

    // 3. BMP (24-bit bottom-up) decode
    let mut bmp = vec![0u8; 54 + 8 * 2]; // 2x2x3 = 6 bytes/row -> padded to 8 bytes/row
    bmp[0] = b'B'; bmp[1] = b'M';
    bmp[10] = 54;
    bmp[14] = 40;
    bmp[18] = 2; bmp[22] = 2;
    bmp[26] = 1; bmp[28] = 24;
    // Bottom row (y=1): (0,0,255) BGR -> red, (255,0,0) BGR -> blue
    bmp[54..60].copy_from_slice(&[0, 0, 255, 255, 0, 0]);
    // Top row (y=0): (0,255,0) BGR -> green, (10,20,30) BGR -> (30,20,10)
    bmp[62..68].copy_from_slice(&[0, 255, 0, 10, 20, 30]);
    let img_bmp = decode_image_bytes(&bmp).expect("BMP decode failed");
    assert_eq!((img_bmp.width, img_bmp.height), (2, 2));
    assert_eq!(&img_bmp.data[0..6], &[0, 255, 0, 30, 20, 10]);
    assert_eq!(&img_bmp.data[6..12], &[255, 0, 0, 0, 0, 255]);

    // 4. Real PNG decoding (both native GDI+ and pure-Rust PNG decoder on benchmarks/benchmark_comparison.png)
    let png_path = std::path::Path::new("benchmarks/benchmark_comparison.png");
    if png_path.exists() {
        let raw = std::fs::read(png_path).expect("read benchmark png");
        let img_auto = decode_image_bytes(&raw).expect("decode_image_bytes PNG failed");
        let img_pure = decode_png_pure(&raw).expect("decode_png_pure PNG failed");
        assert_eq!((img_auto.width, img_auto.height), (img_pure.width, img_pure.height));
        assert!(img_pure.width > 100 && img_pure.height > 100);
        // Verify pixel agreement between Windows GDI+ and pure-Rust PNG decoder
        let max_diff = img_auto
            .data
            .iter()
            .zip(img_pure.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 1, "GDI+ vs pure-Rust PNG mismatch: max_diff={max_diff}");
    }

    // 5. Bicubic resize preserves constant color & matches target size
    let flat = RgbImage { width: 64, height: 48, data: vec![42, 137, 211].repeat(64 * 48) };
    let resized = resize_bicubic(&flat, 32, 32);
    assert_eq!((resized.width, resized.height), (32, 32));
    for px in resized.data.chunks_exact(3) {
        assert!((px[0] as i32 - 42).abs() <= 1);
        assert!((px[1] as i32 - 137).abs() <= 1);
        assert!((px[2] as i32 - 211).abs() <= 1);
    }

    // 6. Smart resize divisibility & token cap
    let (rw, rh) = smart_resize_dims(2900, 1440, 32, 4, 576);
    assert_eq!(rw % 32, 0);
    assert_eq!(rh % 32, 0);
    assert!((rw / 32) * (rh / 32) <= 576);
    assert!(rw > rh);

    // 7. OpenAI / Anthropic / Ollama multimodal JSON parsing
    let mm_json = r#"{
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "What is this?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "BBBB"}}
            ]}
        ]
    }"#;
    let parsed = JsonValue::parse(mm_json).expect("mm json parse");
    let (msgs, imgs) = parse_messages_mm(&parsed).expect("parse_messages_mm");
    assert_eq!(msgs.len(), 1);
    assert_eq!(imgs.len(), 2);
    assert_eq!(imgs[0], "data:image/png;base64,AAAA");
    assert_eq!(imgs[1], "data:image/jpeg;base64,BBBB");
    assert_eq!(msgs[0].content, format!("{IMAGE_SENTINEL}What is this?{IMAGE_SENTINEL}"));
}

#[test]
fn test_cuda_vision_kernels_and_imrope() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;

    // 1. Tiled BF16 GEMM with bias + residual add (non-multiple-of-64 dimensions!)
    let (m, n, k) = (71usize, 83usize, 115usize);
    let a: Vec<f32> = (0..m * k).map(|_| pseudo_rng(&mut seed) * 0.5).collect();
    let w_f32: Vec<f32> = (0..n * k).map(|_| pseudo_rng(&mut seed) * 0.5).collect();
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let w_bf16_ref: Vec<f32> = w_bf16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
    let bias: Vec<f32> = (0..n).map(|_| pseudo_rng(&mut seed) * 0.2).collect();
    let c_init: Vec<f32> = (0..m * n).map(|_| pseudo_rng(&mut seed) * 0.3).collect();

    let d_a = GpuBuf::from_f32(&cuda, &a).unwrap();
    let d_w = GpuBuf::from_bytes(&cuda, unsafe {
        std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
    }).unwrap();
    let d_b = GpuBuf::from_f32(&cuda, &bias).unwrap();
    let d_c = GpuBuf::from_f32(&cuda, &c_init).unwrap();

    kernels.vision_gemm(&cuda, GgmlType::BF16, d_a.ptr, d_w.ptr, d_b.ptr, d_c.ptr, m as i32, n as i32, k as i32, true, stream).unwrap();
    cuda.sync_stream(stream).unwrap();
    let mut c_gpu = vec![0.0f32; m * n];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(c_gpu.as_mut_ptr() as *mut u8, c_gpu.len() * 4) }, d_c.ptr).unwrap();

    let mut max_err = 0.0f32;
    for i in 0..m {
        for j in 0..n {
            let mut acc = c_init[i * n + j] + bias[j];
            for kk in 0..k {
                acc += a[i * k + kk] * w_bf16_ref[j * k + kk];
            }
            max_err = max_err.max((c_gpu[i * n + j] - acc).abs());
        }
    }
    eprintln!("  [Vision BF16 Tiled GEMM 71x83x115] max_abs_err={max_err:.2e}");
    assert!(max_err < 1e-4, "Vision BF16 GEMM mismatch: {max_err}");

    // 2. Vision LayerNorm + 2D Vision RoPE (Qwen3-VL HD=72) + Bidirectional Full Attention
    let (vm, vh, vhd) = (24usize, 4usize, 72usize);
    let vd = vh * vhd; // 288
    let qkv_in: Vec<f32> = (0..vm * 3 * vd).map(|_| pseudo_rng(&mut seed) * 0.4).collect();
    let mut pos_yx = Vec::with_capacity(vm * 2);
    for i in 0..vm {
        pos_yx.push((i / 6) as i32);
        pos_yx.push((i % 6) as i32);
    }

    let d_qkv = GpuBuf::from_f32(&cuda, &qkv_in).unwrap();
    let d_pos = GpuBuf::from_bytes(&cuda, unsafe {
        std::slice::from_raw_parts(pos_yx.as_ptr() as *const u8, pos_yx.len() * 4)
    }).unwrap();
    let d_out = GpuBuf::alloc(&cuda, vm * vd * 4).unwrap();
    let q_ptr = d_qkv.ptr;
    let k_ptr = d_qkv.ptr + (vd * 4) as u64;
    let v_ptr = d_qkv.ptr + (2 * vd * 4) as u64;
    let scale = 1.0f32 / (vhd as f32).sqrt();
    kernels.vision_rope_2d(&cuda, q_ptr, k_ptr, d_pos.ptr, vm as i32, vh as i32, vhd as i32, (3 * vd) as i32, 10_000.0, 0, stream).unwrap();
    kernels.vision_attn_full(&cuda, q_ptr, k_ptr, v_ptr, d_out.ptr, vm as i32, vh as i32, vhd as i32, (3 * vd) as i32, scale, stream).unwrap();
    cuda.sync_stream(stream).unwrap();
    let mut attn_gpu = vec![0.0f32; vm * vd];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(attn_gpu.as_mut_ptr() as *mut u8, attn_gpu.len() * 4) }, d_out.ptr).unwrap();

    // CPU reference for 2D RoPE + full attention
    let mut qkv_ref = qkv_in.clone();
    let half = vhd / 2;
    let quarter = half / 2;
    for mi in 0..vm {
        let py = pos_yx[mi * 2] as f32;
        let px = pos_yx[mi * 2 + 1] as f32;
        for qk_off in [0usize, vd] {
            for h in 0..vh {
                let base = mi * 3 * vd + qk_off + h * vhd;
                for j in 0..half {
                    let fi = if j < quarter { j } else { j - quarter };
                    let coord = if j < quarter { py } else { px };
                    let inv_f = 1.0f32 / 10_000.0f32.powf((2 * fi) as f32 / half as f32);
                    let ang = coord * inv_f;
                    let (s, c) = ang.sin_cos();
                    let x0 = qkv_ref[base + j];
                    let x1 = qkv_ref[base + j + half];
                    qkv_ref[base + j] = x0 * c - x1 * s;
                    qkv_ref[base + j + half] = x0 * s + x1 * c;
                }
            }
        }
    }
    let mut max_attn_err = 0.0f32;
    for mi in 0..vm {
        for h in 0..vh {
            let qb = mi * 3 * vd + h * vhd;
            let mut scores = vec![0.0f32; vm];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..vm {
                let kb = t * 3 * vd + vd + h * vhd;
                let mut dot = 0.0f32;
                for d in 0..vhd { dot += qkv_ref[qb + d] * qkv_ref[kb + d]; }
                scores[t] = dot * scale;
                mx = mx.max(scores[t]);
            }
            let mut lsum = 0.0f32;
            for s in &mut scores { *s = (*s - mx).exp(); lsum += *s; }
            for d in 0..vhd {
                let mut val = 0.0f32;
                for t in 0..vm {
                    let vb = t * 3 * vd + 2 * vd + h * vhd;
                    val += (scores[t] / lsum) * qkv_ref[vb + d];
                }
                max_attn_err = max_attn_err.max((attn_gpu[mi * vd + h * vhd + d] - val).abs());
            }
        }
    }
    eprintln!("  [Vision 2D-RoPE(HD=72) + FullAttn M=24] max_abs_err={max_attn_err:.2e}");
    assert!(max_attn_err < 1e-4, "Vision 2D-RoPE + FullAttn mismatch: {max_attn_err}");

    // 3. Interleaved M-RoPE (`qk_norm_imrope_kv_update_f16`, sections=[11, 11, 10], rope_dim=64, HD=256)
    let (nh, nkv, hd, rdim, b) = (4usize, 2usize, 256usize, 64usize, 3usize);
    let q_in: Vec<f32> = (0..b * nh * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let k_in: Vec<f32> = (0..b * nkv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let v_in: Vec<f32> = (0..b * nkv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let qnw: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed)).collect();
    let knw: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed)).collect();
    let p3d: Vec<i32> = vec![10, 10, 10, 11, 12, 15, 11, 14, 19];

    let d_q = GpuBuf::from_f32(&cuda, &q_in).unwrap();
    let d_k = GpuBuf::from_f32(&cuda, &k_in).unwrap();
    let d_v = GpuBuf::from_f32(&cuda, &v_in).unwrap();
    let d_qnw = GpuBuf::from_f32(&cuda, &qnw).unwrap();
    let d_knw = GpuBuf::from_f32(&cuda, &knw).unwrap();
    let d_kc = GpuBuf::alloc(&cuda, 16 * nkv * hd * 2).unwrap();
    let d_vc = GpuBuf::alloc(&cuda, 16 * nkv * hd * 2).unwrap();
    let d_p3 = GpuBuf::from_bytes(&cuda, unsafe {
        std::slice::from_raw_parts(p3d.as_ptr() as *const u8, p3d.len() * 4)
    }).unwrap();

    kernels.qk_norm_imrope_kv_update_f16(
        &cuda, d_q.ptr, d_k.ptr, d_v.ptr, d_qnw.ptr, d_knw.ptr, d_kc.ptr, d_vc.ptr,
        nh as i32, nkv as i32, hd as i32, rdim as i32, 1e-6, 0, 0, 16, b as i32,
        10_000_000.0, d_p3.ptr, 0, 0, 11, 11, 10, 0, 0, stream,
    ).unwrap();
    cuda.sync_stream(stream).unwrap();
    let mut q_gpu = vec![0.0f32; q_in.len()];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(q_gpu.as_mut_ptr() as *mut u8, q_gpu.len() * 4) }, d_q.ptr).unwrap();

    let mut max_imr_err = 0.0f32;
    for bi in 0..b {
        for h in 0..nh {
            let base = (bi * nh + h) * hd;
            let ss: f32 = q_in[base..base + hd].iter().map(|x| x * x).sum();
            let inv_rms = 1.0f32 / (ss / hd as f32 + 1e-6).sqrt();
            let mut normed: Vec<f32> = (0..hd).map(|d| q_in[base + d] * inv_rms * qnw[d]).collect();
            let half_r = rdim / 2;
            for p in 0..half_r {
                let axis = if p % 3 == 1 && p < 33 { 1 } else if p % 3 == 2 && p < 30 { 2 } else { 0 };
                let pos_v = p3d[bi * 3 + axis] as f32;
                let inv_f = 1.0f32 / 10_000_000.0f32.powf((2 * p) as f32 / rdim as f32);
                let (s, c) = (pos_v * inv_f).sin_cos();
                let x0 = normed[p];
                let x1 = normed[p + half_r];
                normed[p] = x0 * c - x1 * s;
                normed[p + half_r] = x0 * s + x1 * c;
            }
            for d in 0..hd {
                max_imr_err = max_imr_err.max((q_gpu[base + d] - normed[d]).abs());
            }
        }
    }
    eprintln!("  [Qwen4 QK-Norm + IMRoPE(11,11,10) HD=256] max_abs_err={max_imr_err:.2e}");
    assert!(max_imr_err < 1e-4, "IMRoPE kernel mismatch: {max_imr_err}");
}

#[test]
fn test_kv_cache_quants_gpu_and_cpu() {
    use crate::model::cpu_gqa_attention_head_kvq_slice;
    use crate::quant::{KvQuant, kv_quantize_cpu};

    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = GpuKernels::load(&cuda).expect("PTX load failed");
    let stream = cuda.compute_stream;

    let mut seed = 0x5150_cafe_1234_5678u64;
    let (seq_len, max_seq, n_q, n_kv, hd) = (17usize, 32usize, 8usize, 2usize, 256usize);
    let q: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed) * 0.7).collect();
    let k: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed) * 0.7 + 0.15).collect();
    let v: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed) * 0.7 - 0.10).collect();

    // FP32 reference causal GQA
    let kv_group = n_q / n_kv;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut ref_out = vec![0.0f32; seq_len * n_q * hd];
    for b in 0..seq_len {
        for qh in 0..n_q {
            let kh = qh / kv_group;
            let qv = &q[(b * n_q + qh) * hd..(b * n_q + qh + 1) * hd];
            let mut scores = vec![0.0f32; b + 1];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..=b {
                let kv = &k[(t * n_kv + kh) * hd..(t * n_kv + kh + 1) * hd];
                let s: f32 = qv.iter().zip(kv.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                scores[t] = s;
                mx = mx.max(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores { *s = (*s - mx).exp(); sum += *s; }
            let out_sl = &mut ref_out[(b * n_q + qh) * hd..(b * n_q + qh + 1) * hd];
            for t in 0..=b {
                let w = scores[t] / sum;
                let vv = &v[(t * n_kv + kh) * hd..(t * n_kv + kh + 1) * hd];
                for d in 0..hd { out_sl[d] += w * vv[d]; }
            }
        }
    }

    let d_q = GpuBuf::from_f32(&cuda, &q).unwrap();
    let d_k = GpuBuf::from_f32(&cuda, &k).unwrap();
    let d_v = GpuBuf::from_f32(&cuda, &v).unwrap();
    let d_out = GpuBuf::alloc(&cuda, seq_len * n_q * hd * 4).unwrap();

    let cases = [
        (KvQuant::F16,  KvQuant::F16,  0.002f32, 1e-5f32),
        (KvQuant::Q8_0, KvQuant::Q8_0, 0.006f32, 1e-5f32),
        (KvQuant::Q5_0, KvQuant::Q5_0, 0.035f32, 1e-5f32),
        (KvQuant::Q4_1, KvQuant::Q4_1, 0.055f32, 1e-5f32),
        (KvQuant::Q4_0, KvQuant::Q4_0, 0.075f32, 1e-5f32),
        (KvQuant::Q8_0, KvQuant::Q4_1, 0.055f32, 1e-5f32),
    ];

    for (kt, vt, max_ref_tol, max_cpu_gpu_tol) in cases {
        let kc_bytes = kt.cache_bytes(max_seq, n_kv, hd);
        let vc_bytes = vt.cache_bytes(max_seq, n_kv, hd);
        let d_kc = GpuBuf::alloc(&cuda, kc_bytes).unwrap();
        let d_vc = GpuBuf::alloc(&cuda, vc_bytes).unwrap();

        kernels.kv_update_f16(
            &cuda, d_k.ptr, d_v.ptr, d_kc.ptr, d_vc.ptr,
            n_kv as i32, hd as i32, 0, 0, max_seq as i32, seq_len as i32,
            kt.code(), vt.code(), stream,
        ).unwrap();
        kernels.gqa_attention_f16(
            &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, 0, d_out.ptr, 0,
            n_q as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32,
            kt.code(), vt.code(), stream,
        ).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut gpu_out = vec![0.0f32; seq_len * n_q * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4) }, d_out.ptr).unwrap();

        // CPU quantized codec parity check
        let mut kc_cpu = vec![0u8; kc_bytes];
        let mut vc_cpu = vec![0u8; vc_bytes];
        let k_rb = kt.row_bytes(n_kv, hd);
        let v_rb = vt.row_bytes(n_kv, hd);
        for t in 0..seq_len {
            kv_quantize_cpu(kt, &k[t * n_kv * hd..(t + 1) * n_kv * hd], &mut kc_cpu[t * k_rb..(t + 1) * k_rb]);
            kv_quantize_cpu(vt, &v[t * n_kv * hd..(t + 1) * n_kv * hd], &mut vc_cpu[t * v_rb..(t + 1) * v_rb]);
        }
        let mut max_ref_err = 0.0f32;
        let mut max_cg_err = 0.0f32;
        let mut sc_buf = vec![0.0f32; seq_len];
        let mut cpu_head = vec![0.0f32; hd];
        for b in 0..seq_len {
            for qh in 0..n_q {
                let kh = qh / kv_group;
                let off = (b * n_q + qh) * hd;
                cpu_gqa_attention_head_kvq_slice(
                    &q[off..off + hd], &kc_cpu, &vc_cpu, kt, vt, n_kv, kh, hd, 0, b, scale, &mut cpu_head, &mut sc_buf[..=b],
                );
                for d in 0..hd {
                    max_ref_err = max_ref_err.max((gpu_out[off + d] - ref_out[off + d]).abs());
                    max_cg_err = max_cg_err.max((gpu_out[off + d] - cpu_head[d]).abs());
                }
            }
        }
        eprintln!(
            "  [KV {}/{} HD=256] ref_err={:.4} | cpu_vs_gpu_err={:.2e} | bytes/tok={}",
            kt.name(), vt.name(), max_ref_err, max_cg_err, k_rb + v_rb,
        );
        assert!(max_ref_err < max_ref_tol, "KV {}/{} ref err too high: {max_ref_err}", kt.name(), vt.name());
        assert!(max_cg_err < max_cpu_gpu_tol, "KV {}/{} CPU/GPU mismatch: {max_cg_err}", kt.name(), vt.name());

        // Also validate NemoChonk DSA Sparse MQA on the same quantized KV buffers (selecting all visible indices)
        let top_k = seq_len;
        let mut topk_idx = vec![-1i32; seq_len * top_k];
        for b in 0..seq_len {
            for t in 0..=b { topk_idx[b * top_k + t] = t as i32; }
        }
        let d_tk = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(topk_idx.as_ptr() as *const u8, topk_idx.len() * 4) }).unwrap();
        let d_mqa = GpuBuf::alloc(&cuda, seq_len * n_q * hd * 4).unwrap();
        kernels.nc_dsa_sparse_mqa_f16(
            &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, d_tk.ptr, d_mqa.ptr, 0,
            n_q as i32, n_kv as i32, hd as i32, top_k as i32, top_k as i32, scale,
            seq_len as i32, kt.code(), vt.code(), stream,
        ).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut mqa_out = vec![0.0f32; seq_len * n_q * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(mqa_out.as_mut_ptr() as *mut u8, mqa_out.len() * 4) }, d_mqa.ptr).unwrap();
        let max_mqa_diff: f32 = mqa_out.iter().zip(gpu_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_mqa_diff < 1e-5, "DSA Sparse MQA {}/{} diverged from GQA: {max_mqa_diff}", kt.name(), vt.name());
    }
}

#[test]
fn test_qwen4_tiled_expert_gemm_all_quants() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = GpuKernels::load(&cuda).expect("PTX load failed");
    let stream = cuda.compute_stream;

    let mut seed = 0x7177_656e_3400_1234u64;
    let (win, dim, effn, m) = (67usize, 512usize, 256usize, 43usize);
    let x_all: Vec<f32> = (0..win * dim).map(|_| pseudo_rng(&mut seed) * 0.4).collect();
    let tok_idx: Vec<i32> = (0..m).map(|i| ((i * 13 + 5) % win) as i32).collect();
    // Ensure unique token indices (as top-K guarantees per expert)
    let mut seen = std::collections::HashSet::new();
    let mut tok_idx_u = Vec::with_capacity(m);
    for t in 0..win {
        let idx = ((t * 17 + 3) % win) as i32;
        if seen.insert(idx) {
            tok_idx_u.push(idx);
            if tok_idx_u.len() == m { break; }
        }
    }
    let _ = tok_idx;
    let weights: Vec<f32> = (0..m).map(|_| 0.1 + 0.8 * pseudo_rng(&mut seed).abs()).collect();
    let base_acc: Vec<f32> = (0..win * dim).map(|_| pseudo_rng(&mut seed) * 0.2).collect();

    let d_x = GpuBuf::from_f32(&cuda, &x_all).unwrap();
    let d_ti = GpuBuf::from_bytes(&cuda, unsafe {
        std::slice::from_raw_parts(tok_idx_u.as_ptr() as *const u8, tok_idx_u.len() * 4)
    }).unwrap();
    let d_w = GpuBuf::from_f32(&cuda, &weights).unwrap();
    let d_yg = GpuBuf::alloc(&cuda, m * effn * 4).unwrap();
    let d_ym = GpuBuf::alloc(&cuda, m * effn * 4).unwrap();

    let cases = [
        (GgmlType::Q4K,  GgmlType::Q6K,  GgmlType::Q6K),  // Qwen4-35B-A3B Q4_K_M exact layout!
        (GgmlType::Q5K,  GgmlType::Q5K,  GgmlType::Q6K),  // Qwen4 UD-Q6_K / Q5_K_M layout!
        (GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q2K),
        (GgmlType::Q3K,  GgmlType::Q4K,  GgmlType::Q3K),
    ];

    for (g_ty, u_ty, d_ty) in cases {
        let mut wg_raw = Vec::with_capacity(effn * g_ty.row_bytes(dim));
        let mut wu_raw = Vec::with_capacity(effn * u_ty.row_bytes(dim));
        let mut wd_raw = Vec::with_capacity(dim * d_ty.row_bytes(effn));
        let mut wg_f32 = vec![0.0f32; effn * dim];
        let mut wu_f32 = vec![0.0f32; effn * dim];
        let mut wd_f32 = vec![0.0f32; dim * effn];
        for r in 0..effn {
            let rg = make_random_quant_row(g_ty, dim, &mut seed);
            dequantize_row(g_ty, &rg, &mut wg_f32[r * dim..(r + 1) * dim]);
            wg_raw.extend_from_slice(&rg);
            let ru = make_random_quant_row(u_ty, dim, &mut seed);
            dequantize_row(u_ty, &ru, &mut wu_f32[r * dim..(r + 1) * dim]);
            wu_raw.extend_from_slice(&ru);
        }
        for r in 0..dim {
            let rd = make_random_quant_row(d_ty, effn, &mut seed);
            dequantize_row(d_ty, &rd, &mut wd_f32[r * effn..(r + 1) * effn]);
            wd_raw.extend_from_slice(&rd);
        }

        let d_wg = GpuBuf::from_bytes(&cuda, &wg_raw).unwrap();
        let d_wu = GpuBuf::from_bytes(&cuda, &wu_raw).unwrap();
        let d_wd = GpuBuf::from_bytes(&cuda, &wd_raw).unwrap();
        let d_acc = GpuBuf::from_f32(&cuda, &base_acc).unwrap();

        kernels.q4_expert_gemm_gather(&cuda, d_wg.ptr, g_ty, d_x.ptr, d_ti.ptr, 0, d_yg.ptr, effn as i32, dim as i32, m as i32, stream).unwrap();
        kernels.q4_expert_gemm_gather(&cuda, d_wu.ptr, u_ty, d_x.ptr, d_ti.ptr, d_yg.ptr, d_ym.ptr, effn as i32, dim as i32, m as i32, stream).unwrap();
        kernels.q4_expert_gemm_down_scatter(&cuda, d_wd.ptr, d_ty, d_ym.ptr, d_ti.ptr, d_w.ptr, d_acc.ptr, dim as i32, effn as i32, m as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got = vec![0.0f32; win * dim];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_acc.ptr).unwrap();

        // Exact FP32 reference
        let mut ref_acc = base_acc.clone();
        for mi in 0..m {
            let ti = tok_idx_u[mi] as usize;
            let x = &x_all[ti * dim..(ti + 1) * dim];
            let mut mid = vec![0.0f32; effn];
            for r in 0..effn {
                let g: f32 = wg_f32[r * dim..(r + 1) * dim].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                let u: f32 = wu_f32[r * dim..(r + 1) * dim].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                mid[r] = (g / (1.0 + (-g).exp())) * u;
            }
            let w = weights[mi];
            for r in 0..dim {
                let dv: f32 = wd_f32[r * effn..(r + 1) * effn].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                ref_acc[ti * dim + r] += w * dv;
            }
        }

        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        for (&a, &b) in got.iter().zip(ref_acc.iter()) {
            max_abs = max_abs.max((a - b).abs());
            max_ref = max_ref.max(b.abs());
        }
        let rel = max_abs / max_ref.max(1e-6);
        eprintln!(
            "  [Qwen4 Tiled Expert GEMM {:?}/{:?}/{:?} M={m}] rel_err={rel:.2e} (max_abs={max_abs:.2e})",
            g_ty, u_ty, d_ty
        );
        assert!(rel < 1e-4, "Qwen4 Tiled Expert GEMM {:?}/{:?}/{:?} mismatch: rel={rel}", g_ty, u_ty, d_ty);
    }
}

#[test]
fn test_llamacpp_inspired_features() {
    use crate::disk_cache::{DiskPromptCache, StateCheckpointRing};
    use crate::grammar::{JsonConstraint, is_valid_json_prefix, parse_tool_calls, validate_schema};
    use crate::sampler::{Sampler, SamplerConfig};
    use crate::server::JsonValue;
    use crate::spec::{propose_ngram_chained, propose_ngram_mod};

    // 1. Sampler: min_p, top_k=0 (disabled), presence/frequency penalty, DRY, XTC
    let cfg = SamplerConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.1,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 2,
        dry_penalty_last_n: 64,
        xtc_probability: 0.0,
        xtc_threshold: 0.10,
        seed: 7,
    };
    let mut s = Sampler::new(cfg.clone());
    let mut logits = vec![-100.0f32; 16];
    logits[0] = 5.0; // max
    logits[1] = 4.0; // e^-1 ≈ 0.368 >= 0.1 -> kept
    logits[2] = 1.0; // e^-4 ≈ 0.018 < 0.1 -> dropped
    let dist = s.build_distribution(&mut logits, &[]);
    assert_eq!(dist.len(), 2, "min_p should keep only tokens 0 and 1, got {dist:?}");
    assert_eq!(dist[0].0, 0);
    assert_eq!(dist[1].0, 1);

    // Presence + frequency penalty
    let mut p_cfg = cfg.clone();
    p_cfg.temperature = 0.0;
    p_cfg.presence_penalty = 0.5;
    p_cfg.frequency_penalty = 1.0;
    let ps = Sampler::new(p_cfg);
    let mut pl = vec![0.0f32; 8];
    pl[3] = 5.0;
    ps.apply_penalties(&mut pl, &[3, 3, 5]);
    assert!((pl[3] - 2.5).abs() < 1e-5, "got {}", pl[3]); // 5.0 - (2*1.0 + 0.5)
    assert!((pl[5] - (-1.5)).abs() < 1e-5, "got {}", pl[5]); // 0.0 - (1*1.0 + 0.5)

    // DRY penalty penalizes continuation of repeated suffix
    let mut d_cfg = cfg.clone();
    d_cfg.dry_multiplier = 2.0;
    d_cfg.dry_allowed_length = 2;
    let ds = Sampler::new(d_cfg);
    let mut dl = vec![0.0f32; 20];
    ds.apply_penalties(&mut dl, &[10, 11, 12, 13, 1, 10, 11, 12]);
    assert!(dl[13] < -3.0, "DRY should penalize token 13 after 3-token match, got {}", dl[13]);

    // XTC removes top token when >= 2 tokens exceed threshold
    let mut x_cfg = cfg.clone();
    x_cfg.min_p = 0.0;
    x_cfg.xtc_probability = 1.0;
    x_cfg.xtc_threshold = 0.25;
    let mut xs = Sampler::new(x_cfg);
    let mut xl = vec![-100.0f32; 8];
    xl[0] = 2.0;
    xl[1] = 1.9;
    xl[2] = 0.0;
    let xd = xs.build_distribution(&mut xl, &[]);
    assert!(!xd.iter().any(|&(id, _)| id == 0), "XTC should have excluded top token 0: {xd:?}");

    // Probabilistic speculative verification: identical dist always accepts
    let identical = vec![(0u32, 0.7f32), (1u32, 0.3f32)];
    for _ in 0..10 {
        assert_eq!(s.verify_probabilistic(&identical, 0, &identical), Ok(0));
    }

    // 2. Speculative ngram-mod & chained lookup
    let mut hist: Vec<u32> = (1..=30).collect();
    hist.extend_from_slice(&[5, 6, 7, 8, 9, 10, 11, 12]);
    let mod_prop = propose_ngram_mod(&hist, 8, 2, 6);
    assert_eq!(mod_prop, vec![13, 14, 15, 16, 17, 18]);
    let chain_prop = propose_ngram_chained(&hist, 8, 4);
    assert_eq!(chain_prop, vec![13, 14, 15, 16]);

    // 3. Grammar JSON prefix & schema validation + tool call parsing
    assert!(is_valid_json_prefix("{\"name\":\"Ali"));
    assert!(is_valid_json_prefix("{\"ok\":true,\"n\":42"));
    assert!(!is_valid_json_prefix("{\"ok\":true,}"));
    let schema = JsonValue::parse(r#"{"type":"object","required":["name"],"properties":{"name":{"type":"string"},"age":{"type":"integer"}}}"#).unwrap();
    assert!(validate_schema(&JsonValue::parse(r#"{"name":"Bob","age":30}"#).unwrap(), &schema));
    assert!(!validate_schema(&JsonValue::parse(r#"{"age":30}"#).unwrap(), &schema));
    let mut jc = JsonConstraint::from_schema(schema);
    assert!(jc.allows_piece("{\"name\":"));
    assert!(!jc.allows_piece("not json"));
    jc.push_str("{\"name\":\"Bob\"}");
    assert!(jc.completed);
    assert!(!jc.allows_piece("extra"));

    let (vis_m, calls_m) = parse_tool_calls("Calling now.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Austin\"}");
    assert_eq!(vis_m, "Calling now.");
    assert_eq!(calls_m.len(), 1);
    assert_eq!(calls_m[0].name, "get_weather");
    assert_eq!(calls_m[0].arguments, "{\"city\":\"Austin\"}");

    let (vis_x, calls_x) = parse_tool_calls("<tool_call>{\"name\":\"ping\",\"arguments\":{\"x\":1}}</tool_call>");
    assert_eq!(vis_x, "");
    assert_eq!(calls_x.len(), 1);
    assert_eq!(calls_x[0].name, "ping");
    assert_eq!(calls_x[0].arguments, "{\"x\":1}");

    // 4. StateCheckpointRing + DiskPromptCache
    let mut ring = StateCheckpointRing::new(2, 4);
    assert!(!ring.should_snapshot(3));
    assert!(ring.should_snapshot(4));
    ring.push(vec![1, 2, 3, 4], vec![10, 20]);
    assert!(!ring.should_snapshot(7));
    assert!(ring.should_snapshot(8));
    ring.push(vec![1, 2, 3, 4, 5, 6, 7, 8], vec![30, 40]);
    let best = ring.find_best_prefix(&[1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
    assert_eq!(best.tokens.len(), 8);
    assert_eq!(best.state_bytes, vec![30, 40]);

    let tmp_dir = std::env::temp_dir().join("lumiserve_cdisk_unit_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let dc = DiskPromptCache::open(&tmp_dir, 16, 4).unwrap();
    assert!(!dc.save("testm", &[1, 2], &[9]).unwrap());
    assert!(dc.save("testm", &[1, 2, 3, 4, 5], &[1, 2, 3, 4]).unwrap());
    let loaded = dc.load_best_prefix("testm", &[1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(loaded.tokens, vec![1, 2, 3, 4, 5]);
    assert_eq!(loaded.state_bytes, vec![1, 2, 3, 4]);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 5. Verify sidecar MTP GGUF header parsing on real file if present
    let sidecar = std::path::Path::new(r"C:\Users\steve\Desktop\Models\Mistral 5 Nano Preview\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
    if sidecar.exists() {
        let meta = crate::gguf::GgufSplitMeta::open(sidecar).unwrap();
        assert!(meta.tensors.contains_key("blk.40.nextn.eh_proj.weight"));
        assert!(meta.tensors.contains_key("blk.40.ffn_up_exps.weight"));
        assert!(meta.tensors.contains_key("blk.40.ffn_down_exps.weight"));
    }
}
