#include "common.cuh"

// Helper: quantize 32 values held by a warp (1 float per lane) into 1 block_q8_1
__device__ __forceinline__ void warp_store_q8_1(float v, block_q8_1* dst_blk, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int sumi = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumi += __shfl_xor_sync(0xffffffffu, sumi, offset);
    }
    dst_blk->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst_blk->ds = make_float2(d, d * (float)sumi);
    }
}

// ============================================================================
// 1. HC Init Repeat: emb [B, D] -> res_hc [B, HC, D]
// ============================================================================
extern "C" __global__ void qwen4_hc_init_repeat(
    const float* __restrict__ emb,
    float* __restrict__ res_hc,
    int D,
    int HC,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HC * D;
    if (idx >= total) return;
    int d = idx % D;
    int b = idx / (HC * D);
    res_hc[idx] = emb[(size_t)b * D + d];
}

// ============================================================================
// 2. HC Pre-Norm + Direct Q8_1 Quantize
//    res_hc [B, HC, D], w_norm [HC, D] -> xn_f32 [B, HC*D], xn_q8 [B, HC*D/32]
//    Grid: (HC, B), Block: (256)
// ============================================================================
extern "C" __global__ void qwen4_hc_pre_norm_q8_1(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_f32,
    block_q8_1* __restrict__ xn_q8,
    int D,
    int HC,
    float eps
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* x = res_hc + ((size_t)b * HC + s) * D;
    const float* w = w_norm + (size_t)s * D;
    float* out_f = xn_f32 + ((size_t)b * HC + s) * D;
    block_q8_1* out_q = xn_q8 ? (xn_q8 + ((size_t)b * HC + s) * (D >> 5)) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += s_buf[i];
        s_buf[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_buf[0];

    int n_blocks = D >> 5;
    for (int blk = warp; blk < n_blocks; blk += nwarps) {
        int i = (blk << 5) + lane;
        float v = x[i] * inv_rms * w[i];
        out_f[i] = v;
        if (out_q != nullptr) {
            warp_store_q8_1(v, out_q + blk, lane);
        }
    }
}

// ============================================================================
// 3. HC Split (1/HC) + SiLU + Direct Q8_1 Quantize of low-rank vector
//    lo_inject [B, out_dim] where out_dim = hc_lr + (has_inject ? HC : 0)
//    -> lo_q8 [B, hc_lr/32], optionally inject_out [B, HC]
//    Grid: (B), Block: (256)  (supports hc_lr multiple of 32, e.g., 256)
// ============================================================================
extern "C" __global__ void qwen4_hc_split_silu_q8_1(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_f32,
    block_q8_1* __restrict__ lo_q8,
    float* __restrict__ inject_out,
    int hc_lr,
    int HC,
    int has_inject
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    int out_dim = hc_lr + (has_inject ? HC : 0);
    const float* src = lo_inject + (size_t)b * out_dim;
    float inv_hc = 1.0f / (float)HC;

    if (has_inject && inject_out != nullptr && tid < HC) {
        inject_out[(size_t)b * HC + tid] = src[hc_lr + tid] * inv_hc;
    }

    float* dst_f = lo_f32 ? (lo_f32 + (size_t)b * hc_lr) : nullptr;
    block_q8_1* dst_q = lo_q8 + (size_t)b * (hc_lr >> 5);
    int n_blocks = hc_lr >> 5;
    for (int blk = warp; blk < n_blocks; blk += nwarps) {
        int i = (blk << 5) + lane;
        float v = src[i] * inv_hc;
        float silu = v / (1.0f + expf(-v));
        if (dst_f != nullptr) {
            dst_f[i] = silu;
        }
        warp_store_q8_1(silu, dst_q + blk, lane);
    }
}

// ============================================================================
// 4. HC Mix + Optional Direct Q8_1 Quantize
//    mixed[b, d] = (1/HC) * sum_{s=0..HC-1} xn[b, s, d] * sigmoid(gate[b, s, d])
//    Grid: (D / 256, B), Block: (256)
// ============================================================================
extern "C" __global__ void qwen4_hc_mix_q8_1(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed_f32,
    block_q8_1* __restrict__ mixed_q8,
    int D,
    int HC
) {
    int b = blockIdx.y;
    int blk_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int d = (blk_idx << 5) + lane;
    if (d >= D) return;

    const float* xb = xn + (size_t)b * HC * D + d;
    const float* gb = gate + (size_t)b * HC * D + d;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < HC) {
            float g = gb[(size_t)s * D];
            float sig = 1.0f / (1.0f + expf(-g));
            sum = fmaf(xb[(size_t)s * D], sig, sum);
        }
    }
    float val = sum * (1.0f / (float)HC);
    if (mixed_f32 != nullptr) {
        mixed_f32[(size_t)b * D + d] = val;
    }
    if (mixed_q8 != nullptr) {
        warp_store_q8_1(val, mixed_q8 + (size_t)b * (D >> 5) + blk_idx, lane);
    }
}

// ============================================================================
// 5. HC Post Combine: res_hc[b, s, d] += 2 * sigmoid(inject[b, s]) * block_out[b, d]
// ============================================================================
extern "C" __global__ void qwen4_hc_post_combine(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int D,
    int HC,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * HC * D;
    if (idx >= total) return;
    int d = idx % D;
    int bs = idx / D;
    int b = bs / HC;
    float w = 2.0f / (1.0f + expf(-inject[bs]));
    res_hc[idx] = fmaf(w, block_out[(size_t)b * D + d], res_hc[idx]);
}

// ============================================================================
// 6. Deinterleave Q & Output Gate: q_full [B, H, 2*HD] -> q [B, H, HD], gate [B, H, HD]
// ============================================================================
extern "C" __global__ void qwen4_q_gate_deinterleave(
    const float* __restrict__ q_full,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int H,
    int HD,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * HD;
    if (idx >= total) return;
    int d = idx % HD;
    int bh = idx / HD;
    const float* src = q_full + (size_t)bh * (2 * HD);
    q_out[idx] = src[d];
    gate_out[idx] = src[HD + d];
}

// ============================================================================
// 7. GDN Causal Depthwise Conv1d (kern=4, hist=3, C=8192) + SiLU
//    Reads qkv from qkv_z [B, qkvz_stride] (first C floats of each row).
//    When commit == 1: updates conv_state [3, C] in-place.
//    When commit == 0: writes [old_state(3) | qkv(B)] to pending_buf without modifying conv_state!
// ============================================================================
extern "C" __global__ void qwen4_ssm_conv1d_silu(
    const float* __restrict__ qkv_z,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ pending_buf,
    float* __restrict__ conv_out,
    int C,
    int qkvz_stride,
    int B,
    int commit
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float h0 = conv_state[0 * (size_t)C + c];
    float h1 = conv_state[1 * (size_t)C + c];
    float h2 = conv_state[2 * (size_t)C + c];

    if (!commit && pending_buf != nullptr) {
        pending_buf[0 * (size_t)C + c] = h0;
        pending_buf[1 * (size_t)C + c] = h1;
        pending_buf[2 * (size_t)C + c] = h2;
    }

    float w0 = conv_w[(size_t)c * 4 + 0];
    float w1 = conv_w[(size_t)c * 4 + 1];
    float w2 = conv_w[(size_t)c * 4 + 2];
    float w3 = conv_w[(size_t)c * 4 + 3];

    for (int t = 0; t < B; ++t) {
        float x = qkv_z[(size_t)t * qkvz_stride + c];
        if (!commit && pending_buf != nullptr) {
            pending_buf[(size_t)(3 + t) * C + c] = x;
        }
        float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[(size_t)t * C + c] = y / (1.0f + expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if (commit) {
        conv_state[0 * (size_t)C + c] = h0;
        conv_state[1 * (size_t)C + c] = h1;
        conv_state[2 * (size_t)C + c] = h2;
    }
}

// Generic rollback commit for both GDN conv (hist=3) and PLE dilated conv (hist=9)
extern "C" __global__ void qwen4_conv_commit(
    float* __restrict__ conv_state,
    const float* __restrict__ pending_buf,
    int n_accepted,
    int hist,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hist * C;
    if (idx >= total) return;
    int h = idx / C;
    int c = idx % C;
    conv_state[idx] = pending_buf[(size_t)(n_accepted + h) * C + c];
}

// ============================================================================
// 8. Gated DeltaNet Recurrent Attention (S_v = 128, H_k = 16, H_v = 32)
//    Exact match to llama.cpp gated_delta_net_cuda with fused L2-norm & gate prologue
//    and zero-copy speculative rollback (pending buffers only 24 KB/layer!).
//    Grid: (H_v, 1, 128 / 16 = 8), Block: (32, 4, 1) -> 4 cols/warp, 16 cols/CTA!
//    State layout: state[h][col][i] (row-major by col, contiguous i=0..127 -> coalesced!)
// ============================================================================
__device__ __forceinline__ float gdn_rms_scale_128(const float* row, int lane, float eps) {
    float4 x = ((const float4*)row)[lane];
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
    }
    return rsqrtf(ss + eps); // exact match to llama.cpp build_gdn_l2_norm: rms_norm(x, eps/128) / sqrt(128)
}

extern "C" __global__ void __launch_bounds__(128, 4) qwen4_gated_delta_net_step(
    const float* __restrict__ conv_out,  // [B, 8192]: Q(2048) | K(2048) | V(4096)
    const float* __restrict__ ba,        // [B, 64]:   beta(32) | alpha(32)
    const float* __restrict__ ssm_dt,    // [32]
    const float* __restrict__ ssm_a,     // [32]
    float* __restrict__ state,           // [32, 128, 128] (transposed: S[h][col][i])
    float* __restrict__ pend_k,          // [MAX_B, 16, 128] (used when commit == 0)
    float* __restrict__ pend_v,          // [MAX_B, 32, 128]
    float* __restrict__ pend_gb,         // [MAX_B, 2, 32]   (g_log[32], beta[32])
    float* __restrict__ out,             // [B, 32, 128]
    int H_k,
    int H_v,
    int B,
    float eps,
    int commit
) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8; // 32 / 4
    constexpr int rows_per_lane = 16; // 128 / 8
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    int h = blockIdx.x;
    int lane = threadIdx.x;
    int col_in_warp = lane >> 3;
    int lane_in_col = lane & 7;
    int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;
    int iq = h % H_k;

    float* st_col = state + ((size_t)h * S_v + col) * S_v;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    int q_dim = H_k * S_v;
    int conv_stride = 2 * q_dim + H_v * S_v;
    float dt_h = ssm_dt[h];
    float a_h  = ssm_a[h];

    for (int t = 0; t < B; ++t) {
        const float* row = conv_out + (size_t)t * conv_stride;
        const float* q_t = row + (size_t)iq * S_v;
        const float* k_t = row + q_dim + (size_t)iq * S_v;
        const float* v_t = row + 2 * q_dim + (size_t)h * S_v;

        float scale_k = gdn_rms_scale_128(k_t, lane, eps);
        float scale_q = gdn_rms_scale_128(q_t, lane, eps);

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i] * scale_k;
            q_reg[r] = q_t[i] * scale_q;
        }

        const float* ba_t = ba + (size_t)t * (2 * H_v);
        float beta_val = 1.0f / (1.0f + expf(-ba_t[h]));
        float alpha = ba_t[H_v + h] + dt_h;
        float g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * a_h;
        float g_val = expf(g_log);
        float v_col = v_t[col];

        // Save pending normalized inputs when verifying speculatively (zero state overwrite!)
        if (!commit && pend_k != nullptr) {
            bool first_col_blk = (blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0);
            if (first_col_blk && h < H_k) {
                float* dk = pend_k + ((size_t)t * H_k + h) * S_v;
                #pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                }
            }
            if (lane_in_col == 0) {
                pend_v[((size_t)t * H_v + h) * S_v + col] = v_col;
                if (first_col_blk) {
                    pend_gb[((size_t)t * 2 + 0) * H_v + h] = g_log;
                    pend_gb[((size_t)t * 2 + 1) * H_v + h] = beta_val;
                }
            }
        }

        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
        }
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, offset);
        }

        float delta_col = (v_col - g_val * kv_shard) * beta_val;

        float attn_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(g_val, s_shard[r], k_reg[r] * delta_col);
            attn_partial = fmaf(s_shard[r], q_reg[r], attn_partial);
        }
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, offset);
        }

        if (lane_in_col == 0) {
            out[((size_t)t * H_v + h) * S_v + col] = attn_partial * inv_sqrt_128;
        }
    }

    if (commit) {
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
}

// Replay-commit ONLY the n_accepted pending tokens into committed GDN state in-place!
extern "C" __global__ void __launch_bounds__(128, 4) qwen4_gated_delta_net_commit(
    float* __restrict__ state,
    const float* __restrict__ pend_k,
    const float* __restrict__ pend_v,
    const float* __restrict__ pend_gb,
    int H_k,
    int H_v,
    int n_accepted
) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = 16;

    int h = blockIdx.x;
    int lane = threadIdx.x;
    int col_in_warp = lane >> 3;
    int lane_in_col = lane & 7;
    int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;
    int iq = h % H_k;

    float* st_col = state + ((size_t)h * S_v + col) * S_v;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    for (int t = 0; t < n_accepted; ++t) {
        const float* k_t = pend_k + ((size_t)t * H_k + iq) * S_v;
        float v_col    = pend_v[((size_t)t * H_v + h) * S_v + col];
        float g_val    = expf(pend_gb[((size_t)t * 2 + 0) * H_v + h]);
        float beta_val = pend_gb[((size_t)t * 2 + 1) * H_v + h];

        float k_reg[rows_per_lane];
        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
        }
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            kv_shard += __shfl_xor_sync(0xffffffffu, kv_shard, offset);
        }
        float delta_col = (v_col - g_val * kv_shard) * beta_val;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(g_val, s_shard[r], k_reg[r] * delta_col);
        }
    }

    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

// ============================================================================
// 9. GDN Output RMSNorm * sigmoid(z) + Direct Q8_1 Quantize for ssm_out [4096, 2048]
//    Note: Qwen4 uses SIGMOID(z) gate (not SiLU)!
//    Reads z directly from qkv_z[b * qkvz_stride + z_offset + h * 128 + i] (zero copy!)
//    Grid: (H_v=32, B), Block: (128)
// ============================================================================
extern "C" __global__ void qwen4_ssm_norm_gate_q8_1(
    const float* __restrict__ gdn_out,   // [B, 32, 128]
    const float* __restrict__ ssm_norm,  // [128]
    const float* __restrict__ qkv_z,     // [B, qkvz_stride]
    float* __restrict__ out_f32,         // [B, 4096] (optional)
    block_q8_1* __restrict__ out_q8,     // [B, 128]
    int H_v,
    int qkvz_stride,
    int z_offset,
    float eps
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int lane = tid & 31;
    int warp = tid >> 5;

    int off = (b * H_v + h) * 128 + tid;
    float v = gdn_out[off];
    float ss = warp_reduce_sum(v * v);
    __shared__ float s_buf[4];
    if (lane == 0) s_buf[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3];
        s_buf[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    float z = qkv_z[(size_t)b * qkvz_stride + z_offset + h * 128 + tid];
    float sig_z = 1.0f / (1.0f + expf(-z));
    float y = (v * s_buf[0] * ssm_norm[tid]) * sig_z;
    if (out_f32 != nullptr) {
        out_f32[off] = y;
    }
    if (out_q8 != nullptr) {
        warp_store_q8_1(y, out_q8 + ((size_t)b * H_v + h) * 4 + warp, lane);
    }
}

// ============================================================================
// 10A. PLE Engram Fused Grouped Key/Query Norm + Signed-Sqrt Sigmoid Gate + Conv Norm
//      Grid: (HC=4, B), Block: (256)
// ============================================================================
extern "C" __global__ void qwen4_ple_gate_norm(
    const float* __restrict__ key,       // [B, HC, D]
    const float* __restrict__ res_hc,    // [B, HC, D]
    const float* __restrict__ value,     // [B, D]
    const float* __restrict__ w_nkey,    // [HC, D]
    const float* __restrict__ w_nqry,    // [HC, D]
    const float* __restrict__ w_nconv,   // [HC, D]
    float* __restrict__ gated_out,       // [B, HC, D]
    float* __restrict__ normed_out,      // [B, HC, D]
    int D,
    int HC,
    float eps
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* kb = key    + ((size_t)b * HC + s) * D;
    const float* qb = res_hc + ((size_t)b * HC + s) * D;
    const float* vb = value  + (size_t)b * D;
    const float* wk = w_nkey  + (size_t)s * D;
    const float* wq = w_nqry  + (size_t)s * D;
    const float* wc = w_nconv + (size_t)s * D;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float kv = kb[i], qv = qb[i];
        sk = fmaf(kv, kv, sk);
        sq = fmaf(qv, qv, sq);
    }
    sk = warp_reduce_sum(sk);
    sq = warp_reduce_sum(sq);
    __shared__ float buf_k[8], buf_q[8];
    if (lane == 0) {
        buf_k[warp] = sk;
        buf_q[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < nwarps; ++i) { tk += buf_k[i]; tq += buf_q[i]; }
        buf_k[0] = rsqrtf(tk / (float)D + eps);
        buf_q[0] = rsqrtf(tq / (float)D + eps);
    }
    __syncthreads();
    float inv_k = buf_k[0];
    float inv_q = buf_q[0];

    float dot = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float kn = kb[i] * inv_k * wk[i];
        float qn = qb[i] * inv_q * wq[i];
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) buf_k[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int i = 0; i < nwarps; ++i) td += buf_k[i];
        float s_val = td * rsqrtf((float)D);
        float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
        float mag = sqrtf(fmaxf(fabsf(s_val), 1e-6f));
        buf_k[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
    __syncthreads();
    float gate = buf_k[0];

    float* g_dst = gated_out  + ((size_t)b * HC + s) * D;
    float* n_dst = normed_out + ((size_t)b * HC + s) * D;

    float sg = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float gv = vb[i] * gate;
        g_dst[i] = gv;
        sg = fmaf(gv, gv, sg);
    }
    sg = warp_reduce_sum(sg);
    if (lane == 0) buf_q[warp] = sg;
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f;
        for (int i = 0; i < nwarps; ++i) tg += buf_q[i];
        buf_q[0] = rsqrtf(tg / (float)D + eps);
    }
    __syncthreads();
    float inv_g = buf_q[0];

    for (int i = tid; i < D; i += blockDim.x) {
        n_dst[i] = g_dst[i] * inv_g * wc[i];
    }
}

// ============================================================================
// 10B. PLE Dilated Causal Depthwise Conv1d (kern=4, dil=3, hist=9, C=8192) + SiLU + Residual Add
//      res_hc[t, c] += gated[t, c] + SiLU(sum_{k=0..3} w[c*4+k] * frame[9 + t - (3-k)*3])
// ============================================================================
extern "C" __global__ void qwen4_ple_dilated_conv_add(
    const float* __restrict__ normed,      // [B, C]
    const float* __restrict__ gated,       // [B, C]
    const float* __restrict__ ple_conv_w,  // [C, 4] F32 (pre-converted from F16 at load!)
    float* __restrict__ ple_state,         // [9, C]
    float* __restrict__ ple_pending,       // [9 + MAX_B, C]
    float* __restrict__ res_hc,            // [B, C] in-place updated
    int C,
    int B,
    int commit
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        h[i] = ple_state[(size_t)i * C + c];
        if (!commit && ple_pending != nullptr) {
            ple_pending[(size_t)i * C + c] = h[i];
        }
    }

    float w0 = ple_conv_w[(size_t)c * 4 + 0];
    float w1 = ple_conv_w[(size_t)c * 4 + 1];
    float w2 = ple_conv_w[(size_t)c * 4 + 2];
    float w3 = ple_conv_w[(size_t)c * 4 + 3];

    for (int t = 0; t < B; ++t) {
        float x = normed[(size_t)t * C + c];
        if (!commit && ple_pending != nullptr) {
            ple_pending[(size_t)(9 + t) * C + c] = x;
        }
        // Dilated by 3: t-9 -> h[0], t-6 -> h[3], t-3 -> h[6], t -> x
        float y = fmaf(w0, h[0], fmaf(w1, h[3], fmaf(w2, h[6], w3 * x)));
        float conv_silu = y / (1.0f + expf(-y));
        res_hc[(size_t)t * C + c] += gated[(size_t)t * C + c] + conv_silu;
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;
    }

    if (commit) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            ple_state[(size_t)i * C + c] = h[i];
        }
    }
}

// ============================================================================
// 11. Shared Expert Gated Add: dst[b, d] += sigmoid(dot(w_gate, cur[b])) * shexp_out[b, d]
//     Grid: (B), Block: (256)
// ============================================================================
extern "C" __global__ void qwen4_shexp_gate_add(
    const float* __restrict__ cur,
    const float* __restrict__ w_gate_inp_shexp,
    const float* __restrict__ shexp_out,
    float* __restrict__ dst,
    int D
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* cb = cur + (size_t)b * D;
    float dot = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        dot = fmaf(cb[i], w_gate_inp_shexp[i], dot);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += s_buf[i];
        s_buf[0] = 1.0f / (1.0f + expf(-tot));
    }
    __syncthreads();
    float gate = s_buf[0];

    const float* sb = shexp_out + (size_t)b * D;
    float* db = dst + (size_t)b * D;
    for (int i = tid; i < D; i += blockDim.x) {
        db[i] = fmaf(gate, sb[i], db[i]);
    }
}

// ============================================================================
// 12. MTP blk.40 [enorm(e) ; hnorm(h)_s] -> Q8_1 [B * HC, 2*D / 32]
//     Note: hnorm uses ONE RMS over all HC*D floats (NOT per-stream!), matching llama.cpp!
//     Grid: (B), Block: (256)
// ============================================================================
extern "C" __global__ void qwen4_mtp_eh_concat_q8_1(
    const float* __restrict__ tok_emb,   // [B, D]
    const float* __restrict__ h_hc,      // [B, HC * D]
    const float* __restrict__ w_enorm,   // [D]
    const float* __restrict__ w_hnorm,   // [HC * D]
    block_q8_1* __restrict__ eh_q8,      // [B * HC, 2 * D / 32]
    int D,
    int HC,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* eb = tok_emb + (size_t)b * D;
    const float* hb = h_hc + (size_t)b * HC * D;
    int hc_dim = HC * D;

    float se = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = eb[i];
        se = fmaf(v, v, se);
    }
    float sh = 0.0f;
    for (int i = tid; i < hc_dim; i += blockDim.x) {
        float v = hb[i];
        sh = fmaf(v, v, sh);
    }
    se = warp_reduce_sum(se);
    sh = warp_reduce_sum(sh);
    __shared__ float buf_e[8], buf_h[8];
    if (lane == 0) {
        buf_e[warp] = se;
        buf_h[warp] = sh;
    }
    __syncthreads();
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (int i = 0; i < nwarps; ++i) { te += buf_e[i]; th += buf_h[i]; }
        buf_e[0] = rsqrtf(te / (float)D + eps);
        buf_h[0] = rsqrtf(th / (float)hc_dim + eps);
    }
    __syncthreads();
    float inv_e = buf_e[0];
    float inv_h = buf_h[0];

    int d_blks = D >> 5;
    int row_blks = d_blks * 2;
    for (int s = 0; s < HC; ++s) {
        block_q8_1* row_q = eh_q8 + ((size_t)b * HC + s) * row_blks;
        const float* hs = hb + (size_t)s * D;
        const float* wh = w_hnorm + (size_t)s * D;
        for (int blk = warp; blk < d_blks; blk += nwarps) {
            int i = (blk << 5) + lane;
            float ev = eb[i] * inv_e * w_enorm[i];
            warp_store_q8_1(ev, row_q + blk, lane);
            float hv = hs[i] * inv_h * wh[i];
            warp_store_q8_1(hv, row_q + d_blks + blk, lane);
        }
    }
}

// ============================================================================
// 13. Batched Argmax + Exact Softmax Top-1 Probability (for Confidence-Gated MTP!)
//     Computes argmax_id AND p_top1 = 1 / sum(exp(x - max)) on GPU (8 bytes D2H!)
//     Grid: (B), Block: (256)
// ============================================================================
extern "C" __global__ void qwen4_argmax_prob_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_idx,
    float* __restrict__ out_prob,
    int n
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* row = logits + (size_t)b * n;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv) { bv = sv[w]; bi = si[w]; }
        }
        sv[0] = bv;
        si[0] = bi;
    }
    __syncthreads();
    float max_v = sv[0];
    int max_i = si[0];

    float sum_exp = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float diff = row[i] - max_v;
        if (diff > -20.0f) sum_exp += expf(diff);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    if (lane == 0) sv[warp] = sum_exp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sv[w];
        out_idx[b] = max_i;
        out_prob[b] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
}

// ============================================================================
// 14. Qwen4 HC Stream Mean -> Packed DFlash2 Target Features
//     dst[b, slot_idx, d] = (1/HC) * sum_{s=0..HC-1} res_hc[b, s, d]
//     Grid: (ceil(D/256), B, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void qwen4_hc_stream_mean_pack(
    const float* __restrict__ res_hc,
    float* __restrict__ dst,
    int D,
    int HC,
    int slot_idx,
    int n_taps
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= D) return;
    const float* base = res_hc + (size_t)b * HC * D + d;
    float sum = 0.0f;
    for (int s = 0; s < HC; ++s) {
        sum += base[(size_t)s * D];
    }
    dst[((size_t)b * n_taps + slot_idx) * D + d] = sum / (float)HC;
}

// ============================================================================
// 15. DFlash2 Grouped Dynamic Causal Conv1d + Optional Fused Q8_1 Quantize
//     x: [B, D], dyn: [B, 2, K, G], base: [2, K, D]
//     out[t, c] = sum_{tap=0..K-1, t>=tap} (base[side, tap, c] + dyn[t, side, tap, c/group_size]) * x[t-tap, c]
//     Grid: (D/32, B, 1), Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ void dflash2_grouped_dyn_conv(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8,
    int D,
    int K,
    int group_size,
    int side
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int c = (blk << 5) + lane;
    if (c >= D) return;

    int G = D / group_size;
    int g = c / group_size;
    const float* dyn_row = dyn + (size_t)b * (2 * K * G) + (size_t)(side * K) * G;
    const float* base_side = base + (size_t)(side * K) * D;

    float acc = 0.0f;
    for (int tap = 0; tap < K; ++tap) {
        int prev_b = b - tap;
        if (prev_b >= 0) {
            float w = base_side[(size_t)tap * D + c] + dyn_row[(size_t)tap * G + g];
            acc = fmaf(w, x[(size_t)prev_b * D + c], acc);
        }
    }
    if (out_f32 != nullptr) {
        out_f32[(size_t)b * D + c] = acc;
    }
    if (out_q8 != nullptr) {
        warp_store_q8_1(acc, out_q8 + (size_t)b * (D >> 5) + blk, lane);
    }
}

// ============================================================================
// 16. DFlash2 Exact Single-Pass Top-16 (Token ID + Logit) on GPU
//     100% mathematically exact Top-16 over vocab_size in 1 coalesced DRAM pass!
//     Grid: (B, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void dflash2_topk16_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int n
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* row = logits + (size_t)b * n;

    float tv[16];
    int ti[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        tv[k] = -1e30f;
        ti[k] = 0;
    }

    for (int i = tid; i < n; i += blockDim.x) {
        float v = row[i];
        if (v > tv[15]) {
            int pos = 15;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int st[8];
    __shared__ int winner_tid;

    int head = 0;
    for (int k = 0; k < 16; ++k) {
        float cur_v = (head < 16) ? tv[head] : -1e30f;
        int cur_i = (head < 16) ? ti[head] : 0;
        int cur_t = tid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, cur_v, off);
            int oi = __shfl_down_sync(0xffffffffu, cur_i, off);
            int ot = __shfl_down_sync(0xffffffffu, cur_t, off);
            if (ov > cur_v || (ov == cur_v && oi < cur_i)) {
                cur_v = ov; cur_i = oi; cur_t = ot;
            }
        }
        if (lane == 0) {
            sv[warp] = cur_v;
            si[warp] = cur_i;
            st[warp] = cur_t;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sv[0]; int bi = si[0]; int bt = st[0];
            for (int w = 1; w < 8; ++w) {
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                    bv = sv[w]; bi = si[w]; bt = st[w];
                }
            }
            out_vals[(size_t)b * 16 + k] = bv;
            out_ids[(size_t)b * 16 + k] = bi;
            winner_tid = bt;
        }
        __syncthreads();
        if (tid == winner_tid) {
            ++head;
        }
    }
}

// ============================================================================
// 16. Shared-Memory Tiled Single-Expert Quantized GEMM for Qwen4 Long Prefill
//     64x32x32 tiles with 4x4 register outer-product FMA (128 threads/CTA).
//     Supports Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8), Q2_K(10), Q3_K(11),
//     Q4_0(2), Q5_0(6), BF16(30), F16(1).
// ============================================================================
template <int FixedTy>
__device__ __forceinline__ void q4_dequant_tile32(
    const void* __restrict__ W,
    int runtime_ty,
    int row,
    int K,
    int blk32,
    int w_r,
    int w_h, // 0 -> k=0..15, 1 -> k=16..31
    float (&s_W)[32][65]
) {
    const int ty = (FixedTy >= 0) ? FixedTy : runtime_ty;
    int j0 = w_h << 4;
    if (ty == 12) { // Q4_K
        int kblk = blk32 >> 3;
        int sb = blk32 & 7;
        int nb_k = K >> 8;
        const block_q4_K* wb = ((const block_q4_K*)W) + (size_t)row * nb_k + kblk;
        uint8_t sc, mn;
        get_scale_min_k4(sb, wb->scales, &sc, &mn);
        float d = __half2float(wb->d) * (float)sc;
        float dm = __half2float(wb->dmin) * (float)mn;
        const uint8_t* q = wb->qs + (sb >> 1) * 32 + j0;
        int odd = sb & 1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = __ldg(q + j);
            int qv = odd ? (b >> 4) : (b & 0x0F);
            s_W[j0 + j][w_r] = fmaf(d, (float)qv, -dm);
        }
    } else if (ty == 13) { // Q5_K
        int kblk = blk32 >> 3;
        int sb = blk32 & 7;
        int nb_k = K >> 8;
        const block_q5_K* wb = ((const block_q5_K*)W) + (size_t)row * nb_k + kblk;
        uint8_t sc, mn;
        get_scale_min_k4(sb, wb->scales, &sc, &mn);
        float d = __half2float(wb->d) * (float)sc;
        float dm = __half2float(wb->dmin) * (float)mn;
        const uint8_t* q = wb->qs + (sb >> 1) * 32 + j0;
        const uint8_t* qh = wb->qh + j0;
        int odd = sb & 1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = __ldg(q + j);
            uint8_t hb = __ldg(qh + j);
            int lo = odd ? (b >> 4) : (b & 0x0F);
            int qv = lo | (((hb >> sb) & 1) << 4);
            s_W[j0 + j][w_r] = fmaf(d, (float)qv, -dm);
        }
    } else if (ty == 14) { // Q6_K
        int kblk = blk32 >> 3;
        int sb = blk32 & 7;
        int nb_k = K >> 8;
        int half_idx = sb >> 2;
        int part = sb & 3;
        const block_q6_K* wb = ((const block_q6_K*)W) + (size_t)row * nb_k + kblk;
        float d = __half2float(wb->d);
        float d_sc = d * (float)wb->scales[half_idx * 8 + part * 2 + w_h];
        const uint8_t* ql = wb->ql + half_idx * 64 + ((part & 1) ? 32 : 0) + j0;
        const uint8_t* qh = wb->qh + half_idx * 32 + j0;
        int qh_sh = part * 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t bl = __ldg(ql + j);
            uint8_t bh = __ldg(qh + j);
            int lo = (part >= 2) ? (bl >> 4) : (bl & 0x0F);
            int hi = (bh >> qh_sh) & 3;
            s_W[j0 + j][w_r] = d_sc * (float)((lo | (hi << 4)) - 32);
        }
    } else if (ty == 8) { // Q8_0
        int nb32 = K >> 5;
        const block_q8_0* wb = ((const block_q8_0*)W) + (size_t)row * nb32 + blk32;
        float d = __half2float(wb->d);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_W[j0 + j][w_r] = d * (float)wb->qs[j0 + j];
        }
    } else if (ty == 2) { // Q4_0
        int nb32 = K >> 5;
        const block_q4_0* wb = ((const block_q4_0*)W) + (size_t)row * nb32 + blk32;
        float d = __half2float(wb->d);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = __ldg(wb->qs + j);
            int qv = (w_h ? (b >> 4) : (b & 0x0F)) - 8;
            s_W[j0 + j][w_r] = d * (float)qv;
        }
    } else if (ty == 6) { // Q5_0
        int nb32 = K >> 5;
        const block_q5_0* wb = ((const block_q5_0*)W) + (size_t)row * nb32 + blk32;
        float d = __half2float(wb->d);
        uint32_t qh = load_u32_unaligned(wb->qh);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = __ldg(wb->qs + j);
            int lo = w_h ? (b >> 4) : (b & 0x0F);
            int bit = (qh >> (j0 + j)) & 1;
            s_W[j0 + j][w_r] = d * (float)((lo | (bit << 4)) - 16);
        }
    } else if (ty == 10) { // Q2_K
        int kblk = blk32 >> 3;
        int sb = blk32 & 7;
        int nb_k = K >> 8;
        int half_idx = sb >> 2;
        int part = sb & 3;
        const block_q2_K* wb = ((const block_q2_K*)W) + (size_t)row * nb_k + kblk;
        uint8_t sc = wb->scales[sb * 2 + w_h];
        float dl = __half2float(wb->d) * (float)(sc & 0x0F);
        float ml = __half2float(wb->dmin) * (float)(sc >> 4);
        const uint8_t* q = wb->qs + half_idx * 32 + j0;
        int sh = part * 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_W[j0 + j][w_r] = fmaf(dl, (float)((__ldg(q + j) >> sh) & 3), -ml);
        }
    } else if (ty == 11) { // Q3_K
        int kblk = blk32 >> 3;
        int sb = blk32 & 7;
        int nb_k = K >> 8;
        int half_idx = sb >> 2;
        int part = sb & 3;
        const block_q3_K* wb = ((const block_q3_K*)W) + (size_t)row * nb_k + kblk;
        int sc_idx = sb * 2 + w_h;
        uint32_t a0 = load_u32_unaligned(wb->scales + 0);
        uint32_t a1 = load_u32_unaligned(wb->scales + 4);
        uint32_t tmp = load_u32_unaligned(wb->scales + 8);
        uint32_t u = (sc_idx < 4) ? ((a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4))
                   : (sc_idx < 8) ? ((a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4))
                   : (sc_idx < 12) ? (((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4))
                                   : (((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4));
        int sc_val = (int)((u >> ((sc_idx & 3) * 8)) & 0xFFu) - 32;
        float dl = __half2float(wb->d) * (float)sc_val;
        const uint8_t* q = wb->qs + half_idx * 32 + j0;
        const uint8_t* hm = wb->hmask + j0;
        int sh = part * 2;
        uint8_t m = (uint8_t)(1u << sb);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int qv = (int)((__ldg(q + j) >> sh) & 3) - ((__ldg(hm + j) & m) ? 0 : 4);
            s_W[j0 + j][w_r] = dl * (float)qv;
        }
    } else if (ty == 30) { // BF16
        const uint16_t* wp = ((const uint16_t*)W) + (size_t)row * K + (blk32 << 5) + j0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_W[j0 + j][w_r] = bf16_to_fp32(__ldg(wp + j));
        }
    } else { // F16
        const __half* wp = ((const __half*)W) + (size_t)row * K + (blk32 << 5) + j0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            s_W[j0 + j][w_r] = __half2float(__ldg(wp + j));
        }
    }
}

template <int FixedTy>
__device__ __forceinline__ void q4_expert_gemm_loop(
    const void* __restrict__ W,
    int runtime_ty,
    const float* __restrict__ X_in,
    const int* __restrict__ s_ti, // if non-null, gathers X_in[s_ti[c]]; else reads X_in[m0 + c]
    int n0,
    int m0,
    int N,
    int K,
    int M,
    int tid,
    int r_base,
    int c_base,
    float (&s_W)[32][65],
    float (&s_X)[32][33],
    float (&acc)[4][4]
) {
    int nb32 = K >> 5;
    int w_r = tid >> 1;    // 0..63
    int w_h = tid & 1;     // 0 or 1
    int x_k = tid & 31;    // 0..31 (coalesced)
    int x_c0 = tid >> 5;   // 0..3

    for (int blk = 0; blk < nb32; ++blk) {
        if (n0 + w_r < N) {
            q4_dequant_tile32<FixedTy>(W, runtime_ty, n0 + w_r, K, blk, w_r, w_h, s_W);
        } else {
            int j0 = w_h << 4;
            #pragma unroll
            for (int j = 0; j < 16; ++j) s_W[j0 + j][w_r] = 0.0f;
        }

        int base_k = blk << 5;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = x_c0 + (u << 2);
            if (m0 + c < M) {
                int row_x = (s_ti != nullptr) ? s_ti[c] : (m0 + c);
                s_X[x_k][c] = __ldg(X_in + (size_t)row_x * K + base_k + x_k);
            } else {
                s_X[x_k][c] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float w0 = s_W[k][r_base + 0];
            float w1 = s_W[k][r_base + 1];
            float w2 = s_W[k][r_base + 2];
            float w3 = s_W[k][r_base + 3];
            float x0 = s_X[k][c_base + 0];
            float x1 = s_X[k][c_base + 1];
            float x2 = s_X[k][c_base + 2];
            float x3 = s_X[k][c_base + 3];
            acc[0][0] = fmaf(w0, x0, acc[0][0]); acc[0][1] = fmaf(w0, x1, acc[0][1]); acc[0][2] = fmaf(w0, x2, acc[0][2]); acc[0][3] = fmaf(w0, x3, acc[0][3]);
            acc[1][0] = fmaf(w1, x0, acc[1][0]); acc[1][1] = fmaf(w1, x1, acc[1][1]); acc[1][2] = fmaf(w1, x2, acc[1][2]); acc[1][3] = fmaf(w1, x3, acc[1][3]);
            acc[2][0] = fmaf(w2, x0, acc[2][0]); acc[2][1] = fmaf(w2, x1, acc[2][1]); acc[2][2] = fmaf(w2, x2, acc[2][2]); acc[2][3] = fmaf(w2, x3, acc[2][3]);
            acc[3][0] = fmaf(w3, x0, acc[3][0]); acc[3][1] = fmaf(w3, x1, acc[3][1]); acc[3][2] = fmaf(w3, x2, acc[3][2]); acc[3][3] = fmaf(w3, x3, acc[3][3]);
        }
        __syncthreads();
    }
}

// Gather-input single-expert quantized GEMM:
//   If gate_in == nullptr: Y_out[m, r] = dot(W[r, :], X_in[tok_idx[m], :])
//   If gate_in != nullptr: Y_out[m, r] = silu(gate_in[m, r]) * dot(W[r, :], X_in[tok_idx[m], :])
// Grid: ((N + 63) / 64, (M + 31) / 32), Block: (128)
extern "C" __global__ void __launch_bounds__(128, 4) qwen4_expert_gemm_gather(
    const void* __restrict__ W,
    int w_ty,
    const float* __restrict__ X_in,
    const int* __restrict__ tok_idx,
    const float* __restrict__ gate_in, // optional: if non-null, applies silu(gate_in) * up_acc!
    float* __restrict__ Y_out,
    int N,
    int K,
    int M
) {
    int tid = threadIdx.x;
    int tx = tid & 7;
    int ty = tid >> 3;
    int n0 = blockIdx.x << 6;
    int m0 = blockIdx.y << 5;
    if (n0 >= N || m0 >= M) return;

    __shared__ float s_W[32][65];
    __shared__ float s_X[32][33];
    __shared__ int s_ti[32];

    if (tid < 32) {
        s_ti[tid] = (m0 + tid < M) ? tok_idx[m0 + tid] : 0;
    }
    __syncthreads();

    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    int r_base = ty << 2;
    int c_base = tx << 2;

    if (w_ty == 12) {
        q4_expert_gemm_loop<12>(W, w_ty, X_in, s_ti, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else if (w_ty == 13) {
        q4_expert_gemm_loop<13>(W, w_ty, X_in, s_ti, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else if (w_ty == 14) {
        q4_expert_gemm_loop<14>(W, w_ty, X_in, s_ti, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else if (w_ty == 8) {
        q4_expert_gemm_loop<8>(W, w_ty, X_in, s_ti, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else {
        q4_expert_gemm_loop<-1>(W, w_ty, X_in, s_ti, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    }

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        int m = m0 + c_base + dc;
        if (m < M) {
            #pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                int r = n0 + r_base + dr;
                if (r < N) {
                    float v = acc[dr][dc];
                    if (gate_in != nullptr) {
                        float g = gate_in[(size_t)m * N + r];
                        v = (g / (1.0f + expf(-g))) * v;
                    }
                    Y_out[(size_t)m * N + r] = v;
                }
            }
        }
    }
}

// Single-expert quantized GEMM Down + race-free weighted Scatter-Add:
//   Y_acc[tok_idx[m], r] += weights[m] * dot(W_down[r, :], X_mid[m, :])
// Grid: ((N + 63) / 64, (M + 31) / 32), Block: (128)
extern "C" __global__ void __launch_bounds__(128, 4) qwen4_expert_gemm_down_scatter(
    const void* __restrict__ W_down,
    int w_ty,
    const float* __restrict__ X_mid,
    const int* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ Y_acc,
    int N,
    int K,
    int M
) {
    int tid = threadIdx.x;
    int tx = tid & 7;
    int ty = tid >> 3;
    int n0 = blockIdx.x << 6;
    int m0 = blockIdx.y << 5;
    if (n0 >= N || m0 >= M) return;

    __shared__ float s_W[32][65];
    __shared__ float s_X[32][33];

    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    int r_base = ty << 2;
    int c_base = tx << 2;

    if (w_ty == 12) {
        q4_expert_gemm_loop<12>(W_down, w_ty, X_mid, nullptr, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else if (w_ty == 13) {
        q4_expert_gemm_loop<13>(W_down, w_ty, X_mid, nullptr, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else if (w_ty == 14) {
        q4_expert_gemm_loop<14>(W_down, w_ty, X_mid, nullptr, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else if (w_ty == 8) {
        q4_expert_gemm_loop<8>(W_down, w_ty, X_mid, nullptr, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    } else {
        q4_expert_gemm_loop<-1>(W_down, w_ty, X_mid, nullptr, n0, m0, N, K, M, tid, r_base, c_base, s_W, s_X, acc);
    }

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        int m = m0 + c_base + dc;
        if (m < M) {
            int ti = tok_idx[m];
            float w = weights[m];
            #pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                int r = n0 + r_base + dr;
                if (r < N) {
                    Y_acc[(size_t)ti * N + r] = fmaf(w, acc[dr][dc], Y_acc[(size_t)ti * N + r]);
                }
            }
        }
    }
}



