#include "common.cuh"

// Helper: quantize 32 values held by a warp (1 float per lane) into 1 block_q8_1
__device__ __forceinline__ void nc_warp_store_q8_1(float v, block_q8_1* dst_blk, int lane) {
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

__device__ __forceinline__ float nc_clamped_relu2(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    float y = (limit > 0.0f) ? (limit * tanhf(x / limit)) : x;
    return y * y;
}

// ============================================================================
// 1. Wide Residual Static Read + RMSNorm + Optional Direct Q8_1 Quantize
//    streams [B, S, D], read_w [S], norm_w [D]
//    sum[b, d] = sum_{s=0..S-1} read_w[s] * streams[b, s, d]
//    out[b, d] = (sum[b, d] * rsqrt(mean(sum^2) + eps)) * norm_w[d]
//    Grid: (B), Block: (256)
// ============================================================================
extern "C" __global__ void nemochonk_hc_read_rms_q8_1(
    const float* __restrict__ streams,
    const float* __restrict__ read_w,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8,
    int D,
    int S,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* sb = streams + (size_t)b * S * D;
    float rw0 = (S > 0) ? read_w[0] : 0.0f;
    float rw1 = (S > 1) ? read_w[1] : 0.0f;
    float rw2 = (S > 2) ? read_w[2] : 0.0f;
    float rw3 = (S > 3) ? read_w[3] : 0.0f;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = rw0 * sb[i];
        if (S > 1) v = fmaf(rw1, sb[(size_t)D + i], v);
        if (S > 2) v = fmaf(rw2, sb[(size_t)2 * D + i], v);
        if (S > 3) v = fmaf(rw3, sb[(size_t)3 * D + i], v);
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

    float* ob = out_f32 ? (out_f32 + (size_t)b * D) : nullptr;
    int n_blocks = D >> 5;
    block_q8_1* qb = out_q8 ? (out_q8 + (size_t)b * n_blocks) : nullptr;

    for (int blk = warp; blk < n_blocks; blk += nwarps) {
        int i = (blk << 5) + lane;
        float v = rw0 * sb[i];
        if (S > 1) v = fmaf(rw1, sb[(size_t)D + i], v);
        if (S > 2) v = fmaf(rw2, sb[(size_t)2 * D + i], v);
        if (S > 3) v = fmaf(rw3, sb[(size_t)3 * D + i], v);
        float y = v * inv_rms * norm_w[i];
        if (ob != nullptr) ob[i] = y;
        if (qb != nullptr) nc_warp_store_q8_1(y, qb + blk, lane);
    }
}

// ============================================================================
// 2. Wide Residual Static Mix + Write (in-place on streams [B, S, D])
//    streams_new[b, s, d] = sum_{k=0..S-1} mix[s*S + k] * streams[b, k, d] + write_w[s] * update[b, d]
//    Grid: ((B * D + 255) / 256), Block: (256)
// ============================================================================
extern "C" __global__ void nemochonk_hc_write(
    float* __restrict__ streams,
    const float* __restrict__ mix_w,
    const float* __restrict__ write_w,
    const float* __restrict__ update,
    int D,
    int S,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    if (idx >= total) return;
    int b = idx / D;
    int d = idx % D;

    float* sb = streams + (size_t)b * S * D + d;
    float u = update[idx];

    float old_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < S) old_s[k] = sb[(size_t)k * D];
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < S) {
            float acc = write_w[s] * u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < S) {
                    acc = fmaf(mix_w[s * S + k], old_s[k], acc);
                }
            }
            sb[(size_t)s * D] = acc;
        }
    }
}

// ============================================================================
// 3. Gated DeltaProduct Causal Depthwise Conv1d (kern=4, hist=3) + SiLU
//    Reads directly from separate (q_raw, k_raw, v_raw) without an extra concat copy!
//    C = d_q + d_k + d_v (for Nano: 3072 + 9216 + 4608 = 16896)
//    When commit == 1: updates conv_state [3, C] in-place.
//    When commit == 0: writes [old_state(3) | qkv(B)] to pending_buf without modifying conv_state!
//    Grid: ((C + 255) / 256), Block: (256)
// ============================================================================
extern "C" __global__ void nemochonk_gdp_conv1d_silu(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ pending_buf,
    float* __restrict__ conv_out,
    int d_q,
    int d_k,
    int d_v,
    int B,
    int commit
) {
    int C = d_q + d_k + d_v;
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

    int src_kind = (c < d_q) ? 0 : ((c < d_q + d_k) ? 1 : 2);
    int src_off = (src_kind == 0) ? c : ((src_kind == 1) ? (c - d_q) : (c - d_q - d_k));

    for (int t = 0; t < B; ++t) {
        float x;
        if (src_kind == 0) {
            x = q_raw[(size_t)t * d_q + src_off];
        } else if (src_kind == 1) {
            x = k_raw[(size_t)t * d_k + src_off];
        } else {
            x = v_raw[(size_t)t * d_v + src_off];
        }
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

// ============================================================================
// 4. Gated DeltaProduct (GDP) Recurrent Step (S_k = 128, S_v = 64, r = 3 updates/token)
//    Exact match to llama.cpp nemochonk::build_gdp!
//    Compact non-square state S[H, S_v=64, S_k=128] (0.75 MiB/layer vs 1.5 MiB padded!)
//    Grid: (H, 1, S_v / 16 = 4), Block: (32, 4, 1) -> 4 cols/warp, 16 cols/CTA!
// ============================================================================
__device__ __forceinline__ float nc_gdn_rms_scale_128(const float* row, int lane, float eps) {
    float4 x = ((const float4*)row)[lane];
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
    }
    return rsqrtf(ss + eps);
}

extern "C" __global__ void __launch_bounds__(128, 4) nemochonk_gdp_step(
    const float* __restrict__ conv_out,  // [B, H*(128 + R*(128 + 64))]
    const float* __restrict__ alpha_raw, // [B, H]
    const float* __restrict__ beta_raw,  // [B, R, H]
    const float* __restrict__ ssm_dt,    // [H]
    const float* __restrict__ ssm_a,     // [H] (already negated -exp(A_log))
    float* __restrict__ state,           // [H, 64, 128] (S[h][col][i])
    float* __restrict__ pend_k,          // [MAX_B * R, H, 128]
    float* __restrict__ pend_v,          // [MAX_B * R, H, 64]
    float* __restrict__ pend_gb,         // [MAX_B * R, 2, H]
    float* __restrict__ out,             // [B, H, 64]
    int H,
    int R,
    int B,
    float decay_min,
    int commit
) {
    constexpr int S_k = 128;
    constexpr int S_v = 64;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8; // 32 / 4
    constexpr int rows_per_lane = 16; // 128 / 8
    constexpr float inv_sqrt_128 = 0.08838834764831844f;
    constexpr float l2_eps = 1e-6f;

    int h = blockIdx.x;
    int lane = threadIdx.x;
    int col_in_warp = lane >> 3;
    int lane_in_col = lane & 7;
    int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    float* st_col = state + ((size_t)h * S_v + col) * S_k;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    int q_dim = H * S_k;
    int k_dim = R * H * S_k;
    int v_dim = R * H * S_v;
    int conv_stride = q_dim + k_dim + v_dim;
    float dt_h = ssm_dt[h];
    float a_h  = ssm_a[h];
    bool first_col_blk = (blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0);

    for (int t = 0; t < B; ++t) {
        const float* row = conv_out + (size_t)t * conv_stride;
        float alpha = alpha_raw[(size_t)t * H + h] + dt_h;
        float sp = (alpha > 20.0f) ? alpha : log1pf(expf(alpha));
        float g_log0 = sp * a_h;
        if (decay_min < 0.0f) {
            if (g_log0 < decay_min) g_log0 = decay_min;
            if (g_log0 > 0.0f) g_log0 = 0.0f;
        }
        float g_val0 = expf(g_log0);

        for (int u = 0; u < R; ++u) {
            const float* k_t = row + q_dim + ((size_t)u * H + h) * S_k;
            const float* v_t = row + q_dim + k_dim + ((size_t)u * H + h) * S_v;

            float scale_k = nc_gdn_rms_scale_128(k_t, lane, l2_eps);
            float k_reg[rows_per_lane];
            #pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                int i = r * lanes_per_col + lane_in_col;
                k_reg[r] = k_t[i] * scale_k;
            }

            float beta_in = beta_raw[((size_t)t * R + u) * H + h];
            float beta_val = 1.0f / (1.0f + expf(-beta_in));
            float g_u = (u == 0) ? g_val0 : 1.0f;
            float g_log_u = (u == 0) ? g_log0 : 0.0f;
            float v_col = v_t[col];

            if (!commit && pend_k != nullptr) {
                int step = t * R + u;
                if (first_col_blk) {
                    float* dk = pend_k + ((size_t)step * H + h) * S_k;
                    #pragma unroll
                    for (int r = 0; r < rows_per_lane; ++r) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    pend_v[((size_t)step * H + h) * S_v + col] = v_col;
                    if (first_col_blk) {
                        pend_gb[((size_t)step * 2 + 0) * H + h] = g_log_u;
                        pend_gb[((size_t)step * 2 + 1) * H + h] = beta_val;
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

            float delta_col = (v_col - g_u * kv_shard) * beta_val;
            #pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                s_shard[r] = fmaf(g_u, s_shard[r], k_reg[r] * delta_col);
            }
        }

        // Read output AFTER all R Householder updates!
        const float* q_t = row + (size_t)h * S_k;
        float scale_q = nc_gdn_rms_scale_128(q_t, lane, l2_eps);
        float attn_partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            int i = r * lanes_per_col + lane_in_col;
            attn_partial = fmaf(s_shard[r], q_t[i] * scale_q, attn_partial);
        }
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            attn_partial += __shfl_xor_sync(0xffffffffu, attn_partial, offset);
        }
        if (lane_in_col == 0) {
            out[((size_t)t * H + h) * S_v + col] = attn_partial * inv_sqrt_128;
        }
    }

    if (commit) {
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
}

// ============================================================================
// 5. GDP Speculative Rollback Commit: replays `n_steps = n_accepted * R` updates
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) nemochonk_gdp_commit(
    float* __restrict__ state,
    const float* __restrict__ pend_k,
    const float* __restrict__ pend_v,
    const float* __restrict__ pend_gb,
    int H,
    int n_steps
) {
    constexpr int S_k = 128;
    constexpr int S_v = 64;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = 16;

    int h = blockIdx.x;
    int lane = threadIdx.x;
    int col_in_warp = lane >> 3;
    int lane_in_col = lane & 7;
    int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    float* st_col = state + ((size_t)h * S_v + col) * S_k;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    for (int step = 0; step < n_steps; ++step) {
        const float* k_t = pend_k + ((size_t)step * H + h) * S_k;
        float v_col    = pend_v[((size_t)step * H + h) * S_v + col];
        float g_val    = expf(pend_gb[((size_t)step * 2 + 0) * H + h]);
        float beta_val = pend_gb[((size_t)step * 2 + 1) * H + h];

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
// 6. GDP Output Gate (SiLU) -> Per-Head RMSNorm (v=64) -> * ssm_norm[H*64] + Optional Q8_1
//    Exact NemoChonk order: out = rms_norm_64(out * silu(gate), rms_eps) * ssm_norm
//    Grid: (H, B), Block: (64)
// ============================================================================
extern "C" __global__ void nemochonk_gdp_gate_norm_q8_1(
    const float* __restrict__ gdn_out,   // [B, H, 64]
    const float* __restrict__ gate,      // [B, H, 64]
    const float* __restrict__ ssm_norm,  // [H * 64]
    float* __restrict__ out_f32,         // [B, H * 64] (optional)
    block_q8_1* __restrict__ out_q8,     // [B, H * 2]  (optional)
    int H,
    float eps
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..63
    int lane = tid & 31;
    int warp = tid >> 5;

    size_t off = ((size_t)b * H + h) * 64 + tid;
    float g = gate[off];
    float u = gdn_out[off] * (g / (1.0f + expf(-g)));

    float ss = warp_reduce_sum(u * u);
    __shared__ float s_buf[2];
    if (lane == 0) s_buf[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        s_buf[0] = rsqrtf((s_buf[0] + s_buf[1]) * (1.0f / 64.0f) + eps);
    }
    __syncthreads();

    float y = u * s_buf[0] * ssm_norm[(size_t)h * 64 + tid];
    if (out_f32 != nullptr) {
        out_f32[off] = y;
    }
    if (out_q8 != nullptr) {
        nc_warp_store_q8_1(y, out_q8 + ((size_t)b * H + h) * 2 + warp, lane);
    }
}

// ============================================================================
// 7. Clamped ReLU^2 + Optional Direct Q8_1 Quantize
//    y = (relu(limit * tanh(x / limit)))^2
//    Grid: (K / 32, B), Block: (32)
// ============================================================================
extern "C" __global__ void nemochonk_clamped_relu2_q8_1(
    const float* __restrict__ in_buf,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8,
    int K,
    float limit
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int nb = K >> 5;
    if (blk >= nb) return;

    size_t idx = (size_t)b * K + (blk << 5) + lane;
    float v = nc_clamped_relu2(in_buf[idx], limit);
    if (out_f32 != nullptr) {
        out_f32[idx] = v;
    }
    if (out_q8 != nullptr) {
        nc_warp_store_q8_1(v, out_q8 + (size_t)b * nb + blk, lane);
    }
}

// ============================================================================
// 8. Batched Ungated MXFP4 MoE Up + Fused Clamped ReLU^2 (up to 16 jobs/launch!)
//    Grid: ((N + 3) / 4, n_jobs), Block: (128) (4 warps = 4 rows/CTA)
// ============================================================================
struct NemoMoeUpArgs16 {
    uint64_t up[16];
    int tok_bi[16];
    int n_jobs;
    int _pad;
};

struct NemoMoeDownArgs16 {
    uint64_t down[16];
    float weight[16];
    int tok_bi[16];
    int n_jobs;
    int batch_b;
};

extern "C" __global__ void nemochonk_moe_up_act_mxfp4(
    NemoMoeUpArgs16 args,
    const float* __restrict__ X, // [B, K]
    float* __restrict__ Y,       // [n_jobs, N]
    int N,
    int K,
    float limit
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int job = blockIdx.y;
    if (row >= N || job >= args.n_jobs) return;

    int nb = K >> 5;
    const block_mxfp4* W = reinterpret_cast<const block_mxfp4*>(args.up[job]);
    const block_mxfp4* w_row = W + (size_t)row * nb;
    const float* x_vec = X + (size_t)args.tok_bi[job] * K;

    float acc = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_mxfp4 wb = w_row[i];
        float d = e8m0_to_fp32_half(wb.e);
        const float* xp = x_vec + (i << 5);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wb.qs[j];
            sum = fmaf((float)KVALUES_MXFP4[byte & 0x0F], __ldg(&xp[j]), sum);
            sum = fmaf((float)KVALUES_MXFP4[byte >> 4], __ldg(&xp[j + 16]), sum);
        }
        acc = fmaf(d, sum, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[(size_t)job * N + row] = nc_clamped_relu2(acc, limit);
    }
}

// ============================================================================
// 9. Batched Race-Free MXFP4 MoE Down + Weighted Accumulate (up to 16 jobs/launch!)
//    Grid: ((N + 3) / 4, batch_b), Block: (128)
// ============================================================================
extern "C" __global__ void nemochonk_moe_down_add_mxfp4(
    NemoMoeDownArgs16 args,
    const float* __restrict__ X_mid, // [n_jobs, K]
    float* __restrict__ Y_acc,       // [batch_b, N] (accumulated in-place!)
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb = K >> 5;
    float total = 0.0f;

    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_mxfp4* W = reinterpret_cast<const block_mxfp4*>(args.down[job]);
        const block_mxfp4* w_row = W + (size_t)row * nb;
        const float* x_vec = X_mid + (size_t)job * K;

        float acc = 0.0f;
        for (int i = lane; i < nb; i += 32) {
            const block_mxfp4 wb = w_row[i];
            float d = e8m0_to_fp32_half(wb.e);
            const float* xp = x_vec + (i << 5);
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = wb.qs[j];
                sum = fmaf((float)KVALUES_MXFP4[byte & 0x0F], __ldg(&xp[j]), sum);
                sum = fmaf((float)KVALUES_MXFP4[byte >> 4], __ldg(&xp[j + 16]), sum);
            }
            acc = fmaf(d, sum, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            total = fmaf(args.weight[job], acc, total);
        }
    }

    if (lane == 0) {
        Y_acc[(size_t)b * N + row] += total;
    }
}

// ============================================================================
// 10. Standard LayerNorm (mean + var + weight + bias) + Optional Q8_1 or FP16 Cache Store
//     Used by DSA Lightning Indexer: indexer_q_norm (dim=3072) & indexer_k_norm (dim=128)
//     Grid: (B), Block: (256)
// ============================================================================
extern "C" __global__ void nemochonk_layer_norm_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b_bias,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8,
    __half* __restrict__ idx_k_cache, // optional: if non-null, appends to idx_k_cache[(base_pos + b) * dim]
    int dim,
    float eps,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int max_seq
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* xb = x + (size_t)b * dim;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += xb[i];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += s_buf[i];
        s_buf[0] = tot / (float)dim;
    }
    __syncthreads();
    float mean = s_buf[0];

    float var_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float diff = xb[i] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    var_sum = warp_reduce_sum(var_sum);
    if (lane == 0) s_buf[warp] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nwarps; ++i) tot += s_buf[i];
        s_buf[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv_std = s_buf[0];

    float* ob = out_f32 ? (out_f32 + (size_t)b * dim) : nullptr;
    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int pos = base_pos + b;
    __half* kc_dst = (idx_k_cache != nullptr && pos < max_seq) ? (idx_k_cache + (size_t)pos * dim) : nullptr;
    int n_blocks = dim >> 5;
    block_q8_1* qb = out_q8 ? (out_q8 + (size_t)b * n_blocks) : nullptr;

    for (int blk = warp; blk < n_blocks; blk += nwarps) {
        int i = (blk << 5) + lane;
        float y = (xb[i] - mean) * inv_std * w[i] + b_bias[i];
        if (ob != nullptr) ob[i] = y;
        if (kc_dst != nullptr) kc_dst[i] = __float2half(y);
        if (qb != nullptr) nc_warp_store_q8_1(y, qb + blk, lane);
    }
}

// ============================================================================
// 11. DSA Lightning Indexer Scoring (for ctx > indexer_top_k = 2048)
//     score[b, t] = sum_{ih=0..H_idx-1} (iw[b, ih] * iw_scale) * ReLU(dot(iq[b, ih, :], idx_k_cache[t, :]))
//     For t > start_pos + b (non-causal future): -1e30f
//     Grid: ((max_pos + 1 + 3) / 4, B), Block: (128) (4 warps = 4 KV positions/CTA)
// ============================================================================
extern "C" __global__ void nemochonk_dsa_indexer_scores(
    const float* __restrict__ iq,         // [B, H_idx, D_idx] (D_idx = 128)
    const float* __restrict__ iw,         // [B, H_idx]
    const __half* __restrict__ idx_k_cache, // [max_seq, D_idx]
    float* __restrict__ scores,           // [B, score_stride]
    int H_idx,
    int D_idx,
    int start_pos,
    int score_stride,
    float iw_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (t >= score_stride) return;

    int cur_pos = start_pos + b;
    if (t > cur_pos) {
        if (lane == 0) scores[(size_t)b * score_stride + t] = -1e30f;
        return;
    }

    const __half* kt = idx_k_cache + (size_t)t * D_idx;
    float k_reg[4];
    int reps = D_idx >> 5; // 4 for D_idx=128
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        k_reg[r] = (r < reps) ? __half2float(kt[lane + (r << 5)]) : 0.0f;
    }

    float total = 0.0f;
    for (int ih = 0; ih < H_idx; ++ih) {
        const float* qh = iq + ((size_t)b * H_idx + ih) * D_idx;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < reps) {
                dot = fmaf(qh[lane + (r << 5)], k_reg[r], dot);
            }
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            if (dot > 0.0f) {
                total = fmaf(iw[(size_t)b * H_idx + ih] * iw_scale, dot, total);
            }
        }
    }
    if (lane == 0) {
        scores[(size_t)b * score_stride + t] = total;
    }
}

// ============================================================================
// 12. DSA Top-K Sparse MQA Online-Softmax Attention (HD=256, H=16, H_kv=1)
//     Attends ONLY to `topk_idx[b, 0..n_sel]`! Supports optional fused Q8_1 output!
//     Grid: (n_q_heads, B), Block: (128) (4 warps cooperate over top-K indices)
// ============================================================================
template <int FixedK, int FixedV>
__device__ __forceinline__ void nc_dsa_sparse_mqa_loop(
    const float* __restrict__ s_q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const int* __restrict__ idx_row,
    int k_type,
    int v_type,
    int n_kv_heads,
    int kh,
    int head_dim,
    int reps,
    int n_sel,
    int warp_id,
    int lane,
    float scale,
    float& m_w,
    float& l_w,
    float (&o_reg)[8]
) {
    for (int j = warp_id; j < n_sel; j += 4) {
        int t = idx_row[j];
        if (t < 0) continue;
        size_t head_row = (size_t)t * n_kv_heads + kh;

        float dot = 0.0f;
        for (int r = 0; r < reps; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                float kv = kv_warp_load<FixedK>(K_cache, k_type, head_row, head_dim, r, lane);
                dot = fmaf(s_q[d], kv, dot);
            }
        }
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (int r = 0; r < reps; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                float vv = kv_warp_load<FixedV>(V_cache, v_type, head_row, head_dim, r, lane);
                o_reg[r] = fmaf(p, vv, o_reg[r] * alpha);
            }
        }
        m_w = m_new;
    }
}

extern "C" __global__ void nemochonk_dsa_sparse_mqa_f16(
    const float* __restrict__ Q,          // [B, n_q_heads, head_dim]
    const void* __restrict__ K_cache,     // [max_seq, n_kv_heads, head_dim] (k_type)
    const void* __restrict__ V_cache,     // [max_seq, n_kv_heads, head_dim] (v_type)
    const int* __restrict__ topk_idx,     // [B, topk_stride]
    float* __restrict__ out,              // [B, n_q_heads, head_dim] (optional)
    block_q8_1* __restrict__ out_q8,      // [B, n_q_heads * (head_dim / 32)] (optional)
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int n_sel,
    int topk_stride,
    float scale,
    int k_type,
    int v_type
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = n_q_heads / n_kv_heads;
    int kh = qh / kv_group;

    __shared__ float s_q[256];
    const float* q_ptr = Q + ((size_t)b * n_q_heads + qh) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int reps = (head_dim + 31) >> 5;

    const int* idx_row = topk_idx + (size_t)b * topk_stride;

    if (k_type == KV_F16 && v_type == KV_F16) {
        nc_dsa_sparse_mqa_loop<KV_F16, KV_F16>(s_q, K_cache, V_cache, idx_row, k_type, v_type, n_kv_heads, kh, head_dim, reps, n_sel, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (k_type == KV_Q8_0 && v_type == KV_Q8_0) {
        nc_dsa_sparse_mqa_loop<KV_Q8_0, KV_Q8_0>(s_q, K_cache, V_cache, idx_row, k_type, v_type, n_kv_heads, kh, head_dim, reps, n_sel, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (k_type == KV_Q4_1 && v_type == KV_Q4_1) {
        nc_dsa_sparse_mqa_loop<KV_Q4_1, KV_Q4_1>(s_q, K_cache, V_cache, idx_row, k_type, v_type, n_kv_heads, kh, head_dim, reps, n_sel, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (k_type == KV_Q8_0 && v_type == KV_Q4_1) {
        nc_dsa_sparse_mqa_loop<KV_Q8_0, KV_Q4_1>(s_q, K_cache, V_cache, idx_row, k_type, v_type, n_kv_heads, kh, head_dim, reps, n_sel, warp_id, lane, scale, m_w, l_w, o_reg);
    } else {
        nc_dsa_sparse_mqa_loop<-1, -1>(s_q, K_cache, V_cache, idx_row, k_type, v_type, n_kv_heads, kh, head_dim, reps, n_sel, warp_id, lane, scale, m_w, l_w, o_reg);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 256];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    for (int r = 0; r < reps; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim) {
            s_o[warp_id * 256 + d] = o_reg[r];
        }
    }
    __syncthreads();

    float m_global = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_global) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_global) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_global) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_global) : 0.0f;
    float l_global = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    size_t head_base = ((size_t)b * n_q_heads + qh) * head_dim;
    float* out_ptr = (out != nullptr) ? (out + head_base) : nullptr;
    int n_sub = head_dim >> 5;
    for (int sb = warp_id; sb < n_sub; sb += 4) {
        int d = (sb << 5) + lane;
        float val = (s_o[0 * 256 + d] * w0
                   + s_o[1 * 256 + d] * w1
                   + s_o[2 * 256 + d] * w2
                   + s_o[3 * 256 + d] * w3) * inv_l;
        if (out_ptr != nullptr) {
            out_ptr[d] = val;
        }
        if (out_q8 != nullptr) {
            nc_warp_store_q8_1(val, out_q8 + ((size_t)b * n_q_heads + qh) * n_sub + sb, lane);
        }
    }
}

// ============================================================================
// 13. Single-Stream MTP [RMSNorm(e, enorm) ; RMSNorm(h, hnorm)] + Optional Q8_1
//     Grid: (B), Block: (256)
// ============================================================================
extern "C" __global__ void nemochonk_mtp_eh_concat_q8_1(
    const float* __restrict__ e_in,    // [B, D]
    const float* __restrict__ h_in,    // [B, D]
    const float* __restrict__ enorm,   // [D]
    const float* __restrict__ hnorm,   // [D]
    float* __restrict__ out_f32,       // [B, 2*D] (optional)
    block_q8_1* __restrict__ out_q8,   // [B, (2*D)/32] (optional)
    int D,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    const float* eb = e_in + (size_t)b * D;
    const float* hb = h_in + (size_t)b * D;

    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float ev = eb[i], hv = hb[i];
        se = fmaf(ev, ev, se);
        sh = fmaf(hv, hv, sh);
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
        buf_h[0] = rsqrtf(th / (float)D + eps);
    }
    __syncthreads();
    float inv_e = buf_e[0];
    float inv_h = buf_h[0];

    int nb_d = D >> 5;
    float* ob = out_f32 ? (out_f32 + (size_t)b * 2 * D) : nullptr;
    block_q8_1* qb = out_q8 ? (out_q8 + (size_t)b * (2 * nb_d)) : nullptr;

    for (int blk = warp; blk < nb_d; blk += nwarps) {
        int i = (blk << 5) + lane;
        float ev = eb[i] * inv_e * enorm[i];
        float hv = hb[i] * inv_h * hnorm[i];
        if (ob != nullptr) {
            ob[i] = ev;
            ob[D + i] = hv;
        }
        if (qb != nullptr) {
            nc_warp_store_q8_1(ev, qb + blk, lane);
            nc_warp_store_q8_1(hv, qb + nb_d + blk, lane);
        }
    }
}

// ============================================================================
// 14. Shared-Memory Tiled Single-Expert MXFP4 GEMM Up + Clamped ReLU^2 (64x32x32!)
//     Coalesced X loads (32 consecutive floats/warp) + 1x MXFP4 dequant reused across
//     32 tokens + 4x4 register outer-product FMA -> ~100x less VRAM traffic!
//     Grid: ((N + 63) / 64, (M + 31) / 32), Block: (128)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) nemochonk_expert_gemm_up_act_mxfp4(
    const block_mxfp4* __restrict__ W_up,
    const float* __restrict__ X_in,
    const int* __restrict__ tok_idx,
    float* __restrict__ Y_mid,
    int N,
    int K,
    int M,
    float limit
) {
    int tid = threadIdx.x;
    int tx = tid & 7;      // 0..7  -> 4 tokens each (32 tokens/CTA)
    int ty = tid >> 3;     // 0..15 -> 4 rows each   (64 rows/CTA)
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

    int nb = K >> 5;
    int w_r = tid >> 1;    // 0..63
    int w_h = tid & 1;     // 0 or 1 (8 bytes each)
    int x_k = tid & 31;    // 0..31 (coalesced across warp!)
    int x_c0 = tid >> 5;   // 0..3

    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    int r_base = ty << 2;
    int c_base = tx << 2;

    for (int blk = 0; blk < nb; ++blk) {
        // 1. Load & dequantize 64 MXFP4 blocks -> s_W[32][64] (2 threads per block)
        if (n0 + w_r < N) {
            const block_mxfp4* wb = W_up + (size_t)(n0 + w_r) * nb + blk;
            float d = e8m0_to_fp32_half(wb->e);
            int j0 = w_h << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = wb->qs[j0 + j];
                s_W[j0 + j][w_r]      = d * (float)KVALUES_MXFP4[byte & 0x0F];
                s_W[j0 + j + 16][w_r] = d * (float)KVALUES_MXFP4[byte >> 4];
            }
        } else {
            int j0 = w_h << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_W[j0 + j][w_r] = 0.0f;
                s_W[j0 + j + 16][w_r] = 0.0f;
            }
        }

        // 2. Coalesced load of 32 tokens x 32 floats -> s_X[32][32]
        int base_k = blk << 5;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = x_c0 + (u << 2);
            if (m0 + c < M) {
                s_X[x_k][c] = __ldg(X_in + (size_t)s_ti[c] * K + base_k + x_k);
            } else {
                s_X[x_k][c] = 0.0f;
            }
        }
        __syncthreads();

        // 3. 4x4 register-tiled outer-product FMA (zero bank conflicts!)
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

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        int m = m0 + c_base + dc;
        if (m < M) {
            #pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                int r = n0 + r_base + dr;
                if (r < N) {
                    Y_mid[(size_t)m * N + r] = nc_clamped_relu2(acc[dr][dc], limit);
                }
            }
        }
    }
}

// ============================================================================
// 15. Shared-Memory Tiled Single-Expert MXFP4 GEMM Down + Scatter-Add (64x32x32!)
//     Race-free because top-K assigns each token to a given expert at most once.
//     Grid: ((N + 63) / 64, (M + 31) / 32), Block: (128)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) nemochonk_expert_gemm_down_scatter_mxfp4(
    const block_mxfp4* __restrict__ W_down,
    const float* __restrict__ X_mid,
    const int* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ Y_acc,
    int N,
    int K,
    int M
) {
    int tid = threadIdx.x;
    int tx = tid & 7;      // 0..7  -> 4 tokens each
    int ty = tid >> 3;     // 0..15 -> 4 rows each
    int n0 = blockIdx.x << 6;
    int m0 = blockIdx.y << 5;
    if (n0 >= N || m0 >= M) return;

    __shared__ float s_W[32][65];
    __shared__ float s_X[32][33];

    int nb = K >> 5;
    int w_r = tid >> 1;
    int w_h = tid & 1;
    int x_k = tid & 31;
    int x_c0 = tid >> 5;

    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };

    int r_base = ty << 2;
    int c_base = tx << 2;

    for (int blk = 0; blk < nb; ++blk) {
        if (n0 + w_r < N) {
            const block_mxfp4* wb = W_down + (size_t)(n0 + w_r) * nb + blk;
            float d = e8m0_to_fp32_half(wb->e);
            int j0 = w_h << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t byte = wb->qs[j0 + j];
                s_W[j0 + j][w_r]      = d * (float)KVALUES_MXFP4[byte & 0x0F];
                s_W[j0 + j + 16][w_r] = d * (float)KVALUES_MXFP4[byte >> 4];
            }
        } else {
            int j0 = w_h << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_W[j0 + j][w_r] = 0.0f;
                s_W[j0 + j + 16][w_r] = 0.0f;
            }
        }

        int base_k = blk << 5;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int c = x_c0 + (u << 2);
            if (m0 + c < M) {
                s_X[x_k][c] = __ldg(X_mid + (size_t)(m0 + c) * K + base_k + x_k);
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

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        int m = m0 + c_base + dc;
        if (m < M) {
            int dst_tok = tok_idx[m];
            float w = weights[m];
            #pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                int r = n0 + r_base + dr;
                if (r < N) {
                    Y_acc[(size_t)dst_tok * N + r] += w * acc[dr][dc];
                }
            }
        }
    }
}
