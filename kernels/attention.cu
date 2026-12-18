#include "common.cuh"

// ============================================================================
// 1. Append K and V (FP32) into KV Cache (FP16 / Q8_0 / Q5_0 / Q4_0 / Q4_1)
// Grid: (n_kv_heads, B, 1), Block: (head_dim, 1, 1)
// ============================================================================
extern "C" __global__ void kv_cache_update_f16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int max_seq,
    int k_type,
    int v_type
) {
    int kh = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int pos = base_pos + b;
    if (pos >= max_seq) return;

    size_t src_idx = ((size_t)b * n_kv_heads + kh) * head_dim + d;
    size_t head_row_idx = (size_t)pos * n_kv_heads + kh;
    kv_warp_store(k_cache, k_type, head_row_idx, head_dim, d, k_in[src_idx]);
    kv_warp_store(v_cache, v_type, head_row_idx, head_dim, d, v_in[src_idx]);
}

template <int FixedK, int FixedV, int REPS>
__device__ __forceinline__ void gqa_online_softmax_loop(
    const float* __restrict__ s_q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    int k_type,
    int v_type,
    int n_kv_heads,
    int kh,
    int head_dim,
    int t_start,
    int cur_pos,
    int warp_id,
    int lane,
    float scale,
    float& m_w,
    float& l_w,
    float (&o_reg)[8]
) {
    for (int t = t_start + warp_id; t <= cur_pos; t += 4) {
        size_t head_row = (size_t)t * n_kv_heads + kh;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < REPS; ++r) {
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
        #pragma unroll
        for (int r = 0; r < REPS; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                float vv = kv_warp_load<FixedV>(V_cache, v_type, head_row, head_dim, r, lane);
                o_reg[r] = fmaf(p, vv, o_reg[r] * alpha);
            }
        }
        m_w = m_new;
    }
}

template <int FixedK, int FixedV>
__device__ __forceinline__ void gqa_online_softmax_dispatch_reps(
    const float* __restrict__ s_q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    int k_type,
    int v_type,
    int n_kv_heads,
    int kh,
    int head_dim,
    int reps,
    int t_start,
    int cur_pos,
    int warp_id,
    int lane,
    float scale,
    float& m_w,
    float& l_w,
    float (&o_reg)[8]
) {
    if (reps == 8) {
        gqa_online_softmax_loop<FixedK, FixedV, 8>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (reps == 4) {
        gqa_online_softmax_loop<FixedK, FixedV, 4>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    } else {
        gqa_online_softmax_loop<FixedK, FixedV, 2>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    }
}

// ============================================================================
// 2. GQA Online-Softmax Attention (FlashDecoding-style single-pass)
// Supports:
//   - Arbitrary GQA ratio (n_q_heads / n_kv_heads)
//   - head_dim = 64, 128, or 256 (Qwen4!)
//   - Independent K/V quantization (F16, Q8_0, Q5_0, Q4_0, Q4_1)
//   - Optional sliding window & attention sinks
//   - Optional FUSED Q8_1 direct output quantization (`out_q8 != nullptr`, eliminates quantize_q8_1 launch!)
//   - Optional output gate (`out_gate != nullptr`, Qwen4 gated attention: out *= sigmoid(out_gate)!)
// Grid: (n_q_heads, B, 1), Block: (128, 1, 1) -> 4 warps cooperate over sequence length
// ============================================================================
extern "C" __global__ void gqa_attention_f16(
    const float* __restrict__ Q,         // [B, n_q_heads, head_dim]
    const void* __restrict__ K_cache,    // [max_seq, n_kv_heads, head_dim] (k_type)
    const void* __restrict__ V_cache,    // [max_seq, n_kv_heads, head_dim] (v_type)
    const float* __restrict__ sinks,     // optional [n_q_heads] or nullptr
    const float* __restrict__ out_gate,  // optional [B, n_q_heads, head_dim] (Qwen4 sigmoid gate!)
    float* __restrict__ out,             // [B, n_q_heads, head_dim] (optional if out_q8 != nullptr)
    block_q8_1* __restrict__ out_q8,     // optional [B, n_q_heads * (head_dim / 32)] fused Q8_1!
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int window_size,
    float scale,
    int k_type,
    int v_type
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int cur_pos = base_pos + b;
    int t_start = 0;
    if (window_size > 0 && cur_pos + 1 > window_size) {
        t_start = cur_pos + 1 - window_size;
    }
    int kv_group = n_q_heads / n_kv_heads;
    int kh = qh / kv_group;

    // Load Q vector into shared memory (head_dim <= 256)
    __shared__ float s_q[256];
    const float* q_ptr = Q + ((size_t)b * n_q_heads + qh) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    // Each warp maintains its own online softmax state (supports head_dim up to 256 -> reps <= 8)
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int reps = (head_dim + 31) >> 5; // 2 for 64, 4 for 128, 8 for 256

    if (k_type == KV_F16 && v_type == KV_F16) {
        gqa_online_softmax_dispatch_reps<KV_F16, KV_F16>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (k_type == KV_Q8_0 && v_type == KV_Q8_0) {
        gqa_online_softmax_dispatch_reps<KV_Q8_0, KV_Q8_0>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (k_type == KV_Q4_1 && v_type == KV_Q4_1) {
        gqa_online_softmax_dispatch_reps<KV_Q4_1, KV_Q4_1>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    } else if (k_type == KV_Q8_0 && v_type == KV_Q4_1) {
        gqa_online_softmax_dispatch_reps<KV_Q8_0, KV_Q4_1>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    } else {
        gqa_online_softmax_dispatch_reps<-1, -1>(s_q, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, t_start, cur_pos, warp_id, lane, scale, m_w, l_w, o_reg);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 256];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim) {
            s_o[warp_id * 256 + d] = o_reg[r];
        }
    }
    __syncthreads();

    float m_global = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float sink_val = (sinks != nullptr) ? sinks[qh] : -1e30f;
    if (sinks != nullptr) {
        m_global = fmaxf(m_global, sink_val);
    }

    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_global) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_global) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_global) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_global) : 0.0f;
    float l_global = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    if (sinks != nullptr) {
        l_global += expf(sink_val - m_global);
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    size_t head_base = ((size_t)b * n_q_heads + qh) * head_dim;
    const float* gate_ptr = (out_gate != nullptr) ? (out_gate + head_base) : nullptr;
    float* out_ptr = (out != nullptr) ? (out + head_base) : nullptr;

    // Each warp handles 32-elem Q8_1 sub-blocks in contiguous chunks (warp_id + 4*iter)
    int n_sub = head_dim >> 5; // 2 for 64, 4 for 128, 8 for 256
    for (int sb = warp_id; sb < n_sub; sb += 4) {
        int d = (sb << 5) + lane;
        float val = (s_o[0 * 256 + d] * w0
                   + s_o[1 * 256 + d] * w1
                   + s_o[2 * 256 + d] * w2
                   + s_o[3 * 256 + d] * w3) * inv_l;
        if (gate_ptr != nullptr) {
            float gv = gate_ptr[d];
            val *= 1.0f / (1.0f + expf(-gv));
        }
        if (out_ptr != nullptr) {
            out_ptr[d] = val;
        }
        if (out_q8 != nullptr) {
            float amax = warp_reduce_max(fabsf(val));
            amax = __shfl_sync(0xffffffffu, amax, 0);
            float q_d = amax / 127.0f;
            float inv_d = (q_d > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi = __float2int_rn(val * inv_d);
            qi = max(-127, min(127, qi));
            int isum = warp_reduce_sum_i32(qi);
            block_q8_1* dst = out_q8 + ((size_t)b * n_q_heads + qh) * n_sub + sb;
            dst->qs[lane] = (int8_t)qi;
            if (lane == 0) {
                dst->ds = make_float2(q_d, q_d * (float)isum);
            }
        }
    }
}

// ============================================================================
// 3. FlashAttention-2 Tiled GQA Prefill Kernel (16 queries/CTA, BK=8, 8 KB smem)
//    Shares every K/V load & dequant across 16 query vectors (e.g. 2 tokens x 8 GQA heads)
//    -> 16x less KV VRAM bandwidth at 8k..70k context!
//    Supports F16 / Q8_0 / Q5_0 / Q4_0 / Q4_1, HD=64/128/256, sinks, out_gate, out_q8.
//    Grid: (n_kv_heads, (B * kv_group + 15) / 16, 1), Block: (256, 1, 1) (8 warps x 2 queries)
// ============================================================================
template <int FixedK, int FixedV, int REPS>
__device__ __forceinline__ void gqa_prefill_tile_loop(
    const float (&q_reg)[2][8],
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    int k_type,
    int v_type,
    int n_kv_heads,
    int kh,
    int head_dim,
    int min_t,
    int max_t,
    const bool (&valid)[2],
    const int (&t_start_q)[2],
    const int (&cur_pos_q)[2],
    int warp_id,
    int lane,
    float scale,
    float (&s_kv)[8][256],
    float (&m_q)[2],
    float (&l_q)[2],
    float (&o_reg)[2][8]
) {
    for (int t0 = min_t; t0 <= max_t; t0 += 8) {
        // 1. Cooperative K load & dequant (8 warps load 8 consecutive KV tokens)
        int t_load = t0 + warp_id;
        if (t_load <= max_t) {
            size_t head_row = (size_t)t_load * n_kv_heads + kh;
            #pragma unroll
            for (int r = 0; r < REPS; ++r) {
                s_kv[warp_id][lane + (r << 5)] = kv_warp_load<FixedK>(K_cache, k_type, head_row, head_dim, r, lane);
            }
        }
        __syncthreads();

        // 2. Score tile: 2 queries x 8 keys (pure register FMA, 0 local memory spills!)
        float scores0[8];
        float scores1[8];
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            if (t0 + tk <= max_t) {
                float d0 = 0.0f;
                float d1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < REPS; ++r) {
                    float kv = s_kv[tk][lane + (r << 5)];
                    d0 = fmaf(q_reg[0][r], kv, d0);
                    d1 = fmaf(q_reg[1][r], kv, d1);
                }
                d0 = warp_reduce_sum(d0);
                d1 = warp_reduce_sum(d1);
                scores0[tk] = __shfl_sync(0xffffffffu, d0, 0) * scale;
                scores1[tk] = __shfl_sync(0xffffffffu, d1, 0) * scale;
            } else {
                scores0[tk] = -1e30f;
                scores1[tk] = -1e30f;
            }
        }
        __syncthreads();

        // 3. Cooperative V load & dequant into the same 8 KB smem buffer
        if (t_load <= max_t) {
            size_t head_row = (size_t)t_load * n_kv_heads + kh;
            #pragma unroll
            for (int r = 0; r < REPS; ++r) {
                s_kv[warp_id][lane + (r << 5)] = kv_warp_load<FixedV>(V_cache, v_type, head_row, head_dim, r, lane);
            }
        }
        __syncthreads();

        // 4. Online softmax update + V accumulation (pure registers!)
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            int t = t0 + tk;
            if (t > max_t) break;
            bool ok0 = valid[0] && t >= t_start_q[0] && t <= cur_pos_q[0];
            bool ok1 = valid[1] && t >= t_start_q[1] && t <= cur_pos_q[1];
            float alpha0 = 1.0f, p0 = 0.0f;
            if (ok0) {
                float sc = scores0[tk];
                float m_new = fmaxf(m_q[0], sc);
                alpha0 = expf(m_q[0] - m_new);
                p0 = expf(sc - m_new);
                l_q[0] = l_q[0] * alpha0 + p0;
                m_q[0] = m_new;
            }
            float alpha1 = 1.0f, p1 = 0.0f;
            if (ok1) {
                float sc = scores1[tk];
                float m_new = fmaxf(m_q[1], sc);
                alpha1 = expf(m_q[1] - m_new);
                p1 = expf(sc - m_new);
                l_q[1] = l_q[1] * alpha1 + p1;
                m_q[1] = m_new;
            }
            if (ok0 || ok1) {
                #pragma unroll
                for (int r = 0; r < REPS; ++r) {
                    float vv = s_kv[tk][lane + (r << 5)];
                    if (ok0) o_reg[0][r] = fmaf(p0, vv, o_reg[0][r] * alpha0);
                    if (ok1) o_reg[1][r] = fmaf(p1, vv, o_reg[1][r] * alpha1);
                }
            }
        }
        __syncthreads();
    }
}

template <int FixedK, int FixedV>
__device__ __forceinline__ void gqa_prefill_dispatch_reps(
    const float (&q_reg)[2][8],
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    int k_type,
    int v_type,
    int n_kv_heads,
    int kh,
    int head_dim,
    int reps,
    int min_t,
    int max_t,
    const bool (&valid)[2],
    const int (&t_start_q)[2],
    const int (&cur_pos_q)[2],
    int warp_id,
    int lane,
    float scale,
    float (&s_kv)[8][256],
    float (&m_q)[2],
    float (&l_q)[2],
    float (&o_reg)[2][8]
) {
    if (reps == 8) {
        gqa_prefill_tile_loop<FixedK, FixedV, 8>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    } else if (reps == 4) {
        gqa_prefill_tile_loop<FixedK, FixedV, 4>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    } else {
        gqa_prefill_tile_loop<FixedK, FixedV, 2>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    }
}

extern "C" __global__ void gqa_attention_prefill(
    const float* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const float* __restrict__ sinks,
    const float* __restrict__ out_gate,
    float* __restrict__ out,
    block_q8_1* __restrict__ out_q8,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    int batch,
    int window_size,
    float scale,
    int k_type,
    int v_type
) {
    int kh = blockIdx.x;
    int tile_q = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5; // 0..7
    int lane = tid & 31;

    int kv_group = n_q_heads / n_kv_heads;
    int total_q = batch * kv_group;
    int reps = head_dim >> 5; // 2, 4, or 8

    bool valid[2];
    int b_q[2];
    int qh_q[2];
    int cur_pos_q[2];
    int t_start_q[2];
    float q_reg[2][8];
    float m_q[2] = {-1e30f, -1e30f};
    float l_q[2] = {0.0f, 0.0f};
    float o_reg[2][8];

    #pragma unroll
    for (int wq = 0; wq < 2; ++wq) {
        int qi = tile_q * 16 + warp_id * 2 + wq;
        valid[wq] = (qi < total_q);
        b_q[wq] = valid[wq] ? (qi / kv_group) : 0;
        qh_q[wq] = kh * kv_group + (valid[wq] ? (qi % kv_group) : 0);
        cur_pos_q[wq] = start_pos + b_q[wq];
        t_start_q[wq] = (window_size > 0 && cur_pos_q[wq] + 1 > window_size)
            ? (cur_pos_q[wq] + 1 - window_size) : 0;
        const float* q_ptr = Q + ((size_t)b_q[wq] * n_q_heads + qh_q[wq]) * head_dim;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            q_reg[wq][r] = (valid[wq] && r < reps) ? q_ptr[lane + (r << 5)] : 0.0f;
            o_reg[wq][r] = 0.0f;
        }
    }

    int b_first = (tile_q * 16) / kv_group;
    int b_last = min(batch - 1, (tile_q * 16 + 15) / kv_group);
    int min_t = (window_size > 0 && start_pos + b_first + 1 > window_size)
        ? (start_pos + b_first + 1 - window_size) : 0;
    int max_t = start_pos + b_last;

    __shared__ float s_kv[8][256];

    if (k_type == KV_F16 && v_type == KV_F16) {
        gqa_prefill_dispatch_reps<KV_F16, KV_F16>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    } else if (k_type == KV_Q8_0 && v_type == KV_Q8_0) {
        gqa_prefill_dispatch_reps<KV_Q8_0, KV_Q8_0>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    } else if (k_type == KV_Q4_1 && v_type == KV_Q4_1) {
        gqa_prefill_dispatch_reps<KV_Q4_1, KV_Q4_1>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    } else if (k_type == KV_Q8_0 && v_type == KV_Q4_1) {
        gqa_prefill_dispatch_reps<KV_Q8_0, KV_Q4_1>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    } else {
        gqa_prefill_dispatch_reps<-1, -1>(q_reg, K_cache, V_cache, k_type, v_type, n_kv_heads, kh, head_dim, reps, min_t, max_t, valid, t_start_q, cur_pos_q, warp_id, lane, scale, s_kv, m_q, l_q, o_reg);
    }

    int n_sub = head_dim >> 5;
    #pragma unroll
    for (int wq = 0; wq < 2; ++wq) {
        if (!valid[wq]) continue;
        if (sinks != nullptr) {
            float sv = sinks[qh_q[wq]];
            float m_new = fmaxf(m_q[wq], sv);
            float alpha = (l_q[wq] > 0.0f) ? expf(m_q[wq] - m_new) : 0.0f;
            l_q[wq] = l_q[wq] * alpha + expf(sv - m_new);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < reps) o_reg[wq][r] *= alpha;
            }
        }
        float inv_l = (l_q[wq] > 0.0f) ? (1.0f / l_q[wq]) : 0.0f;
        size_t head_base = ((size_t)b_q[wq] * n_q_heads + qh_q[wq]) * head_dim;
        const float* gate_ptr = (out_gate != nullptr) ? (out_gate + head_base) : nullptr;
        float* out_ptr = (out != nullptr) ? (out + head_base) : nullptr;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= reps) break;
            int d = (r << 5) + lane;
            float val = o_reg[wq][r] * inv_l;
            if (gate_ptr != nullptr) {
                float gv = gate_ptr[d];
                val *= 1.0f / (1.0f + expf(-gv));
            }
            if (out_ptr != nullptr) {
                out_ptr[d] = val;
            }
            if (out_q8 != nullptr) {
                float amax = warp_reduce_max(fabsf(val));
                amax = __shfl_sync(0xffffffffu, amax, 0);
                float q_d = amax / 127.0f;
                float inv_d = (q_d > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = __float2int_rn(val * inv_d);
                qi = max(-127, min(127, qi));
                int isum = warp_reduce_sum_i32(qi);
                block_q8_1* dst = out_q8 + ((size_t)b_q[wq] * n_q_heads + qh_q[wq]) * n_sub + r;
                dst->qs[lane] = (int8_t)qi;
                if (lane == 0) {
                    dst->ds = make_float2(q_d, q_d * (float)isum);
                }
            }
        }
    }
}

