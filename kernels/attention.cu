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
