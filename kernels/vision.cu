#include "common.cuh"

// ============================================================================
// 1. Shared-Memory Tiled GEMM for Vision Encoder (BF16 / F16 / F32 weights)
//    C[m, n] = (add_res ? C[m, n] : 0) + (bias ? bias[n] : 0) + sum_k A[m, k] * W[n, k]
//    A: [M, K] F32 row-major
//    W: [N, K] BF16 / F16 / F32 row-major (standard GGUF [ne0=K, ne1=N])
//    C: [M, N] F32 row-major
//    Grid: (ceil(N/64), ceil(M/64), 1), Block: (16, 16, 1) -> 64x64x16 tile, 4x4/thread
// ============================================================================
template <int W_TYPE> // 0 = F32, 1 = F16, 2 = BF16
__device__ __forceinline__ float load_weight_elem(const void* W, size_t idx) {
    if (W_TYPE == 0) {
        return ((const float*)W)[idx];
    } else if (W_TYPE == 1) {
        return __half2float(((const __half*)W)[idx]);
    } else {
        return bf16_to_fp32(((const uint16_t*)W)[idx]);
    }
}

template <int W_TYPE>
__device__ void vision_gemm_tiled_impl(
    const float* __restrict__ A,
    const void* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M,
    int N,
    int K,
    int add_res
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;

    int tx = threadIdx.x; // 0..15 -> covers 4 cols (BN=64)
    int ty = threadIdx.y; // 0..15 -> covers 4 rows (BM=64)
    int tid = ty * 16 + tx; // 0..255

    int m_base = blockIdx.y * BM;
    int n_base = blockIdx.x * BN;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sW[BN][BK + 1];

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    // Cooperative load indices: 256 threads load 64x16 = 1024 elements (4 elems/thread)
    int load_row_base = tid >> 4; // 0..15
    int load_k = tid & 15;        // 0..15

    for (int k0 = 0; k0 < K; k0 += BK) {
        int gk = k0 + load_k;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int sm = load_row_base + r * 16;
            int gm = m_base + sm;
            sA[sm][load_k] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.0f;

            int sn = load_row_base + r * 16;
            int gn = n_base + sn;
            sW[sn][load_k] = (gn < N && gk < K) ? load_weight_elem<W_TYPE>(W, (size_t)gn * K + gk) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a_reg[4];
            float w_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a_reg[i] = sA[ty * 4 + i][kk];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w_reg[j] = sW[tx * 4 + j][kk];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = m_base + ty * 4 + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = n_base + tx * 4 + j;
                if (gn < N) {
                    float val = acc[i][j];
                    if (bias != nullptr) val += bias[gn];
                    size_t idx = (size_t)gm * N + gn;
                    if (add_res) {
                        C[idx] += val;
                    } else {
                        C[idx] = val;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void vision_gemm_f32(
    const float* __restrict__ A,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K, int add_res
) {
    vision_gemm_tiled_impl<0>(A, W, bias, C, M, N, K, add_res);
}

extern "C" __global__ void vision_gemm_f16(
    const float* __restrict__ A,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K, int add_res
) {
    vision_gemm_tiled_impl<1>(A, W, bias, C, M, N, K, add_res);
}

extern "C" __global__ void vision_gemm_bf16(
    const float* __restrict__ A,
    const uint16_t* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K, int add_res
) {
    vision_gemm_tiled_impl<2>(A, W, bias, C, M, N, K, add_res);
}

// ============================================================================
// 2. Standard LayerNorm (two-pass for precision):
//    out[m, d] = ((x[m, d] - mean) * rsqrt(var + eps)) * w[d] + (b ? b[d] : 0)
//    Grid: (M, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void vision_layer_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int dim,
    float eps
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    const float* xm = x + (size_t)m * dim;
    float* om = out + (size_t)m * dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += xm[i];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_buf[8];
    if ((tid & 31) == 0) s_buf[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += s_buf[i];
        s_buf[0] = tot / (float)dim;
    }
    __syncthreads();
    float mean = s_buf[0];

    float var = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = xm[i] - mean;
        var = fmaf(d, d, var);
    }
    var = warp_reduce_sum(var);
    if ((tid & 31) == 0) s_buf[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += s_buf[i];
        s_buf[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv_std = s_buf[0];

    for (int i = tid; i < dim; i += blockDim.x) {
        float y = (xm[i] - mean) * inv_std * w[i];
        if (b != nullptr) y += b[i];
        om[i] = y;
    }
}

// ============================================================================
// 3. 2D Vision RoPE on Q and K
//    mode == 0 (Qwen3-VL / Qwen4-VL):
//      Q/K live at Q_base + m*stride + h*HD and K_base + m*stride + h*HD.
//      half = HD/2, quarter = HD/4.
//      inv_freq(i) = 1 / pow(freq_base, 2*i / half) for i in 0..quarter.
//      j in 0..quarter: angle = pos_y * inv_freq(j)
//      j in quarter..half: angle = pos_x * inv_freq(j - quarter)
//      NeoX split-half rotation on (vec[j], vec[j + half]).
//    mode == 1 (Pixtral 2D RoPE):
//      half = HD/2.
//      inv_freq(j) = 1 / pow(freq_base, 2*j / HD) for j in 0..half.
//      j in 0..half: even j -> pos_y, odd j -> pos_x (interleaved frequency grid).
//      NeoX split-half rotation on (vec[j], vec[j + half]) OR interleaved (2j, 2j+1) for mode == 2.
//    Grid: (2 * H, M, 1), Block: (HD / 2, 1, 1)
// ============================================================================
extern "C" __global__ void vision_rope_2d(
    float* __restrict__ q_base,
    float* __restrict__ k_base,
    const int* __restrict__ pos_yx, // [M, 2]: (py, px)
    int n_heads,
    int head_dim,
    int stride, // row stride in floats (3*D for fused QKV, D for separate Q/K)
    float freq_base,
    int mode
) {
    int h_idx = blockIdx.x;
    int m = blockIdx.y;
    int j = threadIdx.x;
    int half = head_dim >> 1;
    if (j >= half) return;

    bool is_q = (h_idx < n_heads);
    int h = is_q ? h_idx : (h_idx - n_heads);
    if (h >= n_heads) return;

    float* vec = (is_q ? q_base : k_base) + (size_t)m * stride + (size_t)h * head_dim;
    int py = pos_yx[m * 2 + 0];
    int px = pos_yx[m * 2 + 1];

    float angle;
    if (mode == 0) {
        // Qwen2-VL / Qwen3-VL / Qwen4-VL: half = HD/2 (36), quarter = HD/4 (18)
        int quarter = half >> 1;
        int fi = (j < quarter) ? j : (j - quarter);
        float coord = (j < quarter) ? (float)py : (float)px;
        float inv_freq = 1.0f / powf(freq_base, (float)(2 * fi) / (float)half);
        angle = coord * inv_freq;
    } else {
        // Pixtral: freqs_h = inv_freq[0, 2, ...], freqs_w = inv_freq[1, 3, ...]
        // Cat([py * freqs_h, px * freqs_w]) -> j < quarter uses 2*j with py, j >= quarter uses 2*(j-quarter)+1 with px
        int quarter = half >> 1;
        int fi = (j < quarter) ? (2 * j) : (2 * (j - quarter) + 1);
        float coord = (j < quarter) ? (float)py : (float)px;
        float inv_freq = 1.0f / powf(freq_base, (float)(2 * fi) / (float)head_dim);
        angle = coord * inv_freq;
    }

    float c, s;
    __sincosf(angle, &s, &c);
    if (mode == 2) {
        float x0 = vec[2 * j];
        float x1 = vec[2 * j + 1];
        vec[2 * j]     = x0 * c - x1 * s;
        vec[2 * j + 1] = x0 * s + x1 * c;
    } else {
        float x0 = vec[j];
        float x1 = vec[j + half];
        vec[j]        = x0 * c - x1 * s;
        vec[j + half] = x0 * s + x1 * c;
    }
}

// ============================================================================
// 4. Bidirectional Online-Softmax Multi-Head Attention (O(1) extra VRAM!)
//    Supports arbitrary head_dim <= 128 (e.g., 72 for Qwen3-VL/4-VL, 64 for Pixtral)
//    and arbitrary sequence length M (full non-causal self-attention).
//    Grid: (M, n_heads, 1), Block: (128, 1, 1) -> 4 warps cooperate over keys 0..M-1
// ============================================================================
extern "C" __global__ void vision_attn_full(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    int M,
    int n_heads,
    int head_dim,
    int qkv_stride, // row stride in floats for Q, K, V (3*D for fused QKV, D for separate)
    float scale
) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_q[128];
    const float* q_ptr = Q + (size_t)m * qkv_stride + (size_t)h * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int reps = (head_dim + 31) >> 5; // 3 for 72, 2 for 64, 4 for 128

    size_t h_off = (size_t)h * head_dim;
    for (int t = warp_id; t < M; t += 4) {
        const float* k_ptr = K + (size_t)t * qkv_stride + h_off;
        const float* v_ptr = V + (size_t)t * qkv_stride + h_off;

        float dot = 0.0f;
        for (int r = 0; r < reps; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                dot = fmaf(s_q[d], k_ptr[d], dot);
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
                o_reg[r] = fmaf(p, v_ptr[d], o_reg[r] * alpha);
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 128];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    for (int r = 0; r < reps; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim) {
            s_o[warp_id * 128 + d] = o_reg[r];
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

    float* out_ptr = out + (size_t)m * ((size_t)n_heads * head_dim) + h_off;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_ptr[d] = (s_o[0 * 128 + d] * w0
                    + s_o[1 * 128 + d] * w1
                    + s_o[2 * 128 + d] * w2
                    + s_o[3 * 128 + d] * w3) * inv_l;
    }
}

// ============================================================================
// 5. GELU Inplace (mode 0 = erf exact, mode 1 = tanh approx matching ggml_gelu / Qwen3-VL)
// ============================================================================
extern "C" __global__ void vision_gelu_inplace(
    float* __restrict__ x,
    int n,
    int tanh_approx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (tanh_approx) {
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(c));
    } else {
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}
