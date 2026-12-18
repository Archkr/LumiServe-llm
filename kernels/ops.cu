#include "common.cuh"

// ============================================================================
// 1. RMSNorm: out[b, i] = x[b, i] * rsqrt(mean(x[b]^2) + eps) * w[i]
// Grid: (B, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void rms_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* xb = x + (size_t)b * dim;
    float* ob = out + (size_t)b * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xb[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_buf[8];
    if ((tid & 31) == 0) s_buf[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) total += s_buf[i];
        s_buf[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float scale = s_buf[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        ob[i] = xb[i] * scale * w[i];
    }
}

// ============================================================================
// 2. Per-Head RMSNorm (Qwen3 / LFM2 QK-Norm)
// Grid: (n_heads, B, 1), Block: (32 or 64, 1, 1)
// ============================================================================
extern "C" __global__ void rms_norm_heads(
    float* __restrict__ x,
    const float* __restrict__ w,
    int n_heads,
    int head_dim,
    float eps
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    float* xh = x + ((size_t)b * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = xh[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_buf[4];
    if ((tid & 31) == 0) s_buf[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        int nwarps = blockDim.x >> 5;
        for (int i = 0; i < nwarps; ++i) total += s_buf[i];
        s_buf[0] = rsqrtf(total / (float)head_dim + eps);
    }
    __syncthreads();
    float scale = s_buf[0];
    for (int i = tid; i < head_dim; i += blockDim.x) {
        xh[i] = xh[i] * scale * w[i];
    }
}

// ============================================================================
// 3. RoPE (NeoX half-split style: pairs (i, i + half), supports YaRN attn_scale + mscale)
// Grid: (n_q_heads + n_kv_heads, B, 1), Block: (head_dim / 2, 1, 1)
// mode: 0 = NeoX split (Qwen2/Qwen3/LFM2/gpt-oss), 1 = interleaved (Llama)
// ============================================================================
extern "C" __global__ void rope_apply(
    float* __restrict__ q,
    float* __restrict__ k,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    float freq_base,
    float freq_scale,
    float yarn_ext_factor,
    float yarn_attn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    int orig_ctx,
    int mode
) {
    int h_idx = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x;
    int half_d = head_dim >> 1;
    if (i >= half_d) return;

    float* vec;
    if (h_idx < n_q_heads) {
        vec = q + ((size_t)b * n_q_heads + h_idx) * head_dim;
    } else {
        int kh = h_idx - n_q_heads;
        if (kh >= n_kv_heads) return;
        vec = k + ((size_t)b * n_kv_heads + kh) * head_dim;
    }

    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    float pos = (float)(base_pos + b);
    float inv_freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)head_dim);

    // Optional YaRN frequency interpolation (for gpt-oss)
    float mscale = 1.0f;
    if (yarn_ext_factor > 0.0f && freq_scale < 1.0f) {
        float pi = 3.14159265358979323846f;
        float low = floorf((float)head_dim * logf((float)orig_ctx / (yarn_beta_fast * 2.0f * pi)) / (2.0f * logf(freq_base)));
        float high = ceilf((float)head_dim * logf((float)orig_ctx / (yarn_beta_slow * 2.0f * pi)) / (2.0f * logf(freq_base)));
        if (low < 0.0f) low = 0.0f;
        if (high > (float)(head_dim - 1)) high = (float)(head_dim - 1);
        float denom = (high == low) ? 0.001f : (high - low);
        float ramp = ((float)i - low) / denom;
        if (ramp < 0.0f) ramp = 0.0f;
        if (ramp > 1.0f) ramp = 1.0f;
        float inv_interp = inv_freq * freq_scale;
        inv_freq = inv_interp * ramp + inv_freq * (1.0f - ramp);
        mscale = yarn_attn_factor;
    }

    float angle = pos * inv_freq;
    float c, s;
    __sincosf(angle, &s, &c);
    c *= mscale;
    s *= mscale;

    if (mode == 0) {
        // NeoX split-half: (vec[i], vec[i + half_d])
        float x0 = vec[i];
        float x1 = vec[i + half_d];
        vec[i]          = x0 * c - x1 * s;
        vec[i + half_d] = x0 * s + x1 * c;
    } else {
        // Interleaved: (vec[2*i], vec[2*i + 1])
        float x0 = vec[2 * i];
        float x1 = vec[2 * i + 1];
        vec[2 * i]     = x0 * c - x1 * s;
        vec[2 * i + 1] = x0 * s + x1 * c;
    }
}

// ============================================================================
// 4. SwiGLU: gate[i] = SiLU(gate[i]) * up[i]  (standard)
//    AND OAI clamped SwiGLU (gpt-oss):
//    g = min(gate, limit), u = clamp(up, -limit, limit)
//    out = (g * sigmoid(alpha * g)) * (u + 1.0)
// ============================================================================
extern "C" __global__ void swiglu_inplace(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int total_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float g = gate[i];
    float silu = g / (1.0f + expf(-g));
    gate[i] = silu * up[i];
}

extern "C" __global__ void swiglu_oai_inplace(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int total_elems,
    float alpha,
    float limit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float g = fminf(gate[i], limit);
    float u = fmaxf(fminf(up[i], limit), -limit);
    float sig = 1.0f / (1.0f + expf(-alpha * g));
    gate[i] = (g * sig) * (u + 1.0f);
}

// ============================================================================
// 5. Residual Add & Weighted Accumulate
// ============================================================================
extern "C" __global__ void vec_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

extern "C" __global__ void vec_axpy_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fmaf(alpha, src[i], dst[i]);
}

extern "C" __global__ void vec_zero(
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// ============================================================================
// 6. LFM2 Double-Gated ShortConv step (handles sequential B tokens in one launch)
// in_proj_out: [B, 3 * D] laid out as [B_gate (D), C_gate (D), X_in (D)]
// conv_state:  [l_cache - 1, D] circular/shifted history of gated B*x
// conv_weight: [D, l_cache] (GGUF dims [3, 2048] -> ne0=3 contiguous per channel!)
// out:         [B, D] ready for out_proj
// ============================================================================
extern "C" __global__ void lfm2_shortconv_step(
    const float* __restrict__ in_proj_out,
    const float* __restrict__ conv_weight,
    float* __restrict__ conv_state,
    float* __restrict__ out,
    int D,
    int l_cache,
    int B
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    int state_len = l_cache - 1; // typically 2 for l_cache = 3
    // Load local state for channel d into registers (l_cache <= 8)
    float st[8];
    for (int s = 0; s < state_len; ++s) {
        st[s] = conv_state[s * D + d];
    }
    float w[8];
    for (int k = 0; k < l_cache; ++k) {
        w[k] = conv_weight[d * l_cache + k];
    }

    for (int b = 0; b < B; ++b) {
        const float* p = in_proj_out + (size_t)b * (3 * D);
        float B_gate = p[d];
        float C_gate = p[D + d];
        float x_in   = p[2 * D + d];
        float bx = B_gate * x_in;

        float conv_val = 0.0f;
        for (int s = 0; s < state_len; ++s) {
            conv_val = fmaf(st[s], w[s], conv_val);
        }
        conv_val = fmaf(bx, w[state_len], conv_val);

        // Shift state
        for (int s = 0; s < state_len - 1; ++s) {
            st[s] = st[s + 1];
        }
        if (state_len > 0) st[state_len - 1] = bx;

        out[(size_t)b * D + d] = C_gate * conv_val;
    }

    for (int s = 0; s < state_len; ++s) {
        conv_state[s * D + d] = st[s];
    }
}

// ============================================================================
// 7. Batched GPU Argmax (avoids copying B * 600 KB logits over PCIe for greedy/spec decode!)
// Grid: (B, 1, 1), Block: (256, 1, 1) -> writes B int32 token IDs (4*B bytes D2H!)
// ============================================================================
extern "C" __global__ void argmax_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_idx,
    int n
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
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
    if ((tid & 31) == 0) {
        sv[tid >> 5] = best_v;
        si[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv) { bv = sv[w]; bi = si[w]; }
        }
        out_idx[b] = bi;
    }
}

// ============================================================================
// 8. Lightweight Compute-Only P0 Clock Keepalive (zero VRAM bandwidth!)
// Prevents Windows WDDM RTX Laptop governor from dropping GPU to P8 (405 MHz VRAM)
// during NVMe/CPU-bound sparse MoE layers!
// ============================================================================
extern "C" __global__ void gpu_p0_keepalive(
    float* __restrict__ sink,
    int iters
) {
    float a = 1.0001f + (float)threadIdx.x * 1e-5f;
    float b = 0.9999f;
    float c = 0.5f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, 0.99999f, 1e-5f);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0 && a == -123456.0f) {
        sink[0] = a;
    }
}

// ============================================================================
// 9. Zero-Trap Host-Mapped Completion Signal (Eliminates WDDM cuStreamSynchronize!)
// Executed at the end of a CUDA Graph after all D2H copies; `__threadfence_system()`
// guarantees all PCIe writes into pinned host RAM are globally visible before flag!
// Grid: (1, 1, 1), Block: (1, 1, 1)
// ============================================================================
extern "C" __global__ void signal_host_flag(
    volatile unsigned int* __restrict__ host_flag,
    const unsigned int* __restrict__ target_val
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *host_flag = *target_val;
    }
}

// ============================================================================
// 10. Conditional Zero-Copy Mapped Residual Add (Eliminates H2D + vec_add launch!)
// Reads CPU MoE delta directly over zero-copy PCIe when `flag_mapped[0] != 0`.
// Captured right at the start of Layer l+1's trunk graph & final LM-head graph!
// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void vec_add_if_flag(
    float* __restrict__ x,
    const float* __restrict__ mapped_delta,
    const unsigned int* __restrict__ mapped_flag,
    int n
) {
    if (mapped_flag[0] == 0u) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += mapped_delta[i];
    }
}

// ============================================================================
// 11. FUSED Q-Norm + K-Norm + (Partial) RoPE + FP16 KV-Cache Update (1 Launch vs 4-5!)
// Collapses 4-5 per-layer attention grid barriers into 1 single kernel!
// Supports head_dim = 64, 128, 256 and partial rotary `rope_dim <= head_dim` (Qwen4!).
// Grid: (n_q_heads + n_kv_heads, B, 1), Block: (head_dim, 1, 1)
// ============================================================================
extern "C" __global__ void qk_norm_rope_kv_update_f16(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,  // optional
    const float* __restrict__ k_norm_w,  // optional
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    float eps,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int max_seq,
    float freq_base,
    float freq_scale,
    float yarn_ext_factor,
    float yarn_attn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    int orig_ctx,
    int mode,
    int k_type,
    int v_type
) {
    int h_idx = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    bool is_q = (h_idx < n_q_heads);
    int kh = is_q ? 0 : (h_idx - n_q_heads);
    if (!is_q && kh >= n_kv_heads) return;

    float* vec = is_q
        ? (q + ((size_t)b * n_q_heads + h_idx) * head_dim)
        : (k + ((size_t)b * n_kv_heads + kh) * head_dim);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;

    __shared__ float s_v[256];
    float val = vec[d];

    // 1. Optional per-head RMSNorm (in-register + shared reduce)
    if (norm_w != nullptr) {
        float ss = warp_reduce_sum(val * val);
        __shared__ float s_sum[8];
        if ((d & 31) == 0) s_sum[d >> 5] = ss;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            int nw = (head_dim + 31) >> 5;
            for (int w = 0; w < nw; ++w) tot += s_sum[w];
            s_sum[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        val = val * s_sum[0] * norm_w[d];
    }
    s_v[d] = val;
    __syncthreads();

    // 2. Apply RoPE (supports full or partial rope_dim <= head_dim, NeoX mode=0 or Llama mode=1, YaRN)
    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int pos_i = base_pos + b;
    float out_val = val;
    if (d < rope_dim) {
        int half_r = rope_dim >> 1;
        int pair_idx = (mode == 0) ? (d < half_r ? d : (d - half_r)) : (d >> 1);
        float inv_freq = 1.0f / powf(freq_base, (float)(2 * pair_idx) / (float)rope_dim);
        float mscale = 1.0f;
        if (yarn_ext_factor > 0.0f && freq_scale < 1.0f) {
            float pi = 3.14159265358979323846f;
            float low = floorf((float)rope_dim * logf((float)orig_ctx / (yarn_beta_fast * 2.0f * pi)) / (2.0f * logf(freq_base)));
            float high = ceilf((float)rope_dim * logf((float)orig_ctx / (yarn_beta_slow * 2.0f * pi)) / (2.0f * logf(freq_base)));
            if (low < 0.0f) low = 0.0f;
            if (high > (float)(rope_dim - 1)) high = (float)(rope_dim - 1);
            float denom = (high == low) ? 0.001f : (high - low);
            float ramp = ((float)pair_idx - low) / denom;
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            inv_freq = (inv_freq * freq_scale) * ramp + inv_freq * (1.0f - ramp);
            mscale = yarn_attn_factor;
        }
        float angle = (float)pos_i * inv_freq;
        float c, s;
        __sincosf(angle, &s, &c);
        c *= mscale;
        s *= mscale;
        if (mode == 0) {
            if (d < half_r) {
                float x1 = s_v[d + half_r];
                out_val = val * c - x1 * s;
            } else {
                float x0 = s_v[d - half_r];
                out_val = x0 * s + val * c;
            }
        } else {
            if ((d & 1) == 0) {
                float x1 = s_v[d + 1];
                out_val = val * c - x1 * s;
            } else {
                float x0 = s_v[d - 1];
                out_val = x0 * s + val * c;
            }
        }
    }

    // 3. Store Q back in place; write K & V directly into KV Cache (FP16 / Q8_0 / Q5_0 / Q4_0 / Q4_1)
    if (is_q) {
        vec[d] = out_val;
    } else if (pos_i < max_seq) {
        size_t v_src = ((size_t)b * n_kv_heads + kh) * head_dim + d;
        size_t head_row_idx = (size_t)pos_i * n_kv_heads + kh;
        kv_warp_store(k_cache, k_type, head_row_idx, head_dim, d, out_val);
        kv_warp_store(v_cache, v_type, head_row_idx, head_dim, d, v[v_src]);
    }
}

// ============================================================================
// 12. FUSED QK-Norm + Interleaved M-RoPE (IMRoPE) + FP16 KV-Cache Update
// Supports Qwen3-VL / Qwen4-VL multimodal 3D positions (T, H, W) during prefill
// (`pos_3d_ptr != nullptr`, [B, 3] i32) AND 1D decode with `rope_delta` offset
// (`d_rope_delta_ptr` for CUDA-Graph compatibility when prior images compressed RoPE pos!).
// Grid: (n_q_heads + n_kv_heads, B, 1), Block: (head_dim, 1, 1)
// ============================================================================
extern "C" __global__ void qk_norm_imrope_kv_update_f16(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    float eps,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int max_seq,
    float freq_base,
    const int* __restrict__ pos_3d_ptr,       // optional [B, 3] (t, y, x)
    int rope_delta,                           // 1D offset when pos_3d_ptr == nullptr
    const int* __restrict__ d_rope_delta_ptr, // optional device ptr to rope_delta (CUDA Graph)
    int sect0,
    int sect1,
    int sect2,
    int k_type,
    int v_type
) {
    int h_idx = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    bool is_q = (h_idx < n_q_heads);
    int kh = is_q ? 0 : (h_idx - n_q_heads);
    if (!is_q && kh >= n_kv_heads) return;

    float* vec = is_q
        ? (q + ((size_t)b * n_q_heads + h_idx) * head_dim)
        : (k + ((size_t)b * n_kv_heads + kh) * head_dim);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;

    __shared__ float s_v[256];
    float val = vec[d];

    if (norm_w != nullptr) {
        float ss = warp_reduce_sum(val * val);
        __shared__ float s_sum[8];
        if ((d & 31) == 0) s_sum[d >> 5] = ss;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            int nw = (head_dim + 31) >> 5;
            for (int w = 0; w < nw; ++w) tot += s_sum[w];
            s_sum[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        val = val * s_sum[0] * norm_w[d];
    }
    s_v[d] = val;
    __syncthreads();

    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int kv_pos = base_pos + b;
    float out_val = val;

    if (d < rope_dim) {
        int half_r = rope_dim >> 1;
        int pair_idx = (d < half_r) ? d : (d - half_r);
        float inv_freq = 1.0f / powf(freq_base, (float)(2 * pair_idx) / (float)rope_dim);

        int pos_val;
        if (pos_3d_ptr != nullptr) {
            int sect_dims = sect0 + sect1 + sect2;
            int sector = (sect_dims > 0) ? (pair_idx % sect_dims) : pair_idx;
            int axis = 0; // T
            if ((sector % 3) == 1 && sector < 3 * sect1) {
                axis = 1; // H (Y)
            } else if ((sector % 3) == 2 && sector < 3 * sect2) {
                axis = 2; // W (X)
            }
            pos_val = pos_3d_ptr[b * 3 + axis];
        } else {
            int rdelta = (d_rope_delta_ptr != nullptr) ? d_rope_delta_ptr[0] : rope_delta;
            pos_val = kv_pos + rdelta;
        }

        float angle = (float)pos_val * inv_freq;
        float c, s;
        __sincosf(angle, &s, &c);
        if (d < half_r) {
            float x1 = s_v[d + half_r];
            out_val = val * c - x1 * s;
        } else {
            float x0 = s_v[d - half_r];
            out_val = x0 * s + val * c;
        }
    }

    if (is_q) {
        vec[d] = out_val;
    } else if (kv_pos < max_seq) {
        size_t v_src = ((size_t)b * n_kv_heads + kh) * head_dim + d;
        size_t head_row_idx = (size_t)kv_pos * n_kv_heads + kh;
        kv_warp_store(k_cache, k_type, head_row_idx, head_dim, d, out_val);
        kv_warp_store(v_cache, v_type, head_row_idx, head_dim, d, v[v_src]);
    }
}
