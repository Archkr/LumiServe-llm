#pragma once
#if defined(__CUDACC_RTC__)
typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef short              int16_t;
typedef unsigned short     uint16_t;
typedef int                int32_t;
typedef unsigned int       uint32_t;
typedef long long          int64_t;
typedef unsigned long long uint64_t;
#if defined(__LP64__)
typedef unsigned long      size_t;
#else
typedef unsigned long long size_t;
#endif

__device__ __forceinline__ int __dp4a(int srcA, int srcB, int c) {
    int ret;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(ret) : "r"(srcA), "r"(srcB), "r"(c));
    return ret;
}
__device__ __forceinline__ unsigned int __dp4a(unsigned int srcA, unsigned int srcB, unsigned int c) {
    unsigned int ret;
    asm volatile("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(ret) : "r"(srcA), "r"(srcB), "r"(c));
    return ret;
}
#else
#include <stdint.h>
#endif

// Zero-STL portable FP16 primitives (direct PTX cvt.f32.f16 / cvt.rn.f16.f32).
// Avoids <cuda_fp16.h> -> MSVC <utility>/<yvals_core.h> STL version-lock failures
// so kernels compile cleanly across CUDA 12.0–13.x and VS 2019–2026!
typedef unsigned short __half;
struct __align__(4) __half2 {
    __half x;
    __half y;
};

__device__ __forceinline__ float __half2float(__half h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ __half __float2half(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}

__device__ __forceinline__ float __low2float(__half2 h2) {
    return __half2float(h2.x);
}

__device__ __forceinline__ float __high2float(__half2 h2) {
    return __half2float(h2.y);
}

// Exact GGML quantization block sizes & structs
#define QK4_0 32
#define QK5_0 32
#define QK8_0 32
#define QK8_1 32
#define QK_MXFP4 32
#define QK_K 256

struct __align__(2) block_q4_0 {
    __half d;
    uint8_t qs[16];
};

struct __align__(2) block_q4_1 {
    __half d;
    __half m;
    uint8_t qs[16];
};

struct __align__(2) block_q5_0 {
    __half d;
    uint8_t qh[4];
    uint8_t qs[16];
};

struct __align__(2) block_q8_0 {
    __half d;
    int8_t qs[32];
};

struct __align__(8) block_q8_1 {
    float2 ds; // x = d, y = d * sum(qs)
    int8_t qs[32];
};

struct __align__(1) block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

struct __align__(2) block_q2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    __half d;
    __half dmin;
};

struct __align__(2) block_q3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    __half d;
};

struct __align__(2) block_q4_K {
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct __align__(2) block_q5_K {
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct __align__(2) block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __half d;
};

__device__ __constant__ int8_t KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float bf16_to_fp32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_min(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// ============================================================================
// Quantized KV Cache Codecs (block size = 32 elements = 1 CUDA warp)
//   0 = F16  (64 B / 32 elems = 2.0000 B/elem)
//   1 = Q8_0 (34 B / 32 elems = 1.0625 B/elem, symmetric int8)
//   2 = Q5_0 (22 B / 32 elems = 0.6875 B/elem, symmetric int5)
//   3 = Q4_0 (18 B / 32 elems = 0.5625 B/elem, symmetric int4)
//   4 = Q4_1 (20 B / 32 elems = 0.6250 B/elem, asymmetric uint4 [min, max])
// ============================================================================
#define KV_F16  0
#define KV_Q8_0 1
#define KV_Q5_0 2
#define KV_Q4_0 3
#define KV_Q4_1 4

__device__ __forceinline__ void kv_warp_store(
    void* __restrict__ cache,
    int kv_type,
    size_t head_row_idx, // (size_t)pos * n_kv_heads + kh
    int head_dim,
    int d,               // thread element index [0 .. head_dim)
    float val
) {
    if (kv_type == KV_F16) {
        ((__half*)cache)[head_row_idx * (size_t)head_dim + (size_t)d] = __float2half(val);
        return;
    }
    int lane = d & 31;
    int sb = d >> 5;
    size_t blk_idx = head_row_idx * (size_t)(head_dim >> 5) + (size_t)sb;

    if (kv_type == KV_Q8_0) {
        float amax = warp_reduce_max(fabsf(val));
        amax = __shfl_sync(0xffffffffu, amax, 0);
        float sc = amax / 127.0f;
        float id = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * id)));
        block_q8_0* blk = ((block_q8_0*)cache) + blk_idx;
        blk->qs[lane] = (int8_t)q;
        if (lane == 0) blk->d = __float2half(sc);
    } else if (kv_type == KV_Q5_0) {
        float amax = warp_reduce_max(fabsf(val));
        amax = __shfl_sync(0xffffffffu, amax, 0);
        float sc = amax / 15.0f;
        float id = (sc > 0.0f) ? (15.0f / amax) : 0.0f;
        int qi = max(-15, min(15, __float2int_rn(val * id)));
        int q5 = qi + 16; // [1..31]
        int lo4 = q5 & 0x0F;
        int bit4 = (q5 >> 4) & 1;
        uint32_t qh_mask = __ballot_sync(0xffffffffu, bit4 != 0);
        int hi4 = __shfl_down_sync(0xffffffffu, lo4, 16);
        block_q5_0* blk = ((block_q5_0*)cache) + blk_idx;
        if (lane < 16) blk->qs[lane] = (uint8_t)(lo4 | (hi4 << 4));
        if (lane < 4)  blk->qh[lane] = (uint8_t)((qh_mask >> (lane * 8)) & 0xFFu);
        if (lane == 0) blk->d = __float2half(sc);
    } else if (kv_type == KV_Q4_0) {
        float amax = warp_reduce_max(fabsf(val));
        amax = __shfl_sync(0xffffffffu, amax, 0);
        float sc = amax / 7.0f;
        float id = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
        int qi = max(-7, min(7, __float2int_rn(val * id)));
        int q4 = qi + 8; // [1..15]
        int hi4 = __shfl_down_sync(0xffffffffu, q4, 16);
        block_q4_0* blk = ((block_q4_0*)cache) + blk_idx;
        if (lane < 16) blk->qs[lane] = (uint8_t)((q4 & 0x0F) | ((hi4 & 0x0F) << 4));
        if (lane == 0) blk->d = __float2half(sc);
    } else { // KV_Q4_1
        float vmin = warp_reduce_min(val);
        float vmax = warp_reduce_max(val);
        vmin = __shfl_sync(0xffffffffu, vmin, 0);
        vmax = __shfl_sync(0xffffffffu, vmax, 0);
        float span = vmax - vmin;
        float sc = span / 15.0f;
        float id = (sc > 0.0f) ? (15.0f / span) : 0.0f;
        int q4 = max(0, min(15, __float2int_rn((val - vmin) * id)));
        int hi4 = __shfl_down_sync(0xffffffffu, q4, 16);
        block_q4_1* blk = ((block_q4_1*)cache) + blk_idx;
        if (lane < 16) blk->qs[lane] = (uint8_t)((q4 & 0x0F) | ((hi4 & 0x0F) << 4));
        if (lane == 0) {
            blk->d = __float2half(sc);
            blk->m = __float2half(vmin);
        }
    }
}

template <int FixedType>
__device__ __forceinline__ float kv_warp_load(
    const void* __restrict__ cache,
    int runtime_type,
    size_t head_row_idx, // (size_t)t * n_kv_heads + kh
    int head_dim,
    int sb,              // 32-elem sub-block index r
    int lane             // [0..31]
) {
    const int ty = (FixedType >= 0) ? FixedType : runtime_type;
    if (ty == KV_F16) {
        int d = (sb << 5) + lane;
        return (d < head_dim)
            ? __half2float(((const __half*)cache)[head_row_idx * (size_t)head_dim + (size_t)d])
            : 0.0f;
    }
    size_t blk_idx = head_row_idx * (size_t)(head_dim >> 5) + (size_t)sb;
    if (ty == KV_Q8_0) {
        const block_q8_0* blk = ((const block_q8_0*)cache) + blk_idx;
        return __half2float(blk->d) * (float)blk->qs[lane];
    } else if (ty == KV_Q5_0) {
        const block_q5_0* blk = ((const block_q5_0*)cache) + blk_idx;
        uint8_t byte = blk->qs[lane & 15];
        int lo4 = (lane < 16) ? (byte & 0x0F) : (byte >> 4);
        int bit4 = (blk->qh[lane >> 3] >> (lane & 7)) & 1;
        int q = (lo4 | (bit4 << 4)) - 16;
        return __half2float(blk->d) * (float)q;
    } else if (ty == KV_Q4_0) {
        const block_q4_0* blk = ((const block_q4_0*)cache) + blk_idx;
        uint8_t byte = blk->qs[lane & 15];
        int q = (lane < 16) ? (byte & 0x0F) : (byte >> 4);
        return __half2float(blk->d) * (float)(q - 8);
    } else { // KV_Q4_1
        const block_q4_1* blk = ((const block_q4_1*)cache) + blk_idx;
        uint8_t byte = blk->qs[lane & 15];
        int q = (lane < 16) ? (byte & 0x0F) : (byte >> 4);
        return fmaf(__half2float(blk->d), (float)q, __half2float(blk->m));
    }
}

__device__ __forceinline__ int load_int32_unaligned(const void* p) {
    const uint8_t* b = (const uint8_t*)p;
    return (int)((uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24));
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void* p) {
    const uint8_t* b = (const uint8_t*)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* __restrict__ q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j    ] >> 6) << 4);
    }
}

// Pure-register Q4_K / Q5_K scale+min decoder directly from 3 uint32 header words (0 stack frame!)
// chunk in {0,1,2,3} decodes pair (sb_lo = 2*chunk, sb_hi = 2*chunk + 1).
__device__ __forceinline__ void get_scale_min_k4_chunk(
    int chunk,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    uint32_t* sc0,
    uint32_t* m0,
    uint32_t* sc1,
    uint32_t* m1
) {
    int shift = (chunk & 1) << 4;
    if (chunk < 2) {
        *sc0 = (s0 >> shift) & 63u;
        *sc1 = (s0 >> (shift + 8)) & 63u;
        *m0  = (s1 >> shift) & 63u;
        *m1  = (s1 >> (shift + 8)) & 63u;
    } else {
        uint32_t w0 = (s2 >> shift) & 0xFFu;
        uint32_t w1 = (s2 >> (shift + 8)) & 0xFFu;
        uint32_t y0 = (s0 >> shift) & 0xFFu;
        uint32_t y1 = (s0 >> (shift + 8)) & 0xFFu;
        uint32_t z0 = (s1 >> shift) & 0xFFu;
        uint32_t z1 = (s1 >> (shift + 8)) & 0xFFu;
        *sc0 = (w0 & 0x0Fu) | ((y0 >> 6) << 4);
        *m0  = (w0 >> 4)    | ((z0 >> 6) << 4);
        *sc1 = (w1 & 0x0Fu) | ((y1 >> 6) << 4);
        *m1  = (w1 >> 4)    | ((z1 >> 6) << 4);
    }
}
