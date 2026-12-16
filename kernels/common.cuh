#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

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
