// SPDX-License-Identifier: Apache-2.0
// The q8 tiles of tq_gemv_dp4a's packed products as a device function, for kernels that produce an input and can
// quantize it where they write it.
#pragma once
#include <cuda_fp16.h>

#include "libtrellis.h"

namespace tq_q8 {

// Each group of 32 consecutive lanes produces two tiles. Interleave the warp reductions, then
// store all groups under the same lane predicate.
template <int groups>
__device__ __forceinline__ void quantize(float (&value)[groups], int lane, int tile0, const __half* scales,
                                         int rows, tq_q8_tile* out) {
    float amax[groups];
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        amax[i] = fabsf(value[i]);
    }
#pragma unroll
    for (int o = 16; o; o /= 2) {
#pragma unroll
        for (int i = 0; i < groups; ++i) {
            amax[i] = fmaxf(amax[i], __shfl_xor_sync(0xffffffffu, amax[i], o));
        }
    }

    const int col = 16 * ((lane / 4) % 2) + 2 * (lane % 4);
    float d[groups];
    int acts[groups];
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        // Match the q8_1 quantizer in ggml-cuda, which is built with fast math.
        d[i] = amax[i] * (1.f / 127.f);
        const int q = amax[i] == 0.f ? 0 : int(roundf(__fdividef(value[i], d[i])));
        const int q0 = __shfl_sync(0xffffffffu, q, col);
        const int q1 = __shfl_sync(0xffffffffu, q, col + 1);
        const int q2 = __shfl_sync(0xffffffffu, q, col + 8);
        const int q3 = __shfl_sync(0xffffffffu, q, col + 9);
        const int lo = __byte_perm(q0, q1, 0x0040);
        const int hi = __byte_perm(q2, q3, 0x0040);
        acts[i] = __byte_perm(lo, hi, 0x5410);
    }
    if (lane < 8) {
#pragma unroll
        for (int i = 0; i < groups; ++i) {
            const int tile = tile0 + 2 * i + lane / 4;
            const float scale = __half2float(scales[tile]) * __half2float(__float2half(d[i]));
            const int act = acts[i];
            auto& group = out[tile * rows].groups[lane % 4];
            *reinterpret_cast<uint4*>(group.rep) =
                make_uint4(__byte_perm(act, 0, 0x0000), __byte_perm(act, 0, 0x1111),
                           __byte_perm(act, 0, 0x2222), __byte_perm(act, 0, 0x3333));
            *reinterpret_cast<uint4*>(&group.scale) =
                make_uint4(__float_as_uint(scale * 0.25f), uint32_t(-504 * __dp4a(act, 0x01010101, 0)), uint32_t(act), 0);
        }
    }
}

__device__ __forceinline__ void quantize32(float value, int lane, int tile0, const __half* scales, int rows,
                                           tq_q8_tile* out) {
    float v[] = {value};
    quantize(v, lane, tile0, scales, rows, out);
}

// The unnormalized 128-point Walsh-Hadamard of one 128-block held by a warp: lane l holds entries l, l + 32, l + 64,
// l + 96 in v[0..3]. Bits 0-4 by shuffle, bits 5-6 in registers.
__device__ __forceinline__ void hadamard128(float (&v)[4], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const bool hi = lane & h;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float o = __shfl_xor_sync(0xffffffffu, v[m], h);
            v[m] = hi ? o - v[m] : v[m] + o;
        }
    }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];  // h = 32
    v[0] = a + c, v[1] = b + d, v[2] = a - c, v[3] = b - d;                          // h = 64
}

// Quantize one 128-point Hadamard block held in a warp's registers.
__device__ __forceinline__ void quantize128(float (&v)[4], int base, int lane, const __half* scales, int rows,
                                            tq_q8_tile* out) {
    hadamard128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= 0x1.6a09e6p-4f;
    }
    quantize(v, lane, base / 16, scales, rows, out);
}

}  // namespace tq_q8
