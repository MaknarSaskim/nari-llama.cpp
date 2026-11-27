// SPDX-License-Identifier: Apache-2.0
// The q8 tiles of tq_gemv_dp4a's packed products as a device function, for kernels that produce an input and can
// quantize it where they write it.
#pragma once
#include <cuda_fp16.h>

#include "libtrellis.h"

namespace tq_q8 {

// A warp's 32 consecutive inputs (lane l: input 16 tile + l) as q8 tiles tile and tile + 1, rows apart per tile.
__device__ __forceinline__ void quantize32(float value, int lane, int tile0, const __half* scales, int rows,
                                           tq_q8_tile* out) {
    const int col = 16 * ((lane / 4) % 2) + 2 * (lane % 4);
    float amax = fabsf(value);
#pragma unroll
    for (int o = 16; o; o /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    // Match the q8_1 quantizer in ggml-cuda, which is built with fast math.
    const float d = amax * (1.f / 127.f);
    const int q = amax == 0.f ? 0 : int(roundf(__fdividef(value, d)));
    const int q0 = __shfl_sync(0xffffffffu, q, col);
    const int q1 = __shfl_sync(0xffffffffu, q, col + 1);
    const int q2 = __shfl_sync(0xffffffffu, q, col + 8);
    const int q3 = __shfl_sync(0xffffffffu, q, col + 9);
    if (lane < 8) {
        const int tile = tile0 + lane / 4;
        const int lo = __byte_perm(q0, q1, 0x0040);
        const int hi = __byte_perm(q2, q3, 0x0040);
        const float scale = __half2float(scales[tile]) * __half2float(__float2half(d));
        const int act = __byte_perm(lo, hi, 0x5410);
        auto& group = out[tile * rows].groups[lane % 4];
        *reinterpret_cast<uint4*>(group.rep) = make_uint4(__byte_perm(act, 0, 0x0000), __byte_perm(act, 0, 0x1111),
                                                          __byte_perm(act, 0, 0x2222), __byte_perm(act, 0, 0x3333));
        *reinterpret_cast<uint4*>(&group.scale) =
            make_uint4(__float_as_uint(scale * 0.25f), uint32_t(-504 * __dp4a(act, 0x01010101, 0)), uint32_t(act), 0);
    }
}

}  // namespace tq_q8
