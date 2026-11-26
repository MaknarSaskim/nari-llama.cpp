// SPDX-License-Identifier: Apache-2.0
#include "common.cuh"

namespace {

struct Q8Block {
    __half d, sum;
    int qs[8];
};
static_assert(sizeof(Q8Block) == 36 && alignof(Q8Block) == 4);

constexpr int WARPS = 8;
constexpr int ROWS = 4;

__device__ __forceinline__ int pack(int a, int b, int c, int d) {
    const unsigned ab = __byte_perm(a, b, 0x0051);
    const unsigned cd = __byte_perm(c, d, 0x0051);
    return __byte_perm(ab, cd, 0x5410);
}

// unsigned bytes of a times signed bytes of b, plus c
__device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// The masked bytes hold four times the digits. Scaling by 64 puts the signed grid value in byte 1.
__device__ __forceinline__ int decode_digit_sum(uint32_t state, uint32_t mult) {
    return static_cast<int>(__dp4a((state * mult) & 0xfcfcfcfcu, 0x40404040u, uint32_t(-126 * 256)));
}

template <int BITS>
__device__ __forceinline__ void decode_weights(const uint32_t (&w)[2 * tq::Plan<BITS>::ANCH],
                                               const tq::Plan<BITS>& plan, uint32_t mult, int (&v)[8]) {
    uint32_t r[tq::Plan<BITS>::ANCH];
    tq::anchors<BITS>(w, plan, r);
    v[0] = decode_digit_sum(tq::state<BITS, 0>(r), mult);
    v[1] = decode_digit_sum(tq::state<BITS, 1>(r), mult);
    v[2] = decode_digit_sum(tq::state<BITS, 2>(r), mult);
    v[3] = decode_digit_sum(tq::state<BITS, 3>(r), mult);
    v[4] = decode_digit_sum(tq::state<BITS, 4>(r), mult);
    v[5] = decode_digit_sum(tq::state<BITS, 5>(r), mult);
    v[6] = decode_digit_sum(tq::state<BITS, 6>(r), mult);
    v[7] = decode_digit_sum(tq::state<BITS, 7>(r), mult);
}

// Each warp decodes a 16x16 tile and keeps two outputs per group of four lanes.
// The warps cover different input tiles and reduce their partials in shared memory.
// Limit register use for the larger packed batches so more blocks fit per SM.
template <int BITS, int TOKENS, bool CONTIGUOUS = false, bool PREPACKED = false>
__global__ void __launch_bounds__(WARPS * 32, TOKENS <= 2 ? 1 : 4) gemv_dp4a(tq_matrix m, const void* activations, int rows, float* out) {
#if __CUDA_ARCH__ == 700
    const auto* x = static_cast<const Q8Block*>(activations);
    const auto* tiles = static_cast<const tq_q8_tile*>(activations);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane % 4, g = lane / 4;
    const int nt = blockIdx.x, token = TOKENS == 1 ? 0 : blockIdx.y * TOKENS;
    const unsigned kt = unsigned(m.K) / 16, xb = (kt + 1) / 2;
    const auto* codes = static_cast<const uint32_t*>(m.codes) + nt * m.tile_stride_n * (8 * BITS);
    const int64_t stride_k = CONTIGUOUS ? 1 : m.tile_stride_k;
    const auto* scale = static_cast<const __half*>(m.block_scale);
    const tq::Plan<BITS> plan(lane);
    float low[TOKENS] = {}, high[TOKENS] = {};
#pragma unroll 2
    for (unsigned k = warp; k < kt; k += WARPS) {
        const uint32_t* tile = codes + k * stride_k * (8 * BITS);
        uint32_t w[2 * tq::Plan<BITS>::ANCH];
#pragma unroll
        for (int a = 0; a < tq::Plan<BITS>::ANCH; ++a) {
            w[2 * a] = __ldg(tile + plan.lo[a]);
            w[2 * a + 1] = __ldg(tile + plan.hi[a]);
        }
        if constexpr (PREPACKED) {
            // 4 w = (sum of the masked product bytes) - 504, so dotting the masked products with the replicated
            // activation bytes and adding the stored -504 sum gives 4 times the q8 dot; the stored scale has the 1/4.
            uint32_t r[tq::Plan<BITS>::ANCH];
            tq::anchors<BITS>(w, plan, r);
            const uint32_t mult = m.mult;
            const uint32_t p0 = (tq::state<BITS, 0>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p1 = (tq::state<BITS, 1>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p2 = (tq::state<BITS, 2>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p3 = (tq::state<BITS, 3>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p4 = (tq::state<BITS, 4>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p5 = (tq::state<BITS, 5>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p6 = (tq::state<BITS, 6>(r) * mult) & 0xfcfcfcfcu;
            const uint32_t p7 = (tq::state<BITS, 7>(r) * mult) & 0xfcfcfcfcu;
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const auto& group = tiles[k * TOKENS + t].groups[q];
                const uint4 rep = __ldg(reinterpret_cast<const uint4*>(group.rep));
                const uint2 sb = __ldg(reinterpret_cast<const uint2*>(&group.scale));
                int lo = static_cast<int>(sb.y), hi = lo;
                lo = dp4a_us(p0, rep.x, lo);
                lo = dp4a_us(p1, rep.y, lo);
                lo = dp4a_us(p2, rep.z, lo);
                lo = dp4a_us(p3, rep.w, lo);
                hi = dp4a_us(p4, rep.x, hi);
                hi = dp4a_us(p5, rep.y, hi);
                hi = dp4a_us(p6, rep.z, hi);
                hi = dp4a_us(p7, rep.w, hi);
                const float s = __uint_as_float(sb.x);
                low[t] = fmaf(static_cast<float>(lo), s, low[t]);
                high[t] = fmaf(static_cast<float>(hi), s, high[t]);
            }
            continue;
        }
        int v[8];
        decode_weights<BITS>(w, plan, m.mult, v);
        const int vlo = pack(v[0], v[1], v[2], v[3]);
        const int vhi = pack(v[4], v[5], v[6], v[7]);
        const float s16 = CONTIGUOUS || scale ? __half2float(__ldg(scale + k)) : 1.f;
        const int word = 4 * (k % 2) + q / 2;
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (PREPACKED || TOKENS == 1 || token + t < rows) {
                int act;
                float s;
                if constexpr (PREPACKED) {
                    // Activations for the same input tile have fixed offsets across rows.
                    const uint64_t group = 0;  // unreachable: prepacked tiles take the branch above
                    act = static_cast<int>(group);
                    s = __uint_as_float(group >> 32);
                } else {
                    const Q8Block& a = x[static_cast<int64_t>(token + t) * xb + k / 2];
                    act = __byte_perm(__ldg(a.qs + word), __ldg(a.qs + word + 2), q % 2 ? 0x7632 : 0x5410);
                    s = s16 * __half2float(__ldg(&a.d));
                }
                low[t] = fmaf(static_cast<float>(__dp4a(vlo, act, 0)), s, low[t]);
                high[t] = fmaf(static_cast<float>(__dp4a(vhi, act, 0)), s, high[t]);
            }
        }
    }
    __shared__ float partial[TOKENS][WARPS][16];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        low[t] += __shfl_xor_sync(0xffffffffu, low[t], 1);
        low[t] += __shfl_xor_sync(0xffffffffu, low[t], 2);
        high[t] += __shfl_xor_sync(0xffffffffu, high[t], 1);
        high[t] += __shfl_xor_sync(0xffffffffu, high[t], 2);
        if (q == 0) {
            partial[t][warp][g] = low[t];
            partial[t][warp][g + 8] = high[t];
        }
    }
    __syncthreads();
    if (warp < TOKENS && lane < 16 && (PREPACKED || TOKENS == 1 || token + warp < rows)) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += partial[warp][w][lane];
        out[static_cast<int64_t>(token + warp) * m.N + nt * 16 + lane] = sum;
    }
#endif
}

// Each warp quantizes one q8_1 block, or four blocks after a 128-point input rotation.
template <bool HAD128>
__global__ void quantize_tiles(const float* x, int64_t stride, const float* pre, const __half* scales, int K,
                               int rows, tq_q8_tile* out) {
    x += blockIdx.y * stride;
    out += blockIdx.y;
    constexpr int GROUPS = HAD128 ? 4 : 1;
    const int lane = threadIdx.x % 32;
    const int base = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * (32 * GROUPS);
    if (base >= K) return;

    float v[GROUPS];
#pragma unroll
    for (int i = 0; i < GROUPS; ++i) {
        const int k = base + lane + 32 * i;
        v[i] = pre != nullptr ? x[k] * pre[k] : x[k];
    }
    if constexpr (HAD128) tq::hadamard128(v, lane);

    const int col = 16 * ((lane / 4) % 2) + 2 * (lane % 4);
#pragma unroll
    for (int i = 0; i < GROUPS; ++i) {
        const float value = HAD128 ? v[i] * 0x1.6a09e6p-4f : v[i];
        const float amax = tq::warp_max(fabsf(value));
        // Match the q8_1 quantizer in ggml-cuda, which is built with fast math.
        const float d = amax * (1.f / 127.f);
        const int q = amax == 0.f ? 0 : int(roundf(__fdividef(value, d)));
        const int q0 = __shfl_sync(0xffffffffu, q, col);
        const int q1 = __shfl_sync(0xffffffffu, q, col + 1);
        const int q2 = __shfl_sync(0xffffffffu, q, col + 8);
        const int q3 = __shfl_sync(0xffffffffu, q, col + 9);
        if (lane < 8) {
            const int tile = base / 16 + 2 * i + lane / 4;
            const int lo = __byte_perm(q0, q1, 0x0040);
            const int hi = __byte_perm(q2, q3, 0x0040);
            const float scale = __half2float(scales[tile]) * __half2float(__float2half(d));
            const int act = __byte_perm(lo, hi, 0x5410);
            auto& group = out[tile * rows].groups[lane % 4];
            *reinterpret_cast<uint4*>(group.rep) = make_uint4(__byte_perm(act, 0, 0x0000), __byte_perm(act, 0, 0x1111),
                                                              __byte_perm(act, 0, 0x2222), __byte_perm(act, 0, 0x3333));
            *reinterpret_cast<uint2*>(&group.scale) =
                make_uint2(__float_as_uint(scale * 0.25f), uint32_t(-504 * __dp4a(act, 0x01010101, 0)));
        }
    }
}

__device__ __forceinline__ int pack_legacy(int a, int b, int c, int d) {
    const unsigned ab = __byte_perm(a, b, 0x0040);
    const unsigned cd = __byte_perm(c, d, 0x0040);
    return __byte_perm(ab, cd, 0x5410);
}

// Each warp decodes a 16x16 tile and keeps two outputs per group of four lanes.
// The warps cover different input tiles and reduce their partials in shared memory.
// Keep the batch loop separate so ptxas can schedule it independently of the single-row path.
template <int BITS, int TOKENS>
__global__ void __launch_bounds__(WARPS * 32) legacy_gemv_dp4a(tq_matrix m, const Q8Block* x, int rows, float* out) {
#if __CUDA_ARCH__ == 700
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane % 4, g = lane / 4;
    const int nt = blockIdx.x, token = blockIdx.y * TOKENS;
    const int kt = m.K / 16, xb = (kt + 1) / 2;
    const auto* codes = static_cast<const uint32_t*>(m.codes) + nt * m.tile_stride_n * (8 * BITS);
    const auto* scale = static_cast<const __half*>(m.block_scale);
    const tq::Plan<BITS> plan(lane);
    float low[TOKENS] = {}, high[TOKENS] = {};
    for (int k = warp; k < kt; k += WARPS) {
        const uint32_t* tile = codes + k * m.tile_stride_k * (8 * BITS);
        uint32_t w[2 * tq::Plan<BITS>::ANCH];
#pragma unroll
        for (int a = 0; a < tq::Plan<BITS>::ANCH; ++a) {
            w[2 * a] = __ldg(tile + plan.lo[a]);
            w[2 * a + 1] = __ldg(tile + plan.hi[a]);
        }
        int v[8];
        tq::decode_ints<BITS>(w, plan, m.mult, v);
        const int vlo = pack_legacy(v[0], v[1], v[2], v[3]);
        const int vhi = pack_legacy(v[4], v[5], v[6], v[7]);
        const float s16 = scale ? __half2float(__ldg(scale + k)) : 1.f;
        const int word = 4 * (k % 2) + q / 2;
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (token + t < rows) {
                const Q8Block& a = x[static_cast<int64_t>(token + t) * xb + k / 2];
                const int act = __byte_perm(__ldg(a.qs + word), __ldg(a.qs + word + 2), q % 2 ? 0x7632 : 0x5410);
                const float s = s16 * __half2float(__ldg(&a.d));
                low[t] = fmaf(static_cast<float>(__dp4a(vlo, act, 0)), s, low[t]);
                high[t] = fmaf(static_cast<float>(__dp4a(vhi, act, 0)), s, high[t]);
            }
        }
    }
    __shared__ float partial[TOKENS][WARPS][16];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
        low[t] += __shfl_xor_sync(0xffffffffu, low[t], 1);
        low[t] += __shfl_xor_sync(0xffffffffu, low[t], 2);
        high[t] += __shfl_xor_sync(0xffffffffu, high[t], 1);
        high[t] += __shfl_xor_sync(0xffffffffu, high[t], 2);
        if (q == 0) {
            partial[t][warp][g] = low[t];
            partial[t][warp][g + 8] = high[t];
        }
    }
    __syncthreads();
    if (warp < TOKENS && lane < 16 && token + warp < rows) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += partial[warp][w][lane];
        out[static_cast<int64_t>(token + warp) * m.N + nt * 16 + lane] = sum;
    }
#endif
}

template <int BITS, int ROWS>
void launch_packed(const tq_matrix* m, const void* x, float* out, cudaStream_t stream) {
    gemv_dp4a<BITS, ROWS, true, true><<<m->N / 16, WARPS * 32, 0, stream>>>(*m, x, ROWS, out);
}

template <int BITS>
void launch_dp4a(const tq_matrix* m, const void* x, int rows, float* out, cudaStream_t stream, bool packed = false) {
    const int tiles = m->N / 16;
    if (packed) {
        switch (rows) {
            case 1: launch_packed<BITS, 1>(m, x, out, stream); break;
            case 2: launch_packed<BITS, 2>(m, x, out, stream); break;
            case 3: launch_packed<BITS, 3>(m, x, out, stream); break;
            case 4: launch_packed<BITS, 4>(m, x, out, stream); break;
            case 5: launch_packed<BITS, 5>(m, x, out, stream); break;
            case 6: launch_packed<BITS, 6>(m, x, out, stream); break;
            case 7: launch_packed<BITS, 7>(m, x, out, stream); break;
            default: launch_packed<BITS, 8>(m, x, out, stream); break;
        }
    } else if (rows == 1 && m->tile_stride_k == 1 && m->block_scale != nullptr) {
        gemv_dp4a<BITS, 1, true><<<tiles, WARPS * 32, 0, stream>>>(*m, x, rows, out);
    } else if (rows == 1) {
        gemv_dp4a<BITS, 1><<<tiles, WARPS * 32, 0, stream>>>(*m, x, rows, out);
    } else if (rows > ROWS && rows <= 8) {
        legacy_gemv_dp4a<BITS, 8><<<tiles, WARPS * 32, 0, stream>>>(*m, static_cast<const Q8Block*>(x), rows, out);
    } else {
        legacy_gemv_dp4a<BITS, ROWS><<<dim3(tiles, (rows + ROWS - 1) / ROWS), WARPS * 32, 0, stream>>>(
            *m, static_cast<const Q8Block*>(x), rows, out);
    }
}

int dispatch_dp4a(const tq_matrix* m, const void* x, int rows, float* out, cudaStream_t stream, bool packed) {
    switch (m->bits) {
        case 1: launch_dp4a<1>(m, x, rows, out, stream, packed); break;
        case 2: launch_dp4a<2>(m, x, rows, out, stream, packed); break;
        case 3: launch_dp4a<3>(m, x, rows, out, stream, packed); break;
        case 4: launch_dp4a<4>(m, x, rows, out, stream, packed); break;
        case 5: launch_dp4a<5>(m, x, rows, out, stream, packed); break;
        default: launch_dp4a<6>(m, x, rows, out, stream, packed); break;
    }
    return tq::check(cudaGetLastError(), "tq_gemv_dp4a launch");
}

}  // namespace

extern "C" int tq_gemv_dp4a(const tq_matrix* m, const void* x, int rows, float* out, void* stream) {
    if (int e = tq::check_matrix(m, 16, "tq_gemv_dp4a")) return e;
    if (x == nullptr || out == nullptr || rows < 1 || rows > 64)
        return tq::fail(TQ_E_ARG, "tq_gemv_dp4a: 1-64 rows and non-null x and out required");
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_gemv_dp4a: needs sm_70");
    return dispatch_dp4a(m, x, rows, out, static_cast<cudaStream_t>(stream), false);
}

extern "C" int tq_gemv_dp4a_f32_batch(const tq_matrix* m, const float* x, int64_t stride, int rows,
                                     const float* pre, int had128, tq_q8_tile* scratch, float* out, void* stream) {
    if (int e = tq::check_matrix(m, had128 ? 128 : 32, "tq_gemv_dp4a_f32_batch")) return e;
    constexpr int64_t max_f32_elements = INT64_MAX / sizeof(float);
    if (x == nullptr || scratch == nullptr || out == nullptr || m->block_scale == nullptr || m->tile_stride_k != 1 ||
        stride < m->K || rows < 1 || rows > 8 || (rows > 1 && stride > (max_f32_elements - m->K) / (rows - 1)))
        return tq::fail(TQ_E_ARG, "tq_gemv_dp4a_f32_batch: need 1-8 valid rows, contiguous tiles, scales and buffers");
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_gemv_dp4a_f32_batch: needs sm_70");
    constexpr int threads = 128;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* scale = static_cast<const __half*>(m->block_scale);
    if (had128) {
        quantize_tiles<true><<<dim3((m->K / 128 + 3) / 4, rows), threads, 0, s>>>(x, stride, pre, scale, m->K, rows, scratch);
    } else {
        quantize_tiles<false><<<dim3((m->K / 32 + 3) / 4, rows), threads, 0, s>>>(x, stride, pre, scale, m->K, rows, scratch);
    }
    if (int e = tq::check(cudaGetLastError(), "tq_gemv_dp4a_f32_batch quantize launch")) return e;
    return dispatch_dp4a(m, scratch, rows, out, s, true);
}

extern "C" int tq_gemv_dp4a_f32(const tq_matrix* m, const float* x, const float* pre, int had128, tq_q8_tile* scratch,
                               float* out, void* stream) {
    return tq_gemv_dp4a_f32_batch(m, x, m ? m->K : 0, 1, pre, had128, scratch, out, stream);
}
