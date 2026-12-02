// SPDX-License-Identifier: Apache-2.0
#include "common.cuh"
#include "libtrellis-q8.cuh"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {

struct Q8Block {
    __half d, sum;
    int qs[8];
};
static_assert(sizeof(Q8Block) == 36 && alignof(Q8Block) == 4);

constexpr int WARPS = 8;
constexpr int GROUP_MAX = 8;  // members of a group launch
#ifndef TQ_DECODE_ONCE
#define TQ_DECODE_ONCE 2
#endif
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

// One 16x16 tile at TOKENS prepacked activation rows (tiles: this input tile's rows). One row dots the masked decode
// products with replicated activation bytes (fewer instructions per weight); several rows decode the weights once and
// dot them with the plain bytes of each row, as the per-row cost then dominates.
template <int BITS, int TOKENS, bool compact = false>
__device__ __forceinline__ void packed_tile(const uint32_t (&w)[2 * tq::Plan<BITS>::ANCH], const tq::Plan<BITS>& plan,
                                            uint32_t mult, const tq_q8_tile* tiles, int q, float (&low)[TOKENS],
                                            float (&high)[TOKENS]) {
    if constexpr (compact || TOKENS >= TQ_DECODE_ONCE) {
        int v[8];
        decode_weights<BITS>(w, plan, mult, v);
        const int vlo = pack(v[0], v[1], v[2], v[3]);
        const int vhi = pack(v[4], v[5], v[6], v[7]);
        if constexpr (compact) {
            static_assert(TOKENS == 4);
            const uint4* words = reinterpret_cast<const uint4*>(tiles) + 2*q;
            const uint4 a = __ldg(words), b = __ldg(words + 1);
            const uint32_t values[] = {a.x, a.z, b.x, b.z};
            const uint32_t scales[] = {a.y, a.w, b.y, b.w};
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const int act = static_cast<int>(values[t]);
                const float scale = __uint_as_float(scales[t]);
                low[t] = fmaf(static_cast<float>(__dp4a(vlo, act, 0)), scale, low[t]);
                high[t] = fmaf(static_cast<float>(__dp4a(vhi, act, 0)), scale, high[t]);
            }
        } else {
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const auto& group = tiles[t].groups[q];
                // scale, bias, bytes and pad in one load
                const uint4 sa = __ldg(reinterpret_cast<const uint4*>(&group.scale));
                const int act = static_cast<int>(sa.z);
                const float s = 4.f * __uint_as_float(sa.x);  // the stored scale carries the replicated path's 1/4
                low[t] = fmaf(static_cast<float>(__dp4a(vlo, act, 0)), s, low[t]);
                high[t] = fmaf(static_cast<float>(__dp4a(vhi, act, 0)), s, high[t]);
            }
        }
        return;
    }
    // 4 w = (sum of the masked product bytes) - 504, so dotting the masked products with the replicated
    // activation bytes and adding the stored -504 sum gives 4 times the q8 dot; the stored scale has the 1/4.
    uint32_t r[tq::Plan<BITS>::ANCH];
    tq::anchors<BITS>(w, plan, r);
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
        const auto& group = tiles[t].groups[q];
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
}

// One block's 16 outputs nt of a contiguous matrix at TOKENS prepacked rows: each warp decodes every WARPS-th input
// tile, and the warps reduce in shared memory. post (or null) scales the outputs.
template <int BITS, int TOKENS, bool compact = false>
__device__ __forceinline__ void packed_block(const tq_matrix& m, const tq_q8_tile* tiles, int nt, float* out,
                                             const float* post, float (&partial)[TOKENS][WARPS][16]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int q = lane % 4, g = lane / 4;
    const unsigned kt = unsigned(m.K) / 16;
    const tq::Plan<BITS> plan(lane);
    const auto* codes = static_cast<const uint32_t*>(m.codes) + nt * m.tile_stride_n * (8 * BITS);
    float low[TOKENS] = {}, high[TOKENS] = {};
#pragma unroll 2
    for (unsigned k = warp; k < kt; k += WARPS) {
        const uint32_t* tile = codes + int64_t(k) * (8 * BITS);  // 64-bit: the compiler steps the pointer
        uint32_t w[2 * tq::Plan<BITS>::ANCH];
#pragma unroll
        for (int i = 0; i < tq::Plan<BITS>::ANCH; ++i) {
            w[2 * i] = __ldg(tile + plan.lo[i]);
            w[2 * i + 1] = __ldg(tile + plan.hi[i]);
        }
        packed_tile<BITS, TOKENS, compact>(w, plan, m.mult, tiles + int64_t(k) * (compact ? 1 : TOKENS), q, low, high);
    }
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
    if (warp < TOKENS && lane < 16) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += partial[warp][w][lane];
        const int n = nt * 16 + lane;
        out[static_cast<int64_t>(warp) * m.N + n] = post != nullptr ? sum * post[n] : sum;
    }
}

template <int BITS, int TOKENS>
__global__ void __launch_bounds__(WARPS * 32, TOKENS <= 2 ? 1 : 4) gemv_packed(tq_matrix m, const tq_q8_tile* tiles, float* out) {
#if __CUDA_ARCH__ == 700
    __shared__ float partial[TOKENS][WARPS][16];
    packed_block<BITS, TOKENS>(m, tiles, blockIdx.x, out, nullptr, partial);
#endif
}

struct PackedGroup {
    tq_matrix m[GROUP_MAX];
    const tq_q8_tile* tiles[GROUP_MAX];
    float* out[GROUP_MAX];
    const float* post[GROUP_MAX];
    int tile0[GROUP_MAX + 1];  // each member's first block
    int n;
};

// one launch over the output tiles of every member, in member order
template <int TOKENS, bool compact = false>
__global__ void __launch_bounds__(WARPS * 32, TOKENS <= 2 ? 1 : 4) gemv_packed_group(const __grid_constant__ PackedGroup g) {
#if __CUDA_ARCH__ == 700
    __shared__ float partial[TOKENS][WARPS][16];
    int i = 0;
    while (i + 1 < g.n && int(blockIdx.x) >= g.tile0[i + 1]) ++i;
    const tq_matrix& m = g.m[i];
    const int nt = blockIdx.x - g.tile0[i];
    switch (m.bits) {
        case 1: packed_block<1, TOKENS, compact>(m, g.tiles[i], nt, g.out[i], g.post[i], partial); break;
        case 2: packed_block<2, TOKENS, compact>(m, g.tiles[i], nt, g.out[i], g.post[i], partial); break;
        case 3: packed_block<3, TOKENS, compact>(m, g.tiles[i], nt, g.out[i], g.post[i], partial); break;
        case 4: packed_block<4, TOKENS, compact>(m, g.tiles[i], nt, g.out[i], g.post[i], partial); break;
        case 5: packed_block<5, TOKENS, compact>(m, g.tiles[i], nt, g.out[i], g.post[i], partial); break;
        default: packed_block<6, TOKENS, compact>(m, g.tiles[i], nt, g.out[i], g.post[i], partial); break;
    }
#endif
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
            packed_tile<BITS, TOKENS>(w, plan, m.mult, tiles + k * TOKENS, q, low, high);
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

__device__ __forceinline__ void quantize32(float value, int lane, int tile0, const __half* scales, int rows,
                                           tq_q8_tile* out) {
    tq_q8::quantize32(value, lane, tile0, scales, rows, out);
}

// Each warp quantizes one q8_1 block, or four blocks after a 128-point input rotation.
template <bool HAD128>
__device__ __forceinline__ void quantize_body(const float* x, int64_t stride, const float* pre, const __half* scales,
                                              int K, int rows, tq_q8_tile* out) {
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

#pragma unroll
    for (int i = 0; i < GROUPS; ++i) quantize32(HAD128 ? v[i] * 0x1.6a09e6p-4f : v[i], lane, base / 16 + 2 * i, scales, rows, out);
}

template <bool HAD128>
__global__ void quantize_tiles(const float* x, int64_t stride, const float* pre, const __half* scales, int K,
                               int rows, tq_q8_tile* out) {
    quantize_body<HAD128>(x, stride, pre, scales, K, rows, out);
}

struct QuantGroup {
    const float* pre[GROUP_MAX];
    const __half* scales[GROUP_MAX];
    tq_q8_tile* out[GROUP_MAX];
};

// blockIdx.z: the member
template <bool HAD128>
__global__ void quantize_group(const float* x, int64_t stride, const __grid_constant__ QuantGroup g, int K, int rows) {
    const int i = blockIdx.z;
    quantize_body<HAD128>(x, stride, g.pre[i], g.scales[i], K, rows, g.out[i]);
}


// ---- tq_linear_dp4a ---------------------------------------------------------------------------------------------
// Counters per linear (zero between launches, each launch puts them back): 1 producers done, 2 output blocks (or
// tiles) finished, 4.. the splits done per output tile, 260.. the output tiles done per output block.
constexpr int LIN_SLOTS = 1024, LIN_COUNTERS = 512, LIN_SPLIT0 = 4, LIN_GROUP0 = 260;
__device__ unsigned lin_counters[LIN_SLOTS * LIN_COUNTERS];

// A release add: the block's earlier writes (ordered by a barrier before it) are visible before the count is.
__device__ __forceinline__ unsigned add_release(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

// the shared memory a launch needs: an rht tile of its largest rotation, at least the partial sums of the product
int lin_smem(int in_block, int out_block) {
    const int b = std::max(in_block > 128 ? in_block : 0, out_block > 128 ? out_block : 0);
    return std::max<int>(WARPS * 16, b / 32 * 33) * int(sizeof(float));
}

template <int B>
__device__ __forceinline__ void lin_produce_rht(const tq_linear_args& a, int base, float* smem) {
    auto& tile = *reinterpret_cast<float (*)[B / 32][33]>(smem);
    tq::rht_row_stages<B, WARPS * 32>(a.x, a.pin, a.pre, base, tile);
    const auto* scales = static_cast<const __half*>(a.m.block_scale);
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < B / (WARPS * 32); ++i) {
        const int k = threadIdx.x + i * WARPS * 32;
        quantize32(tile[k / 32][lane] * a.in_c, lane, (base + k - lane) / 16, scales, 1, a.q8);
    }
}

template <int B>
__device__ __forceinline__ void lin_out_rht(const tq_linear_args& a, int base, float* smem) {
    auto& tile = *reinterpret_cast<float (*)[B / 32][33]>(smem);
    tq::rht_row_stages<B, WARPS * 32>(a.y, nullptr, nullptr, base, tile);
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < B / (WARPS * 32); ++i) {
        const int k = threadIdx.x + i * WARPS * 32, n = base + k;
        a.dst[a.pout_inv ? a.pout_inv[n] : n] = tile[k / 32][lane] * a.out_c * a.post[n];
    }
}

// one block of B inputs of row blockIdx.y: gather, pre, the rotation and the q8 tiles (rows apart)
template <int B>
__global__ void __launch_bounds__(B / 2) rht_quantize(const float* x, int64_t stride, const int32_t* pin,
                                                      const float* pre, const __half* scales, float c, int rows,
                                                      tq_q8_tile* out) {
    __shared__ float tile[B / 32][33];
    const int base = blockIdx.x * B;
    tq::rht_row_stages<B, B / 2>(x + blockIdx.y * stride, pin, pre, base, tile);
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int k = threadIdx.x + i * (B / 2);
        quantize32(tile[k / 32][lane] * c, lane, (base + k - lane) / 16, scales, rows, out + blockIdx.y);
    }
}

template <int BITS>
__global__ void __launch_bounds__(WARPS * 32, 5) linear_dp4a(const tq_linear_args a, unsigned* cnt, int producers,
                                                          int split) {
#if __CUDA_ARCH__ == 700
    extern __shared__ float smem[];
    __shared__ unsigned role;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int K = a.m.K, N = a.m.N;
    // The producers are the first blocks, which the hardware starts first, so they run before anyone waits on them.
    const unsigned blk = blockIdx.x;
    if (blk < unsigned(producers)) {
        if (a.in_block == 128) {
            const int base = (blk * WARPS + warp) * 128;
            if (base < K) {
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int k = base + lane + 32 * i;
                    v[i] = a.pre != nullptr ? a.x[k] * a.pre[k] : a.x[k];
                }
                tq::hadamard128(v, lane);
                const auto* scales = static_cast<const __half*>(a.m.block_scale);
#pragma unroll
                for (int i = 0; i < 4; ++i) quantize32(v[i] * 0x1.6a09e6p-4f, lane, base / 16 + 2 * i, scales, 1, a.q8);
            }
        } else if (a.in_block == 1024) {
            lin_produce_rht<1024>(a, blk * 1024, smem);
        } else {
            lin_produce_rht<2048>(a, blk * 2048, smem);
        }
        __syncthreads();
        if (threadIdx.x == 0) add_release(cnt + 1, 1u);
    } else {
        const unsigned u = blk - producers;
        const int nt = u / split, sk = u % split;
        const unsigned kt = unsigned(K) / 16, k0 = sk * kt / split, k1 = (sk + 1) * kt / split;
        const auto* codes = static_cast<const uint32_t*>(a.m.codes) + nt * a.m.tile_stride_n * (8 * BITS);
        const int q = lane % 4, g = lane / 4;
        const tq::Plan<BITS> plan(lane);
        float low[1] = {}, high[1] = {};
        // two tiles per step, both loaded before either is decoded, to keep the loads in flight; the pointers step
        // so the second tile's loads are immediate offsets of the first's
        constexpr int NW = 2 * tq::Plan<BITS>::ANCH, STEP = WARPS * 8 * BITS;
        const uint32_t* tile = codes + (k0 + warp) * (8 * BITS);
        const tq_q8_tile* act = a.q8 + k0 + warp;
        const uint32_t mult = a.m.mult;
        unsigned k = k0 + warp;
        uint32_t w0[NW], w1[NW];
        auto load2 = [&]() {
#pragma unroll
            for (int i = 0; i < tq::Plan<BITS>::ANCH; ++i) {
                w0[2 * i] = __ldg(tile + plan.lo[i]);
                w0[2 * i + 1] = __ldg(tile + plan.hi[i]);
                w1[2 * i] = __ldg(tile + STEP + plan.lo[i]);
                w1[2 * i + 1] = __ldg(tile + STEP + plan.hi[i]);
            }
        };
        // the weights do not depend on the producers: the first ones are in flight while the block waits
        if (k + WARPS < k1) load2();
        if (threadIdx.x == 0) {
            while (*reinterpret_cast<volatile unsigned*>(cnt + 1) < unsigned(producers)) __nanosleep(32);
        }
        __syncthreads();
        for (; k + WARPS < k1;) {
            packed_tile<BITS, 1>(w0, plan, mult, act, q, low, high);
            packed_tile<BITS, 1>(w1, plan, mult, act + WARPS, q, low, high);
            k += 2 * WARPS, tile += 2 * STEP, act += 2 * WARPS;
            if (k + WARPS < k1) load2();
        }
        if (k < k1) {
            uint32_t w0[NW];
#pragma unroll
            for (int i = 0; i < tq::Plan<BITS>::ANCH; ++i) {
                w0[2 * i] = __ldg(tile + plan.lo[i]);
                w0[2 * i + 1] = __ldg(tile + plan.hi[i]);
            }
            packed_tile<BITS, 1>(w0, plan, mult, act, q, low, high);
        }
        float (&partial)[WARPS][16] = *reinterpret_cast<float (*)[WARPS][16]>(smem);
        low[0] += __shfl_xor_sync(0xffffffffu, low[0], 1);
        low[0] += __shfl_xor_sync(0xffffffffu, low[0], 2);
        high[0] += __shfl_xor_sync(0xffffffffu, high[0], 1);
        high[0] += __shfl_xor_sync(0xffffffffu, high[0], 2);
        if (q == 0) {
            partial[warp][g] = low[0];
            partial[warp][g + 8] = high[0];
        }
        __syncthreads();
        const int n = nt * 16 + lane;
        float sum = 0;
        if (warp == 0 && lane < 16) {
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += partial[w][lane];
        }
        bool last = true, finisher = a.out_block == 0 && split == 1;
        if (split > 1) {
            // the last split of this output tile adds the partials in split order
            if (warp == 0 && lane < 16) a.part[sk * N + n] = sum;
            __syncthreads();
            if (threadIdx.x == 0) role = add_release(cnt + LIN_SPLIT0 + nt, 1u) == unsigned(split - 1);
            __syncthreads();
            last = role;
            finisher = last && a.out_block == 0;
            if (last && warp == 0 && lane < 16) {
                if (lane == 0) cnt[LIN_SPLIT0 + nt] = 0;
                sum = 0;
                for (int s2 = 0; s2 < split; ++s2) sum += __ldcg(a.part + s2 * N + n);
            }
        }
        if (last) {
            if (a.out_block == 0) {
                if (warp == 0 && lane < 16) a.dst[a.pout_inv ? a.pout_inv[n] : n] = sum * a.post[n];
            } else {
                // the last output tile of an output block rotates it
                if (warp == 0 && lane < 16) a.y[n] = sum;
                __syncthreads();
                const int grp = nt * 16 / a.out_block;
                if (threadIdx.x == 0) role = add_release(cnt + LIN_GROUP0 + grp, 1u) == unsigned(a.out_block / 16 - 1);
                __syncthreads();
                finisher = role;
                if (role) {
                    if (threadIdx.x == 0) cnt[LIN_GROUP0 + grp] = 0;
                    const int base = grp * a.out_block;
                    if (a.out_block == 128) {
                        if (warp == 0) {
                            float v[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) v[i] = __ldcg(a.y + base + lane + 32 * i);
                            tq::hadamard128(v, lane);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const int o = base + lane + 32 * i;
                                a.dst[a.pout_inv ? a.pout_inv[o] : o] = v[i] * a.out_c * a.post[o];
                            }
                        }
                    } else if (a.out_block == 1024) {
                        lin_out_rht<1024>(a, base, smem);
                    } else if (a.out_block == 2048) {
                        lin_out_rht<2048>(a, base, smem);
                    } else {
                        lin_out_rht<4096>(a, base, smem);
                    }
                }
            }
        }
        // the block finishing the last output block (or tile) knows every block is past the wait
        const unsigned units = a.out_block > 0 ? N / a.out_block : N / 16;
        if (finisher && threadIdx.x == 0 && atomicAdd(cnt + 2, 1u) == units - 1) {
            cnt[1] = 0;
            cnt[2] = 0;
        }
    }
#endif
}

// a counter slot per matrix, so launches on concurrent streams never share one (null: none left)
unsigned* lin_slot(const void* codes) {
    static std::unordered_map<const void*, int> slots;
    static unsigned* counters = nullptr;
    if (counters == nullptr && cudaGetSymbolAddress(reinterpret_cast<void**>(&counters), lin_counters) != cudaSuccess)
        return nullptr;
    auto it = slots.find(codes);
    if (it == slots.end()) {
        if (slots.size() >= size_t(LIN_SLOTS)) return nullptr;
        it = slots.emplace(codes, int(slots.size())).first;
    }
    return counters + size_t(it->second) * LIN_COUNTERS;
}

template <int BITS, int TOKENS>
__global__ void __launch_bounds__(WARPS * 32, TOKENS <= 2 ? 1 : 4) gemv_packed_out128(tq_matrix m, const tq_q8_tile* tiles,
                                                                                    float* y, tq_dp4a_out128 side,
                                                                                    unsigned* cnt) {
#if __CUDA_ARCH__ == 700
    __shared__ float partial[TOKENS][WARPS][16];
    __shared__ unsigned last;
    packed_block<BITS, TOKENS>(m, tiles, blockIdx.x, y, nullptr, partial);
    // the last of the eight output tiles of a 128-output block rotates it, as tq_rht does
    __syncthreads();
    const int grp = blockIdx.x / 8;
    if (threadIdx.x == 0) last = add_release(cnt + LIN_GROUP0 + grp, 1u) == 7;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) cnt[LIN_GROUP0 + grp] = 0;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp < TOKENS) {
        const int64_t row = int64_t(warp) * m.N + grp * 128;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __ldcg(y + row + lane + 32 * i);
        tq::hadamard128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = grp * 128 + lane + 32 * i;
            side.dst[row + lane + 32 * i] = v[i] * side.c * side.post[k];
        }
    }
#endif
}

int linear_split(int K, int N) {
    constexpr int target = 640;  // blocks to aim for: two per SM slot of a 16-output tile
    const int tiles = N / 16, kt = K / 16;
    if (tiles >= LIN_GROUP0 - LIN_SPLIT0 || tiles * 2 > target) return 1;
    return std::max(1, std::min(kt / (2 * WARPS), (target + tiles - 1) / tiles));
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
void launch_packed(const tq_matrix* m, const void* x, float* out, cudaStream_t stream, const tq_dp4a_out128* out128,
                   unsigned* cnt) {
    const auto* tiles = static_cast<const tq_q8_tile*>(x);
    if (out128 != nullptr) {
        gemv_packed_out128<BITS, ROWS><<<m->N / 16, WARPS * 32, 0, stream>>>(*m, tiles, out, *out128, cnt);
    } else {
        gemv_packed<BITS, ROWS><<<m->N / 16, WARPS * 32, 0, stream>>>(*m, tiles, out);
    }
}

template <int BITS>
void launch_dp4a(const tq_matrix* m, const void* x, int rows, float* out, cudaStream_t stream, bool packed = false,
                 const tq_dp4a_out128* out128 = nullptr, unsigned* cnt = nullptr) {
    const int tiles = m->N / 16;
    if (packed) {
        switch (rows) {
            case 1: launch_packed<BITS, 1>(m, x, out, stream, out128, cnt); break;
            case 2: launch_packed<BITS, 2>(m, x, out, stream, out128, cnt); break;
            case 3: launch_packed<BITS, 3>(m, x, out, stream, out128, cnt); break;
            case 4: launch_packed<BITS, 4>(m, x, out, stream, out128, cnt); break;
            case 5: launch_packed<BITS, 5>(m, x, out, stream, out128, cnt); break;
            case 6: launch_packed<BITS, 6>(m, x, out, stream, out128, cnt); break;
            case 7: launch_packed<BITS, 7>(m, x, out, stream, out128, cnt); break;
            default: launch_packed<BITS, 8>(m, x, out, stream, out128, cnt); break;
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

int dispatch_dp4a(const tq_matrix* m, const void* x, int rows, float* out, cudaStream_t stream, bool packed,
                  const tq_dp4a_out128* out128 = nullptr) {
    unsigned* cnt = nullptr;
    if (out128 != nullptr) {
        if (!packed || m->N % 128 || m->N / 128 > LIN_COUNTERS - LIN_GROUP0 || (cnt = lin_slot(m->codes)) == nullptr)
            return tq::fail(TQ_E_ARG, "tq_gemv_dp4a: the 128-point output side needs packed rows and a counter slot");
    }
    switch (m->bits) {
        case 1: launch_dp4a<1>(m, x, rows, out, stream, packed, out128, cnt); break;
        case 2: launch_dp4a<2>(m, x, rows, out, stream, packed, out128, cnt); break;
        case 3: launch_dp4a<3>(m, x, rows, out, stream, packed, out128, cnt); break;
        case 4: launch_dp4a<4>(m, x, rows, out, stream, packed, out128, cnt); break;
        case 5: launch_dp4a<5>(m, x, rows, out, stream, packed, out128, cnt); break;
        default: launch_dp4a<6>(m, x, rows, out, stream, packed, out128, cnt); break;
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
                                     const float* pre, int had128, tq_q8_tile* scratch, float* out,
                                     const tq_dp4a_out128* out128, void* stream) {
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
    return dispatch_dp4a(m, scratch, rows, out, s, true, out128);
}

extern "C" int tq_gemv_dp4a_f32(const tq_matrix* m, const float* x, const float* pre, int had128, tq_q8_tile* scratch,
                               float* out, void* stream) {
    return tq_gemv_dp4a_f32_batch(m, x, m ? m->K : 0, 1, pre, had128, scratch, out, nullptr, stream);
}

extern "C" int tq_linear_dp4a_split(int K, int N) { return linear_split(K, N); }

extern "C" int tq_linear_dp4a(const tq_linear_args* a, void* stream) {
    if (a == nullptr) return tq::fail(TQ_E_ARG, "tq_linear_dp4a: null args");
    const tq_matrix& m = a->m;
    if (int e = tq::check_matrix(&m, 128, "tq_linear_dp4a")) return e;
    const int split = linear_split(m.K, m.N);
    const bool in_ok = (a->in_block == 128 && a->pin == nullptr) ||
                       ((a->in_block == 1024 || a->in_block == 2048) && m.K % a->in_block == 0);
    const bool out_ok = a->out_block == 0 || ((a->out_block == 128 || a->out_block == 1024 || a->out_block == 2048 ||
                                               a->out_block == 4096) && m.N % a->out_block == 0 &&
                                              m.N / a->out_block <= LIN_COUNTERS - LIN_GROUP0);
    if (a->x == nullptr || a->dst == nullptr || a->q8 == nullptr || a->post == nullptr || m.block_scale == nullptr ||
        m.tile_stride_k != 1 || !in_ok || !out_ok || (a->out_block > 0 && a->y == nullptr) ||
        (split > 1 && a->part == nullptr))
        return tq::fail(TQ_E_ARG, "tq_linear_dp4a: unsupported sides, layout or buffers");
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_linear_dp4a: needs sm_70");
    unsigned* cnt = lin_slot(m.codes);
    if (cnt == nullptr) return tq::fail(TQ_E_ARG, "tq_linear_dp4a: no counter slot");
    const int producers = a->in_block == 128 ? (m.K / 128 + WARPS - 1) / WARPS : m.K / a->in_block;
    const unsigned grid = producers + unsigned(m.N / 16) * split;
    const auto s = static_cast<cudaStream_t>(stream);
    const int smem = lin_smem(a->in_block, a->out_block);
    switch (m.bits) {
        case 1: linear_dp4a<1><<<grid, WARPS * 32, smem, s>>>(*a, cnt, producers, split); break;
        case 2: linear_dp4a<2><<<grid, WARPS * 32, smem, s>>>(*a, cnt, producers, split); break;
        case 3: linear_dp4a<3><<<grid, WARPS * 32, smem, s>>>(*a, cnt, producers, split); break;
        case 4: linear_dp4a<4><<<grid, WARPS * 32, smem, s>>>(*a, cnt, producers, split); break;
        case 5: linear_dp4a<5><<<grid, WARPS * 32, smem, s>>>(*a, cnt, producers, split); break;
        default: linear_dp4a<6><<<grid, WARPS * 32, smem, s>>>(*a, cnt, producers, split); break;
    }
    return tq::check(cudaGetLastError(), "tq_linear_dp4a launch");
}

// Four interleaved rows contribute 16 (bytes, scale) pairs per input tile.
static_assert(sizeof(tq_q8_tile) == 16 * sizeof(uint2));
static __global__ void compact_four_input(const tq_q8_tile* input, uint2* packed, int K) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(K)) return;
    const int row = i % 4, group = (i / 4) % 4;
    const size_t tile = size_t(blockIdx.y) * (K / 16) + i / 16;
    const auto& g = input[4*tile + row].groups[group];
    packed[16*tile + (i % 16)] = make_uint2(g.act, __float_as_uint(4.f * g.scale));
}

static int gemv_dp4a_group(int n, const tq_dp4a_member* members, const float* x, int64_t stride, int rows,
                           int had128, tq_q8_tile* scratch, bool quantized, void* stream, tq_q8_tile* compact = nullptr) {
    if (n < 1 || n > GROUP_MAX || members == nullptr || (x == nullptr && !quantized) || scratch == nullptr || rows < 1 ||
        rows > 8)
        return tq::fail(TQ_E_ARG, "tq_gemv_dp4a_group: 1-8 members and 1-8 rows with buffers required");
    const int K = members[0].m.K;
    QuantGroup qg = {};
    PackedGroup pg = {};
    pg.n = n;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        const tq_matrix& m = members[i].m;
        if (int e = tq::check_matrix(&m, had128 ? 128 : 32, "tq_gemv_dp4a_group")) return e;
        if (m.K != K || m.block_scale == nullptr || m.tile_stride_k != 1 || members[i].out == nullptr)
            return tq::fail(TQ_E_ARG, "tq_gemv_dp4a_group: members need one K, contiguous tiles, scales and outputs");
        qg.pre[i] = members[i].pre;
        qg.scales[i] = static_cast<const __half*>(m.block_scale);
        qg.out[i] = scratch + size_t(i) * rows * (K / 16);
        pg.m[i] = m;
        pg.tiles[i] = compact ? compact + size_t(i) * (K / 16) : qg.out[i];
        pg.out[i] = members[i].out;
        pg.post[i] = members[i].post;
        pg.tile0[i] = tiles;
        tiles += m.N / 16;
    }
    pg.tile0[n] = tiles;
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_gemv_dp4a_group: needs sm_70");
    const auto s = static_cast<cudaStream_t>(stream);
    constexpr int threads = 128;
    if (!quantized) {
        if (had128) {
            quantize_group<true><<<dim3((K / 128 + 3) / 4, rows, n), threads, 0, s>>>(x, stride, qg, K, rows);
        } else {
            quantize_group<false><<<dim3((K / 32 + 3) / 4, rows, n), threads, 0, s>>>(x, stride, qg, K, rows);
        }
        if (int e = tq::check(cudaGetLastError(), "tq_gemv_dp4a_group quantize launch")) return e;
    }
    if (compact) {
        compact_four_input<<<dim3((unsigned(K) + threads - 1) / threads, n), threads, 0, s>>>(
            scratch, reinterpret_cast<uint2*>(compact), K);
        if (int e = tq::check(cudaGetLastError(), "compact_four_input launch")) return e;
        gemv_packed_group<4, true><<<tiles, WARPS * 32, 0, s>>>(pg);
        return tq::check(cudaGetLastError(), "compact four-row GEMV launch");
    }
    switch (rows) {
        case 1: gemv_packed_group<1><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        case 2: gemv_packed_group<2><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        case 3: gemv_packed_group<3><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        case 4: gemv_packed_group<4><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        case 5: gemv_packed_group<5><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        case 6: gemv_packed_group<6><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        case 7: gemv_packed_group<7><<<tiles, WARPS * 32, 0, s>>>(pg); break;
        default: gemv_packed_group<8><<<tiles, WARPS * 32, 0, s>>>(pg); break;
    }
    return tq::check(cudaGetLastError(), "tq_gemv_dp4a_group launch");
}

extern "C" int tq_gemv_dp4a_group(int n, const tq_dp4a_member* members, const float* x, int64_t stride, int rows,
                                 int had128, tq_q8_tile* scratch, void* stream) {
    return gemv_dp4a_group(n, members, x, stride, rows, had128, scratch, false, stream);
}

extern "C" int tq_gemv_dp4a_group_four(int n, const tq_dp4a_member* members, const float* x, int64_t stride,
                                     int had128, tq_q8_tile* q8, tq_q8_tile* compact, void* stream) {
    if (!compact || compact == q8) return tq::fail(TQ_E_ARG, "four-row GEMV needs separate compact workspace");
    return gemv_dp4a_group(n, members, x, stride, 4, had128, q8, x == nullptr, stream, compact);
}

extern "C" int tq_gemv_dp4a_group_q8(int n, const tq_dp4a_member* members, int rows, int had128, tq_q8_tile* q8,
                                    void* stream) {
    return gemv_dp4a_group(n, members, nullptr, 0, rows, had128, q8, true, stream);
}

extern "C" int tq_gemv_dp4a_rht_batch(const tq_matrix* m, const float* x, int64_t stride, int rows, const int32_t* pin,
                                      const float* pre, int block, tq_q8_tile* scratch, float* out,
                                      const tq_dp4a_out128* out128, void* stream) {
    if (int e = tq::check_matrix(m, 32, "tq_gemv_dp4a_rht_batch")) return e;
    if (x == nullptr || scratch == nullptr || out == nullptr || m->block_scale == nullptr || m->tile_stride_k != 1 ||
        rows < 1 || rows > 8 || stride < m->K || (block != 1024 && block != 2048) || m->K % block)
        return tq::fail(TQ_E_ARG, "tq_gemv_dp4a_rht_batch: 1-8 rows, contiguous tiles, scales, a 1024 or 2048 block");
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_gemv_dp4a_rht_batch: needs sm_70");
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* scales = static_cast<const __half*>(m->block_scale);
    const float c = static_cast<float>(std::pow(static_cast<double>(block), -0.5));  // as tq_rht
    const dim3 grid(m->K / block, rows);
    if (block == 1024) {
        rht_quantize<1024><<<grid, 512, 0, s>>>(x, stride, pin, pre, scales, c, rows, scratch);
    } else {
        rht_quantize<2048><<<grid, 1024, 0, s>>>(x, stride, pin, pre, scales, c, rows, scratch);
    }
    if (int e = tq::check(cudaGetLastError(), "tq_gemv_dp4a_rht_batch quantize launch")) return e;
    return dispatch_dp4a(m, scratch, rows, out, s, true, out128);
}

extern "C" int tq_gemv_dp4a_q8(const tq_matrix* m, const tq_q8_tile* tiles, int rows, float* out,
                               const tq_dp4a_out128* out128, void* stream) {
    if (int e = tq::check_matrix(m, 32, "tq_gemv_dp4a_q8")) return e;
    if (tiles == nullptr || out == nullptr || rows < 1 || rows > 8 || m->tile_stride_k != 1)
        return tq::fail(TQ_E_ARG, "tq_gemv_dp4a_q8: 1-8 rows, contiguous tiles and buffers");
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_gemv_dp4a_q8: needs sm_70");
    return dispatch_dp4a(m, tiles, rows, out, static_cast<cudaStream_t>(stream), true, out128);
}
