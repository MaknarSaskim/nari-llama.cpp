// SPDX-License-Identifier: Apache-2.0
// Copyright Nari Labs
// libtrellis: decode to dense (tq_decode) and tile repacking (tq_repack).
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdio>

#include "common.cuh"

namespace {

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

constexpr int DW = 8;         // warps per CTA: 8 k-tiles of one output tile row (16 x 128 outputs)
constexpr int DSTRIDE = 132;  // floats per staged row (128 + 4)

// One CTA: output tile row n_tile (16 rows) x input tiles 8 blockIdx.x .. + 7. Warp w decodes tile (8 blockIdx.x + w,
// n_tile) into shared memory (fp32: v, or the exact product v * s16), then the CTA stores the 16 x 128 block with
// coalesced 16-byte stores.
template <int K, typename T, bool TRANSPOSE = false>
__global__ void __launch_bounds__(32 * DW) decode_k(const uint32_t* __restrict__ codes, int kt, int64_t sk, int64_t sn,
                                                     const __half* __restrict__ s16, uint32_t mult, int what, int nt0,
                                                     T* __restrict__ out, int64_t ld, int in_dim, int vec) {
    constexpr int WORDS = 8 * K;
    __shared__ float tile[16 * DSTRIDE];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
    const int i = blockIdx.x * DW + warp, j = nt0 + blockIdx.y;
    if (i < kt) {
        const uint32_t* p = codes + (i * sk + j * sn) * WORDS;
        const tq::Plan<K> plan(lane);
        uint32_t w[2 * tq::Plan<K>::ANCH];
#pragma unroll
        for (int x = 0; x < tq::Plan<K>::ANCH; ++x) {
            w[2 * x] = __ldg(p + plan.lo[x]);
            w[2 * x + 1] = __ldg(p + plan.hi[x]);
        }
        int v[8];
        tq::decode_ints<K>(w, plan, mult, v);
        const float s = what == TQ_W && s16 != nullptr ? __half2float(s16[i]) : 1.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = g + 8 * ((e >> 2) & 1), c = 16 * warp + 2 * q + (e & 1) + 8 * ((e >> 1) & 1);
            tile[r * DSTRIDE + c] = static_cast<float>(v[e]) * s;  // exact: |v| <= 126, s an fp16 value
        }
    }
    __syncthreads();
    if constexpr (TRANSPOSE) {
        const int c = threadIdx.x / 2;
        const int r0 = (threadIdx.x % 2) * 8;
        const int k = blockIdx.x * 128 + c;
        if (k < in_dim) {
            alignas(16) __half values[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                values[e] = __float2half_rn(tile[(r0 + e) * DSTRIDE + c]);
            }
            auto* dst = reinterpret_cast<__half*>(out) + int64_t(k) * ld + blockIdx.y * 16 + r0;
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(values);
        }
        return;
    }
    // thread t stores 8 consecutive outputs of row t / 16
    const int r = threadIdx.x / 16, c0 = (threadIdx.x % 16) * 8, k0 = blockIdx.x * 128 + c0;
    if (k0 >= in_dim) return;
    T* dst = out + (int64_t)(blockIdx.y * 16 + r) * ld + k0;
    const float* src = tile + r * DSTRIDE + c0;
    if (vec) {  // 16-byte aligned rows: whole vectors (k0 + 8 <= in_dim, since in_dim is a multiple of 16)
        if constexpr (sizeof(T) == 4) {
            reinterpret_cast<float4*>(dst)[0] = make_float4(src[0], src[1], src[2], src[3]);
            reinterpret_cast<float4*>(dst)[1] = make_float4(src[4], src[5], src[6], src[7]);
        } else {
            T h[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = from_f32<T>(src[e]);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = from_f32<T>(src[e]);
    }
}

template <int K, bool TRANSPOSE = false>
cudaError_t launch_decode(const tq_matrix* m, int what, int n0, int n_rows, void* out, tq_dtype ot, int64_t ld,
                          cudaStream_t s) {
    const int kt = m->K / 16;
    const dim3 grid((kt + DW - 1) / DW, n_rows / 16), block(32 * DW);
    const uint32_t* codes = static_cast<const uint32_t*>(m->codes);
    const __half* s16 = static_cast<const __half*>(m->block_scale);
    const size_t es = ot == TQ_F32 ? 4 : 2;
    const int vec = (reinterpret_cast<uintptr_t>(out) % 16 == 0) && ((ld * es) % 16 == 0);
    switch (ot) {
        case TQ_F32:
            decode_k<K, float><<<grid, block, 0, s>>>(codes, kt, m->tile_stride_k, m->tile_stride_n, s16, m->mult,
                                                      what, n0 / 16, static_cast<float*>(out), ld, m->K, vec);
            break;
        case TQ_BF16:
            decode_k<K, __nv_bfloat16><<<grid, block, 0, s>>>(codes, kt, m->tile_stride_k, m->tile_stride_n, s16,
                                                              m->mult, what, n0 / 16,
                                                              static_cast<__nv_bfloat16*>(out), ld, m->K, vec);
            break;
        default:
            decode_k<K, __half, TRANSPOSE><<<grid, block, 0, s>>>(codes, kt, m->tile_stride_k, m->tile_stride_n, s16, m->mult,
                                                       what, n0 / 16, static_cast<__half*>(out), ld, m->K, vec);
    }
    return cudaGetLastError();
}


template <int BITS>
__global__ void __launch_bounds__(256) tq_volta_fused_gemm_k(tq_matrix m, const __half* x, float* y, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda::wmma;
    constexpr int BM = 64, BT = 128, BK = 32, S = BK + 8;
    constexpr int WORDS = 8 * BITS;
    constexpr int FRAGMENTS = (BM * BT) / (16 * 16 * 8);
    __shared__ __align__(32) __half w_sh[BM][S];
    __shared__ __align__(32) __half x_sh[BT][S];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int out_first = blockIdx.x * BM, token_first = blockIdx.y * BT;
    const int out_fragment = warp % (BM / 16);
    const auto* codes = static_cast<const uint32_t*>(m.codes);
    const auto* scales = static_cast<const __half*>(m.block_scale);
    const tq::Plan<BITS> plan(lane);
    fragment<accumulator, 16, 16, 16, float> value[FRAGMENTS];
#pragma unroll
    for (int f = 0; f < FRAGMENTS; ++f) {
        fill_fragment(value[f], 0.f);
    }

    for (int k0 = 0; k0 < m.K; k0 += BK) {
        const int out_tile = warp / (BK / 16);
        const int k_tile = k0 / 16 + warp % (BK / 16);
        const int out_index = out_first / 16 + out_tile;
        int decoded[8] = {};
        float scale = 0.f;
        if (out_index < m.N / 16) {
            const uint32_t* data = codes + (int64_t(out_index) * m.tile_stride_n + int64_t(k_tile) * m.tile_stride_k) * WORDS;
            uint32_t words[2 * tq::Plan<BITS>::ANCH];
#pragma unroll
            for (int a = 0; a < tq::Plan<BITS>::ANCH; ++a) {
                words[2 * a] = __ldg(data + plan.lo[a]);
                words[2 * a + 1] = __ldg(data + plan.hi[a]);
            }
            tq::decode_ints<BITS>(words, plan, m.mult, decoded);
            scale = __half2float(scales[k_tile]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = 16 * out_tile + (lane >> 2) + 8 * (e >> 2);
            const int c = 16 * (warp % (BK / 16)) + 2 * (lane & 3) + 8 * ((e >> 1) & 1) + (e & 1);
            w_sh[r][c] = __float2half_rn(decoded[e] * scale);
        }

        for (int i = threadIdx.x; i < BT * BK / 8; i += blockDim.x) {
            const int token = i / (BK / 8), k = 8 * (i % (BK / 8));
            uint4 data{};
            if (token_first + token < rows) {
                data = *reinterpret_cast<const uint4*>(x + int64_t(token_first + token) * m.K + k0 + k);
            }
            *reinterpret_cast<uint4*>(&x_sh[token][k]) = data;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; k += 16) {
            fragment<matrix_a, 16, 16, 16, __half, row_major> w;
            load_matrix_sync(w, &w_sh[out_fragment * 16][k], S);
#pragma unroll
            for (int f = 0; f < FRAGMENTS; ++f) {
                const int token_fragment = (warp + 8 * f) / (BM / 16);
                fragment<matrix_b, 16, 16, 16, __half, col_major> a;
                load_matrix_sync(a, &x_sh[token_fragment * 16][k], S);
                mma_sync(value[f], w, a, value[f]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < FRAGMENTS; ++f) {
        const int token = token_first + 16 * ((warp + 8 * f) / (BM / 16));
        const int channel = out_first + 16 * out_fragment;
        if (token < rows && channel < m.N) {
            store_matrix_sync(y + int64_t(token) * m.N + channel, value[f], m.N, mem_col_major);
        }
    }
#endif
}

// ---- Volta small-batch GEMM (9-64 rows) -----------------------------------------------------------------------
// One CTA: 4 warps (one output tile each) x BT tokens x one split of K. Per chunk of KC k-tiles each warp decodes its
// weight tiles to fp16 in shared memory (once for all tokens), the CTA stages the tokens' fp16 inputs, and each warp
// multiplies its tiles with every 16-token fragment (wmma 16x16x16, fp32 accumulation). The next chunk's codes and
// inputs are loaded into registers before the products. Splits write fp32 partials that volta_small_reduce adds in order.
template <int BITS, int BT, int KC>
__global__ void __launch_bounds__(128) volta_small_k(tq_matrix m, const __half* __restrict__ x, float* __restrict__ y,
                                                      int rows, int chunks_per_split) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda::wmma;
    constexpr int TPW = 1, BM = 64, BK = 16 * KC, S = BK + 8, F = BT / 16;
    constexpr int WORDS = 8 * BITS, ANCH = tq::Plan<BITS>::ANCH;
    constexpr int XV = (BT * BK / 8 + 127) / 128;  // uint4 of x per thread and chunk
    __shared__ __align__(32) __half w_sh[BM][S];
    __shared__ __align__(32) __half x_sh[BT][S];
    __shared__ __align__(32) float stage[4][16 * 16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tile0 = (blockIdx.x * 4 + warp) * TPW;  // the warp's first output tile
    const int ntiles = m.N / 16;
    const int chunks = m.K / BK;
    const int c0 = blockIdx.y * chunks_per_split, c1 = min(chunks, c0 + chunks_per_split);
    const auto* codes = static_cast<const uint32_t*>(m.codes);
    const auto* scales = static_cast<const __half*>(m.block_scale);
    const tq::Plan<BITS> plan(lane);
    fragment<accumulator, 16, 16, 16, float> value[TPW][F];
#pragma unroll
    for (int t = 0; t < TPW; ++t)
#pragma unroll
        for (int f = 0; f < F; ++f) fill_fragment(value[t][f], 0.f);

    uint32_t words[TPW][KC][2 * ANCH];
    uint4 xr[XV];
    auto fetch = [&](int c) {
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            if (tile0 + t < ntiles) {
#pragma unroll
                for (int j = 0; j < KC; ++j) {
                    const uint32_t* data = codes + (int64_t(tile0 + t) * m.tile_stride_n + int64_t(KC * c + j) * m.tile_stride_k) * WORDS;
#pragma unroll
                    for (int a = 0; a < ANCH; ++a) {
                        words[t][j][2 * a] = __ldg(data + plan.lo[a]);
                        words[t][j][2 * a + 1] = __ldg(data + plan.hi[a]);
                    }
                }
            }
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) {
            const int i = threadIdx.x + 128 * v;
            const int token = i / (BK / 8), k = 8 * (i % (BK / 8));
            xr[v] = make_uint4(0, 0, 0, 0);
            if (i < BT * BK / 8 && token < rows) {
                xr[v] = *reinterpret_cast<const uint4*>(x + int64_t(token) * m.K + c * BK + k);
            }
        }
    };
    if (c0 < c1) fetch(c0);
    for (int c = c0; c < c1; ++c) {
#pragma unroll
        for (int t = 0; t < TPW; ++t) {
            if (tile0 + t < ntiles) {
#pragma unroll
                for (int j = 0; j < KC; ++j) {
                    // 4 v + 1528 as fp16 pairs, less 1528 (exact: 4 v), times s / 4 (exact): v s rounded once
                    uint32_t a[4];
                    tq::decode_raw<BITS>(words[t][j], plan, m.mult, a);
                    const __half2 s4 = __half2half2(__hmul(scales[KC * c + j], __float2half(0.25f)));
                    const __half2 bias = __half2half2(__float2half(1528.f));
                    const int r = 16 * (warp * TPW + t) + (lane >> 2), col = 16 * j + 2 * (lane & 3);
                    *reinterpret_cast<__half2*>(&w_sh[r][col]) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a[0]), bias), s4);
                    *reinterpret_cast<__half2*>(&w_sh[r + 8][col]) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a[1]), bias), s4);
                    *reinterpret_cast<__half2*>(&w_sh[r][col + 8]) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a[2]), bias), s4);
                    *reinterpret_cast<__half2*>(&w_sh[r + 8][col + 8]) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a[3]), bias), s4);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) {
            const int i = threadIdx.x + 128 * v;
            if (i < BT * BK / 8) *reinterpret_cast<uint4*>(&x_sh[i / (BK / 8)][8 * (i % (BK / 8))]) = xr[v];
        }
        __syncthreads();
        if (c + 1 < c1) fetch(c + 1);
#pragma unroll
        for (int k = 0; k < BK; k += 16) {
            fragment<matrix_b, 16, 16, 16, __half, col_major> b[F];
#pragma unroll
            for (int f = 0; f < F; ++f) load_matrix_sync(b[f], &x_sh[16 * f][k], S);
#pragma unroll
            for (int t = 0; t < TPW; ++t) {
                fragment<matrix_a, 16, 16, 16, __half, row_major> w;
                load_matrix_sync(w, &w_sh[16 * (warp * TPW + t)][k], S);
#pragma unroll
                for (int f = 0; f < F; ++f) mma_sync(value[t][f], w, b[f], value[t][f]);
            }
        }
        __syncthreads();
    }
    float* out = y + int64_t(blockIdx.y) * rows * m.N;
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
        if (tile0 + t >= ntiles) continue;
#pragma unroll
        for (int f = 0; f < F; ++f) {
            const int token = 16 * f;
            if (token + 16 <= rows) {
                store_matrix_sync(out + int64_t(token) * m.N + 16 * (tile0 + t), value[t][f], m.N, mem_col_major);
            } else if (token < rows) {
                store_matrix_sync(stage[warp], value[t][f], 16, mem_col_major);
                __syncwarp();
                for (int i = lane; i < 16 * (rows - token); i += 32) {
                    out[int64_t(token + i / 16) * m.N + 16 * (tile0 + t) + i % 16] = stage[warp][i];
                }
                __syncwarp();
            }
        }
    }
#endif
}

__global__ void volta_small_reduce(const float* __restrict__ partial, float* __restrict__ y, int64_t count, int splits) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        float sum = partial[i];
        for (int s = 1; s < splits; ++s) sum += partial[s * count + i];
        y[i] = sum;
    }
}

// splits of K for a shape: enough CTAs to fill the SMs, each split at least 16 chunks of 32 inputs
int volta_small_splits(int K, int N, int rows) {
    (void)rows;
    const int blocks = (N + 63) / 64, chunks = K / 32;
    int splits = 1;
    while (splits < 8 && blocks * splits < 320 && chunks / (splits * 2) >= 16) splits *= 2;
    return splits;
}

template <int BITS, int BT, int KC>
void launch_volta_small(const tq_matrix* m, const __half* x, int rows, float* y, int splits, cudaStream_t s) {
    const int chunks = m->K / (16 * KC), per = (chunks + splits - 1) / splits;
    volta_small_k<BITS, BT, KC><<<dim3((m->N + 63) / 64, splits), 128, 0, s>>>(*m, x, y, rows, per);
}

template <int BITS, int BT>
void launch_volta_small_bt(const tq_matrix* m, const __half* x, int rows, float* y, int splits, cudaStream_t s) {
    if (m->K % 64 == 0) launch_volta_small<BITS, BT, 4>(m, x, rows, y, splits, s);
    else launch_volta_small<BITS, BT, 2>(m, x, rows, y, splits, s);
}

template <int BITS>
void launch_volta_small_bits(const tq_matrix* m, const __half* x, int rows, float* y, int splits, cudaStream_t s) {
    if (rows <= 16) launch_volta_small_bt<BITS, 16>(m, x, rows, y, splits, s);
    else if (rows <= 32) launch_volta_small_bt<BITS, 32>(m, x, rows, y, splits, s);
    else if (rows <= 48) launch_volta_small_bt<BITS, 48>(m, x, rows, y, splits, s);
    else launch_volta_small_bt<BITS, 64>(m, x, rows, y, splits, s);
}

template <int BITS>
__global__ void decode_rows_k(tq_matrix m, const int32_t* ids, const float* pre, const float* post, int had128,
                              float* out) {
    constexpr int WORDS = 8 * BITS;
    constexpr int CHUNK = 128;
    const int lane = threadIdx.x % 32;
    const int base = (blockIdx.x * blockDim.x / 32 + threadIdx.x / 32) * CHUNK;
    if (base >= m.K) return;

    const int id = ids[blockIdx.y];
    const bool valid = id >= 0 && id < m.N;
    const int row = id % 16;
    const auto* codes = static_cast<const uint32_t*>(m.codes);
    const auto* scale = static_cast<const __half*>(m.block_scale);
    float v[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = base + lane + 32 * i;
        const int col = k % 16;
        if (valid && k < m.K) {
            const auto* tile = codes + (id / 16 * m.tile_stride_n + k / 16 * m.tile_stride_k) * WORDS;
            const int pos = 8 * (4 * (row % 8) + col % 8 / 2) + 4 * (row / 8) + 2 * (col / 8) + col % 2;
            const int start = ((pos + 1) * BITS - 16 + 256 * BITS) % (256 * BITS);
            const int word = start / 32;
            const uint64_t pair = (uint64_t(__ldg(tile + word)) << 32) | __ldg(tile + (word + 1) % WORDS);
            const uint32_t st = (pair >> (48 - start % 32)) & 0xffffu;
            v[i] = static_cast<float>(tq::v_int(st, m.mult)) * __half2float(__ldg(scale + k / 16));
        }
    }
    if (had128) tq::hadamard128(v, lane);
    const float row_scale = valid ? __ldg(post + id) : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = base + lane + 32 * i;
        if (k < m.K) {
            const float value = had128 ? v[i] * 0x1.6a09e6p-4f : v[i];
            out[static_cast<int64_t>(blockIdx.y) * m.K + k] = value * (__ldg(pre + k) * row_scale);
        }
    }
}

template <int BITS>
void launch_get_rows(const tq_matrix* m, const int32_t* ids, int rows, const float* pre, const float* post, int had128,
                     float* out, cudaStream_t stream) {
    const dim3 grid((static_cast<unsigned>(m->K) + 511) / 512, rows);
    decode_rows_k<BITS><<<grid, 128, 0, stream>>>(*m, ids, pre, post, had128, out);
}

// one thread per 16-byte unit (2 k units per tile of 8 k words)
__global__ void repack_k(const uint4* __restrict__ src, int64_t ssk, int64_t ssn, uint4* __restrict__ dst, int64_t dsk,
                         int64_t dsn, int units, int kt, int64_t total) {
    const int64_t u = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= total) return;
    const int64_t tile = u / units;
    const int part = static_cast<int>(u % units);
    const int64_t i = tile % kt, j = tile / kt;
    dst[(i * dsk + j * dsn) * units + part] = __ldg(src + (i * ssk + j * ssn) * units + part);
}

}  // namespace

namespace tq {
int check_matrix(const tq_matrix* m, int k_align, const char* fn) {
    static thread_local char msg[256];
    if (m == nullptr || m->codes == nullptr) {
        snprintf(msg, sizeof(msg), "%s: null matrix or codes", fn);
        return fail(TQ_E_ARG, msg);
    }
    if (m->bits < 1 || m->bits > 6 || m->K <= 0 || m->N <= 0 || m->K % k_align || m->N % 16) {
        snprintf(msg, sizeof(msg), "%s: bits must be 1-6, K a positive multiple of %d, N of 16 (bits %d, K %d, N %d)",
                 fn, k_align, m->bits, m->K, m->N);
        return fail(TQ_E_ARG, msg);
    }
    if (reinterpret_cast<uintptr_t>(m->codes) % 16) {
        snprintf(msg, sizeof(msg), "%s: codes must be 16-byte aligned", fn);
        return fail(TQ_E_ARG, msg);
    }
    return 0;
}
}  // namespace tq

extern "C" {
int tq_decode(const tq_matrix* m, int what, int n0, int n_rows, void* out, tq_dtype out_type, int64_t ld,
              void* stream) {
    if (int e = tq::check_matrix(m, 16, "tq_decode")) return e;
    if ((what != TQ_W && what != TQ_V) || n0 < 0 || n_rows <= 0 || n0 % 16 || n_rows % 16 || n0 + n_rows > m->N ||
        ld < m->K || out == nullptr || out_type < TQ_F32 || out_type > TQ_F16)
        return tq::fail(TQ_E_ARG, "tq_decode: what TQ_W or TQ_V, rows a 16-aligned range of [0, N), ld >= K");
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaError_t e;
    switch (m->bits) {
        case 1: e = launch_decode<1>(m, what, n0, n_rows, out, out_type, ld, s); break;
        case 2: e = launch_decode<2>(m, what, n0, n_rows, out, out_type, ld, s); break;
        case 3: e = launch_decode<3>(m, what, n0, n_rows, out, out_type, ld, s); break;
        case 4: e = launch_decode<4>(m, what, n0, n_rows, out, out_type, ld, s); break;
        case 5: e = launch_decode<5>(m, what, n0, n_rows, out, out_type, ld, s); break;
        default: e = launch_decode<6>(m, what, n0, n_rows, out, out_type, ld, s); break;
    }
    return tq::check(e, "tq_decode launch");
}


int tq_decode_transposed_f16(const tq_matrix* m, int n0, int n_rows, void* out, void* stream) {
    if (int e = tq::check_matrix(m, 16, "tq_decode_transposed_f16")) return e;
    if (n0 < 0 || n_rows <= 0 || n0 % 16 || n_rows % 16 || n0 > m->N - n_rows || !out ||
        reinterpret_cast<uintptr_t>(out) % 16 != 0) {
        return tq::fail(TQ_E_ARG, "invalid transposed decode range or buffer");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    cudaError_t error = cudaErrorInvalidValue;
#define TQ_TRANSPOSE_CASE(BITS) case BITS: error = launch_decode<BITS, true>(m, TQ_W, n0, n_rows, out, TQ_F16, n_rows, s); break
    switch (m->bits) {
        TQ_TRANSPOSE_CASE(1);
        TQ_TRANSPOSE_CASE(2);
        TQ_TRANSPOSE_CASE(3);
        TQ_TRANSPOSE_CASE(4);
        TQ_TRANSPOSE_CASE(5);
        TQ_TRANSPOSE_CASE(6);
    }
#undef TQ_TRANSPOSE_CASE
    return tq::check(error, "tq_decode_transposed_f16");
}

int tq_volta_gemm_fused(const tq_matrix* m, const void* half_rows, int rows, float* out, void* stream) {
    if (int e = tq::check_matrix(m, 32, "tq_volta_gemm_fused")) return e;
    if (rows <= 0 || rows % 16 || !half_rows || !out || !m->block_scale) {
        return tq::fail(TQ_E_ARG, "invalid tiled GEMM inputs");
    }
    const dim3 grid((m->N + 63) / 64, (rows + 127) / 128);
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const __half*>(half_rows);
#define TQ_FUSED_CASE(BITS) case BITS: tq_volta_fused_gemm_k<BITS><<<grid, 256, 0, s>>>(*m, x, out, rows); break
    switch (m->bits) {
        TQ_FUSED_CASE(1);
        TQ_FUSED_CASE(2);
        TQ_FUSED_CASE(3);
        TQ_FUSED_CASE(4);
        TQ_FUSED_CASE(5);
        TQ_FUSED_CASE(6);
    }
#undef TQ_FUSED_CASE
    return tq::check(cudaGetLastError(), "tq_volta_gemm_fused");
}

int tq_volta_small_splits(int K, int N, int rows) { return volta_small_splits(K, N, rows); }

int tq_volta_gemm_small(const tq_matrix* m, const void* half_rows, int rows, float* out, float* partial, int splits,
                        void* stream) {
    if (int e = tq::check_matrix(m, 32, "tq_volta_gemm_small")) return e;
    if (rows < 1 || rows > 64 || !half_rows || !out || !m->block_scale || splits < 1 || (splits > 1 && !partial) ||
        reinterpret_cast<uintptr_t>(half_rows) % 16 || m->K % 8) {
        return tq::fail(TQ_E_ARG, "tq_volta_gemm_small: 1-64 rows, fp16 inputs, scales and a partial buffer for splits");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const __half*>(half_rows);
    float* y = splits > 1 ? partial : out;
    switch (m->bits) {
        case 1: launch_volta_small_bits<1>(m, x, rows, y, splits, s); break;
        case 2: launch_volta_small_bits<2>(m, x, rows, y, splits, s); break;
        case 3: launch_volta_small_bits<3>(m, x, rows, y, splits, s); break;
        case 4: launch_volta_small_bits<4>(m, x, rows, y, splits, s); break;
        case 5: launch_volta_small_bits<5>(m, x, rows, y, splits, s); break;
        default: launch_volta_small_bits<6>(m, x, rows, y, splits, s); break;
    }
    if (splits > 1) {
        const int64_t count = int64_t(rows) * m->N;
        volta_small_reduce<<<(unsigned)std::min<int64_t>((count + 255) / 256, 65535), 256, 0, s>>>(partial, out, count, splits);
    }
    return tq::check(cudaGetLastError(), "tq_volta_gemm_small");
}

int tq_get_rows(const tq_matrix* m, const int32_t* ids, int rows, const float* pre, const float* post,
                int had128, float* out, void* stream) {
    if (int e = tq::check_matrix(m, had128 ? 128 : 16, "tq_get_rows")) return e;
    if (ids == nullptr || rows < 1 || rows > 65535 || m->block_scale == nullptr ||
        pre == nullptr || post == nullptr || out == nullptr) {
        return tq::fail(TQ_E_ARG, "tq_get_rows: 1-65535 rows, ids, scales, and output required");
    }
    const auto s = static_cast<cudaStream_t>(stream);
    switch (m->bits) {
        case 1: launch_get_rows<1>(m, ids, rows, pre, post, had128, out, s); break;
        case 2: launch_get_rows<2>(m, ids, rows, pre, post, had128, out, s); break;
        case 3: launch_get_rows<3>(m, ids, rows, pre, post, had128, out, s); break;
        case 4: launch_get_rows<4>(m, ids, rows, pre, post, had128, out, s); break;
        case 5: launch_get_rows<5>(m, ids, rows, pre, post, had128, out, s); break;
        default: launch_get_rows<6>(m, ids, rows, pre, post, had128, out, s); break;
    }
    return tq::check(cudaGetLastError(), "tq_get_rows launch");
}

int tq_repack(const void* src, int64_t src_stride_k, int64_t src_stride_n, void* dst, int64_t dst_stride_k,
              int64_t dst_stride_n, int bits, int K, int N, void* stream) {
    if (src == nullptr || dst == nullptr || bits < 1 || bits > 6 || K <= 0 || N <= 0 || K % 16 || N % 16 ||
        reinterpret_cast<uintptr_t>(src) % 16 || reinterpret_cast<uintptr_t>(dst) % 16)
        return tq::fail(TQ_E_ARG, "tq_repack: bits 1-6, K and N multiples of 16, 16-byte aligned buffers");
    const int units = 2 * bits, kt = K / 16;
    const int64_t total = (int64_t)kt * (N / 16) * units;
    repack_k<<<(unsigned)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(src), src_stride_k, src_stride_n, static_cast<uint4*>(dst), dst_stride_k,
        dst_stride_n, units, kt, total);
    return tq::check(cudaGetLastError(), "tq_repack launch");
}
}
