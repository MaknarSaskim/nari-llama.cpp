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
    const unsigned ab = __byte_perm(a, b, 0x0040);
    const unsigned cd = __byte_perm(c, d, 0x0040);
    return __byte_perm(ab, cd, 0x5410);
}

// Each warp decodes a 16x16 tile and keeps two outputs per group of four lanes.
// The warps cover different input tiles and reduce their partials in shared memory.
template <int BITS, int TOKENS>
__global__ void __launch_bounds__(WARPS * 32) gemv_dp4a(tq_matrix m, const Q8Block* x, int rows, float* out) {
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
        const int vlo = pack(v[0], v[1], v[2], v[3]);
        const int vhi = pack(v[4], v[5], v[6], v[7]);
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

template <int BITS>
void launch_dp4a(const tq_matrix* m, const Q8Block* x, int rows, float* out, cudaStream_t stream) {
    if (rows == 1) {
        gemv_dp4a<BITS, 1><<<m->N / 16, WARPS * 32, 0, stream>>>(*m, x, rows, out);
    } else {
        gemv_dp4a<BITS, ROWS><<<dim3(m->N / 16, (rows + ROWS - 1) / ROWS), WARPS * 32, 0, stream>>>(
            *m, x, rows, out);
    }
}

}  // namespace

extern "C" int tq_gemv_dp4a(const tq_matrix* m, const void* x, int rows, float* out, void* stream) {
    if (int e = tq::check_matrix(m, 16, "tq_gemv_dp4a")) return e;
    if (x == nullptr || out == nullptr || rows < 1 || rows > 64)
        return tq::fail(TQ_E_ARG, "tq_gemv_dp4a: 1-64 rows and non-null x and out required");
    if (tq::device_cc() != 70) return tq::fail(TQ_E_ARCH, "tq_gemv_dp4a: needs sm_70");
    const auto* q8 = static_cast<const Q8Block*>(x);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (m->bits) {
        case 1: launch_dp4a<1>(m, q8, rows, out, s); break;
        case 2: launch_dp4a<2>(m, q8, rows, out, s); break;
        case 3: launch_dp4a<3>(m, q8, rows, out, s); break;
        case 4: launch_dp4a<4>(m, q8, rows, out, s); break;
        case 5: launch_dp4a<5>(m, q8, rows, out, s); break;
        default: launch_dp4a<6>(m, q8, rows, out, s); break;
    }
    return tq::check(cudaGetLastError(), "tq_gemv_dp4a launch");
}
