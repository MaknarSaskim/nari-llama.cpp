// trellis-coded linear (GGML_OP_TRELLIS, see ggml_trellis_mul_mat) on CUDA through libtrellis.
// Steps: optional input gather, input transform (fused into the GEMV for 128-point blocks), tq_gemv for up to 64 columns or tq_gemm above, the output side and post, the optional output gather.
#include "trellis.cuh"

#ifdef GGML_CUDA_TRELLIS
#include "libtrellis.h"
#endif

bool ggml_cuda_trellis_get_rows_supported(const ggml_tensor * op, int cc) {
#ifdef TQ_HAS_GET_ROWS
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * ids = op->src[1];
    const int32_t * desc = (const int32_t *) op->op_params;
    return cc == GGML_CUDA_CC_VOLTA && op->src[5] == nullptr && ggml_is_trellis_type(w->type) &&
           w->ne[0] <= INT32_MAX && w->ne[1] <= INT32_MAX && ids->ne[0] <= 65535 &&
           ggml_is_contiguous(ids) && ggml_is_contiguous(op) &&
           (desc[3] == 0 || (desc[3] == 1 && desc[4] == 128));
#else
    GGML_UNUSED(op);
    GGML_UNUSED(cc);
    return false;
#endif
}

#ifdef GGML_CUDA_TRELLIS
#ifdef TQ_HAS_GEMV_DP4A
#include "quantize.cuh"
#include "norm.cuh"
#include "libtrellis-q8.cuh"

#include <unordered_map>
#endif
#include "unary.cuh"

#include <cmath>
#include <cstdlib>
#include <cstring>

#define TRELLIS_CHECK(call)                                                                   \
    do {                                                                                      \
        const int rc_ = (call);                                                               \
        if (rc_ != 0) {                                                                       \
            GGML_ABORT("trellis: %s failed (%d): %s", #call, rc_, tq_last_error());           \
        }                                                                                     \
    } while (0)

void ggml_cuda_op_trellis_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef TQ_HAS_GET_ROWS
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const int32_t * desc = (const int32_t *) dst->op_params;
    const int bits = w->type - GGML_TYPE_TRL1 + 1;
    const tq_matrix m = tq_matrix_rows(w->data, bits, w->ne[0], w->ne[1], dst->src[2]->data);
    TRELLIS_CHECK(tq_get_rows(&m, (const int32_t *) ids->data, ids->ne[0], (const float *) dst->src[3]->data,
                              (const float *) dst->src[4]->data, desc[3] == 1, (float *) dst->data, ctx.stream()));
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("trellis: this libtrellis build has no row decode");
#endif
}

// dst[t][j] = src[t][idx[j]] for j < n, t < rows
static __global__ void trellis_gather(const float * src, int64_t src_stride, const int32_t * idx, float * dst,
                                      int64_t dst_stride, int n) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t t = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        dst[t * dst_stride + j] = src[t * src_stride + idx[j]];
    }
}

static void trellis_gather_launch(const float * src, int64_t src_stride, const int32_t * idx, float * dst,
                                  int64_t dst_stride, int n, int64_t rows, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = std::min<int>((n + threads - 1) / threads, 64);
    for (int64_t r0 = 0; r0 < rows; r0 += 65535) {
        const int64_t nr = std::min<int64_t>(rows - r0, 65535);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(blocks, (unsigned) nr), threads, 0, stream);
        ggml_cuda_kernel_launch(trellis_gather, launch_params, src + r0 * src_stride, src_stride, idx, dst + r0 * dst_stride,
                                dst_stride, n);
    }
}

// up to 8 gathers of N x T products at once (an input group's output gathers): segment blockIdx.z,
// dst[t][j] = src[t][idx[j]] at stride n
struct trellis_gather_seg {
    const float * src;
    const int32_t * idx;
    float * dst;
    int n;
};
struct trellis_gather_set {
    trellis_gather_seg seg[8];
};

static __global__ void trellis_gather_multi(const trellis_gather_set set) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const trellis_gather_seg g = set.seg[blockIdx.z];
    const int64_t t = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < g.n; j += gridDim.x * blockDim.x) {
        g.dst[t * g.n + j] = g.src[t * g.n + g.idx[j]];
    }
}

static char * trellis_align256(char * p) {
    return (char *) (((uintptr_t) p + 255) & ~(uintptr_t) 255);
}

// the op's side description (op_params, the desc of ggml_trellis_mul_mat) and shapes
struct trellis_op {
    const ggml_tensor * w, * x, * s16, * pre, * post, * pin, * pout;
    int rows_kind, rows_block, rows_shards, cols_kind, cols_block, cols_shards, nparts;
    const int32_t * parts;
    int K, N, bits;
    int64_t T;

    explicit trellis_op(const ggml_tensor * dst) {
        w    = dst->src[0];
        x    = dst->src[1];
        s16  = dst->src[2];
        pre  = dst->src[3];
        post = dst->src[4];
        pin  = dst->src[5];
        pout = dst->src[6];
        const int32_t * d = (const int32_t *) dst->op_params;
        rows_kind   = d[0];
        rows_block  = d[1];
        rows_shards = d[2];
        cols_kind   = d[3];
        cols_block  = d[4];
        cols_shards = d[5];
        nparts      = d[6];
        parts       = d + 7;
        K = (int) w->ne[0];
        N = (int) w->ne[1];
        T = x->ne[1] * x->ne[2] * x->ne[3];
        bits = (int) w->type - (int) GGML_TYPE_TRL1 + 1;
    }
    tq_matrix matrix() const { return tq_matrix_rows(w->data, bits, K, N, s16->data); }
    bool in_fused() const { return cols_kind == 1 && cols_block == 128; }   // TQ_HAD128_IN
    bool out_fused() const { return rows_kind == 1 && rows_block == 128; }  // TQ_HAD128_OUT
    // the GEMV's post: the side's when it fuses (128-point) or there is none; else applied by the output side
    const float * gemv_post() const { return out_fused() || rows_kind == 0 ? (const float *) post->data : nullptr; }
};

// libtrellis's limits for a separate side of n entries: tq_rht blocks of 16-16384, tq_hadfull slices of at most 24576 with runs of at least 16
static bool trellis_side_supported(int64_t n, int kind, int block, int shards) {
    if (kind == 1) {
        return block >= 16 && block <= 16384;
    }
    if (kind == 2) {
        const int64_t len = n / shards;
        return len <= 24576 && len / ggml_trellis_hadfull_m(len) >= 16;
    }
    return true;
}

bool ggml_cuda_trellis_supported(const ggml_tensor * op, int cc) {
#ifdef TQ_HAS_GEMV_DP4A
    const bool volta = cc == GGML_CUDA_CC_VOLTA;
#else
    const bool volta = false;
#endif
    if (!volta && cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const int32_t * d = (const int32_t *) op->op_params;
    if (!ggml_is_trellis_type(w->type) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return false;
    }
    // columns evenly strided: T = ne1 ne2 ne3 rows of x at stride nb1
    if (x->nb[2] != x->nb[1] * x->ne[1] || x->nb[3] != x->nb[2] * x->ne[2] || !ggml_is_contiguous(op)) {
        return false;
    }
    if (d[6] < 0 || d[6] > 8 || !ggml_trellis_desc_supported(w->ne[0], w->ne[1], d, 7 + d[6])) {
        return false;
    }
    // tq_gemv / tq_gemm: K a multiple of 128, N within the GEMV's split counters
    if (w->ne[0] > INT32_MAX || w->ne[0] % (volta ? 16 : 128) != 0 || w->ne[1] > 2097152 ||
            ggml_nrows(x) > (volta ? 65535 : INT32_MAX)) {
        return false;
    }
    const trellis_op o(op);
    if (!trellis_side_supported(o.N, o.rows_kind, o.rows_block, o.rows_shards) ||
        !trellis_side_supported(o.K, o.cols_kind, o.cols_block, o.cols_shards)) {
        return false;
    }
    // a separate side runs over the T columns as rows of a launch grid
    const bool sep = (o.cols_kind != 0 && !o.in_fused()) || (o.rows_kind != 0 && !o.out_fused());
    return !sep || o.T <= 65535;
}

// after the product y (N x T): the output side unless it fused, with post; then (gather) the output gather into dst
static void trellis_out(const trellis_op & o, float * y, float * dst, cudaStream_t stream, bool gather = true) {
    const float * b = (const float *) o.post->data;
    if (o.rows_kind == 1 && !o.out_fused()) {
        TRELLIS_CHECK(tq_rht(y, o.N, y, o.N, (int) o.T, o.N, o.rows_block, nullptr, b, stream));
    } else if (o.rows_kind == 2) {
        const int * parts = o.nparts > 0 ? o.parts : nullptr;
        TRELLIS_CHECK(tq_hadfull(y, o.N, y, o.N, (int) o.T, o.N, parts, o.nparts, o.rows_shards, 1, nullptr, b, stream));
    }
    if (gather && o.pout != nullptr) {
        trellis_gather_launch(y, o.N, (const int32_t *) o.pout->data, dst, o.N, o.N, o.T, stream);
    }
}

#ifdef TQ_HAS_GEMV_DP4A
static_assert(QK8_1 == 32 && sizeof(block_q8_1) == 36 && offsetof(block_q8_1, qs) == 4);

template <typename T>
static __global__ void trellis_scale_rows(const float * src, int64_t stride, const float * scale, T * dst,
                                          int width, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int col = i % width;
        const float v = src[(i / width) * stride + col];
        dst[i] = scale != nullptr ? v * scale[col] : v;
    }
}

static bool trellis_trial(const char * expected) {
    const char * mode = std::getenv("NARIQ_TRELLIS_TRIAL");
    return mode && std::strcmp(mode, expected) == 0;
}

bool ggml_cuda_trellis_trial(const char * name) {
    return trellis_trial(name);
}

static __global__ void trellis_half_to_float(const half * src, float * dst, int n, int ld, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        dst[(i / n) * ld + i % n] = __half2float(src[i]);
    }
}

// Decode bounded slabs of output rows, reusing one dense buffer on this stream.
static void trellis_volta_gemm(ggml_backend_cuda_context & ctx, const tq_matrix & m, const float * x, int64_t xs,
                               const float * pre, int cols_block, int rows, float * y) {
    cudaStream_t stream = ctx.stream();
    const int K = m.K, N = m.N;
    ggml_cuda_pool_alloc<half> a(ctx.pool(), size_t(K) * rows);
    const auto count = int64_t(K) * rows;
    if (cols_block) {
        TRELLIS_CHECK(tq_rht_f16(x, xs, a.ptr, rows, K, cols_block, pre, stream));
    } else {
        trellis_scale_rows<<<std::min<int64_t>((count + 255) / 256, 65535), 256, 0, stream>>>(x, xs, pre, a.ptr, K, count);
    }

    // 9-64 rows: the weights are decoded once per output tile in the kernel, with no dense matrix in memory
    if (rows <= 64 && K % 32 == 0 && m.block_scale != nullptr && !trellis_trial("no-small-gemm")) {
        const int splits = tq_volta_small_splits(K, N, rows);
        ggml_cuda_pool_alloc<float> partial(ctx.pool());
        if (splits > 1) {
            partial.alloc(size_t(splits) * rows * N);
        }
        TRELLIS_CHECK(tq_volta_gemm_small(&m, a.ptr, rows, y, partial.ptr, splits, stream));
        return;
    }

    if (trellis_trial("wmma") && rows >= 512 && rows % 16 == 0 && K % 32 == 0) {
        TRELLIS_CHECK(tq_volta_gemm_fused(&m, a.ptr, rows, y, stream));
        return;
    }

    const size_t slab_mib = trellis_trial("slab32") ? 32 : trellis_trial("slab64") ? 64 : trellis_trial("slab256") ? 256 : 128;
    const size_t slab_bytes = slab_mib * 1024 * 1024;
    const int slab = std::min(N, std::max(16, int(slab_bytes / (sizeof(half) * size_t(K) * 16)) * 16));
    ggml_cuda_pool_alloc<half> w(ctx.pool(), size_t(K) * slab);
    ggml_cuda_pool_alloc<half> half_out(ctx.pool());
    const bool fp16 = trellis_trial("acc16"), transposed = trellis_trial("nn");
    if (fp16) {
        half_out.alloc(size_t(slab) * rows);
    }
    const float one = 1.f, zero = 0.f;
    const half one16 = __float2half(1.f), zero16 = __float2half(0.f);
    for (int n0 = 0; n0 < N; n0 += slab) {
        const int n = std::min(slab, N - n0);
        if (transposed) {
            TRELLIS_CHECK(tq_decode_transposed_f16(&m, n0, n, w.ptr, stream));
        } else {
            TRELLIS_CHECK(tq_decode(&m, TQ_W, n0, n, w.ptr, TQ_F16, K, stream));
        }
        const auto trans = transposed ? CUBLAS_OP_N : CUBLAS_OP_T;
        const int ld_w = transposed ? n : K;
        if (fp16) {
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), trans, CUBLAS_OP_N, n, rows, K,
                                     &one16, w.ptr, CUDA_R_16F, ld_w, a.ptr, CUDA_R_16F, K,
                                     &zero16, half_out.ptr, CUDA_R_16F, n, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            const auto outputs = int64_t(n) * rows;
            trellis_half_to_float<<<std::min<int64_t>((outputs + 255) / 256, 65535), 256, 0, stream>>>(
                half_out.ptr, y + n0, n, N, outputs);
        } else {
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), trans, CUBLAS_OP_N, n, rows, K,
                                     &one, w.ptr, CUDA_R_16F, ld_w, a.ptr, CUDA_R_16F, K,
                                     &zero, y + n0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

#ifdef TQ_HAS_LINEAR_DP4A
static __global__ void trellis_invert(const int32_t * idx, int32_t * inv, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        inv[idx[j]] = j;
    }
}

// the inverse of an output gather, made once per tensor: the fused linear scatters where the gather would read
static const int32_t * trellis_inverse(const ggml_tensor * idx, int n, cudaStream_t stream) {
    static std::unordered_map<const void *, int32_t *> cache;
    const auto it = cache.find(idx->data);
    if (it != cache.end()) {
        return it->second;
    }
    int32_t * inv = nullptr;
    CUDA_CHECK(cudaMalloc(&inv, sizeof(int32_t) * n));
    trellis_invert<<<(n + 255) / 256, 256, 0, stream>>>((const int32_t *) idx->data, inv, n);
    CUDA_CHECK(cudaGetLastError());
    cache.emplace(idx->data, inv);
    return inv;
}

// one column through tq_linear_dp4a when its sides are ones the fused kernel has
static bool trellis_volta_linear(ggml_backend_cuda_context & ctx, const trellis_op & o, bool had128, float * dst) {
    const bool in_ok = had128 ? o.pin == nullptr : o.cols_kind == 1 && (o.cols_block == 1024 || o.cols_block == 2048);
    const bool out_ok = o.rows_kind == 0 || (o.rows_kind == 1 && (o.rows_block == 128 || o.rows_block == 1024 ||
                                                                  o.rows_block == 2048 || o.rows_block == 4096));
    // Measured: a win where the separate launches' latencies dominate (few output tiles); the large linears lose more
    // to the in-kernel handoffs than the launches cost them.
    if (!in_ok || !out_ok || o.post == nullptr || o.N > 2048 || trellis_trial("no-linear")) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    tq_linear_args a = {};
    a.m = o.matrix();
    if (a.m.block_scale == nullptr || a.m.tile_stride_k != 1) {
        return false;
    }
    const int K = o.K, N = o.N;
    a.x = static_cast<const float *>(o.x->data);
    a.pin = o.pin != nullptr ? static_cast<const int32_t *>(o.pin->data) : nullptr;
    a.pre = static_cast<const float *>(o.pre->data);
    a.in_block = had128 ? 128 : o.cols_block;
    a.in_c = static_cast<float>(std::pow(static_cast<double>(a.in_block), -0.5));
    a.out_block = o.rows_kind == 1 ? o.rows_block : 0;
    a.out_c = a.out_block > 0 ? static_cast<float>(std::pow(static_cast<double>(a.out_block), -0.5)) : 1.f;
    a.post = static_cast<const float *>(o.post->data);
    a.pout_inv = o.pout != nullptr ? trellis_inverse(o.pout, N, stream) : nullptr;
    a.dst = dst;
    const int split = tq_linear_dp4a_split(K, N);
    ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), K / 16);
    ggml_cuda_pool_alloc<float> y(ctx.pool());
    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (a.out_block > 0) {
        y.alloc(N);
    }
    if (split > 1) {
        part.alloc(size_t(split) * N);
    }
    a.q8 = q8.ptr;
    a.y = y.ptr;
    a.part = part.ptr;
    TRELLIS_CHECK(tq_linear_dp4a(&a, stream));
    return true;
}
#endif

// xin (or null): the input with its gather and input side already applied (K floats per row, no pre left)
// q8in (or null): the input already as the packed GEMV's q8 tiles (xin's role, quantized)
static void trellis_volta(ggml_backend_cuda_context & ctx, const trellis_op & o, float * dst, const float * xin = nullptr,
                          const tq_q8_tile * q8in = nullptr) {
    cudaStream_t stream = ctx.stream();
    const int K = o.K, N = o.N, rows = o.T;
    const float * x = xin != nullptr ? xin : static_cast<const float *>(o.x->data);
    int64_t xs = xin != nullptr ? K : o.x->nb[1] / sizeof(float);
    const float * pre = xin != nullptr ? nullptr : static_cast<const float *>(o.pre->data);
    const bool side = xin == nullptr && q8in == nullptr;  // the gather and the input side are still to do
    const float * post = static_cast<const float *>(o.post->data);
    const tq_matrix m = o.matrix();
    constexpr int gemv_rows = 8;
#ifdef TQ_HAS_GEMV_DP4A_F32_BATCH
    const bool packed = rows <= gemv_rows && K % QK8_1 == 0;
#elif defined(TQ_HAS_GEMV_DP4A_F32)
    const bool packed = rows == 1 && K % QK8_1 == 0 && (o.cols_kind != 0 || pre == nullptr);
#else
    const bool packed = false;
#endif
    const bool had128 = side && packed && o.in_fused() && !trellis_trial("no-had-q8-fusion");
    const bool fuse_half = side && rows > gemv_rows && o.cols_kind == 1 && !trellis_trial("no-half-hadamard");
#ifdef TQ_HAS_GEMV_DP4A_RHT
    // a blockwise input side (and its gather) in the quantize launch
    const bool rht_q8 = side && packed && o.cols_kind == 1 && (o.cols_block == 1024 || o.cols_block == 2048) &&
                        !trellis_trial("no-rht-q8");
#else
    const bool rht_q8 = false;
#endif
    const bool rotate_f32 = side && o.cols_kind != 0 && !had128 && !fuse_half && !rht_q8;
#ifdef TQ_HAS_LINEAR_DP4A
    if (side && rows == 1 && packed && trellis_volta_linear(ctx, o, had128, dst)) {
        return;
    }
#endif
    ggml_cuda_pool_alloc<float> xbuf(ctx.pool());
    if ((side && o.pin != nullptr && !rht_q8) || rotate_f32 || (rows <= gemv_rows && !packed && pre != nullptr)) {
        xbuf.alloc(size_t(K) * rows);
    }
    if (side && o.pin != nullptr && !rht_q8) {
        trellis_gather_launch(x, xs, static_cast<const int32_t *>(o.pin->data), xbuf.ptr, K, K, rows, stream);
        x = xbuf.ptr;
        xs = K;
    }
    if (rotate_f32) {
        if (o.cols_kind == 1) {
            TRELLIS_CHECK(tq_rht(x, xs, xbuf.ptr, K, rows, K, o.cols_block, pre, nullptr, stream));
        } else {
            TRELLIS_CHECK(tq_hadfull(x, xs, xbuf.ptr, K, rows, K, nullptr, 0, o.cols_shards, 0, pre, nullptr, stream));
        }
        x = xbuf.ptr;
        xs = K;
        pre = nullptr;
    }

    float * y = dst;
    ggml_cuda_pool_alloc<float> ybuf(ctx.pool());
    if (o.pout != nullptr) {
        ybuf.alloc(size_t(N) * rows);
        y = ybuf.ptr;
    }
    // a 128-point output side in the GEMV launch: it writes the raw products to gy and the rotated ones to y
    const bool out128 = packed && o.out_fused() && o.pout == nullptr && N % 128 == 0 && !trellis_trial("no-out128");
    const tq_dp4a_out128 oside = {post, y, static_cast<float>(std::pow(128.0, -0.5))};
    const tq_dp4a_out128 * gside = out128 ? &oside : nullptr;
    ggml_cuda_pool_alloc<float> rawbuf(ctx.pool());
    float * gy = y;
    if (out128) {
        rawbuf.alloc(size_t(N) * rows);
        gy = rawbuf.ptr;
    }
#ifdef TQ_HAS_GEMV_DP4A_Q8
    if (q8in != nullptr) {
        GGML_ASSERT(packed);
        TRELLIS_CHECK(tq_gemv_dp4a_q8(&m, q8in, rows, gy, gside, stream));
    } else
#endif
#ifdef TQ_HAS_GEMV_DP4A_RHT
    if (rht_q8) {
        ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), size_t(K / 16) * rows);
        TRELLIS_CHECK(tq_gemv_dp4a_rht_batch(&m, x, xs, rows, o.pin != nullptr ? (const int32_t *) o.pin->data : nullptr,
                                             pre, o.cols_block, q8.ptr, gy, gside, stream));
    } else
#endif
#ifdef TQ_HAS_GEMV_DP4A_F32_BATCH
    if (packed) {
        ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), size_t(K / 16) * rows);
        TRELLIS_CHECK(tq_gemv_dp4a_f32_batch(&m, x, xs, rows, pre, had128, q8.ptr, gy, gside, stream));
    } else
#elif defined(TQ_HAS_GEMV_DP4A_F32)
    if (packed) {
        ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), K / 16);
        TRELLIS_CHECK(tq_gemv_dp4a_f32(&m, x, pre, had128, q8.ptr, y, stream));
    } else
#endif
    if (rows <= gemv_rows) {
        if (pre != nullptr) {
            const auto count = int64_t(K) * rows;
            trellis_scale_rows<<<(count + 255) / 256, 256, 0, stream>>>(x, xs, pre, xbuf.ptr, K, count);
            x = xbuf.ptr;
            xs = K;
        }
        const int64_t padded = (int64_t(K) + QK8_1 - 1) / QK8_1 * QK8_1;
        ggml_cuda_pool_alloc<block_q8_1> q8(ctx.pool(), padded / QK8_1 * rows);
        quantize_row_q8_1_cuda(x, q8.ptr, K, xs, xs * rows, xs * rows, padded, rows, 1, 1, stream);
        TRELLIS_CHECK(tq_gemv_dp4a(&m, q8.ptr, rows, y, stream));
    } else {
        trellis_volta_gemm(ctx, m, x, xs, pre, fuse_half ? o.cols_block : 0, rows, y);
    }

    if (out128) {
        // done by the GEMV
    } else if (o.rows_kind == 1) {
        TRELLIS_CHECK(tq_rht(y, N, y, N, rows, N, o.rows_block, nullptr, post, stream));
    } else if (o.rows_kind == 2) {
        const int * parts = o.nparts > 0 ? o.parts : nullptr;
        TRELLIS_CHECK(tq_hadfull(y, N, y, N, rows, N, parts, o.nparts, o.rows_shards, 1, nullptr, post, stream));
    } else {
        const auto count = int64_t(N) * rows;
        trellis_scale_rows<<<std::min<int64_t>((count + 255) / 256, 65535), 256, 0, stream>>>(y, N, post, y, N, count);
    }
    if (o.pout != nullptr) {
        trellis_gather_launch(y, N, static_cast<const int32_t *>(o.pout->data), dst, N, N, rows, stream);
    }
}
#endif

static void trellis_product(ggml_backend_cuda_context & ctx, const trellis_op & o, const float * xin, int64_t xs,
                            const float * gpre, int flags, float * dst);
static void trellis_product_rht(ggml_backend_cuda_context & ctx, const trellis_op & o, float * dst);

void ggml_cuda_op_trellis(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const trellis_op o(dst);
#ifdef TQ_HAS_GEMV_DP4A
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
        trellis_volta(ctx, o, static_cast<float *>(dst->data));
        return;
    }
#endif
    const int K = o.K;
    const int64_t T = o.T;
    cudaStream_t stream = ctx.stream();
    const float * a = (const float *) o.pre->data;

    // one column with a blockwise input side: the gather, pre and the side in the GEMV's activation launch
    if (T == 1 && o.cols_kind == 1 && o.cols_block >= 256 && o.cols_block <= 4096) {
        trellis_product_rht(ctx, o, (float *) dst->data);
        return;
    }

    // input: gather, then the side unless it fuses into the GEMV
    const float * xin = (const float *) o.x->data;
    int64_t xs = o.x->nb[1] / sizeof(float);
    const bool in_sep = (o.cols_kind == 1 && !o.in_fused()) || o.cols_kind == 2;
    ggml_cuda_pool_alloc<float> xbuf(ctx.pool());
    if (o.pin != nullptr || in_sep) {
        xbuf.alloc((size_t) K * T);
    }
    if (o.pin != nullptr) {
        trellis_gather_launch(xin, xs, (const int32_t *) o.pin->data, xbuf.ptr, K, K, T, stream);
        xin = xbuf.ptr;
        xs  = K;
    }
    int flags = 0;
    const float * gpre = nullptr;
    if (o.in_fused()) {
        flags |= TQ_HAD128_IN;
        gpre = a;
    } else if (o.cols_kind == 1) {
        TRELLIS_CHECK(tq_rht(xin, xs, xbuf.ptr, K, (int) T, K, o.cols_block, a, nullptr, stream));
        xin = xbuf.ptr;
        xs  = K;
    } else if (o.cols_kind == 2) {
        TRELLIS_CHECK(tq_hadfull(xin, xs, xbuf.ptr, K, (int) T, K, nullptr, 0, o.cols_shards, 0, a, nullptr, stream));
        xin = xbuf.ptr;
        xs  = K;
    } else {
        gpre = a;
    }

    trellis_product(ctx, o, xin, xs, gpre, flags, (float *) dst->data);
}

// the product of a prepared input xin (T rows of K at stride xs; gpre and flags & TQ_HAD128_IN as the input side leaves
// them), with the output side's post (and its 128-point Hadamard) fused where it can be; then the output side and the
// output gather into dst
static void trellis_product(ggml_backend_cuda_context & ctx, const trellis_op & o, const float * xin, int64_t xs,
                            const float * gpre, int flags, float * dst) {
    const int K = o.K, N = o.N;
    const int64_t T = o.T;
    cudaStream_t stream = ctx.stream();
    const tq_matrix m = o.matrix();
    float * y = dst;
    ggml_cuda_pool_alloc<float> ybuf(ctx.pool());
    if (o.pout != nullptr) {
        ybuf.alloc((size_t) N * T);
        y = ybuf.ptr;
    }
    if (o.out_fused()) {
        flags |= TQ_HAD128_OUT;
    }
    const float * gpost = o.gemv_post();
    if (T <= 64) {
        const size_t wsb = tq_gemv_workspace_bytes(K, N, (int) T);
        ggml_cuda_pool_alloc<char> wbuf(ctx.pool(), wsb + 256);
        char * ws = trellis_align256(wbuf.ptr);
        TRELLIS_CHECK(tq_gemv(&m, xin, TQ_F32, xs, (int) T, y, TQ_F32, N, gpre, gpost, flags, ws, wsb, stream));
    } else {
        const size_t wsb = tq_gemm_workspace_bytes(K, N, (int) T);
        ggml_cuda_pool_alloc<char> wbuf(ctx.pool(), wsb + 256);
        char * ws = trellis_align256(wbuf.ptr);
        TRELLIS_CHECK(tq_gemm(&m, xin, TQ_F32, xs, (int) T, y, TQ_F32, N, gpre, gpost, flags, ws, wsb, stream));
    }
    trellis_out(o, y, dst, stream);
}

// one column whose input side is a blockwise Hadamard of 256-4096 entries (with its input gather, if any): tq_gemv_rht,
// then the output side and gather as trellis_product
static void trellis_product_rht(ggml_backend_cuda_context & ctx, const trellis_op & o, float * dst) {
    cudaStream_t stream = ctx.stream();
    const tq_matrix m = o.matrix();
    float * y = dst;
    ggml_cuda_pool_alloc<float> ybuf(ctx.pool());
    if (o.pout != nullptr) {
        ybuf.alloc((size_t) o.N);
        y = ybuf.ptr;
    }
    const int flags = o.out_fused() ? TQ_HAD128_OUT : 0;
    const size_t wsb = tq_gemv_workspace_bytes(o.K, o.N, 1);
    ggml_cuda_pool_alloc<char> wbuf(ctx.pool(), wsb + 256);
    char * ws = trellis_align256(wbuf.ptr);
    TRELLIS_CHECK(tq_gemv_rht(&m, (const float *) o.x->data, o.pin != nullptr ? (const int32_t *) o.pin->data : nullptr,
                              o.cols_block, (const float *) o.pre->data, y, TQ_F32, o.gemv_post(), flags, ws, wsb,
                              stream));
    trellis_out(o, y, dst, stream);
}

static const int64_t TRELLIS_GROUP_OUTPUTS = 2097152;  // tq_gemv_group's outputs in all

// a member's blockwise output side at one column, run by tq_rht_rows with the others of its block size
struct trellis_rows_side {
    float * y;
    int n;
    const float * post;
    int block;
};

// a node that can join an input group: a coded linear at up to 64 columns, no input gather, an input side the GEMV fuses
static bool trellis_groupable(const ggml_tensor * t) {
    if (t->op != GGML_OP_TRELLIS || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_cuda_trellis_supported(t)) {
        return false;
    }
    const trellis_op o(t);
    return o.pin == nullptr && (o.cols_kind == 0 || o.in_fused()) && o.T <= 64;
}

// members of one group share how the input is prepared (Volta quantizes them in one launch)
static bool trellis_same_input_side(const ggml_tensor * a, const ggml_tensor * b) {
    const trellis_op oa(a), ob(b);
    return oa.in_fused() == ob.in_fused();
}

int ggml_cuda_trellis_group_size(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * a = cgraph->nodes[i];
    if (!trellis_groupable(a)) {
        return 1;
    }
    int n = 1;
    int64_t outputs = a->src[0]->ne[1];
    while (n < TRELLIS_GROUP_MAX && i + n < cgraph->n_nodes) {
        const ggml_tensor * b = cgraph->nodes[i + n];
        if (!trellis_groupable(b) || b->src[1] != a->src[1] || b->src[0]->ne[0] != a->src[0]->ne[0] ||
            !trellis_same_input_side(a, b) ||
            outputs + b->src[0]->ne[1] > TRELLIS_GROUP_OUTPUTS) {
            break;
        }
        outputs += b->src[0]->ne[1];
        ++n;
    }
    return n;
}

#ifdef TQ_HAS_GEMV_DP4A_GROUP_Q8
bool ggml_cuda_trellis_norm_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, int n, bool mlp_chain) {
    ggml_tensor * add = cgraph->nodes[i];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    norm_q8_set set = {};
    set.n = n;
    const int64_t K = mul->ne[0];
    const int64_t rows = ggml_nrows(mul);
    if (K > 16384 || K % 128 != 0 || rows > CUDA_TRELLIS_NORM_Q8_MAX_ROWS) {
        return false;
    }
    // These two Trellis inputs are read in the same kernel that writes ADD and MUL.
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * t = cgraph->nodes[i + 3 + j];
        const trellis_op o(t);
        const tq_matrix m = o.matrix();
        if (o.x != mul || o.T != rows || !o.in_fused() || m.block_scale == nullptr || m.tile_stride_k != 1 ||
            o.K != K || overlap(o.pre, add) || overlap(o.pre, mul) ||
            overlap(o.s16, add) || overlap(o.s16, mul)) {
            return false;
        }
        set.pre[j] = (const float *) o.pre->data;
        set.scales[j] = (const half *) m.block_scale;
    }
    ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), size_t(n) * rows * (K / 16));
    for (int j = 0; j < n; ++j) {
        set.out[j] = q8.ptr + size_t(j) * rows * (K / 16);
    }
    // Each member consumes MUL once via its activation input. Preserve any other uses and graph outputs.
    const bool store_dst = !ggml_node_has_n_uses(cgraph, i + 2, n);
    if (!ggml_cuda_op_add_rms_norm_q8(ctx, add, cgraph->nodes[i + 1], mul, set, store_dst)) {
        return false;
    }
    if (mlp_chain) {
        ggml_cuda_op_trellis_mlp_chain(ctx, cgraph->nodes + i + 3, q8.ptr);
    } else {
        ggml_cuda_op_trellis_group(ctx, cgraph->nodes + i + 3, n, q8.ptr);
    }
    return true;
}
#endif

// the group's products; with sides, then each member's output side and its gather (else the raw products in each dst)
static void trellis_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n, bool sides,
                          [[maybe_unused]] tq_q8_tile * pre_q8) {
    GGML_ASSERT(n >= 1 && n <= TRELLIS_GROUP_MAX);
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * x = nodes[0]->src[1];
    const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];
    const int64_t xs = x->nb[1] / sizeof(float);

    tq_matrix ms[TRELLIS_GROUP_MAX];
    void * outs[TRELLIS_GROUP_MAX];
    int64_t strides[TRELLIS_GROUP_MAX];
    const float * pre[TRELLIS_GROUP_MAX];
    const float * post[TRELLIS_GROUP_MAX];
    int flags[TRELLIS_GROUP_MAX];
    size_t y_total = 0;  // the members with an output gather write their product here first
    for (int i = 0; i < n; ++i) {
        const trellis_op o(nodes[i]);
        y_total += o.pout != nullptr ? (size_t) o.N * T : 0;
    }
    ggml_cuda_pool_alloc<float> ybuf(ctx.pool());
    if (y_total > 0) {
        ybuf.alloc(y_total);
    }
    float * yp = ybuf.ptr;
    for (int i = 0; i < n; ++i) {
        const trellis_op o(nodes[i]);
        GGML_ASSERT(o.x == x && o.T == T);
        ms[i] = o.matrix();
        pre[i] = (const float *) o.pre->data;
        post[i] = o.gemv_post();
        flags[i] = (o.in_fused() ? TQ_HAD128_IN : 0) | (o.out_fused() ? TQ_HAD128_OUT : 0);
        strides[i] = o.N;
        if (o.pout != nullptr) {
            GGML_ASSERT(sides);
            outs[i] = yp;
            yp += (size_t) o.N * T;
        } else {
            outs[i] = nodes[i]->data;
        }
    }
    const bool volta = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA;
#ifdef TQ_HAS_GEMV_DP4A_GROUP
    if (volta) {
        // one quantize and one product launch; the 128-point output sides stay separate (below)
        tq_dp4a_member mb[TRELLIS_GROUP_MAX];
        for (int i = 0; i < n; ++i) {
            const trellis_op o(nodes[i]);
            mb[i] = {ms[i], pre[i], o.rows_kind == 0 ? (const float *) o.post->data : nullptr, (float *) outs[i]};
        }
        const bool had128 = (flags[0] & TQ_HAD128_IN) != 0;
#ifdef TQ_HAS_GEMV_DP4A_GROUP_FOUR
        static const bool compact_four = [] {
            const char * mode = std::getenv("NARIQ_COMPACT_FOUR");
            return mode && std::strcmp(mode, "1") == 0;
        }();
        // Restrict the trial to the measured gate/up matrices. Both workspaces follow this stream's pool lifetime.
        if (compact_four && T == 4 && n == 2 && ms[0].K == 5120 && ms[0].N == 17408 && ms[1].N == 17408) {
            const size_t tiles = size_t(n) * (ms[0].K / 16);
            ggml_cuda_pool_alloc<tq_q8_tile> compact(ctx.pool(), tiles);
            ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool());
            if (!pre_q8) q8.alloc(T * tiles);
            TRELLIS_CHECK(tq_gemv_dp4a_group_four(n, mb, pre_q8 ? nullptr : (const float *) x->data, xs, had128,
                                                   pre_q8 ? pre_q8 : q8.ptr, compact.ptr, stream));
        } else
#endif
#ifdef TQ_HAS_GEMV_DP4A_GROUP_Q8
        if (pre_q8) {
            TRELLIS_CHECK(tq_gemv_dp4a_group_q8(n, mb, (int) T, had128, pre_q8, stream));
        } else
#endif
        {
            ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), size_t(n) * T * (ms[0].K / 16));
            TRELLIS_CHECK(tq_gemv_dp4a_group(n, mb, (const float *) x->data, xs, (int) T, had128, q8.ptr, stream));
        }
    } else
#endif
    {
        const size_t wsb = tq_gemv_group_workspace_bytes(n, ms, (int) T);
        ggml_cuda_pool_alloc<char> wbuf(ctx.pool(), wsb + 256);
        char * ws = trellis_align256(wbuf.ptr);
        TRELLIS_CHECK(tq_gemv_group(n, ms, x->data, TQ_F32, xs, (int) T, outs, TQ_F32, strides, pre, post, flags, ws,
                                    wsb, stream));
    }
    if (!sides) {
        return;
    }
    // the output sides (at one column, the blockwise ones in one launch per block size), then every member's output
    // gather in one launch
    trellis_rows_side rows[TRELLIS_GROUP_MAX];
    int nrows = 0;
    trellis_gather_set set = {};
    int nseg = 0, nmax = 0;
    for (int i = 0; i < n; ++i) {
        const trellis_op o(nodes[i]);
        if (volta && o.out_fused()) {
            TRELLIS_CHECK(tq_rht((float *) outs[i], o.N, (float *) outs[i], o.N, (int) T, o.N, 128, nullptr,
                                 (const float *) o.post->data, stream));
        } else if (T == 1 && o.rows_kind == 1 && !o.out_fused() && o.rows_block >= 256 && o.rows_block <= 4096) {
            rows[nrows++] = {(float *) outs[i], o.N, (const float *) o.post->data, o.rows_block};
        } else {
            trellis_out(o, (float *) outs[i], (float *) nodes[i]->data, stream, false);
        }
        if (o.pout != nullptr) {
            set.seg[nseg++] = {(const float *) outs[i], (const int32_t *) o.pout->data, (float *) nodes[i]->data, o.N};
            nmax = std::max(nmax, o.N);
        }
    }
    for (int i = 0; i < nrows; ++i) {
        const int block = rows[i].block;
        if (block == 0) {
            continue;
        }
        float * y[TRELLIS_GROUP_MAX];
        int len[TRELLIS_GROUP_MAX];
        const float * post[TRELLIS_GROUP_MAX];
        int m = 0;
        for (int j = i; j < nrows; ++j) {
            if (rows[j].block == block) {
                y[m]    = rows[j].y;
                len[m]  = rows[j].n;
                post[m] = rows[j].post;
                rows[j].block = 0;
                ++m;
            }
        }
        TRELLIS_CHECK(tq_rht_rows(m, y, len, post, block, stream));
    }
    if (nseg > 0) {
        const int threads = 256;
        const int blocks = std::min<int>((nmax + threads - 1) / threads, 64);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(blocks, (unsigned) T, nseg), threads, 0, stream);
        ggml_cuda_kernel_launch(trellis_gather_multi, launch_params, set);
    }
}

void ggml_cuda_op_trellis_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n, tq_q8_tile * pre_q8) {
    trellis_group(ctx, nodes, n, true, pre_q8);
}

// ---- the MLP chain: up and gate (an input group), swiglu(gate, up), down ------------------------------------------
// When up's and gate's output sides and down's input side are all rht<b> of one b, the two output rotations, the
// swiglu and down's input rotation run as one kernel over each block of b: x_d = H_b(pre_d * silu(g) * u) / sqrt(b)
// with g = post_g * H_b(gate) / sqrt(b), u likewise. The same float operations in the same order as tq_rht, ggml's
// swiglu and tq_rht one after another (the butterflies h = 1, 2, 4, ... as (a + b, a - b), then the scale, then post),
// so the same bytes.
// The butterflies h = 1 .. 16 E of a warp's 32 E entries (lane l, register e: entry l + 32 e) by shuffles and in
// registers, then h = 32 E .. b / 2 through shared memory, in order (libtrellis's rht_cta_k layout).
template <int E>
static __device__ __forceinline__ void trellis_warp_stages(float (&v)[E], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const bool hi = lane & h;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], h);
            v[e] = hi ? o - v[e] : v[e] + o;  // (a + b, a - b) of the pair (low a, high b)
        }
    }
#pragma unroll
    for (int g = 1; g < E; g *= 2) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            if (!(e & g)) {
                const float a = v[e], b = v[e + g];
                v[e]     = a + b;
                v[e + g] = a - b;
            }
        }
    }
}

static __device__ __forceinline__ void trellis_smem_stages(float * s0, float * s1, int b, int h0) {
    for (int h = h0; h < b; h *= 2) {
        __syncthreads();
        const int sh = __ffs(h) - 1;
        for (int i = threadIdx.x; i < b / 2; i += blockDim.x) {
            const int lo = ((i >> sh) << (sh + 1)) | (i & (h - 1)), hi = lo + h;
            float a = s0[lo];
            float c = s0[hi];
            s0[lo] = a + c;
            s0[hi] = a - c;
            if (s1 != nullptr) {
                a = s1[lo];
                c = s1[hi];
                s1[lo] = a + c;
                s1[hi] = a - c;
            }
        }
    }
    __syncthreads();
}

// one CTA of b / (32 E) warps per (block of b, column)
// q8 (or null): down's input as its packed GEMV's q8 tiles (scales: down's), in place of the floats xd
template <int E>
static __global__ void trellis_swiglu_rht(const float * __restrict__ g, const float * __restrict__ u,
                                          float * __restrict__ xd, int n, int b, float c,
                                          const float * __restrict__ post_g, const float * __restrict__ post_u,
                                          const float * __restrict__ pre_d, tq_q8_tile * q8 = nullptr,
                                          const half * scales = nullptr) {
    extern __shared__ float s[];
    float * sg = s;
    float * su = s + b;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int64_t t = blockIdx.y;
    const int k0 = blockIdx.x * b;
    float vg[E], vu[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const int k = 32 * E * warp + lane + 32 * e;
        vg[e] = g[t * n + k0 + k];
        vu[e] = u[t * n + k0 + k];
    }
    trellis_warp_stages<E>(vg, lane);
    trellis_warp_stages<E>(vu, lane);
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const int k = 32 * E * warp + lane + 32 * e;
        sg[k] = vg[e];
        su[k] = vu[e];
    }
    trellis_smem_stages(sg, su, b, 32 * E);
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const int k = 32 * E * warp + lane + 32 * e;
        const float gv = sg[k] * c * post_g[k0 + k];
        const float uv = su[k] * c * post_u[k0 + k];
        vg[e] = (ggml_cuda_op_silu_single(gv) * uv) * pre_d[k0 + k];
    }
    trellis_warp_stages<E>(vg, lane);
    __syncthreads();  // every thread has read its sg entries above before any rewrites them
#pragma unroll
    for (int e = 0; e < E; ++e) {
        sg[32 * E * warp + lane + 32 * e] = vg[e];
    }
    trellis_smem_stages(sg, nullptr, b, 32 * E);
    if (q8 != nullptr) {
        // a warp holds 32 consecutive entries per step, as tq_gemv_dp4a's quantize does
        for (int i = threadIdx.x; i < b; i += blockDim.x) {
            tq_q8::quantize32(sg[i] * c, lane, (k0 + i - lane) / 16, scales, (int) gridDim.y, q8 + t);
        }
        return;
    }
    for (int i = threadIdx.x; i < b; i += blockDim.x) {
        xd[t * n + k0 + i] = sg[i] * c;
    }
}

int ggml_cuda_trellis_mlp_chain(const ggml_cgraph * cgraph, int i) {
    if (i + 3 >= cgraph->n_nodes || ggml_cuda_trellis_group_size(cgraph, i) != 2) {
        return 0;
    }
    const ggml_tensor * glu = cgraph->nodes[i + 2];
    const ggml_tensor * down = cgraph->nodes[i + 3];
    if (glu->op != GGML_OP_GLU) {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr ||
        glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up = glu->src[1];
    const ggml_tensor * a = cgraph->nodes[i];
    const ggml_tensor * b = cgraph->nodes[i + 1];
    if (!((gate == a && up == b) || (gate == b && up == a))) {
        return 0;
    }
    if (down->op != GGML_OP_TRELLIS || down->src[1] != glu || !ggml_cuda_trellis_supported(down)) {
        return 0;
    }
    const trellis_op og(gate), ou(up), od(down);
    const int blk = og.rows_block;
    if (og.rows_kind != 1 || ou.rows_kind != 1 || ou.rows_block != blk || og.pout != nullptr || ou.pout != nullptr ||
        od.cols_kind != 1 || od.cols_block != blk || od.pin != nullptr || blk < 256 || blk > 4096 ||
        og.N != ou.N || od.K != og.N || og.N % blk != 0 || od.T != og.T) {
        return 0;
    }
    const ggml_op ops[4] = {GGML_OP_TRELLIS, GGML_OP_TRELLIS, GGML_OP_GLU, GGML_OP_TRELLIS};
    const int outputs[1] = {i + 3};
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, outputs, 1)) {
        return 0;
    }
    // No memory-range check: the chain reads and writes in the unfused order (x by the group; gate's and up's dst,
    // written raw, by the chain kernel into a pool buffer; that buffer by down, which writes its dst last), so down's
    // dst may share memory with x, gate or up (the allocator reuses them once read), as it may unfused.
    return 4;
}

void ggml_cuda_op_trellis_mlp_chain(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, tq_q8_tile * pre_q8) {
    const ggml_tensor * glu = nodes[2];
    ggml_tensor * down = nodes[3];
    const trellis_op og(glu->src[0]), ou(glu->src[1]), od(down);
    cudaStream_t stream = ctx.stream();
    const int blk = og.rows_block, n = og.N;
    const int64_t T = og.T;
    trellis_group(ctx, nodes, 2, false, pre_q8);  // the raw products into gate's and up's dst
#if defined(TQ_HAS_GEMV_DP4A_Q8)
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA && T <= 8 && !trellis_trial("no-chain-q8")) {
        // the chain kernel writes down's q8 tiles: no float input and no quantize launch
        const tq_matrix md = od.matrix();
        ggml_cuda_pool_alloc<tq_q8_tile> q8(ctx.pool(), (size_t) (n / 16) * T);
        const float c = (float) std::pow((double) blk, -0.5);
        trellis_swiglu_rht<4><<<dim3(n / blk, (unsigned) T), blk / 4, 2 * blk * sizeof(float), stream>>>(
            (const float *) glu->src[0]->data, (const float *) glu->src[1]->data, nullptr, n, blk, c,
            (const float *) og.post->data, (const float *) ou.post->data, (const float *) od.pre->data, q8.ptr,
            (const half *) md.block_scale);
        CUDA_CHECK(cudaGetLastError());
        trellis_volta(ctx, od, (float *) down->data, nullptr, q8.ptr);
        return;
    }
#endif
    ggml_cuda_pool_alloc<float> xd(ctx.pool(), (size_t) n * T);
    const float c = (float) std::pow((double) blk, -0.5);
    constexpr int E = 4;  // 256-4096 entries: 2-32 warps
    trellis_swiglu_rht<E><<<dim3(n / blk, (unsigned) T), blk / E, 2 * blk * sizeof(float), stream>>>(
        (const float *) glu->src[0]->data, (const float *) glu->src[1]->data, xd.ptr, n, blk, c,
        (const float *) og.post->data, (const float *) ou.post->data, (const float *) od.pre->data);
    CUDA_CHECK(cudaGetLastError());
#ifdef TQ_HAS_GEMV_DP4A
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
        trellis_volta(ctx, od, (float *) down->data, xd.ptr);
        return;
    }
#endif
    trellis_product(ctx, od, xd.ptr, n, nullptr, 0, (float *) down->data);
}

#else

void ggml_cuda_op_trellis_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("trellis: this build has no libtrellis");
}

bool ggml_cuda_trellis_supported(const ggml_tensor * op, int cc) {
    GGML_UNUSED(cc);
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_op_trellis(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("trellis: this build has no libtrellis (configure with -DGGML_CUDA_TRELLIS_DIR=<libtrellis folder>)");
}

int ggml_cuda_trellis_group_size(const ggml_cgraph * cgraph, int i) {
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return 1;
}

void ggml_cuda_op_trellis_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n, tq_q8_tile * pre_q8) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(nodes);
    GGML_UNUSED(n);
    GGML_UNUSED(pre_q8);
    GGML_ABORT("trellis: this build has no libtrellis");
}

int ggml_cuda_trellis_mlp_chain(const ggml_cgraph * cgraph, int i) {
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    return 0;
}

void ggml_cuda_op_trellis_mlp_chain(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, tq_q8_tile * pre_q8) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(nodes);
    GGML_UNUSED(pre_q8);
    GGML_ABORT("trellis: this build has no libtrellis");
}

#endif
#ifndef TQ_HAS_GEMV_DP4A_GROUP_Q8
bool ggml_cuda_trellis_norm_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, int n, bool mlp_chain) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
    GGML_UNUSED(i);
    GGML_UNUSED(n);
    GGML_UNUSED(mlp_chain);
    return false;
}
#endif
