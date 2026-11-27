#include "concat.cuh"

#include <stdint.h>

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        if constexpr (dim == 0) {
            const int64_t row = i / ne0;
            const int64_t i0  = i - row * ne0;

            if (i0 < ne00) {
                dst[i] = x[row * ne00 + i0];
            } else {
                dst[i] = y[row * (ne0 - ne00) + (i0 - ne00)];
            }
        } else if constexpr (dim == 1) {
            const int64_t dst_plane  = ne0 * ne1;
            const int64_t src0_plane = ne0 * ne01;
            const int64_t src1_plane = dst_plane - src0_plane;
            const int64_t i2         = i / dst_plane;
            const int64_t i01        = i - i2 * dst_plane;

            if (i01 < src0_plane) {
                dst[i] = x[i2 * src0_plane + i01];
            } else {
                dst[i] = y[i2 * src1_plane + (i01 - src0_plane)];
            }
        } else {
            const int64_t src0_size = ne0 * ne1 * ne02;

            if (i < src0_size) {
                dst[i] = x[i];
            } else {
                dst[i] = y[i - src0_size];
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const T * x,
                             const T * y,
                             T *       dst,
                             int64_t   ne00,
                             int64_t   ne01,
                             int64_t   ne02,
                             int64_t   ne0,
                             int64_t   ne1,
                             int64_t   ne2,
                             int       dim,
                             cudaStream_t stream) {
    const int64_t n          = ne0 * ne1 * ne2;
    const int     num_blocks = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
        return;
    }
    concat_cont<T, 2><<<num_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne00, ne01, ne02, ne0, ne1, ne2);
}

// non-contiguous kernel (slow)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t /*ne2*/,
           int64_t /*ne3*/,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    const int64_t i3 = blockIdx.z;
    const int64_t i2 = blockIdx.y;
    const int64_t i1 = blockIdx.x;

    const T * x;

    for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const T *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        } else {
            if constexpr (dim == 0) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
            } else if constexpr (dim == 1) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
            } else if constexpr (dim == 2) {
                x = (const T *)(src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
            } else if constexpr (dim == 3) {
                x = (const T *)(src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
            }
        }

        T * y = (T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        const T * src0_d = (const T *) src0->data;
        const T * src1_d = (const T *) src1->data;
        T *       dst_d  = (T *) dst->data;

        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            concat_cont_cuda(
                    src0_d + i3*(src0->nb[3] / sizeof(T)),
                    src1_d + i3*(src1->nb[3] / sizeof(T)),
                    dst_d  + i3*( dst->nb[3] / sizeof(T)),
                    ggml_row_size(src0->type, src0->ne[0])/sizeof(T), src0->ne[1], src0->ne[2],
                    ggml_row_size(dst->type, dst->ne[0])/sizeof(T),  dst->ne[1],  dst->ne[2], dim, stream);
        }
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
        auto launch_kernel = [&](auto dim) {
            concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
        }
    }
}

// per channel c: dst[c] = (state[c][0 .. n - 2], x[c]) and state[c] = dst[c][1 .. n - 1], one thread per channel (it
// reads its cached columns before it writes them)
static __global__ void concat_state_f32(float * state, const char * x, int64_t x_nb1, float * dst, int n, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    float v[8];
    for (int j = 0; j < n - 1; ++j) {
        v[j] = state[(int64_t) c * (n - 1) + j];
    }
    v[n - 1] = *(const float *) (x + c * x_nb1);
    for (int j = 0; j < n; ++j) {
        dst[(int64_t) c * n + j] = v[j];
    }
    for (int j = 0; j < n - 1; ++j) {
        state[(int64_t) c * (n - 1) + j] = v[j + 1];
    }
}

bool ggml_cuda_concat_state_fusable(const ggml_tensor * concat, const ggml_tensor * view, const ggml_tensor * cache_view,
                                    const ggml_tensor * cpy) {
    const ggml_tensor * state = concat->src[0];
    const ggml_tensor * x     = concat->src[1];
    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) || !ggml_is_contiguous(state)) {
        return false;
    }
    const int64_t n = concat->ne[0], channels = concat->ne[1];
    if (n < 2 || n > 8 || state->ne[0] != n - 1 || x->ne[0] != 1 || state->ne[1] != channels || x->ne[1] != channels ||
        concat->ne[2] != 1 || concat->ne[3] != 1 || x->nb[1] % sizeof(float) != 0) {
        return false;
    }
    // the view: concat's last n - 1 columns; the copy: that view into a contiguous view of the state's own memory
    if (view->op != GGML_OP_VIEW || view->src[0] != concat || view->ne[0] != n - 1 || view->ne[1] != channels ||
        view->ne[2] != 1 || view->ne[3] != 1 || view->nb[1] != concat->nb[1] ||
        (char *) view->data != (char *) concat->data + sizeof(float)) {
        return false;
    }
    if (cpy->op != GGML_OP_CPY || cpy->src[0] != view || cpy->src[1] != cache_view || cache_view->op != GGML_OP_VIEW ||
        cache_view->type != GGML_TYPE_F32 || !ggml_is_contiguous(cache_view) ||
        ggml_nelements(cache_view) != (n - 1) * channels || cache_view->data != state->data) {
        return false;
    }
    return true;
}

void ggml_cuda_op_concat_state(ggml_backend_cuda_context & ctx, ggml_tensor * concat, ggml_tensor * cpy) {
    GGML_UNUSED(cpy);
    const ggml_tensor * state = concat->src[0];
    const ggml_tensor * x     = concat->src[1];
    const int n = (int) concat->ne[0], channels = (int) concat->ne[1];
    const int threads = 256;
    concat_state_f32<<<(channels + threads - 1) / threads, threads, 0, ctx.stream()>>>(
        (float *) state->data, (const char *) x->data, x->nb[1], (float *) concat->data, n, channels);
    CUDA_CHECK(cudaGetLastError());
}

// A channel owns its entire convolution history and every rollback slot.
static __global__ void concat_state_rollback_f32(
        const float * history, const char * x, size_t x_token, size_t x_channel, float * combined,
        char * cache, size_t slot_stride, int past, int tokens, int slots, int channels) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    float values[15];
    for (int j = 0; j < past; ++j) {
        values[j] = history[(size_t) channel * past + j];
    }
    for (int j = 0; j < tokens; ++j) {
        values[past + j] = *reinterpret_cast<const float *>(x + j * x_token + channel * x_channel);
    }
    for (int j = 0; j < past + tokens; ++j) {
        combined[(size_t) channel * (past + tokens) + j] = values[j];
    }
    for (int slot = 0; slot < slots; ++slot) {
        float * dst = reinterpret_cast<float *>(cache + slot * slot_stride) + (size_t) channel * past;
        for (int j = 0; j < past; ++j) {
            dst[j] = values[tokens - slot + j];
        }
    }
}

static bool concat_state_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a_start = (uintptr_t) a->data;
    const uintptr_t b_start = (uintptr_t) b->data;
    return a_start < b_start + ggml_nbytes(b) && b_start < a_start + ggml_nbytes(a);
}

int ggml_cuda_try_concat_state_rollback(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int start) {
    const ggml_tensor * concat = graph->nodes[start];
    const ggml_tensor * history = concat->src[0];
    const ggml_tensor * x = concat->src[1];
    const int64_t past = history->ne[0], tokens = x->ne[0], channels = concat->ne[1];

    if (ggml_get_op_params_i32(concat, 0) != 0 || past < 1 || past > 7 || tokens < 2 || tokens > 8 ||
        concat->type != GGML_TYPE_F32 || history->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        concat->ne[0] != past + tokens || history->ne[1] != channels || x->ne[1] != channels ||
        ggml_nrows(concat) != channels || ggml_nrows(history) != channels || ggml_nrows(x) != channels ||
        !ggml_is_contiguous(concat) || !ggml_is_contiguous(history) ||
        x->nb[0] % sizeof(float) != 0 || x->nb[1] % sizeof(float) != 0) {
        return 0;
    }

    // build_conv_state_store writes contiguous windows of CONCAT into reversed slots.
    // Allow only metadata between index construction and SET_ROWS.
    int end = start + 1;
    for (; end < graph->n_nodes && end <= start + 8; ++end) {
        const ggml_op op = graph->nodes[end]->op;
        if (op == GGML_OP_SET_ROWS) {
            break;
        }
        if (op != GGML_OP_VIEW && op != GGML_OP_ARANGE && op != GGML_OP_SCALE && op != GGML_OP_CPY) {
            return 0;
        }
    }
    if (end >= graph->n_nodes || end > start + 8) {
        return 0;
    }
    const ggml_tensor * store = graph->nodes[end];
    const ggml_tensor * windows = store->src[0];
    const ggml_tensor * order = store->src[1];
    const ggml_tensor * slots = store->src[2];
    const int64_t total_slots = slots->ne[1];
    const int64_t written = std::min(tokens, total_slots);
    if (total_slots < 2 || total_slots > 8 || windows->op != GGML_OP_VIEW || windows->src[0] != concat ||
        windows->ne[0] != past || windows->ne[1] != written || windows->ne[2] != channels || windows->ne[3] != 1 ||
        windows->nb[0] != sizeof(float) || windows->nb[1] != sizeof(float) || windows->nb[2] != concat->nb[1] ||
        (const char *) windows->data != (const char *) concat->data + (tokens - written + 1) * sizeof(float) ||
        slots->type != GGML_TYPE_F32 || slots->ne[0] != past || slots->ne[2] != channels || slots->ne[3] != 1 ||
        slots->nb[0] != sizeof(float) || slots->nb[2] != past * sizeof(float) ||
        slots->nb[1] < (size_t) channels * slots->nb[2] || slots->nb[1] % sizeof(float) != 0 ||
        order->op != GGML_OP_VIEW || order->type != GGML_TYPE_I32 || order->ne[0] != written || ggml_nrows(order) != 1) {
        return 0;
    }
    const ggml_tensor * cast = order->src[0];
    if (cast->op != GGML_OP_CPY || cast->src[1] != cast || cast->type != GGML_TYPE_I32 ||
        cast->ne[0] != total_slots || ggml_nrows(cast) != 1 ||
        (const char *) order->data != (const char *) cast->data + (total_slots - written) * sizeof(int32_t)) {
        return 0;
    }
    const ggml_tensor * scale = cast->src[0];
    if (scale->op != GGML_OP_SCALE || ggml_get_op_params_f32(scale, 0) != -1.0f ||
        ggml_get_op_params_f32(scale, 1) != total_slots - 1) {
        return 0;
    }
    const ggml_tensor * arange = scale->src[0];
    if (arange->op != GGML_OP_ARANGE || arange->ne[0] != total_slots || ggml_nrows(arange) != 1 ||
        ggml_get_op_params_f32(arange, 0) != 0.0f || ggml_get_op_params_f32(arange, 1) != total_slots ||
        ggml_get_op_params_f32(arange, 2) != 1.0f) {
        return 0;
    }

    int producers = 0;
    for (int i = start + 1; i < end; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node == arange || node == scale || node == cast || node == order) {
            // ggml_cast lists itself as src[1], so its graph use count includes that edge.
            const int uses = node == cast ? 2 : 1;
            if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || (node->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(graph, i) != uses) {
                return 0;
            }
            ++producers;
        } else if (node->op != GGML_OP_VIEW) {
            return 0;
        }
    }
    if (producers != 4 || !(store->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        concat_state_overlap(concat, x) || concat_state_overlap(concat, history) ||
        concat_state_overlap(concat, slots) || concat_state_overlap(slots, x) ||
        (slots->data != history->data && concat_state_overlap(slots, history))) {
        return 0;
    }
    constexpr int threads = 128;
    concat_state_rollback_f32<<<(channels + threads - 1) / threads, threads, 0, ctx.stream()>>>(
        (const float *) history->data, (const char *) x->data, x->nb[0], x->nb[1], (float *) concat->data,
        (char *) slots->data, slots->nb[1], past, tokens, written, channels);
    CUDA_CHECK(cudaGetLastError());
    return end - start;
}
