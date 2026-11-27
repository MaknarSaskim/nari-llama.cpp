#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// add_tensor, then dst (RMS_NORM of add_tensor), then mul_tensor (dst times a vector); writes add_tensor and mul_tensor
void ggml_cuda_op_add_rms_norm_fused(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               add_tensor,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor);

void ggml_cuda_op_gdn_prepare(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, ggml_tensor * scale,
                              const ggml_tensor * add, ggml_tensor * gate, ggml_tensor * sigmoid);

void ggml_cuda_op_gdn_gated_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * weight,
                                 const ggml_tensor * z, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#ifdef GGML_CUDA_TRELLIS
#include "libtrellis.h"
#endif

#ifdef TQ_HAS_GEMV_DP4A_GROUP_Q8
constexpr int CUDA_TRELLIS_NORM_Q8_MAX_ROWS = 8;

// the coded linears reading a normed row, for ggml_cuda_op_add_rms_norm_q8
struct norm_q8_set {
    const float * pre[8];
    const half  * scales[8];
    tq_q8_tile  * out[8];
    int n;
};

// add + rms_norm + mul as ggml_cuda_op_add_rms_norm_fused, which also writes the q8 tiles of each member's
// 128-point input side (false: shapes it does not take, nothing launched)
bool ggml_cuda_op_add_rms_norm_q8(ggml_backend_cuda_context & ctx, ggml_tensor * add_tensor, ggml_tensor * rms,
                                  ggml_tensor * mul_tensor, const norm_q8_set & set, bool store_dst);
#endif
