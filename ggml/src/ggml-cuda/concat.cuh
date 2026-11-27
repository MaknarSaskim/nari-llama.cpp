#include "common.cuh"

#define CUDA_CONCAT_BLOCK_SIZE 256

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// concat (the cached columns, the new column) followed by the copy of its last columns into the cached ones: see
// ggml_cuda_op_concat_state
bool ggml_cuda_concat_state_fusable(const ggml_tensor * concat, const ggml_tensor * view, const ggml_tensor * cache_view,
                                    const ggml_tensor * cpy);
void ggml_cuda_op_concat_state(ggml_backend_cuda_context & ctx, ggml_tensor * concat, ggml_tensor * cpy);

int ggml_cuda_try_concat_state_rollback(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int start);
