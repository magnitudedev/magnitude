// selection_logprobs in two launches, as `token_confidence.cu`.
#include <seismic/element.cuh>
#include "lib/core/reduce.cuh"

#define LOGPROBS_PARTS 64ull

extern "C" __global__ void selection_logprobs_partition(SEISMIC_KERNEL_PARAMS) {
    typedef unsigned long long u64;
    __shared__ reduce::OnlineSoftmax shared[32];
    const float *logits = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_LOGITS));
    float *partials = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    const u64 part = blockIdx.x, row = blockIdx.y;
    const float *line = logits + row * SEISMIC_LOGITS_STRIDE_0;
    const reduce::OnlineSoftmax result = reduce::group_online_softmax(
        reduce::slice_online_softmax(line, SEISMIC_DIM_V, SEISMIC_LOGITS_STRIDE_1, part, LOGPROBS_PARTS), shared);
    if (threadIdx.x == 0) {
        partials[(row * LOGPROBS_PARTS + part) * 2] = result.max;
        partials[(row * LOGPROBS_PARTS + part) * 2 + 1] = result.sum;
    }
}

extern "C" __global__ void selection_logprobs_merge(SEISMIC_KERNEL_PARAMS) {
    typedef unsigned long long u64;
    const float *logits = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_LOGITS));
    const int *selection = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTION));
    const float *top = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_TOP));
    const float *partials = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    const auto logprobs = SEISMIC_OUT_LOGPROBS;
    const u64 row = blockIdx.x;
    const float *in = partials + row * LOGPROBS_PARTS * 2;
    reduce::OnlineSoftmax state = reduce::OnlineSoftmax::empty();
    for (u64 part = threadIdx.x; part < LOGPROBS_PARTS; part += 32ull)
        state = reduce::OnlineSoftmax::merge(state, reduce::OnlineSoftmax{in[part * 2], in[part * 2 + 1]});
    state = reduce::warp_online_softmax(state);
    const float normalizer = state.max + logf(state.sum);
    const u64 out = row * SEISMIC_LOGPROBS_STRIDE_0;
    if (threadIdx.x == 0) {
        const float *line = logits + row * SEISMIC_LOGITS_STRIDE_0;
        const int *selected = selection + row * SEISMIC_SELECTION_STRIDE_0;
        logprobs.put(out, selected[SEISMIC_SELECTION_STRIDE_1] == 0
                              ? line[u64(selected[0]) * SEISMIC_LOGITS_STRIDE_1] - normalizer
                              : -__int_as_float(0x7f800000));
    }
    const float *ranked = top + row * SEISMIC_TOP_STRIDE_0;
    for (u64 rank = threadIdx.x; rank < SEISMIC_DIM_K; rank += 32ull)
        logprobs.put(out + (rank + 1) * SEISMIC_LOGPROBS_STRIDE_1, ranked[rank * SEISMIC_TOP_STRIDE_1] - normalizer);
}
