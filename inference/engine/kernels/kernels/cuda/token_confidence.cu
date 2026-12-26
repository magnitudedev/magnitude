// token_confidence in two launches, as `metal/token_confidence.metal`:
// token_confidence_partition reduces each of CONFIDENCE_PARTS contiguous
// slices of a selection's logits row in a single pass to (maximum, sum of
// exp(logit - maximum)); token_confidence_merge, one warp per selection,
// combines them and publishes the probability of the selected token (0 when
// its selection failed).
#include <seismic/element.cuh>
#include "lib/core/reduce.cuh"

#define CONFIDENCE_PARTS 64ull

extern "C" __global__ void token_confidence_partition(SEISMIC_KERNEL_PARAMS) {
    typedef unsigned long long u64;
    __shared__ reduce::OnlineSoftmax shared[32];
    const float *logits = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_LOGITS));
    const int *rows = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROWS));
    float *partials = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    const u64 part = blockIdx.x, row = blockIdx.y;
    const float *line = logits + u64(rows[row * SEISMIC_ROWS_STRIDE_0]) * SEISMIC_LOGITS_STRIDE_0;
    const reduce::OnlineSoftmax result = reduce::group_online_softmax(
        reduce::slice_online_softmax(line, SEISMIC_DIM_V, SEISMIC_LOGITS_STRIDE_1, part, CONFIDENCE_PARTS), shared);
    if (threadIdx.x == 0) {
        partials[(row * CONFIDENCE_PARTS + part) * 2] = result.max;
        partials[(row * CONFIDENCE_PARTS + part) * 2 + 1] = result.sum;
    }
}

extern "C" __global__ void token_confidence_merge(SEISMIC_KERNEL_PARAMS) {
    typedef unsigned long long u64;
    const float *logits = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_LOGITS));
    const int *rows = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROWS));
    const int *selection = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTION));
    const float *partials = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    const auto confidence = SEISMIC_OUT_CONFIDENCE;
    const u64 row = blockIdx.x;
    const float *in = partials + row * CONFIDENCE_PARTS * 2;
    reduce::OnlineSoftmax state = reduce::OnlineSoftmax::empty();
    for (u64 part = threadIdx.x; part < CONFIDENCE_PARTS; part += 32ull)
        state = reduce::OnlineSoftmax::merge(state, reduce::OnlineSoftmax{in[part * 2], in[part * 2 + 1]});
    state = reduce::warp_online_softmax(state);
    if (threadIdx.x == 0) {
        const float *line = logits + u64(rows[row * SEISMIC_ROWS_STRIDE_0]) * SEISMIC_LOGITS_STRIDE_0;
        const int *selected = selection + row * SEISMIC_SELECTION_STRIDE_0;
        confidence.put(row * SEISMIC_CONFIDENCE_STRIDE_0,
            selected[SEISMIC_SELECTION_STRIDE_1] == 0 && state.sum != 0.0f
                ? expf(line[u64(selected[0]) * SEISMIC_LOGITS_STRIDE_1] - state.max) / state.sum
                : 0.0f);
    }
}
