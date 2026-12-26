// stream_group_rms (contract and portable body in streams.seismic):
// one block per (row, stream) normalizes stream `s` into `[M, S * H] A` and
// publishes its inverse RMS to `[M, S] f32`.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

extern "C" __global__ void stream_group_rms(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    using Act = activation::Act;
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    __shared__ float partials[32];
    const u64 item = blockIdx.x;
    const u64 s = SEISMIC_DIM_S;
    const u64 h = SEISMIC_DIM_H;
    const u64 row = item / s;
    const u64 stream = item % s;
    const float *src = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN))
        + row * SEISMIC_HIDDEN_STRIDE_0 + stream * SEISMIC_HIDDEN_STRIDE_1;
    const element::u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM) + stream * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
    float squares = 0.0f;
    for (u64 i = threadIdx.x; i < h; i += blockDim.x) {
        const float v = src[i * SEISMIC_HIDDEN_STRIDE_2];
        squares = seismic_fma_rn(v, v, squares);
    }
    const float total = reduce::group_sum(squares, partials);
    const float inv = rsqrtf(total / static_cast<float>(h) + __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON));
    if (threadIdx.x == 0)
        SEISMIC_RESULT_1_OUT.put(row * SEISMIC_RESULT_1_STRIDE_0 + stream * SEISMIC_RESULT_1_STRIDE_1, inv);
    const auto dst = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0 + stream * h * SEISMIC_RESULT_0_STRIDE_1);
    for (u64 i = threadIdx.x; i < h; i += blockDim.x) {
        const float v = src[i * SEISMIC_HIDDEN_STRIDE_2];
        const float w = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_1);
        dst.put(i * SEISMIC_RESULT_0_STRIDE_1, v * inv * w);
    }
}
