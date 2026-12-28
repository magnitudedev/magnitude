// stream_group_rms (contract and portable body in streams.seismic):
// one threadgroup per (row, stream) normalizes stream `s` into `[M, S * H] A`
// and publishes its inverse RMS to `[M, S] f32`.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

typedef activation::Act Act;
typedef ELEMENT_OF(SEISMIC_NORM) Norm;

kernel void stream_group_rms(
    device const float *hidden [[buffer(SEISMIC_BUFFER_HIDDEN)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    SEISMIC_RESULT_0_PARAM(normalized),
    SEISMIC_RESULT_1_PARAM(inverse),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint item [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[8];
    const ulong s = SEISMIC_DIM_S;
    const ulong h = SEISMIC_DIM_H;
    const ulong row = ulong(item) / s;
    const ulong stream = ulong(item) % s;
    device const float *src = hidden + row * SEISMIC_HIDDEN_STRIDE_0 + stream * SEISMIC_HIDDEN_STRIDE_1;
    device const uchar *w_ptr = norm + stream * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
    float squares = 0.0f;
    for (ulong i = thread_index; i < h; i += 256ul) {
        const float v = src[i * SEISMIC_HIDDEN_STRIDE_2];
        squares = metal::fma(v, v, squares);
    }
    const float total = reduce::group_sum<8>(squares, partials, sg, lane);
    const float inv = metal::rsqrt(total / float(h) + as_type<float>(uint(SEISMIC_PARAM_EPSILON)));
    if (thread_index == 0u)
        element::Out<element::F32>(inverse).put(row * SEISMIC_RESULT_1_STRIDE_0 + stream * SEISMIC_RESULT_1_STRIDE_1, inv);
    const element::Out<Act> dst = element::Out<Act>(normalized).offset(
        row * SEISMIC_RESULT_0_STRIDE_0 + stream * h * SEISMIC_RESULT_0_STRIDE_1);
    for (ulong i = thread_index; i < h; i += 256ul) {
        const float v = src[i * SEISMIC_HIDDEN_STRIDE_2];
        const float w = element::at<Norm>(w_ptr, i * SEISMIC_NORM_STRIDE_1);
        dst.put(i * SEISMIC_RESULT_0_STRIDE_1, v * inv * w);
    }
}
