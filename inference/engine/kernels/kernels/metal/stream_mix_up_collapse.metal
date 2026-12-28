// stream_mix_up_collapse (contract and portable body in streams.seismic).
#include <seismic/element.h>

typedef ELEMENT_OF(SEISMIC_NORM) Norm;

kernel void stream_mix_up_collapse(
    device const float *gate_sum [[buffer(SEISMIC_BUFFER_GATE_SUM)]],
    device const float *hidden [[buffer(SEISMIC_BUFFER_HIDDEN)]],
    device const float *inverse [[buffer(SEISMIC_BUFFER_INVERSE)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    SEISMIC_RESULT_0_PARAM(collapsed),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    const ulong h = SEISMIC_DIM_H;
    const ulong s = SEISMIC_DIM_S;
    const float inv_s = 1.0f / float(s);
    device const float *gate_row = gate_sum + ulong(row) * SEISMIC_GATE_SUM_STRIDE_0;
    device const float *hid_row = hidden + ulong(row) * SEISMIC_HIDDEN_STRIDE_0;
    device const float *inv_row = inverse + ulong(row) * SEISMIC_INVERSE_STRIDE_0;
    const element::Out<element::F32> dst =
        element::Out<element::F32>(collapsed).offset(ulong(row) * SEISMIC_RESULT_0_STRIDE_0);
    for (ulong col = thread_index; col < h; col += 256ul) {
        float total = 0.0f;
        for (ulong stream = 0ul; stream < s; ++stream) {
            const float g = 1.0f / (1.0f + metal::exp(-gate_row[(stream * h + col) * SEISMIC_GATE_SUM_STRIDE_1]));
            const float x = hid_row[stream * SEISMIC_HIDDEN_STRIDE_1 + col * SEISMIC_HIDDEN_STRIDE_2];
            const float inv = inv_row[stream * SEISMIC_INVERSE_STRIDE_1];
            const float w = element::at<Norm>(norm + stream * SEISMIC_NORM_STRIDE_0 * Norm::bytes, col * SEISMIC_NORM_STRIDE_1);
            total += g * (x * inv * w) * inv_s;
        }
        dst.put(col * SEISMIC_RESULT_0_STRIDE_1, total);
    }
}
