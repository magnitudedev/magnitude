// stream_mix_up_collapse (contract and portable body in streams.seismic).
#include <seismic/element.cuh>

extern "C" __global__ void stream_mix_up_collapse(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    const u64 row = blockIdx.x;
    const u64 h = SEISMIC_DIM_H;
    const u64 s = SEISMIC_DIM_S;
    const float inv_s = 1.0f / static_cast<float>(s);
    const float *gate_row = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_GATE_SUM))
        + row * SEISMIC_GATE_SUM_STRIDE_0;
    const float *hid_row = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN))
        + row * SEISMIC_HIDDEN_STRIDE_0;
    const float *inv_row = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE))
        + row * SEISMIC_INVERSE_STRIDE_0;
    const element::u8 *norm_base = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const auto dst = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
    for (u64 col = threadIdx.x; col < h; col += blockDim.x) {
        float total = 0.0f;
        for (u64 stream = 0; stream < s; ++stream) {
            const float g = 1.0f / (1.0f + expf(-gate_row[(stream * h + col) * SEISMIC_GATE_SUM_STRIDE_1]));
            const float x = hid_row[stream * SEISMIC_HIDDEN_STRIDE_1 + col * SEISMIC_HIDDEN_STRIDE_2];
            const float inv = inv_row[stream * SEISMIC_INVERSE_STRIDE_1];
            const float w = element::at<Norm>(
                norm_base + stream * SEISMIC_NORM_STRIDE_0 * Norm::bytes,
                col * SEISMIC_NORM_STRIDE_1);
            total += g * (x * inv * w) * inv_s;
        }
        dst.put(col * SEISMIC_RESULT_0_STRIDE_1, total);
    }
}
