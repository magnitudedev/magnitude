// stream_mix_activate (contract and portable body in streams.seismic).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"

extern "C" __global__ void stream_mix_activate(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    const u64 row = blockIdx.x;
    const u64 lr = SEISMIC_DIM_LR;
    const u64 cs = SEISMIC_DIM_CS;
    const float streams = __uint_as_float((unsigned)SEISMIC_PARAM_STREAMS);
    const float *low_in = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_LOW_SUM))
        + row * SEISMIC_LOW_SUM_STRIDE_0;
    const auto low_out = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
    for (u64 i = threadIdx.x; i < lr; i += blockDim.x) {
        const float v = low_in[i * SEISMIC_LOW_SUM_STRIDE_1] / streams;
        low_out.put(i * SEISMIC_RESULT_0_STRIDE_1, v / (1.0f + expf(-v)));
    }
    if (cs > 0) {
        const float *inj_in = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INJECT_SUM))
            + row * SEISMIC_INJECT_SUM_STRIDE_0;
        const auto inj_out = SEISMIC_RESULT_1_OUT.offset(row * SEISMIC_RESULT_1_STRIDE_0);
        for (u64 i = threadIdx.x; i < cs; i += blockDim.x) {
            const float v = inj_in[i * SEISMIC_INJECT_SUM_STRIDE_1] / streams;
            inj_out.put(i * SEISMIC_RESULT_1_STRIDE_1, 2.0f / (1.0f + expf(-v)));
        }
    }
}
