// stream_mix_activate (contract and portable body in streams.seismic).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"

kernel void stream_mix_activate(
    device const float *low_sum [[buffer(SEISMIC_BUFFER_LOW_SUM)]],
    device const float *inject_sum [[buffer(SEISMIC_BUFFER_INJECT_SUM)]],
    SEISMIC_RESULT_0_PARAM(low_cells),
    SEISMIC_RESULT_1_PARAM(inject_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    const ulong lr = SEISMIC_DIM_LR;
    const ulong cs = SEISMIC_DIM_CS;
    const float streams = as_type<float>(uint(SEISMIC_PARAM_STREAMS));
    device const float *low_in = low_sum + ulong(row) * SEISMIC_LOW_SUM_STRIDE_0;
    const element::Out<activation::Act> low_out =
        element::Out<activation::Act>(low_cells).offset(ulong(row) * SEISMIC_RESULT_0_STRIDE_0);
    for (ulong i = thread_index; i < lr; i += 256ul) {
        const float v = low_in[i * SEISMIC_LOW_SUM_STRIDE_1] / streams;
        low_out.put(i * SEISMIC_RESULT_0_STRIDE_1, v / (1.0f + metal::exp(-v)));
    }
    if (cs > 0ul) {
        device const float *inj_in = inject_sum + ulong(row) * SEISMIC_INJECT_SUM_STRIDE_0;
        const element::Out<element::F32> inj_out =
            element::Out<element::F32>(inject_cells).offset(ulong(row) * SEISMIC_RESULT_1_STRIDE_0);
        for (ulong i = thread_index; i < cs; i += 256ul) {
            const float v = inj_in[i * SEISMIC_INJECT_SUM_STRIDE_1] / streams;
            inj_out.put(i * SEISMIC_RESULT_1_STRIDE_1, 2.0f / (1.0f + metal::exp(-v)));
        }
    }
}
