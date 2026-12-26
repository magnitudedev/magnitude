// scale_inject (contract and portable body in streams.seismic).
#include <seismic/element.h>

kernel void scale_inject(
    device const float *inject [[buffer(SEISMIC_BUFFER_INJECT)]],
    device const float *logit [[buffer(SEISMIC_BUFFER_LOGIT)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint idx [[thread_position_in_grid]]) {
    const ulong s = SEISMIC_DIM_S;
    if (ulong(idx) >= SEISMIC_DIM_M * s)
        return;
    const ulong row = ulong(idx) / s;
    const ulong stream = ulong(idx) % s;
    const float l = logit[row * SEISMIC_LOGIT_STRIDE_0];
    const float gate = 1.0f / (1.0f + metal::exp(-l));
    float value = gate;
    if (int(SEISMIC_PARAM_USE_INJECT) != 0) {
        value = inject[row * SEISMIC_INJECT_STRIDE_0 + stream * SEISMIC_INJECT_STRIDE_1] * gate;
    }
    element::Out<element::F32>(result_cells).put(row * SEISMIC_RESULT_0_STRIDE_0 + stream * SEISMIC_RESULT_0_STRIDE_1, value);
}
