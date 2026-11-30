// message_gate_mix: `(1 - tanh(forget)) * dest + tanh(gain) * msg`, F32.
#include "lib/core/activation.h"

typedef ELEMENT_OF(SEISMIC_ELEMENT_A) LowElem;
typedef ELEMENT_OF(SEISMIC_ELEMENT_W) WElem;

kernel void message_gate_mix(
    device const float *dest [[buffer(SEISMIC_BUFFER_DEST)]],
    device const float *msg [[buffer(SEISMIC_BUFFER_MSG)]],
    device const float *gain [[buffer(SEISMIC_BUFFER_GAIN)]],
    device const float *forget [[buffer(SEISMIC_BUFFER_FORGET)]],
    device const uchar *low [[buffer(SEISMIC_BUFFER_LOW)]],
    device const uchar *w_gain [[buffer(SEISMIC_BUFFER_W_GAIN)]],
    device const uchar *w_forget [[buffer(SEISMIC_BUFFER_W_FORGET)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint index [[thread_position_in_grid]]) {
    const ulong total = SEISMIC_DIM_M * SEISMIC_DIM_H;
    if (ulong(index) >= total)
        return;
    const ulong row = ulong(index) / SEISMIC_DIM_H;
    const ulong col = ulong(index) % SEISMIC_DIM_H;
    const float d = dest[row * SEISMIC_DEST_STRIDE_0 + col * SEISMIC_DEST_STRIDE_1];
    const float m = msg[row * SEISMIC_MSG_STRIDE_0 + col * SEISMIC_MSG_STRIDE_1];
    float g = 0.0f;
    float f = 0.0f;
    if (SEISMIC_DIM_K == 0ul) {
        g = gain[row * SEISMIC_GAIN_STRIDE_0 + col * SEISMIC_GAIN_STRIDE_1];
        f = forget[row * SEISMIC_FORGET_STRIDE_0 + col * SEISMIC_FORGET_STRIDE_1];
    } else {
        const ulong l_base = row * SEISMIC_LOW_STRIDE_0;
        const ulong wg_base = col * SEISMIC_W_GAIN_STRIDE_0;
        const ulong wf_base = col * SEISMIC_W_FORGET_STRIDE_0;
        for (ulong k = 0ul; k < SEISMIC_DIM_K; ++k) {
            const float lv = element::at<LowElem>(low, l_base + k * SEISMIC_LOW_STRIDE_1);
            g = metal::fma(lv, element::at<WElem>(w_gain, wg_base + k * SEISMIC_W_GAIN_STRIDE_1), g);
            f = metal::fma(lv, element::at<WElem>(w_forget, wf_base + k * SEISMIC_W_FORGET_STRIDE_1), f);
        }
    }
    const float tf = 2.0f / (1.0f + metal::exp(-2.0f * f)) - 1.0f;
    const float tg = 2.0f / (1.0f + metal::exp(-2.0f * g)) - 1.0f;
    const element::Out<element::F32> result(result_cells);
    result.put(row * SEISMIC_RESULT_0_STRIDE_0 + col * SEISMIC_RESULT_0_STRIDE_1,
        (1.0f - tf) * d + tg * m);
}
