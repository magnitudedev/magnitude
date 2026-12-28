// glu_rows (contract and portable body in feed_forward.seismic).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include "lib/core/functions.h"

kernel void glu_rows(
    device const uchar *gate [[buffer(SEISMIC_BUFFER_GATE)]],
    device const uchar *up [[buffer(SEISMIC_BUFFER_UP)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint idx [[thread_position_in_grid]]) {
    const ulong f = SEISMIC_DIM_F;
    if (ulong(idx) >= SEISMIC_DIM_M * f)
        return;
    const ulong row = ulong(idx) / f;
    const ulong col = ulong(idx) % f;
    float g = element::at<activation::Act>(gate,
        row * SEISMIC_GATE_STRIDE_0 + col * SEISMIC_GATE_STRIDE_1);
    float u = element::at<activation::Act>(up,
        row * SEISMIC_UP_STRIDE_0 + col * SEISMIC_UP_STRIDE_1);
    const int fn = int(SEISMIC_PARAM_ACTIVATION);
    const uint limit_bits = uint(SEISMIC_PARAM_LIMIT);
    float product;
    if (fn == functions::situ) {
        const float gate_cap = as_type<float>(limit_bits & 0xFFFF0000u);
        const float up_cap = as_type<float>((limit_bits & 0x0000FFFFu) << 16u);
        product = functions::cap_logit(g, gate_cap) * functions::sigmoid(g) * functions::cap_logit(u, up_cap);
    } else {
        const float limit = as_type<float>(limit_bits);
        g = g > limit ? limit : g;
        u = u > limit ? limit : u;
        u = u < -limit ? -limit : u;
        product = activation::Act::round(functions::activate(fn, g)) * u;
    }
    element::Out<activation::Act>(result_cells).put(
        row * SEISMIC_RESULT_0_STRIDE_0 + col * SEISMIC_RESULT_0_STRIDE_1, product);
}
