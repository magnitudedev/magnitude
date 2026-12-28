// glu_rows (contract and portable body in feed_forward.seismic).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/functions.cuh"

extern "C" __global__ void glu_rows(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    using activation::Act;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 f = SEISMIC_DIM_F;
    if (idx >= SEISMIC_DIM_M * f)
        return;
    const u64 row = idx / f;
    const u64 col = idx % f;
    float g = element::at<Act>(SEISMIC_PTR(SEISMIC_BUFFER_GATE),
        row * SEISMIC_GATE_STRIDE_0 + col * SEISMIC_GATE_STRIDE_1);
    float u = element::at<Act>(SEISMIC_PTR(SEISMIC_BUFFER_UP),
        row * SEISMIC_UP_STRIDE_0 + col * SEISMIC_UP_STRIDE_1);
    const int fn = static_cast<int>(SEISMIC_PARAM_ACTIVATION);
    const unsigned int limit_bits = static_cast<unsigned int>(SEISMIC_PARAM_LIMIT);
    float product;
    if (fn == functions::situ) {
        const float gate_cap = __uint_as_float(limit_bits & 0xFFFF0000u);
        const float up_cap = __uint_as_float((limit_bits & 0x0000FFFFu) << 16u);
        const float gc = gate_cap > 0.0f ? functions::softcap(gate_cap, g) : g;
        const float uc = up_cap > 0.0f ? functions::softcap(up_cap, u) : u;
        product = gc * functions::sigmoid(g) * uc;
    } else {
        const float limit = __uint_as_float(limit_bits);
        g = g > limit ? limit : g;
        u = u > limit ? limit : u;
        u = u < -limit ? -limit : u;
        product = Act::round(functions::activate(fn, g)) * u;
    }
    SEISMIC_RESULT_0_OUT.put(row * SEISMIC_RESULT_0_STRIDE_0 + col * SEISMIC_RESULT_0_STRIDE_1, product);
}
