// gated_delta_splice_ab (contract and portable body in recurrent.seismic).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"

kernel void gated_delta_splice_ab(
    SEISMIC_OUT_PROJECTION_PARAM(projection_cells),
    device const uchar *alpha [[buffer(SEISMIC_BUFFER_ALPHA)]],
    device const uchar *beta [[buffer(SEISMIC_BUFFER_BETA)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint idx [[thread_position_in_grid]]) {
    const ulong nv = SEISMIC_DIM_NV;
    if (ulong(idx) >= SEISMIC_DIM_M * nv)
        return;
    const ulong row = ulong(idx) / nv;
    const ulong col = ulong(idx) % nv;
    const ulong base = SEISMIC_DIM_P - 2ul * nv;
    const float a = element::at<activation::Act>(alpha,
        row * SEISMIC_ALPHA_STRIDE_0 + col * SEISMIC_ALPHA_STRIDE_1);
    const float b = element::at<activation::Act>(beta,
        row * SEISMIC_BETA_STRIDE_0 + col * SEISMIC_BETA_STRIDE_1);
    const element::Out<activation::Act> proj =
        element::Out<activation::Act>(projection_cells).offset(row * SEISMIC_PROJECTION_STRIDE_0);
    proj.put((base + col) * SEISMIC_PROJECTION_STRIDE_1, a);
    proj.put((base + nv + col) * SEISMIC_PROJECTION_STRIDE_1, b);
}
