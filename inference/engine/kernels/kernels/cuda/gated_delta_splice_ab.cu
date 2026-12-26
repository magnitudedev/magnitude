// gated_delta_splice_ab (contract and portable body in recurrent.seismic).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"

extern "C" __global__ void gated_delta_splice_ab(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    using activation::Act;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 nv = SEISMIC_DIM_NV;
    if (idx >= SEISMIC_DIM_M * nv)
        return;
    const u64 row = idx / nv;
    const u64 col = idx % nv;
    const u64 base = SEISMIC_DIM_P - 2ull * nv;
    const float a = element::at<Act>(SEISMIC_PTR(SEISMIC_BUFFER_ALPHA),
        row * SEISMIC_ALPHA_STRIDE_0 + col * SEISMIC_ALPHA_STRIDE_1);
    const float b = element::at<Act>(SEISMIC_PTR(SEISMIC_BUFFER_BETA),
        row * SEISMIC_BETA_STRIDE_0 + col * SEISMIC_BETA_STRIDE_1);
    const auto proj = SEISMIC_OUT_PROJECTION.offset(row * SEISMIC_PROJECTION_STRIDE_0);
    proj.put((base + col) * SEISMIC_PROJECTION_STRIDE_1, a);
    proj.put((base + nv + col) * SEISMIC_PROJECTION_STRIDE_1, b);
}
