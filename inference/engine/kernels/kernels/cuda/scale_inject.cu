// scale_inject (contract and portable body in streams.seismic).
#include <seismic/element.cuh>

extern "C" __global__ void scale_inject(SEISMIC_KERNEL_PARAMS) {
    using element::u64;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 s = SEISMIC_DIM_S;
    if (idx >= SEISMIC_DIM_M * s)
        return;
    const u64 row = idx / s;
    const u64 stream = idx % s;
    const float logit = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_LOGIT))[row * SEISMIC_LOGIT_STRIDE_0];
    const float gate = 1.0f / (1.0f + expf(-logit));
    float value = gate;
    if (static_cast<int>(SEISMIC_PARAM_USE_INJECT) != 0) {
        const float inj = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INJECT))
            [row * SEISMIC_INJECT_STRIDE_0 + stream * SEISMIC_INJECT_STRIDE_1];
        value = inj * gate;
    }
    SEISMIC_RESULT_0_OUT.put(row * SEISMIC_RESULT_0_STRIDE_0 + stream * SEISMIC_RESULT_0_STRIDE_1, value);
}
