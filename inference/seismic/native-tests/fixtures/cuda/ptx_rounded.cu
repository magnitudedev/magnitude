extern "C" __global__ void ptx_rounded(SEISMIC_KERNEL_PARAMS) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const auto n = SEISMIC_DIM_N;
    if (i >= n) return;
    const float a = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_A))[i];
    const float b = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_B))[i];
    const float c = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_C))[i];
    float *out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)) + i;
    out[0] = __fmaf_rn(a, b, c);
    out[n] = __fmul_rn(a, b);
    out[2*n] = __fadd_rn(a, b);
}
