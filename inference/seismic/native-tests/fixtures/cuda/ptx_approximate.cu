extern "C" __global__ void ptx_approximate(SEISMIC_KERNEL_PARAMS) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const auto n = SEISMIC_DIM_N;
    if (i >= n) return;
    const float v = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_X))[i];
    float *out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)) + i;
    asm("ex2.approx.f32 %0, %1;" : "=f"(out[0]) : "f"(v));
    asm("lg2.approx.f32 %0, %1;" : "=f"(out[n]) : "f"(v));
    asm("rcp.approx.f32 %0, %1;" : "=f"(out[2*n]) : "f"(v));
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(out[3*n]) : "f"(v));
    asm("tanh.approx.f32 %0, %1;" : "=f"(out[4*n]) : "f"(v));
}
