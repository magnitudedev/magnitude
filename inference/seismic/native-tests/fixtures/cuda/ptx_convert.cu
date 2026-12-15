// One lane handles two consecutive elements. PTX puts its first input in
// the high half of the word, whereas contiguous element zero is in the low half.
extern "C" __global__ void ptx_pack_f16(SEISMIC_KERNEL_PARAMS) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= SEISMIC_DIM_N / 2) return;
    const float *x = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    unsigned *out = reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out[i]) : "f"(x[2*i+1]), "f"(x[2*i]));
}

extern "C" __global__ void ptx_pack_bf16(SEISMIC_KERNEL_PARAMS) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= SEISMIC_DIM_N / 2) return;
    const float *x = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    unsigned *out = reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out[i]) : "f"(x[2*i+1]), "f"(x[2*i]));
}

extern "C" __global__ void ptx_unpack_f16(SEISMIC_KERNEL_PARAMS) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= SEISMIC_DIM_N / 2) return;
    const unsigned *x = reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    float *out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    asm("{ .reg .b16 lo, hi; mov.b32 {lo,hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(out[2*i]), "=f"(out[2*i+1]) : "r"(x[i]));
}

extern "C" __global__ void ptx_unpack_bf16(SEISMIC_KERNEL_PARAMS) {
    const auto i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= SEISMIC_DIM_N / 2) return;
    const unsigned *x = reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    float *out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    out[2*i] = __uint_as_float(x[i] << 16);
    out[2*i+1] = __uint_as_float(x[i] & 0xffff0000u);
}
