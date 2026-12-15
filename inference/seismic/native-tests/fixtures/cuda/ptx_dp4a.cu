extern "C" __global__ void ptx_dp4a(SEISMIC_KERNEL_PARAMS) {
    const auto row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= SEISMIC_DIM_N) return;
    auto pack = [&](const unsigned char *buffer) {
        const int *p = reinterpret_cast<const int *>(buffer) + row * 4;
        unsigned word = 0;
        for (unsigned i = 0; i < 4; ++i) word |= (p[i] & 255u) << (8 * i);
        return word;
    };
    const unsigned a = pack(SEISMIC_PTR(SEISMIC_BUFFER_A));
    const unsigned b = pack(SEISMIC_PTR(SEISMIC_BUFFER_B));
    const int acc = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ACC))[row];
    int *out = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    if (SEISMIC_PARAM_UNSIGNED_A) {
        asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out[row]) : "r"(a), "r"(b), "r"(acc));
    } else {
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out[row]) : "r"(a), "r"(b), "r"(acc));
    }
}
