// Pack each group of four signed input bytes into a fragment register.
extern "C" __global__ void ptx_mma_m16n8k32_s8(SEISMIC_KERNEL_PARAMS) {
    const int *a = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_A));
    const int *b = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_B));
    int *out = reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    const unsigned row = threadIdx.x / 4, quad = threadIdx.x % 4;
    auto pack = [](const int *p) {
        unsigned word = 0;
        for (unsigned i = 0; i < 4; ++i) word |= (p[i] & 255u) << (8 * i);
        return word;
    };
    int x = 0, y = 0, z = 0, w = 0;
    for (auto i = row * SEISMIC_DIM_K + 4 * quad; i < (row + 1) * SEISMIC_DIM_K; i += 32) {
        const auto j = i + 8 * SEISMIC_DIM_K;
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(x), "+r"(y), "+r"(z), "+r"(w)
            : "r"(pack(a+i)), "r"(pack(a+j)), "r"(pack(a+i+16)), "r"(pack(a+j+16)),
              "r"(pack(b+i)), "r"(pack(b+i+16)));
    }
    const unsigned dst = 8 * row + 2 * quad;
    out[dst] = x;
    out[dst + 1] = y;
    out[dst + 64] = z;
    out[dst + 65] = w;
}
