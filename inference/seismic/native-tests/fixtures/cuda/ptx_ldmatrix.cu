// One warp stages four row-major 8x8 half tiles. Groups of eight lanes
// provide row addresses, then every lane stores one pair per loaded tile.
template<bool Transpose, unsigned Count>
__device__ void load_tiles(const unsigned *x, unsigned *out) {
    __shared__ __align__(16) unsigned tile[4 * 8 * 4];
    const unsigned lane = threadIdx.x;
    for (unsigned i = 0; i < 4; ++i) tile[lane * 4 + i] = x[lane * 4 + i];
    __syncthreads();
    for (unsigned base = 0; base < 4; base += Count) {
        const unsigned row = (base + (lane / 8) % Count) * 8 + lane % 8;
        unsigned long long addr;
        asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(tile + row * 4));
        unsigned v[Count];
        if constexpr (Count == 1) {
            if constexpr (Transpose)
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];"
                             : "=r"(v[0]) : "r"((unsigned)addr) : "memory");
            else
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                             : "=r"(v[0]) : "r"((unsigned)addr) : "memory");
        } else if constexpr (Count == 2) {
            if constexpr (Transpose)
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(v[0]), "=r"(v[1]) : "r"((unsigned)addr) : "memory");
            else
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(v[0]), "=r"(v[1]) : "r"((unsigned)addr) : "memory");
        } else {
            if constexpr (Transpose)
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"((unsigned)addr) : "memory");
            else
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"((unsigned)addr) : "memory");
        }
        for (unsigned i = 0; i < Count; ++i) out[(base + i) * 32 + lane] = v[i];
    }
}

template<bool Transpose>
__device__ void load(const unsigned char *x, unsigned char *result, unsigned count) {
    auto src = reinterpret_cast<const unsigned *>(x);
    auto dst = reinterpret_cast<unsigned *>(result);
    switch (count) {
        case 1: load_tiles<Transpose, 1>(src, dst); break;
        case 2: load_tiles<Transpose, 2>(src, dst); break;
        case 4: load_tiles<Transpose, 4>(src, dst); break;
        default: asm volatile("trap;");
    }
}

extern "C" __global__ void ptx_ldmatrix(SEISMIC_KERNEL_PARAMS) {
    load<false>(SEISMIC_PTR(SEISMIC_BUFFER_X), SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER), SEISMIC_PARAM_COUNT);
}

extern "C" __global__ void ptx_ldmatrix_trans(SEISMIC_KERNEL_PARAMS) {
    load<true>(SEISMIC_PTR(SEISMIC_BUFFER_X), SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER), SEISMIC_PARAM_COUNT);
}
