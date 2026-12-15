// Prefetch the next block, then copy vectors and a two- or one-word tail.
extern "C" __global__ void ptx_load_nc(SEISMIC_KERNEL_PARAMS) {
    const unsigned *x = reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    unsigned *out = reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    const auto n = SEISMIC_DIM_N;
    auto i = (unsigned long long)blockIdx.x * 512 + threadIdx.x * 4;
    if (i + 512 < n) asm volatile("prefetch.global.L2 [%0];" :: "l"(x + i + 512));
    if (i + 4 <= n) {
        uint4 v;
        if (SEISMIC_PARAM_NO_ALLOCATE) {
            asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(x + i));
        } else {
            asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(x + i));
        }
        *reinterpret_cast<uint4 *>(out + i) = v;
        return;
    }
    if (i + 2 <= n) {
        asm("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(out[i]), "=r"(out[i+1]) : "l"(x + i));
        i += 2;
    }
    if (i < n) asm("ld.global.nc.u32 %0, [%1];" : "=r"(out[i]) : "l"(x + i));
}
