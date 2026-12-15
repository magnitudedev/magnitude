// A single block pipelines up to three 512-float tiles. Poison all stages
// first, then make each lane inspect the chunk copied by its opposite lane.
template<unsigned Stages>
__device__ void copy_tiles(const float *x, float *out, unsigned long long n) {
    extern __shared__ __align__(16) float stages[];
    __shared__ unsigned zero_fill_failed;
    const auto tiles = (n + 511) / 512;
    const unsigned thread = threadIdx.x;
    for (unsigned i = thread; i < Stages * 512; i += 128) {
        stages[i] = __uint_as_float(0x7fc00000u);
    }
    if (thread == 0) zero_fill_failed = 0;
    __syncthreads();
    auto issue = [&](unsigned long long tile) {
        if (tile < tiles) {
            const auto first = tile * 512 + thread * 4;
            float *target = stages + (tile % Stages) * 512 + thread * 4;
            unsigned long long addr;
            asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(target));
            if (first + 4 <= n) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"((unsigned)addr), "l"(x + first) : "memory");
            } else {
                const unsigned bytes = first < n ? (unsigned)(n - first) * 4 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"((unsigned)addr), "l"(bytes ? x + first : x), "r"(bytes) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    for (unsigned tile = 0; tile + 1 < Stages; ++tile) issue(tile);
    for (unsigned long long tile = 0; tile < tiles; ++tile) {
        issue(tile + Stages - 1);
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1) : "memory");
        __syncthreads();
        const unsigned source = 127 - thread;
        const float *chunk = stages + (tile % Stages) * 512 + source * 4;
        for (unsigned j = 0; j < 4; ++j) {
            const auto index = tile * 512 + source * 4 + j;
            if (index < n) out[index] = chunk[j];
            else if (__float_as_uint(chunk[j]) != 0u) atomicExch(&zero_fill_failed, 1u);
        }
        __syncthreads();
    }
    if (thread == 0 && zero_fill_failed) out[0] = __uint_as_float(0x7fc00000u);
}

extern "C" __global__ void ptx_cp_async(SEISMIC_KERNEL_PARAMS) {
    auto x = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
    auto out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
    switch (SEISMIC_PARAM_STAGES) {
        case 1: copy_tiles<1>(x, out, SEISMIC_DIM_N); break;
        case 2: copy_tiles<2>(x, out, SEISMIC_DIM_N); break;
        case 3: copy_tiles<3>(x, out, SEISMIC_DIM_N); break;
        default: asm volatile("trap;");
    }
}
