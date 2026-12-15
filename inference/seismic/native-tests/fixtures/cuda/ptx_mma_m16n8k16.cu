// Each lane consumes four pairs from A and two pairs from transposed B.
template<bool BF16>
__device__ void tile(const unsigned *a, const unsigned *b, float *out, unsigned long long k) {
    const unsigned row = threadIdx.x / 4, pair = threadIdx.x % 4;
    const auto stride = k / 2;
    float x = 0, y = 0, z = 0, w = 0;
    for (auto i = row * stride + pair; i < (row + 1) * stride; i += 8) {
        const auto j = i + 8 * stride;
        if constexpr (BF16) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(x), "+f"(y), "+f"(z), "+f"(w)
                : "r"(a[i]), "r"(a[j]), "r"(a[i+4]), "r"(a[j+4]), "r"(b[i]), "r"(b[i+4]));
        } else {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(x), "+f"(y), "+f"(z), "+f"(w)
                : "r"(a[i]), "r"(a[j]), "r"(a[i+4]), "r"(a[j+4]), "r"(b[i]), "r"(b[i+4]));
        }
    }
    const unsigned dst = 8 * row + 2 * pair;
    out[dst] = x;
    out[dst + 1] = y;
    out[dst + 64] = z;
    out[dst + 65] = w;
}

extern "C" __global__ void ptx_mma_m16n8k16_f16(SEISMIC_KERNEL_PARAMS) {
    tile<false>(reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_A)),
                reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_B)),
                reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)), SEISMIC_DIM_K);
}

extern "C" __global__ void ptx_mma_m16n8k16_bf16(SEISMIC_KERNEL_PARAMS) {
    tile<true>(reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_A)),
               reinterpret_cast<const unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_B)),
               reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER)), SEISMIC_DIM_K);
}
