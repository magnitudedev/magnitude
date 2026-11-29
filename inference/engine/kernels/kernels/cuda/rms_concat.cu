// rms_concat: `[RMS(a, eps) || RMS(b, eps)]` rounded to A. One block per row.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;

extern "C" __global__ void rms_concat(SEISMIC_KERNEL_PARAMS) {
    __shared__ float partials[32];
    const u64 row = blockIdx.x;
    const u64 q = blockIdx.y;
    const u64 H = SEISMIC_DIM_H;
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const float *ar = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_A))
        + q * SEISMIC_A_STRIDE_0 + row * SEISMIC_A_STRIDE_1;
    const float *br = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_B))
        + q * SEISMIC_B_STRIDE_0 + row * SEISMIC_B_STRIDE_1;
    const auto result = SEISMIC_RESULT_0_OUT.offset(
        row * SEISMIC_RESULT_0_STRIDE_0 + (q * 2u * H) * SEISMIC_RESULT_0_STRIDE_1);

    seismic_dependency_start();

    const bool fast_vec = (SEISMIC_A_STRIDE_2 == 1u)
        && (SEISMIC_B_STRIDE_2 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_1 == 1u)
        && ((SEISMIC_A_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_A_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_B_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_B_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_RESULT_0_STRIDE_0 & 3u) == 0u)
        && ((H & 3u) == 0u)
        && (H <= 4096u);

    if (fast_vec) {
        const u64 vecs = H >> 2;
        float a_reg[4][4];
        float b_reg[4][4];
        float sq[2] = {0.0f, 0.0f};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
            if (v_idx < vecs) {
                const u64 off = v_idx << 2;
                activation::load4_f32_aligned(ar + off, a_reg[c]);
                activation::load4_f32_aligned(br + off, b_reg[c]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sq[0] = seismic_fma_rn(a_reg[c][k], a_reg[c][k], sq[0]);
                    sq[1] = seismic_fma_rn(b_reg[c][k], b_reg[c][k], sq[1]);
                }
            }
        }
        reduce::group_sum_n<2>(sq, partials);
        const float inv_h = 1.0f / static_cast<float>(H);
        const float inv_a = rsqrtf(sq[0] * inv_h + eps);
        const float inv_b = rsqrtf(sq[1] * inv_h + eps);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
            if (v_idx < vecs) {
                const u64 off = v_idx << 2;
                float out_a[4] = {
                    a_reg[c][0] * inv_a, a_reg[c][1] * inv_a,
                    a_reg[c][2] * inv_a, a_reg[c][3] * inv_a
                };
                float out_b[4] = {
                    b_reg[c][0] * inv_b, b_reg[c][1] * inv_b,
                    b_reg[c][2] * inv_b, b_reg[c][3] * inv_b
                };
                activation::put4_aligned(result, off, out_a);
                activation::put4_aligned(result, H + off, out_b);
            }
        }
        return;
    }

    float sq[2] = {0.0f, 0.0f};
    for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
        const float va = ar[i * SEISMIC_A_STRIDE_2];
        const float vb = br[i * SEISMIC_B_STRIDE_2];
        sq[0] = seismic_fma_rn(va, va, sq[0]);
        sq[1] = seismic_fma_rn(vb, vb, sq[1]);
    }
    reduce::group_sum_n<2>(sq, partials);
    const float inv_h = 1.0f / static_cast<float>(H);
    const float inv_a = rsqrtf(sq[0] * inv_h + eps);
    const float inv_b = rsqrtf(sq[1] * inv_h + eps);
    for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
        result.put(i * SEISMIC_RESULT_0_STRIDE_1, ar[i * SEISMIC_A_STRIDE_2] * inv_a);
        result.put((H + i) * SEISMIC_RESULT_0_STRIDE_1, br[i * SEISMIC_B_STRIDE_2] * inv_b);
    }
}
