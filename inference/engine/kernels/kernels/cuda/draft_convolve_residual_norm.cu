// draft_convolve_residual_norm: DFlash2's half-1 grouped dynamic causal
// convolution plus residual, fused with the next sublayer's RMSNorm; one
// 256-thread block per row, caching up to 8 float4s per thread (D <= 8192)
// in registers to match draft_convolve_residual + readout_features_rows
// bit-for-bit without reloading the updated residual.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

extern "C" __global__ void draft_convolve_residual_norm(SEISMIC_KERNEL_PARAMS) {
    using Act = activation::Act;
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    using element::u32;
    using element::u64;
    using element::u8;

    __shared__ float partials[32];
    const u64 row = blockIdx.x;
    const u64 channels = SEISMIC_DIM_C;
    const u64 width = SEISMIC_DIM_G * channels;
    const u64 width4 = width & ~3ull;
    const u64 step4 = static_cast<u64>(blockDim.x) * 4ull;

    const float *residual = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_RESIDUAL));
    const float *output = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_OUTPUT));
    const float *dynamic = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DYNAMIC));
    const float *base = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_BASE));
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const auto next_out = SEISMIC_RESULT_0_OUT;
    const auto normed_out = SEISMIC_RESULT_1_OUT;

    const u32 channels32 = static_cast<u32>(channels);
    const u32 block = static_cast<u32>(SEISMIC_PARAM_BLOCK);
    const u32 position = static_cast<u32>(row) % block;
    const u32 k_dim = static_cast<u32>(SEISMIC_DIM_K);
    const float epsilon = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);

    const float *base1 = base + SEISMIC_BASE_STRIDE_0;
    const float *res_row = residual + row * SEISMIC_RESIDUAL_STRIDE_0;
    const u64 next_row_off = row * SEISMIC_RESULT_0_STRIDE_0;
    const u64 normed_row_off = row * SEISMIC_RESULT_1_STRIDE_0;

    constexpr u64 CACHE = 8ull;
    const bool vec4 =
        (channels & 3ull) == 0ull &&
        width <= CACHE * step4 &&
        SEISMIC_RESIDUAL_STRIDE_1 == 1ull &&
        (SEISMIC_RESIDUAL_STRIDE_0 & 3ull) == 0ull &&
        (reinterpret_cast<u64>(residual) & 15ull) == 0ull &&
        SEISMIC_OUTPUT_STRIDE_1 == 1ull &&
        (SEISMIC_OUTPUT_STRIDE_0 & 3ull) == 0ull &&
        (reinterpret_cast<u64>(output) & 15ull) == 0ull &&
        SEISMIC_BASE_STRIDE_2 == 1ull &&
        (SEISMIC_BASE_STRIDE_1 & 3ull) == 0ull &&
        (reinterpret_cast<u64>(base1) & 15ull) == 0ull &&
        SEISMIC_RESULT_0_STRIDE_1 == 1ull &&
        (SEISMIC_RESULT_0_STRIDE_0 & 3ull) == 0ull &&
        (reinterpret_cast<u64>(next_out.stored(0)) & 15ull) == 0ull;

    if (vec4) {
        const bool store_norm_vec =
            SEISMIC_NORM_STRIDE_0 == 1ull &&
            (reinterpret_cast<u64>(norm) & (4ull * Norm::bytes - 1ull)) == 0ull &&
            SEISMIC_RESULT_1_STRIDE_1 == 1ull &&
            (SEISMIC_RESULT_1_STRIDE_0 & 3ull) == 0ull &&
            (reinterpret_cast<u64>(normed_out.stored(0)) & (4ull * Act::bytes - 1ull)) == 0ull;

        float4 cached[CACHE];
        float squares = 0.0f;
        const u64 base_col_tid = static_cast<u64>(threadIdx.x) * 4ull;
        const float *dyn_base = dynamic + row * SEISMIC_DYNAMIC_STRIDE_0 + SEISMIC_DYNAMIC_STRIDE_1;

#pragma unroll
        for (u64 slot = 0ull; slot < CACHE; ++slot) {
            const u64 col = base_col_tid + slot * step4;
            if (col < width4) {
                const u32 group = static_cast<u32>(col) / channels32;
                const float *dyn_row = dyn_base + (u64)group * SEISMIC_DYNAMIC_STRIDE_3;
                const float *base_col = base1 + col;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (u32 offset = 0u; offset < k_dim && offset <= position; ++offset) {
                    const float dyn = dyn_row[(u64)offset * SEISMIC_DYNAMIC_STRIDE_2];
                    const float4 b =
                        *reinterpret_cast<const float4 *>(base_col + (u64)offset * SEISMIC_BASE_STRIDE_1);
                    const float4 out_v =
                        *reinterpret_cast<const float4 *>(output + (row - offset) * SEISMIC_OUTPUT_STRIDE_0 + col);
                    sum[0] = seismic_fma_rn(b.x + dyn, out_v.x, sum[0]);
                    sum[1] = seismic_fma_rn(b.y + dyn, out_v.y, sum[1]);
                    sum[2] = seismic_fma_rn(b.z + dyn, out_v.z, sum[2]);
                    sum[3] = seismic_fma_rn(b.w + dyn, out_v.w, sum[3]);
                }
                const float4 res_v = *reinterpret_cast<const float4 *>(res_row + col);
                const float4 v = make_float4(res_v.x + sum[0], res_v.y + sum[1], res_v.z + sum[2], res_v.w + sum[3]);
                float out_f[4] = {v.x, v.y, v.z, v.w};
                next_out.put_span<4>(next_row_off + col, out_f);
                cached[slot] = v;
                squares = seismic_fma_rn(v.x, v.x, squares);
                squares = seismic_fma_rn(v.y, v.y, squares);
                squares = seismic_fma_rn(v.z, v.z, squares);
                squares = seismic_fma_rn(v.w, v.w, squares);
            }
        }
        const float total = reduce::group_sum(squares, partials);
        const float inverse = rsqrtf(total / (float)width + epsilon);
        if (store_norm_vec) {
#pragma unroll
            for (u64 slot = 0ull; slot < CACHE; ++slot) {
                const u64 col = base_col_tid + slot * step4;
                if (col < width4) {
                    const float4 v = cached[slot];
                    float nv[4];
                    element::span<Norm, 4, true>(norm, col, nv);
                    float out_n[4] = {
                        (v.x * inverse) * nv[0],
                        (v.y * inverse) * nv[1],
                        (v.z * inverse) * nv[2],
                        (v.w * inverse) * nv[3],
                    };
                    normed_out.put_span<4>(normed_row_off + col, out_n);
                }
            }
        } else {
#pragma unroll
            for (u64 slot = 0ull; slot < CACHE; ++slot) {
                const u64 col = base_col_tid + slot * step4;
                if (col < width4) {
                    const float4 v = cached[slot];
                    normed_out.put(normed_row_off + (col + 0ull) * SEISMIC_RESULT_1_STRIDE_1,
                                   (v.x * inverse) * element::at<Norm>(norm, (col + 0ull) * SEISMIC_NORM_STRIDE_0));
                    normed_out.put(normed_row_off + (col + 1ull) * SEISMIC_RESULT_1_STRIDE_1,
                                   (v.y * inverse) * element::at<Norm>(norm, (col + 1ull) * SEISMIC_NORM_STRIDE_0));
                    normed_out.put(normed_row_off + (col + 2ull) * SEISMIC_RESULT_1_STRIDE_1,
                                   (v.z * inverse) * element::at<Norm>(norm, (col + 2ull) * SEISMIC_NORM_STRIDE_0));
                    normed_out.put(normed_row_off + (col + 3ull) * SEISMIC_RESULT_1_STRIDE_1,
                                   (v.w * inverse) * element::at<Norm>(norm, (col + 3ull) * SEISMIC_NORM_STRIDE_0));
                }
            }
        }
        return;
    }

    const u64 dyn_row_off = row * SEISMIC_DYNAMIC_STRIDE_0 + SEISMIC_DYNAMIC_STRIDE_1;
    const u64 res_row_off = row * SEISMIC_RESIDUAL_STRIDE_0;
    float squares = 0.0f;
    for (u64 col = threadIdx.x; col < width; col += blockDim.x) {
        const u64 group = col / channels;
        const u64 dyn_rg_off = dyn_row_off + group * SEISMIC_DYNAMIC_STRIDE_3;
        const u64 base_c_off = col * SEISMIC_BASE_STRIDE_2;
        const u64 out_c_off = col * SEISMIC_OUTPUT_STRIDE_1;
        float sum = 0.0f;
        for (u32 offset = 0u; offset < k_dim && offset <= position; ++offset) {
            const float coefficient =
                base1[(u64)offset * SEISMIC_BASE_STRIDE_1 + base_c_off] +
                dynamic[dyn_rg_off + (u64)offset * SEISMIC_DYNAMIC_STRIDE_2];
            sum = seismic_fma_rn(
                coefficient, output[(row - offset) * SEISMIC_OUTPUT_STRIDE_0 + out_c_off], sum);
        }
        const float v = residual[res_row_off + col * SEISMIC_RESIDUAL_STRIDE_1] + sum;
        next_out.put(next_row_off + col * SEISMIC_RESULT_0_STRIDE_1, v);
        squares = seismic_fma_rn(v, v, squares);
    }
    const float total = reduce::group_sum(squares, partials);
    const float inverse = rsqrtf(total / (float)width + epsilon);
    for (u64 col = threadIdx.x; col < width; col += blockDim.x) {
        const float v = *reinterpret_cast<const float *>(next_out.stored(next_row_off + col * SEISMIC_RESULT_0_STRIDE_1));
        normed_out.put(normed_row_off + col * SEISMIC_RESULT_1_STRIDE_1,
                       (v * inverse) * element::at<Norm>(norm, col * SEISMIC_NORM_STRIDE_0));
    }
}
