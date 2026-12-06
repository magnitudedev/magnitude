// draft_convolve_residual_norm: DFlash2's half-1 grouped dynamic causal
// convolution plus residual, fused with the next sublayer's RMSNorm; one
// 256-thread threadgroup per row.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

typedef activation::Act Act;
typedef ELEMENT_OF(SEISMIC_NORM) Norm;

kernel void draft_convolve_residual_norm(
    device const float *residual [[buffer(SEISMIC_BUFFER_RESIDUAL)]],
    device const float *output [[buffer(SEISMIC_BUFFER_OUTPUT)]],
    device const float *dynamic [[buffer(SEISMIC_BUFFER_DYNAMIC)]],
    device const float *base [[buffer(SEISMIC_BUFFER_BASE)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    SEISMIC_RESULT_0_PARAM(next_cells),
    SEISMIC_RESULT_1_PARAM(normed_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint row_u32 [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[8];
    const ulong row = ulong(row_u32);
    const ulong channels = SEISMIC_DIM_C;
    const ulong width = SEISMIC_DIM_G * channels;
    const ulong width4 = width & ~3ul;
    const element::Out<element::F32> next_out(next_cells);
    const element::Out<Act> normed_out(normed_cells);

    const uint channels32 = uint(channels);
    const uint block = uint(SEISMIC_PARAM_BLOCK);
    const uint position = row_u32 % block;
    const uint k_dim = uint(SEISMIC_DIM_K);
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));

    device const float *base1 = base + SEISMIC_BASE_STRIDE_0;
    const ulong next_row_off = row * SEISMIC_RESULT_0_STRIDE_0;
    const ulong normed_row_off = row * SEISMIC_RESULT_1_STRIDE_0;

    constexpr ulong CACHE = 8ul;
    const bool vec4 =
        (channels & 3ul) == 0ul &&
        width <= CACHE * 1024ul &&
        SEISMIC_RESIDUAL_STRIDE_1 == 1ul &&
        SEISMIC_OUTPUT_STRIDE_1 == 1ul &&
        SEISMIC_BASE_STRIDE_2 == 1ul &&
        SEISMIC_RESULT_0_STRIDE_1 == 1ul;

    if (vec4) {
        const bool store_norm_vec = SEISMIC_NORM_STRIDE_0 == 1ul && SEISMIC_RESULT_1_STRIDE_1 == 1ul;
        float4 cached[CACHE];
        float squares = 0.0f;
        const ulong base_col_tid = ulong(thread_index) * 4ul;
        device const float *res_row = residual + row * SEISMIC_RESIDUAL_STRIDE_0;
        device const float *dyn_base = dynamic + row * SEISMIC_DYNAMIC_STRIDE_0 + SEISMIC_DYNAMIC_STRIDE_1;
#pragma unroll
        for (ulong slot = 0ul; slot < CACHE; ++slot) {
            const ulong col = base_col_tid + slot * 1024ul;
            if (col < width4) {
                const uint group = uint(col) / channels32;
                device const float *dyn_row = dyn_base + ulong(group) * SEISMIC_DYNAMIC_STRIDE_3;
                device const float *base_col = base1 + col;
                float4 sum = float4(0.0f);
                for (uint offset = 0u; offset < k_dim && offset <= position; ++offset) {
                    const float dyn = dyn_row[ulong(offset) * SEISMIC_DYNAMIC_STRIDE_2];
                    const float4 b = float4(*reinterpret_cast<device const packed_float4 *>(
                        base_col + ulong(offset) * SEISMIC_BASE_STRIDE_1));
                    const float4 out_v = float4(*reinterpret_cast<device const packed_float4 *>(
                        output + (row - ulong(offset)) * SEISMIC_OUTPUT_STRIDE_0 + col));
                    sum = metal::fma(b + dyn, out_v, sum);
                }
                const float4 res_v = float4(*reinterpret_cast<device const packed_float4 *>(res_row + col));
                const float4 v = res_v + sum;
                next_out.put4(next_row_off + col, v);
                cached[slot] = v;
                squares = metal::fma(v.x, v.x, squares);
                squares = metal::fma(v.y, v.y, squares);
                squares = metal::fma(v.z, v.z, squares);
                squares = metal::fma(v.w, v.w, squares);
            }
        }
        const float total = reduce::group_sum<8>(squares, partials, sg, lane);
        const float inverse = metal::rsqrt(total / float(width) + epsilon);
        if (store_norm_vec) {
            device const Norm::storage *norm_base = reinterpret_cast<device const Norm::storage *>(norm);
#pragma unroll
            for (ulong slot = 0ul; slot < CACHE; ++slot) {
                const ulong col = base_col_tid + slot * 1024ul;
                if (col < width4) {
                    const float4 nv = Norm::load4(norm_base + col);
                    normed_out.put4(normed_row_off + col, (cached[slot] * inverse) * nv);
                }
            }
        } else {
#pragma unroll
            for (ulong slot = 0ul; slot < CACHE; ++slot) {
                const ulong col = base_col_tid + slot * 1024ul;
                if (col < width4) {
                    const float4 v = cached[slot];
                    normed_out.put(normed_row_off + (col + 0ul) * SEISMIC_RESULT_1_STRIDE_1,
                        (v.x * inverse) * element::at<Norm>(norm, (col + 0ul) * SEISMIC_NORM_STRIDE_0));
                    normed_out.put(normed_row_off + (col + 1ul) * SEISMIC_RESULT_1_STRIDE_1,
                        (v.y * inverse) * element::at<Norm>(norm, (col + 1ul) * SEISMIC_NORM_STRIDE_0));
                    normed_out.put(normed_row_off + (col + 2ul) * SEISMIC_RESULT_1_STRIDE_1,
                        (v.z * inverse) * element::at<Norm>(norm, (col + 2ul) * SEISMIC_NORM_STRIDE_0));
                    normed_out.put(normed_row_off + (col + 3ul) * SEISMIC_RESULT_1_STRIDE_1,
                        (v.w * inverse) * element::at<Norm>(norm, (col + 3ul) * SEISMIC_NORM_STRIDE_0));
                }
            }
        }
        return;
    }

    const ulong dyn_row_off = row * SEISMIC_DYNAMIC_STRIDE_0 + SEISMIC_DYNAMIC_STRIDE_1;
    const ulong res_row_off = row * SEISMIC_RESIDUAL_STRIDE_0;
    float squares = 0.0f;
    for (ulong col = thread_index; col < width; col += 256ul) {
        const ulong group = col / channels;
        const ulong dyn_rg_off = dyn_row_off + group * SEISMIC_DYNAMIC_STRIDE_3;
        const ulong base_c_off = col * SEISMIC_BASE_STRIDE_2;
        const ulong out_c_off = col * SEISMIC_OUTPUT_STRIDE_1;
        float sum = 0.0f;
        for (uint offset = 0u; offset < k_dim && offset <= position; ++offset) {
            const float coefficient =
                base1[ulong(offset) * SEISMIC_BASE_STRIDE_1 + base_c_off] +
                dynamic[dyn_rg_off + ulong(offset) * SEISMIC_DYNAMIC_STRIDE_2];
            sum = metal::fma(
                coefficient, output[(row - ulong(offset)) * SEISMIC_OUTPUT_STRIDE_0 + out_c_off], sum);
        }
        const float v = residual[res_row_off + col * SEISMIC_RESIDUAL_STRIDE_1] + sum;
        next_out.put(next_row_off + col * SEISMIC_RESULT_0_STRIDE_1, v);
        squares = metal::fma(v, v, squares);
    }
    const float total = reduce::group_sum<8>(squares, partials, sg, lane);
    const float inverse = metal::rsqrt(total / float(width) + epsilon);
    device const float *next_f32 = reinterpret_cast<device const float *>(next_cells);
    for (ulong col = thread_index; col < width; col += 256ul) {
        const float v = next_f32[next_row_off + col * SEISMIC_RESULT_0_STRIDE_1];
        normed_out.put(normed_row_off + col * SEISMIC_RESULT_1_STRIDE_1,
            (v * inverse) * element::at<Norm>(norm, col * SEISMIC_NORM_STRIDE_0));
    }
}
