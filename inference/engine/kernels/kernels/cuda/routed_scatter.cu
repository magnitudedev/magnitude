// Prefill output of the general routed feed-forward; the CUDA form of
// `metal/routed_scatter.metal`: block (x, m) owns columns of row m, each
// thread 8 consecutive columns (one 16-byte gather per choice for 16-bit A).
// The grouped expert outputs of the row are unpermuted and weighted in slot
// order, then added to `base` and published in R.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"

using activation::Act;
using element::u32;
using element::u64;

template <class Elem>
__device__ __forceinline__ void scatter_unpack_and_fma(const uint4 &word, float w, float (&selected)[8]) {
    if constexpr (Elem::bytes == 2) {
        float projected[8];
        const float2 p0 = Elem::unpack2(word.x);
        const float2 p1 = Elem::unpack2(word.y);
        const float2 p2 = Elem::unpack2(word.z);
        const float2 p3 = Elem::unpack2(word.w);
        projected[0] = p0.x;
        projected[1] = p0.y;
        projected[2] = p1.x;
        projected[3] = p1.y;
        projected[4] = p2.x;
        projected[5] = p2.y;
        projected[6] = p3.x;
        projected[7] = p3.y;
#pragma unroll
        for (u32 i = 0; i < 8u; ++i)
            selected[i] = __fmaf_rn(w, projected[i], selected[i]);
    }
}

extern "C" __global__ void __launch_bounds__(1024) routed_scatter(SEISMIC_KERNEL_PARAMS) {
    constexpr u32 CACHED_K = 64u;
    __shared__ u64 s_row_base[CACHED_K];
    __shared__ float s_w[CACHED_K];

    const u32 m = blockIdx.y;
    const u32 n = 8u * (blockIdx.x * blockDim.x + threadIdx.x);
    const u32 columns = static_cast<u32>(SEISMIC_DIM_H);
    const u32 t_dim = static_cast<u32>(SEISMIC_DIM_T);
    const u32 k_dim = static_cast<u32>(SEISMIC_DIM_K);

    const int *inv_row =
        reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE)) + static_cast<u64>(m) * SEISMIC_INVERSE_STRIDE_0;
    const float *w_row =
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_WEIGHTS)) + static_cast<u64>(m) * SEISMIC_WEIGHTS_STRIDE_0;

    constexpr u64 INVALID_ROW = ~u64(0);
    const u32 k_cached = k_dim < CACHED_K ? k_dim : CACHED_K;
    for (u32 k = threadIdx.x; k < k_cached; k += blockDim.x) {
        const int pos = inv_row[static_cast<u64>(k) * SEISMIC_INVERSE_STRIDE_1];
        if (pos < 0) {
            s_row_base[k] = INVALID_ROW;
            s_w[k] = 0.0f;
        } else {
            const u32 position = static_cast<u32>(pos);
            const u32 bucket =
                ((t_dim & (t_dim - 1u)) == 0u) ? (position >> (__ffs(t_dim) - 1)) : (position / t_dim);
            const u32 slot = position - bucket * t_dim;
            s_row_base[k] = static_cast<u64>(bucket) * SEISMIC_EXPERT_OUTPUT_STRIDE_0
                            + static_cast<u64>(slot) * SEISMIC_EXPERT_OUTPUT_STRIDE_1;
            s_w[k] = w_row[static_cast<u64>(k) * SEISMIC_WEIGHTS_STRIDE_1];
        }
    }
    __syncthreads();

    if (n >= columns)
        return;

    const element::u8 *expert_output = SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_OUTPUT);
    const float *base_row =
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_BASE)) + static_cast<u64>(m) * SEISMIC_BASE_STRIDE_0;
    const auto out_row = SEISMIC_RESULT_0_OUT.offset(static_cast<u64>(m) * SEISMIC_RESULT_0_STRIDE_0);
    using OutElem = ELEMENT_OF(SEISMIC_RESULT_0);

    const bool fast_expert =
        SEISMIC_EXPERT_OUTPUT_STRIDE_2 == 1 && n + 8u <= columns && Act::bytes == 2 &&
        (((reinterpret_cast<u64>(expert_output) | (SEISMIC_EXPERT_OUTPUT_STRIDE_0 * Act::bytes) |
           (SEISMIC_EXPERT_OUTPUT_STRIDE_1 * Act::bytes)) &
          15u) == 0u) &&
        ((n * Act::bytes) & 15u) == 0u;
    const bool fast_base = SEISMIC_BASE_STRIDE_1 == 1 && SEISMIC_RESULT_0_STRIDE_1 == 1 && n + 8u <= columns &&
                           ((reinterpret_cast<u64>(base_row + n) & 15u) == 0u);

    float selected[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (k_dim == 8u && fast_expert && fast_base &&
        (((s_row_base[0] | s_row_base[1] | s_row_base[2] | s_row_base[3] |
           s_row_base[4] | s_row_base[5] | s_row_base[6] | s_row_base[7]) >> 63u) == 0u)) {
        // Double-buffered non-allocating L1 streaming loads (`4 + 4` expert rows,
        // then `base`) to minimize live registers while preserving exact k=0..7 order.
        uint4 raw0[4], raw1[4];
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k)
            raw0[k] = seismic_ld_nc_na_v4(expert_output + (s_row_base[k] + n) * Act::bytes);
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k)
            raw1[k] = seismic_ld_nc_na_v4(expert_output + (s_row_base[k + 4u] + n) * Act::bytes);
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k)
            scatter_unpack_and_fma<Act>(raw0[k], s_w[k], selected);
        const uint4 b0_u = seismic_ld_nc_na_v4(base_row + n);
        const uint4 b1_u = seismic_ld_nc_na_v4(base_row + n + 4u);
#pragma unroll
        for (u32 k = 0u; k < 4u; ++k)
            scatter_unpack_and_fma<Act>(raw1[k], s_w[k + 4u], selected);
        const float4 b0 = *reinterpret_cast<const float4 *>(&b0_u);
        const float4 b1 = *reinterpret_cast<const float4 *>(&b1_u);
        float res[8] = {
            b0.x + selected[0], b0.y + selected[1], b0.z + selected[2], b0.w + selected[3],
            b1.x + selected[4], b1.y + selected[5], b1.z + selected[6], b1.w + selected[7],
        };
        if (OutElem::bytes == 2 || ((reinterpret_cast<u64>(out_row.stored(n)) & 15u) == 0u)) {
            out_row.put_span<8>(n, res);
        } else {
#pragma unroll
            for (u32 i = 0; i < 8u; ++i)
                out_row.put(n + i, res[i]);
        }
        return;
    }

    const u32 pow2_shift = ((t_dim & (t_dim - 1u)) == 0u) ? static_cast<u32>(__ffs(t_dim) - 1) : 0u;
    const bool pow2_t = pow2_shift != 0u;
    const bool unit_expert = SEISMIC_EXPERT_OUTPUT_STRIDE_2 == 1 && n + 8u <= columns;
    for (u32 k = 0; k < k_dim; ++k) {
        u64 row_base;
        float w;
        if (k < CACHED_K) {
            row_base = s_row_base[k];
            if (row_base == INVALID_ROW)
                continue;
            w = s_w[k];
        } else {
            const int pos = inv_row[static_cast<u64>(k) * SEISMIC_INVERSE_STRIDE_1];
            if (pos < 0)
                continue;
            const u32 position = static_cast<u32>(pos);
            const u32 bucket = pow2_t ? (position >> pow2_shift) : (position / t_dim);
            const u32 slot = position - bucket * t_dim;
            w = w_row[static_cast<u64>(k) * SEISMIC_WEIGHTS_STRIDE_1];
            row_base = static_cast<u64>(bucket) * SEISMIC_EXPERT_OUTPUT_STRIDE_0
                       + static_cast<u64>(slot) * SEISMIC_EXPERT_OUTPUT_STRIDE_1;
        }
        if (unit_expert && ((reinterpret_cast<u64>(expert_output + (row_base + n) * Act::bytes) & 15u) == 0u)) {
            float projected[8];
            element::span<Act, 8, true>(expert_output, row_base + n, projected);
#pragma unroll
            for (u32 i = 0; i < 8u; ++i)
                selected[i] = __fmaf_rn(w, projected[i], selected[i]);
        } else {
            for (u32 i = 0; i < 8u && n + i < columns; ++i) {
                const float projected = element::at<Act>(
                    expert_output, row_base + static_cast<u64>(n + i) * SEISMIC_EXPERT_OUTPUT_STRIDE_2);
                selected[i] = __fmaf_rn(w, projected, selected[i]);
            }
        }
    }

    if (SEISMIC_BASE_STRIDE_1 == 1 && SEISMIC_RESULT_0_STRIDE_1 == 1 && n + 8u <= columns) {
        float res[8];
        if (fast_base) {
            const float4 b0 = *reinterpret_cast<const float4 *>(base_row + n);
            const float4 b1 = *reinterpret_cast<const float4 *>(base_row + n + 4u);
            res[0] = b0.x + selected[0];
            res[1] = b0.y + selected[1];
            res[2] = b0.z + selected[2];
            res[3] = b0.w + selected[3];
            res[4] = b1.x + selected[4];
            res[5] = b1.y + selected[5];
            res[6] = b1.z + selected[6];
            res[7] = b1.w + selected[7];
        } else {
#pragma unroll
            for (u32 i = 0; i < 8u; ++i)
                res[i] = base_row[n + i] + selected[i];
        }
        if (OutElem::bytes == 2 || ((reinterpret_cast<u64>(out_row.stored(n)) & 15u) == 0u)) {
            out_row.put_span<8>(n, res);
        } else {
#pragma unroll
            for (u32 i = 0; i < 8u; ++i)
                out_row.put(n + i, res[i]);
        }
    } else {
        for (u32 i = 0; i < 8u && n + i < columns; ++i) {
            const u32 col = n + i;
            out_row.put(static_cast<u64>(col) * SEISMIC_RESULT_0_STRIDE_1,
                        base_row[static_cast<u64>(col) * SEISMIC_BASE_STRIDE_1] + selected[i]);
        }
    }
}
