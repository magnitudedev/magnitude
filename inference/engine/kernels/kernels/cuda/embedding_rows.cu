// embedding_rows: one block per token row gathers its table row
// (<seismic/gather.cuh>: both packed layouts give every value the same bits
// and visit columns in the same order), optionally applies inverse static
// RHT256/WHT256, times `scale * table_factor`; with `normalize` the row's
// weightless RMS inverse is reduced first (caching decoded * scale in
// per-thread registers when the row fits, falling back to a second gather pass
// only for wider rows), then normalized. Results: the row rounded to A, and
// the same values as F32.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_T SEISMIC_TABLE
#include "lib/core/activation.cuh"
#include "lib/core/gathered.cuh"
#include "lib/core/reduce.cuh"
#include "lib/core/rht.cuh"
#include <seismic/gather.cuh>

using activation::Act;
using element::u32;
using element::u64;

extern "C" __global__ void embedding_rows(SEISMIC_KERNEL_PARAMS) {
    __shared__ float partials[32];
    __shared__ long long shared_held;
#if SEISMIC_STATIC_RHT != 0
    __shared__ float rht_buf[4][256];
#endif
    const u64 row = blockIdx.x;
    if (row >= SEISMIC_DIM_M)
        return;
    const int *tokens = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_TOKENS));
    const auto embedded = SEISMIC_RESULT_0_OUT;
    const auto wide = SEISMIC_RESULT_1_OUT;
    const u64 width = SEISMIC_DIM_D;
    const bool normalize = SEISMIC_PARAM_NORMALIZE != 0;
    if (threadIdx.x == 0) {
        shared_held = gathered::row(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_DIRECTORY)),
                                    SEISMIC_DIRECTORY_STRIDE_0, SEISMIC_DIM_R, SEISMIC_DIM_F,
                                    tokens[row * SEISMIC_TOKENS_STRIDE_0]);
    }
    __syncthreads();
    const long long held = shared_held;
    const u64 out0 = row * SEISMIC_RESULT_0_STRIDE_0;
    const u64 out1 = row * SEISMIC_RESULT_1_STRIDE_0;
    const u64 stride1 = SEISMIC_RESULT_0_STRIDE_1, wide1 = SEISMIC_RESULT_1_STRIDE_1;
    // A row that names no table row reads zeros (the whole block's).
    if (held < 0) {
        for (u64 column = threadIdx.x; column < width; column += blockDim.x) {
            embedded.put(out0 + column * stride1, 0.0f);
            wide.put(out1 + column * wide1, 0.0f);
        }
        return;
    }
    const u64 token = (u64)held;
    float table_factor = 1.0f;
    if (SEISMIC_DIM_WS == 1ull) {
        table_factor = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_TABLE_SCALE))[0];
    } else if (SEISMIC_DIM_WS > 1ull) {
        table_factor = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_TABLE_SCALE))[
            token * SEISMIC_TABLE_SCALE_STRIDE_0];
    }
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE) * table_factor;
    const auto table = KERNEL_T_AT(SEISMIC_PTR(SEISMIC_BUFFER_TABLE));

#if SEISMIC_STATIC_RHT != 0
    {
        const u32 warp = threadIdx.x >> 5u;
        const u32 lane = threadIdx.x & 31u;
        const u64 n_blocks = width >> 8u;
        auto decode_rht_block = [&](u64 blk, float (&v)[8]) {
            packets::gather_row_lanes(table, token, blk * 256ull, 256ull, lane, [&](u64 col, float decoded) {
                rht_buf[warp][col] = decoded;
            });
            __syncwarp();
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                v[j] = rht_buf[warp][lane * 8u + j];
            }
            rht::fwht_256_warp_inverse_mode<int(SEISMIC_STATIC_RHT)>(v, lane);
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                v[j] *= scale;
            }
        };
        if (normalize) {
            constexpr u32 MAX_BLK_CACHE = 8u;
            const bool all_cached = n_blocks <= (u64)MAX_BLK_CACHE * 4ull;
            if (all_cached) {
                float cached[MAX_BLK_CACHE][8];
                u32 count = 0u;
                float squares = 0.0f;
                for (u64 blk = warp; blk < n_blocks; blk += 4ull) {
                    float v[8];
                    decode_rht_block(blk, v);
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        squares = seismic_fma_rn(v[j], v[j], squares);
                        cached[count][j] = v[j];
                    }
                    ++count;
                }
                const float total = reduce::group_sum(squares, partials);
                const float inverse = rsqrtf(total / (float)width + __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON));
                u32 idx = 0u;
                for (u64 blk = warp; blk < n_blocks; blk += 4ull) {
                    const u64 col_base = blk * 256ull + (u64)lane * 8ull;
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        const float value = Act::round(cached[idx][j] * inverse);
                        const u64 column = col_base + (u64)j;
                        embedded.put(out0 + column * stride1, value);
                        wide.put(out1 + column * wide1, value);
                    }
                    ++idx;
                }
            } else {
                float squares = 0.0f;
                for (u64 blk = warp; blk < n_blocks; blk += 4ull) {
                    float v[8];
                    decode_rht_block(blk, v);
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        squares = seismic_fma_rn(v[j], v[j], squares);
                    }
                }
                const float total = reduce::group_sum(squares, partials);
                const float inverse = rsqrtf(total / (float)width + __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON));
                for (u64 blk = warp; blk < n_blocks; blk += 4ull) {
                    float v[8];
                    decode_rht_block(blk, v);
                    const u64 col_base = blk * 256ull + (u64)lane * 8ull;
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {
                        const float value = Act::round(v[j] * inverse);
                        const u64 column = col_base + (u64)j;
                        embedded.put(out0 + column * stride1, value);
                        wide.put(out1 + column * wide1, value);
                    }
                }
            }
        } else {
            for (u64 blk = warp; blk < n_blocks; blk += 4ull) {
                float v[8];
                decode_rht_block(blk, v);
                const u64 col_base = blk * 256ull + (u64)lane * 8ull;
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    const float value = Act::round(v[j]);
                    const u64 column = col_base + (u64)j;
                    embedded.put(out0 + column * stride1, value);
                    wide.put(out1 + column * wide1, value);
                }
            }
        }
        return;
    }
#endif

    if (normalize) {
        constexpr u32 CAP = (SEISMIC_DIM_D <= 2048ull) ? 16u : ((SEISMIC_DIM_D <= 4096ull) ? 32u : 64u);
        const bool all_cached = width <= (u64)CAP * (u64)blockDim.x;
        if (all_cached) {
            float cached_val[CAP];
            u32 cached_col[CAP];
            u32 count = 0;
            float squares = 0.0f;
            packets::gather_row(table, token, 0, width, [&](u64 column, float decoded) {
                const float value = decoded * scale;
                squares = seismic_fma_rn(value, value, squares);
                cached_val[count] = value;
                cached_col[count] = (u32)column;
                ++count;
            });
            const float total = reduce::group_sum(squares, partials);
            const float inverse = rsqrtf(total / (float)width + __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON));
            for (u32 i = 0; i < count; ++i) {
                const float value = Act::round(cached_val[i] * inverse);
                const u64 column = (u64)cached_col[i];
                embedded.put(out0 + column * stride1, value);
                wide.put(out1 + column * wide1, value);
            }
        } else {
            float squares = 0.0f;
            packets::gather_row(table, token, 0, width, [&](u64, float decoded) {
                const float value = decoded * scale;
                squares = seismic_fma_rn(value, value, squares);
            });
            const float total = reduce::group_sum(squares, partials);
            const float inverse = rsqrtf(total / (float)width + __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON));
            packets::gather_row(table, token, 0, width, [&](u64 column, float decoded) {
                const float value = Act::round(decoded * scale * inverse);
                embedded.put(out0 + column * stride1, value);
                wide.put(out1 + column * wide1, value);
            });
        }
    } else {
        packets::gather_row(table, token, 0, width, [&](u64 column, float decoded) {
            const float value = Act::round(decoded * scale);
            embedded.put(out0 + column * stride1, value);
            wide.put(out1 + column * wide1, value);
        });
    }
}
