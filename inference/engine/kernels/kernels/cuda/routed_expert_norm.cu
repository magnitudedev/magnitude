// routed_expert_norm: per-expert RMSNorm over `[B, T, H]` rows in F32,
// writing `A(f32(rows[b, t, h]) * inverse * f32(norm[e, h]))` for `e = experts[b]`,
// or zeros when `e < 0 || e >= E`. One block of 256 threads per `(b, t)`.
// For aligned unit-stride rows up to 8 float4 slots/thread (H <= 8192),
// Pass 1 caches the widened row in registers so Pass 2 avoids re-reading it.
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"
#include "lib/streaming/control.cuh"

using element::u64;
using element::u8;

namespace {
constexpr int CACHE_SLOTS = 8;
} // namespace

extern "C" __global__ void routed_expert_norm(SEISMIC_KERNEL_PARAMS) {
    using RowElem = ELEMENT_OF(SEISMIC_ROWS);
    using NormElem = ELEMENT_OF(SEISMIC_NORM);
    using ResultElem = ELEMENT_OF(SEISMIC_RESULT);
    __shared__ float partials[32];
    const u64 b = blockIdx.y;
    const int *used = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_USED));
    const int used_blocks = used[0];
    if (used_blocks <= 0 || b >= static_cast<u64>(used_blocks)) {
        return;
    }
    const int *experts = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_EXPERTS));
    const int e = experts[b * SEISMIC_EXPERTS_STRIDE_0];
    if (SEISMIC_DIM_X > 0ull) {
        const int *map = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_MAP));
        const int *step = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP));
        if (e < 0 || static_cast<u64>(e) >= SEISMIC_DIM_X
            || streaming_held_input(map + static_cast<u64>(e) * SEISMIC_MAP_STRIDE_0, SEISMIC_MAP_STRIDE_1,
                   streaming_step(step, SEISMIC_STEP_STRIDE_0)) == -1) {
            return;
        }
    }
    const u64 t = blockIdx.x;
    const u64 width = SEISMIC_DIM_H;
    const u64 width4 = width & ~3ull;
    const u64 step4 = static_cast<u64>(blockDim.x) * 4ull;
    const u64 base4 = static_cast<u64>(threadIdx.x) * 4ull;
    const auto result = SEISMIC_OUT_RESULT.offset(b * SEISMIC_RESULT_STRIDE_0 + t * SEISMIC_RESULT_STRIDE_1);
    if (e < 0 || static_cast<u64>(e) >= SEISMIC_DIM_E) {
        const bool out_vec = SEISMIC_RESULT_STRIDE_2 == 1ull &&
                             (reinterpret_cast<u64>(result.stored(0)) & (4ull * ResultElem::bytes - 1ull)) == 0ull;
        if (out_vec) {
            const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u64 i = base4; i < width4; i += step4) {
                result.template put_span<4>(i, zeros);
            }
            for (u64 i = width4 + threadIdx.x; i < width; i += blockDim.x) {
                result.put(i, 0.0f);
            }
        } else {
            for (u64 i = threadIdx.x; i < width; i += blockDim.x) {
                result.put(i * SEISMIC_RESULT_STRIDE_2, 0.0f);
            }
        }
        return;
    }
    const float epsilon = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const u8 *rows = SEISMIC_PTR(SEISMIC_BUFFER_ROWS);
    const u64 row_offset = b * SEISMIC_ROWS_STRIDE_0 + t * SEISMIC_ROWS_STRIDE_1;
    const u8 *row_ptr = rows + row_offset * RowElem::bytes;
    const bool r_vec = SEISMIC_ROWS_STRIDE_2 == 1ull &&
                       (reinterpret_cast<u64>(row_ptr) & (4ull * RowElem::bytes - 1ull)) == 0ull;
    const bool r_cache = r_vec && width <= step4 * static_cast<u64>(CACHE_SLOTS);
    float4 r_buf[CACHE_SLOTS];
    float r_tail = 0.0f;
    float squares = 0.0f;
    if (r_cache) {
        #pragma unroll
        for (int k = 0; k < CACHE_SLOTS; ++k) {
            const u64 i = base4 + static_cast<u64>(k) * step4;
            if (i < width4) {
                float rv[4];
                element::span<RowElem, 4, false>(row_ptr, i, rv);
                r_buf[k] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                squares = seismic_fma_rn(rv[0], rv[0], squares);
                squares = seismic_fma_rn(rv[1], rv[1], squares);
                squares = seismic_fma_rn(rv[2], rv[2], squares);
                squares = seismic_fma_rn(rv[3], rv[3], squares);
            }
        }
        const u64 tail_i = width4 + threadIdx.x;
        if (tail_i < width) {
            r_tail = element::at<RowElem>(row_ptr, tail_i);
            squares = seismic_fma_rn(r_tail, r_tail, squares);
        }
    } else if (r_vec) {
        for (u64 i = base4; i < width4; i += step4) {
            float rv[4];
            element::span<RowElem, 4, false>(row_ptr, i, rv);
            squares = seismic_fma_rn(rv[0], rv[0], squares);
            squares = seismic_fma_rn(rv[1], rv[1], squares);
            squares = seismic_fma_rn(rv[2], rv[2], squares);
            squares = seismic_fma_rn(rv[3], rv[3], squares);
        }
        for (u64 i = width4 + threadIdx.x; i < width; i += blockDim.x) {
            const float v = element::at<RowElem>(row_ptr, i);
            squares = seismic_fma_rn(v, v, squares);
        }
    } else {
        for (u64 i = threadIdx.x; i < width; i += blockDim.x) {
            const float v = element::at<RowElem>(rows, row_offset + i * SEISMIC_ROWS_STRIDE_2);
            squares = seismic_fma_rn(v, v, squares);
        }
    }
    const float total = reduce::group_sum(squares, partials);
    const float inverse = rsqrtf(total / (float)width + epsilon);
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const u64 norm_offset = static_cast<u64>(e) * SEISMIC_NORM_STRIDE_0;
    const u8 *norm_ptr = norm + norm_offset * NormElem::bytes;
    const bool update_vec = r_vec &&
                            SEISMIC_NORM_STRIDE_1 == 1ull &&
                            (reinterpret_cast<u64>(norm_ptr) & (4ull * NormElem::bytes - 1ull)) == 0ull &&
                            SEISMIC_RESULT_STRIDE_2 == 1ull &&
                            (reinterpret_cast<u64>(result.stored(0)) & (4ull * ResultElem::bytes - 1ull)) == 0ull;
    if (update_vec) {
        if (r_cache) {
            #pragma unroll
            for (int k = 0; k < CACHE_SLOTS; ++k) {
                const u64 i = base4 + static_cast<u64>(k) * step4;
                if (i < width4) {
                    float nv[4];
                    element::span<NormElem, 4, false>(norm_ptr, i, nv);
                    float out[4];
                    out[0] = r_buf[k].x * inverse * nv[0];
                    out[1] = r_buf[k].y * inverse * nv[1];
                    out[2] = r_buf[k].z * inverse * nv[2];
                    out[3] = r_buf[k].w * inverse * nv[3];
                    result.template put_span<4>(i, out);
                }
            }
            const u64 tail_i = width4 + threadIdx.x;
            if (tail_i < width) {
                result.put(tail_i, r_tail * inverse * element::at<NormElem>(norm_ptr, tail_i));
            }
        } else {
            for (u64 i = base4; i < width4; i += step4) {
                float rv[4];
                float nv[4];
                element::span<RowElem, 4, false>(row_ptr, i, rv);
                element::span<NormElem, 4, false>(norm_ptr, i, nv);
                float out[4];
                out[0] = rv[0] * inverse * nv[0];
                out[1] = rv[1] * inverse * nv[1];
                out[2] = rv[2] * inverse * nv[2];
                out[3] = rv[3] * inverse * nv[3];
                result.template put_span<4>(i, out);
            }
            for (u64 i = width4 + threadIdx.x; i < width; i += blockDim.x) {
                const float rv = element::at<RowElem>(row_ptr, i);
                result.put(i, rv * inverse * element::at<NormElem>(norm_ptr, i));
            }
        }
    } else {
        for (u64 i = threadIdx.x; i < width; i += blockDim.x) {
            const float rv = element::at<RowElem>(rows, row_offset + i * SEISMIC_ROWS_STRIDE_2);
            const float nv = element::at<NormElem>(norm, norm_offset + i * SEISMIC_NORM_STRIDE_1);
            result.put(i * SEISMIC_RESULT_STRIDE_2, rv * inverse * nv);
        }
    }
}
