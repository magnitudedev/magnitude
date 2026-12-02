// gated_post_norm_residual: a gated sandwich-norm tail over the `out_rows` rows,
// residual * gate + rms(projected) * norm, all F32. One block per output
// row: the square sum of the projected row, then the gated update. For aligned
// unit-stride rows up to 8 float4 slots/thread (width <= 8192 at 256 threads),
// Pass 1 caches `projected` in registers so Pass 2 avoids re-reading it.
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

using element::u64;
using element::u8;

namespace {
constexpr int CACHE_SLOTS = 8;

__device__ __forceinline__ float gate_combine(
    const float r, const float p, const float n, const float g, const float inverse) {
    return r * g + p * inverse * n;
}

template <typename Norm, typename Gate, typename ResultOut>
__device__ __forceinline__ void store4(
    const float4 pv, const float *r, const u8 *norm, const u8 *gate,
    const ResultOut &result, const u64 i, const float inverse) {
    const float4 rv = *reinterpret_cast<const float4 *>(r + i);
    float nv[4];
    float gv[4];
    element::span<Norm, 4, false>(norm, i, nv);
    element::span<Gate, 4, false>(gate, i, gv);
    float out[4];
    out[0] = gate_combine(rv.x, pv.x, nv[0], gv[0], inverse);
    out[1] = gate_combine(rv.y, pv.y, nv[1], gv[1], inverse);
    out[2] = gate_combine(rv.z, pv.z, nv[2], gv[2], inverse);
    out[3] = gate_combine(rv.w, pv.w, nv[3], gv[3], inverse);
    result.template put_span<4>(i, out);
}
} // namespace

extern "C" __global__ void gated_post_norm_residual(SEISMIC_KERNEL_PARAMS) {
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    using Gate = ELEMENT_OF(SEISMIC_GATE);
    using ResultElem = ELEMENT_OF(SEISMIC_RESULT_0);
    __shared__ float partials[32];
    const u64 row = blockIdx.x;
    const u64 width = SEISMIC_DIM_D;
    const u64 width4 = width & ~3ull;
    const u64 step4 = static_cast<u64>(blockDim.x) * 4ull;
    const u64 base4 = static_cast<u64>(threadIdx.x) * 4ull;
    const float epsilon = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const float *p = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_PROJECTED)) + row * SEISMIC_PROJECTED_STRIDE_0;
    const bool p_vec = SEISMIC_PROJECTED_STRIDE_1 == 1ull && (reinterpret_cast<u64>(p) & 15ull) == 0ull;
    const bool p_cache = p_vec && width <= step4 * static_cast<u64>(CACHE_SLOTS);
    float4 p_buf[CACHE_SLOTS];
    float p_tail = 0.0f;
    float squares = 0.0f;
    if (p_cache) {
        #pragma unroll
        for (int k = 0; k < CACHE_SLOTS; ++k) {
            const u64 i = base4 + static_cast<u64>(k) * step4;
            if (i < width4) {
                const float4 v = *reinterpret_cast<const float4 *>(p + i);
                p_buf[k] = v;
                squares = seismic_fma_rn(v.x, v.x, squares);
                squares = seismic_fma_rn(v.y, v.y, squares);
                squares = seismic_fma_rn(v.z, v.z, squares);
                squares = seismic_fma_rn(v.w, v.w, squares);
            }
        }
        const u64 tail_i = width4 + threadIdx.x;
        if (tail_i < width) {
            p_tail = p[tail_i];
            squares = seismic_fma_rn(p_tail, p_tail, squares);
        }
    } else if (p_vec) {
        for (u64 i = base4; i < width4; i += step4) {
            const float4 v = *reinterpret_cast<const float4 *>(p + i);
            squares = seismic_fma_rn(v.x, v.x, squares);
            squares = seismic_fma_rn(v.y, v.y, squares);
            squares = seismic_fma_rn(v.z, v.z, squares);
            squares = seismic_fma_rn(v.w, v.w, squares);
        }
        for (u64 i = width4 + threadIdx.x; i < width; i += blockDim.x) {
            const float v = p[i];
            squares = seismic_fma_rn(v, v, squares);
        }
    } else {
        for (u64 i = threadIdx.x; i < width; i += blockDim.x) {
            const float v = p[i * SEISMIC_PROJECTED_STRIDE_1];
            squares = seismic_fma_rn(v, v, squares);
        }
    }
    const float total = reduce::group_sum(squares, partials);
    const float inverse = rsqrtf(total / (float)width + epsilon);
    const int *out_rows = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_OUT_ROWS));
    const float *r = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_RESIDUAL))
        + (u64)out_rows[row * SEISMIC_OUT_ROWS_STRIDE_0] * SEISMIC_RESIDUAL_STRIDE_0;
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const u8 *gate = SEISMIC_PTR(SEISMIC_BUFFER_GATE);
    const auto result = SEISMIC_RESULT_0_OUT.offset(row * SEISMIC_RESULT_0_STRIDE_0);
    const bool update_vec = p_vec &&
                            SEISMIC_RESIDUAL_STRIDE_1 == 1ull &&
                            (reinterpret_cast<u64>(r) & 15ull) == 0ull &&
                            SEISMIC_NORM_STRIDE_0 == 1ull &&
                            (reinterpret_cast<u64>(norm) & (4ull * Norm::bytes - 1ull)) == 0ull &&
                            SEISMIC_GATE_STRIDE_0 == 1ull &&
                            (reinterpret_cast<u64>(gate) & (4ull * Gate::bytes - 1ull)) == 0ull &&
                            SEISMIC_RESULT_0_STRIDE_1 == 1ull &&
                            (reinterpret_cast<u64>(result.stored(0)) & (4ull * ResultElem::bytes - 1ull)) == 0ull;
    if (update_vec) {
        if (p_cache) {
            #pragma unroll
            for (int k = 0; k < CACHE_SLOTS; ++k) {
                const u64 i = base4 + static_cast<u64>(k) * step4;
                if (i < width4) {
                    store4<Norm, Gate>(p_buf[k], r, norm, gate, result, i, inverse);
                }
            }
            const u64 tail_i = width4 + threadIdx.x;
            if (tail_i < width) {
                result.put(tail_i,
                    gate_combine(r[tail_i], p_tail, element::at<Norm>(norm, tail_i),
                        element::at<Gate>(gate, tail_i), inverse));
            }
        } else {
            for (u64 i = base4; i < width4; i += step4) {
                const float4 pv = *reinterpret_cast<const float4 *>(p + i);
                store4<Norm, Gate>(pv, r, norm, gate, result, i, inverse);
            }
            for (u64 i = width4 + threadIdx.x; i < width; i += blockDim.x) {
                result.put(i,
                    gate_combine(r[i], p[i], element::at<Norm>(norm, i),
                        element::at<Gate>(gate, i), inverse));
            }
        }
    } else {
        for (u64 i = threadIdx.x; i < width; i += blockDim.x) {
            result.put(i * SEISMIC_RESULT_0_STRIDE_1,
                gate_combine(r[i * SEISMIC_RESIDUAL_STRIDE_1], p[i * SEISMIC_PROJECTED_STRIDE_1],
                    element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_0),
                    element::at<Gate>(gate, i * SEISMIC_GATE_STRIDE_0), inverse));
        }
    }
}
