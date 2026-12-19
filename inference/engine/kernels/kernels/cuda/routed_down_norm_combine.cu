// routed_down_norm_combine on CUDA (contract and portable body in routed.seismic):
// Two-launch fused norm-aware unsited combine with tiny `[M, K]` `inv_rms` scratch:
// 1. `routed_down_norm_combine_rms`: block `(k, m)` of 256 threads computes
//    `inv_rms[m * K + k] = (e >= 0 && e < E) ? rsqrtf(sum_sq / H + epsilon) : 0.0f`.
// 2. `routed_down_norm_combine_sum`: block `(tile, m)` of 256 threads (4 channels/thread)
//    accumulates `weights[m, k] * A(published[m, k, h] * inv_rms[m * K + k] * norm[e, h])`
//    in choice order, adds `base[m, h]`, and writes `result[m, h]`.
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

using element::u64;
using element::u8;

extern "C" __global__ void routed_down_norm_combine_rms(SEISMIC_KERNEL_PARAMS) {
    using PubElem = ELEMENT_OF(SEISMIC_PUBLISHED);
    __shared__ float partials[32];
    const u64 k = blockIdx.x;
    const u64 m = blockIdx.y;
    const u64 slot = m * SEISMIC_DIM_K + k;
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));
    float *inv_rms = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_INV_RMS));
    const int e = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];
    if (e < 0 || static_cast<u64>(e) >= SEISMIC_DIM_E) {
        if (threadIdx.x == 0) {
            inv_rms[slot] = 0.0f;
        }
        return;
    }
    const u64 width = SEISMIC_DIM_H;
    const u64 width4 = width & ~3ull;
    const u64 step4 = static_cast<u64>(blockDim.x) * 4ull;
    const u64 base4 = static_cast<u64>(threadIdx.x) * 4ull;
    const u8 *published = SEISMIC_PTR(SEISMIC_BUFFER_PUBLISHED);
    const u64 row_offset = m * SEISMIC_PUBLISHED_STRIDE_0 + k * SEISMIC_PUBLISHED_STRIDE_1;
    const u8 *row_ptr = published + row_offset * PubElem::bytes;
    const bool p_vec = SEISMIC_PUBLISHED_STRIDE_2 == 1ull &&
                       (reinterpret_cast<u64>(row_ptr) & (4ull * PubElem::bytes - 1ull)) == 0ull;
    float squares = 0.0f;
    if (p_vec) {
        for (u64 i = base4; i < width4; i += step4) {
            float pv[4];
            element::span<PubElem, 4, false>(row_ptr, i, pv);
            squares = seismic_fma_rn(pv[0], pv[0], squares);
            squares = seismic_fma_rn(pv[1], pv[1], squares);
            squares = seismic_fma_rn(pv[2], pv[2], squares);
            squares = seismic_fma_rn(pv[3], pv[3], squares);
        }
        for (u64 i = width4 + threadIdx.x; i < width; i += blockDim.x) {
            const float v = element::at<PubElem>(row_ptr, i);
            squares = seismic_fma_rn(v, v, squares);
        }
    } else {
        for (u64 i = threadIdx.x; i < width; i += blockDim.x) {
            const float v = element::at<PubElem>(published, row_offset + i * SEISMIC_PUBLISHED_STRIDE_2);
            squares = seismic_fma_rn(v, v, squares);
        }
    }
    const float total = reduce::group_sum(squares, partials);
    if (threadIdx.x == 0) {
        const float epsilon = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
        inv_rms[slot] = rsqrtf(total / (float)width + epsilon);
    }
}

extern "C" __global__ void routed_down_norm_combine_sum(SEISMIC_KERNEL_PARAMS) {
    using PubElem = ELEMENT_OF(SEISMIC_PUBLISHED);
    using NormElem = ELEMENT_OF(SEISMIC_NORM);
    using ResultElem = ELEMENT_OF(SEISMIC_RESULT_0);
    const u64 width = SEISMIC_DIM_H;
    const u64 n = (static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (n >= width) {
        return;
    }
    const u64 m = blockIdx.y;
    const u64 K = SEISMIC_DIM_K;
    const u64 E = SEISMIC_DIM_E;
    const float *base = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_BASE)) + m * SEISMIC_BASE_STRIDE_0;
    const u8 *published = SEISMIC_PTR(SEISMIC_BUFFER_PUBLISHED);
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES)) + m * SEISMIC_ROUTES_STRIDE_0;
    const float *weights =
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_WEIGHTS)) + m * SEISMIC_WEIGHTS_STRIDE_0;
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const float *inv_rms = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_INV_RMS)) + m * K;
    const auto result = SEISMIC_RESULT_0_OUT.offset(m * SEISMIC_RESULT_0_STRIDE_0);
    const u64 pub_row_m = m * SEISMIC_PUBLISHED_STRIDE_0;

    const bool vec4_ok = (n + 4ull <= width) &&
                         SEISMIC_PUBLISHED_STRIDE_2 == 1ull &&
                         SEISMIC_NORM_STRIDE_1 == 1ull &&
                         SEISMIC_BASE_STRIDE_1 == 1ull &&
                         SEISMIC_RESULT_0_STRIDE_1 == 1ull &&
                         ((SEISMIC_PUBLISHED_STRIDE_1 & 3ull) == 0ull || K <= 1ull) &&
                         ((SEISMIC_NORM_STRIDE_0 & 3ull) == 0ull || E <= 1ull) &&
                         (reinterpret_cast<u64>(published + (pub_row_m + n) * PubElem::bytes) &
                          (4ull * PubElem::bytes - 1ull)) == 0ull &&
                         (reinterpret_cast<u64>(norm + n * NormElem::bytes) &
                          (4ull * NormElem::bytes - 1ull)) == 0ull &&
                         (reinterpret_cast<u64>(base + n) & 15ull) == 0ull &&
                         (reinterpret_cast<u64>(result.stored(n)) & (4ull * ResultElem::bytes - 1ull)) == 0ull;

    if (vec4_ok) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (u64 k = 0; k < K; ++k) {
            const int e = routes[k * SEISMIC_ROUTES_STRIDE_1];
            if (e < 0 || static_cast<u64>(e) >= E) {
                continue;
            }
            const float w = weights[k * SEISMIC_WEIGHTS_STRIDE_1];
            const float inv = inv_rms[k];
            float pv[4];
            float nv[4];
            element::span<PubElem, 4, false>(published, pub_row_m + k * SEISMIC_PUBLISHED_STRIDE_1 + n, pv);
            element::span<NormElem, 4, false>(norm, static_cast<u64>(e) * SEISMIC_NORM_STRIDE_0 + n, nv);
            s0 = __fmaf_rn(w, PubElem::round(pv[0] * inv * nv[0]), s0);
            s1 = __fmaf_rn(w, PubElem::round(pv[1] * inv * nv[1]), s1);
            s2 = __fmaf_rn(w, PubElem::round(pv[2] * inv * nv[2]), s2);
            s3 = __fmaf_rn(w, PubElem::round(pv[3] * inv * nv[3]), s3);
        }
        const float4 b = *reinterpret_cast<const float4 *>(base + n);
        const float out4[4] = {b.x + s0, b.y + s1, b.z + s2, b.w + s3};
        result.template put_span<4>(n, out4);
    } else {
        for (u64 i = 0; i < 4ull && n + i < width; ++i) {
            const u64 col = n + i;
            float sum = 0.0f;
            for (u64 k = 0; k < K; ++k) {
                const int e = routes[k * SEISMIC_ROUTES_STRIDE_1];
                if (e < 0 || static_cast<u64>(e) >= E) {
                    continue;
                }
                const float w = weights[k * SEISMIC_WEIGHTS_STRIDE_1];
                const float inv = inv_rms[k];
                const float p = element::at<PubElem>(
                    published, pub_row_m + k * SEISMIC_PUBLISHED_STRIDE_1 + col * SEISMIC_PUBLISHED_STRIDE_2);
                const float nv =
                    element::at<NormElem>(norm, static_cast<u64>(e) * SEISMIC_NORM_STRIDE_0 + col * SEISMIC_NORM_STRIDE_1);
                sum = __fmaf_rn(w, PubElem::round(p * inv * nv), sum);
            }
            const float b = base[col * SEISMIC_BASE_STRIDE_1];
            result.put(col * SEISMIC_RESULT_0_STRIDE_1, b + sum);
        }
    }
}
