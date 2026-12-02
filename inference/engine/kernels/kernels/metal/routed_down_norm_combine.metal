// routed_down_norm_combine on Metal (contract and portable body in routed.seismic):
// Two-launch fused norm-aware unsited combine with tiny `[M, K]` `inv_rms` scratch:
// 1. `routed_down_norm_combine_rms`: threadgroup `(k, m)` of 256 threads computes
//    `inv_rms[m * K + k] = (e >= 0 && e < E) ? rsqrt(sum_sq / H + epsilon) : 0.0f`.
// 2. `routed_down_norm_combine_sum`: threadgroup `(tile, m)` of 256 threads (4 channels/thread)
//    accumulates `weights[m, k] * A(published[m, k, h] * inv_rms[m * K + k] * norm[e, h])`
//    in choice order, adds `base[m, h]`, and writes `result[m, h]`.
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

typedef ELEMENT_OF(SEISMIC_PUBLISHED) PubElem;
typedef ELEMENT_OF(SEISMIC_NORM) NormElem;
typedef ELEMENT_OF(SEISMIC_RESULT_0) ResultElem;

constant constexpr ulong STEP4 = 1024ul;

kernel void routed_down_norm_combine_rms(
    device const uchar *published [[buffer(SEISMIC_BUFFER_PUBLISHED)]],
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device float *inv_rms [[buffer(SEISMIC_BUFFER_SCRATCH_INV_RMS)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[8];
    const ulong k = group.x;
    const ulong m = group.y;
    const ulong slot = m * SEISMIC_DIM_K + k;
    const int e = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];
    if (e < 0 || ulong(e) >= SEISMIC_DIM_E) {
        if (thread_index == 0u) {
            inv_rms[slot] = 0.0f;
        }
        return;
    }
    const ulong width = SEISMIC_DIM_H;
    const ulong width4 = width & ~3ul;
    const ulong base4 = ulong(thread_index) * 4ul;
    const ulong row_offset = m * SEISMIC_PUBLISHED_STRIDE_0 + k * SEISMIC_PUBLISHED_STRIDE_1;
    float squares = 0.0f;
    if (SEISMIC_PUBLISHED_STRIDE_2 == 1ul) {
        device const PubElem::storage *p_base =
            reinterpret_cast<device const PubElem::storage *>(published) + row_offset;
        for (ulong i = base4; i < width4; i += STEP4) {
            const float4 v = PubElem::load4(p_base + i);
            squares = metal::fma(v.x, v.x, squares);
            squares = metal::fma(v.y, v.y, squares);
            squares = metal::fma(v.z, v.z, squares);
            squares = metal::fma(v.w, v.w, squares);
        }
        for (ulong i = width4 + thread_index; i < width; i += 256u) {
            const float v = PubElem::load(p_base[i]);
            squares = metal::fma(v, v, squares);
        }
    } else {
        for (ulong i = thread_index; i < width; i += 256u) {
            const float v = element::at<PubElem>(published, row_offset + i * SEISMIC_PUBLISHED_STRIDE_2);
            squares = metal::fma(v, v, squares);
        }
    }
    const float total = reduce::group_sum<8>(squares, partials, sg, lane);
    if (thread_index == 0u) {
        const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
        inv_rms[slot] = metal::rsqrt(total / float(width) + epsilon);
    }
}

kernel void routed_down_norm_combine_sum(
    device const float *base [[buffer(SEISMIC_BUFFER_BASE)]],
    device const uchar *published [[buffer(SEISMIC_BUFFER_PUBLISHED)]],
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device const float *weights [[buffer(SEISMIC_BUFFER_WEIGHTS)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    device const float *inv_rms [[buffer(SEISMIC_BUFFER_SCRATCH_INV_RMS)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const ulong width = SEISMIC_DIM_H;
    const ulong n = (ulong(group.x) * 256ul + ulong(tid)) * 4ul;
    if (n >= width) {
        return;
    }
    const ulong m = group.y;
    const ulong K = SEISMIC_DIM_K;
    const ulong E = SEISMIC_DIM_E;
    const element::Out<ResultElem> result(result_cells);
    const ulong base_row = m * SEISMIC_BASE_STRIDE_0;
    const ulong out_row = m * SEISMIC_RESULT_0_STRIDE_0;
    const ulong routes_row = m * SEISMIC_ROUTES_STRIDE_0;
    const ulong weights_row = m * SEISMIC_WEIGHTS_STRIDE_0;
    const ulong pub_row_m = m * SEISMIC_PUBLISHED_STRIDE_0;
    const ulong inv_row = m * K;

    const bool vec4_ok = (n + 4ul <= width) && (SEISMIC_PUBLISHED_STRIDE_2 == 1ul) && (SEISMIC_NORM_STRIDE_1 == 1ul);
    if (vec4_ok) {
        device const PubElem::storage *pub_ptr = reinterpret_cast<device const PubElem::storage *>(published);
        device const NormElem::storage *norm_ptr = reinterpret_cast<device const NormElem::storage *>(norm);
        float4 sum = float4(0.0f);
        for (ulong k = 0ul; k < K; ++k) {
            const int e = routes[routes_row + k * SEISMIC_ROUTES_STRIDE_1];
            if (e < 0 || ulong(e) >= E) {
                continue;
            }
            const float w = weights[weights_row + k * SEISMIC_WEIGHTS_STRIDE_1];
            const float inv = inv_rms[inv_row + k];
            const float4 p = PubElem::load4(pub_ptr + pub_row_m + k * SEISMIC_PUBLISHED_STRIDE_1 + n);
            const float4 nv = NormElem::load4(norm_ptr + ulong(e) * SEISMIC_NORM_STRIDE_0 + n);
            const float4 raw = (p * inv) * nv;
            const float4 normed = float4(
                PubElem::round(raw.x), PubElem::round(raw.y), PubElem::round(raw.z), PubElem::round(raw.w));
            sum = metal::fma(float4(w), normed, sum);
        }
        float4 b4;
        if (SEISMIC_BASE_STRIDE_1 == 1ul) {
            b4 = float4(*reinterpret_cast<device const packed_float4 *>(base + base_row + n));
        } else {
            b4 = float4(
                base[base_row + (n + 0ul) * SEISMIC_BASE_STRIDE_1],
                base[base_row + (n + 1ul) * SEISMIC_BASE_STRIDE_1],
                base[base_row + (n + 2ul) * SEISMIC_BASE_STRIDE_1],
                base[base_row + (n + 3ul) * SEISMIC_BASE_STRIDE_1]);
        }
        const float4 out4 = b4 + sum;
        if (SEISMIC_RESULT_0_STRIDE_1 == 1ul) {
            result.put4(out_row + n, out4);
        } else {
            for (ulong i = 0ul; i < 4ul; ++i) {
                result.put(out_row + (n + i) * SEISMIC_RESULT_0_STRIDE_1, out4[uint(i)]);
            }
        }
    } else {
        for (ulong i = 0ul; i < 4ul && n + i < width; ++i) {
            const ulong col = n + i;
            float sum = 0.0f;
            for (ulong k = 0ul; k < K; ++k) {
                const int e = routes[routes_row + k * SEISMIC_ROUTES_STRIDE_1];
                if (e < 0 || ulong(e) >= E) {
                    continue;
                }
                const float w = weights[weights_row + k * SEISMIC_WEIGHTS_STRIDE_1];
                const float inv = inv_rms[inv_row + k];
                const float p = element::at<PubElem>(
                    published, pub_row_m + k * SEISMIC_PUBLISHED_STRIDE_1 + col * SEISMIC_PUBLISHED_STRIDE_2);
                const float nv = element::at<NormElem>(norm, ulong(e) * SEISMIC_NORM_STRIDE_0 + col * SEISMIC_NORM_STRIDE_1);
                sum = metal::fma(w, PubElem::round(p * inv * nv), sum);
            }
            const float b = base[base_row + col * SEISMIC_BASE_STRIDE_1];
            result.put(out_row + col * SEISMIC_RESULT_0_STRIDE_1, b + sum);
        }
    }
}
