// rms_concat_project: fused `[RMS(a, eps) || RMS(b, eps)] @ W^T` rounded to A.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

kernel void rms_concat_project(
    device const float *a [[buffer(SEISMIC_BUFFER_A)]],
    device const float *b [[buffer(SEISMIC_BUFFER_B)]],
    device const uchar *weight [[buffer(SEISMIC_BUFFER_WEIGHT)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    using WElem = ELEMENT_OF(SEISMIC_ELEMENT_W);
    threadgroup float partials[8];
    const ulong row = ulong(tg.x);
    const ulong q = ulong(tg.y);
    const ulong qa = (SEISMIC_DIM_QA == 1ul) ? 0ul : q;
    const ulong H = SEISMIC_DIM_H;
    const ulong R = SEISMIC_DIM_R;
    const float eps = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    device const float *ar = a + qa * SEISMIC_A_STRIDE_0 + row * SEISMIC_A_STRIDE_1;
    device const float *br = b + q * SEISMIC_B_STRIDE_0 + row * SEISMIC_B_STRIDE_1;
    float sq_a = 0.0f;
    float sq_b = 0.0f;
    for (ulong i = thread_index; i < H; i += 256u) {
        const float va = ar[i * SEISMIC_A_STRIDE_2];
        const float vb = br[i * SEISMIC_B_STRIDE_2];
        sq_a = metal::fma(va, va, sq_a);
        sq_b = metal::fma(vb, vb, sq_b);
    }
    const float inv_a = metal::rsqrt(reduce::group_sum<8>(sq_a, partials, sg, lane) / float(H) + eps);
    const float inv_b = metal::rsqrt(reduce::group_sum<8>(sq_b, partials, sg, lane) / float(H) + eps);
    const element::Out<activation::Act> result(result_cells);
    const ulong out_base = row * SEISMIC_RESULT_0_STRIDE_0 + (q * R) * SEISMIC_RESULT_0_STRIDE_1;
    for (ulong r = thread_index; r < R; r += 256u) {
        const ulong w_row = q * SEISMIC_WEIGHT_STRIDE_0 + r * SEISMIC_WEIGHT_STRIDE_1;
        float acc = 0.0f;
        for (ulong i = 0; i < H; ++i) {
            const float na = activation::Act::round(ar[i * SEISMIC_A_STRIDE_2] * inv_a);
            const float nb = activation::Act::round(br[i * SEISMIC_B_STRIDE_2] * inv_b);
            const float wa = element::at<WElem>(weight, w_row + i * SEISMIC_WEIGHT_STRIDE_2);
            const float wb = element::at<WElem>(weight, w_row + (H + i) * SEISMIC_WEIGHT_STRIDE_2);
            acc = metal::fma(na, wa, acc);
            acc = metal::fma(nb, wb, acc);
        }
        result.put(out_base + r * SEISMIC_RESULT_0_STRIDE_1, acc);
    }
}
