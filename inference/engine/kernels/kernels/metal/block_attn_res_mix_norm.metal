// block_attn_res_mix_norm: fused depth-wise softmax attention over S F32
// residual sources `[S, M, H]` (H <= 4096) followed by per-stream RMSNorm into
// `[Q, M, H] A`. Mixed F32 values are retained on-chip in registers across the
// RMSNorm reduction so S sources are never mixed twice.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

kernel void block_attn_res_mix_norm(
    device const float *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],
    device const float *queries [[buffer(SEISMIC_BUFFER_QUERIES)]],
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    threadgroup float *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    const ulong row = group.x;
    const ulong q = group.y;
    const ulong S = SEISMIC_DIM_S;
    const ulong H = SEISMIC_DIM_H;
    const ulong NG = SEISMIC_DIM_NG;
    const ulong norm_row = (NG == 1ul) ? 0ul : q;
    const float mix_eps = as_type<float>(uint(SEISMIC_PARAM_MIX_EPSILON));
    const float scale = as_type<float>(uint(SEISMIC_PARAM_SCALE));
    const bool norm_v = SEISMIC_PARAM_NORMALIZE_VALUES != 0;
    const float norm_eps = as_type<float>(uint(SEISMIC_PARAM_NORM_EPSILON));

    threadgroup float *sg_partials = shared;
    threadgroup float *coeff = shared + S * 16ul;

    device const float *q_row = queries + q * SEISMIC_QUERIES_STRIDE_0;
    const ulong src_s0 = SEISMIC_SOURCES_STRIDE_0;
    const ulong src_row_off = row * SEISMIC_SOURCES_STRIDE_1;
    const ulong norm_base = norm_row * SEISMIC_NORM_STRIDE_0;
    const element::Out<activation::Act> result(result_cells);
    const ulong out_base = q * SEISMIC_RESULT_0_STRIDE_0 + row * SEISMIC_RESULT_0_STRIDE_1;

    for (ulong s = 0; s < S; ++s) {
        device const float *src = sources + s * src_s0 + src_row_off;
        float sq = 0.0f;
        float dot = 0.0f;
        for (ulong i = ulong(thread_index); i < H; i += 256ul) {
            const float v = src[i * SEISMIC_SOURCES_STRIDE_2];
            const float qv = q_row[i * SEISMIC_QUERIES_STRIDE_1];
            sq = metal::fma(v, v, sq);
            dot = metal::fma(qv, v, dot);
        }
        sq = simd_sum(sq);
        dot = simd_sum(dot);
        if (lane == 0u) {
            sg_partials[s * 16ul + sg] = sq;
            sg_partials[s * 16ul + 8ul + sg] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        float inv_l[64];
        float logit_l[64];
        float maximum = -INFINITY;
        const float inv_h = 1.0f / float(H);
        for (ulong s = 0; s < S; ++s) {
            float total_sq = 0.0f;
            float total_dot = 0.0f;
            for (uint w = 0; w < 8u; ++w) {
                total_sq += sg_partials[s * 16ul + w];
                total_dot += sg_partials[s * 16ul + 8ul + w];
            }
            const float r = metal::rsqrt(total_sq * inv_h + mix_eps);
            const float l = total_dot * r * scale;
            inv_l[s] = r;
            logit_l[s] = l;
            maximum = metal::max(maximum, l);
        }
        float total = 0.0f;
        for (ulong s = 0; s < S; ++s) {
            const float e = metal::exp(logit_l[s] - maximum);
            logit_l[s] = e;
            total += e;
        }
        const float inv_total = 1.0f / total;
        for (ulong s = 0; s < S; ++s) {
            const float w = logit_l[s] * inv_total;
            coeff[s] = norm_v ? w * inv_l[s] : w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single pass over S sources: retain mixed values in registers (H <= 4096 -> <= 16 per thread).
    float mixed[16];
    float sq_out = 0.0f;
    uint n_elem = 0u;
    for (uint k = 0u; k < 16u; ++k) {
        const ulong i = ulong(thread_index) + ulong(k) * 256ul;
        if (i >= H)
            break;
        float acc = 0.0f;
        for (ulong s = 0; s < S; ++s) {
            acc = metal::fma(coeff[s], sources[s * src_s0 + src_row_off + i * SEISMIC_SOURCES_STRIDE_2], acc);
        }
        mixed[k] = acc;
        sq_out = metal::fma(acc, acc, sq_out);
        n_elem = k + 1u;
    }
    sq_out = simd_sum(sq_out);
    if (lane == 0u)
        sg_partials[sg] = sq_out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq_out = 0.0f;
    for (uint w = 0; w < 8u; ++w)
        total_sq_out += sg_partials[w];
    const float inv_out = metal::rsqrt(total_sq_out / float(H) + norm_eps);

    for (uint k = 0u; k < n_elem; ++k) {
        const ulong i = ulong(thread_index) + ulong(k) * 256ul;
        const float nv = element::at<Norm>(norm, norm_base + i * SEISMIC_NORM_STRIDE_1);
        result.put(out_base + i * SEISMIC_RESULT_0_STRIDE_2, (mixed[k] * inv_out) * nv);
    }
}
