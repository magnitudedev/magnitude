// inkling_head_prep: fused Q head_l2_clip, K head_l2_clip (tau=1),
// V unweighted per-head RMSNorm, and optional R head_l2_clip.
// One 64-thread group per (head_slot, row) across HQ + HK + HV + HR.
#include "lib/core/activation.h"
#include "lib/core/reduce.h"

typedef ELEMENT_OF(SEISMIC_Q) InElem;
typedef ELEMENT_OF(SEISMIC_RESULT_0) OutElem;

kernel void inkling_head_prep(
    device const uchar *q [[buffer(SEISMIC_BUFFER_Q)]],
    device const float *q_scale [[buffer(SEISMIC_BUFFER_Q_SCALE)]],
    device const uchar *k [[buffer(SEISMIC_BUFFER_K)]],
    device const float *k_scale [[buffer(SEISMIC_BUFFER_K_SCALE)]],
    device const uchar *v [[buffer(SEISMIC_BUFFER_V)]],
    device const uchar *r [[buffer(SEISMIC_BUFFER_R)]],
    device const float *r_scale [[buffer(SEISMIC_BUFFER_R_SCALE)]],
    device const int *coordinates [[buffer(SEISMIC_BUFFER_COORDINATES)]],
    SEISMIC_RESULT_0_PARAM(q_out_cells),
    SEISMIC_RESULT_1_PARAM(k_out_cells),
    SEISMIC_RESULT_2_PARAM(v_out_cells),
    SEISMIC_RESULT_3_PARAM(r_out_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 num_groups [[threadgroups_per_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[2];

    const ulong gid = group.x;
    const ulong HQ = SEISMIC_DIM_HQ;
    const ulong HK = SEISMIC_DIM_HK;
    const ulong HV = SEISMIC_DIM_HV;

    const bool is_q = gid < HQ;
    const bool is_k = !is_q && gid < HQ + HK;
    const bool is_v = !is_q && !is_k && gid < HQ + HK + HV;

    const ulong head = is_q ? gid : (is_k ? gid - HQ : (is_v ? gid - HQ - HK : gid - HQ - HK - HV));
    const ulong dim = (is_q || is_k || is_v) ? SEISMIC_DIM_W : SEISMIC_DIM_DR;

    device const uchar *in_ptr;
    ulong in_s0, in_s1, in_s2;
    device const float *scale_ptr = nullptr;
    ulong scale_base = 0;
    ulong scale_s1 = 0;
    bool has_scale = false;
    float threshold = 0.0f;
    float eps = 0.0f;
    bool use_tau = false;
    ulong out_s0, out_s1, out_s2;

    const float log_floor = as_type<float>(uint(SEISMIC_PARAM_LOG_FLOOR));
    const float log_alpha = as_type<float>(uint(SEISMIC_PARAM_LOG_ALPHA));

    if (is_q) {
        in_ptr = q;
        in_s0 = SEISMIC_Q_STRIDE_0;
        in_s1 = SEISMIC_Q_STRIDE_1;
        in_s2 = SEISMIC_Q_STRIDE_2;
        out_s0 = SEISMIC_RESULT_0_STRIDE_0;
        out_s1 = SEISMIC_RESULT_0_STRIDE_1;
        out_s2 = SEISMIC_RESULT_0_STRIDE_2;
        has_scale = SEISMIC_DIM_SQ > 0;
        scale_ptr = q_scale;
        scale_base = (SEISMIC_DIM_SQ > 1 ? head : 0ul) * SEISMIC_Q_SCALE_STRIDE_0;
        scale_s1 = SEISMIC_Q_SCALE_STRIDE_1;
        threshold = as_type<float>(uint(SEISMIC_PARAM_Q_THRESHOLD));
        eps = as_type<float>(uint(SEISMIC_PARAM_Q_EPSILON));
        use_tau = log_alpha != 0.0f;
    } else if (is_k) {
        in_ptr = k;
        in_s0 = SEISMIC_K_STRIDE_0;
        in_s1 = SEISMIC_K_STRIDE_1;
        in_s2 = SEISMIC_K_STRIDE_2;
        out_s0 = SEISMIC_RESULT_1_STRIDE_0;
        out_s1 = SEISMIC_RESULT_1_STRIDE_1;
        out_s2 = SEISMIC_RESULT_1_STRIDE_2;
        has_scale = SEISMIC_DIM_SK > 0;
        scale_ptr = k_scale;
        scale_base = (SEISMIC_DIM_SK > 1 ? head : 0ul) * SEISMIC_K_SCALE_STRIDE_0;
        scale_s1 = SEISMIC_K_SCALE_STRIDE_1;
        threshold = as_type<float>(uint(SEISMIC_PARAM_K_THRESHOLD));
        eps = as_type<float>(uint(SEISMIC_PARAM_K_EPSILON));
    } else if (is_v) {
        in_ptr = v;
        in_s0 = SEISMIC_V_STRIDE_0;
        in_s1 = SEISMIC_V_STRIDE_1;
        in_s2 = SEISMIC_V_STRIDE_2;
        out_s0 = SEISMIC_RESULT_2_STRIDE_0;
        out_s1 = SEISMIC_RESULT_2_STRIDE_1;
        out_s2 = SEISMIC_RESULT_2_STRIDE_2;
        eps = as_type<float>(uint(SEISMIC_PARAM_V_EPSILON));
    } else {
        in_ptr = r;
        in_s0 = SEISMIC_R_STRIDE_0;
        in_s1 = SEISMIC_R_STRIDE_1;
        in_s2 = SEISMIC_R_STRIDE_2;
        out_s0 = SEISMIC_RESULT_3_STRIDE_0;
        out_s1 = SEISMIC_RESULT_3_STRIDE_1;
        out_s2 = SEISMIC_RESULT_3_STRIDE_2;
        has_scale = SEISMIC_DIM_SR > 0;
        scale_ptr = r_scale;
        scale_base = (SEISMIC_DIM_SR > 1 ? head : 0ul) * SEISMIC_R_SCALE_STRIDE_0;
        scale_s1 = SEISMIC_R_SCALE_STRIDE_1;
        threshold = as_type<float>(uint(SEISMIC_PARAM_R_THRESHOLD));
        eps = as_type<float>(uint(SEISMIC_PARAM_R_EPSILON));
        use_tau = log_alpha != 0.0f;
    }

    const element::Out<OutElem> result(is_q ? q_out_cells : (is_k ? k_out_cells : (is_v ? v_out_cells : r_out_cells)));
    const bool cache_dim = dim <= 256u;
    float s_reg[4];
    if (cache_dim && has_scale) {
        for (uint ki = 0; ki < 4u; ++ki) {
            const ulong c = ulong(thread_index) + ulong(ki) * 64ul;
            if (c < dim)
                s_reg[ki] = scale_ptr[scale_base + c * scale_s1];
        }
    }

    for (ulong row = group.y; row < SEISMIC_DIM_M; row += num_groups.y) {
        const ulong in_base = row * in_s0 + head * in_s1;
        const ulong out_base = row * out_s0 + head * out_s1;

        if (is_v) {
            if (cache_dim) {
                float v_reg[4];
                float sq = 0.0f;
                for (uint ki = 0; ki < 4u; ++ki) {
                    const ulong c = ulong(thread_index) + ulong(ki) * 64ul;
                    if (c < dim) {
                        const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                        v_reg[ki] = val;
                        sq = metal::fma(val, val, sq);
                    }
                }
                const float total_sq = reduce::group_sum<2>(sq, partials, sg, lane);
                const float inv = metal::rsqrt(total_sq / float(dim) + eps);
                for (uint ki = 0; ki < 4u; ++ki) {
                    const ulong c = ulong(thread_index) + ulong(ki) * 64ul;
                    if (c < dim)
                        result.put(out_base + c * out_s2, v_reg[ki] * inv);
                }
            } else {
                float sq = 0.0f;
                for (ulong c = thread_index; c < dim; c += 64u) {
                    const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    sq = metal::fma(val, val, sq);
                }
                const float total_sq = reduce::group_sum<2>(sq, partials, sg, lane);
                const float inv = metal::rsqrt(total_sq / float(dim) + eps);
                for (ulong c = thread_index; c < dim; c += 64u) {
                    const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    result.put(out_base + c * out_s2, val * inv);
                }
            }
        } else {
            float tau = 1.0f;
            if (use_tau) {
                const float pos = float(coordinates[row * SEISMIC_COORDINATES_STRIDE_0]);
                const float ratio = (pos + 1.0f) / log_floor;
                tau = 1.0f + log_alpha * metal::log(metal::max(1.0f, ratio));
            }

            if (cache_dim) {
                float v_reg[4];
                float sq = 0.0f;
                for (uint ki = 0; ki < 4u; ++ki) {
                    const ulong c = ulong(thread_index) + ulong(ki) * 64ul;
                    if (c < dim) {
                        float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                        if (has_scale)
                            val *= s_reg[ki];
                        v_reg[ki] = val;
                        sq = metal::fma(val, val, sq);
                    }
                }
                const float total_sq = reduce::group_sum<2>(sq, partials, sg, lane);
                const float clip = metal::min(1.0f, threshold / (metal::sqrt(total_sq) + eps));
                const float factor = clip * tau;
                for (uint ki = 0; ki < 4u; ++ki) {
                    const ulong c = ulong(thread_index) + ulong(ki) * 64ul;
                    if (c < dim)
                        result.put(out_base + c * out_s2, v_reg[ki] * factor);
                }
            } else {
                float sq = 0.0f;
                for (ulong c = thread_index; c < dim; c += 64u) {
                    float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    if (has_scale)
                        val *= scale_ptr[scale_base + c * scale_s1];
                    sq = metal::fma(val, val, sq);
                }
                const float total_sq = reduce::group_sum<2>(sq, partials, sg, lane);
                const float clip = metal::min(1.0f, threshold / (metal::sqrt(total_sq) + eps));
                const float factor = clip * tau;
                for (ulong c = thread_index; c < dim; c += 64u) {
                    float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    if (has_scale)
                        val *= scale_ptr[scale_base + c * scale_s1];
                    result.put(out_base + c * out_s2, val * factor);
                }
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
}
