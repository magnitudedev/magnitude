// inkling_head_prep: fused Q head_l2_clip, K head_l2_clip (tau=1),
// V unweighted per-head RMSNorm, and optional R head_l2_clip.
// One 64-thread block per (head_slot, row) across HQ + HK + HV + HR.
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;
using element::u8;

extern "C" __global__ void inkling_head_prep(SEISMIC_KERNEL_PARAMS) {
    using InElem = ELEMENT_OF(SEISMIC_Q);
    using OutElem = ELEMENT_OF(SEISMIC_RESULT_0);
    __shared__ float partials[32];

    const u64 gid = blockIdx.x;
    const u64 HQ = SEISMIC_DIM_HQ;
    const u64 HK = SEISMIC_DIM_HK;
    const u64 HV = SEISMIC_DIM_HV;

    const bool is_q = gid < HQ;
    const bool is_k = !is_q && gid < HQ + HK;
    const bool is_v = !is_q && !is_k && gid < HQ + HK + HV;

    const u64 head = is_q ? gid : (is_k ? gid - HQ : (is_v ? gid - HQ - HK : gid - HQ - HK - HV));
    const u64 dim = (is_q || is_k || is_v) ? SEISMIC_DIM_W : SEISMIC_DIM_DR;

    const u8 *in_ptr;
    u64 in_s0, in_s1, in_s2;
    element::Out<OutElem> out_base = SEISMIC_RESULT_0_OUT;
    u64 out_s0, out_s1, out_s2;
    const float *scale_ptr = nullptr;
    u64 scale_base = 0;
    u64 scale_s1 = 0;
    bool has_scale = false;
    float threshold = 0.0f;
    float eps = 0.0f;
    bool use_tau = false;

    const float log_floor = __uint_as_float((unsigned)SEISMIC_PARAM_LOG_FLOOR);
    const float log_alpha = __uint_as_float((unsigned)SEISMIC_PARAM_LOG_ALPHA);

    if (is_q) {
        in_ptr = SEISMIC_PTR(SEISMIC_BUFFER_Q);
        in_s0 = SEISMIC_Q_STRIDE_0;
        in_s1 = SEISMIC_Q_STRIDE_1;
        in_s2 = SEISMIC_Q_STRIDE_2;
        out_base = SEISMIC_RESULT_0_OUT;
        out_s0 = SEISMIC_RESULT_0_STRIDE_0;
        out_s1 = SEISMIC_RESULT_0_STRIDE_1;
        out_s2 = SEISMIC_RESULT_0_STRIDE_2;
        has_scale = SEISMIC_DIM_SQ > 0;
        scale_ptr = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_Q_SCALE));
        scale_base = (SEISMIC_DIM_SQ > 1 ? head : 0ull) * SEISMIC_Q_SCALE_STRIDE_0;
        scale_s1 = SEISMIC_Q_SCALE_STRIDE_1;
        threshold = __uint_as_float((unsigned)SEISMIC_PARAM_Q_THRESHOLD);
        eps = __uint_as_float((unsigned)SEISMIC_PARAM_Q_EPSILON);
        use_tau = log_alpha != 0.0f;
    } else if (is_k) {
        in_ptr = SEISMIC_PTR(SEISMIC_BUFFER_K);
        in_s0 = SEISMIC_K_STRIDE_0;
        in_s1 = SEISMIC_K_STRIDE_1;
        in_s2 = SEISMIC_K_STRIDE_2;
        out_base = SEISMIC_RESULT_1_OUT;
        out_s0 = SEISMIC_RESULT_1_STRIDE_0;
        out_s1 = SEISMIC_RESULT_1_STRIDE_1;
        out_s2 = SEISMIC_RESULT_1_STRIDE_2;
        has_scale = SEISMIC_DIM_SK > 0;
        scale_ptr = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_K_SCALE));
        scale_base = (SEISMIC_DIM_SK > 1 ? head : 0ull) * SEISMIC_K_SCALE_STRIDE_0;
        scale_s1 = SEISMIC_K_SCALE_STRIDE_1;
        threshold = __uint_as_float((unsigned)SEISMIC_PARAM_K_THRESHOLD);
        eps = __uint_as_float((unsigned)SEISMIC_PARAM_K_EPSILON);
    } else if (is_v) {
        in_ptr = SEISMIC_PTR(SEISMIC_BUFFER_V);
        in_s0 = SEISMIC_V_STRIDE_0;
        in_s1 = SEISMIC_V_STRIDE_1;
        in_s2 = SEISMIC_V_STRIDE_2;
        out_base = SEISMIC_RESULT_2_OUT;
        out_s0 = SEISMIC_RESULT_2_STRIDE_0;
        out_s1 = SEISMIC_RESULT_2_STRIDE_1;
        out_s2 = SEISMIC_RESULT_2_STRIDE_2;
        eps = __uint_as_float((unsigned)SEISMIC_PARAM_V_EPSILON);
    } else {
        in_ptr = SEISMIC_PTR(SEISMIC_BUFFER_R);
        in_s0 = SEISMIC_R_STRIDE_0;
        in_s1 = SEISMIC_R_STRIDE_1;
        in_s2 = SEISMIC_R_STRIDE_2;
        out_base = SEISMIC_RESULT_3_OUT;
        out_s0 = SEISMIC_RESULT_3_STRIDE_0;
        out_s1 = SEISMIC_RESULT_3_STRIDE_1;
        out_s2 = SEISMIC_RESULT_3_STRIDE_2;
        has_scale = SEISMIC_DIM_SR > 0;
        scale_ptr = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_R_SCALE));
        scale_base = (SEISMIC_DIM_SR > 1 ? head : 0ull) * SEISMIC_R_SCALE_STRIDE_0;
        scale_s1 = SEISMIC_R_SCALE_STRIDE_1;
        threshold = __uint_as_float((unsigned)SEISMIC_PARAM_R_THRESHOLD);
        eps = __uint_as_float((unsigned)SEISMIC_PARAM_R_EPSILON);
        use_tau = log_alpha != 0.0f;
    }

    const int *coordinates = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES));

    const bool cache_dim = dim <= 256u;
    float s_reg[4];
    // Static channel scale weights: overlap loads with predecessor tail before PDL wait.
    if (cache_dim && has_scale) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 64u;
            if (c < dim)
                s_reg[k] = scale_ptr[scale_base + c * scale_s1];
        }
    }
    seismic_dependency_start();

    for (u64 row = blockIdx.y; row < SEISMIC_DIM_M; row += gridDim.y) {
        const u64 in_base = row * in_s0 + head * in_s1;
        const auto result = out_base.offset(row * out_s0 + head * out_s1);

        if (is_v) {
            if (cache_dim) {
                float v_reg[4];
                float sq = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 64u;
                    if (c < dim) {
                        const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                        v_reg[k] = val;
                        sq = seismic_fma_rn(val, val, sq);
                    }
                }
                const float total_sq = reduce::group_sum(sq, partials);
                const float inv = rsqrtf(total_sq / static_cast<float>(dim) + eps);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 64u;
                    if (c < dim)
                        result.put(c * out_s2, v_reg[k] * inv);
                }
            } else {
                float sq = 0.0f;
                for (u64 c = threadIdx.x; c < dim; c += blockDim.x) {
                    const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    sq = seismic_fma_rn(val, val, sq);
                }
                const float total_sq = reduce::group_sum(sq, partials);
                const float inv = rsqrtf(total_sq / static_cast<float>(dim) + eps);
                for (u64 c = threadIdx.x; c < dim; c += blockDim.x) {
                    const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    result.put(c * out_s2, val * inv);
                }
            }
        } else {
            float tau = 1.0f;
            if (use_tau) {
                const float pos = (float)coordinates[row * SEISMIC_COORDINATES_STRIDE_0];
                const float ratio = (pos + 1.0f) / log_floor;
                tau = 1.0f + log_alpha * logf(fmaxf(1.0f, ratio));
            }

            if (cache_dim) {
                float v_reg[4];
                float sq = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 64u;
                    if (c < dim) {
                        float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                        if (has_scale)
                            val *= s_reg[k];
                        v_reg[k] = val;
                        sq = seismic_fma_rn(val, val, sq);
                    }
                }
                const float total_sq = reduce::group_sum(sq, partials);
                const float clip = fminf(1.0f, threshold / (sqrtf(total_sq) + eps));
                const float factor = clip * tau;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 64u;
                    if (c < dim)
                        result.put(c * out_s2, v_reg[k] * factor);
                }
            } else {
                float sq = 0.0f;
                for (u64 c = threadIdx.x; c < dim; c += blockDim.x) {
                    float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    if (has_scale)
                        val *= scale_ptr[scale_base + c * scale_s1];
                    sq = seismic_fma_rn(val, val, sq);
                }
                const float total_sq = reduce::group_sum(sq, partials);
                const float clip = fminf(1.0f, threshold / (sqrtf(total_sq) + eps));
                const float factor = clip * tau;
                for (u64 c = threadIdx.x; c < dim; c += blockDim.x) {
                    float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    if (has_scale)
                        val *= scale_ptr[scale_base + c * scale_s1];
                    result.put(c * out_s2, val * factor);
                }
            }
        }
    }
}
