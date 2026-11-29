// inkling_head_prep: fused Q head_l2_clip, K head_l2_clip (tau=1),
// V unweighted per-head RMSNorm, and optional R head_l2_clip.
// One 128-thread block (4 warps) per (head_slot, row_tile_of_4): each warp
// independently processes one (head_slot, row) with zero shared memory,
// zero __syncthreads(), and vectorized 4-element loads/stores for W == 128.
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;
using element::u8;

extern "C" __global__ void inkling_head_prep(SEISMIC_KERNEL_PARAMS) {
    using InElem = ELEMENT_OF(SEISMIC_Q);
    using OutElem = ELEMENT_OF(SEISMIC_RESULT_0);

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
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;

    const bool fast128 = (dim == 128u) && (in_s2 == 1u) && (out_s2 == 1u);
    const bool cache128 = !fast128 && (dim <= 128u);
    const u64 c_base = static_cast<u64>(lane) * 4u;

    float s_reg[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    // Static channel scale weights: overlap loads with predecessor tail before PDL wait.
    if (has_scale) {
        if (fast128) {
            if (scale_s1 == 1u) {
                activation::load4_f32_aligned(scale_ptr + scale_base + c_base, s_reg);
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    s_reg[k] = scale_ptr[scale_base + (c_base + static_cast<u64>(k)) * scale_s1];
            }
        } else if (cache128) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const u64 c = static_cast<u64>(lane) + static_cast<u64>(k) * 32u;
                if (c < dim)
                    s_reg[k] = scale_ptr[scale_base + c * scale_s1];
            }
        }
    }

    seismic_dependency_start();

    const u64 row_stride = static_cast<u64>(gridDim.y) * 4u;
    for (u64 row = static_cast<u64>(blockIdx.y) * 4u + static_cast<u64>(warp);
         row < SEISMIC_DIM_M; row += row_stride) {
        const u64 in_base = row * in_s0 + head * in_s1;
        const auto result = out_base.offset(row * out_s0 + head * out_s1);

        if (fast128) {
            float v_reg[4];
            element::span<InElem, 4, false>(in_ptr, in_base + c_base, v_reg);
            if (is_v) {
                float sq = 0.0f;
                sq = seismic_fma_rn(v_reg[0], v_reg[0], sq);
                sq = seismic_fma_rn(v_reg[1], v_reg[1], sq);
                sq = seismic_fma_rn(v_reg[2], v_reg[2], sq);
                sq = seismic_fma_rn(v_reg[3], v_reg[3], sq);
                const float total_sq = seismic_warp_sum_f32(sq);
                const float inv = rsqrtf(total_sq * (1.0f / 128.0f) + eps);
                v_reg[0] *= inv;
                v_reg[1] *= inv;
                v_reg[2] *= inv;
                v_reg[3] *= inv;
                activation::put4_aligned(result, c_base, v_reg);
            } else {
                float tau = 1.0f;
                if (use_tau) {
                    const float pos = (float)coordinates[row * SEISMIC_COORDINATES_STRIDE_0];
                    const float ratio = (pos + 1.0f) / log_floor;
                    tau = 1.0f + log_alpha * logf(fmaxf(1.0f, ratio));
                }
                if (has_scale) {
                    v_reg[0] *= s_reg[0];
                    v_reg[1] *= s_reg[1];
                    v_reg[2] *= s_reg[2];
                    v_reg[3] *= s_reg[3];
                }
                float sq = 0.0f;
                sq = seismic_fma_rn(v_reg[0], v_reg[0], sq);
                sq = seismic_fma_rn(v_reg[1], v_reg[1], sq);
                sq = seismic_fma_rn(v_reg[2], v_reg[2], sq);
                sq = seismic_fma_rn(v_reg[3], v_reg[3], sq);
                const float total_sq = seismic_warp_sum_f32(sq);
                const float factor = fminf(1.0f, threshold / (sqrtf(total_sq) + eps)) * tau;
                v_reg[0] *= factor;
                v_reg[1] *= factor;
                v_reg[2] *= factor;
                v_reg[3] *= factor;
                activation::put4_aligned(result, c_base, v_reg);
            }
            continue;
        }

        if (is_v) {
            if (cache128) {
                float v_reg[4];
                float sq = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(k) * 32u;
                    if (c < dim) {
                        const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                        v_reg[k] = val;
                        sq = seismic_fma_rn(val, val, sq);
                    }
                }
                const float total_sq = seismic_warp_sum_f32(sq);
                const float inv = rsqrtf(total_sq / static_cast<float>(dim) + eps);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(k) * 32u;
                    if (c < dim)
                        result.put(c * out_s2, v_reg[k] * inv);
                }
            } else {
                float sq = 0.0f;
                for (u64 c = lane; c < dim; c += 32u) {
                    const float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    sq = seismic_fma_rn(val, val, sq);
                }
                const float total_sq = seismic_warp_sum_f32(sq);
                const float inv = rsqrtf(total_sq / static_cast<float>(dim) + eps);
                for (u64 c = lane; c < dim; c += 32u) {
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
            if (cache128) {
                float v_reg[4];
                float sq = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(k) * 32u;
                    if (c < dim) {
                        float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                        if (has_scale)
                            val *= s_reg[k];
                        v_reg[k] = val;
                        sq = seismic_fma_rn(val, val, sq);
                    }
                }
                const float total_sq = seismic_warp_sum_f32(sq);
                const float factor = fminf(1.0f, threshold / (sqrtf(total_sq) + eps)) * tau;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(k) * 32u;
                    if (c < dim)
                        result.put(c * out_s2, v_reg[k] * factor);
                }
            } else {
                float sq = 0.0f;
                for (u64 c = lane; c < dim; c += 32u) {
                    float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    if (has_scale)
                        val *= scale_ptr[scale_base + c * scale_s1];
                    sq = seismic_fma_rn(val, val, sq);
                }
                const float total_sq = seismic_warp_sum_f32(sq);
                const float factor = fminf(1.0f, threshold / (sqrtf(total_sq) + eps)) * tau;
                for (u64 c = lane; c < dim; c += 32u) {
                    float val = element::at<InElem>(in_ptr, in_base + c * in_s2);
                    if (has_scale)
                        val *= scale_ptr[scale_base + c * scale_s1];
                    result.put(c * out_s2, val * factor);
                }
            }
        }
    }
}
