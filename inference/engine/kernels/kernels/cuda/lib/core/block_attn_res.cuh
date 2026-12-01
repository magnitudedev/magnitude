// Shared CUDA helpers for `block_attn_res_mix` and `block_attn_res_mix_norm`.
// Keeps softmax coefficient reduction, dynamic shared-memory layout, and
// source-row scoring/mixing in one place across both kernels.
#pragma once

#include "activation.cuh"
#include "reduce.cuh"

namespace bar_mix {

using element::u64;

constexpr u64 MAX_SMEM_BYTES = SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP;

struct SmemLayout {
    float *sq_partials;
    float *dot_partials;
    float *coeff;
    float *out_sq_partials;
    float *src_cache;
    u64 s_cache;
};

__device__ __forceinline__ SmemLayout partition_smem(
    float *shared, u64 S, u64 H, u64 Q, u64 q_cnt, bool with_out_sq) {
    const u64 q_cap = Q < 4u ? Q : 4u;
    const u64 out_sq_cap_bytes = with_out_sq ? (q_cap * 8u * 4u) : 0u;
    const u64 desired_bytes = S * (8u + q_cap * 9u) * 4u + out_sq_cap_bytes + 16u + S * H * 4u;
    const u64 total_shared_bytes = desired_bytes < MAX_SMEM_BYTES ? desired_bytes : MAX_SMEM_BYTES;

    SmemLayout l;
    l.sq_partials = shared;
    l.dot_partials = l.sq_partials + S * 8u;
    l.coeff = l.dot_partials + q_cnt * S * 8u;
    l.out_sq_partials = with_out_sq ? (l.coeff + q_cnt * S) : nullptr;
    const u64 out_sq_floats = with_out_sq ? (q_cnt * 8u) : 0u;
    const u64 meta_floats = ((S * (8u + q_cnt * 9u) + out_sq_floats + 3u) & ~3u);
    l.src_cache = shared + meta_floats;
    const u64 cache_bytes = total_shared_bytes > (meta_floats * 4u)
        ? (total_shared_bytes - meta_floats * 4u)
        : 0u;
    l.s_cache = (H > 0u) ? min(S, cache_bytes / (H * 4u)) : 0u;
    return l;
}

__device__ __forceinline__ void compute_softmax_coeff_multi(
    const float *sq_partials, const float *dot_partials, float *coeff,
    u64 S, u64 H, u64 q_cnt, float eps, float scale, bool norm_v) {
    const unsigned warp = threadIdx.x >> 5;
    if (warp >= q_cnt)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const float inv_h = 1.0f / static_cast<float>(H);
    const u64 q_off = static_cast<u64>(warp) * S;

    if (S <= 32u) {
        const bool active = lane < S;
        float r = 0.0f;
        float l = -__int_as_float(0x7f800000);
        if (active) {
            float total_sq = 0.0f;
            float total_dot = 0.0f;
#pragma unroll
            for (unsigned w = 0; w < 8u; ++w) {
                total_sq += sq_partials[lane * 8u + w];
                total_dot += dot_partials[(q_off + lane) * 8u + w];
            }
            r = rsqrtf(total_sq * inv_h + eps);
            l = total_dot * r * scale;
        }
        const float maximum = seismic_warp_max_f32(l);
        const float e = active ? expf(l - maximum) : 0.0f;
        const float total = seismic_warp_sum_f32(e);
        if (active) {
            const float w = e / total;
            coeff[q_off + lane] = norm_v ? w * r : w;
        }
        return;
    }

    // 32 < S <= 64: each lane handles s0 = lane and s1 = lane + 32.
    float sq0 = 0.0f, dot0 = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 8u; ++w) {
        sq0 += sq_partials[lane * 8u + w];
        dot0 += dot_partials[(q_off + lane) * 8u + w];
    }
    const float r0 = rsqrtf(sq0 * inv_h + eps);
    const float l0 = dot0 * r0 * scale;

    const unsigned s1 = lane + 32u;
    const bool active1 = s1 < S;
    float r1 = 0.0f;
    float l1 = -__int_as_float(0x7f800000);
    if (active1) {
        float sq1 = 0.0f, dot1 = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < 8u; ++w) {
            sq1 += sq_partials[s1 * 8u + w];
            dot1 += dot_partials[(q_off + s1) * 8u + w];
        }
        r1 = rsqrtf(sq1 * inv_h + eps);
        l1 = dot1 * r1 * scale;
    }

    const float maximum = seismic_warp_max_f32(fmaxf(l0, l1));
    const float e0 = expf(l0 - maximum);
    const float e1 = active1 ? expf(l1 - maximum) : 0.0f;
    const float inv_total = 1.0f / seismic_warp_sum_f32(e0 + e1);
    const float w0 = e0 * inv_total;
    coeff[q_off + lane] = norm_v ? w0 * r0 : w0;
    if (active1) {
        const float w1 = e1 * inv_total;
        coeff[q_off + s1] = norm_v ? w1 * r1 : w1;
    }
}

template <int Q_CNT>
__device__ __forceinline__ int score_and_cache_fast(
    const float *sources, const float *queries, const SmemLayout &smem,
    float (&q_reg)[Q_CNT][4][4], u64 q_base, u64 S, u64 H,
    u64 src_s0, u64 src_row_off, u64 q_s0, float eps, float scale, bool norm_v) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const u64 vecs = H >> 2;

    int n_chunks = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
        if (v_idx < vecs) {
            const u64 off = v_idx << 2;
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi) {
                activation::load4_f32_aligned(
                    queries + (q_base + static_cast<u64>(qi)) * q_s0 + off,
                    q_reg[qi][c]);
            }
            n_chunks = c + 1;
        }
    }

    for (u64 s = 0; s < S; ++s) {
        const float *src = sources + s * src_s0 + src_row_off;
        float *cache_row = (s < smem.s_cache) ? (smem.src_cache + s * H) : nullptr;
        float sq = 0.0f;
        float dot[Q_CNT];
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi)
            dot[qi] = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
                float v[4];
                activation::load4_f32_aligned(src + off, v);
                if (cache_row) {
                    *reinterpret_cast<float4 *>(cache_row + off) = make_float4(v[0], v[1], v[2], v[3]);
                }
                sq = seismic_fma_rn(v[0], v[0], sq);
                sq = seismic_fma_rn(v[1], v[1], sq);
                sq = seismic_fma_rn(v[2], v[2], sq);
                sq = seismic_fma_rn(v[3], v[3], sq);
#pragma unroll
                for (int qi = 0; qi < Q_CNT; ++qi) {
                    dot[qi] = seismic_fma_rn(q_reg[qi][c][0], v[0], dot[qi]);
                    dot[qi] = seismic_fma_rn(q_reg[qi][c][1], v[1], dot[qi]);
                    dot[qi] = seismic_fma_rn(q_reg[qi][c][2], v[2], dot[qi]);
                    dot[qi] = seismic_fma_rn(q_reg[qi][c][3], v[3], dot[qi]);
                }
            }
        }
        sq = seismic_warp_sum_f32(sq);
        if (lane == 0u)
            smem.sq_partials[s * 8u + warp] = sq;
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi) {
            dot[qi] = seismic_warp_sum_f32(dot[qi]);
            if (lane == 0u)
                smem.dot_partials[(static_cast<u64>(qi) * S + s) * 8u + warp] = dot[qi];
        }
    }

    __syncthreads();
    compute_softmax_coeff_multi(smem.sq_partials, smem.dot_partials, smem.coeff, S, H, Q_CNT, eps, scale, norm_v);
    __syncthreads();
    return n_chunks;
}

template <int Q_CNT>
__device__ __forceinline__ void mix_chunk_fast(
    const float *sources, const SmemLayout &smem, u64 S, u64 H,
    u64 src_s0, u64 src_row_off, u64 off, float (&acc)[Q_CNT][4]) {
#pragma unroll
    for (int qi = 0; qi < Q_CNT; ++qi)
        acc[qi][0] = acc[qi][1] = acc[qi][2] = acc[qi][3] = 0.0f;
    for (u64 s = 0; s < S; ++s) {
        float v[4];
        if (s < smem.s_cache) {
            const float4 cv = *reinterpret_cast<const float4 *>(smem.src_cache + s * H + off);
            v[0] = cv.x;
            v[1] = cv.y;
            v[2] = cv.z;
            v[3] = cv.w;
        } else {
            activation::load4_f32_aligned(sources + s * src_s0 + src_row_off + off, v);
        }
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi) {
            const float w = smem.coeff[static_cast<u64>(qi) * S + s];
            acc[qi][0] = seismic_fma_rn(w, v[0], acc[qi][0]);
            acc[qi][1] = seismic_fma_rn(w, v[1], acc[qi][1]);
            acc[qi][2] = seismic_fma_rn(w, v[2], acc[qi][2]);
            acc[qi][3] = seismic_fma_rn(w, v[3], acc[qi][3]);
        }
    }
}

__device__ __forceinline__ void score_general(
    const float *sources, const float *queries, const SmemLayout &smem,
    u64 q_base, u64 q_cnt, u64 S, u64 H,
    u64 src_s0, u64 src_row_off, u64 src_s2, u64 q_s0, u64 q_s1,
    float eps, float scale, bool norm_v) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    for (u64 s = 0; s < S; ++s) {
        const float *src = sources + s * src_s0 + src_row_off;
        float sq = 0.0f;
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = src[i * src_s2];
            sq = seismic_fma_rn(v, v, sq);
            for (u64 qi = 0; qi < q_cnt; ++qi) {
                const float qv = queries[(q_base + qi) * q_s0 + i * q_s1];
                dot[qi] = seismic_fma_rn(qv, v, dot[qi]);
            }
        }
        sq = seismic_warp_sum_f32(sq);
        if (lane == 0u)
            smem.sq_partials[s * 8u + warp] = sq;
        for (u64 qi = 0; qi < q_cnt; ++qi) {
            dot[qi] = seismic_warp_sum_f32(dot[qi]);
            if (lane == 0u)
                smem.dot_partials[(qi * S + s) * 8u + warp] = dot[qi];
        }
    }
    __syncthreads();
    compute_softmax_coeff_multi(smem.sq_partials, smem.dot_partials, smem.coeff, S, H, q_cnt, eps, scale, norm_v);
    __syncthreads();
}

} // namespace bar_mix
