// block_attn_res_mix: depth-wise softmax attention over S F32 residual sources
// `[S, M, H]` using Q F32 query vectors `[Q, H]`. One block (256 threads = 8 warps)
// per (row, q_tile) fuses up to 4 queries in one CTA (sharing `sources` reads and
// RMS norms across all queries in the tile) and caches up to `s_cache` source rows
// in 48 KB shared memory so small-S mixes execute in a single HBM pass.
#include "lib/core/activation.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;

namespace {

constexpr u64 MAX_SMEM_BYTES = 49152u;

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
__device__ __forceinline__ void block_attn_res_mix_fast(
    const float *sources, const float *queries,
    const element::Out<element::F32> &result_base,
    float *sq_partials, float *dot_partials, float *coeff, float *src_cache,
    u64 row, u64 q_base, u64 S, u64 H, u64 s_cache,
    u64 src_s0, u64 src_row_off, u64 q_s0, u64 res_s0, u64 res_s1,
    float eps, float scale, bool norm_v) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const u64 vecs = H >> 2;

    float q_reg[Q_CNT][4][4];
    int n_chunks = 0;
    // Static query weights: overlap loads with predecessor tail before PDL wait.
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

    seismic_dependency_start();

    for (u64 s = 0; s < S; ++s) {
        const float *src = sources + s * src_s0 + src_row_off;
        float *cache_row = (s < s_cache) ? (src_cache + s * H) : nullptr;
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
            sq_partials[s * 8u + warp] = sq;
#pragma unroll
        for (int qi = 0; qi < Q_CNT; ++qi) {
            dot[qi] = seismic_warp_sum_f32(dot[qi]);
            if (lane == 0u)
                dot_partials[(static_cast<u64>(qi) * S + s) * 8u + warp] = dot[qi];
        }
    }

    __syncthreads();
    compute_softmax_coeff_multi(sq_partials, dot_partials, coeff, S, H, Q_CNT, eps, scale, norm_v);
    __syncthreads();

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks) {
            const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
            float acc[Q_CNT][4];
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi)
                acc[qi][0] = acc[qi][1] = acc[qi][2] = acc[qi][3] = 0.0f;
            for (u64 s = 0; s < S; ++s) {
                float v[4];
                if (s < s_cache) {
                    const float4 cv = *reinterpret_cast<const float4 *>(src_cache + s * H + off);
                    v[0] = cv.x;
                    v[1] = cv.y;
                    v[2] = cv.z;
                    v[3] = cv.w;
                } else {
                    activation::load4_f32_aligned(sources + s * src_s0 + src_row_off + off, v);
                }
#pragma unroll
                for (int qi = 0; qi < Q_CNT; ++qi) {
                    const float w = coeff[static_cast<u64>(qi) * S + s];
                    acc[qi][0] = seismic_fma_rn(w, v[0], acc[qi][0]);
                    acc[qi][1] = seismic_fma_rn(w, v[1], acc[qi][1]);
                    acc[qi][2] = seismic_fma_rn(w, v[2], acc[qi][2]);
                    acc[qi][3] = seismic_fma_rn(w, v[3], acc[qi][3]);
                }
            }
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi) {
                const auto res_q = result_base.offset(
                    (q_base + static_cast<u64>(qi)) * res_s0 + row * res_s1);
                activation::put4_aligned(res_q, off, acc[qi]);
            }
        }
    }
}

} // namespace

extern "C" __global__ void block_attn_res_mix(SEISMIC_KERNEL_PARAMS) {
    extern __shared__ float shared[];
    const u64 row = blockIdx.x;
    const u64 Q = SEISMIC_DIM_Q;
    const u64 q_base = static_cast<u64>(blockIdx.y) * 4u;
    if (q_base >= Q)
        return;
    const u64 q_cnt = (Q - q_base) < 4u ? (Q - q_base) : 4u;

    const u64 S = SEISMIC_DIM_S;
    const u64 H = SEISMIC_DIM_H;
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE);
    const bool norm_v = SEISMIC_PARAM_NORMALIZE_VALUES != 0;

    // Match the launch's dynamic shared_bytes formula exactly.
    const u64 q_cap = Q < 4u ? Q : 4u;
    const u64 desired_bytes = S * (8u + q_cap * 9u) * 4u + 16u + S * H * 4u;
    const u64 total_shared_bytes = desired_bytes < MAX_SMEM_BYTES ? desired_bytes : MAX_SMEM_BYTES;

    // Shared layout:
    //   [S * 8]          sq_partials
    //   [q_cnt * S * 8]  dot_partials
    //   [q_cnt * S]      coeff
    //   (16-byte aligned) [s_cache * H] src_cache
    float *sq_partials = shared;
    float *dot_partials = sq_partials + S * 8u;
    float *coeff = dot_partials + q_cnt * S * 8u;
    const u64 meta_floats = ((S * (8u + q_cnt * 9u) + 3u) & ~3u);
    float *src_cache = shared + meta_floats;
    const u64 cache_bytes = total_shared_bytes > (meta_floats * 4u)
        ? (total_shared_bytes - meta_floats * 4u)
        : 0u;
    const u64 s_cache = (H > 0u) ? min(S, cache_bytes / (H * 4u)) : 0u;

    const float *sources = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES));
    const float *queries = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_QUERIES));
    const u64 src_s0 = SEISMIC_SOURCES_STRIDE_0;
    const u64 src_row_off = row * SEISMIC_SOURCES_STRIDE_1;
    const u64 q_s0 = SEISMIC_QUERIES_STRIDE_0;
    const u64 res_s0 = SEISMIC_RESULT_0_STRIDE_0;
    const u64 res_s1 = SEISMIC_RESULT_0_STRIDE_1;

    const bool fast_vec = (SEISMIC_SOURCES_STRIDE_2 == 1u)
        && (SEISMIC_QUERIES_STRIDE_1 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_2 == 1u)
        && ((H & 3u) == 0u)
        && (H <= 4096u)
        && ((src_s0 & 3u) == 0u)
        && ((SEISMIC_SOURCES_STRIDE_1 & 3u) == 0u)
        && ((q_s0 & 3u) == 0u)
        && ((res_s0 & 3u) == 0u)
        && ((res_s1 & 3u) == 0u);

    if (fast_vec) {
        switch (q_cnt) {
        case 1:
            block_attn_res_mix_fast<1>(sources, queries, SEISMIC_RESULT_0_OUT,
                sq_partials, dot_partials, coeff, src_cache,
                row, q_base, S, H, s_cache, src_s0, src_row_off, q_s0, res_s0, res_s1,
                eps, scale, norm_v);
            return;
        case 2:
            block_attn_res_mix_fast<2>(sources, queries, SEISMIC_RESULT_0_OUT,
                sq_partials, dot_partials, coeff, src_cache,
                row, q_base, S, H, s_cache, src_s0, src_row_off, q_s0, res_s0, res_s1,
                eps, scale, norm_v);
            return;
        case 3:
            block_attn_res_mix_fast<3>(sources, queries, SEISMIC_RESULT_0_OUT,
                sq_partials, dot_partials, coeff, src_cache,
                row, q_base, S, H, s_cache, src_s0, src_row_off, q_s0, res_s0, res_s1,
                eps, scale, norm_v);
            return;
        default:
            block_attn_res_mix_fast<4>(sources, queries, SEISMIC_RESULT_0_OUT,
                sq_partials, dot_partials, coeff, src_cache,
                row, q_base, S, H, s_cache, src_s0, src_row_off, q_s0, res_s0, res_s1,
                eps, scale, norm_v);
            return;
        }
    }

    seismic_dependency_start();
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    for (u64 s = 0; s < S; ++s) {
        const float *src = sources + s * src_s0 + src_row_off;
        float sq = 0.0f;
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float v = src[i * SEISMIC_SOURCES_STRIDE_2];
            sq = seismic_fma_rn(v, v, sq);
            for (u64 qi = 0; qi < q_cnt; ++qi) {
                const float qv = queries[(q_base + qi) * q_s0 + i * SEISMIC_QUERIES_STRIDE_1];
                dot[qi] = seismic_fma_rn(qv, v, dot[qi]);
            }
        }
        sq = seismic_warp_sum_f32(sq);
        if (lane == 0u)
            sq_partials[s * 8u + warp] = sq;
        for (u64 qi = 0; qi < q_cnt; ++qi) {
            dot[qi] = seismic_warp_sum_f32(dot[qi]);
            if (lane == 0u)
                dot_partials[(qi * S + s) * 8u + warp] = dot[qi];
        }
    }
    __syncthreads();
    compute_softmax_coeff_multi(sq_partials, dot_partials, coeff, S, H, q_cnt, eps, scale, norm_v);
    __syncthreads();

    for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u64 s = 0; s < S; ++s) {
            const float v = sources[s * src_s0 + src_row_off + i * SEISMIC_SOURCES_STRIDE_2];
            for (u64 qi = 0; qi < q_cnt; ++qi)
                acc[qi] = seismic_fma_rn(coeff[qi * S + s], v, acc[qi]);
        }
        for (u64 qi = 0; qi < q_cnt; ++qi) {
            const auto res_q = SEISMIC_RESULT_0_OUT.offset((q_base + qi) * res_s0 + row * res_s1);
            res_q.put(i * SEISMIC_RESULT_0_STRIDE_2, acc[qi]);
        }
    }
}
