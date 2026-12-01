// block_attn_res_mix_norm: fused depth-wise softmax attention over S F32
// residual sources `[S, M, H]` (H <= 4096) followed by per-stream RMSNorm into
// `[Q, M, H] A`. Every path retains mixed F32 values on-chip in registers across
// the RMSNorm reduction, so S sources are never mixed twice.
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/block_attn_res.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;
using element::u8;

namespace {

template <class NormElem>
__device__ __forceinline__ void load_norm4(const u8 *norm_row, u64 off, float (&nv)[4]) {
    if ((reinterpret_cast<u64>(norm_row + off * NormElem::bytes) & (4u * NormElem::bytes - 1u)) == 0u) {
        element::span<NormElem, 4, true>(norm_row, off, nv);
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            nv[k] = element::at<NormElem>(norm_row, off + k);
    }
}

template <int Q_CNT, class NormElem>
__device__ __forceinline__ void block_attn_res_mix_norm_fast(
    const float *sources, const float *queries, const u8 *norm_base,
    const element::Out<activation::Act> &result_base,
    const bar_mix::SmemLayout &smem,
    u64 row, u64 q_base, u64 S, u64 H, u64 NG,
    u64 src_s0, u64 src_row_off, u64 q_s0, u64 norm_s0, u64 res_s0, u64 res_s1,
    float mix_eps, float scale, bool norm_v, float norm_eps) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;

    float q_reg[Q_CNT][4][4];
    const int n_chunks = bar_mix::score_and_cache_fast<Q_CNT>(
        sources, queries, smem, q_reg, q_base, S, H,
        src_s0, src_row_off, q_s0, mix_eps, scale, norm_v);

    // Reuse q_reg to hold mixed F32 values in registers across RMSNorm reduction.
    float sq_out[Q_CNT];
#pragma unroll
    for (int qi = 0; qi < Q_CNT; ++qi)
        sq_out[qi] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks) {
            const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
            float acc[Q_CNT][4];
            bar_mix::mix_chunk_fast<Q_CNT>(sources, smem, S, H, src_s0, src_row_off, off, acc);
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    q_reg[qi][c][k] = acc[qi][k];
                    sq_out[qi] = seismic_fma_rn(acc[qi][k], acc[qi][k], sq_out[qi]);
                }
            }
        }
    }
#pragma unroll
    for (int qi = 0; qi < Q_CNT; ++qi) {
        sq_out[qi] = seismic_warp_sum_f32(sq_out[qi]);
        if (lane == 0u)
            smem.out_sq_partials[static_cast<u64>(qi) * 8u + warp] = sq_out[qi];
    }
    __syncthreads();

    float inv_out[Q_CNT];
    const float inv_h = 1.0f / static_cast<float>(H);
#pragma unroll
    for (int qi = 0; qi < Q_CNT; ++qi) {
        float total_sq = 0.0f;
#pragma unroll
        for (unsigned w = 0u; w < 8u; ++w)
            total_sq += smem.out_sq_partials[static_cast<u64>(qi) * 8u + w];
        inv_out[qi] = rsqrtf(total_sq * inv_h + norm_eps);
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks) {
            const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
            float shared_nv[4];
            if (NG == 1u)
                load_norm4<NormElem>(norm_base, off, shared_nv);
#pragma unroll
            for (int qi = 0; qi < Q_CNT; ++qi) {
                const u64 q_idx = q_base + static_cast<u64>(qi);
                float nv[4];
                if (NG == 1u) {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        nv[k] = shared_nv[k];
                } else {
                    load_norm4<NormElem>(norm_base + q_idx * norm_s0 * NormElem::bytes, off, nv);
                }
                float out_v[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    out_v[k] = (q_reg[qi][c][k] * inv_out[qi]) * nv[k];
                const auto res_q = result_base.offset(q_idx * res_s0 + row * res_s1);
                activation::put4_aligned(res_q, off, out_v);
            }
        }
    }
}

} // namespace

extern "C" __global__ void block_attn_res_mix_norm(SEISMIC_KERNEL_PARAMS) {
    using NormElem = ELEMENT_OF(SEISMIC_NORM);
    extern __shared__ float shared[];
    const u64 row = blockIdx.x;
    const u64 Q = SEISMIC_DIM_Q;
    const u64 q_base = static_cast<u64>(blockIdx.y) * 4u;
    if (q_base >= Q)
        return;
    const u64 q_cnt = (Q - q_base) < 4u ? (Q - q_base) : 4u;

    const u64 S = SEISMIC_DIM_S;
    const u64 H = SEISMIC_DIM_H;
    const u64 NG = SEISMIC_DIM_NG;
    const float mix_eps = __uint_as_float((unsigned)SEISMIC_PARAM_MIX_EPSILON);
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE);
    const bool norm_v = SEISMIC_PARAM_NORMALIZE_VALUES != 0;
    const float norm_eps = __uint_as_float((unsigned)SEISMIC_PARAM_NORM_EPSILON);

    const bar_mix::SmemLayout smem = bar_mix::partition_smem(shared, S, H, Q, q_cnt, true);

    const float *sources = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES));
    const float *queries = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_QUERIES));
    const u8 *norm_base = SEISMIC_PTR(SEISMIC_BUFFER_NORM);
    const u64 src_s0 = SEISMIC_SOURCES_STRIDE_0;
    const u64 src_row_off = row * SEISMIC_SOURCES_STRIDE_1;
    const u64 q_s0 = SEISMIC_QUERIES_STRIDE_0;
    const u64 norm_s0 = SEISMIC_NORM_STRIDE_0;
    const u64 res_s0 = SEISMIC_RESULT_0_STRIDE_0;
    const u64 res_s1 = SEISMIC_RESULT_0_STRIDE_1;

    const bool fast_vec = (SEISMIC_SOURCES_STRIDE_2 == 1u)
        && (SEISMIC_QUERIES_STRIDE_1 == 1u)
        && (SEISMIC_NORM_STRIDE_1 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_2 == 1u)
        && ((H & 3u) == 0u)
        && ((src_s0 & 3u) == 0u)
        && ((SEISMIC_SOURCES_STRIDE_1 & 3u) == 0u)
        && ((q_s0 & 3u) == 0u)
        && ((res_s0 & 3u) == 0u)
        && ((res_s1 & 3u) == 0u);

    seismic_dependency_start();

    if (fast_vec) {
        switch (q_cnt) {
        case 1:
            block_attn_res_mix_norm_fast<1, NormElem>(sources, queries, norm_base, SEISMIC_RESULT_0_OUT,
                smem, row, q_base, S, H, NG, src_s0, src_row_off, q_s0, norm_s0, res_s0, res_s1,
                mix_eps, scale, norm_v, norm_eps);
            return;
        case 2:
            block_attn_res_mix_norm_fast<2, NormElem>(sources, queries, norm_base, SEISMIC_RESULT_0_OUT,
                smem, row, q_base, S, H, NG, src_s0, src_row_off, q_s0, norm_s0, res_s0, res_s1,
                mix_eps, scale, norm_v, norm_eps);
            return;
        case 3:
            block_attn_res_mix_norm_fast<3, NormElem>(sources, queries, norm_base, SEISMIC_RESULT_0_OUT,
                smem, row, q_base, S, H, NG, src_s0, src_row_off, q_s0, norm_s0, res_s0, res_s1,
                mix_eps, scale, norm_v, norm_eps);
            return;
        default:
            block_attn_res_mix_norm_fast<4, NormElem>(sources, queries, norm_base, SEISMIC_RESULT_0_OUT,
                smem, row, q_base, S, H, NG, src_s0, src_row_off, q_s0, norm_s0, res_s0, res_s1,
                mix_eps, scale, norm_v, norm_eps);
            return;
        }
    }

    // Unaligned H <= 4096 fallback: retain mixed values in registers (at most 16
    // elements per thread for 256 threads) so S sources are never mixed twice.
    bar_mix::score_general(sources, queries, smem, q_base, q_cnt, S, H,
        src_s0, src_row_off, SEISMIC_SOURCES_STRIDE_2, q_s0, SEISMIC_QUERIES_STRIDE_1,
        mix_eps, scale, norm_v);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    float mixed[4][16];
    float sq_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_elem = 0;
    for (int k = 0; k < 16; ++k) {
        const u64 i = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 256u;
        if (i >= H)
            break;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u64 s = 0; s < S; ++s) {
            const float v = sources[s * src_s0 + src_row_off + i * SEISMIC_SOURCES_STRIDE_2];
            for (u64 qi = 0; qi < q_cnt; ++qi)
                acc[qi] = seismic_fma_rn(smem.coeff[qi * S + s], v, acc[qi]);
        }
        for (u64 qi = 0; qi < q_cnt; ++qi) {
            mixed[qi][k] = acc[qi];
            sq_out[qi] = seismic_fma_rn(acc[qi], acc[qi], sq_out[qi]);
        }
        n_elem = k + 1;
    }
    for (u64 qi = 0; qi < q_cnt; ++qi) {
        sq_out[qi] = seismic_warp_sum_f32(sq_out[qi]);
        if (lane == 0u)
            smem.out_sq_partials[qi * 8u + warp] = sq_out[qi];
    }
    __syncthreads();

    float inv_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float inv_h = 1.0f / static_cast<float>(H);
    for (u64 qi = 0; qi < q_cnt; ++qi) {
        float total_sq = 0.0f;
        for (unsigned w = 0u; w < 8u; ++w)
            total_sq += smem.out_sq_partials[qi * 8u + w];
        inv_out[qi] = rsqrtf(total_sq * inv_h + norm_eps);
    }

    for (int k = 0; k < n_elem; ++k) {
        const u64 i = static_cast<u64>(threadIdx.x) + static_cast<u64>(k) * 256u;
        for (u64 qi = 0; qi < q_cnt; ++qi) {
            const u64 q_idx = q_base + qi;
            const u64 nr = (NG == 1u) ? 0u : q_idx;
            const float nv = element::at<NormElem>(norm_base, nr * norm_s0 + i * SEISMIC_NORM_STRIDE_1);
            const auto res_q = SEISMIC_RESULT_0_OUT.offset(q_idx * res_s0 + row * res_s1);
            res_q.put(i * SEISMIC_RESULT_0_STRIDE_2, (mixed[qi][k] * inv_out[qi]) * nv);
        }
    }
}
