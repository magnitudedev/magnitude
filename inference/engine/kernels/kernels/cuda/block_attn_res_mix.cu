// block_attn_res_mix: depth-wise softmax attention over S F32 residual sources
// `[S, M, H]` using Q F32 query vectors `[Q, H]`. One block (256 threads = 8 warps)
// per (row, q_tile) fuses up to 4 queries in one CTA and caches up to `s_cache`
// source rows in dynamic shared memory.
#include "lib/core/block_attn_res.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u64;

namespace {

template <int Q_CNT>
__device__ __forceinline__ void block_attn_res_mix_fast(
    const float *sources, const float *queries,
    const element::Out<element::F32> &result_base,
    const bar_mix::SmemLayout &smem,
    u64 row, u64 q_base, u64 S, u64 H,
    u64 src_s0, u64 src_row_off, u64 q_s0, u64 res_s0, u64 res_s1,
    float eps, float scale, bool norm_v) {
    float q_reg[Q_CNT][4][4];
    const int n_chunks = bar_mix::score_and_cache_fast<Q_CNT>(
        sources, queries, smem, q_reg, q_base, S, H,
        src_s0, src_row_off, q_s0, eps, scale, norm_v);

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < n_chunks) {
            const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
            float acc[Q_CNT][4];
            bar_mix::mix_chunk_fast<Q_CNT>(sources, smem, S, H, src_s0, src_row_off, off, acc);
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

    const bar_mix::SmemLayout smem = bar_mix::partition_smem(shared, S, H, Q, q_cnt, false);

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

    seismic_dependency_start();

    if (fast_vec) {
        switch (q_cnt) {
        case 1:
            block_attn_res_mix_fast<1>(sources, queries, SEISMIC_RESULT_0_OUT, smem,
                row, q_base, S, H, src_s0, src_row_off, q_s0, res_s0, res_s1, eps, scale, norm_v);
            return;
        case 2:
            block_attn_res_mix_fast<2>(sources, queries, SEISMIC_RESULT_0_OUT, smem,
                row, q_base, S, H, src_s0, src_row_off, q_s0, res_s0, res_s1, eps, scale, norm_v);
            return;
        case 3:
            block_attn_res_mix_fast<3>(sources, queries, SEISMIC_RESULT_0_OUT, smem,
                row, q_base, S, H, src_s0, src_row_off, q_s0, res_s0, res_s1, eps, scale, norm_v);
            return;
        default:
            block_attn_res_mix_fast<4>(sources, queries, SEISMIC_RESULT_0_OUT, smem,
                row, q_base, S, H, src_s0, src_row_off, q_s0, res_s0, res_s1, eps, scale, norm_v);
            return;
        }
    }

    bar_mix::score_general(sources, queries, smem, q_base, q_cnt, S, H,
        src_s0, src_row_off, SEISMIC_SOURCES_STRIDE_2, q_s0, SEISMIC_QUERIES_STRIDE_1,
        eps, scale, norm_v);

    for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u64 s = 0; s < S; ++s) {
            const float v = sources[s * src_s0 + src_row_off + i * SEISMIC_SOURCES_STRIDE_2];
            for (u64 qi = 0; qi < q_cnt; ++qi)
                acc[qi] = seismic_fma_rn(smem.coeff[qi * S + s], v, acc[qi]);
        }
        for (u64 qi = 0; qi < q_cnt; ++qi) {
            const auto res_q = SEISMIC_RESULT_0_OUT.offset((q_base + qi) * res_s0 + row * res_s1);
            res_q.put(i * SEISMIC_RESULT_0_STRIDE_2, acc[qi]);
        }
    }
}
