// message_gate_mix_norm: fused cross-pass message gate + RMSNorm to A:
//   y[q, m, h]   = (1 - tanh(forget)) * dest[qd, m, h] + tanh(gain) * msg[q, m, h]
//   inv[q, m]    = rsqrt(mean_h(y[q, m, h]^2) + epsilon)
//   out[q, m, h] = A((y[q, m, h] * inv[q, m]) * norm[norm_row, h])
// Two CUDA launches:
//   - `message_gate_mix_norm` (K == 0): 1 block/row reading materialized gain/forget.
//   - `message_gate_mix_norm_fused` (K > 0): 512-thread CTA per `(q, 16 rows)` with
//     128-col H tiles, cp.async double-buffered weights, ldmatrix, and full m16n8k16
//     MMAs while keeping exact F32 `y` across the RMSNorm reduction (first 3 H tiles
//     in conflict-free SMEM, remaining <= 17 tiles in registers for 0 B spills).
#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include "lib/core/message_gate.cuh"
#include "lib/core/reduce.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using element::u16;
using element::u32;
using element::u64;
using element::u8;

extern "C" __global__ void message_gate_mix_norm(SEISMIC_KERNEL_PARAMS) {
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    __shared__ float partials[32];

    const u64 row = blockIdx.x;
    const u64 q = blockIdx.y;
    const u64 qd = (SEISMIC_DIM_QD == 1u) ? 0u : q;
    const u64 H = SEISMIC_DIM_H;
    const u64 NG = SEISMIC_DIM_NG;
    const u64 norm_row = (NG == 1u) ? 0u : q;
    const bool packed_gf = (SEISMIC_DIM_FH == 0u);
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
    const float *dest = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST))
        + qd * SEISMIC_DEST_STRIDE_0 + row * SEISMIC_DEST_STRIDE_1;
    const float *msg = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG))
        + q * SEISMIC_MSG_STRIDE_0 + row * SEISMIC_MSG_STRIDE_1;
    const float *gain = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_GAIN))
        + row * SEISMIC_GAIN_STRIDE_0
        + (packed_gf ? (q * 2u * H * SEISMIC_GAIN_STRIDE_1) : 0u);
    const float *forget = packed_gf
        ? (gain + H * SEISMIC_GAIN_STRIDE_1)
        : (reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_FORGET))
            + row * SEISMIC_FORGET_STRIDE_0);
    const u64 forget_stride_1 = packed_gf ? SEISMIC_GAIN_STRIDE_1 : SEISMIC_FORGET_STRIDE_1;
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM)
        + norm_row * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
    const auto result = SEISMIC_RESULT_0_OUT.offset(
        q * SEISMIC_RESULT_0_STRIDE_0 + row * SEISMIC_RESULT_0_STRIDE_1);

    // Static norm weights: warm L2 before waiting on predecessor.
    if (static_cast<u64>(threadIdx.x) < H)
        seismic_prefetch_l2(norm + static_cast<u64>(threadIdx.x) * SEISMIC_NORM_STRIDE_1 * Norm::bytes);
    seismic_dependency_start();

    const bool fast_vec = (SEISMIC_DEST_STRIDE_2 == 1u)
        && (SEISMIC_MSG_STRIDE_2 == 1u)
        && (SEISMIC_GAIN_STRIDE_1 == 1u)
        && (packed_gf || (SEISMIC_FORGET_STRIDE_1 == 1u && (SEISMIC_FORGET_STRIDE_0 & 3u) == 0u))
        && (SEISMIC_NORM_STRIDE_1 == 1u)
        && (SEISMIC_RESULT_0_STRIDE_2 == 1u)
        && ((SEISMIC_DEST_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_DEST_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_MSG_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_MSG_STRIDE_1 & 3u) == 0u)
        && ((SEISMIC_GAIN_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_RESULT_0_STRIDE_0 & 3u) == 0u)
        && ((SEISMIC_RESULT_0_STRIDE_1 & 3u) == 0u)
        && ((H & 3u) == 0u)
        && (H <= 4096u);

    if (fast_vec) {
        const u64 vecs = H >> 2;
        float y_reg[4][4];
        int n_chunks = 0;
        float sq = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const u64 v_idx = static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u;
            if (v_idx < vecs) {
                const u64 off = v_idx << 2;
                float d[4], m[4], g[4], f[4];
                activation::load4_f32_aligned(dest + off, d);
                activation::load4_f32_aligned(msg + off, m);
                activation::load4_f32_aligned(gain + off, g);
                activation::load4_f32_aligned(forget + off, f);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float y = message_gate::blend(d[k], m[k], g[k], f[k]);
                    y_reg[c][k] = y;
                    sq = seismic_fma_rn(y, y, sq);
                }
                n_chunks = c + 1;
            }
        }
        const float inv = rsqrtf(reduce::group_sum(sq, partials) / (float)H + eps);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_chunks) {
                const u64 off = (static_cast<u64>(threadIdx.x) + static_cast<u64>(c) * 256u) << 2;
                float nv[4], out_v[4];
                if ((reinterpret_cast<u64>(norm + off * Norm::bytes) & (4u * Norm::bytes - 1u)) == 0u) {
                    element::span<Norm, 4, true>(norm, off, nv);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        nv[k] = element::at<Norm>(norm, off + k);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    out_v[k] = (y_reg[c][k] * inv) * nv[k];
                activation::put4_aligned(result, off, out_v);
            }
        }
        return;
    }

    constexpr u64 CACHE = 32ull;
    const bool can_cache = H <= CACHE * 256ull;
    float cached[CACHE];
    float sq = 0.0f;

    if (can_cache) {
#pragma unroll
        for (u64 slot = 0; slot < CACHE; ++slot) {
            const u64 i = (u64)threadIdx.x + slot * 256ull;
            if (i < H) {
                const float d = dest[i * SEISMIC_DEST_STRIDE_2];
                const float m = msg[i * SEISMIC_MSG_STRIDE_2];
                const float g = gain[i * SEISMIC_GAIN_STRIDE_1];
                const float f = forget[i * forget_stride_1];
                const float y = message_gate::blend(d, m, g, f);
                cached[slot] = y;
                sq = seismic_fma_rn(y, y, sq);
            }
        }
        const float inv = rsqrtf(reduce::group_sum(sq, partials) / (float)H + eps);
#pragma unroll
        for (u64 slot = 0; slot < CACHE; ++slot) {
            const u64 i = (u64)threadIdx.x + slot * 256ull;
            if (i < H) {
                const float nv = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_1);
                result.put(i * SEISMIC_RESULT_0_STRIDE_2, (cached[slot] * inv) * nv);
            }
        }
    } else {
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float d = dest[i * SEISMIC_DEST_STRIDE_2];
            const float m = msg[i * SEISMIC_MSG_STRIDE_2];
            const float g = gain[i * SEISMIC_GAIN_STRIDE_1];
            const float f = forget[i * forget_stride_1];
            const float y = message_gate::blend(d, m, g, f);
            sq = seismic_fma_rn(y, y, sq);
        }
        const float inv = rsqrtf(reduce::group_sum(sq, partials) / (float)H + eps);
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            const float d = dest[i * SEISMIC_DEST_STRIDE_2];
            const float m = msg[i * SEISMIC_MSG_STRIDE_2];
            const float g = gain[i * SEISMIC_GAIN_STRIDE_1];
            const float f = forget[i * forget_stride_1];
            const float y = message_gate::blend(d, m, g, f);
            const float nv = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_1);
            result.put(i * SEISMIC_RESULT_0_STRIDE_2, (y * inv) * nv);
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) message_gate_mix_norm_fused(SEISMIC_KERNEL_PARAMS) {
    using LowElem = activation::Act;
    using WElem = ELEMENT_OF(SEISMIC_ELEMENT_W);
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    extern __shared__ u16 shared_u16[];
    // Layout inside 95232 B:
    //   row_partials[16 * 16] f32 (1024 B = 512 u16),
    //   a_sh[2][16 * 64] (4096 B = 2048 u16),
    //   wg_sh[2][128 * 64] (32768 B = 16384 u16),
    //   wf_sh[2][128 * 64] (32768 B = 16384 u16),
    //   y_smem[3 * 16 * 64] float2 (24576 B = 12288 u16).
    auto stage_a = [&](u32 s) -> u16 * { return shared_u16 + 512u + (s ? 1024u : 0u); };
    auto stage_wg = [&](u32 s) -> u16 * { return shared_u16 + 2560u + (s ? 8192u : 0u); };
    auto stage_wf = [&](u32 s) -> u16 * { return shared_u16 + 18944u + (s ? 8192u : 0u); };

    const u64 q = blockIdx.x;
    const u64 H = SEISMIC_DIM_H;
    const u64 K = SEISMIC_DIM_K;
    const bool packed_w = (SEISMIC_DIM_WF == 0u);
    const u64 wg_s0 = SEISMIC_W_GAIN_STRIDE_0;
    const u64 wf_s0 = packed_w ? SEISMIC_W_GAIN_STRIDE_0 : SEISMIC_W_FORGET_STRIDE_0;
    const u64 wg_s1 = SEISMIC_W_GAIN_STRIDE_1;
    const u64 wf_s1 = packed_w ? SEISMIC_W_GAIN_STRIDE_1 : SEISMIC_W_FORGET_STRIDE_1;
    const u64 wg_row0 = packed_w ? (q * 2u * H) : 0u;
    const u64 wf_row0 = packed_w ? (q * 2u * H + H) : 0u;

    const u8 *low_base = SEISMIC_PTR(SEISMIC_BUFFER_LOW);
    const u8 *wg_base = SEISMIC_PTR(SEISMIC_BUFFER_W_GAIN);
    const u8 *wf_base = packed_w ? wg_base : SEISMIC_PTR(SEISMIC_BUFFER_W_FORGET);

    constexpr u32 MAX_H_TILES = 20u; // covers H <= 2560 (Inkling 2 H = 2304 -> 18 tiles).
    constexpr u32 SMEM_H_TILES = 3u;
    constexpr u32 REG_H_TILES = MAX_H_TILES - SMEM_H_TILES;
    const u64 h_tiles_64 = (H + 127u) / 128u;
    const bool can_mma = element::Same<LowElem, WElem>::value
        && message_gate::Mma16<WElem>::supported
        && (SEISMIC_LOW_STRIDE_1 == 1u)
        && (wg_s1 == 1u)
        && (wf_s1 == 1u)
        && ((K & 15u) == 0u)
        && ((SEISMIC_LOW_STRIDE_0 & 7u) == 0u)
        && ((wg_s0 & 7u) == 0u)
        && ((wf_s0 & 7u) == 0u)
        && ((reinterpret_cast<u64>(low_base) & 15u) == 0u)
        && ((reinterpret_cast<u64>(wg_base) & 15u) == 0u)
        && ((reinterpret_cast<u64>(wf_base) & 15u) == 0u)
        && (h_tiles_64 <= static_cast<u64>(MAX_H_TILES));

    const u8 *__restrict__ low = low_base + q * K * SEISMIC_LOW_STRIDE_1 * LowElem::bytes;
    const u8 *__restrict__ w_gain = wg_base + wg_row0 * wg_s0 * WElem::bytes;
    const u8 *__restrict__ w_forget = wf_base + wf_row0 * wf_s0 * WElem::bytes;

    // Warm static norm weights and stage the first weight tile before waiting on predecessor.
    {
        const u64 norm_row = (SEISMIC_DIM_NG == 1u) ? 0u : q;
        const u8 *norm_p = SEISMIC_PTR(SEISMIC_BUFFER_NORM) + norm_row * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
        for (u64 i = threadIdx.x; i < H; i += blockDim.x)
            seismic_prefetch_l2(norm_p + i * SEISMIC_NORM_STRIDE_1 * Norm::bytes);
    }
    if (can_mma) {
        message_gate::cp_async_swizzled_k64<WElem>(stage_wg(0u), w_gain, 0u, H, 0u, wg_s0, 0u, K, 128u);
        message_gate::cp_async_swizzled_k64<WElem>(stage_wf(0u), w_forget, 0u, H, 0u, wf_s0, 0u, K, 128u);
        seismic_cp_async_commit();
    }
    seismic_dependency_wait();
    seismic_dependents_launch();

    if (!can_mma) {
        // General CUDA-core fallback (F32 weights, odd K, unaligned strides, or H > 2560).
        // One row per CTA iteration so all 512 threads cooperate on the RMS reduction.
        const u64 qd = (SEISMIC_DIM_QD == 1u) ? 0u : q;
        const u64 M = SEISMIC_DIM_M;
        const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
        const float *dest_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST))
            + qd * SEISMIC_DEST_STRIDE_0;
        const float *msg_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG))
            + q * SEISMIC_MSG_STRIDE_0;
        const u64 norm_row = (SEISMIC_DIM_NG == 1u) ? 0u : q;
        const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM) + norm_row * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
        const auto res_q = SEISMIC_RESULT_0_OUT.offset(q * SEISMIC_RESULT_0_STRIDE_0);
        float *row_partials = reinterpret_cast<float *>(shared_u16);
        for (u64 row = blockIdx.y; row < M; row += gridDim.y) {
            const float *dr = dest_q + row * SEISMIC_DEST_STRIDE_1;
            const float *mr = msg_q + row * SEISMIC_MSG_STRIDE_1;
            const u64 l_base = row * SEISMIC_LOW_STRIDE_0;
            const auto res_row = res_q.offset(row * SEISMIC_RESULT_0_STRIDE_1);
            float sq = 0.0f;
            for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
                float gv = 0.0f;
                float fv = 0.0f;
                const u64 wg_base_off = i * wg_s0;
                const u64 wf_base_off = i * wf_s0;
                for (u64 k = 0u; k < K; ++k) {
                    const float lv = element::at<LowElem>(low, l_base + k * SEISMIC_LOW_STRIDE_1);
                    gv = seismic_fma_rn(lv, element::at<WElem>(w_gain, wg_base_off + k * wg_s1), gv);
                    fv = seismic_fma_rn(lv, element::at<WElem>(w_forget, wf_base_off + k * wf_s1), fv);
                }
                const float d = dr[i * SEISMIC_DEST_STRIDE_2];
                const float m = mr[i * SEISMIC_MSG_STRIDE_2];
                const float y = message_gate::blend(d, m, gv, fv);
                sq = seismic_fma_rn(y, y, sq);
            }
            const float inv = rsqrtf(reduce::group_sum(sq, row_partials) / static_cast<float>(H) + eps);
            for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
                float gv = 0.0f;
                float fv = 0.0f;
                const u64 wg_base_off = i * wg_s0;
                const u64 wf_base_off = i * wf_s0;
                for (u64 k = 0u; k < K; ++k) {
                    const float lv = element::at<LowElem>(low, l_base + k * SEISMIC_LOW_STRIDE_1);
                    gv = seismic_fma_rn(lv, element::at<WElem>(w_gain, wg_base_off + k * wg_s1), gv);
                    fv = seismic_fma_rn(lv, element::at<WElem>(w_forget, wf_base_off + k * wf_s1), fv);
                }
                const float d = dr[i * SEISMIC_DEST_STRIDE_2];
                const float m = mr[i * SEISMIC_MSG_STRIDE_2];
                const float y = message_gate::blend(d, m, gv, fv);
                const float nv = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_1);
                res_row.put(i * SEISMIC_RESULT_0_STRIDE_2, (y * inv) * nv);
            }
        }
        return;
    }

    const u32 H32 = static_cast<u32>(H);
    const u32 h_tiles = static_cast<u32>(h_tiles_64);
    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2;
    const u32 t = lane & 3u;
    const u32 col_pair_base = (warp << 2) | t;
    const u64 k_tiles = ((K - 1u) >> 6) + 1u;
    const bool single_k = (k_tiles == 1u);

    auto y_smem_idx = [&](u32 ht_idx, u32 row16, u32 cp) -> u32 {
        return (((ht_idx << 4) | row16) << 6) | (cp ^ ((row16 & 7u) << 2));
    };

    const u64 m_tiles = (SEISMIC_DIM_M + 15u) / 16u;
    for (u64 my = blockIdx.y; my < m_tiles; my += gridDim.y) {
        const u64 row0 = my * 16u;

#define MG_SET_R(N) \
    case N: \
        y_reg[N][0] = v00; \
        y_reg[N][1] = v01; \
        y_reg[N][2] = v10; \
        y_reg[N][3] = v11; \
        break;
#define MG_GET_R(N) \
    case N: \
        v00 = y_reg[N][0]; \
        v01 = y_reg[N][1]; \
        v10 = y_reg[N][2]; \
        v11 = y_reg[N][3]; \
        break;
#define MG_EACH_17(M) \
    M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15) M(16)

        float y_reg[REG_H_TILES][4];
        float sq0 = 0.0f;
        float sq1 = 0.0f;

        auto store_y = [&](u32 idx, float v00, float v01, float v10, float v11) {
            if (idx < SMEM_H_TILES) {
                float2 *ys = reinterpret_cast<float2 *>(shared_u16 + 35328u);
                ys[y_smem_idx(idx, g, col_pair_base)] = make_float2(v00, v01);
                ys[y_smem_idx(idx, g + 8u, col_pair_base)] = make_float2(v10, v11);
            } else {
                switch (static_cast<int>(idx - SMEM_H_TILES)) {
                MG_EACH_17(MG_SET_R)
                }
            }
        };
        auto load_y = [&](u32 idx, float &v00, float &v01, float &v10, float &v11) {
            if (idx < SMEM_H_TILES) {
                const float2 *ys = reinterpret_cast<const float2 *>(shared_u16 + 35328u);
                const float2 a = ys[y_smem_idx(idx, g, col_pair_base)];
                const float2 b = ys[y_smem_idx(idx, g + 8u, col_pair_base)];
                v00 = a.x;
                v01 = a.y;
                v10 = b.x;
                v11 = b.y;
            } else {
                switch (static_cast<int>(idx - SMEM_H_TILES)) {
                MG_EACH_17(MG_GET_R)
                }
            }
        };

        message_gate::cp_async_swizzled_k64<LowElem>(
            stage_a(0u), low, row0, SEISMIC_DIM_M, 0u, SEISMIC_LOW_STRIDE_0, 0u, K, 16u);
        if (my > blockIdx.y) {
            message_gate::cp_async_swizzled_k64<WElem>(
                stage_wg(0u), w_gain, 0u, H, 0u, wg_s0, 0u, K, 128u);
            message_gate::cp_async_swizzled_k64<WElem>(
                stage_wf(0u), w_forget, 0u, H, 0u, wf_s0, 0u, K, 128u);
        }
        seismic_cp_async_commit();

        const u64 total_steps = static_cast<u64>(h_tiles) * k_tiles;
        u32 ht = 0u;
        u64 kt = 0u;
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (u64 step = 0u; step < total_steps; ++step) {
            const u32 st = static_cast<u32>(step & 1u);
            seismic_cp_async_wait<0>();
            __syncthreads();

            if (step + 1u < total_steps) {
                const u32 nxt = st ^ 1u;
                u32 nht = ht;
                u64 nkt = kt + 1u;
                if (nkt == k_tiles) {
                    nkt = 0u;
                    ++nht;
                }
                const u64 nh_base = static_cast<u64>(nht) * 128u;
                const u64 nk0 = nkt * 64u;
                if (!single_k) {
                    message_gate::cp_async_swizzled_k64<LowElem>(
                        stage_a(nxt), low, row0, SEISMIC_DIM_M, 0u, SEISMIC_LOW_STRIDE_0, nk0, K, 16u);
                }
                message_gate::cp_async_swizzled_k64<WElem>(
                    stage_wg(nxt), w_gain, nh_base, H, 0u, wg_s0, nk0, K, 128u);
                message_gate::cp_async_swizzled_k64<WElem>(
                    stage_wf(nxt), w_forget, nh_base, H, 0u, wf_s0, nk0, K, 128u);
                seismic_cp_async_commit();
            }

            if (kt == 0u) {
                acc_g[0] = acc_g[1] = acc_g[2] = acc_g[3] = 0.0f;
                acc_f[0] = acc_f[1] = acc_f[2] = acc_f[3] = 0.0f;
            }
            const u32 k_rem = static_cast<u32>(min(static_cast<u64>(64u), K - kt * 64u));
            const u16 *a_ptr = stage_a(single_k ? 0u : st);
            const u16 *wg_ptr = stage_wg(st);
            const u16 *wf_ptr = stage_wf(st);
            for (u32 k_off = 0u; k_off < k_rem; k_off += 16u) {
                u32 a[4], b4[4];
                message_gate::ldmatrix_a_k16(a_ptr, 0u, k_off, lane, a);
                message_gate::ldmatrix_b_pair_k16(wg_ptr, wf_ptr, warp * 8u, k_off, lane, b4);
                const u32 bg[2] = {b4[0], b4[1]};
                const u32 bf[2] = {b4[2], b4[3]};
                message_gate::Mma16<WElem>::mma(acc_g, a, bg);
                message_gate::Mma16<WElem>::mma(acc_f, a, bf);
            }

            ++kt;
            if (kt == k_tiles) {
                const u32 col = ht * 128u + (col_pair_base << 1);
                if (col < H32) {
                    const u64 qd = (SEISMIC_DIM_QD == 1u) ? 0u : q;
                    const float *__restrict__ dest_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST))
                        + qd * SEISMIC_DEST_STRIDE_0;
                    const float *__restrict__ msg_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG))
                        + q * SEISMIC_MSG_STRIDE_0;
                    const bool fast_dm = (SEISMIC_DEST_STRIDE_2 == 1u)
                        && (SEISMIC_MSG_STRIDE_2 == 1u)
                        && ((SEISMIC_DEST_STRIDE_1 & 1u) == 0u)
                        && ((SEISMIC_MSG_STRIDE_1 & 1u) == 0u)
                        && ((reinterpret_cast<u64>(dest_q) & 7u) == 0u)
                        && ((reinterpret_cast<u64>(msg_q) & 7u) == 0u);
                    const u64 r0 = row0 + static_cast<u64>(g);
                    float y00 = 0.0f;
                    float y01 = 0.0f;
                    float y10 = 0.0f;
                    float y11 = 0.0f;
#pragma unroll 1
                    for (int half = 0; half < 2; ++half) {
                        const u64 row = r0 + (half ? 8ull : 0ull);
                        if (row < SEISMIC_DIM_M) {
                            const float *dr = dest_q + row * SEISMIC_DEST_STRIDE_1;
                            const float *mr = msg_q + row * SEISMIC_MSG_STRIDE_1;
                            const float g0 = half ? acc_g[2] : acc_g[0];
                            const float g1 = half ? acc_g[3] : acc_g[1];
                            const float f0 = half ? acc_f[2] : acc_f[0];
                            const float f1 = half ? acc_f[3] : acc_f[1];
                            float d0, d1 = 0.0f, m0, m1 = 0.0f;
                            if (fast_dm && col + 1u < H32) {
                                const float2 d2 = *reinterpret_cast<const float2 *>(dr + col);
                                const float2 m2 = *reinterpret_cast<const float2 *>(mr + col);
                                d0 = d2.x;
                                d1 = d2.y;
                                m0 = m2.x;
                                m1 = m2.y;
                            } else {
                                d0 = dr[static_cast<u64>(col) * SEISMIC_DEST_STRIDE_2];
                                m0 = mr[static_cast<u64>(col) * SEISMIC_MSG_STRIDE_2];
                                if (col + 1u < H32) {
                                    d1 = dr[static_cast<u64>(col + 1u) * SEISMIC_DEST_STRIDE_2];
                                    m1 = mr[static_cast<u64>(col + 1u) * SEISMIC_MSG_STRIDE_2];
                                }
                            }
                            const float y0 = message_gate::blend(d0, m0, g0, f0);
                            const float y1 = (col + 1u < H32) ? message_gate::blend(d1, m1, g1, f1) : 0.0f;
                            if (half == 0) {
                                y00 = y0;
                                y01 = y1;
                                sq0 = seismic_fma_rn(y0, y0, sq0);
                                if (col + 1u < H32)
                                    sq0 = seismic_fma_rn(y1, y1, sq0);
                            } else {
                                y10 = y0;
                                y11 = y1;
                                sq1 = seismic_fma_rn(y0, y0, sq1);
                                if (col + 1u < H32)
                                    sq1 = seismic_fma_rn(y1, y1, sq1);
                            }
                        }
                    }
                    store_y(ht, y00, y01, y10, y11);
                }
                kt = 0u;
                ++ht;
            }
        }

        // Sum `sq0` (row `g`) and `sq1` (row `g + 8`) across the 4 lanes per row, then 16 warps.
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
        float *row_partials = reinterpret_cast<float *>(shared_u16);
        if (t == 0u) {
            row_partials[g * 16u + warp] = sq0;
            row_partials[(g + 8u) * 16u + warp] = sq1;
        }
        __syncthreads();

        float row_sq0 = 0.0f;
        float row_sq1 = 0.0f;
#pragma unroll
        for (u32 w = 0u; w < 16u; ++w) {
            row_sq0 += row_partials[g * 16u + w];
            row_sq1 += row_partials[(g + 8u) * 16u + w];
        }
        const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);
        const float inv0 = rsqrtf(row_sq0 / static_cast<float>(H32) + eps);
        const float inv1 = rsqrtf(row_sq1 / static_cast<float>(H32) + eps);

        const u64 r0 = row0 + static_cast<u64>(g);
        const bool active_r0 = r0 < SEISMIC_DIM_M;
        const bool active_r1 = (r0 + 8u) < SEISMIC_DIM_M;
        if (active_r0 || active_r1) {
            const u64 norm_row = (SEISMIC_DIM_NG == 1u) ? 0u : q;
            const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM) + norm_row * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
            const auto res_q = SEISMIC_RESULT_0_OUT.offset(q * SEISMIC_RESULT_0_STRIDE_0);
            const bool fast_res = (SEISMIC_RESULT_0_STRIDE_2 == 1u)
                && ((SEISMIC_RESULT_0_STRIDE_1 & 1u) == 0u)
                && ((reinterpret_cast<u64>(res_q.stored()) & (2u * LowElem::bytes - 1u)) == 0u);
            const auto res_r0 = res_q.offset(active_r0 ? (r0 * SEISMIC_RESULT_0_STRIDE_1) : 0ull);
            const auto res_r1 = res_q.offset(active_r1 ? ((r0 + 8u) * SEISMIC_RESULT_0_STRIDE_1) : 0ull);
            for (u32 hti = 0u; hti < h_tiles; ++hti) {
                const u32 col = hti * 128u + (col_pair_base << 1);
                if (col >= H32)
                    break;
                float y00, y01, y10, y11;
                load_y(hti, y00, y01, y10, y11);
                if (col + 1u < H32) {
                    float nv[2];
                    if (SEISMIC_NORM_STRIDE_1 == 1u) {
                        if ((reinterpret_cast<u64>(norm + col * Norm::bytes) & (2u * Norm::bytes - 1u)) == 0u) {
                            element::span<Norm, 2, true>(norm, col, nv);
                        } else {
                            nv[0] = element::at<Norm>(norm, col);
                            nv[1] = element::at<Norm>(norm, col + 1u);
                        }
                    } else {
                        nv[0] = element::at<Norm>(norm, static_cast<u64>(col) * SEISMIC_NORM_STRIDE_1);
                        nv[1] = element::at<Norm>(norm, static_cast<u64>(col + 1u) * SEISMIC_NORM_STRIDE_1);
                    }
                    if (active_r0) {
                        const float o0 = (y00 * inv0) * nv[0];
                        const float o1 = (y01 * inv0) * nv[1];
                        if (fast_res) {
                            res_r0.put2(col, o0, o1);
                        } else {
                            res_r0.put(static_cast<u64>(col) * SEISMIC_RESULT_0_STRIDE_2, o0);
                            res_r0.put(static_cast<u64>(col + 1u) * SEISMIC_RESULT_0_STRIDE_2, o1);
                        }
                    }
                    if (active_r1) {
                        const float o0 = (y10 * inv1) * nv[0];
                        const float o1 = (y11 * inv1) * nv[1];
                        if (fast_res) {
                            res_r1.put2(col, o0, o1);
                        } else {
                            res_r1.put(static_cast<u64>(col) * SEISMIC_RESULT_0_STRIDE_2, o0);
                            res_r1.put(static_cast<u64>(col + 1u) * SEISMIC_RESULT_0_STRIDE_2, o1);
                        }
                    }
                } else {
                    const float nv0 = element::at<Norm>(norm, static_cast<u64>(col) * SEISMIC_NORM_STRIDE_1);
                    if (active_r0)
                        res_r0.put(static_cast<u64>(col) * SEISMIC_RESULT_0_STRIDE_2, (y00 * inv0) * nv0);
                    if (active_r1)
                        res_r1.put(static_cast<u64>(col) * SEISMIC_RESULT_0_STRIDE_2, (y10 * inv1) * nv0);
                }
            }
        }
#undef MG_EACH_17
#undef MG_GET_R
#undef MG_SET_R
        if (my + gridDim.y < m_tiles)
            __syncthreads();
    }
}
