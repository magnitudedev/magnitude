// message_gate_mix_norm: fused cross-pass message gate + RMSNorm to A:
//   y[q, m, h]   = (1 - tanh(forget)) * dest[qd, m, h] + tanh(gain) * msg[q, m, h]
//   inv[q, m]    = rsqrt(mean_h(y[q, m, h]^2) + epsilon)
//   out[q, m, h] = A((y[q, m, h] * inv[q, m]) * norm[norm_row, h])
// Two CUDA launches:
//   - `message_gate_mix_norm` (K == 0): 1 block/row reading materialized gain/forget.
//   - `message_gate_mix_norm_fused` (K > 0): 1 block per `(q, 8 rows)` computing
//     `gain`/`forget` in Tensor Cores while keeping F32 `y` in registers across
//     the RMSNorm reduction so each gain/forget scalar is computed once.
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

extern "C" __global__ void message_gate_mix_norm_fused(SEISMIC_KERNEL_PARAMS) {
    using LowElem = activation::Act;
    using WElem = ELEMENT_OF(SEISMIC_ELEMENT_W);
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    extern __shared__ u16 shared_u16[];
    // Layout inside 20480 B:
    //   partials[8 * 8] f32 (256 B = 128 u16), a_sh[8 * 64] (1024 B = 512 u16),
    //   wg_sh[64 * 64] (8192 B), wf_sh[64 * 64] (8192 B) -> 17664 B total.
    float *row_partials = reinterpret_cast<float *>(shared_u16);
    u16 *a_sh = shared_u16 + 128u;
    u16 *wg_sh = a_sh + 8u * 64u;
    u16 *wf_sh = wg_sh + 64u * 64u;

    const u64 q = blockIdx.x;
    const u64 qd = (SEISMIC_DIM_QD == 1u) ? 0u : q;
    const u64 M = SEISMIC_DIM_M;
    const u64 H = SEISMIC_DIM_H;
    const u64 K = SEISMIC_DIM_K;
    const u64 NG = SEISMIC_DIM_NG;
    const u64 norm_row = (NG == 1u) ? 0u : q;
    const float eps = __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON);

    const float *dest_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_DEST))
        + qd * SEISMIC_DEST_STRIDE_0;
    const float *msg_q = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MSG))
        + q * SEISMIC_MSG_STRIDE_0;
    const u8 *low = SEISMIC_PTR(SEISMIC_BUFFER_LOW);
    const bool packed_w = (SEISMIC_DIM_WF == 0u);
    const u8 *w_gain = SEISMIC_PTR(SEISMIC_BUFFER_W_GAIN);
    const u8 *w_forget = packed_w ? w_gain : SEISMIC_PTR(SEISMIC_BUFFER_W_FORGET);
    const u64 wg_s0 = SEISMIC_W_GAIN_STRIDE_0;
    const u64 wf_s0 = packed_w ? SEISMIC_W_GAIN_STRIDE_0 : SEISMIC_W_FORGET_STRIDE_0;
    const u64 wg_s1 = SEISMIC_W_GAIN_STRIDE_1;
    const u64 wf_s1 = packed_w ? SEISMIC_W_GAIN_STRIDE_1 : SEISMIC_W_FORGET_STRIDE_1;
    const u64 wg_row0 = packed_w ? (q * 2u * H) : 0u;
    const u64 wf_row0 = packed_w ? (q * 2u * H + H) : 0u;
    const u8 *norm = SEISMIC_PTR(SEISMIC_BUFFER_NORM)
        + norm_row * SEISMIC_NORM_STRIDE_0 * Norm::bytes;
    const auto res_q = SEISMIC_RESULT_0_OUT.offset(q * SEISMIC_RESULT_0_STRIDE_0);

    // Warm static norm weights while waiting on predecessor.
    if (static_cast<u64>(threadIdx.x) < H)
        seismic_prefetch_l2(norm + static_cast<u64>(threadIdx.x) * SEISMIC_NORM_STRIDE_1 * Norm::bytes);
    seismic_dependency_start();

    constexpr int MAX_H_TILES = 40; // covers H <= 2560 (e.g. Inkling 2 H = 2304 -> 36 tiles) in registers.
    const u64 h_tiles = (H + 63u) / 64u;
    const bool can_mma = element::Same<LowElem, WElem>::value
        && message_gate::Mma16<WElem>::supported
        && (SEISMIC_LOW_STRIDE_1 == 1u)
        && (wg_s1 == 1u)
        && (wf_s1 == 1u)
        && ((K & 15u) == 0u)
        && ((SEISMIC_LOW_STRIDE_0 & 7u) == 0u)
        && ((wg_s0 & 7u) == 0u)
        && ((wf_s0 & 7u) == 0u)
        && ((reinterpret_cast<u64>(low) & 15u) == 0u)
        && ((reinterpret_cast<u64>(w_gain) & 15u) == 0u)
        && ((reinterpret_cast<u64>(w_forget) & 15u) == 0u)
        && (h_tiles <= static_cast<u64>(MAX_H_TILES));

    const u64 m_tiles = (M + 7u) / 8u;
    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2;
    const u32 t = lane & 3u;

    if (can_mma) {
        const u64 low_col_off = q * K;
        const bool fast_dm = (SEISMIC_DEST_STRIDE_2 == 1u)
            && (SEISMIC_MSG_STRIDE_2 == 1u)
            && ((SEISMIC_DEST_STRIDE_1 & 1u) == 0u)
            && ((SEISMIC_MSG_STRIDE_1 & 1u) == 0u)
            && ((reinterpret_cast<u64>(dest_q) & 7u) == 0u)
            && ((reinterpret_cast<u64>(msg_q) & 7u) == 0u);
        const bool fast_res = (SEISMIC_RESULT_0_STRIDE_2 == 1u)
            && ((SEISMIC_RESULT_0_STRIDE_1 & 1u) == 0u)
            && ((reinterpret_cast<u64>(res_q.stored()) & (2u * LowElem::bytes - 1u)) == 0u);
        const u32 local_col = warp * 8u + (t << 1);

        for (u64 my = blockIdx.y; my < m_tiles; my += gridDim.y) {
            const u64 row0 = my * 8u;
            const u64 row = row0 + static_cast<u64>(g);
            const bool active_row = row < M;
            const float *dr = active_row ? (dest_q + row * SEISMIC_DEST_STRIDE_1) : nullptr;
            const float *mr = active_row ? (msg_q + row * SEISMIC_MSG_STRIDE_1) : nullptr;

            // When K <= 64, keep row `low[row0..row0+8, q*K..q*K+K]` in registers
            // across all H tiles so `low` is loaded once per CTA and SMEM needs no re-sync.
            u32 a_cached[4][4];
            const bool cache_a = (K <= 64u);
            if (cache_a) {
                message_gate::load_swizzled_k64<LowElem>(
                    a_sh, low, row0, M, low_col_off, SEISMIC_LOW_STRIDE_0, 0u, K, 8u);
                __syncthreads();
#pragma unroll
                for (u32 step = 0u; step < 4u; ++step) {
                    if (static_cast<u64>(step * 16u) < K)
                        message_gate::read_a_frag_k16<true>(a_sh, 0u, step * 16u, g, t, a_cached[step]);
                }
            }

#define MG_EACH_4(M, B) M(B) M(B+1) M(B+2) M(B+3)
#define MG_EACH_40(M) \
    MG_EACH_4(M, 0) MG_EACH_4(M, 4) MG_EACH_4(M, 8) MG_EACH_4(M, 12) MG_EACH_4(M, 16) \
    MG_EACH_4(M, 20) MG_EACH_4(M, 24) MG_EACH_4(M, 28) MG_EACH_4(M, 32) MG_EACH_4(M, 36)

            float y_reg[MAX_H_TILES][2];
            float sq = 0.0f;

            auto store_y = [&](u64 idx, float v0, float v1) {
                switch (static_cast<int>(idx)) {
#define MG_SET(N) case N: y_reg[N][0] = v0; y_reg[N][1] = v1; break;
                MG_EACH_40(MG_SET)
#undef MG_SET
                }
            };
            auto load_y = [&](u64 idx, float &v0, float &v1) {
                switch (static_cast<int>(idx)) {
#define MG_GET(N) case N: v0 = y_reg[N][0]; v1 = y_reg[N][1]; break;
                MG_EACH_40(MG_GET)
#undef MG_GET
                }
            };

            for (u64 ht = 0u; ht < h_tiles; ++ht) {
                const u64 h_base = ht * 64u;
                const u64 col = h_base + static_cast<u64>(local_col);
                float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (u64 k0 = 0u; k0 < K; k0 += 64u) {
                    if (!cache_a) {
                        message_gate::load_swizzled_k64<LowElem>(
                            a_sh, low, row0, M, low_col_off, SEISMIC_LOW_STRIDE_0, k0, K, 8u);
                    }
                    message_gate::load_swizzled_k64<WElem>(
                        wg_sh, w_gain, wg_row0 + h_base, wg_row0 + H, 0u, wg_s0, k0, K, 64u);
                    message_gate::load_swizzled_k64<WElem>(
                        wf_sh, w_forget, wf_row0 + h_base, wf_row0 + H, 0u, wf_s0, k0, K, 64u);
                    __syncthreads();

                    const u32 k_rem = static_cast<u32>(min(static_cast<u64>(64u), K - k0));
#pragma unroll
                    for (u32 step = 0u; step < 4u; ++step) {
                        if ((step * 16u) < k_rem) {
                            u32 a[4], bg[2], bf[2];
                            if (cache_a) {
#pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    a[i] = a_cached[step][i];
                            } else {
                                message_gate::read_a_frag_k16<true>(a_sh, 0u, step * 16u, g, t, a);
                            }
                            message_gate::read_b_frag_k16(wg_sh, warp * 8u, step * 16u, g, t, bg);
                            message_gate::read_b_frag_k16(wf_sh, warp * 8u, step * 16u, g, t, bf);
                            message_gate::Mma16<WElem>::mma(acc_g, a, bg);
                            message_gate::Mma16<WElem>::mma(acc_f, a, bf);
                        }
                    }
                    __syncthreads();
                }

                if (active_row && col < H) {
                    if (fast_dm && col + 1u < H) {
                        const float2 d2 = *reinterpret_cast<const float2 *>(dr + col);
                        const float2 m2 = *reinterpret_cast<const float2 *>(mr + col);
                        const float y0 = message_gate::blend(d2.x, m2.x, acc_g[0], acc_f[0]);
                        const float y1 = message_gate::blend(d2.y, m2.y, acc_g[1], acc_f[1]);
                        store_y(ht, y0, y1);
                        sq = seismic_fma_rn(y0, y0, sq);
                        sq = seismic_fma_rn(y1, y1, sq);
                    } else {
                        const float d0 = dr[col * SEISMIC_DEST_STRIDE_2];
                        const float m0 = mr[col * SEISMIC_MSG_STRIDE_2];
                        const float y0 = message_gate::blend(d0, m0, acc_g[0], acc_f[0]);
                        float y1 = 0.0f;
                        sq = seismic_fma_rn(y0, y0, sq);
                        if (col + 1u < H) {
                            const float d1 = dr[(col + 1u) * SEISMIC_DEST_STRIDE_2];
                            const float m1 = mr[(col + 1u) * SEISMIC_MSG_STRIDE_2];
                            y1 = message_gate::blend(d1, m1, acc_g[1], acc_f[1]);
                            sq = seismic_fma_rn(y1, y1, sq);
                        }
                        store_y(ht, y0, y1);
                    }
                }
            }

            // Sum `sq` across the 4 lanes of row `g` within each warp, then across the 8 warps.
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            if (t == 0u)
                row_partials[g * 8u + warp] = sq;
            __syncthreads();

            float row_sq = 0.0f;
#pragma unroll
            for (u32 w = 0u; w < 8u; ++w)
                row_sq += row_partials[g * 8u + w];
            const float inv = rsqrtf(row_sq / static_cast<float>(H) + eps);

            if (active_row) {
                const auto res_row = res_q.offset(row * SEISMIC_RESULT_0_STRIDE_1);
                for (u64 ht = 0u; ht < h_tiles; ++ht) {
                    const u64 col = ht * 64u + static_cast<u64>(local_col);
                    if (col >= H)
                        break;
                    float y0, y1;
                    load_y(ht, y0, y1);
                    if (col + 1u < H) {
                        float nv[2];
                        if (SEISMIC_NORM_STRIDE_1 == 1u) {
                            if ((reinterpret_cast<u64>(norm + col * Norm::bytes) & (2u * Norm::bytes - 1u)) == 0u) {
                                element::span<Norm, 2, true>(norm, col, nv);
                            } else {
                                nv[0] = element::at<Norm>(norm, col);
                                nv[1] = element::at<Norm>(norm, col + 1u);
                            }
                        } else {
                            nv[0] = element::at<Norm>(norm, col * SEISMIC_NORM_STRIDE_1);
                            nv[1] = element::at<Norm>(norm, (col + 1u) * SEISMIC_NORM_STRIDE_1);
                        }
                        const float o0 = (y0 * inv) * nv[0];
                        const float o1 = (y1 * inv) * nv[1];
                        if (fast_res) {
                            res_row.put2(col, o0, o1);
                        } else {
                            res_row.put(col * SEISMIC_RESULT_0_STRIDE_2, o0);
                            res_row.put((col + 1u) * SEISMIC_RESULT_0_STRIDE_2, o1);
                        }
                    } else {
                        const float nv0 = element::at<Norm>(norm, col * SEISMIC_NORM_STRIDE_1);
                        res_row.put(col * SEISMIC_RESULT_0_STRIDE_2, (y0 * inv) * nv0);
                    }
                }
            }
#undef MG_EACH_40
#undef MG_EACH_4
            __syncthreads();
        }
        return;
    }

    // General CUDA-core fallback (F32 weights, odd K, unaligned strides, or H > 2560).
    // One row per CTA iteration so all 256 threads cooperate on the RMS reduction.
    for (u64 row = blockIdx.y; row < M; row += gridDim.y) {
        const float *dr = dest_q + row * SEISMIC_DEST_STRIDE_1;
        const float *mr = msg_q + row * SEISMIC_MSG_STRIDE_1;
        const u64 l_base = row * SEISMIC_LOW_STRIDE_0 + q * K * SEISMIC_LOW_STRIDE_1;
        const auto res_row = res_q.offset(row * SEISMIC_RESULT_0_STRIDE_1);
        float sq = 0.0f;
        for (u64 i = threadIdx.x; i < H; i += blockDim.x) {
            float gv = 0.0f;
            float fv = 0.0f;
            const u64 wg_base = (wg_row0 + i) * wg_s0;
            const u64 wf_base = (wf_row0 + i) * wf_s0;
            for (u64 k = 0u; k < K; ++k) {
                const float lv = element::at<LowElem>(low, l_base + k * SEISMIC_LOW_STRIDE_1);
                gv = seismic_fma_rn(lv, element::at<WElem>(w_gain, wg_base + k * wg_s1), gv);
                fv = seismic_fma_rn(lv, element::at<WElem>(w_forget, wf_base + k * wf_s1), fv);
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
            const u64 wg_base = (wg_row0 + i) * wg_s0;
            const u64 wf_base = (wf_row0 + i) * wf_s0;
            for (u64 k = 0u; k < K; ++k) {
                const float lv = element::at<LowElem>(low, l_base + k * SEISMIC_LOW_STRIDE_1);
                gv = seismic_fma_rn(lv, element::at<WElem>(w_gain, wg_base + k * wg_s1), gv);
                fv = seismic_fma_rn(lv, element::at<WElem>(w_forget, wf_base + k * wf_s1), fv);
            }
            const float d = dr[i * SEISMIC_DEST_STRIDE_2];
            const float m = mr[i * SEISMIC_MSG_STRIDE_2];
            const float y = message_gate::blend(d, m, gv, fv);
            const float nv = element::at<Norm>(norm, i * SEISMIC_NORM_STRIDE_1);
            res_row.put(i * SEISMIC_RESULT_0_STRIDE_2, (y * inv) * nv);
        }
    }
}
