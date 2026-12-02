// attention_rel_bias (contract and portable body in attention.seismic):
// attention with in-kernel relative-position bias (precomputed or on-the-fly
// low-rank `rel_query · rel_proj[d]`), LSE-fused static/dynamic per-token
// sinks, and optional output gate.
//
// - Decode/verify (M <= VERIFY_ROWS): GQA split-K
//   (`attention_rel_bias_partial`, 1 CTA per `(kv_head, part, row)`, 4 warps =
//   128 threads). Each K/V + rel_proj tile is loaded from HBM ONCE into shared
//   memory and reused across all `G` query heads of `(row, kv_head)`, followed
//   by `attention_rel_bias_merge`.
// - Prefill (M > VERIFY_ROWS): Tensor-Core FlashAttention-2 (`BM = 64, BN = 64`,
//   4 warps = 128 threads, `mma.sync.aligned.m16n8k16` BF16/F16 with optional
//   F16-acc (`ACC_F16`) or FP32 accumulators, 2-stage K + 1-stage V `cp.async`
//   swizzled pipeline, online softmax with on-the-fly `rel_query · rel_proj[d]`
//   or `rel_bias`, sinks, and output gate), with an exact 4-warp F32 fallback
//   for F32 activations or non-TC widths.
// - Supports CUDA Programmatic Dependent Launch (`SEISMIC_PROGRAMMATIC_DEPENDENCY`).

#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.cuh"
#include <seismic/slab.cuh>

SEISMIC_PROGRAMMATIC_DEPENDENCY

namespace rel_bias_attn {

using element::u16;
using element::u32;
using element::u64;
using element::u8;

constexpr int MAX_REGS = (SEISMIC_CONST_REL_BIAS_MAX_WIDTH + 31) / 32;
static_assert(MAX_REGS * 32 >= SEISMIC_CONST_REL_BIAS_MAX_WIDTH,
    "MAX_REGS must cover SEISMIC_CONST_REL_BIAS_MAX_WIDTH");

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float NEG_INF = -3.402823466e38f;
constexpr int MAX_RQ_REGS = 16;

__device__ __forceinline__ u64 split_parts(u64 m) {
    return m > 1u ? u64(SEISMIC_CONST_REL_BIAS_PARTS) * 2u : u64(SEISMIC_CONST_REL_BIAS_PARTS);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float gated_column(float attended, float g, int gate_function) {
    if (gate_function != 0)
        return attended * (fmaxf(g, 0.0f) + log1pf(expf(-fabsf(g))));
    return attended / (1.0f + expf(-g));
}

// 16-byte KV / history-KV alignment (8 x 2-byte elements) required by `cp.async.16`
// and 16-byte vector loads in the BF16/F16 fast and Tensor-Core paths.
__device__ __forceinline__ bool kv_unit_aligned(
    const u8 *key, const u8 *value,
    const seismic_words_t &seismic_words_value) {
    return (reinterpret_cast<u64>(key) & 15u) == 0u
        && (reinterpret_cast<u64>(value) & 15u) == 0u
        && SEISMIC_HISTORY_KEY_STRIDE_2 == 1u && SEISMIC_HISTORY_VALUE_STRIDE_2 == 1u
        && SEISMIC_KEY_STRIDE_2 == 1u && SEISMIC_VALUE_STRIDE_2 == 1u
        && (SEISMIC_HISTORY_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_HISTORY_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_HISTORY_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_HISTORY_VALUE_STRIDE_1 & 7u) == 0u
        && (SEISMIC_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 7u) == 0u;
}

// 4-byte query alignment (2 x 2-byte elements) required by `u32` loads in the
// BF16/F16 Tensor-Core paths.
__device__ __forceinline__ bool query_unit_aligned(
    const u8 *query,
    const seismic_words_t &seismic_words_value) {
    return (reinterpret_cast<u64>(query) & 3u) == 0u
        && SEISMIC_QUERY_STRIDE_2 == 1u
        && (SEISMIC_QUERY_STRIDE_0 & 1u) == 0u && (SEISMIC_QUERY_STRIDE_1 & 1u) == 0u;
}

__device__ __forceinline__ long long count_total_keys(
    const int *visible, const int *fresh, u64 row, u64 R, u64 M,
    const seismic_words_t &seismic_words_value) {
    long long total = 0;
    for (u64 span = 0; span < R; ++span) {
        const long long lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
        const long long hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
            + SEISMIC_VISIBLE_STRIDE_2];
        if (hi > lo && lo >= 0)
            total += hi - lo;
    }
    const long long flo = fresh[row * SEISMIC_FRESH_STRIDE_0];
    long long fhi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
    if (fhi > static_cast<long long>(M))
        fhi = static_cast<long long>(M);
    if (fhi > flo && flo >= 0)
        total += fhi - flo;
    return total;
}

__device__ __forceinline__ void append_kv_warp(
    const u8 *key, const u8 *value, const int *destinations,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    u64 row, u64 kv_head, u64 W, int lane,
    const seismic_words_t &seismic_words_value) {
    const int dest = destinations[row * SEISMIC_DESTINATIONS_STRIDE_0];
    if (dest < 0)
        return;
    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    const auto hk = history_key.row(static_cast<u64>(dest), slab_rows, SEISMIC_HISTORY_KEY_STRIDE_0);
    const auto hv = history_value.row(static_cast<u64>(dest), slab_rows, SEISMIC_HISTORY_VALUE_STRIDE_0);
    const u64 k_base = row * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1;
    const u64 v_base = row * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1;
    if constexpr (activation::Act::bytes == 2) {
        if (SEISMIC_KEY_STRIDE_2 == 1u && SEISMIC_VALUE_STRIDE_2 == 1u
            && SEISMIC_HISTORY_KEY_STRIDE_2 == 1u && SEISMIC_HISTORY_VALUE_STRIDE_2 == 1u
            && (W & 7u) == 0u
            && (SEISMIC_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_KEY_STRIDE_1 & 7u) == 0u
            && (SEISMIC_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 7u) == 0u
            && (SEISMIC_HISTORY_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_HISTORY_KEY_STRIDE_1 & 7u) == 0u
            && (SEISMIC_HISTORY_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_HISTORY_VALUE_STRIDE_1 & 7u) == 0u
            && ((reinterpret_cast<u64>(key) | reinterpret_cast<u64>(value)
                 | reinterpret_cast<u64>(hk.stored()) | reinterpret_cast<u64>(hv.stored())) & 15u) == 0u) {
            const u64 k_off = kv_head * SEISMIC_HISTORY_KEY_STRIDE_1;
            const u64 v_off = kv_head * SEISMIC_HISTORY_VALUE_STRIDE_1;
            for (u64 c = static_cast<u64>(lane) * 8u; c < W; c += 256u) {
                hk.move_stored_aligned16(k_off + c, element::stored<activation::Act>(key, k_base + c));
                hv.move_stored_aligned16(v_off + c, element::stored<activation::Act>(value, v_base + c));
            }
            return;
        }
    }
    for (u64 c = static_cast<u64>(lane); c < W; c += 32u) {
        hk.put(kv_head * SEISMIC_HISTORY_KEY_STRIDE_1 + c * SEISMIC_HISTORY_KEY_STRIDE_2,
            element::at<activation::Act>(key, k_base + c * SEISMIC_KEY_STRIDE_2));
        hv.put(kv_head * SEISMIC_HISTORY_VALUE_STRIDE_1 + c * SEISMIC_HISTORY_VALUE_STRIDE_2,
            element::at<activation::Act>(value, v_base + c * SEISMIC_VALUE_STRIDE_2));
    }
}

// On-the-fly relative bias dot product using cached `rq` registers when DR <= MAX_RQ_REGS,
// or direct memory reads when DR > MAX_RQ_REGS.
__device__ __forceinline__ float eval_rel_bias_cached(
    const float *rq_reg, bool rq_cached,
    const u8 *rel_query, const u8 *rel_proj, const float *rel_bias,
    u64 rb_base, u64 rq_base, u64 EXT, u64 DR, u64 RE, long long d,
    const seismic_words_t &seismic_words_value) {
    if (DR > 0u) {
        if (d < 0 || static_cast<u64>(d) >= RE)
            return 0.0f;
        const u64 rp_base = static_cast<u64>(d) * SEISMIC_REL_PROJ_STRIDE_0;
        const u64 rp_s1 = SEISMIC_REL_PROJ_STRIDE_1;
        float rb = 0.0f;
        if (rq_cached) {
            constexpr u64 rp_span_align = static_cast<u64>(4u * activation::Act::bytes) - 1u;
            if (DR == 16u && rp_s1 == 1u
                && (reinterpret_cast<u64>(rel_proj) & rp_span_align) == 0u
                && (SEISMIC_REL_PROJ_STRIDE_0 & 3u) == 0u) {
                float p0[4], p1[4], p2[4], p3[4];
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
                if ((SEISMIC_REL_PROJ_STRIDE_0 & 7u) == 0u
                    && (reinterpret_cast<u64>(rel_proj) & 15u) == 0u) {
                    const u8 *rp_ptr = rel_proj + rp_base * 2u;
                    const uint4 v0 = seismic_ld_nc_v4(rp_ptr);
                    const uint4 v1 = seismic_ld_nc_v4(rp_ptr + 16u);
                    const float2 f0 = activation::Act::unpack2(v0.x);
                    const float2 f1 = activation::Act::unpack2(v0.y);
                    const float2 f2 = activation::Act::unpack2(v0.z);
                    const float2 f3 = activation::Act::unpack2(v0.w);
                    const float2 f4 = activation::Act::unpack2(v1.x);
                    const float2 f5 = activation::Act::unpack2(v1.y);
                    const float2 f6 = activation::Act::unpack2(v1.z);
                    const float2 f7 = activation::Act::unpack2(v1.w);
                    p0[0] = f0.x; p0[1] = f0.y; p0[2] = f1.x; p0[3] = f1.y;
                    p1[0] = f2.x; p1[1] = f2.y; p1[2] = f3.x; p1[3] = f3.y;
                    p2[0] = f4.x; p2[1] = f4.y; p2[2] = f5.x; p2[3] = f5.y;
                    p3[0] = f6.x; p3[1] = f6.y; p3[2] = f7.x; p3[3] = f7.y;
                } else
#endif
                {
                    element::span<activation::Act, 4, false>(rel_proj, rp_base + 0u, p0);
                    element::span<activation::Act, 4, false>(rel_proj, rp_base + 4u, p1);
                    element::span<activation::Act, 4, false>(rel_proj, rp_base + 8u, p2);
                    element::span<activation::Act, 4, false>(rel_proj, rp_base + 12u, p3);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    rb = seismic_fma_rn(rq_reg[i], p0[i], rb);
                    rb = seismic_fma_rn(rq_reg[4 + i], p1[i], rb);
                    rb = seismic_fma_rn(rq_reg[8 + i], p2[i], rb);
                    rb = seismic_fma_rn(rq_reg[12 + i], p3[i], rb);
                }
            } else {
#pragma unroll
                for (int k = 0; k < MAX_RQ_REGS; ++k) {
                    if (static_cast<u64>(k) < DR) {
                        rb = seismic_fma_rn(rq_reg[k],
                            element::at<activation::Act>(rel_proj, rp_base + static_cast<u64>(k) * rp_s1), rb);
                    }
                }
            }
        } else {
            const u64 rq_s2 = SEISMIC_REL_QUERY_STRIDE_2;
            for (u64 k = 0; k < DR; ++k) {
                rb = seismic_fma_rn(
                    element::at<activation::Act>(rel_query, rq_base + k * rq_s2),
                    element::at<activation::Act>(rel_proj, rp_base + k * rp_s1), rb);
            }
        }
        return rb;
    }
    if (EXT > 0u && d >= 0 && static_cast<u64>(d) < EXT)
        return rel_bias[rb_base + static_cast<u64>(d) * SEISMIC_REL_BIAS_STRIDE_2];
    return 0.0f;
}

__device__ __forceinline__ void load_rq_reg(
    float (&rq_reg)[MAX_RQ_REGS], const u8 *rel_query,
    u64 row, u64 q_head, u64 DR,
    const seismic_words_t &seismic_words_value) {
    if (DR == 0u || DR > static_cast<u64>(MAX_RQ_REGS))
        return;
    const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
    const u64 rq_s2 = SEISMIC_REL_QUERY_STRIDE_2;
#pragma unroll
    for (int k = 0; k < MAX_RQ_REGS; ++k)
        if (static_cast<u64>(k) < DR)
            rq_reg[k] = element::at<activation::Act>(rel_query, rq_base + static_cast<u64>(k) * rq_s2);
}

// Scalar 1-warp scan used for F32 prefill fallback or non-TC widths.
__device__ __forceinline__ void scan_range_warp(
    const float (&q_reg)[MAX_REGS],
    float (&acc)[MAX_REGS],
    float &maximum,
    float &denominator,
    const float (&rq_reg)[MAX_RQ_REGS], bool rq_cached,
    const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    u64 row, u64 q_head, u64 kv_head, u64 W, u64 R, u64 EXT, u64 DR, u64 RE,
    long long total_keys, long long lo_k, long long hi_k, int lane,
    const seismic_words_t &seismic_words_value) {
    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    const u64 rb_base = row * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1;
    const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
    const int regs = static_cast<int>((W + 31u) / 32u);
    long long ordinal = 0;

    for (u64 span = 0; span < R; ++span) {
        const long long lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
        const long long hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
            + SEISMIC_VISIBLE_STRIDE_2];
        if (hi <= lo || lo < 0)
            continue;
        const long long span_len = hi - lo;
        const long long start = max(0LL, lo_k - ordinal);
        const long long end = min(span_len, hi_k - ordinal);
        if (start < end) {
            const u64 hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
            const u64 hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
            const u64 hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
            const u64 hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
            const u64 hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
            const u64 hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
            const bool fast128 = (W == 128u && hk_s2 == 1u && hv_s2 == 1u
                && (hk_s0 & 3u) == 0u && (hk_s1 & 3u) == 0u
                && (hv_s0 & 3u) == 0u && (hv_s1 & 3u) == 0u);
            const u64 tok0 = static_cast<u64>(lo + start);
            u64 slab_idx = tok0 / slab_rows;
            u64 in_slab = tok0 % slab_rows;
            auto hk_slab = history_key.view_region(slab_idx);
            auto hv_slab = history_value.view_region(slab_idx);
            const u64 c_base = static_cast<u64>(lane) * 4u;

            for (long long idx = start; idx < end; ++idx) {
                if (in_slab == slab_rows) {
                    in_slab = 0u;
                    ++slab_idx;
                    hk_slab = history_key.view_region(slab_idx);
                    hv_slab = history_value.view_region(slab_idx);
                }
                const u64 hk_row = in_slab * hk_s0 + kv_head * hk_s1;
                const u64 hv_row = in_slab * hv_s0 + kv_head * hv_s1;
                float dot = 0.0f;
                if (fast128) {
                    float kv[4];
                    hk_slab.template span<4>(hk_row + c_base, kv);
                    dot = seismic_fma_rn(q_reg[0], kv[0], dot);
                    dot = seismic_fma_rn(q_reg[1], kv[1], dot);
                    dot = seismic_fma_rn(q_reg[2], kv[2], dot);
                    dot = seismic_fma_rn(q_reg[3], kv[3], dot);
                } else {
                    for (int r_i = 0; r_i < regs; ++r_i) {
                        const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                        if (c < W) {
                            dot = seismic_fma_rn(q_reg[r_i], hk_slab.at(hk_row + c * hk_s2), dot);
                        }
                    }
                }
                float score = warp_sum(dot);
                const long long d = (total_keys - 1LL) - (ordinal + idx);
                score += eval_rel_bias_cached(rq_reg, rq_cached, rel_query, rel_proj, rel_bias,
                    rb_base, rq_base, EXT, DR, RE, d, seismic_words_value);
                const float next = fmaxf(maximum, score);
                const float p = expf(score - next);
                const float carry = expf(maximum - next);
                denominator = seismic_fma_rn(denominator, carry, p);
                if (fast128) {
                    float vv[4];
                    hv_slab.template span<4>(hv_row + c_base, vv);
                    acc[0] = seismic_fma_rn(p, vv[0], acc[0] * carry);
                    acc[1] = seismic_fma_rn(p, vv[1], acc[1] * carry);
                    acc[2] = seismic_fma_rn(p, vv[2], acc[2] * carry);
                    acc[3] = seismic_fma_rn(p, vv[3], acc[3] * carry);
                } else {
                    for (int r_i = 0; r_i < regs; ++r_i) {
                        const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                        if (c < W) {
                            acc[r_i] = seismic_fma_rn(p, hv_slab.at(hv_row + c * hv_s2), acc[r_i] * carry);
                        }
                    }
                }
                maximum = next;
                ++in_slab;
            }
        }
        ordinal += span_len;
    }

    const long long flo = fresh[row * SEISMIC_FRESH_STRIDE_0];
    long long fhi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
    if (fhi > static_cast<long long>(SEISMIC_DIM_M))
        fhi = static_cast<long long>(SEISMIC_DIM_M);
    if (fhi > flo && flo >= 0) {
        const long long span_len = fhi - flo;
        const long long start = max(0LL, lo_k - ordinal);
        const long long end = min(span_len, hi_k - ordinal);
        const bool fast128 = (W == 128u && SEISMIC_HISTORY_KEY_STRIDE_2 == 1u && SEISMIC_HISTORY_VALUE_STRIDE_2 == 1u
            && (SEISMIC_HISTORY_KEY_STRIDE_0 & 3u) == 0u && (SEISMIC_HISTORY_KEY_STRIDE_1 & 3u) == 0u
            && (SEISMIC_HISTORY_VALUE_STRIDE_0 & 3u) == 0u && (SEISMIC_HISTORY_VALUE_STRIDE_1 & 3u) == 0u);
        const bool fast128_fresh_k = fast128 && (SEISMIC_KEY_STRIDE_2 == 1u)
            && (SEISMIC_KEY_STRIDE_0 & 3u) == 0u && (SEISMIC_KEY_STRIDE_1 & 3u) == 0u;
        const bool fast128_fresh_v = fast128 && (SEISMIC_VALUE_STRIDE_2 == 1u)
            && (SEISMIC_VALUE_STRIDE_0 & 3u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 3u) == 0u;
        const u64 c_base = static_cast<u64>(lane) * 4u;
        for (long long idx = start; idx < end; ++idx) {
            const u64 tok = static_cast<u64>(flo + idx);
            const u64 k_base = tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1;
            const u64 v_base = tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1;
            float dot = 0.0f;
            if (fast128_fresh_k) {
                float kv[4];
                element::span<activation::Act, 4, false>(key, k_base + c_base, kv);
                dot = seismic_fma_rn(q_reg[0], kv[0], dot);
                dot = seismic_fma_rn(q_reg[1], kv[1], dot);
                dot = seismic_fma_rn(q_reg[2], kv[2], dot);
                dot = seismic_fma_rn(q_reg[3], kv[3], dot);
            } else if (fast128) {
                for (int r_i = 0; r_i < 4; ++r_i) {
                    const u64 c = c_base + static_cast<u64>(r_i);
                    dot = seismic_fma_rn(q_reg[r_i],
                        element::at<activation::Act>(key, k_base + c * SEISMIC_KEY_STRIDE_2), dot);
                }
            } else {
                for (int r_i = 0; r_i < regs; ++r_i) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                    if (c < W) {
                        dot = seismic_fma_rn(q_reg[r_i],
                            element::at<activation::Act>(key, k_base + c * SEISMIC_KEY_STRIDE_2), dot);
                    }
                }
            }
            float score = warp_sum(dot);
            const long long d = (total_keys - 1LL) - (ordinal + idx);
            score += eval_rel_bias_cached(rq_reg, rq_cached, rel_query, rel_proj, rel_bias,
                rb_base, rq_base, EXT, DR, RE, d, seismic_words_value);
            const float next = fmaxf(maximum, score);
            const float p = expf(score - next);
            const float carry = expf(maximum - next);
            denominator = seismic_fma_rn(denominator, carry, p);
            if (fast128_fresh_v) {
                float vv[4];
                element::span<activation::Act, 4, false>(value, v_base + c_base, vv);
                acc[0] = seismic_fma_rn(p, vv[0], acc[0] * carry);
                acc[1] = seismic_fma_rn(p, vv[1], acc[1] * carry);
                acc[2] = seismic_fma_rn(p, vv[2], acc[2] * carry);
                acc[3] = seismic_fma_rn(p, vv[3], acc[3] * carry);
            } else if (fast128) {
                for (int r_i = 0; r_i < 4; ++r_i) {
                    const u64 c = c_base + static_cast<u64>(r_i);
                    acc[r_i] = seismic_fma_rn(p,
                        element::at<activation::Act>(value, v_base + c * SEISMIC_VALUE_STRIDE_2),
                        acc[r_i] * carry);
                }
            } else {
                for (int r_i = 0; r_i < regs; ++r_i) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                    if (c < W) {
                        acc[r_i] = seismic_fma_rn(p,
                            element::at<activation::Act>(value, v_base + c * SEISMIC_VALUE_STRIDE_2),
                            acc[r_i] * carry);
                    }
                }
            }
            maximum = next;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast-path Grouped Split-K Decode / Verify (M <= VERIFY_ROWS, W == 128,
// BF16 / F16, unit inner strides, 16-byte aligned row/head strides).
// Uses packed 16-bit smem with BK = 32 (halving __syncthreads() count),
// 128-bit uint4 coalesced global loads (8 elems/thread), and 64-bit uint2
// conflict-free smem loads with contiguous c = lane * 4 + r_i mapping.
// ---------------------------------------------------------------------------
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
template <int Q_PER_WARP>
__device__ __forceinline__ void grouped_partial_128_fast(
    const u8 *query, const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    float *partials_out, float *stats_out,
    u8 *smem_raw,
    u64 kv_head, u64 part, u64 row, u64 M, u64 G, u64 g_lo, u64 g_hi, u64 R,
    u64 EXT, u64 DR, u64 RE, u64 parts, float scale,
    const seismic_words_t &seismic_words_value) {
    constexpr int BK = 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    const u64 batch_stride = 4u * static_cast<u64>(Q_PER_WARP);
    const bool use_rel_smem = (DR > 0u && DR <= 32u);

    // Packed 16-bit smem: 8 KB K + 8 KB V + <=2 KB rel_proj = <=18 KB (fits in 128*128 + 2048).
    u16 *k_smem = reinterpret_cast<u16 *>(smem_raw);
    u16 *v_smem = k_smem + BK * 128;
    u16 *rp_smem = v_smem + BK * 128;
    uint4 *k_smem_v4 = reinterpret_cast<uint4 *>(k_smem);
    uint4 *v_smem_v4 = reinterpret_cast<uint4 *>(v_smem);
    const uint2 *k_smem_v2 = reinterpret_cast<const uint2 *>(k_smem);
    const uint2 *v_smem_v2 = reinterpret_cast<const uint2 *>(v_smem);

    const long long total_keys = count_total_keys(visible, fresh, row, R, M, seismic_words_value);
    const long long chunk = max(32LL, (total_keys + static_cast<long long>(parts) - 1LL) / static_cast<long long>(parts));
    const long long lo_k = static_cast<long long>(part) * chunk;
    const long long hi_k = min(lo_k + chunk, total_keys);

    const u64 hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const u64 hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const u64 hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const u64 hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const u64 rp_s0 = SEISMIC_REL_PROJ_STRIDE_0;
    const u64 rp_s1 = SEISMIC_REL_PROJ_STRIDE_1;
    const bool q_vec4 = ((reinterpret_cast<u64>(query) & 7u) == 0u
        && SEISMIC_QUERY_STRIDE_2 == 1u
        && (SEISMIC_QUERY_STRIDE_0 & 3u) == 0u && (SEISMIC_QUERY_STRIDE_1 & 3u) == 0u);
    const u64 c_base = static_cast<u64>(lane) * 4u;

    for (u64 g_base = g_lo; g_base < g_hi; g_base += batch_stride) {
        float q_reg[Q_PER_WARP][4];
        float acc[Q_PER_WARP][4];
        float rq_lane[Q_PER_WARP];
        float maximum[Q_PER_WARP];
        float denominator[Q_PER_WARP];
        int q_count = 0;

#pragma unroll
        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
            const u64 g_idx = g_base + static_cast<u64>(warp) + static_cast<u64>(qi) * 4u;
            if (g_idx < g_hi) {
                const u64 qh = kv_head * G + g_idx;
                const u64 q_base = row * SEISMIC_QUERY_STRIDE_0 + qh * SEISMIC_QUERY_STRIDE_1;
                if (q_vec4) {
                    element::span<activation::Act, 4, false>(query, q_base + c_base, q_reg[qi]);
                    q_reg[qi][0] *= scale;
                    q_reg[qi][1] *= scale;
                    q_reg[qi][2] *= scale;
                    q_reg[qi][3] *= scale;
                } else {
#pragma unroll
                    for (int r_i = 0; r_i < 4; ++r_i) {
                        q_reg[qi][r_i] = element::at<activation::Act>(query,
                            q_base + (c_base + static_cast<u64>(r_i)) * SEISMIC_QUERY_STRIDE_2) * scale;
                    }
                }
                acc[qi][0] = acc[qi][1] = acc[qi][2] = acc[qi][3] = 0.0f;
                if (use_rel_smem && static_cast<u64>(lane) < DR) {
                    const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + qh * SEISMIC_REL_QUERY_STRIDE_1;
                    rq_lane[qi] = element::at<activation::Act>(rel_query,
                        rq_base + static_cast<u64>(lane) * SEISMIC_REL_QUERY_STRIDE_2);
                } else {
                    rq_lane[qi] = 0.0f;
                }
                maximum[qi] = -__int_as_float(0x7f800000);
                denominator[qi] = 0.0f;
                q_count = qi + 1;
            }
        }

        if (lo_k < hi_k) {
            long long ordinal = 0LL;
            for (u64 span = 0; span <= R; ++span) {
                const bool is_fresh = (span == R);
                long long lo, hi;
                if (!is_fresh) {
                    lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                    hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                        + SEISMIC_VISIBLE_STRIDE_2];
                } else {
                    lo = fresh[row * SEISMIC_FRESH_STRIDE_0];
                    hi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                    if (hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
                }
                if (hi <= lo || lo < 0)
                    continue;

                const long long span_len = hi - lo;
                const long long start = max(0LL, lo_k - ordinal);
                const long long end = min(span_len, hi_k - ordinal);
                for (long long pos = start; pos < end; pos += BK) {
                    const int tile_n = static_cast<int>(min(static_cast<long long>(BK), end - pos));
                    const int total_chunks = tile_n * 16;
                    if (!is_fresh) {
                        for (int idx = tid; idx < total_chunks; idx += 128) {
                            const int j = idx >> 4;
                            const int ch = idx & 15;
                            const u64 tok = static_cast<u64>(lo + pos + j);
                            const u64 s_idx = tok / slab_rows;
                            const u64 in_s = tok % slab_rows;
                            const u8 *hk_ptr = slab::region(history_key.reads(), s_idx)
                                + (in_s * hk_s0 + kv_head * hk_s1) * 2u;
                            const u8 *hv_ptr = slab::region(history_value.reads(), s_idx)
                                + (in_s * hv_s0 + kv_head * hv_s1) * 2u;
                            k_smem_v4[idx] = reinterpret_cast<const uint4 *>(hk_ptr)[ch];
                            v_smem_v4[idx] = reinterpret_cast<const uint4 *>(hv_ptr)[ch];
                        }
                    } else {
                        for (int idx = tid; idx < total_chunks; idx += 128) {
                            const int j = idx >> 4;
                            const int ch = idx & 15;
                            const u64 tok = static_cast<u64>(lo + pos + j);
                            const u8 *k_ptr = key
                                + (tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1) * 2u;
                            const u8 *v_ptr = value
                                + (tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1) * 2u;
                            k_smem_v4[idx] = reinterpret_cast<const uint4 *>(k_ptr)[ch];
                            v_smem_v4[idx] = reinterpret_cast<const uint4 *>(v_ptr)[ch];
                        }
                    }
                    if (use_rel_smem) {
                        const u64 rp_elems = static_cast<u64>(tile_n) * DR;
                        const u16 *rp_ptr = reinterpret_cast<const u16 *>(rel_proj);
                        for (u64 i = static_cast<u64>(tid); i < rp_elems; i += 128u) {
                            const int j = static_cast<int>(i / DR);
                            const u64 k = i % DR;
                            const long long d = (total_keys - 1LL) - (ordinal + pos + static_cast<long long>(j));
                            rp_smem[i] = (d >= 0LL && static_cast<u64>(d) < RE)
                                ? rp_ptr[static_cast<u64>(d) * rp_s0 + k * rp_s1]
                                : u16(0);
                        }
                    }
                    __syncthreads();

                    for (int j = 0; j < tile_n; ++j) {
                        const uint2 k2 = k_smem_v2[j * 32 + lane];
                        const uint2 v2 = v_smem_v2[j * 32 + lane];
                        const float2 k01 = activation::Act::unpack2(k2.x);
                        const float2 k23 = activation::Act::unpack2(k2.y);
                        const float2 v01 = activation::Act::unpack2(v2.x);
                        const float2 v23 = activation::Act::unpack2(v2.y);
                        const float rp_lane = (use_rel_smem && static_cast<u64>(lane) < DR)
                            ? activation::Act::load(rp_smem[static_cast<u64>(j) * DR + static_cast<u64>(lane)])
                            : 0.0f;
                        const long long d = (total_keys - 1LL) - (ordinal + pos + static_cast<long long>(j));
#pragma unroll
                        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                            if (qi < q_count) {
                                float dot = 0.0f;
                                dot = seismic_fma_rn(q_reg[qi][0], k01.x, dot);
                                dot = seismic_fma_rn(q_reg[qi][1], k01.y, dot);
                                dot = seismic_fma_rn(q_reg[qi][2], k23.x, dot);
                                dot = seismic_fma_rn(q_reg[qi][3], k23.y, dot);
                                if (use_rel_smem)
                                    dot = seismic_fma_rn(rq_lane[qi], rp_lane, dot);
                                float score = warp_sum(dot);
                                if (!use_rel_smem) {
                                    const u64 qh = kv_head * G + g_base + static_cast<u64>(warp) + static_cast<u64>(qi) * 4u;
                                    if (DR > 0u) {
                                        const u64 rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0
                                            + qh * SEISMIC_REL_QUERY_STRIDE_1;
                                        score += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                                            rb_base, rq_base, EXT, DR, RE, d, seismic_words_value);
                                    } else if (EXT > 0u && d >= 0LL && static_cast<u64>(d) < EXT) {
                                        const u64 rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        score += rel_bias[rb_base + static_cast<u64>(d) * SEISMIC_REL_BIAS_STRIDE_2];
                                    }
                                }
                                const float next = fmaxf(maximum[qi], score);
                                const float p = expf(score - next);
                                const float carry = expf(maximum[qi] - next);
                                denominator[qi] = seismic_fma_rn(denominator[qi], carry, p);
                                acc[qi][0] = seismic_fma_rn(p, v01.x, acc[qi][0] * carry);
                                acc[qi][1] = seismic_fma_rn(p, v01.y, acc[qi][1] * carry);
                                acc[qi][2] = seismic_fma_rn(p, v23.x, acc[qi][2] * carry);
                                acc[qi][3] = seismic_fma_rn(p, v23.y, acc[qi][3] * carry);
                                maximum[qi] = next;
                            }
                        }
                    }
                    __syncthreads();
                }
                ordinal += span_len;
            }
        }

#pragma unroll
        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
            if (qi < q_count) {
                const u64 qh = kv_head * G + g_base + static_cast<u64>(warp) + static_cast<u64>(qi) * 4u;
                const u64 slot = (row * (SEISMIC_DIM_KV * G) + qh) * parts + part;
                if (lane == 0) {
                    stats_out[slot * 2] = maximum[qi];
                    stats_out[slot * 2 + 1] = denominator[qi];
                }
                reinterpret_cast<float4 *>(partials_out + slot * 128u)[lane] =
                    make_float4(acc[qi][0], acc[qi][1], acc[qi][2], acc[qi][3]);
            }
        }
    }
}
#endif // BF16 || F16

// ---------------------------------------------------------------------------
// Grouped Split-K Decode / Verify (M <= VERIFY_ROWS)
// 1 CTA = (kv_head, part, row), 4 warps = 128 threads.
// All G query heads of (row, kv_head) share each staged K/V + rel_proj tile.
// ---------------------------------------------------------------------------
template <int Q_PER_WARP, int REGS>
__device__ __forceinline__ void grouped_partial_impl(
    const u8 *query, const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    float *partials_out, float *stats_out,
    float *kv_smem, int BK,
    u64 kv_head, u64 part, u64 row, u64 M, u64 G, u64 g_lo, u64 g_hi, u64 W, u64 R,
    u64 EXT, u64 DR, u64 RE, u64 parts, float scale,
    const seismic_words_t &seismic_words_value) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    const u64 batch_stride = 4u * static_cast<u64>(Q_PER_WARP);
    const bool use_rel_smem = (DR > 0u && DR <= 32u);
    float *k_smem = kv_smem;
    float *v_smem = kv_smem + static_cast<u64>(BK) * W;
    float *rp_smem = v_smem + static_cast<u64>(BK) * W;

    const long long total_keys = count_total_keys(visible, fresh, row, R, M, seismic_words_value);
    const long long chunk = max(32LL, (total_keys + static_cast<long long>(parts) - 1LL) / static_cast<long long>(parts));
    const long long lo_k = static_cast<long long>(part) * chunk;
    const long long hi_k = min(lo_k + chunk, total_keys);

    const u64 hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const u64 hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const u64 hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
    const u64 hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const u64 hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const u64 hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
    const u64 rp_s0 = SEISMIC_REL_PROJ_STRIDE_0;
    const u64 rp_s1 = SEISMIC_REL_PROJ_STRIDE_1;

    for (u64 g_base = g_lo; g_base < g_hi; g_base += batch_stride) {
        float q_reg[Q_PER_WARP][REGS];
        float acc[Q_PER_WARP][REGS];
        float rq_lane[Q_PER_WARP];
        float maximum[Q_PER_WARP];
        float denominator[Q_PER_WARP];
        int q_count = 0;

#pragma unroll
        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
            const u64 g_idx = g_base + static_cast<u64>(warp) + static_cast<u64>(qi) * 4u;
            if (g_idx < g_hi) {
                const u64 qh = kv_head * G + g_idx;
                const u64 q_base = row * SEISMIC_QUERY_STRIDE_0 + qh * SEISMIC_QUERY_STRIDE_1;
#pragma unroll
                for (int r_i = 0; r_i < REGS; ++r_i) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                    q_reg[qi][r_i] = c < W
                        ? element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale
                        : 0.0f;
                    acc[qi][r_i] = 0.0f;
                }
                if (use_rel_smem && static_cast<u64>(lane) < DR) {
                    const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + qh * SEISMIC_REL_QUERY_STRIDE_1;
                    rq_lane[qi] = element::at<activation::Act>(rel_query,
                        rq_base + static_cast<u64>(lane) * SEISMIC_REL_QUERY_STRIDE_2);
                } else {
                    rq_lane[qi] = 0.0f;
                }
                maximum[qi] = -__int_as_float(0x7f800000);
                denominator[qi] = 0.0f;
                q_count = qi + 1;
            }
        }

        if (lo_k < hi_k) {
            long long ordinal = 0LL;
            for (u64 span = 0; span <= R; ++span) {
                const bool is_fresh = (span == R);
                long long lo, hi;
                if (!is_fresh) {
                    lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                    hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                        + SEISMIC_VISIBLE_STRIDE_2];
                } else {
                    lo = fresh[row * SEISMIC_FRESH_STRIDE_0];
                    hi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                    if (hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
                }
                if (hi <= lo || lo < 0)
                    continue;

                const long long span_len = hi - lo;
                const long long start = max(0LL, lo_k - ordinal);
                const long long end = min(span_len, hi_k - ordinal);
                for (long long pos = start; pos < end; pos += BK) {
                    const int tile_n = static_cast<int>(min(static_cast<long long>(BK), end - pos));
                    const u64 total_elems = static_cast<u64>(tile_n) * W;
                    if (!is_fresh) {
                        for (u64 i = static_cast<u64>(tid); i < total_elems; i += 128u) {
                            const int j = static_cast<int>(i / W);
                            const u64 c = i % W;
                            const u64 tok = static_cast<u64>(lo + pos + j);
                            const u64 s_idx = tok / slab_rows;
                            const u64 in_s = tok % slab_rows;
                            const auto hk_s = history_key.view_region(s_idx);
                            const auto hv_s = history_value.view_region(s_idx);
                            k_smem[i] = hk_s.at(in_s * hk_s0 + kv_head * hk_s1 + c * hk_s2);
                            v_smem[i] = hv_s.at(in_s * hv_s0 + kv_head * hv_s1 + c * hv_s2);
                        }
                    } else {
                        for (u64 i = static_cast<u64>(tid); i < total_elems; i += 128u) {
                            const int j = static_cast<int>(i / W);
                            const u64 c = i % W;
                            const u64 tok = static_cast<u64>(lo + pos + j);
                            k_smem[i] = element::at<activation::Act>(key,
                                tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1 + c * SEISMIC_KEY_STRIDE_2);
                            v_smem[i] = element::at<activation::Act>(value,
                                tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1 + c * SEISMIC_VALUE_STRIDE_2);
                        }
                    }
                    if (use_rel_smem) {
                        const u64 rp_elems = static_cast<u64>(tile_n) * DR;
                        for (u64 i = static_cast<u64>(tid); i < rp_elems; i += 128u) {
                            const int j = static_cast<int>(i / DR);
                            const u64 k = i % DR;
                            const long long d = (total_keys - 1LL) - (ordinal + pos + static_cast<long long>(j));
                            rp_smem[i] = (d >= 0LL && static_cast<u64>(d) < RE)
                                ? element::at<activation::Act>(rel_proj, static_cast<u64>(d) * rp_s0 + k * rp_s1)
                                : 0.0f;
                        }
                    }
                    __syncthreads();

                    for (int j = 0; j < tile_n; ++j) {
                        const float *kj = k_smem + static_cast<u64>(j) * W;
                        const float *vj = v_smem + static_cast<u64>(j) * W;
                        float k_val[REGS];
                        float v_val[REGS];
#pragma unroll
                        for (int r_i = 0; r_i < REGS; ++r_i) {
                            const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                            k_val[r_i] = c < W ? kj[c] : 0.0f;
                            v_val[r_i] = c < W ? vj[c] : 0.0f;
                        }
                        const float rp_lane = (use_rel_smem && static_cast<u64>(lane) < DR)
                            ? rp_smem[static_cast<u64>(j) * DR + static_cast<u64>(lane)]
                            : 0.0f;
                        const long long d = (total_keys - 1LL) - (ordinal + pos + static_cast<long long>(j));
#pragma unroll
                        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                            if (qi < q_count) {
                                float dot = 0.0f;
#pragma unroll
                                for (int r_i = 0; r_i < REGS; ++r_i)
                                    dot = seismic_fma_rn(q_reg[qi][r_i], k_val[r_i], dot);
                                if (use_rel_smem)
                                    dot = seismic_fma_rn(rq_lane[qi], rp_lane, dot);
                                float score = warp_sum(dot);
                                if (!use_rel_smem) {
                                    const u64 qh = kv_head * G + g_base + static_cast<u64>(warp) + static_cast<u64>(qi) * 4u;
                                    if (DR > 0u) {
                                        const u64 rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0
                                            + qh * SEISMIC_REL_QUERY_STRIDE_1;
                                        score += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                                            rb_base, rq_base, EXT, DR, RE, d, seismic_words_value);
                                    } else if (EXT > 0u && d >= 0LL && static_cast<u64>(d) < EXT) {
                                        const u64 rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        score += rel_bias[rb_base + static_cast<u64>(d) * SEISMIC_REL_BIAS_STRIDE_2];
                                    }
                                }
                                const float next = fmaxf(maximum[qi], score);
                                const float p = expf(score - next);
                                const float carry = expf(maximum[qi] - next);
                                denominator[qi] = seismic_fma_rn(denominator[qi], carry, p);
#pragma unroll
                                for (int r_i = 0; r_i < REGS; ++r_i)
                                    acc[qi][r_i] = seismic_fma_rn(p, v_val[r_i], acc[qi][r_i] * carry);
                                maximum[qi] = next;
                            }
                        }
                    }
                    __syncthreads();
                }
                ordinal += span_len;
            }
        }

#pragma unroll
        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
            if (qi < q_count) {
                const u64 qh = kv_head * G + g_base + static_cast<u64>(warp) + static_cast<u64>(qi) * 4u;
                const u64 slot = (row * (SEISMIC_DIM_KV * G) + qh) * parts + part;
                if (lane == 0) {
                    stats_out[slot * 2] = maximum[qi];
                    stats_out[slot * 2 + 1] = denominator[qi];
                }
#pragma unroll
                for (int r_i = 0; r_i < REGS; ++r_i) {
                    const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                    if (c < W)
                        partials_out[slot * W + c] = acc[qi][r_i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-Core FlashAttention-2 Prefill (M > VERIFY_ROWS, BF16 / F16, W in {64, 128})
// BM = 64 Q rows (4 warps x 16 rows), BN = 64 K/V rows, 2-stage K + 1-stage V
// cp.async pipeline overlapping V and next-K loads with Q@K^T, rel_bias, and softmax.
// ---------------------------------------------------------------------------
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16

__device__ __forceinline__ u32 bf16x2_to_f16x2(u32 v) {
    const float2 f = seismic_unpack_bf16x2(v);
    return seismic_pack_f16x2(f.x, f.y);
}

// Load the 16x16 warp A-fragment of `rel_query` for `DR == 16` into 4 registers
// per thread (matching `mma.sync.aligned.m16n8k16.row.col` A layout:
// {row_a[2t..2t+1], row_b[2t..2t+1], row_a[2t+8..2t+9], row_b[2t+8..2t+9]}).
__device__ __forceinline__ void load_rq_frag16(
    u32 (&rq_frag)[4], const u8 *rel_query,
    u64 row_a, bool valid_a, u64 row_b, bool valid_b, u64 q_head, int t,
    const seismic_words_t &seismic_words_value) {
    const u64 rq_s2 = SEISMIC_REL_QUERY_STRIDE_2;
    const u16 *rq16 = reinterpret_cast<const u16 *>(rel_query);
    auto load_pair = [&](u64 row, bool valid, int k0) -> u32 {
        if (!valid)
            return 0u;
        const u64 base = row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
        if (rq_s2 == 1u && ((base & 1u) == 0u) && ((reinterpret_cast<u64>(rel_query) & 3u) == 0u))
            return __ldg(reinterpret_cast<const u32 *>(rel_query + base * 2u) + (k0 >> 1));
        const u32 lo = static_cast<u32>(rq16[base + static_cast<u64>(k0) * rq_s2]);
        const u32 hi = static_cast<u32>(rq16[base + static_cast<u64>(k0 + 1) * rq_s2]);
        return lo | (hi << 16);
    };
    rq_frag[0] = load_pair(row_a, valid_a, 2 * t);
    rq_frag[1] = load_pair(row_b, valid_b, 2 * t);
    rq_frag[2] = load_pair(row_a, valid_a, 2 * t + 8);
    rq_frag[3] = load_pair(row_b, valid_b, 2 * t + 8);
}

struct MmaOps {
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16
    __device__ static __forceinline__ u32 pair(float lo, float hi) { return seismic_pack_bf16x2(lo, hi); }
    __device__ static __forceinline__ void mma(float (&acc)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_bf16(acc, a, b);
    }
#else
    __device__ static __forceinline__ u32 pair(float lo, float hi) { return seismic_pack_f16x2(lo, hi); }
    __device__ static __forceinline__ void mma(float (&acc)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_f16(acc, a, b);
    }
#endif
};

// One 16x8 MMA step of the tiled relative-position bias for `DR == 16`:
// computes `R_Q[16, 16] @ R_rev[8*M_BLK .. 8*M_BLK+7, 16]^T` (where
// `R_rev[v] = rel_proj[base_d + 15 - v]`, zero-padded outside `[0, RE)`),
// then warp-shuffles the shifted diagonal entries into `sc[N_TILES][4]`.
// Runs in native `Act` (F32 accumulator) even when `USE_ACC_F16` is enabled so
// `rel_proj` and `rel_query` incur zero BF16->F16->F32 conversion overhead.
template <int M_BLK, int N_TILES>
__device__ __forceinline__ void tc_rel_bias_step(
    float (&sc)[N_TILES][4], const u32 (&rq_frag)[4], const u8 *rel_proj,
    u64 RE, long long base_d, int g, int t,
    int lane0, int lane_even, int v_a_base, int v_b_base,
    const seismic_words_t &seismic_words_value) {
    const long long d_hi = (base_d + 15LL) - static_cast<long long>(8 * M_BLK);
    const long long d_lo = d_hi - 7LL;
    if (d_hi < 0LL || d_lo >= static_cast<long long>(RE))
        return;

    const long long d_v = d_hi - static_cast<long long>(g);
    u32 fb[2] = {0u, 0u};
    if (d_v >= 0LL && static_cast<u64>(d_v) < RE) {
        const u32 *rp_row = reinterpret_cast<const u32 *>(
            rel_proj + static_cast<u64>(d_v) * SEISMIC_REL_PROJ_STRIDE_0 * 2u);
        fb[0] = __ldg(rp_row + t);
        fb[1] = __ldg(rp_row + t + 4);
    }

    float bm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    MmaOps::mma(bm, rq_frag, fb);

    if constexpr (M_BLK >= 1) {
        const float a_even = __shfl_sync(0xffffffffu, bm[0], lane_even);
        const float a_odd = __shfl_sync(0xffffffffu, bm[1], lane0);
        const float ra0 = (g & 1) ? a_even : a_odd;
        const float ra1 = (g & 1) ? a_odd : a_even;
        if constexpr (M_BLK <= N_TILES) {
            constexpr int n = M_BLK - 1;
            const int v0 = v_a_base + 8 * n;
            if (v0 >= 8 * M_BLK && v0 < 8 * M_BLK + 8)
                sc[n][0] += ra0;
            if (v0 + 1 >= 8 * M_BLK && v0 + 1 < 8 * M_BLK + 8)
                sc[n][1] += ra1;
        }
        if constexpr (M_BLK >= 2 && M_BLK <= N_TILES + 1) {
            constexpr int n = M_BLK - 2;
            const int v0 = v_a_base + 8 * n;
            if (v0 >= 8 * M_BLK && v0 < 8 * M_BLK + 8)
                sc[n][0] += ra0;
            if (v0 + 1 >= 8 * M_BLK && v0 + 1 < 8 * M_BLK + 8)
                sc[n][1] += ra1;
        }
    }
    if constexpr (M_BLK <= N_TILES) {
        const float b_even = __shfl_sync(0xffffffffu, bm[2], lane_even);
        const float b_odd = __shfl_sync(0xffffffffu, bm[3], lane0);
        const float rb0 = (g & 1) ? b_even : b_odd;
        const float rb1 = (g & 1) ? b_odd : b_even;
        if constexpr (M_BLK <= N_TILES - 1) {
            constexpr int n = M_BLK;
            const int v0 = v_b_base + 8 * n;
            if (v0 >= 8 * M_BLK && v0 < 8 * M_BLK + 8)
                sc[n][2] += rb0;
            if (v0 + 1 >= 8 * M_BLK && v0 + 1 < 8 * M_BLK + 8)
                sc[n][3] += rb1;
        }
        if constexpr (M_BLK >= 1) {
            constexpr int n = M_BLK - 1;
            const int v0 = v_b_base + 8 * n;
            if (v0 >= 8 * M_BLK && v0 < 8 * M_BLK + 8)
                sc[n][2] += rb0;
            if (v0 + 1 >= 8 * M_BLK && v0 + 1 < 8 * M_BLK + 8)
                sc[n][3] += rb1;
        }
    }
}

template <int M_BLK, int MAX_M_BLK, int N_TILES>
__device__ __forceinline__ void tc_rel_bias_steps(
    float (&sc)[N_TILES][4], const u32 (&rq_frag)[4], const u8 *rel_proj,
    u64 RE, long long base_d, int g, int t,
    int lane0, int lane_even, int v_a_base, int v_b_base,
    const seismic_words_t &seismic_words_value) {
    if constexpr (M_BLK < MAX_M_BLK) {
        tc_rel_bias_step<M_BLK, N_TILES>(sc, rq_frag, rel_proj, RE, base_d, g, t,
            lane0, lane_even, v_a_base, v_b_base, seismic_words_value);
        tc_rel_bias_steps<M_BLK + 1, MAX_M_BLK, N_TILES>(sc, rq_frag, rel_proj, RE, base_d, g, t,
            lane0, lane_even, v_a_base, v_b_base, seismic_words_value);
    }
}

template <int ROW_CHUNKS>
__device__ __forceinline__ u32 tc_swizzle(int row, int chunk) {
    constexpr int SWIZZLE = ROW_CHUNKS < 8 ? ROW_CHUNKS : 8;
    return static_cast<u32>(row * ROW_CHUNKS + (chunk ^ (row & (SWIZZLE - 1)))) * 16u;
}

template <int W_CONST, unsigned ACC_F16>
__device__ __forceinline__ void tc_prefill_impl(
    const u8 *query, const u8 *gate, const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const float *sinks, const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    const element::Out<activation::Act> &result_out,
    u8 *shared_raw,
    u64 q_head, u64 kv_head, u64 tile_row0,
    u64 M, u64 R, u64 EXT, u64 DR, u64 RE, u64 U, u64 SK,
    float scale, int gate_function,
    const seismic_words_t &seismic_words_value) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int N_TILES = BN / 8;
    constexpr int K_PV_STEPS = BN / 16;
    constexpr int CHUNKS = W_CONST / 8;
    constexpr int K_STEPS = W_CONST / 16;
    constexpr int OUT_N = W_CONST / 8;
    constexpr int STAGE_TILE_BYTES = BN * W_CONST * 2;
#if __CUDA_ARCH__ >= 800
    constexpr bool USE_ACC_F16 = (ACC_F16 != 0u);
#else
    constexpr bool USE_ACC_F16 = false;
#endif

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const u64 row_a = tile_row0 + static_cast<u64>(warp * 16 + g);
    const u64 row_b = row_a + 8u;
    const bool valid_a = row_a < M;
    const bool valid_b = row_b < M;

    // Load Q fragments directly into registers (zero shared memory for Q).
    // When ACC_F16 == 1, convert Q to F16 and fold `scale` into Q so Q@K^T
    // stays well inside F16 dynamic range without overflow.
    u32 qa[K_STEPS][4];
    const u32 *q_ptr_a = valid_a
        ? reinterpret_cast<const u32 *>(query + (row_a * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1) * 2u)
        : nullptr;
    const u32 *q_ptr_b = valid_b
        ? reinterpret_cast<const u32 *>(query + (row_b * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1) * 2u)
        : nullptr;
#pragma unroll
    for (int step = 0; step < K_STEPS; ++step) {
        const int c0 = step * 8 + t;
        u32 q0 = q_ptr_a ? q_ptr_a[c0] : 0u;
        u32 q1 = q_ptr_b ? q_ptr_b[c0] : 0u;
        u32 q2 = q_ptr_a ? q_ptr_a[c0 + 4] : 0u;
        u32 q3 = q_ptr_b ? q_ptr_b[c0 + 4] : 0u;
        if constexpr (USE_ACC_F16) {
            const float2 f0 = activation::Act::unpack2(q0);
            const float2 f1 = activation::Act::unpack2(q1);
            const float2 f2 = activation::Act::unpack2(q2);
            const float2 f3 = activation::Act::unpack2(q3);
            q0 = seismic_pack_f16x2(f0.x * scale, f0.y * scale);
            q1 = seismic_pack_f16x2(f1.x * scale, f1.y * scale);
            q2 = seismic_pack_f16x2(f2.x * scale, f2.y * scale);
            q3 = seismic_pack_f16x2(f3.x * scale, f3.y * scale);
        }
        qa[step][0] = q0;
        qa[step][1] = q1;
        qa[step][2] = q2;
        qa[step][3] = q3;
    }

    // Cache the warp's 16x16 rel_query A-fragment in 4 registers per thread when
    // DR == 16 (native `Act` for zero-conversion `MmaOps::mma` in rel_bias).
    const bool use_rel_dr16 = DR == 16u && SEISMIC_REL_PROJ_STRIDE_1 == 1u
        && (SEISMIC_REL_PROJ_STRIDE_0 & 1u) == 0u
        && (reinterpret_cast<u64>(rel_proj) & 3u) == 0u;
    u32 rq_frag[4] = {0u, 0u, 0u, 0u};
    if (use_rel_dr16)
        load_rq_frag16(rq_frag, rel_query, row_a, valid_a, row_b, valid_b, q_head, t, seismic_words_value);

    const int total_a = valid_a ? static_cast<int>(count_total_keys(visible, fresh, row_a, R, M, seismic_words_value)) : 0;
    const int total_b = valid_b ? static_cast<int>(count_total_keys(visible, fresh, row_b, R, M, seismic_words_value)) : 0;
    const int rel_limit = (DR > 0u) ? static_cast<int>(RE) : static_cast<int>(EXT);

    float o[OUT_N][4];
#pragma unroll
    for (int n = 0; n < OUT_N; ++n)
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};
    int ord_a = 0;
    int ord_b = 0;

    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    const u64 hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const u64 hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const u64 hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const u64 hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const u64 tile_end = min(tile_row0 + static_cast<u64>(BM), M);

    auto k_stage = [&](int s) -> u8 * { return shared_raw + s * STAGE_TILE_BYTES; };
    auto v_stage = [&]() -> u8 * { return shared_raw + 2 * STAGE_TILE_BYTES; };

    auto stage_plane = [&](u8 *dst, const u8 *fresh_ptr, u64 fresh_s0, u64 fresh_s1,
                           const element::SlabOut<activation::Act> &hist_slab, u64 hist_s0, u64 hist_s1,
                           bool is_fresh, int k_first, int uhi) {
        const u8 *safe_hist = is_fresh ? nullptr : slab::region(hist_slab.reads(), static_cast<u64>(k_first) / slab_rows);
#pragma unroll 4
        for (int idx = tid; idx < BN * CHUNKS; idx += 128) {
            const int r = idx / CHUNKS;
            const int ch = idx % CHUNKS;
            const int tok = k_first + r;
            const bool in_bounds = tok < uhi;
            const u8 *src;
            if (!is_fresh) {
                src = safe_hist;
                if (in_bounds) {
                    const u64 s_idx = static_cast<u64>(tok) / slab_rows;
                    const u64 in_s = static_cast<u64>(tok) % slab_rows;
                    src = slab::region(hist_slab.reads(), s_idx)
                        + (in_s * hist_s0 + kv_head * hist_s1 + static_cast<u64>(ch) * 8u) * 2u;
                }
            } else {
                const u64 safe_tok = in_bounds ? static_cast<u64>(tok) : static_cast<u64>(k_first);
                src = fresh_ptr + (safe_tok * fresh_s0 + kv_head * fresh_s1 + static_cast<u64>(ch) * 8u) * 2u;
            }
            seismic_cp_async_16_zfill(dst + tc_swizzle<CHUNKS>(r, ch), src, in_bounds ? 16u : 0u);
        }
        seismic_cp_async_commit();
    };

    auto convert_tile_bf16_to_f16 = [&](u8 *tile_ptr) {
        uint4 *p4 = reinterpret_cast<uint4 *>(tile_ptr);
#pragma unroll 4
        for (int idx = tid; idx < BN * CHUNKS; idx += 128) {
            uint4 v = p4[idx];
            v.x = bf16x2_to_f16x2(v.x);
            v.y = bf16x2_to_f16x2(v.y);
            v.z = bf16x2_to_f16x2(v.z);
            v.w = bf16x2_to_f16x2(v.w);
            p4[idx] = v;
        }
    };

    float sc[N_TILES][4];

    auto compute_qk_and_softmax = [&](int s, int k_first, int lo_a, int hi_a, int lo_b, int hi_b) {
        const u8 *kt = k_stage(s);

        if constexpr (USE_ACC_F16) {
#if __CUDA_ARCH__ >= 800
            u32 sc_h2[N_TILES][2];
#pragma unroll
            for (int n = 0; n < N_TILES; ++n)
                sc_h2[n][0] = sc_h2[n][1] = 0u;
#pragma unroll
            for (int step = 0; step < K_STEPS; ++step) {
#pragma unroll
                for (int n = 0; n < N_TILES; n += 2) {
                    u32 b4[4];
                    const int kr = 8 * (n + (lane >> 4)) + (lane & 7);
                    const int kch = 2 * step + ((lane >> 3) & 1);
                    seismic_ldmatrix_x4(b4, kt + tc_swizzle<CHUNKS>(kr, kch));
                    const u32 b0[2] = {b4[0], b4[1]};
                    const u32 b1[2] = {b4[2], b4[3]};
                    seismic_mma_m16n8k16_f16_acc16(sc_h2[n], qa[step], b0);
                    seismic_mma_m16n8k16_f16_acc16(sc_h2[n + 1], qa[step], b1);
                }
            }
#pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                const float2 r0 = seismic_unpack_f16x2(sc_h2[n][0]);
                const float2 r1 = seismic_unpack_f16x2(sc_h2[n][1]);
                sc[n][0] = r0.x;
                sc[n][1] = r0.y;
                sc[n][2] = r1.x;
                sc[n][3] = r1.y;
            }
#endif
        } else {
#pragma unroll
            for (int n = 0; n < N_TILES; ++n)
                sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;

#pragma unroll
            for (int step = 0; step < K_STEPS; ++step) {
#pragma unroll
                for (int n = 0; n < N_TILES; n += 2) {
                    u32 b4[4];
                    const int kr = 8 * (n + (lane >> 4)) + (lane & 7);
                    const int kch = 2 * step + ((lane >> 3) & 1);
                    seismic_ldmatrix_x4(b4, kt + tc_swizzle<CHUNKS>(kr, kch));
                    const u32 b0[2] = {b4[0], b4[1]};
                    const u32 b1[2] = {b4[2], b4[3]};
                    MmaOps::mma(sc[n], qa[step], b0);
                    MmaOps::mma(sc[n + 1], qa[step], b1);
                }
            }
        }

        // Bit-exact tile-level all_far check: when every valid key in this tile
        // has distance d >= rel_limit for every row of this warp, rel_bias is
        // identically 0.0f across the entire tile.
        const bool need_rb_a = (rel_limit > 0) && valid_a && (k_first < hi_a) && (k_first + BN > lo_a)
            && (((total_a - 1) - (ord_a + (min(k_first + BN - 1, hi_a - 1) - lo_a))) < rel_limit);
        const bool need_rb_b = (rel_limit > 0) && valid_b && (k_first < hi_b) && (k_first + BN > lo_b)
            && (((total_b - 1) - (ord_b + (min(k_first + BN - 1, hi_b - 1) - lo_b))) < rel_limit);
        const bool warp_need_rb = __any_sync(0xffffffffu, need_rb_a || need_rb_b);

        if constexpr (!USE_ACC_F16) {
#pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                sc[n][0] *= scale;
                sc[n][1] *= scale;
                sc[n][2] *= scale;
                sc[n][3] *= scale;
            }
        }
        if (warp_need_rb) {
            const int base_a = (total_a - 1) - ord_a + lo_a - g;
            const int base_b = (total_b - 1) - ord_b + lo_b - (g + 8);
            const unsigned act_a = __ballot_sync(0xffffffffu, need_rb_a);
            const unsigned act_b = __ballot_sync(0xffffffffu, need_rb_b);
            const int src_lane = (act_a != 0u) ? (__ffs(act_a) - 1) : (__ffs(act_b) - 1);
            const int base_0 = (act_a != 0u)
                ? __shfl_sync(0xffffffffu, base_a, src_lane)
                : __shfl_sync(0xffffffffu, base_b, src_lane);
            const bool warp_contig_d = use_rel_dr16 && __all_sync(0xffffffffu,
                (!need_rb_a || base_a == base_0) && (!need_rb_b || base_b == base_0));

            if (warp_contig_d) {
                const long long base_d = static_cast<long long>(base_0 - k_first);
                const int lane0 = (g << 2) | ((((15 - g) >> 1) + t) & 3);
                const int lane1 = (g << 2) | ((((16 - g) >> 1) + t) & 3);
                const int lane_even = (g & 1) ? lane0 : lane1;
                const int v_a_base = (15 - g) + 2 * t;
                const int v_b_base = (7 - g) + 2 * t;
                tc_rel_bias_steps<0, N_TILES + 2, N_TILES>(sc, rq_frag, rel_proj, RE, base_d, g, t,
                    lane0, lane_even, v_a_base, v_b_base, seismic_words_value);
            } else {
                const u64 rb_base_a = valid_a ? (row_a * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1) : 0u;
                const u64 rb_base_b = valid_b ? (row_b * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1) : 0u;
                const u64 rq_base_a = valid_a ? (row_a * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1) : 0u;
                const u64 rq_base_b = valid_b ? (row_b * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1) : 0u;
#pragma unroll
                for (int n = 0; n < N_TILES; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int key_pos = k_first + 8 * n + 2 * t + e;
                        if (need_rb_a && key_pos >= lo_a && key_pos < hi_a) {
                            const long long d = static_cast<long long>((total_a - 1) - (ord_a + (key_pos - lo_a)));
                            sc[n][e] += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                                rb_base_a, rq_base_a, EXT, DR, RE, d, seismic_words_value);
                        }
                        if (need_rb_b && key_pos >= lo_b && key_pos < hi_b) {
                            const long long d = static_cast<long long>((total_b - 1) - (ord_b + (key_pos - lo_b)));
                            sc[n][2 + e] += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                                rb_base_b, rq_base_b, EXT, DR, RE, d, seismic_words_value);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key_pos = k_first + 8 * n + 2 * t + e;
                sc[n][e] = (valid_a && key_pos >= lo_a && key_pos < hi_a) ? (sc[n][e] * LOG2E) : NEG_INF;
                sc[n][2 + e] = (valid_b && key_pos >= lo_b && key_pos < hi_b) ? (sc[n][2 + e] * LOG2E) : NEG_INF;
            }
        }

        // Online softmax for both halves (always FP32).
        float carry[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float row_max = maximum[half];
#pragma unroll
            for (int n = 0; n < N_TILES; ++n)
                row_max = fmaxf(row_max, fmaxf(sc[n][2 * half], sc[n][2 * half + 1]));
            row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 1));
            row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 2));
            const bool seen = row_max > -1e30f;
            const float base = seen ? row_max : 0.0f;
            carry[half] = (seen && maximum[half] > -1e30f) ? seismic_ex2_approx(maximum[half] - base) : 0.0f;
            maximum[half] = row_max;
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                const float s0 = sc[n][2 * half];
                const float s1 = sc[n][2 * half + 1];
                const float p0 = seismic_ex2_approx(s0 - base);
                const float p1 = seismic_ex2_approx(s1 - base);
                sc[n][half] = __uint_as_float(USE_ACC_F16 ? seismic_pack_f16x2(p0, p1) : MmaOps::pair(p0, p1));
                sum += p0 + p1;
            }
            denominator[half] = __fmaf_rn(denominator[half], carry[half], sum);
        }

#pragma unroll
        for (int n = 0; n < OUT_N; ++n) {
            o[n][0] *= carry[0];
            o[n][1] *= carry[0];
            o[n][2] *= carry[1];
            o[n][3] *= carry[1];
        }
    };

    auto compute_pv = [&]() {
        const u8 *vt = v_stage();
        if constexpr (USE_ACC_F16) {
#if __CUDA_ARCH__ >= 800
            constexpr int HALF_N = (OUT_N >= 8) ? 8 : OUT_N;
#pragma unroll
            for (int n_base = 0; n_base < OUT_N; n_base += HALF_N) {
                u32 pv[HALF_N][2];
#pragma unroll
                for (int ni = 0; ni < HALF_N; ++ni)
                    pv[ni][0] = pv[ni][1] = 0u;
#pragma unroll
                for (int step = 0; step < K_PV_STEPS; ++step) {
                    const u32 p[4] = {
                        __float_as_uint(sc[2 * step][0]),
                        __float_as_uint(sc[2 * step][1]),
                        __float_as_uint(sc[2 * step + 1][0]),
                        __float_as_uint(sc[2 * step + 1][1]),
                    };
                    const int vr = 16 * step + (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
                    for (int ni = 0; ni < HALF_N; ni += 2) {
                        const int vch = (n_base + ni) + (lane >> 4);
                        u32 b4[4];
                        seismic_ldmatrix_x4_trans(b4, vt + tc_swizzle<CHUNKS>(vr, vch));
                        const u32 b0[2] = {b4[0], b4[1]};
                        const u32 b1[2] = {b4[2], b4[3]};
                        seismic_mma_m16n8k16_f16_acc16(pv[ni], p, b0);
                        seismic_mma_m16n8k16_f16_acc16(pv[ni + 1], p, b1);
                    }
                }
#pragma unroll
                for (int ni = 0; ni < HALF_N; ++ni) {
                    const float2 d0 = seismic_unpack_f16x2(pv[ni][0]);
                    const float2 d1 = seismic_unpack_f16x2(pv[ni][1]);
                    o[n_base + ni][0] += d0.x;
                    o[n_base + ni][1] += d0.y;
                    o[n_base + ni][2] += d1.x;
                    o[n_base + ni][3] += d1.y;
                }
            }
#endif
        } else {
#pragma unroll
            for (int step = 0; step < K_PV_STEPS; ++step) {
                const u32 p[4] = {
                    __float_as_uint(sc[2 * step][0]),
                    __float_as_uint(sc[2 * step][1]),
                    __float_as_uint(sc[2 * step + 1][0]),
                    __float_as_uint(sc[2 * step + 1][1]),
                };
#pragma unroll
                for (int n = 0; n < OUT_N; n += 2) {
                    u32 b4[4];
                    const int vr = 16 * step + (lane & 7) + 8 * ((lane >> 3) & 1);
                    const int vch = n + (lane >> 4);
                    seismic_ldmatrix_x4_trans(b4, vt + tc_swizzle<CHUNKS>(vr, vch));
                    const u32 b0[2] = {b4[0], b4[1]};
                    const u32 b1[2] = {b4[2], b4[3]};
                    MmaOps::mma(o[n], p, b0);
                    MmaOps::mma(o[n + 1], p, b1);
                }
            }
        }
    };

    // Iterate over history spans + fresh span (index R).
    // Reuse shared_raw[0..16) for span union bounds before stage_plane writes it.
    int *s_span_lo = reinterpret_cast<int *>(shared_raw);
    int *s_span_hi = s_span_lo + 2;
    for (u64 span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        // Parallel 64-row union bounds across warps 0..1 (1 global load per thread).
        if (tid < BM) {
            const u64 r = tile_row0 + static_cast<u64>(tid);
            int r_lo = 0x7fffffff;
            int r_hi = -1;
            if (r < tile_end) {
                int lo, hi;
                if (!is_fresh) {
                    lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                    hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                        + SEISMIC_VISIBLE_STRIDE_2];
                } else {
                    lo = fresh[r * SEISMIC_FRESH_STRIDE_0];
                    hi = fresh[r * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                    if (hi > static_cast<int>(M)) hi = static_cast<int>(M);
                }
                if (hi > lo && lo >= 0) {
                    r_lo = lo;
                    r_hi = hi;
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                r_lo = min(r_lo, __shfl_xor_sync(0xffffffffu, r_lo, offset));
                r_hi = max(r_hi, __shfl_xor_sync(0xffffffffu, r_hi, offset));
            }
            if (lane == 0) {
                s_span_lo[warp] = r_lo;
                s_span_hi[warp] = r_hi;
            }
        }
        __syncthreads();
        const int ulo = min(s_span_lo[0], s_span_lo[1]);
        const int uhi = max(s_span_hi[0], s_span_hi[1]);
        __syncthreads();

        int lo_a = 0, hi_a = 0, lo_b = 0, hi_b = 0;
        if (valid_a) {
            const int lo = !is_fresh
                ? visible[row_a * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row_a * SEISMIC_FRESH_STRIDE_0];
            int hi = !is_fresh
                ? visible[row_a * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row_a * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > static_cast<int>(M)) hi = static_cast<int>(M);
            if (hi > lo && lo >= 0) { lo_a = lo; hi_a = hi; }
        }
        if (valid_b) {
            const int lo = !is_fresh
                ? visible[row_b * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row_b * SEISMIC_FRESH_STRIDE_0];
            int hi = !is_fresh
                ? visible[row_b * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row_b * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > static_cast<int>(M)) hi = static_cast<int>(M);
            if (hi > lo && lo >= 0) { lo_b = lo; hi_b = hi; }
        }

        if (uhi > ulo) {
            const int num_tiles = (uhi - ulo + BN - 1) / BN;
            stage_plane(k_stage(0), key, SEISMIC_KEY_STRIDE_0, SEISMIC_KEY_STRIDE_1,
                history_key, hk_s0, hk_s1, is_fresh, ulo, uhi);

            for (int ti = 0; ti < num_tiles; ++ti) {
                const int cur = ti & 1;
                const int nxt = cur ^ 1;
                const int k_first = ulo + ti * BN;
                seismic_cp_async_wait<0>();
                __syncthreads();
                stage_plane(v_stage(), value, SEISMIC_VALUE_STRIDE_0, SEISMIC_VALUE_STRIDE_1,
                    history_value, hv_s0, hv_s1, is_fresh, k_first, uhi);
                if (ti + 1 < num_tiles) {
                    stage_plane(k_stage(nxt), key, SEISMIC_KEY_STRIDE_0, SEISMIC_KEY_STRIDE_1,
                        history_key, hk_s0, hk_s1, is_fresh, k_first + BN, uhi);
                }
                if constexpr (USE_ACC_F16 && ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16) {
                    convert_tile_bf16_to_f16(k_stage(cur));
                    __syncthreads();
                }
                compute_qk_and_softmax(cur, k_first, lo_a, hi_a, lo_b, hi_b);
                if (ti + 1 < num_tiles)
                    seismic_cp_async_wait<1>();
                else
                    seismic_cp_async_wait<0>();
                __syncthreads();
                if constexpr (USE_ACC_F16 && ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16) {
                    convert_tile_bf16_to_f16(v_stage());
                    __syncthreads();
                }
                compute_pv();
            }
            __syncthreads();
        }
        ord_a += (hi_a - lo_a);
        ord_b += (hi_b - lo_b);
    }

    // Epilogue: 4-way reduce denominator across t = 0..3, fold sinks, apply gate, store.
    auto store_half = [&](int half, u64 row, bool valid) {
        if (!valid) return;
        float total = denominator[half];
        total += seismic_shfl_xor_f32(total, 1);
        total += seismic_shfl_xor_f32(total, 2);
        float m_val = maximum[half];
        float rescale = 1.0f;
        if (SK > 0u) {
            const float sink_log2 = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1] * LOG2E;
            if (sink_log2 > m_val) {
                rescale = (m_val > -1e30f) ? exp2f(m_val - sink_log2) : 0.0f;
                total = total * rescale + 1.0f;
            } else if (m_val > -1e30f) {
                total += exp2f(sink_log2 - m_val);
            }
        }
        const float inv_denom = rescale / fmaxf(total, 1e-30f);
        const auto result = result_out.offset(
            row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1);
        const u64 g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
#pragma unroll
        for (int n = 0; n < OUT_N; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const u64 c = static_cast<u64>(8 * n + 2 * t + e);
                float val = o[n][2 * half + e] * inv_denom;
                if (U > 0u) {
                    const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                    val = gated_column(val, gv, gate_function);
                }
                result.put(c * SEISMIC_RESULT_0_STRIDE_2, val);
            }
        }
    };
    store_half(0, row_a, valid_a);
    store_half(1, row_b, valid_b);
}

// ---------------------------------------------------------------------------
// Shared-KV Tensor-Core Split-K Verify (2 <= M <= VERIFY_ROWS, W == 128,
// BF16 / F16).
// 1 CTA = (kv_head, part, q_tile), 4 warps = 128 threads, BM = 32, BN = 32.
// Warps split BM=32 into 2 M-tiles of 16 (w_m = warp & 1) and BN=32 into 2
// K/V halves of 16 (w_k = warp >> 1), with a 2-stage cp.async pipeline and
// a single end-of-partition merge between w_k=0 and w_k=1 before writing to
// partials_out / stats_out.
// ---------------------------------------------------------------------------
template <int W_CONST>
__device__ __forceinline__ void tc_verify_partial_impl(
    const u8 *query, const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    float *partials_out, float *stats_out,
    u8 *shared_raw,
    u64 kv_head, u64 part, u64 q_start, u64 q_end,
    u64 row_first, u64 row_last,
    u64 M, u64 G, u64 R, u64 EXT, u64 DR, u64 RE, u64 parts,
    float scale,
    const seismic_words_t &seismic_words_value) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int CHUNKS = W_CONST / 8;
    constexpr int K_STEPS = W_CONST / 16;
    constexpr int OUT_N = W_CONST / 8;
    constexpr int STAGE_TILE_BYTES = BN * W_CONST * 2;
    constexpr int STAGE_BYTES = 2 * STAGE_TILE_BYTES;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int w_m = warp & 1;
    const int w_k = warp >> 1;

    const u64 q_idx_a = q_start + static_cast<u64>(w_m * 16 + g);
    const u64 q_idx_b = q_idx_a + 8u;
    const bool valid_a = q_idx_a < q_end;
    const bool valid_b = q_idx_b < q_end;
    const u64 row_a = valid_a ? (q_idx_a / G) : 0u;
    const u64 q_head_a = valid_a ? (kv_head * G + (q_idx_a % G)) : 0u;
    const u64 row_b = valid_b ? (q_idx_b / G) : 0u;
    const u64 q_head_b = valid_b ? (kv_head * G + (q_idx_b % G)) : 0u;

    // Compute total union key length across rows in this tile to partition split-K disjointly.
    long long u_total = 0LL;
    for (u64 span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long long ulo = 0x7fffffffLL, uhi = -1LL;
        for (u64 r = row_first; r <= row_last; ++r) {
            long long lo, hi;
            if (!is_fresh) {
                lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                    + SEISMIC_VISIBLE_STRIDE_2];
            } else {
                lo = fresh[r * SEISMIC_FRESH_STRIDE_0];
                hi = fresh[r * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                if (hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
            }
            if (hi > lo && lo >= 0) {
                if (lo < ulo) ulo = lo;
                if (hi > uhi) uhi = hi;
            }
        }
        if (uhi > ulo)
            u_total += (uhi - ulo);
    }

    long long chunk = ((u_total + static_cast<long long>(parts) - 1LL) / static_cast<long long>(parts)
        + static_cast<long long>(BN) - 1LL) & ~(static_cast<long long>(BN) - 1LL);
    if (chunk < static_cast<long long>(BN))
        chunk = static_cast<long long>(BN);
    const long long part_lo = static_cast<long long>(part) * chunk;
    const long long part_hi = min(part_lo + chunk, u_total);

    if (part_lo >= part_hi) {
        if (w_k == 0 && t == 0) {
            const float neg_inf = -__int_as_float(0x7f800000);
            if (valid_a) {
                const u64 slot = (row_a * (SEISMIC_DIM_KV * G) + q_head_a) * parts + part;
                stats_out[slot * 2] = neg_inf;
                stats_out[slot * 2 + 1] = 0.0f;
            }
            if (valid_b) {
                const u64 slot = (row_b * (SEISMIC_DIM_KV * G) + q_head_b) * parts + part;
                stats_out[slot * 2] = neg_inf;
                stats_out[slot * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // Load Q fragments directly into registers (zero shared memory for Q).
    u32 qa[K_STEPS][4];
    const u32 *q_ptr_a = valid_a
        ? reinterpret_cast<const u32 *>(query + (row_a * SEISMIC_QUERY_STRIDE_0 + q_head_a * SEISMIC_QUERY_STRIDE_1) * 2u)
        : nullptr;
    const u32 *q_ptr_b = valid_b
        ? reinterpret_cast<const u32 *>(query + (row_b * SEISMIC_QUERY_STRIDE_0 + q_head_b * SEISMIC_QUERY_STRIDE_1) * 2u)
        : nullptr;
#pragma unroll
    for (int step = 0; step < K_STEPS; ++step) {
        const int c0 = step * 8 + t;
        qa[step][0] = q_ptr_a ? q_ptr_a[c0] : 0u;
        qa[step][1] = q_ptr_b ? q_ptr_b[c0] : 0u;
        qa[step][2] = q_ptr_a ? q_ptr_a[c0 + 4] : 0u;
        qa[step][3] = q_ptr_b ? q_ptr_b[c0 + 4] : 0u;
    }

    // Cache rel_query for row_a and row_b in registers when DR <= MAX_RQ_REGS.
    float rq_a[MAX_RQ_REGS];
    float rq_b[MAX_RQ_REGS];
    const bool rq_cached = (DR > 0u && DR <= static_cast<u64>(MAX_RQ_REGS));
    if (rq_cached) {
        if (valid_a) load_rq_reg(rq_a, rel_query, row_a, q_head_a, DR, seismic_words_value);
        if (valid_b) load_rq_reg(rq_b, rel_query, row_b, q_head_b, DR, seismic_words_value);
    }

    const long long total_a = valid_a ? count_total_keys(visible, fresh, row_a, R, M, seismic_words_value) : 0LL;
    const long long total_b = valid_b ? count_total_keys(visible, fresh, row_b, R, M, seismic_words_value) : 0LL;
    const u64 rb_base_a = valid_a ? (row_a * SEISMIC_REL_BIAS_STRIDE_0 + q_head_a * SEISMIC_REL_BIAS_STRIDE_1) : 0u;
    const u64 rb_base_b = valid_b ? (row_b * SEISMIC_REL_BIAS_STRIDE_0 + q_head_b * SEISMIC_REL_BIAS_STRIDE_1) : 0u;
    const u64 rq_base_a = valid_a ? (row_a * SEISMIC_REL_QUERY_STRIDE_0 + q_head_a * SEISMIC_REL_QUERY_STRIDE_1) : 0u;
    const u64 rq_base_b = valid_b ? (row_b * SEISMIC_REL_QUERY_STRIDE_0 + q_head_b * SEISMIC_REL_QUERY_STRIDE_1) : 0u;

    float o[OUT_N][4];
#pragma unroll
    for (int n = 0; n < OUT_N; ++n)
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};
    long long u_ord = 0LL;
    long long ord_a = 0LL;
    long long ord_b = 0LL;

    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    const u64 hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const u64 hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const u64 hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const u64 hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;

    auto k_stage = [&](int s) -> u8 * { return shared_raw + s * STAGE_BYTES; };
    auto v_stage = [&](int s) -> u8 * { return shared_raw + s * STAGE_BYTES + STAGE_TILE_BYTES; };

    auto stage_history_tile = [&](int s, long long k_first, long long span_hi) {
        u8 *kt = k_stage(s);
        u8 *vt = v_stage(s);
        const u8 *safe_k = slab::region(history_key.reads(), static_cast<u64>(k_first) / slab_rows);
        const u8 *safe_v = slab::region(history_value.reads(), static_cast<u64>(k_first) / slab_rows);
        for (int idx = tid; idx < BN * CHUNKS; idx += 128) {
            const int r = idx / CHUNKS;
            const int ch = idx % CHUNKS;
            const long long tok = k_first + r;
            const bool in_bounds = tok < span_hi;
            const u8 *src_k = safe_k;
            const u8 *src_v = safe_v;
            if (in_bounds) {
                const u64 s_idx = static_cast<u64>(tok) / slab_rows;
                const u64 in_s = static_cast<u64>(tok) % slab_rows;
                src_k = slab::region(history_key.reads(), s_idx) + (in_s * hk_s0 + kv_head * hk_s1 + static_cast<u64>(ch) * 8u) * 2u;
                src_v = slab::region(history_value.reads(), s_idx) + (in_s * hv_s0 + kv_head * hv_s1 + static_cast<u64>(ch) * 8u) * 2u;
            }
            const u32 off = tc_swizzle<CHUNKS>(r, ch);
            seismic_cp_async_16_zfill(kt + off, src_k, in_bounds ? 16u : 0u);
            seismic_cp_async_16_zfill(vt + off, src_v, in_bounds ? 16u : 0u);
        }
        seismic_cp_async_commit();
    };

    auto stage_fresh_tile = [&](int s, long long k_first, long long span_hi) {
        u8 *kt = k_stage(s);
        u8 *vt = v_stage(s);
        for (int idx = tid; idx < BN * CHUNKS; idx += 128) {
            const int r = idx / CHUNKS;
            const int ch = idx % CHUNKS;
            const long long tok = k_first + r;
            const bool in_bounds = tok < span_hi;
            const u64 safe_tok = in_bounds ? static_cast<u64>(tok) : static_cast<u64>(k_first);
            const u8 *src_k = key + (safe_tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1 + static_cast<u64>(ch) * 8u) * 2u;
            const u8 *src_v = value + (safe_tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1 + static_cast<u64>(ch) * 8u) * 2u;
            const u32 off = tc_swizzle<CHUNKS>(r, ch);
            seismic_cp_async_16_zfill(kt + off, src_k, in_bounds ? 16u : 0u);
            seismic_cp_async_16_zfill(vt + off, src_v, in_bounds ? 16u : 0u);
        }
        seismic_cp_async_commit();
    };

    auto compute_tile = [&](int s, long long k_first, long long span_hi,
                            long long lo_a, long long hi_a, long long lo_b, long long hi_b) {
        if (k_first + static_cast<long long>(w_k * 16) >= span_hi)
            return;
        const u8 *kt = k_stage(s);
        const u8 *vt = v_stage(s);
        float sc[2][4];
        sc[0][0] = sc[0][1] = sc[0][2] = sc[0][3] = 0.0f;
        sc[1][0] = sc[1][1] = sc[1][2] = sc[1][3] = 0.0f;

        const int n_base = w_k * 2;
#pragma unroll
        for (int step = 0; step < K_STEPS; ++step) {
            u32 b4[4];
            const int kr = 8 * (n_base + (lane >> 4)) + (lane & 7);
            const int kch = 2 * step + ((lane >> 3) & 1);
            seismic_ldmatrix_x4(b4, kt + tc_swizzle<CHUNKS>(kr, kch));
            const u32 b0[2] = {b4[0], b4[1]};
            const u32 b1[2] = {b4[2], b4[3]};
            MmaOps::mma(sc[0], qa[step], b0);
            MmaOps::mma(sc[1], qa[step], b1);
        }

        // Apply scale, exact per-row causal/span mask, and relative-position bias in log2 domain.
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const long long key_pos = k_first + static_cast<long long>(w_k * 16 + 8 * n + 2 * t + e);
                if (valid_a && key_pos < span_hi && key_pos >= lo_a && key_pos < hi_a) {
                    float val = sc[n][e] * scale;
                    const long long d = (total_a - 1LL) - (ord_a + (key_pos - lo_a));
                    val += eval_rel_bias_cached(rq_a, rq_cached, rel_query, rel_proj, rel_bias,
                        rb_base_a, rq_base_a, EXT, DR, RE, d, seismic_words_value);
                    sc[n][e] = val * LOG2E;
                } else {
                    sc[n][e] = NEG_INF;
                }
                if (valid_b && key_pos < span_hi && key_pos >= lo_b && key_pos < hi_b) {
                    float val = sc[n][2 + e] * scale;
                    const long long d = (total_b - 1LL) - (ord_b + (key_pos - lo_b));
                    val += eval_rel_bias_cached(rq_b, rq_cached, rel_query, rel_proj, rel_bias,
                        rb_base_b, rq_base_b, EXT, DR, RE, d, seismic_words_value);
                    sc[n][2 + e] = val * LOG2E;
                } else {
                    sc[n][2 + e] = NEG_INF;
                }
            }
        }

        // Online softmax for both halves.
        float carry[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float row_max = maximum[half];
#pragma unroll
            for (int n = 0; n < 2; ++n)
                row_max = fmaxf(row_max, fmaxf(sc[n][2 * half], sc[n][2 * half + 1]));
            row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 1));
            row_max = fmaxf(row_max, seismic_shfl_xor_f32(row_max, 2));
            const bool seen = row_max > -1e30f;
            const float base = seen ? row_max : 0.0f;
            carry[half] = (seen && maximum[half] > -1e30f) ? seismic_ex2_approx(maximum[half] - base) : 0.0f;
            maximum[half] = row_max;
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float s0 = sc[n][2 * half];
                const float s1 = sc[n][2 * half + 1];
                const float p0 = (seen && s0 > -1e30f) ? seismic_ex2_approx(s0 - base) : 0.0f;
                const float p1 = (seen && s1 > -1e30f) ? seismic_ex2_approx(s1 - base) : 0.0f;
                sc[n][2 * half] = p0;
                sc[n][2 * half + 1] = p1;
                sum += p0 + p1;
            }
            denominator[half] = __fmaf_rn(denominator[half], carry[half], sum);
        }

#pragma unroll
        for (int n = 0; n < OUT_N; ++n) {
            o[n][0] *= carry[0];
            o[n][1] *= carry[0];
            o[n][2] *= carry[1];
            o[n][3] *= carry[1];
        }

        // O += P @ V (this warp's 16 K/V rows).
        const u32 p[4] = {
            MmaOps::pair(sc[0][0], sc[0][1]),
            MmaOps::pair(sc[0][2], sc[0][3]),
            MmaOps::pair(sc[1][0], sc[1][1]),
            MmaOps::pair(sc[1][2], sc[1][3]),
        };
#pragma unroll
        for (int n = 0; n < OUT_N; n += 2) {
            u32 b4[4];
            const int vr = 16 * w_k + (lane & 7) + 8 * ((lane >> 3) & 1);
            const int vch = n + (lane >> 4);
            seismic_ldmatrix_x4_trans(b4, vt + tc_swizzle<CHUNKS>(vr, vch));
            const u32 b0[2] = {b4[0], b4[1]};
            const u32 b1[2] = {b4[2], b4[3]};
            MmaOps::mma(o[n], p, b0);
            MmaOps::mma(o[n + 1], p, b1);
        }
    };

    // Iterate over history spans + fresh span (index R).
    for (u64 span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long long ulo = 0x7fffffffLL, uhi = -1LL;
        for (u64 r = row_first; r <= row_last; ++r) {
            long long lo, hi;
            if (!is_fresh) {
                lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                    + SEISMIC_VISIBLE_STRIDE_2];
            } else {
                lo = fresh[r * SEISMIC_FRESH_STRIDE_0];
                hi = fresh[r * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                if (hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
            }
            if (hi > lo && lo >= 0) {
                if (lo < ulo) ulo = lo;
                if (hi > uhi) uhi = hi;
            }
        }

        long long lo_a = 0LL, hi_a = 0LL, lo_b = 0LL, hi_b = 0LL;
        if (valid_a) {
            const long long lo = !is_fresh
                ? visible[row_a * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row_a * SEISMIC_FRESH_STRIDE_0];
            long long hi = !is_fresh
                ? visible[row_a * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row_a * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
            if (hi > lo && lo >= 0) { lo_a = lo; hi_a = hi; }
        }
        if (valid_b) {
            const long long lo = !is_fresh
                ? visible[row_b * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row_b * SEISMIC_FRESH_STRIDE_0];
            long long hi = !is_fresh
                ? visible[row_b * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row_b * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
            if (hi > lo && lo >= 0) { lo_b = lo; hi_b = hi; }
        }

        if (uhi > ulo) {
            const long long u_len = uhi - ulo;
            const long long start = max(0LL, part_lo - u_ord);
            const long long end = min(u_len, part_hi - u_ord);
            if (start < end) {
                const long long span_lo = ulo + start;
                const long long span_hi = ulo + end;
                const long long num_tiles = (span_hi - span_lo + BN - 1) / BN;
                if (!is_fresh)
                    stage_history_tile(0, span_lo, span_hi);
                else
                    stage_fresh_tile(0, span_lo, span_hi);

                for (long long ti = 0; ti < num_tiles; ++ti) {
                    const int cur = static_cast<int>(ti & 1LL);
                    const int nxt = cur ^ 1;
                    if (ti + 1 < num_tiles) {
                        const long long next_first = span_lo + (ti + 1) * BN;
                        if (!is_fresh)
                            stage_history_tile(nxt, next_first, span_hi);
                        else
                            stage_fresh_tile(nxt, next_first, span_hi);
                        seismic_cp_async_wait<1>();
                    } else {
                        seismic_cp_async_wait<0>();
                    }
                    __syncthreads();
                    compute_tile(cur, span_lo + ti * BN, span_hi, lo_a, hi_a, lo_b, hi_b);
                    __syncthreads();
                }
            }
            u_ord += u_len;
        }
        ord_a += (hi_a - lo_a);
        ord_b += (hi_b - lo_b);
    }

    // Reduce each warp's 4-way split denominator across t = 0..3.
    float denom[2] = {denominator[0], denominator[1]};
    denom[0] += seismic_shfl_xor_f32(denom[0], 1);
    denom[0] += seismic_shfl_xor_f32(denom[0], 2);
    denom[1] += seismic_shfl_xor_f32(denom[1], 1);
    denom[1] += seismic_shfl_xor_f32(denom[1], 2);

    // End-of-partition 2-way merge between w_k=1 and w_k=0 via shared_raw (16640 <= 32768 bytes).
    float *merge_o = reinterpret_cast<float *>(shared_raw);
    float *merge_ml = merge_o + BM * W_CONST;
    if (w_k == 1) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const bool valid = (half == 0) ? valid_a : valid_b;
            if (!valid) continue;
            const int local_row = w_m * 16 + g + half * 8;
            if (t == 0) {
                merge_ml[local_row * 2] = maximum[half];
                merge_ml[local_row * 2 + 1] = denom[half];
            }
            if (denom[half] > 0.0f) {
                float *dst = merge_o + local_row * W_CONST;
#pragma unroll
                for (int n = 0; n < OUT_N; ++n) {
                    const int c0 = 8 * n + 2 * t;
                    *reinterpret_cast<float2 *>(dst + c0) = make_float2(
                        o[n][2 * half], o[n][2 * half + 1]);
                }
            }
        }
    }
    __syncthreads();

    if (w_k == 0) {
        const float neg_inf = -__int_as_float(0x7f800000);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const bool valid = (half == 0) ? valid_a : valid_b;
            if (!valid) continue;
            const int local_row = w_m * 16 + g + half * 8;
            const u64 row = (half == 0) ? row_a : row_b;
            const u64 qh = (half == 0) ? q_head_a : q_head_b;
            const u64 slot = (row * (SEISMIC_DIM_KV * G) + qh) * parts + part;
            const float m0 = maximum[half];
            const float l0 = denom[half];
            const float m1 = merge_ml[local_row * 2];
            const float l1 = merge_ml[local_row * 2 + 1];
            if (l0 == 0.0f && l1 == 0.0f) {
                if (t == 0) {
                    stats_out[slot * 2] = neg_inf;
                    stats_out[slot * 2 + 1] = 0.0f;
                }
                continue;
            }
            const float m = (l0 > 0.0f && l1 > 0.0f) ? fmaxf(m0, m1) : ((l0 > 0.0f) ? m0 : m1);
            const float w0 = (l0 > 0.0f) ? exp2f(m0 - m) : 0.0f;
            const float w1 = (l1 > 0.0f) ? exp2f(m1 - m) : 0.0f;
            const float l = __fmaf_rn(l0, w0, l1 * w1);
            if (t == 0) {
                stats_out[slot * 2] = m * LN2;
                stats_out[slot * 2 + 1] = l;
            }
            const float *src1 = merge_o + local_row * W_CONST;
            float *p_dst = partials_out + slot * W_CONST;
#pragma unroll
            for (int n = 0; n < OUT_N; ++n) {
                const int c0 = 8 * n + 2 * t;
                float v0 = o[n][2 * half] * w0;
                float v1 = o[n][2 * half + 1] * w0;
                if (l1 > 0.0f) {
                    const float2 o1 = *reinterpret_cast<const float2 *>(src1 + c0);
                    v0 = __fmaf_rn(o1.x, w1, v0);
                    v1 = __fmaf_rn(o1.y, w1, v1);
                }
                *reinterpret_cast<float2 *>(p_dst + c0) = make_float2(v0, v1);
            }
        }
    }
}
#endif // BF16 || F16

} // namespace rel_bias_attn

#ifdef SEISMIC_FORMING_ATTENTION_REL_BIAS_PARTIAL_VERIFY
extern "C" __launch_bounds__(128) __global__ void attention_rel_bias_partial_verify(SEISMIC_KERNEL_PARAMS) {
    using rel_bias_attn::u64;
    using rel_bias_attn::u8;
    const u64 kv_head = blockIdx.x;
    const u64 part = blockIdx.y;
    const u64 q_tile = blockIdx.z;
    const u64 M = SEISMIC_DIM_M;
    const u64 G = SEISMIC_DIM_G;
    const u64 W = SEISMIC_DIM_W;
    const u64 R = SEISMIC_DIM_R;
    const u64 EXT = SEISMIC_DIM_EXT;
    const u64 DR = SEISMIC_DIM_DR;
    const u64 RE = SEISMIC_DIM_RE;
    const u64 parts = rel_bias_attn::split_parts(M);
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE);

    seismic_dependency_start();

    const u8 *query = SEISMIC_PTR(SEISMIC_BUFFER_QUERY);
    const u8 *key = SEISMIC_PTR(SEISMIC_BUFFER_KEY);
    const u8 *value = SEISMIC_PTR(SEISMIC_BUFFER_VALUE);
    const float *rel_bias = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_REL_BIAS));
    const u8 *rel_query = SEISMIC_PTR(SEISMIC_BUFFER_REL_QUERY);
    const u8 *rel_proj = SEISMIC_PTR(SEISMIC_BUFFER_REL_PROJ);
    const int *visible = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE));
    const int *fresh = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FRESH));
    const int *destinations = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS));
    const auto history_key = SEISMIC_OUT_HISTORY_KEY;
    const auto history_value = SEISMIC_OUT_HISTORY_VALUE;
    float *partials_out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    float *stats_out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS));

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    if (part == 0u && q_tile == 0u) {
        for (u64 r = static_cast<u64>(warp); r < M; r += 4u) {
            rel_bias_attn::append_kv_warp(key, value, destinations, history_key, history_value,
                r, kv_head, W, lane, seismic_words_value);
        }
    }

    const u64 total_q = M * G;
    const u64 q_start = q_tile * 32u;
    const u64 q_end = min(q_start + 32u, total_q);
    if (q_start >= q_end)
        return;

    const u64 row_first = q_start / G;
    const u64 row_last = (q_end - 1u) / G;

    extern __shared__ __align__(16) u8 smem_raw[];
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool fast_kv = (W == 128u && rel_bias_attn::kv_unit_aligned(key, value, seismic_words_value));
    const bool fast_tc = fast_kv && rel_bias_attn::query_unit_aligned(query, seismic_words_value);
    if (fast_tc) {
        // Verify every non-empty history span across r in row_first..=row_last overlaps
        // (max_lo <= min_hi), guaranteeing [ulo, uhi) has no unallocated slab gaps.
        bool shared_prefix = true;
        for (u64 span = 0; span < R; ++span) {
            long long max_lo = -1LL;
            long long min_hi = 0x7fffffffLL;
            bool any = false;
            for (u64 r = row_first; r <= row_last; ++r) {
                const long long lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                const long long hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                    + SEISMIC_VISIBLE_STRIDE_2];
                if (hi > lo && lo >= 0) {
                    if (!any) {
                        max_lo = lo;
                        min_hi = hi;
                        any = true;
                    } else {
                        if (lo > max_lo) max_lo = lo;
                        if (hi < min_hi) min_hi = hi;
                    }
                }
            }
            if (any && max_lo >= min_hi) {
                shared_prefix = false;
                break;
            }
        }
        if (shared_prefix) {
            rel_bias_attn::tc_verify_partial_impl<128>(
                query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
                history_key, history_value, partials_out, stats_out, smem_raw,
                kv_head, part, q_start, q_end, row_first, row_last,
                M, G, R, EXT, DR, RE, parts, scale, seismic_words_value);
            return;
        }
    }
    if (fast_kv) {
        for (u64 r = row_first; r <= row_last; ++r) {
            const u64 g_lo = (r == row_first) ? (q_start - r * G) : 0u;
            const u64 g_hi = (r == row_last) ? (q_end - r * G) : G;
            rel_bias_attn::grouped_partial_128_fast<4>(
                query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
                history_key, history_value, partials_out, stats_out, smem_raw,
                kv_head, part, r, M, G, g_lo, g_hi, R, EXT, DR, RE, parts, scale, seismic_words_value);
        }
        return;
    }
#endif
    float *kv_smem = reinterpret_cast<float *>(smem_raw);
    for (u64 r = row_first; r <= row_last; ++r) {
        const u64 g_lo = (r == row_first) ? (q_start - r * G) : 0u;
        const u64 g_hi = (r == row_last) ? (q_end - r * G) : G;
        rel_bias_attn::grouped_partial_impl<4, 4>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, kv_smem, 16,
            kv_head, part, r, M, G, g_lo, g_hi, W, R, EXT, DR, RE, parts, scale, seismic_words_value);
    }
}
#endif

#ifdef SEISMIC_FORMING_ATTENTION_REL_BIAS_PARTIAL
extern "C" __launch_bounds__(128) __global__ void attention_rel_bias_partial(SEISMIC_KERNEL_PARAMS) {
    using rel_bias_attn::u64;
    using rel_bias_attn::u8;
    const u64 kv_head = blockIdx.x;
    const u64 part = blockIdx.y;
    const u64 row = blockIdx.z;
    const u64 M = SEISMIC_DIM_M;
    const u64 G = SEISMIC_DIM_G;
    const u64 W = SEISMIC_DIM_W;
    const u64 R = SEISMIC_DIM_R;
    const u64 EXT = SEISMIC_DIM_EXT;
    const u64 DR = SEISMIC_DIM_DR;
    const u64 RE = SEISMIC_DIM_RE;
    const u64 parts = rel_bias_attn::split_parts(M);
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE);

    seismic_dependency_start();

    const u8 *query = SEISMIC_PTR(SEISMIC_BUFFER_QUERY);
    const u8 *key = SEISMIC_PTR(SEISMIC_BUFFER_KEY);
    const u8 *value = SEISMIC_PTR(SEISMIC_BUFFER_VALUE);
    const float *rel_bias = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_REL_BIAS));
    const u8 *rel_query = SEISMIC_PTR(SEISMIC_BUFFER_REL_QUERY);
    const u8 *rel_proj = SEISMIC_PTR(SEISMIC_BUFFER_REL_PROJ);
    const int *visible = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE));
    const int *fresh = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FRESH));
    const int *destinations = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS));
    const auto history_key = SEISMIC_OUT_HISTORY_KEY;
    const auto history_value = SEISMIC_OUT_HISTORY_VALUE;
    float *partials_out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    float *stats_out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS));

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    if (part == 0u && warp == 0) {
        rel_bias_attn::append_kv_warp(key, value, destinations, history_key, history_value,
            row, kv_head, W, lane, seismic_words_value);
    }

    extern __shared__ __align__(16) u8 smem_raw[];
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool fast128 = (W == 128u && rel_bias_attn::kv_unit_aligned(key, value, seismic_words_value));
    if (fast128) {
        rel_bias_attn::grouped_partial_128_fast<4>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, smem_raw,
            kv_head, part, row, M, G, 0u, G, R, EXT, DR, RE, parts, scale, seismic_words_value);
        return;
    }
#endif
    float *kv_smem = reinterpret_cast<float *>(smem_raw);
    if (W <= 128u) {
        rel_bias_attn::grouped_partial_impl<4, 4>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, kv_smem, 16,
            kv_head, part, row, M, G, 0u, G, W, R, EXT, DR, RE, parts, scale, seismic_words_value);
    } else {
        rel_bias_attn::grouped_partial_impl<2, rel_bias_attn::MAX_REGS>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, kv_smem, 8,
            kv_head, part, row, M, G, 0u, G, W, R, EXT, DR, RE, parts, scale, seismic_words_value);
    }
}
#endif

#ifdef SEISMIC_FORMING_ATTENTION_REL_BIAS_MERGE
extern "C" __launch_bounds__(32) __global__ void attention_rel_bias_merge(SEISMIC_KERNEL_PARAMS) {
    using rel_bias_attn::u64;
    using rel_bias_attn::u8;
    const u64 q_head = blockIdx.x;
    const u64 row = blockIdx.y;
    const u64 W = SEISMIC_DIM_W;
    const u64 U = SEISMIC_DIM_U;
    const u64 SK = SEISMIC_DIM_SK;
    const u64 parts = rel_bias_attn::split_parts(SEISMIC_DIM_M);
    const int gate_function = static_cast<int>(SEISMIC_PARAM_GATE_FUNCTION);
    const u64 base_slot = (row * (SEISMIC_DIM_KV * SEISMIC_DIM_G) + q_head) * parts;
    const int regs = static_cast<int>((W + 31u) / 32u);

    seismic_dependency_start();

    const u8 *gate = SEISMIC_PTR(SEISMIC_BUFFER_GATE);
    const float *sinks = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SINKS));
    const float *partials_in = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS));
    const float *stats_in = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS));

    const float neg_inf = -__int_as_float(0x7f800000);
    float overall_m = neg_inf;
    for (u64 p = 0; p < parts; ++p)
        overall_m = fmaxf(overall_m, stats_in[(base_slot + p) * 2]);

    float total = 0.0f;
    float acc[rel_bias_attn::MAX_REGS];
    for (int r_i = 0; r_i < regs; ++r_i)
        acc[r_i] = 0.0f;

    for (u64 p = 0; p < parts; ++p) {
        const float pm = stats_in[(base_slot + p) * 2];
        const float pl = stats_in[(base_slot + p) * 2 + 1];
        if (pl > 0.0f) {
            const float w = expf(pm - overall_m);
            total = seismic_fma_rn(pl, w, total);
            const u64 p_off = (base_slot + p) * W;
            for (int r_i = 0; r_i < regs; ++r_i) {
                const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(r_i) * 32u;
                if (c < W)
                    acc[r_i] = seismic_fma_rn(partials_in[p_off + c], w, acc[r_i]);
            }
        }
    }

    if (SK > 0u) {
        const float sink = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1];
        if (sink > overall_m) {
            const float rescale = overall_m > neg_inf ? expf(overall_m - sink) : 0.0f;
            total = total * rescale + 1.0f;
            for (int r_i = 0; r_i < regs; ++r_i)
                acc[r_i] *= rescale;
        } else if (overall_m > neg_inf) {
            total += expf(sink - overall_m);
        }
    }
    const float denom = fmaxf(total, 1e-30f);
    const auto result = SEISMIC_RESULT_0_OUT.offset(
        row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1);
    const u64 g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
    for (int r_i = 0; r_i < regs; ++r_i) {
        const u64 c = static_cast<u64>(threadIdx.x) + static_cast<u64>(r_i) * 32u;
        if (c < W) {
            float val = acc[r_i] / denom;
            if (U > 0u) {
                const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                val = rel_bias_attn::gated_column(val, gv, gate_function);
            }
            result.put(c * SEISMIC_RESULT_0_STRIDE_2, val);
        }
    }
}
#endif

#ifdef SEISMIC_FORMING_ATTENTION_REL_BIAS_PREFILL_TC128
namespace rel_bias_attn {
__device__ __forceinline__ void prefill_f32_fallback_128(
    const u8 *query, const u8 *gate, const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const float *sinks, const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    const element::Out<activation::Act> &result_out,
    u64 q_head, u64 kv_head, u64 tile_row0, u64 tile_end,
    u64 M, u64 R, u64 EXT, u64 DR, u64 RE, u64 U, u64 SK,
    float scale, int gate_function, int warp, int lane,
    const seismic_words_t &seismic_words_value) {
    const bool fast128 = (SEISMIC_HISTORY_KEY_STRIDE_2 == 1u && SEISMIC_HISTORY_VALUE_STRIDE_2 == 1u
        && (SEISMIC_HISTORY_KEY_STRIDE_0 & 3u) == 0u && (SEISMIC_HISTORY_KEY_STRIDE_1 & 3u) == 0u
        && (SEISMIC_HISTORY_VALUE_STRIDE_0 & 3u) == 0u && (SEISMIC_HISTORY_VALUE_STRIDE_1 & 3u) == 0u);
    const u64 c_base = static_cast<u64>(lane) * 4u;
    const u64 slab_rows = SEISMIC_PARAM_SLAB_ROWS;
    for (u64 row = tile_row0 + static_cast<u64>(warp); row < tile_end; row += 4u) {
        const long long total_keys = count_total_keys(visible, fresh, row, R, M, seismic_words_value);
        float q_reg[4];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const u64 q_base = row * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1;
#pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            const u64 c = fast128 ? (c_base + static_cast<u64>(r_i)) : (static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u);
            q_reg[r_i] = element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale;
        }
        float maximum = -__int_as_float(0x7f800000);
        float denominator = 0.0f;
        const u64 rb_base = row * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1;
        const u64 rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
        long long ordinal = 0;
        for (u64 span = 0; span <= R; ++span) {
            const bool is_fresh = (span == R);
            long long lo = !is_fresh
                ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row * SEISMIC_FRESH_STRIDE_0];
            long long hi = !is_fresh
                ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > static_cast<long long>(M)) hi = static_cast<long long>(M);
            if (hi <= lo || lo < 0) continue;
            for (long long tok = lo; tok < hi; ++tok) {
                float dot = 0.0f;
                float vv[4];
                if (!is_fresh) {
                    const u64 s_idx = static_cast<u64>(tok) / slab_rows;
                    const u64 in_s = static_cast<u64>(tok) % slab_rows;
                    const auto hk_s = history_key.view_region(s_idx);
                    const auto hv_s = history_value.view_region(s_idx);
                    const u64 hk_row = in_s * SEISMIC_HISTORY_KEY_STRIDE_0 + kv_head * SEISMIC_HISTORY_KEY_STRIDE_1;
                    const u64 hv_row = in_s * SEISMIC_HISTORY_VALUE_STRIDE_0 + kv_head * SEISMIC_HISTORY_VALUE_STRIDE_1;
                    if (fast128) {
                        float kv[4];
                        hk_s.template span<4>(hk_row + c_base, kv);
                        hv_s.template span<4>(hv_row + c_base, vv);
                        dot = seismic_fma_rn(q_reg[0], kv[0], dot);
                        dot = seismic_fma_rn(q_reg[1], kv[1], dot);
                        dot = seismic_fma_rn(q_reg[2], kv[2], dot);
                        dot = seismic_fma_rn(q_reg[3], kv[3], dot);
                    } else {
#pragma unroll
                        for (int r_i = 0; r_i < 4; ++r_i) {
                            const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                            dot = seismic_fma_rn(q_reg[r_i], hk_s.at(hk_row + c * SEISMIC_HISTORY_KEY_STRIDE_2), dot);
                            vv[r_i] = hv_s.at(hv_row + c * SEISMIC_HISTORY_VALUE_STRIDE_2);
                        }
                    }
                } else {
                    const u64 k_base = static_cast<u64>(tok) * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1;
                    const u64 v_base = static_cast<u64>(tok) * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1;
#pragma unroll
                    for (int r_i = 0; r_i < 4; ++r_i) {
                        const u64 c = fast128 ? (c_base + static_cast<u64>(r_i)) : (static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u);
                        dot = seismic_fma_rn(q_reg[r_i], element::at<activation::Act>(key, k_base + c * SEISMIC_KEY_STRIDE_2), dot);
                        vv[r_i] = element::at<activation::Act>(value, v_base + c * SEISMIC_VALUE_STRIDE_2);
                    }
                }
                float score = warp_sum(dot);
                const long long d = (total_keys - 1LL) - ordinal;
                score += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                    rb_base, rq_base, EXT, DR, RE, d, seismic_words_value);
                const float next = fmaxf(maximum, score);
                const float p = expf(score - next);
                const float carry = expf(maximum - next);
                denominator = seismic_fma_rn(denominator, carry, p);
#pragma unroll
                for (int r_i = 0; r_i < 4; ++r_i)
                    acc[r_i] = seismic_fma_rn(p, vv[r_i], acc[r_i] * carry);
                maximum = next;
                ++ordinal;
            }
        }
        float total = denominator;
        if (SK > 0u) {
            const float sink = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1];
            if (sink > maximum) {
                const float rescale = maximum > -__int_as_float(0x7f800000) ? expf(maximum - sink) : 0.0f;
                total = total * rescale + 1.0f;
#pragma unroll
                for (int r_i = 0; r_i < 4; ++r_i) acc[r_i] *= rescale;
            } else if (maximum > -__int_as_float(0x7f800000)) {
                total += expf(sink - maximum);
            }
        }
        const float denom = fmaxf(total, 1e-30f);
        const auto result = result_out.offset(
            row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1);
        const u64 g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
#pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            const u64 c = fast128 ? (c_base + static_cast<u64>(r_i)) : (static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u);
            float val = acc[r_i] / denom;
            if (U > 0u) {
                const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                val = gated_column(val, gv, gate_function);
            }
            result.put(c * SEISMIC_RESULT_0_STRIDE_2, val);
        }
    }
}
} // namespace rel_bias_attn

template <unsigned ACC_F16>
__launch_bounds__(128, 2) __global__ void attention_rel_bias_prefill_tc128(SEISMIC_KERNEL_PARAMS) {
    using rel_bias_attn::u64;
    using rel_bias_attn::u8;
    const u64 q_head = blockIdx.x;
    const u64 G = SEISMIC_DIM_G;
    const u64 kv_head = q_head / G;
    const u64 M = SEISMIC_DIM_M;
    const u64 R = SEISMIC_DIM_R;
    const u64 EXT = SEISMIC_DIM_EXT;
    const u64 DR = SEISMIC_DIM_DR;
    const u64 RE = SEISMIC_DIM_RE;
    const u64 U = SEISMIC_DIM_U;
    const u64 SK = SEISMIC_DIM_SK;
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE);
    const int gate_function = static_cast<int>(SEISMIC_PARAM_GATE_FUNCTION);

    seismic_dependency_start();

    const u8 *query = SEISMIC_PTR(SEISMIC_BUFFER_QUERY);
    const u8 *gate = SEISMIC_PTR(SEISMIC_BUFFER_GATE);
    const u8 *key = SEISMIC_PTR(SEISMIC_BUFFER_KEY);
    const u8 *value = SEISMIC_PTR(SEISMIC_BUFFER_VALUE);
    const float *rel_bias = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_REL_BIAS));
    const u8 *rel_query = SEISMIC_PTR(SEISMIC_BUFFER_REL_QUERY);
    const u8 *rel_proj = SEISMIC_PTR(SEISMIC_BUFFER_REL_PROJ);
    const float *sinks = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SINKS));
    const int *visible = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE));
    const int *fresh = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FRESH));
    const int *destinations = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS));
    const auto history_key = SEISMIC_OUT_HISTORY_KEY;
    const auto history_value = SEISMIC_OUT_HISTORY_VALUE;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    extern __shared__ __align__(16) u8 shared_raw[];

    const u64 num_tiles = (M + 63u) / 64u;
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool tc_aligned = rel_bias_attn::kv_unit_aligned(key, value, seismic_words_value)
        && rel_bias_attn::query_unit_aligned(query, seismic_words_value);
    if (tc_aligned) {
        for (u64 tile = blockIdx.y; tile < num_tiles; tile += gridDim.y) {
            const u64 rev_tile = num_tiles - 1u - tile;
            const u64 tile_row0 = rev_tile * 64u;
            const u64 tile_end = min(tile_row0 + 64u, M);
            if ((q_head % G) == 0u) {
                for (u64 row = tile_row0 + static_cast<u64>(warp); row < tile_end; row += 4u) {
                    rel_bias_attn::append_kv_warp(key, value, destinations, history_key, history_value,
                        row, kv_head, 128u, lane, seismic_words_value);
                }
            }
            rel_bias_attn::tc_prefill_impl<128, ACC_F16>(
                query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
                visible, fresh, history_key, history_value, SEISMIC_RESULT_0_OUT, shared_raw,
                q_head, kv_head, tile_row0, M, R, EXT, DR, RE, U, SK,
                scale, gate_function, seismic_words_value);
        }
        return;
    }
#endif
    for (u64 tile = blockIdx.y; tile < num_tiles; tile += gridDim.y) {
        const u64 rev_tile = num_tiles - 1u - tile;
        const u64 tile_row0 = rev_tile * 64u;
        const u64 tile_end = min(tile_row0 + 64u, M);
        if ((q_head % G) == 0u) {
            for (u64 row = tile_row0 + static_cast<u64>(warp); row < tile_end; row += 4u) {
                rel_bias_attn::append_kv_warp(key, value, destinations, history_key, history_value,
                    row, kv_head, 128u, lane, seismic_words_value);
            }
        }
        rel_bias_attn::prefill_f32_fallback_128(
            query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
            visible, fresh, history_key, history_value, SEISMIC_RESULT_0_OUT,
            q_head, kv_head, tile_row0, tile_end, M, R, EXT, DR, RE, U, SK,
            scale, gate_function, warp, lane, seismic_words_value);
    }
}
#endif

#ifdef SEISMIC_FORMING_ATTENTION_REL_BIAS_PREFILL
namespace rel_bias_attn {
__device__ __forceinline__ void prefill_f32_fallback_generic(
    const u8 *query, const u8 *gate, const u8 *key, const u8 *value,
    const float *rel_bias, const u8 *rel_query, const u8 *rel_proj,
    const float *sinks, const int *visible, const int *fresh,
    const element::SlabOut<activation::Act> &history_key,
    const element::SlabOut<activation::Act> &history_value,
    const element::Out<activation::Act> &result_out,
    u64 q_head, u64 kv_head, u64 tile_row0, u64 tile_end,
    u64 M, u64 W, u64 R, u64 EXT, u64 DR, u64 RE, u64 U, u64 SK,
    float scale, int gate_function, int warp, int lane,
    const seismic_words_t &seismic_words_value) {
    const int regs = static_cast<int>((W + 31u) / 32u);
    const bool fast128 = (W == 128u && SEISMIC_HISTORY_KEY_STRIDE_2 == 1u && SEISMIC_HISTORY_VALUE_STRIDE_2 == 1u);
    const u64 c_base = static_cast<u64>(lane) * 4u;
    const bool rq_cached = (DR > 0u && DR <= static_cast<u64>(MAX_RQ_REGS));
    for (u64 row = tile_row0 + static_cast<u64>(warp); row < tile_end; row += 4u) {
        const long long total_keys = count_total_keys(visible, fresh, row, R, M, seismic_words_value);
        float q_reg[MAX_REGS];
        float acc[MAX_REGS];
        float rq_reg[MAX_RQ_REGS];
        if (rq_cached)
            load_rq_reg(rq_reg, rel_query, row, q_head, DR, seismic_words_value);
        const u64 q_base = row * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1;
        if (fast128) {
            for (int r_i = 0; r_i < 4; ++r_i) {
                const u64 c = c_base + static_cast<u64>(r_i);
                q_reg[r_i] = element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale;
                acc[r_i] = 0.0f;
            }
        } else {
            for (int r_i = 0; r_i < regs; ++r_i) {
                const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                q_reg[r_i] = c < W
                    ? element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale
                    : 0.0f;
                acc[r_i] = 0.0f;
            }
        }
        float maximum = -__int_as_float(0x7f800000);
        float denominator = 0.0f;
        if (total_keys > 0) {
            scan_range_warp(q_reg, acc, maximum, denominator,
                rq_reg, rq_cached, key, value, rel_bias, rel_query, rel_proj,
                visible, fresh, history_key, history_value,
                row, q_head, kv_head, W, R, EXT, DR, RE, total_keys, 0LL, total_keys,
                lane, seismic_words_value);
        }
        float total = denominator;
        if (SK > 0u) {
            const float sink = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1];
            if (sink > maximum) {
                const float rescale = maximum > -__int_as_float(0x7f800000) ? expf(maximum - sink) : 0.0f;
                total = total * rescale + 1.0f;
                for (int r_i = 0; r_i < regs; ++r_i)
                    acc[r_i] *= rescale;
            } else if (maximum > -__int_as_float(0x7f800000)) {
                total += expf(sink - maximum);
            }
        }
        const float denom = fmaxf(total, 1e-30f);
        const auto result = result_out.offset(
            row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1);
        const u64 g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
        if (fast128) {
            for (int r_i = 0; r_i < 4; ++r_i) {
                const u64 c = c_base + static_cast<u64>(r_i);
                float val = acc[r_i] / denom;
                if (U > 0u) {
                    const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                    val = gated_column(val, gv, gate_function);
                }
                result.put(c * SEISMIC_RESULT_0_STRIDE_2, val);
            }
        } else {
            for (int r_i = 0; r_i < regs; ++r_i) {
                const u64 c = static_cast<u64>(lane) + static_cast<u64>(r_i) * 32u;
                if (c < W) {
                    float val = acc[r_i] / denom;
                    if (U > 0u) {
                        const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                        val = gated_column(val, gv, gate_function);
                    }
                    result.put(c * SEISMIC_RESULT_0_STRIDE_2, val);
                }
            }
        }
    }
}
} // namespace rel_bias_attn

template <unsigned ACC_F16>
__launch_bounds__(128) __global__ void attention_rel_bias_prefill(SEISMIC_KERNEL_PARAMS) {
    using rel_bias_attn::u64;
    using rel_bias_attn::u8;
    const u64 q_head = blockIdx.x;
    const u64 G = SEISMIC_DIM_G;
    const u64 kv_head = q_head / G;
    const u64 M = SEISMIC_DIM_M;
    const u64 W = SEISMIC_DIM_W;
    const u64 R = SEISMIC_DIM_R;
    const u64 EXT = SEISMIC_DIM_EXT;
    const u64 DR = SEISMIC_DIM_DR;
    const u64 RE = SEISMIC_DIM_RE;
    const u64 U = SEISMIC_DIM_U;
    const u64 SK = SEISMIC_DIM_SK;
    const float scale = __uint_as_float((unsigned)SEISMIC_PARAM_SCALE);
    const int gate_function = static_cast<int>(SEISMIC_PARAM_GATE_FUNCTION);

    seismic_dependency_start();

    const u8 *query = SEISMIC_PTR(SEISMIC_BUFFER_QUERY);
    const u8 *gate = SEISMIC_PTR(SEISMIC_BUFFER_GATE);
    const u8 *key = SEISMIC_PTR(SEISMIC_BUFFER_KEY);
    const u8 *value = SEISMIC_PTR(SEISMIC_BUFFER_VALUE);
    const float *rel_bias = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_REL_BIAS));
    const u8 *rel_query = SEISMIC_PTR(SEISMIC_BUFFER_REL_QUERY);
    const u8 *rel_proj = SEISMIC_PTR(SEISMIC_BUFFER_REL_PROJ);
    const float *sinks = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SINKS));
    const int *visible = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE));
    const int *fresh = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FRESH));
    const int *destinations = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS));
    const auto history_key = SEISMIC_OUT_HISTORY_KEY;
    const auto history_value = SEISMIC_OUT_HISTORY_VALUE;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    extern __shared__ __align__(16) u8 shared_raw[];

    const u64 num_tiles = (M + 63u) / 64u;
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool tc_aligned = rel_bias_attn::kv_unit_aligned(key, value, seismic_words_value)
        && rel_bias_attn::query_unit_aligned(query, seismic_words_value);
    if (tc_aligned && W == 64u) {
        for (u64 tile = blockIdx.y; tile < num_tiles; tile += gridDim.y) {
            const u64 rev_tile = num_tiles - 1u - tile;
            const u64 tile_row0 = rev_tile * 64u;
            const u64 tile_end = min(tile_row0 + 64u, M);
            if ((q_head % G) == 0u) {
                for (u64 row = tile_row0 + static_cast<u64>(warp); row < tile_end; row += 4u) {
                    rel_bias_attn::append_kv_warp(key, value, destinations, history_key, history_value,
                        row, kv_head, W, lane, seismic_words_value);
                }
            }
            rel_bias_attn::tc_prefill_impl<64, ACC_F16>(
                query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
                visible, fresh, history_key, history_value, SEISMIC_RESULT_0_OUT, shared_raw,
                q_head, kv_head, tile_row0, M, R, EXT, DR, RE, U, SK,
                scale, gate_function, seismic_words_value);
        }
        return;
    }
#endif
    for (u64 tile = blockIdx.y; tile < num_tiles; tile += gridDim.y) {
        const u64 rev_tile = num_tiles - 1u - tile;
        const u64 tile_row0 = rev_tile * 64u;
        const u64 tile_end = min(tile_row0 + 64u, M);
        if ((q_head % G) == 0u) {
            for (u64 row = tile_row0 + static_cast<u64>(warp); row < tile_end; row += 4u) {
                rel_bias_attn::append_kv_warp(key, value, destinations, history_key, history_value,
                    row, kv_head, W, lane, seismic_words_value);
            }
        }
        rel_bias_attn::prefill_f32_fallback_generic(
            query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
            visible, fresh, history_key, history_value, SEISMIC_RESULT_0_OUT,
            q_head, kv_head, tile_row0, tile_end, M, W, R, EXT, DR, RE, U, SK,
            scale, gate_function, warp, lane, seismic_words_value);
    }
}
#endif
