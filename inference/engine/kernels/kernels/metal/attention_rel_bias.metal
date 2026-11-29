// attention_rel_bias (contract and portable body in attention.seismic):
// attention with in-kernel relative-position bias (precomputed or on-the-fly
// low-rank `rel_query · rel_proj[d]`), LSE-fused static/dynamic per-token
// sinks, and optional output gate.
//
// - Decode/verify (M <= VERIFY_ROWS): GQA split-K
//   (`attention_rel_bias_partial`, 1 threadgroup per `(kv_head, part, row)`, 4
//   simdgroups = 128 threads). Each K/V + rel_proj tile is loaded ONCE into
//   threadgroup memory and shared across all `G` query heads of `(row, kv_head)`,
//   followed by `attention_rel_bias_merge`.
// - Prefill (M > VERIFY_ROWS): Tiled `simdgroup_matrix` FlashAttention
//   (`BM = 32, BN = 32`, 4 simdgroups = 128 threads, supporting BF16/F16/F32
//   natively on Apple Silicon for `W in {64, 128}`, with a 4-simdgroup scalar
//   fallback for other widths).

#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/core/activation.h"
#include <seismic/slab.h>

namespace rel_bias_attn {

constant constexpr uint MAX_REGS = (uint(SEISMIC_CONST_REL_BIAS_MAX_WIDTH) + 31u) / 32u;
static_assert(MAX_REGS * 32u >= uint(SEISMIC_CONST_REL_BIAS_MAX_WIDTH),
    "MAX_REGS must cover SEISMIC_CONST_REL_BIAS_MAX_WIDTH");

constant constexpr float LOG2E = 1.4426950408889634f;
constant constexpr float LN2 = 0.6931471805599453f;
constant constexpr float NEG_INF = -3.402823466e38f;
constant constexpr uint MAX_RQ_REGS = 32u;

inline float gated_column(float attended, float g, int gate_function) {
    if (gate_function != 0)
        return attended * (metal::max(g, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(g))));
    return attended / (1.0f + metal::exp(-g));
}

inline long count_total_keys(
    device const int *visible, device const int *fresh,
    ulong row, ulong R, ulong M, constant ulong *seismic_words) {
    long total = 0;
    for (ulong span = 0; span < R; ++span) {
        const long lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
        const long hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
            + SEISMIC_VISIBLE_STRIDE_2];
        if (hi > lo && lo >= 0)
            total += hi - lo;
    }
    const long flo = fresh[row * SEISMIC_FRESH_STRIDE_0];
    long fhi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
    if (fhi > long(M))
        fhi = long(M);
    if (fhi > flo && flo >= 0)
        total += fhi - flo;
    return total;
}

inline void append_kv_sg(
    device const uchar *key, device const uchar *value,
    device const int *destinations,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    ulong row, ulong kv_head, ulong W, uint lane,
    constant ulong *seismic_words) {
    const int dest = destinations[row * SEISMIC_DESTINATIONS_STRIDE_0];
    if (dest < 0)
        return;
    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const element::Out<activation::Act> hk = slab::out(
        slab::row_entry(history_key, ulong(dest), slab_rows, SEISMIC_HISTORY_KEY_STRIDE_0));
    const element::Out<activation::Act> hv = slab::out(
        slab::row_entry(history_value, ulong(dest), slab_rows, SEISMIC_HISTORY_VALUE_STRIDE_0));
    const ulong k_base = row * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1;
    const ulong v_base = row * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1;
    for (ulong c = lane; c < W; c += 32u) {
        hk.put(kv_head * SEISMIC_HISTORY_KEY_STRIDE_1 + c * SEISMIC_HISTORY_KEY_STRIDE_2,
            element::at<activation::Act>(key, k_base + c * SEISMIC_KEY_STRIDE_2));
        hv.put(kv_head * SEISMIC_HISTORY_VALUE_STRIDE_1 + c * SEISMIC_HISTORY_VALUE_STRIDE_2,
            element::at<activation::Act>(value, v_base + c * SEISMIC_VALUE_STRIDE_2));
    }
}

inline float eval_rel_bias_cached(
    const thread float *rq_reg, bool rq_cached,
    device const uchar *rel_query, device const uchar *rel_proj,
    device const float *rel_bias,
    ulong rb_base, ulong rq_base, ulong EXT, ulong DR, ulong RE, long d,
    constant ulong *seismic_words) {
    if (DR > 0u) {
        if (d < 0 || ulong(d) >= RE)
            return 0.0f;
        const ulong rp_base = ulong(d) * SEISMIC_REL_PROJ_STRIDE_0;
        const ulong rp_s1 = SEISMIC_REL_PROJ_STRIDE_1;
        float rb = 0.0f;
        if (rq_cached) {
            if (DR == 16u && rp_s1 == 1u) {
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
                using Storage = typename activation::Act::storage;
                device const Storage *rp_ptr = reinterpret_cast<device const Storage *>(rel_proj) + rp_base;
                if ((ulong(rp_ptr) & 15ul) == 0ul) {
                    device const uint4 *rp4 = reinterpret_cast<device const uint4 *>(rp_ptr);
                    const uint4 w0 = rp4[0];
                    const uint4 w1 = rp4[1];
                    float4 e0, o0, e1, o1;
                    activation::Act::split8(w0, e0, o0);
                    activation::Act::split8(w1, e1, o1);
                    rb = metal::fma(rq_reg[0], e0.x, rb);
                    rb = metal::fma(rq_reg[1], o0.x, rb);
                    rb = metal::fma(rq_reg[2], e0.y, rb);
                    rb = metal::fma(rq_reg[3], o0.y, rb);
                    rb = metal::fma(rq_reg[4], e0.z, rb);
                    rb = metal::fma(rq_reg[5], o0.z, rb);
                    rb = metal::fma(rq_reg[6], e0.w, rb);
                    rb = metal::fma(rq_reg[7], o0.w, rb);
                    rb = metal::fma(rq_reg[8], e1.x, rb);
                    rb = metal::fma(rq_reg[9], o1.x, rb);
                    rb = metal::fma(rq_reg[10], e1.y, rb);
                    rb = metal::fma(rq_reg[11], o1.y, rb);
                    rb = metal::fma(rq_reg[12], e1.z, rb);
                    rb = metal::fma(rq_reg[13], o1.z, rb);
                    rb = metal::fma(rq_reg[14], e1.w, rb);
                    rb = metal::fma(rq_reg[15], o1.w, rb);
                    return rb;
                }
#endif
                for (uint k = 0; k < 16u; ++k) {
                    rb = metal::fma(rq_reg[k],
                        element::at<activation::Act>(rel_proj, rp_base + ulong(k)), rb);
                }
            } else {
                for (ulong k = 0; k < DR; ++k) {
                    rb = metal::fma(rq_reg[k],
                        element::at<activation::Act>(rel_proj, rp_base + k * rp_s1), rb);
                }
            }
        } else {
            const ulong rq_s2 = SEISMIC_REL_QUERY_STRIDE_2;
            for (ulong k = 0; k < DR; ++k) {
                rb = metal::fma(
                    element::at<activation::Act>(rel_query, rq_base + k * rq_s2),
                    element::at<activation::Act>(rel_proj, rp_base + k * rp_s1), rb);
            }
        }
        return rb;
    }
    if (EXT > 0u && d >= 0 && ulong(d) < EXT)
        return rel_bias[rb_base + ulong(d) * SEISMIC_REL_BIAS_STRIDE_2];
    return 0.0f;
}

inline void load_rq_reg(
    thread float (&rq_reg)[MAX_RQ_REGS], device const uchar *rel_query,
    ulong row, ulong q_head, ulong DR,
    constant ulong *seismic_words) {
    if (DR == 0u || DR > ulong(MAX_RQ_REGS))
        return;
    const ulong rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
    const ulong rq_s2 = SEISMIC_REL_QUERY_STRIDE_2;
    if (DR == 16u) {
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < 16u; ++k)
            rq_reg[k] = element::at<activation::Act>(rel_query, rq_base + ulong(k) * rq_s2);
        return;
    }
    for (ulong k = 0; k < DR; ++k)
        rq_reg[k] = element::at<activation::Act>(rel_query, rq_base + k * rq_s2);
}

inline void scan_range_sg(
    const thread float (&q_reg)[MAX_REGS],
    thread float (&acc)[MAX_REGS],
    thread float &maximum,
    thread float &denominator,
    const thread float (&rq_reg)[MAX_RQ_REGS], bool rq_cached,
    device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    ulong row, ulong q_head, ulong kv_head, ulong W, ulong R, ulong EXT, ulong DR, ulong RE,
    long total_keys, long lo_k, long hi_k, uint lane,
    constant ulong *seismic_words) {
    using Storage = typename activation::Act::storage;
    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong rb_base = row * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1;
    const ulong rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hk_h_off = kv_head * SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hv_h_off = kv_head * SEISMIC_HISTORY_VALUE_STRIDE_1;
    const uint regs = uint((W + 31u) / 32u);
    long ordinal = 0;

    for (ulong span = 0; span < R; ++span) {
        const long lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
        const long hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
            + SEISMIC_VISIBLE_STRIDE_2];
        if (hi <= lo || lo < 0)
            continue;
        const long span_len = hi - lo;
        const long start = metal::max(0L, lo_k - ordinal);
        const long end = metal::min(span_len, hi_k - ordinal);
        long idx = start;
        while (idx < end) {
            const ulong tok = ulong(lo + idx);
            const ulong in_slab = tok % slab_rows;
            const long chunk_end = metal::min(end, idx + long(slab_rows - in_slab));
            device const Storage *hk = slab::view(
                slab::row_entry(history_key, tok, slab_rows, hk_s0)) + hk_h_off;
            device const Storage *hv = slab::view(
                slab::row_entry(history_value, tok, slab_rows, hv_s0)) + hv_h_off;
            for (; idx < chunk_end; ++idx, hk += hk_s0, hv += hv_s0) {
                float dot = 0.0f;
                for (uint r_i = 0; r_i < regs; ++r_i) {
                    const ulong c = ulong(lane) + ulong(r_i) * 32u;
                    if (c < W) {
                        const float kv = activation::Act::load(hk[c * SEISMIC_HISTORY_KEY_STRIDE_2]);
                        dot = metal::fma(q_reg[r_i], kv, dot);
                    }
                }
                float score = metal::simd_sum(dot);
                const long d = (total_keys - 1L) - (ordinal + idx);
                score += eval_rel_bias_cached(rq_reg, rq_cached, rel_query, rel_proj, rel_bias,
                    rb_base, rq_base, EXT, DR, RE, d, seismic_words);
                const float next = metal::max(maximum, score);
                const float p = metal::exp(score - next);
                const float carry = metal::exp(maximum - next);
                denominator = metal::fma(denominator, carry, p);
                for (uint r_i = 0; r_i < regs; ++r_i) {
                    const ulong c = ulong(lane) + ulong(r_i) * 32u;
                    if (c < W) {
                        const float vv = activation::Act::load(hv[c * SEISMIC_HISTORY_VALUE_STRIDE_2]);
                        acc[r_i] = metal::fma(p, vv, acc[r_i] * carry);
                    }
                }
                maximum = next;
            }
        }
        ordinal += span_len;
    }

    const long flo = fresh[row * SEISMIC_FRESH_STRIDE_0];
    long fhi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
    if (fhi > long(SEISMIC_DIM_M))
        fhi = long(SEISMIC_DIM_M);
    if (fhi > flo && flo >= 0) {
        const long span_len = fhi - flo;
        const long start = metal::max(0L, lo_k - ordinal);
        const long end = metal::min(span_len, hi_k - ordinal);
        for (long idx = start; idx < end; ++idx) {
            const ulong tok = ulong(flo + idx);
            const ulong k_base = tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1;
            const ulong v_base = tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1;
            float dot = 0.0f;
            for (uint r_i = 0; r_i < regs; ++r_i) {
                const ulong c = ulong(lane) + ulong(r_i) * 32u;
                if (c < W) {
                    const float kv = element::at<activation::Act>(key, k_base + c * SEISMIC_KEY_STRIDE_2);
                    dot = metal::fma(q_reg[r_i], kv, dot);
                }
            }
            float score = metal::simd_sum(dot);
            const long d = (total_keys - 1L) - (ordinal + idx);
            score += eval_rel_bias_cached(rq_reg, rq_cached, rel_query, rel_proj, rel_bias,
                rb_base, rq_base, EXT, DR, RE, d, seismic_words);
            const float next = metal::max(maximum, score);
            const float p = metal::exp(score - next);
            const float carry = metal::exp(maximum - next);
            denominator = metal::fma(denominator, carry, p);
            for (uint r_i = 0; r_i < regs; ++r_i) {
                const ulong c = ulong(lane) + ulong(r_i) * 32u;
                if (c < W) {
                    const float vv = element::at<activation::Act>(value, v_base + c * SEISMIC_VALUE_STRIDE_2);
                    acc[r_i] = metal::fma(p, vv, acc[r_i] * carry);
                }
            }
            maximum = next;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast-path Grouped Split-K Decode / Verify (M <= VERIFY_ROWS, W == 128,
// BF16 / F16, unit inner strides, 16-byte aligned row/head strides).
// Uses packed 16-bit threadgroup memory with BK = 32 (halving barriers),
// 128-bit uint4 coalesced device loads (8 elems/thread), and 64-bit
// threadgroup loads with contiguous c = lane * 4 + r_i mapping.
// ---------------------------------------------------------------------------
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
inline float4 load4_tg(threadgroup const typename activation::Act::storage *ptr) {
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16
    const ushort4 bits = *reinterpret_cast<threadgroup const ushort4 *>(ptr);
    return as_type<float4>(uint4(bits) << 16);
#else
    return float4(*reinterpret_cast<threadgroup const half4 *>(ptr));
#endif
}

template <uint Q_PER_SG>
inline void grouped_partial_128_fast(
    device const uchar *query, device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    device float *partials_out, device float *stats_out,
    threadgroup uchar *smem_raw,
    ulong kv_head, ulong part, ulong row, ulong M, ulong G, ulong R,
    ulong EXT, ulong DR, ulong RE, ulong parts, float scale,
    uint tid, uint sg, uint lane,
    constant ulong *seismic_words) {
    using Storage = typename activation::Act::storage;
    constexpr int BK = 32;
    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong batch_stride = 4u * ulong(Q_PER_SG);
    const bool use_rel_smem = (DR > 0u && DR <= 32u);

    // Packed 16-bit smem: 8 KB K + 8 KB V + <=2 KB rel_proj = <=18 KB (fits in 128*128 + 2048).
    threadgroup Storage *k_smem = reinterpret_cast<threadgroup Storage *>(smem_raw);
    threadgroup Storage *v_smem = k_smem + ulong(BK) * 128u;
    threadgroup Storage *rp_smem = v_smem + ulong(BK) * 128u;
    threadgroup uint4 *k_smem_v4 = reinterpret_cast<threadgroup uint4 *>(k_smem);
    threadgroup uint4 *v_smem_v4 = reinterpret_cast<threadgroup uint4 *>(v_smem);

    const long total_keys = count_total_keys(visible, fresh, row, R, M, seismic_words);
    const long chunk = metal::max(32L, (total_keys + long(parts) - 1L) / long(parts));
    const long lo_k = long(part) * chunk;
    const long hi_k = metal::min(lo_k + chunk, total_keys);

    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const ulong rp_s0 = SEISMIC_REL_PROJ_STRIDE_0;
    const ulong rp_s1 = SEISMIC_REL_PROJ_STRIDE_1;
    const ulong c_base = ulong(lane) * 4u;

    for (ulong g_base = 0; g_base < G; g_base += batch_stride) {
        float4 q_reg[Q_PER_SG];
        float4 acc[Q_PER_SG];
        float rq_lane[Q_PER_SG];
        float maximum[Q_PER_SG];
        float denominator[Q_PER_SG];
        uint q_count = 0u;

        for (uint qi = 0; qi < Q_PER_SG; ++qi) {
            const ulong g_idx = g_base + ulong(sg) + ulong(qi) * 4u;
            if (g_idx < G) {
                const ulong qh = kv_head * G + g_idx;
                const ulong q_base = row * SEISMIC_QUERY_STRIDE_0 + qh * SEISMIC_QUERY_STRIDE_1;
                if (SEISMIC_QUERY_STRIDE_2 == 1u) {
                    q_reg[qi] = activation::Act::load4(
                        reinterpret_cast<device const Storage *>(query) + q_base + c_base) * scale;
                } else {
                    q_reg[qi] = float4(
                        element::at<activation::Act>(query, q_base + (c_base + 0u) * SEISMIC_QUERY_STRIDE_2),
                        element::at<activation::Act>(query, q_base + (c_base + 1u) * SEISMIC_QUERY_STRIDE_2),
                        element::at<activation::Act>(query, q_base + (c_base + 2u) * SEISMIC_QUERY_STRIDE_2),
                        element::at<activation::Act>(query, q_base + (c_base + 3u) * SEISMIC_QUERY_STRIDE_2)) * scale;
                }
                acc[qi] = float4(0.0f);
                if (use_rel_smem && ulong(lane) < DR) {
                    const ulong rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + qh * SEISMIC_REL_QUERY_STRIDE_1;
                    rq_lane[qi] = element::at<activation::Act>(rel_query,
                        rq_base + ulong(lane) * SEISMIC_REL_QUERY_STRIDE_2);
                } else {
                    rq_lane[qi] = 0.0f;
                }
                maximum[qi] = -INFINITY;
                denominator[qi] = 0.0f;
                q_count = qi + 1u;
            }
        }

        if (lo_k < hi_k) {
            long ordinal = 0L;
            for (ulong span = 0; span <= R; ++span) {
                const bool is_fresh = (span == R);
                long lo, hi;
                if (!is_fresh) {
                    lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                    hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                        + SEISMIC_VISIBLE_STRIDE_2];
                } else {
                    lo = fresh[row * SEISMIC_FRESH_STRIDE_0];
                    hi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                    if (hi > long(M)) hi = long(M);
                }
                if (hi <= lo || lo < 0)
                    continue;

                const long span_len = hi - lo;
                const long start = metal::max(0L, lo_k - ordinal);
                const long end = metal::min(span_len, hi_k - ordinal);
                for (long pos = start; pos < end; pos += BK) {
                    const int tile_n = int(metal::min(long(BK), end - pos));
                    const uint total_chunks = uint(tile_n) * 16u;
                    if (!is_fresh) {
                        for (uint idx = tid; idx < total_chunks; idx += 128u) {
                            const uint j = idx >> 4;
                            const uint ch = idx & 15u;
                            const ulong tok = ulong(lo + pos + long(j));
                            device const Storage *hk = slab::view(
                                slab::row_entry(history_key, tok, slab_rows, hk_s0)) + kv_head * hk_s1;
                            device const Storage *hv = slab::view(
                                slab::row_entry(history_value, tok, slab_rows, hv_s0)) + kv_head * hv_s1;
                            k_smem_v4[idx] = reinterpret_cast<device const uint4 *>(hk)[ch];
                            v_smem_v4[idx] = reinterpret_cast<device const uint4 *>(hv)[ch];
                        }
                    } else {
                        for (uint idx = tid; idx < total_chunks; idx += 128u) {
                            const uint j = idx >> 4;
                            const uint ch = idx & 15u;
                            const ulong tok = ulong(lo + pos + long(j));
                            device const Storage *kp = reinterpret_cast<device const Storage *>(key)
                                + tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1;
                            device const Storage *vp = reinterpret_cast<device const Storage *>(value)
                                + tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1;
                            k_smem_v4[idx] = reinterpret_cast<device const uint4 *>(kp)[ch];
                            v_smem_v4[idx] = reinterpret_cast<device const uint4 *>(vp)[ch];
                        }
                    }
                    if (use_rel_smem) {
                        const ulong rp_elems = ulong(tile_n) * DR;
                        device const Storage *rp_ptr = reinterpret_cast<device const Storage *>(rel_proj);
                        for (ulong i = ulong(tid); i < rp_elems; i += 128u) {
                            const int j = int(i / DR);
                            const ulong k = i % DR;
                            const long d = (total_keys - 1L) - (ordinal + pos + long(j));
                            rp_smem[i] = (d >= 0L && ulong(d) < RE)
                                ? rp_ptr[ulong(d) * rp_s0 + k * rp_s1]
                                : Storage(0);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int j = 0; j < tile_n; ++j) {
                        const float4 kv = load4_tg(k_smem + ulong(j) * 128u + c_base);
                        const float4 vv = load4_tg(v_smem + ulong(j) * 128u + c_base);
                        const float rp_lane = (use_rel_smem && ulong(lane) < DR)
                            ? activation::Act::load(rp_smem[ulong(j) * DR + ulong(lane)])
                            : 0.0f;
                        const long d = (total_keys - 1L) - (ordinal + pos + long(j));
                        for (uint qi = 0; qi < Q_PER_SG; ++qi) {
                            if (qi < q_count) {
                                float dot = 0.0f;
                                dot = metal::fma(q_reg[qi].x, kv.x, dot);
                                dot = metal::fma(q_reg[qi].y, kv.y, dot);
                                dot = metal::fma(q_reg[qi].z, kv.z, dot);
                                dot = metal::fma(q_reg[qi].w, kv.w, dot);
                                if (use_rel_smem)
                                    dot = metal::fma(rq_lane[qi], rp_lane, dot);
                                float score = metal::simd_sum(dot);
                                if (!use_rel_smem) {
                                    const ulong qh = kv_head * G + g_base + ulong(sg) + ulong(qi) * 4u;
                                    if (DR > 0u) {
                                        const ulong rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        const ulong rq_base = row * SEISMIC_REL_QUERY_STRIDE_0
                                            + qh * SEISMIC_REL_QUERY_STRIDE_1;
                                        score += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                                            rb_base, rq_base, EXT, DR, RE, d, seismic_words);
                                    } else if (EXT > 0u && d >= 0L && ulong(d) < EXT) {
                                        const ulong rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        score += rel_bias[rb_base + ulong(d) * SEISMIC_REL_BIAS_STRIDE_2];
                                    }
                                }
                                const float next = metal::max(maximum[qi], score);
                                const float p = metal::exp(score - next);
                                const float carry = metal::exp(maximum[qi] - next);
                                denominator[qi] = metal::fma(denominator[qi], carry, p);
                                acc[qi] = metal::fma(float4(p), vv, acc[qi] * carry);
                                maximum[qi] = next;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                ordinal += span_len;
            }
        }

        for (uint qi = 0; qi < Q_PER_SG; ++qi) {
            if (qi < q_count) {
                const ulong qh = kv_head * G + g_base + ulong(sg) + ulong(qi) * 4u;
                const ulong slot = (row * (SEISMIC_DIM_KV * G) + qh) * parts + part;
                if (lane == 0u) {
                    stats_out[slot * 2] = maximum[qi];
                    stats_out[slot * 2 + 1] = denominator[qi];
                }
                reinterpret_cast<device float4 *>(partials_out + slot * 128u)[lane] = acc[qi];
            }
        }
    }
}
#endif // BF16 || F16

// ---------------------------------------------------------------------------
// Grouped Split-K Decode / Verify (M <= VERIFY_ROWS)
// 1 threadgroup = (kv_head, part, row), 4 simdgroups = 128 threads.
// All G query heads of (row, kv_head) share each staged K/V + rel_proj tile.
// ---------------------------------------------------------------------------
template <uint Q_PER_SG, uint REGS>
inline void grouped_partial_impl(
    device const uchar *query, device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    device float *partials_out, device float *stats_out,
    threadgroup float *kv_smem, int BK,
    ulong kv_head, ulong part, ulong row, ulong M, ulong G, ulong W, ulong R,
    ulong EXT, ulong DR, ulong RE, ulong parts, float scale,
    uint tid, uint sg, uint lane,
    constant ulong *seismic_words) {
    using Storage = typename activation::Act::storage;
    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong batch_stride = 4u * ulong(Q_PER_SG);
    const bool use_rel_smem = (DR > 0u && DR <= 32u);
    threadgroup float *k_smem = kv_smem;
    threadgroup float *v_smem = kv_smem + ulong(BK) * W;
    threadgroup float *rp_smem = v_smem + ulong(BK) * W;

    const long total_keys = count_total_keys(visible, fresh, row, R, M, seismic_words);
    const long chunk = metal::max(32L, (total_keys + long(parts) - 1L) / long(parts));
    const long lo_k = long(part) * chunk;
    const long hi_k = metal::min(lo_k + chunk, total_keys);

    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const ulong hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
    const ulong rp_s0 = SEISMIC_REL_PROJ_STRIDE_0;
    const ulong rp_s1 = SEISMIC_REL_PROJ_STRIDE_1;

    for (ulong g_base = 0; g_base < G; g_base += batch_stride) {
        float q_reg[Q_PER_SG][REGS];
        float acc[Q_PER_SG][REGS];
        float rq_lane[Q_PER_SG];
        float maximum[Q_PER_SG];
        float denominator[Q_PER_SG];
        uint q_count = 0u;

        for (uint qi = 0; qi < Q_PER_SG; ++qi) {
            const ulong g_idx = g_base + ulong(sg) + ulong(qi) * 4u;
            if (g_idx < G) {
                const ulong qh = kv_head * G + g_idx;
                const ulong q_base = row * SEISMIC_QUERY_STRIDE_0 + qh * SEISMIC_QUERY_STRIDE_1;
                for (uint r_i = 0; r_i < REGS; ++r_i) {
                    const ulong c = ulong(lane) + ulong(r_i) * 32u;
                    q_reg[qi][r_i] = c < W
                        ? element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale
                        : 0.0f;
                    acc[qi][r_i] = 0.0f;
                }
                if (use_rel_smem && ulong(lane) < DR) {
                    const ulong rq_base = row * SEISMIC_REL_QUERY_STRIDE_0 + qh * SEISMIC_REL_QUERY_STRIDE_1;
                    rq_lane[qi] = element::at<activation::Act>(rel_query,
                        rq_base + ulong(lane) * SEISMIC_REL_QUERY_STRIDE_2);
                } else {
                    rq_lane[qi] = 0.0f;
                }
                maximum[qi] = -INFINITY;
                denominator[qi] = 0.0f;
                q_count = qi + 1u;
            }
        }

        if (lo_k < hi_k) {
            long ordinal = 0L;
            for (ulong span = 0; span <= R; ++span) {
                const bool is_fresh = (span == R);
                long lo, hi;
                if (!is_fresh) {
                    lo = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                    hi = visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                        + SEISMIC_VISIBLE_STRIDE_2];
                } else {
                    lo = fresh[row * SEISMIC_FRESH_STRIDE_0];
                    hi = fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                    if (hi > long(M)) hi = long(M);
                }
                if (hi <= lo || lo < 0)
                    continue;

                const long span_len = hi - lo;
                const long start = metal::max(0L, lo_k - ordinal);
                const long end = metal::min(span_len, hi_k - ordinal);
                for (long pos = start; pos < end; pos += BK) {
                    const int tile_n = int(metal::min(long(BK), end - pos));
                    const ulong total_elems = ulong(tile_n) * W;
                    if (!is_fresh) {
                        for (ulong i = ulong(tid); i < total_elems; i += 128u) {
                            const int j = int(i / W);
                            const ulong c = i % W;
                            const ulong tok = ulong(lo + pos + j);
                            device const Storage *hk = slab::view(
                                slab::row_entry(history_key, tok, slab_rows, hk_s0)) + kv_head * hk_s1;
                            device const Storage *hv = slab::view(
                                slab::row_entry(history_value, tok, slab_rows, hv_s0)) + kv_head * hv_s1;
                            k_smem[i] = activation::Act::load(hk[c * hk_s2]);
                            v_smem[i] = activation::Act::load(hv[c * hv_s2]);
                        }
                    } else {
                        for (ulong i = ulong(tid); i < total_elems; i += 128u) {
                            const int j = int(i / W);
                            const ulong c = i % W;
                            const ulong tok = ulong(lo + pos + j);
                            k_smem[i] = element::at<activation::Act>(key,
                                tok * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1 + c * SEISMIC_KEY_STRIDE_2);
                            v_smem[i] = element::at<activation::Act>(value,
                                tok * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1 + c * SEISMIC_VALUE_STRIDE_2);
                        }
                    }
                    if (use_rel_smem) {
                        const ulong rp_elems = ulong(tile_n) * DR;
                        for (ulong i = ulong(tid); i < rp_elems; i += 128u) {
                            const int j = int(i / DR);
                            const ulong k = i % DR;
                            const long d = (total_keys - 1L) - (ordinal + pos + long(j));
                            rp_smem[i] = (d >= 0L && ulong(d) < RE)
                                ? element::at<activation::Act>(rel_proj, ulong(d) * rp_s0 + k * rp_s1)
                                : 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int j = 0; j < tile_n; ++j) {
                        threadgroup const float *kj = k_smem + ulong(j) * W;
                        threadgroup const float *vj = v_smem + ulong(j) * W;
                        float k_val[REGS];
                        float v_val[REGS];
                        for (uint r_i = 0; r_i < REGS; ++r_i) {
                            const ulong c = ulong(lane) + ulong(r_i) * 32u;
                            k_val[r_i] = c < W ? kj[c] : 0.0f;
                            v_val[r_i] = c < W ? vj[c] : 0.0f;
                        }
                        const float rp_lane = (use_rel_smem && ulong(lane) < DR)
                            ? rp_smem[ulong(j) * DR + ulong(lane)]
                            : 0.0f;
                        const long d = (total_keys - 1L) - (ordinal + pos + long(j));
                        for (uint qi = 0; qi < Q_PER_SG; ++qi) {
                            if (qi < q_count) {
                                float dot = 0.0f;
                                for (uint r_i = 0; r_i < REGS; ++r_i)
                                    dot = metal::fma(q_reg[qi][r_i], k_val[r_i], dot);
                                if (use_rel_smem)
                                    dot = metal::fma(rq_lane[qi], rp_lane, dot);
                                float score = metal::simd_sum(dot);
                                if (!use_rel_smem) {
                                    const ulong qh = kv_head * G + g_base + ulong(sg) + ulong(qi) * 4u;
                                    if (DR > 0u) {
                                        const ulong rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        const ulong rq_base = row * SEISMIC_REL_QUERY_STRIDE_0
                                            + qh * SEISMIC_REL_QUERY_STRIDE_1;
                                        score += eval_rel_bias_cached(nullptr, false, rel_query, rel_proj, rel_bias,
                                            rb_base, rq_base, EXT, DR, RE, d, seismic_words);
                                    } else if (EXT > 0u && d >= 0L && ulong(d) < EXT) {
                                        const ulong rb_base = row * SEISMIC_REL_BIAS_STRIDE_0
                                            + qh * SEISMIC_REL_BIAS_STRIDE_1;
                                        score += rel_bias[rb_base + ulong(d) * SEISMIC_REL_BIAS_STRIDE_2];
                                    }
                                }
                                const float next = metal::max(maximum[qi], score);
                                const float p = metal::exp(score - next);
                                const float carry = metal::exp(maximum[qi] - next);
                                denominator[qi] = metal::fma(denominator[qi], carry, p);
                                for (uint r_i = 0; r_i < REGS; ++r_i)
                                    acc[qi][r_i] = metal::fma(p, v_val[r_i], acc[qi][r_i] * carry);
                                maximum[qi] = next;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                ordinal += span_len;
            }
        }

        for (uint qi = 0; qi < Q_PER_SG; ++qi) {
            if (qi < q_count) {
                const ulong qh = kv_head * G + g_base + ulong(sg) + ulong(qi) * 4u;
                const ulong slot = (row * (SEISMIC_DIM_KV * G) + qh) * parts + part;
                if (lane == 0u) {
                    stats_out[slot * 2] = maximum[qi];
                    stats_out[slot * 2 + 1] = denominator[qi];
                }
                for (uint r_i = 0; r_i < REGS; ++r_i) {
                    const ulong c = ulong(lane) + ulong(r_i) * 32u;
                    if (c < W)
                        partials_out[slot * W + c] = acc[qi][r_i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tiled simdgroup_matrix FlashAttention Prefill (M > VERIFY_ROWS, W in {64, 128})
// BM = 32 Q rows (4 simdgroups x 8 rows), BN = 32 K/V rows.
// Works natively for float, half, and bfloat!
// ---------------------------------------------------------------------------
template <uint W_CONST>
inline void sg_prefill_impl(
    device const uchar *query, device const uchar *gate,
    device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const float *sinks, device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    element::Out<activation::Act> result,
    threadgroup uchar *shared_raw,
    ulong q_head, ulong kv_head, ulong tile_row0,
    ulong M, ulong R, ulong EXT, ulong DR, ulong RE, ulong U, ulong SK,
    float scale, int gate_function, uint tid, uint sg, uint lane,
    constant ulong *seismic_words) {
    using Operand = typename activation::Act::native;
    using Storage = typename activation::Act::storage;
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint PITCH = W_CONST + 8u;
    constexpr uint DB = W_CONST / 8u;
    constexpr uint KB = BN / 8u;
    constexpr bool DUAL_TILE = (sizeof(Operand) == 2u);

    threadgroup Operand *k_tile = reinterpret_cast<threadgroup Operand *>(shared_raw);
    threadgroup Operand *v_tile = DUAL_TILE ? (k_tile + BN * PITCH) : k_tile;

    const uint quad = lane / 4u;
    const uint fm = (quad & 4u) + ((lane / 2u) % 4u);
    const uint fn = (quad & 2u) * 2u + (lane % 2u) * 2u;

    const ulong row = tile_row0 + ulong(sg * 8u + fm);
    const bool valid_row = row < M;
    const ulong tile_end = metal::min(tile_row0 + ulong(BM), M);

    // Stage 32 Q rows into k_tile, then load each simdgroup's 8xW Q into fragments.
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    constexpr uint W_V4 = W_CONST / 8u;
    constexpr uint PITCH_V4 = PITCH / 8u;
    static_assert(W_CONST % 8u == 0u && PITCH % 8u == 0u, "W_CONST and PITCH must be multiples of 8");
    threadgroup uint4 *k_tile_v4 = reinterpret_cast<threadgroup uint4 *>(k_tile);
    threadgroup uint4 *v_tile_v4 = reinterpret_cast<threadgroup uint4 *>(v_tile);
    const bool fast_q = (SEISMIC_QUERY_STRIDE_2 == 1u
        && (SEISMIC_QUERY_STRIDE_0 & 7u) == 0u && (SEISMIC_QUERY_STRIDE_1 & 7u) == 0u
        && (ulong(query) & 15ul) == 0ul);
    if (fast_q) {
        device const Storage *q_ptr = reinterpret_cast<device const Storage *>(query);
        for (uint idx = tid; idx < BM * W_V4; idx += 128u) {
            const uint r = idx / W_V4;
            const uint ch = idx % W_V4;
            const ulong gr = tile_row0 + ulong(r);
            uint4 qv = uint4(0u);
            if (gr < M) {
                device const Storage *qp = q_ptr + gr * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1;
                qv = reinterpret_cast<device const uint4 *>(qp)[ch];
            }
            k_tile_v4[r * PITCH_V4 + ch] = qv;
        }
    } else
#endif
    {
        for (uint i = tid; i < BM * W_CONST; i += 128u) {
            const uint r = i / W_CONST;
            const uint c = i % W_CONST;
            const ulong gr = tile_row0 + ulong(r);
            Operand qv = Operand(0.0f);
            if (gr < M) {
                const ulong q_off = gr * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1
                    + ulong(c) * SEISMIC_QUERY_STRIDE_2;
                qv = Operand(element::at<activation::Act>(query, q_off));
            }
            k_tile[r * PITCH + c] = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<Operand, 8, 8> q_frag[DB];
    _Pragma("clang loop unroll(full)")
    for (uint d = 0; d < DB; ++d)
        simdgroup_load(q_frag[d], k_tile + sg * 8u * PITCH + d * 8u, PITCH);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cache rel_query for this lane's row in registers when DR <= MAX_RQ_REGS.
    float rq_reg[MAX_RQ_REGS];
    const bool rq_cached = (DR > 0u && DR <= ulong(MAX_RQ_REGS));
    if (rq_cached && valid_row)
        load_rq_reg(rq_reg, rel_query, row, q_head, DR, seismic_words);

    const long total_keys = valid_row ? count_total_keys(visible, fresh, row, R, M, seismic_words) : 0L;
    const ulong rb_base = valid_row ? (row * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1) : 0u;
    const ulong rq_base = valid_row ? (row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1) : 0u;

    simdgroup_matrix<float, 8, 8> out_frag[DB];
    _Pragma("clang loop unroll(full)")
    for (uint d = 0; d < DB; ++d)
        out_frag[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float maximum = NEG_INF;
    float denominator = 0.0f;
    long ord = 0L;

    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const ulong hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool fast_hist_kv = (hk_s2 == 1u && hv_s2 == 1u
        && (hk_s0 & 7u) == 0u && (hk_s1 & 7u) == 0u
        && (hv_s0 & 7u) == 0u && (hv_s1 & 7u) == 0u);
    const bool fast_fresh_kv = (SEISMIC_KEY_STRIDE_2 == 1u && SEISMIC_VALUE_STRIDE_2 == 1u
        && (SEISMIC_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 7u) == 0u
        && (ulong(key) & 15ul) == 0ul && (ulong(value) & 15ul) == 0ul);
#endif

    for (ulong span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long ulo = 0x7fffffffL, uhi = -1L;
        for (ulong r = tile_row0; r < tile_end; ++r) {
            long lo, hi;
            if (!is_fresh) {
                lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                    + SEISMIC_VISIBLE_STRIDE_2];
            } else {
                lo = fresh[r * SEISMIC_FRESH_STRIDE_0];
                hi = fresh[r * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                if (hi > long(M)) hi = long(M);
            }
            if (hi > lo && lo >= 0) {
                ulo = metal::min(ulo, lo);
                uhi = metal::max(uhi, hi);
            }
        }

        long r_lo = 0L, r_hi = 0L;
        if (valid_row) {
            const long lo = !is_fresh
                ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row * SEISMIC_FRESH_STRIDE_0];
            long hi = !is_fresh
                ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > long(M)) hi = long(M);
            if (hi > lo && lo >= 0) { r_lo = lo; r_hi = hi; }
        }

        if (uhi > ulo) {
            for (long k_first = ulo; k_first < uhi; k_first += long(BN)) {
                // Stage K (and V too when DUAL_TILE).
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
                if (!is_fresh && fast_hist_kv) {
                    for (uint idx = tid; idx < BN * W_V4; idx += 128u) {
                        const uint r = idx / W_V4;
                        const uint ch = idx % W_V4;
                        const long tok = k_first + long(r);
                        uint4 kv = uint4(0u);
                        uint4 vv = uint4(0u);
                        if (tok < uhi) {
                            device const Storage *hk = slab::view(
                                slab::row_entry(history_key, ulong(tok), slab_rows, hk_s0)) + kv_head * hk_s1;
                            device const Storage *hv = slab::view(
                                slab::row_entry(history_value, ulong(tok), slab_rows, hv_s0)) + kv_head * hv_s1;
                            kv = reinterpret_cast<device const uint4 *>(hk)[ch];
                            vv = reinterpret_cast<device const uint4 *>(hv)[ch];
                        }
                        k_tile_v4[r * PITCH_V4 + ch] = kv;
                        v_tile_v4[r * PITCH_V4 + ch] = vv;
                    }
                } else if (is_fresh && fast_fresh_kv) {
                    device const Storage *k_ptr = reinterpret_cast<device const Storage *>(key);
                    device const Storage *v_ptr = reinterpret_cast<device const Storage *>(value);
                    for (uint idx = tid; idx < BN * W_V4; idx += 128u) {
                        const uint r = idx / W_V4;
                        const uint ch = idx % W_V4;
                        const long tok = k_first + long(r);
                        uint4 kv = uint4(0u);
                        uint4 vv = uint4(0u);
                        if (tok < uhi) {
                            device const Storage *kp = k_ptr + ulong(tok) * SEISMIC_KEY_STRIDE_0
                                + kv_head * SEISMIC_KEY_STRIDE_1;
                            device const Storage *vp = v_ptr + ulong(tok) * SEISMIC_VALUE_STRIDE_0
                                + kv_head * SEISMIC_VALUE_STRIDE_1;
                            kv = reinterpret_cast<device const uint4 *>(kp)[ch];
                            vv = reinterpret_cast<device const uint4 *>(vp)[ch];
                        }
                        k_tile_v4[r * PITCH_V4 + ch] = kv;
                        v_tile_v4[r * PITCH_V4 + ch] = vv;
                    }
                } else
#endif
                {
                    for (uint i = tid; i < BN * W_CONST; i += 128u) {
                        const uint r = i / W_CONST;
                        const uint c = i % W_CONST;
                        const long tok = k_first + long(r);
                        Operand kv = Operand(0.0f);
                        Operand vv = Operand(0.0f);
                        if (tok < uhi) {
                            if (!is_fresh) {
                                device const Storage *hk = slab::view(
                                    slab::row_entry(history_key, ulong(tok), slab_rows, hk_s0)) + kv_head * hk_s1;
                                kv = Operand(activation::Act::load(hk[ulong(c) * hk_s2]));
                                if (DUAL_TILE) {
                                    device const Storage *hv = slab::view(
                                        slab::row_entry(history_value, ulong(tok), slab_rows, hv_s0)) + kv_head * hv_s1;
                                    vv = Operand(activation::Act::load(hv[ulong(c) * hv_s2]));
                                }
                            } else {
                                kv = Operand(element::at<activation::Act>(key,
                                    ulong(tok) * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1
                                    + ulong(c) * SEISMIC_KEY_STRIDE_2));
                                if (DUAL_TILE) {
                                    vv = Operand(element::at<activation::Act>(value,
                                        ulong(tok) * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1
                                        + ulong(c) * SEISMIC_VALUE_STRIDE_2));
                                }
                            }
                        }
                        k_tile[r * PITCH + c] = kv;
                        if (DUAL_TILE)
                            v_tile[r * PITCH + c] = vv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Q @ K^T
                simdgroup_matrix<float, 8, 8> scores[KB];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < KB; ++j)
                    scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint d = 0; d < DB; ++d) {
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0; j < KB; ++j) {
                        simdgroup_matrix<Operand, 8, 8> kf;
                        simdgroup_load(kf, k_tile + j * 8u * PITCH + d * 8u, PITCH, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(scores[j], q_frag[d], kf, scores[j]);
                    }
                }

                // If single-buffer (F32), wait for K reads then stage V into v_tile (== k_tile).
                if (!DUAL_TILE) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < BN * W_CONST; i += 128u) {
                        const uint r = i / W_CONST;
                        const uint c = i % W_CONST;
                        const long tok = k_first + long(r);
                        Operand vv = Operand(0.0f);
                        if (tok < uhi) {
                            if (!is_fresh) {
                                device const Storage *hv = slab::view(
                                    slab::row_entry(history_value, ulong(tok), slab_rows, hv_s0)) + kv_head * hv_s1;
                                vv = Operand(activation::Act::load(hv[ulong(c) * hv_s2]));
                            } else {
                                vv = Operand(element::at<activation::Act>(value,
                                    ulong(tok) * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1
                                    + ulong(c) * SEISMIC_VALUE_STRIDE_2));
                            }
                        }
                        v_tile[r * PITCH + c] = vv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Scale, mask, relative bias, and online softmax.
                float tile_max = NEG_INF;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < KB; ++j) {
                    _Pragma("clang loop unroll(full)")
                    for (uint e = 0; e < 2u; ++e) {
                        const long key_pos = k_first + long(j * 8u + fn + e);
                        float s = NEG_INF;
                        if (valid_row && key_pos >= r_lo && key_pos < r_hi) {
                            s = scores[j].thread_elements()[e] * scale;
                            if (DR > 0u || EXT > 0u) {
                                const long d = (total_keys - 1L) - (ord + (key_pos - r_lo));
                                if (DR > 0u) {
                                    if (d >= 0L && ulong(d) < RE) {
                                        s += eval_rel_bias_cached(rq_reg, rq_cached, rel_query, rel_proj, rel_bias,
                                            rb_base, rq_base, EXT, DR, RE, d, seismic_words);
                                    }
                                } else if (d >= 0L && ulong(d) < EXT) {
                                    s += rel_bias[rb_base + ulong(d) * SEISMIC_REL_BIAS_STRIDE_2];
                                }
                            }
                            s *= LOG2E;
                        }
                        scores[j].thread_elements()[e] = s;
                        tile_max = metal::max(tile_max, s);
                    }
                }
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
                const float next = metal::max(maximum, tile_max);
                const bool seen = next > -1e30f;
                const float carry = (seen && maximum > -1e30f) ? metal::fast::exp2(maximum - next) : 0.0f;

                simdgroup_matrix<Operand, 8, 8> prob[KB];
                float tile_sum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < KB; ++j) {
                    _Pragma("clang loop unroll(full)")
                    for (uint e = 0; e < 2u; ++e) {
                        const float s = scores[j].thread_elements()[e];
                        const float p = (seen && s > -1e30f) ? metal::fast::exp2(s - next) : 0.0f;
                        prob[j].thread_elements()[e] = Operand(p);
                        tile_sum += p;
                    }
                }
                tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
                tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
                denominator = metal::fma(denominator, carry, tile_sum);
                maximum = next;

                _Pragma("clang loop unroll(full)")
                for (uint d = 0; d < DB; ++d) {
                    out_frag[d].thread_elements()[0] *= carry;
                    out_frag[d].thread_elements()[1] *= carry;
                }

                // O += P @ V
                _Pragma("clang loop unroll(full)")
                for (uint d = 0; d < DB; ++d) {
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0; j < KB; ++j) {
                        simdgroup_matrix<Operand, 8, 8> vf;
                        simdgroup_load(vf, v_tile + j * 8u * PITCH + d * 8u, PITCH);
                        simdgroup_multiply_accumulate(out_frag[d], prob[j], vf, out_frag[d]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        ord += (r_hi - r_lo);
    }

    if (!valid_row)
        return;

    float total = denominator;
    float rescale = 1.0f;
    if (SK > 0u) {
        const float sink_log2 = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1] * LOG2E;
        if (sink_log2 > maximum) {
            rescale = (maximum > -1e30f) ? metal::fast::exp2(maximum - sink_log2) : 0.0f;
            total = total * rescale + 1.0f;
        } else if (maximum > -1e30f) {
            total += metal::fast::exp2(sink_log2 - maximum);
        }
    }
    const float inv_denom = rescale / metal::max(total, 1e-30f);
    const ulong out_base = row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1;
    const ulong g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
    _Pragma("clang loop unroll(full)")
    for (uint d = 0; d < DB; ++d) {
        _Pragma("clang loop unroll(full)")
        for (uint e = 0; e < 2u; ++e) {
            const ulong c = ulong(d * 8u + fn + e);
            float val = out_frag[d].thread_elements()[e] * inv_denom;
            if (U > 0u) {
                const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                val = gated_column(val, gv, gate_function);
            }
            result.put(out_base + c * SEISMIC_RESULT_0_STRIDE_2, val);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared-KV simdgroup_matrix Split-K Verify (2 <= M <= VERIFY_ROWS, W == 128)
// 1 threadgroup = (kv_head, part, q_tile), 4 simdgroups = 128 threads.
// Serves up to BM = 32 (row, g) query pairs per threadgroup, sharing every
// staged K/V tile across all rows and GQA heads of that kv_head while applying
// each row's exact causal visible/fresh mask and relative-position distance.
// Fresh K/V are always read from the immutable key/value input buffers.
// ---------------------------------------------------------------------------
template <uint W_CONST>
inline void sg_verify_partial_impl(
    device const uchar *query, device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    device float *partials_out, device float *stats_out,
    threadgroup uchar *shared_raw,
    ulong kv_head, ulong part, ulong q_tile,
    ulong M, ulong G, ulong R, ulong EXT, ulong DR, ulong RE, ulong parts,
    float scale, uint tid, uint sg, uint lane,
    constant ulong *seismic_words) {
    using Operand = typename activation::Act::native;
    using Storage = typename activation::Act::storage;
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint PITCH = W_CONST + 8u;
    constexpr uint DB = W_CONST / 8u;
    constexpr uint KB = BN / 8u;
    constexpr bool DUAL_TILE = (sizeof(Operand) == 2u);

    threadgroup Operand *k_tile = reinterpret_cast<threadgroup Operand *>(shared_raw);
    threadgroup Operand *v_tile = DUAL_TILE ? (k_tile + BN * PITCH) : k_tile;

    const uint quad = lane / 4u;
    const uint fm = (quad & 4u) + ((lane / 2u) % 4u);
    const uint fn = (quad & 2u) * 2u + (lane % 2u) * 2u;

    const ulong total_q = M * G;
    const ulong q_start = q_tile * ulong(BM);
    const ulong q_end = metal::min(q_start + ulong(BM), total_q);
    if (q_start >= q_end)
        return;

    const ulong row_first = q_start / G;
    const ulong row_last = (q_end - 1u) / G;

    const ulong q_idx = q_start + ulong(sg * 8u + fm);
    const bool valid_q = q_idx < total_q;
    const ulong row = valid_q ? (q_idx / G) : 0u;
    const ulong g_idx = valid_q ? (q_idx % G) : 0u;
    const ulong q_head = kv_head * G + g_idx;

    // Stage up to 32 (row, g) queries into k_tile, then load each simdgroup's 8xW Q into fragments.
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    constexpr uint W_V4 = W_CONST / 8u;
    constexpr uint PITCH_V4 = PITCH / 8u;
    static_assert(W_CONST % 8u == 0u && PITCH % 8u == 0u, "W_CONST and PITCH must be multiples of 8");
    threadgroup uint4 *k_tile_v4 = reinterpret_cast<threadgroup uint4 *>(k_tile);
    threadgroup uint4 *v_tile_v4 = reinterpret_cast<threadgroup uint4 *>(v_tile);
    const bool fast_q = (SEISMIC_QUERY_STRIDE_2 == 1u
        && (SEISMIC_QUERY_STRIDE_0 & 7u) == 0u && (SEISMIC_QUERY_STRIDE_1 & 7u) == 0u
        && (ulong(query) & 15ul) == 0ul);
    if (fast_q) {
        device const Storage *q_ptr = reinterpret_cast<device const Storage *>(query);
        for (uint idx = tid; idx < BM * W_V4; idx += 128u) {
            const uint r = idx / W_V4;
            const uint ch = idx % W_V4;
            const ulong qi = q_start + ulong(r);
            uint4 qv = uint4(0u);
            if (qi < total_q) {
                const ulong qr = qi / G;
                const ulong qh = kv_head * G + (qi % G);
                device const Storage *qp = q_ptr + qr * SEISMIC_QUERY_STRIDE_0 + qh * SEISMIC_QUERY_STRIDE_1;
                qv = reinterpret_cast<device const uint4 *>(qp)[ch];
            }
            k_tile_v4[r * PITCH_V4 + ch] = qv;
        }
    } else
#endif
    {
        for (uint i = tid; i < BM * W_CONST; i += 128u) {
            const uint r = i / W_CONST;
            const uint c = i % W_CONST;
            const ulong qi = q_start + ulong(r);
            Operand qv = Operand(0.0f);
            if (qi < total_q) {
                const ulong qr = qi / G;
                const ulong qh = kv_head * G + (qi % G);
                const ulong q_off = qr * SEISMIC_QUERY_STRIDE_0 + qh * SEISMIC_QUERY_STRIDE_1
                    + ulong(c) * SEISMIC_QUERY_STRIDE_2;
                qv = Operand(element::at<activation::Act>(query, q_off));
            }
            k_tile[r * PITCH + c] = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<Operand, 8, 8> q_frag[DB];
    _Pragma("clang loop unroll(full)")
    for (uint d = 0; d < DB; ++d)
        simdgroup_load(q_frag[d], k_tile + sg * 8u * PITCH + d * 8u, PITCH);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute total union key length across rows in this tile to partition split-K disjointly.
    long u_total = 0L;
    for (ulong span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long ulo = 0x7fffffffL, uhi = -1L;
        for (ulong r = row_first; r <= row_last; ++r) {
            long lo, hi;
            if (!is_fresh) {
                lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                    + SEISMIC_VISIBLE_STRIDE_2];
            } else {
                lo = fresh[r * SEISMIC_FRESH_STRIDE_0];
                hi = fresh[r * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                if (hi > long(M)) hi = long(M);
            }
            if (hi > lo && lo >= 0) {
                ulo = metal::min(ulo, lo);
                uhi = metal::max(uhi, hi);
            }
        }
        if (uhi > ulo)
            u_total += (uhi - ulo);
    }

    long chunk = ((u_total + long(parts) - 1L) / long(parts) + long(BN) - 1L) & ~(long(BN) - 1L);
    if (chunk < long(BN))
        chunk = long(BN);
    const long part_lo = long(part) * chunk;
    const long part_hi = metal::min(part_lo + chunk, u_total);

    if (part_lo >= part_hi) {
        if (valid_q && fn == 0u) {
            const ulong slot = (row * (SEISMIC_DIM_KV * G) + q_head) * parts + part;
            stats_out[slot * 2] = -INFINITY;
            stats_out[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    float rq_reg[MAX_RQ_REGS];
    const bool rq_cached = (DR > 0u && DR <= ulong(MAX_RQ_REGS));
    if (rq_cached && valid_q)
        load_rq_reg(rq_reg, rel_query, row, q_head, DR, seismic_words);

    const long total_keys = valid_q ? count_total_keys(visible, fresh, row, R, M, seismic_words) : 0L;
    const ulong rb_base = valid_q ? (row * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1) : 0u;
    const ulong rq_base = valid_q ? (row * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1) : 0u;

    simdgroup_matrix<float, 8, 8> out_frag[DB];
    _Pragma("clang loop unroll(full)")
    for (uint d = 0; d < DB; ++d)
        out_frag[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float maximum = NEG_INF;
    float denominator = 0.0f;
    long u_ord = 0L;
    long r_ord = 0L;

    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const ulong hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool fast_hist_kv = (hk_s2 == 1u && hv_s2 == 1u
        && (hk_s0 & 7u) == 0u && (hk_s1 & 7u) == 0u
        && (hv_s0 & 7u) == 0u && (hv_s1 & 7u) == 0u);
    const bool fast_fresh_kv = (SEISMIC_KEY_STRIDE_2 == 1u && SEISMIC_VALUE_STRIDE_2 == 1u
        && (SEISMIC_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 7u) == 0u
        && (ulong(key) & 15ul) == 0ul && (ulong(value) & 15ul) == 0ul);
#endif

    for (ulong span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long ulo = 0x7fffffffL, uhi = -1L;
        for (ulong r = row_first; r <= row_last; ++r) {
            long lo, hi;
            if (!is_fresh) {
                lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
                hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                    + SEISMIC_VISIBLE_STRIDE_2];
            } else {
                lo = fresh[r * SEISMIC_FRESH_STRIDE_0];
                hi = fresh[r * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
                if (hi > long(M)) hi = long(M);
            }
            if (hi > lo && lo >= 0) {
                ulo = metal::min(ulo, lo);
                uhi = metal::max(uhi, hi);
            }
        }

        long r_lo = 0L, r_hi = 0L;
        if (valid_q) {
            const long lo = !is_fresh
                ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
                : fresh[row * SEISMIC_FRESH_STRIDE_0];
            long hi = !is_fresh
                ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
                : fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
            if (is_fresh && hi > long(M)) hi = long(M);
            if (hi > lo && lo >= 0) { r_lo = lo; r_hi = hi; }
        }

        if (uhi > ulo) {
            const long u_len = uhi - ulo;
            const long start = metal::max(0L, part_lo - u_ord);
            const long end = metal::min(u_len, part_hi - u_ord);
            for (long pos = start; pos < end; pos += long(BN)) {
                const long k_first = ulo + pos;
                const long k_lim = ulo + metal::min(pos + long(BN), end);
#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
                if (!is_fresh && fast_hist_kv) {
                    for (uint idx = tid; idx < BN * W_V4; idx += 128u) {
                        const uint r = idx / W_V4;
                        const uint ch = idx % W_V4;
                        const long tok = k_first + long(r);
                        uint4 kv = uint4(0u);
                        uint4 vv = uint4(0u);
                        if (tok < k_lim) {
                            device const Storage *hk = slab::view(
                                slab::row_entry(history_key, ulong(tok), slab_rows, hk_s0)) + kv_head * hk_s1;
                            device const Storage *hv = slab::view(
                                slab::row_entry(history_value, ulong(tok), slab_rows, hv_s0)) + kv_head * hv_s1;
                            kv = reinterpret_cast<device const uint4 *>(hk)[ch];
                            vv = reinterpret_cast<device const uint4 *>(hv)[ch];
                        }
                        k_tile_v4[r * PITCH_V4 + ch] = kv;
                        v_tile_v4[r * PITCH_V4 + ch] = vv;
                    }
                } else if (is_fresh && fast_fresh_kv) {
                    device const Storage *k_ptr = reinterpret_cast<device const Storage *>(key);
                    device const Storage *v_ptr = reinterpret_cast<device const Storage *>(value);
                    for (uint idx = tid; idx < BN * W_V4; idx += 128u) {
                        const uint r = idx / W_V4;
                        const uint ch = idx % W_V4;
                        const long tok = k_first + long(r);
                        uint4 kv = uint4(0u);
                        uint4 vv = uint4(0u);
                        if (tok < k_lim) {
                            device const Storage *kp = k_ptr + ulong(tok) * SEISMIC_KEY_STRIDE_0
                                + kv_head * SEISMIC_KEY_STRIDE_1;
                            device const Storage *vp = v_ptr + ulong(tok) * SEISMIC_VALUE_STRIDE_0
                                + kv_head * SEISMIC_VALUE_STRIDE_1;
                            kv = reinterpret_cast<device const uint4 *>(kp)[ch];
                            vv = reinterpret_cast<device const uint4 *>(vp)[ch];
                        }
                        k_tile_v4[r * PITCH_V4 + ch] = kv;
                        v_tile_v4[r * PITCH_V4 + ch] = vv;
                    }
                } else
#endif
                {
                    for (uint i = tid; i < BN * W_CONST; i += 128u) {
                        const uint r = i / W_CONST;
                        const uint c = i % W_CONST;
                        const long tok = k_first + long(r);
                        Operand kv = Operand(0.0f);
                        Operand vv = Operand(0.0f);
                        if (tok < k_lim) {
                            if (!is_fresh) {
                                device const Storage *hk = slab::view(
                                    slab::row_entry(history_key, ulong(tok), slab_rows, hk_s0)) + kv_head * hk_s1;
                                kv = Operand(activation::Act::load(hk[ulong(c) * hk_s2]));
                                if (DUAL_TILE) {
                                    device const Storage *hv = slab::view(
                                        slab::row_entry(history_value, ulong(tok), slab_rows, hv_s0)) + kv_head * hv_s1;
                                    vv = Operand(activation::Act::load(hv[ulong(c) * hv_s2]));
                                }
                            } else {
                                kv = Operand(element::at<activation::Act>(key,
                                    ulong(tok) * SEISMIC_KEY_STRIDE_0 + kv_head * SEISMIC_KEY_STRIDE_1
                                    + ulong(c) * SEISMIC_KEY_STRIDE_2));
                                if (DUAL_TILE) {
                                    vv = Operand(element::at<activation::Act>(value,
                                        ulong(tok) * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1
                                        + ulong(c) * SEISMIC_VALUE_STRIDE_2));
                                }
                            }
                        }
                        k_tile[r * PITCH + c] = kv;
                        if (DUAL_TILE)
                            v_tile[r * PITCH + c] = vv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Q @ K^T
                simdgroup_matrix<float, 8, 8> scores[KB];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < KB; ++j)
                    scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                _Pragma("clang loop unroll(full)")
                for (uint d = 0; d < DB; ++d) {
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0; j < KB; ++j) {
                        simdgroup_matrix<Operand, 8, 8> kf;
                        simdgroup_load(kf, k_tile + j * 8u * PITCH + d * 8u, PITCH, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(scores[j], q_frag[d], kf, scores[j]);
                    }
                }

                if (!DUAL_TILE) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < BN * W_CONST; i += 128u) {
                        const uint r = i / W_CONST;
                        const uint c = i % W_CONST;
                        const long tok = k_first + long(r);
                        Operand vv = Operand(0.0f);
                        if (tok < k_lim) {
                            if (!is_fresh) {
                                device const Storage *hv = slab::view(
                                    slab::row_entry(history_value, ulong(tok), slab_rows, hv_s0)) + kv_head * hv_s1;
                                vv = Operand(activation::Act::load(hv[ulong(c) * hv_s2]));
                            } else {
                                vv = Operand(element::at<activation::Act>(value,
                                    ulong(tok) * SEISMIC_VALUE_STRIDE_0 + kv_head * SEISMIC_VALUE_STRIDE_1
                                    + ulong(c) * SEISMIC_VALUE_STRIDE_2));
                            }
                        }
                        v_tile[r * PITCH + c] = vv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Per-row exact causal mask, relative bias, and online softmax.
                float tile_max = NEG_INF;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < KB; ++j) {
                    _Pragma("clang loop unroll(full)")
                    for (uint e = 0; e < 2u; ++e) {
                        const long key_pos = k_first + long(j * 8u + fn + e);
                        float s = NEG_INF;
                        if (valid_q && key_pos < k_lim && key_pos >= r_lo && key_pos < r_hi) {
                            s = scores[j].thread_elements()[e] * scale;
                            if (DR > 0u || EXT > 0u) {
                                const long d = (total_keys - 1L) - (r_ord + (key_pos - r_lo));
                                if (DR > 0u) {
                                    if (d >= 0L && ulong(d) < RE) {
                                        s += eval_rel_bias_cached(rq_reg, rq_cached, rel_query, rel_proj, rel_bias,
                                            rb_base, rq_base, EXT, DR, RE, d, seismic_words);
                                    }
                                } else if (d >= 0L && ulong(d) < EXT) {
                                    s += rel_bias[rb_base + ulong(d) * SEISMIC_REL_BIAS_STRIDE_2];
                                }
                            }
                            s *= LOG2E;
                        }
                        scores[j].thread_elements()[e] = s;
                        tile_max = metal::max(tile_max, s);
                    }
                }
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
                tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
                const float next = metal::max(maximum, tile_max);
                const bool seen = next > -1e30f;
                const float carry = (seen && maximum > -1e30f) ? metal::fast::exp2(maximum - next) : 0.0f;

                simdgroup_matrix<Operand, 8, 8> prob[KB];
                float tile_sum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < KB; ++j) {
                    _Pragma("clang loop unroll(full)")
                    for (uint e = 0; e < 2u; ++e) {
                        const float s = scores[j].thread_elements()[e];
                        const float p = (seen && s > -1e30f) ? metal::fast::exp2(s - next) : 0.0f;
                        prob[j].thread_elements()[e] = Operand(p);
                        tile_sum += p;
                    }
                }
                tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
                tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
                denominator = metal::fma(denominator, carry, tile_sum);
                maximum = next;

                _Pragma("clang loop unroll(full)")
                for (uint d = 0; d < DB; ++d) {
                    out_frag[d].thread_elements()[0] *= carry;
                    out_frag[d].thread_elements()[1] *= carry;
                }

                // O += P @ V
                _Pragma("clang loop unroll(full)")
                for (uint d = 0; d < DB; ++d) {
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0; j < KB; ++j) {
                        simdgroup_matrix<Operand, 8, 8> vf;
                        simdgroup_load(vf, v_tile + j * 8u * PITCH + d * 8u, PITCH);
                        simdgroup_multiply_accumulate(out_frag[d], prob[j], vf, out_frag[d]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            u_ord += u_len;
        }
        r_ord += (r_hi - r_lo);
    }

    if (!valid_q)
        return;

    const ulong slot = (row * (SEISMIC_DIM_KV * G) + q_head) * parts + part;
    if (fn == 0u) {
        stats_out[slot * 2] = (denominator > 0.0f) ? (maximum * LN2) : -INFINITY;
        stats_out[slot * 2 + 1] = denominator;
    }
    if (denominator > 0.0f) {
        device float *p_dst = partials_out + slot * W_CONST;
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < DB; ++d) {
            const ulong c = ulong(d * 8u + fn);
            *reinterpret_cast<device float2 *>(p_dst + c) = float2(
                out_frag[d].thread_elements()[0],
                out_frag[d].thread_elements()[1]);
        }
    }
}

inline bool has_shared_history_prefix(
    device const int *visible, ulong M, ulong R,
    constant ulong *seismic_words) {
    for (ulong span = 0; span < R; ++span) {
        bool have_first = false;
        long first_lo = 0L, first_hi = 0L;
        long ulo = 0x7fffffffL, uhi = -1L;
        long max_span = 0L;
        for (ulong r = 0; r < M; ++r) {
            const long lo = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1];
            const long hi = visible[r * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1
                + SEISMIC_VISIBLE_STRIDE_2];
            if (hi > lo && lo >= 0) {
                if (!have_first) {
                    have_first = true;
                    first_lo = lo;
                    first_hi = hi;
                } else if (!(lo < first_hi && hi > first_lo)) {
                    return false;
                }
                ulo = metal::min(ulo, lo);
                uhi = metal::max(uhi, hi);
                max_span = metal::max(max_span, hi - lo);
            }
        }
        if (have_first && (uhi - ulo) > max_span * 2L)
            return false;
    }
    return true;
}

} // namespace rel_bias_attn

kernel void attention_rel_bias_partial_verify(
    device const uchar *query [[buffer(SEISMIC_BUFFER_QUERY)]],
    device const uchar *key [[buffer(SEISMIC_BUFFER_KEY)]],
    device const uchar *value [[buffer(SEISMIC_BUFFER_VALUE)]],
    device const float *rel_bias [[buffer(SEISMIC_BUFFER_REL_BIAS)]],
    device const uchar *rel_query [[buffer(SEISMIC_BUFFER_REL_QUERY)]],
    device const uchar *rel_proj [[buffer(SEISMIC_BUFFER_REL_PROJ)]],
    device const int *visible [[buffer(SEISMIC_BUFFER_VISIBLE)]],
    device const int *fresh [[buffer(SEISMIC_BUFFER_FRESH)]],
    device const int *destinations [[buffer(SEISMIC_BUFFER_DESTINATIONS)]],
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    device float *partials_out [[buffer(SEISMIC_BUFFER_SCRATCH_PARTIALS)]],
    device float *stats_out [[buffer(SEISMIC_BUFFER_SCRATCH_STATISTICS)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    threadgroup uchar *smem_raw [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong kv_head = group.x;
    const ulong part = group.y;
    const ulong q_tile = group.z;
    const ulong M = SEISMIC_DIM_M;
    const ulong G = SEISMIC_DIM_G;
    const ulong W = SEISMIC_DIM_W;
    const ulong R = SEISMIC_DIM_R;
    const ulong EXT = SEISMIC_DIM_EXT;
    const ulong DR = SEISMIC_DIM_DR;
    const ulong RE = SEISMIC_DIM_RE;
    const ulong parts = SEISMIC_CONST_REL_BIAS_PARTS;
    const float scale = as_type<float>(uint(SEISMIC_PARAM_SCALE));

    if (part == 0u && q_tile == 0u) {
        for (ulong r = ulong(sg); r < M; r += 4u) {
            rel_bias_attn::append_kv_sg(key, value, destinations, history_key, history_value,
                r, kv_head, W, lane, seismic_words);
        }
    }

    if (!rel_bias_attn::has_shared_history_prefix(visible, M, R, seismic_words)) {
        const ulong total_q = M * G;
        const ulong q_start = q_tile * 32u;
        const ulong q_end = metal::min(q_start + 32u, total_q);
        const bool rq_cached = (DR > 0u && DR <= ulong(rel_bias_attn::MAX_RQ_REGS));
        for (ulong qi = q_start + ulong(sg); qi < q_end; qi += 4u) {
            const ulong row = qi / G;
            const ulong q_head = kv_head * G + (qi % G);
            const long total_keys = rel_bias_attn::count_total_keys(visible, fresh, row, R, M, seismic_words);
            const long chunk = metal::max(32L, (total_keys + long(parts) - 1L) / long(parts));
            const long lo_k = long(part) * chunk;
            const long hi_k = metal::min(lo_k + chunk, total_keys);
            float q_reg[rel_bias_attn::MAX_REGS];
            float acc[rel_bias_attn::MAX_REGS];
            float rq_reg[rel_bias_attn::MAX_RQ_REGS];
            const ulong q_base = row * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1;
            for (uint r_i = 0; r_i < 4u; ++r_i) {
                const ulong c = ulong(lane) + ulong(r_i) * 32u;
                q_reg[r_i] = element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale;
                acc[r_i] = 0.0f;
            }
            if (rq_cached)
                rel_bias_attn::load_rq_reg(rq_reg, rel_query, row, q_head, DR, seismic_words);
            float maximum = -INFINITY;
            float denominator = 0.0f;
            if (lo_k < hi_k) {
                rel_bias_attn::scan_range_sg(q_reg, acc, maximum, denominator,
                    rq_reg, rq_cached, key, value, rel_bias, rel_query, rel_proj,
                    visible, fresh, history_key, history_value,
                    row, q_head, kv_head, W, R, EXT, DR, RE, total_keys, lo_k, hi_k,
                    lane, seismic_words);
            }
            const ulong slot = (row * (SEISMIC_DIM_KV * G) + q_head) * parts + part;
            if (lane == 0u) {
                stats_out[slot * 2] = maximum;
                stats_out[slot * 2 + 1] = denominator;
            }
            if (denominator > 0.0f) {
                for (uint r_i = 0; r_i < 4u; ++r_i) {
                    const ulong c = ulong(lane) + ulong(r_i) * 32u;
                    partials_out[slot * 128u + c] = acc[r_i];
                }
            }
        }
        return;
    }

    rel_bias_attn::sg_verify_partial_impl<128u>(
        query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
        history_key, history_value, partials_out, stats_out, smem_raw,
        kv_head, part, q_tile, M, G, R, EXT, DR, RE, parts,
        scale, tid, sg, lane, seismic_words);
}

kernel void attention_rel_bias_partial(
    device const uchar *query [[buffer(SEISMIC_BUFFER_QUERY)]],
    device const uchar *key [[buffer(SEISMIC_BUFFER_KEY)]],
    device const uchar *value [[buffer(SEISMIC_BUFFER_VALUE)]],
    device const float *rel_bias [[buffer(SEISMIC_BUFFER_REL_BIAS)]],
    device const uchar *rel_query [[buffer(SEISMIC_BUFFER_REL_QUERY)]],
    device const uchar *rel_proj [[buffer(SEISMIC_BUFFER_REL_PROJ)]],
    device const int *visible [[buffer(SEISMIC_BUFFER_VISIBLE)]],
    device const int *fresh [[buffer(SEISMIC_BUFFER_FRESH)]],
    device const int *destinations [[buffer(SEISMIC_BUFFER_DESTINATIONS)]],
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    device float *partials_out [[buffer(SEISMIC_BUFFER_SCRATCH_PARTIALS)]],
    device float *stats_out [[buffer(SEISMIC_BUFFER_SCRATCH_STATISTICS)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    threadgroup uchar *smem_raw [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong kv_head = group.x;
    const ulong part = group.y;
    const ulong row = group.z;
    const ulong M = SEISMIC_DIM_M;
    const ulong G = SEISMIC_DIM_G;
    const ulong W = SEISMIC_DIM_W;
    const ulong R = SEISMIC_DIM_R;
    const ulong EXT = SEISMIC_DIM_EXT;
    const ulong DR = SEISMIC_DIM_DR;
    const ulong RE = SEISMIC_DIM_RE;
    const ulong parts = SEISMIC_CONST_REL_BIAS_PARTS;
    const float scale = as_type<float>(uint(SEISMIC_PARAM_SCALE));

    if (part == 0u && sg == 0u) {
        rel_bias_attn::append_kv_sg(key, value, destinations, history_key, history_value,
            row, kv_head, W, lane, seismic_words);
    }

#if ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16
    const bool fast128 = (W == 128u
        && SEISMIC_HISTORY_KEY_STRIDE_2 == 1u && SEISMIC_HISTORY_VALUE_STRIDE_2 == 1u
        && SEISMIC_KEY_STRIDE_2 == 1u && SEISMIC_VALUE_STRIDE_2 == 1u
        && (SEISMIC_HISTORY_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_HISTORY_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_HISTORY_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_HISTORY_VALUE_STRIDE_1 & 7u) == 0u
        && (SEISMIC_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 7u) == 0u);
    if (fast128) {
        rel_bias_attn::grouped_partial_128_fast<4u>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, smem_raw,
            kv_head, part, row, M, G, R, EXT, DR, RE, parts, scale, tid, sg, lane, seismic_words);
        return;
    }
#endif

    threadgroup float *kv_smem = reinterpret_cast<threadgroup float *>(smem_raw);
    if (W <= 128u) {
        rel_bias_attn::grouped_partial_impl<4u, 4u>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, kv_smem, 16,
            kv_head, part, row, M, G, W, R, EXT, DR, RE, parts, scale, tid, sg, lane, seismic_words);
    } else {
        rel_bias_attn::grouped_partial_impl<2u, rel_bias_attn::MAX_REGS>(
            query, key, value, rel_bias, rel_query, rel_proj, visible, fresh,
            history_key, history_value, partials_out, stats_out, kv_smem, 8,
            kv_head, part, row, M, G, W, R, EXT, DR, RE, parts, scale, tid, sg, lane, seismic_words);
    }
}

kernel void attention_rel_bias_merge(
    device const uchar *gate [[buffer(SEISMIC_BUFFER_GATE)]],
    device const float *sinks [[buffer(SEISMIC_BUFFER_SINKS)]],
    device const float *partials_in [[buffer(SEISMIC_BUFFER_SCRATCH_PARTIALS)]],
    device const float *stats_in [[buffer(SEISMIC_BUFFER_SCRATCH_STATISTICS)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const ulong q_head = group.x;
    const ulong row = group.y;
    const ulong W = SEISMIC_DIM_W;
    const ulong U = SEISMIC_DIM_U;
    const ulong SK = SEISMIC_DIM_SK;
    const ulong parts = SEISMIC_CONST_REL_BIAS_PARTS;
    const int gate_function = int(SEISMIC_PARAM_GATE_FUNCTION);
    const ulong base_slot = (row * (SEISMIC_DIM_KV * SEISMIC_DIM_G) + q_head) * parts;

    float overall_m = -INFINITY;
    for (ulong p = 0; p < parts; ++p)
        overall_m = metal::max(overall_m, stats_in[(base_slot + p) * 2]);

    float total = 0.0f;
    float acc[rel_bias_attn::MAX_REGS];
    for (uint r_i = 0; r_i < rel_bias_attn::MAX_REGS; ++r_i)
        acc[r_i] = 0.0f;

    const uint regs = uint((W + 31u) / 32u);
    for (ulong p = 0; p < parts; ++p) {
        const float pm = stats_in[(base_slot + p) * 2];
        const float pl = stats_in[(base_slot + p) * 2 + 1];
        if (pl > 0.0f) {
            const float w = metal::exp(pm - overall_m);
            total = metal::fma(pl, w, total);
            const ulong p_off = (base_slot + p) * W;
            for (uint r_i = 0; r_i < regs; ++r_i) {
                const ulong c = ulong(tid) + ulong(r_i) * 32u;
                if (c < W)
                    acc[r_i] = metal::fma(partials_in[p_off + c], w, acc[r_i]);
            }
        }
    }

    if (SK > 0u) {
        const float sink = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1];
        if (sink > overall_m) {
            const float rescale = overall_m > -INFINITY ? metal::exp(overall_m - sink) : 0.0f;
            total = total * rescale + 1.0f;
            for (uint r_i = 0; r_i < regs; ++r_i)
                acc[r_i] *= rescale;
        } else if (overall_m > -INFINITY) {
            total += metal::exp(sink - overall_m);
        }
    }
    const float denom = metal::max(total, 1e-30f);
    const element::Out<activation::Act> result(result_cells);
    const ulong out_base = row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1;
    const ulong g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
    for (uint r_i = 0; r_i < regs; ++r_i) {
        const ulong c = ulong(tid) + ulong(r_i) * 32u;
        if (c < W) {
            float val = acc[r_i] / denom;
            if (U > 0u) {
                const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                val = rel_bias_attn::gated_column(val, gv, gate_function);
            }
            result.put(out_base + c * SEISMIC_RESULT_0_STRIDE_2, val);
        }
    }
}

kernel void attention_rel_bias_prefill(
    device const uchar *query [[buffer(SEISMIC_BUFFER_QUERY)]],
    device const uchar *gate [[buffer(SEISMIC_BUFFER_GATE)]],
    device const uchar *key [[buffer(SEISMIC_BUFFER_KEY)]],
    device const uchar *value [[buffer(SEISMIC_BUFFER_VALUE)]],
    device const float *rel_bias [[buffer(SEISMIC_BUFFER_REL_BIAS)]],
    device const uchar *rel_query [[buffer(SEISMIC_BUFFER_REL_QUERY)]],
    device const uchar *rel_proj [[buffer(SEISMIC_BUFFER_REL_PROJ)]],
    device const float *sinks [[buffer(SEISMIC_BUFFER_SINKS)]],
    device const int *visible [[buffer(SEISMIC_BUFFER_VISIBLE)]],
    device const int *fresh [[buffer(SEISMIC_BUFFER_FRESH)]],
    device const int *destinations [[buffer(SEISMIC_BUFFER_DESTINATIONS)]],
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    threadgroup uchar *shared_raw [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong q_head = group.x;
    const ulong tile_row0 = ulong(group.y) * 32u;
    const ulong M = SEISMIC_DIM_M;
    const ulong G = SEISMIC_DIM_G;
    const ulong kv_head = q_head / G;
    const ulong W = SEISMIC_DIM_W;
    const ulong R = SEISMIC_DIM_R;
    const ulong EXT = SEISMIC_DIM_EXT;
    const ulong DR = SEISMIC_DIM_DR;
    const ulong RE = SEISMIC_DIM_RE;
    const ulong U = SEISMIC_DIM_U;
    const ulong SK = SEISMIC_DIM_SK;
    const float scale = as_type<float>(uint(SEISMIC_PARAM_SCALE));
    const int gate_function = int(SEISMIC_PARAM_GATE_FUNCTION);
    const ulong tile_end = metal::min(tile_row0 + 32u, M);

    if ((q_head % G) == 0u) {
        for (ulong row = tile_row0 + ulong(sg); row < tile_end; row += 4u) {
            rel_bias_attn::append_kv_sg(key, value, destinations, history_key, history_value,
                row, kv_head, W, lane, seismic_words);
        }
    }

    const element::Out<activation::Act> result(result_cells);
    if (W == 128u) {
        rel_bias_attn::sg_prefill_impl<128u>(
            query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
            visible, fresh, history_key, history_value, result, shared_raw,
            q_head, kv_head, tile_row0, M, R, EXT, DR, RE, U, SK,
            scale, gate_function, tid, sg, lane, seismic_words);
        return;
    }
    if (W == 64u) {
        rel_bias_attn::sg_prefill_impl<64u>(
            query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
            visible, fresh, history_key, history_value, result, shared_raw,
            q_head, kv_head, tile_row0, M, R, EXT, DR, RE, U, SK,
            scale, gate_function, tid, sg, lane, seismic_words);
        return;
    }

    // 4-simdgroup scalar fallback for other head widths.
    const uint regs = uint((W + 31u) / 32u);
    const bool rq_cached = (DR > 0u && DR <= ulong(rel_bias_attn::MAX_RQ_REGS));
    for (ulong row = tile_row0 + ulong(sg); row < tile_end; row += 4u) {
        const long total_keys = rel_bias_attn::count_total_keys(visible, fresh, row, R, M, seismic_words);
        float q_reg[rel_bias_attn::MAX_REGS];
        float acc[rel_bias_attn::MAX_REGS];
        float rq_reg[rel_bias_attn::MAX_RQ_REGS];
        if (rq_cached)
            rel_bias_attn::load_rq_reg(rq_reg, rel_query, row, q_head, DR, seismic_words);
        const ulong q_base = row * SEISMIC_QUERY_STRIDE_0 + q_head * SEISMIC_QUERY_STRIDE_1;
        for (uint r_i = 0; r_i < rel_bias_attn::MAX_REGS; ++r_i) {
            const ulong c = ulong(lane) + ulong(r_i) * 32u;
            q_reg[r_i] = c < W
                ? element::at<activation::Act>(query, q_base + c * SEISMIC_QUERY_STRIDE_2) * scale
                : 0.0f;
            acc[r_i] = 0.0f;
        }
        float maximum = -INFINITY;
        float denominator = 0.0f;
        if (total_keys > 0) {
            rel_bias_attn::scan_range_sg(q_reg, acc, maximum, denominator,
                rq_reg, rq_cached, key, value, rel_bias, rel_query, rel_proj,
                visible, fresh, history_key, history_value,
                row, q_head, kv_head, W, R, EXT, DR, RE, total_keys, 0L, total_keys,
                lane, seismic_words);
        }
        float total = denominator;
        if (SK > 0u) {
            const float sink = sinks[(row % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1];
            if (sink > maximum) {
                const float rescale = maximum > -INFINITY ? metal::exp(maximum - sink) : 0.0f;
                total = total * rescale + 1.0f;
                for (uint r_i = 0; r_i < regs; ++r_i)
                    acc[r_i] *= rescale;
            } else if (maximum > -INFINITY) {
                total += metal::exp(sink - maximum);
            }
        }
        const float denom = metal::max(total, 1e-30f);
        const ulong out_base = row * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1;
        const ulong g_base = row * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
        for (uint r_i = 0; r_i < regs; ++r_i) {
            const ulong c = ulong(lane) + ulong(r_i) * 32u;
            if (c < W) {
                float val = acc[r_i] / denom;
                if (U > 0u) {
                    const float gv = element::at<activation::Act>(gate, g_base + (c % U) * SEISMIC_GATE_STRIDE_2);
                    val = rel_bias_attn::gated_column(val, gv, gate_function);
                }
                result.put(out_base + c * SEISMIC_RESULT_0_STRIDE_2, val);
            }
        }
    }
}
