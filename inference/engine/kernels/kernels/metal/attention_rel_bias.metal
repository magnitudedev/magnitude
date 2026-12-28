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
    constant ulong *seismic_words, uint num_threads = 128u) {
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

    const bool active_sg = (sg < 4u);
    const ulong row = tile_row0 + ulong(sg * 8u + fm);
    const bool valid_row = active_sg && (row < M);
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
        for (uint idx = tid; idx < BM * W_V4; idx += num_threads) {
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
        for (uint i = tid; i < BM * W_CONST; i += num_threads) {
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
    if (active_sg) {
        _Pragma("clang loop unroll(full)")
        for (uint d = 0; d < DB; ++d)
            simdgroup_load(q_frag[d], k_tile + sg * 8u * PITCH + d * 8u, PITCH);
    }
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
                    for (uint idx = tid; idx < BN * W_V4; idx += num_threads) {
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
                    for (uint idx = tid; idx < BN * W_V4; idx += num_threads) {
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
                    for (uint i = tid; i < BN * W_CONST; i += num_threads) {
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
                if (active_sg) {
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
                }

                // If single-buffer (F32), wait for K reads then stage V into v_tile (== k_tile).
                if (!DUAL_TILE) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < BN * W_CONST; i += num_threads) {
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
                if (active_sg) {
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
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        ord += (r_hi - r_lo);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active_sg)
        return;

    float inv_denom = 0.0f;
    if (valid_row) {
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
        inv_denom = rescale / metal::max(total, 1e-30f);
    }

    // Stage each simdgroup's output fragments through `shared_raw` via
    // `simdgroup_store` and publish coalesced rows to `result` (avoiding direct
    // `thread_elements()` scattered device stores on Metal 4).
    constexpr uint TOTAL_STAGE_BYTES = (DUAL_TILE ? 2u : 1u) * BN * PITCH * uint(sizeof(Operand));
    constexpr uint PER_SG_FLOATS = TOTAL_STAGE_BYTES / (4u * uint(sizeof(float)));
    constexpr uint CHUNK_DB = (PER_SG_FLOATS / 64u) < DB ? (PER_SG_FLOATS / 64u) : DB;
    static_assert(CHUNK_DB >= 1u, "each simdgroup stages at least one 8x8 output tile");
    threadgroup float *stage = reinterpret_cast<threadgroup float *>(shared_raw) + sg * (CHUNK_DB * 64u);
    if (fn == 0u)
        stage[fm] = inv_denom;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float lane_inv = (lane < 8u) ? stage[lane] : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint d0 = 0u; d0 < DB; d0 += CHUNK_DB) {
        const uint chunk = metal::min(CHUNK_DB, DB - d0);
        const uint chunk_cols = chunk * 8u;
        _Pragma("clang loop unroll(full)")
        for (uint dc = 0u; dc < CHUNK_DB; ++dc) {
            if (d0 + dc < DB)
                simdgroup_store(out_frag[d0 + dc], stage + dc * 8u, chunk_cols);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r_off = 0u; r_off < 8u; ++r_off) {
            const float row_inv = simd_shuffle(lane_inv, ushort(r_off));
            const ulong r = tile_row0 + ulong(sg * 8u + r_off);
            if (r >= M)
                continue;
            const ulong out_base = r * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1;
            const ulong g_base = r * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1;
            threadgroup const float *src = stage + r_off * chunk_cols;
            for (uint c = lane; c < chunk_cols; c += 32u) {
                const ulong col = ulong(d0 * 8u + c);
                float val = src[c] * row_inv;
                if (U > 0u) {
                    const float gv = element::at<activation::Act>(gate, g_base + (col % U) * SEISMIC_GATE_STRIDE_2);
                    val = gated_column(val, gv, gate_function);
                }
                result.put(out_base + col * SEISMIC_RESULT_0_STRIDE_2, val);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if SEISMIC_HAS_TENSOR_OPS && defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 \
    && (ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16)

// ---------------------------------------------------------------------------
// Metal 4 Tensor-Operation (matmul2d) Direct-NAX Register-Only Prefill (W == 128)
//
// Each threadgroup owns ONE `kv_head`, `QT = 16` query rows, and up to 4 query
// heads (`num_sg = min(G, 4)`, 1 simdgroup per head); each active simdgroup
// owns 16 query rows of ONE query head (`ROWS = 16`, `KEYS = 16`, `WINDOW = 128`).
// Query tiles dispatch last-first (`tile = num_row_tiles - 1 - group.y`) for
// causal load balance.
//
// - Fast path (`can_direct_kv`: unit-stride aligned Q/K/V, `slab_rows >= 16` or
//   `R == 0`, `M >= 16`): streams `Q`, `K`, `V` straight through L1-resident
//   `device` `matmul2d` tensors (zero `q[64]` register pin!) and splits each span
//   at `bias_split` (multiple of `KEYS = 16`):
//   * Phase A (non-bias): ZERO `rel_query`/`rel_proj` live registers or bias
//     work, unmasked whole tiles bypass all bounds checks.
//   * Phase B (bias-eligible): common in-range `DR = 16, RE >= 32` tiles evaluate
//     `rel_query[16 x 16] @ rel_proj[32 x 16]^T` via NAX `matmul2d(16, 32, 16)`
//     directly from `device` tensors into per-simdgroup `float` threadgroup storage
//     (`2,112 B/SG`, ZERO `threadgroup_barrier`s); edge/ragged/`EXT` tiles use
//     unpinned L1 reads + bounded scalar dot.
// - Isolated `__attribute__((noinline))` fallback handles non-unit strides or
//   `slab_rows < 16` using a single `KEYS * (W + 8)` (`4,352 B`) staged tile so
//   its `q` cooperative registers never bloat the fast path.
// ---------------------------------------------------------------------------
inline long sg_reduce_long(long v, bool is_min) {
    uint2 u = as_type<uint2>(v);
    for (ushort m = 16u; m > 0u; m >>= 1u) {
        uint2 o = uint2(simd_shuffle_xor(u.x, m), simd_shuffle_xor(u.y, m));
        long ov = as_type<long>(o);
        v = is_min ? metal::min(v, ov) : metal::max(v, ov);
        u = as_type<uint2>(v);
    }
    return v;
}

inline float eval_rp4_slot_dot(device const uchar *rel_proj, ulong rp_s0, long d,
    float4 qe0, float4 qo0, float4 qe1, float4 qo1) {
    using Storage = typename activation::Act::storage;
    device const uint4 *rp4 = reinterpret_cast<device const uint4 *>(
        reinterpret_cast<device const Storage *>(rel_proj) + ulong(d) * rp_s0);
    float4 e0, o0, e1, o1;
    activation::Act::split8(rp4[0], e0, o0);
    activation::Act::split8(rp4[1], e1, o1);
    float4 rb4 = e0 * qe0;
    rb4 = metal::fma(o0, qo0, rb4);
    rb4 = metal::fma(e1, qe1, rb4);
    rb4 = metal::fma(o1, qo1, rb4);
    return (rb4.x + rb4.y) + (rb4.z + rb4.w);
}

inline void m4_read_span_bounds(
    device const int *visible, device const int *fresh,
    ulong row, ulong span, bool is_fresh, ulong M,
    thread long &lo, thread long &hi, constant ulong *seismic_words) {
    lo = !is_fresh
        ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1]
        : fresh[row * SEISMIC_FRESH_STRIDE_0];
    hi = !is_fresh
        ? visible[row * SEISMIC_VISIBLE_STRIDE_0 + span * SEISMIC_VISIBLE_STRIDE_1 + SEISMIC_VISIBLE_STRIDE_2]
        : fresh[row * SEISMIC_FRESH_STRIDE_0 + SEISMIC_FRESH_STRIDE_1];
    if (is_fresh && hi > long(M))
        hi = long(M);
}

template <typename HistPlane>
inline void m4_stage_kv_16(
    threadgroup typename activation::Act::native *staged_kv,
    HistPlane history_plane, device const uchar *dev_ptr,
    ulong slab_rows, ulong h_s0, ulong h_s1, ulong h_s2,
    ulong d_s0, ulong d_s1, ulong d_s2,
    bool is_fresh, long k_first, long uhi, ulong kv_head,
    uint tid, uint num_threads, uint keys, uint w_const, int32_t stage_pitch) {
    using Operand = typename activation::Act::native;
    using Storage = typename activation::Act::storage;
    for (uint i = tid; i < keys * w_const; i += num_threads) {
        const uint r = i / w_const;
        const uint c = i % w_const;
        const long tok = k_first + long(r);
        Operand val = Operand(0.0f);
        if (tok < uhi) {
            if (!is_fresh) {
                device const Storage *hp = slab::view(
                    slab::row_entry(history_plane, ulong(tok), slab_rows, h_s0)) + kv_head * h_s1;
                val = Operand(activation::Act::load(hp[ulong(c) * h_s2]));
            } else {
                val = Operand(element::at<activation::Act>(dev_ptr,
                    ulong(tok) * d_s0 + kv_head * d_s1 + ulong(c) * d_s2));
            }
        }
        staged_kv[r * uint(stage_pitch) + c] = val;
    }
}

template <typename Operand, typename HistK, typename HistV>
inline void m4_slab_slice(
    bool is_fresh, long k_first, long end_k, ulong slab_rows, ulong M,
    ulong kv_head, ulong hk_s1, ulong hv_s1,
    device const uchar *key, device const uchar *value,
    HistK history_key, HistV history_value,
    thread long &slab_base, thread long &buf_end, thread long &seg_end,
    device const Operand *thread &base_k, device const Operand *thread &base_v,
    constant ulong *seismic_words) {
    const ulong slab_idx = (!is_fresh) ? (ulong(k_first) / slab_rows) : 0ul;
    slab_base = (!is_fresh) ? long(slab_idx * slab_rows) : 0L;
    buf_end = (!is_fresh) ? (slab_base + long(slab_rows)) : long(M);
    seg_end = (!is_fresh) ? metal::min(end_k, buf_end) : end_k;
    base_k = is_fresh
        ? (reinterpret_cast<device const Operand *>(key) + kv_head * SEISMIC_KEY_STRIDE_1)
        : (slab::region<Operand>(history_key, slab_idx) + kv_head * hk_s1);
    base_v = is_fresh
        ? (reinterpret_cast<device const Operand *>(value) + kv_head * SEISMIC_VALUE_STRIDE_1)
        : (slab::region<Operand>(history_value, slab_idx) + kv_head * hv_s1);
}

template <typename ScoresTensor, typename PTensor, typename OutputTensor>
inline void m4_absorb_scores_16(
    thread ScoresTensor &scores, thread PTensor &p, thread OutputTensor &output,
    thread float (&maximum)[2], thread float (&denominator)[2]) {
    using Operand = typename activation::Act::native;
    constexpr uint16_t ELEMENTS = 8u;
    constexpr uint16_t OUTPUTS = 64u;
    constexpr float LAZY = 2.0f;
    const auto slot = [](uint i) -> uint { return (i >> 2u) & 1u; };
    const auto row_maximum = [](float val) -> float {
        val = metal::max(val, simd_shuffle_xor(val, ushort(1)));
        return metal::max(val, simd_shuffle_xor(val, ushort(8)));
    };

    float tile_maximum[2] = {NEG_INF, NEG_INF};
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ELEMENTS; ++i)
        tile_maximum[slot(i)] = metal::max(tile_maximum[slot(i)], scores[i]);

    float carry[2];
    bool rescale = false;
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        const float peak = row_maximum(tile_maximum[h]);
        carry[h] = 1.0f;
        if (peak > -1e30f && peak > maximum[h] + LAZY) {
            carry[h] = (maximum[h] > -1e30f) ? metal::fast::exp2(maximum[h] - peak) : 0.0f;
            maximum[h] = peak;
            rescale = true;
        }
    }

    float tile_sum[2] = {0.0f, 0.0f};
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ELEMENTS; ++i) {
        const uint h = slot(i);
        const float next = maximum[h];
        const float prob = (next > -1e30f && scores[i] > -1e30f) ? metal::fast::exp2(scores[i] - next) : 0.0f;
        p[i] = Operand(prob);
        tile_sum[h] += prob;
    }
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h)
        denominator[h] = metal::fma(denominator[h], carry[h], tile_sum[h]);
    if (rescale) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < OUTPUTS; ++i)
            output[i] *= carry[slot(i)];
    }
}

template <typename ScoresTensor, typename PTensor, typename OutputTensor>
inline void m4_absorb_no_bias_16(
    thread ScoresTensor &scores, thread PTensor &p, thread OutputTensor &output,
    thread float (&maximum)[2], thread float (&denominator)[2],
    const thread long (&r_lo)[2], const thread long (&r_hi)[2],
    long k_first, long k_next, long load_start, bool common_tile, float scale_log2e) {
    constexpr uint16_t ELEMENTS = 8u;
    const auto slot = [](uint i) -> uint { return (i >> 2u) & 1u; };
    if (common_tile) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ELEMENTS; ++i)
            scores[i] *= scale_log2e;
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ELEMENTS; ++i) {
            const uint h = slot(i);
            const long key_pos = load_start + long(scores.get_multidimensional_index(i)[0]);
            const long rlo_eff = metal::max(k_first, r_lo[h]);
            const long rhi_eff = metal::min(k_next, r_hi[h]);
            scores[i] = (key_pos >= rlo_eff && key_pos < rhi_eff) ? (scores[i] * scale_log2e) : NEG_INF;
        }
    }
    m4_absorb_scores_16(scores, p, output, maximum, denominator);
}

template <typename ScoresTensor, typename PTensor, typename OutputTensor>
inline void m4_absorb_bias_general_16(
    thread ScoresTensor &scores, thread PTensor &p, thread OutputTensor &output,
    thread float (&maximum)[2], thread float (&denominator)[2],
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    const thread ulong (&row_slot)[2], const thread long (&r_lo)[2], const thread long (&r_hi)[2],
    const thread long (&base_d)[2],
    ulong M, ulong q_head, ulong EXT, ulong DR, ulong RE,
    long k_first, long k_next, long load_start, bool common_tile, bool bias_all_in_range,
    bool cache_rq16, float scale, constant ulong *seismic_words) {
    using Storage = typename activation::Act::storage;
    constexpr uint16_t ELEMENTS = 8u;
    const ulong rp_s0 = SEISMIC_REL_PROJ_STRIDE_0;
    const ulong rb_s2 = SEISMIC_REL_BIAS_STRIDE_2;

    if (cache_rq16) {
        device const Storage *rq_ptr = reinterpret_cast<device const Storage *>(rel_query);
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            float4 qe0(0.0f), qo0(0.0f), qe1(0.0f), qo1(0.0f);
            if (row_slot[h] < M) {
                const ulong rq_off = row_slot[h] * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
                device const uint4 *rq4 = reinterpret_cast<device const uint4 *>(rq_ptr + rq_off);
                activation::Act::split8(rq4[0], qe0, qo0);
                activation::Act::split8(rq4[1], qe1, qo1);
            }
            if (common_tile && bias_all_in_range) {
                const long d_base_h = base_d[h] - load_start;
                _Pragma("clang loop unroll(full)")
                for (uint16_t j = 0; j < 4u; ++j) {
                    const uint16_t i = uint16_t(h * 4u + j);
                    const long d = d_base_h - long(scores.get_multidimensional_index(i)[0]);
                    const float rb = eval_rp4_slot_dot(rel_proj, rp_s0, d, qe0, qo0, qe1, qo1);
                    scores[i] = metal::fma(scores[i], scale, rb) * LOG2E;
                }
            } else {
                const long rlo_eff = metal::max(k_first, r_lo[h]);
                const long rhi_eff = metal::min(k_next, r_hi[h]);
                const long d_base_h = base_d[h];
                _Pragma("clang loop unroll(full)")
                for (uint16_t j = 0; j < 4u; ++j) {
                    const uint16_t i = uint16_t(h * 4u + j);
                    const long key_pos = load_start + long(scores.get_multidimensional_index(i)[0]);
                    float s = NEG_INF;
                    if (key_pos >= rlo_eff && key_pos < rhi_eff) {
                        s = scores[i] * scale;
                        const long d = d_base_h - key_pos;
                        if (d >= 0L && ulong(d) < RE)
                            s += eval_rp4_slot_dot(rel_proj, rp_s0, d, qe0, qo0, qe1, qo1);
                        s *= LOG2E;
                    }
                    scores[i] = s;
                }
            }
        }
        m4_absorb_scores_16(scores, p, output, maximum, denominator);
        return;
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ELEMENTS; ++i) {
        const uint h = (i >> 2u) & 1u;
        const long key_pos = load_start + long(scores.get_multidimensional_index(i)[0]);
        const long rlo_eff = metal::max(k_first, r_lo[h]);
        const long rhi_eff = metal::min(k_next, r_hi[h]);
        float s = NEG_INF;
        if (key_pos >= rlo_eff && key_pos < rhi_eff) {
            s = scores[i] * scale;
            const long d = base_d[h] - key_pos;
            if (DR > 0u) {
                if (d >= 0L && ulong(d) < RE && row_slot[h] < M) {
                    const ulong rq_off = row_slot[h] * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1;
                    const ulong rb_off = row_slot[h] * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1;
                    float dummy_rq[MAX_RQ_REGS];
                    s += eval_rel_bias_cached(dummy_rq, false, rel_query, rel_proj, rel_bias,
                        rb_off, rq_off, EXT, DR, RE, d, seismic_words);
                }
            } else if (EXT > 0u && d >= 0L && ulong(d) < EXT && row_slot[h] < M) {
                const ulong rb_off = row_slot[h] * SEISMIC_REL_BIAS_STRIDE_0 + q_head * SEISMIC_REL_BIAS_STRIDE_1;
                s += rel_bias[rb_off + ulong(d) * rb_s2];
            }
            s *= LOG2E;
        }
        scores[i] = s;
    }
    m4_absorb_scores_16(scores, p, output, maximum, denominator);
}

template <typename OutputTensor>
inline void m4_store_output_16(
    thread const OutputTensor &output,
    const thread float (&denominator)[2], const thread float (&maximum)[2],
    const thread ulong (&row_slot)[2], ulong first_token, ulong logical_first, ulong logical_end,
    ulong q_head, ulong M, ulong U, ulong SK, int gate_function,
    device const float *sinks, device const uchar *gate, element::Out<activation::Act> result,
    constant ulong *seismic_words) {
    constexpr uint16_t OUTPUTS = 64u;
    const auto row_sum = [](float val) -> float {
        val += simd_shuffle_xor(val, ushort(1));
        return val + simd_shuffle_xor(val, ushort(8));
    };
    float inv_denom[2];
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        const ulong r_tok = row_slot[h];
        float total = row_sum(denominator[h]);
        float rescale = 1.0f;
        if (SK > 0u && r_tok < M) {
            const float sink_log2 = sinks[(r_tok % SK) * SEISMIC_SINKS_STRIDE_0 + q_head * SEISMIC_SINKS_STRIDE_1] * LOG2E;
            if (sink_log2 > maximum[h]) {
                rescale = (maximum[h] > -1e30f) ? metal::fast::exp2(maximum[h] - sink_log2) : 0.0f;
                total = total * rescale + 1.0f;
            } else if (maximum[h] > -1e30f) {
                total += metal::fast::exp2(sink_log2 - maximum[h]);
            }
        }
        inv_denom[h] = rescale / metal::max(total, 1e-30f);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < OUTPUTS; ++i) {
        const auto idx = output.get_multidimensional_index(i);
        const ulong r_tok = first_token + ulong(idx[1]);
        if (r_tok < logical_first || r_tok >= logical_end)
            continue;
        const ulong c = ulong(idx[0]);
        float val = output[i] * inv_denom[(i >> 2u) & 1u];
        if (U > 0u) {
            const ulong g_off = r_tok * SEISMIC_GATE_STRIDE_0 + q_head * SEISMIC_GATE_STRIDE_1
                + (c % U) * SEISMIC_GATE_STRIDE_2;
            val = gated_column(val, element::at<activation::Act>(gate, g_off), gate_function);
        }
        const ulong out_off = r_tok * SEISMIC_RESULT_0_STRIDE_0 + q_head * SEISMIC_RESULT_0_STRIDE_1
            + c * SEISMIC_RESULT_0_STRIDE_2;
        result.put(out_off, val);
    }
}

__attribute__((noinline))
inline void m4_prefill_fallback_128(
    device const uchar *query, device const uchar *gate,
    device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const float *sinks, device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    element::Out<activation::Act> result,
    threadgroup uchar *shared_raw,
    ulong kv_head, ulong g_group, ulong tile_row0,
    ulong M, ulong G, ulong R, ulong EXT, ulong DR, ulong RE, ulong U, ulong SK,
    float scale, int gate_function, uint num_sg, uint tid, uint sg, uint lane,
    constant ulong *seismic_words) {
    using Operand = typename activation::Act::native;
    using Storage = typename activation::Act::storage;
    constexpr uint ROWS = uint(SEISMIC_CONST_REL_BIAS_M4_ROWS);
    constexpr uint KEYS = uint(SEISMIC_CONST_REL_BIAS_M4_KEYS);
    constexpr uint W_CONST = 128u;
    constexpr uint WINDOW = 128u;
    constexpr uint QUERIES = ROWS * W_CONST / 32u;
    constexpr uint OUTPUTS = ROWS * WINDOW / 32u;
    constexpr int32_t STAGE_PITCH = int32_t(W_CONST + uint(SEISMIC_CONST_REL_BIAS_M4_STAGE_PAD));

    typedef metal::extents<int32_t, W_CONST, KEYS> k_extents;
    typedef metal::extents<int32_t, WINDOW, KEYS> v_extents;
    typedef metal::extents<int32_t, KEYS, ROWS> s_extents;
    typedef metal::tensor<device Operand, s_extents, metal::tensor_inline> p_dev_tensor;
    typedef metal::tensor<threadgroup Operand, k_extents, metal::tensor_inline> k_stg_tensor;
    typedef metal::tensor<threadgroup Operand, v_extents, metal::tensor_inline> v_stg_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, KEYS, W_CONST, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> score_op;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, WINDOW, KEYS, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> output_op;

    const uint num_threads = num_sg * 32u;
    const ulong g_idx = g_group + ulong(sg);
    const ulong logical_first = tile_row0;
    const ulong logical_end = metal::min(logical_first + ulong(ROWS), M);
    const bool active_head = (g_idx < G) && (logical_first < M);
    const ulong q_head = kv_head * G + ((g_idx < G) ? g_idx : (G - 1ul));
    const ulong first_token = metal::min(logical_first, (M >= ulong(ROWS)) ? (M - ulong(ROWS)) : 0ul);

    score_op score;
    output_op product;
    auto q = score.template get_left_input_cooperative_tensor<Operand, Operand, float>();
    auto scores = score.template get_destination_cooperative_tensor<p_dev_tensor, k_stg_tensor, float>();
    auto p = product.template get_left_input_cooperative_tensor<Operand, Operand, float>();
    auto output = product.template get_destination_cooperative_tensor<p_dev_tensor, v_stg_tensor, float>();

    if (active_head) {
        const ulong q_s0 = SEISMIC_QUERY_STRIDE_0;
        const ulong q_s1 = SEISMIC_QUERY_STRIDE_1;
        const ulong q_s2 = SEISMIC_QUERY_STRIDE_2;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < QUERIES; ++i) {
            const auto idx = q.get_multidimensional_index(i);
            const ulong r_tok = first_token + ulong(idx[1]);
            q[i] = (r_tok < M)
                ? Operand(element::at<activation::Act>(query, r_tok * q_s0 + q_head * q_s1 + ulong(idx[0]) * q_s2))
                : Operand(0.0f);
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < OUTPUTS; ++i)
            output[i] = 0.0f;
    }

    ulong row_slot[2];
    long total_keys[2];
    long ord[2] = {0L, 0L};
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        const ulong rt = first_token + ulong(scores.get_multidimensional_index(uint16_t(4u * h))[1]);
        row_slot[h] = rt;
        total_keys[h] = (active_head && rt < M) ? count_total_keys(visible, fresh, rt, R, M, seismic_words) : 0L;
    }

    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const ulong hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
    const ulong bias_limit = (DR > 0u) ? RE : EXT;
    const float scale_log2e = scale * LOG2E;
    const bool cache_rq16 = (DR == 16u
        && SEISMIC_REL_QUERY_STRIDE_2 == 1u
        && (SEISMIC_REL_QUERY_STRIDE_0 & 7u) == 0u
        && (SEISMIC_REL_QUERY_STRIDE_1 & 7u) == 0u
        && (ulong(rel_query) & 15ul) == 0ul
        && SEISMIC_REL_PROJ_STRIDE_1 == 1u
        && (SEISMIC_REL_PROJ_STRIDE_0 & 7u) == 0u
        && (ulong(rel_proj) & 15ul) == 0ul);

    threadgroup Operand *staged_kv = reinterpret_cast<threadgroup Operand *>(shared_raw);
    k_stg_tensor k_stg(staged_kv, k_extents(), metal::array<int32_t, 2>{1, STAGE_PITCH});
    v_stg_tensor v_stg(staged_kv, v_extents(), metal::array<int32_t, 2>{1, STAGE_PITCH});

    for (ulong span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long ulo = 0x7fffffffL, uhi = -1L;
        for (ulong r = logical_first; r < logical_end; ++r) {
            long lo, hi;
            m4_read_span_bounds(visible, fresh, r, span, is_fresh, M, lo, hi, seismic_words);
            if (hi > lo && lo >= 0L) {
                ulo = metal::min(ulo, lo);
                uhi = metal::max(uhi, hi);
            }
        }

        long r_lo[2], r_hi[2], base_d[2];
        long bmin_acc = 0x7fffffffffffffffL, bmax_acc = -0x7fffffffffffffffL - 1L;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            const ulong rt = row_slot[h];
            long lo = 0L, hi = 0L;
            if (active_head && rt < M)
                m4_read_span_bounds(visible, fresh, rt, span, is_fresh, M, lo, hi, seismic_words);
            const bool has_keys = active_head && (hi > lo) && (lo >= 0L);
            r_lo[h] = has_keys ? lo : 0L;
            r_hi[h] = has_keys ? hi : 0L;
            base_d[h] = has_keys ? ((total_keys[h] - 1L) - ord[h] + lo) : 0L;
            if (has_keys) {
                bmin_acc = metal::min(bmin_acc, base_d[h]);
                bmax_acc = metal::max(bmax_acc, base_d[h]);
            }
        }

        if (uhi > ulo) {
            long span_base_min = 0x7fffffffffffffffL;
            long span_base_max = -0x7fffffffffffffffL - 1L;
            if (bias_limit > 0u) {
                long sg_bmin = sg_reduce_long(bmin_acc, true);
                long sg_bmax = sg_reduce_long(bmax_acc, false);
                threadgroup long *t_min = reinterpret_cast<threadgroup long *>(staged_kv);
                threadgroup long *t_max = t_min + num_sg;
                if (lane == 0u) {
                    t_min[sg] = sg_bmin;
                    t_max[sg] = sg_bmax;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                long mn = t_min[0], mx = t_max[0];
                for (uint s = 1u; s < num_sg; ++s) {
                    mn = metal::min(mn, t_min[s]);
                    mx = metal::max(mx, t_max[s]);
                }
                span_base_min = mn;
                span_base_max = mx;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (long k_first = ulo; k_first < uhi; k_first += long(KEYS)) {
                const long k_next = metal::min(k_first + long(KEYS), uhi);
                m4_stage_kv_16(staged_kv, history_key, key, slab_rows, hk_s0, hk_s1, hk_s2,
                    SEISMIC_KEY_STRIDE_0, SEISMIC_KEY_STRIDE_1, SEISMIC_KEY_STRIDE_2,
                    is_fresh, k_first, uhi, kv_head, tid, num_threads, KEYS, W_CONST, STAGE_PITCH);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_head) {
                    score.run(q, k_stg, scores);
                    bool tile_has_bias = false;
                    if (bias_limit > 0u && span_base_max >= span_base_min) {
                        const long d_min_tile = span_base_min - (k_next - 1L);
                        const long d_max_tile = span_base_max - k_first;
                        tile_has_bias = (d_max_tile >= 0L) && (d_min_tile < long(bias_limit));
                    }
                    if (!tile_has_bias) {
                        m4_absorb_no_bias_16(scores, p, output, maximum, denominator,
                            r_lo, r_hi, k_first, k_next, k_first, false, scale_log2e);
                    } else {
                        m4_absorb_bias_general_16(scores, p, output, maximum, denominator,
                            rel_bias, rel_query, rel_proj, row_slot, r_lo, r_hi, base_d,
                            M, q_head, EXT, DR, RE, k_first, k_next, k_first, false, false,
                            cache_rq16, scale, seismic_words);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                m4_stage_kv_16(staged_kv, history_value, value, slab_rows, hv_s0, hv_s1, hv_s2,
                    SEISMIC_VALUE_STRIDE_0, SEISMIC_VALUE_STRIDE_1, SEISMIC_VALUE_STRIDE_2,
                    is_fresh, k_first, uhi, kv_head, tid, num_threads, KEYS, W_CONST, STAGE_PITCH);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_head)
                    product.run(p, v_stg, output);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (active_head) {
            _Pragma("clang loop unroll(full)")
            for (uint h = 0; h < 2u; ++h)
                ord[h] += (r_hi[h] - r_lo[h]);
        }
    }

    if (active_head) {
        m4_store_output_16(output, denominator, maximum, row_slot, first_token, logical_first, logical_end,
            q_head, M, U, SK, gate_function, sinks, gate, result, seismic_words);
    }
}

inline void m4_prefill_impl_128(
    device const uchar *query, device const uchar *gate,
    device const uchar *key, device const uchar *value,
    device const float *rel_bias, device const uchar *rel_query, device const uchar *rel_proj,
    device const float *sinks, device const int *visible, device const int *fresh,
    SEISMIC_OUT_HISTORY_KEY_PARAM(history_key),
    SEISMIC_OUT_HISTORY_VALUE_PARAM(history_value),
    element::Out<activation::Act> result,
    threadgroup uchar *shared_raw,
    ulong kv_head, ulong g_group, ulong tile_row0,
    ulong M, ulong G, ulong R, ulong EXT, ulong DR, ulong RE, ulong U, ulong SK,
    float scale, int gate_function, uint num_sg, uint tid, uint sg, uint lane,
    constant ulong *seismic_words) {
    using Operand = typename activation::Act::native;
    constexpr uint ROWS = uint(SEISMIC_CONST_REL_BIAS_M4_ROWS);
    constexpr uint KEYS = uint(SEISMIC_CONST_REL_BIAS_M4_KEYS);
    constexpr uint W_CONST = 128u;
    constexpr uint WINDOW = 128u;
    constexpr uint ELEMENTS = ROWS * KEYS / 32u;
    constexpr uint OUTPUTS = ROWS * WINDOW / 32u;
    constexpr uint RB_COLS = uint(SEISMIC_CONST_REL_BIAS_M4_RB_COLS);
    constexpr uint RB_PITCH = uint(SEISMIC_CONST_REL_BIAS_M4_RB_PITCH);
    constexpr uint RB_OUT_ELEMS = ROWS * RB_COLS / 32u;

    const ulong slab_rows = ulong(SEISMIC_PARAM_SLAB_ROWS);
    const ulong hk_s0 = SEISMIC_HISTORY_KEY_STRIDE_0;
    const ulong hk_s1 = SEISMIC_HISTORY_KEY_STRIDE_1;
    const ulong hk_s2 = SEISMIC_HISTORY_KEY_STRIDE_2;
    const ulong hv_s0 = SEISMIC_HISTORY_VALUE_STRIDE_0;
    const ulong hv_s1 = SEISMIC_HISTORY_VALUE_STRIDE_1;
    const ulong hv_s2 = SEISMIC_HISTORY_VALUE_STRIDE_2;
    const ulong q_s0 = SEISMIC_QUERY_STRIDE_0;
    const ulong q_s1 = SEISMIC_QUERY_STRIDE_1;
    const bool fast_q16 = (SEISMIC_QUERY_STRIDE_2 == 1u
        && (q_s0 & 7u) == 0u && (q_s1 & 7u) == 0u
        && q_s0 <= 0x7ffffffful && (ulong(query) & 15ul) == 0ul);
    const bool fast_hist_kv = (hk_s2 == 1u && hv_s2 == 1u
        && (hk_s0 & 7u) == 0u && (hk_s1 & 7u) == 0u
        && (hv_s0 & 7u) == 0u && (hv_s1 & 7u) == 0u
        && hk_s0 <= 0x7ffffffful && hv_s0 <= 0x7ffffffful);
    const bool fast_fresh_kv = (SEISMIC_KEY_STRIDE_2 == 1u && SEISMIC_VALUE_STRIDE_2 == 1u
        && (SEISMIC_KEY_STRIDE_0 & 7u) == 0u && (SEISMIC_KEY_STRIDE_1 & 7u) == 0u
        && (SEISMIC_VALUE_STRIDE_0 & 7u) == 0u && (SEISMIC_VALUE_STRIDE_1 & 7u) == 0u
        && SEISMIC_KEY_STRIDE_0 <= 0x7ffffffful && SEISMIC_VALUE_STRIDE_0 <= 0x7ffffffful
        && (ulong(key) & 15ul) == 0ul && (ulong(value) & 15ul) == 0ul);
    const bool can_direct_kv = fast_q16 && fast_fresh_kv && (R == 0ul || (fast_hist_kv && slab_rows >= ulong(KEYS)))
        && (M >= ulong(ROWS));

    if (!can_direct_kv) {
        m4_prefill_fallback_128(
            query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
            visible, fresh, history_key, history_value, result, shared_raw,
            kv_head, g_group, tile_row0, M, G, R, EXT, DR, RE, U, SK,
            scale, gate_function, num_sg, tid, sg, lane, seismic_words);
        return;
    }

    const ulong g_idx = g_group + ulong(sg);
    if (g_idx >= G)
        return;

    const ulong logical_first = tile_row0;
    const ulong logical_end = metal::min(logical_first + ulong(ROWS), M);
    const bool full_rows = (logical_end - logical_first == ulong(ROWS));
    const ulong q_head = kv_head * G + g_idx;
    const ulong first_token = metal::min(logical_first, M - ulong(ROWS));

    typedef metal::extents<int32_t, W_CONST, ROWS> q_extents;
    typedef metal::extents<int32_t, W_CONST, KEYS> k_extents;
    typedef metal::extents<int32_t, WINDOW, KEYS> v_extents;
    typedef metal::extents<int32_t, KEYS, ROWS> s_extents;
    typedef metal::extents<int32_t, 16, ROWS> rq_extents;
    typedef metal::extents<int32_t, 16, RB_COLS> rp_extents;
    typedef metal::tensor<device Operand, q_extents, metal::tensor_inline> q_dev_tensor;
    typedef metal::tensor<device Operand, k_extents, metal::tensor_inline> k_dev_tensor;
    typedef metal::tensor<device Operand, v_extents, metal::tensor_inline> v_dev_tensor;
    typedef metal::tensor<device Operand, s_extents, metal::tensor_inline> p_dev_tensor;
    typedef metal::tensor<device Operand, rq_extents, metal::tensor_inline> rq_dev_tensor;
    typedef metal::tensor<device Operand, rp_extents, metal::tensor_inline> rp_dev_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, KEYS, W_CONST, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> score_op;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, WINDOW, KEYS, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> output_op;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, RB_COLS, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> rb_op_t;

    score_op score;
    output_op product;
    q_dev_tensor q_dev(
        const_cast<device Operand *>(reinterpret_cast<device const Operand *>(query) + first_token * q_s0 + q_head * q_s1),
        q_extents(), metal::array<int32_t, 2>{1, int32_t(q_s0)});
    auto scores = score.template get_destination_cooperative_tensor<q_dev_tensor, k_dev_tensor, float>();
    auto p = product.template get_left_input_cooperative_tensor<Operand, Operand, float>();
    auto output = product.template get_destination_cooperative_tensor<p_dev_tensor, v_dev_tensor, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < OUTPUTS; ++i)
        output[i] = 0.0f;

    uint local_row[2];
    ulong row_slot[2];
    long total_keys[2];
    long ord[2] = {0L, 0L};
    float maximum[2] = {NEG_INF, NEG_INF};
    float denominator[2] = {0.0f, 0.0f};
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2u; ++h) {
        const uint lr = uint(scores.get_multidimensional_index(uint16_t(4u * h))[1]);
        const ulong rt = first_token + ulong(lr);
        local_row[h] = lr;
        row_slot[h] = rt;
        total_keys[h] = (rt < M) ? count_total_keys(visible, fresh, rt, R, M, seismic_words) : 0L;
    }

    const bool fast_rq16 = (DR == 16u
        && SEISMIC_REL_QUERY_STRIDE_2 == 1u
        && (SEISMIC_REL_QUERY_STRIDE_0 & 7u) == 0u
        && (SEISMIC_REL_QUERY_STRIDE_1 & 7u) == 0u
        && SEISMIC_REL_QUERY_STRIDE_0 <= 0x7ffffffful
        && (ulong(rel_query) & 15ul) == 0ul);
    const bool fast_rp16 = (DR == 16u
        && SEISMIC_REL_PROJ_STRIDE_1 == 1u
        && (SEISMIC_REL_PROJ_STRIDE_0 & 7u) == 0u
        && SEISMIC_REL_PROJ_STRIDE_0 <= 0x7ffffffful
        && (ulong(rel_proj) & 15ul) == 0ul);
    const bool cache_rq16 = fast_rq16 && fast_rp16;
    const bool can_rb_op = cache_rq16 && (RE >= ulong(RB_COLS));
    const float scale_log2e = scale * LOG2E;
    const ulong bias_limit = (DR > 0u) ? RE : EXT;
    threadgroup float *sg_rb = reinterpret_cast<threadgroup float *>(shared_raw) + sg * (ROWS * RB_PITCH);

    for (ulong span = 0; span <= R; ++span) {
        const bool is_fresh = (span == R);
        long r_lo[2], r_hi[2], base_d[2];
        long ulo_acc = 0x7fffffffffffffffL, uhi_acc = -0x7fffffffffffffffL - 1L;
        long clo_acc = -0x7fffffffffffffffL - 1L, chi_acc = 0x7fffffffffffffffL;
        long bmin_acc = 0x7fffffffffffffffL, bmax_acc = -0x7fffffffffffffffL - 1L;
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h) {
            const ulong rt = row_slot[h];
            const bool active_row = (rt >= logical_first && rt < logical_end);
            long lo = 0L, hi = 0L;
            if (rt < M)
                m4_read_span_bounds(visible, fresh, rt, span, is_fresh, M, lo, hi, seismic_words);
            const bool has_keys = active_row && (hi > lo) && (lo >= 0L);
            r_lo[h] = has_keys ? lo : 0L;
            r_hi[h] = has_keys ? hi : 0L;
            base_d[h] = has_keys ? ((total_keys[h] - 1L) - ord[h] + lo) : 0L;
            if (active_row) {
                if (has_keys) {
                    ulo_acc = metal::min(ulo_acc, lo);
                    uhi_acc = metal::max(uhi_acc, hi);
                    clo_acc = metal::max(clo_acc, lo);
                    chi_acc = metal::min(chi_acc, hi);
                    bmin_acc = metal::min(bmin_acc, base_d[h]);
                    bmax_acc = metal::max(bmax_acc, base_d[h]);
                } else {
                    clo_acc = 0x7fffffffffffffffL;
                    chi_acc = -0x7fffffffffffffffL - 1L;
                }
            }
        }

        const long sg_ulo = sg_reduce_long(ulo_acc, true);
        const long sg_uhi = sg_reduce_long(uhi_acc, false);
        if (sg_uhi > sg_ulo) {
            const long sg_common_lo = sg_reduce_long(clo_acc, false);
            const long sg_common_hi = sg_reduce_long(chi_acc, true);
            const long sg_base_min = (bias_limit > 0u) ? sg_reduce_long(bmin_acc, true) : 0L;
            const long sg_base_max = (bias_limit > 0u) ? sg_reduce_long(bmax_acc, false) : -1L;

            const long bias_key_lo = (bias_limit > 0u && sg_base_max >= sg_base_min)
                ? (sg_base_min - long(bias_limit) + 1L) : sg_uhi;
            const long bias_split = (bias_key_lo <= sg_ulo) ? sg_ulo
                : (bias_key_lo >= sg_uhi) ? sg_uhi
                : (sg_ulo + ((bias_key_lo - sg_ulo) / long(KEYS)) * long(KEYS));

            const long stride_k = is_fresh ? long(SEISMIC_KEY_STRIDE_0) : long(hk_s0);
            const long stride_v = is_fresh ? long(SEISMIC_VALUE_STRIDE_0) : long(hv_s0);

            // Phase A: Pure non-bias tiles — ZERO rel_query/rel_proj work.
            if (sg_ulo < bias_split) {
                for (long k_first = sg_ulo; k_first < bias_split; ) {
                    long slab_base, buf_end, seg_end;
                    device const Operand *base_k, *base_v;
                    m4_slab_slice(is_fresh, k_first, bias_split, slab_rows, M, kv_head, hk_s1, hv_s1,
                        key, value, history_key, history_value, slab_base, buf_end, seg_end, base_k, base_v, seismic_words);

                    for (; k_first < seg_end; ) {
                        const long k_next = metal::min(k_first + long(KEYS), seg_end);
                        const long load_start = metal::min(k_first, buf_end - long(KEYS));
                        const long load_off = load_start - slab_base;
                        k_dev_tensor k(const_cast<device Operand *>(base_k + ulong(load_off) * ulong(stride_k)),
                            k_extents(), metal::array<int32_t, 2>{1, int32_t(stride_k)});
                        v_dev_tensor v(const_cast<device Operand *>(base_v + ulong(load_off) * ulong(stride_v)),
                            v_extents(), metal::array<int32_t, 2>{1, int32_t(stride_v)});
                        score.run(q_dev, k, scores);
                        const bool common_tile = full_rows && (k_next - k_first == long(KEYS))
                            && (load_start == k_first) && (k_first >= sg_common_lo) && (k_next <= sg_common_hi);
                        m4_absorb_no_bias_16(scores, p, output, maximum, denominator,
                            r_lo, r_hi, k_first, k_next, load_start, common_tile, scale_log2e);
                        product.run(p, v, output);
                        k_first = k_next;
                    }
                }
            }

            // Phase B: Bias-eligible tiles — NAX matmul2d(16, 32, 16) for common tiles,
            // bounded L1 scalar dot for ragged/EXT/small-RE tiles.
            if (bias_split < sg_uhi) {
                device const Operand *rp_dev_base = reinterpret_cast<device const Operand *>(rel_proj);
                for (long k_first = bias_split; k_first < sg_uhi; ) {
                    long slab_base, buf_end, seg_end;
                    device const Operand *base_k, *base_v;
                    m4_slab_slice(is_fresh, k_first, sg_uhi, slab_rows, M, kv_head, hk_s1, hv_s1,
                        key, value, history_key, history_value, slab_base, buf_end, seg_end, base_k, base_v, seismic_words);

                    for (; k_first < seg_end; ) {
                        const long k_next = metal::min(k_first + long(KEYS), seg_end);
                        const long load_start = metal::min(k_first, buf_end - long(KEYS));
                        const long load_off = load_start - slab_base;
                        k_dev_tensor k(const_cast<device Operand *>(base_k + ulong(load_off) * ulong(stride_k)),
                            k_extents(), metal::array<int32_t, 2>{1, int32_t(stride_k)});
                        v_dev_tensor v(const_cast<device Operand *>(base_v + ulong(load_off) * ulong(stride_v)),
                            v_extents(), metal::array<int32_t, 2>{1, int32_t(stride_v)});
                        score.run(q_dev, k, scores);

                        const bool common_tile = full_rows && (k_next - k_first == long(KEYS))
                            && (load_start == k_first) && (k_first >= sg_common_lo) && (k_next <= sg_common_hi);
                        const long d_min_tile = sg_base_min - (k_next - 1L);
                        const long d_max_tile = sg_base_max - k_first;
                        const bool tile_has_bias = (sg_base_max >= sg_base_min)
                            && (d_max_tile >= 0L) && (d_min_tile < long(bias_limit));
                        const bool bias_all_in_range = (sg_base_max >= sg_base_min)
                            && (d_min_tile >= 0L) && (d_max_tile < long(bias_limit));

                        if (!tile_has_bias) {
                            m4_absorb_no_bias_16(scores, p, output, maximum, denominator,
                                r_lo, r_hi, k_first, k_next, load_start, common_tile, scale_log2e);
                        } else if (can_rb_op && common_tile && bias_all_in_range
                            && (d_max_tile - d_min_tile) < long(RB_COLS)) {
                            const long d_load0 = metal::min(d_min_tile, long(RE) - long(RB_COLS));
                            rq_dev_tensor rq_dev(
                                const_cast<device Operand *>(reinterpret_cast<device const Operand *>(rel_query)
                                    + first_token * SEISMIC_REL_QUERY_STRIDE_0 + q_head * SEISMIC_REL_QUERY_STRIDE_1),
                                rq_extents(), metal::array<int32_t, 2>{1, int32_t(SEISMIC_REL_QUERY_STRIDE_0)});
                            rp_dev_tensor rp_dev(
                                const_cast<device Operand *>(rp_dev_base + ulong(d_load0) * SEISMIC_REL_PROJ_STRIDE_0),
                                rp_extents(), metal::array<int32_t, 2>{1, int32_t(SEISMIC_REL_PROJ_STRIDE_0)});
                            rb_op_t rb_op;
                            auto rb_coop = rb_op.template get_destination_cooperative_tensor<rq_dev_tensor, rp_dev_tensor, float>();
                            rb_op.run(rq_dev, rp_dev, rb_coop);
                            _Pragma("clang loop unroll(full)")
                            for (uint16_t i = 0; i < RB_OUT_ELEMS; ++i) {
                                const auto idx = rb_coop.get_multidimensional_index(i);
                                sg_rb[uint(idx[1]) * RB_PITCH + uint(idx[0])] = rb_coop[i];
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            const uint row_off0 = local_row[0] * RB_PITCH + uint(base_d[0] - load_start - d_load0);
                            const uint row_off1 = local_row[1] * RB_PITCH + uint(base_d[1] - load_start - d_load0);
                            _Pragma("clang loop unroll(full)")
                            for (uint16_t i = 0; i < ELEMENTS; ++i) {
                                const uint col_k = uint(scores.get_multidimensional_index(i)[0]);
                                const uint h = (i >> 2u) & 1u;
                                const float rb = sg_rb[(h == 0u ? row_off0 : row_off1) - col_k];
                                scores[i] = metal::fma(scores[i], scale, rb) * LOG2E;
                            }
                            m4_absorb_scores_16(scores, p, output, maximum, denominator);
                        } else {
                            m4_absorb_bias_general_16(scores, p, output, maximum, denominator,
                                rel_bias, rel_query, rel_proj, row_slot, r_lo, r_hi, base_d,
                                M, q_head, EXT, DR, RE, k_first, k_next, load_start, common_tile,
                                bias_all_in_range, cache_rq16, scale, seismic_words);
                        }
                        product.run(p, v, output);
                        k_first = k_next;
                    }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2u; ++h)
            ord[h] += (r_hi[h] - r_lo[h]);
    }

    m4_store_output_16(output, denominator, maximum, row_slot, first_token, logical_first, logical_end,
        q_head, M, U, SK, gate_function, sinks, gate, result, seismic_words);
}

#endif // SEISMIC_HAS_TENSOR_OPS && __METAL_VERSION__ >= 400 && (BF16 || F16)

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
        if (lane < 8u) {
            const ulong qi = q_start + ulong(sg * 8u + lane);
            if (qi < total_q) {
                const ulong qr = qi / G;
                const ulong qh = kv_head * G + (qi % G);
                const ulong slot = (qr * (SEISMIC_DIM_KV * G) + qh) * parts + part;
                stats_out[slot * 2] = -INFINITY;
                stats_out[slot * 2 + 1] = 0.0f;
            }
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

    // Stage each simdgroup's output fragments and statistics through `shared_raw`
    // via `simdgroup_store` and publish coalesced rows to `partials_out` and
    // `stats_out` (avoiding direct `thread_elements()` scattered device stores).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint TOTAL_STAGE_BYTES = (DUAL_TILE ? 2u : 1u) * BN * PITCH * uint(sizeof(Operand));
    constexpr uint PER_SG_FLOATS = TOTAL_STAGE_BYTES / (4u * uint(sizeof(float)));
    constexpr uint CHUNK_DB = (PER_SG_FLOATS / 64u) < DB ? (PER_SG_FLOATS / 64u) : DB;
    static_assert(CHUNK_DB >= 1u, "each simdgroup stages at least one 8x8 output tile");
    threadgroup float *stage = reinterpret_cast<threadgroup float *>(shared_raw) + sg * (CHUNK_DB * 64u);
    if (fn == 0u) {
        stage[fm * 2u] = (denominator > 0.0f) ? (maximum * LN2) : -INFINITY;
        stage[fm * 2u + 1u] = denominator;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float lane_denom = (lane < 8u) ? stage[lane * 2u + 1u] : 0.0f;
    if (lane < 8u) {
        const ulong qi = q_start + ulong(sg * 8u + lane);
        if (qi < total_q) {
            const ulong qr = qi / G;
            const ulong qh = kv_head * G + (qi % G);
            const ulong slot = (qr * (SEISMIC_DIM_KV * G) + qh) * parts + part;
            stats_out[slot * 2] = stage[lane * 2u];
            stats_out[slot * 2 + 1] = lane_denom;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint d0 = 0u; d0 < DB; d0 += CHUNK_DB) {
        const uint chunk = metal::min(CHUNK_DB, DB - d0);
        const uint chunk_cols = chunk * 8u;
        _Pragma("clang loop unroll(full)")
        for (uint dc = 0u; dc < CHUNK_DB; ++dc) {
            if (d0 + dc < DB)
                simdgroup_store(out_frag[d0 + dc], stage + dc * 8u, chunk_cols);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r_off = 0u; r_off < 8u; ++r_off) {
            const float row_denom = simd_shuffle(lane_denom, ushort(r_off));
            const ulong qi = q_start + ulong(sg * 8u + r_off);
            if (qi >= total_q || !(row_denom > 0.0f))
                continue;
            const ulong qr = qi / G;
            const ulong qh = kv_head * G + (qi % G);
            const ulong slot = (qr * (SEISMIC_DIM_KV * G) + qh) * parts + part;
            device float *p_dst = partials_out + slot * W_CONST + d0 * 8u;
            threadgroup const float *src = stage + r_off * chunk_cols;
            for (uint c = lane; c < chunk_cols; c += 32u)
                p_dst[c] = src[c];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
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

kernel void attention_rel_bias_prefill_m4(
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
    const ulong M = SEISMIC_DIM_M;
    const ulong G = SEISMIC_DIM_G;
    const ulong W = SEISMIC_DIM_W;
    const ulong R = SEISMIC_DIM_R;
    const ulong EXT = SEISMIC_DIM_EXT;
    const ulong DR = SEISMIC_DIM_DR;
    const ulong RE = SEISMIC_DIM_RE;
    const ulong U = SEISMIC_DIM_U;
    const ulong SK = SEISMIC_DIM_SK;
    const ulong rows_per_tile = ulong(SEISMIC_CONST_REL_BIAS_M4_ROWS);
    const ulong num_row_tiles = (M + rows_per_tile - 1ul) / rows_per_tile;
    const ulong kv_head = group.x;
    const ulong tile_row0 = (num_row_tiles - 1ul - ulong(group.y)) * rows_per_tile;
    const ulong g_group = ulong(group.z) * 4u;
    const float scale = as_type<float>(uint(SEISMIC_PARAM_SCALE));
    const int gate_function = int(SEISMIC_PARAM_GATE_FUNCTION);
    const ulong tile_end = metal::min(tile_row0 + rows_per_tile, M);
    const uint num_sg = uint(metal::min(G, 4ul));

    if (group.z == 0u) {
        for (ulong row = tile_row0 + ulong(sg); row < tile_end; row += ulong(num_sg)) {
            rel_bias_attn::append_kv_sg(key, value, destinations, history_key, history_value,
                row, kv_head, W, lane, seismic_words);
        }
    }

    const element::Out<activation::Act> result(result_cells);
#if SEISMIC_HAS_TENSOR_OPS && defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 \
    && (ELEMENT_KIND(KERNEL_A) == ELEMENT_BF16 || ELEMENT_KIND(KERNEL_A) == ELEMENT_F16)
    if (W == 128u) {
        rel_bias_attn::m4_prefill_impl_128(
            query, gate, key, value, rel_bias, rel_query, rel_proj, sinks,
            visible, fresh, history_key, history_value, result, shared_raw,
            kv_head, g_group, tile_row0, M, G, R, EXT, DR, RE, U, SK,
            scale, gate_function, num_sg, tid, sg, lane, seismic_words);
        return;
    }
#else
    (void)shared_raw;
    (void)num_sg;
    (void)tid;
    (void)tile_end;
#endif
}
