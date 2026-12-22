// The vector form of the dense attention entries: `attention_decode`'s and
// `attention_prefill`'s MATRIX = 0 (the Vulkan form of
// `metal/attention_decode.metal`'s vector body). Every operand is read in the
// activation element A and every product is F32: nothing is staged in a
// narrower element, so this form is the prefill entry's canonical default
// (precision.md, "Absorbed latent attention").
//
// Workgroup (kv head and head group, partition, row). A workgroup holds
// ATTENTION_HEAD_GROUP of its kv head's G query heads, group `group` of them
// (the entry defines it before `attention.glsl`: the decode entry's GROUPS
// groups, the prefill entry's SLICES). A row's key sequence (its visible
// spans, its fresh span, then its `picks` index-list picks) splits into equal
// partitions of attention_partition_span keys. The group splits into slices
// of ATTENTION_HEADS heads; each subgroup scans a contiguous sub-range (its
// key group) of its partition for the heads of its slice (`attention_slice`),
// so each key/value row is loaded once per slice. Scores are F32 in the exp2
// domain (scale * log2e folded into the query). The subgroup states merge in
// fixed order into one partial per (row, query head, partition): the
// unnormalized output relative to the partition maximum, and (maximum,
// denominator). Partition 0 of the first head group of a layer with fresh
// rows also appends the row's key and value (its key alone for stored-key
// values, VK) at its destination.
//
// A key group's keys absorb in batches of VECTOR_BATCH at fixed positions
// first + i * VECTOR_BATCH of its row's sequence, then one at a time: a key's
// batch, and so the row's reduction order, depends on its position alone,
// never on which keys are still fresh (how many rows share the launch) or
// where its spans, slabs and picks fall; and a fresh key and value are
// attended exactly as they are appended. So under one specialization a row's
// result is bit for bit the same whatever rows share its launch.
//
// Shared words: the subgroup states [SIMDS][ATTENTION_HEADS][2] (floats),
// then the group's prepared queries [ceil(HEAD_GROUP / 2)][W] (two
// activation-element heads per word), which the merge columns [SIMDS][W]
// (floats) alias: every subgroup has read its queries before the
// publication's first barrier.
#include <seismic/slab.glsl>

// The prepared queries pack two activation elements per shared word.
#if ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_BF16 && ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_F16
#error "the vector attention form requires a bf16 or f16 activation"
#endif

// Keys each subgroup loads before scoring them, sized so key and value arrays
// fit alongside queries and outputs without overflowing 128-GRF register files
// (such as SIMD32 on Intel Xe-LPG+) or duplicating `vector_read` excessively.
#define VECTOR_BATCH (ATTENTION_E >= 8u ? 1u : ATTENTION_E >= 4u ? 2u : 4u)

struct vector_batch_lv {
    attn_lv b0;
#if ATTENTION_MAX_E < 8
    attn_lv b1;
#endif
#if ATTENTION_MAX_E < 4
    attn_lv b2;
    attn_lv b3;
#endif
};

vector_batch_lv vector_blv_zero() {
    const attn_lv z = attn_lv_zero();
    vector_batch_lv x;
    x.b0 = z;
#if ATTENTION_MAX_E < 8
    x.b1 = z;
#endif
#if ATTENTION_MAX_E < 4
    x.b2 = z;
    x.b3 = z;
#endif
    return x;
}

attn_lv vector_blv_get(vector_batch_lv x, uint j) {
    switch (j) {
    case 0u: return x.b0;
#if ATTENTION_MAX_E < 8
    case 1u: return x.b1;
#endif
#if ATTENTION_MAX_E < 4
    case 2u: return x.b2;
    case 3u: return x.b3;
#endif
    default: return attn_lv_zero();
    }
}

void vector_blv_set(inout vector_batch_lv x, uint j, attn_lv v) {
    switch (j) {
    case 0u: x.b0 = v; break;
#if ATTENTION_MAX_E < 8
    case 1u: x.b1 = v; break;
#endif
#if ATTENTION_MAX_E < 4
    case 2u: x.b2 = v; break;
    case 3u: x.b3 = v; break;
#endif
    default: break;
    }
}

void vector_absorb_head_update(const uint n, uint g, vec4 scores, vector_batch_lv v,
    inout attn_hf maximum, inout attn_hf denominator, inout attn_hlv result) {
    const float prev_m = attn_hf_get(maximum, g);
    float next = prev_m;
    for (uint j = 0u; j < VECTOR_BATCH; ++j)
        if (j < n)
            next = max(next, attn_v4_get(scores, j));
    const float carry = next == prev_m ? 1.0 : exp2(prev_m - next);
    vec4 prob = vec4(0.0);
    float sum = 0.0;
    for (uint j = 0u; j < VECTOR_BATCH; ++j) {
        if (j < n) {
            const float sj = attn_v4_get(scores, j);
            const float p = sj == -ATTENTION_INF ? 0.0 : exp2(sj - next);
            attn_v4_set(prob, j, p);
            sum += p;
        }
    }
    attn_hf_set(denominator, g, seismic_fma_rn(attn_hf_get(denominator, g), carry, sum));
    attn_lv res = attn_hlv_get(result, g);
    attn_lv_scale(res, carry);
    for (uint j = 0u; j < VECTOR_BATCH; ++j)
        if (j < n)
            attn_lv_fma(res, attn_v4_get(prob, j), vector_blv_get(v, j));
    attn_hlv_set(result, g, res);
    attn_hf_set(maximum, g, next);
}

// Absorb `n` (`<= VECTOR_BATCH`) keys/values into each head's online softmax state.
#define ATTENTION_ABSORB_INLINE(N, LIVE, Q, K, V, MAXIMUM, DENOMINATOR, RESULT) \
    do {                                                                      \
        const uint _aa_n = (N);                                               \
        const uint _aa_live = (LIVE);                                         \
        for (uint _aa_g = 0u; _aa_g < ATTENTION_HEADS; ++_aa_g) {             \
            const attn_lv _aa_qg = attn_hlv_get((Q), _aa_g);                  \
            vec4 _aa_scores = vec4(-ATTENTION_INF);                           \
            for (uint _aa_j = 0u; _aa_j < VECTOR_BATCH; ++_aa_j) {            \
                if (_aa_j < _aa_n) {                                          \
                    const float _aa_part = attn_lv_dot(_aa_qg, vector_blv_get((K), _aa_j)); \
                    bool _aa_att;                                             \
                    if (seismic_steer(_aa_att, ((_aa_live >> _aa_j) & 1u) != 0u)) { \
                        float _aa_sum;                                        \
                        REDUCE_SUBGROUP_SUM_F32_INLINE(_aa_part, _aa_sum);    \
                        attn_v4_set(_aa_scores, _aa_j, _aa_att ? _aa_sum : -ATTENTION_INF); \
                    } else {                                                  \
                        attn_v4_set(_aa_scores, _aa_j, -ATTENTION_INF);       \
                    }                                                         \
                }                                                             \
            }                                                                 \
            vector_absorb_head_update(_aa_n, _aa_g, _aa_scores, (V), (MAXIMUM), (DENOMINATOR), (RESULT)); \
        }                                                                     \
    } while (false)

#ifdef PREFILL_SELECTED
#define VECTOR_SELECTED PREFILL_SELECTED
bool vector_reads(uint64_t row, uint ordinal) { return prefill_reads(row, 0, int(ordinal), 0); }
#define VECTOR_NEXT_INLINE(ROW, POS, VIS, OUT_NEXT) PREFILL_NEXT_READ_INLINE((ROW), (POS), (VIS), OUT_NEXT)
#else
#define VECTOR_SELECTED false
bool vector_reads(uint64_t row, uint ordinal) { return true; }
#define VECTOR_NEXT_INLINE(ROW, POS, VIS, OUT_NEXT) ((OUT_NEXT) = (POS))
#endif

#if SEISMIC_SUBGROUP_LANES == 32
#define VECTOR_READ_INLINE(H, C, KEYS, VALUES, ROW, KV_HEAD, PICKS, POSITION, LIVE, OUT_K, OUT_V, OUT_ATT) \
    do {                                                                      \
        const attention_history _vr_h = (H);                                  \
        const uint64_t _vr_row = (ROW);                                       \
        const uint _vr_kv = (KV_HEAD);                                        \
        const uint _vr_picks = (PICKS);                                       \
        const uint _vr_pos = (POSITION);                                      \
        const bool _vr_live = (LIVE);                                         \
        bool _vr_moved;                                                       \
        uint64_t _vr_idx;                                                     \
        ATTENTION_CURSOR_SEEK_INLINE((C), SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE), \
            SEISMIC_PTR(SEISMIC_BUFFER_FRESH), _vr_row, SEISMIC_DIM_R, _vr_picks, \
            uint64_t(SEISMIC_PARAM_SLAB_ROWS), _vr_pos, _vr_live, _vr_moved, _vr_idx); \
        const uint _vr_lane = SEISMIC_LANE;                                   \
        const uint64_t _vr_relem = uint64_t(ATTENTION_KV) * ATTENTION_W;      \
        if (_vr_moved) {                                                      \
            (KEYS) = out_stored(slab_out_region(_vr_h.key, (C).slab), uint64_t(_vr_kv) * ATTENTION_W); \
            (VALUES) = out_stored(slab_out_region(_vr_h.value, (C).slab), uint64_t(_vr_kv) * ATTENTION_W); \
        }                                                                     \
        if (VECTOR_SELECTED && (C).span <= SEISMIC_DIM_R && !vector_reads(_vr_row, _vr_pos)) { \
            (OUT_K) = attn_lv_zero();                                         \
            (OUT_V) = attn_lv_zero();                                         \
            (OUT_ATT) = false;                                                \
        } else if ((C).span < SEISMIC_DIM_R) {                                \
            const uint64_t _vr_at = (_vr_idx - (C).slab_lo) * _vr_relem + uint64_t(_vr_lane) * ATTENTION_E; \
            (OUT_K) = attn_lv_load_stored((KEYS), _vr_at);                    \
            if (ATTENTION_STORED_KEY)                                         \
                (OUT_V) = (OUT_K);                                            \
            else                                                              \
                (OUT_V) = attn_lv_load_stored((VALUES), _vr_at);              \
            (OUT_ATT) = true;                                                 \
        } else if ((C).span == SEISMIC_DIM_R) {                               \
            HISTORY_FRESH_ROW_INLINE(true, _vr_idx, _vr_kv, _vr_lane, (OUT_K)); \
            if (ATTENTION_STORED_KEY)                                         \
                (OUT_V) = (OUT_K);                                            \
            else                                                              \
                HISTORY_FRESH_ROW_INLINE(false, _vr_idx, _vr_kv, _vr_lane, (OUT_V)); \
            (OUT_ATT) = true;                                                 \
        } else {                                                              \
            int _vr_pick = -1;                                                \
            if (_vr_picks != 0u)                                              \
                _vr_pick = element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_SELECTED_ROWS) + (_vr_row * _vr_picks + _vr_idx) * 4ul); \
            if (_vr_pick < 0) {                                               \
                (OUT_K) = attn_lv_zero();                                     \
                (OUT_V) = attn_lv_zero();                                     \
                (OUT_ATT) = false;                                            \
            } else {                                                          \
                const uint64_t _vr_hbytes = uint64_t(ATTENTION_W) * uint64_t(ELEMENT_BYTES(ACTIVATION_A)); \
                (OUT_K) = attn_lv_load_ptr(history_address(SEISMIC_PTR(SEISMIC_BUFFER_SELECTED), uint64_t(_vr_pick), \
                    uint64_t(SEISMIC_PARAM_SELECTED_SLAB_ROWS), uint64_t(ATTENTION_KV) * _vr_hbytes, _vr_hbytes, _vr_kv), \
                    uint64_t(_vr_lane) * ATTENTION_E);                        \
                (OUT_V) = (OUT_K);                                            \
                (OUT_ATT) = true;                                             \
            }                                                                 \
        }                                                                     \
    } while (false)
#else
#define VECTOR_READ_INLINE(H, C, KEYS, VALUES, ROW, KV_HEAD, PICKS, POSITION, LIVE, OUT_K, OUT_V, OUT_ATT) \
    do {                                                                      \
        const attention_history _vr_h = (H);                                  \
        const uint64_t _vr_row = (ROW);                                       \
        const uint _vr_kv = (KV_HEAD);                                        \
        const uint _vr_picks = (PICKS);                                       \
        const uint _vr_pos = (POSITION);                                      \
        const bool _vr_live = (LIVE);                                         \
        bool _vr_moved;                                                       \
        uint64_t _vr_idx;                                                     \
        ATTENTION_CURSOR_SEEK_INLINE((C), SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE), \
            SEISMIC_PTR(SEISMIC_BUFFER_FRESH), _vr_row, SEISMIC_DIM_R, _vr_picks, \
            uint64_t(SEISMIC_PARAM_SLAB_ROWS), _vr_pos, _vr_live, _vr_moved, _vr_idx); \
        const uint _vr_lane = SEISMIC_LANE;                                   \
        const uint64_t _vr_relem = uint64_t(ATTENTION_KV) * ATTENTION_W;      \
        if (_vr_moved) {                                                      \
            (KEYS) = out_stored(slab_out_region(_vr_h.key, (C).slab), uint64_t(_vr_kv) * ATTENTION_W); \
            (VALUES) = out_stored(slab_out_region(_vr_h.value, (C).slab), uint64_t(_vr_kv) * ATTENTION_W); \
        }                                                                     \
        (OUT_K) = attn_lv_zero();                                             \
        (OUT_V) = attn_lv_zero();                                             \
        bool _vr_read = _vr_live;                                             \
        if (VECTOR_SELECTED && _vr_read && (C).span <= SEISMIC_DIM_R && !vector_reads(_vr_row, _vr_pos)) \
            _vr_read = false;                                                 \
        bool _vr_fresh_key;                                                   \
        if (seismic_steer(_vr_fresh_key, _vr_read && (C).span == SEISMIC_DIM_R)) { \
            const uint64_t _vr_tok = _vr_fresh_key ? _vr_idx : _vr_row;       \
            HISTORY_FRESH_ROW_INLINE(true, _vr_tok, _vr_kv, _vr_lane, (OUT_K)); \
            if (ATTENTION_STORED_KEY)                                         \
                (OUT_V) = (OUT_K);                                            \
            else                                                              \
                HISTORY_FRESH_ROW_INLINE(false, _vr_tok, _vr_kv, _vr_lane, (OUT_V)); \
            if (!_vr_fresh_key) {                                             \
                (OUT_K) = attn_lv_zero();                                     \
                (OUT_V) = attn_lv_zero();                                     \
            }                                                                 \
        }                                                                     \
        if (_vr_read && (C).span < SEISMIC_DIM_R) {                           \
            const uint64_t _vr_at = (_vr_idx - (C).slab_lo) * _vr_relem + uint64_t(_vr_lane) * ATTENTION_E; \
            (OUT_K) = attn_lv_load_stored((KEYS), _vr_at);                    \
            if (ATTENTION_STORED_KEY)                                         \
                (OUT_V) = (OUT_K);                                            \
            else                                                              \
                (OUT_V) = attn_lv_load_stored((VALUES), _vr_at);              \
        }                                                                     \
        if (_vr_picks != 0u && _vr_read && (C).span > SEISMIC_DIM_R) {        \
            const int _vr_pick = element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_SELECTED_ROWS) + (_vr_row * _vr_picks + _vr_idx) * 4ul); \
            if (_vr_pick < 0) {                                               \
                _vr_read = false;                                             \
            } else {                                                          \
                const uint64_t _vr_hbytes = uint64_t(ATTENTION_W) * uint64_t(ELEMENT_BYTES(ACTIVATION_A)); \
                (OUT_K) = attn_lv_load_ptr(history_address(SEISMIC_PTR(SEISMIC_BUFFER_SELECTED), uint64_t(_vr_pick), \
                    uint64_t(SEISMIC_PARAM_SELECTED_SLAB_ROWS), uint64_t(ATTENTION_KV) * _vr_hbytes, _vr_hbytes, _vr_kv), \
                    uint64_t(_vr_lane) * ATTENTION_E);                        \
                (OUT_V) = (OUT_K);                                            \
            }                                                                 \
        }                                                                     \
        (OUT_ATT) = _vr_read;                                                 \
    } while (false)
#endif

// Entry-inlined vector partial body (keeps all barriers, subgroup ops, and
// register containers inside the entry function for LLPC, Issue #716).
#define VECTOR_PARTIAL_INLINE(H, KV_HEAD, GROUP_ARG, PART_ARG, ROW_ARG, PICKS_ARG, SPAN_ARG, PARTS_ARG) \
    do {                                                                      \
        const attention_history _vp_h = (H);                                  \
        const uint _vp_kv = (KV_HEAD);                                        \
        const uint _vp_group = (GROUP_ARG);                                   \
        const uint _vp_part = (PART_ARG);                                     \
        const uint64_t _vp_row = (ROW_ARG);                                   \
        const uint _vp_picks = (PICKS_ARG);                                   \
        const uint _vp_span = (SPAN_ARG);                                     \
        const uint _vp_parts = (PARTS_ARG);                                   \
        const uint64_t _vp_qnorm = SEISMIC_PTR(SEISMIC_BUFFER_QUERY_NORM);    \
        const uint64_t _vp_comps = SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS); \
        const uint64_t _vp_freqs = SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES); \
        const uint64_t _vp_amps = ATTENTION_AMPLITUDE_BUFFER;                 \
        const uint64_t _vp_vis = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);         \
        const uint64_t _vp_fr = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);            \
        const uint _vp_W = ATTENTION_W, _vp_E = ATTENTION_E, _vp_KV = ATTENTION_KV, _vp_G = ATTENTION_G; \
        const uint _vp_GROUP = ATTENTION_HEAD_GROUP;                          \
        const uint _vp_simds = SEISMIC_SUBGROUPS, _vp_sg = SEISMIC_SUBGROUP, _vp_lane = SEISMIC_LANE; \
        const uint64_t _vp_spans = SEISMIC_DIM_R;                             \
        const uint _vp_head_base = _vp_group * _vp_GROUP;                     \
        const float _vp_eps = element_word_f32(SEISMIC_PARAM_EPSILON);        \
        const float _vp_scale = element_word_f32(SEISMIC_PARAM_SCALE);        \
        const uint64_t _vp_rcoords = SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + _vp_row * 16ul; \
        const uint64_t _vp_abytes = uint64_t(ELEMENT_BYTES(ACTIVATION_A));    \
        if (ATTENTION_FRESH) {                                                \
            bool _vp_appending;                                               \
            if (seismic_steer(_vp_appending, _vp_part == 0u && _vp_group == 0u && _vp_sg < (ATTENTION_STORED_KEY ? 1u : 2u))) { \
                const int _vp_dest = element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS) + _vp_row * 4ul); \
                bool _vp_appends;                                             \
                if (seismic_steer(_vp_appends, _vp_appending && _vp_dest >= 0)) { \
                    attn_lv _vp_x;                                            \
                    HISTORY_FRESH_ROW_INLINE(_vp_sg == 0u, _vp_row, _vp_kv, _vp_lane, _vp_x); \
                    HISTORY_HOLD_INLINE(_vp_h, _vp_sg == 0u, _vp_appends ? _vp_dest : -1, _vp_kv, _vp_lane, false, _vp_x); \
                }                                                             \
            }                                                                 \
        }                                                                     \
        uint _vp_vis_tot;                                                     \
        ATTENTION_VISIBLE_TOTAL_INLINE(_vp_vis, _vp_fr, _vp_row, _vp_spans, _vp_vis_tot); \
        const uint _vp_total = _vp_vis_tot + _vp_picks;                       \
        const uint _vp_skeys = attention_partition_span(_vp_total, _vp_span, _vp_parts); \
        const uint _vp_part_lo = _vp_part * _vp_skeys;                        \
        if (_vp_part_lo >= _vp_total)                                         \
            return;                                                           \
        const uint _vp_part_hi = min(_vp_part_lo + _vp_skeys, _vp_total);     \
        const uint _vp_states = 0u;                                           \
        const uint _vp_columns = _vp_states + _vp_simds * ATTENTION_HEADS * 2u; \
        const uint _vp_prepared = _vp_columns;                                \
        const float _vp_qscale = _vp_scale * ATTENTION_LOG2E;                 \
        bool _vp_held;                                                        \
        for (uint _vp_pair = _vp_sg; seismic_steer(_vp_held, _vp_pair < (_vp_GROUP + 1u) / 2u); _vp_pair += _vp_simds) { \
            const uint64_t _vp_head = _vp_row * _vp_KV * _vp_G + _vp_kv * _vp_G + _vp_head_base + 2u * (_vp_held ? _vp_pair : 0u); \
            attn_lv _vp_low;                                                  \
            attn_lv _vp_high = attn_lv_zero();                                \
            ATTN_PREPARE_INLINE(ATTENTION_QUERY_BUFFER + _vp_head * ATTENTION_QUERY_STRIDE * _vp_abytes, \
                ATTENTION_QUERY_NORM, _vp_qnorm, _vp_rcoords, _vp_comps, _vp_freqs, _vp_amps, _vp_eps, _vp_lane, rounding_none(), _vp_low); \
            bool _vp_paired;                                                  \
            if (seismic_steer(_vp_paired, _vp_held && 2u * _vp_pair + 1u < _vp_GROUP)) { \
                ATTN_PREPARE_INLINE(ATTENTION_QUERY_BUFFER + (_vp_paired ? _vp_head + 1ul : _vp_head) * ATTENTION_QUERY_STRIDE * _vp_abytes, \
                    ATTENTION_QUERY_NORM, _vp_qnorm, _vp_rcoords, _vp_comps, _vp_freqs, _vp_amps, _vp_eps, _vp_lane, rounding_none(), _vp_high); \
                if (!_vp_paired)                                              \
                    _vp_high = attn_lv_zero();                                \
            }                                                                 \
            if (_vp_held) {                                                   \
                for (uint _vp_i = 0u; _vp_i < ATTENTION_E; ++_vp_i)           \
                    ATTENTION_SH_U32_STORE(_vp_prepared + _vp_pair * _vp_W + _vp_lane * _vp_E + _vp_i, \
                        element_store(ACTIVATION_A, attn_lv_get(_vp_low, _vp_i)) \
                        | (element_store(ACTIVATION_A, attn_lv_get(_vp_high, _vp_i)) << 16u)); \
            }                                                                 \
        }                                                                     \
        barrier();                                                            \
        const uint _vp_head0 = attention_slice(_vp_sg) * ATTENTION_HEADS;     \
        attn_hlv _vp_q = attn_hlv_zero();                                     \
        attn_hf _vp_maximum = attn_hf_splat(-ATTENTION_INF);                  \
        attn_hf _vp_denominator = attn_hf_splat(0.0);                         \
        attn_hlv _vp_result = attn_hlv_zero();                                \
        for (uint _vp_g = 0u; _vp_g < ATTENTION_HEADS; ++_vp_g) {             \
            const uint _vp_head = _vp_head0 + _vp_g;                          \
            attn_lv _vp_qg = attn_lv_zero();                                  \
            for (uint _vp_i = 0u; _vp_i < ATTENTION_E; ++_vp_i) {             \
                const uint _vp_word = ATTENTION_SH_U32_LOAD(_vp_prepared + (_vp_head / 2u) * _vp_W + _vp_lane * _vp_E + _vp_i); \
                attn_lv_set(_vp_qg, _vp_i, element_load(ACTIVATION_A, (_vp_word >> (16u * (_vp_head % 2u))) & 0xffffu) * _vp_qscale); \
            }                                                                 \
            attn_hlv_set(_vp_q, _vp_g, _vp_qg);                               \
        }                                                                     \
        const uvec2 _vp_range = attention_key_range(_vp_part_lo, _vp_part_hi, attention_key_group(_vp_sg)); \
        const uint _vp_first = _vp_range.x, _vp_last = _vp_range.y;           \
        attention_cursor _vp_c;                                               \
        ATTENTION_CURSOR_AT_INLINE(_vp_vis, _vp_fr, _vp_row, _vp_spans, _vp_picks, _vp_first, _vp_c); \
        Stored _vp_keys = stored_at_buffer(ACTIVATION_A, 0ul), _vp_values = _vp_keys; \
        const uint _vp_vkeys = _vp_total - _vp_picks;                         \
        uint _vp_pos = _vp_first;                                             \
        bool _vp_batching = true;                                             \
        uint _vp_next;                                                        \
        VECTOR_NEXT_INLINE(_vp_row, _vp_pos, _vp_vkeys, _vp_next);            \
        _vp_pos = _vp_first + (_vp_next - _vp_first) / VECTOR_BATCH * VECTOR_BATCH; \
        while (seismic_steer(_vp_batching, _vp_batching && _vp_pos + VECTOR_BATCH <= _vp_last)) { \
            vector_batch_lv _vp_k = vector_blv_zero();                        \
            vector_batch_lv _vp_v = vector_blv_zero();                        \
            uint _vp_live = 0u;                                               \
            for (uint _vp_j = 0u; _vp_j < VECTOR_BATCH; ++_vp_j) {            \
                attn_lv _vp_kj, _vp_vj;                                       \
                bool _vp_att;                                                 \
                VECTOR_READ_INLINE(_vp_h, _vp_c, _vp_keys, _vp_values, _vp_row, _vp_kv, _vp_picks, _vp_pos + _vp_j, _vp_batching, _vp_kj, _vp_vj, _vp_att); \
                vector_blv_set(_vp_k, _vp_j, _vp_kj);                         \
                vector_blv_set(_vp_v, _vp_j, _vp_vj);                         \
                _vp_live |= uint(_vp_att) << _vp_j;                           \
            }                                                                 \
            ATTENTION_ABSORB_INLINE(VECTOR_BATCH, _vp_live, _vp_q, _vp_k, _vp_v, _vp_maximum, _vp_denominator, _vp_result); \
            _vp_pos += _vp_batching ? VECTOR_BATCH : 0u;                      \
            VECTOR_NEXT_INLINE(_vp_row, _vp_pos, _vp_batching ? _vp_vkeys : 0u, _vp_next); \
            _vp_pos = _vp_batching ? _vp_first + (_vp_next - _vp_first) / VECTOR_BATCH * VECTOR_BATCH : _vp_pos; \
        }                                                                     \
        if (VECTOR_BATCH > 1u) {                                              \
            uint _vp_spos;                                                    \
            VECTOR_NEXT_INLINE(_vp_row, _vp_pos, _vp_vkeys, _vp_spos);        \
            bool _vp_single;                                                  \
            for (_vp_pos = _vp_spos; seismic_steer(_vp_single, _vp_pos < _vp_last); ) { \
                vector_batch_lv _vp_k = vector_blv_zero();                    \
                vector_batch_lv _vp_v = vector_blv_zero();                    \
                attn_lv _vp_k0, _vp_v0;                                       \
                bool _vp_att;                                                 \
                VECTOR_READ_INLINE(_vp_h, _vp_c, _vp_keys, _vp_values, _vp_row, _vp_kv, _vp_picks, _vp_pos, _vp_single, _vp_k0, _vp_v0, _vp_att); \
                vector_blv_set(_vp_k, 0u, _vp_k0);                            \
                vector_blv_set(_vp_v, 0u, _vp_v0);                            \
                ATTENTION_ABSORB_INLINE(1u, uint(_vp_att), _vp_q, _vp_k, _vp_v, _vp_maximum, _vp_denominator, _vp_result); \
                uint _vp_npos;                                                \
                VECTOR_NEXT_INLINE(_vp_row, _vp_single ? _vp_pos + 1u : _vp_pos, _vp_single ? _vp_vkeys : 0u, _vp_npos); \
                _vp_pos = _vp_npos;                                           \
            }                                                                 \
        }                                                                     \
        ATTENTION_PUBLISH_INLINE(_vp_maximum, _vp_denominator, _vp_result, _vp_states, _vp_columns, \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS), \
            ((_vp_row * _vp_KV + _vp_kv) * _vp_G + _vp_head_base) * _vp_parts + _vp_part, _vp_parts); \
    } while (false)
