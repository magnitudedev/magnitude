// The body of the prefill attention entries (`attention_prefill` over dense
// history, `attention_prefill_k8v4` over affine K8/V4 history). The Vulkan
// form of `metal/attention_prefill.metal`: the same three
// launches and partition contract; an entry passes its history buffers as an
// `attention_history` (lib/attention/history.glsl), which is all that differs.
//
// L1 (prepare): one subgroup per (row, query or kv head), rows padded to whole
// QT tiles, prepares the query, or the key (rounded to A) and the value, and
// stores them to scratch as f16, the attention operand type, a query row
// scaled by its factor (`prefill_query_exponent`), which follows in a plane of
// its own. K/V are stored as history holds them (`history_hold`): dense, as
// prepared; affine, their encoding decoded, the one encoding also appended at
// the row's destination. Queries sit at [KV][rows][G][W], so the QT x G matrix
// rows of one (tile, kv head) are consecutive rows of stride W.
//
// L2 (attend): workgroup (QT-row tile, kv head, key partition); its QT * G
// matrix rows (token-major, head-minor) split into 16-row blocks, one per
// subgroup. The tile's key tiles (each span's union interval in 32-key steps,
// spans then fresh) split into consecutive runs of at least 16 tiles over
// the partitions. Each partition makes one online-softmax pass of
// `lib/attention/flash.glsl` (scores, exp2(s - running max), rescaled P V) over its key tiles, K and V staged
// as f16 (history converted from A or decoded straight to f16, fresh rows
// from scratch). A tile served by one partition stores its gated output
// directly; otherwise each partition stores (partial output, maximum,
// denominator) and L3 merges them.
//
// L3 (merge): workgroup (QT-row tile, query head), one invocation per column.
//
// A head wider than FLASH_MAX_W stages its K tile in column chunks of
// FLASH_MAX_W, scored in turn, and its V tile per output window.
//
// Shared bytes: the K/V tile (32 x (min(W, FLASH_MAX_W) + 8) f16), then 2 KiB
// per subgroup.
//
// Decode rows (PREFILL_DECODE, the decode entries' grouped-query matrix form,
// PREFILL_ROWS = 16 * SIMDS): L2 runs as workgroup (kv head, partition,
// QT-row tile) of the decode's partial launch. Unless L1 ran
// (PREFILL_PREPARED, the entry's choice for a query group whose prepared
// queries exceed the shared bytes), it prepares its own query tile into
// shared memory after the subgroup scratch ([ROWS][W + 8] f16) and its fresh
// K/V tiles (prepared and held as L1 holds them), partition 0 appending the
// tile's rows. Every row's keys are cut into tiles at fixed positions of its
// own key sequence, history and fresh keys alike, then the row's picks with
// an index-list source (PREFILL_PICKS), which partition p takes as a
// contiguous run (`attention_partition_span`), so a row's result does not depend on
// which rows share its tile or launch (`prefill_attend`). Every partition, an
// empty one too (denominator 0), stores its partial in the decode layout
// ((row * KV * G + head) * PARTS + part) for the decode merge.
#include "history.glsl"

#if ELEMENT_KIND(SEISMIC_ELEMENT_A) == ELEMENT_F32
#error "prefill attention stages 2-byte activations"
#endif

#define PREFILL_KEYS FLASH_KEYS
// A WorkList prefill (the entry's PREFILL_SELECTED: `unit_reads`'
// per-row block bitmap, PREFILL_SELECTION_WORDS words a row, the
// PREFILL_BLOCK_ROWS keys of a block) walks the key tiles its list launch
// (`prefill_list`) listed for its query tile and masks every key per row.
// The entry names the bitmap and the list launch's scratch: each row's key
// ordinal at the start of each of its spans ([M][R + 1] i32), each query
// tile's listed (span, first) pairs ([tiles][PREFILL_LIST_CAPACITY]) and
// their counts.
#ifndef PREFILL_SELECTED
#define PREFILL_SELECTED false
#endif
#ifdef PREFILL_DECODE
#define PREFILL_SELECTED_PASS false
#else
#define PREFILL_SELECTED_PASS PREFILL_SELECTED
#endif
// An index-list source (the entry's PREFILL_PICKS: its KS > 0). For prefill
// rows it is one more softmax state per (row, query head) after the key
// partitions' (`prefill_picks`, a subgroup over the row's picks), which the
// merge folds in, so every tile publishes partials then. For decode rows its
// picks are key tiles after the row's visible ones: the entry names the
// row's PREFILL_PICK_COUNT picks (PREFILL_PICK_ROWS, [M][picks] i32, -1 for
// none) into the PREFILL_PICK_PLANE slab table ([rows][KV][W] A,
// PREFILL_PICK_SLAB_ROWS rows a slab), each read as key and value.
#ifndef PREFILL_PICKS
#define PREFILL_PICKS false
#endif
#ifndef PREFILL_PICK_COUNT
#define PREFILL_PICK_COUNT 0u
#define PREFILL_PICK_ROWS 0ul
#define PREFILL_PICK_PLANE 0ul
#define PREFILL_PICK_SLAB_ROWS 1ul
#endif
// Whether L1 (`prefill_prepare`) put the queries and fresh rows in scratch:
// always for prefill rows; for decode rows as the entry defines it.
#ifndef PREFILL_DECODE
#define PREFILL_PREPARED 1
#elif !defined(PREFILL_PREPARED)
#define PREFILL_PREPARED 0
#endif
// PREFILL_ROWS, the matrix rows of a workgroup, is the entry's (and with
// PREFILL_DECODE, PREFILL_PARTS its partitions).

// The prefill entries' scratch planes ([KV][rows][G][W], [M][KV][W],
// [M][KV][W] f16, the tile partition counts and the query rows' factors),
// named by the entry: the entry ABI is not this file's. Decode rows use the
// queries, keys, values and factors where L1 runs (PREFILL_PREPARED), and no
// counts.
struct prefill_scratch {
    uint64_t queries;
    uint64_t keys;
    uint64_t values;
    uint64_t counts;
    // Each query row's factor 2^e (F32, [KV][rows][G], and the queries'
    // slack rows).
    uint64_t query_factors;
    // Current repeat-round index (one u32), written only by prepare/advance
    // and read-only in attend so it stays workgroup-uniform.
    uint64_t round;
};

// The exponent e >= 0 a query row (its lanes' E columns, rounded to A) is
// staged scaled down by, 2^-e, so its largest magnitude stays below 2^15.
#define PREFILL_QUERY_EXPONENT_INLINE(X_LV, OUT_EXP)                         \
    do {                                                                     \
        float _pqe_max;                                                      \
        REDUCE_SUBGROUP_MAX_F32_INLINE(attn_lv_max_abs((X_LV)), _pqe_max);   \
        (OUT_EXP) = staging_f16_exponent(_pqe_max);                          \
    } while (false)

// The index-list source's state (PREFILL_PICKS), named by the entry:
// [M][KV * G][W] and [M][KV * G][2] F32 after the key partitions' partials
// and statistics; zero without picks.
struct prefill_picked {
    uint64_t partials;
    uint64_t statistics;
};
#define PREFILL_QT (PREFILL_ROWS / ATTENTION_G)
REQUIRE_DIVISOR_BELOW_2_16(prefill_tile_rows_below_2_16, PREFILL_QT);
// `rows` rounded up to whole query tiles.
uint64_t prefill_padded(uint64_t rows) { return seismic_quotient(rows + PREFILL_QT - 1ul, PREFILL_QT) * PREFILL_QT; }
// A prefill partition's fewest key tiles.
#define PREFILL_MIN_TILES 16u
// Output columns per pass over the keys: the whole head up to FLASH_MAX_W, so
// every key tile's scores and history decode happen once, where the device
// compiles wide accumulator arrays (`flash.glsl`).
#define PREFILL_WINDOW FLASH_WINDOW

#ifndef PREFILL_DECODE
// Key tiles a partition processes per repeat round, matching the `ROUND_TILES`
// and `ROUNDS` terms in `attention.seismic` so every single attend dispatch
// stays safely below the 2 s GPU watchdog (Windows TDR / amdgpu).
uint prefill_round_tiles(uint parts) {
#if SEISMIC_HAS_MATRIX
    const uint64_t per_unit = 2097152ul;
#elif SEISMIC_HAS_WIDE_ACCUMULATORS
    const uint64_t per_unit = 1048576ul;
#else
    const uint64_t per_unit = 262144ul;
#endif
    const uint64_t budget = uint64_t(SEISMIC_DEVICE_UNITS) * per_unit;
    const uint64_t passes = uint64_t((ATTENTION_W + PREFILL_WINDOW - 1u) / PREFILL_WINDOW);
    const uint64_t denom = max(1ul, SEISMIC_DIM_M * uint64_t(ATTENTION_KV) * uint64_t(ATTENTION_G)
        * uint64_t(ATTENTION_W / 32u) * passes * uint64_t(parts));
    uint64_t rest = budget;
    return max(4u, seismic_narrow_divide(rest, denom));
}

uint prefill_total_rounds(uint parts, uint round_tiles) {
    const uint64_t total_key_tiles = (SEISMIC_DIM_T + SEISMIC_DIM_M + 31ul) >> 5ul;
    const uint64_t per_round = uint64_t(parts) * uint64_t(round_tiles);
    uint64_t rest = total_key_tiles + per_round - 1ul;
    return max(1u, seismic_narrow_divide(rest, per_round));
}

void prefill_advance(prefill_scratch scratch_planes) {
    if (SEISMIC_THREAD == 0u)
        element_u32_put(scratch_planes.round, element_u32_at(scratch_planes.round) + 1u);
}
#endif

// ---------------------------------------------------------------------------
// L1.

#ifndef PREFILL_DECODE
#define PREFILL_PREPARE_RESET_ROUND(SP)                                      \
    if (gl_WorkGroupID.x == 0u && gl_WorkGroupID.y == 0u && SEISMIC_THREAD == 0u) \
        element_u32_put((SP).round, 0u);
#else
#define PREFILL_PREPARE_RESET_ROUND(SP)
#endif

#define PREFILL_PREPARE_INLINE(H, SCRATCH_PLANES)                            \
    do {                                                                     \
        const attention_history _pp_h = (H);                                 \
        const prefill_scratch _pp_sp = (SCRATCH_PLANES);                     \
        PREFILL_PREPARE_RESET_ROUND(_pp_sp)                                  \
        const uint _pp_W = ATTENTION_W, _pp_E = ATTENTION_E, _pp_KV = ATTENTION_KV, _pp_G = ATTENTION_G; \
        const uint _pp_lane = SEISMIC_LANE;                                  \
        const uint64_t _pp_rows = SEISMIC_DIM_M;                             \
        const uint64_t _pp_padded = prefill_padded(_pp_rows);                \
        if (gl_WorkGroupID.x == 0u && gl_WorkGroupID.y == 0u) {              \
            const uint64_t _pp_sbase = uint64_t(_pp_KV) * _pp_padded * _pp_G; \
            for (uint _pp_sb = 0u; _pp_sb < PREFILL_ROWS; _pp_sb += SEISMIC_SUBGROUPS) { \
                const uint _pp_s = _pp_sb + SEISMIC_SUBGROUP;                \
                if (_pp_s < PREFILL_ROWS) {                                  \
                    const uint64_t _pp_srow = _pp_sbase + uint64_t(_pp_s);   \
                    const uint64_t _pp_sat = _pp_srow * _pp_W + _pp_lane * _pp_E; \
                    for (uint _pp_i = 0u; _pp_i < ATTENTION_E; ++_pp_i)      \
                        element_put(ELEMENT_F16, _pp_sp.queries, _pp_sat + _pp_i, 0.0); \
                    if (_pp_lane == 0u)                                      \
                        element_f32_put(_pp_sp.query_factors + _pp_srow * 4ul, 1.0); \
                }                                                            \
            }                                                                \
        }                                                                    \
        const uint64_t _pp_row = uint64_t(gl_WorkGroupID.y);                 \
        const uint _pp_head = gl_WorkGroupID.x * SEISMIC_SUBGROUPS + SEISMIC_SUBGROUP; \
        bool _pp_tiled;                                                      \
        if (!seismic_steer(_pp_tiled, _pp_row < _pp_padded && _pp_head < _pp_KV * (_pp_G + 1u))) \
            return;                                                          \
        const uint64_t _pp_queries = _pp_sp.queries;                         \
        bool _pp_is_q;                                                       \
        if (seismic_steer(_pp_is_q, _pp_tiled && _pp_head < _pp_KV * _pp_G)) { \
            const uint _pp_qhead = _pp_is_q ? _pp_head : 0u;                 \
            const uint _pp_kv = _pp_qhead / _pp_G, _pp_g = _pp_qhead % _pp_G; \
            const uint64_t _pp_qrow = (uint64_t(_pp_kv) * _pp_padded + _pp_row) * _pp_G + _pp_g; \
            const uint64_t _pp_at = _pp_qrow * _pp_W + _pp_lane * _pp_E;     \
            attn_lv _pp_x = attn_lv_zero();                                  \
            bool _pp_real;                                                   \
            if (seismic_steer(_pp_real, _pp_is_q && _pp_row < _pp_rows)) {   \
                const uint64_t _pp_src = _pp_real ? _pp_row : 0ul;           \
                ATTN_PREPARE_INLINE(ATTENTION_QUERY_BUFFER + ((_pp_src * _pp_KV * _pp_G + _pp_qhead) * ATTENTION_QUERY_STRIDE) * 2ul, \
                    ATTENTION_QUERY_NORM, SEISMIC_PTR(SEISMIC_BUFFER_QUERY_NORM), \
                    SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + _pp_src * 16ul, \
                    SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS), SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES), \
                    ATTENTION_AMPLITUDE_BUFFER, element_word_f32(SEISMIC_PARAM_EPSILON), _pp_lane, rounding_none(), _pp_x); \
                if (!_pp_real)                                               \
                    _pp_x = attn_lv_zero();                                  \
            }                                                                \
            attn_lv_round_a(_pp_x);                                          \
            int _pp_exp;                                                     \
            PREFILL_QUERY_EXPONENT_INLINE(_pp_x, _pp_exp);                   \
            if (_pp_is_q) {                                                  \
                const float _pp_inv = staging_pow2(-_pp_exp);                \
                for (uint _pp_i = 0u; _pp_i < ATTENTION_E; ++_pp_i)          \
                    element_put(ELEMENT_F16, _pp_queries, _pp_at + _pp_i, attn_lv_get(_pp_x, _pp_i) * _pp_inv); \
                if (_pp_lane == 0u)                                          \
                    element_f32_put(_pp_sp.query_factors + _pp_qrow * 4ul, staging_pow2(_pp_exp)); \
            }                                                                \
        }                                                                    \
        if (ATTENTION_FRESH) {                                               \
            bool _pp_is_fr;                                                  \
            if (seismic_steer(_pp_is_fr, _pp_tiled && _pp_head >= _pp_KV * _pp_G && _pp_row < _pp_rows)) { \
                const uint _pp_kv = _pp_is_fr ? _pp_head - _pp_KV * _pp_G : 0u; \
                const uint64_t _pp_tok = _pp_is_fr ? _pp_row : 0ul;          \
                const uint64_t _pp_src = (_pp_tok * _pp_KV + _pp_kv) * _pp_W; \
                const int _pp_dest = _pp_is_fr ? element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS) + _pp_tok * 4ul) : -1; \
                attn_lv _pp_k, _pp_v;                                        \
                HISTORY_FRESH_ROW_INLINE(true, _pp_tok, _pp_kv, _pp_lane, _pp_k); \
                HISTORY_HOLD_INLINE(_pp_h, true, _pp_dest, _pp_kv, _pp_lane, true, _pp_k); \
                if (ATTENTION_STORED_KEY) {                                  \
                    _pp_v = _pp_k;                                           \
                } else {                                                     \
                    HISTORY_FRESH_ROW_INLINE(false, _pp_tok, _pp_kv, _pp_lane, _pp_v); \
                    HISTORY_HOLD_INLINE(_pp_h, false, _pp_dest, _pp_kv, _pp_lane, true, _pp_v); \
                }                                                            \
                if (_pp_is_fr) {                                             \
                    const uint64_t _pp_keys = _pp_sp.keys;                   \
                    const uint64_t _pp_vals = _pp_sp.values;                 \
                    for (uint _pp_i = 0u; _pp_i < ATTENTION_E; ++_pp_i) {    \
                        element_put(ELEMENT_F16, _pp_keys, _pp_src + _pp_lane * _pp_E + _pp_i, attn_lv_get(_pp_k, _pp_i)); \
                        element_put(ELEMENT_F16, _pp_vals, _pp_src + _pp_lane * _pp_E + _pp_i, attn_lv_get(_pp_v, _pp_i)); \
                    }                                                        \
                }                                                            \
            }                                                                \
        }                                                                    \
    } while (false)

// ---------------------------------------------------------------------------
// L2.

// Columns [column, column + w) of the lane's E columns of a row, as f16, into
// row `row` of the tile at shared half `base` (row pitch `pitch`).
// On `!SEISMIC_HAS_MATRIX`, writes through `seismic_shared_u32` (single
// Workgroup block, Issue #716); when `ATTENTION_E` is odd (e.g. `W == 32`,
// `ATTENTION_E == 1`), `PREFILL_PUT_ROW_LV_INLINE` exchanges the odd lane's
// first column with its even partner directly in the entry body before
// guarding on `LIVE` so subgroup shuffles stay uniform and outside helpers.
#if SEISMIC_HAS_MATRIX
void prefill_put_row_lv(uint base, uint pitch, uint row, uint column, const uint w, uint lane, attn_lv x) {
    for (uint i = 0u; i < ATTENTION_E; ++i) {
        const uint c = lane * ATTENTION_E + i;
        if (c >= column && c < column + w)
            seismic_shared_u16[base + row * pitch + c - column] = seismic_f32_to_f16(attn_lv_get(x, i));
    }
}
#define PREFILL_PUT_ROW_LV_INLINE(BASE, PITCH, ROW, COLUMN, W_ARG, LANE, X_LV, LIVE) \
    do {                                                                              \
        if ((LIVE))                                                                   \
            prefill_put_row_lv((BASE), (PITCH), (ROW), (COLUMN), (W_ARG), (LANE), (X_LV)); \
    } while (false)
#else
void prefill_put_row_lv_even(uint base, uint pitch, uint row, uint column, const uint w, uint lane, attn_lv x) {
    for (uint i = 0u; i + 1u < ATTENTION_E; i += 2u) {
        const uint c = lane * ATTENTION_E + i;
        if (c >= column && c + 1u < column + w)
            seismic_shared_u32[(base + row * pitch + c - column) / 2u] =
                element_pack2(ELEMENT_F16, attn_lv_get(x, i), attn_lv_get(x, i + 1u));
    }
}

void prefill_put_row_lv_odd(uint base, uint pitch, uint row, uint column, const uint w, uint lane, attn_lv x,
    float peer_first) {
    const uint off = lane & 1u;
    // Uniform trip count `(ATTENTION_E - 1u) / 2u` across even and odd lanes so
    // `uniformity.rs` never sees a lane-varying loop ahead of subsequent
    // subgroup shuffles on targets with `maximal_reconvergence == false`.
    for (uint pair = 0u; pair < (ATTENTION_E - 1u) / 2u; ++pair) {
        const uint i = 2u * pair + off;
        const uint c = lane * ATTENTION_E + i;
        if (c >= column && c + 1u < column + w)
            seismic_shared_u32[(base + row * pitch + c - column) / 2u] =
                element_pack2(ELEMENT_F16, attn_lv_get(x, i), attn_lv_get(x, i + 1u));
    }
    if (off == 0u) {
        const uint c = lane * ATTENTION_E + ATTENTION_E - 1u;
        if (c >= column && c + 1u < column + w)
            seismic_shared_u32[(base + row * pitch + c - column) / 2u] =
                element_pack2(ELEMENT_F16, attn_lv_get(x, ATTENTION_E - 1u), peer_first);
    }
}

#if !defined(SEISMIC_STATIC_P) || (((2 * SEISMIC_STATIC_P + SEISMIC_STATIC_S) / 32) & 1) != 0
#define PREFILL_PUT_ROW_LV_INLINE(BASE, PITCH, ROW, COLUMN, W_ARG, LANE, X_LV, LIVE) \
    do {                                                                              \
        if ((ATTENTION_E & 1u) != 0u) {                                               \
            const float _ppr_peer = subgroupShuffleXor(attn_lv_get((X_LV), 0u), 1u);  \
            if ((LIVE))                                                               \
                prefill_put_row_lv_odd((BASE), (PITCH), (ROW), (COLUMN), (W_ARG), (LANE), (X_LV), _ppr_peer); \
        } else if ((LIVE)) {                                                          \
            prefill_put_row_lv_even((BASE), (PITCH), (ROW), (COLUMN), (W_ARG), (LANE), (X_LV)); \
        }                                                                             \
    } while (false)
#else
#define PREFILL_PUT_ROW_LV_INLINE(BASE, PITCH, ROW, COLUMN, W_ARG, LANE, X_LV, LIVE) \
    do {                                                                              \
        if ((LIVE))                                                                   \
            prefill_put_row_lv_even((BASE), (PITCH), (ROW), (COLUMN), (W_ARG), (LANE), (X_LV)); \
    } while (false)
#endif
#endif

#if !PREFILL_PREPARED
#define PREFILL_STAGE_INLINE(H, SP, IS_KEY, HISTORICAL, FIRST, END, KV_HEAD, COLUMN, W_ARG) \
    do {                                                                      \
        const attention_history _ps_h = (H);                                  \
        const bool _ps_ik = (IS_KEY);                                         \
        const int _ps_first = (FIRST);                                        \
        const int _ps_end = (END);                                            \
        const uint _ps_kv = (KV_HEAD);                                        \
        const uint _ps_col = (COLUMN);                                        \
        const uint _ps_w = (W_ARG);                                           \
        if ((HISTORICAL)) {                                                   \
            history_stage(_ps_h, _ps_ik, _ps_first, _ps_end, _ps_kv, _ps_col, _ps_w, 0u); \
        } else {                                                              \
            bool _ps_held;                                                    \
            for (uint _ps_r = SEISMIC_SUBGROUP; seismic_steer(_ps_held, _ps_r < FLASH_KEYS); _ps_r += SEISMIC_SUBGROUPS) { \
                const int _ps_t = _ps_first + int(_ps_r);                     \
                attn_lv _ps_x = attn_lv_zero();                               \
                bool _ps_staged;                                              \
                if (seismic_steer(_ps_staged, _ps_held && _ps_t < _ps_end)) { \
                    HISTORY_FRESH_ROW_INLINE(_ps_ik, uint64_t(_ps_staged ? _ps_t : _ps_first), _ps_kv, SEISMIC_LANE, _ps_x); \
                    HISTORY_HOLD_INLINE(_ps_h, _ps_ik, -1, _ps_kv, SEISMIC_LANE, true, _ps_x); \
                    if (!_ps_staged)                                          \
                        _ps_x = attn_lv_zero();                               \
                }                                                             \
                PREFILL_PUT_ROW_LV_INLINE(0u, flash_pitch(_ps_w), _ps_r, _ps_col, _ps_w, SEISMIC_LANE, _ps_x, _ps_held); \
            }                                                                 \
        }                                                                     \
    } while (false)
#else
void prefill_stage_prepared(attention_history h, prefill_scratch scratch_planes, const bool is_key, bool historical,
    int first, int end, uint kv_head, uint column, const uint w) {
    if (historical) {
        history_stage(h, is_key, first, end, kv_head, column, w, 0u);
    } else {
        const uint64_t plane = is_key ? scratch_planes.keys : scratch_planes.values;
        flash_stage(ELEMENT_F16, plane, uint64_t(ATTENTION_KV * ATTENTION_W), uint64_t(kv_head * ATTENTION_W + column),
            first, end, w, 0u);
    }
}
#define PREFILL_STAGE_INLINE(H, SP, IS_KEY, HISTORICAL, FIRST, END, KV_HEAD, COLUMN, W_ARG) \
    prefill_stage_prepared((H), (SP), (IS_KEY), (HISTORICAL), (FIRST), (END), (KV_HEAD), (COLUMN), (W_ARG))
#endif

#ifdef PREFILL_DECODE
// Row `row`'s pick `pick`: its row of the pick plane, or -1 for none (also
// past the row's picks).
int prefill_pick(uint64_t row, uint pick) {
    return pick < PREFILL_PICK_COUNT
        ? element_i32_at(PREFILL_PICK_ROWS + (row * uint64_t(PREFILL_PICK_COUNT) + uint64_t(pick)) * 4ul)
        : -1;
}

// Stages columns [column, column + w) of row `row`'s picks [pick0, pick0 +
// 32) of one kv head as the f16 tile at shared half 0 (row pitch w + 8),
// gathered from the pick plane; a pick of -1 stages zeros.
void prefill_stage_picks(uint64_t row, uint pick0, uint kv_head, uint column, const uint w) {
    const uint pieces = w / 8u;
    const uint64_t head_bytes = uint64_t(ATTENTION_W) * ELEMENT_BYTES(ACTIVATION_A);
    for (uint item = SEISMIC_THREAD; item < FLASH_KEYS * pieces; item += gl_WorkGroupSize.x) {
        const uint k = item / pieces;
        const uint c = (item % pieces) * 8u;
        const int index = prefill_pick(row, pick0 + k);
        uvec4 bits = uvec4(0u);
        if (index >= 0) {
            bits = element_uvec4_at(history_address(PREFILL_PICK_PLANE, uint64_t(index), PREFILL_PICK_SLAB_ROWS,
                uint64_t(ATTENTION_KV) * head_bytes, head_bytes, kv_head) + uint64_t(column + c) * ELEMENT_BYTES(ACTIVATION_A));
            if (ACTIVATION_A == ELEMENT_BF16) {
                vec4 even, odd;
                element_split8(ELEMENT_BF16, bits, even, odd);
                bits = element_pack8(ELEMENT_F16, even, odd);
            }
        }
        ATTENTION_SH_UVEC4_STORE((k * flash_pitch(w) + c) / 8u, bits);
    }
}

// Zero-array container for decode tile row totals (`PREFILL_STATIC_QT <= 128`).
#if defined(PREFILL_STATIC_ROWS) && defined(SEISMIC_STATIC_G)
#define PREFILL_STATIC_QT (PREFILL_STATIC_ROWS / SEISMIC_STATIC_G)
#else
#define PREFILL_STATIC_QT 64
#endif
#if PREFILL_STATIC_QT > 128
#error "prefill_qt_u32 holds at most 128 decode tile rows"
#endif
struct prefill_qt_u32 {
    uvec4 q0;
#if PREFILL_STATIC_QT > 4
    uvec4 q1;
#endif
#if PREFILL_STATIC_QT > 8
    uvec4 q2, q3;
#endif
#if PREFILL_STATIC_QT > 16
    uvec4 q4, q5, q6, q7;
#endif
#if PREFILL_STATIC_QT > 32
    uvec4 q8, q9, q10, q11;
    uvec4 q12, q13, q14, q15;
#endif
#if PREFILL_STATIC_QT > 64
    uvec4 q16, q17, q18, q19;
    uvec4 q20, q21, q22, q23;
    uvec4 q24, q25, q26, q27;
    uvec4 q28, q29, q30, q31;
#endif
};
prefill_qt_u32 prefill_qt_u32_zero() {
    const uvec4 z = uvec4(0u);
    prefill_qt_u32 a;
    a.q0 = z;
#if PREFILL_STATIC_QT > 4
    a.q1 = z;
#endif
#if PREFILL_STATIC_QT > 8
    a.q2 = z; a.q3 = z;
#endif
#if PREFILL_STATIC_QT > 16
    a.q4 = z; a.q5 = z; a.q6 = z; a.q7 = z;
#endif
#if PREFILL_STATIC_QT > 32
    a.q8 = z; a.q9 = z; a.q10 = z; a.q11 = z;
    a.q12 = z; a.q13 = z; a.q14 = z; a.q15 = z;
#endif
#if PREFILL_STATIC_QT > 64
    a.q16 = z; a.q17 = z; a.q18 = z; a.q19 = z;
    a.q20 = z; a.q21 = z; a.q22 = z; a.q23 = z;
    a.q24 = z; a.q25 = z; a.q26 = z; a.q27 = z;
    a.q28 = z; a.q29 = z; a.q30 = z; a.q31 = z;
#endif
    return a;
}
uint prefill_qt_u32_get(prefill_qt_u32 a, uint i) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: return attn_uv4_get(a.q0, k);
#if PREFILL_STATIC_QT > 4
    case 1u: return attn_uv4_get(a.q1, k);
#endif
#if PREFILL_STATIC_QT > 8
    case 2u: return attn_uv4_get(a.q2, k); case 3u: return attn_uv4_get(a.q3, k);
#endif
#if PREFILL_STATIC_QT > 16
    case 4u: return attn_uv4_get(a.q4, k); case 5u: return attn_uv4_get(a.q5, k);
    case 6u: return attn_uv4_get(a.q6, k); case 7u: return attn_uv4_get(a.q7, k);
#endif
#if PREFILL_STATIC_QT > 32
    case 8u: return attn_uv4_get(a.q8, k); case 9u: return attn_uv4_get(a.q9, k);
    case 10u: return attn_uv4_get(a.q10, k); case 11u: return attn_uv4_get(a.q11, k);
    case 12u: return attn_uv4_get(a.q12, k); case 13u: return attn_uv4_get(a.q13, k);
    case 14u: return attn_uv4_get(a.q14, k); case 15u: return attn_uv4_get(a.q15, k);
#endif
#if PREFILL_STATIC_QT > 64
    case 16u: return attn_uv4_get(a.q16, k); case 17u: return attn_uv4_get(a.q17, k);
    case 18u: return attn_uv4_get(a.q18, k); case 19u: return attn_uv4_get(a.q19, k);
    case 20u: return attn_uv4_get(a.q20, k); case 21u: return attn_uv4_get(a.q21, k);
    case 22u: return attn_uv4_get(a.q22, k); case 23u: return attn_uv4_get(a.q23, k);
    case 24u: return attn_uv4_get(a.q24, k); case 25u: return attn_uv4_get(a.q25, k);
    case 26u: return attn_uv4_get(a.q26, k); case 27u: return attn_uv4_get(a.q27, k);
    case 28u: return attn_uv4_get(a.q28, k); case 29u: return attn_uv4_get(a.q29, k);
    case 30u: return attn_uv4_get(a.q30, k); case 31u: return attn_uv4_get(a.q31, k);
#endif
    default: return 0u;
    }
}
void prefill_qt_u32_set(inout prefill_qt_u32 a, uint i, uint v) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: attn_uv4_set(a.q0, k, v); break;
#if PREFILL_STATIC_QT > 4
    case 1u: attn_uv4_set(a.q1, k, v); break;
#endif
#if PREFILL_STATIC_QT > 8
    case 2u: attn_uv4_set(a.q2, k, v); break; case 3u: attn_uv4_set(a.q3, k, v); break;
#endif
#if PREFILL_STATIC_QT > 16
    case 4u: attn_uv4_set(a.q4, k, v); break; case 5u: attn_uv4_set(a.q5, k, v); break;
    case 6u: attn_uv4_set(a.q6, k, v); break; case 7u: attn_uv4_set(a.q7, k, v); break;
#endif
#if PREFILL_STATIC_QT > 32
    case 8u: attn_uv4_set(a.q8, k, v); break; case 9u: attn_uv4_set(a.q9, k, v); break;
    case 10u: attn_uv4_set(a.q10, k, v); break; case 11u: attn_uv4_set(a.q11, k, v); break;
    case 12u: attn_uv4_set(a.q12, k, v); break; case 13u: attn_uv4_set(a.q13, k, v); break;
    case 14u: attn_uv4_set(a.q14, k, v); break; case 15u: attn_uv4_set(a.q15, k, v); break;
#endif
#if PREFILL_STATIC_QT > 64
    case 16u: attn_uv4_set(a.q16, k, v); break; case 17u: attn_uv4_set(a.q17, k, v); break;
    case 18u: attn_uv4_set(a.q18, k, v); break; case 19u: attn_uv4_set(a.q19, k, v); break;
    case 20u: attn_uv4_set(a.q20, k, v); break; case 21u: attn_uv4_set(a.q21, k, v); break;
    case 22u: attn_uv4_set(a.q22, k, v); break; case 23u: attn_uv4_set(a.q23, k, v); break;
    case 24u: attn_uv4_set(a.q24, k, v); break; case 25u: attn_uv4_set(a.q25, k, v); break;
    case 26u: attn_uv4_set(a.q26, k, v); break; case 27u: attn_uv4_set(a.q27, k, v); break;
    case 28u: attn_uv4_set(a.q28, k, v); break; case 29u: attn_uv4_set(a.q29, k, v); break;
    case 30u: attn_uv4_set(a.q30, k, v); break; case 31u: attn_uv4_set(a.q31, k, v); break;
#endif
    default: break;
    }
}

// The key tiles of a sequence of `total` keys.
uint prefill_tiles(uint total) { return (total + PREFILL_KEYS - 1u) / PREFILL_KEYS; }

#ifdef PREFILL_DECODE
// A decode row's tiles per partition for its `tiles` key and pick tiles: the
// decode key rule (`attention_partition_span`) in tiles, its floor SPAN keys.
#if PREFILL_SPAN % 32 != 0
#error "the matrix decode's floor is whole key tiles (FLASH_KEYS, 32)"
#endif
uint prefill_run(uint tiles) {
    return attention_partition_span(tiles, uint(PREFILL_SPAN) / PREFILL_KEYS, PREFILL_PARTS);
}
#endif

// Whether row `row`'s key sequence is a prefix of row `lead`'s: their spans
// agree before the row's last non-empty one, which starts where the lead's
// does and ends no later. Counted by the calling invocation alone.
bool prefill_prefix(uint64_t visible, uint64_t fresh, uint64_t row, uint64_t lead, uint64_t spans) {
    uint64_t last = 0ul;
    bool any = false;
    for (uint64_t index = 0ul; index <= spans; ++index) {
        if (attention_span_length(visible, fresh, row, spans, index) > 0u) {
            last = index;
            any = true;
        }
    }
    bool prefix = true;
    for (uint64_t index = 0ul; any && index <= last; ++index) {
        int lo, hi, lead_lo, lead_hi;
        attention_span(visible, fresh, row, spans, index, lo, hi);
        attention_span(visible, fresh, lead, spans, index, lead_lo, lead_hi);
        const bool empty = hi <= lo, lead_empty = lead_hi <= lead_lo;
        prefix = prefix && (index < last ? (empty && lead_empty) || (lo == lead_lo && hi == lead_hi)
                                         : lo == lead_lo && hi <= lead_hi);
    }
    return prefix;
}

void prefill_stage_positions_hist(attention_history h, prefill_scratch scratch_planes, const bool is_key, int first,
    int end, int historical, int fresh_lo, uvec2 start, uint64_t row, uint kv_head, uint column, const uint w) {
    const uint64_t visible = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);
    const uint64_t fresh = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);
    const uint64_t spans = SEISMIC_DIM_R;
    const uint pieces = w / 8u;
    seismic_strided(uint, item, SEISMIC_THREAD, FLASH_KEYS * pieces, gl_WorkGroupSize.x) {
        const uint k = item / pieces;
        const uint c = (item % pieces) * 8u;
        const int key = first + int(k);
        uvec4 bits = uvec4(0u);
        bool store = true;
        if (key < historical) {
            uint64_t span = uint64_t(start.x);
            int offset = int(start.y), lo, hi;
            attention_span(visible, fresh, row, spans, span, lo, hi);
            while (key >= offset + max(hi - lo, 0)) {
                offset += max(hi - lo, 0);
                attention_span(visible, fresh, row, spans, ++span, lo, hi);
            }
            bits = history_piece(h, is_key, lo + key - offset, kv_head, column + c);
        } else if (key < end) {
#if PREFILL_PREPARED
            const uint64_t t = uint64_t(fresh_lo + key - historical);
            bits = element_uvec4_at((is_key ? scratch_planes.keys : scratch_planes.values)
                + ((t * ATTENTION_KV + kv_head) * ATTENTION_W + column + c) * 2ul);
#else
            store = false;
#endif
        }
        if (store)
            ATTENTION_SH_UVEC4_STORE((k * flash_pitch(w) + c) / 8u, bits);
    }
}

#if !PREFILL_PREPARED
#define PREFILL_STAGE_POSITIONS_FRESH_INLINE(H, IS_KEY, FIRST, END, HISTORICAL, FRESH_LO, KV_HEAD, COLUMN, W_ARG) \
    do {                                                                      \
        seismic_rejoin();                                                     \
        bool _pspf_held;                                                      \
        for (uint _pspf_r = SEISMIC_SUBGROUP; seismic_steer(_pspf_held, _pspf_r < FLASH_KEYS); _pspf_r += SEISMIC_SUBGROUPS) { \
            const int _pspf_key = (FIRST) + int(_pspf_r);                     \
            bool _pspf_is_fr;                                                 \
            if (seismic_steer(_pspf_is_fr, _pspf_held && _pspf_key >= (HISTORICAL) && _pspf_key < (END))) { \
                attn_lv _pspf_x;                                              \
                HISTORY_FRESH_ROW_INLINE((IS_KEY), uint64_t((FRESH_LO) + (_pspf_is_fr ? _pspf_key : max((FIRST), (HISTORICAL))) - (HISTORICAL)), \
                    (KV_HEAD), SEISMIC_LANE, _pspf_x);                        \
                HISTORY_HOLD_INLINE((H), (IS_KEY), -1, (KV_HEAD), SEISMIC_LANE, true, _pspf_x); \
                PREFILL_PUT_ROW_LV_INLINE(0u, flash_pitch((W_ARG)), _pspf_r, (COLUMN), (W_ARG), SEISMIC_LANE, _pspf_x, _pspf_is_fr); \
            }                                                                 \
        }                                                                     \
    } while (false)
#else
#define PREFILL_STAGE_POSITIONS_FRESH_INLINE(H, IS_KEY, FIRST, END, HISTORICAL, FRESH_LO, KV_HEAD, COLUMN, W_ARG) do {} while (false)
#endif

#define PREFILL_STAGE_POSITIONS_INLINE(H, SP, IS_KEY, FIRST, END, ROW, KV_HEAD, COLUMN, W_ARG) \
    do {                                                                      \
        const uint64_t _psp_vis = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);        \
        const uint64_t _psp_fr = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);           \
        const uint64_t _psp_sp = SEISMIC_DIM_R;                               \
        const uint64_t _psp_row = (ROW);                                      \
        const int _psp_first = (FIRST);                                       \
        const int _psp_end = (END);                                           \
        int _psp_flo, _psp_fhi;                                               \
        attention_span(_psp_vis, _psp_fr, _psp_row, _psp_sp, _psp_sp, _psp_flo, _psp_fhi); \
        const int _psp_hist = _psp_end - max(_psp_fhi - _psp_flo, 0);         \
        uvec2 _psp_start;                                                     \
        ATTENTION_LOCATE_INLINE(_psp_vis, _psp_fr, _psp_row, _psp_sp, uint(_psp_first), _psp_start); \
        prefill_stage_positions_hist((H), (SP), (IS_KEY), _psp_first, _psp_end, _psp_hist, _psp_flo, _psp_start, _psp_row, (KV_HEAD), (COLUMN), (W_ARG)); \
        PREFILL_STAGE_POSITIONS_FRESH_INLINE((H), (IS_KEY), _psp_first, _psp_end, _psp_hist, _psp_flo, (KV_HEAD), (COLUMN), (W_ARG)); \
    } while (false)
#endif

// The union [lo, hi) of the tile's non-empty row intervals and the
// intersection [common_lo, common_hi) of all its row intervals, for span
// `index`. Every subgroup computes the same four bounds from the tile rows.
ivec4 prefill_interval(uint64_t visible, uint64_t fresh, uint64_t tile_first, uint64_t rows, uint64_t spans, uint64_t index) {
    int union_lo = 0x7fffffff, union_hi = int(0x80000000);
    int common_lo = int(0x80000000), common_hi = 0x7fffffff;
    for (uint i = 0u; i < PREFILL_QT; ++i) {
        const uint64_t row = tile_first + i;
        if (row >= rows)
            break;
        int lo, hi;
        attention_span(visible, fresh, row, spans, index, lo, hi);
        if (hi > lo) {
            union_lo = min(union_lo, lo);
            union_hi = max(union_hi, hi);
        }
        common_lo = max(common_lo, lo);
        common_hi = min(common_hi, hi);
    }
    return ivec4(union_lo, union_hi, common_lo, common_hi);
}

uint prefill_span_tiles(ivec4 interval) {
    return interval.y > interval.x ? uint(interval.y - interval.x + int(PREFILL_KEYS) - 1) / PREFILL_KEYS : 0u;
}

// The key tiles of span `index` (none past the fresh span).
uint prefill_index_tiles(uint64_t visible, uint64_t fresh, uint64_t tile_first, uint64_t rows, uint64_t spans,
    uint64_t index) {
    return index > spans ? 0u : prefill_span_tiles(prefill_interval(visible, fresh, tile_first, rows, spans, index));
}

#define PREFILL_TOTAL_TILES_INLINE(VISIBLE, FRESH, TILE_FIRST, ROWS, SPANS, OUT_TOTAL) \
    do {                                                                      \
        const uint64_t _ptt_vis = (VISIBLE);                                  \
        const uint64_t _ptt_fr = (FRESH);                                     \
        const uint64_t _ptt_tf = (TILE_FIRST);                                \
        const uint64_t _ptt_rows = (ROWS);                                    \
        const uint64_t _ptt_sp = (SPANS);                                     \
        uint _ptt_tot = 0u;                                                   \
        seismic_strided(uint64_t, _ptt_idx, uint64_t(SEISMIC_LANE), _ptt_sp + 1ul, 32ul) \
            _ptt_tot += prefill_index_tiles(_ptt_vis, _ptt_fr, _ptt_tf, _ptt_rows, _ptt_sp, _ptt_idx); \
        (OUT_TOTAL) = seismic_hardware_first(seismic_subgroup_add(_ptt_tot)); \
    } while (false)

#define PREFILL_LOCATE_TILE_INLINE(VISIBLE, FRESH, TILE_FIRST, ROWS, SPANS, TILE_ARG, OUT_LOC) \
    do {                                                                      \
        const uint64_t _plt_vis = (VISIBLE);                                  \
        const uint64_t _plt_fr = (FRESH);                                     \
        const uint64_t _plt_tf = (TILE_FIRST);                                \
        const uint64_t _plt_rows = (ROWS);                                    \
        const uint64_t _plt_sp = (SPANS);                                     \
        const uint _plt_tile = (TILE_ARG);                                    \
        uint _plt_carried = 0u;                                               \
        bool _plt_done = false;                                               \
        uvec2 _plt_res = uvec2(uint(_plt_sp) + 1u, 0u);                       \
        for (uint64_t _plt_base = 0ul; _plt_base <= _plt_sp && !_plt_done; _plt_base += 32ul) { \
            uint _plt_found;                                                  \
            bool _plt_hit;                                                    \
            REDUCE_LANES_LOCATE_INLINE(                                       \
                prefill_index_tiles(_plt_vis, _plt_fr, _plt_tf, _plt_rows, _plt_sp, _plt_base + SEISMIC_LANE), \
                _plt_tile, _plt_carried, _plt_found, _plt_hit);               \
            if (seismic_hardware_first(uint(_plt_hit)) != 0u) {               \
                _plt_res = seismic_hardware_first(uvec2(uint(_plt_base) + _plt_found, _plt_carried)); \
                _plt_done = true;                                             \
            }                                                                 \
        }                                                                     \
        (OUT_LOC) = _plt_done ? _plt_res : seismic_hardware_first(uvec2(uint(_plt_sp) + 1u, _plt_carried)); \
    } while (false)

vec4 prefill_mask_vec4(vec4 v, float scale, int t0, bool inside, int row_lo, int row_hi) {
    v *= scale;
    if (!inside) {
        if (!(t0 + 0 >= row_lo && t0 + 0 < row_hi)) v.x = -ATTENTION_INF;
        if (!(t0 + 1 >= row_lo && t0 + 1 < row_hi)) v.y = -ATTENTION_INF;
        if (!(t0 + 2 >= row_lo && t0 + 2 < row_hi)) v.z = -ATTENTION_INF;
        if (!(t0 + 3 >= row_lo && t0 + 3 < row_hi)) v.w = -ATTENTION_INF;
    }
    return v;
}

flash_lane16 prefill_lane_scores_lv(uint scratch, float scale, int first, bool inside, int row_lo, int row_hi) {
    flash_lane16 s = flash_lane_scores_lv(scratch);
    const int base_t = first + int(16u * (SEISMIC_LANE / 16u));
    s.v0 = prefill_mask_vec4(s.v0, scale, base_t + 0, inside, row_lo, row_hi);
    s.v1 = prefill_mask_vec4(s.v1, scale, base_t + 4, inside, row_lo, row_hi);
    s.v2 = prefill_mask_vec4(s.v2, scale, base_t + 8, inside, row_lo, row_hi);
    s.v3 = prefill_mask_vec4(s.v3, scale, base_t + 12, inside, row_lo, row_hi);
    return s;
}

#if !defined(PREFILL_DECODE)
// Coherent reference for same-launch exchange of `PREFILL_BASES_BUFFER`
// inside `prefill_list`: `element_i32_put`/`element_i32_at` are non-coherent
// and cannot be ordered within one dispatch by `memoryBarrierBuffer(); barrier()`.
// Place `devicecoherent` directly on member `v` (not `coherent` on the block)
// so `#pragma use_vulkan_memory_model` emits `MakePointerAvailable|MakePointerVisible|NonPrivatePointer`.
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer prefill_coherent_i32 { devicecoherent int v; };

// Whether row `row` reads key `key` of span `index` (bounds from `lo`) under
// the WorkList: the bit of the key's block; a block past the bitmap is not
// read.
// `base` is the row's key ordinal at the span's start.
bool prefill_reads(uint64_t row, int base, int key, int lo) {
    if (!PREFILL_SELECTED)
        return true;
    const int ordinal = base + key - lo;
    const uint block = uint(ordinal) / uint(PREFILL_BLOCK_ROWS);
    if (block / 32u >= uint(PREFILL_SELECTION_WORDS))
        return false;
    const uint word = element_u32_at(PREFILL_SELECTION_BUFFER
        + (row * uint64_t(PREFILL_SELECTION_WORDS) + uint64_t(block / 32u)) * 4ul);
    return ((word >> (block % 32u)) & 1u) != 0u;
}

// Whether row `row` reads any key in [first_key, last_key) of span `index`
// (bounds from `lo`, at most PREFILL_KEYS = 32 keys, so at most 2 consecutive
// bitmap words at PREFILL_BLOCK_ROWS >= 1).
bool prefill_reads_any(uint64_t row, int base, int first_key, int last_key, int lo) {
    if (!PREFILL_SELECTED)
        return first_key < last_key;
    if (first_key >= last_key)
        return false;
    const uint b_lo = uint(base + first_key - lo) / uint(PREFILL_BLOCK_ROWS);
    const uint b_hi = uint(base + (last_key - 1) - lo) / uint(PREFILL_BLOCK_ROWS);
    const uint w_lo = b_lo / 32u;
    const uint w_hi = b_hi / 32u;
    const uint mask0 = ~0u << (b_lo % 32u);
    const uint mask1 = ~0u >> (31u - (b_hi % 32u));
    const uint64_t row_words = PREFILL_SELECTION_BUFFER + row * uint64_t(PREFILL_SELECTION_WORDS) * 4ul;
    if (w_lo == w_hi)
        return w_lo < uint(PREFILL_SELECTION_WORDS)
            && (element_u32_at(row_words + uint64_t(w_lo) * 4ul) & (mask0 & mask1)) != 0u;
    return (w_lo < uint(PREFILL_SELECTION_WORDS)
               && (element_u32_at(row_words + uint64_t(w_lo) * 4ul) & mask0) != 0u)
        || (w_hi < uint(PREFILL_SELECTION_WORDS)
               && (element_u32_at(row_words + uint64_t(w_hi) * 4ul) & mask1) != 0u);
}

// The least key ordinal at or past `ordinal`, and before `end`, that row `row`
// reads under the WorkList (the next set bit of its bitmap, the blocks past
// the bitmap unread), or `end` when it reads none there. It reads the
// bitmap's words, not its keys, so a walk of the selected keys costs its
// selection and the bitmap's words, not the context.
//
// The whole hardware subgroup calls it with `ordinal` and `end` held alike by
// each logical subgroup. On 64 lanes they may differ between its logical
// subgroups, so the scan cannot leave at the first one's read: it runs until
// every one has its own.
#if SEISMIC_SUBGROUP_LANES == 32
uint prefill_next_read_w32(uint64_t row, uint ordinal, uint end) {
    if (!PREFILL_SELECTED || ordinal >= end)
        return ordinal;
    const uint block = ordinal / uint(PREFILL_BLOCK_ROWS);
    for (uint w = block / 32u; w < uint(PREFILL_SELECTION_WORDS); ++w) {
        uint word = element_u32_at(PREFILL_SELECTION_BUFFER + (row * uint64_t(PREFILL_SELECTION_WORDS) + uint64_t(w)) * 4ul);
        if (w == block / 32u)
            word &= ~0u << (block % 32u);
        if (word != 0u)
            return min(max((w * 32u + uint(findLSB(word))) * uint(PREFILL_BLOCK_ROWS), ordinal), end);
    }
    return end;
}
#define PREFILL_NEXT_READ_INLINE(ROW, ORDINAL, END, OUT_NEXT)                \
    ((OUT_NEXT) = prefill_next_read_w32((ROW), (ORDINAL), (END)))
#else
#define PREFILL_NEXT_READ_INLINE(ROW, ORDINAL, END, OUT_NEXT)                \
    do {                                                                     \
        const uint64_t _pnr_row = (ROW);                                     \
        const uint _pnr_ord = (ORDINAL);                                     \
        const uint _pnr_end = (END);                                         \
        if (!PREFILL_SELECTED) {                                             \
            (OUT_NEXT) = _pnr_ord;                                           \
        } else {                                                             \
            bool _pnr_found = _pnr_ord >= _pnr_end;                          \
            uint _pnr_next = _pnr_found ? _pnr_ord : _pnr_end;               \
            const uint _pnr_block = _pnr_ord / uint(PREFILL_BLOCK_ROWS);     \
            bool _pnr_scans;                                                 \
            for (uint _pnr_w = _pnr_block / 32u; seismic_steer(_pnr_scans, !_pnr_found && _pnr_w < uint(PREFILL_SELECTION_WORDS)); ++_pnr_w) { \
                if (_pnr_scans) {                                            \
                    uint _pnr_word = element_u32_at(PREFILL_SELECTION_BUFFER + (_pnr_row * uint64_t(PREFILL_SELECTION_WORDS) + uint64_t(_pnr_w)) * 4ul); \
                    if (_pnr_w == _pnr_block / 32u)                          \
                        _pnr_word &= ~0u << (_pnr_block % 32u);              \
                    if (_pnr_word != 0u) {                                   \
                        _pnr_next = min(max((_pnr_w * 32u + uint(findLSB(_pnr_word))) * uint(PREFILL_BLOCK_ROWS), _pnr_ord), _pnr_end); \
                        _pnr_found = true;                                   \
                    }                                                        \
                }                                                            \
            }                                                                \
            (OUT_NEXT) = _pnr_next;                                          \
        }                                                                    \
    } while (false)
#endif

vec4 prefill_mask_selected_v4(vec4 v, int t0, int k_lo, int k_hi, int row_base, int row_lo, uint w_lo, uint word0, uint word1) {
    for (uint j = 0u; j < 4u; ++j) {
        const int t = t0 + int(j);
        if (t >= k_lo && t < k_hi) {
            const uint block = uint(row_base + t - row_lo) / uint(PREFILL_BLOCK_ROWS);
            const uint word = (block / 32u == w_lo) ? word0 : word1;
            if (((word >> (block % 32u)) & 1u) == 0u)
                attn_v4_set(v, j, -ATTENTION_INF);
        }
    }
    return v;
}

void prefill_mask_selected_lv(inout flash_lane16 s, bool valid, uint64_t token, int first, int row_base, int row_lo, int row_hi) {
    const int t0 = first + int(16u * (SEISMIC_LANE / 16u));
    const int k_lo = max(t0, row_lo);
    const int k_hi = min(t0 + 16, row_hi);
    if (valid && k_lo < k_hi) {
        const uint b_lo = uint(row_base + k_lo - row_lo) / uint(PREFILL_BLOCK_ROWS);
        const uint b_hi = uint(row_base + (k_hi - 1) - row_lo) / uint(PREFILL_BLOCK_ROWS);
        const uint w_lo = b_lo / 32u;
        const uint w_hi = b_hi / 32u;
        const uint64_t row_words = PREFILL_SELECTION_BUFFER + token * uint64_t(PREFILL_SELECTION_WORDS) * 4ul;
        const uint word0 = w_lo < uint(PREFILL_SELECTION_WORDS)
            ? element_u32_at(row_words + uint64_t(w_lo) * 4ul)
            : 0u;
        const uint word1 = (w_hi != w_lo && w_hi < uint(PREFILL_SELECTION_WORDS))
            ? element_u32_at(row_words + uint64_t(w_hi) * 4ul)
            : 0u;
        s.v0 = prefill_mask_selected_v4(s.v0, t0 + 0, k_lo, k_hi, row_base, row_lo, w_lo, word0, word1);
        s.v1 = prefill_mask_selected_v4(s.v1, t0 + 4, k_lo, k_hi, row_base, row_lo, w_lo, word0, word1);
        s.v2 = prefill_mask_selected_v4(s.v2, t0 + 8, k_lo, k_hi, row_base, row_lo, w_lo, word0, word1);
        s.v3 = prefill_mask_selected_v4(s.v3, t0 + 12, k_lo, k_hi, row_base, row_lo, w_lo, word0, word1);
    }
}

#define PREFILL_LIST_INLINE()                                                 \
    do {                                                                      \
        const uint64_t _pl_vis = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);         \
        const uint64_t _pl_fr = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);            \
        const uint64_t _pl_rows = SEISMIC_DIM_M;                              \
        const uint64_t _pl_sp = SEISMIC_DIM_R;                                \
        const uint _pl_tile = gl_WorkGroupID.x;                               \
        const uint _pl_thread = SEISMIC_THREAD;                               \
        const uint _pl_threads = gl_WorkGroupSize.x;                          \
        const uint64_t _pl_tfirst = uint64_t(_pl_tile) * PREFILL_QT;          \
        if (_pl_thread < PREFILL_QT && _pl_tfirst + _pl_thread < _pl_rows) {  \
            const uint64_t _pl_row = _pl_tfirst + _pl_thread;                 \
            int _pl_base = 0;                                                 \
            for (uint64_t _pl_idx = 0ul; _pl_idx <= _pl_sp; ++_pl_idx) {      \
                int _pl_lo, _pl_hi;                                           \
                attention_span(_pl_vis, _pl_fr, _pl_row, _pl_sp, _pl_idx, _pl_lo, _pl_hi); \
                prefill_coherent_i32(PREFILL_BASES_BUFFER + (_pl_row * (_pl_sp + 1ul) + _pl_idx) * 4ul).v = _pl_base; \
                _pl_base += max(_pl_hi - _pl_lo, 0);                          \
            }                                                                 \
        }                                                                     \
        memoryBarrier(gl_ScopeWorkgroup, gl_StorageSemanticsBuffer,           \
            gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible); \
        barrier();                                                            \
        uint _pl_total;                                                       \
        PREFILL_TOTAL_TILES_INLINE(_pl_vis, _pl_fr, _pl_tfirst, _pl_rows, _pl_sp, _pl_total); \
        uint _pl_listed = 0u;                                                 \
        for (uint _pl_fc = 0u; _pl_fc < _pl_total; _pl_fc += _pl_threads) {   \
            const uint _pl_cand = _pl_fc + _pl_thread;                        \
            bool _pl_read = false;                                            \
            int _pl_espan = 0, _pl_efirst = 0;                                \
            if (_pl_cand < _pl_total) {                                       \
                uint _pl_before = 0u;                                         \
                ivec4 _pl_iv = ivec4(0);                                      \
                for (uint64_t _pl_idx = 0ul; _pl_idx <= _pl_sp; ++_pl_idx) {  \
                    _pl_iv = prefill_interval(_pl_vis, _pl_fr, _pl_tfirst, _pl_rows, _pl_sp, _pl_idx); \
                    const uint _pl_n = prefill_span_tiles(_pl_iv);            \
                    if (_pl_cand < _pl_before + _pl_n) {                      \
                        _pl_espan = int(_pl_idx);                             \
                        _pl_efirst = _pl_iv.x + int((_pl_cand - _pl_before) * PREFILL_KEYS); \
                        break;                                                \
                    }                                                         \
                    _pl_before += _pl_n;                                      \
                }                                                             \
                const int _pl_end = min(_pl_efirst + int(PREFILL_KEYS), _pl_iv.y); \
                for (uint _pl_i = 0u; _pl_i < PREFILL_QT && !_pl_read; ++_pl_i) { \
                    const uint64_t _pl_row = _pl_tfirst + _pl_i;              \
                    if (_pl_row >= _pl_rows)                                  \
                        break;                                                \
                    const int _pl_base = prefill_coherent_i32(                \
                        PREFILL_BASES_BUFFER + (_pl_row * (_pl_sp + 1ul) + uint64_t(_pl_espan)) * 4ul).v; \
                    int _pl_lo = 0, _pl_hi = 0;                               \
                    attention_span(_pl_vis, _pl_fr, _pl_row, _pl_sp, uint64_t(_pl_espan), _pl_lo, _pl_hi); \
                    _pl_read = prefill_reads_any(_pl_row, _pl_base, max(_pl_efirst, _pl_lo), min(_pl_end, _pl_hi), _pl_lo); \
                }                                                             \
            }                                                                 \
            uint _pl_added, _pl_ex;                                           \
            REDUCE_GROUP_EXCLUSIVE_ADD_INLINE(_pl_read ? 1u : 0u, 0u, _pl_added, _pl_ex); \
            const uint _pl_off = _pl_listed + _pl_ex;                         \
            if (_pl_read && _pl_off < PREFILL_LIST_CAPACITY) {                \
                const uint64_t _pl_slot = PREFILL_LISTS_BUFFER + ((uint64_t(_pl_tile) * PREFILL_LIST_CAPACITY + _pl_off) * 2ul) * 4ul; \
                element_i32_put(_pl_slot, _pl_espan);                         \
                element_i32_put(_pl_slot + 4ul, _pl_efirst);                  \
            }                                                                 \
            _pl_listed += _pl_added;                                          \
        }                                                                     \
        if (_pl_thread == 0u)                                                 \
            element_u32_put(PREFILL_LISTED_BUFFER + uint64_t(_pl_tile) * 4ul, min(_pl_listed, PREFILL_LIST_CAPACITY)); \
    } while (false)
#endif

// Adds the block's scores of columns [column, column + w) of the staged K
// tile: from L1's scratch rows (`scratch_rows`) or the workgroup's query tile
// (`tile_half`).
void prefill_scores_add(uint64_t scratch_rows, uint tile_half, uint column, const uint w, inout flash_scores_state scores) {
#if PREFILL_PREPARED
    flash_scores_add(scratch_rows + uint64_t(column) * 2ul, uint64_t(ATTENTION_W), w, 0u, scores);
#else
    flash_scores_add_shared(tile_half + column, ATTENTION_W + 8u, w, 0u, scores);
#endif
}

// Where a key tile's rows come from: history, the batch's fresh rows, or (a
// decode row's) picks or key sequence positions.
#define PREFILL_FROM_HISTORY 0u
#define PREFILL_FROM_FRESH 1u
#define PREFILL_FROM_PICKS 2u
#define PREFILL_FROM_POSITIONS 3u

#ifdef PREFILL_DECODE
#define PREFILL_STAGE_FROM_INLINE(H, SP, IS_KEY, SOURCE, FIRST, END, ROW, KV_HEAD, COLUMN, W_ARG) \
    do {                                                                      \
        const uint _psf_src = (SOURCE);                                       \
        if (_psf_src == PREFILL_FROM_PICKS) {                                 \
            prefill_stage_picks((ROW), uint((FIRST)), (KV_HEAD), (COLUMN), (W_ARG)); \
        } else if (_psf_src == PREFILL_FROM_POSITIONS) {                      \
            PREFILL_STAGE_POSITIONS_INLINE((H), (SP), (IS_KEY), (FIRST), (END), (ROW), (KV_HEAD), (COLUMN), (W_ARG)); \
        } else {                                                              \
            PREFILL_STAGE_INLINE((H), (SP), (IS_KEY), _psf_src == PREFILL_FROM_HISTORY, (FIRST), (END), (KV_HEAD), (COLUMN), (W_ARG)); \
        }                                                                     \
    } while (false)

vec4 prefill_mask_picks_v4(vec4 v, uint64_t pick_row, uint64_t token, int first, uint base_j) {
    for (uint k = 0u; k < 4u; ++k)
        if (token != pick_row || prefill_pick(pick_row, uint(first) + base_j + k) < 0)
            attn_v4_set(v, k, -ATTENTION_INF);
    return v;
}

void prefill_mask_picks_lv(inout flash_lane16 s, uint64_t pick_row, uint64_t token, int first) {
    const uint h = 16u * (SEISMIC_LANE / 16u);
    s.v0 = prefill_mask_picks_v4(s.v0, pick_row, token, first, h + 0u);
    s.v1 = prefill_mask_picks_v4(s.v1, pick_row, token, first, h + 4u);
    s.v2 = prefill_mask_picks_v4(s.v2, pick_row, token, first, h + 8u);
    s.v3 = prefill_mask_picks_v4(s.v3, pick_row, token, first, h + 12u);
}

#define PREFILL_ABSORB_MASK_PICKS(SOURCE, S_LV, PICK_ROW, TOKEN, FIRST)      \
    if ((SOURCE) == PREFILL_FROM_PICKS)                                      \
        prefill_mask_picks_lv((S_LV), (PICK_ROW), (TOKEN), (FIRST));
#else
#define PREFILL_STAGE_FROM_INLINE(H, SP, IS_KEY, SOURCE, FIRST, END, ROW, KV_HEAD, COLUMN, W_ARG) \
    PREFILL_STAGE_INLINE((H), (SP), (IS_KEY), (SOURCE) == PREFILL_FROM_HISTORY, (FIRST), (END), (KV_HEAD), (COLUMN), (W_ARG))
#define PREFILL_ABSORB_MASK_PICKS(SOURCE, S_LV, PICK_ROW, TOKEN, FIRST)
#endif

#define PREFILL_ABSORB_INLINE(H, SP, SOURCE, FIRST, END, INSIDE, ROW_LO, ROW_HI, PICK_ROW, TOKEN, KV_HEAD, CHUNK, COL0, WIDTH, COMPUTES, BLOCK_Q, SHARED_Q, SCRATCH, ROW_SCALE, SOFTMAX, O) \
    do {                                                                      \
        const attention_history _pab_h = (H);                                 \
        const prefill_scratch _pab_sp = (SP);                                 \
        const uint _pab_src = (SOURCE);                                       \
        const int _pab_first = (FIRST);                                       \
        const int _pab_end = (END);                                           \
        const uint64_t _pab_prow = (PICK_ROW);                                \
        const uint _pab_kv = (KV_HEAD);                                       \
        const uint _pab_chunk = (CHUNK);                                      \
        const uint _pab_width = (WIDTH);                                      \
        const bool _pab_comp = (COMPUTES);                                    \
        const uint _pab_sc = (SCRATCH);                                       \
        flash_scores_state _pab_scores;                                       \
        flash_scores_clear(_pab_scores);                                      \
        for (uint _pab_col = 0u; _pab_col < ATTENTION_W; _pab_col += _pab_chunk) { \
            barrier();                                                        \
            PREFILL_STAGE_FROM_INLINE(_pab_h, _pab_sp, true, _pab_src, _pab_first, _pab_end, _pab_prow, _pab_kv, _pab_col, _pab_chunk); \
            barrier();                                                        \
            if (_pab_comp)                                                    \
                prefill_scores_add((BLOCK_Q), (SHARED_Q), _pab_col, _pab_chunk, _pab_scores); \
        }                                                                     \
        FLASH_SCORES_PUBLISH_INLINE(_pab_scores, _pab_sc);                    \
        flash_lane16 _pab_s = prefill_lane_scores_lv(_pab_sc, (ROW_SCALE), _pab_first, (INSIDE), (ROW_LO), (ROW_HI)); \
        PREFILL_ABSORB_MASK_PICKS(_pab_src, _pab_s, _pab_prow, (TOKEN), _pab_first) \
        float _pab_alpha;                                                     \
        FLASH_ONLINE_INLINE((SOFTMAX), _pab_s, _pab_alpha);                   \
        uint _pab_phalf;                                                      \
        FLASH_PUBLISH_PROBABILITIES_INLINE(_pab_sc, _pab_s, _pab_phalf);      \
        FLASH_RESCALE_INLINE(_pab_sc, _pab_alpha, ATTENTION_W, PREFILL_WINDOW, (O)); \
        barrier();                                                            \
        PREFILL_STAGE_FROM_INLINE(_pab_h, _pab_sp, false, _pab_src, _pab_first, _pab_end, _pab_prow, _pab_kv, (COL0), _pab_width); \
        barrier();                                                            \
        if (_pab_comp)                                                        \
            flash_accumulate(_pab_phalf, 0u, _pab_width, _pab_width, 0u, (O)); \
    } while (false)

#if !PREFILL_PREPARED
#define PREFILL_ATTEND_UNPREPARED_SETUP(H, W_V, KV_V, G_V, ROWS_V, TILE_FIRST, KV_HEAD, PART_V, CHUNK_V, QUERIES_OUT, QFACTORS_OUT) \
    const uint QUERIES_OUT = FLASH_KEYS * flash_pitch(CHUNK_V) + 2u * SEISMIC_SUBGROUPS * FLASH_SCRATCH_FLOATS; \
    const uint QFACTORS_OUT = (QUERIES_OUT + PREFILL_ROWS * (W_V + 8u)) / 2u; \
    do {                                                                      \
        bool _pau_held;                                                       \
        for (uint _pau_i = SEISMIC_SUBGROUP; seismic_steer(_pau_held, _pau_i < PREFILL_ROWS); _pau_i += SEISMIC_SUBGROUPS) { \
            const uint64_t _pau_tok = (TILE_FIRST) + _pau_i / (G_V);          \
            attn_lv _pau_x = attn_lv_zero();                                  \
            bool _pau_real;                                                   \
            if (seismic_steer(_pau_real, _pau_held && _pau_i < PREFILL_QT * (G_V) && _pau_tok < (ROWS_V))) { \
                const uint64_t _pau_src = _pau_real ? _pau_tok : (TILE_FIRST); \
                ATTN_PREPARE_INLINE(ATTENTION_QUERY_BUFFER                    \
                    + ((_pau_src * (KV_V) * (G_V) + (KV_HEAD) * (G_V) + (_pau_real ? _pau_i % (G_V) : 0u)) * ATTENTION_QUERY_STRIDE) \
                    * uint64_t(ELEMENT_BYTES(ACTIVATION_A)), ATTENTION_QUERY_NORM, \
                    SEISMIC_PTR(SEISMIC_BUFFER_QUERY_NORM), SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + _pau_src * 16ul, \
                    SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS), SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES), \
                    ATTENTION_AMPLITUDE_BUFFER, element_word_f32(SEISMIC_PARAM_EPSILON), SEISMIC_LANE, rounding_none(), _pau_x); \
                attn_lv_round_a(_pau_x);                                      \
                if (!_pau_real)                                               \
                    _pau_x = attn_lv_zero();                                  \
            }                                                                 \
            int _pau_exp;                                                     \
            PREFILL_QUERY_EXPONENT_INLINE(_pau_x, _pau_exp);                  \
            attn_lv_scale(_pau_x, staging_pow2(-_pau_exp));                   \
            PREFILL_PUT_ROW_LV_INLINE(QUERIES_OUT, (W_V) + 8u, _pau_i, 0u, (W_V), SEISMIC_LANE, _pau_x, _pau_held); \
            if (_pau_held && SEISMIC_LANE == 0u)                              \
                ATTENTION_SH_F32_STORE(QFACTORS_OUT + _pau_i, staging_pow2(_pau_exp)); \
        }                                                                     \
        if (ATTENTION_FRESH) {                                                \
            if ((PART_V) == 0u) {                                             \
                bool _pau_app;                                                \
                for (uint64_t _pau_tok = (TILE_FIRST) + SEISMIC_SUBGROUP;     \
                     seismic_steer(_pau_app, _pau_tok < min((TILE_FIRST) + PREFILL_QT, (ROWS_V))); _pau_tok += SEISMIC_SUBGROUPS) { \
                    const int _pau_dest = _pau_app ? element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS) + _pau_tok * 4ul) : -1; \
                    HISTORY_APPEND_FRESH_INLINE((H), _pau_tok, (TILE_FIRST), (KV_HEAD), _pau_dest); \
                }                                                             \
            }                                                                 \
        }                                                                     \
        barrier();                                                            \
    } while (false);
#else
#define PREFILL_ATTEND_UNPREPARED_SETUP(H, W_V, KV_V, G_V, ROWS_V, TILE_FIRST, KV_HEAD, PART_V, CHUNK_V, QUERIES_OUT, QFACTORS_OUT) \
    const uint QUERIES_OUT = 0u; const uint QFACTORS_OUT = 0u;
#endif

#if PREFILL_PREPARED
#define PREFILL_ATTEND_BLOCK_Q_SETUP(SP, KV_HEAD, PADDED, TILE_FIRST, G_V, W_V, BLOCK_ROW, LANE_ROW, VALID, QUERIES_V, QFACTORS_V, BQ_OUT, SQ_OUT, FAC_OUT) \
    const uint64_t BQ_OUT = (SP).queries + ((uint64_t(KV_HEAD) * (PADDED) + (TILE_FIRST)) * (G_V) + (BLOCK_ROW)) * (W_V) * 2ul; \
    const uint SQ_OUT = 0u; \
    const float FAC_OUT = (VALID) ? element_f32_at((SP).query_factors + ((uint64_t(KV_HEAD) * (PADDED) + (TILE_FIRST)) * (G_V) + (LANE_ROW)) * 4ul) : 1.0;
#else
#define PREFILL_ATTEND_BLOCK_Q_SETUP(SP, KV_HEAD, PADDED, TILE_FIRST, G_V, W_V, BLOCK_ROW, LANE_ROW, VALID, QUERIES_V, QFACTORS_V, BQ_OUT, SQ_OUT, FAC_OUT) \
    const uint64_t BQ_OUT = 0ul; \
    const uint SQ_OUT = (QUERIES_V) + (BLOCK_ROW) * ((W_V) + 8u); \
    const float FAC_OUT = (VALID) ? ATTENTION_SH_F32_LOAD((QFACTORS_V) + (LANE_ROW)) : 1.0;
#endif

#if SEISMIC_HAS_MATRIX
#ifdef PREFILL_DECODE
#define PREFILL_ATTEND_EPILOGUE(W_V, KV_V, G_V, HEADS_V, ROWS_V, TILE_FIRST, KV_HEAD, PART_V, USED_V, BLOCK_ROW, COL0, WIDTH_V, SCRATCH_V, QUERY_V, GATED_V, PARTIALS_V, STATS_V, IS_FIRST_R, IS_LAST_R, PREV_MAX, PREV_DEN, MAX_V, DEN_V, O_V) \
    do {                                                                      \
        [[unroll]] for (uint _pae_q = 0u; _pae_q < PREFILL_WINDOW / 2u; ++_pae_q) { \
            if (_pae_q >= flash_window((W_V), PREFILL_WINDOW) / 2u)           \
                break;                                                        \
            float _pae_val;                                                   \
            FLASH_OUTPUT_VALUE_INLINE((O_V), (SCRATCH_V), _pae_q, _pae_val);  \
            const uint _pae_r = (BLOCK_ROW) + flash_output_row(_pae_q);       \
            const uint _pae_col = flash_output_column((W_V), PREFILL_WINDOW, (COL0), _pae_q); \
            const uint64_t _pae_tok = (TILE_FIRST) + _pae_r / (G_V);          \
            const uint64_t _pae_head = (KV_HEAD) * (G_V) + _pae_r % (G_V);    \
            const float _pae_rmax = seismic_shuffle((MAX_V), _pae_r % 16u);   \
            const float _pae_rden = seismic_shuffle((DEN_V), _pae_r % 16u);   \
            if (_pae_r < PREFILL_QT * (G_V) && _pae_tok < (ROWS_V)) {         \
                const uint64_t _pae_slot = (_pae_tok * (HEADS_V) + _pae_head) * PREFILL_PARTS + (PART_V); \
                element_f32_put((PARTIALS_V) + (_pae_slot * (W_V) + _pae_col) * 4ul, _pae_val); \
                if (_pae_col == 0u) {                                         \
                    element_f32_put((STATS_V) + _pae_slot * 8ul, _pae_rmax);  \
                    element_f32_put((STATS_V) + _pae_slot * 8ul + 4ul, _pae_rden); \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } while (false)
#else
#define PREFILL_ATTEND_EPILOGUE(W_V, KV_V, G_V, HEADS_V, ROWS_V, TILE_FIRST, KV_HEAD, PART_V, USED_V, BLOCK_ROW, COL0, WIDTH_V, SCRATCH_V, QUERY_V, GATED_V, PARTIALS_V, STATS_V, IS_FIRST_R, IS_LAST_R, PREV_MAX, PREV_DEN, MAX_V, DEN_V, O_V) \
    do {                                                                      \
        [[unroll]] for (uint _pae_q = 0u; _pae_q < PREFILL_WINDOW / 2u; ++_pae_q) { \
            if (_pae_q >= flash_window((W_V), PREFILL_WINDOW) / 2u)           \
                break;                                                        \
            float _pae_val;                                                   \
            FLASH_OUTPUT_VALUE_INLINE((O_V), (SCRATCH_V), _pae_q, _pae_val);  \
            const uint _pae_r = (BLOCK_ROW) + flash_output_row(_pae_q);       \
            const uint _pae_col = flash_output_column((W_V), PREFILL_WINDOW, (COL0), _pae_q); \
            const uint64_t _pae_tok = (TILE_FIRST) + _pae_r / (G_V);          \
            const uint64_t _pae_head = (KV_HEAD) * (G_V) + _pae_r % (G_V);    \
            const float _pae_rmax = seismic_shuffle((MAX_V), _pae_r % 16u);   \
            const float _pae_rden = seismic_shuffle((DEN_V), _pae_r % 16u);   \
            const float _pae_pmax = (IS_FIRST_R) ? -ATTENTION_INF : seismic_shuffle((PREV_MAX), _pae_r % 16u); \
            const float _pae_pden = (IS_FIRST_R) ? 0.0 : seismic_shuffle((PREV_DEN), _pae_r % 16u); \
            if (_pae_r < PREFILL_QT * (G_V) && _pae_tok < (ROWS_V)) {         \
                const uint64_t _pae_slot = (uint64_t(PART_V) * (ROWS_V) + _pae_tok) * (HEADS_V) + _pae_head; \
                float _pae_ov = _pae_val;                                     \
                float _pae_om = _pae_rmax;                                    \
                float _pae_od = _pae_rden;                                    \
                if (!(IS_FIRST_R)) {                                          \
                    const float _pae_pv = element_f32_at((PARTIALS_V) + (_pae_slot * (W_V) + _pae_col) * 4ul); \
                    _pae_om = max(_pae_pmax, _pae_rmax);                      \
                    const bool _pae_seen = _pae_om > -ATTENTION_INF;          \
                    const float _pae_a = _pae_seen ? exp2(_pae_pmax - _pae_om) : 0.0; \
                    const float _pae_b = _pae_seen ? exp2(_pae_rmax - _pae_om) : 0.0; \
                    _pae_od = seismic_fma_rn(_pae_pden, _pae_a, _pae_rden * _pae_b); \
                    _pae_ov = seismic_fma_rn(_pae_pv, _pae_a, _pae_val * _pae_b); \
                }                                                             \
                if (!(IS_LAST_R) || (USED_V) > 1u || PREFILL_PICKS) {         \
                    element_f32_put((PARTIALS_V) + (_pae_slot * (W_V) + _pae_col) * 4ul, _pae_ov); \
                    if (_pae_col == 0u) {                                     \
                        element_f32_put((STATS_V) + _pae_slot * 8ul, _pae_om); \
                        element_f32_put((STATS_V) + _pae_slot * 8ul + 4ul, _pae_od); \
                    }                                                         \
                } else {                                                      \
                    attention_store_gated((QUERY_V), ATTENTION_GATE_BUFFER, (GATED_V), _pae_tok, _pae_head, _pae_col, \
                        attention_attended(_pae_ov, _pae_om, _pae_od, _pae_head)); \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } while (false)
#endif
#else
#ifdef PREFILL_DECODE
void prefill_attend_epilogue_decode_nm(uint W, uint G, uint64_t heads, uint64_t rows, uint64_t tile_first,
    uint kv_head, uint part, uint block_row, uint column0, uint width, uint64_t partials, uint64_t statistics,
    vec4 row_max, vec4 row_den, flash_output o) {
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, cq = lane / 4u;
    const uint groups = width / 16u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = block_row + rq + 4u * i;
        const uint64_t out_token = tile_first + r / G;
        if (r < PREFILL_QT * G && out_token < rows) {
            const uint64_t out_head = uint64_t(kv_head * G + r % G);
            const uint64_t slot = (out_token * heads + out_head) * PREFILL_PARTS + part;
            if (column0 == 0u && cq == 0u) {
                element_f32_put(statistics + slot * 8ul, attn_v4_get(row_max, i));
                element_f32_put(statistics + slot * 8ul + 4ul, attn_v4_get(row_den, i));
            }
            const uint64_t partial_row = partials + (slot * W + column0 + 2u * cq) * 4ul;
            for (uint g = 0u; g < groups; ++g) {
                const vec2 pair = flash_output_pair(o, g, i);
                element_f32_put(partial_row + uint64_t(16u * g) * 4ul, pair.x);
                element_f32_put(partial_row + uint64_t(16u * g + 1u) * 4ul, pair.y);
            }
        }
    }
}
#define PREFILL_ATTEND_EPILOGUE(W_V, KV_V, G_V, HEADS_V, ROWS_V, TILE_FIRST, KV_HEAD, PART_V, USED_V, BLOCK_ROW, COL0, WIDTH_V, SCRATCH_V, QUERY_V, GATED_V, PARTIALS_V, STATS_V, IS_FIRST_R, IS_LAST_R, PREV_MAX, PREV_DEN, MAX_V, DEN_V, O_V) \
    do {                                                                      \
        const uint _pae_rq = SEISMIC_LANE % 4u;                               \
        const vec4 _pae_rmax = vec4(                                          \
            seismic_shuffle((MAX_V), _pae_rq + 0u), seismic_shuffle((MAX_V), _pae_rq + 4u), \
            seismic_shuffle((MAX_V), _pae_rq + 8u), seismic_shuffle((MAX_V), _pae_rq + 12u)); \
        const vec4 _pae_rden = vec4(                                          \
            seismic_shuffle((DEN_V), _pae_rq + 0u), seismic_shuffle((DEN_V), _pae_rq + 4u), \
            seismic_shuffle((DEN_V), _pae_rq + 8u), seismic_shuffle((DEN_V), _pae_rq + 12u)); \
        prefill_attend_epilogue_decode_nm((W_V), (G_V), (HEADS_V), (ROWS_V), (TILE_FIRST), (KV_HEAD), (PART_V), \
            (BLOCK_ROW), (COL0), (WIDTH_V), (PARTIALS_V), (STATS_V), _pae_rmax, _pae_rden, (O_V)); \
    } while (false)
#else
void prefill_attend_epilogue_prefill_nm(uint W, uint G, uint64_t heads, uint64_t rows, uint64_t tile_first,
    uint kv_head, uint part, uint used, uint block_row, uint column0, uint width, uint64_t query, Out gated,
    uint64_t partials, uint64_t statistics, bool is_first_round, bool is_last_round,
    vec4 row_prev_max, vec4 row_prev_den, vec4 row_max, vec4 row_den, flash_output o) {
    const uint lane = SEISMIC_LANE;
    const uint rq = lane % 4u, cq = lane / 4u;
    const uint groups = width / 16u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint r = block_row + rq + 4u * i;
        const uint64_t out_token = tile_first + r / G;
        if (r < PREFILL_QT * G && out_token < rows) {
            const uint64_t out_head = uint64_t(kv_head * G + r % G);
            const uint64_t slot = (uint64_t(part) * rows + out_token) * heads + out_head;
            const float rm = attn_v4_get(row_max, i);
            const float rd = attn_v4_get(row_den, i);
            float out_max = rm;
            float out_den = rd;
            float a = 0.0;
            float b = 1.0;
            if (!is_first_round) {
                const float rpm = attn_v4_get(row_prev_max, i);
                const float rpd = attn_v4_get(row_prev_den, i);
                out_max = max(rpm, rm);
                const bool seen = out_max > -ATTENTION_INF;
                a = seen ? exp2(rpm - out_max) : 0.0;
                b = seen ? exp2(rm - out_max) : 0.0;
                out_den = seismic_fma_rn(rpd, a, rd * b);
            }
            const uint64_t partial_row = partials + (slot * W + column0 + 2u * cq) * 4ul;
            if (!is_last_round || used > 1u || PREFILL_PICKS) {
                if (column0 == 0u && cq == 0u) {
                    element_f32_put(statistics + slot * 8ul, out_max);
                    element_f32_put(statistics + slot * 8ul + 4ul, out_den);
                }
                for (uint g = 0u; g < groups; ++g) {
                    const vec2 pair = flash_output_pair(o, g, i);
                    const uint64_t p0 = partial_row + uint64_t(16u * g) * 4ul;
                    const float v0 = is_first_round ? pair.x : seismic_fma_rn(element_f32_at(p0), a, pair.x * b);
                    const float v1 = is_first_round ? pair.y : seismic_fma_rn(element_f32_at(p0 + 4ul), a, pair.y * b);
                    element_f32_put(p0, v0);
                    element_f32_put(p0 + 4ul, v1);
                }
            } else {
                const float inv = attention_inv_divisor(out_max, out_den, out_head);
                for (uint g = 0u; g < groups; ++g) {
                    const vec2 pair = flash_output_pair(o, g, i);
                    const uint col = column0 + 16u * g + 2u * cq;
                    const uint64_t p0 = partial_row + uint64_t(16u * g) * 4ul;
                    const float v0 = is_first_round ? pair.x : seismic_fma_rn(element_f32_at(p0), a, pair.x * b);
                    const float v1 = is_first_round ? pair.y : seismic_fma_rn(element_f32_at(p0 + 4ul), a, pair.y * b);
                    attention_store_gated(query, ATTENTION_GATE_BUFFER, gated, out_token, out_head, col, v0 * inv);
                    attention_store_gated(query, ATTENTION_GATE_BUFFER, gated, out_token, out_head, col + 1u, v1 * inv);
                }
            }
        }
    }
}
#define PREFILL_ATTEND_EPILOGUE(W_V, KV_V, G_V, HEADS_V, ROWS_V, TILE_FIRST, KV_HEAD, PART_V, USED_V, BLOCK_ROW, COL0, WIDTH_V, SCRATCH_V, QUERY_V, GATED_V, PARTIALS_V, STATS_V, IS_FIRST_R, IS_LAST_R, PREV_MAX, PREV_DEN, MAX_V, DEN_V, O_V) \
    do {                                                                      \
        const uint _pae_rq = SEISMIC_LANE % 4u;                               \
        const vec4 _pae_rmax = vec4(                                          \
            seismic_shuffle((MAX_V), _pae_rq + 0u), seismic_shuffle((MAX_V), _pae_rq + 4u), \
            seismic_shuffle((MAX_V), _pae_rq + 8u), seismic_shuffle((MAX_V), _pae_rq + 12u)); \
        const vec4 _pae_rden = vec4(                                          \
            seismic_shuffle((DEN_V), _pae_rq + 0u), seismic_shuffle((DEN_V), _pae_rq + 4u), \
            seismic_shuffle((DEN_V), _pae_rq + 8u), seismic_shuffle((DEN_V), _pae_rq + 12u)); \
        const vec4 _pae_rpmax = (IS_FIRST_R) ? vec4(-ATTENTION_INF) : vec4(   \
            seismic_shuffle((PREV_MAX), _pae_rq + 0u), seismic_shuffle((PREV_MAX), _pae_rq + 4u), \
            seismic_shuffle((PREV_MAX), _pae_rq + 8u), seismic_shuffle((PREV_MAX), _pae_rq + 12u)); \
        const vec4 _pae_rpden = (IS_FIRST_R) ? vec4(0.0) : vec4(              \
            seismic_shuffle((PREV_DEN), _pae_rq + 0u), seismic_shuffle((PREV_DEN), _pae_rq + 4u), \
            seismic_shuffle((PREV_DEN), _pae_rq + 8u), seismic_shuffle((PREV_DEN), _pae_rq + 12u)); \
        prefill_attend_epilogue_prefill_nm((W_V), (G_V), (HEADS_V), (ROWS_V), (TILE_FIRST), (KV_HEAD), (PART_V), \
            (USED_V), (BLOCK_ROW), (COL0), (WIDTH_V), (QUERY_V), (GATED_V), (PARTIALS_V), (STATS_V), \
            (IS_FIRST_R), (IS_LAST_R), _pae_rpmax, _pae_rpden, _pae_rmax, _pae_rden, (O_V)); \
    } while (false)
#endif
#endif

#ifdef PREFILL_DECODE
#define PREFILL_ATTEND_INLINE(H, SCRATCH_PLANES)                              \
    do {                                                                      \
        const attention_history _pa_h = (H);                                  \
        const prefill_scratch _pa_sp = (SCRATCH_PLANES);                      \
        const uint _pa_W = ATTENTION_W, _pa_KV = ATTENTION_KV, _pa_G = ATTENTION_G; \
        const uint64_t _pa_vis = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);         \
        const uint64_t _pa_fr = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);            \
        const uint64_t _pa_rows = SEISMIC_DIM_M;                              \
        const uint64_t _pa_spans = SEISMIC_DIM_R;                             \
        const uint64_t _pa_padded = prefill_padded(_pa_rows);                 \
        const float _pa_scale = element_word_f32(SEISMIC_PARAM_SCALE) * ATTENTION_LOG2E; \
        const uint _pa_lane = SEISMIC_LANE;                                   \
        const uint _pa_kv = gl_WorkGroupID.x;                                 \
        const uint _pa_part = gl_WorkGroupID.y;                               \
        const uint _pa_tile = gl_WorkGroupID.z;                               \
        const uint64_t _pa_tfirst = uint64_t(_pa_tile) * PREFILL_QT;          \
        const uint _pa_chunk = min(_pa_W, FLASH_MAX_W);                       \
        const uint _pa_width = flash_window(_pa_W, PREFILL_WINDOW);           \
        const uint _pa_scratch = (FLASH_KEYS * flash_pitch(_pa_chunk)) / 2u + SEISMIC_SUBGROUP * FLASH_SCRATCH_FLOATS; \
        PREFILL_ATTEND_UNPREPARED_SETUP(_pa_h, _pa_W, _pa_KV, _pa_G, _pa_rows, _pa_tfirst, _pa_kv, _pa_part, _pa_chunk, _pa_queries, _pa_qfactors) \
        const uint _pa_ptiles = PREFILL_PICKS ? (PREFILL_PICK_COUNT + PREFILL_KEYS - 1u) / PREFILL_KEYS : 0u; \
        prefill_qt_u32 _pa_totals = prefill_qt_u32_zero();                    \
        uint _pa_lead = 0u;                                                   \
        uint _pa_least = 0xffffffffu;                                         \
        uint _pa_reached = 0u;                                                \
        for (uint _pa_i = 0u; _pa_i < PREFILL_QT && _pa_tfirst + _pa_i < _pa_rows; ++_pa_i) { \
            uint _pa_ti;                                                      \
            ATTENTION_VISIBLE_TOTAL_INLINE(_pa_vis, _pa_fr, _pa_tfirst + _pa_i, _pa_spans, _pa_ti); \
            prefill_qt_u32_set(_pa_totals, _pa_i, _pa_ti);                    \
            if (_pa_ti > prefill_qt_u32_get(_pa_totals, _pa_lead))            \
                _pa_lead = _pa_i;                                             \
            _pa_least = min(_pa_least, _pa_ti);                               \
            const uint _pa_tcnt = prefill_tiles(_pa_ti) + _pa_ptiles;         \
            _pa_reached = max(_pa_reached, (_pa_tcnt + prefill_run(_pa_tcnt) - 1u) / prefill_run(_pa_tcnt)); \
        }                                                                     \
        if (_pa_part >= _pa_reached) {                                        \
            for (uint _pa_i = gl_LocalInvocationIndex; _pa_i < PREFILL_QT * _pa_G; _pa_i += gl_WorkGroupSize.x) { \
                const uint64_t _pa_tok = _pa_tfirst + _pa_i / _pa_G;          \
                if (_pa_tok >= _pa_rows)                                      \
                    continue;                                                 \
                const uint64_t _pa_slot = (_pa_tok * _pa_KV * _pa_G + _pa_kv * _pa_G + _pa_i % _pa_G) * PREFILL_PARTS + _pa_part; \
                element_f32_put(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS) + _pa_slot * 8ul, -ATTENTION_INF); \
                element_f32_put(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS) + _pa_slot * 8ul + 4ul, 0.0); \
            }                                                                 \
            return;                                                           \
        }                                                                     \
        bool _pa_prefixed = true;                                             \
        const uint _pa_lrun = prefill_run(prefill_tiles(prefill_qt_u32_get(_pa_totals, _pa_lead)) + _pa_ptiles); \
        for (uint _pa_i = 0u; _pa_i < PREFILL_QT && _pa_tfirst + _pa_i < _pa_rows && _pa_prefixed; ++_pa_i) \
            if (_pa_i != _pa_lead)                                            \
                _pa_prefixed = prefill_run(prefill_tiles(prefill_qt_u32_get(_pa_totals, _pa_i)) + _pa_ptiles) == _pa_lrun \
                    && prefill_prefix(_pa_vis, _pa_fr, _pa_tfirst + _pa_i, _pa_tfirst + _pa_lead, _pa_spans); \
        const uint _pa_brow = 16u * SEISMIC_SUBGROUP;                         \
        const uint _pa_lrow = _pa_brow + _pa_lane % 16u;                      \
        const uint64_t _pa_token = _pa_tfirst + _pa_lrow / _pa_G;             \
        const bool _pa_valid = _pa_lrow < PREFILL_QT * _pa_G && _pa_token < _pa_rows; \
        const bool _pa_computes = _pa_brow < PREFILL_QT * _pa_G && _pa_tfirst + _pa_brow / _pa_G < _pa_rows; \
        PREFILL_ATTEND_BLOCK_Q_SETUP(_pa_sp, _pa_kv, _pa_padded, _pa_tfirst, _pa_G, _pa_W, _pa_brow, _pa_lrow, _pa_valid, _pa_queries, _pa_qfactors, _pa_bq, _pa_sq, _pa_fac) \
        const float _pa_rscale = _pa_scale * _pa_fac;                         \
        const uint64_t _pa_heads = uint64_t(_pa_KV * _pa_G);                  \
        const uint64_t _pa_partials = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS); \
        const uint64_t _pa_stats = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS); \
        flash_output _pa_o;                                                   \
        const uint _pa_windows = (_pa_W + PREFILL_WINDOW - 1u) / PREFILL_WINDOW; \
        for (uint _pa_pass = 0u; _pa_pass < _pa_windows; ++_pa_pass) {        \
            const uint _pa_col0 = _pa_pass * PREFILL_WINDOW;                  \
            flash_output_clear(_pa_W, PREFILL_WINDOW, _pa_o);                 \
            flash_softmax _pa_sm = flash_softmax_start();                     \
            const uint _pa_otot = _pa_valid ? prefill_qt_u32_get(_pa_totals, uint(_pa_token - _pa_tfirst)) : 0u; \
            for (uint _pa_walk = 0u; _pa_walk < (_pa_prefixed ? 1u : PREFILL_QT); ++_pa_walk) { \
                const uint _pa_wi = _pa_prefixed ? _pa_lead : _pa_walk;       \
                const uint64_t _pa_walked = _pa_tfirst + _pa_wi;              \
                if (_pa_walked >= _pa_rows)                                   \
                    break;                                                    \
                const uint _pa_wtot = prefill_qt_u32_get(_pa_totals, _pa_wi); \
                const int _pa_rhi = _pa_prefixed || _pa_token == _pa_walked ? int(_pa_otot) : 0; \
                const uint _pa_run = prefill_run(prefill_tiles(_pa_wtot) + _pa_ptiles); \
                for (uint _pa_t = _pa_part * _pa_run; _pa_t < min(_pa_part * _pa_run + _pa_run, prefill_tiles(_pa_wtot)); ++_pa_t) \
                    PREFILL_ABSORB_INLINE(_pa_h, _pa_sp, PREFILL_FROM_POSITIONS, int(_pa_t * PREFILL_KEYS), int(_pa_wtot), \
                        _pa_prefixed && (_pa_t + 1u) * PREFILL_KEYS <= _pa_least, 0, _pa_rhi, _pa_walked, _pa_token, _pa_kv, \
                        _pa_chunk, _pa_col0, _pa_width, _pa_computes, _pa_bq, _pa_sq, _pa_scratch, _pa_rscale, _pa_sm, _pa_o); \
            }                                                                 \
            for (uint _pa_i = 0u; PREFILL_PICKS && _pa_i < PREFILL_QT && _pa_tfirst + _pa_i < _pa_rows; ++_pa_i) { \
                const uint64_t _pa_prow = _pa_tfirst + _pa_i;                 \
                const uint _pa_own = prefill_tiles(prefill_qt_u32_get(_pa_totals, _pa_i)); \
                const uint _pa_run = prefill_run(_pa_own + _pa_ptiles);       \
                for (uint _pa_k = max(_pa_part * _pa_run, _pa_own) - _pa_own; _pa_k < _pa_ptiles && _pa_own + _pa_k < _pa_part * _pa_run + _pa_run; ++_pa_k) \
                    PREFILL_ABSORB_INLINE(_pa_h, _pa_sp, PREFILL_FROM_PICKS, int(_pa_k * PREFILL_KEYS), 0, true, 0, 0, \
                        _pa_prow, _pa_token, _pa_kv, _pa_chunk, _pa_col0, _pa_width, _pa_computes, _pa_bq, _pa_sq, \
                        _pa_scratch, _pa_rscale, _pa_sm, _pa_o);              \
            }                                                                 \
            const float _pa_max = _pa_sm.maximum;                             \
            float _pa_den;                                                    \
            FLASH_DENOMINATOR_INLINE(_pa_sm, _pa_den);                        \
            barrier();                                                        \
            PREFILL_ATTEND_EPILOGUE(_pa_W, _pa_KV, _pa_G, _pa_heads, _pa_rows, _pa_tfirst, _pa_kv, _pa_part, 1u, \
                _pa_brow, _pa_col0, _pa_width, _pa_scratch, ATTENTION_QUERY_BUFFER, SEISMIC_RESULT_0_OUT, \
                _pa_partials, _pa_stats, true, true, -ATTENTION_INF, 0.0, _pa_max, _pa_den, _pa_o); \
        }                                                                     \
    } while (false)
#else
#define PREFILL_ATTEND_INLINE(H, SCRATCH_PLANES)                              \
    do {                                                                      \
        const attention_history _pa_h = (H);                                  \
        const prefill_scratch _pa_sp = (SCRATCH_PLANES);                      \
        const uint _pa_W = ATTENTION_W, _pa_KV = ATTENTION_KV, _pa_G = ATTENTION_G; \
        const uint64_t _pa_vis = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);         \
        const uint64_t _pa_fr = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);            \
        const uint64_t _pa_rows = SEISMIC_DIM_M;                              \
        const uint64_t _pa_spans = SEISMIC_DIM_R;                             \
        const uint64_t _pa_padded = prefill_padded(_pa_rows);                 \
        const float _pa_scale = element_word_f32(SEISMIC_PARAM_SCALE) * ATTENTION_LOG2E; \
        const uint _pa_lane = SEISMIC_LANE;                                   \
        const uint _pa_tile = gl_NumWorkGroups.x - 1u - gl_WorkGroupID.x;     \
        const uint _pa_kv = gl_WorkGroupID.y;                                 \
        const uint _pa_part = gl_WorkGroupID.z;                               \
        const uint _pa_parts = gl_NumWorkGroups.z;                            \
        const uint64_t _pa_tfirst = uint64_t(_pa_tile) * PREFILL_QT;          \
        const uint _pa_chunk = min(_pa_W, FLASH_MAX_W);                       \
        const uint _pa_width = flash_window(_pa_W, PREFILL_WINDOW);           \
        const uint _pa_scratch = (FLASH_KEYS * flash_pitch(_pa_chunk)) / 2u + SEISMIC_SUBGROUP * FLASH_SCRATCH_FLOATS; \
        PREFILL_ATTEND_UNPREPARED_SETUP(_pa_h, _pa_W, _pa_KV, _pa_G, _pa_rows, _pa_tfirst, _pa_kv, _pa_part, _pa_chunk, _pa_queries, _pa_qfactors) \
        uint _pa_ttiles;                                                      \
        PREFILL_TOTAL_TILES_INLINE(_pa_vis, _pa_fr, _pa_tfirst, _pa_rows, _pa_spans, _pa_ttiles); \
        if (PREFILL_SELECTED)                                                 \
            _pa_ttiles = element_u32_at(PREFILL_LISTED_BUFFER + uint64_t(_pa_tile) * 4ul); \
        const uint _pa_per = max(PREFILL_MIN_TILES, (_pa_ttiles + _pa_parts - 1u) / _pa_parts); \
        const uint _pa_used = max(1u, (_pa_ttiles + _pa_per - 1u) / _pa_per); \
        if (_pa_part >= _pa_used)                                             \
            return;                                                           \
        const uint _pa_tlo = _pa_part * _pa_per;                              \
        const uint _pa_thi = min(_pa_tlo + _pa_per, _pa_ttiles);              \
        const uint _pa_rtiles = prefill_round_tiles(_pa_parts);               \
        const uint _pa_trounds = prefill_total_rounds(_pa_parts, _pa_rtiles); \
        const uint _pa_round = _pa_trounds > 1u ? element_u32_at(_pa_sp.round) : 0u; \
        const uint64_t _pa_rlo64 = uint64_t(_pa_tlo) + uint64_t(_pa_round) * uint64_t(_pa_rtiles); \
        if (_pa_round > 0u && _pa_rlo64 >= uint64_t(_pa_thi))                 \
            return;                                                           \
        const uint _pa_rlo = uint(_pa_rlo64);                                 \
        const uint _pa_rhi = (_pa_round + 1u >= _pa_trounds)                  \
            ? _pa_thi                                                         \
            : uint(min(_pa_rlo64 + uint64_t(_pa_rtiles), uint64_t(_pa_thi))); \
        const bool _pa_first_r = (_pa_round == 0u);                           \
        const bool _pa_last_r = (_pa_rhi >= _pa_thi);                         \
        if (_pa_first_r && _pa_part == 0u && _pa_kv == 0u && SEISMIC_THREAD == 0u) \
            element_u32_put(_pa_sp.counts + uint64_t(_pa_tile) * 4ul, _pa_used); \
        uvec2 _pa_located = uvec2(0u);                                        \
        if (!PREFILL_SELECTED_PASS)                                           \
            PREFILL_LOCATE_TILE_INLINE(_pa_vis, _pa_fr, _pa_tfirst, _pa_rows, _pa_spans, _pa_rlo, _pa_located); \
        const uint _pa_brow = 16u * SEISMIC_SUBGROUP;                         \
        const uint _pa_lrow = _pa_brow + _pa_lane % 16u;                      \
        const uint64_t _pa_token = _pa_tfirst + _pa_lrow / _pa_G;             \
        const bool _pa_valid = _pa_lrow < PREFILL_QT * _pa_G && _pa_token < _pa_rows; \
        const bool _pa_computes = _pa_brow < PREFILL_QT * _pa_G && _pa_tfirst + _pa_brow / _pa_G < _pa_rows; \
        PREFILL_ATTEND_BLOCK_Q_SETUP(_pa_sp, _pa_kv, _pa_padded, _pa_tfirst, _pa_G, _pa_W, _pa_brow, _pa_lrow, _pa_valid, _pa_queries, _pa_qfactors, _pa_bq, _pa_sq, _pa_fac) \
        const float _pa_rscale = _pa_scale * _pa_fac;                         \
        const uint64_t _pa_heads = uint64_t(_pa_KV * _pa_G);                  \
        const uint64_t _pa_query = ATTENTION_QUERY_BUFFER;                    \
        const Out _pa_gated = SEISMIC_RESULT_0_OUT;                           \
        const uint64_t _pa_partials = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS); \
        const uint64_t _pa_stats = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS); \
        float _pa_pmax = -ATTENTION_INF;                                      \
        float _pa_pden = 0.0;                                                 \
        if (!_pa_first_r && _pa_valid) {                                      \
            const uint64_t _pa_pslot = (uint64_t(_pa_part) * _pa_rows + _pa_token) * _pa_heads + uint64_t(_pa_kv * _pa_G + _pa_lrow % _pa_G); \
            _pa_pmax = element_f32_at(_pa_stats + _pa_pslot * 8ul);           \
            _pa_pden = element_f32_at(_pa_stats + _pa_pslot * 8ul + 4ul);     \
        }                                                                     \
        flash_output _pa_o;                                                   \
        const uint _pa_windows = (_pa_W + PREFILL_WINDOW - 1u) / PREFILL_WINDOW; \
        for (uint _pa_pass = 0u; _pa_pass < _pa_windows; ++_pa_pass) {        \
            const uint _pa_col0 = _pa_pass * PREFILL_WINDOW;                  \
            flash_output_clear(_pa_W, PREFILL_WINDOW, _pa_o);                 \
            flash_softmax _pa_sm = flash_softmax_start();                     \
            uint64_t _pa_cidx = ~0ul;                                         \
            ivec4 _pa_iv = ivec4(0);                                          \
            int _pa_rlo_s = 0, _pa_rhi_s = 0, _pa_rbase = 0;                  \
            for (uint _pa_listed = _pa_rlo; PREFILL_SELECTED && _pa_listed < _pa_rhi; ++_pa_listed) { \
                const uint64_t _pa_slot = PREFILL_LISTS_BUFFER + ((uint64_t(_pa_tile) * PREFILL_LIST_CAPACITY + _pa_listed) * 2ul) * 4ul; \
                const uint64_t _pa_idx = uint64_t(element_i32_at(_pa_slot));  \
                const int _pa_first = element_i32_at(_pa_slot + 4ul);         \
                if (_pa_idx != _pa_cidx) {                                    \
                    _pa_cidx = _pa_idx;                                       \
                    _pa_iv = prefill_interval(_pa_vis, _pa_fr, _pa_tfirst, _pa_rows, _pa_spans, _pa_idx); \
                    if (_pa_valid) {                                          \
                        attention_span(_pa_vis, _pa_fr, _pa_token, _pa_spans, _pa_idx, _pa_rlo_s, _pa_rhi_s); \
                        _pa_rbase = element_i32_at(PREFILL_BASES_BUFFER + (_pa_token * (_pa_spans + 1ul) + _pa_idx) * 4ul); \
                    }                                                         \
                }                                                             \
                const bool _pa_hist = _pa_idx < _pa_spans;                    \
                flash_scores_state _pa_sc_st;                                 \
                flash_scores_clear(_pa_sc_st);                                \
                for (uint _pa_col = 0u; _pa_col < _pa_W; _pa_col += _pa_chunk) { \
                    barrier();                                                \
                    PREFILL_STAGE_INLINE(_pa_h, _pa_sp, true, _pa_hist, _pa_first, _pa_iv.y, _pa_kv, _pa_col, _pa_chunk); \
                    barrier();                                                \
                    if (_pa_computes)                                         \
                        prefill_scores_add(_pa_bq, _pa_sq, _pa_col, _pa_chunk, _pa_sc_st); \
                }                                                             \
                FLASH_SCORES_PUBLISH_INLINE(_pa_sc_st, _pa_scratch);          \
                flash_lane16 _pa_s = prefill_lane_scores_lv(_pa_scratch, _pa_rscale, _pa_first, false, _pa_rlo_s, _pa_rhi_s); \
                prefill_mask_selected_lv(_pa_s, _pa_valid, _pa_token, _pa_first, _pa_rbase, _pa_rlo_s, _pa_rhi_s); \
                float _pa_alpha;                                              \
                FLASH_ONLINE_INLINE(_pa_sm, _pa_s, _pa_alpha);                \
                uint _pa_phalf;                                               \
                FLASH_PUBLISH_PROBABILITIES_INLINE(_pa_scratch, _pa_s, _pa_phalf); \
                FLASH_RESCALE_INLINE(_pa_scratch, _pa_alpha, _pa_W, PREFILL_WINDOW, _pa_o); \
                barrier();                                                    \
                PREFILL_STAGE_INLINE(_pa_h, _pa_sp, false, _pa_hist, _pa_first, _pa_iv.y, _pa_kv, _pa_col0, _pa_width); \
                barrier();                                                    \
                if (_pa_computes)                                             \
                    flash_accumulate(_pa_phalf, 0u, _pa_width, _pa_width, 0u, _pa_o); \
            }                                                                 \
            uint _pa_tbefore = _pa_located.y;                                 \
            for (uint64_t _pa_idx = _pa_located.x;                            \
                 _pa_idx <= _pa_spans && _pa_tbefore < _pa_rhi && !PREFILL_SELECTED_PASS; ++_pa_idx) { \
                const ivec4 _pa_siv = prefill_interval(_pa_vis, _pa_fr, _pa_tfirst, _pa_rows, _pa_spans, _pa_idx); \
                const uint _pa_stiles = prefill_span_tiles(_pa_siv);          \
                const uint _pa_sfirst = _pa_tbefore;                          \
                _pa_tbefore += _pa_stiles;                                    \
                if (_pa_stiles == 0u || _pa_sfirst + _pa_stiles <= _pa_rlo || _pa_sfirst >= _pa_rhi) \
                    continue;                                                 \
                const uint _pa_olo = max(_pa_rlo, _pa_sfirst) - _pa_sfirst;   \
                const uint _pa_ohi = min(_pa_rhi, _pa_sfirst + _pa_stiles) - _pa_sfirst; \
                const bool _pa_hist = _pa_idx < _pa_spans;                    \
                int _pa_lo = 0, _pa_hi = 0;                                   \
                if (_pa_valid)                                                \
                    attention_span(_pa_vis, _pa_fr, _pa_token, _pa_spans, _pa_idx, _pa_lo, _pa_hi); \
                for (uint _pa_own = _pa_olo; _pa_own < _pa_ohi; ++_pa_own) {  \
                    const int _pa_first = _pa_siv.x + int(_pa_own * PREFILL_KEYS); \
                    const bool _pa_inside = _pa_first >= _pa_siv.z && _pa_first + int(PREFILL_KEYS) <= _pa_siv.w; \
                    PREFILL_ABSORB_INLINE(_pa_h, _pa_sp, _pa_hist ? PREFILL_FROM_HISTORY : PREFILL_FROM_FRESH, \
                        _pa_first, _pa_siv.y, _pa_inside, _pa_lo, _pa_hi, 0ul, _pa_token, _pa_kv, _pa_chunk, \
                        _pa_col0, _pa_width, _pa_computes, _pa_bq, _pa_sq, _pa_scratch, _pa_rscale, _pa_sm, _pa_o); \
                }                                                             \
            }                                                                 \
            const float _pa_max = _pa_sm.maximum;                             \
            float _pa_den;                                                    \
            FLASH_DENOMINATOR_INLINE(_pa_sm, _pa_den);                        \
            barrier();                                                        \
            PREFILL_ATTEND_EPILOGUE(_pa_W, _pa_KV, _pa_G, _pa_heads, _pa_rows, _pa_tfirst, _pa_kv, _pa_part, _pa_used, \
                _pa_brow, _pa_col0, _pa_width, _pa_scratch, _pa_query, _pa_gated, _pa_partials, _pa_stats, \
                _pa_first_r, _pa_last_r, _pa_pmax, _pa_pden, _pa_max, _pa_den, _pa_o); \
        }                                                                     \
    } while (false)
#endif

#ifndef PREFILL_DECODE
#define PREFILL_PICKS_INLINE(SP, PICKED, SELECTED_ROWS, PICKS_ARG, SELECTED_ARG, SELECTED_SLAB_ROWS) \
    do {                                                                      \
        const prefill_scratch _ppk_sp = (SP);                                 \
        const prefill_picked _ppk_pk = (PICKED);                              \
        const uint _ppk_W = ATTENTION_W, _ppk_E = ATTENTION_E, _ppk_KV = ATTENTION_KV, _ppk_G = ATTENTION_G; \
        const uint64_t _ppk_rows = SEISMIC_DIM_M;                             \
        const uint64_t _ppk_padded = prefill_padded(_ppk_rows);               \
        const uint64_t _ppk_row = gl_WorkGroupID.x;                           \
        const uint _ppk_paired = gl_WorkGroupID.y * 2u + SEISMIC_SUBGROUP;    \
        bool _ppk_live;                                                       \
        if (seismic_steer(_ppk_live, _ppk_paired < _ppk_KV * _ppk_G)) {       \
            const uint _ppk_head = _ppk_live ? _ppk_paired : _ppk_paired - 1u; \
            const uint _ppk_kv = _ppk_head / _ppk_G;                          \
            const uint _ppk_lane = SEISMIC_LANE;                              \
            const float _ppk_scale = element_word_f32(SEISMIC_PARAM_SCALE) * ATTENTION_LOG2E; \
            const uint64_t _ppk_qrow = (uint64_t(_ppk_kv) * _ppk_padded + _ppk_row) * _ppk_G + _ppk_head % _ppk_G; \
            const uint64_t _ppk_query = _ppk_qrow * _ppk_W + _ppk_lane * _ppk_E; \
            const float _ppk_qfac = element_f32_at(_ppk_sp.query_factors + _ppk_qrow * 4ul); \
            attn_lv _ppk_q = attn_lv_zero();                                  \
            attn_lv _ppk_acc = attn_lv_zero();                                \
            for (uint _ppk_i = 0u; _ppk_i < ATTENTION_E; ++_ppk_i)            \
                attn_lv_set(_ppk_q, _ppk_i, element_at(ELEMENT_F16, _ppk_sp.queries, _ppk_query + _ppk_i) * _ppk_qfac); \
            const uint64_t _ppk_hbytes = uint64_t(_ppk_W) * ELEMENT_BYTES(ACTIVATION_A); \
            float _ppk_max = -ATTENTION_INF;                                  \
            float _ppk_den = 0.0;                                             \
            const uint _ppk_picks = (PICKS_ARG);                              \
            for (uint _ppk_p = 0u; _ppk_p < _ppk_picks; ++_ppk_p) {           \
                const int _ppk_idx = element_i32_at((SELECTED_ROWS) + (_ppk_row * _ppk_picks + _ppk_p) * 4ul); \
                if (_ppk_idx < 0)                                             \
                    continue;                                                 \
                const uint64_t _ppk_vec = history_address((SELECTED_ARG), uint64_t(_ppk_idx), (SELECTED_SLAB_ROWS), \
                    uint64_t(_ppk_KV) * _ppk_hbytes, _ppk_hbytes, _ppk_kv);   \
                const attn_lv _ppk_x = attn_lv_load_ptr(_ppk_vec, uint64_t(_ppk_lane) * _ppk_E); \
                float _ppk_dot_s;                                             \
                REDUCE_SUBGROUP_SUM_F32_INLINE(attn_lv_dot(_ppk_q, _ppk_x), _ppk_dot_s); \
                const float _ppk_score = _ppk_dot_s * _ppk_scale;             \
                const float _ppk_next = max(_ppk_max, _ppk_score);            \
                const float _ppk_carry = exp2(_ppk_max - _ppk_next);          \
                const float _ppk_w = exp2(_ppk_score - _ppk_next);            \
                _ppk_den = seismic_fma_rn(_ppk_den, _ppk_carry, _ppk_w);      \
                attn_lv_scale(_ppk_acc, _ppk_carry);                          \
                attn_lv_fma(_ppk_acc, _ppk_w, _ppk_x);                        \
                _ppk_max = _ppk_next;                                         \
            }                                                                 \
            if (_ppk_live) {                                                  \
                const uint64_t _ppk_st = _ppk_row * _ppk_KV * _ppk_G + _ppk_head; \
                for (uint _ppk_i = 0u; _ppk_i < ATTENTION_E; ++_ppk_i)        \
                    element_f32_put(_ppk_pk.partials + (_ppk_st * _ppk_W + _ppk_lane * _ppk_E + _ppk_i) * 4ul, attn_lv_get(_ppk_acc, _ppk_i)); \
                if (_ppk_lane == 0u) {                                        \
                    element_f32_put(_ppk_pk.statistics + _ppk_st * 8ul, _ppk_max); \
                    element_f32_put(_ppk_pk.statistics + _ppk_st * 8ul + 4ul, _ppk_den); \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } while (false)

#if (2 * SEISMIC_STATIC_P + SEISMIC_STATIC_S) >= 64
#define PREFILL_MERGE_COLUMN SEISMIC_THREAD
#define PREFILL_MERGE_ROW_STEP(PARTIALS, STATS, PICKED, SLOT, STRIDE, COUNT, ROW, HEAD, COL) \
    do {                                                                      \
        vec3 _pmr_merged;                                                     \
        bool _pmr_stored = false;                                             \
        if ((COUNT) <= ATTENTION_MERGE_SHARED_MAX) {                          \
            barrier();                                                        \
            bool _pmr_m;                                                      \
            if (seismic_steer(_pmr_m, SEISMIC_SUBGROUP == 0u))                \
                ATTENTION_MERGE_WEIGHTS_INLINE((STATS), (SLOT), (STRIDE), (COUNT), (HEAD), 0u, _pmr_m); \
            barrier();                                                        \
            const float _pmr_acc = attention_merge_accumulate((PARTIALS), (SLOT), (STRIDE), (COUNT), (COL), 0u); \
            if (!PREFILL_PICKS) {                                             \
                attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, (ROW), \
                    (HEAD), (COL), _pmr_acc * ATTENTION_SH_F32_LOAD(ATTENTION_MERGE_SHARED_MAX + 2u)); \
                _pmr_stored = true;                                           \
            } else {                                                          \
                _pmr_merged = vec3(ATTENTION_SH_F32_LOAD(ATTENTION_MERGE_SHARED_MAX), \
                    ATTENTION_SH_F32_LOAD(ATTENTION_MERGE_SHARED_MAX + 1u), _pmr_acc); \
            }                                                                 \
        } else {                                                              \
            _pmr_merged = attention_merge_state((PARTIALS), (STATS), (SLOT), (STRIDE), (COUNT), (COL)); \
        }                                                                     \
        if (!_pmr_stored) {                                                   \
            if (PREFILL_PICKS) {                                              \
                const uvec2 _pmr_ps = element_uvec2_at((PICKED).statistics + (SLOT) * 8ul); \
                const float _pmr_d = uintBitsToFloat(_pmr_ps.y);              \
                if (_pmr_d > 0.0) {                                           \
                    const float _pmr_m = uintBitsToFloat(_pmr_ps.x);          \
                    const float _pmr_next = max(_pmr_merged.x, _pmr_m);       \
                    const float _pmr_carry = exp2(_pmr_merged.x - _pmr_next); \
                    const float _pmr_w = exp2(_pmr_m - _pmr_next);            \
                    _pmr_merged = vec3(_pmr_next, seismic_fma_rn(_pmr_d, _pmr_w, _pmr_merged.y * _pmr_carry), \
                        seismic_fma_rn(element_f32_at((PICKED).partials + ((SLOT) * ATTENTION_W + (COL)) * 4ul), _pmr_w, \
                            _pmr_merged.z * _pmr_carry));                     \
                }                                                             \
            }                                                                 \
            attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, (ROW), \
                (HEAD), (COL), attention_attended(_pmr_merged.z, _pmr_merged.x, _pmr_merged.y, (HEAD))); \
        }                                                                     \
    } while (false)
#else
#define PREFILL_MERGE_COLUMN gl_LocalInvocationIndex
#define PREFILL_MERGE_ROW_STEP(PARTIALS, STATS, PICKED, SLOT, STRIDE, COUNT, ROW, HEAD, COL) \
    do {                                                                      \
        vec3 _pmr_merged = attention_merge_state((PARTIALS), (STATS), (SLOT), (STRIDE), (COUNT), (COL)); \
        if (PREFILL_PICKS) {                                                  \
            const uvec2 _pmr_ps = element_uvec2_at((PICKED).statistics + (SLOT) * 8ul); \
            const float _pmr_d = uintBitsToFloat(_pmr_ps.y);                  \
            if (_pmr_d > 0.0) {                                               \
                const float _pmr_m = uintBitsToFloat(_pmr_ps.x);              \
                const float _pmr_next = max(_pmr_merged.x, _pmr_m);           \
                const float _pmr_carry = exp2(_pmr_merged.x - _pmr_next);     \
                const float _pmr_w = exp2(_pmr_m - _pmr_next);                \
                _pmr_merged = vec3(_pmr_next, seismic_fma_rn(_pmr_d, _pmr_w, _pmr_merged.y * _pmr_carry), \
                    seismic_fma_rn(element_f32_at((PICKED).partials + ((SLOT) * ATTENTION_W + (COL)) * 4ul), _pmr_w, \
                        _pmr_merged.z * _pmr_carry));                         \
            }                                                                 \
        }                                                                     \
        attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, (ROW), \
            (HEAD), (COL), attention_attended(_pmr_merged.z, _pmr_merged.x, _pmr_merged.y, (HEAD))); \
    } while (false)
#endif

#define PREFILL_MERGE_INLINE(SCRATCH_PLANES, PICKED)                          \
    do {                                                                      \
        const prefill_scratch _pm_sp = (SCRATCH_PLANES);                      \
        const prefill_picked _pm_pk = (PICKED);                               \
        const uint64_t _pm_heads = uint64_t(ATTENTION_KV * ATTENTION_G);      \
        const uint _pm_tile = gl_WorkGroupID.x;                               \
        const uint64_t _pm_head = gl_WorkGroupID.y;                           \
        const uint _pm_col = PREFILL_MERGE_COLUMN;                            \
        const uint _pm_count = element_u32_at(_pm_sp.counts + uint64_t(_pm_tile) * 4ul); \
        if (_pm_count <= 1u && !PREFILL_PICKS)                                \
            return;                                                           \
        const uint64_t _pm_rows = SEISMIC_DIM_M;                              \
        const uint64_t _pm_partials = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS); \
        const uint64_t _pm_stats = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS); \
        const uint64_t _pm_stride = _pm_rows * _pm_heads;                     \
        const uint64_t _pm_rend = min(uint64_t(_pm_tile + 1u) * PREFILL_QT, _pm_rows); \
        for (uint64_t _pm_row = uint64_t(_pm_tile) * PREFILL_QT; _pm_row < _pm_rend; ++_pm_row) { \
            const uint64_t _pm_slot = _pm_row * _pm_heads + _pm_head;         \
            PREFILL_MERGE_ROW_STEP(_pm_partials, _pm_stats, _pm_pk, _pm_slot, _pm_stride, _pm_count, _pm_row, _pm_head, _pm_col); \
        }                                                                     \
    } while (false)
#endif

#ifdef PREFILL_DECODE
#define PREFILL_DECODE_MERGE_INLINE()                                         \
    do {                                                                      \
        const uvec2 _pdm_place = attention_merge_place();                     \
        const uint64_t _pdm_head = _pdm_place.x, _pdm_row = gl_WorkGroupID.y; \
        const uint _pdm_col = _pdm_place.y;                                   \
        const uint64_t _pdm_bhead = uint64_t(gl_WorkGroupID.x) * ATTENTION_MERGE_HEADS; \
        float _pdm_att;                                                       \
        ATTENTION_MERGE_GROUP_INLINE(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS), \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS),                   \
            (_pdm_row * ATTENTION_KV * ATTENTION_G + _pdm_head) * PREFILL_PARTS, 1ul, PREFILL_PARTS, _pdm_col, _pdm_head, \
            (_pdm_row * ATTENTION_KV * ATTENTION_G + _pdm_bhead) * PREFILL_PARTS, _pdm_bhead, _pdm_att); \
        if (_pdm_col < ATTENTION_W)                                           \
            attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, _pdm_row, \
                _pdm_head, _pdm_col, _pdm_att);                               \
    } while (false)
#endif
