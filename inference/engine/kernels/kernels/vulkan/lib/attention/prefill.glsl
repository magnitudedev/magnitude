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
// staged scaled down by, 2^-e, so its largest magnitude stays below 2^15 and
// F16 holds it: e = 0 unless the row reaches 2^15, which nothing bounds a
// query row below. Scaling by a power of two keeps every value within F16's
// range exact, and its scores take the factor 2^e back exactly, as
// `projection.glsl` stages bf16 activation rows. The whole subgroup calls it.
int prefill_query_exponent(float x[ATTENTION_E]) {
    float largest = 0.0;
    [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
        largest = max(largest, abs(x[i]));
    return staging_f16_exponent(seismic_subgroup_max_f32(largest));
}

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
#else
    const uint64_t per_unit = 1048576ul;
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

void prefill_prepare(attention_history h, prefill_scratch scratch_planes) {
#ifndef PREFILL_DECODE
    if (gl_WorkGroupID.x == 0u && gl_WorkGroupID.y == 0u && SEISMIC_THREAD == 0u)
        element_u32_put(scratch_planes.round, 0u);
#endif
    const uint W = ATTENTION_W, E = ATTENTION_E, KV = ATTENTION_KV, G = ATTENTION_G;
    const uint lane = SEISMIC_LANE;
    const uint64_t rows = SEISMIC_DIM_M;
    const uint64_t padded = prefill_padded(rows);
    // Zero-fill the trailing PREFILL_ROWS query slack rows read by partial-tile
    // cooperative-matrix loads (`flash.glsl`), so uninitialized scratch bits
    // never inject NaN/Inf into f16 fragments when cooperativeMatrixRobustBufferAccess
    // is false.
    if (gl_WorkGroupID.x == 0u && gl_WorkGroupID.y == 0u) {
        const uint64_t slack_base = uint64_t(KV) * padded * G;
        for (uint s_base = 0u; s_base < PREFILL_ROWS; s_base += SEISMIC_SUBGROUPS) {
            const uint s = s_base + SEISMIC_SUBGROUP;
            if (s < PREFILL_ROWS) {
                const uint64_t slack_row = slack_base + uint64_t(s);
                const uint64_t slack_at = slack_row * W + lane * E;
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                    element_put(ELEMENT_F16, scratch_planes.queries, slack_at + i, 0.0);
                if (lane == 0u)
                    element_f32_put(scratch_planes.query_factors + slack_row * 4ul, 1.0);
            }
        }
    }
    const uint64_t row = uint64_t(gl_WorkGroupID.y);
    const uint head = gl_WorkGroupID.x * SEISMIC_SUBGROUPS + SEISMIC_SUBGROUP;
    // A hardware subgroup's logical subgroups may hold items of either kind
    // (or none, past KV * (G + 1)): each kind's preparation runs where any
    // of them holds one, the others preparing a row that exists (row 0, head
    // 0) and storing nothing. So a query item does not return after its
    // preparation: the fresh one's test below turns it away.
    bool tiled;
    if (!seismic_steer(tiled, row < padded && head < KV * (G + 1u)))
        return;
    const uint64_t queries = scratch_planes.queries;
    bool is_query;
    if (seismic_steer(is_query, tiled && head < KV * G)) {
        const uint query_head = is_query ? head : 0u;
        const uint kv_head = query_head / G, g = query_head % G;
        const uint64_t query_row = (uint64_t(kv_head) * padded + row) * G + g;
        const uint64_t at = query_row * W + lane * E;
        float x[ATTENTION_E];
        bool real;
        if (seismic_steer(real, is_query && row < rows)) {
            const uint64_t source = real ? row : 0ul;
            attention_prepare(ATTENTION_QUERY_BUFFER + ((source * KV * G + query_head) * ATTENTION_QUERY_STRIDE) * 2ul,
                ATTENTION_QUERY_NORM, SEISMIC_PTR(SEISMIC_BUFFER_QUERY_NORM),
                SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + source * 16ul,
                SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS), SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES),
                ATTENTION_AMPLITUDE_BUFFER, element_word_f32(SEISMIC_PARAM_EPSILON), lane, rounding_none(), x);
            if (!real)
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                    x[i] = 0.0;
        } else {
            [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                x[i] = 0.0;
        }
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            x[i] = element_round(ACTIVATION_A, x[i]);
        const int exponent = prefill_query_exponent(x);
        if (is_query) {
            [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                element_put(ELEMENT_F16, queries, at + i, ldexp(x[i], -exponent));
            if (lane == 0u)
                element_f32_put(scratch_planes.query_factors + query_row * 4ul, ldexp(1.0, exponent));
        }
    }
    if (ATTENTION_FRESH) {
        bool is_fresh;
        if (seismic_steer(is_fresh, tiled && head >= KV * G && row < rows)) {
            const uint kv_head = is_fresh ? head - KV * G : 0u;
            const uint64_t token = is_fresh ? row : 0ul;
            const uint64_t source = (token * KV + kv_head) * W;
            const int destination =
                is_fresh ? element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS) + token * 4ul) : -1;
            float k[ATTENTION_E], v[ATTENTION_E];
            history_fresh_row(true, token, kv_head, lane, k);
            history_hold(h, true, destination, kv_head, lane, true, k);
            // A stored-key value is the key.
            if (ATTENTION_STORED_KEY) {
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                    v[i] = k[i];
            } else {
                history_fresh_row(false, token, kv_head, lane, v);
                history_hold(h, false, destination, kv_head, lane, true, v);
            }
            if (is_fresh) {
                const uint64_t keys = scratch_planes.keys;
                const uint64_t values = scratch_planes.values;
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i) {
                    element_put(ELEMENT_F16, keys, source + lane * E + i, k[i]);
                    element_put(ELEMENT_F16, values, source + lane * E + i, v[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// L2.

// Columns [column, column + w) of the lane's E columns of a row, as f16, into
// row `row` of the tile at shared half `base` (row pitch `pitch`).
void prefill_put_row(uint base, uint pitch, uint row, uint column, const uint w, uint lane, float x[ATTENTION_E]) {
    [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i) {
        const uint c = lane * ATTENTION_E + i;
        if (c >= column && c < column + w)
            seismic_shared_u16[base + row * pitch + c - column] = seismic_f32_to_f16(x[i]);
    }
}

// Stages columns [column, column + w) of rows [first, first + 32) of one kv
// head as the f16 tile at shared half 0 (row pitch w + 8): history (dense or
// decoded) or the batch's fresh rows as history holds them (from L1's f16
// scratch, or for decode rows prepared and held here, a subgroup per row).
void prefill_stage(attention_history h, prefill_scratch scratch_planes, const bool is_key, bool historical, int first,
    int end, uint kv_head, uint column, const uint w) {
    if (historical) {
        history_stage(h, is_key, first, end, kv_head, column, w, 0u);
    } else {
#if !PREFILL_PREPARED
        // A row a logical subgroup; a row past `end` stages zeros, its
        // logical subgroup preparing row first (which exists) where another
        // of its hardware subgroup prepares.
        bool held;
        for (uint r = SEISMIC_SUBGROUP; seismic_steer(held, r < FLASH_KEYS); r += SEISMIC_SUBGROUPS) {
            const int t = first + int(r);
            float x[ATTENTION_E];
            bool staged;
            if (seismic_steer(staged, held && t < end)) {
                history_fresh_row(is_key, uint64_t(staged ? t : first), kv_head, SEISMIC_LANE, x);
                history_hold(h, is_key, -1, kv_head, SEISMIC_LANE, true, x);
                if (!staged)
                    [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                        x[i] = 0.0;
            } else {
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                    x[i] = 0.0;
            }
            if (held)
                prefill_put_row(0u, flash_pitch(w), r, column, w, SEISMIC_LANE, x);
        }
#else
        const uint64_t plane =
            is_key ? scratch_planes.keys : scratch_planes.values;
        flash_stage(ELEMENT_F16, plane, uint64_t(ATTENTION_KV * ATTENTION_W), uint64_t(kv_head * ATTENTION_W + column),
            first, end, w, 0u);
#endif
    }
}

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
        seismic_shared_uvec4[(k * flash_pitch(w) + c) / 8u] = bits;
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

// Stages columns [column, column + w) of keys [first, first + 32) of row
// `row`'s key sequence (its visible spans in order, then its fresh keys) of
// one kv head as the f16 tile at shared half 0 (row pitch w + 8): a tile cut
// at a fixed position of the sequence, whichever spans, slabs and fresh rows
// its keys fall in. The history keys lead (`history_piece`, from the span
// cursor of key `first`); the fresh keys follow as history holds them, from
// L1's scratch or prepared and held here a subgroup per row. Keys at or past
// `end` (the sequence's length) stage zeros.
void prefill_stage_positions(attention_history h, prefill_scratch scratch_planes, const bool is_key, int first,
    int end, uint64_t row, uint kv_head, uint column, const uint w) {
    const uint64_t visible = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);
    const uint64_t fresh = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);
    const uint64_t spans = SEISMIC_DIM_R;
    int fresh_lo, fresh_hi;
    attention_span(visible, fresh, row, spans, spans, fresh_lo, fresh_hi);
    const int historical = end - max(fresh_hi - fresh_lo, 0);
    const uvec2 start = attention_locate(visible, fresh, row, spans, uint(first));
    const uint pieces = w / 8u;
    // The fresh keys' preparation below reduces over each subgroup: the walk
    // rejoins first (`seismic_strided`).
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
            // Prepared below (avoid `continue` inside `seismic_strided` so the
            // uniform-round loop stays valid without `MaximallyReconvergesKHR`).
            store = false;
#endif
        }
        if (store)
            seismic_shared_uvec4[(k * flash_pitch(w) + c) / 8u] = bits;
    }
#if !PREFILL_PREPARED
    // Rejoin after the lane-varying span walk (`while (key >= ...)`) before
    // the fresh-key preparation calls subgroup operations (`seismic_steer`,
    // `history_fresh_row`, `history_hold`).
    seismic_rejoin();
    // A row a logical subgroup; a row that is not fresh prepares the tile's
    // first fresh key where another of its hardware subgroup prepares, and
    // stores nothing.
    bool held;
    for (uint r = SEISMIC_SUBGROUP; seismic_steer(held, r < FLASH_KEYS); r += SEISMIC_SUBGROUPS) {
        const int key = first + int(r);
        bool is_fresh;
        if (seismic_steer(is_fresh, held && key >= historical && key < end)) {
            float x[ATTENTION_E];
            history_fresh_row(is_key, uint64_t(fresh_lo + (is_fresh ? key : max(first, historical)) - historical),
                kv_head, SEISMIC_LANE, x);
            history_hold(h, is_key, -1, kv_head, SEISMIC_LANE, true, x);
            if (is_fresh)
                prefill_put_row(0u, flash_pitch(w), r, column, w, SEISMIC_LANE, x);
        }
    }
#endif
}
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

// The query tile's key tiles over all its spans. Lane l counts spans l, l +
// 32, ... (`seismic_strided`). The whole hardware subgroup calls it for one
// tile, so every logical subgroup forms the same count and the result is
// uniform across the hardware subgroup.
uint prefill_total_tiles(uint64_t visible, uint64_t fresh, uint64_t tile_first, uint64_t rows, uint64_t spans) {
    uint total = 0u;
    seismic_strided(uint64_t, index, uint64_t(SEISMIC_LANE), spans + 1ul, 32ul)
        total += prefill_index_tiles(visible, fresh, tile_first, rows, spans, index);
    return seismic_hardware_first(seismic_subgroup_add(total));
}

// The span holding the query tile's key tile `tile` (in span order) and the
// tiles before it: the first span in 0..=spans whose tiles end past `tile`,
// or (spans + 1, total) when there is none. The whole hardware subgroup
// calls it for one tile, 32 spans at a time, so every logical subgroup finds
// the same span: the walk leaves, and its result is, uniform across the
// hardware subgroup.
uvec2 prefill_locate_tile(uint64_t visible, uint64_t fresh, uint64_t tile_first, uint64_t rows, uint64_t spans,
    uint tile) {
    uint carried = 0u;
    for (uint64_t base = 0ul; base <= spans; base += 32ul) {
        uint found;
        if (seismic_hardware_first(uint(reduce_lanes_locate(
                prefill_index_tiles(visible, fresh, tile_first, rows, spans, base + SEISMIC_LANE), tile, carried,
                found))) != 0u)
            return seismic_hardware_first(uvec2(uint(base) + found, carried));
    }
    return seismic_hardware_first(uvec2(uint(spans) + 1u, carried));
}

// The lane's 16 scaled, masked scores of the tile starting at key `first`;
// a key outside the row's span bounds scores -inf (bounds are read only
// outside the common interval).
void prefill_lane_scores(uint scratch, float scale, int first, bool inside, int row_lo, int row_hi, out float s[16]) {
    flash_lane_scores(scratch, s);
    const uint h = SEISMIC_LANE / 16u;
    [[unroll]] for (uint j = 0u; j < 16u; ++j) {
        s[j] *= scale;
        const int t = first + int(16u * h + j);
        if (!inside && !(t >= row_lo && t < row_hi))
            s[j] = -ATTENTION_INF;
    }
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
uint prefill_next_read(uint64_t row, uint ordinal, uint end) {
#if SEISMIC_SUBGROUP_LANES == 32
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
#else
    if (!PREFILL_SELECTED)
        return ordinal;
    bool found = ordinal >= end;
    uint next = found ? ordinal : end;
    const uint block = ordinal / uint(PREFILL_BLOCK_ROWS);
    bool scans;
    for (uint w = block / 32u; seismic_steer(scans, !found && w < uint(PREFILL_SELECTION_WORDS)); ++w) {
        if (scans) {
            uint word = element_u32_at(
                PREFILL_SELECTION_BUFFER + (row * uint64_t(PREFILL_SELECTION_WORDS) + uint64_t(w)) * 4ul);
            if (w == block / 32u)
                word &= ~0u << (block % 32u);
            if (word != 0u) {
                next = min(max((w * 32u + uint(findLSB(word))) * uint(PREFILL_BLOCK_ROWS), ordinal), end);
                found = true;
            }
        }
    }
    return next;
#endif
}

// The list launch (PREFILL_SELECTED): workgroup per QT-row query tile, 256
// invocations. It writes each tile row's span ordinals, then lists, in L2's
// tile order (each span's union interval in PREFILL_KEYS-key tiles, spans
// then fresh), the key tiles some row of the tile reads. Shared u32: one
// partial sum per logical subgroup (`reduce_group_exclusive_add`).
void prefill_list() {
    const uint64_t visible = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);
    const uint64_t fresh = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);
    const uint64_t rows = SEISMIC_DIM_M;
    const uint64_t spans = SEISMIC_DIM_R;
    const uint tile = gl_WorkGroupID.x;
    const uint thread = SEISMIC_THREAD;
    const uint threads = gl_WorkGroupSize.x;
    const uint64_t tile_first = uint64_t(tile) * PREFILL_QT;
    if (thread < PREFILL_QT && tile_first + thread < rows) {
        const uint64_t row = tile_first + thread;
        int base = 0;
        for (uint64_t index = 0ul; index <= spans; ++index) {
            int lo, hi;
            attention_span(visible, fresh, row, spans, index, lo, hi);
            prefill_coherent_i32(PREFILL_BASES_BUFFER + (row * (spans + 1ul) + index) * 4ul).v = base;
            base += max(hi - lo, 0);
        }
    }
    memoryBarrier(gl_ScopeWorkgroup, gl_StorageSemanticsBuffer,
        gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible);
    barrier();
    const uint total = prefill_total_tiles(visible, fresh, tile_first, rows, spans);
    uint listed = 0u;
    for (uint first_candidate = 0u; first_candidate < total; first_candidate += threads) {
        const uint candidate = first_candidate + thread;
        bool read = false;
        int entry_span = 0, entry_first = 0;
        if (candidate < total) {
            uint before = 0u;
            ivec4 interval = ivec4(0);
            for (uint64_t index = 0ul; index <= spans; ++index) {
                interval = prefill_interval(visible, fresh, tile_first, rows, spans, index);
                const uint n = prefill_span_tiles(interval);
                if (candidate < before + n) {
                    entry_span = int(index);
                    entry_first = interval.x + int((candidate - before) * PREFILL_KEYS);
                    break;
                }
                before += n;
            }
            const int end = min(entry_first + int(PREFILL_KEYS), interval.y);
            for (uint i = 0u; i < PREFILL_QT && !read; ++i) {
                const uint64_t row = tile_first + i;
                if (row >= rows)
                    break;
                const int base = prefill_coherent_i32(
                    PREFILL_BASES_BUFFER + (row * (spans + 1ul) + uint64_t(entry_span)) * 4ul).v;
                int lo = 0, hi = 0;
                attention_span(visible, fresh, row, spans, uint64_t(entry_span), lo, hi);
                const int first_key = max(entry_first, lo);
                const int last_key = min(end, hi);
                read = prefill_reads_any(row, base, first_key, last_key, lo);
            }
        }
        uint added;
        const uint offset = listed + reduce_group_exclusive_add(read ? 1u : 0u, 0u, added);
        if (read && offset < PREFILL_LIST_CAPACITY) {
            const uint64_t slot = PREFILL_LISTS_BUFFER + ((uint64_t(tile) * PREFILL_LIST_CAPACITY + offset) * 2ul) * 4ul;
            element_i32_put(slot, entry_span);
            element_i32_put(slot + 4ul, entry_first);
        }
        listed += added;
    }
    if (thread == 0u)
        element_u32_put(PREFILL_LISTED_BUFFER + uint64_t(tile) * 4ul, min(listed, PREFILL_LIST_CAPACITY));
}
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

// Stages columns [column, column + w) of the key or value tile of `source`
// whose first key is `first` (a pick tile: its first pick of row `row`; a
// positions tile: key `first` of row `row`'s sequence, `end` keys long).
void prefill_stage_from(attention_history h, prefill_scratch scratch_planes, const bool is_key, uint source, int first,
    int end, uint64_t row, uint kv_head, uint column, const uint w) {
#ifdef PREFILL_DECODE
    if (source == PREFILL_FROM_PICKS) {
        prefill_stage_picks(row, uint(first), kv_head, column, w);
        return;
    }
    if (source == PREFILL_FROM_POSITIONS) {
        prefill_stage_positions(h, scratch_planes, is_key, first, end, row, kv_head, column, w);
        return;
    }
#endif
    prefill_stage(h, scratch_planes, is_key, source == PREFILL_FROM_HISTORY, first, end, kv_head, column, w);
}

// One key tile of `source` from key `first` (rows before `end`; a pick
// tile: from pick `first` of row `pick_row`): the block's scores, each row's
// keys outside [row_lo, row_hi) masked unless the tile lies in every row's
// interval (`inside`), and a pick tile's keys masked for every row but its
// own (the lane's row is `token`) and where a pick is -1, the lane's row's
// scores scaled by `row_scale`; the online softmax; O += P V over the pass's
// output window. The whole workgroup calls it.
void prefill_absorb(attention_history h, prefill_scratch scratch_planes, uint source, int first, int end, bool inside,
    int row_lo, int row_hi, uint64_t pick_row, uint64_t token, uint kv_head, const uint chunk, uint column0,
    const uint width,
    bool computes, uint64_t block_queries, uint shared_queries, uint scratch, float row_scale,
    inout flash_softmax softmax, inout flash_output o) {
    flash_scores_state scores;
    flash_scores_clear(scores);
    for (uint column = 0u; column < ATTENTION_W; column += chunk) {
        barrier();
        prefill_stage_from(h, scratch_planes, true, source, first, end, pick_row, kv_head, column, chunk);
        barrier();
        if (computes)
            prefill_scores_add(block_queries, shared_queries, column, chunk, scores);
    }
    flash_scores_publish(scores, scratch);
    float s[16];
    prefill_lane_scores(scratch, row_scale, first, inside, row_lo, row_hi, s);
#ifdef PREFILL_DECODE
    if (source == PREFILL_FROM_PICKS) {
        const uint lane_half = SEISMIC_LANE / 16u;
        [[unroll]] for (uint j = 0u; j < 16u; ++j)
            if (token != pick_row || prefill_pick(pick_row, uint(first) + 16u * lane_half + j) < 0)
                s[j] = -ATTENTION_INF;
    }
#endif
    const float alpha = flash_online(softmax, s);
    const uint p_half = flash_publish_probabilities(scratch, s);
    flash_rescale(scratch, alpha, ATTENTION_W, PREFILL_WINDOW, o);
    barrier();
    prefill_stage_from(h, scratch_planes, false, source, first, end, pick_row, kv_head, column0, width);
    barrier();
    if (computes)
        flash_accumulate(p_half, 0u, width, width, 0u, o);
}

void prefill_attend(attention_history h, prefill_scratch scratch_planes) {
    const uint W = ATTENTION_W, KV = ATTENTION_KV, G = ATTENTION_G;
    const uint64_t visible = SEISMIC_PTR(SEISMIC_BUFFER_VISIBLE);
    const uint64_t fresh = SEISMIC_PTR(SEISMIC_BUFFER_FRESH);
    const uint64_t rows = SEISMIC_DIM_M;
    const uint64_t spans = SEISMIC_DIM_R;
    const uint64_t padded = prefill_padded(rows);
    const float scale = element_word_f32(SEISMIC_PARAM_SCALE) * ATTENTION_LOG2E;
    const uint lane = SEISMIC_LANE;
#ifdef PREFILL_DECODE
    const uint kv_head = gl_WorkGroupID.x;
    const uint part = gl_WorkGroupID.y;
    const uint tile = gl_WorkGroupID.z;
#else
    // Query tiles dispatch last-first: in a causal chunk the last tiles see
    // the most keys, and starting them first shortens the grid's tail.
    const uint tile = gl_NumWorkGroups.x - 1u - gl_WorkGroupID.x;
    const uint kv_head = gl_WorkGroupID.y;
    const uint part = gl_WorkGroupID.z;
    // The grid's key partitions: max(1, ceil(SPLIT_GROUPS / (tiles * KV))).
    const uint parts = gl_NumWorkGroups.z;
#endif
    const uint64_t tile_first = uint64_t(tile) * PREFILL_QT;
    // K stages in chunks of at most FLASH_MAX_W columns, scored in turn; V
    // stages the pass's output window.
    const uint chunk = min(W, FLASH_MAX_W);
    const uint width = flash_window(W, PREFILL_WINDOW);
    const uint scratch = (FLASH_KEYS * flash_pitch(chunk)) / 2u + SEISMIC_SUBGROUP * FLASH_SCRATCH_FLOATS;
#if !PREFILL_PREPARED
    // The query tile [ROWS][W + 8] f16, after every subgroup's scratch, then
    // its rows' factors [ROWS] (F32).
    const uint queries = FLASH_KEYS * flash_pitch(chunk) + 2u * SEISMIC_SUBGROUPS * FLASH_SCRATCH_FLOATS;
    const uint query_factors = (queries + PREFILL_ROWS * (W + 8u)) / 2u;
    // A row a logical subgroup: a padding row stages zeros, its logical
    // subgroup preparing the tile's first row (which exists) where another
    // of its hardware subgroup prepares.
    bool held;
    for (uint i = SEISMIC_SUBGROUP; seismic_steer(held, i < PREFILL_ROWS); i += SEISMIC_SUBGROUPS) {
        const uint64_t token = tile_first + i / G;
        float x[ATTENTION_E];
        bool real;
        if (seismic_steer(real, held && i < PREFILL_QT * G && token < rows)) {
            const uint64_t source = real ? token : tile_first;
            attention_prepare(ATTENTION_QUERY_BUFFER
                    + ((source * KV * G + kv_head * G + (real ? i % G : 0u)) * ATTENTION_QUERY_STRIDE)
                    * uint64_t(ELEMENT_BYTES(ACTIVATION_A)), ATTENTION_QUERY_NORM,
                SEISMIC_PTR(SEISMIC_BUFFER_QUERY_NORM), SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + source * 16ul,
                SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS), SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES),
                ATTENTION_AMPLITUDE_BUFFER, element_word_f32(SEISMIC_PARAM_EPSILON), lane, rounding_none(), x);
            [[unroll]] for (uint j = 0u; j < ATTENTION_E; ++j)
                x[j] = element_round(ACTIVATION_A, x[j]);
            if (!real)
                [[unroll]] for (uint j = 0u; j < ATTENTION_E; ++j)
                    x[j] = 0.0;
        } else {
            [[unroll]] for (uint j = 0u; j < ATTENTION_E; ++j)
                x[j] = 0.0;
        }
        const int exponent = prefill_query_exponent(x);
        [[unroll]] for (uint j = 0u; j < ATTENTION_E; ++j)
            x[j] = ldexp(x[j], -exponent);
        if (held) {
            prefill_put_row(queries, W + 8u, i, 0u, W, lane, x);
            if (lane == 0u)
                seismic_shared_f32[query_factors + i] = ldexp(1.0, exponent);
        }
    }
    if (ATTENTION_FRESH) {
        if (part == 0u) {
            // A tile row a logical subgroup; one past the tile's rows has no
            // destination (`history_append_fresh`, the tile's first row
            // existing).
            bool appending;
            for (uint64_t token = tile_first + SEISMIC_SUBGROUP;
                 seismic_steer(appending, token < min(tile_first + PREFILL_QT, rows)); token += SEISMIC_SUBGROUPS) {
                const int destination =
                    appending ? element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_DESTINATIONS) + token * 4ul) : -1;
                history_append_fresh(h, token, tile_first, kv_head, destination);
            }
        }
    }
    barrier();
#endif

#ifdef PREFILL_DECODE
    // Decode rows take their keys on a grid of positions in each row's own
    // key sequence (its visible spans, then its fresh keys): key tile t holds
    // positions [t KEYS, (t + 1) KEYS) (`prefill_stage_positions`), followed
    // by its pick tiles. Of a row's N tiles, partition p takes the
    // contiguous run [p run, (p + 1) run), run = `attention_partition_span`
    // (N, SPAN / KEYS, PARTS): the decode key rule, the vector forms' in
    // tiles. Each row masks positions at or past its total. Where every row's
    // sequence is a prefix of the longest's (`prefill_prefix`, a
    // verification's rows) and their runs are equal, the rows share the
    // longest's tiles; otherwise the tile walks each row's in turn, masked
    // for the others. A tile a row does not reach is all masked and leaves
    // its state as it was, so the row's partitions, tiles and reduction
    // order are its own: its result is bit for bit the same whatever rows of
    // its request share its tile and launch, and whichever of its keys are
    // still fresh.
    const uint pick_tiles = PREFILL_PICKS ? (PREFILL_PICK_COUNT + PREFILL_KEYS - 1u) / PREFILL_KEYS : 0u;
    // Each valid row's key count, counted once (`attention_visible_total`;
    // every subgroup calls it).
    uint totals[PREFILL_QT];
    uint lead = 0u;
    uint least = 0xffffffffu;
    uint reached = 0u;
    for (uint i = 0u; i < PREFILL_QT && tile_first + i < rows; ++i) {
        totals[i] = attention_visible_total(visible, fresh, tile_first + i, spans);
        if (totals[i] > totals[lead])
            lead = i;
        least = min(least, totals[i]);
        const uint tiles = prefill_tiles(totals[i]) + pick_tiles;
        reached = max(reached, (tiles + prefill_run(tiles) - 1u) / prefill_run(tiles));
    }
    if (part >= reached) {
        // An empty partition's (maximum, denominator 0) per row.
        for (uint i = gl_LocalInvocationIndex; i < PREFILL_QT * G; i += gl_WorkGroupSize.x) {
            const uint64_t token = tile_first + i / G;
            if (token >= rows)
                continue;
            const uint64_t slot = (token * KV * G + kv_head * G + i % G) * PREFILL_PARTS + part;
            element_f32_put(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS) + slot * 8ul, -ATTENTION_INF);
            element_f32_put(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS) + slot * 8ul + 4ul, 0.0);
        }
        return;
    }
    bool prefixed = true;
    const uint lead_run = prefill_run(prefill_tiles(totals[lead]) + pick_tiles);
    for (uint i = 0u; i < PREFILL_QT && tile_first + i < rows && prefixed; ++i)
        if (i != lead)
            prefixed = prefill_run(prefill_tiles(totals[i]) + pick_tiles) == lead_run
                && prefill_prefix(visible, fresh, tile_first + i, tile_first + lead, spans);
#else
    uint total_tiles = prefill_total_tiles(visible, fresh, tile_first, rows, spans);
    // A WorkList's key tiles are its query tile's listed ones.
    if (PREFILL_SELECTED)
        total_tiles = element_u32_at(PREFILL_LISTED_BUFFER + uint64_t(tile) * 4ul);
    const uint per = max(PREFILL_MIN_TILES, (total_tiles + parts - 1u) / parts);
    const uint used = max(1u, (total_tiles + per - 1u) / per);
    if (part >= used)
        return;
    const uint tiles_lo = part * per;
    const uint tiles_hi = min(tiles_lo + per, total_tiles);
    const uint round_tiles = prefill_round_tiles(parts);
    const uint total_rounds = prefill_total_rounds(parts, round_tiles);
    const uint round = total_rounds > 1u ? element_u32_at(scratch_planes.round) : 0u;
    const uint64_t round_lo_64 = uint64_t(tiles_lo) + uint64_t(round) * uint64_t(round_tiles);
    if (round > 0u && round_lo_64 >= uint64_t(tiles_hi))
        return;
    const uint round_lo = uint(round_lo_64);
    const uint round_hi = (round + 1u >= total_rounds)
        ? tiles_hi
        : uint(min(round_lo_64 + uint64_t(round_tiles), uint64_t(tiles_hi)));
    const bool is_first_round = (round == 0u);
    const bool is_last_round = (round_hi >= tiles_hi);
    // By `SEISMIC_THREAD`: a store under the local index's control would mix
    // it into every later read of memory the launch writes, which the
    // subgroups combine by lane order.
    if (is_first_round && part == 0u && kv_head == 0u && SEISMIC_THREAD == 0u)
        element_u32_put(scratch_planes.counts + uint64_t(tile) * 4ul, used);
    // The partition's walk over the spans starts on the span holding this
    // round's first tile and ends past its last.
    const uvec2 located = PREFILL_SELECTED_PASS
        ? uvec2(0u)
        : prefill_locate_tile(visible, fresh, tile_first, rows, spans, round_lo);
#endif

    // The subgroup's block: matrix rows 16 sg .. of the tile's QT x G rows;
    // the lane's softmax row is lane % 16. When G does not divide ROWS, the
    // rows past QT x G are padding: they score whatever query scratch follows
    // (the declaration adds ROWS rows of slack) and store nothing.
    const uint block_row = 16u * SEISMIC_SUBGROUP;
    const uint lane_row = block_row + lane % 16u;
    const uint64_t token = tile_first + lane_row / G;
    const bool valid = lane_row < PREFILL_QT * G && token < rows;
    // A block of padding rows only (the batch's last, partial tile, or with
    // decode rows most blocks) skips the matrix products and stores nothing;
    // it runs every other step.
    const bool computes = block_row < PREFILL_QT * G && tile_first + block_row / G < rows;
    // The block's queries: L1's scratch rows, or the workgroup's query tile.
#if PREFILL_PREPARED
    const uint64_t block_queries = scratch_planes.queries
        + ((uint64_t(kv_head) * padded + tile_first) * G + block_row) * W * 2ul;
    const uint shared_queries = 0u;
    const float factor = valid
        ? element_f32_at(scratch_planes.query_factors + ((uint64_t(kv_head) * padded + tile_first) * G + lane_row) * 4ul)
        : 1.0;
#else
    const uint64_t block_queries = 0ul;
    const uint shared_queries = queries + block_row * (W + 8u);
    const float factor = valid ? seismic_shared_f32[query_factors + lane_row] : 1.0;
#endif
    // The lane's row's scores: its staged query times its factor.
    const float row_scale = scale * factor;

    const uint64_t heads = uint64_t(KV * G);
    const uint64_t query = ATTENTION_QUERY_BUFFER;
    const Out gated = SEISMIC_RESULT_0_OUT;
    const uint64_t partials = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS);
    const uint64_t statistics = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS);
#ifndef PREFILL_DECODE
    // Prior rounds' softmax statistics for this lane's row, loaded once before
    // the output-window loop so pass 0's updated statistics store never
    // aliases pass 1's read when `windows > 1`.
    float prev_max = -ATTENTION_INF;
    float prev_den = 0.0;
    if (!is_first_round && valid) {
        const uint64_t prev_slot = (uint64_t(part) * rows + token) * heads + uint64_t(kv_head * G + lane_row % G);
        prev_max = element_f32_at(statistics + prev_slot * 8ul);
        prev_den = element_f32_at(statistics + prev_slot * 8ul + 4ul);
    }
#endif
    flash_output o;

    // One online-softmax pass per output window of PREFILL_WINDOW columns.
    const uint windows = (W + PREFILL_WINDOW - 1u) / PREFILL_WINDOW;
    for (uint pass = 0u; pass < windows; ++pass) {
        const uint column0 = pass * PREFILL_WINDOW;
        flash_output_clear(W, PREFILL_WINDOW, o);
        flash_softmax softmax = flash_softmax_start();
#ifndef PREFILL_DECODE
        // A WorkList walks its listed key tiles, every key masked per row.
        uint64_t cached_index = ~0ul;
        ivec4 interval = ivec4(0);
        int row_lo = 0, row_hi = 0, row_base = 0;
        for (uint listed = round_lo; PREFILL_SELECTED && listed < round_hi; ++listed) {
            const uint64_t slot = PREFILL_LISTS_BUFFER + ((uint64_t(tile) * PREFILL_LIST_CAPACITY + listed) * 2ul) * 4ul;
            const uint64_t index = uint64_t(element_i32_at(slot));
            const int first = element_i32_at(slot + 4ul);
            if (index != cached_index) {
                cached_index = index;
                interval = prefill_interval(visible, fresh, tile_first, rows, spans, index);
                if (valid) {
                    attention_span(visible, fresh, token, spans, index, row_lo, row_hi);
                    row_base = element_i32_at(PREFILL_BASES_BUFFER + (token * (spans + 1ul) + index) * 4ul);
                }
            }
            const bool historical = index < spans;
            flash_scores_state scores;
            flash_scores_clear(scores);
            for (uint column = 0u; column < W; column += chunk) {
                barrier();
                prefill_stage(h, scratch_planes, true, historical, first, interval.y, kv_head, column, chunk);
                barrier();
                if (computes)
                    prefill_scores_add(block_queries, shared_queries, column, chunk, scores);
            }
            flash_scores_publish(scores, scratch);
            float s[16];
            prefill_lane_scores(scratch, row_scale, first, false, row_lo, row_hi, s);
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
                [[unroll]] for (uint j = 0u; j < 16u; ++j) {
                    const int t = t0 + int(j);
                    if (t >= k_lo && t < k_hi) {
                        const uint block = uint(row_base + t - row_lo) / uint(PREFILL_BLOCK_ROWS);
                        const uint word = (block / 32u == w_lo) ? word0 : word1;
                        if (((word >> (block % 32u)) & 1u) == 0u)
                            s[j] = -ATTENTION_INF;
                    }
                }
            }
            const float alpha = flash_online(softmax, s);
            const uint p_half = flash_publish_probabilities(scratch, s);
            flash_rescale(scratch, alpha, W, PREFILL_WINDOW, o);
            barrier();
            prefill_stage(h, scratch_planes, false, historical, first, interval.y, kv_head, column0, width);
            barrier();
            if (computes)
                flash_accumulate(p_half, 0u, width, width, 0u, o);
        }
#endif
#ifdef PREFILL_DECODE
        // The lane's row's keys end at its total, where the walk is its own;
        // a shared tile below every row's total is unmasked (`inside`).
        const uint own_total = valid ? totals[uint(token - tile_first)] : 0u;
        for (uint walk = 0u; walk < (prefixed ? 1u : PREFILL_QT); ++walk) {
            const uint walked_index = prefixed ? lead : walk;
            const uint64_t walked = tile_first + walked_index;
            if (walked >= rows)
                break;
            const uint walked_total = totals[walked_index];
            const int row_hi = prefixed || token == walked ? int(own_total) : 0;
            const uint run = prefill_run(prefill_tiles(walked_total) + pick_tiles);
            for (uint t = part * run; t < min(part * run + run, prefill_tiles(walked_total)); ++t)
                prefill_absorb(h, scratch_planes, PREFILL_FROM_POSITIONS, int(t * PREFILL_KEYS), int(walked_total),
                    prefixed && (t + 1u) * PREFILL_KEYS <= least, 0, row_hi, walked, token, kv_head, chunk, column0,
                    width, computes, block_queries, shared_queries, scratch, row_scale, softmax, o);
        }
        // Each row's pick tiles follow its visible ones on its grid, each
        // attended by its own row alone.
        for (uint i = 0u; PREFILL_PICKS && i < PREFILL_QT && tile_first + i < rows; ++i) {
            const uint64_t pick_row = tile_first + i;
            const uint own = prefill_tiles(totals[i]);
            const uint run = prefill_run(own + pick_tiles);
            for (uint k = max(part * run, own) - own; k < pick_tiles && own + k < part * run + run; ++k)
                prefill_absorb(h, scratch_planes, PREFILL_FROM_PICKS, int(k * PREFILL_KEYS), 0, true, 0, 0, pick_row,
                    token, kv_head, chunk, column0, width, computes, block_queries, shared_queries, scratch, row_scale,
                    softmax, o);
        }
#else
        uint tiles_before = located.y;
        for (uint64_t index = located.x;
             index <= spans && tiles_before < round_hi && !PREFILL_SELECTED_PASS; ++index) {
            const ivec4 interval = prefill_interval(visible, fresh, tile_first, rows, spans, index);
            const uint span_tiles = prefill_span_tiles(interval);
            const uint span_first = tiles_before;
            tiles_before += span_tiles;
            if (span_tiles == 0u || span_first + span_tiles <= round_lo || span_first >= round_hi)
                continue;
            const uint own_lo = max(round_lo, span_first) - span_first;
            const uint own_hi = min(round_hi, span_first + span_tiles) - span_first;
            const bool historical = index < spans;
            int row_lo = 0, row_hi = 0;
            if (valid)
                attention_span(visible, fresh, token, spans, index, row_lo, row_hi);
            for (uint own = own_lo; own < own_hi; ++own) {
                const int first = interval.x + int(own * PREFILL_KEYS);
                const bool inside = first >= interval.z && first + int(PREFILL_KEYS) <= interval.w;
                prefill_absorb(h, scratch_planes, historical ? PREFILL_FROM_HISTORY : PREFILL_FROM_FRESH, first,
                    interval.y, inside, row_lo, row_hi, 0ul, token, kv_head, chunk, column0, width, computes,
                    block_queries, shared_queries, scratch, row_scale, softmax, o);
            }
        }
#endif
        const float maximum = softmax.maximum;
        const float denominator = flash_denominator(softmax);
        // Every subgroup of a used partition reaches here; the scratch is
        // free.
        barrier();
#if SEISMIC_HAS_MATRIX
        // Unrolled, so every fragment index is a constant.
        [[unroll]] for (uint q = 0u; q < PREFILL_WINDOW / 2u; ++q) {
            if (q >= flash_window(W, PREFILL_WINDOW) / 2u)
                break;
            const float value = flash_output_value(o, scratch, q);
            const uint r = block_row + flash_output_row(q);
            const uint column = flash_output_column(W, PREFILL_WINDOW, column0, q);
            const uint64_t out_token = tile_first + r / G;
            const uint64_t out_head = kv_head * G + r % G;
            // The row's softmax state lives on lanes r % 16 and r % 16 + 16.
            const float row_maximum = seismic_shuffle(maximum, r % 16u);
            const float row_denominator = seismic_shuffle(denominator, r % 16u);
#ifndef PREFILL_DECODE
            const float row_prev_max = is_first_round ? -ATTENTION_INF : seismic_shuffle(prev_max, r % 16u);
            const float row_prev_den = is_first_round ? 0.0 : seismic_shuffle(prev_den, r % 16u);
#endif
            if (r < PREFILL_QT * G && out_token < rows) {
#ifdef PREFILL_DECODE
                const uint64_t slot = (out_token * heads + out_head) * PREFILL_PARTS + part;
                element_f32_put(partials + (slot * W + column) * 4ul, value);
                if (column == 0u) {
                    element_f32_put(statistics + slot * 8ul, row_maximum);
                    element_f32_put(statistics + slot * 8ul + 4ul, row_denominator);
                }
#else
                const uint64_t slot = (uint64_t(part) * rows + out_token) * heads + out_head;
                float out_value = value;
                float out_max = row_maximum;
                float out_den = row_denominator;
                if (!is_first_round) {
                    const float p_val = element_f32_at(partials + (slot * W + column) * 4ul);
                    out_max = max(row_prev_max, row_maximum);
                    const bool seen = out_max > -ATTENTION_INF;
                    const float a = seen ? exp2(row_prev_max - out_max) : 0.0;
                    const float b = seen ? exp2(row_maximum - out_max) : 0.0;
                    out_den = seismic_fma_rn(row_prev_den, a, row_denominator * b);
                    out_value = seismic_fma_rn(p_val, a, value * b);
                }
                if (!is_last_round || used > 1u || PREFILL_PICKS) {
                    element_f32_put(partials + (slot * W + column) * 4ul, out_value);
                    if (column == 0u) {
                        element_f32_put(statistics + slot * 8ul, out_max);
                        element_f32_put(statistics + slot * 8ul + 4ul, out_den);
                    }
                } else {
                    attention_store_gated(query, ATTENTION_GATE_BUFFER, gated, out_token, out_head, column,
                        attention_attended(out_value, out_max, out_den, out_head));
                }
#endif
            }
        }
#else
        const uint rq = lane % 4u, cq = lane / 4u;
        const uint groups = width / 16u;
        float row_max[4], row_den[4];
#ifndef PREFILL_DECODE
        float row_prev_max[4], row_prev_den[4];
#endif
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            const uint sr = rq + 4u * i;
            row_max[i] = seismic_shuffle(maximum, sr);
            row_den[i] = seismic_shuffle(denominator, sr);
#ifndef PREFILL_DECODE
            row_prev_max[i] = is_first_round ? -ATTENTION_INF : seismic_shuffle(prev_max, sr);
            row_prev_den[i] = is_first_round ? 0.0 : seismic_shuffle(prev_den, sr);
#endif
        }
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            const uint r = block_row + rq + 4u * i;
            const uint64_t out_token = tile_first + r / G;
            if (r < PREFILL_QT * G && out_token < rows) {
                const uint64_t out_head = uint64_t(kv_head * G + r % G);
#ifdef PREFILL_DECODE
                const uint64_t slot = (out_token * heads + out_head) * PREFILL_PARTS + part;
                if (column0 == 0u && cq == 0u) {
                    element_f32_put(statistics + slot * 8ul, row_max[i]);
                    element_f32_put(statistics + slot * 8ul + 4ul, row_den[i]);
                }
                const uint64_t partial_row = partials + (slot * W + column0 + 2u * cq) * 4ul;
                [[unroll]] for (uint g = 0u; g < PREFILL_WINDOW / 16u; ++g) {
                    if (g >= groups)
                        break;
                    const uint at = 8u * g + 2u * i;
                    element_f32_put(partial_row + uint64_t(16u * g) * 4ul, o.c[at]);
                    element_f32_put(partial_row + uint64_t(16u * g + 1u) * 4ul, o.c[at + 1u]);
                }
#else
                const uint64_t slot = (uint64_t(part) * rows + out_token) * heads + out_head;
                float out_max = row_max[i];
                float out_den = row_den[i];
                float a = 0.0;
                float b = 1.0;
                if (!is_first_round) {
                    out_max = max(row_prev_max[i], row_max[i]);
                    const bool seen = out_max > -ATTENTION_INF;
                    a = seen ? exp2(row_prev_max[i] - out_max) : 0.0;
                    b = seen ? exp2(row_max[i] - out_max) : 0.0;
                    out_den = seismic_fma_rn(row_prev_den[i], a, row_den[i] * b);
                }
                const uint64_t partial_row = partials + (slot * W + column0 + 2u * cq) * 4ul;
                if (!is_last_round || used > 1u || PREFILL_PICKS) {
                    if (column0 == 0u && cq == 0u) {
                        element_f32_put(statistics + slot * 8ul, out_max);
                        element_f32_put(statistics + slot * 8ul + 4ul, out_den);
                    }
                    [[unroll]] for (uint g = 0u; g < PREFILL_WINDOW / 16u; ++g) {
                        if (g >= groups)
                            break;
                        const uint at = 8u * g + 2u * i;
                        const uint64_t p0 = partial_row + uint64_t(16u * g) * 4ul;
                        const float v0 = is_first_round
                            ? o.c[at]
                            : seismic_fma_rn(element_f32_at(p0), a, o.c[at] * b);
                        const float v1 = is_first_round
                            ? o.c[at + 1u]
                            : seismic_fma_rn(element_f32_at(p0 + 4ul), a, o.c[at + 1u] * b);
                        element_f32_put(p0, v0);
                        element_f32_put(p0 + 4ul, v1);
                    }
                } else {
                    const float inv = attention_inv_divisor(out_max, out_den, out_head);
                    [[unroll]] for (uint g = 0u; g < PREFILL_WINDOW / 16u; ++g) {
                        if (g >= groups)
                            break;
                        const uint at = 8u * g + 2u * i;
                        const uint col = column0 + 16u * g + 2u * cq;
                        const uint64_t p0 = partial_row + uint64_t(16u * g) * 4ul;
                        const float v0 = is_first_round
                            ? o.c[at]
                            : seismic_fma_rn(element_f32_at(p0), a, o.c[at] * b);
                        const float v1 = is_first_round
                            ? o.c[at + 1u]
                            : seismic_fma_rn(element_f32_at(p0 + 4ul), a, o.c[at + 1u] * b);
                        attention_store_gated(query, ATTENTION_GATE_BUFFER, gated, out_token, out_head, col,
                            v0 * inv);
                        attention_store_gated(query, ATTENTION_GATE_BUFFER, gated, out_token, out_head, col + 1u,
                            v1 * inv);
                    }
                }
#endif
            }
        }
#endif
    }
}

#ifndef PREFILL_DECODE
// ---------------------------------------------------------------------------
// The index-list source (PREFILL_PICKS), after L1 put the queries:
// workgroup (row, query head pair), a 32-lane subgroup per query head (the
// pair's second past the last returns, or where it shares a hardware subgroup
// with the first, runs the first's and stores nothing). Its
// softmax state over the row's `picks` picks (`selected_rows`, [M][picks] i32, -1 for none; each the kv
// head's vector of the `selected` plane, [rows][KV][W] A in slabs of
// `selected_slab_rows` rows, read as key and value) is `picked`'s.
void prefill_picks(prefill_scratch scratch_planes, prefill_picked picked, uint64_t selected_rows, uint picks,
    uint64_t selected, uint64_t selected_slab_rows) {
    const uint W = ATTENTION_W, E = ATTENTION_E, KV = ATTENTION_KV, G = ATTENTION_G;
    const uint64_t rows = SEISMIC_DIM_M;
    const uint64_t padded = prefill_padded(rows);
    const uint64_t row = gl_WorkGroupID.x;
    const uint paired = gl_WorkGroupID.y * 2u + SEISMIC_SUBGROUP;
    bool live;
    if (!seismic_steer(live, paired < KV * G))
        return;
    const uint head = live ? paired : paired - 1u;
    const uint kv_head = head / G;
    const uint lane = SEISMIC_LANE;
    const float scale = element_word_f32(SEISMIC_PARAM_SCALE) * ATTENTION_LOG2E;
    const uint64_t query_row = (uint64_t(kv_head) * padded + row) * G + head % G;
    const uint64_t query = query_row * W + lane * E;
    float q[ATTENTION_E], accumulated[ATTENTION_E];
    [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i) {
        q[i] = element_at(ELEMENT_F16, scratch_planes.queries, query + i)
            * element_f32_at(scratch_planes.query_factors + query_row * 4ul);
        accumulated[i] = 0.0;
    }
    const uint64_t head_bytes = uint64_t(W) * ELEMENT_BYTES(ACTIVATION_A);
    float maximum = -ATTENTION_INF;
    float denominator = 0.0;
    for (uint pick = 0u; pick < picks; ++pick) {
        const int index = element_i32_at(selected_rows + (row * picks + pick) * 4ul);
        if (index < 0)
            continue;
        float x[ATTENTION_E];
        const uint64_t vector = history_address(selected, uint64_t(index), selected_slab_rows,
            uint64_t(KV) * head_bytes, head_bytes, kv_head);
        attention_load_row(vector, uint64_t(lane) * E, x);
        float dot = 0.0;
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            dot = seismic_fma_rn(q[i], x[i], dot);
        const float score = seismic_subgroup_sum_f32(dot) * scale;
        const float next = max(maximum, score);
        const float carry = exp2(maximum - next);
        const float weight = exp2(score - next);
        denominator = seismic_fma_rn(denominator, carry, weight);
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            accumulated[i] = seismic_fma_rn(accumulated[i], carry, weight * x[i]);
        maximum = next;
    }
    if (!live)
        return;
    const uint64_t state = row * KV * G + head;
    [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
        element_f32_put(picked.partials + (state * W + lane * E + i) * 4ul, accumulated[i]);
    if (lane == 0u) {
        element_f32_put(picked.statistics + state * 8ul, maximum);
        element_f32_put(picked.statistics + state * 8ul + 4ul, denominator);
    }
}

// ---------------------------------------------------------------------------
// L3: workgroup (QT-row tile, query head), one invocation per column. A tile
// that took several key partitions, or any tile with an index-list source,
// merges each of its rows' partitions in partition order, then the picked
// state, and applies the gate; other tiles were stored by L2.
void prefill_merge(prefill_scratch scratch_planes, prefill_picked picked) {
    const uint64_t heads = uint64_t(ATTENTION_KV * ATTENTION_G);
    const uint tile = gl_WorkGroupID.x;
    const uint64_t head = gl_WorkGroupID.y;
#if (2 * SEISMIC_STATIC_P + SEISMIC_STATIC_S) >= 64
    const uint column = SEISMIC_THREAD;
#else
    const uint column = gl_LocalInvocationIndex;
#endif
    const uint count = element_u32_at(scratch_planes.counts + uint64_t(tile) * 4ul);
    if (count <= 1u && !PREFILL_PICKS)
        return;
    const uint64_t rows = SEISMIC_DIM_M;
    const uint64_t partials = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS);
    const uint64_t statistics = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS);
    const uint64_t stride = rows * heads;
    const uint64_t row_end = min(uint64_t(tile + 1u) * PREFILL_QT, rows);
    for (uint64_t row = uint64_t(tile) * PREFILL_QT; row < row_end; ++row) {
        const uint64_t slot = row * heads + head;
        vec3 merged;
#if (2 * SEISMIC_STATIC_P + SEISMIC_STATIC_S) >= 64
        if (count <= ATTENTION_MERGE_SHARED_MAX) {
            barrier();
            bool merging;
            if (seismic_steer(merging, SEISMIC_SUBGROUP == 0u))
                attention_merge_weights(statistics, slot, stride, count, head, 0u, merging);
            barrier();
            const float accumulated = attention_merge_accumulate(partials, slot, stride, count, column, 0u);
            if (!PREFILL_PICKS) {
                attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, row,
                    head, column, accumulated * seismic_shared_f32[ATTENTION_MERGE_SHARED_MAX + 2u]);
                continue;
            }
            merged = vec3(seismic_shared_f32[ATTENTION_MERGE_SHARED_MAX],
                seismic_shared_f32[ATTENTION_MERGE_SHARED_MAX + 1u], accumulated);
        } else {
            merged = attention_merge_state(partials, statistics, slot, stride, count, column);
        }
#else
        merged = attention_merge_state(partials, statistics, slot, stride, count, column);
#endif
        if (PREFILL_PICKS) {
            const uvec2 picked_stat = element_uvec2_at(picked.statistics + slot * 8ul);
            const float denominator = uintBitsToFloat(picked_stat.y);
            if (denominator > 0.0) {
                const float maximum = uintBitsToFloat(picked_stat.x);
                const float next = max(merged.x, maximum);
                const float carry = exp2(merged.x - next);
                const float weight = exp2(maximum - next);
                merged = vec3(next, seismic_fma_rn(denominator, weight, merged.y * carry),
                    seismic_fma_rn(element_f32_at(picked.partials + (slot * ATTENTION_W + column) * 4ul), weight,
                        merged.z * carry));
            }
        }
        attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, row,
            head, column, attention_attended(merged.z, merged.x, merged.y, head));
    }
}

#endif

#ifdef PREFILL_DECODE
// The decode merge of the matrix form: workgroup (query heads, row), one
// invocation per column (`attention_merge_place`); every one of the row's
// PREFILL_PARTS partitions stored a partial (an empty one with denominator
// 0), merged in partition order, then the output gate.
void prefill_decode_merge() {
    const uvec2 place = attention_merge_place();
    const uint64_t head = place.x, row = gl_WorkGroupID.y;
    const uint column = place.y;
    const uint64_t base_head = uint64_t(gl_WorkGroupID.x) * ATTENTION_MERGE_HEADS;
    const float attended = attention_merge_group(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS),
        SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS),
        (row * ATTENTION_KV * ATTENTION_G + head) * PREFILL_PARTS, 1ul, PREFILL_PARTS, column, head,
        (row * ATTENTION_KV * ATTENTION_G + base_head) * PREFILL_PARTS, base_head);
    if (column >= ATTENTION_W)
        return;
    attention_store_gated(ATTENTION_QUERY_BUFFER, ATTENTION_GATE_BUFFER, SEISMIC_RESULT_0_OUT, row,
        head, column, attended);
}
#endif
