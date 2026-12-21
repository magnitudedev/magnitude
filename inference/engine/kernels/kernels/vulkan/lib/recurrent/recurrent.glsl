// Shared device code of the Vulkan delta-rule entries (`gated_delta_step`,
// `gated_delta_chunk`, and through `kimi.glsl` `kimi_delta_step` and
// `kimi_delta_chunk`; contracts in recurrent.seismic): slot, bank and
// version lookup (the tape replay), tensor addressing, Gated DeltaNet's
// per-head gates, the state-arena window publication, the row-sequential
// advance, which records the tape rows after the stop row, and the gating of
// the raw outputs into the entries' result, over the rule's gates (below).
// The counterpart of `cuda/lib/recurrent/recurrent.cuh`, whose arithmetic it
// follows.
// Activation tensors are canonical in their last axis.
#include "../core/activation.glsl"
#include "../core/functions.glsl"
#include "../core/reduce.glsl"
#include "versions.glsl"

#define RECURRENT_NK uint(SEISMIC_DIM_NK)
#define RECURRENT_NV uint(SEISMIC_DIM_NV)
#define RECURRENT_W uint(SEISMIC_DIM_W)
#define RECURRENT_C uint(SEISMIC_DIM_C)
#define RECURRENT_CPL (RECURRENT_W / 32u)
#define RECURRENT_CH ((2u * RECURRENT_NK + RECURRENT_NV) * RECURRENT_W)
// Columns of the projection's gate segments.
#define RECURRENT_ALPHA (RECURRENT_CH + RECURRENT_NV * RECURRENT_W)
#define RECURRENT_BETA (RECURRENT_ALPHA + RECURRENT_NV)
// A tape row: the innovations u [NV, W], the normalized keys k [NK, W], the
// decay factors d [NV, RECURRENT_DECAYS].
#define RECURRENT_TAPE_U 0u
#define RECURRENT_TAPE_K (RECURRENT_NV * RECURRENT_W)
#define RECURRENT_TAPE_D (RECURRENT_NV * RECURRENT_W + RECURRENT_NK * RECURRENT_W)
// Rows the sequential advance convolves at once.
#define RECURRENT_SPAN 8u
// The largest short-convolution width the advance's register window holds.
#define RECURRENT_MAX_C 8u

struct recurrent_inputs {
    uint64_t projection;
    uint64_t convolution;
    uint64_t rate;
    uint64_t time_bias;
    // Owner handles of the slab-stored state arenas.
    SlabOut window;
    SlabOut delta;
    SlabOut tape;
    float epsilon;
    uint grouped;
};

recurrent_inputs recurrent_inputs_of() {
    return recurrent_inputs(SEISMIC_PTR(SEISMIC_BUFFER_PROJECTION), SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION),
        SEISMIC_PTR(SEISMIC_BUFFER_RATE), SEISMIC_PTR(SEISMIC_BUFFER_TIME_BIAS), SEISMIC_OUT_WINDOW,
        SEISMIC_OUT_DELTA, SEISMIC_OUT_TAPE,
        element_word_f32(SEISMIC_PARAM_NORM_EPSILON), SEISMIC_PARAM_GROUPED != 0ul ? 1u : 0u);
}

// One slot's rows [lo, hi), its publication row count, the version it reads
// (bank `source` advanced by its first `taped` tape rows) and its successor.
struct recurrent_slot {
    int lo;
    int hi;
    int stop;
    int source;
    int taped;
    int target;
};

recurrent_slot recurrent_slot_of(uint64_t slot) {
    const uint64_t segments = SEISMIC_PTR(SEISMIC_BUFFER_SEGMENTS);
    return recurrent_slot(element_i32_index(segments, slot * SEISMIC_SEGMENTS_STRIDE_0),
        element_i32_index(segments, slot * SEISMIC_SEGMENTS_STRIDE_0 + SEISMIC_SEGMENTS_STRIDE_1),
        element_i32_index(SEISMIC_PTR(SEISMIC_BUFFER_STOP), slot * SEISMIC_STOP_STRIDE_0),
        element_i32_index(SEISMIC_PTR(SEISMIC_BUFFER_PREVIOUS_BANK), slot * SEISMIC_PREVIOUS_BANK_STRIDE_0),
        element_i32_index(SEISMIC_PTR(SEISMIC_BUFFER_PREVIOUS_TAPE), slot * SEISMIC_PREVIOUS_TAPE_STRIDE_0),
        element_i32_index(SEISMIC_PTR(SEISMIC_BUFFER_FOLLOWING_BANK), slot * SEISMIC_FOLLOWING_BANK_STRIDE_0));
}

// Rows the slot records in its successor's tape: those after the stop row, at
// most T.
int recurrent_tape_rows(recurrent_slot slot) {
    return min(int(SEISMIC_DIM_T), slot.hi - slot.lo - slot.stop);
}

// Tape row `entry` of `bank`.
Out recurrent_tape_row(recurrent_inputs in_, int bank, int entry) {
    return out_offset(versions_out_bank(in_.tape, bank, SEISMIC_TAPE_STRIDE_0),
        uint64_t(entry) * SEISMIC_TAPE_STRIDE_1);
}

// The one value head of each key head that records the key in a tape row.
bool recurrent_records_key(recurrent_inputs in_, uint head) {
    return in_.grouped != 0u ? head % (RECURRENT_NV / RECURRENT_NK) == 0u : head < RECURRENT_NK;
}

// Element (row, value head, state row) of the raw outputs, an [M, NV, W]
// scratch in A.
uint64_t recurrent_raw_index(uint64_t row, uint head, uint state_row) {
    return (row * RECURRENT_NV + head) * RECURRENT_W + state_row;
}

float recurrent_projection(recurrent_inputs in_, uint64_t row, uint64_t column) {
    return element_at(ACTIVATION_A, in_.projection, row * SEISMIC_PROJECTION_STRIDE_0 + column);
}

Out recurrent_window_at(recurrent_inputs in_, int bank, int tap, uint64_t channel) {
    return out_offset(versions_out_bank(in_.window, bank, SEISMIC_WINDOW_STRIDE_0),
        uint64_t(tap) * SEISMIC_WINDOW_STRIDE_1 + channel);
}

// State row `state_row` of value head `head` in `bank`: W contiguous floats.
Out recurrent_state_row(recurrent_inputs in_, int bank, uint head, uint state_row) {
    return out_offset(versions_out_bank(in_.delta, bank, SEISMIC_DELTA_STRIDE_0),
        uint64_t(head) * SEISMIC_DELTA_STRIDE_1 + uint64_t(state_row) * SEISMIC_DELTA_STRIDE_2);
}

// The key head of value head `head`.
uint recurrent_key_head(recurrent_inputs in_, uint head) {
    return in_.grouped != 0u ? head * RECURRENT_NK / RECURRENT_NV : head % RECURRENT_NK;
}

// beta = sigmoid(b) and the decay exp(log_decay), log_decay =
// rate * softplus(alpha + time_bias).
void recurrent_gates(recurrent_inputs in_, uint64_t row, uint head, out float beta, out float log_decay, out float decay) {
    const float alpha = recurrent_projection(in_, row, RECURRENT_ALPHA + head);
    const float beta_input = recurrent_projection(in_, row, RECURRENT_BETA + head);
    const float shifted = alpha + element_f32_at(in_.time_bias + uint64_t(head) * SEISMIC_TIME_BIAS_STRIDE_0 * 4ul);
    const float softplus = max(shifted, 0.0) + log(1.0 + exp(-abs(shifted)));
    log_decay = element_f32_at(in_.rate + uint64_t(head) * SEISMIC_RATE_STRIDE_0 * 4ul) * softplus;
    beta = seismic_div_rn(1.0, 1.0 + exp(-beta_input));
    decay = exp(log_decay);
}

// The rule's gates, which the version load, the advance and the gating read:
// RECURRENT_DECAYS decay factors per value head and row (1u: the head's one
// decay scales every key column; RECURRENT_W: one per key column), a tape row
// recording as many per value head; `recurrent_row_gates`, the decay factor of
// a row's key channel `channel` (ignored for one decay) and, for channel 0,
// beta; and `recurrent_gate_input`, z at column RECURRENT_GATE_FIRST +
// head * W + i of a row. A rule's library defines RECURRENT_DECAYS and
// RECURRENT_GATE_FIRST before it includes this file and the two functions
// after it (Kimi's: `kimi.glsl`); Gated DeltaNet's, columns of the projection
// row (`recurrent_gates`), are the default.
#ifndef RECURRENT_DECAYS
#define RECURRENT_DECAYS 1u
#define RECURRENT_STATIC_DECAYS 1
#define RECURRENT_GATE_FIRST RECURRENT_CH

void recurrent_row_gates(recurrent_inputs in_, uint64_t row, uint head, uint channel, out float beta,
    out float decay) {
    float log_decay;
    recurrent_gates(in_, row, head, beta, log_decay, decay);
}

float recurrent_gate_input(recurrent_inputs in_, uint64_t row, uint64_t column) {
    return recurrent_projection(in_, row, column);
}

void recurrent_gate_input8(recurrent_inputs in_, uint64_t row, uint64_t column, out vec4 even, out vec4 odd) {
    const uint64_t index = row * SEISMIC_PROJECTION_STRIDE_0 + column;
    if (((in_.projection + index * uint64_t(ELEMENT_BYTES(ACTIVATION_A))) & 15ul) == 0ul) {
        element_load8(ACTIVATION_A, in_.projection, index, even, odd);
    } else {
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            even[j] = recurrent_projection(in_, row, column + 2ul * j);
            odd[j] = recurrent_projection(in_, row, column + 2ul * j + 1ul);
        }
    }
}
#else
void recurrent_row_gates(recurrent_inputs in_, uint64_t row, uint head, uint channel, out float beta,
    out float decay);
float recurrent_gate_input(recurrent_inputs in_, uint64_t row, uint64_t column);

void recurrent_gate_input8(recurrent_inputs in_, uint64_t row, uint64_t column, out vec4 even, out vec4 odd) {
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        even[j] = recurrent_gate_input(in_, row, column + 2ul * j);
        odd[j] = recurrent_gate_input(in_, row, column + 2ul * j + 1ul);
    }
}
#endif

// The decay of state column `column` among a value head's RECURRENT_DECAYS.
#define RECURRENT_DECAY_COLUMN(column) (RECURRENT_DECAYS == 1u ? 0u : (column))

// The element of a tape row holding the decay factor of state column
// `column` of value head `head`.
uint64_t recurrent_tape_factor(uint head, uint column) {
    return uint64_t(RECURRENT_TAPE_D + head * RECURRENT_DECAYS + RECURRENT_DECAY_COLUMN(column));
}

// Raw input row `position` (slot-local) of a channel: the source version's
// window rows before the slot, the projection after.
float recurrent_raw_input(recurrent_inputs in_, recurrent_slot slot, int position, uint channel) {
    if (position < 0)
        return out_at(recurrent_window_at(in_, slot.source,
            slot.taped + int(RECURRENT_C) - 1 + position, channel), 0ul);
    return recurrent_projection(in_, uint64_t(slot.lo + position), channel);
}

// Publish the slot's successor window: the C - 1 raw rows before the
// publication row, then the raw rows of its tape. `part` of `parts`
// cooperating workgroups writes an even share in 16-byte chunks.
void recurrent_publish_window(recurrent_inputs in_, recurrent_slot slot, uint part, uint parts) {
    const uint vec = 16u / ELEMENT_BYTES(ACTIVATION_A);
    const uint ch_vecs = RECURRENT_CH / vec;
    const uint total = (RECURRENT_C - 1u + uint(recurrent_tape_rows(slot))) * ch_vecs;
    const uint per = (total + parts - 1u) / parts;
    const uint first = part * per;
    const uint last = min(total, first + per);
    const Out source_bank = versions_out_bank(in_.window, slot.source, SEISMIC_WINDOW_STRIDE_0);
    const Out target_bank = versions_out_bank(in_.window, slot.target, SEISMIC_WINDOW_STRIDE_0);
    // Strided: `chunk_scan` reaches `chunk_sequential_rows`' shuffle through
    // `chunk_scan_rows`, whose piece loop may (as formation sees it) take no
    // trip and so cross no barrier. Spread by `SEISMIC_THREAD`: the state the
    // caller's subgroups reduce is read from the arenas these stores write.
    seismic_strided_from(uint, index, first, SEISMIC_THREAD, last, gl_WorkGroupSize.x) {
        const int row = int(index / ch_vecs);
        const uint channel = (index % ch_vecs) * vec;
        const int position = slot.stop + row - (int(RECURRENT_C) - 1);
        const Out target = out_offset(target_bank, uint64_t(row) * SEISMIC_WINDOW_STRIDE_1 + channel);
        if (position < 0)
            out_move_stored(target, 0ul,
                out_offset(source_bank, uint64_t(slot.taped + int(RECURRENT_C) - 1 + position) * SEISMIC_WINDOW_STRIDE_1 + channel),
                0ul, uint64_t(vec));
        else
            out_copy_stored(target, 0ul, in_.projection,
                uint64_t(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0 + channel, uint64_t(vec));
    }
}

// A subgroup's `rows` state rows in the sequential layout: lane l holds
// columns [l W / 32, (l + 1) W / 32) of each (at most 4 rows, up to 8 columns
// per lane -> W <= 256). Stored as `vec4` structs rather than `Function`-class
// arrays so Windows `AMD_PROPRIETARY` LLPC (`inline_calls = false`) never sees
// a dynamic `OpAccessChain` into a `Function` array (#500, #716).
#define RECURRENT_MAX_ROWS 4

struct recurrent_lane_vec {
    vec4 a;
    vec4 b;
};

struct recurrent_state {
    recurrent_lane_vec r0;
    recurrent_lane_vec r1;
    recurrent_lane_vec r2;
    recurrent_lane_vec r3;
};

recurrent_lane_vec recurrent_lane_zero() {
    return recurrent_lane_vec(vec4(0.0), vec4(0.0));
}

recurrent_state recurrent_state_zero() {
    return recurrent_state(recurrent_lane_zero(), recurrent_lane_zero(), recurrent_lane_zero(), recurrent_lane_zero());
}

float recurrent_vec4_get(vec4 v, uint i) {
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

float recurrent_vec8_get(vec4 a, vec4 b, uint i) {
    return i < 4u ? recurrent_vec4_get(a, i) : recurrent_vec4_get(b, i - 4u);
}

float recurrent_vec16_get(vec4 v0, vec4 v1, vec4 v2, vec4 v3, uint i) {
    return i < 8u ? recurrent_vec8_get(v0, v1, i) : recurrent_vec8_get(v2, v3, i - 8u);
}

void recurrent_lane_set(inout recurrent_lane_vec v, uint c, float val) {
    if (c == 0u) v.a.x = val;
    else if (c == 1u) v.a.y = val;
    else if (c == 2u) v.a.z = val;
    else if (c == 3u) v.a.w = val;
    else if (c == 4u) v.b.x = val;
    else if (c == 5u) v.b.y = val;
    else if (c == 6u) v.b.z = val;
    else v.b.w = val;
}

recurrent_lane_vec recurrent_lane_load(Stored row, uint64_t col0) {
    if (RECURRENT_CPL == 4u)
        return recurrent_lane_vec(stored_load4(row, col0), vec4(0.0));
    if (RECURRENT_CPL == 8u)
        return recurrent_lane_vec(stored_load4(row, col0), stored_load4(row, col0 + 4ul));
    recurrent_lane_vec v = recurrent_lane_zero();
    if (0u < RECURRENT_CPL) v.a.x = stored_at(row, col0 + 0ul);
    if (1u < RECURRENT_CPL) v.a.y = stored_at(row, col0 + 1ul);
    if (2u < RECURRENT_CPL) v.a.z = stored_at(row, col0 + 2ul);
    if (3u < RECURRENT_CPL) v.a.w = stored_at(row, col0 + 3ul);
    if (4u < RECURRENT_CPL) v.b.x = stored_at(row, col0 + 4ul);
    if (5u < RECURRENT_CPL) v.b.y = stored_at(row, col0 + 5ul);
    if (6u < RECURRENT_CPL) v.b.z = stored_at(row, col0 + 6ul);
    if (7u < RECURRENT_CPL) v.b.w = stored_at(row, col0 + 7ul);
    return v;
}

void recurrent_lane_store(Out row, uint64_t col0, recurrent_lane_vec v) {
    if (RECURRENT_CPL == 4u) {
        out_put4(row, col0, v.a);
    } else if (RECURRENT_CPL == 8u) {
        out_put4(row, col0, v.a);
        out_put4(row, col0 + 4ul, v.b);
    } else {
        if (0u < RECURRENT_CPL) out_put(row, col0 + 0ul, v.a.x);
        if (1u < RECURRENT_CPL) out_put(row, col0 + 1ul, v.a.y);
        if (2u < RECURRENT_CPL) out_put(row, col0 + 2ul, v.a.z);
        if (3u < RECURRENT_CPL) out_put(row, col0 + 3ul, v.a.w);
        if (4u < RECURRENT_CPL) out_put(row, col0 + 4ul, v.b.x);
        if (5u < RECURRENT_CPL) out_put(row, col0 + 5ul, v.b.y);
        if (6u < RECURRENT_CPL) out_put(row, col0 + 6ul, v.b.z);
        if (7u < RECURRENT_CPL) out_put(row, col0 + 7ul, v.b.w);
    }
}

recurrent_lane_vec recurrent_lane_fma(float u, recurrent_lane_vec k, recurrent_lane_vec s, recurrent_lane_vec f) {
    recurrent_lane_vec o;
    o.a = vec4(
        seismic_fma_rn(u, k.a.x, s.a.x * f.a.x),
        seismic_fma_rn(u, k.a.y, s.a.y * f.a.y),
        seismic_fma_rn(u, k.a.z, s.a.z * f.a.z),
        seismic_fma_rn(u, k.a.w, s.a.w * f.a.w));
    if (RECURRENT_CPL > 4u) {
        o.b = vec4(
            seismic_fma_rn(u, k.b.x, s.b.x * f.b.x),
            seismic_fma_rn(u, k.b.y, s.b.y * f.b.y),
            seismic_fma_rn(u, k.b.z, s.b.z * f.b.z),
            seismic_fma_rn(u, k.b.w, s.b.w * f.b.w));
    } else {
        o.b = vec4(0.0);
    }
    return o;
}

float recurrent_lane_dot_scaled(recurrent_lane_vec s, recurrent_lane_vec f, recurrent_lane_vec k) {
    float sum = 0.0;
    if (0u < RECURRENT_CPL) sum = seismic_fma_rn(s.a.x * f.a.x, k.a.x, sum);
    if (1u < RECURRENT_CPL) sum = seismic_fma_rn(s.a.y * f.a.y, k.a.y, sum);
    if (2u < RECURRENT_CPL) sum = seismic_fma_rn(s.a.z * f.a.z, k.a.z, sum);
    if (3u < RECURRENT_CPL) sum = seismic_fma_rn(s.a.w * f.a.w, k.a.w, sum);
    if (4u < RECURRENT_CPL) sum = seismic_fma_rn(s.b.x * f.b.x, k.b.x, sum);
    if (5u < RECURRENT_CPL) sum = seismic_fma_rn(s.b.y * f.b.y, k.b.y, sum);
    if (6u < RECURRENT_CPL) sum = seismic_fma_rn(s.b.z * f.b.z, k.b.z, sum);
    if (7u < RECURRENT_CPL) sum = seismic_fma_rn(s.b.w * f.b.w, k.b.w, sum);
    return sum;
}

float recurrent_lane_dot(recurrent_lane_vec a, recurrent_lane_vec b) {
    float sum = 0.0;
    if (0u < RECURRENT_CPL) sum = seismic_fma_rn(a.a.x, b.a.x, sum);
    if (1u < RECURRENT_CPL) sum = seismic_fma_rn(a.a.y, b.a.y, sum);
    if (2u < RECURRENT_CPL) sum = seismic_fma_rn(a.a.z, b.a.z, sum);
    if (3u < RECURRENT_CPL) sum = seismic_fma_rn(a.a.w, b.a.w, sum);
    if (4u < RECURRENT_CPL) sum = seismic_fma_rn(a.b.x, b.b.x, sum);
    if (5u < RECURRENT_CPL) sum = seismic_fma_rn(a.b.y, b.b.y, sum);
    if (6u < RECURRENT_CPL) sum = seismic_fma_rn(a.b.z, b.b.z, sum);
    if (7u < RECURRENT_CPL) sum = seismic_fma_rn(a.b.w, b.b.w, sum);
    return sum;
}

recurrent_lane_vec recurrent_lane_load_shared(uint base) {
    recurrent_lane_vec v = recurrent_lane_zero();
    if (0u < RECURRENT_CPL) v.a.x = seismic_shared_f32[base + 0u];
    if (1u < RECURRENT_CPL) v.a.y = seismic_shared_f32[base + 1u];
    if (2u < RECURRENT_CPL) v.a.z = seismic_shared_f32[base + 2u];
    if (3u < RECURRENT_CPL) v.a.w = seismic_shared_f32[base + 3u];
    if (4u < RECURRENT_CPL) v.b.x = seismic_shared_f32[base + 4u];
    if (5u < RECURRENT_CPL) v.b.y = seismic_shared_f32[base + 5u];
    if (6u < RECURRENT_CPL) v.b.z = seismic_shared_f32[base + 6u];
    if (7u < RECURRENT_CPL) v.b.w = seismic_shared_f32[base + 7u];
    return v;
}

void recurrent_load_rows(recurrent_inputs in_, const uint rows, int bank, uint head, uint first_row,
    out recurrent_state state) {
    const uint64_t col0 = uint64_t(SEISMIC_LANE * RECURRENT_CPL);
    state = recurrent_state_zero();
    if (0u < rows) state.r0 = recurrent_lane_load(out_stored(recurrent_state_row(in_, bank, head, first_row + 0u), 0ul), col0);
    if (1u < rows) state.r1 = recurrent_lane_load(out_stored(recurrent_state_row(in_, bank, head, first_row + 1u), 0ul), col0);
    if (2u < rows) state.r2 = recurrent_lane_load(out_stored(recurrent_state_row(in_, bank, head, first_row + 2u), 0ul), col0);
    if (3u < rows) state.r3 = recurrent_lane_load(out_stored(recurrent_state_row(in_, bank, head, first_row + 3u), 0ul), col0);
}

void recurrent_store_rows(recurrent_inputs in_, const uint rows, int bank, uint head, uint first_row,
    recurrent_state state) {
    const uint64_t col0 = uint64_t(SEISMIC_LANE * RECURRENT_CPL);
    if (0u < rows) recurrent_lane_store(recurrent_state_row(in_, bank, head, first_row + 0u), col0, state.r0);
    if (1u < rows) recurrent_lane_store(recurrent_state_row(in_, bank, head, first_row + 1u), col0, state.r1);
    if (2u < rows) recurrent_lane_store(recurrent_state_row(in_, bank, head, first_row + 2u), col0, state.r2);
    if (3u < rows) recurrent_lane_store(recurrent_state_row(in_, bank, head, first_row + 3u), col0, state.r3);
}

// A subgroup's `rows` rows of the slot's source version: the bank's state
// advanced by its first `taped` tape rows with the step's update, so the bits
// equal a run that published after those rows.
void recurrent_load_version(recurrent_inputs in_, recurrent_slot slot, const uint rows, uint head, uint first_row,
    out recurrent_state state) {
    recurrent_load_rows(in_, rows, slot.source, head, first_row, state);
    const uint lane = SEISMIC_LANE;
    const uint key = recurrent_key_head(in_, head);
    for (int entry = 0; entry < slot.taped; ++entry) {
        const Stored tape = out_stored(recurrent_tape_row(in_, slot.source, entry), 0ul);
        recurrent_lane_vec factor;
        if (RECURRENT_DECAYS == 1u) {
            const float f = stored_at(tape, recurrent_tape_factor(head, 0u));
            factor = recurrent_lane_vec(vec4(f), vec4(f));
        } else {
            factor = recurrent_lane_load(tape, recurrent_tape_factor(head, lane * RECURRENT_CPL));
        }
        const recurrent_lane_vec k = recurrent_lane_load(tape, uint64_t(RECURRENT_TAPE_K + key * RECURRENT_W + lane * RECURRENT_CPL));
        const uint64_t u_base = uint64_t(RECURRENT_TAPE_U + head * RECURRENT_W + first_row);
        const vec4 u_vec = rows == 4u ? stored_load4(tape, u_base) : vec4(0.0);
        if (0u < rows) state.r0 = recurrent_lane_fma(rows == 4u ? u_vec.x : stored_at(tape, u_base + 0ul), k, state.r0, factor);
        if (1u < rows) state.r1 = recurrent_lane_fma(rows == 4u ? u_vec.y : stored_at(tape, u_base + 1ul), k, state.r1, factor);
        if (2u < rows) state.r2 = recurrent_lane_fma(rows == 4u ? u_vec.z : stored_at(tape, u_base + 2ul), k, state.r2, factor);
        if (3u < rows) state.r3 = recurrent_lane_fma(rows == 4u ? u_vec.w : stored_at(tape, u_base + 3ul), k, state.r3, factor);
    }
}

// Helper for convolving one channel across `count <= RECURRENT_SPAN` rows into
// `seismic_shared_f32` without any `Function`-class arrays.
void recurrent_convolve_channel(recurrent_inputs in_, recurrent_slot slot, int first, int count, uint prepared_width,
    uint index, uint channel) {
    const uint C = RECURRENT_C;
    vec4 w0 = vec4(0.0), w1 = vec4(0.0);
    if (0u < C) w0.x = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 0ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (1u < C) w0.y = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 1ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (2u < C) w0.z = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 2ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (3u < C) w0.w = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 3ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (4u < C) w1.x = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 4ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (5u < C) w1.y = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 5ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (6u < C) w1.z = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 6ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    if (7u < C) w1.w = element_f32_at(in_.convolution + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + 7ul * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
    const int local = first - slot.lo;
    const uint n_in = uint(count) + C - 1u;
    vec4 in0 = vec4(0.0), in1 = vec4(0.0), in2 = vec4(0.0), in3 = vec4(0.0);
#define REC_CONV_IN(IDX, COMP) \
    if ((IDX) < n_in) COMP = recurrent_raw_input(in_, slot, local + int(IDX) - (int(C) - 1), channel);
    REC_CONV_IN(0u, in0.x) REC_CONV_IN(1u, in0.y) REC_CONV_IN(2u, in0.z) REC_CONV_IN(3u, in0.w)
    REC_CONV_IN(4u, in1.x) REC_CONV_IN(5u, in1.y) REC_CONV_IN(6u, in1.z) REC_CONV_IN(7u, in1.w)
    REC_CONV_IN(8u, in2.x) REC_CONV_IN(9u, in2.y) REC_CONV_IN(10u, in2.z) REC_CONV_IN(11u, in2.w)
    REC_CONV_IN(12u, in3.x) REC_CONV_IN(13u, in3.y) REC_CONV_IN(14u, in3.z)
#undef REC_CONV_IN
    const float w_last = recurrent_vec8_get(w0, w1, C - 1u);
    for (uint r = 0u; r < uint(count); ++r) {
        float sum = w_last * recurrent_vec16_get(in0, in1, in2, in3, r + C - 1u);
        if (0u + 1u < C) sum = seismic_fma_rn(w0.x, recurrent_vec16_get(in0, in1, in2, in3, r + 0u), sum);
        if (1u + 1u < C) sum = seismic_fma_rn(w0.y, recurrent_vec16_get(in0, in1, in2, in3, r + 1u), sum);
        if (2u + 1u < C) sum = seismic_fma_rn(w0.z, recurrent_vec16_get(in0, in1, in2, in3, r + 2u), sum);
        if (3u + 1u < C) sum = seismic_fma_rn(w0.w, recurrent_vec16_get(in0, in1, in2, in3, r + 3u), sum);
        if (4u + 1u < C) sum = seismic_fma_rn(w1.x, recurrent_vec16_get(in0, in1, in2, in3, r + 4u), sum);
        if (5u + 1u < C) sum = seismic_fma_rn(w1.y, recurrent_vec16_get(in0, in1, in2, in3, r + 5u), sum);
        if (6u + 1u < C) sum = seismic_fma_rn(w1.z, recurrent_vec16_get(in0, in1, in2, in3, r + 6u), sum);
        seismic_shared_f32[r * prepared_width + index] = sum;
    }
    // Keep the SiLU division loop rolled so `seismic_div_rn` (and its
    // early-return branches) is instantiated once instead of
    // `RECURRENT_SPAN` times while `state` is live (Issue #688).
    [[dont_unroll]] for (uint r = 0u; r < uint(count); ++r) {
        const uint at = r * prepared_width + index;
        const float sum = seismic_shared_f32[at];
        seismic_shared_f32[at] = seismic_div_rn(sum, 1.0 + exp(-sum));
    }
}

#define RECURRENT_ADVANCE_REM_ROW(S_LIT, ROWS_VAR, ROW_VEC, FACTOR_VAR, K_VAR, OUT_COMP) \
    if ((S_LIT) < (ROWS_VAR)) { \
        REDUCE_SUBGROUP_SUM_F32_INLINE(recurrent_lane_dot_scaled((ROW_VEC), (FACTOR_VAR), (K_VAR)), OUT_COMP); \
    }

#define RECURRENT_ADVANCE_UPD_ROW(S_LIT, ROWS_VAR, ROW_VEC, REM_COMP, OUT_COMP) \
    if ((S_LIT) < (ROWS_VAR)) { \
        const float _rau_v = seismic_shared_f32[_rar_base + 2u * _rar_W + _rar_first_row - _rar_block_row + (S_LIT)]; \
        const float _rau_res = (_rau_v - (REM_COMP)) * _rar_beta; \
        if (_rar_taping && _rar_lane == (S_LIT)) \
            out_put(_rar_entry, uint64_t(RECURRENT_TAPE_U + _rar_head * _rar_W + _rar_first_row + (S_LIT)), _rau_res); \
        ROW_VEC = recurrent_lane_fma(_rau_res, _rar_k, (ROW_VEC), _rar_factor); \
        REDUCE_SUBGROUP_SUM_F32_INLINE(recurrent_lane_dot((ROW_VEC), _rar_q), OUT_COMP); \
    }

// The row-sequential delta rule over the slot's rows from `BEGIN_ARG`.
// Expanded via macro so both `barrier()`s and every subgroup sum live directly
// in the entry function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC,
// Issues #500, #716).
#define recurrent_advance_rows(IN_ARG, SLOT_ARG, BEGIN_ARG, HEAD_ARG, BLOCK_ROW_ARG, BLOCK_ROWS_ARG, ROWS_ARG, \
    FIRST_ROW_ARG, STATE_VAR, MIXED_ARG) \
    do { \
        const recurrent_inputs _rar_in = (IN_ARG); \
        const recurrent_slot _rar_slot = (SLOT_ARG); \
        const int _rar_begin = (BEGIN_ARG); \
        const uint _rar_head = (HEAD_ARG), _rar_block_row = (BLOCK_ROW_ARG); \
        const uint _rar_block_rows = (BLOCK_ROWS_ARG), _rar_rows = (ROWS_ARG), _rar_first_row = (FIRST_ROW_ARG); \
        const uint64_t _rar_mixed = (MIXED_ARG); \
        const uint _rar_W = RECURRENT_W, _rar_CPL = RECURRENT_CPL; \
        const uint _rar_pw = 2u * _rar_W + _rar_block_rows; \
        const uint _rar_beta_at = RECURRENT_SPAN * _rar_pw; \
        const uint _rar_decay_at = _rar_beta_at + RECURRENT_SPAN; \
        const uint _rar_lane = SEISMIC_LANE, _rar_thread = SEISMIC_THREAD; \
        const uint _rar_key_row = recurrent_key_head(_rar_in, _rar_head); \
        const int _rar_publish = _rar_slot.lo + _rar_slot.stop; \
        const int _rar_taped = recurrent_tape_rows(_rar_slot); \
        const bool _rar_rec_keys = recurrent_records_key(_rar_in, _rar_head); \
        if (_rar_begin == _rar_publish) \
            recurrent_store_rows(_rar_in, _rar_rows, _rar_slot.target, _rar_head, _rar_first_row, STATE_VAR); \
        const float _rar_root = inversesqrt(float(_rar_W)); \
        for (int _rar_first = _rar_begin; _rar_first < _rar_slot.hi; _rar_first += int(RECURRENT_SPAN)) { \
            const int _rar_count = min(int(RECURRENT_SPAN), _rar_slot.hi - _rar_first); \
            for (uint _rar_idx = _rar_thread; _rar_idx < _rar_pw; _rar_idx += gl_WorkGroupSize.x) { \
                const uint _rar_ch = _rar_idx < _rar_W ? _rar_key_row * _rar_W + _rar_idx \
                    : _rar_idx < 2u * _rar_W           ? (RECURRENT_NK + _rar_key_row) * _rar_W + _rar_idx - _rar_W \
                                                       : (2u * RECURRENT_NK + _rar_head) * _rar_W + _rar_block_row + _rar_idx - 2u * _rar_W; \
                recurrent_convolve_channel(_rar_in, _rar_slot, _rar_first, _rar_count, _rar_pw, _rar_idx, _rar_ch); \
            } \
            for (uint _rar_item = _rar_thread; _rar_item < uint(_rar_count) * RECURRENT_DECAYS; _rar_item += gl_WorkGroupSize.x) { \
                const uint _rar_r = _rar_item / RECURRENT_DECAYS, _rar_ch = _rar_item % RECURRENT_DECAYS; \
                float _rar_b, _rar_d; \
                recurrent_row_gates(_rar_in, uint64_t(_rar_first) + _rar_r, _rar_head, _rar_ch, _rar_b, _rar_d); \
                seismic_shared_f32[_rar_decay_at + _rar_item] = _rar_d; \
                if (_rar_ch == 0u) \
                    seismic_shared_f32[_rar_beta_at + _rar_r] = _rar_b; \
            } \
            barrier(); \
            for (int _rar_r = 0; _rar_r < _rar_count; ++_rar_r) { \
                const int _rar_row = _rar_first + _rar_r; \
                const uint _rar_base = uint(_rar_r) * _rar_pw; \
                recurrent_lane_vec _rar_factor; \
                if (RECURRENT_DECAYS == 1u) { \
                    const float _rar_f = seismic_shared_f32[_rar_decay_at + uint(_rar_r)]; \
                    _rar_factor = recurrent_lane_vec(vec4(_rar_f), vec4(_rar_f)); \
                } else { \
                    _rar_factor = recurrent_lane_load_shared(_rar_decay_at + uint(_rar_r) * RECURRENT_DECAYS + _rar_lane * _rar_CPL); \
                } \
                recurrent_lane_vec _rar_q = recurrent_lane_load_shared(_rar_base + _rar_lane * _rar_CPL); \
                recurrent_lane_vec _rar_k = recurrent_lane_load_shared(_rar_base + _rar_W + _rar_lane * _rar_CPL); \
                float _rar_qsq_tot, _rar_ksq_tot; \
                REDUCE_SUBGROUP_SUM_F32_INLINE(recurrent_lane_dot(_rar_q, _rar_q), _rar_qsq_tot); \
                REDUCE_SUBGROUP_SUM_F32_INLINE(recurrent_lane_dot(_rar_k, _rar_k), _rar_ksq_tot); \
                const float _rar_qinv = inversesqrt(_rar_qsq_tot + _rar_in.epsilon) * _rar_root; \
                const float _rar_kinv = inversesqrt(_rar_ksq_tot + _rar_in.epsilon); \
                _rar_q = recurrent_lane_vec(_rar_q.a * _rar_qinv, _rar_q.b * _rar_qinv); \
                _rar_k = recurrent_lane_vec(_rar_k.a * _rar_kinv, _rar_k.b * _rar_kinv); \
                const float _rar_beta = seismic_shared_f32[_rar_beta_at + uint(_rar_r)]; \
                vec4 _rar_rem = vec4(0.0); \
                RECURRENT_ADVANCE_REM_ROW(0u, _rar_rows, (STATE_VAR).r0, _rar_factor, _rar_k, _rar_rem.x) \
                RECURRENT_ADVANCE_REM_ROW(1u, _rar_rows, (STATE_VAR).r1, _rar_factor, _rar_k, _rar_rem.y) \
                RECURRENT_ADVANCE_REM_ROW(2u, _rar_rows, (STATE_VAR).r2, _rar_factor, _rar_k, _rar_rem.z) \
                RECURRENT_ADVANCE_REM_ROW(3u, _rar_rows, (STATE_VAR).r3, _rar_factor, _rar_k, _rar_rem.w) \
                const bool _rar_taping = _rar_row >= _rar_publish && _rar_row - _rar_publish < _rar_taped; \
                Out _rar_entry; \
                if (_rar_taping) \
                    _rar_entry = recurrent_tape_row(_rar_in, _rar_slot.target, _rar_row - _rar_publish); \
                if (_rar_taping && _rar_first_row == 0u) { \
                    if (_rar_rec_keys) \
                        recurrent_lane_store(_rar_entry, uint64_t(RECURRENT_TAPE_K + _rar_key_row * _rar_W + _rar_lane * _rar_CPL), _rar_k); \
                    if (RECURRENT_DECAYS > 1u) \
                        recurrent_lane_store(_rar_entry, recurrent_tape_factor(_rar_head, _rar_lane * _rar_CPL), _rar_factor); \
                    else if (_rar_lane == 0u) \
                        out_put(_rar_entry, recurrent_tape_factor(_rar_head, 0u), _rar_factor.a.x); \
                } \
                vec4 _rar_out = vec4(0.0); \
                RECURRENT_ADVANCE_UPD_ROW(0u, _rar_rows, (STATE_VAR).r0, _rar_rem.x, _rar_out.x) \
                RECURRENT_ADVANCE_UPD_ROW(1u, _rar_rows, (STATE_VAR).r1, _rar_rem.y, _rar_out.y) \
                RECURRENT_ADVANCE_UPD_ROW(2u, _rar_rows, (STATE_VAR).r2, _rar_rem.z, _rar_out.z) \
                RECURRENT_ADVANCE_UPD_ROW(3u, _rar_rows, (STATE_VAR).r3, _rar_rem.w, _rar_out.w) \
                if (_rar_lane < _rar_rows) \
                    element_put(ACTIVATION_A, _rar_mixed, recurrent_raw_index(uint64_t(_rar_row), _rar_head, _rar_first_row + _rar_lane), \
                        recurrent_vec4_get(_rar_out, _rar_lane)); \
                if (_rar_row + 1 == _rar_publish) \
                    recurrent_store_rows(_rar_in, _rar_rows, _rar_slot.target, _rar_head, _rar_first_row, STATE_VAR); \
            } \
            barrier(); \
        } \
    } while (false)

// One workgroup of the sequential advance: (value head, state-row block, slot).
#define recurrent_sequential(ROWS_ARG) \
    do { \
        const recurrent_inputs _rseq_in = recurrent_inputs_of(); \
        const uint64_t _rseq_mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED); \
        const uint _rseq_head = gl_WorkGroupID.x; \
        const uint _rseq_rows = (ROWS_ARG); \
        const uint _rseq_brows = _rseq_rows * SEISMIC_SUBGROUPS; \
        const uint _rseq_brow = gl_WorkGroupID.y * _rseq_brows; \
        const uint _rseq_frow = _rseq_brow + SEISMIC_SUBGROUP * _rseq_rows; \
        const recurrent_slot _rseq_slot = recurrent_slot_of(gl_WorkGroupID.z); \
        if (_rseq_slot.lo == _rseq_slot.hi) break; \
        recurrent_state _rseq_state; \
        recurrent_load_version(_rseq_in, _rseq_slot, _rseq_rows, _rseq_head, _rseq_frow, _rseq_state); \
        recurrent_publish_window(_rseq_in, _rseq_slot, _rseq_head * gl_NumWorkGroups.y + gl_WorkGroupID.y, RECURRENT_NV * gl_NumWorkGroups.y); \
        recurrent_advance_rows(_rseq_in, _rseq_slot, _rseq_slot.lo, _rseq_head, _rseq_brow, _rseq_brows, _rseq_rows, _rseq_frow, _rseq_state, _rseq_mixed); \
    } while (false)

// ---------------------------------------------------------------------------
// Gating: the result's value (row, head, i) is
//   round_A(round_A(raw * inverse * norm[i]) * round_A(gate(z)))
// with gate the output gate of `gate_function` (`functions_output_gate`)
// with raw the stored raw output, z column RECURRENT_GATE_FIRST + head * W + i
// of the row's `recurrent_gate_input` and inverse = rsqrt(sum_head raw^2 / W + epsilon).

#define RECURRENT_NORM ELEMENT_OF(SEISMIC_RECURRENT_NORM)

// The raw output (row, head, i): stored by the advance in a slot's row, zero
// in a row no slot covers (`covered`, the first such row).
float recurrent_raw(uint64_t mixed, int covered, uint64_t row, uint head, uint i) {
    return row < uint64_t(covered) ? element_at(ACTIVATION_A, mixed, recurrent_raw_index(row, head, i)) : 0.0;
}

// The inputs of columns i..i+7 of (row, head) as (even, odd): raw outputs,
// z and the norm weights.
struct recurrent_gated8 {
    vec4 me, mo, ze, zo, ne, no;
};

recurrent_gated8 recurrent_gated_inputs8(recurrent_inputs in_, uint64_t mixed, int covered, uint64_t row, uint head,
    uint i) {
    const uint64_t z = RECURRENT_GATE_FIRST + uint64_t(head) * RECURRENT_W + i;
    const uint64_t norm = SEISMIC_PTR(SEISMIC_BUFFER_RECURRENT_NORM);
    recurrent_gated8 v;
    if (row < uint64_t(covered)) {
        const uint64_t m_idx = recurrent_raw_index(row, head, i);
        if (((mixed + m_idx * uint64_t(ELEMENT_BYTES(ACTIVATION_A))) & 15ul) == 0ul) {
            element_load8(ACTIVATION_A, mixed, m_idx, v.me, v.mo);
        } else {
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                v.me[j] = element_at(ACTIVATION_A, mixed, m_idx + 2ul * j);
                v.mo[j] = element_at(ACTIVATION_A, mixed, m_idx + 2ul * j + 1ul);
            }
        }
    } else {
        v.me = vec4(0.0);
        v.mo = vec4(0.0);
    }
    recurrent_gate_input8(in_, row, z, v.ze, v.zo);
    if (SEISMIC_RECURRENT_NORM_STRIDE_0 == 1ul
        && ((norm + uint64_t(i) * uint64_t(ELEMENT_BYTES(RECURRENT_NORM))) & 15ul) == 0ul) {
        element_load8(RECURRENT_NORM, norm, uint64_t(i), v.ne, v.no);
    } else {
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            v.ne[j] = element_at(RECURRENT_NORM, norm, uint64_t(i + 2u * j) * SEISMIC_RECURRENT_NORM_STRIDE_0);
            v.no[j] = element_at(RECURRENT_NORM, norm, uint64_t(i + 2u * j + 1u) * SEISMIC_RECURRENT_NORM_STRIDE_0);
        }
    }
    return v;
}

// The output gate of z by the entry's `gate_function` (`functions_output_gate`), rounded to A.
float recurrent_gate_rounded(float z) {
    return element_round(ACTIVATION_A, functions_output_gate(int(SEISMIC_PARAM_GATE_FUNCTION), z));
}

// Stores the gated columns i..i+7 of (row, head) given the head's inverse.
void recurrent_store_gated8(recurrent_gated8 v, float inverse, uint64_t row, uint head, uint i) {
    const Out gated = SEISMIC_RESULT_0_OUT;
    const uint64_t at = row * SEISMIC_RESULT_0_STRIDE_0 + uint64_t(head) * SEISMIC_RESULT_0_STRIDE_1;
    const vec4 e = v.me * inverse * v.ne, o = v.mo * inverse * v.no;
    vec4 ge, go;
    [[dont_unroll]] for (uint j = 0u; j < 4u; ++j) {
        ge[j] = element_round(ACTIVATION_A, element_round(ACTIVATION_A, e[j]) * recurrent_gate_rounded(v.ze[j]));
        go[j] = element_round(ACTIVATION_A, element_round(ACTIVATION_A, o[j]) * recurrent_gate_rounded(v.zo[j]));
    }
    if (SEISMIC_RESULT_0_STRIDE_2 == 1ul && stored_aligned16(out_stored(gated, at + uint64_t(i)))) {
        out_put8(gated, at + uint64_t(i), ge, go);
    } else {
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            out_put(gated, at + uint64_t(i + 2u * j) * SEISMIC_RESULT_0_STRIDE_2, ge[j]);
            out_put(gated, at + uint64_t(i + 2u * j + 1u) * SEISMIC_RESULT_0_STRIDE_2, go[j]);
        }
    }
}

// The `gate` launch of every entry: workgroup (head, pair of rows), each
// logical subgroup gating one row's head from the raw outputs
// (`recurrent_raw`: a row no slot covers from zeros, which the advance never
// stores). A hardware subgroup whose rows are all past M leaves; a logical
// subgroup past M on a 64-lane one gates row M - 1 again and stores nothing.
// With `lanes` (the step to 8 rows), W / 8 lanes each own eight columns, sum
// their squares in column order, and a butterfly over the lanes (zeros past
// the W / 8 owners up to the next power of two) gives the head's sum: the
// order of the projection GEMV's staging. Otherwise lanes stride the columns
// and the subgroup sums them: the order of its staging launch.
// The `gate` launch of every entry: expanded via macro so all subgroup ops
// live directly in the entry function under `inline_calls = false` (#716).
#define recurrent_gate(LANES_ARG) \
    do { \
        const recurrent_inputs _rg_in = recurrent_inputs_of(); \
        const uint64_t _rg_mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED); \
        const uint _rg_head = gl_WorkGroupID.x, _rg_W = RECURRENT_W, _rg_lane = SEISMIC_LANE; \
        const uint64_t _rg_paired = uint64_t(gl_WorkGroupID.y) * 2ul + uint64_t(SEISMIC_SUBGROUP); \
        bool _rg_live; \
        if (seismic_steer(_rg_live, _rg_paired < SEISMIC_DIM_M)) { \
            const uint64_t _rg_row = _rg_live ? _rg_paired : SEISMIC_DIM_M - 1ul; \
            const int _rg_covered = versions_covered_end(); \
            const float _rg_eps = element_word_f32(SEISMIC_PARAM_EPSILON); \
            if (LANES_ARG) { \
                const uint _rg_owners = _rg_W / 8u; \
                const uint _rg_group = 1u << uint(findMSB(_rg_owners - 1u) + 1); \
                const uint _rg_i = 8u * (_rg_lane % _rg_owners); \
                const recurrent_gated8 _rg_v = recurrent_gated_inputs8(_rg_in, _rg_mixed, _rg_covered, _rg_row, _rg_head, _rg_i); \
                float _rg_sq = 0.0; \
                [[unroll]] for (uint _rg_j = 0u; _rg_j < 4u; ++_rg_j) { \
                    _rg_sq = seismic_fma_rn(_rg_v.me[_rg_j], _rg_v.me[_rg_j], _rg_sq); \
                    _rg_sq = seismic_fma_rn(_rg_v.mo[_rg_j], _rg_v.mo[_rg_j], _rg_sq); \
                } \
                _rg_sq = _rg_lane < _rg_owners ? _rg_sq : 0.0; \
                for (uint _rg_off = 1u; _rg_off < _rg_group; _rg_off <<= 1) \
                    _rg_sq += subgroupShuffleXor(_rg_sq, _rg_off); \
                if (_rg_live && _rg_lane < _rg_owners) \
                    recurrent_store_gated8(_rg_v, inversesqrt(seismic_div_rn(_rg_sq, float(_rg_W)) + _rg_eps), _rg_row, _rg_head, _rg_i); \
            } else { \
                float _rg_sq = 0.0; \
                for (uint _rg_c = 0u; _rg_c < _rg_W / 32u; ++_rg_c) { \
                    const float _rg_val = recurrent_raw(_rg_mixed, _rg_covered, _rg_row, _rg_head, _rg_lane + 32u * _rg_c); \
                    _rg_sq = seismic_fma_rn(_rg_val, _rg_val, _rg_sq); \
                } \
                REDUCE_SUBGROUP_SUM_F32_INLINE(_rg_sq, _rg_sq); \
                const float _rg_inv = inversesqrt(seismic_div_rn(_rg_sq, float(_rg_W)) + _rg_eps); \
                if (_rg_live) \
                    for (uint _rg_i = 8u * _rg_lane; _rg_i < _rg_W; _rg_i += 8u * 32u) \
                        recurrent_store_gated8(recurrent_gated_inputs8(_rg_in, _rg_mixed, _rg_covered, _rg_row, _rg_head, _rg_i), _rg_inv, _rg_row, _rg_head, _rg_i); \
            } \
        } \
    } while (false)
