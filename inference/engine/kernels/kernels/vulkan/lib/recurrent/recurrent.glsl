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
    bool grouped;
};

recurrent_inputs recurrent_inputs_of() {
    return recurrent_inputs(SEISMIC_PTR(SEISMIC_BUFFER_PROJECTION), SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION),
        SEISMIC_PTR(SEISMIC_BUFFER_RATE), SEISMIC_PTR(SEISMIC_BUFFER_TIME_BIAS), SEISMIC_OUT_WINDOW,
        SEISMIC_OUT_DELTA, SEISMIC_OUT_TAPE,
        element_word_f32(SEISMIC_PARAM_NORM_EPSILON), SEISMIC_PARAM_GROUPED != 0ul);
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
    return in_.grouped ? head % (RECURRENT_NV / RECURRENT_NK) == 0u : head < RECURRENT_NK;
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
    return in_.grouped ? head * RECURRENT_NK / RECURRENT_NV : head % RECURRENT_NK;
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
// columns [l W / 32, (l + 1) W / 32) of each (at most 4 rows).
#define RECURRENT_MAX_ROWS 4

void recurrent_load_rows(recurrent_inputs in_, const uint rows, int bank, uint head, uint first_row,
    out float state[RECURRENT_MAX_ROWS][RECURRENT_CPL]) {
    const uint lane = SEISMIC_LANE;
    [[unroll]] for (uint r = 0u; r < RECURRENT_MAX_ROWS; ++r) {
        if (r < rows) {
            const Stored row = out_stored(recurrent_state_row(in_, bank, head, first_row + r), 0ul);
            if (RECURRENT_CPL % 4u == 0u) {
                [[unroll]] for (uint c = 0u; c + 3u < RECURRENT_CPL; c += 4u) {
                    const vec4 v = stored_load4(row, uint64_t(lane * RECURRENT_CPL + c));
                    state[r][c] = v.x;
                    state[r][c + 1u] = v.y;
                    state[r][c + 2u] = v.z;
                    state[r][c + 3u] = v.w;
                }
            } else {
                [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                    state[r][c] = stored_at(row, uint64_t(lane * RECURRENT_CPL + c));
            }
        }
    }
}

void recurrent_store_rows(recurrent_inputs in_, const uint rows, int bank, uint head, uint first_row,
    float state[RECURRENT_MAX_ROWS][RECURRENT_CPL]) {
    const uint lane = SEISMIC_LANE;
    [[unroll]] for (uint r = 0u; r < RECURRENT_MAX_ROWS; ++r) {
        if (r < rows) {
            const Out row = recurrent_state_row(in_, bank, head, first_row + r);
            if (RECURRENT_CPL % 4u == 0u) {
                [[unroll]] for (uint c = 0u; c + 3u < RECURRENT_CPL; c += 4u)
                    out_put4(row, uint64_t(lane * RECURRENT_CPL + c),
                        vec4(state[r][c], state[r][c + 1u], state[r][c + 2u], state[r][c + 3u]));
            } else {
                [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                    out_put(row, uint64_t(lane * RECURRENT_CPL + c), state[r][c]);
            }
        }
    }
}

// A subgroup's `rows` rows of the slot's source version: the bank's state
// advanced by its first `taped` tape rows with the step's update, so the bits
// equal a run that published after those rows.
void recurrent_load_version(recurrent_inputs in_, recurrent_slot slot, const uint rows, uint head, uint first_row,
    out float state[RECURRENT_MAX_ROWS][RECURRENT_CPL]) {
    recurrent_load_rows(in_, rows, slot.source, head, first_row, state);
    const uint lane = SEISMIC_LANE;
    const uint key = recurrent_key_head(in_, head);
    for (int entry = 0; entry < slot.taped; ++entry) {
        const Stored tape = out_stored(recurrent_tape_row(in_, slot.source, entry), 0ul);
        // One decay per value head is loaded once.
        float k[RECURRENT_CPL], factor[RECURRENT_CPL];
        if (RECURRENT_DECAYS == 1u) {
            const float f = stored_at(tape, recurrent_tape_factor(head, 0u));
            [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                factor[c] = f;
        } else if (RECURRENT_CPL % 4u == 0u) {
            [[unroll]] for (uint c = 0u; c + 3u < RECURRENT_CPL; c += 4u) {
                const vec4 v = stored_load4(tape, recurrent_tape_factor(head, lane * RECURRENT_CPL + c));
                factor[c] = v.x;
                factor[c + 1u] = v.y;
                factor[c + 2u] = v.z;
                factor[c + 3u] = v.w;
            }
        } else {
            [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                factor[c] = stored_at(tape, recurrent_tape_factor(head, lane * RECURRENT_CPL + c));
        }
        if (RECURRENT_CPL % 4u == 0u) {
            [[unroll]] for (uint c = 0u; c + 3u < RECURRENT_CPL; c += 4u) {
                const vec4 v = stored_load4(tape, uint64_t(RECURRENT_TAPE_K + key * RECURRENT_W + lane * RECURRENT_CPL + c));
                k[c] = v.x;
                k[c + 1u] = v.y;
                k[c + 2u] = v.z;
                k[c + 3u] = v.w;
            }
        } else {
            [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                k[c] = stored_at(tape, uint64_t(RECURRENT_TAPE_K + key * RECURRENT_W + lane * RECURRENT_CPL + c));
        }
        const uint64_t u_base = uint64_t(RECURRENT_TAPE_U + head * RECURRENT_W + first_row);
        const vec4 u_vec = rows == 4u ? stored_load4(tape, u_base) : vec4(0.0);
        [[unroll]] for (uint s = 0u; s < RECURRENT_MAX_ROWS; ++s) {
            if (s < rows) {
                const float u = rows == 4u ? u_vec[s] : stored_at(tape, u_base + uint64_t(s));
                [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                    state[s][c] = seismic_fma_rn(u, k[c], state[s][c] * factor[c]);
            }
        }
    }
}

// The row-sequential delta rule over the slot's rows from `begin` (a
// workgroup's shape never changes bits). Every invocation of the workgroup
// calls it. The workgroup owns state rows [block_row, block_row + block_rows)
// of value head `head`; each subgroup holds its `rows` rows from `first_row`
// in `state` (the state before row `begin`), advances them, writes their raw
// outputs and publishes them after the slot's first `stop` rows (at the start
// when `begin` is the publication row). Per span of up to RECURRENT_SPAN rows the
// workgroup convolves (causal depthwise conv + SiLU) the key head's q and k
// channels and the workgroup's v channels with every load in flight at once;
// each subgroup then walks the span's rows from shared memory: L2-normalized
// q (scaled by W^-1/2) and k, S <- S diag(d) + beta (v - S diag(d) k) k^T,
// output S q, with d the row's decay factors.
//
// Shared floats: prepared [SPAN][2W + block_rows], then beta [SPAN] and the
// decay factors [SPAN][RECURRENT_DECAYS].
void recurrent_advance_rows(recurrent_inputs in_, recurrent_slot slot, int begin, uint head, uint block_row,
    const uint block_rows, const uint rows, uint first_row, inout float state[RECURRENT_MAX_ROWS][RECURRENT_CPL],
    uint64_t mixed) {
    const uint W = RECURRENT_W, C = RECURRENT_C, CPL = RECURRENT_CPL;
    const uint prepared_width = 2u * W + block_rows;
    const uint beta_at = RECURRENT_SPAN * prepared_width;
    const uint decay_at = beta_at + RECURRENT_SPAN;
    // The staging is spread by `SEISMIC_THREAD`, as the subgroup sums that
    // read it need.
    const uint lane = SEISMIC_LANE, thread = SEISMIC_THREAD;
    const uint key_row = recurrent_key_head(in_, head);
    const int publish = slot.lo + slot.stop;
    const int taped = recurrent_tape_rows(slot);
    const bool records_keys = recurrent_records_key(in_, head);
    if (begin == publish)
        recurrent_store_rows(in_, rows, slot.target, head, first_row, state);

    const float root = inversesqrt(float(W));
    for (int first = begin; first < slot.hi; first += int(RECURRENT_SPAN)) {
        const int count = min(int(RECURRENT_SPAN), slot.hi - first);
        // Each channel's C - 1 earlier inputs and the span's inputs load once.
        for (uint index = thread; index < prepared_width; index += gl_WorkGroupSize.x) {
            const uint channel = index < W ? key_row * W + index
                : index < 2u * W           ? (RECURRENT_NK + key_row) * W + index - W
                                           : (2u * RECURRENT_NK + head) * W + block_row + index - 2u * W;
            float weights[RECURRENT_MAX_C];
            [[unroll]] for (uint tap = 0u; tap < RECURRENT_MAX_C; ++tap)
                if (tap < C)
                    weights[tap] = element_f32_at(in_.convolution
                        + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0 + uint64_t(tap) * SEISMIC_CONVOLUTION_STRIDE_1) * 4ul);
            const int local = first - slot.lo;  // slot-local position of the span
            float inputs[RECURRENT_SPAN + RECURRENT_MAX_C - 1u];
            [[unroll]] for (uint i = 0u; i < RECURRENT_SPAN + RECURRENT_MAX_C - 1u; ++i) {
                if (i < RECURRENT_SPAN + C - 1u) {
                    const int position = local + int(i) - (int(C) - 1);
                    inputs[i] = int(i) >= count + int(C) - 1 ? 0.0 : recurrent_raw_input(in_, slot, position, channel);
                }
            }
            [[unroll]] for (uint r = 0u; r < RECURRENT_SPAN; ++r) {
                if (int(r) < count) {
                    float sum = weights[C - 1u] * inputs[r + C - 1u];
                    [[unroll]] for (uint tap = 0u; tap + 1u < RECURRENT_MAX_C; ++tap)
                        if (tap + 1u < C)
                            sum = seismic_fma_rn(weights[tap], inputs[r + tap], sum);
                    seismic_shared_f32[r * prepared_width + index] = sum;
                }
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
        for (uint item = thread; item < uint(count) * RECURRENT_DECAYS; item += gl_WorkGroupSize.x) {
            const uint r = item / RECURRENT_DECAYS, channel = item % RECURRENT_DECAYS;
            float beta, decay;
            recurrent_row_gates(in_, uint64_t(first) + r, head, channel, beta, decay);
            seismic_shared_f32[decay_at + item] = decay;
            if (channel == 0u)
                seismic_shared_f32[beta_at + r] = beta;
        }
        barrier();

        for (int r = 0; r < count; ++r) {
            const int row = first + r;
            const uint base = uint(r) * prepared_width;
            // One decay per value head is read once.
            float q[RECURRENT_CPL], k[RECURRENT_CPL], factor[RECURRENT_CPL];
            [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                factor[c] = RECURRENT_DECAYS == 1u && c > 0u ? factor[0]
                    : seismic_shared_f32[decay_at + uint(r) * RECURRENT_DECAYS + RECURRENT_DECAY_COLUMN(lane * CPL + c)];
            float q_squares = 0.0, k_squares = 0.0;
            [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c) {
                q[c] = seismic_shared_f32[base + lane * CPL + c];
                k[c] = seismic_shared_f32[base + W + lane * CPL + c];
                q_squares = seismic_fma_rn(q[c], q[c], q_squares);
                k_squares = seismic_fma_rn(k[c], k[c], k_squares);
            }
            const float q_inverse = inversesqrt(seismic_subgroup_sum_f32(q_squares) + in_.epsilon) * root;
            const float k_inverse = inversesqrt(seismic_subgroup_sum_f32(k_squares) + in_.epsilon);
            [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c) {
                q[c] *= q_inverse;
                k[c] *= k_inverse;
            }
            const float beta = seismic_shared_f32[beta_at + uint(r)];

            float remembered[RECURRENT_MAX_ROWS];
            [[unroll]] for (uint s = 0u; s < RECURRENT_MAX_ROWS; ++s) {
                if (s < rows) {
                    float sum = 0.0;
                    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c)
                        sum = seismic_fma_rn(state[s][c] * factor[c], k[c], sum);
                    remembered[s] = seismic_subgroup_sum_f32(sum);
                }
            }
            // Rows after the stop row are recorded in the successor's tape: the
            // subgroup owning state row 0 records the decay factors (column
            // 0's alone for one decay), and the key when the head records its
            // key head's key.
            const bool taping = row >= publish && row - publish < taped;
            // The successor's tape row, addressed only when taping.
            Out entry;
            if (taping)
                entry = recurrent_tape_row(in_, slot.target, row - publish);
            if (taping && first_row == 0u) {
                if (RECURRENT_CPL % 4u == 0u) {
                    if (records_keys) {
                        [[unroll]] for (uint c = 0u; c + 3u < RECURRENT_CPL; c += 4u)
                            out_put4(entry, uint64_t(RECURRENT_TAPE_K + key_row * W + lane * CPL + c),
                                vec4(k[c], k[c + 1u], k[c + 2u], k[c + 3u]));
                    }
                    if (RECURRENT_DECAYS > 1u) {
                        [[unroll]] for (uint c = 0u; c + 3u < RECURRENT_CPL; c += 4u)
                            out_put4(entry, recurrent_tape_factor(head, lane * CPL + c),
                                vec4(factor[c], factor[c + 1u], factor[c + 2u], factor[c + 3u]));
                    } else if (lane == 0u) {
                        out_put(entry, recurrent_tape_factor(head, 0u), factor[0]);
                    }
                } else {
                    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c) {
                        if (records_keys)
                            out_put(entry, uint64_t(RECURRENT_TAPE_K + key_row * W + lane * CPL + c), k[c]);
                        if (RECURRENT_DECAYS > 1u || (c == 0u && lane == 0u))
                            out_put(entry, recurrent_tape_factor(head, lane * CPL + c), factor[c]);
                    }
                }
            }
            float outputs[RECURRENT_MAX_ROWS];
            [[unroll]] for (uint s = 0u; s < RECURRENT_MAX_ROWS; ++s) {
                if (s < rows) {
                    const float v = seismic_shared_f32[base + 2u * W + first_row - block_row + s];
                    const float residual = (v - remembered[s]) * beta;
                    if (taping && lane == s)
                        out_put(entry, uint64_t(RECURRENT_TAPE_U + head * W + first_row + s), residual);
                    float sum = 0.0;
                    [[unroll]] for (uint c = 0u; c < RECURRENT_CPL; ++c) {
                        state[s][c] = seismic_fma_rn(residual, k[c], state[s][c] * factor[c]);
                        sum = seismic_fma_rn(state[s][c], q[c], sum);
                    }
                    outputs[s] = seismic_subgroup_sum_f32(sum);
                }
            }
            if (lane < rows) {
                float value = outputs[0];
                [[unroll]] for (uint s = 1u; s < RECURRENT_MAX_ROWS; ++s)
                    if (s < rows && lane == s)
                        value = outputs[s];
                element_put(ACTIVATION_A, mixed, recurrent_raw_index(uint64_t(row), head, first_row + lane), value);
            }
            if (row + 1 == publish)
                recurrent_store_rows(in_, rows, slot.target, head, first_row, state);
        }
        barrier();
    }
}

// One workgroup of the sequential advance: (value head, state-row block,
// slot). Subgroup sg owns `rows` state rows from block_row + sg * rows.
void recurrent_sequential(const uint rows) {
    const recurrent_inputs in_ = recurrent_inputs_of();
    const uint64_t mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED);
    const uint head = gl_WorkGroupID.x;
    const uint block_rows = rows * SEISMIC_SUBGROUPS;
    const uint block_row = gl_WorkGroupID.y * block_rows;
    const uint first_row = block_row + SEISMIC_SUBGROUP * rows;
    const recurrent_slot slot = recurrent_slot_of(gl_WorkGroupID.z);
    if (slot.lo == slot.hi) return;
    float state[RECURRENT_MAX_ROWS][RECURRENT_CPL];
    recurrent_load_version(in_, slot, rows, head, first_row, state);
    recurrent_publish_window(in_, slot, head * gl_NumWorkGroups.y + gl_WorkGroupID.y, RECURRENT_NV * gl_NumWorkGroups.y);
    recurrent_advance_rows(in_, slot, slot.lo, head, block_row, block_rows, rows, first_row, state, mixed);
}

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
void recurrent_gate(const bool lanes) {
    const recurrent_inputs in_ = recurrent_inputs_of();
    const uint64_t mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED);
    const uint head = gl_WorkGroupID.x, W = RECURRENT_W, lane = SEISMIC_LANE;
    const uint64_t paired = uint64_t(gl_WorkGroupID.y) * 2ul + uint64_t(SEISMIC_SUBGROUP);
    bool live;
    if (!seismic_steer(live, paired < SEISMIC_DIM_M))
        return;
    const uint64_t row = live ? paired : SEISMIC_DIM_M - 1ul;
    const int covered = versions_covered_end();
    const float eps = element_word_f32(SEISMIC_PARAM_EPSILON);
    if (lanes) {
        // The butterfly runs over the power-of-two group of lanes holding
        // the W / 8 owners (W / 8 itself when it is a power of two). Lanes
        // past the owners read an owner's columns, so every address lies in
        // the row, but add zero and store nothing: W / 8 = 12 (W = 96) would
        // otherwise count columns 0..31 twice through lanes 12..15.
        const uint owners = W / 8u;
        const uint group = 1u << uint(findMSB(owners - 1u) + 1);
        const uint i = 8u * (lane % owners);
        const recurrent_gated8 v = recurrent_gated_inputs8(in_, mixed, covered, row, head, i);
        float squares = 0.0;
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            squares = seismic_fma_rn(v.me[j], v.me[j], squares);
            squares = seismic_fma_rn(v.mo[j], v.mo[j], squares);
        }
        squares = lane < owners ? squares : 0.0;
        for (uint offset = 1u; offset < group; offset <<= 1)
            squares += subgroupShuffleXor(squares, offset);
        if (live && lane < owners)
            recurrent_store_gated8(v, inversesqrt(seismic_div_rn(squares, float(W)) + eps), row, head, i);
        return;
    }
    // W is a multiple of 32: every lane takes W / 32 columns.
    float squares = 0.0;
    for (uint c = 0u; c < W / 32u; ++c) {
        const float v = recurrent_raw(mixed, covered, row, head, lane + 32u * c);
        squares = seismic_fma_rn(v, v, squares);
    }
    squares = seismic_subgroup_sum_f32(squares);
    const float inverse = inversesqrt(seismic_div_rn(squares, float(W)) + eps);
    if (live)
        for (uint i = 8u * lane; i < W; i += 8u * 32u)
            recurrent_store_gated8(recurrent_gated_inputs8(in_, mixed, covered, row, head, i), inverse, row, head, i);
}
