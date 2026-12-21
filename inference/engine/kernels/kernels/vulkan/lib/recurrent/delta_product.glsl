// Shared device code of the Vulkan Gated DeltaProduct (GDP) entries
// (`delta_product_step`, `delta_product_chunk`; contracts in recurrent.seismic):
// slot, bank and version lookup (tape replay with single decay + P Householder
// updates), tensor addressing, clamped log-decay and P-step beta gates,
// state-arena window publication, row-sequential advance recording P-step tape
// entries, and GateBeforeNorm output gating over `recurrent_norm[NV * DV]`.
// Activation tensors are canonical in their last axis.
#include "../core/activation.glsl"
#include "../core/functions.glsl"
#include "../core/reduce.glsl"
#include "versions.glsl"

#define DP_NK uint(SEISMIC_DIM_NK)
#define DP_NV uint(SEISMIC_DIM_NV)
#define DP_DK uint(SEISMIC_DIM_DK)
#define DP_DV uint(SEISMIC_DIM_DV)
#define DP_P uint(SEISMIC_DIM_P)
#define DP_C uint(SEISMIC_DIM_C)
#define DP_CPL (DP_DK / 32u)
#define DP_CH ((1u + DP_P) * DP_NK * DP_DK + DP_P * DP_NV * DP_DV)
// Columns of the projection's gate segments (P-outer for k, v, beta).
#define DP_GATE DP_CH
#define DP_ALPHA (DP_CH + DP_NV * DP_DV)
#define DP_BETA (DP_ALPHA + DP_NV)
// A tape row: innovations u [P, NV, DV], normalized keys k [P, NK, DK],
// decay factors d [NV].
#define DP_TAPE_U 0u
#define DP_TAPE_K (DP_P * DP_NV * DP_DV)
#define DP_TAPE_D (DP_P * DP_NV * DP_DV + DP_P * DP_NK * DP_DK)
// Rows the sequential advance convolves at once (4 in WY fallback to fit
// within WY scan shared memory at P <= 4, 8 in step and WY == 0 scan).
#ifndef DP_SPAN
#define DP_SPAN 8u
#endif
// Largest short-convolution width and Householder rank supported.
#define DP_MAX_C 8
#define DP_MAX_P 4
#define DP_MAX_ROWS 4

struct dp_inputs {
    uint64_t projection;
    uint64_t convolution;
    uint64_t rate;
    uint64_t time_bias;
    SlabOut window;
    SlabOut delta;
    SlabOut tape;
    float epsilon;
    float decay_min;
    uint grouped;
};

dp_inputs dp_inputs_of() {
    return dp_inputs(SEISMIC_PTR(SEISMIC_BUFFER_PROJECTION), SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION),
        SEISMIC_PTR(SEISMIC_BUFFER_RATE), SEISMIC_PTR(SEISMIC_BUFFER_TIME_BIAS), SEISMIC_OUT_WINDOW,
        SEISMIC_OUT_DELTA, SEISMIC_OUT_TAPE, element_word_f32(SEISMIC_PARAM_NORM_EPSILON),
        element_word_f32(SEISMIC_PARAM_DECAY_MIN), SEISMIC_PARAM_GROUPED != 0ul ? 1u : 0u);
}

// Tape row `entry` of `bank`.
Out dp_tape_row(dp_inputs in_, int bank, int entry) {
    return out_offset(versions_out_bank(in_.tape, bank, SEISMIC_TAPE_STRIDE_0),
        uint64_t(entry) * SEISMIC_TAPE_STRIDE_1);
}

// The key head of value head `head`.
uint dp_key_head(dp_inputs in_, uint head) {
    return in_.grouped != 0u ? head * DP_NK / DP_NV : head % DP_NK;
}

// The one value head of each key head that records its keys in a tape row.
bool dp_records_key(dp_inputs in_, uint head) {
    return in_.grouped != 0u ? (head == 0u || dp_key_head(in_, head - 1u) != dp_key_head(in_, head)) : head < DP_NK;
}

// Element (row, value head, state row) of the raw outputs, an [M, NV, DV]
// scratch in A.
uint64_t dp_raw_index(uint64_t row, uint head, uint state_row) {
    return (row * uint64_t(DP_NV) + uint64_t(head)) * uint64_t(DP_DV) + uint64_t(state_row);
}

float dp_projection(dp_inputs in_, uint64_t row, uint64_t column) {
    return element_at(ACTIVATION_A, in_.projection, row * SEISMIC_PROJECTION_STRIDE_0 + column);
}

Out dp_window_at(dp_inputs in_, int bank, int tap, uint64_t channel) {
    return out_offset(versions_out_bank(in_.window, bank, SEISMIC_WINDOW_STRIDE_0),
        uint64_t(tap) * SEISMIC_WINDOW_STRIDE_1 + channel);
}

// State row `state_row` of value head `head` in `bank`: DK contiguous floats.
Out dp_state_row(dp_inputs in_, int bank, uint head, uint state_row) {
    return out_offset(versions_out_bank(in_.delta, bank, SEISMIC_DELTA_STRIDE_0),
        uint64_t(head) * SEISMIC_DELTA_STRIDE_1 + uint64_t(state_row) * SEISMIC_DELTA_STRIDE_2);
}

// Decay = exp(max(rate * softplus(alpha + time_bias), decay_min)) and
// beta[p] = sigmoid(beta_input[p]) for p in 0..P.
void dp_row_gates(dp_inputs in_, uint64_t row, uint head, out float decay, out float betas[DP_MAX_P]) {
    const float alpha = dp_projection(in_, row, uint64_t(DP_ALPHA) + uint64_t(head));
    const float shifted = alpha + element_f32_at(in_.time_bias + uint64_t(head) * SEISMIC_TIME_BIAS_STRIDE_0 * 4ul);
    const float softplus = max(shifted, 0.0) + log(1.0 + exp(-abs(shifted)));
    const float log_decay = max(element_f32_at(in_.rate + uint64_t(head) * SEISMIC_RATE_STRIDE_0 * 4ul) * softplus,
        in_.decay_min);
    decay = exp(log_decay);
    [[unroll]] for (uint p = 0u; p < DP_MAX_P; ++p) {
        if (p < DP_P) {
            const float b_in = dp_projection(in_, row, uint64_t(DP_BETA) + uint64_t(p * DP_NV + head));
            betas[p] = seismic_div_rn(1.0, 1.0 + exp(-b_in));
        } else {
            betas[p] = 0.0;
        }
    }
}

// Raw input row `position` (slot-local) of a channel: the source version's
// window rows before the slot, the projection after.
float dp_raw_input(dp_inputs in_, versions_slot slot, int position, uint channel) {
    if (position < 0)
        return out_at(dp_window_at(in_, slot.source, slot.taped + int(DP_C) - 1 + position, uint64_t(channel)), 0ul);
    return dp_projection(in_, uint64_t(slot.lo + position), uint64_t(channel));
}

// Publish the slot's successor window: the C - 1 raw rows before the
// publication row, then the raw rows of its tape. `part` of `parts`
// cooperating workgroups writes an even share in 16-byte chunks.
void dp_publish_window(dp_inputs in_, versions_slot slot, uint part, uint parts) {
    const uint vec = 16u / ELEMENT_BYTES(ACTIVATION_A);
    const uint ch_vecs = DP_CH / vec;
    const uint total = (DP_C - 1u + uint(versions_tape_rows(slot, int(SEISMIC_DIM_T)))) * ch_vecs;
    const uint per = (total + parts - 1u) / parts;
    const uint first = part * per;
    const uint last = min(total, first + per);
    const Out source_bank = versions_out_bank(in_.window, slot.source, SEISMIC_WINDOW_STRIDE_0);
    const Out target_bank = versions_out_bank(in_.window, slot.target, SEISMIC_WINDOW_STRIDE_0);
    seismic_strided_from(uint, index, first, SEISMIC_THREAD, last, gl_WorkGroupSize.x) {
        const int row = int(index / ch_vecs);
        const uint channel = (index % ch_vecs) * vec;
        const int position = slot.stop + row - (int(DP_C) - 1);
        const Out target = out_offset(target_bank, uint64_t(row) * SEISMIC_WINDOW_STRIDE_1 + uint64_t(channel));
        if (position < 0)
            out_move_stored(target, 0ul,
                out_offset(source_bank,
                    uint64_t(slot.taped + int(DP_C) - 1 + position) * SEISMIC_WINDOW_STRIDE_1 + uint64_t(channel)),
                0ul, uint64_t(vec));
        else
            out_copy_stored(target, 0ul, in_.projection,
                uint64_t(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0 + uint64_t(channel), uint64_t(vec));
    }
}

void dp_load_rows(dp_inputs in_, const uint rows, int bank, uint head, uint first_row,
    out float state[DP_MAX_ROWS][DP_CPL]) {
    const uint lane = SEISMIC_LANE;
    [[unroll]] for (uint r = 0u; r < DP_MAX_ROWS; ++r) {
        if (r < rows) {
            const Stored row = out_stored(dp_state_row(in_, bank, head, first_row + r), 0ul);
            if (DP_CPL % 4u == 0u) {
                [[unroll]] for (uint c = 0u; c + 3u < DP_CPL; c += 4u) {
                    const vec4 v = stored_load4(row, uint64_t(lane * DP_CPL + c));
                    state[r][c] = v.x;
                    state[r][c + 1u] = v.y;
                    state[r][c + 2u] = v.z;
                    state[r][c + 3u] = v.w;
                }
            } else {
                [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                    state[r][c] = stored_at(row, uint64_t(lane * DP_CPL + c));
            }
        }
    }
}

void dp_store_rows(dp_inputs in_, const uint rows, int bank, uint head, uint first_row,
    float state[DP_MAX_ROWS][DP_CPL]) {
    const uint lane = SEISMIC_LANE;
    [[unroll]] for (uint r = 0u; r < DP_MAX_ROWS; ++r) {
        if (r < rows) {
            const Out row = dp_state_row(in_, bank, head, first_row + r);
            if (DP_CPL % 4u == 0u) {
                [[unroll]] for (uint c = 0u; c + 3u < DP_CPL; c += 4u)
                    out_put4(row, uint64_t(lane * DP_CPL + c),
                        vec4(state[r][c], state[r][c + 1u], state[r][c + 2u], state[r][c + 3u]));
            } else {
                [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                    out_put(row, uint64_t(lane * DP_CPL + c), state[r][c]);
            }
        }
    }
}

// A subgroup's `rows` rows of the slot's source version: the bank's state
// advanced by its first `taped` tape rows (decay once, then P rank-1 updates).
void dp_load_version(dp_inputs in_, versions_slot slot, const uint rows, uint head, uint first_row,
    out float state[DP_MAX_ROWS][DP_CPL]) {
    dp_load_rows(in_, rows, slot.source, head, first_row, state);
    const uint lane = SEISMIC_LANE;
    const uint key = dp_key_head(in_, head);
    for (int entry = 0; entry < slot.taped; ++entry) {
        const Stored tape = out_stored(dp_tape_row(in_, slot.source, entry), 0ul);
        const float factor = stored_at(tape, uint64_t(DP_TAPE_D + head));
        [[unroll]] for (uint s = 0u; s < DP_MAX_ROWS; ++s) {
            if (s < rows) {
                [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                    state[s][c] *= factor;
            }
        }
        [[unroll]] for (uint p = 0u; p < DP_MAX_P; ++p) {
            if (p < DP_P) {
                float k[DP_CPL];
                const uint64_t k_base = uint64_t(DP_TAPE_K + (p * DP_NK + key) * DP_DK + lane * DP_CPL);
                if (DP_CPL % 4u == 0u) {
                    [[unroll]] for (uint c = 0u; c + 3u < DP_CPL; c += 4u) {
                        const vec4 v = stored_load4(tape, k_base + uint64_t(c));
                        k[c] = v.x;
                        k[c + 1u] = v.y;
                        k[c + 2u] = v.z;
                        k[c + 3u] = v.w;
                    }
                } else {
                    [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                        k[c] = stored_at(tape, k_base + uint64_t(c));
                }
                const uint64_t u_base = uint64_t(DP_TAPE_U + (p * DP_NV + head) * DP_DV + first_row);
                const vec4 u_vec = rows == 4u ? stored_load4(tape, u_base) : vec4(0.0);
                [[unroll]] for (uint s = 0u; s < DP_MAX_ROWS; ++s) {
                    if (s < rows) {
                        const float u = rows == 4u ? u_vec[s] : stored_at(tape, u_base + uint64_t(s));
                        [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                            state[s][c] = seismic_fma_rn(u, k[c], state[s][c]);
                    }
                }
            }
        }
    }
}

// Row-sequential GDP advance over the slot's rows from `begin`.
// Shared floats:
//   prepared [DP_SPAN][(1 + P) * DK + P * block_rows]
//   decay    [DP_SPAN]
//   beta     [DP_SPAN][P]
void dp_advance_rows(dp_inputs in_, versions_slot slot, int begin, uint head, uint block_row,
    const uint block_rows, const uint rows, uint first_row, inout float state[DP_MAX_ROWS][DP_CPL],
    uint64_t mixed) {
    const uint DK = DP_DK, C = DP_C, CPL = DP_CPL;
    const uint qk_width = (1u + DP_P) * DK;
    const uint prepared_width = qk_width + DP_P * block_rows;
    const uint decay_at = DP_SPAN * prepared_width;
    const uint beta_at = decay_at + DP_SPAN;
    const uint lane = SEISMIC_LANE, thread = SEISMIC_THREAD;
    const uint key_row = dp_key_head(in_, head);
    const int publish = slot.lo + slot.stop;
    const int taped = versions_tape_rows(slot, int(SEISMIC_DIM_T));
    const bool records_keys = dp_records_key(in_, head);
    if (begin == publish)
        dp_store_rows(in_, rows, slot.target, head, first_row, state);

    const float root = inversesqrt(float(DK));
    for (int first = begin; first < slot.hi; first += int(DP_SPAN)) {
        const int count = min(int(DP_SPAN), slot.hi - first);
        for (uint index = thread; index < prepared_width; index += gl_WorkGroupSize.x) {
            uint channel;
            if (index < DK) {
                channel = key_row * DK + index;
            } else if (index < qk_width) {
                const uint off = index - DK;
                const uint p = off / DK;
                const uint col = off - p * DK;
                channel = DP_NK * DK + (p * DP_NK + key_row) * DK + col;
            } else {
                const uint off = index - qk_width;
                const uint p = off / block_rows;
                const uint r_off = off - p * block_rows;
                channel = (1u + DP_P) * DP_NK * DK + (p * DP_NV + head) * DP_DV + block_row + r_off;
            }
            float weights[DP_MAX_C];
            [[unroll]] for (uint tap = 0u; tap < DP_MAX_C; ++tap)
                if (tap < C)
                    weights[tap] = element_f32_at(in_.convolution
                        + (uint64_t(channel) * SEISMIC_CONVOLUTION_STRIDE_0
                              + uint64_t(tap) * SEISMIC_CONVOLUTION_STRIDE_1)
                            * 4ul);
            const int local = first - slot.lo;
            float inputs[DP_SPAN + DP_MAX_C - 1u];
            [[unroll]] for (uint i = 0u; i < DP_SPAN + DP_MAX_C - 1u; ++i) {
                if (i < DP_SPAN + C - 1u) {
                    const int position = local + int(i) - (int(C) - 1);
                    inputs[i] = int(i) >= count + int(C) - 1 ? 0.0 : dp_raw_input(in_, slot, position, channel);
                }
            }
            [[unroll]] for (uint r = 0u; r < DP_SPAN; ++r) {
                float sum = weights[C - 1u] * inputs[r + C - 1u];
                [[unroll]] for (uint tap = 0u; tap + 1u < DP_MAX_C; ++tap)
                    if (tap + 1u < C)
                        sum = seismic_fma_rn(weights[tap], inputs[r + tap], sum);
                seismic_shared_f32[r * prepared_width + index] = seismic_div_rn(sum, 1.0 + exp(-sum));
            }
        }
        for (uint r = thread; r < uint(count); r += gl_WorkGroupSize.x) {
            float decay;
            float betas[DP_MAX_P];
            dp_row_gates(in_, uint64_t(first) + uint64_t(r), head, decay, betas);
            seismic_shared_f32[decay_at + r] = decay;
            [[unroll]] for (uint p = 0u; p < DP_MAX_P; ++p)
                if (p < DP_P)
                    seismic_shared_f32[beta_at + r * DP_P + p] = betas[p];
        }
        barrier();

        for (int r = 0; r < count; ++r) {
            const int row = first + r;
            const uint base = uint(r) * prepared_width;
            const float factor = seismic_shared_f32[decay_at + uint(r)];
            float q[DP_CPL];
            float q_squares = 0.0;
            [[unroll]] for (uint c = 0u; c < DP_CPL; ++c) {
                q[c] = seismic_shared_f32[base + lane * CPL + c];
                q_squares = seismic_fma_rn(q[c], q[c], q_squares);
            }
            const float q_inverse = inversesqrt(seismic_subgroup_sum_f32(q_squares) + in_.epsilon) * root;
            [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                q[c] *= q_inverse;

            // Decay ONCE before the P Householder updates.
            [[unroll]] for (uint s = 0u; s < DP_MAX_ROWS; ++s) {
                if (s < rows) {
                    [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                        state[s][c] *= factor;
                }
            }

            const bool taping = row >= publish && row - publish < taped;
            Out entry;
            if (taping)
                entry = dp_tape_row(in_, slot.target, row - publish);
            if (taping && first_row == 0u && lane == 0u)
                out_put(entry, uint64_t(DP_TAPE_D + head), factor);

            [[unroll]] for (uint p = 0u; p < DP_MAX_P; ++p) {
                if (p < DP_P) {
                    float k[DP_CPL];
                    float k_squares = 0.0;
                    const uint k_off = base + (1u + p) * DK + lane * CPL;
                    [[unroll]] for (uint c = 0u; c < DP_CPL; ++c) {
                        k[c] = seismic_shared_f32[k_off + c];
                        k_squares = seismic_fma_rn(k[c], k[c], k_squares);
                    }
                    const float k_inverse = inversesqrt(seismic_subgroup_sum_f32(k_squares) + in_.epsilon);
                    [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                        k[c] *= k_inverse;

                    if (taping && first_row == 0u && records_keys) {
                        const uint64_t k_dst = uint64_t(DP_TAPE_K + (p * DP_NK + key_row) * DK + lane * CPL);
                        if (DP_CPL % 4u == 0u) {
                            [[unroll]] for (uint c = 0u; c + 3u < DP_CPL; c += 4u)
                                out_put4(entry, k_dst + uint64_t(c),
                                    vec4(k[c], k[c + 1u], k[c + 2u], k[c + 3u]));
                        } else {
                            [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                                out_put(entry, k_dst + uint64_t(c), k[c]);
                        }
                    }

                    const float beta_p = seismic_shared_f32[beta_at + uint(r) * DP_P + p];
                    const uint v_off = base + qk_width + p * block_rows + first_row - block_row;
                    [[unroll]] for (uint s = 0u; s < DP_MAX_ROWS; ++s) {
                        if (s < rows) {
                            float sum = 0.0;
                            [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                                sum = seismic_fma_rn(state[s][c], k[c], sum);
                            const float remembered = seismic_subgroup_sum_f32(sum);
                            const float v = seismic_shared_f32[v_off + s];
                            const float residual = (v - remembered) * beta_p;
                            if (taping && lane == s)
                                out_put(entry, uint64_t(DP_TAPE_U + (p * DP_NV + head) * DP_DV + first_row + s),
                                    residual);
                            [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                                state[s][c] = seismic_fma_rn(residual, k[c], state[s][c]);
                        }
                    }
                }
            }

            float outputs[DP_MAX_ROWS];
            [[unroll]] for (uint s = 0u; s < DP_MAX_ROWS; ++s) {
                if (s < rows) {
                    float sum = 0.0;
                    [[unroll]] for (uint c = 0u; c < DP_CPL; ++c)
                        sum = seismic_fma_rn(state[s][c], q[c], sum);
                    outputs[s] = seismic_subgroup_sum_f32(sum);
                }
            }
            if (lane < rows) {
                float value = outputs[0];
                [[unroll]] for (uint s = 1u; s < DP_MAX_ROWS; ++s)
                    if (s < rows && lane == s)
                        value = outputs[s];
                element_put(ACTIVATION_A, mixed, dp_raw_index(uint64_t(row), head, first_row + lane), value);
            }
            if (row + 1 == publish)
                dp_store_rows(in_, rows, slot.target, head, first_row, state);
        }
        barrier();
    }
}

void dp_sequential(const uint rows) {
    const dp_inputs in_ = dp_inputs_of();
    const uint64_t mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED);
    const uint head = gl_WorkGroupID.x;
    const uint block_rows = rows * SEISMIC_SUBGROUPS;
    const uint block_row = gl_WorkGroupID.y * block_rows;
    const uint first_row = block_row + SEISMIC_SUBGROUP * rows;
    const versions_slot slot = versions_slot_of(gl_WorkGroupID.z);
    if (slot.lo == slot.hi)
        return;
    float state[DP_MAX_ROWS][DP_CPL];
    dp_load_version(in_, slot, rows, head, first_row, state);
    dp_publish_window(in_, slot, head * gl_NumWorkGroups.y + gl_WorkGroupID.y, DP_NV * gl_NumWorkGroups.y);
    dp_advance_rows(in_, slot, slot.lo, head, block_row, block_rows, rows, first_row, state, mixed);
}

// ---------------------------------------------------------------------------
// GateBeforeNorm output gating over `recurrent_norm[NV * DV]`:
//   pre[r] = f32(A(mixed[row, head, r])) * output_gate(f32(z[row, head, r]), gate_function)
//   inv    = rsqrt(mean(pre^2) + epsilon)
//   gated  = A(pre[r] * inv * f32(recurrent_norm[head * DV + r]))

#define DP_NORM ELEMENT_OF(SEISMIC_RECURRENT_NORM)

float dp_raw(uint64_t mixed, int covered, uint64_t row, uint head, uint col) {
    return row < uint64_t(covered) ? element_at(ACTIVATION_A, mixed, dp_raw_index(row, head, col)) : 0.0;
}

void dp_gate() {
    const dp_inputs in_ = dp_inputs_of();
    const uint64_t mixed = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED);
    const uint head = gl_WorkGroupID.x, lane = SEISMIC_LANE;
    const uint64_t paired = uint64_t(gl_WorkGroupID.y) * 2ul + uint64_t(SEISMIC_SUBGROUP);
    bool live;
    if (!seismic_steer(live, paired < SEISMIC_DIM_M))
        return;
    const uint64_t row = live ? paired : SEISMIC_DIM_M - 1ul;
    const int covered = versions_covered_end();
    const float eps = element_word_f32(SEISMIC_PARAM_EPSILON);
    const int gate_fn = int(SEISMIC_PARAM_GATE_FUNCTION);
    const uint64_t norm = SEISMIC_PTR(SEISMIC_BUFFER_RECURRENT_NORM);
    const Out gated = SEISMIC_RESULT_0_OUT;
    const uint64_t at = row * SEISMIC_RESULT_0_STRIDE_0 + uint64_t(head) * SEISMIC_RESULT_0_STRIDE_1;

#if SEISMIC_STATIC_DV <= 256
    float pre[8];
    float squares = 0.0;
    [[unroll]] for (uint k = 0u; k < 8u; ++k) {
        const uint c = lane + 32u * k;
        if (c < DP_DV) {
            const float m = dp_raw(mixed, covered, row, head, c);
            const float z = dp_projection(in_, row, uint64_t(DP_GATE) + uint64_t(head) * uint64_t(DP_DV) + uint64_t(c));
            const float val = m * functions_output_gate(gate_fn, z);
            pre[k] = val;
            squares = seismic_fma_rn(val, val, squares);
        }
    }
    squares = seismic_subgroup_sum_f32(squares);
    const float inverse = inversesqrt(seismic_div_rn(squares, float(DP_DV)) + eps);
    if (live) {
        [[unroll]] for (uint k = 0u; k < 8u; ++k) {
            const uint c = lane + 32u * k;
            if (c < DP_DV) {
                const float nw = element_at(DP_NORM, norm,
                    (uint64_t(head) * uint64_t(DP_DV) + uint64_t(c)) * SEISMIC_RECURRENT_NORM_STRIDE_0);
                out_put(gated, at + uint64_t(c) * SEISMIC_RESULT_0_STRIDE_2, pre[k] * inverse * nw);
            }
        }
    }
#else
    float squares = 0.0;
    for (uint c = lane; c < DP_DV; c += 32u) {
        const float m = dp_raw(mixed, covered, row, head, c);
        const float z = dp_projection(in_, row, uint64_t(DP_GATE) + uint64_t(head) * uint64_t(DP_DV) + uint64_t(c));
        const float val = m * functions_output_gate(gate_fn, z);
        squares = seismic_fma_rn(val, val, squares);
    }
    squares = seismic_subgroup_sum_f32(squares);
    const float inverse = inversesqrt(seismic_div_rn(squares, float(DP_DV)) + eps);
    if (live) {
        for (uint c = lane; c < DP_DV; c += 32u) {
            const float m = dp_raw(mixed, covered, row, head, c);
            const float z = dp_projection(in_, row, uint64_t(DP_GATE) + uint64_t(head) * uint64_t(DP_DV) + uint64_t(c));
            const float val = m * functions_output_gate(gate_fn, z);
            const float nw = element_at(DP_NORM, norm,
                (uint64_t(head) * uint64_t(DP_DV) + uint64_t(c)) * SEISMIC_RECURRENT_NORM_STRIDE_0);
            out_put(gated, at + uint64_t(c) * SEISMIC_RESULT_0_STRIDE_2, val * inverse * nw);
        }
    }
#endif
}
