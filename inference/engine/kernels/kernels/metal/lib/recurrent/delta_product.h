// Shared pieces of the Metal Gated DeltaProduct entries (`delta_product_step`,
// `delta_product_step_convolved`, `delta_product_chunk`; contracts in
// recurrent.seismic): channel and tape indexing over rectangular [NV, DV, DK]
// state with P sequential Householder updates per token, row-sequential state
// advance, and GateBeforeNorm per-head output gating. Convolution and window
// publication live in `delta_product_convolution.h` because
// `delta_product_step_convolved` binds no window.

#include "../core/activation.h"
#include "../core/arrive.h"
#include "../core/functions.h"
#include "versions.h"

namespace delta_product {

typedef activation::Act::storage Storage;
typedef ELEMENT_OF(SEISMIC_RECURRENT_NORM) Norm;
typedef versions::Slot Slot;

#define DP_UNROLL _Pragma("clang loop unroll(full)")
#define DP_NK SEISMIC_DIM_NK
#define DP_NV SEISMIC_DIM_NV
#define DP_DK SEISMIC_DIM_DK
#define DP_DV SEISMIC_DIM_DV
#define DP_P SEISMIC_DIM_P
#define DP_CH ((1 + DP_P) * DP_NK * DP_DK + DP_P * DP_NV * DP_DV)
#define DP_SEQUENTIAL_ROWS SEISMIC_CONST_SEQUENTIAL_ROWS

// Projection / convolved channel offsets (P-outer over heads for k, v, beta).
inline ulong q_channel(ulong kh) { return kh * DP_DK; }
inline ulong k_channel(ulong p, ulong kh) { return DP_NK * DP_DK + (p * DP_NK + kh) * DP_DK; }
inline ulong v_channel(ulong p, ulong vh) { return (1 + DP_P) * DP_NK * DP_DK + (p * DP_NV + vh) * DP_DV; }
inline ulong gate_channel(ulong vh) { return DP_CH + vh * DP_DV; }
inline ulong alpha_channel(ulong vh) { return DP_CH + DP_NV * DP_DV + vh; }
inline ulong beta_channel(ulong p, ulong vh) { return DP_CH + DP_NV * DP_DV + DP_NV + p * DP_NV + vh; }

// Tape offsets: u [P, NV, DV] | k [P, NK, DK] | d [NV].
inline ulong tape_u(ulong p, ulong vh, ulong r) { return (p * DP_NV + vh) * DP_DV + r; }
inline ulong tape_k(ulong p, ulong kh, ulong c) { return DP_P * DP_NV * DP_DV + (p * DP_NK + kh) * DP_DK + c; }
inline ulong tape_d(ulong vh) { return DP_P * DP_NV * DP_DV + DP_P * DP_NK * DP_DK + vh; }

// Raw output index in `mixed` ([M, NV, DV] in A).
inline ulong raw_index(ulong row, ulong head, ulong state_row) {
    return (row * DP_NV + head) * DP_DV + state_row;
}

// Key head mapped to value head `head`.
inline ulong key_head(ulong head, constant ulong *seismic_words) {
    return SEISMIC_PARAM_GROUPED != 0 ? head * DP_NK / DP_NV : head % DP_NK;
}

// The single value head per key head that writes normalized keys into the tape.
inline bool records_key(ulong head, constant ulong *seismic_words) {
    return SEISMIC_PARAM_GROUPED != 0
        ? (head == 0 || ((head - 1) * DP_NK / DP_NV != head * DP_NK / DP_NV))
        : (head < DP_NK);
}

inline device const float *tape_view(device const slab::Table<element::F32> *tape, ulong bank_index, long entry,
    constant ulong *seismic_words) {
    return versions::bank_view(tape, bank_index, SEISMIC_TAPE_STRIDE_0, seismic_words)
        + ulong(entry) * SEISMIC_TAPE_STRIDE_1;
}

inline element::Out<element::F32> tape_row(device const slab::Table<element::F32> *tape, ulong bank_index,
    long entry, constant ulong *seismic_words) {
    return versions::bank(tape, bank_index, SEISMIC_TAPE_STRIDE_0, seismic_words)
        .offset(ulong(entry) * SEISMIC_TAPE_STRIDE_1);
}

// Clamped log decay: max(rate[vh] * softplus(alpha + time_bias[vh]), decay_min).
inline float log_decay_of(device const Storage *projection, device const float *rate, device const float *time_bias,
    ulong row, ulong vh, float decay_min, constant ulong *seismic_words) {
    const float alpha = activation::Act::load(projection[row * SEISMIC_PROJECTION_STRIDE_0 + alpha_channel(vh)]);
    const float shifted = alpha + time_bias[vh * SEISMIC_TIME_BIAS_STRIDE_0];
    const float softplus = metal::max(shifted, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(shifted)));
    return metal::max(rate[vh * SEISMIC_RATE_STRIDE_0] * softplus, decay_min);
}

// beta = sigmoid(b) for Householder substep `step` of value head `vh`.
inline float beta_of(device const Storage *projection, ulong row, ulong step, ulong vh,
    constant ulong *seismic_words) {
    const float input = activation::Act::load(projection[row * SEISMIC_PROJECTION_STRIDE_0 + beta_channel(step, vh)]);
    return 1.0f / (1.0f + metal::exp(-input));
}

// Pre-convolved q | k[0..P-1] | v[0..P-1] channels published by
// `delta_product_project_convolved` (rows `stride` apart).
struct Convolved {
    device const float *convolved;
    ulong stride;
    struct Row {
        device const float *values;
        float at(ulong channel, constant ulong *) const { return values[channel]; }
        float4 at4(ulong channel, constant ulong *) const { return element::F32::load4(values + channel); }
    };
    Row row(long row, constant ulong *) const {
        return Row{convolved + ulong(row) * stride};
    }
};

// Pre-normalized q | k[0..P-1] channels (`qk_norm`, [M, (1 + P) * NK, DK] F32),
// pre-computed (decay, beta[0..P-1]) gates (`prepared_gates`, [M, NV, 1 + P] F32),
// and convolved v channels (`convolved`, stride `convolved_stride`).
struct PreparedConvolved {
    device const float *qk_norm;
    device const float *prepared_gates;
    device const float *convolved;
    ulong convolved_stride;
};

// Contiguous vector load/store helpers.
template <uint N>
inline void load_contiguous(device const float *from, thread float (&out)[N]) {
    if constexpr (N % 4 == 0) {
        DP_UNROLL for (uint j = 0; j < N; j += 4) {
            const float4 v = element::F32::load4(from + j);
            out[j + 0] = v.x;
            out[j + 1] = v.y;
            out[j + 2] = v.z;
            out[j + 3] = v.w;
        }
        return;
    }
    DP_UNROLL for (uint j = 0; j < N; ++j) out[j] = from[j];
}

template <uint N>
inline void load_contiguous(threadgroup const float *from, thread float (&out)[N]) {
    if constexpr (N % 4 == 0) {
        DP_UNROLL for (uint j = 0; j < N; j += 4) {
            const float4 v = float4(*reinterpret_cast<threadgroup const packed_float4 *>(from + j));
            out[j + 0] = v.x;
            out[j + 1] = v.y;
            out[j + 2] = v.z;
            out[j + 3] = v.w;
        }
        return;
    }
    DP_UNROLL for (uint j = 0; j < N; ++j) out[j] = from[j];
}

template <uint N>
inline void store_contiguous(element::Out<element::F32> to, ulong index, thread const float (&values)[N]) {
    if constexpr (N % 4 == 0) {
        DP_UNROLL for (uint j = 0; j < N; j += 4) {
            to.put4(index + j, float4(values[j + 0], values[j + 1], values[j + 2], values[j + 3]));
        }
        return;
    }
    DP_UNROLL for (uint j = 0; j < N; ++j) to.put(index + j, values[j]);
}

template <uint LANE_ROWS, uint COLUMNS>
inline void load_state_rows(device const float *initial, ulong stride, thread float (&state)[LANE_ROWS][COLUMNS]) {
    if constexpr (COLUMNS % 4 == 0) {
        if (((reinterpret_cast<ulong>(initial) & 15u) == 0) && ((stride & 3u) == 0)) {
            DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                device const float *row = initial + r * stride;
                DP_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
                    const float4 v = *reinterpret_cast<device const float4 *>(row + j);
                    state[r][j + 0] = v.x;
                    state[r][j + 1] = v.y;
                    state[r][j + 2] = v.z;
                    state[r][j + 3] = v.w;
                }
            }
            return;
        }
    }
    DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
        DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) state[r][j] = initial[r * stride + j];
    }
}

template <uint LANE_ROWS, uint COLUMNS>
inline void store_state_rows(element::Out<element::F32> published, ulong stride,
    thread const float (&state)[LANE_ROWS][COLUMNS]) {
    DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
        store_contiguous(published, r * stride, state[r]);
    }
}

// L2-normalizes a q or k vector (scaled by rsqrt(DK) for q) across a simdgroup.
template <uint COLUMNS, typename Row>
inline void normalize_qk_channel(Row channels, ulong channel0, bool is_key, float epsilon, float query_scale,
    thread float (&out)[COLUMNS], constant ulong *seismic_words) {
    float squares = 0.0f;
    if constexpr (COLUMNS % 4 == 0) {
        DP_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
            const float4 v = channels.at4(channel0 + j, seismic_words);
            out[j + 0] = v.x;
            out[j + 1] = v.y;
            out[j + 2] = v.z;
            out[j + 3] = v.w;
            squares = metal::fma(v.x, v.x, squares);
            squares = metal::fma(v.y, v.y, squares);
            squares = metal::fma(v.z, v.z, squares);
            squares = metal::fma(v.w, v.w, squares);
        }
    } else {
        DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
            out[j] = channels.at(channel0 + j, seismic_words);
            squares = metal::fma(out[j], out[j], squares);
        }
    }
    const float inverse = metal::rsqrt(simd_sum(squares) + epsilon) * (is_key ? 1.0f : query_scale);
    DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) out[j] *= inverse;
}

// Loads a simdgroup's initial state rows, replays any taped updates (decay
// once, then P Householder rank-1 updates), and publishes when stop == 0.
template <uint LANE_ROWS, uint COLUMNS>
inline element::Out<element::F32> load_initial_state(device const slab::Table<element::F32> *delta,
    device const slab::Table<element::F32> *tape, Slot slot, long begin, ulong head, ulong kh, ulong row0,
    ulong first_column, thread float (&state)[LANE_ROWS][COLUMNS], constant ulong *seismic_words) {
    const long lo = slot.lo;
    const long publish = lo + slot.stop;
    const ulong lane_state = head * SEISMIC_DELTA_STRIDE_1 + row0 * SEISMIC_DELTA_STRIDE_2 + first_column;
    device const float *initial = versions::bank_view(delta, begin == lo ? slot.source : slot.target,
        SEISMIC_DELTA_STRIDE_0, seismic_words) + lane_state;
    const element::Out<element::F32> published =
        versions::bank(delta, slot.target, SEISMIC_DELTA_STRIDE_0, seismic_words).offset(lane_state);
    load_state_rows(initial, SEISMIC_DELTA_STRIDE_2, state);
    for (long entry = 0; begin == lo && entry < slot.taped; ++entry) {
        device const float *row = tape_view(tape, slot.source, entry, seismic_words);
        const float factor = row[tape_d(head)];
        DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
            DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                state[r][j] *= factor;
            }
        }
        DP_UNROLL for (uint p = 0; p < DP_P; ++p) {
            float k[COLUMNS];
            load_contiguous(row + tape_k(p, kh, first_column), k);
            DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                const float innovation = row[tape_u(p, head, row0 + r)];
                DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                    state[r][j] = metal::fma(innovation, k[j], state[r][j]);
                }
            }
        }
    }
    if (begin == lo && publish == lo) {
        store_state_rows(published, SEISMIC_DELTA_STRIDE_2, state);
    }
    return published;
}

// Staging pass for `delta_product_step_convolved` when M >= 3: L2-normalizes
// q and k[0..P-1] once per (row, key_head) into `qk_norm` ([M, (1 + P) * NK, DK])
// and computes (decay, beta[0..P-1]) once per (row, value_head) into
// `prepared_gates` ([M, NV, 1 + P]), with `advance_rows`'s exact arithmetic.
inline void prepare_convolved(Convolved inputs, device const Storage *projection, device const float *rate,
    device const float *time_bias, device float *qk_norm, device float *prepared_gates,
    uint3 group, uint thread_index, uint simdgroup, uint lane, constant ulong *seismic_words) {
    constexpr uint COLUMNS = DP_DK / 32;
    const ulong total_qk = (1 + DP_P) * DP_NK;
    const ulong row = group.x;
    const ulong task = ulong(group.y) * 4 + simdgroup;
    if (task < total_qk) {
        const bool is_key = task >= DP_NK;
        const ulong p = is_key ? (task - DP_NK) / DP_NK : 0;
        const ulong kh = is_key ? (task - DP_NK) % DP_NK : task;
        const ulong first_column = ulong(lane) * COLUMNS;
        const float norm_eps = as_type<float>(uint(SEISMIC_PARAM_NORM_EPSILON));
        const float query_scale = metal::rsqrt(float(DP_DK));
        const Convolved::Row channels = inputs.row(long(row), seismic_words);
        const ulong channel0 = (is_key ? k_channel(p, kh) : q_channel(kh)) + first_column;
        float scaled[COLUMNS];
        normalize_qk_channel<COLUMNS>(channels, channel0, is_key, norm_eps, query_scale, scaled, seismic_words);
        device float *destination = qk_norm + (row * total_qk + task) * DP_DK + first_column;
        if constexpr (COLUMNS % 4 == 0) {
            DP_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
                *reinterpret_cast<device float4 *>(destination + j) =
                    float4(scaled[j + 0], scaled[j + 1], scaled[j + 2], scaled[j + 3]);
            }
        } else {
            DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) destination[j] = scaled[j];
        }
    }
    if (group.y == 0) {
        const float decay_min = as_type<float>(uint(SEISMIC_PARAM_DECAY_MIN));
        for (ulong head = thread_index; head < DP_NV; head += 128) {
            const ulong base = (row * DP_NV + head) * (1 + DP_P);
            prepared_gates[base] = metal::exp(log_decay_of(projection, rate, time_bias, row, head, decay_min,
                seismic_words));
            DP_UNROLL for (uint p = 0; p < DP_P; ++p) {
                prepared_gates[base + 1 + p] = beta_of(projection, row, p, head, seismic_words);
            }
        }
    }
}

// Row-sequential Gated DeltaProduct state advance over rows [begin, slot.hi).
// Shared by `delta_product_step`, `delta_product_step_convolved` (M < 3), and
// `delta_product_chunk_scan` (short slots and post-stop rows).
template <uint LANE_ROWS, uint BLOCK_ROWS, uint SPAN, typename Inputs, typename Mixed>
inline void advance_rows(Inputs inputs, device const Storage *projection, device const float *rate,
    device const float *time_bias, device const slab::Table<element::F32> *delta,
    device const slab::Table<element::F32> *tape, Mixed mixed, Slot slot, long begin, ulong head,
    ulong block_row0, ulong row0, threadgroup float *query_block, threadgroup float *key_block,
    threadgroup float *value_block, threadgroup float *beta_block, threadgroup float *decay_block,
    uint thread_index, uint threads, uint simdgroup, uint lane, constant ulong *seismic_words) {
    constexpr uint COLUMNS = DP_DK / 32;
    const uint simdgroups = threads / 32;
    const ulong kh = key_head(head, seismic_words);
    const long hi = slot.hi;
    const long publish = slot.lo + slot.stop;
    const float norm_eps = as_type<float>(uint(SEISMIC_PARAM_NORM_EPSILON));
    const float decay_min = as_type<float>(uint(SEISMIC_PARAM_DECAY_MIN));
    const float query_scale = metal::rsqrt(float(DP_DK));
    const ulong first_column = ulong(lane) * COLUMNS;
    const long recorded = versions::tape_rows(slot, long(SEISMIC_DIM_T));
    const bool records = (row0 == 0);
    const bool records_keys = records && records_key(head, seismic_words);

    float state[LANE_ROWS][COLUMNS];
    const element::Out<element::F32> published = load_initial_state<LANE_ROWS, COLUMNS>(
        delta, tape, slot, begin, head, kh, row0, first_column, state, seismic_words);
    const ulong local_row = row0 - block_row0;

    for (long first = begin; first < hi; first += SPAN) {
        const ulong rows = ulong(metal::min(long(SPAN), hi - first));
        // Each simdgroup forms and L2-normalizes one q or k[p] row.
        for (ulong task = simdgroup; task < rows * (1 + DP_P); task += simdgroups) {
            const ulong i = task / (1 + DP_P);
            const ulong part = task % (1 + DP_P);
            const bool is_key = (part != 0);
            const long row = first + long(i);
            const typename Inputs::Row channels = inputs.row(row, seismic_words);
            const ulong channel0 = (is_key ? k_channel(part - 1, kh) : q_channel(kh)) + first_column;
            float scaled[COLUMNS];
            normalize_qk_channel<COLUMNS>(channels, channel0, is_key, norm_eps, query_scale, scaled, seismic_words);
            threadgroup float *dst = is_key
                ? (key_block + (i * DP_P + (part - 1)) * DP_DK + first_column)
                : (query_block + i * DP_DK + first_column);
            if constexpr (COLUMNS % 4 == 0) {
                DP_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
                    const float4 v = float4(scaled[j + 0], scaled[j + 1], scaled[j + 2], scaled[j + 3]);
                    *reinterpret_cast<threadgroup packed_float4 *>(dst + j) = packed_float4(v);
                }
            } else {
                DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) dst[j] = scaled[j];
            }
        }
        // Form v[p] channels for this threadgroup's BLOCK_ROWS value rows.
        for (ulong item = threads - 1 - thread_index; item < rows * DP_P * BLOCK_ROWS; item += threads) {
            const ulong i = item / (DP_P * BLOCK_ROWS);
            const ulong rem = item % (DP_P * BLOCK_ROWS);
            const ulong p = rem / BLOCK_ROWS;
            const ulong r = rem % BLOCK_ROWS;
            const long row = first + long(i);
            value_block[(i * DP_P + p) * BLOCK_ROWS + r] = inputs.row(row, seismic_words).at(
                v_channel(p, head) + block_row0 + r, seismic_words);
        }
        // Compute decay and P betas per row.
        for (ulong i = thread_index; i < rows; i += threads) {
            const ulong row = ulong(first) + i;
            decay_block[i] = metal::exp(log_decay_of(projection, rate, time_bias, row, head, decay_min,
                seismic_words));
            DP_UNROLL for (uint p = 0; p < DP_P; ++p) {
                beta_block[i * DP_P + p] = beta_of(projection, row, p, head, seismic_words);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ulong i = 0; i < rows; ++i) {
            const long row = first + long(i);
            const float factor = decay_block[i];
            const element::Out<element::F32> entry = row >= publish && row - publish < recorded
                ? tape_row(tape, slot.target, row - publish, seismic_words)
                : element::Out<element::F32>(nullptr);

            // Decay ONCE per token.
            DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                    state[r][j] *= factor;
                }
            }
            if (entry.present() && records && lane == 0) {
                entry.put(tape_d(head), factor);
            }

            // P sequential Householder delta-rule updates.
            DP_UNROLL for (uint p = 0; p < DP_P; ++p) {
                float key_values[COLUMNS];
                load_contiguous(key_block + (i * DP_P + p) * DP_DK + first_column, key_values);
                if (entry.present() && records_keys) {
                    store_contiguous(entry, tape_k(p, kh, first_column), key_values);
                }
                const float beta_p = beta_block[i * DP_P + p];
                float remembered[LANE_ROWS];
                DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                    remembered[r] = 0.0f;
                    DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                        remembered[r] = metal::fma(state[r][j], key_values[j], remembered[r]);
                    }
                }
                DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                    const float v_val = value_block[(i * DP_P + p) * BLOCK_ROWS + local_row + r];
                    const float residual = (v_val - simd_sum(remembered[r])) * beta_p;
                    if (entry.present() && lane == r) {
                        entry.put(tape_u(p, head, row0 + r), residual);
                    }
                    DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                        state[r][j] = metal::fma(residual, key_values[j], state[r][j]);
                    }
                }
            }

            // Output o = S * q after all P updates.
            float query[COLUMNS];
            load_contiguous(query_block + i * DP_DK + first_column, query);
            float output[LANE_ROWS];
            DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                output[r] = 0.0f;
                DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                    output[r] = metal::fma(state[r][j], query[j], output[r]);
                }
                output[r] = simd_sum(output[r]);
            }
            if (lane < LANE_ROWS) {
                float mine = output[0];
                DP_UNROLL for (uint r = 1; r < LANE_ROWS; ++r) {
                    mine = (lane == r) ? output[r] : mine;
                }
                mixed[raw_index(ulong(row), head, row0 + lane)] = activation::Act::store(mine);
            }
            if (row + 1 == publish) {
                store_state_rows(published, SEISMIC_DELTA_STRIDE_2, state);
            }
        }
        if (first + long(SPAN) < hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Row-sequential Gated DeltaProduct state advance over pre-normalized q/k and
// pre-computed (decay, beta[0..P-1]) gates (`prepare_convolved`): zero
// threadgroup staging memory and zero barriers inside the row loop.
template <uint LANE_ROWS, typename Mixed>
inline void advance_rows_prepared(PreparedConvolved prepared,
    device const slab::Table<element::F32> *delta, device const slab::Table<element::F32> *tape, Mixed mixed,
    Slot slot, long begin, ulong head, ulong row0, uint lane, constant ulong *seismic_words) {
    constexpr uint COLUMNS = DP_DK / 32;
    const ulong kh = key_head(head, seismic_words);
    const long hi = slot.hi;
    const long publish = slot.lo + slot.stop;
    const ulong first_column = ulong(lane) * COLUMNS;
    const long recorded = versions::tape_rows(slot, long(SEISMIC_DIM_T));
    const bool records = (row0 == 0);
    const bool records_keys = records && records_key(head, seismic_words);
    const ulong qk_row_stride = (1 + DP_P) * DP_NK * DP_DK;

    float state[LANE_ROWS][COLUMNS];
    const element::Out<element::F32> published = load_initial_state<LANE_ROWS, COLUMNS>(
        delta, tape, slot, begin, head, kh, row0, first_column, state, seismic_words);

    for (long row = begin; row < hi; ++row) {
        const ulong gate_base = (ulong(row) * DP_NV + head) * (1 + DP_P);
        const float factor = prepared.prepared_gates[gate_base];
        const element::Out<element::F32> entry = row >= publish && row - publish < recorded
            ? tape_row(tape, slot.target, row - publish, seismic_words)
            : element::Out<element::F32>(nullptr);

        // Decay ONCE per token.
        DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
            DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                state[r][j] *= factor;
            }
        }
        if (entry.present() && records && lane == 0) {
            entry.put(tape_d(head), factor);
        }

        device const float *qk_row = prepared.qk_norm + ulong(row) * qk_row_stride;
        device const float *conv_row = prepared.convolved + ulong(row) * prepared.convolved_stride;

        // P sequential Householder delta-rule updates.
        DP_UNROLL for (uint p = 0; p < DP_P; ++p) {
            float key_values[COLUMNS];
            float values[LANE_ROWS];
            load_contiguous(qk_row + ((1 + p) * DP_NK + kh) * DP_DK + first_column, key_values);
            load_contiguous(conv_row + v_channel(p, head) + row0, values);
            if (entry.present() && records_keys) {
                store_contiguous(entry, tape_k(p, kh, first_column), key_values);
            }
            const float beta_p = prepared.prepared_gates[gate_base + 1 + p];
            float remembered[LANE_ROWS];
            DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                remembered[r] = 0.0f;
                DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                    remembered[r] = metal::fma(state[r][j], key_values[j], remembered[r]);
                }
            }
            DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                const float residual = (values[r] - simd_sum(remembered[r])) * beta_p;
                if (entry.present() && lane == r) {
                    entry.put(tape_u(p, head, row0 + r), residual);
                }
                DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                    state[r][j] = metal::fma(residual, key_values[j], state[r][j]);
                }
            }
        }

        // Output o = S * q after all P updates.
        float query[COLUMNS];
        load_contiguous(qk_row + kh * DP_DK + first_column, query);
        float output[LANE_ROWS];
        DP_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
            output[r] = 0.0f;
            DP_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                output[r] = metal::fma(state[r][j], query[j], output[r]);
            }
            output[r] = simd_sum(output[r]);
        }
        if (lane < LANE_ROWS) {
            float mine = output[0];
            DP_UNROLL for (uint r = 1; r < LANE_ROWS; ++r) {
                mine = (lane == r) ? output[r] : mine;
            }
            mixed[raw_index(ulong(row), head, row0 + lane)] = activation::Act::store(mine);
        }
        if (row + 1 == publish) {
            store_state_rows(published, SEISMIC_DELTA_STRIDE_2, state);
        }
    }
}

// ---------------------------------------------------------------------------
// GateBeforeNorm per-head output gating:
//   pre[r] = float(A(mixed[row, vh, r])) * output_gate(z[row, vh, r], gate_function)
//   inv = rsqrt(mean(pre^2) + epsilon)
//   gated[row, vh, r] = A(pre[r] * inv * float(recurrent_norm[vh * DV + r]))

template <typename E>
inline void load8_contiguous(device const typename E::storage *from, thread float4 &even, thread float4 &odd) {
    if ((reinterpret_cast<ulong>(from) & 15u) == 0) {
        if constexpr (E::bytes == 2) {
            E::split8(*reinterpret_cast<device const uint4 *>(from), even, odd);
        } else {
            const float4 a = *reinterpret_cast<device const float4 *>(from);
            const float4 b = *reinterpret_cast<device const float4 *>(from + 4);
            even = float4(a.x, a.z, b.x, b.z);
            odd = float4(a.y, a.w, b.y, b.w);
        }
        return;
    }
    DP_UNROLL for (uint j = 0; j < 4; ++j) {
        even[j] = E::load(from[2 * j]);
        odd[j] = E::load(from[2 * j + 1]);
    }
}

template <typename E>
inline void load8_contiguous(arrive::coherent_device<const typename E::storage> from,
    thread float4 &even, thread float4 &odd) {
    if ((reinterpret_cast<ulong>(from) & 15u) == 0) {
        if constexpr (E::bytes == 2) {
            E::split8(*reinterpret_cast<arrive::coherent_device<const uint4>>(from), even, odd);
        } else {
            const float4 a = *reinterpret_cast<arrive::coherent_device<const float4>>(from);
            const float4 b = *reinterpret_cast<arrive::coherent_device<const float4>>(from + 4);
            even = float4(a.x, a.z, b.x, b.z);
            odd = float4(a.y, a.w, b.y, b.w);
        }
        return;
    }
    DP_UNROLL for (uint j = 0; j < 4; ++j) {
        even[j] = E::load(from[2 * j]);
        odd[j] = E::load(from[2 * j + 1]);
    }
}

// Gates every row of value head `head` in the last arriving step threadgroup.
inline void gate_head(arrive::coherent_device<const Storage> mixed, long covered,
    device const Storage *projection, device const uchar *norm, element::Out<activation::Act> gated,
    ulong head, uint thread_index, uint threads, constant ulong *seismic_words) {
    constexpr uint LANES = DP_DV / 8;
    static_assert(DP_DV % 8 == 0 && LANES <= 32, "a head is gated over DV / 8 lanes, up to 32");
    constexpr uint GROUP = LANES <= 1 ? 1 : LANES <= 2 ? 2 : LANES <= 4 ? 4 : LANES <= 8 ? 8 : LANES <= 16 ? 16 : 32;
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    const bool sigmoid = int(uint(SEISMIC_PARAM_GATE_FUNCTION)) == functions::gate_sigmoid;
    const uint items = uint(SEISMIC_DIM_M) * GROUP;
    const ulong norm_base = head * DP_DV;
    for (uint first = 0; first < items; first += threads) {
        const uint item = first + thread_index;
        const uint owner = item % GROUP;
        const ulong row = metal::min(ulong(item / GROUP), ulong(SEISMIC_DIM_M) - 1);
        const uint i = 8 * (owner % LANES);
        const bool slotted = long(row) < covered;
        float4 raw_even, raw_odd, z_even, z_odd, norm_even, norm_odd;
        if (slotted) {
            load8_contiguous<activation::Act>(mixed + raw_index(row, head, i), raw_even, raw_odd);
        } else {
            raw_even = float4(0.0f);
            raw_odd = float4(0.0f);
        }
        load8_contiguous<activation::Act>(
            projection + row * SEISMIC_PROJECTION_STRIDE_0 + gate_channel(head) + i, z_even, z_odd);
        if (SEISMIC_RECURRENT_NORM_STRIDE_0 == 1) {
            load8_contiguous<Norm>(reinterpret_cast<device const typename Norm::storage *>(norm) + norm_base + i,
                norm_even, norm_odd);
        } else {
            DP_UNROLL for (uint j = 0; j < 4; ++j) {
                norm_even[j] = element::at<Norm>(norm, (norm_base + i + 2 * j) * SEISMIC_RECURRENT_NORM_STRIDE_0);
                norm_odd[j] = element::at<Norm>(norm, (norm_base + i + 2 * j + 1) * SEISMIC_RECURRENT_NORM_STRIDE_0);
            }
        }
        const float4 ge = (sigmoid ? float4(1.0f) : z_even) / (1.0f + metal::exp(-z_even));
        const float4 go = (sigmoid ? float4(1.0f) : z_odd) / (1.0f + metal::exp(-z_odd));
        const float4 pre_even = raw_even * ge;
        const float4 pre_odd = raw_odd * go;
        float squares = 0.0f;
        DP_UNROLL for (uint j = 0; j < 4; ++j) {
            squares = metal::fma(pre_even[j], pre_even[j], squares);
            squares = metal::fma(pre_odd[j], pre_odd[j], squares);
        }
        squares = (owner < LANES) ? squares : 0.0f;
        for (ushort offset = 1; offset < GROUP; offset <<= 1) {
            squares += simd_shuffle_xor(squares, offset);
        }
        if (item < items && owner < LANES) {
            const float inverse = metal::rsqrt(squares / float(DP_DV) + epsilon);
            const float4 out_even = pre_even * inverse * norm_even;
            const float4 out_odd = pre_odd * inverse * norm_odd;
            const element::Out<activation::Act> out = gated.offset(row * SEISMIC_RESULT_0_STRIDE_0
                + head * SEISMIC_RESULT_0_STRIDE_1);
            if (SEISMIC_RESULT_0_STRIDE_2 == 1 && (reinterpret_cast<ulong>(out.stored(i)) & 15u) == 0) {
                out.put8(i, out_even, out_odd);
            } else {
                DP_UNROLL for (uint j = 0; j < 4; ++j) {
                    out.put((i + 2 * j) * SEISMIC_RESULT_0_STRIDE_2, out_even[j]);
                    out.put((i + 2 * j + 1) * SEISMIC_RESULT_0_STRIDE_2, out_odd[j]);
                }
            }
        }
    }
}

// Gates (row, head) with one simdgroup (used by `delta_product_chunk_gate`).
inline void gate_row(device const Storage *mixed, long covered, device const Storage *projection,
    device const uchar *norm, element::Out<activation::Act> gated, ulong row, ulong head, uint lane,
    constant ulong *seismic_words) {
    constexpr uint CPL_V = DP_DV / 32;
    static_assert(DP_DV % 32 == 0 && CPL_V >= 1 && CPL_V <= 8, "chunk DV divides cleanly across 32 lanes");
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    const int gate_fn = int(uint(SEISMIC_PARAM_GATE_FUNCTION));
    const bool slotted = long(row) < covered;
    const uint col0 = lane * CPL_V;
    device const Storage *raw_ptr = mixed + raw_index(row, head, col0);
    device const Storage *z_ptr = projection + row * SEISMIC_PROJECTION_STRIDE_0 + gate_channel(head) + col0;
    float pre[CPL_V];
    float squares = 0.0f;
    if constexpr (CPL_V % 4 == 0) {
        DP_UNROLL for (uint j = 0; j < CPL_V; j += 4) {
            const float4 r = slotted ? activation::Act::load4(raw_ptr + j) : float4(0.0f);
            const float4 z = activation::Act::load4(z_ptr + j);
            DP_UNROLL for (uint e = 0; e < 4; ++e) {
                const float v = r[e] * functions::output_gate(gate_fn, z[e]);
                pre[j + e] = v;
                squares = metal::fma(v, v, squares);
            }
        }
    } else {
        DP_UNROLL for (uint j = 0; j < CPL_V; ++j) {
            const float r = slotted ? activation::Act::load(raw_ptr[j]) : 0.0f;
            const float z = activation::Act::load(z_ptr[j]);
            const float v = r * functions::output_gate(gate_fn, z);
            pre[j] = v;
            squares = metal::fma(v, v, squares);
        }
    }
    const float inverse = metal::rsqrt(simd_sum(squares) / float(DP_DV) + epsilon);
    const ulong norm_base = head * DP_DV + col0;
    const element::Out<activation::Act> out = gated.offset(row * SEISMIC_RESULT_0_STRIDE_0
        + head * SEISMIC_RESULT_0_STRIDE_1);
    if constexpr (CPL_V % 4 == 0) {
        if (SEISMIC_RECURRENT_NORM_STRIDE_0 == 1 && SEISMIC_RESULT_0_STRIDE_2 == 1) {
            device const typename Norm::storage *norm_ptr =
                reinterpret_cast<device const typename Norm::storage *>(norm) + norm_base;
            DP_UNROLL for (uint j = 0; j < CPL_V; j += 4) {
                const float4 w = Norm::load4(norm_ptr + j);
                const float4 p = float4(pre[j + 0], pre[j + 1], pre[j + 2], pre[j + 3]);
                out.put4(col0 + j, p * inverse * w);
            }
            return;
        }
    }
    DP_UNROLL for (uint j = 0; j < CPL_V; ++j) {
        const float w = element::at<Norm>(norm, (norm_base + j) * SEISMIC_RECURRENT_NORM_STRIDE_0);
        out.put((col0 + j) * SEISMIC_RESULT_0_STRIDE_2, pre[j] * inverse * w);
    }
}

} // namespace delta_product
