// Shared pieces of the Metal delta-rule entries (`gated_delta_step`,
// `gated_delta_chunk`, `gated_delta_step_convolved`, and through `kimi.h`
// `kimi_delta_step` and `kimi_delta_chunk`; contracts in recurrent.seismic):
// slot, version and tape lookup, Gated DeltaNet's gates, piece splitting, the
// row-sequential advance the entries run for slots of at most
// RECURRENT_SEQUENTIAL_ROWS rows and for the rows after a stop row, and the
// gating of the raw outputs into the entries' result. The advance and the
// gating take the rule's gates (`HeadGates`, Kimi's `kimi::ChannelGates`) and
// the output gate's input (`GateInput`) as arguments. The convolution and the
// window publication, which only the entries binding the window use, are in
// `convolution.h`. Channels of the projection and convolved rows and tape
// rows are contiguous (unit stride).

#include "../core/activation.h"
#include "../core/arrive.h"
#include "../core/functions.h"
#include "versions.h"

namespace recurrent {

typedef activation::Act::storage Storage;

#define RECURRENT_UNROLL _Pragma("clang loop unroll(full)")

// A tape row: the innovations u [NV, W], the normalized keys k [NK, W], the
// decay factors d [NV, DECAYS] (`HeadGates`).
#define RECURRENT_TAPE_U 0
#define RECURRENT_TAPE_K (SEISMIC_DIM_NV * SEISMIC_DIM_W)
#define RECURRENT_TAPE_D ((SEISMIC_DIM_NV + SEISMIC_DIM_NK) * SEISMIC_DIM_W)

// The slot of the bank version contract (`versions.h`).
typedef versions::Slot Slot;

// Tape row `entry` of `bank`, read.
inline device const float *tape_view(device const slab::Table<element::F32> *tape, ulong bank_index, long entry,
    constant ulong *seismic_words) {
    return versions::bank_view(tape, bank_index, SEISMIC_TAPE_STRIDE_0, seismic_words)
        + ulong(entry) * SEISMIC_TAPE_STRIDE_1;
}

// Tape row `entry` of `bank`, written.
inline element::Out<element::F32> tape_row(device const slab::Table<element::F32> *tape, ulong bank_index,
    long entry, constant ulong *seismic_words) {
    return versions::bank(tape, bank_index, SEISMIC_TAPE_STRIDE_0, seismic_words)
        .offset(ulong(entry) * SEISMIC_TAPE_STRIDE_1);
}

// The offset in a tape row of value head `head`'s decay factor of key column
// `column`, DECAYS factors per value head (`HeadGates`).
template <uint DECAYS>
inline ulong tape_decay(ulong head, ulong column, constant ulong *seismic_words) {
    static_assert(DECAYS == 1 || DECAYS == SEISMIC_DIM_W, "one decay per value head or per key column");
    return RECURRENT_TAPE_D + head * DECAYS + (DECAYS == 1 ? 0 : column);
}

// The one value head of each key head that records the key in a tape row.
inline bool records_key(ulong head, constant ulong *seismic_words) {
    return SEISMIC_PARAM_GROUPED != 0 ? head % (SEISMIC_DIM_NV / SEISMIC_DIM_NK) == 0 : head < SEISMIC_DIM_NK;
}

// The key head of value head `head`.
inline ulong key_head(ulong head, constant ulong *seismic_words) {
    return SEISMIC_PARAM_GROUPED != 0 ? head * SEISMIC_DIM_NK / SEISMIC_DIM_NV : head % SEISMIC_DIM_NK;
}

// A row's q | k | v channels after the convolution and SiLU, the prologue
// input of `advance_rows`: `Convolved` loads them (rows `stride` apart) as
// `gated_delta_project_convolved` published them; `Convolving`
// (`convolution.h`) forms the same F32 values from the projection and the
// source window.
struct Convolved {
    device const float *convolved;
    ulong stride;
    struct Row {
        device const float *values;
        float at(ulong channel, constant ulong *) const { return values[channel]; }
        float4 at4(ulong channel, constant ulong *) const { return element::F32::load4(values + channel); }
    };
    Row row(long row, constant ulong *) const {
        Row result;
        result.values = convolved + ulong(row) * stride;
        return result;
    }
};

// beta = sigmoid(b) and the log decay rate * softplus(alpha + time_bias).
struct Gates {
    float beta;
    float log_decay;
};

inline Gates gates(float alpha, float beta_input, float rate, float time_bias) {
    const float shifted = alpha + time_bias;
    const float softplus = metal::max(shifted, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(shifted)));
    Gates result;
    result.beta = 1.0f / (1.0f + metal::exp(-beta_input));
    result.log_decay = rate * softplus;
    return result;
}

// The gates of one value head that `advance_rows` reads: `at(row, channel,
// beta)`, the log of the head's decay factor of key channel `channel`
// (< DECAYS) at `row`, setting `beta` to the row's beta for channel 0.
// DECAYS is 1 (the head's one decay scales every key column; `channel` is 0)
// or W (one per key column); a tape row records DECAYS factors per value
// head. Gated DeltaNet's are columns of the projection row (`gates`),
// computed once per row.
struct HeadGates {
    enum : uint { DECAYS = 1 };
    device const Storage *projection;
    ulong alpha_column;
    float rate;
    float time_bias;

    float at(ulong row, ulong, thread float &beta, constant ulong *seismic_words) const {
        device const Storage *item = projection + row * SEISMIC_PROJECTION_STRIDE_0;
        const Gates row_gates = gates(activation::Act::load(item[alpha_column]),
            activation::Act::load(item[alpha_column + SEISMIC_DIM_NV]), rate, time_bias);
        beta = row_gates.beta;
        return row_gates.log_decay;
    }
};

// A rule's inputs, which give the gates of each value head (`gates`): Gated
// DeltaNet's (`HeadRule`) or Kimi's (`kimi::ChannelRule`).
struct HeadRule {
    enum : uint { DECAYS = HeadGates::DECAYS };
    device const Storage *projection;
    device const float *rate;
    device const float *time_bias;

    HeadGates gates(ulong head, constant ulong *seismic_words) const {
        return HeadGates{projection, (2 * SEISMIC_DIM_NK + 2 * SEISMIC_DIM_NV) * SEISMIC_DIM_W + head,
            rate[head * SEISMIC_RATE_STRIDE_0], time_bias[head * SEISMIC_TIME_BIAS_STRIDE_0]};
    }
};

// The chunked rows of a slot, the ones before its publication row lo + stop,
// split into pieces of at most PIECE rows:
template <long PIECE>
inline ulong pieces_before(Slot slot) {
    return ulong(slot.stop + PIECE - 1) / PIECE;
}

// Rows [first, first + length) of the slot's `piece`-th piece (< pieces_before).
template <long PIECE>
inline void piece_of(Slot slot, ulong piece, thread long &first, thread long &length) {
    first = slot.lo + long(piece) * PIECE;
    length = metal::min(PIECE, slot.stop - long(piece) * PIECE);
}

// Element (row, value head, state row) of the raw outputs `mixed`, an
// [M, NV, W] scratch in A.
inline ulong raw_index(ulong row, ulong head, ulong state_row, constant ulong *seismic_words) {
    return (row * SEISMIC_DIM_NV + head) * SEISMIC_DIM_W + state_row;
}

// Slots of at most this many rows advance row-sequentially in either entry,
// so a request's recurrent bits never depend on its row class or its peers
// (an MTP verify slot gets the bits of one-row decode).
#define RECURRENT_SEQUENTIAL_ROWS SEISMIC_CONST_SEQUENTIAL_ROWS

// Loads a simdgroup's LANE_ROWS x COLUMNS state rows from `initial` (rows
// `stride` floats apart, columns contiguous), using float4 loads when
// COLUMNS is a multiple of 4 and every row is 16-byte aligned.
template <uint LANE_ROWS, uint COLUMNS>
inline void load_state_rows(device const float *initial, ulong stride, thread float (&state)[LANE_ROWS][COLUMNS]) {
    if constexpr (COLUMNS % 4 == 0) {
        if (((reinterpret_cast<ulong>(initial) & 15u) == 0) && ((stride & 3u) == 0)) {
            RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                device const float *row = initial + r * stride;
                RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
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
    RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
        RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
            state[r][j] = initial[r * stride + j];
        }
    }
}

// Loads N contiguous F32 elements from device `from` into `out`, using 128-bit
// packed vector loads when N is a multiple of 4.
template <uint N>
inline void load_contiguous(device const float *from, thread float (&out)[N]) {
    if constexpr (N % 4 == 0) {
        RECURRENT_UNROLL for (uint j = 0; j < N; j += 4) {
            const float4 v = element::F32::load4(from + j);
            out[j + 0] = v.x;
            out[j + 1] = v.y;
            out[j + 2] = v.z;
            out[j + 3] = v.w;
        }
        return;
    }
    RECURRENT_UNROLL for (uint j = 0; j < N; ++j) {
        out[j] = from[j];
    }
}

// Loads N contiguous F32 elements from threadgroup `from` into `out`, using
// 128-bit packed vector loads when N is a multiple of 4.
template <uint N>
inline void load_contiguous(threadgroup const float *from, thread float (&out)[N]) {
    if constexpr (N % 4 == 0) {
        RECURRENT_UNROLL for (uint j = 0; j < N; j += 4) {
            const float4 v = float4(*reinterpret_cast<threadgroup const packed_float4 *>(from + j));
            out[j + 0] = v.x;
            out[j + 1] = v.y;
            out[j + 2] = v.z;
            out[j + 3] = v.w;
        }
        return;
    }
    RECURRENT_UNROLL for (uint j = 0; j < N; ++j) {
        out[j] = from[j];
    }
}

// Stores N contiguous F32 elements from `values` to `to` at `index`, using
// 128-bit packed vector stores when N is a multiple of 4.
template <uint N>
inline void store_contiguous(element::Out<element::F32> to, ulong index, thread const float (&values)[N]) {
    if constexpr (N % 4 == 0) {
        RECURRENT_UNROLL for (uint j = 0; j < N; j += 4) {
            to.put4(index + j, float4(values[j + 0], values[j + 1], values[j + 2], values[j + 3]));
        }
        return;
    }
    RECURRENT_UNROLL for (uint j = 0; j < N; ++j) {
        to.put(index + j, values[j]);
    }
}

// Stores a simdgroup's LANE_ROWS x COLUMNS state rows to `published` (rows
// `stride` floats apart, columns contiguous), using 4-float vector stores
// when COLUMNS is a multiple of 4.
template <uint LANE_ROWS, uint COLUMNS>
inline void store_state_rows(element::Out<element::F32> published, ulong stride,
    thread const float (&state)[LANE_ROWS][COLUMNS]) {
    RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
        store_contiguous(published, r * stride, state[r]);
    }
}

// Pre-normalized q | k channels (`qk_norm`, [M, 2 * NK, W] F32), pre-computed
// (beta, decay) gates (`prepared_gates`, [M, NV] float2), and convolved v
// channels (`convolved`, stride `convolved_stride`). Formed once per row by a
// staging launch so step threadgroups drop q/k/v threadgroup blocks and
// redundant per-threadgroup prologues.
struct PreparedConvolved {
    device const float *qk_norm;
    device const float2 *prepared_gates;
    device const float *convolved;
    ulong convolved_stride;
};

// Loads a q or k channel's COLUMNS elements for this lane, L2-normalizes the
// whole W-wide vector with one simd_sum (+ epsilon, scaled by 1/sqrt(W) for q),
// and writes the scaled elements into `out`. Shared by the staged prologue and
// the staging `prepare_convolved` launch so both produce identical bits.
template <uint COLUMNS, typename Row>
inline void normalize_qk_channel(Row channels, ulong channel0, bool is_key, float epsilon, float query_scale,
    thread float (&out)[COLUMNS], constant ulong *seismic_words) {
    float squares = 0.0f;
    if constexpr (COLUMNS % 4 == 0) {
        RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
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
        RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
            out[j] = channels.at(channel0 + j, seismic_words);
            squares = metal::fma(out[j], out[j], squares);
        }
    }
    const float inverse = metal::rsqrt(simd_sum(squares) + epsilon) * (is_key ? 1.0f : query_scale);
    RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
        out[j] *= inverse;
    }
}

// Loads a simdgroup's initial LANE_ROWS x COLUMNS state rows from `delta`,
// replays any taped updates when starting at `slot.lo`, and publishes if
// `slot.stop == 0`. Returns the target bank's output view for later publish.
template <uint LANE_ROWS, uint COLUMNS, uint DECAYS, uint LANE_DECAYS>
inline element::Out<element::F32> load_initial_state(device const slab::Table<element::F32> *delta,
    device const slab::Table<element::F32> *tape, Slot slot, long begin, ulong head, ulong key, ulong row0,
    ulong first_column, ulong tape_decays, thread float (&state)[LANE_ROWS][COLUMNS], constant ulong *seismic_words) {
    const ulong width = SEISMIC_DIM_W;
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
        float k[COLUMNS];
        // One decay per value head is loaded once.
        float factor[LANE_DECAYS];
        load_contiguous(row + RECURRENT_TAPE_K + key * width + first_column, k);
        load_contiguous(row + tape_decays, factor);
        RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
            const float innovation = row[RECURRENT_TAPE_U + head * width + row0 + r];
            RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                state[r][j] *= factor[j % LANE_DECAYS];
                state[r][j] = metal::fma(innovation, k[j], state[r][j]);
            }
        }
    }
    if (begin == lo && publish == lo) {
        store_state_rows(published, SEISMIC_DELTA_STRIDE_2, state);
    }
    return published;
}

// Advances one row of the delta rule on a simdgroup's LANE_ROWS x COLUMNS
// state rows, records the successor tape when past `publish`, stores the raw
// output to `mixed`, and publishes the state when reaching `publish`.
template <uint LANE_ROWS, uint COLUMNS, uint DECAYS, uint LANE_DECAYS, typename Mixed>
inline void advance_single_row(thread float (&state)[LANE_ROWS][COLUMNS], thread const float (&query)[COLUMNS],
    thread const float (&key_values)[COLUMNS], thread const float (&values)[LANE_ROWS],
    thread const float (&factor)[LANE_DECAYS], float beta, device const slab::Table<element::F32> *tape, Mixed mixed,
    element::Out<element::F32> published, Slot slot, long row, long publish, long recorded, bool records,
    bool records_keys, ulong head, ulong key, ulong row0, ulong first_column, ulong tape_decays, uint lane,
    constant ulong *seismic_words) {
    const ulong width = SEISMIC_DIM_W;
    float remembered[LANE_ROWS];
    RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
        remembered[r] = 0.0f;
        RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
            state[r][j] *= factor[j % LANE_DECAYS];
            remembered[r] = metal::fma(state[r][j], key_values[j], remembered[r]);
        }
    }
    // Rows after the stop row are recorded in the successor's tape.
    const element::Out<element::F32> entry = row >= publish && row - publish < recorded
        ? tape_row(tape, slot.target, row - publish, seismic_words) : element::Out<element::F32>(nullptr);
    if (entry.present() && records_keys) {
        store_contiguous(entry, RECURRENT_TAPE_K + key * width + first_column, key_values);
    }
    if (entry.present() && records && (DECAYS != 1 || lane == 0)) {
        store_contiguous(entry, tape_decays, factor);
    }
    float output[LANE_ROWS];
    RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
        const float residual = (values[r] - simd_sum(remembered[r])) * beta;
        if (entry.present() && lane == r) {
            entry.put(RECURRENT_TAPE_U + head * width + row0 + r, residual);
        }
        output[r] = 0.0f;
        RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
            state[r][j] = metal::fma(residual, key_values[j], state[r][j]);
            output[r] = metal::fma(state[r][j], query[j], output[r]);
        }
        output[r] = simd_sum(output[r]);
    }
    if (lane < LANE_ROWS) {
        float mine = output[0];
        RECURRENT_UNROLL for (uint r = 1; r < LANE_ROWS; ++r) {
            mine = lane == r ? output[r] : mine;
        }
        mixed[raw_index(ulong(row), head, row0 + lane, seismic_words)] = activation::Act::store(mine);
    }
    if (row + 1 == publish) {
        store_state_rows(published, SEISMIC_DELTA_STRIDE_2, state);
    }
}

// Staging pass for `gated_delta_step_convolved` when M >= 3: L2-normalizes q
// and k once per (row, key_head) into `qk_norm` ([M, 2 * NK, W] F32) and
// computes (beta, decay) once per (row, value_head) into `prepared_gates`
// ([M, NV] float2), with `advance_rows`'s exact arithmetic.
inline void prepare_convolved(Convolved inputs, HeadRule rule, device float *qk_norm, device float2 *prepared_gates,
    uint3 group, uint thread_index, uint simdgroup, uint lane, constant ulong *seismic_words) {
    constexpr uint COLUMNS = SEISMIC_DIM_W / 32;
    const ulong width = SEISMIC_DIM_W;
    const ulong key_heads = SEISMIC_DIM_NK;
    const ulong row = group.x;
    const ulong task = ulong(group.y) * 4 + simdgroup;
    if (task < 2 * key_heads) {
        const bool is_key = task >= key_heads;
        const ulong key = is_key ? task - key_heads : task;
        const ulong first_column = ulong(lane) * COLUMNS;
        const float epsilon = as_type<float>(uint(SEISMIC_PARAM_NORM_EPSILON));
        const float query_scale = metal::rsqrt(float(width));
        const Convolved::Row channels = inputs.row(long(row), seismic_words);
        const ulong channel0 = (is_key ? key_heads + key : key) * width + first_column;
        float scaled[COLUMNS];
        normalize_qk_channel<COLUMNS>(channels, channel0, is_key, epsilon, query_scale, scaled, seismic_words);
        device float *destination = qk_norm + (row * 2 * key_heads + task) * width + first_column;
        if constexpr (COLUMNS % 4 == 0) {
            RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
                *reinterpret_cast<device float4 *>(destination + j) =
                    float4(scaled[j + 0], scaled[j + 1], scaled[j + 2], scaled[j + 3]);
            }
        } else {
            RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                destination[j] = scaled[j];
            }
        }
    }
    if (group.y == 0) {
        for (ulong head = thread_index; head < SEISMIC_DIM_NV; head += 128) {
            float beta;
            const float decay = metal::exp(rule.gates(head, seismic_words).at(row, 0, beta, seismic_words));
            prepared_gates[row * SEISMIC_DIM_NV + head] = float2(beta, decay);
        }
    }
}

// The row-sequential delta rule over the slot's rows [begin, hi) with value
// head `head`'s gates `gates` (`HeadGates`): S <- S diag(d) + beta (v -
// S diag(d) k) k^T, output S q, the arithmetic of the step entries (a
// threadgroup's shape never changes bits), storing the raw outputs to
// `mixed` (`raw_index`). Every thread of the threadgroup calls it. The
// threadgroup owns state rows [block_row0, block_row0 + BLOCK_ROWS) of value
// head `head`; simdgroup `simdgroup` owns LANE_ROWS of them from `row0`,
// W / 32 contiguous key columns per lane. From `begin` = lo it reads them
// from the slot's source version (the bank's state advanced by its tape rows
// with the step's update) and publishes them after the slot's first `stop`
// rows; from `begin` = lo + stop it reads the state already published there.
// Rows after the stop row are recorded in the successor's tape. For each
// span of up to SPAN rows the threadgroup computes the prologue into
// threadgroup memory (q and k rows of QK_STRIDE floats, v rows of V_STRIDE
// floats, each row's beta in `beta_block` and its DECAYS decay factors in
// `decay_block`): a simdgroup forms a whole q or k row's convolved channels
// (`Inputs`) and L2-normalizes it with one simd_sum, threads form the value
// channels of its state rows; after one barrier the rows advance in order.
template <uint LANE_ROWS, uint BLOCK_ROWS, uint SPAN, uint QK_STRIDE, uint V_STRIDE, typename Inputs,
    typename RowGates, typename Mixed>
inline void advance_rows(Inputs inputs, RowGates gates,
    device const slab::Table<element::F32> *delta, device const slab::Table<element::F32> *tape, Mixed mixed,
    Slot slot, long begin, ulong head,
    ulong block_row0, ulong row0, threadgroup float *query_block, threadgroup float *key_block,
    threadgroup float *value_block, threadgroup float *beta_block, threadgroup float *decay_block,
    uint thread_index, uint threads, uint simdgroup, uint lane, constant ulong *seismic_words) {
    constexpr uint COLUMNS = SEISMIC_DIM_W / 32;
    constexpr uint DECAYS = RowGates::DECAYS;
    // A lane's distinct decay factors.
    constexpr uint LANE_DECAYS = DECAYS == 1 ? 1 : COLUMNS;
    const uint simdgroups = threads / 32;
    const ulong width = SEISMIC_DIM_W;
    const ulong key_heads = SEISMIC_DIM_NK;
    const ulong key = key_head(head, seismic_words);
    const long hi = slot.hi;
    const long publish = slot.lo + slot.stop;
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_NORM_EPSILON));
    const float query_scale = metal::rsqrt(float(width));
    const ulong first_column = ulong(lane) * COLUMNS;
    // The key column of the lane's first decay factor.
    const ulong first_decay = DECAYS == 1 ? 0 : first_column;
    const ulong tape_decays = tape_decay<DECAYS>(head, first_column, seismic_words);

    const long recorded = versions::tape_rows(slot, long(SEISMIC_DIM_T));
    // The simdgroup that owns state row 0 records the head's decay factors,
    // and the key when the head records its key head's key.
    const bool records = row0 == 0;
    const bool records_keys = records && records_key(head, seismic_words);

    // This simdgroup's state rows, loaded first so their traffic overlaps the
    // prologue.
    float state[LANE_ROWS][COLUMNS];
    const element::Out<element::F32> published = load_initial_state<LANE_ROWS, COLUMNS, DECAYS, LANE_DECAYS>(
        delta, tape, slot, begin, head, key, row0, first_column, tape_decays, state, seismic_words);
    const ulong value_channel = (2 * key_heads + head) * width + block_row0;
    const ulong local_row = row0 - block_row0;
    for (long first = begin; first < hi; first += SPAN) {
        const ulong rows = ulong(metal::min(long(SPAN), hi - first));
        // A simdgroup forms and L2-normalizes a whole q or k row.
        for (ulong task = simdgroup; task < rows * 2; task += simdgroups) {
            const ulong i = task / 2;
            const bool is_key = task % 2 != 0;
            const long row = first + long(i);
            const typename Inputs::Row channels = inputs.row(row, seismic_words);
            const ulong channel0 = (is_key ? key_heads + key : key) * width + first_column;
            float scaled[COLUMNS];
            normalize_qk_channel<COLUMNS>(channels, channel0, is_key, epsilon, query_scale, scaled, seismic_words);
            threadgroup float *destination = (is_key ? key_block : query_block) + i * QK_STRIDE
                + first_column;
            if constexpr (COLUMNS % 4 == 0) {
                RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; j += 4) {
                    const float4 v = float4(scaled[j + 0], scaled[j + 1], scaled[j + 2], scaled[j + 3]);
                    *reinterpret_cast<threadgroup packed_float4 *>(destination + j) = packed_float4(v);
                }
            } else {
                RECURRENT_UNROLL for (uint j = 0; j < COLUMNS; ++j) {
                    destination[j] = scaled[j];
                }
            }
        }
        // The value channels go to the last threads, off the q/k simdgroups.
        for (ulong item = threads - 1 - thread_index; item < rows * BLOCK_ROWS; item += threads) {
            const ulong i = item / BLOCK_ROWS;
            const long row = first + long(i);
            value_block[i * V_STRIDE + item % BLOCK_ROWS] = inputs.row(row, seismic_words).at(
                value_channel + item % BLOCK_ROWS, seismic_words);
        }
        for (ulong item = thread_index; item < rows * DECAYS; item += threads) {
            const ulong i = item / DECAYS, channel = item % DECAYS;
            float beta;
            decay_block[item] = metal::exp(gates.at(ulong(first) + i, channel, beta, seismic_words));
            if (channel == 0) {
                beta_block[i] = beta;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ulong i = 0; i < rows; ++i) {
            const long row = first + long(i);
            const float beta = beta_block[i];
            float factor[LANE_DECAYS];
            float query[COLUMNS];
            float key_values[COLUMNS];
            float values[LANE_ROWS];
            load_contiguous(decay_block + i * DECAYS + first_decay, factor);
            load_contiguous(query_block + i * QK_STRIDE + first_column, query);
            load_contiguous(key_block + i * QK_STRIDE + first_column, key_values);
            RECURRENT_UNROLL for (uint r = 0; r < LANE_ROWS; ++r) {
                values[r] = value_block[i * V_STRIDE + local_row + r];
            }
            advance_single_row<LANE_ROWS, COLUMNS, DECAYS, LANE_DECAYS>(state, query, key_values, values, factor,
                beta, tape, mixed, published, slot, row, publish, recorded, records, records_keys, head, key, row0,
                first_column, tape_decays, lane, seismic_words);
        }
        // The next span restages the threadgroup rows.
        if (first + long(SPAN) < hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Row-sequential delta rule over pre-normalized q/k and pre-computed (beta,
// decay) gates (`prepare_convolved`): reads q, k, v, beta, and decay directly
// from L2-resident scratch/convolved with zero threadgroup staging memory and
// zero barriers inside the row loop.
template <uint LANE_ROWS, typename Mixed>
inline void advance_rows_prepared(PreparedConvolved prepared,
    device const slab::Table<element::F32> *delta, device const slab::Table<element::F32> *tape, Mixed mixed,
    Slot slot, long begin, ulong head, ulong row0, uint lane, constant ulong *seismic_words) {
    constexpr uint COLUMNS = SEISMIC_DIM_W / 32;
    constexpr uint DECAYS = HeadGates::DECAYS;
    constexpr uint LANE_DECAYS = 1;
    const ulong width = SEISMIC_DIM_W;
    const ulong key_heads = SEISMIC_DIM_NK;
    const ulong key = key_head(head, seismic_words);
    const long hi = slot.hi;
    const long publish = slot.lo + slot.stop;
    const ulong first_column = ulong(lane) * COLUMNS;
    const ulong tape_decays = tape_decay<DECAYS>(head, first_column, seismic_words);
    const long recorded = versions::tape_rows(slot, long(SEISMIC_DIM_T));
    const bool records = row0 == 0;
    const bool records_keys = records && records_key(head, seismic_words);

    float state[LANE_ROWS][COLUMNS];
    const element::Out<element::F32> published = load_initial_state<LANE_ROWS, COLUMNS, DECAYS, LANE_DECAYS>(
        delta, tape, slot, begin, head, key, row0, first_column, tape_decays, state, seismic_words);
    const ulong value_row_channel = (2 * key_heads + head) * width + row0;
    const ulong qk_row_stride = 2 * key_heads * width;
    for (long row = begin; row < hi; ++row) {
        const float2 bd = prepared.prepared_gates[ulong(row) * SEISMIC_DIM_NV + head];
        const float factor[1] = {bd.y};
        device const float *qk_row = prepared.qk_norm + ulong(row) * qk_row_stride;
        float query[COLUMNS];
        float key_values[COLUMNS];
        float values[LANE_ROWS];
        load_contiguous(qk_row + key * width + first_column, query);
        load_contiguous(qk_row + (key_heads + key) * width + first_column, key_values);
        load_contiguous(prepared.convolved + ulong(row) * prepared.convolved_stride + value_row_channel, values);
        advance_single_row<LANE_ROWS, COLUMNS, DECAYS, LANE_DECAYS>(state, query, key_values, values, factor, bd.x,
            tape, mixed, published, slot, row, publish, recorded, records, records_keys, head, key, row0,
            first_column, tape_decays, lane, seismic_words);
    }
}

// ---------------------------------------------------------------------------
// Gating: the result's value (row, head, i) is
//   round_A(round_A(raw * inverse * norm[i]) * round_A(gate(z)))
// with gate the output gate of `gate_function` (`functions::output_gate`)
// with raw the stored raw output (zero in a row no slot covers, which no
// advance stores), z column head * W + i of the row's `GateInput` and
// inverse = rsqrt(sum_head raw^2 / W + epsilon). The entries differ only in
// how a head's square sum is reduced.

typedef ELEMENT_OF(SEISMIC_RECURRENT_NORM) Norm;

// The output gate's input z: row `row`'s [NV, W] values from
// `first + row * stride`.
struct GateInput {
    device const Storage *first;
    ulong stride;
};

// Gated DeltaNet's z: the projection row's columns from CH.
inline GateInput projected_gate(device const Storage *projection, constant ulong *seismic_words) {
    return GateInput{projection + (2 * SEISMIC_DIM_NK + SEISMIC_DIM_NV) * SEISMIC_DIM_W, SEISMIC_PROJECTION_STRIDE_0};
}

// Eight contiguous elements of E as (even, odd) float4s: one 16-byte load for
// 16-bit elements (two float4 loads for F32) when 16-byte aligned, scalar
// fallback otherwise. Overloaded for plain and coherent device pointers.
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
    RECURRENT_UNROLL for (uint j = 0; j < 4; ++j) {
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
    RECURRENT_UNROLL for (uint j = 0; j < 4; ++j) {
        even[j] = E::load(from[2 * j]);
        odd[j] = E::load(from[2 * j + 1]);
    }
}

// The inputs of columns i..i+7 of (row, head) as (even, odd): raw outputs,
// z and the norm weights.
struct Gated8 {
    float4 raw_even, raw_odd, z_even, z_odd, norm_even, norm_odd;
};

// `covered` is the first row no slot covers.
template <typename Mixed>
inline Gated8 gated_inputs8(Mixed mixed, long covered, GateInput input,
    device const uchar *norm, ulong row, ulong head, uint i, constant ulong *seismic_words) {
    const auto raw = mixed + raw_index(row, head, i, seismic_words);
    const bool slotted = long(row) < covered;
    device const Storage *z = input.first + row * input.stride + head * SEISMIC_DIM_W + i;
    Gated8 v;
    if (slotted) {
        load8_contiguous<activation::Act>(raw, v.raw_even, v.raw_odd);
    } else {
        v.raw_even = float4(0.0f);
        v.raw_odd = float4(0.0f);
    }
    load8_contiguous<activation::Act>(z, v.z_even, v.z_odd);
    if (SEISMIC_RECURRENT_NORM_STRIDE_0 == 1) {
        load8_contiguous<Norm>(reinterpret_cast<device const typename Norm::storage *>(norm) + i,
            v.norm_even, v.norm_odd);
    } else {
        RECURRENT_UNROLL for (uint j = 0; j < 4; ++j) {
            v.norm_even[j] = element::at<Norm>(norm, ulong(i + 2 * j) * SEISMIC_RECURRENT_NORM_STRIDE_0);
            v.norm_odd[j] = element::at<Norm>(norm, ulong(i + 2 * j + 1) * SEISMIC_RECURRENT_NORM_STRIDE_0);
        }
    }
    return v;
}

// Stores the gated columns i..i+7 of (row, head) given the head's inverse.
inline void store_gated8(thread const Gated8 &v, float inverse, element::Out<activation::Act> gated, ulong row,
    ulong head, uint i, constant ulong *seismic_words) {
    const float4 e = v.raw_even * inverse * v.norm_even, o = v.raw_odd * inverse * v.norm_odd;
    // `functions::output_gate` over four lanes.
    const bool sigmoid = int(uint(SEISMIC_PARAM_GATE_FUNCTION)) == functions::gate_sigmoid;
    const float4 ae = (sigmoid ? 1.0f : v.z_even) / (1.0f + metal::exp(-v.z_even));
    const float4 ao = (sigmoid ? 1.0f : v.z_odd) / (1.0f + metal::exp(-v.z_odd));
    float4 out_even, out_odd;
    RECURRENT_UNROLL for (uint j = 0; j < 4; ++j) {
        out_even[j] = activation::Act::round(e[j]) * activation::Act::round(ae[j]);
        out_odd[j] = activation::Act::round(o[j]) * activation::Act::round(ao[j]);
    }
    const element::Out<activation::Act> out = gated.offset(row * SEISMIC_RESULT_0_STRIDE_0
        + head * SEISMIC_RESULT_0_STRIDE_1);
    if (SEISMIC_RESULT_0_STRIDE_2 == 1 && (reinterpret_cast<ulong>(out.stored(i)) & 15u) == 0) {
        out.put8(i, out_even, out_odd);
    } else {
        RECURRENT_UNROLL for (uint j = 0; j < 4; ++j) {
            out.put((i + 2 * j) * SEISMIC_RESULT_0_STRIDE_2, out_even[j]);
            out.put((i + 2 * j + 1) * SEISMIC_RESULT_0_STRIDE_2, out_odd[j]);
        }
    }
}

// Gates every row of value head `head` (the step): W / 8 adjacent lanes per
// row, lane j owning columns 8j..8j+7, each sum the squares of their eight
// raw values in column order, and a butterfly over the lanes (zeros past the
// W / 8 owners up to the next power of two) gives each the head's square
// sum. This is the lane grouping of the projection GEMV
// staging. All threads of the threadgroup (whole simdgroups) call it.
inline void gate_head(arrive::coherent_device<const Storage> mixed, long covered, GateInput input,
    device const uchar *norm, element::Out<activation::Act> gated, ulong head, uint thread_index, uint threads,
    constant ulong *seismic_words) {
    constexpr uint LANES = SEISMIC_DIM_W / 8;
    static_assert(SEISMIC_DIM_W % 8 == 0 && LANES <= 32, "a head is gated over W / 8 lanes, up to 32");
    // A row's butterfly group: the power of two at or above LANES (LANES
    // itself when it is one). Lanes of the group past LANES read an owner's
    // columns, so every address lies in the row, but add zero and store
    // nothing.
    constexpr uint GROUP = LANES <= 1 ? 1 : LANES <= 2 ? 2 : LANES <= 4 ? 4 : LANES <= 8 ? 8 : LANES <= 16 ? 16 : 32;
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    const uint items = uint(SEISMIC_DIM_M) * GROUP;
    for (uint first = 0; first < items; first += threads) {
        const uint item = first + thread_index;
        const uint owner = item % GROUP;
        // Lanes past the rows repeat the last row, so every lane of a
        // butterfly group takes part; they store nothing.
        const ulong row = metal::min(ulong(item / GROUP), ulong(SEISMIC_DIM_M) - 1);
        const uint i = 8 * (owner % LANES);
        const Gated8 v = gated_inputs8(mixed, covered, input, norm, row, head, i, seismic_words);
        float squares = 0.0f;
        RECURRENT_UNROLL for (uint j = 0; j < 4; ++j) {
            squares = metal::fma(v.raw_even[j], v.raw_even[j], squares);
            squares = metal::fma(v.raw_odd[j], v.raw_odd[j], squares);
        }
        squares = owner < LANES ? squares : 0.0f;
        for (ushort offset = 1; offset < GROUP; offset <<= 1)
            squares += simd_shuffle_xor(squares, offset);
        if (item < items && owner < LANES)
            store_gated8(v, metal::rsqrt(squares / float(SEISMIC_DIM_W) + epsilon), gated, row, head, i,
                seismic_words);
    }
}

// Gates (row, head) with one simdgroup (the chunk): lane l sums the squares
// of columns l, l + 32, ... in order, then one simd_sum. This is the
// projection family's normalizing pre-pass order.
inline void gate_row(device const Storage *mixed, long covered, GateInput input, device const uchar *norm,
    element::Out<activation::Act> gated, ulong row, ulong head, uint lane, constant ulong *seismic_words) {
    const float epsilon = as_type<float>(uint(SEISMIC_PARAM_EPSILON));
    device const Storage *raw = mixed + raw_index(row, head, 0, seismic_words);
    const bool slotted = long(row) < covered;
    float squares = 0.0f;
    for (uint i = lane; i < SEISMIC_DIM_W; i += 32) {
        const float value = slotted ? activation::Act::load(raw[i]) : 0.0f;
        squares = metal::fma(value, value, squares);
    }
    const float inverse = metal::rsqrt(simd_sum(squares) / float(SEISMIC_DIM_W) + epsilon);
    for (uint i = 8 * lane; i < SEISMIC_DIM_W; i += 8 * 32)
        store_gated8(gated_inputs8(mixed, covered, input, norm, row, head, i, seismic_words), inverse, gated, row,
            head, i, seismic_words);
}

// A step entry's threadgroup (value head group.x, block group.y of ROWS
// state rows, slot `slot` = group.z) after the entry stages its blocks of
// SPAN rows: it advances the slot's rows under `rule` (`advance_rows`), and
// the last of the head's threadgroups to arrive (`arrivals[head]`, over every
// row block and slot) gates the head's rows into the result (`gate_head`,
// the rows from `covered` on from zero raw outputs).
template <uint LANE_ROWS, uint SPAN, typename Inputs, typename Rule>
inline void step(Inputs inputs, Rule rule, GateInput gate, device const uchar *norm,
    element::Out<activation::Act> gated, arrive::coherent_device<Storage> mixed,
    arrive::coherent_device<atomic_uint> arrivals,
    device const slab::Table<element::F32> *delta, device const slab::Table<element::F32> *tape, Slot slot,
    long covered, uint3 group, threadgroup float *query_block, threadgroup float *key_block,
    threadgroup float *value_block, threadgroup float *beta_block, threadgroup float *decay_block,
    threadgroup uint *last, uint thread_index, uint threads, uint simdgroup, uint lane,
    constant ulong *seismic_words) {
    const ulong head = group.x;
    const ulong block_row0 = ulong(group.y) * SEISMIC_TUNE_ROWS;
    const ulong row0 = block_row0 + ulong(simdgroup) * LANE_ROWS;
    if (slot.lo < slot.hi) {
        advance_rows<LANE_ROWS, SEISMIC_TUNE_ROWS, SPAN, SEISMIC_DIM_W, SEISMIC_TUNE_ROWS>(inputs,
            rule.gates(head, seismic_words), delta, tape, mixed, slot, slot.lo, head, block_row0, row0, query_block,
            key_block, value_block, beta_block, decay_block, thread_index, threads, simdgroup, lane, seismic_words);
    }
    const uint expected = uint(SEISMIC_DIM_W / SEISMIC_TUNE_ROWS * SEISMIC_DIM_B);
    if (!arrive::last(arrivals + head, expected, last, thread_index))
        return;
    gate_head(mixed, covered, gate, norm, gated, head, thread_index, threads, seismic_words);
}

// A step entry's threadgroup over pre-normalized q/k and pre-computed gates
// (`prepare_convolved`): advances with `advance_rows_prepared` (no q/k/v/gate
// threadgroup staging) and gates on arrival identically to `step`.
template <uint LANE_ROWS>
inline void step_prepared(PreparedConvolved prepared, GateInput gate, device const uchar *norm,
    element::Out<activation::Act> gated, arrive::coherent_device<Storage> mixed,
    arrive::coherent_device<atomic_uint> arrivals,
    device const slab::Table<element::F32> *delta, device const slab::Table<element::F32> *tape, Slot slot,
    long covered, uint3 group, threadgroup uint *last, uint thread_index, uint threads, uint simdgroup, uint lane,
    constant ulong *seismic_words) {
    const ulong head = group.x;
    const ulong row0 = ulong(group.y) * SEISMIC_TUNE_ROWS + ulong(simdgroup) * LANE_ROWS;
    if (slot.lo < slot.hi) {
        advance_rows_prepared<LANE_ROWS>(prepared, delta, tape, mixed, slot, slot.lo, head, row0, lane,
            seismic_words);
    }
    const uint expected = uint(SEISMIC_DIM_W / SEISMIC_TUNE_ROWS * SEISMIC_DIM_B);
    if (!arrive::last(arrivals + head, expected, last, thread_index))
        return;
    gate_head(mixed, covered, gate, norm, gated, head, thread_index, threads, seismic_words);
}

} // namespace recurrent
