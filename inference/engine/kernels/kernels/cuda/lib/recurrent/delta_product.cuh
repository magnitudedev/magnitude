// Shared device code of the CUDA Gated DeltaProduct entries
// (`delta_product_step`, `delta_product_chunk`; contracts in
// recurrent.seismic): rectangular [NV, DV, DK] state, P sequential Householder
// updates per token with one lower-clamped decay per token, window publication,
// row-sequential advance for step and chunk's short/post-stop rows, and
// gate-before-norm per-head output RMSNorm with `recurrent_norm[NV * DV]`.
// Activation tensors are canonical in their last axis.

#pragma once

#include "../core/activation.cuh"
#include "../core/arrive.cuh"
#include "../core/functions.cuh"
#include "versions.cuh"

namespace delta_product {

using element::u8;
using element::u16;
using element::u32;
using element::u64;
typedef activation::Act Act;
using Slot = versions::Slot;

constexpr int NK = static_cast<int>(SEISMIC_DIM_NK);
constexpr int NV = static_cast<int>(SEISMIC_DIM_NV);
constexpr int DK = static_cast<int>(SEISMIC_DIM_DK);
constexpr int DV = static_cast<int>(SEISMIC_DIM_DV);
constexpr int P = static_cast<int>(SEISMIC_DIM_P);
constexpr int C = static_cast<int>(SEISMIC_DIM_C);
constexpr int CH = (1 + P) * NK * DK + P * NV * DV;
// Columns of the projection's non-convolved segments:
// q (NK * DK) | k (P * NK * DK) | v (P * NV * DV) | z (NV * DV) | alpha (NV) | beta (P * NV).
constexpr int Z_OFF = CH;
constexpr int ALPHA_OFF = CH + NV * DV;
constexpr int BETA_OFF = ALPHA_OFF + NV;
// A tape row: innovations u [P, NV, DV], normalized keys k [P, NK, DK], decay d [NV].
constexpr int TAPE_U = 0;
constexpr int TAPE_K = P * NV * DV;
constexpr int TAPE_D = P * NV * DV + P * NK * DK;

// A lane's DK / 32 key columns in the sequential layout.
static_assert(DK % 32 == 0, "key head width divides into warp lanes");
constexpr int CPL = DK / 32;

// Slots of at most this many rows advance row-sequentially in either entry.
constexpr int SEQUENTIAL_ROWS = SEISMIC_CONST_SEQUENTIAL_ROWS;

// Rows whose prologue the sequential advance stages at once (~8 Householder
// substeps per barrier; keeps shared memory well within 48 KiB up to DK = 256,
// P = 4, BLOCK_ROWS = 64).
constexpr int SPAN = 8 / P;
static_assert(SPAN >= 2, "P in 1..=4 yields SPAN >= 2");

struct Inputs {
    const seismic_words_t *words;
    const u8 *projection;
    const float *convolution;
    const float *rate;
    const float *time_bias;
    versions::Slots slots;
    element::SlabOut<Act> window;
    element::SlabOut<element::F32> delta;
    element::SlabOut<element::F32> tape;
    float epsilon;
    float decay_min;
    bool grouped;
};

#define DELTA_PRODUCT_INPUTS()                                                                    \
    delta_product::Inputs {                                                                       \
        &seismic_words_value, SEISMIC_PTR(SEISMIC_BUFFER_PROJECTION),                             \
            reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_CONVOLUTION)),             \
            reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_RATE)),                    \
            reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_TIME_BIAS)),               \
            VERSIONS_SLOTS(),                                                                     \
            SEISMIC_OUT_WINDOW, SEISMIC_OUT_DELTA, SEISMIC_OUT_TAPE,                              \
            element::word_f32(SEISMIC_PARAM_NORM_EPSILON),                                        \
            element::word_f32(SEISMIC_PARAM_DECAY_MIN),                                           \
            SEISMIC_PARAM_GROUPED != 0                                                            \
    }

__device__ __forceinline__ Slot slot_of(const Inputs &in, u64 slot) {
    return versions::slot_of(in.slots, slot, *in.words);
}

__device__ __forceinline__ int tape_rows(const Inputs &in, const Slot &slot) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return versions::tape_rows(slot, static_cast<int>(SEISMIC_DIM_T));
}

__device__ __forceinline__ element::Out<element::F32> tape_row(const Inputs &in, int bank, int entry) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return versions::bank(in.tape, bank, SEISMIC_TAPE_STRIDE_0, seismic_words_value)
        .offset(static_cast<u64>(entry) * SEISMIC_TAPE_STRIDE_1);
}

__device__ __forceinline__ element::Stored<element::F32> tape_row_view(const Inputs &in, int bank, int entry) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return versions::bank_view(in.tape, bank, SEISMIC_TAPE_STRIDE_0, seismic_words_value)
        .offset(static_cast<u64>(entry) * SEISMIC_TAPE_STRIDE_1);
}

__device__ __forceinline__ int covered_end(const Inputs &in) {
    return versions::covered_end(in.slots, *in.words);
}

// Element (row, value head, state row) of the raw outputs, an [M, NV, DV]
// scratch in A.
__device__ __forceinline__ u64 raw_index(int row, int head, int state_row) {
    return (static_cast<u64>(row) * NV + head) * DV + state_row;
}

__device__ __forceinline__ float projection(const Inputs &in, u64 row, u64 column) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return element::at<Act>(in.projection, row * SEISMIC_PROJECTION_STRIDE_0 + column);
}

__device__ __forceinline__ element::Stored<Act> window_at(const Inputs &in, int bank, int tap, u64 channel) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return versions::bank_view(in.window, bank, SEISMIC_WINDOW_STRIDE_0, seismic_words_value)
        .offset(static_cast<u64>(tap) * SEISMIC_WINDOW_STRIDE_1 + channel);
}

// State row `state_row` of value head `head` in `bank`: DK contiguous floats.
__device__ __forceinline__ element::Out<element::F32> state_row(const Inputs &in, int bank, int head, int state_row) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return versions::bank(in.delta, bank, SEISMIC_DELTA_STRIDE_0, seismic_words_value)
        .offset(static_cast<u64>(head) * SEISMIC_DELTA_STRIDE_1 + static_cast<u64>(state_row) * SEISMIC_DELTA_STRIDE_2);
}

__device__ __forceinline__ element::Stored<element::F32> state_row_view(const Inputs &in, int bank, int head,
                                                                        int state_row) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    return versions::bank_view(in.delta, bank, SEISMIC_DELTA_STRIDE_0, seismic_words_value)
        .offset(static_cast<u64>(head) * SEISMIC_DELTA_STRIDE_1 + static_cast<u64>(state_row) * SEISMIC_DELTA_STRIDE_2);
}

__device__ __forceinline__ int key_head(const Inputs &in, int head) {
    return in.grouped ? head * NK / NV : head % NK;
}

__device__ __forceinline__ bool records_key(const Inputs &in, int head) {
    return in.grouped ? head % (NV / NK) == 0 : head < NK;
}

// log_decay = max(rate * softplus(alpha + time_bias), decay_min).
__device__ __forceinline__ float log_decay(const Inputs &in, int row, int head) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const float alpha = projection(in, row, ALPHA_OFF + head);
    const float shifted = alpha + in.time_bias[head * SEISMIC_TIME_BIAS_STRIDE_0];
    const float softplus = fmaxf(shifted, 0.0f) + logf(1.0f + expf(-fabsf(shifted)));
    return fmaxf(in.rate[head * SEISMIC_RATE_STRIDE_0] * softplus, in.decay_min);
}

// beta = sigmoid(projection[row, BETA_OFF + p * NV + head]).
__device__ __forceinline__ float beta(const Inputs &in, int row, int head, int p) {
    const float input = projection(in, row, BETA_OFF + p * NV + head);
    return 1.0f / (1.0f + expf(-input));
}

// Publish the slot's successor window: the C - 1 raw rows before the
// publication row, then the raw rows of its tape, moved bit-for-bit as stored.
__device__ __forceinline__ void publish_window(const Inputs &in, const Slot &slot, int part, int parts) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    constexpr int VEC = 16 / Act::bytes;
    static_assert(CH % VEC == 0, "window channels divide into 16-byte chunks");
    constexpr int CH_VECS = CH / VEC;
    const int rows = C - 1 + tape_rows(in, slot);
    const int total = rows * CH_VECS;
    const int per = (total + parts - 1) / parts;
    const int first = part * per;
    const int last = min(total, first + per);
    if (first >= last) return;
    const element::Stored<Act> source =
        versions::bank_view(in.window, slot.source, SEISMIC_WINDOW_STRIDE_0, seismic_words_value);
    const element::Out<Act> target =
        versions::bank(in.window, slot.target, SEISMIC_WINDOW_STRIDE_0, seismic_words_value);
    const int first_row = first / CH_VECS;
    const int last_row = (last - 1) / CH_VECS;
    for (int row = first_row; row <= last_row; ++row) {
        const int row_base = row * CH_VECS;
        const int col_lo = max(first, row_base) - row_base;
        const int col_hi = min(last, row_base + CH_VECS) - row_base;
        const int position = slot.stop + row - (C - 1);
        const element::Stored<Act> from_row =
            position < 0
                ? source.offset(static_cast<u64>(slot.taped + C - 1 + position) * SEISMIC_WINDOW_STRIDE_1)
                : element::stored<Act>(
                      in.projection, static_cast<u64>(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0);
        const element::Out<Act> to_row = target.offset(static_cast<u64>(row) * SEISMIC_WINDOW_STRIDE_1);
        for (int col = col_lo + static_cast<int>(threadIdx.x); col < col_hi; col += blockDim.x) {
            const u64 channel = static_cast<u64>(col) * VEC;
            to_row.move_stored(channel, from_row.offset(channel), VEC);
        }
    }
}

template <int N>
__device__ __forceinline__ void load_f32_span(const element::Stored<element::F32> &row, u64 offset,
                                              float (&values)[N]) {
    constexpr u64 ALIGN = N % 4 == 0 ? 16u : (N % 2 == 0 ? 8u : 4u);
    if ((reinterpret_cast<u64>(row.bytes(offset)) & (ALIGN - 1)) == 0) {
        row.span(offset, values);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) values[i] = row.at(offset + i);
    }
}

template <int N>
__device__ __forceinline__ void load_f32_span_ptr(const float *src, float (&values)[N]) {
    constexpr u64 ALIGN = N % 4 == 0 ? 16u : (N % 2 == 0 ? 8u : 4u);
    if constexpr (N % 4 == 0) {
        if ((reinterpret_cast<u64>(src) & 15u) == 0) {
            element::f32_span<N>(src, values);
            return;
        }
    }
    if constexpr (N % 2 == 0) {
        if ((reinterpret_cast<u64>(src) & 7u) == 0) {
            const float2 *vec = reinterpret_cast<const float2 *>(src);
#pragma unroll
            for (int k = 0; k < N / 2; ++k) {
                const float2 w = vec[k];
                values[2 * k] = w.x;
                values[2 * k + 1] = w.y;
            }
            return;
        }
    }
    (void)ALIGN;
#pragma unroll
    for (int i = 0; i < N; ++i) values[i] = src[i];
}

template <int N>
__device__ __forceinline__ void put_f32_span(const element::Out<element::F32> &row, u64 offset,
                                             const float (&values)[N]) {
    constexpr u64 ALIGN = N % 4 == 0 ? 16u : (N % 2 == 0 ? 8u : 4u);
    if ((reinterpret_cast<u64>(row.stored(offset)) & (ALIGN - 1)) == 0) {
        row.put_span(offset, values);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) row.put(offset + i, values[i]);
    }
}

template <class E>
__device__ __forceinline__ void unpack_word(u32 bits, float *out) {
    if constexpr (E::bytes == 4) {
        out[0] = __uint_as_float(bits);
    } else {
        const float2 pair = E::unpack2(bits);
        out[0] = pair.x;
        out[1] = pair.y;
    }
}

// Alignment-safe vector loader for `N` contiguous elements of E.
// `COHERENT` reads through L2 (`__ldcg`); `NC` reads through the non-coherent
// read-only path (`seismic_ld_nc_*`) when `COHERENT` is false.
template <class E, int N, bool COHERENT, bool NC = false>
__device__ __forceinline__ void load_span(const u8 *base, u64 index, float (&out)[N]) {
    constexpr int bytes = N * E::bytes;
    constexpr int per_word = 4 / E::bytes;
    const u8 *address = base + index * E::bytes;
    if constexpr (bytes % 16 == 0) {
        if ((reinterpret_cast<u64>(address) & 15u) == 0) {
            const uint4 *src = reinterpret_cast<const uint4 *>(address);
#pragma unroll
            for (int chunk = 0; chunk < bytes / 16; ++chunk) {
                uint4 word;
                if constexpr (COHERENT) {
                    word = __ldcg(src + chunk);
                } else if constexpr (NC) {
                    word = seismic_ld_nc_v4(address + chunk * 16);
                } else {
                    word = src[chunk];
                }
                unpack_word<E>(word.x, out + chunk * 4 * per_word + 0 * per_word);
                unpack_word<E>(word.y, out + chunk * 4 * per_word + 1 * per_word);
                unpack_word<E>(word.z, out + chunk * 4 * per_word + 2 * per_word);
                unpack_word<E>(word.w, out + chunk * 4 * per_word + 3 * per_word);
            }
            return;
        }
    }
    if constexpr (bytes % 8 == 0) {
        if ((reinterpret_cast<u64>(address) & 7u) == 0) {
            const uint2 *src = reinterpret_cast<const uint2 *>(address);
#pragma unroll
            for (int chunk = 0; chunk < bytes / 8; ++chunk) {
                uint2 word;
                if constexpr (COHERENT) {
                    word = __ldcg(src + chunk);
                } else if constexpr (NC) {
                    word = seismic_ld_nc_v2(address + chunk * 8);
                } else {
                    word = src[chunk];
                }
                unpack_word<E>(word.x, out + chunk * 2 * per_word + 0 * per_word);
                unpack_word<E>(word.y, out + chunk * 2 * per_word + 1 * per_word);
            }
            return;
        }
    }
    if constexpr (bytes % 4 == 0) {
        if ((reinterpret_cast<u64>(address) & 3u) == 0) {
            const u32 *src = reinterpret_cast<const u32 *>(address);
#pragma unroll
            for (int chunk = 0; chunk < bytes / 4; ++chunk) {
                u32 word;
                if constexpr (COHERENT) {
                    word = __ldcg(src + chunk);
                } else if constexpr (NC) {
                    word = seismic_ld_nc_u32(address + chunk * 4);
                } else {
                    word = src[chunk];
                }
                unpack_word<E>(word, out + chunk * per_word);
            }
            return;
        }
    }
    const typename E::storage *src = reinterpret_cast<const typename E::storage *>(base) + index;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if constexpr (COHERENT) {
            out[i] = E::load(__ldcg(src + i));
        } else {
            out[i] = E::load(src[i]);
        }
    }
}

// Shared memory of the sequential advance of a block owning BLOCK_ROWS state
// rows of one value head, for a span of SPAN rows.
template <int BLOCK_ROWS>
struct SequentialShared {
    float query[SPAN][DK];
    float key[SPAN][P][DK];
    float value[SPAN][P][BLOCK_ROWS];
    float decay[SPAN];
    float beta[SPAN][P];
};

struct Taps {
    const u8 *row[C];
};

__device__ __forceinline__ Taps convolution_taps(const Inputs &in, const Slot &slot,
                                                 const element::Stored<Act> &window, int local) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    Taps taps;
#pragma unroll
    for (int tap = 0; tap < C - 1; ++tap) {
        const int position = local + tap - (C - 1);
        taps.row[tap] =
            position < 0
                ? window.bytes(static_cast<u64>(slot.taped + C - 1 + position) * SEISMIC_WINDOW_STRIDE_1)
                : in.projection + static_cast<u64>(slot.lo + position) * SEISMIC_PROJECTION_STRIDE_0 * Act::bytes;
    }
    taps.row[C - 1] = in.projection + static_cast<u64>(slot.lo + local) * SEISMIC_PROJECTION_STRIDE_0 * Act::bytes;
    return taps;
}

__device__ __forceinline__ float convolved(const Inputs &in, const Taps &taps, int channel) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const float *weights = in.convolution + static_cast<u64>(channel) * SEISMIC_CONVOLUTION_STRIDE_0;
    float sum = weights[(C - 1) * SEISMIC_CONVOLUTION_STRIDE_1] *
                element::at<Act>(taps.row[C - 1], static_cast<u64>(channel));
#pragma unroll
    for (int tap = 0; tap < C - 1; ++tap)
        sum = __fmaf_rn(weights[tap * SEISMIC_CONVOLUTION_STRIDE_1],
                        element::at<Act>(taps.row[tap], static_cast<u64>(channel)), sum);
    return sum / (1.0f + expf(-sum));
}

__device__ __forceinline__ void convolved4(const Inputs &in, const Taps &taps, int channel, float (&out)[4]) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    constexpr u64 ALIGN = 4u * Act::bytes;
    float x[C][4];
#pragma unroll
    for (int tap = 0; tap < C; ++tap) {
        const u8 *base = taps.row[tap] + static_cast<u64>(channel) * Act::bytes;
        if ((reinterpret_cast<u64>(base) & (ALIGN - 1)) == 0) {
            element::span<Act, 4, false>(base, 0, x[tap]);
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) x[tap][c] = element::at<Act>(base, static_cast<u64>(c));
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float *weights = in.convolution + static_cast<u64>(channel + c) * SEISMIC_CONVOLUTION_STRIDE_0;
        float sum = weights[(C - 1) * SEISMIC_CONVOLUTION_STRIDE_1] * x[C - 1][c];
#pragma unroll
        for (int tap = 0; tap < C - 1; ++tap)
            sum = __fmaf_rn(weights[tap * SEISMIC_CONVOLUTION_STRIDE_1], x[tap][c], sum);
        out[c] = sum / (1.0f + expf(-sum));
    }
}

// A warp's ROWS state rows in the sequential layout: lane l holds key columns
// [l * DK / 32, (l + 1) * DK / 32) of each.
template <int ROWS>
using WarpRows = float[ROWS][CPL];

template <int ROWS>
__device__ __forceinline__ void load_rows(const Inputs &in, int bank, int head, int first_row,
                                          WarpRows<ROWS> &state) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int lane = threadIdx.x % 32;
    const element::Stored<element::F32> base = state_row_view(in, bank, head, first_row);
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        base.offset(static_cast<u64>(r) * SEISMIC_DELTA_STRIDE_2).span(lane * CPL, state[r]);
}

template <int ROWS>
__device__ __forceinline__ void store_rows(const Inputs &in, int bank, int head, int first_row,
                                           const WarpRows<ROWS> &state) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int lane = threadIdx.x % 32;
    const element::Out<element::F32> base = state_row(in, bank, head, first_row);
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        base.offset(static_cast<u64>(r) * SEISMIC_DELTA_STRIDE_2).put_span(lane * CPL, state[r]);
}

// Replay `slot.taped` tape rows: decay ONCE (`S *= d`), then apply P sequential
// rank-1 updates `for p in 0..P: S = fma(u[p], k[p], S)`.
template <int ROWS>
__device__ __forceinline__ void load_version(const Inputs &in, const Slot &slot, int head, int first_row,
                                             WarpRows<ROWS> &state) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    load_rows<ROWS>(in, slot.source, head, first_row, state);
    if (slot.taped <= 0) return;
    const int lane = threadIdx.x % 32;
    const int key = key_head(in, head);
    const element::Stored<element::F32> tape_bank = tape_row_view(in, slot.source, 0);
    for (int entry = 0; entry < slot.taped; ++entry) {
        const element::Stored<element::F32> row =
            tape_bank.offset(static_cast<u64>(entry) * SEISMIC_TAPE_STRIDE_1);
        const float factor = row.at(TAPE_D + head);
#pragma unroll
        for (int s = 0; s < ROWS; ++s) {
#pragma unroll
            for (int c = 0; c < CPL; ++c) state[s][c] *= factor;
        }
#pragma unroll
        for (int p = 0; p < P; ++p) {
            float k[CPL];
            load_f32_span(row, static_cast<u64>(TAPE_K + (p * NK + key) * DK + lane * CPL), k);
#pragma unroll
            for (int s = 0; s < ROWS; ++s) {
                const float u = row.at(TAPE_U + (p * NV + head) * DV + first_row + s);
#pragma unroll
                for (int c = 0; c < CPL; ++c) state[s][c] = __fmaf_rn(u, k[c], state[s][c]);
            }
        }
    }
}

// Row-sequential DeltaProduct advance over [begin, slot.hi).
template <int ROWS, int BLOCK_ROWS>
__device__ __forceinline__ void advance_rows(const Inputs &in, const Slot &slot, int begin, int head, int block_row,
                                             int first_row, WarpRows<ROWS> &state, u8 *mixed,
                                             SequentialShared<BLOCK_ROWS> &shared) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps = blockDim.x / 32;
    const int key_row = key_head(in, head);
    const int publish = slot.lo + slot.stop;
    const int taped = tape_rows(in, slot);
    const element::Stored<Act> window_source =
        versions::bank_view(in.window, slot.source, SEISMIC_WINDOW_STRIDE_0, seismic_words_value);
    const element::Out<element::F32> tape_target =
        taped > 0 ? tape_row(in, slot.target, 0) : element::Out<element::F32>(nullptr);
    const bool records = first_row == 0;
    const bool records_keys = records && records_key(in, head);
    if (begin == slot.lo && slot.stop == 0) store_rows<ROWS>(in, slot.target, head, first_row, state);

    const float root = rsqrtf(static_cast<float>(DK));
    for (int first = begin; first < slot.hi; first += SPAN) {
        const int count = min(SPAN, slot.hi - first);
        // Warp tasks: q (count), k[0..P] (P * count), gates (count).
        const int total_tasks = (P + 2) * count;
        for (int task = warp; task < total_tasks; task += warps) {
            if (task < (1 + P) * count) {
                const bool is_query = task < count;
                const int r = is_query ? task : (task - count) / P;
                const int p = is_query ? 0 : (task - count) % P;
                const int row = first + r;
                const int channel =
                    (is_query ? key_row * DK : NK * DK + (p * NK + key_row) * DK) + lane * CPL;
                const Taps taps = convolution_taps(in, slot, window_source, row - slot.lo);
                float values[CPL];
                if constexpr (CPL % 4 == 0) {
#pragma unroll
                    for (int c = 0; c < CPL; c += 4) {
                        float quad[4];
                        convolved4(in, taps, channel + c, quad);
#pragma unroll
                        for (int i = 0; i < 4; ++i) values[c + i] = quad[i];
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < CPL; ++c) values[c] = convolved(in, taps, channel + c);
                }
                float squares = 0.0f;
#pragma unroll
                for (int c = 0; c < CPL; ++c) squares = __fmaf_rn(values[c], values[c], squares);
                const float inverse = rsqrtf(seismic_warp_sum_f32(squares) + in.epsilon) * (is_query ? root : 1.0f);
#pragma unroll
                for (int c = 0; c < CPL; ++c) values[c] *= inverse;
                float *dst = is_query ? shared.query[r] : shared.key[r][p];
                element::f32_span_store<CPL>(dst + lane * CPL, values);
            } else {
                const int r = task - (1 + P) * count;
                const int row = first + r;
                if (lane == 0) {
                    shared.decay[r] = expf(log_decay(in, row, head));
#pragma unroll
                    for (int p = 0; p < P; ++p) shared.beta[r][p] = beta(in, row, head, p);
                }
            }
        }
        // Value channels v[r][p][col], from the last thread down.
        const int total_v = count * P * BLOCK_ROWS;
        for (int item = blockDim.x - 1 - threadIdx.x; item < total_v; item += blockDim.x) {
            const int r = item / (P * BLOCK_ROWS);
            const int rem = item % (P * BLOCK_ROWS);
            const int p = rem / BLOCK_ROWS;
            const int col = rem % BLOCK_ROWS;
            const Taps taps = convolution_taps(in, slot, window_source, first + r - slot.lo);
            const int channel = (1 + P) * NK * DK + (p * NV + head) * DV + block_row + col;
            shared.value[r][p][col] = convolved(in, taps, channel);
        }
        __syncthreads();

        for (int r = 0; r < count; ++r) {
            const int row = first + r;
            const float factor = shared.decay[r];
            const bool recording = row >= publish && row - publish < taped;
            const element::Out<element::F32> entry =
                recording ? tape_target.offset(static_cast<u64>(row - publish) * SEISMIC_TAPE_STRIDE_1)
                          : element::Out<element::F32>(nullptr);

            // Decay ONCE per token.
#pragma unroll
            for (int s = 0; s < ROWS; ++s) {
#pragma unroll
                for (int c = 0; c < CPL; ++c) state[s][c] *= factor;
            }
            if (recording && records && lane == 0) entry.put(TAPE_D + head, factor);

            // P sequential Householder delta updates without intermediate decay.
#pragma unroll
            for (int p = 0; p < P; ++p) {
                float k[CPL];
                element::f32_span(shared.key[r][p] + lane * CPL, k);
                if (recording && records_keys) {
                    put_f32_span(entry, static_cast<u64>(TAPE_K + (p * NK + key_row) * DK + lane * CPL), k);
                }
                float remembered[ROWS];
#pragma unroll
                for (int s = 0; s < ROWS; ++s) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < CPL; ++c) sum = __fmaf_rn(state[s][c], k[c], sum);
                    remembered[s] = sum;
                }
#pragma unroll
                for (int s = 0; s < ROWS; ++s) remembered[s] = seismic_warp_sum_f32(remembered[s]);
                const float b = shared.beta[r][p];
#pragma unroll
                for (int s = 0; s < ROWS; ++s) {
                    const float v = shared.value[r][p][first_row - block_row + s];
                    const float residual = (v - remembered[s]) * b;
                    if (recording && lane == s) entry.put(TAPE_U + (p * NV + head) * DV + first_row + s, residual);
#pragma unroll
                    for (int c = 0; c < CPL; ++c) state[s][c] = __fmaf_rn(residual, k[c], state[s][c]);
                }
            }

            // Output o = S * q after all P updates.
            float q[CPL];
            element::f32_span(shared.query[r] + lane * CPL, q);
            float output[ROWS];
#pragma unroll
            for (int s = 0; s < ROWS; ++s) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < CPL; ++c) sum = __fmaf_rn(state[s][c], q[c], sum);
                output[s] = sum;
            }
#pragma unroll
            for (int s = 0; s < ROWS; ++s) output[s] = seismic_warp_sum_f32(output[s]);
            if (lane < ROWS) {
                float value = output[0];
#pragma unroll
                for (int s = 1; s < ROWS; ++s)
                    if (lane == s) value = output[s];
                element::put<Act>(mixed, raw_index(row, head, first_row + lane), value);
            }
            if (row + 1 == publish) store_rows<ROWS>(in, slot.target, head, first_row, state);
        }
        if (first + SPAN < slot.hi) __syncthreads();
    }
}

// GateBeforeNorm output gating for (row, head) by one warp:
//   pre[r] = float(A(mixed[row, head, r])) * output_gate(float(z[row, head, r]), gate_function)
//   inv    = rsqrtf(mean(pre^2) + eps)
//   gated  = A(pre[r] * inv * float(recurrent_norm[head * DV + r]))
template <class NORM, bool COHERENT>
__device__ __forceinline__ void gate_warp(const Inputs &in, const u8 *mixed, const u8 *norm, float eps,
                                          const element::Out<Act> &gated, int row, int head, bool covered) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int lane = threadIdx.x % 32;
    const int gate_fn = static_cast<int>(SEISMIC_PARAM_GATE_FUNCTION);
    const u64 out_base = static_cast<u64>(row) * SEISMIC_RESULT_0_STRIDE_0 +
                         static_cast<u64>(head) * SEISMIC_RESULT_0_STRIDE_1;
    if constexpr (DV % 32 == 0) {
        constexpr int CPL_V = DV / 32;
        const int col0 = lane * CPL_V;
        float values[CPL_V];
        if (covered) {
            load_span<Act, CPL_V, COHERENT>(mixed, raw_index(row, head, col0), values);
        } else {
#pragma unroll
            for (int c = 0; c < CPL_V; ++c) values[c] = 0.0f;
        }
        float z_values[CPL_V];
        load_span<Act, CPL_V, false>(
            in.projection,
            static_cast<u64>(row) * SEISMIC_PROJECTION_STRIDE_0 + static_cast<u64>(Z_OFF) +
                static_cast<u64>(head) * DV + col0,
            z_values);
        float norm_values[CPL_V];
        if (SEISMIC_RECURRENT_NORM_STRIDE_0 == 1) {
            load_span<NORM, CPL_V, false>(norm, static_cast<u64>(head) * DV + col0, norm_values);
        } else {
#pragma unroll
            for (int c = 0; c < CPL_V; ++c) {
                norm_values[c] = element::at<NORM>(
                    norm, (static_cast<u64>(head) * DV + col0 + c) * SEISMIC_RECURRENT_NORM_STRIDE_0);
            }
        }
        float pre[CPL_V];
        float total = 0.0f;
#pragma unroll
        for (int c = 0; c < CPL_V; ++c) {
            pre[c] = values[c] * functions::output_gate(gate_fn, z_values[c]);
            total = __fmaf_rn(pre[c], pre[c], total);
        }
        total = seismic_warp_sum_f32(total);
        const float inverse = rsqrtf(total / static_cast<float>(DV) + eps);
        float out_values[CPL_V];
#pragma unroll
        for (int c = 0; c < CPL_V; ++c) out_values[c] = pre[c] * inverse * norm_values[c];
        constexpr u64 OUT_ALIGN = Act::bytes == 4 ? (CPL_V % 4 == 0 ? 16u : (CPL_V % 2 == 0 ? 8u : 4u)) : 2u;
        if (SEISMIC_RESULT_0_STRIDE_2 == 1 &&
            (reinterpret_cast<u64>(gated.stored(out_base + col0)) & (OUT_ALIGN - 1)) == 0) {
            gated.put_span(out_base + col0, out_values);
        } else {
#pragma unroll
            for (int c = 0; c < CPL_V; ++c) {
                gated.put(out_base + static_cast<u64>(col0 + c) * SEISMIC_RESULT_0_STRIDE_2, out_values[c]);
            }
        }
    } else {
        constexpr int MAX_PER_LANE = (DV + 31) / 32;
        float pre[MAX_PER_LANE];
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            const int col = lane + 32 * i;
            if (col < DV) {
                float raw = 0.0f;
                if (covered) {
                    if constexpr (COHERENT) {
                        const auto *src =
                            reinterpret_cast<const typename Act::storage *>(mixed) + raw_index(row, head, col);
                        raw = Act::load(__ldcg(src));
                    } else {
                        raw = element::at<Act>(mixed, raw_index(row, head, col));
                    }
                }
                const float z = projection(in, row, static_cast<u64>(Z_OFF) + static_cast<u64>(head) * DV + col);
                pre[i] = raw * functions::output_gate(gate_fn, z);
                total = __fmaf_rn(pre[i], pre[i], total);
            } else {
                pre[i] = 0.0f;
            }
        }
        total = seismic_warp_sum_f32(total);
        const float inverse = rsqrtf(total / static_cast<float>(DV) + eps);
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            const int col = lane + 32 * i;
            if (col < DV) {
                const float nw = element::at<NORM>(
                    norm, (static_cast<u64>(head) * DV + col) * SEISMIC_RECURRENT_NORM_STRIDE_0);
                gated.put(out_base + static_cast<u64>(col) * SEISMIC_RESULT_0_STRIDE_2, pre[i] * inverse * nw);
            }
        }
    }
}

template <class NORM>
__device__ __forceinline__ void gate_row(const Inputs &in, const u8 *mixed, const u8 *norm, float eps,
                                         const element::Out<Act> &gated, int row) {
    const bool covered = row < covered_end(in);
    const int warps = blockDim.x / 32;
    for (int head = threadIdx.x / 32; head < NV; head += warps)
        gate_warp<NORM, false>(in, mixed, norm, eps, gated, row, head, covered);
}

template <class NORM>
__device__ __forceinline__ void gate_head(const Inputs &in, const u8 *mixed, const u8 *norm, float eps,
                                          const element::Out<Act> &gated, int head) {
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int covered = covered_end(in);
    for (int row = threadIdx.x / 32; row < static_cast<int>(SEISMIC_DIM_M); row += blockDim.x / 32)
        gate_warp<NORM, true>(in, mixed, norm, eps, gated, row, head, row < covered);
}

// Row-sequential step entry body (`delta_product_step`).
template <unsigned ROWS, unsigned WARPS, class NORM>
__device__ __forceinline__ void step(const Inputs &in, u8 *mixed, unsigned *arrivals, const u8 *norm, float eps,
                                     const element::Out<Act> &gated) {
    constexpr int BLOCK_ROWS = ROWS * WARPS;
    static_assert(DV % BLOCK_ROWS == 0, "state rows split evenly");
    [[maybe_unused]] const seismic_words_t &seismic_words_value = *in.words;
    const int head = blockIdx.x;
    const int block_row = blockIdx.y * BLOCK_ROWS;
    const int first_row = block_row + threadIdx.x / 32 * ROWS;

    // PDL invariant: `slot_of` and `load_version` read only control metadata
    // and the prior step's `delta`/`tape` state (never written by the
    // immediate predecessor `delta_product_project`), so they may overlap the
    // predecessor's tail before `seismic_dependency_wait()` fences `in.projection`.
    const Slot slot = slot_of(in, blockIdx.z);
    if (slot.lo < slot.hi) {
        WarpRows<ROWS> state;
        load_version<ROWS>(in, slot, head, first_row, state);
        seismic_dependency_wait();
        if (static_cast<u64>(gridDim.x) * gridDim.y * gridDim.z <= static_cast<u64>(SEISMIC_DEVICE_UNITS) * 2ull)
            seismic_dependents_launch();
        publish_window(in, slot, head * gridDim.y + blockIdx.y, NV * gridDim.y);
        __shared__ __align__(16) SequentialShared<BLOCK_ROWS> shared;
        advance_rows<ROWS, BLOCK_ROWS>(in, slot, slot.lo, head, block_row, first_row, state, mixed, shared);
    } else {
        seismic_dependency_wait();
        if (static_cast<u64>(gridDim.x) * gridDim.y * gridDim.z <= static_cast<u64>(SEISMIC_DEVICE_UNITS) * 2ull)
            seismic_dependents_launch();
    }

    __shared__ unsigned last;
    if (!arrive::last(arrivals + head, gridDim.y * gridDim.z, &last)) return;
    gate_head<NORM>(in, mixed, norm, eps, gated, head);
}

}  // namespace delta_product
