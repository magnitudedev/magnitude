// Shared pieces of the attention entries (`attention_decode`,
// `attention_prefill` and their affine K8/V4 history forms
// `attention_{decode,prefill}_k8v4`; contract in attention.seismic): the
// per-head preparation (optional RMS norm, amplitude-scaled rotary table) held
// in one simdgroup's registers, a row's span walk, decode partition bounds, the
// online-softmax absorb (dense and corrected affine), the fixed-order merge of
// partial states, the decode partition publication and gated merge, the K/V
// append, the affine codec (encode on append, per-lane code access) and the
// prefill bodies (on simdgroup matrices, or on Metal 4 tensor operations where
// the device has them and the tile fits). Each kernel keeps its own loop
// structure and calls these.
//
// Every entry defines its form before including this library: ATTENTION_I
// interleaved gate columns after each query head's W columns (0 or W),
// ATTENTION_U separate gate values per query head (0, 1 or W), and whether
// the layer has fresh rows (ATTENTION_FRESH), a key norm (ATTENTION_NORM, N), a
// query norm (ATTENTION_QUERY_NORM, NQ; entries without queries define it 0)
// and a value norm (ATTENTION_VALUE_NORM). A dense entry whose values are
// the stored keys (VK = 1) defines ATTENTION_STORED_KEY to 1: a fresh value
// is the prepared key, history values are read from the key plane
// (`values_plane`), and only the key is appended. Every entry declares the rotary
// layout statics RA and RT (`rotate_pairs`), which place each pair's columns. An entry with attention sinks (SK = 1)
// defines ATTENTION_SINKS to 1 and passes its `sinks` to the bodies that
// normalize an output (`divisor`).
//
// Every dense operand is bound canonically (row-major, unit innermost stride),
// so rows are addressed from their logical offsets. Activations are addressed
// as the element's MSL scalar. Preparation is rounded explicitly by
// activation::Act before conversion to the history's physical operand type.

#include "../core/activation.h"
#include "../core/head.h"
#include "../core/reduce.h"
#include "../core/rotary.h"
#include "../core/rounding.h"
#include <seismic/slab.h>

// Head width, and the contiguous columns each of a simdgroup's 32 lanes owns.
#define ATTENTION_W (2 * SEISMIC_DIM_P + SEISMIC_DIM_S)
#define ATTENTION_E (ATTENTION_W / 32)
#define ATTENTION_LOG2E 1.4426950408889634f

#ifndef ATTENTION_SINKS
#define ATTENTION_SINKS 0
#endif

#ifndef ATTENTION_STORED_KEY
#define ATTENTION_STORED_KEY 0
#endif

// Loops over register arrays (8x8 fragments, per-lane columns) must unroll
// fully: a dynamically indexed array lives in stack memory, which costs the
// streaming kernels a factor of 2-3. Staging loops stay rolled so their loads
// do not raise the register budget next to the accumulators.
#define ATTENTION_UNROLL _Pragma("clang loop unroll(full)")
#define ATTENTION_ROLLED _Pragma("clang loop unroll(disable)")

// The rotated 2P columns start at ATTENTION_ROTARY_FIRST (the trailing ones
// with RT = 1); within them pair p is (p, p + P), or (2p, 2p + 1) with
// ATTENTION_ROTARY_ADJACENT (RA = 1).
#define ATTENTION_ROTARY_FIRST (SEISMIC_DIM_RT != 0 ? SEISMIC_DIM_S : 0)
#define ATTENTION_ROTARY_ADJACENT (SEISMIC_DIM_RA != 0)

static_assert(ATTENTION_W % 32 == 0, "attention head width must be a multiple of 32");

namespace attention {

// The dense entries' trained key rounding from their `KR` and four `key_*`
// scalars (`rounding.seismic`): the scalars under KR = 1, none (block 0)
// under KR = 0. Each entry that declares KR passes its own.
inline rounding::Rounding key_rounding(bool kr, uint block, uint element, uint scale, uint amax_floor) {
    return kr ? rounding::of(block, element, scale, amax_floor) : rounding::none();
}

// The activation element's MSL scalar.
typedef activation::Act::native Scalar;

// The entry's head rows and their rotary pairs (`rotary::layout`).
typedef rotary::layout<ATTENTION_W, SEISMIC_DIM_P, ATTENTION_ROTARY_FIRST, ATTENTION_ROTARY_ADJACENT> head_layout;
typedef head_layout::table rotary_table;

// Appends lane `lane`'s columns of one kv head row at history row
// `destination` (the caller skips rows without a destination). The history's
// owner handle owns publication rounding and its storage payload.
inline void append(element::Out<activation::Act> history, int destination, uint kv_head, uint lane,
    thread const float (&x)[ATTENTION_E]) {
    const ulong target = (ulong(destination) * SEISMIC_DIM_KV + kv_head) * ATTENTION_W + lane * ATTENTION_E;
    if constexpr (ATTENTION_E % 4 == 0) {
        constexpr uint COUNT = ATTENTION_E % 4 == 0 ? ATTENTION_E : 0;
        ATTENTION_UNROLL
        for (uint i = 0; i < COUNT; i += 4)
            history.put4(target + i, float4(x[i], x[i + 1], x[i + 2], x[i + 3]));
    } else if constexpr (ATTENTION_E % 2 == 0) {
        constexpr uint COUNT = ATTENTION_E % 2 == 0 ? ATTENTION_E : 0;
        ATTENTION_UNROLL
        for (uint i = 0; i < COUNT; i += 2)
            history.put2(target + i, x[i], x[i + 1]);
    } else {
        ATTENTION_UNROLL
        for (uint i = 0; i < ATTENTION_E; ++i)
            history.put(target + i, x[i]);
    }
}

// A dense plane as its owner's slab table, typed by the activation element: only the write path
// (`dense_planes`) holds it; reads take its plain address table (`slab::reads`).
typedef slab::Table<activation::Act> history_plane;

// Keys per decode partition for a row seeing `total` keys: at least `span`,
// and few enough that `parts` partitions cover the row. Never zero.
inline uint partition_span(uint total, uint span, uint parts) {
    return metal::max(span, (total + parts - 1) / parts);
}

// The decode key rule (`attention.seismic`): a decode row's `units` (keys,
// or the matrix form's key tiles: its visible ones, then its picks') give
// partition p the contiguous run [p run, (p + 1) run) of them, run =
// partition_span(units, floor, parts); the first decode_active partitions hold
// any. The walks and the merge both take them from here.
inline uint decode_active(uint units, uint floor, uint parts) {
    const uint run = partition_span(units, floor, parts);
    return (units + run - 1) / run;
}

constexpr uint sums_pow2(uint n) { return n <= 1 ? 1 : 2 * sums_pow2((n + 1) / 2); }
constexpr uint sums_log2(uint p) { return p <= 1 ? 0 : 1 + sums_log2(p / 2); }

// The simdgroup sums of a lane's H x N scores, each returned on every lane. A
// halving exchange sums them transposed: each step keeps half of the
// remaining values and sends the partner the other half, so after
// min(5, log2 H N) steps a lane holds H N / 32 sums (one when H N <= 32), of
// the indices its lane bits select; the remaining offsets sum within them and
// a broadcast returns every sum. About 2 H N shuffles against 5 H N for
// independent sums; the lanes' addition order is fixed.
template <uint H, uint N>
inline void score_sums(thread float (&score)[H][N], uint lane) {
    constexpr uint COUNT = H * N;
    constexpr uint P = sums_pow2(COUNT);
    constexpr uint HALVINGS = sums_log2(P) < 5 ? sums_log2(P) : 5;
    constexpr uint HELD = P >> HALVINGS;
    float y[P];
    ATTENTION_UNROLL
    for (uint i = 0; i < P; ++i)
        y[i] = i < COUNT ? score[i / N][i % N] : 0.0f;
    ATTENTION_UNROLL
    for (uint step = 0; step < 5; ++step) {
        const ushort offset = ushort(16u >> step);
        if (step < HALVINGS) {
            const uint half_count = P >> (step + 1);
            const bool upper = (lane & offset) != 0;
            ATTENTION_UNROLL
            for (uint i = 0; i < P / 2; ++i) {
                if (i < half_count) {
                    const float keep = upper ? y[i + half_count] : y[i];
                    const float send = upper ? y[i] : y[i + half_count];
                    y[i] = keep + simd_shuffle_xor(send, offset);
                }
            }
        } else {
            ATTENTION_UNROLL
            for (uint i = 0; i < HELD; ++i)
                y[i] += simd_shuffle_xor(y[i], offset);
        }
    }
    ATTENTION_UNROLL
    for (uint j = 0; j < COUNT; ++j)
        score[j / N][j % N] = simd_shuffle(y[j % HELD], ushort((j / HELD) << (5 - HALVINGS)));
}

// The online-softmax state of H query heads over one simdgroup's keys, in the
// exp2 domain, absorbing N keys at a time.
template <uint H, uint N>
inline void absorb_heads(thread const float (&q)[H][ATTENTION_E],
    thread const float (&k)[N][ATTENTION_E], thread const float (&v)[N][ATTENTION_E],
    thread float (&maximum)[H], thread float (&denominator)[H],
    thread float (&output)[H][ATTENTION_E], uint lane) {
    float scores[H][N];
    ATTENTION_UNROLL
    for (uint g = 0; g < H; ++g) {
        ATTENTION_UNROLL
        for (uint j = 0; j < N; ++j) {
            float partial = 0.0f;
            ATTENTION_UNROLL
            for (uint i = 0; i < ATTENTION_E; ++i)
                partial = metal::fma(q[g][i], k[j][i], partial);
            scores[g][j] = partial;
        }
    }
    score_sums(scores, lane);
    ATTENTION_UNROLL
    for (uint g = 0; g < H; ++g) {
        thread const float (&score)[N] = scores[g];
        float next = maximum[g];
        ATTENTION_UNROLL
        for (uint j = 0; j < N; ++j)
            next = metal::max(next, score[j]);
        const float carry = metal::fast::exp2(maximum[g] - next);
        float probability[N];
        float sum = 0.0f;
        ATTENTION_UNROLL
        for (uint j = 0; j < N; ++j) {
            probability[j] = metal::fast::exp2(score[j] - next);
            sum += probability[j];
        }
        denominator[g] = metal::fma(denominator[g], carry, sum);
        ATTENTION_UNROLL
        for (uint i = 0; i < ATTENTION_E; ++i) {
            float o = output[g][i] * carry;
            ATTENTION_UNROLL
            for (uint j = 0; j < N; ++j)
                o = metal::fma(probability[j], v[j][i], o);
            output[g][i] = o;
        }
        maximum[g] = next;
    }
}

// The divisor of query head `head`'s unnormalized output, whose running
// maximum is `maximum` and denominator `denominator` (both relative to the
// exp2 domain of the scaled scores): max(denominator, 1e-30), and with
// ATTENTION_SINKS the denominator first gains exp2(sink - maximum) for the
// head's sink logit sinks[head] taken into that domain (times log2e). A head
// that read no key (denominator 0, its output 0) keeps the divisor 1e-30 and
// attends to zero: the guard is on the denominator, so an infinite maximum
// never enters the arithmetic (fast math does not handle infinities). The
// exponent is clamped below F32's overflow.
inline float divisor(device const float *sinks, ulong head, float maximum, float denominator) {
    if (ATTENTION_SINKS && denominator > 0.0f)
        denominator += metal::fast::exp2(metal::min(metal::fma(sinks[head], ATTENTION_LOG2E, -maximum), 126.0f));
    return metal::max(denominator, 1e-30f);
}

// The fixed-order merge of `count` partial attention states for one column
// of query head `head`: state p is slot first + p * stride, with its
// unnormalized output at partials[slot * W + column] (relative to its
// maximum) and (maximum, denominator) at statistics[slot * 2]. Empty states
// (denominator 0) are skipped; a column with no state attends to zero. The
// merged state is normalized by `divisor` (with the head's sink, if any).
inline float merge(device const float *partials, device const float *statistics,
    ulong first, ulong stride, uint count, uint column, device const float *sinks, ulong head) {
    float maximum = -INFINITY;
    for (uint p = 0; p < count; ++p) {
        const ulong slot = first + p * stride;
        if (statistics[slot * 2 + 1] > 0.0f)
            maximum = metal::max(maximum, statistics[slot * 2]);
    }
    float denominator = 0.0f;
    float accumulated = 0.0f;
    for (uint p = 0; p < count; ++p) {
        const ulong slot = first + p * stride;
        const float d = statistics[slot * 2 + 1];
        if (d > 0.0f) {
            const float weight = metal::fast::exp2(statistics[slot * 2] - maximum);
            denominator = metal::fma(d, weight, denominator);
            accumulated = metal::fma(partials[slot * ATTENTION_W + column], weight, accumulated);
        }
    }
    return accumulated / divisor(sinks, head, maximum, denominator);
}

// Columns of one query head's row: W query columns, then its interleaved
// gates.
#define ATTENTION_QUERY_STRIDE (ATTENTION_W + ATTENTION_I)

// One head row, RMS-normalized with `norm` when NORM (else as is), into lane
// `lane`'s ATTENTION_E columns. The whole simdgroup calls it.
template <bool NORM>
inline void head_norm(device const Scalar *raw, device const float *norm, float epsilon, uint lane,
    thread float (&x)[ATTENTION_E]) {
    ATTENTION_UNROLL
    for (uint i = 0; i < ATTENTION_E; ++i)
        x[i] = float(raw[lane * ATTENTION_E + i]);
    if (NORM)
        head::rms_norm(x, norm, epsilon, lane);
}

// `head_norm`, then the row's pairs rotated by its table.
template <bool NORM>
inline void head_rotary(device const Scalar *raw, device const float *norm, thread const rotary_table &table,
    float epsilon, uint lane, thread float (&x)[ATTENTION_E]) {
    head_norm<NORM>(raw, norm, epsilon, lane, x);
    head_layout::rotate(table, lane, x);
}

// A key `head_rotary` prepares, rounded by `key_rounding` (the portable
// `rounded_head_rotary`): a rounded row (block > 0) is held in the
// activation element after its norm and after its rotation, then rounded in
// F32; an unrounded row is `head_rotary`'s.
template <bool NORM>
inline void rounded_head_rotary(device const Scalar *raw, device const float *norm, thread const rotary_table &table,
    float epsilon, rounding::Rounding key_rounding, uint lane, thread float (&x)[ATTENTION_E]) {
    head_norm<NORM>(raw, norm, epsilon, lane, x);
    rounding::hold_lanes<activation::Act>(x, key_rounding);
    head_layout::rotate(table, lane, x);
    rounding::hold_lanes<activation::Act>(x, key_rounding);
    rounding::round_lanes<ATTENTION_E>(x, key_rounding);
}

// The output rotary (RO = 1) of one published output column pair, run as
// its own launch after the entry has stored every query head's ungated
// output: threadgroup (row, query head), thread p turns pair p back by the
// row's negated angles (`output_rotary`), in F32, and publishes it again.
inline void output_rotary(element::Out<activation::Act> result, device const int *coordinates,
    device const int *components, device const float *frequencies, device const float *amplitudes, ulong row,
    ulong head, uint pair) {
    if (pair >= SEISMIC_DIM_P)
        return;
    const uint lo = head_layout::lead(pair);
    const uint hi = head_layout::partner(lo);
    float c;
    const float s = -rotary::sincos(float(coordinates[row * 4 + components[pair]]) * frequencies[pair], c);
    const float cosine = c * amplitudes[pair], sine = s * amplitudes[pair];
    const element::Out<activation::Act> out =
        result.offset((row * SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP + head) * ATTENTION_W);
    const float low = out.at(lo), high = out.at(hi);
    out.put(lo, low * cosine - high * sine);
    out.put(hi, high * cosine + low * sine);
}

// One head row normalized and rotated by its own table.
template <bool NORM>
inline void head_rotary(device const Scalar *raw, device const float *norm,
    device const int *coordinates, device const int *components, device const float *frequencies,
    device const float *amplitudes, float epsilon, uint lane, thread float (&x)[ATTENTION_E]) {
    const rotary_table table(coordinates, components, frequencies, amplitudes, lane);
    head_rotary<NORM>(raw, norm, table, epsilon, lane, x);
}

// One key row prepared by `rounded_head_rotary` with its own table.
template <bool NORM>
inline void rounded_head_rotary(device const Scalar *raw, device const float *norm,
    device const int *coordinates, device const int *components, device const float *frequencies,
    device const float *amplitudes, float epsilon, rounding::Rounding key_rounding, uint lane,
    thread float (&x)[ATTENTION_E]) {
    const rotary_table table(coordinates, components, frequencies, amplitudes, lane);
    rounded_head_rotary<NORM>(raw, norm, table, epsilon, key_rounding, lane, x);
}

// The lane's E columns of batch row `token`'s prepared key (KEY) or value for
// kv head `kv_head`, before history holds them (`held`): the one preparation
// of a fresh row, for its append and every read of it. A key takes the
// entry's trained rounding (`rounded_head_rotary`; none for an entry without
// KR); a stored-key value is the prepared key. `table` is the row's rotary
// table, which a value does not read. The whole simdgroup calls it.
template <bool KEY>
inline void fresh_row(device const Scalar *key, device const Scalar *value, device const float *key_norm,
    device const float *value_norm, thread const rotary_table &table, ulong token, uint kv_head, float epsilon,
    rounding::Rounding key_rounding, uint lane, thread float (&x)[ATTENTION_E]) {
    const ulong at = (token * SEISMIC_DIM_KV + kv_head) * ATTENTION_W;
    if (KEY || ATTENTION_STORED_KEY)
        rounded_head_rotary<ATTENTION_NORM>(key + at, key_norm, table, epsilon, key_rounding, lane, x);
    else
        head_norm<ATTENTION_VALUE_NORM>(value + at, value_norm, epsilon, lane, x);
}

// `fresh_row` with the row's own table.
template <bool KEY>
inline void fresh_row(device const Scalar *key, device const Scalar *value, device const float *key_norm,
    device const float *value_norm, device const int *coordinates, device const int *components,
    device const float *frequencies, device const float *amplitudes, ulong token, uint kv_head, float epsilon,
    rounding::Rounding key_rounding, uint lane, thread float (&x)[ATTENTION_E]) {
    const rotary_table table(coordinates + token * 4, components, frequencies, amplitudes, lane);
    fresh_row<KEY>(key, value, key_norm, value_norm, table, token, kv_head, epsilon, key_rounding, lane, x);
}

// Publishes one decode partition when the G query heads of a kv head split
// into SLICES slices of H heads: simdgroup s holds the heads of slice
// s % SLICES over key group s / SLICES (one of SIMDS / SLICES contiguous
// sub-ranges of the partition). Per slice head, the key groups' states
// (outputs relative to their own maxima) merge in key-group order into one
// partial at slot first + head * PARTS: the unnormalized output at
// partials[slot * W] relative to the partition maximum, and (maximum,
// denominator) at statistics[slot * 2]. `states` holds [SIMDS][H][2],
// `columns` [SIMDS][W] floats of threadgroup memory.
template <uint SIMDS, uint PARTS, uint H, uint SLICES>
inline void publish_slices(thread const float (&maximum)[H], thread const float (&denominator)[H],
    thread const float (&output)[H][ATTENTION_E], threadgroup float *states,
    threadgroup float *columns, device float *partials, device float *statistics, ulong first,
    uint simd, uint lane, uint thread_index) {
    constexpr uint W = ATTENTION_W;
    constexpr uint E = ATTENTION_E;
    constexpr uint GROUPS = SIMDS / SLICES;
    if constexpr (GROUPS == 1) {
        ATTENTION_UNROLL
        for (uint h = 0; h < H; ++h) {
            const ulong slot = first + (simd * H + h) * PARTS;
            device float *dst = partials + slot * W + lane * E;
            if constexpr (E % 4 == 0) {
                constexpr uint COUNT = E % 4 == 0 ? E : 0;
                ATTENTION_UNROLL
                for (uint i = 0; i < COUNT; i += 4)
                    *reinterpret_cast<device float4 *>(dst + i) =
                        float4(output[h][i], output[h][i + 1], output[h][i + 2], output[h][i + 3]);
            } else if constexpr (E % 2 == 0) {
                constexpr uint COUNT = E % 2 == 0 ? E : 0;
                ATTENTION_UNROLL
                for (uint i = 0; i < COUNT; i += 2)
                    *reinterpret_cast<device float2 *>(dst + i) = float2(output[h][i], output[h][i + 1]);
            } else {
                ATTENTION_UNROLL
                for (uint i = 0; i < E; ++i)
                    dst[i] = output[h][i];
            }
            if (lane == 0)
                *reinterpret_cast<device float2 *>(statistics + slot * 2) = float2(maximum[h], denominator[h]);
        }
        return;
    }
    if (lane == 0) {
        ATTENTION_UNROLL
        for (uint h = 0; h < H; ++h) {
            states[(simd * H + h) * 2] = maximum[h];
            states[(simd * H + h) * 2 + 1] = denominator[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STAT_STRIDE = SLICES * H * 2;
    constexpr uint W4 = W / 4;
    ATTENTION_UNROLL
    for (uint h = 0; h < H; ++h) {
        ATTENTION_UNROLL
        for (uint i = 0; i < E; ++i)
            columns[simd * W + lane * E + i] = output[h][i];
        if (thread_index < SLICES) {
            const uint item_slice = thread_index;
            threadgroup float *slice_states = states + (item_slice * H + h) * 2;
            float group_max[GROUPS];
            float group_denom[GROUPS];
            float slice_maximum = -INFINITY;
            ATTENTION_UNROLL
            for (uint group = 0; group < GROUPS; ++group) {
                const float m = slice_states[group * STAT_STRIDE];
                const float d = slice_states[group * STAT_STRIDE + 1];
                group_max[group] = m;
                group_denom[group] = d;
                if (d > 0.0f)
                    slice_maximum = metal::max(slice_maximum, m);
            }
            float total_denominator = 0.0f;
            ATTENTION_UNROLL
            for (uint group = 0; group < GROUPS; ++group) {
                const float d = group_denom[group];
                float weight = 0.0f;
                if (d > 0.0f) {
                    weight = metal::fast::exp2(group_max[group] - slice_maximum);
                    total_denominator = metal::fma(d, weight, total_denominator);
                }
                slice_states[group * STAT_STRIDE] = weight;
            }
            const ulong slot = first + (item_slice * H + h) * PARTS;
            *reinterpret_cast<device float2 *>(statistics + slot * 2) = float2(slice_maximum, total_denominator);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint item = thread_index; item < SLICES * W4; item += SIMDS * 32) {
            const uint item_slice = SLICES == 1 ? 0u : item / W4;
            const uint col4 = SLICES == 1 ? item : item % W4;
            const uint col = col4 * 4;
            threadgroup const float *slice_weights = states + (item_slice * H + h) * 2;
            threadgroup const float *col_base = columns + item_slice * W + col;
            float4 sum = float4(0.0f);
            ATTENTION_UNROLL
            for (uint group = 0; group < GROUPS; ++group) {
                const float weight = slice_weights[group * STAT_STRIDE];
                if (weight > 0.0f) {
                    threadgroup const float *src = col_base + group * SLICES * W;
                    sum = metal::fma(float4(src[0], src[1], src[2], src[3]), float4(weight), sum);
                }
            }
            const ulong slot = first + (item_slice * H + h) * PARTS;
            *reinterpret_cast<device float4 *>(partials + slot * W + col) = sum;
        }
        if (h + 1u < H)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The rows [lo, hi) of one span of a row's keys.
struct key_span {
    int lo;
    int hi;
};

// Span `span` of `row`'s keys: visible history spans 0..R-1, then the fresh
// span R, which is empty for a layer without fresh rows. Returned by value:
// a member function's caller stores it in its own fields, which Metal 4.1
// reaches through `this` in no stated address space and so cannot bind to
// a `thread` reference.
inline key_span form_span(device const int *visible, device const int *fresh, ulong row, ulong spans, ulong span) {
    if (span < spans)
        return key_span{visible[(row * spans + span) * 2], visible[(row * spans + span) * 2 + 1]};
    if (ATTENTION_FRESH)
        return key_span{fresh[row * 2], fresh[row * 2 + 1]};
    return key_span{0, 0};
}

// The span table is walked cooperatively: every lane of a simdgroup calls
// these together, each taking the spans lane, lane + 32, ..., so a table of
// R spans (a selected read's decode rows see hundreds of runs) costs R / 32
// loads a lane rather than a serial walk.

// The total number of keys a row sees under `form_span` (`reduce::span_total`).
inline uint form_total(device const int *visible, device const int *fresh, ulong row, ulong spans, uint lane) {
    return reduce::span_total(spans + 1, [&](ulong index) {
        const key_span keys = form_span(visible, fresh, row, spans, index);
        return uint(metal::max(keys.hi - keys.lo, 0));
    }, lane);
}

// The fresh keys follow the history keys even when empty history spans
// pad the table. Once their offset is reached, skip directly to span R.
// An empty span before that offset can still precede more history.
struct span_start {
    ulong span;
    uint offset;
    uint fresh_offset;
};

// Locate a key in the full row. The total includes the fresh span, never
// picks or a partition's clipping. Past the last key return span R + 1.
inline span_start form_locate(device const int *visible, device const int *fresh, ulong row, ulong spans,
    uint total, uint key, uint lane) {
    const key_span tail = form_span(visible, fresh, row, spans, spans);
    const uint fresh_offset = total - uint(metal::max(tail.hi - tail.lo, 0));
    if (key >= total)
        return span_start{spans + 1, total, fresh_offset};
    if (key >= fresh_offset)
        return span_start{spans, fresh_offset, fresh_offset};
    const reduce::Located start = reduce::span_locate(spans, key, [&](ulong index) {
        const key_span keys = form_span(visible, fresh, row, spans, index);
        return uint(metal::max(keys.hi - keys.lo, 0));
    }, lane);
    return span_start{start.span, start.offset, fresh_offset};
}

// Whether row `row`'s key sequence is a prefix of row `lead`'s: the same keys
// at the same positions as far as it reaches (rows of one sequence, as a
// verify block's are). Every span before the row's last non-empty one is the
// lead's, and that one starts where the lead's does and ends no later.
inline bool form_prefix(device const int *visible, device const int *fresh, ulong row, ulong lead, ulong spans,
    uint lane) {
    int last = -1;
    for (ulong index = lane; index <= spans; index += 32) {
        const key_span keys = form_span(visible, fresh, row, spans, index);
        if (keys.hi > keys.lo)
            last = metal::max(last, int(index));
    }
    last = simd_max(last);
    bool prefix = true;
    for (ulong index = lane; index <= spans && int(index) <= last; index += 32) {
        const key_span keys = form_span(visible, fresh, row, spans, index);
        const key_span lead_keys = form_span(visible, fresh, lead, spans, index);
        const bool empty = keys.hi <= keys.lo, lead_empty = lead_keys.hi <= lead_keys.lo;
        if (int(index) < last)
            prefix = prefix && (empty ? lead_empty : (keys.lo == lead_keys.lo && keys.hi == lead_keys.hi));
        else
            prefix = prefix && keys.lo == lead_keys.lo && keys.hi <= lead_keys.hi;
    }
    return simd_all(prefix);
}

// A key group's cursor over a decode row's keys in `form_span` order
// (history spans 0..R-1, then the fresh span R): on span `span`, `length`
// keys from row `lo` at key offset `offset`, holding the slab `slab` of the
// last history row it reached, rows [slab_lo, slab_hi) (none before one).
// Dense decode reads a key group's keys through it in position order, so it
// takes them in batches at fixed positions of the row's sequence, whichever
// of its keys are still fresh and wherever its spans and slabs fall.
struct key_cursor {
    device const int *visible;
    device const int *fresh;
    ulong row;
    ulong spans;
    uint slab_rows;
    uint fresh_offset;
    uint span;
    uint offset;
    uint length;
    int lo;
    uint slab;
    uint slab_lo;
    uint slab_hi;

    // Moves the cursor to key `position` (at or past its own) and returns
    // the key's row: a history row while `historical`, whose slab the cursor
    // then holds (`moved` when that changed it), else a row of the batch.
    // Rows, slabs and spans are 32-bit (history rows are below 2^31: `lo` is
    // an int): dense decode keeps the cursor live across its key loop.
    inline ulong seek(uint position, thread bool &moved) {
        while (position >= offset + length) {
            offset += length;
            span = offset == fresh_offset ? uint(spans) : span + 1;
            const key_span keys = form_span(visible, fresh, row, spans, span);
            lo = keys.lo;
            length = uint(metal::max(keys.hi - keys.lo, 0));
        }
        const uint token = uint(lo) + (position - offset);
        moved = historical() && (token < slab_lo || token >= slab_hi);
        if (moved) {
            slab = token / slab_rows;
            slab_lo = slab * slab_rows;
            slab_hi = slab_lo + slab_rows;
        }
        return ulong(token);
    }

    inline bool historical() const { return span < spans; }
};

// A key group's cursor on key `first` of `row`'s keys (`form_locate`). The
// whole simdgroup calls it.
inline key_cursor form_cursor(device const int *visible, device const int *fresh, ulong row, ulong spans,
    ulong slab_rows, uint total, uint first, uint lane) {
    const span_start start = form_locate(visible, fresh, row, spans, total, first, lane);
    key_cursor cursor{visible, fresh, row, spans, uint(slab_rows), start.fresh_offset, uint(start.span),
        start.offset, 0, 0, 0, 1, 0};
    if (cursor.span <= spans) {
        const key_span keys = form_span(visible, fresh, row, spans, cursor.span);
        cursor.lo = keys.lo;
        cursor.length = uint(metal::max(keys.hi - keys.lo, 0));
    }
    return cursor;
}

// The gate of one attended column of query head `head` of `row`: value
// column % count of its interleaved gates (after its queries in `query`) or
// its separate ones (in `gate`); 0 when the layer has none.
inline float gate_logit(device const Scalar *query, device const Scalar *gate, ulong row, ulong head,
    uint column) {
    const ulong at = row * SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP + head;
    if (ATTENTION_I > 0)
        return float(query[at * ATTENTION_QUERY_STRIDE + ATTENTION_W + column]);
    if (ATTENTION_U > 0)
        return float(gate[at * ATTENTION_U + column % metal::max(uint(ATTENTION_U), 1u)]);
    return 0.0f;
}

// An attended column times its gate `g` (`gate_logit`): sigmoid, or softplus
// when `softplus`. The result's owner rounds it to the activation as it publishes it.
inline float gated(float attended, float g, bool softplus) {
    if (ATTENTION_I == 0 && ATTENTION_U == 0)
        return attended;
    return softplus ? attended * (metal::max(g, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(g))))
                    : attended / (1.0f + metal::exp(-g));
}

// One attended column of query head `head` of `row` times its gate.
inline float gate_output(device const Scalar *query, device const Scalar *gate, ulong row, ulong head,
    uint column, float attended, bool softplus) {
    return gated(attended, gate_logit(query, gate, row, head, column), softplus);
}

// Column `column` of a finished output row (`attended`, beside its rotary
// partner's `other`) turned back by the row's negated angles, in F32: the
// output rotary (RO = 1) of a row whose columns are all at hand
// (`decode_output`, `decode_shared`'s direct publication; `output_rotary`
// turns a published row).
inline float turned_back(float attended, float other, uint column, ulong row, device const int *coordinates,
    device const int *components, device const float *frequencies, device const float *amplitudes) {
    const uint pair = head_layout::pair(column);
    float c;
    const float s = -rotary::sincos(float(coordinates[row * 4 + components[pair]]) * frequencies[pair], c);
    const float cosine = c * amplitudes[pair], sine = s * amplitudes[pair];
    return head_layout::leads(column) ? attended * cosine - other * sine : attended * cosine + other * sine;
}

// The decode merge of one (query head, row): one threadgroup of W threads
// (W / 32 simdgroups, one thread per column), whose first simdgroup computes
// the active partition count, partition weights exp2(maximum_p - maximum) in
// `weights` (PARTS floats, 0 for empty partitions), and inverse divisor once
// per head row; every thread then accumulates its column's partials in
// partition order, normalizes by `shared_inv_divisor`, and applies the output
// rotary (with ROTATED, in F32 via `row_values`, W floats of threadgroup
// memory) and the gate. A row that sees no key attends to zero. The partitions
// split the row's key sequence: its visible keys, then its PICKS index-list
// picks (`decode_matrix`, `decode_shared`).
template <uint SPAN, uint PARTS, uint GRID_KEYS, uint PICKS = 0, bool ROTATED = false>
inline void decode_output(device const Scalar *query, device const Scalar *gate, device const int *visible,
    device const int *fresh, element::Out<activation::Act> result, device const float *partials,
    device const float *statistics, threadgroup float *weights, threadgroup uint &shared_active,
    threadgroup float &shared_inv_divisor, ulong spans, ulong head, ulong row, uint column, uint lane,
    bool softplus, device const float *sinks = nullptr, threadgroup float *row_values = nullptr,
    device const int *coordinates = nullptr, device const int *components = nullptr,
    device const float *frequencies = nullptr, device const float *amplitudes = nullptr,
    uint eff_parts = PARTS) {
    constexpr uint W = ATTENTION_W;
    constexpr uint KV = SEISMIC_DIM_KV;
    constexpr uint G = ATTENTION_QUERY_GROUP;
    const ulong first = (row * KV * G + head) * eff_parts;
    const float g = gate_logit(query, gate, row, head, column);
    if (column < 32) {
        // The row's partitions that hold its keys (`decode_active`): the matrix
        // form's (GRID_KEYS the tile's keys, else 0) runs of its tiles, its
        // visible tiles then its picks' (each GRID_KEYS picks a tile), at least
        // SPAN keys a partition; the other forms' runs of its keys.
        const uint total = form_total(visible, fresh, row, spans, lane);
        uint active;
        if constexpr (GRID_KEYS > 0) {
            static_assert(SPAN % GRID_KEYS == 0, "a partition's floor is whole key tiles");
            const uint tiles = (total + GRID_KEYS - 1) / GRID_KEYS + (PICKS + GRID_KEYS - 1) / GRID_KEYS;
            active = decode_active(tiles, SPAN / GRID_KEYS, eff_parts);
        } else {
            active = decode_active(total + PICKS, SPAN, eff_parts);
        }
        float maximum = -INFINITY;
        for (uint p = lane; p < active; p += 32) {
            if (statistics[(first + p) * 2 + 1] > 0.0f)
                maximum = metal::max(maximum, statistics[(first + p) * 2]);
        }
        maximum = simd_max(maximum);
        float denominator = 0.0f;
        for (uint p = lane; p < active; p += 32) {
            const float d = statistics[(first + p) * 2 + 1];
            const float w = d > 0.0f ? metal::fast::exp2(statistics[(first + p) * 2] - maximum) : 0.0f;
            weights[p] = w;
            denominator = metal::fma(d, w, denominator);
        }
        denominator = simd_sum(denominator);
        if (lane == 0) {
            shared_active = active;
            shared_inv_divisor = 1.0f / divisor(sinks, head, maximum, denominator);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint active = shared_active;
    float accumulated = 0.0f;
    for (uint p = 0; p < active; ++p) {
        const float w = weights[p];
        if (w > 0.0f)
            accumulated = metal::fma(partials[(first + p) * W + column], w, accumulated);
    }
    float attended = accumulated * shared_inv_divisor;
    if (ROTATED) {
        // The merged row's pair of this column, turned back by the row's
        // negated angles (`output_rotary`).
        row_values[column] = attended;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (head_layout::rotated(column))
            attended = turned_back(attended, row_values[head_layout::partner(column)], column, row, coordinates,
                components, frequencies, amplitudes);
    }
    result.put((row * KV * G + head) * W + column, gated(attended, g, softplus));
}

#include "history.h"

// ---------------------------------------------------------------------------
// Prefill (`attention_prefill`, `attention_prefill_k8v4`): the three
// launches' bodies, over a history policy that appends a row's key and value
// and stages history K/V tiles in the activation dtype.
// ---------------------------------------------------------------------------

// Keys per K/V tile staged in threadgroup memory (half the tile for heads
// wider than PREFILL_WINDOW, whose staged rows are twice as long or more).
#define PREFILL_KEYS (ATTENTION_W > PREFILL_WINDOW ? 16 : 32)
// Output columns one attend pass accumulates: a wider head runs W /
// PREFILL_WINDOW passes over the same key tiles, each recomputing the scores
// (so the softmax statistics are identical) and accumulating one window of
// output columns, which keeps the F32 output fragments in registers.
#define PREFILL_WINDOW 256
// A partition covers at least this many key tiles, so a query tile whose keys
// fit in a few partitions' worth runs unsplit and skips the merge.
#define PREFILL_MIN_TILES 16
// Row pitch of a staged tile, in elements.
#define PREFILL_PITCH (ATTENTION_W + 8)
// The query heads of one attend threadgroup: a kv head's G query heads split
// into groups of PREFILL_HEADS (the last may be smaller), PREFILL_HEAD_GROUPS
// of them, so the threadgroup's size follows the group, not G.
#ifndef PREFILL_HEADS_PER_GROUP
#define PREFILL_HEADS_PER_GROUP ATTENTION_QUERY_GROUP
#endif
#define PREFILL_HEADS (PREFILL_HEADS_PER_GROUP < ATTENTION_QUERY_GROUP ? PREFILL_HEADS_PER_GROUP : ATTENTION_QUERY_GROUP)
#define PREFILL_HEAD_GROUPS ((ATTENTION_QUERY_GROUP + PREFILL_HEADS - 1) / PREFILL_HEADS)
// The entry's DIRECT form: K/V tiles are read from device memory as tensor
// operands (`prefill_direct`), which needs PREFILL_KEYS rows of zero keys and
// values after the fresh rows' scratch.
#ifndef PREFILL_DIRECT
#define PREFILL_DIRECT 0
#endif
// The affine entry's COISSUE form on simdgroup matrices (`prefill_coissue`):
// Q K^T on the matrix pipe and P V as scalar F16 products in paired
// simdgroups, over the DIRECT form's decoded history. With tensor operations
// a COISSUE entry of 16-row query tiles runs the direct form.
#ifndef PREFILL_COISSUE
#define PREFILL_COISSUE 0
#endif
// A head wider than PREFILL_WINDOW takes a pair per window of its columns
// (PREFILL_COISSUE_WINDOWS of PREFILL_COISSUE_WIDTH columns each), whose
// score simdgroups add their partial scores.
#define PREFILL_COISSUE_WINDOWS (ATTENTION_W > PREFILL_WINDOW ? ATTENTION_W / PREFILL_WINDOW : 1)
#define PREFILL_COISSUE_WIDTH (ATTENTION_W / PREFILL_COISSUE_WINDOWS)
// Keys per step of the form (the score fragments of a step stay in registers
// beside the queries), and the bytes of threadgroup memory a pair of its
// simdgroups exchanges through (`prefill_coissue::pair`, then with several
// windows the pair's partial scores of two steps), after the 32 bytes its
// waits read.
#define PREFILL_COISSUE_KEYS (ATTENTION_W > 128 ? 32 : 96)
#define PREFILL_COISSUE_PAIR_BYTES (48 + 2 * (PREFILL_COISSUE_KEYS * 16 + 32) + 32 * PREFILL_COISSUE_WIDTH)
#define PREFILL_COISSUE_PARTIAL_BYTES (PREFILL_COISSUE_WINDOWS > 1 ? 2 * PREFILL_COISSUE_KEYS / 8 * 32 * 8 : 0)
#define PREFILL_COISSUE_BYTES(QT) \
    (32 + (QT) * PREFILL_HEADS / 8 * PREFILL_COISSUE_WINDOWS * (PREFILL_COISSUE_PAIR_BYTES + PREFILL_COISSUE_PARTIAL_BYTES))
// Rows of zero keys and values after the decoded history's rows, which a
// step reads past them or in place of a history tile the call does not see:
// the longest step of the entry's form.
#define PREFILL_PAD (PREFILL_COISSUE ? 96 : 32)
// Rows of the fresh rows' key and value planes under DIRECT: the launch's
// rows, 32 zero rows a step reads past them, and at least one step of the
// COISSUE form (a step that would end past the planes starts earlier and
// masks the keys before its own, `direct_rows::start`).
#define PREFILL_FRESH_ROWS(M) metal::max(uint(M) + 32, uint(PREFILL_COISSUE ? PREFILL_COISSUE_KEYS : 0))

// The interval union [lo, hi) of a tile's non-empty row intervals and the
// intersection [common_lo, common_hi) of all its row intervals, for one span.
struct prefill_interval {
    int lo;
    int hi;
    int common_lo;
    int common_hi;
};

// Copies key rows [first, first + KEYS) of one kv head (row-major [T, KV, W]
// 2-byte elements, 16-byte aligned) into `staged` (row pitch PREFILL_PITCH) in
// 16-byte pieces; rows at or past `end` are zero. The loop stays rolled: one
// piece in flight per thread keeps the staging registers off the
// accumulators' budget.
template <uint THREADS, class T, uint KEYS = PREFILL_KEYS>
inline void prefill_stage(threadgroup T *staged, device const T *rows,
    int first, int end, uint kv_head, uint thread_index, uint seen_mask = 0xffffffffu) {
    constexpr uint W = ATTENTION_W;
    constexpr uint PIECES = W / 8;
    ATTENTION_ROLLED
    for (uint item = thread_index; item < KEYS * PIECES; item += THREADS) {
        const uint k = item / PIECES;
        const uint c = (item % PIECES) * 8;
        const int t = first + int(k);
        uint4 bits = uint4(0);
        if (t < end && ((seen_mask >> k) & 1u) != 0u)
            bits = *reinterpret_cast<device const uint4 *>(
                rows + (ulong(t) * SEISMIC_DIM_KV + kv_head) * W + c);
        *reinterpret_cast<threadgroup uint4 *>(staged + k * PREFILL_PITCH + c) = bits;
    }
}

template <uint THREADS, class T, uint KEYS = PREFILL_KEYS>
inline void prefill_stage_slab(threadgroup T *staged, device const ulong *table,
    ulong rows_per_slab, int first, int end, uint kv_head, uint thread_index, uint seen_mask = 0xffffffffu) {
    constexpr uint W = ATTENTION_W;
    constexpr uint PIECES = W / 8;
    ATTENTION_ROLLED
    for (uint item = thread_index; item < KEYS * PIECES; item += THREADS) {
        const uint k = item / PIECES;
        const uint c = (item % PIECES) * 8;
        const int t = first + int(k);
        uint4 bits = uint4(0);
        if (t < end && ((seen_mask >> k) & 1u) != 0u) {
            device const T *row = slab::row<T>(table, ulong(t), rows_per_slab,
                SEISMIC_DIM_KV * W);
            bits = *reinterpret_cast<device const uint4 *>(row + kv_head * W + c);
        }
        *reinterpret_cast<threadgroup uint4 *>(staged + k * PREFILL_PITCH + c) = bits;
    }
}

// Resolve the slab once for a matrix decode tile. Most tiles stay within one
// slab; the second lookup handles the few that cross a boundary.
template <typename T>
struct decode_slab_tile {
    device const ulong *table;
    device const T *base;
    uint slab_index;
    uint first_offset;
    uint rows;

    inline decode_slab_tile(device const ulong *table, ulong rows_per_slab, int first, bool live = true)
        : table(table), base(nullptr), slab_index(0), first_offset(0), rows(uint(rows_per_slab)) {
        if (live) {
            slab_index = uint(first) / rows;
            first_offset = uint(first) - slab_index * rows;
            base = slab::region<T>(table, slab_index);
        }
    }

    inline device const T *row(uint k, ulong elements) const {
        const uint offset = first_offset + k;
        if (offset < rows)
            return base + ulong(offset) * elements;
        return slab::region<T>(table, slab_index + offset / rows) + ulong(offset % rows) * elements;
    }
};

// The history rows of a decode tile's keys: KEYS rows from `first` in
// order, or (`gathered`) key k's row held by lane k in `row`, for a tile
// whose keys come from several of a row's visible spans. Only keys below
// `count` are read. `at` of gathered rows is a simdgroup exchange: every
// lane calls it together (`gathered` is the simdgroup's).
struct tile_rows {
    int first;
    int row;
    uint count;
    bool gathered;

    static inline tile_rows contiguous(int first, uint count) { return tile_rows{first, 0, count, false}; }

    inline int at(uint k) const {
        return gathered ? simd_shuffle(row, ushort(k % 32)) : first + int(k);
    }

    // Key k's row of a table of `elements`-element rows: one resolved slab
    // for contiguous keys (`slab`), the row's own for gathered ones.
    template <typename T>
    inline device const T *of(thread const decode_slab_tile<T> &slab, device const ulong *table,
        ulong rows_per_slab, uint k, int t, ulong elements) const {
        if (!gathered)
            return slab.row(k, elements);
        const uint rows = uint(rows_per_slab);
        const uint index = uint(t) / rows;
        return slab::region<T>(table, index) + ulong(uint(t) - index * rows) * elements;
    }
};

// The rows of one kv head's keys and values that the direct form reads as
// device operands: `rows` rows of [.., KV, W] elements from logical row
// `first`. A tile of `keys` rows for the keys from `at` starts at `at`, or
// earlier when it would run past the rows.
template <class Operand>
struct direct_rows {
    device const Operand *keys;
    device const Operand *values;
    int first;
    int rows;
    inline int start(int at, uint keys) const { return metal::min(at, first + rows - int(keys)); }
    inline int limit() const { return rows > INT_MAX - first ? INT_MAX : first + rows; }
    inline ulong offset(int start) const { return ulong(start - first) * SEISMIC_DIM_KV * ATTENTION_W; }
};

// The part of the history one attend launch of the direct form takes: the
// keys in rows [lo, hi), when the launch is `live`. A call attends its
// history over one or more launches; `first` and `last` mark the ends of
// that run (the last one takes the fresh keys).
struct prefill_held {
    bool live;
    bool first;
    bool last;
    int lo;
    int hi;
};

// One run of the direct form's 16-key steps over the keys [first, end) of
// span `span` (R is the fresh span). An unmasked run is whole steps that
// every row sees, in one history slab; a masked run's steps mask per (row,
// key) and restart at every slab its keys cross.
struct prefill_run {
    int first;
    int end;
    uint span;
    uint masked;
};

// The plane a dense entry reads history values from: its value plane, or
// the key plane for stored-key values (whose value plane has no rows).
inline device const history_plane *values_plane(device const history_plane *history_key,
    device const history_plane *history_value) {
    return ATTENTION_STORED_KEY ? history_key : history_value;
}

// Dense history read: [T, KV, W] activation planes, whose products take
// activation-dtype operands; `value` is `values_plane`'s.
struct dense_history {
    enum : bool { AFFINE = false };
    typedef Scalar Operand;
    device const ulong *key;
    device const ulong *value;
    ulong rows_per_slab;

    // A fresh key (KEY) or value as history holds it: rounded to the
    // activation dtype.
    template <bool KEY>
    static inline void held(thread float (&x)[ATTENTION_E], uint lane) {
        ATTENTION_UNROLL
        for (uint i = 0; i < ATTENTION_E; ++i)
            x[i] = activation::Act::round(x[i]);
    }

    template <uint THREADS, uint KEYS = PREFILL_KEYS>
    inline void stage_key(threadgroup Scalar *staged, int first, int end, uint kv_head,
        uint thread_index, uint seen_mask = 0xffffffffu) const {
        prefill_stage_slab<THREADS, Scalar, KEYS>(staged, key, rows_per_slab, first, end, kv_head, thread_index,
            seen_mask);
    }

    template <uint THREADS, uint KEYS = PREFILL_KEYS>
    inline void stage_value(threadgroup Scalar *staged, int first, int end, uint kv_head,
        uint thread_index, uint seen_mask = 0xffffffffu) const {
        prefill_stage_slab<THREADS, Scalar, KEYS>(staged, value, rows_per_slab, first, end, kv_head,
            thread_index, seen_mask);
    }

    // The direct form's operand rows for a span that holds row `at`: its slab
    // (a span lies in one slab).
    inline direct_rows<Scalar> direct(int at, uint kv_head) const {
        const uint rows = uint(rows_per_slab);
        const uint index = uint(at) / rows;
        return direct_rows<Scalar>{slab::region<Scalar>(key, index) + kv_head * ATTENTION_W,
            slab::region<Scalar>(value, index) + kv_head * ATTENTION_W, int(index * rows), int(rows)};
    }

    // History read in place is attended in one launch.
    inline prefill_held held() const { return prefill_held{true, true, true, 0, INT_MAX}; }

    // The matrix decode's operand: the history dtype, for keys, values and
    // probabilities alike.
    typedef Scalar KeyOperand;

    // One simdgroup's KEYS history rows (`tile_rows`) of columns
    // [col0, col0 + WC) of one kv head in registers, eight elements per
    // 16-byte piece split over the 32 lanes; keys past the rows' count are
    // zero. Stored into tile regions of pitch WC + 8.
    template <uint KEYS, uint WC>
    struct decode_tile {
        enum : uint {
            PIECES = WC / 8,
            COUNT = (KEYS * PIECES + 31) / 32,
        };
        uint4 key[COUNT];
        uint4 value[COUNT];

        inline void store_key_direct(threadgroup Scalar *staged, uint lane) const {
            ATTENTION_UNROLL
            for (uint n = 0; n < COUNT; ++n) {
                const uint item = lane + n * 32;
                if (item < KEYS * PIECES)
                    *reinterpret_cast<threadgroup uint4 *>(staged + (item / PIECES) * WC + (item % PIECES) * 8) =
                        key[n];
            }
        }

        inline void store_value_direct(threadgroup KeyOperand *staged, uint lane) const {
            ATTENTION_UNROLL
            for (uint n = 0; n < COUNT; ++n) {
                const uint item = lane + n * 32;
                if (item < KEYS * PIECES)
                    *reinterpret_cast<threadgroup uint4 *>(staged + (item / PIECES) * WC + (item % PIECES) * 8) =
                        value[n];
            }
        }

        inline void store_key(threadgroup Scalar *staged, uint lane) const {
            ATTENTION_UNROLL
            for (uint n = 0; n < COUNT; ++n) {
                const uint item = lane + n * 32;
                if (item < KEYS * PIECES)
                    *reinterpret_cast<threadgroup uint4 *>(staged + (item / PIECES) * (WC + 8) + (item % PIECES) * 8) =
                        key[n];
            }
        }

        inline void store_value(threadgroup KeyOperand *staged, uint lane) const {
            ATTENTION_UNROLL
            for (uint n = 0; n < COUNT; ++n) {
                const uint item = lane + n * 32;
                if (item < KEYS * PIECES)
                    *reinterpret_cast<threadgroup uint4 *>(staged + (item / PIECES) * (WC + 8) + (item % PIECES) * 8) =
                        value[n];
            }
        }
    };

    template <uint KEYS, uint WC>
    inline void load_tile(thread decode_tile<KEYS, WC> &tile, tile_rows rows, uint kv_head, uint col0,
        uint lane) const {
        if (rows.count == 0) {
            ATTENTION_UNROLL
            for (uint n = 0; n < decode_tile<KEYS, WC>::COUNT; ++n) {
                tile.key[n] = uint4(0);
                tile.value[n] = uint4(0);
            }
            return;
        }
        constexpr uint PIECES = decode_tile<KEYS, WC>::PIECES;
        constexpr ulong ELEMENTS = SEISMIC_DIM_KV * ATTENTION_W;
        const bool contiguous = !rows.gathered;
        const decode_slab_tile<Scalar> keys(key, rows_per_slab, rows.first, contiguous);
        const decode_slab_tile<Scalar> values(value, rows_per_slab, rows.first, contiguous);
        ATTENTION_UNROLL
        for (uint n = 0; n < decode_tile<KEYS, WC>::COUNT; ++n) {
            const uint item = lane + n * 32;
            const uint k = item / PIECES;
            const int t = rows.at(k);
            tile.key[n] = uint4(0);
            tile.value[n] = uint4(0);
            if (item < KEYS * PIECES && k < rows.count) {
                const ulong column = ulong(kv_head) * ATTENTION_W + col0 + (item % PIECES) * 8;
                tile.key[n] = *reinterpret_cast<device const uint4 *>(
                    rows.of(keys, key, rows_per_slab, k, t, ELEMENTS) + column);
                tile.value[n] = *reinterpret_cast<device const uint4 *>(
                    rows.of(values, value, rows_per_slab, k, t, ELEMENTS) + column);
            }
        }
    }
};

// Dense history's planes as their owner's tables: the write path (`hold`)
// and its read view (`reads`).
struct dense_planes {
    typedef dense_history History;
    device const history_plane *key;
    device const history_plane *value;
    ulong rows_per_slab;

    inline dense_history reads() const { return dense_history{slab::reads(key), slab::reads(value), rows_per_slab}; }

    // A fresh row's key and value made what history holds (`held`), and
    // appended at `destination` unless it is negative.
    inline void hold(int destination, uint kv_head, uint lane, thread float (&k)[ATTENTION_E],
        thread float (&v)[ATTENTION_E]) const {
        dense_history::held<true>(k, lane);
        dense_history::held<false>(v, lane);
        if (destination < 0)
            return;
        attention::append(slab::out_row(key, ulong(destination), rows_per_slab,
            SEISMIC_DIM_KV * ATTENTION_W), 0, kv_head, lane, k);
        if (!ATTENTION_STORED_KEY)
            attention::append(slab::out_row(value, ulong(destination), rows_per_slab,
                SEISMIC_DIM_KV * ATTENTION_W), 0, kv_head, lane, v);
    }
};

// Affine K8/V4 history: code rows plus group (scale, zero) pairs per (row, kv
// head). Its products take F16 operands, the codec's coefficient element: a
// staged tile, history or fresh, holds the decoded values code * scale + zero
// rounded to F16 (`decode_pair`; a BF16 rounding would cost the 8-bit keys up
// to a code step), and queries (activation-dtype values, exact in F16 within
// the codec's range) and probabilities enter as F16.
#ifdef ATTENTION_AFFINE_HISTORY
struct affine_history {
    enum : bool { AFFINE = true };
    typedef half Operand;
    device const ulong *key_codes;
    device const ulong *key_coefficients;
    device const ulong *value_codes;
    device const ulong *value_coefficients;
    ulong rows_per_slab;

    // A fresh key (KEY) or value as history holds it: its encoding
    // (`held_encoding`) decoded to F16 (`decode_pair`), exactly as a staged
    // history tile. The whole simdgroup calls it.
    template <bool KEY>
    static inline void held(thread float (&x)[ATTENTION_E], uint lane) {
        decode(held_encoding<KEY>(x), x);
    }

    // Rows [first, first + KEYS) of one kv head decoded into `staged`, one
    // code piece per item; rows at or past `end` are zero.
    template <uint B, uint THREADS, uint KEYS = PREFILL_KEYS>
    static inline void stage(threadgroup half *staged, device const ulong *code_table,
        device const ulong *coefficient_table, ulong rows_per_slab, int first, int end,
        uint kv_head, uint thread_index, uint seen_mask = 0xffffffffu) {
        constexpr uint W = ATTENTION_W;
        constexpr uint PER = 128 / B;
        constexpr uint PIECES = W / PER;
        constexpr uint ROW_WORDS = lane_codes<B>::row_words;
        constexpr uint PAIRS = lane_codes<B>::pairs;
        ATTENTION_ROLLED
        for (uint item = thread_index; item < KEYS * PIECES; item += THREADS) {
            const uint k = item / PIECES;
            const uint c = item % PIECES;
            const int t = first + int(k);
            threadgroup half *to = staged + k * PREFILL_PITCH + c * PER;
            if (t < end && ((seen_mask >> k) & 1u) != 0u) {
                device const uint *codes = slab::row<uint>(code_table, ulong(t), rows_per_slab,
                    SEISMIC_DIM_KV * ROW_WORDS);
                device const half *coefficients = slab::row<half>(coefficient_table, ulong(t), rows_per_slab,
                    SEISMIC_DIM_KV * PAIRS * 2);
                uint packed[PER / 2];
                read_piece<B>(codes + ulong(kv_head) * ROW_WORDS, coefficients + ulong(kv_head) * PAIRS * 2, c,
                    packed);
                ATTENTION_UNROLL
                for (uint j = 0; j < PER / 2; j += 4)
                    *reinterpret_cast<threadgroup uint4 *>(to + 2 * j) =
                        uint4(packed[j], packed[j + 1], packed[j + 2], packed[j + 3]);
            } else {
                ATTENTION_UNROLL
                for (uint j = 0; j < PER; j += 8)
                    *reinterpret_cast<threadgroup uint4 *>(to + j) = uint4(0);
            }
        }
    }

    // History row `row` of every kv head decoded (or zeroed, when not
    // `decode`) into its [KV, W] F16 row at `to`, its code pieces striped
    // over one simdgroup's lanes.
    template <uint B>
    inline void decode_row(device const ulong *code_table, device const ulong *coefficient_table, uint row,
        bool decode, device half *to, uint lane) const {
        constexpr uint W = ATTENTION_W;
        constexpr uint PER = 128 / B;
        constexpr uint PIECES = W / PER;
        constexpr uint ROW_WORDS = lane_codes<B>::row_words;
        constexpr uint PAIRS = lane_codes<B>::pairs;
        device const uint *codes = nullptr;
        device const half *coefficients = nullptr;
        if (decode) {
            codes = slab::row<uint>(code_table, ulong(row), rows_per_slab, SEISMIC_DIM_KV * ROW_WORDS);
            coefficients = slab::row<half>(coefficient_table, ulong(row), rows_per_slab,
                SEISMIC_DIM_KV * PAIRS * 2);
        }
        ATTENTION_ROLLED
        for (uint item = lane; item < SEISMIC_DIM_KV * PIECES; item += 32) {
            const uint kv_head = item / PIECES;
            const uint c = item % PIECES;
            uint packed[PER / 2];
            if (decode) {
                read_piece<B>(codes + kv_head * ROW_WORDS, coefficients + kv_head * PAIRS * 2, c, packed);
            } else {
                ATTENTION_UNROLL
                for (uint j = 0; j < PER / 2; ++j)
                    packed[j] = 0u;
            }
            device half *piece = to + kv_head * W + c * PER;
            ATTENTION_UNROLL
            for (uint j = 0; j < PER / 2; j += 4)
                *reinterpret_cast<device uint4 *>(piece + 2 * j) =
                    uint4(packed[j], packed[j + 1], packed[j + 2], packed[j + 3]);
        }
    }

    template <uint THREADS, uint KEYS = PREFILL_KEYS>
    inline void stage_key(threadgroup half *staged, int first, int end, uint kv_head,
        uint thread_index, uint seen_mask = 0xffffffffu) const {
        stage<ATTENTION_KEY_BITS, THREADS, KEYS>(staged, key_codes, key_coefficients, rows_per_slab, first, end,
            kv_head, thread_index, seen_mask);
    }

    template <uint THREADS, uint KEYS = PREFILL_KEYS>
    inline void stage_value(threadgroup half *staged, int first, int end, uint kv_head,
        uint thread_index, uint seen_mask = 0xffffffffu) const {
        stage<ATTENTION_VALUE_BITS, THREADS, KEYS>(staged, value_codes, value_coefficients, rows_per_slab, first,
            end, kv_head, thread_index, seen_mask);
    }

    // One simdgroup's code pieces of KEYS history rows (`tile_rows`) of
    // columns [col0, col0 + WC) of one kv head, `stage`'s items split over
    // the 32 lanes: loaded into registers, then decoded into a tile region of
    // pitch WC + 8 by the matrix decode. Keys past the rows' count hold zero
    // codes and coefficients, which decode to zero.
    template <uint B, uint KEYS, uint WC>
    struct pieces {
        enum : uint {
            PER = 128 / B,
            PIECES = WC / PER,
            COUNT = (KEYS * PIECES + 31) / 32,
        };
        uint4 words[COUNT];
        half2 pair[COUNT];

        inline void load(device const ulong *code_table, device const ulong *coefficient_table,
            ulong rows_per_slab, tile_rows rows, uint kv_head, uint col0, uint lane) {
            if (rows.count == 0) {
                ATTENTION_UNROLL
                for (uint n = 0; n < COUNT; ++n) {
                    words[n] = uint4(0);
                    pair[n] = half2(0.0h);
                }
                return;
            }
            constexpr uint ROW_WORDS = lane_codes<B>::row_words;
            constexpr uint PAIRS = lane_codes<B>::pairs;
            const bool contiguous = !rows.gathered;
            const decode_slab_tile<uint> codes(code_table, rows_per_slab, rows.first, contiguous);
            const decode_slab_tile<half> coefficients(coefficient_table, rows_per_slab, rows.first, contiguous);
            ATTENTION_UNROLL
            for (uint n = 0; n < COUNT; ++n) {
                const uint item = lane + n * 32;
                const uint k = item / PIECES;
                const uint column = col0 + (item % PIECES) * PER;
                const int t = rows.at(k);
                words[n] = uint4(0);
                pair[n] = half2(0.0h);
                if (item < KEYS * PIECES && k < rows.count) {
                    words[n] = *reinterpret_cast<device const uint4 *>(
                        rows.of(codes, code_table, rows_per_slab, k, t, SEISMIC_DIM_KV * ROW_WORDS)
                            + ulong(kv_head) * ROW_WORDS + column * B / 32);
                    pair[n] = *reinterpret_cast<device const half2 *>(
                        rows.of(coefficients, coefficient_table, rows_per_slab, k, t, SEISMIC_DIM_KV * PAIRS * 2)
                            + (ulong(kv_head) * PAIRS + column / ATTENTION_GROUP) * 2);
                }
            }
        }

        // Decodes each piece in F16 (`decode_piece`).
        template <uint PITCH = WC + 8>
        inline void store(threadgroup half *staged, uint lane) const {
            ATTENTION_UNROLL
            for (uint n = 0; n < COUNT; ++n) {
                const uint item = lane + n * 32;
                if (item >= KEYS * PIECES)
                    continue;
                threadgroup half *to = staged + (item / PIECES) * PITCH + (item % PIECES) * PER;
                uint packed[PER / 2];
                decode_piece<B>(words[n], pair[n], packed);
                ATTENTION_UNROLL
                for (uint j = 0; j < PER / 2; j += 4)
                    *reinterpret_cast<threadgroup uint4 *>(to + 2 * j) =
                        uint4(packed[j], packed[j + 1], packed[j + 2], packed[j + 3]);
            }
        }
    };

    // The matrix decode's operands: F16 keys and values.
    typedef half KeyOperand;

    // A decode tile's key and value pieces of one column slice.
    template <uint KEYS, uint WC>
    struct decode_tile {
        pieces<ATTENTION_KEY_BITS, KEYS, WC> key;
        pieces<ATTENTION_VALUE_BITS, KEYS, WC> value;

        inline void store_key_direct(threadgroup half *staged, uint lane) const {
            key.template store<WC>(staged, lane);
        }

        inline void store_value_direct(threadgroup half *staged, uint lane) const {
            value.template store<WC>(staged, lane);
        }

        inline void store_key(threadgroup half *staged, uint lane) const {
            key.store(staged, lane);
        }

        inline void store_value(threadgroup half *staged, uint lane) const {
            value.store(staged, lane);
        }
    };

    template <uint KEYS, uint WC>
    inline void load_tile(thread decode_tile<KEYS, WC> &tile, tile_rows rows, uint kv_head, uint col0,
        uint lane) const {
        tile.key.load(key_codes, key_coefficients, rows_per_slab, rows, kv_head, col0, lane);
        tile.value.load(value_codes, value_coefficients, rows_per_slab, rows, kv_head, col0, lane);
    }
};

// Affine history's planes as their owner's tables (codes are integers, held as plain addresses): the
// write path (`hold`) and its read view (`reads`).
struct affine_planes {
    typedef affine_history History;
    device const ulong *key_codes;
    device const coefficient_plane *key_coefficients;
    device const ulong *value_codes;
    device const coefficient_plane *value_coefficients;
    ulong rows_per_slab;

    inline affine_history reads() const {
        return affine_history{key_codes, slab::reads(key_coefficients), value_codes, slab::reads(value_coefficients),
            rows_per_slab};
    }

    // A fresh row's key and value made what history holds (`held`) from one
    // encoding each, which is stored at `destination` unless it is negative.
    inline void hold(int destination, uint kv_head, uint lane, thread float (&k)[ATTENTION_E],
        thread float (&v)[ATTENTION_E]) const {
        typedef lane_codes<ATTENTION_KEY_BITS> key_lane;
        typedef lane_codes<ATTENTION_VALUE_BITS> value_lane;
        const lane_encoding<ATTENTION_KEY_BITS> key_encoding = held_encoding<true>(k);
        const lane_encoding<ATTENTION_VALUE_BITS> value_encoding = held_encoding<false>(v);
        decode(key_encoding, k);
        decode(value_encoding, v);
        if (destination < 0)
            return;
        const ulong vector = kv_head;
        store<ATTENTION_KEY_BITS>(key_encoding,
            slab::row<uint>(key_codes, ulong(destination), rows_per_slab,
                SEISMIC_DIM_KV * key_lane::row_words) + vector * key_lane::row_words,
            slab::out_row(key_coefficients, ulong(destination), rows_per_slab,
                SEISMIC_DIM_KV * key_lane::pairs * 2).offset(vector * key_lane::pairs * 2), lane);
        store<ATTENTION_VALUE_BITS>(value_encoding,
            slab::row<uint>(value_codes, ulong(destination), rows_per_slab,
                SEISMIC_DIM_KV * value_lane::row_words) + vector * value_lane::row_words,
            slab::out_row(value_coefficients, ulong(destination), rows_per_slab,
                SEISMIC_DIM_KV * value_lane::pairs * 2).offset(vector * value_lane::pairs * 2), lane);
    }
};
#endif
// The history row tiles a call's rows see (the entry's `history_tiles`):
// `count` listed tiles of PREFILL_HISTORY_TILE rows, distinct and ascending.
// Per-call storage of history rows holds listed tile i at slot i, so tiles
// adjacent in the history are adjacent in it.
#define PREFILL_HISTORY_TILE 256
struct held_tiles {
    device const int *tiles;
    uint count;

    // The listed tiles among the entry's `limit`: those before the first -1.
    static inline held_tiles listed(device const int *tiles, uint limit) {
        uint lo = 0;
        uint hi = limit;
        while (lo < hi) {
            const uint middle = (lo + hi) / 2;
            if (tiles[middle] >= 0)
                lo = middle + 1;
            else
                hi = middle;
        }
        return held_tiles{tiles, lo};
    }

    // The slot of history tile `tile`, or `count` when the call sees none of
    // its rows. One request's tiles are mostly one ascending run, which the
    // first probe finds.
    inline uint slot(uint tile) const {
        if (count == 0)
            return 0;
        const uint guess = tile - uint(tiles[0]);
        if (guess < count && uint(tiles[guess]) == tile)
            return guess;
        uint lo = 0;
        uint hi = count;
        while (lo < hi) {
            const uint middle = (lo + hi) / 2;
            if (uint(tiles[middle]) < tile)
                lo = middle + 1;
            else
                hi = middle;
        }
        return lo < count && uint(tiles[lo]) == tile ? lo : count;
    }
};

// Where the direct form over affine history keeps decoded rows: the entry
// charges a listed call's `partials` for the most key partitions any
// configuration takes (`charged`; attention.seismic), and what the call's
// own `taken` partitions leave holds the window, in rows of [KV, W] F32 (the
// partial outputs of one query head of every kv head) or of [KV, W] F16 keys
// and values. The first row holds the call's words: the round the next
// decode launch takes, the round the attend launch takes (each written by
// the other launch, so no launch reads a word it writes), and the listed
// tile count. A call whose class lists more rows (`limit` tiles) than the
// rest holds takes several rounds, and keeps each row's state over the
// rounds before the one under way ([M, H, W] partial outputs, then their
// statistics once per round parity, so a round reads the ones the round
// before wrote; `prefill_fold`). Then the key plane and the value plane,
// each `capacity` rows (whole tiles) and the zero rows.
struct history_window {
    enum : uint { DECODE = 0, ATTEND = 1, TILES = 2 };
    device uint *words;
    device float *kept;
    device float *kept_statistics;
    device half *keys;
    device half *values;
    uint capacity;

    // Row counts fit 32 bits (a launch's rows and partitions are few), and
    // 64-bit division is slow where every thread of a launch runs this.
    // `spare`, `state` and `capacity` are the declaration's SPARE, STATE and
    // WINDOW or ROUND (attention.seismic), which the launch grids follow.
    static inline history_window in(device float *partials, uint M, uint taken, uint charged, uint limit) {
        constexpr ulong ROW = SEISMIC_DIM_KV * ATTENTION_W;
        constexpr uint TILE = PREFILL_HISTORY_TILE;
        constexpr uint PAD = PREFILL_PAD;
        constexpr uint G = ATTENTION_QUERY_GROUP;
        device float *rows = partials + ulong(taken * M * G) * ROW;
        const uint spare = (charged - taken) * M * G - 1 - PAD;
        const uint state = M * G + (M * G * 4 + ATTENTION_W - 1) / ATTENTION_W;
        const bool rounds = limit * TILE > spare / TILE * TILE;
        const uint capacity = (rounds ? spare - state : spare) / TILE * TILE;
        device half *keys = reinterpret_cast<device half *>(rows + ulong(rounds ? 1 + state : 1) * ROW);
        return history_window{reinterpret_cast<device uint *>(rows), rows + ROW, rows + ulong(1 + M * G) * ROW, keys,
            keys + ulong(capacity + PAD) * ROW, capacity};
    }

    // The rounds a call that lists `tiles` tiles takes.
    inline uint rounds(uint tiles) const {
        return tiles == 0 ? 1u : (tiles * PREFILL_HISTORY_TILE - 1) / capacity + 1;
    }
};

// Affine history decoded to F16 for one round of a call (`prefill_decode`),
// the DIRECT form's history operands: read as device tensors, or staged like
// the fresh rows. The call's history is its listed tiles' rows in list order
// (slot row x is row x % 256 of listed tile x / 256), and round r holds the
// slot rows [r capacity, (r + 1) capacity) as [.., KV, W] key and value
// planes, as the staged tiles hold their rows, then zero rows. A history
// that fits takes one round. A key of a tile the call does not see (between
// two rows' spans of one index) reads the zero rows.
struct decoded_history {
    enum : bool { AFFINE = true };
    typedef half Operand;
    device const half *key;
    device const half *value;
    held_tiles tiles;
    uint capacity;
    uint round;
    uint rows_per_slab;

    static inline decoded_history of(history_window window, held_tiles tiles, uint round, uint rows_per_slab) {
        return decoded_history{window.keys, window.values, tiles, window.capacity, round, rows_per_slab};
    }

    // The call's slot rows, the round's first, and how many it holds (the
    // zero rows follow them).
    inline int extent() const { return int(tiles.count) * PREFILL_HISTORY_TILE; }
    inline int origin() const { return int(round * capacity); }
    inline uint filled() const { return uint(metal::clamp(extent() - origin(), 0, int(capacity))); }

    // Rounds are whole tiles, so a round's rows are the rows of consecutive
    // listed tiles.
    inline prefill_held held() const {
        constexpr int TILE = PREFILL_HISTORY_TILE;
        const uint last = tiles.count == 0 ? 0u : uint(extent() - 1) / capacity;
        // A call of one round takes every key.
        if (last == 0)
            return prefill_held{round == 0, true, true, 0, INT_MAX};
        const int lo = metal::min(origin(), extent());
        const int hi = metal::min(origin() + int(capacity), extent());
        const bool any = lo < hi;
        return prefill_held{round <= last, round == 0, round == last,
            any ? tiles.tiles[lo / TILE] * TILE : 0, any ? (tiles.tiles[(hi - 1) / TILE] + 1) * TILE : 0};
    }

    // The scratch row of history row `at`, which the round holds unless its
    // tile is not listed: then the first zero row.
    inline ulong row(int at) const {
        constexpr uint TILE = PREFILL_HISTORY_TILE;
        const uint slot = tiles.slot(uint(at) / TILE);
        if (slot == tiles.count)
            return filled();
        return ulong(int(slot * TILE + uint(at) % TILE) - origin());
    }

    // A staged tile's rows up to its first history tile boundary, then the
    // rest: each part is contiguous in the scratch.
    template <uint THREADS, uint KEYS>
    inline void stage(threadgroup half *staged, device const half *plane, int first, int end, uint kv_head,
        uint thread_index, uint seen_mask = 0xffffffffu) const {
        constexpr uint W = ATTENTION_W;
        constexpr uint PIECES = W / 8;
        constexpr int TILE = PREFILL_HISTORY_TILE;
        static_assert(KEYS <= PREFILL_PAD && KEYS <= PREFILL_HISTORY_TILE, "a staged tile fits the zero rows");
        const int boundary = (first / TILE + 1) * TILE;
        const ulong head = row(first);
        const ulong tail = boundary < metal::min(first + int(KEYS), end) ? row(boundary) : 0;
        ATTENTION_ROLLED
        for (uint item = thread_index; item < KEYS * PIECES; item += THREADS) {
            const uint k = item / PIECES;
            const uint c = (item % PIECES) * 8;
            const int t = first + int(k);
            uint4 bits = uint4(0);
            if (t < end && ((seen_mask >> k) & 1u) != 0u)
                bits = *reinterpret_cast<device const uint4 *>(
                    plane + ((t < boundary ? head + k : tail + ulong(t - boundary)) * SEISMIC_DIM_KV + kv_head) * W + c);
            *reinterpret_cast<threadgroup uint4 *>(staged + k * PREFILL_PITCH + c) = bits;
        }
    }

    template <uint THREADS, uint KEYS = PREFILL_KEYS>
    inline void stage_key(threadgroup half *staged, int first, int end, uint kv_head, uint thread_index,
        uint seen_mask = 0xffffffffu) const {
        stage<THREADS, KEYS>(staged, key, first, end, kv_head, thread_index, seen_mask);
    }

    template <uint THREADS, uint KEYS = PREFILL_KEYS>
    inline void stage_value(threadgroup half *staged, int first, int end, uint kv_head, uint thread_index,
        uint seen_mask = 0xffffffffu) const {
        stage<THREADS, KEYS>(staged, value, first, end, kv_head, thread_index, seen_mask);
    }

    // The operand rows that hold history row `at` of the round: from its
    // scratch row to the end of its slab or of the round's rows, whichever
    // is first (the tiles of a run of keys every row sees are all listed,
    // so they are contiguous in the scratch), or for a tile the call does
    // not see the zero rows, to the end of that tile.
    inline direct_rows<half> direct(int at, uint kv_head) const {
        constexpr int TILE = PREFILL_HISTORY_TILE;
        constexpr int PAD = PREFILL_PAD;
        device const half *keys = key + kv_head * ATTENTION_W;
        device const half *values = value + kv_head * ATTENTION_W;
        const uint slot = tiles.slot(uint(at) / uint(TILE));
        if (slot == tiles.count) {
            const ulong zeros = ulong(filled()) * SEISMIC_DIM_KV * ATTENTION_W;
            const int left = metal::min(PAD, (at / TILE + 1) * TILE - at);
            return direct_rows<half>{keys + zeros, values + zeros, at - (PAD - left), PAD};
        }
        const int position = int(slot) * TILE + at % TILE - origin();
        const int first = at - position;
        const int slab = (at / int(rows_per_slab) + 1) * int(rows_per_slab);
        return direct_rows<half>{keys, values, first, metal::min(slab, at + int(filled()) - position) - first};
    }
};

// The decode launch of the DIRECT form over affine history
// (`prefill_decode`): one simdgroup per scratch row. A scratch row the round
// holds is its history row decoded for every kv head, 16-byte code pieces
// striped over the lanes, to F16 exactly as `affine_history::stage` decodes
// it (zero past the history's T rows); the PREFILL_PAD rows after
// the round's last are zeroed, and the rest are left alone.
#ifdef ATTENTION_AFFINE_HISTORY
inline void prefill_decode(affine_history history, history_window window, decoded_history decoded, ulong T,
    uint row, uint lane) {
    constexpr uint W = ATTENTION_W;
    constexpr uint KV = SEISMIC_DIM_KV;
    constexpr uint TILE = PREFILL_HISTORY_TILE;
    const uint filled = decoded.filled();
    if (row >= filled + PREFILL_PAD)
        return;
    ulong source = 0;
    if (row < filled) {
        const uint x = uint(decoded.origin()) + row;
        source = ulong(uint(decoded.tiles.tiles[x / TILE])) * TILE + x % TILE;
    }
    const bool decode = row < filled && source < T;
    history.template decode_row<ATTENTION_KEY_BITS>(history.key_codes, history.key_coefficients, uint(source), decode,
        window.keys + ulong(row) * KV * W, lane);
    history.template decode_row<ATTENTION_VALUE_BITS>(history.value_codes, history.value_coefficients, uint(source),
        decode, window.values + ulong(row) * KV * W, lane);
}
#endif


// L1: one simdgroup per (row, kv head), rows padded to whole QT tiles: the
// kv head's G query heads, then its key and value, all rotated by the row's
// one rotary table. Queries and keys are prepared in the activation dtype and go to
// scratch exactly as rounded, as the history policy's operands (L2 applies
// the softmax scale to the F32 scores); padding rows' queries are zero. The
// value (normalized under ATTENTION_VALUE_NORM) is copied beside the key so
// L2 reads every fresh operand from aligned scratch. The key and value go to
// scratch as history holds them, from the one encoding the history policy
// appends at the row's destination (`hold`). A layer without fresh rows
// prepares only queries.
template <typename Operand>
inline Operand prefill_operand(float v) {
    if constexpr (metal::is_same<Operand, half>::value
        && !metal::is_same<activation::Act, element::F16>::value) {
        if (metal::isfinite(v))
            v = metal::clamp(v, -65504.0f, 65504.0f);
    }
    return Operand(v);
}

template <uint QT, class Planes>
inline void prefill_prepare(Planes planes, device const Scalar *query,
    device const Scalar *key, device const Scalar *value, device const float *query_norm,
    device const float *key_norm, device const float *value_norm, device const int *rotary_components,
    device const float *rotary_frequencies, device const float *rotary_amplitudes,
    device const int *coordinates, device const int *destinations,
    device typename Planes::History::Operand *queries, device typename Planes::History::Operand *keys,
    device typename Planes::History::Operand *values, ulong M, float epsilon, bool inject_only,
    uint group, uint simd, uint lane, rounding::Rounding key_rounding) {
    typedef typename Planes::History::Operand Operand;
    constexpr uint W = ATTENTION_W;
    constexpr uint E = ATTENTION_E;
    constexpr uint KV = SEISMIC_DIM_KV;
    constexpr uint G = ATTENTION_QUERY_GROUP;
    const ulong item = ulong(group) * 8 + simd;
    const ulong row = item / KV;
    const ulong kv_head = item % KV;
    const ulong padded = (M + QT - 1) / QT * QT;
    if (row >= M) {
        if (inject_only)
            return;
        if (row < padded)
            for (uint g = 0; g < G; ++g)
                for (uint i = 0; i < E; ++i)
                    queries[(row * KV * G + kv_head * G + g) * W + lane * E + i] = Operand(0.0f);
        if (PREFILL_DIRECT != 0 && row < PREFILL_FRESH_ROWS(M)) {
            // The direct form's last fresh step reads past the rows: zeros.
            const ulong at = (row * KV + kv_head) * W + lane * E;
            for (uint i = 0; i < E; ++i) {
                keys[at + i] = Operand(0.0f);
                values[at + i] = Operand(0.0f);
            }
        }
        return;
    }
    const rotary_table table(coordinates + row * 4, rotary_components, rotary_frequencies, rotary_amplitudes, lane);
    float x[E];
    if (!inject_only) {
        for (uint g = 0; g < G; ++g) {
            const ulong head = row * KV * G + kv_head * G + g;
            head_rotary<ATTENTION_QUERY_NORM>(query + head * ATTENTION_QUERY_STRIDE, query_norm, table, epsilon, lane, x);
            for (uint i = 0; i < E; ++i) {
                queries[head * W + lane * E + i] = prefill_operand<Operand>(activation::Act::round(x[i]));
            }
        }
    }
    if (!ATTENTION_FRESH)
        return;
    const ulong source = (row * KV + kv_head) * W;
    fresh_row<true>(key, value, key_norm, value_norm, table, row, uint(kv_head), epsilon, key_rounding, lane, x);
    // A stored-key value is the prepared key: copied, not prepared again.
    float y[E];
    if (ATTENTION_STORED_KEY)
        for (uint i = 0; i < E; ++i)
            y[i] = x[i];
    else
        fresh_row<false>(key, value, key_norm, value_norm, table, row, uint(kv_head), epsilon, key_rounding, lane, y);
    planes.hold(destinations[row], uint(kv_head), lane, x, y);
    if (inject_only)
        return;
    for (uint i = 0; i < E; ++i) {
        keys[source + lane * E + i] = prefill_operand<Operand>(x[i]);
        values[source + lane * E + i] = prefill_operand<Operand>(y[i]);
    }
}

// The per-simdgroup arithmetic of one L2 output window: 8 query rows of one
// head against each staged key tile, the online softmax in the exp2 domain,
// and the F32 output from activation-dtype probabilities. `scores` forms a
// key tile's probabilities and rescales the output (K staged); `accumulate`
// adds their product with the staged V; `store` publishes the window.
// A launch's WorkList selection (`unit_reads`' per-row block bitmap,
// `words` words a row, `block_rows` keys a block; none when `words` is 0),
// with what its list launch (`prefill_list`) leaves: each row's key ordinal
// at the start of each of its spans (`bases`, [M][R + 1]) and each query
// tile's listed key tiles (`lists`, [tiles][capacity] (span, first);
// `listed` counts them).
struct prefill_selection {
    device const uint *bitmap;
    device const int *bases;
    device const int2 *lists;
    device const uint *listed;
    uint words;
    int block_rows;
    uint capacity;
};

struct prefill_rows {
    device const int *visible;
    device const int *fresh;
    ulong R;
    ulong index;
    bool historical;
    // When `to` is past `from`, only the keys [from, to) of the span count.
    int from;
    int to;
    // The WorkList selection, when the launch has one (zero `words`
    // otherwise).
    prefill_selection selection;
    // The [lo, hi) key bounds of token `token` in this span.
    inline int2 at(ulong token) const {
        device const int *bounds = historical ? visible + (token * R + index) * 2 : fresh + token * 2;
        if (to > from)
            return int2(metal::max(bounds[0], from), metal::min(bounds[1], to));
        return int2(bounds[0], bounds[1]);
    }
    // Whether token `token` reads key `key` of this span, which lies within
    // its bounds: always without a selection, else when the bit of the
    // key's block is set (a block past the bitmap is not read).
    inline bool reads(ulong token, int key) const {
        if (selection.words == 0)
            return true;
        device const int *bounds = historical ? visible + (token * R + index) * 2 : fresh + token * 2;
        const int ordinal = selection.bases[token * (R + 1) + (historical ? index : R)] + key - bounds[0];
        const uint block = uint(ordinal) / uint(selection.block_rows);
        return block / 32 < selection.words
            && ((selection.bitmap[token * selection.words + block / 32] >> (block % 32)) & 1u) != 0u;
    }
};

// Bit k is set iff at least one row of the QT-row query tile starting at
// `first_row` attends to key `first + k` within `[first, min(first + KEYS, end))`.
// Used on non-common staged tiles so unseen tail or gap rows in KV slabs
// (which may hold stale NaN/Inf bytes) are zeroed when staged instead of
// injecting `0.0 * NaN/Inf = NaN` into P * V.
template <uint KEYS>
inline uint prefill_tile_seen(prefill_rows rows, ulong first_row, ulong M, uint QT, int first, int end, uint lane) {
    const int tile_end = metal::min(first + int(KEYS), end);
    uint bits = 0u;
    const ulong token = first_row + lane;
    if (lane < QT && token < M) {
        const int2 bounds = rows.at(token);
        const int lo = metal::max(bounds.x, first);
        const int hi = metal::min(bounds.y, tile_end);
        if (lo < hi) {
            if (rows.selection.words == 0) {
                const uint count = uint(hi - lo);
                bits = (count >= 32u ? 0xffffffffu : ((1u << count) - 1u)) << uint(lo - first);
            } else {
                for (int t = lo; t < hi; ++t) {
                    if (rows.reads(token, t))
                        bits |= 1u << uint(t - first);
                }
            }
        }
    }
    return simd_or(bits);
}

// The fragment form: lane (fm, fn) holds row fm, columns fn, fn + 1 of every
// 8x8 fragment; each row's statistics are replicated over its lanes. The
// state is one `prefill_fragments` value.
template <uint QT, class History>
struct prefill_fragments {
    typedef typename History::Operand Operand;
    static constant constexpr uint ROWS = 8;
    static constant constexpr uint W = ATTENTION_W;
    static constant constexpr uint KEYS = PREFILL_KEYS;
    static constant constexpr uint DB = W / 8;
    static constant constexpr uint KB = KEYS / 8;
    static constant constexpr uint WINDOW = W < PREFILL_WINDOW ? W : PREFILL_WINDOW;
    static constant constexpr uint WB = WINDOW / 8;
    static constant constexpr uint PITCH = PREFILL_PITCH;
    uint fm, fn;
    simdgroup_matrix<float, 8, 8> output[WB];
    simdgroup_matrix<Operand, 8, 8> probabilities[KB];
    float maximum;
    float denominator;

    // The lane's fragment coordinates. The struct stays an aggregate: Metal
    // 4.1 gives simdgroup matrices no default constructor for a member
    // initializer.
    static inline void place(thread prefill_fragments &self, uint lane) {
        const uint quad = lane / 4;
        self.fm = (quad & 4) + ((lane / 2) % 4);
        self.fn = (quad & 2) * 2 + (lane % 2) * 2;
    }

    static inline void reset(thread prefill_fragments &self) {
        ATTENTION_UNROLL
        for (uint d = 0; d < WB; ++d)
            self.output[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        self.maximum = -INFINITY;
        self.denominator = 0.0f;
    }

    // `staged` is the tile's rows at `pitch` elements: the staged tile, or
    // operand rows in device memory.
    template <class Tile>
    static inline void scores(device const Operand *query_rows, Tile staged, ulong pitch, int first,
        bool common, prefill_rows rows, ulong first_token, ulong M, float scale, thread prefill_fragments &self) {
        const ulong token = first_token + self.fm;
        simdgroup_matrix<float, 8, 8> scores[KB];
        ATTENTION_UNROLL
        for (uint j = 0; j < KB; ++j)
            scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d) {
            simdgroup_matrix<Operand, 8, 8> q;
            simdgroup_load(q, query_rows + d * 8, SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP * W);
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j) {
                simdgroup_matrix<Operand, 8, 8> k;
                simdgroup_load(k, staged + j * 8 * pitch + d * 8, pitch, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(scores[j], q, k, scores[j]);
            }
        }

        // Rows' bounds are read only for a tile outside the common
        // interval, so they hold no registers across the key loop.
        int row_lo = 0;
        int row_hi = 0;
        if (!common && token < M) {
            const int2 bounds = rows.at(token);
            row_lo = bounds.x;
            row_hi = bounds.y;
        }
        float tile_maximum = -INFINITY;
        ATTENTION_UNROLL
        for (uint j = 0; j < KB; ++j) {
            ATTENTION_UNROLL
            for (uint e = 0; e < 2; ++e) {
                float s = scores[j].thread_elements()[e] * scale;
                if (!common) {
                    const int t = first + int(j * 8 + self.fn + e);
                    if (!(t >= row_lo && t < row_hi) || !rows.reads(token, t))
                        s = -INFINITY;
                }
                scores[j].thread_elements()[e] = s;
                tile_maximum = metal::max(tile_maximum, s);
            }
        }
        tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(1)));
        tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(8)));
        const float next = metal::max(self.maximum, tile_maximum);
        const bool seen = next > -INFINITY;
        const float carry = seen ? metal::fast::exp2(self.maximum - next) : 1.0f;
        // Probabilities enter the PV product as operands; the
        // denominator sums them in F32.
        float tile_sum = 0.0f;
        ATTENTION_UNROLL
        for (uint j = 0; j < KB; ++j) {
            ATTENTION_UNROLL
            for (uint e = 0; e < 2; ++e) {
                const float s = scores[j].thread_elements()[e];
                const float p = s > -INFINITY ? metal::fast::exp2(s - next) : 0.0f;
                self.probabilities[j].thread_elements()[e] = Operand(p);
                tile_sum += p;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
        self.denominator = metal::fma(self.denominator, carry, tile_sum);
        self.maximum = next;
        ATTENTION_UNROLL
        for (uint d = 0; d < WB; ++d) {
            self.output[d].thread_elements()[0] *= carry;
            self.output[d].thread_elements()[1] *= carry;
        }
    }

    template <class Tile>
    static inline void accumulate(Tile staged, ulong pitch, uint window_first, thread prefill_fragments &self) {
        ATTENTION_UNROLL
        for (uint d = 0; d < WB; ++d) {
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j) {
                simdgroup_matrix<Operand, 8, 8> v;
                simdgroup_load(v, staged + j * 8 * pitch + window_first + d * 8, pitch);
                simdgroup_multiply_accumulate(self.output[d], self.probabilities[j], v, self.output[d]);
            }
        }
    }

    // Masked device-memory accumulate (used by `prefill_coissue::recompute`):
    // skips blocks with no active keys and stages partial/gapped 8-key blocks
    // with zeroed inactive rows so unwritten/recycled KV slab rows outside
    // `[valid_lo, valid_hi)` (or unseen gaps) never enter `0.0 * NaN/Inf = NaN`.
    static inline void accumulate_masked(device const Operand *value_rows, ulong pitch, uint window_first,
        int valid_lo, int valid_hi, threadgroup Operand *v_stage, uint lane, thread prefill_fragments &self) {
        constexpr uint PIECES = WINDOW / 8;
        ATTENTION_UNROLL
        for (uint j = 0; j < KB; ++j) {
            uint lane_mask = 0u;
            const int k0 = int(j * 8 + self.fn);
            if (k0 >= valid_lo && k0 < valid_hi && self.probabilities[j].thread_elements()[0] != Operand(0.0f))
                lane_mask |= 1u << self.fn;
            if (k0 + 1 >= valid_lo && k0 + 1 < valid_hi
                && self.probabilities[j].thread_elements()[1] != Operand(0.0f))
                lane_mask |= 1u << (self.fn + 1);
            const uint active_mask = simd_or(lane_mask);
            if (active_mask == 0u)
                continue;
            if (active_mask == 0xffu) {
                ATTENTION_UNROLL
                for (uint d = 0; d < WB; ++d) {
                    simdgroup_matrix<Operand, 8, 8> v;
                    simdgroup_load(v, value_rows + j * 8 * pitch + window_first + d * 8, pitch);
                    simdgroup_multiply_accumulate(self.output[d], self.probabilities[j], v, self.output[d]);
                }
                continue;
            }
            for (uint item = lane; item < 8 * PIECES; item += 32) {
                const uint k = item / PIECES;
                const uint c = (item % PIECES) * 8;
                uint4 bits = uint4(0);
                if (((active_mask >> k) & 1u) != 0u)
                    bits = *reinterpret_cast<device const uint4 *>(
                        value_rows + (j * 8 + k) * pitch + window_first + c);
                *reinterpret_cast<threadgroup uint4 *>(v_stage + k * WINDOW + c) = bits;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            ATTENTION_UNROLL
            for (uint d = 0; d < WB; ++d) {
                simdgroup_matrix<Operand, 8, 8> v;
                simdgroup_load(v, v_stage + d * 8, WINDOW);
                simdgroup_multiply_accumulate(self.output[d], self.probabilities[j], v, self.output[d]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // A split tile stores (partial output, maximum, denominator) per row and
    // partition; an unsplit one its gated output (with the head's sink, if
    // any). Stages each simdgroup's output fragments through its own share of
    // threadgroup scratch via `simdgroup_store` and publishes coalesced rows
    // (avoiding direct `thread_elements()` scattered device stores, which
    // intermittently drop upper-half-simdgroup writes on Apple M5 / Metal 4).
    template <uint CHUNK_WB>
    static inline void store(device const Scalar *query, device const Scalar *gate,
        element::Out<activation::Act> result, device float *partials, device float *statistics, ulong first_token,
        ulong M, uint head, uint partition, uint active, uint window_first, bool softplus, device const float *sinks,
        threadgroup float *stage, uint lane, thread prefill_fragments &self) {
        constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
        static_assert(CHUNK_WB >= 1 && CHUNK_WB <= WB, "stage holds at least one 8x8 output tile");
        if (active > 1) {
            ATTENTION_UNROLL
            for (uint d0 = 0; d0 < WB; d0 += CHUNK_WB) {
                const uint chunk = metal::min(CHUNK_WB, WB - d0);
                const uint chunk_cols = chunk * 8;
                ATTENTION_UNROLL
                for (uint dc = 0; dc < CHUNK_WB; ++dc) {
                    if (d0 + dc < WB)
                        simdgroup_store(self.output[d0 + dc], stage + dc * 8, chunk_cols);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r_off = 0; r_off < 8; ++r_off) {
                    const ulong token = first_token + r_off;
                    if (token >= M)
                        continue;
                    const ulong slot = (ulong(partition) * M + token) * H + head;
                    device float *dst = partials + slot * W + window_first + d0 * 8;
                    threadgroup const float *src = stage + r_off * chunk_cols;
                    for (uint c = lane; c < chunk_cols; c += 32)
                        dst[c] = src[c];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (self.fn == 0) {
                stage[self.fm * 2] = self.maximum;
                stage[self.fm * 2 + 1] = self.denominator;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8) {
                const ulong token = first_token + lane;
                if (token < M) {
                    const ulong slot = (ulong(partition) * M + token) * H + head;
                    statistics[slot * 2] = stage[lane * 2];
                    statistics[slot * 2 + 1] = stage[lane * 2 + 1];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        if (self.fn == 0)
            stage[self.fm] = (first_token + self.fm < M)
                ? (1.0f / divisor(sinks, head, self.maximum, self.denominator))
                : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float lane_inv = (lane < 8) ? stage[lane] : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        ATTENTION_UNROLL
        for (uint d0 = 0; d0 < WB; d0 += CHUNK_WB) {
            const uint chunk = metal::min(CHUNK_WB, WB - d0);
            const uint chunk_cols = chunk * 8;
            ATTENTION_UNROLL
            for (uint dc = 0; dc < CHUNK_WB; ++dc) {
                if (d0 + dc < WB)
                    simdgroup_store(self.output[d0 + dc], stage + dc * 8, chunk_cols);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r_off = 0; r_off < 8; ++r_off) {
                const float inverse = simd_shuffle(lane_inv, ushort(r_off));
                const ulong token = first_token + r_off;
                if (token >= M)
                    continue;
                const ulong base = (token * H + head) * W;
                threadgroup const float *src = stage + r_off * chunk_cols;
                for (uint c = lane; c < chunk_cols; c += 32) {
                    const uint column = window_first + d0 * 8 + c;
                    result.put(base + column, gate_output(query, gate, token, head, column,
                        src[c] * inverse, softplus));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
};

#if SEISMIC_HAS_TENSOR_OPS
// The tensor-operation form: the first QT G / 16 simdgroups own 16 rows each
// (`prefill_owner`) and multiply, while every simdgroup stages. Per key tile:
// computing simdgroups form S = Q K^T (`matmul2d`, execution_simdgroup scope)
// from the staged K; after a threadgroup barrier (no simdgroup still reads K)
// each stores S over the K tile, ROWS x KEYS floats per simdgroup, where
// lanes own rows (2 lanes per row, KEYS / 2 columns each, as the fragment
// form's lanes do) for the online softmax; the operand-rounded probabilities go to
// the simdgroup's `exchange` slot as the P V left operand, and once V is
// staged (over K) the output accumulates P V. The output is a cooperative
// tensor; per-row carries and inverses reach its rows through the slot's 16
// row floats. The form applies when 16 <= QT and every S fits over the tile
// (QT G F32 rows within a tile row's bytes).
constexpr bool prefill_tensors_fit(uint QT) {
    return QT >= 16
        && QT * PREFILL_HEADS * 4 <= PREFILL_PITCH * 2
        && PREFILL_KEYS * PREFILL_PITCH * 2
            + 65 * 16
            + (QT * PREFILL_HEADS / 16) * (16 * PREFILL_KEYS / 2 + 16) * 4 <= 32768;
}

// When values are stored keys (VK = 1), keeping S in each computing
// simdgroup's exchange slot leaves `staged` intact so stage_value is skipped
// completely, whenever staged + intervals + exchange fits in 32 KiB.
constexpr bool prefill_tensors_keep_staged(uint QT) {
    return ATTENTION_STORED_KEY != 0
        && PREFILL_KEYS * PREFILL_PITCH * 2
            + (QT * PREFILL_HEADS / 16) * (16 * PREFILL_KEYS) * 4
            + 65 * 16 <= 32768;
}

template <uint QT, class History>
struct prefill_tensors {
    typedef typename History::Operand Operand;
    static constant constexpr uint ROWS = 16;
    static constant constexpr uint KEYS = PREFILL_KEYS;
    static constant constexpr uint W = ATTENTION_W;
    static constant constexpr uint WINDOW = W < PREFILL_WINDOW ? W : PREFILL_WINDOW;
    static constant constexpr uint WINDOWS = W / WINDOW;
    static constant constexpr int32_t PITCH = PREFILL_PITCH;
    static constant constexpr uint LANES = 32 / ROWS;
    static constant constexpr uint COLUMNS = KEYS / LANES;
    static constant constexpr uint THREADS = QT * PREFILL_HEADS * 4;
    static constant constexpr bool KEEP_STAGED = prefill_tensors_keep_staged(QT);
    // Floats of one simdgroup's exchange slot: P, then one value per row
    // (or ROWS * KEYS floats when S lives in exchange to keep staged K intact).
    static constant constexpr uint PUBLISHED = ROWS * KEYS * sizeof(Operand) / 4;
    static constant constexpr uint EXCHANGE = KEEP_STAGED ? ROWS * KEYS : PUBLISHED + ROWS;
    typedef metal::extents<int32_t, W, ROWS> q_extents;
    typedef metal::extents<int32_t, W, KEYS> k_extents;
    typedef metal::extents<int32_t, WINDOW, KEYS> v_extents;
    typedef metal::extents<int32_t, KEYS, ROWS> s_extents;
    typedef metal::tensor<device Operand, q_extents, metal::tensor_inline> q_tensor;
    typedef metal::tensor<threadgroup Operand, k_extents, metal::tensor_inline> k_tensor;
    typedef metal::tensor<threadgroup Operand, v_extents, metal::tensor_inline> v_tensor;
    typedef metal::tensor<threadgroup float, s_extents, metal::tensor_inline> s_tensor;
    typedef metal::tensor<threadgroup Operand, s_extents, metal::tensor_inline> p_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, KEYS, W, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> score_op;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, WINDOW, KEYS, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> output_op;
    typedef typename output_op::template cooperative_tensor_row_reduction_destination_t<p_tensor, v_tensor, float>
        output_rows;

    // Each lane's row value (published by the row's first lane) as the
    // output's row tensor.
    static inline output_rows load_rows(threadgroup float *exchange, uint lane, float value) {
        threadgroup float *published = exchange + PUBLISHED;
        if (lane % LANES == 0)
            published[lane / LANES] = value;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        output_op op;
        output_rows rows = op.template get_row_reduction_destination_cooperative_tensor<p_tensor, v_tensor, float>();
        ATTENTION_UNROLL
        for (uint16_t i = 0; i < rows.get_capacity(); ++i)
            if (rows.is_valid_element(i))
                rows[i] = published[rows.get_multidimensional_index(i)[0]];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        return rows;
    }

    template <bool PAIR>
    static inline void run_pass(History history, device const Scalar *query, device const Scalar *gate,
        device const int *visible, device const int *fresh, element::Out<activation::Act> result,
        device const Operand *keys, device const Operand *values, device float *partials, device float *statistics,
        ulong M, ulong R, float scale, bool softplus, threadgroup Operand *staged,
        threadgroup const prefill_interval *intervals, threadgroup float *exchange, uint kv_head, uint partition,
        uint active, uint tiles_lo, uint tiles_hi, device const Operand *query_rows, uint head, ulong first_token,
        bool computes, uint owner, uint thread_index, uint lane, prefill_selection selection, uint tile,
        device const float *sinks, uint window_first, bool write_stats) {
        constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
        q_tensor q(const_cast<device Operand *>(query_rows), q_extents(),
            metal::array<int32_t, 2>{1, int32_t(H * W)});
        k_tensor k(staged, k_extents(), metal::array<int32_t, 2>{1, PITCH});
        threadgroup float *slot = KEEP_STAGED
            ? exchange
            : reinterpret_cast<threadgroup float *>(staged) + owner * ROWS * KEYS;
        s_tensor s(slot, s_extents(), metal::array<int32_t, 2>{1, int32_t(KEYS)});
        threadgroup Operand *probabilities = reinterpret_cast<threadgroup Operand *>(exchange);
        p_tensor p(probabilities, s_extents(), metal::array<int32_t, 2>{1, int32_t(KEYS)});
        v_tensor v0(staged + window_first, v_extents(), metal::array<int32_t, 2>{1, PITCH});
        v_tensor v1(staged + (PAIR ? window_first + WINDOW : window_first), v_extents(),
            metal::array<int32_t, 2>{1, PITCH});
        score_op score;
        output_op product;
        auto scores = score.template get_destination_cooperative_tensor<q_tensor, k_tensor, float>();
        auto output0 = product.template get_destination_cooperative_tensor<p_tensor, v_tensor, float>();
        auto output1 = product.template get_destination_cooperative_tensor<p_tensor, v_tensor, float>();
        const uint row = lane / LANES;
        const uint column0 = (lane % LANES) * COLUMNS;
        const ulong token = first_token + row;
        ATTENTION_UNROLL
        for (uint16_t i = 0; i < output0.get_capacity(); ++i)
            if (output0.is_valid_element(i))
                output0[i] = 0.0f;
        if constexpr (PAIR) {
            ATTENTION_UNROLL
            for (uint16_t i = 0; i < output1.get_capacity(); ++i)
                if (output1.is_valid_element(i))
                    output1[i] = 0.0f;
        }
        float maximum = -INFINITY;
        float denominator = 0.0f;

        const auto step = [&](int first, prefill_interval interval, bool historical, bool common, prefill_rows rows) {
            const uint seen_mask = common
                ? 0xffffffffu
                : prefill_tile_seen<KEYS>(rows, ulong(tile) * QT, M, QT, first, interval.hi, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (historical)
                history.template stage_key<THREADS>(staged, first, interval.hi, kv_head, thread_index, seen_mask);
            else
                prefill_stage<THREADS>(staged, keys, first, interval.hi, kv_head, thread_index, seen_mask);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (computes)
                score.run(q, k, scores);
            if constexpr (!KEEP_STAGED)
                threadgroup_barrier(mem_flags::mem_threadgroup);
            if (computes) {
                scores.store(s);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                // Rows' bounds are read only for a tile outside the common interval.
                int row_lo = 0;
                int row_hi = 0;
                if (!common && token < M) {
                    const int2 bounds = rows.at(token);
                    row_lo = bounds.x;
                    row_hi = bounds.y;
                }
                float x[COLUMNS];
                float tile_maximum = -INFINITY;
                ATTENTION_UNROLL
                for (uint j = 0; j < COLUMNS; ++j) {
                    float value = slot[row * KEYS + column0 + j] * scale;
                    if (!common) {
                        const int t = first + int(column0 + j);
                        if (!(t >= row_lo && t < row_hi) || !rows.reads(token, t))
                            value = -INFINITY;
                    }
                    x[j] = value;
                    tile_maximum = metal::max(tile_maximum, value);
                }
                ATTENTION_UNROLL
                for (ushort offset = 1; offset < LANES; offset <<= 1)
                    tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, offset));
                const float next = metal::max(maximum, tile_maximum);
                const bool seen = next > -INFINITY;
                const float carry = seen ? metal::fast::exp2(maximum - next) : 1.0f;
                // When S lives in exchange, ensure all lanes finished reading
                // S before writing probabilities into the front of exchange.
                if constexpr (KEEP_STAGED)
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                // Probabilities enter the PV product as operands; the
                // denominator sums them in F32.
                float tile_sum = 0.0f;
                ATTENTION_UNROLL
                for (uint j = 0; j < COLUMNS; ++j) {
                    const float probability = x[j] > -INFINITY ? metal::fast::exp2(x[j] - next) : 0.0f;
                    probabilities[row * KEYS + column0 + j] = Operand(probability);
                    tile_sum += probability;
                }
                ATTENTION_UNROLL
                for (ushort offset = 1; offset < LANES; offset <<= 1)
                    tile_sum += simd_shuffle_xor(tile_sum, offset);
                denominator = metal::fma(denominator, carry, tile_sum);
                maximum = next;
                // A tile that raises no row's maximum leaves the output as is.
                if (!simd_all(carry == 1.0f)) {
                    output_rows carries = load_rows(exchange, lane, carry);
                    ATTENTION_UNROLL
                    for (uint16_t i = 0; i < output0.get_capacity(); ++i)
                        if (output0.is_valid_element(i))
                            output0[i] *= *carries.map_iterator(output0.get_iterator(i));
                    if constexpr (PAIR) {
                        ATTENTION_UNROLL
                        for (uint16_t i = 0; i < output1.get_capacity(); ++i)
                            if (output1.is_valid_element(i))
                                output1[i] *= *carries.map_iterator(output1.get_iterator(i));
                    }
                } else if constexpr (KEEP_STAGED) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if constexpr (!KEEP_STAGED) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (historical)
                    history.template stage_value<THREADS>(staged, first, interval.hi, kv_head, thread_index,
                        seen_mask);
                else
                    prefill_stage<THREADS>(staged, values, first, interval.hi, kv_head, thread_index, seen_mask);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (computes) {
                product.run(p, v0, output0);
                if constexpr (PAIR)
                    product.run(p, v1, output1);
            }
        };

        // A WorkList walks its query tile's listed key tiles, every key masked per row.
        for (uint listed = tiles_lo; selection.words > 0 && listed < tiles_hi; ++listed) {
            const int2 entry = selection.lists[ulong(tile) * selection.capacity + listed];
            const ulong index = ulong(entry.x);
            const int first = entry.y;
            const prefill_interval interval = intervals[index];
            const bool historical = index < R;
            const prefill_rows rows{visible, fresh, R, index, historical, 0, 0, selection};
            step(first, interval, historical, false, rows);
        }

        uint tiles_before = 0;
        for (ulong index = 0; index <= R && selection.words == 0; ++index) {
            const prefill_interval interval = intervals[index];
            if (interval.hi <= interval.lo)
                continue;
            const uint span_tiles = uint(interval.hi - interval.lo + int(KEYS) - 1) / KEYS;
            const uint span_first = tiles_before;
            tiles_before += span_tiles;
            if (span_first + span_tiles <= tiles_lo || span_first >= tiles_hi)
                continue;
            const uint own_lo = metal::max(tiles_lo, span_first) - span_first;
            const uint own_hi = metal::min(tiles_hi, span_first + span_tiles) - span_first;
            const bool historical = index < R;
            const prefill_rows rows{visible, fresh, R, index, historical};
            for (uint own = own_lo; own < own_hi; ++own) {
                const int first = interval.lo + int(own * KEYS);
                const bool common = first >= interval.common_lo
                    && first + int(KEYS) <= interval.common_hi;
                step(first, interval, historical, common, rows);
            }
        }
        if (!computes)
            return;
        // A split tile stores (partial output, maximum, denominator) per
        // row and partition; an unsplit one its gated output.
        if (active > 1) {
            if (write_stats && lane % LANES == 0 && token < M) {
                const ulong slot_index = (ulong(partition) * M + token) * H + head;
                statistics[slot_index * 2] = maximum;
                statistics[slot_index * 2 + 1] = denominator;
            }
            ATTENTION_UNROLL
            for (uint16_t i = 0; i < output0.get_capacity(); ++i) {
                if (!output0.is_valid_element(i))
                    continue;
                const auto index = output0.get_multidimensional_index(i);
                const ulong row_token = first_token + index[1];
                if (row_token < M)
                    partials[((ulong(partition) * M + row_token) * H + head) * W + window_first + index[0]]
                        = output0[i];
            }
            if constexpr (PAIR) {
                ATTENTION_UNROLL
                for (uint16_t i = 0; i < output1.get_capacity(); ++i) {
                    if (!output1.is_valid_element(i))
                        continue;
                    const auto index = output1.get_multidimensional_index(i);
                    const ulong row_token = first_token + index[1];
                    if (row_token < M)
                        partials[((ulong(partition) * M + row_token) * H + head) * W + window_first + WINDOW + index[0]]
                            = output1[i];
                }
            }
            return;
        }
        output_rows inverse = load_rows(exchange, lane, 1.0f / divisor(sinks, head, maximum, denominator));
        ATTENTION_UNROLL
        for (uint16_t i = 0; i < output0.get_capacity(); ++i) {
            if (!output0.is_valid_element(i))
                continue;
            const auto index = output0.get_multidimensional_index(i);
            const ulong row_token = first_token + index[1];
            const uint column = window_first + index[0];
            if (row_token < M)
                result.put((row_token * H + head) * W + column, gate_output(query, gate, row_token, head, column,
                    output0[i] * *inverse.map_iterator(output0.get_iterator(i)), softplus));
        }
        if constexpr (PAIR) {
            ATTENTION_UNROLL
            for (uint16_t i = 0; i < output1.get_capacity(); ++i) {
                if (!output1.is_valid_element(i))
                    continue;
                const auto index = output1.get_multidimensional_index(i);
                const ulong row_token = first_token + index[1];
                const uint column = window_first + WINDOW + index[0];
                if (row_token < M)
                    result.put((row_token * H + head) * W + column, gate_output(query, gate, row_token, head, column,
                        output1[i] * *inverse.map_iterator(output1.get_iterator(i)), softplus));
            }
        }
    }

    static inline void windows(History history, device const Scalar *query, device const Scalar *gate,
        device const int *visible, device const int *fresh, element::Out<activation::Act> result,
        device const Operand *keys, device const Operand *values, device float *partials, device float *statistics,
        ulong M, ulong R, float scale, bool softplus, threadgroup Operand *staged,
        threadgroup const prefill_interval *intervals,
        threadgroup float *exchange, uint kv_head, uint partition, uint active, uint tiles_lo, uint tiles_hi,
        device const Operand *query_rows, uint head, ulong first_token, bool computes, uint owner,
        uint thread_index, uint lane, prefill_selection selection, uint tile, device const float *sinks) {
        if constexpr (WINDOWS == 1) {
            run_pass<false>(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M, R,
                scale, softplus, staged, intervals, exchange, kv_head, partition, active, tiles_lo, tiles_hi,
                query_rows, head, first_token, computes, owner, thread_index, lane, selection, tile, sinks, 0u, true);
        } else if constexpr (WINDOWS == 2) {
            run_pass<true>(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M, R,
                scale, softplus, staged, intervals, exchange, kv_head, partition, active, tiles_lo, tiles_hi,
                query_rows, head, first_token, computes, owner, thread_index, lane, selection, tile, sinks, 0u, true);
        } else {
            for (uint pass = 0; pass < WINDOWS; pass += 2) {
                if (pass + 1 < WINDOWS)
                    run_pass<true>(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M,
                        R, scale, softplus, staged, intervals, exchange, kv_head, partition, active, tiles_lo, tiles_hi,
                        query_rows, head, first_token, computes, owner, thread_index, lane, selection, tile, sinks,
                        pass * WINDOW, pass == 0);
                else
                    run_pass<false>(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M,
                        R, scale, softplus, staged, intervals, exchange, kv_head, partition, active, tiles_lo, tiles_hi,
                        query_rows, head, first_token, computes, owner, thread_index, lane, selection, tile, sinks,
                        pass * WINDOW, pass == 0);
            }
        }
    }
};

// The direct form (DIRECT): every simdgroup owns 16 rows (16 tokens of one
// query head) and nothing is staged. Per key tile a simdgroup forms S = Q K^T with the
// queries in registers and K a device tensor over the history rows (or the
// fresh rows' scratch), runs the online softmax on the cooperative scores,
// and accumulates P V with the probabilities as the product's cooperative
// left input and V a device tensor. The threadgroup shares only its run
// schedule, written once before the simdgroups start; they take no barrier
// after it and run independently.
//
// A tile's operand rows start at `start` <= first (`History::direct`); keys
// before `first`, past the tile and outside a row's interval are masked, and
// their values enter the product under a zero probability.
//
// The form relies on the cooperative layouts of one simdgroup: element i of
// the score destination and of the product's left input are the same (row,
// key), and a lane holds the same rows of the scores and of the output.
template <uint QT, class History>
struct prefill_direct {
    typedef typename History::Operand Operand;
    static constant constexpr uint ROWS = 16;
    // Keys per operation: the entry's key tiles (PREFILL_KEYS, the unit of
    // its partitions) run in 16-key steps, the fastest product shape.
    static constant constexpr uint KEYS = 16;
    static constant constexpr uint TILE = PREFILL_KEYS;
    static constant constexpr uint W = ATTENTION_W;
    static constant constexpr uint WINDOW = W < PREFILL_WINDOW ? W : PREFILL_WINDOW;
    typedef metal::extents<int32_t, W, ROWS> q_extents;
    typedef metal::extents<int32_t, W, KEYS> k_extents;
    typedef metal::extents<int32_t, WINDOW, KEYS> v_extents;
    typedef metal::extents<int32_t, KEYS, ROWS> s_extents;
    typedef metal::tensor<device Operand, q_extents, metal::tensor_inline> q_tensor;
    typedef metal::tensor<device Operand, k_extents, metal::tensor_inline> k_tensor;
    typedef metal::tensor<device Operand, v_extents, metal::tensor_inline> v_tensor;
    typedef metal::tensor<device Operand, s_extents, metal::tensor_inline> p_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, KEYS, W, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> score_op;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(ROWS, WINDOW, KEYS, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> output_op;
    // The cooperative layout of a 16-row simdgroup: a lane holds two rows,
    // element i in row slot (i / 4) % 2, of the scores (ELEMENTS a lane) and
    // of the output alike; a row is shared by the four lanes that differ in
    // lane bits 0 and 3. Every loop over a lane's elements takes these
    // constant counts: under the tensors' own `get_capacity()` the loops do
    // not unroll, which measured 20% of the launch.
    static constant constexpr uint SLOTS = 2;
    static constant constexpr uint QUERIES = ROWS * W / 32;
    static constant constexpr uint ELEMENTS = ROWS * KEYS / 32;
    static constant constexpr uint OUTPUTS = ROWS * WINDOW / 32;
    static constant constexpr float LAZY = 2.0f;
    static constexpr uint slot(uint i) { return (i >> 2) & 1u; }
    static inline float row_maximum(float value) {
        value = metal::max(value, simd_shuffle_xor(value, ushort(1)));
        return metal::max(value, simd_shuffle_xor(value, ushort(8)));
    }
    static inline float row_sum(float value) {
        value += simd_shuffle_xor(value, ushort(1));
        return value + simd_shuffle_xor(value, ushort(8));
    }

    // The threadgroup's schedule in threadgroup memory, after its intervals:
    // runs[0] holds (run count, active partitions), then the runs of its
    // partition's tiles [tiles_lo, tiles_hi) in span order. Per span, the
    // steps that lie in every row's interval and read their own operand
    // rows form one unmasked run; the steps before and after it are masked
    // runs. One thread writes it.
    static inline void schedule(History history, threadgroup const prefill_interval *intervals,
        threadgroup prefill_run *runs, ulong M, ulong R, uint kv_head, uint active, uint tiles_lo, uint tiles_hi) {
        uint count = 0;
        uint tiles_before = 0;
        for (uint index = 0; index <= uint(R); ++index) {
            const prefill_interval interval = intervals[index];
            if (interval.hi <= interval.lo)
                continue;
            const uint span_tiles = uint(interval.hi - interval.lo + int(TILE) - 1) / TILE;
            const uint span_first = tiles_before;
            tiles_before += span_tiles;
            if (span_first + span_tiles <= tiles_lo || span_first >= tiles_hi)
                continue;
            const int span_lo = interval.lo + int((metal::max(tiles_lo, span_first) - span_first) * TILE);
            const int span_hi = metal::min(interval.hi,
                interval.lo + int((metal::min(tiles_hi, span_first + span_tiles) - span_first) * TILE));
            // The keys every row sees lie in one slab (inside every row's
            // span); its whole steps from the first step boundary on are the
            // unmasked run.
            const int whole_lo = metal::min(span_hi,
                span_lo + (metal::max(interval.common_lo, span_lo) - span_lo + int(KEYS) - 1) / int(KEYS) * int(KEYS));
            int whole_hi = whole_lo;
            if (whole_lo < span_hi) {
                const int limit = index < uint(R) ? history.direct(whole_lo, kv_head).limit() : int(M) + int(KEYS);
                const int reach = metal::min(metal::min(interval.common_hi, span_hi), limit);
                whole_hi += metal::max(0, reach - whole_lo) / int(KEYS) * int(KEYS);
            }
            if (whole_lo > span_lo)
                runs[++count] = prefill_run{span_lo, whole_lo, index, 1u};
            if (whole_hi > whole_lo)
                runs[++count] = prefill_run{whole_lo, whole_hi, index, 0u};
            if (span_hi > whole_hi)
                runs[++count] = prefill_run{whole_hi, span_hi, index, 1u};
        }
        runs[0] = prefill_run{int(count), int(active), 0u, 0u};
    }

    static inline void windows(History history, device const Scalar *query, device const Scalar *gate,
        device const int *visible, device const int *fresh, element::Out<activation::Act> result,
        device const Operand *keys, device const Operand *values, device float *partials, device float *statistics,
        ulong M, ulong R, float scale, bool softplus, threadgroup const prefill_interval *intervals,
        threadgroup const prefill_run *runs, uint kv_head, uint partition, device const Operand *query_rows,
        uint head, ulong first_token, uint tiles_lo, uint tiles_hi, uint lane, prefill_selection selection, uint tile,
        device const float *sinks) {
        constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
        constexpr uint KV = SEISMIC_DIM_KV;
        score_op score;
        output_op product;
        auto q = score.template get_left_input_cooperative_tensor<Operand, Operand, float>();
        ATTENTION_UNROLL
        for (uint16_t i = 0; i < QUERIES; ++i) {
            const auto index = q.get_multidimensional_index(i);
            q[i] = query_rows[ulong(index[1]) * H * W + index[0]];
        }
        auto scores = score.template get_destination_cooperative_tensor<q_tensor, k_tensor, float>();
        auto p = product.template get_left_input_cooperative_tensor<Operand, Operand, float>();
        auto output = product.template get_destination_cooperative_tensor<p_tensor, v_tensor, float>();
        const uint rows_total = uint(M);
        for (uint window = 0; window < W / WINDOW; ++window) {
            const uint window_first = window * WINDOW;
            ATTENTION_UNROLL
            for (uint16_t i = 0; i < OUTPUTS; ++i)
                output[i] = 0.0f;
            float maximum[SLOTS];
            float denominator[SLOTS];
            ATTENTION_UNROLL
            for (uint h = 0; h < SLOTS; ++h) {
                maximum[h] = -INFINITY;
                denominator[h] = 0.0f;
            }
            // One 16-key step over the operand rows at `key_rows` and
            // `value_rows`, whose scores `x` are scaled and masked. Valid
            // value rows within `[0, KEYS)` lie in `[valid_lo, valid_hi)`:
            // full tiles run `product.run(p, v, output)` directly over device
            // memory; partial boundary tiles accumulate only `[valid_lo,
            // valid_hi)` so unwritten or recycled KV slab tails past `hi`
            // (or before `lo`) can never inject `0.0 * NaN/Inf = NaN`.
            const auto absorb = [&](thread float (&x)[ELEMENTS], device const Operand *value_rows,
                int valid_lo, int valid_hi, uint seen_mask) {
                float tile_maximum[SLOTS];
                ATTENTION_UNROLL
                for (uint h = 0; h < SLOTS; ++h)
                    tile_maximum[h] = -INFINITY;
                ATTENTION_UNROLL
                for (uint16_t i = 0; i < ELEMENTS; ++i)
                    tile_maximum[slot(i)] = metal::max(tile_maximum[slot(i)], x[i]);
                // A row's reference maximum moves only when a tile exceeds
                // it by more than LAZY (so probabilities stay below 2^LAZY
                // and most tiles rescale nothing).
                float carry[SLOTS];
                bool rescale = false;
                ATTENTION_UNROLL
                for (uint h = 0; h < SLOTS; ++h) {
                    const float peak = row_maximum(tile_maximum[h]);
                    carry[h] = 1.0f;
                    if (peak > maximum[h] + LAZY) {
                        carry[h] = metal::fast::exp2(maximum[h] - peak);
                        maximum[h] = peak;
                        rescale = true;
                    }
                }
                // Probabilities enter the PV product as operands; each lane
                // sums its own in F32 (the row's lanes carry equal factors,
                // so their sums combine at the end).
                float tile_sum[SLOTS];
                ATTENTION_UNROLL
                for (uint h = 0; h < SLOTS; ++h)
                    tile_sum[h] = 0.0f;
                ATTENTION_UNROLL
                for (uint16_t i = 0; i < ELEMENTS; ++i) {
                    const float next = maximum[slot(i)];
                    const float probability = x[i] > -INFINITY ? metal::fast::exp2(x[i] - next) : 0.0f;
                    p[i] = Operand(probability);
                    tile_sum[slot(i)] += probability;
                }
                ATTENTION_UNROLL
                for (uint h = 0; h < SLOTS; ++h)
                    denominator[h] = metal::fma(denominator[h], carry[h], tile_sum[h]);
                if (rescale) {
                    ATTENTION_UNROLL
                    for (uint16_t i = 0; i < OUTPUTS; ++i)
                        output[i] *= carry[slot(i)];
                }
                if (valid_lo == 0 && valid_hi == int(KEYS) && seen_mask == 0xffffu) {
                    v_tensor v(const_cast<device Operand *>(value_rows) + window_first, v_extents(),
                        metal::array<int32_t, 2>{1, int32_t(KV * W)});
                    product.run(p, v, output);
                } else if (seen_mask != 0u) {
                    const ushort masks[4] = {0, 1, 8, 9};
                    ATTENTION_UNROLL
                    for (uint g = 0; g < 4; ++g) {
                        const ushort mask = masks[g];
                        ATTENTION_UNROLL
                        for (uint16_t c = 0; c < 4; ++c) {
                            const int k0 = int(simd_shuffle_xor(
                                uint(scores.get_multidimensional_index(c)[0]), mask));
                            const float p0 = simd_shuffle_xor(float(p[c]), mask);
                            const int k1 = int(simd_shuffle_xor(
                                uint(scores.get_multidimensional_index(uint16_t(4 + c))[0]), mask));
                            const float p1 = simd_shuffle_xor(float(p[uint16_t(4 + c)]), mask);
                            const bool v0 = k0 >= valid_lo && k0 < valid_hi && ((seen_mask >> uint(k0)) & 1u) != 0u;
                            const bool v1 = k1 >= valid_lo && k1 < valid_hi && ((seen_mask >> uint(k1)) & 1u) != 0u;
                            if (v0 || v1) {
                                device const Operand *v_row0 =
                                    value_rows + ulong(v0 ? k0 : valid_lo) * KV * W + window_first;
                                device const Operand *v_row1 =
                                    value_rows + ulong(v1 ? k1 : valid_lo) * KV * W + window_first;
                                ATTENTION_UNROLL
                                for (uint16_t i = 0; i < OUTPUTS; ++i) {
                                    const uint col = uint(output.get_multidimensional_index(i)[0]);
                                    if (slot(i) == 0u) {
                                        if (v0)
                                            output[i] = metal::fma(p0, float(v_row0[col]), float(output[i]));
                                    } else {
                                        if (v1)
                                            output[i] = metal::fma(p1, float(v_row1[col]), float(output[i]));
                                    }
                                }
                            }
                        }
                    }
                }
            };

            // A WorkList (B > 0) walks its query tile's listed key tiles, every
            // key masked per row against both its span bounds and the selection
            // bitmap, clamped to the current decoded-history round's interval.
            for (uint listed = tiles_lo; selection.words > 0 && listed < tiles_hi; ++listed) {
                const int2 entry = selection.lists[ulong(tile) * selection.capacity + listed];
                const ulong span = ulong(entry.x);
                const int tile_first = entry.y;
                const prefill_interval interval = intervals[span];
                const int lo = metal::max(tile_first, interval.lo);
                const int hi = metal::min(tile_first + int(TILE), interval.hi);
                if (lo >= hi)
                    continue;
                const bool historical = span < R;
                const prefill_rows rows{visible, fresh, R, span, historical, 0, 0, selection};
                const auto rows_at = [&](int at) {
                    return historical ? history.direct(at, kv_head)
                        : direct_rows<Operand>{keys + kv_head * W, values + kv_head * W, 0, int(M) + int(KEYS)};
                };
                for (int first = lo; first < hi;) {
                    const direct_rows<Operand> operands = rows_at(first);
                    const int start = operands.start(first, KEYS);
                    const int next = metal::min(metal::min(first + int(KEYS), operands.limit()), hi);
                    k_tensor k(const_cast<device Operand *>(operands.keys + operands.offset(start)), k_extents(),
                        metal::array<int32_t, 2>{1, int32_t(KV * W)});
                    score.run(q, k, scores);
                    float x[ELEMENTS];
                    uint seen_local = 0u;
                    ATTENTION_UNROLL
                    for (uint16_t i = 0; i < ELEMENTS; ++i) {
                        const auto at = scores.get_multidimensional_index(i);
                        const uint token = uint(first_token) + uint(at[1]);
                        const int2 bounds = token < rows_total ? rows.at(token) : int2(0);
                        const int rlo = metal::max(first, bounds.x);
                        const int rhi = metal::min(next, bounds.y);
                        const int t = start + int(at[0]);
                        const bool active_key = t >= rlo && t < rhi && rows.reads(token, t);
                        x[i] = active_key ? scores[i] * scale : -INFINITY;
                        if (active_key)
                            seen_local |= 1u << uint(at[0]);
                    }
                    absorb(x, operands.values + operands.offset(start), first - start, next - start,
                        simd_or(seen_local));
                    first = next;
                }
            }

            // The threadgroup's runs (`schedule`), so the loop over a run's
            // steps keeps nothing of the span walk in registers.
            const uint count = selection.words == 0 ? uint(runs[0].first) : 0u;
            for (uint entry = 1; entry <= count; ++entry) {
                const prefill_run run = runs[entry];
                const bool historical = run.span < uint(R);
                // The operand rows that hold key `at`: its history slab, or
                // the fresh rows' scratch, which ends in KEYS rows of zeros.
                const auto rows_at = [&](int at) {
                    return historical ? history.direct(at, kv_head)
                        : direct_rows<Operand>{keys + kv_head * W, values + kv_head * W, 0, int(M) + int(KEYS)};
                };
                if (run.masked != 0) {
                    const prefill_interval interval = intervals[run.span];
                    const prefill_rows rows{visible, fresh, R, run.span, historical};
                    // A step takes the keys from `first` to the end of its
                    // tile, of their operand rows or of the run, whichever
                    // is first.
                    for (int first = run.first; first < run.end;) {
                        const direct_rows<Operand> operands = rows_at(first);
                        const int start = operands.start(first, KEYS);
                        const int next = metal::min(metal::min(first + int(KEYS), operands.limit()), run.end);
                        k_tensor k(const_cast<device Operand *>(operands.keys + operands.offset(start)), k_extents(),
                            metal::array<int32_t, 2>{1, int32_t(KV * W)});
                        score.run(q, k, scores);
                        const bool common = first >= interval.common_lo && next <= interval.common_hi;
                        float x[ELEMENTS];
                        uint seen_local = 0u;
                        ATTENTION_UNROLL
                        for (uint16_t i = 0; i < ELEMENTS; ++i) {
                            const auto at = scores.get_multidimensional_index(i);
                            const uint token = uint(first_token) + uint(at[1]);
                            int lo = first, hi = next;
                            if (!common) {
                                const int2 bounds = token < rows_total ? rows.at(token) : int2(0);
                                lo = metal::max(lo, bounds.x);
                                hi = metal::min(hi, bounds.y);
                            }
                            const int t = start + int(at[0]);
                            const bool active_key = t >= lo && t < hi;
                            x[i] = active_key ? scores[i] * scale : -INFINITY;
                            if (active_key)
                                seen_local |= 1u << uint(at[0]);
                        }
                        absorb(x, operands.values + operands.offset(start), first - start, next - start,
                            simd_or(seen_local));
                        first = next;
                    }
                    continue;
                }
                const direct_rows<Operand> operands = rows_at(run.first);
                device const Operand *key_rows = operands.keys + operands.offset(run.first);
                device const Operand *value_rows = operands.values + operands.offset(run.first);
                for (uint steps = uint(run.end - run.first) / KEYS; steps > 0; --steps) {
                    k_tensor k(const_cast<device Operand *>(key_rows), k_extents(),
                        metal::array<int32_t, 2>{1, int32_t(KV * W)});
                    score.run(q, k, scores);
                    float x[ELEMENTS];
                    ATTENTION_UNROLL
                    for (uint16_t i = 0; i < ELEMENTS; ++i)
                        x[i] = scores[i] * scale;
                    absorb(x, value_rows, 0, int(KEYS), 0xffffu);
                    key_rows += KEYS * KV * W;
                    value_rows += KEYS * KV * W;
                }
            }
            ATTENTION_UNROLL
            for (uint h = 0; h < SLOTS; ++h)
                denominator[h] = row_sum(denominator[h]);
            // A split tile stores (partial output, maximum, denominator) per
            // row and partition; an unsplit one its gated output.
            if (runs[0].end > 1) {
                // Exactly one of the four lanes sharing each row (lane bits 0
                // and 3 both clear) writes its statistics on window 0.
                if ((lane & 9u) == 0u && window == 0u) {
                    ATTENTION_UNROLL
                    for (uint h = 0; h < SLOTS; ++h) {
                        const ulong token = first_token + scores.get_multidimensional_index(uint16_t(4 * h))[1];
                        if (token < M) {
                            const ulong slot_index = (ulong(partition) * M + token) * H + head;
                            statistics[slot_index * 2] = maximum[h];
                            statistics[slot_index * 2 + 1] = denominator[h];
                        }
                    }
                }
                ATTENTION_UNROLL
                for (uint16_t i = 0; i < OUTPUTS; ++i) {
                    const auto index = output.get_multidimensional_index(i);
                    const ulong row_token = first_token + index[1];
                    if (row_token < M)
                        partials[((ulong(partition) * M + row_token) * H + head) * W + window_first + index[0]]
                            = output[i];
                }
                continue;
            }
            ATTENTION_UNROLL
            for (uint16_t i = 0; i < OUTPUTS; ++i) {
                const auto index = output.get_multidimensional_index(i);
                const ulong row_token = first_token + index[1];
                const uint column = window_first + index[0];
                const float inverse = 1.0f / divisor(sinks, head, maximum[slot(i)], denominator[slot(i)]);
                if (row_token < M)
                    result.put((row_token * H + head) * W + column, gate_output(query, gate, row_token, head, column,
                        output[i] * inverse, softplus));
            }
        }
    }
};

// The L2 kernel's exchange memory: the tensor form's slot per computing
// simdgroup (every element type is two bytes), when the non-direct tensor
// form fits within the 32 KiB threadgroup budget beside dynamic staged +
// intervals.
#define PREFILL_EXCHANGE(name, QT) \
    threadgroup float name[(PREFILL_DIRECT == 0 && PREFILL_COISSUE == 0 && attention::prefill_tensors_fit(QT)) ? (QT) * PREFILL_HEADS / 16 * (attention::prefill_tensors_keep_staged(QT) ? 16 * PREFILL_KEYS : 16 * PREFILL_KEYS / 2 + 16) : 1]
#else
#define PREFILL_EXCHANGE(name, QT) threadgroup float *name = nullptr
#endif

// The output windows of one simdgroup's rows over its partition's key tiles
// (L2's loop) on the fragment form. Every simdgroup owns rows, but the
// arithmetic stays guarded by `computes`: the guarded form measured 1.5x
// faster on Apple GPU family 10 (the staging and the fragment arithmetic are
// scheduled apart).
template <uint QT, class History>
inline void prefill_windows(History history, device const Scalar *query, device const Scalar *gate,
    device const int *visible, device const int *fresh, element::Out<activation::Act> result,
    device const typename History::Operand *keys, device const typename History::Operand *values,
    device float *partials, device float *statistics, ulong M, ulong R, float scale, bool softplus,
    threadgroup typename History::Operand *staged, threadgroup const prefill_interval *intervals,
    uint kv_head, uint partition, uint active, uint tiles_lo, uint tiles_hi,
    device const typename History::Operand *query_rows, uint head, ulong first_token, bool computes,
    uint thread_index, thread prefill_fragments<QT, History> &state, prefill_selection selection, uint tile,
    device const float *sinks) {
    typedef prefill_fragments<QT, History> Form;
    constexpr uint W = ATTENTION_W;
    constexpr uint KEYS = PREFILL_KEYS;
    constexpr uint THREADS = QT * PREFILL_HEADS * (PREFILL_DIRECT != 0 ? 2 : 4);
    constexpr uint WINDOW = W < PREFILL_WINDOW ? W : PREFILL_WINDOW;
    for (uint window = 0; window < W / WINDOW; ++window) {
        const uint window_first = window * WINDOW;
        if (computes)
            Form::reset(state);

        // A WorkList walks its query tile's listed key tiles, every key
        // masked per row.
        const uint lane_in_simd = thread_index & 31;
        for (uint listed = tiles_lo; selection.words > 0 && listed < tiles_hi; ++listed) {
            const int2 entry = selection.lists[ulong(tile) * selection.capacity + listed];
            const ulong index = ulong(entry.x);
            const prefill_interval interval = intervals[index];
            const int first = metal::max(entry.y, interval.lo);
            const int hi = metal::min(entry.y + int(KEYS), interval.hi);
            if (first >= hi)
                continue;
            const bool historical = index < R;
            const prefill_rows rows{visible, fresh, R, index, historical, 0, 0, selection};
            const uint seen_mask = prefill_tile_seen<KEYS>(rows, ulong(tile) * QT, M, QT, first, hi, lane_in_simd);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (historical)
                history.template stage_key<THREADS>(staged, first, hi, kv_head, thread_index, seen_mask);
            else
                prefill_stage<THREADS>(staged, keys, first, hi, kv_head, thread_index, seen_mask);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (computes)
                Form::scores(query_rows, staged, Form::PITCH, first, false, rows, first_token, M, scale, state);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (historical)
                history.template stage_value<THREADS>(staged, first, hi, kv_head, thread_index, seen_mask);
            else
                prefill_stage<THREADS>(staged, values, first, hi, kv_head, thread_index, seen_mask);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (computes)
                Form::accumulate(staged, Form::PITCH, window_first, state);
        }

        uint tiles_before = 0;
        for (ulong index = 0; index <= R && selection.words == 0; ++index) {
            const prefill_interval interval = intervals[index];
            if (interval.hi <= interval.lo)
                continue;
            const uint span_tiles = uint(interval.hi - interval.lo + int(KEYS) - 1) / KEYS;
            const uint span_first = tiles_before;
            tiles_before += span_tiles;
            if (span_first + span_tiles <= tiles_lo || span_first >= tiles_hi)
                continue;
            const uint own_lo = metal::max(tiles_lo, span_first) - span_first;
            const uint own_hi = metal::min(tiles_hi, span_first + span_tiles) - span_first;
            const bool historical = index < R;
            const prefill_rows rows{visible, fresh, R, index, historical};
            for (uint own = own_lo; own < own_hi; ++own) {
                const int first = interval.lo + int(own * KEYS);
                const bool common = first >= interval.common_lo
                    && first + int(KEYS) <= interval.common_hi;
                const uint seen_mask = common
                    ? 0xffffffffu
                    : prefill_tile_seen<KEYS>(rows, ulong(tile) * QT, M, QT, first, interval.hi, lane_in_simd);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (historical)
                    history.template stage_key<THREADS>(staged, first, interval.hi, kv_head, thread_index, seen_mask);
                else
                    prefill_stage<THREADS>(staged, keys, first, interval.hi, kv_head, thread_index, seen_mask);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (computes)
                    Form::scores(query_rows, staged, Form::PITCH, first, common, rows, first_token, M, scale, state);

                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (historical)
                    history.template stage_value<THREADS>(staged, first, interval.hi, kv_head, thread_index, seen_mask);
                else
                    prefill_stage<THREADS>(staged, values, first, interval.hi, kv_head, thread_index, seen_mask);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (computes)
                    Form::accumulate(staged, Form::PITCH, window_first, state);
            }
        }

        // Reuse `staged` to stage each simdgroup's output fragments through
        // `simdgroup_store` with zero extra threadgroup bytes. Invalid rows
        // and non-computing simdgroups keep running the barriers.
        constexpr uint STAGE_BYTES = KEYS * Form::PITCH * sizeof(typename History::Operand);
        constexpr uint STAGE_TILES = STAGE_BYTES / (64 * sizeof(float));
        constexpr uint PHYSICAL_SIMDS = THREADS / 32;
        constexpr bool PARALLEL_STAGE = STAGE_TILES >= PHYSICAL_SIMDS;
        constexpr uint CHUNK_WB = PARALLEL_STAGE
            ? ((STAGE_TILES / PHYSICAL_SIMDS) < Form::WB ? (STAGE_TILES / PHYSICAL_SIMDS) : Form::WB)
            : 1u;
        static_assert(STAGE_TILES >= 1 && CHUNK_WB >= 1, "staged tile holds at least one 8x8 output fragment");
        const uint physical_simd = thread_index / 32;
        const uint lane = thread_index & 31;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (PARALLEL_STAGE) {
            if (computes) {
                threadgroup float *stage = reinterpret_cast<threadgroup float *>(staged)
                    + physical_simd * (CHUNK_WB * 64);
                Form::template store<CHUNK_WB>(query, gate, result, partials, statistics, first_token, M, head,
                    partition, active, window_first, softplus, sinks, stage, lane, state);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            constexpr uint WAVES = (PHYSICAL_SIMDS + STAGE_TILES - 1) / STAGE_TILES;
            for (uint wave = 0; wave < WAVES; ++wave) {
                if (computes && physical_simd / STAGE_TILES == wave) {
                    threadgroup float *stage = reinterpret_cast<threadgroup float *>(staged)
                        + (physical_simd % STAGE_TILES) * (CHUNK_WB * 64);
                    Form::template store<CHUNK_WB>(query, gate, result, partials, statistics, first_token, M, head,
                        partition, active, window_first, softplus, sinks, stage, lane, state);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// The rows a simdgroup owns in a form of ROWS rows per simdgroup: simdgroup
// s owns rows tile * QT + (s % SPAN) * ROWS .. of query head kv * G + group *
// PREFILL_HEADS + s / SPAN (SPAN = QT / ROWS) when that head is in the group;
// the others only stage.
template <uint QT, uint ROWS>
struct prefill_owner {
    bool computes;
    uint owner;
    uint head;
    ulong first_token;
    prefill_owner(uint tile, uint kv_head, uint head_group, uint simd) {
        constexpr uint SPAN = QT / ROWS;
        const uint first_head = head_group * PREFILL_HEADS;
        computes = simd < QT * PREFILL_HEADS / ROWS && first_head + simd / SPAN < ATTENTION_QUERY_GROUP;
        owner = computes ? simd : 0;
        head = kv_head * ATTENTION_QUERY_GROUP + first_head + owner / SPAN;
        first_token = ulong(tile) * QT + (owner % SPAN) * ROWS;
    }
};

// L2's arguments shared by both forms' entries.
#define PREFILL_OWNED_PARAMETERS                                                                          \
    History history, device const Scalar *query, device const Scalar *gate, device const int *visible,     \
    device const int *fresh, element::Out<activation::Act> result,                                         \
    device const typename History::Operand *queries,                                                       \
    device const typename History::Operand *keys, device const typename History::Operand *values,          \
    device float *partials, device float *statistics, ulong M, ulong R, float scale, bool softplus,        \
    threadgroup typename History::Operand *staged, threadgroup const prefill_interval *intervals,          \
    threadgroup float *exchange, uint tile, uint kv_head, uint head_group, uint partition, uint active,    \
    uint tiles_lo, uint tiles_hi, uint thread_index, uint simd, uint lane, prefill_selection selection,      \
    device const float *sinks
#define PREFILL_OWNED_ARGUMENTS                                                                           \
    history, query, gate, visible, fresh, result, queries, keys, values, partials, statistics, M, R, scale, \
    softplus, staged, intervals, exchange, tile, kv_head, head_group, partition, stored, tiles_lo,         \
    tiles_hi, thread_index, simd, lane, selection, sinks

template <uint QT, class History>
inline void prefill_owned_fragments(PREFILL_OWNED_PARAMETERS) {
    typedef prefill_fragments<QT, History> Form;
    const prefill_owner<QT, Form::ROWS> own(tile, kv_head, head_group, simd);
    Form state;
    Form::place(state, lane);
    prefill_windows<QT, History>(history, query, gate, visible, fresh, result, keys, values, partials,
        statistics, M, R, scale, softplus, staged, intervals, kv_head, partition, active, tiles_lo, tiles_hi,
        queries + (own.first_token * SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP + own.head) * ATTENTION_W, own.head,
        own.first_token, own.computes, thread_index, state, selection, tile, sinks);
}

#if SEISMIC_HAS_TENSOR_OPS
template <uint QT, class History>
inline void prefill_owned_tensors(PREFILL_OWNED_PARAMETERS) {
    typedef prefill_tensors<QT, History> Form;
    const prefill_owner<QT, Form::ROWS> own(tile, kv_head, head_group, simd);
    Form::windows(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M, R, scale,
        softplus, staged, intervals, exchange + own.owner * Form::EXCHANGE, kv_head, partition, active, tiles_lo,
        tiles_hi, queries + (own.first_token * SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP + own.head) * ATTENTION_W, own.head,
        own.first_token, own.computes, own.owner, thread_index, lane, selection, tile, sinks);
}

// The direct form's simdgroups past the owners have nothing to do.
template <uint QT, class History>
inline void prefill_owned_direct(PREFILL_OWNED_PARAMETERS) {
    typedef prefill_direct<QT, History> Form;
    const prefill_owner<QT, Form::ROWS> own(tile, kv_head, head_group, simd);
    if (!own.computes)
        return;
    Form::windows(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M, R, scale,
        softplus, intervals, reinterpret_cast<threadgroup const prefill_run *>(intervals + R + 1), kv_head,
        partition, queries + (own.first_token * SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP + own.head) * ATTENTION_W, own.head,
        own.first_token, tiles_lo, tiles_hi, lane, selection, tile, sinks);
}
#endif

// A threadgroup's schedule in KEYS-key steps, in threadgroup memory after its
// intervals: runs[0] holds (run count, active partitions), then the runs of
// its partition's tiles [tiles_lo, tiles_hi) in span order. Per span, the
// steps that lie in every row's interval and read their own operand rows form
// one unmasked run; the keys before and after it are masked runs. One thread
// writes it.
template <uint KEYS, class History>
inline void prefill_schedule(History history, threadgroup const prefill_interval *intervals,
    threadgroup prefill_run *runs, ulong M, ulong R, uint kv_head, uint active, uint tiles_lo, uint tiles_hi) {
    constexpr uint TILE = PREFILL_KEYS;
    uint count = 0;
    uint tiles_before = 0;
    for (uint index = 0; index <= uint(R); ++index) {
        const prefill_interval interval = intervals[index];
        if (interval.hi <= interval.lo)
            continue;
        const uint span_tiles = uint(interval.hi - interval.lo + int(TILE) - 1) / TILE;
        const uint span_first = tiles_before;
        tiles_before += span_tiles;
        if (span_first + span_tiles <= tiles_lo || span_first >= tiles_hi)
            continue;
        const int span_lo = interval.lo + int((metal::max(tiles_lo, span_first) - span_first) * TILE);
        const int span_hi = metal::min(interval.hi,
            interval.lo + int((metal::min(tiles_hi, span_first + span_tiles) - span_first) * TILE));
        const int whole_lo = metal::min(span_hi,
            span_lo + (metal::max(interval.common_lo, span_lo) - span_lo + int(KEYS) - 1) / int(KEYS) * int(KEYS));
        int whole_hi = whole_lo;
        if (whole_lo < span_hi) {
            const int limit = index < uint(R) ? history.direct(whole_lo, kv_head).limit() : int(M) + int(KEYS);
            const int reach = metal::min(metal::min(interval.common_hi, span_hi), limit);
            whole_hi += metal::max(0, reach - whole_lo) / int(KEYS) * int(KEYS);
        }
        if (whole_lo > span_lo)
            runs[++count] = prefill_run{span_lo, whole_lo, index, 1u};
        if (whole_hi > whole_lo)
            runs[++count] = prefill_run{whole_lo, whole_hi, index, 0u};
        if (span_hi > whole_hi)
            runs[++count] = prefill_run{whole_hi, span_hi, index, 1u};
    }
    runs[0] = prefill_run{int(count), int(active), 0u, 0u};
}

// The COISSUE form of L2 on simdgroup matrices: the two products of a step
// run in two simdgroups that issue on different pipes of the GPU's
// schedulers. A threadgroup holds PAIRS pairs, each owning 8 rows of one
// query head (`prefill_owner`): simdgroup p < PAIRS is pair p's score role,
// simdgroup PAIRS + p its product role, and both walk the threadgroup's run
// schedule in KEYS-key steps over operand rows read from device memory (the
// decoded history, or the fresh rows' scratch).
//
// The score role holds Q^T in fragments, forms S^T = K Q^T on the matrix
// pipe, runs the online softmax per query row, and stores the step's F16
// probabilities key-major into a slot of the pair's ring. A row's softmax
// reference is an integer HEADROOM above the largest score seen when it was
// set and moves only when a step exceeds it, so probabilities stay at most 1
// and a rescale is an exact power of two.
//
// The product role forms P V as scalar F16 products: a lane owns 8 output
// columns and every KG-th key of the step, loads its key's 8 probabilities
// from the slot and its 8 value columns from device memory as 16 bytes each,
// and accumulates the 64 products in F16 registers over the step (so a
// column's products round in F16 over at most KEYS / KG keys, where the
// other forms accumulate in F32). After each step the lanes of a column
// group exchange their half sums, and each lane adds the rows it owns into
// F32 partials in threadgroup memory.
//
// The roles take no threadgroup barrier in their loops: the score role
// publishes the steps it has filled and the product role the steps it has
// consumed in two counters of the pair, and each waits on the other's. A
// role waits only on a partner that has work it can do (the score role when
// the ring is full, the product role when it is empty), so the pair advances
// whenever the device runs both simdgroups. A wait is still bounded (WAIT
// polls), so that a device which does not run them together cannot be held:
// a wait that expires marks the pair failed, both roles stop, and after the
// roles the pair's score simdgroup forms the pair's rows alone with the
// fragment form's arithmetic (`recompute`), which stores everything the pair
// stores, so a failed pair's result is the fragment form's.
//
// A 512-column head is two windows of 256 columns, and 8 of its rows take a
// pair per window (pairs 2 r and 2 r + 1 of rows r): a pair's score role
// forms K Q^T over its window's columns alone, and its product role P V for
// its window's output columns. The two score roles of the rows add their
// partial scores: each stores a step's in its pair's `partial` slot of the
// step's parity, publishes it (`scored`) and waits for the other's, and both
// add the two (one F32 addition, the same in either order), so they hold the
// same scores and run the same softmax. A score is then the sum of two F32 sums of 256
// products, and a head's work is two 256-column heads'. A role reads the
// other's slot of a step before it publishes the next step, and the other
// writes that slot again only after it has read that next one. The two pairs
// of a row group fail together: a pair whose wait expires stops the other's
// score role, and after the roles either's failure has both recompute, each
// its window's output from the whole head's scores.
template <uint QT, class History, uint WIDTH = ATTENTION_W>
struct prefill_coissue {
    static_assert(History::AFFINE, "the form's operands are F16 (decoded affine history)");
    static constant constexpr uint ROWS = 8;
    // The head width as a parameter, so that the form's layout is checked
    // where an entry takes it (128-, 256- and 512-column heads) and not where
    // a kernel of another width merely includes it.
    static constant constexpr uint W = WIDTH;
    // The head's windows, and a window's columns.
    static constant constexpr uint WINDOWS = W > PREFILL_WINDOW ? W / PREFILL_WINDOW : 1;
    static constant constexpr uint C = W / WINDOWS;
    static constant constexpr uint KEYS = PREFILL_COISSUE_KEYS;
    static constant constexpr uint KB = KEYS / 8;
    static constant constexpr uint DB = C / 8;
    static constant constexpr uint PAIRS = QT * PREFILL_HEADS / ROWS * WINDOWS;
    // A product lane (kg, cg) owns columns [8 cg, 8 cg + 8) of its window and
    // the keys KG i + kg of a step; with two key groups it stores rows 4 kg ..
    // 4 kg + 3.
    static constant constexpr uint CG = C / 8;
    static constant constexpr uint KG = 32 / CG;
    static constant constexpr uint LANE_KEYS = KEYS / KG;
    static constant constexpr uint OWNED = ROWS / KG;
    static constant constexpr uint SLOTS = 2;
    static constant constexpr float HEADROOM = 4.0f;
    static constant constexpr uint WAIT = 1u << 22;
    static_assert(C == 128 || C == 256, "product lanes own 8 columns of 128 or 256");
    static_assert(WINDOWS <= 2, "a head is one window or two");
    static_assert(LANE_KEYS % 4 == 0, "a lane's keys are whole pairs of 2-key groups");

    // One step's probabilities [key][row] (with two key groups, an odd key's
    // rows 4..7 first, so each product lane reads the rows it keeps first)
    // and each row's rescale factor for the outputs before the step.
    struct slot {
        half probabilities[KEYS * ROWS];
        float carry[ROWS];
    };
    // A pair's exchange: steps filled and consumed, whether a wait expired,
    // the steps whose partial scores it has stored (a head of two windows),
    // the rows' inverse denominators, the ring, and the product lanes' F32
    // partials [float4][lane].
    struct pair {
        atomic_uint filled;
        atomic_uint consumed;
        atomic_uint failed;
        atomic_uint scored;
        float inverse[ROWS];
        slot ring[SLOTS];
        float4 partials[OWNED * 2 * 32];
    };
    static_assert(sizeof(pair) == PREFILL_COISSUE_PAIR_BYTES, "the pair's bytes are the declared ones");
    // A pair's partial scores of two steps, by the step's parity: [key
    // block][lane], a lane's two elements. After the pairs in the exchange.
    struct partial {
        float2 scores[2][KB][32];
    };
    static_assert(WINDOWS == 1 || sizeof(partial) == PREFILL_COISSUE_PARTIAL_BYTES,
        "the partial scores' bytes are the declared ones");
    // The other pair of pair `index`'s rows (a head of two windows).
    static inline uint sibling(uint index) { return index ^ 1u; }

    static inline void publish(threadgroup atomic_uint *counter, uint value, uint lane) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        metal::atomic_thread_fence(metal::mem_flags::mem_threadgroup, metal::memory_order_seq_cst,
            metal::thread_scope_threadgroup);
        if (lane == 0)
            atomic_store_explicit(counter, value, memory_order_relaxed);
    }

    // Waits until `counter` of the pair reaches `value`; a poll is a short
    // chain of threadgroup loads through `spin`. False when the pair has
    // failed: the wait expired, here or in the partner. The simdgroup's lanes
    // agree on the outcome.
    static inline bool await(threadgroup pair *mine, threadgroup atomic_uint *counter, uint value,
        threadgroup const uint *spin, uint lane) {
        uint polls = 0;
        uint at = 0;
        while (atomic_load_explicit(counter, memory_order_relaxed) < value) {
            if (++polls >= WAIT || atomic_load_explicit(&mine->failed, memory_order_relaxed) != 0u)
                break;
            at = spin[spin[at & 7u] & 7u];
            if (at == 0xffffffffu)
                break;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool reached = simd_all(atomic_load_explicit(counter, memory_order_relaxed) >= value
            && atomic_load_explicit(&mine->failed, memory_order_relaxed) == 0u);
        if (reached) {
            metal::atomic_thread_fence(metal::mem_flags::mem_threadgroup, metal::memory_order_seq_cst,
                metal::thread_scope_threadgroup);
        } else if (lane == 0) {
            atomic_store_explicit(&mine->failed, 1u, memory_order_relaxed);
        }
        return reached;
    }

    // Before the roles start: the waits' load chain and the pairs' counters.
    static inline void open(threadgroup uchar *exchange, uint thread_index) {
        if (thread_index < 8)
            reinterpret_cast<threadgroup uint *>(exchange)[thread_index] = (thread_index + 1) & 7u;
        if (thread_index < PAIRS) {
            threadgroup pair *mine = reinterpret_cast<threadgroup pair *>(exchange + 32) + thread_index;
            atomic_store_explicit(&mine->filled, 0u, memory_order_relaxed);
            atomic_store_explicit(&mine->consumed, 0u, memory_order_relaxed);
            atomic_store_explicit(&mine->failed, 0u, memory_order_relaxed);
            atomic_store_explicit(&mine->scored, 0u, memory_order_relaxed);
        }
    }

    // The steps of the threadgroup's runs in order: step(key rows, value rows,
    // span, masked, start, first, next) takes KEYS operand rows from `start`,
    // of which the keys [first, next) are the step's when it is masked.
    template <class Step>
    static inline void steps(History history, device const half *keys, device const half *values,
        threadgroup const prefill_run *runs, ulong M, ulong R, uint kv_head, Step step) {
        constexpr uint KV = SEISMIC_DIM_KV;
        const uint count = uint(runs[0].first);
        for (uint entry = 1; entry <= count; ++entry) {
            const prefill_run run = runs[entry];
            const bool historical = run.span < uint(R);
            const auto rows_at = [&](int at) {
                return historical ? history.direct(at, kv_head)
                    : direct_rows<half>{keys + kv_head * W, values + kv_head * W, 0, int(PREFILL_FRESH_ROWS(M))};
            };
            if (run.masked != 0) {
                for (int first = run.first; first < run.end;) {
                    const direct_rows<half> operands = rows_at(first);
                    const int start = operands.start(first, KEYS);
                    const int next = metal::min(metal::min(first + int(KEYS), operands.limit()), run.end);
                    step(operands.keys + operands.offset(start), operands.values + operands.offset(start), run.span,
                        true, start, first, next);
                    first = next;
                }
                continue;
            }
            const direct_rows<half> operands = rows_at(run.first);
            device const half *key_rows = operands.keys + operands.offset(run.first);
            device const half *value_rows = operands.values + operands.offset(run.first);
            for (uint left = uint(run.end - run.first) / KEYS; left > 0; --left) {
                step(key_rows, value_rows, run.span, false, run.first, run.first, run.end);
                key_rows += KEYS * KV * W;
                value_rows += KEYS * KV * W;
            }
        }
    }

    // The score role of one pair. Lane (fm, fn) holds keys fm of every key
    // block against rows fn, fn + 1. Of a head of two windows it is window
    // `window`'s, and `other` is the pair of the rows' other window, whose
    // partial scores are `theirs` (this pair's are `ours`).
    static inline void scores(History history, device const int *visible, device const int *fresh,
        device const half *keys, device const half *values, device float *statistics, ulong M, ulong R, float scale,
        threadgroup const prefill_interval *intervals, threadgroup const prefill_run *runs,
        threadgroup pair *mine, threadgroup pair *other, threadgroup partial *ours,
        threadgroup const partial *theirs, threadgroup const uint *spin, uint kv_head, uint partition, uint window,
        device const half *query_rows, uint head, ulong first_token, uint lane, device const float *sinks) {
        constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
        constexpr ulong STRIDE = SEISMIC_DIM_KV * W;
        const uint column = window * C;
        const uint quad = lane / 4;
        const uint fm = (quad & 4) + ((lane / 2) % 4);
        const uint fn = (quad & 2) * 2 + (lane % 2) * 2;
        simdgroup_matrix<half, 8, 8> q[DB];
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d)
            simdgroup_load(q[d], query_rows + column + d * 8, H * W, ulong2(0, 0), true);
        // A row's reference is 0 until it has seen a key (`maximum` is then
        // -inf), so an unseen key's probability is exp2(-inf) = 0.
        float maximum[2] = {-INFINITY, -INFINITY};
        float reference[2] = {0.0f, 0.0f};
        float denominator[2] = {0.0f, 0.0f};
        uint filled = 0;
        bool alive = true;
        // A wait of this role expired or its pair failed: the rows' other
        // pair cannot go on without this one's scores either.
        const auto stop = [&]() {
            alive = false;
            if (WINDOWS > 1 && lane == 0)
                atomic_store_explicit(&other->failed, 1u, memory_order_relaxed);
        };
        steps(history, keys, values, runs, M, R, kv_head, [&](device const half *key_rows, device const half *,
            uint span, bool masked, int start, int first, int next) {
            if (!alive)
                return;
            if (filled >= SLOTS && !await(mine, &mine->consumed, filled + 1 - SLOTS, spin, lane)) {
                stop();
                return;
            }
            threadgroup slot *to = &mine->ring[filled % SLOTS];
            simdgroup_matrix<float, 8, 8> s[KB];
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j)
                s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ATTENTION_UNROLL
            for (uint d = 0; d < DB; ++d) {
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j) {
                    simdgroup_matrix<half, 8, 8> k;
                    simdgroup_load(k, key_rows + j * 8 * STRIDE + column + d * 8, STRIDE);
                    simdgroup_multiply_accumulate(s[j], k, q[d], s[j]);
                }
            }
            // A head of two windows: the step's scores are the two windows'
            // partial scores added.
            if constexpr (WINDOWS > 1) {
                const uint parity = filled & 1u;
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j)
                    ours->scores[parity][j][lane] = float2(s[j].thread_elements()[0], s[j].thread_elements()[1]);
                publish(&mine->scored, filled + 1, lane);
                if (!await(mine, &other->scored, filled + 1, spin, lane)) {
                    stop();
                    return;
                }
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j) {
                    const float2 total = ours->scores[parity][j][lane] + theirs->scores[parity][j][lane];
                    s[j].thread_elements()[0] = total.x;
                    s[j].thread_elements()[1] = total.y;
                }
            }
            float peak[2] = {-INFINITY, -INFINITY};
            if (masked) {
                const prefill_interval interval = intervals[span];
                const bool common = first >= interval.common_lo && next <= interval.common_hi;
                const prefill_rows rows{visible, fresh, R, span, span < uint(R)};
                int lo[2], hi[2];
                ATTENTION_UNROLL
                for (uint e = 0; e < 2; ++e) {
                    const ulong token = first_token + fn + e;
                    lo[e] = first;
                    hi[e] = next;
                    if (!common) {
                        const int2 bounds = token < M ? rows.at(token) : int2(0);
                        lo[e] = metal::max(lo[e], bounds.x);
                        hi[e] = metal::min(hi[e], bounds.y);
                    }
                }
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j) {
                    const int t = start + int(j * 8 + fm);
                    ATTENTION_UNROLL
                    for (uint e = 0; e < 2; ++e) {
                        const float x = t >= lo[e] && t < hi[e] ? s[j].thread_elements()[e] * scale : -INFINITY;
                        s[j].thread_elements()[e] = x;
                        peak[e] = metal::max(peak[e], x);
                    }
                }
            } else {
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j) {
                    ATTENTION_UNROLL
                    for (uint e = 0; e < 2; ++e) {
                        const float x = s[j].thread_elements()[e] * scale;
                        s[j].thread_elements()[e] = x;
                        peak[e] = metal::max(peak[e], x);
                    }
                }
            }
            float carry[2];
            ATTENTION_UNROLL
            for (uint e = 0; e < 2; ++e) {
                float x = peak[e];
                x = metal::max(x, simd_shuffle_xor(x, ushort(2)));
                x = metal::max(x, simd_shuffle_xor(x, ushort(4)));
                x = metal::max(x, simd_shuffle_xor(x, ushort(16)));
                carry[e] = 1.0f;
                if (x > maximum[e]) {
                    const float moved = metal::ceil(x) + HEADROOM;
                    carry[e] = maximum[e] > -INFINITY ? metal::fast::exp2(maximum[e] - moved) : 0.0f;
                    denominator[e] *= carry[e];
                    maximum[e] = moved;
                    reference[e] = moved;
                }
            }
            if (fm == 0)
                *reinterpret_cast<threadgroup float2 *>(&to->carry[fn]) = float2(carry[0], carry[1]);
            // The step's probabilities sum in F16 per lane, as they enter
            // the product.
            half2 sum = half2(0.0h);
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j) {
                half2 p;
                ATTENTION_UNROLL
                for (uint e = 0; e < 2; ++e) {
                    const float x = s[j].thread_elements()[e];
                    p[e] = x > -INFINITY ? half(metal::fast::exp2(x - reference[e])) : 0.0h;
                }
                sum += p;
                const uint row = KG == 2 ? fn ^ ((fm & 1u) << 2) : fn;
                *reinterpret_cast<threadgroup half2 *>(&to->probabilities[(j * 8 + fm) * ROWS + row]) = p;
            }
            denominator[0] += float(sum[0]);
            denominator[1] += float(sum[1]);
            publish(&mine->filled, ++filled, lane);
        });
        if (!alive)
            return;
        // A split tile stores (maximum, denominator) per row and partition
        // (the product role stores its partial output; the windows of a head
        // hold the same statistics, and the first stores them); an unsplit
        // one hands the product role each row's inverse denominator.
        ATTENTION_UNROLL
        for (uint e = 0; e < 2; ++e) {
            float total = denominator[e];
            total += simd_shuffle_xor(total, ushort(2));
            total += simd_shuffle_xor(total, ushort(4));
            total += simd_shuffle_xor(total, ushort(16));
            if (fm != 0)
                continue;
            const ulong token = first_token + fn + e;
            if (runs[0].end <= 1) {
                mine->inverse[fn + e] = 1.0f / divisor(sinks, head, maximum[e], total);
            } else if (token < M && window == 0) {
                const ulong slot_index = (ulong(partition) * M + token) * H + head;
                statistics[slot_index * 2] = maximum[e];
                statistics[slot_index * 2 + 1] = total;
            }
        }
    }

    // The product role of one pair: lane (kg, cg). Register row r of a lane
    // holds row r ^ 4 kg (the slot's order), so after the exchange a lane
    // keeps register rows 0 .. OWNED - 1 as rows 4 kg + r. Its columns are
    // window `window`'s.
    static inline void products(History history, device const half *keys, device const half *values, ulong M,
        ulong R, threadgroup const prefill_run *runs, threadgroup pair *mine, threadgroup const uint *spin,
        uint kv_head, uint window, uint lane) {
        constexpr ulong STRIDE = SEISMIC_DIM_KV * W;
        const uint kg = lane / CG;
        const uint cg = lane % CG;
        threadgroup float4 *owned = mine->partials + lane;
        ATTENTION_UNROLL
        for (uint i = 0; i < OWNED * 2; ++i)
            owned[i * 32] = float4(0.0f);
        half2 h[ROWS][4];
        ATTENTION_UNROLL
        for (uint r = 0; r < ROWS; ++r) {
            ATTENTION_UNROLL
            for (uint c = 0; c < 4; ++c)
                h[r][c] = half2(0.0h);
        }
        struct operands {
            uint4 p;
            uint4 v;
        };
        uint consumed = 0;
        bool alive = true;
        steps(history, keys, values, runs, M, R, kv_head, [&](device const half *, device const half *value_rows,
            uint, bool masked, int start, int first, int next) {
            if (!alive)
                return;
            if (!await(mine, &mine->filled, consumed + 1, spin, lane)) {
                alive = false;
                return;
            }
            threadgroup const slot *from = &mine->ring[consumed % SLOTS];
            const float4 carry_lo = *reinterpret_cast<threadgroup const float4 *>(&from->carry[0]);
            const float4 carry_hi = *reinterpret_cast<threadgroup const float4 *>(&from->carry[4]);
            if (metal::any(carry_lo != 1.0f) || metal::any(carry_hi != 1.0f)) {
                ATTENTION_UNROLL
                for (uint i = 0; i < OWNED * 2; ++i) {
                    const uint r = i / 2;
                    owned[i * 32] *= (KG == 2 ? kg != 0 : r >= 4) ? carry_hi[r & 3u] : carry_lo[r & 3u];
                }
            }
            threadgroup const uint4 *p = reinterpret_cast<threadgroup const uint4 *>(from->probabilities) + kg;
            device const uint4 *v =
                reinterpret_cast<device const uint4 *>(value_rows + kg * STRIDE + window * C + cg * 8);
            if (masked) {
                // Masked steps may include out-of-range KV slab tail/head rows
                // outside `[first, next)` or unseen multi-request gaps holding
                // stale NaN/Inf bytes: zero `h` and skip loading/multiplying
                // any key outside `[valid_lo, valid_hi)` or with all-zero
                // probabilities so `0.0h * NaN/Inf = NaN` can never happen.
                const int valid_lo = first - start;
                const int valid_hi = next - start;
                ATTENTION_UNROLL
                for (uint r = 0; r < ROWS; ++r) {
                    ATTENTION_UNROLL
                    for (uint c = 0; c < 4; ++c)
                        h[r][c] = half2(0.0h);
                }
                ATTENTION_ROLLED
                for (uint key = 0; key < LANE_KEYS; ++key) {
                    const int k = int(key * KG + kg);
                    if (k >= valid_lo && k < valid_hi) {
                        const uint4 probs = p[key * KG];
                        if ((probs.x | probs.y | probs.z | probs.w) != 0u) {
                            const uint4 vals = v[ulong(key) * (KG * STRIDE / 8)];
                            const half2 columns[4] = {as_type<half2>(vals.x), as_type<half2>(vals.y),
                                as_type<half2>(vals.z), as_type<half2>(vals.w)};
                            ATTENTION_UNROLL
                            for (uint r = 0; r < ROWS; ++r) {
                                const half probability = as_type<half2>(probs[r / 2])[r % 2];
                                ATTENTION_UNROLL
                                for (uint c = 0; c < 4; ++c)
                                    h[r][c] = metal::fma(half2(probability), columns[c], h[r][c]);
                            }
                        }
                    }
                }
            } else {
                // The lane's keys in 2-key groups, each group's operands loaded
                // before the previous group's products (so both loads are in
                // flight under 128 products); the step's first key overwrites
                // the accumulators.
                const auto load = [&](thread operands &o) {
                    o.p = *p;
                    o.v = *v;
                    p += KG;
                    v += KG * STRIDE / 8;
                };
                const auto multiply = [&](thread const operands &o, bool first) {
                    const half2 columns[4] = {as_type<half2>(o.v.x), as_type<half2>(o.v.y), as_type<half2>(o.v.z),
                        as_type<half2>(o.v.w)};
                    ATTENTION_UNROLL
                    for (uint r = 0; r < ROWS; ++r) {
                        const half probability = as_type<half2>(o.p[r / 2])[r % 2];
                        ATTENTION_UNROLL
                        for (uint c = 0; c < 4; ++c)
                            h[r][c] = first ? half2(probability) * columns[c]
                                            : metal::fma(half2(probability), columns[c], h[r][c]);
                    }
                };
                operands a[2], b[2];
                load(a[0]);
                load(a[1]);
                load(b[0]);
                load(b[1]);
                multiply(a[0], true);
                multiply(a[1], false);
                ATTENTION_ROLLED
                for (uint key = 4; key < LANE_KEYS; key += 4) {
                    load(a[0]);
                    load(a[1]);
                    simdgroup_barrier(mem_flags::mem_none);
                    multiply(b[0], false);
                    multiply(b[1], false);
                    load(b[0]);
                    load(b[1]);
                    simdgroup_barrier(mem_flags::mem_none);
                    multiply(a[0], false);
                    multiply(a[1], false);
                }
                multiply(b[0], false);
                multiply(b[1], false);
            }
            // The fold: the partials are loaded before the lanes exchange,
            // so the loads' latency hides under the exchange.
            float4 before[OWNED * 2];
            ATTENTION_UNROLL
            for (uint i = 0; i < OWNED * 2; ++i)
                before[i] = owned[i * 32];
            simdgroup_barrier(mem_flags::mem_none);
            ATTENTION_UNROLL
            for (uint i = 0; i < OWNED * 2; ++i) {
                const uint r = i / 2;
                const uint c = (i % 2) * 2;
                half2 kept[2] = {h[r][c], h[r][c + 1]};
                if (KG == 2) {
                    ATTENTION_UNROLL
                    for (uint e = 0; e < 2; ++e)
                        kept[e] += as_type<half2>(simd_shuffle_xor(as_type<uint>(h[r + ROWS - OWNED][c + e]), ushort(CG)));
                }
                owned[i * 32] = before[i] + float4(float2(kept[0]), float2(kept[1]));
            }
            publish(&mine->consumed, ++consumed, lane);
        });
    }

    // After both roles: the product lanes store the rows they own, in their
    // window's columns.
    static inline void store(device const Scalar *query, device const Scalar *gate,
        element::Out<activation::Act> result, device float *partials, ulong M, bool softplus,
        threadgroup const prefill_run *runs, threadgroup const pair *mine, uint partition, uint window, uint head,
        ulong first_token, uint lane) {
        constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
        const uint kg = lane / CG;
        const uint cg = lane % CG;
        threadgroup const float4 *owned = mine->partials + lane;
        ATTENTION_UNROLL
        for (uint r = 0; r < OWNED; ++r) {
            const uint row = r + (ROWS - OWNED) * kg;
            const ulong token = first_token + row;
            if (token >= M)
                continue;
            ATTENTION_UNROLL
            for (uint i = 0; i < 2; ++i) {
                const float4 output = owned[(r * 2 + i) * 32];
                ATTENTION_UNROLL
                for (uint c = 0; c < 4; ++c) {
                    const uint column = window * C + cg * 8 + i * 4 + c;
                    if (runs[0].end > 1)
                        partials[((ulong(partition) * M + token) * H + head) * W + column] = output[c];
                    else
                        result.put((token * H + head) * W + column, gate_output(query, gate, token, head, column,
                            output[c] * mine->inverse[row], softplus));
                }
            }
        }
    }

    static inline void attend(History history, device const Scalar *query, device const Scalar *gate,
        device const int *visible, device const int *fresh, element::Out<activation::Act> result,
        device const half *queries, device const half *keys, device const half *values, device float *partials,
        device float *statistics, ulong M, ulong R, float scale, bool softplus,
        threadgroup const prefill_interval *intervals, threadgroup const prefill_run *runs,
        threadgroup uchar *exchange, uint tile, uint kv_head, uint head_group, uint partition, uint simd, uint lane,
        device const float *sinks) {
        const bool product = simd >= PAIRS;
        // The pair, its rows and its window; the rows' other pair is the
        // pair itself in a head of one window.
        const uint index = simd % PAIRS;
        const uint window = index % WINDOWS;
        const prefill_owner<QT, ROWS> own(tile, kv_head, head_group, index / WINDOWS);
        threadgroup const uint *spin = reinterpret_cast<threadgroup const uint *>(exchange);
        threadgroup pair *pairs = reinterpret_cast<threadgroup pair *>(exchange + 32);
        threadgroup pair *mine = pairs + index;
        threadgroup pair *other = pairs + (WINDOWS > 1 ? sibling(index) : index);
        threadgroup partial *scored = reinterpret_cast<threadgroup partial *>(pairs + PAIRS);
        device const half *query_rows = queries + (own.first_token * SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP + own.head) * W;
        if (own.computes) {
            if (product)
                products(history, keys, values, M, R, runs, mine, spin, kv_head, window, lane);
            else
                scores(history, visible, fresh, keys, values, statistics, M, R, scale, intervals, runs, mine, other,
                    scored + index, scored + (WINDOWS > 1 ? sibling(index) : index), spin, kv_head, partition,
                    window, query_rows, own.head, own.first_token, lane, sinks);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!own.computes)
            return;
        if (atomic_load_explicit(&mine->failed, memory_order_relaxed) != 0u
            || atomic_load_explicit(&other->failed, memory_order_relaxed) != 0u) {
            if (!product)
                recompute(history, query, gate, visible, fresh, result, keys, values, partials, statistics, M, R,
                    scale, softplus, intervals, runs, reinterpret_cast<threadgroup float *>(mine->partials),
                    kv_head, partition, window, query_rows, own.head, own.first_token, lane, sinks);
        } else if (product) {
            store(query, gate, result, partials, M, softplus, runs, mine, partition, window, own.head,
                own.first_token, lane);
        }
    }

    // A failed pair's rows, formed by its score simdgroup alone: the fragment
    // form's arithmetic over the threadgroup's runs, in steps of that form's
    // keys read from the operand rows in place of a staged tile. A step takes
    // the keys from `first` to the end of their operand rows or of the run,
    // as a masked step of the roles does. A pair of a head of two windows
    // forms the whole head's scores and its window's output.
    static inline void recompute(History history, device const Scalar *query, device const Scalar *gate,
        device const int *visible, device const int *fresh, element::Out<activation::Act> result,
        device const half *keys, device const half *values, device float *partials, device float *statistics,
        ulong M, ulong R, float scale, bool softplus, threadgroup const prefill_interval *intervals,
        threadgroup const prefill_run *runs, threadgroup float *stage, uint kv_head, uint partition, uint window,
        device const half *query_rows, uint head, ulong first_token, uint lane, device const float *sinks) {
        typedef prefill_fragments<QT, History> Form;
        constexpr ulong STRIDE = SEISMIC_DIM_KV * W;
        static_assert(Form::WINDOW == C && Form::KEYS <= PREFILL_PAD, "one output window over padded operand rows");
        static_assert(sizeof(pair::partials) >= Form::WB * 64 * sizeof(float),
            "pair::partials stages one full output window");
        static_assert(sizeof(pair::partials) >= 8 * Form::WINDOW * sizeof(half),
            "pair::partials stages one 8-key value block");
        Form state;
        Form::place(state, lane);
        Form::reset(state);
        const uint count = uint(runs[0].first);
        for (uint entry = 1; entry <= count; ++entry) {
            const prefill_run run = runs[entry];
            const bool historical = run.span < uint(R);
            const prefill_interval interval = intervals[run.span];
            for (int first = run.first; first < run.end;) {
                const direct_rows<half> operands = historical ? history.direct(first, kv_head)
                    : direct_rows<half>{keys + kv_head * W, values + kv_head * W, 0, int(PREFILL_FRESH_ROWS(M))};
                const int start = operands.start(first, Form::KEYS);
                const int next = metal::min(metal::min(first + int(Form::KEYS), operands.limit()), run.end);
                const bool common = start == first && next == first + int(Form::KEYS)
                    && first >= interval.common_lo && next <= interval.common_hi;
                const prefill_rows rows{visible, fresh, R, run.span, historical, first, next};
                Form::scores(query_rows, operands.keys + operands.offset(start), STRIDE, start, common, rows,
                    first_token, M, scale, state);
                if (common)
                    Form::accumulate(operands.values + operands.offset(start), STRIDE, window * C, state);
                else
                    Form::accumulate_masked(operands.values + operands.offset(start), STRIDE, window * C,
                        first - start, next - start, reinterpret_cast<threadgroup half *>(stage), lane, state);
                first = next;
            }
        }
        Form::template store<Form::WB>(query, gate, result, partials, statistics, first_token, M, head, partition,
            uint(runs[0].end), window * C, softplus, sinks, stage, lane, state);
    }
};

// Whether the entry reads a WorkList selection (its bitmap words, a static
// extent): the fragment form alone walks one.
#ifndef PREFILL_SELECTED
#define PREFILL_SELECTED 0
#endif

// The list launch of a WorkList prefill: threadgroup per QT-row query tile,
// 256 threads. It writes each tile row's key ordinal at the start of each of
// its spans (`bases`), then lists, in the attend launch's tile order (each
// span's union interval in PREFILL_KEYS-key tiles, spans then fresh), the
// key tiles that some row of the tile reads (`lists`, `listed`). A row reads
// a key of its span interval when the bit of the key's block is set. The
// attend launch walks exactly these tiles (`prefill_windows`).
template <uint QT>
inline void prefill_list(device const int *visible, device const int *fresh, device const uint *bitmap,
    device int *bases, device int2 *lists, device uint *listed, ulong M, ulong R, uint words, int block_rows,
    uint capacity, threadgroup uchar *shared, uint tile, uint thread_index, uint simd, uint lane) {
    constexpr uint KEYS = PREFILL_KEYS;
    constexpr uint THREADS = 256;
    threadgroup prefill_interval *intervals = reinterpret_cast<threadgroup prefill_interval *>(shared);
    threadgroup uint *sums = reinterpret_cast<threadgroup uint *>(intervals + R + 1);  // [8], then the count
    if (simd == 0) {
        const ulong tile_row = ulong(tile) * QT + lane;
        const bool row_valid = lane < QT && tile_row < M;
        int base = 0;
        for (ulong index = 0; index <= R; ++index) {
            const key_span keys = row_valid ? form_span(visible, fresh, tile_row, R, index) : key_span{0, 0};
            const int lo = keys.lo, hi = keys.hi;
            if (row_valid) {
                bases[tile_row * (R + 1) + index] = base;
                base += metal::max(hi - lo, 0);
            }
            const bool nonempty = row_valid && hi > lo;
            const int union_lo = simd_min(nonempty ? lo : INT_MAX);
            const int union_hi = simd_max(nonempty ? hi : INT_MIN);
            if (lane == 0)
                intervals[index] = prefill_interval{union_lo, union_hi, 0, 0};
        }
    }
    if (thread_index == 0)
        sums[8] = 0;
    // The bases are read below by other threads.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint total = 0;
    for (ulong index = 0; index <= R; ++index) {
        const prefill_interval interval = intervals[index];
        if (interval.hi > interval.lo)
            total += uint(interval.hi - interval.lo + int(KEYS) - 1) / KEYS;
    }
    for (uint round = 0; round < total; round += THREADS) {
        const uint candidate = round + thread_index;
        bool read = false;
        int2 entry = int2(0, 0);
        if (candidate < total) {
            // Tile `candidate` of the sequence: its span and first key.
            uint before = 0;
            for (ulong index = 0; index <= R; ++index) {
                const prefill_interval interval = intervals[index];
                if (interval.hi <= interval.lo)
                    continue;
                const uint span_tiles = uint(interval.hi - interval.lo + int(KEYS) - 1) / KEYS;
                if (candidate < before + span_tiles) {
                    entry = int2(int(index), interval.lo + int((candidate - before) * KEYS));
                    break;
                }
                before += span_tiles;
            }
            const ulong index = ulong(entry.x);
            const int end = metal::min(entry.y + int(KEYS), intervals[index].hi);
            for (uint t = 0; t < QT && !read; ++t) {
                const ulong row = ulong(tile) * QT + t;
                if (row >= M)
                    break;
                const key_span keys = form_span(visible, fresh, row, R, index);
                const int lo = keys.lo, hi = keys.hi;
                const int first_key = metal::max(entry.y, lo);
                const int last_key = metal::min(end, hi);
                if (first_key >= last_key)
                    continue;
                const int base = bases[row * (R + 1) + index];
                const uint first_block = uint(base + first_key - lo) / uint(block_rows);
                const uint last_block = uint(base + last_key - 1 - lo) / uint(block_rows);
                for (uint block = first_block; block <= last_block && !read; ++block)
                    read = block / 32 < words && ((bitmap[row * words + block / 32] >> (block % 32)) & 1u) != 0u;
            }
        }
        // Compact this round's listed tiles in tile order.
        const uint flag = read ? 1u : 0u;
        const uint before_lane = simd_prefix_exclusive_sum(flag);
        const uint in_simd = simd_sum(flag);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0)
            sums[simd] = in_simd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint offset = sums[8];
        for (uint other = 0; other < simd; ++other)
            offset += sums[other];
        if (read && offset + before_lane < capacity)
            lists[ulong(tile) * capacity + offset + before_lane] = entry;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index == 0) {
            uint added = 0;
            for (uint other = 0; other < THREADS / 32; ++other)
                added += sums[other];
            sums[8] += added;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (thread_index == 0)
        listed[tile] = metal::min(sums[8], capacity);
}

// L2: threadgroup (QT-row tile, kv head and head group, key partition). A
// simdgroup owns ROWS rows of one query head of the group (8 in the fragment
// form, every simdgroup; 16 in the tensor form, the first half of the
// simdgroups); each staged K/V tile serves every head of the group, so the
// group's size trades K/V reuse against the threadgroup's size. The tile's key tiles (each span's union interval in
// PREFILL_KEYS steps, spans then fresh) split into consecutive runs of at
// least PREFILL_MIN_TILES over the partitions. Per key tile: K staged
// (history through the policy, fresh rows from scratch), scores = Q K^T with
// Q read from scratch (L1-resident; holding it in registers costs more
// occupancy than the loads), scaled into the exp2 domain in F32, the online
// softmax, then V staged (aliasing K) and the F32 output accumulated from
// activation-dtype probabilities (`prefill_windows`, on the fragment or the
// tensor-operation form). A head wider than PREFILL_WINDOW repeats this per
// output window. Query tiles dispatch last-first. A tile served by one
// partition stores its gated output directly; otherwise each partition
// stores (partial output, maximum, denominator) and the merge launch
// combines them. Operands (queries, staged tiles, probabilities) are the
// history policy's. `exchange` is PREFILL_EXCHANGE memory. With
// ATTENTION_SINKS a direct store divides by the head's sink as `divisor`
// does (the split records stay unnormalized; the merge adds the sink).
template <uint QT, class History>
inline void prefill_attend(History history, device const Scalar *query, device const Scalar *gate,
    device const int *visible, device const int *fresh, element::Out<activation::Act> result,
    device const typename History::Operand *queries, device const typename History::Operand *keys,
    device const typename History::Operand *values, device float *partials,
    device float *statistics, device uint *counts, ulong M, ulong R, float scale, bool softplus,
    threadgroup uchar *shared, threadgroup float *exchange, uint3 group, uint3 groups, uint thread_index,
    uint simd, uint lane, prefill_selection selection, device const float *sinks = nullptr) {
    typedef typename History::Operand Operand;
    constexpr uint W = ATTENTION_W;
    constexpr uint KV = SEISMIC_DIM_KV;
    constexpr uint G = ATTENTION_QUERY_GROUP;
    constexpr uint KEYS = PREFILL_KEYS;
    constexpr uint WINDOW = W < PREFILL_WINDOW ? W : PREFILL_WINDOW;
    static_assert(W % WINDOW == 0, "output windows tile the head");
    static_assert(QT % 8 == 0 && QT <= 32, "query tiles are 8-row blocks within one simdgroup's lanes");
    // Query tiles dispatch last-first: in a causal chunk the last tiles see
    // the most keys, and starting them first shortens the grid's tail.
    const uint tile = groups.x - 1 - group.x;
    const uint kv_head = group.y / PREFILL_HEAD_GROUPS;
    const uint head_group = group.y % PREFILL_HEAD_GROUPS;
    const uint partition = group.z;
    // The shared bytes open with the staged tile, or under COISSUE with the
    // pairs' exchange.
    constexpr uint OPERANDS = PREFILL_COISSUE != 0 ? PREFILL_COISSUE_BYTES(QT) : KEYS * PREFILL_PITCH * sizeof(Operand);
    threadgroup Operand *staged = reinterpret_cast<threadgroup Operand *>(shared);
    threadgroup prefill_interval *intervals = reinterpret_cast<threadgroup prefill_interval *>(shared + OPERANDS);

    // The direct form attends the history over one or more launches
    // (`History::held`), each taking the keys in its part of the history
    // and the last the fresh keys: a launch's intervals, and so its key
    // partitions, are those of its keys.
    prefill_held held{true, true, true, 0, INT_MAX};
    if constexpr (PREFILL_DIRECT != 0)
        held = history.held();
    if (!held.live)
        return;
    if (simd == 0) {
        const ulong tile_row = ulong(tile) * QT + lane;
        const bool row_valid = lane < QT && tile_row < M;
        for (ulong index = 0; index <= R; ++index) {
            const key_span keys = row_valid ? form_span(visible, fresh, tile_row, R, index) : key_span{0, 0};
            int lo = keys.lo;
            int hi = keys.hi;
            if (index < R) {
                lo = metal::max(lo, held.lo);
                hi = metal::min(hi, held.hi);
            } else if (!held.last) {
                hi = lo;
            }
            const bool nonempty = row_valid && hi > lo;
            const int union_lo = simd_min(nonempty ? lo : INT_MAX);
            const int union_hi = simd_max(nonempty ? hi : INT_MIN);
            const int common_lo = simd_max(row_valid ? lo : INT_MIN);
            const int common_hi = simd_min(row_valid ? hi : INT_MAX);
            if (lane == 0)
                intervals[index] = prefill_interval{union_lo, union_hi, common_lo, common_hi};
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A WorkList's key tiles are its query tile's listed ones.
    uint total_tiles = 0;
    for (ulong index = 0; index <= R && selection.words == 0; ++index) {
        const prefill_interval interval = intervals[index];
        if (interval.hi > interval.lo)
            total_tiles += uint(interval.hi - interval.lo + int(KEYS) - 1) / KEYS;
    }
    if (selection.words > 0)
        total_tiles = selection.listed[tile];
    // The grid's key partitions: max(1, ceil(SPLIT_GROUPS / (tiles * KV))).
    const uint parts = groups.z;
    const uint per = metal::max(uint(PREFILL_MIN_TILES), (total_tiles + parts - 1) / parts);
    const uint active = metal::max(1u, (total_tiles + per - 1) / per);
    if (partition >= active)
        return;
    if (partition == 0 && group.y == 0 && thread_index == 0)
        counts[tile] = active;
    const uint tiles_lo = partition * per;
    const uint tiles_hi = metal::min(tiles_lo + per, total_tiles);
    // A call of several launches stores the split record in each, which
    // the fold launch takes.
    const uint stored = held.first && held.last ? active : metal::max(active, 2u);

    // On tensor operations the direct form when the entry takes it, else the
    // tensor form where its rows fit; otherwise the fragment form. A DIRECT
    // threadgroup has half the simdgroups (16 rows each): on simdgroup
    // matrices each then takes its two 8-row blocks in turn, or under COISSUE
    // the threadgroup is the co-issue form's pairs (two simdgroups per 8
    // rows). A COISSUE entry of 8-row query tiles (a head of two windows,
    // whose pairs do not fit a threadgroup of 16 rows) is the co-issue form's
    // on every device.
    static_assert(PREFILL_DIRECT == 0 || QT % 16 == 0 || PREFILL_COISSUE != 0,
        "the direct form's simdgroups own 16 rows");
    constexpr bool COISSUES = PREFILL_COISSUE != 0 && (!SEISMIC_HAS_TENSOR_OPS || QT % 16 != 0);
    if constexpr (COISSUES) {
        typedef prefill_coissue<QT, History> Form;
        threadgroup prefill_run *runs = reinterpret_cast<threadgroup prefill_run *>(intervals + R + 1);
        if (thread_index == 0)
            prefill_schedule<Form::KEYS>(history, intervals, runs, M, R, kv_head, stored, tiles_lo, tiles_hi);
        Form::open(shared, thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Form::attend(history, query, gate, visible, fresh, result, queries, keys, values, partials, statistics, M,
            R, scale, softplus, intervals, runs, shared, tile, kv_head, head_group, partition, simd, lane, sinks);
    } else {
#if SEISMIC_HAS_TENSOR_OPS
        if constexpr (PREFILL_DIRECT != 0) {
            if (thread_index == 0) {
                if (selection.words == 0) {
                    prefill_direct<QT, History>::schedule(history, intervals,
                        reinterpret_cast<threadgroup prefill_run *>(intervals + R + 1), M, R, kv_head, stored, tiles_lo,
                        tiles_hi);
                } else {
                    reinterpret_cast<threadgroup prefill_run *>(intervals + R + 1)[0] = prefill_run{0, int(stored), 0u, 0u};
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefill_owned_direct<QT, History>(PREFILL_OWNED_ARGUMENTS);
        } else if constexpr (prefill_tensors_fit(QT)) {
            prefill_owned_tensors<QT, History>(PREFILL_OWNED_ARGUMENTS);
        } else {
            prefill_owned_fragments<QT, History>(PREFILL_OWNED_ARGUMENTS);
        }
#else
        if constexpr (PREFILL_DIRECT != 0) {
            const uint physical = simd;
            for (uint block = 0; block < 2; ++block) {
                const uint simd = 2 * physical + block;
                prefill_owned_fragments<QT, History>(PREFILL_OWNED_ARGUMENTS);
            }
        } else {
            prefill_owned_fragments<QT, History>(PREFILL_OWNED_ARGUMENTS);
        }
#endif
    }
}

// The fold launch of the direct form over decoded history, after each
// round's attend launch of a call of several rounds: threadgroup (QT-row
// tile, query head), one thread per column. Each row's split records of the
// round (one per key partition the round's keys took) fold into the state
// the window keeps of the rounds before it, by the merge launch's rule
// (`merge`): a row's state is its rounds' partitions merged in round then
// partition order. Simdgroup 0 computes each row's maximum, prior weight,
// 32-partition weight chunks in `weights`, and denominator/divisor once per
// row so all W column threads accumulate partials in ascending partition
// order. The last round stores the gated output, and the merge launch leaves
// such a call alone.
template <uint QT>
inline void prefill_fold(history_window window, prefill_held held, uint round, device const Scalar *query,
    device const Scalar *gate, element::Out<activation::Act> result, device const float *partials,
    device const float *statistics, device const uint *counts, threadgroup float *weights,
    threadgroup float &shared_kept_weight, threadgroup float &shared_divisor, ulong M, uint tile, ulong head,
    uint column, bool softplus, device const float *sinks = nullptr) {
    constexpr uint W = ATTENTION_W;
    constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
    // A call of one round stored its results in the attend launch.
    if (!held.live || (held.first && held.last))
        return;
    const uint count = counts[tile];
    device const float *before = window.kept_statistics + (round % 2) * M * H * 2;
    device float *after = window.kept_statistics + ((round + 1) % 2) * M * H * 2;
    const ulong start = ulong(tile) * QT;
    const ulong stop = metal::min(ulong(tile + 1) * QT, M);
    for (ulong row = start; row < stop; ++row) {
        if (row > start)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong state = row * H + head;
        float maximum = -INFINITY;
        float denominator = 0.0f;
        if (column < 32) {
            const float kept = (column == 0 && !held.first) ? before[state * 2 + 1] : 0.0f;
            const float kept_max = kept > 0.0f ? before[state * 2] : -INFINITY;
            maximum = kept_max;
            for (uint partition = column; partition < count; partition += 32) {
                const ulong slot = ulong(partition) * M * H + state;
                if (statistics[slot * 2 + 1] > 0.0f)
                    maximum = metal::max(maximum, statistics[slot * 2]);
            }
            maximum = simd_max(maximum);
            if (column == 0) {
                float kept_weight = 0.0f;
                if (kept > 0.0f) {
                    kept_weight = metal::fast::exp2(kept_max - maximum);
                    denominator = kept * kept_weight;
                }
                shared_kept_weight = kept_weight;
                if (count == 0) {
                    if (held.last)
                        shared_divisor = divisor(sinks, head, maximum, denominator);
                    else {
                        after[state * 2] = maximum;
                        after[state * 2 + 1] = denominator;
                    }
                }
            }
        }
        float accumulated = 0.0f;
        if (count == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float kept_weight = shared_kept_weight;
            if (kept_weight > 0.0f)
                accumulated = window.kept[state * W + column] * kept_weight;
        }
        for (uint base = 0; base < count; base += 32) {
            if (base > 0)
                threadgroup_barrier(mem_flags::mem_threadgroup);
            if (column < 32) {
                const uint p = base + column;
                float contrib = 0.0f;
                if (p < count) {
                    const ulong slot = ulong(p) * M * H + state;
                    const float d = statistics[slot * 2 + 1];
                    const float w = d > 0.0f ? metal::fast::exp2(statistics[slot * 2] - maximum) : 0.0f;
                    weights[column] = w;
                    contrib = d > 0.0f ? d * w : 0.0f;
                }
                const float chunk_denom = simd_sum(contrib);
                if (column == 0) {
                    denominator += chunk_denom;
                    if (count - base <= 32) {
                        if (held.last)
                            shared_divisor = divisor(sinks, head, maximum, denominator);
                        else {
                            after[state * 2] = maximum;
                            after[state * 2 + 1] = denominator;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (base == 0) {
                const float kept_weight = shared_kept_weight;
                if (kept_weight > 0.0f)
                    accumulated = window.kept[state * W + column] * kept_weight;
            }
            const uint chunk = metal::min(count - base, 32u);
            for (uint i = 0; i < chunk; ++i) {
                const float w = weights[i];
                if (w > 0.0f)
                    accumulated = metal::fma(partials[(ulong(base + i) * M * H + state) * W + column], w, accumulated);
            }
        }
        if (held.last) {
            result.put(state * W + column, gate_output(query, gate, row, head, column,
                accumulated / shared_divisor, softplus));
            continue;
        }
        window.kept[state * W + column] = accumulated;
    }
}

constant constexpr uint PREFILL_MERGE_MAX_PARTS = 256;

// L3: threadgroup (QT-row tile, query head), one thread per column. A tile
// that took several key partitions merges each of its rows' partitions in
// partition order and applies the gate; other tiles were stored by L2.
template <uint QT>
inline void prefill_merge(device const Scalar *query, device const Scalar *gate, element::Out<activation::Act> result,
    device const float *partials, device const float *statistics, device const uint *counts,
    threadgroup float *weights, threadgroup float &shared_inv_divisor,
    ulong M, uint tile, ulong head, uint column, bool softplus, device const float *sinks = nullptr) {
    constexpr uint W = ATTENTION_W;
    constexpr uint H = SEISMIC_DIM_KV * ATTENTION_QUERY_GROUP;
    const uint count = counts[tile];
    if (count <= 1)
        return;
    const ulong start = ulong(tile) * QT;
    const ulong stop = metal::min(ulong(tile + 1) * QT, M);
    const ulong stride = M * H;
    if (count <= PREFILL_MERGE_MAX_PARTS) {
        const ulong pitch = stride * W;
        for (ulong row = start; row < stop; ++row) {
            if (row > start)
                threadgroup_barrier(mem_flags::mem_threadgroup);
            const ulong state = row * H + head;
            if (column < 32) {
                constexpr uint MAX_PER_LANE = PREFILL_MERGE_MAX_PARTS / 32;
                float2 stat[MAX_PER_LANE];
                float maximum = -INFINITY;
                ATTENTION_UNROLL
                for (uint i = 0; i < MAX_PER_LANE; ++i) {
                    const uint p = column + i * 32;
                    if (p < count) {
                        const ulong slot = state + ulong(p) * stride;
                        const float2 s = float2(statistics[slot * 2], statistics[slot * 2 + 1]);
                        stat[i] = s;
                        if (s.y > 0.0f)
                            maximum = metal::max(maximum, s.x);
                    }
                }
                maximum = simd_max(maximum);
                float denominator = 0.0f;
                ATTENTION_UNROLL
                for (uint i = 0; i < MAX_PER_LANE; ++i) {
                    const uint p = column + i * 32;
                    if (p < count) {
                        const float d = stat[i].y;
                        const float w = d > 0.0f ? metal::fast::exp2(stat[i].x - maximum) : 0.0f;
                        weights[p] = w;
                        denominator = metal::fma(d, w, denominator);
                    }
                }
                denominator = simd_sum(denominator);
                if (column == 0)
                    shared_inv_divisor = 1.0f / divisor(sinks, head, maximum, denominator);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float accumulated = 0.0f;
            device const float *values = partials + state * W + column;
            for (uint p = 0; p < count; ++p) {
                const float weight = weights[p];
                if (weight > 0.0f)
                    accumulated = metal::fma(values[ulong(p) * pitch], weight, accumulated);
            }
            const float attended = accumulated * shared_inv_divisor;
            result.put(state * W + column, gate_output(query, gate, row, head, column, attended, softplus));
        }
        return;
    }
    for (ulong row = start; row < stop; ++row) {
        const ulong state = row * H + head;
        const float attended = merge(partials, statistics, state, stride, count, column, sinks, head);
        result.put(state * W + column, gate_output(query, gate, row, head, column, attended, softplus));
    }
}

// ---------------------------------------------------------------------------
// Grouped-query matrix decode (`attention_decode*` with MATRIX = 1). A
// threadgroup's query heads are the rows of 8-row simdgroup-matrix blocks
// (ROWS = its rows' heads rounded up to 8, padded with zero queries), so each
// staged K/V tile serves every head through fragment products instead of one
// cross-lane reduction per (head, key). A kv head's G query heads split into
// head groups of GROUP = min(HEADS, G) heads from `head_base`, each its own
// threadgroup, so the matrix rows and their threadgroup memory follow the
// group, not G. Threadgroup (kv head and head group, partition, row tile)
// and the partitions' grid are `decode_output`'s.
//
// A row's key sequence is its visible keys (spans in order, then its fresh
// span), then with PICKS > 0 (one row a tile) its PICKS index-list picks:
// row indices into the source's one plane (`decode_picks`), each read as key
// and value, -1 none. It is cut into KEYS-key tiles at multiples of KEYS
// (the picks' tiles after the visible keys', each KEYS picks, the picks that
// name a row gathered in order into one tile, `tile_rows`), and the tiles
// into chunks of SPAN keys: partition p holds the chunks p mod PARTS, and a
// partition's teams split each chunk's tiles. One rule serves a tile of
// every width, so a row's reduction order is its own.
//
// A simdgroup's output covers every row block over one slice of WC = W /
// COLS columns, COLS the fewest slices keeping that to at most 128 columns
// (the register budget measured on M4). Simdgroups form TEAMS = SIMDS / COLS
// teams, one simdgroup per slice; a team scans a contiguous run of whole
// tiles of each chunk. Each member stages its slice of every K/V tile
// into its own region (historical tiles through the history policy, fresh
// tiles prepared in place) and forms partial scores over its slice; with
// several slices the team (then the whole threadgroup) sums the partial
// scores in slice order through threadgroup memory, so every member holds the
// same scores and softmax state, and accumulates P.V into its own columns.
// Scores, the softmax state and the outputs are F32; queries, keys,
// probabilities and values enter their products as History::KeyOperand.
// The teams' states merge in team order into the
// partition's partials and statistics, the layout `decode_output` merges.
// ---------------------------------------------------------------------------

// An index-list key source of decode rows (`attention_decode`'s KS > 0):
// each row's picks `rows` ([M][PICKS], -1 none) index the rows of `selected`
// (a slab table of `rows_per_slab` rows a slab, [TS][KV][W] activations).
struct decode_picks {
    device const int *rows;
    device const ulong *selected;
    ulong rows_per_slab;
};

// The picked rows as a dense history plane (key and value alike): rows of
// `selected`, read as the activation element.
template <uint PICKS>
inline dense_history picks_plane(decode_picks picks) {
    // The `PICKS == 0 ||` term makes the assert depend on PICKS, so an entry
    // without picks, which binds no `selected` (`KERNEL_SELECTED`, defined by
    // the entries with picks), never evaluates it.
    static_assert(PICKS == 0 || ELEMENT_KIND(KERNEL_SELECTED) == ELEMENT_KIND(KERNEL_A),
        "the picked rows read as the activation element");
    return dense_history{picks.selected, picks.selected, picks.rows_per_slab};
}

// The position of set bit `n` (from 0) of `mask` when it holds more than n;
// otherwise some position below 32.
inline uint set_bit_position(uint mask, uint n) {
    uint position = 0;
    ATTENTION_UNROLL
    for (uint width = 16; width > 0; width /= 2) {
        const uint low = metal::popcount(mask & ((1u << width) - 1u));
        if (n >= low) {
            n -= low;
            mask >>= width;
            position += width;
        }
    }
    return position;
}

// A single decode row's visible keys [first, last) in tiles of `keys`
// consecutive keys of its key sequence (its visible spans in order, then its
// fresh span), cut at first + i * keys whatever the keys' sources: a key's
// tile, and so the row's reduction order, depends on its position alone,
// never on which keys are still fresh (how many rows share the launch) or
// where its spans and slabs fall. A tile holds its history keys first, key
// k's row held by lane k (`tile_rows`; one run's as contiguous rows), then
// its fresh keys, which follow every history key. So a selected read's runs
// of a few keys (QSA's 4-key blocks) fill whole tiles too. A tile lies in
// the row's own intervals: nothing in it is masked. The walk holds only its
// place; each call names the row's span tables, which its caller holds.
// Every lane of a simdgroup calls it together.
struct gather_walk {
    uint fresh_offset;
    uint last;
    uint keys;
    // Span `span` (`interval`, `length` keys at key offset `offset`), its
    // part [position, end) of the range still to tile.
    ulong span;
    uint offset;
    uint length;
    int lo;
    uint position;
    uint end;
    uint first;
    bool opened;

    static inline gather_walk at(device const int *visible, device const int *fresh, ulong row, ulong spans,
        uint total, uint first, uint last, uint keys, uint lane) {
        const span_start start = form_locate(visible, fresh, row, spans, total, first, lane);
        return gather_walk{start.fresh_offset, last, keys, start.span, start.offset, 0, 0, 0, 0, first, false};
    }

    // The next tile of the range: its key count (0 past the range), its
    // history keys' rows (`held`, the tile's first held.count keys) and its
    // fresh keys [fresh_token, fresh_token + fresh_count), the rest.
    inline uint next(device const int *visible, device const int *fresh, ulong row, ulong spans,
        thread tile_rows &held, thread int &fresh_token, thread uint &fresh_count, uint lane) {
        uint filled = 0;
        int held_row = 0;
        // The tile's first history key's row and its runs: a tile of one
        // run loads as contiguous rows.
        int start = 0;
        uint runs = 0;
        fresh_token = 0;
        fresh_count = 0;
        for (;;) {
            while (position >= end && span <= spans && (!opened || offset + length < last)) {
                if (opened) {
                    offset += length;
                    span = offset == fresh_offset ? spans : span + 1;
                    if (span > spans)
                        break;
                }
                opened = true;
                const key_span keys = form_span(visible, fresh, row, spans, span);
                lo = keys.lo;
                length = uint(metal::max(keys.hi - keys.lo, 0));
                position = metal::max(first, offset);
                end = metal::min(last, offset + length);
            }
            if (position >= end)
                break;
            const int at = lo + int(position - offset);
            const uint taken = metal::min(keys - filled, end - position);
            filled += taken;
            position += taken;
            if (span == spans) {
                // The fresh span is the sequence's last: the tile ends here.
                fresh_token = at;
                fresh_count = taken;
                break;
            }
            if (lane >= filled - taken && lane < filled)
                held_row = at + int(lane - (filled - taken));
            if (runs == 0)
                start = at;
            ++runs;
            if (filled == keys)
                break;
        }
        const uint history = filled - fresh_count;
        held = runs <= 1 ? tile_rows::contiguous(start, history) : tile_rows{0, held_row, history, true};
        return filled;
    }
};

// One 8-row block's online softmax over a tile of KB 8-key score fragments
// (this lane's row `fm`'s two columns `fn`, `fn + 1` of each): scores scaled
// by `scale`, key columns past `count` and keys outside the row's own
// interval [own_lo, own_hi) (key j of the tile at position token + j)
// masked; the row's running maximum and denominator updated and its
// probabilities formed (entering the P.V product as ProbOperand, summed in F32).
// Returns the factor the row's outputs are rescaled by before this tile's
// P.V.
template <uint KB, class ProbOperand>
inline float tile_softmax(thread simdgroup_matrix<float, 8, 8> (&scores)[KB],
    thread simdgroup_matrix<ProbOperand, 8, 8> (&probabilities)[KB], thread float &maximum, thread float &denominator,
    float scale, int token, uint count, int own_lo, int own_hi, uint fn) {
    float tile_maximum = -INFINITY;
    ATTENTION_UNROLL
    for (uint j = 0; j < KB; ++j) {
        ATTENTION_UNROLL
        for (uint e = 0; e < 2; ++e) {
            float s = scores[j].thread_elements()[e] * scale;
            const int position = token + int(j * 8 + fn + e);
            if (j * 8 + fn + e >= count || position < own_lo || position >= own_hi)
                s = -INFINITY;
            scores[j].thread_elements()[e] = s;
            tile_maximum = metal::max(tile_maximum, s);
        }
    }
    tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(1)));
    tile_maximum = metal::max(tile_maximum, simd_shuffle_xor(tile_maximum, ushort(8)));
    // A tile that raises no maximum carries the state by exactly 1, an empty
    // state by 0, and a masked key's probability is exactly 0: selected, not left to
    // fast::exp2's values at 0 and -inf, so a tile holding none of a row's
    // keys leaves its state as it is.
    const float next = metal::max(maximum, tile_maximum);
    const float carry = tile_maximum <= maximum ? 1.0f
        : maximum > -INFINITY                   ? metal::fast::exp2(maximum - next)
                                                : 0.0f;
    float tile_sum = 0.0f;
    ATTENTION_UNROLL
    for (uint j = 0; j < KB; ++j) {
        ATTENTION_UNROLL
        for (uint e = 0; e < 2; ++e) {
            const float s = scores[j].thread_elements()[e];
            const float p = s > -INFINITY ? metal::fast::exp2(s - next) : 0.0f;
            probabilities[j].thread_elements()[e] = ProbOperand(p);
            tile_sum += p;
        }
    }
    tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
    tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
    denominator = metal::fma(denominator, carry, tile_sum);
    maximum = next;
    return carry;
}

// Fresh rows [first, first + count) of the launch (keys when KEY, else
// values), columns [col0, col0 + WC), prepared into rows [skip, skip +
// count) of a simdgroup's tile region of pitch PITCH, its rows from skip +
// count to KEYS zero; rows below `skip` (a tile's history keys) are not
// written. Each is prepared (`fresh_row`) and made what history holds of it
// (`History::held`), as it is appended. The whole simdgroup calls it.
template <bool KEY, uint KEYS, uint WC, uint PITCH, class History, class Operand>
inline void decode_matrix_fresh(threadgroup Operand *region, device const Scalar *key,
    device const Scalar *value, device const float *key_norm, device const float *value_norm,
    device const int *coordinates, device const int *rotary_components, device const float *rotary_frequencies,
    device const float *rotary_amplitudes, int first, uint count, uint kv_head, uint col0, float epsilon,
    rounding::Rounding key_rounding, uint lane, uint skip = 0) {
    constexpr uint E = ATTENTION_E;
    for (uint k = skip; k < KEYS; ++k) {
        float x[E];
        if (k - skip < count) {
            const ulong token = ulong(first) + (k - skip);
            fresh_row<KEY>(key, value, key_norm, value_norm, coordinates, rotary_components, rotary_frequencies,
                rotary_amplitudes, token, kv_head, epsilon, key_rounding, lane, x);
            History::template held<KEY || ATTENTION_STORED_KEY>(x, lane);
        } else {
            ATTENTION_UNROLL
            for (uint i = 0; i < E; ++i)
                x[i] = 0.0f;
        }
        ATTENTION_UNROLL
        for (uint i = 0; i < E; ++i) {
            const uint column = lane * E + i;
            if (column >= col0 && column < col0 + WC)
                region[k * PITCH + column - col0] = prefill_operand<Operand>(x[i]);
        }
    }
}

// Shared-memory bytes of the multi-row packed/banded decode form
// (`attention_decode_partial_multi` and `attention_decode_k8v4_partial_multi`),
// matching `MULTI_SHARED` / `max(4 * 8 * W * 2, KEYS * W * 4) + 64` in
// `attention.seismic`.
constexpr uint decode_multi_shared(uint keys, bool banded) {
    const uint query_bytes = 4u * 8u * ATTENTION_W * 2u;
    const uint work_bytes = keys * ATTENTION_W * 4u + (banded ? 2u * 8u * 8u * keys * 4u : 0u);
    return (query_bytes > work_bytes ? query_bytes : work_bytes) + 64u;
}

// Threadgroup memory: the prepared queries [ROWS][W] (key operands); then the
// simdgroups' tile regions [SIMDS][KEYS][WC + 8] (2-byte operands) and, with
// several slices, the double-buffered partial scores [2][COLS][ROWS][KEYS]
// (F32), which the merged output [ROWS][W] (F32) aliases after the key loop;
// then the team states [TEAMS][ROWS][2] (F32). The contract's shared bytes
// are this sum. Fresh keys are rounded by `key_rounding`.
template <uint SIMDS, uint KEYS, uint SPAN, uint PARTS, uint TOKENS, uint HEAD_BAND = 0,
    uint HEADS = ATTENTION_QUERY_GROUP, uint PICKS = 0, class History>
inline void decode_matrix(History history, device const Scalar *query, device const Scalar *key,
    device const Scalar *value, device const float *query_norm, device const float *key_norm,
    device const float *value_norm, device const int *rotary_components, device const float *rotary_frequencies,
    device const float *rotary_amplitudes, device const int *coordinates, device const int *visible,
    device const int *fresh, device float *partials, device float *statistics, threadgroup uchar *shared,
    ulong R, ulong rows, float epsilon, float scale, uint kv_head, uint partition, ulong tile,
    uint thread_index, uint simd, uint lane, uint head_base = 0, decode_picks picks = decode_picks{},
    rounding::Rounding key_rounding = rounding::none()) {
    typedef typename History::KeyOperand KeyOperand;
    constexpr uint W = ATTENTION_W;
    constexpr uint E = ATTENTION_E;
    constexpr uint KV = SEISMIC_DIM_KV;
    constexpr uint G = ATTENTION_QUERY_GROUP;
    // The threadgroup's query heads: GROUP heads of its kv head from
    // `head_base` (a whole number of groups make up G).
    constexpr uint GROUP = HEADS < G ? HEADS : G;
    static_assert(G % GROUP == 0, "head groups are equal and cover the query group");
    static_assert(PICKS == 0 || !History::AFFINE, "an index-list source is a dense entry's");
    // Head bands own at most eight global heads and two token rows. Two
    // column slices per token reduce register-resident Q/O fragments; the
    // score exchange lives after both K/V regions, never over their bytes.
    // The original packed form: one simdgroup per token owns up to eight heads, padded to
    // eight matrix rows over the whole head width, with no score exchange;
    // the four tokens share each
    // tile's K and V, decoded once into separate regions.
    constexpr uint STAGE_TOKENS = TOKENS > 4 ? 4 : TOKENS;
    constexpr uint PACKED_QUERY_BYTES = STAGE_TOKENS * 8 * W * 2;
    constexpr uint PACKED_TILE_BYTES = KEYS * W * 4;
    constexpr uint PACKED_SHARED_BYTES =
        (PACKED_QUERY_BYTES > PACKED_TILE_BYTES ? PACKED_QUERY_BYTES : PACKED_TILE_BYTES) + 8 * 8;
    constexpr bool BANDED = History::AFFINE && HEAD_BAND == 8
        && ((TOKENS == 2 && SIMDS == 4) || (TOKENS == 4 && SIMDS == 8));
    constexpr bool PACKED_BAND = (History::AFFINE || HEAD_BAND == 8) && (TOKENS == 4 || TOKENS == 8) && SIMDS == TOKENS
        && (HEAD_BAND == 8 || G <= 8) && (W == 64 || W == 128 || W == 256)
        && (KEYS % SIMDS == 0) && PACKED_SHARED_BYTES <= uint(SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP);
    constexpr bool PACKED = BANDED || PACKED_BAND;
    static_assert(PICKS == 0 || !PACKED, "an index-list source uses the unpacked matrix form");
    static_assert(HEAD_BAND == 0 || BANDED || PACKED_BAND,
        "head bands own two tokens with two column slices or four/eight packed tokens");
    static_assert(GROUP == G || !PACKED, "packed tokens hold their kv head's whole group");
    // Unpacked matrix rows are the tile's TOKENS x GROUP (token-major,
    // head-minor), padded to whole 8-row blocks; a block's columns split into
    // COLS slices of at most 128 (the register budget measured on M4).
    constexpr uint ROWS = PACKED ? 8 : (TOKENS * GROUP + 7) / 8 * 8;
    constexpr uint QUERY_ROWS = PACKED ? TOKENS * ROWS : ROWS;
    constexpr uint RB = ROWS / 8;
    constexpr uint COLS = BANDED ? 2 : PACKED ? 1 : (RB * W > 128 ? RB * W / 128 : 1);
    constexpr uint TEAMS = PACKED ? 1 : SIMDS / COLS;
    constexpr bool DIRECT = (History::AFFINE || PACKED) && TEAMS == 1;
    constexpr uint WC = W / COLS;
    constexpr uint PITCH = PACKED ? W : (DIRECT ? WC : WC + 8);
    constexpr uint DB = WC / 8;
    constexpr uint KB = KEYS / 8;
    constexpr uint TILE_BYTES = (PACKED ? 1 : SIMDS) * KEYS * PITCH * 2;
    constexpr uint EXCHANGE_BYTES = COLS > 1 ? 2 * SIMDS * ROWS * KEYS * 4 : 0;
    constexpr uint MERGED_BYTES = ROWS * W * 4;
    static_assert(!BANDED || (W >= 64 && W <= 512 && W % 64 == 0),
        "head-band columns are whole 32-column codec groups");
    constexpr uint BAND_WORK_BYTES = KEYS * W * 4 + EXCHANGE_BYTES;
    static_assert(!BANDED || ((PACKED_QUERY_BYTES > BAND_WORK_BYTES
        ? PACKED_QUERY_BYTES : BAND_WORK_BYTES) + 64 <= uint(SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP)),
        "head-band query staging and nonaliasing exchange fit shared memory");
    static_assert(sizeof(KeyOperand) == 2, "tile regions hold 2-byte operands");
    static_assert(KEYS % 8 == 0, "a key tile is whole 8-key fragments");
    static_assert(W % COLS == 0 && WC % 32 == 0, "column slices are whole code groups");
    static_assert(SIMDS % COLS == 0, "teams are whole sets of column slices");

    // The tile's rows [row0, row0 + TOKENS) below the launch's `rows`, and the
    // keys each sees.
    const ulong row0 = tile * TOKENS;
    uint totals[TOKENS];
    for (uint t = 0; t < TOKENS; ++t)
        totals[t] = row0 + t < rows ? form_total(visible, fresh, row0 + t, R, lane) : 0;
    // A row tile's partitions follow a grid of key positions: each row's
    // visible keys then its picks, in tiles of KEYS at multiples of KEYS;
    // partition p holds the contiguous run [p run, (p + 1) run) of a row's
    // tiles, run = partition_span(tiles, SPAN / KEYS, PARTS) (`decode_active`,
    // the walk below), so a row's keys are reduced in the same order whatever
    // its tile holds. A partition no row's run reaches publishes nothing.
    static_assert(SPAN % KEYS == 0, "a partition's floor is whole key tiles");
    constexpr uint FLOOR = SPAN / KEYS;
    constexpr uint PICK_TILES = (PICKS + KEYS - 1) / KEYS;
    auto tiles_of = [&](uint keys) { return (keys + KEYS - 1) / KEYS + PICK_TILES; };
    uint reached = 0;
    for (uint t = 0; t < TOKENS; ++t)
        if (row0 + t < rows)
            reached = metal::max(reached, decode_active(tiles_of(totals[t]), FLOOR, PARTS));
    if (partition >= reached)
        return;
    const uint team = simd / COLS;
    const uint scan_team = PACKED ? 0 : team;
    const uint slice = simd % COLS;
    const uint col0 = slice * WC;

    threadgroup KeyOperand *queries = reinterpret_cast<threadgroup KeyOperand *>(shared);
    threadgroup uchar *middle = shared + (PACKED ? 0 : QUERY_ROWS * W * sizeof(KeyOperand));
    threadgroup KeyOperand *key_region = reinterpret_cast<threadgroup KeyOperand *>(middle)
        + (PACKED ? 0 : simd) * KEYS * PITCH;
    threadgroup KeyOperand *value_region = key_region + (PACKED ? KEYS * PITCH : 0);
    threadgroup float *exchange = reinterpret_cast<threadgroup float *>(BANDED ? middle + KEYS * W * 4 : DIRECT ? middle : middle + TILE_BYTES);
    threadgroup float *merged = reinterpret_cast<threadgroup float *>(middle);
    constexpr uint WORK_BYTES = BANDED ? KEYS * W * 4 + EXCHANGE_BYTES : DIRECT
        ? (TILE_BYTES > EXCHANGE_BYTES ? TILE_BYTES : EXCHANGE_BYTES)
        : (TILE_BYTES + EXCHANGE_BYTES > MERGED_BYTES ? TILE_BYTES + EXCHANGE_BYTES : MERGED_BYTES);
    threadgroup float *states = reinterpret_cast<threadgroup float *>(middle + WORK_BYTES);

    // Packed tokens pad their query heads to eight matrix rows and keep their
    // query fragments in registers (staged in batches of at most STAGE_TOKENS
    // so shared memory stays bounded for TOKENS = 8) so the shared query tile
    // can be reused by the decoded K/V tile and score exchange. Other forms
    // use matrix row i for row row0 + i / GROUP, head head_base + i % GROUP.
    // Queries are rotary-prepared and rounded to the activation dtype (as the
    // contract publishes them); padding rows are zero.
    simdgroup_matrix<KeyOperand, 8, 8> prepared_query[DB];
    if constexpr (PACKED) {
        for (uint batch = 0; batch < TOKENS; batch += STAGE_TOKENS) {
            if (team >= batch && team < batch + STAGE_TOKENS) {
                for (uint g = 0; g < ROWS; ++g) {
                    float x[E];
                    const ulong row = row0 + team;
                    const uint head = head_base + g;
                    if (head < G && row < rows) {
                        head_rotary<ATTENTION_QUERY_NORM>(
                            query + (row * KV * G + kv_head * G + head) * ATTENTION_QUERY_STRIDE, query_norm,
                            coordinates + row * 4, rotary_components, rotary_frequencies, rotary_amplitudes, epsilon,
                            lane, x);
                    } else {
                        ATTENTION_UNROLL
                        for (uint i = 0; i < E; ++i)
                            x[i] = 0.0f;
                    }
                    ATTENTION_UNROLL
                    for (uint i = 0; i < E; ++i)
                        if (slice == 0)
                            queries[((team - batch) * ROWS + g) * W + lane * E + i] =
                                prefill_operand<KeyOperand>(activation::Act::round(x[i]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (team >= batch && team < batch + STAGE_TOKENS) {
                ATTENTION_UNROLL
                for (uint d = 0; d < DB; ++d)
                    simdgroup_load(prepared_query[d], queries + (team - batch) * ROWS * W + col0 + d * 8, W);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint g = simd; g < ROWS; g += SIMDS) {
            float x[E];
            const ulong row = row0 + g / GROUP;
            const uint head = head_base + g % GROUP;
            if (head < G && g < TOKENS * GROUP && row < rows) {
                head_rotary<ATTENTION_QUERY_NORM>(query + (row * KV * G + kv_head * G + head) * ATTENTION_QUERY_STRIDE,
                    query_norm, coordinates + row * 4, rotary_components, rotary_frequencies, rotary_amplitudes,
                    epsilon, lane, x);
            } else {
                ATTENTION_UNROLL
                for (uint i = 0; i < E; ++i)
                    x[i] = 0.0f;
            }
            ATTENTION_UNROLL
            for (uint i = 0; i < E; ++i)
                queries[g * W + lane * E + i] = prefill_operand<KeyOperand>(activation::Act::round(x[i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_matrix<float, 8, 8> output[RB][DB];
    float maximum[RB];
    float denominator[RB];
    ATTENTION_UNROLL
    for (uint b = 0; b < RB; ++b) {
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d)
            output[b][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        maximum[b] = -INFINITY;
        denominator[b] = 0.0f;
    }

    // Fragment coordinates: this lane holds row `fm`, columns `fn`, `fn + 1`.
    const uint quad = lane / 4;
    const uint fm = (quad & 4) + ((lane / 2) % 4);
    const uint fn = (quad & 2) * 2 + (lane % 2) * 2;

    // A row tile's walk (below): the key count of this lane's row in each of
    // its row blocks, the positions a masked tile keeps of it (none for a
    // padding row, or a row the walk does not attend). `pick_own` holds KEYS
    // for rows attended by the current walk (0 otherwise) so pick tiles still
    // attend even when a row's visible count is zero.
    int own[RB];
    int pick_own[RB];

    uint parity = 0;

    // One KEYS-key tile of `count` keys at key position `position`: history
    // (rows `history_rows` of `source`, then `fresh_count` fresh keys from
    // `fresh_token`) or wholly fresh (from `token`): scores, their exchange
    // between a team's slices, the online softmax and O += P V. In a row
    // tile's walk (`masked`), each row's positions at or past its total, and
    // every position of a row the walk does not attend, are masked. A tile
    // that is not `live` (an exhausted team's round) only takes the exchange
    // barrier.
    //
    // Stage a packed tile: each simdgroup decodes its stripe of the tile's
    // keys and values. A tile's history keys are its first `held.count`
    // (none when not `historical`), its fresh keys the rest, from
    // `fresh_token` (`token` for a wholly fresh tile).
    auto stage_packed = [&](bool historical, int token, uint count, tile_rows held, int fresh_token) {
        constexpr uint STRIPE = PACKED ? KEYS / SIMDS : 1;
        typename History::template decode_tile<STRIPE, PACKED ? W : WC> stripe;
        const uint offset = simd * STRIPE;
        const uint available = count > offset ? metal::min(uint(STRIPE), count - offset) : 0;
        const uint history_keys = historical ? held.count : 0;
        const uint stripe_history = history_keys > offset ? metal::min(available, history_keys - offset) : 0;
        const uint stripe_fresh = available - stripe_history;
        const int fresh_first = (historical ? fresh_token : token) + int(offset + stripe_history - history_keys);
        threadgroup KeyOperand *stripe_key = key_region + offset * PITCH;
        threadgroup KeyOperand *stripe_value = value_region + offset * PITCH;
        // The stripe's history rows: key k of the stripe is the tile's key
        // offset + k (a gathered tile's rows are held by their lanes).
        const int shifted = simd_shuffle(held.row, ushort((offset + lane) % 32));
        const tile_rows rows = held.gathered ? tile_rows{0, shifted, stripe_history, true}
                                             : tile_rows::contiguous(held.first + int(offset), stripe_history);
        history.load_tile(stripe, rows, kv_head, 0, lane);
        stripe.store_key_direct(stripe_key, lane);
        stripe.store_value_direct(stripe_value, lane);
        if (stripe_fresh > 0) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            decode_matrix_fresh<true, STRIPE, W, PITCH, History>(stripe_key, key, value, key_norm, value_norm,
                coordinates, rotary_components, rotary_frequencies, rotary_amplitudes, fresh_first, stripe_fresh,
                kv_head, 0, epsilon, key_rounding, lane, stripe_history);
            decode_matrix_fresh<false, STRIPE, W, PITCH, History>(stripe_value, key, value, key_norm, value_norm,
                coordinates, rotary_components, rotary_frequencies, rotary_amplitudes, fresh_first, stripe_fresh,
                kv_head, 0, epsilon, key_rounding, lane, stripe_history);
        }
    };

    // Absorb a tile whose keys and values are in `keys` and `values` (a
    // packed tile was staged by `stage_packed`; other tiles are staged
    // here).
    auto absorb_tile = [&](bool live, bool historical, int position, bool masked, int token, uint count,
                           History source, tile_rows history_rows, threadgroup KeyOperand *keys,
                           threadgroup KeyOperand *values, int fresh_token, uint fresh_count,
                           bool is_picks = false) {
        typename History::template decode_tile<KEYS, WC> tile;
        simdgroup_matrix<float, 8, 8> scores[RB][KB];
        if (live) {
            if (!PACKED) {
                if (historical) {
                    source.load_tile(tile, history_rows, kv_head, col0, lane);
                    if (DIRECT)
                        tile.store_key_direct(key_region, lane);
                    else
                        tile.store_key(key_region, lane);
                    // A gathered tile's fresh keys follow its history keys.
                    if (fresh_count > 0) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        decode_matrix_fresh<true, KEYS, WC, PITCH, History>(key_region, key, value, key_norm,
                            value_norm, coordinates, rotary_components, rotary_frequencies, rotary_amplitudes,
                            fresh_token, fresh_count, kv_head, col0, epsilon, key_rounding, lane, history_rows.count);
                    }
                } else {
                    decode_matrix_fresh<true, KEYS, WC, PITCH, History>(key_region, key, value, key_norm, value_norm,
                        coordinates, rotary_components, rotary_frequencies, rotary_amplitudes, token, count, kv_head,
                        col0, epsilon, key_rounding, lane);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            ATTENTION_UNROLL
            for (uint b = 0; b < RB; ++b) {
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j)
                    scores[b][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            ATTENTION_UNROLL
            for (uint d = 0; d < DB; ++d) {
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j) {
                    simdgroup_matrix<KeyOperand, 8, 8> k;
                    simdgroup_load(k, keys + j * 8 * PITCH + (PACKED ? col0 : 0) + d * 8, PITCH,
                        ulong2(0, 0), true);
                    ATTENTION_UNROLL
                    for (uint b = 0; b < RB; ++b) {
                        if (PACKED)
                            simdgroup_multiply_accumulate(scores[b][j], prepared_query[d], k, scores[b][j]);
                        else {
                            simdgroup_matrix<KeyOperand, 8, 8> q;
                            simdgroup_load(q, queries + b * 8 * W + col0 + d * 8, W);
                            simdgroup_multiply_accumulate(scores[b][j], q, k, scores[b][j]);
                        }
                    }
                }
            }
        }
        if (DIRECT && !PACKED && live)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        if (COLS > 1) {
            // Every member publishes its partial scores, then sums all
            // slices' in slice order, so the team's scores are identical.
            threadgroup float *published = exchange + (team * 2 + parity) * COLS * ROWS * KEYS;
            if (live) {
                ATTENTION_UNROLL
                for (uint b = 0; b < RB; ++b) {
                    ATTENTION_UNROLL
                    for (uint j = 0; j < KB; ++j)
                        simdgroup_store(scores[b][j], published + ((slice * RB + b) * KB + j) * 64, 8);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                ATTENTION_UNROLL
                for (uint b = 0; b < RB; ++b) {
                    ATTENTION_UNROLL
                    for (uint j = 0; j < KB; ++j) {
                        simdgroup_load(scores[b][j], published + (b * KB + j) * 64, 8);
                        for (uint other = 1; other < COLS; ++other) {
                            simdgroup_matrix<float, 8, 8> part;
                            simdgroup_load(part, published + ((other * RB + b) * KB + j) * 64, 8);
                            scores[b][j].thread_elements()[0] += part.thread_elements()[0];
                            scores[b][j].thread_elements()[1] += part.thread_elements()[1];
                        }
                    }
                }
            }
            parity ^= 1;
        }
        if (live) {
            // Online softmax per row block; key columns past `count`, and a
            // row's keys outside its own interval, are masked. Probabilities
            // enter the P.V product as KeyOperand; the denominator sums them in F32.
            simdgroup_matrix<KeyOperand, 8, 8> probabilities[RB][KB];
            ATTENTION_UNROLL
            for (uint b = 0; b < RB; ++b) {
                // This lane's row of the block: in a row tile, its own key
                // positions (those below its total, in the rows the walk
                // attends).
                const int own_lo = masked ? 0 : int(0x80000000);
                const int own_hi = masked ? (is_picks ? pick_own[b] : own[b]) : 0x7fffffff;
                const float carry = tile_softmax<KB, KeyOperand>(scores[b], probabilities[b], maximum[b],
                    denominator[b], scale, position, count, own_lo, own_hi, fn);
                ATTENTION_UNROLL
                for (uint d = 0; d < DB; ++d) {
                    output[b][d].thread_elements()[0] *= carry;
                    output[b][d].thread_elements()[1] *= carry;
                }
            }

            // The packed tile staged its values with its keys.
            if (!PACKED) {
                if (DIRECT && COLS > 1)
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                else
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                if (historical) {
                    if (DIRECT)
                        tile.store_value_direct(value_region, lane);
                    else
                        tile.store_value(value_region, lane);
                    if (fresh_count > 0) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        decode_matrix_fresh<false, KEYS, WC, PITCH, History>(value_region, key, value, key_norm,
                            value_norm, coordinates, rotary_components, rotary_frequencies, rotary_amplitudes,
                            fresh_token, fresh_count, kv_head, col0, epsilon, key_rounding, lane, history_rows.count);
                    }
                } else
                    decode_matrix_fresh<false, KEYS, WC, PITCH, History>(value_region, key, value, key_norm, value_norm,
                        coordinates, rotary_components, rotary_frequencies, rotary_amplitudes, token, count, kv_head,
                        col0, epsilon, key_rounding, lane);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            ATTENTION_UNROLL
            for (uint d = 0; d < DB; ++d) {
                ATTENTION_UNROLL
                for (uint j = 0; j < KB; ++j) {
                    simdgroup_matrix<KeyOperand, 8, 8> v;
                    simdgroup_load(v, values + j * 8 * PITCH + (PACKED ? col0 : 0) + d * 8, PITCH);
                    ATTENTION_UNROLL
                    for (uint b = 0; b < RB; ++b)
                        simdgroup_multiply_accumulate(output[b][d], probabilities[b][j], v, output[b][d]);
                }
            }
            if (!PACKED)
                simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    };

    // A packed tile is staged by the whole threadgroup, then absorbed; the
    // barrier after P.V frees the regions for the next tile.
    auto visit = [&](bool historical, int position, bool masked, int token, uint count, tile_rows history_rows,
                     int fresh_token, uint fresh_count) {
        if (PACKED) {
            stage_packed(historical, token, count, history_rows, fresh_token);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        absorb_tile(true, historical, position, masked, token, count, history, history_rows, key_region,
            value_region, fresh_token, fresh_count);
        if (PACKED)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    // The walk of the grid of key positions: the partition's run of a row's
    // tiles in order, KEYS-key tiles at multiples of KEYS, team t taking the
    // run's tiles [t share, (t + 1) share), share = ceil(run / TEAMS), so a
    // team's tiles are contiguous, those inside the row's first visible span addressed
    // directly and the walk of the others located once. After the row's visible
    // tiles come its picks', KEYS picks a tile (one row a tile): the tile's
    // picks that name a row gathered in order into one tile of the source's
    // plane, a tile naming none skipped. Rows whose key sequences are
    // prefixes of the longest's (a verify block's) share each tile, one load
    // for all, each row's positions past its total masked; otherwise the rows
    // walk the grid in turn, the others masked. Which keys a row reduces, in
    // which tile, team and partition and in what order, is thus set by their
    // positions alone, whatever rows share its tile: a tile holding none of a
    // row's positions leaves its state as it is (a carry of exactly 1, no
    // probability). A shared tile below every row's total masks nothing, and
    // is absorbed unmasked. Teams that exchange scores take the same rounds,
    // an exhausted team's round only its barrier.
    uint lead = 0;
    uint least = totals[0];
    for (uint t = 1; t < TOKENS; ++t) {
        if (totals[t] > totals[lead])
            lead = t;
        if (row0 + t < rows)
            least = metal::min(least, totals[t]);
    }
    // Rows share the lead's tiles only where their runs are its run and there
    // are no per-row picks (or only one token in the tile).
    auto run_of = [&](uint t) { return partition_span(tiles_of(totals[t]), FLOOR, PARTS); };
    bool whole = (PICKS == 0 || TOKENS == 1);
    for (uint t = 0; t < TOKENS; ++t)
        if (t != lead && row0 + t < rows)
            whole = whole && run_of(t) == run_of(lead) && form_prefix(visible, fresh, row0 + t, row0 + lead, R, lane);
    const uint walked_end = whole ? lead + 1 : uint(metal::min(ulong(TOKENS), rows - row0));
    for (uint walked = whole ? lead : 0; walked < walked_end; ++walked) {
        ATTENTION_UNROLL
        for (uint b = 0; b < RB; ++b) {
            const uint r = (PACKED ? team * GROUP + head_base : 0) + b * 8 + fm;
            const uint t = PACKED ? team : r / GROUP;
            const bool active = (!PACKED || head_base + b * 8 + fm < G) && r < TOKENS * GROUP && row0 + t < rows
                && (whole || t == walked);
            own[b] = active ? int(totals[t]) : 0;
            pick_own[b] = active ? int(KEYS) : 0;
        }
        const ulong walked_row = row0 + walked;
        const uint walked_keys = totals[walked];
        const uint own_tiles = (walked_keys + KEYS - 1) / KEYS;
        const uint run = run_of(walked);
        const uint run_hi = metal::min(partition * run + run, own_tiles + PICK_TILES);
        const uint share = (run + TEAMS - 1) / TEAMS;
        const uint team_lo = partition * run + scan_team * share;
        // The tiles every team finds whole inside the row's first visible
        // span are history rows at a known offset: they take a loop whose
        // tile addresses are plain arithmetic (the same for every team, as
        // teams that exchange scores take the same rounds); the rest follow
        // one walk of the span tables, located at the first of them
        // (`gather_walk`).
        const key_span first_keys = R > 0 ? form_span(visible, fresh, walked_row, R, 0) : key_span{0, 0};
        const int first_lo = first_keys.lo;
        const uint first_len = uint(metal::max(first_keys.hi - first_keys.lo, 0));
        const uint direct_end = metal::min(first_len / KEYS, metal::min(run_hi, own_tiles));
        const uint last_team_lo = partition * run + (TEAMS - 1) * share;
        const uint direct_k = direct_end > last_team_lo ? metal::min(share, direct_end - last_team_lo) : 0;
        for (uint k = 0; k < direct_k; ++k) {
            const uint at = (team_lo + k) * KEYS;
            const tile_rows held = tile_rows::contiguous(first_lo + int(at), KEYS);
            const bool masked = !whole || at + KEYS > least;
            if (PACKED)
                visit(true, int(at), masked, 0, KEYS, held, 0, 0);
            else
                absorb_tile(true, true, int(at), masked, 0, KEYS, history, held, key_region, value_region, 0, 0);
        }
        gather_walk walk = gather_walk::at(visible, fresh, walked_row, R, walked_keys,
            metal::min((team_lo + direct_k) * KEYS, walked_keys), walked_keys, KEYS, lane);
        for (uint k = direct_k; k < share; ++k) {
            const uint tile_at = team_lo + k;
            const uint at = tile_at * KEYS;
            if constexpr (PICKS > 0) {
                if (tile_at >= own_tiles) {
                    const History plane = picks_plane<PICKS>(picks);
                    const uint index = (tile_at - own_tiles) * KEYS + lane;
                    const bool window = tile_at < run_hi && walked_row < rows;
                    const int picked = window && lane < KEYS && index < PICKS
                        ? (picks.rows + walked_row * PICKS)[index] : -1;
                    const uint named = uint(uint64_t(simd_ballot(picked >= 0)));
                    const uint count = metal::popcount(named);
                    const int held = simd_shuffle(picked, ushort(set_bit_position(named, lane)));
                    absorb_tile(count > 0, true, 0, TOKENS > 1, 0, count, plane, tile_rows{0, held, count, true},
                        key_region, value_region, 0, 0, true);
                    continue;
                }
            }
            const bool live = tile_at < run_hi && tile_at < own_tiles;
            bool historical = true;
            int token = 0;
            tile_rows held = tile_rows::contiguous(0, 0);
            int fresh_token = 0;
            uint fresh_count = 0;
            uint count = 0;
            if (live) {
                count = walk.next(visible, fresh, walked_row, R, held, fresh_token, fresh_count, lane);
                historical = held.count > 0;
                token = fresh_token;
                if (!historical)
                    fresh_count = 0;
            }
            const bool masked = !whole || at + KEYS > least;
            if (PACKED) {
                if (live)
                    visit(historical, int(at), masked, token, count, held, fresh_token, fresh_count);
            } else {
                absorb_tile(live, historical, int(at), masked, token, count, history, held, key_region,
                    value_region, fresh_token, fresh_count);
            }
        }
    }

    // One team already has the partition result. Stage each simdgroup's output
    // fragments through its own share of `middle` with `simdgroup_store` and
    // publish coalesced rows to `partials` (avoiding direct `thread_elements()`
    // scattered device stores, which intermittently drop upper-half-simdgroup
    // stores on Apple M5 Pro / Metal 4).
    if (DIRECT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint live_rows = uint(metal::min(ulong(TOKENS), rows - row0)) * GROUP;
        constexpr uint STAGE_BYTES = PACKED ? PACKED_TILE_BYTES : TILE_BYTES;
        constexpr uint PER_SIMD_FLOATS = STAGE_BYTES / (SIMDS * 4);
        constexpr uint CHUNK_DB = (PER_SIMD_FLOATS / 64) < DB ? (PER_SIMD_FLOATS / 64) : DB;
        static_assert(CHUNK_DB >= 1, "each simdgroup stages at least one 8x8 output tile");
        threadgroup float *stage = reinterpret_cast<threadgroup float *>(middle) + simd * (CHUNK_DB * 64);
        ATTENTION_UNROLL
        for (uint b = 0; b < RB; ++b) {
            ATTENTION_UNROLL
            for (uint d0 = 0; d0 < DB; d0 += CHUNK_DB) {
                const uint chunk = metal::min(CHUNK_DB, DB - d0);
                const uint chunk_cols = chunk * 8;
                ATTENTION_UNROLL
                for (uint dc = 0; dc < CHUNK_DB; ++dc) {
                    if (d0 + dc < DB)
                        simdgroup_store(output[b][d0 + dc], stage + dc * 8, chunk_cols);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r_off = 0; r_off < 8; ++r_off) {
                    const uint r = (PACKED ? team * GROUP + head_base : 0) + b * 8 + r_off;
                    if ((PACKED && (head_base + b * 8 + r_off >= G || row0 + team >= rows))
                        || (!PACKED && r >= live_rows))
                        continue;
                    const ulong output_row = row0 + (PACKED ? team : r / GROUP);
                    const uint output_head = head_base + (PACKED ? b * 8 + r_off : r % GROUP);
                    const ulong slot = (output_row * KV + kv_head) * G * PARTS + output_head * PARTS + partition;
                    device float *dst = partials + slot * W + col0 + d0 * 8;
                    threadgroup const float *src = stage + r_off * chunk_cols;
                    for (uint c = lane; c < chunk_cols; c += 32)
                        dst[c] = src[c];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (slice == 0) {
                if (fn == 0) {
                    stage[fm * 2] = maximum[b];
                    stage[fm * 2 + 1] = denominator[b];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8) {
                    const uint r = (PACKED ? team * GROUP + head_base : 0) + b * 8 + lane;
                    if (!((PACKED && (head_base + b * 8 + lane >= G || row0 + team >= rows))
                          || (!PACKED && r >= live_rows))) {
                        const ulong output_row = row0 + (PACKED ? team : r / GROUP);
                        const uint output_head = head_base + (PACKED ? b * 8 + lane : r % GROUP);
                        const ulong slot = (output_row * KV + kv_head) * G * PARTS + output_head * PARTS + partition;
                        statistics[slot * 2] = stage[lane * 2];
                        statistics[slot * 2 + 1] = stage[lane * 2 + 1];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Merge: each row's partition maximum over the teams that saw keys; the
    // teams' outputs, rescaled to it, accumulate in team order into the
    // merged rows (each member its own columns), which alias the idle tile
    // regions. A team's members hold the same state; its first member
    // publishes it.
    if (slice == 0 && fn == 0) {
        ATTENTION_UNROLL
        for (uint b = 0; b < RB; ++b) {
            states[(team * ROWS + b * 8 + fm) * 2] = maximum[b];
            states[(team * ROWS + b * 8 + fm) * 2 + 1] = denominator[b];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ATTENTION_UNROLL
    for (uint b = 0; b < RB; ++b) {
        float partition_maximum = -INFINITY;
        for (uint t = 0; t < TEAMS; ++t) {
            if (states[(t * ROWS + b * 8 + fm) * 2 + 1] > 0.0f)
                partition_maximum = metal::max(partition_maximum, states[(t * ROWS + b * 8 + fm) * 2]);
        }
        const float weight = denominator[b] > 0.0f ? metal::fast::exp2(maximum[b] - partition_maximum) : 0.0f;
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d) {
            output[b][d].thread_elements()[0] *= weight;
            output[b][d].thread_elements()[1] *= weight;
        }
    }
    for (uint t = 0; t < TEAMS; ++t) {
        if (team == t) {
            ATTENTION_UNROLL
            for (uint b = 0; b < RB; ++b) {
                ATTENTION_UNROLL
                for (uint d = 0; d < DB; ++d) {
                    threadgroup float *at = merged + b * 8 * W + col0 + d * 8;
                    if (t > 0) {
                        simdgroup_matrix<float, 8, 8> sum;
                        simdgroup_load(sum, at, W);
                        output[b][d].thread_elements()[0] += sum.thread_elements()[0];
                        output[b][d].thread_elements()[1] += sum.thread_elements()[1];
                    }
                    simdgroup_store(output[b][d], at, W);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Matrix row i is row row0 + i / GROUP, head head_base + i % GROUP: slot
    // ((row KV + kv) G + head) PARTS + partition, rows past the batch
    // skipped.
    const uint live_rows = uint(metal::min(ulong(TOKENS), rows - row0)) * GROUP;
    for (uint item = thread_index; item < live_rows * W; item += SIMDS * 32) {
        const uint r = item / W;
        const uint column = item % W;
        const ulong slot = ((row0 + r / GROUP) * KV + kv_head) * G * PARTS + (head_base + r % GROUP) * PARTS
            + partition;
        partials[slot * W + column] = merged[r * W + column];
    }
    for (uint r = thread_index; r < live_rows; r += SIMDS * 32) {
        const ulong slot = ((row0 + r / GROUP) * KV + kv_head) * G * PARTS + (head_base + r % GROUP) * PARTS
            + partition;
        float partition_maximum = -INFINITY;
        for (uint t = 0; t < TEAMS; ++t) {
            if (states[(t * ROWS + r) * 2 + 1] > 0.0f)
                partition_maximum = metal::max(partition_maximum, states[(t * ROWS + r) * 2]);
        }
        float total_denominator = 0.0f;
        for (uint t = 0; t < TEAMS; ++t) {
            const float d = states[(t * ROWS + r) * 2 + 1];
            if (d > 0.0f)
                total_denominator = metal::fma(d,
                    metal::fast::exp2(states[(t * ROWS + r) * 2] - partition_maximum), total_denominator);
        }
        statistics[slot * 2] = partition_maximum;
        statistics[slot * 2 + 1] = total_denominator;
    }
}

// ---------------------------------------------------------------------------
// Shared-tile matrix decode (`attention_decode` with MATRIX = 2): one
// threadgroup per (kv head, partition, row) holds all G query heads of its
// kv head, so each K/V tile is read from history once per partition, not
// once per head group. Its simdgroups are RB = ceil(G / 8) row blocks by
// COLS column slices (COLS as the matrix form's for one block: the fewest
// keeping a slice to at most 128 columns, the register budget measured on
// M4). Simdgroup (block, slice) holds its block's 8 query rows over its
// slice's WC = W / COLS columns in registers (prepared once, through
// threadgroup memory in rounds of whole blocks) and accumulates their
// outputs over the same columns. Limit: RB * COLS simdgroups, at most 32
// (1024 threads), so G * W <= 32768 for W >= 128.
//
// The whole threadgroup stages each tile once into one key tile and one
// value tile of all W columns, which every simdgroup reads: keys as the
// history's key operand, values as F16, both from the one loaded copy of a
// stored-key (VK = 1) or picked row. A tile's history loads are issued
// before the previous tile's products and held in registers until those
// products are done. Each simdgroup forms its block's partial scores over
// its slice; with COLS > 1 the block's slices sum them in slice order
// through threadgroup memory, so all hold the same scores and softmax state.
//
// The key sequence (the row's visible keys, gathered by `gather_walk`, then
// its PICKS picks in KEYS-pick windows, each window's picks that name a row
// gathered into one tile), the partitions and the partials and statistics
// published are the matrix form's at one row a tile, so `decode_output`
// merges either. With DIRECT (one partition: `attention_prefill`'s rows of
// a layer with picks, KS > 0, each its own threadgroup) the row publishes
// its finished output itself (`shared_result`), with no partials or merge.
// Threadgroup memory: the key tile [KEYS][W + 8] (key
// operands), the value tile [KEYS][W + 8] (F16), then with COLS > 1 the
// score exchange [COLS][RB][KEYS / 8][64] (F32); the prepared queries alias
// them. The contract's shared bytes are this sum. Fresh keys are rounded by
// `key_rounding`.
// The shared-tile form's simdgroups: ceil(G / 8) row blocks by its column
// slices (`decode_shared`).
constexpr uint shared_columns() {
    return ATTENTION_W > 128 ? ATTENTION_W / 128 : 1;
}
template <uint GROUP_HEADS = ATTENTION_QUERY_GROUP>
constexpr uint shared_simdgroups() {
    return (GROUP_HEADS + 7) / 8 * shared_columns();
}

// Where a single-partition shared-tile row publishes its finished output
// (`decode_shared` with DIRECT): the row's gates (`gate_logit` over `query`
// and `gate`), the heads' sinks and the result rows.
struct shared_result {
    device const Scalar *query;
    device const Scalar *gate;
    device const float *sinks;
    element::Out<activation::Act> result;
    bool softplus;
};

// A partitioned shared-tile row publishes partials, not results: it has no
// `shared_result`.
struct no_shared_result {};

template <uint KEYS, uint PICKS, uint SPAN, bool DIRECT = false, bool ROTATED = false,
    uint GROUP_HEADS = ATTENTION_QUERY_GROUP, typename History = dense_history>
inline void decode_shared(History history, device const Scalar *query, device const Scalar *key,
    device const Scalar *value, device const float *query_norm, device const float *key_norm,
    device const float *value_norm, device const int *rotary_components, device const float *rotary_frequencies,
    device const float *rotary_amplitudes, device const int *coordinates, device const int *visible,
    device const int *fresh, device float *partials, device float *statistics, threadgroup uchar *shared,
    ulong R, float epsilon, float scale, uint kv_head, uint partition, uint eff_parts, ulong row,
    uint thread_index, uint simd, uint lane, decode_picks picks, rounding::Rounding key_rounding,
    typename metal::conditional<DIRECT, shared_result, no_shared_result>::type direct = {},
    uint head_base = 0u) {
    typedef typename History::KeyOperand KeyOperand;
    constexpr uint W = ATTENTION_W;
    constexpr uint E = ATTENTION_E;
    constexpr uint KV = SEISMIC_DIM_KV;
    constexpr uint G = ATTENTION_QUERY_GROUP;
    constexpr uint RB = (GROUP_HEADS + 7) / 8;
    constexpr uint ROWS = RB * 8;
    constexpr uint COLS = shared_columns();
    constexpr uint WC = W / COLS;
    constexpr uint DB = WC / 8;
    constexpr uint KB = KEYS / 8;
    constexpr uint SIMDGROUPS = shared_simdgroups<GROUP_HEADS>();
    constexpr uint THREADS = SIMDGROUPS * 32;
    constexpr uint PITCH = W + 8;
    // A tile row's 16-byte pieces, and each thread's share of a tile's.
    constexpr uint PIECES = W / 8;
    constexpr uint LOADS = (KEYS * PIECES + THREADS - 1) / THREADS;
    constexpr uint KV_TILES = ATTENTION_STORED_KEY ? 1 : 2;
    constexpr uint TILE_BYTES = KEYS * PITCH * 2;
    constexpr uint EXCHANGE_BYTES = COLS > 1 ? COLS * ROWS * KEYS * 4 : 0;
    // Query heads prepared per round: whole row blocks within the tiles and
    // the exchange (at least one block: TILE_BYTES >= 8 W * 2).
    constexpr uint CHUNK = (KV_TILES * TILE_BYTES + EXCHANGE_BYTES) / (W * 2) / 8 * 8;
    static_assert(sizeof(KeyOperand) == 2, "tiles hold 2-byte operands");
    static_assert(KEYS % 8 == 0 && KEYS <= 32, "a key tile is whole 8-key fragments, a row a lane");
    static_assert(W % COLS == 0 && WC % 32 == 0, "column slices are whole code groups");
    static_assert(THREADS <= 1024, "a threadgroup holds every row block's column slices");
    static_assert(CHUNK >= 8, "a staging round holds a row block");

    const uint block = simd / COLS;
    const uint slice = simd % COLS;
    const uint col0 = slice * WC;
    const uint head_limit = metal::min(head_base + GROUP_HEADS, G);

    // The row's key sequence: its visible keys, then its picks.
    const uint total = form_total(visible, fresh, row, R, lane);
    const uint span_keys = partition_span(total + PICKS, SPAN, eff_parts);
    const uint partition_lo = partition * span_keys;
    // An empty partition publishes nothing (`decode_output` skips it); a
    // direct row that sees no key still publishes its zero output.
    if (!DIRECT && partition_lo >= total + PICKS)
        return;
    const uint partition_hi = metal::min(partition_lo + span_keys, total + PICKS);
    const uint visible_hi = metal::min(partition_hi, total);

    threadgroup KeyOperand *keys = reinterpret_cast<threadgroup KeyOperand *>(shared);
    threadgroup KeyOperand *values = ATTENTION_STORED_KEY
        ? keys : reinterpret_cast<threadgroup KeyOperand *>(shared + TILE_BYTES);
    threadgroup float *exchange = reinterpret_cast<threadgroup float *>(shared + KV_TILES * TILE_BYTES);

    // Queries are rotary-prepared and rounded to the activation dtype (as the
    // contract publishes them), CHUNK heads a round staged in threadgroup
    // memory, from which each block's simdgroups take their fragments;
    // padding rows are zero. One rotary table serves every head of the row.
    simdgroup_matrix<KeyOperand, 8, 8> prepared[DB];
    {
        const rotary_table table(coordinates + row * 4, rotary_components, rotary_frequencies, rotary_amplitudes,
            lane);
        threadgroup KeyOperand *staged = keys;
        for (uint chunk = 0; chunk < ROWS; chunk += CHUNK) {
            for (uint g = simd; g < CHUNK && chunk + g < ROWS; g += SIMDGROUPS) {
                const uint head = head_base + chunk + g;
                float x[E];
                if (head < head_limit) {
                    head_rotary<ATTENTION_QUERY_NORM>(
                        query + (row * KV * G + kv_head * G + head) * ATTENTION_QUERY_STRIDE, query_norm, table,
                        epsilon, lane, x);
                } else {
                    ATTENTION_UNROLL
                    for (uint i = 0; i < E; ++i)
                        x[i] = 0.0f;
                }
                ATTENTION_UNROLL
                for (uint i = 0; i < E; ++i)
                    staged[g * W + lane * E + i] = prefill_operand<KeyOperand>(activation::Act::round(x[i]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block * 8 >= chunk && block * 8 < chunk + CHUNK) {
                ATTENTION_UNROLL
                for (uint d = 0; d < DB; ++d)
                    simdgroup_load(prepared[d], staged + (block * 8 - chunk) * W + col0 + d * 8, W);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_matrix<float, 8, 8> output[DB];
    ATTENTION_UNROLL
    for (uint d = 0; d < DB; ++d)
        output[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float maximum = -INFINITY;
    float denominator = 0.0f;
    // Fragment coordinates: this lane holds row `fm`, columns `fn`, `fn + 1`.
    const uint quad = lane / 4;
    const uint fm = (quad & 4) + ((lane / 2) % 4);
    const uint fn = (quad & 2) * 2 + (lane % 2) * 2;

    // The partition's tiles in order: its visible keys at fixed positions
    // (`gather_walk`), then its picks' windows, a window naming no row
    // skipped. A tile is its loaded rows (history or picked, the first
    // rows.count), then its fresh keys. Every simdgroup walks them alike, so
    // every one sees the same tiles.
    gather_walk walk = gather_walk::at(visible, fresh, row, R, total, metal::min(partition_lo, visible_hi),
        visible_hi, KEYS, lane);
    device const int *row_picks = picks.rows + row * PICKS;
    uint window = metal::max(partition_lo, total) - total;
    const uint pick_hi = metal::max(partition_hi, total) - total;
    struct tile {
        uint count;
        bool picked;
        tile_rows rows;
        int fresh_token;
        uint fresh_count;
    };
    auto next = [&]() {
        tile t{0, false, tile_rows::contiguous(0, 0), 0, 0};
        t.count = walk.next(visible, fresh, row, R, t.rows, t.fresh_token, t.fresh_count, lane);
        if (t.count > 0)
            return t;
        if constexpr (PICKS > 0) {
            while (window < pick_hi) {
                const uint index = window + lane;
                const int picked = lane < KEYS && index < pick_hi ? row_picks[index] : -1;
                window += KEYS;
                const uint named = uint(uint64_t(simd_ballot(picked >= 0)));
                const uint named_count = metal::popcount(named);
                if (named_count > 0) {
                    t.count = named_count;
                    t.picked = true;
                    t.rows = tile_rows{0, simd_shuffle(picked, ushort(set_bit_position(named, lane))), named_count,
                        true};
                    return t;
                }
            }
        }
        return t;
    };

    // A tile's loaded rows, this thread's pieces of them (zero past the
    // rows), into registers: a stored-key or picked row's value is its key.
    uint4 key_piece[LOADS];
    uint4 value_piece[ATTENTION_STORED_KEY ? 1 : LOADS];
    auto load = [&](tile t) {
        if (t.rows.count == 0) {
            ATTENTION_UNROLL
            for (uint n = 0; n < LOADS; ++n) {
                key_piece[n] = uint4(0);
                if constexpr (!ATTENTION_STORED_KEY)
                    value_piece[n] = uint4(0);
            }
            return;
        }
        const dense_history plane = t.picked ? picks_plane<PICKS>(picks) : history;
        device const ulong *key_table = plane.key;
        device const ulong *value_table = plane.value;
        const ulong rows_per_slab = plane.rows_per_slab;
        const bool contiguous = !t.rows.gathered;
        const decode_slab_tile<Scalar> key_slab(key_table, rows_per_slab, t.rows.first, contiguous);
        const decode_slab_tile<Scalar> value_slab(value_table, rows_per_slab, t.rows.first,
            contiguous && !ATTENTION_STORED_KEY && !t.picked);
        ATTENTION_UNROLL
        for (uint n = 0; n < LOADS; ++n) {
            const uint item = thread_index + n * THREADS;
            const uint k = item / PIECES;
            const int r = t.rows.at(k);
            key_piece[n] = uint4(0);
            if constexpr (!ATTENTION_STORED_KEY)
                value_piece[n] = uint4(0);
            if (item < KEYS * PIECES && k < t.rows.count) {
                const ulong column = ulong(kv_head) * W + (item % PIECES) * 8;
                key_piece[n] = *reinterpret_cast<device const uint4 *>(
                    t.rows.of(key_slab, key_table, rows_per_slab, k, r, KV * W) + column);
                if constexpr (!ATTENTION_STORED_KEY)
                    value_piece[n] = t.picked ? key_piece[n]
                        : *reinterpret_cast<device const uint4 *>(
                            t.rows.of(value_slab, value_table, rows_per_slab, k, r, KV * W) + column);
            }
        }
    };
    // A tile into the key and value tiles (in KeyOperand): the loaded
    // pieces into its rows below `loaded` (every row when it has no fresh
    // keys), then its fresh keys prepared in place from row rows.count,
    // simdgroup s preparing rows s, s + SIMDGROUPS, ..., rows past them
    // zero. The two parts write disjoint rows.
    auto stage = [&](tile t) {
        const uint loaded = t.fresh_count > 0 ? t.rows.count : KEYS;
        ATTENTION_UNROLL
        for (uint n = 0; n < LOADS; ++n) {
            const uint item = thread_index + n * THREADS;
            if (item >= loaded * PIECES)
                continue;
            const uint at = (item / PIECES) * PITCH + (item % PIECES) * 8;
            *reinterpret_cast<threadgroup uint4 *>(keys + at) = key_piece[n];
            if constexpr (!ATTENTION_STORED_KEY)
                *reinterpret_cast<threadgroup uint4 *>(values + at) = value_piece[n];
        }
        if (t.fresh_count == 0)
            return;
        for (uint k = loaded + simd; k < KEYS; k += SIMDGROUPS) {
            const uint held = k - loaded < t.fresh_count ? 1 : 0;
            const int token = t.fresh_token + int(k - loaded);
            decode_matrix_fresh<true, 1, W, PITCH, dense_history>(keys + k * PITCH, key, value, key_norm, value_norm,
                coordinates, rotary_components, rotary_frequencies, rotary_amplitudes, token, held, kv_head, 0, epsilon,
                key_rounding, lane);
            if constexpr (!ATTENTION_STORED_KEY)
                decode_matrix_fresh<false, 1, W, PITCH, dense_history>(values + k * PITCH, key, value, key_norm, value_norm,
                    coordinates, rotary_components, rotary_frequencies, rotary_amplitudes, token, held, kv_head, 0, epsilon,
                    key_rounding, lane);
        }
    };

    tile current = next();
    if (current.rows.count > 0)
        load(current);
    while (current.count > 0) {
        stage(current);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The next tile's loads fly during this tile's products.
        const tile following = next();
        if (following.rows.count > 0)
            load(following);
        simdgroup_matrix<float, 8, 8> scores[KB];
        ATTENTION_UNROLL
        for (uint j = 0; j < KB; ++j)
            scores[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d) {
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j) {
                simdgroup_matrix<KeyOperand, 8, 8> k;
                simdgroup_load(k, keys + j * 8 * PITCH + col0 + d * 8, PITCH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(scores[j], prepared[d], k, scores[j]);
            }
        }
        if (COLS > 1) {
            // Every slice publishes its block's partial scores, then sums all
            // slices' in slice order.
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j)
                simdgroup_store(scores[j], exchange + ((slice * RB + block) * KB + j) * 64, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j) {
                simdgroup_load(scores[j], exchange + (block * KB + j) * 64, 8);
                for (uint other = 1; other < COLS; ++other) {
                    simdgroup_matrix<float, 8, 8> part;
                    simdgroup_load(part, exchange + ((other * RB + block) * KB + j) * 64, 8);
                    scores[j].thread_elements()[0] += part.thread_elements()[0];
                    scores[j].thread_elements()[1] += part.thread_elements()[1];
                }
            }
        }
        simdgroup_matrix<KeyOperand, 8, 8> probabilities[KB];
        const float carry = tile_softmax<KB, KeyOperand>(scores, probabilities, maximum, denominator, scale, 0,
            current.count, INT_MIN, INT_MAX, fn);
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d) {
            output[d].thread_elements()[0] *= carry;
            output[d].thread_elements()[1] *= carry;
        }
        ATTENTION_UNROLL
        for (uint d = 0; d < DB; ++d) {
            ATTENTION_UNROLL
            for (uint j = 0; j < KB; ++j) {
                simdgroup_matrix<KeyOperand, 8, 8> v;
                simdgroup_load(v, values + j * 8 * PITCH + col0 + d * 8, PITCH);
                simdgroup_multiply_accumulate(output[d], probabilities[j], v, output[d]);
            }
        }
        // The tiles and the exchange are free for the next tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        current = following;
    }

    const uint head = head_base + block * 8 + fm;
    if constexpr (DIRECT) {
        // The row's one partition is its whole key sequence: each row block
        // in turn stores its finished rows (divided by `divisor`, with the
        // head's sink) in the free tiles, then every thread publishes their
        // columns, turned back by the output rotary (RO = 1) in F32 and
        // gated, as `decode_output` publishes a merged row.
        threadgroup float *finished = reinterpret_cast<threadgroup float *>(shared);
        for (uint b = 0; b < RB; ++b) {
            if (block == b && head < head_limit) {
                const float d = divisor(direct.sinks, kv_head * G + head, maximum, denominator);
                ATTENTION_UNROLL
                for (uint o = 0; o < DB; ++o) {
                    const uint column = col0 + o * 8 + fn;
                    finished[fm * W + column] = output[o].thread_elements()[0] / d;
                    finished[fm * W + column + 1] = output[o].thread_elements()[1] / d;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = thread_index; e < 8 * W; e += THREADS) {
                const uint h = head_base + b * 8 + e / W;
                const uint column = e % W;
                if (h >= head_limit)
                    continue;
                float attended = finished[e];
                if (ROTATED && head_layout::rotated(column))
                    attended = turned_back(attended, finished[e - column + head_layout::partner(column)], column, row,
                        coordinates, rotary_components, rotary_frequencies, rotary_amplitudes);
                const ulong at = row * KV * G + kv_head * G + h;
                direct.result.put(at * W + column,
                    gated(attended, gate_logit(direct.query, direct.gate, row, kv_head * G + h, column),
                        direct.softplus));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    // Stage each simdgroup's output fragments through the free `shared` tiles
    // with `simdgroup_store` and publish coalesced rows to `partials` (avoiding
    // direct `thread_elements()` scattered device stores, which intermittently
    // drop upper-half-simdgroup stores on Apple M5 Pro / Metal 4).
    constexpr uint SHARED_TOTAL_BYTES = KV_TILES * TILE_BYTES + EXCHANGE_BYTES;
    constexpr bool PARALLEL_STAGE = SHARED_TOTAL_BYTES / (SIMDGROUPS * 4) >= 64;
    constexpr uint STAGE_PER_SIMD = PARALLEL_STAGE ? SHARED_TOTAL_BYTES / (SIMDGROUPS * 4)
                                                   : SHARED_TOTAL_BYTES / (COLS * 4);
    constexpr uint CHUNK_DB = (STAGE_PER_SIMD / 64) < DB ? (STAGE_PER_SIMD / 64) : DB;
    static_assert(CHUNK_DB >= 1, "each simdgroup stages at least one 8x8 output tile");
    auto publish_block = [&](threadgroup float *stage) {
        ATTENTION_UNROLL
        for (uint d0 = 0; d0 < DB; d0 += CHUNK_DB) {
            const uint chunk = metal::min(CHUNK_DB, DB - d0);
            const uint chunk_cols = chunk * 8;
            ATTENTION_UNROLL
            for (uint dc = 0; dc < CHUNK_DB; ++dc) {
                if (d0 + dc < DB)
                    simdgroup_store(output[d0 + dc], stage + dc * 8, chunk_cols);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r_off = 0; r_off < 8; ++r_off) {
                const uint h = head_base + block * 8 + r_off;
                if (h >= head_limit)
                    continue;
                const ulong slot = (row * KV + kv_head) * G * eff_parts + h * eff_parts + partition;
                device float *dst = partials + slot * W + col0 + d0 * 8;
                threadgroup const float *src = stage + r_off * chunk_cols;
                for (uint c = lane; c < chunk_cols; c += 32)
                    dst[c] = src[c];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (slice == 0) {
            if (fn == 0) {
                stage[fm * 2] = maximum;
                stage[fm * 2 + 1] = denominator;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8) {
                const uint h = head_base + block * 8 + lane;
                if (h < head_limit) {
                    const ulong slot = (row * KV + kv_head) * G * eff_parts + h * eff_parts + partition;
                    statistics[slot * 2] = stage[lane * 2];
                    statistics[slot * 2 + 1] = stage[lane * 2 + 1];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    };
    if constexpr (PARALLEL_STAGE) {
        publish_block(reinterpret_cast<threadgroup float *>(shared) + simd * (CHUNK_DB * 64));
    } else {
        for (uint b = 0; b < RB; ++b) {
            if (block == b)
                publish_block(reinterpret_cast<threadgroup float *>(shared) + slice * (CHUNK_DB * 64));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

} // namespace attention
