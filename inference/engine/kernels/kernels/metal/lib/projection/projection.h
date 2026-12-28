// The packed projection family (K1): y[m, n] = epilogue(sum_k x[m, k] * W[n, k])
// where x is produced by a prologue from the entry's inputs.
//
// Prologues produce one activation value x[m, k], already rounded to the
// activation type A exactly as the entry's portable body publishes it:
//   Plain      x = A[row(m), k]
//   Rms        x = round_A(r[row(m), k] * inverse(m) * norm[k])
// `row(m)` is the identity (`AllRows`) or an `out_rows` gather
// (`SelectedRows`). A prologue with a norm
// declares `groups()` inverses per row over `width()` inputs each. In the
// GEMV row classes (M <= 16) every threadgroup computes its rows' inverses
// and applies the prologue while staging, so a decode projection is one
// launch. The GEMM classes run a pre-pass launch (`device_normalize`) that
// writes the whole prologue output in A to scratch, read by the GEMM as a
// plain operand: no GEMM tile repeats the prologue.
//
// Epilogues receive the F32 dot product:
//   Store<E>   y = round_E(acc)
//   Residual   y = residual[row(m), n] + round_A(acc)                  (F32)
//   SiluMul    y = round_A(round_A(silu(round_A(gate))) * round_A(up))
//   Glu        y = round_A(round_A(act(round_A(gate))) * round_A(up))  (act by code;
//              clamped where the entry's LB states a limit)
//   Activated  y = round_A(act(round_A(acc)))                    (up-only, ReLU²)
//   Mul        y = gate * up                                   (F32, unrounded)
//   ActivatedMul y = round_A(round_A(act(round_A(acc))) * external[m, n])
//   Logits     y = acc, or cap * tanh(acc / cap) when cap > 0          (F32)
// (`functions::` in `../core/functions.h` holds the activation codes.)
// A column epilogue (GEMV classes, `gemv_emit<true>`) receives every row's
// sum of an output together, for work along the rows.
//
// A segmented projection is one launch over several weight tensors (each
// with its own packet type and destination). Every threadgroup belongs to
// one segment; entries map their threadgroup index to a segment and call
// the GEMV or GEMM body with that segment's weight and epilogue.
//
// Row classes pick the launch:
// - GEMV (M up to VERIFY_ROWS; `gemv.h`): lane groups own weight rows, lanes
//   own packets, and each weight is dequantized to F32 once and applied to
//   every activation row with one F32 FMA. The activations are staged once
//   per threadgroup in threadgroup memory (A storage). A launch may select
//   the form over row tiles instead for one or two rows (`gemv_tile_row`).
// - Batched GEMV (M above VERIFY_ROWS up to 16): 8-row weight blocks decoded by the
//   lanes straight into F32 matrix fragments, multiplied with the staged F32
//   activations on the matrix units (the verify shapes of speculative decode).
// - GEMM (M > 16): TM x TN output tiles over simdgroups of 32 x 32 (16 x 32
//   when TM = 32), stepping K by 32. Activations are staged as stored (bf16
//   or f16), weights decoded to half once per tile, and simdgroup_matrix
//   multiplies them into F32 accumulators (on a device with Metal 4 tensor
//   operations, one `matmul2d` per step over the whole tile, into
//   cooperative accumulators); small-N outputs may split K.
// - Tall GEMM (M > 64, an entry's TALL form): TM x 32 tiles whose weights are
//   decoded once by staging simdgroups and whose activations are read from
//   device memory, with the same products in the same order.
//
// This file is independent of any entry ABI.

#include "../core/activation.h"
#include "../core/functions.h"
#include "../core/rht.h"
#include "join.h"
#include <seismic/forms.h>
#include <seismic/activation.h>

namespace projection {

// ---------------------------------------------------------------------------
// Shared pieces.

// The rows of one weight tensor (decoder W, `k` logical values per row),
// optionally gathered through a row table (the selected vocabulary rows):
// the library's matrix (`packets::Matrix`, read in the bound weights' space)
// under the entry's row map, row n of the view its stored row `stored(n)`.
template <typename W>
struct Weights {
    packets::Matrix<W> matrix;
    device const int *table;
    // The tensor row of this view's row 0 (a view over a row range).
    ulong first;
    ulong table_stride = 1;
    typedef typename packets::Matrix<W>::located located;
    // Rows of one stored row tile (1: rows stored one after another).
    uint tile() const { return matrix.tile(); }
    // The tensor row behind row n. An entry whose table may select past the
    // tensor's rows states them (`PROJECTION_TABLE_ROWS`): such a row reads
    // row 0, whose results the entry masks.
    ulong stored(uint n) const {
        if (!table)
            return ulong(n) + first;
        const ulong row = ulong(table[ulong(n) * table_stride]);
#ifdef PROJECTION_TABLE_ROWS
        return (row < ulong(PROJECTION_TABLE_ROWS) ? row : 0ul) + first;
#else
        return row + first;
#endif
    }
    // Row n resolved once for a lane that loads many packets of several
    // rows: the rows' addresses and geometry are 64-bit arithmetic that a
    // loop must not repeat at every packet of every row. A lane that owns one
    // row derives it at each load instead (`packet(n, p)`): the located row
    // is state the lane holds across its walk, and with four activation
    // rows' accumulators that costs more than the arithmetic (M4 Pro,
    // `dense_expand` over Q8_0 at four rows: 118.5 against 114.9 µs).
    located locate(uint n) const { return matrix.locate(stored(n)); }
    struct located_row {
        packets::weight_bytes row;
        uint r;
    };
    located_row locate_row(uint n) const {
        const ulong s = stored(n);
        return located_row{matrix.layout.base_of(matrix.base, s), uint(s % matrix.layout.tile)};
    }
    located at_row(located_row ref) const {
        packets::Rows16 geom = matrix.layout;
        geom.r = ref.r;
        return located{ref.row, geom};
    }
    typename W::packet packet(uint n, uint p) const { return matrix.packet(locate(n), p); }
    typename W::packet packet_simd(uint n, uint p, uint sub) const { return matrix.packet_simd(locate(n), p, sub); }
    // Row n's coefficient run positioned at packet p, and the packet a run
    // is positioned at (`packets::Block`).
    typename packets::Block<W>::state run(uint n, uint p) const { return matrix.run(locate(n), p); }
    typename W::packet packet(uint n, uint p, thread typename packets::Block<W>::state &state) const {
        return matrix.packet(locate(n), p, state);
    }
    // Whether rows g * R .. g * R + R - 1 of a view of `rows` rows lie in
    // one row tile for every g, each stored after the one before: no row
    // table, whole groups, and tiles of whole groups.
    template <uint R>
    bool together(uint rows) const {
        return table == nullptr && matrix.template tiles<R>() && first % R == 0ul && rows % R == 0u;
    }
    // The row `r` rows after a located row of the same tile
    // (`packets::Matrix::after`).
    static located after(located at, uint r) { return packets::Matrix<W>::after(at, r); }
    typename W::packet packet(thread const located &at, uint p) const { return matrix.packet(at, p); }
    typename W::packet packet_simd(thread const located &at, uint p, uint sub) const {
        return matrix.packet_simd(at, p, sub);
    }
    typename packets::Block<W>::state run(thread const located &at, uint p) const { return matrix.run(at, p); }
    typename W::packet packet(thread const located &at, uint p,
        thread typename packets::Block<W>::state &state) const {
        return matrix.packet(at, p, state);
    }
    // The 32-bit offset from the tensor of unit `unit` (of `bytes` bytes) of
    // row n's code plane, and the same in the plane of high code bits.
    uint codes_at(uint n, uint bytes, uint unit) const { return matrix.codes_at(locate(n), bytes, unit); }
    uint high_at(uint n, uint bytes, uint unit) const { return matrix.high_at(locate(n), bytes, unit); }
    uint scales_at(uint n) const { return matrix.scales_at(locate(n)); }
};

#include "stage.h"

// ---------------------------------------------------------------------------
// Epilogues. `store(m, n, value)` publishes one output; the GEMM publishes a
// lane's two adjacent outputs through `store2(m, n, first, second)` (columns
// n and n + 1), which an epilogue with per-row work shares between them.

// y[m, column + n] rounded to the stored element E (logits: element::F32).
template <typename E>
struct Store {
    element::Out<E> y;
    ulong stride0, stride1;
    ulong column;
    void store(uint m, uint n, float value) const {
        y.put(ulong(m) * stride0 + (column + n) * stride1, value);
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
    // Row m resolved once, for a caller that stores several columns of it.
    struct Row {
        element::Out<E> y;
        ulong stride1;
        void store(uint n, float value) const { y.put(ulong(n) * stride1, value); }
    };
    Row row(uint m) const {
        return Row{y.offset(ulong(m) * stride0 + column * stride1),
            stride1};
    }
};

struct CoherentStore {
    coherent(device) device float *y;
    ulong stride0, stride1;
    ulong column;
    void store(uint m, uint n, float value) const {
        y[ulong(m) * stride0 + (column + n) * stride1] = value;
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
};

// A mix site's low-rank rows (`stream_mix_down`), over S streams:
//   y = round_A(silu(acc / S))
template <typename A>
struct MixLow {
    element::Out<A> y;
    ulong stride0, stride1;
    float streams;
    void store(uint m, uint n, float value) const {
        const float v = value / streams;
        y.put(ulong(m) * stride0 + ulong(n) * stride1, v / (1.0f + metal::exp(-v)));
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
};

// A mix site's inject values (`stream_mix_down`), over S streams:
//   y = 2 sigmoid(acc / S)                                              (F32)
struct MixInject {
    element::Out<element::F32> y;
    ulong stride0, stride1;
    float streams;
    void store(uint m, uint n, float value) const {
        y.put(ulong(m) * stride0 + ulong(n) * stride1, 2.0f / (1.0f + metal::exp(-value / streams)));
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
};

// A mix site's per-stream partials (`stream_mix_up`): column n of stream
// s = n / width, gated by its sum,
//   y = sigmoid(acc) * x[m, n] * inverse[m, s] * norm[n] / S             (F32)
template <typename N>
struct Mix {
    element::Out<element::F32> y;
    ulong stride0, stride1;
    device const float *x;
    ulong x0, x1;
    device const float *inverse;
    ulong inverse0, inverse1;
    device const uchar *norm;
    ulong norm_stride;
    uint width;
    float streams;
    // What output (m, n) reads besides its sum, which no sum feeds
    // (`early`).
    struct early {
        float normalized;
    };
    early load_early(uint m, uint n) const {
        return {x[ulong(m) * x0 + ulong(n) * x1] * inverse[ulong(m) * inverse0 + ulong(n / width) * inverse1]
            * element::at<N>(norm, ulong(n) * norm_stride)};
    }
    void store(uint m, uint n, float value, thread const early &e) const {
        const float gate = 1.0f / (1.0f + metal::exp(-value));
        y.put(ulong(m) * stride0 + ulong(n) * stride1, gate * e.normalized / streams);
    }
    void store(uint m, uint n, float value) const { store(m, n, value, load_early(m, n)); }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
};

template <typename A>
struct SiluMul {
    element::Out<A> y;
    ulong stride0, stride1;
    float eval(float gate_sum, float up_sum) const {
        float gate = A::round(gate_sum);
        float up = A::round(up_sum);
        float activated = A::round(gate / (1.0f + metal::exp(-gate)));
        return activated * up;
    }
    void store_pair(uint m, uint n, float gate_sum, float up_sum) const {
        y.put(ulong(m) * stride0 + ulong(n) * stride1, eval(gate_sum, up_sum));
    }
};

// Activation-generic GLU (paired), `glu` (functions.seismic):
//   y = round_A(round_A(act(round_A(gate))) * round_A(up))
// with `function` a `functions::` code (SiLU gives SiluMul's bits). An
// entry that defines PROJECTION_GLU_LIMIT (its static LB, nonzero: the F32
// bits of its expansion's limit L) compiles in the clamp: the rounded gate
// to (-inf, L] and up to [-L, L], each written `x > L ? L : x` so a NaN stays
// NaN. Any other entry compiles none.
template <typename A>
struct Glu {
    element::Out<A> y;
    ulong stride0, stride1;
    int function;
    float eval(float gate_sum, float up_sum) const {
        float gate = A::round(gate_sum);
        float up = A::round(up_sum);
#if defined(PROJECTION_GLU_LIMIT)
        if (function == functions::situ) {
            const uint bits = uint(PROJECTION_GLU_LIMIT);
            const float gate_cap = as_type<float>(bits & 0xFFFF0000u);
            const float up_cap = as_type<float>((bits & 0x0000FFFFu) << 16u);
            return functions::softcap(gate_cap, gate) * functions::sigmoid(gate) * functions::softcap(up_cap, up);
        }
        const float limit = as_type<float>(uint(PROJECTION_GLU_LIMIT));
        gate = gate > limit ? limit : gate;
        up = up > limit ? limit : up;
        up = up < -limit ? -limit : up;
#endif
        float activated = A::round(functions::activate(function, gate));
        return activated * up;
    }
    void store_pair(uint m, uint n, float gate_sum, float up_sum) const {
        y.put(ulong(m) * stride0 + ulong(n) * stride1, eval(gate_sum, up_sum));
    }
};

// A plain activated projection (up-only feed-forward, ReLU²):
//   y = round_A(act(round_A(acc)))
template <typename A>
struct Activated {
    element::Out<A> y;
    ulong stride0, stride1;
    int function;
    float eval(float value) const {
        return functions::activate(function, A::round(value));
    }
    void store(uint m, uint n, float value) const {
        y.put(ulong(m) * stride0 + ulong(n) * stride1, eval(value));
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
};

// The F32 product of two projections of one input (paired), unrounded:
//   y = gate * up
struct Mul {
    element::Out<element::F32> y;
    ulong stride0, stride1;
    void store_pair(uint m, uint n, float gate_sum, float up_sum) const {
        y.put(ulong(m) * stride0 + ulong(n) * stride1, gate_sum * up_sum);
    }
};

// An activated projection times an external F32 multiplier:
//   y = round_A(round_A(act(round_A(acc))) * external[m, n])
template <typename A>
struct ActivatedMul {
    element::Out<A> y;
    ulong stride0, stride1;
    device const float *external;
    ulong external0, external1;
    int function;
    void store(uint m, uint n, float value) const {
        float activated = A::round(functions::activate(function, A::round(value)));
        y.put(ulong(m) * stride0 + ulong(n) * stride1, activated * external[ulong(m) * external0 + ulong(n) * external1]);
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
};

// F32 logits, softcapped in F32 from the accumulator when `cap` > 0:
//   y = cap > 0 ? cap * tanh(acc / cap) : acc
struct Logits {
    element::Out<element::F32> y;
    ulong stride0, stride1;
    float cap;
    void store(uint m, uint n, float value) const {
        y.put(ulong(m) * stride0 + ulong(n) * stride1, cap > 0.0f ? functions::softcap(cap, value) : value);
    }
    void store2(uint m, uint n, float first, float second) const {
        store(m, n, first);
        store(m, n + 1u, second);
    }
    // Row m resolved once, for a caller that stores several columns of it.
    struct Row {
        element::Out<element::F32> y;
        ulong stride1;
        float cap;
        void store(uint n, float value) const {
            y.put(ulong(n) * stride1, cap > 0.0f ? functions::softcap(cap, value) : value);
        }
    };
    Row row(uint m) const { return Row{y.offset(ulong(m) * stride0), stride1, cap}; }
};

// Row m of an epilogue, for a caller that stores several columns of it (the
// int8 and packed tiles): the epilogue's own resolved row where it has one
// (`row`), else its stores at row m, so every epilogue takes every form.
// The epilogue is taken by value: a wrapping epilogue passes its own member,
// which Metal 4.1 reaches through `this` in no stated address space.
template <typename Out>
struct StoreRow {
    Out out;
    uint m;
    void store(uint n, float value) const { out.store(m, n, value); }
};
template <typename Out>
inline auto row_of(Out out, uint m, int) -> decltype(out.row(m)) {
    return out.row(m);
}
template <typename Out>
inline StoreRow<Out> row_of(Out out, uint m, long) {
    return StoreRow<Out>{out, m};
}
template <typename Out>
inline auto row_of(Out out, uint m) -> decltype(row_of(out, m, 0)) {
    return row_of(out, m, 0);
}

// Scale reference for a weight's second-level scale (`.scale` and/or `.row_scale`):
// `PER_ROW == false` carries one F32 scalar per tensor/expert; `PER_ROW == true`
// carries a device F32 row-scale slice `[N]` (already fused with any `.scale` at
// load time) indexed by output column `n`. `Unscaled` is the zero-cost identity.
struct Unscaled {
    inline float at(uint) const { return 1.0f; }
    inline float apply(uint, float v) const { return v; }
};

template <bool PER_ROW>
struct ScaleRef;

template <>
struct ScaleRef<false> {
    float value;
    inline float at(uint) const { return value; }
    inline float apply(uint, float v) const { return v * value; }
    inline void at8(uint, thread float4 &even, thread float4 &odd) const {
        even = float4(value);
        odd = float4(value);
    }
};

template <>
struct ScaleRef<true> {
    device const float *ptr;
    ulong stride;
    inline float at(uint n) const { return ptr[ulong(n) * stride]; }
    inline float apply(uint n, float v) const { return v * ptr[ulong(n) * stride]; }
    inline void at8(uint n, thread float4 &even, thread float4 &odd) const {
        if (stride == 1ul) {
            const float4 lo = float4(*reinterpret_cast<device const packed_float4 *>(ptr + n));
            const float4 hi = float4(*reinterpret_cast<device const packed_float4 *>(ptr + n + 4u));
            even = float4(lo.x, lo.z, hi.x, hi.z);
            odd = float4(lo.y, lo.w, hi.y, hi.w);
        } else {
            even = float4(ptr[ulong(n) * stride], ptr[ulong(n + 2u) * stride],
                          ptr[ulong(n + 4u) * stride], ptr[ulong(n + 6u) * stride]);
            odd = float4(ptr[ulong(n + 1u) * stride], ptr[ulong(n + 3u) * stride],
                         ptr[ulong(n + 5u) * stride], ptr[ulong(n + 7u) * stride]);
        }
    }
};

// A weight's second-level scale (`.scale` and/or `.row_scale`) on the F32
// accumulator, before the wrapped epilogue: `first` scales the projection (a
// paired epilogue's gate stream), `second` a paired epilogue's up stream.
// Entries wrap their epilogue only when a scale port is present, so an unscaled
// entry compiles as before.
template <typename Out, bool FIRST_ROW = false, bool SECOND_ROW = false>
struct Scaled {
    Out out;
    ScaleRef<FIRST_ROW> first;
    ScaleRef<SECOND_ROW> second;
    void store(uint m, uint n, float value) const { out.store(m, n, value * first.at(n)); }
    void store2(uint m, uint n, float a, float b) const { out.store2(m, n, a * first.at(n), b * first.at(n + 1u)); }
    void store_pair(uint m, uint n, float gate, float up) const {
        out.store_pair(m, n, gate * first.at(n), up * second.at(n));
    }
    // The wrapped epilogue's resolved row m, scaled alike.
    template <typename Inner>
    struct Row {
        Inner row;
        ScaleRef<FIRST_ROW> first;
        void store(uint n, float value) const { row.store(n, value * first.at(n)); }
        void store8(uint n, float4 even, float4 odd) const {
            float4 se, so;
            first.at8(n, se, so);
            row.store8(n, even * se, odd * so);
        }
    };
    template <typename Inner>
    static Row<Inner> make_row(Inner row, ScaleRef<FIRST_ROW> first) { return Row<Inner>{row, first}; }
    auto row(uint m) const { return make_row(row_of(out, m), first); }
};

template <typename Out, bool FIRST_ROW, bool SECOND_ROW>
struct EpilogueRound<Scaled<Out, FIRST_ROW, SECOND_ROW>> {
    static constant constexpr bool CONDITIONAL = EpilogueRound<Out>::CONDITIONAL;
    static bool is_unrounded(thread const Scaled<Out, FIRST_ROW, SECOND_ROW> &s) {
        return EpilogueRound<Out>::is_unrounded(s.out);
    }
    template <typename Inner>
    static Scaled<Inner, FIRST_ROW, SECOND_ROW> rewrap(Inner inner,
        thread const Scaled<Out, FIRST_ROW, SECOND_ROW> &s) {
        return Scaled<Inner, FIRST_ROW, SECOND_ROW>{inner, s.first, s.second};
    }
    static auto static_rounded(thread const Scaled<Out, FIRST_ROW, SECOND_ROW> &s) {
        return rewrap(EpilogueRound<Out>::static_rounded(s.out), s);
    }
    static auto unrounded(thread const Scaled<Out, FIRST_ROW, SECOND_ROW> &s) {
        return rewrap(EpilogueRound<Out>::unrounded(s.out), s);
    }
};

// The epilogue of a projection with scale ports of static extents: the
// epilogue itself when every extent is 0 (no scale, no load), else wrapped.
template <bool SCALED, bool FIRST_ROW = false, bool SECOND_ROW = false>
struct scaling;
template <bool FIRST_ROW, bool SECOND_ROW>
struct scaling<false, FIRST_ROW, SECOND_ROW> {
    template <typename Out>
    using type = Out;
    template <typename Out>
    static Out wrap(thread const Out &out, float, float) { return out; }
    template <typename Out>
    static Out wrap(thread const Out &out, ScaleRef<FIRST_ROW>, ScaleRef<SECOND_ROW>) { return out; }
};
template <bool FIRST_ROW, bool SECOND_ROW>
struct scaling<true, FIRST_ROW, SECOND_ROW> {
    template <typename Out>
    using type = Scaled<Out, FIRST_ROW, SECOND_ROW>;
    template <typename Out>
    static Scaled<Out, false, false> wrap(thread const Out &out, float first, float second) {
        return Scaled<Out, false, false>{out, ScaleRef<false>{first}, ScaleRef<false>{second}};
    }
    template <typename Out>
    static Scaled<Out, FIRST_ROW, SECOND_ROW> wrap(thread const Out &out, ScaleRef<FIRST_ROW> first,
        ScaleRef<SECOND_ROW> second) {
        return Scaled<Out, FIRST_ROW, SECOND_ROW>{out, first, second};
    }
};

// A scale port's value at `index` along its expert axis (0 for a
// per-tensor port; `stride` that axis' stride), or 1 for an absent port
// (static `extent` 0: the port is never read).
inline float scale_factor(device const float *scale, ulong extent, ulong stride, ulong index) {
    return extent == 0 ? 1.0f : scale[index * stride];
}

// A 2D routed scale port `[S, R]` at expert `index`: per-row slice when
// `PER_ROW` (`R > 1`), else per-expert scalar (or 1 when `extent == 0`).
template <bool PER_ROW>
inline ScaleRef<PER_ROW> scale_ref(device const float *scale, ulong extent, ulong stride0, ulong index, ulong stride1) {
    if constexpr (PER_ROW) {
        return ScaleRef<true>{scale + index * stride0, stride1};
    } else {
        return ScaleRef<false>{extent == 0 ? 1.0f : scale[index * stride0]};
    }
}

// A 1D dense scale port `[WS]` starting at row `first`: per-row slice when
// `PER_ROW` (`WS > 1`), else per-tensor scalar (or 1 when `extent == 0`).
template <bool PER_ROW>
inline ScaleRef<PER_ROW> dense_scale_ref(device const float *scale, ulong extent, ulong stride0, ulong first = 0ul) {
    if constexpr (PER_ROW) {
        return ScaleRef<true>{scale + first * stride0, stride0};
    } else {
        return ScaleRef<false>{extent == 0 ? 1.0f : scale[0]};
    }
}

// ---------------------------------------------------------------------------
// The normalizing pre-pass.

// The sum of PARTS partial square sums in a fixed pairwise tree.
template <uint PARTS>
inline float sum_parts(threadgroup const float *p);
template <>
inline float sum_parts<1>(threadgroup const float *p) {
    return p[0];
}
template <>
inline float sum_parts<8>(threadgroup const float *p) {
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// The pre-pass of a normed prologue: threadgroup `item` (THREADS threads)
// normalizes one (row, group) and stores that group's prologue output, in A,
// at x[m * columns + group * width ..]. The projection launches then read `x`
// as a plain operand, so none of their threadgroups repeats the prologue
// arithmetic. `partials` is PROJECTION_NORMALIZE_SHARED threadgroup memory.
#define PROJECTION_NORMALIZE_SHARED(name) threadgroup float name[32]

// Row-major rows of A at `columns` elements a row: the order of a plain operand.
template <typename A>
struct RowOrder {
    static void store8(device uchar *x, uint columns, uint m, uint k, uint4 words) {
        *reinterpret_cast<device uint4 *>(x + (ulong(m) * columns + k) * 2u) = words;
    }
};

// One fixed RMS recipe, whether the caller stages an operand or publishes
// normalized features through its own strides.
template <uint THREADS, typename In>
inline float normalization_inverse(thread const In &in, uint m, uint group,
    threadgroup float *partials, uint thread_index) {
    static_assert(THREADS % 32 == 0 && THREADS <= 1024, "whole normalizing simdgroups");
    for (uint part = thread_index / 32u; part < In::parts; part += THREADS / 32u) {
        const float partial = simd_sum(in.squares(m, group, part, thread_index % 32u));
        if (thread_index % 32u == 0)
            partials[part] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float squares = sum_parts<In::parts>(partials);
    return metal::rsqrt(squares / float(in.width()) + in.epsilon());
}

// `Order` lays the rows out: `RowOrder` (the default), or the tall GEMM's
// `TallOrder` when whole 8-column words are written (columns and every
// group's first column multiples of 8).
template <uint THREADS, typename Order, typename In>
inline void device_normalize_with(thread const In &in, uint m, uint group, float inverse, device uchar *x,
    uint columns, uint thread_index) {
    typedef typename In::activation A;
    device typename A::storage *row = reinterpret_cast<device typename A::storage *>(x) + ulong(m) * columns;
    uint first = group * in.width();
    bool vector = (columns & 7u) == 0 && (first & 7u) == 0;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    if constexpr (RHT_MODE != 0u) {
        const uint sg = thread_index >> 5u;
        const uint lane = thread_index & 31u;
        constexpr uint WARPS = THREADS >> 5u;
        for (uint blk = sg * 256u; blk < in.width(); blk += WARPS * 256u) {
            const uint i = blk + lane * 8u;
            float4 even, odd;
            in.load8(m, first + i, inverse, even, odd);
            float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
            rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
            const float4 re = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
            const float4 ro = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
            if (vector && i + 8u <= in.width()) {
                Order::store8(x, columns, m, first + i, A::pack8(re, ro));
            } else {
                for (uint j = 0; j < 8u && i + j < in.width(); ++j)
                    row[first + i + j] = A::store(v[j]);
            }
        }
        return;
    }
    for (uint i = 8u * thread_index; i < in.width(); i += 8u * THREADS) {
        float4 even, odd;
        in.load8(m, first + i, inverse, even, odd);
        if (vector && i + 8u <= in.width()) {
            Order::store8(x, columns, m, first + i, A::pack8(even, odd));
        } else {
            for (uint j = 0; j < 8u && i + j < in.width(); ++j)
                row[first + i + j] = A::store((j & 1u) ? odd[j >> 1] : even[j >> 1]);
        }
    }
}

// Row m's norm group `group` (item m * groups + group) normalized by its
// reduced inverse, which the threadgroup returns.
template <uint THREADS, typename Order, typename In>
inline float device_normalize(thread const In &in, uint item, device uchar *x, uint columns,
    threadgroup float *partials, uint thread_index) {
    static_assert(THREADS % 32 == 0 && THREADS <= 1024, "a normalizing threadgroup is whole simdgroups");
    uint m = item / in.groups(), group = item % in.groups();
    const float inverse = normalization_inverse<THREADS>(in, m, group, partials, thread_index);
    device_normalize_with<THREADS, Order>(in, m, group, inverse, x, columns, thread_index);
    return inverse;
}

template <uint THREADS, typename In>
inline float device_normalize(thread const In &in, uint item, device uchar *x, uint columns,
    threadgroup float *partials, uint thread_index) {
    return device_normalize<THREADS, RowOrder<typename In::activation>>(in, item, x, columns, partials,
        thread_index);
}

// Single-pass dual normalization for mixed-RHT segmented projections: computes
// the norm inverse once, writes the unrotated rounded-A row to `unrotated`, and
// writes the static-RHT rotated rounded-A row to `rotated` in `Order`.
template <uint THREADS, typename Order, uint RHT_MODE, typename In>
inline void device_normalize_dual_with(thread const In &in, uint m, uint group, float inverse,
    device uchar *rotated, device uchar *unrotated, uint columns, uint thread_index) {
    static_assert(RHT_MODE == 1u || RHT_MODE == 2u, "device_normalize_dual requires active static RHT mode");
    typedef typename In::activation A;
    device typename A::storage *rot_row = reinterpret_cast<device typename A::storage *>(rotated) + ulong(m) * columns;
    device typename A::storage *unrot_row = reinterpret_cast<device typename A::storage *>(unrotated) + ulong(m) * columns;
    const uint first = group * in.width();
    const bool vector = (columns & 7u) == 0 && (first & 7u) == 0;
    const uint sg = thread_index >> 5u;
    const uint lane = thread_index & 31u;
    constexpr uint WARPS = THREADS >> 5u;
    for (uint blk = sg * 256u; blk < in.width(); blk += WARPS * 256u) {
        const uint i = blk + lane * 8u;
        float4 even, odd;
        in.load8(m, first + i, inverse, even, odd);
        if (vector && i + 8u <= in.width()) {
            Order::store8(unrotated, columns, m, first + i, A::pack8(even, odd));
        } else {
            for (uint j = 0; j < 8u && i + j < in.width(); ++j)
                unrot_row[first + i + j] = A::store((j & 1u) ? odd[j >> 1] : even[j >> 1]);
        }
        float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
        rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
        const float4 re = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
        const float4 ro = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
        if (vector && i + 8u <= in.width()) {
            Order::store8(rotated, columns, m, first + i, A::pack8(re, ro));
        } else {
            for (uint j = 0; j < 8u && i + j < in.width(); ++j)
                rot_row[first + i + j] = A::store(v[j]);
        }
    }
}

template <uint THREADS, typename Order, uint RHT_MODE, typename In>
inline float device_normalize_dual(thread const In &in, uint item, device uchar *rotated, device uchar *unrotated,
    uint columns, threadgroup float *partials, uint thread_index) {
    static_assert(THREADS % 32 == 0 && THREADS <= 1024, "a normalizing threadgroup is whole simdgroups");
    const uint m = item / in.groups(), group = item % in.groups();
    const float inverse = normalization_inverse<THREADS>(in, m, group, partials, thread_index);
    device_normalize_dual_with<THREADS, Order, RHT_MODE>(in, m, group, inverse, rotated, unrotated, columns,
        thread_index);
    return inverse;
}

template <uint THREADS, uint RHT_MODE, typename In>
inline float device_normalize_dual(thread const In &in, uint item, device uchar *rotated, device uchar *unrotated,
    uint columns, threadgroup float *partials, uint thread_index) {
    return device_normalize_dual<THREADS, RowOrder<typename In::activation>, RHT_MODE>(
        in, item, rotated, unrotated, columns, partials, thread_index);
}

// ---------------------------------------------------------------------------
// The in-threadgroup prologue of the GEMV row classes (M <= 16).
//
// A decode projection is one launch: every GEMV threadgroup reduces the norm
// groups of its (at most 16) activation rows itself and applies the prologue
// while staging. The RMS row norm (SharedNorm) is reduced first: its square
// sum is split into `In::parts` fixed parts
// (`In::squares`: each lane sums its share in order, then one simd_sum);
// simdgroup (item % SG) reduces part `item`, and the staging adds a group's
// parts in a fixed tree. The inverses (and hence every rounded activation)
// therefore do not depend on the threadgroup shape. `squares` is
// PROJECTION_SQUARES_SHARED threadgroup memory for `slots` = groups * parts
// per row; the opening barrier of the GEMV and batched GEMV bodies publishes
// it to their staging (a simdgroup that owns no part issues its first weight
// loads meanwhile).
#define PROJECTION_SQUARES_SHARED(name, slots) threadgroup float name[16 * (slots)]

template <typename In>
inline void threadgroup_squares_runtime(thread const In &in, uint m_rows, threadgroup float *squares,
    uint simdgroups, uint sg, uint lane) {
    uint slots = in.groups() * In::parts;
    for (uint item = sg; item < m_rows * slots; item += simdgroups) {
        uint slot = item % slots;
        float sum = simd_sum(in.squares(item / slots, slot / In::parts, slot % In::parts, lane));
        if (lane == 0)
            squares[item] = sum;
    }
}

template <uint SG, typename In>
inline void threadgroup_squares(thread const In &in, uint m_rows, threadgroup float *squares, uint sg,
    uint lane) {
    threadgroup_squares_runtime(in, m_rows, squares, SG, sg, lane);
}

// A normed prologue with its rows' partial square sums in threadgroup memory
// (from threadgroup_squares), read by the GEMV staging as a plain operand.
template <typename In>
struct SharedNorm {
    typedef typename In::activation activation;
    In in;
    threadgroup const float *squares;
    void load8(uint m, uint k, float, thread float4 &even, thread float4 &odd) const {
        uint group = min(k / in.width(), in.groups() - 1u);
        float sum = sum_parts<In::parts>(squares + (m * in.groups() + group) * In::parts);
        in.load8(m, k, metal::rsqrt(sum / float(in.width()) + in.epsilon()), even, odd);
    }
};

// Every norm group's inverse of the `m_rows` rows, from the square sums of
// `threadgroup_squares` (after a barrier publishes them), exactly as
// SharedNorm applies it: inverses[m * stride0 + group * stride1].
template <typename In>
inline void publish_inverses(thread const In &in, uint m_rows, threadgroup const float *squares,
    element::Out<element::F32> inverses, ulong stride0, ulong stride1, uint thread_index, uint threads) {
    for (uint item = thread_index; item < m_rows * in.groups(); item += threads) {
        uint m = item / in.groups(), group = item % in.groups();
        float sum = sum_parts<In::parts>(squares + item * In::parts);
        inverses.put(ulong(m) * stride0 + ulong(group) * stride1,
            metal::rsqrt(sum / float(in.width()) + in.epsilon()));
    }
}

// `in` as a SharedNorm over `squares`. The operand's type is deduced from a
// value: `decltype` of a local carries its address space under Metal 4.1,
// which a field's type may not.
template <typename In>
inline SharedNorm<In> shared_norm(In in, threadgroup const float *squares) {
    return SharedNorm<In>{in, squares};
}

// ---------------------------------------------------------------------------
// The operand rows of a product (the portable `operand_rows`): its
// prologue's rows as they are, or, when its weights take NVFP4 operands
// (`operands<packets::Wn_OPERANDS_NVFP4>`), as NVFP4 operands (stage.h).
//
// `rows` is the GEMV row classes' (M <= 16; every thread of the threadgroup
// calls it): after the squares pass (whose
// barrier it issues) simdgroup m % simdgroups reduces row m's largest
// magnitude over its `columns` into `globals` (PROJECTION_OPERANDS_SHARED,
// one float a row when NVFP4), which the opening barrier of the GEMV body
// publishes to its staging. `normalize` is a normalizing threadgroup's
// (`device_normalize`, one norm group per row): the row's largest magnitude
// under its inverse, reduced across the threadgroup through `partials`,
// then the row formed.
#define PROJECTION_OPERANDS_SHARED(name, RECIPE) threadgroup float name[((RECIPE) == 1 || (RECIPE) == 2) ? 16 : 1]

template <int RECIPE>
struct operands;
template <>
struct operands<0> {
    template <typename In>
    static In rows(In in, uint, uint, threadgroup float *, uint, uint, uint) {
        return in;
    }
    template <typename In>
    static In lone_row(In in, uint, uint) {
        return in;
    }
    template <uint THREADS, typename Order, typename In>
    static void normalize(thread const In &in, uint item, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        device_normalize<THREADS, Order>(in, item, x, columns, partials, thread_index);
    }
    template <uint THREADS, typename In>
    static void normalize(thread const In &in, uint item, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        normalize<THREADS, RowOrder<typename In::activation>>(in, item, x, columns, partials, thread_index);
    }
    template <uint THREADS, typename In>
    static void form(thread const In &in, uint m, device uchar *x, uint columns, threadgroup float *,
        uint thread_index) {
        device_normalize_with<THREADS, RowOrder<typename In::activation>>(in, m, 0, 0.0f, x, columns, thread_index);
    }
    template <uint THREADS, typename A>
    static void form_in_place(device uchar *, uint, threadgroup float *, uint) {}
};
template <bool FOUR_OVER_SIX_MAE>
struct nvfp4_operands_impl {
    template <typename In>
    static Nvfp4Rows<In, RowGlobals, FOUR_OVER_SIX_MAE> rows(In in, uint m_rows, uint columns,
        threadgroup float *globals, uint simdgroups, uint sg, uint lane) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = sg; m < m_rows; m += simdgroups) {
            uint amax = 0u;
            for (uint k = 8u * lane; k < columns; k += 256u) {
                float4 even, odd;
                in.load8(m, k, 0.0f, even, odd);
                amax = packets::magnitude_peak(amax, even, odd);
            }
            amax = simd_max(amax);
            if (lane == 0)
                globals[m] = packets::nvfp4::global_scale<FOUR_OVER_SIX_MAE>(as_type<float>(amax));
        }
        return Nvfp4Rows<In, RowGlobals, FOUR_OVER_SIX_MAE>{in, {globals}};
    }
    // Row 0 of `in` (`columns` values) as one simdgroup forms it alone: its
    // largest magnitude reduced across the simdgroup, without a barrier
    // (the decode down projections, `routed::project_channels`).
    template <typename In>
    static Nvfp4Rows<In, OneGlobal, FOUR_OVER_SIX_MAE> lone_row(In in, uint columns, uint lane) {
        uint amax = 0u;
        for (uint k = 8u * lane; k < columns; k += 256u) {
            float4 even, odd;
            in.load8(0, k, 0.0f, even, odd);
            amax = packets::magnitude_peak(amax, even, odd);
        }
        return Nvfp4Rows<In, OneGlobal, FOUR_OVER_SIX_MAE>{in, {packets::nvfp4::global_scale<FOUR_OVER_SIX_MAE>(as_type<float>(simd_max(amax)))}};
    }
    template <uint THREADS, typename In>
    static void normalize(thread const In &in, uint item, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        normalize<THREADS, RowOrder<typename In::activation>>(in, item, x, columns, partials, thread_index);
    }
    template <uint THREADS, typename Order, typename In>
    static void normalize(thread const In &in, uint item, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        const float inverse = normalization_inverse<THREADS>(in, item, 0, partials, thread_index);
        form_row<THREADS, Order>(in, item, inverse, x, columns, partials, thread_index);
    }
    // A plain operand's row m formed into x (a stage launch's threadgroup).
    template <uint THREADS, typename In>
    static void form(thread const In &in, uint m, device uchar *x, uint columns, threadgroup float *partials,
        uint thread_index) {
        form_row<THREADS, RowOrder<typename In::activation>>(in, m, 0.0f, x, columns, partials, thread_index);
    }
    // The A row at `row` (`columns` values) formed in place: each thread
    // reads and rewrites whole 16-value blocks, so no thread reads a value
    // another has rewritten (the grouped expert products a down projection
    // takes).
    template <uint THREADS, typename A>
    static void form_in_place(device uchar *row, uint columns, threadgroup float *partials, uint thread_index) {
        const Plain<A, AllRows> in{row, 0, 1, columns, {}};
        const float amax = row_maximum<THREADS>(in, 0, 0.0f, partials, thread_index);
        const Nvfp4Rows<Plain<A, AllRows>, OneGlobal, FOUR_OVER_SIX_MAE> formed{in, {packets::nvfp4::global_scale<FOUR_OVER_SIX_MAE>(amax)}};
        device typename A::storage *values = reinterpret_cast<device typename A::storage *>(row);
        for (uint block = 16u * thread_index; block < columns; block += 16u * THREADS) {
            float4 even[2], odd[2];
            formed.load8(0, block, 0.0f, even[0], odd[0]);
            formed.load8(0, block + 8u, 0.0f, even[1], odd[1]);
            for (uint j = 0; j < 16u && block + j < columns; ++j)
                values[block + j] = A::store((j & 1u) ? odd[j >> 3][(j & 7u) >> 1] : even[j >> 3][(j & 7u) >> 1]);
        }
    }

private:
    template <uint THREADS, typename In>
    static float row_maximum(thread const In &in, uint m, float inverse, threadgroup float *partials,
        uint thread_index) {
        static_assert(THREADS % 32u == 0 && THREADS / 32u <= 32u, "whole simdgroups, one partial each");
        uint amax = 0u;
        for (uint k = 8u * thread_index; k < in.width(); k += 8u * THREADS) {
            float4 even, odd;
            in.load8(m, k, inverse, even, odd);
            amax = packets::magnitude_peak(amax, even, odd);
        }
        amax = simd_max(amax);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index % 32u == 0)
            partials[thread_index / 32u] = as_type<float>(amax);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < THREADS / 32u; ++s)
            amax = metal::max(amax, as_type<uint>(partials[s]));
        return as_type<float>(amax);
    }
    template <uint THREADS, typename Order, typename In>
    static void form_row(thread const In &in, uint m, float inverse, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        const float amax = row_maximum<THREADS>(in, m, inverse, partials, thread_index);
        const Nvfp4Rows<In, OneGlobal, FOUR_OVER_SIX_MAE> formed{in, {packets::nvfp4::global_scale<FOUR_OVER_SIX_MAE>(amax)}};
        device_normalize_with<THREADS, Order>(formed, m, 0, inverse, x, columns, thread_index);
    }
};
template <>
struct operands<1> : nvfp4_operands_impl<false> {};
template <>
struct operands<2> : nvfp4_operands_impl<true> {};
template <>
struct operands<3> {
    template <typename In>
    static Mxfp8Rows<In> rows(In in, uint, uint, threadgroup float *, uint, uint, uint) {
        return Mxfp8Rows<In>{in};
    }
    template <typename In>
    static Mxfp8Rows<In> lone_row(In in, uint, uint) {
        return Mxfp8Rows<In>{in};
    }
    template <uint THREADS, typename In>
    static void normalize(thread const In &in, uint item, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        normalize<THREADS, RowOrder<typename In::activation>>(in, item, x, columns, partials, thread_index);
    }
    template <uint THREADS, typename Order, typename In>
    static void normalize(thread const In &in, uint item, device uchar *x, uint columns,
        threadgroup float *partials, uint thread_index) {
        const float inverse = normalization_inverse<THREADS>(in, item, 0, partials, thread_index);
        const Mxfp8Rows<In> formed{in};
        device_normalize_with<THREADS, Order>(formed, item, 0, inverse, x, columns, thread_index);
    }
    template <uint THREADS, typename In>
    static void form(thread const In &in, uint m, device uchar *x, uint columns, threadgroup float *,
        uint thread_index) {
        const Mxfp8Rows<In> formed{in};
        device_normalize_with<THREADS, RowOrder<typename In::activation>>(formed, m, 0, 0.0f, x, columns, thread_index);
    }
    template <uint THREADS, typename A>
    static void form_in_place(device uchar *row, uint columns, threadgroup float *, uint thread_index) {
        const Plain<A, AllRows> in{row, 0, 1, columns, {}};
        device typename A::storage *values = reinterpret_cast<device typename A::storage *>(row);
        for (uint block = 32u * thread_index; block < columns; block += 32u * THREADS) {
            float4 e[4], o[4];
            uint amax = 0u;
            for (uint q = 0u; q < 4u; ++q) {
                in.load8(0, block + q * 8u, 0.0f, e[q], o[q]);
                amax = packets::magnitude_peak(amax, e[q], o[q]);
            }
            const float s = packets::mxfp8::block_scale(amax);
            for (uint q = 0u; q < 4u; ++q) {
                const float4 qe = packets::mxfp8::values(e[q], s);
                const float4 qo = packets::mxfp8::values(o[q], s);
                for (uint j = 0u; j < 8u && block + q * 8u + j < columns; ++j)
                    values[block + q * 8u + j] = A::store((j & 1u) ? qo[j >> 1] : qe[j >> 1]);
            }
        }
    }
};

// An epilogue's loads that no sum feeds, which a GEMV whose lanes each emit
// at most one output issues with its first weight loads (`gemv_body`), so
// they are not a dependent round trip after the lane-group sum. The same
// values in the same arithmetic as the epilogue's own store. An epilogue
// that declares none (every one but `Mix`) stores as `emit` does.
struct no_early_values {};

template <typename Out>
struct early {
    typedef no_early_values values;
    static values load(thread const Out &, uint, uint) { return values{}; }
    static void store(thread const Out &out, uint m, uint n, float value, thread const values &) {
        out.store(m, n, value);
    }
};
template <typename N>
struct early<Mix<N>> {
    typedef typename Mix<N>::early values;
    static values load(thread const Mix<N> &out, uint m, uint n) { return out.load_early(m, n); }
    static void store(thread const Mix<N> &out, uint m, uint n, float value, thread const values &e) {
        out.store(m, n, value, e);
    }
};
template <typename N, bool FIRST_ROW, bool SECOND_ROW>
struct early<Scaled<Mix<N>, FIRST_ROW, SECOND_ROW>> {
    typedef typename Mix<N>::early values;
    static values load(thread const Scaled<Mix<N>, FIRST_ROW, SECOND_ROW> &out, uint m, uint n) {
        return out.out.load_early(m, n);
    }
    static void store(thread const Scaled<Mix<N>, FIRST_ROW, SECOND_ROW> &out, uint m, uint n, float value,
        thread const values &e) {
        out.out.store(m, n, value * out.first.at(n), e);
    }
};

template <typename Out>
inline void early_store(thread const Out &out, uint m, uint n, float value,
    thread const typename early<Out>::values &e) {
    early<Out>::store(out, m, n, value, e);
}

// The epilogue call of every projection body: plain epilogues store one
// sum; paired epilogues combine gate and up.
template <bool PAIRED>
struct emit;
template <>
struct emit<false> {
    template <typename Out>
    static void run(thread const Out &out, uint m, uint n, float value, float) { out.store(m, n, value); }
};
template <>
struct emit<true> {
    template <typename Out>
    static void run(thread const Out &out, uint m, uint n, float gate, float up) {
        out.store_pair(m, n, gate, up);
    }
};

// ---------------------------------------------------------------------------
// GEMM.
//
// A TM x TN output tile per threadgroup of simdgroups that each own an
// 32 x SN sub-tile (SN = 32, or 16 when TM = 32, so every simdgroup of a
// 32-row tile spans all its rows), stepping K by 32. The A tile holds the
// plain operand's storage words unchanged (bf16 or f16: no conversion) and
// the B tile the weights decoded to half once per tile; both sit in one
// threadgroup staging buffer with rows padded to 40 elements, so the lanes'
// fragment reads are free of bank conflicts. While the simdgroups run the MMA
// chain of step t, every thread already holds step t + 1's activation words
// and raw weight packets in registers, loaded before the chain; it stores
// them into the buffer after the chain's barrier. Each lane reads its own two
// elements of every fragment, and the matrix units multiply A (bf16 or f16)
// by half into F32 accumulators. The tile shape changes no result: every
// output is the same ascending-K chain of 8-deep MMAs.
//
// Tiles past the last row (`m_rows`) are cheap: their activation rows are
// never read, and each simdgroup multiplies only its fragment rows (8 rows
// each) that hold a live row, so a grouped expert block of few rows costs
// its live fragments' MMAs, not the tile's.
//
// A GEMM launch declares max(TM, 64) * TN / 32 threads.

constant constexpr uint gemm_k = 32;
#if SEISMIC_HAS_TENSOR_OPS
constant constexpr uint gemm_lda = gemm_k;
#else
constant constexpr uint gemm_lda = gemm_k + 8;
#endif
constant constexpr uint gemm_step_halves = gemm_k / 16;   // half-packets (16 codes) per step and row

// The fixed geometry of the 17..64-row GEMM launches (`…_gemm_small`): few
// threadgroups at small M, so the narrowest tile and, for the N = 2560 output
// projections, a 4-way K split fill the device. Larger row counts run the tuned
// TILE_M x TILE_N (x SPLIT) launch.
constant constexpr uint small_tile_m = 32;
constant constexpr uint small_tile_n = 64;
constant constexpr uint small_split = 4;

template <uint TM, uint TN>
struct gemm_tile {
#if SEISMIC_HAS_TENSOR_OPS
    static_assert((TM == 16u || TM % 32u == 0u) && TN % 32u == 0u,
        "GEMM tiles are multiples of 32 (or TM = 16 on tensor ops)");
    static constant constexpr uint fm = TM >= 32u ? 4u : 2u;
#else
    static_assert(TM % 32u == 0u && TN % 32u == 0u, "GEMM tiles are multiples of 32");
    static constant constexpr uint fm = 4u;
#endif
    // A simdgroup's sub-tile: fm x fn fragments (32 x 32, or 32 x 16 when
    // TM = 32, or 16 x 32 when TM = 16 on tensor ops so 2 simdgroups = 64
    // threads stage all 64 A uint4s and all 64 B packets with zero idle lanes);
    // wm x wn simdgroups.
    static constant constexpr uint fn = (TM >= 64u || TM == 16u) ? 4u : 2u;
    static constant constexpr uint wm = TM / (8u * fm);
    static constant constexpr uint wn = TN / (8u * fn);
    static constant constexpr uint threads = wm * wn * 32u;
    // Whether the one-row fast path (`gemm_row_run`) applies to this tile:
    // simdgroup-matrix devices only, where every simdgroup owns 16 weight rows.
    static constant constexpr bool one_row = !SEISMIC_HAS_TENSOR_OPS && threads == TN * 2u;
    // 8-column activation words one thread stages per step.
    static constant constexpr uint a_items = (TM * (gemm_k / 8u) + threads - 1u) / threads;
    static constant constexpr uint bytes = (TM + TN) * gemm_lda * 2u;
    static constant constexpr uint shared_bytes = bytes;
};

// Threadgroup storage of one TM x TN GEMM threadgroup, as `threadgroup uchar *name`.
#define PROJECTION_GEMM_SHARED(name, TM, TN)                                                        \
    threadgroup float4 name##_words[projection::gemm_tile<TM, TN>::shared_bytes / 16];              \
    threadgroup uchar *name = reinterpret_cast<threadgroup uchar *>(name##_words)

// Whether W is a dense 16-bit weight (f16 or bf16) that `gemm` stages directly
// without 32-element packet decoding or f32 -> half round-trips.
template <typename W>
struct gemm_dense16 {
    static constant constexpr bool value = false;
    typedef half native;
    typedef element::F16 elem;
};
template <typename E>
struct gemm_dense16<packets::Dense<E>> {
    static constant constexpr bool value = (E::bytes == 2u);
    typedef typename E::native native;
    typedef E elem;
};

// Shared-memory B element type for a GEMM tile of activation element `A` and
// weights `W` (and `U` when `PAIRED`): native `bfloat` when `A` is `bfloat`
// and every weight reconstructs bit-exactly into `bfloat` (`Dense<Bf16>` and
// unbiased `MXFP4` with `E8M0` scales, preserving full F32 exponent range with
// zero mantissa loss), else `half` (10-bit mantissa, mixing with both `half`
// and `bfloat` activations in `simdgroup_multiply_accumulate`).
template <typename A, typename W, typename U, bool PAIRED>
struct gemm_b_element {
    static constant constexpr bool bf16 =
        metal::is_same<A, bfloat>::value
        && packets::bf16_exact<W>::value && !packets::HalfPacket<W>::direct_half
        && (!PAIRED || (packets::bf16_exact<U>::value && !packets::HalfPacket<U>::direct_half));
    typedef typename metal::conditional<bf16, bfloat, half>::type type;
};

// The staging buffer's A tile (activation scalars E) and B tile (B = half or bfloat).
template <uint TM, uint TN, typename E, typename B = half>
struct gemm_buffer {
    threadgroup E *a;
    threadgroup B *b;
    static gemm_buffer at(threadgroup uchar *base) {
        gemm_buffer buffer;
        buffer.a = reinterpret_cast<threadgroup E *>(base);
        buffer.b = reinterpret_cast<threadgroup B *>(buffer.a + TM * gemm_lda);
        return buffer;
    }
};

// Pre-resolved activation row access for the GEMM K-loop: avoids repeating
// gather (`order[]` / `rows.at(m)`) and 64-bit row stride arithmetic on every
// K-step. Default delegates to `in.words8(m, k)`.
template <typename In>
struct gemm_row_access {
    typedef uint handle;
    static handle locate(thread const In &, uint m) { return m; }
    static uint4 words8(thread const In &in, handle h, uint k) { return in.words8(h, k); }
};

template <typename A, typename Rows>
struct gemm_row_access<Plain<A, Rows>> {
    typedef device const typename A::storage *handle;
    static handle locate(thread const Plain<A, Rows> &in, uint m) {
        return reinterpret_cast<device const typename A::storage *>(in.x) + ulong(in.rows.at(m)) * in.stride0;
    }
    static uint4 words8(thread const Plain<A, Rows> &in, handle row, uint k) {
        return words8_storage<A>(row, in.stride1, k, in.columns, in.stride1 == 1 && (in.stride0 & 7u) == 0);
    }
};

// Activation words one thread stages per step: item i is columns
// 8 * (i % (gemm_k / 8)) .. of the tile's row i / (gemm_k / 8), as the
// operand's `words8`.
template <uint ITEMS>
struct gemm_a_registers {
    uint4 words[ITEMS];
};

template <uint TM, uint THREADS, uint ITEMS, typename In>
struct gemm_a_rows {
    typedef typename gemm_row_access<In>::handle handle;
    handle row[ITEMS];
    bool valid[ITEMS];
    static gemm_a_rows prepare(thread const In &in, uint m0, uint m_rows, uint thread_index) {
        constexpr uint parts = gemm_k / 8u;
        gemm_a_rows out;
        PROJECTION_UNROLL
        for (uint j = 0; j < ITEMS; ++j) {
            uint item = thread_index + j * THREADS;
            uint r = item / parts;
            out.valid[j] = (ITEMS * THREADS == TM * parts || r < TM) && m0 + r < m_rows;
            if (out.valid[j])
                out.row[j] = gemm_row_access<In>::locate(in, m0 + r);
        }
        return out;
    }
};

template <uint TM, uint THREADS, uint ITEMS, typename In>
inline void gemm_load_a(thread const In &in, thread const gemm_a_rows<TM, THREADS, ITEMS, In> &rows, uint k0, uint k,
    uint thread_index, thread gemm_a_registers<ITEMS> &regs) {
    constexpr uint parts = gemm_k / 8u;
    PROJECTION_UNROLL
    for (uint j = 0; j < ITEMS; ++j) {
        uint item = thread_index + j * THREADS;
        uint column = k0 + 8u * (item % parts);
        regs.words[j] = (rows.valid[j] && column < k) ? gemm_row_access<In>::words8(in, rows.row[j], column) : uint4(0);
    }
}

template <uint TM, uint THREADS, uint ITEMS, typename In>
inline void gemm_load_a(thread const In &in, uint m0, uint m_rows, uint k0, uint k, uint thread_index,
    thread gemm_a_registers<ITEMS> &regs) {
    constexpr uint parts = gemm_k / 8u;
    PROJECTION_UNROLL
    for (uint j = 0; j < ITEMS; ++j) {
        uint item = thread_index + j * THREADS;
        uint row = item / parts, column = k0 + 8u * (item % parts);
        bool inside = (ITEMS * THREADS == TM * parts || row < TM) && m0 + row < m_rows && column < k;
        regs.words[j] = inside ? in.words8(m0 + row, column) : uint4(0);
    }
}

template <uint TM, uint THREADS, uint ITEMS, typename E>
inline void gemm_store_a(thread const gemm_a_registers<ITEMS> &regs, threadgroup E *a, uint thread_index) {
    constexpr uint parts = gemm_k / 8u;
    PROJECTION_UNROLL
    for (uint j = 0; j < ITEMS; ++j) {
        uint item = thread_index + j * THREADS;
        uint row = item / parts;
        if (ITEMS * THREADS == TM * parts || row < TM)
            *reinterpret_cast<threadgroup uint4 *>(a + row * gemm_lda + 8u * (item % parts)) = regs.words[j];
    }
}

// B-staging mode:
//   0: generic quantized — one thread per full 32-element packet (zero duplicate loads).
//   1: dense 16-bit — one thread per 16-element half-packet (two uint4 loads).
//   2: half-direct — one thread per 16-element half-packet (`packets::HalfPacket<W>`, decoded at store).
//   3: pre-decoded half-direct — on Metal 4 tensor ops, decode `values_half4` during load so decode ALU
//      overlaps `matmul2d` and `gemm_store_b` is four contiguous SLM `half4` stores.
template <typename W>
constexpr uint gemm_b_mode() {
#if SEISMIC_HAS_TENSOR_OPS
    return gemm_dense16<W>::value ? 1u
        : (packets::HalfPacket<W>::supported
            ? (packets::HalfPacket<W>::predecode_half ? 3u : 2u)
            : 0u);
#else
    return gemm_dense16<W>::value ? 1u : (packets::HalfPacket<W>::supported ? 2u : 0u);
#endif
}

template <typename W, uint THREADS>
constexpr uint gemm_b_items(uint count) {
    return gemm_b_mode<W>() == 0u
        ? (count + THREADS - 1u) / THREADS
        : (count * gemm_step_halves + THREADS - 1u) / THREADS;
}

// Weight packets one thread stages per step. Mode 0 loads one full 32-element
// packet per thread (`local = item`), keeping its coefficient run in registers
// across steps; mode 1 loads one 16-element dense half-packet; mode 2 loads
// one 16-element direct half-packet (`packets::HalfPacket<W>`); mode 3 decodes
// one 16-element direct half-packet to four `half4`s during load.
template <typename W, uint COUNT, uint MODE = gemm_b_mode<W>()>
struct gemm_b_registers {
    typename W::packet packet[COUNT];
    typename packets::Block<W>::state run[COUNT];
    bool valid[COUNT];
};

template <typename W, uint COUNT>
struct gemm_b_registers<W, COUNT, 1u> {
    uint4 words[COUNT][2];
};

template <typename W, uint COUNT>
struct gemm_b_registers<W, COUNT, 2u> {
    typename packets::HalfPacket<W>::half_packet half_pkt[COUNT];
    bool valid[COUNT];
};

template <typename W, uint COUNT>
struct gemm_b_registers<W, COUNT, 3u> {
    half4 vals[COUNT][4];
};

template <typename W, uint COUNT>
struct gemm_b_registers<W, COUNT, 4u> {
    typename packets::SuperblockPacket<W>::superblock_packet sb_pkt[COUNT];
    typename packets::SuperblockPacket<W>::run_state sb_run[COUNT];
    bool valid[COUNT];
};

// Whether a TM-row tile keeps coefficient runs. On tensor operations the
// matrix accumulators live in the tensor register file, so every tile keeps
// its runs (avoiding 8x redundant superblock header loads). On simdgroup
// matrices a staging thread carries its runs beside its fragments: a 32-row
// tile has no registers to spare (the runs cost it 6-17% on Apple GPU family
// 7), nor has a paired tile with a run per stream (2% on family 9), so those
// load every packet's coefficients as before.
template <uint TM, bool PAIRED>
constexpr bool gemm_runs() {
    return SEISMIC_HAS_TENSOR_OPS || (TM >= 64 && !PAIRED);
}

// Pre-resolved weight row locations for the GEMM K-loop: avoids repeating
// `stored(n)` (row table lookup) and 64-bit `Rows16` tile modulo/stride math
// on every K-step.
template <typename W, uint THREADS, uint COUNT, bool FORCE_MODE0 = false>
struct gemm_b_rows {
    typename Weights<W>::located_row row[COUNT];
    bool valid[COUNT];
    static gemm_b_rows prepare(thread const Weights<W> &w, uint first, uint count, uint rows, uint thread_index) {
        gemm_b_rows out;
        PROJECTION_UNROLL
        for (uint j = 0; j < COUNT; ++j) {
            uint item = thread_index + j * THREADS;
            uint local = (FORCE_MODE0 || gemm_b_mode<W>() == 0u) ? item : (item / gemm_step_halves);
            out.valid[j] = local < count;
            if (out.valid[j])
                out.row[j] = w.locate_row(min(first + local, rows - 1u));
        }
        return out;
    }
};

// Loads the step at column k0. Mode 0: one thread per full 32-element packet
// (zero duplicate loads). With RUNS, `fresh` on a tile's first step opens its
// coefficient runs wherever in a run it starts, and later steps open a run as
// they enter it.
template <typename W, uint THREADS, uint COUNT, bool RUNS, bool FORCE_MODE0>
inline void gemm_load_b(thread const Weights<W> &w, thread const gemm_b_rows<W, THREADS, COUNT, FORCE_MODE0> &b_rows,
    uint k0, uint k, uint, bool fresh, thread gemm_b_registers<W, COUNT, 0u> &regs) {
    uint p = k0 / 32u;
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        regs.valid[j] = b_rows.valid[j] && 32u * p < k;
        if (regs.valid[j]) {
            const auto loc = w.at_row(b_rows.row[j]);
            if (RUNS) {
                if (fresh || p % packets::Block<W>::packets == 0)
                    regs.run[j] = w.run(loc, p);
                regs.packet[j] = w.packet(loc, p, regs.run[j]);
            } else {
                regs.packet[j] = w.packet(loc, p);
            }
        }
    }
}

template <typename W, uint THREADS, uint COUNT, bool RUNS>
inline void gemm_load_b(thread const Weights<W> &w, thread const gemm_b_rows<W, THREADS, COUNT> &b_rows, uint k0,
    uint k, uint thread_index, bool, thread gemm_b_registers<W, COUNT, 1u> &regs) {
    typedef typename gemm_dense16<W>::elem WE;
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint item = thread_index + j * THREADS;
        uint half_index = item % gemm_step_halves;
        uint col = k0 + 16u * half_index;
        if (b_rows.valid[j] && col < k) {
            const auto at = w.at_row(b_rows.row[j]);
            const packets::weight_bytes ptr = packets::Dense<WE>::row_values(at) + ulong(col) * 2u;
            if (col + 16u <= k && packets::Dense<WE>::aligned16(at)) {
                const auto v = slab::as<uint4>(ptr);
                regs.words[j][0] = v[0];
                regs.words[j][1] = v[1];
            } else {
                const auto s = slab::as<ushort>(ptr);
                PROJECTION_UNROLL
                for (uint p = 0; p < 2u; ++p) {
                    const uint c = col + 8u * p;
                    const ushort4 lo = ushort4(
                        c + 0u < k ? s[8u * p + 0u] : ushort(0),
                        c + 1u < k ? s[8u * p + 1u] : ushort(0),
                        c + 2u < k ? s[8u * p + 2u] : ushort(0),
                        c + 3u < k ? s[8u * p + 3u] : ushort(0));
                    const ushort4 hi = ushort4(
                        c + 4u < k ? s[8u * p + 4u] : ushort(0),
                        c + 5u < k ? s[8u * p + 5u] : ushort(0),
                        c + 6u < k ? s[8u * p + 6u] : ushort(0),
                        c + 7u < k ? s[8u * p + 7u] : ushort(0));
                    regs.words[j][p] = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
                }
            }
        } else {
            regs.words[j][0] = uint4(0);
            regs.words[j][1] = uint4(0);
        }
    }
}

template <typename W, uint THREADS, uint COUNT, bool RUNS>
inline void gemm_load_b(thread const Weights<W> &w, thread const gemm_b_rows<W, THREADS, COUNT> &b_rows, uint k0,
    uint k, uint thread_index, bool, thread gemm_b_registers<W, COUNT, 2u> &regs) {
    uint p = k0 / 32u;
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint item = thread_index + j * THREADS;
        uint half_index = item % gemm_step_halves;
        regs.valid[j] = b_rows.valid[j] && (k0 + 16u * half_index) < k;
        if (regs.valid[j])
            regs.half_pkt[j] = packets::HalfPacket<W>::load(w.at_row(b_rows.row[j]), p, half_index);
    }
}

template <typename W, uint THREADS, uint COUNT, bool RUNS>
inline void gemm_load_b(thread const Weights<W> &w, thread const gemm_b_rows<W, THREADS, COUNT> &b_rows, uint k0,
    uint k, uint thread_index, bool, thread gemm_b_registers<W, COUNT, 3u> &regs) {
    uint p = k0 / 32u;
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint item = thread_index + j * THREADS;
        uint half_index = item % gemm_step_halves;
        if (b_rows.valid[j] && (k0 + 16u * half_index) < k) {
            const auto hp = packets::HalfPacket<W>::load(w.at_row(b_rows.row[j]), p, half_index);
            packets::HalfPacket<W>::values_half4(hp, 0u, regs.vals[j][0], regs.vals[j][1]);
            packets::HalfPacket<W>::values_half4(hp, 1u, regs.vals[j][2], regs.vals[j][3]);
        } else {
            regs.vals[j][0] = half4(0.0h);
            regs.vals[j][1] = half4(0.0h);
            regs.vals[j][2] = half4(0.0h);
            regs.vals[j][3] = half4(0.0h);
        }
    }
}

template <typename W, uint THREADS, uint COUNT, bool RUNS, bool FORCE_MODE0>
inline void gemm_load_b(thread const Weights<W> &w, thread const gemm_b_rows<W, THREADS, COUNT, FORCE_MODE0> &b_rows,
    uint k0, uint k, uint, bool fresh, thread gemm_b_registers<W, COUNT, 4u> &regs) {
    uint p = k0 / 32u;
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        regs.valid[j] = b_rows.valid[j] && 32u * p < k;
        if (regs.valid[j]) {
            const auto loc = w.at_row(b_rows.row[j]);
            if (fresh || (p & 7u) == 0u)
                regs.sb_run[j] = packets::SuperblockPacket<W>::start(loc, p);
            regs.sb_pkt[j] = packets::SuperblockPacket<W>::load(loc, p, regs.sb_run[j]);
        }
    }
}

// Step `step` of a packet into its 8 columns of B tile row `row`, as every
// GEMM form stages it: the packet's values (`W::values`), converted to `B`.
template <typename W, typename B>
inline void gemm_store_step(thread const typename W::packet &k, uint step, threadgroup B *row) {
    float4 even, odd;
    W::values(k, step, even, odd);
    threadgroup vec<B, 4> *out = reinterpret_cast<threadgroup vec<B, 4> *>(row + 8u * step);
    out[0] = vec<B, 4>(B(even.x), B(odd.x), B(even.y), B(odd.y));
    out[1] = vec<B, 4>(B(even.z), B(odd.z), B(even.w), B(odd.w));
}

// Decode the staged packets (`gemm_store_step`). Local
// row r of this tensor becomes tile row tile_row0 + r * spacing (a paired
// tile interleaves gate and up rows).
template <typename W, uint THREADS, uint COUNT, typename B>
inline void gemm_store_b(thread const gemm_b_registers<W, COUNT, 0u> &regs, uint count, uint tile_row0,
    uint spacing, threadgroup B *b, uint thread_index) {
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint local = thread_index + j * THREADS;
        if (local >= count)
            continue;
        uint tile_row = tile_row0 + local * spacing;
        threadgroup B *row = b + tile_row * gemm_lda;
        if (regs.valid[j]) {
            PROJECTION_UNROLL
            for (uint s = 0; s < 4u; ++s)
                gemm_store_step<W>(regs.packet[j], s, row);
        } else {
            threadgroup vec<B, 4> *out = reinterpret_cast<threadgroup vec<B, 4> *>(row);
            PROJECTION_UNROLL
            for (uint s = 0; s < 8u; ++s)
                out[s] = vec<B, 4>(B(0.0f));
        }
    }
}

template <typename W, uint THREADS, uint COUNT, typename B>
inline void gemm_store_b(thread const gemm_b_registers<W, COUNT, 1u> &regs, uint count, uint tile_row0,
    uint spacing, threadgroup B *b, uint thread_index) {
    typedef typename gemm_dense16<W>::elem WE;
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint item = thread_index + j * THREADS;
        uint local = item / gemm_step_halves, half_index = item % gemm_step_halves;
        if (local >= count)
            continue;
        uint tile_row = tile_row0 + local * spacing;
        if constexpr (metal::is_same<B, typename WE::native>::value) {
            threadgroup uint4 *out = reinterpret_cast<threadgroup uint4 *>(b + tile_row * gemm_lda + 16u * half_index);
            out[0] = regs.words[j][0];
            out[1] = regs.words[j][1];
        } else {
            threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(
                reinterpret_cast<threadgroup half *>(b) + tile_row * gemm_lda + 16u * half_index);
            PROJECTION_UNROLL
            for (uint p = 0; p < 2u; ++p) {
                const ushort4 lo = as_type<ushort4>(regs.words[j][p].xy);
                const ushort4 hi = as_type<ushort4>(regs.words[j][p].zw);
                out[2u * p] = half4(half(WE::load(lo.x)), half(WE::load(lo.y)), half(WE::load(lo.z)), half(WE::load(lo.w)));
                out[2u * p + 1u] = half4(half(WE::load(hi.x)), half(WE::load(hi.y)), half(WE::load(hi.z)), half(WE::load(hi.w)));
            }
        }
    }
}

template <typename W, uint THREADS, uint COUNT, typename B>
inline void gemm_store_b(thread const gemm_b_registers<W, COUNT, 2u> &regs, uint count, uint tile_row0,
    uint spacing, threadgroup B *b, uint thread_index, threadgroup const uint * = nullptr) {
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint item = thread_index + j * THREADS;
        uint local = item / gemm_step_halves, half_index = item % gemm_step_halves;
        if (local >= count)
            continue;
        uint tile_row = tile_row0 + local * spacing;
        threadgroup B *dst = b + tile_row * gemm_lda + 16u * half_index;
        if (regs.valid[j]) {
            if constexpr (packets::HalfPacket<W>::direct_half) {
                PROJECTION_UNROLL
                for (uint step = 0; step < 2u; ++step) {
                    half4 lo, hi;
                    packets::HalfPacket<W>::values_half4(regs.half_pkt[j], step, lo, hi);
                    threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(
                        reinterpret_cast<threadgroup half *>(dst) + 8u * step);
                    out[0] = lo;
                    out[1] = hi;
                }
            } else {
                PROJECTION_UNROLL
                for (uint step = 0; step < 2u; ++step) {
                    float4 even, odd;
                    packets::HalfPacket<W>::values(regs.half_pkt[j], step, even, odd);
                    threadgroup vec<B, 4> *out = reinterpret_cast<threadgroup vec<B, 4> *>(dst + 8u * step);
                    out[0] = vec<B, 4>(B(even.x), B(odd.x), B(even.y), B(odd.y));
                    out[1] = vec<B, 4>(B(even.z), B(odd.z), B(even.w), B(odd.w));
                }
            }
        } else {
            threadgroup vec<B, 4> *out = reinterpret_cast<threadgroup vec<B, 4> *>(dst);
            PROJECTION_UNROLL
            for (uint step = 0; step < 4u; ++step)
                out[step] = vec<B, 4>(B(0.0f));
        }
    }
}

template <typename W, uint THREADS, uint COUNT, typename B>
inline void gemm_store_b(thread const gemm_b_registers<W, COUNT, 3u> &regs, uint count, uint tile_row0,
    uint spacing, threadgroup B *b, uint thread_index, threadgroup const uint * = nullptr) {
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint item = thread_index + j * THREADS;
        uint local = item / gemm_step_halves, half_index = item % gemm_step_halves;
        if (local >= count)
            continue;
        uint tile_row = tile_row0 + local * spacing;
        threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(
            reinterpret_cast<threadgroup half *>(b) + tile_row * gemm_lda + 16u * half_index);
        out[0] = regs.vals[j][0];
        out[1] = regs.vals[j][1];
        out[2] = regs.vals[j][2];
        out[3] = regs.vals[j][3];
    }
}

// Fragment coordinates of a simdgroup 8x8 matrix element pair: the lane holds
// row y, columns x and x + 1.
inline ushort2 fragment_coordinate(uint lane) {
    ushort q = ushort(lane / 4u);
    ushort row = (q & 4u) + ((lane / 2u) % 4u);
    ushort column = (q & 2u) * 2u + (lane % 2u) * 2u;
    return ushort2(column, row);
}

// The lane holding elements (row, column) and (row, column + 1) of an 8x8
// fragment, for even `column`: the inverse of `fragment_coordinate`.
inline ushort fragment_lane(ushort column, ushort row) {
    return ((column >> 1) & 1u) | ((row & 1u) << 1) | ((row & 2u) << 1) | ((column & 4u) << 1)
        | ((row & 4u) << 2);
}

// The fragments a simdgroup owns: fm x fn fragments of the sub-tile at tile
// row (sg / wn) * 8 * fm, column (sg % wn) * 8 * fn. A lane holds tile rows
// row(i) and columns column(j), column(j) + 1.
template <uint TM, uint TN>
struct gemm_fragments {
    typedef gemm_tile<TM, TN> tile;
    uint row0, column0;
    ushort2 coordinate;
    gemm_fragments() = default;
    gemm_fragments(uint sg, uint lane) {
        row0 = (sg / tile::wn) * 8u * tile::fm;
        column0 = (sg % tile::wn) * 8u * tile::fn;
        coordinate = fragment_coordinate(lane);
    }
    uint row(uint i) const { return row0 + 8u * i + coordinate.y; }
    uint column(uint j) const { return column0 + 8u * j + coordinate.x; }
};

// The MMA chain of one staged step into the accumulators. Lane (y, x) reads
// its A pair from row y, columns x, x + 1 and its B pair from B rows (weight
// rows) x, x + 1 at column y. Only the first FM fragment rows are multiplied.
template <uint TM, uint TN>
using gemm_accumulators = simdgroup_float8x8[gemm_tile<TM, TN>::fm][gemm_tile<TM, TN>::fn];

// The B fragment of B tile rows n .. n + 7 at columns k .. k + 7, `at`
// being this lane's element (row n + x, column k + y): it holds rows x and
// x + 1 at column y.
template <typename B>
inline simdgroup_matrix<B, 8, 8> gemm_b_fragment(threadgroup const B *at) {
    simdgroup_matrix<B, 8, 8> b;
    reinterpret_cast<thread vec<B, 2> &>(b.thread_elements()) = vec<B, 2>(at[0], at[gemm_lda]);
    return b;
}

template <uint TM, uint TN, typename E, typename B, uint FM>
inline void gemm_multiply(gemm_buffer<TM, TN, E, B> buffer, gemm_fragments<TM, TN> at,
    thread gemm_accumulators<TM, TN> &acc) {
    constexpr uint FN = gemm_tile<TM, TN>::fn;
    threadgroup const E *a_lane = buffer.a + (at.row0 + at.coordinate.y) * gemm_lda + at.coordinate.x;
    threadgroup const B *b_lane = buffer.b + (at.column0 + at.coordinate.x) * gemm_lda + at.coordinate.y;
    PROJECTION_UNROLL
    for (uint step = 0; step < gemm_k / 8u; ++step) {
        uint kk = step * 8u;
        simdgroup_matrix<E, 8, 8> a[FM];
        simdgroup_matrix<B, 8, 8> b[FN];
        PROJECTION_UNROLL
        for (uint i = 0; i < FM; ++i)
            reinterpret_cast<thread vec<E, 2> &>(a[i].thread_elements()) =
                *reinterpret_cast<threadgroup const vec<E, 2> *>(a_lane + 8u * i * gemm_lda + kk);
        PROJECTION_UNROLL
        for (uint j = 0; j < FN; ++j)
            b[j] = gemm_b_fragment<B>(b_lane + 8u * j * gemm_lda + kk);
        PROJECTION_UNROLL
        for (uint i = 0; i < FM; ++i)
            PROJECTION_UNROLL
            for (uint j = 0; j < FN; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
}

// The fragment rows of a simdgroup that hold rows before `m_rows` (tile rows
// from m0), 0 ..= fm. The multiply is instantiated per count, so a full tile
// runs the unbranched chain and a padded one only its live fragment rows.
template <uint TM, uint TN>
inline uint gemm_live_fragments(gemm_fragments<TM, TN> at, uint m0, uint m_rows) {
    constexpr uint FM = gemm_tile<TM, TN>::fm;
    uint first = m0 + at.row0;
    return first >= m_rows ? 0u : min(FM, (m_rows - first + 7u) / 8u);
}

template <uint TM, uint TN, typename E, typename B>
inline void gemm_multiply_live(gemm_buffer<TM, TN, E, B> buffer, gemm_fragments<TM, TN> at, uint live,
    thread gemm_accumulators<TM, TN> &acc) {
    static_assert(gemm_tile<TM, TN>::fm == 4, "live counts are instantiated for 4 fragment rows");
    switch (live) {
    case 4: gemm_multiply<TM, TN, E, B, 4>(buffer, at, acc); break;
    case 3: gemm_multiply<TM, TN, E, B, 3>(buffer, at, acc); break;
    case 2: gemm_multiply<TM, TN, E, B, 2>(buffer, at, acc); break;
    case 1: gemm_multiply<TM, TN, E, B, 1>(buffer, at, acc); break;
    default: break;
    }
}

// The fragment chain as GEMM accumulators: the simdgroup's fm x fn F32
// fragments, multiplied over its live fragment rows. `emit(f)` calls
// f(m, n, first, second) for each of the lane's outputs at tile row m: a
// plain tile's column n (`second` unused), a paired tile's feature n (gate
// `first`, up `second`, a fragment pair holding one feature).
template <uint TM, uint TN, typename E, bool PAIRED>
struct gemm_fragment_engine {
    typedef gemm_tile<TM, TN> tile;
    gemm_fragments<TM, TN> at;
    uint live;
    gemm_accumulators<TM, TN> acc;

    // The struct stays an aggregate and its accumulators are reached through
    // a thread reference: Metal 4.1 gives a member reached through `this` no
    // address space, and simdgroup matrices only assign and read in `thread`.
    static inline void zero(thread gemm_fragment_engine &self, uint sg, uint lane, uint m0, uint m_rows) {
        self.at = gemm_fragments<TM, TN>(sg, lane);
        self.live = gemm_live_fragments<TM, TN>(self.at, m0, m_rows);
        PROJECTION_UNROLL
        for (uint i = 0; i < tile::fm; ++i)
            PROJECTION_UNROLL
            for (uint j = 0; j < tile::fn; ++j)
                self.acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    template <typename F>
    static inline void emit(thread gemm_fragment_engine &self, thread const F &f) {
        PROJECTION_UNROLL
        for (uint i = 0; i < tile::fm; ++i) {
            PROJECTION_UNROLL
            for (uint j = 0; j < tile::fn; ++j) {
                float2 c = reinterpret_cast<thread float2 &>(self.acc[i][j].thread_elements());
                if (PAIRED) {
                    f(self.at.row(i), self.at.column(j) / 2u, c.x, c.y);
                } else {
                    f(self.at.row(i), self.at.column(j), c.x, 0.0f);
                    f(self.at.row(i), self.at.column(j) + 1u, c.y, 0.0f);
                }
            }
        }
    }
};

template <uint TM, uint TN, typename E, typename B, bool PAIRED>
inline void gemm_step(gemm_buffer<TM, TN, E, B> buffer, thread gemm_fragment_engine<TM, TN, E, PAIRED> &engine) {
    gemm_multiply_live<TM, TN, E, B>(buffer, engine.at, engine.live, engine.acc);
}

// Emitters of a finished tile (tile row m, column or feature n, from m0 and
// first): the epilogue of a plain or paired tile, or a split part's raw sums.
template <typename Out>
struct gemm_store {
    Out out;
    uint m0, m_rows, first, rows;
    void operator()(uint m, uint n, float value, float) const {
        if (m0 + m < m_rows && first + n < rows)
            out.store(m0 + m, first + n, value);
    }
};

template <typename Out>
struct EpilogueRound<gemm_store<Out>> {
    static constant constexpr bool CONDITIONAL = EpilogueRound<Out>::CONDITIONAL;
    static bool is_unrounded(thread const gemm_store<Out> &s) { return EpilogueRound<Out>::is_unrounded(s.out); }
    template <typename Inner>
    static gemm_store<Inner> rewrap(Inner inner, thread const gemm_store<Out> &s) {
        return gemm_store<Inner>{inner, s.m0, s.m_rows, s.first, s.rows};
    }
    static auto static_rounded(thread const gemm_store<Out> &s) {
        return rewrap(EpilogueRound<Out>::static_rounded(s.out), s);
    }
    static auto unrounded(thread const gemm_store<Out> &s) {
        return rewrap(EpilogueRound<Out>::unrounded(s.out), s);
    }
};

template <typename Out>
struct gemm_store_pair {
    Out out;
    uint m0, m_rows, first, rows;
    void operator()(uint m, uint n, float gate, float up) const {
        if (m0 + m < m_rows && first + n < rows)
            out.store_pair(m0 + m, first + n, gate, up);
    }
};

struct gemm_store_part {
    device float *own;
    uint m0, m_rows, first, rows;
    void operator()(uint m, uint n, float value, float) const {
        if (m0 + m < m_rows && first + n < rows)
            own[ulong(m0 + m) * rows + first + n] = value;
    }
};

// Flushes up to 8 16-bit elements from SLM to device output `y` at `base`,
// emitting a 16-byte vector store only when the destination pointer itself is
// 16-byte aligned and all 8 columns are valid.
template <typename A>
inline void gemm_flush8(element::Out<A> y, ulong base, uint c, uint valid_cols,
    threadgroup const ushort *slm_row) {
    if (((reinterpret_cast<ulong>(y.stored(base)) & 15ul) == 0ul) && c + 8u <= valid_cols) {
        y.put_raw8(base, *reinterpret_cast<threadgroup const uint4 *>(slm_row + c));
    } else {
        for (uint j = 0u; j < 8u && c + j < valid_cols; ++j)
            y.put_raw(base + j, as_type<typename A::storage>(slm_row[c + j]));
    }
}

// Trait for SLM-coalesced 16-byte epilogue stores in `gemm_tensor::emit`.
// Enabled for contiguous 16-bit (BF16/F16) epilogues; all other epilogues fall
// back to direct scalar `f(m, n, first, second)`.
template <typename F>
struct gemm_coalesce {
    static constant constexpr bool enabled = false;
};

template <typename A>
struct gemm_coalesce<gemm_store<Store<A>>> {
    static constant constexpr bool enabled = (A::bytes == 2u);
    static bool contiguous(thread const gemm_store<Store<A>> &f) { return f.out.stride1 == 1ul; }
    static uint tile_rows(thread const gemm_store<Store<A>> &f) {
        return f.m0 < f.m_rows ? (f.m_rows - f.m0) : 0u;
    }
    static uint tile_cols(thread const gemm_store<Store<A>> &f) {
        return f.first < f.rows ? (f.rows - f.first) : 0u;
    }
    static ushort encode(thread const gemm_store<Store<A>> &, uint, float value, float) {
        return as_type<ushort>(A::store(value));
    }
    static void flush8(thread const gemm_store<Store<A>> &f, uint m, uint c, uint valid_cols,
        threadgroup const ushort *slm_row) {
        const ulong base = ulong(f.m0 + m) * f.out.stride0 + f.out.column + ulong(f.first + c);
        gemm_flush8(f.out.y, base, c, valid_cols, slm_row);
    }
};

template <typename A>
struct gemm_coalesce<gemm_store<Activated<A>>> {
    static constant constexpr bool enabled = (A::bytes == 2u);
    static bool contiguous(thread const gemm_store<Activated<A>> &f) { return f.out.stride1 == 1ul; }
    static uint tile_rows(thread const gemm_store<Activated<A>> &f) {
        return f.m0 < f.m_rows ? (f.m_rows - f.m0) : 0u;
    }
    static uint tile_cols(thread const gemm_store<Activated<A>> &f) {
        return f.first < f.rows ? (f.rows - f.first) : 0u;
    }
    static ushort encode(thread const gemm_store<Activated<A>> &f, uint, float value, float) {
        return as_type<ushort>(A::store(f.out.eval(value)));
    }
    static void flush8(thread const gemm_store<Activated<A>> &f, uint m, uint c, uint valid_cols,
        threadgroup const ushort *slm_row) {
        const ulong base = ulong(f.m0 + m) * f.out.stride0 + ulong(f.first + c);
        gemm_flush8(f.out.y, base, c, valid_cols, slm_row);
    }
};

template <typename Inner, bool FIRST_ROW, bool SECOND_ROW>
struct gemm_coalesce<gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>>> {
    typedef gemm_coalesce<gemm_store<Inner>> base_t;
    static constant constexpr bool enabled = base_t::enabled;
    static gemm_store<Inner> unwrap(thread const gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return gemm_store<Inner>{f.out.out, f.m0, f.m_rows, f.first, f.rows};
    }
    static bool contiguous(thread const gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return base_t::contiguous(unwrap(f));
    }
    static uint tile_rows(thread const gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return base_t::tile_rows(unwrap(f));
    }
    static uint tile_cols(thread const gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return base_t::tile_cols(unwrap(f));
    }
    static ushort encode(thread const gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f, uint c, float value,
        float second) {
        return base_t::encode(unwrap(f), c, value * f.out.first.at(f.first + c), second);
    }
    static void flush8(thread const gemm_store<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f, uint m, uint c,
        uint valid_cols, threadgroup const ushort *slm_row) {
        base_t::flush8(unwrap(f), m, c, valid_cols, slm_row);
    }
};

template <typename A>
struct gemm_coalesce<gemm_store_pair<Glu<A>>> {
    static constant constexpr bool enabled = (A::bytes == 2u);
    static bool contiguous(thread const gemm_store_pair<Glu<A>> &f) { return f.out.stride1 == 1ul; }
    static uint tile_rows(thread const gemm_store_pair<Glu<A>> &f) {
        return f.m0 < f.m_rows ? (f.m_rows - f.m0) : 0u;
    }
    static uint tile_cols(thread const gemm_store_pair<Glu<A>> &f) {
        return f.first < f.rows ? (f.rows - f.first) : 0u;
    }
    static ushort encode(thread const gemm_store_pair<Glu<A>> &f, uint, float gate, float up) {
        return as_type<ushort>(A::store(f.out.eval(gate, up)));
    }
    static void flush8(thread const gemm_store_pair<Glu<A>> &f, uint m, uint c, uint valid_cols,
        threadgroup const ushort *slm_row) {
        const ulong base = ulong(f.m0 + m) * f.out.stride0 + ulong(f.first + c);
        gemm_flush8(f.out.y, base, c, valid_cols, slm_row);
    }
};

template <typename A>
struct gemm_coalesce<gemm_store_pair<SiluMul<A>>> {
    static constant constexpr bool enabled = (A::bytes == 2u);
    static bool contiguous(thread const gemm_store_pair<SiluMul<A>> &f) { return f.out.stride1 == 1ul; }
    static uint tile_rows(thread const gemm_store_pair<SiluMul<A>> &f) {
        return f.m0 < f.m_rows ? (f.m_rows - f.m0) : 0u;
    }
    static uint tile_cols(thread const gemm_store_pair<SiluMul<A>> &f) {
        return f.first < f.rows ? (f.rows - f.first) : 0u;
    }
    static ushort encode(thread const gemm_store_pair<SiluMul<A>> &f, uint, float gate, float up) {
        return as_type<ushort>(A::store(f.out.eval(gate, up)));
    }
    static void flush8(thread const gemm_store_pair<SiluMul<A>> &f, uint m, uint c, uint valid_cols,
        threadgroup const ushort *slm_row) {
        const ulong base = ulong(f.m0 + m) * f.out.stride0 + ulong(f.first + c);
        gemm_flush8(f.out.y, base, c, valid_cols, slm_row);
    }
};

template <typename Inner, bool FIRST_ROW, bool SECOND_ROW>
struct gemm_coalesce<gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>>> {
    typedef gemm_coalesce<gemm_store_pair<Inner>> base_t;
    static constant constexpr bool enabled = base_t::enabled;
    static gemm_store_pair<Inner> unwrap(thread const gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return gemm_store_pair<Inner>{f.out.out, f.m0, f.m_rows, f.first, f.rows};
    }
    static bool contiguous(thread const gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return base_t::contiguous(unwrap(f));
    }
    static uint tile_rows(thread const gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return base_t::tile_rows(unwrap(f));
    }
    static uint tile_cols(thread const gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f) {
        return base_t::tile_cols(unwrap(f));
    }
    static ushort encode(thread const gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f, uint c, float gate,
        float up) {
        return base_t::encode(unwrap(f), c, gate * f.out.first.at(f.first + c), up * f.out.second.at(f.first + c));
    }
    static void flush8(thread const gemm_store_pair<Scaled<Inner, FIRST_ROW, SECOND_ROW>> &f, uint m, uint c,
        uint valid_cols, threadgroup const ushort *slm_row) {
        base_t::flush8(unwrap(f), m, c, valid_cols, slm_row);
    }
};

#if SEISMIC_HAS_TENSOR_OPS
// The tensor operation as GEMM accumulators: one `matmul2d(TM, TN, gemm_k)`
// over all the tile's simdgroups multiplies the staged step (A rows and all
// TN staged B weight rows at pitch gemm_lda) into a single cooperative F32
// destination. For a paired tile, B holds `TN / 2` gate rows followed by
// `TN / 2` up rows, so one `matmul2d` reads A once and accumulates both
// streams into one cooperative tensor; `emit` pairs `(c, c + TN / 2)` in F32
// through threadgroup memory before applying the paired epilogue.
// Live rows are not distinguished: padding rows multiply their staged zeros.
// Cooperative tensors live in the caller's frame.
template <uint TM, uint TN, typename E, typename B, bool PAIRED>
struct gemm_tensor {
    typedef gemm_tile<TM, TN> tile;
    static constant constexpr uint columns = PAIRED ? TN / 2u : TN;
    static constant constexpr int32_t pitch = int32_t(gemm_lda);
    typedef metal::extents<int32_t, gemm_k, TM> a_extents;
    typedef metal::extents<int32_t, gemm_k, TN> b_extents;
    typedef metal::tensor<threadgroup E, a_extents, metal::tensor_inline> a_tensor;
    typedef metal::tensor<threadgroup B, b_extents, metal::tensor_inline> b_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(TM, TN, gemm_k, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<tile::threads / 32u>> operation;
    typedef typename operation::template cooperative_tensor_destination_t<a_tensor, b_tensor, float> destination;

    static destination zero() {
        operation op;
        destination acc = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
        PROJECTION_UNROLL
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i))
                acc[i] = 0.0f;
        return acc;
    }

    static b_tensor weights(gemm_buffer<TM, TN, E, B> buffer) {
        return b_tensor(buffer.b, b_extents(), metal::array<int32_t, 2>{1, pitch});
    }

    static a_tensor activations(gemm_buffer<TM, TN, E, B> buffer) {
        return a_tensor(buffer.a, a_extents(), metal::array<int32_t, 2>{1, int32_t(gemm_lda)});
    }

    template <typename F>
    static void emit(thread const destination &acc, thread const F &f,
        threadgroup uchar *shared, uint thread_index) {
        if constexpr (PAIRED) {
            constexpr uint half_n = TN / 2u;
            if constexpr (gemm_coalesce<F>::enabled) {
                if (gemm_coalesce<F>::contiguous(f)) {
                    constexpr uint max_rows = tile::bytes / (TN * 4u + half_n * 2u);
                    constexpr uint col_chunks = half_n / 8u;
                    const uint valid_rows = min(TM, gemm_coalesce<F>::tile_rows(f));
                    const uint valid_cols = min(half_n, gemm_coalesce<F>::tile_cols(f));
                    threadgroup float *fslm = reinterpret_cast<threadgroup float *>(shared);
                    threadgroup ushort *slm_out = reinterpret_cast<threadgroup ushort *>(fslm + max_rows * TN);
                    for (uint row_lo = 0u; row_lo < valid_rows; row_lo += max_rows) {
                        const uint row_hi = min(valid_rows, row_lo + max_rows);
                        const uint pass_rows = row_hi - row_lo;
                        PROJECTION_UNROLL
                        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                            if (acc.is_valid_element(i)) {
                                auto index = acc.get_multidimensional_index(i);
                                const uint r = uint(index[1]);
                                const uint c = uint(index[0]);
                                if (r >= row_lo && r < row_hi)
                                    fslm[(r - row_lo) * TN + c] = acc[i];
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint total_pairs = pass_rows * half_n;
                        for (uint idx = thread_index; idx < total_pairs; idx += tile::threads) {
                            const uint r = idx / half_n;
                            const uint c = idx % half_n;
                            if (c < valid_cols)
                                slm_out[r * half_n + c] = gemm_coalesce<F>::encode(
                                    f, c, fslm[r * TN + c], fslm[r * TN + half_n + c]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint total_chunks = pass_rows * col_chunks;
                        for (uint chunk = thread_index; chunk < total_chunks; chunk += tile::threads) {
                            const uint r = chunk / col_chunks;
                            const uint c = (chunk % col_chunks) * 8u;
                            if (c < valid_cols)
                                gemm_coalesce<F>::flush8(f, row_lo + r, c, valid_cols, slm_out + r * half_n);
                        }
                        if (row_hi < valid_rows)
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    return;
                }
            }
            constexpr uint max_rows = (tile::bytes / 4u) / TN;
            threadgroup float *fslm = reinterpret_cast<threadgroup float *>(shared);
            for (uint row_lo = 0u; row_lo < TM; row_lo += max_rows) {
                const uint row_hi = min(TM, row_lo + max_rows);
                const uint pass_rows = row_hi - row_lo;
                PROJECTION_UNROLL
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    if (acc.is_valid_element(i)) {
                        auto index = acc.get_multidimensional_index(i);
                        const uint r = uint(index[1]);
                        const uint c = uint(index[0]);
                        if (r >= row_lo && r < row_hi)
                            fslm[(r - row_lo) * TN + c] = acc[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint total_pairs = pass_rows * half_n;
                for (uint idx = thread_index; idx < total_pairs; idx += tile::threads) {
                    const uint r = idx / half_n;
                    const uint c = idx % half_n;
                    f(row_lo + r, c, fslm[r * TN + c], fslm[r * TN + half_n + c]);
                }
                if (row_hi < TM)
                    threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
        if constexpr (gemm_coalesce<F>::enabled) {
            if (gemm_coalesce<F>::contiguous(f)) {
                constexpr uint max_rows = (tile::bytes / 2u) / columns;
                constexpr uint col_chunks = columns / 8u;
                const uint valid_rows = min(TM, gemm_coalesce<F>::tile_rows(f));
                const uint valid_cols = min(columns, gemm_coalesce<F>::tile_cols(f));
                threadgroup ushort *slm = reinterpret_cast<threadgroup ushort *>(shared);
                for (uint row_lo = 0u; row_lo < valid_rows; row_lo += max_rows) {
                    const uint row_hi = min(valid_rows, row_lo + max_rows);
                    const uint pass_rows = row_hi - row_lo;
                    PROJECTION_UNROLL
                    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                        if (acc.is_valid_element(i)) {
                            auto index = acc.get_multidimensional_index(i);
                            const uint r = uint(index[1]);
                            const uint c = uint(index[0]);
                            if (r >= row_lo && r < row_hi && c < valid_cols)
                                slm[(r - row_lo) * columns + c] =
                                    gemm_coalesce<F>::encode(f, c, acc[i], 0.0f);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint total_chunks = pass_rows * col_chunks;
                    for (uint chunk = thread_index; chunk < total_chunks; chunk += tile::threads) {
                        const uint r = chunk / col_chunks;
                        const uint c = (chunk % col_chunks) * 8u;
                        if (c < valid_cols)
                            gemm_coalesce<F>::flush8(f, row_lo + r, c, valid_cols, slm + r * columns);
                    }
                    if (row_hi < valid_rows)
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                return;
            }
        }
        PROJECTION_UNROLL
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto index = acc.get_multidimensional_index(i);
                f(uint(index[1]), uint(index[0]), acc[i], 0.0f);
            }
        }
    }
};

// One tile step (plain or fused paired): one `matmul2d(TM, TN, gemm_k)` into `acc`.
template <uint TM, uint TN, typename E, typename B, typename D>
inline void gemm_step(gemm_buffer<TM, TN, E, B> buffer, thread D &acc) {
    typedef gemm_tensor<TM, TN, E, B, false> T;
    typename T::operation op;
    auto a = T::activations(buffer);
    auto b = T::weights(buffer);
    op.run(a, b, acc);
}
#endif

// Exact-scale per-step B staging for Metal 4 `TM = 16, TN = 64` tiles over
// `K::groups == 1` quantized weights: stages exact unscaled centered codes in
// `half` (zero rounding and zero FP16 overflow) into `b`, and writes each
// row's F32 step scale (and optional bias) into threadgroup memory so
// `matmul2d` multiplies exact codes and scales/biases accumulate in F32.
template <typename W, uint THREADS, uint COUNT, bool BIASED>
inline void gemm_store_b_exact(thread const gemm_b_registers<W, COUNT, 0u> &regs, uint count, uint tile_row0,
    threadgroup half *b, threadgroup float *scale_slm, threadgroup float *bias_slm, uint thread_index,
    threadgroup const uint * = nullptr) {
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint local = thread_index + j * THREADS;
        if (local >= count)
            continue;
        uint tile_row = tile_row0 + local;
        threadgroup half *row = b + tile_row * gemm_lda;
        if (regs.valid[j]) {
            PROJECTION_UNROLL
            for (uint s = 0; s < 4u; ++s) {
                float4 even, odd;
                W::exact_step_codes(regs.packet[j], s, even, odd);
                threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(row + 8u * s);
                out[0] = half4(half(even.x), half(odd.x), half(even.y), half(odd.y));
                out[1] = half4(half(even.z), half(odd.z), half(even.w), half(odd.w));
            }
            scale_slm[tile_row] = W::exact_step_factor(regs.packet[j]);
            if constexpr (BIASED)
                bias_slm[tile_row] = W::exact_step_bias(regs.packet[j]);
        } else {
            threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(row);
            PROJECTION_UNROLL
            for (uint s = 0; s < 8u; ++s)
                out[s] = half4(0.0h);
            scale_slm[tile_row] = 0.0f;
            if constexpr (BIASED)
                bias_slm[tile_row] = 0.0f;
        }
    }
}

template <typename W, uint THREADS, uint COUNT, bool BIASED>
inline void gemm_store_b_exact(thread const gemm_b_registers<W, COUNT, 4u> &regs, uint count, uint tile_row0,
    threadgroup half *b, threadgroup float *scale_slm, threadgroup float *, uint thread_index) {
    static_assert(!BIASED, "superblock exact staging requires unbiased weights");
    PROJECTION_UNROLL
    for (uint j = 0; j < COUNT; ++j) {
        uint local = thread_index + j * THREADS;
        if (local >= count)
            continue;
        uint tile_row = tile_row0 + local;
        threadgroup half *row = b + tile_row * gemm_lda;
        if (regs.valid[j]) {
            PROJECTION_UNROLL
            for (uint s = 0; s < 4u; ++s) {
                half4 lo, hi;
                packets::SuperblockPacket<W>::store_half4(regs.sb_pkt[j], s, lo, hi);
                threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(row + 8u * s);
                out[0] = lo;
                out[1] = hi;
            }
            scale_slm[tile_row] = regs.sb_pkt[j].super_factor;
        } else {
            threadgroup half4 *out = reinterpret_cast<threadgroup half4 *>(row);
            PROJECTION_UNROLL
            for (uint s = 0; s < 8u; ++s)
                out[s] = half4(0.0h);
            scale_slm[tile_row] = 0.0f;
        }
    }
}

// B-operand staging state for `gemm_accumulate` and `gemm_accumulate_exact`:
// collapses to one row table and one register bank when `W` and `U` share a
// format (`SAME == true`), and keeps separate `W`/`U` tables and register banks
// only for heterogeneous paired weights. When `EXACT == true`, bypasses
// `HalfPacket` so `store_exact` writes exact centered codes + F32 step scale
// (or exact local-scaled `half` codes + F32 superblock factor when `SUPERBLOCK`).
template <typename W, typename U, bool PAIRED, uint TM, uint COUNT, uint B_THREADS,
    bool EXACT = false, bool SUPERBLOCK = false, bool SAME = metal::is_same<W, U>::value>
struct gemm_b_stage;

template <typename W, typename U, bool PAIRED, uint TM, uint COUNT, uint B_THREADS, bool EXACT, bool SUPERBLOCK>
struct gemm_b_stage<W, U, PAIRED, TM, COUNT, B_THREADS, EXACT, SUPERBLOCK, true> {
    static constant constexpr uint items = EXACT ? (COUNT + B_THREADS - 1u) / B_THREADS
                                                 : gemm_b_items<W, B_THREADS>(COUNT);
    static constant constexpr uint mode = SUPERBLOCK ? 4u : (EXACT ? 0u : gemm_b_mode<W>());
    Weights<W> bw;
    uint b_row0;
    gemm_b_rows<W, B_THREADS, items, EXACT> rows;
    gemm_b_registers<W, items, mode> regs;

    static gemm_b_stage prepare(thread const Weights<W> &w, thread const Weights<U> &u, uint first, uint n_rows,
        bool is_u, uint u_row0, uint b_tid) {
        gemm_b_stage st;
        st.bw = is_u ? u : w;
        st.b_row0 = is_u ? u_row0 : 0u;
        st.rows = gemm_b_rows<W, B_THREADS, items, EXACT>::prepare(st.bw, first, COUNT, n_rows, b_tid);
        return st;
    }
    void load(uint k0, uint k, uint b_tid, bool fresh) thread {
        gemm_load_b<W, B_THREADS, items, gemm_runs<TM, PAIRED>()>(bw, rows, k0, k, b_tid, fresh, regs);
    }
    template <typename B>
    void store(uint spacing, threadgroup B *b, uint b_tid) const thread {
        gemm_store_b<W, B_THREADS, items>(regs, COUNT, b_row0, spacing, b, b_tid);
    }
    template <bool BIASED>
    void store_exact(threadgroup half *b, threadgroup float *scale_slm, threadgroup float *bias_slm,
        uint b_tid) const thread {
        gemm_store_b_exact<W, B_THREADS, items, BIASED>(regs, COUNT, b_row0, b, scale_slm, bias_slm, b_tid);
    }
};

template <typename W, typename U, bool PAIRED, uint TM, uint COUNT, uint B_THREADS, bool EXACT, bool SUPERBLOCK>
struct gemm_b_stage<W, U, PAIRED, TM, COUNT, B_THREADS, EXACT, SUPERBLOCK, false> {
    static constant constexpr uint w_items = EXACT ? (COUNT + B_THREADS - 1u) / B_THREADS
                                                   : gemm_b_items<W, B_THREADS>(COUNT);
    static constant constexpr uint u_items = EXACT ? (COUNT + B_THREADS - 1u) / B_THREADS
                                                   : gemm_b_items<U, B_THREADS>(COUNT);
    static constant constexpr uint w_mode = SUPERBLOCK ? 4u : (EXACT ? 0u : gemm_b_mode<W>());
    static constant constexpr uint u_mode = SUPERBLOCK ? 4u : (EXACT ? 0u : gemm_b_mode<U>());
    Weights<W> w;
    Weights<U> u;
    bool is_u;
    uint u_row0;
    gemm_b_rows<W, B_THREADS, w_items, EXACT> w_rows;
    gemm_b_rows<U, B_THREADS, u_items, EXACT> u_rows;
    gemm_b_registers<W, w_items, w_mode> w_regs;
    gemm_b_registers<U, u_items, u_mode> u_regs;

    static gemm_b_stage prepare(thread const Weights<W> &w_, thread const Weights<U> &u_, uint first, uint n_rows,
        bool is_u_, uint u_row0_, uint b_tid) {
        gemm_b_stage st;
        st.w = w_;
        st.u = u_;
        st.is_u = is_u_;
        st.u_row0 = u_row0_;
        st.w_rows = !is_u_ ? gemm_b_rows<W, B_THREADS, w_items, EXACT>::prepare(w_, first, COUNT, n_rows, b_tid)
                           : gemm_b_rows<W, B_THREADS, w_items, EXACT>{};
        st.u_rows = is_u_ ? gemm_b_rows<U, B_THREADS, u_items, EXACT>::prepare(u_, first, COUNT, n_rows, b_tid)
                          : gemm_b_rows<U, B_THREADS, u_items, EXACT>{};
        return st;
    }
    void load(uint k0, uint k, uint b_tid, bool fresh) thread {
        if (!is_u)
            gemm_load_b<W, B_THREADS, w_items, gemm_runs<TM, PAIRED>()>(w, w_rows, k0, k, b_tid, fresh, w_regs);
        else
            gemm_load_b<U, B_THREADS, u_items, gemm_runs<TM, PAIRED>()>(u, u_rows, k0, k, b_tid, fresh, u_regs);
    }
    template <typename B>
    void store(uint spacing, threadgroup B *b, uint b_tid) const thread {
        if (!is_u)
            gemm_store_b<W, B_THREADS, w_items>(w_regs, COUNT, 0u, spacing, b, b_tid);
        else
            gemm_store_b<U, B_THREADS, u_items>(u_regs, COUNT, u_row0, spacing, b, b_tid);
    }
    template <bool BIASED>
    void store_exact(threadgroup half *b, threadgroup float *scale_slm, threadgroup float *bias_slm,
        uint b_tid) const thread {
        if (!is_u)
            gemm_store_b_exact<W, B_THREADS, w_items, BIASED>(w_regs, COUNT, 0u, b, scale_slm, bias_slm, b_tid);
        else
            gemm_store_b_exact<U, B_THREADS, u_items, BIASED>(u_regs, COUNT, u_row0, b, scale_slm, bias_slm, b_tid);
    }
};

// The K loop over one TM x TN tile, steps [step_begin, step_end): `U` is the
// second weight of a paired tile (its rows interleave with W's) or the same
// type for a plain tile; `gemm_step` multiplies each staged step into the
// accumulators `acc`.
template <typename W, typename U, bool PAIRED, uint TM, uint TN, typename In, typename... Acc>
inline void gemm_accumulate(thread const In &in, thread const Weights<W> &w,
    thread const Weights<U> &u, uint first, uint rows, uint m0, uint m_rows, uint k,
    uint step_begin, uint step_end, threadgroup uchar *shared, uint sg, uint lane,
    thread Acc &... acc) {
    typedef gemm_tile<TM, TN> tile;
    typedef typename In::activation::native E;
    typedef typename gemm_b_element<E, W, U, PAIRED>::type B;
    constexpr uint count = PAIRED ? TN / 2u : TN;
#if SEISMIC_HAS_TENSOR_OPS
    constexpr uint spacing = 1u;
    constexpr uint u_row0 = count;
#else
    constexpr uint spacing = PAIRED ? 2u : 1u;
    constexpr uint u_row0 = 1u;
#endif
    constexpr uint b_threads = PAIRED ? tile::threads / 2u : tile::threads;
    uint thread_index = sg * 32u + lane;
    const bool is_u = PAIRED && (thread_index >= b_threads);
    const uint b_tid = is_u ? (thread_index - b_threads) : thread_index;
    gemm_buffer<TM, TN, E, B> buffer = gemm_buffer<TM, TN, E, B>::at(shared);
    if (step_begin >= step_end)
        return;
    const auto a_rows = gemm_a_rows<TM, tile::threads, tile::a_items, In>::prepare(in, m0, m_rows, thread_index);
    gemm_a_registers<tile::a_items> a_regs;
    auto b_stage = gemm_b_stage<W, U, PAIRED, TM, count, b_threads>::prepare(w, u, first, rows, is_u, u_row0, b_tid);
    uint k0 = step_begin * gemm_k;
    gemm_load_a<TM, tile::threads, tile::a_items>(in, a_rows, k0, k, thread_index, a_regs);
    b_stage.load(k0, k, b_tid, true);
    gemm_store_a<TM, tile::threads, tile::a_items>(a_regs, buffer.a, thread_index);
    b_stage.store(spacing, buffer.b, b_tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = step_begin; t < step_end; ++t) {
        bool more = t + 1 < step_end;
        uint k1 = (t + 1) * gemm_k;
        if (more) {
            gemm_load_a<TM, tile::threads, tile::a_items>(in, a_rows, k1, k, thread_index, a_regs);
            b_stage.load(k1, k, b_tid, false);
        }
        gemm_step(buffer, acc...);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) {
            gemm_store_a<TM, tile::threads, tile::a_items>(a_regs, buffer.a, thread_index);
            b_stage.store(spacing, buffer.b, b_tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if SEISMIC_HAS_TENSOR_OPS
template <typename A>
inline void gemm_store_a_sum(thread const gemm_a_registers<1u> &regs, threadgroup float *a_sum_slm, uint thread_index) {
    const ushort4 lo = as_type<ushort4>(regs.words[0].xy);
    const ushort4 hi = as_type<ushort4>(regs.words[0].zw);
    float s = (A::load(lo.x) + A::load(lo.y)) + (A::load(lo.z) + A::load(lo.w))
            + (A::load(hi.x) + A::load(hi.y)) + (A::load(hi.z) + A::load(hi.w));
    s += metal::simd_shuffle_xor(s, 1);
    s += metal::simd_shuffle_xor(s, 2);
    if ((thread_index & 3u) == 0u)
        a_sum_slm[thread_index >> 2] = s;
}

template <typename W, typename U, bool PAIRED, uint TM, uint TN, typename In, typename Acc>
inline void gemm_accumulate_exact(thread const In &in, thread const Weights<W> &w,
    thread const Weights<U> &u, uint first, uint rows, uint m0, uint m_rows, uint k,
    uint step_begin, uint step_end, threadgroup uchar *shared, uint sg, uint lane,
    thread Acc &acc) {
    typedef gemm_tile<TM, TN> tile;
    typedef typename In::activation A;
    typedef typename A::native E;
    typedef gemm_tensor<TM, TN, E, half, PAIRED> T;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(TM, TN, gemm_k, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<tile::threads / 32u>> multiply_op;
    constexpr bool superblock = packets::exact_superblock_traits<W>::enabled
        && (!PAIRED || packets::exact_superblock_traits<U>::enabled);
    constexpr bool biased = !superblock && (packets::exact_step_traits<W>::biased
        || (PAIRED && packets::exact_step_traits<U>::biased));
    static_assert(tile::bytes + (biased ? (2u * TN + TM) : TN) * 4u <= gemm_tile<small_tile_m, small_tile_n>::bytes,
        "exact-scale TM=16 metadata fits in small GEMM shared memory");
    constexpr uint count = PAIRED ? TN / 2u : TN;
    constexpr uint b_threads = PAIRED ? tile::threads / 2u : tile::threads;
    uint thread_index = sg * 32u + lane;
    const bool is_u = PAIRED && (thread_index >= b_threads);
    const uint b_tid = is_u ? (thread_index - b_threads) : thread_index;
    gemm_buffer<TM, TN, E, half> buffer = gemm_buffer<TM, TN, E, half>::at(shared);
    threadgroup float *scale_slm = reinterpret_cast<threadgroup float *>(shared + tile::bytes);
    threadgroup float *bias_slm = scale_slm + TN;
    threadgroup float *a_sum_slm = bias_slm + (biased ? TN : 0u);
    if (step_begin >= step_end)
        return;
    const auto a_rows = gemm_a_rows<TM, tile::threads, tile::a_items, In>::prepare(in, m0, m_rows, thread_index);
    gemm_a_registers<tile::a_items> a_regs;
    auto b_stage = gemm_b_stage<W, U, PAIRED, TM, count, b_threads, true, superblock>::prepare(w, u, first, rows, is_u,
        count, b_tid);
    uint k0 = step_begin * gemm_k;
    gemm_load_a<TM, tile::threads, tile::a_items>(in, a_rows, k0, k, thread_index, a_regs);
    b_stage.load(k0, k, b_tid, true);
    gemm_store_a<TM, tile::threads, tile::a_items>(a_regs, buffer.a, thread_index);
    if constexpr (biased)
        gemm_store_a_sum<A>(a_regs, a_sum_slm, thread_index);
    b_stage.template store_exact<biased>(buffer.b, scale_slm, bias_slm, b_tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    multiply_op op;
    typename T::operation acc_op;
    auto partial = op.template get_destination_cooperative_tensor<typename T::a_tensor, typename T::b_tensor, float>();
    for (uint t = step_begin; t < step_end; ++t) {
        bool more = t + 1 < step_end;
        uint k1 = (t + 1) * gemm_k;
        if (more) {
            gemm_load_a<TM, tile::threads, tile::a_items>(in, a_rows, k1, k, thread_index, a_regs);
            b_stage.load(k1, k, b_tid, false);
        }
        auto a = T::activations(buffer);
        auto b = T::weights(buffer);
        if constexpr (superblock) {
            if (t == step_begin || (t & 7u) == 0u)
                op.run(a, b, partial);
            else
                acc_op.run(a, b, partial);
            if ((t & 7u) == 7u || !more) {
                PROJECTION_UNROLL
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    if (acc.is_valid_element(i)) {
                        const uint col = uint(acc.get_multidimensional_index(i)[0]);
                        acc[i] = metal::fma(partial[i], scale_slm[col], acc[i]);
                    }
                }
            }
        } else {
            op.run(a, b, partial);
            PROJECTION_UNROLL
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto idx = acc.get_multidimensional_index(i);
                    const uint col = uint(idx[0]);
                    acc[i] = metal::fma(partial[i], scale_slm[col], acc[i]);
                    if constexpr (biased)
                        acc[i] = metal::fma(bias_slm[col], a_sum_slm[uint(idx[1])], acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) {
            gemm_store_a<TM, tile::threads, tile::a_items>(a_regs, buffer.a, thread_index);
            if constexpr (biased)
                gemm_store_a_sum<A>(a_regs, a_sum_slm, thread_index);
            b_stage.template store_exact<biased>(buffer.b, scale_slm, bias_slm, b_tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// One tile's K steps [step_begin, step_end) on the device's matrix facility,
// then `emit(m, n, first, second)` per output (gemm_fragment_engine::emit).
// Rows at or past `live_rows` are known zero.
template <typename W, typename U, bool PAIRED, uint TM, uint TN, typename In, typename F>
inline void gemm_run(thread const In &in, thread const Weights<W> &w, thread const Weights<U> &u,
    uint first, uint rows, uint m0, uint m_rows, uint k, uint step_begin, uint step_end, uint live_rows,
    threadgroup uchar *shared, uint sg, uint lane, thread const F &emit) {
    typedef typename In::activation::native E;
    typedef typename gemm_b_element<E, W, U, PAIRED>::type B;
#if SEISMIC_HAS_TENSOR_OPS
    typedef gemm_tensor<TM, TN, E, B, PAIRED> T;
    typename T::destination acc = T::zero();
    if constexpr (TM == 16u && packets::exact_step_traits<W>::scale
        && (!PAIRED || packets::exact_step_traits<U>::scale))
        gemm_accumulate_exact<W, U, PAIRED, TM, TN>(in, w, u, first, rows, m0, m_rows, k, step_begin, step_end,
            shared, sg, lane, acc);
    else
        gemm_accumulate<W, U, PAIRED, TM, TN>(in, w, u, first, rows, m0, m_rows, k, step_begin, step_end,
            shared, sg, lane, acc);
    with_static_round(emit, [&](auto resolved) { T::emit(acc, resolved, shared, sg * 32u + lane); });
#else
    typedef gemm_fragment_engine<TM, TN, E, PAIRED> Engine;
    Engine engine;
    Engine::zero(engine, sg, lane, m0, min(m_rows, live_rows));
    gemm_accumulate<W, U, PAIRED, TM, TN>(in, w, u, first, rows, m0, m_rows, k, step_begin, step_end,
        shared, sg, lane, engine);
    with_static_round(emit, [&](auto resolved) { Engine::emit(engine, resolved); });
#endif
}

// One GEMM tile of a plain (unpaired) projection: output rows tm * TM .. of
// the activations, weight rows tn * TN .. of `w`. Rows at or past `live_rows`
// are known zero (padding): the fragment chain skips their products, and
// they store the epilogue of 0.
template <typename W, uint TM, uint TN, typename In, typename Out>
inline void gemm(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows,
    uint rows, uint k, uint tm, uint tn, threadgroup uchar *shared, uint sg, uint lane, uint live_rows = ~0u) {
    uint first = tn * TN, m0 = tm * TM;
    gemm_run<W, W, false, TM, TN>(in, w, w, first, rows, m0, m_rows, k, 0, (k + gemm_k - 1) / gemm_k, live_rows,
        shared, sg, lane, gemm_store<Out>{out, m0, m_rows, first, rows});
}

// Split-K. Part `part` of `split` runs the K steps
// [part * steps / split, (part + 1) * steps / split) of one plain GEMM tile and
// stores its raw F32 sums to partials[(part * m_rows + m) * rows + n]. With
// split 1 the tile applies the epilogue directly (`gemm`).
template <typename W, uint TM, uint TN, typename In>
inline void gemm_part(thread const In &in, device float *partials, thread const Weights<W> &w, uint m_rows,
    uint rows, uint k, uint split, uint part, uint tm, uint tn, threadgroup uchar *shared, uint sg, uint lane) {
    uint first = tn * TN, m0 = tm * TM;
    uint steps = (k + gemm_k - 1) / gemm_k;
    gemm_run<W, W, false, TM, TN>(in, w, w, first, rows, m0, m_rows, k, part * steps / split,
        (part + 1) * steps / split, m_rows, shared, sg, lane,
        gemm_store_part{partials + ulong(part) * m_rows * rows, m0, m_rows, first, rows});
}

// The split-K reduction: output `index` = m * rows + n sums its parts in
// order and applies the epilogue.
template <typename Out>
inline void gemm_reduce(thread const Out &out, device const float *partials, uint m_rows, uint rows, uint split,
    uint index) {
    if (index >= m_rows * rows)
        return;
    float total = 0.0f;
    for (uint part = 0; part < split; ++part)
        total += partials[ulong(part) * m_rows * rows + index];
    with_static_round(out, [&](auto resolved) { resolved.store(index / rows, index % rows, total); });
}

// One GEMM tile of a paired projection: TN / 2 features of gate and up, the
// tile's rows interleaved (gate, up). `live_rows` as for `gemm`.
template <typename G, typename U, uint TM, uint TN, typename In, typename Out>
inline void gemm_paired(thread const In &in, thread const Out &out, thread const Weights<G> &gate,
    thread const Weights<U> &up, uint m_rows, uint rows, uint k, uint tm, uint tn,
    threadgroup uchar *shared, uint sg, uint lane, uint live_rows = ~0u) {
    uint first = tn * (TN / 2u), m0 = tm * TM;
    gemm_run<G, U, true, TM, TN>(in, gate, up, first, rows, m0, m_rows, k, 0, (k + gemm_k - 1) / gemm_k,
        live_rows, shared, sg, lane, gemm_store_pair<Out>{out, m0, m_rows, first, rows});
}

// A 32-row tile of 128 weight rows (64 features of a pair) as two staged
// 32 x 64 tiles, tile column tn of that width: the default form's results
// in a threadgroup of the 32-row int8 and packed tiles' grid (the tile of
// rows that share their weights only 32 at a time, a grouped expert
// block's), the second tile past `rows` absent.
template <typename W, typename In, typename Out>
inline void gemm_halves(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows,
    uint rows, uint k, uint tm, uint tn, threadgroup uchar *shared, uint sg, uint lane) {
    PROJECTION_UNROLL
    for (uint h = 0; h < 2; ++h) {
        if ((2u * tn + h) * 64u < rows)
            gemm<W, 32, 64>(in, out, w, m_rows, rows, k, tm, 2u * tn + h, shared, sg, lane);
    }
}
template <typename G, typename U, typename In, typename Out>
inline void gemm_paired_halves(thread const In &in, thread const Out &out, thread const Weights<G> &gate,
    thread const Weights<U> &up, uint m_rows, uint rows, uint k, uint tm, uint tn, threadgroup uchar *shared,
    uint sg, uint lane) {
    PROJECTION_UNROLL
    for (uint h = 0; h < 2; ++h) {
        if ((2u * tn + h) * 32u < rows)
            gemm_paired<G, U, 32, 64>(in, out, gate, up, m_rows, rows, k, tm, 2u * tn + h, shared, sg, lane);
    }
}

// ---------------------------------------------------------------------------
// Tall GEMM (M > 64, the TALL form).
//
// A threadgroup owns TM output rows by 32 weight rows (16 features of gate
// and up for a paired tile). NS staging simdgroups decode the tile's weights
// once for all TM rows into threadgroup memory, KS columns per stage and one
// stage ahead (two buffers), so one barrier per KS columns separates a stage
// from its use; TM / 32 multiplying simdgroups read the staged weights and
// take their activations straight from device memory. The staged tile above
// decodes every weight once per TM <= 128 rows and stages the activations too.
//
// K is a multiple of KS (the entries admit the form for K % 64 == 0, requiring
// KS == 64 unless K % 128 == 0), so every stage is whole. Products accumulate
// in F32 in K order per output, as in the staged tile.
//
// The activations are a `Tall` operand: with tensor operations the plain
// row-major operand itself, read as a device tensor; on simdgroup matrices a
// fragment-ordered copy (`Fragments`), written by the entry's pre-pass
// (`TallOrder` in `device_normalize`) or by `tall_relayout` from a plain input.
// Rows a prologue gathers (any input but plain rows in order: a grouped
// expert block's) are read through the copy `tall_relayout` writes on either
// facility, row-major with tensor operations.
constant constexpr uint tall_n = 32;

// Threadgroup storage of one tall threadgroup staging KS columns, as
// `threadgroup uchar *name`.
#define PROJECTION_GEMM_TALL_SHARED(name, KS)                                                       \
    threadgroup float4 name##_words[((KS) + 8) * 8];                                                \
    threadgroup uchar *name = reinterpret_cast<threadgroup uchar *>(name##_words)

// Fragment-ordered activations: an operand laid out for lanes that read it
// straight from device memory. Per 64-row tile t and 8-column block g, lane
// (y, x) of an 8 x 8 fragment owns eight element pairs in a row, pair i
// being x[64 t + 8 i + y, 8 g + x + {0, 1}] as stored; a lane loads its
// pairs of a block as two uint4. `columns` is a multiple of 8, and the last
// tile is whole (rows past the operand's hold anything).
template <typename A>
struct Fragments {
    typedef A activation;
    device const uchar *x;
    uint columns;
    // The pairs of lane `lane` in block g of tile t.
    device const uint4 *block(uint t, uint g, uint lane) const {
        return reinterpret_cast<device const uint4 *>(x) + ((ulong(t) * (columns / 8u) + g) * 32u + lane) * 2u;
    }
    // x[m, k .. k + 8) as its storage words (pair w in word w).
    static void store8(device uchar *x, uint columns, uint m, uint k, uint4 words) {
        device uint *block = reinterpret_cast<device uint *>(x)
            + (ulong(m / 64u) * (columns / 8u) + k / 8u) * 256u + (m % 64u) / 8u;
        PROJECTION_UNROLL
        for (ushort w = 0; w < 4; ++w)
            block[fragment_lane(ushort(2 * w), ushort(m % 8u)) * 8u] = words[w];
    }
};

template <typename W, typename U, uint ITEMS>
struct gemm_tall_runs {
    typename packets::Block<W>::state w[ITEMS];
    typename packets::Block<U>::state u[ITEMS];
};

#if SEISMIC_HAS_TENSOR_OPS
template <typename A>
using Tall = Plain<A, AllRows>;
template <typename A>
using TallOrder = RowOrder<A>;

template <typename A>
inline Tall<A> tall_operand(Plain<A, AllRows> rows, device const uchar *) {
    return rows;
}

// Gathered rows: their row-major copy.
template <typename In>
inline Tall<typename In::activation> tall_operand(In rows, device const uchar *copy) {
    return {copy, rows.columns, 1, rows.columns, {}};
}

// The relayout pass of a plain operand: nothing, the tensor reads it in place.
template <typename A>
inline void tall_relayout(thread const Plain<A, AllRows> &, device uchar *, uint, uint, uint) {}

// The relayout pass of gathered rows, over the items of the fragment-ordered
// one (`ceil(m_rows / 64) * columns`): item = (64-row tile, 32-column span,
// lane), a thread copying the span of the tile's rows 2 lane and 2 lane + 1
// that lie below `m_rows`.
template <typename In>
inline void tall_relayout(thread const In &in, device uchar *x, uint m_rows, uint columns, uint item) {
    uint lane = item % 32u, span = item / 32u;
    uint spans = columns / 32u;
    uint t = span / spans, k0 = 32u * (span % spans);
    PROJECTION_UNROLL
    for (uint r = 0; r < 2; ++r) {
        uint m = 64u * t + 2u * lane + r;
        if (m >= m_rows)
            continue;
        device uint *to = reinterpret_cast<device uint *>(x) + (ulong(m) * columns + k0) / 2u;
        PROJECTION_UNROLL
        for (uint w = 0; w < 16; ++w)
            to[w] = in.words2(m, k0 + 2u * w, m_rows);
    }
}

// The staged weights of two stages: tile row r of buffer `slot` holds its KS
// columns in order. Tile rows are weight rows first .. (plain), or 16 gate
// rows then 16 up rows of features first ..
template <uint KS, typename B>
struct gemm_tall_stage {
    static constant constexpr uint pitch = KS + 8u;
    threadgroup B *base;
    threadgroup B *row(uint slot, uint r) const { return base + (slot * tall_n + r) * pitch; }
};

// Half `within` (16 columns) of every packet of weight row n in stage `group`.
template <typename X, uint KS, typename B>
inline void gemm_tall_stage_item(thread const Weights<X> &x, uint n, uint group, uint within, bool fresh,
    thread typename packets::Block<X>::state &run, threadgroup B *row) {
    if constexpr (packets::HalfPacket<X>::supported) {
        const auto located = x.locate(n);
        PROJECTION_UNROLL
        for (uint i = 0; i < KS / 32u; ++i) {
            uint p = group * (KS / 32u) + i;
            const auto hp = packets::HalfPacket<X>::load(located, p, within);
            if constexpr (packets::HalfPacket<X>::direct_half) {
                threadgroup half4 *to = reinterpret_cast<threadgroup half4 *>(
                    reinterpret_cast<threadgroup half *>(row + 32u * i + 16u * within));
                PROJECTION_UNROLL
                for (uint s = 0; s < 2u; ++s) {
                    half4 lo, hi;
                    packets::HalfPacket<X>::values_half4(hp, s, lo, hi);
                    to[2u * s] = lo;
                    to[2u * s + 1u] = hi;
                }
            } else {
                threadgroup vec<B, 4> *to = reinterpret_cast<threadgroup vec<B, 4> *>(row + 32u * i + 16u * within);
                PROJECTION_UNROLL
                for (uint s = 0; s < 2u; ++s) {
                    float4 even, odd;
                    packets::HalfPacket<X>::values(hp, s, even, odd);
                    to[2u * s] = vec<B, 4>(B(even.x), B(odd.x), B(even.y), B(odd.y));
                    to[2u * s + 1u] = vec<B, 4>(B(even.z), B(odd.z), B(even.w), B(odd.w));
                }
            }
        }
        return;
    }
    PROJECTION_UNROLL
    for (uint i = 0; i < KS / 32u; ++i) {
        uint p = group * (KS / 32u) + i;
        if ((fresh && i == 0) || p % packets::Block<X>::packets == 0)
            run = x.run(n, p);
        typename X::packet packet = x.packet(n, p, run);
        threadgroup vec<B, 4> *to = reinterpret_cast<threadgroup vec<B, 4> *>(row + 32u * i + 16u * within);
        PROJECTION_UNROLL
        for (uint s = 0; s < 2; ++s) {
            float4 even, odd;
            X::values(packet, 2u * within + s, even, odd);
            to[2 * s] = vec<B, 4>(B(even.x), B(odd.x), B(even.y), B(odd.y));
            to[2 * s + 1] = vec<B, 4>(B(even.z), B(odd.z), B(even.w), B(odd.w));
        }
    }
}

// A staging thread's items of stage `group`: item i is half i % 2 of every
// packet of tile row i / 2.
template <typename W, typename U, bool PAIRED, uint KS, uint NS, uint ITEMS, typename B>
inline void gemm_tall_stage_group(thread const Weights<W> &w, thread const Weights<U> &u, uint first, uint rows,
    uint group, bool fresh, gemm_tall_stage<KS, B> stage, uint thread_index, thread gemm_tall_runs<W, U, ITEMS> &runs) {
    PROJECTION_UNROLL
    for (uint j = 0; j < ITEMS; ++j) {
        uint item = thread_index + j * NS * 32u;
        uint r = item / 2u, within = item % 2u;
        threadgroup B *row = stage.row(group & 1u, r);
        if (PAIRED && r >= 16u)
            gemm_tall_stage_item<U, KS, B>(u, min(first + r - 16u, rows - 1u), group, within, fresh, runs.u[j], row);
        else
            gemm_tall_stage_item<W, KS, B>(w, min(first + r, rows - 1u), group, within, fresh, runs.w[j], row);
    }
}

// A multiplying simdgroup owns 32 rows as two 16-row groups, each one
// `matmul2d` 16 x 32 x KS per stage with the operand as a device tensor. A
// group that would run past the operand's last row starts 16 rows before it
// instead and publishes only its own rows. A paired tile's lane publishes a
// feature's gate and up together: on the cooperative layout it holds (m, n)
// and (m, n + 16) eight elements apart.
template <typename W, typename U, bool PAIRED, uint TM, uint KS, uint NS, typename In, typename F>
inline void gemm_tall_run(thread const In &in, thread const Weights<W> &w, thread const Weights<U> &u,
    uint first, uint rows, uint m0, uint m_rows, uint k, threadgroup uchar *shared, uint sg, uint lane,
    thread const F &emit) {
    static_assert(TM % 32 == 0 && KS % 32 == 0 && (NS == 1 || NS == 2),
        "a tall tile is whole 32-row simdgroups and packets");
    typedef typename In::activation::native E;
    typedef typename gemm_b_element<E, W, U, PAIRED>::type B;
    constexpr uint items = 2u / NS;
    gemm_tall_stage<KS, B> stage{reinterpret_cast<threadgroup B *>(shared)};
    bool stager = sg < NS;
    uint thread_index = sg * 32u + lane;
    uint groups = k / KS;
    uint row0 = m0 + (sg - NS) * 32u;
    bool live = !stager && row0 < m_rows;
    typedef metal::extents<int32_t, KS, 16> a_extents;
    typedef metal::extents<int32_t, KS, tall_n> b_extents;
    typedef metal::tensor<device E, a_extents, metal::tensor_inline> a_tensor;
    typedef metal::tensor<threadgroup B, b_extents, metal::tensor_inline> b_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, tall_n, KS, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> operation;
    typedef typename operation::template cooperative_tensor_destination_t<a_tensor, b_tensor, float> destination;
    operation op;
    destination upper = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination lower = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    PROJECTION_UNROLL
    for (uint16_t e = 0; e < upper.get_capacity(); ++e) {
        if (upper.is_valid_element(e)) {
            upper[e] = 0.0f;
            lower[e] = 0.0f;
        }
    }
    gemm_tall_runs<W, U, items> runs;
    if (stager)
        gemm_tall_stage_group<W, U, PAIRED, KS, NS, items, B>(w, u, first, rows, 0, true, stage, thread_index, runs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint max_start = m_rows > 16u ? m_rows - 16u : 0u;
    const uint start0 = min(row0, max_start), start1 = min(row0 + 16u, max_start);
    const bool live1 = live && row0 + 16u < m_rows;
    device E *base = reinterpret_cast<device E *>(const_cast<device uchar *>(in.x));
    device E *base0 = base + ulong(start0) * in.stride0, *base1 = base + ulong(start1) * in.stride0;
    for (uint group = 0; group < groups; ++group) {
        if (stager) {
            if (group + 1u < groups)
                gemm_tall_stage_group<W, U, PAIRED, KS, NS, items, B>(w, u, first, rows, group + 1u, false, stage,
                    thread_index, runs);
        } else if (live) {
            b_tensor b(stage.row(group & 1u, 0), b_extents(),
                metal::array<int32_t, 2>{1, int32_t(gemm_tall_stage<KS, B>::pitch)});
            a_tensor a0(base0 + ulong(group * KS) * in.stride1, a_extents(),
                metal::array<int32_t, 2>{int32_t(in.stride1), int32_t(in.stride0)});
            op.run(a0, b, upper);
            if (live1) {
                a_tensor a1(base1 + ulong(group * KS) * in.stride1, a_extents(),
                    metal::array<int32_t, 2>{int32_t(in.stride1), int32_t(in.stride0)});
                op.run(a1, b, lower);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!live)
        return;
    const auto publish = [&](uint own, uint start, thread destination &acc) {
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e))
                continue;
            auto index = acc.get_multidimensional_index(e);
            uint m = start + uint(index[1]), n = uint(index[0]);
            if (m < own || m >= m_rows)
                continue;
            if (!PAIRED)
                emit(m - m0, n, acc[e], 0.0f);
            else if (n < 16u)
                emit(m - m0, n, acc[e], acc[e + 8]);
        }
    };
    publish(row0, start0, upper);
    if (live1)
        publish(row0 + 16u, start1, lower);
}
#else
template <typename A>
using Tall = Fragments<A>;
template <typename A>
using TallOrder = Fragments<A>;

template <typename In>
inline Tall<typename In::activation> tall_operand(In rows, device const uchar *fragments) {
    return {fragments, rows.columns};
}

// The relayout pass of plain or gathered rows: item = (64-row tile, 32-column
// span, lane). A thread gathers its lane's pairs of the span's four blocks
// from the tile's rows (zero past the operand's last row) and stores each
// block's as two uint4.
template <typename In>
inline void tall_relayout(thread const In &in, device uchar *x, uint m_rows, uint columns, uint item) {
    uint lane = item % 32u, span = item / 32u;
    uint spans = columns / 32u;
    uint t = span / spans, g0 = 4u * (span % spans);
    if (64u * t >= m_rows)
        return;
    ushort2 at = fragment_coordinate(lane);
    PROJECTION_UNROLL
    for (uint b = 0; b < 4; ++b) {
        uint g = g0 + b;
        uint4 low, high;
        PROJECTION_UNROLL
        for (uint i = 0; i < 4; ++i) {
            low[i] = in.words2(64u * t + 8u * i + at.y, 8u * g + at.x, m_rows);
            high[i] = in.words2(64u * t + 8u * (i + 4u) + at.y, 8u * g + at.x, m_rows);
        }
        device uint4 *to = reinterpret_cast<device uint4 *>(x) + ((ulong(t) * (columns / 8u) + g) * 32u + lane) * 2u;
        to[0] = low;
        to[1] = high;
    }
}

// The staged weights of two stages in fragment lane order: lane `lane`'s
// weight pair of fragment column j (tile rows 8 j ..) in 8-column block q.
template <uint KS, typename B>
struct gemm_tall_stage {
    threadgroup vec<B, 2> *base;
    threadgroup vec<B, 2> *at(uint slot, uint q, uint j, uint lane) const {
        return base + ((slot * (KS / 8u) + q) * (tall_n / 8u) + j) * 32u + lane;
    }
};

// The 8 values of row n in block `block` of packet p, as (even, odd).
template <typename X>
inline void gemm_tall_decode(thread const Weights<X> &x, uint n, uint p, uint block, bool fresh,
    thread typename packets::Block<X>::state &run, thread float4 &even, thread float4 &odd) {
    if (fresh || p % packets::Block<X>::packets == 0)
        run = x.run(n, p);
    typename X::packet packet = x.packet(n, p, run);
    X::values(packet, block, even, odd);
}

// A staging thread's items of stage `group`: item i is the tile's weight row
// pair i % 16 at the 8-column block i / 16 of every packet. A pair is two
// tile rows a lane multiplies together: weight rows first + 2 i, + 1 (plain)
// or gate and up of feature first + i.
template <typename W, typename U, bool PAIRED, uint KS, uint NS, uint ITEMS, typename B>
inline void gemm_tall_stage_group(thread const Weights<W> &w, thread const Weights<U> &u, uint first, uint rows,
    uint group, bool fresh, gemm_tall_stage<KS, B> stage, uint thread_index, thread gemm_tall_runs<W, U, ITEMS> &runs) {
    PROJECTION_UNROLL
    for (uint j = 0; j < ITEMS; ++j) {
        uint item = thread_index + j * NS * 32u;
        uint pair = item % (tall_n / 2u), block = item / (tall_n / 2u);
        uint n0 = min(PAIRED ? first + pair : first + 2u * pair, rows - 1u);
        uint n1 = min(PAIRED ? first + pair : first + 2u * pair + 1u, rows - 1u);
        ushort column = ushort(2u * (pair % 4u));
        PROJECTION_UNROLL
        for (uint i = 0; i < KS / 32u; ++i) {
            uint p = group * (KS / 32u) + i;
            float4 even0, odd0, even1, odd1;
            gemm_tall_decode<W>(w, n0, p, block, fresh && i == 0, runs.w[j], even0, odd0);
            gemm_tall_decode<U>(u, n1, p, block, fresh && i == 0, runs.u[j], even1, odd1);
            PROJECTION_UNROLL
            for (ushort v = 0; v < 4; ++v) {
                *stage.at(group & 1u, 4u * i + block, pair / 4u, fragment_lane(column, ushort(2 * v))) =
                    vec<B, 2>(B(even0[v]), B(even1[v]));
                *stage.at(group & 1u, 4u * i + block, pair / 4u, fragment_lane(column, ushort(2 * v + 1))) =
                    vec<B, 2>(B(odd0[v]), B(odd1[v]));
            }
        }
    }
}

// A multiplying simdgroup owns 64 rows by 16 tile rows of weights (8 x 2
// fragments): per 8-column block a lane loads its eight activation pairs as
// two uint4 and its two weight pairs as one vec<B, 2> each.
template <typename W, typename U, bool PAIRED, uint TM, uint KS, uint NS, typename In, typename F>
inline void gemm_tall_run(thread const In &in, thread const Weights<W> &w, thread const Weights<U> &u,
    uint first, uint rows, uint m0, uint m_rows, uint k, threadgroup uchar *shared, uint sg, uint lane,
    thread const F &emit) {
    static_assert(TM % 64 == 0 && KS % 32 == 0 && (NS == 1 || NS == 2),
        "a tall tile is whole 64-row simdgroups and packets");
    typedef typename In::activation::native E;
    typedef typename gemm_b_element<E, W, U, PAIRED>::type B;
    constexpr uint TI = 8, TJ = 2;
    constexpr uint items = 2u / NS;
    gemm_tall_stage<KS, B> stage{reinterpret_cast<threadgroup vec<B, 2> *>(shared)};
    bool stager = sg < NS;
    uint thread_index = sg * 32u + lane;
    // A multiplying simdgroup's 64-row tile of the operand and half of the weight rows.
    uint local = (sg - NS) / 2u, side = (sg - NS) % 2u;
    uint tile = m0 / 64u + local;
    bool live = !stager && 64u * tile < m_rows;
    uint groups = k / KS;
    ushort2 at = fragment_coordinate(lane);
    simdgroup_float8x8 acc[TI][TJ];
    PROJECTION_UNROLL
    for (uint i = 0; i < TI; ++i)
        PROJECTION_UNROLL
        for (uint j = 0; j < TJ; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    gemm_tall_runs<W, U, items> runs;
    if (stager)
        gemm_tall_stage_group<W, U, PAIRED, KS, NS, items, B>(w, u, first, rows, 0, true, stage, thread_index, runs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint group = 0; group < groups; ++group) {
        if (stager) {
            if (group + 1u < groups)
                gemm_tall_stage_group<W, U, PAIRED, KS, NS, items, B>(w, u, first, rows, group + 1u, false, stage,
                    thread_index, runs);
        } else if (live) {
            PROJECTION_UNROLL
            for (uint q = 0; q < KS / 8u; ++q) {
                simdgroup_matrix<E, 8, 8> a[TI];
                simdgroup_matrix<B, 8, 8> b[TJ];
                device const uint4 *pairs = in.block(tile, group * (KS / 8u) + q, lane);
                uint4 low = pairs[0], high = pairs[1];
                PROJECTION_UNROLL
                for (uint i = 0; i < 4; ++i) {
                    reinterpret_cast<thread uint &>(a[i].thread_elements()) = low[i];
                    reinterpret_cast<thread uint &>(a[i + 4].thread_elements()) = high[i];
                }
                PROJECTION_UNROLL
                for (uint j = 0; j < TJ; ++j)
                    reinterpret_cast<thread vec<B, 2> &>(b[j].thread_elements()) =
                        *stage.at(group & 1u, q, 2u * side + j, lane);
                PROJECTION_UNROLL
                for (uint i = 0; i < TI; ++i)
                    PROJECTION_UNROLL
                    for (uint j = 0; j < TJ; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!live)
        return;
    with_static_round(emit, [&](auto resolved) {
        PROJECTION_UNROLL
        for (uint i = 0; i < TI; ++i) {
            PROJECTION_UNROLL
            for (uint j = 0; j < TJ; ++j) {
                float2 c = reinterpret_cast<thread float2 &>(acc[i][j].thread_elements());
                uint m = local * 64u + 8u * i + at.y, n = 16u * side + 8u * j + at.x;
                if (PAIRED) {
                    resolved(m, n / 2u, c.x, c.y);
                } else {
                    resolved(m, n, c.x, 0.0f);
                    resolved(m, n + 1u, c.y, 0.0f);
                }
            }
        }
    });
}
#endif

// One tall tile of a plain projection: output rows tm * TM .., weight rows
// tn * 32 .. of `w`.
template <typename W, uint TM, uint KS, uint NS, typename In, typename Out>
inline void gemm_tall(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows, uint rows,
    uint k, uint tm, uint tn, threadgroup uchar *shared, uint sg, uint lane) {
    uint first = tn * tall_n, m0 = tm * TM;
    gemm_tall_run<W, W, false, TM, KS, NS>(in, w, w, first, rows, m0, m_rows, k, shared, sg, lane,
        gemm_store<Out>{out, m0, m_rows, first, rows});
}

// One tall tile of a paired projection: 16 features of gate and up.
template <typename G, typename U, uint TM, uint KS, uint NS, typename In, typename Out>
inline void gemm_tall_paired(thread const In &in, thread const Out &out, thread const Weights<G> &gate,
    thread const Weights<U> &up, uint m_rows, uint rows, uint k, uint tm, uint tn, threadgroup uchar *shared,
    uint sg, uint lane) {
    uint first = tn * (tall_n / 2u), m0 = tm * TM;
    gemm_tall_run<G, U, true, TM, KS, NS>(in, gate, up, first, rows, m0, m_rows, k, shared, sg, lane,
        gemm_store_pair<Out>{out, m0, m_rows, first, rows});
}

// ---------------------------------------------------------------------------
// Batched GEMV on the matrix units (M above VERIFY_ROWS up to 16).
//
// C^T = W X^T per block of 8 weight rows, in F32: the A fragment holds 8
// weight rows by 8 columns, each lane decoding its two values (lane (y, x)
// holds row y, columns x and x + 1 of the step; the four lanes of a row read
// the same packet; a decoder that decodes by quarter permutes the columns
// instead, `gemv_batch_quarters`) as scale * code + bias with one F32
// rounding. The B
// fragments are X^T for the step, NB = 1 (M <= 8) or 2 (M <= 16) blocks of 8
// activation rows, loaded from the activations staged in F32 (exact), whose
// rows past m_rows are zero. Products are F32 and accumulate in F32, so this
// class differs from the GEMV only in summation order. A simdgroup owns R
// blocks of 8 weight rows (`gemv_batch_rows`) and walks them in packet order,
// forming packets through coefficient runs (`gemv_batch_load`); neither
// changes a value or the summation order. The threadgroup stages the
// activations in chunks
// of `gemv_batch_chunk<NB>` columns, and each lane loads its next packet while
// the current one multiplies. A batched GEMV launch declares
//   shared_bytes (15488)
// (8 * NB staged rows of `gemv_batch_chunk<NB> + 4` floats; a chunk is a
// whole number of packets: 480 columns for NB = 1, 224 for NB = 2, leaving
// headroom below 16 KiB for static threadgroup state so two threadgroups fit
// per core).

constant constexpr uint gemv_batch_shared_bytes = 15488;
template <uint NB, typename T = float>
constexpr uint gemv_batch_chunk() {
    constexpr uint pad = (sizeof(T) == 2u) ? 8u : 4u;
    return (gemv_batch_shared_bytes / (8u * NB * uint(sizeof(T))) - pad) / 32u * 32u;
}

// Narrow 16-bit operand admission shared by `gemv_batch_body` (Metal 3.1+
// `simdgroup_matrix<bfloat/half, 8, 8>`) and `gemv_batch_tensor` (Metal 4
// `matmul2d`): every admitted weight reconstructs bit-exactly into the 16-bit
// matrix operand (`float(T(w)) == w`), so `Form::F32` holds by construction:
//   - Dense F16 weights (both when paired) use `half` under `half` activations.
//   - Dense BF16 weights and unbiased MXFP4 (`SEISMIC_CODEBOOK_MXFP4`, <= 2
//     significant bits) with UE4M3 (<= 4 sig bits, product <= 6 sig bits) or
//     E8M0 (1 sig bit, min nonzero 2^-128 exact in bfloat subnormals) direct
//     scales use `bfloat` (8 sig bits, full F32 exponent range) under `bfloat`
//     activations.
//   - All F16/F32/hierarchical-scaled quantized packets (whose `scale * code`
//     exceeds BF16's 7-bit mantissa), dense F32, progressive views, and mixed
//     F16/BF16 combinations stay on exact F32 `simdgroup_float8x8`.
template <typename W>
struct gemv_batch_is_f16 {
    static constant constexpr bool value = false;
};
template <>
struct gemv_batch_is_f16<packets::Dense<element::F16>> {
    static constant constexpr bool value = true;
};

template <typename E, typename W, typename U, bool PAIRED>
struct gemv_batch_operand {
    static constant constexpr bool all_f16 =
        metal::is_same<E, half>::value
        && gemv_batch_is_f16<W>::value
        && (!PAIRED || gemv_batch_is_f16<U>::value);
    static constant constexpr bool use_bfloat =
        metal::is_same<E, bfloat>::value
        && packets::bf16_exact<W>::value
        && (!PAIRED || packets::bf16_exact<U>::value);
    typedef typename metal::conditional<use_bfloat, bfloat,
        typename metal::conditional<all_f16, half, float>::type>::type type;
};

// Weight rows of one batched GEMV threadgroup.
template <uint SG, uint R>
constexpr uint gemv_batch_threadgroup_rows() {
    return SG * R * 8u;
}

// The weight rows of a simdgroup's blocks: block r of the simdgroup is block
// `block` + r of the threadgroup, whose rows start at `first`. Stored row by
// row, a block is eight consecutive rows. Over row tiles (`spread`, for a
// threadgroup of whole tiles) a block is every fourth row of its tile,
// 4 y + block % 4: the packets of eight consecutive rows of a tile share two
// cache lines, and a block whose lanes all load from those is slower than
// one whose rows have a line each.
struct gemv_batch_rows {
    uint first;
    uint block;
    bool spread;
    uint at(uint r, uint y) const {
        uint b = block + r;
        return first + (spread ? (b / 4u) * 32u + 4u * y + b % 4u : 8u * b + y);
    }
};

// Packet p of the weight row at `at` for a lane that walks the row in packet
// order: formed through the row's coefficient run (`packets::Block`), which
// is loaded at each run's first packet. A lane then reads the coefficient
// planes once per run instead of once per packet.
template <typename W>
inline typename W::packet gemv_batch_load(thread const Weights<W> &w,
    thread const typename Weights<W>::located &at, uint p, thread typename packets::Block<W>::state &run,
    bool fresh = false) {
    if (fresh || p % packets::Block<W>::packets == 0u)
        run = w.run(at, p);
    return w.packet(at, p, run);
}

// Whether a packet decoder's batched GEMV decodes by quarter: a decoder
// whose step decodes all eight of its codes at once (a step's every pair
// costs the whole step, as the progressive exact view's bit planes do)
// specializes this to true. Its lane of pair index p then decodes step p
// alone and feeds the pair (2s, 2s + 1) of it to matrix step s: matrix step
// s, fragment column 2p + t contracts code 8p + 2s + t of the packet, and the
// activations are staged in that column order (`gemv_batch_column`). The
// four lanes of a fragment row decode the packet's four steps once, where
// otherwise each decodes all four steps for its pair. Products are those of
// the step order and sums differ from it only in their order.
template <typename W>
struct gemv_batch_quarters {
    static constant constexpr bool value = false;
};

// Whether packets W are projected at the GEMV's rows by a recipe of their own
// (`gemv_recipe_rows`) rather than the row mapping: a view whose products
// must equal another kernel's bit for bit names that kernel's recipe,
// `decode(packet)` (its codes, decoded once for every row) and
// `dot(packet, codes, even, odd)` (a row's products with one packet's
// activations, by quarter). None by default.
template <typename W>
struct gemv_recipe {
    static constant constexpr bool value = false;
};

// Where the staging places packet column c (0..31) of a batched GEMV:
// matrix step s's eight contracted columns are staged consecutively, so its
// step c / 8 in step order, and the transposed quarter order
// (`gemv_batch_quarters`) where the decoder decodes by quarter.
template <bool QUARTERS>
constexpr uint gemv_batch_column(uint c) {
    return QUARTERS ? 8u * ((c % 8u) / 2u) + 2u * (c / 8u) + c % 2u : c;
}

// Accumulate one 32-column packet of this lane's weight rows into `acc` (and
// `acc2` when PAIRED), streaming each 8x8 activation tile `x` from threadgroup
// staging one (step, bb) at a time so NB=2 never spills `x[4][NB]` to stack.
template <typename T, typename W, typename U, bool PAIRED, uint R, uint NB>
inline void gemv_batch_step(thread simdgroup_float8x8 (&acc)[R][NB],
    thread simdgroup_float8x8 (&acc2)[PAIRED ? R : 1][PAIRED ? NB : 1],
    thread const typename W::packet (&a)[R], thread const typename U::packet (&b)[PAIRED ? R : 1],
    threadgroup const T *packet_staged, uint pitch, uint pair_index) {
    float4 a_even[R], a_odd[R];
    float4 b_even[PAIRED ? R : 1], b_odd[PAIRED ? R : 1];
    if constexpr (gemv_batch_quarters<W>::value) {
        for (uint r = 0; r < R; ++r)
            W::values(a[r], pair_index, a_even[r], a_odd[r]);
        if constexpr (PAIRED) {
            for (uint r = 0; r < R; ++r)
                U::values(b[r], pair_index, b_even[r], b_odd[r]);
        }
    }
    simdgroup_matrix<T, 8, 8> x[NB];
    for (uint bb = 0; bb < NB; ++bb)
        simdgroup_load(x[bb], packet_staged + 8u * bb * pitch, pitch, ulong2(0, 0), true);
    for (uint step = 0; step < 4; ++step) {
        simdgroup_matrix<T, 8, 8> wa[R];
        simdgroup_matrix<T, 8, 8> wb[PAIRED ? R : 1];
        for (uint r = 0; r < R; ++r) {
            const float2 pv = gemv_batch_quarters<W>::value
                ? float2(a_even[r][step], a_odd[r][step])
                : W::pair_values(a[r], step, pair_index);
            reinterpret_cast<thread vec<T, 2> &>(wa[r].thread_elements()) = vec<T, 2>(T(pv.x), T(pv.y));
            if constexpr (PAIRED) {
                const float2 pv2 = gemv_batch_quarters<U>::value
                    ? float2(b_even[r][step], b_odd[r][step])
                    : U::pair_values(b[r], step, pair_index);
                reinterpret_cast<thread vec<T, 2> &>(wb[r].thread_elements()) = vec<T, 2>(T(pv2.x), T(pv2.y));
            }
        }
        simdgroup_matrix<T, 8, 8> x_next[NB];
        if (step + 1u < 4u) {
            for (uint bb = 0; bb < NB; ++bb)
                simdgroup_load(x_next[bb], packet_staged + 8u * bb * pitch + 8u * (step + 1u), pitch,
                    ulong2(0, 0), true);
        }
        for (uint r = 0; r < R; ++r) {
            for (uint bb = 0; bb < NB; ++bb) {
                simdgroup_multiply_accumulate(acc[r][bb], wa[r], x[bb], acc[r][bb]);
                if constexpr (PAIRED)
                    simdgroup_multiply_accumulate(acc2[r][bb], wb[r], x[bb], acc2[r][bb]);
            }
        }
        if (step + 1u < 4u) {
            for (uint bb = 0; bb < NB; ++bb)
                x[bb] = x_next[bb];
        }
    }
}

// Publishes a batched GEMV simdgroup's sums: lane (y, x) owns rows
// 8 b + x, 8 b + x + 1 of output first_row + 8 r + y. A column epilogue
// (`gemv_emit<true>`) gets every row's sum of that output, gathered from the
// four lanes of fragment row y; all lanes gather, so the shuffles are uniform.
template <bool COLUMNS>
struct gemv_batch_emit;
template <>
struct gemv_batch_emit<false> {
    template <bool PAIRED, uint R, uint NB, typename Out>
    static void run(thread const Out &out, thread simdgroup_float8x8 (&acc)[R][NB],
        thread simdgroup_float8x8 (&acc2)[PAIRED ? R : 1][PAIRED ? NB : 1], uint m_rows, uint rows,
        gemv_batch_rows map, ushort2 at) {
        for (uint r = 0; r < R; ++r) {
            uint n = map.at(r, at.y);
            if (n >= rows)
                continue;
            for (uint bb = 0; bb < NB; ++bb) {
                float2 c = reinterpret_cast<thread float2 &>(acc[r][bb].thread_elements());
                float2 c2 = float2(0.0f);
                if constexpr (PAIRED)
                    c2 = reinterpret_cast<thread float2 &>(acc2[r][bb].thread_elements());
                uint m = 8u * bb + at.x;
                if (m < m_rows)
                    emit<PAIRED>::run(out, m, n, c.x, c2.x);
                if (m + 1u < m_rows)
                    emit<PAIRED>::run(out, m + 1u, n, c.y, c2.y);
            }
        }
    }
};
template <>
struct gemv_batch_emit<true> {
    template <bool PAIRED, uint R, uint NB, typename Out>
    static void run(thread const Out &out, thread simdgroup_float8x8 (&acc)[R][NB],
        thread simdgroup_float8x8 (&)[PAIRED ? R : 1][PAIRED ? NB : 1], uint m_rows, uint rows,
        gemv_batch_rows map, ushort2 at) {
        static_assert(!PAIRED, "a column epilogue is plain");
        for (uint r = 0; r < R; ++r) {
            float column[8 * NB];
            for (uint bb = 0; bb < NB; ++bb) {
                float2 c = reinterpret_cast<thread float2 &>(acc[r][bb].thread_elements());
                for (ushort x = 0; x < 8; x += 2) {
                    float2 pair = simd_shuffle(c, fragment_lane(x, at.y));
                    column[8u * bb + x] = pair.x;
                    column[8u * bb + x + 1u] = pair.y;
                }
            }
            uint n = map.at(r, at.y);
            if (n >= rows)
                continue;
            for (uint bb = 0; bb < NB; ++bb) {
                uint m = 8u * bb + at.x;
                if (m < m_rows)
                    out.store_column(m, n, column);
                if (m + 1u < m_rows)
                    out.store_column(m + 1u, n, column);
            }
        }
    }
};

template <typename W, typename U, bool PAIRED, uint R, uint NB, bool COLUMNS = false, typename In, typename Out>
inline void gemv_batch_body(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    thread const Weights<U> &u, uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane, uint first_packet = 0, uint in_col0 = 0) {
    typedef typename In::activation A;
    typedef typename gemv_batch_operand<typename A::native, W, U, PAIRED>::type T;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    constexpr uint pad = (sizeof(T) == 2u) ? 8u : 4u;
    constexpr uint align = (RHT_MODE != 0u) ? 256u : 32u;
    constexpr uint chunk = (gemv_batch_shared_bytes / (8u * NB * uint(sizeof(T))) - pad) / align * align;
    static_assert(chunk >= align, "gemv_batch_body staging must fit at least one aligned chunk");
    constexpr uint pitch = chunk + pad;
    constexpr bool QUARTERS = gemv_batch_quarters<W>::value;
    static_assert(!PAIRED || gemv_batch_quarters<U>::value == QUARTERS,
        "a paired batched GEMV stages one column order for both tensors");
    threadgroup T *staged = reinterpret_cast<threadgroup T *>(shared);
    ushort2 at = fragment_coordinate(lane);
    uint pair_index = at.x / 2u;
    gemv_batch_rows map{tile * simdgroups * R * 8u, sg * R,
        w.tile() == 32u && (simdgroups * R) % 4u == 0u};
    uint thread_index = sg * 32u + lane;
    // A simdgroup none of whose blocks has a weight row is idle as a whole.
    bool active = false;
    typename Weights<W>::located a_at[R];
    typename Weights<U>::located b_at[R];
    for (uint r = 0; r < R; ++r) {
        active = active || map.at(r, 0u) < rows;
        uint n = min(map.at(r, at.y), rows - 1);
        a_at[r] = w.locate(n);
        if (PAIRED)
            b_at[r] = u.locate(n);
    }
    simdgroup_float8x8 acc[R][NB], acc2[PAIRED ? R : 1][PAIRED ? NB : 1];
    for (uint r = 0; r < R; ++r) {
        for (uint b = 0; b < NB; ++b) {
            acc[r][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if constexpr (PAIRED)
                acc2[r][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    typename W::packet a[R], a_next[R];
    typename U::packet b[PAIRED ? R : 1], b_next[PAIRED ? R : 1];
    typename packets::Block<W>::state a_run[R];
    typename packets::Block<U>::state b_run[PAIRED ? R : 1];
    for (uint c0 = 0; c0 < k; c0 += chunk) {
        uint packets = (min(chunk, k - c0) + 31u) / 32u;
        // The chunk's first packets load while the threadgroup stages it; a
        // threadgroup may run several batched GEMVs in turn, and the previous
        // chunk or call finishes reading the staging first.
        if (active) {
            for (uint r = 0; r < R; ++r) {
                a[r] = gemv_batch_load(w, a_at[r], first_packet + c0 / 32u, a_run[r], c0 == 0u);
                if constexpr (PAIRED)
                    b[r] = gemv_batch_load(u, b_at[r], first_packet + c0 / 32u, b_run[r], c0 == 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (RHT_MODE != 0u) {
            const uint blocks = packets >> 3u;
            for (uint mb = sg; mb < 8u * NB * blocks; mb += simdgroups) {
                const uint m = mb / blocks;
                const uint blk = mb - m * blocks;
                const uint g = (blk << 5u) + lane;
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows) {
                    in.load8(m, in_col0 + c0 + 8u * g, 0.0f, even, odd);
                    float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                    rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                    even = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
                    odd = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
                }
                if (QUARTERS) {
                    threadgroup T *packet = staged + m * pitch + 32u * (g / 4u);
                    for (uint j = 0; j < 4u; ++j)
                        *reinterpret_cast<threadgroup vec<T, 2> *>(packet + gemv_batch_column<true>(8u * (g % 4u) + 2u * j))
                            = vec<T, 2>(T(even[j]), T(odd[j]));
                } else {
                    threadgroup vec<T, 4> *dst = reinterpret_cast<threadgroup vec<T, 4> *>(staged + m * pitch + 8u * g);
                    dst[0] = vec<T, 4>(T(even.x), T(odd.x), T(even.y), T(odd.y));
                    dst[1] = vec<T, 4>(T(even.z), T(odd.z), T(even.w), T(odd.w));
                }
            }
        } else {
            for (uint item = thread_index; item < 8u * NB * 4u * packets; item += simdgroups * 32u) {
                uint m = item / (4u * packets), g = item % (4u * packets);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows)
                    in.load8(m, in_col0 + c0 + 8u * g, 0.0f, even, odd);
                if (QUARTERS) {
                    // Step g % 4's pair j is packet columns 8 (g % 4) + 2j, + 1.
                    threadgroup T *packet = staged + m * pitch + 32u * (g / 4u);
                    for (uint j = 0; j < 4u; ++j)
                        *reinterpret_cast<threadgroup vec<T, 2> *>(packet + gemv_batch_column<true>(8u * (g % 4u) + 2u * j))
                            = vec<T, 2>(T(even[j]), T(odd[j]));
                } else {
                    threadgroup vec<T, 4> *dst = reinterpret_cast<threadgroup vec<T, 4> *>(staged + m * pitch + 8u * g);
                    dst[0] = vec<T, 4>(T(even.x), T(odd.x), T(even.y), T(odd.y));
                    dst[1] = vec<T, 4>(T(even.z), T(odd.z), T(even.w), T(odd.w));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            continue;
        for (uint local = 0; local < packets; ++local) {
            if (local + 1u < packets) {
                for (uint r = 0; r < R; ++r) {
                    a_next[r] = gemv_batch_load(w, a_at[r], first_packet + c0 / 32u + local + 1u, a_run[r]);
                    if constexpr (PAIRED)
                        b_next[r] = gemv_batch_load(u, b_at[r], first_packet + c0 / 32u + local + 1u, b_run[r]);
                }
            }
            gemv_batch_step<T, W, U, PAIRED, R, NB>(acc, acc2, a, b, staged + 32u * local, pitch, pair_index);
            for (uint r = 0; r < R; ++r) {
                a[r] = a_next[r];
                if constexpr (PAIRED)
                    b[r] = b_next[r];
            }
        }
    }
    gemv_batch_emit<COLUMNS>::template run<PAIRED, R, NB>(out, acc, acc2, m_rows, rows, map, at);
}

#if SEISMIC_HAS_TENSOR_OPS
// Admission and B-tile element type for `gemv_batch_tensor` (`R == 1` so
// `cooperative_tensor` accumulators stay plain locals, reusing
// `gemv_batch_is_f16`, `packets::bf16_exact`, and Elastic trellis superblock
// scaling into exact/11-bit `half` codes with per-256-col F32 scale fold).
template <typename W>
struct gemv_batch_is_trellis {
    static constant constexpr bool value = (packets::trellis_grid<W>::value != 0u);
};

template <typename E, typename W, typename U, bool PAIRED, uint R>
struct gemv_batch_tensor_traits {
    static constant constexpr bool all_f16 =
        gemv_batch_is_f16<W>::value && (!PAIRED || gemv_batch_is_f16<U>::value);
    static constant constexpr bool use_bfloat =
        metal::is_same<E, bfloat>::value
        && packets::bf16_exact<W>::value
        && (!PAIRED || packets::bf16_exact<U>::value);
    static constant constexpr bool all_trellis =
        gemv_batch_is_trellis<W>::value && (!PAIRED || gemv_batch_is_trellis<U>::value);
    static constant constexpr bool admitted = (R == 1u || (R == 2u && all_trellis))
        && (all_f16 || use_bfloat || all_trellis);
    typedef typename metal::conditional<use_bfloat, bfloat, half>::type B;
};

// Weight loader/stager for `gemv_batch_tensor`: each of the 32 lanes in a
// simdgroup owns one quarter (8 consecutive columns) of one of the block's 8
// weight rows (`row_local = lane / 4`, `quarter = lane % 4`). Dense 16-bit
// weights load only their own 8 elements (one `uint4` = 16 bytes) directly;
// Elastic trellis weights decode unscaled codes directly into `half` (reading
// the LUT directly from constant memory) and fold their F32 UE4M3 scale once
// per 256-column superblock; <= 4-bit `bf16_exact` weights decode into `bfloat`.
template <typename W, typename B, bool DENSE16 = gemm_dense16<W>::value,
    bool TRELLIS = gemv_batch_is_trellis<W>::value>
struct gemv_batch_tensor_weight {
    typedef typename packets::Block<W>::state run_state;
    typename W::packet packet;

    inline void load(thread const Weights<W> &w, thread const typename Weights<W>::located &at,
        uint global_packet, uint, uint, uint, bool fresh, thread run_state &run) thread {
        packet = gemv_batch_load(w, at, global_packet, run, fresh);
    }

    inline float scale() const thread { return 1.0f; }

    inline void stage(threadgroup B *b_row, uint, uint quarter) const thread {
        static_assert(metal::is_same<B, bfloat>::value,
            "quantized gemv_batch_tensor stages into bfloat to preserve F32 exponent range");
        float4 even, odd;
        W::values(packet, quarter, even, odd);
        threadgroup bfloat4 *out = reinterpret_cast<threadgroup bfloat4 *>(b_row + 8u * quarter);
        out[0] = bfloat4(bfloat(even.x), bfloat(odd.x), bfloat(even.y), bfloat(odd.y));
        out[1] = bfloat4(bfloat(even.z), bfloat(odd.z), bfloat(even.w), bfloat(odd.w));
    }
};

template <typename W, typename B>
struct gemv_batch_tensor_weight<W, B, false, true> {
    typedef typename packets::TrellisCoop<W>::state run_state;
    typename packets::TrellisCoop<W>::packet packet;

    inline void load(thread const Weights<W> &, thread const typename Weights<W>::located &at,
        uint global_packet, uint, uint, uint quarter, bool fresh, thread run_state &run) thread {
        packet = packets::TrellisCoop<W>::load(at, global_packet, quarter, fresh, run);
    }

    inline float scale() const thread { return packet.scale; }

    inline void stage(threadgroup B *b_row, uint lane, uint quarter) const thread {
        static_assert(metal::is_same<B, half>::value || metal::is_same<B, bfloat>::value,
            "trellis gemv_batch_tensor stages unscaled codes into half or exact bfloat");
        vec<B, 4> lo, hi;
        packets::TrellisCoop<W>::template codes_vec4<B>(packet, lane, quarter, lo, hi);
        threadgroup vec<B, 4> *out = reinterpret_cast<threadgroup vec<B, 4> *>(b_row + 8u * quarter);
        out[0] = lo;
        out[1] = hi;
    }
};

template <typename W, typename B>
struct gemv_batch_tensor_weight<W, B, true, false> {
    typedef typename gemm_dense16<W>::elem WE;
    typedef typename packets::Block<W>::state run_state;
    uint4 words;

    inline void load(thread const Weights<W> &, thread const typename Weights<W>::located &at,
        uint global_packet, uint local_col, uint k, uint quarter, bool,
        thread run_state &) thread {
        const uint col = local_col + 8u * quarter;
        if (col < k) {
            const uint global_col = global_packet * 32u + 8u * quarter;
            const packets::weight_bytes ptr = packets::Dense<WE>::row_values(at) + ulong(global_col) * 2u;
            if (col + 8u <= k && packets::Dense<WE>::aligned16(at)) {
                words = *slab::as<uint4>(ptr);
            } else {
                const auto s = slab::as<ushort>(ptr);
                const ushort4 lo = ushort4(
                    col + 0u < k ? s[0] : ushort(0),
                    col + 1u < k ? s[1] : ushort(0),
                    col + 2u < k ? s[2] : ushort(0),
                    col + 3u < k ? s[3] : ushort(0));
                const ushort4 hi = ushort4(
                    col + 4u < k ? s[4] : ushort(0),
                    col + 5u < k ? s[5] : ushort(0),
                    col + 6u < k ? s[6] : ushort(0),
                    col + 7u < k ? s[7] : ushort(0));
                words = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
            }
        } else {
            words = uint4(0);
        }
    }

    inline float scale() const thread { return 1.0f; }

    inline void stage(threadgroup B *b_row, uint, uint quarter) const thread {
        static_assert(metal::is_same<B, typename WE::native>::value,
            "gemv_batch_tensor never narrows dense 16-bit weights across element types");
        *reinterpret_cast<threadgroup uint4 *>(b_row + 8u * quarter) = words;
    }
};

// Direct-to-register Metal 4 NAX path for Trellis `R == 2` (`m_rows <= 8`,
// `k % 32 == 0`): `matmul2d(16, 8, 32, false, true, false)` keeps weights
// (`16 x 32` `half`) 100% in register `cooperative_tensor` via `TrellisReg16x32`
// and reads activations (`8 x 32` native `E`) straight from `staged_a`.
// Eliminates `b_sg` TGEM staging (4224 B total TGEM for PLANES == 1, 8320 B
// with 32-bank `tgem_lut` for PLANES >= 2) and eliminates ALL `simdgroup_barrier`s
// from the inner K-loop.
template <typename W, typename U, bool PAIRED, bool COLUMNS = false, typename In, typename Out>
inline void gemv_batch_tensor_trellis_reg_16x8x32(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, thread const Weights<U> &u, uint m_rows, uint rows, uint k, uint tile,
    threadgroup uchar *shared, uint simdgroups, uint sg, uint lane, uint first_packet, uint in_col0) {
    typedef typename In::activation A;
    typedef typename A::native E;
    constexpr bool USE_BF16_LEFT = metal::is_same<E, bfloat>::value && packets::trellis_bf16_exact<W>::value
        && (!PAIRED || packets::trellis_bf16_exact<U>::value);
    typedef metal::conditional_t<USE_BF16_LEFT, bfloat, half> LeftE;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    constexpr uint chunk = 256u;
    constexpr uint a_pitch = chunk + 8u;
    constexpr bool USE_TGEM_LUT = (packets::trellis_planes<W>::value >= 2u)
        || (PAIRED && packets::trellis_planes<U>::value >= 2u);
    threadgroup uint *tgem_lut = reinterpret_cast<threadgroup uint *>(shared);
    threadgroup E *staged_a = reinterpret_cast<threadgroup E *>(shared + (USE_TGEM_LUT ? 4096u : 0u));

    typedef metal::extents<int32_t, 32, 8> right_extents;
    typedef metal::tensor<threadgroup E, right_extents, metal::tensor_inline> right_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> operation;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> mul_operation;
    operation op;
    mul_operation mul_op;
    typedef decltype(op.template get_left_input_cooperative_tensor<LeftE, E, float>()) left_t;
    typedef decltype(op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>()) destination;

    const uint r = ((lane >> 1u) & 3u) + ((lane >> 4u) & 1u) * 4u;
    const uint q = (lane & 1u) + ((lane >> 3u) & 1u) * 2u;
    const uint q_row = q & 1u;
    const uint q_hi = q >> 1u;
    const uint thread_index = sg * 32u + lane;
    if constexpr (USE_TGEM_LUT) {
        if constexpr (packets::trellis_planes<W>::value >= 2u)
            packets::trellis_stage_lut<W>(tgem_lut, thread_index, simdgroups * 32u);
        else
            packets::trellis_stage_lut<U>(tgem_lut, thread_index, simdgroups * 32u);
    }
    const uint sg_row0 = tile * simdgroups * 16u + sg * 16u;
    const bool active = sg_row0 < rows;
    const uint n0 = min(sg_row0 + r, rows - 1u);
    const uint n1 = min(sg_row0 + r + 8u, rows - 1u);
    const typename Weights<W>::located a_at0 = w.locate(n0);
    const typename Weights<W>::located a_at1 = w.locate(n1);
    typename Weights<U>::located b_at0, b_at1;
    if constexpr (PAIRED) {
        b_at0 = u.locate(n0);
        b_at1 = u.locate(n1);
    }

    destination acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>();
    destination acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>();
    destination partial = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>();
    PROJECTION_UNROLL
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) {
            acc[e] = 0.0f;
            if constexpr (PAIRED)
                acc2[e] = 0.0f;
        }
    }

    typename packets::TrellisReg16x32<W>::state a_run;
    typename packets::TrellisReg16x32<U>::state b_run;

    auto pack_left = [](thread left_t &left, vec<LeftE, 4> r0_lo, vec<LeftE, 4> r0_hi,
        vec<LeftE, 4> r1_lo, vec<LeftE, 4> r1_hi) {
        left[0] = r0_lo.x;  left[1] = r0_lo.y;  left[2] = r0_lo.z;  left[3] = r0_lo.w;
        left[4] = r1_lo.x;  left[5] = r1_lo.y;  left[6] = r1_lo.z;  left[7] = r1_lo.w;
        left[8] = r0_hi.x;  left[9] = r0_hi.y;  left[10] = r0_hi.z; left[11] = r0_hi.w;
        left[12] = r1_hi.x; left[13] = r1_hi.y; left[14] = r1_hi.z; left[15] = r1_hi.w;
    };

    for (uint c0 = 0; c0 < k; c0 += chunk) {
        const uint packets = min(chunk, k - c0) >> 5u;
        const uint p0 = first_packet + (c0 >> 5u);
        typename packets::TrellisReg16x32<W>::packet a, a_next;
        if (active)
            a = packets::TrellisReg16x32<W>::load(a_at0, a_at1, p0, q, c0 == 0u, a_run);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint stage_rows = (c0 > 0u) ? m_rows : 8u;
        if constexpr (RHT_MODE != 0u) {
            const uint blocks = packets >> 3u;
            for (uint mb = sg; mb < stage_rows * blocks; mb += simdgroups) {
                const uint m = mb / blocks;
                const uint blk = mb - m * blocks;
                const uint col = (blk << 8u) + (lane << 3u);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows) {
                    in.load8(m, in_col0 + c0 + col, 0.0f, even, odd);
                    float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                    rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                    even = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
                    odd = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
                }
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + col);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        } else {
            for (uint item = thread_index; item < stage_rows * 4u * packets; item += simdgroups * 32u) {
                const uint m = item / (4u * packets), g = item % (4u * packets);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows)
                    in.load8(m, in_col0 + c0 + 8u * g, 0.0f, even, odd);
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + 8u * g);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            continue;
        // Walk W over this 256-column superblock first, then U (when paired),
        // reusing `partial` and avoiding simultaneous live `a`/`b` packet state.
        // For compact residual-free `el4p1`/`el4p2`/`el6 COARSE=1` (`PLANES <= 2
        // && RES_BITS == 0`), fully unroll aligned 8-packet superblocks
        // (eliminates per-packet `sb_start`/`sb_end` branches and loop overhead
        // without spilling registers).
        if constexpr (packets::trellis_planes<W>::value <= 2u && packets::trellis_res_bits<W>::value == 0u) {
            if (packets == 8u && (p0 & 7u) == 0u) {
                PROJECTION_UNROLL
                for (uint local = 0; local < 8u; ++local) {
                    if (local + 1u < 8u)
                        a_next = packets::TrellisReg16x32<W>::load(a_at0, a_at1, p0 + local + 1u, q, false, a_run);
                    right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                    left_t left = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                    vec<LeftE, 4> r0_lo, r0_hi, r1_lo, r1_hi;
                    if constexpr (USE_TGEM_LUT)
                        packets::TrellisReg16x32<W>::template decode_rows_tgem<LeftE>(a, q, tgem_lut, r0_lo, r0_hi, r1_lo, r1_hi);
                    else
                        packets::TrellisReg16x32<W>::template decode_rows<LeftE>(a, q, r0_lo, r0_hi, r1_lo, r1_hi);
                    pack_left(left, r0_lo, r0_hi, r1_lo, r1_hi);
                    if (local == 0u)
                        mul_op.run(left, right_tile, partial);
                    else
                        op.run(left, right_tile, partial);
                    if (local == 7u) {
                        float s0, s1;
                        packets::TrellisReg16x32<W>::scales(a, q, s0, s1);
                        PROJECTION_UNROLL
                        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                            if (acc.is_valid_element(e)) {
                                const uint n_loc = uint(acc.get_multidimensional_index(e)[1]);
                                acc[e] = metal::fma(partial[e], (n_loc < 8u) ? s0 : s1, acc[e]);
                            }
                        }
                    }
                    a = a_next;
                }
            } else {
                for (uint local = 0; local < packets; ++local) {
                    if (local + 1u < packets)
                        a_next = packets::TrellisReg16x32<W>::load(a_at0, a_at1, p0 + local + 1u, q, false, a_run);
                    right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                    const uint p_cur = p0 + local;
                    const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
                    const bool sb_end = ((p_cur & 7u) == 7u) || (c0 + 32u * (local + 1u) >= k);
                    left_t left = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                    vec<LeftE, 4> r0_lo, r0_hi, r1_lo, r1_hi;
                    if constexpr (USE_TGEM_LUT)
                        packets::TrellisReg16x32<W>::template decode_rows_tgem<LeftE>(a, q, tgem_lut, r0_lo, r0_hi, r1_lo, r1_hi);
                    else
                        packets::TrellisReg16x32<W>::template decode_rows<LeftE>(a, q, r0_lo, r0_hi, r1_lo, r1_hi);
                    pack_left(left, r0_lo, r0_hi, r1_lo, r1_hi);
                    if (sb_start)
                        mul_op.run(left, right_tile, partial);
                    else
                        op.run(left, right_tile, partial);
                    if (sb_end) {
                        float s0, s1;
                        packets::TrellisReg16x32<W>::scales(a, q, s0, s1);
                        PROJECTION_UNROLL
                        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                            if (acc.is_valid_element(e)) {
                                const uint n_loc = uint(acc.get_multidimensional_index(e)[1]);
                                acc[e] = metal::fma(partial[e], (n_loc < 8u) ? s0 : s1, acc[e]);
                            }
                        }
                    }
                    a = a_next;
                }
            }
        } else {
            for (uint local = 0; local < packets; ++local) {
                if (local + 1u < packets)
                    a_next = packets::TrellisReg16x32<W>::load(a_at0, a_at1, p0 + local + 1u, q, false, a_run);
                right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                const uint p_cur = p0 + local;
                const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
                const bool sb_end = ((p_cur & 7u) == 7u) || (c0 + 32u * (local + 1u) >= k);
                left_t left = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                vec<LeftE, 4> r0_lo, r0_hi, r1_lo, r1_hi;
                if constexpr (USE_TGEM_LUT)
                    packets::TrellisReg16x32<W>::template decode_rows_tgem<LeftE>(a, q, tgem_lut, r0_lo, r0_hi, r1_lo, r1_hi);
                else
                    packets::TrellisReg16x32<W>::template decode_rows<LeftE>(a, q, r0_lo, r0_hi, r1_lo, r1_hi);
                pack_left(left, r0_lo, r0_hi, r1_lo, r1_hi);
                if (sb_start)
                    mul_op.run(left, right_tile, partial);
                else
                    op.run(left, right_tile, partial);
                if (sb_end) {
                    float s0, s1;
                    packets::TrellisReg16x32<W>::scales(a, q, s0, s1);
                    PROJECTION_UNROLL
                    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                        if (acc.is_valid_element(e)) {
                            const uint n_loc = uint(acc.get_multidimensional_index(e)[1]);
                            acc[e] = metal::fma(partial[e], (n_loc < 8u) ? s0 : s1, acc[e]);
                        }
                    }
                }
                a = a_next;
            }
        }
        if constexpr (PAIRED) {
            typename packets::TrellisReg16x32<U>::packet b =
                packets::TrellisReg16x32<U>::load(b_at0, b_at1, p0, q, c0 == 0u, b_run);
            typename packets::TrellisReg16x32<U>::packet b_next;
            if constexpr (packets::trellis_planes<U>::value <= 2u && packets::trellis_res_bits<U>::value == 0u) {
                if (packets == 8u && (p0 & 7u) == 0u) {
                    PROJECTION_UNROLL
                    for (uint local = 0; local < 8u; ++local) {
                        if (local + 1u < 8u)
                            b_next = packets::TrellisReg16x32<U>::load(b_at0, b_at1, p0 + local + 1u, q, false, b_run);
                        right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                        left_t left2 = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                        vec<LeftE, 4> b0_lo, b0_hi, b1_lo, b1_hi;
                        if constexpr (USE_TGEM_LUT)
                            packets::TrellisReg16x32<U>::template decode_rows_tgem<LeftE>(b, q, tgem_lut, b0_lo, b0_hi, b1_lo, b1_hi);
                        else
                            packets::TrellisReg16x32<U>::template decode_rows<LeftE>(b, q, b0_lo, b0_hi, b1_lo, b1_hi);
                        pack_left(left2, b0_lo, b0_hi, b1_lo, b1_hi);
                        if (local == 0u)
                            mul_op.run(left2, right_tile, partial);
                        else
                            op.run(left2, right_tile, partial);
                        if (local == 7u) {
                            float s0_2, s1_2;
                            packets::TrellisReg16x32<U>::scales(b, q, s0_2, s1_2);
                            PROJECTION_UNROLL
                            for (uint16_t e = 0; e < acc2.get_capacity(); ++e) {
                                if (acc2.is_valid_element(e)) {
                                    const uint n_loc = uint(acc2.get_multidimensional_index(e)[1]);
                                    acc2[e] = metal::fma(partial[e], (n_loc < 8u) ? s0_2 : s1_2, acc2[e]);
                                }
                            }
                        }
                        b = b_next;
                    }
                } else {
                    for (uint local = 0; local < packets; ++local) {
                        if (local + 1u < packets)
                            b_next = packets::TrellisReg16x32<U>::load(b_at0, b_at1, p0 + local + 1u, q, false, b_run);
                        right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                        const uint p_cur = p0 + local;
                        const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
                        const bool sb_end = ((p_cur & 7u) == 7u) || (c0 + 32u * (local + 1u) >= k);
                        left_t left2 = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                        vec<LeftE, 4> b0_lo, b0_hi, b1_lo, b1_hi;
                        if constexpr (USE_TGEM_LUT)
                            packets::TrellisReg16x32<U>::template decode_rows_tgem<LeftE>(b, q, tgem_lut, b0_lo, b0_hi, b1_lo, b1_hi);
                        else
                            packets::TrellisReg16x32<U>::template decode_rows<LeftE>(b, q, b0_lo, b0_hi, b1_lo, b1_hi);
                        pack_left(left2, b0_lo, b0_hi, b1_lo, b1_hi);
                        if (sb_start)
                            mul_op.run(left2, right_tile, partial);
                        else
                            op.run(left2, right_tile, partial);
                        if (sb_end) {
                            float s0_2, s1_2;
                            packets::TrellisReg16x32<U>::scales(b, q, s0_2, s1_2);
                            PROJECTION_UNROLL
                            for (uint16_t e = 0; e < acc2.get_capacity(); ++e) {
                                if (acc2.is_valid_element(e)) {
                                    const uint n_loc = uint(acc2.get_multidimensional_index(e)[1]);
                                    acc2[e] = metal::fma(partial[e], (n_loc < 8u) ? s0_2 : s1_2, acc2[e]);
                                }
                            }
                        }
                        b = b_next;
                    }
                }
            } else {
                for (uint local = 0; local < packets; ++local) {
                    if (local + 1u < packets)
                        b_next = packets::TrellisReg16x32<U>::load(b_at0, b_at1, p0 + local + 1u, q, false, b_run);
                    right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                    const uint p_cur = p0 + local;
                    const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
                    const bool sb_end = ((p_cur & 7u) == 7u) || (c0 + 32u * (local + 1u) >= k);
                    left_t left2 = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                    vec<LeftE, 4> b0_lo, b0_hi, b1_lo, b1_hi;
                    if constexpr (USE_TGEM_LUT)
                        packets::TrellisReg16x32<U>::template decode_rows_tgem<LeftE>(b, q, tgem_lut, b0_lo, b0_hi, b1_lo, b1_hi);
                    else
                        packets::TrellisReg16x32<U>::template decode_rows<LeftE>(b, q, b0_lo, b0_hi, b1_lo, b1_hi);
                    pack_left(left2, b0_lo, b0_hi, b1_lo, b1_hi);
                    if (sb_start)
                        mul_op.run(left2, right_tile, partial);
                    else
                        op.run(left2, right_tile, partial);
                    if (sb_end) {
                        float s0_2, s1_2;
                        packets::TrellisReg16x32<U>::scales(b, q, s0_2, s1_2);
                        PROJECTION_UNROLL
                        for (uint16_t e = 0; e < acc2.get_capacity(); ++e) {
                            if (acc2.is_valid_element(e)) {
                                const uint n_loc = uint(acc2.get_multidimensional_index(e)[1]);
                                acc2[e] = metal::fma(partial[e], (n_loc < 8u) ? s0_2 : s1_2, acc2[e]);
                            }
                        }
                    }
                    b = b_next;
                }
            }
        }
    }
    if constexpr (COLUMNS) {
        static_assert(!PAIRED, "a column epilogue is plain");
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            return;
        threadgroup float *scratch = reinterpret_cast<threadgroup float *>(staged_a) + sg * 128u;
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                auto idx = acc.get_multidimensional_index(e);
                scratch[uint(idx[1]) * 8u + uint(idx[0])] = acc[e];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row_local = r + 8u * q_row;
        const uint n = sg_row0 + row_local;
        if (n < rows) {
            float column[8];
            PROJECTION_UNROLL
            for (uint m = 0; m < 8u; ++m)
                column[m] = scratch[row_local * 8u + m];
            for (uint m = q_hi; m < m_rows; m += 2u)
                out.store_column(m, n, column);
        }
    } else {
        if (!active)
            return;
        with_static_round(out, [&](auto resolved) {
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                if (!acc.is_valid_element(e))
                    continue;
                auto idx = acc.get_multidimensional_index(e);
                const uint m = uint(idx[0]), n = sg_row0 + uint(idx[1]);
                if (m < m_rows && n < rows) {
                    const float c2 = PAIRED ? acc2[e] : 0.0f;
                    emit<PAIRED>::run(resolved, m, n, acc[e], c2);
                }
            }
        });
    }
}

// In-threadgroup 4-way K-split direct-to-register Metal 4 NAX path for small-N
// segmented Trellis projections (`K % 1024 == 0`, 16 output rows per TG, 4 SGs
// each owning disjoint 256-col superblocks `c0 = sg * 256 + 1024 * iter` in its
// own 4224 B TGEM slice with zero cross-SG barriers in the K-loop, reducing
// once in TGEM at the end). Serves M = 1..16 via 8-row outer loop.
template <typename W, typename In, typename Out>
inline void gemv_batch_tensor_trellis_reg_16x8x32_ksplit4(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared,
    uint sg, uint lane) {
    typedef typename In::activation A;
    typedef typename A::native E;
    constexpr bool USE_BF16_LEFT = metal::is_same<E, bfloat>::value && packets::trellis_bf16_exact<W>::value;
    typedef metal::conditional_t<USE_BF16_LEFT, bfloat, half> LeftE;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    constexpr uint chunk = 256u;
    constexpr uint a_pitch = chunk + 8u;
    constexpr uint sg_stage_elems = 8u * a_pitch;
    constexpr bool USE_TGEM_LUT = packets::trellis_planes<W>::value >= 2u;
    const uint thread_index = sg * 32u + lane;

    threadgroup uint *tgem_lut = reinterpret_cast<threadgroup uint *>(shared);
    threadgroup E *staged_a_all = reinterpret_cast<threadgroup E *>(shared + (USE_TGEM_LUT ? 4096u : 0u));
    threadgroup E *staged_a = staged_a_all + sg * sg_stage_elems;
    if constexpr (USE_TGEM_LUT) {
        packets::trellis_stage_lut<W>(tgem_lut, thread_index, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    typedef metal::extents<int32_t, 32, 8> right_extents;
    typedef metal::tensor<threadgroup E, right_extents, metal::tensor_inline> right_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> operation;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> mul_operation;
    operation op;
    mul_operation mul_op;
    typedef decltype(op.template get_left_input_cooperative_tensor<LeftE, E, float>()) left_t;
    typedef decltype(op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>()) destination;

    const uint r = ((lane >> 1u) & 3u) + ((lane >> 4u) & 1u) * 4u;
    const uint q = (lane & 1u) + ((lane >> 3u) & 1u) * 2u;
    const uint sg_row0 = tile * 16u;
    const bool active = sg_row0 < rows;
    const uint n0 = min(sg_row0 + r, rows - 1u);
    const uint n1 = min(sg_row0 + r + 8u, rows - 1u);
    const typename Weights<W>::located a_at0 = w.locate(n0);
    const typename Weights<W>::located a_at1 = w.locate(n1);

    auto pack_left = [](thread left_t &left, vec<LeftE, 4> r0_lo, vec<LeftE, 4> r0_hi,
        vec<LeftE, 4> r1_lo, vec<LeftE, 4> r1_hi) {
        left[0] = r0_lo.x;  left[1] = r0_lo.y;  left[2] = r0_lo.z;  left[3] = r0_lo.w;
        left[4] = r1_lo.x;  left[5] = r1_lo.y;  left[6] = r1_lo.z;  left[7] = r1_lo.w;
        left[8] = r0_hi.x;  left[9] = r0_hi.y;  left[10] = r0_hi.z; left[11] = r0_hi.w;
        left[12] = r1_hi.x; left[13] = r1_hi.y; left[14] = r1_hi.z; left[15] = r1_hi.w;
    };

    for (uint m0 = 0u; m0 < m_rows; m0 += 8u) {
        const uint m_sub = min(8u, m_rows - m0);
        destination acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
            right_tensor, float>();
        destination partial = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
            right_tensor, float>();
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e))
                acc[e] = 0.0f;
        }
        typename packets::TrellisReg16x32<W>::state a_run;
        if (active) {
            for (uint c0 = sg * chunk; c0 < k; c0 += 4u * chunk) {
                const uint p0 = c0 >> 5u;
                typename packets::TrellisReg16x32<W>::packet a =
                    packets::TrellisReg16x32<W>::load(a_at0, a_at1, p0, q, true, a_run);
                typename packets::TrellisReg16x32<W>::packet a_next;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint stage_rows = (c0 >= 4u * chunk) ? m_sub : 8u;
                const uint col = lane << 3u;
                for (uint mi = 0u; mi < stage_rows; ++mi) {
                    float4 even = float4(0.0f), odd = float4(0.0f);
                    if (mi < m_sub) {
                        in.load8(m0 + mi, c0 + col, 0.0f, even, odd);
                        if constexpr (RHT_MODE != 0u) {
                            float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                            rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                            even = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
                            odd = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
                        }
                    }
                    threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + mi * a_pitch + col);
                    dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                    dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint local = 0u; local < 8u; ++local) {
                    if (local + 1u < 8u)
                        a_next = packets::TrellisReg16x32<W>::load(a_at0, a_at1, p0 + local + 1u, q, false, a_run);
                    right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                    left_t left = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                    vec<LeftE, 4> r0_lo, r0_hi, r1_lo, r1_hi;
                    if constexpr (USE_TGEM_LUT)
                        packets::TrellisReg16x32<W>::template decode_rows_tgem<LeftE>(a, q, tgem_lut, r0_lo, r0_hi, r1_lo, r1_hi);
                    else
                        packets::TrellisReg16x32<W>::template decode_rows<LeftE>(a, q, r0_lo, r0_hi, r1_lo, r1_hi);
                    pack_left(left, r0_lo, r0_hi, r1_lo, r1_hi);
                    if (local == 0u)
                        mul_op.run(left, right_tile, partial);
                    else
                        op.run(left, right_tile, partial);
                    if (local == 7u) {
                        float s0, s1;
                        packets::TrellisReg16x32<W>::scales(a, q, s0, s1);
                        PROJECTION_UNROLL
                        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                            if (acc.is_valid_element(e)) {
                                const uint n_loc = uint(acc.get_multidimensional_index(e)[1]);
                                acc[e] = metal::fma(partial[e], (n_loc < 8u) ? s0 : s1, acc[e]);
                            }
                        }
                    }
                    a = a_next;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *reduce_buf = reinterpret_cast<threadgroup float *>(staged_a_all);
        if (active) {
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                if (acc.is_valid_element(e)) {
                    auto idx = acc.get_multidimensional_index(e);
                    reduce_buf[sg * 128u + uint(idx[1]) * 8u + uint(idx[0])] = acc[e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            const uint n_loc = thread_index >> 3u;
            const uint mi = thread_index & 7u;
            const uint n = sg_row0 + n_loc;
            if (mi < m_sub && n < rows) {
                const float sum = (reduce_buf[thread_index] + reduce_buf[128u + thread_index])
                    + (reduce_buf[256u + thread_index] + reduce_buf[384u + thread_index]);
                with_static_round(out, [&](auto resolved) {
                    emit<false>::run(resolved, m0 + mi, n, sum, 0.0f);
                });
            }
        }
        if (m0 + 8u < m_rows)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename W>
struct dense16_weight_traits {
    static constant constexpr bool value = false;
};
template <typename WE>
struct dense16_weight_traits<packets::Dense<WE>> {
    static constant constexpr bool value = (sizeof(typename WE::storage) == 2u);
    typedef WE element_type;
};

// Direct-to-register Metal 4 NAX path for dense 16-bit (`BF16`/`F16`) weights
// paired with `R == 2` segmented Trellis entries (`gated_delta_project_convolved`'s
// `alpha`/`beta` segments): runs in 4224 B TGEM (`chunk = 256`), allowing the
// whole segmented launch to drop `shared_bytes` from 15488 B to 4352 / 8448 B.
template <typename W, bool COLUMNS = false, typename In, typename Out>
inline void gemv_batch_tensor_dense16_reg_16x8x32(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane, uint first_packet, uint in_col0) {
    typedef typename In::activation A;
    typedef typename A::native E;
    typedef typename dense16_weight_traits<W>::element_type WE;
    typedef typename WE::native WB;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    constexpr uint chunk = 256u;
    constexpr uint a_pitch = chunk + 8u;
    threadgroup E *staged_a = reinterpret_cast<threadgroup E *>(shared);

    typedef metal::extents<int32_t, 32, 8> right_extents;
    typedef metal::tensor<threadgroup E, right_extents, metal::tensor_inline> right_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> operation;
    operation op;
    typedef decltype(op.template get_left_input_cooperative_tensor<WB, E, float>()) left_t;
    typedef decltype(op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>()) destination;

    const uint r = ((lane >> 1u) & 3u) + ((lane >> 4u) & 1u) * 4u;
    const uint q = (lane & 1u) + ((lane >> 3u) & 1u) * 2u;
    const uint thread_index = sg * 32u + lane;
    const uint sg_row0 = tile * simdgroups * 16u + sg * 16u;
    const bool active = sg_row0 < rows;
    const auto a_at0 = w.locate(min(sg_row0 + r, rows - 1u));
    const auto a_at1 = w.locate(min(sg_row0 + r + 8u, rows - 1u));

    destination acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        right_tensor, float>();
    PROJECTION_UNROLL
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e))
            acc[e] = 0.0f;
    }

    for (uint c0 = 0; c0 < k; c0 += chunk) {
        const uint packets = min(chunk, k - c0) >> 5u;
        const uint p0 = first_packet + (c0 >> 5u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint stage_rows = (c0 > 0u) ? m_rows : 8u;
        if constexpr (RHT_MODE != 0u) {
            const uint blocks = packets >> 3u;
            for (uint mb = sg; mb < stage_rows * blocks; mb += simdgroups) {
                const uint m = mb / blocks;
                const uint blk = mb - m * blocks;
                const uint col = (blk << 8u) + (lane << 3u);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows) {
                    in.load8(m, in_col0 + c0 + col, 0.0f, even, odd);
                    float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                    rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                    even = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
                    odd = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
                }
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + col);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        } else {
            for (uint item = thread_index; item < stage_rows * 4u * packets; item += simdgroups * 32u) {
                const uint m = item / (4u * packets), g = item % (4u * packets);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows)
                    in.load8(m, in_col0 + c0 + 8u * g, 0.0f, even, odd);
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + 8u * g);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            continue;
        for (uint local = 0; local < packets; ++local) {
            const uint col_base = (p0 + local) * 32u;
            const auto ptr0 = packets::Dense<WE>::row_values(a_at0);
            const auto ptr1 = packets::Dense<WE>::row_values(a_at1);
            const vec<WB, 4> r0_lo = *slab::as<vec<WB, 4>>(ptr0 + ulong(col_base + 4u * q) * 2ul);
            const vec<WB, 4> r0_hi = *slab::as<vec<WB, 4>>(ptr0 + ulong(col_base + 16u + 4u * q) * 2ul);
            const vec<WB, 4> r1_lo = *slab::as<vec<WB, 4>>(ptr1 + ulong(col_base + 4u * q) * 2ul);
            const vec<WB, 4> r1_hi = *slab::as<vec<WB, 4>>(ptr1 + ulong(col_base + 16u + 4u * q) * 2ul);
            left_t left = op.template get_left_input_cooperative_tensor<WB, E, float>();
            left[0] = r0_lo.x;  left[1] = r0_lo.y;  left[2] = r0_lo.z;  left[3] = r0_lo.w;
            left[4] = r1_lo.x;  left[5] = r1_lo.y;  left[6] = r1_lo.z;  left[7] = r1_lo.w;
            left[8] = r0_hi.x;  left[9] = r0_hi.y;  left[10] = r0_hi.z; left[11] = r0_hi.w;
            left[12] = r1_hi.x; left[13] = r1_hi.y; left[14] = r1_hi.z; left[15] = r1_hi.w;
            right_tensor right_tile(staged_a + 32u * local, right_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
            op.run(left, right_tile, acc);
        }
    }
    if constexpr (COLUMNS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            return;
        threadgroup float *scratch = reinterpret_cast<threadgroup float *>(staged_a) + sg * 128u;
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                auto idx = acc.get_multidimensional_index(e);
                scratch[uint(idx[1]) * 8u + uint(idx[0])] = acc[e];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint q_row = q & 1u;
        const uint q_hi = q >> 1u;
        const uint row_local = r + 8u * q_row;
        const uint n = sg_row0 + row_local;
        if (n < rows) {
            float column[8];
            PROJECTION_UNROLL
            for (uint m = 0; m < 8u; ++m)
                column[m] = scratch[row_local * 8u + m];
            for (uint m = q_hi; m < m_rows; m += 2u)
                out.store_column(m, n, column);
        }
    } else {
        if (!active)
            return;
        with_static_round(out, [&](auto resolved) {
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                if (!acc.is_valid_element(e))
                    continue;
                auto idx = acc.get_multidimensional_index(e);
                const uint m = uint(idx[0]), n = sg_row0 + uint(idx[1]);
                if (m < m_rows && n < rows)
                    emit<false>::run(resolved, m, n, acc[e], 0.0f);
            }
        });
    }
}

// Trellis fast path for `gemv_batch_tensor` when `k % 64 == 0` and
// `16 x 8 x 64` staging fits inside `gemv_batch_shared_bytes` (15488 B):
// uses K_TILE = 64 (`matmul2d(16, 8, 64)`, 2 packets per matmul -> 2x fewer
// matmuls and 2x fewer simdgroup barriers, 2 packets in flight per row),
// homogeneous `bfloat x bfloat` NAX for residual-free `el4p1..4`, and
// `simd_shuffle(sign_bytes)` decode.
template <typename W, typename U, bool PAIRED, bool COLUMNS = false, typename In, typename Out>
inline void gemv_batch_tensor_trellis_k64(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    thread const Weights<U> &u, uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane, uint first_packet, uint in_col0) {
    typedef typename In::activation A;
    typedef typename A::native E;
    typedef gemv_batch_tensor_traits<E, W, U, PAIRED, 1u> traits;
    typedef typename traits::B B;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    constexpr uint align = (RHT_MODE != 0u) ? 256u : 64u;
    constexpr uint b_pitch = 72u; // 64 cols + 8 pad
    constexpr uint b_sg_elems = 8u * b_pitch;
    const uint b_bytes = simdgroups * b_sg_elems * uint(sizeof(B));
    const uint a_bytes = gemv_batch_shared_bytes - b_bytes;
    const uint chunk = ((a_bytes / (16u * uint(sizeof(E)))) - 8u) / align * align;
    const uint a_pitch = chunk + 8u;
    threadgroup E *staged_a = reinterpret_cast<threadgroup E *>(shared);
    threadgroup B *b_sg = reinterpret_cast<threadgroup B *>(shared + gemv_batch_shared_bytes - b_bytes)
        + sg * b_sg_elems;

    typedef metal::extents<int32_t, 64, 16> a_extents;
    typedef metal::extents<int32_t, 64, 8> b_extents;
    typedef metal::tensor<threadgroup E, a_extents, metal::tensor_inline> a_tensor;
    typedef metal::tensor<threadgroup B, b_extents, metal::tensor_inline> b_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 64, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> operation;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 64, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> mul_operation;
    typedef typename operation::template cooperative_tensor_destination_t<a_tensor, b_tensor, float> destination;

    const uint row_local = lane / 4u, quarter = lane % 4u;
    const uint thread_index = sg * 32u + lane;
    gemv_batch_rows map{tile * simdgroups * 8u, sg,
        w.tile() == 32u && simdgroups % 4u == 0u};

    const bool active = map.at(0u, 0u) < rows;
    const uint clamped_n = min(map.at(0u, row_local), rows - 1u);
    typename Weights<W>::located a_at = w.locate(clamped_n);
    typename Weights<U>::located b_at;
    if constexpr (PAIRED)
        b_at = u.locate(clamped_n);

    operation op;
    mul_operation mul_op;
    destination acc = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination acc2 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination partial = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination partial2 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    PROJECTION_UNROLL
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) {
            acc[e] = 0.0f;
            if constexpr (PAIRED)
                acc2[e] = 0.0f;
        }
    }

    gemv_batch_tensor_weight<W, B> a0, a1, a0_next, a1_next;
    gemv_batch_tensor_weight<U, B> b0, b1, b0_next, b1_next;
    typename gemv_batch_tensor_weight<W, B>::run_state a_run;
    typename gemv_batch_tensor_weight<U, B>::run_state b_run;
    b_tensor b_tile(b_sg, b_extents(), metal::array<int32_t, 2>{1, int32_t(b_pitch)});

    for (uint c0 = 0; c0 < k; c0 += chunk) {
        const uint packets = min(chunk, k - c0) >> 5u;
        const uint p0 = first_packet + (c0 >> 5u);
        if (active) {
            a0.load(w, a_at, p0, c0, k, quarter, c0 == 0u, a_run);
            a1.load(w, a_at, p0 + 1u, c0 + 32u, k, quarter, false, a_run);
            if constexpr (PAIRED) {
                b0.load(u, b_at, p0, c0, k, quarter, c0 == 0u, b_run);
                b1.load(u, b_at, p0 + 1u, c0 + 32u, k, quarter, false, b_run);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint stage_rows = (c0 > 0u) ? m_rows : 16u;
        if constexpr (RHT_MODE != 0u) {
            const uint blocks = packets >> 3u;
            for (uint mb = sg; mb < stage_rows * blocks; mb += simdgroups) {
                const uint m = mb / blocks;
                const uint blk = mb - m * blocks;
                const uint col = (blk << 8u) + (lane << 3u);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows) {
                    in.load8(m, in_col0 + c0 + col, 0.0f, even, odd);
                    float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                    rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                    even = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
                    odd = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
                }
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + col);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        } else {
            for (uint item = thread_index; item < stage_rows * 4u * packets; item += simdgroups * 32u) {
                const uint m = item / (4u * packets), g = item % (4u * packets);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows)
                    in.load8(m, in_col0 + c0 + 8u * g, 0.0f, even, odd);
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + 8u * g);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            continue;
        for (uint local = 0; local < packets; local += 2u) {
            if (local + 2u < packets) {
                const uint p_next = p0 + local + 2u;
                const uint col_next = c0 + 32u * (local + 2u);
                a0_next.load(w, a_at, p_next, col_next, k, quarter, false, a_run);
                a1_next.load(w, a_at, p_next + 1u, col_next + 32u, k, quarter, false, a_run);
                if constexpr (PAIRED) {
                    b0_next.load(u, b_at, p_next, col_next, k, quarter, false, b_run);
                    b1_next.load(u, b_at, p_next + 1u, col_next + 32u, k, quarter, false, b_run);
                }
            }
            a_tensor a_tile(staged_a + 32u * local, a_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
            const uint p_cur = p0 + local;
            const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
            const bool sb_end = ((p_cur & 7u) == 6u) || (c0 + 32u * (local + 2u) >= k);
            a0.stage(b_sg + row_local * b_pitch, lane, quarter);
            a1.stage(b_sg + row_local * b_pitch + 32u, lane, quarter);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sb_start)
                mul_op.run(a_tile, b_tile, partial);
            else
                op.run(a_tile, b_tile, partial);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sb_end) {
                const float my_scale = a0.scale();
                PROJECTION_UNROLL
                for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                    const uint col = acc.is_valid_element(e) ? uint(acc.get_multidimensional_index(e)[0]) : 0u;
                    const float s = metal::simd_shuffle(my_scale, ushort(col << 2u));
                    if (acc.is_valid_element(e))
                        acc[e] = metal::fma(partial[e], s, acc[e]);
                }
            }
            if constexpr (PAIRED) {
                b0.stage(b_sg + row_local * b_pitch, lane, quarter);
                b1.stage(b_sg + row_local * b_pitch + 32u, lane, quarter);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (sb_start)
                    mul_op.run(a_tile, b_tile, partial2);
                else
                    op.run(a_tile, b_tile, partial2);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (sb_end) {
                    const float my_scale2 = b0.scale();
                    PROJECTION_UNROLL
                    for (uint16_t e = 0; e < acc2.get_capacity(); ++e) {
                        const uint col = acc2.is_valid_element(e) ? uint(acc2.get_multidimensional_index(e)[0]) : 0u;
                        const float s2 = metal::simd_shuffle(my_scale2, ushort(col << 2u));
                        if (acc2.is_valid_element(e))
                            acc2[e] = metal::fma(partial2[e], s2, acc2[e]);
                    }
                }
            }
            a0 = a0_next;
            a1 = a1_next;
            if constexpr (PAIRED) {
                b0 = b0_next;
                b1 = b1_next;
            }
        }
    }
    if (!active)
        return;
    if constexpr (COLUMNS) {
        static_assert(!PAIRED, "a column epilogue is plain");
        threadgroup float *scratch = reinterpret_cast<threadgroup float *>(b_sg);
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                auto idx = acc.get_multidimensional_index(e);
                scratch[uint(idx[0]) * 16u + uint(idx[1])] = acc[e];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint n = map.at(0u, row_local);
        if (n < rows) {
            float column[16];
            PROJECTION_UNROLL
            for (uint m = 0; m < 16u; ++m)
                column[m] = scratch[row_local * 16u + m];
            for (uint m = quarter; m < m_rows; m += 4u)
                out.store_column(m, n, column);
        }
    } else {
        with_static_round(out, [&](auto resolved) {
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                if (!acc.is_valid_element(e))
                    continue;
                auto idx = acc.get_multidimensional_index(e);
                const uint m = uint(idx[1]), n = map.at(0u, uint(idx[0]));
                if (m < m_rows && n < rows) {
                    const float c2 = PAIRED ? acc2[e] : 0.0f;
                    emit<PAIRED>::run(resolved, m, n, acc[e], c2);
                }
            }
        });
    }
}

// Batched GEMV on Metal 4 tensor operations (`matmul2d` 16 x 8 x 32 per
// simdgroup, F32 accumulator, `R = 1`): handles M = 1..16 in a single 16-row
// tile with activations staged in native A (`half` or `bfloat`, applying static
// RHT256 in-staging when `rht_mode_of<In>::value != 0`) and per-simdgroup
// 8 x 32 weight staging in `gemv_batch_tensor_traits<E, W, U, PAIRED, 1>::B`.
// Fits inside `gemv_batch_shared_bytes` (15488 B) for any `simdgroups <= 16`.
template <typename W, typename U, bool PAIRED, bool COLUMNS = false, typename In, typename Out>
inline void gemv_batch_tensor(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    thread const Weights<U> &u, uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane, uint first_packet = 0, uint in_col0 = 0) {
    typedef typename In::activation A;
    typedef typename A::native E;
    typedef gemv_batch_tensor_traits<E, W, U, PAIRED, 1u> traits;
    typedef typename traits::B B;
    constexpr bool TRELLIS = traits::all_trellis;
    constexpr uint RHT_MODE = rht_mode_of<In>::value;
    if constexpr (TRELLIS) {
        constexpr uint k64_align = (RHT_MODE != 0u) ? 256u : 64u;
        const uint k64_b_bytes = simdgroups * 8u * 72u * uint(sizeof(B));
        if ((k & 63u) == 0u && (first_packet & 1u) == 0u
            && k64_b_bytes + 16u * (k64_align + 8u) * uint(sizeof(E)) <= gemv_batch_shared_bytes) {
            gemv_batch_tensor_trellis_k64<W, U, PAIRED, COLUMNS>(in, out, w, u, m_rows, rows, k, tile, shared,
                simdgroups, sg, lane, first_packet, in_col0);
            return;
        }
    }
    constexpr uint align = (RHT_MODE != 0u) ? 256u : 32u;
    constexpr uint b_pitch = 40u;
    constexpr uint b_sg_elems = 8u * b_pitch;
    const uint b_bytes = simdgroups * b_sg_elems * uint(sizeof(B));
    const uint a_bytes = gemv_batch_shared_bytes - b_bytes;
    const uint chunk = ((a_bytes / (16u * uint(sizeof(E)))) - 8u) / align * align;
    const uint a_pitch = chunk + 8u;
    threadgroup E *staged_a = reinterpret_cast<threadgroup E *>(shared);
    threadgroup B *b_sg = reinterpret_cast<threadgroup B *>(shared + gemv_batch_shared_bytes - b_bytes)
        + sg * b_sg_elems;

    typedef metal::extents<int32_t, 32, 16> a_extents;
    typedef metal::extents<int32_t, 32, 8> b_extents;
    typedef metal::tensor<threadgroup E, a_extents, metal::tensor_inline> a_tensor;
    typedef metal::tensor<threadgroup B, b_extents, metal::tensor_inline> b_tensor;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> operation;
    typedef mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> mul_operation;
    typedef typename operation::template cooperative_tensor_destination_t<a_tensor, b_tensor, float> destination;

    const uint row_local = lane / 4u, quarter = lane % 4u;
    const uint thread_index = sg * 32u + lane;
    gemv_batch_rows map{tile * simdgroups * 8u, sg,
        w.tile() == 32u && simdgroups % 4u == 0u};

    const bool active = map.at(0u, 0u) < rows;
    const uint clamped_n = min(map.at(0u, row_local), rows - 1u);
    typename Weights<W>::located a_at = w.locate(clamped_n);
    typename Weights<U>::located b_at;
    if constexpr (PAIRED)
        b_at = u.locate(clamped_n);

    operation op;
    mul_operation mul_op;
    destination acc = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination acc2 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination partial = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    destination partial2 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
    PROJECTION_UNROLL
    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) {
            acc[e] = 0.0f;
            if constexpr (PAIRED)
                acc2[e] = 0.0f;
        }
    }

    gemv_batch_tensor_weight<W, B> a, a_next;
    gemv_batch_tensor_weight<U, B> b, b_next;
    typename gemv_batch_tensor_weight<W, B>::run_state a_run;
    typename gemv_batch_tensor_weight<U, B>::run_state b_run;
    b_tensor b_tile(b_sg, b_extents(), metal::array<int32_t, 2>{1, int32_t(b_pitch)});

    for (uint c0 = 0; c0 < k; c0 += chunk) {
        const uint packets = (min(chunk, k - c0) + 31u) / 32u;
        const uint p0 = first_packet + c0 / 32u;
        if (active) {
            a.load(w, a_at, p0, c0, k, quarter, c0 == 0u, a_run);
            if constexpr (PAIRED)
                b.load(u, b_at, p0, c0, k, quarter, c0 == 0u, b_run);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint stage_rows = (TRELLIS && c0 > 0u) ? m_rows : 16u;
        if constexpr (RHT_MODE != 0u) {
            const uint blocks = packets >> 3u;
            for (uint mb = sg; mb < stage_rows * blocks; mb += simdgroups) {
                const uint m = mb / blocks;
                const uint blk = mb - m * blocks;
                const uint col = (blk << 8u) + (lane << 3u);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows) {
                    in.load8(m, in_col0 + c0 + col, 0.0f, even, odd);
                    float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                    rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                    even = float4(A::round(v[0]), A::round(v[2]), A::round(v[4]), A::round(v[6]));
                    odd = float4(A::round(v[1]), A::round(v[3]), A::round(v[5]), A::round(v[7]));
                }
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + col);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        } else {
            for (uint item = thread_index; item < stage_rows * 4u * packets; item += simdgroups * 32u) {
                const uint m = item / (4u * packets), g = item % (4u * packets);
                float4 even = float4(0.0f), odd = float4(0.0f);
                if (m < m_rows)
                    in.load8(m, in_col0 + c0 + 8u * g, 0.0f, even, odd);
                threadgroup vec<E, 4> *dst = reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + m * a_pitch + 8u * g);
                dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active)
            continue;
        for (uint local = 0; local < packets; ++local) {
            if (local + 1u < packets) {
                const uint p_next = p0 + local + 1u;
                const uint col_next = c0 + 32u * (local + 1u);
                a_next.load(w, a_at, p_next, col_next, k, quarter, false, a_run);
                if constexpr (PAIRED)
                    b_next.load(u, b_at, p_next, col_next, k, quarter, false, b_run);
            }
            a_tensor a_tile(staged_a + 32u * local, a_extents(), metal::array<int32_t, 2>{1, int32_t(a_pitch)});
            if constexpr (TRELLIS) {
                const uint p_cur = p0 + local;
                const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
                const bool sb_end = ((p_cur & 7u) == 7u) || (c0 + 32u * (local + 1u) >= k);
                a.stage(b_sg + row_local * b_pitch, lane, quarter);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (sb_start)
                    mul_op.run(a_tile, b_tile, partial);
                else
                    op.run(a_tile, b_tile, partial);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (sb_end) {
                    const float my_scale = a.scale();
                    PROJECTION_UNROLL
                    for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                        const uint col = acc.is_valid_element(e) ? uint(acc.get_multidimensional_index(e)[0]) : 0u;
                        const float s = metal::simd_shuffle(my_scale, ushort(col << 2u));
                        if (acc.is_valid_element(e))
                            acc[e] = metal::fma(partial[e], s, acc[e]);
                    }
                }
                if constexpr (PAIRED) {
                    b.stage(b_sg + row_local * b_pitch, lane, quarter);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (sb_start)
                        mul_op.run(a_tile, b_tile, partial2);
                    else
                        op.run(a_tile, b_tile, partial2);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (sb_end) {
                        const float my_scale2 = b.scale();
                        PROJECTION_UNROLL
                        for (uint16_t e = 0; e < acc2.get_capacity(); ++e) {
                            const uint col = acc2.is_valid_element(e) ? uint(acc2.get_multidimensional_index(e)[0]) : 0u;
                            const float s2 = metal::simd_shuffle(my_scale2, ushort(col << 2u));
                            if (acc2.is_valid_element(e))
                                acc2[e] = metal::fma(partial2[e], s2, acc2[e]);
                        }
                    }
                }
            } else {
                a.stage(b_sg + row_local * b_pitch, lane, quarter);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(a_tile, b_tile, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (PAIRED) {
                    b.stage(b_sg + row_local * b_pitch, lane, quarter);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op.run(a_tile, b_tile, acc2);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            a = a_next;
            if constexpr (PAIRED)
                b = b_next;
        }
    }
    if (!active)
        return;
    if constexpr (COLUMNS) {
        static_assert(!PAIRED, "a column epilogue is plain");
        threadgroup float *scratch = reinterpret_cast<threadgroup float *>(b_sg);
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                auto idx = acc.get_multidimensional_index(e);
                scratch[uint(idx[0]) * 16u + uint(idx[1])] = acc[e];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint n = map.at(0u, row_local);
        if (n < rows) {
            float column[16];
            PROJECTION_UNROLL
            for (uint m = 0; m < 16u; ++m)
                column[m] = scratch[row_local * 16u + m];
            for (uint m = quarter; m < m_rows; m += 4u)
                out.store_column(m, n, column);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e))
                continue;
            auto idx = acc.get_multidimensional_index(e);
            const uint m = uint(idx[1]);
            const uint n = map.at(0u, uint(idx[0]));
            if (m < m_rows && n < rows)
                emit<PAIRED>::run(out, m, n, acc[e], PAIRED ? acc2[e] : 0.0f);
        }
    }
}
#endif

template <typename In>
struct BatchRowOffsetIn {
    typedef typename In::activation activation;
    In base_in;
    uint row_offset;
    uint width() const { return base_in.width(); }
    void load8(uint m, uint k, float inv, thread float4 &even, thread float4 &odd) const {
        base_in.load8(row_offset + m, k, inv, even, odd);
    }
};
template <typename In>
struct rht_mode_of<BatchRowOffsetIn<In>> {
    static constant constexpr uint value = rht_mode_of<In>::value;
};

template <typename Out>
struct BatchRowOffsetOut {
    Out base_out;
    uint row_offset;
    void store(uint m, uint n, float v) const { base_out.store(row_offset + m, n, v); }
    void store_pair(uint m, uint n, float gate, float up) const { base_out.store_pair(row_offset + m, n, gate, up); }
};

template <typename W, uint R, typename In, typename Out>
inline void gemv_batch_runtime(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared, uint simdgroups,
    uint sg, uint lane, uint first_packet = 0, uint in_col0 = 0) {
    typedef typename In::activation::native E;
#if SEISMIC_HAS_TENSOR_OPS
    if constexpr (R == 2u && dense16_weight_traits<W>::value) {
        if ((k & 31u) == 0u && simdgroups <= 8u && m_rows <= 8u) {
            gemv_batch_tensor_dense16_reg_16x8x32<W>(in, out, w, m_rows, rows, k, tile, shared, simdgroups, sg,
                lane, first_packet, in_col0);
            return;
        }
    }
    if constexpr (gemv_batch_tensor_traits<E, W, W, false, R>::admitted) {
        if constexpr (R == 2u) {
            if ((k & 31u) == 0u && simdgroups <= 8u) {
                if (m_rows <= 8u) {
                    gemv_batch_tensor_trellis_reg_16x8x32<W, W, false, false>(in, out, w, w, m_rows, rows, k, tile,
                        shared, simdgroups, sg, lane, first_packet, in_col0);
                } else {
                    for (uint base = 0u; base < m_rows; base += 8u) {
                        const uint chunk_m = min(8u, m_rows - base);
                        if (base > 0u)
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        gemv_batch_tensor_trellis_reg_16x8x32<W, W, false, false>(BatchRowOffsetIn<In>{in, base},
                            BatchRowOffsetOut<Out>{out, base}, w, w, chunk_m, rows, k, tile, shared, simdgroups, sg,
                            lane, first_packet, in_col0);
                    }
                }
                return;
            }
        } else {
            const bool fits = (simdgroups <= 16u)
                && (rht_mode_of<In>::value == 0u
                    || (gemv_batch_shared_bytes >= simdgroups * 8u * 40u * uint(sizeof(typename gemv_batch_tensor_traits<E, W, W, false, R>::B))
                        + 16u * 264u * uint(sizeof(E))));
            if (fits) {
                gemv_batch_tensor<W, W, false, false>(in, out, w, w, m_rows, rows, k, tile, shared, simdgroups, sg,
                    lane, first_packet, in_col0);
                return;
            }
        }
    }
#endif
    typedef typename gemv_batch_operand<E, W, W, false>::type T;
    if constexpr (rht_mode_of<In>::value != 0u && sizeof(T) == 4u) {
        for (uint base = 0u; base < m_rows; base += 8u) {
            const uint chunk = min(8u, m_rows - base);
            if (base > 0u)
                threadgroup_barrier(mem_flags::mem_threadgroup);
            gemv_batch_body<W, W, false, R, 1>(BatchRowOffsetIn<In>{in, base}, BatchRowOffsetOut<Out>{out, base}, w, w,
                chunk, rows, k, tile, shared, simdgroups, sg, lane, first_packet, in_col0);
        }
    } else if (m_rows <= 8) {
        gemv_batch_body<W, W, false, R, 1>(in, out, w, w, m_rows, rows, k, tile, shared, simdgroups, sg, lane,
            first_packet, in_col0);
    } else {
        gemv_batch_body<W, W, false, R, 2>(in, out, w, w, m_rows, rows, k, tile, shared, simdgroups, sg, lane,
            first_packet, in_col0);
    }
}

// `gemv_batch_runtime` with a column epilogue (`gemv_emit<true>`).
template <typename W, uint R, typename In, typename Out>
inline void gemv_batch_columns_runtime(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared, uint simdgroups,
    uint sg, uint lane) {
    typedef typename In::activation::native E;
#if SEISMIC_HAS_TENSOR_OPS
    if constexpr (R == 2u && dense16_weight_traits<W>::value) {
        if (m_rows <= 8u && (k & 31u) == 0u && simdgroups <= 8u) {
            gemv_batch_tensor_dense16_reg_16x8x32<W, true>(in, out, w, m_rows, rows, k, tile, shared, simdgroups, sg,
                lane, 0u, 0u);
            return;
        }
    }
    if constexpr (gemv_batch_tensor_traits<E, W, W, false, R>::admitted) {
        if constexpr (R == 2u) {
            if (m_rows <= 8u && (k & 31u) == 0u && simdgroups <= 8u) {
                gemv_batch_tensor_trellis_reg_16x8x32<W, W, false, true>(in, out, w, w, m_rows, rows, k, tile, shared,
                    simdgroups, sg, lane, 0u, 0u);
                return;
            }
        } else {
            const bool fits = (simdgroups <= 16u)
                && (rht_mode_of<In>::value == 0u
                    || (gemv_batch_shared_bytes >= simdgroups * 8u * 40u * uint(sizeof(typename gemv_batch_tensor_traits<E, W, W, false, R>::B))
                        + 16u * 264u * uint(sizeof(E))));
            if (fits) {
                gemv_batch_tensor<W, W, false, true>(in, out, w, w, m_rows, rows, k, tile, shared, simdgroups, sg,
                    lane);
                return;
            }
        }
    }
#endif
    if (m_rows <= 8)
        gemv_batch_body<W, W, false, R, 1, true>(in, out, w, w, m_rows, rows, k, tile, shared, simdgroups, sg, lane);
    else
        gemv_batch_body<W, W, false, R, 2, true>(in, out, w, w, m_rows, rows, k, tile, shared, simdgroups, sg, lane);
}

template <typename G, typename U, uint R, typename In, typename Out>
inline void gemv_batch_paired_runtime(thread const In &in, thread const Out &out, thread const Weights<G> &gate,
    thread const Weights<U> &up, uint m_rows, uint rows, uint k, uint tile, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane) {
    typedef typename In::activation::native E;
#if SEISMIC_HAS_TENSOR_OPS
    if constexpr (gemv_batch_tensor_traits<E, G, U, true, R>::admitted) {
        if constexpr (R == 2u) {
            if ((k & 31u) == 0u && simdgroups <= 8u) {
                if (m_rows <= 8u) {
                    gemv_batch_tensor_trellis_reg_16x8x32<G, U, true, false>(in, out, gate, up, m_rows, rows, k, tile,
                        shared, simdgroups, sg, lane, 0u, 0u);
                } else {
                    for (uint base = 0u; base < m_rows; base += 8u) {
                        const uint chunk_m = min(8u, m_rows - base);
                        if (base > 0u)
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        gemv_batch_tensor_trellis_reg_16x8x32<G, U, true, false>(BatchRowOffsetIn<In>{in, base},
                            BatchRowOffsetOut<Out>{out, base}, gate, up, chunk_m, rows, k, tile, shared, simdgroups, sg,
                            lane, 0u, 0u);
                    }
                }
                return;
            }
        } else {
            const bool fits = (simdgroups <= 16u)
                && (rht_mode_of<In>::value == 0u
                    || (gemv_batch_shared_bytes >= simdgroups * 8u * 40u * uint(sizeof(typename gemv_batch_tensor_traits<E, G, U, true, R>::B))
                        + 16u * 264u * uint(sizeof(E))));
            if (fits) {
                gemv_batch_tensor<G, U, true, false>(in, out, gate, up, m_rows, rows, k, tile, shared, simdgroups, sg,
                    lane);
                return;
            }
        }
    }
#endif
    typedef typename gemv_batch_operand<E, G, U, true>::type T;
    if constexpr (rht_mode_of<In>::value != 0u && sizeof(T) == 4u) {
        for (uint base = 0u; base < m_rows; base += 8u) {
            const uint chunk = min(8u, m_rows - base);
            if (base > 0u)
                threadgroup_barrier(mem_flags::mem_threadgroup);
            gemv_batch_body<G, U, true, R, 1>(BatchRowOffsetIn<In>{in, base}, BatchRowOffsetOut<Out>{out, base}, gate,
                up, chunk, rows, k, tile, shared, simdgroups, sg, lane);
        }
    } else if (m_rows <= 8) {
        gemv_batch_body<G, U, true, R, 1>(in, out, gate, up, m_rows, rows, k, tile, shared, simdgroups, sg, lane);
    } else {
        gemv_batch_body<G, U, true, R, 2>(in, out, gate, up, m_rows, rows, k, tile, shared, simdgroups, sg, lane);
    }
}

#if !SEISMIC_HAS_TENSOR_OPS
// ---------------------------------------------------------------------------
// The GEMM's one-row form (simdgroup matrices only): the first tile of a
// GEMM whose rows fit one fragment row (`gemm_row_rows`), with the GEMM's
// bits and no threadgroup-wide weight staging. Each output is the GEMM's
// chain: its row of activations (A, as stored) by its weight row staged by
// `gemm_store_step` (B, read as the GEMM reads its B tile), in 8-deep
// simdgroup multiply-accumulates ascending along K from zero, the same
// fragment operation with the same operand roles; an output's chain reads
// only its own row and weight row, so which rows and columns share its
// fragments changes no bit. The tile's TN / 16 simdgroups (the GEMM's
// threads) own two blocks of 8 weight rows each, placed as the batched GEMV
// places its blocks (`gemv_batch_rows`): blocks 2 sg and 2 sg + 1 of the
// tile (plain), or block sg of gate and of up (paired). Each simdgroup
// stages its own 16-row B tile a packet at a time, lane l decoding step
// l % 4 of row l / 4 of both blocks straight from device memory, ordered by
// simdgroup barriers alone. The activation rows are staged in the rest of
// the tile's threadgroup buffer in chunks of whole packets, rows past
// `m_rows` zero.
constant constexpr uint gemm_row_rows = 8;

// Halves of one simdgroup's B tile.
constant constexpr uint gemm_row_b = 16u * gemm_lda;

template <uint TM, uint TN, typename E>
constexpr uint gemm_row_chunk() {
    return ((gemm_tile<TM, TN>::bytes - TN / 16u * gemm_row_b * 2u) / (gemm_row_rows * sizeof(E)) - 8u) / 32u * 32u;
}

// `emit(m, n, first, second)` as `gemm_fragment_engine::emit`, from the
// tile's weight row (plain) or feature (paired) `first`.
template <typename W, typename U, bool PAIRED, uint TM, uint TN, typename In, typename F>
inline void gemm_row_run(thread const In &in, thread const Weights<W> &w, thread const Weights<U> &u, uint first,
    uint rows, uint m_rows, uint k, threadgroup uchar *shared, uint sg, uint lane, thread const F &emit) {
    typedef typename In::activation::native E;
    typedef typename gemm_b_element<E, W, U, PAIRED>::type B;
    constexpr uint chunk = gemm_row_chunk<TM, TN, E>();
    constexpr uint pitch = chunk + 8u;
    constexpr uint threads = gemm_tile<TM, TN>::threads;
    constexpr uint blocks = PAIRED ? 1u : 2u;   // of each simdgroup, per tensor
    static_assert(threads == TN * 2u, "the one-row form's simdgroups own 16 weight rows each");
    threadgroup E *staged = reinterpret_cast<threadgroup E *>(shared);
    threadgroup B *tile = reinterpret_cast<threadgroup B *>(staged + gemm_row_rows * pitch) + sg * gemm_row_b;
    const ushort2 at = fragment_coordinate(lane);
    const gemv_batch_rows map{first, blocks * sg, w.tile() == 32u && (TN / 16u * blocks) % 4u == 0u};
    // Fragment 0 is block 0 of W (B tile rows 0..7); fragment 1 block 1 of W
    // (plain, U = W) or block 0 of U (paired), rows 8..15.
    const uint second = PAIRED ? 0u : 1u;
    const uint row = lane / 4u, step_of = lane % 4u;
    const typename Weights<W>::located w_at = w.locate(min(map.at(0u, row), rows - 1u));
    const typename Weights<U>::located u_at = u.locate(min(map.at(second, row), rows - 1u));
    threadgroup const B *b_lane = tile + at.x * gemm_lda + at.y;
    typename packets::Block<W>::state w_run;
    typename packets::Block<U>::state u_run;
    typename W::packet a, a_next;
    typename U::packet b, b_next;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c0 = 0; c0 < k; c0 += chunk) {
        const uint packets = (min(chunk, k - c0) + 31u) / 32u;
        a = gemv_batch_load(w, w_at, c0 / 32u, w_run);
        b = gemv_batch_load(u, u_at, c0 / 32u, u_run);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint item = sg * 32u + lane; item < gemm_row_rows * 4u * packets; item += threads) {
            const uint m = item / (4u * packets), column = c0 + 8u * (item % (4u * packets));
            *reinterpret_cast<threadgroup uint4 *>(staged + m * pitch + (column - c0)) =
                m < m_rows && column < k ? in.words8(m, column) : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint local = 0; local < packets; ++local) {
            if (local + 1u < packets) {
                a_next = gemv_batch_load(w, w_at, c0 / 32u + local + 1u, w_run);
                b_next = gemv_batch_load(u, u_at, c0 / 32u + local + 1u, u_run);
            }
            gemm_store_step<W>(a, step_of, tile + row * gemm_lda);
            gemm_store_step<U>(b, step_of, tile + (8u + row) * gemm_lda);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            PROJECTION_UNROLL
            for (uint step = 0; step < 4u; ++step) {
                simdgroup_matrix<E, 8, 8> x;
                reinterpret_cast<thread vec<E, 2> &>(x.thread_elements()) = *reinterpret_cast<threadgroup const vec<E, 2> *>(
                    staged + at.y * pitch + 32u * local + 8u * step + at.x);
                simdgroup_multiply_accumulate(acc0, x, gemm_b_fragment(b_lane + 8u * step), acc0);
                simdgroup_multiply_accumulate(acc1, x, gemm_b_fragment(b_lane + 8u * gemm_lda + 8u * step), acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            a = a_next;
            b = b_next;
        }
    }
    const float2 r0 = reinterpret_cast<thread float2 &>(acc0.thread_elements());
    const float2 r1 = reinterpret_cast<thread float2 &>(acc1.thread_elements());
    const uint n0 = map.at(0u, at.x) - first, n1 = map.at(0u, at.x + 1u) - first;
    if (PAIRED) {
        emit(at.y, n0, r0.x, r1.x);
        emit(at.y, n1, r0.y, r1.y);
    } else {
        emit(at.y, n0, r0.x, 0.0f);
        emit(at.y, n1, r0.y, 0.0f);
        emit(at.y, map.at(1u, at.x) - first, r1.x, 0.0f);
        emit(at.y, map.at(1u, at.x + 1u) - first, r1.y, 0.0f);
    }
}

// The one-row form of `gemm` and `gemm_paired` (tile tm = 0) over rows
// below `m_rows` <= gemm_row_rows.
template <typename W, uint TM, uint TN, typename In, typename Out>
inline void gemm_row(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows,
    uint rows, uint k, uint tn, threadgroup uchar *shared, uint sg, uint lane) {
    uint first = tn * TN;
    gemm_row_run<W, W, false, TM, TN>(in, w, w, first, rows, m_rows, k, shared, sg, lane,
        gemm_store<Out>{out, 0, m_rows, first, rows});
}

template <typename G, typename U, uint TM, uint TN, typename In, typename Out>
inline void gemm_row_paired(thread const In &in, thread const Out &out, thread const Weights<G> &gate,
    thread const Weights<U> &up, uint m_rows, uint rows, uint k, uint tn, threadgroup uchar *shared, uint sg,
    uint lane) {
    uint first = tn * (TN / 2u);
    gemm_row_run<G, U, true, TM, TN>(in, gate, up, first, rows, m_rows, k, shared, sg, lane,
        gemm_store_pair<Out>{out, 0, m_rows, first, rows});
}
#endif

// ---------------------------------------------------------------------------
// Matrix GEMV: M <= 16 activation rows with the weights as the left fragment
// of the matrix unit, read as the PACK form reads them (`packing.h`): a lane
// at fragment coordinate (x, y) holds weight row y and matrix columns x,
// x + 1, one word of its row per 32-column block; step s of a block
// multiplies the block's columns 8 (c / 2) + s + 4 (c % 2) for c = 0 .. 7.
// The activations are the right fragment (row c, columns the eight
// activation rows of a fragment), loaded as stored: a lane's four steps of a
// block are four consecutive values of each of its two rows.
//
// The weights stay in the unit as integers: a lane's left element of a step
// is its code times its row's local scale code of the block, an integer
// below 2048 entered as the F16 with those bits (the value 2^-24 times it,
// exactly), so one accumulator runs over the 32 steps of a 256-column block
// and folds once with the block's scale factor. The min term of the eight
// 32-column blocks is one more product, of the rows' minimum codes (row y,
// blocks x, x + 1) with the activation rows' sums over each block (block y,
// columns the activation rows), folded with the signed minimum factor.
//
// PARTS simdgroups share a fragment's eight weight rows, a contiguous range
// of 256-column blocks each (a simdgroup alone leaves the device short of
// threads); their sums meet in threadgroup memory, so PARTS is arithmetic.
// A row's result depends only on its own activations: every row of an M-row
// call is bit-identical to the same row computed alone in this form.
// `shared` holds PARTS-independent 16 bytes per thread and activation
// fragment.

// A lane's pairs of chunk codes (`packets::lane`) less their zero as exact
// halves, the operands of the matrix GEMV (`pair(p)`: codes p and p + 4).
// Codes of bytes (`byte_words()`) are taken when they load, a word at a
// time, four codes by two half subtractions (`packets::byte_operands`); others
// a pair at each step (`operand`, in place where the lane reader can), the
// same arithmetic over fewer registers. An integer conversion costs several
// times a half subtraction, and the matrix GEMV at M = 8 is bound by its
// lanes' arithmetic.
template <typename L, bool BYTES = L::byte_words()>
struct lane_operands {
    typename L::words codes;
    static lane_operands of(thread const typename L::words &codes) { return lane_operands{codes}; }
    half2 pair(uint p) const { return L::operand(codes, p); }
};
template <typename L>
struct lane_operands<L, true> {
    half2 pairs[4];
    static lane_operands of(thread const typename L::words &codes) {
        lane_operands operands;
        packets::byte_operands<L>(codes, operands.pairs);
        return operands;
    }
    half2 pair(uint p) const { return pairs[p]; }
};

// Whether an operand's rows are read with whole-word loads. The matrix GEMV
// bodies take the answer as a template argument (UNIT): the test is made
// once per call, where a body that makes it at every load of its block loop
// runs twice as long on the M1 (2565 against 329 instructions a block).
template <typename In>
inline bool matrix_unit(thread const In &in) {
    return in.stride1 == 1 && (in.stride0 & 7u) == 0;
}

// Activation row m's values of columns k .. k + 7 as (0, 1, 2, 3) and
// (4, 5, 6, 7).
template <bool UNIT, typename In>
inline void matrix_values(thread const In &in, uint m, uint k, thread float4 &first, thread float4 &second) {
    typedef typename In::activation A;
    uint4 words;
    if constexpr (UNIT)
        words = *reinterpret_cast<device const uint4 *>(
            reinterpret_cast<device const typename A::storage *>(in.x) + ulong(in.rows.at(m)) * in.stride0 + k);
    else
        words = in.words8(m, k);
    float4 even, odd;
    A::split8(words, even, odd);
    first = float4(even.x, odd.x, even.y, odd.y);
    second = float4(even.z, odd.z, even.w, odd.w);
}

// Activation row m's sum over 32-column block g.
template <bool UNIT, typename In>
inline float matrix_block_sum(thread const In &in, uint m, uint g) {
    float4 sum = float4(0.0f);
    PROJECTION_UNROLL
    for (uint q = 0; q < 4; ++q) {
        float4 first, second;
        matrix_values<UNIT>(in, m, 32u * g + 8u * q, first, second);
        sum += first + second;
    }
    return (sum.x + sum.y) + (sum.z + sum.w);
}
// The same with the strides tested at every load.
template <typename In>
inline float matrix_block_sum(thread const In &in, uint m, uint g) {
    return matrix_block_sum<false>(in, m, g);
}

// The same sums of two activation rows, eight columns of each at a time: a
// lane that sums inside its block loop holds one load of each row, not the
// block's (on the M1 a kernel's registers per thread bound the threads in
// flight).
template <bool UNIT, typename In>
inline float2 matrix_block_sums(thread const In &in, uint m0, uint m1, uint g) {
    float4 sum0 = float4(0.0f), sum1 = float4(0.0f);
    _Pragma("clang loop unroll(disable)")
    for (uint q = 0; q < 4; ++q) {
        float4 first, second;
        matrix_values<UNIT>(in, m0, 32u * g + 8u * q, first, second);
        sum0 += first + second;
        matrix_values<UNIT>(in, m1, 32u * g + 8u * q, first, second);
        sum1 += first + second;
    }
    return float2((sum0.x + sum0.y) + (sum0.z + sum0.w), (sum1.x + sum1.y) + (sum1.z + sum1.w));
}

// Threadgroup memory of a matrix GEMV that stages the block sums: the
// exchange (16 bytes per thread and activation fragment) and 4 bytes per
// activation row and block. A launch declares
//   shared_bytes (min((SIMDGROUPS * 256 + ceil_div(K, 32) * 32) * ceil_div(M, 8), 28672))
// at least; past `gemv_matrix_staged_bytes` the lanes sum their own.
constant constexpr uint gemv_matrix_staged_bytes = 28672;
inline uint gemv_matrix_shared_bytes(uint k, uint fragments, uint simdgroups) {
    return (simdgroups * 256u + (k / 32u) * 32u) * fragments;
}

// Value s of four stored activation values held in two words.
template <typename A>
inline float matrix_value(uint2 stored, uint s) {
    return A::load(as_type<typename A::storage>(ushort(stored[s >> 1] >> (16u * (s & 1u)))));
}
template <typename A>
inline typename A::native matrix_native(uint2 stored, uint s) {
    return as_type<typename A::native>(ushort(stored[s >> 1] >> (16u * (s & 1u))));
}

// The four stored activation values from column `block + column` of the row
// at `row` (`block` a multiple of 32, `column` a multiple of 4 below 32, the
// same at every load of a lane): one 8-byte load on unit strides (loading the
// column group's sixteen bytes and choosing a half costs a sixth of the
// kernel), indexed from the lane's place in the row, so no load needs a
// 64-bit sum of its own.
template <bool UNIT, typename In>
inline uint2 matrix_stored(thread const In &in, device const typename In::activation::storage *row, uint block,
    uint column) {
    if constexpr (UNIT)
        return reinterpret_cast<device const uint2 *>(row + column)[block / 4u];
    const uint4 eight = words8_storage<typename In::activation>(row, in.stride1, block + (column & ~7u), in.columns,
        false);
    return (column & 4u) ? eight.zw : eight.xy;
}

// The exchange of a matrix GEMV's PARTS simdgroups of one weight fragment:
// part 0 returns with the sum of all parts, the others with false.
template <uint NB, uint PARTS>
inline bool matrix_exchange(thread float2 (&y)[NB], threadgroup float2 *parts, uint part, uint sg, uint lane) {
    if constexpr (PARTS > 1) {
        // A threadgroup may run several of these in turn: the previous
        // one's reads of the threadgroup memory finish before this one
        // writes it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f)
            parts[(sg * 32u + lane) * NB + f] = y[f];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part != 0u)
            return false;
        for (uint p = 1; p < PARTS; ++p) {
            PROJECTION_UNROLL
            for (uint f = 0; f < NB; ++f)
                y[f] += parts[((sg + p) * 32u + lane) * NB + f];
        }
    }
    return true;
}

// The 32-column groups of a 256-column block that a lane multiplies with no
// loop between them, so that it holds their loads together: all eight for
// one activation fragment, four for two. On the M1 the registers a kernel
// holds per thread bound its threads in flight, and a kernel's count is its
// widest body's: with the eight groups of two fragments held (116 registers
// against 83), the one-fragment body of the same kernel is a quarter slower.
template <uint NB>
constexpr uint matrix_run() {
    return 8u / NB;
}

// The matrix GEMV over a block's runs (`packets::matrix_runs`): a lane's two matrix
// columns of a step lie in one run of its row, so its left elements are
// (code - zero) times the run's local scale code as integers, F16 where the
// runtime admits them exact in it (`matrix_runs::halves`) and F32 otherwise,
// the differences exact halves (`lane_operands`); the
// accumulator runs over a 256-column block and folds once with the block's
// factor. No min term and nothing staged. UNIT is `matrix_unit` of the
// operand.
template <typename W, typename U, bool PAIRED, uint NB, uint PARTS, bool UNIT, typename In, typename Out>
inline void gemv_matrix_runs_body(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, thread const Weights<U> &u, uint m_rows, uint rows, uint k, uint group,
    threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
    typedef packets::matrix_runs<W> runs;
    typedef typename runs::lanes lanes;
    typedef packets::matrix_runs<U> up_runs;
    typedef typename up_runs::lanes up_lanes;
    typedef typename In::activation A;
    constexpr bool halves = runs::halves();
    constexpr bool up_halves = up_runs::halves();
    typedef metal::conditional_t<halves, half2, float2> operand;
    typedef metal::conditional_t<up_halves, half2, float2> up_operand;
    constexpr uint RUN = matrix_run<NB>();
    threadgroup float2 *parts = reinterpret_cast<threadgroup float2 *>(shared);
    const ushort2 at = fragment_coordinate(lane);
    const uint index = group * simdgroups + sg, piece = index / PARTS, part = index % PARTS;
    const uint n = piece * 8u + at.y;
    const uint chunk = at.x / 2u;
    const typename Weights<W>::located row = w.locate(min(n, rows - 1u));
    const typename lanes::place codes = lanes::at(w.matrix, row, chunk);
    const uint run_of = runs::group_of(chunk);
    typename Weights<U>::located up_row;
    typename up_lanes::place up_codes;
    uint up_run_of = 0u;
    if constexpr (PAIRED) {
        up_row = u.locate(min(n, rows - 1u));
        up_codes = up_lanes::at(u.matrix, up_row, chunk);
        up_run_of = up_runs::group_of(chunk);
    }
    const uint blocks = k / 256u;
    device const typename A::storage *stored_rows[NB][2];
    float2 y[NB], y_up[PAIRED ? NB : 1];
    simdgroup_float8x8 acc[NB], acc_up[PAIRED ? NB : 1];
    PROJECTION_UNROLL
    for (uint f = 0; f < NB; ++f) {
        y[f] = float2(0.0f);
        if constexpr (PAIRED)
            y_up[f] = float2(0.0f);
        PROJECTION_UNROLL
        for (uint j = 0; j < 2; ++j)
            stored_rows[f][j] = reinterpret_cast<device const typename A::storage *>(in.x)
                + ulong(in.rows.at(min(8u * f + at.x + j, m_rows - 1u))) * in.stride0;
    }
    for (uint block = part * blocks / PARTS; block < (part + 1u) * blocks / PARTS; ++block) {
        // The row's local scale codes of the block (the lane's run of packet
        // b is its chunk's group) and its factor.
        const typename runs::fields scales = runs::block_fields(row, block);
        const float d = runs::block_factor(row, block);
        typename up_runs::fields up_scales;
        float d_up = 0.0f;
        if constexpr (PAIRED) {
            up_scales = up_runs::block_fields(up_row, block);
            d_up = up_runs::block_factor(up_row, block);
        }
        _Pragma("clang loop unroll(disable)")
        for (uint run = 0; run < 8; run += RUN) {
            PROJECTION_UNROLL
            for (uint i = 0; i < RUN; ++i) {
                const uint b = run + i;
                const uint g = block * 8u + b;
                half2 pairs[4];
                uint carried = 0u;
                runs::load_operands(w.matrix, codes, g, pairs, carried);
                const float scale = runs::carries ? runs::carried_scale(carried, chunk)
                                                  : runs::run_scale(scales, b, run_of);
                half2 up_pairs[4];
                float up_scale = 0.0f;
                if constexpr (PAIRED) {
                    uint up_carried = 0u;
                    up_runs::load_operands(u.matrix, up_codes, g, up_pairs, up_carried);
                    up_scale = up_runs::carries ? up_runs::carried_scale(up_carried, chunk)
                                                : up_runs::run_scale(up_scales, b, up_run_of);
                }
                uint2 stored[NB][2];
                PROJECTION_UNROLL
                for (uint f = 0; f < NB; ++f) {
                    PROJECTION_UNROLL
                    for (uint j = 0; j < 2; ++j)
                        stored[f][j] = matrix_stored<UNIT>(in, stored_rows[f][j], 32u * g,
                            8u * (at.y / 2u) + 4u * (at.y & 1u));
                }
                PROJECTION_UNROLL
                for (uint s = 0; s < 4; ++s) {
                    metal::conditional_t<halves, simdgroup_half8x8, simdgroup_float8x8> left;
                    reinterpret_cast<thread operand &>(left.thread_elements()) = operand(pairs[s]) * operand(scale);
                    metal::conditional_t<up_halves, simdgroup_half8x8, simdgroup_float8x8> up_left;
                    if constexpr (PAIRED)
                        reinterpret_cast<thread up_operand &>(up_left.thread_elements()) =
                            up_operand(up_pairs[s]) * up_operand(up_scale);
                    PROJECTION_UNROLL
                    for (uint f = 0; f < NB; ++f) {
                        if constexpr (halves && (!PAIRED || up_halves)) {
                            simdgroup_matrix<typename A::native, 8, 8> right;
                            reinterpret_cast<thread vec<typename A::native, 2> &>(right.thread_elements()) =
                                vec<typename A::native, 2>(matrix_native<A>(stored[f][0], s),
                                    matrix_native<A>(stored[f][1], s));
                            if (b == 0 && s == 0)
                                simdgroup_multiply(acc[f], left, right);
                            else
                                simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                            if constexpr (PAIRED) {
                                if (b == 0 && s == 0)
                                    simdgroup_multiply(acc_up[f], up_left, right);
                                else
                                    simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                            }
                        } else {
                            simdgroup_float8x8 right;
                            reinterpret_cast<thread float2 &>(right.thread_elements()) = float2(
                                matrix_value<A>(stored[f][0], s), matrix_value<A>(stored[f][1], s));
                            if (b == 0 && s == 0)
                                simdgroup_multiply(acc[f], left, right);
                            else
                                simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                            if constexpr (PAIRED) {
                                if (b == 0 && s == 0)
                                    simdgroup_multiply(acc_up[f], up_left, right);
                                else
                                    simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                            }
                        }
                    }
                }
            }
        }
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f) {
            y[f] = metal::fma(float2(d), reinterpret_cast<thread float2 &>(acc[f].thread_elements()), y[f]);
            if constexpr (PAIRED)
                y_up[f] = metal::fma(float2(d_up), reinterpret_cast<thread float2 &>(acc_up[f].thread_elements()), y_up[f]);
        }
    }
    const uint tail = (k / 32u) & 7u;
    if (tail != 0u && part == PARTS - 1u) {
        const uint block = blocks;
        const typename runs::fields scales = runs::block_fields(row, block);
        const float d = runs::block_factor(row, block);
        typename up_runs::fields up_scales;
        float d_up = 0.0f;
        if constexpr (PAIRED) {
            up_scales = up_runs::block_fields(up_row, block);
            d_up = up_runs::block_factor(up_row, block);
        }
        _Pragma("clang loop unroll(disable)")
        for (uint b = 0; b < tail; ++b) {
            const uint g = block * 8u + b;
            half2 pairs[4];
            uint carried = 0u;
            runs::load_operands(w.matrix, codes, g, pairs, carried);
            const float scale = runs::carries ? runs::carried_scale(carried, chunk)
                                              : runs::run_scale(scales, b, run_of);
            half2 up_pairs[4];
            float up_scale = 0.0f;
            if constexpr (PAIRED) {
                uint up_carried = 0u;
                up_runs::load_operands(u.matrix, up_codes, g, up_pairs, up_carried);
                up_scale = up_runs::carries ? up_runs::carried_scale(up_carried, chunk)
                                            : up_runs::run_scale(up_scales, b, up_run_of);
            }
            uint2 stored[NB][2];
            PROJECTION_UNROLL
            for (uint f = 0; f < NB; ++f) {
                PROJECTION_UNROLL
                for (uint j = 0; j < 2; ++j)
                    stored[f][j] = matrix_stored<UNIT>(in, stored_rows[f][j], 32u * g,
                        8u * (at.y / 2u) + 4u * (at.y & 1u));
            }
            PROJECTION_UNROLL
            for (uint s = 0; s < 4; ++s) {
                metal::conditional_t<halves, simdgroup_half8x8, simdgroup_float8x8> left;
                reinterpret_cast<thread operand &>(left.thread_elements()) = operand(pairs[s]) * operand(scale);
                metal::conditional_t<up_halves, simdgroup_half8x8, simdgroup_float8x8> up_left;
                if constexpr (PAIRED)
                    reinterpret_cast<thread up_operand &>(up_left.thread_elements()) =
                        up_operand(up_pairs[s]) * up_operand(up_scale);
                PROJECTION_UNROLL
                for (uint f = 0; f < NB; ++f) {
                    if constexpr (halves && (!PAIRED || up_halves)) {
                        simdgroup_matrix<typename A::native, 8, 8> right;
                        reinterpret_cast<thread vec<typename A::native, 2> &>(right.thread_elements()) =
                            vec<typename A::native, 2>(matrix_native<A>(stored[f][0], s),
                                matrix_native<A>(stored[f][1], s));
                        if (b == 0 && s == 0)
                            simdgroup_multiply(acc[f], left, right);
                        else
                            simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                        if constexpr (PAIRED) {
                            if (b == 0 && s == 0)
                                simdgroup_multiply(acc_up[f], up_left, right);
                            else
                                simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                        }
                    } else {
                        simdgroup_float8x8 right;
                        reinterpret_cast<thread float2 &>(right.thread_elements()) = float2(
                            matrix_value<A>(stored[f][0], s), matrix_value<A>(stored[f][1], s));
                        if (b == 0 && s == 0)
                            simdgroup_multiply(acc[f], left, right);
                        else
                            simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                        if constexpr (PAIRED) {
                            if (b == 0 && s == 0)
                                simdgroup_multiply(acc_up[f], up_left, right);
                            else
                                simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                        }
                    }
                }
            }
        }
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f) {
            y[f] = metal::fma(float2(d), reinterpret_cast<thread float2 &>(acc[f].thread_elements()), y[f]);
            if constexpr (PAIRED)
                y_up[f] = metal::fma(float2(d_up), reinterpret_cast<thread float2 &>(acc_up[f].thread_elements()), y_up[f]);
        }
    }
    if constexpr (PAIRED) {
        const bool owner = matrix_exchange<NB, PARTS>(y, parts, part, sg, lane);
        matrix_exchange<NB, PARTS>(y_up, parts, part, sg, lane);
        if (!owner || n >= rows)
            return;
    } else if (!matrix_exchange<NB, PARTS>(y, parts, part, sg, lane) || n >= rows) {
        return;
    }
    with_static_round(out, [&](auto resolved) {
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f) {
            if (8u * f + at.x < m_rows)
                emit<PAIRED>::run(resolved, 8u * f + at.x, n, y[f].x, PAIRED ? y_up[f].x : 0.0f);
            if (8u * f + at.x + 1u < m_rows)
                emit<PAIRED>::run(resolved, 8u * f + at.x + 1u, n, y[f].y, PAIRED ? y_up[f].y : 0.0f);
        }
    });
}

// The biases of blocks b, b + 1 of a biased 32-column weight's row whose
// coefficients are at `supers` (`packets::matrix_symmetric::supers`), 0
// outside blocks [first, end).
template <typename W>
inline float2 matrix_block_biases(packets::weight_bytes supers, uint b, uint first, uint end) {
    float2 biases = float2(0.0f);
    PROJECTION_UNROLL for (uint i = 0; i < 2; ++i) {
        if (b + i >= first && b + i < end)
            biases[i] = packets::matrix_symmetric<W>::block_bias(supers, b + i);
    }
    return biases;
}

// Stages the activation rows' block sums once per threadgroup behind the
// exchange of a matrix GEMV of NB fragments (block_sums[(8 NB) g + m],
// `matrix_block_sum`), which the products folding a min term or a bias read.
template <uint NB, bool UNIT, typename In>
inline threadgroup float *matrix_stage_block_sums(thread const In &in, uint m_rows, uint k,
    threadgroup uchar *shared, uint simdgroups, uint sg, uint lane, bool stage) {
    threadgroup float *block_sums =
        reinterpret_cast<threadgroup float *>(reinterpret_cast<threadgroup float2 *>(shared) + simdgroups * 32u * NB);
    if (stage) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint item = sg * 32u + lane; item < 8u * NB * (k / 32u); item += simdgroups * 32u) {
            const uint row_m = item % (8u * NB);
            block_sums[item] = row_m < m_rows ? matrix_block_sum<UNIT>(in, row_m, item / (8u * NB)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return block_sums;
}

// The 32-column matrix GEMV (`packets::matrix_symmetric`): decode each code once
// into an exact integer matrix operand (`lane_operands`), share it across
// the activation rows, then fold the block scale into the F32 sums, and a
// biased block's bias times the activation rows' block sums (staged where
// STAGED, already by the gate's product where PREPARED, else the lane's
// own). No rounded weight operand or token packing.
template <bool PAIRED, uint NB, uint PARTS, bool UNIT, bool STAGED, bool PREPARED, typename W, typename U,
    typename In, typename Out>
inline void gemv_matrix_symmetric_body(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, thread const Weights<U> &u,
    uint m_rows, uint rows, uint k, uint group, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane) {
    typedef packets::matrix_symmetric<W> symmetric;
    typedef packets::matrix_symmetric<U> up_symmetric;
    constexpr bool BIASED = symmetric::biased || (PAIRED && up_symmetric::biased);
    typedef typename In::activation A;
    threadgroup float2 *parts = reinterpret_cast<threadgroup float2 *>(shared);
    const ushort2 at = fragment_coordinate(lane);
    const uint index = group * simdgroups + sg, piece = index / PARTS, part = index % PARTS;
    const uint n = piece * 8u + at.y;
    typedef typename symmetric::lanes lanes;
    typedef typename up_symmetric::lanes up_lanes;
    const auto row = w.locate(min(n, rows - 1u));
    const typename lanes::place codes = lanes::at(w.matrix, row, at.x / 2u);
    const auto up_row = u.locate(min(n, rows - 1u));
    const typename up_lanes::place up_codes = up_lanes::at(u.matrix, up_row, at.x / 2u);
    packets::weight_bytes supers = symmetric::supers(row);
    packets::weight_bytes up_supers = up_symmetric::supers(up_row);
    const uint blocks = k / 32u;
    device const typename A::storage *stored_rows[NB][2];
    float2 y[NB], y_up[NB];
    PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
        y[f] = float2(0.0f);
        if constexpr (PAIRED) y_up[f] = float2(0.0f);
        PROJECTION_UNROLL for (uint j = 0; j < 2; ++j)
            stored_rows[f][j] = reinterpret_cast<device const typename A::storage *>(in.x)
                + ulong(in.rows.at(min(8u * f + at.x + j, m_rows - 1u))) * in.stride0;
    }
    threadgroup float *block_sums = nullptr;
    if constexpr (BIASED && STAGED)
        block_sums = matrix_stage_block_sums<NB, UNIT>(in, m_rows, k, shared, simdgroups, sg, lane, !PREPARED);
    for (uint g = part * blocks / PARTS; g < (part + 1u) * blocks / PARTS; ++g) {
        const typename lanes::words word = lanes::template load<true>(w.matrix, codes, g);
        const lane_operands<lanes> pairs = lane_operands<lanes>::of(word);
        lane_operands<up_lanes> up_pairs;
        const float d = symmetric::block_scale(supers, g);
        typename up_lanes::words up_word;
        float up_d;
        if constexpr (PAIRED) {
            up_word = up_lanes::template load<true>(u.matrix, up_codes, g);
            up_pairs = lane_operands<up_lanes>::of(up_word);
            up_d = up_symmetric::block_scale(up_supers, g);
        }
        uint2 stored[NB][2];
        simdgroup_float8x8 acc[NB], acc_up[NB];
        PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
            PROJECTION_UNROLL for (uint j = 0; j < 2; ++j)
                stored[f][j] = matrix_stored<UNIT>(in, stored_rows[f][j], 32u * g,
                    8u * (at.y / 2u) + 4u * (at.y & 1u));
        }
        PROJECTION_UNROLL for (uint s = 0; s < 4; ++s) {
            simdgroup_half8x8 left, up_left;
            reinterpret_cast<thread half2 &>(left.thread_elements()) = pairs.pair(s);
            if constexpr (PAIRED) {
                reinterpret_cast<thread half2 &>(up_left.thread_elements()) = up_pairs.pair(s);
            }
            PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
                simdgroup_float8x8 right;
                reinterpret_cast<thread float2 &>(right.thread_elements()) = float2(
                    matrix_value<A>(stored[f][0], s), matrix_value<A>(stored[f][1], s));
                if (s == 0) simdgroup_multiply(acc[f], left, right);
                else simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                if constexpr (PAIRED) {
                    if (s == 0) simdgroup_multiply(acc_up[f], up_left, right);
                    else simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                }
            }
        }
        PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
            y[f] = metal::fma(float2(d), reinterpret_cast<thread float2 &>(acc[f].thread_elements()), y[f]);
            if constexpr (PAIRED)
                y_up[f] = metal::fma(float2(up_d), reinterpret_cast<thread float2 &>(acc_up[f].thread_elements()), y_up[f]);
        }
    }
    if constexpr (BIASED) {
        // The biases times the activation rows' block sums, eight blocks a
        // product: the left operand is the lane's row's biases of blocks
        // c + x, c + x + 1, the right one the block sums of block c + y of
        // the lane's two activation rows; blocks outside the part's are 0.
        const uint first = part * blocks / PARTS, end = (part + 1u) * blocks / PARTS;
        for (uint c = first & ~7u; c < end; c += 8u) {
            simdgroup_float8x8 left, up_left;
            if constexpr (symmetric::biased)
                reinterpret_cast<thread float2 &>(left.thread_elements()) =
                    matrix_block_biases<W>(supers, c + at.x, first, end);
            if constexpr (PAIRED && up_symmetric::biased)
                reinterpret_cast<thread float2 &>(up_left.thread_elements()) =
                    matrix_block_biases<U>(up_supers, c + at.x, first, end);
            const uint b = c + at.y;
            PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
                float2 sums = float2(0.0f);
                if (b >= first && b < end) {
                    if constexpr (STAGED)
                        sums = *reinterpret_cast<threadgroup const float2 *>(block_sums + b * 8u * NB + 8u * f + at.x);
                    else
                        sums = matrix_block_sums<UNIT>(in, min(8u * f + at.x, m_rows - 1u),
                            min(8u * f + at.x + 1u, m_rows - 1u), b);
                }
                simdgroup_float8x8 right, product;
                reinterpret_cast<thread float2 &>(right.thread_elements()) = sums;
                if constexpr (symmetric::biased) {
                    simdgroup_multiply(product, left, right);
                    y[f] += reinterpret_cast<thread float2 &>(product.thread_elements());
                }
                if constexpr (PAIRED && up_symmetric::biased) {
                    simdgroup_multiply(product, up_left, right);
                    y_up[f] += reinterpret_cast<thread float2 &>(product.thread_elements());
                }
            }
        }
    }
    if constexpr (PAIRED) {
        const bool owner = matrix_exchange<NB, PARTS>(y, parts, part, sg, lane);
        matrix_exchange<NB, PARTS>(y_up, parts, part, sg, lane);
        if (!owner) return;
    } else if (!matrix_exchange<NB, PARTS>(y, parts, part, sg, lane)) return;
    if (n >= rows) return;
    with_static_round(out, [&](auto resolved) {
        PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
            if (8u * f + at.x < m_rows)
                emit<PAIRED>::run(resolved, 8u * f + at.x, n, y[f].x, PAIRED ? y_up[f].x : 0.0f);
            if (8u * f + at.x + 1u < m_rows)
                emit<PAIRED>::run(resolved, 8u * f + at.x + 1u, n, y[f].y, PAIRED ? y_up[f].y : 0.0f);
        }
    });
}

// NB activation fragments (8 rows each) against the eight weight rows of
// fragment `(group * simdgroups + sg) / PARTS`. UNIT is `matrix_unit` of the
// operand and STAGED whether the block sums fit the threadgroup memory
// (`gemv_matrix_shared_bytes`): both are the same at every block of a call,
// and a block loop that tests them compiles both sides of each test around
// every load.
template <typename W, typename U, bool PAIRED, uint NB, uint PARTS, bool UNIT, bool STAGED, bool PREPARED, typename In, typename Out>
inline void gemv_matrix_products(thread const In &in, thread const Out &out, thread const Weights<W> &w, thread const Weights<U> &u, uint m_rows,
    uint rows, uint k, uint group, threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
    typedef packets::matrix_codes<W> coded;
    typedef packets::matrix_codes<U> coded_up;
    typedef typename In::activation A;
    constexpr uint RUN = matrix_run<NB>();
    threadgroup float2 *parts = reinterpret_cast<threadgroup float2 *>(shared);
    const ushort2 at = fragment_coordinate(lane);
    const uint index = group * simdgroups + sg, piece = index / PARTS, part = index % PARTS;
    const uint n = piece * 8u + at.y;
    const typename Weights<W>::located row = w.locate(min(n, rows - 1u));
    const typename coded::place codes = coded::at(w.matrix, row, at.x);
    typename Weights<U>::located up_row;
    typename coded_up::place up_codes;
    if constexpr (PAIRED) {
        up_row = u.locate(min(n, rows - 1u));
        up_codes = coded_up::at(u.matrix, up_row, at.x);
    }
    const uint blocks = k / 256u;
    // The lane's two activation rows of each fragment (a row at or past
    // m_rows repeats the last: its results are not stored).
    uint m[NB][2];
    PROJECTION_UNROLL
    for (uint f = 0; f < NB; ++f) {
        m[f][0] = min(8u * f + at.x, m_rows - 1u);
        m[f][1] = min(8u * f + at.x + 1u, m_rows - 1u);
    }
    // Their stored rows, resolved once (`Plain`'s `words8` per load repeats
    // the row's 64-bit address arithmetic at every block).
    device const typename A::storage *stored_rows[NB][2];
    PROJECTION_UNROLL
    for (uint f = 0; f < NB; ++f) {
        PROJECTION_UNROLL
        for (uint j = 0; j < 2; ++j)
            stored_rows[f][j] = reinterpret_cast<device const typename A::storage *>(in.x)
                + ulong(in.rows.at(m[f][j])) * in.stride0;
    }
    float2 y[NB], y_up[NB];
    simdgroup_float8x8 acc[NB], mins[NB], acc_up[NB], mins_up[NB];
    PROJECTION_UNROLL
    for (uint f = 0; f < NB; ++f) {
        y[f] = float2(0.0f);
        if constexpr (PAIRED)
            y_up[f] = float2(0.0f);
    }
    // The activation rows' block sums, staged where they fit; a lane sums
    // its own otherwise. Either way a sum is `matrix_block_sum`.
    threadgroup float *block_sums = matrix_stage_block_sums<NB, UNIT>(in, m_rows, k, shared, simdgroups, sg, lane,
        STAGED && !PREPARED);
    for (uint block = part * blocks / PARTS; block < (part + 1u) * blocks / PARTS; ++block) {
        // The block's local codes and factors (scale, minimum).
        const typename coded::fields fields = coded::block_fields(row, block);
        const float2 factors = coded::block_factors(row, block);
        typename coded_up::fields up_fields;
        float2 up_factors;
        if constexpr (PAIRED) {
            up_fields = coded_up::block_fields(up_row, block);
            up_factors = coded_up::block_factors(up_row, block);
        }
        _Pragma("clang loop unroll(disable)")
        for (uint run = 0; run < 8; run += RUN) {
            PROJECTION_UNROLL
            for (uint i = 0; i < RUN; ++i) {
                const uint b = run + i;
                const uint g = block * 8u + b;
                const uint scale = coded::scale_code(fields, b);
                const typename coded::words words = coded::load(w.matrix, codes, g);
                uint up_scale;
                typename coded_up::words up_words;
                if constexpr (PAIRED) {
                    up_scale = coded_up::scale_code(up_fields, b);
                    up_words = coded_up::load(u.matrix, up_codes, g);
                }
                // The lane's four values of each of its activation rows, as
                // stored: two words of the eight from its column group.
                uint2 stored[NB][2];
                PROJECTION_UNROLL
                for (uint f = 0; f < NB; ++f) {
                    PROJECTION_UNROLL
                    for (uint j = 0; j < 2; ++j) {
                        stored[f][j] = matrix_stored<UNIT>(in, stored_rows[f][j], 32u * g,
                            8u * (at.y / 2u) + 4u * (at.y & 1u));
                    }
                }
                PROJECTION_UNROLL
                for (uint s = 0; s < 4; ++s) {
                    simdgroup_half8x8 left;
                    reinterpret_cast<thread half2 &>(left.thread_elements()) =
                        as_type<half2>(coded::pair(words, s) * scale);
                    simdgroup_half8x8 up_left;
                    if constexpr (PAIRED)
                        reinterpret_cast<thread half2 &>(up_left.thread_elements()) =
                            as_type<half2>(coded_up::pair(up_words, s) * up_scale);
                    PROJECTION_UNROLL
                    for (uint f = 0; f < NB; ++f) {
                        simdgroup_matrix<typename A::native, 8, 8> right;
                        reinterpret_cast<thread vec<typename A::native, 2> &>(right.thread_elements()) =
                            vec<typename A::native, 2>(matrix_native<A>(stored[f][0], s),
                                matrix_native<A>(stored[f][1], s));
                        if (b == 0 && s == 0)
                            simdgroup_multiply(acc[f], left, right);
                        else
                            simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                        if constexpr (PAIRED) {
                            if (b == 0 && s == 0)
                                simdgroup_multiply(acc_up[f], up_left, right);
                            else
                                simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                        }
                    }
                }
            }
        }
        simdgroup_half8x8 left;
        reinterpret_cast<thread half2 &>(left.thread_elements()) = as_type<half2>(
            coded::min_code(fields, at.x) | (coded::min_code(fields, at.x + 1u) << 16));
        simdgroup_half8x8 up_left;
        if constexpr (PAIRED)
            reinterpret_cast<thread half2 &>(up_left.thread_elements()) = as_type<half2>(
                coded_up::min_code(up_fields, at.x) | (coded_up::min_code(up_fields, at.x + 1u) << 16));
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f) {
            // The lane's two activation rows' sums over block 8 block + y.
            float2 sums;
            if constexpr (STAGED)
                sums = *reinterpret_cast<threadgroup const float2 *>(
                    block_sums + (block * 8u + at.y) * 8u * NB + 8u * f + at.x);
            else
                sums = matrix_block_sums<UNIT>(in, m[f][0], m[f][1], block * 8u + at.y);
            simdgroup_float8x8 right;
            reinterpret_cast<thread float2 &>(right.thread_elements()) = sums;
            simdgroup_multiply(mins[f], left, right);
            // The accumulators carry the 2^-24 of the F16 integers.
            y[f] = metal::fma(float2(factors.x * 0x1p24f), reinterpret_cast<thread float2 &>(acc[f].thread_elements()),
                metal::fma(float2(factors.y * 0x1p24f), reinterpret_cast<thread float2 &>(mins[f].thread_elements()),
                    y[f]));
            if constexpr (PAIRED) {
                simdgroup_multiply(mins_up[f], up_left, right);
                y_up[f] = metal::fma(float2(up_factors.x * 0x1p24f), reinterpret_cast<thread float2 &>(acc_up[f].thread_elements()),
                    metal::fma(float2(up_factors.y * 0x1p24f), reinterpret_cast<thread float2 &>(mins_up[f].thread_elements()), y_up[f]));
            }
        }
    }
    const uint tail = (k / 32u) & 7u;
    if (tail != 0u && part == PARTS - 1u) {
        const uint block = blocks;
        const typename coded::fields fields = coded::block_fields(row, block);
        const float2 factors = coded::block_factors(row, block);
        typename coded_up::fields up_fields;
        float2 up_factors;
        if constexpr (PAIRED) {
            up_fields = coded_up::block_fields(up_row, block);
            up_factors = coded_up::block_factors(up_row, block);
        }
        _Pragma("clang loop unroll(disable)")
        for (uint b = 0; b < tail; ++b) {
            const uint g = block * 8u + b;
            const uint scale = coded::scale_code(fields, b);
            const typename coded::words words = coded::load(w.matrix, codes, g);
            uint up_scale;
            typename coded_up::words up_words;
            if constexpr (PAIRED) {
                up_scale = coded_up::scale_code(up_fields, b);
                up_words = coded_up::load(u.matrix, up_codes, g);
            }
            uint2 stored[NB][2];
            PROJECTION_UNROLL
            for (uint f = 0; f < NB; ++f) {
                PROJECTION_UNROLL
                for (uint j = 0; j < 2; ++j) {
                    stored[f][j] = matrix_stored<UNIT>(in, stored_rows[f][j], 32u * g,
                        8u * (at.y / 2u) + 4u * (at.y & 1u));
                }
            }
            PROJECTION_UNROLL
            for (uint s = 0; s < 4; ++s) {
                simdgroup_half8x8 left;
                reinterpret_cast<thread half2 &>(left.thread_elements()) =
                    as_type<half2>(coded::pair(words, s) * scale);
                simdgroup_half8x8 up_left;
                if constexpr (PAIRED)
                    reinterpret_cast<thread half2 &>(up_left.thread_elements()) =
                        as_type<half2>(coded_up::pair(up_words, s) * up_scale);
                PROJECTION_UNROLL
                for (uint f = 0; f < NB; ++f) {
                    simdgroup_matrix<typename A::native, 8, 8> right;
                    reinterpret_cast<thread vec<typename A::native, 2> &>(right.thread_elements()) =
                        vec<typename A::native, 2>(matrix_native<A>(stored[f][0], s),
                            matrix_native<A>(stored[f][1], s));
                    if (b == 0 && s == 0)
                        simdgroup_multiply(acc[f], left, right);
                    else
                        simdgroup_multiply_accumulate(acc[f], left, right, acc[f]);
                    if constexpr (PAIRED) {
                        if (b == 0 && s == 0)
                            simdgroup_multiply(acc_up[f], up_left, right);
                        else
                            simdgroup_multiply_accumulate(acc_up[f], up_left, right, acc_up[f]);
                    }
                }
            }
        }
        simdgroup_half8x8 left;
        const uint mc0 = at.x < tail ? coded::min_code(fields, at.x) : 0u;
        const uint mc1 = at.x + 1u < tail ? coded::min_code(fields, at.x + 1u) : 0u;
        reinterpret_cast<thread half2 &>(left.thread_elements()) = as_type<half2>(mc0 | (mc1 << 16));
        simdgroup_half8x8 up_left;
        if constexpr (PAIRED) {
            const uint umc0 = at.x < tail ? coded_up::min_code(up_fields, at.x) : 0u;
            const uint umc1 = at.x + 1u < tail ? coded_up::min_code(up_fields, at.x + 1u) : 0u;
            reinterpret_cast<thread half2 &>(up_left.thread_elements()) = as_type<half2>(umc0 | (umc1 << 16));
        }
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f) {
            float2 sums = float2(0.0f);
            if (at.y < tail) {
                if constexpr (STAGED)
                    sums = *reinterpret_cast<threadgroup const float2 *>(
                        block_sums + (block * 8u + at.y) * 8u * NB + 8u * f + at.x);
                else
                    sums = matrix_block_sums<UNIT>(in, m[f][0], m[f][1], block * 8u + at.y);
            }
            simdgroup_float8x8 right;
            reinterpret_cast<thread float2 &>(right.thread_elements()) = sums;
            simdgroup_multiply(mins[f], left, right);
            y[f] = metal::fma(float2(factors.x * 0x1p24f), reinterpret_cast<thread float2 &>(acc[f].thread_elements()),
                metal::fma(float2(factors.y * 0x1p24f), reinterpret_cast<thread float2 &>(mins[f].thread_elements()),
                    y[f]));
            if constexpr (PAIRED) {
                simdgroup_multiply(mins_up[f], up_left, right);
                y_up[f] = metal::fma(float2(up_factors.x * 0x1p24f), reinterpret_cast<thread float2 &>(acc_up[f].thread_elements()),
                    metal::fma(float2(up_factors.y * 0x1p24f), reinterpret_cast<thread float2 &>(mins_up[f].thread_elements()), y_up[f]));
            }
        }
    }
    if constexpr (PAIRED) {
        const bool owner = matrix_exchange<NB, PARTS>(y, parts, part, sg, lane);
        matrix_exchange<NB, PARTS>(y_up, parts, part, sg, lane);
        if (!owner)
            return;
    } else if constexpr (PARTS > 1) {
        // A threadgroup may run several of these in turn: the previous
        // one's reads of the threadgroup memory finish before this one
        // writes it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f)
            parts[(sg * 32u + lane) * NB + f] = y[f];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part != 0u)
            return;
        for (uint p = 1; p < PARTS; ++p) {
            PROJECTION_UNROLL
            for (uint f = 0; f < NB; ++f)
                y[f] += parts[((sg + p) * 32u + lane) * NB + f];
        }
    }
    if (n >= rows)
        return;
    with_static_round(out, [&](auto resolved) {
        PROJECTION_UNROLL
        for (uint f = 0; f < NB; ++f) {
            if (8u * f + at.x < m_rows)
                emit<PAIRED>::run(resolved, 8u * f + at.x, n, y[f].x, PAIRED ? y_up[f].x : 0.0f);
            if (8u * f + at.x + 1u < m_rows)
                emit<PAIRED>::run(resolved, 8u * f + at.x + 1u, n, y[f].y, PAIRED ? y_up[f].y : 0.0f);
        }
    });
}

template <typename W, uint NB, uint PARTS, bool UNIT, bool STAGED, bool PREPARED = false, typename In, typename Out>
inline void gemv_matrix_body(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows,
    uint rows, uint k, uint group, threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
    gemv_matrix_products<W, W, false, NB, PARTS, UNIT, STAGED, PREPARED>(in, out, w, w,
        m_rows, rows, k, group, shared, simdgroups, sg, lane);
}

// The matrix GEMV of weights W (`available`), by the product the runtime
// admits it to: the products folding a block's scale codes (`matrix_codes`),
// the runs of a block (`matrix_runs`) or the symmetric 32 columns
// (`matrix_symmetric`), each asserted to serve W. `run` takes the body for
// the operand's strides and for whether the block sums are staged, once per
// call.
template <typename W, bool CODES = packets::admits<W>::matrix_codes, bool RUNS = packets::admits<W>::matrix_runs,
    bool SYMMETRIC = packets::admits<W>::matrix_symmetric && !(SEISMIC_HAS_TENSOR_OPS && packets::trellis_grid<W>::value != 0u)>
struct matrix_form;
template <typename W>
struct matrix_form<W, false, false, false> {
    static constant constexpr bool available = false;
    static constant constexpr bool symmetric32 = false;
    static constant constexpr bool runs_form = false;
    static constant constexpr bool stages_block_sums = false;
};
template <typename W>
struct matrix_form<W, true, false, false> {
    static_assert(packets::matrix_codes<W>::implemented(), "an admitted weight has the matrix GEMV folding its scale codes");
    static constant constexpr bool available = true;
    static constant constexpr bool symmetric32 = false;
    static constant constexpr bool runs_form = false;
    static constant constexpr bool stages_block_sums = true;
    template <uint NB, uint PARTS, bool PREPARED = false, typename In, typename Out>
    static void run(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows, uint rows,
        uint k, uint group, threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
        const bool staged = gemv_matrix_shared_bytes(k, NB, simdgroups) <= gemv_matrix_staged_bytes;
        if (matrix_unit(in)) {
            if (staged)
                gemv_matrix_body<W, NB, PARTS, true, true, PREPARED>(in, out, w, m_rows, rows, k, group, shared, simdgroups,
                    sg, lane);
            else
                gemv_matrix_body<W, NB, PARTS, true, false>(in, out, w, m_rows, rows, k, group, shared, simdgroups,
                    sg, lane);
        } else if (staged) {
            gemv_matrix_body<W, NB, PARTS, false, true, PREPARED>(in, out, w, m_rows, rows, k, group, shared, simdgroups, sg,
                lane);
        } else {
            gemv_matrix_body<W, NB, PARTS, false, false>(in, out, w, m_rows, rows, k, group, shared, simdgroups,
                sg, lane);
        }
    }
};
template <typename W>
struct matrix_form<W, false, true, false> {
    static_assert(packets::matrix_runs<W>::implemented(), "an admitted weight has the matrix GEMV over its runs");
    static constant constexpr bool available = true;
    static constant constexpr bool symmetric32 = false;
    static constant constexpr bool runs_form = true;
    static constant constexpr bool stages_block_sums = false;
    template <uint NB, uint PARTS, bool PREPARED = false, typename In, typename Out>
    static void run(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows,
        uint rows, uint k, uint group, threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
        if (matrix_unit(in))
            gemv_matrix_runs_body<W, W, false, NB, PARTS, true>(in, out, w, w, m_rows, rows, k, group, shared,
                simdgroups, sg, lane);
        else
            gemv_matrix_runs_body<W, W, false, NB, PARTS, false>(in, out, w, w, m_rows, rows, k, group, shared,
                simdgroups, sg, lane);
    }
};
// The 32-column matrix GEMV of `gate` and, PAIRED, `up` (`matrix_symmetric`),
// for the operand's strides and, where a weight is biased, whether the block
// sums are staged (PREPARED: by a product before it).
template <bool PAIRED, uint NB, uint PARTS, bool PREPARED, typename W, typename U, typename In, typename Out>
inline void gemv_matrix_symmetric(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    thread const Weights<U> &u, uint m_rows, uint rows, uint k, uint group, threadgroup uchar *shared,
    uint simdgroups, uint sg, uint lane) {
    const bool staged = (packets::matrix_symmetric<W>::biased || (PAIRED && packets::matrix_symmetric<U>::biased))
        && gemv_matrix_shared_bytes(k, NB, simdgroups) <= gemv_matrix_staged_bytes;
    if (matrix_unit(in)) {
        if (staged)
            gemv_matrix_symmetric_body<PAIRED, NB, PARTS, true, true, PREPARED>(in, out, w, u, m_rows, rows, k, group,
                shared, simdgroups, sg, lane);
        else
            gemv_matrix_symmetric_body<PAIRED, NB, PARTS, true, false, false>(in, out, w, u, m_rows, rows, k, group,
                shared, simdgroups, sg, lane);
    } else if (staged) {
        gemv_matrix_symmetric_body<PAIRED, NB, PARTS, false, true, PREPARED>(in, out, w, u, m_rows, rows, k, group,
            shared, simdgroups, sg, lane);
    } else {
        gemv_matrix_symmetric_body<PAIRED, NB, PARTS, false, false, false>(in, out, w, u, m_rows, rows, k, group,
            shared, simdgroups, sg, lane);
    }
}
template <typename W>
struct matrix_form<W, false, false, true> {
    static_assert(packets::matrix_symmetric<W>::implemented(), "an admitted weight has the symmetric matrix GEMV");
    static constant constexpr bool available = true;
    static constant constexpr bool stages_block_sums = packets::matrix_symmetric<W>::biased;
    static constant constexpr bool symmetric32 = true;
    static constant constexpr bool runs_form = false;
    template <uint NB, uint PARTS, bool PREPARED = false, typename In, typename Out>
    static void run(thread const In &in, thread const Out &out, thread const Weights<W> &w,
        uint m_rows, uint rows, uint k, uint group, threadgroup uchar *shared,
        uint simdgroups, uint sg, uint lane) {
        gemv_matrix_symmetric<false, NB, PARTS, PREPARED>(in, out, w, w, m_rows, rows, k, group, shared, simdgroups,
            sg, lane);
    }
};

template <typename W, uint PARTS, typename In, typename Out>
inline void gemv_matrix(thread const In &in, thread const Out &out, thread const Weights<W> &w, uint m_rows,
    uint rows, uint k, uint group, threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
    if (m_rows <= 8)
        matrix_form<W>::template run<1, PARTS>(in, out, w, m_rows, rows, k, group, shared, simdgroups, sg, lane);
    else
        matrix_form<W>::template run<2, PARTS>(in, out, w, m_rows, rows, k, group, shared, simdgroups, sg, lane);
}

// Capture before gathering: a partial activation fragment must not perform
// shuffles from inside the matrix body's conditional store callback.
struct matrix_column_values {
    thread float2 *values;
    void store(uint m, uint, float value) const {
        values[m / 8u][m & 1u] = value;
    }
};

template <typename W, uint PARTS, uint NB, typename In, typename Out>
inline void gemv_matrix_columns_body(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, uint m_rows, uint rows, uint k, uint group,
    threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
    float2 values[NB];
    PROJECTION_UNROLL for (uint f = 0; f < NB; ++f)
        values[f] = float2(0.0f);
    const matrix_column_values capture{values};
    matrix_form<W>::template run<NB, PARTS>(in, capture, w, m_rows, rows, k, group, shared, simdgroups, sg, lane);
    // Only the first split owns the reduced sums; this branch is uniform
    // within the simdgroup. Gather before testing channel or row bounds.
    const uint index = group * simdgroups + sg;
    if (index % PARTS != 0u)
        return;
    const ushort2 at = fragment_coordinate(lane);
    float column[8 * NB];
    PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
        PROJECTION_UNROLL for (ushort x = 0; x < 8; x += 2) {
            float2 pair = simd_shuffle(values[f], fragment_lane(x, at.y));
            column[8u * f + x] = pair.x;
            column[8u * f + x + 1u] = pair.y;
        }
    }
    const uint n = index / PARTS * 8u + at.y;
    if (n >= rows)
        return;
    PROJECTION_UNROLL for (uint f = 0; f < NB; ++f) {
        const uint m = 8u * f + at.x;
        if (m < m_rows)
            out.store_column(m, n, column);
        if (m + 1u < m_rows)
            out.store_column(m + 1u, n, column);
    }
}

template <typename W, uint PARTS, typename In, typename Out>
inline void gemv_matrix_columns(thread const In &in, thread const Out &out,
    thread const Weights<W> &w, uint m_rows, uint rows, uint k, uint group,
    threadgroup uchar *shared, uint simdgroups, uint sg, uint lane) {
    if (m_rows <= 8)
        gemv_matrix_columns_body<W, PARTS, 1>(in, out, w, m_rows, rows, k, group, shared, simdgroups, sg, lane);
    else
        gemv_matrix_columns_body<W, PARTS, 2>(in, out, w, m_rows, rows, k, group, shared, simdgroups, sg, lane);
}

// A matrix lane owns two adjacent activation rows in each eight-row fragment.
// Retain the gate sums in its registers, then combine the matching up sums
// through the original paired epilogue (including its scales and rounding).
struct matrix_pair_gate {
    thread float2 *values;
    void store(uint m, uint, float value) const {
        values[m / 8u][m & 1u] = value;
    }
};

template <typename Out>
struct matrix_pair_up {
    Out out;
    thread const float2 *gate;
    void store(uint m, uint n, float value) const {
        out.store_pair(m, n, gate[m / 8u][m & 1u], value);
    }
};

// The split exchange occupies the prefix of shared memory. The block sums of
// products folding scale codes (`matrix_codes`) live after it and survive
// both products, so the up product may reuse exactly the sums staged by the
// gate. Each product keeps its own original accumulation and split reduction
// order; the runs' GEMV does not stage block sums.
template <typename G, typename U, uint PARTS, uint NB, typename In, typename Out>
inline void gemv_matrix_paired_body(thread const In &in, thread const Out &out,
    thread const Weights<G> &gate, thread const Weights<U> &up, uint m_rows,
    uint rows, uint k, uint group, threadgroup uchar *shared, uint simdgroups,
    uint sg, uint lane) {
    if constexpr (matrix_form<G>::symmetric32 && matrix_form<U>::symmetric32) {
        gemv_matrix_symmetric<true, NB, PARTS, false>(in, out, gate, up, m_rows, rows, k, group, shared, simdgroups,
            sg, lane);
        return;
    } else if constexpr (matrix_form<G>::runs_form && matrix_form<U>::runs_form) {
        if (matrix_unit(in))
            gemv_matrix_runs_body<G, U, true, NB, PARTS, true>(in, out, gate, up, m_rows, rows, k, group, shared,
                simdgroups, sg, lane);
        else
            gemv_matrix_runs_body<G, U, true, NB, PARTS, false>(in, out, gate, up, m_rows, rows, k, group, shared,
                simdgroups, sg, lane);
        return;
    } else if constexpr (matrix_form<G>::stages_block_sums && matrix_form<U>::stages_block_sums) {
        // The two products share each loaded and decoded activation fragment.
        // Each accumulator keeps the single-product instruction order.
        const bool staged = gemv_matrix_shared_bytes(k, NB, simdgroups) <= gemv_matrix_staged_bytes;
        if (matrix_unit(in)) {
            if (staged)
                gemv_matrix_products<G, U, true, NB, PARTS, true, true, false>(in, out, gate, up,
                    m_rows, rows, k, group, shared, simdgroups, sg, lane);
            else
                gemv_matrix_products<G, U, true, NB, PARTS, true, false, false>(in, out, gate, up,
                    m_rows, rows, k, group, shared, simdgroups, sg, lane);
        } else if (staged) {
            gemv_matrix_products<G, U, true, NB, PARTS, false, true, false>(in, out, gate, up,
                m_rows, rows, k, group, shared, simdgroups, sg, lane);
        } else {
            gemv_matrix_products<G, U, true, NB, PARTS, false, false, false>(in, out, gate, up,
                m_rows, rows, k, group, shared, simdgroups, sg, lane);
        }
        return;
    } else {
        float2 gate_sums[NB];
        const matrix_pair_gate first{gate_sums};
        const matrix_pair_up<Out> second{out, gate_sums};
        matrix_form<G>::template run<NB, PARTS>(in, first, gate, m_rows, rows, k, group, shared, simdgroups, sg, lane);
        matrix_form<U>::template run<NB, PARTS, matrix_form<G>::stages_block_sums>(in, second, up,
            m_rows, rows, k, group, shared, simdgroups, sg, lane);
    }
}

template <typename G, typename U, uint PARTS, typename In, typename Out>
inline void gemv_matrix_paired(thread const In &in, thread const Out &out,
    thread const Weights<G> &gate, thread const Weights<U> &up, uint m_rows,
    uint rows, uint k, uint group, threadgroup uchar *shared, uint simdgroups,
    uint sg, uint lane) {
    if (m_rows <= 8)
        gemv_matrix_paired_body<G, U, PARTS, 1>(in, out, gate, up, m_rows, rows, k, group, shared, simdgroups, sg, lane);
    else
        gemv_matrix_paired_body<G, U, PARTS, 2>(in, out, gate, up, m_rows, rows, k, group, shared, simdgroups, sg, lane);
}

// ---------------------------------------------------------------------------
// INT8 GEMM (an entry's INT8 form, M > 64, on tensor operations). The
// activations are quantized to int8 per (row, 32 columns), the weights enter
// as their stored 4-bit codes, and each 32-column block is one int8
// `matmul2d` on register fragments whose int32 result folds into the F32
// output under (activation scale) x (weight scale); the weights' min term is
// one F16 product of the activation block sums with the block biases. The
// weights stay exact; the form's error is the activation quantization, so it
// is an error class of its entry.
//
// Two pre-passes write the form's scratch in the order the lanes read it
// (per-lane device loads decide the rate: scattered scale loads cost as much
// as the products): `int8_quantize` the operand, its scales and block sums;
// `int8_coefficients` the weights' block scales and biases. A lane reads its
// four weight rows' codes of a block from the resident rows, one load a row.
// What a lane loads per block bounds the rate (the products alone are about
// two thirds of the launch), so the scratch is as few loads as its values
// allow: operand scales as F16, a 4-bit format's block scales as bytes.
//
// A 16 x 32 x K fragment's lane holds rows r, r + 8 and columns c .. c + 3,
// c + 16 .. c + 19 of the destination (element e: column c + (e & 3) +
// 16 (e >> 3), row r + 8 ((e >> 2) & 1)); the left operand alike over
// (row, k), and the right operand k = c + (e & 3) + 16 (e >> 4) of weight
// rows r + 8 ((e >> 2) & 3).
struct int8_lane {
    uint r, c;
    int8_lane(uint lane)
        : r(((lane >> 1) & 3u) + ((lane >> 4) & 1u) * 4u), c((lane & 1u) * 4u + ((lane >> 3) & 1u) * 8u) {}
    // The lane holding row class r (0 .. 7) and column class c (0, 4, 8, 12).
    static uint of(uint r, uint c) {
        return ((c >> 2) & 1u) | ((r & 3u) << 1) | (((c >> 3) & 1u) << 3) | ((r >> 2) << 4);
    }
};

// The form's scratch, for `groups` = K / 32 blocks:
// The weights are the left operand (a lane's patch is then two rows of a
// 16-row fragment, each one aligned load of one row's codes; see
// inference/docs/kernels/lane-order.md) and the operand rows the right.
//   quantized     32 int8 per (32-row tile, block, lane): the right fragment,
//                 element e the row r + 8 ((e >> 2) & 3) and the lane's
//                 column (e & 3) + 4 (e >> 4) of its eight, in sequential
//                 column order
//   row_scales    1 F16 per (32-row tile, block, row), a lane's eight operand
//                 rows adjacent (`int8_scale_at`)
//   block_sums    32 F16 per (32-row tile, 32 blocks, lane): the quantized
//                 rows' block sums / 64, the min-term product's right
//                 fragment (`int8_sum_at`)
//   coefficients  the block scales of weight rows r, r + 8, r + 16, r + 24.
//                 `packets::int8::factored`, per 32-row weight tile: 4 F32 per
//                 (256 columns, r), the rows' factors, then 16 bytes per
//                 (4 / local_groups blocks, r), each local group's four bytes
//                 the rows' integer scales (signed when `signed_scales`).
//                 Otherwise 4 F32 per (32-row weight tile, block, r)
//   biases        16 F16 per (16-row weight tile, 32 blocks, lane): the
//                 block's bias, signed minimum factor * minimum code, the
//                 min-term product's left fragment
//                 (`int8_bias_at`)
struct int8_scratch {
    device uchar *quantized;
    device half *row_scales;
    device half *block_sums;
    device float *coefficients;
    device half *biases;
    device uint4 *codes;
};

// Unpacks the five typed scratch buffers (`operand` for quantized rows,
// `operand_factors` for row scales, `operand_scales` for block sums,
// `biases` for weight biases, and `coefficients` for weight block coefficients
// followed by quantized int8 codes for floating dense weights) into an
// `int8_scratch` view matching `dense.seismic`.
inline int8_scratch int8_scratch_of(device float *operand, device half *operand_factors,
    device float *operand_scales, device half *biases, device float *coefficients, ulong coef_offset_rows,
    ulong coef_total_rows, uint columns, ulong code_offset_rows = 0ul) {
    const ulong min_chunks = (ulong(columns) / 32u + 31u) / 32u;
    const ulong coef_blocks = metal::max(ulong(columns) / 32u, 3ul);
    return {
        reinterpret_cast<device uchar *>(operand),
        operand_factors,
        reinterpret_cast<device half *>(operand_scales),
        coefficients + coef_offset_rows * coef_blocks,
        biases + coef_offset_rows * min_chunks * 32u,
        reinterpret_cast<device uint4 *>(
            coefficients + coef_total_rows * coef_blocks + code_offset_rows * (ulong(columns) / 4u)),
    };
}

// Whether an INT8 launch over the weights W, V... runs the int8 products:
// on a device with tensor operations; elsewhere it takes the staged 64 x 64
// tiles of the default form, with their results. INT8 = 1 names the int8
// GEMM only of weights admitted to it (`form(W, INT8)`), which all share
// the sequential quantized operand; only a configuration that runs a launch
// forms it. A function, not a class's constant: a class's static data member
// is a constant of the program, which moves what follows it.
template <typename W, typename... V> constexpr bool int8_path() {
    static_assert(packets::admits<W>::int8 && (packets::admits<V>::int8 && ...),
        "INT8 = 1 names the int8 GEMM of weights admitted to it");
    return SEISMIC_HAS_TENSOR_OPS;
}

template <typename W> constexpr bool int8_biased_one() {
    if constexpr (packets::admits<W>::int8)
        return packets::int8<W>::biased;
    return false;
}

template <typename... W> constexpr bool int8_biased() {
    return (int8_biased_one<W>() || ...);
}

// The min-term product takes 32 blocks a run (the widest the operation
// forms; a run's cost is nearly independent of its width): its operands are
// laid out in chunks of 32 blocks, the last padded with zeros.
inline uint int8_min_chunks(uint groups) { return (groups + 31u) / 32u; }
// Weight row n's bias of block g in the left fragment (16 F16 a lane:
// rows r, r + 8 of a 16-row tile by the lane's eight blocks of the chunk).
inline ulong int8_bias_at(uint n, uint g, uint groups) {
    const uint p = g & 31u;
    return ((ulong(n / 16u) * int8_min_chunks(groups) + g / 32u) * 32u + int8_lane::of(n & 7u, p & 12u)) * 16u
        + (p & 3u) + 4u * ((n >> 3) & 1u) + 8u * (p >> 4);
}
// Operand row m's block sum of block g in the right fragment (32 F16 a
// lane: rows r + 8 j of a 32-row tile by the lane's eight blocks).
inline ulong int8_sum_at(uint m, uint g, uint groups) {
    const uint p = g & 31u;
    return ((ulong(m / 32u) * int8_min_chunks(groups) + g / 32u) * 32u + int8_lane::of(m & 7u, p & 12u)) * 32u
        + (p & 3u) + 4u * ((m >> 3) & 3u) + 16u * (p >> 4);
}
// Operand row m's scale of block g: a lane's rows c .. c + 3 and c + 16 ..
// c + 19 of a 32-row tile are eight adjacent F16.
inline ulong int8_scale_at(uint m, uint g, uint groups) {
    return (ulong(m / 32u) * groups + g) * 32u + ((m >> 2) & 3u) * 8u + ((m >> 4) & 1u) * 4u + (m & 3u);
}

// The activation pass: one threadgroup of 256 threads per row; a thread takes
// 8 columns at a time, four neighbouring lanes one 32-column block. The block
// is scaled by `packets::int8_scale_of` of its peak
// (`packets::magnitude_peak`), coded by `packets::int8_code_of` and stored in
// sequential fragment order. Rows at or past `m_rows` are zero. When `BIASED`
// is set, also stores the F16 block sum for biased weights' min-term pass; an
// exceptional block (non-finite F16 row scale or overflowing F16 block sum)
// stores a non-finite row scale and a zero block sum so `bias_op` contributes
// zero and `gemm_int8_exceptional_groups` evaluates the full F32 group dot.
template <bool BIASED = false, typename In>
inline void int8_quantize(thread const In &in, thread const int8_scratch &s, uint m_rows, uint columns, uint m,
    uint thread_index, uint lane, float inverse) {
    const uint groups = columns / 32u;
    const uint tile = m / 32u, rr = m & 7u, h = (m >> 3) & 3u;
    for (uint chunk = thread_index; chunk < columns / 8u; chunk += 256u) {
        float4 even = float4(0.0f), odd = float4(0.0f);
        if (m < m_rows)
            in.load8(m, chunk * 8u, inverse, even, odd);
        const float4 a = float4(even.x, odd.x, even.y, odd.y), b = float4(even.z, odd.z, even.w, odd.w);
        const uint g = chunk / 4u, first = (chunk % 4u) * 8u;
        uint peak = packets::magnitude_peak(0u, even, odd);
        peak = metal::max(peak, simd_shuffle_xor(peak, ushort(1)));
        peak = metal::max(peak, simd_shuffle_xor(peak, ushort(2)));
        const float scale = packets::int8_scale_of(as_type<float>(peak));
        const int4 qa = int4(packets::int8_code_of(a.x, scale), packets::int8_code_of(a.y, scale),
            packets::int8_code_of(a.z, scale), packets::int8_code_of(a.w, scale));
        const int4 qb = int4(packets::int8_code_of(b.x, scale), packets::int8_code_of(b.y, scale),
            packets::int8_code_of(b.z, scale), packets::int8_code_of(b.w, scale));
        // The chunk's eight columns are one lane's of the block (column
        // class `first / 2`); its fragment holds them sequentially as two fours.
        device char4 *to = reinterpret_cast<device char4 *>(s.quantized
            + ((ulong(tile) * groups + g) * 32u + int8_lane::of(rr, first / 2u)) * 32u);
        to[h] = char4(qa);
        to[4u + h] = char4(qb);
        if constexpr (BIASED) {
            float sum = float(qa.x + qa.y + qa.z + qa.w + qb.x + qb.y + qb.z + qb.w);
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(2));
            if ((lane & 3u) == 0) {
                const half row_scale = half(scale);
                const half block_sum = metal::isfinite(row_scale) ? half(scale * sum * 0x1p-6f) : 0.0h;
                const bool exceptional = !metal::isfinite(row_scale) || !metal::isfinite(block_sum);
                s.row_scales[int8_scale_at(m, g, groups)] = exceptional
                    ? (metal::isnan(scale) ? half(NAN) : half(INFINITY))
                    : row_scale;
                s.block_sums[int8_sum_at(m, g, groups)] = exceptional ? 0.0h : block_sum;
            }
        } else {
            if ((lane & 3u) == 0)
                s.row_scales[int8_scale_at(m, g, groups)] = half(scale);
        }
    }
    // The blocks that pad the min-term product's last 32 are zero.
    if constexpr (BIASED) {
        if (groups + thread_index < int8_min_chunks(groups) * 32u)
            s.block_sums[int8_sum_at(m, groups + thread_index, groups)] = 0.0h;
    }
}

// A 32-row weight tile's factored coefficients, in 16-byte words: the rows'
// factors of 256-column block `block`, and their scale bytes of four
// 32-column groups (`local_groups == 1`) or two 32-column groups of two
// 16-column halves (`local_groups == 2`), for row class r.
inline uint int8_blocks(uint groups) { return (groups + 7u) / 8u; }
template <uint LOCAL_GROUPS>
inline ulong int8_factor_at(uint tile, uint block, uint r, uint groups) {
    const uint blocks = int8_blocks(groups);
    const uint tile_words = LOCAL_GROUPS == 2u ? (blocks + (groups + 1u) / 2u) * 8u : blocks * 24u;
    return ulong(tile) * tile_words + block * 8u + r;
}
template <uint LOCAL_GROUPS>
inline ulong int8_scale_bytes_at(uint tile, uint g, uint r, uint groups) {
    const uint blocks = int8_blocks(groups);
    const uint tile_words = LOCAL_GROUPS == 2u ? (blocks + (groups + 1u) / 2u) * 8u : blocks * 24u;
    const uint scale_word = LOCAL_GROUPS == 2u ? (g / 2u) * 8u : g * 2u;
    return ulong(tile) * tile_words + blocks * 8u + scale_word + r;
}

// Pack four rows' local scale values at index `idx` into unsigned or signed byte word.
template <bool SIGNED>
inline uint int8_pack_scale_word(thread const float (&scale)[4][16], uint idx) {
    const float4 v = float4(scale[0][idx], scale[1][idx], scale[2][idx], scale[3][idx]);
    return SIGNED ? as_type<uint>(char4(v)) : as_type<uint>(uchar4(v));
}

inline int8_t int8_quantize_dense_value(float x, float scale, float inverse) {
    const float scaled = inverse > 0.0f ? x * inverse : (scale > 0.0f ? x / scale : 0.0f);
    return int8_t(int(metal::clamp(metal::rint(scaled), -127.0f, 127.0f)));
}

template <typename W>
inline void int8_dense_coefficients(thread const Weights<W> &w, thread const int8_scratch &s, uint tile, uint r,
    uint block, uint groups, uint count) {
    typename Weights<W>::located_row row_loc[4];
    PROJECTION_UNROLL
    for (uint q = 0; q < 4; ++q)
        row_loc[q] = w.locate_row(tile * 32u + r + 8u * q);
    device float4 *scales = reinterpret_cast<device float4 *>(s.coefficients)
        + (ulong(tile) * groups + block * 8u) * 8u + r;
    for (uint i = 0; i < count; ++i) {
        const uint g = block * 8u + i;
        float row_scale[4];
        uint2 packed[4][4];
        PROJECTION_UNROLL
        for (uint q = 0; q < 4; ++q) {
            const typename W::packet pkt = w.matrix.packet(w.at_row(row_loc[q]), g);
            float4 even[4], odd[4];
            uint peak = 0u;
            PROJECTION_UNROLL
            for (uint slot = 0; slot < 4; ++slot) {
                W::values(pkt, slot, even[slot], odd[slot]);
                peak = packets::magnitude_peak(peak, even[slot], odd[slot]);
            }
            const float p = as_type<float>(peak);
            float d = NAN;
            if (p < INFINITY) {
                d = p == 0.0f ? 0.0f : p * (1.0f / 127.0f);
                if (d > 0.0f && d * 127.0f < p)
                    d = as_type<float>(as_type<uint>(d) + 1u);
            }
            const float inv = d >= 0x1p-120f ? (1.0f / d) : 0.0f;
            row_scale[q] = d;
            PROJECTION_UNROLL
            for (uint slot = 0; slot < 4; ++slot) {
                const char4 first = char4(
                    int8_quantize_dense_value(even[slot].x, d, inv), int8_quantize_dense_value(odd[slot].x, d, inv),
                    int8_quantize_dense_value(even[slot].y, d, inv), int8_quantize_dense_value(odd[slot].y, d, inv));
                const char4 second = char4(
                    int8_quantize_dense_value(even[slot].z, d, inv), int8_quantize_dense_value(odd[slot].z, d, inv),
                    int8_quantize_dense_value(even[slot].w, d, inv), int8_quantize_dense_value(odd[slot].w, d, inv));
                packed[q][slot] = uint2(as_type<uint>(first), as_type<uint>(second));
            }
        }
        scales[i * 8u] = float4(row_scale[0], row_scale[1], row_scale[2], row_scale[3]);
        const ulong base = ((ulong(tile) * groups + g) * 2u) * 32u;
        PROJECTION_UNROLL
        for (uint h = 0; h < 2; ++h) {
            PROJECTION_UNROLL
            for (uint slot = 0; slot < 4; ++slot) {
                s.codes[base + h * 32u + int8_lane::of(r, slot * 4u)] = uint4(packed[2u * h][slot],
                    packed[2u * h + 1u][slot]);
            }
        }
    }
}

// The coefficient pass: one thread per (32-row weight tile, row class r,
// 256-column block), the weight rows r, r + 8, r + 16, r + 24 one lane's.
template <typename W>
inline void int8_coefficients(thread const Weights<W> &w, thread const int8_scratch &s, uint rows, uint columns,
    uint item) {
    const uint groups = columns / 32u, blocks = int8_blocks(groups);
    const uint set = item / blocks, block = item % blocks;
    const uint tile = set / 8u, r = set & 7u;
    if (tile * 32u >= rows)
        return;
    const uint count = metal::min(8u, groups - block * 8u);
    if constexpr (packets::dense_weight<W>::value) {
        int8_dense_coefficients(w, s, tile, r, block, groups, count);
        return;
    } else {
        float4 factor;
        float scale[4][16], bias[4][8];
        PROJECTION_UNROLL
        for (uint q = 0; q < 4; ++q) {
            const uint n = tile * 32u + r + 8u * q;
            float row_factor;
            packets::int8<W>::coefficients(w.locate(n), block, count, row_factor, scale[q], bias[q]);
            factor[q] = row_factor;
        }
        constexpr bool SIGNED = packets::int8<W>::signed_scales;
        constexpr uint LOCAL_GROUPS = packets::int8<W>::local_groups;
        static_assert(!packets::int8<W>::biased || LOCAL_GROUPS == 1u, "biased int8 uses one local group per 32 cols");
        if constexpr (packets::int8<W>::factored) {
            device uint4 *words = reinterpret_cast<device uint4 *>(s.coefficients);
            words[int8_factor_at<LOCAL_GROUPS>(tile, block, r, groups)] = as_type<uint4>(factor);
            constexpr uint WORD_GROUPS = LOCAL_GROUPS == 2u ? 2u : 4u;
            constexpr uint J_COUNT = 8u / WORD_GROUPS;
            PROJECTION_UNROLL
            for (uint j = 0; j < J_COUNT; ++j) {
                if (LOCAL_GROUPS == 2u && j * 2u >= count)
                    break;
                uint4 bytes;
                PROJECTION_UNROLL
                for (uint x = 0; x < 4; ++x)
                    bytes[x] = int8_pack_scale_word<SIGNED>(scale, 4u * j + x);
                words[int8_scale_bytes_at<LOCAL_GROUPS>(tile, block * 8u + WORD_GROUPS * j, r, groups)] = bytes;
            }
        } else {
            device float4 *scales = reinterpret_cast<device float4 *>(s.coefficients)
                + (ulong(tile) * groups + block * 8u) * 8u + r;
            PROJECTION_UNROLL
            for (uint i = 0; i < 8; ++i) {
                if (i < count)
                    scales[i * 8u] = factor * float4(scale[0][i], scale[1][i], scale[2][i], scale[3][i]);
            }
        }
        if constexpr (packets::int8<W>::biased) {
            // A 16-row tile's rows r, r + 8 by four blocks are a lane's eight
            // biases of half a fragment.
            PROJECTION_UNROLL
            for (uint pair = 0; pair < 2; ++pair) {
                const uint n = tile * 32u + 16u * pair + r;
                PROJECTION_UNROLL
                for (uint j = 0; j < 2; ++j) {
                    const half4 near = half4(float4(bias[2u * pair][4u * j], bias[2u * pair][4u * j + 1u],
                        bias[2u * pair][4u * j + 2u], bias[2u * pair][4u * j + 3u]));
                    const half4 far = half4(float4(bias[2u * pair + 1u][4u * j], bias[2u * pair + 1u][4u * j + 1u],
                        bias[2u * pair + 1u][4u * j + 2u], bias[2u * pair + 1u][4u * j + 3u]));
                    *reinterpret_cast<device uint4 *>(s.biases + int8_bias_at(n, block * 8u + 4u * j, groups))
                        = uint4(as_type<uint2>(near), as_type<uint2>(far));
                }
                // The blocks that pad the min-term product's last 32 are zero.
                if (block == blocks - 1u) {
                    for (uint g = blocks * 8u; g < int8_min_chunks(groups) * 32u; g += 4u)
                        *reinterpret_cast<device uint4 *>(s.biases + int8_bias_at(n, g, groups)) = uint4(0u);
                }
            }
        }
    }
}

template <typename W, bool DENSE = packets::dense_weight<W>::value, typename = void>
struct is_trellis_int8 : metal::false_type {};
template <typename W>
struct is_trellis_int8<W, false, metal::enable_if_t<packets::int8<W>::trellis>> : metal::true_type {};

template <typename W, bool DENSE = packets::dense_weight<W>::value, bool TRELLIS = is_trellis_int8<W>::value>
struct int8_weight_reader {
    uint codes[4], high[4];
    uint block_step, high_step;

    int8_weight_reader(thread const Weights<W> &w, thread const int8_scratch &, uint tile_n, uint, uint,
        int8_lane at) {
        const uint n0 = tile_n * 32u;
        constexpr uint SLOT = packets::int8<W>::slot_bytes;
        constexpr uint HIGH = packets::int8<W>::high_block_bytes;
        PROJECTION_UNROLL
        for (uint q = 0; q < 4; ++q) {
            codes[q] = w.codes_at(n0 + at.r + 8u * q, packets::int8<W>::block_bytes, 0u) + at.c / 4u * SLOT;
            high[q] = HIGH != 0 ? w.high_at(n0 + at.r + 8u * q, HIGH, 0u) + at.c / 4u * packets::int8<W>::high_slot_bytes
                : 0u;
        }
        block_step = packets::int8<W>::block_bytes * w.tile();
        high_step = HIGH * w.tile();
    }

    inline void load_pair(thread const Weights<W> &w, uint g, uint i, thread char4 (&first)[2],
        thread char4 (&second)[2]) const {
        PROJECTION_UNROLL
        for (uint h = 0; h < 2; ++h) {
            packets::int8<W>::slot(w.matrix.base + codes[2u * i + h] + g * block_step,
                w.matrix.base + high[2u * i + h] + g * high_step, first[h], second[h]);
        }
    }
};

template <typename W>
struct int8_weight_reader<W, false, true> {
    uint codes[4], scales[4];
    uint block_step, chunk;

    int8_weight_reader(thread const Weights<W> &w, thread const int8_scratch &, uint tile_n, uint, uint,
        int8_lane at) {
        const uint n0 = tile_n * 32u;
        PROJECTION_UNROLL
        for (uint q = 0; q < 4; ++q) {
            codes[q] = w.codes_at(n0 + at.r + 8u * q, packets::int8<W>::block_bytes, 0u);
            scales[q] = w.scales_at(n0 + at.r + 8u * q);
        }
        block_step = packets::int8<W>::block_bytes * w.tile();
        chunk = at.c / 4u;
    }

    inline void load_pair(thread const Weights<W> &w, uint g, uint i, thread char4 (&first)[2],
        thread char4 (&second)[2]) const {
        PROJECTION_UNROLL
        for (uint h = 0; h < 2; ++h) {
            packets::int8<W>::slot_trellis(w.matrix.base, codes[2u * i + h], scales[2u * i + h], block_step, g, chunk,
                first[h], second[h]);
        }
    }
};

template <typename W>
struct int8_weight_reader<W, true, false> {
    device const uint4 *dense_codes;

    int8_weight_reader(thread const Weights<W> &, thread const int8_scratch &s, uint tile_n, uint groups,
        uint lane, int8_lane)
        : dense_codes(s.codes + ulong(tile_n) * groups * 64u + lane) {}

    inline void load_pair(thread const Weights<W> &, uint g, uint i, thread char4 (&first)[2],
        thread char4 (&second)[2]) const {
        const uint4 pair = dense_codes[g * 64u + i * 32u];
        first[0] = as_type<char4>(pair.x);
        second[0] = as_type<char4>(pair.y);
        first[1] = as_type<char4>(pair.z);
        second[1] = as_type<char4>(pair.w);
    }
};

#if SEISMIC_HAS_TENSOR_OPS

template <typename W>
struct int8_scale_cursor {
    device const uint4 *scales;
    device const uint4 *coefficients;
    uint scales_at, coefficients_at, factors_at, half_id;
    float4 factor;
    uint4 scale_bytes;

    int8_scale_cursor(thread const int8_scratch &s, uint tile_m, uint tile_n, uint groups, int8_lane at)
        : scales(reinterpret_cast<device const uint4 *>(s.row_scales)),
          coefficients(reinterpret_cast<device const uint4 *>(s.coefficients)),
          scales_at(tile_m * groups * 4u + at.c / 4u),
          coefficients_at(packets::int8<W>::factored
                  ? uint(int8_scale_bytes_at<packets::int8<W>::local_groups>(tile_n, 0u, at.r, groups))
                  : tile_n * groups * 8u + at.r),
          factors_at(uint(int8_factor_at<packets::int8<W>::local_groups>(tile_n, 0u, at.r, groups))),
          half_id((at.c >> 3u) & 1u),
          factor(float4(0.0f)),
          scale_bytes(uint4(0u)) {}

    inline void load(uint g, thread float4 &near, thread float4 &far, thread float4 &weight, thread int4 &row_ls) {
        const uint4 operand = scales[scales_at + g * 4u];
        near = float4(as_type<half4>(operand.xy));
        far = float4(as_type<half4>(operand.zw));
        row_ls = int4(1);
        if constexpr (packets::int8<W>::factored) {
            constexpr bool SIGNED_SCALES = packets::int8<W>::signed_scales;
            if ((g & 7u) == 0u)
                factor = as_type<float4>(coefficients[factors_at + g]);
            if constexpr (packets::int8<W>::local_groups == 2u) {
                if ((g & 1u) == 0u)
                    scale_bytes = coefficients[coefficients_at + g * 4u];
                const uint ls_word = scale_bytes[(g & 1u) * 2u + half_id];
                row_ls = SIGNED_SCALES ? int4(as_type<char4>(ls_word)) : int4(as_type<uchar4>(ls_word));
                weight = factor;
            } else {
                if ((g & 3u) == 0u)
                    scale_bytes = coefficients[coefficients_at + g * 2u];
                const float4 local_scale = SIGNED_SCALES
                    ? float4(as_type<char4>(scale_bytes[g & 3u]))
                    : float4(as_type<uchar4>(scale_bytes[g & 3u]));
                weight = factor * local_scale;
            }
        } else {
            weight = as_type<float4>(coefficients[coefficients_at + g * 8u]);
        }
    }
};

template <typename W, typename In>
inline float int8_exact_group_dot(thread const In &in, thread const Weights<W> &w, uint m, uint n, uint g) {
    const typename W::packet pkt = w.packet(n, g);
    float sum = 0.0f;
    PROJECTION_UNROLL
    for (uint slot = 0; slot < 4u; ++slot) {
        float4 ae, ao, we, wo;
        in.load8(m, g * 32u + slot * 8u, 1.0f, ae, ao);
        W::values(pkt, slot, we, wo);
        const float4 e = ae * we, o = ao * wo;
        sum += (e.x + o.x) + (e.y + o.y) + (e.z + o.z) + (e.w + o.w);
    }
    return sum;
}

template <typename W, typename In>
inline void gemm_int8_exceptional_groups(thread const In &in, thread const Weights<W> &w,
    thread const int8_scratch &s, uint m_rows, uint rows, uint groups, uint m0, uint n0, int8_lane at,
    thread float (&f)[2][16]) {
    int8_scale_cursor<W> cursor(s, m0 / 32u, n0 / 32u, groups, at);
    for (uint g = 0; g < groups; ++g) {
        float4 near, far, weight;
        int4 row_ls;
        cursor.load(g, near, far, weight, row_ls);
        PROJECTION_UNROLL
        for (uint i = 0; i < 2; ++i) {
            const float4 s00 = near * weight[2u * i], s10 = near * weight[2u * i + 1u];
            const float4 s01 = far * weight[2u * i], s11 = far * weight[2u * i + 1u];
            if (metal::all(metal::isfinite(s00)) && metal::all(metal::isfinite(s10))
                && metal::all(metal::isfinite(s01)) && metal::all(metal::isfinite(s11)))
                continue;
            const uint n_lo = n0 + 16u * i + at.r, n_hi = n_lo + 8u;
            PROJECTION_UNROLL
            for (uint16_t x = 0; x < 4; ++x) {
                const uint m_near = m0 + at.c + x, m_far = m_near + 16u;
                if (!metal::isfinite(s00[x]) && m_near < m_rows && n_lo < rows)
                    f[i][x] += int8_exact_group_dot(in, w, m_near, n_lo, g);
                if (!metal::isfinite(s10[x]) && m_near < m_rows && n_hi < rows)
                    f[i][4 + x] += int8_exact_group_dot(in, w, m_near, n_hi, g);
                if (!metal::isfinite(s01[x]) && m_far < m_rows && n_lo < rows)
                    f[i][8 + x] += int8_exact_group_dot(in, w, m_far, n_lo, g);
                if (!metal::isfinite(s11[x]) && m_far < m_rows && n_hi < rows)
                    f[i][12 + x] += int8_exact_group_dot(in, w, m_far, n_hi, g);
            }
        }
    }
}

// One simdgroup's 32 x 32 tile at (m0, n0) with the weights as the left
// operand: two 16-row weight fragments against one 32-row operand fragment
// per block. `f[i][e]` receives the sum of weight row
// n0 + 16 i + r + 8 ((e >> 2) & 1) and operand row
// m0 + c + (e & 3) + 16 (e >> 3) (`int8_weight_row`, `int8_operand_row`). A
// lane reads each of its four weight rows' codes of a block in one load of
// that row's packet. Exceptional blocks (non-finite scales or scale-product
// overflow) skip the quantized contribution and fall back to exact F32 group
// dots after the quantized pass, keeping the finite fast path untouched.
template <typename W, typename In>
inline void gemm_int8_products(thread const In &in, thread const Weights<W> &w, thread const int8_scratch &s,
    uint m_rows, uint rows, uint k, uint m0, uint n0, uint lane, thread float (&f)[2][16]) {
    const uint groups = k / 32u;
    const int8_lane at(lane);
    const uint tile_m = m0 / 32u, tile_n = n0 / 32u;
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> op;
    typedef decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>()) left_t;
    typedef decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>()) right_t;
    typedef decltype(op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
        metal::remove_addrspace_t<right_t>, int32_t>()) product_t;
    PROJECTION_UNROLL
    for (uint16_t e = 0; e < 16; ++e) {
        f[0][e] = 0.0f;
        f[1][e] = 0.0f;
    }
    // The min term: sum over blocks of (weight block bias) x (row block
    // sum), 32 blocks per F16 product.
    if constexpr (packets::int8<W>::biased) {
        constexpr auto bias_descriptor = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<bias_descriptor, metal::execution_simdgroup> bias_op;
        typedef decltype(bias_op.template get_left_input_cooperative_tensor<half, half, float>()) biases_t;
        typedef decltype(bias_op.template get_right_input_cooperative_tensor<half, half, float>()) sums_t;
        typedef decltype(bias_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<biases_t>,
            metal::remove_addrspace_t<sums_t>, float>()) min_t;
        min_t min0, min1;
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < 16; ++e) {
            min0[e] = 0.0f;
            min1[e] = 0.0f;
        }
        const uint chunks = int8_min_chunks(groups);
        device const uint4 *bias_words = reinterpret_cast<device const uint4 *>(s.biases)
            + (ulong(n0 / 16u) * chunks * 32u + lane) * 2u;
        device const uint4 *sum_words = reinterpret_cast<device const uint4 *>(s.block_sums)
            + (ulong(tile_m) * chunks * 32u + lane) * 4u;
        for (uint chunk = 0; chunk < chunks; ++chunk) {
            biases_t biases0 = bias_op.template get_left_input_cooperative_tensor<half, half, float>();
            biases_t biases1 = bias_op.template get_left_input_cooperative_tensor<half, half, float>();
            sums_t sums = bias_op.template get_right_input_cooperative_tensor<half, half, float>();
            // A fragment of the first 16-row weight tile, then of the second.
            uint4 b[4], t[4];
            PROJECTION_UNROLL
            for (uint i = 0; i < 2; ++i) {
                b[i] = bias_words[chunk * 64u + i];
                b[2u + i] = bias_words[(chunks + chunk) * 64u + i];
            }
            PROJECTION_UNROLL
            for (uint i = 0; i < 4; ++i)
                t[i] = sum_words[chunk * 128u + i];
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < 16; ++e) {
                biases0[e] = as_type<half2>(b[e >> 3][(e >> 1) & 3])[e & 1];
                biases1[e] = as_type<half2>(b[2 + (e >> 3)][(e >> 1) & 3])[e & 1];
            }
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < 32; ++e)
                sums[e] = as_type<half2>(t[e >> 3][(e >> 1) & 3])[e & 1];
            bias_op.run(biases0, sums, min0);
            bias_op.run(biases1, sums, min1);
        }
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < 16; ++e) {
            f[0][e] = min0[e] * 64.0f;
            f[1][e] = min1[e] * 64.0f;
        }
    }
    // For quantized weights, the lane's positions as 32-bit offsets from the
    // bound buffers (weight row q is n0 + r + 8 q); for floating dense weights,
    // one pre-offset coalesced uint4 pointer into quantized scratch codes.
    const int8_weight_reader<W> reader(w, s, tile_n, groups, lane, at);
    device const uint4 *right_codes = reinterpret_cast<device const uint4 *>(s.quantized);
    const uint right_at = (tile_m * groups * 32u + lane) * 2u;
    int8_scale_cursor<W> cursor(s, tile_m, tile_n, groups, at);
    constexpr uint LOCAL_GROUPS = packets::int8<W>::local_groups;
    bool has_exceptional = false;
    for (uint g = 0; g < groups; ++g) {
        const uint4 a0 = right_codes[right_at + g * 64u], a1 = right_codes[right_at + g * 64u + 1u];
        float4 near, far, weight;
        int4 row_ls;
        cursor.load(g, near, far, weight, row_ls);
        right_t right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        PROJECTION_UNROLL
        for (uint16_t e = 0; e < 16; ++e) {
            right[e] = as_type<char4>(a0[e >> 2])[e & 3];
            right[uint16_t(16) + e] = as_type<char4>(a1[e >> 2])[e & 3];
        }
        PROJECTION_UNROLL
        for (uint i = 0; i < 2; ++i) {
            left_t left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
            char4 pair_first[2], pair_second[2];
            reader.load_pair(w, g, i, pair_first, pair_second);
            PROJECTION_UNROLL
            for (uint16_t h = 0; h < 2; ++h) {
                char4 first = pair_first[h], second = pair_second[h];
                if constexpr (LOCAL_GROUPS == 2u) {
                    const int s_q = row_ls[2u * i + h];
                    first = char4(int4(first) * s_q);
                    second = char4(int4(second) * s_q);
                }
                PROJECTION_UNROLL
                for (uint16_t x = 0; x < 4; ++x) {
                    left[uint16_t(4 * h) + x] = first[x];
                    left[uint16_t(8 + 4 * h) + x] = second[x];
                }
            }
            product_t product;
            op.run(left, right, product);
            const float4 s00 = near * weight[2u * i], s10 = near * weight[2u * i + 1u];
            const float4 s01 = far * weight[2u * i], s11 = far * weight[2u * i + 1u];
            float4 g00 = s00, g10 = s10, g01 = s01, g11 = s11;
            if (!(metal::all(metal::isfinite(s00)) && metal::all(metal::isfinite(s10))
                    && metal::all(metal::isfinite(s01)) && metal::all(metal::isfinite(s11)))) {
                has_exceptional = true;
                g00 = metal::select(s00, float4(0.0f), !metal::isfinite(s00));
                g10 = metal::select(s10, float4(0.0f), !metal::isfinite(s10));
                g01 = metal::select(s01, float4(0.0f), !metal::isfinite(s01));
                g11 = metal::select(s11, float4(0.0f), !metal::isfinite(s11));
            }
            PROJECTION_UNROLL
            for (uint16_t x = 0; x < 4; ++x) {
                f[i][x] = metal::fma(float(product[x]), g00[x], f[i][x]);
                f[i][4 + x] = metal::fma(float(product[4 + x]), g10[x], f[i][4 + x]);
                f[i][8 + x] = metal::fma(float(product[8 + x]), g01[x], f[i][8 + x]);
                f[i][12 + x] = metal::fma(float(product[12 + x]), g11[x], f[i][12 + x]);
            }
        }
    }
    if (has_exceptional)
        gemm_int8_exceptional_groups(in, w, s, m_rows, rows, groups, m0, n0, at, f);
}

// The weight row and operand row of element e of `gemm_int8_products`'
// fragment i on lane `at`.
inline uint int8_weight_row(int8_lane at, uint i, uint e) { return 16u * i + at.r + 8u * ((e >> 2) & 1u); }
inline uint int8_operand_row(int8_lane at, uint e) { return at.c + (e & 3u) + 16u * (e >> 3); }

#endif

// The INT8 launch: threadgroups of four simdgroups, each one 32 x 32
// `gemm_int8_products`, in one of three tile shapes (the grid's physical shape
// decides the rate, so the shape is the launch's). TILE 128, grid
// (ceil(M / 128), rows / 32): 128 rows by 32 weight rows. TILE 64, grid
// (rows / 64, ceil(M / 64)): 64 x 64, a simdgroup a quarter each. TILE 32,
// grid (ceil(M / 32), ceil(rows / 128)): 32 rows by 128 weight rows, the
// tile of rows that share one weight only 32 at a time (a grouped expert
// block's). That where the launch runs the int8 products (PATH,
// `int8_path`); otherwise the staged tiles of the default form, with its
// results: 64 x 64 (the TILE 128 grid's threadgroups in order take them in
// order; rows is a multiple of 64), or a TILE 32 threadgroup's two 32 x 64.
template <typename W, uint TILE, bool PATH, typename In, typename Out>
inline void gemm_int8(thread const In &in, thread const Out &out, thread const Weights<W> &w,
    thread const int8_scratch &s, uint m_rows, uint rows, uint k, uint gx, uint gy, threadgroup uchar *shared,
    uint sg, uint lane) {
    static_assert(TILE == 128 || TILE == 64 || TILE == 32, "an int8 tile is 128 x 32, 64 x 64 or 32 x 128");
#if SEISMIC_HAS_TENSOR_OPS
    if constexpr (PATH) {
        const uint m0 = TILE == 128 ? gx * 128u + sg * 32u : TILE == 64 ? gx * 64u + (sg / 2u) * 32u : gx * 32u;
        const uint n0 = TILE == 128 ? gy * 32u : TILE == 64 ? gy * 64u + (sg % 2u) * 32u : gy * 128u + sg * 32u;
        // A TILE 32 threadgroup's last weight rows may lie past `rows`.
        if (TILE == 32 && n0 >= rows)
            return;
        const int8_lane at(lane);
        float f[2][16];
        gemm_int8_products<W>(in, w, s, m_rows, rows, k, m0, n0, lane, f);
        // A lane holds eight operand rows (elements e with the same
        // (e & 3) + 4 (e >> 3)), four weight rows of each: a row's result
        // and residual rows are resolved once.
        with_static_round(out, [&](auto resolved) {
            PROJECTION_UNROLL
            for (uint column = 0; column < 8; ++column) {
                const uint e0 = (column & 3u) + 8u * (column >> 2);
                const uint m = m0 + int8_operand_row(at, e0);
                if (m < m_rows) {
                    const auto row = row_of(resolved, m);
                    PROJECTION_UNROLL
                    for (uint i = 0; i < 2; ++i) {
                        PROJECTION_UNROLL
                        for (uint h = 0; h < 2; ++h)
                            row.store(n0 + int8_weight_row(at, i, e0 + 4u * h), f[i][e0 + 4u * h]);
                    }
                }
            }
        });
        return;
    }
#endif
    if constexpr (TILE == 64) {
        gemm<W, 64, 64>(in, out, w, m_rows, rows, k, gx, gy, shared, sg, lane);
    } else if constexpr (TILE == 32) {
        gemm_halves<W>(in, out, w, m_rows, rows, k, gx, gy, shared, sg, lane);
    } else {
        const uint columns = rows / 64u;
        const uint index = gy * ((m_rows + 127u) / 128u) + gx;
        if (index / columns < (m_rows + 63u) / 64u)
            gemm<W, 64, 64>(in, out, w, m_rows, rows, k, index / columns, index % columns, shared, sg, lane);
    }
}

// The paired INT8 launch (gate and up weights over one operand): a tile of
// two 32 x 32 halves, 64 rows by 32 features (TILE 64) or, for rows that
// share their weights only 32 at a time (a grouped expert block's), 32 rows
// by 64 features (TILE 32); simdgroups 0 and 2 sum the gate weights'
// products of the two halves, 1 and 3 the up weights', and each up
// simdgroup stores the pair with its gate simdgroup's sums, exchanged through
// `exchange` (2 x 32 x 32 floats). `gate_scratch` and `up_scratch` share the
// operand, quantized in the order both weights' codes take (`interleaved`),
// and differ in the weights' coefficients and biases. Where the launch does
// not run the int8 products (PATH, `int8_path`), the staged paired tiles of
// the default form run, with its results: 64 x 64, or a TILE 32 tile's two
// 32 x 64.
template <typename G, typename U, bool PATH, uint TILE, typename In, typename Out>
inline void gemm_int8_paired(thread const In &in, thread const Out &out, thread const Weights<G> &gate,
    thread const Weights<U> &up, thread const int8_scratch &gate_scratch, thread const int8_scratch &up_scratch,
    uint m_rows, uint rows, uint k, uint tm, uint tn, threadgroup uchar *shared, threadgroup float *exchange,
    uint sg, uint lane) {
    static_assert(TILE == 64 || TILE == 32, "a paired int8 tile is 64 x 32 or 32 x 64");
#if SEISMIC_HAS_TENSOR_OPS
    if constexpr (PATH) {
        const uint half_tile = sg / 2u;
        const uint m0 = TILE == 64 ? tm * 64u + half_tile * 32u : tm * 32u;
        const uint n0 = TILE == 64 ? tn * 32u : tn * 64u + half_tile * 32u;
        // A TILE 32 tile's second half may lie past `rows`.
        const bool live = TILE == 64 || n0 < rows;
        const int8_lane at(lane);
        const bool second = (sg % 2u) != 0;
        float f[2][16];
        if (live) {
            if (second)
                gemm_int8_products<U>(in, up, up_scratch, m_rows, rows, k, m0, n0, lane, f);
            else
                gemm_int8_products<G>(in, gate, gate_scratch, m_rows, rows, k, m0, n0, lane, f);
        }
        threadgroup float *slot = exchange + (half_tile * 32u + lane) * 32u;
        if (live && !second) {
            PROJECTION_UNROLL
            for (uint e = 0; e < 32; ++e)
                slot[e] = f[e >> 4][e & 15u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live || !second)
            return;
        PROJECTION_UNROLL
        for (uint i = 0; i < 2; ++i) {
            PROJECTION_UNROLL
            for (uint e = 0; e < 16; ++e) {
                const uint m = m0 + int8_operand_row(at, e);
                if (m < m_rows)
                    out.store_pair(m, n0 + int8_weight_row(at, i, e), slot[16u * i + e], f[i][e]);
            }
        }
        return;
    }
#endif
    if constexpr (TILE == 64) {
        gemm_paired<G, U, 64, 64>(in, out, gate, up, m_rows, rows, k, tm, tn, shared, sg, lane);
    } else {
        gemm_paired_halves<G, U>(in, out, gate, up, m_rows, rows, k, tm, tn, shared, sg, lane);
    }
}

} // namespace projection
