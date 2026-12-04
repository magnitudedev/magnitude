// The bodies of the `dense` projection's forms for CUDA (`dense.seismic`),
// once for every entry that projects: an entry's kernel states its prologue
// (the rows it projects), its epilogue and its weights, and runs the form its
// launch names here. A projection is `paired` (two weights, `W0` and `W1`,
// one activation row serves, combined by the epilogue), `single` (one
// weight, `W0`) or `segmented` (below).
//
// The includer defines, before including this file:
//   KERNEL_W0 (and KERNEL_W1)   its weight slots, as `projection.cuh` takes them;
//   Pro                         its prologue type (`projection::Rms`,
//                               `Plain`, under `Operands` for NVFP4 weights);
//   PROJECTION_M, _K, _N, _G    the rows, the columns, each weight's rows (K a
//                               constant) and the groups of its weight (1
//                               where it has none): group g projects its own
//                               columns of the rows by its own N weight rows
//                               into its own N columns, at grid z, the forms
//                               that stage whole rows running only G = 1;
//   PROJECTION_ROWS             the prologue value (the rows as given);
//   PROJECTION_EPILOGUE         the epilogue value;
//   PROJECTION_WEIGHTS          `wa, wb` (`wb` is `projection::NoWeight{}`
//                               where single), the weights at their rows;
//   PROJECTION_WA, _WB          their types; PROJECTION_WEIGHT_TYPES (a
//                               `Types<..>`, a segment set's `Weights`) the
//                               weights whose operands the GEMMs take;
//   PROJECTION_INT8             `projection::int8_path<INT8, ...>()`'s
//                               admitted list: each weight's `form(W, INT8)`;
//   PROJECTION_PLACE, _PLACE_STRIDE
//                               the rows a GEMM reads in place when nothing
//                               stages them (the staging itself, K apart,
//                               where the prologue always does);
//   PROJECTION_STAGING, _GROUPS, _PARTIALS
//                               the scratch the projection declares.
// An entry whose weights take NVFP4 operands or whose prologue forms its rows
// declares the stage launch's output in `staged`.
//
// A plane set (`planes.cuh`) takes the stage launch at every row count and
// the `planes` form; its includer defines PROJECTION_M, _K, _N, _ROWS and
// _EPILOGUE as above, and
//   PROJECTION_PLANES_STAGED    the rows the stage launch forms and the
//                               `planes` launch reads (K apart), as an
//                               `element::Out<Act>` (scratch, or a result);
//   PROJECTION_PLANES_VIEW      the view its rows are projected onto;
//   PROJECTION_PLANES_FORMATION what its stage launch forms beside the rows.

#pragma once
#include "projection.cuh"
#include "planes.cuh"

namespace projection {
namespace op {

// Whether a GEMM reads its rows from the staging launch: the int8 and
// materialized operand paths always do, and so does a prologue that forms
// its rows. A function, not a class's constant (see `int8_path`).
template <class Pro, bool S8, class Operands> __host__ __device__ constexpr bool staged_rows() {
    return S8 || Operands::MATERIALIZE || Pro::STAGED;
}

// Tile-packed factors are loaded coalesced per superblock without shared staging.
template <int STAGING, class Shape, u64 K, class WA, class WB> __host__ __device__ constexpr u64 gemv_staged_bytes() {
    return 0;
}

// The launch's grid where it states it (RESIDENCY 1 or 2), else 0.
template <int KSPLIT, int RESIDENCY, u64 N> __host__ __device__ constexpr u64 gemv_stated_grid() {
    return RESIDENCY == 0 ? 0 : gemv_grid<GemvShape<8, 1, KSPLIT, 1>>(N);
}

// The launch's blocks per SM, which its launch bounds admit.
template <int KSPLIT, int RESIDENCY, u64 N, class WA, class WB, bool S8 = false> __host__ __device__ constexpr int gemv_blocks() {
    using Shape = GemvShape<8, 1, KSPLIT, 1>;
    return gemv_min_blocks<Shape, WA, WB, gemv_stated_grid<KSPLIT, RESIDENCY, N>(), RESIDENCY, S8>();
}

// The GEMV's rows once the previous launch is done: at M = 1 the block's
// (block-collective, `shared_row`, or with S8 (INT8 = 1) `shared_s8_row`),
// else the prologue's or stage launch's (with S8 `staged` codes and `groups`).
template <bool S8, bool ENTRIES, u64 K, class Pro>
__device__ __forceinline__ auto gemv_one_row_after_dependency(const Pro &pro) {
    if constexpr (S8)
        return shared_s8_row_after_dependency<ENTRIES>(pro, K);
    else
        return shared_row_after_dependency(pro, K);
}
template <bool S8, u64 K, class Pro>
__device__ __forceinline__ auto gemv_rows_after_dependency(const Pro &pro, const u8 *staged, const void *groups) {
    if constexpr (S8)
        return s8_rows_after_dependency(staged, groups, K);
    else
        return source_after_dependency(pro, K, staged);
}

// The GEMV over NB column blocks of 8 rows, a launch of GRID blocks (0: not
// stated, `GemvResidency`). Every warp runs it, a group past the rows
// included: the block first stages its weights' grid points (`stage_points`),
// then once the warps' first weight loads are in flight it waits for the
// previous launch, and reads its rows (`gemv_rows_after_dependency`).
template <int NB, int KSPLIT, int STAGING, u64 GRID, int RESIDENCY, u64 K, bool S8, class Pro, class WA, class WB,
          class Epi>
__device__ __forceinline__ void gemv(const Pro &pro, const u8 *staged, const void *groups, u32 M, u64 N,
                                     const WA &wa, const WB &wb, const Epi &epi) {
    using Shape = GemvShape<8, 1, KSPLIT, NB>;
    using Readers = typename GemvPointReaders<S8, WA, WB>::type;
    using Points = typename PointsOf<Readers>::type;
    __shared__ GemvShared<Shape, typename GemvSource<Pro>::type, gemv_staged_bytes<STAGING, Shape, K, WA, WB>(),
                          Points>
        shared;
    stage_points(Readers{});
    if constexpr (NB == 1)
        if (M == 1) {
            constexpr bool ENTRIES = s8_entries<S8, WA, WB>();
            gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, gemv_one_row_after_dependency<S8, ENTRIES, K>(pro), 1u,
                                                       K / 64, Shape::tile_group(), N, wa, wb, epi);
            return;
        }
    gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, gemv_rows_after_dependency<S8, K>(pro, staged, groups), M,
                                               K / 64, Shape::tile_group(), N, wa, wb, epi);
}

// The stage launch's row: the prologue's rows for the GEMV above (M <= 16),
// or the operands the matrix bands read (int8 rows in the GEMV's order,
// GEMV_ENTRIES, or the GEMM's, GEMM_ENTRIES). Under MIXED_S8 (segmented
// projections with both INT8-admitted and 16-bit segments), both 16-bit and
// s8 rows are staged in one pass.
template <bool S8, bool GEMV_ENTRIES, bool GEMM_ENTRIES, class Operands, bool MIXED_S8 = false,
          bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage(const Pro &pro, u32 M, u64 K, u8 *staged, void *groups) {
    seismic_dependency_start();
    stage_projection_row<S8, GEMV_ENTRIES, GEMM_ENTRIES, Operands, MIXED_S8, GROUP64>(pro, blockIdx.x, M, K, staged,
                                                                                      groups);
}

// One GEMM block: K share `part` of `parts` of a single weight (published as
// partials when split, which `finalize` sums), or both weights of a pair
// whole.
template <class Shape, bool S8, bool ENTRIES, class Operands, bool GROUP64 = false, class WA, class WB, class Epi>
__device__ __forceinline__ void gemm(u8 *shared, const u8 *rows, u64 stride, const void *groups, u32 M, u64 K, u64 N,
                                     const WA &wa, const WB &wb, const Epi &epi, float *partials, u64 part,
                                     u64 parts) {
    seismic_dependency_start();
    using ActiveShape = projection::GemmActiveShape<Shape, WA, WB, S8, Operands>;
    const u64 column = gemm_column<ActiveShape>();
    if (column < gemm_columns(N)) {
        if constexpr (Same<WB, NoWeight>::value)
            gemm_run_split<ActiveShape, S8, ENTRIES, Operands, GROUP64>(shared, rows, stride, groups, M, K, column, N,
                                                                        wa, epi, partials, part, parts);
        else
            gemm_run<ActiveShape, S8, ENTRIES, Operands, GROUP64>(shared, rows, stride, groups, M, K, column, N, wa, wb,
                                                                  epi);
    }
}

// The finalize launch of a split GEMM (SPLIT shares): each element summed
// over the K shares in part order, into the epilogue.
template <class Epi>
__device__ __forceinline__ void finalize(const float *partials, u64 parts, u32 M, u64 N, const Epi &epi) {
    seismic_dependency_start();
    split_finalize<1>(partials, parts, M, N, [&](unsigned m, unsigned long long n, float value, float) {
        epi(m, n, value, 0.0f);
    });
}


// ---------------------------------------------------------------------------
// The `segmented` variant: one to four segments, each of one weight or of a
// served pair (two weights of the same rows one activation row serves,
// combined by the segment's epilogue), projecting the rows into its own
// columns of the result, in order, grouped as the declaration groups them
// (`declared_served`). The includer names its `Segments` as a `SegmentSet`
// and builds it (`PROJECTION_SEGMENTS`) as `{rows, {weights},
// {epilogues}}`: `rows[COUNT]`, the weights in segment order
// (`packets::W0..`) and one epilogue a segment (their types may differ).

// A segment set is built of exactly what its segments have: `Members` take
// exactly one value for each of their types and `Rows` exactly COUNT, so an
// initializer that omits or adds a weight, an epilogue or a segment's rows does
// not compile.
template <class... Ts> struct Members {
    __host__ __device__ constexpr Members() {}
};
template <class T, class... Ts> struct Members<T, Ts...> {
    T head;
    Members<Ts...> tail;
    __host__ __device__ constexpr Members(T first, Ts... rest) : head(first), tail(rest...) {}
};
template <int I, class T, class... Ts> __host__ __device__ constexpr const auto &member(const Members<T, Ts...> &m) {
    if constexpr (I == 0)
        return m.head;
    else
        return member<I - 1>(m.tail);
}

template <int COUNT> struct Rows {
    unsigned long long value[COUNT];
    template <class... Is>
    __host__ __device__ constexpr Rows(Is... rows) : value{static_cast<unsigned long long>(rows)...} {
        static_assert(sizeof...(Is) == COUNT, "a segment set takes the rows of each of its segments");
    }
    __host__ __device__ constexpr unsigned long long operator[](int segment) const { return value[segment]; }
};

using projection::Types;

template <int I, class List> struct TypeAt;
template <class T, class... Ts> struct TypeAt<0, Types<T, Ts...>> {
    using type = T;
};
template <int I, class T, class... Ts> struct TypeAt<I, Types<T, Ts...>> {
    using type = typename TypeAt<I - 1, Types<Ts...>>::type;
};

// The mask of the segments with no rows, from the row counts an entry gives its
// segment set (static dimensions: a count that is not known when the kernel is
// formed does not compile). The entry builds `EMPTY_` from the very counts it
// builds its set with, so the two cannot disagree.
template <class... Is> __host__ __device__ constexpr int empty_mask(Is... rows) {
    const u64 counts[] = {static_cast<u64>(rows)...};
    int mask = 0;
    for (int i = 0; i < static_cast<int>(sizeof...(Is)); ++i)
        mask |= counts[i] == 0 ? 1 << i : 0;
    return mask;
}

#if SEISMIC_PROJECTION_SEGMENTS
// The weights segment `segment` serves, as the declaration groups them
// (`project .. segmented`): the ABI prefix's, one or two, none past the last.
// No kernel states its grouping.
__host__ __device__ constexpr int declared_served(int segment) {
    return segment == 0   ? SEISMIC_SEGMENT_WEIGHTS_0
           : segment == 1 ? SEISMIC_SEGMENT_WEIGHTS_1
           : segment == 2 ? SEISMIC_SEGMENT_WEIGHTS_2
           : segment == 3 ? SEISMIC_SEGMENT_WEIGHTS_3
           : segment == 4 ? SEISMIC_SEGMENT_WEIGHTS_4
           : segment == 5 ? SEISMIC_SEGMENT_WEIGHTS_5
           : segment == 6 ? SEISMIC_SEGMENT_WEIGHTS_6
                          : SEISMIC_SEGMENT_WEIGHTS_7;
}

template <int I> struct SegmentIndex {
    static constexpr int value = I;
};

// The segments of a projection: one epilogue each (`Os`), serving the weights
// of `Ws` in segment order as the declaration groups them (`declared_served`),
// and ZEROES: 1 where a call may zero segments 0 and 1, which share an epilogue
// type, and EMPTY_: the segments with no rows (`empty_mask`; none by default).
template <int ZEROES_, class Ws, class Os, int EMPTY_ = 0> struct SegmentSet;
template <int ZEROES_, class... Ws, class... Os, int EMPTY_>
struct SegmentSet<ZEROES_, Types<Ws...>, Types<Os...>, EMPTY_> {
    enum { COUNT = sizeof...(Os), ZEROES = ZEROES_ };
    static_assert(COUNT == SEISMIC_PROJECTION_SEGMENTS, "a segment set has an epilogue for each declared segment");
    static_assert(sizeof...(Ws) == declared_served(0) + declared_served(1) + declared_served(2) + declared_served(3) +
                                       declared_served(4) + declared_served(5) + declared_served(6) +
                                       declared_served(7),
                  "a segment set holds the weights its declared segments serve");
    using Weights = Types<Ws...>;
    __host__ __device__ static constexpr int served(int segment) { return declared_served(segment); }
    // Whether segment `segment` has no rows, known when the kernel is formed:
    // its body is not compiled, as nothing can reach it.
    __host__ __device__ static constexpr bool empty(int segment) { return (EMPTY_ >> segment) & 1; }
    Rows<COUNT> rows;
    Members<Ws...> w;
    Members<Os...> o;
    __host__ __device__ constexpr SegmentSet(Rows<COUNT> r, Members<Ws...> weights, Members<Os...> epilogues)
        : rows(r), w(weights), o(epilogues) {}
};
#endif

template <unsigned OPERAND, class List> struct OperandsOf;
template <unsigned OPERAND, class... Ws> struct OperandsOf<OPERAND, Types<Ws...>> {
    using type = projection::GemmOperandsOf<OPERAND, Ws...>;
};

template <int STAGING, class Shape, u64 K, class List> struct StagingOf;
template <int STAGING, class Shape, u64 K, class... Ws> struct StagingOf<STAGING, Shape, K, Types<Ws...>> {
    __host__ __device__ static constexpr u64 bytes() { return 0; }
};

template <int I, class Segments> __device__ __forceinline__ const auto &weight_of(const Segments &s) {
    return member<I>(s.w);
}

// The first weight (in segment order) of segment I.
template <class Segments, int I> __host__ __device__ constexpr int first_weight() {
    int at = 0;
    for (int segment = 0; segment < I; ++segment)
        at += Segments::served(segment);
    return at;
}

template <int I, class Segments> __device__ __forceinline__ const auto &out_of(const Segments &s) {
    return member<I>(s.o);
}

// Zeroes the results of segment `segment` (0 or 1) in a block of rows and
// columns. Its rows and result are selected by value: indexing `Segments` at
// a runtime segment would place all of it, weights included, in local
// memory, written by every thread of every launch.
template <class Segments>
__device__ __forceinline__ void zero_segment(const Segments &s, int segment, unsigned M, unsigned row_start,
                                             unsigned row_count, u64 column_start, unsigned column_count,
                                             unsigned tid, unsigned threads) {
    const auto out = segment == 0 ? member<0>(s.o) : member<1>(s.o);
    const u64 columns = segment == 0 ? s.rows[0] : s.rows[1];
    for (unsigned item = tid; item < row_count * column_count; item += threads) {
        const unsigned row = row_start + item / column_count;
        const u64 column = column_start + item % column_count;
        if (row < M && column < columns)
            out(row, column, 0.0f, 0.0f);
    }
}

// The stated grid of a segmented GEMV launch (`RESIDENCY` 1 or 2), else 0.
template <int KSPLIT, int RESIDENCY, class... Is>
__host__ __device__ constexpr u64 gemv_segmented_stated_grid(Is... rows) {
    if constexpr (RESIDENCY == 0) {
        return 0;
    } else {
        const u64 counts[] = {static_cast<u64>(rows)...};
        u64 total = 0;
        for (int i = 0; i < static_cast<int>(sizeof...(Is)); ++i)
            total += gemv_grid<GemvShape<8, 1, KSPLIT, 1>>(counts[i]);
        return total;
    }
}

template <class Shape, class Segments, u64 GRID, int RESIDENCY, bool S8 = false, int I = 0>
__host__ __device__ constexpr int gemv_segmented_min_blocks() {
    if constexpr (I >= Segments::COUNT) {
        return 1;
    } else {
        constexpr int rest = gemv_segmented_min_blocks<Shape, Segments, GRID, RESIDENCY, S8, I + 1>();
        if constexpr (Segments::empty(I)) {
            return rest;
        } else {
            constexpr int A = first_weight<Segments, I>();
            using WA = typename TypeAt<A, typename Segments::Weights>::type;
            using WB = typename element::Select<
                Segments::served(I) == 2,
                typename TypeAt<(Segments::served(I) == 2 ? A + 1 : A), typename Segments::Weights>::type,
                NoWeight>::type;
            constexpr int cur = gemv_min_blocks<Shape, WA, WB, GRID, RESIDENCY, S8>();
            return cur > rest ? cur : rest;
        }
    }
}

// The launch's blocks per SM for a segmented GEMV, which its launch bounds admit.
template <int KSPLIT, int RESIDENCY, class Segments, u64 GRID, bool S8 = false>
__host__ __device__ constexpr int gemv_segmented_blocks() {
    using Shape = GemvShape<8, 1, KSPLIT, 1>;
    return gemv_segmented_min_blocks<Shape, Segments, GRID, RESIDENCY, S8>();
}

// One segment's GEMV warp group, over its weight or served pair.
template <int I, class Shape, u64 GRID, int RESIDENCY, class Ready, class Segments, class Shared>
__device__ __forceinline__ void gemv_segment_of(Shared &shared, const Ready &x, u32 M, u64 kblocks, u64 group,
                                                const Segments &s) {
    constexpr int A = first_weight<Segments, I>();
    if constexpr (Segments::served(I) == 2)
        gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, x, M, kblocks, group, s.rows[I], weight_of<A>(s),
                                                   weight_of<A + 1>(s), out_of<I>(s));
    else
        gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, x, M, kblocks, group, s.rows[I], weight_of<A>(s),
                                                   NoWeight{}, out_of<I>(s));
}

template <int I, class Shape, u64 GRID, int RESIDENCY, class Ready, class Segments, class Shared>
__device__ __forceinline__ bool gemv_segmented_dispatch(Shared &shared, const Ready &x, u32 M, u64 kblocks, u64 group,
                                                        int segment, const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                gemv_segment_of<I, Shape, GRID, RESIDENCY>(shared, x, M, kblocks, group, s);
            return true;
        }
        return gemv_segmented_dispatch<I + 1, Shape, GRID, RESIDENCY>(shared, x, M, kblocks, group, segment, s);
    }
    return false;
}

// The segmented GEMV's warp over its source `x` (block-collective at M = 1),
// a group past the last segment included, which has no rows.
template <class Shape, u64 GRID, int RESIDENCY, class Ready, class Segments, class Shared>
__device__ __forceinline__ void gemv_segmented_from(Shared &shared, const Ready &x, u32 M, u64 kblocks, u64 group,
                                                    int segment, const Segments &s, unsigned zero) {
    constexpr int LAST = Segments::COUNT - 1;
    constexpr int LAST_WEIGHT = first_weight<Segments, LAST>() + Segments::served(LAST) - 1;
    if constexpr (Segments::ZEROES) if (zero != 0 && segment < 2) {
        const auto zeroed = [&] {
            const auto source = x();
            zero_segment(s, segment, M, 0, M, group * Shape::TPW * 16, Shape::TPW * 16,
                         threadIdx.x % (32 * Shape::KSPLIT), 32 * Shape::KSPLIT);
            return source;
        };
        gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, zeroed, M, kblocks, 0, 0, weight_of<LAST_WEIGHT>(s),
                                                   NoWeight{}, out_of<LAST>(s));
        return;
    }
    if (!gemv_segmented_dispatch<0, Shape, GRID, RESIDENCY>(shared, x, M, kblocks, group, segment, s)) {
        gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, x, M, kblocks, 0, 0, weight_of<LAST_WEIGHT>(s), NoWeight{},
                                                   out_of<LAST>(s));
    }
}

// The segmented GEMV over NB column blocks of 8 rows. With `zero` != 0 the
// results of segments 0 and 1 are zeros: their groups store them and are
// otherwise past the last segment. It reads its rows as `gemv` does.
template <int NB, int KSPLIT, int STAGING, u64 GRID, int RESIDENCY, u64 K, bool S8, class Weights, class Pro,
          class Segments>
__device__ __forceinline__ void gemv_segmented(const Pro &pro, const u8 *staged, const void *rows, u32 M,
                                               const Segments &s, unsigned zero) {
    using Shape = GemvShape<8, 1, KSPLIT, NB>;
    using Points = typename PointsOf<Weights>::type;
    __shared__ GemvShared<Shape, typename GemvSource<Pro>::type, StagingOf<STAGING, Shape, K, Weights>::bytes(), Points>
        shared;
    stage_points(Weights{});
    const u64 kblocks = K / 64;
    u64 group = Shape::tile_group();
    u64 groups[Segments::COUNT];
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i)
        groups[i] = gemv_segment_groups<Shape>(s.rows[i]);
    const int segment = locate_segment(group, groups);
    if constexpr (NB == 1)
        if (M == 1) {
            constexpr bool ENTRIES = s8_entries_of<S8>(Weights{});
            gemv_segmented_from<Shape, GRID, RESIDENCY>(shared, gemv_one_row_after_dependency<S8, ENTRIES, K>(pro), 1u,
                                                        kblocks, group, segment, s, zero);
            return;
        }
    gemv_segmented_from<Shape, GRID, RESIDENCY>(shared, gemv_rows_after_dependency<S8, K>(pro, staged, rows), M,
                                                kblocks, group, segment, s, zero);
}

// Per-weight INT8 admission flags for segmented projections, enabling
// INT8-admitted segments to run on the s8 IMMA path while non-INT8 segments
// (e.g. BF16 alpha/beta in gated_delta_project) stay on the 16-bit path.
template <bool... ADMITTED> struct Int8Flags {
    static constexpr bool values[sizeof...(ADMITTED)] = {ADMITTED...};
    __host__ __device__ static constexpr bool at(int i) { return values[i]; }
};
struct AllInt8Flags {
    __host__ __device__ static constexpr bool at(int) { return true; }
};

template <class Segments, class Flags, int I> __host__ __device__ constexpr bool segment_int8() {
    if constexpr (Segments::empty(I))
        return false;
    else if constexpr (Segments::served(I) == 2)
        return Flags::at(first_weight<Segments, I>()) && Flags::at(first_weight<Segments, I>() + 1);
    else
        return Flags::at(first_weight<Segments, I>());
}

template <class Segments, class Flags, int I = 0> __host__ __device__ constexpr bool segments_has_non_int8() {
    if constexpr (I >= Segments::COUNT)
        return false;
    else
        return (!Segments::empty(I) && !segment_int8<Segments, Flags, I>()) ||
               segments_has_non_int8<Segments, Flags, I + 1>();
}

// One segment's GEMM block, over its weight or served pair.
template <int I, class Shape, bool S8, bool ENTRIES, class Operands, class Flags, bool GROUP64 = false, class Segments>
__device__ __forceinline__ void gemm_segment_of(u8 *shared, const u8 *rows, u64 row_stride, const u8 *s8_rows,
                                                const void *groups, u32 M, u64 K, u64 column, const Segments &s) {
    constexpr int A = first_weight<Segments, I>();
    constexpr bool SEG_S8 = S8 && segment_int8<Segments, Flags, I>();
    constexpr bool SEG_ENTRIES = SEG_S8 && ENTRIES;
    constexpr bool SEG_GROUP64 = SEG_S8 && GROUP64;
    const u8 *src = SEG_S8 ? s8_rows : rows;
    const u64 stride = SEG_S8 ? K : row_stride;
    if constexpr (Segments::served(I) == 2)
        gemm_run<Shape, SEG_S8, SEG_ENTRIES, Operands, SEG_GROUP64>(shared, src, stride, groups, M, K, column,
                                                                    s.rows[I], weight_of<A>(s), weight_of<A + 1>(s),
                                                                    out_of<I>(s));
    else
        gemm_run<Shape, SEG_S8, SEG_ENTRIES, Operands, SEG_GROUP64>(shared, src, stride, groups, M, K, column,
                                                                    s.rows[I], weight_of<A>(s), NoWeight{},
                                                                    out_of<I>(s));
}

template <int I, class Shape, bool S8, bool ENTRIES, class Operands, class Flags, bool GROUP64 = false, class Segments>
__device__ __forceinline__ void gemm_segmented_dispatch(u8 *shared, const u8 *rows, u64 row_stride, const u8 *s8_rows,
                                                        const void *groups, u32 M, u64 K, u64 column, int segment,
                                                        const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                gemm_segment_of<I, Shape, S8, ENTRIES, Operands, Flags, GROUP64>(shared, rows, row_stride, s8_rows,
                                                                                 groups, M, K, column, s);
            return;
        }
        gemm_segmented_dispatch<I + 1, Shape, S8, ENTRIES, Operands, Flags, GROUP64>(shared, rows, row_stride, s8_rows,
                                                                                     groups, M, K, column, segment, s);
    }
}

template <class Segments, int I = 0> __host__ __device__ constexpr bool segments_all_dense16() {
    if constexpr (I >= Segments::COUNT) {
        return true;
    } else if constexpr (Segments::empty(I)) {
        return segments_all_dense16<Segments, I + 1>();
    } else if constexpr (Segments::served(I) != 1) {
        return false;
    } else {
        using WA = typename TypeAt<first_weight<Segments, I>(), typename Segments::Weights>::type;
        return projection::IsDense16<WA>::value && segments_all_dense16<Segments, I + 1>();
    }
}

// Resolve the physical tile schedule shared across all segments of `Segments`
// before computing `gemm_column`, `gemm_band`, or `zero_segment`.
template <class Shape, bool S8, class Operands, class Segments> struct SegmentedActiveShapeHelper {
    static constexpr bool DENSE64 =
        Shape::DENSE_MODE == 2 && !S8 && segments_all_dense16<Segments>() && Shape::WARPS == 8 && Shape::BM >= 32;
    using type = typename projection::SelectType<
        DENSE64,
        projection::GemmShape<64, 2, 4, Shape::STAGES, Shape::ORDERED, Shape::ROTATE, Shape::SPAN>,
        projection::DenseModeShape<Shape, (Shape::DENSE_MODE == 1)>>::type;
};
template <class Shape, bool S8, class Operands, class Segments>
using SegmentedActiveShape = typename SegmentedActiveShapeHelper<Shape, S8, Operands, Segments>::type;

// The segmented GEMM of one row band over the staged (or plain in-place) rows:
// block column `gemm_column` of the segments in order.
template <class Shape, bool S8, bool ENTRIES, class Operands, class Flags = AllInt8Flags, bool GROUP64 = false,
          class Segments>
__device__ __forceinline__ void gemm_segmented(u8 *shared, const u8 *rows, const void *groups, u32 M, u64 K,
                                               const Segments &s, unsigned zero, const u8 *s8_rows = nullptr,
                                               u64 row_stride = 0) {
    seismic_dependency_start();
    using ActiveShape = SegmentedActiveShape<Shape, S8, Operands, Segments>;
    const u8 *s8_src = s8_rows != nullptr ? s8_rows : rows;
    const u64 stride = row_stride != 0 ? row_stride : K;
    u64 column = gemm_column<ActiveShape>();
    u64 columns[Segments::COUNT];
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i)
        columns[i] = gemm_columns(s.rows[i]);
    const int segment = locate_segment(column, columns);
    if constexpr (Segments::ZEROES) if (zero != 0 && segment < 2) {
        zero_segment(s, segment, M, gemm_band<ActiveShape>() * (u32)ActiveShape::BM, (u32)ActiveShape::BM,
                     column * 128, 128, threadIdx.x, ActiveShape::THREADS);
        return;
    }
    gemm_segmented_dispatch<0, ActiveShape, S8, ENTRIES, Operands, Flags, GROUP64>(shared, rows, stride, s8_src, groups,
                                                                                   M, K, column, segment, s);
}

// One unpaired segment's split-K GEMM block into `partials` at `offset` among
// the segments' `total_cols` columns.
template <int I, class Shape, bool S8, bool ENTRIES, class Operands, class Segments>
__device__ __forceinline__ void gemm_segment_split_of(u8 *shared, const u8 *rows, const void *groups, u32 M, u64 K,
                                                      u64 column, const Segments &s, float *partials, u64 total_cols,
                                                      u64 offset, u64 part, u64 parts) {
    static_assert(Segments::served(I) == 1, "split segmented GEMM segments are unpaired");
    constexpr int A = first_weight<Segments, I>();
    gemm_run<Shape, S8, ENTRIES, Operands>(shared, rows, K, groups, M, K, column, s.rows[I], weight_of<A>(s),
                                           NoWeight{}, PartialStore<1>{partials, M, total_cols, offset, part}, part,
                                           parts);
}

template <int I, class Shape, bool S8, bool ENTRIES, class Operands, class Segments>
__device__ __forceinline__ void gemm_segmented_split_dispatch(u8 *shared, const u8 *rows, const void *groups, u32 M,
                                                              u64 K, u64 column, int segment, const Segments &s,
                                                              float *partials, u64 total_cols, const u64 *offsets,
                                                              u64 part, u64 parts) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                gemm_segment_split_of<I, Shape, S8, ENTRIES, Operands>(shared, rows, groups, M, K, column, s, partials,
                                                                       total_cols, offsets[I], part, parts);
            return;
        }
        gemm_segmented_split_dispatch<I + 1, Shape, S8, ENTRIES, Operands>(
            shared, rows, groups, M, K, column, segment, s, partials, total_cols, offsets, part, parts);
    }
}

// The segmented GEMM with optional split-K (`parts > 1`): when `parts == 1`,
// publishes directly through the segments' epilogues (`gemm_segmented`); when
// `parts > 1`, each K share writes its F32 partials for `finalize_segmented`.
template <class Shape, bool S8, bool ENTRIES, class Operands, class Segments>
__device__ __forceinline__ void gemm_segmented_split(u8 *shared, const u8 *rows, const void *groups, u32 M, u64 K,
                                                     const Segments &s, float *partials, u64 part, u64 parts,
                                                     unsigned zero) {
    using ActiveShape = SegmentedActiveShape<Shape, S8, Operands, Segments>;
    if (parts <= 1) {
        gemm_segmented<ActiveShape, S8, ENTRIES, Operands>(shared, rows, groups, M, K, s, zero);
        return;
    }
    seismic_dependency_start();
    u64 column = gemm_column<ActiveShape>();
    u64 columns[Segments::COUNT];
    u64 offsets[Segments::COUNT];
    u64 total_cols = 0;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i) {
        columns[i] = gemm_columns(s.rows[i]);
        offsets[i] = total_cols;
        total_cols += s.rows[i];
    }
    const int segment = locate_segment(column, columns);
    gemm_segmented_split_dispatch<0, ActiveShape, S8, ENTRIES, Operands>(
        shared, rows, groups, M, K, column, segment, s, partials, total_cols, offsets, part, parts);
}

template <int I, class Segments>
__device__ __forceinline__ void finalize_segmented_col(const Segments &s, unsigned m, u64 col, u64 offset, float value) {
    if constexpr (I < Segments::COUNT) {
        if constexpr (!Segments::empty(I)) {
            if (col < offset + s.rows[I]) {
                out_of<I>(s)(m, col - offset, value, 0.0f);
                return;
            }
            offset += s.rows[I];
        }
        finalize_segmented_col<I + 1>(s, m, col, offset, value);
    }
}

// The finalize launch of a split-K segmented GEMM: sums each element over the
// `parts` K shares in exact part order and hands it to its segment's epilogue.
template <class Segments>
__device__ __forceinline__ void finalize_segmented(const float *partials, u64 parts, u32 M, const Segments &s) {
    seismic_dependency_start();
    u64 total_cols = 0;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i)
        total_cols += s.rows[i];
    split_finalize<1>(partials, parts, M, total_cols, [&](unsigned m, unsigned long long col, float value, float) {
        finalize_segmented_col<0>(s, m, col, 0, value);
    });
}

#ifdef PROJECTION_PARTS
// Parts: a segmented projection whose K is PARTS parts of PART_K columns, each
// part's rows of their own (its own norm group), splits its GEMV along K by
// part. Block tile group g serves part g / per (`per` a part's tile groups
// over the segments) over its window of PART_K columns, into F32 partial
// sums: output n of row m from part p at partials[(m * PARTS + p) * outputs
// + n], `outputs` the segments' rows in order. The last block to arrive adds
// every output's parts in part order through the segments' epilogues. The
// segments are unpaired. The includer includes `lib/core/arrive.cuh` and
// defines PROJECTION_PARTS before including this file.

template <class W> __device__ __forceinline__ Window<W> window_of(const W &w, u64 superblock) {
    return Window<W>(w, superblock);
}

// One part's partial sums of the segments' outputs, from column `column`.
struct PartPartial {
    float *out;
    u64 row;
    u64 column;
    __device__ __forceinline__ void operator()(unsigned m, u64 n, float projected, float) const {
        out[m * row + column + n] = projected;
    }
};

// One segment's GEMV warp group over its weight's window of the part, from
// the part's `shared_row` at one row, else from its staged rows `rows`.
template <int I, class Shape, u64 GRID, int RESIDENCY, class Row, class Rows, class Segments, class Shared>
__device__ __forceinline__ void gemv_part_of(Shared &shared, const Row &row, const Rows &rows, u32 M, u64 kblocks,
                                             u64 group, u64 window, const PartPartial &partial, const Segments &s) {
    static_assert(Segments::served(I) == 1, "a parts projection's segments are unpaired");
    const auto weight = window_of(weight_of<first_weight<Segments, I>()>(s), window);
    if constexpr (Shape::NB == 1)
        if (M == 1) {
            gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, row, 1u, kblocks, group, s.rows[I], weight, NoWeight{},
                                                       partial);
            return;
        }
    gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, rows, M, kblocks, group, s.rows[I], weight, NoWeight{}, partial);
}

// Every output's parts, added in part order, through its segment's epilogue.
template <int I, class Segments>
__device__ __forceinline__ void store_part_sum(const Segments &s, unsigned m, u64 n, float sum) {
    out_of<I>(s)(m, n, sum, 0.0f);
}

template <int I, class Shape, u64 GRID, int RESIDENCY, class Row, class Rows, class Segments, class Shared>
__device__ __forceinline__ void gemv_parts_dispatch(Shared &shared, const Row &x, const Rows &xs, u32 M, u64 kblocks,
                                                    u64 group, u64 window, int segment, float *partials, u64 part_row,
                                                    u64 part_base, const u64 *firsts, const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                gemv_part_of<I, Shape, GRID, RESIDENCY>(shared, x, xs, M, kblocks, group, window,
                                                        PartPartial{partials, part_row, part_base + firsts[I]}, s);
            return;
        }
        gemv_parts_dispatch<I + 1, Shape, GRID, RESIDENCY>(shared, x, xs, M, kblocks, group, window, segment, partials,
                                                           part_row, part_base, firsts, s);
    }
}

template <int I, class Segments>
__device__ __forceinline__ void store_part_sum_dispatch(const Segments &s, int segment, unsigned m, u64 n, float sum) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                store_part_sum<I>(s, m, n, sum);
            return;
        }
        store_part_sum_dispatch<I + 1>(s, segment, m, n, sum);
    }
}

// The parts GEMV over NB column blocks of 8 rows, optionally sub-split along K
// (`subparts = gridDim.x / (PARTS * blocks_per_part)`) to saturate wide GPUs
// while preserving canonical part summation order and per-tile parallel
// reduction when `Shape::GROUPS == 1`.
template <int NB, int KSPLIT, int PARTS, u64 PART_K, class Part, u64 GRID = 0, int RESIDENCY = 1, class Row, class Rows,
          class Segments>
__device__ __forceinline__ void gemv_parts(const Row &row, const Rows &rows, float *partials, unsigned *arrivals, u32 M,
                                           const Segments &s) {
    using Shape = GemvShape<8, 1, KSPLIT, NB>;
    __shared__ GemvShared<Shape, typename GemvSource<Part>::type> shared;
    u64 extents[Segments::COUNT], groups[Segments::COUNT], firsts[Segments::COUNT];
    u64 outputs = 0, blocks_per_part = 0;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i) {
        extents[i] = s.rows[i];
        groups[i] = gemv_segment_groups<Shape>(s.rows[i]);
        firsts[i] = outputs;
        outputs += s.rows[i];
        blocks_per_part += (groups[i] + Shape::GROUPS - 1) / Shape::GROUPS;
    }
    const unsigned subparts = (unsigned)((u64)gridDim.x / ((u64)PARTS * blocks_per_part));
    const unsigned total_parts = (unsigned)PARTS * subparts;
    const u64 kblocks = (PART_K / (u64)subparts) / 64;
    const u64 block_in_part = (u64)blockIdx.x % blocks_per_part;
    const unsigned part = (unsigned)((u64)blockIdx.x / blocks_per_part);
    u64 group = block_in_part * Shape::GROUPS + Shape::group();
    const unsigned stream = part / subparts;
    const unsigned sub = part % subparts;
    const bool first = (sub == 0u) && (block_in_part == 0ull);
    const int segment = locate_segment(group, groups);
    const auto x = row(stream, first);
    const auto xs = rows(stream, sub, subparts);
    const u64 window = (u64)part * (kblocks / 4);
    gemv_parts_dispatch<0, Shape, GRID, RESIDENCY>(shared, x, xs, M, kblocks, group, window, segment, partials,
                                                   (u64)total_parts * outputs, (u64)part * outputs, firsts, s);
    __shared__ unsigned last;
    if constexpr (Shape::GROUPS == 1) {
        if (!arrive::last(arrivals + block_in_part, total_parts, &last))
            return;
        const u64 n0 = group * 16ull;
        const u64 n_end = min(extents[segment], n0 + 16ull);
        const u64 cols = n_end - n0;
        const u64 seg_base = firsts[segment];
        for (u64 item = threadIdx.x; item < (u64)M * cols; item += blockDim.x) {
            const unsigned m = (unsigned)(item / cols);
            const u64 n = n0 + (item % cols);
            float sum = 0.0f;
            for (unsigned p = 0; p < total_parts; ++p)
                sum += __ldcg(partials + ((u64)m * total_parts + p) * outputs + seg_base + n);
            store_part_sum_dispatch<0>(s, segment, m, n, sum);
        }
        return;
    }
    if (!arrive::last(arrivals, gridDim.x, &last))
        return;
    for (u64 item = threadIdx.x; item < M * outputs; item += blockDim.x) {
        const unsigned m = (unsigned)(item / outputs);
        u64 n = item % outputs;
        float sum = 0.0f;
        for (unsigned p = 0; p < total_parts; ++p)
            sum += __ldcg(partials + (m * total_parts + p) * outputs + n);
        store_part_sum_dispatch<0>(s, locate_segment(n, extents), m, n, sum);
    }
}
#endif

} // namespace op
} // namespace projection

// ---------------------------------------------------------------------------
// The launches' bodies. An entry writes each launch's kernel
// `entry_<launch>` under its forming guard, with the launch's code parameters
// (`dense.seismic`) as its template and `SEISMIC_KERNEL_PARAMS` as its
// arguments.

#if SEISMIC_PROJECTION_SEGMENTS
#define PROJECTION_S8 (projection::int8_path_any<INT8, PROJECTION_INT8>())
#define PROJECTION_INT8_FLAGS projection::op::Int8Flags<PROJECTION_INT8>
#define PROJECTION_MIXED_S8                                                                                        \
    (PROJECTION_S8 && projection::op::segments_has_non_int8<Segments, PROJECTION_INT8_FLAGS>())
#else
#define PROJECTION_S8 (projection::int8_path<INT8, PROJECTION_INT8>())
#define PROJECTION_MIXED_S8 false
#endif
// The order of the int8 rows the GEMV reads, its weights' own
// (`projection::s8_entries`), and the GEMM's (`projection::gemm_s8_entries`),
// in which the stage launch forms the GEMM's rows.
#define PROJECTION_S8_ENTRIES (projection::s8_entries_of<PROJECTION_S8>(PROJECTION_WEIGHT_TYPES{}))
#define PROJECTION_GEMM_ENTRIES (projection::gemm_s8_entries_of<PROJECTION_S8>(PROJECTION_WEIGHT_TYPES{}))
#define PROJECTION_OPERANDS typename projection::op::OperandsOf<OPERAND, PROJECTION_WEIGHT_TYPES>::type

// The group grid z names: literally 0 at G = 1, so every ungrouped address
// and split part compiles to its ungrouped form.
#define PROJECTION_GROUP(z) (PROJECTION_G == 1 ? 0u : (unsigned)(z))

// `stage`: the rows each GEMM reads (group 0's, the forms that stage whole
// rows run only G = 1), from the entry's prologue, or from the rows `ROWS`
// where the rows are `staged` (formed from a source of their own).
#define PROJECTION_STAGE_OF(ROWS)                                                                                  \
    projection::op::stage<PROJECTION_S8, PROJECTION_S8_ENTRIES, PROJECTION_GEMM_ENTRIES, PROJECTION_OPERANDS,      \
                          PROJECTION_MIXED_S8, (K64 != 0u)>(ROWS, PROJECTION_M, PROJECTION_K, PROJECTION_STAGING,  \
                                                            PROJECTION_GROUPS)
#define PROJECTION_STAGE PROJECTION_STAGE_OF(PROJECTION_ROWS(0u))

// A GEMV launch over NB column blocks, group g at grid z (its kernel states
// `__launch_bounds__(256, PROJECTION_GEMV_BLOCKS(KSPLIT, RESIDENCY))` itself,
// which the checker reads).
#define PROJECTION_GEMV_BLOCKS(KSPLIT, RESIDENCY)                                                                  \
    (projection::op::gemv_blocks<KSPLIT, RESIDENCY, PROJECTION_N, PROJECTION_WA, PROJECTION_WB, false>())
#define PROJECTION_GEMV(NB, KSPLIT, STAGING, GRID, RESIDENCY)                                                      \
    do {                                                                                                           \
        const unsigned group_ = PROJECTION_GROUP(blockIdx.z);                                                      \
        projection::op::gemv<NB, KSPLIT, STAGING, GRID, RESIDENCY, PROJECTION_K, false>(                           \
            PROJECTION_ROWS(group_), PROJECTION_STAGING, PROJECTION_GROUPS, (unsigned)PROJECTION_M, PROJECTION_N,  \
            PROJECTION_WEIGHTS(group_), PROJECTION_EPILOGUE(group_));                                              \
    } while (0)
#define PROJECTION_GEMV_GRID(KSPLIT, RESIDENCY)                                                                    \
    (projection::op::gemv_stated_grid<KSPLIT, RESIDENCY, PROJECTION_N>())

// A GEMM launch at grid z = group * splits + part: rows from the stage
// launch, or in place.
#define PROJECTION_GEMM(SHAPE, OPERANDS_)                                                                          \
    do {                                                                                                           \
        constexpr bool S8 = PROJECTION_S8;                                                                         \
        constexpr bool STAGED = projection::op::staged_rows<Pro, S8, OPERANDS_>();                                 \
        using ActiveShape_ = projection::DenseModeShape<SHAPE, (INT8 == 0 && !S8)>;                                \
        extern __shared__ uint4 dynamic_shared[];                                                                  \
        const unsigned splits_ = gridDim.z / PROJECTION_G;                                                         \
        const unsigned group_ = PROJECTION_GROUP(blockIdx.z / splits_);                                            \
        projection::op::gemm<ActiveShape_, S8, PROJECTION_GEMM_ENTRIES, OPERANDS_, (K64 != 0u)>(                   \
            reinterpret_cast<projection::u8 *>(dynamic_shared),                                                    \
            STAGED ? PROJECTION_STAGING : PROJECTION_PLACE(group_),                                                \
            STAGED ? PROJECTION_K : PROJECTION_PLACE_STRIDE, PROJECTION_GROUPS, (unsigned)PROJECTION_M,            \
            PROJECTION_K, PROJECTION_N, PROJECTION_WEIGHTS(group_), PROJECTION_EPILOGUE(group_),                   \
            PROJECTION_PARTIALS(group_, splits_), blockIdx.z % splits_, splits_);                                  \
    } while (0)

#define PROJECTION_FINALIZE                                                                                        \
    do {                                                                                                           \
        const unsigned group_ = PROJECTION_GROUP(blockIdx.z);                                                      \
        projection::op::finalize(PROJECTION_PARTIALS(group_, SPLIT), SPLIT, PROJECTION_M, PROJECTION_N,            \
                                 PROJECTION_EPILOGUE(group_));                                                     \
    } while (0)

// A plane set's launches: `stage`, its rows (every row count), and `planes`,
// ROWS vocabulary rows a warp over the block's rows (grid y).
#define PROJECTION_PLANES_STAGE                                                                                    \
    projection::planes::stage(PROJECTION_ROWS(0u), PROJECTION_K, PROJECTION_PLANES_STAGED, PROJECTION_PLANES_FORMATION)
#define PROJECTION_PLANES(ROWS)                                                                                    \
    projection::planes::run<ROWS>(PROJECTION_PLANES_STAGED.stored(), (unsigned)PROJECTION_M, PROJECTION_N,        \
                                  PROJECTION_K,                                                                  \
                                  PROJECTION_PLANES_VIEW, PROJECTION_EPILOGUE(0u))

// A segmented projection's launches (`PROJECTION_SEGMENTS`: its `Segments`;
// `PROJECTION_ZERO`: nonzero where segments 0 and 1 are zeros for the call).
#define PROJECTION_SEGMENTED_GEMV_GRID(KSPLIT, RESIDENCY)                                                          \
    (projection::op::gemv_segmented_stated_grid<KSPLIT, RESIDENCY>(SEGMENT_ROWS))
#define PROJECTION_SEGMENTED_GEMV_BLOCKS(KSPLIT, RESIDENCY)                                                        \
    (projection::op::gemv_segmented_blocks<KSPLIT, RESIDENCY, Segments,                                            \
                                           PROJECTION_SEGMENTED_GEMV_GRID(KSPLIT, RESIDENCY), false>())
#define PROJECTION_SEGMENTED_GEMV(NB, KSPLIT, STAGING, GRID, RESIDENCY)                                            \
    projection::op::gemv_segmented<NB, KSPLIT, STAGING, GRID, RESIDENCY, PROJECTION_K, false,                      \
                                   PROJECTION_WEIGHT_TYPES>(                                                       \
        PROJECTION_ROWS(0u), PROJECTION_STAGING, PROJECTION_GROUPS, (unsigned)PROJECTION_M, PROJECTION_SEGMENTS,   \
        (unsigned)PROJECTION_ZERO)
#define PROJECTION_SEGMENTED_GEMM(SHAPE, OPERANDS_)                                                                \
    do {                                                                                                           \
        constexpr bool S8 = PROJECTION_S8;                                                                         \
        constexpr bool MIXED = PROJECTION_MIXED_S8;                                                                \
        using ActiveShape_ = projection::DenseModeShape<SHAPE, (INT8 == 0 && !S8)>;                                \
        extern __shared__ uint4 dynamic_shared[];                                                                  \
        const projection::u8 *staged_ = PROJECTION_STAGING;                                                        \
        const projection::u8 *s8_staged_ = MIXED ? staged_ + (projection::u64)PROJECTION_M * PROJECTION_K * 2      \
                                                 : staged_;                                                        \
        projection::op::gemm_segmented<ActiveShape_, S8, PROJECTION_GEMM_ENTRIES, OPERANDS_,                       \
                                       PROJECTION_INT8_FLAGS, (K64 != 0u)>(                                        \
            reinterpret_cast<projection::u8 *>(dynamic_shared), staged_, PROJECTION_GROUPS,                        \
            (unsigned)PROJECTION_M, PROJECTION_K, PROJECTION_SEGMENTS, (unsigned)PROJECTION_ZERO, s8_staged_,      \
            PROJECTION_K);                                                                                         \
    } while (0)
#define PROJECTION_SEGMENTED_PLAIN_GEMM(SHAPE, OPERANDS_)                                                          \
    do {                                                                                                           \
        constexpr bool S8 = PROJECTION_S8;                                                                         \
        constexpr bool MIXED = PROJECTION_MIXED_S8;                                                                \
        constexpr bool STAGED = projection::op::staged_rows<Pro, S8, OPERANDS_>();                                 \
        using ActiveShape_ = projection::DenseModeShape<SHAPE, (INT8 == 0 && !S8)>;                                \
        extern __shared__ uint4 dynamic_shared[];                                                                  \
        const projection::u8 *staged_ = PROJECTION_STAGING;                                                        \
        const projection::u8 *rows_ = STAGED ? staged_ : PROJECTION_PLACE(0u);                                     \
        const projection::u64 stride_ = STAGED ? PROJECTION_K : PROJECTION_PLACE_STRIDE;                           \
        const projection::u8 *s8_staged_ = MIXED ? staged_ + (projection::u64)PROJECTION_M * PROJECTION_K * 2      \
                                                 : staged_;                                                        \
        projection::op::gemm_segmented<ActiveShape_, S8, PROJECTION_GEMM_ENTRIES, OPERANDS_,                       \
                                       PROJECTION_INT8_FLAGS, (K64 != 0u)>(                                        \
            reinterpret_cast<projection::u8 *>(dynamic_shared), rows_, PROJECTION_GROUPS,                          \
            (unsigned)PROJECTION_M, PROJECTION_K, PROJECTION_SEGMENTS, (unsigned)PROJECTION_ZERO, s8_staged_,      \
            stride_);                                                                                              \
    } while (0)

// ---------------------------------------------------------------------------
// Reference-order (`ordered`) forms (`ordered_stage`, `ordered_gemv`,
// `ordered_gemm`): 8-lane dot products (`((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))`)
// matching the CPU reference order bit for bit.

namespace projection {
namespace op {

// Weight rows an ordered GEMV block owns (`OTILE` in `dense.seismic`): the
// smallest power of two in 1..=32 at least `ceil(ordered_rows / device.units)`,
// so ordered router tiles fit in one GPU wave instead of spilling a second wave
// behind `arrive::last`.
__host__ __device__ constexpr u32 ordered_tile_const(u64 ordered_rows) {
    const u64 x = (ordered_rows + (u64)SEISMIC_DEVICE_UNITS - 1ull) / (u64)SEISMIC_DEVICE_UNITS;
    if (x > 16ull)
        return 32u;
    if (x > 8ull)
        return 16u;
    if (x > 4ull)
        return 8u;
    if (x > 2ull)
        return 4u;
    if (x > 1ull)
        return 2u;
    return 1u;
}

__device__ __forceinline__ u32 ordered_tile(u32, u64 ordered_rows) {
    return ordered_tile_const(ordered_rows);
}

// Compile-time power-of-two chunk width in {128, 256, 512, 1024} such that
// `256 + 4 * ((MAXM + OT) * WIDTH + 8 * OT) <= 25856` bytes (keeps dynamic
// shared memory <= 25.2 KB so segmented launches with static `GemvShared`
// maintain 2+ blocks/SM).
__host__ __device__ constexpr u32 ordered_width(u32 maxm, u32 ot) {
    constexpr u32 BUDGET = 6400u;
    if ((maxm + ot) * 1024u + 8u * ot <= BUDGET)
        return 1024u;
    if ((maxm + ot) * 512u + 8u * ot <= BUDGET)
        return 512u;
    if ((maxm + ot) * 256u + 8u * ot <= BUDGET)
        return 256u;
    return 128u;
}

// One block of the ordered GEMV: `OT` weight rows (`local_tile * OT ..`), each
// owned by an 8-lane group whose lane u accumulates columns u, u + 8, ... in
// ascending order, combined by `ordered_combine8`. All 256 threads cooperate
// to stage compile-time power-of-two `WIDTH`-column chunks of formed
// activations and decoded weights (`row_packet8`) into dynamic shared memory
// in rounds of 4, eliminating runtime divisions and overlapping global memory
// latency while keeping each lane's accumulation order bit-identical.
template <bool PUBLISH, u32 MAXM, u32 OT, class Pro, class WA, class Epi, class PubOut>
__device__ __forceinline__ void ordered_gemv_block_rows(u8 *shared_raw, const Pro &pro, PubOut pub_out, u64 pub_s0,
                                                        u64 pub_s1, bool publish_rows, u32 M, u64 K, u64 N,
                                                        u64 local_tile, const WA &wa, const Epi &epi) {
    static_assert(OT >= 1u && OT <= 32u && (OT & (OT - 1u)) == 0u, "OT must be a power of two in 1..=32");
    constexpr u32 THREADS = 256u;
    constexpr u32 WIDTH = ordered_width(MAXM, OT);
    constexpr u32 WIDTH4 = WIDTH >> 2u;
    constexpr u32 PACKETS = WIDTH >> 5u;
    constexpr u32 PITCH = WIDTH + 8u;
    constexpr u32 ITEMS = OT * PACKETS * 8u;
    constexpr u32 ROUND_W = (ITEMS <= THREADS) ? 1u : ((ITEMS <= 2u * THREADS) ? 2u : 4u);
    constexpr u32 ROUND_X = 2u;
    require_dynamic_shared(256ull + 4ull * ((u64)(M + OT) * WIDTH + 8ull * OT));
    float *smem_inv = reinterpret_cast<float *>(shared_raw);
    float *smem_data = reinterpret_cast<float *>(shared_raw + 256);
    const u32 tid = threadIdx.x;
    const u32 group_id = tid / 8u;
    const u32 u = tid & 7u;
    pro.ordered_inverses(M, smem_inv, 0u, smem_data);
    float *smem_x = smem_data;
    float *smem_w = smem_data + M * WIDTH;
    const u64 tile_row = local_tile * OT;
    // When OT * MAXM <= 32, assign one 8-lane group per (weight row, batch row)
    // pair across the block's 32 groups so multi-row FMAs run in parallel with
    // bit-identical per-lane accumulation order and 1 accumulator register.
    constexpr bool SPLIT_M = (MAXM > 1u) && (OT * MAXM <= 32u);
    const u32 w_idx = SPLIT_M ? (group_id % OT) : group_id;
    const u32 r_idx = SPLIT_M ? (group_id / OT) : 0u;
    const u64 w_row = tile_row + w_idx;
    const bool computes = SPLIT_M ? (r_idx < M && w_row < N) : (group_id < OT && w_row < N);
    float acc[SPLIT_M ? 1u : MAXM];
#pragma unroll
    for (u32 r = 0; r < (SPLIT_M ? 1u : MAXM); ++r)
        acc[r] = 0.0f;
    for (u64 k0 = 0; k0 < K; k0 += WIDTH) {
        if (k0 + WIDTH <= K) {
            if constexpr (MAXM == 1u) {
                if (tid < WIDTH4) {
                    const u32 c = tid << 2u;
                    float vals[4];
                    if (pro.can_vec4(0u)) {
                        pro.ordered_at4(0u, k0 + c, smem_inv[0], vals);
                    } else {
#pragma unroll
                        for (u32 j = 0u; j < 4u; ++j)
                            vals[j] = pro.ordered_at(0u, k0 + c + j, smem_inv[0]);
                    }
                    *reinterpret_cast<float4 *>(smem_x + c) = make_float4(vals[0], vals[1], vals[2], vals[3]);
                    if constexpr (PUBLISH) {
                        if (publish_rows) {
                            if (pub_s1 == 1ull) {
                                pub_out.template put_span<4>(k0 + c, vals);
                            } else {
                                for (u32 j = 0u; j < 4u; ++j)
                                    pub_out.put((k0 + c + j) * pub_s1, vals[j]);
                            }
                        }
                    }
                }
            } else {
                const u32 total4 = M * WIDTH4;
                for (u32 base = 0; base < total4; base += ROUND_X * THREADS) {
                    float vals[ROUND_X][4];
#pragma unroll
                    for (u32 b = 0; b < ROUND_X; ++b) {
                        const u32 i = base + b * THREADS + tid;
                        if (i < total4) {
                            const u32 r = i / WIDTH4;
                            const u32 c = (i & (WIDTH4 - 1u)) << 2u;
                            if (pro.can_vec4(r)) {
                                pro.ordered_at4(r, k0 + c, smem_inv[r], vals[b]);
                            } else {
                                for (u32 j = 0u; j < 4u; ++j)
                                    vals[b][j] = pro.ordered_at(r, k0 + c + j, smem_inv[r]);
                            }
                        }
                    }
#pragma unroll
                    for (u32 b = 0; b < ROUND_X; ++b) {
                        const u32 i = base + b * THREADS + tid;
                        if (i < total4) {
                            const u32 r = i / WIDTH4;
                            const u32 c = (i & (WIDTH4 - 1u)) << 2u;
                            *reinterpret_cast<float4 *>(smem_x + r * WIDTH + c) =
                                make_float4(vals[b][0], vals[b][1], vals[b][2], vals[b][3]);
                            if constexpr (PUBLISH) {
                                if (publish_rows) {
                                    if (pub_s1 == 1ull) {
                                        pub_out.template put_span<4>((u64)r * pub_s0 + k0 + c, vals[b]);
                                    } else {
                                        for (u32 j = 0u; j < 4u; ++j)
                                            pub_out.put((u64)r * pub_s0 + (k0 + c + j) * pub_s1, vals[b][j]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (u32 base = 0; base < ITEMS; base += ROUND_W * THREADS) {
                float wv[ROUND_W][4];
#pragma unroll
                for (u32 b = 0; b < ROUND_W; ++b) {
                    const u32 i = base + b * THREADS + tid;
                    if (i < ITEMS) {
                        const u32 wr = (i >> 3u) / PACKETS;
                        const u32 pkt = (i >> 3u) & (PACKETS - 1u);
                        if (tile_row + wr < N)
                            packets::row_packet8(wa, tile_row + wr, N, (k0 >> 5u) + pkt, K, i & 7u, wv[b]);
                    }
                }
#pragma unroll
                for (u32 b = 0; b < ROUND_W; ++b) {
                    const u32 i = base + b * THREADS + tid;
                    if (i < ITEMS) {
                        const u32 wr = (i >> 3u) / PACKETS;
                        const u32 pkt = (i >> 3u) & (PACKETS - 1u);
                        if (tile_row + wr < N) {
                            float *row = smem_w + wr * PITCH + (pkt << 5u) + (i & 7u);
#pragma unroll
                            for (u32 s = 0; s < 4u; ++s)
                                row[8u * s] = wv[b][s];
                        }
                    }
                }
            }
            __syncthreads();
            if (computes) {
                const float *w = smem_w + w_idx * PITCH;
                if constexpr (SPLIT_M) {
                    const float *xr = smem_x + r_idx * WIDTH;
#pragma unroll 4
                    for (u32 col = u; col < WIDTH; col += 8u)
                        acc[0] = seismic_fma_rn(xr[col], w[col], acc[0]);
                } else if constexpr (MAXM == 1u) {
#pragma unroll 4
                    for (u32 col = u; col < WIDTH; col += 8u)
                        acc[0] = seismic_fma_rn(smem_x[col], w[col], acc[0]);
                } else {
                    for (u32 col = u; col < WIDTH; col += 8u) {
                        const float wv = w[col];
#pragma unroll
                        for (u32 r = 0; r < MAXM; ++r) {
                            if (r < M)
                                acc[r] = seismic_fma_rn(smem_x[r * WIDTH + col], wv, acc[r]);
                        }
                    }
                }
            }
        } else {
            const u32 chunk = (u32)(K - k0);
            for (u32 i = tid; i < M * chunk; i += THREADS) {
                const u32 r = i / chunk;
                const u32 c = i - r * chunk;
                const float val = pro.ordered_at(r, k0 + c, smem_inv[r]);
                smem_x[r * WIDTH + c] = val;
                if constexpr (PUBLISH) {
                    if (publish_rows)
                        pub_out.put((u64)r * pub_s0 + (k0 + c) * pub_s1, val);
                }
            }
            const u32 packets = (chunk + 31u) / 32u;
            const u32 items = OT * packets * 8u;
            for (u32 i = tid; i < items; i += THREADS) {
                const u32 wr = (i >> 3u) / packets;
                const u32 pkt = (i >> 3u) % packets;
                if (tile_row + wr < N) {
                    float wv[4];
                    packets::row_packet8(wa, tile_row + wr, N, (k0 >> 5u) + pkt, K, i & 7u, wv);
                    float *row = smem_w + wr * PITCH + (pkt << 5u) + (i & 7u);
                    for (u32 s = 0; s < 4u; ++s)
                        row[8u * s] = wv[s];
                }
            }
            __syncthreads();
            if (computes) {
                const float *w = smem_w + w_idx * PITCH;
                if constexpr (SPLIT_M) {
                    const float *xr = smem_x + r_idx * WIDTH;
                    for (u32 col = u; col < chunk; col += 8u)
                        acc[0] = seismic_fma_rn(xr[col], w[col], acc[0]);
                } else {
                    for (u32 col = u; col < chunk; col += 8u) {
                        const float wv = w[col];
                        for (u32 r = 0; r < MAXM; ++r) {
                            if (r < M)
                                acc[r] = seismic_fma_rn(smem_x[r * WIDTH + col], wv, acc[r]);
                        }
                    }
                }
            }
        }
        if (k0 + WIDTH < K)
            __syncthreads();
    }
    if (computes) {
        if constexpr (SPLIT_M) {
            const float sum = ordered_combine8(acc[0]);
            if (u == 0u)
                epi(r_idx, w_row, sum, 0.0f);
        } else {
#pragma unroll
            for (u32 r = 0; r < MAXM; ++r) {
                if (r < M) {
                    const float sum = ordered_combine8(acc[r]);
                    if (u == 0u)
                        epi(r, w_row, sum, 0.0f);
                }
            }
        }
    }
}

template <bool PUBLISH, u64 ORDERED_ROWS, class Pro, class WA, class Epi, class PubOut>
__device__ __forceinline__ void ordered_gemv_block(u8 *shared_raw, const Pro &pro, PubOut pub_out, u64 pub_s0,
                                                   u64 pub_s1, bool publish_rows, u32 M, u64 K, u64 N,
                                                   u64 local_tile, const WA &wa, const Epi &epi) {
    constexpr u32 OT = ordered_tile_const(ORDERED_ROWS);
    if (M <= 1u)
        ordered_gemv_block_rows<PUBLISH, 1u, OT>(shared_raw, pro, pub_out, pub_s0, pub_s1, publish_rows, M, K, N,
                                                 local_tile, wa, epi);
    else if (M <= 2u)
        ordered_gemv_block_rows<PUBLISH, 2u, OT>(shared_raw, pro, pub_out, pub_s0, pub_s1, publish_rows, M, K, N,
                                                 local_tile, wa, epi);
    else if (M <= 4u)
        ordered_gemv_block_rows<PUBLISH, 4u, OT>(shared_raw, pro, pub_out, pub_s0, pub_s1, publish_rows, M, K, N,
                                                 local_tile, wa, epi);
    else if (M <= 8u)
        ordered_gemv_block_rows<PUBLISH, 8u, OT>(shared_raw, pro, pub_out, pub_s0, pub_s1, publish_rows, M, K, N,
                                                 local_tile, wa, epi);
    else
        ordered_gemv_block_rows<PUBLISH, 16u, OT>(shared_raw, pro, pub_out, pub_s0, pub_s1, publish_rows, M, K, N,
                                                  local_tile, wa, epi);
}

template <class WA, class Epi>
__device__ __forceinline__ void ordered_gemm_block(u8 *shared_raw, const u8 *rows, u64 row_stride, u64 col_stride,
                                                   u32 M, u64 K, u64 N, u64 tile_m, u64 tile_n, const WA &wa,
                                                   const Epi &epi) {
    // 32x32x32 double-buffered F32 outer-product microkernel (256 threads = 8 warps =
    // 32 8-lane groups, 4x8 accumulators per group) preserving the exact 8-lane
    // reference reduction order (`((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))`).
    // Warps 0..3 load x and warps 4..7 load w in parallel (8 floats/thread,
    // 16B coalesced loads), halving per-thread staging and accumulator registers.
    // Transposed layout for vectorized float4 (LDS.128) loads in the inner loop:
    //   x_buf[2][32][36] (9,216 B, stride 36 -> 16B aligned for float4 loads)
    //   w_buf[2][32][36] (9,216 B, stride 36 -> 16B aligned for float4 loads)
    // Total: 18,432 B.
    constexpr u32 X_STRIDE = 36u;
    constexpr u32 W_STRIDE = 36u;
    constexpr u32 X_STAGE = 32u * X_STRIDE;
    constexpr u32 W_STAGE = 32u * W_STRIDE;
    float *x_buf = reinterpret_cast<float *>(shared_raw);
    float *w_buf = x_buf + 2u * X_STAGE;

    const u32 tid = threadIdx.x;
    const u32 u = tid & 7u;
    const u32 grp = tid >> 3u;
    const u32 r_group = grp & 7u;
    const u32 c_group = grp >> 3u;

    const bool loads_x = tid < 128u;
    const u32 ltid = tid & 127u;
    const u32 x_r = ltid >> 2u;
    const u32 x_g = ltid & 3u;
    const u64 g_xrow = tile_m * 32ull + (u64)x_r;

    const u32 w_r = ltid >> 2u;
    const u32 w_g = ltid & 3u;
    const u64 g_wrow = tile_n * 32ull + (u64)w_r;

    const u32 pkt_r = ltid >> 3u;
    const u32 pkt_u = ltid & 7u;

    const u64 packets = (K + 31ull) / 32ull;
    if (packets == 0ull)
        return;

    auto load_tile = [&](u64 p, float (&out0)[8], float (&out1)[4]) {
        if (loads_x) {
            const u64 k0 = p * 32ull;
            if (g_xrow < M) {
                const u64 idx = g_xrow * row_stride + k0 + 8ull * (u64)x_g;
                if (col_stride == 1ull && k0 + 32ull <= K &&
                    ((reinterpret_cast<u64>(rows + idx * Act::bytes) & 15u) == 0u)) {
                    element::span<Act, 8, true>(rows, idx, out0);
                } else {
#pragma unroll
                    for (u32 i = 0u; i < 8u; ++i) {
                        const u64 col = k0 + 8ull * (u64)x_g + (u64)i;
                        out0[i] = col < K ? element::at<Act>(rows, g_xrow * row_stride + col * col_stride) : 0.0f;
                    }
                }
            } else {
#pragma unroll
                for (u32 i = 0u; i < 8u; ++i)
                    out0[i] = 0.0f;
            }
        } else if constexpr (WA::DENSE) {
            (void)out1;
            const u64 k0 = p * 32ull;
            if (g_wrow < N) {
                const u64 idx = g_wrow * wa.stride + k0 + 8ull * (u64)w_g;
                if (wa.col_stride == 1ull && k0 + 32ull <= K &&
                    ((reinterpret_cast<u64>(wa.base + idx * WA::Elem::bytes) & 15u) == 0u)) {
                    element::span<typename WA::Elem, 8, true>(wa.base, idx, out0);
                } else {
#pragma unroll
                    for (u32 i = 0u; i < 8u; ++i)
                        out0[i] = wa.ordered_at(g_wrow, k0 + 8ull * (u64)w_g + (u64)i, K);
                }
            } else {
#pragma unroll
                for (u32 i = 0u; i < 8u; ++i)
                    out0[i] = 0.0f;
            }
        } else {
            float lo[4];
            packets::row_packet8(wa, tile_n * 32ull + (u64)pkt_r, N, p, K, pkt_u, lo);
            packets::row_packet8(wa, tile_n * 32ull + (u64)pkt_r + 16ull, N, p, K, pkt_u, out1);
#pragma unroll
            for (u32 s = 0u; s < 4u; ++s)
                out0[s] = lo[s];
        }
    };
    auto store_tile = [&](u32 stage, const float (&vals0)[8], const float (&vals1)[4]) {
        if (loads_x) {
            float *dst = x_buf + stage * X_STAGE + (8u * x_g) * X_STRIDE + x_r;
#pragma unroll
            for (u32 i = 0u; i < 8u; ++i)
                dst[i * X_STRIDE] = vals0[i];
        } else if constexpr (WA::DENSE) {
            (void)vals1;
            float *dst = w_buf + stage * W_STAGE + (8u * w_g) * W_STRIDE + w_r;
#pragma unroll
            for (u32 i = 0u; i < 8u; ++i)
                dst[i * W_STRIDE] = vals0[i];
        } else {
            float *dst0 = w_buf + stage * W_STAGE + pkt_u * W_STRIDE + pkt_r;
            float *dst1 = dst0 + 16u;
#pragma unroll
            for (u32 s = 0u; s < 4u; ++s) {
                dst0[(8u * s) * W_STRIDE] = vals0[s];
                dst1[(8u * s) * W_STRIDE] = vals1[s];
            }
        }
    };

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;

    {
        float v0[8], v1[4];
        load_tile(0ull, v0, v1);
        store_tile(0u, v0, v1);
    }
    __syncthreads();

    for (u64 p = 0ull; p < packets; ++p) {
        const u32 cur = static_cast<u32>(p & 1ull);
        const u32 nxt = cur ^ 1u;
        const float *cur_x = x_buf + cur * X_STAGE + u * X_STRIDE + 4u * r_group;
        const float *cur_w = w_buf + cur * W_STAGE + u * W_STRIDE + 8u * c_group;

        float next_v0[8], next_v1[4];
        const bool has_next = (p + 1ull) < packets;
        if (has_next)
            load_tile(p + 1ull, next_v0, next_v1);

#pragma unroll
        for (u32 s = 0u; s < 4u; ++s) {
            const float4 x0 = *reinterpret_cast<const float4 *>(cur_x + (8u * s) * X_STRIDE);
            const float4 w0 = *reinterpret_cast<const float4 *>(cur_w + (8u * s) * W_STRIDE);
            const float4 w1 = *reinterpret_cast<const float4 *>(cur_w + (8u * s) * W_STRIDE + 4u);
            const float xv[4] = {x0.x, x0.y, x0.z, x0.w};
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (u32 i = 0u; i < 4u; ++i)
#pragma unroll
                for (u32 j = 0u; j < 8u; ++j)
                    acc[i][j] = seismic_fma_rn(xv[i], wv[j], acc[i][j]);
        }

        if (has_next) {
            store_tile(nxt, next_v0, next_v1);
            __syncthreads();
        }
    }

#pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        const u32 out_r = static_cast<u32>(tile_m * 32ull) + 4u * r_group + i;
#pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            const float sum = ordered_combine8(acc[i][j]);
            const u64 out_c = tile_n * 32ull + 8ull * (u64)c_group + (u64)j;
            if (u == 0u && out_r < M && out_c < N)
                epi(out_r, out_c, sum, 0.0f);
        }
    }
}

template <int I, bool PUBLISH, u64 ORDERED_ROWS, unsigned TPW, unsigned KSPLIT, class ProFn, class UnordPro, class PubOut,
          class Segments>
__device__ __forceinline__ void ordered_gemv_segment_of(u8 *shared_raw, const ProFn &pro_fn, const UnordPro &unord_pro,
                                                        const u8 *staged, PubOut pub_out, u64 pub_s0, u64 pub_s1,
                                                        bool publish_rows, u32 M, u64 K, u64 local,
                                                        const Segments &s) {
    constexpr int A = first_weight<Segments, I>();
    if constexpr (Segments::served(I) == 2) {
        constexpr int ORDERED_NB = (SEISMIC_CONST_VERIFY_ROWS + 7) / 8;
        static_assert(ORDERED_NB * 8 >= SEISMIC_CONST_VERIFY_ROWS, "ordered_gemv_segment_of must cover VERIFY_ROWS");
        using Shape = GemvShape<8, TPW, KSPLIT, ORDERED_NB>;
        using Shape1 = GemvShape<8, TPW, KSPLIT, 1>;
        using Shared1 = GemvShared<Shape1, typename GemvSource<UnordPro>::type, 0>;
        __shared__ GemvShared<Shape, typename GemvSource<UnordPro>::type, 0> gemv_shared;
        static_assert(sizeof(Shared1) <= sizeof(gemv_shared) && alignof(Shared1) <= alignof(decltype(gemv_shared)),
                      "Shape1 GemvShared fits inside Shape GemvShared");
        const u64 group = local * Shape::GROUPS + Shape::group();
        if (M == 1)
            gemv_segment_ready<Shape1>(*reinterpret_cast<Shared1 *>(&gemv_shared),
                                       [&] { return shared_row(unord_pro, K); }, 1u, K / 64, group,
                                       s.rows[I], weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
        else if (M <= 8)
            gemv_segment_ready<Shape1>(*reinterpret_cast<Shared1 *>(&gemv_shared),
                                       [&] { return GemvSource<UnordPro>::make(unord_pro, K, staged); }, M, K / 64,
                                       group, s.rows[I], weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
        else
            gemv_segment_ready<Shape>(gemv_shared, [&] { return GemvSource<UnordPro>::make(unord_pro, K, staged); },
                                      M, K / 64, group, s.rows[I], weight_of<A>(s), weight_of<A + 1>(s),
                                      out_of<I>(s));
    } else {
        ordered_gemv_block<PUBLISH, ORDERED_ROWS>(shared_raw, pro_fn(SegmentIndex<I>{}), pub_out, pub_s0, pub_s1,
                                                  publish_rows, M, K, s.rows[I], local, weight_of<A>(s), out_of<I>(s));
    }
}

template <int I, bool PUBLISH, u64 ORDERED_ROWS, unsigned TPW, unsigned KSPLIT, class ProFn, class UnordPro, class PubOut,
          class Segments>
__device__ __forceinline__ void ordered_gemv_segmented_dispatch(u8 *shared_raw, const ProFn &pro_fn,
                                                                const UnordPro &unord_pro, const u8 *staged,
                                                                PubOut pub_out, u64 pub_s0, u64 pub_s1, bool pub,
                                                                u32 M, u64 K, u64 local, int segment,
                                                                const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                ordered_gemv_segment_of<I, PUBLISH, ORDERED_ROWS, TPW, KSPLIT>(
                    shared_raw, pro_fn, unord_pro, staged, pub_out, pub_s0, pub_s1, pub, M, K, local, s);
            return;
        }
        ordered_gemv_segmented_dispatch<I + 1, PUBLISH, ORDERED_ROWS, TPW, KSPLIT>(
            shared_raw, pro_fn, unord_pro, staged, pub_out, pub_s0, pub_s1, pub, M, K, local, segment, s);
    }
}

template <bool PUBLISH, u64 K, u64 ORDERED_ROWS, unsigned TPW = 1, unsigned KSPLIT = 1, class ProFn, class UnordPro,
          class PubOut, class Segments>
__device__ __forceinline__ u64 ordered_gemv_segmented_each(u8 *shared_raw, const ProFn &pro_fn,
                                                           const UnordPro &unord_pro, const u8 *staged, PubOut pub_out,
                                                           u64 pub_s0, u64 pub_s1, u32 M, const Segments &s,
                                                           unsigned zero_mask) {
    seismic_dependency_start();
    constexpr u64 UNORD_PER = (8ull / KSPLIT) * (16ull * TPW);
    const bool seg_ord[8] = {SEISMIC_SEGMENT_ORDERED_0 != 0, SEISMIC_SEGMENT_ORDERED_1 != 0,
                             SEISMIC_SEGMENT_ORDERED_2 != 0, SEISMIC_SEGMENT_ORDERED_3 != 0,
                             SEISMIC_SEGMENT_ORDERED_4 != 0, SEISMIC_SEGMENT_ORDERED_5 != 0,
                             SEISMIC_SEGMENT_ORDERED_6 != 0, SEISMIC_SEGMENT_ORDERED_7 != 0};
    const u32 ot = ordered_tile(M, ORDERED_ROWS);
    u64 tiles[Segments::COUNT];
    u64 ordered_tiles = 0;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i) {
        const u64 per = seg_ord[i] ? (u64)ot : UNORD_PER;
        tiles[i] = (s.rows[i] + per - 1ull) / per;
        if (seg_ord[i])
            ordered_tiles += tiles[i];
    }
    u64 local = blockIdx.x;
    const int segment = locate_segment(local, tiles);
    if constexpr (Segments::ZEROES) if ((zero_mask & (1u << segment)) != 0u) {
        const u32 per = seg_ord[segment] ? ot : static_cast<u32>(UNORD_PER);
        zero_segment(s, segment, M, 0, M, local * per, per, threadIdx.x, blockDim.x);
        return ordered_tiles;
    }
    const bool pub = blockIdx.x == 0;
    ordered_gemv_segmented_dispatch<0, PUBLISH, ORDERED_ROWS, TPW, KSPLIT>(
        shared_raw, pro_fn, unord_pro, staged, pub_out, pub_s0, pub_s1, pub, M, K, local, segment, s);
    return ordered_tiles;
}

template <class Pro> struct SamePro {
    const Pro &pro;
    template <class Tag> __device__ __forceinline__ const Pro &operator()(Tag) const { return pro; }
};

template <bool PUBLISH, u64 K, u64 ORDERED_ROWS, unsigned TPW = 1, unsigned KSPLIT = 1, class Pro, class UnordPro,
          class PubOut, class Segments>
__device__ __forceinline__ u64 ordered_gemv_segmented(u8 *shared_raw, const Pro &pro, const UnordPro &unord_pro,
                                                      const u8 *staged, PubOut pub_out, u64 pub_s0, u64 pub_s1, u32 M,
                                                      const Segments &s, unsigned zero_mask) {
    return ordered_gemv_segmented_each<PUBLISH, K, ORDERED_ROWS, TPW, KSPLIT>(shared_raw, SamePro<Pro>{pro}, unord_pro,
                                                                              staged, pub_out, pub_s0, pub_s1, M, s,
                                                                              zero_mask);
}

template <int I, class Segments>
__device__ __forceinline__ void ordered_gemm_segment_of(u8 *shared_raw, const u8 *rows, u64 row_stride, u64 col_stride,
                                                        u32 M, u64 K, u64 local, const Segments &s) {
    constexpr int A = first_weight<Segments, I>();
    ordered_gemm_block(shared_raw, rows, row_stride, col_stride, M, K, s.rows[I], blockIdx.y, local, weight_of<A>(s),
                       out_of<I>(s));
}

template <int I, class Segments>
__device__ __forceinline__ void ordered_gemm_segmented_dispatch(u8 *shared_raw, const u8 *rows, u64 row_stride,
                                                                u64 col_stride, u32 M, u64 K, u64 local, int segment,
                                                                const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                ordered_gemm_segment_of<I>(shared_raw, rows, row_stride, col_stride, M, K, local, s);
            return;
        }
        ordered_gemm_segmented_dispatch<I + 1>(shared_raw, rows, row_stride, col_stride, M, K, local, segment, s);
    }
}

template <class Segments>
__device__ __forceinline__ void ordered_gemm_segmented(u8 *shared_raw, const u8 *rows, u64 row_stride, u64 col_stride,
                                                       u32 M, u64 K, const Segments &s, unsigned zero) {
    seismic_dependency_start();
    u64 tiles[Segments::COUNT];
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i)
        tiles[i] = (s.rows[i] + 31ull) / 32ull;
    u64 local = blockIdx.x;
    const int segment = locate_segment(local, tiles);
    if constexpr (Segments::ZEROES) if ((zero & (1u << segment)) != 0u) {
        zero_segment(s, segment, M, blockIdx.y * 32u, 32u, local * 32ull, 32u, threadIdx.x, blockDim.x);
        return;
    }
    ordered_gemm_segmented_dispatch<0>(shared_raw, rows, row_stride, col_stride, M, K, local, segment, s);
}

} // namespace op
} // namespace projection
