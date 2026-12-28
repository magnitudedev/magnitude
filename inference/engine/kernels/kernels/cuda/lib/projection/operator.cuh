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

// Total CTA shared memory bytes (static `GemvShared` + alignment reserve +
// weight decode tables + dynamic `shared_row` when `dense_shared_row_fits`)
// for a single/paired 1..8-row GEMV CTA. Shared by `gemv_warps` (`SINGLE_TRELLIS_4`),
// `gemv_blocks` (`__launch_bounds__`), and `gemv` (`GroupBarrier`) so launch
// bounds and occupancy guards never disagree.
template <int WARPS, int KSPLIT, u64 K, class Pro, class WA, class WB>
__host__ __device__ constexpr u64 gemv_cta_smem() {
    constexpr u64 reduce_bytes = (KSPLIT > 1) ? (u64)WARPS * 1024ull : 32ull;
    constexpr u64 table_bytes = shared_row_table_reserve<WA, WB>();
    constexpr u64 row_bytes =
        dense_shared_row_fits<K, Pro, WA, WB>() ? (K * shared_row_pair_bytes<WA, WB>() / 2ull) : 0ull;
    return reduce_bytes + 1024ull + table_bytes + row_bytes;
}

template <u64 G, u64 K, u64 N, int KSPLIT, class Pro, class WA, class WB>
__host__ __device__ constexpr int gemv_warps() {
    if constexpr (Same<WB, NoWeight>::value && G == 1ull && K <= 512ull && KSPLIT == 1 &&
                  (N + 127ull) / 128ull < (u64)SEISMIC_DEVICE_UNITS)
        return 2;
    else if constexpr (Same<WB, NoWeight>::value && G == 1ull && IsTrellisWeight<WA>::value &&
                       KSPLIT == 4 && K >= 2048ull &&
                       (N + 15ull) / 16ull >= 2ull * (u64)SEISMIC_DEVICE_UNITS &&
                       (N + 31ull) / 32ull < 2ull * (u64)SEISMIC_DEVICE_UNITS &&
                       ((u64)SEISMIC_DEVICE_SHARED_BYTES_PER_UNIT / gemv_cta_smem<4, 4, K, Pro, WA, WB>()) >= 3ull)
        return 4;
    else
        return 8;
}

// The launch's grid where it states it (RESIDENCY 1 or 2), else 0.
template <int KSPLIT, int RESIDENCY, u64 N, int WARPS = 8> __host__ __device__ constexpr u64 gemv_stated_grid() {
    return RESIDENCY == 0 ? 0 : gemv_grid<GemvShape<WARPS, 1, KSPLIT, 1>>(N);
}

// The launch's blocks per SM, which its launch bounds admit.
template <int KSPLIT, int RESIDENCY, u64 N, class WA, class WB, bool S8 = false, int WARPS = 8, u64 CTA_SMEM = 0>
__host__ __device__ constexpr int gemv_blocks() {
    using Shape = GemvShape<WARPS, 1, KSPLIT, 1>;
    return gemv_min_blocks<Shape, WA, WB, gemv_stated_grid<KSPLIT, RESIDENCY, N, WARPS>(), RESIDENCY, S8, false,
                           CTA_SMEM>();
}

// The GEMV's rows once the previous launch is done: at M = 1 the block's
// (block-collective, `shared_row`, or with S8 (INT8 = 1) `shared_s8_row`),
// else the prologue's or stage launch's (with S8 `staged` codes and `groups`).
template <bool S8, bool ENTRIES, u64 K, u64 PAIR_BYTES = (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES, class Pro>
__device__ __forceinline__ auto gemv_one_row_after_dependency(const Pro &pro) {
    if constexpr (S8)
        return shared_s8_row_after_dependency<ENTRIES>(pro, K);
    else
        return shared_row_after_dependency<PAIR_BYTES>(pro, K);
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
template <int NB, int KSPLIT, int STAGING, u64 GRID, int RESIDENCY, u64 K, bool S8, int WARPS = 8, class Pro,
          class WA, class WB, class Epi>
__device__ __forceinline__ void gemv(const Pro &pro, const u8 *staged, const void *groups, u32 M, u64 N,
                                     const WA &wa, const WB &wb, const Epi &epi) {
    using Shape = GemvShape<WARPS, 1, KSPLIT, NB>;
    using Readers = typename GemvPointReaders<S8, WA, WB>::type;
    constexpr bool OP_POINTS = gemv_uses_entries<S8, WA, WB>();
    constexpr bool TRELLIS_OP = !S8 && !OP_POINTS && TrellisWeightsOf<Readers>::any;
    using Points = typename element::Select<
        OP_POINTS, typename OpPointsOf<Op, Readers>::type,
        typename element::Select<TRELLIS_OP, typename TrellisOpPointsOf<Op, Readers>::type,
                                 typename PointsOf<Readers>::type>::type>::type;
    __shared__ GemvShared<Shape, typename GemvSource<Pro>::type, gemv_staged_bytes<STAGING, Shape, K, WA, WB>(),
                          Points>
        shared;
    if constexpr (OP_POINTS)
        stage_op_points<Op>(Readers{});
    else if constexpr (TRELLIS_OP)
        stage_trellis_op_points<Op>(Readers{});
    else
        stage_points(Readers{});
    constexpr u64 CTA_SMEM = NB == 1 ? gemv_cta_smem<WARPS, KSPLIT, K, Pro, WA, WB>() : 0ull;
    constexpr u64 PAIR_BYTES = shared_row_pair_bytes<WA, WB>();
    if constexpr (NB == 1 && dense_shared_row_fits<K, Pro, WA, WB>())
        if (M == 1) {
            constexpr bool ENTRIES = s8_entries<S8, WA, WB>();
            gemv_segment_ready<Shape, GRID, RESIDENCY, -1, CTA_SMEM>(
                shared, gemv_one_row_after_dependency<S8, ENTRIES, K, PAIR_BYTES>(pro), 1u, K / 64,
                Shape::tile_group(), N, wa, wb, epi);
            return;
        }
    gemv_segment_ready<Shape, GRID, RESIDENCY, -1, CTA_SMEM>(
        shared, gemv_rows_after_dependency<S8, K>(pro, staged, groups), M, K / 64, Shape::tile_group(), N, wa, wb,
        epi);
}

// The stage launch's row: the prologue's rows for the GEMV above (M <= 16),
// or the operands the matrix bands read (int8 rows in `GEMM_ENTRIES` order).
// Under MIXED_S8 (segmented projections with both INT8-admitted and 16-bit
// segments), both 16-bit and s8 rows are staged in one pass.
template <bool S8, bool GEMM_ENTRIES, class Operands, bool MIXED_S8 = false, bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage(const Pro &pro, u32 M, u64 K, u8 *staged, void *groups) {
    seismic_dependency_start();
    stage_projection_row<S8, GEMM_ENTRIES, Operands, MIXED_S8, GROUP64>(pro, blockIdx.x, M, K, staged, groups);
}

template <int RHT_MODE, bool S8, bool GEMM_ENTRIES, class Operands, bool MIXED_S8 = false, bool GROUP64 = false,
          class Pro>
__device__ __forceinline__ void stage_dual(const Pro &pro, u32 M, u64 K, u8 *staged, u8 *unrotated, void *groups) {
    seismic_dependency_start();
    stage_projection_row_dual<RHT_MODE, S8, GEMM_ENTRIES, Operands, MIXED_S8, GROUP64>(
        pro, blockIdx.x, M, K, staged, unrotated, groups);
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
__device__ __forceinline__ void finalize_emit(const float *partials, u64 parts, u32 M, u64 N, const Epi &epi) {
    split_finalize<1>(partials, parts, M, N, [&](unsigned m, unsigned long long n, float value, float) {
        epi(m, n, value, 0.0f);
    });
}

template <class Epi>
__device__ __forceinline__ void finalize(const float *partials, u64 parts, u32 M, u64 N, const Epi &epi) {
    seismic_dependency_start();
    if constexpr (EpilogueRound<Epi>::CONDITIONAL) {
        if (!EpilogueRound<Epi>::is_unrounded(epi))
            finalize_emit(partials, parts, M, N, EpilogueRound<Epi>::static_rounded(epi));
        else
            finalize_emit(partials, parts, M, N, EpilogueRound<Epi>::unrounded(epi));
    } else {
        finalize_emit(partials, parts, M, N, epi);
    }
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
template <class Out>
__device__ __forceinline__ void zero_segment_out(const Out &out, u64 columns, unsigned M, unsigned row_start,
                                                 unsigned row_count, u64 column_start, unsigned column_count,
                                                 unsigned tid, unsigned threads) {
    for (unsigned item = tid; item < row_count * column_count; item += threads) {
        const unsigned row = row_start + item / column_count;
        const u64 column = column_start + item % column_count;
        if (row < M && column < columns)
            out(row, column, 0.0f, 0.0f);
    }
}

template <class Segments>
__device__ __forceinline__ void zero_segment(const Segments &s, int segment, unsigned M, unsigned row_start,
                                             unsigned row_count, u64 column_start, unsigned column_count,
                                             unsigned tid, unsigned threads) {
    if (segment == 0)
        zero_segment_out(member<0>(s.o), s.rows[0], M, row_start, row_count, column_start, column_count, tid, threads);
    else
        zero_segment_out(member<1>(s.o), s.rows[1], M, row_start, row_count, column_start, column_count, tid, threads);
}

// The stated grid of a segmented GEMV launch (`RESIDENCY` 1 or 2), else 0.
template <int KSPLIT, int RESIDENCY, int WARPS = 8, class... Is>
__host__ __device__ constexpr u64 gemv_segmented_stated_grid(Is... rows) {
    if constexpr (RESIDENCY == 0) {
        return 0;
    } else {
        const u64 counts[] = {static_cast<u64>(rows)...};
        u64 total = 0;
        for (int i = 0; i < static_cast<int>(sizeof...(Is)); ++i)
            total += gemv_grid<GemvShape<WARPS, 1, KSPLIT, 1>>(counts[i]);
        return total;
    }
}

// One coherent blocks-per-SM residency for a segmented GEMV launch, shared by
// its `__launch_bounds__` and every segment's `GroupBarrier`: returns 0 when
// `GRID == 0` (unstated residency), else the minimum across active segments
// (with segmented `GemvRecords` capped at 2 to prevent 64-reg local spilling
// and mixed segments never disagreeing on barrier IDs).
template <class Shape, class Segments, u64 GRID, int RESIDENCY, bool S8 = false, u64 CTA_SMEM = 0, int I = 0>
__host__ __device__ constexpr int gemv_segmented_residency_of() {
    if constexpr (GRID == 0) {
        return 0;
    } else if constexpr (I >= Segments::COUNT) {
        return 0;
    } else {
        constexpr int rest = gemv_segmented_residency_of<Shape, Segments, GRID, RESIDENCY, S8, CTA_SMEM, I + 1>();
        if constexpr (Segments::empty(I)) {
            return rest;
        } else {
            constexpr int A = first_weight<Segments, I>();
            using WA = typename TypeAt<A, typename Segments::Weights>::type;
            using WB = typename element::Select<
                Segments::served(I) == 2,
                typename TypeAt<(Segments::served(I) == 2 ? A + 1 : A), typename Segments::Weights>::type,
                NoWeight>::type;
            constexpr int cur = GemvResidency<Shape, WA, WB, GRID, RESIDENCY, S8, true, CTA_SMEM>::value;
            return rest == 0 ? cur : (cur < rest ? cur : rest);
        }
    }
}

// The launch's blocks per SM for a segmented GEMV, which its launch bounds admit.
template <int KSPLIT, int RESIDENCY, class Segments, u64 GRID, bool S8 = false, int WARPS = 8, u64 CTA_SMEM = 0>
__host__ __device__ constexpr int gemv_segmented_blocks() {
    using Shape = GemvShape<WARPS, 1, KSPLIT, 1>;
    constexpr int res = gemv_segmented_residency_of<Shape, Segments, GRID, RESIDENCY, S8, CTA_SMEM>();
    return res > 1 ? res : 1;
}

// One segment's GEMV warp group, over its weight or served pair.
template <int I, class Shape, u64 GRID, int RESIDENCY, int FORCED_RES, class Ready, class Segments, class Shared>
__device__ __forceinline__ void gemv_segment_of(Shared &shared, const Ready &x, u32 M, u64 kblocks, u64 group,
                                                const Segments &s) {
    constexpr int A = first_weight<Segments, I>();
    if constexpr (Segments::served(I) == 2)
        gemv_segment_ready<Shape, GRID, RESIDENCY, FORCED_RES>(shared, x, M, kblocks, group, s.rows[I],
                                                               weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
    else
        gemv_segment_ready<Shape, GRID, RESIDENCY, FORCED_RES>(shared, x, M, kblocks, group, s.rows[I],
                                                               weight_of<A>(s), NoWeight{}, out_of<I>(s));
}

template <int I, class Shape, u64 GRID, int RESIDENCY, int FORCED_RES, class Ready, class Segments, class Shared>
__device__ __forceinline__ bool gemv_segmented_dispatch(Shared &shared, const Ready &x, u32 M, u64 kblocks, u64 group,
                                                        int segment, const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                gemv_segment_of<I, Shape, GRID, RESIDENCY, FORCED_RES>(shared, x, M, kblocks, group, s);
            return true;
        }
        return gemv_segmented_dispatch<I + 1, Shape, GRID, RESIDENCY, FORCED_RES>(shared, x, M, kblocks, group,
                                                                                  segment, s);
    }
    return false;
}

// The segmented GEMV's warp over its source `x` (block-collective at M = 1),
// a group past the last segment included, which has no rows.
template <class Shape, u64 GRID, int RESIDENCY, u64 CTA_SMEM, class Ready, class Segments, class Shared>
__device__ __forceinline__ void gemv_segmented_from(Shared &shared, const Ready &x, u32 M, u64 kblocks, u64 group,
                                                    int segment, const Segments &s, unsigned zero) {
    constexpr bool S8 = IsS8Rows<decltype(x())>::value;
    constexpr int FORCED_RES = gemv_segmented_residency_of<Shape, Segments, GRID, RESIDENCY, S8, CTA_SMEM>();
    constexpr int LAST = Segments::COUNT - 1;
    constexpr int LAST_WEIGHT = first_weight<Segments, LAST>() + Segments::served(LAST) - 1;
    if constexpr (Segments::ZEROES) if (zero != 0 && segment < 2) {
        const auto zeroed = [&] {
            const auto source = x();
            zero_segment(s, segment, M, 0, M, group * Shape::TPW * 16, Shape::TPW * 16,
                         threadIdx.x % (32 * Shape::KSPLIT), 32 * Shape::KSPLIT);
            return source;
        };
        gemv_segment_ready<Shape, GRID, RESIDENCY, FORCED_RES>(shared, zeroed, M, kblocks, 0, 0,
                                                               weight_of<LAST_WEIGHT>(s), NoWeight{}, out_of<LAST>(s));
        return;
    }
    if (!gemv_segmented_dispatch<0, Shape, GRID, RESIDENCY, FORCED_RES>(shared, x, M, kblocks, group, segment, s)) {
        gemv_segment_ready<Shape, GRID, RESIDENCY, FORCED_RES>(shared, x, M, kblocks, 0, 0, weight_of<LAST_WEIGHT>(s),
                                                               NoWeight{}, out_of<LAST>(s));
    }
}

template <class Segments, int I = 0> __host__ __device__ constexpr bool segments_has_bias() {
    if constexpr (I >= Segments::COUNT) {
        return false;
    } else if constexpr (Segments::empty(I)) {
        return segments_has_bias<Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            return weight_has_bias<WA>() || weight_has_bias<WB>() || segments_has_bias<Segments, I + 1>();
        } else {
            return weight_has_bias<WA>() || segments_has_bias<Segments, I + 1>();
        }
    }
}
template <class Segments> __host__ __device__ constexpr u64 segments_shared_row_pair_bytes() {
    return segments_has_bias<Segments>() ? (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES : 4ull;
}

template <class Segments, int I = 0> __host__ __device__ constexpr bool segments_has_trellis_op() {
    if constexpr (I >= Segments::COUNT) {
        return false;
    } else if constexpr (Segments::empty(I)) {
        return segments_has_trellis_op<Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            return is_trellis_op_weight<WA>() || is_trellis_op_weight<WB>() ||
                   segments_has_trellis_op<Segments, I + 1>();
        } else {
            return is_trellis_op_weight<WA>() || segments_has_trellis_op<Segments, I + 1>();
        }
    }
}
template <class Segments, int I = 0> __host__ __device__ constexpr bool segments_has_trellis_raw() {
    if constexpr (I >= Segments::COUNT) {
        return false;
    } else if constexpr (Segments::empty(I)) {
        return segments_has_trellis_raw<Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            return is_trellis_raw_weight<WA>() || is_trellis_raw_weight<WB>() ||
                   segments_has_trellis_raw<Segments, I + 1>();
        } else {
            return is_trellis_raw_weight<WA>() || segments_has_trellis_raw<Segments, I + 1>();
        }
    }
}

template <class Segments, int I = 0>
__host__ __device__ constexpr u64 segments_shared_row_non_trellis_table_reserve() {
    if constexpr (I >= Segments::COUNT) {
        return 0ull;
    } else {
        constexpr u64 rest = segments_shared_row_non_trellis_table_reserve<Segments, I + 1>();
        if constexpr (Segments::empty(I)) {
            return rest;
        } else {
            constexpr int A = first_weight<Segments, I>();
            using WA = typename TypeAt<A, typename Segments::Weights>::type;
            constexpr u64 wa_res = shared_row_non_trellis_table_reserve<WA>();
            if constexpr (Segments::served(I) == 2) {
                using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
                return wa_res + shared_row_non_trellis_table_reserve<WB>() + rest;
            } else {
                return wa_res + rest;
            }
        }
    }
}
template <class Segments> __host__ __device__ constexpr u64 segments_shared_row_table_reserve() {
    return (segments_has_trellis_op<Segments>() ? 8192ull : 0ull) +
           (segments_has_trellis_raw<Segments>() ? 4096ull : 0ull) +
           segments_shared_row_non_trellis_table_reserve<Segments>();
}

template <u64 K, class Pro, class Segments> __host__ __device__ constexpr bool segments_dense_shared_row_fits() {
    constexpr bool HAS_BIAS = segments_has_bias<Segments>();
    return shared_row_fits_bytes<K, segments_shared_row_table_reserve<Segments>(),
                                 segments_shared_row_pair_bytes<Segments>(),
                                 dense_shared_row_limit<Pro, HAS_BIAS>()>();
}

template <int KSPLIT, u64 K, class Pro, class Segments, int WARPS = 8>
__host__ __device__ constexpr u64 segments_cta_smem() {
    constexpr u64 reduce_bytes = (KSPLIT > 1) ? (u64)WARPS * 1024ull : 32ull;
    constexpr u64 table_bytes = segments_shared_row_table_reserve<Segments>();
    constexpr u64 row_bytes = segments_dense_shared_row_fits<K, Pro, Segments>()
                                  ? (K * segments_shared_row_pair_bytes<Segments>() / 2ull)
                                  : 0ull;
    return reduce_bytes + 1024ull + table_bytes + row_bytes;
}

// Whether every active segment in `Segments` that reads an `OpGridOf` weight
// dispatches through `gemv_entries_group` (so pre-converted `OpBlockPoints`
// are read consistently across the entire block). If any active segment (e.g.
// a mixed `(IQ3_XXS, Q8_0)` pair in `short_conv_project`) falls back to raw
// `gemv_mma_group`, the whole block stages and reads raw `block_points`
// (`gemv_entries_group` supports raw `BlockPoints` natively).
template <bool S8, class Segments, int I = 0>
__host__ __device__ constexpr bool segments_use_op_points() {
    if constexpr (S8) {
        return false;
    } else if constexpr (I >= Segments::COUNT) {
        return true;
    } else if constexpr (Segments::empty(I)) {
        return segments_use_op_points<S8, Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            constexpr bool has_op = packets::op_grid_of<WA> != 0 || packets::op_grid_of<WB> != 0;
            return (!has_op || gemv_uses_entries<S8, WA, WB>())
                && segments_use_op_points<S8, Segments, I + 1>();
        } else {
            constexpr bool has_op = packets::op_grid_of<WA> != 0;
            return (!has_op || gemv_uses_entries<S8, WA, NoWeight>())
                && segments_use_op_points<S8, Segments, I + 1>();
        }
    }
}

// The segmented GEMV over NB column blocks of 8 rows. With `zero` != 0 the
// results of segments 0 and 1 are zeros: their groups store them and are
// otherwise past the last segment. It reads its rows as `gemv` does.
// Each CTA belongs to one segment (`gemv_segment_groups` rounds to whole blocks),
// so per-segment static RHT (`RHT_MODE != 0`, bit `segment` of `RHT_MASK`) is
// block-uniform: at M = 1 `shared_row` rotates inline iff the segment's bit is
// set, and at M > 1 mixed-RHT segments read `staged` (rotated) vs `unrotated`.
template <int NB, int KSPLIT, int STAGING, u64 GRID, int RESIDENCY, u64 K, bool S8, class Weights,
          int RHT_MODE = 0, int RHT_MASK = 0, class Pro, class Segments>
__device__ __forceinline__ void gemv_segmented(const Pro &pro, const u8 *staged, const void *rows, u32 M,
                                               const Segments &s, unsigned zero, const u8 *unrotated = nullptr) {
    using Shape = GemvShape<8, 1, KSPLIT, NB>;
    constexpr bool OP_POINTS = segments_use_op_points<S8, Segments>();
    constexpr bool TRELLIS_OP = !S8 && !OP_POINTS && TrellisWeightsOf<Weights>::any;
    using Points = typename element::Select<
        OP_POINTS, typename OpPointsOf<Op, Weights>::type,
        typename element::Select<TRELLIS_OP, typename TrellisOpPointsOf<Op, Weights>::type,
                                 typename PointsOf<Weights>::type>::type>::type;
    __shared__ GemvShared<Shape, typename GemvSource<Pro>::type, StagingOf<STAGING, Shape, K, Weights>::bytes(), Points>
        shared;
    if constexpr (OP_POINTS)
        stage_op_points<Op>(Weights{});
    else if constexpr (TRELLIS_OP)
        stage_trellis_op_points<Op>(Weights{});
    else
        stage_points(Weights{});
    const u64 kblocks = K / 64;
    u64 group = Shape::tile_group();
    u64 groups[Segments::COUNT];
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i)
        groups[i] = gemv_segment_groups<Shape>(s.rows[i]);
    const int segment = locate_segment(group, groups);
    constexpr int ALL_SEG_MASK = (1 << Segments::COUNT) - 1;
    constexpr bool MIXED_RHT = (RHT_MODE != 0) && ((RHT_MASK & ALL_SEG_MASK) != ALL_SEG_MASK);
    constexpr u64 CTA_SMEM = NB == 1 ? segments_cta_smem<KSPLIT, K, Pro, Segments>() : 0ull;
    constexpr u64 PAIR_BYTES = segments_shared_row_pair_bytes<Segments>();
    if constexpr (NB == 1 && segments_dense_shared_row_fits<K, Pro, Segments>())
        if (M == 1) {
            constexpr bool ENTRIES = s8_entries_of<S8>(Weights{});
            if constexpr (RHT_MODE != 0 && !MIXED_RHT) {
                gemv_segmented_from<Shape, GRID, RESIDENCY, CTA_SMEM>(
                    shared, gemv_one_row_after_dependency<S8, ENTRIES, K, PAIR_BYTES>(with_rht<RHT_MODE>(pro)), 1u,
                    kblocks, group, segment, s, zero);
            } else if constexpr (MIXED_RHT) {
                if (segment < Segments::COUNT && (((RHT_MASK >> segment) & 1) != 0)) {
                    gemv_segmented_from<Shape, GRID, RESIDENCY, CTA_SMEM>(
                        shared, gemv_one_row_after_dependency<S8, ENTRIES, K, PAIR_BYTES>(with_rht<RHT_MODE>(pro)), 1u,
                        kblocks, group, segment, s, zero);
                } else {
                    gemv_segmented_from<Shape, GRID, RESIDENCY, CTA_SMEM>(
                        shared, gemv_one_row_after_dependency<S8, ENTRIES, K, PAIR_BYTES>(pro), 1u, kblocks, group,
                        segment, s, zero);
                }
            } else {
                gemv_segmented_from<Shape, GRID, RESIDENCY, CTA_SMEM>(
                    shared, gemv_one_row_after_dependency<S8, ENTRIES, K, PAIR_BYTES>(pro), 1u, kblocks, group,
                    segment, s, zero);
            }
            return;
        }
    if constexpr (MIXED_RHT) {
        const u8 *const seg_src =
            (segment < Segments::COUNT && (((RHT_MASK >> segment) & 1) != 0)) ? staged : unrotated;
        gemv_segmented_from<Shape, GRID, RESIDENCY, CTA_SMEM>(
            shared, gemv_rows_after_dependency<S8, K>(pro, seg_src, rows), M, kblocks, group, segment, s, zero);
    } else {
        gemv_segmented_from<Shape, GRID, RESIDENCY, CTA_SMEM>(
            shared, gemv_rows_after_dependency<S8, K>(pro, staged, rows), M, kblocks, group, segment, s, zero);
    }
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
template <int I, class Shape, bool S8, bool ENTRIES, class Operands, class Flags, bool GROUP64 = false,
          int RHT_MODE = 0, int RHT_MASK = 0, class Segments>
__device__ __forceinline__ void gemm_segment_of(u8 *shared, const u8 *rows, u64 row_stride, const u8 *s8_rows,
                                                const void *groups, u32 M, u64 K, u64 column, const Segments &s,
                                                const u8 *unrotated = nullptr) {
    constexpr int A = first_weight<Segments, I>();
    constexpr int ALL_SEG_MASK = (1 << Segments::COUNT) - 1;
    constexpr bool MIXED_RHT = (RHT_MODE != 0) && ((RHT_MASK & ALL_SEG_MASK) != ALL_SEG_MASK);
    constexpr bool SEG_ROT = (RHT_MODE != 0) && (((RHT_MASK >> I) & 1) != 0);
    constexpr bool SEG_S8 = S8 && segment_int8<Segments, Flags, I>() && (!MIXED_RHT || SEG_ROT);
    constexpr bool SEG_ENTRIES = SEG_S8 && ENTRIES;
    constexpr bool SEG_GROUP64 = SEG_S8 && GROUP64;
    const u8 *src = SEG_S8 ? s8_rows : ((MIXED_RHT && !SEG_ROT) ? unrotated : rows);
    const u64 stride = (SEG_S8 || (MIXED_RHT && !SEG_ROT)) ? K : row_stride;
    if constexpr (Segments::served(I) == 2)
        gemm_run<Shape, SEG_S8, SEG_ENTRIES, Operands, SEG_GROUP64>(shared, src, stride, groups, M, K, column,
                                                                    s.rows[I], weight_of<A>(s), weight_of<A + 1>(s),
                                                                    out_of<I>(s));
    else
        gemm_run<Shape, SEG_S8, SEG_ENTRIES, Operands, SEG_GROUP64>(shared, src, stride, groups, M, K, column,
                                                                    s.rows[I], weight_of<A>(s), NoWeight{},
                                                                    out_of<I>(s));
}

template <int I, class Shape, bool S8, bool ENTRIES, class Operands, class Flags, bool GROUP64 = false,
          int RHT_MODE = 0, int RHT_MASK = 0, class Segments>
__device__ __forceinline__ void gemm_segmented_dispatch(u8 *shared, const u8 *rows, u64 row_stride, const u8 *s8_rows,
                                                        const void *groups, u32 M, u64 K, u64 column, int segment,
                                                        const Segments &s, const u8 *unrotated = nullptr) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                gemm_segment_of<I, Shape, S8, ENTRIES, Operands, Flags, GROUP64, RHT_MODE, RHT_MASK>(
                    shared, rows, row_stride, s8_rows, groups, M, K, column, s, unrotated);
            return;
        }
        gemm_segmented_dispatch<I + 1, Shape, S8, ENTRIES, Operands, Flags, GROUP64, RHT_MODE, RHT_MASK>(
            shared, rows, row_stride, s8_rows, groups, M, K, column, segment, s, unrotated);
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
          int RHT_MODE = 0, int RHT_MASK = 0, class Segments>
__device__ __forceinline__ void gemm_segmented(u8 *shared, const u8 *rows, const void *groups, u32 M, u64 K,
                                               const Segments &s, unsigned zero, const u8 *s8_rows = nullptr,
                                               u64 row_stride = 0, const u8 *unrotated = nullptr) {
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
    gemm_segmented_dispatch<0, ActiveShape, S8, ENTRIES, Operands, Flags, GROUP64, RHT_MODE, RHT_MASK>(
        shared, rows, stride, s8_src, groups, M, K, column, segment, s, unrotated);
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
template <class Part> __host__ __device__ constexpr u64 parted_inblock_cap() {
    const u64 room = (SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP > 8704ull)
                         ? (SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP - 8704ull)
                         : 0ull;
    return room < 32768ull ? room : 32768ull;
}

template <class Part> __host__ __device__ constexpr bool parted_inblock(u32 M, u64 K_per_P) {
    return M > 1u && M <= 8u && (K_per_P & 7ull) == 0ull && (u64)M * K_per_P * 2ull <= parted_inblock_cap<Part>();
}

template <class Part> __host__ __device__ constexpr u64 parted_inblock_stride(u32 M, u64 sub_k) {
    return ((sub_k & 7ull) == 0ull && (u64)M * (sub_k + 8ull) * 2ull <= parted_inblock_cap<Part>())
               ? (sub_k + 8ull)
               : sub_k;
}

template <int J, int I, class Segments, class WI> __host__ __device__ constexpr bool part_weight_handled() {
    if constexpr (J >= I)
        return false;
    else {
        using WJ = decltype(weight_of<first_weight<Segments, J>()>(*(const Segments *)nullptr));
        if constexpr (!Segments::empty(J) && Segments::served(J) == 1 && Same<WJ, WI>::value)
            return true;
        else
            return part_weight_handled<J + 1, I, Segments, WI>();
    }
}

template <int I, int J, class Segments, class Weight>
__device__ __forceinline__ bool gemv_part_select(int segment, const Segments &s, u64 window, const u64 *firsts,
                                                 u64 &rows, Weight &weight, u64 &seg_base) {
    if constexpr (J < Segments::COUNT) {
        using WI = decltype(window_of(weight_of<first_weight<Segments, I>()>(s), window));
        using WJ = decltype(window_of(weight_of<first_weight<Segments, J>()>(s), window));
        if constexpr (!Segments::empty(J) && Segments::served(J) == 1 && Same<WJ, WI>::value) {
            if (segment == J) {
                rows = s.rows[J];
                weight = window_of(weight_of<first_weight<Segments, J>()>(s), window);
                seg_base = firsts[J];
                return true;
            }
        }
        return gemv_part_select<I, J + 1>(segment, s, window, firsts, rows, weight, seg_base);
    }
    return false;
}

// Every output's parts, added in part order, through its segment's epilogue.
template <int I, class Segments>
__device__ __forceinline__ void store_part_sum(const Segments &s, unsigned m, u64 n, float sum) {
    out_of<I>(s)(m, n, sum, 0.0f);
}

template <int I, class Shape, u64 GRID, int RESIDENCY, class Src, class Segments, class Shared>
__device__ __forceinline__ void gemv_parts_dispatch(Shared &shared, const Src &src, u32 M, u64 kblocks, u64 group,
                                                    u64 window, int segment, float *partials, u64 part_row,
                                                    u64 part_base, const u64 *firsts, const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        using WI = decltype(weight_of<first_weight<Segments, I>()>(*(const Segments *)nullptr));
        if constexpr (!Segments::empty(I) && !part_weight_handled<0, I, Segments, WI>()) {
            static_assert(Segments::served(I) == 1, "a parts projection's segments are unpaired");
            u64 rows = 0;
            u64 seg_base = 0;
            auto weight = window_of(weight_of<first_weight<Segments, I>()>(s), window);
            if (gemv_part_select<I, I>(segment, s, window, firsts, rows, weight, seg_base)) {
                const PartPartial partial{partials, part_row, part_base + seg_base};
                gemv_segment_ready<Shape, GRID, RESIDENCY>(shared, src, M, kblocks, group, rows, weight, NoWeight{},
                                                           partial);
                return;
            }
        }
        gemv_parts_dispatch<I + 1, Shape, GRID, RESIDENCY>(shared, src, M, kblocks, group, window, segment, partials,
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
// reduction across every block in the part (`arrivals + block_in_part`).
template <class Shape, class Segments>
__device__ __forceinline__ u64 gemv_parts_blocks_per_part(const Segments &s) {
    u64 blocks = 0;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i)
        blocks += (gemv_segment_groups<Shape>(s.rows[i]) + Shape::GROUPS - 1) / Shape::GROUPS;
    return blocks;
}

template <int NB, int KSPLIT, int PARTS, u64 PART_K, class Part, u64 GRID = 0, int RESIDENCY = 1, int WARPS = 8,
          bool SINGLE_ROW = false, class Row, class Rows, class Segments>
__device__ __forceinline__ void gemv_parts(const Row &row, const Rows &rows, float *partials, unsigned *arrivals, u32 M,
                                           const Segments &s) {
    using Shape = GemvShape<WARPS, 1, KSPLIT, NB>;
    using TrellisWeights = TrellisWeightsOf<typename Segments::Weights>;
    using Points = typename element::Select<
        TrellisWeights::any,
        typename TrellisOpPointsOf<Op, typename Segments::Weights>::type,
        typename PointsOf<Types<>>::type>::type;
    __shared__ GemvShared<Shape, typename GemvSource<Part>::type, 0, Points> shared;
    if constexpr (TrellisWeights::any)
        stage_trellis_op_points<Op>(typename Segments::Weights{});
    u64 groups[Segments::COUNT], firsts[Segments::COUNT];
    u64 outputs = 0, blocks_per_part = 0;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i) {
        groups[i] = gemv_segment_groups<Shape>(s.rows[i]);
        firsts[i] = outputs;
        outputs += s.rows[i];
        blocks_per_part += (groups[i] + Shape::GROUPS - 1) / Shape::GROUPS;
    }
    const unsigned subparts = (unsigned)((u64)gridDim.x / ((u64)PARTS * blocks_per_part));
    if (subparts > 1u && (PART_K % ((u64)subparts * 256ull)) != 0ull)
        __trap();
    const unsigned total_parts = (unsigned)PARTS * subparts;
    const u64 kblocks = (PART_K / (u64)subparts) / 64;
    const u64 part = (u64)blockIdx.x / blocks_per_part;
    const u64 block_in_part = (u64)blockIdx.x % blocks_per_part;
    const unsigned stream = (unsigned)(part / subparts);
    const unsigned sub = (unsigned)(part % subparts);
    const bool first = (sub == 0u) && (block_in_part == 0u);
    int blk_segment = Segments::COUNT;
    u64 blk_group0 = 0;
    u64 rem = block_in_part;
#pragma unroll
    for (int i = 0; i < Segments::COUNT; ++i) {
        const u64 seg_blocks = (groups[i] + Shape::GROUPS - 1) / Shape::GROUPS;
        if (blk_segment == Segments::COUNT && rem < seg_blocks) {
            blk_segment = i;
            blk_group0 = rem * Shape::GROUPS;
        } else if (blk_segment == Segments::COUNT) {
            rem -= seg_blocks;
        }
    }
    const u64 group = blk_group0 + Shape::group();
    const u64 window = (u64)part * (kblocks / 4);
    const u32 eff_m = SINGLE_ROW ? 1u : M;
    if constexpr (SINGLE_ROW) {
        const auto x = row(stream, sub, subparts, first);
        gemv_parts_dispatch<0, Shape, GRID, RESIDENCY>(shared, x, 1u, kblocks, group, window, blk_segment, partials,
                                                       (u64)total_parts * outputs, (u64)part * outputs, firsts, s);
    } else {
        const auto xs = rows(stream, sub, subparts, first);
        gemv_parts_dispatch<0, Shape, GRID, RESIDENCY>(shared, xs, M, kblocks, group, window, blk_segment, partials,
                                                       (u64)total_parts * outputs, (u64)part * outputs, firsts, s);
    }
    __shared__ unsigned last;
    if (!arrive::last(arrivals + block_in_part, total_parts, &last))
        return;
    if (blk_segment >= Segments::COUNT)
        return;
    const u64 extent = s.rows[blk_segment];
    const u64 n0 = blk_group0 * 16ull;
    if (n0 >= extent)
        return;
    const u64 n_end = min(extent, n0 + 16ull * (u64)Shape::GROUPS);
    const u64 cols = n_end - n0;
    const u64 seg_base = firsts[blk_segment];
    for (u64 item = threadIdx.x; item < (u64)eff_m * cols; item += blockDim.x) {
        const unsigned m = SINGLE_ROW ? 0u : (unsigned)(item / cols);
        const u64 n = n0 + (item % cols);
        float sum = 0.0f;
        for (unsigned p = 0; p < total_parts; ++p)
            sum += __ldcg(partials + ((u64)m * total_parts + p) * outputs + seg_base + n);
        store_part_sum_dispatch<0>(s, blk_segment, m, n, sum);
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
// The order of the int8 rows the GEMM reads (`projection::gemm_s8_entries`),
// in which the stage launch forms the GEMM's rows.
#define PROJECTION_GEMM_ENTRIES (projection::gemm_s8_entries_of<PROJECTION_S8>(PROJECTION_WEIGHT_TYPES{}))
#define PROJECTION_OPERANDS typename projection::op::OperandsOf<OPERAND, PROJECTION_WEIGHT_TYPES>::type

// The group grid z names: literally 0 at G = 1, so every ungrouped address
// and split part compiles to its ungrouped form.
#define PROJECTION_GROUP(z) (PROJECTION_G == 1 ? 0u : (unsigned)(z))

// `stage`: the rows each GEMM reads (group 0's, the forms that stage whole
// rows run only G = 1), from the entry's prologue, or from the rows `ROWS`
// where the rows are `staged` (formed from a source of their own).
#define PROJECTION_STAGE_OF(ROWS)                                                                                  \
    projection::op::stage<PROJECTION_S8, PROJECTION_GEMM_ENTRIES, PROJECTION_OPERANDS, PROJECTION_MIXED_S8,        \
                          (K64 != 0u)>(ROWS, PROJECTION_M, PROJECTION_K, PROJECTION_STAGING, PROJECTION_GROUPS)
#define PROJECTION_STAGE PROJECTION_STAGE_OF(PROJECTION_ROWS(0u))

// A GEMV launch over NB column blocks, group g at grid z (its kernel states
// `__launch_bounds__(256, PROJECTION_GEMV_BLOCKS(KSPLIT, RESIDENCY))` itself,
// which the checker reads).
#define PROJECTION_GEMV_WARPS(KSPLIT)                                                                              \
    (projection::op::gemv_warps<PROJECTION_G, PROJECTION_K, PROJECTION_N, KSPLIT, Pro, PROJECTION_WA,              \
                                PROJECTION_WB>())
#define PROJECTION_GEMV_THREADS(KSPLIT) (PROJECTION_GEMV_WARPS(KSPLIT) * 32)
#define PROJECTION_GEMV_BLOCKS(KSPLIT, RESIDENCY)                                                                  \
    (projection::op::gemv_blocks<KSPLIT, RESIDENCY, PROJECTION_N, PROJECTION_WA, PROJECTION_WB, false,             \
                                 PROJECTION_GEMV_WARPS(KSPLIT),                                                    \
                                 projection::op::gemv_cta_smem<PROJECTION_GEMV_WARPS(KSPLIT), KSPLIT,              \
                                                               PROJECTION_K, Pro, PROJECTION_WA, PROJECTION_WB>()>())
#define PROJECTION_GEMV(NB, KSPLIT, STAGING, GRID, RESIDENCY)                                                      \
    do {                                                                                                           \
        const unsigned group_ = PROJECTION_GROUP(blockIdx.z);                                                      \
        projection::op::gemv<NB, KSPLIT, STAGING, GRID, RESIDENCY, PROJECTION_K, false,                            \
                             ((NB) == 1 ? PROJECTION_GEMV_WARPS(KSPLIT) : 8)>(                                     \
            PROJECTION_ROWS(group_), PROJECTION_STAGING, PROJECTION_GROUPS, (unsigned)PROJECTION_M, PROJECTION_N,  \
            PROJECTION_WEIGHTS(group_), PROJECTION_EPILOGUE(group_));                                              \
    } while (0)
#define PROJECTION_GEMV_GRID(KSPLIT, RESIDENCY)                                                                    \
    (projection::op::gemv_stated_grid<KSPLIT, RESIDENCY, PROJECTION_N, PROJECTION_GEMV_WARPS(KSPLIT)>())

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
                                           PROJECTION_SEGMENTED_GEMV_GRID(KSPLIT, RESIDENCY), false, 8,            \
                                           projection::op::segments_cta_smem<KSPLIT, PROJECTION_K, Pro, Segments>()>())
#define PROJECTION_SEGMENTED_GEMV16_BLOCKS(KSPLIT)                                                                 \
    ((KSPLIT >= 2 && projection::op::gemv_segmented_stated_grid<KSPLIT, 1>(SEGMENT_ROWS) > SEISMIC_MULTIPROCESSORS) \
         ? 2                                                                                                       \
         : 1)
#ifndef PROJECTION_RHT_MODE
#define PROJECTION_RHT_MODE 0
#endif
#ifndef PROJECTION_RHT_MASK
#define PROJECTION_RHT_MASK 0
#endif
#ifndef PROJECTION_UNROTATED
#define PROJECTION_UNROTATED nullptr
#endif
#define PROJECTION_STAGE_DUAL(RHT_MODE_)                                                                           \
    projection::op::stage_dual<(RHT_MODE_), PROJECTION_S8, PROJECTION_GEMM_ENTRIES, PROJECTION_OPERANDS,           \
                               PROJECTION_MIXED_S8, (K64 != 0u)>(PROJECTION_ROWS(0u), PROJECTION_M, PROJECTION_K,  \
                                                                 PROJECTION_STAGING, PROJECTION_UNROTATED,         \
                                                                 PROJECTION_GROUPS)
#define PROJECTION_SEGMENTED_GEMV(NB, KSPLIT, STAGING, GRID, RESIDENCY)                                            \
    projection::op::gemv_segmented<NB, KSPLIT, STAGING, GRID, RESIDENCY, PROJECTION_K, false,                      \
                                   PROJECTION_WEIGHT_TYPES, PROJECTION_RHT_MODE, PROJECTION_RHT_MASK>(             \
        PROJECTION_ROWS(0u), PROJECTION_STAGING, PROJECTION_GROUPS, (unsigned)PROJECTION_M, PROJECTION_SEGMENTS,   \
        (unsigned)PROJECTION_ZERO, PROJECTION_UNROTATED)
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
                                       PROJECTION_INT8_FLAGS, (K64 != 0u), PROJECTION_RHT_MODE,                    \
                                       PROJECTION_RHT_MASK>(                                                       \
            reinterpret_cast<projection::u8 *>(dynamic_shared), staged_, PROJECTION_GROUPS,                        \
            (unsigned)PROJECTION_M, PROJECTION_K, PROJECTION_SEGMENTS, (unsigned)PROJECTION_ZERO, s8_staged_,      \
            PROJECTION_K, PROJECTION_UNROTATED);                                                                   \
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
// smallest power of two in 1..=32 at least `ceil(ordered_rows / (2 * device.units))`
// (for all-ordered launches, targeting 2 blocks/SM so 1 full GPU wave holds up
// to `2 * device.units` blocks), filling every SM without spilling a second wave
// behind `arrive::last`.
template <bool ALL_ORDERED = true>
__host__ __device__ constexpr u32 ordered_tile_const(u64 ordered_rows) {
    const u64 units_bucket =
        ALL_ORDERED ? (SEISMIC_DEVICE_UNITS > 0ull ? (u64)SEISMIC_DEVICE_UNITS * 2ull : 1ull)
                    : (SEISMIC_DEVICE_UNITS >= 2ull ? (u64)SEISMIC_DEVICE_UNITS / 2ull : 1ull);
    const u64 x = (ordered_rows + units_bucket - 1ull) / units_bucket;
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

template <bool ALL_ORDERED = true>
__device__ __forceinline__ u32 ordered_tile(u32, u64 ordered_rows) {
    return ordered_tile_const<ALL_ORDERED>(ordered_rows);
}

template <class WA, bool = WA::DENSE> struct DenseIsBf16 {
    static constexpr bool value = false;
};
template <class WA> struct DenseIsBf16<WA, true> {
    static constexpr bool value = Same<typename WA::Elem, element::Bf16>::value;
};

// Compile-time power-of-two chunk width in {128, 256, 512, 1024} fitting the
// minimum dynamic SMEM guaranteed by `ORDERED_GEMV_SHARED` (`dense.seismic`)
// for the `maxm` bucket (`<= 25.2 KB` so 2+ blocks/SM remain admissible).
template <bool X16 = false, bool W16 = false>
__host__ __device__ constexpr u32 ordered_width(u32 maxm, u32 ot) {
    constexpr u32 X_BYTES = X16 ? 2u : 4u;
    constexpr u32 W_BYTES = W16 ? 2u : 4u;
    constexpr u32 X_PAD = X16 ? 32u : 0u;
    constexpr u32 W_PAD = W16 ? 32u : 8u;
    const u32 eff_maxm = (maxm == 0u) ? 16u : maxm;
    const u32 min_m = (eff_maxm <= 2u) ? eff_maxm : (eff_maxm <= 4u ? 3u : (eff_maxm <= 8u ? 5u : 9u));
    const u32 spec_min_m = (maxm == 0u) ? 1u : min_m;
    const u32 candidates[4] = {1024u, 512u, 256u, 128u};
    for (int c = 0; c < 4; ++c) {
        const u32 w = candidates[c];
        bool ok = true;
        for (u32 m = spec_min_m; m <= eff_maxm; ++m) {
            const u32 dyn_m = 4u * ((m + ot) * 1024u + 8u * ot);
            const u32 floor_m = (m > 2u ? m : 2u) * 1024u;
            const u32 cap_m = dyn_m < 25600u ? dyn_m : 25600u;
            const u32 avail_m = cap_m > floor_m ? cap_m : floor_m;
            if (m * (w + X_PAD) * X_BYTES + ot * (w + W_PAD) * W_BYTES > avail_m) {
                ok = false;
                break;
            }
        }
        if (ok)
            return w;
    }
    return 128u;
}

__device__ __forceinline__ u32 ordered_gemv_pack_bf16x2(float lo, float hi) {
    return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632u);
}

// 4-thread butterfly transpose of 8 contiguous 16-bit elements (`uint4`) per
// thread `q = tid & 3` into `[pkt][u][0..3]` SMEM vectors for `u = 2*q` and
// `u = 2*q + 1`. All 32 warp lanes must enter convergently.
__device__ __forceinline__ void ordered_gemv_transpose_u16(uint4 v, u32 q, uint2 &out_even, uint2 &out_odd) {
    const bool odd_q = (q & 1u) != 0u;
    const u32 self_a = odd_q ? v.y : v.x;
    const u32 send_a = odd_q ? v.x : v.y;
    const u32 recv_a = __shfl_xor_sync(0xffffffffu, send_a, 1);
    const u32 self_b = odd_q ? v.w : v.z;
    const u32 send_b = odd_q ? v.z : v.w;
    const u32 recv_b = __shfl_xor_sync(0xffffffffu, send_b, 1);
    const u32 even_lo = odd_q ? recv_a : self_a;
    const u32 odd_lo = odd_q ? self_a : recv_a;
    const u32 even_hi = odd_q ? recv_b : self_b;
    const u32 odd_hi = odd_q ? self_b : recv_b;
    const u32 p0 = __byte_perm(even_lo, odd_lo, 0x5410u);
    const u32 p1 = __byte_perm(even_lo, odd_lo, 0x7632u);
    const u32 p2 = __byte_perm(even_hi, odd_hi, 0x5410u);
    const u32 p3 = __byte_perm(even_hi, odd_hi, 0x7632u);
    const bool hi_q = (q & 2u) != 0u;
    const u32 keep0 = hi_q ? p2 : p0;
    const u32 keep1 = hi_q ? p3 : p1;
    const u32 recv0 = __shfl_xor_sync(0xffffffffu, hi_q ? p0 : p2, 2);
    const u32 recv1 = __shfl_xor_sync(0xffffffffu, hi_q ? p1 : p3, 2);
    out_even = make_uint2(hi_q ? recv0 : keep0, hi_q ? keep0 : recv0);
    out_odd = make_uint2(hi_q ? recv1 : keep1, hi_q ? keep1 : recv1);
}

__device__ __forceinline__ u32 ordered_gemv_smem_offset(u32 col) {
    return (col & ~31u) + ((col & 7u) << 2u) + ((col >> 3u) & 3u);
}

template <bool USE_U16, class SmemElem>
__device__ __forceinline__ void ordered_gemv_store_pkt(SmemElem *dst, const float (&vals)[4]) {
    if constexpr (USE_U16) {
        *reinterpret_cast<uint2 *>(dst) =
            make_uint2(ordered_gemv_pack_bf16x2(vals[0], vals[1]), ordered_gemv_pack_bf16x2(vals[2], vals[3]));
    } else {
        *reinterpret_cast<float4 *>(dst) = make_float4(vals[0], vals[1], vals[2], vals[3]);
    }
}

template <bool USE_U16, class SmemElem>
__device__ __forceinline__ void ordered_gemv_load_pkt(const SmemElem *src, float (&out)[4]) {
    if constexpr (USE_U16) {
        const uint2 v = *reinterpret_cast<const uint2 *>(src);
        out[0] = seismic_bf16_to_f32(static_cast<u16>(v.x & 0xffffu));
        out[1] = seismic_bf16_to_f32(static_cast<u16>(v.x >> 16u));
        out[2] = seismic_bf16_to_f32(static_cast<u16>(v.y & 0xffffu));
        out[3] = seismic_bf16_to_f32(static_cast<u16>(v.y >> 16u));
    } else {
        const float4 v = *reinterpret_cast<const float4 *>(src);
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
}

template <bool USE_U16, class SmemElem>
__device__ __forceinline__ void ordered_gemv_store_elem(SmemElem *row, u32 col, float val) {
    const u32 off = ordered_gemv_smem_offset(col);
    if constexpr (USE_U16)
        row[off] = static_cast<u16>(__float_as_uint(val) >> 16u);
    else
        row[off] = val;
}

template <bool USE_U16, class SmemElem>
__device__ __forceinline__ float ordered_gemv_load_elem(const SmemElem *row, u32 col) {
    const u32 off = ordered_gemv_smem_offset(col);
    if constexpr (USE_U16)
        return seismic_bf16_to_f32(row[off]);
    else
        return row[off];
}

// One block of the ordered GEMV: `OT` weight rows (`local_tile * OT ..`), each
// owned by an 8-lane group whose lane u accumulates columns u, u + 8, ... in
// ascending order, combined by `ordered_combine8`. All 256 threads cooperate
// to stage compile-time power-of-two `WIDTH`-column chunks in transposed
// `[row][pkt][u][0..3]` layout (16-bit BF16 `uint2` when `Act` / `WA` is BF16,
// else F32 `float4`) with coalesced global loads and bank-conflict-free SMEM
// vector loads, keeping each lane's accumulation order bit-identical.
template <bool PUBLISH, u32 MAXM, u32 OT, class Pro, class WA, class Epi, class PubOut>
__device__ __forceinline__ void ordered_gemv_block_rows(u8 *shared_raw, const Pro &pro, PubOut pub_out, u64 pub_s0,
                                                        u64 pub_s1, bool publish_rows, u32 M, u64 K, u64 N,
                                                        u64 local_tile, const WA &wa, const Epi &epi) {
    static_assert(OT >= 1u && OT <= 32u && (OT & (OT - 1u)) == 0u, "OT must be a power of two in 1..=32");
    constexpr u32 THREADS = 256u;
    constexpr bool X16 = Same<Act, element::Bf16>::value;
    constexpr bool W16 = DenseIsBf16<WA>::value;
    using SmemX = typename element::Select<X16, u16, float>::type;
    using SmemW = typename element::Select<W16, u16, float>::type;
    constexpr u32 WIDTH = ordered_width<X16, W16>(MAXM, OT);
    constexpr u32 WIDTH4 = WIDTH >> 2u;
    constexpr u32 PACKETS = WIDTH >> 5u;
    constexpr u32 PITCH_X = WIDTH + (X16 ? 32u : 0u);
    constexpr u32 PITCH_W = WIDTH + (W16 ? 32u : 8u);
    constexpr u32 ITEMS = OT * PACKETS * 8u;
    constexpr u32 ROUND_W = (ITEMS <= THREADS) ? 1u : ((ITEMS <= 2u * THREADS) ? 2u : 4u);
    constexpr u32 ROUND_X = 2u;
    const u64 x_bytes = (u64)M * PITCH_X * (u64)sizeof(SmemX);
    const u64 w_bytes = (u64)OT * PITCH_W * (u64)sizeof(SmemW);
    const u64 data_bytes = x_bytes + w_bytes;
    require_dynamic_shared(256ull + data_bytes);
    float *smem_inv = reinterpret_cast<float *>(shared_raw);
    u8 *smem_data = shared_raw + 256ull;
    const u32 tid = threadIdx.x;
    const u32 group_id = tid / 8u;
    const u32 u = tid & 7u;
    pro.ordered_inverses(M, smem_inv, 0u, reinterpret_cast<float *>(smem_data), (u32)(data_bytes >> 2u));
    SmemX *smem_x = reinterpret_cast<SmemX *>(smem_data);
    SmemW *smem_w = reinterpret_cast<SmemW *>(smem_data + x_bytes);
    const u64 tile_row = local_tile * OT;
    bool all_x_vec8 = false;
    if constexpr (X16) {
        all_x_vec8 = true;
        for (u32 r = 0u; r < M; ++r)
            all_x_vec8 = all_x_vec8 && pro.can_vec8(r);
    }
    bool wa_vec16 = false;
    if constexpr (W16) {
        wa_vec16 = (wa.col_stride == 1ull) && ((reinterpret_cast<u64>(wa.base) & 15ull) == 0ull) &&
                   ((wa.stride & 7ull) == 0ull);
    }
    constexpr u32 GROUPS = 32u;
    constexpr u32 GROUPS_PER_W = (MAXM <= 1u || OT >= GROUPS) ? 1u : (GROUPS / OT);
    constexpr u32 ROWS_PER_G = (MAXM == 0u) ? 16u : ((MAXM + GROUPS_PER_W - 1u) / GROUPS_PER_W);
    const u32 w_idx = (GROUPS_PER_W > 1u) ? (group_id % OT) : group_id;
    const u32 r0 = (GROUPS_PER_W > 1u) ? ((group_id / OT) * ROWS_PER_G) : 0u;
    const u64 w_row = tile_row + w_idx;
    const bool computes = (w_idx < OT) && (w_row < N) && (r0 < M);
    float acc[ROWS_PER_G];
#pragma unroll
    for (u32 dr = 0u; dr < ROWS_PER_G; ++dr)
        acc[dr] = 0.0f;
    for (u64 k0 = 0; k0 < K; k0 += WIDTH) {
        if (k0 + WIDTH <= K) {
            bool handled_x = false;
            if constexpr (X16) {
                if (all_x_vec8) {
                    handled_x = true;
                    const u32 total_q = M * PACKETS * 4u;
                    constexpr u32 ROUND_XQ = 1u;
                    const u32 q = tid & 3u;
                    for (u32 base = 0u; base < total_q; base += ROUND_XQ * THREADS) {
                        uint4 packed[ROUND_XQ];
                        bool act[ROUND_XQ];
                        u32 qr[ROUND_XQ], qpkt[ROUND_XQ];
#pragma unroll
                        for (u32 b = 0u; b < ROUND_XQ; ++b) {
                            const u32 i = base + b * THREADS + tid;
                            act[b] = i < total_q;
                            qr[b] = (i >> 2u) / PACKETS;
                            qpkt[b] = (i >> 2u) & (PACKETS - 1u);
                            if (act[b]) {
                                const u64 col = k0 + ((u64)qpkt[b] << 5u) + ((u64)q << 3u);
                                float vals[8];
                                pro.ordered_at8(qr[b], col, smem_inv[qr[b]], vals);
                                if constexpr (PUBLISH) {
                                    if (publish_rows) {
                                        if (pub_s1 == 1ull) {
                                            pub_out.template put_span<8>((u64)qr[b] * pub_s0 + col, vals);
                                        } else {
#pragma unroll
                                            for (u32 j = 0u; j < 8u; ++j)
                                                pub_out.put((u64)qr[b] * pub_s0 + (col + j) * pub_s1, vals[j]);
                                        }
                                    }
                                }
                                packed[b] = make_uint4(ordered_gemv_pack_bf16x2(vals[0], vals[1]),
                                                       ordered_gemv_pack_bf16x2(vals[2], vals[3]),
                                                       ordered_gemv_pack_bf16x2(vals[4], vals[5]),
                                                       ordered_gemv_pack_bf16x2(vals[6], vals[7]));
                            } else {
                                packed[b] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
#pragma unroll
                        for (u32 b = 0u; b < ROUND_XQ; ++b) {
                            uint2 even, odd;
                            ordered_gemv_transpose_u16(packed[b], q, even, odd);
                            if (act[b]) {
                                SmemX *dst = smem_x + qr[b] * PITCH_X + (qpkt[b] << 5u) + ((q << 1u) << 2u);
                                *reinterpret_cast<uint2 *>(dst) = even;
                                *reinterpret_cast<uint2 *>(dst + 4u) = odd;
                            }
                        }
                    }
                }
            }
            if (!handled_x) {
                const u32 total4 = M * WIDTH4;
                for (u32 base = 0u; base < total4; base += ROUND_X * THREADS) {
                    float vals[ROUND_X][4];
#pragma unroll
                    for (u32 b = 0u; b < ROUND_X; ++b) {
                        const u32 i = base + b * THREADS + tid;
                        if (i < total4) {
                            const u32 r = i / WIDTH4;
                            const u32 c = (i & (WIDTH4 - 1u)) << 2u;
                            if (pro.can_vec4(r)) {
                                pro.ordered_at4(r, k0 + c, smem_inv[r], vals[b]);
                            } else {
#pragma unroll
                                for (u32 j = 0u; j < 4u; ++j)
                                    vals[b][j] = pro.ordered_at(r, k0 + c + j, smem_inv[r]);
                            }
                        }
                    }
#pragma unroll
                    for (u32 b = 0u; b < ROUND_X; ++b) {
                        const u32 i = base + b * THREADS + tid;
                        if (i < total4) {
                            const u32 r = i / WIDTH4;
                            const u32 c = (i & (WIDTH4 - 1u)) << 2u;
#pragma unroll
                            for (u32 j = 0u; j < 4u; ++j)
                                ordered_gemv_store_elem<X16>(smem_x + r * PITCH_X, c + j, vals[b][j]);
                            if constexpr (PUBLISH) {
                                if (publish_rows) {
                                    if (pub_s1 == 1ull) {
                                        pub_out.template put_span<4>((u64)r * pub_s0 + k0 + c, vals[b]);
                                    } else {
#pragma unroll
                                        for (u32 j = 0u; j < 4u; ++j)
                                            pub_out.put((u64)r * pub_s0 + (k0 + c + j) * pub_s1, vals[b][j]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (W16 && wa_vec16) {
                if constexpr (W16) {
                    constexpr u32 W_QUADS = OT * PACKETS * 4u;
                    constexpr u32 ROUND_WQ = (W_QUADS <= THREADS) ? 1u : ((W_QUADS <= 2u * THREADS) ? 2u : 4u);
                    const u32 q = tid & 3u;
                    for (u32 base = 0u; base < W_QUADS; base += ROUND_WQ * THREADS) {
                        uint4 wv[ROUND_WQ];
                        bool act[ROUND_WQ];
                        u32 wr[ROUND_WQ], pkt[ROUND_WQ];
#pragma unroll
                        for (u32 b = 0u; b < ROUND_WQ; ++b) {
                            const u32 i = base + b * THREADS + tid;
                            wr[b] = (i >> 2u) / PACKETS;
                            pkt[b] = (i >> 2u) & (PACKETS - 1u);
                            act[b] = (i < W_QUADS) && (tile_row + wr[b] < N);
                            if (act[b]) {
                                const u64 col = k0 + ((u64)pkt[b] << 5u) + ((u64)q << 3u);
                                wv[b] = *reinterpret_cast<const uint4 *>(
                                    wa.base + ((tile_row + wr[b]) * wa.stride + col) * 2ull);
                            } else {
                                wv[b] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
#pragma unroll
                        for (u32 b = 0u; b < ROUND_WQ; ++b) {
                            uint2 even, odd;
                            ordered_gemv_transpose_u16(wv[b], q, even, odd);
                            if (act[b]) {
                                SmemW *dst = smem_w + wr[b] * PITCH_W + (pkt[b] << 5u) + ((q << 1u) << 2u);
                                *reinterpret_cast<uint2 *>(dst) = even;
                                *reinterpret_cast<uint2 *>(dst + 4u) = odd;
                            }
                        }
                    }
                }
            } else {
                for (u32 base = 0u; base < ITEMS; base += ROUND_W * THREADS) {
                    float wv[ROUND_W][4];
#pragma unroll
                    for (u32 b = 0u; b < ROUND_W; ++b) {
                        const u32 i = base + b * THREADS + tid;
                        if (i < ITEMS) {
                            const u32 wr = (i >> 3u) / PACKETS;
                            const u32 pkt = (i >> 3u) & (PACKETS - 1u);
                            if (tile_row + wr < N)
                                packets::row_packet8(wa, tile_row + wr, N, (k0 >> 5u) + pkt, K, i & 7u, wv[b]);
                        }
                    }
#pragma unroll
                    for (u32 b = 0u; b < ROUND_W; ++b) {
                        const u32 i = base + b * THREADS + tid;
                        if (i < ITEMS) {
                            const u32 wr = (i >> 3u) / PACKETS;
                            const u32 pkt = (i >> 3u) & (PACKETS - 1u);
                            if (tile_row + wr < N) {
                                ordered_gemv_store_pkt<W16>(
                                    smem_w + wr * PITCH_W + (pkt << 5u) + ((i & 7u) << 2u), wv[b]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (computes) {
                const SmemW *w_base = smem_w + w_idx * PITCH_W;
                if constexpr (ROWS_PER_G == 1u) {
                    const SmemX *x_base = smem_x + r0 * PITCH_X;
#pragma unroll 4
                    for (u32 pkt = 0u; pkt < PACKETS; ++pkt) {
                        float xv[4], wv[4];
                        ordered_gemv_load_pkt<X16>(x_base + (pkt << 5u) + (u << 2u), xv);
                        ordered_gemv_load_pkt<W16>(w_base + (pkt << 5u) + (u << 2u), wv);
                        acc[0] = seismic_fma_rn(xv[0], wv[0], acc[0]);
                        acc[0] = seismic_fma_rn(xv[1], wv[1], acc[0]);
                        acc[0] = seismic_fma_rn(xv[2], wv[2], acc[0]);
                        acc[0] = seismic_fma_rn(xv[3], wv[3], acc[0]);
                    }
                } else {
                    for (u32 pkt = 0u; pkt < PACKETS; ++pkt) {
                        float wv[4];
                        ordered_gemv_load_pkt<W16>(w_base + (pkt << 5u) + (u << 2u), wv);
#pragma unroll
                        for (u32 dr = 0u; dr < ROWS_PER_G; ++dr) {
                            if (r0 + dr < M) {
                                float xv[4];
                                ordered_gemv_load_pkt<X16>(smem_x + (r0 + dr) * PITCH_X + (pkt << 5u) + (u << 2u), xv);
                                acc[dr] = seismic_fma_rn(xv[0], wv[0], acc[dr]);
                                acc[dr] = seismic_fma_rn(xv[1], wv[1], acc[dr]);
                                acc[dr] = seismic_fma_rn(xv[2], wv[2], acc[dr]);
                                acc[dr] = seismic_fma_rn(xv[3], wv[3], acc[dr]);
                            }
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
                ordered_gemv_store_elem<X16>(smem_x + r * PITCH_X, c, val);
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
                    ordered_gemv_store_pkt<W16>(smem_w + wr * PITCH_W + (pkt << 5u) + ((i & 7u) << 2u), wv);
                }
            }
            __syncthreads();
            if (computes) {
                const SmemW *w = smem_w + w_idx * PITCH_W;
                if constexpr (ROWS_PER_G == 1u) {
                    const SmemX *xr = smem_x + r0 * PITCH_X;
                    for (u32 col = u; col < chunk; col += 8u)
                        acc[0] = seismic_fma_rn(ordered_gemv_load_elem<X16>(xr, col),
                                                ordered_gemv_load_elem<W16>(w, col), acc[0]);
                } else {
                    for (u32 col = u; col < chunk; col += 8u) {
                        const float wval = ordered_gemv_load_elem<W16>(w, col);
#pragma unroll
                        for (u32 dr = 0u; dr < ROWS_PER_G; ++dr) {
                            if (r0 + dr < M)
                                acc[dr] = seismic_fma_rn(
                                    ordered_gemv_load_elem<X16>(smem_x + (r0 + dr) * PITCH_X, col), wval, acc[dr]);
                        }
                    }
                }
            }
        }
        if (k0 + WIDTH < K)
            __syncthreads();
    }
    if (computes) {
#pragma unroll
        for (u32 dr = 0u; dr < ROWS_PER_G; ++dr) {
            if (ROWS_PER_G == 1u || r0 + dr < M) {
                const float sum = ordered_combine8(acc[dr]);
                if (u == 0u)
                    epi(r0 + dr, w_row, sum, 0.0f);
            }
        }
    }
}

template <bool PUBLISH, u64 ORDERED_ROWS, u32 MAXM = 0u, bool ALL_ORDERED = true, class Pro, class WA, class Epi,
          class PubOut>
__device__ __forceinline__ void ordered_gemv_block(u8 *shared_raw, const Pro &pro, PubOut pub_out, u64 pub_s0,
                                                   u64 pub_s1, bool publish_rows, u32 M, u64 K, u64 N,
                                                   u64 local_tile, const WA &wa, const Epi &epi) {
    constexpr u32 OT = ordered_tile_const<ALL_ORDERED>(ORDERED_ROWS);
    if constexpr (MAXM != 0u) {
        ordered_gemv_block_rows<PUBLISH, MAXM, OT>(shared_raw, pro, pub_out, pub_s0, pub_s1, publish_rows, M, K, N,
                                                   local_tile, wa, epi);
    } else if (M <= 1u)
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

template <class UnordPro> __host__ __device__ constexpr u64 ordered_inblock_row_bytes(u64 K) {
    if constexpr (FP4_MMA && nvfp4_rows<UnordPro>::value)
        return (PackedRows::global(K) + 4ull + 15ull) & ~15ull;
    else
        return K * (u64)Act::bytes;
}

template <class UnordPro, unsigned TPW, unsigned KSPLIT>
__host__ __device__ constexpr u64 ordered_inblock_cap() {
    const u64 stage_base = (KSPLIT > 1u) ? 8192ull * TPW : 32ull;
    const u64 room = (SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP > stage_base + 16ull)
                         ? (SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP - stage_base - 16ull)
                         : 0ull;
    return room < 32768ull ? room : 32768ull;
}

template <class UnordPro, unsigned TPW, unsigned KSPLIT>
__device__ __forceinline__ bool ordered_inblock_staged(u32 M, u64 K) {
    if constexpr (!UnordPro::STAGED)
        return false;
    else
        return M > 1u && M <= 8u &&
               (u64)M * ordered_inblock_row_bytes<UnordPro>(K) <= ordered_inblock_cap<UnordPro, TPW, KSPLIT>();
}

template <class UnordPro, unsigned TPW, unsigned KSPLIT, u32 MAXM, u64 K>
__host__ __device__ constexpr int ordered_inblock_mode() {
    if constexpr (!UnordPro::STAGED || MAXM == 1u || MAXM > 8u)
        return -1;
    else {
        const u64 cap = ordered_inblock_cap<UnordPro, TPW, KSPLIT>();
        const u64 row_bytes = ordered_inblock_row_bytes<UnordPro>(K);
        if constexpr (MAXM == 0u)
            return 2ull * row_bytes <= cap ? 0 : -1;
        else if ((u64)MAXM * row_bytes <= cap)
            return 1;
        else if (2ull * row_bytes <= cap)
            return 0;
        else
            return -1;
    }
}

template <class Segments> __host__ __device__ constexpr bool segments_all_ordered() {
    const bool seg_ord[8] = {SEISMIC_SEGMENT_ORDERED_0 != 0, SEISMIC_SEGMENT_ORDERED_1 != 0,
                             SEISMIC_SEGMENT_ORDERED_2 != 0, SEISMIC_SEGMENT_ORDERED_3 != 0,
                             SEISMIC_SEGMENT_ORDERED_4 != 0, SEISMIC_SEGMENT_ORDERED_5 != 0,
                             SEISMIC_SEGMENT_ORDERED_6 != 0, SEISMIC_SEGMENT_ORDERED_7 != 0};
    for (int i = 0; i < Segments::COUNT; ++i)
        if (!seg_ord[i])
            return false;
    return true;
}

template <int I> __host__ __device__ constexpr bool segment_is_ordered() {
    return I == 0   ? (SEISMIC_SEGMENT_ORDERED_0 != 0)
           : I == 1 ? (SEISMIC_SEGMENT_ORDERED_1 != 0)
           : I == 2 ? (SEISMIC_SEGMENT_ORDERED_2 != 0)
           : I == 3 ? (SEISMIC_SEGMENT_ORDERED_3 != 0)
           : I == 4 ? (SEISMIC_SEGMENT_ORDERED_4 != 0)
           : I == 5 ? (SEISMIC_SEGMENT_ORDERED_5 != 0)
           : I == 6 ? (SEISMIC_SEGMENT_ORDERED_6 != 0)
                    : (SEISMIC_SEGMENT_ORDERED_7 != 0);
}

template <class Segments, int I = 0>
__host__ __device__ constexpr bool segments_unordered_has_trellis_op() {
    if constexpr (I >= Segments::COUNT) {
        return false;
    } else if constexpr (Segments::empty(I) || segment_is_ordered<I>()) {
        return segments_unordered_has_trellis_op<Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            return is_trellis_op_weight<WA>() || is_trellis_op_weight<WB>() ||
                   segments_unordered_has_trellis_op<Segments, I + 1>();
        } else {
            return is_trellis_op_weight<WA>() || segments_unordered_has_trellis_op<Segments, I + 1>();
        }
    }
}
template <class Segments, int I = 0>
__host__ __device__ constexpr bool segments_unordered_has_trellis_raw() {
    if constexpr (I >= Segments::COUNT) {
        return false;
    } else if constexpr (Segments::empty(I) || segment_is_ordered<I>()) {
        return segments_unordered_has_trellis_raw<Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            return is_trellis_raw_weight<WA>() || is_trellis_raw_weight<WB>() ||
                   segments_unordered_has_trellis_raw<Segments, I + 1>();
        } else {
            return is_trellis_raw_weight<WA>() || segments_unordered_has_trellis_raw<Segments, I + 1>();
        }
    }
}

template <class Segments, int I = 0>
__host__ __device__ constexpr u64 segments_unordered_shared_row_non_trellis_table_reserve() {
    if constexpr (I >= Segments::COUNT) {
        return 0ull;
    } else {
        constexpr u64 rest = segments_unordered_shared_row_non_trellis_table_reserve<Segments, I + 1>();
        if constexpr (Segments::empty(I) || segment_is_ordered<I>()) {
            return rest;
        } else {
            constexpr int A = first_weight<Segments, I>();
            using WA = typename TypeAt<A, typename Segments::Weights>::type;
            constexpr u64 wa_res = shared_row_non_trellis_table_reserve<WA>();
            if constexpr (Segments::served(I) == 2) {
                using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
                return wa_res + shared_row_non_trellis_table_reserve<WB>() + rest;
            } else {
                return wa_res + rest;
            }
        }
    }
}
template <class Segments> __host__ __device__ constexpr u64 segments_unordered_shared_row_table_reserve() {
    return (segments_unordered_has_trellis_op<Segments>() ? 8192ull : 0ull) +
           (segments_unordered_has_trellis_raw<Segments>() ? 4096ull : 0ull) +
           segments_unordered_shared_row_non_trellis_table_reserve<Segments>();
}

template <class Segments, int I = 0> __host__ __device__ constexpr bool segments_unordered_has_bias() {
    if constexpr (I >= Segments::COUNT) {
        return false;
    } else if constexpr (Segments::empty(I) || segment_is_ordered<I>()) {
        return segments_unordered_has_bias<Segments, I + 1>();
    } else {
        constexpr int A = first_weight<Segments, I>();
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        if constexpr (Segments::served(I) == 2) {
            using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
            return weight_has_bias<WA>() || weight_has_bias<WB>() || segments_unordered_has_bias<Segments, I + 1>();
        } else {
            return weight_has_bias<WA>() || segments_unordered_has_bias<Segments, I + 1>();
        }
    }
}
template <class Segments> __host__ __device__ constexpr u64 segments_unordered_shared_row_pair_bytes() {
    return segments_unordered_has_bias<Segments>() ? (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES : 4ull;
}

// Matches `ORDERED_SHARED_ROW_FITS` in `dense.seismic`.
template <u64 K, class Segments> __host__ __device__ constexpr bool ordered_shared_row_fits() {
    constexpr u64 pair_bytes = segments_unordered_shared_row_pair_bytes<Segments>();
    const u64 aligned_row = (K * pair_bytes / 2ull + 15ull) & ~15ull;
    const u64 need =
        aligned_row + 16384ull + 4096ull + segments_unordered_shared_row_table_reserve<Segments>();
    return need <= (u64)SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP;
}

template <int I, bool PUBLISH, u64 K, u64 ORDERED_ROWS, unsigned TPW, unsigned KSPLIT, u32 MAXM = 0u, class ProFn,
          class UnordPro, class PubOut, class Segments>
__device__ __forceinline__ void ordered_gemv_segment_of(u8 *shared_raw, const ProFn &pro_fn, const UnordPro &unord_pro,
                                                        const u8 *staged, PubOut pub_out, u64 pub_s0, u64 pub_s1,
                                                        bool publish_rows, u32 M, u64 local, const Segments &s) {
    constexpr int A = first_weight<Segments, I>();
    constexpr bool ALL_ORDERED = segments_all_ordered<Segments>();
    if constexpr (Segments::served(I) == 2) {
        constexpr int ORDERED_NB = (SEISMIC_CONST_VERIFY_ROWS + 7) / 8;
        static_assert(ORDERED_NB * 8 >= SEISMIC_CONST_VERIFY_ROWS, "ordered_gemv_segment_of must cover VERIFY_ROWS");
        using WA = typename TypeAt<A, typename Segments::Weights>::type;
        using WB = typename TypeAt<A + 1, typename Segments::Weights>::type;
        using AllReaders = typename GemvPointReaders<false, WA, WB>::type;
        using TrellisReaders = TrellisWeightsOf<AllReaders>;
        using Points = typename element::Select<
            TrellisReaders::any,
            typename TrellisOpPointsOf<Op, AllReaders>::type,
            typename PointsOf<Types<>>::type>::type;
        using Shape = GemvShape<8, TPW, KSPLIT, ORDERED_NB>;
        using Shape1 = GemvShape<8, TPW, KSPLIT, 1>;
        using Shared = GemvShared<Shape, typename GemvSource<UnordPro>::type, 0, Points>;
        using Shared1 = GemvShared<Shape1, typename GemvSource<UnordPro>::type, 0, Points>;
        static_assert(sizeof(Shared1) <= sizeof(Shared) && alignof(Shared1) <= alignof(Shared),
                      "Shape1 GemvShared fits inside Shape GemvShared");
        static_assert(alignof(Shared) <= 16, "dynamic_shared alignment covers GemvShared");
        if constexpr (TrellisReaders::any)
            stage_trellis_op_points<Op>(AllReaders{});
        const u64 group = local * Shape::GROUPS + Shape::group();
        auto run_external = [&]() {
            require_dynamic_shared(sizeof(Shared1));
            gemv_segment_ready<Shape1>(*reinterpret_cast<Shared1 *>(shared_raw),
                                       [&] { return GemvSource<UnordPro>::make(unord_pro, K, staged); }, M, K / 64,
                                       group, s.rows[I], weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
        };
        auto run_m1 = [&]() {
            if constexpr (ordered_shared_row_fits<K, Segments>()) {
                constexpr u64 pair_bytes = segments_unordered_shared_row_pair_bytes<Segments>();
                const u64 offset = (K * pair_bytes / 2 + 15ull) & ~15ull;
                require_dynamic_shared(offset + sizeof(Shared1));
                gemv_segment_ready<Shape1>(*reinterpret_cast<Shared1 *>(shared_raw + offset),
                                           [&] { return shared_row<pair_bytes>(unord_pro, K); }, 1u, K / 64, group,
                                           s.rows[I], weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
            } else {
                run_external();
            }
        };
        auto run_inblock = [&]() {
            const u64 stage_offset = (sizeof(Shared1) + 15ull) & ~15ull;
            const u64 row_bytes = ordered_inblock_row_bytes<UnordPro>(K);
            require_dynamic_shared(stage_offset + (u64)M * row_bytes);
            u8 *const stage_buf = shared_raw + stage_offset;
            // Compute per-row inverses once and form M rows into dynamic SMEM
            // before entering gemv_segment_ready so GemvStage registers do not
            // overlap row staging and Packed/Plain omits GemvSource<UnordPro>.
            float *const invs = reinterpret_cast<float *>(shared_raw);
            prescale_ordered_inverses(unord_pro, M, invs, reinterpret_cast<float *>(stage_buf),
                                      (u32)((u64)M * row_bytes / 4ull));
            const auto prescaled = prescale_ordered_pro(unord_pro, invs);
            for (u32 m = 0u; m < M; ++m) {
                if constexpr (FP4_MMA && nvfp4_rows<UnordPro>::value)
                    form_packed_row(prescaled, m, K, stage_buf + (u64)m * row_bytes);
                else
                    form_row<Act>(prescaled, m, K, stage_buf);
                __syncthreads();
            }
            gemv_segment_ready<Shape1>(
                *reinterpret_cast<Shared1 *>(shared_raw),
                [&] {
                    if constexpr (FP4_MMA && nvfp4_rows<UnordPro>::value)
                        return PackedPlain{stage_buf, row_bytes / 2};
                    else
                        return Plain<Act, AllRows>{stage_buf, K, AllRows{}};
                },
                M, K / 64, group, s.rows[I], weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
        };
        auto run_m8 = [&]() {
            constexpr int MODE = ordered_inblock_mode<UnordPro, TPW, KSPLIT, MAXM, K>();
            if constexpr (MODE > 0) {
                run_inblock();
            } else if constexpr (MODE < 0) {
                run_external();
            } else if (ordered_inblock_staged<UnordPro, TPW, KSPLIT>(M, K)) {
                run_inblock();
            } else {
                run_external();
            }
        };
        auto run_wide = [&]() {
            require_dynamic_shared(sizeof(Shared));
            gemv_segment_ready<Shape>(*reinterpret_cast<Shared *>(shared_raw),
                                      [&] { return GemvSource<UnordPro>::make(unord_pro, K, staged); }, M, K / 64,
                                      group, s.rows[I], weight_of<A>(s), weight_of<A + 1>(s), out_of<I>(s));
        };
        if constexpr (MAXM == 1u) {
            run_m1();
        } else if constexpr (MAXM >= 2u && MAXM <= 8u) {
            run_m8();
        } else if constexpr (MAXM > 8u) {
            run_wide();
        } else if (M == 1u) {
            run_m1();
        } else if (M <= 8u) {
            run_m8();
        } else {
            run_wide();
        }
    } else if constexpr (!PUBLISH) {
        if (pub_s1 == 1ull) {
            ordered_gemv_block<false, ORDERED_ROWS, MAXM, ALL_ORDERED>(
                shared_raw, Plain<Act, AllRows>{pub_out.stored(), pub_s0, AllRows{}}, pub_out, pub_s0, pub_s1, false,
                M, K, s.rows[I], local, weight_of<A>(s), out_of<I>(s));
        } else {
            ordered_gemv_block<false, ORDERED_ROWS, MAXM, ALL_ORDERED>(shared_raw, pro_fn(SegmentIndex<I>{}), pub_out,
                                                                       pub_s0, pub_s1, false, M, K, s.rows[I], local,
                                                                       weight_of<A>(s), out_of<I>(s));
        }
    } else {
        ordered_gemv_block<true, ORDERED_ROWS, MAXM, ALL_ORDERED>(shared_raw, pro_fn(SegmentIndex<I>{}), pub_out,
                                                                  pub_s0, pub_s1, publish_rows, M, K, s.rows[I], local,
                                                                  weight_of<A>(s), out_of<I>(s));
    }
}

template <int I, bool PUBLISH, u64 K, u64 ORDERED_ROWS, unsigned TPW, unsigned KSPLIT, u32 MAXM = 0u, class ProFn,
          class UnordPro, class PubOut, class Segments>
__device__ __forceinline__ void ordered_gemv_segmented_dispatch(u8 *shared_raw, const ProFn &pro_fn,
                                                                const UnordPro &unord_pro, const u8 *staged,
                                                                PubOut pub_out, u64 pub_s0, u64 pub_s1, bool pub,
                                                                u32 M, u64 local, int segment, const Segments &s) {
    if constexpr (I < Segments::COUNT) {
        if (segment == I) {
            if constexpr (!Segments::empty(I))
                ordered_gemv_segment_of<I, PUBLISH, K, ORDERED_ROWS, TPW, KSPLIT, MAXM>(
                    shared_raw, pro_fn, unord_pro, staged, pub_out, pub_s0, pub_s1, pub, M, local, s);
            return;
        }
        ordered_gemv_segmented_dispatch<I + 1, PUBLISH, K, ORDERED_ROWS, TPW, KSPLIT, MAXM>(
            shared_raw, pro_fn, unord_pro, staged, pub_out, pub_s0, pub_s1, pub, M, local, segment, s);
    }
}

template <bool PUBLISH, u64 K, u64 ORDERED_ROWS, unsigned TPW = 1, unsigned KSPLIT = 1, u32 MAXM = 0u, class ProFn,
          class UnordPro, class PubOut, class Segments>
__device__ __forceinline__ u64 ordered_gemv_segmented_each(u8 *shared_raw, const ProFn &pro_fn,
                                                           const UnordPro &unord_pro, const u8 *staged, PubOut pub_out,
                                                           u64 pub_s0, u64 pub_s1, u32 M, const Segments &s,
                                                           unsigned zero_mask, bool enable_publish = true) {
    seismic_dependency_start();
    constexpr u64 UNORD_PER = (8ull / KSPLIT) * (16ull * TPW);
    const bool seg_ord[8] = {SEISMIC_SEGMENT_ORDERED_0 != 0, SEISMIC_SEGMENT_ORDERED_1 != 0,
                             SEISMIC_SEGMENT_ORDERED_2 != 0, SEISMIC_SEGMENT_ORDERED_3 != 0,
                             SEISMIC_SEGMENT_ORDERED_4 != 0, SEISMIC_SEGMENT_ORDERED_5 != 0,
                             SEISMIC_SEGMENT_ORDERED_6 != 0, SEISMIC_SEGMENT_ORDERED_7 != 0};
    const u32 ot = ordered_tile<segments_all_ordered<Segments>()>(M, ORDERED_ROWS);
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
    const bool pub = enable_publish && blockIdx.x == 0;
    ordered_gemv_segmented_dispatch<0, PUBLISH, K, ORDERED_ROWS, TPW, KSPLIT, MAXM>(
        shared_raw, pro_fn, unord_pro, staged, pub_out, pub_s0, pub_s1, pub, M, local, segment, s);
    return ordered_tiles;
}

template <class Pro> struct SamePro {
    const Pro &pro;
    template <class Tag> __device__ __forceinline__ const Pro &operator()(Tag) const { return pro; }
};

template <class UnordPro, class Out, class Norm, class Rows>
__device__ __forceinline__ void ordered_stage_with_publish(const OrderedRms<Norm, Rows> &raw,
                                                             const UnordPro &unord_pro, u32 m, u64 K, u8 *staged,
                                                             Out pub_out, u64 pub_s0, u64 pub_s1) {
    if constexpr ((FP4_MMA && nvfp4_rows<UnordPro>::value) || rht_mode_of<UnordPro>::value != 0) {
        form_gemv_row(unord_pro, m, K, staged);
        ordered_stage_row(raw, m, K, pub_out, pub_s0, pub_s1);
    } else {
        ordered_stage_row_dual(raw, m, K, element::out_over_scratch<Act>(staged), K, 1ull, true, raw, pub_out, pub_s0,
                               pub_s1);
    }
}

template <class UnordPro, class Out, class Norm, class Rows, u64 PARTS>
__device__ __forceinline__ void ordered_stage_with_publish(const OrderedSummed<Norm, Rows, PARTS> &raw,
                                                             const UnordPro &unord_pro, u32 m, u64 K, u8 *staged,
                                                             Out pub_out, u64 pub_s0, u64 pub_s1) {
    form_gemv_row(unord_pro, m, K, staged);
    ordered_stage_row(raw, m, K, pub_out, pub_s0, pub_s1);
}

template <bool PUBLISH, u64 K, u64 ORDERED_ROWS, unsigned TPW = 1, unsigned KSPLIT = 1, u32 MAXM = 0u, class Pro,
          class UnordPro, class PubOut, class Segments>
__device__ __forceinline__ u64 ordered_gemv_segmented(u8 *shared_raw, const Pro &pro, const UnordPro &unord_pro,
                                                      const u8 *staged, PubOut pub_out, u64 pub_s0, u64 pub_s1, u32 M,
                                                      const Segments &s, unsigned zero_mask,
                                                      bool enable_publish = true) {
    return ordered_gemv_segmented_each<PUBLISH, K, ORDERED_ROWS, TPW, KSPLIT, MAXM>(
        shared_raw, SamePro<Pro>{pro}, unord_pro, staged, pub_out, pub_s0, pub_s1, M, s, zero_mask, enable_publish);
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
