// Decode expansion of gated experts (M <= VERIFY_ROWS), shared by
// `routed_gate_up` and `routed_gate_up_part`: threadgroup row y = choice
// (m, k), a K1 paired GEMV over the feature tile of expert routes[m, k]'s gate
// and up rows (its record, `routed::decode_source`: a bank record, or a host
// tier record read in place; a resident layer's, its expert's record) with the
// activation-generic GLU epilogue, the accumulators scaled by the expert's
// `gate_scale`/`up_scale` where those ports are present (static GS, US). Every
// active choice with no record zeroes its row; gathered (GATHERED,
// `routed::gather`), each active record is read once across the active choices
// sharing it.
//
// The includer defines KERNEL_W0, KERNEL_W1, optional PROJECTION_GLU_LIMIT,
// ROUTED_SOURCE_ROWS, ROUTED_GATE_UP_PRODUCT_STRIDE_0..2 and
// ROUTED_GATE_UP_ACTIVE(c, source) (whether flat choice c, reading `source`,
// runs in this pass).
#pragma once
#include "routed.h"
#include "../projection/gemv.h"

// The row both weights take (the normalized row, or NVFP4 operands), formed
// while the GEMV stages it. When `rht_operands` is staged ahead of the
// projection (`RHT != 0`), every expert/tile reads the pre-rotated rows
// directly with `RHT_MODE = 0` instead of re-running `fwht_256` per tile.
constant constexpr int OPERAND_RECIPE =
    projection::OperandRecipe<packets::W0_OPERAND_RECIPE, packets::W1_OPERAND_RECIPE>::RECIPE;
typedef projection::operands<OPERAND_RECIPE> Operands;

#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)
#define ROUTED_GATE_UP_RHT_PARAM device const uchar *rht_operands [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)]],
#define ROUTED_GATE_UP_RHT_MUT_PARAM device uchar *rht_operands [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)]],
#define ROUTED_GATE_UP_IN_PTR rht_operands
#define ROUTED_GATE_UP_IN_S0 ulong(SEISMIC_DIM_H)
#define ROUTED_GATE_UP_IN_S1 1ul
#define ROUTED_GATE_UP_IN_RHT 0u
#else
#define ROUTED_GATE_UP_RHT_PARAM
#define ROUTED_GATE_UP_RHT_MUT_PARAM
#define ROUTED_GATE_UP_IN_PTR normalized
#define ROUTED_GATE_UP_IN_S0 SEISMIC_NORMALIZED_STRIDE_0
#define ROUTED_GATE_UP_IN_S1 SEISMIC_NORMALIZED_STRIDE_1
#define ROUTED_GATE_UP_IN_RHT uint(SEISMIC_STATIC_RHT)
#endif

// Pre-rotate each of the M normalized input rows once into `rht_operands`
// (256 threads = 8 warps per TG, rotating H = 2048 in a single pass per warp).
#define ROUTED_GATE_UP_RHT_STAGE_BODY                                                                                  \
    const uint k = uint(SEISMIC_DIM_H);                                                                                \
    const auto raw = routed::activation(normalized, SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, k);      \
    projection::device_normalize_with<256, projection::RowOrder<routed::Act>>(                                         \
        projection::with_rht<uint(SEISMIC_STATIC_RHT)>(raw), row, 0u, 0.0f, rht_operands, k, thread_index);

// The per-choice body (`routed::decode_source`, `routed::expert_matrix`).
#define ROUTED_GATE_UP_BODY                                                                                            \
    typedef routed::Act A;                                                                                             \
    const uint tile = group.x;                                                                                         \
    if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                              \
        return;                                                                                                        \
    const ulong m = group.y / SEISMIC_DIM_K, k = group.y % SEISMIC_DIM_K;                                              \
    const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];                              \
    const slab::Source source = routed::decode_source(sources, ROUTED_SOURCE_ROWS, SEISMIC_SOURCES_STRIDE_1,           \
        SEISMIC_SOURCES_STRIDE_2, m, k, expert);                                                                       \
    if (!ROUTED_GATE_UP_ACTIVE(uint(group.y), source))                                                                 \
        return;                                                                                                        \
    const element::Out<A> choice = element::Out<A>(product_cells).offset(                                              \
        m * ROUTED_GATE_UP_PRODUCT_STRIDE_0 + k * ROUTED_GATE_UP_PRODUCT_STRIDE_1);                                    \
    /* A choice reading no record (the CPU's, a skipped front choice, or a                                             \
       failed one): its first threadgroup zeroes its row. */                                                           \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            routed::zero_row(choice, ROUTED_GATE_UP_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F), sg * 32 + lane,             \
                simdgroups * 32);                                                                                      \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto in = projection::with_rht<ROUTED_GATE_UP_IN_RHT>(routed::activation(ROUTED_GATE_UP_IN_PTR + m * ROUTED_GATE_UP_IN_S0 * A::bytes, \
        ROUTED_GATE_UP_IN_S0, ROUTED_GATE_UP_IN_S1, uint(SEISMIC_DIM_H)));                                            \
    const auto gate = routed::expert_matrix<packets::W0>(routed::Experts{expert_gate, tier_gate}, source,              \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto up = routed::expert_matrix<packets::W1>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W1_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto out = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1),                 \
        (SEISMIC_DIM_UR > 1)>::wrap(                                                                                   \
        projection::Glu<A>{choice, 0, ROUTED_GATE_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},                 \
        projection::scale_ref<(SEISMIC_DIM_GR > 1)>(gate_scale, SEISMIC_DIM_GS, SEISMIC_GATE_SCALE_STRIDE_0,           \
            ulong(expert), SEISMIC_GATE_SCALE_STRIDE_1),                                                               \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0,               \
            ulong(expert), SEISMIC_UP_SCALE_STRIDE_1));                                                                \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    const auto x = Operands::rows(in, 1u, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                         \
    projection::gemv_paired_runtime<packets::W0, packets::W1, ROWS, 1, LANES,                                          \
        projection::gemv_stage_packet_rows, true>(x, out, gate, up, 1,                                                 \
        SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane);

// Metal 4 Trellis uses direct-to-register `16x8x32` NAX (`MATRIX_R = 2`) for
// all multi-row experts (`r >= 2`), eliminating the scalar `gathered` launch.
constexpr constant bool ROUTED_GATE_UP_TRELLIS_REG_MATRIX = SEISMIC_HAS_TENSOR_OPS
    && (packets::trellis_grid<packets::W0>::value != 0u) && (packets::trellis_grid<packets::W1>::value != 0u)
    && ((uint(SEISMIC_DIM_H) & 31u) == 0u);
constexpr constant uint ROUTED_GATE_UP_MATRIX_R = ROUTED_GATE_UP_TRELLIS_REG_MATRIX ? 2u : 1u;

// Fused RHT pre-staging on warps 1..simdgroups-1 of `gather` (or warp 0 after
// `build_worklist` when launched with 1 simdgroup on non-Trellis weights).
#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)
#define ROUTED_GATE_UP_GATHER_RHT_WORK(START, STRIDE)                                                                  \
    const uint blks_per_row = uint(SEISMIC_DIM_H) >> 8u;                                                               \
    const uint total_blks = uint(SEISMIC_DIM_M) * blks_per_row;                                                        \
    for (uint w = (START); w < total_blks; w += (STRIDE)) {                                                            \
        const ulong row = w / blks_per_row;                                                                            \
        const uint blk = (w - uint(row) * blks_per_row) << 8u;                                                         \
        routed::rht_stage_warp<uint(SEISMIC_STATIC_RHT)>(                                                              \
            normalized + row * SEISMIC_NORMALIZED_STRIDE_0 * routed::Act::bytes,                                       \
            SEISMIC_NORMALIZED_STRIDE_1,                                                                               \
            rht_operands + row * ulong(SEISMIC_DIM_H) * routed::Act::bytes,                                            \
            uint(SEISMIC_DIM_H), blk, lane);                                                                           \
    }
#else
#define ROUTED_GATE_UP_GATHER_RHT_WORK(START, STRIDE)
#endif

// The compact worklist builder (`routed::build_worklist`) fused with RHT
// operand staging: warp 0 builds the worklist while warps 1..simdgroups-1
// rotate the M normalized input rows into `rht_operands` in parallel (falling
// back to warp 0 when launched with 1 simdgroup).
#define ROUTED_GATE_UP_GATHER_BODY                                                                                     \
    if (sg != 0u) {                                                                                                    \
        ROUTED_GATE_UP_GATHER_RHT_WORK(sg - 1u, simdgroups - 1u)                                                       \
        return;                                                                                                        \
    }                                                                                                                  \
    threadgroup int cache[routed::WORKLIST_CACHE_WORDS];                                                               \
    const uint per_group = uint(SEISMIC_RUNTIME_SIMDGROUPS) * ROWS * (32u / LANES);                                    \
    const uint x_groups_one = (uint(SEISMIC_DIM_F) + per_group - 1u) / per_group;                                      \
    const uint per_matrix = uint(SEISMIC_RUNTIME_SIMDGROUPS) * 8u * ROUTED_GATE_UP_MATRIX_R;                           \
    const uint x_groups_matrix = (uint(SEISMIC_DIM_F) + per_matrix - 1u) / per_matrix;                                 \
    const uint min_matrix_rows = ROUTED_GATE_UP_TRELLIS_REG_MATRIX ? 2u : routed::GATHERED_MATRIX_MIN_ROWS;            \
    routed::build_worklist(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, sources, ROUTED_SOURCE_ROWS,      \
        SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K), x_groups_one,    \
        x_groups_matrix, MATRIX != 0u, 0u, worklist, gather_grid, gather_one_grid, gather_matrix_grid, cache, lane,    \
        [&](uint c, slab::Source source) { return ROUTED_GATE_UP_ACTIVE(c, source); }, false, min_matrix_rows);        \
    if (simdgroups == 1u) {                                                                                            \
        ROUTED_GATE_UP_GATHER_RHT_WORK(0u, 1u)                                                                         \
    }

// Singleton gathered body (`r == 1`): instantiates ONLY `MAXM = 1`, matching
// the 1-row `choice` GEMV register count and occupancy exactly.
#define ROUTED_GATE_UP_GATHERED_ONE_BODY                                                                               \
    typedef routed::Act A;                                                                                             \
    const element::Out<A> product(product_cells);                                                                      \
    const uint tile = group.x;                                                                                         \
    if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                              \
        return;                                                                                                        \
    device const routed::WorkEntry &entry = worklist->entries[group.y];                                                \
    const uint packed = entry.packed[0];                                                                               \
    const ulong m = packed >> 16u, k = packed & 0xffffu;                                                               \
    const slab::Source source{entry.source};                                                                           \
    const auto product_row = product.offset(                                                                           \
        m * ROUTED_GATE_UP_PRODUCT_STRIDE_0 + k * ROUTED_GATE_UP_PRODUCT_STRIDE_1);                                    \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            routed::zero_row(product_row, ROUTED_GATE_UP_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F),                        \
                sg * 32 + lane, simdgroups * 32);                                                                      \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto in = projection::with_rht<ROUTED_GATE_UP_IN_RHT>(routed::activation(ROUTED_GATE_UP_IN_PTR + m * ROUTED_GATE_UP_IN_S0 * A::bytes, \
        ROUTED_GATE_UP_IN_S0, ROUTED_GATE_UP_IN_S1, uint(SEISMIC_DIM_H)));                                            \
    const auto gate = routed::expert_matrix<packets::W0>(routed::Experts{expert_gate, tier_gate}, source,              \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto up = routed::expert_matrix<packets::W1>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W1_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto out = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1),                 \
        (SEISMIC_DIM_UR > 1)>::wrap(                                                                                   \
        projection::Glu<A>{product_row, 0, ROUTED_GATE_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},            \
        projection::scale_ref<(SEISMIC_DIM_GR > 1)>(gate_scale, SEISMIC_DIM_GS, SEISMIC_GATE_SCALE_STRIDE_0,           \
            ulong(entry.expert), SEISMIC_GATE_SCALE_STRIDE_1),                                                         \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0,               \
            ulong(entry.expert), SEISMIC_UP_SCALE_STRIDE_1));                                                          \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    const auto x = Operands::rows(in, 1u, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                         \
    projection::gemv_paired_runtime<packets::W0, packets::W1, ROWS, 1, LANES,                                          \
        projection::gemv_stage_packet_rows, true>(x, out, gate, up, 1, SEISMIC_DIM_F,                                  \
        SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane);

// Multi-row gathered body (`r >= 2`): reads `worklist->entries[capacity - 1 - group.y]`
// and projects all `r` rows in one weight pass using `simdgroup_matrix` (`SEISMIC_TUNE_MATRIX`),
// or in chunks of <= 4 with `MAXM in {2, 4}` and 16 KB staging when `SEISMIC_TUNE_MATRIX == 0`.
// Chunking by 4 avoids the paired `MAXM = 8` instantiation, which suffers non-deterministic
// NVFP4 corruption (`applegpu_g17s` / `msl-4.1`) and doubles accumulator register pressure.
#define ROUTED_GATE_UP_GATHERED_BODY(IS_MATRIX)                                                                        \
    typedef routed::Act A;                                                                                             \
    const element::Out<A> product(product_cells);                                                                      \
    const uint tile = group.x;                                                                                         \
    if constexpr (IS_MATRIX) {                                                                                         \
        if (ulong(tile) * simdgroups * 8u * ROUTED_GATE_UP_MATRIX_R >= SEISMIC_DIM_F)                                  \
            return;                                                                                                    \
    } else {                                                                                                           \
        if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                          \
            return;                                                                                                    \
    }                                                                                                                  \
    const uint entry_idx = routed::worklist_group_slot<IS_MATRIX, ROUTED_GATE_UP_TRELLIS_REG_MATRIX>(                  \
        worklist->capacity, group.y);                                                                                  \
    device const routed::WorkEntry &entry = worklist->entries[entry_idx];                                              \
    const routed::Gathered chosen =                                                                                    \
        routed::unpack_work_entry(entry, ROUTED_GATE_UP_PRODUCT_STRIDE_0, ROUTED_GATE_UP_PRODUCT_STRIDE_1);            \
    const slab::Source source{entry.source};                                                                           \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            for (uint r = 0; r < chosen.count; ++r)                                                                    \
                routed::zero_row(product.offset(chosen.products[r]), ROUTED_GATE_UP_PRODUCT_STRIDE_2,                  \
                    uint(SEISMIC_DIM_F), sg * 32 + lane, simdgroups * 32);                                             \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto gate = routed::expert_matrix<packets::W0>(routed::Experts{expert_gate, tier_gate}, source,              \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto up = routed::expert_matrix<packets::W1>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W1_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto gate_sc = projection::scale_ref<(SEISMIC_DIM_GR > 1)>(gate_scale, SEISMIC_DIM_GS,                       \
        SEISMIC_GATE_SCALE_STRIDE_0, ulong(chosen.expert), SEISMIC_GATE_SCALE_STRIDE_1);                               \
    const auto up_sc = projection::scale_ref<(SEISMIC_DIM_UR > 1)>(up_scale, SEISMIC_DIM_US,                           \
        SEISMIC_UP_SCALE_STRIDE_0, ulong(chosen.expert), SEISMIC_UP_SCALE_STRIDE_1);                                   \
    const uint rows = chosen.count;                                                                                    \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    if constexpr (IS_MATRIX) {                                                                                         \
        const auto in = projection::with_rht<ROUTED_GATE_UP_IN_RHT>(                                                   \
            projection::Plain<A, routed::Listed>{ROUTED_GATE_UP_IN_PTR, ROUTED_GATE_UP_IN_S0,                          \
                ROUTED_GATE_UP_IN_S1, uint(SEISMIC_DIM_H), routed::Listed{chosen.rows}});                              \
        const auto out = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1),             \
            (SEISMIC_DIM_UR > 1)>::wrap(                                                                               \
            routed::ChoiceRows<projection::Glu<A>>{                                                                    \
                projection::Glu<A>{product, 1, ROUTED_GATE_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},        \
                chosen.products},                                                                                      \
            gate_sc, up_sc);                                                                                           \
        const auto x = Operands::rows(in, rows, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                   \
        projection::gemv_batch_paired_runtime<packets::W0, packets::W1, ROUTED_GATE_UP_MATRIX_R>(x, out, gate, up,     \
            rows, SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane);                                   \
    } else {                                                                                                           \
        for (uint base = 0u; base < rows; base += 4u) {                                                                \
            const uint chunk = min(4u, rows - base);                                                                   \
            if (base > 0u)                                                                                             \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                       \
            const auto in = projection::with_rht<ROUTED_GATE_UP_IN_RHT>(projection::Plain<A, routed::Listed>{ROUTED_GATE_UP_IN_PTR, ROUTED_GATE_UP_IN_S0, \
                ROUTED_GATE_UP_IN_S1, uint(SEISMIC_DIM_H), routed::Listed{chosen.rows + base}});                       \
            const auto out = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1),         \
                (SEISMIC_DIM_UR > 1)>::wrap(                                                                           \
                routed::ChoiceRows<projection::Glu<A>>{                                                                \
                    projection::Glu<A>{product, 1, ROUTED_GATE_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},    \
                    chosen.products + base},                                                                           \
                gate_sc, up_sc);                                                                                       \
            const auto x = Operands::rows(in, chunk, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);              \
            PROJECTION_FOR_ROWS_24(chunk,                                                                              \
                (projection::gemv_paired_runtime<packets::W0, packets::W1, ROWS, MAXM, LANES, 256u, true>(x, out,      \
                    gate, up, chunk, SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane)));              \
        }                                                                                                              \
    }
