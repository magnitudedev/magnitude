// Decode expansion of up-only experts (M <= VERIFY_ROWS), shared by
// `routed_up` and `routed_up_part`: threadgroup row y = choice (m, k),
// a K1 GEMV over the feature tile of expert routes[m, k]'s up rows (its
// record, `routed::decode_source`: a bank record, or a host tier record
// read in place; a resident layer's, its expert's record) with the activated
// epilogue A(act(A(us * up))). Every active choice with no record zeroes its
// row; gathered (GATHERED, `routed::gather`), each active record is read once
// across the active choices sharing it.
//
// The includer defines KERNEL_W0, ROUTED_SOURCE_ROWS,
// ROUTED_UP_PRODUCT_STRIDE_0..2 and ROUTED_UP_ACTIVE(c, source) (whether
// flat choice c, reading `source`, runs in this pass).
#pragma once
#include "routed.h"
#include "../projection/gemv.h"

// The up weight's operand row (the normalized row, or NVFP4 operands),
// formed while the GEMV stages it.
constant constexpr int OPERAND_RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
typedef projection::operands<OPERAND_RECIPE> Operands;

// The per-choice body (`routed::decode_source`, `routed::expert_matrix`).
#define ROUTED_UP_BODY                                                                                                 \
    typedef routed::Act A;                                                                                             \
    const uint tile = group.x;                                                                                         \
    if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                              \
        return;                                                                                                        \
    const ulong m = group.y / SEISMIC_DIM_K, k = group.y % SEISMIC_DIM_K;                                              \
    const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];                              \
    const slab::Source source = routed::decode_source(sources, ROUTED_SOURCE_ROWS, SEISMIC_SOURCES_STRIDE_1,           \
        SEISMIC_SOURCES_STRIDE_2, m, k, expert);                                                                       \
    if (!ROUTED_UP_ACTIVE(uint(group.y), source))                                                                      \
        return;                                                                                                        \
    const element::Out<A> choice = element::Out<A>(product_cells).offset(                                              \
        m * ROUTED_UP_PRODUCT_STRIDE_0 + k * ROUTED_UP_PRODUCT_STRIDE_1);                                              \
    /* A choice reading no record (the CPU's, or a failed one): its first                                              \
       threadgroup zeroes its row. */                                                                                  \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            routed::zero_row(choice, ROUTED_UP_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F), sg * 32 + lane,                  \
                simdgroups * 32);                                                                                      \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto in = routed::activation(normalized + m * SEISMIC_NORMALIZED_STRIDE_0 * A::bytes,                        \
        SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H));                                \
    const auto up = routed::expert_matrix<packets::W0>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto out = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_UR > 1), false>::wrap(                    \
        projection::Activated<A>{choice, 0, ROUTED_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},                \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0,               \
            ulong(expert), SEISMIC_UP_SCALE_STRIDE_1),                                                                 \
        projection::ScaleRef<false>{1.0f});                                                                            \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    const auto x = Operands::rows(in, 1u, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                         \
    projection::gemv_runtime<packets::W0, ROWS, 1, LANES, false, projection::gemv_stage_packet_rows, true>(x, out, up, \
        1, SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane);

constexpr constant bool ROUTED_UP_TRELLIS_REG_MATRIX = SEISMIC_HAS_TENSOR_OPS
    && (packets::trellis_grid<packets::W0>::value != 0u) && ((uint(SEISMIC_DIM_H) & 31u) == 0u);
constexpr constant uint ROUTED_UP_MATRIX_R = ROUTED_UP_TRELLIS_REG_MATRIX ? 2u : 1u;

// The compact worklist builder (`routed::build_worklist`): emits unique active
// `(expert, source)` entries and the indirect grids.
#define ROUTED_UP_GATHER_BODY                                                                                          \
    if (sg != 0u)                                                                                                      \
        return;                                                                                                        \
    threadgroup int cache[routed::WORKLIST_CACHE_WORDS];                                                               \
    const uint per_group = uint(SEISMIC_RUNTIME_SIMDGROUPS) * ROWS * (32u / LANES);                                    \
    const uint x_groups_one = (uint(SEISMIC_DIM_F) + per_group - 1u) / per_group;                                      \
    const uint per_matrix = uint(SEISMIC_RUNTIME_SIMDGROUPS) * 8u * ROUTED_UP_MATRIX_R;                                \
    const uint x_groups_matrix = (uint(SEISMIC_DIM_F) + per_matrix - 1u) / per_matrix;                                 \
    const uint min_matrix_rows = ROUTED_UP_TRELLIS_REG_MATRIX ? 2u : routed::GATHERED_MATRIX_MIN_ROWS;                 \
    routed::build_worklist(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, sources, ROUTED_SOURCE_ROWS,      \
        SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K), x_groups_one,    \
        x_groups_matrix, MATRIX != 0u, 0u, worklist, gather_grid, gather_one_grid, gather_matrix_grid, cache, lane,    \
        [&](uint c, slab::Source source) { return ROUTED_UP_ACTIVE(c, source); }, false, min_matrix_rows);

// Singleton gathered body (`r == 1`): instantiates ONLY `MAXM = 1`.
#define ROUTED_UP_GATHERED_ONE_BODY                                                                                    \
    typedef routed::Act A;                                                                                             \
    const element::Out<A> product(product_cells);                                                                      \
    const uint tile = group.x;                                                                                         \
    if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                              \
        return;                                                                                                        \
    device const routed::WorkEntry &entry = worklist->entries[group.y];                                                \
    const uint packed = entry.packed[0];                                                                               \
    const ulong m = packed >> 16u, k = packed & 0xffffu;                                                               \
    const slab::Source source{entry.source};                                                                           \
    const auto product_row = product.offset(m * ROUTED_UP_PRODUCT_STRIDE_0 + k * ROUTED_UP_PRODUCT_STRIDE_1);          \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            routed::zero_row(product_row, ROUTED_UP_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F),                             \
                sg * 32 + lane, simdgroups * 32);                                                                      \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto in = routed::activation(normalized + m * SEISMIC_NORMALIZED_STRIDE_0 * A::bytes,                        \
        SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H));                                \
    const auto up = routed::expert_matrix<packets::W0>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto out = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_UR > 1), false>::wrap(                    \
        projection::Activated<A>{product_row, 0, ROUTED_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},           \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0,               \
            ulong(entry.expert), SEISMIC_UP_SCALE_STRIDE_1),                                                           \
        projection::ScaleRef<false>{1.0f});                                                                            \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    const auto x = Operands::rows(in, 1u, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                         \
    projection::gemv_runtime<packets::W0, ROWS, 1, LANES, false, projection::gemv_stage_packet_rows, true>(x, out, up, \
        1, SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane);

// Multi-row gathered body (`r >= 2`): reads `worklist->entries[capacity - 1 - group.y]`
// and projects all `r` rows in one weight pass using `simdgroup_matrix` (`SEISMIC_TUNE_MATRIX`),
// or in chunks of <= 8 with `MAXM in {2, 4, 8}` and 16 KB staging when `SEISMIC_TUNE_MATRIX == 0`.
#define ROUTED_UP_GATHERED_BODY(IS_MATRIX)                                                                             \
    typedef routed::Act A;                                                                                             \
    const element::Out<A> product(product_cells);                                                                      \
    const uint tile = group.x;                                                                                         \
    if constexpr (IS_MATRIX) {                                                                                         \
        if (ulong(tile) * simdgroups * 8u * ROUTED_UP_MATRIX_R >= SEISMIC_DIM_F)                                       \
            return;                                                                                                    \
    } else {                                                                                                           \
        if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                          \
            return;                                                                                                    \
    }                                                                                                                  \
    const uint entry_idx = routed::worklist_group_slot<IS_MATRIX, ROUTED_UP_TRELLIS_REG_MATRIX>(                       \
        worklist->capacity, group.y);                                                                                  \
    device const routed::WorkEntry &entry = worklist->entries[entry_idx];                                              \
    const routed::Gathered chosen =                                                                                    \
        routed::unpack_work_entry(entry, ROUTED_UP_PRODUCT_STRIDE_0, ROUTED_UP_PRODUCT_STRIDE_1);                      \
    const slab::Source source{entry.source};                                                                           \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            for (uint r = 0; r < chosen.count; ++r)                                                                    \
                routed::zero_row(product.offset(chosen.products[r]), ROUTED_UP_PRODUCT_STRIDE_2,                       \
                    uint(SEISMIC_DIM_F), sg * 32 + lane, simdgroups * 32);                                             \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto up = routed::expert_matrix<packets::W0>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto up_sc = projection::scale_ref<(SEISMIC_DIM_UR > 1)>(up_scale, SEISMIC_DIM_US,                           \
        SEISMIC_UP_SCALE_STRIDE_0, ulong(chosen.expert), SEISMIC_UP_SCALE_STRIDE_1);                                   \
    const uint rows = chosen.count;                                                                                    \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    if constexpr (IS_MATRIX) {                                                                                         \
        const projection::Plain<A, routed::Listed> in{normalized, SEISMIC_NORMALIZED_STRIDE_0,                         \
            SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H), routed::Listed{chosen.rows}};                            \
        const auto out = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_UR > 1), false>::wrap(                \
            routed::ChoiceRows<projection::Activated<A>>{                                                              \
                projection::Activated<A>{product, 1, ROUTED_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},       \
                chosen.products},                                                                                      \
            up_sc, projection::ScaleRef<false>{1.0f});                                                                 \
        const auto x = Operands::rows(in, rows, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                   \
        projection::gemv_batch_runtime<packets::W0, ROUTED_UP_MATRIX_R>(x, out, up, rows, SEISMIC_DIM_F,               \
            SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane);                                                        \
    } else {                                                                                                           \
        for (uint base = 0u; base < rows; base += 8u) {                                                                \
            const uint chunk = min(8u, rows - base);                                                                   \
            if (base > 0u)                                                                                             \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                       \
            const projection::Plain<A, routed::Listed> in{normalized, SEISMIC_NORMALIZED_STRIDE_0,                     \
                SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H), routed::Listed{chosen.rows + base}};                 \
            const auto out = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_UR > 1), false>::wrap(            \
                routed::ChoiceRows<projection::Activated<A>>{                                                          \
                    projection::Activated<A>{product, 1, ROUTED_UP_PRODUCT_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},   \
                    chosen.products + base},                                                                           \
                up_sc, projection::ScaleRef<false>{1.0f});                                                             \
            const auto x = Operands::rows(in, chunk, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);              \
            PROJECTION_FOR_ROWS_248(chunk,                                                                             \
                (projection::gemv_runtime<packets::W0, ROWS, MAXM, LANES, false, 256u, true>(x, out, up, chunk,        \
                    SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane)));                               \
        }                                                                                                              \
    }
