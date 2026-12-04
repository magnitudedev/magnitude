// Decode expansion of up-only experts (M <= VERIFY_ROWS): threadgroup row y = choice
// (m, k), a K1 GEMV over the feature tile `x` of expert routes[m, k]'s up rows
// (its record, `routed::decode_source`; a resident layer's, its expert's
// record) with the activated epilogue
// A(act(A(up))). Every row of a choice with no record is zero.

#define KERNEL_A SEISMIC_ELEMENT_A
#if defined(SEISMIC_FORMING_ROUTED_UP_RESIDENT) || defined(SEISMIC_FORMING_ROUTED_UP_GATHERED_ONE_RESIDENT) \
    || defined(SEISMIC_FORMING_ROUTED_UP_GATHERED_RESIDENT)                                                 \
    || defined(SEISMIC_FORMING_ROUTED_UP_GATHERED_MATRIX_RESIDENT)
// A resident layer's: nothing lands in its records while it runs, so plain
// loads read them.
#define PACKETS_CONFIG_PLAIN_RECORDS
#endif
#define KERNEL_W0 SEISMIC_EXPERT_UP
#include "lib/routed/routed.h"
#include "lib/projection/gemv.h"

// The up weight's operand row (the normalized row, or NVFP4 operands),
// formed while the GEMV stages it.
constant constexpr int OPERAND_RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
typedef projection::operands<OPERAND_RECIPE> Operands;

// The ports, the expert stack's: its records' address table.
#define ROUTED_UP_PORTS                                               \
    device const uchar *normalized [[buffer(SEISMIC_BUFFER_NORMALIZED)]],    \
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],              \
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],            \
    device const ulong *expert_up [[buffer(SEISMIC_BUFFER_EXPERT_UP)]],      \
    device const ulong *tier_up [[buffer(SEISMIC_BUFFER_TIER_UP)]],          \
    device const float *up_scale [[buffer(SEISMIC_BUFFER_UP_SCALE)]],        \
    SEISMIC_RESULT_0_PARAM(product_cells),                                   \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],          \
    threadgroup uchar *shared [[threadgroup(0)]],                            \
    uint2 group [[threadgroup_position_in_grid]],                            \
    uint simdgroups [[simdgroups_per_threadgroup]],                          \
    uint sg [[simdgroup_index_in_threadgroup]],                              \
    uint lane [[thread_index_in_simdgroup]]

// The body (`routed::decode_source`, `routed::expert_matrix`).
#define ROUTED_UP_BODY                                                                                                 \
    typedef routed::Act A;                                                                                             \
    const uint tile = group.x;                                                                                         \
    if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                              \
        return;                                                                                                        \
    const ulong m = group.y / SEISMIC_DIM_K, k = group.y % SEISMIC_DIM_K;                                              \
    const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];                              \
    const slab::Source source = routed::decode_source(sources, SEISMIC_DIM_XS, SEISMIC_SOURCES_STRIDE_1,               \
        SEISMIC_SOURCES_STRIDE_2, m, k, expert);                                                                       \
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> choice =                                                          \
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(product_cells).offset(                                              \
            m * SEISMIC_RESULT_0_STRIDE_0 + k * SEISMIC_RESULT_0_STRIDE_1);                                            \
    /* A choice reading no record (the CPU's, or a failed one): its first                                              \
       threadgroup zeroes its row. */                                                                                  \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            routed::zero_row(choice, SEISMIC_RESULT_0_STRIDE_2, uint(SEISMIC_DIM_F), sg * 32 + lane, simdgroups * 32); \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto in = routed::activation(normalized + m * SEISMIC_NORMALIZED_STRIDE_0 * A::bytes,                        \
        SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H));                                \
    const auto up = routed::expert_matrix<packets::W0>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto out = projection::scaling<(SEISMIC_DIM_US != 0)>::wrap(                                                 \
        projection::Activated<A>{choice, 0, SEISMIC_RESULT_0_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},                 \
        projection::scale_factor(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0, ulong(expert)), 1.0f);           \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    const auto x = Operands::rows(in, 1u, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                         \
    projection::gemv_runtime<packets::W0, ROWS, 1, LANES>(x, out, up, 1, SEISMIC_DIM_F, SEISMIC_DIM_H, tile,           \
        shared, simdgroups, sg, lane);

// Singleton gathered body (`r == 1`): instantiates ONLY `MAXM = 1`.
#define ROUTED_UP_GATHERED_ONE_BODY                                                                                    \
    typedef routed::Act A;                                                                                             \
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> product(product_cells);                                           \
    const uint tile = group.x;                                                                                         \
    if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                              \
        return;                                                                                                        \
    device const routed::WorkEntry &entry = worklist->entries[group.y];                                                \
    const uint packed = entry.packed[0];                                                                               \
    const ulong m = packed >> 16u, k = packed & 0xffffu;                                                               \
    const slab::Source source{entry.source};                                                                           \
    const auto product_row = product.offset(m * SEISMIC_RESULT_0_STRIDE_0 + k * SEISMIC_RESULT_0_STRIDE_1);            \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            routed::zero_row(product_row, SEISMIC_RESULT_0_STRIDE_2, uint(SEISMIC_DIM_F),                              \
                sg * 32 + lane, simdgroups * 32);                                                                      \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto in = routed::activation(normalized + m * SEISMIC_NORMALIZED_STRIDE_0 * A::bytes,                        \
        SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H));                                \
    const auto up = routed::expert_matrix<packets::W0>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const auto out = projection::scaling<(SEISMIC_DIM_US != 0)>::wrap(                                                 \
        projection::Activated<A>{product_row, 0, SEISMIC_RESULT_0_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},            \
        projection::scale_factor(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0, ulong(entry.expert)), 1.0f);     \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    const auto x = Operands::rows(in, 1u, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                         \
    projection::gemv_runtime<packets::W0, ROWS, 1, LANES>(x, out, up, 1, SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared,   \
        simdgroups, sg, lane);

// Multi-row gathered body (`r >= 2`): reads `worklist->entries[capacity - 1 - group.y]`
// and projects all `r` rows in one weight pass using `simdgroup_matrix` (`SEISMIC_TUNE_MATRIX`),
// or in chunks of <= 8 with `MAXM in {2, 4, 8}` and 16 KB staging when `SEISMIC_TUNE_MATRIX == 0`.
#define ROUTED_UP_GATHERED_BODY(IS_MATRIX)                                                                             \
    typedef routed::Act A;                                                                                             \
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> product(product_cells);                                           \
    const uint tile = group.x;                                                                                         \
    if constexpr (IS_MATRIX) {                                                                                         \
        if (ulong(tile) * simdgroups * 8u >= SEISMIC_DIM_F)                                                            \
            return;                                                                                                    \
    } else {                                                                                                           \
        if (ulong(tile) * simdgroups * ROWS * (32u / LANES) >= SEISMIC_DIM_F)                                          \
            return;                                                                                                    \
    }                                                                                                                  \
    const uint entry_idx = routed::worklist_group_slot<IS_MATRIX>(worklist->capacity, group.y);                        \
    device const routed::WorkEntry &entry = worklist->entries[entry_idx];                                              \
    const routed::Gathered chosen =                                                                                    \
        routed::unpack_work_entry(entry, SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1);                        \
    const slab::Source source{entry.source};                                                                           \
    if (source.none()) {                                                                                               \
        if (tile == 0)                                                                                                 \
            for (uint r = 0; r < chosen.count; ++r)                                                                    \
                routed::zero_row(product.offset(chosen.products[r]), SEISMIC_RESULT_0_STRIDE_2,                        \
                    uint(SEISMIC_DIM_F), sg * 32 + lane, simdgroups * 32);                                             \
        return;                                                                                                        \
    }                                                                                                                  \
    const auto up = routed::expert_matrix<packets::W0>(routed::Experts{expert_up, tier_up}, source,                    \
        KERNEL_W0_LAYOUT(SEISMIC_DIM_H), SEISMIC_DIM_H);                                                               \
    const float up_sc = projection::scale_factor(up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0,                  \
        ulong(chosen.expert));                                                                                         \
    const uint rows = chosen.count;                                                                                    \
    PROJECTION_OPERANDS_SHARED(globals, OPERAND_RECIPE);                                                               \
    if constexpr (IS_MATRIX) {                                                                                         \
        const projection::Plain<A, routed::Listed> in{normalized, SEISMIC_NORMALIZED_STRIDE_0,                         \
            SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H), routed::Listed{chosen.rows}};                            \
        const auto out = projection::scaling<(SEISMIC_DIM_US != 0)>::wrap(                                             \
            routed::ChoiceRows<projection::Activated<A>>{                                                              \
                projection::Activated<A>{product, 1, SEISMIC_RESULT_0_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},        \
                chosen.products},                                                                                      \
            up_sc, 1.0f);                                                                                              \
        const auto x = Operands::rows(in, rows, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);                   \
        projection::gemv_batch_runtime<packets::W0, 1u>(x, out, up, rows, SEISMIC_DIM_F, SEISMIC_DIM_H, tile,          \
            shared, simdgroups, sg, lane);                                                                             \
    } else {                                                                                                           \
        for (uint base = 0u; base < rows; base += 8u) {                                                                \
            const uint chunk = min(8u, rows - base);                                                                   \
            if (base > 0u)                                                                                             \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                       \
            const projection::Plain<A, routed::Listed> in{normalized, SEISMIC_NORMALIZED_STRIDE_0,                     \
                SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H), routed::Listed{chosen.rows + base}};                 \
            const auto out = projection::scaling<(SEISMIC_DIM_US != 0)>::wrap(                                         \
                routed::ChoiceRows<projection::Activated<A>>{                                                          \
                    projection::Activated<A>{product, 1, SEISMIC_RESULT_0_STRIDE_2, int(SEISMIC_PARAM_ACTIVATION)},    \
                    chosen.products + base},                                                                           \
                up_sc, 1.0f);                                                                                          \
            const auto x = Operands::rows(in, chunk, uint(SEISMIC_DIM_H), globals, simdgroups, sg, lane);              \
            PROJECTION_FOR_ROWS_248(chunk,                                                                             \
                (projection::gemv_runtime<packets::W0, ROWS, MAXM, LANES, false, 256u>(x, out, up, chunk,              \
                    SEISMIC_DIM_F, SEISMIC_DIM_H, tile, shared, simdgroups, sg, lane)));                               \
        }                                                                                                              \
    }

#ifdef SEISMIC_FORMING_ROUTED_UP_CHOICE
template <uint ROWS, uint LANES>
kernel void routed_up_choice(ROUTED_UP_PORTS) {
    ROUTED_UP_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_up_resident(ROUTED_UP_PORTS) {
    ROUTED_UP_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHER
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gather(
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],
    device routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]],
    device int *gather_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_GRID)]],
    device int *gather_one_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_ONE_GRID)]],
    device int *gather_matrix_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_MATRIX_GRID)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int cache[routed::WORKLIST_CACHE_WORDS];
    const uint per_group = uint(SEISMIC_RUNTIME_SIMDGROUPS) * ROWS * (32u / LANES);
    const uint x_groups_one = (uint(SEISMIC_DIM_F) + per_group - 1u) / per_group;
    const uint x_groups_matrix =
        (uint(SEISMIC_DIM_F) + uint(SEISMIC_RUNTIME_SIMDGROUPS) * 8u - 1u) / (uint(SEISMIC_RUNTIME_SIMDGROUPS) * 8u);
    routed::build_worklist(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, sources, SEISMIC_DIM_XS,
        SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K), x_groups_one,
        x_groups_matrix, MATRIX != 0u, 0u, worklist, gather_grid, gather_one_grid, gather_matrix_grid, cache, lane);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_ONE
template <uint ROWS, uint LANES>
kernel void routed_up_gathered_one(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_ONE_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_ONE_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_up_gathered_one_resident(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_ONE_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED
template <uint ROWS, uint LANES>
kernel void routed_up_gathered(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(false)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_up_gathered_resident(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(false)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_MATRIX
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gathered_matrix(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(true)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_MATRIX_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gathered_matrix_resident(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(true)
}
#endif
