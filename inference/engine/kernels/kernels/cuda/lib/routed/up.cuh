// Decode expansion of up-only experts (M <= VERIFY_ROWS) in CUDA: what `routed_up` and
// `routed_up_part` share. The includer defines KERNEL_W0, then ROUTED_UP_SOURCE_ROWS,
// the product's Out and strides (ROUTED_UP_PRODUCT_OUT, ROUTED_UP_PRODUCT_STRIDE_0/1),
// a pass form also ROUTED_UP_ACTIVE(c, source) (whether flat choice c runs in this pass;
// undefined, every choice runs), and places the three kernel bodies
// (ROUTED_UP_CHOICE_BODY, ROUTED_UP_STAGE_BODY, ROUTED_UP_GATHERED_BODY) in its forms.
#pragma once
#include "routed.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

#ifdef ROUTED_UP_ACTIVE
#define ROUTED_UP_SKIPS(c, source) (!ROUTED_UP_ACTIVE(c, source))
#define ROUTED_UP_IS_ACTIVE(c, source) ROUTED_UP_ACTIVE(c, source)
#else
#define ROUTED_UP_SKIPS(c, source) false
#define ROUTED_UP_IS_ACTIVE(c, source) true
#endif

// A block's one row, as the experts take it (NVFP4 operands or A), which the
// block forms in its shared memory (`shared_row`).
using Raw = projection::Plain<ELEMENT_OF(SEISMIC_ELEMENT_A), projection::AllRows>;
constexpr int RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
using Pro = projection::Operands<RECIPE, Raw>;
using Epi = projection::Activated<ELEMENT_OF(SEISMIC_ELEMENT_A)>;

#define UP_SOURCE(m, k, expert)                                                                                 \
    routed::decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_UP_SOURCE_ROWS,                           \
                          SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, (m), (k), (expert))
#define UP_WEIGHTS(source)                                                                                      \
    (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP), SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP)}.matrix(source))

constexpr bool STAGED_OPERANDS = RECIPE != 0;
#define GATHERED_ROWS (STAGED_OPERANDS ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS) : SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED))
#define GATHERED_STRIDE (STAGED_OPERANDS ? SEISMIC_DIM_H : SEISMIC_NORMALIZED_STRIDE_0)

#define ROUTED_UP_CHOICE_BODY                                                                                   \
    using Shape = routed::DecodeShape<TPW, KSPLIT>;                                                             \
    using Readers = routed::DecodeReaders<packets::W0>;                                                         \
    __shared__ projection::GemvShared<Shape, projection::SharedRow, 0, routed::DecodePoints<packets::W0>> shared; \
    const projection::u8 *normalized = SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED);                                  \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                      \
    const projection::u64 m = blockIdx.y / SEISMIC_DIM_K, k = blockIdx.y % SEISMIC_DIM_K;                       \
    const projection::u64 expert = (projection::u64)routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1]; \
    const slab::Source source = UP_SOURCE(m, k, (int)expert);                                                   \
    if (__shfl_sync(0xffffffffu, (threadIdx.x & 31u) == 0u                                                      \
                                     ? (ROUTED_UP_SKIPS((unsigned)blockIdx.y, source) ? 1 : 0)                  \
                                     : 0,                                                                       \
                    0) != 0)                                                                                    \
        return;                                                                                                 \
    /* Block-collective: before any warp leaves. */                                                             \
    constexpr bool USE_SHARED_ROW = projection::shared_row_fits<SEISMIC_DIM_H, packets::W0>();                  \
    const auto pro = projection::one_row_source<USE_SHARED_ROW>(                                                \
        Pro{Raw{normalized + m * SEISMIC_NORMALIZED_STRIDE_0 * 2, SEISMIC_NORMALIZED_STRIDE_0,                  \
                projection::AllRows{}}},                                                                        \
        SEISMIC_DIM_H,                                                                                          \
        STAGED_OPERANDS ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS) + m * SEISMIC_DIM_H * 2 : nullptr);      \
    const slab::Matrix weights = UP_WEIGHTS(source);                                                            \
    const element::Out<ELEMENT_OF(SEISMIC_ELEMENT_A)> product =                                                 \
        ROUTED_UP_PRODUCT_OUT.offset(m * ROUTED_UP_PRODUCT_STRIDE_0 + k * ROUTED_UP_PRODUCT_STRIDE_1);          \
    if (weights.stack == nullptr) {                                                                             \
        routed::zero_block_rows<Shape>(SEISMIC_DIM_F, [&](projection::u64 n) {                                  \
            product.put(n, 0.0f);                                                                               \
        });                                                                                                     \
        return;                                                                                                 \
    }                                                                                                           \
    routed::decode_stage_points(Readers{});                                                                        \
    const projection::u64 group = Shape::tile_group();                                                          \
    const auto epi = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_UR > 1), false>::wrap(             \
        Epi{product, 0, (int)SEISMIC_PARAM_ACTIVATION},                                                         \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US,       \
                                                    SEISMIC_UP_SCALE_STRIDE_0, expert,                          \
                                                    SEISMIC_UP_SCALE_STRIDE_1),                                 \
        projection::ScaleRef<false>{1.0f});                                                                     \
    projection::gemv_segment<Shape>(shared, pro, 1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_F,                  \
                                    PACKETS_MATRIX(KERNEL_W0, weights), projection::NoWeight{}, epi);

#define ROUTED_UP_STAGE_BODY                                                                                    \
    projection::form_gemv_row(Pro{Raw{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),                                   \
                                      SEISMIC_NORMALIZED_STRIDE_0, projection::AllRows{}}},                     \
                              blockIdx.x, SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS));

#define ROUTED_UP_GATHERED_BODY(NB)                                                                             \
    using Shape = routed::DecodeGatheredShape<GATHER_TPW, GATHER_KSPLIT, NB>;                                   \
    using Readers = routed::DecodeReaders<packets::W0>;                                                         \
    __shared__ projection::GemvShared<Shape, Raw, 0, routed::DecodePoints<packets::W0>> shared;                 \
    __shared__ routed::Gathered table;                                                                          \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                      \
    const unsigned at = blockIdx.y, slots = (unsigned)SEISMIC_DIM_K;                                            \
    const auto record = [&](unsigned c) {                                                                       \
        const int ex = routed::route(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, slots, c);       \
        const slab::Source src = UP_SOURCE(c / slots, c % slots, ex);                                           \
        return routed::ChoiceKey{ex, src.code, ROUTED_UP_IS_ACTIVE(c, src)};                                    \
    };                                                                                                          \
    constexpr bool INBLOCK_OP = (NB == 1) && routed::gathered_inblock_op<RECIPE>(SEISMIC_DIM_H);                \
    const projection::u64 gather_stride = INBLOCK_OP ? SEISMIC_NORMALIZED_STRIDE_0 : GATHERED_STRIDE;           \
    if (!routed::gather(table, record, routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1,                \
                        (unsigned)SEISMIC_DIM_M, slots, at, gather_stride,                                      \
                        ROUTED_UP_PRODUCT_STRIDE_0, ROUTED_UP_PRODUCT_STRIDE_1))                                \
        return;                                                                                                 \
    const projection::u64 expert = (projection::u64)table.expert;                                               \
    const slab::Matrix weights = UP_WEIGHTS(UP_SOURCE(at / slots, at % slots, (int)expert));                    \
    if (weights.stack == nullptr) {                                                                             \
        for (unsigned r = 0; r < table.count; ++r)                                                              \
            routed::zero_block_rows<Shape>(SEISMIC_DIM_F, [&](projection::u64 n) {                              \
                ROUTED_UP_PRODUCT_OUT.put(table.products[r] + n, 0.0f);                                         \
            });                                                                                                 \
        return;                                                                                                 \
    }                                                                                                           \
    routed::decode_stage_points(Readers{});                                                                        \
    const projection::u64 group = Shape::tile_group();                                                          \
    const auto epi = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_UR > 1), false>::wrap(             \
        routed::ChoiceRows<Epi>{Epi{ROUTED_UP_PRODUCT_OUT, 0, (int)SEISMIC_PARAM_ACTIVATION},                   \
                                table.products},                                                                \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US,       \
                                                    SEISMIC_UP_SCALE_STRIDE_0, expert,                          \
                                                    SEISMIC_UP_SCALE_STRIDE_1),                                 \
        projection::ScaleRef<false>{1.0f});                                                                     \
    routed::gemv_gathered_or_inblock<Shape, INBLOCK_OP, RECIPE, false>(                                         \
        shared, table, SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED), GATHERED_ROWS, (unsigned)SEISMIC_DIM_M,          \
        SEISMIC_DIM_H, group, SEISMIC_DIM_F, PACKETS_MATRIX(KERNEL_W0, weights), projection::NoWeight{}, epi);
