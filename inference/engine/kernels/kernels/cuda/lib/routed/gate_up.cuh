// Decode expansion of gated experts (M <= VERIFY_ROWS) in CUDA: what `routed_gate_up` and
// `routed_gate_up_part` share. The includer defines KERNEL_W0, KERNEL_W1 and the glu limit, then
// ROUTED_GATE_UP_SOURCE_ROWS, the product's Out and strides (ROUTED_GATE_UP_PRODUCT_OUT,
// ROUTED_GATE_UP_PRODUCT_STRIDE_0/1), a two-pass form also ROUTED_GATE_UP_ACTIVE(c, source)
// (whether flat choice c runs in this pass; undefined, every choice runs), and places the three
// kernel bodies (ROUTED_GATE_UP_CHOICE_BODY, ROUTED_GATE_UP_STAGE_BODY,
// ROUTED_GATE_UP_GATHERED_BODY) in its forms of the kernels.
#pragma once
#include "routed.cuh"

#ifdef ROUTED_GATE_UP_ACTIVE
#define ROUTED_GATE_UP_SKIPS(c, source) (!ROUTED_GATE_UP_ACTIVE(c, source))
#define ROUTED_GATE_UP_IS_ACTIVE(c, source) ROUTED_GATE_UP_ACTIVE(c, source)
#else
#define ROUTED_GATE_UP_SKIPS(c, source) false
#define ROUTED_GATE_UP_IS_ACTIVE(c, source) true
#endif

// A block's one row, as the experts take it (NVFP4 operands or A), which the
// block forms in its shared memory (`shared_row`).
using Raw = projection::Plain<ELEMENT_OF(SEISMIC_ELEMENT_A), projection::AllRows>;
constexpr int RECIPE =
    projection::OperandRecipe<packets::W0_OPERAND_RECIPE, packets::W1_OPERAND_RECIPE>::RECIPE;
using Epi = projection::Glu<ELEMENT_OF(SEISMIC_ELEMENT_A)>;

// Where choice (m, k) of `expert` reads its gate and up weights: a bank
// record, or its tier records in place. In the kernel's own scope, where
// its ports are.
struct Weights {
    slab::Matrix gate, up;
    __device__ __forceinline__ bool none() const { return gate.stack == nullptr; }
};
#define CHOICE_SOURCE(m, k, expert)                                                                             \
    routed::decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_GATE_UP_SOURCE_ROWS,                      \
                          SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, (m), (k), (expert))
#define CHOICE_WEIGHTS(source)                                                                                  \
    Weights{slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE),                                              \
                          SEISMIC_PTR(SEISMIC_BUFFER_TIER_GATE)}.matrix(source),                                \
            slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP),                                                \
                          SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP)}.matrix(source)}

// The rows the gathered GEMV reads: the normalized rows, or where the experts
// take quantized operands the rows `routed_gate_up_stage` formed.
constexpr bool STAGED_OPERANDS = RECIPE != 0;
#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)
constexpr bool CHOICE_RHT_STAGED = true;
#define CHOICE_RHT_ROWS SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)
#define CHOICE_RHT_STRIDE SEISMIC_DIM_H
#define GATHERED_ROWS \
    (STAGED_OPERANDS ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS) : SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS))
#define GATHERED_STRIDE SEISMIC_DIM_H
#else
constexpr bool CHOICE_RHT_STAGED = false;
#define CHOICE_RHT_ROWS SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED)
#define CHOICE_RHT_STRIDE SEISMIC_NORMALIZED_STRIDE_0
#define GATHERED_ROWS (STAGED_OPERANDS ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS) : SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED))
#define GATHERED_STRIDE (STAGED_OPERANDS ? SEISMIC_DIM_H : SEISMIC_NORMALIZED_STRIDE_0)
#endif
#define CHOICE_STAGED_PTR(m) (STAGED_OPERANDS ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS) + (m) * SEISMIC_DIM_H * 2 : nullptr)

#define ROUTED_GATE_UP_CHOICE_BODY                                                                              \
    using Shape = routed::DecodeShape<TPW, KSPLIT>;                                                             \
    using Readers = routed::DecodeReaders<packets::W0, packets::W1>;                                            \
    __shared__ projection::GemvShared<Shape, projection::SharedRow, 0,                                          \
                                      routed::DecodePoints<packets::W0, packets::W1>> shared;                   \
    const projection::u8 *normalized = SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED);                                  \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                      \
    const projection::u64 m = blockIdx.y / SEISMIC_DIM_K, k = blockIdx.y % SEISMIC_DIM_K;                       \
    const projection::u64 expert = (projection::u64)routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1]; \
    const slab::Source source = CHOICE_SOURCE(m, k, (int)expert);                                               \
    if (__shfl_sync(0xffffffffu, (threadIdx.x & 31u) == 0u                                                      \
                                     ? (ROUTED_GATE_UP_SKIPS((unsigned)blockIdx.y, source) ? 1 : 0)             \
                                     : 0,                                                                       \
                    0) != 0)                                                                                    \
        return;                                                                                                 \
    /* Block-collective: before any warp leaves. */                                                             \
    constexpr bool USE_SHARED_ROW = projection::shared_row_fits_paired<SEISMIC_DIM_H, packets::W0, packets::W1>(); \
    constexpr bool CHOICE_INLINE_RHT = (SEISMIC_STATIC_RHT != 0) && USE_SHARED_ROW;                             \
    constexpr bool CHOICE_STAGED_RHT = (SEISMIC_STATIC_RHT != 0) && !USE_SHARED_ROW;                            \
    static_assert(!CHOICE_INLINE_RHT || !STAGED_OPERANDS,                                                       \
                  "inline choice RHT requires rounded operands");                                               \
    static_assert(!CHOICE_STAGED_RHT || CHOICE_RHT_STAGED,                                                      \
                  "staged choice RHT requires rht_operands scratch");                                           \
    const projection::u8 *choice_src = CHOICE_STAGED_RHT ? CHOICE_RHT_ROWS : normalized;                        \
    const projection::u64 choice_stride = CHOICE_STAGED_RHT ? CHOICE_RHT_STRIDE : SEISMIC_NORMALIZED_STRIDE_0;  \
    const auto choice_pro = projection::Operands<                                                               \
        RECIPE, projection::WithRht<CHOICE_INLINE_RHT ? SEISMIC_STATIC_RHT : 0, Raw>>{                          \
        projection::with_rht<CHOICE_INLINE_RHT ? SEISMIC_STATIC_RHT : 0>(                                       \
            Raw{choice_src + m * choice_stride * 2, choice_stride, projection::AllRows{}})};                    \
    const auto pro = projection::one_row_source<USE_SHARED_ROW>(choice_pro, SEISMIC_DIM_H, CHOICE_STAGED_PTR(m));                                                                   \
    const Weights weights = CHOICE_WEIGHTS(source);                                                             \
    const element::Out<ELEMENT_OF(SEISMIC_ELEMENT_A)> product =                                                 \
        ROUTED_GATE_UP_PRODUCT_OUT.offset(m * ROUTED_GATE_UP_PRODUCT_STRIDE_0 + k * ROUTED_GATE_UP_PRODUCT_STRIDE_1); \
    if (weights.none()) {                                                                                       \
        routed::zero_block_rows<Shape>(SEISMIC_DIM_F, [&](projection::u64 n) {                                  \
            product.put(n, 0.0f);                                                                               \
        });                                                                                                     \
        return;                                                                                                 \
    }                                                                                                           \
    routed::decode_stage_points(Readers{});                                                                        \
    const projection::u64 group = Shape::tile_group();                                                          \
    const auto epi = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1),          \
                                         (SEISMIC_DIM_UR > 1)>::wrap(                                           \
        Epi{product, 0, (int)SEISMIC_PARAM_ACTIVATION},                                                         \
        projection::scale_ref<(SEISMIC_DIM_GR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_GATE_SCALE), SEISMIC_DIM_GS,     \
                                                    SEISMIC_GATE_SCALE_STRIDE_0, expert,                        \
                                                    SEISMIC_GATE_SCALE_STRIDE_1),                               \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US,       \
                                                    SEISMIC_UP_SCALE_STRIDE_0, expert,                          \
                                                    SEISMIC_UP_SCALE_STRIDE_1));                                \
    projection::gemv_segment<Shape>(shared, pro, 1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_F,                  \
                                    PACKETS_MATRIX(KERNEL_W0, weights.gate),                                     \
                                    PACKETS_MATRIX(KERNEL_W1, weights.up), epi);

#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)
#define ROUTED_GATE_UP_STAGE_BODY                                                                               \
    projection::form_gemv_row(projection::Operands<RECIPE, Raw>{                                                \
                                  Raw{SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS),                         \
                                      SEISMIC_DIM_H, projection::AllRows{}}},                                   \
                              blockIdx.x, SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS));
#else
#define ROUTED_GATE_UP_STAGE_BODY                                                                               \
    projection::form_gemv_row(projection::Operands<RECIPE, Raw>{                                                \
                                  Raw{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),                                   \
                                      SEISMIC_NORMALIZED_STRIDE_0, projection::AllRows{}}},                     \
                              blockIdx.x, SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS));
#endif

#define ROUTED_GATE_UP_RHT_STAGE_BODY                                                                           \
    projection::form_gemv_row(projection::with_rht<SEISMIC_STATIC_RHT>(                                         \
                                  Raw{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),                                   \
                                      SEISMIC_NORMALIZED_STRIDE_0, projection::AllRows{}}),                     \
                              blockIdx.x, SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS));

#define ROUTED_GATE_UP_GATHERED_BODY(NB)                                                                        \
    using Shape = routed::DecodeGatheredShape<GATHER_TPW, GATHER_KSPLIT, NB>;                                   \
    using Readers = routed::DecodeReaders<packets::W0, packets::W1>;                                            \
    __shared__ projection::GemvShared<Shape, Raw, 0, routed::DecodePoints<packets::W0, packets::W1>> shared;    \
    __shared__ routed::Gathered table;                                                                          \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                      \
    const unsigned at = blockIdx.y, slots = (unsigned)SEISMIC_DIM_K;                                            \
    const auto record = [&](unsigned c) {                                                                       \
        const int ex = routed::route(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, slots, c);       \
        const slab::Source src = CHOICE_SOURCE(c / slots, c % slots, ex);                                       \
        return routed::ChoiceKey{ex, src.code, ROUTED_GATE_UP_IS_ACTIVE(c, src)};                               \
    };                                                                                                          \
    constexpr bool INBLOCK_OP = (NB == 1) && (SEISMIC_STATIC_RHT == 0) && routed::gathered_inblock_op<RECIPE>(SEISMIC_DIM_H); \
    const projection::u64 gather_stride = INBLOCK_OP ? SEISMIC_NORMALIZED_STRIDE_0 : GATHERED_STRIDE;           \
    if (!routed::gather(table, record, (unsigned)SEISMIC_DIM_M, slots, at, gather_stride, 0,                    \
                        ROUTED_GATE_UP_PRODUCT_STRIDE_0, ROUTED_GATE_UP_PRODUCT_STRIDE_1))                      \
        return;                                                                                                 \
    const projection::u64 expert = (projection::u64)table.expert;                                               \
    const Weights weights = CHOICE_WEIGHTS(CHOICE_SOURCE(at / slots, at % slots, (int)expert));                 \
    if (weights.none()) {                                                                                       \
        for (unsigned r = 0; r < table.count; ++r)                                                              \
            routed::zero_block_rows<Shape>(SEISMIC_DIM_F, [&](projection::u64 n) {                              \
                ROUTED_GATE_UP_PRODUCT_OUT.put(table.products[r] + n, 0.0f);                                    \
            });                                                                                                 \
        return;                                                                                                 \
    }                                                                                                           \
    routed::decode_stage_points(Readers{});                                                                        \
    const projection::u64 group = Shape::tile_group();                                                          \
    const auto epi = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1),          \
                                         (SEISMIC_DIM_UR > 1)>::wrap(                                           \
        routed::ChoiceRows<Epi>{Epi{ROUTED_GATE_UP_PRODUCT_OUT, 0, (int)SEISMIC_PARAM_ACTIVATION},              \
                                table.products},                                                                \
        projection::scale_ref<(SEISMIC_DIM_GR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_GATE_SCALE), SEISMIC_DIM_GS,     \
                                                    SEISMIC_GATE_SCALE_STRIDE_0, expert,                        \
                                                    SEISMIC_GATE_SCALE_STRIDE_1),                               \
        projection::scale_ref<(SEISMIC_DIM_UR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US,       \
                                                    SEISMIC_UP_SCALE_STRIDE_0, expert,                          \
                                                    SEISMIC_UP_SCALE_STRIDE_1));                                \
    routed::gemv_gathered_or_inblock<Shape, INBLOCK_OP, RECIPE, false>(                                             \
        shared, table, SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED), GATHERED_ROWS, (unsigned)SEISMIC_DIM_M,          \
        SEISMIC_DIM_H, group, SEISMIC_DIM_F, PACKETS_MATRIX(KERNEL_W0, weights.gate),                           \
        PACKETS_MATRIX(KERNEL_W1, weights.up), epi);
