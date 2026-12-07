// Decode expansion (M <= VERIFY_ROWS); the CUDA form of `metal/routed_expand.metal`.
// Block row y < M * K is choice (m, k); row y = M * K is the shared expert
// over all M rows.
// Two forms of one entry (GATHERED, a tuning form both valid at every M), as
// `routed_gate_up`'s, each reading the rows the stage launch formed:
// - `routed_expand_choice` (GATHERED 0): block row y = choice (m, k), the K1
//   paired GEMV over expert routes[m, k]'s gate/up rows.
// - `routed_expand_gathered` (GATHERED 1): a choice computes only when it
//   is its expert's first choice, the K1 paired GEMV over that expert's
//   gate/up rows for the activation row of every choice of the expert
//   (`routed::gather`), so each chosen expert streams once. A GEMV
//   row's result does not depend on the other rows, so every choice gets its
//   one-row bits.
// A choice's gate/up accumulators carry its expert's second-level scales
// (`gate_scale`, `up_scale`, static GS, US) before SiLU . mul where those
// ports are present; the shared expert's none.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_EXPERT_GATE
#define KERNEL_W1 SEISMIC_EXPERT_UP
#define KERNEL_W2 SEISMIC_SHARED_GATE
#define KERNEL_W3 SEISMIC_SHARED_UP
#include "lib/routed/routed.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using Pro = projection::Plain<ELEMENT_OF(SEISMIC_ELEMENT_A), projection::AllRows>;
using Epi = projection::SiluMul<ELEMENT_OF(SEISMIC_ELEMENT_A)>;

// The rows the routed and the shared experts read: the normalized rows, or
// where their weights take quantized operands the rows the stage launch formed.
constexpr int ROUTED_RECIPE =
    projection::OperandRecipe<packets::W0_OPERAND_RECIPE, packets::W1_OPERAND_RECIPE>::RECIPE;
constexpr int SHARED_RECIPE =
    projection::OperandRecipe<packets::W2_OPERAND_RECIPE, packets::W3_OPERAND_RECIPE>::RECIPE;
static_assert(ROUTED_RECIPE == 0 || SHARED_RECIPE == 0 || ROUTED_RECIPE == SHARED_RECIPE,
              "routed and shared experts with non-default operand recipes must share the same recipe");
constexpr bool ROUTED_NVFP4 = ROUTED_RECIPE != 0;
constexpr bool SHARED_NVFP4 = SHARED_RECIPE != 0;
constexpr int STAGE_RECIPE = ROUTED_RECIPE != 0 ? ROUTED_RECIPE : SHARED_RECIPE;
#define ROWS_OF(STAGED) ((STAGED) ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS) : SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED))
#define STRIDE_OF(STAGED) ((STAGED) ? SEISMIC_DIM_H : SEISMIC_NORMALIZED_STRIDE_0)

#ifdef SEISMIC_FORMING_ROUTED_EXPAND_STAGE
// Each normalized row as quantized operands, once for every expert.
__global__ void routed_expand_stage(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_start();
    projection::form_gemv_row(projection::Operands<STAGE_RECIPE, Pro>{Pro{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),
                                                                          SEISMIC_NORMALIZED_STRIDE_0,
                                                                          projection::AllRows{}}},
                              blockIdx.x, SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_OPERANDS));
}
#endif

// Expert `expert`'s gate/up scales around a choice's epilogue (a macro: the
// buffers are kernel parameters).
#define EXPERT_SCALED(epi, expert)                                                                          \
    projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0)>::wrap(                                      \
        (epi),                                                                                              \
        projection::scale_factor(SEISMIC_PTR(SEISMIC_BUFFER_GATE_SCALE), SEISMIC_DIM_GS,                    \
                                 SEISMIC_GATE_SCALE_STRIDE_0, (expert)),                                    \
        projection::scale_factor(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US,                      \
                                 SEISMIC_UP_SCALE_STRIDE_0, (expert)))

// The shared expert's block (row y = M * K): the paired GEMV over every
// activation row, a one-row call's from its `shared_row` (a macro: the
// buffers are kernel parameters).
#define SHARED_EXPERT(Shape, shared, group, INBLOCK)                                                        \
    do {                                                                                                    \
        projection::stage_points(routed::DecodeReaders<packets::W2, packets::W3>{});                        \
        const Pro pro{ROWS_OF(SHARED_NVFP4), STRIDE_OF(SHARED_NVFP4), projection::AllRows{}};               \
        const Epi epi{SEISMIC_RESULT_1_OUT, SEISMIC_RESULT_1_STRIDE_0};                                     \
        const auto gate = KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE));                            \
        const auto up = KERNEL_W3_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP));                                \
        if constexpr ((INBLOCK) && SHARED_NVFP4) {                                                          \
            routed::gemv_inblock<Shape, SHARED_RECIPE, true>(                                               \
                shared, SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),                                             \
                [&](unsigned r) { return (projection::u64)r * SEISMIC_NORMALIZED_STRIDE_0; },               \
                (unsigned)SEISMIC_DIM_M, (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H, group, SEISMIC_DIM_S,      \
                gate, up, epi);                                                                             \
        } else if constexpr (Shape::NB == 1) {                                                              \
            if (SEISMIC_DIM_M == 1) {                                                                       \
                constexpr bool USE_SHARED_ROW =                                                             \
                    projection::shared_row_fits<SEISMIC_DIM_H, packets::W0, packets::W1, packets::W2,       \
                                                packets::W3>();                                             \
                if constexpr (USE_SHARED_ROW) {                                                             \
                    if constexpr (projection::FP4_MMA && (SHARED_RECIPE == 1 || SHARED_RECIPE == 2))        \
                        projection::gemv_segment_ready<Shape>(                                              \
                            shared,                                                                         \
                            projection::packed_shared_row_after_dependency(ROWS_OF(SHARED_NVFP4),           \
                                                                           SEISMIC_DIM_H),                  \
                            1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_S, gate, up, epi);                   \
                    else                                                                                    \
                        projection::gemv_segment_ready<Shape>(                                              \
                            shared, projection::shared_row_after_dependency(pro, SEISMIC_DIM_H),            \
                            1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_S, gate, up, epi);                   \
                } else {                                                                                    \
                    if constexpr (projection::FP4_MMA && (SHARED_RECIPE == 1 || SHARED_RECIPE == 2))        \
                        projection::gemv_segment_ready<Shape>(                                              \
                            shared,                                                                         \
                            projection::after_dependency(                                                   \
                                projection::PackedPlain{ROWS_OF(SHARED_NVFP4), SEISMIC_DIM_H}),             \
                            1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_S, gate, up, epi);                   \
                    else                                                                                    \
                        projection::gemv_segment_ready<Shape>(                                              \
                            shared, projection::after_dependency(pro),                                      \
                            1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_S, gate, up, epi);                   \
                }                                                                                           \
            } else {                                                                                        \
                const projection::u32 m_total = (projection::u32)SEISMIC_DIM_M;                             \
                for (projection::u32 m0 = 0u; m0 < m_total; m0 += 8u) {                                     \
                    const projection::u32 batch_m = (m_total - m0 < 8u) ? (m_total - m0) : 8u;              \
                    const projection::u8 *const batch_base =                                                \
                        (m0 == 0u)                                                                          \
                            ? ROWS_OF(SHARED_NVFP4)                                                         \
                            : projection::advance_row_bytes(                                                \
                                  const_cast<projection::u8 *>(ROWS_OF(SHARED_NVFP4)),                      \
                                  (projection::u64)m0 * STRIDE_OF(SHARED_NVFP4) * 2ull);                    \
                    const Pro batch_pro{batch_base, STRIDE_OF(SHARED_NVFP4), projection::AllRows{}};        \
                    const Epi batch_epi{                                                                    \
                        SEISMIC_RESULT_1_OUT.offset((projection::u64)m0 * SEISMIC_RESULT_1_STRIDE_0),       \
                        SEISMIC_RESULT_1_STRIDE_0};                                                         \
                    const auto ready = [batch_pro, m0]() {                                                  \
                        if (m0 == 0u)                                                                       \
                            seismic_dependency_start();                                                     \
                        return batch_pro;                                                                   \
                    };                                                                                      \
                    projection::gemv_segment_ready<Shape>(shared, ready, batch_m, SEISMIC_DIM_H / 64,       \
                                                          group, SEISMIC_DIM_S, gate, up, batch_epi);       \
                    if (m0 + 8u < m_total)                                                                  \
                        __syncthreads();                                                                    \
                }                                                                                           \
            }                                                                                               \
        } else {                                                                                            \
            projection::gemv_segment_ready<Shape>(shared, projection::after_dependency(pro),                \
                                                  (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H / 64, group,       \
                                                  SEISMIC_DIM_S, gate, up, epi);                            \
        }                                                                                                   \
    } while (0)

#ifdef SEISMIC_FORMING_ROUTED_EXPAND_CHOICE
template <class Shape, class Shared, class Pro, class Gate, class Up, class ScaledEpi>
__device__ __forceinline__ void routed_expand_run_choice(Shared &shared, const Pro &pro, projection::u64 group,
                                                           const Gate &gate, const Up &up, const ScaledEpi &epi) {
    projection::gemv_segment<Shape>(shared, pro, 1u, SEISMIC_DIM_H / 64, group, SEISMIC_DIM_F, gate, up, epi);
}

template <int TPW, int KSPLIT>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks<1, packets::W0, packets::W1, packets::W2, packets::W3>())
__global__ void routed_expand_choice(SEISMIC_KERNEL_PARAMS) {
    using Shape = routed::DecodeShape<TPW, KSPLIT>;
    using RoutedReaders = routed::DecodeReaders<packets::W0, packets::W1>;
    using SharedReaders = routed::DecodeReaders<packets::W2, packets::W3>;
    using Points = typename projection::PointsOf<typename routed::DecodeUnion<RoutedReaders, SharedReaders>::type>::type;
    __shared__ projection::GemvShared<Shape, projection::SharedRow, 0, Points> shared;
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));
    const projection::u64 group = Shape::tile_group();
    const projection::u64 choices = SEISMIC_DIM_M * SEISMIC_DIM_K;

    // A choice's expert comes from the launch before, so its blocks wait
    // first; the shared expert's issue their first weight loads before.
    if (blockIdx.y < choices) {
        seismic_dependency_start();
        projection::stage_points(RoutedReaders{});
        const projection::u64 m = blockIdx.y / SEISMIC_DIM_K, k = blockIdx.y % SEISMIC_DIM_K;
        const projection::u64 expert = (projection::u64)routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];
        const projection::u8 *row = ROWS_OF(ROUTED_NVFP4) + m * STRIDE_OF(ROUTED_NVFP4) * 2;
        const Epi epi{SEISMIC_RESULT_0_OUT.offset(m * SEISMIC_RESULT_0_STRIDE_0 + k * SEISMIC_RESULT_0_STRIDE_1), 0};
        const auto gate = PACKETS_RECORD(KERNEL_W0, slab::region(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE), expert));
        const auto up = PACKETS_RECORD(KERNEL_W1, slab::region(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP), expert));
        const auto scaled_epi = EXPERT_SCALED(epi, expert);
        constexpr bool USE_SHARED_ROW =
            projection::shared_row_fits<SEISMIC_DIM_H, packets::W0, packets::W1, packets::W2, packets::W3>();
        if constexpr (USE_SHARED_ROW) {
            if constexpr (projection::FP4_MMA && (ROUTED_RECIPE == 1 || ROUTED_RECIPE == 2))
                routed_expand_run_choice<Shape>(shared, projection::packed_shared_row(row, SEISMIC_DIM_H), group, gate,
                                                up, scaled_epi);
            else
                routed_expand_run_choice<Shape>(
                    shared,
                    projection::shared_row(Pro{row, STRIDE_OF(ROUTED_NVFP4), projection::AllRows{}}, SEISMIC_DIM_H),
                    group, gate, up, scaled_epi);
        } else {
            if constexpr (projection::FP4_MMA && (ROUTED_RECIPE == 1 || ROUTED_RECIPE == 2))
                routed_expand_run_choice<Shape>(shared, projection::PackedPlain{row, SEISMIC_DIM_H}, group, gate, up,
                                                scaled_epi);
            else
                routed_expand_run_choice<Shape>(shared, Pro{row, STRIDE_OF(ROUTED_NVFP4), projection::AllRows{}}, group,
                                                gate, up, scaled_epi);
        }
        return;
    }

    SHARED_EXPERT(Shape, shared, group, false);
}
#endif

#define ROUTED_EXPAND_GATHERED_BODY(NB)                                                                        \
    using Shape = routed::DecodeGatheredShape<GATHER_TPW, GATHER_KSPLIT, NB>;                                  \
    using RoutedReaders = routed::DecodeReaders<packets::W0, packets::W1>;                                     \
    using SharedReaders = routed::DecodeReaders<packets::W2, packets::W3>;                                     \
    using Points = typename projection::PointsOf<typename routed::DecodeUnion<RoutedReaders, SharedReaders>::type>::type; \
    __shared__ projection::GemvShared<Shape, Pro, 0, Points> shared;                                           \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                     \
    const projection::u64 group = Shape::tile_group();                                                         \
    const projection::u64 choices = SEISMIC_DIM_M * SEISMIC_DIM_K;                                             \
    constexpr bool INBLOCK_OP = (NB == 1) && routed::gathered_inblock_op<STAGE_RECIPE>(SEISMIC_DIM_H);       \
    if (blockIdx.y < choices) {                                                                                \
        seismic_dependency_start();                                                                            \
        __shared__ routed::Gathered table;                                                                     \
        const unsigned slots = (unsigned)SEISMIC_DIM_K;                                                        \
        const auto record = [&](unsigned c) {                                                                  \
            const int ex = routed::route(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, slots, c);  \
            return routed::ChoiceKey{ex, ex, true};                                                            \
        };                                                                                                     \
        const projection::u64 row_stride =                                                                     \
            (INBLOCK_OP && ROUTED_NVFP4) ? SEISMIC_NORMALIZED_STRIDE_0 : STRIDE_OF(ROUTED_NVFP4);              \
        if (!routed::gather(table, record, routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1,           \
                            (unsigned)SEISMIC_DIM_M, slots, blockIdx.y, row_stride,                            \
                            SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1))                             \
            return;                                                                                            \
        projection::stage_points(RoutedReaders{});                                                             \
        const projection::u64 expert = (projection::u64)table.expert;                                          \
        const auto gate = PACKETS_RECORD(KERNEL_W0, slab::region(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE), expert)); \
        const auto up = PACKETS_RECORD(KERNEL_W1, slab::region(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP), expert));     \
        const auto scaled_epi =                                                                                \
            EXPERT_SCALED((routed::ChoiceRows<Epi>{Epi{SEISMIC_RESULT_0_OUT, 0}, table.products}), expert);    \
        routed::gemv_gathered_or_inblock<Shape, (INBLOCK_OP && ROUTED_NVFP4), ROUTED_RECIPE, false>(           \
            shared, table, SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED), ROWS_OF(ROUTED_NVFP4),                      \
            (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H, group, SEISMIC_DIM_F, gate, up, scaled_epi);               \
        return;                                                                                                \
    }                                                                                                          \
    SHARED_EXPERT(Shape, shared, group, INBLOCK_OP);

#ifdef SEISMIC_FORMING_ROUTED_EXPAND_GATHERED
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks<1, packets::W0, packets::W1, packets::W2, packets::W3>())
__global__ void routed_expand_gathered(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPAND_GATHERED_BODY(1)
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_EXPAND_GATHERED8
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks<1, packets::W0, packets::W1, packets::W2, packets::W3>())
__global__ void routed_expand_gathered8(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPAND_GATHERED_BODY(1)
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_EXPAND_GATHERED16
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks<routed::DECODE_BATCHES, packets::W0, packets::W1, packets::W2, packets::W3>())
__global__ void routed_expand_gathered16(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPAND_GATHERED_BODY(routed::DECODE_BATCHES)
}
#endif
