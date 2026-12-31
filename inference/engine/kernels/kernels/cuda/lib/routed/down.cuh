// The decode down projections of the general routed feed-forward (M <=
// VERIFY_ROWS), shared by `routed_down` and `routed_down_project`; the CUDA
// form of `metal/lib/routed/down.h`. The choices' down projections run in
// parallel (block (x, m K + k) owns the output channels of tile group x for
// choice k of row m) and publish each projection in A through
// `ROUTED_PROJECTED_OUT`; the sum is `lib/routed/down_sum.cuh`'s.
#define KERNEL_W0 SEISMIC_EXPERT_DOWN
#include "routed.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

#ifndef ROUTED_PROJECTED_S0
#define ROUTED_PROJECTED_S0 (SEISMIC_DIM_K * SEISMIC_DIM_H)
#define ROUTED_PROJECTED_S1 SEISMIC_DIM_H
#define ROUTED_PROJECTED_S2 1ull
#endif

using Raw = projection::Plain<ELEMENT_OF(SEISMIC_ELEMENT_A), projection::AllRows>;
constexpr int RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
using Pro = projection::Operands<RECIPE, Raw>;

// Where choice (m, k) of `expert` reads its down weights: a bank record, or
// its tier record in place. In the kernel's own scope, where its ports are.
#define DOWN_SOURCE(m, k, expert)                                                                          \
    routed::decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS, SEISMIC_SOURCES_STRIDE_1, \
                          SEISMIC_SOURCES_STRIDE_2, (m), (k), (expert))
#define DOWN_WEIGHTS(m, k, expert)                                                                         \
    (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN), SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)}         \
         .matrix(DOWN_SOURCE(m, k, expert)))

struct ProjectedEpi {
    element::Out<activation::Act> projected;
    projection::u64 s2;
    __device__ __forceinline__ void operator()(unsigned, projection::u64 n, float value, float) const {
        projected.put(n * s2, value);
    }
};

constexpr bool NVFP4 = RECIPE != 0;

struct ChoiceProjectedEpi {
    element::Out<activation::Act> projected;
    const projection::u64 *offsets;
    projection::u64 s2;
    __device__ __forceinline__ void operator()(unsigned r, projection::u64 n, float value, float) const {
        projected.put(offsets[r] + n * s2, value);
    }
};

#ifndef ROUTED_DOWN_MODE
#define ROUTED_DOWN_MODE 0
#endif
#ifndef ROUTED_DOWN_LEFT_ABSENT
#define ROUTED_DOWN_LEFT_ABSENT(c) true
#endif

#define ROUTED_DOWN_SUMMED_BODY(TPW, KSPLIT)                                                                       \
    using Shape = routed::DecodeShape<TPW, KSPLIT>;                                                                \
    using Readers = routed::DecodeReaders<packets::W0>;                                                            \
    constexpr projection::u64 CHANNELS = Shape::GROUPS * TPW * 16;                                                 \
    __shared__ projection::GemvShared<Shape, projection::SharedRow, 0, routed::DecodePoints<packets::W0>> shared;  \
    const projection::u64 m = blockIdx.y / SEISMIC_DIM_K, k = blockIdx.y % SEISMIC_DIM_K;                          \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                         \
    const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];                          \
    const slab::Source src = DOWN_SOURCE(m, k, expert);                                                            \
    const int mode = ROUTED_DOWN_MODE;                                                                             \
    const projection::u64 s2 = ROUTED_PROJECTED_S2;                                                                \
    const element::Out<activation::Act> projected =                                                                \
        ROUTED_PROJECTED_OUT.offset(m * (ROUTED_PROJECTED_S0) + k * (ROUTED_PROJECTED_S1));                        \
    const bool skip = (mode == 2 && src.none()) ||                                                                 \
                      (mode == 3 &&                                                                                \
                       (src.none() ||                                                                              \
                        !__shfl_sync(0xffffffffu,                                                                  \
                                     (threadIdx.x & 31) == 0                                                       \
                                         ? (int)ROUTED_DOWN_LEFT_ABSENT((unsigned)(m * SEISMIC_DIM_K + k))         \
                                         : 0,                                                                      \
                                     0)));                                                                         \
    if (skip) {                                                                                                    \
        seismic_dependency_start();                                                                                \
    } else {                                                                                                       \
        const slab::Matrix down = (mode == 1 && src.code < 0)                                                      \
            ? slab::Matrix{nullptr, 0}                                                                             \
            : slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN), SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)}        \
                  .matrix(src);                                                                                    \
        if (down.stack == nullptr) {                                                                               \
            seismic_dependency_start();                                                                            \
            routed::zero_block_rows<Shape>(SEISMIC_DIM_H, [&](projection::u64 n) { projected.put(n * s2, 0.0f); });\
        } else {                                                                                                   \
            routed::decode_stage_points(Readers{});                                                                    \
            const Pro pro{Raw{SEISMIC_PTR(SEISMIC_BUFFER_PRODUCT) +                                                \
                                  (m * SEISMIC_PRODUCT_STRIDE_0 + k * SEISMIC_PRODUCT_STRIDE_1) * 2,               \
                              0, projection::AllRows{}}};                                                          \
            const projection::u64 group = Shape::tile_group();                                                     \
            constexpr bool USE_SHARED_ROW = projection::shared_row_fits<SEISMIC_DIM_F, packets::W0>();             \
            const auto epi = projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DR > 1), false>::wrap(        \
                ProjectedEpi{projected, s2},                                                                       \
                projection::scale_ref<(SEISMIC_DIM_DR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE),                \
                                                            SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0,           \
                                                            (projection::u64)expert, SEISMIC_DOWN_SCALE_STRIDE_1), \
                projection::ScaleRef<false>{1.0f});                                                                \
            projection::gemv_segment_ready<Shape>(                                                                 \
                shared,                                                                                            \
                projection::one_row_source_after_dependency<USE_SHARED_ROW>(                                       \
                    pro, SEISMIC_DIM_F,                                                                            \
                    NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) + blockIdx.y * SEISMIC_DIM_F * 2 \
                          : nullptr),                                                                              \
                1u, SEISMIC_DIM_F / 64, group, SEISMIC_DIM_H,                                                      \
                PACKETS_MATRIX(KERNEL_W0, down), projection::NoWeight{}, epi);                                     \
        }                                                                                                          \
    }                                                                                                              \
    ROUTED_DOWN_ARRIVED(m, static_cast<unsigned>(SEISMIC_DIM_K), m * gridDim.x + blockIdx.x, blockIdx.x * CHANNELS, CHANNELS)

#define ROUTED_DOWN_STAGE_BODY                                                                                     \
    seismic_dependency_start();                                                                                    \
    const projection::u64 m = blockIdx.x / SEISMIC_DIM_K, k = blockIdx.x % SEISMIC_DIM_K;                          \
    const Raw row{SEISMIC_PTR(SEISMIC_BUFFER_PRODUCT) +                                                            \
                      (m * SEISMIC_PRODUCT_STRIDE_0 + k * SEISMIC_PRODUCT_STRIDE_1) * 2,                           \
                  0, projection::AllRows{}};                                                                       \
    projection::form_gemv_row(Pro{row}, 0u, SEISMIC_DIM_F,                                                         \
                              SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) + blockIdx.x * SEISMIC_DIM_F * 2);

#ifndef ROUTED_DOWN_ARRIVED
#define ROUTED_DOWN_ARRIVED(m, blocks, arrival, first, channels)
#endif
#ifndef ROUTED_DOWN_GATHERED_ARRIVED
#define ROUTED_DOWN_GATHERED_ARRIVED(blocks, arrival, first, channels)
#endif

#define ROUTED_DOWN_GATHERED_BODY(TPW, KSPLIT, NB)                                                                 \
    using Shape = routed::DecodeGatheredShape<TPW, KSPLIT, NB>;                                                    \
    using Readers = routed::DecodeReaders<packets::W0>;                                                            \
    constexpr projection::u64 CHANNELS = Shape::GROUPS * TPW * 16;                                                 \
    __shared__ projection::GemvShared<Shape, Raw, 0, routed::DecodePoints<packets::W0>> shared;                    \
    __shared__ routed::Gathered table;                                                                             \
    const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                         \
    const unsigned at = blockIdx.y, slots = (unsigned)SEISMIC_DIM_K;                                               \
    const int mode = ROUTED_DOWN_MODE;                                                                             \
    const auto record = [&](unsigned c) {                                                                          \
        const int ex = routed::route(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, slots, c);          \
        const slab::Source src = DOWN_SOURCE(c / slots, c % slots, ex);                                            \
        const int code = (mode == 1 && src.code < 0) ? -1 : src.code;                                              \
        const bool active = (mode == 0 || mode == 1) ||                                                            \
                            (mode == 2 && !src.none()) ||                                                          \
                            (mode == 3 && !src.none() && ROUTED_DOWN_LEFT_ABSENT(c));                              \
        return routed::ChoiceKey{ex, code, active};                                                                \
    };                                                                                                             \
    constexpr bool INBLOCK_OP = (NB == 1) && routed::gathered_inblock_op<RECIPE>(SEISMIC_DIM_F);                   \
    const projection::u64 row0 = INBLOCK_OP ? SEISMIC_PRODUCT_STRIDE_0                                             \
                                            : (NVFP4 ? SEISMIC_DIM_K * SEISMIC_DIM_F : SEISMIC_PRODUCT_STRIDE_0);  \
    const projection::u64 row1 = INBLOCK_OP ? SEISMIC_PRODUCT_STRIDE_1 : (NVFP4 ? SEISMIC_DIM_F : SEISMIC_PRODUCT_STRIDE_1); \
    if (routed::gather(table, record, (unsigned)SEISMIC_DIM_M, slots, at, row0, row1,                              \
                       ROUTED_PROJECTED_S0, ROUTED_PROJECTED_S1)) {                                                \
        const slab::Source at_src = DOWN_SOURCE(at / slots, at % slots, table.expert);                             \
        const slab::Matrix down = (mode == 1 && at_src.code < 0)                                                   \
            ? slab::Matrix{nullptr, 0}                                                                             \
            : slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN), SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)}        \
                  .matrix(at_src);                                                                                 \
        const projection::u64 s2 = ROUTED_PROJECTED_S2;                                                            \
        const element::Out<activation::Act> projected = ROUTED_PROJECTED_OUT;                                      \
        if (down.stack == nullptr) {                                                                               \
            seismic_dependency_start();                                                                            \
            for (unsigned r = 0; r < table.count; ++r)                                                             \
                routed::zero_block_rows<Shape>(                                                                    \
                    SEISMIC_DIM_H, [&](projection::u64 n) { projected.put(table.products[r] + n * s2, 0.0f); });   \
        } else {                                                                                                   \
            routed::decode_stage_points(Readers{});                                                                    \
            const projection::u64 group = Shape::tile_group();                                                     \
            const projection::u8 *rows =                                                                           \
                NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS)                                   \
                      : SEISMIC_PTR(SEISMIC_BUFFER_PRODUCT);                                                       \
            const auto epi = projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DR > 1), false>::wrap(        \
                ChoiceProjectedEpi{projected, table.products, s2},                                                 \
                projection::scale_ref<(SEISMIC_DIM_DR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE),                \
                                                            SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0,           \
                                                            (projection::u64)table.expert,                         \
                                                            SEISMIC_DOWN_SCALE_STRIDE_1),                          \
                projection::ScaleRef<false>{1.0f});                                                                \
            routed::gemv_gathered_or_inblock<Shape, INBLOCK_OP, RECIPE, true>(                                     \
                shared, table, SEISMIC_PTR(SEISMIC_BUFFER_PRODUCT), rows, (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_F,  \
                group, SEISMIC_DIM_H, PACKETS_MATRIX(KERNEL_W0, down), projection::NoWeight{}, epi);               \
        }                                                                                                          \
    } else {                                                                                                       \
        seismic_dependency_start();                                                                                \
    }                                                                                                              \
    ROUTED_DOWN_GATHERED_ARRIVED(gridDim.y, blockIdx.x, blockIdx.x * CHANNELS, CHANNELS)
