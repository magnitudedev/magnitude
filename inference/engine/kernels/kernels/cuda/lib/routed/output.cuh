// The decode output projections of Qwen's fused routed feed-forward (M <=
// VERIFY_ROWS), shared by `routed_output` and `routed_output_project`; the
// CUDA form of `metal/lib/routed/output.h`.
#define KERNEL_W0 SEISMIC_EXPERT_DOWN
#define KERNEL_W1 SEISMIC_SHARED_DOWN
#include "routed.cuh"

#ifndef ROUTED_PUBLISHED_S0
#define ROUTED_PUBLISHED_S0 ((SEISMIC_DIM_K + 1) * SEISMIC_DIM_H)
#define ROUTED_PUBLISHED_S1 SEISMIC_DIM_H
#define ROUTED_PUBLISHED_S2 1ull
#endif

SEISMIC_PROGRAMMATIC_DEPENDENCY

using Pro = projection::Plain<ELEMENT_OF(SEISMIC_ELEMENT_A), projection::AllRows>;

constexpr int EXPERT_RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
constexpr int SHARED_RECIPE = projection::OperandRecipe<packets::W1_OPERAND_RECIPE>::RECIPE;
constexpr bool EXPERT_NVFP4 = EXPERT_RECIPE != 0;
constexpr bool SHARED_NVFP4 = SHARED_RECIPE != 0;
#define EXPERT_ROWS \
    (EXPERT_NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) : SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT))
#define EXPERT_STRIDE_0 (EXPERT_NVFP4 ? SEISMIC_DIM_K * SEISMIC_DIM_F : SEISMIC_EXPERT_PRODUCT_STRIDE_0)
#define EXPERT_STRIDE_1 (EXPERT_NVFP4 ? SEISMIC_DIM_F : SEISMIC_EXPERT_PRODUCT_STRIDE_1)
#define SHARED_ROWS \
    (SHARED_NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_SHARED_DOWN_OPERANDS) : SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT))
#define SHARED_STRIDE_0 (SHARED_NVFP4 ? SEISMIC_DIM_S : SEISMIC_SHARED_PRODUCT_STRIDE_0)

// Where choice (m, k) of `expert` reads its down weights: a bank record, or
// its tier record in place. In the kernel's own scope, where its ports are.
#define DOWN_SOURCE(m, k, expert)                                                                          \
    routed::decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS, SEISMIC_SOURCES_STRIDE_1, \
                          SEISMIC_SOURCES_STRIDE_2, (m), (k), (expert))
#define DOWN_WEIGHTS(m, k, expert)                                                                         \
    (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN), SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)}         \
         .matrix(DOWN_SOURCE(m, k, expert)))

struct PublishEpi {
    element::Out<activation::Act> published;
    projection::u64 s2;
    __device__ __forceinline__ void operator()(unsigned, projection::u64 n, float value, float) const {
        published.put(n * s2, value);
    }
};

struct GatheredPublishEpi {
    element::Out<activation::Act> published;
    const projection::u64 *offsets;
    projection::u64 s2;
    __device__ __forceinline__ void operator()(unsigned m, projection::u64 n, float value, float) const {
        published.put(offsets[m] + n * s2, value);
    }
};

struct SharedPublishEpi {
    element::Out<activation::Act> published;
    projection::u64 s0;
    projection::u64 s2;
    __device__ __forceinline__ void operator()(unsigned m, projection::u64 n, float value, float) const {
        published.put(m * s0 + n * s2, value);
    }
};

#define ROUTED_OUTPUT_STAGE_BODY                                                                                   \
    seismic_dependency_start();                                                                                    \
    const projection::u64 K = SEISMIC_DIM_K, b = blockIdx.x;                                                       \
    if (b < SEISMIC_DIM_M * K) {                                                                                   \
        if constexpr (EXPERT_NVFP4) {                                                                              \
            const projection::u64 m = b / K, k = b % K;                                                            \
            const Pro row{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT) +                                             \
                              (m * SEISMIC_EXPERT_PRODUCT_STRIDE_0 + k * SEISMIC_EXPERT_PRODUCT_STRIDE_1) * 2,     \
                          0, projection::AllRows{}};                                                               \
            projection::form_gemv_row(projection::Operands<EXPERT_RECIPE, Pro>{row}, 0, SEISMIC_DIM_F,             \
                                      SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) + b * SEISMIC_DIM_F * 2); \
        }                                                                                                          \
    } else if constexpr (SHARED_NVFP4) {                                                                           \
        const projection::u64 m = b - SEISMIC_DIM_M * K;                                                           \
        const Pro row{SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT) + m * SEISMIC_SHARED_PRODUCT_STRIDE_0 * 2, 0,     \
                      projection::AllRows{}};                                                                      \
        projection::form_gemv_row(projection::Operands<SHARED_RECIPE, Pro>{row}, 0, SEISMIC_DIM_S,                 \
                                  SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_SHARED_DOWN_OPERANDS) + m * SEISMIC_DIM_S * 2); \
    }

#define ROUTED_OUTPUT_SUMMED_BODY(TPW, KSPLIT)                                                                     \
    using Shape = routed::DecodeShape<TPW, KSPLIT>;                                                                \
    using ExpertReaders = routed::DecodeReaders<packets::W0>;                                                      \
    using SharedReaders = routed::DecodeReaders<packets::W1>;                                                      \
    using Points = typename projection::PointsOf<                                                                  \
        typename routed::DecodeUnion<ExpertReaders, SharedReaders>::type>::type;                                   \
    constexpr projection::u64 CHANNELS = Shape::GROUPS * TPW * 16;                                                 \
    __shared__ projection::GemvShared<Shape, projection::SharedRow, 0, Points> shared;                             \
    const projection::u64 H = SEISMIC_DIM_H, K = SEISMIC_DIM_K;                                                    \
    const projection::u64 m = blockIdx.y / (K + 1), slot = blockIdx.y % (K + 1);                                   \
    const projection::u64 group = Shape::tile_group();                                                             \
    const projection::u64 s2 = ROUTED_PUBLISHED_S2;                                                                \
    const PublishEpi epi{ROUTED_PUBLISHED_OUT.offset(m * (ROUTED_PUBLISHED_S0) + slot * (ROUTED_PUBLISHED_S1)), s2}; \
    constexpr projection::u64 MAX_W = SEISMIC_DIM_F > SEISMIC_DIM_S ? SEISMIC_DIM_F : SEISMIC_DIM_S;               \
    constexpr bool USE_SHARED_ROW = projection::shared_row_fits<MAX_W, packets::W0, packets::W1>();                \
    if (slot < K) {                                                                                                \
        const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                     \
        const slab::Matrix down =                                                                                  \
            DOWN_WEIGHTS(m, slot, routes[m * SEISMIC_ROUTES_STRIDE_0 + slot * SEISMIC_ROUTES_STRIDE_1]);           \
        if (down.stack == nullptr) {                                                                               \
            seismic_dependency_start();                                                                            \
            routed::zero_block_rows<Shape>(H, [&](projection::u64 n) { epi.published.put(n * s2, 0.0f); });        \
        } else {                                                                                                   \
            projection::stage_points(ExpertReaders{});                                                             \
            const Pro raw_row{SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT) +                                         \
                                  (m * SEISMIC_EXPERT_PRODUCT_STRIDE_0 + slot * SEISMIC_EXPERT_PRODUCT_STRIDE_1) * 2, \
                              0, projection::AllRows{}};                                                           \
            projection::gemv_segment_ready<Shape>(                                                                 \
                shared,                                                                                            \
                projection::one_row_source_after_dependency<USE_SHARED_ROW>(                                       \
                    projection::Operands<EXPERT_RECIPE, Pro>{raw_row}, SEISMIC_DIM_F,                              \
                    EXPERT_NVFP4                                                                                   \
                        ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) +                               \
                              (m * K + slot) * SEISMIC_DIM_F * 2                                                   \
                        : nullptr),                                                                                \
                1u, SEISMIC_DIM_F / 64, group, H, PACKETS_MATRIX(KERNEL_W0, down), projection::NoWeight{}, epi);    \
        }                                                                                                          \
    } else {                                                                                                       \
        projection::stage_points(SharedReaders{});                                                                 \
        const Pro raw_row{SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT) + m * SEISMIC_SHARED_PRODUCT_STRIDE_0 * 2,    \
                          0, projection::AllRows{}};                                                               \
        projection::gemv_segment_ready<Shape>(                                                                     \
            shared,                                                                                                \
            projection::one_row_source_after_dependency<USE_SHARED_ROW>(                                           \
                projection::Operands<SHARED_RECIPE, Pro>{raw_row}, SEISMIC_DIM_S,                                  \
                SHARED_NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_SHARED_DOWN_OPERANDS) + m * SEISMIC_DIM_S * 2    \
                             : nullptr),                                                                           \
            1u, SEISMIC_DIM_S / 64, group, H, KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN)),               \
            projection::NoWeight{}, epi);                                                                          \
    }                                                                                                              \
    ROUTED_OUTPUT_ARRIVED(m, static_cast<unsigned>(K) + 1u, m * gridDim.x + blockIdx.x, blockIdx.x * CHANNELS, CHANNELS)

#define ROUTED_OUTPUT_GATHERED_BODY(TPW, KSPLIT, NB)                                                               \
    using Shape = routed::DecodeGatheredShape<TPW, KSPLIT, NB>;                                                    \
    using ExpertReaders = routed::DecodeReaders<packets::W0>;                                                      \
    using SharedReaders = routed::DecodeReaders<packets::W1>;                                                      \
    using Points = typename projection::PointsOf<                                                                  \
        typename routed::DecodeUnion<ExpertReaders, SharedReaders>::type>::type;                                   \
    constexpr projection::u64 CHANNELS = Shape::GROUPS * TPW * 16;                                                 \
    __shared__ projection::GemvShared<Shape, routed::GatheredRows, 0, Points> shared;                              \
    __shared__ routed::Gathered table;                                                                             \
    const projection::u64 H = SEISMIC_DIM_H, K = SEISMIC_DIM_K, M = SEISMIC_DIM_M;                                 \
    const projection::u64 choices = M * K;                                                                         \
    const projection::u64 group = Shape::tile_group();                                                             \
    const projection::u64 s2 = ROUTED_PUBLISHED_S2;                                                                \
    const element::Out<activation::Act> published = ROUTED_PUBLISHED_OUT;                                          \
    constexpr bool EXPERT_INBLOCK = (NB == 1) && routed::gathered_inblock_op<EXPERT_RECIPE>(SEISMIC_DIM_F);        \
    constexpr bool SHARED_INBLOCK = (NB == 1) && routed::gathered_inblock_op<SHARED_RECIPE>(SEISMIC_DIM_S);        \
    if (blockIdx.y < choices) {                                                                                    \
        const projection::u64 m = blockIdx.y / K, slot = blockIdx.y % K;                                           \
        const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                     \
        const unsigned choice = (unsigned)blockIdx.y;                                                              \
        const auto record = [&](unsigned c) {                                                                      \
            const int ex = routed::route(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, (unsigned)K, c); \
            return routed::ChoiceKey{ex, DOWN_SOURCE(c / (unsigned)K, c % (unsigned)K, ex).code, true};            \
        };                                                                                                         \
        const projection::u64 row0 = EXPERT_INBLOCK ? SEISMIC_EXPERT_PRODUCT_STRIDE_0 : EXPERT_STRIDE_0;           \
        const projection::u64 row1 = EXPERT_INBLOCK ? SEISMIC_EXPERT_PRODUCT_STRIDE_1 : EXPERT_STRIDE_1;           \
        if (routed::gather(table, record, (unsigned)M, (unsigned)K, choice, row0, row1, ROUTED_PUBLISHED_S0,       \
                           ROUTED_PUBLISHED_S1)) {                                                                 \
            const GatheredPublishEpi epi{published, table.products, s2};                                           \
            const slab::Matrix down = DOWN_WEIGHTS(m, slot, table.expert);                                         \
            if (down.stack == nullptr) {                                                                           \
                seismic_dependency_start();                                                                        \
                for (unsigned r = 0; r < table.count; ++r)                                                         \
                    routed::zero_block_rows<Shape>(                                                                \
                        H, [&](projection::u64 n) { published.put(table.products[r] + n * s2, 0.0f); });           \
            } else {                                                                                               \
                projection::stage_points(ExpertReaders{});                                                         \
                routed::gemv_gathered_or_inblock<Shape, EXPERT_INBLOCK, EXPERT_RECIPE, true>(                      \
                    shared, table, SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT), EXPERT_ROWS, (unsigned)M,           \
                    SEISMIC_DIM_F, group, H, PACKETS_MATRIX(KERNEL_W0, down), projection::NoWeight{}, epi);        \
            }                                                                                                      \
        } else {                                                                                                   \
            seismic_dependency_start();                                                                            \
        }                                                                                                          \
    } else {                                                                                                       \
        projection::stage_points(SharedReaders{});                                                                 \
        const SharedPublishEpi epi{published.offset(K * (ROUTED_PUBLISHED_S1)), ROUTED_PUBLISHED_S0, s2};          \
        if constexpr (SHARED_INBLOCK) {                                                                            \
            routed::gemv_inblock<Shape, SHARED_RECIPE, true>(                                                      \
                shared, SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT),                                                \
                [&](unsigned r) { return (projection::u64)r * SEISMIC_SHARED_PRODUCT_STRIDE_0; }, (unsigned)M,     \
                (unsigned)M, SEISMIC_DIM_S, group, H, KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN)),       \
                projection::NoWeight{}, epi);                                                                      \
        } else {                                                                                                   \
            const Pro pro{SHARED_ROWS, SHARED_STRIDE_0, projection::AllRows{}};                                    \
            projection::gemv_segment_ready<Shape>(shared, projection::after_dependency(pro), (unsigned)M,          \
                                                  SEISMIC_DIM_S / 64, group, H,                                    \
                                                  KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN)),           \
                                                  projection::NoWeight{}, epi);                                    \
        }                                                                                                          \
    }                                                                                                              \
    ROUTED_OUTPUT_GATHERED_ARRIVED(gridDim.y, blockIdx.x, blockIdx.x * CHANNELS, CHANNELS)
