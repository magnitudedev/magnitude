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
template <int RHT_MODE>
__device__ __forceinline__ void routed_output_rht_stage_warp(const projection::u8 *src_row, projection::u8 *out_row,
                                                             projection::u64 blk, projection::u32 lane) {
    const Pro source{src_row, 0ull, projection::AllRows{}};
    const projection::u64 col = blk + static_cast<projection::u64>(lane) * 8ull;
    float vals[8];
    if (source.can_vec4(0u)) {
        float lo4[4], hi4[4];
        source.value4(nullptr, 0u, col, lo4);
        source.value4(nullptr, 0u, col + 4ull, hi4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vals[j] = lo4[j];
            vals[j + 4] = hi4[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            vals[j] = source.value(nullptr, 0u, col + static_cast<projection::u64>(j));
    }
    rht::fwht_256_warp_mode<RHT_MODE>(vals, lane);
    float out_lo[4] = {vals[0], vals[1], vals[2], vals[3]};
    float out_hi[4] = {vals[4], vals[5], vals[6], vals[7]};
    const element::Out<activation::Act> dst = element::out_over_scratch<activation::Act>(out_row);
    dst.template put_span<4>(col, out_lo);
    dst.template put_span<4>(col + 4ull, out_hi);
}

#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS)
constexpr bool EXPERT_RHT_STAGED = true;
#define EXPERT_RHT_ROWS SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS)
#define EXPERT_RHT_STRIDE_0 (SEISMIC_DIM_K * SEISMIC_DIM_F)
#define EXPERT_RHT_STRIDE_1 SEISMIC_DIM_F
#define ROUTED_OUTPUT_RHT_STAGE_EXPERT_WARP(b, K, blk, lane)                                                       \
    do {                                                                                                           \
        const projection::u64 m = (b) / (K), k = (b) % (K);                                                        \
        const projection::u8 *const src =                                                                          \
            SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT) +                                                           \
            (m * SEISMIC_EXPERT_PRODUCT_STRIDE_0 + k * SEISMIC_EXPERT_PRODUCT_STRIDE_1) * 2ull;                    \
        projection::u8 *const out =                                                                                \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS) + (b) * SEISMIC_DIM_F * 2ull;                  \
        routed_output_rht_stage_warp<SEISMIC_STATIC_RHT>(src, out, (blk), (lane));                                 \
    } while (0)
#else
constexpr bool EXPERT_RHT_STAGED = false;
#define EXPERT_RHT_ROWS SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT)
#define EXPERT_RHT_STRIDE_0 SEISMIC_EXPERT_PRODUCT_STRIDE_0
#define EXPERT_RHT_STRIDE_1 SEISMIC_EXPERT_PRODUCT_STRIDE_1
#define ROUTED_OUTPUT_RHT_STAGE_EXPERT_WARP(b, K, blk, lane) do {} while (0)
#endif
#if SEISMIC_STATIC_SRHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS)
constexpr bool SHARED_RHT_STAGED = true;
#define SHARED_RHT_ROWS SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS)
#define SHARED_RHT_STRIDE_0 SEISMIC_DIM_S
#define ROUTED_OUTPUT_RHT_STAGE_SHARED_WARP(m, blk, lane)                                                          \
    do {                                                                                                           \
        const projection::u8 *const src =                                                                          \
            SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT) + (m) * SEISMIC_SHARED_PRODUCT_STRIDE_0 * 2ull;             \
        projection::u8 *const out =                                                                                \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS) + (m) * SEISMIC_DIM_S * 2ull;                  \
        routed_output_rht_stage_warp<SEISMIC_STATIC_SRHT>(src, out, (blk), (lane));                                \
    } while (0)
#else
constexpr bool SHARED_RHT_STAGED = false;
#define SHARED_RHT_ROWS SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT)
#define SHARED_RHT_STRIDE_0 SEISMIC_SHARED_PRODUCT_STRIDE_0
#define ROUTED_OUTPUT_RHT_STAGE_SHARED_WARP(m, blk, lane) do {} while (0)
#endif

#define EXPERT_ROWS \
    (EXPERT_NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) : EXPERT_RHT_ROWS)
#define EXPERT_STRIDE_0 (EXPERT_NVFP4 ? SEISMIC_DIM_K * SEISMIC_DIM_F : EXPERT_RHT_STRIDE_0)
#define EXPERT_STRIDE_1 (EXPERT_NVFP4 ? SEISMIC_DIM_F : EXPERT_RHT_STRIDE_1)
#define SHARED_ROWS \
    (SHARED_NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_SHARED_DOWN_OPERANDS) : SHARED_RHT_ROWS)
#define SHARED_STRIDE_0 (SHARED_NVFP4 ? SEISMIC_DIM_S : SHARED_RHT_STRIDE_0)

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

#define ROUTED_OUTPUT_RHT_STAGE_BODY                                                                               \
    seismic_dependency_start();                                                                                    \
    const projection::u64 wid = (projection::u64)blockIdx.x * 8ull + (projection::u64)(threadIdx.x >> 5u);         \
    const projection::u32 lane = threadIdx.x & 31u;                                                                \
    const projection::u64 K = SEISMIC_DIM_K;                                                                       \
    const projection::u64 expert_warps =                                                                           \
        (SEISMIC_STATIC_RHT != 0) ? (SEISMIC_DIM_M * K * (SEISMIC_DIM_F / 256ull)) : 0ull;                         \
    if constexpr (SEISMIC_STATIC_RHT != 0) {                                                                       \
        if (wid < expert_warps) {                                                                                  \
            constexpr projection::u64 f_blks = SEISMIC_DIM_F / 256ull;                                             \
            const projection::u64 b = wid / f_blks;                                                                \
            const projection::u64 blk = (wid % f_blks) * 256ull;                                                   \
            ROUTED_OUTPUT_RHT_STAGE_EXPERT_WARP(b, K, blk, lane);                                                  \
            return;                                                                                                \
        }                                                                                                          \
    }                                                                                                              \
    if constexpr (SEISMIC_STATIC_SRHT != 0) {                                                                      \
        constexpr projection::u64 s_blks = SEISMIC_DIM_S / 256ull;                                                 \
        const projection::u64 swid = wid - expert_warps;                                                           \
        if (swid < SEISMIC_DIM_M * s_blks) {                                                                       \
            const projection::u64 m = swid / s_blks;                                                               \
            const projection::u64 blk = (swid % s_blks) * 256ull;                                                  \
            ROUTED_OUTPUT_RHT_STAGE_SHARED_WARP(m, blk, lane);                                                     \
        }                                                                                                          \
    }

#define ROUTED_OUTPUT_STAGE_BODY                                                                                   \
    seismic_dependency_start();                                                                                    \
    const projection::u64 K = SEISMIC_DIM_K, b = blockIdx.x;                                                       \
    if (b < SEISMIC_DIM_M * K) {                                                                                   \
        if constexpr (EXPERT_NVFP4) {                                                                              \
            const projection::u64 m = b / K, k = b % K;                                                            \
            const Pro row{EXPERT_RHT_ROWS + (m * EXPERT_RHT_STRIDE_0 + k * EXPERT_RHT_STRIDE_1) * 2, 0,            \
                          projection::AllRows{}};                                                                  \
            projection::form_gemv_row(projection::Operands<EXPERT_RECIPE, Pro>{row}, 0, SEISMIC_DIM_F,             \
                                      SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) + b * SEISMIC_DIM_F * 2); \
        }                                                                                                          \
    } else if constexpr (SHARED_NVFP4) {                                                                           \
        const projection::u64 m = b - SEISMIC_DIM_M * K;                                                           \
        const Pro row{SHARED_RHT_ROWS + m * SHARED_RHT_STRIDE_0 * 2, 0, projection::AllRows{}};                    \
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
        const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + slot * SEISMIC_ROUTES_STRIDE_1];                   \
        const slab::Matrix down = DOWN_WEIGHTS(m, slot, expert);                                                   \
        if (down.stack == nullptr) {                                                                               \
            seismic_dependency_start();                                                                            \
            routed::zero_block_rows<Shape>(H, [&](projection::u64 n) { epi.published.put(n * s2, 0.0f); });        \
        } else {                                                                                                   \
            projection::stage_points(ExpertReaders{});                                                             \
            constexpr bool EXPERT_INLINE_RHT = (SEISMIC_STATIC_RHT != 0) && USE_SHARED_ROW;                        \
            constexpr bool EXPERT_STAGED_RHT = (SEISMIC_STATIC_RHT != 0) && !USE_SHARED_ROW;                       \
            static_assert(!EXPERT_INLINE_RHT || !EXPERT_NVFP4,                                                     \
                          "inline expert RHT requires rounded operands");                                          \
            static_assert(!EXPERT_STAGED_RHT || EXPERT_RHT_STAGED,                                                 \
                          "staged expert RHT requires rht_expert_operands scratch");                               \
            const projection::u8 *expert_src =                                                                     \
                EXPERT_STAGED_RHT ? EXPERT_RHT_ROWS : SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT);                  \
            const projection::u64 expert_s0 = EXPERT_STAGED_RHT ? EXPERT_RHT_STRIDE_0 : SEISMIC_EXPERT_PRODUCT_STRIDE_0; \
            const projection::u64 expert_s1 = EXPERT_STAGED_RHT ? EXPERT_RHT_STRIDE_1 : SEISMIC_EXPERT_PRODUCT_STRIDE_1; \
            const Pro raw_row{expert_src + (m * expert_s0 + slot * expert_s1) * 2,                                 \
                              0, projection::AllRows{}};                                                           \
            const auto expert_epi = projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DR > 1), false>::wrap( \
                epi,                                                                                               \
                projection::scale_ref<(SEISMIC_DIM_DR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE),                \
                                                            SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0,           \
                                                            (projection::u64)expert, SEISMIC_DOWN_SCALE_STRIDE_1), \
                projection::ScaleRef<false>{1.0f});                                                                \
            const auto expert_pro = projection::Operands<                                                          \
                EXPERT_RECIPE, projection::WithRht<EXPERT_INLINE_RHT ? SEISMIC_STATIC_RHT : 0, Pro>>{              \
                projection::with_rht<EXPERT_INLINE_RHT ? SEISMIC_STATIC_RHT : 0>(raw_row)};                        \
            projection::gemv_segment_ready<Shape>(                                                                 \
                shared,                                                                                            \
                projection::one_row_source_after_dependency<USE_SHARED_ROW>(                                       \
                    expert_pro, SEISMIC_DIM_F,                                                                     \
                    EXPERT_NVFP4                                                                                   \
                        ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPERT_DOWN_OPERANDS) +                               \
                              (m * K + slot) * SEISMIC_DIM_F * 2                                                   \
                        : nullptr),                                                                                \
                1u, SEISMIC_DIM_F / 64, group, H, PACKETS_MATRIX(KERNEL_W0, down), projection::NoWeight{},         \
                expert_epi);                                                                                       \
        }                                                                                                          \
    } else {                                                                                                       \
        projection::stage_points(SharedReaders{});                                                                 \
        constexpr bool SHARED_INLINE_RHT = (SEISMIC_STATIC_SRHT != 0) && USE_SHARED_ROW;                           \
        constexpr bool SHARED_STAGED_RHT = (SEISMIC_STATIC_SRHT != 0) && !USE_SHARED_ROW;                          \
        static_assert(!SHARED_INLINE_RHT || !SHARED_NVFP4,                                                         \
                      "inline shared RHT requires rounded operands");                                              \
        static_assert(!SHARED_STAGED_RHT || SHARED_RHT_STAGED,                                                     \
                      "staged shared RHT requires rht_shared_operands scratch");                                   \
        const projection::u8 *shared_src =                                                                         \
            SHARED_STAGED_RHT ? SHARED_RHT_ROWS : SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT);                      \
        const projection::u64 shared_s0 = SHARED_STAGED_RHT ? SHARED_RHT_STRIDE_0 : SEISMIC_SHARED_PRODUCT_STRIDE_0; \
        const Pro raw_row{shared_src + m * shared_s0 * 2, 0, projection::AllRows{}};                               \
        const auto shared_epi = projection::scaling<(SEISMIC_DIM_SDS != 0), (SEISMIC_DIM_SDS > 1), false>::wrap(   \
            epi,                                                                                                   \
            projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN_SCALE),      \
                                                               SEISMIC_DIM_SDS,                                    \
                                                               SEISMIC_SHARED_DOWN_SCALE_STRIDE_0),                \
            projection::ScaleRef<false>{1.0f});                                                                    \
        const auto shared_pro = projection::Operands<                                                              \
            SHARED_RECIPE, projection::WithRht<SHARED_INLINE_RHT ? SEISMIC_STATIC_SRHT : 0, Pro>>{                 \
            projection::with_rht<SHARED_INLINE_RHT ? SEISMIC_STATIC_SRHT : 0>(raw_row)};                           \
        projection::gemv_segment_ready<Shape>(                                                                     \
            shared,                                                                                                \
            projection::one_row_source_after_dependency<USE_SHARED_ROW>(                                           \
                shared_pro, SEISMIC_DIM_S,                                                                         \
                SHARED_NVFP4 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_SHARED_DOWN_OPERANDS) + m * SEISMIC_DIM_S * 2    \
                             : nullptr),                                                                           \
            1u, SEISMIC_DIM_S / 64, group, H, KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN)),               \
            projection::NoWeight{}, shared_epi);                                                                   \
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
    const projection::u64 group = Shape::tile_group();                                                             \
    const projection::u64 s2 = ROUTED_PUBLISHED_S2;                                                                \
    const element::Out<activation::Act> published = ROUTED_PUBLISHED_OUT;                                          \
    constexpr bool EXPERT_INBLOCK =                                                                                \
        (NB == 1) && (SEISMIC_STATIC_RHT == 0) && routed::gathered_inblock_op<EXPERT_RECIPE>(SEISMIC_DIM_F);       \
    constexpr bool SHARED_INBLOCK =                                                                                \
        (NB == 1) && (SEISMIC_STATIC_SRHT == 0) && routed::gathered_inblock_op<SHARED_RECIPE>(SEISMIC_DIM_S);      \
    constexpr bool SUMMED_RHT_INBLOCK =                                                                            \
        (NB == 1) && !EXPERT_NVFP4 && !SHARED_NVFP4 &&                                                             \
        routed::gathered_inblock_rht<packets::W0, packets::W1>(SEISMIC_DIM_F, SEISMIC_DIM_S);                      \
    constexpr bool EXPERT_RHT_INBLOCK = SUMMED_RHT_INBLOCK && (SEISMIC_STATIC_RHT != 0);                           \
    constexpr bool SHARED_RHT_INBLOCK = SUMMED_RHT_INBLOCK && (SEISMIC_STATIC_SRHT != 0);                          \
    /* For Trellis weights, schedule the shared expert (`M` rows, heaviest CTA) at */                              \
    /* `blockIdx.y == 0` so it launches first and overlaps behind routed choices. */                               \
    constexpr bool OUTPUT_TRELLIS =                                                                                \
        projection::IsTrellisWeight<packets::W0>::value || projection::IsTrellisWeight<packets::W1>::value;        \
    const projection::u64 choices = M * K;                                                                         \
    if (OUTPUT_TRELLIS ? (blockIdx.y > 0) : (blockIdx.y < choices)) {                                              \
        const unsigned choice = OUTPUT_TRELLIS ? (unsigned)(blockIdx.y - 1) : (unsigned)blockIdx.y;                \
        const projection::u64 m = choice / K, slot = choice % K;                                                   \
        const int *routes = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES));                     \
        const auto record = [&](unsigned c) {                                                                      \
            const int ex = routed::route(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, (unsigned)K, c); \
            return routed::ChoiceKey{ex, DOWN_SOURCE(c / (unsigned)K, c % (unsigned)K, ex).code, true};            \
        };                                                                                                         \
        const projection::u64 row0 =                                                                               \
            (EXPERT_INBLOCK || EXPERT_RHT_INBLOCK) ? SEISMIC_EXPERT_PRODUCT_STRIDE_0 : EXPERT_STRIDE_0;            \
        const projection::u64 row1 =                                                                               \
            (EXPERT_INBLOCK || EXPERT_RHT_INBLOCK) ? SEISMIC_EXPERT_PRODUCT_STRIDE_1 : EXPERT_STRIDE_1;            \
        if (routed::gather(table, record, (unsigned)M, (unsigned)K, choice, row0, row1, ROUTED_PUBLISHED_S0,       \
                           ROUTED_PUBLISHED_S1)) {                                                                 \
            const auto epi = projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DR > 1), false>::wrap(        \
                GatheredPublishEpi{published, table.products, s2},                                                 \
                projection::scale_ref<(SEISMIC_DIM_DR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE),                \
                                                            SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0,           \
                                                            (projection::u64)table.expert,                         \
                                                            SEISMIC_DOWN_SCALE_STRIDE_1),                          \
                projection::ScaleRef<false>{1.0f});                                                                \
            const slab::Matrix down = DOWN_WEIGHTS(m, slot, table.expert);                                         \
            if (down.stack == nullptr) {                                                                           \
                seismic_dependency_start();                                                                        \
                for (unsigned r = 0; r < table.count; ++r)                                                         \
                    routed::zero_block_rows<Shape>(                                                                \
                        H, [&](projection::u64 n) { published.put(table.products[r] + n * s2, 0.0f); });           \
            } else {                                                                                               \
                projection::stage_points(ExpertReaders{});                                                         \
                routed::gemv_gathered_or_inblock<Shape, EXPERT_INBLOCK, EXPERT_RECIPE, true, SEISMIC_STATIC_RHT,   \
                                                 EXPERT_RHT_INBLOCK>(                                              \
                    shared, table, SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT), EXPERT_ROWS, (unsigned)M,           \
                    SEISMIC_DIM_F, group, H, PACKETS_MATRIX(KERNEL_W0, down), projection::NoWeight{}, epi);        \
            }                                                                                                      \
        } else {                                                                                                   \
            seismic_dependency_start();                                                                            \
        }                                                                                                          \
    } else {                                                                                                       \
        projection::stage_points(SharedReaders{});                                                                 \
        const auto epi = projection::scaling<(SEISMIC_DIM_SDS != 0), (SEISMIC_DIM_SDS > 1), false>::wrap(          \
            SharedPublishEpi{published.offset(K * (ROUTED_PUBLISHED_S1)), ROUTED_PUBLISHED_S0, s2},                \
            projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN_SCALE),      \
                                                               SEISMIC_DIM_SDS,                                    \
                                                               SEISMIC_SHARED_DOWN_SCALE_STRIDE_0),                \
            projection::ScaleRef<false>{1.0f});                                                                    \
        if constexpr (SHARED_INBLOCK) {                                                                            \
            routed::gemv_inblock<Shape, SHARED_RECIPE, true>(                                                      \
                shared, SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT),                                                \
                [&](unsigned r) { return (projection::u64)r * SEISMIC_SHARED_PRODUCT_STRIDE_0; }, (unsigned)M,     \
                (unsigned)M, SEISMIC_DIM_S, group, H, KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN)),       \
                projection::NoWeight{}, epi);                                                                      \
        } else if constexpr (SHARED_RHT_INBLOCK) {                                                                 \
            routed::gemv_inblock_rht<Shape, SEISMIC_STATIC_SRHT, true>(                                            \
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
