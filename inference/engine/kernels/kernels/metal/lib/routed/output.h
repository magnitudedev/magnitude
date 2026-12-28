// The decode output projections of Qwen's fused routed feed-forward (M <=
// VERIFY_ROWS), shared by `routed_output` and `routed_output_project`: threadgroup (x, m)
// owns the TILE output channels of tile x for row m and runs K + 1
// simdgroups side by side: simdgroup k < K projects choice k through its
// expert's down rows, simdgroup K the shared
// expert's down rows. Each lane group (LANES lanes) of a simdgroup owns ROWS
// channels; its lanes own the packets sub, sub + LANES, ... of every
// channel's row (`routed::project_channels`).
//
// The projections meet in threadgroup memory; their join is
// `lib/routed/output_sum.h`'s. Gathered (`routed_output`'s GATHERED,
// `routed::output_project_gathered`), each expert's first choice simdgroup
// projects every choice of that expert in one weight pass, and row 0's shared
// expert simdgroup projects every row in one weight pass, publishing directly
// to `published`.

#define KERNEL_W0 SEISMIC_EXPERT_DOWN
#define KERNEL_W1 SEISMIC_SHARED_DOWN
// The includer defines ROUTED_SOURCE_ROWS, the sources' rows: the entry's
// XS (0 for a resident layer), or SOURCE_ROWS where the entry's layers
// stream.
#include "channels.h"

namespace routed {

#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS)
#define ROUTED_OUTPUT_RHT_EXPERT_PARAM device const uchar *rht_expert_operands [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS)]],
#define ROUTED_OUTPUT_RHT_EXPERT_MUT_PARAM device uchar *rht_expert_operands [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS)]],
#define ROUTED_OUTPUT_EXPERT_PTR rht_expert_operands
#define ROUTED_OUTPUT_EXPERT_S0 ulong(SEISMIC_DIM_K * SEISMIC_DIM_F)
#define ROUTED_OUTPUT_EXPERT_S1 ulong(SEISMIC_DIM_F)
#define ROUTED_OUTPUT_EXPERT_S2 1ul
#define ROUTED_OUTPUT_EXPERT_RHT 0u
#else
#define ROUTED_OUTPUT_RHT_EXPERT_PARAM
#define ROUTED_OUTPUT_RHT_EXPERT_MUT_PARAM
#define ROUTED_OUTPUT_EXPERT_PTR expert_product
#define ROUTED_OUTPUT_EXPERT_S0 SEISMIC_EXPERT_PRODUCT_STRIDE_0
#define ROUTED_OUTPUT_EXPERT_S1 SEISMIC_EXPERT_PRODUCT_STRIDE_1
#define ROUTED_OUTPUT_EXPERT_S2 SEISMIC_EXPERT_PRODUCT_STRIDE_2
#define ROUTED_OUTPUT_EXPERT_RHT uint(SEISMIC_STATIC_RHT)
#endif

#if SEISMIC_STATIC_SRHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS)
#define ROUTED_OUTPUT_RHT_SHARED_PARAM device const uchar *rht_shared_operands [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS)]],
#define ROUTED_OUTPUT_RHT_SHARED_MUT_PARAM device uchar *rht_shared_operands [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS)]],
#define ROUTED_OUTPUT_SHARED_PTR rht_shared_operands
#define ROUTED_OUTPUT_SHARED_S0 ulong(SEISMIC_DIM_S)
#define ROUTED_OUTPUT_SHARED_S1 1ul
#define ROUTED_OUTPUT_SHARED_RHT 0u
#else
#define ROUTED_OUTPUT_RHT_SHARED_PARAM
#define ROUTED_OUTPUT_RHT_SHARED_MUT_PARAM
#define ROUTED_OUTPUT_SHARED_PTR shared_product
#define ROUTED_OUTPUT_SHARED_S0 SEISMIC_SHARED_PRODUCT_STRIDE_0
#define ROUTED_OUTPUT_SHARED_S1 SEISMIC_SHARED_PRODUCT_STRIDE_1
#define ROUTED_OUTPUT_SHARED_RHT uint(SEISMIC_STATIC_SRHT)
#endif

#define ROUTED_OUTPUT_RHT_PARAMS ROUTED_OUTPUT_RHT_EXPERT_PARAM ROUTED_OUTPUT_RHT_SHARED_PARAM
#define ROUTED_OUTPUT_RHT_MUT_PARAMS ROUTED_OUTPUT_RHT_EXPERT_MUT_PARAM ROUTED_OUTPUT_RHT_SHARED_MUT_PARAM

// Run one 256-column RHT staging warp `warp` across expert + shared products.
#define ROUTED_OUTPUT_RHT_STAGE_WARP(warp)                                                                             \
    do {                                                                                                               \
        const uint expert_blks = (uint(SEISMIC_STATIC_RHT) != 0u) ? (uint(SEISMIC_DIM_F) >> 8u) : 0u;                  \
        const uint total_expert = uint(SEISMIC_DIM_M) * uint(SEISMIC_DIM_K) * expert_blks;                             \
        if ((warp) < total_expert) {                                                                                   \
            ROUTED_OUTPUT_RHT_STAGE_EXPERT_WARP(warp, expert_blks)                                                     \
        } else {                                                                                                       \
            ROUTED_OUTPUT_RHT_STAGE_SHARED_WARP((warp) - total_expert)                                                 \
        }                                                                                                              \
    } while (false)

#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_EXPERT_OPERANDS)
#define ROUTED_OUTPUT_RHT_STAGE_EXPERT_WARP(warp, expert_blks)                                                         \
    const uint b = (warp) / (expert_blks);                                                                             \
    const uint blk = ((warp) - b * (expert_blks)) << 8u;                                                               \
    const ulong m = b / uint(SEISMIC_DIM_K), k = b % uint(SEISMIC_DIM_K);                                              \
    routed::rht_stage_warp<uint(SEISMIC_STATIC_RHT)>(                                                                  \
        expert_product + (m * SEISMIC_EXPERT_PRODUCT_STRIDE_0 + k * SEISMIC_EXPERT_PRODUCT_STRIDE_1) * routed::Act::bytes, \
        SEISMIC_EXPERT_PRODUCT_STRIDE_2,                                                                               \
        rht_expert_operands + ulong(b) * ulong(SEISMIC_DIM_F) * routed::Act::bytes,                                    \
        uint(SEISMIC_DIM_F), blk, lane);
#else
#define ROUTED_OUTPUT_RHT_STAGE_EXPERT_WARP(warp, expert_blks)
#endif

#if SEISMIC_STATIC_SRHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_SHARED_OPERANDS)
#define ROUTED_OUTPUT_RHT_STAGE_SHARED_WARP(sw)                                                                        \
    const uint shared_blks = uint(SEISMIC_DIM_S) >> 8u;                                                                \
    if ((sw) < uint(SEISMIC_DIM_M) * shared_blks) {                                                                    \
        const ulong m = (sw) / shared_blks;                                                                            \
        const uint blk = ((sw) - uint(m) * shared_blks) << 8u;                                                         \
        routed::rht_stage_warp<uint(SEISMIC_STATIC_SRHT)>(                                                             \
            shared_product + m * SEISMIC_SHARED_PRODUCT_STRIDE_0 * routed::Act::bytes,                                 \
            SEISMIC_SHARED_PRODUCT_STRIDE_1,                                                                           \
            rht_shared_operands + m * ulong(SEISMIC_DIM_S) * routed::Act::bytes,                                       \
            uint(SEISMIC_DIM_S), blk, lane);                                                                           \
    }
#else
#define ROUTED_OUTPUT_RHT_STAGE_SHARED_WARP(sw)
#endif

// Fused RHT staging on warps 1..simdgroups-1 of `routed_output*_gather` (or
// warp 0 after `build_worklist` when launched with 1 simdgroup on non-Trellis).
#define ROUTED_OUTPUT_GATHER_RHT_WORK(START, STRIDE)                                                                   \
    do {                                                                                                               \
        const uint expert_blks = (uint(SEISMIC_STATIC_RHT) != 0u) ? (uint(SEISMIC_DIM_F) >> 8u) : 0u;                  \
        const uint shared_blks = (uint(SEISMIC_STATIC_SRHT) != 0u) ? (uint(SEISMIC_DIM_S) >> 8u) : 0u;                 \
        const uint total_warps = uint(SEISMIC_DIM_M) * (uint(SEISMIC_DIM_K) * expert_blks + shared_blks);              \
        for (uint warp = (START); warp < total_warps; warp += (STRIDE))                                                \
            ROUTED_OUTPUT_RHT_STAGE_WARP(warp);                                                                        \
    } while (false)

template <uint ROWS, uint LANES> constexpr uint output_tile() {
    return (32u / LANES) * ROWS;
}

// The product packets each simdgroup stages at once (`project_channels`).
template <uint LANES> constexpr uint output_stage() {
    constexpr uint COLUMNS = uint(SEISMIC_DIM_F) > uint(SEISMIC_DIM_S) ? uint(SEISMIC_DIM_F) : uint(SEISMIC_DIM_S);
    constexpr bool FORCE_STAGE = (ROUTED_OUTPUT_EXPERT_RHT != 0u) || (ROUTED_OUTPUT_SHARED_RHT != 0u);
    return stage_packets<uint(SEISMIC_DIM_K) + 1u, LANES, (COLUMNS + 31u) / 32u, false, FORCE_STAGE>();
}

// Each simdgroup's region of the projections in threadgroup memory, in
// floats (`projection_region`).
template <uint ROWS, uint LANES> constexpr uint output_region() {
    return projection_region<output_tile<ROWS, LANES>(), output_stage<LANES>()>();
}

// Slot `slot`'s projection of row m, by one simdgroup: choice k = slot < K
// (its down rows of `expert_down`, `decode_source`, `expert_matrix`: a bank
// record of its table or a host tier record of `tier_down` read in place),
// or the shared expert (slot K), into `projected` (TILE channels from
// `first`; its `output_region()` floats, a stage of its product while it
// projects).
template <uint ROWS, uint LANES>
inline void output_project(device const uchar *expert_product, device const uchar *shared_product,
    device const int *routes, device const int *sources, device const ulong *expert_down,
    device const ulong *tier_down, device const uchar *shared_down, device const float *down_scale,
    device const float *shared_down_scale, ulong m,
    uint first, uint slot, uint lane, threadgroup float *projected, constant ulong *seismic_words) {
    constexpr uint TILE = output_tile<ROWS, LANES>();
    constexpr uint K = uint(SEISMIC_DIM_K);
    const uint rows = uint(SEISMIC_DIM_H);
    if (slot < K) {
        const ulong k = slot;
        const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];
        const slab::Source source = decode_source(sources, ROUTED_SOURCE_ROWS, SEISMIC_SOURCES_STRIDE_1,
            SEISMIC_SOURCES_STRIDE_2, m, k, expert);
        if (source.none()) {
            // A choice reading no record (the CPU's, or a failed one): a zero
            // projection.
            for (uint channel = lane; channel < TILE; channel += 32)
                projected[channel] = 0.0f;
            return;
        }
        const auto in = projection::with_rht<ROUTED_OUTPUT_EXPERT_RHT>(activation(expert_product
                + (m * ROUTED_OUTPUT_EXPERT_S0 + k * ROUTED_OUTPUT_EXPERT_S1) * Act::bytes,
            0, ROUTED_OUTPUT_EXPERT_S2, uint(SEISMIC_DIM_F)));
        const auto down = expert_matrix<packets::W0>(Experts{expert_down, tier_down}, source,
            KERNEL_W0_LAYOUT(SEISMIC_DIM_F), SEISMIC_DIM_F);
        // The down weights' operand rows (the product rows, or NVFP4
        // operands), which each simdgroup forms alone.
        const auto x = projection::operands<projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE>::lone_row(
            in, uint(SEISMIC_DIM_F), lane);
        if constexpr (SEISMIC_DIM_DS != 0) {
            const auto scale = projection::scale_ref<(SEISMIC_DIM_DR > 1)>(
                down_scale, SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0, ulong(expert), SEISMIC_DOWN_SCALE_STRIDE_1);
            project_channels<packets::W0, ROWS, LANES, uint(SEISMIC_DIM_F), output_stage<LANES>()>(x, down, first,
                rows, uint(SEISMIC_DIM_F), projected, lane, scale);
        } else {
            project_channels<packets::W0, ROWS, LANES, uint(SEISMIC_DIM_F), output_stage<LANES>()>(x, down, first,
                rows, uint(SEISMIC_DIM_F), projected, lane, projection::Unscaled{});
        }
        return;
    }
    const auto in = projection::with_rht<ROUTED_OUTPUT_SHARED_RHT>(activation(
        shared_product + m * ROUTED_OUTPUT_SHARED_S0 * Act::bytes, 0,
        ROUTED_OUTPUT_SHARED_S1, uint(SEISMIC_DIM_S)));
    const auto down = weights<packets::W1>(shared_down, KERNEL_W1_LAYOUT(SEISMIC_DIM_S), 0, SEISMIC_DIM_S);
    const auto x = projection::operands<projection::OperandRecipe<packets::W1_OPERAND_RECIPE>::RECIPE>::lone_row(
        in, uint(SEISMIC_DIM_S), lane);
    if constexpr (SEISMIC_DIM_SDS != 0) {
        const auto scale = projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(
            shared_down_scale, SEISMIC_DIM_SDS, SEISMIC_SHARED_DOWN_SCALE_STRIDE_0);
        project_channels<packets::W1, ROWS, LANES, uint(SEISMIC_DIM_S), output_stage<LANES>()>(x, down, first, rows,
            uint(SEISMIC_DIM_S), projected, lane, scale);
    } else {
        project_channels<packets::W1, ROWS, LANES, uint(SEISMIC_DIM_S), output_stage<LANES>()>(x, down, first, rows,
            uint(SEISMIC_DIM_S), projected, lane, projection::Unscaled{});
    }
}

template <uint ROWS, uint LANES>
inline void output_project_tgem(device const uchar *expert_product, device const uchar *shared_product,
    device const int *routes, device const int *sources, device const ulong *expert_down,
    device const ulong *tier_down, device const uchar *shared_down, device const float *down_scale,
    device const float *shared_down_scale, ulong m,
    uint first, uint slot, uint lane, threadgroup float *projected, threadgroup const uint *tgem_lut,
    constant ulong *seismic_words) {
    constexpr uint TILE = output_tile<ROWS, LANES>();
    constexpr uint K = uint(SEISMIC_DIM_K);
    const uint rows = uint(SEISMIC_DIM_H);
    if (slot < K) {
        const ulong k = slot;
        const int expert = routes[m * SEISMIC_ROUTES_STRIDE_0 + k * SEISMIC_ROUTES_STRIDE_1];
        const slab::Source source = decode_source(sources, ROUTED_SOURCE_ROWS, SEISMIC_SOURCES_STRIDE_1,
            SEISMIC_SOURCES_STRIDE_2, m, k, expert);
        if (source.none()) {
            for (uint channel = lane; channel < TILE; channel += 32)
                projected[channel] = 0.0f;
            return;
        }
        const auto in = projection::with_rht<ROUTED_OUTPUT_EXPERT_RHT>(activation(expert_product
                + (m * ROUTED_OUTPUT_EXPERT_S0 + k * ROUTED_OUTPUT_EXPERT_S1) * Act::bytes,
            0, ROUTED_OUTPUT_EXPERT_S2, uint(SEISMIC_DIM_F)));
        const auto down = expert_matrix<packets::W0>(Experts{expert_down, tier_down}, source,
            KERNEL_W0_LAYOUT(SEISMIC_DIM_F), SEISMIC_DIM_F);
        const auto x = projection::operands<projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE>::lone_row(
            in, uint(SEISMIC_DIM_F), lane);
        if constexpr (SEISMIC_DIM_DS != 0) {
            const auto scale = projection::scale_ref<(SEISMIC_DIM_DR > 1)>(
                down_scale, SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0, ulong(expert), SEISMIC_DOWN_SCALE_STRIDE_1);
            project_channels_tgem<packets::W0, ROWS, LANES, uint(SEISMIC_DIM_F), output_stage<LANES>()>(x, down, first,
                rows, uint(SEISMIC_DIM_F), projected, tgem_lut, lane, scale);
        } else {
            project_channels_tgem<packets::W0, ROWS, LANES, uint(SEISMIC_DIM_F), output_stage<LANES>()>(x, down, first,
                rows, uint(SEISMIC_DIM_F), projected, tgem_lut, lane, projection::Unscaled{});
        }
        return;
    }
    const auto in = projection::with_rht<ROUTED_OUTPUT_SHARED_RHT>(activation(
        shared_product + m * ROUTED_OUTPUT_SHARED_S0 * Act::bytes, 0,
        ROUTED_OUTPUT_SHARED_S1, uint(SEISMIC_DIM_S)));
    const auto down = weights<packets::W1>(shared_down, KERNEL_W1_LAYOUT(SEISMIC_DIM_S), 0, SEISMIC_DIM_S);
    const auto x = projection::operands<projection::OperandRecipe<packets::W1_OPERAND_RECIPE>::RECIPE>::lone_row(
        in, uint(SEISMIC_DIM_S), lane);
    if constexpr (SEISMIC_DIM_SDS != 0) {
        const auto scale = projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(
            shared_down_scale, SEISMIC_DIM_SDS, SEISMIC_SHARED_DOWN_SCALE_STRIDE_0);
        project_channels_tgem<packets::W1, ROWS, LANES, uint(SEISMIC_DIM_S), output_stage<LANES>()>(x, down, first, rows,
            uint(SEISMIC_DIM_S), projected, tgem_lut, lane, scale);
    } else {
        project_channels_tgem<packets::W1, ROWS, LANES, uint(SEISMIC_DIM_S), output_stage<LANES>()>(x, down, first, rows,
            uint(SEISMIC_DIM_S), projected, tgem_lut, lane, projection::Unscaled{});
    }
}

template <uint ROWS, uint LANES>
constexpr bool output_all_multi_matrix() {
    return SEISMIC_HAS_TENSOR_OPS && (output_tile<ROWS, LANES>() == 8u || output_tile<ROWS, LANES>() == 16u)
        && (packets::trellis_grid<packets::W0>::value != 0u) && (packets::trellis_grid<packets::W1>::value != 0u)
        && ((uint(SEISMIC_DIM_F) & 31u) == 0u) && ((uint(SEISMIC_DIM_S) & 31u) == 0u);
}

template <uint ROWS, uint LANES>
constexpr uint output_matrix_sg() {
    return (output_all_multi_matrix<ROWS, LANES>() && output_tile<ROWS, LANES>() == 8u)
        ? 2u
        : GATHERED_SUMMED_SIMDGROUPS;
}

// Gathered decode output projections: threadgroup (group.x, u) owns unique
// expert `u < worklist->count` (or the shared expert at `u == worklist->count`),
// and all simdgroups cooperatively stage the expert's rows once into `tg` and
// split the threadgroup's `4 * TILE` output channels. Each slot is published
// directly in A into `published`.
template <uint ROWS, uint LANES, bool ONE = false, bool MATRIX = false, bool TGEM_LUT = false,
    uint SG_COUNT = GATHERED_SUMMED_SIMDGROUPS, uint ONE_MAX_PKTS = 64u, typename Published>
inline void output_project_gathered(device const uchar *expert_product, device const uchar *shared_product,
    device const Worklist *worklist, device const ulong *expert_down, device const ulong *tier_down,
    device const uchar *shared_down, device const float *down_scale, device const float *shared_down_scale,
    uint m_rows, uint tile, uint u, uint group_first,
    uint tid, uint sg, uint lane, threadgroup GatheredSummedShared<LANES, ONE, MATRIX, TGEM_LUT, ONE_MAX_PKTS> &tg,
    threadgroup uchar *shared, Published published, constant ulong *seismic_words) {
    constexpr uint K = uint(SEISMIC_DIM_K);
    constexpr uint SLOTS = K + 1u;
    constexpr uint H = uint(SEISMIC_DIM_H);
    constexpr uint TILE = output_tile<ROWS, LANES>();
    constexpr uint MATRIX_R = (TILE == 16u || (TILE == 8u && SG_COUNT == 2u)) ? 2u : 1u;
    const uint sg_first = group_first + sg * (MATRIX ? (8u * MATRIX_R) : TILE);
    if constexpr (ONE) {
        constexpr int RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
        device const WorkEntry &entry = worklist->entries[u];
        if constexpr (SEISMIC_DIM_DS != 0) {
            const auto scale = projection::scale_ref<(SEISMIC_DIM_DR > 1)>(down_scale, SEISMIC_DIM_DS,
                SEISMIC_DOWN_SCALE_STRIDE_0, ulong(entry.expert), SEISMIC_DOWN_SCALE_STRIDE_1);
            project_gathered_expert<packets::W0, ROWS, LANES, SLOTS, uint(SEISMIC_DIM_F), H, RECIPE, true, false,
                ROUTED_OUTPUT_EXPERT_RHT, TGEM_LUT, SG_COUNT, ONE_MAX_PKTS>(expert_product, ROUTED_OUTPUT_EXPERT_S0,
                ROUTED_OUTPUT_EXPERT_S1, ROUTED_OUTPUT_EXPERT_S2, entry, expert_down, tier_down,
                KERNEL_W0_LAYOUT(SEISMIC_DIM_F), sg_first, tile, tid, sg, lane, tg, shared, published, scale);
        } else {
            project_gathered_expert<packets::W0, ROWS, LANES, SLOTS, uint(SEISMIC_DIM_F), H, RECIPE, true, false,
                ROUTED_OUTPUT_EXPERT_RHT, TGEM_LUT, SG_COUNT, ONE_MAX_PKTS>(expert_product, ROUTED_OUTPUT_EXPERT_S0,
                ROUTED_OUTPUT_EXPERT_S1, ROUTED_OUTPUT_EXPERT_S2, entry, expert_down, tier_down,
                KERNEL_W0_LAYOUT(SEISMIC_DIM_F), sg_first, tile, tid, sg, lane, tg, shared, published);
        }
        return;
    } else {
        const uint group_count = MATRIX ? worklist->matrix_count : worklist->multi_count;
        if (u < group_count) {
            constexpr int RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
            constexpr bool ALL_MULTI_MATRIX = output_all_multi_matrix<ROWS, LANES>();
            const uint entry_idx = worklist_group_slot<MATRIX, ALL_MULTI_MATRIX>(worklist->capacity, u);
            device const WorkEntry &entry = worklist->entries[entry_idx];
            if constexpr (SEISMIC_DIM_DS != 0) {
                const auto scale = projection::scale_ref<(SEISMIC_DIM_DR > 1)>(down_scale, SEISMIC_DIM_DS,
                    SEISMIC_DOWN_SCALE_STRIDE_0, ulong(entry.expert), SEISMIC_DOWN_SCALE_STRIDE_1);
                project_gathered_expert<packets::W0, ROWS, LANES, SLOTS, uint(SEISMIC_DIM_F), H, RECIPE, false, MATRIX,
                    ROUTED_OUTPUT_EXPERT_RHT, TGEM_LUT, SG_COUNT, ONE_MAX_PKTS>(expert_product, ROUTED_OUTPUT_EXPERT_S0,
                    ROUTED_OUTPUT_EXPERT_S1, ROUTED_OUTPUT_EXPERT_S2, entry, expert_down, tier_down,
                    KERNEL_W0_LAYOUT(SEISMIC_DIM_F), sg_first, tile, tid, sg, lane, tg, shared, published, scale);
            } else {
                project_gathered_expert<packets::W0, ROWS, LANES, SLOTS, uint(SEISMIC_DIM_F), H, RECIPE, false, MATRIX,
                    ROUTED_OUTPUT_EXPERT_RHT, TGEM_LUT, SG_COUNT, ONE_MAX_PKTS>(expert_product, ROUTED_OUTPUT_EXPERT_S0,
                    ROUTED_OUTPUT_EXPERT_S1, ROUTED_OUTPUT_EXPERT_S2, entry, expert_down, tier_down,
                    KERNEL_W0_LAYOUT(SEISMIC_DIM_F), sg_first, tile, tid, sg, lane, tg, shared, published);
            }
            return;
        }
        if (u == group_count && m_rows > 0) {
            if (tid < m_rows)
                tg.products[tid] = tid * SLOTS + K;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const auto down = weights<packets::W1>(shared_down, KERNEL_W1_LAYOUT(SEISMIC_DIM_S), 0, SEISMIC_DIM_S);
            constexpr int RECIPE = projection::OperandRecipe<packets::W1_OPERAND_RECIPE>::RECIPE;
            if constexpr (MATRIX) {
                const auto in = projection::with_rht<ROUTED_OUTPUT_SHARED_RHT>(
                    activation(shared_product, ROUTED_OUTPUT_SHARED_S0,
                        ROUTED_OUTPUT_SHARED_S1, uint(SEISMIC_DIM_S)));
                const auto x = projection::operands<RECIPE>::rows(in, m_rows,
                    uint(SEISMIC_DIM_S), tg.globals, SG_COUNT, sg, lane);
                if constexpr (SEISMIC_DIM_SDS != 0) {
                    const auto scale = projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(
                        shared_down_scale, SEISMIC_DIM_SDS, SEISMIC_SHARED_DOWN_SCALE_STRIDE_0);
                    const PublishedOut<H, Published, projection::ScaleRef<(SEISMIC_DIM_SDS > 1)>> out{
                        published, tg.products, scale};
                    projection::gemv_batch_runtime<packets::W1, MATRIX_R>(x, out, down, m_rows, H, uint(SEISMIC_DIM_S),
                        tile, shared, SG_COUNT, sg, lane);
                } else {
                    const PublishedOut<H, Published> out{published, tg.products, projection::Unscaled{}};
                    projection::gemv_batch_runtime<packets::W1, MATRIX_R>(x, out, down, m_rows, H, uint(SEISMIC_DIM_S),
                        tile, shared, SG_COUNT, sg, lane);
                }
            } else {
                constexpr uint CHUNK = gathered_summed_chunk<ROWS, LANES>();
                for (uint base = 0u; base < m_rows; base += CHUNK) {
                    const uint chunk = min(CHUNK, m_rows - base);
                    if (base > 0u)
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    const auto in = projection::with_rht<ROUTED_OUTPUT_SHARED_RHT>(activation(
                        shared_product + ulong(base) * ROUTED_OUTPUT_SHARED_S0 * Act::bytes,
                        ROUTED_OUTPUT_SHARED_S0, ROUTED_OUTPUT_SHARED_S1, uint(SEISMIC_DIM_S)));
                    if constexpr (SEISMIC_DIM_SDS != 0) {
                        const auto scale = projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(
                            shared_down_scale, SEISMIC_DIM_SDS, SEISMIC_SHARED_DOWN_SCALE_STRIDE_0);
                        project_channels_published_chunk<packets::W1, ROWS, LANES, uint(SEISMIC_DIM_S), H, RECIPE, TGEM_LUT>(
                            in, down, chunk, tg.products + base, sg_first, H, uint(SEISMIC_DIM_S), tg.staged, tg.globals,
                            tg.tgem_lut, published, tid, lane, scale);
                    } else {
                        project_channels_published_chunk<packets::W1, ROWS, LANES, uint(SEISMIC_DIM_S), H, RECIPE, TGEM_LUT>(
                            in, down, chunk, tg.products + base, sg_first, H, uint(SEISMIC_DIM_S), tg.staged, tg.globals,
                            tg.tgem_lut, published, tid, lane, projection::Unscaled{});
                    }
                }
            }
        }
    }
}

} // namespace routed
