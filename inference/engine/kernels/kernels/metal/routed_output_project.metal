// The device's share of a streamed layer of Qwen's fused decode output
// (`routed_output_project` in routed.seismic): `routed_output`'s side-by-side
// and gathered projections (`lib/routed/output.h`), published in A into
// result 0 for `routed_output_sited`.

#define KERNEL_A SEISMIC_ELEMENT_A
#define ROUTED_SOURCE_ROWS SEISMIC_CONST_SOURCE_ROWS
#include "lib/routed/output.h"

#define ROUTED_OUTPUT_PROJECT_PORTS                                                 \
    device const uchar *expert_product [[buffer(SEISMIC_BUFFER_EXPERT_PRODUCT)]],   \
    device const uchar *shared_product [[buffer(SEISMIC_BUFFER_SHARED_PRODUCT)]],   \
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],                     \
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],                   \
    device const ulong *expert_down [[buffer(SEISMIC_BUFFER_EXPERT_DOWN)]],         \
    device const ulong *tier_down [[buffer(SEISMIC_BUFFER_TIER_DOWN)]],             \
    device const uchar *shared_down [[buffer(SEISMIC_BUFFER_SHARED_DOWN)]],         \
    device const float *down_scale [[buffer(SEISMIC_BUFFER_DOWN_SCALE)]],           \
    device const float *shared_down_scale [[buffer(SEISMIC_BUFFER_SHARED_DOWN_SCALE)]], \
    SEISMIC_RESULT_0_PARAM(published_cells),                                        \
    ROUTED_OUTPUT_RHT_PARAMS                                                        \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],                 \
    uint2 group [[threadgroup_position_in_grid]],                                   \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint sg [[simdgroup_index_in_threadgroup]],                                     \
    uint lane [[thread_index_in_simdgroup]]

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_RHT_STAGE
kernel void routed_output_project_rht_stage(
    device const uchar *expert_product [[buffer(SEISMIC_BUFFER_EXPERT_PRODUCT)]],
    device const uchar *shared_product [[buffer(SEISMIC_BUFFER_SHARED_PRODUCT)]],
    ROUTED_OUTPUT_RHT_MUT_PARAMS
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint warp = group * 8u + sg;
    ROUTED_OUTPUT_RHT_STAGE_WARP(warp);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_SUMMED
template <uint ROWS, uint LANES>
kernel void routed_output_project_summed(ROUTED_OUTPUT_PROJECT_PORTS) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr bool USE_TGEM_LUT = (packets::trellis_planes<packets::W0>::value >= 2u)
        || (packets::trellis_planes<packets::W1>::value >= 2u);
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> published(published_cells);
    threadgroup float projected[uint(SEISMIC_DIM_K) + 1][routed::output_region<ROWS, LANES>()];
    threadgroup uint tgem_lut[USE_TGEM_LUT ? 1024u : 1u];
    if constexpr (USE_TGEM_LUT) {
        if constexpr (packets::trellis_planes<packets::W0>::value >= 2u)
            packets::trellis_stage_lut<packets::W0>(tgem_lut, tid, (uint(SEISMIC_DIM_K) + 1u) * 32u);
        else
            packets::trellis_stage_lut<packets::W1>(tgem_lut, tid, (uint(SEISMIC_DIM_K) + 1u) * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong m = group.y;
    const uint first = group.x * TILE;
    if constexpr (USE_TGEM_LUT)
        routed::output_project_tgem<ROWS, LANES>(ROUTED_OUTPUT_EXPERT_PTR, ROUTED_OUTPUT_SHARED_PTR, routes, sources,
            expert_down, tier_down, shared_down, down_scale, shared_down_scale, m, first, sg, lane, projected[sg],
            tgem_lut, seismic_words);
    else
        routed::output_project<ROWS, LANES>(ROUTED_OUTPUT_EXPERT_PTR, ROUTED_OUTPUT_SHARED_PTR, routes, sources,
            expert_down, tier_down, shared_down, down_scale, shared_down_scale, m, first, sg, lane, projected[sg],
            seismic_words);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = first + tid;
    if (tid >= TILE || n >= uint(SEISMIC_DIM_H))
        return;
    for (uint k = 0; k <= uint(SEISMIC_DIM_K); ++k)
        published.put(m * SEISMIC_RESULT_0_STRIDE_0 + ulong(k) * SEISMIC_RESULT_0_STRIDE_1
            + ulong(n) * SEISMIC_RESULT_0_STRIDE_2, projected[k][tid]);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_GATHER
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_project_gather(
    device const uchar *expert_product [[buffer(SEISMIC_BUFFER_EXPERT_PRODUCT)]],
    device const uchar *shared_product [[buffer(SEISMIC_BUFFER_SHARED_PRODUCT)]],
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],
    ROUTED_OUTPUT_RHT_MUT_PARAMS
    device routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]],
    device int *gather_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_GRID)]],
    device int *gather_one_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_ONE_GRID)]],
    device int *gather_matrix_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_MATRIX_GRID)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (sg != 0u) {
        ROUTED_OUTPUT_GATHER_RHT_WORK(sg - 1u, simdgroups - 1u);
        return;
    }
    threadgroup int cache[routed::WORKLIST_CACHE_WORDS];
    constexpr uint GROUP_TILE = routed::GATHERED_SUMMED_SIMDGROUPS * routed::output_tile<ROWS, LANES>();
    const uint x_groups = (uint(SEISMIC_DIM_H) + GROUP_TILE - 1u) / GROUP_TILE;
    const uint min_matrix_rows = routed::output_all_multi_matrix<ROWS, LANES>() ? 2u : routed::GATHERED_MATRIX_MIN_ROWS;
    routed::build_worklist(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, sources, ROUTED_SOURCE_ROWS,
        SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K), x_groups,
        MATRIX != 0u, 1u, worklist, gather_grid, gather_one_grid, gather_matrix_grid, cache, lane, min_matrix_rows);
    if (simdgroups == 1u) {
        ROUTED_OUTPUT_GATHER_RHT_WORK(0u, 1u);
    }
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_GATHERED_ONE
template <uint ROWS, uint LANES>
kernel void routed_output_project_gathered_one(
    ROUTED_OUTPUT_PROJECT_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr uint SLOTS = uint(SEISMIC_DIM_K) + 1;
    constexpr uint ONE_PKTS = ((uint(SEISMIC_DIM_F) + 31u) / 32u) < 64u
        ? (((uint(SEISMIC_DIM_F) + 31u) / 32u) < LANES ? LANES : ((uint(SEISMIC_DIM_F) + 31u) / 32u)) : 64u;
    constexpr bool USE_TGEM_LUT = (packets::trellis_planes<packets::W0>::value >= 2u)
        || (packets::trellis_planes<packets::W1>::value >= 2u);
    threadgroup routed::GatheredSummedShared<LANES, true, false, USE_TGEM_LUT, ONE_PKTS> tg;
    const uint first = group.x * (routed::GATHERED_SUMMED_SIMDGROUPS * TILE);
    const routed::OutPublishedSlots<SLOTS> published{
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(published_cells),
        SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_RESULT_0_STRIDE_2};
    routed::output_project_gathered<ROWS, LANES, true, false, USE_TGEM_LUT, routed::GATHERED_SUMMED_SIMDGROUPS, ONE_PKTS>(ROUTED_OUTPUT_EXPERT_PTR, ROUTED_OUTPUT_SHARED_PTR, worklist,
        expert_down, tier_down, shared_down, down_scale, shared_down_scale, uint(SEISMIC_DIM_M), group.x, group.y, first, tid, sg, lane,
        tg, nullptr, published, seismic_words);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_GATHERED
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_project_gathered(
    ROUTED_OUTPUT_PROJECT_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr uint SLOTS = uint(SEISMIC_DIM_K) + 1;
    constexpr bool USE_TGEM_LUT = (packets::trellis_planes<packets::W0>::value >= 2u)
        || (packets::trellis_planes<packets::W1>::value >= 2u);
    threadgroup routed::GatheredSummedShared<LANES, false, false, USE_TGEM_LUT> tg;
    const uint first = group.x * (routed::GATHERED_SUMMED_SIMDGROUPS * TILE);
    const routed::OutPublishedSlots<SLOTS> published{
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(published_cells),
        SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_RESULT_0_STRIDE_2};
    routed::output_project_gathered<ROWS, LANES, false, false, USE_TGEM_LUT>(ROUTED_OUTPUT_EXPERT_PTR, ROUTED_OUTPUT_SHARED_PTR, worklist,
        expert_down, tier_down, shared_down, down_scale, shared_down_scale, uint(SEISMIC_DIM_M), group.x, group.y, first, tid, sg, lane,
        tg, nullptr, published, seismic_words);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_GATHERED_MATRIX
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_project_gathered_matrix(
    ROUTED_OUTPUT_PROJECT_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]],
    threadgroup uchar *shared [[threadgroup(0)]]) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr uint SLOTS = uint(SEISMIC_DIM_K) + 1;
    constexpr uint SG_COUNT = routed::output_matrix_sg<ROWS, LANES>();
    threadgroup routed::GatheredSummedShared<LANES, false, true> tg;
    const uint first = group.x * (routed::GATHERED_SUMMED_SIMDGROUPS * TILE);
    const routed::OutPublishedSlots<SLOTS> published{
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(published_cells),
        SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_RESULT_0_STRIDE_2};
    routed::output_project_gathered<ROWS, LANES, false, true, false, SG_COUNT>(ROUTED_OUTPUT_EXPERT_PTR,
        ROUTED_OUTPUT_SHARED_PTR, worklist,
        expert_down, tier_down, shared_down, down_scale, shared_down_scale, uint(SEISMIC_DIM_M), group.x, group.y, first, tid, sg, lane,
        tg, shared, published, seismic_words);
}
#endif
