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
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],                 \
    uint2 group [[threadgroup_position_in_grid]],                                   \
    uint tid [[thread_index_in_threadgroup]],                                       \
    uint sg [[simdgroup_index_in_threadgroup]],                                     \
    uint lane [[thread_index_in_simdgroup]]

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_SUMMED
template <uint ROWS, uint LANES>
kernel void routed_output_project_summed(ROUTED_OUTPUT_PROJECT_PORTS) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr bool HAS_TRELLIS =
        (packets::trellis_grid<packets::W0>::value != 0u) || (packets::trellis_grid<packets::W1>::value != 0u);
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> published(published_cells);
    threadgroup float projected[uint(SEISMIC_DIM_K) + 1][routed::output_region<ROWS, LANES>()];
    threadgroup uint trellis_lut[HAS_TRELLIS ? packets::TRELLIS_LUT_WORDS : 1u];
    if constexpr (HAS_TRELLIS) {
        packets::stage_trellis_lut<packets::W0, packets::W1>(trellis_lut, tid, (uint(SEISMIC_DIM_K) + 1u) * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong m = group.y;
    const uint first = group.x * TILE;
    routed::output_project<ROWS, LANES>(expert_product, shared_product, routes, sources, expert_down, tier_down,
        shared_down, down_scale, shared_down_scale, m, first, sg, lane, projected[sg], seismic_words, trellis_lut);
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
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],
    device routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]],
    device int *gather_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_GRID)]],
    device int *gather_one_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_ONE_GRID)]],
    device int *gather_matrix_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_MATRIX_GRID)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int cache[routed::WORKLIST_CACHE_WORDS];
    constexpr uint GROUP_TILE = routed::GATHERED_SUMMED_SIMDGROUPS * routed::output_tile<ROWS, LANES>();
    const uint x_groups = (uint(SEISMIC_DIM_H) + GROUP_TILE - 1u) / GROUP_TILE;
    routed::build_worklist(routes, SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1, sources, ROUTED_SOURCE_ROWS,
        SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K), x_groups,
        MATRIX != 0u, 1u, worklist, gather_grid, gather_one_grid, gather_matrix_grid, cache, lane);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_GATHERED_ONE
template <uint ROWS, uint LANES>
kernel void routed_output_project_gathered_one(
    ROUTED_OUTPUT_PROJECT_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr uint SLOTS = uint(SEISMIC_DIM_K) + 1;
    constexpr bool HAS_TRELLIS =
        (packets::trellis_grid<packets::W0>::value != 0u) || (packets::trellis_grid<packets::W1>::value != 0u);
    threadgroup routed::GatheredSummedShared<LANES, true, false, HAS_TRELLIS> tg;
    const uint first = group.x * (routed::GATHERED_SUMMED_SIMDGROUPS * TILE);
    const routed::OutPublishedSlots<SLOTS> published{
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(published_cells),
        SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_RESULT_0_STRIDE_2};
    routed::output_project_gathered<ROWS, LANES, true, false, HAS_TRELLIS>(expert_product, shared_product, worklist,
        expert_down, tier_down, shared_down, down_scale, shared_down_scale, uint(SEISMIC_DIM_M), group.x, group.y, first, tid, sg, lane,
        tg, nullptr, published, seismic_words);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_PROJECT_GATHERED
template <uint ROWS, uint LANES>
kernel void routed_output_project_gathered(
    ROUTED_OUTPUT_PROJECT_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();
    constexpr uint SLOTS = uint(SEISMIC_DIM_K) + 1;
    constexpr bool HAS_TRELLIS =
        (packets::trellis_grid<packets::W0>::value != 0u) || (packets::trellis_grid<packets::W1>::value != 0u);
    threadgroup routed::GatheredSummedShared<LANES, false, false, HAS_TRELLIS> tg;
    const uint first = group.x * (routed::GATHERED_SUMMED_SIMDGROUPS * TILE);
    const routed::OutPublishedSlots<SLOTS> published{
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(published_cells),
        SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_RESULT_0_STRIDE_2};
    routed::output_project_gathered<ROWS, LANES, false, false, HAS_TRELLIS>(expert_product, shared_product, worklist,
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
    threadgroup routed::GatheredSummedShared<LANES, false, true> tg;
    const uint first = group.x * (routed::GATHERED_SUMMED_SIMDGROUPS * TILE);
    const routed::OutPublishedSlots<SLOTS> published{
        element::Out<ELEMENT_OF(SEISMIC_RESULT_0)>(published_cells),
        SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, SEISMIC_RESULT_0_STRIDE_2};
    routed::output_project_gathered<ROWS, LANES, false, true>(expert_product, shared_product, worklist,
        expert_down, tier_down, shared_down, down_scale, shared_down_scale, uint(SEISMIC_DIM_M), group.x, group.y, first, tid, sg, lane,
        tg, shared, published, seismic_words);
}
#endif
