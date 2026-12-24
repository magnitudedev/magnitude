// Decode output (M <= VERIFY_ROWS): the fused projections (`lib/routed/output.h`)
// and their join (`lib/routed/output_sum.h`), without a CPU site. Gathered
// (GATHERED), each slot's projection is published in A (`published`) and the
// last threadgroup of a channel tile to arrive (`arrivals`) joins the tile's
// channels of every row.

#define KERNEL_A SEISMIC_ELEMENT_A
#if defined(SEISMIC_FORMING_ROUTED_OUTPUT_RESIDENT) || defined(SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_ONE_RESIDENT) \
    || defined(SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_RESIDENT)                                                     \
    || defined(SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_MATRIX_RESIDENT)
// A resident layer's: nothing lands in its records while it runs, so plain
// loads read them.
#define PACKETS_CONFIG_PLAIN_RECORDS
#endif
#define ROUTED_SOURCE_ROWS SEISMIC_DIM_XS
#include "lib/routed/output.h"
#include "lib/routed/output_sum.h"
#include "lib/core/arrive.h"

// The ports, the expert stack's: its records' address table.
#define ROUTED_OUTPUT_PORTS                                                        \
    device const float *residual [[buffer(SEISMIC_BUFFER_RESIDUAL)]],             \
    device const float *inject [[buffer(SEISMIC_BUFFER_INJECT)]],                 \
    device const uchar *expert_product [[buffer(SEISMIC_BUFFER_EXPERT_PRODUCT)]], \
    device const uchar *shared_product [[buffer(SEISMIC_BUFFER_SHARED_PRODUCT)]], \
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],                   \
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],                 \
    device const float *scores [[buffer(SEISMIC_BUFFER_SCORES)]],                 \
    device const float *coefficient [[buffer(SEISMIC_BUFFER_COEFFICIENT)]],       \
    device const ulong *expert_down [[buffer(SEISMIC_BUFFER_EXPERT_DOWN)]],       \
    device const ulong *tier_down [[buffer(SEISMIC_BUFFER_TIER_DOWN)]],           \
    device const uchar *shared_down [[buffer(SEISMIC_BUFFER_SHARED_DOWN)]],       \
    device const float *down_scale [[buffer(SEISMIC_BUFFER_DOWN_SCALE)]],         \
    device const float *shared_down_scale [[buffer(SEISMIC_BUFFER_SHARED_DOWN_SCALE)]], \
    SEISMIC_RESULT_0_PARAM(value_cells),                                          \
    ROUTED_OUTPUT_RHT_PARAMS                                                       \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],               \
    uint2 group [[threadgroup_position_in_grid]],                                 \
    uint tid [[thread_index_in_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                   \
    uint lane [[thread_index_in_simdgroup]]

// The body (`routed::output_project`).
#define ROUTED_OUTPUT_BODY                                                                                       \
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();                                                    \
    constexpr uint REGION = routed::output_region<ROWS, LANES>();                                                \
    constexpr bool USE_TGEM_LUT = (packets::trellis_planes<packets::W0>::value >= 2u)                            \
        || (packets::trellis_planes<packets::W1>::value >= 2u);                                                  \
    threadgroup float projected[uint(SEISMIC_DIM_K) + 1][REGION];                                                \
    threadgroup uint tgem_lut[USE_TGEM_LUT ? 1024u : 1u];                                                        \
    if constexpr (USE_TGEM_LUT) {                                                                                \
        if constexpr (packets::trellis_planes<packets::W0>::value >= 2u)                                         \
            packets::trellis_stage_lut<packets::W0>(tgem_lut, tid, (uint(SEISMIC_DIM_K) + 1u) * 32u);            \
        else                                                                                                     \
            packets::trellis_stage_lut<packets::W1>(tgem_lut, tid, (uint(SEISMIC_DIM_K) + 1u) * 32u);            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                         \
    }                                                                                                            \
    const ulong m = group.y;                                                                                     \
    const uint first = group.x * TILE;                                                                           \
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> value(value_cells);                                         \
    if constexpr (USE_TGEM_LUT)                                                                                  \
        routed::output_project_tgem<ROWS, LANES>(ROUTED_OUTPUT_EXPERT_PTR, ROUTED_OUTPUT_SHARED_PTR, routes,     \
            sources, expert_down, tier_down, shared_down, down_scale, shared_down_scale, m, first, sg, lane,     \
            projected[sg], tgem_lut, seismic_words);                                                             \
    else                                                                                                         \
        routed::output_project<ROWS, LANES>(ROUTED_OUTPUT_EXPERT_PTR, ROUTED_OUTPUT_SHARED_PTR, routes, sources, \
            expert_down, tier_down, shared_down, down_scale, shared_down_scale, m, first, sg, lane,              \
            projected[sg], seismic_words);                                                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
    const uint c = tid * 4u;                                                                                     \
    const uint n = first + c;                                                                                    \
    if (c >= TILE || n >= uint(SEISMIC_DIM_H))                                                                   \
        return;                                                                                                  \
    if (c + 4u <= TILE && n + 4u <= uint(SEISMIC_DIM_H)) {                                                       \
        routed::output_publish4(residual, inject, scores, coefficient, value, m, n,                              \
            routed::TileProjections{&projected[0][0], REGION, c}, routed::Answer4{false, float4(0.0f)},          \
            seismic_words);                                                                                      \
    } else {                                                                                                     \
        const uint end = metal::min(TILE, uint(SEISMIC_DIM_H) - first);                                          \
        for (uint i = c; i < end; ++i)                                                                           \
            routed::output_publish(residual, inject, scores, coefficient, value, m, first + i,                   \
                routed::TileProjections{&projected[0][0], REGION, i}, routed::Answer{false, 0.0f},               \
                seismic_words);                                                                                  \
    }

// The gathered ports: the side-by-side form's, the compact worklist, the
// published projections and the channel tiles' arrival counters.
#define ROUTED_OUTPUT_GATHERED_PORTS                                                   \
    ROUTED_OUTPUT_PORTS,                                                               \
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]], \
    routed::PublishedSlots published [[buffer(SEISMIC_BUFFER_SCRATCH_PUBLISHED)]],    \
    arrive::coherent_device<atomic_uint> arrivals [[buffer(SEISMIC_BUFFER_SCRATCH_ARRIVALS)]]

// The gathered body (`routed::output_project_gathered`): threadgroup (x, u)'s
// `GATHERED_SUMMED_SIMDGROUPS` (4) simdgroups cooperatively stage the expert's
// rows and split the tile's `4 * TILE` channels for unique expert `u` (or the
// shared expert at `u == worklist->count`); the last of the tile's
// `worklist->count + 1` threadgroups to arrive joins the tile's channels of
// every row, four contiguous channels per thread with a scalar tail.
#define ROUTED_OUTPUT_GATHERED_BODY(ONE, MATRIX, SHARED)                                                         \
    constexpr uint TILE = routed::output_tile<ROWS, LANES>();                                                    \
    constexpr uint SLOTS = uint(SEISMIC_DIM_K) + 1;                                                              \
    constexpr uint SG_COUNT = MATRIX ? routed::output_matrix_sg<ROWS, LANES>() : routed::GATHERED_SUMMED_SIMDGROUPS; \
    constexpr uint GROUP_TILE = routed::GATHERED_SUMMED_SIMDGROUPS * TILE;                                       \
    constexpr uint H = uint(SEISMIC_DIM_H);                                                                      \
    constexpr uint ONE_PKTS = ((uint(SEISMIC_DIM_F) + 31u) / 32u) < 64u                                          \
        ? (((uint(SEISMIC_DIM_F) + 31u) / 32u) < LANES ? LANES : ((uint(SEISMIC_DIM_F) + 31u) / 32u)) : 64u;     \
    constexpr bool USE_TGEM_LUT = !MATRIX && ((packets::trellis_planes<packets::W0>::value >= 2u)                \
        || (packets::trellis_planes<packets::W1>::value >= 2u));                                                 \
    threadgroup routed::GatheredSummedShared<LANES, ONE, MATRIX, USE_TGEM_LUT, ONE_PKTS> tg;                     \
    threadgroup uint last;                                                                                       \
    const uint first = group.x * GROUP_TILE;                                                                     \
    const element::Out<ELEMENT_OF(SEISMIC_RESULT_0)> value(value_cells);                                         \
    routed::output_project_gathered<ROWS, LANES, ONE, MATRIX, USE_TGEM_LUT, SG_COUNT, ONE_PKTS>(                 \
        ROUTED_OUTPUT_EXPERT_PTR,                                                                                \
        ROUTED_OUTPUT_SHARED_PTR,                                                                                \
        worklist, expert_down, tier_down, shared_down, down_scale, shared_down_scale, uint(SEISMIC_DIM_M), group.x, group.y, first, \
        tid, sg, lane, tg, SHARED, published, seismic_words);                                                    \
    if (!arrive::last(arrivals + group.x, worklist->count + 1u, &last, tid))                                     \
        return;                                                                                                  \
    const uint rows = uint(SEISMIC_DIM_M);                                                                       \
    if ((GROUP_TILE & 3u) == 0u && GROUP_TILE != 0u && first + GROUP_TILE <= H) {                                \
        constexpr uint QUADS = (GROUP_TILE >= 4u && (GROUP_TILE & 3u) == 0u) ? (GROUP_TILE >> 2u) : 1u;          \
        for (uint item = tid; item < rows * QUADS; item += 32u * SG_COUNT) {                                     \
            const ulong m = item / QUADS;                                                                        \
            const uint n = first + (item % QUADS) * 4u;                                                          \
            routed::output_publish4(residual, inject, scores, coefficient, value, m, n,                          \
                routed::ArrivedProjections<SLOTS, H>{published, m, n}, routed::Answer4{false, float4(0.0f)},     \
                seismic_words);                                                                                  \
        }                                                                                                        \
    } else if (first < H) {                                                                                      \
        const uint span = metal::min(GROUP_TILE, H - first);                                                     \
        const uint quads = span >> 2u;                                                                           \
        if (quads != 0u) {                                                                                       \
            for (uint item = tid; item < rows * quads; item += 32u * SG_COUNT) {                                 \
                const ulong m = item / quads;                                                                    \
                const uint n = first + (item - uint(m) * quads) * 4u;                                            \
                routed::output_publish4(residual, inject, scores, coefficient, value, m, n,                      \
                    routed::ArrivedProjections<SLOTS, H>{published, m, n},                                       \
                    routed::Answer4{false, float4(0.0f)}, seismic_words);                                        \
            }                                                                                                    \
        }                                                                                                        \
        const uint tail = span & 3u;                                                                             \
        if (tail != 0u) {                                                                                        \
            const uint tail_base = first + (quads << 2u);                                                        \
            for (uint item = tid; item < rows * tail; item += 32u * SG_COUNT) {                                  \
                const ulong m = item / tail;                                                                     \
                const uint n = tail_base + (item - uint(m) * tail);                                              \
                routed::output_publish(residual, inject, scores, coefficient, value, m, n,                       \
                    routed::ArrivedProjections<SLOTS, H>{published, m, n}, routed::Answer{false, 0.0f},          \
                    seismic_words);                                                                              \
            }                                                                                                    \
        }                                                                                                        \
    }

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_RHT_STAGE
kernel void routed_output_rht_stage(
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

#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_SUMMED
template <uint ROWS, uint LANES>
kernel void routed_output_summed(ROUTED_OUTPUT_PORTS) {
    ROUTED_OUTPUT_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_output_resident(ROUTED_OUTPUT_PORTS) {
    ROUTED_OUTPUT_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHER
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_gather(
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
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_ONE
template <uint ROWS, uint LANES>
kernel void routed_output_gathered_one(ROUTED_OUTPUT_GATHERED_PORTS) {
    ROUTED_OUTPUT_GATHERED_BODY(true, false, nullptr)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_ONE_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_output_gathered_one_resident(ROUTED_OUTPUT_GATHERED_PORTS) {
    ROUTED_OUTPUT_GATHERED_BODY(true, false, nullptr)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_gathered(ROUTED_OUTPUT_GATHERED_PORTS) {
    ROUTED_OUTPUT_GATHERED_BODY(false, false, nullptr)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_gathered_resident(ROUTED_OUTPUT_GATHERED_PORTS) {
    ROUTED_OUTPUT_GATHERED_BODY(false, false, nullptr)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_MATRIX
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_gathered_matrix(ROUTED_OUTPUT_GATHERED_PORTS,
    threadgroup uchar *shared [[threadgroup(0)]]) {
    ROUTED_OUTPUT_GATHERED_BODY(false, true, shared)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_OUTPUT_GATHERED_MATRIX_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_output_gathered_matrix_resident(ROUTED_OUTPUT_GATHERED_PORTS,
    threadgroup uchar *shared [[threadgroup(0)]]) {
    ROUTED_OUTPUT_GATHERED_BODY(false, true, shared)
}
#endif
