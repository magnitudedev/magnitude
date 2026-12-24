// `routed_up_part` (routed.seismic): `routed_up`'s streamed launches in passes over one
// `product`, supporting `late = 0` (all), `late = 1` (left-absent and now sourced),
// `late = 2` (bank-resident hits), and `late = 3` (all sourced), sharing `lib/routed/up.h`.

#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_EXPERT_UP
#include "lib/streaming/control.h"
#define ROUTED_SOURCE_ROWS SEISMIC_CONST_SOURCE_ROWS
#define ROUTED_UP_PRODUCT_STRIDE_0 SEISMIC_PRODUCT_STRIDE_0
#define ROUTED_UP_PRODUCT_STRIDE_1 SEISMIC_PRODUCT_STRIDE_1
#define ROUTED_UP_PRODUCT_STRIDE_2 SEISMIC_PRODUCT_STRIDE_2
#define ROUTED_UP_ACTIVE(c, source)                                                                                    \
    (int(SEISMIC_PARAM_LATE) == 0                                                                                      \
        || (int(SEISMIC_PARAM_LATE) == 2 && (source).code >= 0)                                                        \
        || (int(SEISMIC_PARAM_LATE) == 3 && !(source).none())                                                          \
        || (int(SEISMIC_PARAM_LATE) == 1 && !(source).none()                                                           \
            && streaming_left_absent(step, SEISMIC_STEP_STRIDE_0, routing, SEISMIC_ROUTING_STRIDE_0,                   \
                SEISMIC_ROUTING_STRIDE_1, uint(SEISMIC_DIM_FLIGHT), uint(SEISMIC_DIM_P), (c))))
#include "lib/routed/up.h"

#define ROUTED_UP_PART_PORTS                                                \
    device const uchar *normalized [[buffer(SEISMIC_BUFFER_NORMALIZED)]],   \
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],             \
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],           \
    device const ulong *expert_up [[buffer(SEISMIC_BUFFER_EXPERT_UP)]],     \
    device const ulong *tier_up [[buffer(SEISMIC_BUFFER_TIER_UP)]],         \
    device const float *up_scale [[buffer(SEISMIC_BUFFER_UP_SCALE)]],       \
    SYSTEM const int *routing [[buffer(SEISMIC_BUFFER_ROUTING)]],           \
    device const int *step [[buffer(SEISMIC_BUFFER_STEP)]],                 \
    SEISMIC_OUT_PRODUCT_PARAM(product_cells),                               \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],         \
    threadgroup uchar *shared [[threadgroup(0)]],                           \
    uint2 group [[threadgroup_position_in_grid]],                           \
    uint simdgroups [[simdgroups_per_threadgroup]],                         \
    uint sg [[simdgroup_index_in_threadgroup]],                             \
    uint lane [[thread_index_in_simdgroup]]

#ifdef SEISMIC_FORMING_ROUTED_UP_PART_CHOICE
template <uint ROWS, uint LANES>
kernel void routed_up_part_choice(ROUTED_UP_PART_PORTS) {
    ROUTED_UP_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHER
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_part_gather(
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],
    SYSTEM const int *routing [[buffer(SEISMIC_BUFFER_ROUTING)]],
    device const int *step [[buffer(SEISMIC_BUFFER_STEP)]],
    device routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]],
    device int *gather_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_GRID)]],
    device int *gather_one_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_ONE_GRID)]],
    device int *gather_matrix_grid [[buffer(SEISMIC_BUFFER_SCRATCH_GATHER_MATRIX_GRID)]],
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ROUTED_UP_GATHER_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHERED_ONE
template <uint ROWS, uint LANES>
kernel void routed_up_part_gathered_one(
    ROUTED_UP_PART_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_ONE_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHERED
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_part_gathered(
    ROUTED_UP_PART_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(false)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHERED_MATRIX
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_part_gathered_matrix(
    ROUTED_UP_PART_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(true)
}
#endif
