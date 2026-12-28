// Decode expansion of up-only experts (M <= VERIFY_ROWS): threadgroup row y = choice
// (m, k), a K1 GEMV over the feature tile `x` of expert routes[m, k]'s up rows
// (its record, `routed::decode_source`; a resident layer's, its expert's
// record) with the activated epilogue A(act(A(up))). Every row of a choice with
// no record is zero.

#define KERNEL_A SEISMIC_ELEMENT_A
#if defined(SEISMIC_FORMING_ROUTED_UP_RESIDENT) || defined(SEISMIC_FORMING_ROUTED_UP_GATHERED_ONE_RESIDENT) \
    || defined(SEISMIC_FORMING_ROUTED_UP_GATHERED_RESIDENT)                                                 \
    || defined(SEISMIC_FORMING_ROUTED_UP_GATHERED_MATRIX_RESIDENT)
// A resident layer's: nothing lands in its records while it runs, so plain
// loads read them.
#define PACKETS_CONFIG_PLAIN_RECORDS
#endif
#define KERNEL_W0 SEISMIC_EXPERT_UP
#define ROUTED_SOURCE_ROWS SEISMIC_DIM_XS
#define ROUTED_UP_PRODUCT_STRIDE_0 SEISMIC_RESULT_0_STRIDE_0
#define ROUTED_UP_PRODUCT_STRIDE_1 SEISMIC_RESULT_0_STRIDE_1
#define ROUTED_UP_PRODUCT_STRIDE_2 SEISMIC_RESULT_0_STRIDE_2
#define ROUTED_UP_ACTIVE(c, source) true
#include "lib/routed/up.h"

// The ports, the expert stack's: its records' address table.
#define ROUTED_UP_PORTS                                                      \
    device const uchar *normalized [[buffer(SEISMIC_BUFFER_NORMALIZED)]],    \
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],              \
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],            \
    device const ulong *expert_up [[buffer(SEISMIC_BUFFER_EXPERT_UP)]],      \
    device const ulong *tier_up [[buffer(SEISMIC_BUFFER_TIER_UP)]],          \
    device const float *up_scale [[buffer(SEISMIC_BUFFER_UP_SCALE)]],        \
    SEISMIC_RESULT_0_PARAM(product_cells),                                   \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],          \
    threadgroup uchar *shared [[threadgroup(0)]],                            \
    uint2 group [[threadgroup_position_in_grid]],                            \
    uint simdgroups [[simdgroups_per_threadgroup]],                          \
    uint sg [[simdgroup_index_in_threadgroup]],                              \
    uint lane [[thread_index_in_simdgroup]]

#ifdef SEISMIC_FORMING_ROUTED_UP_CHOICE
template <uint ROWS, uint LANES>
kernel void routed_up_choice(ROUTED_UP_PORTS) {
    ROUTED_UP_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_up_resident(ROUTED_UP_PORTS) {
    ROUTED_UP_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHER
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gather(
    device const int *routes [[buffer(SEISMIC_BUFFER_ROUTES)]],
    device const int *sources [[buffer(SEISMIC_BUFFER_SOURCES)]],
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
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_ONE
template <uint ROWS, uint LANES>
kernel void routed_up_gathered_one(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_ONE_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_ONE_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES>
kernel void routed_up_gathered_one_resident(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_ONE_BODY
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gathered(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(false)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gathered_resident(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(false)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_MATRIX
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gathered_matrix(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(true)
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED_MATRIX_RESIDENT
// A resident layer's (XS 0), its records read with plain loads.
template <uint ROWS, uint LANES, uint MATRIX>
kernel void routed_up_gathered_matrix_resident(
    ROUTED_UP_PORTS,
    device const routed::Worklist *worklist [[buffer(SEISMIC_BUFFER_SCRATCH_WORKLIST)]]) {
    ROUTED_UP_GATHERED_BODY(true)
}
#endif
