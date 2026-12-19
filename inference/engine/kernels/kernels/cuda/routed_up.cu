// Decode expansion of up-only experts (M <= VERIFY_ROWS); the CUDA form of
// `metal/routed_up.metal`, with the activated epilogue A(act(A(up))).
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_EXPERT_UP
#define ROUTED_UP_SOURCE_ROWS SEISMIC_DIM_XS
#define ROUTED_UP_PRODUCT_OUT SEISMIC_RESULT_0_OUT
#define ROUTED_UP_PRODUCT_STRIDE_0 SEISMIC_RESULT_0_STRIDE_0
#define ROUTED_UP_PRODUCT_STRIDE_1 SEISMIC_RESULT_0_STRIDE_1
#include "lib/routed/up.cuh"

#ifdef SEISMIC_FORMING_ROUTED_UP_CHOICE
template <int TPW, int KSPLIT>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, TPW, packets::W0>())
__global__ void routed_up_choice(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_CHOICE_BODY
    seismic_dependents_launch();
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_STAGE
// Each normalized row as quantized operands, once for every expert.
__global__ void routed_up_stage(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    if (static_cast<projection::u64>(gridDim.x) <= static_cast<projection::u64>(SEISMIC_DEVICE_UNITS))
        seismic_dependents_launch();
    ROUTED_UP_STAGE_BODY
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, GATHER_TPW, packets::W0>())
__global__ void routed_up_gathered(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_GATHERED_BODY(1)
    seismic_dependents_launch();
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED8
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, GATHER_TPW, packets::W0>())
__global__ void routed_up_gathered8(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_GATHERED_BODY(1)
    seismic_dependents_launch();
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_GATHERED16
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<routed::DECODE_BATCHES, GATHER_TPW, packets::W0>())
__global__ void routed_up_gathered16(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_GATHERED_BODY(routed::DECODE_BATCHES)
    seismic_dependents_launch();
}
#endif
