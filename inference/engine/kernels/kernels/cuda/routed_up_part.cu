// `routed_up_part` (routed.seismic) in CUDA: `routed_up`'s forms in passes over one
// `product`, supporting `late = 0, 1, 2, 3` (and `4`), sharing `lib/routed/up.cuh`.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_EXPERT_UP
#include "lib/streaming/control.cuh"

#define ROUTED_UP_SOURCE_ROWS SEISMIC_CONST_SOURCE_ROWS
#define ROUTED_UP_PRODUCT_OUT SEISMIC_OUT_PRODUCT
#define ROUTED_UP_PRODUCT_STRIDE_0 SEISMIC_PRODUCT_STRIDE_0
#define ROUTED_UP_PRODUCT_STRIDE_1 SEISMIC_PRODUCT_STRIDE_1

__device__ __forceinline__ const int *routed_up_routing_slot(const int *step, unsigned long long step0,
                                                             const int *routing, unsigned long long routing0,
                                                             unsigned flight) {
    const unsigned long long q = streaming_step(step, step0);
    return routing + (q % (unsigned long long)flight) * routing0;
}

__device__ __forceinline__ int routed_up_routing_source_at(const int *routing_slot, unsigned long long routing1,
                                                           unsigned width, unsigned choice) {
    return __ldg(routing_slot + (unsigned long long)SEISMIC_CONST_ROUTING_SOURCE(width, choice) * routing1);
}

__device__ __forceinline__ int routed_up_routing_source(const int *step, unsigned long long step0,
                                                        const int *routing, unsigned long long routing0,
                                                        unsigned long long routing1, unsigned flight,
                                                        unsigned width, unsigned choice) {
    return routed_up_routing_source_at(routed_up_routing_slot(step, step0, routing, routing0, flight),
                                       routing1, width, choice);
}

#define ROUTED_UP_LATE_FAST_EXIT                                                                                      \
    do {                                                                                                              \
        const int late_mode = (int)SEISMIC_PARAM_LATE;                                                                \
        if (late_mode == 1) {                                                                                         \
            const int *routing_slot = routed_up_routing_slot(                                                         \
                reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP)), SEISMIC_STEP_STRIDE_0,               \
                reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTING)), SEISMIC_ROUTING_STRIDE_0,         \
                SEISMIC_DIM_FLIGHT);                                                                                  \
            if (routed_up_routing_source_at(routing_slot, SEISMIC_ROUTING_STRIDE_1, SEISMIC_DIM_P,                    \
                                            (unsigned)blockIdx.y) != -1)                                              \
                return;                                                                                               \
        } else if (late_mode == 2 || late_mode == 3) {                                                                \
            const unsigned long long fm = (unsigned long long)blockIdx.y / SEISMIC_DIM_K;                             \
            const unsigned long long fk = (unsigned long long)blockIdx.y % SEISMIC_DIM_K;                             \
            const int src_code = reinterpret_cast<const int *>(                                                       \
                SEISMIC_PTR(SEISMIC_BUFFER_SOURCES))[fm * SEISMIC_SOURCES_STRIDE_1 + fk * SEISMIC_SOURCES_STRIDE_2];  \
            if ((late_mode == 2 && src_code < 0) || (late_mode == 3 && src_code == -1))                               \
                return;                                                                                               \
        }                                                                                                             \
    } while (0)

#define ROUTED_UP_ACTIVE(c, source)                                                                                     \
    ((int)SEISMIC_PARAM_LATE == 0 ||                                                                                    \
     ((int)SEISMIC_PARAM_LATE == 2 && (source).code >= 0) ||                                                            \
     ((int)SEISMIC_PARAM_LATE == 3 && !(source).none()) ||                                                              \
     ((int)SEISMIC_PARAM_LATE == 4 && !(source).none() &&                                                               \
      routed_up_routing_source(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP)),                         \
                               SEISMIC_STEP_STRIDE_0,                                                                   \
                               reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTING)),                      \
                               SEISMIC_ROUTING_STRIDE_0, SEISMIC_ROUTING_STRIDE_1, SEISMIC_DIM_FLIGHT,                  \
                               SEISMIC_DIM_P, (c)) < 0) ||                                                              \
     ((int)SEISMIC_PARAM_LATE == 1 && !(source).none() &&                                                               \
      routed_up_routing_source(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP)),                         \
                               SEISMIC_STEP_STRIDE_0,                                                                   \
                               reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTING)),                      \
                               SEISMIC_ROUTING_STRIDE_0, SEISMIC_ROUTING_STRIDE_1, SEISMIC_DIM_FLIGHT,                  \
                               SEISMIC_DIM_P, (c)) == -1))
#include "lib/routed/up.cuh"

#ifdef SEISMIC_FORMING_ROUTED_UP_PART_CHOICE
template <int TPW, int KSPLIT>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, TPW, packets::W0>())
__global__ void routed_up_part_choice(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_LATE_FAST_EXIT;
    ROUTED_UP_CHOICE_BODY
    seismic_dependents_launch();
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_PART_STAGE
// Each normalized row as quantized operands, once for every expert.
__global__ void routed_up_part_stage(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    if (static_cast<projection::u64>(gridDim.x) <= static_cast<projection::u64>(SEISMIC_DEVICE_UNITS))
        seismic_dependents_launch();
    ROUTED_UP_STAGE_BODY
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHERED
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, GATHER_TPW, packets::W0>())
__global__ void routed_up_part_gathered(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_LATE_FAST_EXIT;
    ROUTED_UP_GATHERED_BODY(1)
    seismic_dependents_launch();
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHERED8
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, GATHER_TPW, packets::W0>())
__global__ void routed_up_part_gathered8(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_LATE_FAST_EXIT;
    ROUTED_UP_GATHERED_BODY(1)
    seismic_dependents_launch();
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_UP_PART_GATHERED16
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<routed::DECODE_BATCHES, GATHER_TPW, packets::W0>())
__global__ void routed_up_part_gathered16(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_wait();
    ROUTED_UP_LATE_FAST_EXIT;
    ROUTED_UP_GATHERED_BODY(routed::DECODE_BATCHES)
    seismic_dependents_launch();
}
#endif
