// `routed_gate_up_part` (routed.seismic) in CUDA: `routed_gate_up`'s forms in two passes over one
// `product`, so the experts a layer holds run while its host lands the absent ones. The early pass
// (`late` 0, before the tier wait) is `routed_gate_up`'s rows into `product`. The late pass (after
// the wait) computes only the choices the route left absent (its routing record's source -1) that
// the wait has since sourced, and leaves every other row as the early pass wrote it. Each choice's
// product is computed once, by the one body (`lib/routed/gate_up.cuh`), so the sum that follows
// reads the bits of one pass.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_EXPERT_GATE
#define KERNEL_W1 SEISMIC_EXPERT_UP
#if SEISMIC_STATIC_LB != 0
#define PROJECTION_GLU_LIMIT SEISMIC_STATIC_LB
#endif
#include "lib/streaming/control.cuh"

#define ROUTED_GATE_UP_SOURCE_ROWS SEISMIC_CONST_SOURCE_ROWS
#define ROUTED_GATE_UP_PRODUCT_OUT SEISMIC_OUT_PRODUCT
#define ROUTED_GATE_UP_PRODUCT_STRIDE_0 SEISMIC_PRODUCT_STRIDE_0
#define ROUTED_GATE_UP_PRODUCT_STRIDE_1 SEISMIC_PRODUCT_STRIDE_1
// `ROUTING_SOURCE` is written by the layer's route kernel earlier in the same
// CUDA stream and never modified by the host, so L1/read-only `__ldg` reads it
// coherently without serializing thousands of uncached loads across the
// Grace-Blackwell host-mapped bridge on all-hit `late == 1` passes.
__device__ __forceinline__ const int *routed_gate_up_routing_slot(const int *step, unsigned long long step0,
                                                                  const int *routing, unsigned long long routing0,
                                                                  unsigned flight) {
    const unsigned long long q = streaming_step(step, step0);
    return routing + (q % (unsigned long long)flight) * routing0;
}

__device__ __forceinline__ int routed_gate_up_routing_source_at(const int *routing_slot, unsigned long long routing1,
                                                                unsigned width, unsigned choice) {
    return __ldg(routing_slot + (unsigned long long)SEISMIC_CONST_ROUTING_SOURCE(width, choice) * routing1);
}

__device__ __forceinline__ int routed_gate_up_routing_source(const int *step, unsigned long long step0,
                                                             const int *routing, unsigned long long routing0,
                                                             unsigned long long routing1, unsigned flight,
                                                             unsigned width, unsigned choice) {
    return routed_gate_up_routing_source_at(routed_gate_up_routing_slot(step, step0, routing, routing0, flight),
                                            routing1, width, choice);
}

#define ROUTED_GATE_UP_LATE_FAST_EXIT                                                                                 \
    do {                                                                                                              \
        const int late_mode = (int)SEISMIC_PARAM_LATE;                                                                \
        if (late_mode == 1) {                                                                                         \
            const int *routing_slot = routed_gate_up_routing_slot(                                                    \
                reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP)), SEISMIC_STEP_STRIDE_0,               \
                reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTING)), SEISMIC_ROUTING_STRIDE_0,         \
                SEISMIC_DIM_FLIGHT);                                                                                  \
            if (routed_gate_up_routing_source_at(routing_slot, SEISMIC_ROUTING_STRIDE_1, SEISMIC_DIM_P,               \
                                                 (unsigned)blockIdx.y) != -1)                                         \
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

// Whether flat choice `c` runs in this pass:
// - `late == 0`: every choice (early pass before tier wait).
// - `late == 1`: only choices the route left absent (`routing == -1`) that the wait has sourced.
// - `late == 2`: only VRAM hits (`source.code >= 0`, `DecodeHits` pass reading `front_sources_dev`).
// - `late == 3`: only sourced misses (`!source.none()`, `DecodeBack` pass reading misses-only VRAM sources).
#define ROUTED_GATE_UP_ACTIVE(c, source)                                                                              \
    ((int)SEISMIC_PARAM_LATE == 0 ||                                                                                  \
     ((int)SEISMIC_PARAM_LATE == 2 && (source).code >= 0) ||                                                          \
     ((int)SEISMIC_PARAM_LATE == 3 && !(source).none()) ||                                                            \
     ((int)SEISMIC_PARAM_LATE == 1 && !(source).none() &&                                                             \
      routed_gate_up_routing_source(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP)),                  \
                                    SEISMIC_STEP_STRIDE_0,                                                            \
                                    reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ROUTING)),               \
                                    SEISMIC_ROUTING_STRIDE_0, SEISMIC_ROUTING_STRIDE_1, SEISMIC_DIM_FLIGHT,           \
                                    SEISMIC_DIM_P, (c)) == -1))
#include "lib/routed/gate_up.cuh"

#ifdef SEISMIC_FORMING_ROUTED_GATE_UP_PART_CHOICE
template <int TPW, int KSPLIT>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, TPW, packets::W0, packets::W1>())
__global__ void routed_gate_up_part_choice(SEISMIC_KERNEL_PARAMS) {
    ROUTED_GATE_UP_LATE_FAST_EXIT;
    ROUTED_GATE_UP_CHOICE_BODY
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_GATE_UP_PART_STAGE
// Each normalized row as NVFP4 operands, once for every expert.
__global__ void routed_gate_up_part_stage(SEISMIC_KERNEL_PARAMS) {
    ROUTED_GATE_UP_STAGE_BODY
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_GATE_UP_PART_RHT_STAGE
__global__ void routed_gate_up_part_rht_stage(SEISMIC_KERNEL_PARAMS) {
    ROUTED_GATE_UP_RHT_STAGE_BODY
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_GATE_UP_PART_GATHERED
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, GATHER_TPW, packets::W0, packets::W1>())
__global__ void routed_gate_up_part_gathered(SEISMIC_KERNEL_PARAMS) {
    ROUTED_GATE_UP_LATE_FAST_EXIT;
    ROUTED_GATE_UP_GATHERED_BODY(1)
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_GATE_UP_PART_GATHERED8
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<1, GATHER_TPW, packets::W0, packets::W1>())
__global__ void routed_gate_up_part_gathered8(SEISMIC_KERNEL_PARAMS) {
    ROUTED_GATE_UP_LATE_FAST_EXIT;
    ROUTED_GATE_UP_GATHERED_BODY(1)
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_GATE_UP_PART_GATHERED16
template <int GATHER_KSPLIT, int GATHER_TPW>
__launch_bounds__(routed::DECODE_THREADS, routed::decode_min_blocks_tpw<routed::DECODE_BATCHES, GATHER_TPW, packets::W0, packets::W1>())
__global__ void routed_gate_up_part_gathered16(SEISMIC_KERNEL_PARAMS) {
    ROUTED_GATE_UP_LATE_FAST_EXIT;
    ROUTED_GATE_UP_GATHERED_BODY(routed::DECODE_BATCHES)
}
#endif
