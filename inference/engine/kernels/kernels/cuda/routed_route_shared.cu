// Decode routing with the shared expert's gate/up expansion (`routed_route_shared`)
// on the `dense` projection operator, segmented over
// `(router, shared_router, (shared_gate, shared_up))`.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_ROUTER
#define KERNEL_W1 SEISMIC_SHARED_ROUTER
#define KERNEL_W2 SEISMIC_SHARED_GATE
#define KERNEL_W3 SEISMIC_SHARED_UP
#include "lib/projection/operator.cuh"
#include "lib/routed/route.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using Raw = projection::OrderedInput<ELEMENT_OF(SEISMIC_NORM), projection::AllRows, SEISMIC_DIM_NM, SEISMIC_DIM_PT>;
constexpr int SHARED_RECIPE =
    projection::OperandRecipe<packets::W2_OPERAND_RECIPE, packets::W3_OPERAND_RECIPE>::RECIPE;
using UnordPro = projection::Operands<SHARED_RECIPE, Raw>;
using LogitStore = projection::Store<element::F32>;
using SharedEpi = projection::SiluMul<activation::Act>;
using Segments = projection::op::SegmentSet<0, projection::op::Types<packets::W0, packets::W1, packets::W2, packets::W3>,
                                            projection::op::Types<LogitStore, LogitStore, SharedEpi>,
                                            projection::op::empty_mask(SEISMIC_DIM_E, 1, SEISMIC_DIM_S)>;

#define MAKE_RAW                                                                                              \
    Raw {                                                                                                     \
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_RESIDUAL)), SEISMIC_RESIDUAL_STRIDE_0,      \
            SEISMIC_PTR(SEISMIC_BUFFER_NORM), __uint_as_float(static_cast<unsigned>(SEISMIC_PARAM_EPS)),      \
            SEISMIC_DIM_H, projection::AllRows{}, SEISMIC_RESIDUAL_STRIDE_1, SEISMIC_NORM_STRIDE_0            \
    }

#define MAKE_SEGMENTS(logits_out)                                                                             \
    Segments {                                                                                                \
        {SEISMIC_DIM_E, 1, SEISMIC_DIM_S},                                                                    \
            {KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_ROUTER)),                                                \
             KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_ROUTER)),                                        \
             KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE)),                                          \
             KERNEL_W3_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP))},                                            \
        {LogitStore{logits_out, SEISMIC_DIM_E + 1, 0},                                                        \
         LogitStore{logits_out, SEISMIC_DIM_E + 1, SEISMIC_DIM_E},                                            \
         SharedEpi{SEISMIC_RESULT_2_OUT, SEISMIC_RESULT_2_STRIDE_0}}                                          \
    }

extern "C" __global__ void routed_route_shared_ordered_stage(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_start();
    const Raw raw = MAKE_RAW;
    const UnordPro unord_pro{raw};
    projection::op::ordered_stage_with_publish(raw, unord_pro, blockIdx.x, SEISMIC_DIM_H,
                                               SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED), SEISMIC_RESULT_0_OUT,
                                               SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1);
}

#define ROUTED_ROUTE_SHARED_ORDERED_GEMV_LAUNCH(NAME, MAXM)                                                   \
    extern "C" __launch_bounds__(256, 2) __global__ void NAME(SEISMIC_KERNEL_PARAMS) {                        \
        extern __shared__ uint4 dynamic_shared[];                                                             \
        projection::u8 *const shared_raw = reinterpret_cast<projection::u8 *>(dynamic_shared);                \
        const element::Out<element::F32> logits_out =                                                         \
            element::out_over_scratch<element::F32>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_LOGITS));              \
        const Raw raw = MAKE_RAW;                                                                             \
        const UnordPro unord_pro{raw};                                                                        \
        const Segments segs = MAKE_SEGMENTS(logits_out);                                                      \
        const unsigned M = static_cast<unsigned>(SEISMIC_DIM_M);                                              \
        const bool enable_publish =                                                                           \
            (MAXM) == 1u ||                                                                                   \
            ((MAXM) <= 8u && projection::op::ordered_inblock_staged<UnordPro, SEISMIC_TUNE_TPW,               \
                                                                    SEISMIC_TUNE_KSPLIT>(M, SEISMIC_DIM_H));  \
        const projection::u64 tiles_val = projection::op::ordered_gemv_segmented<                              \
            (MAXM) <= 8u, SEISMIC_DIM_H, SEISMIC_DIM_E + 1, SEISMIC_TUNE_TPW, SEISMIC_TUNE_KSPLIT, (MAXM)>(   \
            shared_raw, raw, unord_pro, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED), SEISMIC_RESULT_0_OUT,     \
            SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1, M, segs, 0u, enable_publish);               \
        const unsigned ordered_tiles = static_cast<unsigned>(tiles_val);                                      \
        if (blockIdx.x >= ordered_tiles)                                                                      \
            return;                                                                                           \
        __shared__ unsigned last;                                                                             \
        unsigned *arrivals = reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_ARRIVALS));      \
        if (!arrive::last(arrivals, ordered_tiles, &last))                                                    \
            return;                                                                                           \
        const float *logits = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_LOGITS));    \
        const route::Selection sel = ROUTE_SELECTION;                                                         \
        const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;           \
        for (unsigned row = warp; row < M; row += warps) {                                                    \
            const float *row_logits = logits + static_cast<unsigned long long>(row) * (SEISMIC_DIM_E + 1);    \
            route::select_row([&](unsigned long long e) { return __ldcg(row_logits + e); }, sel, row, lane,   \
                              seismic_words_value);                                                           \
        }                                                                                                     \
    }

ROUTED_ROUTE_SHARED_ORDERED_GEMV_LAUNCH(routed_route_shared_ordered_gemv1, 1u)
ROUTED_ROUTE_SHARED_ORDERED_GEMV_LAUNCH(routed_route_shared_ordered_gemv2, 2u)
ROUTED_ROUTE_SHARED_ORDERED_GEMV_LAUNCH(routed_route_shared_ordered_gemv4, 4u)
ROUTED_ROUTE_SHARED_ORDERED_GEMV_LAUNCH(routed_route_shared_ordered_gemv8, 8u)
ROUTED_ROUTE_SHARED_ORDERED_GEMV_LAUNCH(routed_route_shared_ordered_gemv16, 16u)
