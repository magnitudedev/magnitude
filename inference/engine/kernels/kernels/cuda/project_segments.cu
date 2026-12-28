// project_segments: a plain segmented projection of A rows through up to four
// weights into four separate contiguous Y tensors, the forms of the `dense`
// projection (`lib/projection/operator.cuh`).
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_W0
#define KERNEL_W1 SEISMIC_W1
#define KERNEL_W2 SEISMIC_W2
#define KERNEL_W3 SEISMIC_W3
#include "lib/projection/operator.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using SourceElement = ELEMENT_OF(SEISMIC_ELEMENT_A);
using Raw = projection::Plain<SourceElement, projection::AllRows>;
using Pro = projection::Operands<
    projection::OperandRecipe<packets::W0_OPERAND_RECIPE, packets::W1_OPERAND_RECIPE, packets::W2_OPERAND_RECIPE,
                              packets::W3_OPERAND_RECIPE>::RECIPE,
    Raw>;
using Store = projection::Store<ELEMENT_OF(SEISMIC_ELEMENT_Y)>;
using Out0 = projection::scaling<(SEISMIC_DIM_WS0 != 0), (SEISMIC_DIM_WS0 > 1), false>::type<Store>;
using Out1 = projection::scaling<(SEISMIC_DIM_WS1 != 0), (SEISMIC_DIM_WS1 > 1), false>::type<Store>;
using Out2 = projection::scaling<(SEISMIC_DIM_WS2 != 0), (SEISMIC_DIM_WS2 > 1), false>::type<Store>;
using Out3 = projection::scaling<(SEISMIC_DIM_WS3 != 0), (SEISMIC_DIM_WS3 > 1), false>::type<Store>;

#define SEGMENT_ROWS SEISMIC_DIM_N0, SEISMIC_DIM_N1, SEISMIC_DIM_N2, SEISMIC_DIM_N3
using Segments = projection::op::SegmentSet<0, projection::op::Types<packets::W0, packets::W1, packets::W2, packets::W3>,
                                            projection::op::Types<Out0, Out1, Out2, Out3>,
                                            projection::op::empty_mask(SEGMENT_ROWS)>;

#define SEGMENT_OUT(RESULT, STRIDE, SCALE, EXTENT, SCALE_STRIDE)                                          \
    projection::scaling<(EXTENT != 0), (EXTENT > 1), false>::wrap(                                        \
        Store{RESULT, STRIDE, 0},                                                                         \
        projection::dense_scale_ref<(EXTENT > 1)>(SEISMIC_PTR(SCALE), EXTENT, SCALE_STRIDE),              \
        projection::ScaleRef<false>{1.0f})

#define PROJECTION_M SEISMIC_DIM_M
#define PROJECTION_K SEISMIC_DIM_K
#define PROJECTION_ZERO 0
#define PROJECTION_INT8                                                                                      \
    PACKETS_FORM_INT8(KERNEL_W0), PACKETS_FORM_INT8(KERNEL_W1),                                              \
        SEISMIC_DIM_N2 == 0 || PACKETS_FORM_INT8(KERNEL_W2),                                                 \
        SEISMIC_DIM_N3 == 0 || PACKETS_FORM_INT8(KERNEL_W3)
#define PROJECTION_WEIGHT_TYPES Segments::Weights
#define PROJECTION_ROWS(g)                                                                                \
    Pro{Raw{SEISMIC_PTR(SEISMIC_BUFFER_SOURCE), SEISMIC_SOURCE_STRIDE_0, projection::AllRows{}}}
#define PROJECTION_PLACE(g) SEISMIC_PTR(SEISMIC_BUFFER_SOURCE)
#define PROJECTION_PLACE_STRIDE SEISMIC_SOURCE_STRIDE_0
#define PROJECTION_STAGING SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED)
#define PROJECTION_GROUPS SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS)
#define PROJECTION_SEGMENTS                                                                               \
    Segments {                                                                                            \
        {SEGMENT_ROWS},                                                                                   \
            {KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_W0)),                                                \
             KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_W1)),                                                \
             KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_W2)),                                                \
             KERNEL_W3_AT(SEISMIC_PTR(SEISMIC_BUFFER_W3))},                                               \
        {SEGMENT_OUT(SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0, SEISMIC_BUFFER_W0_SCALE,            \
                     SEISMIC_DIM_WS0, SEISMIC_W0_SCALE_STRIDE_0),                                         \
         SEGMENT_OUT(SEISMIC_RESULT_1_OUT, SEISMIC_RESULT_1_STRIDE_0, SEISMIC_BUFFER_W1_SCALE,            \
                     SEISMIC_DIM_WS1, SEISMIC_W1_SCALE_STRIDE_0),                                         \
         SEGMENT_OUT(SEISMIC_RESULT_2_OUT, SEISMIC_RESULT_2_STRIDE_0, SEISMIC_BUFFER_W2_SCALE,            \
                     SEISMIC_DIM_WS2, SEISMIC_W2_SCALE_STRIDE_0),                                         \
         SEGMENT_OUT(SEISMIC_RESULT_3_OUT, SEISMIC_RESULT_3_STRIDE_0, SEISMIC_BUFFER_W3_SCALE,            \
                     SEISMIC_DIM_WS3, SEISMIC_W3_SCALE_STRIDE_0)}                                         \
    }

#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_STAGE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__global__ void project_segments_stage(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_STAGE;
}
#endif

#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT, unsigned RESIDENCY>
__launch_bounds__(256, PROJECTION_SEGMENTED_GEMV_BLOCKS(KSPLIT, RESIDENCY)) __global__ void project_segments_gemv(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_SEGMENTED_GEMV(1, KSPLIT, STAGING, PROJECTION_SEGMENTED_GEMV_GRID(KSPLIT, RESIDENCY), RESIDENCY);
}
#endif

#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV16
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT>
__launch_bounds__(256, PROJECTION_SEGMENTED_GEMV16_BLOCKS(KSPLIT)) __global__ void project_segments_gemv16(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_SEGMENTED_GEMV(2, KSPLIT, STAGING, 0, 1);
}
#endif

#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMM_SMALL
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned GEMM_SPLIT>
__global__ void project_segments_gemm_small(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_SEGMENTED_PLAIN_GEMM(projection::SmallGemm, PROJECTION_OPERANDS);
}
#endif

#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMM
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned GEMM_SPLIT, unsigned ROTATE, unsigned BLOCKS>
__launch_bounds__(256, BLOCKS) __global__ void project_segments_gemm(SEISMIC_KERNEL_PARAMS) {
    using Shape = projection::LargeGemm<ROTATE, BLOCKS>;
    PROJECTION_SEGMENTED_PLAIN_GEMM(Shape, PROJECTION_OPERANDS);
}
#endif
