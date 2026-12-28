// project_segments: a plain segmented projection of A rows through up to four
// weights into four separate contiguous Y tensors, through the `dense`
// projection (segmented).
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_W0
#define KERNEL_W1 SEISMIC_W1
#define KERNEL_W2 SEISMIC_W2
#define KERNEL_W3 SEISMIC_W3
#include "lib/projection/projection.h"
#include "lib/projection/packing.h"
#include "lib/projection/operator.h"
#if defined(SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV) || defined(SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV_ROWS) || \
    defined(SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV_PAIR)
#include "lib/projection/gemv.h"
#endif

typedef activation::Act activation_element;
typedef ELEMENT_OF(SEISMIC_ELEMENT_Y) published;
constant constexpr int OPERAND_RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE, packets::W1_OPERAND_RECIPE,
    packets::W2_OPERAND_RECIPE, packets::W3_OPERAND_RECIPE>::RECIPE;
typedef projection::operands<OPERAND_RECIPE> Operands;

#define PROJECTION_ARGUMENTS                                                            \
    device const uchar *source [[buffer(SEISMIC_BUFFER_SOURCE)]],                       \
    device const uchar *w0_buf [[buffer(SEISMIC_BUFFER_W0)]],                           \
    device const uchar *w1_buf [[buffer(SEISMIC_BUFFER_W1)]],                           \
    device const uchar *w2_buf [[buffer(SEISMIC_BUFFER_W2)]],                           \
    device const uchar *w3_buf [[buffer(SEISMIC_BUFFER_W3)]],                           \
    SEISMIC_RESULT_0_PARAM(y0_cells),                                                   \
    SEISMIC_RESULT_1_PARAM(y1_cells),                                                   \
    SEISMIC_RESULT_2_PARAM(y2_cells),                                                   \
    SEISMIC_RESULT_3_PARAM(y3_cells),                                                   \
    device uchar *staged [[buffer(SEISMIC_BUFFER_SCRATCH_STAGED)]],                     \
    device uchar *fragments [[buffer(SEISMIC_BUFFER_SCRATCH_FRAGMENTS)]],               \
    device float *operand [[buffer(SEISMIC_BUFFER_SCRATCH_OPERAND)]],                   \
    device half *operand_factors [[buffer(SEISMIC_BUFFER_SCRATCH_OPERAND_FACTORS)]],    \
    device half *factors [[buffer(SEISMIC_BUFFER_SCRATCH_FACTORS)]],                    \
    device float *operand_scales [[buffer(SEISMIC_BUFFER_SCRATCH_OPERAND_SCALES)]],     \
    device float *scales [[buffer(SEISMIC_BUFFER_SCRATCH_SCALES)]],                     \
    device const float *w0_scale [[buffer(SEISMIC_BUFFER_W0_SCALE)]],                   \
    device const float *w1_scale [[buffer(SEISMIC_BUFFER_W1_SCALE)]],                   \
    device const float *w2_scale [[buffer(SEISMIC_BUFFER_W2_SCALE)]],                   \
    device const float *w3_scale [[buffer(SEISMIC_BUFFER_W3_SCALE)]],                   \
    device const float *w0_bound [[buffer(SEISMIC_BUFFER_W0_BOUND)]],                   \
    device const float *w1_bound [[buffer(SEISMIC_BUFFER_W1_BOUND)]],                   \
    device const float *w2_bound [[buffer(SEISMIC_BUFFER_W2_BOUND)]],                   \
    device const float *w3_bound [[buffer(SEISMIC_BUFFER_W3_BOUND)]],                   \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]]

#define PROJECT_SEGMENTS_SCALED(EXTENT, SCALE, STRIDE, RESULT, STRIDE_0, STRIDE_1)      \
    projection::scaling<(EXTENT != 0), (EXTENT > 1), false>::wrap(                      \
        projection::Store<published>{RESULT, STRIDE_0, STRIDE_1, 0},                    \
        projection::dense_scale_ref<(EXTENT > 1)>(SCALE, EXTENT, STRIDE),               \
        projection::ScaleRef<false>{1.0f})

#define PROJECTION_N0 SEISMIC_DIM_N0
#define PROJECTION_N1 SEISMIC_DIM_N1
#define PROJECTION_N2 SEISMIC_DIM_N2
#define PROJECTION_N3 SEISMIC_DIM_N3

#define PROJECTION_OPERANDS                                                             \
    const uint m = uint(SEISMIC_DIM_M), k = uint(SEISMIC_DIM_K);                        \
    const projection::Plain<activation_element, projection::AllRows> raw{source,        \
        SEISMIC_SOURCE_STRIDE_0, SEISMIC_SOURCE_STRIDE_1, k, {}};                       \
    const projection::Plain<activation_element, projection::AllRows> in = (OPERAND_RECIPE != 0) \
        ? projection::Plain<activation_element, projection::AllRows>{staged, k, 1, k, {}} \
        : raw;                                                                          \
    projection::Weights<packets::W0> w0{{w0_buf, KERNEL_W0_LAYOUT(k), k}};              \
    projection::Weights<packets::W1> w1{{w1_buf, KERNEL_W1_LAYOUT(k), k}};              \
    projection::Weights<packets::W2> w2{{w2_buf, KERNEL_W2_LAYOUT(k), k}};              \
    projection::Weights<packets::W3> w3{{w3_buf, KERNEL_W3_LAYOUT(k), k}};              \
    const auto out0 = PROJECT_SEGMENTS_SCALED(SEISMIC_DIM_WS0, w0_scale, SEISMIC_W0_SCALE_STRIDE_0, \
        element::Out<published>(y0_cells), SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1); \
    const auto out1 = PROJECT_SEGMENTS_SCALED(SEISMIC_DIM_WS1, w1_scale, SEISMIC_W1_SCALE_STRIDE_0, \
        element::Out<published>(y1_cells), SEISMIC_RESULT_1_STRIDE_0, SEISMIC_RESULT_1_STRIDE_1); \
    const auto out2 = PROJECT_SEGMENTS_SCALED(SEISMIC_DIM_WS2, w2_scale, SEISMIC_W2_SCALE_STRIDE_0, \
        element::Out<published>(y2_cells), SEISMIC_RESULT_2_STRIDE_0, SEISMIC_RESULT_2_STRIDE_1); \
    const auto out3 = PROJECT_SEGMENTS_SCALED(SEISMIC_DIM_WS3, w3_scale, SEISMIC_W3_SCALE_STRIDE_0, \
        element::Out<published>(y3_cells), SEISMIC_RESULT_3_STRIDE_0, SEISMIC_RESULT_3_STRIDE_1)

#define PROJECTION_GEMV_INPUT(x) const auto x = raw
#define PROJECTION_FRAGMENTS fragments
#define PROJECTION_ZEROED(s) false
#define PROJECTION_BOUNDED                                                              \
    ((SEISMIC_DIM_WB0 != 0 ? 1u : 0u) | (SEISMIC_DIM_WB1 != 0 ? 2u : 0u) | (SEISMIC_DIM_WB2 != 0 ? 4u : 0u) \
        | (SEISMIC_DIM_WB3 != 0 ? 8u : 0u))
#define PROJECTION_BOUND_TABLES {w0_bound, w1_bound, w2_bound, w3_bound}
#define PROJECTION_COLUMNS(s) false
#define PROJECTION_GEMV_PROLOGUE(s)
#define PROJECTION_BATCH_PROLOGUE(s)
#define PROJECTION_GEMV_EPILOGUE(s, first, count)

// The source rows as NVFP4 operands into `staged`, one row a threadgroup.
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_STAGE
template <uint MATRIX_FROM>
kernel void project_segments_stage(PROJECTION_ARGUMENTS,
    uint item [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    PROJECTION_NORMALIZE_SHARED(maxima);
    PROJECTION_OPERANDS;
    projection::operands<OPERAND_RECIPE>::form<256>(raw, item, staged, k, maxima, thread_index);
}
#endif

// The source (or staged NVFP4) rows reordered into `fragments` for the tall GEMM.
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_RELAYOUT
kernel void project_segments_relayout(PROJECTION_ARGUMENTS, PROJECTION_ITEM_ARGUMENTS) {
    PROJECTION_OPERANDS;
    projection::tall_relayout(in, fragments, m, k, position.x);
}
#endif

// The `dense` projection's launches (`lib/projection/operator.h`).
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV
template <uint MATRIX_FROM, uint LANES, uint TILED, uint STAGE, uint ROWS>
kernel void project_segments_gemv(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SEGMENTED_GEMV(ONE, TILED);
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV_PAIR
template <uint MATRIX_FROM, uint LANES, uint TILED, uint STAGE, uint ROWS>
kernel void project_segments_gemv_pair(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SEGMENTED_GEMV(PAIR, TILED);
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMV_ROWS
template <uint MATRIX_FROM, uint LANES, uint TILED, uint STAGE, uint ROWS>
kernel void project_segments_gemv_rows(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SEGMENTED_GEMV(SEVERAL, TILED);
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_BATCH
template <uint MATRIX_FROM, uint BATCH_ROWS, uint BATCH_PARTS>
kernel void project_segments_batch(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SEGMENTED_BATCH;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMM_SMALL
kernel void project_segments_gemm_small(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SEGMENTED_GEMM_SMALL;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_GEMM
template <uint TILE_M, uint TILE_N>
kernel void project_segments_gemm(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SEGMENTED_GEMM;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_TALL
template <uint TALL_M, uint TALL_K, uint STAGERS>
kernel void project_segments_tall(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SEGMENTED_TALL;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_QUANTIZE
kernel void project_segments_quantize(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SEGMENTED_INT8_QUANTIZE;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_COEFFICIENTS
kernel void project_segments_coefficients(PROJECTION_ARGUMENTS, PROJECTION_ITEM_ARGUMENTS) {
    PROJECTION_SEGMENTED_INT8_COEFFICIENTS;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_INT8
kernel void project_segments_int8(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SEGMENTED_INT8;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_UNSERVED
kernel void project_segments_unserved(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SEGMENTED_INT8_UNSERVED;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_PACK
template <uint RESIDUE>
kernel void project_segments_pack(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SEGMENTED_PACK;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_PACK_COEFFICIENTS
kernel void project_segments_pack_coefficients(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SEGMENTED_PACK_COEFFICIENTS;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_PACKED
template <uint RESIDUE, uint PACK_TOKENS, uint WEIGHTS_AHEAD>
kernel void project_segments_packed(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SEGMENTED_PACKED;
}
#endif
#ifdef SEISMIC_FORMING_PROJECT_SEGMENTS_UNPACKED
kernel void project_segments_unpacked(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SEGMENTED_UNPACKED;
}
#endif
