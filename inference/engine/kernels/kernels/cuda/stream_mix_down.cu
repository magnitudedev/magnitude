// stream_mix_down: the per-stream RMS prologue (`GroupRms`) over the S
// hyper-connection streams, then the `dense` projection (segmented, K in S
// parts, the streams) down | inject (an inject segment of zero rows, the
// exit site's, has no tiles), and the streams' inverses. Rows are staged by
// the staging launch past one row. The GEMV classes are the projection's
// parts GEMV (a one-row block forms its stream's `shared_row`, and the
// stream's first block publishes its inverse), the GEMMs its segmented tiles
// (`lib/projection/operator.cuh`).
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_DOWN_WEIGHT
#define KERNEL_W1 SEISMIC_INJECT_WEIGHT
#define PROJECTION_PARTS SEISMIC_DIM_S
#include "lib/core/arrive.cuh"
#include "lib/projection/operator.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

using Low = projection::MixLow<ELEMENT_OF(SEISMIC_ELEMENT_A)>;

#define WIDTH (SEISMIC_DIM_S * SEISMIC_DIM_H)
#define STAGED_ROWS SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED)
#define INVERSE SEISMIC_RESULT_2_OUT

using Norm = ELEMENT_OF(SEISMIC_NORM);
using Stream = projection::GroupRms<Norm, projection::AllRows, 1>;
#define PARTIALS reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS))
#define ARRIVALS reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_ARRIVALS))
// Stream 0 of the streams' prologue; a GEMV block offsets it to its stream.
#define STREAM                                                                                            \
    Stream {                                                                                              \
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN)), SEISMIC_HIDDEN_STRIDE_0,      \
            SEISMIC_PTR(SEISMIC_BUFFER_NORM), __uint_as_float((unsigned)SEISMIC_PARAM_EPSILON),            \
            SEISMIC_DIM_H, projection::AllRows{}                                                          \
    }

// The two segments: rows, weights and results in segment order.
#define SEGMENT_ROWS SEISMIC_DIM_LR, SEISMIC_DIM_C * SEISMIC_DIM_S
using Segments = projection::op::SegmentSet<0, projection::op::Types<packets::W0, packets::W1>,
                                            projection::op::Types<Low, projection::MixInject>,
                                            projection::op::empty_mask(SEGMENT_ROWS)>;
#define SEGMENTS                                                                                          \
    Segments {                                                                                            \
        {SEGMENT_ROWS},                                                                                   \
            {KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_WEIGHT)),                                        \
             KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_INJECT_WEIGHT))},                                     \
        {Low{SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0, (float)SEISMIC_DIM_S},       \
         projection::MixInject{SEISMIC_RESULT_1_OUT,            \
                               SEISMIC_RESULT_1_STRIDE_0, (float)SEISMIC_DIM_S}}                          \
    }

// The parts GEMV over NB column blocks of 8 rows: stream `stream`'s rows,
// `shared_row` at one row (its first block publishes its inverse), else staged
// (`M > 1`, optionally K-subparted across `subparts` to saturate wide GPUs).
template <int NB, int KSPLIT, projection::u64 GRID = 0, int RESIDENCY = 1>
__device__ __forceinline__ void mix_gemv(const Stream streams, const projection::u8 *staged,
                                         element::Out<element::F32> inverse, unsigned long long inverse_row_stride,
                                         unsigned long long inverse_col_stride, float *partials, unsigned *arrivals,
                                         unsigned M, const Segments &segments) {
    const auto row = [=](unsigned stream, bool first) {
        const unsigned long long offset = (unsigned long long)stream * SEISMIC_DIM_H;
        Stream pro = streams;
        pro.x += offset;
        pro.norm += offset * Norm::bytes;
        return [=] {
            seismic_dependency_start();
            const element::Out<element::F32> part_inverse = inverse.offset(stream * inverse_col_stride);
            return projection::shared_row(pro, SEISMIC_DIM_H, first ? &part_inverse : nullptr);
        };
    };
    const auto rows = [=](unsigned stream, unsigned sub, unsigned subparts, bool) {
        const projection::u64 offset = (unsigned long long)stream * SEISMIC_DIM_H +
                                       (unsigned long long)sub * ((projection::u64)SEISMIC_DIM_H / subparts);
        return [=] {
            seismic_dependency_start();
            return projection::Plain<activation::Act, projection::AllRows>{
                staged + offset * activation::Act::bytes, WIDTH, projection::AllRows{}};
        };
    };
    projection::op::gemv_parts<NB, KSPLIT, SEISMIC_DIM_S, SEISMIC_DIM_H, Stream, GRID, RESIDENCY>(
        row, rows, partials, arrivals, M, segments);
}

struct MixPackedEpi {
    Low low;
    projection::MixInject inject;
    projection::u64 rows0;
    __device__ __forceinline__ void operator()(projection::u32 m, projection::u64 n, float a, float b) const {
        if (n < rows0)
            low(m, n, a, b);
        else
            inject(m, n - rows0, a, b);
    }
};

// The projection's segmented GEMM of one row band over the staged rows,
// splitting K across `gridDim.z` when the grid under-fills the device.
// When both weights are 16-bit dense, `down` and `inject` are packed into one
// contiguous column space so `inject` shares `down`'s partial trailing tile.
template <class Shape, class Operands>
__device__ __forceinline__ void mix_gemm(const projection::u8 *staged, float *partials, unsigned M,
                                         const Segments &segments) {
    extern __shared__ uint4 dynamic_shared[];
    if constexpr (projection::SameDense16<packets::W0, packets::W1>::value) {
        seismic_dependency_start();
        using PackedW = projection::ConcatDense16<packets::W0, packets::W1>;
        using ActiveShape = projection::GemmActiveShape<Shape, PackedW, projection::NoWeight, false, Operands>;
        const projection::u64 total_cols = segments.rows[0] + segments.rows[1];
        const projection::u64 column = projection::gemm_column<ActiveShape>();
        const PackedW w{projection::op::weight_of<0>(segments), projection::op::weight_of<1>(segments),
                        segments.rows[0], total_cols};
        if (gridDim.z > 1u) {
            projection::gemm_run<ActiveShape, false, false, Operands>(
                reinterpret_cast<projection::u8 *>(dynamic_shared), staged, WIDTH, nullptr, M, WIDTH, column,
                total_cols, w, projection::NoWeight{},
                projection::PartialStore<1>{partials, M, total_cols, 0ull, blockIdx.z}, blockIdx.z, gridDim.z);
        } else {
            projection::gemm_run<ActiveShape, false, false, Operands>(
                reinterpret_cast<projection::u8 *>(dynamic_shared), staged, WIDTH, nullptr, M, WIDTH, column,
                total_cols, w, projection::NoWeight{},
                MixPackedEpi{projection::op::out_of<0>(segments), projection::op::out_of<1>(segments),
                             segments.rows[0]});
        }
    } else {
        projection::op::gemm_segmented_split<Shape, false, false, Operands>(
            reinterpret_cast<projection::u8 *>(dynamic_shared), staged, nullptr, M, WIDTH, segments, partials, blockIdx.z,
            gridDim.z, 0u);
    }
}

// Past one row: one block per (row, stream) stages its normalized stream and
// publishes its inverse.
#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_STAGE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__global__ void stream_mix_down_stage(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_start();
    seismic_dependents_launch();
    const unsigned m = blockIdx.x / static_cast<unsigned>(SEISMIC_DIM_S);
    const unsigned s = blockIdx.x % static_cast<unsigned>(SEISMIC_DIM_S);
    const unsigned long long offset = static_cast<unsigned long long>(s) * SEISMIC_DIM_H;
    Stream pro = STREAM;
    pro.x += static_cast<unsigned long long>(m) * SEISMIC_HIDDEN_STRIDE_0 + offset;
    pro.norm += offset * Norm::bytes;
    const element::Out<element::F32> inverse =
        INVERSE.offset(static_cast<unsigned long long>(m) * SEISMIC_RESULT_2_STRIDE_0 +
                       static_cast<unsigned long long>(s) * SEISMIC_RESULT_2_STRIDE_1);
    projection::form_row(pro, 0u, SEISMIC_DIM_H,
                         STAGED_ROWS + (static_cast<unsigned long long>(m) * WIDTH + offset) * activation::Act::bytes,
                         &inverse, 1);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_GEMV
#define STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, RESIDENCY) \
    ((projection::u64)SEISMIC_DIM_S * PROJECTION_SEGMENTED_GEMV_GRID(KSPLIT, RESIDENCY))
#define STREAM_MIX_DOWN_GEMV_BLOCKS(KSPLIT, RESIDENCY) \
    (projection::op::gemv_segmented_blocks<KSPLIT, RESIDENCY, Segments, STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, RESIDENCY), false>())
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT, unsigned RESIDENCY>
__launch_bounds__(256, STREAM_MIX_DOWN_GEMV_BLOCKS(KSPLIT, RESIDENCY)) __global__ void stream_mix_down_gemv(SEISMIC_KERNEL_PARAMS) {
    static_assert(INT8 == 0, "a parts projection's GEMV takes no int8_rule rows (`where`: PARTED == 0)");
    mix_gemv<1, KSPLIT, STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, RESIDENCY), RESIDENCY>(
        STREAM, STAGED_ROWS, INVERSE, SEISMIC_RESULT_2_STRIDE_0, SEISMIC_RESULT_2_STRIDE_1, PARTIALS, ARRIVALS,
        (unsigned)SEISMIC_DIM_M, SEGMENTS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_GEMV16
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT>
__global__ void stream_mix_down_gemv16(SEISMIC_KERNEL_PARAMS) {
    static_assert(INT8 == 0, "a parts projection's GEMV takes no int8_rule rows (`where`: PARTED == 0)");
    mix_gemv<2, KSPLIT, 0, 1>(STREAM, STAGED_ROWS, INVERSE, SEISMIC_RESULT_2_STRIDE_0, SEISMIC_RESULT_2_STRIDE_1,
                              PARTIALS, ARRIVALS, (unsigned)SEISMIC_DIM_M, SEGMENTS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_GEMM_SMALL
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned GEMM_SPLIT>
__global__ void stream_mix_down_gemm_small(SEISMIC_KERNEL_PARAMS) {
    using Operands = typename projection::GemmOperands<OPERAND>::type;
    mix_gemm<projection::SmallGemm, Operands>(STAGED_ROWS, PARTIALS, (unsigned)SEISMIC_DIM_M, SEGMENTS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_GEMM
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned GEMM_SPLIT, unsigned ROTATE, unsigned BLOCKS>
__launch_bounds__(256, BLOCKS) __global__ void stream_mix_down_gemm(SEISMIC_KERNEL_PARAMS) {
    using Operands = typename projection::GemmOperands<OPERAND>::type;
    mix_gemm<projection::DenseModeShape<projection::LargeGemm<ROTATE, BLOCKS>, (INT8 == 0)>, Operands>(
        STAGED_ROWS, PARTIALS, (unsigned)SEISMIC_DIM_M, SEGMENTS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_FINALIZE
template <unsigned GEMM_SPLIT>
__global__ void stream_mix_down_finalize(SEISMIC_KERNEL_PARAMS) {
    projection::op::finalize_segmented(PARTIALS, (projection::u64)GEMM_SPLIT, (unsigned)SEISMIC_DIM_M, SEGMENTS);
}
#endif
