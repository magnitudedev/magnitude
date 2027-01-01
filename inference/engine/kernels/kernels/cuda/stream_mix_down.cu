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
using LowOut = projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DS > 1), false>::type<Low>;
using InjectOut = projection::scaling<(SEISMIC_DIM_IS != 0), (SEISMIC_DIM_IS > 1), false>::type<projection::MixInject>;
#define SEGMENT_ROWS SEISMIC_DIM_LR, SEISMIC_DIM_C * SEISMIC_DIM_S
using Segments = projection::op::SegmentSet<0, projection::op::Types<packets::W0, packets::W1>,
                                            projection::op::Types<LowOut, InjectOut>,
                                            projection::op::empty_mask(SEGMENT_ROWS),
                                            projection::op::narrow_mask(SEGMENT_ROWS)>;
#define SEGMENTS                                                                                          \
    Segments {                                                                                            \
        {SEGMENT_ROWS},                                                                                   \
            {KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_WEIGHT)),                                        \
             KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_INJECT_WEIGHT))},                                     \
        {projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DS > 1), false>::wrap(                    \
             Low{SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0, (float)SEISMIC_DIM_S},                   \
             projection::dense_scale_ref<(SEISMIC_DIM_DS > 1)>(                                            \
                 SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE), SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0),     \
             projection::ScaleRef<false>{1.0f}),                                                           \
         projection::scaling<(SEISMIC_DIM_IS != 0), (SEISMIC_DIM_IS > 1), false>::wrap(                    \
             projection::MixInject{SEISMIC_RESULT_1_OUT, SEISMIC_RESULT_1_STRIDE_0, (float)SEISMIC_DIM_S}, \
             projection::dense_scale_ref<(SEISMIC_DIM_IS > 1)>(                                            \
                 SEISMIC_PTR(SEISMIC_BUFFER_INJECT_SCALE), SEISMIC_DIM_IS, SEISMIC_INJECT_SCALE_STRIDE_0), \
             projection::ScaleRef<false>{1.0f})}                                                           \
    }

static __device__ __noinline__ void stage_mix_down_inblock_fallback(
    const Stream &pro, unsigned M, projection::u64 H, projection::u64 store_lo, projection::u64 store_hi,
    projection::u64 stage_stride, projection::u8 *stage_buf, const element::Out<element::F32> &inv_out,
    unsigned long long inv_row_stride, unsigned long long inv_col_stride, unsigned stream, bool publish_inv) {
    for (unsigned m = 0u; m < M; ++m) {
        const element::Out<element::F32> inv_m =
            inv_out.offset((projection::u64)m * inv_row_stride + (projection::u64)stream * inv_col_stride);
        projection::form_row(projection::with_rht<SEISMIC_STATIC_RHT>(pro), m, H, stage_buf,
                             publish_inv ? &inv_m : nullptr, 1ull, store_lo, store_hi, stage_stride);
    }
    __syncthreads();
}

// In-block staging of one stream's [store_lo, store_hi) normalized activation slice for M > 1.
static __device__ __forceinline__ void stage_mix_down_inblock(
    const Stream &pro, unsigned M, projection::u64 store_lo, projection::u64 store_hi, projection::u64 stage_stride,
    projection::u8 *stage_buf, const element::Out<element::F32> &inv_out, unsigned long long inv_row_stride,
    unsigned long long inv_col_stride, unsigned stream, bool publish_inv) {
    seismic_dependency_start();
    const projection::u64 H = SEISMIC_DIM_H;
    const projection::u64 step4 = (projection::u64)blockDim.x * 4ull;
    bool all_vec4 = ((H & 3ull) == 0ull) && ((store_lo & 3ull) == 0ull) && ((store_hi & 3ull) == 0ull) &&
                    ((stage_stride & 3ull) == 0ull);
    for (unsigned m = 0u; m < M; ++m)
        all_vec4 = all_vec4 && pro.can_vec4(m);
    if (all_vec4) {
        __shared__ float partials[8 * 8];
        __shared__ float shared_inv[8];
        float totals[8];
#pragma unroll
        for (unsigned m = 0u; m < 8u; ++m) {
            float acc = 0.0f;
            if (m < M) {
                const float *row_ptr = pro.x + pro.rows(m) * pro.stride;
                for (projection::u64 k = (projection::u64)threadIdx.x * 4ull; k < H; k += step4) {
                    const float4 v = *reinterpret_cast<const float4 *>(row_ptr + k);
                    acc = seismic_fma_rn(v.x, v.x, acc);
                    acc = seismic_fma_rn(v.y, v.y, acc);
                    acc = seismic_fma_rn(v.z, v.z, acc);
                    acc = seismic_fma_rn(v.w, v.w, acc);
                }
            }
            totals[m] = acc;
        }
        reduce::group_sum_n<8u>(totals, partials);
        if (threadIdx.x < M) {
            const float inv = rsqrtf(totals[threadIdx.x] / (float)H + pro.eps);
            shared_inv[threadIdx.x] = inv;
            if (publish_inv)
                inv_out.offset((projection::u64)threadIdx.x * inv_row_stride +
                               (projection::u64)stream * inv_col_stride)
                    .put(0, inv);
        }
        __syncthreads();
        for (unsigned m = 0u; m < M; ++m) {
            const element::Out<activation::Act> dst = element::out_over_scratch<activation::Act>(
                stage_buf + (projection::u64)m * stage_stride * activation::Act::bytes);
            const float inv = shared_inv[m];
            const float *row_ptr = pro.x + pro.rows(m) * pro.stride;
            if constexpr (SEISMIC_STATIC_RHT != 0) {
                const unsigned warp = threadIdx.x >> 5u;
                const unsigned lane = threadIdx.x & 31u;
                const unsigned warps = blockDim.x >> 5u;
                for (projection::u64 blk = store_lo + (projection::u64)warp * 256ull; blk < store_hi;
                     blk += (projection::u64)warps * 256ull) {
                    const projection::u64 col = blk + (projection::u64)lane * 8ull;
                    const float4 v0 = *reinterpret_cast<const float4 *>(row_ptr + col);
                    const float4 v1 = *reinterpret_cast<const float4 *>(row_ptr + col + 4ull);
                    float lo4[4], hi4[4];
                    pro.value4_from_cached(inv, v0, col, lo4);
                    pro.value4_from_cached(inv, v1, col + 4ull, hi4);
                    float vals[8] = {lo4[0], lo4[1], lo4[2], lo4[3], hi4[0], hi4[1], hi4[2], hi4[3]};
                    rht::fwht_256_warp_mode<SEISMIC_STATIC_RHT>(vals, lane);
                    float out_lo[4] = {vals[0], vals[1], vals[2], vals[3]};
                    float out_hi[4] = {vals[4], vals[5], vals[6], vals[7]};
                    dst.template put_span<4>(col - store_lo, out_lo);
                    dst.template put_span<4>(col + 4ull - store_lo, out_hi);
                }
            } else {
                for (projection::u64 k = store_lo + (projection::u64)threadIdx.x * 4ull; k < store_hi; k += step4) {
                    const float4 v = *reinterpret_cast<const float4 *>(row_ptr + k);
                    float vals[4];
                    pro.value4_from_cached(inv, v, k, vals);
                    dst.template put_span<4>(k - store_lo, vals);
                }
            }
        }
        __syncthreads();
        return;
    }
    stage_mix_down_inblock_fallback(pro, M, H, store_lo, store_hi, stage_stride, stage_buf, inv_out, inv_row_stride,
                                    inv_col_stride, stream, publish_inv);
}

// The parts GEMV over NB column blocks of 8 rows: stream `stream`'s rows,
// `shared_row` at one row (its first block publishes its inverse), else in-block
// SMEM when the normalized subpart fits or staged (`M > 1`, optionally K-subparted
// across `subparts` to saturate wide GPUs).
__host__ __device__ constexpr projection::u64 mix_down_n_tiles() {
    const projection::u64 rows[] = {SEGMENT_ROWS};
    projection::u64 n_tiles = 0;
    for (int i = 0; i < static_cast<int>(sizeof(rows) / sizeof(rows[0])); ++i)
        n_tiles += (rows[i] + 15ull) / 16ull;
    return n_tiles;
}

constexpr bool MIX_DOWN_TRELLIS_ANY =
    projection::IsTrellisWeight<packets::W0>::value || projection::IsTrellisWeight<packets::W1>::value;

template <int KSPLIT> __host__ __device__ constexpr projection::u64 mix_down_gemv_part_sub() {
    const projection::u64 n_tiles = mix_down_n_tiles();
    const projection::u64 k_per_p = (projection::u64)SEISMIC_DIM_H;
    const projection::u64 cap =
        1ull + ((k_per_p >= 512ull && (k_per_p % 512ull) == 0ull) ? 1ull : 0ull) +
        ((k_per_p >= 1024ull && (k_per_p % 1024ull) == 0ull) ? 2ull : 0ull);
    const projection::u64 s_tiles = (projection::u64)SEISMIC_DIM_S * n_tiles;
    const projection::u64 raw =
        (s_tiles < (MIX_DOWN_TRELLIS_ANY ? 2ull : 1ull) * (projection::u64)SEISMIC_DEVICE_UNITS) ? cap : 1ull;
    const projection::u64 limit = k_per_p / (256ull * (projection::u64)KSPLIT);
    const projection::u64 sub_min = raw < limit ? raw : limit;
    if (sub_min >= 4ull)
        return 4ull;
    if (sub_min >= 2ull)
        return 2ull;
    return 1ull;
}

template <int NB, int KSPLIT, projection::u64 GRID = 0, int RESIDENCY = 1, int WARPS = 8, bool SINGLE_ROW = false>
__device__ __forceinline__ void mix_gemv(const Stream streams, const projection::u8 *staged,
                                         element::Out<element::F32> inverse, unsigned long long inverse_row_stride,
                                         unsigned long long inverse_col_stride, float *partials, unsigned *arrivals,
                                         unsigned M, const Segments &segments) {
    using Shape = projection::GemvShape<WARPS, 1, KSPLIT, NB>;
    const projection::u64 blocks_per_part = projection::op::gemv_parts_blocks_per_part<Shape>(segments);
    const unsigned subparts =
        (unsigned)((projection::u64)gridDim.x / ((projection::u64)SEISMIC_DIM_S * blocks_per_part));
    const projection::u64 sub_k = (projection::u64)SEISMIC_DIM_H / subparts;
    const projection::u64 stage_stride =
        (NB == 1 && !SINGLE_ROW) ? projection::op::parted_inblock_stride<Stream>(M, sub_k) : sub_k;
    projection::u8 *stage_buf = nullptr;
    if constexpr (NB == 1 && !SINGLE_ROW && !MIX_DOWN_TRELLIS_ANY) {
        if (projection::op::parted_inblock<Stream>(M, SEISMIC_DIM_H) && (stage_stride & 7ull) == 0ull) {
            projection::require_dynamic_shared((projection::u64)M * stage_stride * activation::Act::bytes);
            extern __shared__ uint4 dynamic_shared[];
            stage_buf = reinterpret_cast<projection::u8 *>(dynamic_shared);
            const projection::u64 part = (projection::u64)blockIdx.x / blocks_per_part;
            const projection::u64 block_in_part = (projection::u64)blockIdx.x % blocks_per_part;
            const unsigned stream = (unsigned)(part / subparts);
            const unsigned sub = (unsigned)(part % subparts);
            const projection::u64 store_lo = (projection::u64)sub * sub_k;
            const unsigned long long offset = (unsigned long long)stream * SEISMIC_DIM_H;
            Stream pro = streams;
            pro.x += offset;
            pro.norm += offset * Norm::bytes;
            stage_mix_down_inblock(pro, M, store_lo, store_lo + sub_k, stage_stride, stage_buf, inverse,
                                   inverse_row_stride, inverse_col_stride, stream, sub == 0u && block_in_part == 0u);
        }
    }
    const auto row = [=](unsigned stream, unsigned sub, unsigned subparts, bool first) {
        const unsigned long long offset = (unsigned long long)stream * SEISMIC_DIM_H;
        const projection::u64 sk = (projection::u64)SEISMIC_DIM_H / subparts;
        const projection::u64 store_lo = (projection::u64)sub * sk;
        Stream pro = streams;
        pro.x += offset;
        pro.norm += offset * Norm::bytes;
        return [=] {
            seismic_dependency_start();
            const element::Out<element::F32> part_inverse = inverse.offset(stream * inverse_col_stride);
            return projection::shared_row<projection::op::segments_shared_row_pair_bytes<Segments>()>(
                projection::with_rht<SEISMIC_STATIC_RHT>(pro), SEISMIC_DIM_H, first ? &part_inverse : nullptr,
                store_lo, store_lo + sk);
        };
    };
    const auto rows_smem = [=](unsigned, unsigned, unsigned, bool) {
        return [=] { return projection::SharedRows{stage_buf, stage_stride}; };
    };
    const auto rows_ext = [=](unsigned stream, unsigned sub, unsigned subparts, bool) {
        const projection::u64 offset = (unsigned long long)stream * SEISMIC_DIM_H +
                                       (unsigned long long)sub * ((projection::u64)SEISMIC_DIM_H / subparts);
        const projection::u8 *src = staged + offset * activation::Act::bytes;
        return [=] {
            seismic_dependency_start();
            return projection::Plain<activation::Act, projection::AllRows>{src, (projection::u64)WIDTH,
                                                                           projection::AllRows{}};
        };
    };
    constexpr bool ALWAYS_INBLOCK =
        (NB == 1 && !SINGLE_ROW && !MIX_DOWN_TRELLIS_ANY &&
         projection::op::parted_inblock<Stream>(8u, SEISMIC_DIM_H) &&
         (((projection::u64)SEISMIC_DIM_H / mix_down_gemv_part_sub<KSPLIT>()) & 7ull) == 0ull);
    if constexpr (SINGLE_ROW) {
        if constexpr (projection::shared_row_fits_bytes<
                          SEISMIC_DIM_H, projection::op::segments_shared_row_table_reserve<Segments>(),
                          projection::op::segments_shared_row_pair_bytes<Segments>()>()) {
            projection::op::gemv_parts<NB, KSPLIT, SEISMIC_DIM_S, SEISMIC_DIM_H, Stream, GRID, RESIDENCY, WARPS, true>(
                row, rows_ext, partials, arrivals, M, segments);
        } else {
            projection::op::gemv_parts<NB, KSPLIT, SEISMIC_DIM_S, SEISMIC_DIM_H, Stream, GRID, RESIDENCY, WARPS, false>(
                row, rows_ext, partials, arrivals, 1u, segments);
        }
    } else if constexpr (ALWAYS_INBLOCK) {
        if (stage_buf == nullptr)
            __trap();
        projection::op::gemv_parts<NB, KSPLIT, SEISMIC_DIM_S, SEISMIC_DIM_H, Stream, GRID, RESIDENCY, WARPS, false>(
            row, rows_smem, partials, arrivals, M, segments);
    } else if (NB == 1 && stage_buf != nullptr && (stage_stride & 7ull) == 0ull) {
        projection::op::gemv_parts<NB, KSPLIT, SEISMIC_DIM_S, SEISMIC_DIM_H, Stream, GRID, RESIDENCY, WARPS, false>(
            row, rows_smem, partials, arrivals, M, segments);
    } else {
        projection::op::gemv_parts<NB, KSPLIT, SEISMIC_DIM_S, SEISMIC_DIM_H, Stream, GRID, RESIDENCY, WARPS, false>(
            row, rows_ext, partials, arrivals, M, segments);
    }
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
template <class Shape, class Operands, class Seg>
__device__ __forceinline__ void mix_gemm(const projection::u8 *staged, float *partials, unsigned M,
                                         const Seg &segments) {
    extern __shared__ uint4 dynamic_shared[];
    using W0 = typename projection::op::TypeAt<0, typename Seg::Weights>::type;
    using W1 = typename projection::op::TypeAt<1, typename Seg::Weights>::type;
    if constexpr (projection::SameDense16<W0, W1>::value) {
        seismic_dependency_start();
        using PackedW = projection::ConcatDense16<W0, W1>;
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
    projection::form_row(projection::with_rht<SEISMIC_STATIC_RHT>(pro), 0u, SEISMIC_DIM_H,
                         STAGED_ROWS + (static_cast<unsigned long long>(m) * WIDTH + offset) * activation::Act::bytes,
                         &inverse, 1);
}
#endif

#if defined(SEISMIC_FORMING_STREAM_MIX_DOWN_GEMV) || defined(SEISMIC_FORMING_STREAM_MIX_DOWN_GEMV1)
template <int KSPLIT> __host__ __device__ constexpr int mix_down_gemv_warps() {
    const projection::u64 n_tiles = mix_down_n_tiles();
    const projection::u64 target = (MIX_DOWN_TRELLIS_ANY ? 2ull : 1ull) * (projection::u64)SEISMIC_DEVICE_UNITS;
    if ((projection::u64)SEISMIC_DIM_S * n_tiles < target)
        return (KSPLIT <= 2) ? 2 : (KSPLIT == 4 ? 4 : 8);
    return 8;
}
#define STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT) (mix_down_gemv_warps<KSPLIT>())
#define STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, RESIDENCY)                                                        \
    ((projection::u64)SEISMIC_DIM_S * mix_down_gemv_part_sub<KSPLIT>() *                                    \
     projection::op::gemv_segmented_stated_grid<KSPLIT, RESIDENCY, STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT)>(     \
         SEGMENT_ROWS))
#define STREAM_MIX_DOWN_GEMV_BLOCKS(KSPLIT, RESIDENCY)                                                      \
    (projection::op::gemv_segmented_blocks<KSPLIT, RESIDENCY, Segments,                                     \
                                           STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, RESIDENCY), false,             \
                                           STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT)>())
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_GEMV1
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT>
__launch_bounds__(STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT) * 32, STREAM_MIX_DOWN_GEMV_BLOCKS(KSPLIT, 1)) __global__
    void stream_mix_down_gemv1(SEISMIC_KERNEL_PARAMS) {
    static_assert(INT8 == 0, "a parts projection's GEMV takes no int8_rule rows (`where`: PARTED == 0)");
    mix_gemv<1, KSPLIT, STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, 1), 1,
             STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT), true>(STREAM, STAGED_ROWS, INVERSE, SEISMIC_RESULT_2_STRIDE_0,
                                                       SEISMIC_RESULT_2_STRIDE_1, PARTIALS, ARRIVALS, 1u, SEGMENTS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_DOWN_GEMV
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT, unsigned RESIDENCY>
__launch_bounds__(STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT) * 32, STREAM_MIX_DOWN_GEMV_BLOCKS(KSPLIT, RESIDENCY)) __global__
    void stream_mix_down_gemv(SEISMIC_KERNEL_PARAMS) {
    static_assert(INT8 == 0, "a parts projection's GEMV takes no int8_rule rows (`where`: PARTED == 0)");
    mix_gemv<1, KSPLIT, STREAM_MIX_DOWN_GEMV_GRID(KSPLIT, RESIDENCY), RESIDENCY,
             STREAM_MIX_DOWN_GEMV_WARPS(KSPLIT), false>(STREAM, STAGED_ROWS, INVERSE, SEISMIC_RESULT_2_STRIDE_0,
                                                        SEISMIC_RESULT_2_STRIDE_1, PARTIALS, ARRIVALS,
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
