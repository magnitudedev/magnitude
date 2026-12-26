// Grouped combine; the CUDA form of `metal/routed_combine.metal`:
//   stage    the normalized rows' operands: their s8 rows and groups (INT8),
//            or their F16 operand rows (OPERAND);
//   expand   paired GEMM of the shared expert's gate/up over the normalized
//            rows (read in place unless staged) with SiLU . mul into
//            `product` [M, S];
//   quantize each product row's s8 row and groups (INT8);
//   down     shared down GEMM whose epilogue unpermutes the grouped expert
//            outputs in slot order: residual + selected + round_A(shared) * c.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_SHARED_DOWN
#define KERNEL_W1 SEISMIC_SHARED_GATE
#define KERNEL_W2 SEISMIC_SHARED_UP
#include "lib/projection/projection.cuh"
#include "lib/routed/routed.cuh"

template <unsigned BM> struct CombineShape;
template <> struct CombineShape<32> { using type = projection::GemmShape<32, 2, 4, 3>; };
template <> struct CombineShape<64> { using type = projection::GemmShape<64, 2, 4, 2>; };
template <> struct CombineShape<128> { using type = projection::GemmShape<128, 2, 4, 2>; };
using activation::Act;
// Whether both GEMMs run on the int8 path (INT8 = 1, which the declaration
// admits where every weight is admitted to it).
#define GROUPED_S8                                                                                         \
    (projection::int8_path<INT8, PACKETS_FORM_INT8(KERNEL_W0), PACKETS_FORM_INT8(KERNEL_W1),               \
                           PACKETS_FORM_INT8(KERNEL_W2)>())
// The order of the int8 rows each GEMM reads (`projection::gemm_s8_entries`),
// as the stage and quantize launches form them: the expansion's of the gate
// and up weights, the down GEMM's of the down weight.
#define EXPAND_ENTRIES (projection::gemm_s8_entries<GROUPED_S8, packets::W1, packets::W2>())
#define DOWN_ENTRIES (projection::gemm_s8_entries<GROUPED_S8, packets::W0>())
#define EXPAND_K64 ((K64 != 0u) && projection::s8_group64<GROUPED_S8, packets::W1, packets::W2>())
#define DOWN_K64 ((K64 != 0u) && projection::s8_group64<GROUPED_S8, packets::W0>())

// Exact unsigned 32-bit divmod by a runtime-invariant divisor >= 1:
// shift/mask for powers of two (`magic == 0`), Granlund-Montgomery `__umulhi`
// reciprocal otherwise.
struct FastDiv32 {
    projection::u32 d;
    projection::u32 magic;
    projection::u32 shift;

    __device__ __forceinline__ static FastDiv32 make(projection::u32 divisor) {
        const projection::u32 s = 31u - (projection::u32)__clz((int)divisor);
        if ((divisor & (divisor - 1u)) == 0u)
            return FastDiv32{divisor, 0u, s};
        const projection::u64 rem = ((projection::u64)1 << (s + 1u)) - (projection::u64)divisor;
        const projection::u32 m = (projection::u32)((rem << 32) / (projection::u64)divisor) + 1u;
        return FastDiv32{divisor, m, s};
    }

    __device__ __forceinline__ void divmod(projection::u32 n, projection::u32 &q, projection::u32 &r) const {
        if (magic == 0u) {
            q = n >> shift;
            r = n & (d - 1u);
        } else {
            const projection::u32 t = __umulhi(n, magic);
            q = (t + ((n - t) >> 1u)) >> shift;
            r = n - q * d;
        }
    }
};

struct CombineEpi {
    using CoalescedStageElement = Act;
    element::Out<element::F32> out;
    projection::u64 out_stride;
    const float *residual;
    projection::u64 residual_stride;
    const projection::u8 *__restrict__ expert_output;
    FastDiv32 tile_div;
    projection::u64 block_stride;
    projection::u64 lane_stride;
    const int *__restrict__ inverse;
    projection::u64 inverse_stride;
    const float *__restrict__ scores;
    projection::u64 scores_stride;
    const float *__restrict__ coefficient;
    const float *__restrict__ inject;
    projection::u64 inject_stride;
    projection::ScaleRef<(SEISMIC_DIM_SDS > 1)> down_scale;

    __device__ __forceinline__ float eval_coalesced(projection::u64 n, float a, float) const {
        return SEISMIC_DIM_SDS != 0 ? a * down_scale.at(n) : a;
    }

    template <int BM, int THREADS>
    __device__ __forceinline__ void drain_coalesced(const projection::u8 *s_out, projection::u64 m0,
                                                    projection::u64 n0, projection::u32 block_live_rows,
                                                    projection::u32 live_cols) const {
        constexpr projection::u32 WARPS = THREADS / 32;
        constexpr projection::u32 K = static_cast<projection::u32>(SEISMIC_DIM_K);
        constexpr projection::u32 IN_FLIGHT = 8u;
        using Quad = projection::ResidualQuad<SEISMIC_DIM_SN, (SEISMIC_DIM_IN != 0)>;
        const projection::u32 warp = threadIdx.x >> 5u;
        const projection::u32 lane = threadIdx.x & 31u;
        const projection::u32 col = lane * 4u;
        const projection::u64 n = n0 + col;
        const bool full4 = (col + 4u) <= live_cols;
        const projection::u32 rem = col < live_cols ? min(4u, live_cols - col) : 0u;
        const projection::u32 col_chunk = col >> 3u;
        const projection::u32 col_half = (col & 4u) * 2u;
        const bool quads = full4 && ((reinterpret_cast<projection::u64>(expert_output + n * Act::bytes) |
                                      (block_stride * Act::bytes) | (lane_stride * Act::bytes)) &
                                     7u) == 0u;

        for (projection::u32 local_m = warp; local_m < block_live_rows; local_m += WARPS) {
            const projection::u32 m = static_cast<projection::u32>(m0 + local_m);
            const float *residual_row = residual + (projection::u64)m * residual_stride;
            const float *inject_row = inject + (projection::u64)m * inject_stride;
            Quad base;
            if (full4)
                base = Quad::read(residual_row, inject_row, SEISMIC_DIM_H, n);
            const float coeff = __ldg(&coefficient[m]);
            const int *__restrict__ inv_row = inverse + (projection::u64)m * inverse_stride;
            const float *__restrict__ score_row = scores + (projection::u64)m * scores_stride;

            float sels[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (projection::u32 k_base = 0u; k_base < K; k_base += 32u) {
                const projection::u32 k_count = min(32u, K - k_base);
                projection::u32 my_lo = 0u, my_hi = 0u;
                float my_score = 0.0f;
                bool my_valid = false;
                if (lane < k_count) {
                    const int pos = __ldg(&inv_row[k_base + lane]);
                    if (pos >= 0) {
                        const projection::u32 position = (projection::u32)pos;
                        projection::u32 bucket, slot_lane;
                        tile_div.divmod(position, bucket, slot_lane);
                        const projection::u64 row_off =
                            (projection::u64)bucket * block_stride + (projection::u64)slot_lane * lane_stride;
                        my_lo = static_cast<projection::u32>(row_off);
                        my_hi = static_cast<projection::u32>(row_off >> 32u);
                        my_score = __ldg(&score_row[k_base + lane]);
                        my_valid = true;
                    }
                }
                const projection::u32 valid_mask = __ballot_sync(0xffffffffu, my_valid);
#pragma unroll
                for (projection::u32 first = 0u; first < k_count; first += IN_FLIGHT) {
                    const projection::u32 picks = min(IN_FLIGHT, k_count - first);
                    uint2 raw[IN_FLIGHT];
                    projection::u64 rows[IN_FLIGHT];
                    float weight[IN_FLIGHT];
#pragma unroll
                    for (projection::u32 pick = 0u; pick < picks; ++pick) {
                        const projection::u32 dk = first + pick;
                        const projection::u32 lo = __shfl_sync(0xffffffffu, my_lo, dk);
                        const projection::u32 hi = __shfl_sync(0xffffffffu, my_hi, dk);
                        weight[pick] = __shfl_sync(0xffffffffu, my_score, dk);
                        rows[pick] = ((static_cast<projection::u64>(hi) << 32u) | lo) + n;
                        if (quads && ((valid_mask >> dk) & 1u) != 0u)
                            raw[pick] = *reinterpret_cast<const uint2 *>(expert_output + rows[pick] * Act::bytes);
                    }
#pragma unroll
                    for (projection::u32 pick = 0u; pick < picks; ++pick) {
                        if (((valid_mask >> (first + pick)) & 1u) == 0u)
                            continue;
                        if (quads) {
                            const float2 p01 = Act::unpack2(raw[pick].x);
                            const float2 p23 = Act::unpack2(raw[pick].y);
                            sels[0] = __fmaf_rn(weight[pick], p01.x, sels[0]);
                            sels[1] = __fmaf_rn(weight[pick], p01.y, sels[1]);
                            sels[2] = __fmaf_rn(weight[pick], p23.x, sels[2]);
                            sels[3] = __fmaf_rn(weight[pick], p23.y, sels[3]);
                        } else {
#pragma unroll
                            for (projection::u32 c = 0u; c < 4u; ++c)
                                if (c < rem)
                                    sels[c] = __fmaf_rn(weight[pick], element::at<Act>(expert_output, rows[pick] + c),
                                                        sels[c]);
                        }
                    }
                }
            }

            if (col >= live_cols)
                continue;
            const projection::u32 swiz_chunk = col_chunk ^ (local_m & 7u);
            const projection::u8 *smem_ptr = s_out + local_m * 256u + swiz_chunk * 16u + col_half;
            if (full4) {
                const uint2 sh_raw = *reinterpret_cast<const uint2 *>(smem_ptr);
                const float2 sh01 = Act::unpack2(sh_raw.x);
                const float2 sh23 = Act::unpack2(sh_raw.y);
                projection::routed_join_quad(
                    out.offset((projection::u64)m * out_stride), base, SEISMIC_DIM_H, n,
                    make_float4(sels[0], sels[1], sels[2], sels[3]),
                    make_float4(sh01.x * coeff, sh01.y * coeff, sh23.x * coeff, sh23.y * coeff));
            } else {
                const element::Stored<Act> src = element::stored<Act>(smem_ptr);
                for (projection::u32 c = 0u; c < rem; ++c) {
                    projection::routed_join<SEISMIC_DIM_SN, (SEISMIC_DIM_IN != 0)>(
                        out.offset((projection::u64)m * out_stride), residual_row, inject_row, SEISMIC_DIM_H, n + c,
                        sels[c], src.at(c) * coeff);
                }
            }
        }
    }

    __device__ __forceinline__ void operator()(unsigned m, projection::u64 n, float value, float) const {
        const int *__restrict__ inv_row = inverse + m * inverse_stride;
        const float *__restrict__ score_row = scores + m * scores_stride;
        const float coeff = __ldg(&coefficient[m]);
        float selected = 0.0f;
        for (projection::u64 k = 0; k < SEISMIC_DIM_K; ++k) {
            const int pos = __ldg(&inv_row[k]);
            if (pos < 0)
                continue;
            const projection::u32 position = (projection::u32)pos;
            projection::u32 bucket, lane;
            tile_div.divmod(position, bucket, lane);
            const float projected = element::at<Act>(
                expert_output, (projection::u64)bucket * block_stride + (projection::u64)lane * lane_stride + n);
            selected = __fmaf_rn(__ldg(&score_row[k]), projected, selected);
        }
        const float scaled = SEISMIC_DIM_SDS != 0 ? value * down_scale.at(n) : value;
        projection::routed_join<SEISMIC_DIM_SN, (SEISMIC_DIM_IN != 0)>(
            out.offset(m * out_stride), residual + m * residual_stride, inject + m * inject_stride, SEISMIC_DIM_H, n,
            selected, Act::round(scaled) * coeff);
    }
    __device__ __forceinline__ void pair(projection::u32 m, projection::u64 n, float a0, float a1, float, float) const {
        const int *__restrict__ inv_row = inverse + m * inverse_stride;
        const float *__restrict__ score_row = scores + m * scores_stride;
        const float coeff = __ldg(&coefficient[m]);
        float selected0 = 0.0f;
        float selected1 = 0.0f;
        for (projection::u64 k = 0; k < SEISMIC_DIM_K; ++k) {
            const int pos = __ldg(&inv_row[k]);
            if (pos < 0)
                continue;
            const projection::u32 position = (projection::u32)pos;
            projection::u32 bucket, lane;
            tile_div.divmod(position, bucket, lane);
            const projection::u64 base = (projection::u64)bucket * block_stride + (projection::u64)lane * lane_stride + n;
            const projection::u8 *address = expert_output + base * Act::bytes;
            const float2 projected = ((reinterpret_cast<projection::u64>(address) & 3u) == 0u)
                                         ? Act::unpack2(*reinterpret_cast<const projection::u32 *>(address))
                                         : make_float2(element::at<Act>(expert_output, base),
                                                       element::at<Act>(expert_output, base + 1));
            const float score = __ldg(&score_row[k]);
            selected0 = __fmaf_rn(score, projected.x, selected0);
            selected1 = __fmaf_rn(score, projected.y, selected1);
        }
        const float s0 = SEISMIC_DIM_SDS != 0 ? a0 * down_scale.at(n) : a0;
        const float s1 = SEISMIC_DIM_SDS != 0 ? a1 * down_scale.at(n + 1) : a1;
        projection::routed_join_pair<SEISMIC_DIM_SN, (SEISMIC_DIM_IN != 0)>(
            out.offset(m * out_stride), residual + m * residual_stride, inject + m * inject_stride, SEISMIC_DIM_H, n,
            selected0, selected1, Act::round(s0) * coeff, Act::round(s1) * coeff);
    }
};

#if SEISMIC_STATIC_SRHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_STAGED)
#define COMBINE_NORM_SRC SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_STAGED)
#define COMBINE_NORM_STRIDE SEISMIC_DIM_H
#else
#define COMBINE_NORM_SRC SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED)
#define COMBINE_NORM_STRIDE SEISMIC_NORMALIZED_STRIDE_0
#endif

#ifdef SEISMIC_BUFFER_SCRATCH_RHT_PRODUCT
#define COMBINE_RHT_PRODUCT_PTR SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_PRODUCT)
#else
#define COMBINE_RHT_PRODUCT_PTR SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT)
#endif

#define COMBINE_SHARED_EXPAND_SCALED(epi)                                                                          \
    projection::scaling<(SEISMIC_DIM_SGS + SEISMIC_DIM_SUS != 0), (SEISMIC_DIM_SGS > 1),                           \
                        (SEISMIC_DIM_SUS > 1)>::wrap(                                                              \
        (epi),                                                                                                     \
        projection::dense_scale_ref<(SEISMIC_DIM_SGS > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE_SCALE),          \
                                                           SEISMIC_DIM_SGS, SEISMIC_SHARED_GATE_SCALE_STRIDE_0),   \
        projection::dense_scale_ref<(SEISMIC_DIM_SUS > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP_SCALE),            \
                                                           SEISMIC_DIM_SUS, SEISMIC_SHARED_UP_SCALE_STRIDE_0))

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_RHT_STAGE
template <unsigned INT8>
__global__ void routed_combine_rht_stage(SEISMIC_KERNEL_PARAMS) {
    const projection::Plain<Act, projection::AllRows> source{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),
                                                             SEISMIC_NORMALIZED_STRIDE_0, projection::AllRows{}};
    projection::form_gemv_row(projection::with_rht<SEISMIC_STATIC_SRHT>(source), blockIdx.x, SEISMIC_DIM_H,
                              SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_STAGED));
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_STAGE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__global__ void routed_combine_stage(SEISMIC_KERNEL_PARAMS) {
    using Operands = typename projection::GemmOperands<OPERAND>::type;
    if constexpr (GROUPED_S8) {
        const projection::Plain<Act, projection::AllRows> raw{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),
                                                              SEISMIC_NORMALIZED_STRIDE_0, projection::AllRows{}};
        projection::stage_row_s8<EXPAND_ENTRIES, EXPAND_K64>(
            projection::with_rht<SEISMIC_STATIC_SRHT>(raw), blockIdx.x, SEISMIC_DIM_H,
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED),
            reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS)));
    } else {
        const projection::Plain<Act, projection::AllRows> source{COMBINE_NORM_SRC, COMBINE_NORM_STRIDE,
                                                                 projection::AllRows{}};
        projection::materialize_operand_row<Operands>(source, blockIdx.x, SEISMIC_DIM_H,
                                                      SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED));
    }
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_EXPAND
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM, unsigned SPLIT>
__global__ void routed_combine_expand(SEISMIC_KERNEL_PARAMS) {
    constexpr bool S8 = GROUPED_S8;
    constexpr bool FUSED_S8 = S8 && (SEISMIC_STATIC_SRHTD == 0);
    constexpr bool STAGED = S8 || OPERAND == 1;
    using Operands = typename projection::GemmOperands<OPERAND>::type;
    using Shape = typename CombineShape<BM>::type;
    extern __shared__ uint4 dynamic_shared[];
    if (blockIdx.x >= projection::gemm_columns(SEISMIC_DIM_S))
        return;
    if constexpr (SPLIT > 1) {
        const projection::PartialStore<2> epi{
            reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPAND_PARTIALS)), SEISMIC_DIM_M,
            SEISMIC_DIM_S, 0, blockIdx.z};
        projection::gemm_run<Shape, S8, EXPAND_ENTRIES, Operands, EXPAND_K64>(
            reinterpret_cast<projection::u8 *>(dynamic_shared),
            STAGED ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED) : COMBINE_NORM_SRC,
            STAGED ? SEISMIC_DIM_H : COMBINE_NORM_STRIDE, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS),
            (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H, blockIdx.x, SEISMIC_DIM_S,
            KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE)),
            KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP)), epi, blockIdx.z, SPLIT);
    } else if constexpr (FUSED_S8) {
        const auto inner = COMBINE_SHARED_EXPAND_SCALED(
            (projection::Glu<Act, Act>{element::out_over_scratch<Act>(nullptr), SEISMIC_DIM_S, 0}));
        const projection::FusedS8Epi<Act, DOWN_ENTRIES, DOWN_K64, decltype(inner)> epi{
            inner, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),
            reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)), 0ull, SEISMIC_DIM_S};
        projection::gemm_run<Shape, true, EXPAND_ENTRIES, Operands, EXPAND_K64>(
            reinterpret_cast<projection::u8 *>(dynamic_shared), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED),
            SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS), (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H,
            blockIdx.x, SEISMIC_DIM_S, KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE)),
            KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP)), epi);
    } else if constexpr (S8) {
        // SRHTD != 0: emit BF16/F16 activated product for fused RHT256 + S8 quantize.
        const auto epi = COMBINE_SHARED_EXPAND_SCALED((projection::Glu<Act, Act>{
            element::out_over_scratch<Act>(COMBINE_RHT_PRODUCT_PTR), SEISMIC_DIM_S, 0}));
        projection::gemm_run<Shape, true, EXPAND_ENTRIES, Operands, EXPAND_K64>(
            reinterpret_cast<projection::u8 *>(dynamic_shared), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED),
            SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS), (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H,
            blockIdx.x, SEISMIC_DIM_S, KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE)),
            KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP)), epi);
    } else {
        const auto epi = COMBINE_SHARED_EXPAND_SCALED((projection::Glu<typename Operands::Storage, Act>{
            element::out_over_scratch<typename Operands::Storage>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT)),
            SEISMIC_DIM_S, 0}));
        projection::gemm_run<Shape, false, EXPAND_ENTRIES, Operands, false>(
            reinterpret_cast<projection::u8 *>(dynamic_shared),
            STAGED ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED) : COMBINE_NORM_SRC,
            STAGED ? SEISMIC_DIM_H : COMBINE_NORM_STRIDE, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS),
            (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_H, blockIdx.x, SEISMIC_DIM_S,
            KERNEL_W1_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_GATE)),
            KERNEL_W2_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_UP)), epi);
    }
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_EXPAND_FINALIZE
template <unsigned INT8, unsigned OPERAND, unsigned SPLIT>
__global__ void routed_combine_expand_finalize(SEISMIC_KERNEL_PARAMS) {
    using Operands = typename projection::GemmOperands<OPERAND>::type;
    const auto epi = COMBINE_SHARED_EXPAND_SCALED((projection::Glu<typename Operands::Storage, Act>{
        element::out_over_scratch<typename Operands::Storage>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT)),
        SEISMIC_DIM_S, 0}));
    projection::split_finalize<2>(reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPAND_PARTIALS)),
                                  SPLIT, SEISMIC_DIM_M, SEISMIC_DIM_S, epi);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_RHT_PRODUCT
template <unsigned INT8>
__global__ void routed_combine_rht_product(SEISMIC_KERNEL_PARAMS) {
    const projection::u64 row = (projection::u64)blockIdx.x * 8u + (threadIdx.x >> 5u);
    if (row >= SEISMIC_DIM_M)
        return;
    const projection::u32 lane = threadIdx.x & 31u;
    projection::u8 *const ptr = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT) + row * SEISMIC_DIM_S * Act::bytes;
    const element::Stored<Act> src = element::stored<Act>(ptr);
    const element::Out<Act> dst = element::out_over_scratch<Act>(ptr);
    for (projection::u64 block = 0ull; block < SEISMIC_DIM_S; block += 256ull) {
        const projection::u64 base = block + (projection::u64)lane * 8ull;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v[j] = src.at(base + (projection::u64)j);
        rht::fwht_256_warp_mode<SEISMIC_STATIC_SRHTD>(v, lane);
        dst.template put_span<8>(base, v);
    }
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_RHT_QUANTIZE
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned SPLIT>
__global__ void routed_combine_rht_quantize(SEISMIC_KERNEL_PARAMS) {
    const projection::u64 row = (projection::u64)blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= SEISMIC_DIM_M)
        return;
    routed::rht_quantize_row_s8_warp<Act, DOWN_ENTRIES, DOWN_K64>(
        COMBINE_RHT_PRODUCT_PTR + row * SEISMIC_DIM_S * Act::bytes, (projection::u32)row, SEISMIC_DIM_S,
        SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),
        reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)),
        [](float (&v)[8], projection::u64, unsigned int lane) {
            rht::fwht_256_warp_mode<SEISMIC_STATIC_SRHTD>(v, lane);
        });
}
#endif

// Each product row's s8 row and groups, the int8 down GEMM's operands (a
// launch of INT8 = 1 and SPLIT > 1 alone; SPLIT == 1 quantizes in `expand`'s
// fused epilogue, or `routed_combine_rht_quantize` when `SRHTD != 0`, 8 rows
// per 256-thread block, 1 warp/row).
#ifdef SEISMIC_FORMING_ROUTED_COMBINE_QUANTIZE
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned SPLIT>
__global__ void routed_combine_quantize(SEISMIC_KERNEL_PARAMS) {
    const projection::u64 row = (projection::u64)blockIdx.x * 8u + (threadIdx.x >> 5);
    if (row >= SEISMIC_DIM_M)
        return;
    if constexpr (SEISMIC_STATIC_SRHTD != 0) {
        routed::rht_quantize_row_s8_warp<Act, DOWN_ENTRIES, DOWN_K64>(
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT) + row * SEISMIC_DIM_S * Act::bytes, (projection::u32)row,
            SEISMIC_DIM_S, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),
            reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)),
            [](float (&v)[8], projection::u64, unsigned int lane) {
                rht::fwht_256_warp_mode<SEISMIC_STATIC_SRHTD>(v, lane);
            });
    } else {
        projection::stage_row_s8_warp<DOWN_ENTRIES, DOWN_K64>(
            projection::Plain<Act, projection::AllRows>{SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT), SEISMIC_DIM_S,
                                                        projection::AllRows{}},
            (projection::u32)row, SEISMIC_DIM_S, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),
            reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)));
    }
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_COMBINE_DOWN
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM>
__global__ void routed_combine_down(SEISMIC_KERNEL_PARAMS) {
    constexpr bool S8 = GROUPED_S8;
    using Operands = typename projection::GemmOperands<OPERAND>::type;
    using Shape = typename CombineShape<BM>::type;
    extern __shared__ uint4 dynamic_shared[];
    if (blockIdx.x >= projection::gemm_columns(SEISMIC_DIM_H))
        return;
    const CombineEpi epi{SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0,
                         reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_RESIDUAL)), SEISMIC_RESIDUAL_STRIDE_0,
                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_OUTPUT), FastDiv32::make((projection::u32)SEISMIC_DIM_T),
                         SEISMIC_EXPERT_OUTPUT_STRIDE_0, SEISMIC_EXPERT_OUTPUT_STRIDE_1,
                         reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE)), SEISMIC_INVERSE_STRIDE_0,
                         reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCORES)), SEISMIC_SCORES_STRIDE_0,
                         reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_COEFFICIENT)),
                         reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INJECT)), SEISMIC_INJECT_STRIDE_0,
                         projection::dense_scale_ref<(SEISMIC_DIM_SDS > 1)>(
                             SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN_SCALE), SEISMIC_DIM_SDS,
                             SEISMIC_SHARED_DOWN_SCALE_STRIDE_0)};
    projection::gemm_run<Shape, S8, DOWN_ENTRIES, Operands, DOWN_K64>(reinterpret_cast<projection::u8 *>(dynamic_shared),
                             S8 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES) : SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT),
                             SEISMIC_DIM_S, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS),
                             (unsigned)SEISMIC_DIM_M, SEISMIC_DIM_S, blockIdx.x, SEISMIC_DIM_H,
                             KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN)), projection::NoWeight{}, epi);
}
#endif
