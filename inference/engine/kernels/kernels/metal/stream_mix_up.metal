// stream_mix_up: the low-rank rows through `up`, each output column the gate
// of its stream's column, publishing the per-stream partials (`Mix`): the
// `dense` projection (single) over the rows as given.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_UP_WEIGHT
#include "lib/core/streams.h"
#include "lib/projection/projection.h"
#include "lib/projection/packing.h"
#include "lib/projection/operator.h"
#if defined(SEISMIC_FORMING_STREAM_MIX_UP_GEMV) || defined(SEISMIC_FORMING_STREAM_MIX_UP_GEMV_ROWS) \
    || defined(SEISMIC_FORMING_STREAM_MIX_UP_GEMV_PAIR) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED) \
    || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_PAIR)
#include "lib/projection/gemv.h"
#endif

typedef activation::Act activation_element;
typedef ELEMENT_OF(SEISMIC_NORM) norm_element;
// The up weight takes no NVFP4 operands (the entry's contract): every form
// reads the rows as given.
constant constexpr int OPERAND_RECIPE = projection::OperandRecipe<packets::W0_OPERAND_RECIPE>::RECIPE;
typedef projection::operands<OPERAND_RECIPE> Operands;

#ifdef SEISMIC_BUFFER_SCRATCH_PER_STREAM
#define PER_STREAM_PARAM device uchar *per_stream [[buffer(SEISMIC_BUFFER_SCRATCH_PER_STREAM)]],
#else
#define PER_STREAM_PARAM
#endif
#if defined(SEISMIC_BUFFER_SCRATCH_PER_STREAM) && (SEISMIC_STATIC_S > 1)
#define MIX_UP_OUT_PTR element::out_over_scratch<element::F32>(per_stream)
#define MIX_UP_OUT_STRIDE_0 ulong(SEISMIC_DIM_S * SEISMIC_DIM_H)
#define MIX_UP_OUT_STRIDE_1 1ul
#else
#define MIX_UP_OUT_PTR element::Out<element::F32>(result_cells)
#define MIX_UP_OUT_STRIDE_0 SEISMIC_RESULT_0_STRIDE_0
#define MIX_UP_OUT_STRIDE_1 SEISMIC_RESULT_0_STRIDE_1
#endif

#ifdef SEISMIC_BUFFER_SCRATCH_RHT_STAGED
#define RHT_STAGED_PARAM device uchar *rht_staged [[buffer(SEISMIC_BUFFER_SCRATCH_RHT_STAGED)]],
#else
#define RHT_STAGED_PARAM
#endif

#define PROJECTION_ARGUMENTS                                                            \
    device const uchar *low [[buffer(SEISMIC_BUFFER_LOW)]],                             \
    device const uchar *up_weight [[buffer(SEISMIC_BUFFER_UP_WEIGHT)]],                 \
    device const float *hidden [[buffer(SEISMIC_BUFFER_HIDDEN)]],                       \
    device const float *inverse [[buffer(SEISMIC_BUFFER_INVERSE)]],                     \
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],                           \
    device const float *up_scale [[buffer(SEISMIC_BUFFER_UP_SCALE)]],                   \
    SEISMIC_RESULT_0_PARAM(result_cells),                                               \
    device float *partials [[buffer(SEISMIC_BUFFER_SCRATCH_PARTIALS)]],                 \
    device float *small_partials [[buffer(SEISMIC_BUFFER_SCRATCH_SMALL_PARTIALS)]],     \
    device uchar *fragments [[buffer(SEISMIC_BUFFER_SCRATCH_FRAGMENTS)]],               \
    device float *operand [[buffer(SEISMIC_BUFFER_SCRATCH_OPERAND)]],                   \
    device half *operand_factors [[buffer(SEISMIC_BUFFER_SCRATCH_OPERAND_FACTORS)]],    \
    device half *up_factors [[buffer(SEISMIC_BUFFER_SCRATCH_UP_FACTORS)]],              \
    device float *operand_scales [[buffer(SEISMIC_BUFFER_SCRATCH_OPERAND_SCALES)]],     \
    device float *up_scales [[buffer(SEISMIC_BUFFER_SCRATCH_UP_SCALES)]],               \
    PER_STREAM_PARAM                                                                    \
    RHT_STAGED_PARAM                                                                    \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]]

#if defined(SEISMIC_BUFFER_SCRATCH_RHT_STAGED) && (SEISMIC_STATIC_RHT != 0)
#define MIX_UP_IN_DEF                                                                   \
    const projection::Plain<activation_element, projection::AllRows> in{rht_staged, k, 1, k, {}}
#else
#define MIX_UP_IN_DEF const auto in = raw
#endif

// `raw` is the low-rank rows as given; `in` is `rht_staged` when staged for
// batch/GEMM with RHT != 0, else `raw`.
#define PROJECTION_OPERANDS(group)                                                      \
    const uint m = uint(SEISMIC_DIM_M), n = uint(SEISMIC_DIM_S * SEISMIC_DIM_H), k = uint(SEISMIC_DIM_LR); \
    const projection::Plain<activation_element, projection::AllRows> raw{low, SEISMIC_LOW_STRIDE_0, \
        SEISMIC_LOW_STRIDE_1, k, {}};                                                   \
    MIX_UP_IN_DEF;                                                                      \
    const auto out = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_US > 1), false>::wrap( \
        projection::Mix<norm_element>{                                                  \
            MIX_UP_OUT_PTR,                                                             \
            MIX_UP_OUT_STRIDE_0,                                                        \
            MIX_UP_OUT_STRIDE_1,                                                        \
            hidden, SEISMIC_HIDDEN_STRIDE_0, SEISMIC_HIDDEN_STRIDE_2,                   \
            inverse, SEISMIC_INVERSE_STRIDE_0, SEISMIC_INVERSE_STRIDE_1, norm,          \
            SEISMIC_NORM_STRIDE_1, uint(SEISMIC_DIM_H), float(SEISMIC_DIM_S)},          \
        projection::dense_scale_ref<(SEISMIC_DIM_US > 1)>(up_scale, SEISMIC_DIM_US,     \
            SEISMIC_UP_SCALE_STRIDE_0),                                                 \
        projection::ScaleRef<false>{1.0f});                                             \
    projection::Weights<packets::W0> w{{up_weight, KERNEL_W0_LAYOUT(k), k}}

#define PROJECTION_GROUPS 1
#define PROJECTION_GEMV_INPUT(x) const auto x = projection::with_rht<uint(SEISMIC_STATIC_RHT)>(raw)
#define PROJECTION_FACTORS up_factors
#define PROJECTION_SCALES up_scales
#define PROJECTION_BOUNDS                                                               \
    constexpr uint BOUNDS = 0;                                                          \
    const projection::packing_bounds<BOUNDS> bounds{{}}

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_RHT_STAGE
template <uint MATRIX_FROM>
kernel void stream_mix_up_rht_stage(PROJECTION_ARGUMENTS,
    uint row [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    const uint k = uint(SEISMIC_DIM_LR);
    const projection::Plain<activation_element, projection::AllRows> raw{
        low, SEISMIC_LOW_STRIDE_0, SEISMIC_LOW_STRIDE_1, k, {}};
    projection::device_normalize_with<256, projection::RowOrder<activation_element>>(
        projection::with_rht<uint(SEISMIC_STATIC_RHT)>(raw), row, 0u, 0.0f, rht_staged, k, thread_index);
}
#endif

// The `dense` projection's launches (`lib/projection/operator.h`).
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMV
template <uint MATRIX_FROM, uint LANES, uint TILED, uint STAGE, uint ROWS>
kernel void stream_mix_up_gemv(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SINGLE_GEMV(ONE, TILED);
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMV_PAIR
template <uint MATRIX_FROM, uint LANES, uint TILED, uint STAGE, uint ROWS>
kernel void stream_mix_up_gemv_pair(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SINGLE_GEMV(PAIR, TILED);
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMV_ROWS
template <uint MATRIX_FROM, uint LANES, uint TILED, uint STAGE, uint ROWS>
kernel void stream_mix_up_gemv_rows(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SINGLE_GEMV(SEVERAL, TILED);
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_BATCH
template <uint MATRIX_FROM, uint BATCH_ROWS, uint BATCH_PARTS>
kernel void stream_mix_up_batch(PROJECTION_ARGUMENTS, PROJECTION_ROW_ARGUMENTS) {
    PROJECTION_SINGLE_BATCH;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMM_SMALL
kernel void stream_mix_up_gemm_small(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SINGLE_GEMM_SMALL;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_REDUCE_SMALL
kernel void stream_mix_up_reduce_small(PROJECTION_ARGUMENTS, PROJECTION_ITEM_ARGUMENTS) {
    PROJECTION_SINGLE_REDUCE_SMALL;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMM
template <uint TILE_M, uint TILE_N>
kernel void stream_mix_up_gemm(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SINGLE_GEMM(uint(SEISMIC_RUNTIME_SPLIT));
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_REDUCE
kernel void stream_mix_up_reduce(PROJECTION_ARGUMENTS, PROJECTION_ITEM_ARGUMENTS) {
    PROJECTION_SINGLE_REDUCE(uint(SEISMIC_RUNTIME_SPLIT));
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_RELAYOUT
kernel void stream_mix_up_relayout(PROJECTION_ARGUMENTS, PROJECTION_ITEM_ARGUMENTS) {
    PROJECTION_SINGLE_RELAYOUT;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_TALL
template <uint TALL_M, uint TALL_K, uint STAGERS>
kernel void stream_mix_up_tall(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SINGLE_TALL;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_QUANTIZE
kernel void stream_mix_up_quantize(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SINGLE_QUANTIZE;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COEFFICIENTS
kernel void stream_mix_up_coefficients(PROJECTION_ARGUMENTS, PROJECTION_ITEM_ARGUMENTS) {
    PROJECTION_SINGLE_COEFFICIENTS;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_INT8
template <uint INT8_TILE>
kernel void stream_mix_up_int8(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SINGLE_INT8;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_PACK
template <uint RESIDUE>
kernel void stream_mix_up_pack(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SINGLE_PACK;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_PACK_COEFFICIENTS
kernel void stream_mix_up_pack_coefficients(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SINGLE_PACK_COEFFICIENTS;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_PACKED
template <uint RESIDUE, uint PACK_TOKENS, uint WEIGHTS_AHEAD>
kernel void stream_mix_up_packed(PROJECTION_ARGUMENTS, PROJECTION_THREADGROUP_ARGUMENTS) {
    PROJECTION_SINGLE_PACKED;
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_UNPACKED
kernel void stream_mix_up_unpacked(PROJECTION_ARGUMENTS, PROJECTION_TILE_ARGUMENTS) {
    PROJECTION_SINGLE_UNPACKED;
}
#endif

#if defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_PAIR) \
    || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_ROWS) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_BATCH)
#define MIX_UP_COLLAPSED_PORTS                                                  \
    device const uchar *low [[buffer(SEISMIC_BUFFER_LOW)]],                     \
    device const uchar *up_weight [[buffer(SEISMIC_BUFFER_UP_WEIGHT)]],         \
    device const float *hidden [[buffer(SEISMIC_BUFFER_HIDDEN)]],               \
    device const float *inverse [[buffer(SEISMIC_BUFFER_INVERSE)]],             \
    device const uchar *norm [[buffer(SEISMIC_BUFFER_NORM)]],                   \
    device const float *up_scale [[buffer(SEISMIC_BUFFER_UP_SCALE)]],           \
    SEISMIC_RESULT_0_PARAM(result_cells),                                       \
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],             \
    threadgroup uchar *shared [[threadgroup(0)]],                               \
    uint2 group [[threadgroup_position_in_grid]],                               \
    uint sg [[simdgroup_index_in_threadgroup]],                                 \
    uint lane [[thread_index_in_simdgroup]]
#endif

#if defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_PAIR)
template <uint MAXM>
static inline void mix_up_collapsed(device const uchar *low, device const uchar *up_weight,
    device const float *hidden, device const float *inverse, device const uchar *norm,
    device const float *up_scale, SEISMIC_RESULT_0_PARAM(result_cells), constant ulong *seismic_words,
    threadgroup uchar *shared, uint2 group, uint sg, uint lane) {
    constexpr uint S = uint(SEISMIC_DIM_S);
    constexpr uint S_SG = S <= 4u ? S : 4u;
    constexpr bool MULTI_PASS = S > 4u;
    constexpr uint H = uint(SEISMIC_DIM_H);
    constexpr uint LR = uint(SEISMIC_DIM_LR);
    constexpr uint PACKETS = LR / 32u;
    constexpr uint LANES = 8u;
    constexpr uint ROWS = 2u;
    const uint m = uint(SEISMIC_DIM_M);
    const uint h0 = group.x * 8u;
    const uint tid = sg * 32u + lane;
    const uint threads = S_SG * 32u;

    threadgroup uint4 *words = reinterpret_cast<threadgroup uint4 *>(shared);
    threadgroup float *smem_inv = reinterpret_cast<threadgroup float *>(shared + ulong(MAXM) * ulong(LR) * 2ul);
    threadgroup float *smem_partial = smem_inv + MAXM * S;
    threadgroup float *smem_out = smem_partial + S_SG * MAXM * 8u;

    const projection::Plain<activation_element, projection::AllRows> raw{
        low, SEISMIC_LOW_STRIDE_0, SEISMIC_LOW_STRIDE_1, LR, {}};
    projection::gemv_stage<MAXM>(projection::with_rht<uint(SEISMIC_STATIC_RHT)>(raw), m, 0u, PACKETS, words, tid, threads);
    for (uint idx = tid; idx < m * S; idx += threads) {
        const uint mi = idx / S;
        const uint si = idx % S;
        smem_inv[idx] = inverse[ulong(mi) * SEISMIC_INVERSE_STRIDE_0 + ulong(si) * SEISMIC_INVERSE_STRIDE_1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const projection::Weights<packets::W0> w{{up_weight, KERNEL_W0_LAYOUT(LR), LR}};
    const uint lg = lane / LANES;
    const uint sub = lane % LANES;
    const uint col0 = lg * ROWS;
    const uint total_rows = S * H;
    const element::Out<element::F32> out(result_cells);

    for (uint s_base = 0u; s_base < S; s_base += S_SG) {
        const uint s = s_base + sg;
        const bool active_stream = s < S;
        if (active_stream) {
            const uint first_row = s * H + h0 + col0;
            projection::gemv_rows<packets::W0, packets::W0, false, ROWS, false> at;
            at.locate(w, w, first_row, total_rows);
            projection::gemv_packets<packets::W0, packets::W0, false, ROWS> current;
            if (sub < PACKETS)
                current.load_simd(w, w, at, sub, sub);
            float acc[ROWS][MAXM], acc2[ROWS][MAXM];
            PROJECTION_UNROLL
            for (uint r = 0u; r < ROWS; ++r) {
                PROJECTION_UNROLL
                for (uint mi = 0u; mi < MAXM; ++mi)
                    acc[r][mi] = acc2[r][mi] = 0.0f;
            }
            for (uint local = sub; local < PACKETS; local += LANES) {
                projection::gemv_packets<packets::W0, packets::W0, false, ROWS> next;
                if (local + LANES < PACKETS)
                    next.load_simd(w, w, at, local + LANES, sub);
                projection::gemv_accumulate<packets::W0, packets::W0, false, ROWS, MAXM, activation_element>(
                    acc, acc2, current, local, PACKETS, words);
                current = next;
            }
            const auto scale_ref = projection::dense_scale_ref<(SEISMIC_DIM_US > 1)>(
                up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0);
            PROJECTION_UNROLL
            for (uint r = 0u; r < ROWS; ++r) {
                const uint col = col0 + r;
                const ulong h_col = ulong(h0 + col);
                const float nv =
                    element::at<norm_element>(norm, ulong(s) * SEISMIC_NORM_STRIDE_0 + h_col * SEISMIC_NORM_STRIDE_1);
                PROJECTION_UNROLL
                for (uint mi = 0u; mi < MAXM; ++mi) {
                    if (mi < m) {
                        float total = projection::gemv_group_sum<LANES>(acc[r][mi]);
                        if (sub == (r * MAXM + mi) % LANES) {
                            if constexpr (SEISMIC_DIM_US != 0)
                                total *= scale_ref.at(s * H + h0 + col);
                            const float xv = hidden[ulong(mi) * SEISMIC_HIDDEN_STRIDE_0
                                + ulong(s) * SEISMIC_HIDDEN_STRIDE_1 + h_col * SEISMIC_HIDDEN_STRIDE_2];
                            const float normalized = xv * smem_inv[mi * S + s] * nv;
                            const float gate = 1.0f / (1.0f + metal::exp(-total));
                            smem_partial[(sg * MAXM + mi) * 8u + col] = gate * normalized / float(S);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active_s = (S - s_base) < S_SG ? (S - s_base) : S_SG;
        const bool last_pass = s_base + S_SG >= S;
        for (uint idx = tid; idx < m * 8u; idx += threads) {
            const uint mi = idx >> 3u;
            const uint c = idx & 7u;
            float sum = (MULTI_PASS && s_base > 0u) ? smem_out[mi * 8u + c] : 0.0f;
            PROJECTION_UNROLL
            for (uint ws = 0u; ws < S_SG; ++ws) {
                if (ws < active_s)
                    sum += smem_partial[(ws * MAXM + mi) * 8u + c];
            }
            if (last_pass) {
                out.put(ulong(mi) * SEISMIC_RESULT_0_STRIDE_0 + ulong(h0 + c) * SEISMIC_RESULT_0_STRIDE_1, sum);
            } else if constexpr (MULTI_PASS) {
                smem_out[mi * 8u + c] = sum;
            }
        }
        if (!last_pass)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

#if defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_ROWS) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_BATCH)
static inline void mix_up_collapsed_batch(device const uchar *low, device const uchar *up_weight,
    device const float *hidden, device const float *inverse, device const uchar *norm,
    device const float *up_scale, SEISMIC_RESULT_0_PARAM(result_cells), constant ulong *seismic_words,
    threadgroup uchar *shared, uint2 group, uint sg, uint lane) {
#if SEISMIC_HAS_TENSOR_OPS
    if constexpr (packets::trellis_grid<packets::W0>::value != 0u) {
        typedef activation_element::native E;
        constexpr bool USE_BF16_LEFT = metal::is_same<E, bfloat>::value && packets::trellis_bf16_exact<packets::W0>::value;
        typedef metal::conditional_t<USE_BF16_LEFT, bfloat, half> LeftE;
        constexpr bool USE_TGEM_LUT = packets::trellis_planes<packets::W0>::value >= 2u;
        constexpr uint S = uint(SEISMIC_DIM_S);
        constexpr uint S_SG = S <= 4u ? S : 4u;
        constexpr bool MULTI_PASS = S > 4u;
        constexpr uint H = uint(SEISMIC_DIM_H);
        constexpr uint LR = uint(SEISMIC_DIM_LR);
        constexpr uint RHT_MODE = uint(SEISMIC_STATIC_RHT);
        constexpr uint chunk = 256u;
        constexpr uint a_pitch = chunk + 8u;
        constexpr uint stage_bytes = 8u * a_pitch * 2u; // 4224 B
        const uint m = uint(SEISMIC_DIM_M);
        const uint h0 = group.x * 16u;
        const uint tid = sg * 32u + lane;
        const uint threads = S_SG * 32u;

        threadgroup uint *tgem_lut = reinterpret_cast<threadgroup uint *>(shared);
        threadgroup uchar *base_shared = shared + (USE_TGEM_LUT ? 4096u : 0u);
        if constexpr (USE_TGEM_LUT)
            packets::trellis_stage_lut<packets::W0>(tgem_lut, tid, threads);
        threadgroup E *staged_a = reinterpret_cast<threadgroup E *>(base_shared);
        threadgroup float *smem_inv = reinterpret_cast<threadgroup float *>(base_shared + stage_bytes);
        threadgroup float *smem_out = smem_inv + 8u * S;

        for (uint idx = tid; idx < m * S; idx += threads) {
            const uint mi = idx / S;
            const uint si = idx % S;
            smem_inv[idx] = inverse[ulong(mi) * SEISMIC_INVERSE_STRIDE_0 + ulong(si) * SEISMIC_INVERSE_STRIDE_1];
        }

        typedef metal::extents<int32_t, 32, 8> right_extents;
        typedef metal::tensor<threadgroup E, right_extents, metal::tensor_inline> right_tensor;
        typedef mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
            metal::execution_simdgroup> operation;
        typedef mpp::tensor_ops::matmul2d<
            mpp::tensor_ops::matmul2d_descriptor(16, 8, 32, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
            metal::execution_simdgroup> mul_operation;
        operation op;
        mul_operation mul_op;
        typedef decltype(op.template get_left_input_cooperative_tensor<LeftE, E, float>()) left_t;
        typedef decltype(op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
            right_tensor, float>()) destination;

        const uint r = ((lane >> 1u) & 3u) + ((lane >> 4u) & 1u) * 4u;
        const uint q = (lane & 1u) + ((lane >> 3u) & 1u) * 2u;
        const projection::Plain<activation_element, projection::AllRows> raw{
            low, SEISMIC_LOW_STRIDE_0, SEISMIC_LOW_STRIDE_1, LR, {}};
        const projection::Weights<packets::W0> w{{up_weight, KERNEL_W0_LAYOUT(LR), LR}};
        const auto scale_ref = projection::dense_scale_ref<(SEISMIC_DIM_US > 1)>(
            up_scale, SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0);
        const element::Out<element::F32> out(result_cells);

        for (uint s_base = 0u; s_base < S; s_base += S_SG) {
            const uint s = s_base + sg;
            const bool active_stream = (s < S) && (h0 < H);
            const uint n0 = min(s * H + h0 + r, S * H - 1u);
            const uint n1 = min(s * H + h0 + r + 8u, S * H - 1u);
            const typename projection::Weights<packets::W0>::located a_at0 = w.locate(n0);
            const typename projection::Weights<packets::W0>::located a_at1 = w.locate(n1);

            destination acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
                right_tensor, float>();
            destination partial = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<left_t>,
                right_tensor, float>();
            PROJECTION_UNROLL
            for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                if (acc.is_valid_element(e))
                    acc[e] = 0.0f;
            }
            typename packets::TrellisReg16x32<packets::W0>::state a_run;

            for (uint c0 = 0u; c0 < LR; c0 += chunk) {
                const uint packets = min(chunk, LR - c0) >> 5u;
                const uint p0 = c0 >> 5u;
                typename packets::TrellisReg16x32<packets::W0>::packet a, a_next;
                if (active_stream)
                    a = packets::TrellisReg16x32<packets::W0>::load(a_at0, a_at1, p0, q, c0 == 0u, a_run);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint stage_rows = (c0 > 0u) ? m : 8u;
                if constexpr (RHT_MODE != 0u) {
                    const uint blocks = packets >> 3u;
                    for (uint mb = sg; mb < stage_rows * blocks; mb += S_SG) {
                        const uint mi = mb / blocks;
                        const uint blk = mb - mi * blocks;
                        const uint col = (blk << 8u) + (lane << 3u);
                        float4 even = float4(0.0f), odd = float4(0.0f);
                        if (mi < m) {
                            raw.load8(mi, c0 + col, 0.0f, even, odd);
                            float v[8] = {even.x, odd.x, even.y, odd.y, even.z, odd.z, even.w, odd.w};
                            rht::fwht_256_simdgroup_mode<RHT_MODE>(v, lane);
                            even = float4(activation_element::round(v[0]), activation_element::round(v[2]),
                                activation_element::round(v[4]), activation_element::round(v[6]));
                            odd = float4(activation_element::round(v[1]), activation_element::round(v[3]),
                                activation_element::round(v[5]), activation_element::round(v[7]));
                        }
                        threadgroup vec<E, 4> *dst =
                            reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + mi * a_pitch + col);
                        dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                        dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
                    }
                } else {
                    for (uint item = tid; item < stage_rows * 4u * packets; item += threads) {
                        const uint mi = item / (4u * packets), g = item % (4u * packets);
                        float4 even = float4(0.0f), odd = float4(0.0f);
                        if (mi < m)
                            raw.load8(mi, c0 + 8u * g, 0.0f, even, odd);
                        threadgroup vec<E, 4> *dst =
                            reinterpret_cast<threadgroup vec<E, 4> *>(staged_a + mi * a_pitch + 8u * g);
                        dst[0] = vec<E, 4>(E(even.x), E(odd.x), E(even.y), E(odd.y));
                        dst[1] = vec<E, 4>(E(even.z), E(odd.z), E(even.w), E(odd.w));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!active_stream)
                    continue;
                for (uint local = 0u; local < packets; ++local) {
                    if (local + 1u < packets)
                        a_next = packets::TrellisReg16x32<packets::W0>::load(a_at0, a_at1, p0 + local + 1u, q, false, a_run);
                    right_tensor right_tile(staged_a + 32u * local, right_extents(),
                        metal::array<int32_t, 2>{1, int32_t(a_pitch)});
                    const uint p_cur = p0 + local;
                    const bool sb_start = ((p_cur & 7u) == 0u) || (c0 == 0u && local == 0u);
                    const bool sb_end = ((p_cur & 7u) == 7u) || (c0 + 32u * (local + 1u) >= LR);
                    left_t left = op.template get_left_input_cooperative_tensor<LeftE, E, float>();
                    vec<LeftE, 4> r0_lo, r0_hi, r1_lo, r1_hi;
                    if constexpr (USE_TGEM_LUT)
                        packets::TrellisReg16x32<packets::W0>::template decode_rows_tgem<LeftE>(
                            a, q, tgem_lut, r0_lo, r0_hi, r1_lo, r1_hi);
                    else
                        packets::TrellisReg16x32<packets::W0>::template decode_rows<LeftE>(
                            a, q, r0_lo, r0_hi, r1_lo, r1_hi);
                    left[0] = r0_lo.x;  left[1] = r0_lo.y;  left[2] = r0_lo.z;  left[3] = r0_lo.w;
                    left[4] = r1_lo.x;  left[5] = r1_lo.y;  left[6] = r1_lo.z;  left[7] = r1_lo.w;
                    left[8] = r0_hi.x;  left[9] = r0_hi.y;  left[10] = r0_hi.z; left[11] = r0_hi.w;
                    left[12] = r1_hi.x; left[13] = r1_hi.y; left[14] = r1_hi.z; left[15] = r1_hi.w;
                    if (sb_start)
                        mul_op.run(left, right_tile, partial);
                    else
                        op.run(left, right_tile, partial);
                    if (sb_end) {
                        float s0, s1;
                        packets::TrellisReg16x32<packets::W0>::scales(a, q, s0, s1);
                        PROJECTION_UNROLL
                        for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                            if (acc.is_valid_element(e)) {
                                const uint n_loc = uint(acc.get_multidimensional_index(e)[1]);
                                acc[e] = metal::fma(partial[e], (n_loc < 8u) ? s0 : s1, acc[e]);
                            }
                        }
                    }
                    a = a_next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *smem_partial = reinterpret_cast<threadgroup float *>(staged_a);
            if (active_stream) {
                PROJECTION_UNROLL
                for (uint16_t e = 0; e < acc.get_capacity(); ++e) {
                    if (!acc.is_valid_element(e))
                        continue;
                    auto idx = acc.get_multidimensional_index(e);
                    const uint mi = uint(idx[0]), col = uint(idx[1]);
                    if (mi < m && h0 + col < H) {
                        float total = acc[e];
                        if constexpr (SEISMIC_DIM_US != 0)
                            total *= scale_ref.at(s * H + h0 + col);
                        const ulong h_col = ulong(h0 + col);
                        const float nv = element::at<norm_element>(norm,
                            ulong(s) * SEISMIC_NORM_STRIDE_0 + h_col * SEISMIC_NORM_STRIDE_1);
                        const float xv = hidden[ulong(mi) * SEISMIC_HIDDEN_STRIDE_0
                            + ulong(s) * SEISMIC_HIDDEN_STRIDE_1 + h_col * SEISMIC_HIDDEN_STRIDE_2];
                        const float normalized = xv * smem_inv[mi * S + s] * nv;
                        const float gate = 1.0f / (1.0f + metal::exp(-total));
                        smem_partial[(sg * 8u + mi) * 16u + col] = gate * normalized / float(S);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint active_s = (S - s_base) < S_SG ? (S - s_base) : S_SG;
            const bool last_pass = s_base + S_SG >= S;
            for (uint idx = tid; idx < m * 16u; idx += threads) {
                const uint mi = idx >> 4u;
                const uint c = idx & 15u;
                float sum = (MULTI_PASS && s_base > 0u) ? smem_out[mi * 16u + c] : 0.0f;
                PROJECTION_UNROLL
                for (uint ws = 0u; ws < S_SG; ++ws) {
                    if (ws < active_s)
                        sum += smem_partial[(ws * 8u + mi) * 16u + c];
                }
                if (last_pass) {
                    out.put(ulong(mi) * SEISMIC_RESULT_0_STRIDE_0 + ulong(h0 + c) * SEISMIC_RESULT_0_STRIDE_1, sum);
                } else if constexpr (MULTI_PASS) {
                    smem_out[mi * 16u + c] = sum;
                }
            }
            if (!last_pass)
                threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED
template <uint MATRIX_FROM>
kernel void stream_mix_up_collapsed(MIX_UP_COLLAPSED_PORTS) {
    mix_up_collapsed<1u>(low, up_weight, hidden, inverse, norm, up_scale, result_cells, seismic_words, shared, group, sg, lane);
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_PAIR
template <uint MATRIX_FROM>
kernel void stream_mix_up_collapsed_pair(MIX_UP_COLLAPSED_PORTS) {
    mix_up_collapsed<2u>(low, up_weight, hidden, inverse, norm, up_scale, result_cells, seismic_words, shared, group, sg, lane);
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_ROWS
template <uint MATRIX_FROM>
kernel void stream_mix_up_collapsed_rows(MIX_UP_COLLAPSED_PORTS) {
    mix_up_collapsed_batch(low, up_weight, hidden, inverse, norm, up_scale, result_cells, seismic_words, shared, group, sg, lane);
}
#endif
#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_BATCH
template <uint MATRIX_FROM>
kernel void stream_mix_up_collapsed_batch(MIX_UP_COLLAPSED_PORTS) {
    mix_up_collapsed_batch(low, up_weight, hidden, inverse, norm, up_scale, result_cells, seismic_words, shared, group, sg, lane);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSE
template <uint MATRIX_FROM>
kernel void stream_mix_up_collapse(
    device const float *per_stream [[buffer(SEISMIC_BUFFER_SCRATCH_PER_STREAM)]],
    SEISMIC_RESULT_0_PARAM(result_cells),
    constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint2 groups [[threadgroups_per_grid]],
    uint2 threads [[threads_per_threadgroup]]) {
    constexpr uint STREAMS = uint(SEISMIC_DIM_S);
    const ulong h = SEISMIC_DIM_H;
    float ones[STREAMS];
    for (uint s = 0; s < STREAMS; ++s)
        ones[s] = 1.0f;
    for (ulong row = group.y; row < SEISMIC_DIM_M; row += groups.y) {
        const element::Out<element::F32> out =
            element::Out<element::F32>(result_cells).offset(row * SEISMIC_RESULT_0_STRIDE_0);
        streams::collapse<STREAMS>(per_stream + row * ulong(STREAMS) * h, h, 1ul, ones, out, SEISMIC_RESULT_0_STRIDE_1,
            uint(h), group.x * threads.x + thread_index, groups.x * threads.x);
    }
}
#endif
