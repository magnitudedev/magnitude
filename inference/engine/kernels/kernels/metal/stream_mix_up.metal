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

#if defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_PAIR)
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
                current.load(w, w, at, sub);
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
                    next.load(w, w, at, local + LANES);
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
