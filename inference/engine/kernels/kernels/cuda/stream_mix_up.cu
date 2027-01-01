// stream_mix_up: the low-rank rows (read in place) through `up`, each output
// column the gate of its stream's column, publishing the per-stream
// partials (`Mix`): the forms of the `dense` projection
// (`lib/projection/operator.cuh`).
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_UP_WEIGHT
#include "lib/projection/operator.cuh"
#include "lib/core/streams.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

// The low-rank rows, read in place (or from `rht_staged` when RHT != 0 on
// non-collapsed paths; the up weight takes no NVFP4 operands).
using Pro = projection::Plain<ELEMENT_OF(SEISMIC_ELEMENT_A), projection::AllRows>;
using BaseEpi = projection::Mix<ELEMENT_OF(SEISMIC_NORM), SEISMIC_DIM_H>;
using Epi = projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_US > 1), false>::type<BaseEpi>;

#define PROJECTION_M SEISMIC_DIM_M
#define PROJECTION_K SEISMIC_DIM_LR
#define PROJECTION_N (SEISMIC_DIM_S * SEISMIC_DIM_H)
#define PROJECTION_G 1
#define PROJECTION_WA packets::W0
#define PROJECTION_WB projection::NoWeight
#define PROJECTION_WEIGHT_TYPES projection::op::Types<packets::W0>
#define PROJECTION_INT8 PACKETS_FORM_INT8(KERNEL_W0)
#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_STAGED)
#define PROJECTION_ROWS(g) Pro{SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_STAGED), SEISMIC_DIM_LR, projection::AllRows{}}
#define PROJECTION_PLACE(g) SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_STAGED)
#define PROJECTION_PLACE_STRIDE SEISMIC_DIM_LR
#else
#define PROJECTION_ROWS(g) Pro{SEISMIC_PTR(SEISMIC_BUFFER_LOW), SEISMIC_LOW_STRIDE_0, projection::AllRows{}}
#define PROJECTION_PLACE(g) SEISMIC_PTR(SEISMIC_BUFFER_LOW)
#define PROJECTION_PLACE_STRIDE SEISMIC_LOW_STRIDE_0
#endif
#define PROJECTION_STAGING SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED)
#define PROJECTION_GROUPS SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS)
#define PROJECTION_PARTIALS(g, parts) reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS))
#define PROJECTION_WEIGHTS(g) KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_UP_WEIGHT)), projection::NoWeight{}
#if SEISMIC_STATIC_S > 1 && defined(SEISMIC_BUFFER_SCRATCH_PER_STREAM)
#define MIX_UP_EPILOGUE_OUT element::out_over_scratch<element::F32>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PER_STREAM))
#define MIX_UP_EPILOGUE_STRIDE ((projection::u64)SEISMIC_DIM_S * (projection::u64)SEISMIC_DIM_H)
#else
#define MIX_UP_EPILOGUE_OUT SEISMIC_RESULT_0_OUT
#define MIX_UP_EPILOGUE_STRIDE SEISMIC_RESULT_0_STRIDE_0
#endif

#define MIX_UP_MIX                                                                                                   \
    BaseEpi{MIX_UP_EPILOGUE_OUT,                                                                                     \
            MIX_UP_EPILOGUE_STRIDE,                                                                                  \
            reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN)), SEISMIC_HIDDEN_STRIDE_0,            \
            reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE)), SEISMIC_INVERSE_STRIDE_0,          \
            SEISMIC_PTR(SEISMIC_BUFFER_NORM), SEISMIC_DIM_H, (float)SEISMIC_DIM_S}
#define MIX_UP_SCALE                                                                                                 \
    projection::dense_scale_ref<(SEISMIC_DIM_US > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US,          \
                                                      SEISMIC_UP_SCALE_STRIDE_0)

#define PROJECTION_EPILOGUE(g)                                                                                       \
    projection::scaling<(SEISMIC_DIM_US != 0), (SEISMIC_DIM_US > 1), false>::wrap(                                   \
        MIX_UP_MIX, MIX_UP_SCALE, projection::ScaleRef<false>{1.0f})

#if defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED16)
template <int NB>
__device__ __forceinline__ void mix_up_collapsed(
    const seismic_words_t &seismic_words_value, const projection::u8 *low_ptr, projection::u64 low_stride_0,
    projection::u64 low_stride_1, const projection::u8 *up_weight_ptr, const float *hidden_ptr,
    projection::u64 hidden_stride_0, projection::u64 hidden_stride_1, projection::u64 hidden_stride_2,
    const float *inv_ptr, projection::u64 inv_stride_0, projection::u64 inv_stride_1, const projection::u8 *norm_ptr,
    projection::u64 norm_stride_0, projection::u64 norm_stride_1, const projection::u8 *up_scale_ptr,
    projection::u64 up_scale_stride_0, const element::Out<element::F32> &out,
    projection::u64 out_stride_0, projection::u64 out_stride_1) {
    using u16 = projection::u16;
    using u32 = projection::u32;
    using u64 = projection::u64;
    using Act = projection::Act;
    using Norm = ELEMENT_OF(SEISMIC_NORM);
    using W0 = packets::W0;

    constexpr u32 S = (u32)SEISMIC_DIM_S;
    constexpr u32 S_WARPS = S <= 4u ? S : 4u;
    constexpr bool MULTI_PASS = S > 4u;
    const u32 M = (u32)SEISMIC_DIM_M;
    const u64 H = (u64)SEISMIC_DIM_H;
    const u64 LR = (u64)SEISMIC_DIM_LR;
    const u64 kblocks = LR / 64ull;
    const u64 n_tiles_per_stream = H / 16ull;
    const u64 total_tiles = (u64)S * n_tiles_per_stream;
    const u64 h_tile = (u64)blockIdx.x;
    const u64 h0 = h_tile * 16ull;

    const u64 low_bytes = (u64)M * LR * Act::bytes;
    const u64 partial_floats = (u64)S_WARPS * (u64)M * 17ull;
    const u64 inv_floats = (u64)M * (u64)S;
    const u64 out_floats = MULTI_PASS ? (u64)M * 16ull : 0ull;
    projection::require_dynamic_shared(low_bytes + (partial_floats + inv_floats + out_floats) * sizeof(float));

    extern __shared__ uint4 dynamic_shared[];
    projection::u8 *const smem_low = reinterpret_cast<projection::u8 *>(dynamic_shared);
    float *const smem_partial = reinterpret_cast<float *>(smem_low + low_bytes);
    float *const smem_inv = smem_partial + partial_floats;
    float *const smem_out = smem_inv + inv_floats;

    using Readers = typename projection::GemvPointReaders<false, W0, projection::NoWeight>::type;
    constexpr bool TRELLIS_OP = projection::TrellisWeightsOf<Readers>::any;
    using Points = typename element::Select<
        TRELLIS_OP, typename projection::TrellisOpPointsOf<projection::Op, Readers>::type,
        typename projection::PointsOf<Readers>::type>::type;
    if constexpr (TRELLIS_OP)
        projection::stage_trellis_op_points<projection::Op>(Readers{});
    else
        projection::stage_points(Readers{});

    const W0 w0 = KERNEL_W0_AT(up_weight_ptr);
    const u32 warp = threadIdx.x / 32u;
    const u32 lane = threadIdx.x % 32u;
    const u32 g = lane / 4u;

    bool dep_ready = false;
    auto stage_inputs = [&]() {
        if (!dep_ready) {
            seismic_dependency_wait();
            seismic_dependents_launch();
            if constexpr (SEISMIC_STATIC_RHT != 0) {
                const u64 blocks = LR / 256ull;
                const u64 total_blocks = (u64)M * blocks;
                const element::Out<Act> dst = element::out_over_scratch<Act>(smem_low);
                for (u64 mb = warp; mb < total_blocks; mb += S_WARPS) {
                    const u32 m = (u32)(mb / blocks);
                    const u64 blk = (mb % blocks) * 256ull;
                    const u64 col = blk + (u64)lane * 8ull;
                    float v[8];
                    if (low_stride_1 == 1ull && ((reinterpret_cast<u64>(low_ptr) + (m * low_stride_0 + col) * Act::bytes) & 15ull) == 0ull) {
                        element::span<Act, 8, false>(low_ptr, m * low_stride_0 + col, v);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            v[j] = element::at<Act>(low_ptr, m * low_stride_0 + (col + (u64)j) * low_stride_1);
                    }
                    rht::fwht_256_warp_mode<SEISMIC_STATIC_RHT>(v, lane);
                    float lo4[4] = {v[0], v[1], v[2], v[3]};
                    float hi4[4] = {v[4], v[5], v[6], v[7]};
                    dst.template put_span<4>((u64)m * LR + col, lo4);
                    dst.template put_span<4>((u64)m * LR + col + 4ull, hi4);
                }
            } else {
                const u64 total_low = (u64)M * LR;
                if (low_stride_1 == 1ull && low_stride_0 == LR && (reinterpret_cast<u64>(low_ptr) & 15ull) == 0ull &&
                    (total_low & 7ull) == 0ull) {
                    const u64 vecs = total_low / 8ull;
                    const uint4 *const src4 = reinterpret_cast<const uint4 *>(low_ptr);
                    uint4 *const dst4 = reinterpret_cast<uint4 *>(smem_low);
                    for (u64 i = threadIdx.x; i < vecs; i += blockDim.x)
                        dst4[i] = src4[i];
                } else {
                    u16 *const dst16 = reinterpret_cast<u16 *>(smem_low);
                    for (u64 idx = threadIdx.x; idx < total_low; idx += blockDim.x) {
                        const u32 m = (u32)(idx / LR);
                        const u64 k = idx % LR;
                        dst16[idx] = *reinterpret_cast<const u16 *>(low_ptr + (m * low_stride_0 + k * low_stride_1) *
                                                                                  Act::bytes);
                    }
                }
            }
            for (u32 idx = threadIdx.x; idx < M * S; idx += blockDim.x) {
                const u32 m = idx / S;
                const u32 s = idx % S;
                smem_inv[idx] = inv_ptr[(u64)m * inv_stride_0 + (u64)s * inv_stride_1];
            }
            dep_ready = true;
            __syncthreads();
        }
        return projection::Plain<Act, projection::AllRows>{smem_low, LR, projection::AllRows{}};
    };

#pragma unroll
    for (u32 s_base = 0u; s_base < S; s_base += S_WARPS) {
        const u32 s = s_base + warp;
        const bool active_stream = s < S;
        // Preload this warp's norm columns before gemv_group (and before the dependency wait on pass 0).
        float nv0 = 0.0f, nv1 = 0.0f;
        if (active_stream) {
            const u64 col0 = h0 + (u64)g;
            const u64 col1 = col0 + 8ull;
            nv0 = element::at<Norm>(norm_ptr, (u64)s * norm_stride_0 + col0 * norm_stride_1);
            nv1 = element::at<Norm>(norm_ptr, (u64)s * norm_stride_0 + col1 * norm_stride_1);
        }
        const auto up_scale = projection::dense_scale_ref<(SEISMIC_DIM_US > 1)>(
            up_scale_ptr, SEISMIC_DIM_US, up_scale_stride_0);
        const auto epi = [&](u32 m, u64 n, float v0, float) {
            if constexpr (SEISMIC_DIM_US != 0)
                v0 *= up_scale.at(n);
            const u32 local_col = (u32)(n - ((u64)s * H + h0));
            const float nv = local_col < 8u ? nv0 : nv1;
            const float xv = hidden_ptr[(u64)m * hidden_stride_0 + (u64)s * hidden_stride_1 +
                                        (h0 + local_col) * hidden_stride_2];
            const float inv = smem_inv[(u64)m * S + s];
            const float normalized = xv * inv * nv;
            const float gate = 1.0f / (1.0f + expf(-v0));
            smem_partial[((u64)warp * (u64)M + (u64)m) * 17ull + local_col] = gate * normalized / (float)S;
        };
        const u64 tile0 = active_stream ? (u64)s * n_tiles_per_stream + h_tile : total_tiles;
        projection::gemv_group<1, 1, NB, false, Points>(stage_inputs, M, kblocks, tile0, total_tiles, (u64)S * H, w0,
                                                        projection::NoWeight{}, epi, nullptr,
                                                        projection::NoBarrier<S_WARPS>{}, 0u);
        __syncthreads();
        const u32 active_s = (S - s_base) < S_WARPS ? (S - s_base) : S_WARPS;
        const bool last_pass = s_base + S_WARPS >= S;
        for (u32 idx = threadIdx.x; idx < M * 16u; idx += blockDim.x) {
            const u32 m = idx / 16u;
            const u32 c = idx % 16u;
            float sum = (MULTI_PASS && s_base > 0u) ? smem_out[(u64)m * 16ull + c] : 0.0f;
#pragma unroll
            for (u32 ws = 0u; ws < S_WARPS; ++ws) {
                if (ws < active_s)
                    sum += smem_partial[((u64)ws * (u64)M + (u64)m) * 17ull + c];
            }
            if (last_pass) {
                out.put((u64)m * out_stride_0 + (h0 + c) * out_stride_1, sum);
            } else if constexpr (MULTI_PASS) {
                smem_out[(u64)m * 16ull + c] = sum;
            }
        }
        if (!last_pass)
            __syncthreads();
    }
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_RHT_STAGE
__global__ void stream_mix_up_rht_stage(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_start();
    seismic_dependents_launch();
    const Pro raw{SEISMIC_PTR(SEISMIC_BUFFER_LOW), SEISMIC_LOW_STRIDE_0, projection::AllRows{}};
    projection::form_row(projection::with_rht<SEISMIC_STATIC_RHT>(raw), blockIdx.x, SEISMIC_DIM_LR,
                         SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_STAGED));
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED
__launch_bounds__((SEISMIC_DIM_S <= 4 ? SEISMIC_DIM_S : 4) * 32,
                  (projection::IsTrellisWeight<packets::W0>::value && SEISMIC_DIM_S <= 4) ? 4 : 1)
__global__ void stream_mix_up_collapsed(SEISMIC_KERNEL_PARAMS) {
    mix_up_collapsed<1>(seismic_words_value, SEISMIC_PTR(SEISMIC_BUFFER_LOW), SEISMIC_LOW_STRIDE_0,
                        SEISMIC_LOW_STRIDE_1, SEISMIC_PTR(SEISMIC_BUFFER_UP_WEIGHT),
                        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN)), SEISMIC_HIDDEN_STRIDE_0,
                        SEISMIC_HIDDEN_STRIDE_1, SEISMIC_HIDDEN_STRIDE_2,
                        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE)), SEISMIC_INVERSE_STRIDE_0,
                        SEISMIC_INVERSE_STRIDE_1, SEISMIC_PTR(SEISMIC_BUFFER_NORM), SEISMIC_NORM_STRIDE_0,
                        SEISMIC_NORM_STRIDE_1, SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_UP_SCALE_STRIDE_0,
                        SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED16
__launch_bounds__((SEISMIC_DIM_S <= 4 ? SEISMIC_DIM_S : 4) * 32)
__global__ void stream_mix_up_collapsed16(SEISMIC_KERNEL_PARAMS) {
    mix_up_collapsed<2>(seismic_words_value, SEISMIC_PTR(SEISMIC_BUFFER_LOW), SEISMIC_LOW_STRIDE_0,
                        SEISMIC_LOW_STRIDE_1, SEISMIC_PTR(SEISMIC_BUFFER_UP_WEIGHT),
                        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_HIDDEN)), SEISMIC_HIDDEN_STRIDE_0,
                        SEISMIC_HIDDEN_STRIDE_1, SEISMIC_HIDDEN_STRIDE_2,
                        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_INVERSE)), SEISMIC_INVERSE_STRIDE_0,
                        SEISMIC_INVERSE_STRIDE_1, SEISMIC_PTR(SEISMIC_BUFFER_NORM), SEISMIC_NORM_STRIDE_0,
                        SEISMIC_NORM_STRIDE_1, SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_UP_SCALE_STRIDE_0,
                        SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1);
}
#endif

#if defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_GEMM) || defined(SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_GEMM_SMALL)
constexpr projection::u64 COLLAPSED_WIDTH = 128 / SEISMIC_DIM_S;
static_assert(COLLAPSED_WIDTH % 16 == 0 && SEISMIC_DIM_H % COLLAPSED_WIDTH == 0, "a stream's columns are whole tiles");

struct CollapsedUp : packets::W0 {
    __device__ __forceinline__ explicit CollapsedUp(const packets::W0 &up) : packets::W0(up) {}
    __device__ static __forceinline__ projection::u64 stored_tile(projection::u64 tile) {
        constexpr projection::u64 TILES = COLLAPSED_WIDTH / 16;
        return tile % 8 / TILES * (SEISMIC_DIM_H / 16) + tile / 8 * TILES + tile % TILES;
    }
    __device__ __forceinline__ const projection::u8 *chunk_source(projection::u64 tile, projection::u64 kblock,
                                                                  projection::u32 chunk) const {
        return packets::W0::chunk_source(stored_tile(tile), kblock, chunk);
    }
    __device__ __forceinline__ const projection::u8 *tile_base(projection::u64 tile) const {
        return packets::W0::tile_base(stored_tile(tile));
    }
};

struct Collapse {
    BaseEpi mix;
    projection::ScaleRef<(SEISMIC_DIM_US > 1)> scale;
    element::Out<element::F32> out;
    projection::u64 stride;
    using CoalescedF32Stage = void;
    template <int THREADS>
    __device__ __forceinline__ void drain_f32_coalesced(const float *projected, projection::u32 pitch,
                                                        projection::u64 m0, projection::u64 n0, projection::u32 rows,
                                                        projection::u32) const {
        constexpr projection::u32 SPANS = COLLAPSED_WIDTH / 4;
        for (projection::u32 at = threadIdx.x; at < rows * SPANS; at += THREADS) {
            const projection::u64 m = m0 + at / SPANS;
            const projection::u64 column = n0 / SEISMIC_DIM_S + at % SPANS * 4;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (projection::u32 s = 0; s < (projection::u32)SEISMIC_DIM_S; ++s) {
                const projection::u64 n = s * (projection::u64)SEISMIC_DIM_H + column;
                const float inverse = mix.inverse[m * mix.inverse_stride + s];
                const float *gates = projected + at / SPANS * pitch + s * COLLAPSED_WIDTH + at % SPANS * 4;
                float x[4], norm[4];
                element::span<element::F32, 4, false>(reinterpret_cast<const projection::u8 *>(mix.x),
                                                      m * mix.x_stride + n, x);
                element::span<ELEMENT_OF(SEISMIC_NORM), 4, true>(mix.norm, n, norm);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gate = SEISMIC_DIM_US != 0 ? gates[i] * scale.at(n + i) : gates[i];
                    sum[i] += mix.eval_lane(gate, x[i], inverse, norm[i]);
                }
            }
            out.put_span<4>(m * stride + column, sum);
        }
    }
};

#define MIX_UP_COLLAPSED_GEMM(SHAPE)                                                                                 \
    do {                                                                                                             \
        using Shape_ = projection::GemmActiveShape<SHAPE, CollapsedUp, projection::NoWeight, PROJECTION_S8,          \
                                                   PROJECTION_OPERANDS>;                                             \
        constexpr bool STAGED = projection::op::staged_rows<Pro, PROJECTION_S8, PROJECTION_OPERANDS>();              \
        extern __shared__ uint4 dynamic_shared[];                                                                    \
        seismic_dependency_start();                                                                                  \
        projection::gemm_run<Shape_, PROJECTION_S8, PROJECTION_GEMM_ENTRIES, PROJECTION_OPERANDS, (K64 != 0u)>(      \
            reinterpret_cast<projection::u8 *>(dynamic_shared), STAGED ? PROJECTION_STAGING : PROJECTION_PLACE(0u),  \
            STAGED ? PROJECTION_K : PROJECTION_PLACE_STRIDE, PROJECTION_GROUPS, (unsigned)PROJECTION_M,              \
            PROJECTION_K, projection::gemm_column<Shape_>(), PROJECTION_N,                                           \
            CollapsedUp{KERNEL_W0_AT(SEISMIC_PTR(SEISMIC_BUFFER_UP_WEIGHT))}, projection::NoWeight{},                \
            Collapse{MIX_UP_MIX, MIX_UP_SCALE, SEISMIC_RESULT_0_OUT, SEISMIC_RESULT_0_STRIDE_0});                    \
    } while (0)
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_GEMM_SMALL
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned SPLIT>
__global__ void stream_mix_up_collapsed_gemm_small(SEISMIC_KERNEL_PARAMS) {
    MIX_UP_COLLAPSED_GEMM(projection::SmallGemm);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSED_GEMM
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned SPLIT, unsigned ROTATE, unsigned RESIDENT_BLOCKS>
__launch_bounds__(256, RESIDENT_BLOCKS) __global__ void stream_mix_up_collapsed_gemm(SEISMIC_KERNEL_PARAMS) {
    using Shape = projection::LargeGemm<ROTATE, RESIDENT_BLOCKS>;
    MIX_UP_COLLAPSED_GEMM(Shape);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_COLLAPSE
template <unsigned SPLIT>
__global__ void stream_mix_up_collapse(SEISMIC_KERNEL_PARAMS) {
    seismic_dependency_start();
    const projection::u64 s = SEISMIC_DIM_S;
    const projection::u64 h = SEISMIC_DIM_H;
    const float *const per_stream =
        reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PER_STREAM));
    for (projection::u64 m = blockIdx.y; m < SEISMIC_DIM_M; m += gridDim.y) {
        const float *const base = per_stream + m * s * h;
        const element::Out<element::F32> out = SEISMIC_RESULT_0_OUT.offset(m * SEISMIC_RESULT_0_STRIDE_0);
        streams::sum<(unsigned)SEISMIC_DIM_S>(base, h, 1ull, out, SEISMIC_RESULT_0_STRIDE_1, (unsigned)h,
                                              blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
    }
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_STAGE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__global__ void stream_mix_up_stage(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_STAGE;
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMV
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT, unsigned RESIDENCY>
__launch_bounds__(PROJECTION_GEMV_THREADS(KSPLIT), PROJECTION_GEMV_BLOCKS(KSPLIT, RESIDENCY)) __global__ void stream_mix_up_gemv(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_GEMV(1, KSPLIT, STAGING, PROJECTION_GEMV_GRID(KSPLIT, RESIDENCY), RESIDENCY);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMV16
template <unsigned INT8, unsigned STAGING, unsigned KSPLIT>
__global__ void stream_mix_up_gemv16(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_GEMV(2, KSPLIT, STAGING, 0, 1);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMM_SMALL
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned SPLIT>
__global__ void stream_mix_up_gemm_small(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_GEMM(projection::SmallGemm, PROJECTION_OPERANDS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_GEMM
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned SPLIT, unsigned ROTATE, unsigned BLOCKS>
__launch_bounds__(256, BLOCKS) __global__ void stream_mix_up_gemm(SEISMIC_KERNEL_PARAMS) {
    using Shape = projection::LargeGemm<ROTATE, BLOCKS>;
    PROJECTION_GEMM(Shape, PROJECTION_OPERANDS);
}
#endif

#ifdef SEISMIC_FORMING_STREAM_MIX_UP_FINALIZE
template <unsigned SPLIT>
__global__ void stream_mix_up_finalize(SEISMIC_KERNEL_PARAMS) {
    PROJECTION_FINALIZE;
}
#endif
