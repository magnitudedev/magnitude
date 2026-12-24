// Grouped expert projections; the CUDA form of `metal/routed_experts.metal`.
//   grids   one thread writes the other launches' grids from the grouped
//           rows and used blocks;
//   stage   the grouped rows' operands: their s8 rows and groups (INT8),
//           or their F16 or NVFP4 operand rows;
//   expand  block (column block, row tile, b) of the used blocks: paired
//           gate/up GEMM of expert blocks[b] over the block's rows (tile row
//           t reads normalized row order[b, t]) with the activation-generic
//           GLU (`activation`) on the accumulators scaled by the expert's
//           `gate_scale`/`up_scale` where those ports are present (static
//           GS, US), into `product` [B * T, F];
//   quantize each live product row as the down GEMM's operands: its s8 row
//           and groups (INT8), or its NVFP4 operands in place;
//   down    block (column block, row tile, b) of the used blocks: down GEMM
//           of expert blocks[b] into the result [B, T, H].
// The expert's weights are read where the layer's map places them for the
// step (`EXPERT_SLOT`). Both GEMMs run over the block's live rows only (the
// rows before its first -1): padding rows are neither read nor published,
// and a row tile or warp holding only padding does no work. Every launch but
// the grids is the body of one block of its written grid (`_block`).
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_EXPERT_GATE
#define KERNEL_W1 SEISMIC_EXPERT_UP
#define KERNEL_W2 SEISMIC_EXPERT_DOWN
// The expansion's limit as its F32 bits LB (0: none), which the Glu epilogue
// clamps at.
#if SEISMIC_STATIC_LB != 0
#define PROJECTION_GLU_LIMIT SEISMIC_STATIC_LB
#endif
#include "lib/core/rht.cuh"
#include "lib/routed/routed.cuh"
#include "lib/streaming/control.cuh"

// The record of expert `expert` for the step, in a kernel's own scope
// (`ROUTED_EXPERT_SLOT`).
#define EXPERT_SLOT(expert)                                                                                \
    ROUTED_EXPERT_SLOT(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_MAP)), SEISMIC_DIM_X,      \
                       SEISMIC_MAP_STRIDE_0, SEISMIC_MAP_STRIDE_1,                                         \
                       streaming_step(reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_STEP)),     \
                                      SEISMIC_STEP_STRIDE_0),                                              \
                       expert)

using activation::Act;

// The operand recipes of the gate/up expansion and the down projection.
constexpr int EXPAND_RECIPE =
    projection::OperandRecipe<packets::W0_OPERAND_RECIPE, packets::W1_OPERAND_RECIPE>::RECIPE;
constexpr int DOWN_RECIPE = projection::OperandRecipe<packets::W2_OPERAND_RECIPE>::RECIPE;
// Whether both GEMMs run on the int8 path (INT8 = 1, which the declaration
// admits where every weight is admitted to it).
#define GROUPED_S8                                                                                         \
    (projection::int8_path<INT8, PACKETS_FORM_INT8(KERNEL_W0), PACKETS_FORM_INT8(KERNEL_W1),               \
                           PACKETS_FORM_INT8(KERNEL_W2)>())
// The order of the int8 rows each GEMM reads (`projection::gemm_s8_entries`),
// as the stage and quantize launches form them: the expansion's of the gate
// and up weights, the down GEMM's of the down weight.
#define EXPAND_ENTRIES (projection::gemm_s8_entries<GROUPED_S8, packets::W0, packets::W1>())
#define DOWN_ENTRIES (projection::gemm_s8_entries<GROUPED_S8, packets::W2>())
#define EXPAND_GROUP64 (K64 != 0u && projection::s8_group64<GROUPED_S8, packets::W0, packets::W1>())
#define DOWN_GROUP64 (K64 != 0u && projection::s8_group64<GROUPED_S8, packets::W2>())

#define ROUTED_EXPERTS_GRIDS_BODY(CHUNK)                                                                   \
    do {                                                                                                   \
        constexpr unsigned Q_WARP = (INT8 != 0 || SEISMIC_DIM_F <= 8192) ? 1u : 0u;                        \
        routed::expert_grids<BM, DOWN_BM, Q_WARP, CHUNK>(                                                  \
            SEISMIC_PTR(SEISMIC_BUFFER_ROWS), SEISMIC_PTR(SEISMIC_BUFFER_USED),                            \
            reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_BLOCKS)), SEISMIC_BLOCKS_STRIDE_0,    \
            reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ORDER)), SEISMIC_ORDER_STRIDE_0,      \
            SEISMIC_ORDER_STRIDE_1, SEISMIC_DIM_T, SEISMIC_DIM_B, SEISMIC_STATIC_CD,                       \
            projection::gemm_columns(SEISMIC_DIM_F), projection::gemm_columns(SEISMIC_DIM_H),              \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_TILES), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGE_GRID),     \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_EXPAND_GRID),                                               \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_QUANTIZE_GRID),                                             \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_DOWN_GRID));                                                \
    } while (0)

#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_GRIDS
template <unsigned INT8, unsigned BM, unsigned DOWN_BM>
__global__ void routed_experts_grids(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_GRIDS_BODY(0);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_GRIDS1
template <unsigned INT8, unsigned BM, unsigned DOWN_BM>
__global__ void routed_experts_grids1(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_GRIDS_BODY(1);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_GRIDS2
template <unsigned INT8, unsigned BM, unsigned DOWN_BM>
__global__ void routed_experts_grids2(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_GRIDS_BODY(2);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_GRIDS3
template <unsigned INT8, unsigned BM, unsigned DOWN_BM>
__global__ void routed_experts_grids3(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_GRIDS_BODY(3);
}
#endif

// Form each grouped normalized row (from row first[0]) once, as the
// expansion's operands; all routed groups reuse it.
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_STAGE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_stage_block(SEISMIC_KERNEL_PARAMS) {
    using Operands = projection::GemmOperandsOf<OPERAND, packets::W0, packets::W1>;
    using Raw = projection::Plain<Act, projection::AllRows>;
    const projection::Operands<EXPAND_RECIPE, Raw> source{
        Raw{SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED), SEISMIC_NORMALIZED_STRIDE_0, projection::AllRows{}}};
    const unsigned first = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_FIRST))[0];
    if constexpr (GROUPED_S8)
        projection::stage_row_s8<EXPAND_ENTRIES, EXPAND_GROUP64>(
            source, first + blockIdx.x, SEISMIC_DIM_H, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED),
                                 reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS)));
    else
        projection::materialize_operand_row<Operands>(source, first + blockIdx.x, SEISMIC_DIM_H,
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED));
}
#endif

// The expert of grouped block `block`.
#define ROUTED_BLOCK_EXPERT(block) \
    (reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_BLOCKS))[(block) * SEISMIC_BLOCKS_STRIDE_0])
// The `order` row of grouped block `block`.
#define ROUTED_BLOCK_ORDER(block) \
    (reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_ORDER)) + (block) * SEISMIC_ORDER_STRIDE_0)

#ifdef SEISMIC_BUFFER_SCRATCH_RHT_PRODUCT
#define ROUTED_RHT_PRODUCT_PTR SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_PRODUCT)
#else
#define ROUTED_RHT_PRODUCT_PTR SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT)
#endif

#define ROUTED_EXPERTS_EXPAND_BODY(CHUNK)                                                                  \
    do {                                                                                                   \
        constexpr bool S8 = GROUPED_S8;                                                                    \
        constexpr bool FUSED_S8 = S8 && (SEISMIC_STATIC_RHT == 0);                                         \
        using Operands = projection::GemmOperandsOf<OPERAND, packets::W0, packets::W1>;                    \
        using DownOperands = projection::GemmOperandsOf<OPERAND, packets::W2>;                             \
        constexpr bool FUSED_NVFP4_QUANTIZE = !S8 && (OPERAND == 0u) && DownOperands::FP4 && (SEISMIC_STATIC_RHT == 0); \
        extern __shared__ uint4 dynamic_shared[];                                                          \
        const uint2 tile =                                                                                 \
            reinterpret_cast<const uint2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_TILES))[blockIdx.z];        \
        const projection::u64 block = tile.x;                                                              \
        const projection::u32 live = tile.y;                                                               \
        if ((projection::u64)blockIdx.y * BM >= live)                                                      \
            return;                                                                                        \
        const int expert = ROUTED_BLOCK_EXPERT(block);                                                     \
        const int *order = ROUTED_BLOCK_ORDER(block);                                                      \
        const int slot = EXPERT_SLOT(expert);                                                              \
        if (slot == -1)                                                                                    \
            return;                                                                                        \
        const projection::u64 chunk_b = (SEISMIC_DIM_B + SEISMIC_STATIC_CD - 1) / SEISMIC_STATIC_CD;       \
        const projection::u64 b_start = (projection::u64)(CHUNK) * chunk_b;                                \
        const projection::u64 rows = (block - b_start) * SEISMIC_DIM_T;                                    \
        projection::u8 *product_ptr =                                                                      \
            FUSED_S8 ? nullptr : (S8 ? ROUTED_RHT_PRODUCT_PTR : SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT)); \
        const auto epi = projection::scaling<(SEISMIC_DIM_GS + SEISMIC_DIM_US != 0), (SEISMIC_DIM_GR > 1), \
                                             (SEISMIC_DIM_UR > 1)>::wrap(                                  \
            projection::Glu<typename Operands::Storage, Act>{                                              \
                element::out_over_scratch<typename Operands::Storage>(product_ptr)                         \
                    .offset(rows * SEISMIC_DIM_F),                                                         \
                SEISMIC_DIM_F, (int)SEISMIC_PARAM_ACTIVATION},                                             \
            projection::scale_ref<(SEISMIC_DIM_GR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_GATE_SCALE),            \
                                                        SEISMIC_DIM_GS, SEISMIC_GATE_SCALE_STRIDE_0,       \
                                                        (projection::u64)expert,                           \
                                                        SEISMIC_GATE_SCALE_STRIDE_1),                      \
            projection::scale_ref<(SEISMIC_DIM_UR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE),              \
                                                        SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0,         \
                                                        (projection::u64)expert,                           \
                                                        SEISMIC_UP_SCALE_STRIDE_1));                       \
        constexpr bool STAGED = S8 || (EXPAND_RECIPE != 0);                                                  \
        const auto source = routed::grouped_rows(                                                          \
            projection::gemm_source<S8, EXPAND_ENTRIES, EXPAND_GROUP64>(                                   \
                STAGED ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STAGED)                                        \
                       : SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),                                           \
                STAGED ? SEISMIC_DIM_H : SEISMIC_NORMALIZED_STRIDE_0,                                      \
                SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GROUPS), SEISMIC_DIM_H),                                \
            order, SEISMIC_ORDER_STRIDE_0, SEISMIC_ORDER_STRIDE_1, (projection::u32)SEISMIC_DIM_T);        \
        if constexpr (FUSED_S8) {                                                                                \
            const projection::FusedS8Epi<Act, DOWN_ENTRIES, DOWN_GROUP64, decltype(epi)> fused_epi{        \
                epi, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),                                    \
                reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)), rows,      \
                SEISMIC_DIM_F};                                                                            \
            routed::routed_gemm<BM, true, Operands>(                                                       \
                reinterpret_cast<projection::u8 *>(dynamic_shared), source, live, SEISMIC_DIM_H,           \
                blockIdx.x, SEISMIC_DIM_F,                                                                 \
                PACKETS_MATRIX(KERNEL_W0, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_GATE),         \
                                                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE)}          \
                                               .matrix(slab::Source{slot}))),                              \
                PACKETS_MATRIX(KERNEL_W1, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_UP),           \
                                                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP)}            \
                                               .matrix(slab::Source{slot}))),                              \
                fused_epi);                                                                                \
        } else if constexpr (FUSED_NVFP4_QUANTIZE) {                                                       \
            projection::u32 *row_amax =                                                                    \
                reinterpret_cast<projection::u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_ROW_AMAX));         \
            routed::routed_gemm<BM, S8, Operands>(                                                         \
                reinterpret_cast<projection::u8 *>(dynamic_shared), source, live, SEISMIC_DIM_H,           \
                blockIdx.x, SEISMIC_DIM_F,                                                                 \
                PACKETS_MATRIX(KERNEL_W0, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_GATE),         \
                                                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE)}          \
                                               .matrix(slab::Source{slot}))),                              \
                PACKETS_MATRIX(KERNEL_W1, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_UP),           \
                                                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP)}            \
                                               .matrix(slab::Source{slot}))),                              \
                epi, projection::RowAmax{row_amax, rows});                                                 \
            projection::u32 *arrivals = reinterpret_cast<projection::u32 *>(                               \
                SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_QUANTIZE_ARRIVALS));                                    \
            const projection::u64 m0_off = static_cast<projection::u64>(blockIdx.y) * BM;                  \
            const projection::u32 m_rows =                                                                 \
                m0_off < static_cast<projection::u64>(live)                                                \
                    ? static_cast<projection::u32>(min(static_cast<projection::u64>(BM),                   \
                                                       static_cast<projection::u64>(live) - m0_off))       \
                    : 0u;                                                                                  \
            routed::finish_expand_nvfp4_quantize<DownOperands, DOWN_RECIPE, Act, SEISMIC_DIM_F, BM>(       \
                reinterpret_cast<projection::u8 *>(dynamic_shared), product_ptr, row_amax, arrivals,       \
                rows + m0_off, m_rows);                                                                    \
        } else {                                                                                           \
            routed::routed_gemm<BM, S8, Operands>(                                                         \
                reinterpret_cast<projection::u8 *>(dynamic_shared), source, live, SEISMIC_DIM_H,           \
                blockIdx.x, SEISMIC_DIM_F,                                                                 \
                PACKETS_MATRIX(KERNEL_W0, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_GATE),         \
                                                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE)}          \
                                               .matrix(slab::Source{slot}))),                              \
                PACKETS_MATRIX(KERNEL_W1, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_UP),           \
                                                         SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP)}            \
                                               .matrix(slab::Source{slot}))),                              \
                epi);                                                                                      \
        }                                                                                                  \
    } while (0)

#if defined(SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND) || defined(SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND1) ||   \
    defined(SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND2) || defined(SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND3)
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM>
__host__ __device__ constexpr int routed_experts_expand_min_blocks() {
    using Operands = projection::GemmOperandsOf<OPERAND, packets::W0, packets::W1>;
    return routed::routed_min_blocks<BM, 64u, GROUPED_S8, Operands, packets::W0, packets::W1>();
}
#undef WRITTEN_GRID_LAUNCH_BOUNDS
#define WRITTEN_GRID_LAUNCH_BOUNDS(...)                                                                    \
    __launch_bounds__(256, routed_experts_expand_min_blocks<__VA_ARGS__>())
#endif

#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM>
__device__ void routed_experts_expand_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_EXPAND_BODY(0);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND1
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM>
__device__ void routed_experts_expand1_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_EXPAND_BODY(1);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND2
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM>
__device__ void routed_experts_expand2_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_EXPAND_BODY(2);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_EXPAND3
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM>
__device__ void routed_experts_expand3_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_EXPAND_BODY(3);
}
#endif

// Fused warp-per-row RHT256 + S8 quantization (`SEISMIC_STATIC_RHT != 0` &&
// `GROUPED_S8`): reads BF16 `rht_product`, applies `rht::fwht_256_warp` in
// registers, rounds to `Act` (bit-exact to separate RHT + quantize), and writes
// s8 codes + groups directly with zero BF16 write-back and one fewer launch.
template <bool ENTRIES, bool GROUP64>
__device__ __forceinline__ void rht_quantize_row_s8_warp(const projection::u8 *row_ptr, projection::u32 local_row,
                                                         projection::u64 F, unsigned long long seed,
                                                         unsigned int layer, projection::u8 *codes_out,
                                                         float2 *groups_out) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int q_base = lane & ~3u;
    const projection::u64 blocks = F / 256ull;
    for (projection::u64 fb = 0ull; fb < blocks; ++fb) {
        const projection::u64 col = fb * 256ull + static_cast<projection::u64>(lane) * 8ull;
        float v[8], lo[4], hi[4];
        element::span<Act, 4, false>(row_ptr, col, lo);
        element::span<Act, 4, false>(row_ptr, col + 4ull, hi);
#pragma unroll
        for (unsigned int j = 0u; j < 4u; ++j) {
            v[j] = lo[j];
            v[j + 4u] = hi[j];
        }
        rht::fwht_256_warp(v, seed, layer, 1u, static_cast<unsigned int>(fb), lane);
        float maximum = 0.0f;
#pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            v[j] = Act::load(Act::store(v[j]));
            maximum = packets::peak_with(maximum, v[j]);
        }
        maximum = packets::peak_with(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
        maximum = packets::peak_with(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
        if constexpr (GROUP64)
            maximum = packets::peak_with(maximum, __shfl_xor_sync(0xffffffffu, maximum, 4));
        const float d = packets::int8_scale_of(maximum);
        int sum8 = 0;
        projection::u32 w0 = 0u, w1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c0 = packets::int8_code_of(v[j], d);
            const int c1 = packets::int8_code_of(v[j + 4], d);
            sum8 += c0 + c1;
            w0 |= (static_cast<projection::u32>(c0) & 0xFFu) << (8 * j);
            w1 |= (static_cast<projection::u32>(c1) & 0xFFu) << (8 * j);
        }
        int total = sum8;
        total += __shfl_xor_sync(0xffffffffu, total, 1);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        const projection::u64 g_idx = fb * 8ull + static_cast<projection::u64>(q);
        projection::u32 *dst =
            reinterpret_cast<projection::u32 *>(codes_out + static_cast<projection::u64>(local_row) * F + g_idx * 32ull);
        if constexpr (ENTRIES) {
            dst[t] = w0;
            dst[4u + t] = w1;
        } else {
            const projection::u32 a0 = __shfl_sync(0xffffffffu, w0, q_base + 0u);
            const projection::u32 a1 = __shfl_sync(0xffffffffu, w1, q_base + 0u);
            const projection::u32 b0 = __shfl_sync(0xffffffffu, w0, q_base + 1u);
            const projection::u32 b1 = __shfl_sync(0xffffffffu, w1, q_base + 1u);
            const projection::u32 c0 = __shfl_sync(0xffffffffu, w0, q_base + 2u);
            const projection::u32 c1 = __shfl_sync(0xffffffffu, w1, q_base + 2u);
            const projection::u32 d0 = __shfl_sync(0xffffffffu, w0, q_base + 3u);
            const projection::u32 d1 = __shfl_sync(0xffffffffu, w1, q_base + 3u);
            const projection::u32 sh = 16u * (t & 1u);
            const projection::u32 x0 = (t & 2u) ? a1 : a0;
            const projection::u32 y0 = (t & 2u) ? b1 : b0;
            const projection::u32 x1 = (t & 2u) ? c1 : c0;
            const projection::u32 y1 = (t & 2u) ? d1 : d0;
            dst[t] = ((x0 >> sh) & 0xFFFFu) | (((y0 >> sh) & 0xFFFFu) << 16);
            dst[4u + t] = ((x1 >> sh) & 0xFFFFu) | (((y1 >> sh) & 0xFFFFu) << 16);
        }
        if (t == 0u)
            groups_out[static_cast<projection::u64>(local_row) * (F / 32ull) + g_idx] =
                make_float2(d, d * static_cast<float>(total));
    }
}

// Each live product row as the down GEMM's operands: its s8 row and groups
// (INT8, 8 rows per 256-thread block, 1 warp/row; fused with RHT256 when
// `SEISMIC_STATIC_RHT != 0`), or its NVFP4 operands in place (1 block per row).
#define ROUTED_EXPERTS_QUANTIZE_BODY(CHUNK)                                                                \
    do {                                                                                                   \
        const projection::u64 chunk_b = (SEISMIC_DIM_B + SEISMIC_STATIC_CD - 1) / SEISMIC_STATIC_CD;       \
        const projection::u64 b_start = (projection::u64)(CHUNK) * chunk_b;                                \
        if constexpr (GROUPED_S8) {                                                                        \
            const projection::u64 used =                                                                   \
                (projection::u64)*reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_USED));         \
            const projection::u64 b_end = used < b_start + chunk_b ? used : b_start + chunk_b;             \
            const projection::u64 local_row = (projection::u64)blockIdx.x * 8u + (threadIdx.x >> 5);       \
            const projection::u64 block = b_start + local_row / SEISMIC_DIM_T;                             \
            if (block >= b_end)                                                                            \
                return;                                                                                    \
            const projection::u64 lane = local_row % SEISMIC_DIM_T;                                        \
            if (ROUTED_BLOCK_ORDER(block)[lane * SEISMIC_ORDER_STRIDE_1] < 0 ||                            \
                EXPERT_SLOT(ROUTED_BLOCK_EXPERT(block)) == -1)                                             \
                return;                                                                                    \
            if constexpr (SEISMIC_STATIC_RHT != 0) {                                                       \
                rht_quantize_row_s8_warp<DOWN_ENTRIES, DOWN_GROUP64>(                                      \
                    ROUTED_RHT_PRODUCT_PTR + local_row * SEISMIC_DIM_F * Act::bytes,                       \
                    (projection::u32)local_row, SEISMIC_DIM_F,                                             \
                    static_cast<unsigned long long>(SEISMIC_PARAM_RHT_SEED),                               \
                    static_cast<unsigned int>(SEISMIC_PARAM_RHT_LAYER),                                    \
                    SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),                                     \
                    reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)));       \
            } else {                                                                                       \
                projection::stage_row_s8_warp<DOWN_ENTRIES, DOWN_GROUP64>(                                 \
                    projection::Plain<Act, projection::AllRows>{                                           \
                        SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT),                                       \
                        SEISMIC_DIM_F, projection::AllRows{}},                                             \
                    (projection::u32)local_row, SEISMIC_DIM_F,                                             \
                    SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES),                                     \
                    reinterpret_cast<float2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS)));       \
            }                                                                                              \
        } else if constexpr (SEISMIC_DIM_F <= 8192) {                                                      \
            const projection::u64 used =                                                                   \
                (projection::u64)*reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_USED));         \
            const projection::u64 b_end = used < b_start + chunk_b ? used : b_start + chunk_b;             \
            const projection::u64 local_row = (projection::u64)blockIdx.x * 8u + (threadIdx.x >> 5);       \
            const projection::u64 block = b_start + local_row / SEISMIC_DIM_T;                             \
            if (block >= b_end)                                                                            \
                return;                                                                                    \
            const projection::u64 lane = local_row % SEISMIC_DIM_T;                                        \
            if (ROUTED_BLOCK_ORDER(block)[lane * SEISMIC_ORDER_STRIDE_1] < 0 ||                            \
                EXPERT_SLOT(ROUTED_BLOCK_EXPERT(block)) == -1)                                             \
                return;                                                                                    \
            projection::form_operands_in_place_warp<                                                       \
                projection::GemmOperandsOf<OPERAND, packets::W2>, DOWN_RECIPE,                             \
                typename projection::GemmOperandsOf<OPERAND, packets::W0, packets::W1>::Storage,           \
                SEISMIC_DIM_F>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT), (projection::u32)local_row);   \
        } else {                                                                                           \
            const projection::u64 block = b_start + blockIdx.x / SEISMIC_DIM_T;                            \
            const projection::u64 lane = blockIdx.x % SEISMIC_DIM_T;                                       \
            if (ROUTED_BLOCK_ORDER(block)[lane * SEISMIC_ORDER_STRIDE_1] < 0 ||                            \
                EXPERT_SLOT(ROUTED_BLOCK_EXPERT(block)) == -1)                                             \
                return;                                                                                    \
            projection::form_operands_in_place<                                                            \
                projection::GemmOperandsOf<OPERAND, packets::W2>, DOWN_RECIPE,                             \
                typename projection::GemmOperandsOf<OPERAND, packets::W0, packets::W1>::Storage,           \
                SEISMIC_DIM_F, 256>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT), blockIdx.x);              \
        }                                                                                                  \
    } while (0)

#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_QUANTIZE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_quantize_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(0);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_QUANTIZE1
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_quantize1_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(1);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_QUANTIZE2
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_quantize2_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(2);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_QUANTIZE3
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_quantize3_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(3);
}
#endif

#define ROUTED_EXPERTS_RHT_BODY(CHUNK)                                                                     \
    do {                                                                                                   \
        using ProductElem = typename projection::GemmOperandsOf<OPERAND, packets::W0, packets::W1>::Storage; \
        const projection::u64 chunk_b = (SEISMIC_DIM_B + SEISMIC_STATIC_CD - 1) / SEISMIC_STATIC_CD;       \
        const projection::u64 b_start = static_cast<projection::u64>(CHUNK) * chunk_b;                     \
        const projection::u64 b_end = b_start + chunk_b < SEISMIC_DIM_B ? b_start + chunk_b : SEISMIC_DIM_B; \
        const int used_blocks = reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_USED))[0];        \
        const projection::u64 local_block = blockIdx.y;                                                    \
        const projection::u64 block = b_start + local_block;                                               \
        if (used_blocks <= 0 || block >= b_end || block >= static_cast<projection::u64>(used_blocks))      \
            return;                                                                                        \
        const projection::u64 tile_row = blockIdx.z;                                                       \
        if (ROUTED_BLOCK_ORDER(block)[tile_row * SEISMIC_ORDER_STRIDE_1] < 0 ||                            \
            EXPERT_SLOT(ROUTED_BLOCK_EXPERT(block)) == -1)                                                 \
            return;                                                                                        \
        const projection::u64 local_row = local_block * SEISMIC_DIM_T + tile_row;                          \
        const projection::u64 f_block = blockIdx.x;                                                        \
        const unsigned int lane = threadIdx.x;                                                             \
        const projection::u64 col = f_block * 256ull + static_cast<projection::u64>(lane) * 8ull;          \
        projection::u8 *base_product =                                                                     \
            GROUPED_S8 ? ROUTED_RHT_PRODUCT_PTR : SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT);             \
        projection::u8 *row_ptr = base_product + local_row * SEISMIC_DIM_F * ProductElem::bytes;           \
        float v[8], lo[4], hi[4];                                                                          \
        element::span<ProductElem, 4, false>(row_ptr, col, lo);                                            \
        element::span<ProductElem, 4, false>(row_ptr, col + 4ull, hi);                                     \
        for (unsigned int j = 0u; j < 4u; ++j) { v[j] = lo[j]; v[j + 4u] = hi[j]; }                        \
        rht::fwht_256_warp(v, static_cast<unsigned long long>(SEISMIC_PARAM_RHT_SEED),                     \
                           static_cast<unsigned int>(SEISMIC_PARAM_RHT_LAYER), 1u,                         \
                           static_cast<unsigned int>(f_block), lane);                                      \
        for (unsigned int j = 0u; j < 4u; ++j) { lo[j] = v[j]; hi[j] = v[j + 4u]; }                        \
        const auto out = element::out_over_scratch<ProductElem>(row_ptr);                                  \
        out.template put_span<4>(col, lo);                                                                 \
        out.template put_span<4>(col + 4ull, hi);                                                          \
    } while (0)

#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT
template <unsigned INT8, unsigned OPERAND>
__global__ void routed_experts_rht(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_RHT_BODY(0);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT1
template <unsigned INT8, unsigned OPERAND>
__global__ void routed_experts_rht1(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_RHT_BODY(1);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT2
template <unsigned INT8, unsigned OPERAND>
__global__ void routed_experts_rht2(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_RHT_BODY(2);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT3
template <unsigned INT8, unsigned OPERAND>
__global__ void routed_experts_rht3(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_RHT_BODY(3);
}
#endif

#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT_QUANTIZE
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_rht_quantize_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(0);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT_QUANTIZE1
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_rht_quantize1_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(1);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT_QUANTIZE2
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_rht_quantize2_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(2);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_RHT_QUANTIZE3
template <unsigned INT8, unsigned K64, unsigned OPERAND>
__device__ void routed_experts_rht_quantize3_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_QUANTIZE_BODY(3);
}
#endif

#define ROUTED_EXPERTS_DOWN_BODY(CHUNK)                                                                    \
    do {                                                                                                   \
        constexpr bool S8 = GROUPED_S8;                                                                    \
        using Operands = projection::GemmOperandsOf<OPERAND, packets::W2>;                                 \
        extern __shared__ uint4 dynamic_shared[];                                                          \
        const projection::u64 chunk_b = (SEISMIC_DIM_B + SEISMIC_STATIC_CD - 1) / SEISMIC_STATIC_CD;       \
        const uint2 tile = reinterpret_cast<const uint2 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_TILES))      \
            [(BM == DOWN_BM ? 0ul : chunk_b) + blockIdx.z];                                                \
        const projection::u64 block = tile.x;                                                              \
        const projection::u32 live = tile.y;                                                               \
        if ((projection::u64)blockIdx.y * DOWN_BM >= live)                                                 \
            return;                                                                                        \
        const int expert = ROUTED_BLOCK_EXPERT(block);                                                     \
        const int slot = EXPERT_SLOT(expert);                                                              \
        if (slot == -1)                                                                                    \
            return;                                                                                        \
        const projection::u64 b_start = (projection::u64)(CHUNK) * chunk_b;                                \
        const projection::u64 rows = (block - b_start) * SEISMIC_DIM_T;                                    \
        const auto epi = projection::scaling<(SEISMIC_DIM_DS != 0), (SEISMIC_DIM_DR > 1), false>::wrap(    \
            routed::BlockStore<Act>{SEISMIC_RESULT_0_OUT.offset(block * SEISMIC_RESULT_0_STRIDE_0),        \
                                    SEISMIC_RESULT_0_STRIDE_0, SEISMIC_RESULT_0_STRIDE_1,                  \
                                    (projection::u32)SEISMIC_DIM_T},                                       \
            projection::scale_ref<(SEISMIC_DIM_DR > 1)>(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE),            \
                                                        SEISMIC_DIM_DS, SEISMIC_DOWN_SCALE_STRIDE_0,       \
                                                        (projection::u64)expert,                           \
                                                        SEISMIC_DOWN_SCALE_STRIDE_1),                      \
            projection::ScaleRef<false>{1.0f});                                                            \
        const auto source = projection::gemm_source<S8, DOWN_ENTRIES, DOWN_GROUP64>(                       \
            S8 ? SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_CODES) + rows * SEISMIC_DIM_F                  \
               : SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT) + rows * SEISMIC_DIM_F * 2,                   \
            SEISMIC_DIM_F,                                                                                 \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PRODUCT_GROUPS) + rows * (SEISMIC_DIM_F / 32) * 8,          \
            SEISMIC_DIM_F);                                                                                \
        routed::routed_gemm<DOWN_BM, S8, Operands>(                                                        \
            reinterpret_cast<projection::u8 *>(dynamic_shared), source, live, SEISMIC_DIM_F, blockIdx.x,   \
            SEISMIC_DIM_H,                                                                                 \
            PACKETS_MATRIX(KERNEL_W2, (slab::Experts{SEISMIC_PTR(SEISMIC_BUFFER_RECORDS_DOWN),             \
                                                     SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN)}              \
                                           .matrix(slab::Source{slot}))),                                  \
            projection::NoWeight{}, epi);                                                                  \
    } while (0)

#if defined(SEISMIC_FORMING_ROUTED_EXPERTS_DOWN) || defined(SEISMIC_FORMING_ROUTED_EXPERTS_DOWN1) ||       \
    defined(SEISMIC_FORMING_ROUTED_EXPERTS_DOWN2) || defined(SEISMIC_FORMING_ROUTED_EXPERTS_DOWN3)
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM, unsigned DOWN_BM>
__host__ __device__ constexpr int routed_experts_down_min_blocks() {
    using Operands = projection::GemmOperandsOf<OPERAND, packets::W2>;
    return routed::routed_min_blocks<DOWN_BM, 128u, GROUPED_S8, Operands, packets::W2>();
}
#undef WRITTEN_GRID_LAUNCH_BOUNDS
#define WRITTEN_GRID_LAUNCH_BOUNDS(...)                                                                    \
    __launch_bounds__(256, routed_experts_down_min_blocks<__VA_ARGS__>())
#endif

#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_DOWN
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM, unsigned DOWN_BM>
__device__ void routed_experts_down_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_DOWN_BODY(0);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_DOWN1
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM, unsigned DOWN_BM>
__device__ void routed_experts_down1_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_DOWN_BODY(1);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_DOWN2
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM, unsigned DOWN_BM>
__device__ void routed_experts_down2_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_DOWN_BODY(2);
}
#endif
#ifdef SEISMIC_FORMING_ROUTED_EXPERTS_DOWN3
template <unsigned INT8, unsigned K64, unsigned OPERAND, unsigned BM, unsigned DOWN_BM>
__device__ void routed_experts_down3_block(SEISMIC_KERNEL_PARAMS) {
    ROUTED_EXPERTS_DOWN_BODY(3);
}
#endif
