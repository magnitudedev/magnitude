// Shared pieces of the routed (mixture-of-experts) CUDA entries built on the
// projection family (`routed_expand`, `_output`, `_experts`): the record an
// expert's weights are read from and the grouped blocks' row source. The
// counterpart of `metal/lib/routed/routed.h`. An expert-stacked weight is a
// record port, bound as its records' address table, and an expert's weights
// are rows 0.. of its record's base (`slab::region(table, record)`,
// `PACKETS_RECORD`), wherever that record lies.

#include <seismic/slab.cuh>
#include "../core/arrive.cuh"
#include "decode.cuh"

namespace routed {

using element::u16;
using element::u32;
using element::u64;
using element::u8;

// L2-coherent loads for intra-launch sibling-block published activations
// (coherent after `arrive::last`'s `__threadfence()`, unlike `ld.global.nc` or
// L1-cached plain loads).
template <class Act>
__device__ __forceinline__ float load_published(const typename Act::storage *ptr) {
    return Act::load(__ldcg(ptr));
}

template <class Act>
__device__ __forceinline__ void load_published4(const typename Act::storage *ptr, float (&vals)[4]) {
    if constexpr (Act::bytes == 4) {
        const float4 raw = __ldcg(reinterpret_cast<const float4 *>(ptr));
        vals[0] = raw.x;
        vals[1] = raw.y;
        vals[2] = raw.z;
        vals[3] = raw.w;
    } else {
        const uint2 raw = __ldcg(reinterpret_cast<const uint2 *>(ptr));
        vals[0] = Act::load(static_cast<typename Act::storage>(raw.x & 0xffffu));
        vals[1] = Act::load(static_cast<typename Act::storage>(raw.x >> 16));
        vals[2] = Act::load(static_cast<typename Act::storage>(raw.y & 0xffffu));
        vals[3] = Act::load(static_cast<typename Act::storage>(raw.y >> 16));
    }
}

// The live rows of a grouped block: its `order` entries are one expert's rows
// followed by -1 padding, so the count is the index of the first -1.
__device__ __forceinline__ u32 block_rows(const int *order, u64 stride, u32 rows) {
    if (rows > 0u && order[(u64)(rows - 1u) * stride] >= 0)
        return rows;
    u32 low = 0, high = rows;
    while (low < high) {
        const u32 middle = (low + high) / 2;
        if (order[middle * stride] >= 0)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

// The activation rows of a coalesced grouped super-block (a GEMM row source
// over `rows`, the A rows or their s8 rows, `projection::gemm_source`): tile
// row m reads row order[m / tile_rows, m % tile_rows] of `rows`, starting from
// the super-block's first block. The GEMM reads only the super-block's live rows.
template <class Rows> struct GroupedRows {
    Rows rows;
    const int *order;
    u64 order_stride_0;
    u64 order_stride_1;
    u32 tile_rows;
    __device__ __forceinline__ u64 at(u64 m) const {
        if ((tile_rows & (tile_rows - 1u)) == 0u) {
            const u32 shift = (u32)__ffs((int)tile_rows) - 1u;
            const u64 block = m >> shift;
            const u64 lane = m & (u64)(tile_rows - 1u);
            return (u64)order[block * order_stride_0 + lane * order_stride_1];
        }
        const u64 block = m / tile_rows;
        const u64 lane = m % tile_rows;
        return (u64)order[block * order_stride_0 + lane * order_stride_1];
    }
    __device__ __forceinline__ const u8 *row(u64 m) const { return rows.row(at(m)); }
    __device__ __forceinline__ const float2 *groups_of(u64 m) const { return rows.groups_of(at(m)); }
    __device__ __forceinline__ bool wide() const { return rows.wide(); }
    __host__ __device__ static constexpr bool entries() { return Rows::entries(); }
    __host__ __device__ static constexpr bool group64() { return Rows::group64(); }
};
template <class Rows>
__device__ __forceinline__ GroupedRows<Rows> grouped_rows(const Rows &rows, const int *order, u64 order_stride_0,
                                                          u64 order_stride_1, u32 tile_rows) {
    return GroupedRows<Rows>{rows, order, order_stride_0, order_stride_1, tile_rows};
}

// Epilogue storing a coalesced super-block's rows into [B, T, H] starting at
// the super-block's first block: row m writes block m / tile_rows, lane
// m % tile_rows.
template <class E> struct BlockStore {
    element::Out<E> out;
    u64 block_stride;
    u64 row_stride;
    u32 tile_rows;
    using TargetElement = E;
    __device__ __forceinline__ bool is_aligned16() const {
        return ((reinterpret_cast<u64>(out.stored(0)) | (block_stride * E::bytes) | (row_stride * E::bytes)) & 15u) == 0u;
    }
    __device__ __forceinline__ element::Out<E> row_out(u32 m) const {
        const u32 block = m / tile_rows;
        const u32 lane = m % tile_rows;
        return out.offset((u64)block * block_stride + (u64)lane * row_stride);
    }
    __device__ static __forceinline__ float eval(float value, float) { return value; }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float value, float) const {
        row_out(m).put(n, value);
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        row_out(m).put2(n, first, second);
    }
};

// Decode choices that read one record (M <= VERIFY_ROWS rows of K choices, a row's
// choices distinct records). A choice's record is named by `record(c)` for choice
// c = m * K + k (`decode_source`: a bank or tier record, or -1 for none). Choice c
// computes when it is the first of the choices reading its record, once for every
// choice reading it: a GEMV row per choice, whose result does not depend on its
// neighbours, so each choice's bits are those of its own one-row GEMV. A choice
// reading no record is its own group (it zeroes its product, whatever other rows
// do). Routes are read from L2 (another launch wrote them).
__device__ __forceinline__ int route(const int *routes, u64 row_stride, u64 slot_stride, u32 slots, u32 choice) {
    return __ldcg(routes + (choice / slots) * row_stride + (choice % slots) * slot_stride);
}

// A choice's grouping identity in a gathered decode launch: its expert, the
// record code it reads (-1 for none), and whether it is active in this pass.
struct ChoiceKey {
    int expert;
    int record;
    bool active;
};

// A gathered choice's expert and the GEMV rows of its choices, in the
// block's shared memory (`gather`): row r reads the activation row at
// element offset rows[r] and publishes into the product at element offset
// products[r], `count` rows.
struct Gathered {
    int expert;
    u32 count;
    u64 rows[SEISMIC_CONST_VERIFY_ROWS], products[SEISMIC_CONST_VERIFY_ROWS];
};

// Block-collective, by every thread before any leaves: warp 0 resolves
// whether `choice` is the first active choice of its (expert, record)
// (inactive choices do not run and do not shadow active ones; an active
// choice reading no record is its own singleton group), and where it is,
// gathers its expert and every active choice sharing it into `table`:
// choice (m, k) reads activation row at m * `row0` + k * `row1` and
// publishes at m * `product0` + k * `product1`. The forms run at most
// VERIFY_ROWS rows, a row's choices distinct records, so `table` is never
// full when another choice is found; one found then breaks that invariant,
// and the block traps rather than drop it.
template <class Key>
__device__ __forceinline__ bool gather(Gathered &table, Key key, u32 rows, u32 slots, u32 choice,
                                       u64 row0, u64 row1, u64 product0, u64 product1) {
    if (threadIdx.x < 32u) {
        const u32 lane = threadIdx.x;
        ChoiceKey mine{};
        if (lane == 0u)
            mine = key(choice);
        mine.expert = __shfl_sync(0xffffffffu, mine.expert, 0);
        mine.record = __shfl_sync(0xffffffffu, mine.record, 0);
        mine.active = __shfl_sync(0xffffffffu, mine.active ? 1 : 0, 0) != 0;

        u32 count = 0u;
        if (mine.active) {
            if (mine.record == -1) {
                if (lane == 0u) {
                    const u64 m = choice / slots, k = choice % slots;
                    table.rows[0] = m * row0 + k * row1;
                    table.products[0] = m * product0 + k * product1;
                }
                count = 1u;
            } else {
                const u32 total = rows * slots;
                const u32 lt_mask = (1u << lane) - 1u;
                for (u32 base = 0u; base < total; base += 32u) {
                    const u32 c = base + lane;
                    bool match = false;
                    if (c < total) {
                        if (c == choice) {
                            match = true;
                        } else {
                            const ChoiceKey other = key(c);
                            match = other.active && other.expert == mine.expert && other.record == mine.record;
                        }
                    }
                    const u32 mask = __ballot_sync(0xffffffffu, match);
                    const u32 earlier_mask =
                        base >= choice ? 0u : (choice - base >= 32u ? 0xffffffffu : (1u << (choice - base)) - 1u);
                    if ((mask & earlier_mask) != 0u) {
                        count = 0u;
                        break;
                    }
                    const u32 chunk_hits = __popc(mask);
                    if (chunk_hits != 0u) {
                        if (count + chunk_hits > (u32)SEISMIC_CONST_VERIFY_ROWS)
                            __trap();
                        if (match) {
                            const u32 pos = count + __popc(mask & lt_mask);
                            const u64 m = c / slots, k = c % slots;
                            table.rows[pos] = m * row0 + k * row1;
                            table.products[pos] = m * product0 + k * product1;
                        }
                        count += chunk_hits;
                    }
                }
            }
        }
        if (lane == 0u) {
            table.expert = mine.expert;
            table.count = count;
        }
    }
    __syncthreads();
    return table.count != 0u;
}

template <class Key>
__device__ __forceinline__ bool gather(Gathered &table, Key key, const int *, u64, u64,
                                       u32 rows, u32 slots, u32 choice, u64 row_stride, u64 product0, u64 product1) {
    return gather(table, key, rows, slots, choice, row_stride, 0, product0, product1);
}

// A gathered GEMV's epilogue: `Epi` (its row stride 0) with row m
// publishing at element offset offsets[m] (`Gathered::products`).
template <class Epi> struct ChoiceRows {
    Epi epi;
    const u64 *offsets;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float a, float b) const { epi(0, offsets[m] + n, a, b); }
    __device__ __forceinline__ void pair(u32 m, u64 n, float a0, float a1, float b0, float b1) const {
        projection::epilogue_pair(epi, 0, offsets[m] + n, a0, a1, b0, b1, 0);
    }
};

// Activation rows read in place at element offsets: GEMV row r reads
// x[offsets[r] ..].
struct GatheredRows {
    const u8 *__restrict__ x;
    const u64 *__restrict__ offsets;
    static constexpr bool STAGED = false;
    static constexpr int FACTORS = 0;
    __device__ __forceinline__ void prepare_row(float *, u32, float *) const {}
    __device__ __forceinline__ float value(const float *, u32 m, u64 k) const {
        return projection::Act::round(element::at<projection::Act>(x, offsets[m] + k));
    }
    __device__ __forceinline__ u32 pair(const float *, u32 m, u64 k) const {
        return *reinterpret_cast<const u32 *>(x + (offsets[m] + k) * 2);
    }
    __device__ __forceinline__ uint2 quad(const float *, u32 m, u64 k) const {
        return *reinterpret_cast<const uint2 *>(x + (offsets[m] + k) * 2);
    }
    __device__ __forceinline__ uint4 octet(const float *, u32 m, u64 k) const {
        return *reinterpret_cast<const uint4 *>(x + (offsets[m] + k) * 2);
    }
    __device__ __forceinline__ const u8 *packed_row(u32 m) const { return x + offsets[m] * 2; }
};

// Packed NVFP4 operand row size (16-byte aligned) and compile-time eligibility
// for in-block shared-memory operand packing in gathered M = 2..8 decode.
__host__ __device__ constexpr u64 inblock_packed_row_bytes(u64 K) {
    return (K / 2ull + K / 16ull + 4ull + 15ull) & ~15ull;
}

template <int RECIPE> __host__ __device__ constexpr bool gathered_inblock_op(u64 K) {
    if constexpr (projection::FP4_MMA && (RECIPE == 1 || RECIPE == 2)) {
        constexpr u64 group_limit =
            SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP < 49152ull ? SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP : 49152ull;
        constexpr u64 limit = group_limit > 4096ull ? group_limit - 4096ull : 0ull;
        return 8ull * inblock_packed_row_bytes(K) <= limit;
    } else {
        return false;
    }
}

// Pack `count <= max_rows` NVFP4 operand rows from `src` at element offsets
// `offset_of(r)` into dynamic shared memory, returning `PackedPlain`.
template <int RECIPE, class RowOffset>
__device__ __forceinline__ projection::PackedPlain pack_inblock_rows(const u8 *src, RowOffset offset_of, u32 count,
                                                                     u32 max_rows, u64 K) {
    static_assert(RECIPE == 1 || RECIPE == 2, "in-block packing requires NVFP4 operands");
    const u64 row_bytes = inblock_packed_row_bytes(K);
    if (count > max_rows)
        __trap();
    projection::require_dynamic_shared((u64)max_rows * row_bytes);
    extern __shared__ uint4 dynamic_shared[];
    u8 *const buf = reinterpret_cast<u8 *>(dynamic_shared);
    using Raw = projection::Plain<projection::Act, projection::AllRows>;
    if ((K & 15ull) == 0ull && (blockDim.x & 31u) == 0u && blockDim.x >= 32u) {
        const u32 warp = threadIdx.x >> 5;
        const u32 warps = blockDim.x >> 5;
        for (u32 r = warp; r < count; r += warps) {
            const Raw row{src + offset_of(r) * 2ull, 0ull, projection::AllRows{}};
            projection::form_packed_row_warp_unbuffered(projection::Operands<RECIPE, Raw>{row}, 0u, K,
                                                        buf + (u64)r * row_bytes);
        }
        __syncthreads();
    } else {
        for (u32 r = 0u; r < count; ++r) {
            const Raw row{src + offset_of(r) * 2ull, 0ull, projection::AllRows{}};
            projection::form_packed_row(projection::Operands<RECIPE, Raw>{row}, 0u, K, buf + (u64)r * row_bytes);
            __syncthreads();
        }
    }
    return projection::PackedPlain{buf, row_bytes / 2ull};
}

// Run a segment GEMV using `pack_inblock_rows<RECIPE>` over dynamic SMEM,
// optionally bracketing the packing with `seismic_dependency_start()`.
template <class Shape, int RECIPE, bool WAIT_DEP, class Shared, class RowOffset, class W0, class W1, class Epi>
__device__ __forceinline__ void gemv_inblock(Shared &shared, const u8 *raw_src, RowOffset offset_of, u32 count,
                                             u32 max_rows, u64 K, u64 group, u64 N, W0 w0, W1 w1, const Epi &epi) {
    const auto ready = [&]() {
        if constexpr (WAIT_DEP)
            seismic_dependency_start();
        return pack_inblock_rows<RECIPE>(raw_src, offset_of, count, max_rows, K);
    };
    projection::gemv_segment_ready<Shape>(shared, ready, count, K / 64, group, N, w0, w1, epi);
}

// Compile-time eligibility for in-block warp-parallel RHT256 staging in
// gathered M = 2..8 Trellis `summed` decode (`routed_output*`, 8 * max(F,S) * 2
// <= INBLOCK_SMEM_LIMIT, e.g. 8 KiB for Qwen4 F=S=512).
template <class W0, class W1> __host__ __device__ constexpr bool gathered_inblock_rht(u64 F, u64 S) {
    if constexpr (projection::IsTrellisWeight<W0>::value && projection::IsTrellisWeight<W1>::value) {
        constexpr u64 group_limit =
            SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP < 49152ull ? SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP : 49152ull;
        constexpr u64 limit = group_limit > 4096ull ? group_limit - 4096ull : 0ull;
        const u64 max_k = F > S ? F : S;
        return 8ull * max_k * 2ull <= limit;
    } else {
        return false;
    }
}

// Warp-parallel in-block RHT256 staging of `count <= max_rows` activation rows
// from `src` at element offsets `offset_of(r)` into dynamic shared memory,
// returning `Plain<Act, AllRows>` over SMEM.
template <int RHT_MODE, class RowOffset>
__device__ __forceinline__ projection::Plain<projection::Act, projection::AllRows>
rht_inblock_rows(const u8 *src, RowOffset offset_of, u32 count, u32 max_rows, u64 K) {
    if (count > max_rows)
        __trap();
    projection::require_dynamic_shared((u64)max_rows * K * 2ull);
    extern __shared__ uint4 dynamic_shared[];
    u8 *const buf = reinterpret_cast<u8 *>(dynamic_shared);
    if constexpr (RHT_MODE != 0) {
        if (K % 256ull != 0ull)
            __trap();
        using Raw = projection::Plain<projection::Act, projection::AllRows>;
        const u32 warp = threadIdx.x >> 5;
        const u32 lane = threadIdx.x & 31u;
        const u32 warps = blockDim.x >> 5;
        const u64 blocks = K / 256ull;
        const u64 total_blocks = (u64)count * blocks;
        for (u64 rb = warp; rb < total_blocks; rb += warps) {
            const u32 r = (u32)(rb / blocks);
            const u64 blk = (rb % blocks) * 256ull;
            const u64 col = blk + (u64)lane * 8ull;
            const Raw row{src + offset_of(r) * 2ull, 0ull, projection::AllRows{}};
            float vals[8];
            if (row.can_vec4(0u)) {
                float lo4[4], hi4[4];
                row.value4(nullptr, 0u, col, lo4);
                row.value4(nullptr, 0u, col + 4ull, hi4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    vals[j] = lo4[j];
                    vals[j + 4] = hi4[j];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    vals[j] = row.value(nullptr, 0u, col + (u64)j);
            }
            rht::fwht_256_warp_mode<RHT_MODE>(vals, lane);
            float out_lo[4] = {vals[0], vals[1], vals[2], vals[3]};
            float out_hi[4] = {vals[4], vals[5], vals[6], vals[7]};
            const element::Out<projection::Act> dst =
                element::out_over_scratch<projection::Act>(buf + (u64)r * K * 2ull);
            dst.template put_span<4>(col, out_lo);
            dst.template put_span<4>(col + 4ull, out_hi);
        }
        __syncthreads();
    }
    return projection::Plain<projection::Act, projection::AllRows>{buf, K, projection::AllRows{}};
}

template <class Shape, int RHT_MODE, bool WAIT_DEP, class Shared, class RowOffset, class W0, class W1, class Epi>
__device__ __forceinline__ void gemv_inblock_rht(Shared &shared, const u8 *raw_src, RowOffset offset_of, u32 count,
                                                 u32 max_rows, u64 K, u64 group, u64 N, W0 w0, W1 w1, const Epi &epi) {
    const auto ready = [&]() {
        if constexpr (WAIT_DEP)
            seismic_dependency_start();
        return rht_inblock_rows<RHT_MODE>(raw_src, offset_of, count, max_rows, K);
    };
    projection::gemv_segment_ready<Shape>(shared, ready, count, K / 64, group, N, w0, w1, epi);
}

// Run a gathered segment GEMV either by packing rows in-block (`INBLOCK`),
// rotating rows in-block (`RHT_INBLOCK`), or reading pre-staged `GatheredRows`.
template <class Shape, bool INBLOCK, int RECIPE, bool WAIT_DEP, int RHT_MODE = 0, bool RHT_INBLOCK = false,
          class Shared, class W0, class W1, class Epi>
__device__ __forceinline__ void gemv_gathered_or_inblock(Shared &shared, const Gathered &table, const u8 *raw_src,
                                                           const u8 *staged_src, u32 max_rows, u64 K, u64 group,
                                                           u64 N, W0 w0, W1 w1, const Epi &epi) {
    if constexpr (INBLOCK) {
        gemv_inblock<Shape, RECIPE, WAIT_DEP>(
            shared, raw_src, [&](unsigned r) { return table.rows[r]; }, table.count, max_rows, K, group, N, w0, w1,
            epi);
    } else if constexpr (RHT_INBLOCK && RHT_MODE != 0) {
        gemv_inblock_rht<Shape, RHT_MODE, WAIT_DEP>(
            shared, raw_src, [&](unsigned r) { return table.rows[r]; }, table.count, max_rows, K, group, N, w0, w1,
            epi);
    } else {
        const GatheredRows rows{staged_src, table.rows};
        if constexpr (WAIT_DEP) {
            projection::gemv_segment_ready<Shape>(shared, projection::after_dependency(rows), table.count, K / 64,
                                                  group, N, w0, w1, epi);
        } else {
            projection::gemv_segment<Shape>(shared, rows, table.count, K / 64, group, N, w0, w1, epi);
        }
    }
}

// The grouped expert GEMMs (`routed_experts`, `routed_experts_up`): block
// tiles of BM rows (32, 64, or 128, derived from problem shape/occupancy via
// `SEISMIC_TUNE_BM`) x 128 columns, one warp row: 3 stages (ROTATE=1) at
// BM=32 for pipeline hiding on narrow/short-K experts, 2 stages (ROTATE=1) at
// BM=64 so paired 4-bit weights fit <= 48 KB SMEM for 2 CTAs/SM, and 2 stages
// (ROTATE=2, matching dense `LargeGemm<2>`) at BM=128 for wide experts.
// Consecutive full T-row blocks of the same expert are coalesced into one
// super-block of up to BM rows in `expert_grids`, while empty m16 tiles
// in partial super-blocks are skipped by `live_tiles` inside `gemm_segment`
// / `gemm_segment_s8`.
template <u32 BM, int ROTATE = (BM == 128 ? 2 : 1), int STAGES = (BM >= 64 ? 2 : 3)>
using RoutedShapeOf =
    projection::GemmShape<BM, 1, 8, STAGES, false, ROTATE>;

template <u32 BM, bool S8, class WA, class WB = projection::NoWeight>
__host__ __device__ constexpr int routed_stages() {
    if constexpr (BM < 64u)
        return 3;
    else if constexpr (BM == 64u && S8 && element::Same<WB, projection::NoWeight>::value &&
                       SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP >= 98304) {
        return RoutedShapeOf<64u, 1, 3>::template LAYOUT_BYTES<WA, WB, true, false, false> <= 49152 ? 3 : 2;
    } else
        return 2;
}

template <u32 BM, bool S8, class Operands, class WA, class WB = projection::NoWeight>
__host__ __device__ constexpr bool routed_w4a16_fits_2cta() {
    if constexpr (projection::FP4_MMA && !S8 && !Operands::FP4 && !Operands::MXFP8 &&
                  !projection::is_scaled_gemm<WA>() && !WA::DENSE &&
                  (element::Same<WB, projection::NoWeight>::value ||
                   (!projection::is_scaled_gemm<WB>() && !WB::DENSE))) {
        return RoutedShapeOf<BM>::template LAYOUT_BYTES<WA, WB, S8, Operands::FP4, Operands::MXFP8> <= 49152;
    } else
        return false;
}

template <u32 BM, class WA, class WB = projection::NoWeight>
__host__ __device__ constexpr bool routed_s8_fits_2cta() {
    // Multi-plane paired Trellis (el4p3/el4p4) exceeds the 128-reg/thread cap
    // of 2-CTA BM=64 residency and spills 48-128 B/thread; keep it at 1 CTA/SM.
    constexpr bool WIDE_PAIRED_TRELLIS =
        projection::IsTrellisWeight<WA>::value && !element::Same<WB, projection::NoWeight>::value &&
        sizeof(typename WA::Super) > 48ull;
    if constexpr (BM <= 64u && SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP >= 98304 && !WIDE_PAIRED_TRELLIS) {
        constexpr int STAGES = routed_stages<BM, true, WA, WB>();
        return RoutedShapeOf<BM, 1, STAGES>::template LAYOUT_BYTES<WA, WB, true, false, false> <= 49152;
    } else
        return false;
}

// Minimum resident blocks/SM for grouped expert GEMM launches: 2 CTAs/SM for
// FP4/MXFP8, for BM <= 64 INT8 tiles whose shared layout fits two CTAs within
// 100 KiB SMEM (`<= 48 KiB`, <= 64 acc regs/thread), and for unscaled
// W4A16/W8A16 weights whose shared layout fits two CTAs (`<= 48 KiB`).
template <unsigned BM, unsigned MAX_BM, bool S8, class Operands, class WA, class WB = projection::NoWeight>
__host__ __device__ constexpr int routed_min_blocks() {
    if constexpr (BM > MAX_BM)
        return 1;
    else if constexpr (S8)
        return routed_s8_fits_2cta<BM, WA, WB>() ? 2 : 1;
    else if constexpr (Operands::FP4 || Operands::MXFP8 || routed_w4a16_fits_2cta<BM, S8, Operands, WA, WB>())
        return 2;
    else
        return 1;
}

template <u32 BM, bool S8, class Operands, class WA, class WB>
__host__ __device__ constexpr int routed_rotate() {
    return (BM == 128 && routed_w4a16_fits_2cta<BM, S8, Operands, WA, WB>()) ? 1 : (BM == 128 ? 2 : 1);
}

// One block of a grouped expert GEMM over `source` (A rows, or s8 rows where
// S8), on either path of `projection::gemm_rows`.
template <u32 BM, bool S8, class Operands, class Rows, class WA, class WB, class Epi,
          class RowMaxT = projection::NoRowAmax>
__device__ __forceinline__ void routed_gemm(u8 *shared, const Rows &source, u32 M,
                                            u64 K, u64 nblock, u64 rows,
                                            const WA &wa, const WB &wb, const Epi &epi,
                                            const RowMaxT &row_max = RowMaxT{}) {
    constexpr int ROTATE = routed_rotate<BM, S8, Operands, WA, WB>();
    constexpr int STAGES = routed_stages<BM, S8, WA, WB>();
    projection::gemm_rows<RoutedShapeOf<BM, ROTATE, STAGES>, S8, Operands>(
        shared, source, M, K, nblock, rows, wa, wb, epi, 0, 1, row_max);
}

// Wait-free last-arriver NVFP4 in-place quantization over the `m_rows` live
// rows of an expand tile (`global_row_base .. global_row_base + m_rows`),
// using exact per-row unsigned-max bits accumulated in `row_amax` across all
// `gridDim.x` N-CTAs and reusing `dynamic_shared` for coalesced 16-byte stores.
template <class DownOperands, int DOWN_RECIPE, class Act, u64 F, u32 BM>
__device__ __noinline__ void finish_expand_nvfp4_quantize(u8 *dynamic_shared, u8 *product_base, u32 *row_amax,
                                                          u32 *arrivals, u64 global_row_base, u32 m_rows) {
    __shared__ unsigned last_flag;
    if (gridDim.x > 1u) {
        const u64 arrival_idx = (u64)blockIdx.z * gridDim.y + blockIdx.y;
        if (!arrive::last(arrivals + arrival_idx, gridDim.x, &last_flag))
            return;
    } else {
        __syncthreads();
    }
    if (m_rows == 0u)
        return;
    constexpr u64 nblocks = F / 16ull;
    constexpr u64 codes_bytes = F / 2ull;
    constexpr u64 scales_bytes = F / 16ull;
    constexpr u64 warp_buf_bytes = (codes_bytes + scales_bytes + 15ull) & ~15ull;
    if constexpr (8ull * warp_buf_bytes <= 28672ull) {
        const u32 warp = threadIdx.x >> 5u;
        const u32 lane = threadIdx.x & 31u;
        constexpr u64 passes = (nblocks + 7ull) / 8ull;
        u8 *warp_smem = dynamic_shared + (u64)warp * warp_buf_bytes;
        u16 *s_codes = reinterpret_cast<u16 *>(warp_smem);
        u8 *s_scales = warp_smem + codes_bytes;
        for (u32 r = warp; r < m_rows; r += 8u) {
            const u64 global_row = global_row_base + r;
            u8 *row_ptr = product_base + global_row * F * 2ull;
            u32 amax_u = 0u;
            if (lane == 0u) {
                amax_u = __ldcg(row_amax + global_row);
                row_amax[global_row] = 0u;
            }
            amax_u = __shfl_sync(0xffffffffu, amax_u, 0);
            const float g = packets::nvfp4::global_scale<DOWN_RECIPE == 2>(__uint_as_float(amax_u));
            for (u64 p = 0ull; p < passes; ++p) {
                const u64 k = p * 128ull + (u64)lane * 4ull;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (k < F)
                    load_published4<Act>(reinterpret_cast<const typename Act::storage *>(row_ptr) + k, v);
                u8 sf;
                u16 packed4;
                projection::nvfp4_stage::quad_quantize_16_packed<DOWN_RECIPE == 2>(v, g, sf, packed4);
                if (k < F) {
                    s_codes[k >> 2] = packed4;
                    if ((lane & 3u) == 0u)
                        s_scales[k >> 4] = sf;
                }
            }
            __syncwarp();
            const u64 vec16 = codes_bytes >> 4;
            uint4 *dst4 = reinterpret_cast<uint4 *>(row_ptr);
            const uint4 *src4 = reinterpret_cast<const uint4 *>(s_codes);
            for (u64 i = lane; i < vec16; i += 32ull)
                dst4[i] = src4[i];
            const u64 total_u32 = codes_bytes >> 2;
            for (u64 i = (vec16 << 2) + lane; i < total_u32; i += 32ull)
                reinterpret_cast<u32 *>(row_ptr)[i] = reinterpret_cast<const u32 *>(s_codes)[i];
            u8 *scales_dst = row_ptr + projection::PackedRows::scales(F);
            const u64 scale_u32 = scales_bytes >> 2;
            for (u64 i = lane; i < scale_u32; i += 32ull)
                reinterpret_cast<u32 *>(scales_dst)[i] = reinterpret_cast<const u32 *>(s_scales)[i];
            for (u64 i = (scale_u32 << 2) + lane; i < scales_bytes; i += 32ull)
                scales_dst[i] = s_scales[i];
            if (lane == 0u)
                *reinterpret_cast<float *>(row_ptr + projection::PackedRows::global(F)) = g;
            __syncwarp();
        }
    } else {
        for (u32 r = 0u; r < m_rows; ++r) {
            const u64 global_row = global_row_base + r;
            if (threadIdx.x == 0u)
                row_amax[global_row] = 0u;
            __syncthreads();
            projection::form_operands_in_place<DownOperands, DOWN_RECIPE, Act, F, 256>(product_base,
                                                                                      (u32)global_row);
            __syncthreads();
        }
    }
}


// The source a decode expert entry reads choice (m, k)'s weights from, of
// expert `expert` (`decode_source`, routed.seismic): the expert itself
// without sources (`rows` 0, a resident layer), else the step's source
// (`sources`' SOURCE_RECORD row at strides `row_stride`, `choice_stride`): a
// bank record (the primary stack), a host tier record (the secondary, read
// in place over the link), or none (a choice that reads no record and
// contributes nothing; when is stated there).
__device__ __forceinline__ slab::Source decode_source(const u8 *sources, u64 rows, u64 row_stride,
                                                      u64 choice_stride, u64 m, u64 k, int expert) {
    return slab::Source{rows == 0 ? expert : reinterpret_cast<const int *>(sources)[m * row_stride + k * choice_stride]};
}

// A choice with no record's (`decode_source` -1) share of a decode GEMV's
// `rows` output rows: this block's (`Shape::GROUPS` tile groups of TPW
// 16-row tiles), each zeroed by `zero(n)`, by every thread of the block.
template <class Shape, class Zero> __device__ __forceinline__ void zero_block_rows(u64 rows, Zero zero) {
    constexpr u64 BLOCK_ROWS = (u64)Shape::GROUPS * Shape::TPW * 16;
    const u64 first = (u64)blockIdx.x * BLOCK_ROWS;
    for (u64 n = first + threadIdx.x; n < first + BLOCK_ROWS && n < rows; n += blockDim.x)
        zero(n);
}

__device__ __forceinline__ void write_grid(u8 *grid, u64 x, u64 y, u64 z) {
    int *words = reinterpret_cast<int *>(grid);
    words[0] = (int)x;
    words[1] = (int)y;
    words[2] = (int)z;
}

// The grids of an expert pass over rows[0] grouped rows and used[0] blocks
// of `tile_rows` rows (`routed_experts`, `routed_experts_up`): a stage block
// per row, a quantize block per 8 rows (Q_WARP) or per row, and the expand's
// and down's column blocks by their coalesced super-blocks (`tiles_out`:
// `[0..chunk_cap)` for expand, and when `DOWN_BM != EXPAND_BM`,
// `[chunk_cap..2*chunk_cap)` for down coalesced up to `DOWN_BM`; when
// `DOWN_BM == EXPAND_BM`, down reuses the single `[0..chunk_cap)` list).
// Dual-packed lists avoid empty `blockIdx.y` subtiles when `DOWN_BM > EXPAND_BM`,
// keeping persistent CTA load balanced on skewed/short routes. Executed by a
// 256-thread block so all `block_rows` binary searches run in parallel across
// 256-block chunks.
struct TileCoalescer {
    u64 groups;
    bool has_open;
    int open_expert;
    u64 open_b0;
    u32 open_live;
    u32 open_last;
    __device__ __forceinline__ void push(u64 b, int expert, u32 live, u32 tile_rows, u32 limit, uint2 *buf,
                                         u32 &buf_n) {
        if (has_open && open_last == tile_rows && expert == open_expert && open_live + tile_rows <= limit) {
            open_live += live;
            open_last = live;
        } else {
            if (has_open && open_live > 0u) {
                buf[buf_n++] = make_uint2((u32)open_b0, open_live);
                ++groups;
            }
            has_open = true;
            open_expert = expert;
            open_b0 = b;
            open_live = live;
            open_last = live;
        }
    }
    __device__ __forceinline__ u64 finish(uint2 *out) {
        if (has_open && open_live > 0u)
            out[groups++] = make_uint2((u32)open_b0, open_live);
        return groups;
    }
};

// Coalesced warp-wide search for the first `-1` padding entry in one block's
// `order` row: single-instruction `int4` read when `rows == 128` and unit
// 16B-aligned, warp ballot scan when unit-strided, scalar binary search fallback.
__device__ __forceinline__ u32 block_rows_warp(const int *order, u64 stride, u32 rows, u32 lane) {
    if (stride == 1ull && rows == 128u && (reinterpret_cast<u64>(order) & 15ull) == 0ull) {
        const int4 v = reinterpret_cast<const int4 *>(order)[lane];
        const u32 neg_mask = (v.x < 0 ? 1u : 0u) | (v.y < 0 ? 2u : 0u) | (v.z < 0 ? 4u : 0u) | (v.w < 0 ? 8u : 0u);
        const u32 has_neg = __ballot_sync(0xffffffffu, neg_mask != 0u);
        if (has_neg == 0u)
            return 128u;
        const u32 first_lane = static_cast<u32>(__ffs(has_neg) - 1);
        const u32 lane_mask = __shfl_sync(0xffffffffu, neg_mask, first_lane);
        return first_lane * 4u + static_cast<u32>(__ffs(lane_mask) - 1);
    }
    if (stride == 1ull) {
        for (u32 base = 0u; base < rows; base += 32u) {
            const u32 idx = base + lane;
            const bool is_neg = idx < rows && order[idx] < 0;
            const u32 ballot = __ballot_sync(0xffffffffu, is_neg);
            if (ballot != 0u)
                return base + static_cast<u32>(__ffs(ballot) - 1);
        }
        return rows;
    }
    return lane == 0u ? block_rows(order, stride, rows) : 0u;
}

template <u32 EXPAND_BM, u32 DOWN_BM, u32 Q_WARP, u32 CHUNK = 0>
__device__ __forceinline__ void expert_grids(const u8 *rows, const u8 *used_ptr, const int *blocks,
                                             u64 blocks_stride, const int *order, u64 order_stride_0,
                                             u64 order_stride_1, u64 tile_rows, u64 max_blocks, int chunk_div,
                                             u64 expand_columns, u64 down_columns, u8 *tiles_out, u8 *stage,
                                             u8 *expand, u8 *quantize, u8 *down) {
    static_assert(DOWN_BM >= EXPAND_BM && (DOWN_BM % EXPAND_BM) == 0,
                  "DOWN_BM must be a positive multiple of EXPAND_BM");
    const u64 grouped = (u64)*reinterpret_cast<const int *>(rows);
    const u64 used = (u64)*reinterpret_cast<const int *>(used_ptr);
    const u64 cd = chunk_div > 1 ? (u64)chunk_div : 1;
    const u64 chunk_cap = (max_blocks + cd - 1) / cd;
    const u64 b_start = (u64)CHUNK * chunk_cap;
    const u64 b_end = used < b_start + chunk_cap ? used : b_start + chunk_cap;
    const u64 span = b_end > b_start ? b_end - b_start : 0;
    uint2 *expand_desc = reinterpret_cast<uint2 *>(tiles_out);
    uint2 *down_desc = (DOWN_BM != EXPAND_BM) ? (expand_desc + chunk_cap) : expand_desc;
    const u32 tid = threadIdx.x;
    const bool coalesce_expand = tile_rows < EXPAND_BM;
    const bool coalesce_down = tile_rows < DOWN_BM;
    if (coalesce_expand || coalesce_down) {
        __shared__ int s_expert[256];
        __shared__ u32 s_live[256];
        __shared__ uint2 s_exp[256];
        __shared__ uint2 s_down[256];
        __shared__ u64 s_exp_base;
        __shared__ u64 s_down_base;
        __shared__ u32 s_exp_n;
        __shared__ u32 s_down_n;
        TileCoalescer exp_c{0, false, 0, 0, 0, 0};
        TileCoalescer down_c{0, false, 0, 0, 0, 0};
        for (u64 base = b_start; base < b_end; base += 256) {
            const u64 b = base + tid;
            if (tid < 256u && b < b_end) {
                const u32 live = block_rows(order + b * order_stride_0, order_stride_1, (u32)tile_rows);
                s_expert[tid] = blocks[b * blocks_stride];
                s_live[tid] = live;
                if (!coalesce_expand)
                    expand_desc[b - b_start] = make_uint2((u32)b, live);
            }
            __syncthreads();
            const u64 count = (b_end - base) < 256 ? (b_end - base) : 256;
            if (tid == 0) {
                u32 n = 0;
                const u64 base_g = exp_c.groups;
                if (coalesce_expand) {
                    for (u64 i = 0; i < count; ++i)
                        exp_c.push(base + i, s_expert[i], s_live[i], (u32)tile_rows, EXPAND_BM, s_exp, n);
                }
                s_exp_base = base_g;
                s_exp_n = n;
            }
            if constexpr (DOWN_BM != EXPAND_BM) {
                if (tid == 32) {
                    u32 n = 0;
                    const u64 base_g = down_c.groups;
                    if (coalesce_down) {
                        for (u64 i = 0; i < count; ++i)
                            down_c.push(base + i, s_expert[i], s_live[i], (u32)tile_rows, DOWN_BM, s_down, n);
                    }
                    s_down_base = base_g;
                    s_down_n = n;
                }
            }
            __syncthreads();
            if (tid < s_exp_n)
                expand_desc[s_exp_base + tid] = s_exp[tid];
            if constexpr (DOWN_BM != EXPAND_BM) {
                if (tid < s_down_n)
                    down_desc[s_down_base + tid] = s_down[tid];
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (coalesce_expand) {
                const u64 groups = exp_c.finish(expand_desc);
                if constexpr (DOWN_BM == EXPAND_BM)
                    write_grid(down, down_columns, 1, groups);
                write_grid(expand, expand_columns, 1, groups);
            } else {
                write_grid(expand, expand_columns, (tile_rows + EXPAND_BM - 1) / EXPAND_BM, span);
            }
        }
        if constexpr (DOWN_BM != EXPAND_BM) {
            if (tid == 32)
                write_grid(down, down_columns, 1, down_c.finish(down_desc));
        }
    } else {
        const u32 warp = tid >> 5u;
        const u32 lane = tid & 31u;
        const u32 warps = blockDim.x >> 5u;
        for (u64 idx = warp; idx < span; idx += warps) {
            const u64 b = b_start + idx;
            const u32 live = block_rows_warp(order + b * order_stride_0, order_stride_1, (u32)tile_rows, lane);
            if (lane == 0u) {
                const uint2 desc = make_uint2((u32)b, live);
                expand_desc[idx] = desc;
                if constexpr (DOWN_BM != EXPAND_BM)
                    down_desc[idx] = desc;
            }
        }
        if (tid == 0) {
            write_grid(expand, expand_columns, (tile_rows + EXPAND_BM - 1) / EXPAND_BM, span);
            write_grid(down, down_columns, (tile_rows + DOWN_BM - 1) / DOWN_BM, span);
        }
    }
    if (tid == 0) {
        if (CHUNK == 0) {
            write_grid(stage, grouped, 1, 1);
        }
        const u64 q_rows = span * tile_rows;
        const u64 q_blocks = Q_WARP ? (q_rows + 7) / 8 : q_rows;
        write_grid(quantize, q_blocks, 1, 1);
    }
}

template <class Act, bool ENTRIES, bool GROUP64, class Rotate>
__device__ __forceinline__ void rht_quantize_row_s8_warp(const projection::u8 *row_ptr, projection::u32 row,
                                                         projection::u64 width, projection::u8 *codes_out,
                                                         float2 *groups_out, Rotate rotate) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int q = lane >> 2;
    const unsigned int t = lane & 3u;
    const unsigned int q_base = lane & ~3u;
    const projection::u64 blocks = width / 256ull;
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
        rotate(v, fb, lane);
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
            reinterpret_cast<projection::u32 *>(codes_out + static_cast<projection::u64>(row) * width + g_idx * 32ull);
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
            groups_out[static_cast<projection::u64>(row) * (width / 32ull) + g_idx] =
                make_float2(d, d * static_cast<float>(total));
    }
}

} // namespace routed

// The source holding expert `expert`'s weights for step `q`: the entry the
// layer's map (`map`, `mapped` rows of MAP_WORDS at strides `map0`, `map1`)
// holds for the step (`streaming_held_input`: >= 0 a bank record, -2 - s
// scratch slot s, -1 skipped), or -2 - `expert` without a map (`mapped` ==
// 0). A macro, expanded where it is used, by the entries that include
// `lib/streaming/control.cuh` (`routed_experts`, `routed_experts_up`).
#define ROUTED_EXPERT_SLOT(map, mapped, map0, map1, q, expert)                                             \
    ((mapped) == 0 ? -2 - (int)(expert) : streaming_held_input((map) + (u64)(expert) * (map0), (map1), (q)))
