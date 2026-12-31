// Seismic native library (CUDA): packed-weight decoders and weight slot
// bindings, over the CUDA prelude (`seismic_*` PTX helpers).
// `#include <seismic/packets.cuh>`.
//
// Resident CUDA weights use the `mma16` layout (registry
// `PackedRowLayout::code_bit`): the `rows16` row structure (every plane at a
// fixed offset inside a 16 B-aligned row, rows padded to whole 16-row tiles)
// with the code planes of each 16-row tile permuted into m16n8k16 A-fragment
// order. For a tile, the concatenation of one code plane over its 16 rows (b
// bits per code) is laid out as [K/64 k-blocks][32 lanes][4*b bytes]; lane
// l = 4g+t holds, for the four k16 steps s of the k-block, the fragment
// elements in the bits [8b*s, 8b*(s+1)) with slot order
// [a0,a2,a4,a6,a1,a3,a5,a7], each slot b bits wide. So for 4-bit codes
// `(word >> 4i) & 0x000f000f` isolates the two codes of A register i (a
// narrower plane is first spread to that form, `LowPlane`). Scales and super factors
// keep the rows16 per-row placement.
//
// Weight tensors are bound to slots before this file is included:
//     #define KERNEL_W0 SEISMIC_GATE_WEIGHT
// which defines `packets::W0` (the decoder type of the bound representation)
// and `KERNEL_W0_AT(pointer)` (its value for a tensor base pointer) and
// `KERNEL_W0_MATRIX(pointer, index)` (its value for one matrix of a stacked
// [B, N, K] tensor, such as one expert) and `KERNEL_W0_MATRIX_BYTES` (the
// bytes of one such matrix: a stacked tensor's record). Slots W0..W3 exist. Dense element types are `element` (<seismic/element.cuh>).

#pragma once

#include <seismic/element.cuh>
#include <seismic/producers.cuh>
#include <seismic/tables.cuh>

namespace packets {

using element::u8;
using element::u16;
using element::u32;
using element::u64;
using element::Same;
using element::Select;

// Everything below `detail` is how the built-in formats are laid out and
// decoded: kernels name only the surface outside it (the slot bindings, the
// decoders' members, and the functions and types declared in `packets`
// itself). No free function in `detail` takes a parameter of class type
// (such helpers are static members), so a kernel's unqualified call whose
// arguments are decoder values never finds one by argument-dependent lookup.
namespace detail {

// A member a configuration has no use for.
struct None {};

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 selector) {
    u32 value;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(value) : "r"(a), "r"(b), "r"(selector));
    return value;
}

// Word `index` of a 16-byte vector.
struct Vector {
    __device__ static __forceinline__ u32 word(const uint4 &value, int index) {
        return index == 0 ? value.x : index == 1 ? value.y : index == 2 ? value.z : value.w;
    }
};

// int8 fragments. Within a 32-code group (k16 steps 2h and 2h+1) the s8 MMA's
// virtual k 4t..4t+3 is real k {2t, 2t+1, 2t+8, 2t+9} of step 2h and virtual
// 16 + 4t.. the same of step 2h+1, so one mma16 step word gives the s8 bytes
// of rows g and g+8 of lane (g, t) directly: slots [0, 4, 2, 6] and [1, 5, 3, 7].
struct S8Pair {
    u32 row_g;
    u32 row_g8;
};
// Four 4-bit slot values -> s8 bytes in virtual order.
__device__ __forceinline__ S8Pair s8_nibbles(u32 word) {
    return S8Pair{prmt(word & 0x0F0F0F0Fu, 0u, 0x3120u), prmt((word >> 4) & 0x0F0F0F0Fu, 0u, 0x3120u)};
}
// Codes below 128 per byte less OFFSET (at most 128), as s8: each byte
// with its top bit set is at least OFFSET, so one subtraction borrows
// across no byte, and clearing that bit again leaves code - OFFSET modulo
// 256 (three instructions for any OFFSET).
template <u32 OFFSET> __device__ __forceinline__ u32 s8_less(u32 bytes) {
    static_assert(OFFSET <= 128, "an offset within s8");
    return ((bytes | 0x80808080u) - OFFSET * 0x01010101u) ^ 0x80808080u;
}

} // namespace detail

// Each s8 byte times `factor` modulo 256 (`factor` below 256, the
// multiplier's low byte): even and odd bytes multiply in the 16-bit halves of
// a word, where a product of two bytes carries into no other half, and each
// product's low byte is the s8 product wherever that is of s8.
__device__ __forceinline__ u32 s8_times(u32 bytes, u32 factor) {
    return detail::prmt((bytes & 0x00FF00FFu) * factor, ((bytes >> 8) & 0x00FF00FFu) * factor, 0x6240u);
}

namespace detail {

// Two's complement 8-bit codes in a step's slots 0..3 (`low`) and 4..7
// (`high`), the form every byte code reaches: the four A registers (exact
// 16-bit operands, `O::bytes`), the s8 fragments of rows g and g+8, and
// one slot's code.
template <class O> __device__ __forceinline__ void slot_operands(u32 low, u32 high, u32 (&a)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        a[i] = O::bytes(low, high, i);
}
__device__ __forceinline__ S8Pair slot_s8(u32 low, u32 high) {
    return S8Pair{prmt(low, high, 0x6240u), prmt(low, high, 0x7351u)};
}
__device__ __forceinline__ u32 slot_code(u32 low, u32 high, u32 slot) {
    return ((slot < 4 ? low : high) >> (8 * (slot % 4))) & 0xFFu;
}

} // namespace detail

// ---------------------------------------------------------------------------
// MMA operand types. Codes are small integers, exact in both 16-bit formats;
// they are formed by OR-ing the code into the mantissa of a power of two and
// subtracting that power (plus the representation's code offset) exactly.

struct OpBF16 {
    __device__ static __forceinline__ u32 pack(float low, float high) { return seismic_pack_bf16x2(low, high); }
    // Two codes (bits 0..7 and 16..23, each < 128) minus `OFFSET`.
    template <u32 OFFSET> __device__ static __forceinline__ u32 codes(u32 pair) {
        const u32 biased = pair | 0x43004300u;     // 128 + code
        constexpr u32 negative = 0xC300u + OFFSET; // -(128 + OFFSET), OFFSET < 128
        u32 value;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;"
            : "=r"(value)
            : "r"(biased), "r"(0x3F803F80u), "r"(negative | (negative << 16)));
        return value;
    }
    // Signed bytes `i` of `slots_low` and `slots_high`. A byte b is
    // (b & 127) - 128 (b >> 7): each half is 128 + (b & 127), exact in the
    // binade [128, 256), minus 128 or 256, the powers whose exponents differ
    // in their low bit, which is b's sign bit where the byte sits.
    __device__ static __forceinline__ u32 bytes(u32 slots_low, u32 slots_high, int i) {
        const u32 pair = detail::prmt(slots_low, slots_high, (u32)i | ((u32)(4 + i) << 8));
        const u32 biased = (pair & 0x007F007Fu) | 0x43004300u;   // 128 + (b & 127)
        const u32 negative = (pair & 0x00800080u) | 0xC300C300u; // -128, or -256 where b < 0
        u32 value;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(biased), "r"(0x3F803F80u), "r"(negative));
        return value;
    }
    __device__ static __forceinline__ void mma(float (&c)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_bf16(c, a, b);
    }
    __device__ static __forceinline__ float2 unpack(u32 pair) { return seismic_unpack_bf16x2(pair); }
    static constexpr u32 ONES = 0x3F803F80u;
    // Explicit mantissa bits, and 2^bias (the factor from an integer
    // exponent field's value to its real value).
    static constexpr int MANTISSA = 7;
    static constexpr u32 BIAS_POWER = 0x7F00u;
    // pair * factor (both halves; exact for powers of two), +0 for -0.
    __device__ static __forceinline__ u32 scale(u32 pair, u32 factor) {
        u32 value;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(pair), "r"(factor), "r"(0u));
        return value;
    }
    // 2.0 * acc + pk (both halves; exact for all Elastic trellis integers in [-120, +120]).
    __device__ static __forceinline__ u32 fma_two_add(u32 acc, u32 pk) {
        u32 value;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(acc), "r"(0x40004000u), "r"(pk));
        return value;
    }
    __device__ static __forceinline__ const uint2 *elastic_op_table() { return detail::grids::elastic_bf16; }
};

struct OpF16 {
    __device__ static __forceinline__ u32 pack(float low, float high) { return seismic_pack_f16x2(low, high); }
    template <u32 OFFSET> __device__ static __forceinline__ u32 codes(u32 pair) {
        const u32 biased = pair | 0x64006400u;     // 1024 + code
        constexpr u32 negative = 0xE400u + OFFSET; // -(1024 + OFFSET), OFFSET < 1024
        u32 value;
        asm("fma.rn.f16x2 %0, %1, %2, %3;"
            : "=r"(value)
            : "r"(biased), "r"(0x3C003C00u), "r"(negative | (negative << 16)));
        return value;
    }
    __device__ static __forceinline__ u32 bytes(u32 slots_low, u32 slots_high, int i) {
        // 1024 + (code + 128) in each half, then subtract 1152.
        const u32 pair =
            detail::prmt(slots_low ^ 0x80808080u, slots_high ^ 0x80808080u, (u32)i | ((u32)(4 + i) << 4));
        const u32 biased = detail::prmt(pair, 0x64646464u, 0x4140u);
        u32 value;
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(biased), "r"(0x3C003C00u), "r"(0xE480E480u));
        return value;
    }
    __device__ static __forceinline__ void mma(float (&c)[4], const u32 (&a)[4], const u32 (&b)[2]) {
        seismic_mma_m16n8k16_f16(c, a, b);
    }
    __device__ static __forceinline__ float2 unpack(u32 pair) { return seismic_unpack_f16x2(pair); }
    static constexpr u32 ONES = 0x3C003C00u;
    static constexpr int MANTISSA = 10;
    static constexpr u32 BIAS_POWER = 0x7800u;
    __device__ static __forceinline__ u32 scale(u32 pair, u32 factor) {
        u32 value;
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(pair), "r"(factor), "r"(0u));
        return value;
    }
    __device__ static __forceinline__ u32 fma_two_add(u32 acc, u32 pk) {
        u32 value;
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(acc), "r"(0x40004000u), "r"(pk));
        return value;
    }
    __device__ static __forceinline__ const uint2 *elastic_op_table() { return detail::grids::elastic_f16; }
};

// The MMA operand type of a 16-bit dense element. An F32 element has no exact
// 16-bit operand, so it has none.
template <class E> struct OperandOf;
template <> struct OperandOf<element::Bf16> {
    using type = OpBF16;
};
template <> struct OperandOf<element::F16> {
    using type = OpF16;
};
namespace detail {

// Whether O is element E's own operand type (E's values enter it exactly).
template <class O, class E> struct NativeOperand {
    static constexpr bool value = false;
};
template <> struct NativeOperand<OpBF16, element::Bf16> {
    static constexpr bool value = true;
};
template <> struct NativeOperand<OpF16, element::F16> {
    static constexpr bool value = true;
};

// ---------------------------------------------------------------------------
// Packed weights in the mma16 layout. Every decoder provides
//   GEMV:  Super fetch_superblock(tile, superblock, kblocks, lane) (the lane
//          chunks of 4 k-blocks), Raw raw(super, q, lane) (k-block q; warp-
//          collective), decode<Op>(raw, step, a), Block block(tile,
//          superblock, lane) (packed coefficients, one vector load per row),
//          coefficients(block, q, c)
//   GEMM:  CHUNKS (16-byte chunks, or CHUNK_BYTES), chunk_source(tile, kb,
//          chunk), from_shared(staged, lane), SUPER_WORDS, super_word(row, superblock, word) (the 4-byte words
//          of a row's coefficient record for one superblock, staged once per
//          superblock), word_kblock(word) (the first k-block of the
//          superblock that reads the word: a partial last superblock stages
//          only the words of its k-blocks), staged_coefficient(record,
//          codes, r, kb, group, scale, bias) (k-block kb of the record's
//          superblock for row r of its tile, whose staged chunks of kb are
//          `codes`)
//   rows:  Raw fetch(tile, kb, lane), code(raw, step, slot), apply(code,
//          scale, bias), coefficient(row, kb, group, scale, bias)
//   gathered rows (a GEMV over rows a table selects, `projection::Gathered`):
//          Raw fetch_rows(a, b, kb, t) and Block block_rows(a, b,
//          superblock), lane (g, t)'s fragment and coefficients with any
//          two rows a and b as its rows g and g + 8
// with value = scale * code - bias per group of GROUP codes (GROUPS per
// 64-code k-block; a coefficient group spanning k-blocks is GROUP = 64 here,
// each k-block's share of it).

// One code plane: every plane of an mma16 tile is contiguous across its 16
// rows, starting at `tile * 16 * stride + offset * 16`.
struct CodePlane {
    u64 offset;
    __device__ __forceinline__ const u8 *chunk(const u8 *base, u64 stride, u64 tile, u32 virtual_byte) const {
        return base + tile * 16 * stride + offset * 16 + virtual_byte;
    }
};

// The place of row `r` (0..15) of its tile among a superblock's tile-packed
// factors (`PackedRowLayout::record_factor`: `[g = 0..7][row g, row g + 8]`).
__device__ __forceinline__ u32 record_factor_place(u32 r) { return 2u * (r % 8u) + r / 8u; }

// A tensor's rows in the mma16 row layout (the emitted `_ROW_*` roles):
// its base, row stride and contiguous tile planes (`supers` holds the merged
// `TileFactors` plane, 0 where absent).
struct Rows {
    const u8 *base;
    u64 stride;
    CodePlane low;
    CodePlane high;
    u64 supers;
    u64 supers_bytes; // payload bytes per row of the TileFactors plane
    // Where tile `tile`'s rows begin: row 16 tile, every plane of the tile at
    // `offset * 16` from the tile base.
    __device__ __forceinline__ const u8 *tile_base(u64 tile) const { return base + 16 * tile * stride; }
};

} // namespace detail

// Coefficients of one k-block for the fragment rows g and g+8, per group.
template <int GROUPS> struct Coefficients {
    float scale[2][GROUPS];
    float bias[2][GROUPS];
};

namespace detail {

__device__ __forceinline__ float f16_at(const u8 *address) {
    return seismic_f16_to_f32(*reinterpret_cast<const u16 *>(address));
}

// ---------------------------------------------------------------------------
// Decoders composed from the registry's decode axes (`registry::decode_axes`,
// emitted as each bound element's `_CODE*` and `_COEFF*` macros):
// `Packed<P, C, K, SCALED>` is code planes P (fetch, staging, a step's codes
// as 16-bit operand pairs, s8 bytes or one slot), their interpretation C
// (operands, s8 values and the code term of `apply`) and coefficients K
// (scales and biases, with their staging). SCALED selects the scaled GEMM.

// Gathered rows: in every code plane a lane chunk's B-bit slots alternate
// between its rows g (even slots) and g + 8 (odd), so a lane chunk holding
// row a as its g and row b as its g + 8 is a word of row a's lane chunk
// (lane 4 (a % 8) + t of a's tile, its slots of parity `ua`, a's half of
// the tile) and the same word of row b's (parity `ub`), each moved to its
// parity: a shift and a mask a word (2B divides 32).
template <int B> struct RowsWord {
    static_assert(B == 1 || B == 2 || B == 4 || B == 8, "slots of 1, 2, 4 or 8 bits");
    __device__ static __forceinline__ u32 of(u32 a, u32 ua, u32 b, u32 ub) {
        constexpr u32 EVEN = B == 1 ? 0x55555555u : B == 2 ? 0x33333333u : B == 4 ? 0x0F0F0F0Fu : 0x00FF00FFu;
        return ((ua != 0 ? a >> B : a) & EVEN) | ((ub != 0 ? b : b << B) & ~EVEN);
    }
    __device__ static __forceinline__ uint2 of(uint2 a, u32 ua, uint2 b, u32 ub) {
        return make_uint2(of(a.x, ua, b.x, ub), of(a.y, ua, b.y, ub));
    }
    __device__ static __forceinline__ uint4 of(uint4 a, u32 ua, uint4 b, u32 ub) {
        return make_uint4(of(a.x, ua, b.x, ub), of(a.y, ua, b.y, ub), of(a.z, ua, b.z, ub), of(a.w, ua, b.w, ub));
    }
};
// The lane holding row `row` (lane 4 (row % 8) + t of its tile) and its half
// of the lane's slots (0: the even ones, row g's; 1: the odd ones, g + 8's).
__device__ __forceinline__ u32 row_lane(u64 row, u32 t) { return 4 * (u32)(row % 8) + t; }
__device__ __forceinline__ u32 row_half(u64 row) { return (u32)(row % 16) / 8; }

// Code planes `Planes<LOW, HIGH, WHOLE>` (`registry::code_planes`): a lane
// chunk's codes as a LOW-bit and a HIGH-bit plane; WHOLE when rows hold whole
// 256-code superblocks, so a superblock's four k-blocks always exist and its
// high plane is fetched warp-coalesced. `W` is the decoder value (its base,
// stride and planes).
//
// A sub-byte low plane `LowPlane<LOW>`: a lane chunk of a k-block is its
// 4 LOW bytes (`Words`, `load`, `shared`), step s its bits [8 LOW s, 8 LOW
// (s + 1)), slot j's code at bit LOW j of the step. `nibbles` spreads a
// step to the 4-bit slot form, slot j's code in the low bits of nibble j,
// which every fragment read below takes; `field` is one slot's code.
template <int LOW> struct LowPlane;
template <> struct LowPlane<4> {
    typedef uint4 Words;
    __device__ static __forceinline__ Words load(const u8 *at) { return seismic_ld_nc_na_v4(at); }
    __device__ static __forceinline__ Words shared(const u8 *at) { return *reinterpret_cast<const uint4 *>(at); }
    __device__ static __forceinline__ u32 nibbles(const Words &low, int step) { return Vector::word(low, step); }
    __device__ static __forceinline__ u32 field(const Words &low, int step, u32 slot) {
        return (Vector::word(low, step) >> (4 * slot)) & 15u;
    }
};
template <> struct LowPlane<2> {
    typedef uint2 Words;
    __device__ static __forceinline__ Words load(const u8 *at) { return seismic_ld_nc_na_v2(at); }
    __device__ static __forceinline__ Words shared(const u8 *at) { return *reinterpret_cast<const uint2 *>(at); }
    __device__ static __forceinline__ u32 bits(const Words &low, int step) {
        return (step < 2 ? low.x : low.y) >> (16 * (step % 2));
    }
    // The step's 16 bits, slot j's code moved from bit 2j to bit 4j.
    __device__ static __forceinline__ u32 nibbles(const Words &low, int step) {
        u32 x = bits(low, step) & 0xFFFFu;
        x = (x | (x << 8)) & 0x00FF00FFu;
        x = (x | (x << 4)) & 0x0F0F0F0Fu;
        return (x | (x << 2)) & 0x33333333u;
    }
    __device__ static __forceinline__ u32 field(const Words &low, int step, u32 slot) {
        return (bits(low, step) >> (2 * slot)) & 3u;
    }
};

template <> struct LowPlane<1> {
    typedef u32 Words;
    __device__ static __forceinline__ Words load(const u8 *at) { return seismic_ld_nc_u32(at); }
    __device__ static __forceinline__ Words shared(const u8 *at) { return *reinterpret_cast<const u32 *>(at); }
    // The step's 8 bits, slot j's code moved from bit j to bit 4j.
    __device__ static __forceinline__ u32 nibbles(const Words &low, int step) {
        u32 x = (low >> (8 * step)) & 0xFFu;
        x = (x | (x << 12)) & 0x000F000Fu;
        x = (x | (x << 6)) & 0x03030303u;
        return (x | (x << 3)) & 0x11111111u;
    }
    __device__ static __forceinline__ u32 field(const Words &low, int step, u32 slot) {
        return (low >> (8 * step + slot)) & 1u;
    }
};

// Sub-byte codes: a LOW-bit low plane with a 1-bit high plane (bit LOW of a
// code) or none. Empty bases eliminate zero-high padding (`PlaneHigh<false>`)
// so `Planes<4, 0, WHOLE>` keeps `sizeof(Raw) == 16` and `sizeof(Super) == 64`
// (`can_kblock_pipe`).
template <bool HAS_HIGH, class High> struct PlaneHigh {
    High high;
};
template <class High> struct PlaneHigh<false, High> {};

template <int LOW, int HIGH, bool WHOLE> struct Planes {
    static_assert(HIGH <= 1, "a 2-bit high plane needs rows of whole superblocks (Planes<4, 2, true>)");
    static constexpr int BITS = LOW + HIGH;
    typedef LowPlane<LOW> L;
    // Low-plane bytes of a lane chunk and of a tile's k-block, and the 16 B
    // staging chunks of the latter.
    static constexpr int LANE_BYTES = 4 * LOW;
    static constexpr int KBLOCK_BYTES = 32 * LANE_BYTES;
    static constexpr int LOW_CHUNKS = KBLOCK_BYTES / 16;
    struct Raw : PlaneHigh<HIGH == 1, u32> {
        typename L::Words low;
    };
    template <class W> __device__ static __forceinline__ Raw fetch(const W &w, u64 tile, u64 kblock, u32 lane) {
        Raw raw;
        raw.low = L::load(w.low.chunk(w.base, w.stride, tile, kblock * KBLOCK_BYTES + lane * LANE_BYTES));
        if constexpr (HIGH == 1)
            raw.high = seismic_ld_nc_u32(w.high.chunk(w.base, w.stride, tile, kblock * 128 + lane * 4));
        return raw;
    }
    template <class W> __device__ static __forceinline__ Raw fetch_rows(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
        const Raw x = fetch(w, a / 16, kblock, row_lane(a, t)), y = fetch(w, b / 16, kblock, row_lane(b, t));
        Raw raw;
        raw.low = RowsWord<LOW>::of(x.low, row_half(a), y.low, row_half(b));
        if constexpr (HIGH == 1)
            raw.high = RowsWord<1>::of(x.high, row_half(a), y.high, row_half(b));
        return raw;
    }
    // The lane chunks of one superblock (4 k-blocks). With WHOLE the warp's
    // high bits of the superblock are 512 contiguous bytes, fetched as one
    // 16 B load per lane and redistributed by `raw` (warp-collective);
    // otherwise a row's last superblock may be partial and its missing
    // k-blocks are not fetched.
    struct Super : PlaneHigh<WHOLE && HIGH == 1, uint4> {
        Raw raw[4];
    };
    template <class W>
    __device__ static __forceinline__ Super fetch_superblock(const W &w, u64 tile, u64 superblock, u64 kblocks,
                                                             u32 lane) {
        Super super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (WHOLE || 4 * superblock + q < kblocks) {
                if constexpr (WHOLE) {
                    super.raw[q].low = L::load(w.low.chunk(w.base, w.stride, tile,
                                                           (4 * superblock + q) * KBLOCK_BYTES + lane * LANE_BYTES));
                } else {
                    super.raw[q] = fetch(w, tile, 4 * superblock + q, lane);
                }
            }
        if constexpr (WHOLE && HIGH == 1)
            super.high = seismic_ld_nc_na_v4(w.high.chunk(w.base, w.stride, tile, superblock * 512 + lane * 16));
        return super;
    }
    __device__ static __forceinline__ Raw raw(const Super &super, int q, u32 lane) {
        Raw raw = super.raw[q];
        if constexpr (WHOLE && HIGH == 1) {
            // Word 32q + lane of the superblock sits in lane 8q + lane/4, component lane % 4.
            const u32 source = 8 * (u32)q + lane / 4;
            const u32 x = seismic_shfl_idx_u32(super.high.x, source);
            const u32 y = seismic_shfl_idx_u32(super.high.y, source);
            const u32 z = seismic_shfl_idx_u32(super.high.z, source);
            const u32 w = seismic_shfl_idx_u32(super.high.w, source);
            const u32 component = lane % 4;
            raw.high = component == 0 ? x : component == 1 ? y : component == 2 ? z : w;
        }
        return raw;
    }
    // The step's eight codes, one nibble a slot (a codebook's indices), where
    // a code fits a nibble: a high plane's bits join the low plane's nibbles
    // once a step, so each read of the step takes whole codes.
    __device__ static __forceinline__ u32 nibbles(const Raw &raw, int step) {
        static_assert(BITS <= 4, "codes of a nibble");
        u32 codes = L::nibbles(raw.low, step);
        if constexpr (HIGH == 1)
            codes |= LowPlane<1>::nibbles(raw.high, step) << LOW;
        return codes;
    }
    // Register i's two codes of step `step` (slots 2i, 2i + 1, in bits 0..
    // and 16..): of the step's nibbles, or wider codes' high bit joined to
    // the register's.
    __device__ static __forceinline__ u32 pair(const Raw &raw, int step, int i) {
        if constexpr (BITS <= 4) {
            return (nibbles(raw, step) >> (4 * i)) & 0x000F000Fu;
        } else {
            u32 pair = (L::nibbles(raw.low, step) >> (4 * i)) & 0x000F000Fu;
            const u32 bits = raw.high >> (8 * step + i);
            pair |= ((bits << LOW) & (1u << LOW)) | ((bits << (12 + LOW)) & (1u << (16 + LOW)));
            return pair;
        }
    }
    // Unsigned s8 bytes of rows g and g+8 of step `step` (virtual order): of
    // the step's nibbles, or wider codes' high bits joined to each byte.
    __device__ static __forceinline__ S8Pair s8(const Raw &raw, int step) {
        if constexpr (BITS <= 4) {
            return s8_nibbles(nibbles(raw, step));
        } else {
            S8Pair pair = s8_nibbles(L::nibbles(raw.low, step));
            const u32 bits = raw.high >> (8 * step);
            pair.row_g |= ((bits & 1u) << LOW) | (((bits >> 4) & 1u) << (8 + LOW)) |
                          (((bits >> 2) & 1u) << (16 + LOW)) | (((bits >> 6) & 1u) << (24 + LOW));
            pair.row_g8 |= (((bits >> 1) & 1u) << LOW) | (((bits >> 5) & 1u) << (8 + LOW)) |
                           (((bits >> 3) & 1u) << (16 + LOW)) | (((bits >> 7) & 1u) << (24 + LOW));
            return pair;
        }
    }
    // Unsigned code of fragment slot `slot` in step `step`.
    __device__ static __forceinline__ u32 code(const Raw &raw, int step, u32 slot) {
        u32 value = L::field(raw.low, step, slot);
        if constexpr (HIGH == 1)
            value |= ((raw.high >> (8 * step + slot)) & 1u) << LOW;
        return value;
    }
    // GEMM staging: the 16 B chunks of one tile's k-block, low plane first.
    static constexpr int CHUNKS = LOW_CHUNKS + (HIGH == 1 ? 8 : 0);
    static constexpr int CHUNK_BYTES = 16;
    template <class W> __device__ static __forceinline__ const u8 *chunk_source(const W &w, u64 tile, u64 kblock, u32 chunk) {
        if constexpr (HIGH != 0)
            if (chunk >= LOW_CHUNKS)
                return w.high.chunk(w.base, w.stride, tile, kblock * 128 + (chunk - LOW_CHUNKS) * 16);
        return w.low.chunk(w.base, w.stride, tile, kblock * KBLOCK_BYTES + chunk * 16);
    }
    __device__ static __forceinline__ Raw from_shared(const u8 *staged, u32 lane) {
        Raw raw;
        raw.low = L::shared(staged + lane * LANE_BYTES);
        if constexpr (HIGH == 1)
            raw.high = *reinterpret_cast<const u32 *>(staged + KBLOCK_BYTES + lane * 4);
        return raw;
    }
};

// 4 + 2 bit codes in rows of whole superblocks: the warp's high bits of
// a superblock are 1024 contiguous bytes, fetched as two 16 B loads per lane
// and redistributed by `raw` (warp-collective).
template <> struct Planes<4, 2, true> {
    static constexpr int BITS = 6;
    struct Raw {
        uint4 low;
        uint2 high;
    };
    template <class W> __device__ static __forceinline__ Raw fetch(const W &w, u64 tile, u64 kblock, u32 lane) {
        Raw raw;
        raw.low = seismic_ld_nc_na_v4(w.low.chunk(w.base, w.stride, tile, kblock * 512 + lane * 16));
        raw.high = seismic_ld_nc_v2(w.high.chunk(w.base, w.stride, tile, kblock * 256 + lane * 8));
        return raw;
    }
    template <class W> __device__ static __forceinline__ Raw fetch_rows(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
        const Raw x = fetch(w, a / 16, kblock, row_lane(a, t)), y = fetch(w, b / 16, kblock, row_lane(b, t));
        Raw raw;
        raw.low = RowsWord<4>::of(x.low, row_half(a), y.low, row_half(b));
        raw.high = RowsWord<2>::of(x.high, row_half(a), y.high, row_half(b));
        return raw;
    }
    struct Super {
        uint4 low[4];
        uint4 high[2];
    };
    template <class W>
    __device__ static __forceinline__ Super fetch_superblock(const W &w, u64 tile, u64 superblock, u64, u32 lane) {
        Super super{};
#pragma unroll
        for (int q = 0; q < 4; ++q)
            super.low[q] =
                seismic_ld_nc_na_v4(w.low.chunk(w.base, w.stride, tile, (4 * superblock + q) * 512 + lane * 16));
        const u8 *high_chunk = w.high.chunk(w.base, w.stride, tile, superblock * 1024 + lane * 32);
        super.high[0] = seismic_ld_nc_na_v4(high_chunk);
        super.high[1] = seismic_ld_nc_na_v4(high_chunk + 16);
        return super;
    }
    __device__ static __forceinline__ Raw raw(const Super &super, int q, u32 lane) {
        // 8-byte word 32q + lane sits in lane 8q + lane/4, word lane % 4.
        const u32 source = 8 * (u32)q + lane / 4;
        const u32 component = lane % 4;
        const uint4 &half0 = super.high[0];
        const uint4 &half1 = super.high[1];
        const u32 first[4] = {half0.x, half0.z, half1.x, half1.z};
        const u32 second[4] = {half0.y, half0.w, half1.y, half1.w};
        u32 shuffled_first[4], shuffled_second[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            shuffled_first[w] = seismic_shfl_idx_u32(first[w], source);
            shuffled_second[w] = seismic_shfl_idx_u32(second[w], source);
        }
        Raw raw;
        raw.low = super.low[q];
        raw.high.x = component == 0 ? shuffled_first[0] : component == 1 ? shuffled_first[1] : component == 2 ? shuffled_first[2] : shuffled_first[3];
        raw.high.y = component == 0 ? shuffled_second[0] : component == 1 ? shuffled_second[1] : component == 2 ? shuffled_second[2] : shuffled_second[3];
        return raw;
    }
    __device__ static __forceinline__ u32 high_bits(const Raw &raw, int step) {
        return ((step < 2 ? raw.high.x : raw.high.y) >> (16 * (step % 2))) & 0xFFFFu;
    }
    __device__ static __forceinline__ u32 pair(const Raw &raw, int step, int i) {
        const u32 high = high_bits(raw, step);
        u32 pair = (Vector::word(raw.low, step) >> (4 * i)) & 0x000F000Fu;
        pair |= (((high >> (2 * i)) & 3u) << 4) | (((high >> (2 * i + 8)) & 3u) << 20);
        return pair;
    }
    __device__ static __forceinline__ S8Pair s8(const Raw &raw, int step) {
        S8Pair pair = s8_nibbles(Vector::word(raw.low, step));
        const u32 high = high_bits(raw, step);
        pair.row_g |= ((high & 3u) << 4) | (((high >> 8) & 3u) << 12) | (((high >> 4) & 3u) << 20) |
                      (((high >> 12) & 3u) << 28);
        pair.row_g8 |= (((high >> 2) & 3u) << 4) | (((high >> 10) & 3u) << 12) | (((high >> 6) & 3u) << 20) |
                       (((high >> 14) & 3u) << 28);
        return pair;
    }
    __device__ static __forceinline__ u32 code(const Raw &raw, int step, u32 slot) {
        return ((Vector::word(raw.low, step) >> (4 * slot)) & 15u) | (((high_bits(raw, step) >> (2 * slot)) & 3u) << 4);
    }
    static constexpr int CHUNKS = 32 + 16;
    static constexpr int CHUNK_BYTES = 16;
    template <class W> __device__ static __forceinline__ const u8 *chunk_source(const W &w, u64 tile, u64 kblock, u32 chunk) {
        if (chunk < 32)
            return w.low.chunk(w.base, w.stride, tile, kblock * 512 + chunk * 16);
        return w.high.chunk(w.base, w.stride, tile, kblock * 256 + (chunk - 32) * 16);
    }
    __device__ static __forceinline__ Raw from_shared(const u8 *staged, u32 lane) {
        Raw raw;
        raw.low = *reinterpret_cast<const uint4 *>(staged + lane * 16);
        raw.high = *reinterpret_cast<const uint2 *>(staged + 512 + lane * 8);
        return raw;
    }
};

// 8-bit codes: rows may end in a partial superblock.
template <> struct Planes<8, 0, false> {
    static constexpr int BITS = 8;
    struct Raw {
        uint4 first;
        uint4 second;
    };
    template <class W> __device__ static __forceinline__ Raw fetch(const W &w, u64 tile, u64 kblock, u32 lane) {
        const u8 *chunk = w.low.chunk(w.base, w.stride, tile, kblock * 1024 + lane * 32);
        Raw raw;
        raw.first = seismic_ld_nc_na_v4(chunk);
        raw.second = seismic_ld_nc_na_v4(chunk + 16);
        return raw;
    }
    template <class W> __device__ static __forceinline__ Raw fetch_rows(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
        const Raw x = fetch(w, a / 16, kblock, row_lane(a, t)), y = fetch(w, b / 16, kblock, row_lane(b, t));
        Raw raw;
        raw.first = RowsWord<8>::of(x.first, row_half(a), y.first, row_half(b));
        raw.second = RowsWord<8>::of(x.second, row_half(a), y.second, row_half(b));
        return raw;
    }
    struct Super {
        Raw raw[4];
    };
    template <class W>
    __device__ static __forceinline__ Super fetch_superblock(const W &w, u64 tile, u64 superblock, u64 kblocks,
                                                             u32 lane) {
        Super super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (4 * superblock + q < kblocks)
                super.raw[q] = fetch(w, tile, 4 * superblock + q, lane);
        return super;
    }
    __device__ static __forceinline__ Raw raw(const Super &super, int q, u32) { return super.raw[q]; }
    // Slots 0..3 (low) and 4..7 (high) of step `step`.
    __device__ static __forceinline__ void slots(const Raw &raw, int step, u32 &low, u32 &high) {
        const uint4 &half = step < 2 ? raw.first : raw.second;
        low = step % 2 == 0 ? half.x : half.z;
        high = step % 2 == 0 ? half.y : half.w;
    }
    __device__ static __forceinline__ u32 code(const Raw &raw, int step, u32 slot) {
        u32 low, high;
        slots(raw, step, low, high);
        return slot_code(low, high, slot);
    }
    static constexpr int CHUNKS = 64;
    static constexpr int CHUNK_BYTES = 16;
    template <class W> __device__ static __forceinline__ const u8 *chunk_source(const W &w, u64 tile, u64 kblock, u32 chunk) {
        return w.low.chunk(w.base, w.stride, tile, kblock * 1024 + chunk * 16);
    }
    __device__ static __forceinline__ Raw from_shared(const u8 *staged, u32 lane) {
        Raw raw;
        raw.first = *reinterpret_cast<const uint4 *>(staged + lane * 32);
        raw.second = *reinterpret_cast<const uint4 *>(staged + lane * 32 + 16);
        return raw;
    }
};

// ---------------------------------------------------------------------------
// Codebook codes: a 4-bit code names one of sixteen exact integer values of a
// codebook (all within s8). A codebook decodes one mma16 step word (the eight
// 4-bit slots of a lane): `decode<O>` into the four A registers and `s8` into
// the s8 fragments of rows g and g+8; after `values` every path is two's
// complement 8-bit codes' (`slot_operands`, `slot_s8`).

// A codebook as little-endian s8 bytes: word w holds the values of codes
// 4w..4w+3.
template <u32 W0, u32 W1, u32 W2, u32 W3> struct Codebook {
    // The s8 table values of the four 4-bit codes in bits 0..15 of `codes`,
    // as bytes 0..3. Two byte permutes look each code's low three bits up in
    // both table halves; a third keeps the half its high bit names (selector
    // +4). Raw `prmt` reads bit 3 of a selector nibble as sign replication,
    // so the lookup selectors carry only the low three bits.
    __device__ static __forceinline__ u32 values(u32 codes) {
        const u32 low = prmt(W0, W1, codes & 0x7777u);
        const u32 high = prmt(W2, W3, codes & 0x7777u);
        return prmt(low, high, 0x3210u | ((codes & 0x8888u) >> 1));
    }
    template <class O> __device__ static __forceinline__ void decode(u32 word, u32 (&a)[4]) {
        slot_operands<O>(values(word & 0xFFFFu), values(word >> 16), a);
    }
    __device__ static __forceinline__ S8Pair s8(u32 word) { return slot_s8(values(word & 0xFFFFu), values(word >> 16)); }
};
// Codebook ID's codes (`codebooks::words<ID>`); an E2M1 codebook's
// (`codebooks::e2m1<ID>`) also decode without the table.
template <u32 ID, bool E2M1 = codebooks::e2m1<ID>::value>
struct CodebookOf {
    typedef Codebook<codebooks::words<ID>::W0, codebooks::words<ID>::W1, codebooks::words<ID>::W2,
                     codebooks::words<ID>::W3>
        type;
};
// An E2M1 codebook, E2M1 doubled. `decode` forms the operands without
// the table: a code's magnitude bits (e1 e0 m) placed at the operand's two
// low exponent bits and top mantissa bit read 2^(e - bias) (1 + m/2) for
// e > 0 and m 2^-bias for e = 0, in both cases the doubled value times
// 2^-bias, so one exact scaling by 2^bias forms it; the code's sign bit is
// the operand's (-0 becomes +0, as the codebook's). The operands are the
// codebook's values exactly, without its conversions.
template <u32 ID>
struct CodebookOf<ID, true> {
    struct type : Codebook<codebooks::words<ID>::W0, codebooks::words<ID>::W1, codebooks::words<ID>::W2,
                           codebooks::words<ID>::W3> {
        template <class O> __device__ static __forceinline__ void decode(u32 word, u32 (&a)[4]) {
            constexpr int P = O::MANTISSA - 1;
            constexpr u32 MAGNITUDE = (7u << P) * 0x00010001u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // Register i holds the codes of nibbles i and i + 4 (slots 2i,
                // 2i + 1): its magnitude bits at 4i, sign bit at 4i + 3.
                const u32 magnitude = (P >= 4 * i ? word << (P - 4 * i) : word >> (4 * i - P)) & MAGNITUDE;
                const u32 sign = (word << (12 - 4 * i)) & 0x80008000u;
                a[i] = O::scale(magnitude | sign, O::BIAS_POWER * 0x00010001u);
            }
        }
    };
};

// 2^N, exactly.
template <int N> __host__ __device__ constexpr float power2() {
    return N >= 0 ? (float)(1u << N) : 1.0f / (float)(1u << -N);
}
// x 2^N (exact for the scales it takes).
template <int N> __device__ __forceinline__ float times_power2(float x) {
    if constexpr (N != 0)
        return x * power2<N>();
    else
        return x;
}

// Stored scales: `BYTES` a scale, `decode` its value from its bits and `read`
// it at an address.
struct F32Scale {
    static constexpr int BYTES = 4;
    __device__ static __forceinline__ float decode(u32 bits) { return __uint_as_float(bits); }
    __device__ static __forceinline__ float read(const u8 *at) { return *reinterpret_cast<const float *>(at); }
};
struct F16Scale {
    static constexpr int BYTES = 2;
    __device__ static __forceinline__ float decode(u32 bits) { return seismic_f16_to_f32((u16)bits); }
    __device__ static __forceinline__ float read(const u8 *at) { return f16_at(at); }
};
struct BF16Scale {
    static constexpr int BYTES = 2;
    __device__ static __forceinline__ float decode(u32 bits) { return __uint_as_float(bits << 16); }
    __device__ static __forceinline__ float read(const u8 *at) {
        return decode(*reinterpret_cast<const u16 *>(at));
    }
};
// E8M0: 2^(e - 127) (e = 0 is the F32 subnormal 2^-127); 0xff is NaN.
struct E8M0Scale {
    static constexpr int BYTES = 1;
    __device__ static __forceinline__ float decode(u32 e) {
        e &= 0xFFu;
        return __uint_as_float(e == 0u ? 0x00400000u : e == 255u ? 0x7FC00000u : e << 23);
    }
    __device__ static __forceinline__ float read(const u8 *at) { return decode(*at); }
    // `decode(e) * 2^N`, folding negative powers of two into the F32 exponent
    // (or subnormal mantissa bit) with zero FP32 multiply.
    template <int N> __device__ static __forceinline__ float decode_scaled(u32 e) {
        if constexpr (N == 0) {
            return decode(e);
        } else if constexpr (N == -1) {
            e &= 0xFFu;
            return __uint_as_float(e < 2u ? (e + 1u) << 21 : e == 255u ? 0x7FC00000u : (e - 1u) << 23);
        } else if constexpr (N >= -22 && N < 0) {
            e &= 0xFFu;
            constexpr u32 SHIFT = (u32)(-N);
            return __uint_as_float(e <= SHIFT ? 1u << ((22u - SHIFT) + e)
                                              : e == 255u ? 0x7FC00000u : (e - SHIFT) << 23);
        } else {
            return times_power2<N>(decode(e));
        }
    }
    template <int N> __device__ static __forceinline__ float read_scaled(const u8 *at) {
        return decode_scaled<N>(*at);
    }
};
// UE4M3 (sign bit ignored; 0x7f is NaN): (1 + m/8) 2^(e - 7), or m 2^-9 when
// e = 0.
struct UE4M3Scale {
    static constexpr int BYTES = 1;
    __device__ static __forceinline__ float decode(u32 raw) {
        raw &= 0x7Fu;
        const u32 e = raw >> 3, m = raw & 7u;
        const float normal = __uint_as_float(((e + 120u) << 23) | (m << 20));
        return raw == 0x7Fu ? __uint_as_float(0x7FC00000u) : e == 0u ? (float)m * 0.001953125f : normal;
    }
    __device__ static __forceinline__ float read(const u8 *at) { return decode(*at); }
    // Four consecutive scales of a word, `decode`'s values times 2^N: the
    // fields without their sign bits are E4M3 (0x7f NaN), converted two at a
    // time to f16 and scaled there, a pair a multiply (both exact: the
    // values lie in [2^-9, 448]), where the device converts E4M3 (sm_89 on),
    // one `decode` each before.
    template <int N> __device__ static __forceinline__ void decode4(u32 word, float (&scale)[4]) {
        static_assert(N >= -14 && N <= 7, "scaled UE4M3 values are exact f16 normals or subnormals");
        const u32 fields = word & 0x7F7F7F7Fu;
#if __CUDA_ARCH__ >= 890
        constexpr u32 FACTOR = (u32)(15 + N) << 10; // 2^N in f16
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            u32 pair;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"((u16)(fields >> (16 * h))));
            if constexpr (N != 0)
                asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(FACTOR * 0x00010001u));
            const float2 values = seismic_unpack_f16x2(pair);
            scale[2 * h] = values.x;
            scale[2 * h + 1] = values.y;
        }
#else
        // Below sm_89, in f16 without a conversion: a field x = e m (7 bits) placed at bit 7 is the f16 whose
        // exponent field is e and mantissa top bits m, 2^(e - 15) (1 + m/8) for e > 0 and m 2^-17 for e = 0,
        // so one exact multiply by 2^(8 + N) reads UE4M3 (2^(e - 7) (1 + m/8), m 2^-9) times 2^N. The NaN
        // field 0x7f has bits 7..13 all ones, which one carry into bit 14 detects; setting that bit makes
        // the f16 a NaN. Each field's bit 7 (the sign, ignored) is 0 by `fields`' mask, so it places no
        // bit at 14 or 15, and the carry cannot leave its half. Exact while the multiplier 2^(8 + N) is an
        // f16 (N <= 7) and the largest value, 448 2^N, is finite in f16 (the same N <= 7: 448 2^7 = 57344
        // <= 65504), the smallest, 2^(N - 9), at least the f16 subnormal 2^-24 (N >= -15, `decode4`'s -14).
        static_assert(8 + N <= 15 && N >= -15 && 448.0 * (double)(1u << (N > 0 ? N : 0)) <= 65504.0,
                      "the f16 multiply neither overflows nor loses a scaled UE4M3 value, and 2^(8 + N) is an f16 normal");
        constexpr u32 FACTOR = (u32)(23 + N) << 10; // 2^(8 + N) in f16
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const u32 placed = prmt(fields, 0u, h == 0 ? 0x4140u : 0x4342u) << 7;
            u32 pair = placed | ((placed + 0x00800080u) & 0x40004000u);
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(FACTOR * 0x00010001u));
            const float2 values = seismic_unpack_f16x2(pair);
            scale[2 * h] = values.x;
            scale[2 * h + 1] = values.y;
        }
#endif
    }
    // Two consecutive UE4M3 scales in bits 0..15 of `two_bytes`, scaled by 2^N
    // and packed directly into 16-bit operand format `O` (`OpBF16` or `OpF16`),
    // exact for every finite UE4M3 value and preserving 0x7f as NaN.
    template <class O, int N> __device__ static __forceinline__ u32 decode_pair(u32 two_bytes) {
        const u32 fields = two_bytes & 0x7F7Fu;
        if constexpr (Same<O, OpF16>::value) {
#if __CUDA_ARCH__ >= 890
            static_assert(N >= -14 && N <= 7, "scaled UE4M3 values are exact f16 normals or subnormals");
            constexpr u32 FACTOR = (u32)(15 + N) << 10; // 2^N in f16
            u32 pair;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"((u16)fields));
            if constexpr (N != 0)
                asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(FACTOR * 0x00010001u));
            return pair;
#else
            static_assert(8 + N <= 15 && N >= -15 && 448.0 * (double)(1u << (N > 0 ? N : 0)) <= 65504.0,
                          "the f16 multiply neither overflows nor loses a scaled UE4M3 value, and 2^(8 + N) is an f16 normal");
            constexpr u32 FACTOR = (u32)(23 + N) << 10; // 2^(8 + N) in f16
            const u32 placed = prmt(fields, 0u, 0x4140u) << 7;
            u32 pair = placed | ((placed + 0x00800080u) & 0x40004000u);
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(FACTOR * 0x00010001u));
            return pair;
#endif
        } else {
            static_assert(Same<O, OpBF16>::value, "direct operand scale decoding targets OpBF16 or OpF16");
            static_assert(120 + N >= -126 && 120 + N <= 127, "2^(120 + N) is a normal bf16");
            // Placing 7-bit field x = e m at bit 4 forms BF16 2^(e - 127)(1 + m/8)
            // for e > 0 and subnormal m 2^-129 for e = 0; scaling by 2^(120 + N)
            // yields exact UE4M3 * 2^N for both. The NaN field 0x7f carries into
            // bit 11 on +0x0010, setting bits 14..11 to form quiet BF16 NaN 0x7ff0.
            constexpr u32 FACTOR = (u32)(127 + 120 + N) << 7;
            const u32 placed = prmt(fields, 0u, 0x4140u) << 4;
            const u32 nan_bit = (placed + 0x00100010u) & 0x08000800u;
            const u32 pair = placed | ((nan_bit << 4) - nan_bit);
            return OpBF16::scale(pair, FACTOR * 0x00010001u);
        }
    }
};

// `S::decode_scaled` / `S::read_scaled` where `S` implements them (`E8M0Scale`),
// else `times_power2<N>(S::decode / read)`.
template <class S, class = void> struct DecodeScaled {
    template <int N> __device__ static __forceinline__ float decode(u32 bits) {
        return times_power2<N>(S::decode(bits));
    }
    template <int N> __device__ static __forceinline__ float read(const u8 *at) {
        return times_power2<N>(S::read(at));
    }
};
template <class S> struct DecodeScaled<S, decltype((void)&S::template decode_scaled<0>)> {
    template <int N> __device__ static __forceinline__ float decode(u32 bits) {
        return S::template decode_scaled<N>(bits);
    }
    template <int N> __device__ static __forceinline__ float read(const u8 *at) {
        return S::template read_scaled<N>(at);
    }
};
template <class S, class = void> struct Decode4 {
    template <int N> __device__ static __forceinline__ void get(u32 word, float (&scale)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            scale[i] = DecodeScaled<S>::template decode<N>(word >> (8 * i));
    }
};
template <class S> struct Decode4<S, decltype((void)&S::template decode4<0>)> {
    template <int N> __device__ static __forceinline__ void get(u32 word, float (&scale)[4]) {
        S::template decode4<N>(word, scale);
    }
};

// Bits [bit, bit + WIDTH) of WORDS little-endian words (WIDTH <= 32), the
// words they lie in chosen by selects (a runtime index would place the
// words in local memory): where WIDTH divides 32 bit is a multiple of it, so
// the field lies in one word; else in two.
template <u32 WIDTH, int WORDS> __device__ __forceinline__ u32 bits_of(const u32 (&w)[WORDS], u32 bit) {
    constexpr u32 MASK = WIDTH == 32 ? ~0u : (1u << WIDTH) - 1u;
    const u32 word = bit / 32;
    u32 low = w[0], high = 0u;
#pragma unroll
    for (int i = 1; i < WORDS; ++i) {
        low = (u32)i == word ? w[i] : low;
        if constexpr (32 % WIDTH != 0)
            high = (u32)i == word + 1 ? w[i] : high;
    }
    if constexpr (32 % WIDTH == 0)
        return (low >> (bit % 32)) & MASK;
    else
        return (u32)((((u64)high << 32) | low) >> (bit % 32)) & MASK;
}

// Scalar interpretations of a code: its `integer` value and that value as
// F32 (`value`, exact), for local coefficient codes (`Hier`) and for the
// fragment interpretations below, which build on them.
// Unsigned codes less OFFSET (`Offset(c)`, Unsigned at 0).
template <int OFFSET> struct OffsetCode {
    __device__ static __forceinline__ int integer(u32 code) { return (int)code - OFFSET; }
    __device__ static __forceinline__ float value(u32 code) { return (float)integer(code); }
};
// BITS-bit two's complement codes.
template <u32 BITS> struct TwosCode {
    __device__ static __forceinline__ int integer(u32 code) { return (int)(code << (32 - BITS)) >> (32 - BITS); }
    __device__ static __forceinline__ float value(u32 code) { return (float)integer(code); }
};
// 2 (c - K) + 1 (`Odd(K)`): for K = 0 its F32 value is 2^23 + (2c + 1)
// less 2^23.
template <int K> struct OddCode {
    __device__ static __forceinline__ int integer(u32 code) { return 2 * (int)code + 1 - 2 * K; }
    __device__ static __forceinline__ float value(u32 code) {
        if constexpr (K == 0)
            return __uint_as_float(2u * code + 0x4B000001u) - 8388608.0f;
        else
            return (float)integer(code);
    }
};

// Interpretations of a step's codes: their scalar `value` (of a code as
// `P::code` reads it), `decode<O, P>` the four A registers, `s8<P>` the s8
// fragments of rows g and g+8, and `READS<BITS>` whether it reads codes of
// BITS bits.

// Where a decoder reads grid points (`grids::table<GRID>`): in global memory
// (`GlobalPoints`, through the read-only path), or in the block's copy in
// shared memory (`BlockPoints`), which `stage_block_points` fills and which a
// GEMV block reads once a block rather than once a lane per entry, as an L1
// gather of up to one line a lane.
template <class T> struct Pointee;
template <class T> struct Pointee<const T *> {
    typedef T type;
};
template <u32 GRID> struct PointsTable {
    typedef typename Pointee<decltype(grids::table<GRID>::points())>::type Element;
    static constexpr u32 SIZE = grids::table<GRID>::SIZE;
};
struct GlobalPoints {
    static constexpr bool HAS_OP_PAIR = false;
    static constexpr bool HAS_TRELLIS_OP_PAIR = false;
    template <u32 GRID> __device__ static __forceinline__ u32 word(u32 index) {
        return seismic_ld_nc_u32(reinterpret_cast<const u32 *>(grids::table<GRID>::points()) + index);
    }
    template <u32 GRID> __device__ static __forceinline__ uint2 pair(u32 index) {
        return seismic_ld_nc_v2(reinterpret_cast<const uint2 *>(grids::table<GRID>::points()) + index);
    }
};
// The block's copy of grid GRID's points (one per kernel that reads it).
template <u32 GRID> __device__ __forceinline__ typename PointsTable<GRID>::Element *block_points() {
    __shared__ typename PointsTable<GRID>::Element table[PointsTable<GRID>::SIZE];
    return table;
}
struct BlockPoints {
    static constexpr bool HAS_OP_PAIR = false;
    static constexpr bool HAS_TRELLIS_OP_PAIR = false;
    template <u32 GRID> __device__ static __forceinline__ u32 word(u32 index) {
        return reinterpret_cast<const u32 *>(block_points<GRID>())[index];
    }
    template <u32 GRID> __device__ static __forceinline__ uint2 pair(u32 index) {
        return reinterpret_cast<const uint2 *>(block_points<GRID>())[index];
    }
};
// Fill the block's copy of grid GRID's points (block-collective; the caller
// synchronizes the block before any read).
template <u32 GRID> __device__ __forceinline__ void stage_block_points() {
    typename PointsTable<GRID>::Element *table = block_points<GRID>();
    for (u32 i = threadIdx.x; i < PointsTable<GRID>::SIZE; i += blockDim.x)
        table[i] = grids::table<GRID>::points()[i];
}
// The block's pre-converted operand-pair copy of a 4-lane grid (`iq3xxs` 2 KiB,
// `iq3s` 4 KiB, `elastic_off8` 8 KiB): entry `i` holds four `O` operands as two
// `O` pairs (`uint2`), eliminating per-entry `prmt` + `fma` decode work in
// 16-bit GEMVs while keeping `block_points<GRID>` untouched for raw/s8 consumers.
template <class O, u32 GRID> __device__ __forceinline__ uint2 *op_block_points() {
    __shared__ uint2 table[PointsTable<GRID>::SIZE];
    return table;
}
template <class O> struct TrellisOpBlockPoints : BlockPoints {
    static constexpr bool HAS_OP_PAIR = false;
    static constexpr bool HAS_TRELLIS_OP_PAIR = true;
    template <u32 GRID> __device__ static __forceinline__ uint2 trellis_op_pair(u32 index) {
        return op_block_points<O, GRID>()[index];
    }
};
template <class O, bool HAS_TRELLIS_OP = false> struct OpBlockPoints : TrellisOpBlockPoints<O> {
    static constexpr bool HAS_OP_PAIR = true;
    static constexpr bool HAS_TRELLIS_OP_PAIR = HAS_TRELLIS_OP;
    template <u32 GRID> __device__ static __forceinline__ uint2 op_pair(u32 index) {
        return op_block_points<O, GRID>()[index];
    }
};
template <class O, u32 GRID> __device__ __forceinline__ void stage_op_block_points() {
    uint2 *table = op_block_points<O, GRID>();
    for (u32 i = threadIdx.x; i < PointsTable<GRID>::SIZE; i += blockDim.x) {
        if constexpr (GRID == SEISMIC_GRID_ELASTIC_OFF8) {
            table[i] = seismic_ld_nc_v2(O::elastic_op_table() + i);
        } else {
            const u32 bytes = reinterpret_cast<const u32 *>(grids::table<GRID>::points())[i];
            table[i] = make_uint2(O::template codes<0>(prmt(bytes, 0u, 0x4140u)),
                                  O::template codes<0>(prmt(bytes, 0u, 0x4342u)));
        }
    }
}

// A step's slots of planes P (`P::slots`), grid planes' with their points
// read from Src.
template <class G> struct GridPlanes;
template <class P> struct IsGridPlanes {
    static constexpr bool value = false;
};
template <class G> struct IsGridPlanes<GridPlanes<G>> {
    static constexpr bool value = true;
};
template <int PLANES, u32 GRID, int RES_BITS = 0, int FACTOR_RES_BITS = RES_BITS> struct TrellisPlanes;
template <class P> struct IsTrellisPlanes {
    static constexpr bool value = false;
};
template <int PLANES, u32 GRID, int RES_BITS, int FACTOR_RES_BITS>
struct IsTrellisPlanes<TrellisPlanes<PLANES, GRID, RES_BITS, FACTOR_RES_BITS>> {
    static constexpr bool value = true;
};
template <class P> struct TrellisResBits {
    static constexpr int value = 0;
};
template <int PLANES, u32 GRID, int RES_BITS, int FACTOR_RES_BITS>
struct TrellisResBits<TrellisPlanes<PLANES, GRID, RES_BITS, FACTOR_RES_BITS>> {
    static constexpr int value = RES_BITS;
};
template <class P, bool IS_TRELLIS = IsTrellisPlanes<P>::value> struct GemmCarryOf {
    struct type {};
};
template <class P> struct GemmCarryOf<P, true> {
    typedef typename P::GemmCarry type;
};
// The int8 GEMV's superblock of planes P whose whole superblock is S: grid
// planes' lane entries where they hold less (`GridPlanes::LANE_FETCH`,
// `LaneSuper`), else S.
template <class P, class S> struct LaneSuperOf {
    typedef S type;
};
template <class G, class S> struct LaneSuperOf<GridPlanes<G>, S> {
    typedef typename Select<GridPlanes<G>::LANE_FETCH, typename GridPlanes<G>::LaneSuper, S>::type type;
};
// The order the int8 GEMM reads a weight's codes in (`S8_GEMM_ENTRIES`), from
// the two costs that compete. Entry order costs a masked k32 MMA a group
// wherever a group's codes straddle the k16 halves of the MMA (groups of 16
// codes). Slot order costs, for a grid whose points are not magnitudes under
// sign bits (signed points or a delta: `GridCodes::magnitudes`), a point
// lookup by each of an entry's four lanes, where entry order takes one. A
// grid weight reads entry order where it pays no masked MMA or saves those
// lookups, else slot order; every other weight reads slot order. On an RTX
// 3090 (dense_output 4096x12288, 512 rows, INT8, BLOCKS 1; run
// 20261117T213836Z-script-736743), entry order against slot order: IQ2_XS
// 4-10% and IQ2_S 6-8% slower (magnitude grids, groups of 16; IQ2_S spilling
// 104 stack bytes, not 24), IQ1_M 3-6% faster (a delta grid, groups of 16).
template <class P, int GROUP> __host__ __device__ constexpr bool s8_gemm_entries() {
    if constexpr (IsTrellisPlanes<P>::value)
        return true;
    else if constexpr (IsGridPlanes<P>::value)
        return GROUP >= 32 || !P::codes::magnitudes();
    else
        return false;
}

template <class P, class Src> struct SlotsOf {
    template <class Raw> __device__ static __forceinline__ void read(const Raw &raw, int step, u32 &low, u32 &high) {
        if constexpr (IsGridPlanes<P>::value || IsTrellisPlanes<P>::value)
            P::template slots<Src>(raw, step, low, high);
        else
            P::slots(raw, step, low, high);
    }
};

// Linear codes (`OffsetCode`): the offset subtracted exactly in the
// operand (`O::codes<OFFSET>`), in the s8 bytes (`s8_less`) and in the
// integer value; codes below 128.
template <u32 OFFSET> struct Linear : OffsetCode<(int)OFFSET> {
    template <int BITS> static constexpr bool READS = BITS < 8;
    template <class O, class P, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode(const typename P::Raw &raw, int step, u32 (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a[i] = O::template codes<OFFSET>(P::pair(raw, step, i));
    }
    template <class P, class Src = GlobalPoints> __device__ static __forceinline__ S8Pair s8(const typename P::Raw &raw, int step) {
        const S8Pair pair = P::s8(raw, step);
        if constexpr (OFFSET != 0)
            return S8Pair{s8_less<OFFSET>(pair.row_g), s8_less<OFFSET>(pair.row_g8)};
        else
            return pair;
    }
};

// Odd codes 2 (c - K) + 1 (`OddCode`): each code doubled with its low bit
// set, 2c + 1, then K twice subtracted as `Linear` subtracts its offset (in
// the operand, the s8 bytes and the integer value); codes below 64.
template <u32 K> struct Odd : OddCode<(int)K> {
    template <int BITS> static constexpr bool READS = BITS < 7;
    template <class O, class P, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode(const typename P::Raw &raw, int step, u32 (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a[i] = O::template codes<2 * K>((P::pair(raw, step, i) << 1) | 0x00010001u);
    }
    template <class P, class Src = GlobalPoints> __device__ static __forceinline__ S8Pair s8(const typename P::Raw &raw, int step) {
        const S8Pair pair = P::s8(raw, step);
        const S8Pair odd{(pair.row_g << 1) | 0x01010101u, (pair.row_g8 << 1) | 0x01010101u};
        if constexpr (K != 0)
            return S8Pair{s8_less<2 * K>(odd.row_g), s8_less<2 * K>(odd.row_g8)};
        else
            return odd;
    }
};

// Two's complement 8-bit codes, the operand bytes themselves, read from a
// step's slots (`P::slots`).
struct Twos : TwosCode<8> {
    template <int BITS> static constexpr bool READS = BITS == 8;
    template <class O, class P, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode(const typename P::Raw &raw, int step, u32 (&a)[4]) {
        if constexpr (IsTrellisPlanes<P>::value) {
            P::template decode_operands<O, Src>(raw, step, a);
        } else {
            u32 low, high;
            SlotsOf<P, Src>::read(raw, step, low, high);
            slot_operands<O>(low, high, a);
        }
    }
    template <class P, class Src = GlobalPoints> __device__ static __forceinline__ S8Pair s8(const typename P::Raw &raw, int step) {
        u32 low, high;
        SlotsOf<P, Src>::read(raw, step, low, high);
        return slot_s8(low, high);
    }
};

// Codebook ID's codes, read from a step's 4-bit nibbles: s8 table values.
template <u32 ID> struct Table {
    typedef typename CodebookOf<ID>::type B;
    template <int BITS> static constexpr bool READS = BITS == 4;
    __device__ static __forceinline__ float value(u32 code) { return (float)(int)(signed char)B::values(code); }
    template <class O> __device__ static __forceinline__ void decode_word(u32 word, u32 (&a)[4]) {
        B::template decode<O>(word, a);
    }
    template <class O, class P, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode(const typename P::Raw &raw, int step, u32 (&a)[4]) {
        decode_word<O>(P::nibbles(raw, step), a);
    }
    template <class P, class Src = GlobalPoints> __device__ static __forceinline__ S8Pair s8(const typename P::Raw &raw, int step) {
        return B::s8(P::nibbles(raw, step));
    }
};

// E4M3 bytes (`registry::ValueCodes::E4m3`), read from a step's slots
// (`P::slots`) as their exact values v, which both 16-bit operands hold
// exactly (E4M3's values, 2^-9 .. 448 with three mantissa bits, lie in
// F16's and BF16's). A code's sign is kept on a zero; both NaN codes
// (S.1111.111) are the registry's one NaN, 0x7fc00000 (an operand's quiet
// NaN, which widens to it). No int8 form takes them (`forms::cuda_int8`),
// so they have no s8 bytes.
struct E4M3 {
    template <int BITS> static constexpr bool READS = BITS == 8;
    // v: an E4M3 code's magnitude is the UE4M3 value of its bits
    // (`UE4M3Scale::decode`, which ignores the sign bit), under its sign but
    // a NaN code's.
    __device__ static __forceinline__ float value(u32 code) {
        const float magnitude = UE4M3Scale::decode(code);
        return (code & 0x7Fu) == 0x7Fu ? magnitude
                                       : __uint_as_float(__float_as_uint(magnitude) | ((code & 0x80u) << 24));
    }
    // The codes in bits 0..7 and 16..23 of `pair` (its other bits ignored)
    // as an O pair. A code's magnitude bits (e e e e m m m) at the operand's
    // low exponent bits and top mantissa bits read v 2^(7 - bias), for e = 0
    // the operand's subnormal, so one exact scaling by 2^(bias - 7) forms v;
    // its sign bit is the operand's but a NaN code's, and a NaN code's
    // operand takes a positive quiet NaN's exponent and top mantissa bit.
    template <class O> __device__ static __forceinline__ u32 operands(u32 pair) {
        constexpr u32 FACTOR = O::BIAS_POWER - (7u << O::MANTISSA);
        constexpr u32 QUIET_NAN = 0x7FFFu & ~((1u << (O::MANTISSA - 1)) - 1u);
        const u32 magnitude = pair & 0x007F007Fu;
        const u32 nan = ((magnitude + 0x00010001u) >> 7) & 0x00010001u;
        return O::scale(magnitude << (O::MANTISSA - 3), FACTOR * 0x00010001u) |
               (((pair & 0x00800080u) << 8) & ~(nan * 0x8000u)) | nan * QUIET_NAN;
    }
    // Register i: slots i (low half) and 4 + i, byte i of `low` and `high`.
    template <class O, class P, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode(const typename P::Raw &raw, int step, u32 (&a)[4]) {
        u32 low, high;
        SlotsOf<P, Src>::read(raw, step, low, high);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a[i] = operands<O>(prmt(low, high, (u32)i | ((u32)(4 + i) << 8)));
    }
};

// value = scale * C's value of `code` - bias (the registry's decode
// recipe): an offset code's value is its exact integer difference
// (`OffsetCode`), times the scale; a stored bias is subtracted exactly.
template <class C, bool BIAS> __device__ __forceinline__ float coded_value(u32 code, float scale, float bias) {
    if constexpr (BIAS)
        return seismic_fma_rn(scale, C::value(code), -bias);
    else
        return scale * C::value(code);
}

// Coefficients. A component reads, for a decoder value `w` (its base,
// stride, `scales` and `supers` offsets and `supers_bytes`), a row's
// coefficient of one group (`coefficient`), a superblock's packed fields of
// rows g and g+8 (`block`) and one k-block's coefficients from them
// (`coefficients`), and the GEMM's staged words of a superblock
// (`SUPER_WORDS`, `super_word`, `word_kblock`, `staged_coefficient`). Scales
// carry the codes' exponent CODE_EXPONENT; a bias is the value subtracted
// (value = scale * code - bias).

// Coalesced warp loader for an mma16 tile's `TileFactors` plane: one
// superblock holds `16 * ROW_BYTES` contiguous bytes in
// `[g = 0..7][row g (ROW_BYTES B), row g+8 (ROW_BYTES B)]` order.
// Split into `fetch` (coalesced global loads ONLY — zero shuffles, so
// double-buffered `load(next, sb + 1)` stays 100% asynchronous and overlaps
// with `compute(current, sb)`) and `unpack` (warp shuffles at consume time,
// once per superblock).
template <int ROW_BYTES> struct TileFactors {
    static_assert(ROW_BYTES >= 2, "tile factors are at least two bytes per row");
    static constexpr int ROW_WORDS = (ROW_BYTES + 3) / 4;
    static constexpr int QUAD_WORDS = (2 * ROW_BYTES + 3) / 4;
    static constexpr int TILE_WORDS = 4 * ROW_BYTES;
    static constexpr int PASSES = (TILE_WORDS + 31) / 32;
    static constexpr int RAW_WORDS = ROW_BYTES == 32 ? 4 : ROW_BYTES == 16 ? 2 : ROW_BYTES == 8 ? 1 : PASSES;

    struct Raw {
        u32 v[RAW_WORDS];
    };

    __device__ static __forceinline__ Raw fetch(const u8 *base, u32 lane) {
        Raw raw;
        if constexpr (ROW_BYTES == 32) {
            const uint4 x = seismic_ld_nc_v4(base + 16 * lane);
            raw.v[0] = x.x, raw.v[1] = x.y, raw.v[2] = x.z, raw.v[3] = x.w;
        } else if constexpr (ROW_BYTES == 16) {
            const uint2 x = seismic_ld_nc_v2(base + 8 * lane);
            raw.v[0] = x.x, raw.v[1] = x.y;
        } else if constexpr (ROW_BYTES == 8) {
            raw.v[0] = seismic_ld_nc_u32(base + 4 * lane);
        } else {
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const u32 idx = (u32)(32 * p) + lane;
                raw.v[p] = idx < (u32)TILE_WORDS ? seismic_ld_nc_u32(base + 4 * idx) : 0u;
            }
        }
        return raw;
    }

    __device__ static __forceinline__ void unpack(const Raw &raw, u32 lane, u32 (&out)[2][ROW_WORDS]) {
        if constexpr (ROW_BYTES % 2 != 0) {
            // Odd ROW_BYTES (e.g. 3, 5, 7, 9, 11 for Elastic trellis TileFactors):
            // 16 * ROW_BYTES is a multiple of 16, TILE_WORDS = 4 * ROW_BYTES.
            const u32 g = lane / 4;
            const u32 off0 = g * (u32)(2 * ROW_BYTES);
            const u32 off1 = off0 + (u32)ROW_BYTES;
            const u32 w0 = off0 >> 2, b0 = (off0 & 3u) * 8u;
            const u32 w1 = off1 >> 2, b1 = (off1 & 3u) * 8u;
            auto read_word = [&](u32 idx) -> u32 {
                const u32 clamped = idx < (u32)TILE_WORDS ? idx : (u32)(TILE_WORDS - 1);
                if constexpr (PASSES == 1) {
                    return seismic_shfl_idx_u32(raw.v[0], clamped);
                } else {
                    const u32 src = clamped & 31u;
                    const u32 pass = clamped >> 5;
                    u32 val = 0u;
#pragma unroll
                    for (int p = 0; p < PASSES; ++p) {
                        const u32 s = seismic_shfl_idx_u32(raw.v[p], src);
                        if (pass == (u32)p)
                            val = s;
                    }
                    return val;
                }
            };
#pragma unroll
            for (int w = 0; w < ROW_WORDS; ++w) {
                out[0][w] = __funnelshift_r(read_word(w0 + (u32)w), read_word(w0 + (u32)w + 1u), b0);
                out[1][w] = __funnelshift_r(read_word(w1 + (u32)w), read_word(w1 + (u32)w + 1u), b1);
            }
            return;
        }
        u32 q[QUAD_WORDS];
        if constexpr (ROW_BYTES == 32) {
            const u32 quad = lane & ~3u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                q[4 * t + 0] = seismic_shfl_idx_u32(raw.v[0], quad + (u32)t);
                q[4 * t + 1] = seismic_shfl_idx_u32(raw.v[1], quad + (u32)t);
                q[4 * t + 2] = seismic_shfl_idx_u32(raw.v[2], quad + (u32)t);
                q[4 * t + 3] = seismic_shfl_idx_u32(raw.v[3], quad + (u32)t);
            }
        } else if constexpr (ROW_BYTES == 16) {
            const u32 quad = lane & ~3u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                q[2 * t + 0] = seismic_shfl_idx_u32(raw.v[0], quad + (u32)t);
                q[2 * t + 1] = seismic_shfl_idx_u32(raw.v[1], quad + (u32)t);
            }
        } else if constexpr (ROW_BYTES == 8) {
            const u32 quad = lane & ~3u;
#pragma unroll
            for (int t = 0; t < 4; ++t)
                q[t] = seismic_shfl_idx_u32(raw.v[0], quad + (u32)t);
        } else {
            const u32 g = lane / 4;
#pragma unroll
            for (int i = 0; i < QUAD_WORDS; ++i) {
                const u32 idx = g * (u32)QUAD_WORDS + (u32)i;
                const u32 src = idx & 31u;
                const u32 pass = idx >> 5;
                u32 val = 0u;
#pragma unroll
                for (int p = 0; p < PASSES; ++p) {
                    const u32 s = seismic_shfl_idx_u32(raw.v[p], src);
                    if (pass == (u32)p)
                        val = s;
                }
                q[i] = val;
            }
        }
        if constexpr (ROW_BYTES % 4 == 0) {
#pragma unroll
            for (int w = 0; w < ROW_WORDS; ++w) {
                out[0][w] = q[w];
                out[1][w] = q[ROW_WORDS + w];
            }
        } else {
#pragma unroll
            for (int w = 0; w < ROW_WORDS - 1; ++w) {
                out[0][w] = q[w];
                out[1][w] = __funnelshift_r(q[ROW_WORDS - 1 + w], q[ROW_WORDS + w], 16);
            }
            out[0][ROW_WORDS - 1] = q[ROW_WORDS - 1] & 0xFFFFu;
            out[1][ROW_WORDS - 1] = q[QUAD_WORDS - 1] >> 16;
        }
    }
};

// Direct coefficients: a scale S (with BIAS a bias after it) per GROUP
// codes, rows holding whole storage groups of STORAGE codes. A 64-code
// k-block holds GROUPS whole groups, or lies in one group of whole k-blocks
// (GROUPS 1). WHOLE when rows hold whole superblocks.
template <class S, int GROUP_, bool BIAS_, int STORAGE, int CODE_EXPONENT> struct Direct {
    static constexpr int GROUP = GROUP_;
    // Codes of a superblock, the GEMV's and GEMM's unit of coefficients,
    // and its k-blocks.
    static constexpr int SUPER = 256;
    static constexpr int KBLOCKS = SUPER / 64;
    static_assert(SUPER % GROUP == 0, "a superblock holds whole groups (and a k-block whole groups or one's share)");
    static constexpr int GROUPS = GROUP <= 64 ? 64 / GROUP : 1;
    static constexpr bool BIAS = BIAS_;
    static constexpr bool WHOLE = STORAGE % SUPER == 0;
    // Whether group scales decode directly into packed 16-bit MMA operands
    // (`OpBF16` / `OpF16`) in registers without F32 `COEF_AREA` staging.
    static constexpr bool DIRECT_OPERAND_SCALE =
        Same<S, UE4M3Scale>::value && GROUP_ == 16 && !BIAS_ && CODE_EXPONENT == -1;
    template <class O, int SHIFT = 0>
    __device__ static __forceinline__ u32 staged_scale_pair(const u32 *words, u64 kblock, int half) {
        static_assert(DIRECT_OPERAND_SCALE, "direct operand scale requires UE4M3 group-16 scales");
        return UE4M3Scale::template decode_pair<O, CODE_EXPONENT + SHIFT>(words[kblock % KBLOCKS] >> (16 * half));
    }
    // The group (of a row's, or of a superblock's from its k-block q) of
    // group `group` of k-block `kblock`.
    template <class T> __host__ __device__ static constexpr T group_of(T kblock, int group) {
        if constexpr (GROUP <= 64)
            return kblock * GROUPS + (T)group;
        else
            return kblock / (GROUP / 64);
    }
    // Bytes of a group's coefficients, and of a full superblock's per row.
    static_assert(!BIAS || STORAGE == GROUP, "a group's bias follows its scale");
    static constexpr int GROUP_BYTES = S::BYTES * (BIAS ? 2 : 1);
    static constexpr int BLOCK_BYTES = SUPER / GROUP * GROUP_BYTES;
    static_assert(BLOCK_BYTES == 2 || BLOCK_BYTES == 4 || BLOCK_BYTES == 8 || BLOCK_BYTES % 16 == 0,
                  "a superblock's coefficients are 2, 4, 8 or whole 16 bytes");
    static constexpr int BLOCK_WORDS = (BLOCK_BYTES + 3) / 4;
    // Bytes per row held by superblock `sb` in `TileFactors` (`BLOCK_BYTES`
    // for every full superblock, smaller only for a partial last superblock
    // when `!WHOLE`).
    __device__ static __forceinline__ u32 sb_row_bytes(u64 supers_bytes, u64 sb) {
        if constexpr (WHOLE)
            return (u32)BLOCK_BYTES;
        const u64 rem = supers_bytes - sb * BLOCK_BYTES;
        return rem < (u64)BLOCK_BYTES ? (u32)rem : (u32)BLOCK_BYTES;
    }
    template <class W> __device__ static __forceinline__ const u8 *sb_base(const W &w, u64 tile, u64 sb) {
        return w.base + tile * 16 * w.stride + w.supers * 16 + sb * 16 * BLOCK_BYTES;
    }
    // Byte offset of group g's scale within a superblock; its bias follows it.
    __host__ __device__ static constexpr u64 scale_offset(u64 g) { return g * GROUP_BYTES; }
    // Group `g` of a row's (or superblock's) factors at `supers` (also called by `rows16.cuh`).
    __device__ static __forceinline__ void at(const u8 *, const u8 *supers, u64 g, float &scale, float &bias) {
        scale = DecodeScaled<S>::template read<CODE_EXPONENT>(supers + scale_offset(g));
        bias = BIAS ? -S::read(supers + scale_offset(g) + S::BYTES) : 0.0f;
    }
    template <class W>
    __device__ static __forceinline__ void coefficient(const W &w, u64 row, u64 kblock, int group, float &scale,
                                                       float &bias) {
        const u64 sb = kblock / KBLOCKS;
        const u32 rb = sb_row_bytes(w.supers_bytes, sb);
        const u8 *row_sb = sb_base(w, row / 16, sb) + record_factor_place((u32)(row % 16)) * (u64)rb;
        at(nullptr, row_sb, group_of(kblock % KBLOCKS, group), scale, bias);
    }
    // The scale (and bias) at byte `at` of a superblock's coefficient
    // words, and group g of them (its first group's at byte 0).
    __device__ static __forceinline__ void decode_at(const u32 *words, u64 at, float &scale, float &bias) {
        scale = DecodeScaled<S>::template decode<CODE_EXPONENT>(words[at / 4] >> (8 * (at % 4)));
        if constexpr (BIAS) {
            const u64 b = at + S::BYTES;
            bias = -S::decode(words[b / 4] >> (8 * (b % 4)));
        } else {
            bias = 0.0f;
        }
    }
    __device__ static __forceinline__ void decode(const u32 *words, int g, float &scale, float &bias) {
        decode_at(words, scale_offset((u64)g), scale, bias);
    }
    // The coefficient words of one superblock of rows g, g+8.
    struct Block {
        u32 words[2][BLOCK_WORDS];
    };
    __device__ static __forceinline__ void load_row(const u8 *fields, u32 rb, u32 (&words)[BLOCK_WORDS]) {
        if constexpr (BLOCK_BYTES == 2) {
            words[0] = *reinterpret_cast<const u16 *>(fields);
        } else if constexpr (BLOCK_BYTES == 4) {
            words[0] = rb == 4u ? seismic_ld_nc_u32(fields) : (u32)*reinterpret_cast<const u16 *>(fields);
        } else if constexpr (WHOLE) {
#pragma unroll
            for (int w = 0; w < BLOCK_WORDS; ++w)
                words[w] = seismic_ld_nc_u32(fields + 4 * w);
        } else {
            if (rb == (u32)BLOCK_BYTES) {
                if constexpr (BLOCK_BYTES == 8) {
                    const uint2 v = seismic_ld_nc_v2(fields);
                    words[0] = v.x;
                    words[1] = v.y;
                } else {
#pragma unroll
                    for (int c = 0; c < BLOCK_BYTES / 16; ++c) {
                        const uint4 v = seismic_ld_nc_v4(fields + 16 * c);
                        words[4 * c] = v.x, words[4 * c + 1] = v.y, words[4 * c + 2] = v.z, words[4 * c + 3] = v.w;
                    }
                }
            } else {
#pragma unroll
                for (int w = 0; w < BLOCK_WORDS; ++w)
                    words[w] = 0u;
#pragma unroll
                for (int h = 0; h < BLOCK_BYTES / 2; ++h)
                    if ((u32)(2 * h) < rb)
                        words[h / 2] |= (u32)reinterpret_cast<const u16 *>(fields)[h] << (16 * (h % 2));
            }
        }
    }
    typedef typename TileFactors<BLOCK_BYTES>::Raw SuperBlock;
    template <class W>
    __device__ static __forceinline__ SuperBlock block(const W &w, u64 tile, u64 superblock, u32 lane) {
        const u32 rb = sb_row_bytes(w.supers_bytes, superblock);
        if (WHOLE || rb == (u32)BLOCK_BYTES)
            return TileFactors<BLOCK_BYTES>::fetch(sb_base(w, tile, superblock), lane);
        return SuperBlock{};
    }
    template <class W>
    __device__ static __forceinline__ Block unpack_block(const W &w, const SuperBlock &raw, u64 tile, u64 superblock,
                                                         u32 lane) {
        Block blk;
        const u32 rb = sb_row_bytes(w.supers_bytes, superblock);
        if (WHOLE || rb == (u32)BLOCK_BYTES) {
            TileFactors<BLOCK_BYTES>::unpack(raw, lane, blk.words);
        } else {
            const u8 *base = sb_base(w, tile, superblock);
            const u32 g = lane / 4;
            load_row(base + (2u * g) * rb, rb, blk.words[0]);
            load_row(base + (2u * g + 1u) * rb, rb, blk.words[1]);
        }
        return blk;
    }
    template <class W> __device__ static __forceinline__ Block block_rows(const W &w, u64 a, u64 b, u64 superblock) {
        Block blk;
        const u32 rb = sb_row_bytes(w.supers_bytes, superblock);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const u64 row = r == 0 ? a : b;
            load_row(sb_base(w, row / 16, superblock) + record_factor_place((u32)(row % 16)) * (u64)rb, rb,
                     blk.words[r]);
        }
        return blk;
    }
    template <class W>
    __device__ static __forceinline__ void coefficients(const W &, const Block &block, int q, Coefficients<GROUPS> &c) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (GROUPS == 4 && !BIAS && S::BYTES == 1) {
                // A k-block's four one-byte scales are one word.
                Decode4<S>::template get<CODE_EXPONENT>(block.words[r][q], c.scale[r]);
#pragma unroll
                for (int group = 0; group < 4; ++group)
                    c.bias[r][group] = 0.0f;
            } else {
#pragma unroll
                for (int group = 0; group < GROUPS; ++group)
                    decode(block.words[r], group_of(q, group), c.scale[r][group], c.bias[r][group]);
            }
        }
    }
    // GEMM staging: the superblock's aligned 4-byte coefficient words in
    // `TileFactors`. A word's first k-block is that of the first group whose
    // scale or bias it holds.
    static constexpr int SUPER_WORDS = BLOCK_WORDS;
    template <class W> __device__ static __forceinline__ const u8 *super_word(const W &w, u64 row, u64 superblock, int word) {
        const u32 rb = sb_row_bytes(w.supers_bytes, superblock);
        const u32 off = (record_factor_place((u32)(row % 16)) * rb) & ~3u;
        return sb_base(w, row / 16, superblock) + off + 4 * word;
    }
    __host__ __device__ static constexpr int word_kblock(int word) {
        return (int)((u64)(4 * word) / GROUP_BYTES * GROUP / 64);
    }
    template <class W>
    __device__ static __forceinline__ void staged_coefficient(const W &w, const u32 *words, u32 r, u64 kblock,
                                                              int group, float &scale, float &bias) {
        const u32 rb = sb_row_bytes(w.supers_bytes, kblock / KBLOCKS);
        const u32 phase = (record_factor_place(r) * rb) & 3u;
        decode_at(words, phase + scale_offset(group_of(kblock % KBLOCKS, group)), scale, bias);
    }
};

// Elastic trellis direct superblock coefficients: in `mma16`, `TileFactors`
// packs `[trellis_init: INIT0_BYTES (| trellis_bank1_init: INIT1_BYTES) | S_hi: 1B (| S_lo_rel: 1B)]`:
//   - `EQ1..EQ4` (`HIGH_BITS == 0`): `ROW_BYTES = 3, 4, 5, 6`
//   - Legacy `el6_legacy`/`el8_legacy` (`HIGH_BITS == 4`): `ROW_BYTES = 5, 7`, `REL_SCALE_MULT = 1/16`
//   - Dual-Bank `EQ5..EQ8` (`HIGH_BITS == 5..8`): `ROW_BYTES = 9, 10, 11, 12`, `REL_SCALE_MULT = 1/(64 << q)`
// When `HAS_RESIDUAL` is true, `bias` carries `S_lo = S_hi * REL_SCALE_MULT * UE4M3(S_lo_rel)`.
template <class S, int PLANES, int HIGH_BITS = 0> struct TrellisDirect {
    static_assert(PLANES >= 1 && PLANES <= 4, "Elastic trellis has 1 to 4 planes");
    static_assert(S::BYTES == 1, "Elastic trellis block scale is 1-byte UE4M3");
    static_assert(HIGH_BITS == 0 || HIGH_BITS == 2 || HIGH_BITS == 4 || (HIGH_BITS >= 5 && HIGH_BITS <= 8),
                  "Elastic trellis refinement must be 0, legacy 2/4, or dual-bank 5..8");
    static constexpr bool HAS_RESIDUAL = (HIGH_BITS != 0);
    static constexpr bool IS_DUAL_BANK = (HIGH_BITS > 4);
    static constexpr int BANK1_PLANES = IS_DUAL_BANK ? (HIGH_BITS - 4) : 0;
    static constexpr int INIT0_BYTES = (10 * PLANES + 7) / 8;
    static constexpr int INIT1_BYTES = BANK1_PLANES > 0 ? ((10 * BANK1_PLANES + 7) / 8) : 0;
    static constexpr int INIT_BYTES = INIT0_BYTES + INIT1_BYTES;
    static constexpr int ROW_BYTES = INIT_BYTES + S::BYTES + (HAS_RESIDUAL ? 1 : 0);
    static constexpr float REL_SCALE_MULT =
        IS_DUAL_BANK ? (1.0f / (float)(64u << BANK1_PLANES)) : (HAS_RESIDUAL ? 0.0625f : 0.0f);
    static constexpr int GROUP = 256;
    static constexpr int SUPER = 256;
    static constexpr int KBLOCKS = 4;
    static constexpr int GROUPS = 1;
    static constexpr bool BIAS = false;
    static constexpr bool WHOLE = true;
    static constexpr bool DIRECT_OPERAND_SCALE = false;
    static constexpr int BLOCK_BYTES = ROW_BYTES;
    static constexpr int BLOCK_WORDS = (ROW_BYTES + 3) / 4;
    template <class W> __device__ static __forceinline__ const u8 *sb_base(const W &w, u64 tile, u64 sb) {
        return w.base + tile * 16 * w.stride + w.supers * 16 + sb * 16 * ROW_BYTES;
    }
    __device__ static __forceinline__ void at(const u8 *, const u8 *supers, u64 g, float &scale, float &bias) {
        if constexpr (HAS_RESIDUAL) {
            scale = S::read(supers + 2 * g);
            bias = scale * REL_SCALE_MULT * S::read(supers + 2 * g + 1);
        } else {
            scale = S::read(supers + g);
            bias = 0.0f;
        }
    }
    __device__ static __forceinline__ float rel_mult_at(const u8 *supers, u64 g) {
        return HAS_RESIDUAL ? (REL_SCALE_MULT * S::read(supers + 2 * g + 1)) : 0.0f;
    }
    template <class W>
    __device__ static __forceinline__ void coefficient(const W &w, u64 row, u64 kblock, int, float &scale, float &bias) {
        const u8 *row_sb = sb_base(w, row / 16, kblock / KBLOCKS) + record_factor_place((u32)(row % 16)) * ROW_BYTES;
        scale = S::read(row_sb + INIT_BYTES);
        bias = HAS_RESIDUAL ? (scale * REL_SCALE_MULT * S::read(row_sb + INIT_BYTES + 1)) : 0.0f;
    }
    __device__ static __forceinline__ void decode(const u32 *words, int, float &scale, float &bias) {
        scale = S::decode(words[INIT_BYTES / 4] >> (8 * (INIT_BYTES % 4)));
        if constexpr (HAS_RESIDUAL) {
            constexpr int REL_OFF = INIT_BYTES + 1;
            bias = scale * REL_SCALE_MULT * S::decode(words[REL_OFF / 4] >> (8 * (REL_OFF % 4)));
        } else {
            bias = 0.0f;
        }
    }
    struct Block {
        u32 words[2][BLOCK_WORDS];
    };
    __device__ static __forceinline__ u32 ld_nc_guarded_u32(const void *global) {
        u32 value;
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(value) : "l"(global));
        return value;
    }
    __device__ static __forceinline__ void load_row(const u8 *sb_ptr, u32 off, u32 (&words)[BLOCK_WORDS]) {
        const u32 aligned = off & ~3u;
        const u32 rem = off & 3u;
        const u32 w0 = seismic_ld_nc_u32(sb_ptr + aligned);
        if constexpr (ROW_BYTES == 4) {
            words[0] = w0;
        } else if constexpr (BLOCK_WORDS == 1) {
            if (rem + (u32)ROW_BYTES <= 4u)
                words[0] = w0 >> (8u * rem);
            else
                words[0] = __funnelshift_r(w0, ld_nc_guarded_u32(sb_ptr + aligned + 4u), 8u * rem);
        } else if constexpr (BLOCK_WORDS == 2) {
            const u32 w1 = seismic_ld_nc_u32(sb_ptr + aligned + 4u);
            const u32 sh = 8u * rem;
            words[0] = rem == 0u ? w0 : __funnelshift_r(w0, w1, sh);
            if (rem + (u32)ROW_BYTES <= 8u)
                words[1] = w1 >> sh;
            else
                words[1] = __funnelshift_r(w1, ld_nc_guarded_u32(sb_ptr + aligned + 8u), sh);
        } else {
            static_assert(BLOCK_WORDS == 3, "TrellisDirect supports up to 12-byte factor records");
            const u32 w1 = seismic_ld_nc_u32(sb_ptr + aligned + 4u);
            const u32 w2 = seismic_ld_nc_u32(sb_ptr + aligned + 8u);
            const u32 sh = 8u * rem;
            words[0] = rem == 0u ? w0 : __funnelshift_r(w0, w1, sh);
            words[1] = rem == 0u ? w1 : __funnelshift_r(w1, w2, sh);
            if (rem + (u32)ROW_BYTES <= 12u)
                words[2] = w2 >> sh;
            else
                words[2] = __funnelshift_r(w2, ld_nc_guarded_u32(sb_ptr + aligned + 12u), sh);
        }
    }
    typedef typename TileFactors<ROW_BYTES>::Raw SuperBlock;
    template <class W>
    __device__ static __forceinline__ SuperBlock block(const W &w, u64 tile, u64 superblock, u32 lane) {
        return TileFactors<ROW_BYTES>::fetch(sb_base(w, tile, superblock), lane);
    }
    template <class W>
    __device__ static __forceinline__ Block unpack_block(const W &, const SuperBlock &raw, u64, u64, u32 lane) {
        Block blk;
        TileFactors<ROW_BYTES>::unpack(raw, lane, blk.words);
        return blk;
    }
    template <class W> __device__ static __forceinline__ Block block_rows(const W &w, u64 a, u64 b, u64 superblock) {
        Block blk;
        load_row(sb_base(w, a / 16, superblock), record_factor_place((u32)(a % 16)) * (u32)ROW_BYTES, blk.words[0]);
        load_row(sb_base(w, b / 16, superblock), record_factor_place((u32)(b % 16)) * (u32)ROW_BYTES, blk.words[1]);
        return blk;
    }
    template <class W>
    __device__ static __forceinline__ void coefficients(const W &, const Block &block, int, Coefficients<1> &c) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
            decode(block.words[r], 0, c.scale[r][0], c.bias[r][0]);
    }
    // Stage the full aligned `[trellis_init (| trellis_bank1_init) | S_hi (| S_lo_rel)]`
    // record into SMEM once per superblock so both `staged_coefficient` and
    // Trellis GEMM `q == 0` `carry0`/`carry1` read from SMEM with zero global loads.
    static constexpr int MAX_REM = (ROW_BYTES % 4 == 0) ? 0 : ((ROW_BYTES % 2 == 0) ? 2 : 3);
    static constexpr int SUPER_WORDS = (ROW_BYTES + MAX_REM + 3) / 4;
    template <class W> __device__ static __forceinline__ const u8 *super_word(const W &w, u64 row, u64 superblock, int word) {
        const u32 off = record_factor_place((u32)(row % 16)) * (u32)ROW_BYTES;
        const u32 aligned = off & ~3u;
        const u32 byte_off = aligned + 4u * (u32)word;
        const u32 limit = 16u * (u32)ROW_BYTES - 4u;
        return sb_base(w, row / 16, superblock) + (byte_off <= limit ? byte_off : limit);
    }
    __host__ __device__ static constexpr int word_kblock(int) { return 0; }
    template <class W>
    __device__ static __forceinline__ void staged_coefficient(const W &, const u32 *words, u32 r, u64, int,
                                                              float &scale, float &bias) {
        const u32 s_off = ((record_factor_place(r) * (u32)ROW_BYTES) & 3u) + (u32)INIT_BYTES;
        scale = S::decode(words[s_off >> 2] >> (8u * (s_off & 3u)));
        if constexpr (HAS_RESIDUAL) {
            const u32 rel_off = s_off + 1u;
            bias = scale * REL_SCALE_MULT * S::decode(words[rel_off >> 2] >> (8u * (rel_off & 3u)));
        } else {
            bias = 0.0f;
        }
    }
};

// A hierarchical group's bias term (`registry::LocalBias`): none, a minimum
// code under the minimum factor, subtracted (SIGN < 0) or added
// (`MinimumBias`), or a signed bias of 2^EXPONENT times the group's scale,
// signed by the top bit of its carried local code past its SCALE_BITS-bit
// scale code (`SignedBias`).
struct NoBias {
    __host__ __device__ static constexpr bool minimum() { return false; }
    __host__ __device__ static constexpr bool signed_bias() { return false; }
};
template <int SIGN> struct MinimumBias {
    __host__ __device__ static constexpr bool minimum() { return true; }
    __host__ __device__ static constexpr bool signed_bias() { return false; }
    __host__ __device__ static constexpr bool subtracted() { return SIGN < 0; }
};
template <int EXPONENT, u32 SCALE_BITS> struct SignedBias {
    __host__ __device__ static constexpr bool minimum() { return false; }
    __host__ __device__ static constexpr bool signed_bias() { return true; }
    __host__ __device__ static constexpr int exponent() { return EXPONENT; }
    __host__ __device__ static constexpr u32 scale_bits() { return SCALE_BITS; }
};

// Hierarchical coefficients: per GROUP codes a LOCAL_BITS-bit scale code
// (and with a minimum bias B a minimum code after it), interpreted by L,
// under a factor FS (and a minimum factor) per FACTOR_GROUP codes: scale =
// factor 2^(EXPONENT + CODE_EXPONENT) L(scale code) and value = scale code -
// bias with bias = -(+-minimum factor 2^EXPONENT L(minimum code)). With a
// signed bias B the scale code is the local code's low B::scale_bits() bits:
// scale = factor 2^(EXPONENT + CODE_EXPONENT) L(scale code), and the bias
// adds factor 2^(EXPONENT + B::exponent()) (+-L(scale code)), - where the
// code's top bit is set. A factor group's factors are a half word or a word
// of the supers plane, and it is the storage group (`Repr::storage_group`),
// so rows hold whole ones. The GEMV and GEMM take coefficients a superblock
// of 256 codes at a time (`block`, `super_word`), each from one factor
// group, so they require factor groups of 256 codes. Where the codes are is
// the component: the scales plane (`Hier`) or carried in grid entries
// (`CarriedHier`, the only codes with a signed bias); `HierFactors` is what
// both share.
template <class FS, int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, class L, int GROUP_, int FACTOR_GROUP, class B>
struct HierFactors {
    typedef L local;
    static constexpr int GROUP = GROUP_;
    static constexpr int GROUPS = 64 / GROUP;
    // Codes of a factor group (`_COEFF_FACTOR_GROUP`), and its k-blocks.
    __host__ __device__ static constexpr int factor_group() { return FACTOR_GROUP; }
    static_assert(FACTOR_GROUP == 256, "the GEMV's and GEMM's superblock of 256 codes is one factor group");
    static constexpr int KBLOCKS = FACTOR_GROUP / 64;
    static constexpr bool BIAS = B::minimum() || B::signed_bias();
    static constexpr bool WHOLE = true;
    // Bits of a group's codes.
    static constexpr u32 WIDTH = LOCAL_BITS * (B::minimum() ? 2 : 1);
    // Bytes of a superblock's factors, and of the aligned word holding them.
    static constexpr int FACTOR_BYTES = FS::BYTES * (B::minimum() ? 2 : 1);
    static_assert(FACTOR_BYTES == 2 || FACTOR_BYTES == 4, "a superblock's factors are a half word or a word");
    // The superblock's factors from the bits of their word: (scale factor
    // 2^(EXPONENT + CODE_EXPONENT), the factor of the bias as subtracted:
    // the minimum factor 2^EXPONENT, negated where it is added, or the
    // signed bias's factor 2^(EXPONENT + B::exponent())).
    __device__ static __forceinline__ float2 factors(u32 bits) {
        const float factor = FS::decode(bits) * power2<EXPONENT + CODE_EXPONENT>();
        if constexpr (B::signed_bias())
            return make_float2(factor, FS::decode(bits) * power2<EXPONENT + B::exponent()>());
        else if constexpr (B::minimum()) {
            const float minimum = FS::decode(bits >> (8 * FS::BYTES)) * power2<EXPONENT>();
            return make_float2(factor, B::subtracted() ? minimum : -minimum);
        } else
            return make_float2(factor, 0.0f);
    }
    // The word holding superblock sb's factors in the supers plane at
    // `supers`, its factors shifted to bit 0.
    __device__ static __forceinline__ u32 factor_word(const u8 *supers, u64 sb) {
        const u64 at = sb * FACTOR_BYTES;
        if constexpr (FACTOR_BYTES == 4)
            return seismic_ld_nc_u32(supers + at);
        else
            return *reinterpret_cast<const u16 *>(supers + at);
    }
    // Group j (of a superblock's) from its codes `fields` (group j's at bit
    // `WIDTH` j) under `factor`.
    template <int N>
    __device__ static __forceinline__ void form(const u32 (&fields)[N], int j, float2 factor, float &scale, float &bias) {
        const u32 bit = (u32)j * WIDTH;
        if constexpr (B::signed_bias()) {
            const u32 code = bits_of<LOCAL_BITS>(fields, bit);
            const float magnitude = L::value(code & ((1u << B::scale_bits()) - 1u));
            scale = factor.x * magnitude;
            const float term = factor.y * magnitude;
            bias = (code >> B::scale_bits()) & 1u ? term : -term;
            return;
        }
        scale = factor.x * L::value(bits_of<LOCAL_BITS>(fields, bit));
        bias = B::minimum() ? factor.y * L::value(bits_of<LOCAL_BITS>(fields, bit + LOCAL_BITS)) : 0.0f;
    }
};

// Hierarchical coefficients whose codes are carried in grid entries: bit j
// of a group's code at entry bit CARRIED of its entry j (no minimum; a
// signed bias or none, B).
template <class FS, int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, class L, int GROUP, int FACTOR_GROUP, u32 CARRIED_,
          class B>
struct CarriedHier : HierFactors<FS, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, GROUP, FACTOR_GROUP, B> {
    static constexpr u32 CARRIED = CARRIED_;
};
template <class K> struct IsCarried {
    static constexpr bool value = false;
};
template <class FS, int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, class L, int GROUP, int FACTOR_GROUP, u32 CARRIED,
          class B>
struct IsCarried<CarriedHier<FS, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, GROUP, FACTOR_GROUP, CARRIED, B>> {
    static constexpr bool value = true;
};

// Hierarchical coefficients whose codes are in the scales plane: a
// superblock's are `field_bytes()` whole half words, one superblock's after
// another's, held in WORDS words (a superblock's fields of whole words are
// those words; others start at byte `phase` of the aligned word holding
// their first).
// (No minimum or a minimum, B: a scales plane's codes sign no bias.)
template <class FS, int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, class L, int GROUP_, int FACTOR_GROUP, class B>
struct Hier : HierFactors<FS, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, GROUP_, FACTOR_GROUP, B> {
    typedef HierFactors<FS, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, GROUP_, FACTOR_GROUP, B> F;
    using F::FACTOR_BYTES;
    using F::KBLOCKS;
    using F::GROUP;
    using F::GROUPS;
    using F::WIDTH;
    using F::factor_word;
    using F::factors;
    static_assert(FACTOR_GROUP / GROUP * WIDTH % 16 == 0, "a factor group's fields fill whole half words");
    __host__ __device__ static constexpr u64 field_bytes() { return FACTOR_GROUP / GROUP * WIDTH / 8; }
    static constexpr int ROW_FACTOR_BYTES = (int)field_bytes() + FACTOR_BYTES;
    static_assert(FACTOR_BYTES == 2 || field_bytes() % 4 == 0, "a 4-byte super factor starts on a word boundary");
    static constexpr int WORDS = (int)((field_bytes() + 3) / 4);
    static constexpr int SUPER_WORDS = (ROW_FACTOR_BYTES + 3) / 4;
    template <class W> __device__ static __forceinline__ const u8 *sb_base(const W &w, u64 tile, u64 sb) {
        return w.base + tile * 16 * w.stride + w.supers * 16 + sb * 16 * ROW_FACTOR_BYTES;
    }
    // Group `g` of a row's (or superblock's) local codes at `scales` and super
    // factors at `supers` (also called by `rows16.cuh`).
    __device__ static __forceinline__ void at(const u8 *scales, const u8 *supers, u64 g, float &scale, float &bias) {
        const u64 bit = g * WIDTH;
        const u32 shift = (u32)(bit % 8);
        const u8 *field = scales + bit / 8;
        const u32 window = (u32)field[0] | (shift + WIDTH > 8 ? (u32)field[1] << 8 : 0u)
                           | (shift + WIDTH > 16 ? (u32)field[2] << 16 : 0u)
                           | (shift + WIDTH > 24 ? (u32)field[3] << 24 : 0u);
        const u32 codes[1] = {window >> shift};
        F::template form<1>(codes, 0, factors(factor_word(supers, g / (FACTOR_GROUP / GROUP))), scale, bias);
    }
    template <class W>
    __device__ static __forceinline__ void coefficient(const W &w, u64 row, u64 kblock, int group, float &scale,
                                                       float &bias) {
        const u64 sb = kblock / KBLOCKS;
        const u8 *p = sb_base(w, row / 16, sb) + record_factor_place((u32)(row % 16)) * ROW_FACTOR_BYTES;
        at(p, p + field_bytes(), (kblock % KBLOCKS) * GROUPS + (u64)group, scale, bias);
    }
    // A superblock's factors as a Block holds them: a single factor decoded
    // once (in the one register its word takes), two as their word, decoded
    // per k-block (decoded, they would take two).
    struct FactorWord {
        u32 word;
        __device__ __forceinline__ float2 get() const { return factors(word); }
    };
    struct Factor {
        float2 value;
        __device__ __forceinline__ float2 get() const { return value; }
    };
    typedef typename Select<B::minimum(), FactorWord, Factor>::type Held;
    __device__ static __forceinline__ Held hold(u32 word) {
        if constexpr (B::minimum())
            return Held{word};
        else
            return Held{factors(word)};
    }
    // A superblock's codes and factors of rows g and g+8.
    struct Block {
        u32 fields[2][WORDS];
        Held factors[2];
    };
    typedef typename TileFactors<ROW_FACTOR_BYTES>::Raw SuperBlock;
    template <class W>
    __device__ static __forceinline__ SuperBlock block(const W &w, u64 tile, u64 superblock, u32 lane) {
        return TileFactors<ROW_FACTOR_BYTES>::fetch(sb_base(w, tile, superblock), lane);
    }
    template <class W>
    __device__ static __forceinline__ Block unpack_block(const W &, const SuperBlock &raw_sb, u64, u64, u32 lane) {
        u32 raw[2][SUPER_WORDS];
        TileFactors<ROW_FACTOR_BYTES>::unpack(raw_sb, lane, raw);
        Block blk;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < WORDS; ++i)
                blk.fields[r][i] = raw[r][i];
            const u32 fword = raw[r][field_bytes() / 4] >> (8 * (field_bytes() % 4));
            blk.factors[r] = hold(fword);
        }
        return blk;
    }
    template <class W> __device__ static __forceinline__ Block block_rows(const W &w, u64 a, u64 b, u64 superblock) {
        Block blk;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const u64 row = r == 0 ? a : b;
            const u8 *p = sb_base(w, row / 16, superblock) + record_factor_place((u32)(row % 16)) * ROW_FACTOR_BYTES;
            if constexpr (ROW_FACTOR_BYTES % 4 != 0 || field_bytes() % 4 != 0) {
#pragma unroll
                for (int i = 0; i < WORDS; ++i)
                    blk.fields[r][i] = 0u;
#pragma unroll
                for (int h = 0; h < (int)field_bytes() / 2; ++h)
                    blk.fields[r][h / 2] |= (u32)reinterpret_cast<const u16 *>(p)[h] << (16 * (h % 2));
            } else if constexpr (WORDS == 4) {
                const uint4 v = seismic_ld_nc_v4(p);
                blk.fields[r][0] = v.x, blk.fields[r][1] = v.y, blk.fields[r][2] = v.z, blk.fields[r][3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < WORDS; ++i)
                    blk.fields[r][i] = seismic_ld_nc_u32(p + 4 * i);
            }
            blk.factors[r] = hold(factor_word(p + field_bytes(), 0));
        }
        return blk;
    }
    template <class W>
    __device__ static __forceinline__ void coefficients(const W &, const Block &block, int q, Coefficients<GROUPS> &c) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float2 factor = block.factors[r].get();
#pragma unroll
            for (int group = 0; group < GROUPS; ++group)
                F::template form<WORDS>(block.fields[r], q * GROUPS + group, factor, c.scale[r][group], c.bias[r][group]);
        }
    }
    // GEMM staging: the superblock's aligned 4-byte factor words in `TileFactors`.
    template <class W> __device__ static __forceinline__ const u8 *super_word(const W &w, u64 row, u64 superblock, int word) {
        const u32 off = (record_factor_place((u32)(row % 16)) * ROW_FACTOR_BYTES) & ~3u;
        return sb_base(w, row / 16, superblock) + off + 4 * word;
    }
    __host__ __device__ static constexpr int word_kblock(int) { return 0; }
    // Group `group` of k-block `kblock` of a staged record's words: its
    // codes, and the bits of its superblock's factors from bit 0.
    __device__ static __forceinline__ u32 staged_codes(const u32 *words, u32 r, u64 kblock, int group, u32 &factor) {
        const u32 phase = (ROW_FACTOR_BYTES % 4 != 0 && r >= 8u) ? 2u : 0u;
        const u32 fbyte = phase + (u32)field_bytes();
        factor = words[fbyte / 4] >> (8 * (fbyte % 4));
        const u32 bit = 8u * phase + (u32)((kblock % KBLOCKS) * GROUPS + group) * WIDTH;
        const u32 *at = words + bit / 32;
        u32 two[2] = {at[0], 0u};
        if constexpr (32 % WIDTH != 0 || ROW_FACTOR_BYTES % 4 != 0)
            two[1] = bit / 32 + 1 < (u32)SUPER_WORDS ? at[1] : 0u;
        return bits_of<WIDTH>(two, bit % 32);
    }
    template <class W>
    __device__ static __forceinline__ void staged_coefficient(const W &, const u32 *words, u32 r, u64 kblock, int group,
                                                              float &scale, float &bias) {
        u32 factor;
        const u32 codes[1] = {staged_codes(words, r, kblock, group, factor)};
        F::template form<1>(codes, 0, factors(factor), scale, bias);
    }
    // Group `group` of k-block `kblock` of a staged record's words, for its
    // local code multiplied into its codes (`s8_times`) times SIGN (1 or
    // -1): that product's multiplier, and the superblock's factor times
    // SIGN. Local codes without a bias.
    template <int SIGN>
    __device__ static __forceinline__ void staged_local(const u32 *words, u32 r, u64 kblock, int group, float &factor,
                                                        u32 &multiplier) {
        static_assert(!F::BIAS, "a local code multiplies the codes of groups without a bias");
        u32 bits;
        const u32 code = staged_codes(words, r, kblock, group, bits);
        factor = (float)SIGN * factors(bits).x;
        multiplier = (u32)(SIGN * L::integer(code)) & 0xFFu;
    }
};

// The GEMV order of code planes P under coefficient groups of GROUP values
// (`P::Order<GROUP>`, such as grid entries' entry order), where P has one.
template <class P, int GROUP, class = void> struct OrderOf {
    typedef None type;
};
template <class P, int GROUP> struct OrderOf<P, GROUP, decltype((void)sizeof(typename P::template Order<GROUP>))> {
    typedef typename P::template Order<GROUP> type;
};

// Carried coefficients of grid code planes in the high plane (below).
template <class K, class P> struct CarriedPlanes;

// The GEMM's staged coefficient of k-block `kblock`, group `group`: from
// a record's words alone, or (`CarriedPlanes`) with row r's staged codes of
// the k-block.
template <class K> struct StagedCoefficient {
    template <class W>
    __device__ static __forceinline__ void of(const W &w, const u32 *words, const u8 *, u32 r, u64 kblock, int group,
                                              float &scale, float &bias) {
        K::staged_coefficient(w, words, r, kblock, group, scale, bias);
    }
};
template <class K, class P> struct StagedCoefficient<CarriedPlanes<K, P>> {
    template <class W>
    __device__ static __forceinline__ void of(const W &, const u32 *words, const u8 *codes, u32 r, u64 kblock,
                                              int group, float &scale, float &bias) {
        CarriedPlanes<K, P>::staged_coefficient(words, codes, r, kblock, group, scale, bias);
    }
};

template <class K, class = void> struct DirectOperandScaleOf {
    static constexpr bool value = false;
};
template <class K> struct DirectOperandScaleOf<K, decltype(void(K::DIRECT_OPERAND_SCALE))> {
    static constexpr bool value = K::DIRECT_OPERAND_SCALE;
};

// A packed decoder of code planes P, interpretation C and coefficients K (see
// the interface above); SCALED selects the scaled GEMM (projection.cuh
// `gemm_tile_half`), OPERANDS that products take NVFP4 operand rows (the
// registry's operand recipe, `_OPERANDS_NVFP4`: an element of any form of
// E2M1 codes in 16-value groups under UE4M3 scales).
// Biased coefficients take the fragment-order GEMV, whose operand sums fold
// their biases: P's GEMV order (`OrderOf`) is for unbiased ones.
template <class P, class C, class K, bool SCALED, int OPERAND_RECIPE_ = 0, int LOCAL = 0>
struct Packed : Rows, Select<K::BIAS, None, typename OrderOf<P, K::GROUP>::type>::type {
    typedef P planes;
    static_assert(C::template READS<P::BITS>, "the interpretation reads codes of the planes' width (Linear: below "
                                              "8 bits, Twos: 8, Table: 4, E4M3: 8)");
    // The codes a coefficient covers within a k-block: its group, or the
    // k-block where the group spans k-blocks.
    static constexpr int GROUP = 64 / K::GROUPS;
    static constexpr int GROUPS = K::GROUPS;
    static constexpr bool BIAS = K::BIAS;
    static constexpr bool DENSE = false;
    static constexpr bool SCALED_GEMM = SCALED;
    static constexpr int OPERAND_RECIPE = OPERAND_RECIPE_;
    static constexpr bool NVFP4_OPERANDS = (OPERAND_RECIPE_ == 1 || OPERAND_RECIPE_ == 2);
    static constexpr bool MXFP8_OPERANDS = (OPERAND_RECIPE_ == 3);
    static constexpr bool DIRECT_OPERAND_SCALE = !SCALED && P::BITS == 4 && DirectOperandScaleOf<K>::value;
    template <class O, int SHIFT = 0>
    __device__ static __forceinline__ u32 staged_scale_pair(const u32 *words, u64 kblock, int half) {
        return K::template staged_scale_pair<O, SHIFT>(words, kblock, half);
    }
    typedef typename P::Raw Raw;
    typedef typename P::Super Super;
    typedef typename K::Block Block;
    typedef typename K::SuperBlock SuperBlock;
    typedef typename GemmCarryOf<P>::type GemmCarry;

    __device__ __forceinline__ Raw fetch(u64 tile, u64 kblock, u32 lane) const { return P::fetch(*this, tile, kblock, lane); }
    __device__ __forceinline__ Super fetch_superblock(u64 tile, u64 superblock, u64 kblocks, u32 lane) const {
        return P::fetch_superblock(*this, tile, superblock, kblocks, lane);
    }
    __device__ __forceinline__ Super fetch_superblock_permuted(u64 tile, u64 superblock, u64 kblocks, u32 lane) const {
        return fetch_superblock(tile, superblock, kblocks, lane);
    }
    __device__ __forceinline__ Raw raw(const Super &super, int q, u32 lane) const { return P::raw(super, q, lane); }
    __device__ __forceinline__ Raw raw(const Super &super, const Block &blk, int q, u32 lane) const {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::raw(super, blk, q, lane);
        else
            return P::raw(super, q, lane);
    }
    __device__ __forceinline__ Raw raw_permuted(const Super &super, const Block &blk, int q, u32 lane) const {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::raw_permuted(super, blk, q, lane);
        else
            return raw(super, blk, q, lane);
    }
    // The INT8 GEMV's superblock (`projection::S8Superblock`): under grid
    // planes of multi-byte entries each lane's own entries
    // (`GridPlanes::LaneSuper`), else whole.
    typedef typename LaneSuperOf<P, Super>::type S8Super;
    __device__ __forceinline__ S8Super fetch_s8_superblock(u64 tile, u64 superblock, u64 kblocks, u32 lane) const {
        if constexpr (!Same<S8Super, Super>::value)
            return P::fetch_lane_superblock(*this, tile, superblock, lane);
        else
            return fetch_superblock(tile, superblock, kblocks, lane);
    }
    __device__ __forceinline__ auto s8_raw(const S8Super &super, int q, u32 lane) const {
        if constexpr (!Same<S8Super, Super>::value)
            return super.raw[q];
        else
            return raw(super, q, lane);
    }
    __device__ __forceinline__ auto s8_raw(const S8Super &super, const Block &blk, int q, u32 lane) const {
        if constexpr (!Same<S8Super, Super>::value)
            return super.raw[q];
        else if constexpr (IsTrellisPlanes<P>::value)
            return P::s8_raw(super, blk, q, lane);
        else
            return raw(super, q, lane);
    }
    template <class O, class Src = GlobalPoints>
    __device__ __forceinline__ void decode(const Raw &raw, int step, u32 (&a)[4]) const {
        C::template decode<O, P, Src>(raw, step, a);
    }
    // The int8 MMA's registers of k-block half h: in entry order (ENTRIES,
    // which only grid planes take: `GridPlanes::s8_half`), or the s8 words
    // of steps 2h and 2h + 1 (the slot order of `S8Pair`), which every
    // planes take. The GEMV reads grid planes in entry order (S8_ENTRIES),
    // and the int8 GEMM in the order its rows were staged in, which follows
    // S8_GEMM_ENTRIES. From a whole k-block (`Raw`), or in entry order the
    // lane's own entries (`S8Super`).
    static constexpr bool S8_ENTRIES = IsGridPlanes<P>::value || IsTrellisPlanes<P>::value;
    static constexpr bool S8_GEMM_ENTRIES = s8_gemm_entries<P, GROUP>();
    template <class T, class = void> struct TrellisKPayloadOf {
        struct type {};
    };
    template <class T> struct TrellisKPayloadOf<T, decltype(void(sizeof(typename T::KPayload)))> {
        typedef typename T::KPayload type;
    };
    template <class T, class = void> struct TrellisKCarryOf {
        struct type {};
    };
    template <class T> struct TrellisKCarryOf<T, decltype(void(sizeof(typename T::KCarry)))> {
        typedef typename T::KCarry type;
    };
    typedef typename TrellisKPayloadOf<P>::type KPayload;
    typedef typename TrellisKCarryOf<P>::type KCarry;
    __device__ __forceinline__ KPayload fetch_kblock(u64 tile, u64 kblock, u32 lane) const {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::fetch_kblock(*this, tile, kblock, lane);
        else
            return KPayload{};
    }
    __device__ __forceinline__ Raw raw_from_kpayload(const KPayload &cur, const KCarry &prev, const Block &blk,
                                                     int q, u32 lane) const {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::raw_from_kpayload(cur, prev, blk, q, lane);
        else
            return Raw{};
    }
    __device__ __forceinline__ Raw raw_from_kpayload_permuted(const KPayload &cur, const KCarry &prev, const Block &blk,
                                                              int q, u32 lane) const {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::raw_from_kpayload_permuted(cur, prev, blk, q, lane);
        else
            return Raw{};
    }
    __device__ static __forceinline__ KCarry kcarry_from_kpayload(const KPayload &cur) {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::kcarry_from_kpayload(cur);
        else
            return KCarry{};
    }
    static constexpr bool GEMV_PERMUTED = IsTrellisPlanes<P>::value;
    static constexpr bool TRELLIS_SHARED = IsTrellisPlanes<P>::value;
    static constexpr bool HAS_RESIDUAL = TrellisResBits<P>::value != 0;
    template <class O, class Src = GlobalPoints>
    __device__ __forceinline__ void decode_permuted(const Raw &raw, int step, u32 (&a)[4]) const {
        if constexpr (IsTrellisPlanes<P>::value)
            P::template decode_operands_permuted<O, Src>(raw, step, a);
        else
            decode<O, Src>(raw, step, a);
    }
    template <class O, class Src = GlobalPoints>
    __device__ __forceinline__ void decode_residual(const Raw &raw, int step, u32 (&a)[4]) const {
        if constexpr (HAS_RESIDUAL)
            P::template decode_residual<O, Src>(raw, step, a);
    }
    template <class O, class Src = GlobalPoints>
    __device__ __forceinline__ void decode_residual_permuted(const Raw &raw, int step, u32 (&a)[4]) const {
        if constexpr (HAS_RESIDUAL)
            P::template decode_residual_permuted<O, Src>(raw, step, a);
    }
    template <class Src = GlobalPoints, class R>
    __device__ __forceinline__ void s8_residual_half(const R &raw, int h, u32 (&a)[4]) const {
        if constexpr (HAS_RESIDUAL)
            P::template s8_residual_half<Src>(raw, h, a);
    }
    template <class Src = GlobalPoints, bool ENTRIES = S8_ENTRIES, class R>
    __device__ __forceinline__ void s8_half(const R &raw, int h, u32 (&a)[4]) const {
        static_assert(!ENTRIES || S8_ENTRIES, "only grid planes' int8 codes take entry order");
        if constexpr (ENTRIES) {
            static_assert(Same<C, Twos>::value, "grid planes' codes are their s8 bytes");
            P::template s8_half<Src>(raw, h, a);
        } else {
            static_assert(Same<R, Raw>::value, "slot order reads whole k-blocks");
            const S8Pair first = C::template s8<P, Src>(raw, 2 * h), second = C::template s8<P, Src>(raw, 2 * h + 1);
            a[0] = first.row_g, a[1] = first.row_g8, a[2] = second.row_g, a[3] = second.row_g8;
        }
    }
    __device__ __forceinline__ void coefficient(u64 row, u64 kblock, int group, float &scale, float &bias) const {
        K::coefficient(*this, row, kblock, group, scale, bias);
    }
    __device__ __forceinline__ SuperBlock block(u64 tile, u64 superblock, u32 lane) const {
        return K::block(*this, tile, superblock, lane);
    }
    __device__ __forceinline__ Block unpack_block(const SuperBlock &sb, u64 tile, u64 superblock, u32 lane) const {
        return K::unpack_block(*this, sb, tile, superblock, lane);
    }
    __device__ __forceinline__ Raw fetch_rows(u64 a, u64 b, u64 kblock, u32 t) const {
        if constexpr (NVFP4_OPERANDS) {
            const Raw x = fetch(a / 16, kblock, row_lane(a, t));
            const Raw y = fetch(b / 16, kblock, row_lane(b, t));
            const u32 ua = row_half(a), ub = row_half(b);
            Raw raw;
            raw.low.x = ua ? x.low.y : x.low.x;
            raw.low.y = ub ? y.low.y : y.low.x;
            raw.low.z = ua ? x.low.w : x.low.z;
            raw.low.w = ub ? y.low.w : y.low.z;
            return raw;
        } else {
            return P::fetch_rows(*this, a, b, kblock, t);
        }
    }
    __device__ __forceinline__ Raw fetch_rows_permuted(u64 a, u64 b, u64 kblock, u32 t) const {
        if constexpr (IsTrellisPlanes<P>::value)
            return P::fetch_rows_permuted(*this, a, b, kblock, t);
        else
            return fetch_rows(a, b, kblock, t);
    }
    __device__ __forceinline__ Block block_rows(u64 a, u64 b, u64 superblock) const {
        return K::block_rows(*this, a, b, superblock);
    }
    static constexpr int SUPER_WORDS = K::SUPER_WORDS;
    __device__ __forceinline__ const u8 *super_word(u64 row, u64 superblock, int word) const {
        return K::super_word(*this, row, superblock, word);
    }
    __device__ static __forceinline__ int word_kblock(int word) { return K::word_kblock(word); }
    __device__ __forceinline__ void staged_coefficient(const u32 *words, const u8 *codes, u32 r, u64 kblock,
                                                       int group, float &scale, float &bias) const {
        StagedCoefficient<K>::of(*this, words, codes, r, kblock, group, scale, bias);
    }
    __device__ __forceinline__ void coefficients(const Block &block, int q, Coefficients<GROUPS> &c) const {
        K::coefficients(*this, block, q, c);
    }
    // The sign (1 or -1) with which the int8 GEMM multiplies a group's
    // local code into its codes (`_FORM_INT8_LOCAL`), 0 where it does not,
    // and a staged group's multiplier and factor (`Hier::staged_local`).
    __host__ __device__ static constexpr int int8_local() { return LOCAL; }
    // Its producer reads local codes of the scales plane only, as its
    // declaration states (`producers::INT8_LOCAL`, `producers.decl`).
    static_assert(LOCAL == 0 ||
                      producers::INT8_LOCAL(0u, 0u, 0u, IsCarried<K>::value ? producers::CARRIED : producers::PLANE),
                  "the int8 GEMM's local scale codes are read where a producer is declared");
    __device__ static __forceinline__ void staged_local(const u32 *words, u32 r, u64 kblock, int group, float &factor,
                                                        u32 &multiplier) {
        K::template staged_local<LOCAL>(words, r, kblock, group, factor, multiplier);
    }
    __device__ __forceinline__ u32 code(const Raw &raw, int step, u32 slot) const { return P::code(raw, step, slot); }
    __device__ static __forceinline__ float apply(u32 code, float scale, float bias) {
        if constexpr (HAS_RESIDUAL) {
            const float hi = (float)(int)(signed char)(code & 0xFFu);
            const float lo = (float)(int)(signed char)((code >> 8) & 0xFFu);
            return seismic_fma_rn(bias, lo, scale * hi);
        } else {
            return coded_value<C, BIAS>(code, scale, bias);
        }
    }
    static constexpr int CHUNKS = P::CHUNKS;
    static constexpr int CHUNK_BYTES = P::CHUNK_BYTES;
    __device__ __forceinline__ const u8 *chunk_source(u64 tile, u64 kblock, u32 chunk) const {
        return P::chunk_source(*this, tile, kblock, chunk);
    }
    __device__ static __forceinline__ u32 fp4_step_word(const u8 *staged, u32 lane, int step) {
        const u32 g = lane / 4, t = lane % 4;
        const u32 half = (u32)(step / 2), sub = (u32)(step % 2);
        const u32 lo_g = staged[(4 * g + 2 * sub + 0) * 16 + (2 * half + 0) * 4 + t];
        const u32 lo_g8 = staged[(4 * g + 2 * sub + 0) * 16 + (2 * half + 1) * 4 + t];
        const u32 hi_g = staged[(4 * g + 2 * sub + 1) * 16 + (2 * half + 0) * 4 + t];
        const u32 hi_g8 = staged[(4 * g + 2 * sub + 1) * 16 + (2 * half + 1) * 4 + t];
        return (lo_g & 0xFu) | ((lo_g8 & 0xFu) << 4) | ((hi_g & 0xFu) << 8) | ((hi_g8 & 0xFu) << 12) |
               ((lo_g >> 4) << 16) | ((lo_g8 >> 4) << 20) | ((hi_g >> 4) << 24) | ((hi_g8 >> 4) << 28);
    }
    template <bool ENTRIES = true>
    __device__ __forceinline__ Raw from_shared_trellis(const u8 *staged, const u8 *records, int record_stride,
                                                       u32 row0, u64 tile, u64 kblock, bool use_prev_carry,
                                                       GemmCarry &prev_carry, u32 lane, int half = -1) const {
        return P::template from_shared_trellis<ENTRIES>(*this, staged, records, record_stride, row0, tile, kblock,
                                                        use_prev_carry, prev_carry, lane, half);
    }
    __device__ __forceinline__ Raw from_shared(const u8 *staged, u32 lane) const {
        if constexpr (NVFP4_OPERANDS) {
            // Non-SM120 W4A16 prefill fallback: unpack native m16n8k64 SMEM
            // chunks into m16n8k16 A-fragment slot order.
            u32 words[4];
#pragma unroll
            for (int s = 0; s < 4; ++s)
                words[s] = fp4_step_word(staged, lane, s);
            Raw raw;
            raw.low = make_uint4(words[0], words[1], words[2], words[3]);
            return raw;
        } else {
            return P::from_shared(staged, lane);
        }
    }
    __device__ static __forceinline__ uint2 fp4_half_words(const u8 *staged, u32 lane, int half) {
        static_assert(NVFP4_OPERANDS && P::BITS == 4 && P::CHUNK_BYTES == 16,
                      "FP4 half words read native m16n8k64 SMEM chunks");
        return make_uint2(fp4_step_word(staged, lane, 2 * half), fp4_step_word(staged, lane, 2 * half + 1));
    }
    template <class O>
    __device__ static __forceinline__ void decode_fp4_word(u32 word, u32 (&a)[4]) {
        static_assert(NVFP4_OPERANDS && P::BITS == 4, "FP4 word decode is for NVFP4 weights");
        C::template decode_word<O>(word, a);
    }
    // Decode one 16-col step (`half` in 0..1, `local` in 0..1) of a native
    // m16n8k64 NVFP4 lane chunk for m16n8k16 GEMV: pairs nibbles (i, i+4)
    // of row g (`wg`) and row g+8 (`wg8`) directly into 16-bit operands
    // without warp shuffles.
    template <class O>
    __device__ __forceinline__ void decode_fp4_gemv(const Raw &raw, int half, int local, u32 (&a)[4]) const {
        static_assert(NVFP4_OPERANDS && P::BITS == 4, "FP4 GEMV decode is for NVFP4 W4A4 weights");
        constexpr int P_SHIFT = O::MANTISSA - 1;
        constexpr u32 MAGNITUDE = (7u << P_SHIFT) * 0x00010001u;
        const u32 wg = half == 0 ? raw.low.x : raw.low.z;
        const u32 wg8 = half == 0 ? raw.low.y : raw.low.w;
        auto pair = [&](u32 word, int i) -> u32 {
            const u32 magnitude =
                (P_SHIFT >= 4 * i ? word << (P_SHIFT - 4 * i) : word >> (4 * i - P_SHIFT)) & MAGNITUDE;
            const u32 sign = (word << (12 - 4 * i)) & 0x80008000u;
            return O::scale(magnitude | sign, O::BIAS_POWER * 0x00010001u);
        };
        const int i0 = 2 * local;
        a[0] = pair(wg, i0);
        a[1] = pair(wg8, i0);
        a[2] = pair(wg, i0 + 1);
        a[3] = pair(wg8, i0 + 1);
    }
    // The decoder with its tiles renumbered from `tile`: the start of tile
    // `tile` becomes its start of tile 0, so a code chunk or coefficient word
    // of tile 0 of the result, at any row within it, is that of tile `tile`.
    __device__ __forceinline__ Packed at_tile(u64 tile) const {
        Packed at = *this;
        at.base = tile_base(tile);
        return at;
    }
    // FP4 tensor operations over NVFP4 weights: the B fragments `b[h]` of a
    // staged k-block's 8-row halves h of a tile (`PackedRowLayout::fp4_mma`:
    // lane = 4g + t holds `[b[0][0], b[1][0], b[0][1], b[1][1]]` contiguously
    // in its 16-byte chunk) and their UE4M3 scale words `sb[h]` (column g's
    // four, the k-block's word of the row's staged record): `chunk` the tile's
    // staged chunks (`from_shared`'s), `records` the staged records, RECORD
    // bytes a row, of its rows from row0.
    template <int RECORD>
    __device__ static __forceinline__ void fp4_fragments(const u8 *chunk, const u8 *records, u32 row0, u64 kblock,
                                                         u32 lane, u32 (&b)[2][2], u32 (&sb)[2]) {
        static_assert(NVFP4_OPERANDS && P::BITS == 4 && P::CHUNK_BYTES == 16 && SUPER_WORDS == 4,
                      "FP4 fragments are NVFP4 weights' 4-bit codes under a UE4M3 scale word a k-block");
        const u32 g = lane / 4;
        // Native SM120 m16n8k64 B-fragment order (`PackedRowLayout::fp4_mma`):
        // one bank-conflict-free 128-bit load per lane, zero warp shuffles,
        // zero __byte_perm, zero SWAR repacking.
        const uint4 v = *reinterpret_cast<const uint4 *>(chunk + lane * 16);
        b[0][0] = v.x;
        b[1][0] = v.y;
        b[0][1] = v.z;
        b[1][1] = v.w;
#pragma unroll
        for (int h = 0; h < 2; ++h)
            sb[h] = *reinterpret_cast<const u32 *>(records + (row0 + h * 8 + g) * RECORD + (kblock % 4) * 4);
    }
    // MXFP8 tensor operations over MXFP8 weights: the B fragments of one
    // 32-value half `half` (0: k 0..31, 1: k 32..63) of a staged k-block for
    // both 8-row halves `h_row` (0: rows g, 1: rows g + 8) in slot order
    // (`slot_s8`, zero warp shuffles), and each 8-row half's two UE8M0 scale
    // bytes packed in the low 16 bits of `sb[h_row]` (byte 0 = half 0, byte 1
    // = half 1).
    template <int RECORD>
    __device__ __forceinline__ void mxfp8_scales(const u8 *records, u32 row0, u64 kblock, u32 lane,
                                                 u32 (&sb)[2]) const {
        static_assert(MXFP8_OPERANDS && P::BITS == 8 && P::CHUNK_BYTES == 16 && SUPER_WORDS == 2,
                      "MXFP8 scales are UE8M0 pairs per k-block");
        const u32 g = lane / 4;
        const u32 rb = K::sb_row_bytes(this->supers_bytes, kblock / 4);
        const u64 q_off = (kblock % 4) * 2;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const u32 phase = (record_factor_place((u32)(h * 8 + g)) * rb) & 3u;
            sb[h] = (u32)*reinterpret_cast<const u16 *>(records + (row0 + h * 8 + g) * RECORD + phase + q_off);
        }
    }
    __device__ static __forceinline__ void mxfp8_half_fragments(const u8 *chunk, int half, u32 lane, u32 (&b)[2][2]) {
        static_assert(MXFP8_OPERANDS && P::BITS == 8 && P::CHUNK_BYTES == 16 && SUPER_WORDS == 2,
                      "MXFP8 fragments are MXFP8 weights' 8-bit E4M3 codes");
        const uint4 v = *reinterpret_cast<const uint4 *>(chunk + lane * 32 + half * 16);
        const S8Pair s0 = slot_s8(v.x, v.y);
        const S8Pair s1 = slot_s8(v.z, v.w);
        b[0][0] = s0.row_g;
        b[0][1] = s1.row_g;
        b[1][0] = s0.row_g8;
        b[1][1] = s1.row_g8;
    }
};

// The sign with which the int8 GEMM multiplies weights W's local codes into
// their codes (`Packed::int8_local`), 0 for weights without one.
template <class W> __host__ __device__ constexpr auto int8_local_of(int) -> decltype(W::int8_local()) {
    return W::int8_local();
}
template <class W> __host__ __device__ constexpr int int8_local_of(long) { return 0; }

} // namespace detail

template <class W> __host__ __device__ constexpr int int8_local() { return detail::int8_local_of<W>(0); }

// Whether products over weights W take NVFP4 operand rows.
template <class W, class = void> struct nvfp4_operands {
    static constexpr bool value = false;
};
template <class W> struct nvfp4_operands<W, decltype(void(W::NVFP4_OPERANDS))> {
    static constexpr bool value = W::NVFP4_OPERANDS;
};

// Whether products over weights W take MXFP8 operand rows.
template <class W, class = void> struct mxfp8_operands {
    static constexpr bool value = false;
};
template <class W> struct mxfp8_operands<W, decltype(void(W::MXFP8_OPERANDS))> {
    static constexpr bool value = W::MXFP8_OPERANDS;
};

namespace detail {

// ---------------------------------------------------------------------------
// Vector-coded weights (the registry's grid codes: iq2xs, iq3xxs, iq2xxs). An
// entry of the grids plane codes eight values: grid indices name their
// magnitudes (<seismic/tables.cuh>), and seven sign bits, completed by an
// eighth of even parity, their signs. Entries cannot be split across fragment lanes, so a
// tile's grids plane (iq2xs, iq3xxs; iq2xxs's `mma16` storage is records,
// below) is [k-block][row][k-block bytes] (registry
// `PackedRowLayout::code_bit`): lane (g, t) reads the k-block bytes of rows
// g and g + 8 whole (the four lanes of a row share each load) and forms its
// slots of step s from lanes 2t, 2t + 1 of entries 2s (k 2t, 2t + 1) and
// 2s + 1 (k 2t + 8, 2t + 9). From the slots on every path is two's
// complement 8-bit codes': the codes are s8 (magnitudes up to 62), exact
// 16-bit operands and s8 fragments. Their coefficients are hierarchical
// (`Hier`). Rows hold whole 256-value groups.

// The eight lane sign bits of an entry's seven: the eighth makes the count
// of set bits even.
__device__ __forceinline__ u32 grid_signs(u32 signs) { return signs | ((__popc(signs) & 1u) << 7); }

// Four sign bits as four 0x00 / 0xff bytes (bit i to byte i).
__device__ __forceinline__ u32 sign_bytes(u32 bits) { return prmt(bits * 0x10204080u, 0u, 0xba98u); }

// A grids plane's entries `Entries<BYTES>`: a row's k-block holds eight
// BYTES-byte entries, WORDS words; entry e at bit 8 BYTES e
// (`GridCodes::entry`). `read` is one entry at an address. One-byte entries
// are the primary template (its members exist where it is read).
template <int BYTES_> struct Entries {
    static_assert(BYTES_ == 1, "grid entries are of one byte here, of two or three in their specializations");
    static constexpr int BYTES = 1;
    static constexpr int WORDS = 2;
    __device__ static __forceinline__ u32 read(const u8 *at) { return *at; }
    __device__ static __forceinline__ void load(const u8 *global, u32 (&w)[WORDS]) {
        const uint2 v = seismic_ld_nc_na_v2(global);
        w[0] = v.x, w[1] = v.y;
    }
    __device__ static __forceinline__ void load_shared(const u8 *shared, u32 (&w)[WORDS]) {
        const uint2 v = *reinterpret_cast<const uint2 *>(shared);
        w[0] = v.x, w[1] = v.y;
    }
};
template <> struct Entries<2> {
    static constexpr int BYTES = 2;
    static constexpr int WORDS = 4;
    __device__ static __forceinline__ u32 read(const u8 *at) { return *reinterpret_cast<const u16 *>(at); }
    // Each entry from its own word (words t / 2 and 2 + t / 2).
    __device__ static __forceinline__ void load_lane(const u8 *global, u32 t, u32 (&e)[2]) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
            e[h] = (seismic_ld_nc_u32(global + 4 * (2 * h + t / 2)) >> (16 * (t % 2))) & 0xFFFFu;
    }
    __device__ static __forceinline__ void load(const u8 *global, u32 (&w)[WORDS]) {
        const uint4 v = seismic_ld_nc_na_v4(global);
        w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
    }
    __device__ static __forceinline__ void load_shared(const u8 *shared, u32 (&w)[WORDS]) {
        const uint4 v = *reinterpret_cast<const uint4 *>(shared);
        w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
    }
};
template <> struct Entries<3> {
    static constexpr int BYTES = 3;
    static constexpr int WORDS = 6;
    __device__ static __forceinline__ u32 read(const u8 *at) {
        return (u32)at[0] | ((u32)at[1] << 8) | ((u32)at[2] << 16);
    }
    // Each entry's three bytes from the word holding its first and the word
    // holding its last (the same word where it does not straddle, so no
    // word past the k-block's is read).
    __device__ static __forceinline__ void load_lane(const u8 *global, u32 t, u32 (&e)[2]) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const u32 first = 3 * (4 * h + t);
            const u32 low = seismic_ld_nc_u32(global + 4 * (first / 4));
            const u32 high = seismic_ld_nc_u32(global + 4 * ((first + 2) / 4));
            e[h] = __funnelshift_r(low, high, 8 * (first % 4)) & 0xFFFFFFu;
        }
    }
    __device__ static __forceinline__ void load(const u8 *global, u32 (&w)[WORDS]) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint2 v = seismic_ld_nc_na_v2(global + 8 * i);
            w[2 * i] = v.x, w[2 * i + 1] = v.y;
        }
    }
    __device__ static __forceinline__ void load_shared(const u8 *shared, u32 (&w)[WORDS]) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint2 v = reinterpret_cast<const uint2 *>(shared)[i];
            w[2 * i] = v.x, w[2 * i + 1] = v.y;
        }
    }
};

// An entry's grid points (`grids::table<GRID>`, LANES values a point, its
// first INDEX_BITS-bit index lowest), read from Src (`GlobalPoints`,
// `BlockPoints`).
template <u32 GRID, int INDEX_BITS, int LANES> struct Points;
template <u32 GRID_, int INDEX_BITS> struct Points<GRID_, INDEX_BITS, 8> {
    static constexpr int LANES = 8;
    static constexpr u32 GRID = GRID_;
    static constexpr u32 MASK = (1u << INDEX_BITS) - 1u;
    // Lanes 2t, 2t + 1's magnitudes (bytes 0, 1).
    template <class Src> __device__ static __forceinline__ u32 lanes(u32 entry, u32 t) {
        return Src::template word<GRID>(2 * (entry & MASK) + t / 2) >> (16 * (t % 2));
    }
    // Lanes 4h .. 4h + 3's magnitudes (bytes 0..3).
    template <class Src> __device__ static __forceinline__ u32 half(u32 entry, int h) {
        return Src::template word<GRID>(2 * (entry & MASK) + (u32)h);
    }
    template <class Src> __device__ static __forceinline__ uint2 point(u32 entry) {
        return Src::template pair<GRID>(entry & MASK);
    }
};
template <u32 GRID_, int INDEX_BITS> struct Points<GRID_, INDEX_BITS, 4> {
    static constexpr int LANES = 4;
    static constexpr int BITS = INDEX_BITS;
    static constexpr u32 GRID = GRID_;
    static constexpr u32 MASK = (1u << INDEX_BITS) - 1u;
    template <class Src> __device__ static __forceinline__ u32 lanes(u32 entry, u32 t) {
        return Src::template word<GRID>((entry >> (INDEX_BITS * (t / 2))) & MASK) >> (16 * (t % 2));
    }
    template <class Src> __device__ static __forceinline__ u32 half(u32 entry, int h) {
        return Src::template word<GRID>((entry >> (INDEX_BITS * h)) & MASK);
    }
    template <class Src> __device__ static __forceinline__ uint2 point(u32 entry) {
        return make_uint2(Src::template word<GRID>(entry & MASK),
                          Src::template word<GRID>((entry >> INDEX_BITS) & MASK));
    }
};

// The lane signs of an entry under grid signs SIGNS (`GridSigns`) of BITS
// sign bits (`_CODES_GRID_SIGN_BITS`), the entry's bits from its first sign
// bit on: seven completed by an eighth of even parity, eight explicit, or
// none (the points are signed).
template <u32 SIGNS, u32 BITS> struct SignsOf;
template <u32 BITS> struct SignsOf<SEISMIC_GRID_SIGNS_PARITY_PLUS7, BITS> {
    __device__ static __forceinline__ u32 of(u32 bits) { return grid_signs(bits & ((1u << BITS) - 1u)); }
};
template <u32 BITS> struct SignsOf<SEISMIC_GRID_SIGNS_EXPLICIT8, BITS> {
    __device__ static __forceinline__ u32 of(u32 bits) { return bits & ((1u << BITS) - 1u); }
};
template <u32 BITS> struct SignsOf<SEISMIC_GRID_SIGNS_NONE, BITS> {
    __device__ static __forceinline__ u32 of(u32) { return 0u; }
};

// A grid code of entries E and points Pts under signs SIGNS from entry bit
// SIGN_BIT, an entry's bits past its whole bytes HIGH (in a grid high
// plane: `GridPlanes`) and with DELTA >= 0 a delta bit (entry bit
// DELTA_BIT), its value 2^DELTA v + 1, or - 1 where the bit is set
// (`GridCodes::values`); the bits are the registry's (`_CODES_GRID_SIGN_BIT`,
// `_CODES_GRID_DELTA_BIT`). A row's k-block words are its entries' whole
// bytes (E's words), then with HIGH their high bits, the eight entries' HIGH
// bits each in one word (entry e at bit HIGH e).
template <class E, class Pts, u32 SIGNS, int HIGH, int DELTA, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT>
struct GridCodes {
    typedef E entries;
    typedef Pts points;
    typedef SignsOf<SIGNS, SIGN_BITS> S;
    static constexpr int WORDS = E::WORDS + (HIGH != 0 ? 1 : 0); // words of a row's k-block entries
    __host__ __device__ static constexpr int high_bits() { return HIGH; }
    // Whether an entry's values are its points' magnitudes under its signs
    // alone (unsigned points and no delta).
    __host__ __device__ static constexpr bool magnitudes() { return SIGNS != SEISMIC_GRID_SIGNS_NONE && DELTA < 0; }
    __host__ __device__ static constexpr int delta_bit() { return (int)DELTA_BIT; }
    // A row's k-block words: its entries' bytes at `global` (or `shared`)
    // and, with HIGH, their high bits `high` (unread without).
    __device__ static __forceinline__ void load(const u8 *global, u32 high, u32 (&w)[WORDS]) {
        if constexpr (HIGH == 0) {
            E::load(global, w);
        } else {
            u32 low[E::WORDS];
            E::load(global, low);
#pragma unroll
            for (int i = 0; i < E::WORDS; ++i)
                w[i] = low[i];
            w[E::WORDS] = high;
        }
    }
    __device__ static __forceinline__ void load_shared(const u8 *shared, u32 high, u32 (&w)[WORDS]) {
        if constexpr (HIGH == 0) {
            E::load_shared(shared, w);
        } else {
            u32 low[E::WORDS];
            E::load_shared(shared, low);
#pragma unroll
            for (int i = 0; i < E::WORDS; ++i)
                w[i] = low[i];
            w[E::WORDS] = high;
        }
    }
    __device__ static __forceinline__ u32 signs(u32 entry) { return S::of(entry >> SIGN_BIT); }
    // Lane t's entries t and 4 + t of a row's k-block, read alone: their
    // whole bytes at `global` (`E::load_lane`) and, with HIGH, their high
    // bits from `high` (unread without).
    __device__ static __forceinline__ void load_lane(const u8 *global, u32 high, u32 t, u32 (&e)[2]) {
        E::load_lane(global, t, e);
        if constexpr (HIGH != 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
                e[h] |= ((high >> (HIGH * (4 * h + t))) & ((1u << HIGH) - 1u)) << (8 * E::BYTES);
        }
    }
    // Entry e of a row's k-block words.
    __device__ static __forceinline__ u32 entry(const u32 (&w)[WORDS], int e) {
        if constexpr (HIGH == 0)
            return bits_of<8 * E::BYTES>(w, 8 * E::BYTES * (u32)e);
        else
            return bits_of<8 * E::BYTES>(w, 8 * E::BYTES * (u32)e) |
                   (((w[E::WORDS] >> (HIGH * (u32)e)) & ((1u << HIGH) - 1u)) << (8 * E::BYTES));
    }
    // Lanes 2t, 2t + 1 of entry e: their magnitudes (bytes 0, 1) and sign
    // bits (bits 0, 1).
    template <class Src> __device__ static __forceinline__ u32 lanes(const u32 (&w)[WORDS], int e, u32 t, u32 &signs_) {
        const u32 entry = GridCodes::entry(w, e);
        signs_ = signs(entry) >> (2 * t);
        return Pts::template lanes<Src>(entry, t);
    }
    // Entry e whole: its eight magnitudes (lanes 0..3 in x) and eight signs.
    template <class Src> __device__ static __forceinline__ uint2 point(const u32 (&w)[WORDS], int e, u32 &signs_) {
        const u32 entry = GridCodes::entry(w, e);
        signs_ = signs(entry);
        return Pts::template point<Src>(entry);
    }
    // The values (s8 bytes) of `bytes`, lanes of an entry whose sign bits
    // are `signs` (bit i lane byte i) and delta bit `delta`: signed, then
    // 2^DELTA v + 1 or - 1 (no byte carries: v's low DELTA bits are clear).
    __device__ static __forceinline__ u32 values(u32 bytes, u32 signs_, u32 delta) {
        u32 v = bytes;
        if constexpr (SIGNS != SEISMIC_GRID_SIGNS_NONE) {
            const u32 negate = sign_bytes(signs_ & 15u);
            v = __vsub4(v ^ negate, negate);
        }
        if constexpr (DELTA >= 0) {
            constexpr u32 KEEP = ((0xFFu << DELTA) & 0xFFu) * 0x01010101u;
            v = __vadd4((v << DELTA) & KEEP, delta ? 0xFFFFFFFFu : 0x01010101u);
        }
        return v;
    }
    // The values of lanes 2t, 2t + 1 of entry e (bytes 0, 1).
    template <class Src> __device__ static __forceinline__ u32 lane_values(const u32 (&w)[WORDS], int e, u32 t) {
        const u32 entry = GridCodes::entry(w, e);
        const u32 delta = DELTA >= 0 ? (entry >> delta_bit()) & 1u : 0u;
        return values(Pts::template lanes<Src>(entry, t) & 0xFFFFu, (signs(entry) >> (2 * t)) & 3u, delta) & 0xFFFFu;
    }
    // The values of lanes 4h .. 4h + 3 of `entry` (bytes 0..3).
    template <class Src> __device__ static __forceinline__ u32 entry_values(u32 entry, int h) {
        const u32 bytes = Pts::template half<Src>(entry, h);
        const u32 delta = DELTA >= 0 ? (entry >> delta_bit()) & 1u : 0u;
        return values(bytes, signs(entry) >> (4 * h), delta);
    }
    // The values of all eight lanes of `entry` from one point: lanes 0..3
    // (`low`) and 4..7 (`high`), s8 bytes.
    template <class Src> __device__ static __forceinline__ void entry_s8(u32 entry, u32 &low, u32 &high) {
        const uint2 point = Pts::template point<Src>(entry);
        const u32 delta = DELTA >= 0 ? (entry >> delta_bit()) & 1u : 0u;
        const u32 sign = signs(entry);
        low = values(point.x, sign, delta);
        high = values(point.y, sign >> 4, delta);
    }
};

// The grid code of a packed element's grid axes: entries of LOW / 8 bytes
// and HIGH bits more, points of INDEX_BITS-bit indices, LANES values each,
// signs SIGNS of SIGN_BITS bits from bit SIGN_BIT and, with DELTA, a delta
// of exponent DELTA_EXPONENT at bit DELTA_BIT.
template <u32 LOW, u32 HIGH, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS, u32 DELTA, u32 DELTA_EXPONENT,
          u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT>
struct GridCodesOf {
    typedef GridCodes<Entries<(int)LOW / 8>, Points<GRID, (int)INDEX_BITS, (int)LANES>, SIGNS, (int)HIGH,
                      DELTA != 0 ? (int)DELTA_EXPONENT : -1, SIGN_BIT, SIGN_BITS, DELTA_BIT>
        type;
};

// The staged chunk bytes of grid planes whose entries have `high` high
// bits (`GridPlanes::CHUNK_BYTES`; 0, 2 or 4, so a row's k-block holds 0, 8
// or 16 high bytes): 16, or 8 where those are not whole 16 B.
__host__ __device__ constexpr int grid_chunk_bytes(int high) {
    return 4 * high % 16 == 0 ? 16 : 8;
}

// Grid code planes (`Packed<GridPlanes<G>, Twos, K>`): the grids plane of
// grid codes G is the low code plane, and a step's slots are two's
// complement 8-bit codes (`Twos`), so they read as 8-bit codes. Entries with
// bits past their whole bytes (`G::high_bits()`, HIGH) hold those in the
// high plane, placed as the grids plane is (`PackedRowLayout::code_bit`): a
// tile's [k-block][row][the row's eight entries' HIGH bytes].
template <class G> struct GridPlanes {
    typedef G codes;
    static constexpr int BITS = 8;
    // Bytes of a row's k-block of entries.
    static constexpr int KBLOCK_BYTES = 4 * G::entries::WORDS;
    // Bytes of a row's k-block of high bits.
    __host__ __device__ static constexpr int high_bytes() { return G::high_bits(); }
    // A lane's entries of one k-block: rows g and g + 8, and its t.
    struct Raw {
        u32 g[G::WORDS];
        u32 g8[G::WORDS];
        u32 t;
    };
    // The high bits of row r's k-block `kblock`, at bit 0 (none: 0).
    static_assert(G::high_bits() == 0 || G::high_bits() == 2 || G::high_bits() == 4,
                  "high bits of two or four bytes a row's k-block");
    template <class W> __device__ static __forceinline__ u32 high_word(const W &w, u64 tile, u64 kblock, u32 r) {
        if constexpr (high_bytes() == 0) {
            return 0u;
        } else {
            const u8 *at = w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * high_bytes());
            if constexpr (high_bytes() == 4)
                return seismic_ld_nc_u32(at);
            else
                return *reinterpret_cast<const u16 *>(at);
        }
    }
    // Staged: row r's k-block high bits, past the tile's entries.
    __device__ static __forceinline__ u32 staged_high_word(const u8 *staged, u32 r) {
        if constexpr (high_bytes() == 0) {
            return 0u;
        } else {
            const u8 *at = staged + 16 * KBLOCK_BYTES + r * high_bytes();
            if constexpr (high_bytes() == 4)
                return *reinterpret_cast<const u32 *>(at);
            else
                return *reinterpret_cast<const u16 *>(at);
        }
    }
    // A carried code of CODE_BITS bits from a k-block's high bits `high`:
    // its bit j at entry bit CARRIED of entry e0 + j.
    template <u32 CARRIED, u32 CODE_BITS> __device__ static __forceinline__ u32 carried(u32 high, int e0) {
        constexpr u32 AT = CARRIED - 8 * G::entries::BYTES;
        static_assert(CARRIED >= 8 * G::entries::BYTES && AT < (u32)G::high_bits(), "codes carried in high bits");
        u32 code = 0u;
#pragma unroll
        for (u32 j = 0; j < CODE_BITS; ++j)
            code |= ((high >> (G::high_bits() * ((u32)e0 + j) + AT)) & 1u) << j;
        return code;
    }
    // Row `row`'s k-block entries (row row % 16 of its tile's grids plane).
    template <class W>
    __device__ static __forceinline__ void load_row(const W &w, u64 row, u64 kblock, u32 (&entries)[G::WORDS]) {
        const u64 tile = row / 16;
        const u32 r = (u32)(row % 16);
        G::load(w.low.chunk(w.base, w.stride, tile, (kblock * 16 + r) * KBLOCK_BYTES), high_word(w, tile, kblock, r),
                entries);
    }
    // Rows a and b as the lane's rows g and g + 8: each row's own entries.
    template <class W> __device__ static __forceinline__ Raw fetch_rows(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
        Raw raw;
        load_row(w, a, kblock, raw.g);
        load_row(w, b, kblock, raw.g8);
        raw.t = t;
        return raw;
    }
    template <class W> __device__ static __forceinline__ Raw fetch(const W &w, u64 tile, u64 kblock, u32 lane) {
        return fetch_rows(w, tile * 16 + lane / 4, tile * 16 + lane / 4 + 8, kblock, lane % 4);
    }
    // Rows hold whole 256-value groups, so a superblock's four k-blocks exist.
    struct Super {
        Raw raw[4];
    };
    template <class W>
    __device__ static __forceinline__ Super fetch_superblock(const W &w, u64 tile, u64 superblock, u64, u32 lane) {
        Super super{};
#pragma unroll
        for (int q = 0; q < 4; ++q)
            super.raw[q] = fetch(w, tile, 4 * superblock + q, lane);
        return super;
    }
    __device__ static __forceinline__ Raw raw(const Super &super, int q, u32) { return super.raw[q]; }
    // Slots 0..3 (low) and 4..7 (high) of step `step`, as q8's: the codes at
    // k 2t of (row g, entry 2s), (row g + 8, entry 2s), (row g, entry 2s + 1)
    // and (row g + 8, entry 2s + 1), and at k 2t + 1. A byte negates where
    // its sign bit is set (mask 0xff: (m ^ mask) - mask). Points are read
    // from Src (`GlobalPoints`, `BlockPoints`).
    template <class Src = GlobalPoints>
    __device__ static __forceinline__ void slots(const Raw &raw, int step, u32 &low, u32 &high) {
        if constexpr (!G::magnitudes()) {
            // Signed points or a delta: each entry's lane values whole.
            const u32 x = G::template lane_values<Src>(raw.g, 2 * step, raw.t) |
                          (G::template lane_values<Src>(raw.g8, 2 * step, raw.t) << 16);
            const u32 y = G::template lane_values<Src>(raw.g, 2 * step + 1, raw.t) |
                          (G::template lane_values<Src>(raw.g8, 2 * step + 1, raw.t) << 16);
            low = prmt(x, y, 0x6420u);
            high = prmt(x, y, 0x7531u);
            return;
        }
        u32 s0, s1, s2, s3;
        const u32 m0 = G::template lanes<Src>(raw.g, 2 * step, raw.t, s0);
        const u32 m1 = G::template lanes<Src>(raw.g8, 2 * step, raw.t, s1);
        const u32 m2 = G::template lanes<Src>(raw.g, 2 * step + 1, raw.t, s2);
        const u32 m3 = G::template lanes<Src>(raw.g8, 2 * step + 1, raw.t, s3);
        const u32 x = (m0 & 0xFFFFu) | (m1 << 16), y = (m2 & 0xFFFFu) | (m3 << 16);
        const u32 mx = sign_bytes((s0 & 3u) | ((s1 & 3u) << 2)), my = sign_bytes((s2 & 3u) | ((s3 & 3u) << 2));
        const u32 sx = __vsub4(x ^ mx, mx), sy = __vsub4(y ^ my, my);
        low = prmt(sx, sy, 0x6420u);
        high = prmt(sx, sy, 0x7531u);
    }
    // The int8 MMA's registers of k-block half h in entry order
    // (`Packed::S8_ENTRIES`, `s8_real_offset`): lane t takes entry 4h + t
    // of rows g and g + 8, its values 0..3 at virtual k 4t .. 4t + 3 and 4..7
    // at 16 + 4t .., so each entry is read, looked up and signed once, by one
    // lane. a = {row g low, row g + 8 low, row g high, row g + 8 high}. From
    // a whole k-block (`Raw`, the GEMM's) or the lane's own entries
    // (`LaneRaw`, the GEMV's).
    template <class Src = GlobalPoints>
    __device__ static __forceinline__ void s8_half(const Raw &raw, int h, u32 (&a)[4]) {
        const int e = 4 * h + (int)raw.t;
        s8_entries<Src>(G::entry(raw.g, e), G::entry(raw.g8, e), a);
    }
    // The entries of one k-block the int8 path multiplies on lane t: t and
    // 4 + t (halves 0 and 1) of rows g and g + 8, read alone, so a lane
    // holds a quarter of its rows' codes in flight (`LaneSuper`). Only
    // entries of two or more bytes (LANE_FETCH): a lane's two one-byte
    // entries span its row's whole eight bytes, so it would hold no less.
    static constexpr bool LANE_FETCH = G::entries::BYTES > 1;
    struct LaneRaw {
        u32 g[2];
        u32 g8[2];
    };
    struct LaneSuper {
        LaneRaw raw[4];
    };
    template <class W>
    __device__ static __forceinline__ LaneRaw fetch_lane(const W &w, u64 tile, u64 kblock, u32 lane) {
        const u32 r = lane / 4, t = lane % 4;
        const u8 *g = w.low.chunk(w.base, w.stride, tile, (kblock * 16 + r) * KBLOCK_BYTES);
        const u8 *g8 = w.low.chunk(w.base, w.stride, tile, (kblock * 16 + r + 8) * KBLOCK_BYTES);
        const u32 high_g = high_word(w, tile, kblock, r), high_g8 = high_word(w, tile, kblock, r + 8);
        LaneRaw raw;
        G::load_lane(g, high_g, t, raw.g);
        G::load_lane(g8, high_g8, t, raw.g8);
        return raw;
    }
    template <class W>
    __device__ static __forceinline__ LaneSuper fetch_lane_superblock(const W &w, u64 tile, u64 superblock,
                                                                      u32 lane) {
        LaneSuper super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            super.raw[q] = fetch_lane(w, tile, 4 * superblock + q, lane);
        return super;
    }
    template <class Src = GlobalPoints>
    __device__ static __forceinline__ void s8_half(const LaneRaw &raw, int h, u32 (&a)[4]) {
        s8_entries<Src>(raw.g[h], raw.g8[h], a);
    }
    template <class Src>
    __device__ static __forceinline__ void s8_entries(u32 g, u32 g8, u32 (&a)[4]) {
        G::template entry_s8<Src>(g, a[0], a[2]);
        G::template entry_s8<Src>(g8, a[1], a[3]);
    }
    __device__ static __forceinline__ u32 code(const Raw &raw, int step, u32 slot) {
        u32 low, high;
        slots(raw, step, low, high);
        return slot_code(low, high, slot);
    }
    // A tile's k-block is its 16 rows' k-block bytes, row by row, then
    // their high bits, row by row, in chunks of `CHUNK_BYTES`: 16, or
    // fewer where a row's high bits of a 256-value group (4 HIGH bytes, a
    // multiple of which its high plane is) are not whole 16 B.
    static constexpr int CHUNK_BYTES = grid_chunk_bytes(G::high_bits());
    static constexpr int CHUNKS = (16 * KBLOCK_BYTES + 16 * G::high_bits()) / CHUNK_BYTES;
    template <class W> __device__ static __forceinline__ const u8 *chunk_source(const W &w, u64 tile, u64 kblock, u32 chunk) {
        if constexpr (G::high_bits() != 0) {
            constexpr u32 LOW_CHUNKS = 16 * KBLOCK_BYTES / CHUNK_BYTES;
            if (chunk >= LOW_CHUNKS)
                return w.high.chunk(w.base, w.stride, tile,
                                    kblock * 16 * high_bytes() + (chunk - LOW_CHUNKS) * CHUNK_BYTES);
            return w.low.chunk(w.base, w.stride, tile, kblock * 16 * KBLOCK_BYTES + chunk * CHUNK_BYTES);
        }
        return w.low.chunk(w.base, w.stride, tile, kblock * 16 * KBLOCK_BYTES + chunk * 16);
    }
    __device__ static __forceinline__ Raw from_shared(const u8 *staged, u32 lane) {
        Raw raw;
        G::load_shared(staged + (lane / 4) * KBLOCK_BYTES, staged_high_word(staged, lane / 4), raw.g);
        G::load_shared(staged + (lane / 4 + 8) * KBLOCK_BYTES, staged_high_word(staged, lane / 4 + 8), raw.g8);
        raw.t = lane % 4;
        return raw;
    }
    // GEMV in entry order (`projection::gemv_entries_group`) for coefficient
    // groups of GROUP values: the k of a step is permuted within its group
    // so that lane t's four A values of a row are half of one entry, and an
    // entry is looked up once per row. Step j of group G: lane t holds values
    // 4 h .. 4 h + 3 of entry `gemv_entry`, h = `gemv_half`; the activations
    // read the same places.
    template <int GROUP> struct Order {
        static constexpr bool GEMV_ENTRIES = true;
        static constexpr int GROUP_ENTRIES = GROUP / 8; // entries of a group
        static constexpr int GROUP_STEPS = GROUP / 16;  // MMA steps of a group
        __device__ static __forceinline__ int gemv_entry(int group, u32 t) {
            return GROUP_ENTRIES * group + (int)t / (4 / GROUP_ENTRIES);
        }
        __device__ static __forceinline__ int gemv_half(int step, u32 t) {
            return GROUP_STEPS == 2 ? step : (int)(t % 2);
        }
        // A quad's cooperative raw k-block chunks for rows g and g + 8, loaded
        // with L1 bypass (`_na`) so streaming weights do not evict activations:
        // - BYTES == 1 (8B low): lanes 0..1 load low[0..1] in `u32 v[2]`.
        // - BYTES == 2 (16B low): lanes 0..3 load low[0..3] in `u32 v[2]`.
        // - BYTES == 3 (24B low): lanes 0..2 load 8B chunks in `uint2 v[2]`.
        // When high bits are present, lanes 0..1 load rows g and g+8's high
        // words into `u32 high` (single non-divergent plane load).
        // Shuffling happens at decode (`entry_of`) so double-buffered loads
        // overlap compute without load-to-shuffle stalls.
        template <int BYTES, bool HAS_HIGH, class = void> struct QuadEntriesOf {
            u32 v[2];
        };
        template <int BYTES, class Dummy> struct QuadEntriesOf<BYTES, true, Dummy> {
            u32 v[2];
            u32 high;
        };
        template <class Dummy> struct QuadEntriesOf<3, false, Dummy> {
            uint2 v[2];
        };
        template <class Dummy> struct QuadEntriesOf<3, true, Dummy> {
            uint2 v[2];
            u32 high;
        };
        typedef QuadEntriesOf<G::entries::BYTES, G::high_bits() != 0> EntryRaw;
        // The k-block's entries lane `lane` reads in entry order.
        template <class W>
        __device__ static __forceinline__ EntryRaw fetch_entries(const W &w, u64 tile, u64 kblock, u32 lane) {
            return fetch_entries_rows(w, tile * 16 + lane / 4, tile * 16 + lane / 4 + 8, kblock, lane % 4);
        }
        // The same with rows a and b as the lane's rows g and g + 8.
        template <class W>
        __device__ static __forceinline__ EntryRaw fetch_entries_rows(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
            constexpr int BYTES = G::entries::BYTES;
            static_assert(BYTES == 1 || BYTES == 2 || BYTES == 3, "grid entries are 1, 2, or 3 bytes");
            EntryRaw raw;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const u64 tile = (r == 0 ? a : b) / 16;
                const u32 row = (u32)((r == 0 ? a : b) % 16);
                const u8 *entries = w.low.chunk(w.base, w.stride, tile, (kblock * 16 + row) * KBLOCK_BYTES);
                if constexpr (BYTES == 1) {
                    raw.v[r] = t < 2 ? seismic_ld_nc_na_u32(entries + 4 * t) : 0u;
                } else if constexpr (BYTES == 2) {
                    raw.v[r] = seismic_ld_nc_na_u32(entries + 4 * t);
                } else {
                    raw.v[r] = t < 3 ? seismic_ld_nc_na_v2(entries + 8 * t) : make_uint2(0u, 0u);
                }
            }
            if constexpr (G::high_bits() != 0) {
                if (t < 2) {
                    const u64 row_idx = t == 0 ? a : b;
                    const u64 tile = row_idx / 16;
                    const u32 row = (u32)(row_idx % 16);
                    if constexpr (high_bytes() == 4)
                        raw.high = seismic_ld_nc_na_u32(
                            w.high.chunk(w.base, w.stride, tile, (kblock * 16 + row) * high_bytes()));
                    else
                        raw.high = high_word(w, tile, kblock, row);
                } else {
                    raw.high = 0u;
                }
            }
            return raw;
        }
        // Pre-broadcast k-block entries across the quad once per k-block when
        // multiple groups reuse the same words (e.g. IQ1_M: 6 shuffles instead
        // of 16 per k-block); pass through unchanged otherwise.
        struct PreparedCompact {
            u32 v[2][2];
            u32 high[2];
        };
        static constexpr bool COMPACT_PREPARE = (G::entries::BYTES == 1 && G::high_bits() != 0);
        typedef typename Select<COMPACT_PREPARE, PreparedCompact, EntryRaw>::type PreparedEntries;
        __device__ static __forceinline__ PreparedEntries prepare_entries(const EntryRaw &raw) {
            if constexpr (COMPACT_PREPARE) {
                const u32 quad = (threadIdx.x % 32) & ~3u;
                PreparedCompact p;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    p.v[r][0] = seismic_shfl_idx_u32(raw.v[r], quad);
                    p.v[r][1] = seismic_shfl_idx_u32(raw.v[r], quad + 1u);
                    p.high[r] = seismic_shfl_idx_u32(raw.high, quad + (u32)r);
                }
                return p;
            } else {
                return raw;
            }
        }
        // Entry of coefficient group `group` for row g (`row` 0) or g + 8 (1)
        // of lane t's k-block entries (quad-collective).
        __device__ static __forceinline__ u32 entry_of(const PreparedEntries &raw, int row, int group, u32 t) {
            constexpr int BYTES = G::entries::BYTES;
            const u32 e = (u32)gemv_entry(group, t);
            if constexpr (COMPACT_PREPARE) {
                const u32 low_word = raw.v[row][e / 4];
                u32 entry = (low_word >> (8 * (e % 4))) & 0xFFu;
                entry |= ((raw.high[row] >> (G::high_bits() * e)) & ((1u << G::high_bits()) - 1u)) << 8;
                return entry;
            } else {
                const u32 quad = (threadIdx.x % 32) & ~3u;
                u32 entry;
                if constexpr (BYTES == 1) {
                    const u32 low_word = seismic_shfl_idx_u32(raw.v[row], quad + e / 4);
                    entry = (low_word >> (8 * (e % 4))) & 0xFFu;
                } else if constexpr (BYTES == 2) {
                    const u32 word = seismic_shfl_idx_u32(raw.v[row], quad + e / 2);
                    entry = (word >> (16 * (e % 2))) & 0xFFFFu;
                } else {
                    const u32 first = 3u * e, last = first + 2u;
                    const u32 w0 = first / 4, w1 = last / 4;
                    // Since BYTES == 3, w1 - w0 is 0 or 1, so {w0, w1} contains at
                    // most one even word (in v.x) and at most one odd word (in v.y).
                    const u32 even_w = (w0 & 1u) ? w1 : w0;
                    const u32 odd_w = (w0 & 1u) ? w0 : w1;
                    const uint2 v = raw.v[row];
                    const u32 even_val = seismic_shfl_idx_u32(v.x, quad + even_w / 2);
                    const u32 odd_val = seismic_shfl_idx_u32(v.y, quad + odd_w / 2);
                    const u32 lo = (w0 & 1u) ? odd_val : even_val;
                    const u32 hi = (w0 & 1u) ? even_val : odd_val;
                    entry = __funnelshift_r(lo, hi, 8 * (first % 4)) & 0xFFFFFFu;
                }
                if constexpr (G::high_bits() != 0) {
                    const u32 hw = seismic_shfl_idx_u32(raw.high, quad + (u32)row);
                    entry |= ((hw >> (G::high_bits() * e)) & ((1u << G::high_bits()) - 1u)) << (8 * BYTES);
                }
                return entry;
            }
        }
        // The A pairs of values (4 h, 4 h + 1) and (4 h + 2, 4 h + 3) of
        // coefficient group `group`'s entry of row g (`row` 0) or g + 8 (1)
        // of lane t's k-block entries, signed, as O operands.
        template <class O, class Src = GlobalPoints>
        __device__ static __forceinline__ void entry_pairs(const PreparedEntries &raw, int row, int group, u32 t, int h,
                                                           u32 &low, u32 &high) {
            entry_pairs_of<O, Src>(entry_of(raw, row, group, t), h, low, high);
        }
        // The same of entry `entry`.
        template <class O, class Src = GlobalPoints>
        __device__ static __forceinline__ void entry_pairs_of(u32 entry, int h, u32 &low, u32 &high) {
            if constexpr (!G::magnitudes()) {
                if constexpr (G::points::GRID == SEISMIC_GRID_IQ1S && G::delta_bit() == 11 &&
                              (Same<O, OpBF16>::value || Same<O, OpF16>::value)) {
                    // IQ1_M: points are trits in {-1, 0, +1}, so 8*g +/- 1 takes
                    // only 3 values per delta bit; select BF16/F16 bytes directly
                    // via PRMT without s8-to-float FMAs.
                    const u32 bytes = G::points::template half<Src>(entry, h);
                    const u32 c = __vadd4(bytes, 0x01010101u);
                    const u32 p01 = (c & 0x0303u) * 0x11u + 0x4040u;
                    const u32 p23 = (c >> 16) * 0x11u + 0x4040u;
                    const bool d = ((entry >> G::delta_bit()) & 1u) != 0u;
                    if constexpr (Same<O, OpBF16>::value) {
                        const u32 lo_tbl = d ? 0x00E08010u : 0x001080E0u;
                        const u32 hi_tbl = d ? 0x0040BFC1u : 0x00413FC0u;
                        low = prmt(lo_tbl, hi_tbl, p01);
                        high = prmt(lo_tbl, hi_tbl, p23);
                    } else {
                        const u32 lo_tbl = d ? 0x00000080u : 0x00800000u;
                        const u32 hi_tbl = d ? 0x0047BCC8u : 0x00483CC7u;
                        low = prmt(lo_tbl, hi_tbl, p01);
                        high = prmt(lo_tbl, hi_tbl, p23);
                    }
                    return;
                }
                // Signed points or a delta: the half's values as s8 bytes.
                const u32 v = G::template entry_values<Src>(entry, h);
                low = O::bytes(v, v >> 8, 0);
                high = O::bytes(v, v >> 8, 2);
                return;
            }
            const u32 signs = G::signs(entry);
            // sign bit j of the half to bit 8 j + 7, then to the pairs' bits 15 and 31
            const u32 negate = (((signs >> (4 * h)) & 15u) * 0x10204080u) & 0x80808080u;
            if constexpr (Src::HAS_OP_PAIR && G::points::LANES == 4 && PointsTable<G::points::GRID>::SIZE <= 512) {
                const uint2 m = Src::template op_pair<G::points::GRID>((entry >> (G::points::BITS * h)) & G::points::MASK);
                low = m.x ^ prmt(negate, 0u, 0x1404u);
                high = m.y ^ prmt(negate, 0u, 0x3424u);
            } else {
                const u32 bytes = G::points::template half<Src>(entry, h);
                low = O::template codes<0>(prmt(bytes, 0u, 0x4140u)) ^ prmt(negate, 0u, 0x1404u);
                high = O::template codes<0>(prmt(bytes, 0u, 0x4342u)) ^ prmt(negate, 0u, 0x3424u);
            }
        }
        // All four A pairs of coefficient group `group`'s entry of row g (`row`
        // 0) or g + 8 (1): pairs[0..1] for half 0 (values 0..3), pairs[2..3]
        // for half 1 (values 4..7), from a single point lookup and sign decode.
        template <class O, class Src = GlobalPoints>
        __device__ static __forceinline__ void entry_all_pairs(const PreparedEntries &raw, int row, int group, u32 t,
                                                               u32 (&pairs)[4]) {
            entry_all_pairs_of<O, Src>(entry_of(raw, row, group, t), pairs);
        }
        template <class O, class Src = GlobalPoints>
        __device__ static __forceinline__ void entry_all_pairs_of(u32 entry, u32 (&pairs)[4]) {
            if constexpr (!G::magnitudes()) {
                u32 v0, v1;
                G::template entry_s8<Src>(entry, v0, v1);
                pairs[0] = O::bytes(v0, v0 >> 8, 0);
                pairs[1] = O::bytes(v0, v0 >> 8, 2);
                pairs[2] = O::bytes(v1, v1 >> 8, 0);
                pairs[3] = O::bytes(v1, v1 >> 8, 2);
                return;
            }
            const u32 signs = G::signs(entry);
            if constexpr (Src::HAS_OP_PAIR && G::points::LANES == 4 && PointsTable<G::points::GRID>::SIZE <= 512) {
                const uint2 m0 = Src::template op_pair<G::points::GRID>(entry & G::points::MASK);
                const uint2 m1 = Src::template op_pair<G::points::GRID>((entry >> G::points::BITS) & G::points::MASK);
                const u32 neg0 = ((signs & 15u) * 0x10204080u) & 0x80808080u;
                const u32 neg1 = ((signs >> 4) * 0x10204080u) & 0x80808080u;
                pairs[0] = m0.x ^ prmt(neg0, 0u, 0x1404u);
                pairs[1] = m0.y ^ prmt(neg0, 0u, 0x3424u);
                pairs[2] = m1.x ^ prmt(neg1, 0u, 0x1404u);
                pairs[3] = m1.y ^ prmt(neg1, 0u, 0x3424u);
            } else {
                const uint2 magnitudes = G::points::template point<Src>(entry);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const u32 bytes = h ? magnitudes.y : magnitudes.x;
                    const u32 negate = (((signs >> (4 * h)) & 15u) * 0x10204080u) & 0x80808080u;
                    pairs[2 * h] = O::template codes<0>(prmt(bytes, 0u, 0x4140u)) ^ prmt(negate, 0u, 0x1404u);
                    pairs[2 * h + 1] = O::template codes<0>(prmt(bytes, 0u, 0x4342u)) ^ prmt(negate, 0u, 0x3424u);
                }
            }
        }
    };
};

template <int N> struct TrellisResWords {
    u32 res[N];
};
template <> struct TrellisResWords<0> {};

template <int Q> struct TrellisBank1RowData {
    u32 w1[2][Q];
    u32 carry1[Q];
};
template <> struct TrellisBank1RowData<0> {};

template <int Q> struct TrellisBank1KRow {
    u32 w1[2][Q];
};
template <> struct TrellisBank1KRow<0> {};

template <int Q> struct TrellisBank1Super {
    u32 wg1[2][Q];
    u32 wg8_1[2][Q];
};
template <> struct TrellisBank1Super<0> {};

template <int W> struct TrellisCarry1Words {
    u32 words1[W];
};
template <> struct TrellisCarry1Words<0> {};

template <bool HAS_RES> struct TrellisSuperResPtr {
    const u8 *res_sb;
};
template <> struct TrellisSuperResPtr<false> {};

// Elastic Matryoshka SignSwap trellis code planes (`Packed<TrellisPlanes<P, GRID>,
// Twos, TrellisDirect<UE4M3Scale, P, HIGH>>`): supports single-bank `EQ1..EQ4`
// (`RES_BITS == 0`), legacy odd residual (`RES_BITS == 2 | 4`), and Dual-Bank
// `EQ5..EQ8` (`RES_BITS == 5..8`, `BANK1_PLANES = RES_BITS - 4`).
template <int PLANES, u32 GRID_, int RES_BITS_, int FACTOR_RES_BITS_> struct TrellisPlanes {
    static_assert(PLANES >= 1 && PLANES <= 4, "Elastic trellis has 1 to 4 planes");
    static_assert(RES_BITS_ == 0 || RES_BITS_ == 2 || RES_BITS_ == 4 || (RES_BITS_ >= 5 && RES_BITS_ <= 8),
                  "Elastic trellis refinement must be 0, legacy 2/4, or dual-bank 5..8");
    static_assert(FACTOR_RES_BITS_ == 0 || FACTOR_RES_BITS_ == 2 || FACTOR_RES_BITS_ == 4 ||
                      (FACTOR_RES_BITS_ >= 5 && FACTOR_RES_BITS_ <= 8),
                  "Elastic factor refinement must be 0, legacy 2/4, or dual-bank 5..8");
    struct codes {
        struct points {
            static constexpr u32 GRID = GRID_;
            static constexpr int LANES = 4;
        };
        __host__ __device__ static constexpr bool magnitudes() { return false; }
    };
    static constexpr int NUM_PLANES = PLANES;
    static constexpr int BITS = 8;
    static constexpr int RES_BITS = RES_BITS_;
    static constexpr bool IS_DUAL_BANK = (RES_BITS_ > 4);
    static constexpr int BANK1_PLANES = IS_DUAL_BANK ? (RES_BITS_ - 4) : 0;
    static constexpr int FACTOR_BANK1_PLANES = (FACTOR_RES_BITS_ > 4) ? (FACTOR_RES_BITS_ - 4) : 0;
    static constexpr int INIT0_BYTES = (10 * PLANES + 7) / 8;
    static constexpr int INIT1_BYTES = BANK1_PLANES > 0 ? ((10 * BANK1_PLANES + 7) / 8) : 0;
    static constexpr int FACTOR_INIT1_BYTES = FACTOR_BANK1_PLANES > 0 ? ((10 * FACTOR_BANK1_PLANES + 7) / 8) : 0;
    static constexpr int INIT_BYTES = INIT0_BYTES;
    static constexpr int ROW_BYTES = INIT0_BYTES + FACTOR_INIT1_BYTES + 1 + (FACTOR_RES_BITS_ != 0 ? 1 : 0);
    static constexpr int OFFSET = 8 * ((1 << PLANES) - 1);
    static constexpr int OFFSET_LO = IS_DUAL_BANK ? (8 * ((1 << BANK1_PLANES) - 1)) : 0;
    static constexpr int KBLOCK_BYTES = 8 * PLANES;
    static constexpr int RES_KBLOCK_BYTES = IS_DUAL_BANK ? (8 * BANK1_PLANES) : (8 * RES_BITS_);
    static constexpr int RES_LANE_WORDS = IS_DUAL_BANK ? 0 : (RES_BITS_ == 2 ? 1 : (RES_BITS_ == 4 ? 2 : 0));
    static constexpr int LOW_CHUNKS = (16 * KBLOCK_BYTES) / 16;
    static constexpr int CHUNKS = (16 * (KBLOCK_BYTES + RES_KBLOCK_BYTES)) / 16;
    static constexpr int CHUNK_BYTES = 16;

    struct RowData : TrellisResWords<RES_LANE_WORDS>, TrellisBank1RowData<BANK1_PLANES> {
        u32 w[2][PLANES];
        u32 carry0[PLANES];
    };
    struct Raw {
        RowData g;
        RowData g8;
        u32 t;
    };
    static constexpr int INIT_SUPER_WORDS = PLANES == 1 ? 1 : (PLANES <= 3 ? 2 : 3);
    static constexpr int INIT1_SUPER_WORDS =
        BANK1_PLANES == 0 ? 0 : (BANK1_PLANES == 1 ? 1 : (BANK1_PLANES <= 3 ? 2 : 3));
    struct GemmCarry : TrellisCarry1Words<INIT1_SUPER_WORDS> {
        u32 words[INIT_SUPER_WORDS];
    };
    struct KRow : TrellisResWords<RES_LANE_WORDS>, TrellisBank1KRow<BANK1_PLANES> {
        u32 w[2][PLANES];
    };
    struct KPayload {
        KRow g;
        KRow g8;
    };
    typedef GemmCarry KCarry;
    struct Super : TrellisSuperResPtr<RES_BITS_ != 0 && !IS_DUAL_BANK>, TrellisBank1Super<BANK1_PLANES> {
        u32 wg[2][PLANES];
        u32 wg8[2][PLANES];
    };

    __device__ static __forceinline__ u32 pack_byte_t(u32 w0, u32 w1, u32 w2, u32 w3, u32 t) {
        const u32 sel = 0x0040u + 0x0011u * t;
        return prmt(prmt(w0, w1, sel), prmt(w2, w3, sel), 0x5410u);
    }

    __device__ static __forceinline__ u32 pack_nib_t(u32 w0, u32 w1, u32 w2, u32 w3, u32 t) {
        const u32 sh0 = 4u * t;
        auto byte_of = [sh0](u32 w) -> u32 {
            const u32 s = w >> sh0;
            return (s & 0xFu) | ((s >> 12) & 0xF0u);
        };
        return byte_of(w0) | (byte_of(w1) << 8) | (byte_of(w2) << 16) | (byte_of(w3) << 24);
    }

    // 4x4 byte-transpose each 16-byte half of a 32-byte 4-bit residual k-block
    // across a 4-lane quad in 3 warp shuffles + 4 prmts so lane `t` gets
    // `res0 = [B(0+t), B(4+t), B(8+t), B(12+t)]`, `res1 = [B(16+t), ..., B(28+t)]`.
    __device__ static __forceinline__ void res4_transpose_warp(u32 vx, u32 vy, u32 t, u32 &res0, u32 &res1) {
        const u32 p0 = prmt(vx, vy, 0x5140u);
        const u32 p1 = prmt(vx, vy, 0x7362u);
        const u32 q0 = __shfl_xor_sync(0xffffffffu, p0, 1);
        const u32 q1 = __shfl_xor_sync(0xffffffffu, p1, 1);
        const u32 odd = t & 1u;
        const u32 sel = odd ? 0x7632u : 0x5410u;
        const u32 u0 = prmt(odd ? q0 : p0, odd ? p0 : q0, sel);
        const u32 u1 = prmt(odd ? q1 : p1, odd ? p1 : q1, sel);
        const u32 hi = t & 2u;
        const u32 got = __shfl_xor_sync(0xffffffffu, hi ? u0 : u1, 2);
        res0 = hi ? got : u0;
        res1 = hi ? u1 : got;
    }

    __device__ static __forceinline__ void load_res4_slot_warp(const u8 *row_base, u32 t, u32 &res0, u32 &res1) {
        const uint2 v = seismic_ld_nc_na_v2(row_base + 8u * t);
        res4_transpose_warp(v.x, v.y, t, res0, res1);
    }

    // Non-speculatable read-only global loads for guarded Trellis boundary
    // reads (`load_init_bits`, `load_carry0`): `volatile` prevents NVVM/PTXAS
    // from treating inline asm loads as `readnone` and hoisting them past
    // `(kblock & 3) == 0` or `rem + INIT_BYTES <= 4` guards without changing
    // `seismic_ld_nc_*` for any non-Trellis kernel.
    __device__ static __forceinline__ u32 ld_nc_guarded_u32(const void *global) {
        u32 value;
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(value) : "l"(global));
        return value;
    }
    __device__ static __forceinline__ uint2 ld_nc_guarded_v2(const void *global) {
        uint2 value;
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(global));
        return value;
    }
    __device__ static __forceinline__ uint4 ld_nc_guarded_v4(const void *global) {
        uint4 value;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                     : "l"(global));
        return value;
    }

    template <int P, class W>
    __device__ static __forceinline__ u64 load_init_bits_at(const W &w, u64 tile, u64 sb, u32 r, u32 field_off) {
        constexpr int BYTES = (10 * P + 7) / 8;
        const u8 *sb_ptr = w.base + tile * 16 * w.stride + w.supers * 16 + sb * 16 * ROW_BYTES;
        const u32 off = record_factor_place(r) * (u32)ROW_BYTES + field_off;
        if constexpr (P == 2 && ROW_BYTES == 4) {
            return (u64)ld_nc_guarded_u32(sb_ptr + off);
        } else {
            const u32 aligned = off & ~3u;
            const u32 rem = off & 3u;
            const u32 w0 = ld_nc_guarded_u32(sb_ptr + aligned);
            if constexpr (BYTES <= 4) {
                if (rem + (u32)BYTES <= 4u)
                    return (u64)(w0 >> (8u * rem));
            }
            const u32 w1 = ld_nc_guarded_u32(sb_ptr + aligned + 4u);
            return ((u64)w0 | ((u64)w1 << 32)) >> (8u * rem);
        }
    }

    template <int P, class W, class Plane>
    __device__ static __forceinline__ void load_carry0_plane(const W &w, const Plane &plane, u64 tile, u64 kblock,
                                                             u32 r, u32 field_off, u32 (&carry)[P]) {
        if ((kblock & 3ull) == 0ull) {
            const u64 bits = load_init_bits_at<P>(w, tile, kblock >> 2, r, field_off);
#pragma unroll
            for (int k = 0; k < P; ++k)
                carry[k] = (u32)((bits >> (10 * k)) & 0x3FFull);
        } else {
            const u8 *prev = plane.chunk(w.base, w.stride, tile, ((kblock - 1ull) * 16 + r) * (8 * P) + 4 * P);
            if constexpr (P == 1) {
                carry[0] = ld_nc_guarded_u32(prev) & 0x3FFu;
            } else if constexpr (P == 2) {
                const uint2 v = ld_nc_guarded_v2(prev);
                carry[0] = v.x & 0x3FFu;
                carry[1] = v.y & 0x3FFu;
            } else if constexpr (P == 4) {
                const uint4 v = ld_nc_guarded_v4(prev);
                carry[0] = v.x & 0x3FFu;
                carry[1] = v.y & 0x3FFu;
                carry[2] = v.z & 0x3FFu;
                carry[3] = v.w & 0x3FFu;
            } else {
#pragma unroll
                for (int k = 0; k < P; ++k)
                    carry[k] = ld_nc_guarded_u32(prev + 4 * k) & 0x3FFu;
            }
        }
    }

    template <int P>
    __device__ static __forceinline__ void load_row_words_n(const u8 *at, u32 (&words)[2][P]) {
        if constexpr (P == 1) {
            const uint2 v = seismic_ld_nc_na_v2(at);
            words[0][0] = v.x;
            words[1][0] = v.y;
        } else if constexpr (P == 2) {
            const uint4 v = seismic_ld_nc_na_v4(at);
            words[0][0] = v.x;
            words[0][1] = v.y;
            words[1][0] = v.z;
            words[1][1] = v.w;
        } else if constexpr (P == 3) {
            const uint2 v0 = seismic_ld_nc_na_v2(at);
            const uint2 v1 = seismic_ld_nc_na_v2(at + 8);
            const uint2 v2 = seismic_ld_nc_na_v2(at + 16);
            words[0][0] = v0.x;
            words[0][1] = v0.y;
            words[0][2] = v1.x;
            words[1][0] = v1.y;
            words[1][1] = v2.x;
            words[1][2] = v2.y;
        } else {
            const uint4 v0 = seismic_ld_nc_na_v4(at);
            const uint4 v1 = seismic_ld_nc_na_v4(at + 16);
            words[0][0] = v0.x;
            words[0][1] = v0.y;
            words[0][2] = v0.z;
            words[0][3] = v0.w;
            words[1][0] = v1.x;
            words[1][1] = v1.y;
            words[1][2] = v1.z;
            words[1][3] = v1.w;
        }
    }

    template <class W>
    __device__ static __forceinline__ void load_row_words(const W &w, u64 tile, u64 kblock, u32 r,
                                                          u32 (&words)[2][PLANES]) {
        load_row_words_n<PLANES>(w.low.chunk(w.base, w.stride, tile, (kblock * 16 + r) * KBLOCK_BYTES), words);
    }

    template <class W>
    __device__ static __forceinline__ void load_row_res_slot(const W &w, u64 tile, u64 kblock, u32 r, u32 t,
                                                             RowData &row) {
        if constexpr (IS_DUAL_BANK) {
            load_row_words_n<BANK1_PLANES>(
                w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * RES_KBLOCK_BYTES), row.w1);
            load_carry0_plane<BANK1_PLANES>(w, w.high, tile, kblock, r, (u32)INIT0_BYTES, row.carry1);
        } else if constexpr (RES_BITS_ == 2) {
            const u8 *at = w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * 16);
            const uint4 v = seismic_ld_nc_na_v4(at);
            row.res[0] = pack_nib_t(v.x, v.y, v.z, v.w, t);
        } else if constexpr (RES_BITS_ == 4) {
            const u8 *at = w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * 32);
            const uint4 v0 = seismic_ld_nc_na_v4(at);
            const uint4 v1 = seismic_ld_nc_na_v4(at + 16);
            row.res[0] = pack_byte_t(v0.x, v0.y, v0.z, v0.w, t);
            row.res[1] = pack_byte_t(v1.x, v1.y, v1.z, v1.w, t);
        }
    }

    template <class W>
    __device__ static __forceinline__ void load_row_res_permuted(const W &w, u64 tile, u64 kblock, u32 r, u32 t,
                                                                 RowData &row) {
        if constexpr (IS_DUAL_BANK) {
            load_row_words_n<BANK1_PLANES>(
                w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * RES_KBLOCK_BYTES), row.w1);
            load_carry0_plane<BANK1_PLANES>(w, w.high, tile, kblock, r, (u32)INIT0_BYTES, row.carry1);
        } else if constexpr (RES_BITS_ == 2) {
            const u8 *at = w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * 16);
            row.res[0] = seismic_ld_nc_na_u32(at + (u64)(4u * t));
        } else if constexpr (RES_BITS_ == 4) {
            const u8 *at = w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * 32);
            const uint2 v = seismic_ld_nc_na_v2(at + (u64)(8u * t));
            row.res[0] = v.x;
            row.res[1] = v.y;
        }
    }

    template <class W>
    __device__ static __forceinline__ Raw fetch_rows(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
        Raw raw;
        load_row_words(w, a / 16, kblock, (u32)(a % 16), raw.g.w);
        load_carry0_plane<PLANES>(w, w.low, a / 16, kblock, (u32)(a % 16), 0u, raw.g.carry0);
        load_row_res_slot(w, a / 16, kblock, (u32)(a % 16), t, raw.g);
        load_row_words(w, b / 16, kblock, (u32)(b % 16), raw.g8.w);
        load_carry0_plane<PLANES>(w, w.low, b / 16, kblock, (u32)(b % 16), 0u, raw.g8.carry0);
        load_row_res_slot(w, b / 16, kblock, (u32)(b % 16), t, raw.g8);
        raw.t = t;
        return raw;
    }

    template <class W>
    __device__ static __forceinline__ Raw fetch_rows_permuted(const W &w, u64 a, u64 b, u64 kblock, u32 t) {
        Raw raw;
        load_row_words(w, a / 16, kblock, (u32)(a % 16), raw.g.w);
        load_carry0_plane<PLANES>(w, w.low, a / 16, kblock, (u32)(a % 16), 0u, raw.g.carry0);
        load_row_res_permuted(w, a / 16, kblock, (u32)(a % 16), t, raw.g);
        load_row_words(w, b / 16, kblock, (u32)(b % 16), raw.g8.w);
        load_carry0_plane<PLANES>(w, w.low, b / 16, kblock, (u32)(b % 16), 0u, raw.g8.carry0);
        load_row_res_permuted(w, b / 16, kblock, (u32)(b % 16), t, raw.g8);
        raw.t = t;
        return raw;
    }

    template <class W> __device__ static __forceinline__ Raw fetch(const W &w, u64 tile, u64 kblock, u32 lane) {
        return fetch_rows(w, tile * 16 + lane / 4, tile * 16 + lane / 4 + 8, kblock, lane % 4);
    }

    template <class W>
    __device__ static __forceinline__ Super fetch_superblock(const W &w, u64 tile, u64 superblock, u64 kblocks,
                                                             u32 lane) {
        Super super{};
        const u32 r = lane >> 2, t = lane & 3u;
        load_row_words(w, tile, 4 * superblock + (u64)t, r, super.wg);
        load_row_words(w, tile, 4 * superblock + (u64)t, r + 8u, super.wg8);
        if constexpr (IS_DUAL_BANK) {
            load_row_words_n<BANK1_PLANES>(
                w.high.chunk(w.base, w.stride, tile, ((4 * superblock + (u64)t) * 16 + r) * RES_KBLOCK_BYTES),
                super.wg1);
            load_row_words_n<BANK1_PLANES>(
                w.high.chunk(w.base, w.stride, tile, ((4 * superblock + (u64)t) * 16 + r + 8u) * RES_KBLOCK_BYTES),
                super.wg8_1);
        } else if constexpr (RES_BITS_ != 0) {
            const u8 *res_sb = w.base + tile * 16 * w.stride + w.high.offset * 16 +
                               superblock * (u64)(4 * 16 * RES_KBLOCK_BYTES);
            super.res_sb = res_sb;
            constexpr u32 RES_LINES = (4 * 16 * RES_KBLOCK_BYTES) / 128;
            constexpr u32 LINES_PER_KB = (16 * RES_KBLOCK_BYTES) / 128;
            if (lane < RES_LINES && (4 * superblock + (u64)(lane / LINES_PER_KB)) < kblocks)
                seismic_prefetch_l2(res_sb + (u64)lane * 128ull);
        }
        return super;
    }

    template <int P>
    __device__ static __forceinline__ void extract_init_from_blk_at(const u32 *words, u32 field_off, u32 (&carry)[P]) {
        constexpr int BYTES = (10 * P + 7) / 8;
        const u32 w_idx = field_off >> 2;
        const u32 rem = field_off & 3u;
        u64 bits;
        if constexpr (BYTES <= 4) {
            if (rem + (u32)BYTES <= 4u)
                bits = (u64)(words[w_idx] >> (8u * rem));
            else
                bits = ((u64)words[w_idx] | ((u64)words[w_idx + 1u] << 32)) >> (8u * rem);
        } else {
            bits = ((u64)words[w_idx] | ((u64)words[w_idx + 1u] << 32)) >> (8u * rem);
        }
#pragma unroll
        for (int k = 0; k < P; ++k)
            carry[k] = (u32)((bits >> (10 * k)) & 0x3FFull);
    }

    template <bool ENTRIES, bool PERMUTED = false, class Block>
    __device__ static __forceinline__ Raw raw_from_super(const Super &super, const Block &blk, int q, u32 lane) {
        const u32 r = lane >> 2;
        const u32 base = lane & ~3u;
        const u32 t = lane & 3u;
        const u32 src = base + (u32)q;
        Raw out;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int k = 0; k < PLANES; ++k) {
                out.g.w[h][k] = __shfl_sync(0xffffffffu, super.wg[h][k], src);
                out.g8.w[h][k] = __shfl_sync(0xffffffffu, super.wg8[h][k], src);
            }
        if constexpr (IS_DUAL_BANK) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int k = 0; k < BANK1_PLANES; ++k) {
                    out.g.w1[h][k] = __shfl_sync(0xffffffffu, super.wg1[h][k], src);
                    out.g8.w1[h][k] = __shfl_sync(0xffffffffu, super.wg8_1[h][k], src);
                }
        } else if constexpr (RES_BITS_ == 2) {
            const u8 *kb_res = super.res_sb + (u64)q * (16ull * 16ull);
            const u32 vg = seismic_ld_nc_na_u32(kb_res + (u64)r * 16ull + (u64)(4u * t));
            const u32 vg8 = seismic_ld_nc_na_u32(kb_res + (u64)(r + 8u) * 16ull + (u64)(4u * t));
            if constexpr (PERMUTED) {
                out.g.res[0] = vg;
                out.g8.res[0] = vg8;
            } else if constexpr (ENTRIES) {
                const u32 sh = 16u * (t & 1u);
                const u32 gl = __shfl_sync(0xffffffffu, vg, base + (t >> 1)) >> sh;
                const u32 gh = __shfl_sync(0xffffffffu, vg, base + 2u + (t >> 1)) >> sh;
                const u32 g8l = __shfl_sync(0xffffffffu, vg8, base + (t >> 1)) >> sh;
                const u32 g8h = __shfl_sync(0xffffffffu, vg8, base + 2u + (t >> 1)) >> sh;
                out.g.res[0] = (gl & 0xFFFFu) | ((gh & 0xFFFFu) << 16);
                out.g8.res[0] = (g8l & 0xFFFFu) | ((g8h & 0xFFFFu) << 16);
            } else {
                const u32 g0 = __shfl_sync(0xffffffffu, vg, base + 0u);
                const u32 g1 = __shfl_sync(0xffffffffu, vg, base + 1u);
                const u32 g2 = __shfl_sync(0xffffffffu, vg, base + 2u);
                const u32 g3 = __shfl_sync(0xffffffffu, vg, base + 3u);
                out.g.res[0] = pack_nib_t(g0, g1, g2, g3, t);
                const u32 g80 = __shfl_sync(0xffffffffu, vg8, base + 0u);
                const u32 g81 = __shfl_sync(0xffffffffu, vg8, base + 1u);
                const u32 g82 = __shfl_sync(0xffffffffu, vg8, base + 2u);
                const u32 g83 = __shfl_sync(0xffffffffu, vg8, base + 3u);
                out.g8.res[0] = pack_nib_t(g80, g81, g82, g83, t);
            }
        } else if constexpr (RES_BITS_ == 4) {
            const u8 *kb_res = super.res_sb + (u64)q * (16ull * 32ull);
            const u8 *pg = kb_res + (u64)r * 32ull;
            const u8 *pg8 = kb_res + (u64)(r + 8u) * 32ull;
            if constexpr (PERMUTED) {
                const uint2 lg = seismic_ld_nc_na_v2(pg + 8u * t);
                const uint2 lg8 = seismic_ld_nc_na_v2(pg8 + 8u * t);
                out.g.res[0] = lg.x;
                out.g.res[1] = lg.y;
                out.g8.res[0] = lg8.x;
                out.g8.res[1] = lg8.y;
            } else if constexpr (ENTRIES) {
                const uint2 lg = seismic_ld_nc_na_v2(pg + 8u * t);
                const uint2 lg8 = seismic_ld_nc_na_v2(pg8 + 8u * t);
                const u32 lo_src = base + (t >> 1);
                const u32 hi_src = base + 2u + (t >> 1);
                const u32 odd = t & 1u;
                const u32 gx0 = __shfl_sync(0xffffffffu, lg.x, lo_src);
                const u32 gy0 = __shfl_sync(0xffffffffu, lg.y, lo_src);
                const u32 gx1 = __shfl_sync(0xffffffffu, lg.x, hi_src);
                const u32 gy1 = __shfl_sync(0xffffffffu, lg.y, hi_src);
                const u32 g8x0 = __shfl_sync(0xffffffffu, lg8.x, lo_src);
                const u32 g8y0 = __shfl_sync(0xffffffffu, lg8.y, lo_src);
                const u32 g8x1 = __shfl_sync(0xffffffffu, lg8.x, hi_src);
                const u32 g8y1 = __shfl_sync(0xffffffffu, lg8.y, hi_src);
                out.g.res[0] = odd ? gy0 : gx0;
                out.g.res[1] = odd ? gy1 : gx1;
                out.g8.res[0] = odd ? g8y0 : g8x0;
                out.g8.res[1] = odd ? g8y1 : g8x1;
            } else {
                load_res4_slot_warp(pg, t, out.g.res[0], out.g.res[1]);
                load_res4_slot_warp(pg8, t, out.g8.res[0], out.g8.res[1]);
            }
        }
        if (q == 0) {
            extract_init_from_blk_at<PLANES>(blk.words[0], 0u, out.g.carry0);
            extract_init_from_blk_at<PLANES>(blk.words[1], 0u, out.g8.carry0);
            if constexpr (IS_DUAL_BANK) {
                extract_init_from_blk_at<BANK1_PLANES>(blk.words[0], (u32)INIT0_BYTES, out.g.carry1);
                extract_init_from_blk_at<BANK1_PLANES>(blk.words[1], (u32)INIT0_BYTES, out.g8.carry1);
            }
        } else {
            const u32 csrc = base + (u32)(q - 1);
#pragma unroll
            for (int k = 0; k < PLANES; ++k) {
                out.g.carry0[k] = __shfl_sync(0xffffffffu, super.wg[1][k] & 0x3FFu, csrc);
                out.g8.carry0[k] = __shfl_sync(0xffffffffu, super.wg8[1][k] & 0x3FFu, csrc);
            }
            if constexpr (IS_DUAL_BANK) {
#pragma unroll
                for (int k = 0; k < BANK1_PLANES; ++k) {
                    out.g.carry1[k] = __shfl_sync(0xffffffffu, super.wg1[1][k] & 0x3FFu, csrc);
                    out.g8.carry1[k] = __shfl_sync(0xffffffffu, super.wg8_1[1][k] & 0x3FFu, csrc);
                }
            }
        }
        out.t = t;
        return out;
    }

    // Async per-k-block fetch for `TrellisKBlockPipe`.
    template <class W>
    __device__ static __forceinline__ KPayload fetch_kblock(const W &w, u64 tile, u64 kblock, u32 lane) {
        KPayload p;
        const u32 r = lane >> 2, t = lane & 3u;
        load_row_words(w, tile, kblock, r, p.g.w);
        load_row_words(w, tile, kblock, r + 8u, p.g8.w);
        if constexpr (IS_DUAL_BANK) {
            load_row_words_n<BANK1_PLANES>(
                w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r) * RES_KBLOCK_BYTES), p.g.w1);
            load_row_words_n<BANK1_PLANES>(
                w.high.chunk(w.base, w.stride, tile, (kblock * 16 + r + 8u) * RES_KBLOCK_BYTES), p.g8.w1);
        } else if constexpr (RES_BITS_ == 2) {
            const u8 *kb_res = w.high.chunk(w.base, w.stride, tile, kblock * (16ull * 16ull));
            p.g.res[0] = seismic_ld_nc_na_u32(kb_res + (u64)r * 16ull + (u64)(4u * t));
            p.g8.res[0] = seismic_ld_nc_na_u32(kb_res + (u64)(r + 8u) * 16ull + (u64)(4u * t));
        } else if constexpr (RES_BITS_ == 4) {
            const u8 *kb_res = w.high.chunk(w.base, w.stride, tile, kblock * (16ull * 32ull));
            const uint2 lg = seismic_ld_nc_na_v2(kb_res + (u64)r * 32ull + (u64)(8u * t));
            const uint2 lg8 = seismic_ld_nc_na_v2(kb_res + (u64)(r + 8u) * 32ull + (u64)(8u * t));
            p.g.res[0] = lg.x;
            p.g.res[1] = lg.y;
            p.g8.res[0] = lg8.x;
            p.g8.res[1] = lg8.y;
        }
        return p;
    }

    __device__ static __forceinline__ KCarry kcarry_from_kpayload(const KPayload &cur) {
        KCarry c;
        pack_carry_n<PLANES>(cur.g.w[1], cur.g8.w[1], c.words);
        if constexpr (IS_DUAL_BANK)
            pack_carry_n<BANK1_PLANES>(cur.g.w1[1], cur.g8.w1[1], c.words1);
        return c;
    }

    template <bool PERMUTED = false, class Block>
    __device__ static __forceinline__ Raw raw_from_kpayload_impl(const KPayload &cur, const KCarry &prev,
                                                                 const Block &blk, int q, u32 lane) {
        const u32 base = lane & ~3u;
        const u32 t = lane & 3u;
        Raw out;
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int k = 0; k < PLANES; ++k) {
                out.g.w[h][k] = cur.g.w[h][k];
                out.g8.w[h][k] = cur.g8.w[h][k];
            }
        if constexpr (IS_DUAL_BANK) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int k = 0; k < BANK1_PLANES; ++k) {
                    out.g.w1[h][k] = cur.g.w1[h][k];
                    out.g8.w1[h][k] = cur.g8.w1[h][k];
                }
        }
        if (q == 0) {
            extract_init_from_blk_at<PLANES>(blk.words[0], 0u, out.g.carry0);
            extract_init_from_blk_at<PLANES>(blk.words[1], 0u, out.g8.carry0);
            if constexpr (IS_DUAL_BANK) {
                extract_init_from_blk_at<BANK1_PLANES>(blk.words[0], (u32)INIT0_BYTES, out.g.carry1);
                extract_init_from_blk_at<BANK1_PLANES>(blk.words[1], (u32)INIT0_BYTES, out.g8.carry1);
            }
        } else {
            unpack_carry_n<PLANES>(prev.words, out.g.carry0, out.g8.carry0);
            if constexpr (IS_DUAL_BANK)
                unpack_carry_n<BANK1_PLANES>(prev.words1, out.g.carry1, out.g8.carry1);
        }
        if constexpr (!IS_DUAL_BANK && RES_BITS_ == 2) {
            if constexpr (PERMUTED) {
                out.g.res[0] = cur.g.res[0];
                out.g8.res[0] = cur.g8.res[0];
            } else {
                const u32 g0 = __shfl_sync(0xffffffffu, cur.g.res[0], base + 0u);
                const u32 g1 = __shfl_sync(0xffffffffu, cur.g.res[0], base + 1u);
                const u32 g2 = __shfl_sync(0xffffffffu, cur.g.res[0], base + 2u);
                const u32 g3 = __shfl_sync(0xffffffffu, cur.g.res[0], base + 3u);
                out.g.res[0] = pack_nib_t(g0, g1, g2, g3, t);
                const u32 g80 = __shfl_sync(0xffffffffu, cur.g8.res[0], base + 0u);
                const u32 g81 = __shfl_sync(0xffffffffu, cur.g8.res[0], base + 1u);
                const u32 g82 = __shfl_sync(0xffffffffu, cur.g8.res[0], base + 2u);
                const u32 g83 = __shfl_sync(0xffffffffu, cur.g8.res[0], base + 3u);
                out.g8.res[0] = pack_nib_t(g80, g81, g82, g83, t);
            }
        } else if constexpr (!IS_DUAL_BANK && RES_BITS_ == 4) {
            if constexpr (PERMUTED) {
                out.g.res[0] = cur.g.res[0];
                out.g.res[1] = cur.g.res[1];
                out.g8.res[0] = cur.g8.res[0];
                out.g8.res[1] = cur.g8.res[1];
            } else {
                res4_transpose_warp(cur.g.res[0], cur.g.res[1], t, out.g.res[0], out.g.res[1]);
                res4_transpose_warp(cur.g8.res[0], cur.g8.res[1], t, out.g8.res[0], out.g8.res[1]);
            }
        }
        out.t = t;
        return out;
    }

    template <class Block>
    __device__ static __forceinline__ Raw raw_from_kpayload(const KPayload &cur, const KCarry &prev, const Block &blk,
                                                            int q, u32 lane) {
        return raw_from_kpayload_impl<false>(cur, prev, blk, q, lane);
    }

    template <class Block>
    __device__ static __forceinline__ Raw raw_from_kpayload_permuted(const KPayload &cur, const KCarry &prev,
                                                                     const Block &blk, int q, u32 lane) {
        return raw_from_kpayload_impl<true>(cur, prev, blk, q, lane);
    }

    template <class Block>
    __device__ static __forceinline__ Raw raw(const Super &super, const Block &blk, int q, u32 lane) {
        return raw_from_super<false, false>(super, blk, q, lane);
    }

    template <class Block>
    __device__ static __forceinline__ Raw raw_permuted(const Super &super, const Block &blk, int q, u32 lane) {
        return raw_from_super<false, true>(super, blk, q, lane);
    }

    template <class Block>
    __device__ static __forceinline__ Raw s8_raw(const Super &super, const Block &blk, int q, u32 lane) {
        return raw_from_super<true, false>(super, blk, q, lane);
    }

    // Shared `P`-plane trellis quad decode primitive (reused for Bank 0 and Bank 1).
    template <int P, bool NEED_CARRY, class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_off_bank(const u32 (&w)[2][P], const u32 (&carry0)[P], int h,
                                                        u32 shift) {
        u32 acc = 0u;
#pragma unroll
        for (int k = 0; k < P; ++k) {
            const u32 wk = h == 0 ? w[0][k] : w[1][k];
            const u32 raw = NEED_CARRY ? __funnelshift_r(wk, h == 0 ? carry0[k] : w[0][k], shift) : (wk >> shift);
            u32 sgn;
            asm("bfe.u32 %0, %1, 10, 4;" : "=r"(sgn) : "r"(raw));
            const u32 b = Src::template word<GRID_>(raw & 0x3FFu);
            const u32 m = sign_bytes(sgn);
            const u32 pk = (b & ~m) | ((0x10101010u - b) & m);
            acc = k == 0 ? pk : ((acc << 1) + pk);
        }
        return acc;
    }

    template <int P, class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_off_step_bank(const u32 (&w)[2][P], const u32 (&carry0)[P], int step,
                                                             int q) {
        const int h = step >> 1;
        const u32 shift = 28u - 4u * (u32)q;
        if ((step & 1) != 0)
            return quad_off_bank<P, false, Src>(w, carry0, h, shift);
        else
            return quad_off_bank<P, true, Src>(w, carry0, h, shift);
    }

    // Dual-pipe pre-converted BF16x4/F16x4 quad decode for `P` planes (`1..=4`):
    // splits LUT traffic 50/50 across SMEM (`LDS.64`) and L1/TEX (`LDG.CONSTANT.64`)
    // via `(K ^ ROW_PARITY) & 1`, applies sign-swap via bit-15/31 XOR, and folds
    // planes via exact `fma.rn.{bf16x2,f16x2}(acc, 2.0, pk)` (all integers in [-120, +120]
    // are exact in both BF16 and F16).
    template <int P, int ROW_PARITY, int K, class O, class Src>
    __device__ static __forceinline__ void quad_op_bank_step(const u32 (&w)[2][P], const u32 (&carry0)[P], int h,
                                                             u32 shift, u32 &acc_lo, u32 &acc_hi) {
        const u32 wk = h == 0 ? w[0][K] : w[1][K];
        const u32 ck = h == 0 ? carry0[K] : w[0][K];
        const u32 raw = __funnelshift_r(wk, ck, shift);
        const u32 idx = raw & 0x3FFu;
        u32 sgn;
        asm("bfe.u32 %0, %1, 10, 4;" : "=r"(sgn) : "r"(raw));
        uint2 m;
        if constexpr (((K ^ ROW_PARITY) & 1) == 0)
            m = Src::template trellis_op_pair<GRID_>(idx);
        else
            m = seismic_ld_nc_v2(O::elastic_op_table() + idx);
        const u32 neg = sgn * 0x10204080u;
        const u32 pk_lo = m.x ^ (prmt(neg, 0u, 0x1404u) & 0x80008000u);
        const u32 pk_hi = m.y ^ (prmt(neg, 0u, 0x3424u) & 0x80008000u);
        if constexpr (K == 0) {
            acc_lo = pk_lo;
            acc_hi = pk_hi;
        } else {
            acc_lo = O::fma_two_add(acc_lo, pk_lo);
            acc_hi = O::fma_two_add(acc_hi, pk_hi);
        }
        if constexpr (K + 1 < P)
            quad_op_bank_step<P, ROW_PARITY, K + 1, O, Src>(w, carry0, h, shift, acc_lo, acc_hi);
    }

    template <int P, int ROW_PARITY, class O, class Src>
    __device__ static __forceinline__ uint2 quad_op_bank(const u32 (&w)[2][P], const u32 (&carry0)[P], int h,
                                                         u32 shift) {
        u32 acc_lo = 0u, acc_hi = 0u;
        quad_op_bank_step<P, ROW_PARITY, 0, O, Src>(w, carry0, h, shift, acc_lo, acc_hi);
        return make_uint2(acc_lo, acc_hi);
    }

    template <int P, class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_s8_step_bank(const u32 (&w)[2][P], const u32 (&carry0)[P], int step,
                                                            int q) {
        constexpr int OFF = 8 * ((1 << P) - 1);
        constexpr u32 PAD = (u32)(128 - OFF) * 0x01010101u;
        return (quad_off_step_bank<P, Src>(w, carry0, step, q) + PAD) ^ 0x80808080u;
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_off_step(const RowData &row, int step, int q) {
        return quad_off_step_bank<PLANES, Src>(row.w, row.carry0, step, q);
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_off(const RowData &row, int h, int q) {
        return quad_off_step<Src>(row, h << 1, q);
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_s8_step(const RowData &row, int step, int q) {
        return quad_s8_step_bank<PLANES, Src>(row.w, row.carry0, step, q);
    }
    template <class Src = GlobalPoints>
    __device__ static __forceinline__ u32 quad_s8(const RowData &row, int h, int q) {
        return quad_s8_step<Src>(row, h << 1, q);
    }

    // Blackwell p=1 W4A4 helper: 4 packed OCP E2M1 nibbles (16 bits) from the
    // 2 KiB `grids::elastic_e2m1` table + 1 XOR of the 4 sign bits.
    __device__ static __forceinline__ u32 e2m1_quad(u32 w, u32 carry, int q) {
        const u32 raw = __funnelshift_r(w, carry, 28 - 4 * q) & 0x3FFFu;
        const u32 sgn = raw >> 10;
        const u32 sign_mask = ((sgn & 1u) << 3) | ((sgn & 2u) << 6) | ((sgn & 4u) << 9) | ((sgn & 8u) << 12);
        return (u32)grids::elastic_e2m1[raw & 0x3FFu] ^ sign_mask;
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ void s8_half(const Raw &raw, int h, u32 (&a)[4]) {
        const int q0 = 2 * (int)raw.t;
        a[0] = quad_s8<Src>(raw.g, h, q0);
        a[1] = quad_s8<Src>(raw.g8, h, q0);
        a[2] = quad_s8<Src>(raw.g, h, q0 + 1);
        a[3] = quad_s8<Src>(raw.g8, h, q0 + 1);
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ void slots(const Raw &raw, int step, u32 &low, u32 &high) {
        const int h = step >> 1;
        const int e_base = 2 * (step & 1);
        const int q_off = (int)(raw.t >> 1);
        const u32 odd = raw.t & 1u;
        const int my_q = 2 * (e_base + (int)odd) + q_off;
        const u32 mine_g = quad_s8<Src>(raw.g, h, my_q);
        const u32 mine_g8 = quad_s8<Src>(raw.g8, h, my_q);
        const u32 other_g = __shfl_xor_sync(0xffffffffu, mine_g, 1);
        const u32 other_g8 = __shfl_xor_sync(0xffffffffu, mine_g8, 1);
        const u32 g0 = (odd ? (other_g >> 16) : (mine_g & 0xFFFFu));
        const u32 g1 = (odd ? (mine_g >> 16) : (other_g & 0xFFFFu));
        const u32 g8_0 = (odd ? (other_g8 >> 16) : (mine_g8 & 0xFFFFu));
        const u32 g8_1 = (odd ? (mine_g8 >> 16) : (other_g8 & 0xFFFFu));
        const u32 x = g0 | (g8_0 << 16), y = g1 | (g8_1 << 16);
        low = prmt(x, y, 0x6420u);
        high = prmt(x, y, 0x7531u);
    }

    template <int P, class O, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode_operands_bank(const u32 (&wg)[2][P], const u32 (&cg)[P],
                                                                const u32 (&wg8)[2][P], const u32 (&cg8)[P], u32 t,
                                                                int step, u32 (&a)[4]) {
        const int e_base = 2 * (step & 1);
        const int q_off = (int)(t >> 1);
        const u32 odd = t & 1u;
        const int my_q = 2 * (e_base + (int)odd) + q_off;
        if constexpr (P == 1 && Src::HAS_TRELLIS_OP_PAIR) {
            const u32 shift = 28u - 4u * (u32)my_q;
            const uint2 vg = quad_op_bank<P, 0, O, Src>(wg, cg, step >> 1, shift);
            const uint2 vg8 = quad_op_bank<P, 1, O, Src>(wg8, cg8, step >> 1, shift);
            const u32 recv_g = __shfl_xor_sync(0xffffffffu, odd ? vg.x : vg.y, 1);
            const u32 recv_g8 = __shfl_xor_sync(0xffffffffu, odd ? vg8.x : vg8.y, 1);
            a[0] = odd ? recv_g : vg.x;
            a[1] = odd ? recv_g8 : vg8.x;
            a[2] = odd ? vg.y : recv_g;
            a[3] = odd ? vg8.y : recv_g8;
            return;
        }
        constexpr int OFF = 8 * ((1 << P) - 1);
        constexpr bool DIRECT_OFF = (P <= 3) || Same<O, OpF16>::value;
        const u32 mine_g = DIRECT_OFF ? quad_off_step_bank<P, Src>(wg, cg, step, my_q)
                                      : quad_s8_step_bank<P, Src>(wg, cg, step, my_q);
        const u32 mine_g8 = DIRECT_OFF ? quad_off_step_bank<P, Src>(wg8, cg8, step, my_q)
                                       : quad_s8_step_bank<P, Src>(wg8, cg8, step, my_q);
        const u32 other_g = __shfl_xor_sync(0xffffffffu, mine_g, 1);
        const u32 other_g8 = __shfl_xor_sync(0xffffffffu, mine_g8, 1);
        const u32 sel = odd ? 0x4342u : 0x4140u;
        const u32 p0 = prmt(odd ? other_g : mine_g, 0u, sel);
        const u32 p1 = prmt(odd ? other_g8 : mine_g8, 0u, sel);
        const u32 p2 = prmt(odd ? mine_g : other_g, 0u, sel);
        const u32 p3 = prmt(odd ? mine_g8 : other_g8, 0u, sel);
        if constexpr (DIRECT_OFF) {
            a[0] = O::template codes<(u32)OFF>(p0);
            a[1] = O::template codes<(u32)OFF>(p1);
            a[2] = O::template codes<(u32)OFF>(p2);
            a[3] = O::template codes<(u32)OFF>(p3);
        } else {
            auto bf16_s8_pair = [](u32 pair) -> u32 {
                const u32 biased = (pair & 0x007F007Fu) | 0x43004300u;
                const u32 negative = (pair & 0x00800080u) | 0xC300C300u;
                u32 value;
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(biased), "r"(0x3F803F80u), "r"(negative));
                return value;
            };
            a[0] = bf16_s8_pair(p0);
            a[1] = bf16_s8_pair(p1);
            a[2] = bf16_s8_pair(p2);
            a[3] = bf16_s8_pair(p3);
        }
    }

    // Zero-shuffle, zero-PRMT permuted-k decode matching `Dense::GEMV_PERMUTED`:
    // lane `t` decodes contiguous columns `16 * t + 4 * step + {0, 1, 2, 3}`
    // directly into `a[0..3]` (`a[0], a[2]` for row g; `a[1], a[3]` for row g+8).
    template <int P, class O, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode_operands_bank_permuted(const u32 (&wg)[2][P], const u32 (&cg)[P],
                                                                         const u32 (&wg8)[2][P], const u32 (&cg8)[P],
                                                                         u32 t, int step, u32 (&a)[4]) {
        const int h = (int)(t >> 1);
        const u32 shift = 28u - 16u * (t & 1u) - 4u * (u32)step;
        if constexpr (P == 1 && Src::HAS_TRELLIS_OP_PAIR) {
            const uint2 vg = quad_op_bank<P, 0, O, Src>(wg, cg, h, shift);
            const uint2 vg8 = quad_op_bank<P, 1, O, Src>(wg8, cg8, h, shift);
            a[0] = vg.x;
            a[1] = vg8.x;
            a[2] = vg.y;
            a[3] = vg8.y;
            return;
        }
        constexpr int OFF = 8 * ((1 << P) - 1);
        constexpr bool DIRECT_OFF = (P <= 3) || Same<O, OpF16>::value;
        constexpr u32 PAD = (u32)(128 - OFF) * 0x01010101u;
        const u32 off_g = step == 3 ? quad_off_bank<P, false, Src>(wg, cg, h, shift)
                                    : quad_off_bank<P, true, Src>(wg, cg, h, shift);
        const u32 off_g8 = step == 3 ? quad_off_bank<P, false, Src>(wg8, cg8, h, shift)
                                     : quad_off_bank<P, true, Src>(wg8, cg8, h, shift);
        const u32 vg = DIRECT_OFF ? off_g : ((off_g + PAD) ^ 0x80808080u);
        const u32 vg8 = DIRECT_OFF ? off_g8 : ((off_g8 + PAD) ^ 0x80808080u);
        const u32 p0 = prmt(vg, 0u, 0x4140u);
        const u32 p1 = prmt(vg8, 0u, 0x4140u);
        const u32 p2 = prmt(vg, 0u, 0x4342u);
        const u32 p3 = prmt(vg8, 0u, 0x4342u);
        if constexpr (DIRECT_OFF) {
            a[0] = O::template codes<(u32)OFF>(p0);
            a[1] = O::template codes<(u32)OFF>(p1);
            a[2] = O::template codes<(u32)OFF>(p2);
            a[3] = O::template codes<(u32)OFF>(p3);
        } else {
            auto bf16_s8_pair = [](u32 pair) -> u32 {
                const u32 biased = (pair & 0x007F007Fu) | 0x43004300u;
                const u32 negative = (pair & 0x00800080u) | 0xC300C300u;
                u32 value;
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(value) : "r"(biased), "r"(0x3F803F80u), "r"(negative));
                return value;
            };
            a[0] = bf16_s8_pair(p0);
            a[1] = bf16_s8_pair(p1);
            a[2] = bf16_s8_pair(p2);
            a[3] = bf16_s8_pair(p3);
        }
    }

    template <class O, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode_operands(const Raw &raw, int step, u32 (&a)[4]) {
        decode_operands_bank<PLANES, O, Src>(raw.g.w, raw.g.carry0, raw.g8.w, raw.g8.carry0, raw.t, step, a);
    }

    template <class O, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode_operands_permuted(const Raw &raw, int step, u32 (&a)[4]) {
        decode_operands_bank_permuted<PLANES, O, Src>(raw.g.w, raw.g.carry0, raw.g8.w, raw.g8.carry0, raw.t, step, a);
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ void s8_residual_half(const Raw &raw, int h, u32 (&a)[4]) {
        if constexpr (IS_DUAL_BANK) {
            const int q0 = 2 * (int)raw.t;
            a[0] = quad_s8_step_bank<BANK1_PLANES, Src>(raw.g.w1, raw.g.carry1, h << 1, q0);
            a[1] = quad_s8_step_bank<BANK1_PLANES, Src>(raw.g8.w1, raw.g8.carry1, h << 1, q0);
            a[2] = quad_s8_step_bank<BANK1_PLANES, Src>(raw.g.w1, raw.g.carry1, h << 1, q0 + 1);
            a[3] = quad_s8_step_bank<BANK1_PLANES, Src>(raw.g8.w1, raw.g8.carry1, h << 1, q0 + 1);
        } else if constexpr (RES_BITS_ == 2) {
            auto expand2 = [](u32 v8) -> u32 {
                const u32 bytes =
                    (v8 & 3u) | (((v8 >> 2) & 3u) << 8) | (((v8 >> 4) & 3u) << 16) | (((v8 >> 6) & 3u) << 24);
                return ((bytes << 1) + 0x7D7D7D7Du) ^ 0x80808080u;
            };
            const u32 wg = (raw.g.res[0] >> (16 * h)) & 0xFFFFu;
            const u32 wg8 = (raw.g8.res[0] >> (16 * h)) & 0xFFFFu;
            a[0] = expand2(wg & 0xFFu);
            a[1] = expand2(wg8 & 0xFFu);
            a[2] = expand2(wg >> 8);
            a[3] = expand2(wg8 >> 8);
        } else if constexpr (RES_BITS_ == 4) {
            auto expand4 = [](u32 v16) -> u32 {
                const u32 bytes = (v16 & 0xFu) | (((v16 >> 4) & 0xFu) << 8) | (((v16 >> 8) & 0xFu) << 16) |
                                  (((v16 >> 12) & 0xFu) << 24);
                return ((bytes << 1) + 0x71717171u) ^ 0x80808080u;
            };
            const u32 wg = raw.g.res[h];
            const u32 wg8 = raw.g8.res[h];
            a[0] = expand4(wg & 0xFFFFu);
            a[1] = expand4(wg8 & 0xFFFFu);
            a[2] = expand4(wg >> 16);
            a[3] = expand4(wg8 >> 16);
        } else {
            a[0] = a[1] = a[2] = a[3] = 0u;
        }
    }

    template <class O, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode_residual(const Raw &raw, int step, u32 (&a)[4]) {
        if constexpr (IS_DUAL_BANK) {
            decode_operands_bank<BANK1_PLANES, O, Src>(raw.g.w1, raw.g.carry1, raw.g8.w1, raw.g8.carry1, raw.t, step,
                                                       a);
        } else if constexpr (RES_BITS_ == 2) {
            auto dec = [](u32 nib) -> u32 {
                const u32 c0 = nib & 3u;
                const u32 c1 = (nib >> 2) & 3u;
                return O::template codes<4u>(((c0 << 1) | 1u) | (((c1 << 1) | 1u) << 16));
            };
            const u32 wg = (raw.g.res[0] >> (8 * step)) & 0xFFu;
            const u32 wg8 = (raw.g8.res[0] >> (8 * step)) & 0xFFu;
            a[0] = dec(wg & 0xFu);
            a[1] = dec(wg8 & 0xFu);
            a[2] = dec(wg >> 4);
            a[3] = dec(wg8 >> 4);
        } else if constexpr (RES_BITS_ == 4) {
            auto dec = [](u32 byte) -> u32 {
                const u32 c0 = byte & 0xFu;
                const u32 c1 = (byte >> 4) & 0xFu;
                return O::template codes<16u>(((c0 << 1) | 1u) | (((c1 << 1) | 1u) << 16));
            };
            const u32 wg = (raw.g.res[step >> 1] >> (16 * (step & 1))) & 0xFFFFu;
            const u32 wg8 = (raw.g8.res[step >> 1] >> (16 * (step & 1))) & 0xFFFFu;
            a[0] = dec(wg & 0xFFu);
            a[1] = dec(wg8 & 0xFFu);
            a[2] = dec(wg >> 8);
            a[3] = dec(wg8 >> 8);
        }
    }

    template <class O, class Src = GlobalPoints>
    __device__ static __forceinline__ void decode_residual_permuted(const Raw &raw, int step, u32 (&a)[4]) {
        if constexpr (IS_DUAL_BANK) {
            decode_operands_bank_permuted<BANK1_PLANES, O, Src>(raw.g.w1, raw.g.carry1, raw.g8.w1, raw.g8.carry1,
                                                                raw.t, step, a);
        } else {
            // For legacy 2-bit and 4-bit residuals, `raw_permuted` / `raw_from_kpayload_permuted`
            // / `fetch_rows_permuted` already hold contiguous 16-element slices per lane `t`,
            // so the step unpack is identical to `decode_residual`.
            decode_residual<O, Src>(raw, step, a);
        }
    }

    template <class Src = GlobalPoints>
    __device__ static __forceinline__ u32 code(const Raw &raw, int step, u32 slot) {
        const int h = step >> 1;
        const int e_base = 2 * (step & 1);
        const int q_off = (int)(raw.t >> 1);
        const u32 lane_shift = 16u * (raw.t & 1u);
        const u32 g0 = (quad_s8<Src>(raw.g, h, 2 * e_base + q_off) >> lane_shift) & 0xFFFFu;
        const u32 g8_0 = (quad_s8<Src>(raw.g8, h, 2 * e_base + q_off) >> lane_shift) & 0xFFFFu;
        const u32 g1 = (quad_s8<Src>(raw.g, h, 2 * (e_base + 1) + q_off) >> lane_shift) & 0xFFFFu;
        const u32 g8_1 = (quad_s8<Src>(raw.g8, h, 2 * (e_base + 1) + q_off) >> lane_shift) & 0xFFFFu;
        const u32 x = g0 | (g8_0 << 16), y = g1 | (g8_1 << 16);
        const u32 hi_byte = slot_code(prmt(x, y, 0x6420u), prmt(x, y, 0x7531u), slot);
        if constexpr (IS_DUAL_BANK) {
            const u32 rg0 =
                (quad_s8_step_bank<BANK1_PLANES, Src>(raw.g.w1, raw.g.carry1, h << 1, 2 * e_base + q_off) >> lane_shift) &
                0xFFFFu;
            const u32 rg8_0 =
                (quad_s8_step_bank<BANK1_PLANES, Src>(raw.g8.w1, raw.g8.carry1, h << 1, 2 * e_base + q_off) >>
                 lane_shift) &
                0xFFFFu;
            const u32 rg1 =
                (quad_s8_step_bank<BANK1_PLANES, Src>(raw.g.w1, raw.g.carry1, h << 1, 2 * (e_base + 1) + q_off) >>
                 lane_shift) &
                0xFFFFu;
            const u32 rg8_1 =
                (quad_s8_step_bank<BANK1_PLANES, Src>(raw.g8.w1, raw.g8.carry1, h << 1, 2 * (e_base + 1) + q_off) >>
                 lane_shift) &
                0xFFFFu;
            const u32 rx = rg0 | (rg8_0 << 16), ry = rg1 | (rg8_1 << 16);
            const u32 lo_byte = slot_code(prmt(rx, ry, 0x6420u), prmt(rx, ry, 0x7531u), slot);
            return (hi_byte & 0xFFu) | ((lo_byte & 0xFFu) << 8);
        } else if constexpr (RES_BITS_ == 2) {
            auto s8_pair = [](u32 nib) -> u32 {
                const u32 b0 = (((nib & 3u) << 1) + 0x7Du) ^ 0x80u;
                const u32 b1 = ((((nib >> 2) & 3u) << 1) + 0x7Du) ^ 0x80u;
                return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8);
            };
            const u32 wg = (raw.g.res[0] >> (8 * step)) & 0xFFu;
            const u32 wg8 = (raw.g8.res[0] >> (8 * step)) & 0xFFu;
            const u32 rx = s8_pair(wg & 0xFu) | (s8_pair(wg8 & 0xFu) << 16);
            const u32 ry = s8_pair(wg >> 4) | (s8_pair(wg8 >> 4) << 16);
            const u32 lo_byte = slot_code(prmt(rx, ry, 0x6420u), prmt(rx, ry, 0x7531u), slot);
            return (hi_byte & 0xFFu) | ((lo_byte & 0xFFu) << 8);
        } else if constexpr (RES_BITS_ == 4) {
            auto s8_pair = [](u32 byte) -> u32 {
                const u32 b0 = (((byte & 0xFu) << 1) + 0x71u) ^ 0x80u;
                const u32 b1 = ((((byte >> 4) & 0xFu) << 1) + 0x71u) ^ 0x80u;
                return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8);
            };
            const u32 wg = (raw.g.res[step >> 1] >> (16 * (step & 1))) & 0xFFFFu;
            const u32 wg8 = (raw.g8.res[step >> 1] >> (16 * (step & 1))) & 0xFFFFu;
            const u32 rx = s8_pair(wg & 0xFFu) | (s8_pair(wg8 & 0xFFu) << 16);
            const u32 ry = s8_pair(wg >> 8) | (s8_pair(wg8 >> 8) << 16);
            const u32 lo_byte = slot_code(prmt(rx, ry, 0x6420u), prmt(rx, ry, 0x7531u), slot);
            return (hi_byte & 0xFFu) | ((lo_byte & 0xFFu) << 8);
        } else {
            return hi_byte;
        }
    }

    template <class W>
    __device__ static __forceinline__ const u8 *chunk_source(const W &w, u64 tile, u64 kblock, u32 chunk) {
        if constexpr (RES_BITS_ != 0) {
            if (chunk >= (u32)LOW_CHUNKS)
                return w.high.chunk(w.base, w.stride, tile,
                                    kblock * (16 * RES_KBLOCK_BYTES) + (chunk - (u32)LOW_CHUNKS) * 16);
        }
        return w.low.chunk(w.base, w.stride, tile, kblock * (16 * KBLOCK_BYTES) + chunk * 16);
    }

    __device__ static __forceinline__ Raw from_shared(const u8 *, u32) {
        return Raw{};
    }

    template <int P>
    __device__ static __forceinline__ void load_init_from_record_at(const u32 *words, u32 r, u32 field_off,
                                                                    u32 (&carry)[P]) {
        constexpr int BYTES = (10 * P + 7) / 8;
        const u32 byte_off = ((record_factor_place(r) * (u32)ROW_BYTES) & 3u) + field_off;
        const u32 w_idx = byte_off >> 2;
        const u32 rem = byte_off & 3u;
        u64 bits;
        if constexpr (P == 2 && ROW_BYTES == 4) {
            bits = (u64)words[0];
        } else if constexpr (BYTES <= 4) {
            if (rem + (u32)BYTES <= 4u)
                bits = (u64)(words[w_idx] >> (8u * rem));
            else
                bits = ((u64)words[w_idx] | ((u64)words[w_idx + 1u] << 32)) >> (8u * rem);
        } else {
            bits = ((u64)words[w_idx] | ((u64)words[w_idx + 1u] << 32)) >> (8u * rem);
        }
#pragma unroll
        for (int k = 0; k < P; ++k)
            carry[k] = (u32)((bits >> (10 * k)) & 0x3FFull);
    }

    template <int P>
    __device__ static __forceinline__ void pack_carry_n(const u32 (&wg1)[P], const u32 (&wg81)[P], u32 *out) {
        if constexpr (P == 1) {
            out[0] = (wg1[0] & 0x3FFu) | ((wg81[0] & 0x3FFu) << 10);
        } else if constexpr (P <= 3) {
            u32 cg = 0u, cg8 = 0u;
#pragma unroll
            for (int k = 0; k < P; ++k) {
                cg |= (wg1[k] & 0x3FFu) << (10 * k);
                cg8 |= (wg81[k] & 0x3FFu) << (10 * k);
            }
            out[0] = cg;
            out[1] = cg8;
        } else {
            u64 bg = 0ull, bg8 = 0ull;
#pragma unroll
            for (int k = 0; k < P; ++k) {
                bg |= (u64)(wg1[k] & 0x3FFu) << (10 * k);
                bg8 |= (u64)(wg81[k] & 0x3FFu) << (10 * k);
            }
            out[0] = (u32)bg;
            out[1] = (u32)bg8;
            out[2] = ((u32)(bg >> 32) & 0xFFu) | (((u32)(bg8 >> 32) & 0xFFu) << 8);
        }
    }

    template <int P>
    __device__ static __forceinline__ void unpack_carry_n(const u32 *in, u32 (&cg)[P], u32 (&cg8)[P]) {
        if constexpr (P == 1) {
            cg[0] = in[0] & 0x3FFu;
            cg8[0] = (in[0] >> 10) & 0x3FFu;
        } else if constexpr (P <= 3) {
#pragma unroll
            for (int k = 0; k < P; ++k) {
                cg[k] = (in[0] >> (10 * k)) & 0x3FFu;
                cg8[k] = (in[1] >> (10 * k)) & 0x3FFu;
            }
        } else {
            const u64 bg = (u64)in[0] | ((u64)(in[2] & 0xFFu) << 32);
            const u64 bg8 = (u64)in[1] | ((u64)((in[2] >> 8) & 0xFFu) << 32);
#pragma unroll
            for (int k = 0; k < P; ++k) {
                cg[k] = (u32)((bg >> (10 * k)) & 0x3FFull);
                cg8[k] = (u32)((bg8 >> (10 * k)) & 0x3FFull);
            }
        }
    }

    template <int P>
    __device__ static __forceinline__ void load_shared_words_n(const u8 *pg, const u8 *pg8, u32 (&wg)[2][P],
                                                               u32 (&wg8)[2][P]) {
        if constexpr (P == 1) {
            const uint2 vg = *reinterpret_cast<const uint2 *>(pg);
            const uint2 vg8 = *reinterpret_cast<const uint2 *>(pg8);
            wg[0][0] = vg.x;
            wg[1][0] = vg.y;
            wg8[0][0] = vg8.x;
            wg8[1][0] = vg8.y;
        } else if constexpr (P == 2) {
            const uint4 vg = *reinterpret_cast<const uint4 *>(pg);
            const uint4 vg8 = *reinterpret_cast<const uint4 *>(pg8);
            wg[0][0] = vg.x; wg[0][1] = vg.y; wg[1][0] = vg.z; wg[1][1] = vg.w;
            wg8[0][0] = vg8.x; wg8[0][1] = vg8.y; wg8[1][0] = vg8.z; wg8[1][1] = vg8.w;
        } else if constexpr (P == 4) {
            const uint4 vg0 = *reinterpret_cast<const uint4 *>(pg);
            const uint4 vg1 = *reinterpret_cast<const uint4 *>(pg + 16);
            const uint4 vg80 = *reinterpret_cast<const uint4 *>(pg8);
            const uint4 vg81 = *reinterpret_cast<const uint4 *>(pg8 + 16);
            wg[0][0] = vg0.x; wg[0][1] = vg0.y; wg[0][2] = vg0.z; wg[0][3] = vg0.w;
            wg[1][0] = vg1.x; wg[1][1] = vg1.y; wg[1][2] = vg1.z; wg[1][3] = vg1.w;
            wg8[0][0] = vg80.x; wg8[0][1] = vg80.y; wg8[0][2] = vg80.z; wg8[0][3] = vg80.w;
            wg8[1][0] = vg81.x; wg8[1][1] = vg81.y; wg8[1][2] = vg81.z; wg8[1][3] = vg81.w;
        } else {
            const u32 *sg = reinterpret_cast<const u32 *>(pg);
            const u32 *sg8 = reinterpret_cast<const u32 *>(pg8);
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int k = 0; k < P; ++k) {
                    wg[h][k] = sg[h * P + k];
                    wg8[h][k] = sg8[h * P + k];
                }
        }
    }

    template <bool ENTRIES = true, class W>
    __device__ static __forceinline__ Raw from_shared_trellis(const W &w, const u8 *staged, const u8 *records,
                                                              int record_stride, u32 row0, u64 tile, u64 kblock,
                                                              bool use_prev_carry, GemmCarry &prev_carry, u32 lane,
                                                              int half = -1) {
        const u32 r = lane >> 2, t = lane & 3u;
        Raw raw{};
        load_shared_words_n<PLANES>(staged + r * KBLOCK_BYTES, staged + (r + 8u) * KBLOCK_BYTES, raw.g.w, raw.g8.w);
        if constexpr (IS_DUAL_BANK) {
            const u8 *res_base = staged + 16 * KBLOCK_BYTES;
            load_shared_words_n<BANK1_PLANES>(res_base + r * RES_KBLOCK_BYTES, res_base + (r + 8u) * RES_KBLOCK_BYTES,
                                              raw.g.w1, raw.g8.w1);
        }
        if (half != 1 && (!ENTRIES || t < 2u)) {
            if ((kblock & 3ull) == 0ull) {
                const u32 *rec_g = reinterpret_cast<const u32 *>(records + (row0 + r) * (u32)record_stride);
                const u32 *rec_g8 = reinterpret_cast<const u32 *>(records + (row0 + r + 8u) * (u32)record_stride);
                load_init_from_record_at<PLANES>(rec_g, r, 0u, raw.g.carry0);
                load_init_from_record_at<PLANES>(rec_g8, r + 8u, 0u, raw.g8.carry0);
                if constexpr (IS_DUAL_BANK) {
                    load_init_from_record_at<BANK1_PLANES>(rec_g, r, (u32)INIT0_BYTES, raw.g.carry1);
                    load_init_from_record_at<BANK1_PLANES>(rec_g8, r + 8u, (u32)INIT0_BYTES, raw.g8.carry1);
                }
            } else if (use_prev_carry) {
                unpack_carry_n<PLANES>(prev_carry.words, raw.g.carry0, raw.g8.carry0);
                if constexpr (IS_DUAL_BANK)
                    unpack_carry_n<BANK1_PLANES>(prev_carry.words1, raw.g.carry1, raw.g8.carry1);
            } else {
                load_carry0_plane<PLANES>(w, w.low, tile, kblock, r, 0u, raw.g.carry0);
                load_carry0_plane<PLANES>(w, w.low, tile, kblock, r + 8u, 0u, raw.g8.carry0);
                if constexpr (IS_DUAL_BANK) {
                    load_carry0_plane<BANK1_PLANES>(w, w.high, tile, kblock, r, (u32)INIT0_BYTES, raw.g.carry1);
                    load_carry0_plane<BANK1_PLANES>(w, w.high, tile, kblock, r + 8u, (u32)INIT0_BYTES, raw.g8.carry1);
                }
            }
        }
        if (half != 0 && (!ENTRIES || t < 2u)) {
            pack_carry_n<PLANES>(raw.g.w[1], raw.g8.w[1], prev_carry.words);
            if constexpr (IS_DUAL_BANK)
                pack_carry_n<BANK1_PLANES>(raw.g.w1[1], raw.g8.w1[1], prev_carry.words1);
        }
        if constexpr (!IS_DUAL_BANK && RES_BITS_ != 0) {
            const u8 *res_base = staged + 16 * KBLOCK_BYTES;
            const u8 *rg = res_base + r * RES_KBLOCK_BYTES;
            const u8 *rg8 = res_base + (r + 8u) * RES_KBLOCK_BYTES;
            if constexpr (RES_BITS_ == 2) {
                const uint4 vg = *reinterpret_cast<const uint4 *>(rg);
                const uint4 vg8 = *reinterpret_cast<const uint4 *>(rg8);
                if constexpr (ENTRIES) {
                    const u32 sh = 16u * (t & 1u);
                    const u32 gl = (t < 2u ? vg.x : vg.y) >> sh;
                    const u32 gh = (t < 2u ? vg.z : vg.w) >> sh;
                    const u32 g8l = (t < 2u ? vg8.x : vg8.y) >> sh;
                    const u32 g8h = (t < 2u ? vg8.z : vg8.w) >> sh;
                    raw.g.res[0] = (gl & 0xFFFFu) | ((gh & 0xFFFFu) << 16);
                    raw.g8.res[0] = (g8l & 0xFFFFu) | ((g8h & 0xFFFFu) << 16);
                } else {
                    raw.g.res[0] = pack_nib_t(vg.x, vg.y, vg.z, vg.w, t);
                    raw.g8.res[0] = pack_nib_t(vg8.x, vg8.y, vg8.z, vg8.w, t);
                }
            } else {
                if constexpr (ENTRIES) {
                    const u32 *srg = reinterpret_cast<const u32 *>(rg);
                    const u32 *srg8 = reinterpret_cast<const u32 *>(rg8);
                    if (half != 1) {
                        raw.g.res[0] = srg[t];
                        raw.g8.res[0] = srg8[t];
                    }
                    if (half != 0) {
                        raw.g.res[1] = srg[4u + t];
                        raw.g8.res[1] = srg8[4u + t];
                    }
                } else {
                    if (half != 1) {
                        const uint4 vg0 = *reinterpret_cast<const uint4 *>(rg);
                        const uint4 vg80 = *reinterpret_cast<const uint4 *>(rg8);
                        raw.g.res[0] = pack_byte_t(vg0.x, vg0.y, vg0.z, vg0.w, t);
                        raw.g8.res[0] = pack_byte_t(vg80.x, vg80.y, vg80.z, vg80.w, t);
                    }
                    if (half != 0) {
                        const uint4 vg1 = *reinterpret_cast<const uint4 *>(rg + 16);
                        const uint4 vg81 = *reinterpret_cast<const uint4 *>(rg8 + 16);
                        raw.g.res[1] = pack_byte_t(vg1.x, vg1.y, vg1.z, vg1.w, t);
                        raw.g8.res[1] = pack_byte_t(vg81.x, vg81.y, vg81.z, vg81.w, t);
                    }
                }
            }
        }
        raw.t = t;
        return raw;
    }
};

// Carried hierarchical coefficients K (`CarriedHier`) of grid code planes P
// whose entries carry their codes past their whole bytes, in the high plane
// (`GridPlanes::carried`; `mma16` rows of such a representation are planes,
// not records): a group's code from its entries' high bits, under its
// factor group's factors (the supers plane). The GEMV's block holds rows g
// and g + 8's high words of a factor group's k-blocks; the GEMM stages the
// factors' word and reads the codes from the k-block's staged high bits.
template <class K, class P> struct CarriedPlanes : K {
    static_assert(IsCarried<K>::value, "carried coefficients");
    static constexpr int ENTRIES = K::GROUP / 8;
    static_assert(K::WIDTH <= (u32)ENTRIES, "a group's entries carry its code, one bit each");
    struct Block {
        u32 high[2][K::KBLOCKS];
        float2 factor[2];
    };
    struct SuperBlock {
        u32 high[2][K::KBLOCKS];
        typename TileFactors<K::FACTOR_BYTES>::Raw factor;
    };
    template <class W> __device__ static __forceinline__ const u8 *sb_base(const W &w, u64 tile, u64 sb) {
        return w.base + tile * 16 * w.stride + w.supers * 16 + sb * 16 * K::FACTOR_BYTES;
    }
    template <class W>
    __device__ static __forceinline__ SuperBlock block(const W &w, u64 tile, u64 superblock, u32 lane) {
        SuperBlock sb;
        sb.factor = TileFactors<K::FACTOR_BYTES>::fetch(sb_base(w, tile, superblock), lane);
        const u32 g = lane / 4;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int q = 0; q < K::KBLOCKS; ++q)
                sb.high[r][q] = P::high_word(w, tile, K::KBLOCKS * superblock + q, g + 8u * (u32)r);
        return sb;
    }
    template <class W>
    __device__ static __forceinline__ Block unpack_block(const W &, const SuperBlock &sb, u64, u64, u32 lane) {
        u32 raw[2][1];
        TileFactors<K::FACTOR_BYTES>::unpack(sb.factor, lane, raw);
        Block blk;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            blk.factor[r] = K::factors(raw[r][0]);
#pragma unroll
            for (int q = 0; q < K::KBLOCKS; ++q)
                blk.high[r][q] = sb.high[r][q];
        }
        return blk;
    }
    template <class W> __device__ static __forceinline__ Block block_rows(const W &w, u64 a, u64 b, u64 superblock) {
        Block blk;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const u64 row = r == 0 ? a : b;
            const u8 *p = sb_base(w, row / 16, superblock) + record_factor_place((u32)(row % 16)) * K::FACTOR_BYTES;
            blk.factor[r] = K::factors(K::factor_word(p, 0));
#pragma unroll
            for (int q = 0; q < K::KBLOCKS; ++q)
                blk.high[r][q] = P::high_word(w, row / 16, K::KBLOCKS * superblock + q, (u32)(row % 16));
        }
        return blk;
    }
    __device__ static __forceinline__ void form(u32 high, int group, float2 factor, float &scale, float &bias) {
        const u32 codes[1] = {P::template carried<K::CARRIED, K::WIDTH>(high, group * ENTRIES)};
        K::template form<1>(codes, 0, factor, scale, bias);
    }
    template <class W>
    __device__ static __forceinline__ void coefficients(const W &, const Block &block, int q,
                                                        Coefficients<K::GROUPS> &c) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int group = 0; group < K::GROUPS; ++group)
                form(block.high[r][q], group, block.factor[r], c.scale[r][group], c.bias[r][group]);
    }
    template <class W>
    __device__ static __forceinline__ void coefficient(const W &w, u64 row, u64 kblock, int group, float &scale,
                                                       float &bias) {
        const u8 *p =
            sb_base(w, row / 16, kblock / K::KBLOCKS) + record_factor_place((u32)(row % 16)) * K::FACTOR_BYTES;
        const float2 factor = K::factors(K::factor_word(p, 0));
        form(P::high_word(w, row / 16, kblock, (u32)(row % 16)), group, factor, scale, bias);
    }
    // GEMM staging: the aligned word holding the factor group's factors.
    static constexpr int SUPER_WORDS = 1;
    template <class W> __device__ static __forceinline__ const u8 *super_word(const W &w, u64 row, u64 superblock, int) {
        const u32 off = (record_factor_place((u32)(row % 16)) * K::FACTOR_BYTES) & ~3u;
        return sb_base(w, row / 16, superblock) + off;
    }
    __host__ __device__ static constexpr int word_kblock(int) { return 0; }
    __device__ static __forceinline__ void staged_coefficient(const u32 *words, const u8 *codes, u32 r, u64 kblock,
                                                              int group, float &scale, float &bias) {
        const u32 phase = (K::FACTOR_BYTES % 4 != 0 && r >= 8u) ? 2u : 0u;
        const float2 factor = K::factors(words[0] >> (8u * phase));
        form(P::staged_high_word(codes, r), group, factor, scale, bias);
    }
};

// Helpers to query carried bit and per-row factor bytes across `CarriedHier`
// (`iq2xxs`) and `Hier` (`iq1m`, `iq2xs`) without requiring `CARRIED` or
// `field_bytes()` on the other.
template <class K, bool = IsCarried<K>::value> struct CarriedBitOf {
    static constexpr u32 value = 0u;
};
template <class K> struct CarriedBitOf<K, true> {
    static constexpr u32 value = K::CARRIED;
};
template <class K, bool = IsCarried<K>::value> struct RecordFactorBytesOf {
    static constexpr u32 value = (u32)(K::field_bytes() + K::FACTOR_BYTES);
};
template <class K> struct RecordFactorBytesOf<K, true> {
    static constexpr u32 value = (u32)K::FACTOR_BYTES;
};

// Spread 4 nibbles in bits 0..15 to even nibbles (bits 0..3, 8..11, 16..19, 24..27).
__device__ __forceinline__ u32 spread_nibbles(u32 x) {
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}

// Grid codes packed as superblock records in `mma16` (`PackedRowLayout::record_byte`):
// - `iq2xxs` (`CARRIED_COEFFS`, `GROUP == 32`, 16-bit entries, 1024 B entries + 32 B factors)
// - `iq2xs`  (`!CARRIED_COEFFS`, `GROUP == 16`, 16-bit entries, 1024 B entries + 192 B factors)
// - `iq1m`   (`!CARRIED_COEFFS`, `GROUP == 16`, 12-bit entries, 768 B entries [512 B low + 256 B high] + 128 B factors)
template <class G, class K> struct Records {
    typedef typename G::points Pts;
    typedef typename K::local L;
    static constexpr bool CARRIED_COEFFS = IsCarried<K>::value;
    static constexpr u32 CARRIED = CarriedBitOf<K>::value;
    static constexpr bool COMPACT12 = (G::entries::BYTES == 1 && G::high_bits() == 4);
    static_assert(Pts::LANES == 8 && !K::BIAS, "records hold 8-value points without bias");
    static_assert((CARRIED_COEFFS && G::WORDS == 4 && K::GROUP == 32 && K::WIDTH == 4 && K::FACTOR_BYTES == 2) ||
                      (!CARRIED_COEFFS && K::GROUP == 16 &&
                       ((G::entries::BYTES == 2 && G::high_bits() == 0) || COMPACT12)),
                  "records hold carried group-32 16-bit entries or explicit group-16 12/16-bit entries");
    const u8 *base;
    u64 stride;
    // Offset within a tile of its factors, past every group's entries.
    u64 factors;

    static constexpr int GROUP = K::GROUP;
    static constexpr int GROUPS = K::GROUPS;
    static constexpr bool BIAS = K::BIAS;
    static constexpr bool DENSE = false;
    static constexpr bool SCALED_GEMM = true;
    // The GEMV reads the weight as records (`projection::gemv_records_group`).
    static constexpr bool GEMV_RECORDS = true;
    // Bytes of one group's entries and of its factors.
    static constexpr u64 ENTRIES = COMPACT12 ? 768 : 1024;
    static constexpr u32 ROW_FACTOR_BYTES = RecordFactorBytesOf<K>::value;
    static constexpr u64 FACTORS = 16ull * ROW_FACTOR_BYTES;

    // Where tile `tile`'s records begin: every group's entries, then its
    // factors (`factors`), each row's at its place within the tile.
    __device__ __forceinline__ const u8 *tile_base(u64 tile) const { return base + tile * 16 * stride; }
    // The records with their tiles renumbered from `tile` (`Packed::at_tile`):
    // a row within a tile stays the layout's to place (`chunk_source`,
    // `super_word`), not at a multiple of the row stride.
    __device__ __forceinline__ Records at_tile(u64 tile) const {
        Records at = *this;
        at.base = tile_base(tile);
        return at;
    }
    __device__ __forceinline__ const u8 *entries_at(u64 tile, u64 superblock) const {
        return tile_base(tile) + superblock * ENTRIES;
    }
    __device__ __forceinline__ const u8 *factors_at(u64 tile, u64 superblock) const {
        return tile_base(tile) + factors + superblock * FACTORS;
    }

    // ---- GEMV in records (`gemv_records_group`).
    struct RecordCarried {
        u32 w[8];
        u32 factors;
    };
    struct Record16 {
        u32 w[8];
        uint2 f;
    };
    struct Record12 {
        u32 lo[4];
        u32 hi[2];
        u32 factors;
    };
    typedef typename Select<CARRIED_COEFFS, RecordCarried, typename Select<COMPACT12, Record12, Record16>::type>::type
        Record;

    __device__ __forceinline__ Record record(u64 tile, u64 superblock, u32 lane) const {
        const u8 *at = entries_at(tile, superblock);
        Record rec;
        if constexpr (CARRIED_COEFFS) {
            const uint4 low = seismic_ld_nc_na_v4(at + 16 * lane), high = seismic_ld_nc_na_v4(at + 512 + 16 * lane);
            rec.w[0] = low.x, rec.w[1] = low.y, rec.w[2] = low.z, rec.w[3] = low.w;
            rec.w[4] = high.x, rec.w[5] = high.y, rec.w[6] = high.z, rec.w[7] = high.w;
            rec.factors = seismic_ld_nc_u32(factors_at(tile, superblock) + 4 * (lane / 4));
        } else if constexpr (COMPACT12) {
            const uint4 lo = seismic_ld_nc_na_v4(at + 16 * lane);
            const uint2 hi = seismic_ld_nc_na_v2(at + 512 + 8 * lane);
            rec.lo[0] = lo.x, rec.lo[1] = lo.y, rec.lo[2] = lo.z, rec.lo[3] = lo.w;
            rec.hi[0] = hi.x, rec.hi[1] = hi.y;
            rec.factors = seismic_ld_nc_u32(factors_at(tile, superblock) + 4 * lane);
        } else {
            const uint4 low = seismic_ld_nc_na_v4(at + 16 * lane), high = seismic_ld_nc_na_v4(at + 512 + 16 * lane);
            rec.w[0] = low.x, rec.w[1] = low.y, rec.w[2] = low.z, rec.w[3] = low.w;
            rec.w[4] = high.x, rec.w[5] = high.y, rec.w[6] = high.z, rec.w[7] = high.w;
            const u32 g = lane / 4, t = lane % 4;
            rec.f = t < 3 ? seismic_ld_nc_v2(factors_at(tile, superblock) + 24 * g + 8 * t) : make_uint2(0u, 0u);
        }
        return rec;
    }

    // Rows a and b as the lane's rows g and g + 8.
    __device__ __forceinline__ Record record_rows(u64 a, u64 b, u64 superblock, u32 t) const {
        const Record x = record(a / 16, superblock, row_lane(a, t)), y = record(b / 16, superblock, row_lane(b, t));
        const u32 ua = row_half(a), ub = row_half(b);
        Record rows;
        if constexpr (CARRIED_COEFFS) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                rows.w[2 * q] = ua != 0 ? x.w[2 * q + 1] : x.w[2 * q];
                rows.w[2 * q + 1] = ub != 0 ? y.w[2 * q + 1] : y.w[2 * q];
            }
            rows.factors = ((ua != 0 ? x.factors >> 16 : x.factors) & 0xFFFFu) |
                           (ub != 0 ? y.factors & 0xFFFF0000u : y.factors << 16);
        } else if constexpr (COMPACT12) {
            rows.lo[0] = ua != 0 ? x.lo[1] : x.lo[0];
            rows.lo[1] = ub != 0 ? y.lo[1] : y.lo[0];
            rows.lo[2] = ua != 0 ? x.lo[3] : x.lo[2];
            rows.lo[3] = ub != 0 ? y.lo[3] : y.lo[2];
            rows.hi[0] = ((ua != 0 ? x.hi[0] >> 16 : x.hi[0]) & 0xFFFFu) |
                         (ub != 0 ? y.hi[0] & 0xFFFF0000u : y.hi[0] << 16);
            rows.hi[1] = ((ua != 0 ? x.hi[1] >> 16 : x.hi[1]) & 0xFFFFu) |
                         (ub != 0 ? y.hi[1] & 0xFFFF0000u : y.hi[1] << 16);
            const u8 *fa = factors_at(a / 16, superblock) + record_factor_place((u32)(a % 16)) * 8;
            const u8 *fb = factors_at(b / 16, superblock) + record_factor_place((u32)(b % 16)) * 8;
            rows.factors = seismic_ld_nc_u32((t < 2 ? fa : fb) + 4 * (t % 2));
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                rows.w[2 * q] = ua != 0 ? x.w[2 * q + 1] : x.w[2 * q];
                rows.w[2 * q + 1] = ub != 0 ? y.w[2 * q + 1] : y.w[2 * q];
            }
            const u8 *fa = factors_at(a / 16, superblock) + record_factor_place((u32)(a % 16)) * 12;
            const u8 *fb = factors_at(b / 16, superblock) + record_factor_place((u32)(b % 16)) * 12;
            if (t == 0)
                rows.f = make_uint2(seismic_ld_nc_u32(fa), seismic_ld_nc_u32(fa + 4));
            else if (t == 1)
                rows.f = make_uint2(seismic_ld_nc_u32(fa + 8), seismic_ld_nc_u32(fb));
            else if (t == 2)
                rows.f = make_uint2(seismic_ld_nc_u32(fb + 4), seismic_ld_nc_u32(fb + 8));
            else
                rows.f = make_uint2(0u, 0u);
        }
        return rows;
    }

    // Per-k-block entry preparation for GROUP == 16 records GEMV.
    struct Kblock16 {
        u32 g01, g23, g8_01, g8_23;
    };
    struct Kblock12 {
        u32 lo_g, lo_g8, hi;
    };
    typedef typename Select<COMPACT12, Kblock12, Kblock16>::type KblockEntries;

    __device__ static __forceinline__ KblockEntries kblock_entries(const Record &rec, int q, u32 lane) {
        if constexpr (COMPACT12) {
            const u32 src_lo = (lane & ~1u) | (u32)(q / 2);
            const u32 src_hi = (lane & ~3u) + (u32)q;
            const u32 lo_g = seismic_shfl_idx_u32(rec.lo[2 * (q % 2)], src_lo);
            const u32 lo_g8 = seismic_shfl_idx_u32(rec.lo[2 * (q % 2) + 1], src_lo);
            const u32 hi0 = seismic_shfl_idx_u32(rec.hi[0], src_hi);
            const u32 hi1 = seismic_shfl_idx_u32(rec.hi[1], src_hi);
            return Kblock12{lo_g, lo_g8, (lane % 4) < 2 ? hi0 : hi1};
        } else {
            const u32 w0 = rec.w[2 * q], w1 = rec.w[2 * q + 1];
            const u32 o0 = seismic_shfl_xor_u32(w0, 1);
            const u32 o1 = seismic_shfl_xor_u32(w1, 1);
            const bool odd = (lane & 1u) != 0u;
            return Kblock16{odd ? o0 : w0, odd ? w0 : o0, odd ? o1 : w1, odd ? w1 : o1};
        }
    }
    __device__ static __forceinline__ void group_entries(const KblockEntries &kb, int group, u32 &e_g, u32 &e_g8) {
        if constexpr (COMPACT12) {
            e_g = ((kb.lo_g >> (8 * group)) & 0xFFu) | (((kb.hi >> (4 * group)) & 0xFu) << 8);
            e_g8 = ((kb.lo_g8 >> (8 * group)) & 0xFFu) | (((kb.hi >> (16 + 4 * group)) & 0xFu) << 8);
        } else {
            const u32 shift = 16u * (u32)(group & 1);
            e_g = ((group < 2 ? kb.g01 : kb.g23) >> shift) & 0xFFFFu;
            e_g8 = ((group < 2 ? kb.g8_01 : kb.g8_23) >> shift) & 0xFFFFu;
        }
    }

    // The scales of the record's groups of the lane's rows.
    struct ScalesCarried {
        u32 codes[2];
        float d[2];
        __device__ __forceinline__ float operator()(int r, int n) const {
            const u32 code = (codes[r] >> (4 * (n / 2 + 4 * (n % 2)))) & 15u;
            return d[r] * L::value(code);
        }
    };
    struct ScalesHier {
        u32 codes[2][2];
        float d[2];
        __device__ __forceinline__ float operator()(int r, int n) const {
            if constexpr (COMPACT12) {
                return d[r] * L::value(bits_of<3>(codes[r], 3u * (u32)n));
            } else {
                const u32 code = (codes[r][n / 8] >> (4 * (n % 8))) & 15u;
                return d[r] * L::value(code);
            }
        }
    };
    typedef typename Select<CARRIED_COEFFS, ScalesCarried, ScalesHier>::type Scales;

    __device__ static __forceinline__ Scales scales(const Record &rec, u32 t) {
        Scales sc;
        if constexpr (CARRIED_COEFFS) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                u32 codes = 0u;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    codes |= ((rec.w[2 * q + r] >> CARRIED) & 0x00010001u) << (4 * q);
                codes <<= t;
                codes |= seismic_shfl_xor_u32(codes, 1);
                codes |= seismic_shfl_xor_u32(codes, 2);
                sc.codes[r] = codes;
                sc.d[r] = K::factors(rec.factors >> (16 * r)).x;
            }
        } else if constexpr (COMPACT12) {
            const u32 quad = (threadIdx.x % 32) & ~3u;
            const u32 w0 = seismic_shfl_idx_u32(rec.factors, quad + 0u);
            const u32 w1 = seismic_shfl_idx_u32(rec.factors, quad + 1u);
            const u32 w2 = seismic_shfl_idx_u32(rec.factors, quad + 2u);
            const u32 w3 = seismic_shfl_idx_u32(rec.factors, quad + 3u);
            sc.codes[0][0] = w0, sc.codes[0][1] = w1;
            sc.codes[1][0] = w2, sc.codes[1][1] = w3;
            sc.d[0] = K::factors(w1 >> 16).x;
            sc.d[1] = K::factors(w3 >> 16).x;
        } else {
            const u32 quad = (threadIdx.x % 32) & ~3u;
            sc.codes[0][0] = seismic_shfl_idx_u32(rec.f.x, quad + 0u);
            sc.codes[0][1] = seismic_shfl_idx_u32(rec.f.y, quad + 0u);
            sc.d[0] = K::factors(seismic_shfl_idx_u32(rec.f.x, quad + 1u)).x;
            sc.codes[1][0] = seismic_shfl_idx_u32(rec.f.y, quad + 1u);
            sc.codes[1][1] = seismic_shfl_idx_u32(rec.f.x, quad + 2u);
            sc.d[1] = K::factors(seismic_shfl_idx_u32(rec.f.y, quad + 2u)).x;
        }
        return sc;
    }

    // Shared-memory point table:
    // - magnitude grids (`iq2xxs` 1 KiB, `iq2xs` 2 KiB): 8 × 4-bit magnitude codes per point (`u32`)
    // - trit grid (`iq1m` 4 KiB): 8 × 2-bit `(trit + 1)` codes per point (`u16`)
    struct Table {
        typename Select<G::magnitudes(), u32, u16>::type points[Pts::MASK + 1];
    };
    // The magnitude codes of a point word's four lanes, lane i at nibble i.
    __device__ static __forceinline__ u32 magnitude_codes(u32 magnitudes) {
        const u32 c = (magnitudes >> grids::magnitudes<Pts::GRID>::SHIFT) & 0x03030303u;
        return (c & 0xFu) | ((c >> 4) & 0xF0u) | ((c >> 8) & 0xF00u) | ((c >> 12) & 0xF000u);
    }
    __device__ static __forceinline__ void form_table(Table &table, u32 thread, u32 threads) {
        for (u32 i = thread; i <= Pts::MASK; i += threads) {
            const uint2 point = Pts::template point<GlobalPoints>(i);
            if constexpr (G::magnitudes()) {
                table.points[i] = magnitude_codes(point.x) | (magnitude_codes(point.y) << 16);
            } else {
                const u32 c0 = __vadd4(point.x, 0x01010101u);
                const u32 c1 = __vadd4(point.y, 0x01010101u);
                const u32 lo = (c0 & 3u) | ((c0 >> 6) & 0xCu) | ((c0 >> 12) & 0x30u) | ((c0 >> 18) & 0xC0u);
                const u32 hi = (c1 & 3u) | ((c1 >> 6) & 0xCu) | ((c1 >> 12) & 0x30u) | ((c1 >> 18) & 0xC0u);
                table.points[i] = u16(lo | (hi << 8));
            }
        }
    }
    // All four operand pairs (values 2j, 2j + 1 in a[j]) of `entry` (group 32).
    template <class O> __device__ static __forceinline__ void operands(const Table &table, u32 entry, u32 (&a)[4]);
    // One half (values 4h..4h+3 in `low`, `high`) of `entry` (group 16).
    template <class O>
    __device__ static __forceinline__ void operands_half(const Table &table, u32 entry, int h, u32 &low, u32 &high);

    // ---- GEMV in fragment order (`gemv_mma_group`, a pair with another
    // representation or INT8 GEMV): the k-block's entries of rows g and g + 8
    // gathered from the quad, and the record's scales.
    typedef typename GridPlanes<G>::Raw Raw;
    typedef Record Super;
    __device__ __forceinline__ Super fetch_superblock(u64 tile, u64 superblock, u64, u32 lane) const {
        return record(tile, superblock, lane);
    }
    // Rows g, g + 8 of k-block q (warp-collective).
    __device__ __forceinline__ Raw raw(const Super &super, int q, u32 lane) const {
        Raw raw;
        const u32 quad = lane & ~3u;
        if constexpr (COMPACT12) {
            const u32 src0 = quad + (u32)(q / 2);
            const u32 src1 = quad + 2u + (u32)(q / 2);
            const u32 hi0 = seismic_shfl_idx_u32(super.hi[0], quad + (u32)q);
            const u32 hi1 = seismic_shfl_idx_u32(super.hi[1], quad + (u32)q);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const u32 lo0 = seismic_shfl_idx_u32(super.lo[2 * (q % 2) + r], src0);
                const u32 lo1 = seismic_shfl_idx_u32(super.lo[2 * (q % 2) + r], src1);
                u32 *row = r == 0 ? raw.g : raw.g8;
                row[0] = prmt(lo0, lo1, 0x5140u);
                row[1] = prmt(lo0, lo1, 0x7362u);
                row[2] = spread_nibbles((hi0 >> (16 * r)) & 0xFFFFu) |
                         (spread_nibbles((hi1 >> (16 * r)) & 0xFFFFu) << 4);
            }
        } else {
            u32 e[2][4];
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    e[r][j] = seismic_shfl_idx_u32(super.w[2 * q + r], quad + (u32)j);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                u32 *row = r == 0 ? raw.g : raw.g8;
                if constexpr (GROUP == 32) {
                    row[0] = prmt(e[r][0], e[r][1], 0x5410u);
                    row[1] = prmt(e[r][2], e[r][3], 0x5410u);
                    row[2] = prmt(e[r][0], e[r][1], 0x7632u);
                    row[3] = prmt(e[r][2], e[r][3], 0x7632u);
                } else {
                    row[0] = prmt(e[r][0], e[r][2], 0x5410u);
                    row[1] = prmt(e[r][0], e[r][2], 0x7632u);
                    row[2] = prmt(e[r][1], e[r][3], 0x5410u);
                    row[3] = prmt(e[r][1], e[r][3], 0x7632u);
                }
            }
        }
        raw.t = lane % 4;
        return raw;
    }
    struct Block {
        float scale[2][4 * GROUPS];
    };
    __device__ __forceinline__ Block block(u64 tile, u64 superblock, u32 lane) const {
        const Scales scale = scales(record(tile, superblock, lane), lane % 4);
        Block blk;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int n = 0; n < 4 * GROUPS; ++n)
                blk.scale[r][n] = scale(r, n);
        return blk;
    }
    __device__ __forceinline__ void coefficients(const Block &blk, int q, Coefficients<GROUPS> &c) const {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int group = 0; group < GROUPS; ++group)
                c.scale[r][group] = blk.scale[r][GROUPS * q + group];
    }
    template <class O, class Src = GlobalPoints>
    __device__ __forceinline__ void decode(const Raw &raw, int step, u32 (&a)[4]) const {
        Twos::template decode<O, GridPlanes<G>, Src>(raw, step, a);
    }
    // The int8 MMA's registers of k-block half h, in entry order
    // (`GridPlanes::s8_half`) or slot order (`Packed::s8_half`), the GEMM's
    // as `s8_gemm_entries` derives it.
    static constexpr bool S8_ENTRIES = true;
    static constexpr bool S8_GEMM_ENTRIES = s8_gemm_entries<GridPlanes<G>, GROUP>();
    static constexpr bool TRELLIS_SHARED = false;
    static constexpr bool HAS_RESIDUAL = false;
    template <class Src = GlobalPoints, bool ENTRIES = S8_ENTRIES>
    __device__ __forceinline__ void s8_half(const Raw &raw, int h, u32 (&a)[4]) const {
        if constexpr (ENTRIES) {
            GridPlanes<G>::template s8_half<Src>(raw, h, a);
        } else {
            const S8Pair first = Twos::template s8<GridPlanes<G>>(raw, 2 * h),
                         second = Twos::template s8<GridPlanes<G>>(raw, 2 * h + 1);
            a[0] = first.row_g, a[1] = first.row_g8, a[2] = second.row_g, a[3] = second.row_g8;
        }
    }

    // ---- GEMM: 8-byte chunks per k-block (32 chunks for 16b, 24 for 12b).
    static constexpr int CHUNKS = COMPACT12 ? 24 : 32;
    static constexpr int CHUNK_BYTES = 8;
    __device__ __forceinline__ const u8 *chunk_source(u64 tile, u64 kblock, u32 chunk) const {
        if constexpr (COMPACT12) {
            const u64 sb = kblock / 4;
            const u32 q = (u32)(kblock % 4);
            if (chunk < 16) {
                const u32 g = chunk / 2, par = chunk % 2;
                const u32 lane = 4 * g + 2 * par + q / 2;
                return entries_at(tile, sb) + lane * 16 + (q % 2) * 8;
            }
            const u32 g = chunk - 16;
            return entries_at(tile, sb) + 512 + (4 * g + q) * 8;
        } else {
            return entries_at(tile, kblock / 4) + kblock % 4 / 2 * 512 + chunk * 16 + kblock % 2 * 8;
        }
    }
    __device__ __forceinline__ Raw from_shared(const u8 *staged, u32 lane) const {
        Raw raw;
        if constexpr (COMPACT12) {
            const u32 g = lane / 4;
            const uint4 lo = *reinterpret_cast<const uint4 *>(staged + 16 * g);
            const uint2 hi = *reinterpret_cast<const uint2 *>(staged + 128 + 8 * g);
            raw.g[0] = prmt(lo.x, lo.z, 0x5140u);
            raw.g[1] = prmt(lo.x, lo.z, 0x7362u);
            raw.g[2] = spread_nibbles(hi.x & 0xFFFFu) | (spread_nibbles(hi.y & 0xFFFFu) << 4);
            raw.g8[0] = prmt(lo.y, lo.w, 0x5140u);
            raw.g8[1] = prmt(lo.y, lo.w, 0x7362u);
            raw.g8[2] = spread_nibbles(hi.x >> 16) | (spread_nibbles(hi.y >> 16) << 4);
        } else {
            // Lanes 4g .. 4g + 3's staged bytes.
            const uint4 low = *reinterpret_cast<const uint4 *>(staged + 32 * (lane / 4));
            const uint4 high = *reinterpret_cast<const uint4 *>(staged + 32 * (lane / 4) + 16);
            const uint2 e[4] = {make_uint2(low.x, low.y), make_uint2(low.z, low.w), make_uint2(high.x, high.y),
                                make_uint2(high.z, high.w)};
            if constexpr (GROUP == 32) {
                raw.g[0] = prmt(e[0].x, e[1].x, 0x5410u), raw.g[1] = prmt(e[2].x, e[3].x, 0x5410u);
                raw.g[2] = prmt(e[0].x, e[1].x, 0x7632u), raw.g[3] = prmt(e[2].x, e[3].x, 0x7632u);
                raw.g8[0] = prmt(e[0].y, e[1].y, 0x5410u), raw.g8[1] = prmt(e[2].y, e[3].y, 0x5410u);
                raw.g8[2] = prmt(e[0].y, e[1].y, 0x7632u), raw.g8[3] = prmt(e[2].y, e[3].y, 0x7632u);
            } else {
                raw.g[0] = prmt(e[0].x, e[2].x, 0x5410u), raw.g[1] = prmt(e[0].x, e[2].x, 0x7632u);
                raw.g[2] = prmt(e[1].x, e[3].x, 0x5410u), raw.g[3] = prmt(e[1].x, e[3].x, 0x7632u);
                raw.g8[0] = prmt(e[0].y, e[2].y, 0x5410u), raw.g8[1] = prmt(e[0].y, e[2].y, 0x7632u);
                raw.g8[2] = prmt(e[1].y, e[3].y, 0x5410u), raw.g8[3] = prmt(e[1].y, e[3].y, 0x7632u);
            }
        }
        raw.t = lane % 4;
        return raw;
    }
    // A row's staged factor words per superblock: 1 (iq2xxs), 2 (iq1m), 3 (iq2xs).
    static constexpr int SUPER_WORDS = CARRIED_COEFFS ? 1 : (int)(ROW_FACTOR_BYTES / 4);
    __device__ __forceinline__ const u8 *super_word(u64 row, u64 superblock, int word) const {
        if constexpr (CARRIED_COEFFS) {
            return factors_at(row / 16, superblock) + 4 * (row % 8);
        } else {
            return factors_at(row / 16, superblock) + record_factor_place((u32)(row % 16)) * ROW_FACTOR_BYTES +
                   4 * (u32)word;
        }
    }
    __device__ static __forceinline__ int word_kblock(int) { return 0; }
    __device__ __forceinline__ void staged_coefficient(const u32 *words, const u8 *codes, u32 r, u64 kblock, int group,
                                                       float &scale, float &bias) const {
        if constexpr (CARRIED_COEFFS) {
            const uint4 low = *reinterpret_cast<const uint4 *>(codes + 32 * (r % 8));
            const uint4 high = *reinterpret_cast<const uint4 *>(codes + 32 * (r % 8) + 16);
            const u32 half = r / 8, shift = CARRIED + 16 * group;
            const u32 code = (((half ? low.y : low.x) >> shift) & 1u) | ((((half ? low.w : low.z) >> shift) & 1u) << 1) |
                             ((((half ? high.y : high.x) >> shift) & 1u) << 2) |
                             ((((half ? high.w : high.z) >> shift) & 1u) << 3);
            scale = K::factors(words[0] >> (16 * (r / 8))).x * L::value(code);
        } else if constexpr (COMPACT12) {
            const u32 g = (u32)(kblock % 4) * 4u + (u32)group;
            const u32 w[2] = {words[0], words[1]};
            const u32 code = bits_of<3>(w, 3u * g);
            scale = K::factors(words[1] >> 16).x * L::value(code);
        } else {
            const u32 g = (u32)(kblock % 4) * 4u + (u32)group;
            const u32 code = (words[g / 8] >> (4 * (g % 8))) & 15u;
            scale = K::factors(words[2]).x * L::value(code);
        }
        bias = 0.0f;
    }

    // ---- One row's values (`row_values16`), read by a lane alone.
    __device__ __forceinline__ u32 entry_word(u64 tile, u64 kblock, u32 lane, u32 r) const {
        return seismic_ld_nc_u32(entries_at(tile, kblock / 4) + kblock % 4 / 2 * 512 + 16 * lane +
                                 4 * (kblock % 2 * 2 + r));
    }
    __device__ __forceinline__ Raw fetch(u64 tile, u64 kblock, u32 lane) const {
        Raw raw;
        if constexpr (COMPACT12) {
            const u64 sb = kblock / 4;
            const u32 q = (u32)(kblock % 4), g = lane / 4;
            const u8 *at = entries_at(tile, sb);
            const u32 l0 = 4 * g + q / 2, l1 = 4 * g + 2 + q / 2;
            const u32 lo0_g = seismic_ld_nc_u32(at + l0 * 16 + (q % 2) * 8);
            const u32 lo0_g8 = seismic_ld_nc_u32(at + l0 * 16 + (q % 2) * 8 + 4);
            const u32 lo1_g = seismic_ld_nc_u32(at + l1 * 16 + (q % 2) * 8);
            const u32 lo1_g8 = seismic_ld_nc_u32(at + l1 * 16 + (q % 2) * 8 + 4);
            const uint2 hi = seismic_ld_nc_v2(at + 512 + (4 * g + q) * 8);
            raw.g[0] = prmt(lo0_g, lo1_g, 0x5140u);
            raw.g[1] = prmt(lo0_g, lo1_g, 0x7362u);
            raw.g[2] = spread_nibbles(hi.x & 0xFFFFu) | (spread_nibbles(hi.y & 0xFFFFu) << 4);
            raw.g8[0] = prmt(lo0_g8, lo1_g8, 0x5140u);
            raw.g8[1] = prmt(lo0_g8, lo1_g8, 0x7362u);
            raw.g8[2] = spread_nibbles(hi.x >> 16) | (spread_nibbles(hi.y >> 16) << 4);
        } else {
            const u32 quad = lane & ~3u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                u32 e[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    e[j] = entry_word(tile, kblock, quad + (u32)j, (u32)r);
                u32 *row = r == 0 ? raw.g : raw.g8;
                if constexpr (GROUP == 32) {
                    row[0] = prmt(e[0], e[1], 0x5410u);
                    row[1] = prmt(e[2], e[3], 0x5410u);
                    row[2] = prmt(e[0], e[1], 0x7632u);
                    row[3] = prmt(e[2], e[3], 0x7632u);
                } else {
                    row[0] = prmt(e[0], e[2], 0x5410u);
                    row[1] = prmt(e[0], e[2], 0x7632u);
                    row[2] = prmt(e[1], e[3], 0x5410u);
                    row[3] = prmt(e[1], e[3], 0x7632u);
                }
            }
        }
        raw.t = lane % 4;
        return raw;
    }
    __device__ __forceinline__ void coefficient(u64 row, u64 kblock, int group, float &scale, float &bias) const {
        const u64 tile = row / 16;
        if constexpr (CARRIED_COEFFS) {
            const u32 g = (u32)(row % 8), r = (u32)(row % 16 / 8);
            u32 s = 0;
#pragma unroll
            for (u32 j = 0; j < 4; ++j)
                s |= ((entry_word(tile, kblock, 4 * g + j, r) >> (CARRIED + 16 * group)) & 1u) << j;
            const u32 d = seismic_ld_nc_u32(factors_at(tile, kblock / 4) + 4 * g);
            scale = K::factors(d >> (16 * r)).x * L::value(s);
        } else if constexpr (COMPACT12) {
            const u8 *f = factors_at(tile, kblock / 4) + record_factor_place((u32)(row % 16)) * 8;
            const u32 w[2] = {seismic_ld_nc_u32(f), seismic_ld_nc_u32(f + 4)};
            const u32 g = (u32)(kblock % 4) * 4u + (u32)group;
            scale = K::factors(w[1] >> 16).x * L::value(bits_of<3>(w, 3u * g));
        } else {
            const u8 *f = factors_at(tile, kblock / 4) + record_factor_place((u32)(row % 16)) * 12;
            const u32 g = (u32)(kblock % 4) * 4u + (u32)group;
            const u32 sw = seismic_ld_nc_u32(f + 4 * (g / 8));
            const u32 d = seismic_ld_nc_u32(f + 8);
            scale = K::factors(d).x * L::value((sw >> (4 * (g % 8))) & 15u);
        }
        bias = 0.0f;
    }
    __device__ __forceinline__ u32 code(const Raw &raw, int step, u32 slot) const {
        return GridPlanes<G>::code(raw, step, slot);
    }
    __device__ static __forceinline__ float apply(u32 code, float scale, float bias) {
        return coded_value<Twos, BIAS>(code, scale, bias);
    }
};

// A records grid's magnitude operands per operand type O
// (`grids::magnitudes`): its operand bytes and the PRMT selector byte of each
// magnitude code's positive operand; bf16 negates by selector (sign bit i to
// bit 6 of the selector), f16 by the operand's sign bit.
template <u32 GRID, class O> struct GridOperands;
template <u32 GRID> struct GridOperands<GRID, OpBF16> : grids::magnitudes<GRID>::bf16 {
    static constexpr bool SIGNED_SELECTORS = true;
};
template <u32 GRID> struct GridOperands<GRID, OpF16> : grids::magnitudes<GRID>::f16 {
    static constexpr bool SIGNED_SELECTORS = false;
};

template <class G, class K>
template <class O>
__device__ __forceinline__ void Records<G, K>::operands(const Table &table, u32 entry, u32 (&a)[4]) {
    using P = GridOperands<Pts::GRID, O>;
    const u32 codes = table.points[entry & Pts::MASK];
    const u32 signs = G::signs(entry);
    // Selector bytes of values 0..3 and 4..7.
    u32 low = prmt(P::SELECTORS, 0u, codes), high = prmt(P::SELECTORS, 0u, codes >> 16);
    if constexpr (P::SIGNED_SELECTORS) {
        // Sign bit i to bit 6 of selector byte i % 4.
        low |= ((signs & 15u) * (0x00204081u << 6)) & 0x40404040u;
        high |= ((signs >> 4) * (0x00204081u << 6)) & 0x40404040u;
    }
    a[0] = prmt(P::LOW, P::HIGH, low);
    a[1] = prmt(P::LOW, P::HIGH, low >> 16);
    a[2] = prmt(P::LOW, P::HIGH, high);
    a[3] = prmt(P::LOW, P::HIGH, high >> 16);
    if constexpr (!P::SIGNED_SELECTORS) {
        // Sign bits 2j, 2j + 1 to bits 15, 31 of pair j.
#pragma unroll
        for (int j = 0; j < 4; ++j)
            a[j] ^= (((signs >> (2 * j)) & 1u) << 15) | (((signs >> (2 * j + 1)) & 1u) << 31);
    }
}

template <class G, class K>
template <class O>
__device__ __forceinline__ void Records<G, K>::operands_half(const Table &table, u32 entry, int h, u32 &low,
                                                             u32 &high) {
    if constexpr (G::magnitudes()) {
        using P = GridOperands<Pts::GRID, O>;
        const u32 codes = table.points[entry & Pts::MASK];
        const u32 signs = G::signs(entry);
        u32 sel = prmt(P::SELECTORS, 0u, h ? (codes >> 16) : codes);
        if constexpr (P::SIGNED_SELECTORS) {
            sel |= (((h ? (signs >> 4) : (signs & 15u)) * (0x00204081u << 6)) & 0x40404040u);
        }
        low = prmt(P::LOW, P::HIGH, sel);
        high = prmt(P::LOW, P::HIGH, sel >> 16);
        if constexpr (!P::SIGNED_SELECTORS) {
            const u32 hs = signs >> (4 * h);
            low ^= ((hs & 1u) << 15) | (((hs >> 1) & 1u) << 31);
            high ^= (((hs >> 2) & 1u) << 15) | (((hs >> 3) & 1u) << 31);
        }
    } else {
        // IQ1_M: 8 × 2-bit (trit + 1) in `u16`; half h is byte h.
        const u32 packed = (u32)table.points[entry & Pts::MASK] >> (8 * h);
        const u32 p01 = ((packed & 3u) | ((packed & 0xCu) << 6)) * 0x11u + 0x4040u;
        const u32 p23 = (((packed >> 4) & 3u) | (((packed >> 4) & 0xCu) << 6)) * 0x11u + 0x4040u;
        const bool d = ((entry >> G::delta_bit()) & 1u) != 0u;
        if constexpr (Same<O, OpBF16>::value) {
            const u32 lo_tbl = d ? 0x00E08010u : 0x001080E0u;
            const u32 hi_tbl = d ? 0x0040BFC1u : 0x00413FC0u;
            low = prmt(lo_tbl, hi_tbl, p01);
            high = prmt(lo_tbl, hi_tbl, p23);
        } else {
            const u32 lo_tbl = d ? 0x00000080u : 0x00800000u;
            const u32 hi_tbl = d ? 0x0047BCC8u : 0x00483CC7u;
            low = prmt(lo_tbl, hi_tbl, p01);
            high = prmt(lo_tbl, hi_tbl, p23);
        }
    }
}


// Dense weights of element E (row-major [rows, K], unpadded, row stride
// `stride` elements) in the decoder interface: the lane's fragment elements are
// loaded directly (rows past `rows` read as zero), and there is no scale or
// bias (one group of 32 codes with scale 1). An operand of E's own 16-bit
// type is exact; any other E is rounded to the operand type (as the GEMM
// rounds dequantized packed weights). The GEMM reads fragments from global
// memory rather than staging them (`DENSE`); 16-bit dense weights (BF16/F16)
// also admit the INT8 GEMM via on-the-fly per-32 symmetric s8 quantization.
template <class E> struct Dense {
    using Elem = E;
    const u8 *base;
    u64 stride;
    u64 rows;
    u64 col_stride = 1;

    __device__ __forceinline__ float ordered_at(u64 row, u64 col, u64 cols) const {
        return (row < rows && col < cols) ? element::at<E>(base, row * stride + col * col_stride) : 0.0f;
    }
    // Element `col` of row `row` (a gather's, <seismic/gather.cuh>).
    __device__ __forceinline__ float value(u64 row, u64 col) const {
        return element::at<E>(base, row * stride + col * col_stride);
    }

    static constexpr int GROUP = 32;
    static constexpr int GROUPS = 2;
    static constexpr bool BIAS = false;
    static constexpr bool DENSE = true;
    static constexpr bool SCALED_GEMM = false;
    static constexpr bool S8_GEMM_ENTRIES = true;
    static constexpr bool TRELLIS_SHARED = false;
    static constexpr bool HAS_RESIDUAL = false;
    static constexpr int WORDS = E::bytes / 2; // 32-bit words per fragment register
    // Fragment register i of k16 step s: elements (2 per register) in words
    // w[s][i][0..WORDS).
    struct Raw {
        u32 w[4][4][WORDS];
    };
    __device__ __forceinline__ Raw fetch(u64 tile, u64 kblock, u32 lane) const {
        return fetch_rows(tile * 16 + lane / 4, tile * 16 + lane / 4 + 8, kblock, lane % 4);
    }
    // Rows a and b as the lane's rows g and g + 8.
    __device__ __forceinline__ Raw fetch_rows(u64 a, u64 b, u64 kblock, u32 t) const {
        Raw raw;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const u64 row = half == 0 ? a : b;
            const bool valid = row < rows;
            const u8 *line = base + (valid ? row : 0) * stride * E::bytes;
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int upper = 0; upper < 2; ++upper) {
                    // Register half + 2 * upper: k = 16 s + 2 t (+ 8 when upper).
                    const u8 *at = line + (kblock * 64 + 16 * s + 2 * t + 8 * upper) * E::bytes;
#pragma unroll
                    for (int word = 0; word < WORDS; ++word)
                        raw.w[s][half + 2 * upper][word] =
                            valid ? seismic_ld_nc_u32(at + 4 * word) : 0u;
                }
        }
        return raw;
    }
    // GEMV: a superblock's k-blocks, fetched when the superblock is staged so
    // that its loads are in flight while the previous one computes.
    struct Super {
        Raw raw[4];
    };
    __device__ __forceinline__ Super fetch_superblock(u64 tile, u64 superblock, u64 kblocks, u32 lane) const {
        Super super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (4 * superblock + q < kblocks)
                super.raw[q] = fetch(tile, 4 * superblock + q, lane);
        return super;
    }
    __device__ __forceinline__ Raw raw(const Super &super, int q, u32) const { return super.raw[q]; }
    // GEMV in the permuted column order (`gemv_column`): lane (g, t) holds
    // k-block columns 16 t .. 16 t + 15 of rows g and g + 8, register
    // (s, half + 2 upper) the pair at 16 t + 4 s + 2 upper, so each row's 16
    // columns load as whole 16-byte vectors. A GEMV sums over k, so the
    // activations read the same columns and the product is unchanged.
    static constexpr bool GEMV_PERMUTED = true;
    __device__ __forceinline__ Super fetch_superblock_permuted(u64 tile, u64 superblock, u64 kblocks,
                                                               u32 lane) const {
        Super super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (4 * superblock + q < kblocks)
                super.raw[q] = fetch_rows_permuted(tile * 16 + lane / 4, tile * 16 + lane / 4 + 8, 4 * superblock + q,
                                                   lane % 4);
        return super;
    }
    // Rows a and b as the lane's rows g and g + 8, in the permuted order.
    __device__ __forceinline__ Raw fetch_rows_permuted(u64 a, u64 b, u64 kblock, u32 t) const {
        constexpr int VECTORS = E::bytes; // 16-byte vectors of a lane's 16 columns
        Raw raw;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const u64 row = half == 0 ? a : b;
            const bool valid = row < rows;
            const u8 *at = base + ((valid ? row : 0) * stride + kblock * 64 + 16 * t) * E::bytes;
            u32 words[4 * VECTORS];
#pragma unroll
            for (int v = 0; v < VECTORS; ++v) {
                const uint4 x = valid ? seismic_ld_nc_v4(at + 16 * v) : make_uint4(0u, 0u, 0u, 0u);
                words[4 * v] = x.x, words[4 * v + 1] = x.y, words[4 * v + 2] = x.z, words[4 * v + 3] = x.w;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int upper = 0; upper < 2; ++upper)
#pragma unroll
                    for (int word = 0; word < WORDS; ++word)
                        raw.w[s][half + 2 * upper][word] = words[(4 * s + 2 * upper) * E::bytes / 4 + word];
        }
        return raw;
    }
    // The two elements of register i, as F32.
    __device__ static __forceinline__ float2 pair(const Raw &raw, int step, int i) {
        if constexpr (E::bytes == 4)
            return make_float2(__uint_as_float(raw.w[step][i][0]), __uint_as_float(raw.w[step][i][1]));
        else
            return E::unpack2(raw.w[step][i][0]);
    }
    // (Dense values read no grid points: `Src` is the decoders' common signature.)
    template <class O, class = GlobalPoints>
    __device__ __forceinline__ void decode(const Raw &raw, int step, u32 (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (NativeOperand<O, E>::value) {
                a[i] = raw.w[step][i][0];
            } else {
                const float2 values = pair(raw, step, i);
                a[i] = O::pack(values.x, values.y);
            }
        }
    }
    // Convert four 16-bit dense fragment registers loaded directly from shared
    // memory (`ldmatrix.x4`) into operand `O` (a no-op when `E` is already `O`).
    template <class O>
    __device__ static __forceinline__ void decode_staged(u32 (&a)[4]) {
        static_assert(E::bytes == 2, "staged dense fragments are 16-bit");
        if constexpr (!NativeOperand<O, E>::value) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 values = E::unpack2(a[i]);
                a[i] = O::pack(values.x, values.y);
            }
        }
    }
    struct Block {};
    __device__ __forceinline__ Block block(u64, u64, u32) const { return Block{}; }
    __device__ __forceinline__ Block block_rows(u64, u64, u64) const { return Block{}; }
    __device__ __forceinline__ void coefficients(const Block &, int, Coefficients<GROUPS> &c) const {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int group = 0; group < GROUPS; ++group) {
                c.scale[r][group] = 1.0f;
                c.bias[r][group] = 0.0f;
            }
    }
    // GEMM: nothing is staged; fragments come from `fetch`.
    static constexpr int CHUNKS = 0;
    static constexpr int CHUNK_BYTES = 16;
    static constexpr int SUPER_WORDS = 0;
    __device__ __forceinline__ const u8 *chunk_source(u64, u64, u32) const { return base; }
    __device__ __forceinline__ const u8 *super_word(u64, u64, int) const { return base; }
    __device__ static __forceinline__ int word_kblock(int) { return 0; }
    __device__ __forceinline__ void staged_coefficient(const u32 *, const u8 *, u32, u64, int, float &scale,
                                                       float &bias) const {
        scale = 1.0f;
        bias = 0.0f;
    }
    // Rows: the element of fragment slot `slot` (register slot % 4, low half
    // for slot < 4) of step `step`, as bits; `apply` converts it.
    __device__ __forceinline__ u32 code(const Raw &raw, int step, u32 slot) const {
        if constexpr (E::bytes == 4)
            return raw.w[step][slot % 4][slot / 4];
        else
            return (raw.w[step][slot % 4][0] >> (16 * (slot / 4))) & 0xFFFFu;
    }
    __device__ static __forceinline__ float apply(u32 code, float, float) {
        if constexpr (E::bytes == 4)
            return __uint_as_float(code);
        else
            return E::load((typename E::storage)code);
    }
    __device__ __forceinline__ void coefficient(u64, u64, int, float &scale, float &bias) const {
        scale = 1.0f;
        bias = 0.0f;
    }
};

// The decoder of a packed element's emitted decode axes (`_CODE*`,
// `_COEFF*`): each axis value's component, chosen in one place.

template <u32 CODES, int OFFSET, u32 TABLE> struct CodesOf;
template <int OFFSET, u32 TABLE> struct CodesOf<SEISMIC_CODES_UNSIGNED, OFFSET, TABLE> { typedef Linear<0> type; };
template <int OFFSET, u32 TABLE> struct CodesOf<SEISMIC_CODES_OFFSET, OFFSET, TABLE> { typedef Linear<(u32)OFFSET> type; };
template <int OFFSET, u32 TABLE> struct CodesOf<SEISMIC_CODES_TWOS, OFFSET, TABLE> { typedef Twos type; };
template <int OFFSET, u32 TABLE> struct CodesOf<SEISMIC_CODES_TABLE, OFFSET, TABLE> { typedef Table<TABLE> type; };
template <int OFFSET, u32 TABLE> struct CodesOf<SEISMIC_CODES_ODD, OFFSET, TABLE> { typedef Odd<(u32)OFFSET> type; };
template <int OFFSET, u32 TABLE> struct CodesOf<SEISMIC_CODES_E4M3, OFFSET, TABLE> { typedef E4M3 type; };

template <u32 SCALE> struct ScaleOf;
template <> struct ScaleOf<SEISMIC_SCALE_F16> { typedef F16Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_BF16> { typedef BF16Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_F32> { typedef F32Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_E8M0> { typedef E8M0Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_UE4M3> { typedef UE4M3Scale type; };

template <u32 LOCAL, u32 BITS, int OFFSET> struct LocalOf;
template <u32 BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_UNSIGNED, BITS, OFFSET> { typedef OffsetCode<0> type; };
template <u32 BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_TWOS, BITS, OFFSET> { typedef TwosCode<BITS> type; };
template <u32 BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_OFFSET, BITS, OFFSET> { typedef OffsetCode<OFFSET> type; };
template <u32 BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_ODD, BITS, OFFSET> { typedef OddCode<OFFSET> type; };

// A hierarchical group's bias of kind BIAS (`SEISMIC_BIAS_KIND_*`, 0 for
// none): a minimum of sign SIGN or a signed bias of exponent
// SIGNED_EXPONENT under SCALE_BITS-bit scale codes.
template <u32 BIAS, int SIGN, int SIGNED_EXPONENT, u32 SCALE_BITS> struct BiasOf;
template <int SIGN, int SIGNED_EXPONENT, u32 SCALE_BITS> struct BiasOf<0, SIGN, SIGNED_EXPONENT, SCALE_BITS> {
    typedef NoBias type;
};
template <int SIGN, int SIGNED_EXPONENT, u32 SCALE_BITS>
struct BiasOf<SEISMIC_BIAS_KIND_MINIMUM, SIGN, SIGNED_EXPONENT, SCALE_BITS> {
    typedef MinimumBias<SIGN> type;
};
template <int SIGN, int SIGNED_EXPONENT, u32 SCALE_BITS>
struct BiasOf<SEISMIC_BIAS_KIND_SIGNED, SIGN, SIGNED_EXPONENT, SCALE_BITS> {
    typedef SignedBias<SIGNED_EXPONENT, SCALE_BITS> type;
};

template <u32 COEFF, u32 CODES, u32 LOW, u32 HIGH, u32 SCALE, u32 BIAS, int BIAS_SIGN, u32 GROUP, u32 STORAGE,
          u32 FACTOR_GROUP, int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, u32 LOCAL_SCALE_BITS, u32 LOCAL,
          int LOCAL_OFFSET, u32 CARRIED, int SIGNED_EXPONENT>
struct CoefficientsOf;
template <u32 CODES, u32 LOW, u32 HIGH, u32 SCALE, u32 BIAS, int BIAS_SIGN, u32 GROUP, u32 STORAGE, u32 FACTOR_GROUP,
          int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, u32 LOCAL_SCALE_BITS, u32 LOCAL, int LOCAL_OFFSET,
          u32 CARRIED, int SIGNED_EXPONENT>
struct CoefficientsOf<SEISMIC_COEFF_DIRECT, CODES, LOW, HIGH, SCALE, BIAS, BIAS_SIGN, GROUP, STORAGE, FACTOR_GROUP,
                      EXPONENT, CODE_EXPONENT, LOCAL_BITS, LOCAL_SCALE_BITS, LOCAL, LOCAL_OFFSET, CARRIED,
                      SIGNED_EXPONENT> {
    typedef Direct<typename ScaleOf<SCALE>::type, (int)GROUP, BIAS == SEISMIC_BIAS_KIND_MINIMUM, (int)STORAGE,
                   CODE_EXPONENT>
        type;
};
template <u32 LOW, u32 HIGH, u32 SCALE, u32 BIAS, int BIAS_SIGN, u32 GROUP, u32 STORAGE, u32 FACTOR_GROUP, int EXPONENT,
          int CODE_EXPONENT, u32 LOCAL_BITS, u32 LOCAL_SCALE_BITS, u32 LOCAL, int LOCAL_OFFSET, u32 CARRIED,
          int SIGNED_EXPONENT>
struct CoefficientsOf<SEISMIC_COEFF_DIRECT, SEISMIC_CODES_TRELLIS, LOW, HIGH, SCALE, BIAS, BIAS_SIGN, GROUP, STORAGE,
                      FACTOR_GROUP, EXPONENT, CODE_EXPONENT, LOCAL_BITS, LOCAL_SCALE_BITS, LOCAL, LOCAL_OFFSET, CARRIED,
                      SIGNED_EXPONENT> {
    typedef TrellisDirect<typename ScaleOf<SCALE>::type, (int)LOW, (int)HIGH> type;
};
// Hierarchical coefficients' factors are per factor group; their
// local codes are in the scales plane (`Hier`) or, where CARRIED is not 0,
// at entry bit CARRIED of grid entries (`CarriedHier`); a scale code is
// LOCAL_SCALE_BITS of a local code's LOCAL_BITS (under a signed bias, all
// but its sign bit).
template <u32 CODES, u32 LOW, u32 HIGH, u32 SCALE, u32 BIAS, int BIAS_SIGN, u32 GROUP, u32 STORAGE, u32 FACTOR_GROUP,
          int EXPONENT, int CODE_EXPONENT, u32 LOCAL_BITS, u32 LOCAL_SCALE_BITS, u32 LOCAL, int LOCAL_OFFSET,
          u32 CARRIED, int SIGNED_EXPONENT>
struct CoefficientsOf<SEISMIC_COEFF_HIER, CODES, LOW, HIGH, SCALE, BIAS, BIAS_SIGN, GROUP, STORAGE, FACTOR_GROUP,
                      EXPONENT, CODE_EXPONENT, LOCAL_BITS, LOCAL_SCALE_BITS, LOCAL, LOCAL_OFFSET, CARRIED,
                      SIGNED_EXPONENT> {
    typedef typename ScaleOf<SCALE>::type FS;
    typedef typename BiasOf<BIAS, BIAS_SIGN, SIGNED_EXPONENT, LOCAL_SCALE_BITS>::type B;
    typedef typename LocalOf<LOCAL, LOCAL_SCALE_BITS, LOCAL_OFFSET>::type L;
    typedef typename Select<CARRIED != 0,
                            CarriedHier<FS, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, (int)GROUP, (int)FACTOR_GROUP,
                                        CARRIED, B>,
                            Hier<FS, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, (int)GROUP, (int)FACTOR_GROUP, B>>::type type;
};

// The decoder of code axes CODES .. LANES, SIGNS .. DELTA_BIT (grid codes)
// under coefficients K (`PACKETS_COEFFICIENTS`), RECORDS when
// the GEMV reads the weight as records (`_FORM_GEMV_RECORDS`, the runtime's
// form admission, whose layout holds the codes in records), FOLD when the
// weight is admitted to the scaled GEMM (`_FORM_GEMM_FOLD`, the runtime's
// form admission) and LOCAL the sign with which the int8 GEMM multiplies
// local codes into the codes (`_FORM_INT8_LOCAL`, `Packed::int8_local`), and
// S8_ENTRIES the order of its int8 codes as the runtime declares it
// (`_FORM_S8_ENTRIES`), which its producer's own (`S8_ENTRIES`) must be.
template <u32 CODES, u32 LOW, u32 HIGH, int OFFSET, u32 TABLE, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS,
          u32 DELTA, u32 DELTA_EXPONENT, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT, class K, bool RECORDS,
          int OPERAND_RECIPE, bool FOLD, int LOCAL, bool S8_ENTRIES>
struct Decoder {
    static_assert(!RECORDS, "only grid codes are held in records");
    static_assert(!S8_ENTRIES, "only grid codes' int8 codes are in entry order");
    typedef Packed<Planes<(int)LOW, (int)HIGH, K::WHOLE>, typename CodesOf<CODES, OFFSET, TABLE>::type, K, FOLD,
                   OPERAND_RECIPE, LOCAL>
        type;
};
// A grid code under its coefficients: with carried coefficient codes of
// whole-byte entries, the `mma16` records, else the grids plane (and its
// high plane, carrying such codes past the entries' whole bytes:
// `CarriedPlanes`), all multiplied through the scaled GEMM.
template <u32 LOW, u32 HIGH, int OFFSET, u32 TABLE, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS, u32 DELTA,
          u32 DELTA_EXPONENT, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT, class K, bool RECORDS, int OPERAND_RECIPE,
          bool FOLD, int LOCAL, bool S8_ENTRIES>
struct Decoder<SEISMIC_CODES_GRID, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT,
               SIGN_BIT, SIGN_BITS, DELTA_BIT, K, RECORDS, OPERAND_RECIPE, FOLD, LOCAL, S8_ENTRIES> {
    static_assert(OPERAND_RECIPE == 0, "grid codes have no quantized operand recipe");
    static_assert(FOLD, "grid codes are admitted to the scaled GEMM only");
    static_assert(S8_ENTRIES, "grid codes' int8 codes are in entry order (`GridPlanes::s8_half`)");
    typedef typename GridCodesOf<LOW, HIGH, GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT, SIGN_BIT,
                                 SIGN_BITS, DELTA_BIT>::type Codes;
    typedef GridPlanes<Codes> P;
    typedef typename Select<IsCarried<K>::value && !RECORDS, CarriedPlanes<K, P>, K>::type PK;
    typedef typename Select<RECORDS, Records<Codes, K>, Packed<P, Twos, PK, FOLD, 0, LOCAL>>::type type;
};
template <u32 LOW, u32 HIGH, int OFFSET, u32 TABLE, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS, u32 DELTA,
          u32 DELTA_EXPONENT, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT, class K, bool RECORDS, int OPERAND_RECIPE,
          bool FOLD, int LOCAL, bool S8_ENTRIES>
struct Decoder<SEISMIC_CODES_TRELLIS, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT,
               SIGN_BIT, SIGN_BITS, DELTA_BIT, K, RECORDS, OPERAND_RECIPE, FOLD, LOCAL, S8_ENTRIES> {
    static_assert(!RECORDS, "trellis codes are not records");
    static_assert(HIGH == 0 || HIGH == 2 || HIGH == 4 || (HIGH >= 5 && HIGH <= 8),
                  "trellis refinement must be 0, legacy 2/4, or dual-bank 5..8");
    static_assert(S8_ENTRIES, "trellis codes' int8 codes are in entry order (`TrellisPlanes::s8_half`)");
#ifdef PACKETS_CONFIG_TRELLIS_COARSE
    typedef Packed<TrellisPlanes<(int)LOW, GRID, 0, (int)HIGH>, Twos, K, FOLD, OPERAND_RECIPE, LOCAL> type;
#else
    typedef Packed<TrellisPlanes<(int)LOW, GRID, (int)HIGH>, Twos, K, FOLD, OPERAND_RECIPE, LOCAL> type;
#endif
};

// The grid whose points weights W decode (`GridPlanes`, `Records`), 0 for
// weights that read none.
template <class W, class = void> struct GridOf {
    static constexpr u32 value = 0;
};
template <class W> struct GridOf<W, decltype(void(W::planes::codes::points::GRID))> {
    static constexpr u32 value = W::planes::codes::points::GRID;
};
template <class G, class K> struct GridOf<Records<G, K>> {
    static constexpr u32 value = G::points::GRID;
};
// Non-records 4-lane magnitude grid eligible for pre-converted `OpBlockPoints`
// staging (`iq3xxs` 2 KiB, `iq3s` 4 KiB); 0 for all other weights.
template <class W, class = void> struct OpGridOf {
    static constexpr u32 value = 0;
};
template <class W> struct OpGridOf<W, decltype(void(W::planes::codes::points::GRID))> {
    using G = typename W::planes::codes;
    static constexpr u32 value =
        (G::magnitudes() && G::points::LANES == 4 && PointsTable<G::points::GRID>::SIZE <= 512) ? G::points::GRID : 0;
};
// Single-plane Trellis (`el4p1`, `NUM_PLANES == 1 && RES_BITS == 0`) uses
// pre-converted 8 KiB `TrellisOpBlockPoints<O>` (`quad_op_bank<1>`, 0 `HFMA2`
// per quad); multi-plane Trellis (`P >= 2`, `el4p2..4`, `el5..8`) uses the 4 KiB
// `u8x4` `BlockPoints` table (`quad_off_bank` + 1 final `PRMT`/`O::codes`) to
// avoid `P`-scaled 64-bit LUT traffic, `HFMA2` bloat, and register spills.
template <class W, class = void> struct TrellisOpGridOf {
    static constexpr u32 value = 0;
};
template <class W>
struct TrellisOpGridOf<W, decltype(void(W::planes::NUM_PLANES), void(W::planes::codes::points::GRID))> {
    static constexpr u32 value =
        (W::planes::codes::points::GRID == SEISMIC_GRID_ELASTIC_OFF8 && W::planes::NUM_PLANES == 1 &&
         W::planes::RES_BITS == 0)
            ? SEISMIC_GRID_ELASTIC_OFF8
            : 0;
};
// A list of weight types.
template <class... Ws> struct List {};
// Fills the block's copy of each distinct grid the listed weights read.
template <u32... SEEN> struct PointsStager {
    __device__ static __forceinline__ void run(List<>) {}
    template <class W, class... Rest> __device__ static __forceinline__ void run(List<W, Rest...>) {
        constexpr u32 GRID = GridOf<W>::value;
        if constexpr (GRID != 0 && ((GRID != SEEN) && ...)) {
            stage_block_points<GRID>();
            PointsStager<SEEN..., GRID>::run(List<Rest...>{});
        } else {
            PointsStager<SEEN...>::run(List<Rest...>{});
        }
    }
};
// Stages pre-converted `OpBlockPoints<O, GRID>` for eligible 4-lane magnitude
// grids (when `INCLUDE_MAG`) and `SEISMIC_GRID_ELASTIC_OFF8` (always), plus raw
// `block_points<GRID>` for any remaining grid weights, each deduplicated by grid id.
template <class O, bool INCLUDE_MAG, u32... SEEN> struct OpPointsStager {
    __device__ static __forceinline__ void run(List<>) {}
    template <class W, class... Rest> __device__ static __forceinline__ void run(List<W, Rest...>) {
        constexpr u32 OP_GRID = (INCLUDE_MAG && OpGridOf<W>::value != 0) ? OpGridOf<W>::value : TrellisOpGridOf<W>::value;
        constexpr u32 RAW_GRID = GridOf<W>::value;
        if constexpr (OP_GRID != 0) {
            constexpr u32 OP_KEY = OP_GRID | 0x80000000u;
            if constexpr (((OP_KEY != SEEN) && ...)) {
                stage_op_block_points<O, OP_GRID>();
                OpPointsStager<O, INCLUDE_MAG, SEEN..., OP_KEY>::run(List<Rest...>{});
            } else {
                OpPointsStager<O, INCLUDE_MAG, SEEN...>::run(List<Rest...>{});
            }
        } else if constexpr (RAW_GRID != 0 && ((RAW_GRID != SEEN) && ...)) {
            stage_block_points<RAW_GRID>();
            OpPointsStager<O, INCLUDE_MAG, SEEN..., RAW_GRID>::run(List<Rest...>{});
        } else {
            OpPointsStager<O, INCLUDE_MAG, SEEN...>::run(List<Rest...>{});
        }
    }
};

template <u32 GRID> struct BlockPointsBytes {
    static constexpr u64 value = (u64)PointsTable<GRID>::SIZE * sizeof(typename PointsTable<GRID>::Element);
};
template <> struct BlockPointsBytes<0> {
    static constexpr u64 value = 0;
};
template <u32 GRID> struct OpBlockPointsBytes {
    static constexpr u64 value = (u64)PointsTable<GRID>::SIZE * sizeof(uint2);
};
template <> struct OpBlockPointsBytes<0> {
    static constexpr u64 value = 0;
};

} // namespace detail

// The grid weights W decode (its `SEISMIC_GRID_*` id), 0 for weights that
// read none.
template <class W> constexpr u32 grid_of = detail::GridOf<W>::value;
template <class W> constexpr u32 op_grid_of = detail::OpGridOf<W>::value;
template <class W> constexpr u32 trellis_op_grid_of = detail::TrellisOpGridOf<W>::value;
// Static shared-memory byte size of `block_points<grid_of<W>>()` and
// `op_block_points<O, op_grid_of<W>>()`, 0 when W does not use that table.
template <class W> constexpr u64 block_points_bytes_of = detail::BlockPointsBytes<grid_of<W>>::value;
template <class W> constexpr u64 op_block_points_bytes_of = detail::OpBlockPointsBytes<op_grid_of<W>>::value;
// Where the decoders of weights Ws read grid points when one block runs them
// all (their `decode`'s and `s8_half`'s `Src`): the block's own copy where any
// reads a grid (`stage_points` fills it), else global memory. `points_of<>`
// is global memory.
template <class... Ws>
using points_of = typename Select<((grid_of<Ws> != 0) || ...), detail::BlockPoints, detail::GlobalPoints>::type;
template <class O, class... Ws>
using trellis_op_points_of =
    typename Select<((trellis_op_grid_of<Ws> != 0) || ...), detail::TrellisOpBlockPoints<O>, points_of<Ws...>>::type;
template <class O, class... Ws>
using op_points_of =
    typename Select<((op_grid_of<Ws> != 0) || ...),
                    detail::OpBlockPoints<O, ((trellis_op_grid_of<Ws> != 0) || ...)>,
                    trellis_op_points_of<O, Ws...>>::type;
// Fill the block's copy of each distinct grid weights Ws read, then
// synchronize the block, where any reads one (`points_of`); nothing
// otherwise. Block-collective.
template <class... Ws> __device__ __forceinline__ void stage_points() {
    if constexpr (((grid_of<Ws> != 0) || ...)) {
        detail::PointsStager<>::run(detail::List<Ws...>{});
        __syncthreads();
    }
}
template <class O, class... Ws> __device__ __forceinline__ void stage_trellis_op_points() {
    if constexpr (((grid_of<Ws> != 0) || ...)) {
        detail::OpPointsStager<O, false>::run(detail::List<Ws...>{});
        __syncthreads();
    }
}
template <class O, class... Ws> __device__ __forceinline__ void stage_op_points() {
    if constexpr (((grid_of<Ws> != 0) || ...)) {
        detail::OpPointsStager<O, true>::run(detail::List<Ws...>{});
        __syncthreads();
    }
}

// One row's values at k = 64*kb + 16*s + {2t, 2t+1, 2t+8, 2t+9} (s = 0..3)
// into v[4*s + j]: the part of the row held by the lane chunk of lane
// 4*(row % 8) + t, decoded with the row's coefficients.
template <class W> __device__ __forceinline__ void row_values16(const W &w, u64 row, u64 kb, u32 t, float (&v)[16]) {
    const u32 local = (u32)(row % 16);
    const u32 upper = local / 8;
    const u32 g = local % 8;
    if constexpr (nvfp4_operands<W>::value) {
        const u64 tile = row / 16;
        const u32 offsets[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const u32 half = (u32)(s / 2), sub = (u32)(s % 2);
            const u32 lo = *w.low.chunk(w.base, w.stride, tile,
                                        kb * 512 + (4 * g + 2 * sub + 0) * 16 + (2 * half + upper) * 4 + t);
            const u32 hi = *w.low.chunk(w.base, w.stride, tile,
                                        kb * 512 + (4 * g + 2 * sub + 1) * 16 + (2 * half + upper) * 4 + t);
            const u32 codes[4] = {lo & 0xFu, lo >> 4, hi & 0xFu, hi >> 4};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float scale;
                float bias;
                w.coefficient(row, kb, (int)((16 * s + offsets[j]) / W::GROUP), scale, bias);
                v[4 * s + j] = W::apply(codes[j], scale, bias);
            }
        }
        return;
    }
    const typename W::Raw raw = w.fetch(row / 16, kb, 4 * g + t);
    const u32 slots[4] = {upper, upper + 4, upper + 2, upper + 6};
    const u32 offsets[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float scale;
            float bias;
            w.coefficient(row, kb, (int)((16 * s + offsets[j]) / W::GROUP), scale, bias);
            v[4 * s + j] = W::apply(w.code(raw, s, slots[j]), scale, bias);
        }
    }
}

namespace detail {
// The column of value 4 s + j of work item (k-block `kb`, column pair `t`),
// counted from the row's first: k-block column 16 s + {2t, 2t + 1, 2t + 8,
// 2t + 9}[j] (`row_values16`'s). The one statement of a row's visit order.
__device__ __forceinline__ u64 item16_column(u64 kb, u32 t, int s, int j) {
    return kb * 64 + 16 * s + 2 * t + (j & 1) + 8 * (j >> 1);
}
} // namespace detail

// `visit(column, value)` for every column of row `row` of `w` from column
// `first` (a multiple of 64) for `width` columns (a multiple of 64), `column`
// counted from `first`, by work items `start`, `start + step`, ...: item
// (k-block, column pair t) holds 16 values (`row_values16`), visited in
// `detail::item16_column` order.
template <class W, class Visit>
__device__ __forceinline__ void row_items16(const W &w, u64 row, u64 first, u64 width, u64 start, u64 step,
                                            Visit visit) {
    for (u64 item = start; item < width / 64 * 4; item += step) {
        const u64 kb = item / 4;
        const u32 t = (u32)(item % 4);
        float values[16];
        row_values16(w, row, first / 64 + kb, t, values);
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                visit(detail::item16_column(kb, t, s, j), values[4 * s + j]);
    }
}

// One 32-value packet's four lane values at k = 32*packet + 8*s + u (s = 0..3)
// for lane u in 0..7 (`u = lane & 7`), in ascending column order.
template <class W>
__device__ __forceinline__ void row_packet8(const W &w, u64 row, u64 rows, u64 packet, u64 cols, u32 u,
                                            float (&out)[4]) {
    if constexpr (W::DENSE) {
        const u64 base_col = 32 * packet + u;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            out[s] = row < rows ? w.ordered_at(row, base_col + 8 * (u64)s, cols) : 0.0f;
    } else {
        if (row >= rows || 32 * packet >= cols) {
            out[0] = out[1] = out[2] = out[3] = 0.0f;
            return;
        }
        const u64 kb = packet / 2;
        const int half = (int)(packet & 1u);
        const u32 local = (u32)(row % 16);
        const u32 upper = local / 8;
        const u32 g = local % 8;
        if constexpr (nvfp4_operands<W>::value) {
            const u64 tile = row / 16;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const u32 byte = *w.low.chunk(w.base, w.stride, tile,
                                              kb * 512 + (4 * g + (u32)s) * 16 + (2 * (u32)half + upper) * 4 + (u >> 1));
                const u32 code = (u & 1u) ? (byte >> 4) : (byte & 0xFu);
                float sc, bi;
                w.coefficient(row, kb, (int)((32 * half + 8 * s + (int)u) / W::GROUP), sc, bi);
                out[s] = W::apply(code, sc, bi);
            }
            return;
        }
        const u32 t = u >> 1;
        const u32 par = u & 1u;
        const typename W::Raw raw = w.fetch(row / 16, kb, 4 * g + t);
        const u32 slot0 = upper + 4 * par;
        const u32 slot8 = upper + 2 + 4 * par;
        const u32 off0 = 2 * t + par;
        const u32 off8 = 2 * t + 8 + par;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int s = 2 * half + step;
            float sc0, b0, sc8, b8;
            w.coefficient(row, kb, (int)((16 * s + off0) / W::GROUP), sc0, b0);
            w.coefficient(row, kb, (int)((16 * s + off8) / W::GROUP), sc8, b8);
            out[2 * step] = W::apply(w.code(raw, s, slot0), sc0, b0);
            out[2 * step + 1] = W::apply(w.code(raw, s, slot8), sc8, b8);
        }
    }
}

} // namespace packets

// A packed element's coefficients component (`packets::Direct`,
// `packets::Hier`) for a tensor prefix `P`, in any row layout.
#define PACKETS_COEFFICIENTS(P)                                                                          \
    packets::detail::CoefficientsOf<ELEMENT_CAT(P, _COEFF), ELEMENT_CAT(P, _CODES), ELEMENT_CAT(P, _CODE_LOW_BITS),     \
                            ELEMENT_CAT(P, _CODE_HIGH_BITS),                                                            \
                            ELEMENT_CAT(P, _COEFF_SCALE), ELEMENT_CAT(P, _COEFF_BIAS),                          \
                            ELEMENT_CAT(P, _COEFF_BIAS_SIGN), ELEMENT_CAT(P, _COEFF_GROUP),                    \
                            ELEMENT_CAT(P, _LOGICAL_GROUP), ELEMENT_CAT(P, _COEFF_FACTOR_GROUP),               \
                            ELEMENT_CAT(P, _COEFF_EXPONENT),                                                   \
                            ELEMENT_CAT(P, _CODES_EXPONENT),                                                   \
                            ELEMENT_CAT(P, _COEFF_LOCAL_BITS), ELEMENT_CAT(P, _COEFF_LOCAL_SCALE_BITS),        \
                            ELEMENT_CAT(P, _COEFF_LOCAL),                                                      \
                            ELEMENT_CAT(P, _COEFF_LOCAL_OFFSET), ELEMENT_CAT(P, _COEFF_CARRIED),                \
                            ELEMENT_CAT(P, _COEFF_SIGNED_BIAS_EXPONENT)>::type

// A packed element's decoder type, and its value at `pointer`.
#define PACKETS_DECODER(P)                                                                               \
    packets::detail::Decoder<ELEMENT_CAT(P, _CODES), ELEMENT_CAT(P, _CODE_LOW_BITS), ELEMENT_CAT(P, _CODE_HIGH_BITS), \
                     ELEMENT_CAT(P, _CODES_OFFSET), ELEMENT_CAT(P, _CODES_TABLE), ELEMENT_CAT(P, _CODES_GRID),     \
                     ELEMENT_CAT(P, _CODES_GRID_INDEX_BITS), ELEMENT_CAT(P, _CODES_GRID_LANES),                  \
                     ELEMENT_CAT(P, _CODES_GRID_SIGNS), ELEMENT_CAT(P, _CODES_GRID_DELTA),                       \
                     ELEMENT_CAT(P, _CODES_GRID_DELTA_EXPONENT), ELEMENT_CAT(P, _CODES_GRID_SIGN_BIT),            \
                     ELEMENT_CAT(P, _CODES_GRID_SIGN_BITS), ELEMENT_CAT(P, _CODES_GRID_DELTA_BIT),               \
                     PACKETS_COEFFICIENTS(P), ELEMENT_CAT(P, _FORM_GEMV_RECORDS) != 0,                           \
                     ELEMENT_CAT(P, _OPERAND_RECIPE), ELEMENT_CAT(P, _FORM_GEMM_FOLD) != 0,                      \
                     ELEMENT_CAT(P, _FORM_INT8_LOCAL) * (1 - 2 * ELEMENT_CAT(P, _FORM_INT8_LOCAL_NEGATED)),     \
                     ELEMENT_CAT(P, _FORM_S8_ENTRIES) != 0>::type
#define PACKETS_MAKE(TYPE, P, pointer)                                                                   \
    TYPE {                                                                                               \
        packets::detail::Rows {                                                                          \
            (const packets::u8 *)(pointer), ELEMENT_CAT(P, _ROW_STRIDE_BYTES),                            \
                packets::detail::CodePlane{ELEMENT_CAT(P, _ROW_CODES)},                                  \
                packets::detail::CodePlane{ELEMENT_CAT(P, _ROW_HIGH)},                                   \
                ELEMENT_CAT(P, _ROW_SUPERS), ELEMENT_CAT(P, _ROW_SUPERS_BYTES)                           \
        }                                                                                                \
    }

// A records layout's value (its factors past a tile's entries).
#define PACKETS_MAKE_RECORDS(TYPE, P, pointer)                                                           \
    TYPE {                                                                                               \
        (const packets::u8 *)(pointer), ELEMENT_CAT(P, _ROW_STRIDE_BYTES), ELEMENT_CAT(P, _PLANE_RECORDS_FACTORS_OFFSET) \
    }
// Dense weights: the tensor's rows (extent 0) at its row stride (stride 0,
// elements), or the single row of a rank-1 [K] vector.
#define PACKETS_MAKE_DENSE_1(P, pointer)                                                                 \
    packets::detail::Dense<ELEMENT_OF(P)> {                                                                      \
        (const packets::u8 *)(pointer),                                                                  \
            (packets::u64)ELEMENT_CAT(P, _EXTENT_0) * ELEMENT_CAT(P, _STRIDE_0), 1ull,                   \
            (packets::u64)ELEMENT_CAT(P, _STRIDE_0)                                                      \
    }
#define PACKETS_MAKE_DENSE_2(P, pointer)                                                                 \
    packets::detail::Dense<ELEMENT_OF(P)> {                                                                      \
        (const packets::u8 *)(pointer), (packets::u64)ELEMENT_CAT(P, _STRIDE_0),                         \
            (packets::u64)ELEMENT_CAT(P, _EXTENT_0), (packets::u64)ELEMENT_CAT(P, _STRIDE_1)             \
    }
#define PACKETS_MAKE_DENSE_RANK_(rank, P, pointer) ELEMENT_CAT(PACKETS_MAKE_DENSE_, rank)(P, pointer)
#define PACKETS_MAKE_DENSE(P, pointer) PACKETS_MAKE_DENSE_RANK_(ELEMENT_CAT(P, _RANK), P, pointer)

// Matrix `index` of a stacked rank-3 [B, N, K] tensor (such as expert
// weights [E, N, K]), at `index` matrices' bytes (`ELEMENT_MATRIX_BYTES`, a
// stacked tensor's record) from the tensor's base: dense, N rows at row
// stride stride 1 within it; packed, its rows at the layout's row stride.
#define PACKETS_DENSE_MATRIX(P, pointer, index)                                                          \
    packets::detail::Dense<ELEMENT_OF(P)> {                                                                      \
        (const packets::u8 *)(pointer) + (packets::u64)(index) * ELEMENT_MATRIX_BYTES(P),                \
            (packets::u64)ELEMENT_CAT(P, _STRIDE_1), (packets::u64)ELEMENT_CAT(P, _EXTENT_1),            \
            (packets::u64)ELEMENT_CAT(P, _STRIDE_2)                                                      \
    }
#define PACKETS_PACKED_MATRIX(P, pointer, index)                                                         \
    ((const packets::u8 *)(pointer) + (packets::u64)(index) * ELEMENT_MATRIX_BYTES(P))
// The bytes of one row of a rank-2 [rows, K] tensor: dense, its row stride
// (stride 0, elements: `ELEMENT_MATRIX_BYTES`); packed, the layout's row
// stride. Row r's decoder value is `KERNEL_Wn_AT` at r rows' bytes from the
// base, for a packed r on a whole row tile (`_TILE_ROWS`).
#define PACKETS_DENSE_ROW_BYTES(P) ELEMENT_MATRIX_BYTES(P)
#define PACKETS_PACKED_ROW_BYTES(P) ((packets::u64)ELEMENT_CAT(P, _ROW_STRIDE_BYTES))

// Slot bindings. Each bound slot must name a dense tensor or a tensor in the
// mma16 layout. `KERNEL_Wn_MATRIX(pointer, index)` is the decoder value of
// matrix `index` of a stacked [B, N, K] tensor bound to slot n, and
// `KERNEL_Wn_ROW_BYTES` the bytes of one row of a rank-2 tensor bound to it.
// A slot's admission to the int8 GEMM (`form(W, INT8)`, `_FORM_INT8`, or 16-bit
// dense weights quantized on the fly per 32 columns), as a constant expression
// of the slot `KERNEL_Wn`.
#define PACKETS_FORM_INT8(slot)                                                                          \
    (ELEMENT_HAS(slot, _FORM_INT8) || ELEMENT_HAS(slot, _REPRESENTATION_BF16) ||                         \
     ELEMENT_HAS(slot, _REPRESENTATION_F16))
// The decoder value of slot `slot` (`KERNEL_Wn`, pasted unexpanded onto its
// `_MATRIX`) over the record at `base`, a stacked tensor's matrix: its rows
// 0.. from there.
#define PACKETS_RECORD(slot, base) slot##_MATRIX(base, 0)
// The decoder value of slot `slot` over matrix `matrix`, a `slab::Matrix`
// naming a record in an address table: its record's region, then rows 0..
#define PACKETS_MATRIX(slot, matrix) slot##_MATRIX(slab::region((matrix).stack, (matrix).record), 0)

#if defined(KERNEL_W0)
#if ELEMENT_HAS(KERNEL_W0, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W0)> W0; }
#define KERNEL_W0_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W0, pointer)
#elif !ELEMENT_HAS(KERNEL_W0, _LAYOUT_MMA16)
#error "KERNEL_W0 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W0) W0; }
#if ELEMENT_HAS(KERNEL_W0, _PLANE_RECORDS)
#define KERNEL_W0_AT(pointer) PACKETS_MAKE_RECORDS(packets::W0, KERNEL_W0, pointer)
#else
#define KERNEL_W0_AT(pointer) PACKETS_MAKE(packets::W0, KERNEL_W0, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W0, _KIND_DENSE)
#define KERNEL_W0_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W0, pointer, index)
#define KERNEL_W0_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W0)
#define KERNEL_W0_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W0)
#else
#define KERNEL_W0_MATRIX(pointer, index) KERNEL_W0_AT(PACKETS_PACKED_MATRIX(KERNEL_W0, pointer, index))
#define KERNEL_W0_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W0)
#define KERNEL_W0_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W0)
#endif
// The slot's operand recipe (`operands(W)`): 0 = rounded, 1 = NVFP4 amax/6,
// 2 = NVFP4 four-over-six MAE, 3 = MXFP8.
namespace packets { constexpr int W0_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W0, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W1)
#if ELEMENT_HAS(KERNEL_W1, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W1)> W1; }
#define KERNEL_W1_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W1, pointer)
#elif !ELEMENT_HAS(KERNEL_W1, _LAYOUT_MMA16)
#error "KERNEL_W1 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W1) W1; }
#if ELEMENT_HAS(KERNEL_W1, _PLANE_RECORDS)
#define KERNEL_W1_AT(pointer) PACKETS_MAKE_RECORDS(packets::W1, KERNEL_W1, pointer)
#else
#define KERNEL_W1_AT(pointer) PACKETS_MAKE(packets::W1, KERNEL_W1, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W1, _KIND_DENSE)
#define KERNEL_W1_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W1, pointer, index)
#define KERNEL_W1_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W1)
#define KERNEL_W1_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W1)
#else
#define KERNEL_W1_MATRIX(pointer, index) KERNEL_W1_AT(PACKETS_PACKED_MATRIX(KERNEL_W1, pointer, index))
#define KERNEL_W1_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W1)
#define KERNEL_W1_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W1)
#endif
namespace packets { constexpr int W1_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W1, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W2)
#if ELEMENT_HAS(KERNEL_W2, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W2)> W2; }
#define KERNEL_W2_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W2, pointer)
#elif !ELEMENT_HAS(KERNEL_W2, _LAYOUT_MMA16)
#error "KERNEL_W2 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W2) W2; }
#if ELEMENT_HAS(KERNEL_W2, _PLANE_RECORDS)
#define KERNEL_W2_AT(pointer) PACKETS_MAKE_RECORDS(packets::W2, KERNEL_W2, pointer)
#else
#define KERNEL_W2_AT(pointer) PACKETS_MAKE(packets::W2, KERNEL_W2, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W2, _KIND_DENSE)
#define KERNEL_W2_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W2, pointer, index)
#define KERNEL_W2_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W2)
#define KERNEL_W2_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W2)
#else
#define KERNEL_W2_MATRIX(pointer, index) KERNEL_W2_AT(PACKETS_PACKED_MATRIX(KERNEL_W2, pointer, index))
#define KERNEL_W2_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W2)
#define KERNEL_W2_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W2)
#endif
namespace packets { constexpr int W2_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W2, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W3)
#if ELEMENT_HAS(KERNEL_W3, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W3)> W3; }
#define KERNEL_W3_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W3, pointer)
#elif !ELEMENT_HAS(KERNEL_W3, _LAYOUT_MMA16)
#error "KERNEL_W3 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W3) W3; }
#if ELEMENT_HAS(KERNEL_W3, _PLANE_RECORDS)
#define KERNEL_W3_AT(pointer) PACKETS_MAKE_RECORDS(packets::W3, KERNEL_W3, pointer)
#else
#define KERNEL_W3_AT(pointer) PACKETS_MAKE(packets::W3, KERNEL_W3, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W3, _KIND_DENSE)
#define KERNEL_W3_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W3, pointer, index)
#define KERNEL_W3_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W3)
#define KERNEL_W3_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W3)
#else
#define KERNEL_W3_MATRIX(pointer, index) KERNEL_W3_AT(PACKETS_PACKED_MATRIX(KERNEL_W3, pointer, index))
#define KERNEL_W3_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W3)
#define KERNEL_W3_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W3)
#endif
namespace packets { constexpr int W3_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W3, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W4)
#if ELEMENT_HAS(KERNEL_W4, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W4)> W4; }
#define KERNEL_W4_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W4, pointer)
#elif !ELEMENT_HAS(KERNEL_W4, _LAYOUT_MMA16)
#error "KERNEL_W4 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W4) W4; }
#if ELEMENT_HAS(KERNEL_W4, _PLANE_RECORDS)
#define KERNEL_W4_AT(pointer) PACKETS_MAKE_RECORDS(packets::W4, KERNEL_W4, pointer)
#else
#define KERNEL_W4_AT(pointer) PACKETS_MAKE(packets::W4, KERNEL_W4, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W4, _KIND_DENSE)
#define KERNEL_W4_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W4, pointer, index)
#define KERNEL_W4_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W4)
#define KERNEL_W4_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W4)
#else
#define KERNEL_W4_MATRIX(pointer, index) KERNEL_W4_AT(PACKETS_PACKED_MATRIX(KERNEL_W4, pointer, index))
#define KERNEL_W4_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W4)
#define KERNEL_W4_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W4)
#endif
namespace packets { constexpr int W4_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W4, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W5)
#if ELEMENT_HAS(KERNEL_W5, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W5)> W5; }
#define KERNEL_W5_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W5, pointer)
#elif !ELEMENT_HAS(KERNEL_W5, _LAYOUT_MMA16)
#error "KERNEL_W5 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W5) W5; }
#if ELEMENT_HAS(KERNEL_W5, _PLANE_RECORDS)
#define KERNEL_W5_AT(pointer) PACKETS_MAKE_RECORDS(packets::W5, KERNEL_W5, pointer)
#else
#define KERNEL_W5_AT(pointer) PACKETS_MAKE(packets::W5, KERNEL_W5, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W5, _KIND_DENSE)
#define KERNEL_W5_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W5, pointer, index)
#define KERNEL_W5_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W5)
#define KERNEL_W5_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W5)
#else
#define KERNEL_W5_MATRIX(pointer, index) KERNEL_W5_AT(PACKETS_PACKED_MATRIX(KERNEL_W5, pointer, index))
#define KERNEL_W5_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W5)
#define KERNEL_W5_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W5)
#endif
namespace packets { constexpr int W5_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W5, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W6)
#if ELEMENT_HAS(KERNEL_W6, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W6)> W6; }
#define KERNEL_W6_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W6, pointer)
#elif !ELEMENT_HAS(KERNEL_W6, _LAYOUT_MMA16)
#error "KERNEL_W6 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W6) W6; }
#if ELEMENT_HAS(KERNEL_W6, _PLANE_RECORDS)
#define KERNEL_W6_AT(pointer) PACKETS_MAKE_RECORDS(packets::W6, KERNEL_W6, pointer)
#else
#define KERNEL_W6_AT(pointer) PACKETS_MAKE(packets::W6, KERNEL_W6, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W6, _KIND_DENSE)
#define KERNEL_W6_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W6, pointer, index)
#define KERNEL_W6_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W6)
#define KERNEL_W6_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W6)
#else
#define KERNEL_W6_MATRIX(pointer, index) KERNEL_W6_AT(PACKETS_PACKED_MATRIX(KERNEL_W6, pointer, index))
#define KERNEL_W6_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W6)
#define KERNEL_W6_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W6)
#endif
namespace packets { constexpr int W6_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W6, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W7)
#if ELEMENT_HAS(KERNEL_W7, _KIND_DENSE)
namespace packets { typedef detail::Dense<ELEMENT_OF(KERNEL_W7)> W7; }
#define KERNEL_W7_AT(pointer) PACKETS_MAKE_DENSE(KERNEL_W7, pointer)
#elif !ELEMENT_HAS(KERNEL_W7, _LAYOUT_MMA16)
#error "KERNEL_W7 must be dense or bound in the mma16 layout"
#else
namespace packets { typedef PACKETS_DECODER(KERNEL_W7) W7; }
#if ELEMENT_HAS(KERNEL_W7, _PLANE_RECORDS)
#define KERNEL_W7_AT(pointer) PACKETS_MAKE_RECORDS(packets::W7, KERNEL_W7, pointer)
#else
#define KERNEL_W7_AT(pointer) PACKETS_MAKE(packets::W7, KERNEL_W7, pointer)
#endif
#endif
#if ELEMENT_HAS(KERNEL_W7, _KIND_DENSE)
#define KERNEL_W7_MATRIX(pointer, index) PACKETS_DENSE_MATRIX(KERNEL_W7, pointer, index)
#define KERNEL_W7_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W7)
#define KERNEL_W7_ROW_BYTES PACKETS_DENSE_ROW_BYTES(KERNEL_W7)
#else
#define KERNEL_W7_MATRIX(pointer, index) KERNEL_W7_AT(PACKETS_PACKED_MATRIX(KERNEL_W7, pointer, index))
#define KERNEL_W7_MATRIX_BYTES ELEMENT_MATRIX_BYTES(KERNEL_W7)
#define KERNEL_W7_ROW_BYTES PACKETS_PACKED_ROW_BYTES(KERNEL_W7)
#endif
namespace packets { constexpr int W7_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W7, _OPERAND_RECIPE); }
#endif
