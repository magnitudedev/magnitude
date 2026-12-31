// Seismic native library (CUDA): row gathers of packed weights stored in the
// `rows16` layout, the layout of a streamed gathered table's slots on CUDA
// (one row to a tile, so a slot holds the one row a step names).
// `#include <seismic/rows16.cuh>`. A gather decodes one row a value at a
// time.
//
// In `rows16` every row holds its planes one after another at fixed offsets
// (the emitted `_ROW_*` roles). Element i's code is bits of the code planes
// (`registry::code_planes`: bits LOW i of a sub-byte LOW-bit low plane, such
// as nibble i & 1 of byte i / 2 of a 4-bit one, byte i of an 8-bit one, bit i
// or bits 2i, 2i + 1 of a 1- or 2-bit high plane) or of the vector-code entry
// holding it (one per eight elements);
// its coefficients keep the registry's per-row placement, as in `mma16`,
// and are `<seismic/packets.cuh>`'s components.
//
// Kernels gather through <seismic/gather.cuh>, which binds a table in this
// layout to these decoders: a decoder's `value(row, i)` is element i of row
// `row`.

#include <seismic/element.cuh>
#include <seismic/packets.cuh>
#include <seismic/tables.cuh>

namespace rows16 {

using element::u32;
using element::u64;
using element::u8;

// Everything here is the layout's decode (<seismic/gather.cuh> binds it).
namespace detail {

__device__ __forceinline__ u32 u8_at(const u8 *address) { return *address; }

// Every address below is written over the element index `i` itself (byte
// `i >> 1` of a nibble plane, not packet `i / 32`'s 16 bytes plus `i % 32`
// halved): the NVIDIA aarch64 compiler traps folding a value's own split
// bit fields added back together.

// A row's planes: its base, stride and the offsets of its code, high,
// scales and supers planes (0 for those it lacks).
struct Planes {
    const u8 *base;
    u64 stride;
    u64 codes;
    u64 high;
    u64 scales;
    u64 supers;
    // Element i's unsigned code of a LOW-bit low plane and HIGH-bit high
    // plane in row `row`.
    template <u32 LOW, u32 HIGH> __device__ __forceinline__ u32 code(const u8 *row, u64 i) const {
        static_assert(LOW == 1 || LOW == 2 || LOW == 4 || LOW == 8, "a low plane of 1, 2, 4 or 8 bits");
        static_assert(LOW < 8 || HIGH == 0, "8-bit codes have no high plane");
        if constexpr (LOW == 8)
            return u8_at(row + codes + i);
        // A byte's PER codes, the first lowest.
        constexpr u32 PER = 8 / LOW, SHIFT = PER == 2 ? 1 : PER == 4 ? 2 : 3;
        u32 code = (u8_at(row + codes + (i >> SHIFT)) >> (LOW * (u32)(i & (PER - 1)))) & ((1u << LOW) - 1u);
        if constexpr (HIGH == 1)
            code |= ((u8_at(row + high + (i >> 3)) >> (u32)(i & 7u)) & 1u) << LOW;
        else if constexpr (HIGH == 2)
            code |= ((u8_at(row + high + (i >> 2)) >> (2 * (u32)(i & 3u))) & 3u) << LOW;
        return code;
    }
};

// A gather of codes in planes LOW/HIGH read through interpretation C
// (`packets::detail::CodesOf`), coefficients K (`packets::detail::Direct`,
// `packets::detail::Hier`): value = scale * code - bias
// (`packets::detail::coded_value`).
template <u32 LOW, u32 HIGH, class C, class K> struct Packed : Planes {
    static_assert(C::template READS<LOW + HIGH>, "the interpretation reads codes of the planes' width");
    // Element i of row `index`.
    __device__ __forceinline__ float value(u64 index, u64 i) const {
        const u8 *row = base + index * stride;
        float scale, bias;
        K::at(row + scales, row + supers, i / K::GROUP, scale, bias);
        return packets::detail::coded_value<C, K::BIAS>(code<LOW, HIGH>(row, i), scale, bias);
    }
};

// A gather of grid codes G (`packets::detail::GridCodes`: one entry per
// eight elements) under hierarchical coefficients K whose local codes are in
// the scales plane (`Hier`) or carried (`CarriedHier`: bit j
// of a group's code at entry bit K::CARRIED of its entry j). An entry's bits
// past its whole bytes are in the high plane (`G::high_bits()` an entry, in
// entry order), and so are carried codes past them.
template <class G, class K> struct Grid : Planes {
    typedef typename G::entries E;
    static constexpr u32 HIGH = (u32)G::high_bits();
    static_assert(HIGH == 0 || HIGH == 2 || HIGH == 4, "an entry's high bits lie in one byte");
    static constexpr bool CARRIED_LOCALS = packets::detail::IsCarried<K>::value;
    // Entry e's high bits.
    __device__ __forceinline__ u32 high_of(const u8 *row, u64 e) const {
        const u64 bit = e * HIGH;
        return (u8_at(row + high + (bit >> 3)) >> (u32)(bit & 7u)) & ((1u << HIGH) - 1u);
    }
    // Entry e whole: its bytes, then its high bits.
    __device__ __forceinline__ u32 entry(const u8 *row, u64 e) const {
        const u32 bytes = E::read(row + codes + E::BYTES * e);
        if constexpr (HIGH == 0)
            return bytes;
        else
            return bytes | (high_of(row, e) << (8 * E::BYTES));
    }
    // Entry e's carried bit (entry bit K::CARRIED): of its bytes, or of its
    // high bits past them.
    __device__ __forceinline__ u32 carried(const u8 *row, u64 e) const {
        constexpr u32 BYTE_BITS = 8 * E::BYTES;
        if constexpr (K::CARRIED < BYTE_BITS)
            return (E::read(row + codes + E::BYTES * e) >> K::CARRIED) & 1u;
        else
            return (high_of(row, e) >> (K::CARRIED - BYTE_BITS)) & 1u;
    }
    // Element i of row `index`: its lane's value of its entry
    // (`GridCodes::entry_values`, its point read from global memory: a
    // gather stages no block copy) under its group's coefficients, a carried
    // code from the group's entries.
    __device__ __forceinline__ float value(u64 index, u64 i) const {
        const u8 *row = base + index * stride;
        const u32 lane = (u32)(i & 7u);
        const u64 group = i / K::GROUP;
        float scale, bias;
        if constexpr (CARRIED_LOCALS) {
            u32 field = 0u;
#pragma unroll
            for (u32 j = 0; j < K::WIDTH; ++j)
                field |= carried(row, group * (K::GROUP / 8) + j) << j;
            const u32 fields[1] = {field};
            K::form(fields, 0, K::factors(K::factor_word(row + supers, i / K::factor_group())), scale, bias);
        } else {
            K::at(row + scales, row + supers, group, scale, bias);
        }
        const u32 values =
            G::template entry_values<packets::detail::GlobalPoints>(entry(row, i >> 3), (int)(lane / 4));
        const u32 code = (values >> (8 * (lane % 4))) & 0xFFu;
        return packets::detail::coded_value<packets::detail::Twos, K::BIAS>(code, scale, bias);
    }
};

// The gather decoder of a packed element's emitted decode axes.
template <u32 CODES, u32 LOW, u32 HIGH, int OFFSET, u32 TABLE, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS,
          u32 DELTA, u32 DELTA_EXPONENT, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT, class K>
struct Decoder {
    typedef Packed<LOW, HIGH, typename packets::detail::CodesOf<CODES, OFFSET, TABLE>::type, K> type;
};
template <u32 LOW, u32 HIGH, int OFFSET, u32 TABLE, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS, u32 DELTA,
          u32 DELTA_EXPONENT, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT, class K>
struct Decoder<SEISMIC_CODES_GRID, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT,
               SIGN_BIT, SIGN_BITS, DELTA_BIT, K> {
    typedef Grid<typename packets::detail::GridCodesOf<LOW, HIGH, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
                                                       DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT>::type,
                 K>
        type;
};
template <int PLANES, int RES_BITS, u32 GRID, class K> struct Trellis : Planes {
    static constexpr bool IS_DUAL_BANK = (RES_BITS > 4);
    static constexpr int BANK1_PLANES = IS_DUAL_BANK ? (RES_BITS - 4) : 0;
    static constexpr int INIT0_BYTES = (10 * PLANES + 7) / 8;
    static constexpr int INIT1_BYTES = BANK1_PLANES > 0 ? ((10 * BANK1_PLANES + 7) / 8) : 0;
    static constexpr int INIT_STRIDE_BYTES = INIT0_BYTES + INIT1_BYTES;
    template <int P>
    __device__ static __forceinline__ int decode_bank(const u8 *pkt, const u8 *init_at, u64 p, int q, u32 lane) {
        constexpr int INIT_B = (10 * P + 7) / 8;
        constexpr int OFF = 8 * ((1 << P) - 1);
        u64 init_bits = 0ull;
        if ((p & 7ull) == 0ull) {
#pragma unroll
            for (int b = 0; b < INIT_B; ++b)
                init_bits |= (u64)u8_at(init_at + b) << (8 * b);
        }
        u32 acc = 0u;
#pragma unroll
        for (int k = 0; k < P; ++k) {
            const u32 w = *reinterpret_cast<const u32 *>(pkt + 4 * k);
            const u32 carry = (p & 7ull) == 0ull
                ? (u32)((init_bits >> (10 * k)) & 0x3FFull)
                : (*reinterpret_cast<const u32 *>(pkt - 4 * P + 4 * k) & 0x3FFu);
            const u32 raw = __funnelshift_r(w, carry, 28 - 4 * q) & 0x3FFFu;
            const u32 b = packets::detail::GlobalPoints::word<GRID>(raw & 0x3FFu);
            const u32 neg_b = 0x10101010u - b;
            const u32 byte = (((raw >> (10u + lane)) & 1u) != 0u ? neg_b : b) >> (8u * lane);
            acc = (acc << 1) + (byte & 0xFFu);
        }
        return (int)acc - OFF;
    }
    __device__ __forceinline__ float value(u64 index, u64 i) const {
        const u8 *row = base + index * stride;
        const u64 p = i >> 5;
        const u64 sb = p >> 3;
        const u32 within = (u32)(i & 31u);
        const int q = (int)(within >> 2);
        const u32 lane = within & 3u;
        const u8 *init_base = row + scales + sb * (u64)INIT_STRIDE_BYTES;
        const int v_hi = decode_bank<PLANES>(row + codes + p * (u64)(4 * PLANES), init_base, p, q, lane);
        float scale, bias;
        K::at(row + scales, row + supers, sb, scale, bias);
        if constexpr (IS_DUAL_BANK) {
            const int v_lo = decode_bank<BANK1_PLANES>(
                row + high + p * (u64)(4 * BANK1_PLANES), init_base + INIT0_BYTES, p, q, lane);
            const float rel_mult = K::rel_mult_at(row + supers, sb);
            return scale * fmaf(rel_mult, (float)v_lo, (float)v_hi);
        }
        float out = scale * (float)v_hi;
        if constexpr (RES_BITS == 2) {
            const u32 byte = u8_at(row + high + p * 8ull + (within >> 2));
            const int c = (int)((byte >> (2u * (within & 3u))) & 3u);
            out = fmaf(bias, (float)(2 * c - 3), out);
        } else if constexpr (RES_BITS == 4) {
            const u32 byte = u8_at(row + high + p * 16ull + (within >> 1));
            const int c = (int)((byte >> (4u * (within & 1u))) & 0xFu);
            out = fmaf(bias, (float)(2 * c - 15), out);
        }
        return out;
    }
};
template <u32 LOW, u32 HIGH, int OFFSET, u32 TABLE, u32 GRID, u32 INDEX_BITS, u32 LANES, u32 SIGNS, u32 DELTA,
          u32 DELTA_EXPONENT, u32 SIGN_BIT, u32 SIGN_BITS, u32 DELTA_BIT, class K>
struct Decoder<SEISMIC_CODES_TRELLIS, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT,
               SIGN_BIT, SIGN_BITS, DELTA_BIT, K> {
    typedef Trellis<(int)LOW, (int)HIGH, GRID, K> type;
};

} // namespace detail

} // namespace rows16
