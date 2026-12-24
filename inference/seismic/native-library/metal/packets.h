// Seismic native library (Metal): packet decoders for weights stored in the
// `rows16` layout, and weight slot bindings. `#include <seismic/packets.h>`.
// Dense element types are `element` (<seismic/element.h>).
//
// A packet is 32 consecutive logical elements of one weight row: its slice of
// each row plane (its codes in the low code plane, their high bits in the
// high plane, or its four grid entries; its local coefficient codes and its
// factors). A packet is consumed in four 8-element sub-steps. Each sub-step
// decodes its codes as exact small integers in two float4s, `even` (elements
// 0,2,4,6) and `odd` (1,3,5,7), by splitting code bytes on nibble boundaries:
// no per-element shifts, no activation prescale, and every decoded value is an
// exact integer, so no rounding or subnormal case exists in the decode. Code
// bytes become floats without integer conversions (`byte_floats`): the M = 1
// projections are bound by the decode's instruction issue, and an integer
// conversion costs several times a half subtraction.
//
// A packet's logical value is `scale(g) * (code - zero code)`, plus a
// stored bias(g), for its coefficient group g, dequantized with one F32
// rounding: as product operands (`values`, where a zero is +0) or exactly
// (`exact_values`, `pair_values`).
//
// The library's surface is this namespace's names outside `packets::detail`:
// the packet interface (`Packet`, `Dense`, `Block`, `value_at`),
// the matrix a kernel addresses a bound weight by (`Matrix`, its rows
// `Located`), the bit primitives a kernel's own decoder is built on
// (`split_nibbles`, `byte_floats`, `unsigned_bytes`, `code_pair`, `power2`),
// the per-form readers (<seismic/forms.h>) and the slot bindings below.
// How a format is laid out and decoded (its code planes, interpretations,
// grids, codebooks and coefficients) is `packets::detail`, which no kernel
// names: a reader of a code class is written once, here, against the one
// description of where its bits are (`detail::Fields`, `detail::Entries`,
// `detail::Grid`).
//
// Weight tensors are bound to slots before this file is included:
//     #define KERNEL_W0 SEISMIC_GATE_WEIGHT
// which defines `packets::W0` (the decoder of the bound representation) and
// `KERNEL_W0_LAYOUT(k)` (its `Rows16` geometry for rows of `k` logical
// values). Slots W0..W3 exist. A bound weight is dense (f32, bf16, f16) or
// packed in the rows16 or rows32 layout.
//
// The bound weights are read in one address space (<seismic/slab.h>): a
// host-written port's where any slot is bound to one, so a record the host
// landed is read as the host last wrote it. `weight_bytes` addresses a
// weight's bytes; `slab::as` reads them as another type.

#include <seismic/element.h>
#include <seismic/slab.h>
#include <seismic/producers.h>
#include <seismic/tables.h>

namespace packets {

// A launch that runs only while nothing lands in its records defines
// PACKETS_CONFIG_PLAIN_RECORDS before this file: plain loads read them.
#ifdef PACKETS_CONFIG_PLAIN_RECORDS
typedef slab::space<false> space;
#else
typedef slab::space<ELEMENT_HAS(KERNEL_W0, _HOST_WRITTEN) || ELEMENT_HAS(KERNEL_W1, _HOST_WRITTEN)
    || ELEMENT_HAS(KERNEL_W2, _HOST_WRITTEN) || ELEMENT_HAS(KERNEL_W3, _HOST_WRITTEN)
    || ELEMENT_HAS(KERNEL_W4, _HOST_WRITTEN) || ELEMENT_HAS(KERNEL_W5, _HOST_WRITTEN)
    || ELEMENT_HAS(KERNEL_W6, _HOST_WRITTEN) || ELEMENT_HAS(KERNEL_W7, _HOST_WRITTEN)> space;
#endif
typedef space::pointer<const uchar> weight_bytes;

// ---------------------------------------------------------------------------
// Weight row geometry. `stride` is the byte distance between rows; plane
// offsets are within a row. Planes a representation lacks are unused.
//
// `tile` is the rows of one row tile: 1 for `rows16` and dense rows, 32 for
// `rows32`, whose code planes are interleaved across the tile (unit `u` of
// the tile's row `r` follows unit `u` of row `r - 1`) and whose coefficient
// planes hold the tile's rows one after another, each row's bytes contiguous
// (`scales_row`, `supers_row` bytes a row). A row is then addressed by its
// tile's base and `r`, which the geometry of that row carries (`of`): a code
// plane address is `at(row, plane, unit bytes, unit)`, a coefficient address
// `scale_at(row, offset)` or `super_at(row, offset)`.

struct Rows16 {
    ulong stride;
    ulong codes;    // the low code plane, the grid entries or the values (dense)
    ulong high;     // the high code plane
    ulong scales;   // the local coefficient codes
    ulong supers;   // the direct coefficients or the factors
    uint tile;
    uint r;
    ulong scales_row;
    ulong supers_row;

    // Row `n`'s base (its tile's first row) from the tensor's `base`.
    weight_bytes base_of(weight_bytes base, ulong n) const {
        return base + (n - n % tile) * stride;
    }
    // This geometry for row `n`.
    Rows16 of(ulong n) const {
        Rows16 row = *this;
        row.r = uint(n % tile);
        return row;
    }
    // Unit `unit` (of `bytes` bytes) of the code plane at row offset `plane`.
    // A tile's planes are below 4 GB, so the offset inside one is 32-bit
    // arithmetic, and the row's share (everything but the unit's step) is
    // one loop-invariant address: 64-bit index arithmetic on every load
    // costs a decode lane several instructions a packet.
    weight_bytes at(weight_bytes row, ulong plane, ulong bytes, ulong unit) const {
        return (row + plane * tile + ulong(r * uint(bytes))) + ulong(uint(unit) * (tile * uint(bytes)));
    }
    // Byte `offset` of this row's share of the scales and of the supers
    // plane.
    weight_bytes scale_at(weight_bytes row, ulong offset) const {
        return (row + scales * tile + ulong(r * uint(scales_row))) + ulong(uint(offset));
    }
    weight_bytes super_at(weight_bytes row, ulong offset) const {
        return (row + supers * tile + ulong(r * uint(supers_row))) + ulong(uint(offset));
    }
};

// A row as the packet decoders address it: its row tile's base (`Rows16::base_of`)
// and its geometry (`Rows16::of`).
struct Located {
    weight_bytes row;
    Rows16 geometry;
};

// ---------------------------------------------------------------------------
// Bit primitives: the operations a decoder of codes held in registers is
// built on, the library's own and a kernel's (an engine format's decoder).

// A word's nibbles: those of its bytes' low halves (`even`) and high halves
// (`odd`), each in its byte.
inline void split_nibbles(uint word, thread uint &even, thread uint &odd) {
    even = word & 0x0f0f0f0fu;
    odd = (word >> 4) & 0x0f0f0f0fu;
}

// The four bytes of `word` as exact floats, less `offset - 1024`: alternate
// bytes become the low mantissa bits of a half2 whose exponent makes each
// lane 1024 + byte, and one half subtraction removes `offset`.
inline float4 byte_floats(uint word, half offset) {
    half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(offset);
    return float4(even.x, odd.x, even.y, odd.y);
}
inline float4 unsigned_bytes(uint word) { return byte_floats(word, 1024.0h); }

// Two codes (each below 1024; the second in bits 16..) as exact floats, the
// same way.
inline float2 code_pair(uint two, half offset) {
    return float2(as_type<half2>(two | 0x64006400u) - half2(offset));
}

// 2^N, exactly.
template <int N>
constexpr float power2() {
    return N >= 0 ? float(1u << uint(N)) : 1.0f / float(1u << uint(-N));
}

namespace detail {

// The eight WIDTH-bit codes (WIDTH 1 or 2) of an 8 WIDTH-bit field, codes
// 0,2,4,6 in bytes 0..3 of `even` and 1,3,5,7 in those of `odd`, at bit AT
// of each byte: the field's halves move to bits 0 and 16, each half's two
// quarters to two bytes, and a byte's two codes apart.
template <uint WIDTH, uint AT>
inline void split_fields(uint field, thread uint &even, thread uint &odd) {
    static_assert(WIDTH == 1u || WIDTH == 2u, "a byte holds two codes of a quarter field");
    constexpr uint code = (1u << WIDTH) - 1u;
    uint t = (field | (field << (16u - 4u * WIDTH))) & (((1u << (4u * WIDTH)) - 1u) * 0x00010001u);
    t = (t | (t << (8u - 2u * WIDTH))) & (((1u << (2u * WIDTH)) - 1u) * 0x01010101u);
    even = (t & (code * 0x01010101u)) << AT;
    if constexpr (AT >= WIDTH)
        odd = (t & ((code << WIDTH) * 0x01010101u)) << (AT - WIDTH);
    else
        odd = (t & ((code << WIDTH) * 0x01010101u)) >> (WIDTH - AT);
}

// A packet's 32 bytes of 8-bit codes, steps 0..1 and 2..3.
struct Bytes32 {
    uint4 first;
    uint4 second;
};

// A plane of WIDTH-bit codes (WIDTH 1, 2, 4 or 8): the one description of
// where a plane's bits are, which every reader of a code plane is written
// against. A packet's 32 codes are its unit of `unit_bytes` (4 WIDTH) bytes
// in the plane (unit p of the plane at row offset `plane`); step (chunk) s's
// eight codes are the WIDTH bytes from byte WIDTH s of the unit (`chunk`),
// and code i of a step is at bit WIDTH i of them. Its readers, one per
// register shape:
// - the step: a packet's words (`load`) and step s's field of them (`step`,
//   below 8 bits a code);
// - the pair: a step's codes 2j and 2j + 1, the 2 WIDTH bits from bit
//   2 WIDTH j of its field (`pair`, below 8 bits a code);
// - the lane: chunk k's place in a located row's plane (`at`, a 32-bit
//   offset from the tensor), its bytes alone (`fetch`, of packet g, INDEXED
//   from the place or from the place's and the packet's sum), and those
//   spread so that codes p and p + 4 are the two halves of a word
//   (`spread`, `lane_pair`; `lane_in_place` leaves them where they are).
template <uint WIDTH>
struct Fields {
    static_assert(WIDTH == 1u || WIDTH == 2u || WIDTH == 4u || WIDTH == 8u, "a plane's codes are 1, 2, 4 or 8 bits");
    static constant constexpr uint unit_bytes = 4u * WIDTH;
    // A step's field: its bits, and the steps of one word of a packet's.
    static constant constexpr uint step_bits = 8u * WIDTH;
    static constant constexpr uint word_steps = WIDTH < 8u ? 32u / step_bits : 1u;
    typedef metal::conditional_t<WIDTH == 1u, uchar,
        metal::conditional_t<WIDTH == 2u, ushort, metal::conditional_t<WIDTH == 4u, uint, uint2>>> chunk;
    typedef metal::conditional_t<WIDTH == 1u, uint,
        metal::conditional_t<WIDTH == 2u, uint2, metal::conditional_t<WIDTH == 4u, uint4, Bytes32>>> words;
    static words load(weight_bytes row, Rows16 layout, ulong plane, uint p) {
        if constexpr (WIDTH == 8u) {
            const auto codes = slab::as<uint4>(layout.at(row, plane, ulong(unit_bytes), p));
            words w;
            w.first = codes[0];
            w.second = codes[1];
            return w;
        } else {
            return *slab::as<words>(layout.at(row, plane, ulong(unit_bytes), p));
        }
    }
    static uint step(words w, uint s) {
        static_assert(WIDTH < 8u, "a step's field is a word's");
        if constexpr (word_steps == 4u)
            return (w >> (step_bits * s)) & ((1u << step_bits) - 1u);
        else if constexpr (word_steps == 2u)
            return (w[s / 2u] >> (step_bits * (s % 2u))) & ((1u << step_bits) - 1u);
        else
            return w[s];
    }
    // Always inlined: as a call, the batched GEMV of 4 + 1-bit codes
    // compiles to other code (M4 Pro, q5g32s `dense_output_batch`, +160 B).
    __attribute__((always_inline)) static uint pair(words w, uint s, uint j) {
        static_assert(WIDTH < 8u, "a pair is two codes of a step's field");
        constexpr uint mask = (1u << (2u * WIDTH)) - 1u;
        if constexpr (word_steps == 4u)
            return (w >> (step_bits * s + 2u * WIDTH * j)) & mask;
        else if constexpr (word_steps == 2u)
            return (w[s / 2u] >> (step_bits * (s % 2u) + 2u * WIDTH * j)) & mask;
        else
            return (w[s] >> (2u * WIDTH * j)) & mask;
    }
    // A lane's place of chunk k in a row's plane whose first unit is at
    // `unit0` (`Matrix::codes_at`, `high_at`, of `unit_bytes`).
    static uint at(uint unit0, uint k) { return unit0 + k * WIDTH; }
    // A load INDEXED from the lane's place (a base and a 32-bit index of its
    // chunks), as the matrix GEMV's block loop takes it, or from the sum of
    // the place and the packet's 32-bit offset, as PACK's does: indexed,
    // PACK over q5g32s is 1.7% slower (M4 Pro, `dense_output` at M = 512,
    // 5448 against 5353 µs) and over iq4xs 1%. A row tile's rows of one
    // packet are adjacent, `tile` units apart.
    template <bool INDEXED>
    static metal::conditional_t<WIDTH == 8u, uint2, uint> fetch(weight_bytes base, uint tile, uint at, uint g) {
        if constexpr (INDEXED)
            return slab::as<chunk>(base + at)[g * 4u * tile];
        else
            return *slab::as<chunk>(base + at + g * unit_bytes * tile);
    }
    static uint spread(uint field) {
        static_assert(WIDTH < 8u, "a chunk of bytes is its words");
        if constexpr (WIDTH == 4u)
            return field;
        else
            return (field | (field << (16u - 4u * WIDTH))) & (((1u << (4u * WIDTH)) - 1u) * 0x00010001u);
    }
    static uint lane_pair(uint spread, uint p) {
        return (spread >> (WIDTH * p)) & (((1u << WIDTH) - 1u) * 0x00010001u);
    }
    // Codes p and p + 4 of a spread chunk where they are stored: code c is
    // c 2^(WIDTH p) of its half.
    static uint lane_in_place(uint spread, uint p) {
        return spread & ((((1u << WIDTH) - 1u) << (WIDTH * p)) * 0x00010001u);
    }
    // Codes p and p + 4 of a spread chunk less `zero` as exact halves, read
    // in place (`lane_in_place`, WIDTH 1 or 2): c 2^(WIDTH p) below bit 10 of
    // a half is the mantissa of 1024 + c 2^(WIDTH p), which one FMA scales
    // by 2^-(WIDTH p) and moves by 1024 + zero, exactly (both constants and
    // the result are small integers or powers of two of a half). An and, an
    // or and an FMA a pair, where a shifted pair (`lane_pair`) takes a shift
    // more.
    template <int ZERO>
    static half2 lane_operand(uint spread, uint p) {
        static_assert(WIDTH <= 2u && ZERO >= 0 && ZERO <= 1024, "a code in place and its zero fit a half's mantissa");
        const half scale = as_type<half>(ushort((15u - WIDTH * p) << 10));
        const half move = -half(float((1u << (10u - WIDTH * p)) + uint(ZERO)));
        return metal::fma(as_type<half2>(lane_in_place(spread, p) | 0x64006400u), half2(scale), half2(move));
    }
};

// Code planes (`registry::code_planes`): a low plane of LOW bits a code and a
// high plane of HIGH (`Fields`), the high bits at bit LOW of a code. `floats`
// yields a step's codes, their bytes with `mask` flipped, each first shifted
// left by AT bits within its byte, as exact floats less `offset - 1024`;
// `pair` the step's codes 2j and 2j + 1, the second in bits 16.., with
// `mask` flipped alike; `nibbles` the step's eight 4-bit codes as one word
// and `nibble_pair` its byte j (two codes), the indices a codebook reads.

// The words of a packet's codes: its low plane's (`Fields<LOW>`) and, HIGH,
// its high plane's (`Fields<HIGH>`).
template <uint LOW, uint HIGH>
struct FieldWords {
    typename Fields<LOW>::words low;
    typename Fields<HIGH>::words high;
};
template <uint LOW>
struct FieldWords<LOW, 0u> {
    typename Fields<LOW>::words low;
};

// Codes below a nibble.
template <uint LOW, uint HIGH>
struct Planes {
    static_assert(LOW < 4u, "codes below a nibble");
    typedef Fields<LOW> low_plane;
    typedef Fields<HIGH> high_plane;
    typedef FieldWords<LOW, HIGH> words;
    static words load(weight_bytes row, Rows16 layout, uint p) {
        words w;
        w.low = low_plane::load(row, layout, layout.codes, p);
        if constexpr (HIGH != 0u)
            w.high = high_plane::load(row, layout, layout.high, p);
        return w;
    }
    template <uint MASK, uint AT = 0u>
    static void floats(thread const words &w, uint step, half offset, thread float4 &even, thread float4 &odd) {
        static_assert(LOW + HIGH + AT <= 8u, "a shifted code fills at most its byte");
        if constexpr (HIGH == 0u && MASK == 0u) {
            in_place<AT>(w.low, step, offset, even, odd);
        } else {
            uint e, o;
            split_fields<LOW, AT>(low_plane::step(w.low, step), e, o);
            if constexpr (HIGH != 0u) {
                uint he, ho;
                split_fields<HIGH, LOW + AT>(high_plane::step(w.high, step), he, ho);
                e |= he;
                o |= ho;
            }
            even = byte_floats(e ^ MASK, offset);
            odd = byte_floats(o ^ MASK, offset);
        }
    }
    // A plane's step of codes c as the floats (c << AT) - (offset - 1024),
    // read where they are stored rather than shuffled into bytes
    // (`split_fields`): right shifts issue at about a third of the rate of
    // masks, selects and FMAs (M4 Pro). A 1-bit code selects its value; a
    // step's eight 2-bit codes (16 bits) split into two bytes in the halves of
    // one word (`pair = s | (s << 8)`) so codes i and i + 4 sit at bit 2i of
    // each half (below bit 10) and decode two at a time in one `half2`
    // subtraction or FMA (`code_pair_at`), cutting decode ALU in half.
    template <uint AT>
    static void in_place(typename low_plane::words w, uint step, half offset, thread float4 &even, thread float4 &odd) {
        if constexpr (LOW == 1u) {
            const float moved = float(offset) - 1024.0f;
            const float zero = -moved, one = float(1u << AT) - moved;
            for (uint j = 0; j < 4; ++j) {
                even[j] = metal::select(zero, one, (w & (1u << (low_plane::step_bits * step + LOW * (2u * j)))) != 0u);
                odd[j] = metal::select(zero, one, (w & (2u << (low_plane::step_bits * step + LOW * (2u * j)))) != 0u);
            }
        } else {
            const uint s = (w[step / 2u] >> (16u * (step & 1u))) & 0xffffu;
            const uint pair = s | (s << 8);
            const float2 c04 = code_pair_at<AT, 0>(pair, offset);
            const float2 c15 = code_pair_at<AT, 2>(pair, offset);
            const float2 c26 = code_pair_at<AT, 4>(pair, offset);
            const float2 c37 = code_pair_at<AT, 6>(pair, offset);
            even = float4(c04.x, c26.x, c04.y, c26.y);
            odd = float4(c15.x, c37.x, c15.y, c37.y);
        }
    }
    // Two 2-bit codes at bit B (0, 2, 4 or 6) of the two halves of `pair` as
    // (c << AT) - (offset - 1024): 1024 + c 2^B is exact in a half, and for
    // AT == 0 or B > 0 the scaled-and-moved result fits in one `half2`
    // subtraction or FMA exactly.
    template <uint AT, uint B>
    static float2 code_pair_at(uint pair, half offset) {
        static_assert(B <= 6u, "1024 + 3 2^B is an exact half");
        const half2 raw = as_type<half2>((pair & (0x00030003u << B)) | 0x64006400u);
        if constexpr (AT == 0u && B == 0u) {
            return float2(raw - half2(offset));
        } else if constexpr (B > 0u) {
            constexpr half scale = half(power2<int(AT) - int(B)>());
            const half moved = offset - 1024.0h;
            return float2(metal::fma(raw, half2(scale), half2(-1024.0h * scale - moved)));
        } else {
            constexpr float scale = power2<int(AT)>();
            return metal::fma(float2(raw), scale, -1024.0f * scale - (float(offset) - 1024.0f));
        }
    }
    template <uint MASK>
    static uint pair(thread const words &w, uint step, uint j) {
        uint b = low_plane::pair(w.low, step, j);
        if constexpr (HIGH != 0u) {
            uint h = high_plane::pair(w.high, step, j);
            return ((b & ((1u << LOW) - 1u)) | ((h & ((1u << HIGH) - 1u)) << LOW)
                       | (((b >> LOW) | ((h >> HIGH) << LOW)) << 16))
                ^ (MASK & 0x00ff00ffu);
        } else {
            return ((b & ((1u << LOW) - 1u)) | ((b >> LOW) << 16)) ^ (MASK & 0x00ff00ffu);
        }
    }
};

// Nibbles (`Fields<4>`) under a plane of their HIGH high bits (`Fields<HIGH>`,
// none where HIGH is 0), at bit 4 of a code.
template <uint HIGH>
struct Planes<4, HIGH> {
    typedef Fields<4> low_plane;
    typedef Fields<HIGH> high_plane;
    typedef FieldWords<4, HIGH> words;
    static words load(weight_bytes row, Rows16 layout, uint p) {
        words w;
        w.low = low_plane::load(row, layout, layout.codes, p);
        if constexpr (HIGH != 0u)
            w.high = high_plane::load(row, layout, layout.high, p);
        return w;
    }
    template <uint MASK>
    static void floats(thread const words &w, uint step, half offset, thread float4 &even, thread float4 &odd) {
        uint e, o;
        split_nibbles(low_plane::step(w.low, step), e, o);
        if constexpr (HIGH != 0u) {
            uint he, ho;
            split_fields<HIGH, 4>(high_plane::step(w.high, step), he, ho);
            e |= he;
            o |= ho;
        }
        even = byte_floats(e ^ MASK, offset);
        odd = byte_floats(o ^ MASK, offset);
    }
    template <uint MASK>
    static uint pair(thread const words &w, uint step, uint j) {
        uint b = low_plane::pair(w.low, step, j);
        if constexpr (HIGH != 0u) {
            uint h = high_plane::pair(w.high, step, j);
            return ((b & 15u) | ((h & ((1u << HIGH) - 1u)) << 4) | (((b >> 4) | ((h >> HIGH) << 4)) << 16))
                ^ (MASK & 0x00ff00ffu);
        } else {
            return ((b & 15u) | ((b >> 4) << 16)) ^ (MASK & 0x00ff00ffu);
        }
    }
    static uint nibbles(thread const words &w, uint step) {
        static_assert(HIGH == 0u, "a codebook's codes are nibbles");
        return low_plane::step(w.low, step);
    }
    static uint nibble_pair(thread const words &w, uint step, uint j) {
        static_assert(HIGH == 0u, "a codebook's codes are nibbles");
        return low_plane::pair(w.low, step, j);
    }
};

// Bytes (`Fields<8>`).
template <>
struct Planes<8, 0> {
    typedef Fields<8> low_plane;
    typedef FieldWords<8, 0> words;
    static words load(weight_bytes row, Rows16 layout, uint p) {
        words w;
        w.low = low_plane::load(row, layout, layout.codes, p);
        return w;
    }
    template <uint MASK>
    static void floats(thread const words &w, uint step, half offset, thread float4 &even, thread float4 &odd) {
        uint4 half_words = step < 2 ? w.low.first : w.low.second;
        uint base = (step & 1u) * 2u;
        float4 a = byte_floats(half_words[base] ^ MASK, offset);
        float4 b = byte_floats(half_words[base + 1] ^ MASK, offset);
        even = float4(a.x, a.z, b.x, b.z);
        odd = float4(a.y, a.w, b.y, b.w);
    }
    template <uint MASK>
    static uint pair(thread const words &w, uint step, uint j) {
        uint4 half_words = step < 2 ? w.low.first : w.low.second;
        uint word = half_words[(step & 1u) * 2u + (j >> 1)];
        uint flipped = (word ^ MASK) >> ((j & 1u) * 16u);
        return (flipped & 0xffu) | ((flipped & 0xff00u) << 8);
    }
};

// The bits `[bit, bit + WIDTH)` (WIDTH < 32, `bit` a multiple of WIDTH)
// of consecutive little-endian words `w` held in registers: one word where
// WIDTH divides 32, so that no field spans two, else the two words it may
// span.
template <uint WIDTH, typename V>
inline uint word_bits(V w, uint bit) {
    const uint word = bit >> 5, shift = bit & 31u;
    if constexpr (32u % WIDTH == 0u)
        return (w[word] >> shift) & ((1u << WIDTH) - 1u);
    else
        return ((w[word] >> shift) | (shift + WIDTH > 32u ? w[word + 1u] << (32u - shift) : 0u))
            & ((1u << WIDTH) - 1u);
}

// The bits `[bit, bit + WIDTH)` (WIDTH < 32, `bit` a multiple of WIDTH) of
// the little-endian byte plane at `plane`, read from memory as the fewest
// bytes a field at such a bit can span: a field starts at a multiple of
// gcd(WIDTH, 8) bits into its byte. A whole aligned field of 8 or 16 bits is
// one load; any other is that many byte loads. A field read alone costs a
// decode lane its address arithmetic and loads on every packet, so it is
// addressed from `bit` directly.
template <uint WIDTH>
inline uint plane_bits(weight_bytes plane, uint bit) {
    constexpr uint lowest = WIDTH & (0u - WIDTH), step = lowest < 8u ? lowest : 8u;
    static_assert(8u - step + WIDTH <= 32u, "a field read alone spans at most four bytes");
    constexpr uint bytes = (8u - step + WIDTH + 7u) / 8u;
    weight_bytes at = plane + (bit >> 3);
    if constexpr (WIDTH == 8u)
        return at[0];
    else if constexpr (WIDTH == 16u)
        return *slab::as<ushort>(at);
    else {
        uint word = 0u;
        for (uint i = 0; i < bytes; ++i)
            word |= uint(at[i]) << (8u * i);
        return (word >> (bit & 7u)) & ((1u << WIDTH) - 1u);
    }
}

// The reader of one entry of every packet (`Entries::chunk_of`): its byte
// `offset` in a packet's unit of the grids plane, and the bit `shift` of its
// bytes there and `high_shift` of its bits in the unit of the grid high
// plane (`Entries::chunk_entry`, from the units at `offset`).
struct EntryChunk {
    uint offset;
    uint shift;
    uint high_shift;
};

// Grid entries: a packet's four entries, the code plane of a grid code
// (`Grid`), entry `step` the step's: their BYTES whole bytes in the grids
// plane and, HIGH, their HIGH further bits in the grid high plane, entry e's
// at bit HIGH e of the packet's (`registry::RowPlaneContent::GridHigh`).
template <uint BYTES, uint HIGH = 0u>
struct Entries {
    static_assert(HIGH == 2u || HIGH == 4u, "a packet's high entry bits are one or two bytes");
    typedef Entries<BYTES> low_plane;
    typedef metal::conditional_t<HIGH == 2u, uchar, ushort> high_bits;
    struct words {
        typename low_plane::words low;
        uint high;
    };
    static words load(weight_bytes row, Rows16 layout, uint p) {
        words w;
        w.low = low_plane::load(row, layout, p);
        w.high = *slab::as<high_bits>(layout.at(row, layout.high, HIGH / 2u, p));
        return w;
    }
    static uint entry(thread const words &w, uint step) {
        return low_plane::entry(w.low, step) | (((w.high >> (HIGH * step)) & ((1u << HIGH) - 1u)) << (8u * BYTES));
    }
    // A reader of one entry of every packet (`EntryChunk`): its units are
    // `unit_bytes` of the grids plane and `high_bytes` of the grid high
    // plane a packet.
    static constexpr uint unit_bytes() { return 4u * BYTES; }
    static constexpr uint high_bytes() { return HIGH / 2u; }
    static EntryChunk chunk_of(uint e) {
        EntryChunk chunk = low_plane::chunk_of(e);
        chunk.high_shift = HIGH * e;
        return chunk;
    }
    static uint chunk_entry(weight_bytes low, weight_bytes high, EntryChunk chunk) {
        return low_plane::chunk_entry(low, high, chunk)
            | ((uint(*slab::as<high_bits>(high)) >> chunk.high_shift) & ((1u << HIGH) - 1u))
            << (8u * BYTES);
    }
};

template <>
struct Entries<1> {
    typedef uint words;
    static words load(weight_bytes row, Rows16 layout, uint p) {
        return *slab::as<uint>(layout.at(row, layout.codes, 4ul, p));
    }
    static uint entry(words e, uint step) { return (e >> (8u * step)) & 0xffu; }
    static constexpr uint unit_bytes() { return 4u; }
    static constexpr uint high_bytes() { return 0u; }
    static EntryChunk chunk_of(uint e) { return EntryChunk{e, 0u, 0u}; }
    static uint chunk_entry(weight_bytes low, weight_bytes,EntryChunk) { return low[0]; }
};

template <>
struct Entries<2> {
    typedef uint2 words;
    static words load(weight_bytes row, Rows16 layout, uint p) {
        return *slab::as<uint2>(layout.at(row, layout.codes, 8ul, p));
    }
    static uint entry(words e, uint step) { return (e[step >> 1] >> (16u * (step & 1u))) & 0xffffu; }
    static constexpr uint unit_bytes() { return 8u; }
    static constexpr uint high_bytes() { return 0u; }
    static EntryChunk chunk_of(uint e) { return EntryChunk{2u * e, 0u, 0u}; }
    static uint chunk_entry(weight_bytes low, weight_bytes,EntryChunk) {
        return *slab::as<ushort>(low);
    }
};

template <>
struct Entries<3> {
    typedef uint3 words;
    static words load(weight_bytes row, Rows16 layout, uint p) {
        return uint3(*slab::as<packed_uint3>(layout.at(row, layout.codes, 12ul, p)));
    }
    // Entry `step` at bit 24 * step of the packet's three words.
    static uint entry(words e, uint step) { return word_bits<24>(e, 24u * step); }
    static constexpr uint unit_bytes() { return 12u; }
    static constexpr uint high_bytes() { return 0u; }
    // Entry e's bytes 3 e .. 3 e + 2 of the unit's three words, by one load
    // of the two words it spans (or ends in).
    static EntryChunk chunk_of(uint e) {
        const uint word = min(3u * e / 4u, 1u);
        return EntryChunk{4u * word, 24u * e - 32u * word, 0u};
    }
    static uint chunk_entry(weight_bytes low, weight_bytes,EntryChunk chunk) {
        const ulong words = as_type<ulong>(uint2(*slab::as<packed_uint2>(low)));
        return uint(words >> chunk.shift) & 0xffffffu;
    }
};

// Elastic Matryoshka SignSwap trellis code planes: PLANES (1..4) binary-weighted
// L=10, K=4, V=4 trellis streams per 256-value superblock (8 packets of 32
// values, PLANES LE u32 words per packet = 4 * PLANES bytes/packet in `codes`,
// and ceil(10 * PLANES / 8) bytes of packed 10-bit initial states per superblock
// in `scales`).
template <uint PLANES, uint RES_BITS>
struct TrellisWords {
    uint w[PLANES];
    uint carry[PLANES];
    uint res[RES_BITS];
    float rel_scale;
};
template <uint PLANES>
struct TrellisWords<PLANES, 0u> {
    uint w[PLANES];
    uint carry[PLANES];
};

template <uint PLANES, uint RES_BITS = 0u>
struct TrellisPlanes {
    static_assert(PLANES >= 1u && PLANES <= 4u, "Elastic trellis has 1 to 4 planes");
    static_assert(RES_BITS == 0u || RES_BITS == 2u || RES_BITS == 4u, "Elastic residual is 0, 2, or 4 bits");
    static constant constexpr uint planes = PLANES;
    static constant constexpr uint res_bits = RES_BITS;
    static constant constexpr uint init_bytes = (10u * PLANES + 7u) / 8u;
    static constant constexpr uint unit_bytes = 4u * PLANES;
    static constant constexpr uint res_unit_bytes = 4u * RES_BITS;
    typedef TrellisWords<PLANES, RES_BITS> words;
    static void load_res(weight_bytes row, Rows16 layout, uint p, thread words &out) {
        if constexpr (RES_BITS == 2u) {
            const uint2 r = *slab::as<uint2>(layout.at(row, layout.high, 8ul, p));
            out.res[0] = r.x;
            out.res[1] = r.y;
        } else if constexpr (RES_BITS == 4u) {
            const uint4 r = *slab::as<uint4>(layout.at(row, layout.high, 16ul, p));
            out.res[0] = r.x;
            out.res[1] = r.y;
            out.res[2] = r.z;
            out.res[3] = r.w;
        }
    }
    static float read_rel_scale(weight_bytes row, Rows16 layout, uint p) {
        if constexpr (RES_BITS > 0u) {
            const uchar raw = layout.super_at(row, ulong(p >> 3) * 2ul + 1ul)[0] & 0x7fu;
            const uint e = uint(raw) >> 3, m = uint(raw) & 7u;
            const float normal = as_type<float>(((e + 116u) << 23) | (m << 20));
            return raw == 0x7fu ? as_type<float>(0x7fc00000u) : e == 0u ? float(m) * (1.0f / 8192.0f) : normal;
        } else {
            return 0.0f;
        }
    }
    static void load_init(weight_bytes at, thread uint (&carry)[PLANES]) {
        ulong bits = 0ul;
        if constexpr (PLANES == 1u) {
            // init_bytes == 2: 2-byte aligned, single ushort load.
            bits = ulong(*slab::as<ushort>(at));
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < init_bytes; ++i)
                bits |= ulong(at[i]) << (8u * i);
        }
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < PLANES; ++k)
            carry[k] = uint((bits >> (10u * k)) & 0x3fful);
    }
    static void load_words(weight_bytes at, thread uint (&w)[PLANES]) {
        if constexpr (PLANES == 1u) {
            w[0] = *slab::as<uint>(at);
        } else if constexpr (PLANES == 2u) {
            const uint2 v = *slab::as<uint2>(at);
            w[0] = v.x;
            w[1] = v.y;
        } else {
            // Scalar u32 loads avoid register-pair alignment pressure on Apple GPU
            // (M5 G17) when PLANES >= 3 in paired gate/up GEMV and NAX GEMM.
            _Pragma("clang loop unroll(full)")
            for (uint k = 0; k < PLANES; ++k)
                w[k] = *slab::as<uint>(at + ulong(4u * k));
        }
    }
    static void load_prev_carry(weight_bytes prev, thread uint (&carry)[PLANES]) {
        uint pw[PLANES];
        load_words(prev, pw);
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < PLANES; ++k)
            carry[k] = pw[k] & 0x3ffu;
    }
    // Load packet `p` of a row owned cooperatively by a `LANES`-wide lane group
    // (`sub = lane % LANES`, consecutive lanes owning consecutive packets):
    // shares `carry` from `lane - 1` via `simd_shuffle_up` whenever `sub != 0`
    // and `(p & 7u) != 0u`, halving global weight loads.
    static words load_simd(weight_bytes row, Rows16 layout, uint p, uint sub) {
        words out;
        load_words(layout.at(row, layout.codes, ulong(unit_bytes), p), out.w);
        uint up[PLANES];
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < PLANES; ++k)
            up[k] = metal::simd_shuffle_up(out.w[k], 1) & 0x3ffu;
        if ((p & 7u) == 0u) {
            load_init(layout.scale_at(row, ulong(p >> 3) * ulong(init_bytes)), out.carry);
        } else if (sub != 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint k = 0; k < PLANES; ++k)
                out.carry[k] = up[k];
        } else {
            load_prev_carry(layout.at(row, layout.codes, ulong(unit_bytes), p - 1u), out.carry);
        }
        if constexpr (RES_BITS > 0u) {
            load_res(row, layout, p, out);
            out.rel_scale = read_rel_scale(row, layout, p);
        }
        return out;
    }
    static words load(weight_bytes row, Rows16 layout, uint p) {
        words out;
        load_words(layout.at(row, layout.codes, ulong(unit_bytes), p), out.w);
        if ((p & 7u) == 0u) {
            load_init(layout.scale_at(row, ulong(p >> 3) * ulong(init_bytes)), out.carry);
        } else {
            load_prev_carry(layout.at(row, layout.codes, ulong(unit_bytes), p - 1u), out.carry);
        }
        if constexpr (RES_BITS > 0u) {
            load_res(row, layout, p, out);
            out.rel_scale = read_rel_scale(row, layout, p);
        }
        return out;
    }
};

// Interpretations of codes: a step's codes (`codes`) and the exact values of
// two (`pair`), with the code of value zero (`zero`, 0 where codes are their
// values). A linear code is its bytes with MASK flipped (two's complement
// bytes become offset binary), whose code of value zero is ZERO. `codes` are the flipped bytes themselves: 1024 + byte
// less 1024, a half subtraction the compiler issues as a conversion, where
// any other constant costs a subtraction more a step (M4 Pro, prefill
// `attention_project` staging q6k: 9.74 against 9.54 ms); a product
// operand takes the zero off as the exact bias -(zero scale)
// (`Packet::values`). `pair` and `centered` (the codes less the zero code,
// which an exact or factored decode takes) take it off in their half
// subtraction, so a value of zero keeps its sign.
template <uint MASK, int ZERO>
struct Linear {
    static_assert(ZERO >= 0 && (ZERO & (ZERO - 1)) == 0, "a zero code is a power of two: -(zero scale) is exact");
    static constant constexpr int zero = ZERO;
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        P::template floats<MASK>(w, step, 1024.0h, even, odd);
    }
    template <typename P>
    static void centered(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        P::template floats<MASK>(w, step, half(1024 + ZERO), even, odd);
    }
    template <typename P>
    static float2 pair(thread const typename P::words &w, uint step, uint j) {
        return code_pair(P::template pair<MASK>(w, step, j), half(1024 + ZERO));
    }
};

// The linear interpretations (`registry::CodeInterpretation`): codes whose
// value zero is code Z (`Offset<Z>`, of which `Unsigned` is Z = 0), and
// two's complement bytes (`Twos`), whose flipped sign bits map -128..127
// onto 0..255.
template <int ZERO>
using Offset = Linear<0u, ZERO>;
typedef Offset<0> Unsigned;
typedef Linear<0x80808080u, 128> Twos;

// Odd codes `2 (c - K) + 1` (`registry::CodeInterpretation::Odd`): the
// codes doubled in their bytes (shifted left a bit) and moved by 1 - 2K in
// the half subtraction that makes them floats, exactly.
template <int K>
struct OddCodes {
    static_assert(-512 < K && K < 512, "the moved code's offset, 1023 + 2K, is an exact half");
    static constant constexpr int zero = 0;
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        P::template floats<0u, 1u>(w, step, half(1023 + 2 * K), even, odd);
    }
    template <typename P>
    static float2 pair(thread const typename P::words &w, uint step, uint j) {
        return metal::fma(code_pair(P::template pair<0u>(w, step, j), 1024.0h), float2(2.0f), float2(float(1 - 2 * K)));
    }
};

inline void table_codes(constant float *table, uint word, thread float4 &even, thread float4 &odd) {
    even = float4(table[word & 15u], table[(word >> 8) & 15u], table[(word >> 16) & 15u],
        table[(word >> 24) & 15u]);
    odd = float4(table[(word >> 4) & 15u], table[(word >> 12) & 15u], table[(word >> 20) & 15u],
        table[word >> 28]);
}

// Codebook ID's 4-bit codes (`codebooks::table<ID>`, exact integers).
template <uint ID>
struct Table {
    static constant constexpr int zero = 0;
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        table_codes(codebooks::table<ID>::values(), P::nibbles(w, step), even, odd);
    }
    template <typename P>
    static float2 pair(thread const typename P::words &w, uint step, uint j) {
        uint b = P::nibble_pair(w, step, j);
        return float2(codebooks::table<ID>::values()[b & 15u], codebooks::table<ID>::values()[b >> 4]);
    }
};

// E4M3 bytes (`registry::ValueCodes::E4m3`) in a plane of bytes
// (`Planes<8, 0>`): each code its exact value, its sign kept on a zero, and
// both NaN codes (S.1111.111) the registry's one NaN, 0x7fc00000.
struct E4M3Codes {
    static constant constexpr int zero = 0;
    // The two codes of `two` (bits 0.. and 16.., `Planes<8, 0>::pair`), as
    // CUDA's `E4M3::operands` forms them: a code's magnitude bits
    // (e e e e m m m) at an F16's low exponent bits and top mantissa bits
    // read 2^-8 times its value, for e = 0 the F16's subnormal, so one exact
    // scaling by 2^8 forms it; its sign bit is the F16's but a NaN code's,
    // and a NaN code's magnitude, which alone carries into bit 7 when
    // incremented, takes the F16 quiet NaN 0x7e00 (F32 0x7fc00000).
    static half2 halves_of(uint two) {
        const uint magnitude = two & 0x007f007fu;
        const uint nan = ((magnitude + 0x00010001u) >> 7) & 0x00010001u;
        const uint halves = (magnitude << 7) | (((two & 0x00800080u) << 8) & ~(nan * 0x8000u)) | nan * 0x7e00u;
        return as_type<half2>(halves);
    }
    static float2 pair_of(uint two) {
        return float2(halves_of(two)) * 256.0f;
    }
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        static_assert(metal::is_same_v<P, Planes<8, 0>>, "E4M3 codes are a plane of bytes");
        for (uint j = 0; j < 4u; ++j) {
            const float2 two = pair_of(P::template pair<0u>(w, step, j));
            even[j] = two.x;
            odd[j] = two.y;
        }
    }
    template <typename P>
    static float2 pair(thread const typename P::words &w, uint step, uint j) {
        return pair_of(P::template pair<0u>(w, step, j));
    }
};

// Grid codes (`registry::GridCodes`): an entry's LANES-value grid points
// (`grids::table<GRID>`, its first INDEX_BITS-bit index lowest) and, past its
// indices, its signs (SIGNS, `registry::GridSigns`, from entry bit
// SIGN_BIT, SIGN_BITS of them): seven sign bits completed by an eighth of
// even parity, eight sign bits, or none, the points' bytes then two's
// complement values; then, DELTA, a delta bit (entry bit DELTA_BIT): the
// code is 2^DELTA_EXPONENT v + 1, or - 1 where the bit is set. The bits are
// the registry's (`_CODES_GRID_SIGN_BIT`, `_CODES_GRID_SIGN_BITS`,
// `_CODES_GRID_DELTA_BIT`).
template <uint GRID, uint INDEX_BITS, uint LANES>
struct Points;

template <uint GRID, uint INDEX_BITS>
struct Points<GRID, INDEX_BITS, 8> {
    static uint2 point(uint entry) { return grids::table<GRID>::points()[entry & ((1u << INDEX_BITS) - 1u)]; }
};

template <uint GRID, uint INDEX_BITS>
struct Points<GRID, INDEX_BITS, 4> {
    static uint2 point(uint entry) {
        constant uint *points = grids::table<GRID>::points();
        return uint2(points[entry & ((1u << INDEX_BITS) - 1u)],
            points[(entry >> INDEX_BITS) & ((1u << INDEX_BITS) - 1u)]);
    }
};

// Four sign bits as byte masks (bit i: byte i all ones), which sign four
// magnitudes as bytes of their values + 128: 128 + m - (2 m & mask), with
// no byte carry or borrow for magnitudes below 128 (every grid's). A table:
// spreading the bits by integer multiplies costs a decode lane more than
// the lookup.
constant uint sign_bytes[16] = {0x00000000u, 0x000000ffu, 0x0000ff00u, 0x0000ffffu, 0x00ff0000u, 0x00ff00ffu, 0x00ffff00u, 0x00ffffffu, 0xff000000u, 0xff0000ffu, 0xff00ff00u, 0xff00ffffu, 0xffff0000u, 0xffff00ffu, 0xffffff00u, 0xffffffffu};

// Four magnitudes (bytes of `word`) under sign bits `signs` (bit i: byte i),
// as bytes of their values + 128.
inline uint signed_bytes(uint word, uint signs) {
    return 0x80808080u + word - ((word << 1) & sign_bytes[signs]);
}

// The eight lane sign bits of an entry's seven: the eighth makes the count of
// set bits even.
inline uint grid_signs(uint signs) { return signs | ((popcount(signs) & 1u) << 7); }

template <uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA, uint DELTA_EXPONENT, uint SIGN_BIT,
    uint SIGN_BITS, uint DELTA_BIT>
struct Grid {
    static_assert(SIGNS == SEISMIC_GRID_SIGNS_PARITY_PLUS7 || SIGNS == SEISMIC_GRID_SIGNS_EXPLICIT8 ||
        SIGNS == SEISMIC_GRID_SIGNS_NONE, "a grid entry's signs are parity, explicit or none");
    static_assert(DELTA || DELTA_EXPONENT == 0u, "a delta exponent is a delta's");
    static_assert(!DELTA || SIGNS == SEISMIC_GRID_SIGNS_NONE, "a delta moves signed points (`moved_points`)");
    static constant constexpr int zero = 0;
    typedef Points<GRID, INDEX_BITS, LANES> points;
    static constexpr bool signed_points() { return SIGNS == SEISMIC_GRID_SIGNS_NONE; }
    // Each byte of `word`'s signed points (bytes where `lanes` has a 1) times
    // 2^S, exactly: every grid scaled so holds points small enough
    // (`repr::scaled_grid_points_fit_their_bytes`).
    template <uint S>
    static uint scaled_bytes(uint word, uint lanes) {
        static_assert(S < 8u, "a scaled point stays within its byte");
        return (word << S) & (((0xffu << S) & 0xffu) * lanes);
    }
    // Eight signed points of `entry` times 2^S plus `move` (a small integer),
    // exactly: offset binary bytes whose half subtraction takes the move off
    // with their offset, so a move costs a step one subtraction.
    template <uint S>
    static void moved_points(uint entry, half move, thread float4 &even, thread float4 &odd) {
        static_assert(signed_points(), "a move adds to signed points");
        if constexpr (grids::trits<GRID>::any) {
            // Lanes of -1, 0 and 1 as 2-bit codes, value + 1 (`trits`),
            // spread to bytes at bit S: the half subtraction takes 2^S off
            // with the move's offset.
            uint even_codes, odd_codes;
            split_fields<2u, S>(grids::trits<GRID>::codes()[entry & ((1u << INDEX_BITS) - 1u)], even_codes, odd_codes);
            const half offset = half(1024u + (1u << S)) - move;
            even = byte_floats(even_codes, offset);
            odd = byte_floats(odd_codes, offset);
        } else {
            const uint2 point = points::point(entry);
            const half offset = 1152.0h - move;
            const float4 low = byte_floats(scaled_bytes<S>(point.x, 0x01010101u) ^ 0x80808080u, offset);
            const float4 high = byte_floats(scaled_bytes<S>(point.y, 0x01010101u) ^ 0x80808080u, offset);
            even = float4(low.x, low.z, high.x, high.z);
            odd = float4(low.y, low.w, high.y, high.w);
        }
    }
    // Whether a step's codes move (`moved`): signed points without a delta of
    // their own.
    static constexpr bool moves() { return signed_points() && !DELTA; }
    // A step's codes times 2^S plus `move` (`moved_points`).
    template <uint S, typename P>
    static void moved(thread const typename P::words &w, uint step, half move, thread float4 &even, thread float4 &odd) {
        static_assert(moves(), "moved codes are signed points without a delta");
        moved_points<S>(P::entry(w, step), move, even, odd);
    }
    static uint signs(uint entry) {
        const uint bits = (entry >> SIGN_BIT) & ((1u << SIGN_BITS) - 1u);
        if constexpr (SIGNS == SEISMIC_GRID_SIGNS_PARITY_PLUS7)
            return grid_signs(bits);
        else
            return bits;
    }
    // The delta of `entry`'s codes: -1 where its delta bit is set, else 1.
    static float delta(uint entry) { return ((entry >> DELTA_BIT) & 1u) != 0u ? -1.0f : 1.0f; }
    // Eight signed codes of an unsigned-magnitude grid entry as two half4s:
    // low = (v0, v1, v2, v3), high = (v4, v5, v6, v7). Uses FP16 `metal::select`
    // (native 16-bit pipe on Apple GPUs, 1.3-1.4x faster than 32-bit integer
    // sign-bit XOR on M4 Pro) and avoids constant-memory `sign_bytes` lookups.
    static void signed_halves(uint entry, thread half4 &low, thread half4 &high) {
        static_assert(!signed_points() && !DELTA, "signed_halves requires unsigned magnitudes");
        const uint s = signs(entry);
        const uint2 point = points::point(entry);
        const half2 le = as_type<half2>((point.x & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
        const half2 lo = as_type<half2>(((point.x >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
        const half2 he = as_type<half2>((point.y & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
        const half2 ho = as_type<half2>(((point.y >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
        const half4 mag_lo = half4(le.x, lo.x, le.y, lo.y);
        const half4 mag_hi = half4(he.x, ho.x, he.y, ho.y);
        low = metal::select(mag_lo, -mag_lo, (ushort4(s) & ushort4(1u, 2u, 4u, 8u)) != 0u);
        high = metal::select(mag_hi, -mag_hi, (ushort4(s) & ushort4(16u, 32u, 64u, 128u)) != 0u);
    }
    // The eight signed codes of `entry` (lanes 0..3 in x, 4..7 in y).
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        uint entry = P::entry(w, step);
        if constexpr (signed_points()) {
            // Two's complement bytes, their sign bits flipped to offset
            // binary, scaled and moved by the delta in their conversion.
            moved_points<DELTA_EXPONENT>(entry, DELTA ? half(delta(entry)) : 0.0h, even, odd);
        } else {
            half4 lo, hi;
            signed_halves(entry, lo, hi);
            even = float4(lo.x, lo.z, hi.x, hi.z);
            odd = float4(lo.y, lo.w, hi.y, hi.w);
        }
    }
    // Lanes 2j and 2j + 1 of the same.
    template <typename P>
    static float2 pair(thread const typename P::words &w, uint step, uint j) {
        uint entry = P::entry(w, step);
        uint2 point = points::point(entry);
        uint word = (j < 2u ? point.x : point.y) >> (16u * (j & 1u));
        float2 values;
        if constexpr (signed_points()) {
            const uint bytes = scaled_bytes<DELTA_EXPONENT>((word & 0xffu) | ((word & 0xff00u) << 8), 0x00010001u);
            values = code_pair(bytes ^ 0x00800080u, 1152.0h - (DELTA ? half(delta(entry)) : 0.0h));
        } else {
            uint s = signs(entry) >> (2u * j);
            float2 magnitudes = code_pair((word & 0xffu) | ((word & 0xff00u) << 8), 1024.0h);
            values = as_type<float2>(as_type<uint2>(magnitudes) ^ ((uint2(s, s >> 1) & 1u) << 31));
        }
        return values;
    }
};

// Elastic Matryoshka SignSwap trellis interpretation: borrow-free
// `0x10101010u - b` sign-swap over the 4 KiB pre-hashed `LUT1024_OFF8` table
// (`grids::table<GRID>::points()`) and carry-free `(acc << 1) + pk` binary
// shift-add across PLANES planes (`offset = 8 * ((1 << PLANES) - 1)`).
template <uint PLANES, uint GRID, uint RES_BITS = 0u>
struct Trellis {
    static_assert(PLANES >= 1u && PLANES <= 4u, "Elastic trellis has 1 to 4 planes");
    static_assert(RES_BITS == 0u || RES_BITS == 2u || RES_BITS == 4u, "Elastic residual is 0, 2, or 4 bits");
    static constant constexpr uint planes = PLANES;
    static constant constexpr uint res_bits = RES_BITS;
    static constant constexpr uint grid = GRID;
    static constant constexpr int offset = 8 * ((1 << PLANES) - 1);
    static constant constexpr int zero = 0;
    // Decode 4 consecutive weights of quad q (0..7) into 4 unsigned bytes in
    // `[0 .. 2 * offset]` (`value + offset`), using packed 32-bit SWAR with
    // single-multiply sign expansion (`(s << 8) - s`), borrow-free
    // `0x10101010u - b`, and carry-free `(acc << 1) + pk`.
    template <typename LutPtr>
    static uint quad_off_from(LutPtr lut, thread const uint (&w)[PLANES], thread const uint (&carry)[PLANES], uint q) {
        uint acc = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint k = 0; k < PLANES; ++k) {
            const uint raw = q < 3u
                ? ((carry[k] << (4u + 4u * q)) | (w[k] >> (28u - 4u * q)))
                : (w[k] >> (28u - 4u * q));
            const uint b = lut[raw & 0x3ffu];
            const uint s = (((raw >> 10) & 0xfu) * 0x00204081u) & 0x01010101u;
            const uint m = (s << 8) - s;
            const uint pk = (b & ~m) | ((0x10101010u - b) & m);
            acc = k == 0u ? pk : ((acc << 1) + pk);
        }
        return acc;
    }
    static uint quad_off(thread const uint (&w)[PLANES], thread const uint (&carry)[PLANES], uint q) {
        return quad_off_from(grids::table<GRID>::points(), w, carry, q);
    }
    static uint quad_off(thread const uint (&w)[PLANES], thread const uint (&carry)[PLANES], uint q,
        threadgroup const uint *lut) {
        return quad_off_from(lut, w, carry, q);
    }
    template <typename P>
    static void add_residual(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        if constexpr (RES_BITS == 2u) {
            const uint r16 = (w.res[step >> 1] >> (16u * (step & 1u))) & 0xffffu;
            const uint4 ev_c = (uint4(r16) >> uint4(0u, 4u, 8u, 12u)) & 3u;
            const uint4 od_c = (uint4(r16) >> uint4(2u, 6u, 10u, 14u)) & 3u;
            even = metal::fma(float4(int4(ev_c << 1) - 3), w.rel_scale, even);
            odd = metal::fma(float4(int4(od_c << 1) - 3), w.rel_scale, odd);
        } else if constexpr (RES_BITS == 4u) {
            const uint r32 = w.res[step];
            const uint4 ev_c = (uint4(r32) >> uint4(0u, 8u, 16u, 24u)) & 0xfu;
            const uint4 od_c = (uint4(r32) >> uint4(4u, 12u, 20u, 28u)) & 0xfu;
            even = metal::fma(float4(int4(ev_c << 1) - 15), w.rel_scale, even);
            odd = metal::fma(float4(int4(od_c << 1) - 15), w.rel_scale, odd);
        }
    }
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        const half off = half(1024 + offset);
        const float4 lo = byte_floats(quad_off(w.w, w.carry, 2u * step), off);
        const float4 hi = byte_floats(quad_off(w.w, w.carry, 2u * step + 1u), off);
        even = float4(lo.x, lo.z, hi.x, hi.z);
        odd = float4(lo.y, lo.w, hi.y, hi.w);
        add_residual<P>(w, step, even, odd);
    }
    template <typename P>
    static void codes(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd,
        threadgroup const uint *lut) {
        const half off = half(1024 + offset);
        const float4 lo = byte_floats(quad_off(w.w, w.carry, 2u * step, lut), off);
        const float4 hi = byte_floats(quad_off(w.w, w.carry, 2u * step + 1u, lut), off);
        even = float4(lo.x, lo.z, hi.x, hi.z);
        odd = float4(lo.y, lo.w, hi.y, hi.w);
        add_residual<P>(w, step, even, odd);
    }
    template <typename P>
    static float2 pair(thread const typename P::words &w, uint step, uint j) {
        const uint word = quad_off(w.w, w.carry, 2u * step + (j >> 1)) >> (16u * (j & 1u));
        float2 out = code_pair((word & 0xffu) | ((word & 0xff00u) << 8), half(1024 + offset));
        if constexpr (RES_BITS == 2u) {
            const uint r16 = (w.res[step >> 1] >> (16u * (step & 1u) + 4u * j)) & 0xfu;
            const float2 q = float2(float(int((r16 & 3u) << 1) - 3), float(int(((r16 >> 2) & 3u) << 1) - 3));
            out = metal::fma(q, w.rel_scale, out);
        } else if constexpr (RES_BITS == 4u) {
            const uint r8 = (w.res[step] >> (8u * j)) & 0xffu;
            const float2 q = float2(float(int((r8 & 0xfu) << 1) - 15), float(int(((r8 >> 4) & 0xfu) << 1) - 15));
            out = metal::fma(q, w.rel_scale, out);
        }
        return out;
    }
};

// Stored scales: `bytes` a scale; `read` one scale's value, `read2` two
// consecutive ones.
struct F16Scale {
    static constant constexpr uint bytes = 2;
    static float read(weight_bytes at) { return float(*slab::as<half>(at)); }
    static float2 read2(weight_bytes at) { return float2(*slab::as<half2>(at)); }
};
struct BF16Scale {
    static constant constexpr uint bytes = 2;
    static float read(weight_bytes at) {
        return as_type<float>(uint(*slab::as<ushort>(at)) << 16);
    }
    static float2 read2(weight_bytes at) {
        uint two = *slab::as<uint>(at);
        return float2(as_type<float>(two << 16), as_type<float>(two & 0xffff0000u));
    }
};
struct F32Scale {
    static constant constexpr uint bytes = 4;
    static float read(weight_bytes at) { return *slab::as<float>(at); }
    static float2 read2(weight_bytes at) { return *slab::as<float2>(at); }
};
// E8M0: 2^(e - 127) (e = 0 is the F32 subnormal 2^-127); 0xff is NaN.
struct E8M0Scale {
    static constant constexpr uint bytes = 1;
    static float value(uint e) { return as_type<float>(e == 0u ? 0x00400000u : e == 255u ? 0x7fc00000u : e << 23); }
    static float read(weight_bytes at) { return value(at[0]); }
    static float2 read2(weight_bytes at) {
        uint two = *slab::as<ushort>(at);
        return float2(value(two & 0xffu), value(two >> 8));
    }
};
// UE4M3 (sign bit ignored; 0x7f is NaN): (1 + m/8) 2^(e - 7), or m 2^-9 when
// e = 0.
struct UE4M3Scale {
    static constant constexpr uint bytes = 1;
    // Times 2^X, exactly: X in the exponent the value's bits are built
    // with, and in the subnormal's power of two.
    template <int X = 0>
    static float value(uint raw) {
        raw &= 0x7fu;
        uint e = raw >> 3, m = raw & 7u;
        float normal = as_type<float>((uint(int(e) + 120 + X) << 23) | (m << 20));
        return raw == 0x7fu ? as_type<float>(0x7fc00000u) : e == 0u ? float(m) * power2<X - 9>() : normal;
    }
    template <int X = 0>
    static float read(weight_bytes at) { return value<X>(at[0]); }
    template <int X = 0>
    static float2 read2(weight_bytes at) {
        uint two = *slab::as<ushort>(at);
        return float2(value<X>(two & 0xffu), value<X>(two >> 8));
    }
};

// 2-byte supers entry `[S_hi_u8, S_lo_rel_u8]` for `el6`/`el8`: `bytes = 2`
// strides superblocks by 2 bytes while reading `S_hi` at byte 0.
struct UE4M3PairScale {
    static constant constexpr uint bytes = 2;
    template <int X = 0>
    static float read(weight_bytes at) { return UE4M3Scale::read<X>(at); }
    template <int X = 0>
    static float2 read2(weight_bytes at) { return float2(UE4M3Scale::read<X>(at), UE4M3Scale::read<X>(at + 2)); }
};

// Scale encoding S's stored scales times 2^X (an exact power of two): one
// multiply, or none where S builds a value's bits (`UE4M3Scale`).
template <typename S, int X>
struct ScalesTimes {
    static float read(weight_bytes at) { return X == 0 ? S::read(at) : S::read(at) * power2<X>(); }
    static float2 read2(weight_bytes at) { return X == 0 ? S::read2(at) : S::read2(at) * power2<X>(); }
};
template <int X>
struct ScalesTimes<UE4M3Scale, X> {
    static float read(weight_bytes at) { return UE4M3Scale::read<X>(at); }
    static float2 read2(weight_bytes at) { return UE4M3Scale::read2<X>(at); }
};
template <int X>
struct ScalesTimes<UE4M3PairScale, X> {
    static float read(weight_bytes at) { return UE4M3PairScale::read<X>(at); }
    static float2 read2(weight_bytes at) { return UE4M3PairScale::read2<X>(at); }
};

// The BITS-bit codes at bits 0 and BITS of `field` as a code pair: the
// second in bits 16.. (`code_pair`).
template <uint BITS>
inline uint adjacent_pair(uint field) {
    const uint mask = (1u << BITS) - 1u;
    return (field & mask) | (((field >> BITS) & mask) << 16);
}

// Interpretations of a BITS-bit local coefficient code (`value`, an exact
// float; `adjacent`, those of the two codes at bits 0 and BITS of a field:
// byte codes by one vector conversion, narrower ones as a code pair with one
// half subtraction; `largest`, the largest magnitude of one).
template <uint BITS>
struct LocalUnsigned {
    static_assert(BITS <= 10u, "a code pair's codes are below 1024");
    static constant constexpr uint largest = (1u << BITS) - 1u;
    static float value(uint code) { return float(code); }
    static float2 adjacent(uint field) {
        if constexpr (BITS == 8u)
            return float2(as_type<uchar2>(ushort(field)));
        else
            return code_pair(adjacent_pair<BITS>(field), 1024.0h);
    }
};
template <uint BITS>
struct LocalTwos {
    static_assert(BITS <= 10u, "a code pair's codes are below 1024");
    static constant constexpr uint largest = 1u << (BITS - 1u);
    static float value(uint code) { return float(int(code << (32u - BITS)) >> (32u - BITS)); }
    // Flipped sign bits make narrower codes offset binary, less
    // 2^(BITS - 1).
    static float2 adjacent(uint field) {
        if constexpr (BITS == 8u)
            return float2(as_type<char2>(ushort(field)));
        else
            return code_pair(adjacent_pair<BITS>(field) ^ (largest * 0x00010001u), half(1024u + largest));
    }
};
template <uint BITS, int OFFSET>
struct LocalOffset {
    static_assert(BITS <= 10u, "a code pair's codes are below 1024");
    static constant constexpr uint largest = uint(OFFSET) > (1u << BITS) - 1u - uint(OFFSET)
        ? uint(OFFSET) : (1u << BITS) - 1u - uint(OFFSET);
    static float value(uint code) { return float(int(code) - OFFSET); }
    static float2 adjacent(uint field) { return code_pair(adjacent_pair<BITS>(field), half(1024 + OFFSET)); }
};
// Odd codes 2 (c - K) + 1: 2c + 1 less 2K.
template <uint BITS, int K>
struct LocalOdd {
    static_assert(BITS <= 9u, "a code pair's values are below 1024");
    static_assert(-512 < K && K < 512, "the code pair's offset, 1024 + 2K, is an exact half");
    static constant constexpr int least = 1 - 2 * K, greatest = int(2u << BITS) - 1 - 2 * K;
    static constant constexpr uint largest = uint(-least > greatest ? -least : greatest);
    static float value(uint code) { return float(2u * code + 1u) - float(2 * K); }
    static float2 adjacent(uint field) {
        return code_pair((adjacent_pair<BITS>(field) << 1) | 0x00010001u, half(1024 + 2 * K));
    }
};
// A group's signed bias (`registry::LocalBias::Signed`): ±2^EXPONENT times
// its scale, signed by the top bit of its carried local code past its
// SCALE_BITS-bit scale code; or none.
struct NoSignedBias {
    static constexpr bool any() { return false; }
    static constexpr int exponent() { return 0; }
};
template <int EXPONENT, uint SCALE_BITS>
struct SignedBias {
    static constexpr bool any() { return true; }
    static constexpr int exponent() { return EXPONENT; }
    static constexpr uint scale_bits() { return SCALE_BITS; }
};

// One float per coefficient group of a packet (one or two): `of` takes the
// groups' values from a float2, `at` reads group g's.
template <uint GROUPS>
struct GroupFloats;
template <>
struct GroupFloats<1> {
    typedef float type;
    static float of(float2 v) { return v.x; }
    static float at(float v, uint) { return v; }
};
template <>
struct GroupFloats<2> {
    typedef float2 type;
    static float2 of(float2 v) { return v; }
    static float at(float2 v, uint g) { return g == 0 ? v.x : v.y; }
};

// The coefficients of a packet's GROUPS coefficient groups: the scale of
// each and, BIASED, the bias of each. A walk holds packets in registers (two
// a range), so they hold nothing a component lacks. `make` takes the groups'
// scales and biases from float2s; `scale(g)` and `bias(g)` are group g's.
template <uint GROUPS, bool BIASED>
struct Coefficients {
    typedef GroupFloats<GROUPS> F;
    typename F::type scales;
    typename F::type biases;
    static Coefficients make(float2 scale, float2 bias) { return Coefficients{F::of(scale), F::of(bias)}; }
    float scale(uint g) const { return F::at(scales, g); }
    float bias(uint g) const { return F::at(biases, g); }
};
template <uint GROUPS>
struct Coefficients<GROUPS, false> {
    typedef GroupFloats<GROUPS> F;
    typename F::type scales;
    static Coefficients make(float2 scale, float2) { return Coefficients{F::of(scale)}; }
    float scale(uint g) const { return F::at(scales, g); }
    float bias(uint) const { return 0.0f; }
};

// The coefficients of a packet's GROUPS groups under a signed bias
// (`SignedBias`): each group's scale and its bias over its scale, ±2^X
// (`offset(g)`), so the bias, their product, is exact, and so is a code
// moved by the offset (`Packet::codes`). `make` takes the offsets in place
// of the biases.
template <uint GROUPS>
struct SignedCoefficients {
    typedef GroupFloats<GROUPS> F;
    typename F::type scales;
    typename F::type offsets;
    static SignedCoefficients make(float2 scale, float2 offset) {
        return SignedCoefficients{F::of(scale), F::of(offset)};
    }
    float scale(uint g) const { return F::at(scales, g); }
    float offset(uint g) const { return F::at(offsets, g); }
    float bias(uint g) const { return offset(g) * scale(g); }
};

// Direct coefficients: a scale `S` (with BIAS a bias after it) per GROUP
// values; the scale times 2^EXPONENT. A biased storage group is one
// coefficient group. A packet has `groups` of them (one per 32
// values or more, two per 16).
template <typename S, uint GROUP, bool BIAS, uint STORAGE, int EXPONENT>
struct Direct {
    static_assert(GROUP == 16u || GROUP % 32u == 0u, "a packet's direct coefficients are two or one");
    static_assert(!BIAS || STORAGE == GROUP, "a group's bias follows its scale");
    static constant constexpr uint groups = GROUP < 32u ? 32u / GROUP : 1u;
    static constant constexpr bool biased = BIAS;
    static constant constexpr bool offsets = false;
    typedef Coefficients<groups, biased> coefficients;
    // Byte offset of group G's scale in the row's share of the supers
    // plane; its bias follows it.
    static uint scale_offset(uint g) { return g * ((BIAS ? 2u : 1u) * S::bytes); }
    template <typename P>
    static coefficients load(weight_bytes row, Rows16 layout, uint p, thread const typename P::words &) {
        return at(layout.super_at(row, 0ul), p);
    }
    // Packet p's coefficients, of the row whose share of the supers plane
    // is at `supers` (`Rows16::super_at(row, 0)`).
    static coefficients at(weight_bytes supers, uint p) {
        // Packet p's first group, without a product that could wrap (which
        // keeps a compiler from folding it).
        const uint first = GROUP < 32u ? p * (32u / GROUP) : p / (GROUP / 32u);
        float2 scale = float2(0.0f), bias = float2(0.0f);
        if (groups == 2 && !BIAS) {
            scale = ScalesTimes<S, EXPONENT>::read2(supers + scale_offset(first));
        } else {
            for (uint g = 0; g < groups; ++g)
                scale[g] = ScalesTimes<S, EXPONENT>::read(supers + scale_offset(first + g));
        }
        if (BIAS) {
            for (uint g = 0; g < groups; ++g)
                bias[g] = S::read(supers + (scale_offset(first + g) + S::bytes));
        }
        return coefficients::make(scale, bias);
    }
};

// WORDS consecutive little-endian words, shifted right as one value
// (`shift`), with their lowest word (`low`) and their bits
// [BITS index, BITS (index + 1)) (`field`, BITS < 32). No words (`Run<0>`)
// are a run of nothing.
template <uint WORDS>
struct Run;
template <>
struct Run<0> {
    struct words {};
};
template <>
struct Run<1> {
    typedef uint words;
    static words load(weight_bytes at) { return *slab::as<uint>(at); }
    template <uint BITS>
    static words shift(words w) { return w >> BITS; }
    static uint low(words w) { return w; }
    template <uint BITS>
    static uint field(words w, uint index) { return (w >> (BITS * index)) & ((1u << BITS) - 1u); }
};
template <>
struct Run<2> {
    typedef uint2 words;
    static words load(weight_bytes at) { return uint2(*slab::as<packed_uint2>(at)); }
    template <uint BITS>
    static words shift(words w) { return uint2((w.x >> BITS) | (w.y << (32u - BITS)), w.y >> BITS); }
    static uint low(words w) { return w.x; }
    template <uint BITS>
    static uint field(words w, uint index) {
        return word_bits<BITS>(w, BITS * index);
    }
};
template <>
struct Run<3> {
    typedef uint3 words;
    static words load(weight_bytes at) { return uint3(*slab::as<packed_uint3>(at)); }
    template <uint BITS>
    static words shift(words w) {
        return uint3((w.x >> BITS) | (w.y << (32u - BITS)), (w.y >> BITS) | (w.z << (32u - BITS)), w.z >> BITS);
    }
    static uint low(words w) { return w.x; }
    template <uint BITS>
    static uint field(words w, uint index) {
        return word_bits<BITS>(w, BITS * index);
    }
};
template <>
struct Run<4> {
    typedef uint4 words;
    static words load(weight_bytes at) { return uint4(*slab::as<packed_uint4>(at)); }
    template <uint BITS>
    static words shift(words w) {
        return uint4((w.x >> BITS) | (w.y << (32u - BITS)), (w.y >> BITS) | (w.z << (32u - BITS)),
            (w.z >> BITS) | (w.w << (32u - BITS)), w.w >> BITS);
    }
    static uint low(words w) { return w.x; }
    template <uint BITS>
    static uint field(words w, uint index) {
        return word_bits<BITS>(w, BITS * index);
    }
};

// WORDS words (`Run<WORDS>`) of the BYTES little-endian bytes at `at`, read
// in the widest loads their alignment keeps (a factor group's fields of
// whole bytes start at a multiple of BYTES), the bytes past them zero.
template <uint WORDS, uint BYTES>
inline typename Run<WORDS>::words byte_run(weight_bytes at) {
    static_assert(WORDS >= 1u && WORDS <= 4u && (BYTES + 3u) / 4u == WORDS, "a run of bytes is its words");
    constexpr uint unit = BYTES % 4u == 0u ? 4u : BYTES % 2u == 0u ? 2u : 1u;
    uint w[4] = {0u, 0u, 0u, 0u};
    for (uint i = 0; i < BYTES; i += unit) {
        const uint value = unit == 4u   ? *slab::as<uint>(at + i)
                           : unit == 2u ? uint(*slab::as<ushort>(at + i))
                                        : uint(at[i]);
        w[i / 4u] |= value << (8u * (i % 4u));
    }
    if constexpr (WORDS == 1u)
        return w[0];
    else if constexpr (WORDS == 2u)
        return uint2(w[0], w[1]);
    else if constexpr (WORDS == 3u)
        return uint3(w[0], w[1], w[2]);
    else
        return uint4(w[0], w[1], w[2], w[3]);
}

// Hierarchical coefficients: per GROUP values a LOCAL_BITS-bit scale code
// (and with MIN a minimum code after it), interpreted by `L`, under a factor
// `FS` (and a minimum factor) per FACTOR_GROUP values: scale = factor
// 2^(EXPONENT + CODE_EXPONENT) L(scale code) and bias = BIAS_SIGN minimum
// factor 2^EXPONENT L(minimum code); or, with a signed bias SB (carried
// codes only), scale = factor 2^(EXPONENT + CODE_EXPONENT) L(the code's low
// SB::scale_bits() bits) and bias = ±factor 2^(EXPONENT + SB::exponent()) L(the
// same bits), - where the code's top bit is set. A packet's codes are one `field` of `field_bits`,
// in the scales plane, where each factor group's fields fill whole bytes,
// or, where CARRIED_BIT is not 0, bit j of a group's code at bit
// CARRIED_BIT of its entry j.
template <typename FS, uint FACTOR_GROUP, int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS, typename L,
    uint GROUP, bool MIN, int BIAS_SIGN, uint CARRIED_BIT, typename SB = NoSignedBias>
struct Hier {
    static_assert(GROUP == 16u || GROUP == 32u, "a packet's hierarchical coefficients are two or one");
    // Whether its codes sign a bias of their scale.
    static constexpr bool signed_bias() { return SB::any(); }
    // Whether its entries carry its local codes (at bit CARRIED_BIT).
    static constant constexpr bool carries = CARRIED_BIT != 0u;
    static_assert(!carries || (!MIN && LOCAL_BITS <= GROUP / 8u), "a group's entries carry its scale code");
    static constant constexpr uint groups = 32u / GROUP;
    static constant constexpr bool biased = MIN || signed_bias();
    // Whether its bias is an offset of its codes (`SignedCoefficients`),
    // each ±2^offset_exponent().
    static constant constexpr bool offsets = signed_bias();
    static constexpr int offset_exponent() { return SB::exponent(); }
    typedef metal::conditional_t<offsets, SignedCoefficients<groups>, Coefficients<groups, biased>> coefficients;
    static constant constexpr uint width = LOCAL_BITS * (MIN ? 2u : 1u);
    static constant constexpr uint field_bits = width * groups;
    static_assert(field_bits < 32u, "a packet's field is below a word: a run shifts by it");
    // Packets a factor group, and the words of its fields in the scales
    // plane (none when its entries carry them).
    static constant constexpr uint packets = FACTOR_GROUP / 32u;
    static constant constexpr uint words = carries ? 0u : (packets * field_bits + 31u) / 32u;
    static_assert(carries || packets * field_bits % 8u == 0, "a factor group's fields fill whole bytes");
    // A factor group's factors, as the coefficients of one group: the scale
    // factor 2^(EXPONENT + CODE_EXPONENT) (`scale(0)`) and, MIN, the BIAS_SIGN
    // minimum factor 2^EXPONENT (`bias(0)`).
    typedef Coefficients<1, MIN> group_factors;
    // Factor group f's.
    static group_factors factors(weight_bytes row, Rows16 layout, uint f) {
        weight_bytes at =layout.super_at(row, ulong(f) * ((MIN ? 2u : 1u) * FS::bytes));
        float2 factor = MIN ? FS::read2(at) : float2(FS::read(at), 0.0f);
        if (EXPONENT + CODE_EXPONENT != 0)
            factor.x *= power2<EXPONENT + CODE_EXPONENT>();
        if (EXPONENT != 0)
            factor.y *= power2<EXPONENT>();
        if (BIAS_SIGN < 0)
            factor.y = -factor.y;
        return group_factors::make(float2(factor.x, 0.0f), float2(factor.y, 0.0f));
    }
    // Group g's scale code and minimum code in a packet's field.
    static uint scale_code(uint field, uint g) { return (field >> (g * width)) & ((1u << LOCAL_BITS) - 1u); }
    static uint min_code(uint field, uint g) {
        return (field >> (g * width + LOCAL_BITS)) & ((1u << LOCAL_BITS) - 1u);
    }
    // A packet's coefficients from its field: a group's scale code with its
    // minimum code, or the two groups' scale codes, as one adjacent pair
    // (`L::adjacent`).
    static coefficients form(uint field, thread const group_factors &factor) {
        float2 scale = float2(0.0f), bias = float2(0.0f);
        if constexpr (signed_bias()) {
            for (uint g = 0; g < groups; ++g) {
                const uint code = scale_code(field, g);
                scale[g] = factor.scale(0) * L::value(code & ((1u << SB::scale_bits()) - 1u));
                bias[g] = (((code >> SB::scale_bits()) & 1u) != 0u ? -1.0f : 1.0f)
                    * power2<SB::exponent() - CODE_EXPONENT>();
            }
        } else if (MIN) {
            for (uint g = 0; g < groups; ++g) {
                const float2 codes = L::adjacent(field >> (g * width));
                scale[g] = factor.scale(0) * codes.x;
                bias[g] = factor.bias(0) * codes.y;
            }
        } else if (groups == 2) {
            scale = factor.scale(0) * L::adjacent(field);
        } else {
            scale.x = factor.scale(0) * L::value(scale_code(field, 0));
        }
        return coefficients::make(scale, bias);
    }
    // A packet's field carried by its entries `w` (`P`).
    template <typename P>
    static uint carried(thread const typename P::words &w) {
        uint field = 0u;
        for (uint g = 0; g < groups; ++g)
            for (uint j = 0; j < LOCAL_BITS; ++j)
                field |= ((P::entry(w, g * (GROUP / 8u) + j) >> CARRIED_BIT) & 1u) << (g * width + j);
        return field;
    }
    // A packet's field: carried by its entries `w` (`P`) or in the scales
    // plane, where factor groups' fields fill whole words one after
    // another, so packet p's is at bit `field_bits` p of the row's share.
    template <typename P>
    static uint field(weight_bytes row, Rows16 layout, uint p, thread const typename P::words &w) {
        if constexpr (carries)
            return carried<P>(w);
        else
            return plane_bits<field_bits>(layout.scale_at(row, 0ul), p * field_bits);
    }
    template <typename P>
    static coefficients load(weight_bytes row, Rows16 layout, uint p, thread const typename P::words &w) {
        return form(field<P>(row, layout, p, w), factors(row, layout, p / packets));
    }

    // A run over a factor group's packets from packet p on: its fields from
    // packet p's lowest (no words when its entries carry them), and its factors. `next` takes
    // the next packet's field. `group_fields` are factor group f's fields
    // whole, packet b's `field_of` them.
    typedef Run<words> fields;
    static typename fields::words group_fields(weight_bytes row, Rows16 layout, uint f) {
        if constexpr (packets * field_bits % 32u == 0u)
            return fields::load(layout.scale_at(row, ulong(f) * (4u * words)));
        else
            return byte_run<words, packets * field_bits / 8u>(layout.scale_at(row, ulong(f) * (packets * field_bits / 8u)));
    }
    static uint field_of(typename fields::words w, uint b) { return fields::template field<field_bits>(w, b); }
    struct run {
        typename fields::words remaining;
        group_factors factor;
    };
    static run start(weight_bytes row, Rows16 layout, uint p) {
        run state;
        if constexpr (!carries) {
            state.remaining = group_fields(row, layout, p / packets);
            for (uint skipped = 0; skipped < p % packets; ++skipped)
                state.remaining = fields::template shift<field_bits>(state.remaining);
        }
        state.factor = factors(row, layout, p / packets);
        return state;
    }
    static uint next(thread run &state) {
        uint field = fields::low(state.remaining) & ((1u << field_bits) - 1u);
        state.remaining = fields::template shift<field_bits>(state.remaining);
        return field;
    }
    template <typename P>
    static coefficients take(thread run &state, thread const typename P::words &w) {
        if constexpr (carries)
            return form(carried<P>(w), state.factor);
        else
            return form(next(state), state.factor);
    }
};

// The consumer forms the runtime admits a weight to (`<prefix>_FORM_<NAME>`,
// its one form admission, `abi/forms.rs`), which projection libraries select
// on: the token-packing GEMM (`PACK`, with its codes' entry: a code enters as
// its value + PACK_OFFSET, centred at PACK_CENTRE, its sums take
// PACK_RESIDUE residue bits, and PACK_SUMS where each of a block's two runs
// folds a min term), the int8 GEMM (`INT8`) and the matrix GEMV
// folding a block's scale codes, over a block's runs or of symmetric 32
// columns (`MATRIX_CODES`, `MATRIX_RUNS`, `MATRIX_SYMMETRIC`, at most one;
// `MATRIX_RUNS` 2 where a run's products are exact F16 operands,
// `matrix_runs_halves`).
template <bool PACK, uint PACK_CENTRE, uint PACK_OFFSET, uint PACK_RESIDUE, bool PACK_SUMS, bool INT8,
    bool MATRIX_CODES, uint MATRIX_RUNS, bool MATRIX_SYMMETRIC>
struct Forms {
    static constant constexpr bool pack = PACK, pack_sums = PACK_SUMS, int8 = INT8;
    static constant constexpr uint pack_centre = PACK_CENTRE, pack_offset = PACK_OFFSET, pack_residue = PACK_RESIDUE;
    static constant constexpr bool matrix_codes = MATRIX_CODES, matrix_runs = MATRIX_RUNS != 0u,
        matrix_symmetric = MATRIX_SYMMETRIC;
    static constexpr bool matrix_runs_halves() { return MATRIX_RUNS == 2u; }
};

// Whether codes `C` move exactly within their bytes (`Grid::moved`).
template <typename C, typename = void>
struct code_moves {
    static constant constexpr bool value = false;
};
template <typename C>
struct code_moves<C, metal::enable_if_t<C::moves()>> {
    static constant constexpr bool value = true;
};

// A step's codes less their zero code, exactly (`Linear::centered`; codes
// of zero code 0 are their codes).
template <typename C, typename P>
struct centered_codes {
    static void of(thread const typename P::words &w, uint step, thread float4 &even, thread float4 &odd) {
        if constexpr (C::zero != 0)
            C::template centered<P>(w, step, even, odd);
        else
            C::template codes<P>(w, step, even, odd);
    }
};

} // namespace detail

// A decoder of codes in planes `P` interpreted by `C` under coefficients `K`,
// admitted to the consumer forms `F` (`detail::Forms`).
template <typename P, typename C, typename K, typename F>
struct Packet {
    static constant constexpr uint groups = K::groups;
    struct packet {
        typename P::words codes;
        typename K::coefficients coefficients;
    };
    static packet load(weight_bytes row, Rows16 layout, uint p) {
        packet k;
        k.codes = P::load(row, layout, p);
        k.coefficients = K::template load<P>(row, layout, p, k.codes);
        return k;
    }
    // The coefficient group of step `step` (two steps a group of 16).
    static uint group(uint step) { return groups == 1 ? 0u : step / 2u; }
    static float scale(thread const packet &k, uint step) { return k.coefficients.scale(group(step)); }
    // Whether its values are a factor of their step (`factor`, the scale)
    // times exact codes (`codes`): every decoder but those whose bias is a
    // term of its own (a stored bias or minimum), which a factored product
    // would sum apart from its codes. A GEMV then sums a step's products over
    // its codes and scales the sum once (`projection::gemv_factored`): at
    // two bits a weight and below, the per-weight scale bounds the one-row
    // GEMV on instruction issue.
    static constexpr bool factored() { return !K::biased || K::offsets; }
    // Whether its codes take their offsets, ±2^-S, as integers: codes of
    // signed points times 2^S moved by ±1 in their conversion, their factor
    // times 2^-S. Both are exact, so a factored product rounds as the
    // unmoved one does.
    static constexpr bool moves_offsets() {
        if constexpr (K::offsets)
            return detail::code_moves<C>::value && K::offset_exponent() < 0 && K::offset_exponent() > -8;
        else
            return false;
    }
    // Step `step`'s eight codes over its factor, each exact: the code less
    // its zero code, moved by its group's signed bias over its scale.
    static void codes(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        static_assert(factored(), "a factored decoder's bias is an offset of its codes");
        if constexpr (moves_offsets()) {
            // The codes and their offset over 2^offset_exponent, an integer,
            // moved in their conversion (`factor` takes the power back).
            constexpr uint S = uint(-K::offset_exponent());
            const half move = half(k.coefficients.offset(group(step)) * power2<int(S)>());
            C::template moved<S, P>(k.codes, step, move, even, odd);
        } else {
            detail::centered_codes<C, P>::of(k.codes, step, even, odd);
            if constexpr (K::offsets) {
                const float offset = k.coefficients.offset(group(step));
                even += offset;
                odd += offset;
            }
        }
    }
    static float factor(thread const packet &k, uint step) {
        if constexpr (moves_offsets())
            return scale(k, step) * power2<K::offset_exponent()>();
        else
            return scale(k, step);
    }
    // Step `step`'s eight values (even, odd) as product operands: scale *
    // code with one rounding, plus by the same fma a stored bias, the exact
    // -(zero code scale) (`Linear`) or +0, so a value of zero is +0. Where
    // nothing is added the fma is still the form: a multiply rounded to a
    // staged half issues as `fmul` where the fma is `ffma` with 0.0, and the
    // staged GEMM is slower for it (M4 Pro, prefill NVFP4
    // `dense_output_gemm`, 17.6 µs a launch: +0.9-1.9% a round).
    static void values(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        static_assert(C::zero == 0 || !K::biased, "a stored bias and a zero code are not one exact bias");
        C::template codes<P>(k.codes, step, even, odd);
        const float s = scale(k, step);
        const float b = C::zero != 0 ? -(float(C::zero) * s) : K::biased ? k.coefficients.bias(group(step)) : 0.0f;
        even = metal::fma(float4(s), even, float4(b));
        odd = metal::fma(float4(s), odd, float4(b));
    }
    // Step `step`'s eight logical values exactly, as a gather publishes
    // them: scale * (code - zero code), the difference exact, plus a stored
    // bias by one fma, so a zero keeps the sign of scale * 0.
    static void exact_values(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        detail::centered_codes<C, P>::of(k.codes, step, even, odd);
        const float s = scale(k, step);
        if (K::biased) {
            const float b = k.coefficients.bias(group(step));
            even = metal::fma(float4(s), even, float4(b));
            odd = metal::fma(float4(s), odd, float4(b));
        } else {
            even *= s;
            odd *= s;
        }
    }
    // The values of step `step`'s elements 2j and 2j + 1, each its logical
    // value exactly (a zero keeps the sign of scale * 0).
    static float2 pair_values(thread const packet &k, uint step, uint j) {
        const float2 codes = C::template pair<P>(k.codes, step, j);
        return K::biased ? metal::fma(float2(scale(k, step)), codes, float2(k.coefficients.bias(group(step))))
                         : scale(k, step) * codes;
    }
    // Step `step`'s eight codes less their zero code, plus SHIFT: exact
    // small integers, the packed form's operand (SHIFT its codes' offset
    // less their centre, `packets::pack`).
    template <int SHIFT>
    static void offset_codes(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        C::template codes<P>(k.codes, step, even, odd);
        constexpr float shift = float(SHIFT - int(C::zero));
        even += shift;
        odd += shift;
    }
    // Exact unscaled centered codes for a 32-element step where all 32 columns
    // share one scale (and optional bias): `w = scale * code + bias`. Every
    // centered code of a `K::groups == 1` format fits exactly in `half`
    // (integers up to ±256 and E4M3 up to ±448), so staging centered codes in
    // `half` and applying `scale` / `bias` in `F32` after `matmul2d` preserves
    // `Form::F32` and cannot overflow FP16 on large weight scales.
    static void exact_step_codes(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        if constexpr (factored()) {
            codes(k, step, even, odd);
        } else {
            detail::centered_codes<C, P>::of(k.codes, step, even, odd);
        }
    }
    static float exact_step_factor(thread const packet &k) {
        if constexpr (factored()) {
            return factor(k, 0u);
        } else {
            return scale(k, 0u);
        }
    }
    static float exact_step_bias(thread const packet &k) {
        if constexpr (K::biased && !K::offsets) {
            return k.coefficients.bias(0u);
        } else {
            return 0.0f;
        }
    }
};

// Default-false trait for `gemm_accumulate_exact`: only quantized `Packet`
// decoders whose 32-element step shares one scale (`K::groups == 1`) opt in.
// Dense weights and custom adapters (e.g. `readout::ProgressiveExact`) stay
// false without needing any member boilerplate.
template <typename W>
struct exact_step_traits {
    static constant constexpr bool scale = false;
    static constant constexpr bool biased = false;
};
template <typename P, typename C, typename K, typename F>
struct exact_step_traits<Packet<P, C, K, F>> {
    static constant constexpr bool scale = (K::groups == 1u);
    static constant constexpr bool biased = (K::biased && !K::offsets);
};

// Whether `gemm_accumulate_exact` can fold each 32-column local scale into
// exact normal-valued `half` codes (`|code * local_scale| <= 2048`, proven by
// `F::matrix_runs_halves()`) and accumulate across all 8 steps of a 256-column
// superblock before applying the F32 superblock factor `d` once per 256 cols.
template <typename W>
struct exact_superblock_traits {
    static constant constexpr bool enabled = false;
};
template <typename P, typename C, typename FS, int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS, typename L,
    int BIAS_SIGN, uint CARRIED_BIT, typename F>
struct exact_superblock_traits<Packet<P, C,
    detail::Hier<FS, 256u, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, 32u, false, BIAS_SIGN, CARRIED_BIT,
        detail::NoSignedBias>,
    F>> {
    static constant constexpr bool enabled = F::matrix_runs_halves();
};

namespace detail {
template <typename C>
struct is_unsigned_magnitude_grid {
    static constant constexpr bool value = false;
};
template <uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA, uint DELTA_EXPONENT, uint SIGN_BIT,
    uint SIGN_BITS, uint DELTA_BIT>
struct is_unsigned_magnitude_grid<
    Grid<GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT>> {
    static constant constexpr bool value = !DELTA && (SIGNS != SEISMIC_GRID_SIGNS_NONE);
};
} // namespace detail

// Superblock-folded exact packet loader for `exact_superblock_traits<W>::enabled`:
// keeps the 256-column superblock F32 factor separate from each 32-column
// integer local scale so `gemm_accumulate_exact` stages normal-valued exact
// `half` operands (`code * local_scale` in [-2048, +2048]) and folds `d` in
// F32 once per 256-column superblock (8x fewer F32 flushes).
template <typename W>
struct SuperblockPacket {
    struct superblock_packet {
        float super_factor;
    };
    struct run_state {};
};
template <typename P, typename C, typename FS, int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS, typename L,
    int BIAS_SIGN, uint CARRIED_BIT, typename F>
struct SuperblockPacket<Packet<P, C,
    detail::Hier<FS, 256u, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, 32u, false, BIAS_SIGN, CARRIED_BIT,
        detail::NoSignedBias>,
    F>> {
    typedef detail::Hier<FS, 256u, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, 32u, false, BIAS_SIGN, CARRIED_BIT,
        detail::NoSignedBias> K;
    struct superblock_packet {
        typename P::words codes;
        float local_scale;
        float super_factor;
    };
    struct run_state {
        typename K::fields::words fields;
        float super_factor;
    };
    static run_state start(thread const Located &at, uint p) {
        run_state st;
        if constexpr (!K::carries)
            st.fields = K::group_fields(at.row, at.geometry, p / 8u);
        st.super_factor = K::factors(at.row, at.geometry, p / 8u).scale(0);
        return st;
    }
    static superblock_packet load(thread const Located &at, uint p, thread const run_state &st) {
        superblock_packet out;
        out.codes = P::load(at.row, at.geometry, p);
        uint code;
        if constexpr (K::carries)
            code = K::template carried<P>(out.codes);
        else
            code = K::scale_code(K::field_of(st.fields, p & 7u), 0u);
        out.local_scale = L::value(code);
        out.super_factor = st.super_factor;
        return out;
    }
    static void store_half4(thread const superblock_packet &sp, uint step, thread half4 &lo, thread half4 &hi) {
        if constexpr (detail::is_unsigned_magnitude_grid<C>::value) {
            half4 c_lo, c_hi;
            C::signed_halves(P::entry(sp.codes, step), c_lo, c_hi);
            const half ls = half(sp.local_scale);
            lo = c_lo * ls;
            hi = c_hi * ls;
        } else {
            float4 even, odd;
            detail::centered_codes<C, P>::of(sp.codes, step, even, odd);
            even *= sp.local_scale;
            odd *= sp.local_scale;
            lo = half4(half(even.x), half(odd.x), half(even.y), half(odd.y));
            hi = half4(half(even.z), half(odd.z), half(even.w), half(odd.w));
        }
    }
};

// Dense weights of element type E (element::Bf16, F16 or F32). The row's
// final packet may be partial when K is not a multiple of 32; its missing
// elements decode as zero.
template <typename E>
struct Dense {
    static constant constexpr uint groups = 1;
    struct packet {
        weight_bytes values;
        uint valid;   // elements of this packet inside the row
    };
    static packet load(weight_bytes row, Rows16 layout, uint p, uint k) {
        packet out;
        out.values = row + layout.codes + ulong(p) * 32ul * E::bytes;
        out.valid = min(32u, k - 32u * p);
        return out;
    }
    static float element(thread const packet &k, uint i) {
        return i < k.valid
            ? E::load(slab::as<typename E::storage>(k.values)[i])
            : 0.0f;
    }
    static void values(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        uint first = 8u * step;
        if (first + 8u <= k.valid) {
            const auto v = slab::as<typename E::storage>(k.values) + first;
            even = float4(E::load(v[0]), E::load(v[2]), E::load(v[4]), E::load(v[6]));
            odd = float4(E::load(v[1]), E::load(v[3]), E::load(v[5]), E::load(v[7]));
        } else {
            even = float4(element(k, first), element(k, first + 2), element(k, first + 4),
                element(k, first + 6));
            odd = float4(element(k, first + 1), element(k, first + 3), element(k, first + 5),
                element(k, first + 7));
        }
    }
    static float2 pair_values(thread const packet &k, uint step, uint j) {
        return float2(element(k, 8u * step + 2u * j), element(k, 8u * step + 2u * j + 1u));
    }
    static void exact_values(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        values(k, step, even, odd);
    }
    // A located row's elements, for a kernel that reads dense rows as
    // stored, and whether rows start 16-byte aligned.
    static weight_bytes row_values(thread const Located &at) { return at.row + at.geometry.codes; }
    static bool aligned16(thread const Located &at) { return (at.geometry.stride & 15ul) == 0ul; }
};

namespace detail {
// Uniform packet loading: quantized packets ignore the row length.
template <typename W>
struct Loader {
    static typename W::packet load(weight_bytes row, Rows16 layout, uint p, uint) {
        return W::load(row, layout, p);
    }
};
template <typename E>
struct Loader<Dense<E>> {
    static typename Dense<E>::packet load(weight_bytes row, Rows16 layout, uint p, uint k) {
        return Dense<E>::load(row, layout, p, k);
    }
};
} // namespace detail

// A row's coefficients over a run of `packets` consecutive packets, held in
// registers by a kernel that walks one row along K. `load` reads the run's
// coefficient storage once, positioned at packet p; `packet` then forms
// packet p from its codes and that state, with the values a plain load
// (`detail::Loader<W>`) yields, and moves the state on to packet p + 1. Hierarchical coefficients
// keep their local codes and factors per factor group in planes apart from
// the codes, so a walk that loads them per packet touches two more places of
// every row on every packet; with a run it touches them once per factor
// group. Other decoders have no run: `packets` is 1, the state is empty and
// `packet` is the plain load.
template <typename W>
struct Block {
    static constant constexpr uint packets = 1;
    struct state {};
    static state load(weight_bytes, Rows16, uint) { return state{}; }
    static typename W::packet packet(weight_bytes row, Rows16 layout, uint p, uint k,
        thread state &) {
        return detail::Loader<W>::load(row, layout, p, k);
    }
};

template <typename P, typename C, typename FS, uint FACTOR_GROUP, int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS,
    typename L, uint GROUP, bool MIN, int BIAS_SIGN, uint CARRIED_BIT, typename SB, typename F>
struct Block<Packet<P, C,
    detail::Hier<FS, FACTOR_GROUP, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, GROUP, MIN, BIAS_SIGN, CARRIED_BIT, SB>,
    F>> {
    typedef detail::Hier<FS, FACTOR_GROUP, EXPONENT, CODE_EXPONENT, LOCAL_BITS, L, GROUP, MIN, BIAS_SIGN, CARRIED_BIT, SB> K;
    typedef Packet<P, C, K, F> W;
    static constant constexpr uint packets = K::packets;
    typedef typename K::run state;
    static state load(weight_bytes row, Rows16 layout, uint p) { return K::start(row, layout, p); }
    static typename W::packet packet(weight_bytes row, Rows16 layout, uint p, uint,
        thread state &run) {
        typename W::packet k;
        k.codes = P::load(row, layout, p);
        k.coefficients = K::template take<P>(run, k.codes);
        return k;
    }
};

// Elastic trellis superblock run: holds `carry_in[PLANES]` and the superblock's
// UE4M3 scale (plus `rel_scale` for `el6`/`el8`) in registers across all 8 packets
// of a 256-weight superblock, eliminating redundant init/prev-word/scale loads.
template <uint PLANES, uint RES_BITS, uint GRID, typename S, typename F>
struct Block<Packet<detail::TrellisPlanes<PLANES, RES_BITS>, detail::Trellis<PLANES, GRID, RES_BITS>,
    detail::Direct<S, 256u, false, 256u, 0>, F>> {
    typedef detail::TrellisPlanes<PLANES, RES_BITS> P;
    typedef detail::Trellis<PLANES, GRID, RES_BITS> C;
    typedef detail::Direct<S, 256u, false, 256u, 0> K;
    typedef Packet<P, C, K, F> W;
    static constant constexpr uint packets = 8u;
    struct state {
        uint carry[PLANES];
        float scale;
        float rel_scale;
    };
    static state load(weight_bytes row, Rows16 layout, uint p) {
        state st;
        if constexpr (RES_BITS > 0u) {
            const uint two = uint(*slab::as<ushort>(layout.super_at(row, ulong(p >> 3) * 2ul)));
            st.scale = detail::UE4M3Scale::value<0>(two & 0xffu);
            st.rel_scale = detail::UE4M3Scale::value<-4>(two >> 8);
        } else {
            st.scale = S::template read<0>(layout.super_at(row, ulong(p >> 3) * ulong(S::bytes)));
            st.rel_scale = 0.0f;
        }
        if ((p & 7u) == 0u) {
            P::load_init(layout.scale_at(row, ulong(p >> 3) * ulong(P::init_bytes)), st.carry);
        } else {
            P::load_prev_carry(layout.at(row, layout.codes, ulong(P::unit_bytes), p - 1u), st.carry);
        }
        return st;
    }
    static typename W::packet packet(weight_bytes row, Rows16 layout, uint p, uint, thread state &st) {
        typename W::packet k;
        P::load_words(layout.at(row, layout.codes, ulong(P::unit_bytes), p), k.codes.w);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < PLANES; ++j) {
            k.codes.carry[j] = st.carry[j];
            st.carry[j] = k.codes.w[j] & 0x3ffu;
        }
        if constexpr (RES_BITS > 0u) {
            P::load_res(row, layout, p, k.codes);
            k.codes.rel_scale = st.rel_scale;
        }
        k.coefficients = K::coefficients::make(float2(st.scale, 0.0f), float2(0.0f));
        return k;
    }
};

// One decoded logical weight value (used by gathers such as the embedding).
template <typename W>
inline float value_at(thread const typename W::packet &k, uint i) {
    return W::pair_values(k, i >> 3, (i & 7u) >> 1)[i & 1u];
}

// Direct 4-bit half-packet loader (16 elements: 8 bytes of codes + 1 scale)
// for direct-coefficient unbiased 4-bit formats (nvfp4g16, nvfp4g16a4,
// mxfp4g32, q4g32s, q4g64). Loads half `half_index` (0 or 1) of packet `p`
// without touching the other half, and decodes its two 8-element steps (`0`
// and `1`) with the exact arithmetic of `W::values`.
template <typename W>
struct HalfPacket {
    static constant constexpr bool supported = false;
    static constant constexpr bool direct_half = false;
    static constant constexpr bool predecode_half = false;
    struct half_packet {};
};

template <typename C, typename S, uint GROUP, uint STORAGE, int EXPONENT, typename F>
struct HalfPacket<Packet<detail::Planes<4, 0>, C, detail::Direct<S, GROUP, false, STORAGE, EXPONENT>, F>> {
    static constant constexpr bool supported = true;
    static constant constexpr bool direct_half = false;
    static constant constexpr bool predecode_half = false;
    struct half_packet {
        uint2 codes;
        float scale;
    };
    static half_packet load(thread const Located &at, uint p, uint half_index) {
        half_packet out;
        out.codes = *slab::as<uint2>(
            at.geometry.at(at.row, at.geometry.codes, 16ul, p) + 8ul * half_index);
        const uint g = GROUP < 32u ? (p * (32u / GROUP) + half_index) : (p / (GROUP / 32u));
        out.scale = detail::ScalesTimes<S, EXPONENT>::read(at.geometry.super_at(at.row, ulong(g) * S::bytes));
        return out;
    }
    static void values(thread const half_packet &h, uint step, thread float4 &even, thread float4 &odd) {
        typename detail::Planes<4, 0>::words w;
        w.low = uint4(h.codes.x, h.codes.y, 0u, 0u);
        C::template codes<detail::Planes<4, 0>>(w, step, even, odd);
        const float s = h.scale;
        const float bias = C::zero != 0 ? -(float(C::zero) * s) : 0.0f;
        even = metal::fma(float4(s), even, float4(bias));
        odd = metal::fma(float4(s), odd, float4(bias));
    }
};

// Whether every reconstructed weight of packet decoder `W` is bit-for-bit
// exact in `bfloat` (8 significand bits, full F32 exponent range):
//   - Dense BF16 (`Dense<element::Bf16>`).
//   - Unbiased MXFP4 (`SEISMIC_CODEBOOK_MXFP4`, <= 2 sig bits) with UE4M3
//     (<= 4 sig bits, product <= 6 sig bits) or E8M0 (1 sig bit, min nonzero
//     2^-128 exact in bfloat subnormals) direct scales.
template <typename W>
struct bf16_exact {
    static constant constexpr bool value = false;
};
template <>
struct bf16_exact<Dense<element::Bf16>> {
    static constant constexpr bool value = true;
};
template <typename P, uint GROUP, uint STORAGE, int EXPONENT, typename F>
struct bf16_exact<Packet<P, detail::Table<SEISMIC_CODEBOOK_MXFP4>,
    detail::Direct<detail::UE4M3Scale, GROUP, false, STORAGE, EXPONENT>, F>> {
    static constant constexpr bool value = (EXPONENT >= -116 && EXPONENT <= 116);
};
template <typename P, uint GROUP, uint STORAGE, int EXPONENT, typename F>
struct bf16_exact<Packet<P, detail::Table<SEISMIC_CODEBOOK_MXFP4>,
    detail::Direct<detail::E8M0Scale, GROUP, false, STORAGE, EXPONENT>, F>> {
    static constant constexpr bool value = (EXPONENT == -1 || EXPONENT == 0);
};

// Branchless FP16 E2M1 + UE4M3 group-16 decode for NVFP4 (`nvfp4g16`,
// `nvfp4g16a4`, `nvfp4_e2m1_block16`): every finite E2M1 * UE4M3 product has
// at most 6 significand bits and magnitude in [2^-10, 2688], so FP16 is
// bit-for-bit exact with zero LUT lookups and zero F32 conversions.
template <uint STORAGE, typename F>
struct HalfPacket<Packet<detail::Planes<4, 0>, detail::Table<SEISMIC_CODEBOOK_MXFP4>,
    detail::Direct<detail::UE4M3Scale, 16u, false, STORAGE, -1>, F>> {
    static constant constexpr bool supported = true;
    static constant constexpr bool direct_half = true;
    static constant constexpr bool predecode_half = false;
    struct half_packet {
        uint2 codes;
        uchar raw_scale;
    };
    static half scale_of(uint raw) {
        const uint placed = (raw & 0x7fu) << 7;
        const uint bits = placed | ((placed + 0x0080u) & 0x4000u);
        return as_type<half>(ushort(bits)) * 128.0h;
    }
    static half_packet load(thread const Located &at, uint p, uint half_index) {
        half_packet out;
        out.codes = *slab::as<uint2>(
            at.geometry.at(at.row, at.geometry.codes, 16ul, p) + 8ul * half_index);
        const uint g = p * 2u + half_index;
        out.raw_scale = at.geometry.super_at(at.row, ulong(g))[0];
        return out;
    }
    static void values_half4(thread const half_packet &h, uint step, thread half4 &lo, thread half4 &hi) {
        uint word = step == 0u ? h.codes.x : h.codes.y;
        const uint nz = ((word & 0x77777777u) + 0x77777777u) & 0x88888888u;
        word &= (nz | 0x77777777u);
        const half2 s = half2(scale_of(h.raw_scale));
        const half2 k = half2(32768.0h);
        const uint r04 = ((word << 9) & 0x0e000e00u) | ((word << 12) & 0x80008000u);
        const uint r15 = ((word << 5) & 0x0e000e00u) | ((word << 8) & 0x80008000u);
        const uint r26 = ((word << 1) & 0x0e000e00u) | ((word << 4) & 0x80008000u);
        const uint r37 = ((word >> 3) & 0x0e000e00u) | (word & 0x80008000u);
        const half2 v04 = metal::fma(as_type<half2>(r04) * k, s, half2(0.0h));
        const half2 v15 = metal::fma(as_type<half2>(r15) * k, s, half2(0.0h));
        const half2 v26 = metal::fma(as_type<half2>(r26) * k, s, half2(0.0h));
        const half2 v37 = metal::fma(as_type<half2>(r37) * k, s, half2(0.0h));
        lo = half4(v04.x, v15.x, v26.x, v37.x);
        hi = half4(v04.y, v15.y, v26.y, v37.y);
    }
    static void values(thread const half_packet &h, uint step, thread float4 &even, thread float4 &odd) {
        half4 lo, hi;
        values_half4(h, step, lo, hi);
        even = float4(float(lo.x), float(lo.z), float(hi.x), float(hi.z));
        odd = float4(float(lo.y), float(lo.w), float(hi.y), float(hi.w));
    }
};

// Direct 8-bit half-packet loader (16 elements: 16 bytes of codes + 1 scale)
// for direct-coefficient unbiased 8-bit formats (mxfp8g32, q8g32).
template <typename C, typename S, uint GROUP, uint STORAGE, int EXPONENT, typename F>
struct HalfPacket<Packet<detail::Planes<8, 0>, C, detail::Direct<S, GROUP, false, STORAGE, EXPONENT>, F>> {
    static constant constexpr bool supported = true;
    static constant constexpr bool direct_half = false;
    static constant constexpr bool predecode_half = false;
    struct half_packet {
        uint4 codes;
        float scale;
    };
    static half_packet load(thread const Located &at, uint p, uint half_index) {
        half_packet out;
        out.codes = *slab::as<uint4>(
            at.geometry.at(at.row, at.geometry.codes, 32ul, p) + 16ul * half_index);
        const uint g = GROUP < 32u ? (p * (32u / GROUP) + half_index) : (p / (GROUP / 32u));
        out.scale = detail::ScalesTimes<S, EXPONENT>::read(at.geometry.super_at(at.row, ulong(g) * S::bytes));
        return out;
    }
    static void values(thread const half_packet &h, uint step, thread float4 &even, thread float4 &odd) {
        typename detail::Planes<8, 0>::words w;
        w.low.first = h.codes;
        w.low.second = uint4(0u);
        C::template codes<detail::Planes<8, 0>>(w, step, even, odd);
        const float s = h.scale;
        const float bias = C::zero != 0 ? -(float(C::zero) * s) : 0.0f;
        even = metal::fma(float4(s), even, float4(bias));
        odd = metal::fma(float4(s), odd, float4(bias));
    }
};

// Native FP16 SWAR decode for unbiased E4M3 + E8M0 (mxfp8g32): for any E8M0
// scale whose scaled exponent `e + EXPONENT + 8` lies in FP16 normal range
// `[-14, +15]`, multiplying the bit-packed `half2` E4M3 codes by the exact
// power-of-two `half2` scale is bit-for-bit identical to F32 -> half2 with
// zero float conversions; extreme exponents and NaN fall back to exact F32.
template <uint GROUP, uint STORAGE, int EXPONENT, typename F>
struct HalfPacket<Packet<detail::Planes<8, 0>, detail::E4M3Codes,
    detail::Direct<detail::E8M0Scale, GROUP, false, STORAGE, EXPONENT>, F>> {
    static constant constexpr bool supported = true;
    static constant constexpr bool direct_half = true;
    static constant constexpr bool predecode_half = true;
    struct half_packet {
        uint4 codes;
        uint e8m0;
    };
    static half_packet load(thread const Located &at, uint p, uint half_index) {
        half_packet out;
        out.codes = *slab::as<uint4>(
            at.geometry.at(at.row, at.geometry.codes, 32ul, p) + 16ul * half_index);
        const uint g = GROUP < 32u ? (p * (32u / GROUP) + half_index) : (p / (GROUP / 32u));
        out.e8m0 = *at.geometry.super_at(at.row, ulong(g));
        return out;
    }
    static void values_half4(thread const half_packet &h, uint step, thread half4 &lo, thread half4 &hi) {
        const uint word0 = (step == 0u) ? h.codes.x : h.codes.z;
        const uint word1 = (step == 0u) ? h.codes.y : h.codes.w;
        const int exp = int(h.e8m0) - 127 + EXPONENT + 8;
        if (h.e8m0 != 0u && h.e8m0 != 255u && exp >= -14 && exp <= 15) {
            const half2 s = half2(as_type<half>(ushort((exp + 15) << 10)));
            const half2 h0 = detail::E4M3Codes::halves_of((word0 & 0xffu) | ((word0 & 0xff00u) << 8));
            const half2 h1 = detail::E4M3Codes::halves_of(((word0 >> 16) & 0xffu) | ((word0 >> 8) & 0xff0000u));
            const half2 h2 = detail::E4M3Codes::halves_of((word1 & 0xffu) | ((word1 & 0xff00u) << 8));
            const half2 h3 = detail::E4M3Codes::halves_of(((word1 >> 16) & 0xffu) | ((word1 >> 8) & 0xff0000u));
            lo = half4(h0 * s, h1 * s);
            hi = half4(h2 * s, h3 * s);
        } else {
            const float s = EXPONENT == 0 ? detail::E8M0Scale::value(h.e8m0)
                : detail::E8M0Scale::value(h.e8m0) * power2<EXPONENT>();
            const float2 p0 = detail::E4M3Codes::pair_of((word0 & 0xffu) | ((word0 & 0xff00u) << 8)) * s;
            const float2 p1 = detail::E4M3Codes::pair_of(((word0 >> 16) & 0xffu) | ((word0 >> 8) & 0xff0000u)) * s;
            const float2 p2 = detail::E4M3Codes::pair_of((word1 & 0xffu) | ((word1 & 0xff00u) << 8)) * s;
            const float2 p3 = detail::E4M3Codes::pair_of(((word1 >> 16) & 0xffu) | ((word1 >> 8) & 0xff0000u)) * s;
            lo = half4(half2(p0), half2(p1));
            hi = half4(half2(p2), half2(p3));
        }
    }
    static void values(thread const half_packet &h, uint step, thread float4 &even, thread float4 &odd) {
        half4 lo, hi;
        values_half4(h, step, lo, hi);
        even = float4(float(lo.x), float(lo.z), float(hi.x), float(hi.z));
        odd = float4(float(lo.y), float(lo.w), float(hi.y), float(hi.w));
    }
};

// Elastic trellis LUT staging and SIMD-lane carry helpers:
// `trellis_grid<W>::value` is the 4 KiB `LUT1024_OFF8` grid id (0 for
// non-trellis weights). Staged once per threadgroup into 4096 B
// (`threadgroup uint[1024]`, 64 * 64 B) so every plane performs a single
// 32-bit single-bank TGEM load while keeping `H=4096` `gate_up` TGEM well
// under 16 KiB for full threadgroup residency.
constant constexpr uint TRELLIS_LUT_WORDS = 1024u;
constant constexpr uint TRELLIS_LUT_BYTES = TRELLIS_LUT_WORDS * 4u;
constant constexpr uint TRELLIS_LUT_PACKET_ROWS = TRELLIS_LUT_BYTES / 64u;

template <typename W>
struct trellis_grid {
    static constant constexpr uint value = 0u;
};
template <uint PLANES, uint RES_BITS, uint GRID, typename K, typename F>
struct trellis_grid<Packet<detail::TrellisPlanes<PLANES, RES_BITS>, detail::Trellis<PLANES, GRID, RES_BITS>, K, F>> {
    static constant constexpr uint value = GRID;
};
template <typename W, typename U = W>
inline void stage_trellis_lut(threadgroup uint *lut, uint tid, uint threads) {
    constexpr uint G = trellis_grid<W>::value != 0u ? trellis_grid<W>::value : trellis_grid<U>::value;
    if constexpr (G != 0u) {
        constant uint *src = detail::grids::table<G>::points();
        for (uint i = tid; i < 1024u; i += threads)
            lut[i] = src[i];
    }
}
template <typename W>
struct TrellisDecoder {
    static void codes(thread const typename W::packet &k, uint step, thread float4 &even, thread float4 &odd,
        threadgroup const uint *) {
        W::codes(k, step, even, odd);
    }
    static typename W::packet load_simd(weight_bytes row, Rows16 layout, uint p, uint k_dim, uint) {
        return detail::Loader<W>::load(row, layout, p, k_dim);
    }
};
template <uint PLANES, uint RES_BITS, uint GRID, typename K, typename F>
struct TrellisDecoder<Packet<detail::TrellisPlanes<PLANES, RES_BITS>, detail::Trellis<PLANES, GRID, RES_BITS>, K, F>> {
    typedef detail::TrellisPlanes<PLANES, RES_BITS> P;
    typedef detail::Trellis<PLANES, GRID, RES_BITS> C;
    typedef Packet<P, C, K, F> W;
    static void codes(thread const typename W::packet &k, uint step, thread float4 &even, thread float4 &odd,
        threadgroup const uint *lut) {
        C::template codes<P>(k.codes, step, even, odd, lut);
    }
    static typename W::packet load_simd(weight_bytes row, Rows16 layout, uint p, uint, uint sub) {
        typename W::packet pkt;
        pkt.codes = P::load_simd(row, layout, p, sub);
        pkt.coefficients = K::template load<P>(row, layout, p, pkt.codes);
        return pkt;
    }
};

// The rows of one weight tensor of decoder W (`k` logical values a row) in
// the bound weights' space: its bytes (`base`) and geometry (`layout`, a
// slot's `KERNEL_Wn_LAYOUT(k)`), addressed by stored row. A kernel maps its
// rows to stored rows (a row table, a row range) and asks the matrix for the
// rest: a row's place (`locate`), a row `r` rows after a located one of the
// same row tile (`after`: the same base, so a lane that holds several rows of
// a tile holds one address for them; on the M1 a launch of 512 threads
// leaves a thread 104 registers, and each base a lane holds past that is
// stack traffic at every packet), whether its row tiles are R-row groups
// (`tiles`), a located row's packets (`packet`) and coefficient runs (`run`,
// `Block`), and the 32-bit offset from `base` of a row's unit of `bytes`
// bytes of the code plane (`codes_at`) or of the plane of high code bits
// (`high_at`). Every per-form reader (<seismic/forms.h>) reads a weight
// through it.
template <typename W>
struct Matrix {
    weight_bytes base;
    Rows16 layout;
    uint k;
    typedef Located located;
    // Rows of one stored row tile (1: rows stored one after another).
    uint tile() const { return layout.tile; }
    located locate(ulong stored) const { return located{layout.base_of(base, stored), layout.of(stored)}; }
    static located after(located at, uint r) {
        at.geometry.r += r;
        return at;
    }
    template <uint R>
    bool tiles() const {
        return layout.tile > 1u && layout.tile % R == 0u;
    }
    typename W::packet packet(thread const located &at, uint p) const {
        return detail::Loader<W>::load(at.row, at.geometry, p, k);
    }
    typename W::packet packet_simd(thread const located &at, uint p, uint sub) const {
        return TrellisDecoder<W>::load_simd(at.row, at.geometry, p, k, sub);
    }
    typename Block<W>::state run(thread const located &at, uint p) const {
        return Block<W>::load(at.row, at.geometry, p);
    }
    typename W::packet packet(thread const located &at, uint p, thread typename Block<W>::state &state) const {
        return Block<W>::packet(at.row, at.geometry, p, k, state);
    }
    uint codes_at(thread const located &at, uint bytes, uint unit) const {
        return uint(at.geometry.at(at.row, layout.codes, bytes, unit) - base);
    }
    uint high_at(thread const located &at, uint bytes, uint unit) const {
        return uint(at.geometry.at(at.row, layout.high, bytes, unit) - base);
    }
    uint scales_at(thread const located &at) const {
        return uint(at.geometry.scale_at(at.row, 0ul) - base);
    }
};

// ---------------------------------------------------------------------------
// The decoder of a packed element's emitted decode axes (`_CODE*`,
// `_COEFF*`): each axis value's component, chosen in one place.

namespace detail {

// The producer of codes CODES in planes of LOW and HIGH bits.
template <uint CODES, uint LOW, uint HIGH>
struct PlanesOf {
    typedef Planes<LOW, HIGH> type;
};
template <uint LOW, uint HIGH>
struct PlanesOf<SEISMIC_CODES_GRID, LOW, HIGH> {
    typedef Entries<LOW / 8u, HIGH> type;
};
template <uint LOW, uint HIGH>
struct PlanesOf<SEISMIC_CODES_TRELLIS, LOW, HIGH> {
    static_assert(HIGH == 0u || HIGH == 2u || HIGH == 4u, "Elastic trellis residual is 0, 2, or 4 bits");
#ifdef PACKETS_CONFIG_TRELLIS_COARSE
    typedef TrellisPlanes<LOW, 0u> type;
#else
    typedef TrellisPlanes<LOW, HIGH> type;
#endif
};

// The interpretation of LOW/HIGH-bit codes (a grid's with its signs and delta;
// trellis takes LOW as LUT planes and HIGH as zero-LUT residual bits).
template <uint CODES, uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS,
    bool DELTA, uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf;
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_UNSIGNED, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    typedef Unsigned type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_OFFSET, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    typedef Offset<OFFSET> type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_ODD, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    typedef OddCodes<OFFSET> type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_TWOS, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    static_assert(LOW + HIGH == 8, "two's complement codes are bytes");
    typedef Twos type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_TABLE, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    static_assert(LOW + HIGH == 4, "codebook codes are nibbles");
    typedef Table<TABLE> type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_E4M3, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    static_assert(LOW + HIGH == 8, "E4M3 codes are bytes");
    typedef E4M3Codes type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_GRID, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
    typedef Grid<GRID, INDEX_BITS, LANES, SIGNS, DELTA, DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> type;
};
template <uint LOW, uint HIGH, int OFFSET, uint TABLE, uint GRID, uint INDEX_BITS, uint LANES, uint SIGNS, bool DELTA,
    uint DELTA_EXPONENT, uint SIGN_BIT, uint SIGN_BITS, uint DELTA_BIT>
struct InterpretationOf<SEISMIC_CODES_TRELLIS, LOW, HIGH, OFFSET, TABLE, GRID, INDEX_BITS, LANES, SIGNS, DELTA,
    DELTA_EXPONENT, SIGN_BIT, SIGN_BITS, DELTA_BIT> {
#ifdef PACKETS_CONFIG_TRELLIS_COARSE
    typedef Trellis<LOW, GRID, 0u> type;
#else
    typedef Trellis<LOW, GRID, HIGH> type;
#endif
};

template <uint SCALE>
struct ScaleOf;
template <> struct ScaleOf<SEISMIC_SCALE_F16> { typedef F16Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_BF16> { typedef BF16Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_F32> { typedef F32Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_E8M0> { typedef E8M0Scale type; };
template <> struct ScaleOf<SEISMIC_SCALE_UE4M3> { typedef UE4M3Scale type; };

// The interpretation of BITS-bit local codes LOCAL.
template <uint LOCAL, uint BITS, int OFFSET>
struct LocalOf;
template <uint BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_UNSIGNED, BITS, OFFSET> { typedef LocalUnsigned<BITS> type; };
template <uint BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_TWOS, BITS, OFFSET> { typedef LocalTwos<BITS> type; };
template <uint BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_OFFSET, BITS, OFFSET> { typedef LocalOffset<BITS, OFFSET> type; };
template <uint BITS, int OFFSET> struct LocalOf<SEISMIC_CODES_ODD, BITS, OFFSET> { typedef LocalOdd<BITS, OFFSET> type; };

// The coefficients of codes CODES (whose entries carry the local codes at
// bit CARRIED_BIT, where it is not 0) under a bias of kind BIAS
// (`SEISMIC_BIAS_KIND_*`, 0 for none): a minimum of sign BIAS_SIGN, or a
// signed bias of exponent SIGNED_EXPONENT; a scale code is LOCAL_SCALE_BITS
// of a local code's LOCAL_BITS (under a signed bias, all but its sign bit).
template <uint COEFF, uint CODES, uint HIGH, uint SCALE, uint BIAS, int BIAS_SIGN, uint GROUP, uint STORAGE,
    uint FACTOR_GROUP, int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS, uint LOCAL_SCALE_BITS, uint LOCAL,
    int LOCAL_OFFSET, uint CARRIED_BIT, int SIGNED_EXPONENT>
struct CoefficientsOf;
template <uint CODES, uint HIGH, uint SCALE, uint BIAS, int BIAS_SIGN, uint GROUP, uint STORAGE, uint FACTOR_GROUP,
    int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS, uint LOCAL_SCALE_BITS, uint LOCAL, int LOCAL_OFFSET,
    uint CARRIED_BIT, int SIGNED_EXPONENT>
struct CoefficientsOf<SEISMIC_COEFF_DIRECT, CODES, HIGH, SCALE, BIAS, BIAS_SIGN, GROUP, STORAGE, FACTOR_GROUP,
    EXPONENT, CODE_EXPONENT, LOCAL_BITS, LOCAL_SCALE_BITS, LOCAL, LOCAL_OFFSET, CARRIED_BIT, SIGNED_EXPONENT> {
    typedef metal::conditional_t<CODES == SEISMIC_CODES_TRELLIS && HIGH != 0u,
        UE4M3PairScale, typename ScaleOf<SCALE>::type> ScaleType;
    typedef Direct<ScaleType, GROUP, BIAS == SEISMIC_BIAS_KIND_MINIMUM, STORAGE, CODE_EXPONENT> type;
};
template <uint CODES, uint HIGH, uint SCALE, uint BIAS, int BIAS_SIGN, uint GROUP, uint STORAGE, uint FACTOR_GROUP,
    int EXPONENT, int CODE_EXPONENT, uint LOCAL_BITS, uint LOCAL_SCALE_BITS, uint LOCAL, int LOCAL_OFFSET,
    uint CARRIED_BIT, int SIGNED_EXPONENT>
struct CoefficientsOf<SEISMIC_COEFF_HIER, CODES, HIGH, SCALE, BIAS, BIAS_SIGN, GROUP, STORAGE, FACTOR_GROUP,
    EXPONENT, CODE_EXPONENT, LOCAL_BITS, LOCAL_SCALE_BITS, LOCAL, LOCAL_OFFSET, CARRIED_BIT, SIGNED_EXPONENT> {
    static_assert(CARRIED_BIT == 0 || CODES == SEISMIC_CODES_GRID, "grid entries carry scale codes");
    typedef Hier<typename ScaleOf<SCALE>::type, FACTOR_GROUP, EXPONENT, CODE_EXPONENT, LOCAL_BITS,
        typename LocalOf<LOCAL, LOCAL_SCALE_BITS, LOCAL_OFFSET>::type,
        GROUP, BIAS == SEISMIC_BIAS_KIND_MINIMUM, BIAS_SIGN, CARRIED_BIT,
        metal::conditional_t<BIAS == SEISMIC_BIAS_KIND_SIGNED, SignedBias<SIGNED_EXPONENT, LOCAL_SCALE_BITS>,
            NoSignedBias>> type;
};

} // namespace detail

} // namespace packets

// ---------------------------------------------------------------------------
// Weight slots. Names are formed by token pasting from the bound prefix; a
// dense weight row is `k` contiguous elements.

#define PACKETS_DECODER(P)                                                                                      \
    packets::Packet<                                                                                            \
        packets::detail::PlanesOf<ELEMENT_CAT(P, _CODES), ELEMENT_CAT(P, _CODE_LOW_BITS), ELEMENT_CAT(P, _CODE_HIGH_BITS)>::type, \
        packets::detail::InterpretationOf<ELEMENT_CAT(P, _CODES), ELEMENT_CAT(P, _CODE_LOW_BITS), ELEMENT_CAT(P, _CODE_HIGH_BITS), \
            ELEMENT_CAT(P, _CODES_OFFSET), ELEMENT_CAT(P, _CODES_TABLE), ELEMENT_CAT(P, _CODES_GRID), ELEMENT_CAT(P, _CODES_GRID_INDEX_BITS), ELEMENT_CAT(P, _CODES_GRID_LANES), \
            ELEMENT_CAT(P, _CODES_GRID_SIGNS), ELEMENT_CAT(P, _CODES_GRID_DELTA) != 0,                          \
            ELEMENT_CAT(P, _CODES_GRID_DELTA_EXPONENT), ELEMENT_CAT(P, _CODES_GRID_SIGN_BIT),                   \
            ELEMENT_CAT(P, _CODES_GRID_SIGN_BITS), ELEMENT_CAT(P, _CODES_GRID_DELTA_BIT)>::type,                                                       \
        packets::detail::CoefficientsOf<ELEMENT_CAT(P, _COEFF), ELEMENT_CAT(P, _CODES), ELEMENT_CAT(P, _CODE_HIGH_BITS), ELEMENT_CAT(P, _COEFF_SCALE), \
            ELEMENT_CAT(P, _COEFF_BIAS), ELEMENT_CAT(P, _COEFF_BIAS_SIGN), ELEMENT_CAT(P, _COEFF_GROUP),            \
            ELEMENT_CAT(P, _LOGICAL_GROUP),                                                                     \
            ELEMENT_CAT(P, _COEFF_FACTOR_GROUP), ELEMENT_CAT(P, _COEFF_EXPONENT), ELEMENT_CAT(P, _CODES_EXPONENT),     \
            ELEMENT_CAT(P, _COEFF_LOCAL_BITS), ELEMENT_CAT(P, _COEFF_LOCAL_SCALE_BITS), ELEMENT_CAT(P, _COEFF_LOCAL), \
            ELEMENT_CAT(P, _COEFF_LOCAL_OFFSET),                                                                \
            ELEMENT_CAT(P, _COEFF_CARRIED), ELEMENT_CAT(P, _COEFF_SIGNED_BIAS_EXPONENT)>::type,                 \
        packets::detail::Forms<ELEMENT_CAT(P, _FORM_PACK) != 0, ELEMENT_CAT(P, _FORM_PACK_CENTRE),                       \
            ELEMENT_CAT(P, _FORM_PACK_OFFSET), ELEMENT_CAT(P, _FORM_PACK_RESIDUE),                              \
            ELEMENT_CAT(P, _FORM_PACK_SUMS) != 0, ELEMENT_CAT(P, _FORM_INT8) != 0,                              \
            ELEMENT_CAT(P, _FORM_MATRIX_CODES) != 0, ELEMENT_CAT(P, _FORM_MATRIX_RUNS),                          \
            ELEMENT_CAT(P, _FORM_MATRIX_SYMMETRIC) != 0>>
#define PACKETS_ROWS(P)                                                                                \
    packets::Rows16 { ELEMENT_CAT(P, _ROW_STRIDE_BYTES), ELEMENT_CAT(P, _ROW_CODES), ELEMENT_CAT(P, _ROW_HIGH), \
        ELEMENT_CAT(P, _ROW_SCALES), ELEMENT_CAT(P, _ROW_SUPERS), ELEMENT_CAT(P, _TILE_ROWS), 0,            \
        ELEMENT_CAT(P, _ROW_SCALES_BYTES), ELEMENT_CAT(P, _ROW_SUPERS_BYTES) }
#define PACKETS_DENSE(P) packets::Dense<element::Of<ELEMENT_KIND(P)>::type>
#define PACKETS_ROWS16_DENSE(E, k) packets::Rows16 { ulong(k) * E::bytes, 0, 0, 0, 0, 1, 0 }

// Binds slot `SLOT` to the decoder type `TYPE`.
#define PACKETS_BIND(SLOT, TYPE) namespace packets { typedef TYPE SLOT; }

#if defined(KERNEL_W0)
#if ELEMENT_HAS(KERNEL_W0, _KIND_DENSE)
PACKETS_BIND(W0, PACKETS_DENSE(KERNEL_W0))
#define KERNEL_W0_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W0)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W0, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W0, _LAYOUT_ROWS32)
#error "KERNEL_W0 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W0, PACKETS_DECODER(KERNEL_W0))
#define KERNEL_W0_LAYOUT(k) PACKETS_ROWS(KERNEL_W0)
#endif
// The slot's operand recipe (`operands(W)`): 0 = rounded, 1 = NVFP4 amax/6,
// 2 = NVFP4 four-over-six MAE, 3 = MXFP8.
namespace packets { constant constexpr int W0_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W0, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W1)
#if ELEMENT_HAS(KERNEL_W1, _KIND_DENSE)
PACKETS_BIND(W1, PACKETS_DENSE(KERNEL_W1))
#define KERNEL_W1_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W1)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W1, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W1, _LAYOUT_ROWS32)
#error "KERNEL_W1 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W1, PACKETS_DECODER(KERNEL_W1))
#define KERNEL_W1_LAYOUT(k) PACKETS_ROWS(KERNEL_W1)
#endif
namespace packets { constant constexpr int W1_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W1, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W2)
#if ELEMENT_HAS(KERNEL_W2, _KIND_DENSE)
PACKETS_BIND(W2, PACKETS_DENSE(KERNEL_W2))
#define KERNEL_W2_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W2)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W2, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W2, _LAYOUT_ROWS32)
#error "KERNEL_W2 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W2, PACKETS_DECODER(KERNEL_W2))
#define KERNEL_W2_LAYOUT(k) PACKETS_ROWS(KERNEL_W2)
#endif
namespace packets { constant constexpr int W2_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W2, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W3)
#if ELEMENT_HAS(KERNEL_W3, _KIND_DENSE)
PACKETS_BIND(W3, PACKETS_DENSE(KERNEL_W3))
#define KERNEL_W3_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W3)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W3, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W3, _LAYOUT_ROWS32)
#error "KERNEL_W3 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W3, PACKETS_DECODER(KERNEL_W3))
#define KERNEL_W3_LAYOUT(k) PACKETS_ROWS(KERNEL_W3)
#endif
namespace packets { constant constexpr int W3_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W3, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W4)
#if ELEMENT_HAS(KERNEL_W4, _KIND_DENSE)
PACKETS_BIND(W4, PACKETS_DENSE(KERNEL_W4))
#define KERNEL_W4_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W4)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W4, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W4, _LAYOUT_ROWS32)
#error "KERNEL_W4 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W4, PACKETS_DECODER(KERNEL_W4))
#define KERNEL_W4_LAYOUT(k) PACKETS_ROWS(KERNEL_W4)
#endif
namespace packets { constant constexpr int W4_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W4, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W5)
#if ELEMENT_HAS(KERNEL_W5, _KIND_DENSE)
PACKETS_BIND(W5, PACKETS_DENSE(KERNEL_W5))
#define KERNEL_W5_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W5)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W5, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W5, _LAYOUT_ROWS32)
#error "KERNEL_W5 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W5, PACKETS_DECODER(KERNEL_W5))
#define KERNEL_W5_LAYOUT(k) PACKETS_ROWS(KERNEL_W5)
#endif
namespace packets { constant constexpr int W5_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W5, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W6)
#if ELEMENT_HAS(KERNEL_W6, _KIND_DENSE)
PACKETS_BIND(W6, PACKETS_DENSE(KERNEL_W6))
#define KERNEL_W6_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W6)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W6, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W6, _LAYOUT_ROWS32)
#error "KERNEL_W6 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W6, PACKETS_DECODER(KERNEL_W6))
#define KERNEL_W6_LAYOUT(k) PACKETS_ROWS(KERNEL_W6)
#endif
namespace packets { constant constexpr int W6_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W6, _OPERAND_RECIPE); }
#endif

#if defined(KERNEL_W7)
#if ELEMENT_HAS(KERNEL_W7, _KIND_DENSE)
PACKETS_BIND(W7, PACKETS_DENSE(KERNEL_W7))
#define KERNEL_W7_LAYOUT(k) PACKETS_ROWS16_DENSE(element::Of<ELEMENT_KIND(KERNEL_W7)>::type, k)
#elif !ELEMENT_HAS(KERNEL_W7, _LAYOUT_ROWS16) && !ELEMENT_HAS(KERNEL_W7, _LAYOUT_ROWS32)
#error "KERNEL_W7 must be dense or in the rows16 or rows32 layout"
#else
PACKETS_BIND(W7, PACKETS_DECODER(KERNEL_W7))
#define KERNEL_W7_LAYOUT(k) PACKETS_ROWS(KERNEL_W7)
#endif
namespace packets { constant constexpr int W7_OPERAND_RECIPE = ELEMENT_CAT(KERNEL_W7, _OPERAND_RECIPE); }
#endif
