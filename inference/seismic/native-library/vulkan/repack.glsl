// Seismic native library (Vulkan): the registered `repack` of an external
// GGUF source into rows16 storage, the Vulkan resident layout, one row
// tile's place at a time. `#include <seismic/repack.glsl>`. The one
// placement the resident import (`repack_weight`) and expert streaming's
// conversions (the kernels' streaming windows) write by, so a slot holds
// exactly the bytes a resident import places.
//
// The conversion is data: its word form (`seismic_lang::repack::WordTable`,
// whose docs give the table's format), emitted as SEISMIC_CONVERSION_<C>_*,
// gives every 32-bit word of a source packet's record, the packet's storage
// group's share of each row plane, as the OR of pieces: runs of source bits
// or bits of values its postfix ops compute. The prefix renders it as code
// (SEISMIC_CONVERSION_<C>_UNIT, a unit of the code planes' words, and
// SEISMIC_CONVERSION_<C>_FIXED, the other words: the group roles' shares).
//
// A row tile is 16 rows x one unit of the span's columns
// (SEISMIC_CONVERSION_<C>_UNIT_COLUMNS: 32, or more where 32 columns of a
// code plane are no whole words). A unit divides its group, so a tile covers
// a whole packet or part of a larger one, and a code plane's share of a tile
// row is whole record words (a unit of the span); the tile at a group's
// first column also places that group's other record words.
// Stored-but-unoccupied bytes (plane alignment tails) are written as zero,
// so the result is fully defined.
//
// `REPACK_TILE(NAME, C, S, D)` defines `NAME_tile_columns()`, a tile's
// columns, and `NAME_place(packet, scale, row, column0)` for conversion `C`
// from source element `S` into tensor `D`'s rows16 rows: one row's tile of
// columns from `column0`, `packet` the address of the source
// packet holding that column (a planar source's, of its codes, and `scale`
// the address of the scale its tile holds; unread by any other), `row` the
// address of the stored row; and `NAME_place_shared(packet, scale, row,
// column0)`, the same placement from the packet at byte offset `packet` of
// the group memory (a copy of the source, the packet at a multiple of its
// alignment: the conversion's `_SHARED` code). Placing reads no other invocation's words, so any invocations may
// place any rows' tiles. `D` is rows16 with no padding groups, so every
// stored tile holds source packets: `REPACK_ROWS16(P)`, a preprocessor
// condition, is whether a binding is, and a kernel placing into rows16
// declines (`#error`) any other with it; `REPACK_TILE` fails to compile
// otherwise, an invariant violation.
//
// A tensor's or element's geometry, which a conversion's or a copy's
// addressing reads, is read through its ABI prefix `P` outside `#if`
// (glslang pastes no tokens there): `REPACK_GROUP(P)` (its storage group's
// elements), `REPACK_PACKET_BYTES(P)` (a packet's bytes, a dense element's
// one element's), `REPACK_ROW_BYTES(P)` and `REPACK_ROW_GROUPS(P)` (a row
// layout's stored row and its groups), and a GGUF source's grid of scales,
// `REPACK_PLANAR(P)`, `REPACK_GRID_SCALE_BYTES(P)`,
// `REPACK_GRID_TILE_ROWS(P)` and `REPACK_GRID_TILE_COLUMNS(P)`; and the
// strides of a [*, N, K] tensor's matrix, `REPACK_STRIDE_1(P)` (its rows) and
// `REPACK_STRIDE_2(P)` (its columns). A row layout's strides count rows, any
// other's packets: `REPACK_ROWS(P)`, a preprocessor condition.
#include <seismic/element.glsl>

#define REPACK_GROUP(P) P##_LOGICAL_GROUP
#define REPACK_PACKET_BYTES(P) P##_PACKET_SIZE
#define REPACK_ROW_BYTES(P) P##_ROW_STRIDE_BYTES
#define REPACK_ROW_GROUPS(P) P##_ROW_GROUPS
#define REPACK_PLANAR(P) (P##_GRID_PLANAR != 0)
#define REPACK_GRID_SCALE_BYTES(P) P##_GRID_SCALE_BYTES
#define REPACK_GRID_TILE_ROWS(P) P##_GRID_TILE_ROWS
#define REPACK_GRID_TILE_COLUMNS(P) P##_GRID_TILE_COLUMNS
#define REPACK_ROWS(P) (P(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS)
#define REPACK_ROWS16(P) (P(SEISMIC_AXIS_LAYOUT) == SEISMIC_LAYOUT_ROWS16)
#define REPACK_STRIDE_1(P) P##_STRIDE_1
#define REPACK_STRIDE_2(P) P##_STRIDE_2

// The rows of a conversion's tile as the code computes with them: unsigned.
// `REPACK_TILE_ROWS_INT`, the same count as a signed literal for a
// preprocessor `#if` (glslang's divides by no unsigned one), is the Vulkan
// prefix's (`native::abi`), which states the conversion's `TILE_ROWS` once.
#define REPACK_TILE_ROWS uint(REPACK_TILE_ROWS_INT)

// A planar source's geometry, written once: every reader of one (the
// resident import's repack_weight.comp, the streaming windows) lays a
// matrix's bytes by it. A matrix of `[N, K]` is its codes plane (`N` rows of
// the source's packets per row, `ceil(K / group)`, each `packet - scale`
// code bytes) then its grid of scales (`ceil(N / tile rows)` rows of
// `ceil(K / tile columns)`), as the file stores them
// (`ExternalPacketLayout::packet_pieces`, `matrix_bytes`).
//
// `REPACK_PLANAR_SOURCE(PFX, S, N, K)` defines, for source element prefix `S`
// and the matrix extents `N`, `K`, the functions `PFX_row_packets()`,
// `PFX_grid_columns()`, `PFX_code_bytes()` (a packet's), `PFX_codes_bytes()`
// (the plane's), `PFX_matrix_bytes()`, and, from a matrix's first byte,
// `PFX_code_at(row, packet)` and `PFX_scale_at(row, packet)`. A source of no
// grid has no tile (read as 1x1) and is not asked.
#define REPACK_PLANAR_SOURCE(PFX, S, N, K) \
    uint64_t PFX##_row_packets() { \
        return seismic_quotient(uint64_t(K) + uint64_t(S##_LOGICAL_GROUP) - 1ul, uint(S##_LOGICAL_GROUP)); \
    } \
    uint64_t PFX##_grid_columns() { \
        const uint64_t columns = max(uint64_t(S##_GRID_TILE_COLUMNS), 1ul); \
        return seismic_quotient(uint64_t(K) + columns - 1ul, uint(columns)); \
    } \
    uint64_t PFX##_code_bytes() { \
        return uint64_t(S##_PACKET_SIZE) - uint64_t(S##_GRID_SCALE_BYTES); \
    } \
    uint64_t PFX##_codes_bytes() { \
        return uint64_t(N) * PFX##_row_packets() * PFX##_code_bytes(); \
    } \
    uint64_t PFX##_matrix_bytes() { \
        const uint64_t rows = max(uint64_t(S##_GRID_TILE_ROWS), 1ul); \
        return PFX##_codes_bytes() + seismic_quotient(uint64_t(N) + rows - 1ul, uint(rows)) * PFX##_grid_columns() \
            * uint64_t(S##_GRID_SCALE_BYTES); \
    } \
    uint64_t PFX##_code_at(uint64_t row, uint64_t packet) { \
        return (row * PFX##_row_packets() + packet) * PFX##_code_bytes(); \
    } \
    uint64_t PFX##_scale_at(uint64_t row, uint64_t packet) { \
        const uint64_t rows = max(uint64_t(S##_GRID_TILE_ROWS), 1ul), columns = max(uint64_t(S##_GRID_TILE_COLUMNS), 1ul); \
        return PFX##_codes_bytes() \
            + (seismic_quotient(row, uint(rows)) * PFX##_grid_columns() \
                + seismic_quotient(packet * uint64_t(S##_LOGICAL_GROUP), uint(columns))) \
            * uint64_t(S##_GRID_SCALE_BYTES); \
    }

// What a conversion reads its source by: a planar source (`S_GRID_PLANAR`)
// its packet's codes and its tile's scale, any other its packet.
#define REPACK_DETAIL_PLANAR_1(planar, plain) planar
#define REPACK_DETAIL_PLANAR_0(planar, plain) plain
#define REPACK_DETAIL_PLANAR_(flag) REPACK_DETAIL_PLANAR_##flag
#define REPACK_DETAIL_PLANAR(flag) REPACK_DETAIL_PLANAR_(flag)

// `count` bytes at `place`, zero.
void repack_detail_zero_bytes(uint64_t place, uint64_t count) {
    for (uint64_t at = 0ul; at < count; ++at)
        element_u8_put(place + at, 0u);
}

// Macro-inlined store of `BYTES` bytes from `WORDS[FIRST..]` at `PLACE` in
// stores of `UNIT` bytes (all compile-time constants at every call site):
// avoids passing `uint words[C##_WORDS]` by value into non-inlined helpers and
// avoids dynamic Function-array `OpAccessChain` indexing on drivers with
// `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issues #355/#500).
#define REPACK_DETAIL_STORE(PLACE, WORDS, FIRST, BYTES, UNIT) \
    do { \
        if ((BYTES) > 0u) { \
            const uint64_t rds_place = (PLACE); \
            if ((UNIT) == 16u) { \
                [[unroll]] for (uint rds_at = 0u; rds_at < (BYTES) / 4u; rds_at += 4u) \
                    element_uvec4_put(rds_place + 4ul * uint64_t(rds_at), \
                        uvec4((WORDS)[(FIRST) + rds_at], (WORDS)[(FIRST) + rds_at + 1u], \
                            (WORDS)[(FIRST) + rds_at + 2u], (WORDS)[(FIRST) + rds_at + 3u])); \
            } else if ((UNIT) == 8u) { \
                [[unroll]] for (uint rds_at = 0u; rds_at < (BYTES) / 4u; rds_at += 2u) \
                    element_uvec2_put(rds_place + 4ul * uint64_t(rds_at), \
                        uvec2((WORDS)[(FIRST) + rds_at], (WORDS)[(FIRST) + rds_at + 1u])); \
            } else if ((UNIT) == 4u) { \
                [[unroll]] for (uint rds_at = 0u; rds_at < (BYTES) / 4u; ++rds_at) \
                    element_u32_put(rds_place + 4ul * uint64_t(rds_at), (WORDS)[(FIRST) + rds_at]); \
            } else if ((UNIT) == 2u) { \
                [[unroll]] for (uint rds_hw = 0u; rds_hw < (BYTES) / 2u; ++rds_hw) \
                    element_u16_put(rds_place + 2ul * uint64_t(rds_hw), \
                        (WORDS)[(FIRST) + rds_hw / 2u] >> (16u * (rds_hw % 2u))); \
            } else { \
                [[unroll]] for (uint rds_b = 0u; rds_b < (BYTES); ++rds_b) \
                    element_u8_put(rds_place + uint64_t(rds_b), \
                        (WORDS)[(FIRST) + rds_b / 4u] >> (8u * (rds_b % 4u))); \
            } \
        } \
    } while (false)

// C, S and D are complete ABI prefixes; paste their suffixes here so
// conversion presence flags are not expanded while forwarding a prefix.
#define REPACK_TILE(NAME, C, S, D) \
    /* `D` is rows16 (an undefined name otherwise) with no padding groups. */ \
    struct NAME##_binding { \
        int rows16[D##_LAYOUT_ROWS16]; \
        int unpadded[D##_GROUP_MULTIPLE == 1 ? 1 : -1]; \
    }; \
    uint NAME##_tile_columns() { \
        return uint(C##_UNIT_COLUMNS); \
    } \
    /* The row's alignment tails, zero, by its last tile. */ \
    void NAME##_place_tails(uint64_t row, uint column0) { \
        if (uint64_t(column0 + NAME##_tile_columns()) == uint64_t(D##_ROW_GROUPS) * uint(S##_LOGICAL_GROUP)) { \
            repack_detail_zero_bytes(row + D##_ROW_CODES + D##_ROW_CODES_BYTES, D##_ROW_CODES_TAIL); \
            repack_detail_zero_bytes(row + D##_ROW_HIGH + D##_ROW_HIGH_BYTES, D##_ROW_HIGH_TAIL); \
            repack_detail_zero_bytes(row + D##_ROW_SCALES + D##_ROW_SCALES_BYTES, \
                D##_ROW_SCALES_TAIL); \
            repack_detail_zero_bytes(row + D##_ROW_SUPERS + D##_ROW_SUPERS_BYTES, \
                D##_ROW_SUPERS_TAIL); \
        } \
    } \
    void NAME##_place(uint64_t packet, uint64_t scale, uint64_t row, uint column0) { \
        const uint within = column0 % uint(S##_LOGICAL_GROUP); \
        const uint unit = column0 / uint(C##_UNIT_COLUMNS); \
        uint words[C##_WORDS]; \
        REPACK_DETAIL_PLANAR(S##_GRID_PLANAR)(C##_UNIT(packet, scale, within / uint(C##_UNIT_COLUMNS), words), \
            C##_UNIT(packet, within / uint(C##_UNIT_COLUMNS), words)); \
        REPACK_DETAIL_STORE(row + D##_ROW_CODES + uint64_t(unit) * (4ul * uint64_t(C##_CODES_UNIT_WORDS)), \
            words, 0u, 4u * uint(C##_CODES_UNIT_WORDS), uint(C##_CODES_ALIGNMENT)); \
        REPACK_DETAIL_STORE(row + D##_ROW_HIGH + uint64_t(unit) * (4ul * uint64_t(C##_HIGH_UNIT_WORDS)), \
            words, uint(C##_CODES_UNIT_WORDS), 4u * uint(C##_HIGH_UNIT_WORDS), uint(C##_HIGH_ALIGNMENT)); \
        if (within == 0u) { \
            const uint64_t group = uint64_t(column0 / uint(S##_LOGICAL_GROUP)); \
            REPACK_DETAIL_PLANAR(S##_GRID_PLANAR)(C##_FIXED(packet, scale, words), C##_FIXED(packet, words)); \
            REPACK_DETAIL_STORE(row + D##_ROW_SCALES + group * uint64_t(C##_SCALES_BYTES), \
                words, uint(C##_SCALES_WORD), uint(C##_SCALES_BYTES), uint(C##_SCALES_ALIGNMENT)); \
            REPACK_DETAIL_STORE(row + D##_ROW_SUPERS + group * uint64_t(C##_SUPERS_BYTES), \
                words, uint(C##_SUPERS_WORD), uint(C##_SUPERS_BYTES), uint(C##_SUPERS_ALIGNMENT)); \
        } \
        NAME##_place_tails(row, column0); \
    } \
    void NAME##_place_shared(uint packet, uint scale, uint64_t row, uint column0) { \
        const uint within = column0 % uint(S##_LOGICAL_GROUP); \
        const uint unit = column0 / uint(C##_UNIT_COLUMNS); \
        uint words[C##_WORDS]; \
        REPACK_DETAIL_PLANAR(S##_GRID_PLANAR)(C##_UNIT_SHARED(packet, scale, within / uint(C##_UNIT_COLUMNS), words), \
            C##_UNIT_SHARED(packet, within / uint(C##_UNIT_COLUMNS), words)); \
        REPACK_DETAIL_STORE(row + D##_ROW_CODES + uint64_t(unit) * (4ul * uint64_t(C##_CODES_UNIT_WORDS)), \
            words, 0u, 4u * uint(C##_CODES_UNIT_WORDS), uint(C##_CODES_ALIGNMENT)); \
        REPACK_DETAIL_STORE(row + D##_ROW_HIGH + uint64_t(unit) * (4ul * uint64_t(C##_HIGH_UNIT_WORDS)), \
            words, uint(C##_CODES_UNIT_WORDS), 4u * uint(C##_HIGH_UNIT_WORDS), uint(C##_HIGH_ALIGNMENT)); \
        if (within == 0u) { \
            const uint64_t group = uint64_t(column0 / uint(S##_LOGICAL_GROUP)); \
            REPACK_DETAIL_PLANAR(S##_GRID_PLANAR)(C##_FIXED_SHARED(packet, scale, words), C##_FIXED_SHARED(packet, words)); \
            REPACK_DETAIL_STORE(row + D##_ROW_SCALES + group * uint64_t(C##_SCALES_BYTES), \
                words, uint(C##_SCALES_WORD), uint(C##_SCALES_BYTES), uint(C##_SCALES_ALIGNMENT)); \
            REPACK_DETAIL_STORE(row + D##_ROW_SUPERS + group * uint64_t(C##_SUPERS_BYTES), \
                words, uint(C##_SUPERS_WORD), uint(C##_SUPERS_BYTES), uint(C##_SUPERS_ALIGNMENT)); \
        } \
        NAME##_place_tails(row, column0); \
    }
