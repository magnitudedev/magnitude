// Expert streaming's conversion of staged records on Vulkan, by windows; the
// Vulkan form of `metal/lib/streaming/window.h`: one item is a row tile of a
// record (16 rows) and a window of its packets along those rows. The
// workgroup copies the item's stored bytes from staging into its window
// (group memory, SEISMIC_CONST_WINDOW_BYTES from the byte offset the
// includer gives) in the widest loads their address admits, then places the
// window's column tiles by `repack_weight`'s placement
// (<seismic/repack.glsl>, its `_shared` form, reading the copy), so a slot
// holds exactly the bytes a resident import places. The call follows its
// round's wait, which ended at a park the host opened after staging, so the
// staged bytes are read as plain loads.
//
// The window rule is `streaming/window.hpp`'s, asked over the source tensor's
// real row stride (a record's rows and a row's packets are contiguous, GGUF's
// [N, K] packets), and the item count's one owner (`NAME_items`), which the
// grid's workgroups stride over.
//
// A planar source (`REPACK_PLANAR(S)`: a record is each matrix's codes plane,
// then its grid of scales) is windowed over its packets' codes alone
// (`NAME_packet_bytes`), and beside them, after them in the window, holds
// the scales of the tiles its packets lie in (`NAME_scale_area`: a row's own
// where a grid tile is one row, else one row of the grid's), whose bytes
// come off the codes' (`NAME_codes_bytes`), so the window rule, the copy and
// the placement are one path for every source, a plain source's scale area
// empty. Each copy is `streaming_window_copy`'s.
//
// Every invocation places: the workgroup's invocations in sixteens, each
// sixteen one column tile at a time, an invocation a row of it (a 32-lane
// subgroup two tiles at once). Placing reads no other invocation's words
// (no subgroup or group-memory exchange: a tile's row is one invocation's
// alone), so a sixteen is any 16 invocations, the halving resting on
// REPACK_TILE_ROWS 16 alone. A dense float record (a `repack` between dense
// representations) converts row by row, each element as `import_dense`
// converts it (decoded to F32, rounded into the destination).
//
// Per binding, `REPACK_TILE(NAME, C, S, D)` followed by
// `STREAMING_PACKED(NAME, S, SRC, D, N, K)` (conversion `C` from source
// element `S` into rows16) or `STREAMING_DENSE(NAME, S, U, SRC,
// D, N, K)` (dense `S` into dense `U`) defines, over source tensor `SRC`'s
// and destination `D`'s strides and the record's [N, K] matrix:
// - `NAME_items()`, a record's items: a packed record's row tiles by its
//   windows, a dense record's spans of elements;
// - `NAME_convert(record, destination, item, window)`, item `item` of the
//   source record at `record` into the destination record at `destination`,
//   by the whole workgroup, a packed record's through the window at byte
//   `window` (a multiple of 16) of the group memory: every invocation calls
//   it, and it begins with a workgroup barrier (the caller issues
//   `streaming_publish_barrier()` after it).
// The includer includes lib/streaming/control.glsl first.
#include <seismic/repack.glsl>
#include "../../../streaming/window.hpp"

// `rows` spans of `span` bytes, from device address `from` (a row each
// `stride` bytes) to group-memory byte `to` (16-byte aligned; a row each
// `pitch` bytes, a multiple of 4 whenever `rows > 1u`), by the workgroup's
// invocations at once: reads staged bytes through coherent references
// (bypassing stale L0/L1 lines on recycled host-shared memory) in the widest
// aligned loads (to 16 bytes) every row's start admits, and writes every word
// through `seismic_shared_i32` alone so window copies, `_place_shared`
// conversions, and landing control words share one Workgroup block without
// cross-block aliasing.
void streaming_window_copy(uint64_t from, uint64_t stride, uint to, uint pitch, uint span, uint rows) {
    const uint tid = gl_LocalInvocationIndex, threads = gl_WorkGroupSize.x;
    const uint64_t starts = from | (rows > 1u ? stride | uint64_t(pitch) : 0ul);
    const uint unit = (starts & 15ul) == 0ul ? 16u
        : (starts & 7ul) == 0ul              ? 8u
        : (starts & 3ul) == 0ul              ? 4u
        : (starts & 1ul) == 0ul              ? 2u
                                             : 1u;
    if (unit >= 4u) {
        const uint units = span / unit;
        for (uint i = tid; i < rows * units; i += threads) {
            const uint row = i / units, byte = i % units * unit;
            const uint64_t at = from + uint64_t(row) * stride + uint64_t(byte);
            const uint word = (to + row * pitch + byte) >> 2u;
            if (unit == 16u) {
                const uvec4 v = streaming_coherent_uvec4_t(at).v;
                seismic_shared_i32[word] = int(v.x);
                seismic_shared_i32[word + 1u] = int(v.y);
                seismic_shared_i32[word + 2u] = int(v.z);
                seismic_shared_i32[word + 3u] = int(v.w);
            } else if (unit == 8u) {
                const uvec2 pair = streaming_coherent_uvec2_t(at).v;
                seismic_shared_i32[word] = int(pair.x);
                seismic_shared_i32[word + 1u] = int(pair.y);
            } else {
                seismic_shared_i32[word] = int(streaming_coherent_u32_t(at).v);
            }
        }
        const uint tail_start = units * unit;
        const uint tail = span - tail_start;
        const uint tail_words = (tail + 3u) >> 2u;
        for (uint i = tid; i < rows * tail_words; i += threads) {
            const uint row = i / tail_words, byte = tail_start + (i % tail_words) * 4u;
            const uint64_t row_from = from + uint64_t(row) * stride;
            uint packed = 0u;
            [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                if (byte + b < span)
                    packed |= uint(streaming_coherent_u8_t(row_from + uint64_t(byte + b)).v) << (8u * b);
            }
            seismic_shared_i32[(to + row * pitch + byte) >> 2u] = int(packed);
        }
    } else {
        const uint words = (span + 3u) >> 2u;
        for (uint i = tid; i < rows * words; i += threads) {
            const uint row = i / words, byte = (i % words) * 4u;
            const uint64_t row_from = from + uint64_t(row) * stride;
            uint packed = 0u;
            if (unit == 2u && byte + 4u <= span) {
                const uint lo = uint(streaming_coherent_u16_t(row_from + uint64_t(byte)).v);
                const uint hi = uint(streaming_coherent_u16_t(row_from + uint64_t(byte + 2u)).v);
                packed = lo | (hi << 16u);
            } else {
                [[unroll]] for (uint b = 0u; b < 4u; ++b) {
                    if (byte + b < span)
                        packed |= uint(streaming_coherent_u8_t(row_from + uint64_t(byte + b)).v) << (8u * b);
                }
            }
            seismic_shared_i32[(to + row * pitch + byte) >> 2u] = int(packed);
        }
    }
}

#define STREAMING_PACKED(NAME, S, SRC, D, N, K) \
    /* A window holds a source packet of each row of a tile. */ \
    struct NAME##_window { \
        int fits[STREAMING_WINDOW_FITS(REPACK_TILE_ROWS_INT, REPACK_PACKET_BYTES(S), SEISMIC_CONST_WINDOW_BYTES) \
            ? 1 : -1]; \
    }; \
    /* The source's planar geometry (<seismic/repack.glsl>): its packets' */ \
    /* codes and, under a grid, its scales; a plain source has no scale. */ \
    REPACK_PLANAR_SOURCE(NAME##_plane, S, N, K) \
    /* A source's stored row: its packets (the window rule's row length), */ \
    /* the source row's own, and its codes' bytes (a planar source's are */ \
    /* its codes plane's, the grid following the plane). */ \
    uint NAME##_row_packets() { \
        return streaming_window_row_packets(uint64_t(REPACK_ROW_GROUPS(D)) * uint64_t(REPACK_GROUP(S)), \
            uint(REPACK_GROUP(S))); \
    } \
    uint NAME##_source_packets() { \
        return uint(seismic_quotient(uint64_t(K) + uint64_t(REPACK_GROUP(S)) - 1ul, uint(REPACK_GROUP(S)))); \
    } \
    uint NAME##_packet_bytes() { \
        return uint(NAME##_plane_code_bytes()); \
    } \
    /* Whether the source is planar. */ \
    bool NAME##_planar() { \
        return REPACK_PLANAR(S); \
    } \
    /* The source's strides in packets: a planar source strides by */ \
    /* matrices (its tensor's last two axes are one unit), its rows and */ \
    /* packets those of its codes plane. */ \
    uint64_t NAME##_source_stride_1() { \
        return NAME##_planar() ? NAME##_plane_row_packets() : uint64_t(REPACK_STRIDE_1(SRC)); \
    } \
    uint64_t NAME##_source_stride_2() { \
        return NAME##_planar() ? 1ul : uint64_t(REPACK_STRIDE_2(SRC)); \
    } \
    /* A planar source's scales area: `scale_rows` rows of a window's most */ \
    /* scales (a row of its packets lies in at most `scales_per_row` tiles */ \
    /* along it: the window's first packet need not be a tile's first). */ \
    uint NAME##_scale_rows() { \
        return !NAME##_planar() ? 0u : uint(REPACK_GRID_TILE_ROWS(S)) == 1u ? REPACK_TILE_ROWS : 1u; \
    } \
    uint NAME##_scales_per_row() { \
        const uint columns = max(uint(REPACK_GRID_TILE_COLUMNS(S)), 1u); \
        const uint most = uint(SEISMIC_CONST_WINDOW_BYTES) / (REPACK_TILE_ROWS * NAME##_packet_bytes()); \
        return !NAME##_planar() ? 0u : (most * uint(REPACK_GROUP(S)) + columns - 1u) / columns + 1u; \
    } \
    uint NAME##_scale_pitch() { \
        return (NAME##_scales_per_row() * uint(REPACK_GRID_SCALE_BYTES(S)) + 3u) / 4u * 4u; \
    } \
    uint NAME##_scale_area() { \
        return (NAME##_scale_rows() * NAME##_scale_pitch() + 15u) / 16u * 16u; \
    } \
    /* The window's bytes the codes have: the rule's window. */ \
    uint NAME##_codes_bytes() { \
        return uint(SEISMIC_CONST_WINDOW_BYTES) - NAME##_scale_area(); \
    } \
    /* The bytes between the source's rows. */ \
    uint NAME##_stride() { \
        return uint(NAME##_source_stride_1()) * NAME##_packet_bytes(); \
    } \
    /* The packets of a row a window holds, and a row's windows. */ \
    uint NAME##_packets() { \
        return streaming_window_packets(REPACK_TILE_ROWS, NAME##_row_packets(), NAME##_packet_bytes(), \
            NAME##_stride(), NAME##_codes_bytes()); \
    } \
    uint NAME##_windows() { \
        return streaming_window_count(NAME##_row_packets(), NAME##_packets()); \
    } \
    uint64_t NAME##_items() { \
        return seismic_quotient(uint64_t(N) + REPACK_TILE_ROWS - 1u, uint(REPACK_TILE_ROWS)) * uint64_t(NAME##_windows()); \
    } \
    void NAME##_convert(uint64_t record, uint64_t destination, uint64_t item, uint window) { \
        streaming_barrier(); \
        const uint packet_bytes = NAME##_packet_bytes(); \
        const uint windows = NAME##_windows(), packets = NAME##_packets(), stride = NAME##_stride(); \
        /* An item is 32-bit: `conveyed_items` narrows to uint. */ \
        uint64_t item_rows, item_window; \
        seismic_split(uint(item), uint64_t(windows), item_rows, item_window); \
        const uint64_t n0 = item_rows * REPACK_TILE_ROWS; \
        const uint rows = uint(min(uint64_t(REPACK_TILE_ROWS), uint64_t(N) - n0)); \
        /* The window's packets of each row, and where they lie in the */ \
        /* window: its rows `pitch` apart. */ \
        const bool whole = streaming_window_whole(REPACK_TILE_ROWS, stride, NAME##_codes_bytes()); \
        const uint first = uint(item_window) * packets; \
        const uint stored = streaming_window_stored(first, packets, NAME##_source_packets()); \
        const uint pitch = streaming_window_pitch(REPACK_TILE_ROWS, packet_bytes, packets, stride, \
            NAME##_codes_bytes()); \
        const uint64_t from = record + (n0 * NAME##_source_stride_1() + \
            uint64_t(first) * NAME##_source_stride_2()) * uint64_t(packet_bytes); \
        /* A whole tile is one span from its first row to its last row's */ \
        /* last packet, rows at the source's stride, so at the window's. */ \
        if (whole) \
            streaming_window_copy(from, 0ul, window, 0u, (rows - 1u) * stride + stored * packet_bytes, 1u); \
        else \
            streaming_window_copy(from, uint64_t(stride), window, pitch, stored * packet_bytes, rows); \
        /* A planar source's scales of the tiles the window's packets lie */ \
        /* in, after its codes: the record's grid follows its codes plane. */ \
        const uint scale_bytes = uint(REPACK_GRID_SCALE_BYTES(S)), tile_columns = max(uint(REPACK_GRID_TILE_COLUMNS(S)), 1u), \
            tile_rows = max(uint(REPACK_GRID_TILE_ROWS(S)), 1u); \
        const uint scale_at = window + NAME##_codes_bytes(), scale0 = first * uint(REPACK_GROUP(S)) / tile_columns; \
        if (NAME##_planar() && stored > 0u) { \
            const uint count = (first + stored - 1u) * uint(REPACK_GROUP(S)) / tile_columns - scale0 + 1u; \
            const uint64_t grid = record + NAME##_plane_scale_at(n0, uint64_t(first)); \
            streaming_window_copy(grid, NAME##_plane_grid_columns() * uint64_t(scale_bytes), scale_at, NAME##_scale_pitch(), \
                count * scale_bytes, tile_rows == 1u ? rows : 1u); \
        } \
        streaming_barrier(); \
        const uint row = gl_LocalInvocationIndex % REPACK_TILE_ROWS; \
        const uint tiles = stored * uint(REPACK_GROUP(S)) / NAME##_tile_columns(); \
        if (row < rows) { \
            const uint64_t placed = destination + (n0 + uint64_t(row)) * REPACK_STRIDE_1(D) * REPACK_ROW_BYTES(D); \
            for (uint tile = gl_LocalInvocationIndex / REPACK_TILE_ROWS; tile < tiles; \
                 tile += gl_WorkGroupSize.x / REPACK_TILE_ROWS) { \
                const uint column = tile * NAME##_tile_columns(); \
                const uint scale = !NAME##_planar() ? 0u \
                    : scale_at + (tile_rows == 1u ? row * NAME##_scale_pitch() : 0u) \
                        + ((first + column / uint(REPACK_GROUP(S))) * uint(REPACK_GROUP(S)) / tile_columns \
                            - scale0) * scale_bytes; \
                NAME##_place_shared(window + row * pitch + column / uint(REPACK_GROUP(S)) * packet_bytes, scale, \
                    placed, first * uint(REPACK_GROUP(S)) + column); \
            } \
        } \
    }

#define STREAMING_DENSE(NAME, S, U, SRC, D, N, K) \
    /* The source's element bytes, and a span of a record's flattened elements */ \
    /* an item holds (`streaming_dense_span`): each item is staged through the */ \
    /* window and converted from it. */ \
    uint NAME##_element() { \
        return ELEMENT_BYTES(ELEMENT_OF(S)); \
    } \
    uint NAME##_span() { \
        return streaming_dense_span(NAME##_element(), gl_WorkGroupSize.x, uint(SEISMIC_CONST_WINDOW_BYTES)); \
    } \
    uint64_t NAME##_items() { \
        return uint64_t(streaming_dense_items(uint(N) * uint(K), NAME##_element(), NAME##_span())); \
    } \
    void NAME##_convert(uint64_t record, uint64_t destination, uint64_t item, uint window) { \
        /* Vulkan's running work sees no host write (its parks are submission */ \
        /* boundaries), so the span is read in place: no window. */ \
        streaming_barrier(); \
        const uint in_span = NAME##_span() / NAME##_element(); \
        const uint first = uint(item) * in_span; \
        const uint count = min(in_span, uint(N) * uint(K) - first); \
        /* A thread's row and column step with its element: two divides an item. */ \
        uint row = (first + gl_LocalInvocationIndex) / uint(K), column = (first + gl_LocalInvocationIndex) % uint(K); \
        const uint row_step = gl_WorkGroupSize.x / uint(K), column_step = gl_WorkGroupSize.x % uint(K); \
        for (uint e = gl_LocalInvocationIndex; e < count; e += gl_WorkGroupSize.x) { \
            const uint64_t n = uint64_t(row), k = uint64_t(column); \
            const uint64_t src_at = record + (n * REPACK_STRIDE_1(SRC) + k * REPACK_STRIDE_2(SRC)) * uint64_t(NAME##_element()); \
            const uint src_bits = ELEMENT_OF(S) == ELEMENT_F32 \
                ? streaming_coherent_u32_t(src_at).v \
                : uint(streaming_coherent_u16_t(src_at).v); \
            element_put(ELEMENT_OF(U), destination, n * REPACK_STRIDE_1(D) + k * REPACK_STRIDE_2(D), \
                element_load(ELEMENT_OF(S), src_bits)); \
            row += row_step; \
            column += column_step; \
            if (column >= uint(K)) { \
                column -= uint(K); \
                ++row; \
            } \
        } \
    }
