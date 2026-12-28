// Expert streaming's conversion of staged records on Vulkan (`routed_land`,
// `routed_round`): one item is a row tile of a packed record (16 rows across
// the row's columns) or a span of elements of a dense record.
//
// Vulkan's running work sees no host write (`SEISMIC_PARKS_IN_KERNELS` 0):
// every landing launch follows a park submission boundary whose command buffer
// opens with a `HOST_WRITE | MEMORY_WRITE -> COMPUTE_SHADER MEMORY_READ`
// pipeline barrier (`direct.rs`). Each packed row tile therefore converts
// directly from device/shared memory via `repack_weight`'s `NAME_place`
// (<seismic/repack.glsl>), with no 20 KiB LDS workgroup window, no inner
// `barrier()` calls, and no `_place_shared` Workgroup-memory aliases. This
// matches `repack_weight.comp` byte-for-byte, lifts workgroup occupancy on
// RDNA/NVIDIA, and eliminates the LDS window / inner-barrier / `InlineExhaustive`
// hazards observed on Windows consumer `amdvlk64.dll` (Issue #355).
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
// - `NAME_items()`, a record's items: a packed record's row tiles, a dense
//   record's spans of elements;
// - `NAME_convert(record, destination, item, window)`, item `item` of the
//   source record at `record` into the destination record at `destination`,
//   by the whole workgroup (neither packed nor dense touches shared memory or
//   issues inner barriers; the caller publishes once after all claims finish).
// The includer includes lib/streaming/control.glsl first.
#include <seismic/repack.glsl>
#include "../../../streaming/window.hpp"

#if REPACK_TILE_ROWS_INT != 16
#error "STREAMING_PACKED shifts by 4 for 16-row tiles"
#endif

#define STREAMING_PACKED(NAME, S, SRC, D, N, K) \
    /* The source's planar geometry (<seismic/repack.glsl>): its packets' */ \
    /* codes and, under a grid, its scales; a plain source has no scale. */ \
    REPACK_PLANAR_SOURCE(NAME##_plane, S, N, K) \
    uint64_t NAME##_items() { \
        return (uint64_t(N) + 15ul) >> 4ul; \
    } \
    void NAME##_convert(uint64_t record, uint64_t destination, uint64_t item, uint window) { \
        const uint64_t n0 = item * uint64_t(REPACK_TILE_ROWS); \
        const uint rows = uint(min(uint64_t(REPACK_TILE_ROWS), uint64_t(N) - n0)); \
        const uint row = gl_LocalInvocationIndex % REPACK_TILE_ROWS; \
        if (row < rows) { \
            const uint64_t n = n0 + uint64_t(row); \
            const uint64_t placed = destination + n * REPACK_STRIDE_1(D) * REPACK_ROW_BYTES(D); \
            const uint tile_columns = NAME##_tile_columns(); \
            const uint tiles = uint(REPACK_ROW_GROUPS(D)) * uint(REPACK_GROUP(S)) / tile_columns; \
            const uint64_t packet_bytes = NAME##_plane_code_bytes(); \
            for (uint tile = gl_LocalInvocationIndex / REPACK_TILE_ROWS; tile < tiles; \
                 tile += uint(SEISMIC_CONST_WINDOW_THREADS) / REPACK_TILE_ROWS) { \
                const uint column0 = tile * tile_columns; \
                const uint64_t index = uint64_t(column0 / uint(REPACK_GROUP(S))); \
                const uint64_t packet = REPACK_PLANAR(S) \
                    ? record + NAME##_plane_code_at(n, index) \
                    : record + (n * uint64_t(REPACK_STRIDE_1(SRC)) \
                        + index * uint64_t(REPACK_STRIDE_2(SRC))) * packet_bytes; \
                const uint64_t scale = REPACK_PLANAR(S) \
                    ? record + NAME##_plane_scale_at(n, index) \
                    : 0ul; \
                NAME##_place(packet, scale, placed, column0); \
            } \
        } \
    }

#define STREAMING_DENSE(NAME, S, U, SRC, D, N, K) \
    /* The source's element bytes, and a span of a record's flattened elements */ \
    /* an item holds (`streaming_dense_span`). */ \
    uint NAME##_element() { \
        return ELEMENT_BYTES(ELEMENT_OF(S)); \
    } \
    uint NAME##_span() { \
        return streaming_dense_span(NAME##_element(), uint(SEISMIC_CONST_WINDOW_THREADS), uint(SEISMIC_CONST_WINDOW_BYTES)); \
    } \
    uint64_t NAME##_items() { \
        return uint64_t(streaming_dense_items(uint(N) * uint(K), NAME##_element(), NAME##_span())); \
    } \
    void NAME##_convert(uint64_t record, uint64_t destination, uint64_t item, uint window) { \
        /* Vulkan's running work sees no host write (its parks are submission */ \
        /* boundaries), so the span is read in place: no window and no barrier. */ \
        const uint in_span = NAME##_span() / NAME##_element(); \
        const uint first = uint(item) * in_span; \
        const uint count = min(in_span, uint(N) * uint(K) - first); \
        /* A thread's row and column step with its element: two divides an item. */ \
        uint row = (first + gl_LocalInvocationIndex) / uint(K), column = (first + gl_LocalInvocationIndex) % uint(K); \
        const uint row_step = uint(SEISMIC_CONST_WINDOW_THREADS) / uint(K), column_step = uint(SEISMIC_CONST_WINDOW_THREADS) % uint(K); \
        for (uint e = gl_LocalInvocationIndex; e < count; e += uint(SEISMIC_CONST_WINDOW_THREADS)) { \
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
