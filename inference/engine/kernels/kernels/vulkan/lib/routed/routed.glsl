// Shared pieces of the routed (mixture-of-experts) Vulkan entries built on
// the projection family: the record an expert's weights are read from and
// the live-row count of a grouped block. The counterpart of
// `metal/lib/routed/routed.h` (the grouped-row prologue is
// `projection_grouped`). An expert-stacked weight is a record port, bound as
// its records' address table, and an expert's weights are rows 0.. of its
// record's base (`slab_experts_matrix`, the record a `slab_source` names).
#include <seismic/slab.glsl>
#include "../projection/projection.glsl"

// Rows of the weight tensor at `base` starting at row `first`.
projection_weights routed_weights(uint64_t base, packets_rows16 geometry, uint64_t first, uint k) {
    return projection_weights(packets_row(base, geometry, first), geometry, k, 0ul, 1ul, 0u);
}

// The weights of record `record` of the expert-stacked weight bound as the
// record table at `table`: its rows from its base.
projection_weights routed_record_weights(uint64_t table, uint64_t record, packets_rows16 geometry, uint k) {
    return routed_weights(slab_region(table, record), geometry, 0ul, k);
}

// The source choice (m, k), of expert `expert`, of a decode expert entry
// reads its weights from (`decode_source`, routed.seismic): the expert
// itself without sources (`rows` 0, a resident layer), else the step's
// snapshot (`sources`, SOURCE_RECORD of its [SOURCE_ROWS, M, K] at strides
// `stride0`..`stride2`): a bank record, a host tier record (the secondary
// table, read in place over the link), or none (a choice the CPU computes,
// or a failed one), of which the device computes nothing.
slab_source routed_decode_source(uint64_t sources, uint64_t rows, uint64_t stride0, uint64_t stride1,
    uint64_t stride2, uint64_t m, uint64_t k, int expert) {
    if (rows == 0ul)
        return slab_source(expert);
    return slab_source(
        element_i32_at(sources + (SEISMIC_CONST_SOURCE_RECORD * stride0 + m * stride1 + k * stride2) * 4ul));
}

// The weights of an expert's matrix where `source` (not none) names it.
projection_weights routed_expert_matrix(slab_experts experts, slab_source source, packets_rows16 geometry, uint k) {
    return routed_weights(slab_experts_matrix(experts, source), geometry, 0ul, k);
}

// Compact unique-expert worklist emitted once by a 1-workgroup `*_gather`
// launch for the gathered decode forms (`choice` and `summed`), enabling
// hardware indirect dispatch (`vkCmdDispatchIndirect`) over only the active
// unique `(expert, source)` groups.
// Layout: 16-byte header (`count` at +0), then `count` entries of
// `ROUTED_WORK_WORDS` 32-bit words each:
//   [0] expert, [1] source, [2] count, [3] pad,
//   [4 .. 4 + VERIFY_ROWS)              rows[r],
//   [4 + VERIFY_ROWS .. +2*VERIFY_ROWS) outputs[r].
#define ROUTED_WORK_WORDS (4u + 2u * uint(SEISMIC_CONST_VERIFY_ROWS))
#define ROUTED_WORK_BYTES (uint64_t(ROUTED_WORK_WORDS) * 4ul)

// Whether flat choice `choice`, reading `source`, runs in this pass: a
// two-pass entry defines ROUTED_CHOICE_ACTIVE(choice, source) before
// including this file; otherwise every choice runs.
#ifndef ROUTED_CHOICE_ACTIVE
#define ROUTED_CHOICE_ACTIVE(choice, source) true
#endif

// The source choice `choice` of `routes` reads (`routed_decode_source`).
slab_source routed_choice_source(uint64_t routes, uint64_t routes0, uint64_t routes1, uint64_t sources,
    uint64_t source_rows, uint64_t source0, uint64_t source1, uint64_t source2, uint slots, uint choice) {
    const uint64_t m = uint64_t(choice / slots), k = uint64_t(choice % slots);
    return routed_decode_source(sources, source_rows, source0, source1, source2, m, k,
        element_i32_at(routes + (m * routes0 + k * routes1) * 4ul));
}

// The expert choice `choice` of `routes` names.
int routed_choice_expert(uint64_t routes, uint64_t routes0, uint64_t routes1, uint slots, uint choice) {
    const uint64_t m = uint64_t(choice / slots), k = uint64_t(choice % slots);
    return element_i32_at(routes + (m * routes0 + k * routes1) * 4ul);
}

void routed_write_grid(uint64_t grid, uint x, uint y) {
    element_i32_put(grid, int(x));
    element_i32_put(grid + 4ul, int(y));
    element_i32_put(grid + 8ul, 1);
}

// Row/output encoding modes for `routed_build_worklist`:
//   0 (choice): rows[r] = m, outputs[r] = m * out0 + k * out1
//   1 (summed contiguous): rows[r] = m * slots + k, outputs[r] = (m << 16) | k
//   2 (summed strided):    rows[r] = m * out0 + k * out1, outputs[r] = (m << 16) | k
void routed_store_work_item(uint64_t entry_at, uint idx, uint m, uint k, uint slots, uint64_t out0, uint64_t out1,
    uint mode) {
    int row_val;
    int out_val;
    if (mode == 0u) {
        row_val = int(m);
        out_val = int(uint64_t(m) * out0 + uint64_t(k) * out1);
    } else {
        row_val = mode == 1u ? int(m * slots + k) : int(uint64_t(m) * out0 + uint64_t(k) * out1);
        out_val = int((m << 16u) | k);
    }
    element_i32_put(entry_at + uint64_t(4u + idx) * 4ul, row_val);
    element_i32_put(entry_at + uint64_t(4u + uint(SEISMIC_CONST_VERIFY_ROWS) + idx) * 4ul, out_val);
}

// Builds the compact unique-expert worklist at `WORKLIST` and writes the
// indirect dispatch grid `(X_GROUPS, unique_count + EXTRA_Y, 1)` to
// `GATHER_GRID`. Requires 64-invocation workgroup with 4096 bytes of shared
// memory (`seismic_shared_i32[0..1023]`). Expanded via macro directly inside
// entry functions so all `barrier()`s stay in the entry function body on
// drivers with `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issue #716).
#define ROUTED_BUILD_WORKLIST(ROUTES, ROUTES0, ROUTES1, SOURCES, SOURCE_ROWS, SOURCE0, SOURCE1, SOURCE2, ROWS, SLOTS,  \
    OUT0, OUT1, MODE, X_GROUPS, EXTRA_Y, WORKLIST, GATHER_GRID)                                                        \
    do {                                                                                                               \
        const uint64_t _rbw_routes = (ROUTES);                                                                         \
        const uint64_t _rbw_routes0 = (ROUTES0);                                                                       \
        const uint64_t _rbw_routes1 = (ROUTES1);                                                                       \
        const uint64_t _rbw_sources = (SOURCES);                                                                       \
        const uint64_t _rbw_source_rows = (SOURCE_ROWS);                                                               \
        const uint64_t _rbw_source0 = (SOURCE0);                                                                       \
        const uint64_t _rbw_source1 = (SOURCE1);                                                                       \
        const uint64_t _rbw_source2 = (SOURCE2);                                                                       \
        const uint _rbw_rows = (ROWS);                                                                                 \
        const uint _rbw_slots = (SLOTS);                                                                               \
        const uint64_t _rbw_out0 = (OUT0);                                                                             \
        const uint64_t _rbw_out1 = (OUT1);                                                                             \
        const uint _rbw_mode = (MODE);                                                                                 \
        const uint _rbw_x_groups = (X_GROUPS);                                                                         \
        const uint _rbw_extra_y = (EXTRA_Y);                                                                           \
        const uint64_t _rbw_worklist = (WORKLIST);                                                                     \
        const uint64_t _rbw_gather_grid = (GATHER_GRID);                                                               \
        const uint _rbw_total = _rbw_rows * _rbw_slots;                                                                \
        const uint _rbw_tid = SEISMIC_THREAD;                                                                          \
        if (_rbw_total <= 256u) {                                                                                      \
            for (uint _rbw_c = _rbw_tid; _rbw_c < _rbw_total; _rbw_c += gl_WorkGroupSize.x) {                          \
                const int _rbw_ex = routed_choice_expert(_rbw_routes, _rbw_routes0, _rbw_routes1, _rbw_slots, _rbw_c); \
                const slab_source _rbw_src = routed_choice_source(_rbw_routes, _rbw_routes0, _rbw_routes1,             \
                    _rbw_sources, _rbw_source_rows, _rbw_source0, _rbw_source1, _rbw_source2, _rbw_slots, _rbw_c);     \
                seismic_shared_i32[_rbw_c] = _rbw_ex;                                                                  \
                seismic_shared_i32[256u + _rbw_c] = _rbw_src.code;                                                     \
                seismic_shared_i32[768u + _rbw_c] = ROUTED_CHOICE_ACTIVE(_rbw_c, _rbw_src) ? 1 : 0;                    \
            }                                                                                                          \
            barrier();                                                                                                 \
            for (uint _rbw_c = _rbw_tid; _rbw_c < _rbw_total; _rbw_c += gl_WorkGroupSize.x) {                          \
                bool _rbw_first = seismic_shared_i32[768u + _rbw_c] != 0;                                              \
                const int _rbw_ex = seismic_shared_i32[_rbw_c];                                                        \
                const int _rbw_rec = seismic_shared_i32[256u + _rbw_c];                                                \
                if (_rbw_first && _rbw_rec != -1) {                                                                    \
                    for (uint _rbw_j = 0u; _rbw_j < _rbw_c; ++_rbw_j) {                                                \
                        if (seismic_shared_i32[768u + _rbw_j] != 0 && seismic_shared_i32[256u + _rbw_j] == _rbw_rec    \
                            && seismic_shared_i32[_rbw_j] == _rbw_ex) {                                                \
                            _rbw_first = false;                                                                        \
                            break;                                                                                     \
                        }                                                                                              \
                    }                                                                                                  \
                }                                                                                                      \
                seismic_shared_i32[512u + _rbw_c] = _rbw_first ? 1 : 0;                                                \
            }                                                                                                          \
            barrier();                                                                                                 \
            if (_rbw_total <= 64u) {                                                                                   \
                const uint _rbw_flag = (_rbw_tid < _rbw_total) ? uint(seismic_shared_i32[512u + _rbw_tid]) : 0u;       \
                uint _rbw_incl = _rbw_flag;                                                                            \
                [[unroll]] for (uint _rbw_off = 1u; _rbw_off < 32u; _rbw_off <<= 1u) {                                 \
                    const uint _rbw_prev = subgroupShuffleUp(_rbw_incl, _rbw_off);                                     \
                    if (SEISMIC_LANE >= _rbw_off)                                                                      \
                        _rbw_incl += _rbw_prev;                                                                        \
                }                                                                                                      \
                if (SEISMIC_SUBGROUP == 0u && SEISMIC_LANE == 31u)                                                     \
                    seismic_shared_i32[1020] = int(_rbw_incl);                                                         \
                barrier();                                                                                             \
                const uint _rbw_sg0 = uint(seismic_shared_i32[1020]);                                                  \
                if (SEISMIC_SUBGROUP == 1u)                                                                            \
                    _rbw_incl += _rbw_sg0;                                                                             \
                if (_rbw_tid < _rbw_total)                                                                             \
                    seismic_shared_i32[512u + _rbw_tid] = _rbw_flag != 0u ? int(_rbw_incl - 1u) : -1;                  \
                if (SEISMIC_SUBGROUP == 1u && SEISMIC_LANE == 31u) {                                                   \
                    element_i32_put(_rbw_worklist, int(_rbw_incl));                                                    \
                    routed_write_grid(_rbw_gather_grid, _rbw_x_groups, _rbw_incl + _rbw_extra_y);                      \
                }                                                                                                      \
            } else if (_rbw_tid == 0u) {                                                                               \
                uint _rbw_unique = 0u;                                                                                 \
                for (uint _rbw_c = 0u; _rbw_c < _rbw_total; ++_rbw_c) {                                                \
                    const int _rbw_flag = seismic_shared_i32[512u + _rbw_c];                                           \
                    seismic_shared_i32[512u + _rbw_c] = _rbw_flag != 0 ? int(_rbw_unique) : -1;                        \
                    if (_rbw_flag != 0)                                                                                \
                        ++_rbw_unique;                                                                                 \
                }                                                                                                      \
                element_i32_put(_rbw_worklist, int(_rbw_unique));                                                      \
                routed_write_grid(_rbw_gather_grid, _rbw_x_groups, _rbw_unique + _rbw_extra_y);                        \
            }                                                                                                          \
            barrier();                                                                                                 \
            for (uint _rbw_c = _rbw_tid; _rbw_c < _rbw_total; _rbw_c += gl_WorkGroupSize.x) {                          \
                const int _rbw_slot = seismic_shared_i32[512u + _rbw_c];                                               \
                if (_rbw_slot < 0)                                                                                     \
                    continue;                                                                                          \
                const int _rbw_ex = seismic_shared_i32[_rbw_c];                                                        \
                const int _rbw_rec = seismic_shared_i32[256u + _rbw_c];                                                \
                const uint64_t _rbw_at = _rbw_worklist + 16ul + uint64_t(_rbw_slot) * ROUTED_WORK_BYTES;               \
                element_i32_put(_rbw_at, _rbw_ex);                                                                     \
                element_i32_put(_rbw_at + 4ul, _rbw_rec);                                                              \
                element_i32_put(_rbw_at + 12ul, 0);                                                                    \
                uint _rbw_count = 0u;                                                                                  \
                if (_rbw_rec == -1) {                                                                                  \
                    routed_store_work_item(_rbw_at, 0u, _rbw_c / _rbw_slots, _rbw_c % _rbw_slots, _rbw_slots,          \
                        _rbw_out0, _rbw_out1, _rbw_mode);                                                              \
                    _rbw_count = 1u;                                                                                   \
                } else {                                                                                               \
                    for (uint _rbw_j = _rbw_c; _rbw_j < _rbw_total && _rbw_count < uint(SEISMIC_CONST_VERIFY_ROWS);    \
                         ++_rbw_j) {                                                                                   \
                        if (_rbw_j == _rbw_c || (seismic_shared_i32[768u + _rbw_j] != 0                                \
                                && seismic_shared_i32[256u + _rbw_j] == _rbw_rec                                       \
                                && seismic_shared_i32[_rbw_j] == _rbw_ex)) {                                           \
                            routed_store_work_item(_rbw_at, _rbw_count, _rbw_j / _rbw_slots, _rbw_j % _rbw_slots,      \
                                _rbw_slots, _rbw_out0, _rbw_out1, _rbw_mode);                                          \
                            ++_rbw_count;                                                                              \
                        }                                                                                              \
                    }                                                                                                  \
                }                                                                                                      \
                element_i32_put(_rbw_at + 8ul, int(_rbw_count));                                                       \
            }                                                                                                          \
        } else if (_rbw_tid == 0u) {                                                                                   \
            uint _rbw_unique = 0u;                                                                                     \
            for (uint _rbw_c = 0u; _rbw_c < _rbw_total; ++_rbw_c) {                                                    \
                const slab_source _rbw_src = routed_choice_source(_rbw_routes, _rbw_routes0, _rbw_routes1,             \
                    _rbw_sources, _rbw_source_rows, _rbw_source0, _rbw_source1, _rbw_source2, _rbw_slots, _rbw_c);     \
                const int _rbw_rec = _rbw_src.code;                                                                    \
                const int _rbw_ex = routed_choice_expert(_rbw_routes, _rbw_routes0, _rbw_routes1, _rbw_slots, _rbw_c); \
                bool _rbw_first = ROUTED_CHOICE_ACTIVE(_rbw_c, _rbw_src);                                              \
                for (uint _rbw_j = 0u; _rbw_first && _rbw_j < _rbw_c && _rbw_rec != -1; ++_rbw_j) {                    \
                    const slab_source _rbw_other = routed_choice_source(_rbw_routes, _rbw_routes0, _rbw_routes1,       \
                        _rbw_sources, _rbw_source_rows, _rbw_source0, _rbw_source1, _rbw_source2, _rbw_slots, _rbw_j); \
                    if (_rbw_other.code == _rbw_rec                                                                    \
                        && routed_choice_expert(_rbw_routes, _rbw_routes0, _rbw_routes1, _rbw_slots, _rbw_j) == _rbw_ex \
                        && ROUTED_CHOICE_ACTIVE(_rbw_j, _rbw_other))                                                   \
                        _rbw_first = false;                                                                            \
                }                                                                                                      \
                if (!_rbw_first)                                                                                       \
                    continue;                                                                                          \
                const uint64_t _rbw_at = _rbw_worklist + 16ul + uint64_t(_rbw_unique) * ROUTED_WORK_BYTES;             \
                element_i32_put(_rbw_at, _rbw_ex);                                                                     \
                element_i32_put(_rbw_at + 4ul, _rbw_rec);                                                              \
                element_i32_put(_rbw_at + 12ul, 0);                                                                    \
                uint _rbw_count = 0u;                                                                                  \
                if (_rbw_rec == -1) {                                                                                  \
                    routed_store_work_item(_rbw_at, 0u, _rbw_c / _rbw_slots, _rbw_c % _rbw_slots, _rbw_slots,          \
                        _rbw_out0, _rbw_out1, _rbw_mode);                                                              \
                    _rbw_count = 1u;                                                                                   \
                } else {                                                                                               \
                    for (uint _rbw_j = _rbw_c; _rbw_j < _rbw_total && _rbw_count < uint(SEISMIC_CONST_VERIFY_ROWS);    \
                         ++_rbw_j) {                                                                                   \
                        bool _rbw_joins = _rbw_j == _rbw_c;                                                            \
                        if (!_rbw_joins) {                                                                             \
                            const slab_source _rbw_other = routed_choice_source(_rbw_routes, _rbw_routes0,             \
                                _rbw_routes1, _rbw_sources, _rbw_source_rows, _rbw_source0, _rbw_source1,              \
                                _rbw_source2, _rbw_slots, _rbw_j);                                                     \
                            _rbw_joins = _rbw_other.code == _rbw_rec                                                   \
                                && routed_choice_expert(_rbw_routes, _rbw_routes0, _rbw_routes1, _rbw_slots, _rbw_j)   \
                                    == _rbw_ex                                                                         \
                                && ROUTED_CHOICE_ACTIVE(_rbw_j, _rbw_other);                                           \
                        }                                                                                              \
                        if (_rbw_joins) {                                                                              \
                            routed_store_work_item(_rbw_at, _rbw_count, _rbw_j / _rbw_slots, _rbw_j % _rbw_slots,      \
                                _rbw_slots, _rbw_out0, _rbw_out1, _rbw_mode);                                          \
                            ++_rbw_count;                                                                              \
                        }                                                                                              \
                    }                                                                                                  \
                }                                                                                                      \
                element_i32_put(_rbw_at + 8ul, int(_rbw_count));                                                       \
                ++_rbw_unique;                                                                                         \
            }                                                                                                          \
            element_i32_put(_rbw_worklist, int(_rbw_unique));                                                          \
            routed_write_grid(_rbw_gather_grid, _rbw_x_groups, _rbw_unique + _rbw_extra_y);                            \
        }                                                                                                              \
    } while (false)

#define ROUTED_BUILD_WORKLIST_UNMAPPED(ROUTES, ROUTES0, ROUTES1, ROWS, SLOTS, OUT0, OUT1, MODE, X_GROUPS, EXTRA_Y,     \
    WORKLIST, GATHER_GRID)                                                                                             \
    ROUTED_BUILD_WORKLIST((ROUTES), (ROUTES0), (ROUTES1), 0ul, 0ul, 0ul, 0ul, 0ul, (ROWS), (SLOTS), (OUT0), (OUT1),    \
        (MODE), (X_GROUPS), (EXTRA_Y), (WORKLIST), (GATHER_GRID))

uint routed_worklist_count(uint64_t worklist) {
    return uint(element_i32_at(worklist));
}

struct routed_work_entry {
    int expert;
    slab_source source;
    uint count;
    uint64_t rows;
    uint64_t outputs;
};

routed_work_entry routed_worklist_entry(uint64_t worklist, uint u) {
    const uint64_t at = worklist + 16ul + uint64_t(u) * ROUTED_WORK_BYTES;
    return routed_work_entry(
        element_i32_at(at),
        slab_source(element_i32_at(at + 4ul)),
        uint(element_i32_at(at + 8ul)),
        at + 16ul,
        at + (4ul + uint64_t(SEISMIC_CONST_VERIFY_ROWS)) * 4ul);
}

// Zeroes features [first, first + count) of `features` of each of the epilogue's
// `rows` GEMV rows (`out_`'s outputs, `projection_out_row`), by the
// workgroup's invocations: a decode expansion's product rows of a choice
// with no record (`decode_source`: its product is zero).
void routed_zero_features(projection_epilogue out_, uint rows, uint first, uint count, uint features) {
    for (uint i = gl_LocalInvocationIndex; i < rows * count; i += gl_WorkGroupSize.x) {
        const uint n = first + i % count;
        if (n < features)
            out_put(out_.y, projection_out_row(out_, i / count) + uint64_t(n) * out_.y1, 0.0);
    }
}

#ifdef STREAMING_FN
// Whether consecutive full blocks of the same expert are coalesced into spans
// in `spans`: true iff `can_coalesce` holds and at least two blocks fit in one
// `tm` tile (`tm / tile_rows > 1`). Shared by writer (`routed_expert_grids`)
// and reader (`routed_expert_span`) so they can never disagree (e.g. T=96,
// TM=128).
bool routed_expert_coalesced(uint tile_rows, uint tm, bool can_coalesce) {
    return can_coalesce && tm / tile_rows > 1u;
}

// Whether `routed_expert_grids` populates `spans` and `routed_expert_span`
// reads from it: true whenever blocks are coalesced OR a streaming map filters
// out skipped (`slot == -1`) experts (`mapped_dim != 0`).
bool routed_expert_uses_spans(uint tile_rows, uint tm, bool can_coalesce, uint64_t mapped_dim) {
    return routed_expert_coalesced(tile_rows, tm, can_coalesce) || mapped_dim != 0ul;
}

// The grids of an expert pass over `ROWS` grouped rows and `USED` blocks of
// `TILE_ROWS` rows (`routed_experts`, `routed_experts_up`). Expanded via macro
// directly inside entry functions so its `barrier()` stays in the entry body
// on drivers with `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issue #716).
#define ROUTED_EXPERT_GRIDS(ROWS, USED, TILE_ROWS, TM, EXPAND_COLUMNS, DOWN_COLUMNS, CAN_COALESCE, MAPPED_DIM, MAP,    \
    MAP_STRIDE_0, MAP_STRIDE_1, STEP_PTR, STEP_STRIDE_0, BLOCKS, BLOCKS_STRIDE_0, ORDER, ORDER_STRIDE_0,               \
    ORDER_STRIDE_1, SPANS, STAGE, EXPAND, QUANTIZE, DOWN)                                                              \
    do {                                                                                                               \
        const uint _reg_rows = (ROWS);                                                                                 \
        const uint _reg_used = (USED);                                                                                 \
        const uint _reg_tile_rows = (TILE_ROWS);                                                                       \
        const uint _reg_tm = (TM);                                                                                     \
        const uint _reg_expand_cols = (EXPAND_COLUMNS);                                                                \
        const uint _reg_down_cols = (DOWN_COLUMNS);                                                                    \
        const bool _reg_can_coalesce = (CAN_COALESCE);                                                                 \
        const uint64_t _reg_mapped_dim = (MAPPED_DIM);                                                                 \
        const uint64_t _reg_map = (MAP);                                                                               \
        const uint64_t _reg_map_s0 = (MAP_STRIDE_0);                                                                   \
        const uint64_t _reg_map_s1 = (MAP_STRIDE_1);                                                                   \
        const uint64_t _reg_step_ptr = (STEP_PTR);                                                                     \
        const uint64_t _reg_step_s0 = (STEP_STRIDE_0);                                                                 \
        const uint64_t _reg_blocks = (BLOCKS);                                                                         \
        const uint64_t _reg_blocks_s0 = (BLOCKS_STRIDE_0);                                                             \
        const uint64_t _reg_order = (ORDER);                                                                           \
        const uint64_t _reg_order_s0 = (ORDER_STRIDE_0);                                                               \
        const uint64_t _reg_order_s1 = (ORDER_STRIDE_1);                                                               \
        const uint64_t _reg_spans = (SPANS);                                                                           \
        const uint _reg_subtiles = (_reg_tile_rows + _reg_tm - 1u) / _reg_tm;                                          \
        const bool _reg_coalesced = routed_expert_coalesced(_reg_tile_rows, _reg_tm, _reg_can_coalesce);               \
        const bool _reg_uses_spans = routed_expert_uses_spans(_reg_tile_rows, _reg_tm, _reg_can_coalesce,              \
            _reg_mapped_dim);                                                                                          \
        const uint64_t _reg_step_val = (_reg_uses_spans && _reg_mapped_dim != 0ul)                                     \
            ? streaming_step(_reg_step_ptr, _reg_step_s0) : 0ul;                                                       \
        const bool _reg_cached_map = _reg_uses_spans && _reg_mapped_dim != 0ul && _reg_mapped_dim <= 1024ul;           \
        if (_reg_cached_map) {                                                                                         \
            for (uint _reg_ex = gl_LocalInvocationIndex; _reg_ex < uint(_reg_mapped_dim);                              \
                 _reg_ex += gl_WorkGroupSize.x) {                                                                      \
                seismic_shared_i32[_reg_ex] = streaming_held_input(                                                    \
                    _reg_map + uint64_t(_reg_ex) * _reg_map_s0 * 4ul, _reg_map_s1, _reg_step_val);                     \
            }                                                                                                          \
            barrier();                                                                                                 \
        }                                                                                                              \
        if (gl_LocalInvocationIndex == 0u) {                                                                           \
            const uint _reg_max_span = _reg_coalesced ? _reg_tm / _reg_tile_rows : 1u;                                 \
            uint _reg_span_count = 0u;                                                                                 \
            if (_reg_uses_spans) {                                                                                     \
                uint _reg_b = 0u;                                                                                      \
                while (_reg_b < _reg_used) {                                                                           \
                    const int _reg_ex = element_i32_at(_reg_blocks + uint64_t(_reg_b) * _reg_blocks_s0 * 4ul);         \
                    if (_reg_mapped_dim != 0ul) {                                                                      \
                        const int _reg_slot = _reg_cached_map                                                          \
                            ? seismic_shared_i32[_reg_ex]                                                              \
                            : streaming_held_input(_reg_map + uint64_t(_reg_ex) * _reg_map_s0 * 4ul,                   \
                                _reg_map_s1, _reg_step_val);                                                           \
                        if (_reg_slot == -1) {                                                                         \
                            ++_reg_b;                                                                                  \
                            while (_reg_b < _reg_used                                                                  \
                                && element_i32_at(_reg_blocks + uint64_t(_reg_b) * _reg_blocks_s0 * 4ul) == _reg_ex)   \
                                ++_reg_b;                                                                              \
                            continue;                                                                                  \
                        }                                                                                              \
                    }                                                                                                  \
                    uint _reg_count = 1u;                                                                              \
                    while (_reg_count < _reg_max_span && _reg_b + _reg_count < _reg_used) {                            \
                        const uint64_t _reg_prev_last = _reg_order                                                     \
                            + (uint64_t(_reg_b + _reg_count - 1u) * _reg_order_s0                                      \
                                + uint64_t(_reg_tile_rows - 1u) * _reg_order_s1) * 4ul;                                \
                        if (element_i32_at(_reg_prev_last) < 0)                                                        \
                            break;                                                                                     \
                        if (element_i32_at(_reg_blocks + uint64_t(_reg_b + _reg_count) * _reg_blocks_s0 * 4ul)         \
                            != _reg_ex)                                                                                \
                            break;                                                                                     \
                        ++_reg_count;                                                                                  \
                    }                                                                                                  \
                    element_i32_put(_reg_spans + uint64_t(_reg_span_count) * 8ul, int(_reg_b));                        \
                    element_i32_put(_reg_spans + uint64_t(_reg_span_count) * 8ul + 4ul, int(_reg_count));              \
                    ++_reg_span_count;                                                                                 \
                    _reg_b += _reg_count;                                                                              \
                }                                                                                                      \
            } else {                                                                                                   \
                _reg_span_count = _reg_used;                                                                           \
            }                                                                                                          \
            routed_write_grid((STAGE), _reg_rows, 1u);                                                                 \
            routed_write_grid((EXPAND), _reg_expand_cols, _reg_span_count * _reg_subtiles);                            \
            routed_write_grid((QUANTIZE), _reg_tile_rows, _reg_used);                                                  \
            routed_write_grid((DOWN), _reg_down_cols, _reg_span_count * _reg_subtiles);                                \
        }                                                                                                              \
    } while (false)

// Decode a workgroup's Y index into its starting block, row subtile, and
// coalesced block count (matching `routed_expert_grids`).
void routed_expert_span(uint wg_y, uint tile_rows, uint tm, bool can_coalesce, uint64_t mapped_dim, uint64_t spans,
    out uint64_t block, out uint subtile, out uint span_blocks) {
    const uint subtiles = (tile_rows + tm - 1u) / tm;
    if (routed_expert_uses_spans(tile_rows, tm, can_coalesce, mapped_dim)) {
        uint64_t span_idx, sub;
        seismic_split(wg_y, subtiles, span_idx, sub);
        const uint64_t at = spans + span_idx * 8ul;
        block = uint64_t(element_i32_at(at));
        span_blocks = uint(element_i32_at(at + 4ul));
        subtile = uint(sub);
    } else {
        uint64_t sub;
        seismic_split(wg_y, subtiles, block, sub);
        subtile = uint(sub);
        span_blocks = 1u;
    }
}
#endif

// The live rows of a grouped block: its `order` entries are one expert's rows
// followed by -1 padding, so the count is the index of the first -1. The
// expert GEMMs skip the products of padding rows (`live_rows`).
uint routed_block_rows(uint64_t order, uint64_t stride, uint rows) {
    uint low = 0u, high = rows;
    while (low < high) {
        const uint middle = (low + high) / 2u;
        if (element_i32_at(order + uint64_t(middle) * stride * 4ul) >= 0)
            low = middle + 1u;
        else
            high = middle;
    }
    return low;
}
