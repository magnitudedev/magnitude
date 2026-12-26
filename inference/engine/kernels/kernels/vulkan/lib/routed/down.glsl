// The decode down projections of the general routed feed-forward
// (`routed_down`, `routed_down_project`): the counterpart of
// `metal/lib/routed/down.h`. Workgroup (x, m) owns output channels of tile x
// for row m; `routed_down_choice` runs the K1 GEMV sums of choice k's down
// projection (its source's record, `routed_expert_matrix`: a bank record,
// or a host tier record read in place; none for a choice with no record,
// `routed_decode_source`). Every lane of a lane group (a whole
// subgroup) receives each channel's total; where the includer publishes them
// (`routed_down_project`), `routed_down_publish` writes every choice's
// projection in A through ROUTED_PROJECTED_PUT(m, k, n, value).
#define KERNEL_W0 SEISMIC_EXPERT_DOWN
#include "../core/activation.glsl"
#include "routed.glsl"

// The includer defines ROUTED_SOURCE_ROWS, the sources' rows: the entry's
// XS, or a streamed entry's fixed SOURCE_ROWS.

#if ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_BF16 && ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_F16
#error "routed_down requires a bf16 or f16 activation"
#endif
#define ROUTED_ACT ACTIVATION_A
// The down weight's operand row (the product row, or NVFP4 operands), which
// each choice's GEMV forms while staging it.
#define DOWN_OPERANDS PACKETS_OPERAND_RECIPE(SEISMIC_EXPERT_DOWN)

#define DOWN_R SEISMIC_TUNE_ROWS
// Lanes a weight row: a down row is short (20 packets at Flash Next's 640
// columns), so fewer than a subgroup keep every lane loading.
#define DOWN_LANES SEISMIC_TUNE_LANES

float routed_down_scale_at(uint64_t expert, uint n) {
#if SEISMIC_STATIC_DS != 0
    if (SEISMIC_DIM_DR > 1ul) {
        return element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE)
            + (expert * SEISMIC_DOWN_SCALE_STRIDE_0 + uint64_t(n) * SEISMIC_DOWN_SCALE_STRIDE_1) * 4ul);
    }
    return element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_DOWN_SCALE) + expert * SEISMIC_DOWN_SCALE_STRIDE_0 * 4ul);
#else
    return 1.0;
#endif
}

void routed_down_scale_acc0(inout projection_gemv_acc acc, uint64_t expert, uint first, uint hidden) {
#if SEISMIC_STATIC_DS != 0
    if (0u < DOWN_R && first + 0u < hidden) acc.lo0.x *= routed_down_scale_at(expert, first + 0u);
    if (1u < DOWN_R && first + 1u < hidden) acc.lo1.x *= routed_down_scale_at(expert, first + 1u);
    if (2u < DOWN_R && first + 2u < hidden) acc.lo2.x *= routed_down_scale_at(expert, first + 2u);
    if (3u < DOWN_R && first + 3u < hidden) acc.lo3.x *= routed_down_scale_at(expert, first + 3u);
#endif
}

// Choice (m, k)'s projection sums of workgroup tile `tile` into `TOTALS_ACC`
// (`projection_gemv_acc`): zero where the device computes nothing of it.
// Expanded via macro so `barrier()` and subgroup ops stay in the entry
// function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issue #716).
#define routed_down_choice(M_ARG, K_ARG, TILE_ARG, TOTALS_ACC) \
    do { \
        const uint64_t _rdc_m = (M_ARG), _rdc_k = (K_ARG); \
        const uint _rdc_tile = (TILE_ARG); \
        const uint _rdc_hidden = uint(SEISMIC_DIM_H); \
        const uint _rdc_bytes = ELEMENT_BYTES(ROUTED_ACT); \
        projection_gemv_acc _rdc_unused; \
        const int _rdc_expert = element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES) \
            + (_rdc_m * SEISMIC_ROUTES_STRIDE_0 + _rdc_k * SEISMIC_ROUTES_STRIDE_1) * 4ul); \
        const slab_source _rdc_src = routed_decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS, \
            SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, _rdc_m, _rdc_k, \
            _rdc_expert); \
        if (slab_source_none(_rdc_src)) { \
            TOTALS_ACC = projection_gemv_acc_zero(); \
        } else { \
            const projection_prologue _rdc_x = projection_operands(projection_plain(ROUTED_ACT, \
                    SEISMIC_PTR(SEISMIC_BUFFER_PRODUCT) \
                    + (_rdc_m * SEISMIC_PRODUCT_STRIDE_0 + _rdc_k * SEISMIC_PRODUCT_STRIDE_1) * uint64_t(_rdc_bytes), \
                0ul, SEISMIC_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F), 0ul), DOWN_OPERANDS); \
            const projection_weights _rdc_down = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN), \
                SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)), _rdc_src, PACKETS_W0_STACKED_ROWS, uint(SEISMIC_DIM_F)); \
            projection_gemv_sums(PACKETS_W0, PACKETS_W0, false, DOWN_R, DOWN_LANES, 1u, false, false, PROJECTION_NORM_NONE, \
                _rdc_x, _rdc_down, _rdc_down, 1u, _rdc_hidden, uint(SEISMIC_DIM_F), _rdc_tile, TOTALS_ACC, _rdc_unused); \
            routed_down_scale_acc0(TOTALS_ACC, uint64_t(_rdc_expert), \
                projection_gemv_first_row(DOWN_R, DOWN_LANES, _rdc_tile), _rdc_hidden); \
        } \
    } while (false)

#ifndef ROUTED_DOWN_MODE
#define ROUTED_DOWN_MODE 0
#endif

#ifdef ROUTED_PROJECTED_PUT
#define ROUTED_DOWN_PUB_R(R_LIT, FIRST_VAR, HIDDEN_VAR, M_VAR, K_VAR, TOT) \
    if ((R_LIT) < DOWN_R) { \
        const uint _rdpr_n = (FIRST_VAR) + (R_LIT); \
        if (_rdpr_n < (HIDDEN_VAR) && SEISMIC_LANE % DOWN_LANES == (R_LIT)) { \
            float _rdpr_v; \
            PROJECTION_GEMV_ACC_GET((TOT), (R_LIT), 0u, _rdpr_v); \
            ROUTED_PROJECTED_PUT((M_VAR), (K_VAR), uint64_t(_rdpr_n), _rdpr_v); \
        } \
    }

// Workgroup (x, m)'s projections of every choice, each channel's by one lane.
#define routed_down_publish() \
    do { \
        const uint _rdp_tile = gl_WorkGroupID.x; \
        const uint64_t _rdp_m = gl_WorkGroupID.y; \
        const uint _rdp_hidden = uint(SEISMIC_DIM_H); \
        const uint _rdp_first = projection_gemv_first_row(DOWN_R, DOWN_LANES, _rdp_tile); \
        projection_gemv_acc _rdp_totals; \
        for (uint64_t _rdp_k = 0ul; _rdp_k < SEISMIC_DIM_K; ++_rdp_k) { \
            const slab_source _rdp_src = routed_decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS, \
                SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, _rdp_m, _rdp_k, \
                element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES) \
                    + (_rdp_m * SEISMIC_ROUTES_STRIDE_0 + _rdp_k * SEISMIC_ROUTES_STRIDE_1) * 4ul)); \
            if (!ROUTED_CHOICE_ACTIVE(uint(_rdp_m * SEISMIC_DIM_K + _rdp_k), _rdp_src)) \
                continue; \
            if (ROUTED_DOWN_MODE == 1 && _rdp_src.code < 0) { \
                _rdp_totals = projection_gemv_acc_zero(); \
            } else { \
                routed_down_choice(_rdp_m, _rdp_k, _rdp_tile, _rdp_totals); \
            } \
            ROUTED_DOWN_PUB_R(0u, _rdp_first, _rdp_hidden, _rdp_m, _rdp_k, _rdp_totals) \
            ROUTED_DOWN_PUB_R(1u, _rdp_first, _rdp_hidden, _rdp_m, _rdp_k, _rdp_totals) \
            ROUTED_DOWN_PUB_R(2u, _rdp_first, _rdp_hidden, _rdp_m, _rdp_k, _rdp_totals) \
            ROUTED_DOWN_PUB_R(3u, _rdp_first, _rdp_hidden, _rdp_m, _rdp_k, _rdp_totals) \
        } \
    } while (false)

#define ROUTED_DOWN_GATHER_WORKLIST()                                                                                  \
    do {                                                                                                               \
        const uint _dgw_per_group = SEISMIC_TUNE_SIMDGROUPS * DOWN_R * (32u / DOWN_LANES);                             \
        const uint _dgw_x_groups = (uint(SEISMIC_DIM_H) + _dgw_per_group - 1u) / _dgw_per_group;                       \
        const uint _dgw_mode =                                                                                         \
            (SEISMIC_PRODUCT_STRIDE_0 == SEISMIC_DIM_K * SEISMIC_PRODUCT_STRIDE_1) ? 1u : 2u;                          \
        ROUTED_BUILD_WORKLIST(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES), SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1,    \
            SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS,                                                   \
            SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2,                              \
            uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K),                                                                  \
            SEISMIC_PRODUCT_STRIDE_0, SEISMIC_PRODUCT_STRIDE_1, _dgw_mode, _dgw_x_groups, 0u,                          \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GATHER_GRID));            \
    } while (false)

// Statically indexed publication of one gathered slice row `I` (0..MAXM-1)
// across all `r < DOWN_R` (<= PROJECTION_GEMV_MAX_R = 4) using compile-time
// constant subscripts into `totals[]`, avoiding dynamic `OpAccessChain` into
// `Function`-class arrays on Windows `AMD_PROPRIETARY` LLPC (#500, #716).
#define ROUTED_DOWN_PUT_R(R, I, M_VAL, K_VAL)                                                                          \
    do {                                                                                                               \
        if ((R) < DOWN_R) {                                                                                            \
            const uint _dpr_n = first + (R);                                                                           \
            if (_dpr_n < hidden && SEISMIC_LANE % DOWN_LANES == (R)) {                                                 \
                float _dpr_v;                                                                                          \
                PROJECTION_GEMV_ACC_GET(totals, (R), (I), _dpr_v);                                                     \
                _dpr_v *= routed_down_scale_at(uint64_t(entry.expert), _dpr_n);                                        \
                ROUTED_PROJECTED_PUT((M_VAL), (K_VAL), uint64_t(_dpr_n), _dpr_v);                                      \
            }                                                                                                          \
        }                                                                                                              \
    } while (false)

#define ROUTED_DOWN_EMIT_ROW(I)                                                                                        \
    do {                                                                                                               \
        if ((I) < slice_m) {                                                                                           \
            const uint _der_p = uint(element_i32_at(entry.outputs + uint64_t(row_base + (I)) * 4ul));                  \
            const uint64_t _der_m = uint64_t(_der_p >> 16u);                                                           \
            const uint64_t _der_k = uint64_t(_der_p & 0xffffu);                                                        \
            ROUTED_DOWN_PUT_R(0u, I, _der_m, _der_k);                                                                  \
            ROUTED_DOWN_PUT_R(1u, I, _der_m, _der_k);                                                                  \
            ROUTED_DOWN_PUT_R(2u, I, _der_m, _der_k);                                                                  \
            ROUTED_DOWN_PUT_R(3u, I, _der_m, _der_k);                                                                  \
        }                                                                                                              \
    } while (false)

// Gathered projection launch at compile-time activation-row bound `MAXM`:
// workgroup `(tile, u)` projects unique expert `u` across all its choices in
// slices of at most `MAXM` rows. Expanded via macro inside each entry function
// so `MAXM` is a compile-time literal (keeping `totals[r * PROJECTION_GEMV_MAX_M + i]`
// statically constant-indexed) and the slice-loop `barrier()` stays in the
// entry function on drivers with `inline_calls = false` (`AMD_PROPRIETARY`
// LLPC, Issues #500, #716).
#define ROUTED_DOWN_GATHERED_BOUNDED(MAXM)                                                                             \
    do {                                                                                                               \
        const uint tile = gl_WorkGroupID.x;                                                                            \
        const uint hidden = uint(SEISMIC_DIM_H);                                                                       \
        const uint first = projection_gemv_first_row(DOWN_R, DOWN_LANES, tile);                                        \
        const routed_work_entry entry =                                                                                \
            routed_worklist_entry(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST), gl_WorkGroupID.y);                     \
        if (slab_source_none(entry.source) || (ROUTED_DOWN_MODE == 1 && entry.source.code < 0)) {                      \
            for (uint i = 0u; i < entry.count; ++i) {                                                                  \
                const uint packed = uint(element_i32_at(entry.outputs + uint64_t(i) * 4ul));                           \
                const uint64_t m = uint64_t(packed >> 16u);                                                            \
                const uint64_t k = uint64_t(packed & 0xffffu);                                                         \
                [[unroll]] for (uint r = 0u; r < PROJECTION_GEMV_MAX_R; ++r) {                                         \
                    const uint n = first + r;                                                                          \
                    if (r < DOWN_R && n < hidden && SEISMIC_LANE % DOWN_LANES == r)                                    \
                        ROUTED_PROJECTED_PUT(m, k, uint64_t(n), 0.0);                                                  \
                }                                                                                                      \
            }                                                                                                          \
            break;                                                                                                     \
        }                                                                                                              \
        const uint64_t row_stride =                                                                                    \
            (SEISMIC_PRODUCT_STRIDE_0 == SEISMIC_DIM_K * SEISMIC_PRODUCT_STRIDE_1)                                     \
            ? SEISMIC_PRODUCT_STRIDE_1 : 1ul;                                                                          \
        const projection_weights down = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN),     \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)), entry.source, PACKETS_W0_STACKED_ROWS, uint(SEISMIC_DIM_F));       \
        projection_gemv_acc totals, unused;                                                                            \
        for (uint row_base = 0u; row_base < entry.count; row_base += (MAXM)) {                                         \
            const uint slice_m = min((MAXM), entry.count - row_base);                                                  \
            const projection_prologue x = projection_operands(projection_plain(ROUTED_ACT,                             \
                SEISMIC_PTR(SEISMIC_BUFFER_PRODUCT), row_stride, SEISMIC_PRODUCT_STRIDE_2,                             \
                uint(SEISMIC_DIM_F), entry.rows + uint64_t(row_base) * 4ul), DOWN_OPERANDS);                           \
            projection_gemv_sums(PACKETS_W0, PACKETS_W0, false, DOWN_R, DOWN_LANES, (MAXM), false, false,              \
                PROJECTION_NORM_NONE, x, down, down, slice_m, hidden, uint(SEISMIC_DIM_F), tile, totals, unused);      \
            ROUTED_DOWN_EMIT_ROW(0u);                                                                                  \
            if ((MAXM) > 1u) {                                                                                         \
                ROUTED_DOWN_EMIT_ROW(1u);                                                                              \
            }                                                                                                          \
            if ((MAXM) > 2u) {                                                                                         \
                ROUTED_DOWN_EMIT_ROW(2u);                                                                              \
                ROUTED_DOWN_EMIT_ROW(3u);                                                                              \
            }                                                                                                          \
            if ((MAXM) > 4u) {                                                                                         \
                ROUTED_DOWN_EMIT_ROW(4u);                                                                              \
                ROUTED_DOWN_EMIT_ROW(5u);                                                                              \
                ROUTED_DOWN_EMIT_ROW(6u);                                                                              \
                ROUTED_DOWN_EMIT_ROW(7u);                                                                              \
            }                                                                                                          \
            if (row_base + (MAXM) < entry.count)                                                                       \
                barrier();                                                                                             \
        }                                                                                                              \
    } while (false)
#endif
