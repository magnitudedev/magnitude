// The decode output projections (M <= VERIFY_ROWS) of `routed_output` and
// `routed_output_project`: the counterpart of `metal/lib/routed/output.h`.
// Each (row, choice) runs its down projection in a separate workgroup, its
// down weights its source's record (`routed_expert_matrix`: a bank record,
// or a host tier record read in place; none for a choice with no record,
// `routed_decode_source`). Choice K is the shared expert. Their
// join is `lib/routed/output_sum.glsl`'s.
#define KERNEL_W0 SEISMIC_EXPERT_DOWN
#define KERNEL_W1 SEISMIC_SHARED_DOWN
#if SEISMIC_STATIC_RHT != 0 || SEISMIC_STATIC_SRHT != 0
#define PROJECTION_HAS_STATIC_RHT 1
#endif
#include "../core/activation.glsl"
#include "routed.glsl"

// The includer defines ROUTED_SOURCE_ROWS, the sources' rows: the entry's
// XS, or a streamed entry's fixed SOURCE_ROWS; and ROUTED_PROJECTED_PUT(m, k,
// n, value), which stores slot k of row m's channel n in A through `Out`.

#if ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_BF16 && ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_F16
#error "routed_output requires a bf16 or f16 activation"
#endif
#define ROUTED_ACT ACTIVATION_A
// The down weights' operand rows (the product rows, or NVFP4 operands), each
// weight's own, which each (row, choice)'s GEMV forms while staging them.
#define EXPERT_OPERANDS PACKETS_OPERAND_RECIPE(SEISMIC_EXPERT_DOWN)
#define SHARED_OPERANDS PACKETS_OPERAND_RECIPE(SEISMIC_SHARED_DOWN)

#if PACKETS_W0 == PACKETS_W1
#define ROUTED_OUTPUT_KIND(VAR) PACKETS_W0
#else
#define ROUTED_OUTPUT_KIND(VAR) (VAR)
#endif



#define OUTPUT_R SEISMIC_TUNE_ROWS
// Lanes a weight row: a down row is short (20 packets at Flash Next's 640
// columns), so fewer than a subgroup keep every lane loading.
#define OUTPUT_LANES SEISMIC_TUNE_LANES

float routed_output_down_scale_at(uint64_t expert, uint n) {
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

float routed_output_shared_down_scale_at(uint n) {
#if SEISMIC_STATIC_SDS != 0
    if (SEISMIC_DIM_SDS > 1ul) {
        return element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN_SCALE)
            + uint64_t(n) * SEISMIC_SHARED_DOWN_SCALE_STRIDE_0 * 4ul);
    }
    return element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN_SCALE));
#else
    return 1.0;
#endif
}

#define ROUTED_OUTPUT_PROJ_PUT_R(R_LIT, FIRST_VAR, HIDDEN_VAR, M_VAR, CHOICE_VAR, EXPERT_VAR, TOT) \
    if ((R_LIT) < OUTPUT_R) { \
        const uint _ropp_n = (FIRST_VAR) + (R_LIT); \
        if (_ropp_n < (HIDDEN_VAR) && SEISMIC_LANE % OUTPUT_LANES == (R_LIT)) { \
            float _ropp_v; \
            PROJECTION_GEMV_ACC_GET((TOT), (R_LIT), 0u, _ropp_v); \
            if ((CHOICE_VAR) < SEISMIC_DIM_K) \
                _ropp_v *= routed_output_down_scale_at((EXPERT_VAR), _ropp_n); \
            else \
                _ropp_v *= routed_output_shared_down_scale_at(_ropp_n); \
            ROUTED_PROJECTED_PUT((M_VAR), (CHOICE_VAR), uint64_t(_ropp_n), _ropp_v); \
        } \
    }

// The projection launch: each (row, choice)'s, and the shared expert's,
// A-rounded down projection, published through the includer's
// ROUTED_PROJECTED_PUT(m, slot, n, value). Expanded via macro so `barrier()`
// and subgroup ops live in the entry function under `inline_calls = false`
// (`AMD_PROPRIETARY` LLPC, Issue #716).
#define routed_output_projection() \
    do { \
        const uint _rop_tile = gl_WorkGroupID.x; \
        uint64_t _rop_m, _rop_choice; \
        seismic_split(gl_WorkGroupID.y, SEISMIC_DIM_K + 1ul, _rop_m, _rop_choice); \
        const uint _rop_hidden = uint(SEISMIC_DIM_H); \
        const uint _rop_first = projection_gemv_first_row(OUTPUT_R, OUTPUT_LANES, _rop_tile); \
        const uint _rop_bytes = ELEMENT_BYTES(ROUTED_ACT); \
        projection_gemv_acc _rop_totals = projection_gemv_acc_zero(), _rop_unused; \
        bool _rop_run = true; \
        int _rop_kind = PACKETS_W0; \
        projection_prologue _rop_x; \
        projection_weights _rop_down; \
        uint _rop_width = 0u; \
        uint64_t _rop_expert = 0ul; \
        if (_rop_choice < SEISMIC_DIM_K) { \
            const int _rop_ex = element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES) \
                + (_rop_m * SEISMIC_ROUTES_STRIDE_0 + _rop_choice * SEISMIC_ROUTES_STRIDE_1) * 4ul); \
            _rop_expert = uint64_t(_rop_ex); \
            const slab_source _rop_src = routed_decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS, \
                SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, _rop_m, _rop_choice, \
                _rop_ex); \
            if (slab_source_none(_rop_src)) { \
                _rop_run = false; \
            } else { \
                _rop_x = projection_rht(projection_operands(projection_plain(ROUTED_ACT, \
                        SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT) \
                        + (_rop_m * SEISMIC_EXPERT_PRODUCT_STRIDE_0 + _rop_choice * SEISMIC_EXPERT_PRODUCT_STRIDE_1) * uint64_t(_rop_bytes), \
                    0ul, SEISMIC_EXPERT_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F), 0ul), EXPERT_OPERANDS), SEISMIC_STATIC_RHT); \
                _rop_down = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN), \
                    SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)), _rop_src, PACKETS_W0_STACKED_ROWS, uint(SEISMIC_DIM_F)); \
                _rop_width = uint(SEISMIC_DIM_F); \
            } \
        } else { \
            _rop_kind = PACKETS_W1; \
            _rop_x = projection_rht(projection_operands(projection_plain(ROUTED_ACT, \
                    SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT) + _rop_m * SEISMIC_SHARED_PRODUCT_STRIDE_0 * uint64_t(_rop_bytes), \
                0ul, SEISMIC_SHARED_PRODUCT_STRIDE_1, uint(SEISMIC_DIM_S), 0ul), SHARED_OPERANDS), SEISMIC_STATIC_SRHT); \
            _rop_down = routed_weights(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN), PACKETS_W1_ROWS, 0ul, \
                uint(SEISMIC_DIM_S)); \
            _rop_width = uint(SEISMIC_DIM_S); \
        } \
        if (_rop_run) { \
            projection_gemv_sums(ROUTED_OUTPUT_KIND(_rop_kind), ROUTED_OUTPUT_KIND(_rop_kind), false, OUTPUT_R, OUTPUT_LANES, 1u, false, false, \
                PROJECTION_NORM_NONE, _rop_x, _rop_down, _rop_down, 1u, _rop_hidden, _rop_width, _rop_tile, _rop_totals, _rop_unused); \
        } \
        ROUTED_OUTPUT_PROJ_PUT_R(0u, _rop_first, _rop_hidden, _rop_m, _rop_choice, _rop_expert, _rop_totals) \
        ROUTED_OUTPUT_PROJ_PUT_R(1u, _rop_first, _rop_hidden, _rop_m, _rop_choice, _rop_expert, _rop_totals) \
        ROUTED_OUTPUT_PROJ_PUT_R(2u, _rop_first, _rop_hidden, _rop_m, _rop_choice, _rop_expert, _rop_totals) \
        ROUTED_OUTPUT_PROJ_PUT_R(3u, _rop_first, _rop_hidden, _rop_m, _rop_choice, _rop_expert, _rop_totals) \
    } while (false)

#define ROUTED_OUTPUT_GATHER_WORKLIST()                                                                                \
    do {                                                                                                               \
        const uint _ogw_per_group = SEISMIC_TUNE_SIMDGROUPS * OUTPUT_R * (32u / OUTPUT_LANES);                         \
        const uint _ogw_x_groups = (uint(SEISMIC_DIM_H) + _ogw_per_group - 1u) / _ogw_per_group;                       \
        const uint _ogw_mode =                                                                                         \
            (SEISMIC_EXPERT_PRODUCT_STRIDE_0 == SEISMIC_DIM_K * SEISMIC_EXPERT_PRODUCT_STRIDE_1) ? 1u : 2u;            \
        ROUTED_BUILD_WORKLIST(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES), SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1,    \
            SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS,                                                   \
            SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2,                              \
            uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K),                                                                  \
            SEISMIC_EXPERT_PRODUCT_STRIDE_0, SEISMIC_EXPERT_PRODUCT_STRIDE_1, _ogw_mode, _ogw_x_groups, 1u,            \
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GATHER_GRID));            \
    } while (false)

// Statically indexed publication of one gathered slice row `I` (0..MAXM-1)
// across all `r < OUTPUT_R` (<= PROJECTION_GEMV_MAX_R = 4) using compile-time
// constant subscripts into `totals[]`, avoiding dynamic `OpAccessChain` into
// `Function`-class arrays on Windows `AMD_PROPRIETARY` LLPC (#500, #716).
#define ROUTED_OUTPUT_PUT_R(R, I, M_VAL, K_VAL)                                                                        \
    do {                                                                                                               \
        if ((R) < OUTPUT_R) {                                                                                          \
            const uint _opr_n = first + (R);                                                                           \
            if (_opr_n < hidden && SEISMIC_LANE % OUTPUT_LANES == (R)) {                                               \
                float _opr_v;                                                                                          \
                PROJECTION_GEMV_ACC_GET(totals, (R), (I), _opr_v);                                                     \
                if (is_expert)                                                                                         \
                    _opr_v *= routed_output_down_scale_at(_og_expert, _opr_n);                                         \
                else                                                                                                   \
                    _opr_v *= routed_output_shared_down_scale_at(_opr_n);                                              \
                ROUTED_PROJECTED_PUT((M_VAL), (K_VAL), uint64_t(_opr_n), _opr_v);                                      \
            }                                                                                                          \
        }                                                                                                              \
    } while (false)

#define ROUTED_OUTPUT_EMIT_ROW(I)                                                                                      \
    do {                                                                                                               \
        if ((I) < slice_m) {                                                                                           \
            uint64_t _oer_m, _oer_k;                                                                                   \
            if (is_expert) {                                                                                           \
                const uint _oer_p = uint(element_i32_at(outputs_ptr + uint64_t(row_base + (I)) * 4ul));                \
                _oer_m = uint64_t(_oer_p >> 16u);                                                                      \
                _oer_k = uint64_t(_oer_p & 0xffffu);                                                                   \
            } else {                                                                                                   \
                _oer_m = uint64_t(row_base + (I));                                                                     \
                _oer_k = SEISMIC_DIM_K;                                                                                \
            }                                                                                                          \
            ROUTED_OUTPUT_PUT_R(0u, I, _oer_m, _oer_k);                                                                \
            ROUTED_OUTPUT_PUT_R(1u, I, _oer_m, _oer_k);                                                                \
            ROUTED_OUTPUT_PUT_R(2u, I, _oer_m, _oer_k);                                                                \
            ROUTED_OUTPUT_PUT_R(3u, I, _oer_m, _oer_k);                                                                \
        }                                                                                                              \
    } while (false)

// Gathered projection launch at compile-time activation-row bound `MAXM`:
// workgroup `(tile, u)` projects unique expert `u < count` across all its
// choices in slices of at most `MAXM` rows, or the shared expert at `u == count`
// across all M rows. Expanded via macro inside each entry function so `MAXM` is
// a compile-time literal (keeping `totals[r * PROJECTION_GEMV_MAX_M + i]`
// statically constant-indexed) and the slice-loop `barrier()` stays in the
// entry function on drivers with `inline_calls = false` (`AMD_PROPRIETARY`
// LLPC, Issues #500, #716).
#define ROUTED_OUTPUT_GATHERED_BOUNDED(MAXM)                                                                           \
    do {                                                                                                               \
        const uint tile = gl_WorkGroupID.x;                                                                            \
        const uint hidden = uint(SEISMIC_DIM_H);                                                                       \
        const uint first = projection_gemv_first_row(OUTPUT_R, OUTPUT_LANES, tile);                                    \
        const uint64_t worklist = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST);                                        \
        const uint unique_count = routed_worklist_count(worklist);                                                     \
        const bool is_expert = gl_WorkGroupID.y < unique_count;                                                        \
        projection_gemv_acc totals, unused;                                                                            \
        int kind;                                                                                                      \
        projection_prologue base_x;                                                                                    \
        projection_weights down;                                                                                       \
        uint width;                                                                                                    \
        uint total_rows;                                                                                               \
        uint64_t outputs_ptr = 0ul;                                                                                    \
        uint64_t _og_expert = 0ul;                                                                                     \
        bool _og_run = true;                                                                                           \
        if (is_expert) {                                                                                               \
            const routed_work_entry entry = routed_worklist_entry(worklist, gl_WorkGroupID.y);                         \
            _og_expert = uint64_t(entry.expert);                                                                       \
            if (slab_source_none(entry.source)) {                                                                      \
                for (uint i = 0u; i < entry.count; ++i) {                                                              \
                    const uint packed = uint(element_i32_at(entry.outputs + uint64_t(i) * 4ul));                       \
                    const uint64_t m = uint64_t(packed >> 16u);                                                        \
                    const uint64_t k = uint64_t(packed & 0xffffu);                                                     \
                    [[unroll]] for (uint r = 0u; r < OUTPUT_R; ++r) {                                                  \
                        const uint n = first + r;                                                                      \
                        if (n < hidden && SEISMIC_LANE % OUTPUT_LANES == r)                                            \
                            ROUTED_PROJECTED_PUT(m, k, uint64_t(n), 0.0);                                              \
                    }                                                                                                  \
                }                                                                                                      \
                _og_run = false;                                                                                       \
            } else {                                                                                                   \
                const uint64_t row_stride =                                                                            \
                    (SEISMIC_EXPERT_PRODUCT_STRIDE_0 == SEISMIC_DIM_K * SEISMIC_EXPERT_PRODUCT_STRIDE_1)               \
                    ? SEISMIC_EXPERT_PRODUCT_STRIDE_1 : 1ul;                                                           \
                kind = PACKETS_W0;                                                                                     \
                base_x = projection_rht(projection_operands(projection_plain(ROUTED_ACT,                               \
                    SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT), row_stride, SEISMIC_EXPERT_PRODUCT_STRIDE_2,           \
                    uint(SEISMIC_DIM_F), entry.rows), EXPERT_OPERANDS), SEISMIC_STATIC_RHT);                           \
                down = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN),                      \
                    SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)), entry.source, PACKETS_W0_STACKED_ROWS,                     \
                    uint(SEISMIC_DIM_F));                                                                              \
                width = uint(SEISMIC_DIM_F);                                                                           \
                total_rows = entry.count;                                                                              \
                outputs_ptr = entry.outputs;                                                                           \
            }                                                                                                          \
        } else {                                                                                                       \
            kind = PACKETS_W1;                                                                                         \
            base_x = projection_rht(projection_operands(projection_plain(ROUTED_ACT,                                   \
                SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT), SEISMIC_SHARED_PRODUCT_STRIDE_0,                           \
                SEISMIC_SHARED_PRODUCT_STRIDE_1, uint(SEISMIC_DIM_S), 0ul), SHARED_OPERANDS), SEISMIC_STATIC_SRHT);    \
            down = routed_weights(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN), PACKETS_W1_ROWS, 0ul,                       \
                uint(SEISMIC_DIM_S));                                                                                  \
            width = uint(SEISMIC_DIM_S);                                                                               \
            total_rows = uint(SEISMIC_DIM_M);                                                                          \
        }                                                                                                              \
        if (_og_run) {                                                                                                 \
            for (uint row_base = 0u; row_base < total_rows; row_base += (MAXM)) {                                      \
                const uint slice_m = min((MAXM), total_rows - row_base);                                               \
                projection_prologue slice_x = base_x;                                                                  \
                if (row_base != 0u) {                                                                                  \
                    if (is_expert)                                                                                     \
                        slice_x.rows += uint64_t(row_base) * 4ul;                                                      \
                    else                                                                                               \
                        slice_x.x = stored_offset(slice_x.x, uint64_t(row_base) * slice_x.x0);                         \
                }                                                                                                      \
                projection_gemv_sums(ROUTED_OUTPUT_KIND(kind), ROUTED_OUTPUT_KIND(kind), false, OUTPUT_R, OUTPUT_LANES, (MAXM), false, false, \
                    PROJECTION_NORM_NONE, slice_x, down, down, slice_m, hidden, width, tile, totals, unused);          \
                ROUTED_OUTPUT_EMIT_ROW(0u);                                                                            \
                if ((MAXM) > 1u) {                                                                                     \
                    ROUTED_OUTPUT_EMIT_ROW(1u);                                                                        \
                }                                                                                                      \
                if ((MAXM) > 2u) {                                                                                     \
                    ROUTED_OUTPUT_EMIT_ROW(2u);                                                                        \
                    ROUTED_OUTPUT_EMIT_ROW(3u);                                                                        \
                }                                                                                                      \
                if ((MAXM) > 4u) {                                                                                     \
                    ROUTED_OUTPUT_EMIT_ROW(4u);                                                                        \
                    ROUTED_OUTPUT_EMIT_ROW(5u);                                                                        \
                    ROUTED_OUTPUT_EMIT_ROW(6u);                                                                        \
                    ROUTED_OUTPUT_EMIT_ROW(7u);                                                                        \
                }                                                                                                      \
                if (row_base + (MAXM) < total_rows)                                                                    \
                    barrier();                                                                                         \
            }                                                                                                          \
        }                                                                                                              \
    } while (false)
