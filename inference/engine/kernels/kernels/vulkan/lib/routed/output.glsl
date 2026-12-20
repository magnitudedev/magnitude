// The decode output projections (M <= VERIFY_ROWS) of `routed_output` and
// `routed_output_project`: the counterpart of `metal/lib/routed/output.h`.
// Each (row, choice) runs its down projection in a separate workgroup, its
// down weights its source's record (`routed_expert_matrix`: a bank record,
// or a host tier record read in place; none for a choice with no record,
// `routed_decode_source`). Choice K is the shared expert. Their
// join is `lib/routed/output_sum.glsl`'s.
#define KERNEL_W0 SEISMIC_EXPERT_DOWN
#define KERNEL_W1 SEISMIC_SHARED_DOWN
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



#define OUTPUT_R SEISMIC_TUNE_ROWS
// Lanes a weight row: a down row is short (20 packets at Flash Next's 640
// columns), so fewer than a subgroup keep every lane loading.
#define OUTPUT_LANES SEISMIC_TUNE_LANES

// The projection launch: each (row, choice)'s, and the shared expert's,
// A-rounded down projection, published through the includer's
// ROUTED_PROJECTED_PUT(m, slot, n, value).
void routed_output_projection() {
    const uint tile = gl_WorkGroupID.x;
    uint64_t m, choice;
    seismic_split(gl_WorkGroupID.y, SEISMIC_DIM_K + 1ul, m, choice);
    const uint hidden = uint(SEISMIC_DIM_H);
    const uint first = projection_gemv_first_row(OUTPUT_R, OUTPUT_LANES, tile);
    const uint bytes = ELEMENT_BYTES(ROUTED_ACT);
    float totals[PROJECTION_GEMV_SUMS], unused[PROJECTION_GEMV_SUMS];
    bool run = true;
    int kind = PACKETS_W0;
    projection_prologue x;
    projection_weights down;
    uint width = 0u;
    if (choice < SEISMIC_DIM_K) {
        const slab_source source = routed_decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS,
            SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, m, choice,
            element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES)
                + (m * SEISMIC_ROUTES_STRIDE_0 + choice * SEISMIC_ROUTES_STRIDE_1) * 4ul));
        if (slab_source_none(source)) {
            // A choice with no record (the CPU's, or a failed one) reads none: a zero
            // projection.
            run = false;
            [[unroll]] for (uint r = 0u; r < OUTPUT_R; ++r)
                totals[r * PROJECTION_GEMV_MAX_M] = 0.0;
        } else {
            x = projection_operands(projection_plain(ROUTED_ACT,
                    SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT)
                    + (m * SEISMIC_EXPERT_PRODUCT_STRIDE_0 + choice * SEISMIC_EXPERT_PRODUCT_STRIDE_1) * uint64_t(bytes),
                0ul, SEISMIC_EXPERT_PRODUCT_STRIDE_2, uint(SEISMIC_DIM_F), 0ul), EXPERT_OPERANDS);
            down = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN),
                SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)), source, PACKETS_W0_STACKED_ROWS, uint(SEISMIC_DIM_F));
            width = uint(SEISMIC_DIM_F);
        }
    } else {
        kind = PACKETS_W1;
        x = projection_operands(projection_plain(ROUTED_ACT,
                SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT) + m * SEISMIC_SHARED_PRODUCT_STRIDE_0 * uint64_t(bytes),
            0ul, SEISMIC_SHARED_PRODUCT_STRIDE_1, uint(SEISMIC_DIM_S), 0ul), SHARED_OPERANDS);
        down = routed_weights(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN), PACKETS_W1_ROWS, 0ul,
            uint(SEISMIC_DIM_S));
        width = uint(SEISMIC_DIM_S);
    }
    if (run) {
        projection_gemv_sums(kind, kind, false, OUTPUT_R, OUTPUT_LANES, 1u, false, false,
            PROJECTION_NORM_NONE, x, down, down, 1u, hidden, width, tile, totals, unused);
    }
    [[unroll]] for (uint r = 0u; r < OUTPUT_R; ++r) {
        const uint n = first + r;
        if (n < hidden && SEISMIC_LANE % OUTPUT_LANES == r)
            ROUTED_PROJECTED_PUT(m, choice, uint64_t(n), totals[r * PROJECTION_GEMV_MAX_M]);
    }
}

void routed_output_gather_worklist() {
    const uint per_group = SEISMIC_TUNE_SIMDGROUPS * OUTPUT_R * (32u / OUTPUT_LANES);
    const uint x_groups = (uint(SEISMIC_DIM_H) + per_group - 1u) / per_group;
    const uint mode = (SEISMIC_EXPERT_PRODUCT_STRIDE_0 == SEISMIC_DIM_K * SEISMIC_EXPERT_PRODUCT_STRIDE_1) ? 1u : 2u;
    routed_build_worklist(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES), SEISMIC_ROUTES_STRIDE_0, SEISMIC_ROUTES_STRIDE_1,
        SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_SOURCE_ROWS,
        SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2,
        uint(SEISMIC_DIM_M), uint(SEISMIC_DIM_K),
        SEISMIC_EXPERT_PRODUCT_STRIDE_0, SEISMIC_EXPERT_PRODUCT_STRIDE_1, mode, x_groups, 1u,
        SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST), SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_GATHER_GRID));
}

// Statically indexed publication of one gathered slice row `I` (0..MAXM-1)
// across all `r < OUTPUT_R` (<= PROJECTION_GEMV_MAX_R = 4) using compile-time
// constant subscripts into `totals[]`, avoiding dynamic `OpAccessChain` into
// `Function`-class arrays on Windows `AMD_PROPRIETARY` LLPC (#500, #716).
#define ROUTED_OUTPUT_PUT_R(R, I, M_VAL, K_VAL)                                                                        \
    do {                                                                                                               \
        if ((R) < OUTPUT_R) {                                                                                          \
            const uint _opr_n = first + (R);                                                                           \
            if (_opr_n < hidden && SEISMIC_LANE % OUTPUT_LANES == (R)) {                                               \
                const float _opr_v = totals[(R) * PROJECTION_GEMV_MAX_M + (I)];                                        \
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
        const uint _og_maxm = (MAXM);                                                                                  \
        const uint tile = gl_WorkGroupID.x;                                                                            \
        const uint hidden = uint(SEISMIC_DIM_H);                                                                       \
        const uint first = projection_gemv_first_row(OUTPUT_R, OUTPUT_LANES, tile);                                    \
        const uint64_t worklist = SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST);                                        \
        const uint unique_count = routed_worklist_count(worklist);                                                     \
        const bool is_expert = gl_WorkGroupID.y < unique_count;                                                        \
        float totals[PROJECTION_GEMV_SUMS], unused[PROJECTION_GEMV_SUMS];                                              \
        int kind;                                                                                                      \
        projection_prologue base_x;                                                                                    \
        projection_weights down;                                                                                       \
        uint width;                                                                                                    \
        uint total_rows;                                                                                               \
        uint64_t outputs_ptr = 0ul;                                                                                    \
        bool _og_run = true;                                                                                           \
        if (is_expert) {                                                                                               \
            const routed_work_entry entry = routed_worklist_entry(worklist, gl_WorkGroupID.y);                         \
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
                base_x = projection_operands(projection_plain(ROUTED_ACT,                                              \
                    SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_PRODUCT), row_stride, SEISMIC_EXPERT_PRODUCT_STRIDE_2,           \
                    uint(SEISMIC_DIM_F), entry.rows), EXPERT_OPERANDS);                                                \
                down = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_DOWN),                      \
                    SEISMIC_PTR(SEISMIC_BUFFER_TIER_DOWN)), entry.source, PACKETS_W0_STACKED_ROWS,                     \
                    uint(SEISMIC_DIM_F));                                                                              \
                width = uint(SEISMIC_DIM_F);                                                                           \
                total_rows = entry.count;                                                                              \
                outputs_ptr = entry.outputs;                                                                           \
            }                                                                                                          \
        } else {                                                                                                       \
            kind = PACKETS_W1;                                                                                         \
            base_x = projection_operands(projection_plain(ROUTED_ACT,                                                  \
                SEISMIC_PTR(SEISMIC_BUFFER_SHARED_PRODUCT), SEISMIC_SHARED_PRODUCT_STRIDE_0,                           \
                SEISMIC_SHARED_PRODUCT_STRIDE_1, uint(SEISMIC_DIM_S), 0ul), SHARED_OPERANDS);                          \
            down = routed_weights(SEISMIC_PTR(SEISMIC_BUFFER_SHARED_DOWN), PACKETS_W1_ROWS, 0ul,                       \
                uint(SEISMIC_DIM_S));                                                                                  \
            width = uint(SEISMIC_DIM_S);                                                                               \
            total_rows = uint(SEISMIC_DIM_M);                                                                          \
        }                                                                                                              \
        if (_og_run) {                                                                                                 \
            for (uint row_base = 0u; row_base < total_rows; row_base += _og_maxm) {                                    \
                const uint slice_m = min(_og_maxm, total_rows - row_base);                                             \
                projection_prologue slice_x = base_x;                                                                  \
                if (row_base != 0u) {                                                                                  \
                    if (is_expert)                                                                                     \
                        slice_x.rows += uint64_t(row_base) * 4ul;                                                      \
                    else                                                                                               \
                        slice_x.x = stored_offset(slice_x.x, uint64_t(row_base) * slice_x.x0);                         \
                }                                                                                                      \
                projection_gemv_sums(kind, kind, false, OUTPUT_R, OUTPUT_LANES, _og_maxm, false, false,                \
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
                if (row_base + _og_maxm < total_rows)                                                                  \
                    barrier();                                                                                         \
            }                                                                                                          \
        }                                                                                                              \
    } while (false)
