// Decode expansion of gated experts (M <= VERIFY_ROWS) in Vulkan: what `routed_gate_up` and
// `routed_gate_up_part` share (see `vulkan/routed_gate_up.comp` for the forms). The includer defines
// the glu limit and scales, KERNEL_W0 and KERNEL_W1, the includes of `lib/core/activation.glsl` and
// `lib/routed/routed.glsl`, then the product's handle and strides (ROUTED_GATE_UP_PRODUCT,
// ROUTED_GATE_UP_PRODUCT_STRIDE_0..2) and ROUTED_GATE_UP_SOURCE_ROWS; a pass of
// `routed_gate_up_part` defines ROUTED_CHOICE_ACTIVE (`lib/routed/routed.glsl`) before including
// `routed.glsl`, so a choice it leaves to the other pass neither runs nor groups.

#if ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_BF16 && ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_F16
#error "routed_gate_up requires a bf16 or f16 activation"
#endif
#define ROUTED_ACT ACTIVATION_A
// The row both weights take (the normalized row, or NVFP4 operands), formed
// while the GEMV stages it.
#define ROUTED_OPERANDS PACKETS_OPERAND_RECIPE(SEISMIC_EXPERT_GATE)

#if SEISMIC_STATIC_RHT != 0 && defined(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)
#define ROUTED_GATE_UP_X_SINGLE(M_VAR, HIDDEN_VAR, ROWS_VAR)                                                           \
    projection_plain(ROUTED_ACT,                                                                                       \
        SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS)                                                               \
            + ((ROWS_VAR) == 0ul ? (M_VAR) * uint64_t(HIDDEN_VAR) * uint64_t(ELEMENT_BYTES(ROUTED_ACT)) : 0ul),       \
        uint64_t(HIDDEN_VAR), 1ul, (HIDDEN_VAR), (ROWS_VAR))
#define ROUTED_GATE_UP_X_GATHERED(HIDDEN_VAR, ROWS_VAR)                                                                \
    projection_plain(ROUTED_ACT, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS),                                     \
        uint64_t(HIDDEN_VAR), 1ul, (HIDDEN_VAR), (ROWS_VAR))
#define ROUTED_GATE_UP_RHT_STAGE_BODY()                                                                                \
    projection_stage(                                                                                                  \
        projection_rht(projection_plain(ROUTED_ACT, SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED),                            \
            SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, uint(SEISMIC_DIM_H), 0ul), SEISMIC_STATIC_RHT),  \
        gl_WorkGroupID.x, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_RHT_OPERANDS), uint(SEISMIC_DIM_H))
#else
#define ROUTED_GATE_UP_X_SINGLE(M_VAR, HIDDEN_VAR, ROWS_VAR)                                                           \
    projection_rht(projection_operands(projection_plain(ROUTED_ACT,                                                    \
        SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED)                                                                         \
            + ((ROWS_VAR) == 0ul ? (M_VAR) * SEISMIC_NORMALIZED_STRIDE_0 * uint64_t(ELEMENT_BYTES(ROUTED_ACT)) : 0ul), \
        SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, (HIDDEN_VAR), (ROWS_VAR)), ROUTED_OPERANDS),         \
        SEISMIC_STATIC_RHT)
#define ROUTED_GATE_UP_X_GATHERED(HIDDEN_VAR, ROWS_VAR)                                                                \
    projection_rht(projection_operands(projection_plain(ROUTED_ACT,                                                    \
        SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED), SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1,              \
        (HIDDEN_VAR), (ROWS_VAR)), ROUTED_OPERANDS), SEISMIC_STATIC_RHT)
#define ROUTED_GATE_UP_RHT_STAGE_BODY() do {} while (false)
#endif

// The GEMV over the gate and up rows of choice `choice`'s expert for `count`
// activation rows. Expanded via macro so `projection_gemv` stays directly in
// the entry function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC).
#define routed_gate_up_rows(CHOICE_ARG, ROWS_ARG, OUTPUTS_ARG, COUNT_ARG, MAXM_ARG) \
    do { \
        const uint64_t _rgu_choice = (CHOICE_ARG), _rgu_rows = (ROWS_ARG), _rgu_outputs = (OUTPUTS_ARG); \
        const uint _rgu_count = (COUNT_ARG); \
        const uint _rgu_rpt = SEISMIC_SUBGROUPS * SEISMIC_TUNE_ROWS * (32u / SEISMIC_TUNE_LANES); \
        const uint _rgu_tile = gl_WorkGroupID.x; \
        const uint _rgu_hidden = uint(SEISMIC_DIM_H); \
        uint64_t _rgu_m, _rgu_k; \
        seismic_split(uint(_rgu_choice), SEISMIC_DIM_K, _rgu_m, _rgu_k); \
        const uint64_t _rgu_expert = uint64_t(element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES) \
            + (_rgu_m * SEISMIC_ROUTES_STRIDE_0 + _rgu_k * SEISMIC_ROUTES_STRIDE_1) * 4ul)); \
        const slab_source _rgu_src = routed_decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_GATE_UP_SOURCE_ROWS, \
            SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, _rgu_m, _rgu_k, int(_rgu_expert)); \
        if (!ROUTED_CHOICE_ACTIVE(uint(_rgu_choice), _rgu_src)) \
            break; \
        const uint64_t _rgu_prod = _rgu_outputs == 0ul \
            ? _rgu_m * ROUTED_GATE_UP_PRODUCT_STRIDE_0 + _rgu_k * ROUTED_GATE_UP_PRODUCT_STRIDE_1 \
            : 0ul; \
        const projection_epilogue _rgu_base = projection_gathered(projection_glu(ROUTED_ACT, \
                out_offset(ROUTED_GATE_UP_PRODUCT, _rgu_prod), 0ul, ROUTED_GATE_UP_PRODUCT_STRIDE_2, \
                int(SEISMIC_PARAM_ACTIVATION)), _rgu_outputs); \
        if (slab_source_none(_rgu_src)) { \
            routed_zero_features(_rgu_base, _rgu_count, _rgu_tile * _rgu_rpt, _rgu_rpt, uint(SEISMIC_DIM_F)); \
            break; \
        } \
        const projection_epilogue _rgu_out = projection_scaled_routed(_rgu_base, \
            SEISMIC_PTR(SEISMIC_BUFFER_GATE_SCALE), SEISMIC_DIM_GS, SEISMIC_GATE_SCALE_STRIDE_0, SEISMIC_DIM_GR, \
            SEISMIC_GATE_SCALE_STRIDE_1, _rgu_expert, \
            SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0, SEISMIC_DIM_UR, \
            SEISMIC_UP_SCALE_STRIDE_1, _rgu_expert); \
        const projection_prologue _rgu_x = ROUTED_GATE_UP_X_SINGLE(_rgu_m, _rgu_hidden, _rgu_rows); \
        const projection_weights _rgu_gate = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE), \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_GATE)), _rgu_src, PACKETS_W0_STACKED_ROWS, _rgu_hidden); \
        const projection_weights _rgu_up = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP), \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP)), _rgu_src, PACKETS_W1_STACKED_ROWS, _rgu_hidden); \
        projection_gemv(PACKETS_W0, PACKETS_W1, true, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES, (MAXM_ARG), false, false, \
            PROJECTION_NORM_NONE, _rgu_x, _rgu_out, _rgu_gate, _rgu_up, _rgu_count, uint(SEISMIC_DIM_F), _rgu_hidden, _rgu_tile); \
    } while (false)

// Compact worklist entry `gl_WorkGroupID.y`'s GEMV over its record's rows
// (dispatched indirectly over only the active unique `(expert, source)` groups),
// at compile-time activation-row bound `MAXM`. Expanded via macro so `MAXM`
// stays a literal and the slice-loop `barrier()` stays in the entry function
// on drivers with `inline_calls = false` (`AMD_PROPRIETARY` LLPC, #500, #716).
#define ROUTED_GATE_UP_GATHERED_BOUNDED(MAXM)                                                                          \
    do {                                                                                                               \
        const routed_work_entry entry =                                                                                \
            routed_worklist_entry(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST), gl_WorkGroupID.y);                     \
        const uint rows_per_tile = SEISMIC_SUBGROUPS * SEISMIC_TUNE_ROWS * (32u / SEISMIC_TUNE_LANES);                 \
        const uint tile = gl_WorkGroupID.x;                                                                            \
        const uint hidden = uint(SEISMIC_DIM_H);                                                                       \
        const uint64_t expert = uint64_t(entry.expert);                                                                \
        const projection_epilogue base_out = projection_gathered(projection_glu(ROUTED_ACT,                            \
                ROUTED_GATE_UP_PRODUCT, 0ul, ROUTED_GATE_UP_PRODUCT_STRIDE_2,                                          \
                int(SEISMIC_PARAM_ACTIVATION)), entry.outputs);                                                        \
        if (slab_source_none(entry.source)) {                                                                          \
            routed_zero_features(base_out, entry.count, tile * rows_per_tile, rows_per_tile, uint(SEISMIC_DIM_F));     \
            break;                                                                                                     \
        }                                                                                                              \
        const projection_epilogue out_ = projection_scaled_routed(base_out,                                            \
            SEISMIC_PTR(SEISMIC_BUFFER_GATE_SCALE), SEISMIC_DIM_GS, SEISMIC_GATE_SCALE_STRIDE_0, SEISMIC_DIM_GR,       \
            SEISMIC_GATE_SCALE_STRIDE_1, expert,                                                                       \
            SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0, SEISMIC_DIM_UR,           \
            SEISMIC_UP_SCALE_STRIDE_1, expert);                                                                        \
        const projection_prologue x = ROUTED_GATE_UP_X_GATHERED(hidden, entry.rows);                                   \
        const projection_weights gate = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_GATE),     \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_GATE)), entry.source, PACKETS_W0_STACKED_ROWS, hidden);                    \
        const projection_weights up = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP),         \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP)), entry.source, PACKETS_W1_STACKED_ROWS, hidden);                      \
        for (uint row_base = 0u; row_base < entry.count; row_base += (MAXM)) {                                         \
            const uint slice_m = min((MAXM), entry.count - row_base);                                                  \
            projection_prologue slice_x = x;                                                                           \
            projection_epilogue slice_out = out_;                                                                      \
            if (row_base != 0u) {                                                                                      \
                slice_x.rows += uint64_t(row_base) * 4ul;                                                              \
                slice_out.outputs += uint64_t(row_base) * 4ul;                                                         \
            }                                                                                                          \
            projection_gemv(PACKETS_W0, PACKETS_W1, true, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES, (MAXM), false,        \
                false, PROJECTION_NORM_NONE, slice_x, slice_out, gate, up, slice_m, uint(SEISMIC_DIM_F), hidden,       \
                tile);                                                                                                 \
            if (row_base + (MAXM) < entry.count)                                                                       \
                barrier();                                                                                             \
        }                                                                                                              \
    } while (false)
