// Decode expansion of up-only experts (M <= VERIFY_ROWS) in Vulkan: what `routed_up` and
// `routed_up_part` share. The includer defines scales, KERNEL_A, KERNEL_W0, the includes
// of `lib/core/activation.glsl` and `lib/routed/routed.glsl`, then the product's handle
// and strides (ROUTED_UP_PRODUCT, ROUTED_UP_PRODUCT_STRIDE_0..2) and ROUTED_UP_SOURCE_ROWS;
// a pass of `routed_up_part` defines ROUTED_CHOICE_ACTIVE before including `routed.glsl`,
// so a choice it leaves to another pass neither runs nor groups.

#if ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_BF16 && ELEMENT_KIND(SEISMIC_ELEMENT_A) != ELEMENT_F16
#error "routed_up requires a bf16 or f16 activation"
#endif
#define ROUTED_ACT ACTIVATION_A
// The up weight's operand row (the normalized row, or NVFP4 operands),
// formed while the GEMV stages it.
#define ROUTED_OPERANDS PACKETS_OPERAND_RECIPE(SEISMIC_EXPERT_UP)

// The GEMV over the up rows of choice `choice`'s expert for `count`
// activation rows. Expanded via macro so `projection_gemv` stays directly in
// the entry function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC).
#define routed_up_rows(CHOICE_ARG, ROWS_ARG, OUTPUTS_ARG, COUNT_ARG, MAXM_ARG) \
    do { \
        const uint64_t _ru_choice = (CHOICE_ARG), _ru_rows = (ROWS_ARG), _ru_outputs = (OUTPUTS_ARG); \
        const uint _ru_count = (COUNT_ARG); \
        const uint _ru_rpt = SEISMIC_SUBGROUPS * SEISMIC_TUNE_ROWS * (32u / SEISMIC_TUNE_LANES); \
        const uint _ru_tile = gl_WorkGroupID.x; \
        const uint _ru_hidden = uint(SEISMIC_DIM_H); \
        uint64_t _ru_m, _ru_k; \
        seismic_split(uint(_ru_choice), SEISMIC_DIM_K, _ru_m, _ru_k); \
        const uint64_t _ru_expert = uint64_t(element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES) \
            + (_ru_m * SEISMIC_ROUTES_STRIDE_0 + _ru_k * SEISMIC_ROUTES_STRIDE_1) * 4ul)); \
        const slab_source _ru_src = routed_decode_source(SEISMIC_PTR(SEISMIC_BUFFER_SOURCES), ROUTED_UP_SOURCE_ROWS, \
            SEISMIC_SOURCES_STRIDE_0, SEISMIC_SOURCES_STRIDE_1, SEISMIC_SOURCES_STRIDE_2, _ru_m, _ru_k, int(_ru_expert)); \
        if (!ROUTED_CHOICE_ACTIVE(uint(_ru_choice), _ru_src)) \
            break; \
        const uint64_t _ru_prod = _ru_outputs == 0ul \
            ? _ru_m * ROUTED_UP_PRODUCT_STRIDE_0 + _ru_k * ROUTED_UP_PRODUCT_STRIDE_1 \
            : 0ul; \
        const projection_epilogue _ru_base = projection_gathered(projection_activated(ROUTED_ACT, \
                out_offset(ROUTED_UP_PRODUCT, _ru_prod), 0ul, ROUTED_UP_PRODUCT_STRIDE_2, \
                int(SEISMIC_PARAM_ACTIVATION)), _ru_outputs); \
        if (slab_source_none(_ru_src)) { \
            routed_zero_features(_ru_base, _ru_count, _ru_tile * _ru_rpt, _ru_rpt, uint(SEISMIC_DIM_F)); \
            break; \
        } \
        const projection_epilogue _ru_out = projection_scaled_routed(_ru_base, \
            SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0, SEISMIC_DIM_UR, \
            SEISMIC_UP_SCALE_STRIDE_1, _ru_expert, \
            0ul, 0ul, 0ul, 0ul, 0ul, 0ul); \
        const uint _ru_bytes = ELEMENT_BYTES(ROUTED_ACT); \
        const uint64_t _ru_own = _ru_rows == 0ul ? _ru_m * SEISMIC_NORMALIZED_STRIDE_0 * uint64_t(_ru_bytes) : 0ul; \
        const projection_prologue _ru_x = projection_operands(projection_plain(ROUTED_ACT, \
            SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED) + _ru_own, SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, _ru_hidden, \
            _ru_rows), ROUTED_OPERANDS); \
        const projection_weights _ru_up = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP), \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP)), _ru_src, PACKETS_W0_STACKED_ROWS, _ru_hidden); \
        projection_gemv(PACKETS_W0, PACKETS_W0, false, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES, (MAXM_ARG), false, false, \
            PROJECTION_NORM_NONE, _ru_x, _ru_out, _ru_up, _ru_up, _ru_count, uint(SEISMIC_DIM_F), _ru_hidden, _ru_tile); \
    } while (false)

// Compact worklist entry `gl_WorkGroupID.y`'s GEMV over its record's rows
// (dispatched indirectly over only the active unique `(expert, source)` groups),
// at compile-time activation-row bound `MAXM`. Expanded via macro so `MAXM`
// stays a literal and the slice-loop `barrier()` stays in the entry function
// on drivers with `inline_calls = false` (`AMD_PROPRIETARY` LLPC, #500, #716).
#define ROUTED_UP_GATHERED_BOUNDED(MAXM)                                                                               \
    do {                                                                                                               \
        const routed_work_entry entry =                                                                                \
            routed_worklist_entry(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST), gl_WorkGroupID.y);                     \
        const uint rows_per_tile = SEISMIC_SUBGROUPS * SEISMIC_TUNE_ROWS * (32u / SEISMIC_TUNE_LANES);                 \
        const uint tile = gl_WorkGroupID.x;                                                                            \
        const uint hidden = uint(SEISMIC_DIM_H);                                                                       \
        const uint64_t expert = uint64_t(entry.expert);                                                                \
        const projection_epilogue base_out = projection_gathered(projection_activated(ROUTED_ACT,                      \
                ROUTED_UP_PRODUCT, 0ul, ROUTED_UP_PRODUCT_STRIDE_2,                                                    \
                int(SEISMIC_PARAM_ACTIVATION)), entry.outputs);                                                        \
        if (slab_source_none(entry.source)) {                                                                          \
            routed_zero_features(base_out, entry.count, tile * rows_per_tile, rows_per_tile, uint(SEISMIC_DIM_F));     \
            break;                                                                                                     \
        }                                                                                                              \
        const projection_epilogue out_ = projection_scaled_routed(base_out,                                            \
            SEISMIC_PTR(SEISMIC_BUFFER_UP_SCALE), SEISMIC_DIM_US, SEISMIC_UP_SCALE_STRIDE_0, SEISMIC_DIM_UR,           \
            SEISMIC_UP_SCALE_STRIDE_1, expert,                                                                         \
            0ul, 0ul, 0ul, 0ul, 0ul, 0ul);                                                                             \
        const projection_prologue x = projection_operands(projection_plain(ROUTED_ACT,                                 \
            SEISMIC_PTR(SEISMIC_BUFFER_NORMALIZED), SEISMIC_NORMALIZED_STRIDE_0, SEISMIC_NORMALIZED_STRIDE_1, hidden,  \
            entry.rows), ROUTED_OPERANDS);                                                                             \
        const projection_weights up = routed_expert_matrix(slab_experts(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_UP),         \
            SEISMIC_PTR(SEISMIC_BUFFER_TIER_UP)), entry.source, PACKETS_W0_STACKED_ROWS, hidden);                      \
        for (uint row_base = 0u; row_base < entry.count; row_base += (MAXM)) {                                         \
            const uint slice_m = min((MAXM), entry.count - row_base);                                                  \
            projection_prologue slice_x = x;                                                                           \
            projection_epilogue slice_out = out_;                                                                      \
            if (row_base != 0u) {                                                                                      \
                slice_x.rows += uint64_t(row_base) * 4ul;                                                              \
                slice_out.outputs += uint64_t(row_base) * 4ul;                                                         \
            }                                                                                                          \
            projection_gemv(PACKETS_W0, PACKETS_W0, false, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES, (MAXM), false,       \
                false, PROJECTION_NORM_NONE, slice_x, slice_out, up, up, slice_m, uint(SEISMIC_DIM_F), hidden, tile);  \
            if (row_base + (MAXM) < entry.count)                                                                       \
                barrier();                                                                                             \
        }                                                                                                              \
    } while (false)
