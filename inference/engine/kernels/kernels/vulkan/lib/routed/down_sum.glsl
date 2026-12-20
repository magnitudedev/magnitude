// The slot-order sum of the general routed feed-forward's decode combine,
// shared by `routed_down` (over its workgroup's projections, in each lane's
// scalar register) and `routed_down_sited` (over the published ones, with the
// CPU's answer): the counterpart of `metal/lib/routed/down_sum.h`. Channel
// n of row m is base + selected in R, `selected` accumulating weight *
// projection in slot order (`routed_down_term_weighted`), then the CPU's
// weighted sum of the row where it answered (ROUTED_SITED,
// `lib/routed/sited.glsl`), absent from `routed_down`. The includer includes
// `lib/core/activation.glsl` first.

// The base address of row m's weights (`weights[m, 0]`).
uint64_t routed_down_weight_row(const uint64_t m) {
    return SEISMIC_PTR(SEISMIC_BUFFER_WEIGHTS) + m * SEISMIC_WEIGHTS_STRIDE_0 * 4ul;
}

// One choice's weight at `weight_at`, loaded once per logical subgroup and
// broadcast to every lane. Inlined via macro so `seismic_shuffle` stays inside
// the entry function on drivers with `inline_calls = false` (`AMD_PROPRIETARY`
// LLPC, Issues #500, #716). Every lane of the logical subgroup executes it
// convergently.
#define ROUTED_DOWN_WEIGHT_SUBGROUP(weight_at_expr, out_weight)                                                        \
    float out_weight = 0.0;                                                                                            \
    do {                                                                                                               \
        if (SEISMIC_LANE == 0u)                                                                                        \
            out_weight = element_f32_at((weight_at_expr));                                                             \
        out_weight = seismic_shuffle(out_weight, 0u);                                                                  \
    } while (false)

// The sum `selected` with a choice's pre-loaded `weight` and A-rounded
// projection `projected` weighted in.
float routed_down_term_weighted(const float selected, const float weight, const float projected) {
    return seismic_fma_rn(weight, projected, selected);
}

// Channel n of row m's publication: base + `selected`, in R.
void routed_down_put(const uint64_t m, const uint64_t n, const float selected) {
    const float base = element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_BASE)
        + (m * SEISMIC_BASE_STRIDE_0 + n * SEISMIC_BASE_STRIDE_1) * 4ul);
    out_put(SEISMIC_RESULT_0_OUT,
        m * SEISMIC_RESULT_0_STRIDE_0 + n * SEISMIC_RESULT_0_STRIDE_1, base + selected);
}

#ifdef ROUTED_PROJECTED_BASE
#ifdef ROUTED_SITED
#define ROUTED_DOWN_APPLY_SITED(selected_var, answered_val, slot_val, m_val, n_val)                                    \
    (selected_var) = routed_sited((selected_var), (answered_val), (slot_val), (m_val), (n_val))
#else
#define ROUTED_DOWN_APPLY_SITED(selected_var, answered_val, slot_val, m_val, n_val) do {} while (false)
#endif

// Channel n of row m over the includer's published projections, in A (slot
// k at ROUTED_PROJECTED_INDEX(m, k, n) of ROUTED_PROJECTED_BASE), the CPU's
// answer `answered` of flight slot `slot`: invocation (n, m) of a workgroup
// of 256 channels of row m. Expanded via macro so `seismic_shuffle` stays
// directly in the entry function on drivers with `inline_calls = false`
// (`AMD_PROPRIETARY` LLPC, Issues #500, #716). Plain block (not `do/while`)
// so `_rdsc_live` never creates a lane-varying loop header around the shuffle.
#define ROUTED_DOWN_SUM_CHANNEL(answered_expr, slot_expr)                                                              \
    {                                                                                                                  \
        const bool _rdsc_answered = (answered_expr);                                                                   \
        const uint64_t _rdsc_slot = (slot_expr);                                                                       \
        const uint64_t _rdsc_m = gl_WorkGroupID.y;                                                                     \
        const uint64_t _rdsc_n = uint64_t(gl_WorkGroupID.x) * gl_WorkGroupSize.x + uint64_t(SEISMIC_THREAD);           \
        const bool _rdsc_live = _rdsc_n < SEISMIC_DIM_H;                                                               \
        const uint64_t _rdsc_weight_step = SEISMIC_WEIGHTS_STRIDE_1 * 4ul;                                             \
        uint64_t _rdsc_weight_at = routed_down_weight_row(_rdsc_m);                                                    \
        const uint64_t _rdsc_projected_base = ROUTED_PROJECTED_BASE;                                                   \
        const uint64_t _rdsc_projected_step = ROUTED_PROJECTED_INDEX(0ul, 1ul, 0ul);                                   \
        uint64_t _rdsc_projected_at = ROUTED_PROJECTED_INDEX(_rdsc_m, 0ul, _rdsc_n);                                   \
        float _rdsc_selected = 0.0;                                                                                    \
        for (uint _rdsc_k = 0u; _rdsc_k < uint(SEISMIC_DIM_K); ++_rdsc_k) {                                            \
            ROUTED_DOWN_WEIGHT_SUBGROUP(_rdsc_weight_at, _rdsc_weight);                                                \
            _rdsc_weight_at += _rdsc_weight_step;                                                                      \
            if (_rdsc_live) {                                                                                          \
                const float _rdsc_projected = element_at(ACTIVATION_A, _rdsc_projected_base, _rdsc_projected_at);      \
                _rdsc_selected = routed_down_term_weighted(_rdsc_selected, _rdsc_weight, _rdsc_projected);             \
                _rdsc_projected_at += _rdsc_projected_step;                                                            \
            }                                                                                                          \
        }                                                                                                              \
        if (_rdsc_live) {                                                                                              \
            ROUTED_DOWN_APPLY_SITED(_rdsc_selected, _rdsc_answered, _rdsc_slot, _rdsc_m, _rdsc_n);                     \
            routed_down_put(_rdsc_m, _rdsc_n, _rdsc_selected);                                                         \
        }                                                                                                              \
    }
#endif
