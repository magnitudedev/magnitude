// Output selection of the `routed_route` contract, shared by `routed_route`,
// `routed_route_shared` and `routed_route_streamed`. Projection of the router
// and shared-expert gate rows is the `dense` projection operator's
// (`lib/projection/ordered.glsl`). Before including, the entry defines ROUTE_E
// (expert count) and ROUTE_STRIDE (logits row stride: E + 1).
#include "ranked.glsl"

#define ROUTE_K uint(SEISMIC_DIM_K)
#define ROUTE_PER_LANE ((ROUTE_E + 31u) / 32u)
ROUTE_DEFINE_RANK_AT

// Row `ROW`'s selection; a subgroup not `LIVE` ranks it without storing
// (its 64-lane partner's row is live). Expanded via macro directly inside
// entry functions so all subgroup ops and `chosen`/`winners` accesses stay
// statically indexed inside the entry body on drivers with
// `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issues #500, #716).
#ifdef STREAMING_ROUTES_GROUPED
#define ROUTE_MAYBE_GROUP_ROUTE(ROW_V, SLOT_V, WINNER_V) routed_group_route((ROW_V), (SLOT_V), (WINNER_V))
#else
#define ROUTE_MAYBE_GROUP_ROUTE(ROW_V, SLOT_V, WINNER_V)
#endif

#define ROUTE_SELECT_ROW(LOGITS_BASE, ROW, LIVE) \
    do { \
        const uint64_t _rsr_logits = (LOGITS_BASE); \
        const uint64_t _rsr_row = (ROW); \
        const bool _rsr_live = (LIVE); \
        const uint _rsr_lane = SEISMIC_LANE; \
        const uint64_t _rsr_routes = SEISMIC_PTR(SEISMIC_BUFFER_ROUTES); \
        const Out _rsr_scores = SEISMIC_OUT_SCORES; \
        ranked_f16 _rra_chosen; \
        ranked_i16 _rra_winners; \
        ROUTE_RANK_AT_INLINE(_rsr_logits, _rsr_row, _rra_chosen, _rra_winners); \
        if (_rsr_live && _rsr_lane == 0u) { \
            for (uint _rsr_slot = 0u; _rsr_slot < ROUTE_K; ++_rsr_slot) { \
                const int _rsr_w = ranked_i16_get(_rra_winners, ROUTE_K - 1u - _rsr_slot); \
                element_i32_put(_rsr_routes + (_rsr_row * SEISMIC_ROUTES_STRIDE_0 + uint64_t(_rsr_slot) * SEISMIC_ROUTES_STRIDE_1) * 4ul, _rsr_w); \
                ROUTE_MAYBE_GROUP_ROUTE(_rsr_row, _rsr_slot, _rsr_w); \
            } \
        } \
        float _rsr_denom = 0.0; \
        if (SEISMIC_PARAM_NORMALIZE != 0ul) { \
            for (uint _rsr_slot = 0u; _rsr_slot < ROUTE_K; ++_rsr_slot) \
                _rsr_denom += ranked_f16_get(_rra_chosen, ROUTE_K - 1u - _rsr_slot); \
        } \
        if (_rsr_live && _rsr_lane == 0u) { \
            for (uint _rsr_slot = 0u; _rsr_slot < ROUTE_K; ++_rsr_slot) { \
                const uint _rsr_rank = ROUTE_K - 1u - _rsr_slot; \
                const float _rsr_ch = ranked_f16_get(_rra_chosen, _rsr_rank); \
                float _rsr_score = SEISMIC_PARAM_NORMALIZE != 0ul ? seismic_div_rn(_rsr_ch, _rsr_denom) : _rsr_ch; \
                if (SEISMIC_DIM_ES != 0ul) \
                    _rsr_score = seismic_mul_rn(_rsr_score, element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_SCALE) \
                        + uint64_t(ranked_i16_get(_rra_winners, _rsr_rank)) * SEISMIC_EXPERT_SCALE_STRIDE_0 * 4ul)); \
                out_put(_rsr_scores, _rsr_row * SEISMIC_SCORES_STRIDE_0 + uint64_t(_rsr_slot) * SEISMIC_SCORES_STRIDE_1, _rsr_score); \
            } \
            const float _rsr_gate_logit = element_f32_at(_rsr_logits + (_rsr_row * uint64_t(ROUTE_STRIDE) + uint64_t(ROUTE_E)) * 4ul); \
            out_put(SEISMIC_RESULT_1_OUT, _rsr_row * SEISMIC_RESULT_1_STRIDE_0, \
                seismic_div_rn(1.0, 1.0 + exp(-_rsr_gate_logit))); \
        } \
    } while (false)
