// Output selection of the `routed_select` contract, shared by `routed_select`
// and `routed_select_streamed`. Projection of the router rows is the `dense`
// projection operator's (`lib/projection/ordered.glsl`). Before including, the
// entry defines SELECT_E (expert count).
#include "../core/precise.glsl"
#include "ranked.glsl"

#define SELECT_K uint(SEISMIC_DIM_K)
#define SELECT_P ((SELECT_E + 31u) / 32u)
#define SELECT_FN(name) name
#include "select.glsl"
SELECT_RANKING

// Row `ROW`'s selection; a subgroup not `LIVE` ranks it without storing
// (its 64-lane partner's row is live). Expanded via macro directly inside
// entry functions so all subgroup ops and `chosen`/`winners` accesses stay
// statically indexed inside the entry body on drivers with
// `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issues #500, #716).
#ifdef STREAMING_ROUTES_GROUPED
#define SELECT_MAYBE_GROUP_ROUTE(ROW_V, SLOT_V, WINNER_V) routed_group_route((ROW_V), (SLOT_V), (WINNER_V))
#else
#define SELECT_MAYBE_GROUP_ROUTE(ROW_V, SLOT_V, WINNER_V)
#endif

#define SELECT_SELECT_ROW(LOGITS_BASE, ROW, LIVE) \
    do { \
        const uint64_t _ssr_logits = (LOGITS_BASE); \
        const uint64_t _ssr_row = (ROW); \
        const bool _ssr_live = (LIVE); \
        const uint _ssr_lane = SEISMIC_LANE; \
        ranked_f16 _sra_chosen; \
        ranked_i16 _sra_winners; \
        const bool _ssr_media = (SEISMIC_DIM_MB != 0ul) \
            && (element_i32_at(SEISMIC_PTR(SEISMIC_BUFFER_MEDIA_MASK) + _ssr_row * SEISMIC_MEDIA_MASK_STRIDE_0 * 4ul) != 0); \
        const uint64_t _ssr_bias = _ssr_media ? SEISMIC_PTR(SEISMIC_BUFFER_MEDIA_BIAS) : SEISMIC_PTR(SEISMIC_BUFFER_BIAS); \
        const uint64_t _ssr_bias_s = _ssr_media ? SEISMIC_MEDIA_BIAS_STRIDE_0 : SEISMIC_BIAS_STRIDE_0; \
        SELECT_RANK_AT_INLINE(_ssr_logits, _ssr_bias, _ssr_bias_s, int(SEISMIC_PARAM_SCORE), _ssr_row); \
        float _ssr_denom = 0.0; \
        for (uint _ssr_slot = 0u; _ssr_slot < SELECT_K; ++_ssr_slot) \
            _ssr_denom += ranked_f16_get(_sra_chosen, _ssr_slot); \
        if (_ssr_live && _ssr_lane == 0u) { \
            const int _ssr_norm = int(SEISMIC_PARAM_NORMALIZATION); \
            const float _ssr_scale = element_word_f32(SEISMIC_PARAM_SCALE); \
            const float _ssr_eps = element_word_f32(SEISMIC_PARAM_NORMALIZATION_EPSILON); \
            for (uint _ssr_slot = 0u; _ssr_slot < SELECT_K; ++_ssr_slot) { \
                const int _ssr_w = ranked_i16_get(_sra_winners, _ssr_slot); \
                float _ssr_weight = select_normalized(_ssr_norm, ranked_f16_get(_sra_chosen, _ssr_slot), _ssr_denom, _ssr_eps) * _ssr_scale; \
                if (SEISMIC_DIM_ES != 0ul) \
                    _ssr_weight = _ssr_weight * element_f32_at(SEISMIC_PTR(SEISMIC_BUFFER_EXPERT_SCALE) \
                        + uint64_t(_ssr_w) * SEISMIC_EXPERT_SCALE_STRIDE_0 * 4ul); \
                element_i32_put(SEISMIC_PTR(SEISMIC_BUFFER_ROUTES) \
                    + (_ssr_row * SEISMIC_ROUTES_STRIDE_0 + uint64_t(_ssr_slot) * SEISMIC_ROUTES_STRIDE_1) * 4ul, _ssr_w); \
                SELECT_MAYBE_GROUP_ROUTE(_ssr_row, _ssr_slot, _ssr_w); \
                out_put(SEISMIC_OUT_WEIGHTS, \
                    _ssr_row * SEISMIC_WEIGHTS_STRIDE_0 + uint64_t(_ssr_slot) * SEISMIC_WEIGHTS_STRIDE_1, _ssr_weight); \
            } \
        } \
    } while (false)
