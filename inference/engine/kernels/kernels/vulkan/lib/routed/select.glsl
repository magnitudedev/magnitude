// Expert ranking at a router's exact SELECT_P width. Instantiated with
// SELECT_FN for current selection and next-layer hints.
// Lane l owns experts l + 32 i; only its `held` entries contribute to
// softmax's reduction. Excluded and already-chosen slots hold a quiet NaN
// (`SELECT_EXCLUDED`), which `selection_precedes` never picks. Top-K keeps
// each lane's best remaining candidate `(head_r, head_s, head_e)` seeded by
// one linear scan of its SELECT_P slots, then runs SELECT_K subgroup argmax
// rounds over the 32 lane heads (descending score, ties to the higher expert
// index); on each round before the last, only the winning lane marks its
// winning slot `SELECT_EXCLUDED` and re-scans its SELECT_P slots for the next
// head. Because each slot stays at `lane + 32u * i`, no `expert[SELECT_P]`
// array is stored.
// Scores use the bounded-error exponential from precise.glsl. Selection
// bias affects ranking only; normalization uses unbiased selected scores.
#define SELECT_SOFTMAX 0
#define SELECT_SIGMOID 1
#define SELECT_SQRT_SOFTPLUS 2
#define SELECT_SIGMOID_LOGIT_BIAS 3
#define SELECT_NONE 0
#define SELECT_SUM 1
#define SELECT_SUM_PLUS_EPSILON 2
#define SELECT_CLAMPED_SUM 3
#define SELECT_EXCLUDED uintBitsToFloat(0x7fc00000u)

#define SELECT_DEFINE_NORMALIZED \
float SELECT_FN(select_normalized)(const int normalization, float weight, float denominator, float epsilon) { \
    if (normalization == SELECT_SUM) \
        return seismic_div_rn(weight, denominator); \
    if (normalization == SELECT_SUM_PLUS_EPSILON) \
        return seismic_div_rn(weight, denominator + epsilon); \
    if (normalization == SELECT_CLAMPED_SUM) \
        return seismic_div_rn(weight, max(denominator, epsilon)); \
    return weight; \
}

#define SELECT_RANK_AT_INLINE(LOGITS_BASE, BIAS_BASE, BIAS_STRIDE, SCORE_FN, ROW) \
    do { \
        const uint64_t _sra_logits = (LOGITS_BASE); \
        const uint64_t _sra_bias = (BIAS_BASE); \
        const uint64_t _sra_bias_s = (BIAS_STRIDE); \
        const int _sra_fn = (SCORE_FN); \
        const uint64_t _sra_row = (ROW); \
        const uint _sra_lane = SEISMIC_LANE; \
        const uint _sra_held = selection_candidates(SELECT_E, _sra_lane); \
        ranked_f32 _sra_score = ranked_f32_zero(), _sra_ranked = ranked_f32_zero(); \
        for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) { \
            const float _sra_v = _sra_i < _sra_held \
                ? element_f32_at(_sra_logits + (_sra_row * uint64_t(SELECT_E) + uint64_t(_sra_lane + 32u * _sra_i)) * 4ul) \
                : 0.0; \
            ranked_f32_set(_sra_score, _sra_i, _sra_v); \
            ranked_f32_set(_sra_ranked, _sra_i, _sra_v); \
        } \
        if (_sra_fn == SELECT_SOFTMAX) { \
            float _sra_max = -uintBitsToFloat(0x7f800000u); \
            for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) \
                if (_sra_i < _sra_held) _sra_max = max(_sra_max, ranked_f32_get(_sra_score, _sra_i)); \
            _sra_max = seismic_subgroup_max(_sra_max); \
            float _sra_total = 0.0; \
            for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) { \
                if (_sra_i < _sra_held) { \
                    const float _sra_e = precise_exp(ranked_f32_get(_sra_score, _sra_i) - _sra_max); \
                    ranked_f32_set(_sra_score, _sra_i, _sra_e); \
                    _sra_total += _sra_e; \
                } \
            } \
            REDUCE_SUBGROUP_SUM_F32_INLINE(_sra_total, _sra_total); \
            for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) \
                ranked_f32_set(_sra_score, _sra_i, seismic_div_rn(ranked_f32_get(_sra_score, _sra_i), _sra_total)); \
        } else if (_sra_fn == SELECT_SIGMOID || _sra_fn == SELECT_SIGMOID_LOGIT_BIAS) { \
            for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) \
                ranked_f32_set(_sra_score, _sra_i, seismic_div_rn(1.0, 1.0 + precise_exp(-ranked_f32_get(_sra_score, _sra_i)))); \
        } else { \
            for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) { \
                const float _sra_v = ranked_f32_get(_sra_score, _sra_i); \
                ranked_f32_set(_sra_score, _sra_i, sqrt(max(_sra_v, 0.0) + log(1.0 + precise_exp(-abs(_sra_v))))); \
            } \
        } \
        for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) { \
            const float _sra_kb = _sra_fn == SELECT_SIGMOID_LOGIT_BIAS ? ranked_f32_get(_sra_ranked, _sra_i) : ranked_f32_get(_sra_score, _sra_i); \
            const float _sra_rv = _sra_i < _sra_held \
                ? selection_ranked(_sra_kb + element_f32_at(_sra_bias + uint64_t(_sra_lane + 32u * _sra_i) * _sra_bias_s * 4ul)) \
                : SELECT_EXCLUDED; \
            ranked_f32_set(_sra_ranked, _sra_i, _sra_rv); \
        } \
        for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) \
            if (_sra_i < _sra_held) \
                SELECTION_KEY(_sra_row, _sra_lane + 32u * _sra_i, ranked_f32_get(_sra_ranked, _sra_i)); \
        float _sra_head_r = -uintBitsToFloat(0x7f800000u); \
        float _sra_head_s = 0.0; \
        uint _sra_head_c = 0u; \
        for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) { \
            const uint _sra_c = _sra_lane + 32u * _sra_i + 1u; \
            const float _sra_rv = ranked_f32_get(_sra_ranked, _sra_i); \
            if (selection_precedes(_sra_rv, _sra_c, _sra_head_r, _sra_head_c)) { \
                _sra_head_r = _sra_rv; \
                _sra_head_s = ranked_f32_get(_sra_score, _sra_i); \
                _sra_head_c = _sra_c; \
            } \
        } \
        _sra_chosen = ranked_f16_zero(); \
        _sra_winners = ranked_i16_zero(); \
        for (uint _sra_rank = 0u; _sra_rank < SELECT_K; ++_sra_rank) { \
            float _sra_best; \
            int _sra_winner; \
            REDUCE_ARGMAX_INLINE(_sra_head_r, int(_sra_head_c) - 1, REDUCE_HIGHER_INDEX, _sra_best, _sra_winner); \
            const uint _sra_winner_c = uint(_sra_winner + 1); \
            const float _sra_ws = seismic_shuffle(_sra_head_s, uint(_sra_winner) % 32u); \
            if (_sra_rank + 1u < SELECT_K && _sra_head_c == _sra_winner_c) { \
                _sra_head_r = -uintBitsToFloat(0x7f800000u); \
                _sra_head_s = 0.0; \
                _sra_head_c = 0u; \
                for (uint _sra_i = 0u; _sra_i < SELECT_P; ++_sra_i) { \
                    const uint _sra_c = _sra_lane + 32u * _sra_i + 1u; \
                    if (_sra_c == _sra_winner_c) { \
                        ranked_f32_set(_sra_ranked, _sra_i, SELECT_EXCLUDED); \
                    } else { \
                        const float _sra_rv = ranked_f32_get(_sra_ranked, _sra_i); \
                        if (selection_precedes(_sra_rv, _sra_c, _sra_head_r, _sra_head_c)) { \
                            _sra_head_r = _sra_rv; \
                            _sra_head_s = ranked_f32_get(_sra_score, _sra_i); \
                            _sra_head_c = _sra_c; \
                        } \
                    } \
                } \
            } \
            ranked_f16_set(_sra_chosen, SELECT_K - 1u - _sra_rank, _sra_ws); \
            ranked_i16_set(_sra_winners, SELECT_K - 1u - _sra_rank, _sra_winner); \
        } \
    } while (false)

#define SELECT_RANKING \
SELECT_DEFINE_NORMALIZED
