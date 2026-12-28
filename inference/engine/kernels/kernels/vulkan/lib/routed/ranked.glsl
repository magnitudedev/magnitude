// How every expert selection holds and orders its experts (`rank_experts`,
// functions.seismic): `route_rank_at` (also the hints) and `routed_select`
// (select.glsl). The counterpart of `metal/lib/routed/ranked.h`,
// `cuda/lib/routed/ranked.cuh` and `cpu/lib/routed/ranked.rs`.
//   selection_candidates: lane `lane` of a subgroup holds experts
//     lane + 32 i, ceil(E / 32) registers; when E is not a multiple of 32,
//     lanes at or past E % 32 hold one fewer, and their last register is an
//     excluded entry (ranked -inf, expert -1, as a taken one).
//   selection_ranked: a NaN as -inf. A bit test, which no math mode folds.
//   selection_precedes: descending ranked value, ties to the higher expert
//     index. Over ranked values it is a total order, so every rank names an
//     expert whatever a row holds, and an excluded entry precedes nothing.
#include "../core/reduce.glsl"

// The experts lane `lane` holds of `experts`: ceil(E / 32) on the first
// E % 32 lanes, E / 32 on the others (a constant, E / 32, when 32 divides a
// constant E).
uint selection_candidates(const uint experts, const uint lane) {
    return experts / 32u + ((experts % 32u) != 0u && lane < experts % 32u ? 1u : 0u);
}

float selection_ranked(float value) {
    return (floatBitsToUint(value) & 0x7fffffffu) > 0x7f800000u ? -uintBitsToFloat(0x7f800000u) : value;
}

// `candidate` and `best_candidate` are 1-based unsigned expert indices (0u for
// none/excluded, expert + 1u for a live expert). Pure unsigned comparison
// avoids a Mesa 23.2.1 RADV/NIR miscompilation where signed `int(lane) > -1`
// on `gl_SubgroupInvocationID` evaluates to false.
bool selection_precedes(float value, uint candidate, float best, uint best_candidate) {
    return value > best || (value == best && candidate > best_candidate);
}

// Where a selection's keys go (`SELECTION_KEY(row, expert, key)`, each held
// expert's ranked value, before its rounds): nowhere, unless its entry
// defines it before including this file (a recording load's streamed route,
// `streamed.glsl`).
#ifndef SELECTION_KEY
#define SELECTION_KEY(row, expert, key)
#endif

#define ROUTE_EXCLUDED uintBitsToFloat(0x7fc00000u)

// Register-only vector containers for expert ranking (up to 32 experts/lane =
// 1024 experts, and K <= 16 selected slots). Stored as `vec4`/`ivec4` structs
// rather than `Function`-class arrays so Windows `AMD_PROPRIETARY` LLPC
// (`inline_calls = false`) never sees a dynamic `OpAccessChain` into a
// `Function` array (#500, #716) and loops stay rolled and compact (#469, #473).
#if defined(SEISMIC_STATIC_E) && ((SEISMIC_STATIC_E + 31) / 32) > 32
#error "ranked_f32 holds at most 32 experts per lane (E <= 1024)"
#endif
struct ranked_f32 {
    vec4 v0, v1, v2, v3;
    vec4 v4, v5, v6, v7;
};

ranked_f32 ranked_f32_zero() {
    return ranked_f32(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

#if !defined(SEISMIC_STATIC_K) || SEISMIC_STATIC_K <= 16
struct ranked_f16 {
    vec4 v0, v1, v2, v3;
};

struct ranked_i16 {
    ivec4 v0, v1, v2, v3;
};

ranked_f16 ranked_f16_zero() {
    return ranked_f16(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

ranked_i16 ranked_i16_zero() {
    return ranked_i16(ivec4(0), ivec4(0), ivec4(0), ivec4(0));
}
#elif SEISMIC_STATIC_K <= 32
struct ranked_f16 {
    vec4 v0, v1, v2, v3, v4, v5, v6, v7;
};

struct ranked_i16 {
    ivec4 v0, v1, v2, v3, v4, v5, v6, v7;
};

ranked_f16 ranked_f16_zero() {
    return ranked_f16(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

ranked_i16 ranked_i16_zero() {
    return ranked_i16(ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0));
}
#elif SEISMIC_STATIC_K <= 64
struct ranked_f16 {
    vec4 v0, v1, v2, v3, v4, v5, v6, v7;
    vec4 v8, v9, v10, v11, v12, v13, v14, v15;
};

struct ranked_i16 {
    ivec4 v0, v1, v2, v3, v4, v5, v6, v7;
    ivec4 v8, v9, v10, v11, v12, v13, v14, v15;
};

ranked_f16 ranked_f16_zero() {
    return ranked_f16(
        vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0),
        vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

ranked_i16 ranked_i16_zero() {
    return ranked_i16(
        ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0),
        ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0), ivec4(0));
}
#else
struct ranked_f16 {
    float v[SEISMIC_STATIC_K];
};

struct ranked_i16 {
    int v[SEISMIC_STATIC_K];
};

ranked_f16 ranked_f16_zero() {
    ranked_f16 r;
    for (uint i = 0u; i < uint(SEISMIC_STATIC_K); ++i) r.v[i] = 0.0;
    return r;
}

ranked_i16 ranked_i16_zero() {
    ranked_i16 r;
    for (uint i = 0u; i < uint(SEISMIC_STATIC_K); ++i) r.v[i] = 0;
    return r;
}
#endif

float ranked_v4_get(vec4 v, uint i) {
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

void ranked_v4_set(inout vec4 v, uint i, float x) {
    if (i == 0u) v.x = x; else if (i == 1u) v.y = x; else if (i == 2u) v.z = x; else v.w = x;
}

int ranked_iv4_get(ivec4 v, uint i) {
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

void ranked_iv4_set(inout ivec4 v, uint i, int x) {
    if (i == 0u) v.x = x; else if (i == 1u) v.y = x; else if (i == 2u) v.z = x; else v.w = x;
}

float ranked_f32_get(ranked_f32 a, uint i) {
    const uint g = i >> 2u;
    const vec4 v = g < 4u
        ? (g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3)))
        : (g == 4u ? a.v4 : (g == 5u ? a.v5 : (g == 6u ? a.v6 : a.v7)));
    return ranked_v4_get(v, i & 3u);
}

void ranked_f32_set(inout ranked_f32 a, uint i, float x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g < 4u) {
        if (g == 0u) ranked_v4_set(a.v0, k, x);
        else if (g == 1u) ranked_v4_set(a.v1, k, x);
        else if (g == 2u) ranked_v4_set(a.v2, k, x);
        else ranked_v4_set(a.v3, k, x);
    } else {
        if (g == 4u) ranked_v4_set(a.v4, k, x);
        else if (g == 5u) ranked_v4_set(a.v5, k, x);
        else if (g == 6u) ranked_v4_set(a.v6, k, x);
        else ranked_v4_set(a.v7, k, x);
    }
}

#if !defined(SEISMIC_STATIC_K) || SEISMIC_STATIC_K <= 16
float ranked_f16_get(ranked_f16 a, uint i) {
    const uint g = i >> 2u;
    const vec4 v = g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3));
    return ranked_v4_get(v, i & 3u);
}

void ranked_f16_set(inout ranked_f16 a, uint i, float x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g == 0u) ranked_v4_set(a.v0, k, x);
    else if (g == 1u) ranked_v4_set(a.v1, k, x);
    else if (g == 2u) ranked_v4_set(a.v2, k, x);
    else ranked_v4_set(a.v3, k, x);
}

int ranked_i16_get(ranked_i16 a, uint i) {
    const uint g = i >> 2u;
    const ivec4 v = g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3));
    return ranked_iv4_get(v, i & 3u);
}

void ranked_i16_set(inout ranked_i16 a, uint i, int x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g == 0u) ranked_iv4_set(a.v0, k, x);
    else if (g == 1u) ranked_iv4_set(a.v1, k, x);
    else if (g == 2u) ranked_iv4_set(a.v2, k, x);
    else ranked_iv4_set(a.v3, k, x);
}
#elif SEISMIC_STATIC_K <= 32
float ranked_f16_get(ranked_f16 a, uint i) {
    const uint g = i >> 2u;
    const vec4 v = g < 4u
        ? (g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3)))
        : (g == 4u ? a.v4 : (g == 5u ? a.v5 : (g == 6u ? a.v6 : a.v7)));
    return ranked_v4_get(v, i & 3u);
}

void ranked_f16_set(inout ranked_f16 a, uint i, float x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g < 4u) {
        if (g == 0u) ranked_v4_set(a.v0, k, x);
        else if (g == 1u) ranked_v4_set(a.v1, k, x);
        else if (g == 2u) ranked_v4_set(a.v2, k, x);
        else ranked_v4_set(a.v3, k, x);
    } else {
        if (g == 4u) ranked_v4_set(a.v4, k, x);
        else if (g == 5u) ranked_v4_set(a.v5, k, x);
        else if (g == 6u) ranked_v4_set(a.v6, k, x);
        else ranked_v4_set(a.v7, k, x);
    }
}

int ranked_i16_get(ranked_i16 a, uint i) {
    const uint g = i >> 2u;
    const ivec4 v = g < 4u
        ? (g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3)))
        : (g == 4u ? a.v4 : (g == 5u ? a.v5 : (g == 6u ? a.v6 : a.v7)));
    return ranked_iv4_get(v, i & 3u);
}

void ranked_i16_set(inout ranked_i16 a, uint i, int x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g < 4u) {
        if (g == 0u) ranked_iv4_set(a.v0, k, x);
        else if (g == 1u) ranked_iv4_set(a.v1, k, x);
        else if (g == 2u) ranked_iv4_set(a.v2, k, x);
        else ranked_iv4_set(a.v3, k, x);
    } else {
        if (g == 4u) ranked_iv4_set(a.v4, k, x);
        else if (g == 5u) ranked_iv4_set(a.v5, k, x);
        else if (g == 6u) ranked_iv4_set(a.v6, k, x);
        else ranked_iv4_set(a.v7, k, x);
    }
}
#elif SEISMIC_STATIC_K <= 64
float ranked_f16_get(ranked_f16 a, uint i) {
    const uint g = i >> 2u;
    vec4 v;
    if (g < 8u) {
        v = g < 4u
            ? (g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3)))
            : (g == 4u ? a.v4 : (g == 5u ? a.v5 : (g == 6u ? a.v6 : a.v7)));
    } else {
        v = g < 12u
            ? (g == 8u ? a.v8 : (g == 9u ? a.v9 : (g == 10u ? a.v10 : a.v11)))
            : (g == 12u ? a.v12 : (g == 13u ? a.v13 : (g == 14u ? a.v14 : a.v15)));
    }
    return ranked_v4_get(v, i & 3u);
}

void ranked_f16_set(inout ranked_f16 a, uint i, float x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g < 8u) {
        if (g < 4u) {
            if (g == 0u) ranked_v4_set(a.v0, k, x);
            else if (g == 1u) ranked_v4_set(a.v1, k, x);
            else if (g == 2u) ranked_v4_set(a.v2, k, x);
            else ranked_v4_set(a.v3, k, x);
        } else {
            if (g == 4u) ranked_v4_set(a.v4, k, x);
            else if (g == 5u) ranked_v4_set(a.v5, k, x);
            else if (g == 6u) ranked_v4_set(a.v6, k, x);
            else ranked_v4_set(a.v7, k, x);
        }
    } else {
        if (g < 12u) {
            if (g == 8u) ranked_v4_set(a.v8, k, x);
            else if (g == 9u) ranked_v4_set(a.v9, k, x);
            else if (g == 10u) ranked_v4_set(a.v10, k, x);
            else ranked_v4_set(a.v11, k, x);
        } else {
            if (g == 12u) ranked_v4_set(a.v12, k, x);
            else if (g == 13u) ranked_v4_set(a.v13, k, x);
            else if (g == 14u) ranked_v4_set(a.v14, k, x);
            else ranked_v4_set(a.v15, k, x);
        }
    }
}

int ranked_i16_get(ranked_i16 a, uint i) {
    const uint g = i >> 2u;
    ivec4 v;
    if (g < 8u) {
        v = g < 4u
            ? (g == 0u ? a.v0 : (g == 1u ? a.v1 : (g == 2u ? a.v2 : a.v3)))
            : (g == 4u ? a.v4 : (g == 5u ? a.v5 : (g == 6u ? a.v6 : a.v7)));
    } else {
        v = g < 12u
            ? (g == 8u ? a.v8 : (g == 9u ? a.v9 : (g == 10u ? a.v10 : a.v11)))
            : (g == 12u ? a.v12 : (g == 13u ? a.v13 : (g == 14u ? a.v14 : a.v15)));
    }
    return ranked_iv4_get(v, i & 3u);
}

void ranked_i16_set(inout ranked_i16 a, uint i, int x) {
    const uint g = i >> 2u;
    const uint k = i & 3u;
    if (g < 8u) {
        if (g < 4u) {
            if (g == 0u) ranked_iv4_set(a.v0, k, x);
            else if (g == 1u) ranked_iv4_set(a.v1, k, x);
            else if (g == 2u) ranked_iv4_set(a.v2, k, x);
            else ranked_iv4_set(a.v3, k, x);
        } else {
            if (g == 4u) ranked_iv4_set(a.v4, k, x);
            else if (g == 5u) ranked_iv4_set(a.v5, k, x);
            else if (g == 6u) ranked_iv4_set(a.v6, k, x);
            else ranked_iv4_set(a.v7, k, x);
        }
    } else {
        if (g < 12u) {
            if (g == 8u) ranked_iv4_set(a.v8, k, x);
            else if (g == 9u) ranked_iv4_set(a.v9, k, x);
            else if (g == 10u) ranked_iv4_set(a.v10, k, x);
            else ranked_iv4_set(a.v11, k, x);
        } else {
            if (g == 12u) ranked_iv4_set(a.v12, k, x);
            else if (g == 13u) ranked_iv4_set(a.v13, k, x);
            else if (g == 14u) ranked_iv4_set(a.v14, k, x);
            else ranked_iv4_set(a.v15, k, x);
        }
    }
}
#else
float ranked_f16_get(ranked_f16 a, uint i) { return a.v[i]; }
void ranked_f16_set(inout ranked_f16 a, uint i, float x) { a.v[i] = x; }
int ranked_i16_get(ranked_i16 a, uint i) { return a.v[i]; }
void ranked_i16_set(inout ranked_i16 a, uint i, int x) { a.v[i] = x; }
#endif

#define ROUTE_RANK_AT_INLINE(LOGITS_BASE, ROW, CHOSEN, WINNERS) \
    do { \
        const uint64_t _rra_logits = (LOGITS_BASE); \
        const uint64_t _rra_row = (ROW); \
        const uint _rra_lane = SEISMIC_LANE; \
        const uint _rra_held = selection_candidates(ROUTE_E, _rra_lane); \
        ranked_f32 _rra_prob = ranked_f32_zero(); \
        float _rra_max = -uintBitsToFloat(0x7f800000u); \
        for (uint _rra_i = 0u; _rra_i < ROUTE_PER_LANE; ++_rra_i) { \
            const float _rra_v = _rra_i < _rra_held \
                ? element_f32_at(_rra_logits + (_rra_row * uint64_t(ROUTE_STRIDE) + uint64_t(_rra_lane + 32u * _rra_i)) * 4ul) \
                : -uintBitsToFloat(0x7f800000u); \
            ranked_f32_set(_rra_prob, _rra_i, _rra_v); \
            _rra_max = max(_rra_max, _rra_v); \
        } \
        _rra_max = seismic_subgroup_max(_rra_max); \
        float _rra_total = 0.0; \
        for (uint _rra_i = 0u; _rra_i < ROUTE_PER_LANE; ++_rra_i) { \
            if (_rra_i < _rra_held) { \
                const float _rra_e = exp(ranked_f32_get(_rra_prob, _rra_i) - _rra_max); \
                ranked_f32_set(_rra_prob, _rra_i, _rra_e); \
                _rra_total += _rra_e; \
            } \
        } \
        REDUCE_SUBGROUP_SUM_F32_INLINE(_rra_total, _rra_total); \
        for (uint _rra_i = 0u; _rra_i < ROUTE_PER_LANE; ++_rra_i) { \
            const float _rra_p = _rra_i < _rra_held \
                ? selection_ranked(seismic_div_rn(ranked_f32_get(_rra_prob, _rra_i), _rra_total)) \
                : ROUTE_EXCLUDED; \
            ranked_f32_set(_rra_prob, _rra_i, _rra_p); \
        } \
        for (uint _rra_i = 0u; _rra_i < ROUTE_PER_LANE; ++_rra_i) \
            if (_rra_i < _rra_held) \
                SELECTION_KEY(_rra_row, _rra_lane + 32u * _rra_i, ranked_f32_get(_rra_prob, _rra_i)); \
        float _rra_best = -uintBitsToFloat(0x7f800000u); \
        uint _rra_best_c = 0u; \
        for (uint _rra_i = 0u; _rra_i < ROUTE_PER_LANE; ++_rra_i) { \
            const uint _rra_c = _rra_lane + 32u * _rra_i + 1u; \
            const float _rra_p = ranked_f32_get(_rra_prob, _rra_i); \
            if (selection_precedes(_rra_p, _rra_c, _rra_best, _rra_best_c)) { \
                _rra_best = _rra_p; \
                _rra_best_c = _rra_c; \
            } \
        } \
        CHOSEN = ranked_f16_zero(); \
        WINNERS = ranked_i16_zero(); \
        for (uint _rra_rank = 0u; _rra_rank < ROUTE_K; ++_rra_rank) { \
            float _rra_wp; \
            int _rra_winner; \
            REDUCE_ARGMAX_INLINE(_rra_best, int(_rra_best_c) - 1, REDUCE_HIGHER_INDEX, _rra_wp, _rra_winner); \
            const uint _rra_winner_c = uint(_rra_winner + 1); \
            ranked_f16_set(CHOSEN, _rra_rank, _rra_wp); \
            ranked_i16_set(WINNERS, _rra_rank, _rra_winner); \
            if (_rra_rank + 1u < ROUTE_K && _rra_best_c == _rra_winner_c) { \
                _rra_best = -uintBitsToFloat(0x7f800000u); \
                _rra_best_c = 0u; \
                for (uint _rra_i = 0u; _rra_i < ROUTE_PER_LANE; ++_rra_i) { \
                    const uint _rra_c = _rra_lane + 32u * _rra_i + 1u; \
                    if (_rra_c == _rra_winner_c) { \
                        ranked_f32_set(_rra_prob, _rra_i, ROUTE_EXCLUDED); \
                    } else { \
                        const float _rra_p = ranked_f32_get(_rra_prob, _rra_i); \
                        if (selection_precedes(_rra_p, _rra_c, _rra_best, _rra_best_c)) { \
                            _rra_best = _rra_p; \
                            _rra_best_c = _rra_c; \
                        } \
                    } \
                } \
            } \
        } \
    } while (false)

#define ROUTE_DEFINE_RANK_AT
