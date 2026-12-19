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

#define ROUTE_DEFINE_RANK_AT \
void route_rank_at(uint64_t logits_base, uint64_t row, out float chosen[ROUTE_K], out int winners[ROUTE_K]) { \
    const uint lane = SEISMIC_LANE; \
    const uint held = selection_candidates(ROUTE_E, lane); \
    float probability[ROUTE_PER_LANE]; \
    float maximum = -uintBitsToFloat(0x7f800000u); \
    [[unroll]] for (uint i = 0u; i < ROUTE_PER_LANE; ++i) { \
        probability[i] = i < held \
            ? element_f32_at(logits_base + (row * uint64_t(ROUTE_STRIDE) + uint64_t(lane + 32u * i)) * 4ul) \
            : -uintBitsToFloat(0x7f800000u); \
        maximum = max(maximum, probability[i]); \
    } \
    maximum = seismic_subgroup_max(maximum); \
    float total = 0.0; \
    [[unroll]] for (uint i = 0u; i < ROUTE_PER_LANE; ++i) { \
        if (i < held) { \
            probability[i] = exp(probability[i] - maximum); \
            total += probability[i]; \
        } \
    } \
    total = seismic_subgroup_sum_f32(total); \
    [[unroll]] for (uint i = 0u; i < ROUTE_PER_LANE; ++i) \
        probability[i] = i < held ? selection_ranked(seismic_div_rn(probability[i], total)) : ROUTE_EXCLUDED; \
    [[unroll]] for (uint i = 0u; i < ROUTE_PER_LANE; ++i) \
        if (i < held) \
            SELECTION_KEY(row, lane + 32u * i, probability[i]); \
    float best = -uintBitsToFloat(0x7f800000u); \
    uint best_candidate = 0u; \
    [[unroll]] for (uint i = 0u; i < ROUTE_PER_LANE; ++i) { \
        const uint c = lane + 32u * i + 1u; \
        if (selection_precedes(probability[i], c, best, best_candidate)) { \
            best = probability[i]; \
            best_candidate = c; \
        } \
    } \
    [[unroll]] for (uint rank = 0u; rank < ROUTE_K; ++rank) { \
        float winner_probability; \
        const int winner = reduce_argmax(best, int(best_candidate) - 1, REDUCE_HIGHER_INDEX, winner_probability); \
        const uint winner_c = uint(winner + 1); \
        chosen[rank] = winner_probability; \
        winners[rank] = winner; \
        if (rank + 1u < ROUTE_K && best_candidate == winner_c) { \
            best = -uintBitsToFloat(0x7f800000u); \
            best_candidate = 0u; \
            [[unroll]] for (uint i = 0u; i < ROUTE_PER_LANE; ++i) { \
                const uint c = lane + 32u * i + 1u; \
                if (c == winner_c) \
                    probability[i] = ROUTE_EXCLUDED; \
                else if (selection_precedes(probability[i], c, best, best_candidate)) { \
                    best = probability[i]; \
                    best_candidate = c; \
                } \
            } \
        } \
    } \
}
