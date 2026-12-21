// Shared pieces of the attention family entries (`attention_decode`,
// `attention_prefill` and their K8/V4 forms): the per-head preparation
// (optional RMS norm and amplitude-scaled partial M-RoPE) held in one
// subgroup's registers, a row's span total and key location (subgroup
// cooperative), decode partition bounds, the online-softmax absorb, the
// fixed-order merge of partial states, the decode partition publication and
// gated merge, and the K/V append. The counterpart of
// `metal/lib/attention/attention.h`.
//
// Every dense operand is bound canonically (row-major, unit innermost
// stride), so rows are addressed from their logical offsets. Activations are
// the entry's element A (ACTIVATION_A); the head width W = 2P + S is a
// multiple of 32 and each of a subgroup's 32 lanes owns E = W / 32
// contiguous columns.
#define ATTENTION_W uint(2ul * SEISMIC_DIM_P + SEISMIC_DIM_S)
#define ATTENTION_E (ATTENTION_W / 32u)
#define ATTENTION_P uint(SEISMIC_DIM_P)
// A head row held by a subgroup is the lane row of the core head, rotary and
// rounding libraries.
#define LANE_E ATTENTION_E
#include "../core/activation.glsl"
#include "../core/reduce.glsl"
#include "../core/head.glsl"
#include "../core/rotary.glsl"
#include "../core/staging.glsl"
#include "../core/rounding.glsl"

// The rotated pairs: P of them over the leading columns, or the trailing ones
// (RT = 1, from S); half-split, or adjacent (RA = 1).
#define ATTENTION_ROTARY rotary_layout(ATTENTION_P, SEISMIC_DIM_RT != 0 ? uint(SEISMIC_DIM_S) : 0u, SEISMIC_DIM_RA != 0 ? 1u : 0u)
#define ATTENTION_KV uint(SEISMIC_DIM_KV)
#define ATTENTION_G uint(ATTENTION_QUERY_GROUP)
// Query heads one decode subgroup holds in registers. The decode entries split
// the G heads of a kv head into ATTENTION_G / ATTENTION_HEADS slices (their
// SLICES parameter) and define it before including this file; a subgroup
// holding all G heads of a large group (G = 16, E = 8: 256 query and output
// floats per lane) no longer fits in registers.
#ifndef ATTENTION_HEADS
#define ATTENTION_HEADS ATTENTION_G
#endif
// Query heads one vector-form workgroup holds (`lib/attention/vector.glsl`):
// one group of the kv head's G (the decode entry's GROUPS split, the prefill
// entry's SLICES), or all G.
#ifndef ATTENTION_HEAD_GROUP
#define ATTENTION_HEAD_GROUP ATTENTION_G
#endif
#define ATTENTION_LOG2E 1.4426950408889634

#define ATTENTION_INF uintBitsToFloat(0x7f800000u)

// The entry's form (contract in attention.seismic), defined by every entry
// before including this file: ATTENTION_I interleaved gate columns after each
// query head's W columns (0 or W), ATTENTION_U separate gate values per query
// head (0, 1 or W), ATTENTION_FRESH (the layer has fresh rows),
// ATTENTION_QUERY_NORM (query RMS norm, NQ), ATTENTION_NORM (key RMS norm,
// N), ATTENTION_VALUE_NORM (value RMS norm), ATTENTION_STORED_KEY (VK: a
// row's value is its prepared key, and history holds the key plane alone),
// ATTENTION_KEY_ROUNDING (the trained rounding of a prepared key, a
// `rounding_t`: the entry's KR scalars, or `rounding_none()`) and
// ATTENTION_SOFTPLUS (the gate function is softplus rather than sigmoid).
#define ATTENTION_QUERY_STRIDE (ATTENTION_W + ATTENTION_I)

// Attention sinks (`sinks [SK, KV * G]`): an entry with the input defines
// ATTENTION_SINKS (its SK = 1) and ATTENTION_SINK_BUFFER (its address) before
// including this file; without them every sink site compiles away.
#ifndef ATTENTION_SINKS
#define ATTENTION_SINKS false
#define ATTENTION_SINK_BUFFER 0ul
#endif

// Single-block Workgroup shared memory accessors on `!SEISMIC_HAS_MATRIX`
// (`seismic_shared_u32` only, avoiding multi-block `WorkgroupMemoryExplicitLayoutKHR`
// aliasing miscompilations under Windows AMDVLK LLPC, Issue #716).
#if SEISMIC_HAS_MATRIX
#define ATTENTION_SH_F32_LOAD(IDX) seismic_shared_f32[(IDX)]
#define ATTENTION_SH_F32_STORE(IDX, VAL) (seismic_shared_f32[(IDX)] = (VAL))
#define ATTENTION_SH_U32_LOAD(IDX) seismic_shared_u32[(IDX)]
#define ATTENTION_SH_U32_STORE(IDX, VAL) (seismic_shared_u32[(IDX)] = (VAL))
#define ATTENTION_SH_UVEC4_LOAD(IDX) seismic_shared_uvec4[(IDX)]
#define ATTENTION_SH_UVEC4_STORE(IDX, VAL) (seismic_shared_uvec4[(IDX)] = (VAL))
#else
uvec4 attn_sh_uvec4_load(uint q) {
    const uint b = q * 4u;
    return uvec4(seismic_shared_u32[b], seismic_shared_u32[b + 1u],
                 seismic_shared_u32[b + 2u], seismic_shared_u32[b + 3u]);
}
void attn_sh_uvec4_store(uint q, uvec4 v) {
    const uint b = q * 4u;
    seismic_shared_u32[b] = v.x;
    seismic_shared_u32[b + 1u] = v.y;
    seismic_shared_u32[b + 2u] = v.z;
    seismic_shared_u32[b + 3u] = v.w;
}
#define ATTENTION_SH_F32_LOAD(IDX) uintBitsToFloat(seismic_shared_u32[(IDX)])
#define ATTENTION_SH_F32_STORE(IDX, VAL) (seismic_shared_u32[(IDX)] = floatBitsToUint((VAL)))
#define ATTENTION_SH_U32_LOAD(IDX) seismic_shared_u32[(IDX)]
#define ATTENTION_SH_U32_STORE(IDX, VAL) (seismic_shared_u32[(IDX)] = (VAL))
#define ATTENTION_SH_UVEC4_LOAD(IDX) attn_sh_uvec4_load((IDX))
#define ATTENTION_SH_UVEC4_STORE(IDX, VAL) attn_sh_uvec4_store((IDX), (VAL))
#endif

// Register-resident, zero-array lane vector (`attn_lv`, up to ATTENTION_E floats)
// and per-head containers (`attn_hf`, `attn_hlv`) so `inline_calls = false` on
// Windows AMDVLK LLPC never emits dynamic `OpAccessChain` into `Function`-class
// arrays (Issue #716).
#ifdef SEISMIC_STATIC_P
#define ATTENTION_MAX_E ((2 * SEISMIC_STATIC_P + SEISMIC_STATIC_S) / 32)
#else
#define ATTENTION_MAX_E 16
#endif

#if ATTENTION_MAX_E > 32
#error "attn_lv holds at most 32 columns per lane (ATTENTION_W <= 1024)"
#endif

#ifndef ATTENTION_STATIC_HEADS
#define ATTENTION_STATIC_HEADS 1
#endif

#if ATTENTION_STATIC_HEADS > 32
#error "attn_hf and attn_hlv hold at most 32 query heads per subgroup"
#endif

float attn_v4_get(vec4 v, uint k) {
    return k == 0u ? v.x : (k == 1u ? v.y : (k == 2u ? v.z : v.w));
}
void attn_v4_set(inout vec4 v, uint k, float val) {
    if (k == 0u) v.x = val;
    else if (k == 1u) v.y = val;
    else if (k == 2u) v.z = val;
    else v.w = val;
}
uint attn_uv4_get(uvec4 v, uint k) {
    return k == 0u ? v.x : (k == 1u ? v.y : (k == 2u ? v.z : v.w));
}
void attn_uv4_set(inout uvec4 v, uint k, uint val) {
    if (k == 0u) v.x = val;
    else if (k == 1u) v.y = val;
    else if (k == 2u) v.z = val;
    else v.w = val;
}
void attn_uv4_or(inout uvec4 v, uint k, uint bits) {
    if (k == 0u) v.x |= bits;
    else if (k == 1u) v.y |= bits;
    else if (k == 2u) v.z |= bits;
    else v.w |= bits;
}

struct attn_lv {
    vec4 v0;
#if ATTENTION_MAX_E > 4
    vec4 v1;
#endif
#if ATTENTION_MAX_E > 8
    vec4 v2;
    vec4 v3;
#endif
#if ATTENTION_MAX_E > 16
    vec4 v4;
#endif
#if ATTENTION_MAX_E > 20
    vec4 v5;
    vec4 v6;
    vec4 v7;
#endif
};

attn_lv attn_lv_zero() {
    attn_lv x;
    x.v0 = vec4(0.0);
#if ATTENTION_MAX_E > 4
    x.v1 = vec4(0.0);
#endif
#if ATTENTION_MAX_E > 8
    x.v2 = vec4(0.0);
    x.v3 = vec4(0.0);
#endif
#if ATTENTION_MAX_E > 16
    x.v4 = vec4(0.0);
#endif
#if ATTENTION_MAX_E > 20
    x.v5 = vec4(0.0);
    x.v6 = vec4(0.0);
    x.v7 = vec4(0.0);
#endif
    return x;
}

float attn_lv_get(attn_lv x, uint i) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: return attn_v4_get(x.v0, k);
#if ATTENTION_MAX_E > 4
    case 1u: return attn_v4_get(x.v1, k);
#endif
#if ATTENTION_MAX_E > 8
    case 2u: return attn_v4_get(x.v2, k);
    case 3u: return attn_v4_get(x.v3, k);
#endif
#if ATTENTION_MAX_E > 16
    case 4u: return attn_v4_get(x.v4, k);
#endif
#if ATTENTION_MAX_E > 20
    case 5u: return attn_v4_get(x.v5, k);
    case 6u: return attn_v4_get(x.v6, k);
    case 7u: return attn_v4_get(x.v7, k);
#endif
    default: return 0.0;
    }
}

void attn_lv_set(inout attn_lv x, uint i, float val) {
    const uint k = i & 3u;
    switch (i >> 2u) {
    case 0u: attn_v4_set(x.v0, k, val); break;
#if ATTENTION_MAX_E > 4
    case 1u: attn_v4_set(x.v1, k, val); break;
#endif
#if ATTENTION_MAX_E > 8
    case 2u: attn_v4_set(x.v2, k, val); break;
    case 3u: attn_v4_set(x.v3, k, val); break;
#endif
#if ATTENTION_MAX_E > 16
    case 4u: attn_v4_set(x.v4, k, val); break;
#endif
#if ATTENTION_MAX_E > 20
    case 5u: attn_v4_set(x.v5, k, val); break;
    case 6u: attn_v4_set(x.v6, k, val); break;
    case 7u: attn_v4_set(x.v7, k, val); break;
#endif
    default: break;
    }
}

vec4 attn_lv_v4_get(attn_lv x, uint q) {
    switch (q) {
    case 0u: return x.v0;
#if ATTENTION_MAX_E > 4
    case 1u: return x.v1;
#endif
#if ATTENTION_MAX_E > 8
    case 2u: return x.v2;
    case 3u: return x.v3;
#endif
#if ATTENTION_MAX_E > 16
    case 4u: return x.v4;
#endif
#if ATTENTION_MAX_E > 20
    case 5u: return x.v5;
    case 6u: return x.v6;
    case 7u: return x.v7;
#endif
    default: return vec4(0.0);
    }
}

void attn_lv_v4_set(inout attn_lv x, uint q, vec4 val) {
    switch (q) {
    case 0u: x.v0 = val; break;
#if ATTENTION_MAX_E > 4
    case 1u: x.v1 = val; break;
#endif
#if ATTENTION_MAX_E > 8
    case 2u: x.v2 = val; break;
    case 3u: x.v3 = val; break;
#endif
#if ATTENTION_MAX_E > 16
    case 4u: x.v4 = val; break;
#endif
#if ATTENTION_MAX_E > 20
    case 5u: x.v5 = val; break;
    case 6u: x.v6 = val; break;
    case 7u: x.v7 = val; break;
#endif
    default: break;
    }
}

void attn_lv_scale(inout attn_lv x, float s) {
    x.v0 *= s;
#if ATTENTION_MAX_E > 4
    x.v1 *= s;
#endif
#if ATTENTION_MAX_E > 8
    x.v2 *= s;
    x.v3 *= s;
#endif
#if ATTENTION_MAX_E > 16
    x.v4 *= s;
#endif
#if ATTENTION_MAX_E > 20
    x.v5 *= s;
    x.v6 *= s;
    x.v7 *= s;
#endif
}

void attn_lv_add_scalar(inout attn_lv x, float s) {
    x.v0 += s;
#if ATTENTION_MAX_E > 4
    x.v1 += s;
#endif
#if ATTENTION_MAX_E > 8
    x.v2 += s;
    x.v3 += s;
#endif
#if ATTENTION_MAX_E > 16
    x.v4 += s;
#endif
#if ATTENTION_MAX_E > 20
    x.v5 += s;
    x.v6 += s;
    x.v7 += s;
#endif
}

void attn_lv_fma(inout attn_lv acc, float s, attn_lv v) {
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(acc, i, seismic_fma_rn(s, attn_lv_get(v, i), attn_lv_get(acc, i)));
}

float attn_lv_dot(attn_lv a, attn_lv b) {
    float partial = 0.0;
    for (uint i = 0u; i < ATTENTION_E; ++i)
        partial = seismic_fma_rn(attn_lv_get(a, i), attn_lv_get(b, i), partial);
    return partial;
}

float attn_lv_sum_sq(attn_lv x) {
    float squares = 0.0;
    for (uint i = 0u; i < ATTENTION_E; ++i) {
        const float v = attn_lv_get(x, i);
        squares = seismic_fma_rn(v, v, squares);
    }
    return squares;
}

float attn_lv_max_abs(attn_lv x) {
    float largest = 0.0;
    for (uint i = 0u; i < ATTENTION_E; ++i)
        largest = max(largest, abs(attn_lv_get(x, i)));
    return largest;
}

void attn_lv_minmax(attn_lv x, out float low, out float high) {
    low = attn_lv_get(x, 0u);
    high = low;
    for (uint i = 1u; i < ATTENTION_E; ++i) {
        const float v = attn_lv_get(x, i);
        low = min(low, v);
        high = max(high, v);
    }
}

void attn_lv_round_a(inout attn_lv x) {
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(x, i, element_round(ACTIVATION_A, attn_lv_get(x, i)));
}

void attn_lv_ldexp(inout attn_lv x, int e) {
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(x, i, ldexp(attn_lv_get(x, i), e));
}

attn_lv attn_lv_load_stored(Stored source, uint64_t index) {
    attn_lv x = attn_lv_zero();
    if (ATTENTION_E % 8u == 0u && stored_aligned16(source) && (index & 7ul) == 0ul) {
        for (uint c = 0u; c + 8u <= ATTENTION_E; c += 8u) {
            vec4 even, odd;
            stored_load8(source, index + c, even, odd);
            attn_lv_v4_set(x, c >> 2u, vec4(even.x, odd.x, even.y, odd.y));
            attn_lv_v4_set(x, (c >> 2u) + 1u, vec4(even.z, odd.z, even.w, odd.w));
        }
    } else if (ACTIVATION_A == ELEMENT_F32 && ATTENTION_E % 4u == 0u && stored_aligned16(source) &&
        (index & 3ul) == 0ul) {
        for (uint c = 0u; c + 4u <= ATTENTION_E; c += 4u)
            attn_lv_v4_set(x, c >> 2u, stored_vec4_at(source, index + c));
    } else if (ACTIVATION_A != ELEMENT_F32 && ATTENTION_E % 2u == 0u && stored_aligned16(source) &&
        (index & 1ul) == 0ul) {
        for (uint c = 0u; c + 2u <= ATTENTION_E; c += 2u) {
            const vec2 pair = stored_at2(source, index + c);
            attn_lv_set(x, c, pair.x);
            attn_lv_set(x, c + 1u, pair.y);
        }
    } else {
        for (uint i = 0u; i < ATTENTION_E; ++i)
            attn_lv_set(x, i, stored_at(source, index + i));
    }
    return x;
}

attn_lv attn_lv_load_ptr(uint64_t base, uint64_t index) {
    attn_lv x = attn_lv_zero();
    if (ATTENTION_E % 8u == 0u && (base & 15ul) == 0ul && (index & 7ul) == 0ul) {
        for (uint c = 0u; c + 8u <= ATTENTION_E; c += 8u) {
            vec4 even, odd;
            element_load8(ACTIVATION_A, base, index + c, even, odd);
            attn_lv_v4_set(x, c >> 2u, vec4(even.x, odd.x, even.y, odd.y));
            attn_lv_v4_set(x, (c >> 2u) + 1u, vec4(even.z, odd.z, even.w, odd.w));
        }
    } else if (ATTENTION_E % 4u == 0u && (index & 3ul) == 0ul &&
        (ACTIVATION_A == ELEMENT_F32 ? (base & 15ul) == 0ul : (base & 7ul) == 0ul)) {
        for (uint c = 0u; c + 4u <= ATTENTION_E; c += 4u) {
            if (ACTIVATION_A == ELEMENT_F32) {
                attn_lv_v4_set(x, c >> 2u, element_vec4_at(base + (index + c) * 4ul));
            } else {
                const uvec2 pair = element_uvec2_at(base + (index + c) * 2ul);
                const vec2 lo = element_unpack2(ACTIVATION_A, pair.x);
                const vec2 hi = element_unpack2(ACTIVATION_A, pair.y);
                attn_lv_v4_set(x, c >> 2u, vec4(lo.x, lo.y, hi.x, hi.y));
            }
        }
    } else if (ATTENTION_E % 2u == 0u && (index & 1ul) == 0ul &&
        (ACTIVATION_A == ELEMENT_F32 ? (base & 7ul) == 0ul : (base & 3ul) == 0ul)) {
        for (uint c = 0u; c + 2u <= ATTENTION_E; c += 2u) {
            if (ACTIVATION_A == ELEMENT_F32) {
                const vec2 pair = uintBitsToFloat(element_uvec2_at(base + (index + c) * 4ul));
                attn_lv_set(x, c, pair.x);
                attn_lv_set(x, c + 1u, pair.y);
            } else {
                const vec2 pair = element_unpack2(ACTIVATION_A, element_u32_at(base + (index + c) * 2ul));
                attn_lv_set(x, c, pair.x);
                attn_lv_set(x, c + 1u, pair.y);
            }
        }
    } else {
        for (uint i = 0u; i < ATTENTION_E; ++i)
            attn_lv_set(x, i, element_at(ACTIVATION_A, base, index + i));
    }
    return x;
}

void attn_lv_append(Out history, int destination, uint kv_head, uint lane, attn_lv x) {
    const uint64_t target = (uint64_t(destination) * ATTENTION_KV + kv_head) * ATTENTION_W + lane * ATTENTION_E;
    if (ATTENTION_E % 8u == 0u && (target & 7ul) == 0ul) {
        for (uint c = 0u; c + 8u <= ATTENTION_E; c += 8u) {
            const vec4 lo = attn_lv_v4_get(x, c >> 2u);
            const vec4 hi = attn_lv_v4_get(x, (c >> 2u) + 1u);
            out_put8(history, target + c, vec4(lo.x, lo.z, hi.x, hi.z), vec4(lo.y, lo.w, hi.y, hi.w));
        }
    } else if (ACTIVATION_A != ELEMENT_F32 && ATTENTION_E % 2u == 0u && (target & 1ul) == 0ul) {
        for (uint c = 0u; c + 2u <= ATTENTION_E; c += 2u)
            out_put2(history, target + c, attn_lv_get(x, c), attn_lv_get(x, c + 1u));
    } else {
        for (uint i = 0u; i < ATTENTION_E; ++i)
            out_put(history, target + i, attn_lv_get(x, i));
    }
}

void attn_lv_norm_apply(inout attn_lv x, float squares, uint64_t weight, uint64_t weight_stride, float epsilon, uint lane) {
    const float inverse = inversesqrt(seismic_div_rn(squares, float(32u * ATTENTION_E)) + epsilon);
    if (ATTENTION_E % 4u == 0u && weight_stride == 1ul && (weight & 15ul) == 0ul) {
        const uint64_t lane_weight = weight + uint64_t(lane * ATTENTION_E) * 4ul;
        for (uint i = 0u; i + 4u <= ATTENTION_E; i += 4u) {
            const vec4 w = element_vec4_at(lane_weight + uint64_t(i) * 4ul);
            const vec4 cur = attn_lv_v4_get(x, i >> 2u);
            attn_lv_v4_set(x, i >> 2u, (cur * inverse) * w);
        }
        return;
    }
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(x, i, attn_lv_get(x, i) * inverse * element_f32_at(weight + uint64_t(lane * ATTENTION_E + i) * weight_stride * 4ul));
}

struct attn_rotary_turns {
    attn_lv cosine;
    attn_lv sine;
};

attn_rotary_turns attn_rotary_lane_turns(uint64_t coordinates, uint64_t coordinate_stride, uint64_t components,
    uint64_t component_stride, uint64_t frequencies, uint64_t frequency_stride, uint64_t amplitudes,
    uint64_t amplitude_stride, rotary_layout pairs, uint lane) {
    const uint p = pairs.p, first = pairs.first;
    const bool adjacent = pairs.adjacent != 0u;
    attn_rotary_turns t;
    t.cosine = attn_lv_zero();
    t.sine = attn_lv_zero();
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(t.cosine, i, 1.0);
    if (p == 0u || !rotary_rotated(lane * ATTENTION_E, p, first))
        return t;
    if (adjacent && ATTENTION_E > 1u && (ATTENTION_E & 1u) == 0u) {
        for (uint i = 0u; i + 1u < ATTENTION_E; i += 2u) {
            float c, s;
            rotary_turn(coordinates, coordinate_stride, components, component_stride, frequencies, frequency_stride,
                amplitudes, amplitude_stride, rotary_pair(lane * ATTENTION_E + i, p, first, true), c, s);
            attn_lv_set(t.cosine, i, c);
            attn_lv_set(t.sine, i, s);
            attn_lv_set(t.cosine, i + 1u, c);
            attn_lv_set(t.sine, i + 1u, s);
        }
    } else {
        for (uint i = 0u; i < ATTENTION_E; ++i) {
            float c, s;
            rotary_turn(coordinates, coordinate_stride, components, component_stride, frequencies, frequency_stride,
                amplitudes, amplitude_stride, rotary_pair(lane * ATTENTION_E + i, p, first, adjacent), c, s);
            attn_lv_set(t.cosine, i, c);
            attn_lv_set(t.sine, i, s);
        }
    }
    return t;
}

void attn_rotary_apply_adjacent(inout attn_lv x, attn_rotary_turns t) {
    for (uint i = 0u; i + 1u < ATTENTION_E; i += 2u) {
        const float a = attn_lv_get(x, i);
        const float b = attn_lv_get(x, i + 1u);
        const float c = attn_lv_get(t.cosine, i);
        const float s = attn_lv_get(t.sine, i);
        attn_lv_set(x, i, a * c - b * s);
        attn_lv_set(x, i + 1u, b * c + a * s);
    }
}

void attn_rotary_apply_partner(inout attn_lv x, attn_lv other, attn_rotary_turns t, rotary_layout pairs, uint lane) {
    const uint p = pairs.p, first = pairs.first;
    const bool adjacent = pairs.adjacent != 0u;
    for (uint i = 0u; i < ATTENTION_E; ++i) {
        const float xv = attn_lv_get(x, i);
        const float ov = attn_lv_get(other, i);
        const float c = attn_lv_get(t.cosine, i);
        const float s = attn_lv_get(t.sine, i);
        attn_lv_set(x, i, rotary_leads(lane * ATTENTION_E + i, p, first, adjacent) ? xv * c - ov * s : xv * c + ov * s);
    }
}

void attn_rounding_hold(inout attn_lv x, rounding_t rounding) {
    if (rounding.block == 0)
        return;
    attn_lv_round_a(x);
}

void attn_rounding_local(inout attn_lv x, rounding_t rounding) {
    const uint block = uint(rounding.block);
    for (uint first = 0u; first < ATTENTION_E; first += block) {
        float amax = 0.0;
        for (uint i = 0u; i < block; ++i)
            amax = max(amax, abs(attn_lv_get(x, first + i)));
        const float s = rounding_block_scale(amax, rounding);
        for (uint i = 0u; i < block; ++i)
            attn_lv_set(x, first + i, rounding_element(attn_lv_get(x, first + i), s, rounding.element));
    }
}

void attn_rounding_apply_scale(inout attn_lv x, float amax, rounding_t rounding) {
    const float s = rounding_block_scale(amax, rounding);
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(x, i, rounding_element(attn_lv_get(x, i), s, rounding.element));
}

#if ATTENTION_MAX_E <= 4
#define ATTN_LV_SHUFFLE_INLINE(SRC, PARTNER, DST)                            \
    do {                                                                     \
        const uint _als_p = (PARTNER);                                       \
        (DST).v0 = seismic_shuffle((SRC).v0, _als_p);                        \
    } while (false)
#elif ATTENTION_MAX_E <= 8
#define ATTN_LV_SHUFFLE_INLINE(SRC, PARTNER, DST)                            \
    do {                                                                     \
        const uint _als_p = (PARTNER);                                       \
        (DST).v0 = seismic_shuffle((SRC).v0, _als_p);                        \
        (DST).v1 = seismic_shuffle((SRC).v1, _als_p);                        \
    } while (false)
#elif ATTENTION_MAX_E <= 16
#define ATTN_LV_SHUFFLE_INLINE(SRC, PARTNER, DST)                            \
    do {                                                                     \
        const uint _als_p = (PARTNER);                                       \
        (DST).v0 = seismic_shuffle((SRC).v0, _als_p);                        \
        (DST).v1 = seismic_shuffle((SRC).v1, _als_p);                        \
        (DST).v2 = seismic_shuffle((SRC).v2, _als_p);                        \
        (DST).v3 = seismic_shuffle((SRC).v3, _als_p);                        \
    } while (false)
#elif ATTENTION_MAX_E <= 20
#define ATTN_LV_SHUFFLE_INLINE(SRC, PARTNER, DST)                            \
    do {                                                                     \
        const uint _als_p = (PARTNER);                                       \
        (DST).v0 = seismic_shuffle((SRC).v0, _als_p);                        \
        (DST).v1 = seismic_shuffle((SRC).v1, _als_p);                        \
        (DST).v2 = seismic_shuffle((SRC).v2, _als_p);                        \
        (DST).v3 = seismic_shuffle((SRC).v3, _als_p);                        \
        (DST).v4 = seismic_shuffle((SRC).v4, _als_p);                        \
    } while (false)
#else
#define ATTN_LV_SHUFFLE_INLINE(SRC, PARTNER, DST)                            \
    do {                                                                     \
        const uint _als_p = (PARTNER);                                       \
        (DST).v0 = seismic_shuffle((SRC).v0, _als_p);                        \
        (DST).v1 = seismic_shuffle((SRC).v1, _als_p);                        \
        (DST).v2 = seismic_shuffle((SRC).v2, _als_p);                        \
        (DST).v3 = seismic_shuffle((SRC).v3, _als_p);                        \
        (DST).v4 = seismic_shuffle((SRC).v4, _als_p);                        \
        (DST).v5 = seismic_shuffle((SRC).v5, _als_p);                        \
        (DST).v6 = seismic_shuffle((SRC).v6, _als_p);                        \
        (DST).v7 = seismic_shuffle((SRC).v7, _als_p);                        \
    } while (false)
#endif

#define ATTN_HEAD_RMS_NORM_INLINE(X_LV, WEIGHT, WEIGHT_STRIDE, EPSILON, LANE) \
    do {                                                                     \
        float _ahrn_sq;                                                      \
        REDUCE_SUBGROUP_SUM_F32_INLINE(attn_lv_sum_sq((X_LV)), _ahrn_sq);    \
        attn_lv_norm_apply((X_LV), _ahrn_sq, (WEIGHT), (WEIGHT_STRIDE), (EPSILON), (LANE)); \
    } while (false)

#define ATTN_ROTARY_ROTATE_INLINE(X_LV, TURNS, PAIRS, LANE)                  \
    do {                                                                     \
        const rotary_layout _arr_pairs = (PAIRS);                            \
        const uint _arr_lane = (LANE);                                       \
        if (_arr_pairs.p != 0u) {                                            \
            const bool _arr_turned = rotary_rotated(_arr_lane * ATTENTION_E, _arr_pairs.p, _arr_pairs.first); \
            if (_arr_pairs.adjacent != 0u && ATTENTION_E > 1u && (ATTENTION_E & 1u) == 0u) { \
                if (_arr_turned)                                             \
                    attn_rotary_apply_adjacent((X_LV), (TURNS));             \
            } else {                                                         \
                const uint _arr_partner = _arr_turned                        \
                    ? rotary_partner(_arr_lane * ATTENTION_E, _arr_pairs.p, _arr_pairs.first, _arr_pairs.adjacent != 0u) / ATTENTION_E \
                    : _arr_lane;                                             \
                attn_lv _arr_other = attn_lv_zero();                         \
                ATTN_LV_SHUFFLE_INLINE((X_LV), _arr_partner, _arr_other);    \
                if (_arr_turned)                                             \
                    attn_rotary_apply_partner((X_LV), _arr_other, (TURNS), _arr_pairs, _arr_lane); \
            }                                                                \
        }                                                                    \
    } while (false)

#define ATTN_ROUNDING_LANES_INLINE(X_LV, ROUNDING)                           \
    do {                                                                     \
        const rounding_t _arl_r = (ROUNDING);                                \
        if (_arl_r.block != 0) {                                             \
            const uint _arl_block = uint(_arl_r.block);                      \
            if (_arl_block <= ATTENTION_E) {                                 \
                attn_rounding_local((X_LV), _arl_r);                         \
            } else {                                                         \
                float _arl_amax = attn_lv_max_abs((X_LV));                   \
                const uint _arl_span = _arl_block / ATTENTION_E;             \
                if (1u < _arl_span)  _arl_amax = max(_arl_amax, subgroupShuffleXor(_arl_amax, 1u));  \
                if (2u < _arl_span)  _arl_amax = max(_arl_amax, subgroupShuffleXor(_arl_amax, 2u));  \
                if (4u < _arl_span)  _arl_amax = max(_arl_amax, subgroupShuffleXor(_arl_amax, 4u));  \
                if (8u < _arl_span)  _arl_amax = max(_arl_amax, subgroupShuffleXor(_arl_amax, 8u));  \
                if (16u < _arl_span) _arl_amax = max(_arl_amax, subgroupShuffleXor(_arl_amax, 16u)); \
                attn_rounding_apply_scale((X_LV), _arl_amax, _arl_r);        \
            }                                                                \
        }                                                                    \
    } while (false)

#define ATTN_VALUE_INLINE(RAW, NORM, EPSILON, LANE, OUT_LV)                  \
    do {                                                                     \
        const uint _avi_lane = (LANE);                                       \
        (OUT_LV) = attn_lv_load_ptr((RAW), uint64_t(_avi_lane) * ATTENTION_E); \
        if (ATTENTION_VALUE_NORM) {                                          \
            ATTN_HEAD_RMS_NORM_INLINE((OUT_LV), (NORM), 1ul, (EPSILON), _avi_lane); \
            attn_lv_round_a((OUT_LV));                                       \
        }                                                                    \
    } while (false)

#define ATTN_PREPARE_INLINE(RAW, NORMED, NORM, COORDS, COMPS, FREQS, AMPS, EPSILON, LANE, TRAINED, OUT_LV) \
    do {                                                                     \
        const uint _api_lane = (LANE);                                       \
        const rounding_t _api_trained = (TRAINED);                           \
        (OUT_LV) = attn_lv_load_ptr((RAW), uint64_t(_api_lane) * ATTENTION_E); \
        if ((NORMED))                                                        \
            ATTN_HEAD_RMS_NORM_INLINE((OUT_LV), (NORM), 1ul, (EPSILON), _api_lane); \
        attn_rounding_hold((OUT_LV), _api_trained);                          \
        const attn_rotary_turns _api_turns = attn_rotary_lane_turns((COORDS), 1ul, (COMPS), 1ul, (FREQS), 1ul, (AMPS), 1ul, ATTENTION_ROTARY, _api_lane); \
        ATTN_ROTARY_ROTATE_INLINE((OUT_LV), _api_turns, ATTENTION_ROTARY, _api_lane); \
        attn_rounding_hold((OUT_LV), _api_trained);                          \
        ATTN_ROUNDING_LANES_INLINE((OUT_LV), _api_trained);                  \
    } while (false)

struct attn_hf {
    vec4 h0;
#if ATTENTION_STATIC_HEADS > 4
    vec4 h1;
#endif
#if ATTENTION_STATIC_HEADS > 8
    vec4 h2;
    vec4 h3;
#endif
#if ATTENTION_STATIC_HEADS > 16
    vec4 h4;
    vec4 h5;
    vec4 h6;
    vec4 h7;
#endif
};

attn_hf attn_hf_splat(float v) {
    attn_hf a;
    a.h0 = vec4(v);
#if ATTENTION_STATIC_HEADS > 4
    a.h1 = vec4(v);
#endif
#if ATTENTION_STATIC_HEADS > 8
    a.h2 = vec4(v);
    a.h3 = vec4(v);
#endif
#if ATTENTION_STATIC_HEADS > 16
    a.h4 = vec4(v);
    a.h5 = vec4(v);
    a.h6 = vec4(v);
    a.h7 = vec4(v);
#endif
    return a;
}

float attn_hf_get(attn_hf a, uint g) {
    const uint k = g & 3u;
    switch (g >> 2u) {
    case 0u: return attn_v4_get(a.h0, k);
#if ATTENTION_STATIC_HEADS > 4
    case 1u: return attn_v4_get(a.h1, k);
#endif
#if ATTENTION_STATIC_HEADS > 8
    case 2u: return attn_v4_get(a.h2, k);
    case 3u: return attn_v4_get(a.h3, k);
#endif
#if ATTENTION_STATIC_HEADS > 16
    case 4u: return attn_v4_get(a.h4, k);
    case 5u: return attn_v4_get(a.h5, k);
    case 6u: return attn_v4_get(a.h6, k);
    case 7u: return attn_v4_get(a.h7, k);
#endif
    default: return 0.0;
    }
}

void attn_hf_set(inout attn_hf a, uint g, float v) {
    const uint k = g & 3u;
    switch (g >> 2u) {
    case 0u: attn_v4_set(a.h0, k, v); break;
#if ATTENTION_STATIC_HEADS > 4
    case 1u: attn_v4_set(a.h1, k, v); break;
#endif
#if ATTENTION_STATIC_HEADS > 8
    case 2u: attn_v4_set(a.h2, k, v); break;
    case 3u: attn_v4_set(a.h3, k, v); break;
#endif
#if ATTENTION_STATIC_HEADS > 16
    case 4u: attn_v4_set(a.h4, k, v); break;
    case 5u: attn_v4_set(a.h5, k, v); break;
    case 6u: attn_v4_set(a.h6, k, v); break;
    case 7u: attn_v4_set(a.h7, k, v); break;
#endif
    default: break;
    }
}

struct attn_hlv {
    attn_lv h0;
#if ATTENTION_STATIC_HEADS > 1
    attn_lv h1;
#endif
#if ATTENTION_STATIC_HEADS > 2
    attn_lv h2;
    attn_lv h3;
#endif
#if ATTENTION_STATIC_HEADS > 4
    attn_lv h4;
    attn_lv h5;
    attn_lv h6;
    attn_lv h7;
#endif
#if ATTENTION_STATIC_HEADS > 8
    attn_lv h8;
    attn_lv h9;
    attn_lv h10;
    attn_lv h11;
    attn_lv h12;
    attn_lv h13;
    attn_lv h14;
    attn_lv h15;
#endif
#if ATTENTION_STATIC_HEADS > 16
    attn_lv h16;
    attn_lv h17;
    attn_lv h18;
    attn_lv h19;
    attn_lv h20;
    attn_lv h21;
    attn_lv h22;
    attn_lv h23;
    attn_lv h24;
    attn_lv h25;
    attn_lv h26;
    attn_lv h27;
    attn_lv h28;
    attn_lv h29;
    attn_lv h30;
    attn_lv h31;
#endif
};

attn_hlv attn_hlv_zero() {
    const attn_lv z = attn_lv_zero();
    attn_hlv a;
    a.h0 = z;
#if ATTENTION_STATIC_HEADS > 1
    a.h1 = z;
#endif
#if ATTENTION_STATIC_HEADS > 2
    a.h2 = z; a.h3 = z;
#endif
#if ATTENTION_STATIC_HEADS > 4
    a.h4 = z; a.h5 = z; a.h6 = z; a.h7 = z;
#endif
#if ATTENTION_STATIC_HEADS > 8
    a.h8 = z; a.h9 = z; a.h10 = z; a.h11 = z;
    a.h12 = z; a.h13 = z; a.h14 = z; a.h15 = z;
#endif
#if ATTENTION_STATIC_HEADS > 16
    a.h16 = z; a.h17 = z; a.h18 = z; a.h19 = z;
    a.h20 = z; a.h21 = z; a.h22 = z; a.h23 = z;
    a.h24 = z; a.h25 = z; a.h26 = z; a.h27 = z;
    a.h28 = z; a.h29 = z; a.h30 = z; a.h31 = z;
#endif
    return a;
}

attn_lv attn_hlv_get(attn_hlv a, uint g) {
    switch (g) {
    case 0u: return a.h0;
#if ATTENTION_STATIC_HEADS > 1
    case 1u: return a.h1;
#endif
#if ATTENTION_STATIC_HEADS > 2
    case 2u: return a.h2;
    case 3u: return a.h3;
#endif
#if ATTENTION_STATIC_HEADS > 4
    case 4u: return a.h4;
    case 5u: return a.h5;
    case 6u: return a.h6;
    case 7u: return a.h7;
#endif
#if ATTENTION_STATIC_HEADS > 8
    case 8u: return a.h8;
    case 9u: return a.h9;
    case 10u: return a.h10;
    case 11u: return a.h11;
    case 12u: return a.h12;
    case 13u: return a.h13;
    case 14u: return a.h14;
    case 15u: return a.h15;
#endif
#if ATTENTION_STATIC_HEADS > 16
    case 16u: return a.h16;
    case 17u: return a.h17;
    case 18u: return a.h18;
    case 19u: return a.h19;
    case 20u: return a.h20;
    case 21u: return a.h21;
    case 22u: return a.h22;
    case 23u: return a.h23;
    case 24u: return a.h24;
    case 25u: return a.h25;
    case 26u: return a.h26;
    case 27u: return a.h27;
    case 28u: return a.h28;
    case 29u: return a.h29;
    case 30u: return a.h30;
    case 31u: return a.h31;
#endif
    default: return attn_lv_zero();
    }
}

void attn_hlv_set(inout attn_hlv a, uint g, attn_lv v) {
    switch (g) {
    case 0u: a.h0 = v; break;
#if ATTENTION_STATIC_HEADS > 1
    case 1u: a.h1 = v; break;
#endif
#if ATTENTION_STATIC_HEADS > 2
    case 2u: a.h2 = v; break;
    case 3u: a.h3 = v; break;
#endif
#if ATTENTION_STATIC_HEADS > 4
    case 4u: a.h4 = v; break;
    case 5u: a.h5 = v; break;
    case 6u: a.h6 = v; break;
    case 7u: a.h7 = v; break;
#endif
#if ATTENTION_STATIC_HEADS > 8
    case 8u: a.h8 = v; break;
    case 9u: a.h9 = v; break;
    case 10u: a.h10 = v; break;
    case 11u: a.h11 = v; break;
    case 12u: a.h12 = v; break;
    case 13u: a.h13 = v; break;
    case 14u: a.h14 = v; break;
    case 15u: a.h15 = v; break;
#endif
#if ATTENTION_STATIC_HEADS > 16
    case 16u: a.h16 = v; break;
    case 17u: a.h17 = v; break;
    case 18u: a.h18 = v; break;
    case 19u: a.h19 = v; break;
    case 20u: a.h20 = v; break;
    case 21u: a.h21 = v; break;
    case 22u: a.h22 = v; break;
    case 23u: a.h23 = v; break;
    case 24u: a.h24 = v; break;
    case 25u: a.h25 = v; break;
    case 26u: a.h26 = v; break;
    case 27u: a.h27 = v; break;
    case 28u: a.h28 = v; break;
    case 29u: a.h29 = v; break;
    case 30u: a.h30 = v; break;
    case 31u: a.h31 = v; break;
#endif
    default: break;
    }
}

void attn_hlv_scale_one(inout attn_hlv a, uint g, float s) {
    attn_lv cur = attn_hlv_get(a, g);
    attn_lv_scale(cur, s);
    attn_hlv_set(a, g, cur);
}

void attn_hlv_fma_one(inout attn_hlv a, uint g, float s, attn_lv v) {
    attn_lv cur = attn_hlv_get(a, g);
    attn_lv_fma(cur, s, v);
    attn_hlv_set(a, g, cur);
}

void attn_hlv_add_bias(inout attn_hlv a, attn_hf bias) {
    for (uint g = 0u; g < ATTENTION_HEADS; ++g) {
        attn_lv cur = attn_hlv_get(a, g);
        attn_lv_add_scalar(cur, attn_hf_get(bias, g));
        attn_hlv_set(a, g, cur);
    }
}

// E consecutive elements of `source` from element `index` (aligned to E) as F32.
void attention_load_row(Stored source, uint64_t index, out float x[ATTENTION_E]) {
    if (ATTENTION_E % 8u == 0u && stored_aligned16(source) && (index & 7ul) == 0ul) {
        [[unroll]] for (uint c = 0u; c + 8u <= ATTENTION_E; c += 8u) {
            vec4 even, odd;
            stored_load8(source, index + c, even, odd);
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                x[c + 2u * j] = even[j];
                x[c + 2u * j + 1u] = odd[j];
            }
        }
    } else if (ACTIVATION_A == ELEMENT_F32 && ATTENTION_E % 4u == 0u && stored_aligned16(source) &&
        (index & 3ul) == 0ul) {
        [[unroll]] for (uint c = 0u; c + 4u <= ATTENTION_E; c += 4u) {
            const vec4 four = stored_vec4_at(source, index + c);
            [[unroll]] for (uint j = 0u; j < 4u; ++j)
                x[c + j] = four[j];
        }
    } else if (ACTIVATION_A != ELEMENT_F32 && ATTENTION_E % 2u == 0u && stored_aligned16(source) &&
        (index & 1ul) == 0ul) {
        [[unroll]] for (uint c = 0u; c + 2u <= ATTENTION_E; c += 2u) {
            const vec2 pair = stored_at2(source, index + c);
            x[c] = pair.x;
            x[c + 1u] = pair.y;
        }
    } else {
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            x[i] = stored_at(source, index + i);
    }
}

void attention_load_row(uint64_t base, uint64_t index, out float x[ATTENTION_E]) {
    if (ATTENTION_E % 8u == 0u && (base & 15ul) == 0ul && (index & 7ul) == 0ul) {
        [[unroll]] for (uint c = 0u; c + 8u <= ATTENTION_E; c += 8u) {
            vec4 even, odd;
            element_load8(ACTIVATION_A, base, index + c, even, odd);
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                x[c + 2u * j] = even[j];
                x[c + 2u * j + 1u] = odd[j];
            }
        }
    } else if (ATTENTION_E % 4u == 0u && (index & 3ul) == 0ul &&
        (ACTIVATION_A == ELEMENT_F32 ? (base & 15ul) == 0ul : (base & 7ul) == 0ul)) {
        [[unroll]] for (uint c = 0u; c + 4u <= ATTENTION_E; c += 4u) {
            if (ACTIVATION_A == ELEMENT_F32) {
                const vec4 four = element_vec4_at(base + (index + c) * 4ul);
                [[unroll]] for (uint j = 0u; j < 4u; ++j)
                    x[c + j] = four[j];
            } else {
                const uvec2 pair = element_uvec2_at(base + (index + c) * 2ul);
                const vec2 lo = element_unpack2(ACTIVATION_A, pair.x);
                const vec2 hi = element_unpack2(ACTIVATION_A, pair.y);
                x[c] = lo.x;
                x[c + 1u] = lo.y;
                x[c + 2u] = hi.x;
                x[c + 3u] = hi.y;
            }
        }
    } else if (ATTENTION_E % 2u == 0u && (index & 1ul) == 0ul &&
        (ACTIVATION_A == ELEMENT_F32 ? (base & 7ul) == 0ul : (base & 3ul) == 0ul)) {
        [[unroll]] for (uint c = 0u; c + 2u <= ATTENTION_E; c += 2u) {
            if (ACTIVATION_A == ELEMENT_F32) {
                const vec2 pair = uintBitsToFloat(element_uvec2_at(base + (index + c) * 4ul));
                x[c] = pair.x;
                x[c + 1u] = pair.y;
            } else {
                const vec2 pair = element_unpack2(ACTIVATION_A, element_u32_at(base + (index + c) * 2ul));
                x[c] = pair.x;
                x[c + 1u] = pair.y;
            }
        }
    } else {
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            x[i] = element_at(ACTIVATION_A, base, index + i);
    }
}

// One value head row at `raw` (A elements) into lane `lane`'s E columns,
// RMS-normalized with `norm` and rounded to A when ATTENTION_VALUE_NORM.
void attention_value(uint64_t raw, uint64_t norm, float epsilon, uint lane, out float x[ATTENTION_E]) {
    attention_load_row(raw, uint64_t(lane) * ATTENTION_E, x);
    if (ATTENTION_VALUE_NORM) {
        head_rms_norm(x, norm, 1ul, epsilon, lane);
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            x[i] = element_round(ACTIVATION_A, x[i]);
    }
}

// One head row at `raw` (A elements) prepared as the portable
// `rounded_head_rotary` does, into lane `lane`'s E columns: RMS-normalized
// with `norm` (F32) when `normed`, its pairs rotated (`ATTENTION_ROTARY`;
// pair p by coordinate axis components[p] at frequencies[p], cosine and sine
// scaled by amplitudes[p]), held in A after each where `trained` rounds the
// row, then rounded by it. The caller rounds the result to A. The whole
// subgroup calls it.
void attention_prepare(uint64_t raw, const bool normed, uint64_t norm, uint64_t coordinates, uint64_t components,
    uint64_t frequencies, uint64_t amplitudes, float epsilon, uint lane, rounding_t trained, out float x[ATTENTION_E]) {
    attention_load_row(raw, uint64_t(lane) * ATTENTION_E, x);
    if (normed)
        head_rms_norm(x, norm, 1ul, epsilon, lane);
    rounding_hold_lanes(x, trained);
    const rotary_turns turns =
        rotary_lane_turns(coordinates, 1ul, components, 1ul, frequencies, 1ul, amplitudes, 1ul, ATTENTION_ROTARY, lane);
    rotary_lane_rotate(x, turns, ATTENTION_ROTARY, lane);
    rounding_hold_lanes(x, trained);
    rounding_lanes(x, trained);
}

// Appends lane `lane`'s columns of one kv head row at history row
// `destination` of the history handle `history` (the caller skips rows
// without a destination), rounded to A.
void attention_append(Out history, int destination, uint kv_head, uint lane, float x[ATTENTION_E]) {
    const uint64_t target = (uint64_t(destination) * ATTENTION_KV + kv_head) * ATTENTION_W + lane * ATTENTION_E;
    if (ATTENTION_E % 8u == 0u && (target & 7ul) == 0ul) {
        [[unroll]] for (uint c = 0u; c + 8u <= ATTENTION_E; c += 8u)
            out_put8(history, target + c, vec4(x[c], x[c + 2u], x[c + 4u], x[c + 6u]),
                vec4(x[c + 1u], x[c + 3u], x[c + 5u], x[c + 7u]));
    } else if (ACTIVATION_A != ELEMENT_F32 && ATTENTION_E % 2u == 0u && (target & 1ul) == 0ul) {
        [[unroll]] for (uint c = 0u; c + 2u <= ATTENTION_E; c += 2u)
            out_put2(history, target + c, x[c], x[c + 1u]);
    } else {
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            out_put(history, target + i, x[i]);
    }
}

// Span `span` of `row`'s keys: visible history spans 0..R-1, then the fresh
// span R (rows of this batch; empty for a layer without fresh rows).
void attention_span(uint64_t visible, uint64_t fresh, uint64_t row, uint64_t spans, uint64_t span, out int lo, out int hi) {
    if (ATTENTION_FRESH) {
        const uint64_t at = span < spans ? visible + ((row * spans + span) * 2ul) * 4ul : fresh + row * 8ul;
        lo = element_i32_at(at);
        hi = element_i32_at(at + 4ul);
    } else if (span < spans) {
        const uint64_t at = visible + ((row * spans + span) * 2ul) * 4ul;
        lo = element_i32_at(at);
        hi = element_i32_at(at + 4ul);
    } else {
        lo = 0;
        hi = 0;
    }
}

// The number of keys of span `index` of `row` (none past the fresh span).
uint attention_span_length(uint64_t visible, uint64_t fresh, uint64_t row, uint64_t spans, uint64_t index) {
    if (index > spans)
        return 0u;
    int lo, hi;
    attention_span(visible, fresh, row, spans, index, lo, hi);
    return uint(max(hi - lo, 0));
}

// The total number of keys a row sees: its visible spans, then its fresh span.
// Lane l sums spans l, l + 32, ... (`seismic_strided`). The whole hardware
// subgroup calls it for one row, so every logical subgroup forms the same
// total and the result is uniform across the hardware subgroup.
uint attention_visible_total(uint64_t visible, uint64_t fresh, uint64_t row, uint64_t spans) {
    uint total = 0u;
    seismic_strided(uint64_t, index, uint64_t(SEISMIC_LANE), spans + 1ul, 32ul)
        total += attention_span_length(visible, fresh, row, spans, index);
    return seismic_hardware_first(seismic_subgroup_add(total));
}

#define ATTENTION_VISIBLE_TOTAL_INLINE(VISIBLE, FRESH, ROW, SPANS, OUT_TOTAL) \
    do {                                                                      \
        const uint64_t _avt_vis = (VISIBLE);                                  \
        const uint64_t _avt_fr = (FRESH);                                     \
        const uint64_t _avt_row = (ROW);                                      \
        const uint64_t _avt_sp = (SPANS);                                     \
        uint _avt_tot = 0u;                                                   \
        seismic_strided(uint64_t, _avt_idx, uint64_t(SEISMIC_LANE), _avt_sp + 1ul, 32ul) \
            _avt_tot += attention_span_length(_avt_vis, _avt_fr, _avt_row, _avt_sp, _avt_idx); \
        (OUT_TOTAL) = seismic_hardware_first(seismic_subgroup_add(_avt_tot)); \
    } while (false)

#if SEISMIC_SUBGROUP_LANES == 32
#define ATTENTION_LOCATE_INLINE(VISIBLE, FRESH, ROW, SPANS, KEY, OUT_LOCATED) \
    do {                                                                      \
        const uint64_t _al_vis = (VISIBLE);                                   \
        const uint64_t _al_fr = (FRESH);                                      \
        const uint64_t _al_row = (ROW);                                       \
        const uint64_t _al_sp = (SPANS);                                      \
        const uint _al_key = (KEY);                                           \
        uint _al_carried = 0u;                                                \
        bool _al_done = false;                                                \
        uvec2 _al_res = uvec2(uint(_al_sp) + 1u, 0u);                         \
        for (uint64_t _al_base = 0ul; _al_base <= _al_sp && !_al_done; _al_base += 32ul) { \
            uint _al_found;                                                   \
            bool _al_hit;                                                     \
            REDUCE_LANES_LOCATE_INLINE(                                       \
                attention_span_length(_al_vis, _al_fr, _al_row, _al_sp, _al_base + SEISMIC_LANE), \
                _al_key, _al_carried, _al_found, _al_hit);                    \
            if (_al_hit) {                                                    \
                _al_res = uvec2(uint(_al_base) + _al_found, _al_carried);     \
                _al_done = true;                                              \
            }                                                                 \
        }                                                                     \
        (OUT_LOCATED) = _al_done ? _al_res : uvec2(uint(_al_sp) + 1u, _al_carried); \
    } while (false)
#else
#define ATTENTION_LOCATE_INLINE(VISIBLE, FRESH, ROW, SPANS, KEY, OUT_LOCATED) \
    do {                                                                      \
        const uint64_t _al_vis = (VISIBLE);                                   \
        const uint64_t _al_fr = (FRESH);                                      \
        const uint64_t _al_row = (ROW);                                       \
        const uint64_t _al_sp = (SPANS);                                      \
        const uint _al_key = (KEY);                                           \
        uint _al_carried = 0u;                                                \
        bool _al_located = false;                                             \
        uvec2 _al_res = uvec2(0u);                                            \
        bool _al_searching;                                                   \
        for (uint64_t _al_base = 0ul; seismic_steer(_al_searching, _al_base <= _al_sp && !_al_located); _al_base += 32ul) { \
            uint _al_found;                                                   \
            uint _al_at = _al_carried;                                        \
            bool _al_hit;                                                     \
            REDUCE_LANES_LOCATE_INLINE(                                       \
                attention_span_length(_al_vis, _al_fr, _al_row, _al_sp, _al_base + SEISMIC_LANE), \
                _al_key, _al_at, _al_found, _al_hit);                         \
            if (_al_searching) {                                              \
                _al_carried = _al_at;                                         \
                _al_res = uvec2(uint(_al_base) + _al_found, _al_at);          \
            }                                                                 \
            _al_located = _al_located || _al_hit;                             \
        }                                                                     \
        (OUT_LOCATED) = _al_located ? _al_res : uvec2(uint(_al_sp) + 1u, _al_carried); \
    } while (false)
#endif

// The span of `row` holding its key `key` and the span's first key: the first
// span s in 0..=spans whose keys end past `key`, or (spans + 1, total) when
// the row has no such key. Spans before it hold no key at or after `key`. The
// whole hardware subgroup calls it, 32 spans at a time. On 64 lanes `key` may
// differ between its logical subgroups, so the walk cannot leave at the first
// one's span: it runs until every one has found its own.
uvec2 attention_locate(uint64_t visible, uint64_t fresh, uint64_t row, uint64_t spans, uint key) {
    uint carried = 0u;
#if SEISMIC_SUBGROUP_LANES == 32
    for (uint64_t base = 0ul; base <= spans; base += 32ul) {
        uint found;
        if (reduce_lanes_locate(attention_span_length(visible, fresh, row, spans, base + SEISMIC_LANE), key, carried,
                found))
            return uvec2(uint(base) + found, carried);
    }
    return uvec2(uint(spans) + 1u, carried);
#else
    bool located = false;
    uvec2 result = uvec2(0u);
    bool searching;
    for (uint64_t base = 0ul; seismic_steer(searching, base <= spans && !located); base += 32ul) {
        uint found;
        uint at = carried;
        const bool hit =
            reduce_lanes_locate(attention_span_length(visible, fresh, row, spans, base + SEISMIC_LANE), key, at, found);
        if (searching) {
            carried = at;
            result = uvec2(uint(base) + found, at);
        }
        located = located || hit;
    }
    return located ? result : uvec2(uint(spans) + 1u, carried);
#endif
}

// A key group's cursor over its row's key sequence: its `spans` visible
// spans, its fresh span (span `spans`), then its `picks` picks (span
// `spans` + 1; a decode entry's KS). It is on span `span`, `count` keys from
// row `lo` at key offset `offset`, and holds the slab `slab` of the last
// history row it reached, rows [slab_lo, slab_hi) (none before one). The
// vector forms read a key group's keys through it in position order, so
// they take them in batches at fixed positions of the row's sequence,
// whichever of its keys are still fresh and wherever its spans, slabs and
// picks fall.
struct attention_cursor {
    uint64_t span;
    uint offset;
    uint count;
    int lo;
    uint64_t slab;
    uint64_t slab_lo;
    uint64_t slab_hi;
};

// Loads the cursor's span of `row`.
void attention_cursor_span(inout attention_cursor c, uint64_t visible, uint64_t fresh, uint64_t row,
    uint64_t spans, uint picks) {
    if (c.span > spans) {
        c.lo = 0;
        c.count = picks;
        return;
    }
    int lo, hi;
    attention_span(visible, fresh, row, spans, c.span, lo, hi);
    c.lo = lo;
    c.count = uint(max(hi - lo, 0));
}

// The cursor on key `position` of `row`'s sequence (`attention_locate`;
// past the visible keys, on the picks). The whole subgroup calls it.
attention_cursor attention_cursor_at(uint64_t visible, uint64_t fresh, uint64_t row, uint64_t spans, uint picks,
    uint position) {
    const uvec2 located = attention_locate(visible, fresh, row, spans, position);
    attention_cursor c = attention_cursor(uint64_t(located.x), located.y, 0u, 0, 0ul, 1ul, 0ul);
    attention_cursor_span(c, visible, fresh, row, spans, picks);
    return c;
}

// Moves the cursor to the span holding key `position` (at or past its own)
// and returns the key's index in that span: a history or fresh row, or the
// ordinal of a pick. The whole hardware subgroup calls it; a cursor that is
// not `live` stays where it is (its index means nothing), and the walk runs
// until every live cursor of the hardware subgroup is on its span.
uint64_t attention_cursor_to(inout attention_cursor c, uint64_t visible, uint64_t fresh, uint64_t row,
    uint64_t spans, uint picks, uint position, const bool live) {
    bool moving;
    while (seismic_steer(moving, live && position >= c.offset + c.count)) {
        if (moving) {
            c.offset += c.count;
            ++c.span;
            attention_cursor_span(c, visible, fresh, row, spans, picks);
        }
    }
    return uint64_t(c.lo) + uint64_t(position - c.offset);
}

// [`attention_cursor_to`], holding on a history row (span < spans) the
// row's slab of `slab_rows` rows; `moved` is whether that changed it (never
// for a cursor that is not `live`).
uint64_t attention_cursor_seek(inout attention_cursor c, uint64_t visible, uint64_t fresh, uint64_t row,
    uint64_t spans, uint picks, uint64_t slab_rows, uint position, const bool live, out bool moved) {
    const uint64_t index = attention_cursor_to(c, visible, fresh, row, spans, picks, position, live);
    moved = live && c.span < spans && (index < c.slab_lo || index >= c.slab_hi);
    if (moved) {
        // A key's index in its row is 32-bit (positions are), so the quotient is.
        uint64_t rest = index;
        c.slab = uint64_t(seismic_narrow_divide(rest, slab_rows));
        c.slab_lo = c.slab * slab_rows;
        c.slab_hi = c.slab_lo + slab_rows;
    }
    return index;
}

#define ATTENTION_CURSOR_AT_INLINE(VISIBLE, FRESH, ROW, SPANS, PICKS, POSITION, OUT_C) \
    do {                                                                      \
        const uint64_t _aca_vis = (VISIBLE);                                  \
        const uint64_t _aca_fr = (FRESH);                                     \
        const uint64_t _aca_row = (ROW);                                      \
        const uint64_t _aca_sp = (SPANS);                                     \
        uvec2 _aca_loc;                                                       \
        ATTENTION_LOCATE_INLINE(_aca_vis, _aca_fr, _aca_row, _aca_sp, (POSITION), _aca_loc); \
        attention_cursor _aca_c = attention_cursor(uint64_t(_aca_loc.x), _aca_loc.y, 0u, 0, 0ul, 1ul, 0ul); \
        attention_cursor_span(_aca_c, _aca_vis, _aca_fr, _aca_row, _aca_sp, (PICKS)); \
        (OUT_C) = _aca_c;                                                     \
    } while (false)

#define ATTENTION_CURSOR_TO_INLINE(C, VISIBLE, FRESH, ROW, SPANS, PICKS, POSITION, LIVE, OUT_IDX) \
    do {                                                                      \
        const uint64_t _act_vis = (VISIBLE);                                  \
        const uint64_t _act_fr = (FRESH);                                     \
        const uint64_t _act_row = (ROW);                                      \
        const uint64_t _act_sp = (SPANS);                                     \
        const uint _act_picks = (PICKS);                                      \
        const uint _act_pos = (POSITION);                                     \
        const bool _act_live = (LIVE);                                        \
        bool _act_moving;                                                     \
        while (seismic_steer(_act_moving, _act_live && _act_pos >= (C).offset + (C).count)) { \
            if (_act_moving) {                                                \
                (C).offset += (C).count;                                      \
                ++(C).span;                                                   \
                attention_cursor_span((C), _act_vis, _act_fr, _act_row, _act_sp, _act_picks); \
            }                                                                 \
        }                                                                     \
        (OUT_IDX) = uint64_t((C).lo) + uint64_t(_act_pos - (C).offset);       \
    } while (false)

#define ATTENTION_CURSOR_SEEK_INLINE(C, VISIBLE, FRESH, ROW, SPANS, PICKS, SLAB_ROWS, POSITION, LIVE, OUT_MOVED, OUT_IDX) \
    do {                                                                      \
        const uint64_t _acs_sp = (SPANS);                                     \
        const uint64_t _acs_sr = (SLAB_ROWS);                                 \
        const bool _acs_live = (LIVE);                                        \
        uint64_t _acs_idx;                                                    \
        ATTENTION_CURSOR_TO_INLINE((C), (VISIBLE), (FRESH), (ROW), _acs_sp, (PICKS), (POSITION), _acs_live, _acs_idx); \
        const bool _acs_moved = _acs_live && (C).span < _acs_sp && (_acs_idx < (C).slab_lo || _acs_idx >= (C).slab_hi); \
        if (_acs_moved) {                                                     \
            uint64_t _acs_rest = _acs_idx;                                    \
            (C).slab = uint64_t(seismic_narrow_divide(_acs_rest, _acs_sr));   \
            (C).slab_lo = (C).slab * _acs_sr;                                 \
            (C).slab_hi = (C).slab_lo + _acs_sr;                              \
        }                                                                     \
        (OUT_MOVED) = _acs_moved;                                             \
        (OUT_IDX) = _acs_idx;                                                 \
    } while (false)

// Keys per decode partition for a row seeing `total` keys: at least `span`,
// and few enough that `parts` partitions cover the row. Never zero.
uint attention_partition_span(uint total, uint span, uint parts) {
    return max(span, (total + parts - 1u) / parts);
}

// The online-softmax state of a subgroup's ATTENTION_HEADS query heads over
// its keys, in the exp2 domain, absorbing `n` (1 to 4) keys at a time. Key j
// is attended where bit j of `live` is set; another (a pick of none) scores
// -inf, so it adds nothing and a batch of none leaves the state as it is.
// `live` may differ across the hardware subgroup: a key's score is reduced
// where any of its logical subgroups attends it.
// ---------------------------------------------------------------------------
// The key-parallel decode form (`attention_decode_k8v4`'s KEYWISE parameter;
// its history part is `history_keywise_absorb`): a subgroup absorbs up to
// ATTENTION_KEYS keys at a time. Lane t scores key t for all ATTENTION_HEADS
// heads of its slice over the whole width, reading the prepared queries from
// shared memory as broadcasts, so a score needs no subgroup reduction; the
// batch takes one subgroup maximum and sum per head. Its probabilities pass
// through the subgroup's shared weights [ATTENTION_KEYS][ATTENTION_HEADS]
// (floats) to the value product, which keeps `attention_absorb`'s
// lane-owns-columns layout, so the state is the vector form's.
//
// Keywise prepared queries: [G][W] F32 (rounded to A, times scale * log2e)
// from shared float `queries`, 16-byte aligned.
#define ATTENTION_KEYS 32u

// Query head `head`'s prepared columns [column, column + 4).
vec4 attention_keywise_query(uint queries, uint head, uint column) {
    return uintBitsToFloat(ATTENTION_SH_UVEC4_LOAD((queries + head * ATTENTION_W + column) / 4u));
}

// Folds a batch of `n` keys into the online state from each lane's scores of
// its key (lanes at or past `n` hold none): per head one maximum over the
// batch; the outputs rescale, and the probabilities go to the subgroup's
// weights at shared float `weights`.
#define ATTENTION_KEYWISE_SOFTMAX_INLINE(N, SCORE, WEIGHTS, MAXIMUM, DENOMINATOR, RESULT) \
    do {                                                                      \
        const uint _aks_n = (N);                                              \
        const uint _aks_w = (WEIGHTS);                                        \
        const uint _aks_lane = SEISMIC_LANE;                                  \
        subgroupBarrier();                                                    \
        for (uint _aks_g = 0u; _aks_g < ATTENTION_HEADS; ++_aks_g) {          \
            const float _aks_sc = attn_hf_get((SCORE), _aks_g);               \
            const float _aks_prev_m = attn_hf_get((MAXIMUM), _aks_g);         \
            float _aks_bmax;                                                  \
            REDUCE_SUBGROUP_MAX_F32_INLINE(_aks_lane < _aks_n ? _aks_sc : -ATTENTION_INF, _aks_bmax); \
            const float _aks_next = max(_aks_prev_m, _aks_bmax);              \
            const float _aks_carry = _aks_next == _aks_prev_m ? 1.0 : exp2(_aks_prev_m - _aks_next); \
            const float _aks_prob = _aks_lane < _aks_n ? exp2(_aks_sc - _aks_next) : 0.0; \
            float _aks_psum;                                                  \
            REDUCE_SUBGROUP_SUM_F32_INLINE(_aks_prob, _aks_psum);             \
            attn_hf_set((DENOMINATOR), _aks_g, seismic_fma_rn(attn_hf_get((DENOMINATOR), _aks_g), _aks_carry, _aks_psum)); \
            attn_hf_set((MAXIMUM), _aks_g, _aks_next);                        \
            attn_hlv_scale_one((RESULT), _aks_g, _aks_carry);                 \
            ATTENTION_SH_F32_STORE(_aks_w + _aks_lane * ATTENTION_HEADS + _aks_g, _aks_prob); \
        }                                                                     \
        subgroupMemoryBarrierShared();                                        \
        subgroupBarrier();                                                    \
    } while (false)

// Accumulates key `key` of the batch (this lane's E value columns `v`) with
// its weights into the outputs.
void attention_keywise_accumulate_lv(uint weights, uint key, attn_lv v, inout attn_hlv result) {
    attn_hf p = attn_hf_splat(0.0);
    if (ATTENTION_HEADS % 4u == 0u) {
        for (uint g = 0u; g < ATTENTION_HEADS; g += 4u) {
            const vec4 four = uintBitsToFloat(ATTENTION_SH_UVEC4_LOAD((weights + key * ATTENTION_HEADS + g) / 4u));
            attn_hf_set(p, g + 0u, four.x);
            attn_hf_set(p, g + 1u, four.y);
            attn_hf_set(p, g + 2u, four.z);
            attn_hf_set(p, g + 3u, four.w);
        }
    } else {
        for (uint g = 0u; g < ATTENTION_HEADS; ++g)
            attn_hf_set(p, g, ATTENTION_SH_F32_LOAD(weights + key * ATTENTION_HEADS + g));
    }
    for (uint g = 0u; g < ATTENTION_HEADS; ++g)
        attn_hlv_fma_one(result, g, attn_hf_get(p, g), v);
}

// One attended column of query head `head` (a global query head, kv head *
// G + local): its unnormalized output `accumulated` over its softmax state's
// `denominator`, both relative to the state's `maximum` in the exp2 domain of
// the scores (scale * log2 e folded into the query). With sinks, the head's
// sink logit s (natural-log domain of the scaled scores) adds exp(s - m) =
// exp2(s log2 e - maximum) to the denominator; a head that read no key
// (maximum -inf) attends to zero.
float attention_attended(float accumulated, float maximum, float denominator, uint64_t head) {
    if (ATTENTION_SINKS) {
        if (maximum == -ATTENTION_INF)
            return 0.0;
        denominator += exp2(element_f32_at(ATTENTION_SINK_BUFFER + head * 4ul) * ATTENTION_LOG2E - maximum);
    }
    return seismic_div_rn(accumulated, max(denominator, 1e-30));
}

// Reciprocal normalizer of `attention_attended` (0 when a sinked head read no
// key).
float attention_inv_divisor(float maximum, float denominator, uint64_t head) {
    if (ATTENTION_SINKS) {
        if (maximum == -ATTENTION_INF)
            return 0.0;
        denominator += exp2(element_f32_at(ATTENTION_SINK_BUFFER + head * 4ul) * ATTENTION_LOG2E - maximum);
    }
    return seismic_div_rn(1.0, max(denominator, 1e-30));
}

// Maximum partition count whose merge weights are hoisted into shared memory:
// each head holds up to 256 weights plus (maximum, denominator, inv_divisor)
// in `seismic_shared_f32` (260 floats, 16-byte aligned).
#define ATTENTION_MERGE_SHARED_MAX 256u
#define ATTENTION_MERGE_SHARED_STRIDE 260u

// Subgroup-cooperative partition weights for `count` (<= ATTENTION_MERGE_SHARED_MAX)
// partial states at `statistics`: writes weights[0..count-1] (0 for empty
// partitions), maximum (+256), denominator (+257), and inv_divisor (+258) at
// `shared_base` (via `ATTENTION_SH_F32_STORE`). Every lane of the calling logical
// subgroup calls it convergently; only logical subgroups with `publish` write
// to shared memory.
#define ATTENTION_MERGE_WEIGHTS_INLINE(STATISTICS, FIRST, STRIDE, COUNT, HEAD, SHARED_BASE, PUBLISH) \
    do {                                                                      \
        const uint64_t _amw_stats = (STATISTICS);                             \
        const uint64_t _amw_first = (FIRST);                                  \
        const uint64_t _amw_stride = (STRIDE);                                \
        const uint _amw_count = (COUNT);                                      \
        const uint64_t _amw_head = (HEAD);                                    \
        const uint _amw_sb = (SHARED_BASE);                                   \
        const bool _amw_pub = (PUBLISH);                                      \
        const uint _amw_lane = SEISMIC_LANE;                                  \
        float _amw_max;                                                       \
        float _amw_den;                                                       \
        if (_amw_count <= 32u) {                                              \
            float _amw_m = -ATTENTION_INF;                                    \
            float _amw_d = 0.0;                                               \
            if (_amw_lane < _amw_count) {                                     \
                const uint64_t _amw_slot = _amw_first + uint64_t(_amw_lane) * _amw_stride; \
                const uvec2 _amw_pair = element_uvec2_at(_amw_stats + _amw_slot * 8ul); \
                _amw_m = uintBitsToFloat(_amw_pair.x);                        \
                _amw_d = uintBitsToFloat(_amw_pair.y);                        \
            }                                                                 \
            REDUCE_SUBGROUP_MAX_F32_INLINE(_amw_d > 0.0 ? _amw_m : -ATTENTION_INF, _amw_max); \
            const float _amw_w = _amw_d > 0.0 ? exp2(_amw_m - _amw_max) : 0.0; \
            if (_amw_pub && _amw_lane < _amw_count)                           \
                ATTENTION_SH_F32_STORE(_amw_sb + _amw_lane, _amw_w);          \
            REDUCE_SUBGROUP_SUM_F32_INLINE(_amw_d > 0.0 ? _amw_d * _amw_w : 0.0, _amw_den); \
        } else {                                                              \
            float _amw_lmax = -ATTENTION_INF;                                 \
            seismic_strided(uint, _amw_p, _amw_lane, _amw_count, 32u) {       \
                const uint64_t _amw_slot = _amw_first + uint64_t(_amw_p) * _amw_stride; \
                const uvec2 _amw_pair = element_uvec2_at(_amw_stats + _amw_slot * 8ul); \
                if (uintBitsToFloat(_amw_pair.y) > 0.0)                       \
                    _amw_lmax = max(_amw_lmax, uintBitsToFloat(_amw_pair.x)); \
            }                                                                 \
            REDUCE_SUBGROUP_MAX_F32_INLINE(_amw_lmax, _amw_max);              \
            float _amw_lden = 0.0;                                            \
            seismic_strided(uint, _amw_p, _amw_lane, _amw_count, 32u) {       \
                const uint64_t _amw_slot = _amw_first + uint64_t(_amw_p) * _amw_stride; \
                const uvec2 _amw_pair = element_uvec2_at(_amw_stats + _amw_slot * 8ul); \
                const float _amw_d = uintBitsToFloat(_amw_pair.y);            \
                float _amw_w = 0.0;                                           \
                if (_amw_d > 0.0) {                                           \
                    _amw_w = exp2(uintBitsToFloat(_amw_pair.x) - _amw_max);   \
                    _amw_lden = seismic_fma_rn(_amw_d, _amw_w, _amw_lden);    \
                }                                                             \
                if (_amw_pub)                                                 \
                    ATTENTION_SH_F32_STORE(_amw_sb + _amw_p, _amw_w);         \
            }                                                                 \
            REDUCE_SUBGROUP_SUM_F32_INLINE(_amw_lden, _amw_den);              \
        }                                                                     \
        if (_amw_pub && _amw_lane == 0u) {                                    \
            ATTENTION_SH_F32_STORE(_amw_sb + ATTENTION_MERGE_SHARED_MAX, _amw_max); \
            ATTENTION_SH_F32_STORE(_amw_sb + ATTENTION_MERGE_SHARED_MAX + 1u, _amw_den); \
            ATTENTION_SH_F32_STORE(_amw_sb + ATTENTION_MERGE_SHARED_MAX + 2u, \
                attention_inv_divisor(_amw_max, _amw_den, _amw_head));        \
        }                                                                     \
    } while (false)

// Accumulates `count` partial states for one `column` using precomputed
// weights at `shared_base`, skipping zero-weight partitions.
float attention_merge_accumulate(uint64_t partials, uint64_t first, uint64_t stride, uint count, uint column,
    uint shared_base) {
    float accumulated = 0.0;
    for (uint p = 0u; p < count; ++p) {
        const float weight = ATTENTION_SH_F32_LOAD(shared_base + p);
        if (weight > 0.0) {
            const uint64_t slot = first + uint64_t(p) * stride;
            accumulated = seismic_fma_rn(element_f32_at(partials + (slot * ATTENTION_W + column) * 4ul), weight, accumulated);
        }
    }
    return accumulated;
}

// The fixed-order merge of `count` partial attention states for one column:
// state p is slot first + p * stride, with its unnormalized output at
// partials[slot * W + column] (relative to its maximum) and (maximum,
// denominator) at statistics[slot * 2]. Empty states (denominator 0) are
// skipped. Returns (maximum, denominator, accumulated), the sums relative to
// the maximum (0 with no non-empty state).
vec3 attention_merge_state(uint64_t partials, uint64_t statistics, uint64_t first, uint64_t stride, uint count,
    uint column) {
    float maximum = -ATTENTION_INF;
    for (uint p = 0u; p < count; ++p) {
        const uint64_t slot = first + uint64_t(p) * stride;
        const uvec2 pair = element_uvec2_at(statistics + slot * 8ul);
        if (uintBitsToFloat(pair.y) > 0.0)
            maximum = max(maximum, uintBitsToFloat(pair.x));
    }
    float denominator = 0.0;
    float accumulated = 0.0;
    for (uint p = 0u; p < count; ++p) {
        const uint64_t slot = first + uint64_t(p) * stride;
        const uvec2 pair = element_uvec2_at(statistics + slot * 8ul);
        const float d = uintBitsToFloat(pair.y);
        if (d > 0.0) {
            const float weight = exp2(uintBitsToFloat(pair.x) - maximum);
            denominator = seismic_fma_rn(d, weight, denominator);
            accumulated = seismic_fma_rn(element_f32_at(partials + (slot * ATTENTION_W + column) * 4ul), weight, accumulated);
        }
    }
    return vec3(maximum, denominator, accumulated);
}

// `attention_merge_state` attended: a column with no state attends to zero;
// with sinks, query head `head`'s sink joins the denominator
// (`attention_attended`).
float attention_merge(uint64_t partials, uint64_t statistics, uint64_t first, uint64_t stride, uint count, uint column,
    uint64_t head) {
    const vec3 merged = attention_merge_state(partials, statistics, first, stride, count, column);
    return attention_attended(merged.z, merged.x, merged.y, head);
}

// Vector-form subgroups: subgroup sg holds the ATTENTION_HEADS query heads of
// slice sg % slices of its workgroup's ATTENTION_HEAD_GROUP (heads slice *
// ATTENTION_HEADS ..) over key group sg / slices, one of subgroups / slices
// contiguous sub-ranges of the partition (`attention_key_range`). Every key
// is read by one subgroup per slice.
uint attention_slices() { return ATTENTION_HEAD_GROUP / ATTENTION_HEADS; }
uint attention_slice(uint sg) { return sg % attention_slices(); }
uint attention_key_group(uint sg) { return sg / attention_slices(); }
uint attention_key_groups() { return SEISMIC_SUBGROUPS / attention_slices(); }

// Key group `group`'s sub-range of the partition [lo, hi): its first and end
// key, of ceil((hi - lo) / groups) keys, the last shorter or empty.
uvec2 attention_key_range(uint lo, uint hi, uint group) {
    const uint sub = (hi - lo + attention_key_groups() - 1u) / attention_key_groups();
    const uint first = min(lo + group * sub, hi);
    return uvec2(first, min(first + sub, hi));
}

// The maximum over the key groups of one slice of its local head h's states.
float attention_slice_maximum(uint states, uint slice, uint h) {
    float maximum = -ATTENTION_INF;
    for (uint group = 0u; group < attention_key_groups(); ++group) {
        const uint at = states + ((group * attention_slices() + slice) * ATTENTION_HEADS + h) * 2u;
        if (ATTENTION_SH_F32_LOAD(at + 1u) > 0.0)
            maximum = max(maximum, ATTENTION_SH_F32_LOAD(at));
    }
    return maximum;
}

// Publishes one decode partition (inlined into entry body so barriers stay out
// of non-inlined helpers under `inline_calls = false`, Issue #716).
#define ATTENTION_PUBLISH_INLINE(MAXIMUM, DENOMINATOR, RESULT, STATES, COLUMNS, PARTIALS, STATISTICS, FIRST, PARTS) \
    do {                                                                      \
        const uint _ap_states = (STATES);                                     \
        const uint _ap_columns = (COLUMNS);                                   \
        const uint64_t _ap_partials = (PARTIALS);                             \
        const uint64_t _ap_statistics = (STATISTICS);                         \
        const uint64_t _ap_first = (FIRST);                                   \
        const uint _ap_parts = (PARTS);                                       \
        const uint _ap_sg = SEISMIC_SUBGROUP, _ap_lane = SEISMIC_LANE;        \
        const uint _ap_thread = SEISMIC_THREAD;                               \
        const uint _ap_slices = attention_slices();                           \
        if (_ap_lane == 0u) {                                                 \
            for (uint _ap_h = 0u; _ap_h < ATTENTION_HEADS; ++_ap_h) {         \
                ATTENTION_SH_F32_STORE(_ap_states + (_ap_sg * ATTENTION_HEADS + _ap_h) * 2u, attn_hf_get((MAXIMUM), _ap_h)); \
                ATTENTION_SH_F32_STORE(_ap_states + (_ap_sg * ATTENTION_HEADS + _ap_h) * 2u + 1u, attn_hf_get((DENOMINATOR), _ap_h)); \
            }                                                                 \
        }                                                                     \
        barrier();                                                            \
        for (uint _ap_h = 0u; _ap_h < ATTENTION_HEADS; ++_ap_h) {             \
            const float _ap_pmax = attention_slice_maximum(_ap_states, attention_slice(_ap_sg), _ap_h); \
            const float _ap_den = attn_hf_get((DENOMINATOR), _ap_h);          \
            const float _ap_weight = _ap_den > 0.0 ? exp2(attn_hf_get((MAXIMUM), _ap_h) - _ap_pmax) : 0.0; \
            const attn_lv _ap_res = attn_hlv_get((RESULT), _ap_h);            \
            for (uint _ap_i = 0u; _ap_i < ATTENTION_E; ++_ap_i)               \
                ATTENTION_SH_F32_STORE(_ap_columns + _ap_sg * ATTENTION_W + _ap_lane * ATTENTION_E + _ap_i, \
                    attn_lv_get(_ap_res, _ap_i) * _ap_weight);                \
            barrier();                                                        \
            for (uint _ap_item = _ap_thread; _ap_item < _ap_slices * ATTENTION_W; _ap_item += gl_WorkGroupSize.x) { \
                const uint _ap_slice = _ap_item / ATTENTION_W, _ap_col = _ap_item % ATTENTION_W; \
                float _ap_sum = 0.0;                                          \
                for (uint _ap_group = 0u; _ap_group < attention_key_groups(); ++_ap_group) \
                    _ap_sum += ATTENTION_SH_F32_LOAD(_ap_columns + (_ap_group * _ap_slices + _ap_slice) * ATTENTION_W + _ap_col); \
                const uint64_t _ap_slot = _ap_first + uint64_t(_ap_slice * ATTENTION_HEADS + _ap_h) * _ap_parts; \
                element_f32_put(_ap_partials + (_ap_slot * ATTENTION_W + _ap_col) * 4ul, _ap_sum); \
            }                                                                 \
            if (_ap_lane == 0u && _ap_sg < _ap_slices) {                      \
                const uint _ap_slice = _ap_sg;                                \
                const float _ap_smax = _ap_pmax;                              \
                float _ap_tden = 0.0;                                         \
                for (uint _ap_group = 0u; _ap_group < attention_key_groups(); ++_ap_group) { \
                    const uint _ap_at = _ap_states + ((_ap_group * _ap_slices + _ap_slice) * ATTENTION_HEADS + _ap_h) * 2u; \
                    const float _ap_d = ATTENTION_SH_F32_LOAD(_ap_at + 1u);   \
                    if (_ap_d > 0.0)                                          \
                        _ap_tden = seismic_fma_rn(_ap_d, exp2(ATTENTION_SH_F32_LOAD(_ap_at) - _ap_smax), _ap_tden); \
                }                                                             \
                const uint64_t _ap_slot = _ap_first + uint64_t(_ap_slice * ATTENTION_HEADS + _ap_h) * _ap_parts; \
                const uint64_t _ap_sat = _ap_statistics + _ap_slot * 8ul;     \
                if ((_ap_sat & 7ul) == 0ul) {                                 \
                    element_uvec2_put(_ap_sat, floatBitsToUint(vec2(_ap_smax, _ap_tden))); \
                } else {                                                      \
                    element_f32_put(_ap_sat, _ap_smax);                       \
                    element_f32_put(_ap_sat + 4ul, _ap_tden);                 \
                }                                                             \
            }                                                                 \
            barrier();                                                        \
        }                                                                     \
    } while (false)

// The store of one attended column of query head `head` of `row` times its
// output gate: value column % count of the head's ATTENTION_I interleaved
// gate columns (after its W query columns in `query`) or its ATTENTION_U
// separate ones (in `gate`); sigmoid, or softplus under ATTENTION_SOFTPLUS.
void attention_store_gated(uint64_t query, uint64_t gate, Out result, uint64_t row, uint64_t head, uint column,
    float attended) {
    const uint64_t heads = uint64_t(ATTENTION_KV * ATTENTION_G);
    float value = attended;
    if (ATTENTION_I > 0u || ATTENTION_U > 0u) {
        const float g = ATTENTION_I > 0u
            ? element_at(ACTIVATION_A, query, (row * heads + head) * ATTENTION_QUERY_STRIDE + ATTENTION_W + column)
            : element_at(ACTIVATION_A, gate, (row * heads + head) * ATTENTION_U + column % max(ATTENTION_U, 1u));
        value = ATTENTION_SOFTPLUS ? attended * (max(g, 0.0) + log(1.0 + exp(-abs(g))))
                                   : seismic_div_rn(attended, 1.0 + exp(-g));
    }
    out_put(result, (row * heads + head) * ATTENTION_W + column, value);
}

// The merge launches' workgroup (query heads, row): ATTENTION_MERGE_HEADS
// query heads of W invocations each, one per column. Two where W is an odd
// number of 32-lane subgroups, so the workgroup is whole 64-lane hardware
// subgroups and every merge holds one subgroup per 32 columns on both widths.
#define ATTENTION_MERGE_HEADS (1u + (ATTENTION_W / 32u) % 2u)

// The invocation's (query head, column) in a merge workgroup; the column is
// W, no column, for the pair's second head past the last. Indexed by
// `SEISMIC_SUBGROUP` and `SEISMIC_LANE` so `head` is statically uniform across
// each 32-lane logical subgroup.
uvec2 attention_merge_place() {
    const uint head_subgroups = ATTENTION_W / 32u;
    const uint head = gl_WorkGroupID.x * ATTENTION_MERGE_HEADS + SEISMIC_SUBGROUP / head_subgroups;
    const bool live = ATTENTION_MERGE_HEADS == 1u || head < ATTENTION_KV * ATTENTION_G;
    const uint column = (SEISMIC_SUBGROUP % head_subgroups) * 32u + SEISMIC_LANE;
    return uvec2(head, live ? column : ATTENTION_W);
}

#define ATTENTION_MERGE_GROUP_INLINE(PARTIALS, STATISTICS, FIRST, STRIDE, COUNT, COLUMN, HEAD, BASE_FIRST, BASE_HEAD, OUT_ATTENDED) \
    do {                                                                      \
        const uint64_t _amg_p = (PARTIALS);                                   \
        const uint64_t _amg_s = (STATISTICS);                                 \
        const uint64_t _amg_first = (FIRST);                                  \
        const uint64_t _amg_stride = (STRIDE);                                \
        const uint _amg_count = (COUNT);                                      \
        const uint _amg_col = (COLUMN);                                       \
        const uint64_t _amg_head = (HEAD);                                    \
        const uint64_t _amg_bf = (BASE_FIRST);                                \
        const uint64_t _amg_bh = (BASE_HEAD);                                 \
        if (_amg_count <= ATTENTION_MERGE_SHARED_MAX) {                       \
            const uint _amg_hsg = ATTENTION_W / 32u;                          \
            const uint _amg_lhead = SEISMIC_SUBGROUP / _amg_hsg;              \
            const uint _amg_sb = _amg_lhead * ATTENTION_MERGE_SHARED_STRIDE;  \
            const uint64_t _amg_sg_head = _amg_bh + uint64_t(_amg_lhead);     \
            const bool _amg_live = ATTENTION_MERGE_HEADS == 1u || _amg_sg_head < uint64_t(ATTENTION_KV * ATTENTION_G); \
            bool _amg_merging;                                                \
            if (seismic_steer(_amg_merging, SEISMIC_SUBGROUP % _amg_hsg == 0u && _amg_live)) \
                ATTENTION_MERGE_WEIGHTS_INLINE(_amg_s, _amg_live ? _amg_first : _amg_bf, _amg_stride, _amg_count, \
                    _amg_live ? _amg_sg_head : _amg_bh, _amg_sb, _amg_merging); \
            barrier();                                                        \
            if (!_amg_live) {                                                 \
                (OUT_ATTENDED) = 0.0;                                         \
            } else {                                                          \
                const float _amg_acc = attention_merge_accumulate(_amg_p, _amg_first, _amg_stride, _amg_count, _amg_col, _amg_sb); \
                (OUT_ATTENDED) = _amg_acc * ATTENTION_SH_F32_LOAD(_amg_sb + ATTENTION_MERGE_SHARED_MAX + 2u); \
            }                                                                 \
        } else if (_amg_col >= ATTENTION_W) {                                 \
            (OUT_ATTENDED) = 0.0;                                             \
        } else {                                                              \
            (OUT_ATTENDED) = attention_merge(_amg_p, _amg_s, _amg_first, _amg_stride, _amg_count, _amg_col, _amg_head); \
        }                                                                     \
    } while (false)

#define ATTENTION_DECODE_GATE_INLINE(QUERY, GATE, VISIBLE, FRESH, RESULT, PARTIALS, STATISTICS, SPANS, PICKS, HEAD, ROW, COLUMN, SPAN, PARTS) \
    do {                                                                      \
        const uint64_t _adg_row = (ROW);                                      \
        const uint64_t _adg_head = (HEAD);                                    \
        const uint _adg_col = (COLUMN);                                       \
        const uint _adg_parts = (PARTS);                                      \
        uint _adg_vis_tot;                                                    \
        ATTENTION_VISIBLE_TOTAL_INLINE((VISIBLE), (FRESH), _adg_row, (SPANS), _adg_vis_tot); \
        const uint _adg_total = _adg_vis_tot + (PICKS);                       \
        const uint _adg_skeys = attention_partition_span(_adg_total, (SPAN), _adg_parts); \
        const uint _adg_used = (_adg_total + _adg_skeys - 1u) / _adg_skeys;   \
        const uint64_t _adg_bhead = uint64_t(gl_WorkGroupID.x) * ATTENTION_MERGE_HEADS; \
        float _adg_attended;                                                  \
        ATTENTION_MERGE_GROUP_INLINE((PARTIALS), (STATISTICS),                \
            (_adg_row * ATTENTION_KV * ATTENTION_G + _adg_head) * _adg_parts, 1ul, _adg_used, _adg_col, _adg_head, \
            (_adg_row * ATTENTION_KV * ATTENTION_G + _adg_bhead) * _adg_parts, _adg_bhead, _adg_attended); \
        if (_adg_col < ATTENTION_W)                                           \
            attention_store_gated((QUERY), (GATE), (RESULT), _adg_row, _adg_head, _adg_col, _adg_attended); \
    } while (false)

// The output rotary (RO = 1), after every query head's output is stored in
// `result` ([rows][KV * G][W] activations): workgroup (row, query head),
// invocation `pair` turns its pair of the published row back by the row's
// negated angles (the portable `output_rotary`), in F32, and publishes it
// again. Every attention entry with the output rotary launches it last.
void attention_rotate_output(Out result, uint64_t coordinates, uint64_t components, uint64_t frequencies,
    uint64_t amplitudes) {
    const uint64_t row = gl_WorkGroupID.x;
    const uint64_t head = gl_WorkGroupID.y;
    const uint pair = gl_LocalInvocationIndex;
    if (pair >= ATTENTION_P)
        return;
    float cosine, sine;
    rotary_turn(coordinates + row * 16ul, 1ul, components, 1ul, frequencies, 1ul, amplitudes, 1ul, pair, cosine, sine);
    const rotary_layout pairs = ATTENTION_ROTARY;
    const uint lo = rotary_leading(pair, pairs);
    const uint hi = rotary_partner(lo, pairs.p, pairs.first, pairs.adjacent != 0u);
    const uint64_t row_at = (row * uint64_t(ATTENTION_KV * ATTENTION_G) + head) * ATTENTION_W;
    const float low = out_at(result, row_at + lo);
    const float high = out_at(result, row_at + hi);
    out_put(result, row_at + lo, low * cosine + high * sine);
    out_put(result, row_at + hi, high * cosine - low * sine);
}
