// The two forms of attention history: dense (rows of A) and affine K8/V4
// (`attention_*_k8v4`). The counterpart of the affine part of
// `metal/lib/attention/attention.h`.
//
// An affine (history row, kv head) vector is a code row of W * B / 32 u32
// words (code i at bits B * (i % (32 / B)) of word i / (32 / B)) plus one f16
// (scale, zero) pair per group of HISTORY_GROUP consecutive columns, pairs in
// group order; its decoded value is code * scale + zero with its group's
// pair. Keys use 8-bit codes, values 4-bit codes. A lane holding E = W / 32
// columns of a vector owns E * B code bits: whole words when E * B >= 32,
// else a power-of-two part of a word shared with its neighbours (W is a power
// of two); its columns lie in one group, shared by HISTORY_GROUP / E lanes.
//
// `attention_history` names an entry's history planes: the floating planes
// (dense rows, affine coefficient pairs) by the entry's owner handles
// (`SEISMIC_OUT_*`), written through and read from `history_out` handles; the
// affine u32 code planes by their slab address tables. Its sealed descriptor
// selects Dense or affine at compilation, with no independent form flag.
//
// This file is independent of any entry ABI.
#include <seismic/slab.glsl>
#include "attention.glsl"
#include "flash.glsl"

#ifdef ATTENTION_AFFINE_HISTORY
// Affine history holds a value plane: `history_hold` encodes a value at value
// bits, so a stored-key form (VK, static) would encode its key there.
#if !defined(SEISMIC_STATIC_VK) || SEISMIC_STATIC_VK != 0
#error "affine attention history requires a static VK == 0"
#endif
// The codec's code bits and its columns per (scale, zero) pair
// (attention.seismic's AFFINE_*); the (scale, zero) pairs per vector; the
// lanes sharing one.
#define HISTORY_KEY_BITS uint(SEISMIC_CONST_AFFINE_KEY_BITS)
#define HISTORY_VALUE_BITS uint(SEISMIC_CONST_AFFINE_VALUE_BITS)
#define HISTORY_GROUP uint(SEISMIC_CONST_AFFINE_GROUP)
#define HISTORY_PAIRS (ATTENTION_W / HISTORY_GROUP)
#define HISTORY_PAIR_LANES (HISTORY_GROUP / ATTENTION_E)
// The words a lane's codes of one vector span (keys, the wider codes), at
// least the two eight key codes take (`history_piece`).
#define HISTORY_LANE_WORDS (ATTENTION_E * HISTORY_KEY_BITS > 64u ? ATTENTION_E * HISTORY_KEY_BITS / 32u : 2u)
// The 16-byte pieces of a key's code row.
#define HISTORY_KEY_PIECES (ATTENTION_W * HISTORY_KEY_BITS / 128u)
// The keywise path (`history_keywise_*`) reads a group's key codes as two
// 16-byte pieces of four codes a word, against four query columns at a time.
#if SEISMIC_CONST_AFFINE_KEY_BITS != 8 || SEISMIC_CONST_AFFINE_GROUP != 32
#error "the keywise path reads a group of 32 8-bit key codes"
#endif
#ifdef SEISMIC_STATIC_P
#define HISTORY_STATIC_W (2 * SEISMIC_STATIC_P + SEISMIC_STATIC_S)
#if HISTORY_STATIC_W > 512
#error "affine history supports ATTENTION_W <= 512"
#endif
#endif


#endif
#ifndef ATTENTION_AFFINE_HISTORY
struct attention_history {
    SlabOut key;                  // [T, KV, W] A
    SlabOut value;
    uint64_t slab_rows;
};

// A stored-key history's values are its key plane (it has no value plane).
attention_history attention_dense_history(SlabOut key, SlabOut value) {
    return attention_history(key, ATTENTION_STORED_KEY ? key : value, SEISMIC_PARAM_SLAB_ROWS);
}
#else
struct attention_history {
    uint64_t key_codes;           // [T, KV, code words] u32 (address table)
    uint64_t value_codes;
    SlabOut key_coefficients;     // [T, KV, 2 * HISTORY_PAIRS] f16
    SlabOut value_coefficients;
    uint64_t slab_rows;
};

attention_history attention_affine_history(uint64_t key_codes, SlabOut key_coefficients, uint64_t value_codes,
    SlabOut value_coefficients) {
    return attention_history(key_codes, value_codes, key_coefficients, value_coefficients, SEISMIC_PARAM_SLAB_ROWS);
}
#endif


uint64_t history_address(uint64_t table, uint64_t row, uint64_t slab_rows, uint64_t row_bytes,
    uint64_t head_bytes, uint kv_head) {
    return slab_row(table, uint(row), uint(slab_rows), row_bytes) + uint64_t(kv_head) * head_bytes;
}

// The handle of a (history row, kv head) vector of the floating plane
// `plane`, its slab quotient and remainder in 32 bits as `history_address`'s.
Out history_out(SlabOut plane, uint64_t row, uint64_t slab_rows, uint64_t row_elements, uint64_t head_elements,
    uint kv_head) {
    return out_offset(slab_out_row(plane, uint(row), uint(slab_rows), row_elements), uint64_t(kv_head) * head_elements);
}

// ---------------------------------------------------------------------------
// The affine codec.

#ifdef ATTENTION_AFFINE_HISTORY
uint history_levels(const uint b) { return (1u << b) - 1u; }
uint history_row_words(const uint b) { return ATTENTION_W * b / 32u; }

// This lane's codes of one vector's code row at byte address `row`, shifted so
// its code i sits at bits B * i of word (i * B) / 32.
uvec4 history_lane_load(const uint b, uint64_t row, uint lane) {
    const uint bits = ATTENTION_E * b;
    if (bits == 128u) {
        return element_uvec4_at(row + uint64_t(lane) * 16ul);
    } else if (bits == 64u) {
        const uvec2 pair = element_uvec2_at(row + uint64_t(lane) * 8ul);
        return uvec4(pair.x, pair.y, 0u, 0u);
    } else if (bits == 32u) {
        return uvec4(element_u32_at(row + uint64_t(lane) * 4ul), 0u, 0u, 0u);
    } else {
        return uvec4(element_u32_at(row + uint64_t(lane * bits / 32u) * 4ul) >> ((lane * bits) % 32u), 0u, 0u, 0u);
    }
}

// The B-bit code at bit `shift` of `word`, as F32 (exact). The code becomes
// the top mantissa bits of 1 + code / 2^B, which one exact FMA rescales:
// shifts and a logic op instead of an integer conversion (a quarter-rate
// instruction on NVIDIA hardware).
float history_code_at(const uint b, uint word, const uint shift) {
    const uint top = 23u - b;
    const uint placed = shift <= top ? word << (top - shift) : word >> (shift - top);
    const float mantissa = uintBitsToFloat((placed & (history_levels(b) << top)) | 0x3f800000u);
    return seismic_fma_rn(mantissa, float(1u << b), -float(1u << b));
}

// Code i of this lane's columns, as F32 (exact).
float history_code(const uint b, uvec4 w, uint i) {
    return history_code_at(b, attn_uv4_get(w, (i * b) / 32u), (i * b) % 32u);
}

// Code i of this lane's codes decoded with its group's pair `sz` (scale,
// zero): code * scale + zero, one F32 FMA. Every read of an affine element
// decodes through it.
float history_decoded(const uint b, uvec4 w, vec2 sz, uint i) {
    return seismic_fma_rn(history_code(b, w, i), sz.x, sz.y);
}

attn_lv history_code_lv(const uint b, uvec4 w) {
    attn_lv x = attn_lv_zero();
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(x, i, history_code(b, w, i));
    return x;
}

attn_lv history_decode_lv(const uint b, uvec4 w, vec2 sz) {
    attn_lv x = attn_lv_zero();
    for (uint i = 0u; i < ATTENTION_E; ++i)
        attn_lv_set(x, i, history_decoded(b, w, sz, i));
    return x;
}

// Pure leaf quantization finish after subgroup min/max across HISTORY_PAIR_LANES.
void history_quantize_finish(const uint b, attn_lv x, float low, float high, out uvec4 w, out vec2 sz) {
    const uint levels = history_levels(b);
    float zero, scale;
    if (!isinf(low) && !isnan(low) && !isinf(high) && !isnan(high)) {
        const float clow = clamp(low, -65504.0, 65504.0);
        const float chigh = clamp(high, -65504.0, 65504.0);
        zero = element_round(ELEMENT_F16, clow);
        scale = element_round(ELEMENT_F16, seismic_div_rn(chigh - clow, float(levels)));
        if (seismic_fma_rn(float(levels), scale, zero) > 65504.0) {
            scale = element_round(ELEMENT_F16, seismic_div_rn(65504.0 - zero, float(levels)));
            if (seismic_fma_rn(float(levels), scale, zero) > 65504.0) {
                const uint bits = floatBitsToUint(scale);
                const uint exp = (bits >> 23u) & 255u;
                const float ulp = (bits & 0x7fffffu) != 0u
                    ? uintBitsToFloat((exp - 10u) << 23u)
                    : uintBitsToFloat((exp - 11u) << 23u);
                scale = element_round(ELEMENT_F16, scale - ulp);
            }
        }
    } else {
        zero = element_round(ELEMENT_F16, low);
        scale = element_round(ELEMENT_F16, seismic_div_rn(high - low, float(levels)));
    }
    const float inverse = scale > 0.0 ? seismic_div_rn(1.0, scale) : 0.0;
    w = uvec4(0u);
    for (uint i = 0u; i < ATTENTION_E; ++i) {
        const float t = seismic_fma_rn(attn_lv_get(x, i) - zero, inverse, 0.5);
        const uint c = min(uint(max(t, 0.0)), levels);
        attn_uv4_or(w, (i * b) / 32u, c << ((i * b) % 32u));
    }
    sz = vec2(scale, zero);
}

#define HISTORY_QUANTIZE_INLINE(B, X_LV, OUT_W, OUT_SZ)                      \
    do {                                                                     \
        float _hqi_low, _hqi_high;                                           \
        attn_lv_minmax((X_LV), _hqi_low, _hqi_high);                         \
        if (1u < HISTORY_PAIR_LANES)  { _hqi_low = min(_hqi_low, subgroupShuffleXor(_hqi_low, 1u));  _hqi_high = max(_hqi_high, subgroupShuffleXor(_hqi_high, 1u)); } \
        if (2u < HISTORY_PAIR_LANES)  { _hqi_low = min(_hqi_low, subgroupShuffleXor(_hqi_low, 2u));  _hqi_high = max(_hqi_high, subgroupShuffleXor(_hqi_high, 2u)); } \
        if (4u < HISTORY_PAIR_LANES)  { _hqi_low = min(_hqi_low, subgroupShuffleXor(_hqi_low, 4u));  _hqi_high = max(_hqi_high, subgroupShuffleXor(_hqi_high, 4u)); } \
        if (8u < HISTORY_PAIR_LANES)  { _hqi_low = min(_hqi_low, subgroupShuffleXor(_hqi_low, 8u));  _hqi_high = max(_hqi_high, subgroupShuffleXor(_hqi_high, 8u)); } \
        if (16u < HISTORY_PAIR_LANES) { _hqi_low = min(_hqi_low, subgroupShuffleXor(_hqi_low, 16u)); _hqi_high = max(_hqi_high, subgroupShuffleXor(_hqi_high, 16u)); } \
        history_quantize_finish((B), (X_LV), _hqi_low, _hqi_high, (OUT_W), (OUT_SZ)); \
    } while (false)

#define HISTORY_LANE_WORDS_STEP(OFF, SHARING, JOINED)                        \
    do {                                                                     \
        bool _hlws_j;                                                        \
        if (seismic_steer(_hlws_j, (OFF) < (SHARING))) {                     \
            const uint _hlws_o = subgroupShuffleXor((JOINED), (OFF));        \
            if (_hlws_j)                                                     \
                (JOINED) |= _hlws_o;                                         \
        }                                                                    \
    } while (false)

#define HISTORY_LANE_WORDS_INLINE(B, W_UV4, LANE, OUT_WORDS)                 \
    do {                                                                     \
        const uint _hlw_bits = ATTENTION_E * (B);                            \
        const uint _hlw_lane = (LANE);                                       \
        bool _hlw_shares;                                                    \
        if (seismic_steer(_hlw_shares, _hlw_bits < 32u)) {                   \
            const uint _hlw_sharing = _hlw_shares ? 32u / _hlw_bits : 1u;    \
            uint _hlw_joined = (W_UV4).x << ((_hlw_lane % _hlw_sharing) * _hlw_bits); \
            HISTORY_LANE_WORDS_STEP(1u, _hlw_sharing, _hlw_joined);          \
            HISTORY_LANE_WORDS_STEP(2u, _hlw_sharing, _hlw_joined);          \
            HISTORY_LANE_WORDS_STEP(4u, _hlw_sharing, _hlw_joined);          \
            HISTORY_LANE_WORDS_STEP(8u, _hlw_sharing, _hlw_joined);          \
            HISTORY_LANE_WORDS_STEP(16u, _hlw_sharing, _hlw_joined);         \
            if (_hlw_shares)                                                 \
                (W_UV4).x = _hlw_joined;                                     \
            (OUT_WORDS) = _hlw_shares ? (_hlw_lane % _hlw_sharing == 0u ? 1u : 0u) : _hlw_bits / 32u; \
        } else {                                                             \
            (OUT_WORDS) = _hlw_bits / 32u;                                   \
        }                                                                    \
    } while (false)

// Stores one vector's encoding as its code row at byte address `row` and its
// pairs at the f16 handle `coefficients` (pair p is elements 2p, scale, and
// 2p + 1, zero): this lane's `words` words `w` of the row and its group's
// pair `sz`.
void history_store(const uint b, uvec4 w, uint words, vec2 sz, uint64_t row, Out coefficients, uint lane) {
    const uint first = lane * ATTENTION_E * b / 32u;
    const uint64_t at = row + uint64_t(first) * 4ul;
    if (words == 4u && (at & 15ul) == 0ul) {
        element_uvec4_put(at, w);
    } else if (words == 2u && (at & 7ul) == 0ul) {
        element_uvec2_put(at, uvec2(w.x, w.y));
    } else {
        for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
            if (j < words)
                element_u32_put(at + uint64_t(j) * 4ul, attn_uv4_get(w, j));
    }
    if (lane % HISTORY_PAIR_LANES == 0u)
        out_put2(coefficients, 2ul * uint64_t(lane / HISTORY_PAIR_LANES), sz.x, sz.y);
}

void history_shared_store_finish(const uint b, uvec4 w, uint words, vec2 sz, uint row, uint pairs, uint lane,
    const bool live) {
    const uint first = lane * ATTENTION_E * b / 32u;
    if (!live)
        return;
    for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
        if (j < words)
            ATTENTION_SH_U32_STORE(row + first + j, attn_uv4_get(w, j));
    if (lane % HISTORY_PAIR_LANES == 0u)
        ATTENTION_SH_U32_STORE(pairs + lane / HISTORY_PAIR_LANES, element_pack2(ELEMENT_F16, sz.x, sz.y));
}

#define HISTORY_SHARED_STORE_INLINE(B, W_UV4, SZ, ROW, PAIRS, LANE, LIVE)    \
    do {                                                                     \
        const uint _hss_b = (B);                                             \
        uvec4 _hss_w = (W_UV4);                                              \
        const uint _hss_lane = (LANE);                                       \
        uint _hss_words;                                                     \
        HISTORY_LANE_WORDS_INLINE(_hss_b, _hss_w, _hss_lane, _hss_words);    \
        history_shared_store_finish(_hss_b, _hss_w, _hss_words, (SZ), (ROW), (PAIRS), _hss_lane, (LIVE)); \
    } while (false)


#endif
// ---------------------------------------------------------------------------
#define HISTORY_FRESH_ROW_INLINE(IS_KEY, ROW, KV_HEAD, LANE, OUT_LV)         \
    do {                                                                     \
        const uint64_t _hfr_row = (ROW);                                     \
        const uint _hfr_kv = (KV_HEAD);                                      \
        const uint _hfr_lane = (LANE);                                       \
        const uint64_t _hfr_src = (_hfr_row * ATTENTION_KV + _hfr_kv) * ATTENTION_W * uint64_t(ELEMENT_BYTES(ACTIVATION_A)); \
        const float _hfr_eps = element_word_f32(SEISMIC_PARAM_EPSILON);      \
        const bool _hfr_keyed = (IS_KEY) || ATTENTION_STORED_KEY;            \
        attn_lv _hfr_x = attn_lv_zero();                                     \
        bool _hfr_keying;                                                    \
        if (seismic_steer(_hfr_keying, _hfr_keyed)) {                        \
            ATTN_PREPARE_INLINE(SEISMIC_PTR(SEISMIC_BUFFER_KEY) + _hfr_src, ATTENTION_NORM, \
                SEISMIC_PTR(SEISMIC_BUFFER_KEY_NORM), SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + _hfr_row * 16ul, \
                SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS), SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES), \
                ATTENTION_AMPLITUDE_BUFFER, _hfr_eps, _hfr_lane, ATTENTION_KEY_ROUNDING, _hfr_x); \
            attn_lv_round_a(_hfr_x);                                         \
        }                                                                    \
        bool _hfr_valuing;                                                   \
        if (seismic_steer(_hfr_valuing, !_hfr_keyed)) {                      \
            attn_lv _hfr_val;                                                \
            ATTN_VALUE_INLINE(SEISMIC_PTR(SEISMIC_BUFFER_VALUE) + _hfr_src, ATTENTION_VALUE_NORM_BUFFER, \
                _hfr_eps, _hfr_lane, _hfr_val);                              \
            if (_hfr_valuing)                                                \
                _hfr_x = _hfr_val;                                           \
        }                                                                    \
        (OUT_LV) = _hfr_x;                                                   \
    } while (false)

#ifndef ATTENTION_AFFINE_HISTORY
void history_hold_dense(attention_history h, const bool is_key, int destination, uint kv_head, uint lane, attn_lv x) {
    if (!is_key && ATTENTION_STORED_KEY)
        return;
    if (destination >= 0) {
        const uint64_t head_elements = uint64_t(ATTENTION_W);
        attn_lv_append(history_out(is_key ? h.key : h.value, uint64_t(destination), h.slab_rows,
            uint64_t(ATTENTION_KV) * head_elements, head_elements, kv_head), 0, 0u, lane, x);
    }
}

#define HISTORY_HOLD_INLINE(H, IS_KEY, DESTINATION, KV_HEAD, LANE, READ, X_LV) \
    history_hold_dense((H), (IS_KEY), (DESTINATION), (KV_HEAD), (LANE), (X_LV))
#else
#define HISTORY_HOLD_INLINE(H, IS_KEY, DESTINATION, KV_HEAD, LANE, READ, X_LV) \
    do {                                                                     \
        const attention_history _hh_h = (H);                                 \
        const bool _hh_is_key = (IS_KEY);                                    \
        const int _hh_dest = (DESTINATION);                                  \
        const uint _hh_kv = (KV_HEAD);                                       \
        const uint _hh_lane = (LANE);                                        \
        const uint _hh_b = _hh_is_key ? HISTORY_KEY_BITS : HISTORY_VALUE_BITS; \
        uvec4 _hh_w;                                                         \
        vec2 _hh_sz;                                                         \
        HISTORY_QUANTIZE_INLINE(_hh_b, (X_LV), _hh_w, _hh_sz);               \
        bool _hh_storing;                                                    \
        if (seismic_steer(_hh_storing, _hh_dest >= 0)) {                     \
            uvec4 _hh_joined = _hh_w;                                        \
            uint _hh_words;                                                  \
            HISTORY_LANE_WORDS_INLINE(_hh_b, _hh_joined, _hh_lane, _hh_words); \
            if (_hh_storing) {                                               \
                const uint64_t _hh_cbytes = uint64_t(history_row_words(_hh_b)) * 4ul; \
                const uint64_t _hh_pelem = 2ul * uint64_t(HISTORY_PAIRS);    \
                history_store(_hh_b, _hh_joined, _hh_words, _hh_sz,          \
                    history_address(_hh_is_key ? _hh_h.key_codes : _hh_h.value_codes, \
                        uint64_t(_hh_dest), _hh_h.slab_rows, uint64_t(ATTENTION_KV) * _hh_cbytes, _hh_cbytes, _hh_kv), \
                    history_out(_hh_is_key ? _hh_h.key_coefficients : _hh_h.value_coefficients, \
                        uint64_t(_hh_dest), _hh_h.slab_rows, uint64_t(ATTENTION_KV) * _hh_pelem, _hh_pelem, _hh_kv), \
                    _hh_lane);                                               \
            }                                                                \
        }                                                                    \
        if ((READ))                                                          \
            (X_LV) = history_decode_lv(_hh_b, _hh_w, _hh_sz);                \
    } while (false)
#endif

#define HISTORY_APPEND_FRESH_INLINE(H, ROW, EXISTING, KV_HEAD, DESTINATION)  \
    do {                                                                     \
        const attention_history _haf_h = (H);                                \
        const uint _haf_kv = (KV_HEAD);                                      \
        const int _haf_dest = (DESTINATION);                                 \
        bool _haf_app;                                                       \
        if (seismic_steer(_haf_app, _haf_dest >= 0)) {                       \
            const uint64_t _haf_src = _haf_app ? (ROW) : (EXISTING);         \
            attn_lv _haf_x;                                                  \
            HISTORY_FRESH_ROW_INLINE(true, _haf_src, _haf_kv, SEISMIC_LANE, _haf_x); \
            HISTORY_HOLD_INLINE(_haf_h, true, _haf_dest, _haf_kv, SEISMIC_LANE, false, _haf_x); \
            if (!ATTENTION_STORED_KEY) {                                     \
                HISTORY_FRESH_ROW_INLINE(false, _haf_src, _haf_kv, SEISMIC_LANE, _haf_x); \
                HISTORY_HOLD_INLINE(_haf_h, false, _haf_dest, _haf_kv, SEISMIC_LANE, false, _haf_x); \
            }                                                                \
        }                                                                    \
    } while (false)

// ---------------------------------------------------------------------------
// Columns [c, c + 8) of history row `t` of one kv head as eight f16, packed
// as `element_pack8` packs them: dense rows converted, affine rows decoded as
// code * scale + zero rounded to f16 directly (a rounding to a BF16 A first
// would cost the 8-bit keys up to a code step).
#ifndef ATTENTION_AFFINE_HISTORY
uvec4 history_piece_dense(Stored row_stored, uint c) {
    uvec4 bits = stored_uvec4_at(stored_offset(row_stored, uint64_t(c)), 0ul);
    if (ACTIVATION_A == ELEMENT_BF16) {
        vec4 even, odd;
        element_split8(ELEMENT_BF16, bits, even, odd);
        bits = element_pack8(ELEMENT_F16, even, odd);
    }
    return bits;
}
#else
// Four unsigned bytes from a 32-bit word as exact f32 values.
// Uses the IEEE-754 mantissa bit-trick rather than `vec4(unpack8(word))`
// because NVIDIA R570 miscompiles 8-bit `OpConvertUToF` (`u8vec4 -> vec4`)
// as signed when `RoundingModeRTE 32` is declared.
vec4 history_unpack_u8(uint word) {
    return uintBitsToFloat(((uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - 8388608.0;
}

uvec4 history_piece_affine(const uint b, uint64_t code_row, Stored pair_row, uint c) {
    const vec2 sz = stored_at2(pair_row, 2ul * uint64_t(c / HISTORY_GROUP));
    const uint64_t word = code_row + uint64_t((c * b) / 32u) * 4ul;
    if (b == HISTORY_KEY_BITS) {
        const uvec2 pair = element_uvec2_at(word);
        const vec4 lo = history_unpack_u8(pair.x);
        const vec4 hi = history_unpack_u8(pair.y);
        vec4 even = vec4(lo.x, lo.z, hi.x, hi.z);
        vec4 odd = vec4(lo.y, lo.w, hi.y, hi.w);
        even = vec4(
            seismic_fma_rn(even.x, sz.x, sz.y),
            seismic_fma_rn(even.y, sz.x, sz.y),
            seismic_fma_rn(even.z, sz.x, sz.y),
            seismic_fma_rn(even.w, sz.x, sz.y));
        odd = vec4(
            seismic_fma_rn(odd.x, sz.x, sz.y),
            seismic_fma_rn(odd.y, sz.x, sz.y),
            seismic_fma_rn(odd.z, sz.x, sz.y),
            seismic_fma_rn(odd.w, sz.x, sz.y));
        return element_pack8(ELEMENT_F16, even, odd);
    } else {
        const uint w0 = element_u32_at(word);
        vec4 even = history_unpack_u8(w0 & 0x0f0f0f0fu);
        vec4 odd = history_unpack_u8((w0 >> 4u) & 0x0f0f0f0fu);
        even = vec4(
            seismic_fma_rn(even.x, sz.x, sz.y),
            seismic_fma_rn(even.y, sz.x, sz.y),
            seismic_fma_rn(even.z, sz.x, sz.y),
            seismic_fma_rn(even.w, sz.x, sz.y));
        odd = vec4(
            seismic_fma_rn(odd.x, sz.x, sz.y),
            seismic_fma_rn(odd.y, sz.x, sz.y),
            seismic_fma_rn(odd.z, sz.x, sz.y),
            seismic_fma_rn(odd.w, sz.x, sz.y));
        return element_pack8(ELEMENT_F16, even, odd);
    }
}
#endif

uvec4 history_piece(attention_history h, const bool is_key, int t, uint kv_head, uint c) {
#ifndef ATTENTION_AFFINE_HISTORY
    const uint64_t head_elements = uint64_t(ATTENTION_W);
    return history_piece_dense(out_stored(history_out(is_key ? h.key : h.value, uint64_t(t), h.slab_rows,
        uint64_t(ATTENTION_KV) * head_elements, head_elements, kv_head), 0ul), c);
#else
    const uint b = is_key ? HISTORY_KEY_BITS : HISTORY_VALUE_BITS;
    const uint64_t code_bytes = uint64_t(history_row_words(b)) * 4ul;
    const uint64_t pair_elements = 2ul * uint64_t(HISTORY_PAIRS);
    const Stored pair_row = out_stored(history_out(is_key ? h.key_coefficients : h.value_coefficients, uint64_t(t),
        h.slab_rows, uint64_t(ATTENTION_KV) * pair_elements, pair_elements, kv_head), 0ul);
    const uint64_t code_row = history_address(is_key ? h.key_codes : h.value_codes, uint64_t(t), h.slab_rows,
        uint64_t(ATTENTION_KV) * code_bytes, code_bytes, kv_head);
    return history_piece_affine(b, code_row, pair_row, c);
#endif
}

// Staging columns [column, column + w) of history rows [first, first +
// FLASH_KEYS) of one kv head as the f16 tile at shared half `base` (row pitch
// w + 8; `history_piece`); rows at or past `end` are zero. Every invocation
// of the workgroup takes part. When the tile's valid rows lie in one slab
// (the common case), the slab lookup is hoisted once outside the loop.
void history_stage(attention_history h, const bool is_key, int first, int end, uint kv_head, uint column,
    const uint w, uint base) {
    const uint pieces = w / 8u;
    const int tile_end = min(end, first + int(FLASH_KEYS));
    const bool single_slab = first >= 0 && tile_end > first
        && uint(first) / uint(h.slab_rows) == uint(tile_end - 1) / uint(h.slab_rows);
    if (single_slab) {
#ifndef ATTENTION_AFFINE_HISTORY
        const uint64_t head_elements = uint64_t(ATTENTION_W);
        const uint64_t row_elements = uint64_t(ATTENTION_KV) * head_elements;
        const Stored base_row = out_stored(history_out(is_key ? h.key : h.value, uint64_t(first), h.slab_rows,
            row_elements, head_elements, kv_head), 0ul);
        for (uint item = SEISMIC_THREAD; item < FLASH_KEYS * pieces; item += gl_WorkGroupSize.x) {
            const uint k = item / pieces;
            const uint staged = (item % pieces) * 8u;
            ATTENTION_SH_UVEC4_STORE((base + k * flash_pitch(w) + staged) / 8u, first + int(k) < tile_end
                ? history_piece_dense(stored_offset(base_row, uint64_t(k) * row_elements), column + staged)
                : uvec4(0u));
        }
#else
        const uint b = is_key ? HISTORY_KEY_BITS : HISTORY_VALUE_BITS;
        const uint64_t code_bytes = uint64_t(history_row_words(b)) * 4ul;
        const uint64_t row_code_bytes = uint64_t(ATTENTION_KV) * code_bytes;
        const uint64_t pair_elements = 2ul * uint64_t(HISTORY_PAIRS);
        const uint64_t row_pair_elements = uint64_t(ATTENTION_KV) * pair_elements;
        const Stored base_pairs = out_stored(history_out(is_key ? h.key_coefficients : h.value_coefficients,
            uint64_t(first), h.slab_rows, row_pair_elements, pair_elements, kv_head), 0ul);
        const uint64_t base_codes = history_address(is_key ? h.key_codes : h.value_codes, uint64_t(first),
            h.slab_rows, row_code_bytes, code_bytes, kv_head);
        for (uint item = SEISMIC_THREAD; item < FLASH_KEYS * pieces; item += gl_WorkGroupSize.x) {
            const uint k = item / pieces;
            const uint staged = (item % pieces) * 8u;
            ATTENTION_SH_UVEC4_STORE((base + k * flash_pitch(w) + staged) / 8u, first + int(k) < tile_end
                ? history_piece_affine(b, base_codes + uint64_t(k) * row_code_bytes,
                      stored_offset(base_pairs, uint64_t(k) * row_pair_elements), column + staged)
                : uvec4(0u));
        }
#endif
        return;
    }
    for (uint item = SEISMIC_THREAD; item < FLASH_KEYS * pieces; item += gl_WorkGroupSize.x) {
        const uint k = item / pieces;
        const uint staged = (item % pieces) * 8u;
        const int t = first + int(k);
        ATTENTION_SH_UVEC4_STORE((base + k * flash_pitch(w) + staged) / 8u,
            t < end ? history_piece(h, is_key, t, kv_head, column + staged) : uvec4(0u));
    }
}

// ---------------------------------------------------------------------------
#ifdef ATTENTION_AFFINE_HISTORY
// Where one historical key's rows are: its key and value code rows and
// coefficient pairs in its slab.
struct history_source {
    uint64_t key_row;
    Stored key_pairs;
    uint64_t value_row;
    Stored value_pairs;
};

// Zero-array register containers for keywise staging and affine batches.
struct history_uvec4_8 {
    uvec4 v0, v1, v2, v3, v4, v5, v6, v7;
};
history_uvec4_8 history_uvec4_8_zero() {
    const uvec4 z = uvec4(0u);
    return history_uvec4_8(z, z, z, z, z, z, z, z);
}
uvec4 history_uvec4_8_get(history_uvec4_8 a, uint i) {
    switch (i) {
    case 0u: return a.v0; case 1u: return a.v1; case 2u: return a.v2; case 3u: return a.v3;
    case 4u: return a.v4; case 5u: return a.v5; case 6u: return a.v6; default: return a.v7;
    }
}
void history_uvec4_8_set(inout history_uvec4_8 a, uint i, uvec4 v) {
    switch (i) {
    case 0u: a.v0 = v; break; case 1u: a.v1 = v; break; case 2u: a.v2 = v; break; case 3u: a.v3 = v; break;
    case 4u: a.v4 = v; break; case 5u: a.v5 = v; break; case 6u: a.v6 = v; break; default: a.v7 = v; break;
    }
}

struct history_u32_8 {
    uvec4 a, b;
};
uint history_u32_8_get(history_u32_8 x, uint i) {
    return i < 4u ? attn_uv4_get(x.a, i) : attn_uv4_get(x.b, i - 4u);
}
void history_u32_8_set(inout history_u32_8 x, uint i, uint v) {
    if (i < 4u) attn_uv4_set(x.a, i, v);
    else attn_uv4_set(x.b, i - 4u, v);
}

struct history_vec2_8 {
    vec4 c01, c23, c45, c67;
};
history_vec2_8 history_vec2_8_zero() {
    const vec4 z = vec4(0.0);
    return history_vec2_8(z, z, z, z);
}
vec2 history_vec2_8_get(history_vec2_8 x, uint i) {
    switch (i) {
    case 0u: return x.c01.xy; case 1u: return x.c01.zw;
    case 2u: return x.c23.xy; case 3u: return x.c23.zw;
    case 4u: return x.c45.xy; case 5u: return x.c45.zw;
    case 6u: return x.c67.xy; default: return x.c67.zw;
    }
}
void history_vec2_8_set(inout history_vec2_8 x, uint i, vec2 v) {
    switch (i) {
    case 0u: x.c01.xy = v; break; case 1u: x.c01.zw = v; break;
    case 2u: x.c23.xy = v; break; case 3u: x.c23.zw = v; break;
    case 4u: x.c45.xy = v; break; case 5u: x.c45.zw = v; break;
    case 6u: x.c67.xy = v; break; default: x.c67.zw = v; break;
    }
}

struct history_f8 {
    vec4 a, b;
};
history_f8 history_f8_zero() { return history_f8(vec4(0.0), vec4(0.0)); }
float history_f8_get(history_f8 x, uint j) {
    return j < 4u ? attn_v4_get(x.a, j) : attn_v4_get(x.b, j - 4u);
}
void history_f8_set(inout history_f8 x, uint j, float v) {
    if (j < 4u) attn_v4_set(x.a, j, v);
    else attn_v4_set(x.b, j - 4u, v);
}

struct history_heads_f8 {
    history_f8 h0;
#if ATTENTION_STATIC_HEADS > 1
    history_f8 h1;
#endif
#if ATTENTION_STATIC_HEADS > 2
    history_f8 h2, h3;
#endif
#if ATTENTION_STATIC_HEADS > 4
    history_f8 h4, h5, h6, h7;
#endif
#if ATTENTION_STATIC_HEADS > 8
    history_f8 h8, h9, h10, h11, h12, h13, h14, h15;
#endif
#if ATTENTION_STATIC_HEADS > 16
    history_f8 h16, h17, h18, h19, h20, h21, h22, h23;
    history_f8 h24, h25, h26, h27, h28, h29, h30, h31;
#endif
};
history_heads_f8 history_heads_f8_zero() {
    const history_f8 z = history_f8_zero();
    history_heads_f8 a;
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
history_f8 history_heads_f8_row(history_heads_f8 a, uint g) {
    switch (g) {
    case 0u: return a.h0;
#if ATTENTION_STATIC_HEADS > 1
    case 1u: return a.h1;
#endif
#if ATTENTION_STATIC_HEADS > 2
    case 2u: return a.h2; case 3u: return a.h3;
#endif
#if ATTENTION_STATIC_HEADS > 4
    case 4u: return a.h4; case 5u: return a.h5; case 6u: return a.h6; case 7u: return a.h7;
#endif
#if ATTENTION_STATIC_HEADS > 8
    case 8u: return a.h8; case 9u: return a.h9; case 10u: return a.h10; case 11u: return a.h11;
    case 12u: return a.h12; case 13u: return a.h13; case 14u: return a.h14; case 15u: return a.h15;
#endif
#if ATTENTION_STATIC_HEADS > 16
    case 16u: return a.h16; case 17u: return a.h17; case 18u: return a.h18; case 19u: return a.h19;
    case 20u: return a.h20; case 21u: return a.h21; case 22u: return a.h22; case 23u: return a.h23;
    case 24u: return a.h24; case 25u: return a.h25; case 26u: return a.h26; case 27u: return a.h27;
    case 28u: return a.h28; case 29u: return a.h29; case 30u: return a.h30; case 31u: return a.h31;
#endif
    default: return history_f8_zero();
    }
}
void history_heads_f8_set_row(inout history_heads_f8 a, uint g, history_f8 r) {
    switch (g) {
    case 0u: a.h0 = r; break;
#if ATTENTION_STATIC_HEADS > 1
    case 1u: a.h1 = r; break;
#endif
#if ATTENTION_STATIC_HEADS > 2
    case 2u: a.h2 = r; break; case 3u: a.h3 = r; break;
#endif
#if ATTENTION_STATIC_HEADS > 4
    case 4u: a.h4 = r; break; case 5u: a.h5 = r; break; case 6u: a.h6 = r; break; case 7u: a.h7 = r; break;
#endif
#if ATTENTION_STATIC_HEADS > 8
    case 8u: a.h8 = r; break; case 9u: a.h9 = r; break; case 10u: a.h10 = r; break; case 11u: a.h11 = r; break;
    case 12u: a.h12 = r; break; case 13u: a.h13 = r; break; case 14u: a.h14 = r; break; case 15u: a.h15 = r; break;
#endif
#if ATTENTION_STATIC_HEADS > 16
    case 16u: a.h16 = r; break; case 17u: a.h17 = r; break; case 18u: a.h18 = r; break; case 19u: a.h19 = r; break;
    case 20u: a.h20 = r; break; case 21u: a.h21 = r; break; case 22u: a.h22 = r; break; case 23u: a.h23 = r; break;
    case 24u: a.h24 = r; break; case 25u: a.h25 = r; break; case 26u: a.h26 = r; break; case 27u: a.h27 = r; break;
    case 28u: a.h28 = r; break; case 29u: a.h29 = r; break; case 30u: a.h30 = r; break; case 31u: a.h31 = r; break;
#endif
    default: break;
    }
}
float history_heads_f8_get(history_heads_f8 a, uint g, uint j) {
    return history_f8_get(history_heads_f8_row(a, g), j);
}
void history_heads_f8_set(inout history_heads_f8 a, uint g, uint j, float v) {
    history_f8 r = history_heads_f8_row(a, g);
    history_f8_set(r, j, v);
    history_heads_f8_set_row(a, g, r);
}

#define HISTORY_KEYWISE_ROW_INLINE(CONTIGUOUS, ROWS, ROW_STRIDE, SCATTERED, K, OUT_ROW) \
    do {                                                                      \
        const bool _hkr_c = (CONTIGUOUS);                                     \
        const uint _hkr_k = (K);                                              \
        uint64_t _hkr_res = (ROWS) + uint64_t(_hkr_k) * (ROW_STRIDE);         \
        bool _hkr_g;                                                          \
        if (seismic_steer(_hkr_g, !_hkr_c)) {                                 \
            const uint64_t _hkr_sh = packUint2x32(seismic_shuffle(unpackUint2x32((SCATTERED)), _hkr_k)); \
            if (_hkr_g)                                                       \
                _hkr_res = _hkr_sh;                                           \
        }                                                                     \
        (OUT_ROW) = _hkr_res;                                                 \
    } while (false)

#define HISTORY_STAGE_CHUNK (ATTENTION_W < 128u ? ATTENTION_W : 128u)
#define HISTORY_VALUE_PIECES (ATTENTION_W * HISTORY_VALUE_BITS / 128u)
#define HISTORY_STAGE_PITCH (max(HISTORY_STAGE_CHUNK / 16u, HISTORY_VALUE_PIECES + (HISTORY_PAIRS + 3u) / 4u) + 1u)
#define HISTORY_VALUE_WORDS (ATTENTION_E * HISTORY_VALUE_BITS > 32u ? ATTENTION_E * HISTORY_VALUE_BITS / 32u : 1u)

// One group's share of a keywise score (pure leaf, zero-array).
void history_keywise_group_hf(uint group, uvec4 low, uvec4 high, vec2 sz, uint queries, uint sums, uint head0,
    inout attn_hf score) {
    attn_hf dot_acc = attn_hf_splat(0.0);
    for (uint piece = 0u; piece < 2u; ++piece) {
        const uvec4 words = piece == 0u ? low : high;
        for (uint j = 0u; j < 4u; ++j) {
            const uint column = group * HISTORY_GROUP + piece * 16u + j * 4u;
            const vec4 k = history_unpack_u8(attn_uv4_get(words, j));
            for (uint g = 0u; g < ATTENTION_HEADS; ++g) {
                const vec4 q = attention_keywise_query(queries, head0 + g, column);
                float d = attn_hf_get(dot_acc, g);
                d = seismic_fma_rn(q.x, k.x, d);
                d = seismic_fma_rn(q.y, k.y, d);
                d = seismic_fma_rn(q.z, k.z, d);
                d = seismic_fma_rn(q.w, k.w, d);
                attn_hf_set(dot_acc, g, d);
            }
        }
    }
    for (uint g = 0u; g < ATTENTION_HEADS; ++g)
        attn_hf_set(score, g, seismic_fma_rn(sz.x, attn_hf_get(dot_acc, g),
            seismic_fma_rn(sz.y, ATTENTION_SH_F32_LOAD(sums + (head0 + g) * HISTORY_PAIRS + group),
                attn_hf_get(score, g))));
}

void history_keywise_score_groups(uint first, uint tile, uint pitch, Stored pair_row, uint queries, uint sums,
    uint head0, inout attn_hf score) {
    const uint lane = SEISMIC_LANE;
    for (uint group = first / HISTORY_GROUP; group < (first + HISTORY_STAGE_CHUNK) / HISTORY_GROUP; ++group) {
        const uint piece = (group * HISTORY_GROUP - first) / 16u;
        history_keywise_group_hf(group, ATTENTION_SH_UVEC4_LOAD(tile + lane * pitch + piece),
            ATTENTION_SH_UVEC4_LOAD(tile + lane * pitch + piece + 1u),
            stored_at2(pair_row, 2ul * uint64_t(group)), queries, sums, head0, score);
    }
}

#define HISTORY_KEYWISE_SCORE_INLINE(LAST, CONTIGUOUS, SRC, ROWS, ROW_STRIDE, PAIRS, TILE, QUERIES, SUMS, HEAD0, OUT_SCORE) \
    do {                                                                      \
        const uint _hks_last = (LAST);                                        \
        const bool _hks_cont = (CONTIGUOUS);                                  \
        const history_source _hks_s = (SRC);                                  \
        const uint64_t _hks_rows = (ROWS);                                    \
        const uint64_t _hks_rstride = (ROW_STRIDE);                           \
        const Stored _hks_prow = _hks_cont ? (PAIRS) : _hks_s.key_pairs;      \
        const uint _hks_tile = (TILE);                                        \
        const uint _hks_q = (QUERIES);                                        \
        const uint _hks_sums = (SUMS);                                        \
        const uint _hks_h0 = (HEAD0);                                         \
        const uint _hks_lane = SEISMIC_LANE;                                  \
        const uint _hks_pieces = HISTORY_STAGE_CHUNK / 16u;                   \
        const uint _hks_pitch = HISTORY_STAGE_PITCH;                          \
        (OUT_SCORE) = attn_hf_splat(0.0);                                     \
        for (uint _hks_first = 0u; _hks_first < ATTENTION_W; _hks_first += HISTORY_STAGE_CHUNK) { \
            history_uvec4_8 _hks_staged = history_uvec4_8_zero();             \
            for (uint _hks_i = 0u; _hks_i < _hks_pieces; ++_hks_i) {          \
                const uint _hks_item = _hks_i * 32u + _hks_lane;              \
                const uint _hks_k = min(_hks_item / _hks_pieces, _hks_last);  \
                uint64_t _hks_row;                                            \
                HISTORY_KEYWISE_ROW_INLINE(_hks_cont, _hks_rows, _hks_rstride, _hks_s.key_row, _hks_k, _hks_row); \
                history_uvec4_8_set(_hks_staged, _hks_i, element_uvec4_at(_hks_row + uint64_t(_hks_first + (_hks_item % _hks_pieces) * 16u))); \
            }                                                                 \
            subgroupBarrier();                                                \
            for (uint _hks_i = 0u; _hks_i < _hks_pieces; ++_hks_i) {          \
                const uint _hks_item = _hks_i * 32u + _hks_lane;              \
                ATTENTION_SH_UVEC4_STORE(_hks_tile + (_hks_item / _hks_pieces) * _hks_pitch + _hks_item % _hks_pieces, \
                    history_uvec4_8_get(_hks_staged, _hks_i));                \
            }                                                                 \
            subgroupMemoryBarrierShared();                                    \
            subgroupBarrier();                                                \
            history_keywise_score_groups(_hks_first, _hks_tile, _hks_pitch, _hks_prow, _hks_q, _hks_sums, _hks_h0, (OUT_SCORE)); \
        }                                                                     \
    } while (false)

void history_keywise_value_stage_coeffs(const uint last, const bool contiguous, history_source s, Stored pairs,
    uint64_t pair_stride, uint tile) {
    const uint lane = SEISMIC_LANE;
    const uint pitch = HISTORY_STAGE_PITCH;
    if (contiguous) {
        for (uint i = 0u; i < HISTORY_PAIRS; ++i) {
            const uint item = i * 32u + lane;
            ATTENTION_SH_U32_STORE((tile + (item / HISTORY_PAIRS) * pitch + HISTORY_VALUE_PIECES) * 4u + item % HISTORY_PAIRS,
                stored_u32_at(stored_offset(pairs, uint64_t(min(item / HISTORY_PAIRS, last)) * pair_stride),
                    uint64_t(item % HISTORY_PAIRS)));
        }
    } else {
        for (uint i = 0u; i < HISTORY_PAIRS; ++i)
            ATTENTION_SH_U32_STORE((tile + lane * pitch + HISTORY_VALUE_PIECES) * 4u + i,
                stored_u32_at(s.value_pairs, uint64_t(i)));
    }
}

#define HISTORY_KEYWISE_VALUE_STAGE_INLINE(LAST, CONTIGUOUS, SRC, ROWS, ROW_STRIDE, PAIRS, PAIR_STRIDE, TILE) \
    do {                                                                      \
        const uint _hkvs_last = (LAST);                                       \
        const bool _hkvs_cont = (CONTIGUOUS);                                 \
        const history_source _hkvs_s = (SRC);                                 \
        const uint64_t _hkvs_rows = (ROWS);                                   \
        const uint64_t _hkvs_rstride = (ROW_STRIDE);                          \
        const uint _hkvs_tile = (TILE);                                       \
        const uint _hkvs_lane = SEISMIC_LANE;                                 \
        const uint _hkvs_pitch = HISTORY_STAGE_PITCH;                         \
        subgroupBarrier();                                                    \
        for (uint _hkvs_i = 0u; _hkvs_i < HISTORY_VALUE_PIECES; ++_hkvs_i) {  \
            const uint _hkvs_item = _hkvs_i * 32u + _hkvs_lane;               \
            const uint _hkvs_k = min(_hkvs_item / HISTORY_VALUE_PIECES, _hkvs_last); \
            uint64_t _hkvs_row;                                               \
            HISTORY_KEYWISE_ROW_INLINE(_hkvs_cont, _hkvs_rows, _hkvs_rstride, _hkvs_s.value_row, _hkvs_k, _hkvs_row); \
            ATTENTION_SH_UVEC4_STORE(_hkvs_tile + (_hkvs_item / HISTORY_VALUE_PIECES) * _hkvs_pitch + _hkvs_item % HISTORY_VALUE_PIECES, \
                element_uvec4_at(_hkvs_row + uint64_t(_hkvs_item % HISTORY_VALUE_PIECES) * 16ul)); \
        }                                                                     \
        history_keywise_value_stage_coeffs(_hkvs_last, _hkvs_cont, _hkvs_s, (PAIRS), (PAIR_STRIDE), _hkvs_tile); \
        subgroupMemoryBarrierShared();                                        \
        subgroupBarrier();                                                    \
    } while (false)

#if !defined(HISTORY_STATIC_W) || HISTORY_STATIC_W <= 256
#if defined(HISTORY_STATIC_W) && HISTORY_STATIC_W > 256
#error "history_uvec4_8 and history_u32_8 value prefetch require ATTENTION_W <= 256"
#endif
history_u32_8 history_keywise_load_coeffs(const uint last, const bool contiguous, history_source s, Stored pairs,
    uint64_t pair_stride) {
    const uint lane = SEISMIC_LANE;
    history_u32_8 coeffs = history_u32_8(uvec4(0u), uvec4(0u));
    if (contiguous) {
        for (uint i = 0u; i < HISTORY_PAIRS; ++i) {
            const uint item = i * 32u + lane;
            history_u32_8_set(coeffs, i, stored_u32_at(
                stored_offset(pairs, uint64_t(min(item / HISTORY_PAIRS, last)) * pair_stride),
                uint64_t(item % HISTORY_PAIRS)));
        }
    } else {
        for (uint i = 0u; i < HISTORY_PAIRS; ++i)
            history_u32_8_set(coeffs, i, stored_u32_at(s.value_pairs, uint64_t(i)));
    }
    return coeffs;
}

#define HISTORY_KEYWISE_VALUE_LOAD_INLINE(LAST, CONTIGUOUS, SRC, ROWS, ROW_STRIDE, PAIRS, PAIR_STRIDE, OUT_CODES, OUT_COEFFS) \
    do {                                                                      \
        const uint _hkvl_last = (LAST);                                       \
        const bool _hkvl_cont = (CONTIGUOUS);                                 \
        const history_source _hkvl_s = (SRC);                                 \
        const uint64_t _hkvl_rows = (ROWS);                                   \
        const uint64_t _hkvl_rstride = (ROW_STRIDE);                          \
        const uint _hkvl_lane = SEISMIC_LANE;                                 \
        (OUT_CODES) = history_uvec4_8_zero();                                 \
        for (uint _hkvl_i = 0u; _hkvl_i < HISTORY_VALUE_PIECES; ++_hkvl_i) {  \
            const uint _hkvl_item = _hkvl_i * 32u + _hkvl_lane;               \
            const uint _hkvl_k = min(_hkvl_item / HISTORY_VALUE_PIECES, _hkvl_last); \
            uint64_t _hkvl_row;                                               \
            HISTORY_KEYWISE_ROW_INLINE(_hkvl_cont, _hkvl_rows, _hkvl_rstride, _hkvl_s.value_row, _hkvl_k, _hkvl_row); \
            history_uvec4_8_set((OUT_CODES), _hkvl_i, element_uvec4_at(_hkvl_row + uint64_t(_hkvl_item % HISTORY_VALUE_PIECES) * 16ul)); \
        }                                                                     \
        (OUT_COEFFS) = history_keywise_load_coeffs(_hkvl_last, _hkvl_cont, _hkvl_s, (PAIRS), (PAIR_STRIDE)); \
    } while (false)

void history_keywise_value_store_body(const bool contiguous, history_uvec4_8 codes, history_u32_8 coefficients, uint tile) {
    const uint lane = SEISMIC_LANE;
    const uint pitch = HISTORY_STAGE_PITCH;
    for (uint i = 0u; i < HISTORY_VALUE_PIECES; ++i) {
        const uint item = i * 32u + lane;
        ATTENTION_SH_UVEC4_STORE(tile + (item / HISTORY_VALUE_PIECES) * pitch + item % HISTORY_VALUE_PIECES,
            history_uvec4_8_get(codes, i));
    }
    if (contiguous) {
        for (uint i = 0u; i < HISTORY_PAIRS; ++i) {
            const uint item = i * 32u + lane;
            ATTENTION_SH_U32_STORE((tile + (item / HISTORY_PAIRS) * pitch + HISTORY_VALUE_PIECES) * 4u + item % HISTORY_PAIRS,
                history_u32_8_get(coefficients, i));
        }
    } else {
        for (uint i = 0u; i < HISTORY_PAIRS; ++i)
            ATTENTION_SH_U32_STORE((tile + lane * pitch + HISTORY_VALUE_PIECES) * 4u + i,
                history_u32_8_get(coefficients, i));
    }
}

#define HISTORY_KEYWISE_VALUE_STORE_INLINE(CONTIGUOUS, CODES, COEFFS, TILE)  \
    do {                                                                     \
        subgroupBarrier();                                                   \
        history_keywise_value_store_body((CONTIGUOUS), (CODES), (COEFFS), (TILE)); \
        subgroupMemoryBarrierShared();                                       \
        subgroupBarrier();                                                   \
    } while (false)
#endif

void history_keywise_value_step(uint j, uint tile, uint weights, inout attn_hlv result) {
    const uint lane = SEISMIC_LANE;
    const uint bits = ATTENTION_E * HISTORY_VALUE_BITS;
    const uint row = (tile + j * HISTORY_STAGE_PITCH) * 4u;
    uvec4 w = uvec4(0u);
    if (bits >= 32u) {
        for (uint k = 0u; k < HISTORY_VALUE_WORDS; ++k)
            attn_uv4_set(w, k, ATTENTION_SH_U32_LOAD(row + lane * HISTORY_VALUE_WORDS + k));
    } else {
        w.x = ATTENTION_SH_U32_LOAD(row + lane * bits / 32u) >> ((lane * bits) % 32u);
    }
    const vec2 sz = element_unpack2(ELEMENT_F16,
        ATTENTION_SH_U32_LOAD(row + HISTORY_VALUE_PIECES * 4u + lane / HISTORY_PAIR_LANES));
    const attn_lv v = history_decode_lv(HISTORY_VALUE_BITS, w, sz);
    attention_keywise_accumulate_lv(weights, j, v, result);
}

#define HISTORY_KEYWISE_VALUES_INLINE(N, TILE, WEIGHTS, RESULT)              \
    do {                                                                     \
        const uint _hkv_n = (N);                                             \
        const uint _hkv_tile = (TILE);                                       \
        const uint _hkv_weights = (WEIGHTS);                                 \
        bool _hkv_live;                                                      \
        for (uint _hkv_j = 0u; seismic_steer(_hkv_live, _hkv_j < _hkv_n); ++_hkv_j) { \
            if (_hkv_live)                                                   \
                history_keywise_value_step(_hkv_j, _hkv_tile, _hkv_weights, (RESULT)); \
        }                                                                    \
    } while (false)

#if !defined(HISTORY_STATIC_W) || HISTORY_STATIC_W <= 256
#define HISTORY_KEYWISE_ABSORB_INLINE(N, CONTIGUOUS, SRC, KEYS, KEY_PAIRS, KEY_STRIDE, VALUES, VALUE_PAIRS, VALUE_STRIDE, PAIR_STRIDE, TILE, QUERIES, SUMS, HEAD0, WEIGHTS, MAXIMUM, DENOMINATOR, RESULT) \
    do {                                                                      \
        const uint _hka_n = (N);                                              \
        const bool _hka_cont = (CONTIGUOUS);                                  \
        const history_source _hka_s = (SRC);                                  \
        const uint64_t _hka_keys = (KEYS);                                    \
        const uint64_t _hka_kstride = (KEY_STRIDE);                           \
        const uint64_t _hka_vals = (VALUES);                                  \
        const Stored _hka_vpairs = (VALUE_PAIRS);                             \
        const uint64_t _hka_vstride = (VALUE_STRIDE);                         \
        const uint64_t _hka_pstride = (PAIR_STRIDE);                          \
        const uint _hka_tile = (TILE);                                        \
        const uint _hka_q = (QUERIES);                                        \
        const uint _hka_sums = (SUMS);                                        \
        const uint _hka_h0 = (HEAD0);                                         \
        const uint _hka_w = (WEIGHTS);                                        \
        const uint _hka_last = max(_hka_n, 1u) - 1u;                          \
        const Stored _hka_lkp = stored_offset((KEY_PAIRS), uint64_t(min(SEISMIC_LANE, _hka_last)) * _hka_pstride); \
        history_uvec4_8 _hka_codes;                                           \
        history_u32_8 _hka_coeffs;                                            \
        HISTORY_KEYWISE_VALUE_LOAD_INLINE(_hka_last, _hka_cont, _hka_s, _hka_vals, _hka_vstride, _hka_vpairs, _hka_pstride, _hka_codes, _hka_coeffs); \
        attn_hf _hka_score;                                                   \
        HISTORY_KEYWISE_SCORE_INLINE(_hka_last, _hka_cont, _hka_s, _hka_keys, _hka_kstride, _hka_lkp, _hka_tile, _hka_q, _hka_sums, _hka_h0, _hka_score); \
        ATTENTION_KEYWISE_SOFTMAX_INLINE(_hka_n, _hka_score, _hka_w, (MAXIMUM), (DENOMINATOR), (RESULT)); \
        HISTORY_KEYWISE_VALUE_STORE_INLINE(_hka_cont, _hka_codes, _hka_coeffs, _hka_tile); \
        HISTORY_KEYWISE_VALUES_INLINE(_hka_n, _hka_tile, _hka_w, (RESULT));   \
    } while (false)
#else
#define HISTORY_KEYWISE_ABSORB_INLINE(N, CONTIGUOUS, SRC, KEYS, KEY_PAIRS, KEY_STRIDE, VALUES, VALUE_PAIRS, VALUE_STRIDE, PAIR_STRIDE, TILE, QUERIES, SUMS, HEAD0, WEIGHTS, MAXIMUM, DENOMINATOR, RESULT) \
    do {                                                                      \
        const uint _hka_n = (N);                                              \
        const bool _hka_cont = (CONTIGUOUS);                                  \
        const history_source _hka_s = (SRC);                                  \
        const uint64_t _hka_keys = (KEYS);                                    \
        const uint64_t _hka_kstride = (KEY_STRIDE);                           \
        const uint64_t _hka_vals = (VALUES);                                  \
        const Stored _hka_vpairs = (VALUE_PAIRS);                             \
        const uint64_t _hka_vstride = (VALUE_STRIDE);                         \
        const uint64_t _hka_pstride = (PAIR_STRIDE);                          \
        const uint _hka_tile = (TILE);                                        \
        const uint _hka_q = (QUERIES);                                        \
        const uint _hka_sums = (SUMS);                                        \
        const uint _hka_h0 = (HEAD0);                                         \
        const uint _hka_w = (WEIGHTS);                                        \
        const uint _hka_last = max(_hka_n, 1u) - 1u;                          \
        const Stored _hka_lkp = stored_offset((KEY_PAIRS), uint64_t(min(SEISMIC_LANE, _hka_last)) * _hka_pstride); \
        attn_hf _hka_score;                                                   \
        HISTORY_KEYWISE_SCORE_INLINE(_hka_last, _hka_cont, _hka_s, _hka_keys, _hka_kstride, _hka_lkp, _hka_tile, _hka_q, _hka_sums, _hka_h0, _hka_score); \
        ATTENTION_KEYWISE_SOFTMAX_INLINE(_hka_n, _hka_score, _hka_w, (MAXIMUM), (DENOMINATOR), (RESULT)); \
        HISTORY_KEYWISE_VALUE_STAGE_INLINE(_hka_last, _hka_cont, _hka_s, _hka_vals, _hka_vstride, _hka_vpairs, _hka_pstride, _hka_tile); \
        HISTORY_KEYWISE_VALUES_INLINE(_hka_n, _hka_tile, _hka_w, (RESULT));   \
    } while (false)
#endif

#define HISTORY_FRESH_PITCH ((HISTORY_KEY_PIECES + (HISTORY_PAIRS + 3u) / 4u) | 1u)
#define HISTORY_FRESH_KEYS min(ATTENTION_KEYS, ATTENTION_KEYS * HISTORY_STAGE_PITCH / HISTORY_FRESH_PITCH)

#define HISTORY_KEYWISE_FRESH_KEY_INLINE(J, W_UV4, SZ, TILE, LIVE)           \
    do {                                                                     \
        const uint _hkfk_row = ((TILE) + (J) * HISTORY_FRESH_PITCH) * 4u;    \
        HISTORY_SHARED_STORE_INLINE(HISTORY_KEY_BITS, (W_UV4), (SZ), _hkfk_row, _hkfk_row + HISTORY_KEY_PIECES * 4u, SEISMIC_LANE, (LIVE)); \
    } while (false)

#define HISTORY_KEYWISE_FRESH_VALUE_INLINE(SLOT, W_UV4, SZ, TILE, LIVE)      \
    do {                                                                     \
        const uint _hkfv_row = ((TILE) + (SLOT) * HISTORY_STAGE_PITCH) * 4u; \
        HISTORY_SHARED_STORE_INLINE(HISTORY_VALUE_BITS, (W_UV4), (SZ), _hkfv_row, _hkfv_row + HISTORY_VALUE_PIECES * 4u, SEISMIC_LANE, (LIVE)); \
    } while (false)

void history_keywise_fresh_score_hf(uint key, uint tile, uint queries, uint sums, uint head0, out attn_hf score) {
    const uint row = tile + key * HISTORY_FRESH_PITCH;
    score = attn_hf_splat(0.0);
    for (uint group = 0u; group < HISTORY_PAIRS; ++group)
        history_keywise_group_hf(group, ATTENTION_SH_UVEC4_LOAD(row + 2u * group),
            ATTENTION_SH_UVEC4_LOAD(row + 2u * group + 1u),
            element_unpack2(ELEMENT_F16, ATTENTION_SH_U32_LOAD((row + HISTORY_KEY_PIECES) * 4u + group)),
            queries, sums, head0, score);
}

#define HISTORY_BATCH 8u

void history_absorb_affine_finish(const uint n, const bool live, history_heads_f8 score, history_uvec4_8 value,
    history_vec2_8 value_coefficients, inout attn_hf maximum, inout attn_hf denominator, inout attn_hlv result,
    inout attn_hf bias) {
    history_heads_f8 weight = history_heads_f8_zero();
    for (uint g = 0u; g < ATTENTION_HEADS; ++g) {
        const float prev_m = attn_hf_get(maximum, g);
        float next = prev_m;
        for (uint j = 0u; j < HISTORY_BATCH; ++j)
            if (j < n)
                next = max(next, history_heads_f8_get(score, g, j));
        const float carry = live ? exp2(prev_m - next) : 1.0;
        float sum = 0.0;
        float offset = attn_hf_get(bias, g) * carry;
        for (uint j = 0u; j < HISTORY_BATCH; ++j) {
            if (j < n) {
                const float probability = exp2(history_heads_f8_get(score, g, j) - next);
                const vec2 vc = history_vec2_8_get(value_coefficients, j);
                sum += probability;
                offset = seismic_fma_rn(probability, vc.y, offset);
                history_heads_f8_set(weight, g, j, probability * vc.x);
            }
        }
        attn_hf_set(denominator, g, seismic_fma_rn(attn_hf_get(denominator, g), carry, sum));
        attn_hf_set(bias, g, offset);
        attn_hf_set(maximum, g, next);
        attn_hlv_scale_one(result, g, carry);
    }
    for (uint j = 0u; j < HISTORY_BATCH; ++j) {
        if (j < n) {
            const attn_lv v = history_code_lv(HISTORY_VALUE_BITS, history_uvec4_8_get(value, j));
            for (uint g = 0u; g < ATTENTION_HEADS; ++g)
                attn_hlv_fma_one(result, g, history_heads_f8_get(weight, g, j), v);
        }
    }
}

#define HISTORY_ABSORB_AFFINE_INLINE(N, LIVE, Q, QSUM, KEY, KEY_COEFFS, VALUE, VALUE_COEFFS, MAXIMUM, DENOMINATOR, RESULT, BIAS) \
    do {                                                                      \
        const uint _haa_n = (N);                                              \
        history_heads_f8 _haa_score = history_heads_f8_zero();                \
        for (uint _haa_j = 0u; _haa_j < HISTORY_BATCH; ++_haa_j) {            \
            bool _haa_held;                                                   \
            if (seismic_steer(_haa_held, _haa_j < _haa_n)) {                  \
                const attn_lv _haa_k = history_code_lv(HISTORY_KEY_BITS, history_uvec4_8_get((KEY), _haa_j)); \
                const vec2 _haa_kc = history_vec2_8_get((KEY_COEFFS), _haa_j); \
                for (uint _haa_g = 0u; _haa_g < ATTENTION_HEADS; ++_haa_g) {  \
                    const float _haa_part = attn_lv_dot(attn_hlv_get((Q), _haa_g), _haa_k); \
                    float _haa_s;                                             \
                    REDUCE_SUBGROUP_SUM_F32_INLINE(                           \
                        seismic_fma_rn(_haa_kc.x, _haa_part, _haa_kc.y * attn_hf_get((QSUM), _haa_g)), \
                        _haa_s);                                              \
                    history_heads_f8_set(_haa_score, _haa_g, _haa_j, _haa_s); \
                }                                                             \
            }                                                                 \
        }                                                                     \
        history_absorb_affine_finish(_haa_n, (LIVE), _haa_score, (VALUE), (VALUE_COEFFS), (MAXIMUM), (DENOMINATOR), (RESULT), (BIAS)); \
    } while (false)

#endif
