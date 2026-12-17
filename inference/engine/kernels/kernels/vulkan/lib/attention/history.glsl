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
void history_lane_load(const uint b, uint64_t row, uint lane, out uint w[HISTORY_LANE_WORDS]) {
    const uint bits = ATTENTION_E * b;
    [[unroll]] for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
        w[j] = 0u;
    if (bits == 128u) {
        const uvec4 words = element_uvec4_at(row + uint64_t(lane) * 16ul);
        [[unroll]] for (uint j = 0u; j < 4u; ++j)
            w[j] = words[j];
    } else if (bits == 64u) {
        const uvec2 pair = element_uvec2_at(row + uint64_t(lane) * 8ul);
        w[0] = pair.x;
        w[1] = pair.y;
    } else if (bits == 32u) {
        w[0] = element_u32_at(row + uint64_t(lane) * 4ul);
    } else {
        w[0] = element_u32_at(row + uint64_t(lane * bits / 32u) * 4ul) >> ((lane * bits) % 32u);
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
float history_code(const uint b, uint w[HISTORY_LANE_WORDS], uint i) {
    return history_code_at(b, w[(i * b) / 32u], (i * b) % 32u);
}

// Code i of this lane's codes decoded with its group's pair `sz` (scale,
// zero): code * scale + zero, one F32 FMA. Every read of an affine element
// decodes through it.
float history_decoded(const uint b, uint w[HISTORY_LANE_WORDS], vec2 sz, uint i) {
    return seismic_fma_rn(history_code(b, w, i), sz.x, sz.y);
}

// The B-bit encoding of one vector held by a subgroup (each lane owns its E
// columns): this lane's codes `w`, code i at bits B * i of word (i * B) / 32
// (as `history_lane_load` reads them), and its group's f16-rounded (scale,
// zero) pair `sz`. Per group, zero = f16(min), scale = f16((max - min) / L),
// code = min(L, u32(fma(x - zero, 1 / scale, 0.5))), 0 when scale is 0. The
// whole subgroup calls it.
void history_quantize(const uint b, float x[ATTENTION_E], out uint w[HISTORY_LANE_WORDS], out vec2 sz) {
    const uint levels = history_levels(b);
    float low = x[0], high = x[0];
    [[unroll]] for (uint i = 1u; i < ATTENTION_E; ++i) {
        low = min(low, x[i]);
        high = max(high, x[i]);
    }
    // The group's range, over its HISTORY_PAIR_LANES neighbouring lanes.
    [[unroll]] for (uint offset = 1u; offset < 32u; offset *= 2u) {
        if (offset < HISTORY_PAIR_LANES) {
            low = min(low, subgroupShuffleXor(low, offset));
            high = max(high, subgroupShuffleXor(high, offset));
        }
    }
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
    [[unroll]] for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
        w[j] = 0u;
    [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i) {
        const float t = seismic_fma_rn(x[i] - zero, inverse, 0.5);
        const uint c = min(uint(max(t, 0.0)), levels);
        w[(i * b) / 32u] |= c << ((i * b) % 32u);
    }
    sz = vec2(scale, zero);
}

// This lane's share of a code row's words from its codes `w`
// (`history_quantize`): the number of words it stores from word
// lane * E * B / 32, held in `w`. With E * B >= 32 they are its own E * B / 32
// words; else 32 / (E * B) neighbouring lanes share a word, joined into the
// first one's w[0], which stores it (the others store none). The whole
// hardware subgroup calls it; `b` may differ across it (a key and a value
// encoded side by side), so each join step runs where any lane shares a
// word, and only those lanes take it.
uint history_lane_words(const uint b, inout uint w[HISTORY_LANE_WORDS], uint lane) {
    const uint bits = ATTENTION_E * b;
    bool shares;
    if (!seismic_steer(shares, bits < 32u))
        return bits / 32u;
    const uint sharing = shares ? 32u / bits : 1u;
    uint joined = w[0] << ((lane % sharing) * bits);
    [[unroll]] for (uint offset = 1u; offset < 32u; offset *= 2u) {
        bool joining;
        if (seismic_steer(joining, offset < sharing)) {
            const uint other = subgroupShuffleXor(joined, offset);
            if (joining)
                joined |= other;
        }
    }
    if (shares)
        w[0] = joined;
    return shares ? (lane % sharing == 0u ? 1u : 0u) : bits / 32u;
}

// Stores one vector's encoding as its code row at byte address `row` and its
// pairs at the f16 handle `coefficients` (pair p is elements 2p, scale, and
// 2p + 1, zero): this lane's `words` words `w` of the row and its group's
// pair `sz` (`history_quantize`, joined by `history_lane_words`).
void history_store(const uint b, uint w[HISTORY_LANE_WORDS], uint words, vec2 sz, uint64_t row, Out coefficients,
    uint lane) {
    const uint first = lane * ATTENTION_E * b / 32u;
    const uint64_t at = row + uint64_t(first) * 4ul;
    if (words == 4u && (at & 15ul) == 0ul) {
        uvec4 chunk = uvec4(0u);
        [[unroll]] for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
            if (j < 4u)
                chunk[j] = w[j];
        element_uvec4_put(at, chunk);
    } else if (words == 2u && (at & 7ul) == 0ul) {
        element_uvec2_put(at, uvec2(w[0], w[1]));
    } else {
        [[unroll]] for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
            if (j < words)
                element_u32_put(at + uint64_t(j) * 4ul, w[j]);
    }
    if (lane % HISTORY_PAIR_LANES == 0u)
        out_put2(coefficients, 2ul * uint64_t(lane / HISTORY_PAIR_LANES), sz.x, sz.y);
}

// One vector's encoding (`history_quantize`, this lane's part) into shared
// memory: the code row from shared u32 `row`, the pairs from shared u32
// `pairs`; stored only where `live`. The whole hardware subgroup calls it.
void history_shared_store(const uint b, uint w[HISTORY_LANE_WORDS], vec2 sz, uint row, uint pairs, uint lane,
    const bool live) {
    const uint words = history_lane_words(b, w, lane);
    const uint first = lane * ATTENTION_E * b / 32u;
    if (!live)
        return;
    [[unroll]] for (uint j = 0u; j < HISTORY_LANE_WORDS; ++j)
        if (j < words)
            seismic_shared_u32[row + first + j] = w[j];
    if (lane % HISTORY_PAIR_LANES == 0u)
        seismic_shared_u32[pairs + lane / HISTORY_PAIR_LANES] = element_pack2(ELEMENT_F16, sz.x, sz.y);
}


#endif
// ---------------------------------------------------------------------------
// The lane's E columns of batch row `row`'s prepared key (rounded by the
// entry's key rounding and to A, as `history_hold` takes it) or value for
// `kv_head`: the one preparation of a fresh row, for its append and every
// read of it. A stored-key value is the prepared key. The whole hardware
// subgroup calls it; `is_key` may differ across it (a key and a value
// prepared side by side), so each preparation runs where any lane takes it,
// and a value preparation replaces a key one where the lane takes the value.
void history_fresh_row(const bool is_key, uint64_t row, uint kv_head, uint lane, out float x[ATTENTION_E]) {
    const uint64_t source = (row * ATTENTION_KV + kv_head) * ATTENTION_W * uint64_t(ELEMENT_BYTES(ACTIVATION_A));
    const float epsilon = element_word_f32(SEISMIC_PARAM_EPSILON);
    const bool keyed = is_key || ATTENTION_STORED_KEY;
    bool keying;
    if (seismic_steer(keying, keyed)) {
        attention_prepare(SEISMIC_PTR(SEISMIC_BUFFER_KEY) + source, ATTENTION_NORM,
            SEISMIC_PTR(SEISMIC_BUFFER_KEY_NORM), SEISMIC_PTR(SEISMIC_BUFFER_COORDINATES) + row * 16ul,
            SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_COMPONENTS), SEISMIC_PTR(SEISMIC_BUFFER_ROTARY_FREQUENCIES),
            ATTENTION_AMPLITUDE_BUFFER, epsilon, lane, ATTENTION_KEY_ROUNDING, x);
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            x[i] = element_round(ACTIVATION_A, x[i]);
    }
    bool valuing;
    if (seismic_steer(valuing, !keyed)) {
        float value[ATTENTION_E];
        attention_value(SEISMIC_PTR(SEISMIC_BUFFER_VALUE) + source, ATTENTION_VALUE_NORM_BUFFER, epsilon, lane, value);
        if (valuing)
            x = value;
    }
}

// One fresh row of kv head `kv_head` (the subgroup's E columns per lane `x`,
// `history_fresh_row`) as history holds it, appended at history row
// `destination` unless that is negative; a stored-key history appends the
// key alone. Dense history holds x itself; affine history holds its encoding
// (`history_quantize`), and when the caller reads the row (`read`) x becomes
// that encoding decoded (`history_decoded`), so every reader of the row reads
// what history will hold. The whole subgroup calls it.
void history_hold(attention_history h, const bool is_key, int destination, uint kv_head, uint lane,
    const bool read, inout float x[ATTENTION_E]) {
#ifndef ATTENTION_AFFINE_HISTORY
    if (!is_key && ATTENTION_STORED_KEY)
        return;
    if (destination >= 0) {
        const uint64_t head_elements = uint64_t(ATTENTION_W);
        attention_append(history_out(is_key ? h.key : h.value, uint64_t(destination), h.slab_rows,
            uint64_t(ATTENTION_KV) * head_elements, head_elements, kv_head), 0, 0u, lane, x);
    }
#else

    const uint b = is_key ? HISTORY_KEY_BITS : HISTORY_VALUE_BITS;
    uint w[HISTORY_LANE_WORDS];
    vec2 sz;
    history_quantize(b, x, w, sz);
    // The row's words, joined by the whole hardware subgroup where any of its
    // logical subgroups stores (`destination` may differ between them).
    bool storing;
    if (seismic_steer(storing, destination >= 0)) {
        uint joined[HISTORY_LANE_WORDS] = w;
        const uint words = history_lane_words(b, joined, lane);
        if (storing) {
            const uint64_t code_bytes = uint64_t(history_row_words(b)) * 4ul;
            const uint64_t pair_elements = 2ul * uint64_t(HISTORY_PAIRS);
            history_store(b, joined, words, sz, history_address(is_key ? h.key_codes : h.value_codes,
                    uint64_t(destination), h.slab_rows, uint64_t(ATTENTION_KV) * code_bytes, code_bytes, kv_head),
                history_out(is_key ? h.key_coefficients : h.value_coefficients, uint64_t(destination),
                    h.slab_rows, uint64_t(ATTENTION_KV) * pair_elements, pair_elements, kv_head), lane);
        }
    }
    if (read) {
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            x[i] = history_decoded(b, w, sz, i);
    }

#endif
}

// Appends batch row `row`'s key and value for `kv_head` (its key alone for a
// stored-key history) at history row `destination`, a logical subgroup a row.
// The whole hardware subgroup calls it and prepares where any of its logical
// subgroups appends; one without a destination (negative) prepares row
// `existing`, which exists, and stores nothing.
void history_append_fresh(attention_history h, uint64_t row, uint64_t existing, uint kv_head, int destination) {
    bool appending;
    if (!seismic_steer(appending, destination >= 0))
        return;
    const uint64_t source = appending ? row : existing;
    float x[ATTENTION_E];
    history_fresh_row(true, source, kv_head, SEISMIC_LANE, x);
    history_hold(h, true, destination, kv_head, SEISMIC_LANE, false, x);
    if (ATTENTION_STORED_KEY)
        return;
    history_fresh_row(false, source, kv_head, SEISMIC_LANE, x);
    history_hold(h, false, destination, kv_head, SEISMIC_LANE, false, x);
}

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
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            even[i] = seismic_fma_rn(even[i], sz.x, sz.y);
            odd[i] = seismic_fma_rn(odd[i], sz.x, sz.y);
        }
        return element_pack8(ELEMENT_F16, even, odd);
    } else {
        const uint w0 = element_u32_at(word);
        vec4 even = history_unpack_u8(w0 & 0x0f0f0f0fu);
        vec4 odd = history_unpack_u8((w0 >> 4u) & 0x0f0f0f0fu);
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            even[i] = seismic_fma_rn(even[i], sz.x, sz.y);
            odd[i] = seismic_fma_rn(odd[i], sz.x, sz.y);
        }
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
            seismic_shared_uvec4[(base + k * flash_pitch(w) + staged) / 8u] = first + int(k) < tile_end
                ? history_piece_dense(stored_offset(base_row, uint64_t(k) * row_elements), column + staged)
                : uvec4(0u);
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
            seismic_shared_uvec4[(base + k * flash_pitch(w) + staged) / 8u] = first + int(k) < tile_end
                ? history_piece_affine(b, base_codes + uint64_t(k) * row_code_bytes,
                      stored_offset(base_pairs, uint64_t(k) * row_pair_elements), column + staged)
                : uvec4(0u);
        }
#endif
        return;
    }
    for (uint item = SEISMIC_THREAD; item < FLASH_KEYS * pieces; item += gl_WorkGroupSize.x) {
        const uint k = item / pieces;
        const uint staged = (item % pieces) * 8u;
        const int t = first + int(k);
        seismic_shared_uvec4[(base + k * flash_pitch(w) + staged) / 8u] =
            t < end ? history_piece(h, is_key, t, kv_head, column + staged) : uvec4(0u);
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

// Logical lane `lane`'s byte address `a`.
uint64_t history_shuffle(uint64_t a, uint lane) { return packUint2x32(seismic_shuffle(unpackUint2x32(a), lane)); }

// Key `k`'s row of a keywise batch: at `rows` + k * `row_stride` bytes when
// `contiguous`, else lane k's `scattered` row. The whole hardware subgroup
// calls it; `contiguous` may differ across it, so the rows are gathered from
// their lanes where any logical subgroup's are scattered.
uint64_t history_keywise_row(const bool contiguous, uint64_t rows, uint64_t row_stride, uint64_t scattered, uint k) {
    bool gathering;
    if (seismic_steer(gathering, !contiguous)) {
        const uint64_t gathered = history_shuffle(scattered, k);
        if (gathering)
            return gathered;
    }
    return rows + uint64_t(k) * row_stride;
}

// The keywise form (`attention_keywise_*`) over affine history, a batch of up
// to ATTENTION_KEYS keys at a time. Lane t's score of key t is, per group,
// scale * (q . code) + zero * sum(q) over the whole width; each lane decodes
// its E value columns (code * scale + zero) as it accumulates them. Every
// history row is read coalesced (consecutive lanes read consecutive 16 bytes
// of a row, from `rows` + k * `row_stride` within one slab part or from lane
// k's `history_source` across a slab or span edge) through the subgroup's
// staging tile: lane t reading key t's row directly leaves each load
// instruction one 16-byte piece of 32 rows, which streams DRAM at about half
// the rate. The tile is [ATTENTION_KEYS][HISTORY_STAGE_PITCH] uvec4: a row
// holds HISTORY_STAGE_CHUNK key code bytes, or a value's codes
// (HISTORY_VALUE_PIECES uvec4) then its coefficient pairs, then a pad keeping
// a quarter subgroup's row reads on distinct banks.
#define HISTORY_STAGE_CHUNK (ATTENTION_W < 128u ? ATTENTION_W : 128u)
#define HISTORY_VALUE_PIECES (ATTENTION_W * HISTORY_VALUE_BITS / 128u)
#define HISTORY_STAGE_PITCH (max(HISTORY_STAGE_CHUNK / 16u, HISTORY_VALUE_PIECES + (HISTORY_PAIRS + 3u) / 4u) + 1u)
// The words a lane's value codes of one vector span, when whole.
#define HISTORY_VALUE_WORDS (ATTENTION_E * HISTORY_VALUE_BITS > 32u ? ATTENTION_E * HISTORY_VALUE_BITS / 32u : 1u)

// One group's share of a keywise score: its 32 codes (`low`, then `high`,
// four a word) against the heads head0.. of the keywise queries, corrected
// with the group's pair `sz` and the query group sums at shared float `sums`
// ([G][HISTORY_PAIRS]).
void history_keywise_group(uint group, uvec4 low, uvec4 high, vec2 sz, uint queries, uint sums, uint head0,
    inout float score[ATTENTION_HEADS]) {
    float dot[ATTENTION_HEADS];
    [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g)
        dot[g] = 0.0;
    [[unroll]] for (uint piece = 0u; piece < 2u; ++piece) {
        const uvec4 words = piece == 0u ? low : high;
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            const uint column = group * HISTORY_GROUP + piece * 16u + j * 4u;
            const vec4 k = history_unpack_u8(words[j]);
            [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g) {
                const vec4 q = attention_keywise_query(queries, head0 + g, column);
                float d = dot[g];
                [[unroll]] for (uint i = 0u; i < 4u; ++i)
                    d = seismic_fma_rn(q[i], k[i], d);
                dot[g] = d;
            }
        }
    }
    [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g)
        score[g] = seismic_fma_rn(sz.x, dot[g],
            seismic_fma_rn(sz.y, seismic_shared_f32[sums + (head0 + g) * HISTORY_PAIRS + group], score[g]));
}

// Lane t's scores of key t of a batch whose last key is `last` (when
// `contiguous`, key k's code row at `rows` + k * `row_stride` bytes and lane
// t's pairs at `pairs`; else from lane k's `s`), the rows passing through the
// tile at shared uvec4 `tile` HISTORY_STAGE_CHUNK columns at a time. Rows past
// the batch repeat its last key.
void history_keywise_score(const uint last, const bool contiguous, history_source s, uint64_t rows,
    uint64_t row_stride, Stored pairs, uint tile, uint queries, uint sums, uint head0,
    out float score[ATTENTION_HEADS]) {
    const uint lane = SEISMIC_LANE;
    const uint pieces = HISTORY_STAGE_CHUNK / 16u;
    const uint pitch = HISTORY_STAGE_PITCH;
    const Stored pair_row = contiguous ? pairs : s.key_pairs;
    [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g)
        score[g] = 0.0;
    [[unroll]] for (uint first = 0u; first < ATTENTION_W; first += HISTORY_STAGE_CHUNK) {
        uvec4 staged[HISTORY_STAGE_CHUNK / 16u];
        [[unroll]] for (uint i = 0u; i < pieces; ++i) {
            const uint item = i * 32u + lane;
            const uint k = min(item / pieces, last);
            const uint64_t row = history_keywise_row(contiguous, rows, row_stride, s.key_row, k);
            staged[i] = element_uvec4_at(row + uint64_t(first + (item % pieces) * 16u));
        }
        // The tile's previous rows are read.
        subgroupBarrier();
        [[unroll]] for (uint i = 0u; i < pieces; ++i) {
            const uint item = i * 32u + lane;
            seismic_shared_uvec4[tile + (item / pieces) * pitch + item % pieces] = staged[i];
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        [[unroll]] for (uint group = first / HISTORY_GROUP; group < (first + HISTORY_STAGE_CHUNK) / HISTORY_GROUP;
            ++group) {
            const uint piece = (group * HISTORY_GROUP - first) / 16u;
            history_keywise_group(group, seismic_shared_uvec4[tile + lane * pitch + piece],
                seismic_shared_uvec4[tile + lane * pitch + piece + 1u],
                stored_at2(pair_row, 2ul * uint64_t(group)), queries, sums, head0, score);
        }
    }
}

// Stage the value rows of a batch whose last key is `last` after scoring (`pair_stride` in elements).
// Reading them directly into the tile avoids keeping W/16 code vectors and
// W/32 coefficient words live across the key score, which otherwise limits
// occupancy for wide heads.
void history_keywise_value_stage(const uint last, const bool contiguous, history_source s, uint64_t rows,
    uint64_t row_stride, Stored pairs, uint64_t pair_stride, uint tile) {
    const uint lane = SEISMIC_LANE;
    const uint pitch = HISTORY_STAGE_PITCH;
    subgroupBarrier();
    [[unroll]] for (uint i = 0u; i < HISTORY_VALUE_PIECES; ++i) {
        const uint item = i * 32u + lane;
        const uint k = min(item / HISTORY_VALUE_PIECES, last);
        const uint64_t row = history_keywise_row(contiguous, rows, row_stride, s.value_row, k);
        seismic_shared_uvec4[tile + (item / HISTORY_VALUE_PIECES) * pitch + item % HISTORY_VALUE_PIECES] =
            element_uvec4_at(row + uint64_t(item % HISTORY_VALUE_PIECES) * 16ul);
    }
    if (contiguous) {
        [[unroll]] for (uint i = 0u; i < HISTORY_PAIRS; ++i) {
            const uint item = i * 32u + lane;
            seismic_shared_u32[(tile + (item / HISTORY_PAIRS) * pitch + HISTORY_VALUE_PIECES) * 4u + item % HISTORY_PAIRS] =
                stored_u32_at(stored_offset(pairs, uint64_t(min(item / HISTORY_PAIRS, last)) * pair_stride),
                    uint64_t(item % HISTORY_PAIRS));
        }
    } else {
        [[unroll]] for (uint i = 0u; i < HISTORY_PAIRS; ++i)
            seismic_shared_u32[(tile + lane * pitch + HISTORY_VALUE_PIECES) * 4u + i] =
                stored_u32_at(s.value_pairs, uint64_t(i));
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

// The narrower-head path prefetches the values of a batch whose last key is
// `last` while keys are scored. It retains that overlap where storing the
// batch in registers does not cost occupancy.
void history_keywise_value_load(const uint last, const bool contiguous, history_source s, uint64_t rows,
    uint64_t row_stride, Stored pairs, uint64_t pair_stride, out uvec4 codes[HISTORY_VALUE_PIECES],
    out uint coefficients[HISTORY_PAIRS]) {
    const uint lane = SEISMIC_LANE;
    [[unroll]] for (uint i = 0u; i < HISTORY_VALUE_PIECES; ++i) {
        const uint item = i * 32u + lane;
        const uint k = min(item / HISTORY_VALUE_PIECES, last);
        const uint64_t row = history_keywise_row(contiguous, rows, row_stride, s.value_row, k);
        codes[i] = element_uvec4_at(row + uint64_t(item % HISTORY_VALUE_PIECES) * 16ul);
    }
    if (contiguous) {
        [[unroll]] for (uint i = 0u; i < HISTORY_PAIRS; ++i) {
            const uint item = i * 32u + lane;
            coefficients[i] = stored_u32_at(
                stored_offset(pairs, uint64_t(min(item / HISTORY_PAIRS, last)) * pair_stride),
                uint64_t(item % HISTORY_PAIRS));
        }
    } else {
        [[unroll]] for (uint i = 0u; i < HISTORY_PAIRS; ++i)
            coefficients[i] = stored_u32_at(s.value_pairs, uint64_t(i));
    }
}

void history_keywise_value_store(const bool contiguous, uvec4 codes[HISTORY_VALUE_PIECES],
    uint coefficients[HISTORY_PAIRS], uint tile) {
    const uint lane = SEISMIC_LANE;
    const uint pitch = HISTORY_STAGE_PITCH;
    subgroupBarrier();
    [[unroll]] for (uint i = 0u; i < HISTORY_VALUE_PIECES; ++i) {
        const uint item = i * 32u + lane;
        seismic_shared_uvec4[tile + (item / HISTORY_VALUE_PIECES) * pitch + item % HISTORY_VALUE_PIECES] = codes[i];
    }
    if (contiguous) {
        [[unroll]] for (uint i = 0u; i < HISTORY_PAIRS; ++i) {
            const uint item = i * 32u + lane;
            seismic_shared_u32[(tile + (item / HISTORY_PAIRS) * pitch + HISTORY_VALUE_PIECES) * 4u + item % HISTORY_PAIRS] =
                coefficients[i];
        }
    } else {
        [[unroll]] for (uint i = 0u; i < HISTORY_PAIRS; ++i)
            seismic_shared_u32[(tile + lane * pitch + HISTORY_VALUE_PIECES) * 4u + i] = coefficients[i];
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

// The value product of a batch of `n` keys from the tile: each lane decodes
// its E columns of key j (code * scale + zero) and accumulates them with the
// key's weights. `n` may differ across the hardware subgroup, which walks
// the most keys any of its logical subgroups has.
void history_keywise_values(const uint n, uint tile, uint weights, inout float result[ATTENTION_HEADS][ATTENTION_E]) {
    const uint lane = SEISMIC_LANE;
    const uint bits = ATTENTION_E * HISTORY_VALUE_BITS;
    bool live;
    for (uint j = 0u; seismic_steer(live, j < n); ++j) {
        if (live) {
            const uint row = (tile + j * HISTORY_STAGE_PITCH) * 4u;
            uint w[HISTORY_LANE_WORDS];
            [[unroll]] for (uint k = 0u; k < HISTORY_LANE_WORDS; ++k)
                w[k] = 0u;
            if (bits >= 32u) {
                [[unroll]] for (uint k = 0u; k < HISTORY_VALUE_WORDS; ++k)
                    w[k] = seismic_shared_u32[row + lane * HISTORY_VALUE_WORDS + k];
            } else {
                w[0] = seismic_shared_u32[row + lane * bits / 32u] >> ((lane * bits) % 32u);
            }
            const vec2 sz = element_unpack2(ELEMENT_F16,
                seismic_shared_u32[row + HISTORY_VALUE_PIECES * 4u + lane / HISTORY_PAIR_LANES]);
            float v[ATTENTION_E];
            [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                v[i] = history_decoded(HISTORY_VALUE_BITS, w, sz, i);
            attention_keywise_accumulate(weights, j, v, result);
        }
    }
}

// Absorbs a historical batch of `n` (at most ATTENTION_KEYS) affine keys and
// values into the online state of the heads head0..: when `contiguous`, key
// k's code row is at `keys` + k * `key_stride` bytes and pairs at element
// offset k * `pair_stride` from `key_pairs` (values likewise); else lane k
// holds key k's `s`. `tile` is the subgroup's staging tile (shared uvec4),
// `weights` its shared weights (`attention_keywise_softmax`). An empty batch
// (`n` 0) reads key 0 and absorbs nothing, through the same subgroup barriers
// as any other.
void history_keywise_absorb(const uint n, const bool contiguous, history_source s, uint64_t keys, Stored key_pairs,
    uint64_t key_stride, uint64_t values, Stored value_pairs, uint64_t value_stride, uint64_t pair_stride,
    uint tile, uint queries, uint sums, uint head0, uint weights, inout float maximum[ATTENTION_HEADS],
    inout float denominator[ATTENTION_HEADS], inout float result[ATTENTION_HEADS][ATTENTION_E]) {
    const uint last = max(n, 1u) - 1u;
    const Stored lane_key_pairs = stored_offset(key_pairs, uint64_t(min(SEISMIC_LANE, last)) * pair_stride);
    // At 512 columns the prefetched values occupy at least 144 registers;
    // shorter heads retain their overlap with scoring.
    if (ATTENTION_W < 512u) {
        uvec4 codes[HISTORY_VALUE_PIECES];
        uint coefficients[HISTORY_PAIRS];
        history_keywise_value_load(
            last, contiguous, s, values, value_stride, value_pairs, pair_stride, codes, coefficients);
        float score[ATTENTION_HEADS];
        history_keywise_score(
            last, contiguous, s, keys, key_stride, lane_key_pairs, tile, queries, sums, head0, score);
        attention_keywise_softmax(n, score, weights, maximum, denominator, result);
        history_keywise_value_store(contiguous, codes, coefficients, tile);
    } else {
        float score[ATTENTION_HEADS];
        history_keywise_score(
            last, contiguous, s, keys, key_stride, lane_key_pairs, tile, queries, sums, head0, score);
        attention_keywise_softmax(n, score, weights, maximum, denominator, result);
        history_keywise_value_stage(last, contiguous, s, values, value_stride, value_pairs, pair_stride, tile);
    }
    history_keywise_values(n, tile, weights, result);
}

// Fresh keys in a keywise batch (rows of this batch, encoded in registers as
// `history_hold` would append them) reach the same per-group score and value
// product through the tile. Key rows are written whole: key j's code row
// (W / 16 uvec4) then its pairs at uvec4 j * HISTORY_FRESH_PITCH (odd, so a
// quarter subgroup's row reads fall on distinct banks), up to
// HISTORY_FRESH_KEYS of them per step; value rows use the history value layout
// at row hist_n + j of the tile alongside any historical prefix.
#define HISTORY_FRESH_PITCH ((HISTORY_KEY_PIECES + (HISTORY_PAIRS + 3u) / 4u) | 1u)
#define HISTORY_FRESH_KEYS min(ATTENTION_KEYS, ATTENTION_KEYS * HISTORY_STAGE_PITCH / HISTORY_FRESH_PITCH)

// Key j of a fresh step, encoded (`history_quantize`: this lane's codes `w`
// and its group's `sz`), into its row of the tile at shared uvec4 `tile`
// where `live`. The whole hardware subgroup calls it.
void history_keywise_fresh_key(uint j, uint w[HISTORY_LANE_WORDS], vec2 sz, uint tile, const bool live) {
    const uint row = (tile + j * HISTORY_FRESH_PITCH) * 4u;
    history_shared_store(HISTORY_KEY_BITS, w, sz, row, row + HISTORY_KEY_PIECES * 4u, SEISMIC_LANE, live);
}

// Value `slot` of a batch, encoded, into its row of the tile where `live`.
void history_keywise_fresh_value(uint slot, uint w[HISTORY_LANE_WORDS], vec2 sz, uint tile, const bool live) {
    const uint row = (tile + slot * HISTORY_STAGE_PITCH) * 4u;
    history_shared_store(HISTORY_VALUE_BITS, w, sz, row, row + HISTORY_VALUE_PIECES * 4u, SEISMIC_LANE, live);
}

// Scores staged fresh key `key` from its whole row in the tile
// (`history_keywise_fresh_key`), group by group as `history_keywise_score`
// forms a history key's.
void history_keywise_fresh_score(uint key, uint tile, uint queries, uint sums, uint head0,
    out float score[ATTENTION_HEADS]) {
    const uint row = tile + key * HISTORY_FRESH_PITCH;
    [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g)
        score[g] = 0.0;
    [[unroll]] for (uint group = 0u; group < HISTORY_PAIRS; ++group)
        history_keywise_group(group, seismic_shared_uvec4[row + 2u * group],
            seismic_shared_uvec4[row + 2u * group + 1u],
            element_unpack2(ELEMENT_F16, seismic_shared_u32[(row + HISTORY_KEY_PIECES) * 4u + group]), queries, sums,
            head0, score);
}

// ---------------------------------------------------------------------------
// The online-softmax state of a subgroup's ATTENTION_HEADS query heads absorbing `n` (at most
// HISTORY_BATCH) affine-coded keys and values, with this lane's group pairs,
// or nothing where not `live` (`n` 0, a logical subgroup past its keys,
// whose whole hardware subgroup calls it).
// Scores are corrected, not decoded: the sum over groups of
// scale * (q . code) + zero * sum(q), each lane adding its columns' share
// (`qsum` is the sum of this lane's query columns). The value product
// accumulates (p * scale) * code into `result` and sum(p * zero) into this
// lane's per-head `bias`, both carried by the same factor, so result + bias is
// the attended sum.
#define HISTORY_BATCH 8u

void history_absorb_affine(const uint n, const bool live, float q[ATTENTION_HEADS][ATTENTION_E],
    float qsum[ATTENTION_HEADS], uint key[HISTORY_BATCH][HISTORY_LANE_WORDS], vec2 key_coefficients[HISTORY_BATCH],
    uint value[HISTORY_BATCH][HISTORY_LANE_WORDS],
    vec2 value_coefficients[HISTORY_BATCH], inout float maximum[ATTENTION_HEADS],
    inout float denominator[ATTENTION_HEADS], inout float result[ATTENTION_HEADS][ATTENTION_E],
    inout float bias[ATTENTION_HEADS]) {
    // `n` may differ across the hardware subgroup: a key is scored where any
    // lane holds it.
    float score[ATTENTION_HEADS][HISTORY_BATCH];
    [[unroll]] for (uint j = 0u; j < HISTORY_BATCH; ++j) {
        bool held;
        if (seismic_steer(held, j < n)) {
            float k[ATTENTION_E];
            [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                k[i] = history_code(HISTORY_KEY_BITS, key[j], i);
            [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g) {
                float partial = 0.0;
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                    partial = seismic_fma_rn(q[g][i], k[i], partial);
                score[g][j] = seismic_subgroup_sum_f32(seismic_fma_rn(key_coefficients[j].x, partial,
                    key_coefficients[j].y * qsum[g]));
            }
        }
    }
    // Each value code's weight: its probability times the value scale.
    float weight[ATTENTION_HEADS][HISTORY_BATCH];
    [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g) {
        float next = maximum[g];
        [[unroll]] for (uint j = 0u; j < HISTORY_BATCH; ++j)
            if (j < n)
                next = max(next, score[g][j]);
        // Absorbing nothing leaves the state as it is, an empty state too.
        const float carry = live ? exp2(maximum[g] - next) : 1.0;
        float sum = 0.0;
        float offset = bias[g] * carry;
        [[unroll]] for (uint j = 0u; j < HISTORY_BATCH; ++j) {
            if (j < n) {
                const float probability = exp2(score[g][j] - next);
                sum += probability;
                offset = seismic_fma_rn(probability, value_coefficients[j].y, offset);
                weight[g][j] = probability * value_coefficients[j].x;
            }
        }
        denominator[g] = seismic_fma_rn(denominator[g], carry, sum);
        bias[g] = offset;
        maximum[g] = next;
        [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
            result[g][i] *= carry;
    }
    [[unroll]] for (uint j = 0u; j < HISTORY_BATCH; ++j) {
        if (j < n) {
            float v[ATTENTION_E];
            [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                v[i] = history_code(HISTORY_VALUE_BITS, value[j], i);
            [[unroll]] for (uint g = 0u; g < ATTENTION_HEADS; ++g)
                [[unroll]] for (uint i = 0u; i < ATTENTION_E; ++i)
                    result[g][i] = seismic_fma_rn(weight[g][j], v[i], result[g][i]);
        }
    }
}

#endif
