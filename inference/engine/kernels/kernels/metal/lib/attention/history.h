#ifdef ATTENTION_AFFINE_HISTORY
// history shared attention mechanisms; included at the original declaration point.
// ---------------------------------------------------------------------------
// Affine K8/V4 history (`attention_*_k8v4`). A (history row, kv head)
// vector is a code row of W * B / 32 u32 words (code i at bits B * (i % (32 /
// B)) of word i / (32 / B)) plus one F16 (scale, zero) pair per group of
// GROUP consecutive columns, pairs in group order; decoded value = code *
// scale + zero with its group's pair. A lane holding E columns of a vector
// owns E * B code bits: whole words when E * B >= 32, else a part of a word
// shared with its neighbours; its columns lie in one group, shared by
// GROUP / E neighbouring lanes.
// ---------------------------------------------------------------------------

// The codec's geometry (attention.seismic's AFFINE_*): key and value code
// bits, and the columns per (scale, zero) pair.
#define ATTENTION_KEY_BITS SEISMIC_CONST_AFFINE_KEY_BITS
#define ATTENTION_VALUE_BITS SEISMIC_CONST_AFFINE_VALUE_BITS
#define ATTENTION_GROUP SEISMIC_CONST_AFFINE_GROUP

template <uint B>
struct lane_codes {
    // Compile-time constants (MSL admits no non-constant-space static data).
    enum : uint {
        bits = ATTENTION_E * B,
        words = (bits + 31) / 32,
        row_words = ATTENTION_W * B / 32,
        levels = (1u << B) - 1u,
        // (scale, zero) pairs per vector, and the lanes sharing one.
        pairs = ATTENTION_W / ATTENTION_GROUP,
        pair_lanes = ATTENTION_GROUP / ATTENTION_E,
    };
    static_assert(bits % 32 == 0 || 32 % bits == 0,
        "a lane's codes are whole words or a power-of-two part of one");
    static_assert(ATTENTION_W % ATTENTION_GROUP == 0 && ATTENTION_GROUP % ATTENTION_E == 0,
        "a lane's columns lie in one group");

    // This lane's codes of one vector's code row, shifted so its code i sits
    // at bits B * i of the (i * B / 32)-th word.
    static inline void load(device const uint *row, uint lane, thread uint (&w)[words]) {
        if constexpr (bits == 128) {
            const uint4 quad = *reinterpret_cast<device const uint4 *>(row + lane * 4);
            w[0] = quad.x;
            w[1] = quad.y;
            w[2] = quad.z;
            w[3] = quad.w;
        } else if constexpr (bits == 64) {
            const uint2 pair = *reinterpret_cast<device const uint2 *>(row + lane * 2);
            w[0] = pair.x;
            w[1] = pair.y;
        } else if constexpr (bits >= 32) {
            ATTENTION_UNROLL
            for (uint j = 0; j < words; ++j)
                w[j] = row[lane * words + j];
        } else {
            w[0] = row[lane * bits / 32] >> ((lane * bits) % 32);
        }
    }

    // Code i of this lane's columns, as F32 (exact).
    static inline float code(thread const uint (&w)[words], uint i) {
        return float((w[i * B / 32] >> ((i * B) % 32)) & levels);
    }

    // Every code of this lane's columns, as F32 (exact). Whole words unpack
    // two codes at a time without a conversion instruction: a code c in the
    // mantissa of the half 1024 (0x6400 | c) is 1024 + c exactly, and one
    // half2 subtraction leaves c.
    static inline void unpack(thread const uint (&w)[words], thread float (&x)[ATTENTION_E]) {
        constexpr uint pair_mask = B == 8 ? 0x00FF00FFu : 0x000F000Fu;
        constexpr uint per_word = 32 / B;
        if (bits >= 32) {
            ATTENTION_UNROLL
            for (uint j = 0; j < words; ++j) {
                // Shift s of the word holds codes s and s + per_word / 2 in
                // its two halves.
                ATTENTION_UNROLL
                for (uint s = 0; s < per_word / 2; ++s) {
                    const half2 pair = as_type<half2>(((w[j] >> (s * B)) & pair_mask) | 0x64006400u)
                        - half2(1024.0h);
                    x[j * per_word + s] = float(pair.x);
                    x[j * per_word + s + per_word / 2] = float(pair.y);
                }
            }
        } else {
            ATTENTION_UNROLL
            for (uint i = 0; i < ATTENTION_E; ++i)
                x[i] = code(w, i);
        }
    }
};

// This lane's share of one vector's encoding: its codes, laid out as
// `lane_codes::load` leaves them, and its group's (scale, zero) pair.
template <uint B>
struct lane_encoding {
    uint codes[lane_codes<B>::words];
    half2 pair;
};

// The encoding of one vector held by a simdgroup (lane `lane` owns columns
// [lane * E, lane * E + E)) with B-bit codes: per group, zero = f16(min),
// scale = f16((max - min) / L), code = min(L, u32(fma(x - zero, 1 / scale,
// 0.5))), 0 when scale is 0. The whole simdgroup calls it. It is the codec's
// one encode: what `store` writes and what a fresh row is read as.
template <uint B>
inline lane_encoding<B> quantize(thread const float (&x)[ATTENTION_E]) {
    typedef lane_codes<B> codes;
    float low = x[0];
    float high = x[0];
    ATTENTION_UNROLL
    for (uint i = 1; i < ATTENTION_E; ++i) {
        low = metal::min(low, x[i]);
        high = metal::max(high, x[i]);
    }
    // The group's range, over its pair_lanes neighbouring lanes.
    ATTENTION_UNROLL
    for (uint offset = 1; offset < codes::pair_lanes; offset *= 2) {
        low = metal::min(low, simd_shuffle_xor(low, ushort(offset)));
        high = metal::max(high, simd_shuffle_xor(high, ushort(offset)));
    }
    lane_encoding<B> encoding;
    half zero, scale;
    if (metal::isfinite(low) && metal::isfinite(high)) {
        const float clow = metal::clamp(low, -65504.0f, 65504.0f);
        const float chigh = metal::clamp(high, -65504.0f, 65504.0f);
        zero = half(clow);
        const float base = float(zero);
        scale = half((chigh - clow) / float(codes::levels));
        if (metal::fma(float(codes::levels), float(scale), base) > 65504.0f) {
            scale = half((65504.0f - base) / float(codes::levels));
            if (metal::fma(float(codes::levels), float(scale), base) > 65504.0f)
                scale = as_type<half>(ushort(as_type<ushort>(scale) - 1u));
        }
    } else {
        zero = half(low);
        scale = half((high - low) / float(codes::levels));
    }
    encoding.pair = half2(scale, zero);
    const float inverse = float(scale) > 0.0f ? 1.0f / float(scale) : 0.0f;
    ATTENTION_UNROLL
    for (uint j = 0; j < codes::words; ++j)
        encoding.codes[j] = 0u;
    ATTENTION_UNROLL
    for (uint i = 0; i < ATTENTION_E; ++i) {
        const float t = metal::fma(x[i] - float(zero), inverse, 0.5f);
        const uint c = metal::min(uint(metal::max(t, 0.0f)), uint(codes::levels));
        encoding.codes[i * B / 32] |= c << ((i * B) % 32);
    }
    return encoding;
}

// The writable rows of a coefficient plane (F16 group pairs): its slab
// address table, typed by its element.
typedef slab::Table<element::F16> coefficient_plane;

// Stores a vector's encoding at `row` (its code row) and its group pairs at
// `coefficients`, through the coefficient plane's owner. The whole simdgroup
// calls it.
template <uint B>
inline void store(lane_encoding<B> encoding, device uint *row, element::Out<element::F16> coefficients,
    uint lane) {
    typedef lane_codes<B> codes;
    if constexpr (codes::bits >= 32) {
        device uint *dst = row + lane * codes::words;
        if constexpr (codes::words % 4 == 0) {
            ATTENTION_UNROLL
            for (uint j = 0; j < codes::words; j += 4)
                *reinterpret_cast<device packed_uint4 *>(dst + j) =
                    packed_uint4(encoding.codes[j], encoding.codes[j + 1], encoding.codes[j + 2], encoding.codes[j + 3]);
        } else if constexpr (codes::words % 2 == 0) {
            ATTENTION_UNROLL
            for (uint j = 0; j < codes::words; j += 2)
                *reinterpret_cast<device packed_uint2 *>(dst + j) =
                    packed_uint2(encoding.codes[j], encoding.codes[j + 1]);
        } else {
            ATTENTION_UNROLL
            for (uint j = 0; j < codes::words; ++j)
                dst[j] = encoding.codes[j];
        }
    } else {
        // 32 / bits neighbouring lanes share a word: join their parts.
        constexpr uint sharing = 32 / codes::bits;
        uint joined = encoding.codes[0] << ((lane % sharing) * codes::bits);
        ATTENTION_UNROLL
        for (uint offset = 1; offset < sharing; offset *= 2)
            joined |= simd_shuffle_xor(joined, ushort(offset));
        if (lane % sharing == 0)
            row[lane / sharing] = joined;
    }
    if (lane % codes::pair_lanes == 0)
        coefficients.put2(lane / codes::pair_lanes * 2, float(encoding.pair.x), float(encoding.pair.y));
}

// A fresh key (KEY) or value as history holds it: its prepared vector
// rounded to the activation dtype, then encoded. The one encoding of a fresh
// row: its append stores it and every read of the row takes it. The whole
// simdgroup calls it.
template <bool KEY>
inline lane_encoding<KEY ? ATTENTION_KEY_BITS : ATTENTION_VALUE_BITS> held_encoding(
    thread const float (&x)[ATTENTION_E]) {
    float rounded[ATTENTION_E];
    ATTENTION_UNROLL
    for (uint i = 0; i < ATTENTION_E; ++i)
        rounded[i] = activation::Act::round(x[i]);
    return quantize<KEY ? ATTENTION_KEY_BITS : ATTENTION_VALUE_BITS>(rounded);
}

// Two codes (in the low bits of each half of `codes`) decoded to F16 with
// their group's pair: the codes enter the mantissas of 1024 (0x6400, whose
// F16 ulp is 1), so subtracting 1024 leaves them exact, and one fused F16
// multiply-add applies (scale, zero) with a single rounding of code * scale
// + zero. Every F16 read of an affine vector takes this value.
inline half2 decode_pair(uint codes, half2 pair) {
    const half2 exact = as_type<half2>(codes | 0x64006400u) - half2(1024.0h);
    return metal::fma(exact, half2(pair.x), half2(pair.y));
}

// A code piece (16 bytes, `words`: 128 / B codes, within one group) decoded
// with its group's `pair` to F16 (`decode_pair`), element pairs with the low
// element in the low half. Every staged F16 tile of affine history, and
// DIRECT's history reads, decode through it.
template <uint B>
inline void decode_piece(uint4 words, half2 pair, thread uint (&packed)[64 / B]) {
    constexpr uint PER = 128 / B;
    constexpr uint MASK = (1u << B) - 1u;
    static_assert(ATTENTION_GROUP % PER == 0, "a code piece lies in one group");
    ATTENTION_UNROLL
    for (uint i = 0; i < PER; i += 2) {
        const uint word = words[i * B / 32];
        const uint shift = (i * B) % 32;
        packed[i / 2] =
            as_type<uint>(decode_pair(((word >> shift) & MASK) | (((word >> (shift + B)) & MASK) << 16), pair));
    }
}

// Code piece c of one vector's code row `codes`, with its pairs at
// `coefficients`, decoded (`decode_piece`). DIRECT reads history through it
// and fresh rows through `held`, which decodes with the same `decode_pair`:
// one F16 FMA, a single rounding of code * scale + zero, so a key reads the
// same bits before and after its append.
template <uint B>
inline void read_piece(device const uint *codes, device const half *coefficients, uint c,
    thread uint (&packed)[64 / B]) {
    constexpr uint PER = 128 / B;
    decode_piece<B>(*reinterpret_cast<device const uint4 *>(codes + c * 4),
        *reinterpret_cast<device const half2 *>(coefficients + (c * PER / ATTENTION_GROUP) * 2), packed);
}

// This lane's columns of a vector's encoding, decoded (`decode_pair`).
template <uint B>
inline void decode(lane_encoding<B> encoding, thread float (&x)[ATTENTION_E]) {
    typedef lane_codes<B> codes;
    ATTENTION_UNROLL
    for (uint i = 0; i < ATTENTION_E; i += 2) {
        const uint low = (encoding.codes[i * B / 32] >> ((i * B) % 32)) & codes::levels;
        const uint high = i + 1 < ATTENTION_E
            ? (encoding.codes[(i + 1) * B / 32] >> (((i + 1) * B) % 32)) & codes::levels : 0u;
        const half2 decoded = decode_pair(low | (high << 16), encoding.pair);
        x[i] = float(decoded.x);
        if (i + 1 < ATTENTION_E)
            x[i + 1] = float(decoded.y);
    }
}

// The online-softmax state of G query heads (or a slice of H of them)
// absorbing N affine-coded keys and values, with this lane's group pairs.
// Scores are corrected, not decoded: the sum over groups of scale * (q .
// code) + zero * sum(q), each lane adding its columns' share (`qsum` is the
// sum of this lane's query columns). The value product accumulates (p *
// scale) * code into `output` and sum(p * zero) into this lane's per-head
// `bias`, both carried by the same factor, so output + bias is the attended
// sum.
template <uint N, uint G>
inline void absorb_affine(thread const float (&q)[G][ATTENTION_E],
    thread const float (&qsum)[G],
    thread const uint (&key)[N][lane_codes<ATTENTION_KEY_BITS>::words],
    thread const float2 (&key_coefficients)[N],
    thread const uint (&value)[N][lane_codes<ATTENTION_VALUE_BITS>::words],
    thread const float2 (&value_coefficients)[N],
    thread float (&maximum)[G], thread float (&denominator)[G],
    thread float (&output)[G][ATTENTION_E], thread float (&bias)[G], uint lane) {
    typedef lane_codes<ATTENTION_KEY_BITS> key_codes;
    typedef lane_codes<ATTENTION_VALUE_BITS> value_codes;
    // Codes unpack one token at a time, so only one token's columns are live
    // as F32 next to the scores and the output.
    float score[G][N];
    ATTENTION_UNROLL
    for (uint j = 0; j < N; ++j) {
        float k[ATTENTION_E];
        key_codes::unpack(key[j], k);
        ATTENTION_UNROLL
        for (uint g = 0; g < G; ++g) {
            float partial = 0.0f;
            ATTENTION_UNROLL
            for (uint i = 0; i < ATTENTION_E; ++i)
                partial = metal::fma(q[g][i], k[i], partial);
            score[g][j] = metal::fma(key_coefficients[j].x, partial, key_coefficients[j].y * qsum[g]);
        }
    }
    score_sums(score, lane);
    // Each value code's weight: its probability times the value scale.
    float weight[G][N];
    ATTENTION_UNROLL
    for (uint g = 0; g < G; ++g) {
        float next = maximum[g];
        ATTENTION_UNROLL
        for (uint j = 0; j < N; ++j)
            next = metal::max(next, score[g][j]);
        const float carry = metal::fast::exp2(maximum[g] - next);
        float sum = 0.0f;
        float offset = bias[g] * carry;
        ATTENTION_UNROLL
        for (uint j = 0; j < N; ++j) {
            const float probability = metal::fast::exp2(score[g][j] - next);
            sum += probability;
            offset = metal::fma(probability, value_coefficients[j].y, offset);
            weight[g][j] = probability * value_coefficients[j].x;
        }
        denominator[g] = metal::fma(denominator[g], carry, sum);
        bias[g] = offset;
        maximum[g] = next;
        ATTENTION_UNROLL
        for (uint i = 0; i < ATTENTION_E; ++i)
            output[g][i] *= carry;
    }
    ATTENTION_UNROLL
    for (uint j = 0; j < N; ++j) {
        float v[ATTENTION_E];
        value_codes::unpack(value[j], v);
        ATTENTION_UNROLL
        for (uint g = 0; g < G; ++g)
            ATTENTION_UNROLL
            for (uint i = 0; i < ATTENTION_E; ++i)
                output[g][i] = metal::fma(weight[g][j], v[i], output[g][i]);
    }
}


#endif
