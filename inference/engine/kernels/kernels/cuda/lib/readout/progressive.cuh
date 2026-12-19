// Progressive head readout (`readout.seismic`): the bit planes of a Q8_0 head
// in significance order, the levels of a certified selection over them, and
// the full exact pass. Selection rows: at most SEISMIC_CONST_VERIFY_ROWS. Plane
// placement as in the Metal `lib/readout/progressive.h`:
//
//   top[v, w]       bits 7..4 of codes 8w..8w+7, code 8w + e in nibble e
//   bit3[v, g]      bit 3 of the codes of group g, code 32g + 8q + e in bit 4e + q
//   rest[v, g, j]   bit 2 - j, placed as in bit3
//   scales[v, g]    the f16 scale of group g
//
// The exact level and the full pass project a vocabulary row with one routine
// (`exact`, explicit roundings), lane l summing groups l, l + 32, ... in
// order and the warp reducing in one fixed tree, so a certified selection's
// exact logits equal the full pass's bit for bit. View comparisons keep a
// relative margin of PROGRESSIVE_MARGIN, so F32 rounding only keeps extra rows.
//
// The top level and the full pass are the `dense` projection's `planes` form
// (`../projection/planes.cuh`) over a view here (`Top`, `Exact`), with an
// epilogue (`Bounds`, `Logits`) and a formation of their rows (`Measured`,
// `Rows`); the later levels gather the survivors' remaining planes.
#include "../projection/planes.cuh"
#include "../core/arrive.cuh"
#include "../core/gumbel.cuh"

#define PROGRESSIVE_LOW_PLANES unsigned(SEISMIC_DIM_P)
#define PROGRESSIVE_HALF_BITS (PROGRESSIVE_LOW_PLANES + 1u)
#define PROGRESSIVE_OFFSET (1u << (2u * PROGRESSIVE_HALF_BITS - 1u))
#define PROGRESSIVE_COARSE_SCALE (1u << PROGRESSIVE_HALF_BITS)
#define PROGRESSIVE_COARSE_BIAS (0.5f * float(PROGRESSIVE_COARSE_SCALE - 1u) - float(PROGRESSIVE_OFFSET))

#define PROGRESSIVE_ROWS PROJECTION_PLANES_ROWS
#define PROGRESSIVE_MARGIN 3.814697265625e-06f
// The largest Gumbel noise the sampler draws: -log(-log u) at the largest
// uniform u = 1 - 2^-24, about 16.64.
#define PROGRESSIVE_NOISE 16.65f
// Shared-memory words (uint4) a later level stages its features in, at most:
// four rows of 2,048 A values. Its launch declares the rows' own bytes,
// min(O * D * 2, 16 KiB), so a level of fewer rows keeps more blocks resident.
#define PROGRESSIVE_STAGE_WORDS ((unsigned(SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP) / 2u) / 16u)

namespace progressive {

using projection::Act;
using projection::u32;
using projection::u64;
using projection::u8;
typedef element::Out<element::F32> F32Out;
using projection::planes::warp_sum;
using projection::planes::X;

static_assert(PROGRESSIVE_ROWS == PROJECTION_PLANES_ROWS, "a selection's rows are one block of the planes form");
static_assert(Act::bytes == 2, "the progressive readout requires a bf16 or f16 activation element");

// Order-preserving key of an F32 (zero is below every key), and back.
__device__ __forceinline__ u32 key(float value) {
    const u32 bits = __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
__device__ __forceinline__ float value_of(u32 k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float infinity() { return __int_as_float(0x7f800000); }

// Every reader here is written for the planes' bit order (`readout.seismic`):
// a plane word per group of 32 codes, its 8 lanes the quarters' nibbles.
static_assert(SEISMIC_CONST_PROGRESSIVE_GROUP == 32 && SEISMIC_CONST_PROGRESSIVE_LANES == 8,
              "a plane word is one group, its nibbles the quarters' codes");

// Quarter q of a bit plane word: the bit of code 8q + e in nibble e.
__device__ __forceinline__ u32 quarter(u32 plane, u32 q) {
    return (plane >> q) & 0x11111111u;
}

// Byte J of `word` as an F32, less `bias` - 2^23 (exact: the float 2^23 + byte, less bias).
template <int J> __device__ __forceinline__ float byte(u32 word, float bias) {
    return __int_as_float(__byte_perm(word, 0x4B000000u, 0x7440u | J)) - bias;
}

constexpr float UNSIGNED = 8388608.0f;  // 2^23
constexpr float SIGNED = 8388608.0f + float(PROGRESSIVE_OFFSET);    // 2^23 + 128

// One group's planes.
struct Group {
    uint4 high;
    u32 bit3, rest0, rest1, rest2;
    float scale;
};

// A group's 32 decoded codes in activation order (codes 2p and 2p + 1 beside
// pair p). Decoded once per vocabulary row, they serve every output row.
struct Codes {
    float value[32];
};

// The group's bit-3 signs: +1 where bit 3 is set, -1 elsewhere.
// Code 8q + e sits at bit 4e + q of `plane`.
__device__ __forceinline__ Codes sign_codes(u32 plane) {
    const u32 inv = ~plane;
    Codes codes;
#pragma unroll
    for (u32 q = 0; q < 4; ++q) {
#pragma unroll
        for (u32 e = 0; e < 8; ++e) {
            const u32 shift = 31u - (4u * e + q);
            codes.value[8 * q + e] = __uint_as_float(((inv << shift) & 0x80000000u) | 0x3f800000u);
        }
    }
    return codes;
}

// Quarter q's codes from its even and odd byte words.
template <bool SIGN> __device__ __forceinline__ void decode(u32 even, u32 odd, u32 q, Codes &codes) {
    constexpr float bias = SIGN ? SIGNED : UNSIGNED;
    codes.value[8 * q + 0] = byte<0>(even, bias);
    codes.value[8 * q + 1] = byte<0>(odd, bias);
    codes.value[8 * q + 2] = byte<1>(even, bias);
    codes.value[8 * q + 3] = byte<1>(odd, bias);
    codes.value[8 * q + 4] = byte<2>(even, bias);
    codes.value[8 * q + 5] = byte<2>(odd, bias);
    codes.value[8 * q + 6] = byte<3>(even, bias);
    codes.value[8 * q + 7] = byte<3>(odd, bias);
}

// Quarter q's 8 exact signed codes c = u - 128 into `out[8]`.
__device__ __forceinline__ void exact_quarter(const Group &group, u32 q, float (&out)[8]) {
    const u32 h = q == 0u ? group.high.x : (q == 1u ? group.high.y : (q == 2u ? group.high.z : group.high.w));
    const u32 low = (quarter(group.bit3, q) << PROGRESSIVE_LOW_PLANES) | (quarter(group.rest0, q) << (PROGRESSIVE_LOW_PLANES - 1u)) |
                    (quarter(group.rest1, q) << 1) | quarter(group.rest2, q);
    const u32 even = ((h & 0x0f0f0f0fu) << PROGRESSIVE_HALF_BITS) | (low & 0x0f0f0f0fu);
    const u32 odd = ((h & 0xf0f0f0f0u) >> (4u - PROGRESSIVE_HALF_BITS)) | ((low >> 4) & 0x0f0f0f0fu);
    out[0] = byte<0>(even, SIGNED);
    out[1] = byte<0>(odd, SIGNED);
    out[2] = byte<1>(even, SIGNED);
    out[3] = byte<1>(odd, SIGNED);
    out[4] = byte<2>(even, SIGNED);
    out[5] = byte<2>(odd, SIGNED);
    out[6] = byte<3>(even, SIGNED);
    out[7] = byte<3>(odd, SIGNED);
}

// Quarter q's 8 top nibbles H (0..15) into `out[8]`.
__device__ __forceinline__ void top_quarter(const uint4 &words, u32 q, float (&out)[8]) {
    const u32 w = q == 0u ? words.x : (q == 1u ? words.y : (q == 2u ? words.z : words.w));
    const u32 even = w & 0x0f0f0f0fu;
    const u32 odd = (w >> 4) & 0x0f0f0f0fu;
    out[0] = byte<0>(even, UNSIGNED);
    out[1] = byte<0>(odd, UNSIGNED);
    out[2] = byte<1>(even, UNSIGNED);
    out[3] = byte<1>(odd, UNSIGNED);
    out[4] = byte<2>(even, UNSIGNED);
    out[5] = byte<2>(odd, UNSIGNED);
    out[6] = byte<3>(even, UNSIGNED);
    out[7] = byte<3>(odd, UNSIGNED);
}

// The group's exact signed codes c = u - 128.
__device__ __forceinline__ Codes exact_codes(const Group &group) {
    const u32 high[4] = {group.high.x, group.high.y, group.high.z, group.high.w};
    Codes codes;
#pragma unroll
    for (u32 q = 0; q < 4; ++q) {
        const u32 low = (quarter(group.bit3, q) << PROGRESSIVE_LOW_PLANES) | (quarter(group.rest0, q) << (PROGRESSIVE_LOW_PLANES - 1u)) |
                        (quarter(group.rest1, q) << 1) | quarter(group.rest2, q);
        decode<true>(((high[q] & 0x0f0f0f0fu) << PROGRESSIVE_HALF_BITS) | (low & 0x0f0f0f0fu),
                     ((high[q] & 0xf0f0f0f0u) >> (4u - PROGRESSIVE_HALF_BITS)) | ((low >> 4) & 0x0f0f0f0fu), q, codes);
    }
    return codes;
}

// The group's top nibbles H, 0..15.
__device__ __forceinline__ Codes top_codes(const uint4 &words) {
    const u32 w[4] = {words.x, words.y, words.z, words.w};
    Codes codes;
#pragma unroll
    for (u32 q = 0; q < 4; ++q)
        decode<false>(w[q] & 0x0f0f0f0fu, (w[q] >> 4) & 0x0f0f0f0fu, q, codes);
    return codes;
}

// sum_i code_i x_i over a group, in activation order.
__device__ __forceinline__ float codes_dot(const Codes &codes, const X &x) {
    float dot = 0.0f;
#pragma unroll
    for (u32 p = 0; p < 16; ++p) {
        dot = seismic_fma_rn(codes.value[2 * p], x.pair[p].x, dot);
        dot = seismic_fma_rn(codes.value[2 * p + 1], x.pair[p].y, dot);
    }
    return dot;
}

// s * sum_i c_i x_i over a group from its exact codes: the exact level's and
// the full pass's one projection.
__device__ __forceinline__ float exact(float scale, const Codes &codes, const X &x) {
    return __fmul_rn(scale, codes_dot(codes, x));
}

// Group g of row m of `features` (A, row stride `stride` elements).
__device__ __forceinline__ X features_group(const u8 *features, u64 stride, u32 m, u32 g) {
    const uint4 *words = reinterpret_cast<const uint4 *>(features + (m * stride + 32ull * g) * Act::bytes);
    X x;
#pragma unroll
    for (u32 q = 0; q < 4; ++q) {
        const uint4 w = words[q];
        x.pair[4 * q + 0] = Act::unpack2(w.x);
        x.pair[4 * q + 1] = Act::unpack2(w.y);
        x.pair[4 * q + 2] = Act::unpack2(w.z);
        x.pair[4 * q + 3] = Act::unpack2(w.w);
    }
    return x;
}

// Group g of row m from quarter-major shared memory ([row][quarter][group]).
__device__ __forceinline__ X staged_group(const uint4 *stage, u32 groups, u32 m, u32 g) {
    X x;
#pragma unroll
    for (u32 q = 0; q < 4; ++q) {
        const uint4 w = stage[(m * 4u + q) * groups + g];
        x.pair[4 * q + 0] = Act::unpack2(w.x);
        x.pair[4 * q + 1] = Act::unpack2(w.y);
        x.pair[4 * q + 2] = Act::unpack2(w.z);
        x.pair[4 * q + 3] = Act::unpack2(w.w);
    }
    return x;
}

__device__ __forceinline__ X load_features(const u8 *features, u64 feature_stride, const uint4 *stage, u32 groups,
                                           bool staged, u32 m, u32 g) {
    return staged ? staged_group(stage, groups, m, g) : features_group(features, feature_stride, m, g);
}

// A logit capped at `softcap` (none at 0).
__device__ __forceinline__ float cap(float softcap, float logit) {
    return softcap > 0.0f ? functions::softcap(softcap, logit) : logit;
}

// The selection side of the output rows.
struct Selection {
    const u32 *draws;
    u64 draw_row, draw_word;
    const float *temperature;
    u64 temperature_stride;
    const u32 *mask;
    u64 mask_row, mask_word;
    const int *constrained;
    u64 constrained_stride;
    float softcap;

    __device__ __forceinline__ float transform(float logit) const { return cap(softcap, logit); }

    __device__ __forceinline__ bool competes(u32 m, u32 v) const {
        return constrained[m * constrained_stride] == 0 ||
               ((mask[m * mask_row + (u64)(v / 32u) * mask_word] >> (v % 32u)) & 1u) != 0u;
    }
    __device__ __forceinline__ float divisor(u32 m) const { return temperature[m * temperature_stride]; }
    // A score is its noise-free part plus noise of at most PROGRESSIVE_NOISE,
    // so a score whose noise-free part is further than that below where it
    // must reach (`reaches`, `raise`) is decided without drawing the noise.
    __device__ __forceinline__ float noise(u32 m, u32 v) const {
        return gumbel::noise(v, draws + m * draw_row, draw_word);
    }
    __device__ __forceinline__ bool reaches(u32 m, u32 v, float logit, float bar) const {
        const float plain = __fdiv_rn(transform(logit), divisor(m));
        return __fadd_rn(plain, PROGRESSIVE_NOISE) >= bar && __fadd_rn(plain, noise(m, v)) >= bar;
    }
    __device__ __forceinline__ bool survives(u32 m, u32 v, float logit, float reach, float threshold) const {
        if (!(logit > -infinity()) || !competes(m, v))
            return false;
        return reaches(m, v, __fadd_rn(logit, reach), threshold - PROGRESSIVE_MARGIN * (1.0f + fabsf(threshold)));
    }
    __device__ __forceinline__ void raise(u32 *lowest, u32 m, u32 v, float logit) const {
        const float plain = __fdiv_rn(transform(logit), divisor(m));
        const u32 best = *reinterpret_cast<volatile const u32 *>(lowest);
        if (best != 0u && !(__fadd_rn(plain, PROGRESSIVE_NOISE) >= value_of(best)))
            return;
        atomicMax(lowest, key(__fadd_rn(plain, noise(m, v))));
    }
};

// Each row's largest lower-bound score into `bounds` (sync scratch:
// SEISMIC_CONST_VERIFY_ROWS keys, then the arrival counter); the last block publishes
// max(floor, raised), or -inf where the row's length is not finite, and
// clears the keys.
__device__ __forceinline__ void publish(const u32 *lowest, u32 *bounds, u32 rows, const float *floor, u64 floor_stride,
                                        const float *lengths, u64 length_stride, const F32Out &threshold,
                                        u64 threshold_stride) {
    __shared__ u32 last;
    __syncthreads();
    if (threadIdx.x < rows)
        atomicMax(&bounds[threadIdx.x], lowest[threadIdx.x]);
    if (arrive::last(&bounds[SEISMIC_CONST_VERIFY_ROWS], gridDim.x, &last) && threadIdx.x < rows) {
        const u32 k = atomicExch(&bounds[threadIdx.x], 0u);
        const float raised = k == 0u ? -infinity() : value_of(k);
        const float floored = floor ? fmaxf(floor[threadIdx.x * floor_stride], raised) : raised;
        threshold.put(threadIdx.x * threshold_stride,
                      isfinite(lengths[threadIdx.x * length_stride]) ? floored : -infinity());
    }
}

struct Planes {
    const u32 *top;
    u64 top_stride;
    const u32 *bit3;
    u64 bit3_stride;
    const u32 *rest;
    u64 rest_row, rest_group, rest_plane;
    const unsigned short *scales;
    u64 scale_stride;

    __device__ __forceinline__ uint4 high(u32 v, u32 g) const {
        if constexpr (PROGRESSIVE_LOW_PLANES == 3u)
            return *reinterpret_cast<const uint4 *>(top + v * top_stride + 4u * g);
        const uint2 words = *reinterpret_cast<const uint2 *>(top + v * top_stride + 2u * g);
        const u32 packed[2] = {words.x, words.y};
        u32 high[4] = {};
#pragma unroll
        for (u32 k = 0; k < 32u; ++k)
            high[k / 8u] |= ((packed[k / 16u] >> (2u * (k % 16u))) & 3u) << (4u * (k % 8u));
        return make_uint4(high[0], high[1], high[2], high[3]);
    }
    __device__ __forceinline__ float scale(u32 v, u32 g) const {
        return seismic_f16_to_f32(scales[v * scale_stride + g]);
    }
    __device__ __forceinline__ u32 third(u32 v, u32 g) const { return bit3[v * bit3_stride + g]; }
    __device__ __forceinline__ Group group(u32 v, u32 g) const {
        const u32 *low = rest + v * rest_row + g * rest_group;
        return Group{high(v, g), third(v, g), low[0], PROGRESSIVE_LOW_PLANES == 3u ? low[rest_plane] : 0u, PROGRESSIVE_LOW_PLANES == 3u ? low[2 * rest_plane] : 0u, scale(v, g)};
    }
};

// The full pass's view: the exact codes, by the exact level's routine.
struct Exact {
    Planes planes;
    using Group = progressive::Group;
    __device__ __forceinline__ void stage(u32, u32, u32, u32, u32) const {}
    __device__ __forceinline__ Group load(u32 v, u32 g) const { return planes.group(v, g); }
    __device__ __forceinline__ Codes decode(const Group &group) const { return exact_codes(group); }
    __device__ __forceinline__ void decode_quarter(const Group &group, u32 q, float (&out)[8]) const {
        exact_quarter(group, q, out);
    }
    __device__ __forceinline__ float finish_dot(float acc, const Group &group, float dot, u32, u32) const {
        return __fadd_rn(acc, __fmul_rn(group.scale, dot));
    }
    __device__ __forceinline__ float add(float acc, const Group &group, const Codes &codes, const X &x, u32,
                                         u32) const {
        return __fadd_rn(acc, exact(group.scale, codes, x));
    }
};

// The top level's view: the 4-bit view `s * (16 H - 120.5)`, over the rows'
// group sums (`groups`, [rows][d / 32], `Measured`), a chunk's staged in
// `sums` (PROGRESSIVE_ROWS x 32).
struct Top {
    Planes planes;
    const float *groups;
    float *sums;
    struct Group {
        uint4 high;
        float scale;
    };
    __device__ __forceinline__ void stage(u32 first, u32 rows, u32 chunk, u32 width, u32 d) const {
        for (u32 item = threadIdx.x; item < rows * (width / 32); item += blockDim.x) {
            const u32 m = item / (width / 32), g = item % (width / 32);
            sums[m * 32 + g] = groups[(first + m) * (d / 32) + chunk / 32 + g];
        }
    }
    __device__ __forceinline__ Group load(u32 v, u32 g) const { return Group{planes.high(v, g), planes.scale(v, g)}; }
    __device__ __forceinline__ Codes decode(const Group &group) const { return top_codes(group.high); }
    __device__ __forceinline__ void decode_quarter(const Group &group, u32 q, float (&out)[8]) const {
        top_quarter(group.high, q, out);
    }
    __device__ __forceinline__ float finish_dot(float acc, const Group &group, float dot, u32 m, u32 lane) const {
        const float view = seismic_fma_rn(float(PROGRESSIVE_COARSE_SCALE), dot,
                                          __fmul_rn(PROGRESSIVE_COARSE_BIAS, sums[m * 32 + lane]));
        return seismic_fma_rn(group.scale, view, acc);
    }
    __device__ __forceinline__ float add(float acc, const Group &group, const Codes &codes, const X &x, u32 m,
                                         u32 lane) const {
        const float view = seismic_fma_rn(float(PROGRESSIVE_COARSE_SCALE), codes_dot(codes, x),
                                          __fmul_rn(PROGRESSIVE_COARSE_BIAS, sums[m * 32 + lane]));
        return seismic_fma_rn(group.scale, view, acc);
    }
};

// The full pass's epilogue: the exact logits, capped.
struct Logits {
    F32Out logits;
    u64 row, col;
    float softcap;
    __device__ __forceinline__ void begin() const {}
    __device__ __forceinline__ void store(u32 m, u32 v, float logit) const {
        logits.put(m * row + v * col, cap(softcap, logit));
    }
    __device__ __forceinline__ void end(u32) const {}
};

// The top level's epilogue: the view logits, each competing row's
// lower-bound score raising its row's key in `lowest` (PROGRESSIVE_ROWS
// shared keys), then the thresholds `publish`ed over `bounds`.
struct Bounds {
    F32Out logits;
    u64 logit_row, logit_col;
    const float *radius;
    u64 radius_stride;
    const float *lengths;
    u64 length_stride;
    Selection selection;
    F32Out threshold;
    u64 threshold_stride;
    u32 *bounds;
    u32 *lowest;
    __device__ __forceinline__ void begin() const {
        if (threadIdx.x < PROGRESSIVE_ROWS)
            lowest[threadIdx.x] = 0u;
    }
    __device__ __forceinline__ void store(u32 m, u32 v, float logit) const {
        logits.put(m * logit_row + v * logit_col, logit);
        if (!selection.competes(m, v))
            return;
        const float lower = __fsub_rn(logit, __fmul_rn(radius[v * radius_stride], lengths[m * length_stride]));
        selection.raise(&lowest[m], m, v, lower);
    }
    __device__ __forceinline__ void end(u32 rows) const {
        publish(lowest, bounds, rows, nullptr, 0, lengths, length_stride, threshold, threshold_stride);
    }
};

// The full pass's rows alone.
struct Rows {
    struct State {};
    __device__ __forceinline__ void group(State &, u32, u32, u32, float) const {}
    __device__ __forceinline__ void finish(State &, u32, float *) const {}
};

// The top level's rows with their lengths (over the rounded values) and
// their per-group sums ([rows][d / 32]), which the 4-bit view and the
// bounds read.
struct Measured {
    F32Out lengths;
    u64 length_stride;
    float *groups;
    u32 d;
    struct State {
        float squares;
    };
    __device__ __forceinline__ void group(State &state, u32 m, u32 g, u32 lane, float value) const {
        state.squares = seismic_fma_rn(value, value, state.squares);
        const float sum = warp_sum(value);
        if (lane == 0)
            groups[m * (d / 32) + g] = sum;
    }
    __device__ __forceinline__ void finish(State &state, u32 m, float *partials) const {
        __syncthreads();
        const float total = reduce::group_sum(state.squares, partials);
        if (threadIdx.x == 0)
            lengths.put(m * length_stride, sqrtf(total));
    }
};

template <bool REFINE>
__device__ __forceinline__ Codes decode_group(const Planes &planes, u32 v, u32 g, float &scale) {
    if constexpr (REFINE) {
        scale = __fmul_rn(planes.scale(v, g), float(1u << (PROGRESSIVE_LOW_PLANES - 1u)));
        return sign_codes(planes.third(v, g));
    } else {
        const Group group = planes.group(v, g);
        scale = group.scale;
        return exact_codes(group);
    }
}

template <bool REFINE>
__device__ __forceinline__ float accumulate_group(float acc, float scale, const Codes &codes, const X &x) {
    if constexpr (REFINE)
        return seismic_fma_rn(scale, codes_dot(codes, x), acc);
    else
        return __fadd_rn(acc, exact(scale, codes, x));
}

// A later level: one warp per 32 vocabulary rows. Lane l decides row l for
// every output row (the previous level's upper-bound score against `floor`,
// its threshold; −inf elsewhere); the warp then projects each survivor, lane l
// summing groups l, l + 32, ... REFINE: the 5-bit view, the 4-bit logit plus
// `s 2^(P-1) (2 b3 - 1) x`, whose lower-bound scores raise the next threshold.
// Otherwise: the exact logit.
template <bool REFINE>
__device__ __forceinline__ void gather(const u8 *features, u64 feature_stride, const Planes &planes,
                                       const float *radius_previous, const float *radius_next, u64 radius_stride,
                                       const float *coarse, u64 coarse_row, u64 coarse_col, const float *floor,
                                       u64 floor_stride, const float *lengths, u64 length_stride,
                                       const Selection &selection, F32Out out, u64 out_row, u64 out_col,
                                       const F32Out *threshold, u64 threshold_stride, u32 *bounds, u32 rows, u32 vocabulary,
                                       u32 d) {
    __shared__ u32 lowest[SEISMIC_CONST_VERIFY_ROWS];
    extern __shared__ uint4 stage[];
    const u32 lane = threadIdx.x % 32, warps = blockDim.x / 32;
    if (REFINE && threadIdx.x < SEISMIC_CONST_VERIFY_ROWS)
        lowest[threadIdx.x] = 0u;
    // The features in shared memory when they fit, quarter-major
    // ([row][quarter][group]) so a warp's reads are conflict-free; every
    // survivor of the block reads them.
    const u32 groups = d / 32u;
    const bool staged = rows * groups * 4u <= PROGRESSIVE_STAGE_WORDS;
    if (staged)
        for (u32 item = threadIdx.x; item < rows * groups * 4u; item += blockDim.x) {
            const u32 m = item / (groups * 4u), w = item % (groups * 4u);
            stage[(m * 4u + w % 4u) * groups + w / 4u] =
                *reinterpret_cast<const uint4 *>(features + (m * feature_stride + 8ull * w) * Act::bytes);
        }
    if (REFINE || staged)
        __syncthreads();
    const u32 first = (blockIdx.x * warps + threadIdx.x / 32) * 32;
    const u32 n = first + lane;
    u32 candidate = 0u;
    if (n < vocabulary) {
        const float radius = radius_previous[n * radius_stride];
        for (u32 m = 0; m < rows; ++m) {
            const float reach = __fmul_rn(radius, lengths[m * length_stride]);
            if (selection.survives(m, n, coarse[m * coarse_row + n * coarse_col], reach, floor[m * floor_stride]))
                candidate |= 1u << m;
            else
                out.put(m * out_row + n * out_col, -infinity());
        }
    }
    for (u32 pending = __ballot_sync(0xffffffffu, candidate != 0u); pending != 0u; pending &= pending - 1u) {
        const u32 i = __ffs(pending) - 1;
        const u32 v = first + i;
        const u32 which = __shfl_sync(0xffffffffu, candidate, i);
        const float next_radius = REFINE && lane == 0 ? radius_next[v * radius_stride] : 0.0f;
        if ((which & (which - 1u)) == 0u) {
            const u32 m = __ffs(which) - 1;
            float acc = 0.0f;
            for (u32 g = lane; g < groups; g += 32u) {
                float scale;
                const Codes codes = decode_group<REFINE>(planes, v, g, scale);
                acc = accumulate_group<REFINE>(acc, scale, codes,
                                               load_features(features, feature_stride, stage, groups, staged, m, g));
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                const float logit = REFINE ? __fadd_rn(coarse[m * coarse_row + v * coarse_col], acc) : acc;
                out.put(m * out_row + v * out_col, REFINE ? logit : selection.transform(logit));
                if (REFINE && selection.competes(m, v))
                    selection.raise(&lowest[m], m, v,
                                    __fsub_rn(logit, __fmul_rn(next_radius, lengths[m * length_stride])));
            }
        } else {
            float acc[SEISMIC_CONST_VERIFY_ROWS];
#pragma unroll
            for (u32 m = 0; m < SEISMIC_CONST_VERIFY_ROWS; ++m)
                acc[m] = 0.0f;
            for (u32 g = lane; g < groups; g += 32u) {
                float scale;
                const Codes codes = decode_group<REFINE>(planes, v, g, scale);
#pragma unroll
                for (u32 m = 0; m < SEISMIC_CONST_VERIFY_ROWS; ++m) {
                    if ((which >> m & 1u) == 0u)
                        continue;
                    acc[m] = accumulate_group<REFINE>(
                        acc[m], scale, codes, load_features(features, feature_stride, stage, groups, staged, m, g));
                }
            }
#pragma unroll
            for (u32 m = 0; m < SEISMIC_CONST_VERIFY_ROWS; ++m) {
                if ((which >> m & 1u) == 0u)
                    continue;
                const float total = warp_sum(acc[m]);
                if (lane == 0) {
                    const float logit = REFINE ? __fadd_rn(coarse[m * coarse_row + v * coarse_col], total) : total;
                    out.put(m * out_row + v * out_col, REFINE ? logit : selection.transform(logit));
                    if (REFINE && selection.competes(m, v))
                        selection.raise(&lowest[m], m, v,
                                        __fsub_rn(logit, __fmul_rn(next_radius, lengths[m * length_stride])));
                }
            }
        }
    }
    if constexpr (REFINE)
        publish(lowest, bounds, rows, floor, floor_stride, lengths, length_stride, *threshold, threshold_stride);
}

} // namespace progressive
