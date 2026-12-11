// Progressive head readout (`readout.seismic`): the bit planes of a Q8_0 head
// in significance order, the levels of a certified selection over them, and
// the full exact pass. Selection rows: at most SEISMIC_CONST_VERIFY_ROWS.
//
//   top[v, w]       bits 7..4 of codes 8w..8w+7, code 8w + e in nibble e
//   bit3[v, g]      bit 3 of the codes of group g, code 32g + 8q + e in bit 4e + q
//   rest[v, g, j]   bit 2 - j, placed as in bit3
//   scales[v, g]    the f16 scale of group g (codes 32g..32g+31)
//
// The placement makes every quarter (8 codes, one uint4 of activations) a
// shift and mask away: `(plane >> q) & 0x11111111` holds the bit of code
// 8q + e in nibble e, as `top` holds its high bits.
//
// The top level and the full pass are the `dense` projection's GEMV, batched
// GEMV and GEMM over the views' packets, the exact view's GEMV by the exact
// level's own recipe (`gemv_recipe`), so the full pass and a certified
// selection project a row alike bit for bit; the later levels gather the
// survivors' remaining planes. The views are bounded (`radius`) rather than
// exact; their comparisons keep a relative margin of PROGRESSIVE_MARGIN, so
// F32 rounding only ever keeps extra rows.
#include "../projection/projection.h"
#include "../core/arrive.h"
#include "../core/gumbel.h"
#include "../core/order.h"

#define PROGRESSIVE_LOW_PLANES uint(SEISMIC_DIM_P)
#define PROGRESSIVE_HALF_BITS (PROGRESSIVE_LOW_PLANES + 1u)
#define PROGRESSIVE_OFFSET (1u << (2u * PROGRESSIVE_HALF_BITS - 1u))
#define PROGRESSIVE_COARSE_SCALE (1u << PROGRESSIVE_HALF_BITS)
#define PROGRESSIVE_COARSE_BIAS (0.5f * float(PROGRESSIVE_COARSE_SCALE - 1u) - float(PROGRESSIVE_OFFSET))
// Every reader here is written for the planes' bit order (`readout.seismic`):
// a plane word per group of 32 codes, its 8 lanes the quarters' nibbles.
static_assert(SEISMIC_CONST_PROGRESSIVE_GROUP == 32 && SEISMIC_CONST_PROGRESSIVE_LANES == 8,
    "a plane word is one group, its nibbles the quarters' codes");

inline uint4 progressive_high(device const uint *row, uint group) {
    if constexpr (PROGRESSIVE_LOW_PLANES == 3u)
        return *reinterpret_cast<device const uint4 *>(row + 4u * group);
    const uint2 words = *reinterpret_cast<device const uint2 *>(row + 2u * group);
    uint4 high = uint4(0u);
    for (uint k = 0; k < 32u; ++k)
        high[k / 8u] |= ((words[k / 16u] >> (2u * (k % 16u))) & 3u) << (4u * (k % 8u));
    return high;
}

#define PROGRESSIVE_MARGIN 0x1p-18f
// The largest Gumbel noise the sampler draws: -log(-log u) at the largest
// uniform u = 1 - 2^-24, about 16.64.
#define PROGRESSIVE_NOISE 16.65f
// Threadgroup words (uint4) a later level stages its features in, at most:
// four rows of 2,048 A values. Its launch declares the rows' own bytes,
// min(O × D × 2, 16 KiB), so a level of fewer rows keeps more threadgroups
// resident.
#define PROGRESSIVE_STAGE_WORDS ((uint(SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP) / 2u) / 16u)

// The two views of a progressive head as projection-library packets, so the
// library's GEMV, batched GEMV and GEMM project its planes. A packet is one
// group of 32 codes, consumed in four steps (quarters) of 8.
namespace readout {

// The 4-bit view: the top plane's nibbles H, in q4k's low-nibble order, at
// scale 16 s and bias -120.5 s (the code's missing bits at their midpoint).
// Both are exact in F32 (an f16 scale times a small integer).
struct ProgressiveTop {
    static constant constexpr uint groups = 1;
    struct packet {
        uint4 low;
        float scale;
        float bias;
    };
    // Step `step`'s eight values, fma(scale, H, bias), and two of them.
    static void values(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        uint e, o;
        packets::split_nibbles(k.low[step], e, o);
        even = metal::fma(float4(k.scale), packets::unsigned_bytes(e), float4(k.bias));
        odd = metal::fma(float4(k.scale), packets::unsigned_bytes(o), float4(k.bias));
    }
    static float2 pair_values(thread const packet &k, uint step, uint j) {
        uint b = (k.low[step] >> (8u * j)) & 0xffu;
        return metal::fma(float2(k.scale), packets::code_pair((b & 15u) | ((b >> 4) << 16), 1024.0h), float2(k.bias));
    }
    // The factored form the library's GEMV sums (`projection::gemv_factored`):
    // step `step`'s eight values over `factor`, H + bias / scale, each exact in
    // half (a multiple of 1/32 below 8 in magnitude). Two nibbles move to bit 5
    // of each half of a word, under the exponent of 32 (an ulp of 1/32), and
    // one half subtraction takes 32 - bias / scale off. The GEMV then scales
    // a step's sum once instead of each weight: at half a byte a weight, the
    // per-weight scale and bias bound the one-row GEMV on instruction issue
    // below the head's bandwidth.
    static void codes(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        constexpr half lift = half(32.0f - PROGRESSIVE_COARSE_BIAS / float(PROGRESSIVE_COARSE_SCALE));
        const uint w = k.low[step];
        const half2 c04 = as_type<half2>(((w << 5) & 0x01e001e0u) | 0x50005000u) - lift;
        const half2 c26 = as_type<half2>(((w >> 3) & 0x01e001e0u) | 0x50005000u) - lift;
        const half2 c15 = as_type<half2>(((w << 1) & 0x01e001e0u) | 0x50005000u) - lift;
        const half2 c37 = as_type<half2>(((w >> 7) & 0x01e001e0u) | 0x50005000u) - lift;
        even = float4(c04.x, c26.x, c04.y, c26.y);
        odd = float4(c15.x, c37.x, c15.y, c37.y);
    }
    static constexpr bool factored() { return true; }
    static float factor(thread const packet &k, uint) { return k.scale; }
};

// The exact view: the offset-binary codes u of every plane, as c = u - 128,
// at scale s.
struct ProgressiveExact {
    static constant constexpr uint groups = 1;
    struct packet {
        uint4 high;
        uint4 low;  // bit 3, then bits 2, 1, 0
        float scale;
    };
    // Step q's code bytes u: codes 8q, 8q + 2, ... in `even`, the others in
    // `odd`.
    static void bytes(thread const packet &k, uint step, thread uint &even, thread uint &odd) {
        const uint low = (((k.low.x >> step) & 0x11111111u) << PROGRESSIVE_LOW_PLANES) | (((k.low.y >> step) & 0x11111111u) << (PROGRESSIVE_LOW_PLANES - 1u))
            | (((k.low.z >> step) & 0x11111111u) << 1) | ((k.low.w >> step) & 0x11111111u);
        const uint high = k.high[step];
        even = ((high & 0x0f0f0f0fu) << PROGRESSIVE_HALF_BITS) | (low & 0x0f0f0f0fu);
        odd = ((high & 0xf0f0f0f0u) >> (4u - PROGRESSIVE_HALF_BITS)) | ((low >> 4) & 0x0f0f0f0fu);
    }
    // Step `step`'s eight values, s c, and two of them.
    static void values(thread const packet &k, uint step, thread float4 &even, thread float4 &odd) {
        uint e, o;
        bytes(k, step, e, o);
        even = k.scale * packets::byte_floats(e, half(1024u + PROGRESSIVE_OFFSET));
        odd = k.scale * packets::byte_floats(o, half(1024u + PROGRESSIVE_OFFSET));
    }
    static float2 pair_values(thread const packet &k, uint step, uint j) {
        uint e, o;
        bytes(k, step, e, o);
        return k.scale
            * packets::code_pair(((e >> (8u * j)) & 0xffu) | (((o >> (8u * j)) & 0xffu) << 16), half(1024u + PROGRESSIVE_OFFSET));
    }
};

} // namespace readout

namespace projection {

// A progressive head's planes as the library's weights of each view.
template <>
struct Weights<readout::ProgressiveTop> {
    device const uint *top;
    ulong top_stride;
    device const half *scales;
    ulong scale_stride;
    struct located {
        device const uint *top_row;
        device const half *scale_row;
    };
    located locate(uint n) const {
        return {top + ulong(n) * top_stride, scales + ulong(n) * scale_stride};
    }
    readout::ProgressiveTop::packet packet(thread const located &at, uint p) const {
        const float s = float(at.scale_row[p]);
        return {progressive_high(at.top_row, p), float(PROGRESSIVE_COARSE_SCALE) * s,
            PROGRESSIVE_COARSE_BIAS * s};
    }
    readout::ProgressiveTop::packet packet(uint n, uint p) const {
        return packet(locate(n), p);
    }
    // The planes keep no coefficient run (every packet has its own scale)
    // and no row tiles.
    packets::Block<readout::ProgressiveTop>::state run(uint, uint) const { return {}; }
    packets::Block<readout::ProgressiveTop>::state run(thread const located &, uint) const { return {}; }
    readout::ProgressiveTop::packet packet(uint n, uint p,
        thread packets::Block<readout::ProgressiveTop>::state &) const {
        return packet(n, p);
    }
    readout::ProgressiveTop::packet packet(thread const located &at, uint p,
        thread packets::Block<readout::ProgressiveTop>::state &) const {
        return packet(at, p);
    }
    uint tile() const { return 1u; }
    typedef uint located_row;
    located_row locate_row(uint n) const { return n; }
    located at_row(located_row ref) const { return locate(ref); }
    template <uint R>
    bool together(uint) const { return false; }
    static located after(located at, uint) { return at; }
};

// The exact view's step assembles all eight of its codes from five planes at
// once, so its batched GEMV decodes by quarter (`gemv_batch_quarters`): a
// pair alone costs the whole step.
template <>
struct gemv_batch_quarters<readout::ProgressiveExact> {
    static constant constexpr bool value = true;
};

template <>
struct Weights<readout::ProgressiveExact> {
    device const uint *top;
    ulong top_stride;
    device const uint *bit3;
    ulong bit3_stride;
    device const uint *rest;
    ulong rest_row, rest_group, rest_plane;
    device const half *scales;
    ulong scale_stride;
    readout::ProgressiveExact::packet packet(uint n, uint p) const {
        device const uint *low = rest + ulong(n) * rest_row + ulong(p) * rest_group;
        return {progressive_high(top + ulong(n) * top_stride, p),
            uint4(bit3[ulong(n) * bit3_stride + p], low[0], PROGRESSIVE_LOW_PLANES == 3u ? low[rest_plane] : 0u, PROGRESSIVE_LOW_PLANES == 3u ? low[2u * rest_plane] : 0u),
            float(scales[ulong(n) * scale_stride + p])};
    }
    // The planes keep no coefficient run: every packet has its own scale.
    packets::Block<readout::ProgressiveExact>::state run(uint, uint) const { return {}; }
    readout::ProgressiveExact::packet packet(uint n, uint p,
        thread packets::Block<readout::ProgressiveExact>::state &) const {
        return packet(n, p);
    }
    uint tile() const { return 1u; }
    typedef uint located;
    located locate(uint n) const { return n; }
    typedef uint located_row;
    located_row locate_row(uint n) const { return n; }
    located at_row(located_row ref) const { return ref; }
    template <uint R>
    bool together(uint) const { return false; }
    static located after(located at, uint r) { return at + r; }
};

} // namespace projection

namespace progressive {

typedef activation::Act activation;
static_assert(activation::bytes == 2, "the progressive readout requires a bf16 or f16 activation element");

// Order-preserving key of an F32 (larger float, larger key; every key of a
// non-NaN float is nonzero, so zero is below every key); back through
// `order::value`. Unlike `order::key` it keeps -0.0 and 0.0 apart.
inline uint key(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// The bits of quarter q of a plane word (code 8q + e at bit 4e + q) as +1
// where set and -1 elsewhere: the even codes (8q, 8q + 2, ...) and the odd.
// Two codes 16 bits apart move to the sign bits of a half2 of -1s, a set bit
// clearing its sign: three integer operations a pair and no conversion.
inline void signs(uint plane, uint q, thread float4 &even, thread float4 &odd) {
    const half2 s04 = as_type<half2>(((plane << (15u - q)) & 0x80008000u) ^ 0xbc00bc00u);
    const half2 s26 = as_type<half2>(((plane << (7u - q)) & 0x80008000u) ^ 0xbc00bc00u);
    const half2 s15 = as_type<half2>(((plane << (11u - q)) & 0x80008000u) ^ 0xbc00bc00u);
    const half2 s37 = as_type<half2>(((plane << (3u - q)) & 0x80008000u) ^ 0xbc00bc00u);
    even = float4(s04.x, s26.x, s04.y, s26.y);
    odd = float4(s15.x, s37.x, s15.y, s37.y);
}

// A group's 32 decoded codes, by quarter: the even (8q, 8q + 2, ...) and odd
// codes. Decoded once per vocabulary row, they serve every output row.
struct Codes {
    float4 even[4], odd[4];
};

// The group's bit-3 signs: +1 where bit 3 is set, -1 elsewhere.
inline Codes sign_codes(uint plane) {
    Codes codes;
    for (uint q = 0; q < 4u; ++q)
        signs(plane, q, codes.even[q], codes.odd[q]);
    return codes;
}

// The group's exact signed codes c = u - 128: the exact view's code bytes
// (`readout::ProgressiveExact`) as exact floats, by half subtraction rather
// than integer conversion.
inline Codes exact_codes(thread const readout::ProgressiveExact::packet &group) {
    Codes codes;
    for (uint q = 0; q < 4u; ++q) {
        uint even, odd;
        readout::ProgressiveExact::bytes(group, q, even, odd);
        codes.even[q] = packets::byte_floats(even, half(1024u + PROGRESSIVE_OFFSET));
        codes.odd[q] = packets::byte_floats(odd, half(1024u + PROGRESSIVE_OFFSET));
    }
    return codes;
}

// sum_i code_i x_i over a group, quarter by quarter.
inline float codes_dot(thread const Codes &codes, thread const float4 (&xe)[4], thread const float4 (&xo)[4]) {
    float dot = 0.0f;
    for (uint q = 0; q < 4u; ++q)
        dot += metal::dot(codes.even[q], xe[q]) + metal::dot(codes.odd[q], xo[q]);
    return dot;
}

// s * sum_i c_i x_i over a group from its exact codes: the exact level's and
// the full pass's one projection.
inline float exact(float scale, thread const Codes &codes, thread const float4 (&xe)[4],
    thread const float4 (&xo)[4]) {
    return scale * codes_dot(codes, xe, xo);
}

// The selection side of the output rows: sampler draws, score divisors and
// competition masks.
struct Selection {
    device const uint *draws;
    ulong draw_row, draw_word;
    device const float *temperature;
    ulong temperature_stride;
    device const uint *mask;
    ulong mask_row, mask_word;
    device const int *constrained;
    ulong constrained_stride;
    float softcap;

    float transform(float logit) const {
        return softcap > 0.0f ? functions::softcap(softcap, logit) : logit;
    }

    bool competes(uint m, uint v) const {
        return constrained[m * constrained_stride] == 0
            || ((mask[m * mask_row + ulong(v / 32u) * mask_word] >> (v % 32u)) & 1u) != 0u;
    }
    float divisor(uint m) const {
        return temperature[ulong(m) * temperature_stride];
    }
    bool is_noisy(uint m) const {
        return draws[ulong(m) * draw_row] == 1u;
    }
    // A score is its noise-free part plus noise of at most PROGRESSIVE_NOISE,
    // so a score whose noise-free part is further than that below where it
    // must reach (`reaches`, `raise`) is decided without drawing the noise.
    float noise(uint m, uint v) const {
        return gumbel::noise(v, draws + ulong(m) * draw_row, draw_word);
    }
    // Whether the score of `logit` in row m reaches `bar`.
    bool reaches(uint m, uint v, float logit, float bar) const {
        const float plain = transform(logit) / divisor(m);
        if (!is_noisy(m))
            return plain >= bar;
        return plain + PROGRESSIVE_NOISE >= bar && plain + noise(m, v) >= bar;
    }
    // Whether a competing row whose view logit is within `reach` of its
    // exact logit can reach `threshold`.
    bool survives(uint m, uint v, float logit, float reach, float threshold) const {
        if (!(logit > -INFINITY) || !competes(m, v))
            return false;
        return reaches(m, v, logit + reach, threshold - PROGRESSIVE_MARGIN * (1.0f + metal::abs(threshold)));
    }
    // Raises row m's key `lowest` to the score of a competing row's lower
    // bound `logit`, unless that score cannot reach the key already there.
    void raise(threadgroup atomic_uint *lowest, uint m, uint v, float logit) const {
        const float plain = transform(logit) / divisor(m);
        const uint best = atomic_load_explicit(lowest, memory_order_relaxed);
        if (!is_noisy(m)) {
            const uint k = key(plain);
            if (k > best)
                atomic_fetch_max_explicit(lowest, k, memory_order_relaxed);
            return;
        }
        if (best != 0u && plain + PROGRESSIVE_NOISE < order::value(best))
            return;
        const uint k = key(plain + noise(m, v));
        if (k > best)
            atomic_fetch_max_explicit(lowest, k, memory_order_relaxed);
    }
};

// Each row's largest lower-bound score, raised by every threadgroup; the
// last to arrive publishes max(floor, raised), or -inf where the row's length
// is not finite (no bound holds), and clears the keys. `bounds`: sync scratch,
// SEISMIC_CONST_VERIFY_ROWS keys then the arrival counter.
inline void publish(threadgroup atomic_uint *lowest, device atomic_uint *bounds, threadgroup uint *last, uint tiles,
    uint rows, uint tid, device const float *floor, ulong floor_stride, device const float *lengths,
    ulong length_stride, element::Out<element::F32> threshold, ulong threshold_stride) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rows)
        atomic_fetch_max_explicit(&bounds[tid], atomic_load_explicit(&lowest[tid], memory_order_relaxed),
            memory_order_relaxed);
    if (arrive::last(&bounds[SEISMIC_CONST_VERIFY_ROWS], tiles, last, tid) && tid < rows) {
        const uint k = atomic_load_explicit(&bounds[tid], memory_order_relaxed);
        const float raised = k == 0u ? -INFINITY : order::value(k);
        const float floored = floor ? metal::max(floor[tid * floor_stride], raised) : raised;
        threshold.put(tid * threshold_stride, metal::isfinite(lengths[tid * length_stride]) ? floored : -INFINITY);
        atomic_store_explicit(&bounds[tid], 0u, memory_order_relaxed);
    }
}

// The four quarters of group g of row m of `features`.
inline void features_group(device const uchar *features, ulong stride, uint m, uint g, thread float4 (&xe)[4],
    thread float4 (&xo)[4]) {
    device const uint4 *x = reinterpret_cast<device const uint4 *>(
        reinterpret_cast<device const typename activation::storage *>(features) + ulong(m) * stride + 32u * g);
    for (uint q = 0; q < 4u; ++q)
        activation::split8(x[q], xe[q], xo[q]);
}

struct Planes {
    device const uint *top;
    ulong top_stride;
    device const uint *bit3;
    ulong bit3_stride;
    device const uint *rest;
    ulong rest_row, rest_group, rest_plane;
    device const half *scales;
    ulong scale_stride;

    uint4 high(uint v, uint g) const {
        return progressive_high(top + ulong(v) * top_stride, g);
    }
    float scale(uint v, uint g) const {
        return float(scales[ulong(v) * scale_stride + g]);
    }
    uint third(uint v, uint g) const {
        return bit3[ulong(v) * bit3_stride + g];
    }
    readout::ProgressiveExact::packet group(uint v, uint g) const {
        device const uint *low = rest + ulong(v) * rest_row + ulong(g) * rest_group;
        return {high(v, g), uint4(third(v, g), low[0], PROGRESSIVE_LOW_PLANES == 3u ? low[rest_plane] : 0u,
            PROGRESSIVE_LOW_PLANES == 3u ? low[2u * rest_plane] : 0u), scale(v, g)};
    }
};

inline void load_features(device const uchar *features, ulong feature_stride, threadgroup const uint4 *stage,
    uint groups, bool staged, uint m, uint g, thread float4 (&xe)[4], thread float4 (&xo)[4]) {
    if (staged)
        for (uint q = 0; q < 4u; ++q)
            activation::split8(stage[(m * 4u + q) * groups + g], xe[q], xo[q]);
    else
        features_group(features, feature_stride, m, g, xe, xo);
}

template <bool REFINE>
inline Codes decode_group(thread const Planes &planes, uint v, uint g, thread float &scale) {
    if (REFINE) {
        scale = planes.scale(v, g) * float(1u << (PROGRESSIVE_LOW_PLANES - 1u));
        return sign_codes(planes.third(v, g));
    } else {
        const readout::ProgressiveExact::packet group = planes.group(v, g);
        scale = group.scale;
        return exact_codes(group);
    }
}

template <bool REFINE>
inline float accumulate_group(float acc, float scale, thread const Codes &codes, thread const float4 (&xe)[4],
    thread const float4 (&xo)[4]) {
    if (REFINE)
        return metal::fma(scale, codes_dot(codes, xe, xo), acc);
    else
        return acc + exact(scale, codes, xe, xo);
}

// A later level: one simdgroup per 32 vocabulary rows. Lane l decides row l
// for every output row: it survives when the previous level's upper-bound
// score reaches `floor` (that level's threshold); −inf elsewhere. The
// simdgroup then projects each survivor, lane l summing groups l, l + 32, ...
// REFINE: the 5-bit view, the 4-bit logit plus `s 2^(P-1) (2 b3 - 1) x` (the
// code's missing bits move from their midpoint by half their span, up where
// bit 3 is set), whose lower-bound scores raise the next threshold.
// Otherwise: the exact logit.
template <bool REFINE>
inline void gather(device const uchar *features, ulong feature_stride, thread const Planes &planes,
    device const float *radius_previous, device const float *radius_next, ulong radius_stride, device const float *coarse,
    ulong coarse_row, ulong coarse_col, device const float *floor, ulong floor_stride, device const float *lengths, ulong length_stride,
    thread const Selection &selection, element::Out<element::F32> out, ulong out_row, ulong out_col,
    element::Out<element::F32> threshold, ulong threshold_stride, device atomic_uint *bounds, uint rows, uint vocabulary, uint d,
    threadgroup atomic_uint *lowest, threadgroup uint *last, threadgroup uint4 *stage, uint tile, uint tiles, uint tid,
    uint threads, uint simdgroups, uint sg, uint lane) {
    if (REFINE && tid < SEISMIC_CONST_VERIFY_ROWS)
        atomic_store_explicit(&lowest[tid], 0u, memory_order_relaxed);
    // The features in threadgroup memory when they fit, quarter-major
    // ([row][quarter][group]) so a simdgroup's reads are contiguous; every
    // survivor of the threadgroup reads them.
    const uint groups = d / 32u;
    const bool staged = rows * groups * 4u <= PROGRESSIVE_STAGE_WORDS;
    if (staged)
        for (uint item = tid; item < rows * groups * 4u; item += threads) {
            const uint m = item / (groups * 4u), w = item % (groups * 4u);
            stage[(m * 4u + w % 4u) * groups + w / 4u] = *reinterpret_cast<device const uint4 *>(
                reinterpret_cast<device const typename activation::storage *>(features) + ulong(m) * feature_stride
                + 8u * w);
        }
    if (REFINE || staged)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = (tile * simdgroups + sg) * 32u;
    const uint n = first + lane;
    // Bit m: output row m keeps vocabulary row n.
    uint candidate = 0u;
    if (n < vocabulary) {
        const float radius = radius_previous[ulong(n) * radius_stride];
        for (uint m = 0; m < rows; ++m) {
            const float reach = radius * lengths[m * length_stride];
            if (selection.survives(m, n, coarse[m * coarse_row + ulong(n) * coarse_col], reach,
                    floor[m * floor_stride]))
                candidate |= 1u << m;
            else
                out.put(m * out_row + ulong(n) * out_col, -INFINITY);
        }
    }
    for (uint pending = uint(uint64_t(simd_ballot(candidate != 0u))); pending != 0u; pending &= pending - 1u) {
        const uint i = ctz(pending);
        const uint v = first + i;
        const uint which = simd_shuffle(candidate, ushort(i));
        const float next_radius = REFINE && lane == 0u ? radius_next[ulong(v) * radius_stride] : 0.0f;
        if ((which & (which - 1u)) == 0u) {
            const uint m = ctz(which);
            float acc = 0.0f;
            for (uint g = lane; g < groups; g += 32u) {
                float4 xe[4], xo[4];
                load_features(features, feature_stride, stage, groups, staged, m, g, xe, xo);
                float scale;
                const Codes codes = decode_group<REFINE>(planes, v, g, scale);
                acc = accumulate_group<REFINE>(acc, scale, codes, xe, xo);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                const float logit = REFINE ? coarse[m * coarse_row + ulong(v) * coarse_col] + acc : acc;
                out.put(m * out_row + ulong(v) * out_col, REFINE ? logit : selection.transform(logit));
                if (REFINE && selection.competes(m, v))
                    selection.raise(&lowest[m], m, v, logit - next_radius * lengths[m * length_stride]);
            }
        } else {
            float acc[SEISMIC_CONST_VERIFY_ROWS];
            _Pragma("clang loop unroll(full)")
            for (uint m = 0; m < SEISMIC_CONST_VERIFY_ROWS; ++m)
                acc[m] = 0.0f;
            for (uint g = lane; g < groups; g += 32u) {
                float scale;
                const Codes codes = decode_group<REFINE>(planes, v, g, scale);
                _Pragma("clang loop unroll(full)")
                for (uint m = 0; m < SEISMIC_CONST_VERIFY_ROWS; ++m) {
                    if ((which >> m & 1u) == 0u)
                        continue;
                    float4 xe[4], xo[4];
                    load_features(features, feature_stride, stage, groups, staged, m, g, xe, xo);
                    acc[m] = accumulate_group<REFINE>(acc[m], scale, codes, xe, xo);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint m = 0; m < SEISMIC_CONST_VERIFY_ROWS; ++m) {
                if ((which >> m & 1u) == 0u)
                    continue;
                const float total = simd_sum(acc[m]);
                if (lane == 0u) {
                    const float logit = REFINE ? coarse[m * coarse_row + ulong(v) * coarse_col] + total : total;
                    out.put(m * out_row + ulong(v) * out_col, REFINE ? logit : selection.transform(logit));
                    if (REFINE && selection.competes(m, v))
                        selection.raise(&lowest[m], m, v, logit - next_radius * lengths[m * length_stride]);
                }
            }
        }
    }
    if (REFINE)
        publish(lowest, bounds, last, tiles, rows, tid, floor, floor_stride, lengths, length_stride, threshold,
            threshold_stride);
}

} // namespace progressive

namespace projection {

// The exact view at the GEMV's rows: the exact level's recipe.
template <>
struct gemv_recipe<readout::ProgressiveExact> {
    static constant constexpr bool value = true;
    static progressive::Codes decode(thread const readout::ProgressiveExact::packet &packet) {
        return progressive::exact_codes(packet);
    }
    static float dot(thread const readout::ProgressiveExact::packet &packet, thread const progressive::Codes &codes,
        thread const float4 (&even)[4], thread const float4 (&odd)[4]) {
        return progressive::exact(packet.scale, codes, even, odd);
    }
};

} // namespace projection
