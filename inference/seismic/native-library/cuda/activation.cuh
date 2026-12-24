// Seismic native library (CUDA): the per-group activation rules of the
// operand forms whose products quantize activation rows, over the CUDA
// prelude. `#include <seismic/activation.cuh>`. A kernel owns the rows'
// layout, the lanes a group's peak is reduced over and the stores; these
// functions are each rule's arithmetic, which every backend's matches bit for
// bit (`seismic-native-cpu` `quant.rs`).
//
// Non-finite activations: a NaN or ±Inf in a group makes its scale NaN and
// its codes 0, so its products are NaN, as the dense product's would be. A
// group's peak takes the NaN-propagating maximum (`peak_with`: one FMNMX, as
// `fmaxf`), and its scale maps a +Inf peak to NaN once per group.

#pragma once

#include <seismic/element.cuh>

namespace packets {

using element::u32;

namespace detail {

// The smaller of a and b, NaN if either is.
__device__ __forceinline__ float min_nan(float a, float b) {
    float result;
    asm("min.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// v >= 0 onto UE4M3 (exponent bias 7, three mantissa bits, subnormal
// quantum 2^-9), saturating at 448; NaN stays NaN.
__device__ __forceinline__ float ue4m3(float v) {
    const u32 exponent = max((__float_as_uint(v) >> 23) & 255u, 121u);
    const u32 q_exp = exponent - 3u;
    const float quantum = __uint_as_float(q_exp << 23);
    const float inv_quantum = __uint_as_float((254u - q_exp) << 23);
    return min_nan(__fmul_rn(rintf(__fmul_rn(v, inv_quantum)), quantum), 448.0f);
}

// v onto E2M1's magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6 with v's sign,
// saturating at 6; NaN stays NaN.
__device__ __forceinline__ float e2m1(float v) {
    const float a = fabsf(v);
    const float m = a <= 0.25f   ? 0.0f
                    : a < 0.75f  ? 0.5f
                    : a <= 1.25f ? 1.0f
                    : a < 1.75f  ? 1.5f
                    : a <= 2.5f  ? 2.0f
                    : a < 3.5f   ? 3.0f
                    : a <= 5.0f  ? 4.0f
                    : a > 5.0f   ? 6.0f
                                 : a;
    return v < 0.0f ? -m : m;
}

} // namespace detail

// The larger of `peak` and |x|, NaN if either is: a group's peak, taken over
// its values in any order.
__device__ __forceinline__ float peak_with(float peak, float x) {
    float result;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(peak), "f"(fabsf(x)));
    return result;
}

// ---------------------------------------------------------------------------
// int8 activations (the INT8 form): a row is quantized per 32-value group,
// x ~= d * q.

// The scale of a group whose largest magnitude is `maximum` (`peak_with`'s):
// `maximum / 127` rounded to nearest on the grid of F32 values of 22
// significand bits, or where that is subnormal, rounded up onto the grid, so
// `maximum / d <= 127` and `d` is zero only for an all-zero group; NaN where
// `maximum` is NaN or +Inf. The CPU's rule on that grid (`quant.rs`,
// `Significand22Grid`), on which `3 d` is exact: the int8 folds take a
// product's bias, 3 * 2^22, off under the scale.
__device__ __forceinline__ float int8_scale_of(float maximum) {
    if (!(maximum < __int_as_float(0x7f800000)))
        return __int_as_float(0x7fffffff);
    const float least_normal = __uint_as_float(0x00800000u);
    const u32 quotient = __float_as_uint(__fdiv_rn(maximum, 127.0f));
    const u32 nearest = (quotient + 1u + ((quotient >> 2) & 1u)) & ~3u;
    const float d = __uint_as_float(nearest);
    // F64 holds `d * 127` exactly.
    if (d < least_normal && (double)d * 127.0 < (double)maximum)
        return __uint_as_float(nearest + 4u);
    return d;
}

// The code of `x` under the scale `d` (`int8_scale_of`): the exact quotient
// rounded once, half away from zero; a NaN scale, and a zero one, code 0. Where
// `d` is normal the F32 quotient is within half an ulp of the exact one, so
// only a quotient that lands on a half decides by the sign of its remainder;
// where `d` is subnormal the F64 quotient of two F32 values rounds like the
// exact one.
__device__ __forceinline__ int int8_code_of(float x, float d) {
    if (d == 0.0f)
        return 0;
    const float magnitude = fabsf(x);
    float rounded;
    if (d < __uint_as_float(0x00800000u)) {
        const double quotient = (double)magnitude / (double)d;
        if (!(quotient == quotient))
            return 0;
        rounded = (float)round(quotient);
    } else {
        const float quotient = __fdiv_rn(magnitude, d);
        if (!(quotient == quotient))
            return 0;
        rounded = roundf(quotient);
        // A tie in F32 is below the exact quotient where the remainder is negative.
        if (quotient - truncf(quotient) == 0.5f && fmaf(-quotient, d, magnitude) < 0.0f)
            rounded = truncf(quotient);
    }
    return x < 0.0f ? -(int)rounded : (int)rounded;
}

// ---------------------------------------------------------------------------
// NVFP4 operand rows (docs/precision.md, "NVFP4 operands"; the portable
// `nvfp4_row`): a product over NVFP4 weights takes each row x as
// q * g * s, which a 16-bit activation holds exactly. g, the row's global
// scale, is the least power of two at or above amax(|x|) / (6 * 448); s, a
// 16-value block's scale, is amax(|block|) / (6 * g) rounded to nearest even
// onto UE4M3; q is x / (g * s) rounded to nearest even onto E2M1, saturating
// at 6 (zero where s is). Every operation rounds once, to nearest even. The
// row is g's group: a NaN or ±Inf in the row makes g NaN, so every block's s
// is NaN (UE4M3's NaN, 0x7F) and every code 0.
namespace nvfp4 {

// The global scale of a row whose peak is `amax` (`peak_with`'s): least power
// of two at or above amax / (6 * 448 = 2688) for recipe 1, or amax / (6 * 256 =
// 1536) for FOUR_OVER_SIX_MAE (recipe 2, keeping peak-block amax / (4 * g) <=
// 384 <= 448 so UE4M3 never saturates); NaN where amax is NaN or +Inf.
template <bool FOUR_OVER_SIX_MAE = false>
__device__ __forceinline__ float global_scale(float amax) {
    if (!(amax < __int_as_float(0x7f800000)))
        return __int_as_float(0x7fffffff);
    constexpr float MAX_RANGE = FOUR_OVER_SIX_MAE ? 1536.0f : 2688.0f;
    const u32 bits = __float_as_uint(__fdiv_rn(amax, MAX_RANGE));
    const u32 exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0u ? 1u : 0u);
    return __uint_as_float(min(max(exponent, 1u), 254u) << 23);
}

// The UE4M3 scale s of a block whose largest magnitude is `maximum`, under
// the row's global scale g; NaN under a NaN g (the block's own peak need not
// carry NaN).
__device__ __forceinline__ float block_scale(float maximum, float g) {
    return detail::ue4m3(__fdiv_rn(maximum, __fmul_rn(6.0f, g)));
}

// The UE4M3 scale s_4 = ue4m3(maximum / (4 * g)) for four-over-six MAE
// selection; NaN under a NaN g. Since g is a power of two, 4 * g is a power of
// two and dividing by it is an exact multiply for normal g <= 2^124.
__device__ __forceinline__ float block_scale_4(float maximum, float g) {
    const u32 g_exp = (__float_as_uint(g) >> 23) & 255u;
    const float q = (g_exp >= 1u && g_exp <= 251u) ? __fmul_rn(maximum, __uint_as_float((252u - g_exp) << 23))
                                                   : __fdiv_rn(maximum, __fmul_rn(4.0f, g));
    return detail::ue4m3(q);
}

// The E2M1 code value q of x under the block's operand scale d = g * s:
// zero where d is not positive (a zero block, or a NaN row).
__device__ __forceinline__ float code_value(float x, float d) {
    return d > 0.0f ? detail::e2m1(__fdiv_rn(x, d)) : 0.0f;
}

// Precomputed exact E2M1 decision thresholds T * d for a block scale d = g * s
// (where g is a power of two and s is UE4M3, so T * d has at most 7
// significant bits and is exact in F32 for normal d in (1e-35, 1e35)). For any
// BF16 or F16 input x, comparing |x| against T * d is bit-for-bit identical to
// comparing |x| / d against T, eliminating 16-32 per-block F32 divisions.
struct Thresholds {
    float d;
    float t0, t1, t2, t3, t4, t5, t6;
    bool fast;

    __device__ static __forceinline__ Thresholds of(float d) {
        Thresholds t;
        t.d = d;
        t.fast = (d > 1e-35f && d < 1e35f);
        t.t0 = __fmul_rn(0.25f, d);
        t.t1 = __fmul_rn(0.75f, d);
        t.t2 = __fmul_rn(1.25f, d);
        t.t3 = __fmul_rn(1.75f, d);
        t.t4 = __fmul_rn(2.5f, d);
        t.t5 = __fmul_rn(3.5f, d);
        t.t6 = __fmul_rn(5.0f, d);
        return t;
    }

    __device__ __forceinline__ float code_value(float x) const {
        if (!fast)
            return nvfp4::code_value(x, d);
        const float a = fabsf(x);
        const float lo = (a < t1) ? (a <= t0 ? 0.0f : 0.5f) : (a <= t2 ? 1.0f : 1.5f);
        const float hi = (a < t5) ? (a <= t4 ? 2.0f : 3.0f) : (a <= t6 ? 4.0f : (a > t6 ? 6.0f : a));
        const float m = (a < t3) ? lo : hi;
        return x < 0.0f ? -m : m;
    }

    __device__ __forceinline__ u32 code_and_value(float x, float &q) const {
        if (!fast) {
            q = nvfp4::code_value(x, d);
            const float a = fabsf(q);
            const u32 idx = a < 2.0f ? (u32)__fmul_rn(a, 2.0f) : a < 4.0f ? 2u + (u32)a : a < 6.0f ? 6u : 7u;
            return idx | (q < 0.0f ? 8u : 0u);
        }
        const float a = fabsf(x);
        const bool is_lo = a < t3;
        u32 idx;
        float m;
        if (is_lo) {
            if (a < t1) {
                const bool z = a <= t0;
                idx = z ? 0u : 1u;
                m = z ? 0.0f : 0.5f;
            } else {
                const bool o = a <= t2;
                idx = o ? 2u : 3u;
                m = o ? 1.0f : 1.5f;
            }
        } else {
            if (a < t5) {
                const bool w = a <= t4;
                idx = w ? 4u : 5u;
                m = w ? 2.0f : 3.0f;
            } else {
                const bool f = a <= t6;
                idx = f ? 6u : 7u;
                m = f ? 4.0f : (a > t6 ? 6.0f : a);
            }
        }
        q = x < 0.0f ? -m : m;
        return idx | ((x < 0.0f && idx != 0u) ? 8u : 0u);
    }
};

// The field of s, a UE4M3 value (`block_scale`'s): exponent bias 7 above the
// subnormal quantum 2^-9; a normal s's F32 exponent and three mantissa bits
// rebiased, and NaN's 0x7F (whose F32 exponent field exceeds every finite
// s's).
__device__ __forceinline__ u32 ue4m3_field(float s) {
    return s < 0.015625f ? (u32)__fmul_rn(s, 512.0f) : min((__float_as_uint(s) >> 20) - (120u << 3), 0x7fu);
}

// The code of q, an E2M1 value (`code_value`'s): the magnitude's index among
// 0, 0.5, 1, 1.5, 2, 3, 4, 6 with q's sign at bit 3 (zero positive).
__device__ __forceinline__ u32 e2m1_code(float q) {
    const float a = fabsf(q);
    const u32 index = a < 2.0f ? (u32)__fmul_rn(a, 2.0f) : a < 4.0f ? 2u + (u32)a : a < 6.0f ? 6u : 7u;
    return index | (q < 0.0f ? 8u : 0u);
}

} // namespace nvfp4

// ---------------------------------------------------------------------------
// OCP MXFP8 operand rows (recipe 3; portable `mxfp8_row`): per 32-value block,
// UE8M0 power-of-two scale s = 2^ceil(log2(amax(|block|) / 448)) clamped to
// normal F32 binades (0 for an all-zero block, NaN for any non-finite value in
// the block), and each element rounded to nearest even onto signed E4M3FN
// (saturating at +-448) times s.
namespace mxfp8 {

__device__ __forceinline__ float block_scale(float amax) {
    const u32 amax_bits = __float_as_uint(amax) & 0x7fffffffu;
    if (amax_bits == 0u)
        return 0.0f;
    if (amax_bits >= 0x7f800000u)
        return __uint_as_float(0x7fc00000u);
    const u32 bits = __float_as_uint(__fdiv_rn(amax, 448.0f));
    const u32 exponent = (bits >> 23) + ((bits & 0x7fffffu) != 0u ? 1u : 0u);
    return __uint_as_float(min(max(exponent, 1u), 254u) << 23);
}

__device__ __forceinline__ float quantize(float x, float s) {
    if (s == 0.0f)
        return 0.0f;
    const u32 s_exp = (__float_as_uint(s) >> 23) & 255u;
    const float v = (s_exp >= 1u && s_exp <= 253u) ? __fmul_rn(x, __uint_as_float((254u - s_exp) << 23))
                                                   : __fdiv_rn(x, s);
    if (v != v)
        return v;
    const float a = fabsf(v);
    const float m = a >= 448.0f ? 448.0f : detail::ue4m3(a);
    return __fmul_rn(v < 0.0f ? -m : m, s);
}

// UE8M0 scale byte for `block_scale`'s `s`: 0x7F (1.0) for an all-zero block
// (whose codes are all 0x00), 0xFF (NaN) for a non-finite block, and the exact
// F32 exponent field (bias 127, matching UE8M0) for every positive power of two.
__device__ __forceinline__ u32 scale_field(float s) {
    if (s == 0.0f)
        return 0x7Fu;
    if (s != s)
        return 0xFFu;
    return (__float_as_uint(s) >> 23) & 0xFFu;
}

// Convert two scaled values (v0, v1) to a packed little-endian pair of E4M3FN
// bytes (byte 0 = e4m3(v0), byte 1 = e4m3(v1)), round-to-nearest-even,
// saturating finite values at +-448 and preserving NaN as 0x7F.
__device__ __forceinline__ u32 e4m3_pair(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
    return (u32)packed;
#else
    auto one = [](float v) -> u32 {
        if (v != v)
            return 0x7Fu;
        const float a = fabsf(v);
        const float m = a >= 448.0f ? 448.0f : detail::ue4m3(a);
        return nvfp4::ue4m3_field(m) | (v < 0.0f ? 0x80u : 0x00u);
    };
    return one(v0) | (one(v1) << 8);
#endif
}

} // namespace mxfp8

} // namespace packets
