//! Scalar functions of the portable bodies, evaluated with the platform's
//! correctly rounded or faithfully rounded `f32` library. They are scalar
//! calls, so every tier produces the same bits.

#[inline(always)]
pub fn exp(x: f32) -> f32 {
    x.exp()
}

#[inline(always)]
pub fn exp2(x: f32) -> f32 {
    x.exp2()
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x * sigmoid(x)`, as `x / (1 + exp(-x))`.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `log(1 + exp(x))`, as `max(x, 0) + log(1 + exp(-|x|))`.
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}

#[inline(always)]
pub fn rsqrt(x: f32) -> f32 {
    1.0 / x.sqrt()
}

/// `tanh`-form GELU.
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// `sin` and `cos` of `angle`.
#[inline(always)]
pub fn sin_cos(angle: f32) -> (f32, f32) {
    angle.sin_cos()
}

/// Cody-Waite reduction of `exp`: `n ln 2` split into a short `C1` (exact in
/// `n C1`) and its remainder `C2`.
pub const LN2_HIGH: f32 = 0.693_359_375;
pub const LN2_LOW: f32 = -2.121_944_4e-4;

/// `exp`'s degree-5 polynomial in the reduced argument `r`:
/// `e^r = 1 + r + r^2 p(r)` within 2 ULPs across `[-104, 89]`.
pub const EXP_POLYNOMIAL: [f32; 6] = [
    1.987_569_1e-4,
    1.398_199_9e-3,
    8.333_452e-3,
    4.166_579_6e-2,
    0.166_666_65,
    0.5,
];

/// Polynomial `e^x` within 2 ULPs, matching the AVX-512 / AVX2 / NEON vector
/// forms lane-by-lane. Clamps `x` to `[-104, 89]` (past which `e^x` is `0` or
/// `+inf` in F32) and preserves NaN.
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    let clamped = x.max(-104.0).min(89.0);
    let n = (clamped * std::f32::consts::LOG2_E + 0.5).floor();
    let r = n.mul_add(-LN2_LOW, n.mul_add(-LN2_HIGH, clamped));
    let [p0, p1, p2, p3, p4, p5] = EXP_POLYNOMIAL;
    let p = p0
        .mul_add(r, p1)
        .mul_add(r, p2)
        .mul_add(r, p3)
        .mul_add(r, p4)
        .mul_add(r, p5);
    let y = p.mul_add(r * r, r) + 1.0;
    let (n, bias) = (n as i32, 127);
    let low = f32::from_bits((((n >> 1) + bias) as u32) << 23);
    let high = f32::from_bits((((n - (n >> 1)) + bias) as u32) << 23);
    let y = y * low * high;
    if x.is_nan() { x } else { y }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn exp_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let v_one = _mm512_set1_ps(1.0);
    let clamped = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-104.0)), _mm512_set1_ps(89.0));
    let nf = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(
        _mm512_fmadd_ps(clamped, _mm512_set1_ps(std::f32::consts::LOG2_E), _mm512_set1_ps(0.5)),
    );
    let r = _mm512_fmadd_ps(nf, _mm512_set1_ps(-LN2_HIGH), clamped);
    let r = _mm512_fmadd_ps(nf, _mm512_set1_ps(-LN2_LOW), r);
    let mut p = _mm512_set1_ps(EXP_POLYNOMIAL[0]);
    for &c in &EXP_POLYNOMIAL[1..] {
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    }
    let y = _mm512_add_ps(_mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r), v_one);
    let ni = _mm512_cvttps_epi32(nf);
    let half = _mm512_srai_epi32::<1>(ni);
    let v_bias = _mm512_set1_epi32(127);
    let low = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(half, v_bias)));
    let high = _mm512_castsi512_ps(
        _mm512_slli_epi32::<23>(_mm512_add_epi32(_mm512_sub_epi32(ni, half), v_bias)),
    );
    let res = _mm512_mul_ps(_mm512_mul_ps(y, low), high);
    let ord = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
    _mm512_mask_blend_ps(ord, x, res)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let v_one = _mm256_set1_ps(1.0);
    let clamped = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-104.0)), _mm256_set1_ps(89.0));
    let nf = _mm256_floor_ps(_mm256_fmadd_ps(
        clamped,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
        _mm256_set1_ps(0.5),
    ));
    let r = _mm256_fmadd_ps(nf, _mm256_set1_ps(-LN2_HIGH), clamped);
    let r = _mm256_fmadd_ps(nf, _mm256_set1_ps(-LN2_LOW), r);
    let mut p = _mm256_set1_ps(EXP_POLYNOMIAL[0]);
    for &c in &EXP_POLYNOMIAL[1..] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let y = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), v_one);
    let ni = _mm256_cvttps_epi32(nf);
    let half = _mm256_srai_epi32::<1>(ni);
    let v_bias = _mm256_set1_epi32(127);
    let low = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(half, v_bias)));
    let high = _mm256_castsi256_ps(
        _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_sub_epi32(ni, half), v_bias)),
    );
    let res = _mm256_mul_ps(_mm256_mul_ps(y, low), high);
    _mm256_blendv_ps(x, res, _mm256_cmp_ps::<_CMP_ORD_Q>(x, x))
}

/// Branchless round-to-nearest-even F32 -> BF16 -> F32 lane-by-lane on AVX-512,
/// matching [`crate::Bf16::round`] bit-for-bit (including NaN quiet-bit & payload).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn bf16_round_avx512(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let bits = _mm512_castps_si512(v);
    let abs = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fff_ffff));
    let is_nan = _mm512_cmpgt_epi32_mask(abs, _mm512_set1_epi32(0x7f80_0000));
    let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(bits), _mm512_set1_epi32(1));
    let rounding = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
    let mask = _mm512_set1_epi32(0xffff_0000u32 as i32);
    let rounded = _mm512_and_si512(_mm512_add_epi32(bits, rounding), mask);
    let nan = _mm512_and_si512(_mm512_or_si512(bits, _mm512_set1_epi32(0x0040_0000)), mask);
    _mm512_castsi512_ps(_mm512_mask_blend_epi32(is_nan, rounded, nan))
}

/// Round-to-nearest-even F32 -> BF16 -> F32 lane-by-lane on AVX2, delegating
/// directly to [`crate::Bf16::narrow_x86`] and [`crate::Bf16::widen_x86`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bf16_round_avx2(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    let mut tmp = [0u16; 8];
    // SAFETY: AVX2 enabled; `tmp` holds 8 u16s.
    unsafe {
        <crate::Bf16 as crate::Dense>::narrow_x86(v, tmp.as_mut_ptr());
        <crate::Bf16 as crate::Dense>::widen_x86(tmp.as_ptr())
    }
}

/// Shared scalar tail for [`silu_mul_slice`] and [`silu_mul_bf16_slice`].
#[inline(always)]
fn silu_mul_tail<const ROUND_BF16: bool>(
    gate_scale: f32,
    up_scale: f32,
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
) {
    for ((d, &g), &u) in dst.iter_mut().zip(gate).zip(up) {
        let mut g = gate_scale * g;
        let mut u = up_scale * u;
        if ROUND_BF16 {
            g = <crate::Bf16 as crate::Dense>::round(g);
            u = <crate::Bf16 as crate::Dense>::round(u);
        }
        let mut silu = g / (1.0 + fast_exp(-g));
        if ROUND_BF16 {
            silu = <crate::Bf16 as crate::Dense>::round(silu);
        }
        let mut prod = silu * u;
        if ROUND_BF16 {
            prod = <crate::Bf16 as crate::Dense>::round(prod);
        }
        *d = prod;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn silu_mul_slice_avx512<const ROUND_BF16: bool>(
    gate_scale: f32,
    up_scale: f32,
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(gate.len(), dst.len());
    debug_assert_eq!(up.len(), dst.len());
    let n = dst.len();
    let v_gs = _mm512_set1_ps(gate_scale);
    let v_us = _mm512_set1_ps(up_scale);
    let v_one = _mm512_set1_ps(1.0);
    let v_zero = _mm512_setzero_ps();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: caller verified equal lengths and `i + 16 <= n`.
        unsafe {
            let mut g = _mm512_mul_ps(_mm512_loadu_ps(gate.as_ptr().add(i)), v_gs);
            let mut u = _mm512_mul_ps(_mm512_loadu_ps(up.as_ptr().add(i)), v_us);
            if ROUND_BF16 {
                g = bf16_round_avx512(g);
                u = bf16_round_avx512(u);
            }
            let exp_neg_g = exp_avx512(_mm512_sub_ps(v_zero, g));
            let mut silu = _mm512_div_ps(g, _mm512_add_ps(v_one, exp_neg_g));
            if ROUND_BF16 {
                silu = bf16_round_avx512(silu);
            }
            let mut prod = _mm512_mul_ps(silu, u);
            if ROUND_BF16 {
                prod = bf16_round_avx512(prod);
            }
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), prod);
        }
        i += 16;
    }
    if i < n {
        silu_mul_tail::<ROUND_BF16>(gate_scale, up_scale, &gate[i..], &up[i..], &mut dst[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_slice_avx2<const ROUND_BF16: bool>(
    gate_scale: f32,
    up_scale: f32,
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(gate.len(), dst.len());
    debug_assert_eq!(up.len(), dst.len());
    let n = dst.len();
    let v_gs = _mm256_set1_ps(gate_scale);
    let v_us = _mm256_set1_ps(up_scale);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: caller verified equal lengths and `i + 8 <= n`.
        unsafe {
            let mut g = _mm256_mul_ps(_mm256_loadu_ps(gate.as_ptr().add(i)), v_gs);
            let mut u = _mm256_mul_ps(_mm256_loadu_ps(up.as_ptr().add(i)), v_us);
            if ROUND_BF16 {
                g = bf16_round_avx2(g);
                u = bf16_round_avx2(u);
            }
            let exp_neg_g = exp_avx2(_mm256_sub_ps(v_zero, g));
            let mut silu = _mm256_div_ps(g, _mm256_add_ps(v_one, exp_neg_g));
            if ROUND_BF16 {
                silu = bf16_round_avx2(silu);
            }
            let mut prod = _mm256_mul_ps(silu, u);
            if ROUND_BF16 {
                prod = bf16_round_avx2(prod);
            }
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), prod);
        }
        i += 8;
    }
    if i < n {
        silu_mul_tail::<ROUND_BF16>(gate_scale, up_scale, &gate[i..], &up[i..], &mut dst[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn silu_inplace_avx512(values: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = values.len();
    let v_one = _mm512_set1_ps(1.0);
    let v_zero = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let ptr = values.as_mut_ptr().add(i);
            let x = _mm512_loadu_ps(ptr);
            let exp_neg_x = exp_avx512(_mm512_sub_ps(v_zero, x));
            _mm512_storeu_ps(ptr, _mm512_div_ps(x, _mm512_add_ps(v_one, exp_neg_x)));
        }
        i += 16;
    }
    while i < n {
        let x = values[i];
        values[i] = x / (1.0 + fast_exp(-x));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_inplace_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = values.len();
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let ptr = values.as_mut_ptr().add(i);
            let x = _mm256_loadu_ps(ptr);
            let exp_neg_x = exp_avx2(_mm256_sub_ps(v_zero, x));
            _mm256_storeu_ps(ptr, _mm256_div_ps(x, _mm256_add_ps(v_one, exp_neg_x)));
        }
        i += 8;
    }
    while i < n {
        let x = values[i];
        values[i] = x / (1.0 + fast_exp(-x));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sigmoid_mul_slice_avx512(
    values: &[f32],
    inv_denom: f32,
    gates: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let v_inv = _mm512_set1_ps(inv_denom);
    let v_one = _mm512_set1_ps(1.0);
    let v_zero = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: caller verified equal lengths and `i + 16 <= n`.
        unsafe {
            let v = _mm512_mul_ps(_mm512_loadu_ps(values.as_ptr().add(i)), v_inv);
            let g = _mm512_loadu_ps(gates.as_ptr().add(i));
            let exp_neg_g = exp_avx512(_mm512_sub_ps(v_zero, g));
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_div_ps(v, _mm512_add_ps(v_one, exp_neg_g)));
        }
        i += 16;
    }
    while i < n {
        dst[i] = (values[i] * inv_denom) / (1.0 + fast_exp(-gates[i]));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sigmoid_mul_slice_avx2(
    values: &[f32],
    inv_denom: f32,
    gates: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let v_inv = _mm256_set1_ps(inv_denom);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: caller verified equal lengths and `i + 8 <= n`.
        unsafe {
            let v = _mm256_mul_ps(_mm256_loadu_ps(values.as_ptr().add(i)), v_inv);
            let g = _mm256_loadu_ps(gates.as_ptr().add(i));
            let exp_neg_g = exp_avx2(_mm256_sub_ps(v_zero, g));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_div_ps(v, _mm256_add_ps(v_one, exp_neg_g)));
        }
        i += 8;
    }
    while i < n {
        dst[i] = (values[i] * inv_denom) / (1.0 + fast_exp(-gates[i]));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn exp_sub_max_inplace_avx512(values: &mut [f32], max_val: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = values.len();
    let v_max = _mm512_set1_ps(max_val);
    let mut v_sum = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let ptr = values.as_mut_ptr().add(i);
            let e = exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(ptr), v_max));
            _mm512_storeu_ps(ptr, e);
            v_sum = _mm512_add_ps(v_sum, e);
        }
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(v_sum);
    while i < n {
        let e = fast_exp(values[i] - max_val);
        values[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sub_max_inplace_avx2(values: &mut [f32], max_val: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = values.len();
    let v_max = _mm256_set1_ps(max_val);
    let mut v_sum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let ptr = values.as_mut_ptr().add(i);
            let e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr), v_max));
            _mm256_storeu_ps(ptr, e);
            v_sum = _mm256_add_ps(v_sum, e);
        }
        i += 8;
    }
    let lo = _mm256_castps256_ps128(v_sum);
    let hi = _mm256_extractf128_ps::<1>(v_sum);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, shuf);
    let shuf = _mm_movehl_ps(s, s);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s, shuf));
    while i < n {
        let e = fast_exp(values[i] - max_val);
        values[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Evaluates `values[i] = exp(values[i] - max_val)` in place and returns the
/// sum of the exponentiated weights, using AVX-512 (16-wide) or AVX2+FMA (8-wide).
#[inline]
pub fn exp_sub_max_inplace(values: &mut [f32], max_val: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected at runtime.
            return unsafe { exp_sub_max_inplace_avx512(values, max_val) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected at runtime.
            return unsafe { exp_sub_max_inplace_avx2(values, max_val) };
        }
    }
    let mut sum = 0.0f32;
    for v in values.iter_mut() {
        let e = fast_exp(*v - max_val);
        *v = e;
        sum += e;
    }
    sum
}

/// Evaluates `dst[i] = (values[i] * inv_denom) / (1 + exp(-gates[i]))` across
/// contiguous F32 slices using AVX-512 (16-wide) or AVX2+FMA (8-wide) when
/// available. Panics if slice lengths differ.
#[inline]
pub fn sigmoid_mul_slice(values: &[f32], inv_denom: f32, gates: &[f32], dst: &mut [f32]) {
    assert_eq!(values.len(), dst.len(), "values slice length must match dst");
    assert_eq!(gates.len(), dst.len(), "gates slice length must match dst");
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected and equal slice lengths asserted above.
            unsafe { sigmoid_mul_slice_avx512(values, inv_denom, gates, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected and equal slice lengths asserted above.
            unsafe { sigmoid_mul_slice_avx2(values, inv_denom, gates, dst) };
            return;
        }
    }
    for ((d, &v), &g) in dst.iter_mut().zip(values).zip(gates) {
        *d = (v * inv_denom) / (1.0 + fast_exp(-g));
    }
}

/// Evaluates `values[i] = silu(values[i])` in place across an F32 slice using
/// AVX-512 (16-wide) or AVX2+FMA (8-wide) when available, with scalar
/// [`fast_exp`] fallback.
#[inline]
pub fn silu_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected at runtime.
            unsafe { silu_inplace_avx512(values) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected at runtime.
            unsafe { silu_inplace_avx2(values) };
            return;
        }
    }
    for v in values.iter_mut() {
        let x = *v;
        *v = x / (1.0 + fast_exp(-x));
    }
}

#[inline]
fn silu_mul_slice_inner<const ROUND_BF16: bool>(
    gate_scale: f32,
    up_scale: f32,
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
) {
    assert_eq!(gate.len(), dst.len(), "gate slice length must match dst");
    assert_eq!(up.len(), dst.len(), "up slice length must match dst");
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected at runtime; equal slice lengths asserted above.
            unsafe { silu_mul_slice_avx512::<ROUND_BF16>(gate_scale, up_scale, gate, up, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA detected at runtime; equal slice lengths asserted above.
            unsafe { silu_mul_slice_avx2::<ROUND_BF16>(gate_scale, up_scale, gate, up, dst) };
            return;
        }
    }
    silu_mul_tail::<ROUND_BF16>(gate_scale, up_scale, gate, up, dst);
}

/// Evaluates `dst[i] = silu(gate_scale * gate[i]) * (up_scale * up[i])` across
/// contiguous F32 slices using AVX-512 (16-wide) or AVX2+FMA (8-wide) when
/// available, with scalar [`fast_exp`] fallback. Panics if slice lengths differ.
#[inline]
pub fn silu_mul_slice(
    gate_scale: f32,
    up_scale: f32,
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
) {
    silu_mul_slice_inner::<false>(gate_scale, up_scale, gate, up, dst);
}

/// Evaluates `dst[i] = bf16(bf16(silu(bf16(gate_scale * gate[i]))) * bf16(up_scale * up[i]))`
/// across contiguous slices using AVX-512 (16-wide) or AVX2+FMA (8-wide) when
/// available, matching the portable `BF16` `glu` activation rounding semantics.
/// Panics if slice lengths differ.
#[inline]
pub fn silu_mul_bf16_slice(
    gate_scale: f32,
    up_scale: f32,
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
) {
    silu_mul_slice_inner::<true>(gate_scale, up_scale, gate, up, dst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_mul_slice_matches_scalar_across_widths_extremes_and_nonfinite() {
        for &n in &[0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
            let gate: Vec<f32> = (0..n).map(|i| (i as f32 - (n as f32 * 0.5)) * 0.37).collect();
            let up: Vec<f32> = (0..n).map(|i| ((i * 19 + 7) % 100) as f32 * 0.03 - 1.5).collect();
            let mut got = vec![0.0f32; n];
            silu_mul_slice(1.25, 0.75, &gate, &up, &mut got);
            for i in 0..n {
                let g = 1.25 * gate[i];
                let u = 0.75 * up[i];
                let expected = silu(g) * u;
                let tol = 1e-5 * expected.abs().max(1.0);
                assert!(
                    (got[i] - expected).abs() <= tol,
                    "n={n} i={i}: got={} expected={expected}",
                    got[i]
                );
            }
        }

        // Special & extreme values across both full SIMD lanes (0..16) and ragged tail (16..20).
        let special_gates = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            -200.0,
            -104.0,
            -89.0,
            -88.0,
            -10.0,
            -1.0,
            1.0,
            10.0,
            88.0,
            89.0,
            104.0,
            200.0,
            f32::NAN,
            -150.0,
            150.0,
        ];
        let ups = [2.0f32; 20];
        let mut got = [0.0f32; 20];
        silu_mul_slice(1.0, 1.0, &special_gates, &ups, &mut got);
        for (i, (&g, &u)) in special_gates.iter().zip(&ups).enumerate() {
            let expected = silu(g) * u;
            if expected.is_nan() {
                assert!(got[i].is_nan(), "i={i} g={g}: expected NaN, got {}", got[i]);
            } else if expected.is_infinite() {
                assert_eq!(got[i], expected, "i={i} g={g}: infinity mismatch");
            } else {
                let tol = 1e-5 * expected.abs().max(1.0);
                assert!(
                    (got[i] - expected).abs() <= tol,
                    "i={i} g={g}: got={} expected={expected}",
                    got[i]
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "gate slice length must match dst")]
    fn silu_mul_slice_panics_on_mismatched_lengths() {
        let mut dst = [0.0f32; 16];
        silu_mul_slice(1.0, 1.0, &[1.0; 4], &[1.0; 16], &mut dst);
    }

    #[test]
    fn silu_mul_bf16_slice_matches_scalar_bf16_glu() {
        let bf16 = <crate::Bf16 as crate::Dense>::round;
        for &n in &[0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
            let gate: Vec<f32> = (0..n).map(|i| (i as f32 - (n as f32 * 0.5)) * 0.37).collect();
            let up: Vec<f32> = (0..n).map(|i| ((i * 19 + 7) % 100) as f32 * 0.03 - 1.5).collect();
            let mut got = vec![0.0f32; n];
            silu_mul_bf16_slice(1.25, 0.75, &gate, &up, &mut got);
            for i in 0..n {
                let g = bf16(1.25 * gate[i]);
                let u = bf16(0.75 * up[i]);
                let expected = bf16(bf16(silu(g)) * u);
                // Result must be a valid BF16 value (low 16 bits zero) and within 1 BF16 ULP.
                assert_eq!(got[i].to_bits() & 0xffff, 0, "n={n} i={i}: not BF16-rounded: {}", got[i]);
                let tol = (expected.abs() * 0.01).max(1e-5);
                assert!(
                    (got[i] - expected).abs() <= tol,
                    "bf16 n={n} i={i}: got={} expected={expected}",
                    got[i]
                );
            }
        }

        let special_gates = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            -200.0,
            -104.0,
            -89.0,
            -10.0,
            -1.0,
            1.0,
            10.0,
            89.0,
            104.0,
            200.0,
            f32::NAN,
            -150.0,
            150.0,
        ];
        let ups = [2.0f32; 18];
        let mut got = [0.0f32; 18];
        silu_mul_bf16_slice(1.0, 1.0, &special_gates, &ups, &mut got);
        for (i, (&g, &u)) in special_gates.iter().zip(&ups).enumerate() {
            let expected = bf16(bf16(silu(bf16(g))) * bf16(u));
            if expected.is_nan() {
                assert!(got[i].is_nan(), "bf16 i={i} g={g}: expected NaN, got {}", got[i]);
                assert_eq!(got[i].to_bits() & 0xffff, 0, "bf16 i={i}: NaN low bits not zero");
            } else if expected.is_infinite() {
                assert_eq!(got[i], expected, "bf16 i={i} g={g}: infinity mismatch");
            } else {
                assert_eq!(got[i].to_bits() & 0xffff, 0, "bf16 i={i}: not BF16-rounded");
                let tol = (expected.abs() * 0.01).max(1e-5);
                assert!(
                    (got[i] - expected).abs() <= tol,
                    "bf16 i={i} g={g}: got={} expected={expected}",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn sigmoid_mul_slice_matches_scalar_across_widths() {
        for &n in &[0usize, 1, 7, 8, 15, 16, 17, 33, 64, 256] {
            let values: Vec<f32> = (0..n).map(|i| (i as f32 - (n as f32 * 0.5)) * 0.23).collect();
            let gates: Vec<f32> = (0..n).map(|i| (i as f32 - (n as f32 * 0.5)) * 0.37).collect();
            let mut got = vec![0.0f32; n];
            sigmoid_mul_slice(&values, 0.25, &gates, &mut got);
            for i in 0..n {
                let expected = (values[i] * 0.25) / (1.0 + (-gates[i]).exp());
                let tol = 1e-5 * expected.abs().max(1.0);
                assert!(
                    (got[i] - expected).abs() <= tol,
                    "sigmoid_mul_slice n={n} i={i}: got={} expected={expected}",
                    got[i]
                );
            }
        }
    }

    #[test]
    fn exp_sub_max_inplace_matches_scalar_across_widths() {
        for &n in &[0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 128] {
            let mut vals: Vec<f32> = (0..n).map(|i| (i as f32 - (n as f32 * 0.7)) * 0.31).collect();
            let orig = vals.clone();
            let max = orig.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum = exp_sub_max_inplace(&mut vals, max);
            let mut ref_sum = 0.0f32;
            for i in 0..n {
                let expected = fast_exp(orig[i] - max);
                ref_sum += expected;
                let tol = 1e-6 * expected.abs().max(1.0);
                assert!(
                    (vals[i] - expected).abs() <= tol,
                    "exp_sub_max_inplace n={n} i={i}: got={} expected={expected}",
                    vals[i]
                );
            }
            let sum_tol = 1e-5 * ref_sum.abs().max(1.0);
            assert!(
                (sum - ref_sum).abs() <= sum_tol,
                "exp_sub_max_inplace sum n={n}: got={sum} expected={ref_sum}"
            );
        }
    }

    #[test]
    fn silu_inplace_matches_scalar_across_widths() {
        for &n in &[0usize, 1, 7, 8, 15, 16, 17, 33, 64, 65, 128] {
            let mut vals: Vec<f32> = (0..n).map(|i| (i as f32 - (n as f32 * 0.5)) * 0.41).collect();
            let orig = vals.clone();
            silu_inplace(&mut vals);
            for i in 0..n {
                let expected = silu(orig[i]);
                let tol = 1e-5 * expected.abs().max(1.0);
                assert!(
                    (vals[i] - expected).abs() <= tol,
                    "silu_inplace n={n} i={i}: got={} expected={expected}",
                    vals[i]
                );
            }
        }
    }
}
