//! Exact F32 small-matrix GEMM microkernels (`sgemm_nn`, `sgemm_tn`,
//! `sgemm_nt`, and causal `sgemm_lower_nn`) for CPU kernels such as Gated
//! DeltaNet WY chunk scans and dense/fresh attention.
//!
//! Uses `j`-outer L1D-blocked 6x64 (24 ZMM accumulators) for `sgemm_nn`,
//! `sgemm_tn`, and `sgemm_lower_nn`, and 4x4 (16 ZMM accumulators) for
//! `sgemm_nt` on AVX-512F hosts, 4x16 / 2x4 on AVX2+FMA hosts, and an exact
//! scalar fallback elsewhere.

/// Validates that `slice` covers `rows` rows of `width` elements with row
/// stride `stride >= width`, using checked arithmetic so release overflow can
/// never accept an undersized slice before `unsafe` SIMD pointer indexing.
#[inline(always)]
fn check_matrix_slice(name: &str, slice: &[f32], rows: usize, width: usize, stride: usize) {
    assert!(stride >= width, "{name} stride ({stride}) smaller than width ({width})");
    if rows == 0 || width == 0 {
        return;
    }
    let required = (rows - 1)
        .checked_mul(stride)
        .and_then(|off| off.checked_add(width))
        .unwrap_or_else(|| panic!("{name} matrix extent overflow"));
    assert!(
        slice.len() >= required,
        "{name} slice too short: len {} < required {required}",
        slice.len()
    );
}

/// Applies empty-product (`k == 0`) `C = beta * C` semantics strictly over the
/// logical `m x n` entries of `C`, preserving stride padding and zeroing NaNs
/// when `beta == 0.0`, without ever forming pointers into `A` or `B`.
#[inline(always)]
fn scale_c_empty_k(m: usize, n: usize, beta: f32, c: &mut [f32], ldc: usize) {
    for i in 0..m {
        let row = &mut c[i * ldc..i * ldc + n];
        if beta == 0.0 {
            row.fill(0.0);
        } else if beta != 1.0 {
            for v in row.iter_mut() {
                *v *= beta;
            }
        }
    }
}

/// Computes `C[m, n] = beta * C[m, n] + alpha * (A[m, k] * B[k, n])` in F32.
///
/// Row-major strides `lda >= k`, `ldb >= n`, `ldc >= n`. When `beta == 0.0`,
/// existing contents of `C` are overwritten without reading (so NaNs in
/// uninitialized `C` do not propagate).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sgemm_nn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_matrix_slice("sgemm_nn C", c, m, n, ldc);
    if k == 0 {
        scale_c_empty_k(m, n, beta, c, ldc);
        return;
    }
    check_matrix_slice("sgemm_nn A", a, m, k, lda);
    check_matrix_slice("sgemm_nn B", b, k, n, ldb);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected and all slice bounds verified above.
            unsafe {
                sgemm_nn_avx512(m, n, k, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA detected and all slice bounds verified above.
            unsafe {
                sgemm_nx_avx2::<false>(m, n, k, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
    }
    sgemm_nn_scalar(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Computes `C[m, n] = beta * C[m, n] + alpha * (A[m, k] * B[n, k]^T)` in F32.
///
/// Row-major strides `lda >= k`, `ldb >= k`, `ldc >= n`. When `beta == 0.0`,
/// existing contents of `C` are overwritten without reading.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sgemm_nt(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_matrix_slice("sgemm_nt C", c, m, n, ldc);
    if k == 0 {
        scale_c_empty_k(m, n, beta, c, ldc);
        return;
    }
    check_matrix_slice("sgemm_nt A", a, m, k, lda);
    check_matrix_slice("sgemm_nt B", b, n, k, ldb);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected and all slice bounds verified above.
            unsafe {
                sgemm_nt_avx512(m, n, k, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA detected and all slice bounds verified above.
            unsafe {
                sgemm_nt_avx2(m, n, k, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
    }
    sgemm_nt_scalar(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/// Computes `C[m, n] = beta * C[m, n] + alpha * (A[k, m]^T * B[k, n])` in F32.
///
/// Row-major strides `lda >= m`, `ldb >= n`, `ldc >= n`. Eliminates explicit
/// transpose buffers (e.g. `K_decayed^T @ U` in Gated DeltaNet WY chunk scans)
/// by reading `A[p, i..i+6]` contiguously from the same cache line.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sgemm_tn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_matrix_slice("sgemm_tn C", c, m, n, ldc);
    if k == 0 {
        scale_c_empty_k(m, n, beta, c, ldc);
        return;
    }
    check_matrix_slice("sgemm_tn A", a, k, m, lda);
    check_matrix_slice("sgemm_tn B", b, k, n, ldb);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected and all slice bounds verified above.
            unsafe {
                sgemm_nx_avx512::<true>(m, n, k, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA detected and all slice bounds verified above.
            unsafe {
                sgemm_nx_avx2::<true>(m, n, k, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
    }
    sgemm_tn_scalar(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

#[allow(clippy::too_many_arguments)]
fn sgemm_tn_scalar(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum = a[p * lda + i].mul_add(b[p * ldb + j], sum);
            }
            let dst = &mut c[i * ldc + j];
            *dst = if beta == 0.0 {
                alpha * sum
            } else {
                alpha.mul_add(sum, beta * *dst)
            };
        }
    }
}

/// Computes strictly causal lower-triangular `C[m, n] = beta * C[m, n] + alpha * (tril(A[m, m]) * B[m, n])`
/// in F32: row `i` accumulates ONLY `p in 0..=i` and NEVER reads `B[p, :]` for `p > i`,
/// guaranteeing bit-exact causal NaN/Inf isolation even if future rows of `B` are non-finite.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sgemm_lower_nn(
    m: usize,
    n: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    check_matrix_slice("sgemm_lower_nn A", a, m, m, lda);
    check_matrix_slice("sgemm_lower_nn B", b, m, n, ldb);
    check_matrix_slice("sgemm_lower_nn C", c, m, n, ldc);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected and all slice bounds verified above.
            unsafe {
                sgemm_lower_nn_avx512(m, n, alpha, a.as_ptr(), lda, b.as_ptr(), ldb, beta, c.as_mut_ptr(), ldc);
            }
            return;
        }
    }
    for i in 0..m {
        let a_row = &a[i * lda..];
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..=i {
                sum = a_row[p].mul_add(b[p * ldb + j], sum);
            }
            let dst = &mut c[i * ldc + j];
            *dst = if beta == 0.0 {
                alpha * sum
            } else {
                alpha.mul_add(sum, beta * *dst)
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_lower_nn_avx512(
    m: usize,
    n: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    let v_alpha = _mm512_set1_ps(alpha);
    let v_beta = _mm512_set1_ps(beta);

    // `j`-outer 6x64 (24 ZMM accumulators, 4 B vectors + 1 A broadcast = 29/32
    // ZMMs) keeps each 64-col B strip resident in L1D across all `m` rows while
    // strictly respecting causal bounds (`p <= row`).
    let mut j = 0usize;
    while j + 64 <= n {
        let mut i = 0usize;
        while i + 6 <= m {
            let mut acc = [_mm512_setzero_ps(); 24];
            for p in 0..i {
                let bp = unsafe { b.add(p * ldb + j) };
                let b0 = unsafe { _mm512_loadu_ps(bp) };
                let b1 = unsafe { _mm512_loadu_ps(bp.add(16)) };
                let b2 = unsafe { _mm512_loadu_ps(bp.add(32)) };
                let b3 = unsafe { _mm512_loadu_ps(bp.add(48)) };
                for r in 0..6 {
                    let av = _mm512_set1_ps(unsafe { *a.add((i + r) * lda + p) });
                    acc[4 * r] = _mm512_fmadd_ps(av, b0, acc[4 * r]);
                    acc[4 * r + 1] = _mm512_fmadd_ps(av, b1, acc[4 * r + 1]);
                    acc[4 * r + 2] = _mm512_fmadd_ps(av, b2, acc[4 * r + 2]);
                    acc[4 * r + 3] = _mm512_fmadd_ps(av, b3, acc[4 * r + 3]);
                }
            }
            for r in 0..6 {
                let mut s0 = acc[4 * r];
                let mut s1 = acc[4 * r + 1];
                let mut s2 = acc[4 * r + 2];
                let mut s3 = acc[4 * r + 3];
                let a_row = unsafe { a.add((i + r) * lda) };
                for p in i..=i + r {
                    let av = _mm512_set1_ps(unsafe { *a_row.add(p) });
                    let bp = unsafe { b.add(p * ldb + j) };
                    s0 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp) }, s0);
                    s1 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(16)) }, s1);
                    s2 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(32)) }, s2);
                    s3 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(48)) }, s3);
                }
                if alpha != 1.0 {
                    s0 = _mm512_mul_ps(s0, v_alpha);
                    s1 = _mm512_mul_ps(s1, v_alpha);
                    s2 = _mm512_mul_ps(s2, v_alpha);
                    s3 = _mm512_mul_ps(s3, v_alpha);
                }
                let cp = unsafe { c.add((i + r) * ldc + j) };
                if beta != 0.0 {
                    s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                    s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
                    s2 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(32)) }, s2);
                    s3 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(48)) }, s3);
                }
                unsafe {
                    _mm512_storeu_ps(cp, s0);
                    _mm512_storeu_ps(cp.add(16), s1);
                    _mm512_storeu_ps(cp.add(32), s2);
                    _mm512_storeu_ps(cp.add(48), s3);
                }
            }
            i += 6;
        }
        while i < m {
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            let mut s2 = _mm512_setzero_ps();
            let mut s3 = _mm512_setzero_ps();
            let a_row = unsafe { a.add(i * lda) };
            for p in 0..=i {
                let av = _mm512_set1_ps(unsafe { *a_row.add(p) });
                let bp = unsafe { b.add(p * ldb + j) };
                s0 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp) }, s0);
                s1 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(16)) }, s1);
                s2 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(32)) }, s2);
                s3 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(48)) }, s3);
            }
            if alpha != 1.0 {
                s0 = _mm512_mul_ps(s0, v_alpha);
                s1 = _mm512_mul_ps(s1, v_alpha);
                s2 = _mm512_mul_ps(s2, v_alpha);
                s3 = _mm512_mul_ps(s3, v_alpha);
            }
            let cp = unsafe { c.add(i * ldc + j) };
            if beta != 0.0 {
                s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
                s2 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(32)) }, s2);
                s3 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(48)) }, s3);
            }
            unsafe {
                _mm512_storeu_ps(cp, s0);
                _mm512_storeu_ps(cp.add(16), s1);
                _mm512_storeu_ps(cp.add(32), s2);
                _mm512_storeu_ps(cp.add(48), s3);
            }
            i += 1;
        }
        j += 64;
    }
    while j + 16 <= n {
        for i in 0..m {
            let mut acc = _mm512_setzero_ps();
            for p in 0..=i {
                let av = _mm512_set1_ps(unsafe { *a.add(i * lda + p) });
                let b0 = unsafe { _mm512_loadu_ps(b.add(p * ldb + j)) };
                acc = _mm512_fmadd_ps(av, b0, acc);
            }
            if alpha != 1.0 {
                acc = _mm512_mul_ps(acc, v_alpha);
            }
            let cp = unsafe { c.add(i * ldc + j) };
            if beta != 0.0 {
                acc = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, acc);
            }
            unsafe { _mm512_storeu_ps(cp, acc) };
        }
        j += 16;
    }
    if j < n {
        for i in 0..m {
            for jj in j..n {
                let mut sum = 0.0f32;
                for p in 0..=i {
                    sum = unsafe { (*a.add(i * lda + p)).mul_add(*b.add(p * ldb + jj), sum) };
                }
                let cp = unsafe { c.add(i * ldc + jj) };
                unsafe {
                    *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sgemm_nn_scalar(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum = a[i * lda + p].mul_add(b[p * ldb + j], sum);
            }
            let dst = &mut c[i * ldc + j];
            *dst = if beta == 0.0 {
                alpha * sum
            } else {
                alpha.mul_add(sum, beta * *dst)
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sgemm_nt_scalar(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    for i in 0..m {
        let a_row = &a[i * lda..i * lda + k];
        for j in 0..n {
            let b_row = &b[j * ldb..j * ldb + k];
            let mut sum = 0.0f32;
            for p in 0..k {
                sum = a_row[p].mul_add(b_row[p], sum);
            }
            let dst = &mut c[i * ldc + j];
            *dst = if beta == 0.0 {
                alpha * sum
            } else {
                alpha.mul_add(sum, beta * *dst)
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_nn_avx512(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    unsafe { sgemm_nx_avx512::<false>(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) }
}

/// Shared `j`-outer 6x64 (24 ZMM accumulators, 4 B loads + 1 A broadcast =
/// 29/32 ZMMs) AVX-512 F32 GEMM microkernel serving both `sgemm_nn`
/// (`TRANS_A = false`) and `sgemm_tn` (`TRANS_A = true`). Keeps each 64-col B
/// strip (e.g. `128 x 64 = 32 KB`) resident in 48 KB L1D across all `m` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_nx_avx512<const TRANS_A: bool>(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    let v_alpha = _mm512_set1_ps(alpha);
    let v_beta = _mm512_set1_ps(beta);
    #[inline(always)]
    unsafe fn a_elem<const TRANS_A: bool>(a: *const f32, lda: usize, row: usize, p: usize) -> f32 {
        if TRANS_A {
            unsafe { *a.add(p * lda + row) }
        } else {
            unsafe { *a.add(row * lda + p) }
        }
    }

    let mut j = 0usize;
    while j + 64 <= n {
        let mut i = 0usize;
        while i + 6 <= m {
            let mut acc = [_mm512_setzero_ps(); 24];
            for p in 0..k {
                let bp = unsafe { b.add(p * ldb + j) };
                let b0 = unsafe { _mm512_loadu_ps(bp) };
                let b1 = unsafe { _mm512_loadu_ps(bp.add(16)) };
                let b2 = unsafe { _mm512_loadu_ps(bp.add(32)) };
                let b3 = unsafe { _mm512_loadu_ps(bp.add(48)) };
                for r in 0..6 {
                    let av = _mm512_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i + r, p) });
                    acc[4 * r] = _mm512_fmadd_ps(av, b0, acc[4 * r]);
                    acc[4 * r + 1] = _mm512_fmadd_ps(av, b1, acc[4 * r + 1]);
                    acc[4 * r + 2] = _mm512_fmadd_ps(av, b2, acc[4 * r + 2]);
                    acc[4 * r + 3] = _mm512_fmadd_ps(av, b3, acc[4 * r + 3]);
                }
            }
            for r in 0..6 {
                let cp = unsafe { c.add((i + r) * ldc + j) };
                let (mut s0, mut s1, mut s2, mut s3) =
                    (acc[4 * r], acc[4 * r + 1], acc[4 * r + 2], acc[4 * r + 3]);
                if alpha != 1.0 {
                    s0 = _mm512_mul_ps(s0, v_alpha);
                    s1 = _mm512_mul_ps(s1, v_alpha);
                    s2 = _mm512_mul_ps(s2, v_alpha);
                    s3 = _mm512_mul_ps(s3, v_alpha);
                }
                if beta != 0.0 {
                    s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                    s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
                    s2 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(32)) }, s2);
                    s3 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(48)) }, s3);
                }
                unsafe {
                    _mm512_storeu_ps(cp, s0);
                    _mm512_storeu_ps(cp.add(16), s1);
                    _mm512_storeu_ps(cp.add(32), s2);
                    _mm512_storeu_ps(cp.add(48), s3);
                }
            }
            i += 6;
        }
        while i + 2 <= m {
            let mut acc = [_mm512_setzero_ps(); 8];
            for p in 0..k {
                let bp = unsafe { b.add(p * ldb + j) };
                let b0 = unsafe { _mm512_loadu_ps(bp) };
                let b1 = unsafe { _mm512_loadu_ps(bp.add(16)) };
                let b2 = unsafe { _mm512_loadu_ps(bp.add(32)) };
                let b3 = unsafe { _mm512_loadu_ps(bp.add(48)) };
                for r in 0..2 {
                    let av = _mm512_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i + r, p) });
                    acc[4 * r] = _mm512_fmadd_ps(av, b0, acc[4 * r]);
                    acc[4 * r + 1] = _mm512_fmadd_ps(av, b1, acc[4 * r + 1]);
                    acc[4 * r + 2] = _mm512_fmadd_ps(av, b2, acc[4 * r + 2]);
                    acc[4 * r + 3] = _mm512_fmadd_ps(av, b3, acc[4 * r + 3]);
                }
            }
            for r in 0..2 {
                let cp = unsafe { c.add((i + r) * ldc + j) };
                let (mut s0, mut s1, mut s2, mut s3) =
                    (acc[4 * r], acc[4 * r + 1], acc[4 * r + 2], acc[4 * r + 3]);
                if alpha != 1.0 {
                    s0 = _mm512_mul_ps(s0, v_alpha);
                    s1 = _mm512_mul_ps(s1, v_alpha);
                    s2 = _mm512_mul_ps(s2, v_alpha);
                    s3 = _mm512_mul_ps(s3, v_alpha);
                }
                if beta != 0.0 {
                    s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                    s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
                    s2 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(32)) }, s2);
                    s3 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(48)) }, s3);
                }
                unsafe {
                    _mm512_storeu_ps(cp, s0);
                    _mm512_storeu_ps(cp.add(16), s1);
                    _mm512_storeu_ps(cp.add(32), s2);
                    _mm512_storeu_ps(cp.add(48), s3);
                }
            }
            i += 2;
        }
        if i < m {
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            let mut s2 = _mm512_setzero_ps();
            let mut s3 = _mm512_setzero_ps();
            for p in 0..k {
                let av = _mm512_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i, p) });
                let bp = unsafe { b.add(p * ldb + j) };
                s0 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp) }, s0);
                s1 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(16)) }, s1);
                s2 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(32)) }, s2);
                s3 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(48)) }, s3);
            }
            if alpha != 1.0 {
                s0 = _mm512_mul_ps(s0, v_alpha);
                s1 = _mm512_mul_ps(s1, v_alpha);
                s2 = _mm512_mul_ps(s2, v_alpha);
                s3 = _mm512_mul_ps(s3, v_alpha);
            }
            let cp = unsafe { c.add(i * ldc + j) };
            if beta != 0.0 {
                s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
                s2 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(32)) }, s2);
                s3 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(48)) }, s3);
            }
            unsafe {
                _mm512_storeu_ps(cp, s0);
                _mm512_storeu_ps(cp.add(16), s1);
                _mm512_storeu_ps(cp.add(32), s2);
                _mm512_storeu_ps(cp.add(48), s3);
            }
        }
        j += 64;
    }
    while j + 32 <= n {
        let mut i = 0usize;
        while i + 8 <= m {
            let mut acc = [_mm512_setzero_ps(); 16];
            for p in 0..k {
                let bp = unsafe { b.add(p * ldb + j) };
                let b0 = unsafe { _mm512_loadu_ps(bp) };
                let b1 = unsafe { _mm512_loadu_ps(bp.add(16)) };
                for r in 0..8 {
                    let av = _mm512_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i + r, p) });
                    acc[2 * r] = _mm512_fmadd_ps(av, b0, acc[2 * r]);
                    acc[2 * r + 1] = _mm512_fmadd_ps(av, b1, acc[2 * r + 1]);
                }
            }
            for r in 0..8 {
                let cp = unsafe { c.add((i + r) * ldc + j) };
                let (mut s0, mut s1) = (acc[2 * r], acc[2 * r + 1]);
                if alpha != 1.0 {
                    s0 = _mm512_mul_ps(s0, v_alpha);
                    s1 = _mm512_mul_ps(s1, v_alpha);
                }
                if beta != 0.0 {
                    s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                    s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
                }
                unsafe {
                    _mm512_storeu_ps(cp, s0);
                    _mm512_storeu_ps(cp.add(16), s1);
                }
            }
            i += 8;
        }
        while i < m {
            let mut s0 = _mm512_setzero_ps();
            let mut s1 = _mm512_setzero_ps();
            for p in 0..k {
                let av = _mm512_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i, p) });
                let bp = unsafe { b.add(p * ldb + j) };
                s0 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp) }, s0);
                s1 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(bp.add(16)) }, s1);
            }
            if alpha != 1.0 {
                s0 = _mm512_mul_ps(s0, v_alpha);
                s1 = _mm512_mul_ps(s1, v_alpha);
            }
            let cp = unsafe { c.add(i * ldc + j) };
            if beta != 0.0 {
                s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
                s1 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp.add(16)) }, s1);
            }
            unsafe {
                _mm512_storeu_ps(cp, s0);
                _mm512_storeu_ps(cp.add(16), s1);
            }
            i += 1;
        }
        j += 32;
    }
    while j + 16 <= n {
        for i in 0..m {
            let mut s0 = _mm512_setzero_ps();
            for p in 0..k {
                let av = _mm512_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i, p) });
                s0 = _mm512_fmadd_ps(av, unsafe { _mm512_loadu_ps(b.add(p * ldb + j)) }, s0);
            }
            if alpha != 1.0 {
                s0 = _mm512_mul_ps(s0, v_alpha);
            }
            let cp = unsafe { c.add(i * ldc + j) };
            if beta != 0.0 {
                s0 = _mm512_fmadd_ps(v_beta, unsafe { _mm512_loadu_ps(cp) }, s0);
            }
            unsafe { _mm512_storeu_ps(cp, s0) };
        }
        j += 16;
    }
    if j < n {
        for i in 0..m {
            for jj in j..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum = unsafe { a_elem::<TRANS_A>(a, lda, i, p).mul_add(*b.add(p * ldb + jj), sum) };
                }
                let cp = unsafe { c.add(i * ldc + jj) };
                unsafe {
                    *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_nx_avx2<const TRANS_A: bool>(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    let v_alpha = _mm256_set1_ps(alpha);
    let v_beta = _mm256_set1_ps(beta);
    #[inline(always)]
    unsafe fn a_elem<const TRANS_A: bool>(a: *const f32, lda: usize, row: usize, p: usize) -> f32 {
        if TRANS_A {
            unsafe { *a.add(p * lda + row) }
        } else {
            unsafe { *a.add(row * lda + p) }
        }
    }

    let mut i = 0usize;
    while i + 4 <= m {
        let mut j = 0usize;
        while j + 16 <= n {
            let mut acc = [_mm256_setzero_ps(); 8];
            for p in 0..k {
                let bp = unsafe { b.add(p * ldb + j) };
                let b0 = unsafe { _mm256_loadu_ps(bp) };
                let b1 = unsafe { _mm256_loadu_ps(bp.add(8)) };
                for r in 0..4 {
                    let av = _mm256_set1_ps(unsafe { a_elem::<TRANS_A>(a, lda, i + r, p) });
                    acc[2 * r] = _mm256_fmadd_ps(av, b0, acc[2 * r]);
                    acc[2 * r + 1] = _mm256_fmadd_ps(av, b1, acc[2 * r + 1]);
                }
            }
            for r in 0..4 {
                let cp = unsafe { c.add((i + r) * ldc + j) };
                let (mut s0, mut s1) = (acc[2 * r], acc[2 * r + 1]);
                if alpha != 1.0 {
                    s0 = _mm256_mul_ps(s0, v_alpha);
                    s1 = _mm256_mul_ps(s1, v_alpha);
                }
                if beta != 0.0 {
                    let c0 = unsafe { _mm256_loadu_ps(cp) };
                    let c1 = unsafe { _mm256_loadu_ps(cp.add(8)) };
                    s0 = _mm256_fmadd_ps(v_beta, c0, s0);
                    s1 = _mm256_fmadd_ps(v_beta, c1, s1);
                }
                unsafe {
                    _mm256_storeu_ps(cp, s0);
                    _mm256_storeu_ps(cp.add(8), s1);
                }
            }
            j += 16;
        }
        if j < n {
            for r in 0..4 {
                for jj in j..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        sum = unsafe { a_elem::<TRANS_A>(a, lda, i + r, p).mul_add(*b.add(p * ldb + jj), sum) };
                    }
                    let cp = unsafe { c.add((i + r) * ldc + jj) };
                    unsafe {
                        *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
                    }
                }
            }
        }
        i += 4;
    }
    while i < m {
        for jj in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum = unsafe { a_elem::<TRANS_A>(a, lda, i, p).mul_add(*b.add(p * ldb + jj), sum) };
            }
            let cp = unsafe { c.add(i * ldc + jj) };
            unsafe {
                *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
            }
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_nt_avx512(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    let k16 = k & !15;
    let mut i = 0usize;
    while i + 4 <= m {
        let a0 = unsafe { a.add(i * lda) };
        let a1 = unsafe { a.add((i + 1) * lda) };
        let a2 = unsafe { a.add((i + 2) * lda) };
        let a3 = unsafe { a.add((i + 3) * lda) };
        let mut j = 0usize;
        while j + 4 <= n {
            let b0 = unsafe { b.add(j * ldb) };
            let b1 = unsafe { b.add((j + 1) * ldb) };
            let b2 = unsafe { b.add((j + 2) * ldb) };
            let b3 = unsafe { b.add((j + 3) * ldb) };
            let mut acc = [_mm512_setzero_ps(); 16];
            let mut p = 0usize;
            while p < k16 {
                let va = [
                    unsafe { _mm512_loadu_ps(a0.add(p)) },
                    unsafe { _mm512_loadu_ps(a1.add(p)) },
                    unsafe { _mm512_loadu_ps(a2.add(p)) },
                    unsafe { _mm512_loadu_ps(a3.add(p)) },
                ];
                let vb = [
                    unsafe { _mm512_loadu_ps(b0.add(p)) },
                    unsafe { _mm512_loadu_ps(b1.add(p)) },
                    unsafe { _mm512_loadu_ps(b2.add(p)) },
                    unsafe { _mm512_loadu_ps(b3.add(p)) },
                ];
                for r in 0..4 {
                    for s in 0..4 {
                        acc[r * 4 + s] = _mm512_fmadd_ps(va[r], vb[s], acc[r * 4 + s]);
                    }
                }
                p += 16;
            }
            let a_ptrs = [a0, a1, a2, a3];
            let b_ptrs = [b0, b1, b2, b3];
            for r in 0..4 {
                for s in 0..4 {
                    let mut sum = _mm512_reduce_add_ps(acc[r * 4 + s]);
                    for pp in k16..k {
                        sum = unsafe { (*a_ptrs[r].add(pp)).mul_add(*b_ptrs[s].add(pp), sum) };
                    }
                    let cp = unsafe { c.add((i + r) * ldc + j + s) };
                    unsafe {
                        *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
                    }
                }
            }
            j += 4;
        }
        while j < n {
            let bj = unsafe { b.add(j * ldb) };
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut p = 0usize;
            while p < k16 {
                let vb = unsafe { _mm512_loadu_ps(bj.add(p)) };
                acc[0] = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(a0.add(p)) }, vb, acc[0]);
                acc[1] = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(a1.add(p)) }, vb, acc[1]);
                acc[2] = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(a2.add(p)) }, vb, acc[2]);
                acc[3] = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(a3.add(p)) }, vb, acc[3]);
                p += 16;
            }
            let a_ptrs = [a0, a1, a2, a3];
            for r in 0..4 {
                let mut sum = _mm512_reduce_add_ps(acc[r]);
                for pp in k16..k {
                    sum = unsafe { (*a_ptrs[r].add(pp)).mul_add(*bj.add(pp), sum) };
                }
                let cp = unsafe { c.add((i + r) * ldc + j) };
                unsafe {
                    *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
                }
            }
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let ai = unsafe { a.add(i * lda) };
        for j in 0..n {
            let bj = unsafe { b.add(j * ldb) };
            let mut acc = _mm512_setzero_ps();
            let mut p = 0usize;
            while p < k16 {
                acc = _mm512_fmadd_ps(
                    unsafe { _mm512_loadu_ps(ai.add(p)) },
                    unsafe { _mm512_loadu_ps(bj.add(p)) },
                    acc,
                );
                p += 16;
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            for pp in k16..k {
                sum = unsafe { (*ai.add(pp)).mul_add(*bj.add(pp), sum) };
            }
            let cp = unsafe { c.add(i * ldc + j) };
            unsafe {
                *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
            }
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_nt_avx2(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, shuf);
        let shuf = _mm_movehl_ps(s, s);
        _mm_cvtss_f32(_mm_add_ss(s, shuf))
    }
    let k8 = k & !7;
    for i in 0..m {
        let ai = unsafe { a.add(i * lda) };
        for j in 0..n {
            let bj = unsafe { b.add(j * ldb) };
            let mut acc = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k8 {
                acc = _mm256_fmadd_ps(
                    unsafe { _mm256_loadu_ps(ai.add(p)) },
                    unsafe { _mm256_loadu_ps(bj.add(p)) },
                    acc,
                );
                p += 8;
            }
            let mut sum = unsafe { hsum256(acc) };
            for pp in k8..k {
                sum = unsafe { (*ai.add(pp)).mul_add(*bj.add(pp), sum) };
            }
            let cp = unsafe { c.add(i * ldc + j) };
            unsafe {
                *cp = if beta == 0.0 { alpha * sum } else { alpha.mul_add(sum, beta * *cp) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_nn_and_nt_match_scalar_across_shapes_and_betas() {
        for &(m, n, k) in &[
            (1usize, 1usize, 0usize),
            (1, 17, 15),
            (5, 33, 21),
            (13, 48, 32),
            (32, 128, 128),
            (64, 128, 32),
        ] {
            let lda = k + 3;
            let ldb_nn = n + 5;
            let ldb_nt = k + 7;
            let ldc = n + 4;
            let a: Vec<f32> = (0..m * lda).map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02).collect();
            let b_nn: Vec<f32> = (0..k.max(1) * ldb_nn).map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02).collect();
            let b_nt: Vec<f32> = (0..n * ldb_nt).map(|i| (((i * 29 + 13) % 83) as f32 - 41.0) * 0.02).collect();

            for &(alpha, beta) in &[(1.0f32, 0.0f32), (-1.0, 1.0), (0.5, 0.75)] {
                let init = if beta == 0.0 { f32::NAN } else { 0.35 };
                let mut c_got = vec![init; m * ldc];
                let mut c_ref = vec![init; m * ldc];
                sgemm_nn(m, n, k, alpha, &a, lda, &b_nn, ldb_nn, beta, &mut c_got, ldc);
                sgemm_nn_scalar(m, n, k, alpha, &a, lda, &b_nn, ldb_nn, beta, &mut c_ref, ldc);
                for i in 0..m {
                    for j in 0..n {
                        let g = c_got[i * ldc + j];
                        let r = c_ref[i * ldc + j];
                        assert!(
                            (g - r).abs() <= 1e-4 * r.abs().max(1.0),
                            "nn ({m},{n},{k}) a={alpha} b={beta} [{i},{j}]: got={g} ref={r}"
                        );
                    }
                }

                let mut c_got = vec![init; m * ldc];
                let mut c_ref = vec![init; m * ldc];
                sgemm_nt(m, n, k, alpha, &a, lda, &b_nt, ldb_nt, beta, &mut c_got, ldc);
                sgemm_nt_scalar(m, n, k, alpha, &a, lda, &b_nt, ldb_nt, beta, &mut c_ref, ldc);
                for i in 0..m {
                    for j in 0..n {
                        let g = c_got[i * ldc + j];
                        let r = c_ref[i * ldc + j];
                        assert!(
                            (g - r).abs() <= 1e-4 * r.abs().max(1.0),
                            "nt ({m},{n},{k}) a={alpha} b={beta} [{i},{j}]: got={g} ref={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "extent overflow")]
    fn sgemm_nn_rejects_stride_extent_overflow() {
        let a = [0.0f32; 4];
        let b = [0.0f32; 4];
        let mut c = [0.0f32; 4];
        // `(2 - 1) * usize::MAX + 2` wraps in unchecked arithmetic.
        sgemm_nn(2, 2, 2, 1.0, &a, usize::MAX, &b, 2, 0.0, &mut c, 2);
    }

    #[test]
    #[should_panic(expected = "extent overflow")]
    fn sgemm_nt_rejects_stride_extent_overflow() {
        let a = [0.0f32; 4];
        let b = [0.0f32; 4];
        let mut c = [0.0f32; 4];
        sgemm_nt(2, 2, 2, 1.0, &a, 2, &b, usize::MAX, 0.0, &mut c, 2);
    }

    #[test]
    fn sgemm_empty_k_with_empty_ab_and_nonzero_strides_preserves_padding() {
        let sentinel = 123.5f32;
        // beta = 0.0 zeroes NaN in logical 3x2 C while preserving ldc=4 padding.
        let mut c_nn = [f32::NAN, f32::NAN, sentinel, sentinel, f32::NAN, f32::NAN, sentinel, sentinel, f32::NAN, f32::NAN];
        sgemm_nn(3, 2, 0, 1.0, &[], 16, &[], 16, 0.0, &mut c_nn, 4);
        assert_eq!(c_nn, [0.0, 0.0, sentinel, sentinel, 0.0, 0.0, sentinel, sentinel, 0.0, 0.0]);

        let mut c_nt = [f32::NAN, f32::NAN, sentinel, sentinel, f32::NAN, f32::NAN, sentinel, sentinel, f32::NAN, f32::NAN];
        sgemm_nt(3, 2, 0, 1.0, &[], 16, &[], 16, 0.0, &mut c_nt, 4);
        assert_eq!(c_nt, [0.0, 0.0, sentinel, sentinel, 0.0, 0.0, sentinel, sentinel, 0.0, 0.0]);

        // Nonzero beta scales logical C while preserving ldc=4 padding.
        let mut c_nn = [2.0, 4.0, sentinel, sentinel, 6.0, 8.0, sentinel, sentinel, 10.0, 12.0];
        sgemm_nn(3, 2, 0, 9.0, &[], 16, &[], 16, 0.5, &mut c_nn, 4);
        assert_eq!(c_nn, [1.0, 2.0, sentinel, sentinel, 3.0, 4.0, sentinel, sentinel, 5.0, 6.0]);

        let mut c_nt = [2.0, 4.0, sentinel, sentinel, 6.0, 8.0, sentinel, sentinel, 10.0, 12.0];
        sgemm_nt(3, 2, 0, 9.0, &[], 16, &[], 16, 0.5, &mut c_nt, 4);
        assert_eq!(c_nt, [1.0, 2.0, sentinel, sentinel, 3.0, 4.0, sentinel, sentinel, 5.0, 6.0]);

        let mut c_tn = [f32::NAN, f32::NAN, sentinel, sentinel, f32::NAN, f32::NAN, sentinel, sentinel, f32::NAN, f32::NAN];
        sgemm_tn(3, 2, 0, 1.0, &[], 16, &[], 16, 0.0, &mut c_tn, 4);
        assert_eq!(c_tn, [0.0, 0.0, sentinel, sentinel, 0.0, 0.0, sentinel, sentinel, 0.0, 0.0]);
    }

    #[test]
    fn sgemm_tn_and_lower_nn_6x64_match_scalar_and_isolate_causal_nan() {
        for &(m, n, k) in &[(128usize, 128usize, 32usize), (32, 128, 128), (19, 83, 29)] {
            let lda = m + 3;
            let ldb = n + 5;
            let ldc = n + 7;
            let a_tn: Vec<f32> = (0..k * lda).map(|i| (((i * 29 + 3) % 97) as f32 - 48.0) * 0.02).collect();
            let b: Vec<f32> = (0..k * ldb).map(|i| (((i * 41 + 11) % 89) as f32 - 44.0) * 0.02).collect();
            let mut c_got = vec![0.25f32; m * ldc];
            let mut c_ref = vec![0.25f32; m * ldc];
            sgemm_tn(m, n, k, 1.0, &a_tn, lda, &b, ldb, 0.75, &mut c_got, ldc);
            sgemm_tn_scalar(m, n, k, 1.0, &a_tn, lda, &b, ldb, 0.75, &mut c_ref, ldc);
            for i in 0..m {
                for j in 0..n {
                    let g = c_got[i * ldc + j];
                    let r = c_ref[i * ldc + j];
                    assert!(
                        (g - r).abs() <= 1e-4 * r.abs().max(1.0),
                        "tn ({m},{n},{k}) [{i},{j}]: got={g} ref={r}"
                    );
                }
            }
        }
        // Causal NaN isolation on 6x64 `sgemm_lower_nn`: poison row 20 of B with NaN,
        // verify rows 0..20 remain finite and match scalar reference.
        let (m, n) = (32usize, 128usize);
        let a: Vec<f32> = (0..m * m).map(|i| (((i * 17 + 5) % 53) as f32 - 26.0) * 0.05).collect();
        let mut b: Vec<f32> = (0..m * n).map(|i| (((i * 31 + 7) % 61) as f32 - 30.0) * 0.05).collect();
        b[20 * n..21 * n].fill(f32::NAN);
        let mut c = vec![0.0f32; m * n];
        sgemm_lower_nn(m, n, 1.0, &a, m, &b, n, 0.0, &mut c, n);
        for i in 0..20 {
            for j in 0..n {
                let mut expected = 0.0f32;
                for p in 0..=i {
                    expected = a[i * m + p].mul_add(b[p * n + j], expected);
                }
                let got = c[i * n + j];
                assert!(got.is_finite(), "causal NaN leaked into row {i} col {j}");
                assert!(
                    (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "lower_nn [{i},{j}]: got={got} expected={expected}"
                );
            }
        }
        // Scalar SGEMM paths (`sgemm_tn_scalar`, `sgemm_nn_scalar`, `sgemm_lower_nn`)
        // must scale after contraction (dot-then-scale, matching SIMD paths) so
        // `alpha * a` cannot overflow prematurely before multiplying `b`.
        let alpha = 2.0f32.powi(80);
        let a_huge = [2.0f32.powi(60)];
        let b_tiny = [2.0f32.powi(-60)];
        let mut c_scalar = [f32::NAN];
        sgemm_tn_scalar(1, 1, 1, alpha, &a_huge, 1, &b_tiny, 1, 0.0, &mut c_scalar, 1);
        assert!(c_scalar[0].is_finite(), "sgemm_tn_scalar overflowed: {}", c_scalar[0]);
        assert_eq!(c_scalar[0], alpha);

        let mut c_nn = [f32::NAN];
        sgemm_nn_scalar(1, 1, 1, alpha, &a_huge, 1, &b_tiny, 1, 0.0, &mut c_nn, 1);
        assert!(c_nn[0].is_finite(), "sgemm_nn_scalar overflowed: {}", c_nn[0]);
        assert_eq!(c_nn[0], alpha);

        let mut c_lower = [f32::NAN];
        sgemm_lower_nn(1, 1, alpha, &a_huge, 1, &b_tiny, 1, 0.0, &mut c_lower, 1);
        assert!(c_lower[0].is_finite(), "sgemm_lower_nn overflowed: {}", c_lower[0]);
        assert_eq!(c_lower[0], alpha);
    }
}
