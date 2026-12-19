// routed_down_norm_combine on CPU (contract and portable body in routed.seismic):
// Two-launch fused norm-aware unsited combine with tiny `[M, K]` `inv_rms` scratch
// and zero per-worker shared buffer:
// 1. `routed_down_norm_combine_rms`: work item `(k, m, 0)` computes
//    `inv_rms[m * K + k] = (e >= 0 && e < E) ? 1 / sqrt(sum_sq / H + epsilon) : 0.0`.
// 2. `routed_down_norm_combine_sum`: work item `(tile, m, 0)` over 256 channels
//    accumulates `weights[m, k] * A(published[m, k, h] * inv_rms[m * K + k] * norm[e, h])`
//    in choice order, adds `base[m, h]`, and writes `result[m, h]`.

use lib::core::reduce;

const TILE: usize = 256;

#[inline(always)]
fn routed_down_norm_combine_rms<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let choice = group[0] as usize;
    let row = group[1] as usize;
    let k = cx.dim_k() as usize;
    let slot = row * k + choice;
    let e = cx.arg_routes().get([row, choice]);
    // SAFETY: each work item owns its unique (row, choice) slot in `inv_rms`.
    let inv_rms = unsafe { cx.scratch_inv_rms().slice_mut::<f32>(slot * 4, 1) };
    if e < 0 || e as u64 >= cx.dim_e() {
        inv_rms[0] = 0.0;
        return;
    }
    let h = cx.dim_h() as usize;
    let published = cx.arg_published();
    let mut sum_sq = 0.0f32;
    let mut buf = [0.0f32; TILE];
    let mut col = 0usize;
    while col < h {
        let len = (h - col).min(TILE);
        let chunk = &mut buf[..len];
        seismic::cpu::tensor::widen_row::<E::A>(published.span([row, choice, col], len), chunk);
        sum_sq += reduce::sum_squares(chunk);
        col += len;
    }
    inv_rms[0] = 1.0 / (sum_sq / h as f32 + cx.arg_epsilon()).sqrt();
}

#[inline(always)]
fn routed_down_norm_combine_sum<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let start = group[0] as usize * TILE;
    let h = cx.dim_h() as usize;
    if start >= h {
        return;
    }
    let end = (start + TILE).min(h);
    let len = end - start;
    let row = group[1] as usize;
    let k = cx.dim_k() as usize;
    let num_experts = cx.dim_e();
    let routes = cx.arg_routes();
    let weights = cx.arg_weights();
    let published = cx.arg_published();
    let norm = cx.arg_norm();
    // SAFETY: `routed_down_norm_combine_rms` wrote every (row, choice) slot before this launch.
    let inv_rms = unsafe { cx.scratch_inv_rms().slice::<f32>(row * k * 4, k) };

    let mut sum = [0.0f32; TILE];
    let mut pub_buf = [0.0f32; TILE];
    let mut norm_buf = [0.0f32; TILE * 2];
    let sum = &mut sum[..len];
    let pub_chunk = &mut pub_buf[..len];

    for choice in 0..k {
        let e = routes.get([row, choice]);
        if e < 0 || e as u64 >= num_experts {
            continue;
        }
        let w = weights.get([row, choice]);
        let inv = inv_rms[choice];
        seismic::cpu::tensor::widen_row::<E::A>(published.span([row, choice, start], len), pub_chunk);
        let (first, view) = norm.columns(start..end);
        let decoded = &mut norm_buf[..view.k()];
        view.decode_row(e as usize, decoded);
        let norm_chunk = &decoded[start - first..end - first];
        for ((acc, &p), &n) in sum.iter_mut().zip(pub_chunk.iter()).zip(norm_chunk.iter()) {
            let normed = E::A::round(p * inv * n);
            *acc = w.mul_add(normed, *acc);
        }
    }

    let base = cx.arg_base().span([row, start], len);
    // SAFETY: each work item writes its own disjoint [start..end] tile of `row`.
    let mut out = unsafe { cx.result_0().span_mut([row, start], len) };
    for ((target, &b), &sel) in out.iter_mut().zip(base).zip(sum.iter()) {
        target.set(b + sel);
    }
}
