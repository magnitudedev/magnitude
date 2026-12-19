// routed_expert_norm on CPU (contract and portable body in routed.seismic):
// work item (t, b, 0) normalizes `rows[b, t]` in F32 and scales by `norm[e]`
// where `e = experts[b]`; out-of-range `e` writes zeros without reading `norm`.

use lib::core::reduce;
use lib::routed::routed;

#[inline(always)]
fn routed_expert_norm<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let t = group[0] as usize;
    let b = group[1] as usize;
    let used_blocks = cx.arg_used().get([0]);
    if used_blocks <= 0 || b >= used_blocks as usize {
        return;
    }
    let h = cx.dim_h() as usize;
    let e = cx.arg_experts().get([b]);
    if cx.dim_x() > 0 {
        if e < 0 || e as u64 >= cx.dim_x() {
            return;
        }
        let (map, step) = (cx.arg_map(), cx.arg_step());
        if routed::held(|w| map.get([e as usize, w]), |w| step.get([w])) == -1 {
            return;
        }
    }
    // SAFETY: each work item writes its own (b, t) row.
    let mut out = unsafe { cx.arg_result().row_mut([b, t, 0]) };
    if e < 0 || e as u64 >= cx.dim_e() {
        for target in out.iter_mut() {
            target.set(0.0);
        }
        return;
    }
    let (row_bytes, norm_bytes) = shared.split_at_mut(4 * h);
    let row = seismic::cpu::tensor::floats(row_bytes, h);
    let norm = seismic::cpu::tensor::floats(norm_bytes, h);
    seismic::cpu::tensor::widen_row::<E::A>(cx.arg_rows().span([b, t, 0], h), row);
    cx.arg_norm().decode_row(e as usize, norm);
    let inverse = reduce::rms_inverse(row, cx.arg_epsilon());
    for ((target, &v), &n) in out.iter_mut().zip(row.iter()).zip(norm.iter()) {
        target.set(v * inverse * n);
    }
}
