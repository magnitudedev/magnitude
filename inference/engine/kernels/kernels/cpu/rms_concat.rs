// rms_concat on CPU (contract and portable body in attn_res.seismic):
// one work item per row, writing `[RMS(a, eps) || RMS(b, eps)]` in A.

use lib::core::reduce;

#[inline(always)]
fn rms_concat<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let qa_dim = cx.dim_qa() as usize;
    let q_dim = cx.dim_q() as usize;
    let h = cx.dim_h() as usize;
    let eps = cx.arg_epsilon();
    // SAFETY: each work item writes its own row.
    let mut out = unsafe { cx.result_0().row_mut([row, 0]) };
    let mut out_iter = out.iter_mut();
    for q in 0..q_dim {
        let qa = if qa_dim == 1 { 0 } else { q };
        let a = cx.arg_a().row([qa, row, 0]);
        let b = cx.arg_b().row([q, row, 0]);
        let inv_a = reduce::rms_inverse(a, eps);
        let inv_b = reduce::rms_inverse(b, eps);
        for &va in &a[..h] {
            out_iter.next().unwrap().set(va * inv_a);
        }
        for &vb in &b[..h] {
            out_iter.next().unwrap().set(vb * inv_b);
        }
    }
}
