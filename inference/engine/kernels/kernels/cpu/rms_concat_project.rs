// rms_concat_project on CPU (contract and portable body in attn_res.seismic):
// one work item per row, writing `[RMS(a, eps) || RMS(b, eps)] @ W^T` in A.

use lib::core::reduce;

#[inline(always)]
fn rms_concat_project<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let qa_dim = cx.dim_qa() as usize;
    let q_dim = cx.dim_q() as usize;
    let h = cx.dim_h() as usize;
    let r_dim = cx.dim_r() as usize;
    let eps = cx.arg_epsilon();
    let buf = seismic::cpu::tensor::floats(shared, 4 * h);
    let (na_buf, rest) = buf.split_at_mut(h);
    let (nb_buf, w_buf) = rest.split_at_mut(h);
    let weight = cx.arg_weight();
    // SAFETY: each work item writes its own row.
    let mut out = unsafe { cx.result_0().row_mut([row, 0]) };
    let mut out_iter = out.iter_mut();
    for q in 0..q_dim {
        let qa = if qa_dim == 1 { 0 } else { q };
        let a = cx.arg_a().row([qa, row, 0]);
        let b = cx.arg_b().row([q, row, 0]);
        let inv_a = reduce::rms_inverse(a, eps);
        let inv_b = reduce::rms_inverse(b, eps);
        for i in 0..h {
            na_buf[i] = E::A::round(a[i] * inv_a);
            nb_buf[i] = E::A::round(b[i] * inv_b);
        }
        for r in 0..r_dim {
            weight.decode_row(q * r_dim + r, w_buf);
            let mut acc = 0.0f32;
            for i in 0..h {
                acc = na_buf[i].mul_add(w_buf[i], acc);
                acc = nb_buf[i].mul_add(w_buf[h + i], acc);
            }
            out_iter.next().unwrap().set(acc);
        }
    }
}
