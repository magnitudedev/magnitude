// message_gate_mix on CPU (contract and portable body in attn_res.seismic):
// `(1 - tanh(forget)) * dest + tanh(gain) * msg` in F32.

#[inline(always)]
fn message_gate_mix<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let h_dim = cx.dim_h() as usize;
    let k_dim = cx.dim_k() as usize;
    let dest = cx.arg_dest().row([row, 0]);
    let msg = cx.arg_msg().row([row, 0]);
    // SAFETY: each work item writes its own row.
    let mut out = unsafe { cx.result_0().row_mut([row, 0]) };
    if k_dim == 0 {
        let gain = cx.arg_gain().row([row, 0]);
        let forget = cx.arg_forget().row([row, 0]);
        for ((((target, &d), &m), &g), &f) in out.iter_mut().zip(dest).zip(msg).zip(gain).zip(forget) {
            let tf = 2.0 / (1.0 + (-2.0 * f).exp()) - 1.0;
            let tg = 2.0 / (1.0 + (-2.0 * g).exp()) - 1.0;
            target.set((1.0 - tf) * d + tg * m);
        }
        return;
    }
    let buf = seismic::cpu::tensor::floats(shared, k_dim * 2);
    let (low_buf, w_buf) = buf.split_at_mut(k_dim);
    cx.arg_low().decode_row(row, low_buf);
    let w_gain = cx.arg_w_gain();
    let w_forget = cx.arg_w_forget();
    let _ = h_dim;
    for (h, ((target, &d), &m)) in out.iter_mut().zip(dest).zip(msg).enumerate() {
        w_gain.decode_row(h, w_buf);
        let mut g = 0.0f32;
        for k in 0..k_dim {
            g = low_buf[k].mul_add(w_buf[k], g);
        }
        w_forget.decode_row(h, w_buf);
        let mut f = 0.0f32;
        for k in 0..k_dim {
            f = low_buf[k].mul_add(w_buf[k], f);
        }
        let tf = 2.0 / (1.0 + (-2.0 * f).exp()) - 1.0;
        let tg = 2.0 / (1.0 + (-2.0 * g).exp()) - 1.0;
        target.set((1.0 - tf) * d + tg * m);
    }
}
