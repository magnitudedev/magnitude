// message_gate_mix_norm on CPU (contract and portable body in attn_res.seismic):
// fused cross-pass message gate + RMSNorm to A, one work item per row.

#[inline(always)]
fn message_gate_mix_norm<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let row = group[0] as usize;
    let q = group[1] as usize;
    let qd = if cx.dim_qd() == 1 { 0 } else { q };
    let h = cx.dim_h() as usize;
    let k_dim = cx.dim_k() as usize;
    let ng = cx.dim_ng() as usize;
    let packed_gf = k_dim == 0 && cx.dim_fh() == 0;
    let norm_row = if ng == 1 { 0 } else { q };
    let eps = cx.arg_epsilon();
    let dest = cx.arg_dest().row([qd, row, 0]);
    let msg = cx.arg_msg().row([q, row, 0]);

    let buf = seismic::cpu::tensor::floats(shared, h * 2 + k_dim * 2);
    let (y_buf, rest) = buf.split_at_mut(h);
    let (norm_buf, gf_rest) = rest.split_at_mut(h);
    let mut sq = 0.0f32;
    if k_dim == 0 {
        let gain_row = cx.arg_gain().row([row, 0]);
        let (gain, forget) = if packed_gf {
            let base = q * 2 * h;
            (&gain_row[base..base + h], &gain_row[base + h..base + 2 * h])
        } else {
            (gain_row, cx.arg_forget().row([row, 0]))
        };
        for i in 0..h {
            let tf = 2.0 / (1.0 + (-2.0 * forget[i]).exp()) - 1.0;
            let tg = 2.0 / (1.0 + (-2.0 * gain[i]).exp()) - 1.0;
            let y = (1.0 - tf) * dest[i] + tg * msg[i];
            y_buf[i] = y;
            sq = y.mul_add(y, sq);
        }
    } else {
        let (low_buf, w_buf) = gf_rest.split_at_mut(k_dim);
        let low_row = cx.arg_low().row([row, 0]);
        seismic::cpu::tensor::widen_row::<E::A>(&low_row[q * k_dim..(q + 1) * k_dim], low_buf);
        let packed_w = cx.dim_wf() == 0;
        let w_gain = cx.arg_w_gain();
        let w_forget = if packed_w { w_gain } else { cx.arg_w_forget() };
        let wg_row0 = if packed_w { q * 2 * h } else { 0 };
        let wf_row0 = if packed_w { q * 2 * h + h } else { 0 };
        for i in 0..h {
            w_gain.decode_row(wg_row0 + i, w_buf);
            let mut g = 0.0f32;
            for k in 0..k_dim {
                g = low_buf[k].mul_add(w_buf[k], g);
            }
            w_forget.decode_row(wf_row0 + i, w_buf);
            let mut f = 0.0f32;
            for k in 0..k_dim {
                f = low_buf[k].mul_add(w_buf[k], f);
            }
            let tf = 2.0 / (1.0 + (-2.0 * f).exp()) - 1.0;
            let tg = 2.0 / (1.0 + (-2.0 * g).exp()) - 1.0;
            let y = (1.0 - tf) * dest[i] + tg * msg[i];
            y_buf[i] = y;
            sq = y.mul_add(y, sq);
        }
    }
    let inv = (sq / (h as f32) + eps).sqrt().recip();
    cx.arg_norm().decode_row(norm_row, norm_buf);

    // SAFETY: each work item writes its own `[q, row]` row.
    let mut out = unsafe { cx.result_0().row_mut([q, row, 0]) };
    for ((target, &y), &nw) in out.iter_mut().zip(y_buf.iter()).zip(norm_buf.iter()) {
        target.set((y * inv) * nw);
    }
}
