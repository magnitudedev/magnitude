// block_attn_res_mix_norm on CPU (contract and portable body in attn_res.seismic):
// fused depth-wise softmax mix over S F32 sources followed by RMSNorm to A.

#[inline(always)]
fn block_attn_res_mix_norm<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let m = cx.dim_m() as usize;
    let s_count = cx.dim_s() as usize;
    let h = cx.dim_h() as usize;
    let ng = cx.dim_ng() as usize;
    let item = group[0] as usize;
    let q = item / m;
    let row = item % m;
    let mix_eps = cx.arg_mix_epsilon();
    let scale = cx.arg_scale();
    let norm_v = cx.arg_normalize_values() != 0;
    let norm_eps = cx.arg_norm_epsilon();

    let sources = cx.arg_sources();
    let query = cx.arg_queries().row([q, 0]);
    let norm_row = if ng == 1 { 0 } else { q };
    let norm = cx.arg_norm();
    let buf = seismic::cpu::tensor::floats(shared, s_count * 2 + h * 2);
    let (inv, rest) = buf.split_at_mut(s_count);
    let (logits, rest) = rest.split_at_mut(s_count);
    let (y_buf, norm_buf) = rest.split_at_mut(h);

    let mut maximum = f32::NEG_INFINITY;
    for s in 0..s_count {
        let src = sources.row([s, row, 0]);
        let mut sq = 0.0f32;
        let mut dot = 0.0f32;
        for i in 0..h {
            let v = src[i];
            sq = v.mul_add(v, sq);
            dot = query[i].mul_add(v, dot);
        }
        let r = 1.0f32 / (sq / (h as f32) + mix_eps).sqrt();
        inv[s] = r;
        let l = dot * r * scale;
        logits[s] = l;
        if l > maximum {
            maximum = l;
        }
    }

    let mut total = 0.0f32;
    for s in 0..s_count {
        let e = (logits[s] - maximum).exp();
        logits[s] = e;
        total += e;
    }
    for s in 0..s_count {
        let w = logits[s] / total;
        logits[s] = if norm_v { w * inv[s] } else { w };
    }

    y_buf.fill(0.0);
    for s in 0..s_count {
        let coeff = logits[s];
        let src = sources.row([s, row, 0]);
        for (acc, &v) in y_buf.iter_mut().zip(src.iter()) {
            *acc = coeff.mul_add(v, *acc);
        }
    }
    let mut sq_out = 0.0f32;
    for &v in y_buf.iter() {
        sq_out = v.mul_add(v, sq_out);
    }
    let inv_out = (sq_out / (h as f32) + norm_eps).sqrt().recip();
    norm.decode_row(norm_row, norm_buf);

    // SAFETY: each work item owns its unique (q, row) output row.
    let mut out = unsafe { cx.result_0().row_mut([q, row, 0]) };
    for ((target, &y), &nw) in out.iter_mut().zip(y_buf.iter()).zip(norm_buf.iter()) {
        target.set((y * inv_out) * nw);
    }
}
