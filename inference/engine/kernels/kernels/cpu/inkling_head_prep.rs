// inkling_head_prep on CPU (contract and portable body in attn_res.seismic):
// fused Q head_l2_clip, K head_l2_clip (tau=1), V unweighted per-head RMSNorm,
// and optional R head_l2_clip.

#[inline(always)]
fn inkling_head_prep<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let hq = cx.dim_hq() as usize;
    let hk = cx.dim_hk() as usize;
    let hv = cx.dim_hv() as usize;
    let hr = cx.dim_hr() as usize;
    let w = cx.dim_w() as usize;
    let dr = cx.dim_dr() as usize;
    let sq_dim = cx.dim_sq() as usize;
    let sk_dim = cx.dim_sk() as usize;
    let sr_dim = cx.dim_sr() as usize;

    let q_threshold = cx.arg_q_threshold();
    let q_eps = cx.arg_q_epsilon();
    let k_threshold = cx.arg_k_threshold();
    let k_eps = cx.arg_k_epsilon();
    let v_eps = cx.arg_v_epsilon();
    let r_threshold = cx.arg_r_threshold();
    let r_eps = cx.arg_r_epsilon();
    let log_floor = cx.arg_log_floor();
    let log_alpha = cx.arg_log_alpha();

    let tau = if log_alpha != 0.0 {
        let pos = cx.arg_coordinates().get([row, 0]) as f32;
        let ratio = (pos + 1.0) / log_floor;
        1.0 + log_alpha * ratio.max(1.0).ln()
    } else {
        1.0
    };

    let buf_w = seismic::cpu::tensor::floats(shared, w);

    // Q head_l2_clip
    let q_scale = cx.arg_q_scale();
    for head in 0..hq {
        cx.arg_q().decode_row(row * hq + head, buf_w);
        let scale_row = if sq_dim > 1 { head } else { 0 };
        let mut sq = 0.0f32;
        for c in 0..w {
            let mut v = buf_w[c];
            if sq_dim > 0 {
                v *= q_scale.get([scale_row, c]);
                buf_w[c] = v;
            }
            sq = v.mul_add(v, sq);
        }
        let clip = (q_threshold / (sq.sqrt() + q_eps)).min(1.0);
        let factor = clip * tau;
        // SAFETY: each work item owns its unique `row` slice of result_0.
        let mut out = unsafe { cx.result_0().row_mut([row, head, 0]) };
        for (target, &v) in out.iter_mut().zip(buf_w.iter()) {
            target.set(v * factor);
        }
    }

    // K head_l2_clip (tau = 1.0)
    let k_scale = cx.arg_k_scale();
    for head in 0..hk {
        cx.arg_k().decode_row(row * hk + head, buf_w);
        let scale_row = if sk_dim > 1 { head } else { 0 };
        let mut sq = 0.0f32;
        for c in 0..w {
            let mut v = buf_w[c];
            if sk_dim > 0 {
                v *= k_scale.get([scale_row, c]);
                buf_w[c] = v;
            }
            sq = v.mul_add(v, sq);
        }
        let clip = (k_threshold / (sq.sqrt() + k_eps)).min(1.0);
        // SAFETY: each work item owns its unique `row` slice of result_1.
        let mut out = unsafe { cx.result_1().row_mut([row, head, 0]) };
        for (target, &v) in out.iter_mut().zip(buf_w.iter()) {
            target.set(v * clip);
        }
    }

    // V unweighted per-head RMSNorm
    for head in 0..hv {
        cx.arg_v().decode_row(row * hv + head, buf_w);
        let mut sq = 0.0f32;
        for &v in buf_w.iter() {
            sq = v.mul_add(v, sq);
        }
        let inv = 1.0 / (sq / (w as f32) + v_eps).sqrt();
        // SAFETY: each work item owns its unique `row` slice of result_2.
        let mut out = unsafe { cx.result_2().row_mut([row, head, 0]) };
        for (target, &v) in out.iter_mut().zip(buf_w.iter()) {
            target.set(v * inv);
        }
    }

    // R head_l2_clip (when HR > 0)
    if hr > 0 && dr > 0 {
        let buf_dr = seismic::cpu::tensor::floats(shared, dr);
        let r_scale = cx.arg_r_scale();
        for head in 0..hr {
            cx.arg_r().decode_row(row * hr + head, buf_dr);
            let scale_row = if sr_dim > 1 { head } else { 0 };
            let mut sq = 0.0f32;
            for d in 0..dr {
                let mut v = buf_dr[d];
                if sr_dim > 0 {
                    v *= r_scale.get([scale_row, d]);
                    buf_dr[d] = v;
                }
                sq = v.mul_add(v, sq);
            }
            let clip = (r_threshold / (sq.sqrt() + r_eps)).min(1.0);
            let factor = clip * tau;
            // SAFETY: each work item owns its unique `row` slice of result_3.
            let mut out = unsafe { cx.result_3().row_mut([row, head, 0]) };
            for (target, &v) in out.iter_mut().zip(buf_dr.iter()) {
                target.set(v * factor);
            }
        }
    }
}
