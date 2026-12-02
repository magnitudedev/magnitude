// routed_down_sited on CPU (contract and portable body in routed.seismic):
// work item (row, 0, 0) sums `routed_down_project`'s published projections in
// slot order with `weights` and adds `base` (and `site_output` when `FLIGHT > 0`
// and the step's site request was answered).

#[inline(always)]
fn routed_down_sited<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let (h, k) = (cx.dim_h() as usize, cx.dim_k() as usize);
    let published = cx.arg_published();
    let weights = cx.arg_weights();
    let flight = cx.dim_flight();
    let mut answered = false;
    let mut slot = 0usize;
    if flight > 0 && cx.dim_xs() > crate::constants::SOURCE_SITE {
        let sources = cx.arg_sources();
        let m = cx.dim_m() as usize;
        let mut any_sited = false;
        'scan: for r in 0..m {
            for c in 0..k {
                if sources.get([crate::constants::SOURCE_SITE as usize, r, c]) >= 0 {
                    any_sited = true;
                    break 'scan;
                }
            }
        }
        if any_sited {
            let step = cx.arg_step();
            let q = u64::from(step.get([crate::constants::STEP_LOW as usize]) as u32)
                | (u64::from(step.get([crate::constants::STEP_HIGH as usize]) as u32) << 32);
            slot = (q % flight) as usize;
            let site = cx.arg_site();
            let req_lo = site.get([slot, crate::constants::SLOT_REQUEST as usize]) as u32;
            let req_hi = site.get([slot, crate::constants::SLOT_REQUEST as usize + 1]) as u32;
            let ans_lo = site.get([slot, crate::constants::SLOT_ANSWER as usize]) as u32;
            let ans_hi = site.get([slot, crate::constants::SLOT_ANSWER as usize + 1]) as u32;
            let req = u64::from(req_lo) | (u64::from(req_hi) << 32);
            let ans = u64::from(ans_lo) | (u64::from(ans_hi) << 32);
            answered = req == q && ans == q;
        }
    }
    let (selected_bytes, row_bytes) = shared.split_at_mut(4 * h);
    let selected = seismic::cpu::tensor::floats(selected_bytes, h);
    let choice_row = seismic::cpu::tensor::floats(row_bytes, h);
    selected.fill(0.0);
    for choice in 0..k {
        published.decode_row(row * k + choice, choice_row);
        let w = weights.get([row, choice]);
        for (acc, &v) in selected.iter_mut().zip(choice_row.iter()) {
            *acc = w.mul_add(v, *acc);
        }
    }
    if answered {
        let site_output = cx.arg_site_output();
        for (col, acc) in selected.iter_mut().enumerate() {
            *acc += site_output.get([slot, row, col]);
        }
    }
    let base = cx.arg_base().span([row, 0], h);
    // SAFETY: each work item writes its own row.
    let mut out = unsafe { cx.result_0().span_mut([row, 0], h) };
    for ((target, b), &sel) in out.iter_mut().zip(base).zip(selected.iter()) {
        target.set(b + sel);
    }
}
