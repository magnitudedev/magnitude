#[inline(always)]
fn routed_own_routes<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let k = cx.dim_k() as usize;
    let (e_start, e_end, rebase) = (cx.arg_e_start(), cx.arg_e_end(), cx.arg_rebase());
    let routes = cx.arg_routes();
    let result = cx.result_0();
    for choice in 0..k {
        let e = routes.get([row, choice]);
        let value = if e >= e_start && e < e_end {
            if rebase != 0 { e - e_start } else { e }
        } else {
            -1
        };
        // SAFETY: each work item owns one complete output row.
        unsafe {
            result.set([row, choice], value);
        }
    }
}
