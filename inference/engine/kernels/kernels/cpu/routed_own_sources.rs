#[inline(always)]
fn routed_own_sources<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let k = cx.dim_k() as usize;
    let (e_start, e_end) = (cx.arg_e_start(), cx.arg_e_end());
    let routes = cx.arg_routes();
    let result = cx.result_0();
    for choice in 0..k {
        let e = routes.get([row, choice]);
        let record = if e >= e_start && e < e_end { e - e_start } else { -1 };
        // SAFETY: each work item owns one complete output row across SOURCE_RECORD (0) and SOURCE_SITE (1).
        unsafe {
            result.set([0, row, choice], record);
            result.set([1, row, choice], -1);
        }
    }
}
