// gated_delta_splice_ab on CPU (contract and portable body in recurrent.seismic).

#[inline(always)]
fn gated_delta_splice_ab<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let nv = cx.dim_nv() as usize;
    let base = cx.dim_p() as usize - 2 * nv;
    let alpha = cx.arg_alpha();
    let beta = cx.arg_beta();
    let mut out = unsafe { cx.arg_projection().span_mut([row, base], 2 * nv) };
    for col in 0..nv {
        out.set(col, alpha.get([row, col]));
        out.set(nv + col, beta.get([row, col]));
    }
}
