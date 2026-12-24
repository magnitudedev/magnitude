// glu_rows on CPU (contract and portable body in feed_forward.seismic).
use lib::core::functions;

#[inline(always)]
fn glu_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let f = cx.dim_f() as usize;
    let function = cx.arg_activation();
    let limit = cx.arg_limit();
    let gate = cx.arg_gate();
    let up = cx.arg_up();
    let mut out = unsafe { cx.result_0().span_mut([row, 0], f) };
    for col in 0..f {
        let g = gate.get([row, col]);
        let u = up.get([row, col]);
        out.set(col, functions::clamped_glu::<E::A>(function, limit, g, u));
    }
}
