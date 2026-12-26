// stream_mix_activate on CPU (contract and portable body in streams.seismic).
use lib::core::activation;

#[inline(always)]
fn stream_mix_activate<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let (lr, cs) = (cx.dim_lr() as usize, cx.dim_cs() as usize);
    let streams = cx.arg_streams();
    let low_sum = cx.arg_low_sum().row([row, 0]);
    let mut low_out = unsafe { cx.result_0().span_mut([row, 0], lr) };
    for (target, &v) in low_out.iter_mut().zip(low_sum) {
        target.set(activation::publish::<E::A>(activation::silu(v / streams)));
    }
    if cs > 0 {
        let inj_sum = cx.arg_inject_sum().row([row, 0]);
        let mut inj_out = unsafe { cx.result_1().span_mut([row, 0], cs) };
        for (target, &v) in inj_out.iter_mut().zip(inj_sum) {
            target.set(2.0 * activation::sigmoid(v / streams));
        }
    }
}
