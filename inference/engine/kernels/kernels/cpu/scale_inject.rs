// scale_inject on CPU (contract and portable body in streams.seismic).
use lib::core::activation;

#[inline(always)]
fn scale_inject<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let s = cx.dim_s() as usize;
    let gate = activation::sigmoid(cx.arg_logit().get([row, 0]));
    let mut out = unsafe { cx.result_0().span_mut([row, 0], s) };
    if cx.arg_use_inject() == 0 {
        for target in out.iter_mut() {
            target.set(gate);
        }
    } else {
        let inj = cx.arg_inject().row([row, 0]);
        for (target, &v) in out.iter_mut().zip(inj) {
            target.set(v * gate);
        }
    }
}
