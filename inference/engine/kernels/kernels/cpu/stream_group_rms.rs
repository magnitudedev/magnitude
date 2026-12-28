// stream_group_rms on CPU (contract and portable body in streams.seismic).
use lib::core::{activation, reduce};

#[inline(always)]
fn stream_group_rms<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let row = group[0] as usize;
    let (h, s) = (cx.dim_h() as usize, cx.dim_s() as usize);
    let norm = seismic::cpu::tensor::floats(shared, h);
    let mut inverses = unsafe { cx.result_1().span_mut([row, 0], s) };
    for stream in 0..s {
        cx.arg_norm().decode_row(stream, norm);
        let x = cx.arg_hidden().row([row, stream, 0]);
        let inv = reduce::rms_inverse(x, cx.arg_epsilon());
        inverses.set(stream, inv);
        let mut out = unsafe { cx.result_0().span_mut([row, stream * h], h) };
        for ((target, &value), &w) in out.iter_mut().zip(x).zip(&*norm) {
            target.set(activation::publish::<E::A>(value * inv * w));
        }
    }
}
