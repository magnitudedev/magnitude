// stream_read_static on CPU (contract and portable body in streams.seismic):
// one work item per row, summing its streams in stream order by the static
// `read` weights, and copying `write` and `mix` into the row's join buffer
// when `W == 1`.

use lib::core::functions;

#[inline(always)]
fn stream_read_static<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let (hidden, s) = (cx.arg_hidden(), cx.dim_s() as usize);
    let read = cx.arg_read();
    let stream = |stream| hidden.row([row, stream, 0]);
    // SAFETY: each work item writes its own row of result_0.
    let out = unsafe { cx.result_0().row_mut([row, 0]) };
    functions::collapse(s, |index| read.get([index]), stream, out);
    if cx.dim_w() == 1 {
        let write = cx.arg_write();
        let mix = cx.arg_mix();
        // SAFETY: each work item writes its own row of result_1.
        let mut join = unsafe { cx.result_1().row_mut([row, 0]) };
        join.compute(|join| {
            for stream in 0..s {
                join[stream] = write.get([stream]);
            }
            for source in 0..s {
                for target in 0..s {
                    join[s + source * s + target] = mix.get([source, target]);
                }
            }
        });
    }
}
