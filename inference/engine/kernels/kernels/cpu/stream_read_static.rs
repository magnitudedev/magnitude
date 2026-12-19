// stream_read_static on CPU (contract and portable body in streams.seismic):
// one work item per row, summing its streams in stream order by the static
// `read` weights (and optional `read2` when `D == 1`), and copying `write` and
// `mix` into the row's join buffer when `W == 1`.

use lib::core::functions;

#[inline(always)]
fn stream_read_static<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let (hidden, s) = (cx.arg_hidden(), cx.dim_s() as usize);
    let read = cx.arg_read();
    let stream = |stream| hidden.row([row, stream, 0]);
    // SAFETY: each work item writes its own row of result_0 (and result_2 when D == 1).
    let mut out = unsafe { cx.result_0().row_mut([row, 0]) };
    if cx.dim_d() == 1 {
        let read2 = cx.arg_read2();
        let mut out2 = unsafe { cx.result_2().row_mut([row, 0]) };
        let h = cx.dim_h() as usize;
        const TILE: usize = 64;
        out.compute(|o1| {
            out2.compute(|o2| {
                let mut offset = 0;
                while offset < h {
                    let len = (h - offset).min(TILE);
                    let mut a1 = [0.0f32; TILE];
                    let mut a2 = [0.0f32; TILE];
                    for st in 0..s {
                        let w1 = read.get([st]);
                        let w2 = read2.get([st]);
                        let src = &stream(st)[offset..offset + len];
                        for i in 0..len {
                            let v = src[i];
                            a1[i] += w1 * v;
                            a2[i] += w2 * v;
                        }
                    }
                    o1[offset..offset + len].copy_from_slice(&a1[..len]);
                    o2[offset..offset + len].copy_from_slice(&a2[..len]);
                    offset += len;
                }
            });
        });
    } else {
        functions::collapse(s, |index| read.get([index]), stream, out);
    }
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
