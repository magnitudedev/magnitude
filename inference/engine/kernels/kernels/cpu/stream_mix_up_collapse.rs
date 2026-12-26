// stream_mix_up_collapse on CPU (contract and portable body in streams.seismic).
use lib::core::activation;

#[inline(always)]
fn stream_mix_up_collapse<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let row = group[0] as usize;
    let (h, s) = (cx.dim_h() as usize, cx.dim_s() as usize);
    let f_s = s as f32;
    let norm = seismic::cpu::tensor::floats(shared, h);
    let gate_row = cx.arg_gate_sum().row([row, 0]);
    let inv_row = cx.arg_inverse().row([row, 0]);
    let mut out = unsafe { cx.result_0().span_mut([row, 0], h) };
    for target in out.iter_mut() {
        target.set(0.0);
    }
    for stream in 0..s {
        cx.arg_norm().decode_row(stream, norm);
        let x = cx.arg_hidden().row([row, stream, 0]);
        let inv = inv_row[stream];
        let g_slice = &gate_row[stream * h..(stream + 1) * h];
        for col in 0..h {
            let g = activation::sigmoid(g_slice[col]);
            let normalized = x[col] * inv * norm[col];
            let prev = out.get(col);
            out.set(col, prev + g * normalized / f_s);
        }
    }
}
