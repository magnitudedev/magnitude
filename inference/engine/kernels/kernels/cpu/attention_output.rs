// attention_output on CPU (contract and portable body in attention.seismic).
// The operator's form launch forms each row's Q gated heads as one F32 row
// of Q * W values (`rows`) and its Q8 blocks. `attention_output_rows` gives
// each work item ROWS output weight rows, which it projects against every
// operand row: result = the hidden row plus the projection (times the
// weight's second-level scale, where it has one) published to A, as the
// portable body adds it.

use lib::core::{activation, functions};
use lib::projection::projection;

#[inline(always)]
fn scatter_row<E: Elements>(
    cx: &Context<'_, E>,
    rows: &core::ops::Range<usize>,
    row: usize,
    projected: &[f32],
    output_scale: f32,
    publish: impl Fn(f32) -> f32,
) {
    let d = cx.dim_d() as usize;
    let (streams, inject_width) = (cx.dim_sn() as usize, cx.dim_in() as usize);
    let (hidden, result, inject) = (cx.arg_hidden(), cx.result_0(), cx.arg_inject());
    // `scatter` of the projection into each stream.
    for stream in 0..streams {
        // SAFETY: each work item writes its own columns of every row.
        let out = unsafe { result.span_mut([row, stream * d + rows.start], rows.len()) };
        functions::scatter(
            streams,
            inject_width,
            stream,
            |column| publish(output_scale * projected[column]),
            |at| inject.get([row, at]),
            |from| hidden.span([row, from * d + rows.start], rows.len()),
            out,
        );
    }
}

#[inline(always)]
fn attention_output_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, d, k) = (
        cx.dim_m() as usize,
        cx.dim_d() as usize,
        (cx.dim_q() * cx.dim_w()) as usize,
    );
    let rows = projection::item_rows(group[0], cx.param_rows(), d);
    let output_scale = if cx.dim_os() == 0 { 1.0 } else { cx.arg_output_scale().get([0]) };
    let unrounded = cx.arg_unrounded() != 0;
    // SAFETY: the form launch (or the gated rows' producer) wrote every row before this launch.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * k) };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        projection::quantized(cx.scratch_quantized(), 0, m, k, projection::tiled(m, &[&cx.arg_output_weight()]))
    });
    projection::project_staged_arithmetic(
        &cx.arg_output_weight(),
        rows.clone(),
        staged,
        quantized,
        |row, projected| {
            if unrounded {
                scatter_row(cx, &rows, row, projected, output_scale, |x| x);
            } else {
                scatter_row(cx, &rows, row, projected, output_scale, activation::publish::<E::A>);
            }
        },
    );
}
