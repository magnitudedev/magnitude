// attention_output on CPU (contract and portable body in attention.seismic).
// The operator's form launch forms each row's Q gated heads as one F32 row
// of Q * W values (`rows`) and its Q8 blocks. `attention_output_rows` gives
// each work item ROWS output weight rows, which it projects against every
// operand row: result = the hidden row plus the projection (times the
// weight's second-level scale, where it has one) published to A, as the
// portable body adds it.

use lib::core::{activation, functions, rht};
use lib::projection::projection;

#[inline(always)]
fn attention_output_rht<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, k) = (cx.dim_m() as usize, (cx.dim_q() * cx.dim_w()) as usize);
    let row = group[0] as usize;
    // SAFETY: `form` (or the gated producer's `emits`) wrote `scratch_rows`
    // before this launch, and each work item owns its own row in `rht_rows`
    // and `rht_quantized`.
    let src = unsafe { cx.scratch_rows().slice::<f32>(4 * row * k, k) };
    let dst = unsafe { cx.scratch_rht_rows().slice_mut::<f32>(4 * row * k, k) };
    dst.copy_from_slice(src);
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_rht() as u32);
    if cx.param_int8() == 1 {
        let tiles = projection::tiled(m, &[&cx.arg_output_weight()]);
        unsafe { projection::quantize_columns(dst, row, m, 0, k, tiles, cx.scratch_rht_quantized(), 0) };
    }
}

#[inline(always)]
fn scatter_row<E: Elements>(
    cx: &Context<'_, E>,
    rows: &core::ops::Range<usize>,
    row: usize,
    projected: &[f32],
    output_scale: impl Fn(usize) -> f32,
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
            |column| publish(output_scale(rows.start + column) * projected[column]),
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
    let scale_arg = cx.arg_output_scale();
    let output_scale = functions::dense_scale(cx.dim_os(), |r| scale_arg.get([r]));
    let unrounded = cx.arg_unrounded() != 0;
    // SAFETY: the form launch (or the gated rows' producer) wrote every row before this launch,
    // and `attention_output_rht` wrote `scratch_rht_rows` / `scratch_rht_quantized` when RHT != 0.
    let staged = if cx.dim_rht() != 0 {
        unsafe { cx.scratch_rht_rows().slice::<f32>(0, m * k) }
    } else {
        unsafe { cx.scratch_rows().slice::<f32>(0, m * k) }
    };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        let buf = if cx.dim_rht() != 0 { cx.scratch_rht_quantized() } else { cx.scratch_quantized() };
        projection::quantized(buf, 0, m, k, projection::tiled(m, &[&cx.arg_output_weight()]))
    });
    projection::project_staged_arithmetic(
        &cx.arg_output_weight(),
        rows.clone(),
        staged,
        quantized,
        |row, projected| {
            if unrounded {
                scatter_row(cx, &rows, row, projected, |r| output_scale.at(r), |x| x);
            } else {
                scatter_row(cx, &rows, row, projected, |r| output_scale.at(r), activation::publish::<E::A>);
            }
        },
    );
}
