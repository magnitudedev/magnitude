// stream_mix_up on CPU (contract and portable body in streams.seismic).
// The low-rank rows are the projection's operand, formed by the operator's
// form launch (F32, and their Q8 blocks under the INT8 form).
// `stream_mix_up_rows` gives each work item ROWS output columns across all S
// streams in order, accumulating `sigmoid(v) * x[j] * inverse[s] * norm[j] / S`
// directly into the collapsed [M, H] F32 output.

use lib::core::{activation, functions, rht};
use lib::projection::projection;

#[inline(always)]
fn stream_mix_up_input<E: Elements>(cx: &Context<'_, E>, row: usize, out: &mut [f32], _shared: &mut [u8]) {
    projection::flat_values(&cx.arg_low(), row, out.len(), 0..out.len(), out);
    rht::transform_row_mode_published::<E::A>(out, cx.dim_rht() as u32);
}

#[inline(always)]
fn stream_mix_up_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    shared: &mut [u8],
) {
    let (m, h, s, r) = (
        cx.dim_m() as usize,
        cx.dim_h() as usize,
        cx.dim_s() as usize,
        cx.dim_lr() as usize,
    );
    let streams = s as f32;
    let rows = projection::item_rows(group[0], cx.param_rows(), h);
    let mut norm = [0.0f32; projection::MAX_ROWS];
    let norm = &mut norm[..rows.len()];
    let decoded = seismic::cpu::tensor::floats(shared, h);
    let (up, result) = (cx.arg_up_weight(), cx.result_0());
    // SAFETY: the form launch (or the low rows' producer) wrote every row
    // before this launch.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * r) };
    let quantized = (cx.param_int8() == 1)
        .then(|| unsafe { projection::quantized(cx.scratch_quantized(), 0, m, r, projection::tiled(m, &[&up])) });
    let (first, view) = cx.arg_norm().columns(rows.clone());
    let decoded = &mut decoded[..view.k()];
    let up_scale_arg = cx.arg_up_scale();
    let up_scale = functions::dense_scale(cx.dim_us(), |idx| up_scale_arg.get([idx]));
    for stream in 0..s {
        view.decode_row(stream, decoded);
        norm.copy_from_slice(&decoded[rows.start - first..rows.end - first]);
        let stream_rows = stream * h + rows.start..stream * h + rows.end;
        projection::project_staged_arithmetic(&up, stream_rows, staged, quantized, |row, projected| {
            let inverse = cx.arg_inverse().get([row, stream]);
            // SAFETY: each work item writes its own `rows` columns of every row.
            let mut out = unsafe { result.span_mut([row, rows.start], rows.len()) };
            for (offset, (v, n)) in projected.iter().zip(norm.iter()).enumerate() {
                let col = rows.start + offset;
                let normalized = cx.arg_hidden().get([row, stream, col]) * inverse * n;
                let term = activation::sigmoid(*v * up_scale.at(stream * h + col)) * normalized / streams;
                let prev = if stream == 0 { 0.0f32 } else { out.get(offset) };
                out.set(offset, prev + term);
            }
        });
    }
}
