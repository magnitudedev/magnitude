// dense_expand on CPU (contract and portable body in feed_forward.seismic).
// The operator's form launch forms the RMS-normalized residual row of each
// output row (rounded to A) as F32 (`rows`) and its Q8 blocks.
// `dense_expand_rows` gives each work item ROWS gate and up weight rows, which
// it projects against every normalized row and combines as the portable body
// publishes: the `glu` of gate and up, `act` by the `activation` code.

use lib::core::{activation, functions};
use lib::projection::projection;

#[inline(always)]
fn dense_expand_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (o, h, f) = (
        cx.dim_o() as usize,
        cx.dim_h() as usize,
        cx.dim_f() as usize,
    );
    let step = (cx.param_rows() + (cx.param_rows() / 2) * cx.param_bf16_tiles()).min(projection::MAX_ROWS as u64);
    let rows = projection::item_rows(group[0], step, f);
    let (gate_weight, up_weight, result) =
        (cx.arg_gate_weight(), cx.arg_up_weight(), cx.result_0());
    let (function, limit) = (cx.arg_activation(), functions::glu_limit(cx.dim_lb()));
    let (gate_scale_arg, up_scale_arg) = (cx.arg_gate_scale(), cx.arg_up_scale());
    let gate_scale = functions::dense_scale(cx.dim_gs(), |r| gate_scale_arg.get([r]));
    let up_scale = functions::dense_scale(cx.dim_us(), |r| up_scale_arg.get([r]));
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch.
    let normalized = unsafe { cx.scratch_rows().slice::<f32>(0, o * h) };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        projection::quantized(cx.scratch_quantized(), 0, o, h, projection::tiled(o, &[&cx.arg_gate_weight(), &cx.arg_up_weight()]))
    });
    let mut buf = [0.0f32; projection::MAX_ROWS];
    projection::project_pair_staged_arithmetic(
        (&gate_weight, rows.start),
        (&up_weight, rows.start),
        rows.len(),
        normalized,
        quantized,
        |row, gate, up| {
            let out_slice = &mut buf[..rows.len()];
            functions::glu_slice_scaled::<E::A>(function, limit, rows.start, gate_scale, up_scale, gate, up, out_slice);
            // SAFETY: each work item writes its own columns of every row.
            let out = unsafe { result.span_mut([row, rows.start], rows.len()) };
            activation::store::<E::A>(out_slice, out);
        },
    );
}
