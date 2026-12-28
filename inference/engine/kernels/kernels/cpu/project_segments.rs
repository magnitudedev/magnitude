// project_segments on CPU (contract and portable body in dense.seismic).
// The operator's form launch forms each source row as F32 (`rows`, and its Q8
// blocks for the INT8 variant). `project_segments_rows` enumerates the active
// segments in order, ROWS weight rows per work item, projecting each against
// every staged row, scaling by its weight's second-level scale where present,
// and publishing into its own result tensor in Y.

use lib::projection::projection;

#[inline(always)]
fn project_segments_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, k) = (cx.dim_m() as usize, cx.dim_k() as usize);
    let segments = [
        cx.dim_n0() as usize,
        cx.dim_n1() as usize,
        cx.dim_n2() as usize,
        cx.dim_n3() as usize,
    ];
    let (segment, rows) = projection::segment_rows(group[0], cx.param_rows(), &segments);
    let weight = [cx.arg_w0(), cx.arg_w1(), cx.arg_w2(), cx.arg_w3()][segment];
    let scale_at = |r: usize| match segment {
        0 if cx.dim_ws0() > 1 => cx.arg_w0_scale().get([r]),
        0 if cx.dim_ws0() == 1 => cx.arg_w0_scale().get([0]),
        1 if cx.dim_ws1() > 1 => cx.arg_w1_scale().get([r]),
        1 if cx.dim_ws1() == 1 => cx.arg_w1_scale().get([0]),
        2 if cx.dim_ws2() > 1 => cx.arg_w2_scale().get([r]),
        2 if cx.dim_ws2() == 1 => cx.arg_w2_scale().get([0]),
        3 if cx.dim_ws3() > 1 => cx.arg_w3_scale().get([r]),
        3 if cx.dim_ws3() == 1 => cx.arg_w3_scale().get([0]),
        _ => 1.0,
    };
    let result = [cx.result_0(), cx.result_1(), cx.result_2(), cx.result_3()][segment];
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * k) };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        projection::quantized(
            cx.scratch_quantized(),
            0,
            m,
            k,
            projection::tiled(m, &[&cx.arg_w0(), &cx.arg_w1(), &cx.arg_w2(), &cx.arg_w3()]),
        )
    });
    projection::project_staged_arithmetic(&weight, rows.clone(), staged, quantized, |row, projected| {
        // SAFETY: each work item writes its own columns of every row of its segment's result.
        let mut out = unsafe { result.span_mut([row, rows.start], rows.len()) };
        for (i, (target, projected)) in out.iter_mut().zip(projected).enumerate() {
            target.set(scale_at(rows.start + i) * *projected);
        }
    });
}
