// delta_product_project on CPU (contract and portable body in
// recurrent.seismic). The operator's form launch forms each row's
// RMS-normalized hidden row (rounded to A) as F32 (`rows`) and its Q8 blocks.
// `delta_product_project_rows` enumerates the segments qkv | z | alpha | beta
// in order, projecting each against every normalized row and publishing in A
// at its segment's columns of the projection row.

use lib::core::activation;
use lib::projection::projection;

#[inline(always)]
fn delta_product_project_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, h) = (cx.dim_m() as usize, cx.dim_h() as usize);
    let (nk, nv, dk, dv, p) = (
        cx.dim_nk() as usize,
        cx.dim_nv() as usize,
        cx.dim_dk() as usize,
        cx.dim_dv() as usize,
        cx.dim_p() as usize,
    );
    let qkv_cols = (1 + p) * nk * dk + p * nv * dv;
    let gate_cols = nv * dv;
    let alpha_cols = nv;
    let beta_cols = p * nv;
    let totals = [qkv_cols, gate_cols, alpha_cols, beta_cols];
    let step = (cx.param_rows() + (cx.param_rows() / 2) * cx.param_bf16_tiles()).min(projection::MAX_ROWS as u64);
    // Schedule alpha/beta first (LPT) so exact-F32 GEMMs overlap with quantized qkv/gate.
    let item = (cx.groups()[0] - 1) - group[0];
    let (segment, rows) = projection::segment_rows(item, step, &totals);
    let result = cx.result_0();
    // SAFETY: the form launch (or the hidden rows' producer) wrote every row before this launch.
    let normalized = unsafe { cx.scratch_rows().slice::<f32>(0, m * h) };
    // Alpha and beta project exactly under either arithmetic: they set the
    // recurrence's decay and write strength where rounding compounds over the
    // sequence.
    let quantized = (cx.param_int8() == 1 && segment < 2).then(|| unsafe {
        projection::quantized(
            cx.scratch_quantized(),
            0,
            m,
            h,
            projection::tiled(m, &[&cx.arg_qkv_weight(), &cx.arg_gate_weight()]),
        )
    });
    match segment {
        0 => {
            let weights = cx.arg_qkv_weight();
            let column = rows.start;
            projection::project_staged_arithmetic(&weights, rows.clone(), normalized, quantized, |row, projected| {
                // SAFETY: each work item writes disjoint columns of every row.
                activation::store::<E::A>(projected, unsafe { result.span_mut([row, column], rows.len()) });
            });
        }
        1 => {
            let weights = cx.arg_gate_weight();
            let column = qkv_cols + rows.start;
            projection::project_staged_arithmetic(&weights, rows.clone(), normalized, quantized, |row, projected| {
                // SAFETY: each work item writes disjoint columns of every row.
                activation::store::<E::A>(projected, unsafe { result.span_mut([row, column], rows.len()) });
            });
        }
        2 => {
            let weights = cx.arg_alpha_weight();
            let column = qkv_cols + gate_cols + rows.start;
            projection::project_staged_arithmetic(&weights, rows.clone(), normalized, None, |row, projected| {
                // SAFETY: each work item writes disjoint columns of every row.
                activation::store::<E::A>(projected, unsafe { result.span_mut([row, column], rows.len()) });
            });
        }
        _ => {
            let weights = cx.arg_beta_weight();
            let column = qkv_cols + gate_cols + alpha_cols + rows.start;
            projection::project_staged_arithmetic(&weights, rows.clone(), normalized, None, |row, projected| {
                // SAFETY: each work item writes disjoint columns of every row.
                activation::store::<E::A>(projected, unsafe { result.span_mut([row, column], rows.len()) });
            });
        }
    }
}
