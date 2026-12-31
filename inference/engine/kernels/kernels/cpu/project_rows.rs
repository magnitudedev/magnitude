// project_rows on CPU (contract and portable body in dense.seismic).
// The operator's form launch forms each source row's run of group g as F32
// (`rows`, and its Q8 blocks for the INT8 variant); the operand rows are
// group-major, G blocks of M rows. Work item (item, g) of
// `project_rows_rows` projects ROWS of group g's weight rows against its
// operand rows and publishes them in Y at the group's columns.

use lib::core::{functions, rht};
use lib::projection::projection;

#[inline(always)]
fn project_rows_rht<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, k) = (cx.dim_m() as usize, cx.dim_k() as usize);
    let row = group[0] as usize;
    // SAFETY: `form` wrote `scratch_rows` before this launch (G == 1 whenever
    // RHT != 0), and each work item owns its own row in `rht_rows` and
    // `rht_quantized`.
    let src = unsafe { cx.scratch_rows().slice::<f32>(4 * row * k, k) };
    let dst = unsafe { cx.scratch_rht_rows().slice_mut::<f32>(4 * row * k, k) };
    dst.copy_from_slice(src);
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_rht() as u32);
    if cx.param_int8() == 1 {
        let tiles = projection::tiled(m, &[&cx.arg_weight()]);
        unsafe { projection::quantize_columns(dst, row, m, 0, k, tiles, cx.scratch_rht_quantized(), 0) };
    }
}

#[inline(always)]
fn project_rows_rows<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let (m, k, n) = (cx.dim_m() as usize, cx.dim_k() as usize, cx.dim_n() as usize);
    let g = group[1] as usize;
    let rows = projection::item_rows(group[0], cx.param_rows(), n);
    let (first, columns) = (g * n + rows.start, rows.len());
    let result = cx.result_0();
    let weight_scale = cx.arg_weight_scale();
    let scale = functions::dense_scale(cx.dim_ws(), |r| weight_scale.get([r]));
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch,
    // and `project_rows_rht` wrote `scratch_rht_rows` / `scratch_rht_quantized` when RHT != 0.
    let staged = if cx.dim_rht() != 0 {
        unsafe { cx.scratch_rht_rows().slice::<f32>(0, m * k) }
    } else {
        unsafe { cx.scratch_rows().slice::<f32>(4 * g * m * k, m * k) }
    };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        if cx.dim_rht() != 0 {
            projection::quantized(cx.scratch_rht_quantized(), 0, m, k, projection::tiled(m, &[&cx.arg_weight()]))
        } else {
            projection::quantized(cx.scratch_quantized(), g * projection::quantized_bytes(m, k), m, k, projection::tiled(m, &[&cx.arg_weight()]))
        }
    });
    projection::project_staged_arithmetic(&cx.arg_weight(), first..first + columns, staged, quantized, |row, projected| {
        // SAFETY: each work item writes its own columns of every row.
        let mut out = unsafe { result.span_mut([row, first], columns) };
        for (i, (target, projected)) in out.iter_mut().zip(projected).enumerate() {
            target.set(scale.at(first + i) * *projected);
        }
    });
}
