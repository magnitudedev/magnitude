// readout_head_rows on CPU (contract and portable body in readout.seismic).
// The operator's form launch forms the RMS-normalized hidden row of each
// output row (rounded to A) as F32 (`rows`) and its Q8 blocks.
// `readout_head_rows_rows` gives each work item ROWS vocabulary weight rows,
// which it projects against every normalized row into the F32 logits (scaled
// by a present `weight_scale`, then softcapped when `softcap` > 0).

use lib::core::{functions, rht};
use lib::projection::projection;

#[inline(always)]
fn readout_head_rows_rht<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (o, d) = (cx.dim_o() as usize, cx.dim_d() as usize);
    let row = group[0] as usize;
    // SAFETY: `form` wrote `scratch_rows` before this launch, and each work item
    // owns its own row in `rht_rows` and `rht_quantized`.
    let src = unsafe { cx.scratch_rows().slice::<f32>(4 * row * d, d) };
    let dst = unsafe { cx.scratch_rht_rows().slice_mut::<f32>(4 * row * d, d) };
    dst.copy_from_slice(src);
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_rht() as u32);
    if cx.param_int8() == 1 {
        let tiles = projection::tiled(o, &[&cx.arg_weight()]);
        unsafe { projection::quantize_columns(dst, row, o, 0, d, tiles, cx.scratch_rht_quantized(), 0) };
    }
}

#[inline(always)]
fn readout_head_rows_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (o, v, d) = (
        cx.dim_o() as usize,
        cx.dim_v() as usize,
        cx.dim_d() as usize,
    );
    let rows = projection::item_rows(group[0], cx.param_rows(), v);
    let result = cx.result_0();
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch,
    // and `readout_head_rows_rht` wrote `scratch_rht_rows` / `scratch_rht_quantized` when RHT != 0.
    let normalized = if cx.dim_rht() != 0 {
        unsafe { cx.scratch_rht_rows().slice::<f32>(0, o * d) }
    } else {
        unsafe { cx.scratch_rows().slice::<f32>(0, o * d) }
    };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        let buf = if cx.dim_rht() != 0 { cx.scratch_rht_quantized() } else { cx.scratch_quantized() };
        projection::quantized(buf, 0, o, d, projection::tiled(o, &[&cx.arg_weight()]))
    });
    let cap = cx.arg_softcap();
    let weight_scale = cx.arg_weight_scale();
    let scale = functions::dense_scale(cx.dim_ws(), |r| weight_scale.get([r]));
    projection::project_staged_arithmetic(
        &cx.arg_weight(),
        rows.clone(),
        normalized,
        quantized,
        |row, projected| {
            // SAFETY: each work item writes its own columns of every row.
            let mut logits = unsafe { result.span_mut([row, rows.start], rows.len()) };
            for (i, (logit, value)) in logits.iter_mut().zip(projected).enumerate() {
                let value = *value * scale.at(rows.start + i);
                logit.set(if cap > 0.0 { functions::softcap(cap, value) } else { value });
            }
        },
    );
}
