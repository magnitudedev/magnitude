// readout_project_rows on CPU (contract and portable body in draft.seismic).
// The entry only reads its A features, so they reach the kernel as a dense
// operand: the operator's form launch decodes each feature row as F32
// (`rows`) and its Q8 blocks, as tiles only without token rows.
// `readout_project_rows_rows` gives each work item ROWS vocabulary weight
// rows, which it projects against every operand row into the F32 logits: all the rows at once where every row reads the same
// vocabulary rows (no token rows), else each row its own.

use lib::core::{functions, rht};
use lib::projection::projection;

/// Whether the rows are quantized as tiles: every row reads the same
/// vocabulary rows (`projection::tiled`).
#[inline(always)]
fn tiles<E: Elements>(cx: &Context<'_, E>) -> bool {
    cx.dim_i() == 0 && projection::tiled(cx.dim_o() as usize, &[&cx.arg_weight()])
}

#[inline(always)]
fn readout_project_rows_rht<L: Isa, E: Elements>(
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
        unsafe { projection::quantize_columns(dst, row, o, 0, d, tiles(cx), cx.scratch_rht_quantized(), 0) };
    }
}

#[inline(always)]
fn readout_project_rows_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (o, v, d) = (
        cx.dim_o() as usize,
        cx.dim_s() as usize,
        cx.dim_d() as usize,
    );
    let rows = projection::item_rows(group[0], cx.param_rows(), v);
    let result = cx.result_0();
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch,
    // and `readout_project_rows_rht` wrote `scratch_rht_rows` / `scratch_rht_quantized` when RHT != 0.
    let staged = if cx.dim_rht() != 0 {
        unsafe { cx.scratch_rht_rows().slice::<f32>(0, o * d) }
    } else {
        unsafe { cx.scratch_rows().slice::<f32>(0, o * d) }
    };
    let blocks = seismic::cpu::quant::blocks(d);
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        let buf = if cx.dim_rht() != 0 { cx.scratch_rht_quantized() } else { cx.scratch_quantized() };
        projection::quantized(buf, 0, o, d, tiles(cx))
    });
    let cap = cx.arg_softcap();
    let weight_scale = cx.arg_weight_scale();
    let scale = functions::dense_scale(cx.dim_ws(), |r| weight_scale.get([r]));
    let finish = |token: usize, value: f32| {
        let value = value * scale.at(token);
        if cap > 0.0 { functions::softcap(cap, value) } else { value }
    };
    let weight = if cx.dim_coarse() != 0 {
        cx.arg_weight().trellis_coarse()
    } else {
        cx.arg_weight()
    };
    if cx.dim_i() == 0 {
        // Every row reads the work item's vocabulary rows, those past the
        // vocabulary none.
        let real = rows.start.min(cx.dim_v() as usize)..rows.end.min(cx.dim_v() as usize);
        for row in 0..o {
            for column in real.end..rows.end {
                unsafe { result.set([row, column], f32::NEG_INFINITY) };
            }
        }
        if !real.is_empty() {
            projection::project_staged_arithmetic(&weight, real.clone(), staged, quantized, |row, projected| {
                for (column, value) in real.clone().zip(projected) {
                    // SAFETY: each work item owns its columns of every row.
                    unsafe { result.set([row, column], finish(column, *value)) };
                }
            });
        }
        return;
    }
    let quantized = quantized.map(|quantized| match quantized {
        projection::Quantized::Rows(q8) => q8,
        projection::Quantized::Tiles(_)
        | projection::Quantized::AmxBf16(_)
        | projection::Quantized::AmxInt8(_) => {
            unreachable!("token rows are quantized row by row")
        }
    });
    for column in rows {
        for (row, x) in staged.chunks_exact(d).enumerate() {
            let vocabulary = if cx.dim_i() == 0 { column } else { cx.arg_token_rows().get([row, 0, column]) as usize };
            if vocabulary >= cx.dim_v() as usize {
                unsafe { result.set([row, column], f32::NEG_INFINITY) };
                continue;
            }
            let q8 = quantized.map(|q8| &q8[row * blocks..(row + 1) * blocks]);
            let mut projected = [0.0];
            projection::project_arithmetic(&weight, vocabulary, x, q8, &mut projected);
            // SAFETY: each work item owns its columns of every row.
            unsafe { result.set([row, column], finish(vocabulary, projected[0])) };
        }
    }
}
