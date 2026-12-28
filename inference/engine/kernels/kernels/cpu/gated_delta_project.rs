// gated_delta_project on CPU (contract and portable body in
// recurrent.seismic). The operator's form launch forms each row's
// RMS-normalized hidden row (rounded to A) as F32 (`rows`) and its Q8 blocks.
// `gated_delta_project_rows` enumerates the segments
// qkv | z | alpha | beta in order, ROWS weight rows per work item, each
// projected against every normalized row and published in A at its segment's
// columns of the projection row.

use lib::core::{activation, functions, rht};
use lib::projection::projection;

#[inline(always)]
fn gated_delta_project_rht<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, h) = (cx.dim_m() as usize, cx.dim_h() as usize);
    let row = group[0] as usize;
    // SAFETY: `form` (or the hidden producer's `emits`) wrote `scratch_rows`
    // before this launch, and each work item owns its own row in `rht_rows`
    // and `rht_quantized`.
    let src = unsafe { cx.scratch_rows().slice::<f32>(4 * row * h, h) };
    let dst = unsafe { cx.scratch_rht_rows().slice_mut::<f32>(4 * row * h, h) };
    dst.copy_from_slice(src);
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_rht() as u32);
    if cx.param_int8() == 1 {
        let tiles = projection::tiled(m, &[&cx.arg_qkv_weight(), &cx.arg_gate_weight()]);
        unsafe { projection::quantize_columns(dst, row, m, 0, h, tiles, cx.scratch_rht_quantized(), 0) };
    }
}

#[inline(always)]
fn gated_delta_project_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, h) = (cx.dim_m() as usize, cx.dim_h() as usize);
    let (nk, nv, w) = (
        cx.dim_nk() as usize,
        cx.dim_nv() as usize,
        cx.dim_w() as usize,
    );
    let (nv_w, nk_w) = (nv * w, nk * w);
    let qkv_cols = (2 * nk + nv) * w;
    // Pair quantized projections (8 B-panels per work item, matching
    // `dense_expand`) to double activation-tile L2 reuse and halve dispatch
    // overhead:
    // - segment 0: paired `qkv[0..nv*w]` + `gate[0..nv*w]`
    // - segment 1: paired `qkv[nv*w..(nv+nk)*w]` + `qkv[(nv+nk)*w..(nv+2*nk)*w]`
    // - segment 2/3: unquantized `alpha` and `beta` (scheduled first via LPT
    //   so exact-F32 GEMMs overlap with AMX-INT8 `qkv`/`gate`).
    let totals = [nv_w, nk_w, nv, nv];
    let step = (cx.param_rows() + (cx.param_rows() / 2) * cx.param_bf16_tiles()).min(projection::MAX_ROWS as u64);
    let item = (cx.groups()[0] - 1) - group[0];
    let (segment, rows) = projection::segment_rows(item, step, &totals);
    let result = cx.result_0();
    let rht_mode = cx.dim_rht();
    let rht_mask = cx.dim_rht_mask();
    let seg_rht = |seg: usize| rht_mode != 0 && ((rht_mask >> seg) & 1) != 0;
    // SAFETY: the form launch (or the hidden rows' producer) wrote every row before this launch,
    // and `gated_delta_project_rht` wrote `scratch_rht_rows` / `scratch_rht_quantized` when RHT != 0.
    let normalized = unsafe { cx.scratch_rows().slice::<f32>(0, m * h) };
    let rotated = (rht_mode != 0).then(|| unsafe { cx.scratch_rht_rows().slice::<f32>(0, m * h) });
    // The alpha and beta segments project exactly under either arithmetic:
    // they set the recurrence's decay and write strength, where activation
    // rounding compounds over the whole sequence, and they are two of the
    // projection's (2 NK + 2 NV) W + 2 NV rows. The Q8 blocks are tiles
    // where the two weights that read them take tiles.
    let tiled = projection::tiled(m, &[&cx.arg_qkv_weight(), &cx.arg_gate_weight()]);
    let quantized_unrot = (cx.param_int8() == 1 && segment < 2)
        .then(|| unsafe { projection::quantized(cx.scratch_quantized(), 0, m, h, tiled) });
    let quantized_rot = (cx.param_int8() == 1 && segment < 2 && rht_mode != 0)
        .then(|| unsafe { projection::quantized(cx.scratch_rht_quantized(), 0, m, h, tiled) });
    let rows_for = |seg: usize| if seg_rht(seg) { rotated.unwrap() } else { normalized };
    let q8_for = |seg: usize| if seg_rht(seg) { quantized_rot } else { quantized_unrot };
    let qkv_scale_arg = cx.arg_qkv_scale();
    let qkv_scale = functions::dense_scale(cx.dim_qs(), |r| qkv_scale_arg.get([r]));
    let gate_scale_arg = cx.arg_gate_scale();
    let gate_scale = functions::dense_scale(cx.dim_zs(), |r| gate_scale_arg.get([r]));
    match segment {
        0 => {
            let (qkv, gate) = (cx.arg_qkv_weight(), cx.arg_gate_weight());
            let (col_a, col_b) = (rows.start, qkv_cols + rows.start);
            let n = rows.len();
            if seg_rht(0) == seg_rht(1) {
                projection::project_pair_staged_arithmetic(
                    (&qkv, rows.start),
                    (&gate, rows.start),
                    n,
                    rows_for(0),
                    q8_for(0),
                    |row, first, second| {
                        let mut scaled_a = [0.0f32; projection::MAX_ROWS];
                        let mut scaled_b = [0.0f32; projection::MAX_ROWS];
                        for i in 0..n {
                            scaled_a[i] = first[i] * qkv_scale.at(rows.start + i);
                            scaled_b[i] = second[i] * gate_scale.at(rows.start + i);
                        }
                        // SAFETY: each work item writes disjoint columns of every row.
                        activation::store::<E::A>(&scaled_a[..n], unsafe { result.span_mut([row, col_a], n) });
                        activation::store::<E::A>(&scaled_b[..n], unsafe { result.span_mut([row, col_b], n) });
                    },
                );
            } else {
                projection::project_staged_arithmetic(&qkv, rows.clone(), rows_for(0), q8_for(0), |row, projected| {
                    let mut scaled = [0.0f32; projection::MAX_ROWS];
                    for i in 0..n {
                        scaled[i] = projected[i] * qkv_scale.at(rows.start + i);
                    }
                    activation::store::<E::A>(&scaled[..n], unsafe { result.span_mut([row, col_a], n) });
                });
                projection::project_staged_arithmetic(&gate, rows.clone(), rows_for(1), q8_for(1), |row, projected| {
                    let mut scaled = [0.0f32; projection::MAX_ROWS];
                    for i in 0..n {
                        scaled[i] = projected[i] * gate_scale.at(rows.start + i);
                    }
                    activation::store::<E::A>(&scaled[..n], unsafe { result.span_mut([row, col_b], n) });
                });
            }
        }
        1 => {
            let qkv = cx.arg_qkv_weight();
            let (col_a, col_b) = (nv_w + rows.start, nv_w + nk_w + rows.start);
            let n = rows.len();
            projection::project_pair_staged_arithmetic(
                (&qkv, col_a),
                (&qkv, col_b),
                n,
                rows_for(0),
                q8_for(0),
                |row, first, second| {
                    let mut scaled_a = [0.0f32; projection::MAX_ROWS];
                    let mut scaled_b = [0.0f32; projection::MAX_ROWS];
                    for i in 0..n {
                        scaled_a[i] = first[i] * qkv_scale.at(col_a + i);
                        scaled_b[i] = second[i] * qkv_scale.at(col_b + i);
                    }
                    // SAFETY: each work item writes disjoint columns of every row.
                    activation::store::<E::A>(&scaled_a[..n], unsafe { result.span_mut([row, col_a], n) });
                    activation::store::<E::A>(&scaled_b[..n], unsafe { result.span_mut([row, col_b], n) });
                },
            );
        }
        _ => {
            let weights = if segment == 2 { cx.arg_alpha_weight() } else { cx.arg_beta_weight() };
            let column = qkv_cols + nv_w + (segment - 2) * nv + rows.start;
            projection::project_staged_arithmetic(
                &weights,
                rows.clone(),
                rows_for(segment),
                None,
                |row, projected| {
                    // SAFETY: each work item writes disjoint columns of every row.
                    activation::store::<E::A>(projected, unsafe {
                        result.span_mut([row, column], rows.len())
                    });
                },
            );
        }
    }
}
