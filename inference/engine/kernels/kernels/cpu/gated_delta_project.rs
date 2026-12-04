// gated_delta_project on CPU (contract and portable body in
// recurrent.seismic). The operator's form launch forms each row's
// RMS-normalized hidden row (rounded to A) as F32 (`rows`) and its Q8 blocks.
// `gated_delta_project_rows` enumerates the segments
// qkv | z | alpha | beta in order, ROWS weight rows per work item, each
// projected against every normalized row and published in A at its segment's
// columns of the projection row.

use lib::core::activation;
use lib::projection::projection;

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
    // SAFETY: the form launch (or the hidden rows' producer) wrote every row before this launch.
    let normalized = unsafe { cx.scratch_rows().slice::<f32>(0, m * h) };
    // The alpha and beta segments project exactly under either arithmetic:
    // they set the recurrence's decay and write strength, where activation
    // rounding compounds over the whole sequence, and they are two of the
    // projection's (2 NK + 2 NV) W + 2 NV rows. The Q8 blocks are tiles
    // where the two weights that read them take tiles.
    let quantized = (cx.param_int8() == 1 && segment < 2).then(|| unsafe {
        projection::quantized(cx.scratch_quantized(), 0, m, h, projection::tiled(m, &[&cx.arg_qkv_weight(), &cx.arg_gate_weight()]))
    });
    match segment {
        0 => {
            let (qkv, gate) = (cx.arg_qkv_weight(), cx.arg_gate_weight());
            let (col_a, col_b) = (rows.start, qkv_cols + rows.start);
            let n = rows.len();
            projection::project_pair_staged_arithmetic(
                (&qkv, rows.start),
                (&gate, rows.start),
                n,
                normalized,
                quantized,
                |row, first, second| {
                    // SAFETY: each work item writes disjoint columns of every row.
                    activation::store::<E::A>(first, unsafe { result.span_mut([row, col_a], n) });
                    activation::store::<E::A>(second, unsafe { result.span_mut([row, col_b], n) });
                },
            );
        }
        1 => {
            let qkv = cx.arg_qkv_weight();
            let (col_a, col_b) = (nv_w + rows.start, nv_w + nk_w + rows.start);
            let n = rows.len();
            projection::project_pair_staged_arithmetic(
                (&qkv, col_a),
                (&qkv, col_b),
                n,
                normalized,
                quantized,
                |row, first, second| {
                    // SAFETY: each work item writes disjoint columns of every row.
                    activation::store::<E::A>(first, unsafe { result.span_mut([row, col_a], n) });
                    activation::store::<E::A>(second, unsafe { result.span_mut([row, col_b], n) });
                },
            );
        }
        _ => {
            let weights = if segment == 2 { cx.arg_alpha_weight() } else { cx.arg_beta_weight() };
            let column = qkv_cols + nv_w + (segment - 2) * nv + rows.start;
            projection::project_staged_arithmetic(
                &weights,
                rows.clone(),
                normalized,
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
