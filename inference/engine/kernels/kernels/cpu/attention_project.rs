// attention_project on CPU (contract and portable body in attention.seismic).
// The operator's form launch forms each row's RMS-normalized hidden row
// (rounded to A) as F32 (`rows`) and its Q8 blocks.
// `attention_project_rows` enumerates the segments query | gate | key | value in
// order, ROWS weight rows per work item, each projected against every
// normalized row, times the segment weight's second-level scale where it has
// one, and published to its result in A.

use lib::core::{activation, functions, rht};
use lib::projection::projection;

#[inline(always)]
fn attention_project_rht<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, d) = (cx.dim_m() as usize, cx.dim_d() as usize);
    let row = group[0] as usize;
    // SAFETY: `form` (or the hidden producer's `emits`) wrote `scratch_rows`
    // before this launch, and each work item owns its own row in `rht_rows`
    // and `rht_quantized`.
    let src = unsafe { cx.scratch_rows().slice::<f32>(4 * row * d, d) };
    let dst = unsafe { cx.scratch_rht_rows().slice_mut::<f32>(4 * row * d, d) };
    dst.copy_from_slice(src);
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_rht() as u32);
    if cx.param_int8() == 1 {
        let tiles = projection::tiled(
            m,
            &[
                &cx.arg_query_weight(),
                &cx.arg_gate_weight(),
                &cx.arg_key_weight(),
                &cx.arg_value_weight(),
                &cx.arg_indexer_query_weight(),
                &cx.arg_indexer_key_weight(),
            ],
        );
        unsafe { projection::quantize_columns(dst, row, m, 0, d, tiles, cx.scratch_rht_quantized(), 0) };
    }
}

#[inline(always)]
fn attention_project_rows<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, d) = (cx.dim_m() as usize, cx.dim_d() as usize);
    let segments = [
        cx.dim_q() as usize,
        cx.dim_gr() as usize,
        cx.dim_k() as usize,
        cx.dim_v() as usize,
        cx.dim_iq() as usize,
        cx.dim_ik() as usize,
    ];
    let step = (cx.param_rows() * (1 + cx.param_bf16_tiles())).min(projection::MAX_ROWS as u64);
    let (segment, rows) = projection::segment_rows(group[0], step, &segments);
    let weights = [
        cx.arg_query_weight(),
        cx.arg_gate_weight(),
        cx.arg_key_weight(),
        cx.arg_value_weight(),
        cx.arg_indexer_query_weight(),
        cx.arg_indexer_key_weight(),
    ][segment];
    // The segment weight's second-level scale (scalar or per-row), 1 where absent.
    let scale_extent = match segment {
        0 => cx.dim_qs(),
        1 => cx.dim_gs(),
        2 => cx.dim_ks(),
        3 => cx.dim_vs(),
        _ => 0,
    };
    let scale_at = |r: usize| match segment {
        0 => cx.arg_query_scale().get([r]),
        1 => cx.arg_gate_scale().get([r]),
        2 => cx.arg_key_scale().get([r]),
        _ => cx.arg_value_scale().get([r]),
    };
    let scale = functions::dense_scale(scale_extent, scale_at);
    if segment < 2 && cx.arg_project_mode() != 0 {
        let result = [cx.result_0(), cx.result_1()][segment];
        const ZERO: [f32; projection::MAX_ROWS] = [0.0; projection::MAX_ROWS];
        let zero = &ZERO[..rows.len()];
        for row in 0..m {
            // SAFETY: this work item owns these columns of this segment's result.
            activation::store::<E::Y>(zero, unsafe {
                result.span_mut([row, rows.start], rows.len())
            });
        }
        return;
    }
    // SAFETY: the form launch (or the hidden rows' producer) wrote every row before this launch,
    // and `attention_project_rht` wrote `scratch_rht_rows` / `scratch_rht_quantized` when RHT != 0.
    let normalized = if cx.dim_rht() != 0 {
        unsafe { cx.scratch_rht_rows().slice::<f32>(0, m * d) }
    } else {
        unsafe { cx.scratch_rows().slice::<f32>(0, m * d) }
    };
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        let buf = if cx.dim_rht() != 0 { cx.scratch_rht_quantized() } else { cx.scratch_quantized() };
        projection::quantized(
            buf,
            0,
            m,
            d,
            projection::tiled(
                m,
                &[
                    &cx.arg_query_weight(),
                    &cx.arg_gate_weight(),
                    &cx.arg_key_weight(),
                    &cx.arg_value_weight(),
                    &cx.arg_indexer_query_weight(),
                    &cx.arg_indexer_key_weight(),
                ],
            ),
        )
    });
    projection::project_staged_arithmetic(
        &weights,
        rows.clone(),
        normalized,
        quantized,
        |row, projected| {
            let mut scaled = [0.0f32; projection::MAX_ROWS];
            let scaled = &mut scaled[..projected.len()];
            for (i, (target, value)) in scaled.iter_mut().zip(projected).enumerate() {
                *target = scale.at(rows.start + i) * value;
            }
            // SAFETY: each work item writes its own columns of every row of its segment's result.
            if segment == 5 {
                activation::store::<E::IY>(scaled, unsafe {
                    cx.result_5().span_mut([row, rows.start], rows.len())
                });
            } else {
                let result = [
                    cx.result_0(),
                    cx.result_1(),
                    cx.result_2(),
                    cx.result_3(),
                    cx.result_4(),
                ][segment];
                activation::store::<E::Y>(scaled, unsafe {
                    result.span_mut([row, rows.start], rows.len())
                });
            }
        },
    );
}
