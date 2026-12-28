// routed_combine on CPU (contract and portable body in routed.seismic).
// The operator's form launch forms the normalized rows as F32 and their Q8
// blocks. `routed_combine_shared` gives each work item ROWS shared features,
// which it expands against every row (from a row of its own, so the items
// finish rows apart) into the shared down weight's rows `sdw_rows` [M, S]
// (the SiLU `glu` of gate and up, as F32); a row's last stored feature
// forms the down projection's operand of it (`routed::product_arrival`,
// on the sync counters `product_arrivals`). `routed_combine` gives each
// work item ROWS output channels: per row it projects the shared expert's
// down rows, gathers the row's grouped expert outputs (`inverse`) weighted by
// their scores in slot order, and publishes
//     residual + selected + A(shared) * coefficient.

use lib::core::{activation, functions, rht};
use lib::projection::projection;
use lib::routed::routed;

#[inline(always)]
fn routed_combine_rht<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let h = cx.dim_h() as usize;
    let blocks = seismic::cpu::quant::blocks(h);
    // SAFETY: each work item owns its row of `rht_rows` / `rht_q8`.
    let dst = unsafe { cx.scratch_rht_rows().slice_mut::<f32>(4 * row * h, h) };
    projection::stage::<E::A>(cx.arg_normalized().row([row, 0]), dst);
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_srht() as u32);
    if cx.param_int8() == 1 {
        let q8 = unsafe {
            cx.scratch_rht_q8().slice_mut::<seismic::cpu::quant::Q8Block>(
                row * blocks * core::mem::size_of::<seismic::cpu::quant::Q8Block>(),
                blocks,
            )
        };
        seismic::cpu::quant::quantize(dst, q8);
    }
    seismic::cpu::quant::nvfp4::apply_recipe(cx.arg_shared_gate().operand_recipe(), dst);
}

#[inline(always)]
fn routed_combine_rht_product<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let row = group[0] as usize;
    let s = cx.dim_s() as usize;
    let blocks = seismic::cpu::quant::blocks(s);
    // SAFETY: each work item owns its row of `sdw_rows` / `sdw_quantized`.
    let dst = unsafe { cx.scratch_sdw_rows().slice_mut::<f32>(4 * row * s, s) };
    rht::transform_row_mode_published::<E::A>(dst, cx.dim_srhtd() as u32);
    if cx.param_int8() == 1 {
        let q8 = unsafe {
            cx.scratch_sdw_quantized().slice_mut::<seismic::cpu::quant::Q8Block>(
                row * blocks * core::mem::size_of::<seismic::cpu::quant::Q8Block>(),
                blocks,
            )
        };
        seismic::cpu::quant::quantize(dst, q8);
    }
    seismic::cpu::quant::nvfp4::apply_recipe(cx.arg_shared_down().operand_recipe(), dst);
}

#[inline(always)]
fn routed_combine_shared<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, h, s) = (
        cx.dim_m() as usize,
        cx.dim_h() as usize,
        cx.dim_s() as usize,
    );
    let rows = projection::item_rows(group[0], cx.param_rows(), s);
    let (gate, up) = (cx.arg_shared_gate(), cx.arg_shared_up());
    let (shared_gate_scale, shared_up_scale) = (cx.arg_shared_gate_scale(), cx.arg_shared_up_scale());
    // SAFETY: the form launch (or `routed_combine_rht`) wrote every row before this launch.
    let staged = if cx.dim_srht() != 0 {
        unsafe { cx.scratch_rht_rows().slice::<f32>(0, m * h) }
    } else {
        unsafe { cx.scratch_rows().slice::<f32>(0, m * h) }
    };
    let blocks = seismic::cpu::quant::blocks(h);
    let quantized = (cx.param_int8() == 1).then(|| {
        if cx.dim_srht() != 0 {
            unsafe {
                cx.scratch_rht_q8()
                    .slice::<seismic::cpu::quant::Q8Block>(0, m * blocks)
            }
        } else {
            unsafe {
                cx.scratch_quantized()
                    .slice::<seismic::cpu::quant::Q8Block>(0, m * blocks)
            }
        }
    });
    let (products, down_q8, recipe) = (
        cx.scratch_sdw_rows(),
        (cx.param_int8() == 1).then(|| cx.scratch_sdw_quantized()),
        cx.arg_shared_down().operand_recipe(),
    );
    if m >= 2 && gate.is_trellis() && up.is_trellis() && gate.tiled() && up.tiled() {
        if let Some(q8_all) = quantized {
            let n_rows = rows.len();
            let gs = functions::dense_scale(cx.dim_sgs(), |idx| shared_gate_scale.get([idx]));
            let us = functions::dense_scale(cx.dim_sus(), |idx| shared_up_scale.get([idx]));
            routed::trellis_pair_contiguous(
                &gate,
                &up,
                rows.start,
                n_rows,
                q8_all,
                m,
                blocks,
                |gate_out, up_out| {
                    for step in 0..m {
                        let row = (group[0] as usize + step) % m;
                        let out = unsafe { products.slice_mut::<f32>(4 * (row * s + rows.start), n_rows) };
                        let g_row = &gate_out[row * n_rows..(row + 1) * n_rows];
                        let u_row = &up_out[row * n_rows..(row + 1) * n_rows];
                        let pairs = out.iter_mut().enumerate().map(|(i, target)| {
                            let col = rows.start + i;
                            (target, g_row[i] * gs.at(col), u_row[i] * us.at(col))
                        });
                        functions::glu_row::<E::A, _>(
                            functions::SILU,
                            None,
                            (1.0, 1.0),
                            pairs,
                            |target, value| *target = value,
                        );
                        if cx.dim_srhtd() == 0 {
                            unsafe {
                                routed::product_arrival(
                                    products,
                                    down_q8,
                                    recipe,
                                    cx.scratch_product_arrivals(),
                                    s,
                                    row,
                                    n_rows,
                                )
                            };
                        }
                    }
                },
            );
            return;
        }
    }
    for step in 0..m {
        let row = (group[0] as usize + step) % m;
        // SAFETY: each work item writes its own features of every row.
        let out = unsafe { products.slice_mut::<f32>(4 * (row * s + rows.start), rows.len()) };
        let q8 = quantized.map(|q8| &q8[row * blocks..(row + 1) * blocks]);
        routed::expand::<E::A>(
            &gate,
            &up,
            rows.start,
            &staged[row * h..(row + 1) * h],
            q8,
            functions::SILU,
            None,
            functions::dense_scale(cx.dim_sgs(), |idx| shared_gate_scale.get([idx])),
            functions::dense_scale(cx.dim_sus(), |idx| shared_up_scale.get([idx])),
            out,
        );
        if cx.dim_srhtd() == 0 {
            // SAFETY: the counters are sync scratch, zero between calls; these
            // features are this item's, stored above.
            unsafe { routed::product_arrival(products, down_q8, recipe, cx.scratch_product_arrivals(), s, row, rows.len()) };
        }
    }
}

#[inline(always)]
fn routed_combine<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, h, k) = (
        cx.dim_m() as usize,
        cx.dim_h() as usize,
        cx.dim_k() as usize,
    );
    let (s, t) = (cx.dim_s() as usize, cx.dim_t() as usize);
    let (inject, streams, injected) = (cx.arg_inject(), cx.dim_sn() as usize, cx.dim_in() != 0);
    let columns = projection::item_rows(group[0], cx.param_rows(), h);
    let (down, residual, expert_output) = (
        cx.arg_shared_down(),
        cx.arg_residual(),
        cx.arg_expert_output(),
    );
    let (inverse, scores, coefficient, result) = (
        cx.arg_inverse(),
        cx.arg_scores(),
        cx.arg_coefficient(),
        cx.result_0(),
    );
    // SAFETY: the shared launch wrote and formed every row before this launch.
    let shared = unsafe { cx.scratch_sdw_rows().slice::<f32>(0, m * s) };
    let blocks = seismic::cpu::quant::blocks(s);
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        cx.scratch_sdw_quantized()
            .slice::<seismic::cpu::quant::Q8Block>(0, m * blocks)
    });
    let shared_down_scale = cx.arg_shared_down_scale();
    let down_scale = functions::dense_scale(cx.dim_sds(), |idx| shared_down_scale.get([idx]));
    if m >= 2 && down.is_trellis() && down.tiled() {
        if let Some(q8_all) = quantized {
            let n_cols = columns.len();
            routed::trellis_single_contiguous(
                &down,
                columns.start,
                n_cols,
                q8_all,
                m,
                blocks,
                |proj_all| {
                    for row in 0..m {
                        let projected = &mut proj_all[row * n_cols..(row + 1) * n_cols];
                        down_scale.apply(columns.start, projected);
                        let mut selected = [0.0f32; projection::MAX_ROWS];
                        let selected = &mut selected[..n_cols];
                        for slot in 0..k {
                            let pos = inverse.get([row, slot]);
                            if pos < 0 {
                                continue;
                            }
                            let position = pos as usize;
                            let score = scores.get([row, slot]);
                            let published = expert_output.span(
                                [position / t, position % t, columns.start],
                                n_cols,
                            );
                            for (selected, published) in selected.iter_mut().zip(published) {
                                *selected = score.mul_add(<E::A as Dense>::widen(*published), *selected);
                            }
                        }
                        let coefficient = coefficient.get([row]);
                        for stream in 0..streams {
                            let first = stream * h + columns.start;
                            let factor = injected.then(|| cx.arg_inject().get([row, stream]));
                            let source = residual.span([row, first], n_cols);
                            let mut out = unsafe { result.span_mut([row, first], n_cols) };
                            for (((target, residual), selected), projected) in out
                                .iter_mut()
                                .zip(source)
                                .zip(selected.iter())
                                .zip(projected.iter())
                            {
                                let shared = activation::publish::<E::A>(*projected) * coefficient;
                                target.set(match factor {
                                    None => residual + selected + shared,
                                    Some(factor) => residual + (selected + shared) * factor,
                                });
                            }
                        }
                    }
                },
            );
            return;
        }
    }
    let mut projected = [0.0f32; projection::MAX_ROWS];
    let projected = &mut projected[..columns.len()];
    for row in 0..m {
        let q8 = quantized.map(|q8| &q8[row * blocks..(row + 1) * blocks]);
        projection::project_arithmetic(
            &down,
            columns.start,
            &shared[row * s..(row + 1) * s],
            q8,
            projected,
        );
        down_scale.apply(columns.start, projected);
        let mut selected = [0.0f32; projection::MAX_ROWS];
        let selected = &mut selected[..columns.len()];
        for slot in 0..k {
            let pos = inverse.get([row, slot]);
            if pos < 0 {
                continue;
            }
            let position = pos as usize;
            let score = scores.get([row, slot]);
            let published =
                expert_output.span([position / t, position % t, columns.start], columns.len());
            for (selected, published) in selected.iter_mut().zip(published) {
                *selected = score.mul_add(<E::A as Dense>::widen(*published), *selected);
            }
        }
        let coefficient = coefficient.get([row]);
        for stream in 0..streams {
            let first = stream * h + columns.start;
            let factor = injected.then(|| inject.get([row, stream]));
            let source = residual.span([row, first], columns.len());
            // SAFETY: each work item writes its own channels of every row.
            let mut out = unsafe { result.span_mut([row, first], columns.len()) };
            for (((target, residual), selected), projected) in out
                .iter_mut()
                .zip(source)
                .zip(selected.iter())
                .zip(projected.iter())
            {
                let shared = activation::publish::<E::A>(*projected) * coefficient;
                target.set(match factor {
                    None => residual + selected + shared,
                    Some(factor) => residual + (selected + shared) * factor,
                });
            }
        }
    }
}
