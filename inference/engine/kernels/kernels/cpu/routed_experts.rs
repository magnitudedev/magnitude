// routed_experts on CPU (contract and portable body in routed.seismic).
// The operator's form launch forms the grouped normalized rows (the window
// from row first[0]) as F32 and their Q8 blocks. `routed_experts_expand`:
// work item (x, b) owns ROWS features of block b and expands its expert's
// gate/up rows against every live row of the block (the source rows
// `order` names, from a lane of its own so the items finish rows apart)
// into the product rows `edw_rows` [B * T, F], each the `glu` of gs * gate
// and us * up as F32 (`activation`; the scales the block's expert's, 1
// where a port is absent); a row's last stored feature forms the down
// projection's operand of it in place (`routed::product_arrival`).
// `routed_experts_down`: work item (x, b) owns ROWS output channels of block
// b and projects its expert's down rows against every live row's product,
// published in A. Blocks past `used` and padding rows carry no contract and
// are left unwritten. `routed_experts_grids` writes the other launches' grids
// from the used blocks and clears their rows' arrival counters; an expert's
// weights are read where the slot map places them (`routed::expert_weights`).

use std::sync::atomic::{AtomicU32, Ordering};

use lib::core::{activation, functions, rht};
use lib::projection::projection;
use lib::routed::routed;

/// Completes one product row for the BF16 tiled down-projection path: waits
/// for all `f` features of `row` to arrive, applies any NVFP4 row recipe in
/// place, and packs the row ONCE into `down_a_tiles` without forming Q8.
///
/// # Safety
/// `product_arrivals` was cleared by `routed_experts_grids`; each work item
/// contributes disjoint feature columns of `row`, and `down_a_tiles` holds
/// `amx::a_tiles_bytes(live, f)` writable bytes for this block.
#[inline(always)]
unsafe fn product_arrival_bf16<A: seismic::cpu::Dense>(
    products: seismic::cpu::Scratch<'_>,
    down_a_tiles: seismic::cpu::Scratch<'_>,
    block_tile_offset: usize,
    recipe: seismic::OperandRecipe,
    arrivals: seismic::cpu::Scratch<'_>,
    f: usize,
    row: usize,
    lane: usize,
    live: usize,
    arrived: usize,
    rht: Option<(u64, u32)>,
) {
    if arrived == 0 {
        return;
    }
    let counter = unsafe { AtomicU32::from_ptr(arrivals.pointer::<u32>(4 * row)) };
    let step = u32::try_from(arrived).unwrap_or_else(|_| panic!("{arrived} columns arrive at a 32-bit counter"));
    let total = counter.fetch_add(step, Ordering::AcqRel) as usize + arrived;
    assert!(total <= f, "row {row} counts {total} of its {f} columns");
    if total < f {
        return;
    }
    counter.store(0, Ordering::Relaxed);
    // SAFETY: the row's last arrival alone transforms and packs `row` into its
    // dedicated `lane` of `down_a_tiles`.
    let formed = unsafe { products.slice_mut::<f32>(4 * row * f, f) };
    if let Some((seed, layer)) = rht {
        rht::transform_row_f32(formed, seed, layer, rht::ROLE_DOWN, 0);
        for v in formed.iter_mut() {
            *v = activation::publish::<A>(*v);
        }
    }
    seismic::cpu::quant::nvfp4::apply_recipe(recipe, formed);
    let dst = down_a_tiles.pointer::<u8>(block_tile_offset);
    unsafe { seismic::cpu::amx::pack_a_row(formed, lane, live, 0, f, dst) };
}

#[inline(always)]
fn routed_experts_grids<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, _group: [u64; 3], _shared: &mut [u8]) {
    let items = |extent: u64| extent.div_ceil(cx.param_rows()) as usize;
    let used = cx.arg_used().get([0]);
    routed::expert_grids(
        [cx.scratch_expand_grid(), cx.scratch_down_grid()],
        cx.scratch_product_arrivals(),
        used,
        cx.dim_t() as usize,
        items(cx.dim_f()),
        items(cx.dim_h()),
    );
    let pack_x = if cx.param_int8() == 1
        && cx.param_bf16_tiles() == 1
        && cx.dim_t() >= 8
        && seismic::cpu::amx::available()
    {
        used.max(0) as u32
    } else {
        0
    };
    // SAFETY: single-thread grids launch writes `pack_grid` before `routed_experts_pack_expand`.
    let pack_grid = unsafe { cx.scratch_pack_grid().slice_mut::<u32>(0, 3) };
    pack_grid[0] = pack_x;
    pack_grid[1] = 1;
    pack_grid[2] = 1;
}

/// Packs each used block's gathered activation rows (`live > 0`) into shared
/// `expand_a_tiles` ONCE per block so every output tile in
/// `routed_experts_expand` streams the pre-packed BF16 A-tiles without
/// repeating activation packing.
#[inline(always)]
fn routed_experts_pack_expand<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    if cx.param_int8() != 1
        || cx.param_bf16_tiles() != 1
        || cx.dim_t() < 8
        || !seismic::cpu::amx::available()
    {
        return;
    }
    let (m, h, t) = (cx.dim_m() as usize, cx.dim_h() as usize, cx.dim_t() as usize);
    let block = group[0] as usize;
    let expert = cx.arg_blocks().get([block]);
    let (map, step) = (cx.arg_map(), cx.arg_step());
    let slot = routed::expert_slot(cx.dim_x(), |e| routed::held(|w| map.get([e, w]), |w| step.get([w])), expert);
    let (Some(gate), Some(up)) = (
        routed::expert_weights(&cx.arg_expert_gate(), &cx.arg_records_gate(), slot),
        routed::expert_weights(&cx.arg_expert_up(), &cx.arg_records_up(), slot),
    ) else {
        return;
    };
    if !gate.quantized() || !up.quantized() {
        return;
    }
    let order = cx.arg_order().row([block, 0]);
    let live = routed::block_rows(order);
    if live == 0 {
        return;
    }
    // SAFETY: the form launch wrote every row of the window before this launch;
    // each work item owns its own `block`'s `expand_a_tiles` slice.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * h) };
    let block_stride = seismic::cpu::amx::a_tiles_bytes(t, h);
    let dst = cx.scratch_expand_a_tiles().pointer::<u8>(block * block_stride);
    for (lane, &src) in order[..live].iter().enumerate() {
        let source = src as usize;
        unsafe {
            seismic::cpu::amx::pack_a_row(&staged[source * h..(source + 1) * h], lane, live, 0, h, dst);
        }
    }
}

#[inline(always)]
fn routed_experts_expand<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (m, h, f, t) = (
        cx.dim_m() as usize,
        cx.dim_h() as usize,
        cx.dim_f() as usize,
        cx.dim_t() as usize,
    );
    let block = group[1] as usize;
    let expert = cx.arg_blocks().get([block]);
    let rows = projection::item_rows(group[0], cx.param_rows(), f);
    let (map, step) = (cx.arg_map(), cx.arg_step());
    let slot = routed::expert_slot(cx.dim_x(), |e| routed::held(|w| map.get([e, w]), |w| step.get([w])), expert);
    let (experts, records) = ([cx.arg_expert_gate(), cx.arg_expert_up()], [cx.arg_records_gate(), cx.arg_records_up()]);
    let (Some(gate), Some(up)) = (
        routed::expert_weights(&experts[0], &records[0], slot),
        routed::expert_weights(&experts[1], &records[1], slot),
    ) else {
        return;
    };
    let (gate_scale, up_scale) = (cx.arg_gate_scale(), cx.arg_up_scale());
    let gs = routed::expert_scale(cx.dim_gs(), cx.dim_gr(), |e, r| gate_scale.get([e, r]), expert);
    let us = routed::expert_scale(cx.dim_us(), cx.dim_ur(), |e, r| up_scale.get([e, r]), expert);
    let order = cx.arg_order().row([block, 0]);
    // SAFETY: the form launch (or the rows' producer) wrote every row of the
    // window before this launch.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * h) };
    let blocks = seismic::cpu::quant::blocks(h);
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        cx.scratch_quantized()
            .slice::<seismic::cpu::quant::Q8Block>(0, m * blocks)
    });
    let (products, down_q8, recipe) = (
        cx.scratch_edw_rows(),
        (cx.param_int8() == 1).then(|| cx.scratch_edw_quantized()),
        cx.arg_expert_down().operand_recipe(),
    );
    let live = routed::block_rows(order);
    let bf16_ok = live > 0
        && cx.dim_t() >= 8
        && cx.param_int8() == 1
        && cx.param_bf16_tiles() == 1
        && seismic::cpu::amx::available();
    let down_bf16 = bf16_ok
        && routed::expert_weights(&cx.arg_expert_down(), &cx.arg_records_down(), slot)
            .is_some_and(|w| w.quantized());
    let down_block_offset = block * seismic::cpu::amx::a_tiles_bytes(t, f);
    if bf16_ok && gate.quantized() && up.quantized() {
        let activation_fn = cx.arg_activation();
        let limit = functions::glu_limit(cx.dim_lb());
        let block_stride = seismic::cpu::amx::a_tiles_bytes(t, h);
        let a_bytes = seismic::cpu::amx::a_tiles_bytes(live, h);
        // SAFETY: `routed_experts_pack_expand` packed this block's `live` rows
        // into `expand_a_tiles` once before this launch.
        let a_tiles = unsafe { cx.scratch_expand_a_tiles().slice::<u8>(block * block_stride, a_bytes) };
        seismic::cpu::amx::tile_pair_bf16_stream(
            &gate,
            rows.start,
            &up,
            rows.start,
            rows.len(),
            a_tiles,
            live,
            |lane, g_vals, u_vals| {
                let row = block * t + lane;
                // SAFETY: each work item writes its own features of its own block's rows.
                let out = unsafe { products.slice_mut::<f32>(4 * (row * f + rows.start), rows.len()) };
                functions::glu_slice_scaled::<E::A>(activation_fn, limit, rows.start, gs, us, g_vals, u_vals, out);
                // SAFETY: the grids launch cleared the row's counter; these
                // features are this item's, stored above.
                let rht = (cx.dim_rht() != 0).then(|| (cx.arg_rht_seed(), cx.arg_rht_layer()));
                if down_bf16 {
                    unsafe {
                        product_arrival_bf16::<E::A>(
                            products,
                            cx.scratch_down_a_tiles(),
                            down_block_offset,
                            recipe,
                            cx.scratch_product_arrivals(),
                            f,
                            row,
                            lane,
                            live,
                            rows.len(),
                            rht,
                        );
                    }
                } else if let Some((seed, layer)) = rht {
                    unsafe {
                        projection::emit(
                            products,
                            down_q8,
                            recipe,
                            cx.scratch_product_arrivals(),
                            f,
                            row,
                            rows.len(),
                            |row_vals| {
                                rht::transform_row_f32(row_vals, seed, layer, rht::ROLE_DOWN, 0);
                                for v in row_vals.iter_mut() {
                                    *v = activation::publish::<E::A>(*v);
                                }
                            },
                        );
                    }
                } else {
                    unsafe {
                        routed::product_arrival(
                            products,
                            down_q8,
                            recipe,
                            cx.scratch_product_arrivals(),
                            f,
                            row,
                            rows.len(),
                        );
                    }
                }
            },
        );
        return;
    }
    // Multi-row Trellis weight reuse (`live >= 2`, e.g. DFlash2 M=8 verify &
    // prefill on non-AMX CPUs or small blocks): decode each gate/up Trellis
    // superblock ONCE across all `live` rows via TLS `tile_q8` instead of `live`x!
    if live >= 2 && gate.is_trellis() && up.is_trellis() && gate.tiled() && up.tiled() {
        if let Some(q8_all) = quantized {
            let n_rows = rows.len();
            let activation_fn = cx.arg_activation();
            let limit = functions::glu_limit(cx.dim_lb());
            let rht = (cx.dim_rht() != 0).then(|| (cx.arg_rht_seed(), cx.arg_rht_layer()));
            routed::trellis_pair_gathered(
                &gate,
                &up,
                rows.start,
                n_rows,
                q8_all,
                blocks,
                &order[..live],
                |gate_out, up_out| {
                    for step in 0..live {
                        let lane = (group[0] as usize + step) % live;
                        let row = block * t + lane;
                        let out = unsafe { products.slice_mut::<f32>(4 * (row * f + rows.start), n_rows) };
                        let g_row = &gate_out[lane * n_rows..(lane + 1) * n_rows];
                        let u_row = &up_out[lane * n_rows..(lane + 1) * n_rows];
                        let pairs = out.iter_mut().enumerate().map(|(i, target)| {
                            let col = rows.start + i;
                            (target, g_row[i] * gs.at(col), u_row[i] * us.at(col))
                        });
                        functions::glu_row::<E::A, _>(
                            activation_fn,
                            limit,
                            (1.0, 1.0),
                            pairs,
                            |target, value| *target = value,
                        );
                        if let Some((seed, layer)) = rht {
                            unsafe {
                                projection::emit(
                                    products,
                                    down_q8,
                                    recipe,
                                    cx.scratch_product_arrivals(),
                                    f,
                                    row,
                                    n_rows,
                                    |row_vals| {
                                        rht::transform_row_f32(row_vals, seed, layer, rht::ROLE_DOWN, 0);
                                        for v in row_vals.iter_mut() {
                                            *v = activation::publish::<E::A>(*v);
                                        }
                                    },
                                );
                            }
                        } else {
                            unsafe {
                                routed::product_arrival(
                                    products,
                                    down_q8,
                                    recipe,
                                    cx.scratch_product_arrivals(),
                                    f,
                                    row,
                                    n_rows,
                                );
                            }
                        }
                    }
                },
            );
            return;
        }
    }
    for step in 0..live {
        let lane = (group[0] as usize + step) % live;
        let source = order[lane] as usize;
        let row = block * t + lane;
        // SAFETY: each work item writes its own features of its own block's rows.
        let out = unsafe { products.slice_mut::<f32>(4 * (row * f + rows.start), rows.len()) };
        let q8 = quantized.map(|q8| &q8[source * blocks..(source + 1) * blocks]);
        routed::expand::<E::A>(
            &gate,
            &up,
            rows.start,
            &staged[source * h..(source + 1) * h],
            q8,
            cx.arg_activation(),
            functions::glu_limit(cx.dim_lb()),
            gs,
            us,
            out,
        );
        // SAFETY: the grids launch cleared the row's counter; these
        // features are this item's, stored above.
        let rht = (cx.dim_rht() != 0).then(|| (cx.arg_rht_seed(), cx.arg_rht_layer()));
        if down_bf16 {
            unsafe {
                product_arrival_bf16::<E::A>(
                    products,
                    cx.scratch_down_a_tiles(),
                    down_block_offset,
                    recipe,
                    cx.scratch_product_arrivals(),
                    f,
                    row,
                    lane,
                    live,
                    rows.len(),
                    rht,
                );
            }
        } else if let Some((seed, layer)) = rht {
            unsafe {
                projection::emit(
                    products,
                    down_q8,
                    recipe,
                    cx.scratch_product_arrivals(),
                    f,
                    row,
                    rows.len(),
                    |row_vals| {
                        rht::transform_row_f32(row_vals, seed, layer, rht::ROLE_DOWN, 0);
                        for v in row_vals.iter_mut() {
                            *v = activation::publish::<E::A>(*v);
                        }
                    },
                );
            }
        } else {
            unsafe { routed::product_arrival(products, down_q8, recipe, cx.scratch_product_arrivals(), f, row, rows.len()) };
        }
    }
}

#[inline(always)]
fn routed_experts_down<L: Isa, E: Elements>(
    _l: L,
    cx: &Context<'_, E>,
    group: [u64; 3],
    _shared: &mut [u8],
) {
    let (h, f, t, b) = (
        cx.dim_h() as usize,
        cx.dim_f() as usize,
        cx.dim_t() as usize,
        cx.dim_b() as usize,
    );
    let block = group[1] as usize;
    let expert = cx.arg_blocks().get([block]);
    let columns = projection::item_rows(group[0], cx.param_rows(), h);
    let ((map, step), experts, records) = ((cx.arg_map(), cx.arg_step()), cx.arg_expert_down(), cx.arg_records_down());
    let slot = routed::expert_slot(cx.dim_x(), |e| routed::held(|w| map.get([e, w]), |w| step.get([w])), expert);
    let Some(down) = routed::expert_weights(&experts, &records, slot) else {
        return;
    };
    let output = cx.result_0();
    let down_scale = cx.arg_down_scale();
    let ds = routed::expert_scale(cx.dim_ds(), cx.dim_dr(), |e, r| down_scale.get([e, r]), expert);
    let order = cx.arg_order().row([block, 0]);
    let live = routed::block_rows(order);
    if live > 0
        && cx.dim_t() >= 8
        && cx.param_int8() == 1
        && cx.param_bf16_tiles() == 1
        && down.quantized()
        && seismic::cpu::amx::available()
    {
        let block_stride = seismic::cpu::amx::a_tiles_bytes(t, f);
        let a_bytes = seismic::cpu::amx::a_tiles_bytes(live, f);
        // SAFETY: `routed_experts_expand` packed every completed product row of
        // this block into `down_a_tiles` once before this launch.
        let a_tiles = unsafe { cx.scratch_down_a_tiles().slice::<u8>(block * block_stride, a_bytes) };
        let mut scaled = [0.0f32; projection::MAX_ROWS];
        seismic::cpu::amx::tile_bf16_stream(
            &down,
            columns.start,
            columns.len(),
            a_tiles,
            live,
            |lane, projected| {
                // SAFETY: each work item writes its own channels of its own block's rows.
                let out = unsafe { output.span_mut([block, lane, columns.start], columns.len()) };
                if cx.dim_ds() == 0 {
                    activation::store::<E::A>(projected, out);
                } else {
                    let buf = &mut scaled[..columns.len()];
                    buf.copy_from_slice(projected);
                    ds.apply(columns.start, buf);
                    activation::store::<E::A>(buf, out);
                }
            },
        );
        return;
    }
    // SAFETY: the expand launch wrote and formed every live row before this
    // launch.
    let product = unsafe { cx.scratch_edw_rows().slice::<f32>(0, b * t * f) };
    let blocks = seismic::cpu::quant::blocks(f);
    let quantized = (cx.param_int8() == 1).then(|| unsafe {
        cx.scratch_edw_quantized()
            .slice::<seismic::cpu::quant::Q8Block>(0, b * t * blocks)
    });
    if live >= 2 && down.is_trellis() && down.tiled() {
        if let Some(q8_all) = quantized {
            let n_cols = columns.len();
            let first_row = block * t;
            routed::trellis_single_contiguous(
                &down,
                columns.start,
                n_cols,
                &q8_all[first_row * blocks..(first_row + live) * blocks],
                live,
                blocks,
                |proj_all| {
                    for lane in 0..live {
                        let projected = &mut proj_all[lane * n_cols..(lane + 1) * n_cols];
                        ds.apply(columns.start, projected);
                        let out = unsafe { output.span_mut([block, lane, columns.start], n_cols) };
                        activation::store::<E::A>(projected, out);
                    }
                },
            );
            return;
        }
    }
    let mut projected = [0.0f32; projection::MAX_ROWS];
    let projected = &mut projected[..columns.len()];
    for lane in 0..live {
        let at = (block * t + lane) * f;
        let row = block * t + lane;
        let q8 = quantized.map(|q8| &q8[row * blocks..(row + 1) * blocks]);
        projection::project_arithmetic(&down, columns.start, &product[at..at + f], q8, projected);
        ds.apply(columns.start, projected);
        // SAFETY: each work item writes its own channels of its own block's rows.
        let out = unsafe { output.span_mut([block, lane, columns.start], columns.len()) };
        activation::store::<E::A>(projected, out);
    }
}
