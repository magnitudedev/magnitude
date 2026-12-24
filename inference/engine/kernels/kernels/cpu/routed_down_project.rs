// routed_down_project on CPU (contract and portable body in routed.seismic).
// The operator's form launch forms each row's choice products as F32 (`rows`)
// and their Q8 blocks. `routed_down_project_rows`: work item (x, y) owns ROWS
// output channels of choice y = (row, slot), projecting its expert down rows
// into `published[row, slot, columns]` (rounded to A) according to `mode`.

use lib::core::activation;
use lib::projection::projection;
use lib::routed::routed;

#[inline(always)]
fn routed_down_project_rows<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let (m, h, k, f) = (cx.dim_m() as usize, cx.dim_h() as usize, cx.dim_k() as usize, cx.dim_f() as usize);
    let choice = group[1] as usize;
    let (row, slot) = (choice / k, choice % k);
    let columns = projection::item_rows(group[0], cx.param_rows(), h);
    let sources = cx.arg_sources();
    let routes = cx.arg_routes();
    let expert = routes.get([row, slot]);
    let record = routed::decode_source(
        cx.dim_xs(),
        || sources.get([0, row, slot]),
        expert,
    );
    let mode = cx.arg_mode();
    let active = match mode {
        2 => record.is_some(),
        3 => {
            let flight = cx.dim_flight();
            if flight == 0 || record.is_none() {
                false
            } else {
                let step = cx.arg_step();
                let q = u64::from(step.get([crate::constants::STEP_LOW as usize]) as u32)
                    | (u64::from(step.get([crate::constants::STEP_HIGH as usize]) as u32) << 32);
                let ring_slot = (q % flight) as usize;
                let word = crate::constants::ROUTING_SOURCE(cx.dim_p(), choice as u64) as usize;
                cx.arg_routing().get([ring_slot, word]) == -1
            }
        }
        _ => true,
    };
    if !active {
        return;
    }
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * k * f) };
    let blocks = seismic::cpu::quant::blocks(f);
    let quantized = (cx.param_int8() == 1)
        .then(|| unsafe { cx.scratch_quantized().slice::<seismic::cpu::quant::Q8Block>(0, m * k * blocks) });
    let (down, tier, down_scale) = (cx.arg_expert_down(), cx.arg_tier_down(), cx.arg_down_scale());
    let mut projected = [0.0f32; projection::MAX_ROWS];
    let projected = &mut projected[..columns.len()];
    if mode == 1 && !matches!(record, Some(routed::Place::Bank(_))) {
        projected.fill(0.0);
    } else {
        match record {
            Some(place) => {
                let down = place.of(&down, &tier);
                let q8 = quantized.map(|q8| &q8[choice * blocks..(choice + 1) * blocks]);
                projection::project_arithmetic(&down, columns.start, &staged[choice * f..(choice + 1) * f], q8, projected);
                routed::expert_scale(cx.dim_ds(), cx.dim_dr(), |e, r| down_scale.get([e, r]), expert)
                    .apply(columns.start, projected);
            }
            None => projected.fill(0.0),
        }
    }
    // SAFETY: each work item writes its own channels of its own (row, slot).
    let out = unsafe { cx.arg_published().span_mut([row, slot, columns.start], columns.len()) };
    activation::store::<E::A>(projected, out);
}
