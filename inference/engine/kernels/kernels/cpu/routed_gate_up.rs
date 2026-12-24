// routed_gate_up on CPU (contract and portable body in routed.seismic).
// The operator's form launch forms each normalized row as F32 (`rows`) and
// its Q8 blocks. `routed_gate_up_rows`: work item (x, y) owns feature
// block x of ROWS features of choice y = (m, k), whose expert gate/up rows it
// expands against row m: the `glu` of gs * gate and us * up, the scales the
// choice's expert's, 1 where a port is absent.

use lib::core::{functions, rht};
use lib::projection::projection;
use lib::routed::routed;

#[inline(always)]
fn routed_gate_up_input<E: Elements>(cx: &Context<'_, E>, row: usize, out: &mut [f32], _shared: &mut [u8]) {
    projection::flat_values(&cx.arg_normalized(), row, out.len(), 0..out.len(), out);
    rht::transform_row_mode_published::<E::A>(out, cx.dim_rht() as u32);
}

#[inline(always)]
fn routed_gate_up_rows<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let (m, h, k, f) = (cx.dim_m() as usize, cx.dim_h() as usize, cx.dim_k() as usize, cx.dim_f() as usize);
    let rows = projection::item_rows(group[0], cx.param_rows(), f);
    if rows.is_empty() {
        return;
    }
    let (row, slot) = (group[1] as usize / k, group[1] as usize % k);
    // SAFETY: the form launch (or the operand's producer) wrote every row before this launch.
    let staged = unsafe { cx.scratch_rows().slice::<f32>(0, m * h) };
    let blocks = seismic::cpu::quant::blocks(h);
    let q8 = (cx.param_int8() == 1).then(|| unsafe {
        &cx.scratch_quantized().slice::<seismic::cpu::quant::Q8Block>(0, m * blocks)[row * blocks..(row + 1) * blocks]
    });
    let expert = cx.arg_routes().get([row, slot]);
    let sources = cx.arg_sources();
    let (gate_scale, up_scale) = (cx.arg_gate_scale(), cx.arg_up_scale());
    // SAFETY: each work item writes its own features of its own choice.
    let mut out = unsafe { cx.result_0().span_mut([row, slot, rows.start], rows.len()) };
    // A choice its slot map names no record for reads none: a zero product.
    let Some(place) = routed::decode_source(cx.dim_xs(), || sources.get([0, row, slot]), expert) else {
        out.fill(0.0);
        return;
    };
    let (bank_gate, tier_gate, bank_up, tier_up) =
        (cx.arg_expert_gate(), cx.arg_tier_gate(), cx.arg_expert_up(), cx.arg_tier_up());
    let (gate, up) = (place.of(&bank_gate, &tier_gate), place.of(&bank_up, &tier_up));
    routed::expand_into::<E::A>(
        &gate,
        &up,
        rows.start,
        &staged[row * h..(row + 1) * h],
        q8,
        cx.arg_activation(),
        functions::glu_limit(cx.dim_lb()),
        routed::expert_scale(cx.dim_gs(), cx.dim_gr(), |e, r| gate_scale.get([e, r]), expert),
        routed::expert_scale(cx.dim_us(), cx.dim_ur(), |e, r| up_scale.get([e, r]), expert),
        out,
    );
}
