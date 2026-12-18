// delta_product_step on CPU (contract and portable body `delta_product_rows`
// in recurrent.seismic): row-sequential Gated DeltaProduct over
// `delta_product::DeltaProduct`, emitting each gated row's operand
// (`projection::emit`) for the output projection in the forms its graph pairs.

use lib::projection::projection;
use lib::recurrent::delta_product;

#[inline(always)]
fn delta_product_step<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    delta_product::delta_product!(cx).step(group, cx.param_rows(), shared);
}

#[inline(always)]
fn delta_product_step_gate<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let norm = cx.arg_recurrent_norm();
    let (row, gated) = (group[0] as usize, cx.result_0());
    delta_product::delta_product!(cx).gate(
        row,
        |out| norm.decode_row(0, out),
        cx.arg_epsilon(),
        cx.arg_gate_function(),
        &gated,
        shared,
    );
    if cx.emits_result_0_rows() {
        let width = (cx.dim_nv() * cx.dim_dv()) as usize;
        // SAFETY: the emitted operand's buffers; this item stored the whole
        // row, which arrives once.
        unsafe {
            projection::emit(
                cx.scratch_result_0_rows(),
                cx.emits_result_0_quantized().then(|| cx.scratch_result_0_quantized()),
                cx.recipe_result_0_rows(),
                cx.scratch_result_0_arrivals(),
                width,
                row,
                width,
                |out| projection::stage_heads::<E::A>(&gated, row, out),
            )
        };
    }
}
