// delta_product_chunk on CPU (contract and portable body `delta_product_rows`
// in recurrent.seismic): staged inputs + 16-substep WY / row-sequential scan +
// GateBeforeNorm output gating over `delta_product::DeltaProduct`.

use lib::recurrent::delta_product;

#[inline(always)]
fn delta_product_chunk_inputs<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    delta_product::delta_product!(cx).chunk_inputs(group[0] as usize, cx.scratch_inputs());
}

#[inline(always)]
fn delta_product_chunk_scan<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    delta_product::delta_product!(cx).chunk_scan(group, cx.param_rows(), cx.scratch_inputs(), shared);
}

#[inline(always)]
fn delta_product_chunk_gate<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let norm = cx.arg_recurrent_norm();
    delta_product::delta_product!(cx).gate(
        group[0] as usize,
        |out| norm.decode_row(0, out),
        cx.arg_epsilon(),
        cx.arg_gate_function(),
        &cx.result_0(),
        shared,
    );
}
