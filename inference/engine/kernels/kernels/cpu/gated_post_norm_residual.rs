// gated_post_norm_residual on CPU (contract and portable body in
// residual.seismic): one work item per output row, which normalizes its
// projected row and combines it with its `out_rows` residual row under the
// precomputed per-channel residual gate (`gate`) and branch-gated `norm`, all F32.

use lib::core::reduce;

#[inline(always)]
fn gated_post_norm_residual<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let d = cx.dim_d() as usize;
    let (norm_bytes, gate_bytes) = shared.split_at_mut(4 * d);
    let norm = seismic::cpu::tensor::floats(norm_bytes, d);
    let gate = seismic::cpu::tensor::floats(gate_bytes, d);
    cx.arg_norm().decode_row(0, norm);
    cx.arg_gate().decode_row(0, gate);
    let projected = &cx.arg_projected().row([row, 0])[..d];
    let source = cx.arg_out_rows().get([row]) as usize;
    let residual = &cx.arg_residual().row([source, 0])[..d];
    let inverse = reduce::rms_inverse(projected, cx.arg_epsilon());
    // SAFETY: each work item writes its own row.
    unsafe { cx.result_0().row_mut([row, 0]) }.compute(|out| {
        let out = &mut out[..d];
        for i in 0..d {
            out[i] = residual[i] * gate[i] + projected[i] * inverse * norm[i];
        }
    });
}
