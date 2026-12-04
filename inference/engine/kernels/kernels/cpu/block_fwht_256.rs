// block_fwht_256 on CPU (contract and portable body in routed.seismic):
// work item (block, row, 0) transforms one 256-element slice of `input[row]`
// in FP32 with deterministic SplitMix64 signs and 8-stage Sylvester butterfly,
// scales by 1/16, and stores narrowed to `E::A` in `result[row]`.

use lib::core::rht;

#[inline(always)]
fn block_fwht_256<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let block = group[0] as usize;
    let row = group[1] as usize;
    let col = block * rht::BLOCK_SIZE;
    let mut buf = [0.0f32; rht::BLOCK_SIZE];
    seismic::cpu::tensor::widen_row::<E::A>(cx.arg_input().span([row, col], rht::BLOCK_SIZE), &mut buf);
    let block_idx = cx.arg_block_offset().wrapping_add(block as u32);
    rht::transform_block_f32(&mut buf, cx.arg_seed(), cx.arg_layer(), cx.arg_role(), block_idx);
    // SAFETY: each work item writes its own (row, block) 256-element slice.
    let mut out = unsafe { cx.arg_result().span_mut([row, col], rht::BLOCK_SIZE) };
    for (target, &val) in out.iter_mut().zip(buf.iter()) {
        target.set(val);
    }
}
