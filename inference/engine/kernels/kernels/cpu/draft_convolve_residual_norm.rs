// draft_convolve_residual_norm on CPU (contract and portable body in
// dflash.seismic): one work item per row, computing residual + half-1
// convolution and RMS-normalizing in one pass.

use lib::core::activation;
use lib::projection::projection;

#[inline(always)]
fn draft_convolve_residual_norm<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let (groups, channels, taps) = (cx.dim_g() as usize, cx.dim_c() as usize, cx.dim_k() as usize);
    let width = groups * channels;
    if width == 0 {
        return;
    }
    let position = row % cx.arg_block() as usize;
    let (dynamic, base, output) = (cx.arg_dynamic(), cx.arg_base(), cx.arg_output());
    let residual = cx.arg_residual().row([row, 0]);
    let (next_buf, rest) = shared.split_at_mut(4 * width);
    let (norm_buf, features_buf) = rest.split_at_mut(4 * width);
    let sums = seismic::cpu::tensor::floats(next_buf, width);
    let features = seismic::cpu::tensor::floats(features_buf, width);
    sums.fill(0.0);
    for offset in 0..taps.min(position + 1) {
        let base_row = base.row([1, offset, 0]);
        let out_row = output.row([row - offset, 0]);
        for (g, ((sum_group, base_group), out_group)) in sums
            .chunks_exact_mut(channels)
            .zip(base_row.chunks_exact(channels))
            .zip(out_row.chunks_exact(channels))
            .enumerate()
        {
            let dyn_val = dynamic.get([row, 1, offset, g]);
            for ((sum, &base_val), &out_val) in sum_group.iter_mut().zip(base_group).zip(out_group) {
                *sum = (base_val + dyn_val).mul_add(out_val, *sum);
            }
        }
    }
    for (sum, &res) in sums.iter_mut().zip(residual) {
        *sum = res + *sum;
    }
    // SAFETY: each work item writes its own row.
    unsafe { cx.result_0().row_mut([row, 0]) }.store(sums);
    let weights = cx.arg_norm();
    projection::form_input::<E::A>(sums, Some(&weights), cx.arg_epsilon(), norm_buf, features);
    // SAFETY: each work item writes its own row.
    activation::store::<E::A>(features, unsafe { cx.result_1().row_mut([row, 0]) });
}
