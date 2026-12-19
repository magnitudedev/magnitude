// selection_logprobs on CPU (contract and portable body in sampling.seismic):
// one work item per row.

use lib::core::reduce;

#[inline(always)]
fn selection_logprobs<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let row = group[0] as usize;
    let line = cx.arg_logits().row([row, 0]);
    let maximum = reduce::max(line);
    let normalizer = maximum + reduce::sum_exp(line, maximum).ln();
    let selection = cx.arg_selection();
    let selected = if selection.get([row, 1]) == 0 {
        line[selection.get([row, 0]) as usize] - normalizer
    } else {
        f32::NEG_INFINITY
    };
    let top = cx.arg_top().row([row, 0]);
    // SAFETY: each work item writes its own row.
    unsafe {
        cx.arg_logprobs().set([row, 0], selected);
        for (rank, &value) in top.iter().enumerate() {
            cx.arg_logprobs().set([row, rank + 1], value - normalizer);
        }
    }
}
