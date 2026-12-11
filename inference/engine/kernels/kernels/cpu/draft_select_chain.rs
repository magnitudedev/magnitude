// draft_select_chain on CPU (contract and portable body in dflash.seismic):
// one work item per slot runs all P ordered steps, decoding each predecessor
// row directly from `table` and feeding each step's chosen token into the next.

use lib::core::{activation, reduce};

#[inline(always)]
fn draft_select_chain<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let slot = group[0] as usize;
    let (steps, slots, count, rank, vocab) = (
        cx.dim_p() as usize,
        cx.dim_s() as usize,
        cx.dim_k() as usize,
        cx.dim_r() as usize,
        cx.dim_v() as usize,
    );
    if steps == 0 || count == 0 {
        return;
    }
    let values = seismic::cpu::tensor::floats(shared, 3 * rank);
    let (joint, rest) = values.split_at_mut(rank);
    let (hidden, successor) = rest.split_at_mut(rank);
    let mut prev = cx.arg_anchors().get([slot, 0]);
    for step in 0..steps {
        let row = step * slots + slot;
        if prev >= 0 && (prev as usize) < vocab {
            cx.arg_table().decode_row(prev as usize, joint);
            for value in joint.iter_mut() {
                *value = activation::publish::<E::A>(*value);
            }
        } else {
            joint.fill(0.0);
        }
        activation::widen::<E::A>(cx.arg_hidden().row([row, 0]), hidden);
        for (value, hidden) in joint.iter_mut().zip(hidden.iter()) {
            *value *= hidden;
        }
        let (mut best, mut chosen) = (f32::NEG_INFINITY, row * count);
        for candidate in 0..count {
            let at = row * count + candidate;
            activation::widen::<E::A>(cx.arg_successor().row([at, 0]), successor);
            let score = reduce::dot(joint, successor) + cx.arg_unary().get([row, candidate]);
            if score > best {
                best = score;
                chosen = at;
            }
        }
        let token = cx.arg_candidates().get([chosen, 0]);
        let valid = token >= 0 && (token as usize) < vocab;
        // SAFETY: each work item owns its slot's rows across all steps.
        unsafe {
            cx.arg_selection().set([row, 0], if valid { token } else { 0 });
            cx.arg_selection().set([row, 1], if valid { 0 } else { 2 });
        }
        prev = if valid { token } else { -1 };
    }
}
