// The Gated DeltaProduct (GDP) library of the CPU entries
// (`delta_product_step`, `delta_product_chunk`; contracts and portable
// `delta_product_rows` in recurrent.seismic): slot and version lookup, causal
// convolution with SiLU, q/k L2-normalization, clamped log-decay and P-step
// beta gates, successor window publication, row-sequential advance recording
// P-step tape rows, 16-substep WY chunked prefill advance over rectangular
// `[DV, DK]` state, and GateBeforeNorm output gating over
// `recurrent_norm[NV * DV]`.

use super::super::core::{activation, functions, reduce};
use super::versions::{Slot, Slots};
use seismic::cpu::gemm::{sgemm_lower_nn, sgemm_nn, sgemm_nt, sgemm_tn};
use seismic::cpu::slab::SlabTensor;
use seismic::cpu::{math, Dense, Scalars, Scratch, Stored, Tensor, F32};
use std::ops::Range;

/// The operands every Gated DeltaProduct entry reads.
pub struct DeltaProduct<'a, A: Dense> {
    pub projection: Tensor<'a, A, 2>,
    pub convolution: Tensor<'a, F32, 2>,
    pub rate: Tensor<'a, F32, 1>,
    pub time_bias: Tensor<'a, F32, 1>,
    pub segments: Scalars<'a, i32, 2>,
    pub stop: Scalars<'a, i32, 1>,
    pub previous_bank: Scalars<'a, i32, 1>,
    pub previous_tape: Scalars<'a, i32, 1>,
    pub following_bank: Scalars<'a, i32, 1>,
    pub window: SlabTensor<'a, A, 3>,
    pub delta: SlabTensor<'a, F32, 4>,
    pub tape: SlabTensor<'a, F32, 3>,
    /// The raw outputs, [M, NV, DV] F32 values rounded to A.
    pub mixed: Scratch<'a>,
    /// M.
    pub rows: usize,
    /// B.
    pub slots: usize,
    /// NK.
    pub key_heads: usize,
    /// NV.
    pub value_heads: usize,
    /// DK.
    pub dk: usize,
    /// DV.
    pub dv: usize,
    /// P (Householder updates per token).
    pub rank: usize,
    /// C.
    pub taps: usize,
    /// T.
    pub tape_rows: usize,
    pub norm_epsilon: f32,
    pub decay_min: f32,
    pub grouped: bool,
}

macro_rules! delta_product {
    ($cx:expr) => {
        delta_product::DeltaProduct {
            projection: $cx.arg_projection(),
            convolution: $cx.arg_convolution(),
            rate: $cx.arg_rate(),
            time_bias: $cx.arg_time_bias(),
            segments: $cx.arg_segments(),
            stop: $cx.arg_stop(),
            previous_bank: $cx.arg_previous_bank(),
            previous_tape: $cx.arg_previous_tape(),
            following_bank: $cx.arg_following_bank(),
            window: seismic::cpu::slab::SlabTensor::from_bound($cx.arg_window(), $cx.arg_slab_banks() as usize),
            delta: seismic::cpu::slab::SlabTensor::from_bound($cx.arg_delta(), $cx.arg_slab_banks() as usize),
            tape: seismic::cpu::slab::SlabTensor::from_bound($cx.arg_tape(), $cx.arg_slab_banks() as usize),
            mixed: $cx.scratch_mixed(),
            rows: $cx.dim_m() as usize,
            slots: $cx.dim_b() as usize,
            key_heads: $cx.dim_nk() as usize,
            value_heads: $cx.dim_nv() as usize,
            dk: $cx.dim_dk() as usize,
            dv: $cx.dim_dv() as usize,
            rank: $cx.dim_p() as usize,
            taps: $cx.dim_c() as usize,
            tape_rows: $cx.dim_t() as usize,
            norm_epsilon: $cx.arg_norm_epsilon(),
            decay_min: $cx.arg_decay_min(),
            grouped: $cx.arg_grouped(),
        }
    };
}
pub(crate) use delta_product;

const DP_SEQUENTIAL_ROWS: usize = 8;
const DP_WY_STEPS: usize = 16;
const DP_WY_SQ: usize = DP_WY_STEPS * DP_WY_STEPS;

#[inline(always)]
fn state_rows(item: u64, rows: u64, dv: usize) -> Range<usize> {
    let first = (item * rows) as usize;
    first.min(dv)..(first + rows as usize).min(dv)
}

#[inline(always)]
fn scale_row(values: &mut [f32], factor: f32) {
    for v in values.iter_mut() {
        *v *= factor;
    }
}

#[inline(always)]
fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
    use seismic::cpu::reduce::{combine, LANES};
    let full = a.len() / LANES * LANES;
    let mut lanes = [0.0f32; LANES];
    for (ac, bc) in a[..full].chunks_exact(LANES).zip(b[..full].chunks_exact(LANES)) {
        for lane in 0..LANES {
            lanes[lane] = ac[lane].mul_add(bc[lane], lanes[lane]);
        }
    }
    for (lane, (&av, &bv)) in a[full..].iter().zip(&b[full..]).enumerate() {
        lanes[lane] = av.mul_add(bv, lanes[lane]);
    }
    combine(lanes)
}

#[inline(always)]
fn update_row(values: &mut [f32], key: &[f32], residual: f32) {
    for (v, &k) in values.iter_mut().zip(key) {
        *v = residual.mul_add(k, *v);
    }
}

/// Reusable per-worker workspace for 16-substep WY chunked GDP prefill, carved
/// from `delta_product_chunk_scan`'s declared `shared_bytes`:
/// `(min(ROWS, DV) * DK + 16 * (DK + min(ROWS, DV)) * 4 + 4096) * 4`.
struct DpWyWorkspace<'w> {
    decay_mat: &'w mut [[f64; DP_WY_STEPS]; DP_WY_STEPS],
    a_mat_f64: &'w mut [[f64; DP_WY_STEPS]; DP_WY_STEPS],
    t_mat: &'w mut [[f64; DP_WY_STEPS]; DP_WY_STEPS],
    a_mat: &'w mut [f32],
    t_b: &'w mut [f32],
    t_bg: &'w mut [f32],
    qk_g: &'w mut [f32],
    q_buf: &'w mut [f32],
    k_buf: &'w mut [f32],
    w_k: &'w mut [f32],
    v_buf: &'w mut [f32],
    u_corr: &'w mut [f32],
    o_buf: &'w mut [f32],
}

impl<'w> DpWyWorkspace<'w> {
    #[inline(always)]
    fn from_bytes(bytes: &'w mut [u8], dk: usize, nr: usize) -> Self {
        let align_pad = bytes.as_ptr().align_offset(std::mem::align_of::<f64>());
        let aligned = &mut bytes[align_pad..];
        let f64_bytes = 3 * std::mem::size_of::<[[f64; DP_WY_STEPS]; DP_WY_STEPS]>();
        let f32_floats = 4 * DP_WY_SQ + 3 * DP_WY_STEPS * (dk + nr);
        let needed = f64_bytes + f32_floats * 4;
        assert!(
            aligned.len() >= needed,
            "GDP WY workspace needs {needed} bytes (pad {align_pad}) for dk={dk}, nr={nr}; got {}",
            aligned.len()
        );
        let (f64_raw, f32_raw) = aligned[..needed].split_at_mut(f64_bytes);
        // SAFETY: every bit pattern is a valid `f64` and `f64_raw` is 8-byte aligned.
        let (head, mats, tail) = unsafe { f64_raw.align_to_mut::<[[f64; DP_WY_STEPS]; DP_WY_STEPS]>() };
        assert!(head.is_empty() && tail.is_empty() && mats.len() == 3);
        let [decay_mat, a_mat_f64, t_mat] = mats else {
            unreachable!();
        };
        let f32s = seismic::cpu::tensor::floats(f32_raw, f32_floats);
        let (a_mat, rest) = f32s.split_at_mut(DP_WY_SQ);
        let (t_b, rest) = rest.split_at_mut(DP_WY_SQ);
        let (t_bg, rest) = rest.split_at_mut(DP_WY_SQ);
        let (qk_g, rest) = rest.split_at_mut(DP_WY_SQ);
        let (q_buf, rest) = rest.split_at_mut(DP_WY_STEPS * dk);
        let (k_buf, rest) = rest.split_at_mut(DP_WY_STEPS * dk);
        let (w_k, rest) = rest.split_at_mut(DP_WY_STEPS * dk);
        let (v_buf, rest) = rest.split_at_mut(DP_WY_STEPS * nr);
        let (u_corr, o_buf) = rest.split_at_mut(DP_WY_STEPS * nr);
        Self {
            decay_mat,
            a_mat_f64,
            t_mat,
            a_mat,
            t_b,
            t_bg,
            qk_g,
            q_buf,
            k_buf,
            w_k,
            v_buf,
            u_corr,
            o_buf,
        }
    }
}

#[inline(always)]
fn loses_f32_normal(v: f64) -> bool {
    let a = v.abs();
    !v.is_finite() || (a > 0.0 && (a < f32::MIN_POSITIVE as f64 || a > f32::MAX as f64))
}

impl<'a, A: Dense> DeltaProduct<'a, A> {
    #[inline(always)]
    pub fn channels(&self) -> usize {
        (1 + self.rank) * self.key_heads * self.dk + self.rank * self.value_heads * self.dv
    }

    #[inline(always)]
    pub fn staged_width(&self) -> usize {
        self.channels() + (1 + self.rank) * self.value_heads
    }

    #[inline(always)]
    fn slots(&self) -> Slots<'a> {
        Slots {
            segments: self.segments,
            stop: self.stop,
            previous_bank: self.previous_bank,
            previous_tape: self.previous_tape,
            following_bank: self.following_bank,
            count: self.slots,
        }
    }

    #[inline(always)]
    fn key_head(&self, head: usize) -> usize {
        if self.grouped {
            head * self.key_heads / self.value_heads
        } else {
            head % self.key_heads
        }
    }

    #[inline(always)]
    fn records_key(&self, head: usize) -> bool {
        if self.grouped {
            head == 0 || self.key_head(head - 1) != self.key_head(head)
        } else {
            head < self.key_heads
        }
    }

    #[inline(always)]
    fn gate_column(&self, head: usize) -> usize {
        self.channels() + head * self.dv
    }

    #[inline(always)]
    fn alpha_column(&self, head: usize) -> usize {
        self.channels() + self.value_heads * self.dv + head
    }

    #[inline(always)]
    fn beta_column(&self, step: usize, head: usize) -> usize {
        self.channels() + self.value_heads * self.dv + self.value_heads + step * self.value_heads + head
    }

    #[inline(always)]
    fn tape_u(&self, step: usize, head: usize, state_row: usize) -> usize {
        (step * self.value_heads + head) * self.dv + state_row
    }

    #[inline(always)]
    fn tape_k(&self, step: usize, key_head: usize) -> usize {
        self.rank * self.value_heads * self.dv + (step * self.key_heads + key_head) * self.dk
    }

    #[inline(always)]
    fn tape_d(&self, head: usize) -> usize {
        self.rank * self.value_heads * self.dv + self.rank * self.key_heads * self.dk + head
    }

    #[inline(always)]
    fn raw_row(&self, slot: &Slot, position: isize) -> Stored<'a, A> {
        if position < 0 {
            self.window
                .stored([slot.source, slot.taped + self.taps - 1 - position.unsigned_abs(), 0])
        } else {
            self.projection.stored([slot.lo + position as usize, 0])
        }
    }

    #[inline(always)]
    fn convolve(&self, slot: &Slot, local: usize, channels: Range<usize>, out: &mut [f32]) {
        let out = &mut out[..channels.len()];
        let last = self.taps - 1;
        if self.taps == 4 {
            let r0 = &self.raw_row(slot, local as isize - 3).storage()[channels.clone()];
            let r1 = &self.raw_row(slot, local as isize - 2).storage()[channels.clone()];
            let r2 = &self.raw_row(slot, local as isize - 1).storage()[channels.clone()];
            let r3 = &self.raw_row(slot, local as isize).storage()[channels.clone()];
            let base = channels.start;
            for (i, target) in out.iter_mut().enumerate() {
                let c = base + i;
                let acc = self.convolution.get([c, 3]) * A::widen(r3[i]);
                let acc = self.convolution.get([c, 0]).mul_add(A::widen(r0[i]), acc);
                let acc = self.convolution.get([c, 1]).mul_add(A::widen(r1[i]), acc);
                *target = self.convolution.get([c, 2]).mul_add(A::widen(r2[i]), acc);
            }
            math::silu_inplace(out);
            return;
        }
        let current = &self.raw_row(slot, local as isize).storage()[channels.clone()];
        for ((target, channel), value) in out.iter_mut().zip(channels.clone()).zip(current) {
            *target = self.convolution.get([channel, last]) * A::widen(*value);
        }
        for tap in 0..last {
            let previous = &self
                .raw_row(slot, local as isize + tap as isize - last as isize)
                .storage()[channels.clone()];
            for ((target, channel), value) in out.iter_mut().zip(channels.clone()).zip(previous) {
                *target = self.convolution.get([channel, tap]).mul_add(A::widen(*value), *target);
            }
        }
        math::silu_inplace(out);
    }

    #[inline(always)]
    fn normalize(&self, values: &mut [f32], query: bool) {
        let mut inverse = math::rsqrt(reduce::sum_squares(values) + self.norm_epsilon);
        if query {
            inverse *= math::rsqrt(self.dk as f32);
        }
        for value in values.iter_mut() {
            *value *= inverse;
        }
    }

    #[inline(always)]
    fn gates(&self, row: usize, head: usize, betas: &mut [f32]) -> f32 {
        let alpha = self.projection.get([row, self.alpha_column(head)]);
        let shifted = alpha + self.time_bias.get([head]);
        let log_decay = (self.rate.get([head]) * math::softplus(shifted)).max(self.decay_min);
        let factor = math::exp(log_decay);
        for (p, b) in betas[..self.rank].iter_mut().enumerate() {
            *b = math::sigmoid(self.projection.get([row, self.beta_column(p, head)]));
        }
        factor
    }

    #[inline(always)]
    fn publish_window(&self, slot: &Slot, head: usize) {
        let (nk, nv, dk, dv, p) = (self.key_heads, self.value_heads, self.dk, self.dv, self.rank);
        let last = self.taps - 1;
        let v_base = (1 + p) * nk * dk;
        for tap in 0..last + slot.recorded(self.tape_rows) {
            let source = self.raw_row(slot, (slot.stop + tap) as isize - last as isize);
            for step in 0..p {
                let channel = v_base + (step * nv + head) * dv;
                // SAFETY: each value head copies its own channels into the successor bank.
                let mut target = unsafe { self.window.span_mut([slot.target, tap, channel], dv) };
                target.move_stored(source.part(channel..channel + dv));
            }
            for kh in (head..nk).step_by(nv) {
                let q_ch = kh * dk;
                // SAFETY: key heads congruent to `head` mod `nv` are disjoint across value heads.
                let mut target = unsafe { self.window.span_mut([slot.target, tap, q_ch], dk) };
                target.move_stored(source.part(q_ch..q_ch + dk));
                for step in 0..p {
                    let k_ch = nk * dk + (step * nk + kh) * dk;
                    // SAFETY: as above.
                    let mut target = unsafe { self.window.span_mut([slot.target, tap, k_ch], dk) };
                    target.move_stored(source.part(k_ch..k_ch + dk));
                }
            }
        }
    }

    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    unsafe fn raw_mut(&self, row: usize, head: usize, rows: &Range<usize>) -> &'a mut [f32] {
        let at = (row * self.value_heads + head) * self.dv + rows.start;
        unsafe { self.mixed.slice_mut::<f32>(4 * at, rows.len()) }
    }

    #[inline(always)]
    fn publish_state(&self, slot: &Slot, head: usize, rows: &Range<usize>, state: &[f32]) {
        let dk = self.dk;
        for (index, row) in rows.clone().enumerate() {
            // SAFETY: each work item publishes its own state rows of the head.
            let mut target = unsafe { self.delta.row_mut([slot.target, head, row, 0]) };
            target.store(&state[index * dk..(index + 1) * dk]);
        }
    }

    #[inline(always)]
    fn publish_state_transposed(
        &self,
        slot: &Slot,
        head: usize,
        rows: &Range<usize>,
        s_t: &[f32],
        nr: usize,
        row_buf: &mut [f32],
    ) {
        let dk = self.dk;
        let buf = &mut row_buf[..dk];
        for (index, row) in rows.clone().enumerate() {
            for d in 0..dk {
                buf[d] = s_t[d * nr + index];
            }
            // SAFETY: each work item publishes its own state rows of the head.
            let mut target = unsafe { self.delta.row_mut([slot.target, head, row, 0]) };
            target.store(buf);
        }
    }

    #[inline(always)]
    fn load_version_row_major(&self, slot: &Slot, head: usize, rows: &Range<usize>, state: &mut [f32]) {
        let (dk, p) = (self.dk, self.rank);
        let key_head = self.key_head(head);
        for (index, row) in rows.clone().enumerate() {
            state[index * dk..(index + 1) * dk].copy_from_slice(self.delta.row([slot.source, head, row, 0]));
        }
        for entry in 0..slot.taped {
            let tape = self.tape.row([slot.source, entry, 0]);
            let factor = tape[self.tape_d(head)];
            for index in 0..rows.len() {
                scale_row(&mut state[index * dk..(index + 1) * dk], factor);
            }
            for step in 0..p {
                let key = &tape[self.tape_k(step, key_head)..][..dk];
                for (index, row) in rows.clone().enumerate() {
                    let u = tape[self.tape_u(step, head, row)];
                    update_row(&mut state[index * dk..(index + 1) * dk], key, u);
                }
            }
        }
    }

    /// `delta_product_step` launch: work item `(value head, state-row block, slot)`.
    #[inline(always)]
    pub fn step(&self, group: [u64; 3], block_rows: u64, shared: &mut [u8]) {
        let head = group[0] as usize;
        let rows = state_rows(group[1], block_rows, self.dv);
        let slot = self.slots().slot(group[2] as usize);
        if slot.lo == slot.hi {
            return;
        }
        if rows.start == 0 {
            self.publish_window(&slot, head);
        }
        let (nk, nv, dk, dv, p) = (self.key_heads, self.value_heads, self.dk, self.dv, self.rank);
        let nr = rows.len();
        let total_floats = nr * dk + (1 + p) * dk + p * nr + p;
        let floats = seismic::cpu::tensor::floats(shared, total_floats);
        let (state, rest) = floats.split_at_mut(nr * dk);
        let (query, rest) = rest.split_at_mut(dk);
        let (keys, rest) = rest.split_at_mut(p * dk);
        let (values, betas) = rest.split_at_mut(p * nr);

        self.load_version_row_major(&slot, head, &rows, state);
        let publish = slot.publish();
        let recorded = slot.recorded(self.tape_rows);
        if publish == slot.lo {
            self.publish_state(&slot, head, &rows, state);
        }

        let key_head = self.key_head(head);
        let records = rows.start == 0;
        let records_key = records && self.records_key(head);
        let v_base = (1 + p) * nk * dk;

        for row in slot.lo..slot.hi {
            let local = row - slot.lo;
            self.convolve(&slot, local, key_head * dk..(key_head + 1) * dk, query);
            self.normalize(query, true);
            for step in 0..p {
                let k_ch = nk * dk + (step * nk + key_head) * dk;
                let k_dst = &mut keys[step * dk..(step + 1) * dk];
                self.convolve(&slot, local, k_ch..k_ch + dk, k_dst);
                self.normalize(k_dst, false);
                let v_ch = v_base + (step * nv + head) * dv;
                let v_dst = &mut values[step * nr..(step + 1) * nr];
                self.convolve(&slot, local, v_ch + rows.start..v_ch + rows.end, v_dst);
            }
            let factor = self.gates(row, head, betas);

            let entry = (row >= publish && row - publish < recorded).then(|| row - publish);
            if let Some(entry) = entry {
                // SAFETY: each head's first work item writes its decay and key
                // (when key recorder); each work item writes its own state-row u.
                unsafe {
                    if records {
                        self.tape.span_mut([slot.target, entry, self.tape_d(head)], 1).set(0, factor);
                    }
                    if records_key {
                        for step in 0..p {
                            self.tape
                                .span_mut([slot.target, entry, self.tape_k(step, key_head)], dk)
                                .store(&keys[step * dk..(step + 1) * dk]);
                        }
                    }
                }
            }
            // SAFETY: each work item writes its own state rows of the head.
            let mixed = unsafe { self.raw_mut(row, head, &rows) };
            for index in 0..nr {
                let s_row = &mut state[index * dk..(index + 1) * dk];
                scale_row(s_row, factor);
                for step in 0..p {
                    let k = &keys[step * dk..(step + 1) * dk];
                    let remembered = dot_lanes(s_row, k);
                    let residual = (values[step * nr + index] - remembered) * betas[step];
                    if let Some(entry) = entry {
                        // SAFETY: disjoint (step, head, state_row) slot in target tape.
                        unsafe {
                            self.tape
                                .span_mut([slot.target, entry, self.tape_u(step, head, rows.start + index)], 1)
                                .set(0, residual);
                        }
                    }
                    update_row(s_row, k, residual);
                }
                let output = dot_lanes(s_row, query);
                mixed[index] = activation::publish::<A>(output);
            }
            if row + 1 == publish {
                self.publish_state(&slot, head, &rows, state);
            }
        }
    }

    /// `delta_product_chunk_inputs` launch: stages row `row` into `inputs`.
    #[inline(always)]
    pub fn chunk_inputs(&self, row: usize, inputs: Scratch<'a>) {
        let Some(slot) = self.slots().slot_of_row(row) else {
            return;
        };
        let (nk, nv, dk, p) = (self.key_heads, self.value_heads, self.dk, self.rank);
        let ch = self.channels();
        let stride = self.staged_width();
        let local = row - slot.lo;
        // SAFETY: each work item writes its own row of the scratch.
        let staged = unsafe { inputs.slice_mut::<f32>(4 * row * stride, stride) };
        self.convolve(&slot, local, 0..ch, &mut staged[..ch]);
        for kh in 0..nk {
            self.normalize(&mut staged[kh * dk..(kh + 1) * dk], true);
        }
        for step in 0..p {
            for kh in 0..nk {
                let base = nk * dk + (step * nk + kh) * dk;
                self.normalize(&mut staged[base..base + dk], false);
            }
        }
        let (factors, betas_all) = staged[ch..].split_at_mut(nv);
        for head in 0..nv {
            let alpha = self.projection.get([row, self.alpha_column(head)]);
            let shifted = alpha + self.time_bias.get([head]);
            let log_decay = (self.rate.get([head]) * math::softplus(shifted)).max(self.decay_min);
            factors[head] = math::exp(log_decay);
            for step in 0..p {
                betas_all[step * nv + head] = math::sigmoid(self.projection.get([row, self.beta_column(step, head)]));
            }
        }
    }

    /// Row-sequential advance over `seq_start..slot.hi` reading pre-staged
    /// inputs from `staged` (matching `delta_product_step`'s exact bits).
    #[inline(always)]
    fn advance_staged_sequential(
        &self,
        slot: &Slot,
        seq_start: usize,
        head: usize,
        rows: &Range<usize>,
        state: &mut [f32],
        staged: &[f32],
    ) {
        let (nk, nv, dk, dv, p) = (self.key_heads, self.value_heads, self.dk, self.dv, self.rank);
        let ch = self.channels();
        let stride = self.staged_width();
        let key_head = self.key_head(head);
        let publish = slot.publish();
        let recorded = slot.recorded(self.tape_rows);
        let records = rows.start == 0;
        let records_key = records && self.records_key(head);
        let v_base = (1 + p) * nk * dk;
        let nr = rows.len();

        for row in seq_start..slot.hi {
            let row_in = &staged[row * stride..(row + 1) * stride];
            let query = &row_in[key_head * dk..(key_head + 1) * dk];
            let factor = row_in[ch + head];

            let entry = (row >= publish && row - publish < recorded).then(|| row - publish);
            if let Some(entry) = entry {
                // SAFETY: disjoint tape slices per head / key recorder.
                unsafe {
                    if records {
                        self.tape.span_mut([slot.target, entry, self.tape_d(head)], 1).set(0, factor);
                    }
                    if records_key {
                        for step in 0..p {
                            let k = &row_in[nk * dk + (step * nk + key_head) * dk..][..dk];
                            self.tape
                                .span_mut([slot.target, entry, self.tape_k(step, key_head)], dk)
                                .store(k);
                        }
                    }
                }
            }
            // SAFETY: each work item writes its own state rows of the head.
            let mixed = unsafe { self.raw_mut(row, head, rows) };
            for index in 0..nr {
                let s_row = &mut state[index * dk..(index + 1) * dk];
                scale_row(s_row, factor);
                for step in 0..p {
                    let k = &row_in[nk * dk + (step * nk + key_head) * dk..][..dk];
                    let v = row_in[v_base + (step * nv + head) * dv + rows.start + index];
                    let beta = row_in[ch + nv + step * nv + head];
                    let remembered = dot_lanes(s_row, k);
                    let residual = (v - remembered) * beta;
                    if let Some(entry) = entry {
                        // SAFETY: disjoint (step, head, state_row) slot in target tape.
                        unsafe {
                            self.tape
                                .span_mut([slot.target, entry, self.tape_u(step, head, rows.start + index)], 1)
                                .set(0, residual);
                        }
                    }
                    update_row(s_row, k, residual);
                }
                let output = dot_lanes(s_row, query);
                mixed[index] = activation::publish::<A>(output);
            }
            if row + 1 == publish {
                self.publish_state(slot, head, rows, state);
            }
        }
    }

    /// 16-substep WY chunked advance over `lo..hi` on transposed state
    /// `s_t[dk][nr]`, falling back to canonical transposed sequential steps
    /// for any token whose `f64` cumulative decays or WY factors leave normal
    /// F32 range.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn advance_wy_transposed(
        &self,
        head: usize,
        rows: &Range<usize>,
        lo: usize,
        hi: usize,
        staged: &[f32],
        s_t: &mut [f32],
        ws: &mut DpWyWorkspace<'_>,
    ) {
        let (nk, nv, dk, dv, p) = (self.key_heads, self.value_heads, self.dk, self.dv, self.rank);
        let nr = rows.len();
        let ch = self.channels();
        let stride = self.staged_width();
        let key_head = self.key_head(head);
        let v_base = (1 + p) * nk * dk;
        let chunk_tokens = DP_WY_STEPS / p;

        let mut beta_buf = [0.0f32; DP_WY_STEPS];
        let mut decay_buf = [0.0f32; DP_WY_STEPS];
        let mut decay_from_start = [0.0f64; DP_WY_STEPS];

        let mut chunk_lo = lo;
        while chunk_lo < hi {
            let orig_tokens = (hi - chunk_lo).min(chunk_tokens);
            let orig_steps = orig_tokens * p;

            let mut k_min_nz = [f64::INFINITY; DP_WY_STEPS];
            let mut k_max = [0.0f64; DP_WY_STEPS];
            for t in 0..orig_tokens {
                let row_in = &staged[(chunk_lo + t) * stride..(chunk_lo + t + 1) * stride];
                ws.q_buf[t * dk..(t + 1) * dk].copy_from_slice(&row_in[key_head * dk..][..dk]);
                let tok_decay = row_in[ch + head];
                for step in 0..p {
                    let s = t * p + step;
                    let k_src = &row_in[nk * dk + (step * nk + key_head) * dk..][..dk];
                    ws.k_buf[s * dk..(s + 1) * dk].copy_from_slice(k_src);
                    let mut row_min = f64::INFINITY;
                    let mut row_max = 0.0f64;
                    for &kv in k_src {
                        if !kv.is_finite() {
                            row_max = f64::INFINITY;
                        } else {
                            let a = (kv as f64).abs();
                            if a > 0.0 {
                                if a < row_min {
                                    row_min = a;
                                }
                                if a > row_max {
                                    row_max = a;
                                }
                            }
                        }
                    }
                    k_min_nz[s] = row_min;
                    k_max[s] = row_max;
                    let v_src = &row_in[v_base + (step * nv + head) * dv + rows.start..][..nr];
                    ws.v_buf[s * nr..(s + 1) * nr].copy_from_slice(v_src);
                    beta_buf[s] = row_in[ch + nv + step * nv + head];
                    decay_buf[s] = if step == 0 { tok_decay } else { 1.0 };
                }
            }

            let d0 = decay_buf[0] as f64;
            let mut s_ex = orig_steps;
            if loses_f32_normal(d0) {
                s_ex = 0;
            } else {
                'decay_scan: for i in 0..orig_steps {
                    ws.decay_mat[i][i] = 1.0;
                    let d_i = decay_buf[i] as f64;
                    if loses_f32_normal(d_i) {
                        s_ex = i;
                        break 'decay_scan;
                    }
                    if i > 0 {
                        let (prev, curr) = ws.decay_mat.split_at_mut(i);
                        for (dst, &prev_val) in curr[0][..i].iter_mut().zip(&prev[i - 1][..i]) {
                            let prod = prev_val * d_i;
                            *dst = prod;
                            if loses_f32_normal(prod) {
                                s_ex = i;
                                break 'decay_scan;
                            }
                        }
                    }
                    let ds = d0 * ws.decay_mat[i][0];
                    decay_from_start[i] = ds;
                    if loses_f32_normal(ds) {
                        s_ex = i;
                        break 'decay_scan;
                    }
                }
            }

            let mut wy_tokens = s_ex / p;
            let mut wy_steps = wy_tokens * p;
            if wy_tokens > 0 {
                sgemm_nt(wy_tokens, wy_steps, dk, 1.0, ws.q_buf, dk, ws.k_buf, dk, 0.0, ws.qk_g, DP_WY_STEPS);
                sgemm_nt(wy_steps, wy_steps, dk, 1.0, ws.k_buf, dk, ws.k_buf, dk, 0.0, ws.a_mat, DP_WY_STEPS);

                let mut tok_qk = wy_tokens;
                'qk_scan: for t in 0..wy_tokens {
                    let s_end = (t + 1) * p - 1;
                    for j in 0..=s_end {
                        let qk_f64 = ws.qk_g[t * DP_WY_STEPS + j] as f64 * ws.decay_mat[s_end][j];
                        if loses_f32_normal(qk_f64) {
                            tok_qk = t;
                            break 'qk_scan;
                        }
                        ws.qk_g[t * DP_WY_STEPS + j] = qk_f64 as f32;
                    }
                    ws.qk_g[t * DP_WY_STEPS + s_end + 1..t * DP_WY_STEPS + wy_steps].fill(0.0);
                }

                let mut s_sub = tok_qk * p;
                'wy_scan: for i in 0..s_sub {
                    if !k_max[i].is_finite() {
                        s_sub = i;
                        break 'wy_scan;
                    }
                    let bi = beta_buf[i] as f64;
                    for j in 0..=i {
                        let d_ij = ws.decay_mat[i][j];
                        if k_min_nz[j].is_finite()
                            && (loses_f32_normal(d_ij * k_min_nz[j]) || loses_f32_normal(d_ij * k_max[j]))
                        {
                            s_sub = i;
                            break 'wy_scan;
                        }
                        if j < i {
                            let bd_f64 = bi * d_ij;
                            let av_f64 = ws.a_mat[i * DP_WY_STEPS + j] as f64 * bd_f64;
                            if loses_f32_normal(bd_f64) || loses_f32_normal(av_f64) {
                                s_sub = i;
                                break 'wy_scan;
                            }
                            ws.a_mat_f64[i][j] = av_f64;
                        }
                    }
                }
                s_sub = (s_sub / p) * p;

                let mut s_inv = s_sub;
                'inv_scan: for i in 0..s_sub {
                    let (prev_t, curr_t) = ws.t_mat.split_at_mut(i);
                    let t_i = &mut curr_t[0];
                    t_i[..i].fill(0.0);
                    t_i[i] = 1.0;
                    for (l, t_l) in prev_t.iter().enumerate() {
                        let neg_a = -ws.a_mat_f64[i][l];
                        for (dst, &tl) in t_i[..=l].iter_mut().zip(&t_l[..=l]) {
                            *dst = neg_a.mul_add(tl, *dst);
                        }
                    }
                    for j in 0..=i {
                        let tb_f64 = t_i[j] * beta_buf[j] as f64;
                        let tbg_f64 = tb_f64 * decay_from_start[j];
                        if loses_f32_normal(tb_f64)
                            || loses_f32_normal(tbg_f64)
                            || (k_min_nz[j].is_finite()
                                && (loses_f32_normal(tbg_f64 * k_min_nz[j])
                                    || loses_f32_normal(tbg_f64 * k_max[j])))
                        {
                            s_inv = i;
                            break 'inv_scan;
                        }
                        ws.t_b[i * DP_WY_STEPS + j] = tb_f64 as f32;
                        ws.t_bg[i * DP_WY_STEPS + j] = tbg_f64 as f32;
                    }
                    ws.t_b[i * DP_WY_STEPS + i + 1..i * DP_WY_STEPS + s_sub].fill(0.0);
                    ws.t_bg[i * DP_WY_STEPS + i + 1..i * DP_WY_STEPS + s_sub].fill(0.0);
                }
                wy_tokens = s_inv / p;
                wy_steps = wy_tokens * p;
            }

            if wy_tokens > 0 {
                sgemm_lower_nn(wy_steps, dk, 1.0, ws.t_bg, DP_WY_STEPS, ws.k_buf, dk, 0.0, ws.w_k, dk);
                sgemm_lower_nn(wy_steps, nr, 1.0, ws.t_b, DP_WY_STEPS, ws.v_buf, nr, 0.0, ws.u_corr, nr);

                sgemm_nn(wy_steps, nr, dk, -1.0, ws.w_k, dk, s_t, nr, 1.0, ws.u_corr, nr);
                sgemm_nn(wy_tokens, nr, dk, 1.0, ws.q_buf, dk, s_t, nr, 0.0, ws.o_buf, nr);
                for t in 0..wy_tokens {
                    let g_t = decay_from_start[(t + 1) * p - 1] as f32;
                    for v in &mut ws.o_buf[t * nr..(t + 1) * nr] {
                        *v *= g_t;
                    }
                }

                sgemm_nn(wy_tokens, nr, wy_steps, 1.0, ws.qk_g, DP_WY_STEPS, ws.u_corr, nr, 1.0, ws.o_buf, nr);
                for t in 0..wy_tokens {
                    // SAFETY: each work item writes its own state rows of its head.
                    let mixed = unsafe { self.raw_mut(chunk_lo + t, head, rows) };
                    let src = &ws.o_buf[t * nr..(t + 1) * nr];
                    for r_idx in 0..nr {
                        mixed[r_idx] = activation::publish::<A>(src[r_idx]);
                    }
                }

                let decay_end = decay_from_start[wy_steps - 1] as f32;
                for i in 0..wy_steps {
                    let d_i = ws.decay_mat[wy_steps - 1][i] as f32;
                    for v in &mut ws.k_buf[i * dk..(i + 1) * dk] {
                        *v *= d_i;
                    }
                }
                sgemm_tn(dk, nr, wy_steps, 1.0, ws.k_buf, dk, ws.u_corr, nr, decay_end, s_t, nr);
            }

            if wy_tokens < orig_tokens {
                let rem_buf = &mut ws.u_corr[..nr];
                let out_buf = &mut ws.o_buf[..nr];
                for t in wy_tokens..orig_tokens {
                    let tok_decay = decay_buf[t * p];
                    for v in s_t.iter_mut() {
                        *v *= tok_decay;
                    }
                    for step in 0..p {
                        let s = t * p + step;
                        let k = &ws.k_buf[s * dk..(s + 1) * dk];
                        let v = &ws.v_buf[s * nr..(s + 1) * nr];
                        let beta = beta_buf[s];
                        rem_buf.fill(0.0);
                        for d in 0..dk {
                            let kd = k[d];
                            let s_row = &s_t[d * nr..(d + 1) * nr];
                            for (acc, &sv) in rem_buf.iter_mut().zip(s_row) {
                                *acc = sv.mul_add(kd, *acc);
                            }
                        }
                        for r_idx in 0..nr {
                            rem_buf[r_idx] = (v[r_idx] - rem_buf[r_idx]) * beta;
                        }
                        for d in 0..dk {
                            let kd = k[d];
                            let s_row = &mut s_t[d * nr..(d + 1) * nr];
                            for (sv, &rv) in s_row.iter_mut().zip(rem_buf.iter()) {
                                *sv = rv.mul_add(kd, *sv);
                            }
                        }
                    }
                    out_buf.fill(0.0);
                    let q = &ws.q_buf[t * dk..(t + 1) * dk];
                    for d in 0..dk {
                        let qd = q[d];
                        let s_row = &s_t[d * nr..(d + 1) * nr];
                        for (o, &sv) in out_buf.iter_mut().zip(s_row) {
                            *o = sv.mul_add(qd, *o);
                        }
                    }
                    // SAFETY: each work item writes its own state rows of its head.
                    let mixed = unsafe { self.raw_mut(chunk_lo + t, head, rows) };
                    for r_idx in 0..nr {
                        mixed[r_idx] = activation::publish::<A>(out_buf[r_idx]);
                    }
                }
            }

            chunk_lo += orig_tokens;
        }
    }

    /// `delta_product_chunk_scan` launch: advances short slots (`<= 8`
    /// published rows) and post-stop rows row-sequentially with
    /// `delta_product_step`'s bits, and longer prefill prefixes with 16-substep
    /// WY chunks.
    #[inline(always)]
    pub fn chunk_scan(&self, group: [u64; 3], block_rows: u64, inputs: Scratch<'a>, shared: &mut [u8]) {
        let head = group[0] as usize;
        let rows = state_rows(group[1], block_rows, self.dv);
        let slot = self.slots().slot(group[2] as usize);
        if slot.lo == slot.hi {
            return;
        }
        if rows.start == 0 {
            self.publish_window(&slot, head);
        }
        // SAFETY: the inputs launch wrote every slot row before this launch.
        let staged = unsafe { inputs.slice::<f32>(0, self.rows * self.staged_width()) };
        let (dk, p) = (self.dk, self.rank);
        let nr = rows.len();
        let publish = slot.publish();
        let (state_raw, wy_raw) = shared.split_at_mut(nr * dk * 4);
        let state = seismic::cpu::tensor::floats(state_raw, nr * dk);

        if publish > slot.lo + DP_SEQUENTIAL_ROWS && p <= DP_WY_STEPS {
            let mut ws = DpWyWorkspace::from_bytes(wy_raw, dk, nr);
            for (index, row) in rows.clone().enumerate() {
                let src = self.delta.row([slot.source, head, row, 0]);
                for d in 0..dk {
                    state[d * nr + index] = src[d];
                }
            }
            let key_head = self.key_head(head);
            for entry in 0..slot.taped {
                let tape = self.tape.row([slot.source, entry, 0]);
                let factor = tape[self.tape_d(head)];
                for v in state.iter_mut() {
                    *v *= factor;
                }
                for step in 0..p {
                    let key = &tape[self.tape_k(step, key_head)..][..dk];
                    for d in 0..dk {
                        let kd = key[d];
                        let dst = &mut state[d * nr..(d + 1) * nr];
                        for (index, row) in rows.clone().enumerate() {
                            dst[index] = tape[self.tape_u(step, head, row)].mul_add(kd, dst[index]);
                        }
                    }
                }
            }
            self.advance_wy_transposed(head, &rows, slot.lo, publish, staged, state, &mut ws);
            self.publish_state_transposed(&slot, head, &rows, state, nr, ws.q_buf);
            if publish < slot.hi {
                for (index, row) in rows.clone().enumerate() {
                    state[index * dk..(index + 1) * dk]
                        .copy_from_slice(self.delta.row([slot.target, head, row, 0]));
                }
                self.advance_staged_sequential(&slot, publish, head, &rows, state, staged);
            }
        } else {
            self.load_version_row_major(&slot, head, &rows, state);
            if publish == slot.lo {
                self.publish_state(&slot, head, &rows, state);
            }
            self.advance_staged_sequential(&slot, slot.lo, head, &rows, state, staged);
        }
    }

    /// GateBeforeNorm output gating over `recurrent_norm[NV * DV]`.
    #[inline(always)]
    pub fn gate(
        &self,
        row: usize,
        decode_norm: impl FnOnce(&mut [f32]),
        epsilon: f32,
        gate_function: i32,
        gated: &Tensor<'a, A, 3>,
        shared: &mut [u8],
    ) {
        let (nv, dv) = (self.value_heads, self.dv);
        let pre = seismic::cpu::tensor::floats(shared, dv);
        let total_norm = nv * dv;
        let mut norm_tmp = [0.0f32; 4096];
        let mut norm_vec;
        let norm: &mut [f32] = if total_norm <= norm_tmp.len() {
            &mut norm_tmp[..total_norm]
        } else {
            norm_vec = vec![0.0f32; total_norm];
            &mut norm_vec
        };
        decode_norm(norm);
        // SAFETY: the advance launch wrote every raw row a slot covers before
        // this launch; this one only reads them.
        let raw = (row < self.slots().covered_end())
            .then(|| unsafe { self.mixed.slice::<f32>(4 * row * nv * dv, nv * dv) });
        for head in 0..nv {
            let gates = self.projection.span([row, self.gate_column(head)], dv);
            match raw {
                Some(raw) => {
                    let head_raw = &raw[head * dv..(head + 1) * dv];
                    for ((dst, &m), &g) in pre.iter_mut().zip(head_raw).zip(gates) {
                        *dst = m * functions::output_gate(gate_function, A::widen(g));
                    }
                }
                None => pre.fill(0.0),
            }
            let inverse = reduce::rms_inverse(pre, epsilon);
            let head_norm = &norm[head * dv..(head + 1) * dv];
            // SAFETY: each work item writes its own row.
            let mut out = unsafe { gated.span_mut([row, head, 0], dv) };
            for ((target, &val), &w) in out.iter_mut().zip(pre.iter()).zip(head_norm) {
                target.set(val * inverse * w);
            }
        }
    }
}
