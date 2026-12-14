// The delta-rule library of the CPU entries (`gated_delta_step`,
// `gated_delta_chunk`, `kimi_delta_step`, `kimi_delta_chunk`; contracts and
// the portable `gated_delta_rows` and `kimi_delta_rows` in recurrent.seismic):
// slot and version lookup, the causal convolution with SiLU and the q/k
// normalization, the successor window publication, and, for any `Rule`, every
// entry's launches: the staging, the row-sequential advance and the gating.
// An entry binds its operands (`recurrence!`, `kimi::kimi_rule!`) and calls
// one launch. Gated
// DeltaNet's rule is `Recurrence` itself; Kimi Delta Attention's is
// `kimi::Kimi`. The counterpart of `metal/lib/recurrent/recurrent.h`,
// `cuda/lib/recurrent/recurrent.cuh` and `vulkan/lib/recurrent/recurrent.glsl`.
//
// Decomposition: a work item owns (value head, block of state rows, slot) and
// keeps its state rows private for the whole slot; the rows of the slot
// advance in order. Its per-row inputs (the key head's normalized q and k,
// its value channels and the head's gates) come from a `Prologue`: computed
// in the work item (`Fused`, the step) or read from rows another launch
// staged once (`Staged`, the chunk). Both compute every value with the same
// functions, so the entries give the same bits, and a work item's state-row
// block never changes them.
//
// Numerics: the portable bodies' arithmetic in F32, with the dot products of
// the state rows (`S k`, `S q`) and the q/k squares summed in the defined
// order of `reduce`. The decayed state `S diag(d)` is rounded before the dot
// and the update `fma(residual, k, S diag(d))`, as the bodies compute it.
// The raw outputs `S q` go to the `mixed` scratch (F32 values rounded to A,
// [M, NV, W]); a `gate` launch then forms each row's gated result.

use super::super::core::{activation, functions, reduce};
use seismic::cpu::{math, Dense, Element, Scalars, Scratch, Stored, Tensor, F32};
use seismic::cpu::slab::SlabTensor;
use std::ops::Range;

/// The operands every delta rule reads: the projection rows (q | k | v
/// channels first), the convolution, the state arenas and the geometry.
pub struct Recurrence<'a, A: Dense> {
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
    /// The raw outputs, [M, NV, W] F32 values rounded to A.
    pub mixed: Scratch<'a>,
    /// M.
    pub rows: usize,
    /// B.
    pub slots: usize,
    /// NK.
    pub key_heads: usize,
    /// NV.
    pub value_heads: usize,
    /// W.
    pub width: usize,
    /// C.
    pub taps: usize,
    /// T.
    pub tape_rows: usize,
    pub epsilon: f32,
    pub grouped: bool,
}

/// The `Recurrence` an entry binds from its own parameters, which every
/// delta-rule entry declares alike (`cx`, its generated `Context`, has no
/// type the library can name). Expands where `recurrent` names this module.
macro_rules! recurrence {
    ($cx:expr) => {
        recurrent::Recurrence {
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
            width: $cx.dim_w() as usize,
            taps: $cx.dim_c() as usize,
            tape_rows: $cx.dim_t() as usize,
            epsilon: $cx.arg_norm_epsilon(),
            grouped: $cx.arg_grouped(),
        }
    };
}
pub(crate) use recurrence;

/// One slot: rows [lo, hi), its publication row count `stop`, the version it
/// reads (bank `source` advanced by its first `taped` tape rows) and its
/// successor bank `target`.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub lo: usize,
    pub hi: usize,
    pub stop: usize,
    pub source: usize,
    pub taped: usize,
    pub target: usize,
}

impl Slot {
    /// The row after which the successor's state is published.
    #[inline(always)]
    pub fn publish(&self) -> usize {
        self.lo + self.stop
    }
}

/// The state rows of work item `item` when every item owns `rows` of `width`
/// state rows (the last item owns the remainder).
#[inline(always)]
pub fn state_rows(item: u64, rows: u64, width: usize) -> Range<usize> {
    let first = (item * rows) as usize;
    first.min(width)..(first + rows as usize).min(width)
}

/// The inputs of one row for one value head and block of state rows: the
/// key head's L2-normalized q (scaled by W^-1/2) and k, the value channels of
/// the block's state rows, beta and the head's decay factors (`Rule::decays`).
pub struct Inputs<'b> {
    pub query: &'b [f32],
    pub key: &'b [f32],
    pub value: &'b [f32],
    pub beta: f32,
    pub decay: &'b [f32],
}

/// Where a work item's per-row inputs come from.
pub trait Prologue {
    fn row(&mut self, row: usize) -> Inputs<'_>;
}

/// Scales `values` (a state row's columns) by a row's `decays` decay factors
/// (the head's one for every column, or one each) and accumulates its dot
/// product with `key` in the defined lane order of `seismic::cpu::reduce`.
/// A rule's `decays` is its constant, so the branch resolves at compile time.
#[inline(always)]
fn scale_and_dot(values: &mut [f32], key: &[f32], decay: &[f32], decays: usize) -> f32 {
    use seismic::cpu::reduce::{combine, LANES};
    let full = values.len() / LANES * LANES;
    let mut lanes = [0.0f32; LANES];
    if decays == 1 {
        let factor = decay[0];
        for (v, k) in values[..full]
            .chunks_exact_mut(LANES)
            .zip(key[..full].chunks_exact(LANES))
        {
            for lane in 0..LANES {
                let scaled = v[lane] * factor;
                v[lane] = scaled;
                lanes[lane] = scaled.mul_add(k[lane], lanes[lane]);
            }
        }
        for (lane, (v, k)) in values[full..].iter_mut().zip(&key[full..]).enumerate() {
            let scaled = *v * factor;
            *v = scaled;
            lanes[lane] = scaled.mul_add(*k, lanes[lane]);
        }
    } else {
        for ((v, k), d) in values[..full]
            .chunks_exact_mut(LANES)
            .zip(key[..full].chunks_exact(LANES))
            .zip(decay[..full].chunks_exact(LANES))
        {
            for lane in 0..LANES {
                let scaled = v[lane] * d[lane];
                v[lane] = scaled;
                lanes[lane] = scaled.mul_add(k[lane], lanes[lane]);
            }
        }
        for (lane, ((v, k), d)) in values[full..]
            .iter_mut()
            .zip(&key[full..])
            .zip(&decay[full..])
            .enumerate()
        {
            let scaled = *v * *d;
            *v = scaled;
            lanes[lane] = scaled.mul_add(*k, lanes[lane]);
        }
    }
    combine(lanes)
}

/// Updates `values` with `residual.mul_add(key[i], values[i])` and accumulates
/// its dot product with `query` in the defined lane order of
/// `seismic::cpu::reduce`.
#[inline(always)]
fn update_and_dot(values: &mut [f32], key: &[f32], query: &[f32], residual: f32) -> f32 {
    use seismic::cpu::reduce::{combine, LANES};
    let full = values.len() / LANES * LANES;
    let mut lanes = [0.0f32; LANES];
    for ((v, k), q) in values[..full]
        .chunks_exact_mut(LANES)
        .zip(key[..full].chunks_exact(LANES))
        .zip(query[..full].chunks_exact(LANES))
    {
        for lane in 0..LANES {
            let updated = residual.mul_add(k[lane], v[lane]);
            v[lane] = updated;
            lanes[lane] = updated.mul_add(q[lane], lanes[lane]);
        }
    }
    for (lane, ((v, k), q)) in values[full..]
        .iter_mut()
        .zip(&key[full..])
        .zip(&query[full..])
        .enumerate()
    {
        let updated = residual.mul_add(*k, *v);
        *v = updated;
        lanes[lane] = updated.mul_add(*q, lanes[lane]);
    }
    combine(lanes)
}

/// Single-pass fused scale, dot, update, and output dot of one state row
/// `src` -> `dst` (`w <= 256` floats), keeping the entire row in L1/registers
/// instead of two full read+write passes over `state` plus `delta` copies.
/// Preserves the exact rounding and lane-reduction order of `scale_and_dot`
/// followed by `update_and_dot`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fused_row_step(
    src: &[f32],
    out_row: &mut [f32; 256],
    key: &[f32],
    query: &[f32],
    value: f32,
    beta: f32,
    decay: &[f32],
    decays: usize,
) -> f32 {
    use seismic::cpu::reduce::{combine, LANES};
    let w = src.len();
    let full = w / LANES * LANES;
    let mut lanes = [0.0f32; LANES];
    if decays == 1 {
        let factor = decay[0];
        for ((s, k), sb) in src[..full]
            .chunks_exact(LANES)
            .zip(key[..full].chunks_exact(LANES))
            .zip(out_row[..full].chunks_exact_mut(LANES))
        {
            for lane in 0..LANES {
                let scaled = s[lane] * factor;
                sb[lane] = scaled;
                lanes[lane] = scaled.mul_add(k[lane], lanes[lane]);
            }
        }
        for (lane, ((s, k), sb)) in src[full..]
            .iter()
            .zip(&key[full..])
            .zip(&mut out_row[full..w])
            .enumerate()
        {
            let scaled = *s * factor;
            *sb = scaled;
            lanes[lane] = scaled.mul_add(*k, lanes[lane]);
        }
    } else {
        for (((s, k), d), sb) in src[..full]
            .chunks_exact(LANES)
            .zip(key[..full].chunks_exact(LANES))
            .zip(decay[..full].chunks_exact(LANES))
            .zip(out_row[..full].chunks_exact_mut(LANES))
        {
            for lane in 0..LANES {
                let scaled = s[lane] * d[lane];
                sb[lane] = scaled;
                lanes[lane] = scaled.mul_add(k[lane], lanes[lane]);
            }
        }
        for (lane, (((s, k), d), sb)) in src[full..]
            .iter()
            .zip(&key[full..])
            .zip(&decay[full..])
            .zip(&mut out_row[full..w])
            .enumerate()
        {
            let scaled = *s * *d;
            *sb = scaled;
            lanes[lane] = scaled.mul_add(*k, lanes[lane]);
        }
    }
    let remembered = combine(lanes);
    let residual = (value - remembered) * beta;
    let mut out_lanes = [0.0f32; LANES];
    for ((sb, k), q) in out_row[..full]
        .chunks_exact_mut(LANES)
        .zip(key[..full].chunks_exact(LANES))
        .zip(query[..full].chunks_exact(LANES))
    {
        for lane in 0..LANES {
            let updated = residual.mul_add(k[lane], sb[lane]);
            sb[lane] = updated;
            out_lanes[lane] = updated.mul_add(q[lane], out_lanes[lane]);
        }
    }
    for (lane, ((sb, k), q)) in out_row[full..w]
        .iter_mut()
        .zip(&key[full..])
        .zip(&query[full..])
        .enumerate()
    {
        let updated = residual.mul_add(*k, *sb);
        *sb = updated;
        out_lanes[lane] = updated.mul_add(*q, out_lanes[lane]);
    }
    combine(out_lanes)
}

/// Canonical step-by-step recurrence over a chunk on transposed state
/// `s_t[w][nr_pad]` (100% contiguous across `nr_pad`), used as the exact
/// exceptional fallback when WY cumulative decays would underflow into IEEE
/// subnormals or lose factors on F32 narrowing (eliminating x86 denormal
/// microcode assists while preserving exact step-by-step gradual underflow).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn advance_chunk_sequential_transposed<A: Dense>(
    r: &Recurrence<'_, A>,
    head: usize,
    rows: &Range<usize>,
    chunk_lo: usize,
    c_len: usize,
    w: usize,
    nr: usize,
    nr_pad: usize,
    q_buf: &[f32],
    k_buf: &[f32],
    v_buf: &[f32],
    beta_buf: &[f32],
    decay_buf: &[f32],
    s_t: &mut [f32],
) {
    let mut rem = [0.0f32; 128];
    let mut res = [0.0f32; 128];
    let mut out = [0.0f32; 128];
    for t in 0..c_len {
        let q = &q_buf[t * w..(t + 1) * w];
        let k = &k_buf[t * w..(t + 1) * w];
        let v = &v_buf[t * nr_pad..(t + 1) * nr_pad];
        let beta = beta_buf[t];
        let decay = decay_buf[t];
        rem[..nr_pad].fill(0.0);
        for d in 0..w {
            let kd = k[d];
            let s_row = &mut s_t[d * nr_pad..(d + 1) * nr_pad];
            for (r_acc, s) in rem[..nr_pad].iter_mut().zip(s_row.iter_mut()) {
                let scaled = *s * decay;
                *s = scaled;
                *r_acc = scaled.mul_add(kd, *r_acc);
            }
        }
        for r_idx in 0..nr_pad {
            res[r_idx] = (v[r_idx] - rem[r_idx]) * beta;
        }
        out[..nr_pad].fill(0.0);
        for d in 0..w {
            let kd = k[d];
            let qd = q[d];
            let s_row = &mut s_t[d * nr_pad..(d + 1) * nr_pad];
            for ((o, s), &rv) in out[..nr_pad].iter_mut().zip(s_row.iter_mut()).zip(&res[..nr_pad]) {
                let updated = rv.mul_add(kd, *s);
                *s = updated;
                *o = updated.mul_add(qd, *o);
            }
        }
        // SAFETY: each work item writes its own state rows of its head.
        let mixed = unsafe { r.raw_mut(chunk_lo + t, head, rows) };
        for r_idx in 0..nr {
            mixed[r_idx] = activation::publish::<A>(out[r_idx]);
        }
    }
}

const WY_CHUNK: usize = 32;
const WY_CHUNK_SQ: usize = WY_CHUNK * WY_CHUNK;

/// Reusable per-worker workspace for [`advance_wy_transposed`], carved from
/// `gated_delta_chunk_scan`'s persistent page-aligned `shared` buffer so the
/// chunkwise WY buffers never sit on a worker thread's stack (keeping every
/// frame well below `seismic_threads::FRAME_BYTES`) and avoid per-call zeroing
/// or heap allocation.
///
/// Every buffer is written before read on every chunk: `q_buf`/`k_buf`/`v_buf`
/// by Step 1, `decay_mat` by Step 2, `qk_g`/`a_mat` by Step 3 (`beta = 0.0`),
/// `a_mat_f64`/`t_mat`/`t_b`/`t_bg` by Step 4, `w_k`/`u_corr` by Step 5
/// (`beta = 0.0`), and `o_buf` by Step 6 (`beta = 0.0`).
struct WyWorkspace<'w> {
    decay_mat: &'w mut [[f64; WY_CHUNK]; WY_CHUNK],
    a_mat_f64: &'w mut [[f64; WY_CHUNK]; WY_CHUNK],
    t_mat: &'w mut [[f64; WY_CHUNK]; WY_CHUNK],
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

impl<'w> WyWorkspace<'w> {
    /// Byte size matching `gated_delta_chunk_scan`'s `shared_bytes` declaration
    /// in `recurrent.seismic`: `3 * 32^2` `f64`s + `4 * 32^2` `f32`s +
    /// `3 * 32 * (w + nr_pad)` `f32`s.
    #[inline(always)]
    const fn bytes_needed(w: usize, nr_pad: usize) -> usize {
        (3 * WY_CHUNK * (w + nr_pad) + 10 * WY_CHUNK_SQ) * 4
    }

    #[inline(always)]
    fn from_bytes(bytes: &'w mut [u8], w: usize, nr_pad: usize) -> Self {
        let needed = Self::bytes_needed(w, nr_pad);
        assert!(
            bytes.len() >= needed,
            "WY workspace needs {needed} bytes for w={w}, nr_pad={nr_pad}; got {}",
            bytes.len()
        );
        let f64_bytes = 3 * std::mem::size_of::<[[f64; WY_CHUNK]; WY_CHUNK]>();
        let (f64_raw, f32_raw) = bytes[..needed].split_at_mut(f64_bytes);
        // SAFETY: every bit pattern is a valid `f64`; `align_to_mut` yields
        // only 8-byte aligned matrices and we assert zero leading/trailing slack.
        let (head, mats, tail) = unsafe { f64_raw.align_to_mut::<[[f64; WY_CHUNK]; WY_CHUNK]>() };
        assert!(
            head.is_empty() && tail.is_empty() && mats.len() == 3,
            "WY workspace f64 region must be 8-byte aligned"
        );
        let [decay_mat, a_mat_f64, t_mat] = mats else {
            unreachable!("length verified to be 3 above");
        };

        let f32s = seismic::cpu::tensor::floats(f32_raw, 4 * WY_CHUNK_SQ + 3 * WY_CHUNK * (w + nr_pad));
        let (a_mat, rest) = f32s.split_at_mut(WY_CHUNK_SQ);
        let (t_b, rest) = rest.split_at_mut(WY_CHUNK_SQ);
        let (t_bg, rest) = rest.split_at_mut(WY_CHUNK_SQ);
        let (qk_g, rest) = rest.split_at_mut(WY_CHUNK_SQ);
        let (q_buf, rest) = rest.split_at_mut(WY_CHUNK * w);
        let (k_buf, rest) = rest.split_at_mut(WY_CHUNK * w);
        let (w_k, rest) = rest.split_at_mut(WY_CHUNK * w);
        let (v_buf, rest) = rest.split_at_mut(WY_CHUNK * nr_pad);
        let (u_corr, o_buf) = rest.split_at_mut(WY_CHUNK * nr_pad);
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

/// Chunkwise WY advance for Gated DeltaNet (`decays == 1`, `w <= 256`,
/// `rows.len() <= 128`): advances transposed state `s_t[w][nr_pad]`
/// (`s_t[d * nr_pad + r]`) across `lo..hi` in 32-token chunks using compact
/// strides (`w`, `nr_pad`), strictly causal AVX-512 `sgemm_lower_nn` for
/// triangular Steps 5 & 7, and exact F32 `sgemm_nn` / `sgemm_nt`, backed by
/// the caller's reusable per-worker [`WyWorkspace`] (zero heap allocation and
/// minimal stack footprint). Falls back to [`advance_chunk_sequential_transposed`]
/// on any chunk whose `f64` cumulative decays or WY factors would underflow into
/// IEEE subnormals or `+0` in F32.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn advance_wy_transposed<A: Dense, P: Prologue>(
    r: &Recurrence<'_, A>,
    head: usize,
    rows: &Range<usize>,
    lo: usize,
    hi: usize,
    s_t: &mut [f32],
    nr_pad: usize,
    ws: &mut WyWorkspace<'_>,
    prologue: &mut P,
) {
    use seismic::cpu::gemm::{sgemm_lower_nn, sgemm_nn, sgemm_nt, sgemm_tn};

    const MAX_W: usize = 256;
    const MAX_NR: usize = 128;
    let w = r.width;
    let nr = rows.len();
    debug_assert!(w <= MAX_W && nr <= MAX_NR);
    debug_assert_eq!(nr_pad, (nr + 15) & !15);
    debug_assert!(s_t.len() >= w * nr_pad);

    let mut beta_buf = [0.0f32; WY_CHUNK];
    let mut decay_buf = [0.0f32; WY_CHUNK];
    let mut decay_from_start = [0.0f64; WY_CHUNK];

    #[inline(always)]
    fn loses_f32_normal(v: f64) -> bool {
        let a = v.abs();
        !v.is_finite() || (a > 0.0 && (a < f32::MIN_POSITIVE as f64 || a > f32::MAX as f64))
    }

    let mut chunk_lo = lo;
    while chunk_lo < hi {
        let orig_c_len = (hi - chunk_lo).min(WY_CHUNK);

        // 1. Gather chunk inputs with compact strides (`w`, `nr_pad`) so L1D
        //    footprint scales with `w` (e.g. 128 -> 16 KB/buf instead of 32 KB).
        //    Also record each row's key magnitude envelope `[k_min_nz, k_max]`
        //    so pre-scaled contractions in Step 5 (`t_bg * k`) and Step 8
        //    (`decay_mat[last][i] * k[i]`) are checked in `f64` before F32 narrowing.
        let mut k_min_nz = [f64::INFINITY; WY_CHUNK];
        let mut k_max = [0.0f64; WY_CHUNK];
        for t in 0..orig_c_len {
            let inp = prologue.row(chunk_lo + t);
            ws.q_buf[t * w..(t + 1) * w].copy_from_slice(&inp.query[..w]);
            ws.k_buf[t * w..(t + 1) * w].copy_from_slice(&inp.key[..w]);
            let mut row_min = f64::INFINITY;
            let mut row_max = 0.0f64;
            for &kv in &inp.key[..w] {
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
            k_min_nz[t] = row_min;
            k_max[t] = row_max;
            let v_dst = &mut ws.v_buf[t * nr_pad..(t + 1) * nr_pad];
            v_dst[..nr].copy_from_slice(&inp.value[..nr]);
            v_dst[nr..nr_pad].fill(0.0);
            beta_buf[t] = inp.beta;
            decay_buf[t] = inp.decay[0];
        }

        // 2. Exact pairwise decay factors in `f64`: find the earliest row `t_ex`
        //    where any cumulative decay leaves normal F32 range (subnormal, `+0`
        //    from nonzero factors, overflow, or non-finite). Truncating WY to
        //    `0..t_ex` preserves strict causal bit-identity of prefix rows even
        //    if a future row is non-finite, and runs the suffix `t_ex..orig_c_len`
        //    once with the canonical sequential recurrence.
        let d0 = decay_buf[0] as f64;
        let mut t_ex = orig_c_len;
        if loses_f32_normal(d0) {
            t_ex = 0;
        } else {
            'decay_scan: for i in 0..orig_c_len {
                ws.decay_mat[i][i] = 1.0;
                let d_i = decay_buf[i] as f64;
                if loses_f32_normal(d_i) {
                    t_ex = i;
                    break 'decay_scan;
                }
                if i > 0 {
                    let (prev, curr) = ws.decay_mat.split_at_mut(i);
                    for (dst, &prev_val) in curr[0][..i].iter_mut().zip(&prev[i - 1][..i]) {
                        let prod = prev_val * d_i;
                        *dst = prod;
                        if loses_f32_normal(prod) {
                            t_ex = i;
                            break 'decay_scan;
                        }
                    }
                }
                let ds = d0 * ws.decay_mat[i][0];
                decay_from_start[i] = ds;
                if loses_f32_normal(ds) {
                    t_ex = i;
                    break 'decay_scan;
                }
            }
        }

        // 3 & 4. Form `qk_g`, `a_mat`, `t_b`, `t_bg` in `f64` BEFORE narrowing
        //        to F32 so products like `beta * decay = 2^-160` cannot flush
        //        to `+0` in F32 and bypass the sequential fallback.
        let mut wy_len = t_ex;
        if wy_len > 0 {
            sgemm_nt(wy_len, wy_len, w, 1.0, ws.q_buf, w, ws.k_buf, w, 0.0, ws.qk_g, WY_CHUNK);
            sgemm_nt(wy_len, wy_len, w, 1.0, ws.k_buf, w, ws.k_buf, w, 0.0, ws.a_mat, WY_CHUNK);
            let mut t_sub = wy_len;
            'wy_scan: for i in 0..wy_len {
                if !k_max[i].is_finite() {
                    t_sub = i;
                    break 'wy_scan;
                }
                let bi = beta_buf[i] as f64;
                for j in 0..=i {
                    let d_ij = ws.decay_mat[i][j];
                    let qk_f64 = ws.qk_g[i * WY_CHUNK + j] as f64 * d_ij;
                    if loses_f32_normal(qk_f64)
                        || (k_min_nz[j].is_finite()
                            && (loses_f32_normal(d_ij * k_min_nz[j])
                                || loses_f32_normal(d_ij * k_max[j])))
                    {
                        t_sub = i;
                        break 'wy_scan;
                    }
                    ws.qk_g[i * WY_CHUNK + j] = qk_f64 as f32;
                    if j < i {
                        let bd_f64 = bi * d_ij;
                        let av_f64 = ws.a_mat[i * WY_CHUNK + j] as f64 * bd_f64;
                        if loses_f32_normal(bd_f64) || loses_f32_normal(av_f64) {
                            t_sub = i;
                            break 'wy_scan;
                        }
                        ws.a_mat_f64[i][j] = av_f64;
                    }
                }
                ws.qk_g[i * WY_CHUNK + i + 1..i * WY_CHUNK + wy_len].fill(0.0);
            }

            let mut t_inv = t_sub;
            'inv_scan: for i in 0..t_sub {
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
                        t_inv = i;
                        break 'inv_scan;
                    }
                    ws.t_b[i * WY_CHUNK + j] = tb_f64 as f32;
                    ws.t_bg[i * WY_CHUNK + j] = tbg_f64 as f32;
                }
                ws.t_b[i * WY_CHUNK + i + 1..i * WY_CHUNK + t_sub].fill(0.0);
                ws.t_bg[i * WY_CHUNK + i + 1..i * WY_CHUNK + t_sub].fill(0.0);
            }
            wy_len = t_inv;
        }

        if wy_len > 0 {
            // 5. Form W_k[i][d] = sum_{j<=i} t_bg[i][j] * k[j][d] and
            //    U_v[i][r] = sum_{j<=i} t_b[i][j] * v[j][r] via strictly causal
            //    AVX-512 `sgemm_lower_nn` (never reads future rows `j > i`).
            sgemm_lower_nn(wy_len, w, 1.0, ws.t_bg, WY_CHUNK, ws.k_buf, w, 0.0, ws.w_k, w);
            sgemm_lower_nn(wy_len, nr_pad, 1.0, ws.t_b, WY_CHUNK, ws.v_buf, nr_pad, 0.0, ws.u_corr, nr_pad);

            // 6. Inter-chunk GEMMs against transposed `s_t[w][nr_pad]`:
            //    u_corr -= W_k @ S, o_buf = diag(decay_from_start) * (Q @ S).
            sgemm_nn(wy_len, nr_pad, w, -1.0, ws.w_k, w, s_t, nr_pad, 1.0, ws.u_corr, nr_pad);
            sgemm_nn(wy_len, nr_pad, w, 1.0, ws.q_buf, w, s_t, nr_pad, 0.0, ws.o_buf, nr_pad);
            for (i, &g) in decay_from_start[..wy_len].iter().enumerate() {
                let g_i = g as f32;
                for v in &mut ws.o_buf[i * nr_pad..(i + 1) * nr_pad] {
                    *v *= g_i;
                }
            }

            // 7. Intra-chunk output strictly over causal j <= i:
            //    o_buf[i][r] += sum_{j<=i} QK_g[i][j] * u_corr[j][r], then publish.
            sgemm_lower_nn(wy_len, nr_pad, 1.0, ws.qk_g, WY_CHUNK, ws.u_corr, nr_pad, 1.0, ws.o_buf, nr_pad);
            for i in 0..wy_len {
                // SAFETY: each work item writes its own state rows of its head.
                let mixed = unsafe { r.raw_mut(chunk_lo + i, head, rows) };
                let src = &ws.o_buf[i * nr_pad..i * nr_pad + nr];
                for r_idx in 0..nr {
                    mixed[r_idx] = activation::publish::<A>(src[r_idx]);
                }
            }

            // 8. State update for prefix `0..wy_len`: S = decay_end * S + K_decayed^T @ u_corr.
            //    Mutates only `k_buf[0..wy_len * w]`, leaving suffix `k_buf[wy_len * w..]` intact.
            let decay_end = decay_from_start[wy_len - 1] as f32;
            for (i, &d) in ws.decay_mat[wy_len - 1][..wy_len].iter().enumerate() {
                let d_i = d as f32;
                for v in &mut ws.k_buf[i * w..(i + 1) * w] {
                    *v *= d_i;
                }
            }
            sgemm_tn(w, nr_pad, wy_len, 1.0, ws.k_buf, w, ws.u_corr, nr_pad, decay_end, s_t, nr_pad);
        }

        if wy_len < orig_c_len {
            advance_chunk_sequential_transposed(
                r,
                head,
                rows,
                chunk_lo + wy_len,
                orig_c_len - wy_len,
                w,
                nr,
                nr_pad,
                &ws.q_buf[wy_len * w..],
                &ws.k_buf[wy_len * w..],
                &ws.v_buf[wy_len * nr_pad..],
                &beta_buf[wy_len..],
                &decay_buf[wy_len..],
                s_t,
            );
        }

        chunk_lo += orig_c_len;
    }
}

/// A tape entry's update of a state row: value * factor + innovation * key
/// for each column, the factors as in `scale_and_dot`.
#[inline(always)]
fn replay_columns(values: &mut [f32], key: &[f32], innovation: f32, decay: &[f32], decays: usize) {
    if decays == 1 {
        let factor = decay[0];
        for (value, key) in values.iter_mut().zip(key) {
            *value = innovation.mul_add(*key, *value * factor);
        }
    } else {
        for ((value, key), factor) in values.iter_mut().zip(key).zip(decay) {
            *value = innovation.mul_add(*key, *value * factor);
        }
    }
}

impl<'a, A: Dense> Recurrence<'a, A> {
    /// Channels of a raw input row: q heads, k heads, v heads.
    #[inline(always)]
    pub fn channels(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.width
    }

    #[inline(always)]
    pub fn slot(&self, index: usize) -> Slot {
        let lo = self.segments.get([index, 0]) as usize;
        Slot {
            lo,
            hi: self.segments.get([index, 1]) as usize,
            stop: self.stop.get([index]) as usize,
            source: self.previous_bank.get([index]) as usize,
            taped: self.previous_tape.get([index]) as usize,
            target: self.following_bank.get([index]) as usize,
        }
    }

    /// The slot holding `row`, if any.
    #[inline(always)]
    pub fn slot_of_row(&self, row: usize) -> Option<Slot> {
        (0..self.slots).map(|index| self.slot(index)).find(|slot| slot.lo <= row && row < slot.hi)
    }

    /// The end of the rows the slots cover (they partition a prefix).
    #[inline(always)]
    pub fn covered_end(&self) -> usize {
        if self.slots == 0 {
            0
        } else {
            self.segments.get([self.slots - 1, 1]) as usize
        }
    }

    /// Tape rows the slot records in its successor: those after its stop
    /// row, at most T.
    #[inline(always)]
    pub fn recorded(&self, slot: &Slot) -> usize {
        self.tape_rows.min(slot.hi - slot.lo - slot.stop)
    }

    /// The key head of value head `head`.
    #[inline(always)]
    pub fn key_head(&self, head: usize) -> usize {
        if self.grouped {
            head * self.key_heads / self.value_heads
        } else {
            head % self.key_heads
        }
    }

    /// Whether `head` is the lowest value head reading its key head: the one
    /// that records the key in a tape row.
    #[inline(always)]
    pub fn records_key(&self, head: usize) -> bool {
        if self.grouped {
            head == 0 || self.key_head(head - 1) != self.key_head(head)
        } else {
            head < self.key_heads
        }
    }

    /// Tape offsets: innovations u [NV, W], keys k [NK, W], then `decays`
    /// decay factors per value head.
    #[inline(always)]
    fn tape_key(&self, key_head: usize) -> usize {
        (self.value_heads + key_head) * self.width
    }

    #[inline(always)]
    fn tape_decay(&self, head: usize, decays: usize) -> usize {
        (self.value_heads + self.key_heads) * self.width + head * decays
    }


    /// The raw input row at slot-local `position`: the source version's
    /// window rows before the slot, the projection after.
    #[inline(always)]
    fn raw_row(&self, slot: &Slot, position: isize) -> Stored<'a, A> {
        if position < 0 {
            // Positions reach back at most C - 1 rows.
            self.window.stored([slot.source, slot.taped + self.taps - 1 - position.unsigned_abs(), 0])
        } else {
            self.projection.stored([slot.lo + position as usize, 0])
        }
    }

    /// SiLU of the causal depthwise convolution of `channels` of slot-local
    /// row `local`, in the body's order: the current row's tap first, then
    /// taps 0..C - 1 fused in turn.
    #[inline(always)]
    pub fn convolve(&self, slot: &Slot, local: usize, channels: Range<usize>, out: &mut [f32]) {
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
            let previous = &self.raw_row(slot, local as isize + tap as isize - last as isize).storage()[channels.clone()];
            for ((target, channel), value) in out.iter_mut().zip(channels.clone()).zip(previous) {
                *target = self.convolution.get([channel, tap]).mul_add(A::widen(*value), *target);
            }
        }
        math::silu_inplace(out);
    }

    /// L2-normalizes a convolved q (`query`) or k head row.
    #[inline(always)]
    fn normalize(&self, values: &mut [f32], query: bool) {
        let mut inverse = math::rsqrt(reduce::sum_squares(values) + self.epsilon);
        if query {
            inverse *= math::rsqrt(self.width as f32);
        }
        for value in values.iter_mut() {
            *value *= inverse;
        }
    }

    /// The key head's prepared q and k of slot-local row `local`.
    #[inline(always)]
    pub fn prepare_key_head(&self, slot: &Slot, local: usize, key_head: usize, query: &mut [f32], key: &mut [f32]) {
        let w = self.width;
        self.convolve(slot, local, key_head * w..(key_head + 1) * w, query);
        self.normalize(&mut query[..w], true);
        let key_channel = (self.key_heads + key_head) * w;
        self.convolve(slot, local, key_channel..key_channel + w, key);
        self.normalize(&mut key[..w], false);
    }


    /// Publishes value head `head`'s share of the slot's successor window
    /// (the C - 1 raw rows before its publication row, then the raw rows of
    /// its tape): its value channels and the q/k channels of the key heads
    /// congruent to it modulo NV. A bit-exact copy.
    #[inline(always)]
    pub fn publish_window(&self, slot: &Slot, head: usize) {
        let (w, nk, nv) = (self.width, self.key_heads, self.value_heads);
        let last = self.taps - 1;
        let key_channels = (head..nk).step_by(nv).flat_map(|key_head| [key_head * w, (nk + key_head) * w]);
        let channels = std::iter::once((2 * nk + head) * w).chain(key_channels);
        for tap in 0..last + self.recorded(slot) {
            let source = self.raw_row(slot, (slot.stop + tap) as isize - last as isize);
            for channel in channels.clone() {
                // SAFETY: each value head copies its own channels of the
                // successor bank's rows; no slot reads a successor bank.
                let mut target = unsafe { self.window.span_mut([slot.target, tap, channel], w) };
                target.move_stored(source.part(channel..channel + w));
            }
        }
    }

    /// The raw outputs of state rows `rows` of value head `head` at `row`.
    ///
    /// # Safety
    /// Each work item writes only its own state rows of its head.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    unsafe fn raw_mut(&self, row: usize, head: usize, rows: &Range<usize>) -> &'a mut [f32] {
        let at = (row * self.value_heads + head) * self.width + rows.start;
        unsafe { self.mixed.slice_mut::<f32>(4 * at, rows.len()) }
    }

    /// Stores state rows `rows` of `head` to the successor bank.
    #[inline(always)]
    fn publish_state(&self, slot: &Slot, head: usize, rows: &Range<usize>, state: &[f32]) {
        let w = self.width;
        for (index, row) in rows.clone().enumerate() {
            // SAFETY: each work item publishes its own state rows of the head.
            let mut target = unsafe { self.delta.row_mut([slot.target, head, row, 0]) };
            target.store(&state[index * w..(index + 1) * w]);
        }
    }

    /// Stores transposed state `s_t[w][nr_pad]` (`nr_pad >= rows.len()`)
    /// directly to the successor bank without an intermediate full-tile buffer.
    #[inline(always)]
    fn publish_state_transposed(
        &self,
        slot: &Slot,
        head: usize,
        rows: &Range<usize>,
        s_t: &[f32],
        nr_pad: usize,
    ) {
        let w = self.width;
        let mut row_buf = [0.0f32; 256];
        for (index, row) in rows.clone().enumerate() {
            for d in 0..w {
                row_buf[d] = s_t[d * nr_pad + index];
            }
            // SAFETY: each work item publishes its own state rows of the head.
            let mut target = unsafe { self.delta.row_mut([slot.target, head, row, 0]) };
            target.store(&row_buf[..w]);
        }
    }
}

/// A delta rule over the gated-delta operands: its gates and its output
/// gate's input z, which the staging, the row-sequential advance and the
/// gating (its provided methods) read. Gated DeltaNet's (`Recurrence`) are
/// columns of the projection row, with one decay per value head; Kimi Delta
/// Attention's (`kimi::Kimi`) are their own inputs, with one decay per key
/// column.
pub trait Rule<'a> {
    /// The activation element A.
    type Act: Dense;

    /// Whether the rule's chunk scan declares 16-row padded state plus a
    /// reusable WY workspace in `shared_bytes` (`gated_delta_chunk_scan` =
    /// `true`; `kimi_delta_chunk_scan` = `false`).
    const CHUNK_WY: bool = false;

    /// The operands every rule reads.
    fn recurrence(&self) -> &Recurrence<'a, Self::Act>;

    /// Decay factors of a value head per row: 1 (the head's one decay scales
    /// every state column) or W (one per column). A tape row records as many
    /// per value head after its keys.
    fn decays(&self) -> usize;

    /// beta of value head `head` at `row`, with the head's decay factors in
    /// `decay` (`decays` floats).
    fn gates(&self, row: usize, head: usize, decay: &mut [f32]) -> f32;

    /// z of value head `head` at `row`: W values in A.
    fn gate_input(&self, row: usize, head: usize) -> &'a [<Self::Act as Element>::Storage];

    /// Floats of one staged row (`stage_row`): the prepared channels, then
    /// beta of every value head, then their decay factors.
    #[inline(always)]
    fn staged_width(&self) -> usize {
        let r = self.recurrence();
        r.channels() + r.value_heads * (1 + self.decays())
    }

    /// Floats of a work item's `Fused` buffers over `rows` state rows: q, k,
    /// the value channels and the decay factors.
    #[inline(always)]
    fn fused_floats(&self, rows: usize) -> usize {
        2 * self.recurrence().width + rows + self.decays()
    }

    /// Every input of slot-local row `local` into `out` (`staged_width`
    /// floats): the prepared q, k and v channels, then beta of each value
    /// head, then their decay factors.
    #[inline(always)]
    fn stage_row(&self, slot: &Slot, local: usize, out: &mut [f32]) {
        let r = self.recurrence();
        let (w, nk, nv) = (r.width, r.key_heads, r.value_heads);
        let (channels, decays) = (r.channels(), self.decays());
        r.convolve(slot, local, 0..channels, out);
        for head in 0..2 * nk {
            r.normalize(&mut out[head * w..(head + 1) * w], head < nk);
        }
        let (betas, factors) = out[channels..].split_at_mut(nv);
        for (head, beta) in betas.iter_mut().enumerate() {
            *beta = self.gates(slot.lo + local, head, &mut factors[head * decays..(head + 1) * decays]);
        }
    }

    /// The `gate` launch of every entry: row `row`'s raw outputs (zero in a
    /// row no slot covers, which no advance stores), per value head
    /// RMS-normalized over W with `epsilon` and scaled by the recurrent norm
    /// (`norm`, decoded; A), times the output gate of z (A; code
    /// `gate_function`), published to A in `gated`. `values` holds W floats.
    #[inline(always)]
    fn gate_row(
        &self,
        row: usize,
        norm: &[f32],
        epsilon: f32,
        gate_function: i32,
        gated: &Tensor<'a, Self::Act, 3>,
        values: &mut [f32],
    ) {
        let r = self.recurrence();
        let (w, nv) = (r.width, r.value_heads);
        // SAFETY: the advance launch wrote every raw row a slot covers before
        // this launch; this one only reads them.
        let raw = (row < r.covered_end()).then(|| unsafe { r.mixed.slice::<f32>(4 * row * nv * w, nv * w) });
        let use_simd_silu = gate_function == functions::SILU
            && (Self::Act::NAME == seismic::cpu::Bf16::NAME || Self::Act::NAME == seismic::cpu::F32::NAME);
        let mut gate_buf = [0.0f32; 256];
        let mut out_buf = [0.0f32; 256];
        for head in 0..nv {
            match raw {
                Some(raw) => values.copy_from_slice(&raw[head * w..(head + 1) * w]),
                None => values.fill(0.0),
            }
            let inverse = reduce::rms_inverse(values, epsilon);
            let gates = self.gate_input(row, head);
            // SAFETY: each work item writes its own row.
            let mut out = unsafe { gated.span_mut([row, head, 0], w) };
            if use_simd_silu && w <= gate_buf.len() {
                for (v, &weight) in values.iter_mut().zip(norm) {
                    *v = *v * inverse * weight;
                }
                for (dst, &g) in gate_buf[..w].iter_mut().zip(gates) {
                    *dst = <Self::Act as Dense>::widen(g);
                }
                if Self::Act::NAME == seismic::cpu::Bf16::NAME {
                    math::silu_mul_bf16_slice(1.0, 1.0, &gate_buf[..w], values, &mut out_buf[..w]);
                } else {
                    math::silu_mul_slice(1.0, 1.0, &gate_buf[..w], values, &mut out_buf[..w]);
                }
                activation::store::<Self::Act>(&out_buf[..w], out);
            } else {
                for (((target, value), weight), gate) in out.iter_mut().zip(values.iter()).zip(norm).zip(gates) {
                    let normalized = activation::publish::<Self::Act>(value * inverse * weight);
                    let activated = activation::publish::<Self::Act>(functions::output_gate(
                        gate_function,
                        <Self::Act as Dense>::widen(*gate),
                    ));
                    target.set(normalized * activated);
                }
            }
        }
    }

    /// The step entry's launch (`*_step`): work item `group` = (value head,
    /// state-row block of `block_rows` (`ROWS`), slot) advances its rows with
    /// the inputs computed in place (`Fused`), and each head's first work
    /// item publishes its share of the successor window.
    #[inline(always)]
    fn step(&self, group: [u64; 3], block_rows: u64, shared: &mut [u8])
    where
        Self: Sized,
    {
        let r = self.recurrence();
        let head = group[0] as usize;
        let rows = state_rows(group[1], block_rows, r.width);
        let slot = r.slot(group[2] as usize);
        if slot.lo == slot.hi {
            return;
        }
        if rows.start == 0 {
            r.publish_window(&slot, head);
        }
        let floats = seismic::cpu::tensor::floats(shared, rows.len() * r.width + self.fused_floats(rows.len()));
        let (state, buffers) = floats.split_at_mut(rows.len() * r.width);
        let mut prologue = Fused::new(self, slot, head, rows.clone(), buffers);
        self.advance(&slot, head, rows, state, None, &mut prologue);
    }

    /// The chunk entry's `inputs` launch (`*_chunk_inputs`): row `row` of
    /// every slot staged once into `inputs` (`stage_row`); rows after the
    /// slots are no slot's input.
    #[inline(always)]
    fn chunk_inputs(&self, row: usize, inputs: Scratch<'a>) {
        let Some(slot) = self.recurrence().slot_of_row(row) else { return };
        let stride = self.staged_width();
        // SAFETY: each work item writes its own row of the scratch.
        let staged = unsafe { inputs.slice_mut::<f32>(4 * row * stride, stride) };
        self.stage_row(&slot, row - slot.lo, staged);
    }

    /// The chunk entry's `scan` launch (`*_chunk_scan`): `step`'s work items
    /// over the rows the `inputs` launch staged (`Staged`). Gated DeltaNet
    /// (`decays == 1`) advances long prefill slots in 32-token SIMD-vectorized
    /// WY chunks (`advance_wy`), while short/taped slots and Kimi Delta
    /// Attention advance row-sequentially with the step's bits.
    #[inline(always)]
    fn chunk_scan(&self, group: [u64; 3], block_rows: u64, inputs: Scratch<'a>, shared: &mut [u8])
    where
        Self: Sized,
    {
        let r = self.recurrence();
        let head = group[0] as usize;
        let rows = state_rows(group[1], block_rows, r.width);
        let slot = r.slot(group[2] as usize);
        if slot.lo == slot.hi {
            return;
        }
        if rows.start == 0 {
            r.publish_window(&slot, head);
        }
        // SAFETY: the inputs launch wrote the rows of every slot before this
        // launch; this one only reads them.
        let staged = unsafe { inputs.slice::<f32>(0, r.rows * self.staged_width()) };
        // Drive padded state and WY workspace strictly from the rule's declared
        // layout (`CHUNK_WY`), never from `decays() == 1` (Kimi at `W == 1`
        // also has `decays == 1` but unpadded `min(ROWS, W) * W * 4` scratch).
        let (state, wy_bytes) = if Self::CHUNK_WY {
            let nr_pad = (rows.len() + 15) & !15;
            let state_floats = nr_pad * r.width;
            let (state_raw, wy_raw) = shared.split_at_mut(state_floats * 4);
            (seismic::cpu::tensor::floats(state_raw, state_floats), Some(wy_raw))
        } else {
            (seismic::cpu::tensor::floats(shared, rows.len() * r.width), None)
        };
        let mut prologue = Staged::new(self, staged, head, rows.clone());
        self.advance(&slot, head, rows, state, wy_bytes, &mut prologue);
    }

    /// Every entry's `gate` launch (`*_gate`): row `row` gated as `gate_row`
    /// gates it, the recurrent norm decoded by `decode_norm` into W floats.
    #[inline(always)]
    fn gate(
        &self,
        row: usize,
        decode_norm: impl FnOnce(&mut [f32]),
        epsilon: f32,
        gate_function: i32,
        gated: &Tensor<'a, Self::Act, 3>,
        shared: &mut [u8],
    ) {
        let w = self.recurrence().width;
        let (norm, values) = seismic::cpu::tensor::floats(shared, 2 * w).split_at_mut(w);
        decode_norm(norm);
        self.gate_row(row, norm, epsilon, gate_function, gated, values);
    }

    /// The row-sequential delta rule of the slot for state rows `rows` of
    /// value head `head`, held in `state` (`rows.len() * W` floats): read
    /// from the source version (the bank's state advanced by its tape rows),
    /// advanced over every row of the slot with the inputs `prologue` gives
    /// (S <- S diag(d) + beta (v - S diag(d) k) k^T, output S q), published
    /// to the successor after the slot's first `stop` rows, and the rows
    /// after it recorded in the successor's tape. The work item of the
    /// head's first state rows records the decay factors and, when the head
    /// is its key head's recorder, the key.
    #[inline(always)]
    fn advance<P: Prologue>(
        &self,
        slot: &Slot,
        head: usize,
        rows: Range<usize>,
        state: &mut [f32],
        wy_bytes: Option<&mut [u8]>,
        prologue: &mut P,
    ) {
        let r = self.recurrence();
        let (w, decays) = (r.width, self.decays());
        let key_head = r.key_head(head);
        let publish = slot.publish();
        let recorded = r.recorded(slot);

        // Zero-copy fused single-row decode fast path: stream directly from
        // `delta[source]` through one in-register pass to `delta[target]`
        // without copying `state` through `shared` or doing two state passes.
        if slot.taped == 0
            && slot.hi == slot.lo + 1
            && publish == slot.hi
            && recorded == 0
            && w <= 256
        {
            let inputs = prologue.row(slot.lo);
            // SAFETY: each work item writes its own state rows of its head.
            let mixed = unsafe { r.raw_mut(slot.lo, head, &rows) };
            let mut out_row = [0.0f32; 256];
            for (index, row) in rows.clone().enumerate() {
                let src = r.delta.row([slot.source, head, row, 0]);
                let output = fused_row_step(
                    src,
                    &mut out_row,
                    inputs.key,
                    inputs.query,
                    inputs.value[index],
                    inputs.beta,
                    inputs.decay,
                    decays,
                );
                // SAFETY: each work item publishes its own state rows of the head.
                let mut target = unsafe { r.delta.row_mut([slot.target, head, row, 0]) };
                target.store(&out_row[..w]);
                mixed[index] = activation::publish::<Self::Act>(output);
            }
            return;
        }

        let nr = rows.len();
        let nr_pad = (nr + 15) & !15;
        let mut seq_start = slot.lo;
        // Chunkwise WY prefill fast path for Gated DeltaNet (`decays == 1`):
        // strictly above `SEQUENTIAL_ROWS` (16) published rows so short slots
        // (`<= 16`, e.g. MTP verify) preserve `gated_delta_step`'s exact bits.
        // Loads `r.delta[slot.source]` directly transposed into the caller's
        // padded `state` tile (`s_t[w][nr_pad]`), replays any taped entries in
        // place, runs `advance_wy_transposed`, and publishes directly with zero
        // heap allocation across both untaped and taped/ragged paths.
        if let Some(wy_raw) = wy_bytes.filter(|_| decays == 1 && publish > slot.lo + 16 && w <= 256 && nr <= 128) {
            debug_assert!(state.len() >= nr_pad * w);
            let mut workspace = WyWorkspace::from_bytes(wy_raw, w, nr_pad);
            let s_t = &mut state[..nr_pad * w];
            for (index, row) in rows.clone().enumerate() {
                let src = r.delta.row([slot.source, head, row, 0]);
                for d in 0..w {
                    s_t[d * nr_pad + index] = src[d];
                }
            }
            if nr < nr_pad {
                for d in 0..w {
                    s_t[d * nr_pad + nr..(d + 1) * nr_pad].fill(0.0);
                }
            }
            for entry in 0..slot.taped {
                let tape = r.tape.row([slot.source, entry, 0]);
                let d0 = tape[r.tape_decay(head, 1)];
                let key = &tape[r.tape_key(key_head)..][..w];
                for d in 0..w {
                    let kd = key[d];
                    let dst = &mut s_t[d * nr_pad..d * nr_pad + nr];
                    for (index, row) in rows.clone().enumerate() {
                        dst[index] = dst[index].mul_add(d0, tape[head * w + row] * kd);
                    }
                }
            }
            advance_wy_transposed(r, head, &rows, slot.lo, publish, s_t, nr_pad, &mut workspace, prologue);
            r.publish_state_transposed(slot, head, &rows, s_t, nr_pad);
            if publish < slot.hi {
                for (index, row) in rows.clone().enumerate() {
                    state[index * w..(index + 1) * w]
                        .copy_from_slice(r.delta.row([slot.target, head, row, 0]));
                }
            }
            seq_start = publish;
        } else {
            let state = &mut state[..nr * w];
            for (index, row) in rows.clone().enumerate() {
                state[index * w..(index + 1) * w].copy_from_slice(r.delta.row([slot.source, head, row, 0]));
            }
            for entry in 0..slot.taped {
                let tape = r.tape.row([slot.source, entry, 0]);
                let decay = &tape[r.tape_decay(head, decays)..][..decays];
                let key = &tape[r.tape_key(key_head)..][..w];
                for (index, row) in rows.clone().enumerate() {
                    let innovation = tape[head * w + row];
                    replay_columns(&mut state[index * w..(index + 1) * w], key, innovation, decay, decays);
                }
            }
            if publish == slot.lo {
                r.publish_state(slot, head, &rows, state);
            }
        }

        let records = rows.start == 0;
        let records_key = records && r.records_key(head);
        for row in seq_start..slot.hi {
            let inputs = prologue.row(row);
            let entry = (row >= publish && row - publish < recorded).then(|| row - publish);
            if let Some(entry) = entry {
                // SAFETY: the successor's tape row is written by this head's
                // first work item (decays, key) and by each work item for its
                // own state rows (innovations); no slot reads it.
                unsafe {
                    if records {
                        r.tape.span_mut([slot.target, entry, r.tape_decay(head, decays)], decays).store(inputs.decay);
                    }
                    if records_key {
                        r.tape.span_mut([slot.target, entry, r.tape_key(key_head)], w).store(inputs.key);
                    }
                }
            }
            // SAFETY: each work item writes its own state rows of the head.
            let mixed = unsafe { r.raw_mut(row, head, &rows) };
            // SAFETY: as above, this work item's innovations of the entry.
            let mut innovations =
                entry.map(|entry| unsafe { r.tape.span_mut([slot.target, entry, head * w + rows.start], rows.len()) });
            for index in 0..rows.len() {
                let values = &mut state[index * w..(index + 1) * w];
                let remembered = scale_and_dot(values, inputs.key, inputs.decay, decays);
                let residual = (inputs.value[index] - remembered) * inputs.beta;
                let output = update_and_dot(values, inputs.key, inputs.query, residual);
                mixed[index] = activation::publish::<Self::Act>(output);
                if let Some(innovations) = &mut innovations {
                    innovations.set(index, residual);
                }
            }
            if row + 1 == publish {
                r.publish_state(slot, head, &rows, state);
            }
        }
    }
}

/// Gated DeltaNet: beta and the head's one decay from columns of the
/// projection row, z its columns from CH.
impl<'a, A: Dense> Rule<'a> for Recurrence<'a, A> {
    type Act = A;
    const CHUNK_WY: bool = true;

    #[inline(always)]
    fn recurrence(&self) -> &Recurrence<'a, A> {
        self
    }

    #[inline(always)]
    fn decays(&self) -> usize {
        1
    }

    /// beta = sigmoid(b) and decay = exp(rate * softplus(alpha + time_bias))
    /// of value head `head` at `row`.
    #[inline(always)]
    fn gates(&self, row: usize, head: usize, decay: &mut [f32]) -> f32 {
        let alpha_column = self.channels() + self.value_heads * self.width + head;
        let alpha = self.projection.get([row, alpha_column]);
        let beta_input = self.projection.get([row, alpha_column + self.value_heads]);
        decay[0] = math::exp(self.rate.get([head]) * math::softplus(alpha + self.time_bias.get([head])));
        math::sigmoid(beta_input)
    }

    #[inline(always)]
    fn gate_input(&self, row: usize, head: usize) -> &'a [A::Storage] {
        self.projection.span([row, self.channels() + head * self.width], self.width)
    }
}

/// The step's prologue: each row's inputs computed in the work item.
pub struct Fused<'r, R> {
    rule: &'r R,
    slot: Slot,
    head: usize,
    rows: Range<usize>,
    query: &'r mut [f32],
    key: &'r mut [f32],
    value: &'r mut [f32],
    decay: &'r mut [f32],
}

impl<'r, R> Fused<'r, R> {
    /// Over `buffers` of at least `Rule::fused_floats` floats.
    #[inline(always)]
    pub fn new<'a>(rule: &'r R, slot: Slot, head: usize, rows: Range<usize>, buffers: &'r mut [f32]) -> Self
    where
        R: Rule<'a>,
    {
        let w = rule.recurrence().width;
        let (query, rest) = buffers.split_at_mut(w);
        let (key, rest) = rest.split_at_mut(w);
        let (value, rest) = rest.split_at_mut(rows.len());
        let decay = &mut rest[..rule.decays()];
        Self { rule, slot, head, rows, query, key, value, decay }
    }
}

impl<'a, R: Rule<'a>> Prologue for Fused<'_, R> {
    #[inline(always)]
    fn row(&mut self, row: usize) -> Inputs<'_> {
        let r = self.rule.recurrence();
        let local = row - self.slot.lo;
        r.prepare_key_head(&self.slot, local, r.key_head(self.head), self.query, self.key);
        let value_channel = (2 * r.key_heads + self.head) * r.width;
        r.convolve(&self.slot, local, value_channel + self.rows.start..value_channel + self.rows.end, self.value);
        let beta = self.rule.gates(row, self.head, self.decay);
        Inputs { query: self.query, key: self.key, value: self.value, beta, decay: self.decay }
    }
}

/// The chunk's prologue: each row's inputs read from the rows `stage_row`
/// staged (`staged_width` floats per row).
pub struct Staged<'s> {
    staged: &'s [f32],
    stride: usize,
    width: usize,
    key_heads: usize,
    value_heads: usize,
    decays: usize,
    head: usize,
    key_head: usize,
    rows: Range<usize>,
}

impl<'s> Staged<'s> {
    #[inline(always)]
    pub fn new<'a, R: Rule<'a>>(rule: &R, staged: &'s [f32], head: usize, rows: Range<usize>) -> Self {
        let r = rule.recurrence();
        Self {
            staged,
            stride: rule.staged_width(),
            width: r.width,
            key_heads: r.key_heads,
            value_heads: r.value_heads,
            decays: rule.decays(),
            head,
            key_head: r.key_head(head),
            rows,
        }
    }
}

impl Prologue for Staged<'_> {
    #[inline(always)]
    fn row(&mut self, row: usize) -> Inputs<'_> {
        let (w, nk, nv) = (self.width, self.key_heads, self.value_heads);
        let staged = &self.staged[row * self.stride..(row + 1) * self.stride];
        let channels = (2 * nk + nv) * w;
        let value = (2 * nk + self.head) * w;
        Inputs {
            query: &staged[self.key_head * w..][..w],
            key: &staged[(nk + self.key_head) * w..][..w],
            value: &staged[value + self.rows.start..value + self.rows.end],
            beta: staged[channels + self.head],
            decay: &staged[channels + nv + self.head * self.decays..][..self.decays],
        }
    }
}

#[cfg(test)]
mod wy_workspace_tests {
    use super::{WyWorkspace, WY_CHUNK, WY_CHUNK_SQ};

    /// Mirrors `gated_delta_chunk_scan`'s `shared_bytes` expression in
    /// `recurrent.seismic` and checks every `(w, rows)` combination, including
    /// ragged tails, fits with 8-byte alignment for the `f64` chunk matrices.
    #[test]
    fn wy_workspace_matches_declared_shared_bytes_and_alignment() {
        for w in [1usize, 8, 24, 40, 64, 128, 256] {
            for block_rows in [32usize, 64, 128] {
                let nr_max = block_rows.min(w);
                let nr_pad_max = nr_max.div_ceil(16) * 16;
                let declared_shared = (nr_pad_max * (w + 96) + 96 * w + 10240) * 4;
                // Allocate 8-byte aligned backing just as the CPU pool's
                // 4096-byte aligned scratch provides.
                let mut words = vec![0u64; declared_shared.div_ceil(8)];
                let shared = unsafe {
                    std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), declared_shared)
                };
                for first in (0..w).step_by(block_rows) {
                    let nr = (first + block_rows).min(w) - first;
                    let nr_pad = (nr + 15) & !15;
                    let state_bytes = nr_pad * w * 4;
                    assert_eq!(state_bytes % 64, 0, "state_bytes must preserve cache-line & f64 alignment");
                    let (_, wy_raw) = shared.split_at_mut(state_bytes);
                    assert!(
                        wy_raw.len() >= WyWorkspace::bytes_needed(w, nr_pad),
                        "declared shared_bytes too small for w={w} block_rows={block_rows} nr={nr}"
                    );
                    let ws = WyWorkspace::from_bytes(wy_raw, w, nr_pad);
                    assert_eq!(ws.a_mat.len(), WY_CHUNK_SQ);
                    assert_eq!(ws.t_b.len(), WY_CHUNK_SQ);
                    assert_eq!(ws.t_bg.len(), WY_CHUNK_SQ);
                    assert_eq!(ws.qk_g.len(), WY_CHUNK_SQ);
                    assert_eq!(ws.q_buf.len(), WY_CHUNK * w);
                    assert_eq!(ws.k_buf.len(), WY_CHUNK * w);
                    assert_eq!(ws.w_k.len(), WY_CHUNK * w);
                    assert_eq!(ws.v_buf.len(), WY_CHUNK * nr_pad);
                    assert_eq!(ws.u_corr.len(), WY_CHUNK * nr_pad);
                    assert_eq!(ws.o_buf.len(), WY_CHUNK * nr_pad);
                }
            }
        }
    }
}
