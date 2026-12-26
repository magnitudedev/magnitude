// Shared pieces of the routed (mixture-of-experts) CPU entries, built on the
// projection library: the record an expert's weights are read from, the
// paired gate/up expansion with the routed SiLU . mul epilogue, the live-row
// count of a grouped block and the router's top-K selection (`ranked`). The
// counterpart of `metal/lib/routed/routed.h`, `cuda/lib/routed/routed.cuh`
// and `vulkan/lib/routed/routed.glsl`.
//
// Expert-stacked weights: an [E, N, K] tensor is a record port, bound as its
// records' address table (`Records`), and an expert's weights are the N rows
// of its record, wherever that record lies.
//
// Numerics (routed.seismic): the expansion accumulates gate and up in F32 and
// publishes their `glu` (functions.seismic); down projections are published
// to the activation element before they are weighted.

use super::super::core::{activation, functions, reduce};
use super::super::projection::projection;
use super::ranked;
use seismic::cpu::quant::Q8Block;
use seismic::cpu::slab::Records;
use seismic::cpu::{Dense, Scratch, Store, Weights};

/// An expert-stacked weight's records, each an expert's weights.
pub type Stack<'w> = Records<Weights<'w>>;

/// The weights of record `record` of `stack`.
#[inline(always)]
pub fn record<'w>(stack: &Stack<'w>, record: i32) -> Weights<'w> {
    stack.record(usize::try_from(record).expect("a routed record index is non-negative"))
}

/// Reusable thread-local scratch for multi-row Trellis `tile_q8` projections
/// inside routed MoE blocks. Retains allocated capacity across work items
/// (avoiding grow/shrink allocator thrashing on large prefills) and only clears
/// padding lanes of partial final strips rather than memsetting whole buffers.
#[inline(always)]
fn with_trellis_scratch<R>(
    n_tiles: usize,
    live: usize,
    blocks: usize,
    zero_tail: bool,
    out1_len: usize,
    out2_len: usize,
    f: impl FnOnce(&mut [seismic::cpu::quant::Q8Tile], &mut [f32], &mut [f32]) -> R,
) -> R {
    use seismic::cpu::quant::{Q8Tile, TILE_ROWS};
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<Q8Tile>, Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (tiles, out1, out2) = &mut *guard;
        if tiles.len() < n_tiles {
            tiles.resize(n_tiles, Q8Tile::ZERO);
        }
        // Only zero the final strip for gathered `place` calls when `live` is
        // not a multiple of `TILE_ROWS` (`interleave` zeroes its own tail).
        if zero_tail && n_tiles > 0 && !live.is_multiple_of(TILE_ROWS) {
            let tail_start = (live / TILE_ROWS) * blocks;
            tiles[tail_start..n_tiles].fill(Q8Tile::ZERO);
        }
        if out1.len() < out1_len {
            out1.resize(out1_len, 0.0);
        }
        if out2.len() < out2_len {
            out2.resize(out2_len, 0.0);
        }
        f(&mut tiles[..n_tiles], &mut out1[..out1_len], &mut out2[..out2_len])
    })
}

/// Interleaves `order[..live]` rows from `q8_all` into reusable TLS `Q8Tile`s
/// and projects a paired Trellis `(gate, up)` weight block ONCE across all
/// `live` rows (avoiding `live`x redundant Trellis weight reads and decodes).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn trellis_pair_gathered(
    gate: &Weights<'_>,
    up: &Weights<'_>,
    first: usize,
    n_rows: usize,
    q8_all: &[Q8Block],
    blocks: usize,
    order: &[i32],
    consume: impl FnOnce(&[f32], &[f32]),
) {
    let live = order.len();
    let n_tiles = seismic::cpu::quant::tiles(live, blocks);
    with_trellis_scratch(n_tiles, live, blocks, true, live * n_rows, live * n_rows, |tiles, gate_out, up_out| {
        for (lane, &src) in order.iter().enumerate() {
            let source = src as usize;
            let group_tiles = &mut tiles[lane / seismic::cpu::quant::TILE_ROWS * blocks..][..blocks];
            let src_blocks = &q8_all[source * blocks..(source + 1) * blocks];
            for (tile, blk) in group_tiles.iter_mut().zip(src_blocks) {
                unsafe {
                    seismic::cpu::quant::Q8Tile::place(
                        tile,
                        lane % seismic::cpu::quant::TILE_ROWS,
                        blk,
                    )
                };
            }
        }
        gate.tile_q8(first, tiles, live, gate_out);
        up.tile_q8(first, tiles, live, up_out);
        consume(gate_out, up_out);
    });
}

/// Interleaves `order[..live]` rows from `q8_all` into reusable TLS `Q8Tile`s
/// and projects one Trellis weight block ONCE across all `live` rows.
#[inline(always)]
pub fn trellis_single_gathered(
    weight: &Weights<'_>,
    first: usize,
    n_rows: usize,
    q8_all: &[Q8Block],
    blocks: usize,
    order: &[i32],
    consume: impl FnOnce(&mut [f32]),
) {
    let live = order.len();
    let n_tiles = seismic::cpu::quant::tiles(live, blocks);
    with_trellis_scratch(n_tiles, live, blocks, true, live * n_rows, 0, |tiles, out, _| {
        for (lane, &src) in order.iter().enumerate() {
            let source = src as usize;
            let group_tiles = &mut tiles[lane / seismic::cpu::quant::TILE_ROWS * blocks..][..blocks];
            let src_blocks = &q8_all[source * blocks..(source + 1) * blocks];
            for (tile, blk) in group_tiles.iter_mut().zip(src_blocks) {
                unsafe {
                    seismic::cpu::quant::Q8Tile::place(
                        tile,
                        lane % seismic::cpu::quant::TILE_ROWS,
                        blk,
                    )
                };
            }
        }
        weight.tile_q8(first, tiles, live, out);
        consume(out);
    });
}

/// Interleaves `live` contiguous `Q8Block` rows into reusable TLS `Q8Tile`s
/// and projects a paired Trellis `(gate, up)` weight block ONCE across all rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn trellis_pair_contiguous(
    gate: &Weights<'_>,
    up: &Weights<'_>,
    first: usize,
    n_rows: usize,
    q8_rows: &[Q8Block],
    live: usize,
    blocks: usize,
    consume: impl FnOnce(&[f32], &[f32]),
) {
    let n_tiles = seismic::cpu::quant::tiles(live, blocks);
    with_trellis_scratch(n_tiles, live, blocks, false, live * n_rows, live * n_rows, |tiles, gate_out, up_out| {
        seismic::cpu::quant::interleave(q8_rows, live, blocks, tiles);
        gate.tile_q8(first, tiles, live, gate_out);
        up.tile_q8(first, tiles, live, up_out);
        consume(gate_out, up_out);
    });
}

/// Interleaves `live` contiguous `Q8Block` rows into reusable TLS `Q8Tile`s
/// and projects one Trellis weight block ONCE across all `live` rows.
#[inline(always)]
pub fn trellis_single_contiguous(
    weight: &Weights<'_>,
    first: usize,
    n_rows: usize,
    q8_rows: &[Q8Block],
    live: usize,
    blocks: usize,
    consume: impl FnOnce(&mut [f32]),
) {
    let n_tiles = seismic::cpu::quant::tiles(live, blocks);
    with_trellis_scratch(n_tiles, live, blocks, false, live * n_rows, 0, |tiles, out, _| {
        seismic::cpu::quant::interleave(q8_rows, live, blocks, tiles);
        weight.tile_q8(first, tiles, live, out);
        consume(out);
    });
}

/// The expansion of weight rows `first..first + out.len()` (at most
/// `projection::MAX_BLOCK`) of a paired gate/up operand against the F32
/// activation row `x` (or its quantized form `q8`), as published F32: the
/// `glu` of `gate_scale * gate` and `up_scale * up` (functions.seismic;
/// `functions` code `function`, [`functions::clamped_glu`] at `limit` where
/// the expansion has one; the scales: the expert's second-level scales on
/// the accumulators, 1 where a port is absent, which leaves every bit as it
/// is).
#[inline(always)]
pub fn expand<A: Dense>(
    gate: &Weights<'_>,
    up: &Weights<'_>,
    first: usize,
    x: &[f32],
    q8: Option<&[Q8Block]>,
    function: i32,
    limit: Option<f32>,
    gate_scale: functions::Scale<impl Fn(usize) -> f32>,
    up_scale: functions::Scale<impl Fn(usize) -> f32>,
    out: &mut [f32],
) {
    let mut up_sums = [0.0f32; projection::MAX_ROWS];
    let up_sums = &mut up_sums[..out.len()];
    projection::project_arithmetic(gate, first, x, q8, out);
    projection::project_arithmetic(up, first, x, q8, up_sums);
    gate_scale.apply(first, out);
    up_scale.apply(first, up_sums);
    let pairs = out.iter_mut().zip(up_sums.iter()).map(|(target, up)| {
        let gate = *target;
        (target, gate, *up)
    });
    functions::glu_row::<A, _>(function, limit, (1.0, 1.0), pairs, |target, value| *target = value);
}

/// [`expand`] stored to a row span of `A` elements.
#[inline(always)]
pub fn expand_into<A: Dense>(
    gate: &Weights<'_>,
    up: &Weights<'_>,
    first: usize,
    x: &[f32],
    q8: Option<&[Q8Block]>,
    function: i32,
    limit: Option<f32>,
    gate_scale: functions::Scale<impl Fn(usize) -> f32>,
    up_scale: functions::Scale<impl Fn(usize) -> f32>,
    out: Store<'_, A>,
) {
    let mut values = [0.0f32; projection::MAX_ROWS];
    let values = &mut values[..out.len()];
    expand::<A>(gate, up, first, x, q8, function, limit, gate_scale, up_scale, values);
    activation::store::<A>(values, out);
}

/// A 1D per-expert scale factor (`expert_scale[expert]` when `scales > 0`,
/// else 1.0), used by router weight folding (`routed_route`, `routed_select`).
#[inline(always)]
pub fn scale_factor(scales: u64, get: impl Fn(usize) -> f32, expert: i32) -> f32 {
    if scales == 0 {
        1.0
    } else {
        get(usize::try_from(expert).expect("a routed expert index is non-negative"))
    }
}

/// A 2D routed scale port `[S, R]` for `expert`: absent when `s_dim == 0`,
/// per-expert scalar when `r_dim <= 1`, or per-row when `r_dim > 1`.
#[inline(always)]
pub fn expert_scale(
    s_dim: u64,
    r_dim: u64,
    get: impl Fn(usize, usize) -> f32 + Copy,
    expert: i32,
) -> functions::Scale<impl Fn(usize) -> f32 + Copy> {
    if s_dim == 0 {
        functions::Scale::One
    } else {
        let e = usize::try_from(expert).expect("a routed expert index is non-negative");
        if r_dim > 1 {
            functions::Scale::Rows(move |row| get(e, row))
        } else {
            functions::Scale::Scalar(get(e, 0))
        }
    }
}

/// The activated projection of weight rows `first..first + out.len()` of an
/// up-only operand against the F32 activation row `x` (or `q8`), stored to a
/// row span of `A` elements: `A(act(A(scale * up)))` (`scale`: the weight's
/// second-level scale on the accumulator).
#[inline(always)]
pub fn activated_into<A: Dense>(
    up: &Weights<'_>,
    first: usize,
    x: &[f32],
    q8: Option<&[Q8Block]>,
    function: i32,
    scale: functions::Scale<impl Fn(usize) -> f32>,
    mut out: Store<'_, A>,
) {
    let mut ups = [0.0f32; projection::MAX_ROWS];
    let ups = &mut ups[..out.len()];
    projection::project_arithmetic(up, first, x, q8, ups);
    scale.apply(first, ups);
    for (target, up) in out.iter_mut().zip(ups.iter()) {
        target.set(functions::activated_value::<A>(function, *up));
    }
}

/// The live rows of a grouped block: its `order` row is one expert's source
/// rows followed by -1 padding, so the count is the index of the first -1.
#[inline(always)]
pub fn block_rows(order: &[i32]) -> usize {
    order.partition_point(|row| *row >= 0)
}

/// The entry a map row holds for the step (`held`, routed.seismic): `map(w)`
/// its word w (MAP_RECORD, the MAP_FROM and MAP_UNTIL pairs, each low word
/// first), `step(w)` the step pair's word w; -1 unless MAP_FROM <= q <
/// MAP_UNTIL.
#[inline(always)]
pub fn held(map: impl Fn(usize) -> i32, step: impl Fn(usize) -> i32) -> i32 {
    let pair = |word: &dyn Fn(usize) -> i32, at: usize| u64::from(word(at) as u32) | (u64::from(word(at + 1) as u32) << 32);
    let q = pair(&step, crate::constants::STEP_LOW as usize);
    let record = map(crate::constants::MAP_RECORD as usize);
    let held = pair(&map, crate::constants::MAP_FROM as usize) <= q
        && q < pair(&map, crate::constants::MAP_UNTIL as usize);
    if held { record } else { -1 }
}

/// The resolved source of expert `expert`: `held(expert)` through the layer's
/// map (`mapped` > 0), or -2 - `expert` without a map (`mapped` == 0).
#[inline(always)]
pub fn expert_slot(mapped: u64, held: impl Fn(usize) -> i32, expert: i32) -> i32 {
    match mapped {
        0 => -2 - expert,
        _ => held(usize::try_from(expert).expect("a routed expert index is non-negative")),
    }
}

/// The weights at resolved `slot`: `None` when skipped (-1), record `slot` of
/// `records` (`slot` >= 0), or record -2 - `slot` of `experts` (`slot` <= -2).
#[inline(always)]
pub fn expert_weights<'w>(
    experts: &Stack<'w>,
    records: &Stack<'w>,
    slot: i32,
) -> Option<Weights<'w>> {
    match slot {
        -1 => None,
        0.. => Some(record(records, slot)),
        _ => Some(record(experts, -2 - slot)),
    }
}

/// Where a decode choice reads its weights (`decode_source`): a record of
/// the bank's stacks, or of the host tier's, read in place.
#[derive(Clone, Copy)]
pub enum Place {
    Bank(i32),
    Tier(i32),
}

impl Place {
    /// The weights this place reads: its record of `bank` or of `tier`.
    #[inline(always)]
    pub fn of<'w>(self, bank: &Stack<'w>, tier: &Stack<'w>) -> Weights<'w> {
        match self {
            Place::Bank(index) => record(bank, index),
            Place::Tier(index) => record(tier, index),
        }
    }
}

/// Where a decode expert entry reads a choice's weights from, of expert
/// `expert` (`decode_source`, routed.seismic): the expert itself without
/// sources (`rows` 0, a resident layer), else the step's source
/// (`source()`, the choice's SOURCE_RECORD word): a bank record (>= 0), a
/// tier record t as -2 - t; `None` where it names none (-1, a choice that
/// reads no record and contributes nothing; when is stated there).
#[inline(always)]
pub fn decode_source(rows: u64, source: impl Fn() -> i32, expert: i32) -> Option<Place> {
    match rows {
        0 => (expert >= 0).then_some(Place::Bank(expert)),
        _ => match source() {
            -1 => None,
            record @ 0.. => Some(Place::Bank(record)),
            tier => Some(Place::Tier(-2 - tier)),
        },
    }
}

/// Writes the grids of an expert pass over `used` blocks of `tile_rows`
/// rows (`routed_experts`) into `grids`, in launch order (expand, down):
/// `expand_items` items of each used block, `down_items` items of each used
/// block; and clears the used rows' arrival counters (`arrivals`, a word a
/// product row), which the expand launch's epilogue counts its stored
/// features on (`projection::emit`). The one work item of its launch writes
/// them.
#[inline(always)]
pub fn expert_grids(
    grids: [Scratch<'_>; 2],
    arrivals: Scratch<'_>,
    used: i32,
    tile_rows: usize,
    expand_items: usize,
    down_items: usize,
) {
    let values = [[expand_items as i32, used, 1], [down_items as i32, used, 1]];
    for (grid, value) in grids.iter().zip(values) {
        // SAFETY: each grid is a 12-byte scratch buffer the caller alone writes.
        unsafe { grid.slice_mut::<i32>(0, 3) }.copy_from_slice(&value);
    }
    let rows = usize::try_from(used).expect("a used block count is not negative") * tile_rows;
    // SAFETY: a word a product row of the used blocks, this item's alone.
    unsafe { arrivals.slice_mut::<u32>(0, rows) }.fill(0);
}

/// The arrival of `arrived` features an expand work item stored into
/// product row `row` (of `width` values, in `rows`): the row's last arrival
/// forms the down projection's operand of it in place, its Q8 blocks into
/// `quantized` where the INT8 form reads them and `recipe` in place, as
/// `projection::emit` forms an operand; a row that needs neither arrives
/// nowhere, nor does an item that stored none of it (a counter it would
/// read at its completed value).
///
/// # Safety
/// As `projection::emit`: the buffers are the entry's product rows, their
/// Q8 blocks and their cleared counters, and each feature of the row
/// arrives once, after its store.
#[inline(always)]
pub unsafe fn product_arrival(
    rows: Scratch<'_>,
    quantized: Option<Scratch<'_>>,
    recipe: seismic::OperandRecipe,
    arrivals: Scratch<'_>,
    width: usize,
    row: usize,
    arrived: usize,
) {
    if (quantized.is_some() || recipe.transforms_rows()) && arrived > 0 {
        // SAFETY: the caller's.
        unsafe { projection::emit(rows, quantized, recipe, arrivals, width, row, arrived, |_| {}) };
    }
}

/// The route of one row from its router logits: the softmax over every
/// expert, then its K winners by `ranked::rank`, rank r stored at slot
/// K - 1 - r with its ranked probability; with `normalize` the scores are
/// divided by their slot-order sum; then each score is multiplied by its
/// expert's `expert_scale` factor ([`scale_factor`] over a port of `scales`
/// values). `probabilities` is E values and `order` E indices of work space.
#[inline(always)]
pub fn select(
    logits: &[f32],
    probabilities: &mut [f32],
    order: &mut [u32],
    normalize: bool,
    (scales, expert_scale): (u64, impl Fn(usize) -> f32),
    routes: &mut [i32],
    scores: &mut [f32],
) {
    let maximum = reduce::max(logits);
    let probabilities = &mut probabilities[..logits.len()];
    for (probability, logit) in probabilities.iter_mut().zip(logits) {
        *probability = (logit - maximum).exp();
    }
    let total = reduce::sum(probabilities);
    for probability in probabilities.iter_mut() {
        *probability /= total;
    }
    ranked::rank(order, |expert| probabilities[expert]);
    let k = routes.len();
    for (rank, winner) in order[..k].iter().enumerate() {
        routes[k - 1 - rank] = *winner as i32;
        scores[k - 1 - rank] = ranked::ranked(probabilities[*winner as usize]);
    }
    if normalize {
        let denominator = scores.iter().fold(0.0f32, |sum, score| sum + score);
        for score in scores.iter_mut() {
            *score /= denominator;
        }
    }
    for (score, expert) in scores.iter_mut().zip(routes.iter()) {
        *score *= scale_factor(scales, &expert_scale, *expert);
    }
}
