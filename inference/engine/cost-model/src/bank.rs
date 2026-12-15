//! What a plan prices its bank's holdings with: the generic prior
//! assessment estimates with, from the model's headers and the machine's
//! standing figures alone, never live data or recorded data of a model. A
//! bank slot is worth the decode seconds it saves (the step `C` of the form
//! its slots decode in with the misses its slots leave,
//! [`StreamedLayers::step_seconds`]) times decode steps a second; a prompt
//! pass size the routed prefill seconds its fewer passes save
//! ([`routed_prompt_seconds`]) times requests a second; both rates the
//! workload prior's ([`WorkloadRates::prior`]).

use crate::census::RoutedKind;
use crate::compute::ExpertPass;
use crate::expert_lines::TierTransfer;
use crate::lines::ReadLine;
pub use crate::streamed::residency::ResidencyBounds;
use crate::streamed::{FormSeconds, HeldSlots, RoutingModel, StreamedLayers};
use seismic_measure::pricing::expert_union;
use std::fmt;

/// The load's serving rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkloadRates {
    /// Decode steps a second of serving.
    pub decode_steps_per_s: f64,
    /// The prefill's speed while it runs: tokens a second of prefill.
    pub prefill_tokens_per_s: f64,
    /// Requests a second of serving: each prefills its prompt once, in
    /// whole or from a resumed prefix, so the prompts prefilled a second
    /// too.
    pub requests_per_s: f64,
    /// Requests a second whose input the vision projector encodes.
    pub vision_uses_per_s: f64,
}

impl WorkloadRates {
    /// The rates before the load serves, with no request history to read:
    /// one stream that prefills `prefill_tokens` (the planned context) in
    /// `prefill_seconds`, then decodes `decode_steps` steps of
    /// `step_seconds`, then repeats.
    ///
    /// # Panics
    /// Where a figure is not positive and finite: a load that cannot
    /// prefill or step has no rates.
    pub fn prior(step_seconds: f64, decode_steps: f64, prefill_tokens: f64, prefill_seconds: f64) -> Self {
        for figure in [step_seconds, decode_steps, prefill_tokens, prefill_seconds] {
            assert!(figure.is_finite() && figure > 0.0, "a workload prior needs positive figures, not {figure}");
        }
        let span = prefill_seconds + decode_steps * step_seconds;
        Self {
            decode_steps_per_s: decode_steps / span,
            prefill_tokens_per_s: prefill_tokens / prefill_seconds,
            requests_per_s: 1.0 / span,
            vision_uses_per_s: 0.0,
        }
    }
}

/// A prior's figure past what a launch's coordinates hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PriorOverflow;

impl fmt::Display for PriorOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a prior's figure exceeds u32")
    }
}

impl std::error::Error for PriorOverflow {}

/// The standard assessment quote consists of a full-context prefill
/// and a terminal one-row decode, each admitted independently. These
/// coordinates specify comparable work, not observed request frequencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prior {
    prompt_rows: u32,
    launch_rows: u32,
    pub region_rows: u64,
}

impl Prior {
    /// Price every admitted prompt launch, including a partial final one.
    pub fn full_prompt(context: u64, launch_rows: u64, region_rows: u64) -> Result<Self, PriorOverflow> {
        assert!(context > 0, "invariant violated: a terminal row needs a nonempty context");
        assert!(launch_rows > 0, "invariant violated: a prior's launch has at least one row");
        assert!(region_rows > 0, "invariant violated: a prior's region has at least one row");
        Ok(Self {
            prompt_rows: u32::try_from(context).map_err(|_| PriorOverflow)?,
            launch_rows: u32::try_from(launch_rows).map_err(|_| PriorOverflow)?,
            region_rows,
        })
    }

    pub fn launches(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.prompt_rows).step_by(self.launch_rows as usize)
            .map(|depth| (self.launch_rows.min(self.prompt_rows - depth), depth))
    }

    pub fn decode_depth(&self) -> u32 {
        self.prompt_rows - 1
    }

    /// One terminal decode per full-prompt comparison.
    pub fn decode_steps(&self) -> u64 {
        1
    }

    pub fn rates<E>(&self, step_seconds: f64, mut resident: impl FnMut(u32, u32) -> Result<f64, E>) -> Result<WorkloadRates, E> {
        let mut prefill_seconds = 0.;
        for (rows, depth) in self.launches() {
            prefill_seconds += resident(rows, depth)?;
        }
        Ok(WorkloadRates::prior(step_seconds, self.decode_steps() as f64, self.prompt_rows as f64, prefill_seconds))
    }
}

/// Consecutive or not, the streamed layers of one routed kind: their kind
/// ([`ExpertPass::kind`]), its experts, the experts a row selects, how
/// many layers are of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassLayers {
    pub kind: RoutedKind,
    pub experts: u64,
    pub selected: u64,
    pub layers: u64,
}

impl PassLayers {
    /// The streamed layers of `passes` grouped by their routed kind, each
    /// layer's `experts` in decoder order, `selected` a row, in order of
    /// first appearance.
    ///
    /// # Panics
    /// Where two layers of one kind have other experts.
    pub fn of(passes: &ExpertPass, experts: impl IntoIterator<Item = u64>, selected: u64) -> Vec<Self> {
        let mut kinds = Vec::<Self>::new();
        for (layer, experts) in experts.into_iter().enumerate() {
            let kind = passes.kind(layer);
            match kinds.iter_mut().find(|known| known.kind == kind) {
                Some(known) => {
                    assert_eq!(known.experts, experts, "invariant violated: layers of {kind:?} have other experts");
                    known.layers += 1;
                }
                None => kinds.push(Self {
                    kind,
                    experts,
                    selected,
                    layers: 1,
                }),
            }
        }
        kinds
    }
}

/// Tile height shared by grouped expert placement, pass planning, and the
/// decoder's grouped prefill tensors. Every active expert pads to this height.
pub const ROUTED_TILE_ROWS: u64 = 16;

/// Expected rows in the grouped contractions under the same independent
/// row routing as `expert_union`. Each expert receives a binomial count
/// X with probability selected / experts per row. The device emits
/// ceil(X / T) blocks of T rows. Compute the expected padding from X mod T
/// by cyclic convolution, with storage independent of the prompt length.
pub(crate) fn routed_padded_choices(experts: u64, selected: u64, rows: u64) -> f64 {
    const T: usize = ROUTED_TILE_ROWS as usize;
    type Residues = [f64; T];
    fn add_counts(left: Residues, right: Residues) -> Residues {
        let mut sum = [0.; T];
        for (a, pa) in left.into_iter().enumerate() {
            for (b, pb) in right.iter().enumerate() {
                sum[(a + b) % T] += pa * pb;
            }
        }
        sum
    }

    assert!(selected > 0 && selected <= experts);
    if rows <= ROUTED_TILE_ROWS {
        return ROUTED_TILE_ROWS as f64 * expert_union(experts, selected, rows);
    }
    let probability = selected as f64 / experts as f64;
    let mut group = [0.; T];
    group[0] = 1. - probability;
    group[1] = probability;
    let mut total = [0.; T];
    total[0] = 1.;
    let mut remaining = rows;
    while remaining != 0 {
        if remaining & 1 != 0 {
            total = add_counts(total, group);
        }
        remaining >>= 1;
        if remaining != 0 {
            group = add_counts(group, group);
        }
    }
    let padding = total.iter().enumerate().skip(1)
        .map(|(r, mass)| (T - r) as f64 * mass)
        .sum::<f64>();
    rows as f64 * selected as f64 + experts as f64 * padding
}

/// The routed seconds a prompt of `prompt_rows` rows takes in passes over
/// `launches` launches of `region_rows` rows each, on the executor's costs
/// (`passes`): each pass reads, at every routed layer, the union its rows
/// choose of the layer's experts ([`expert_union`]), and computes their
/// choices (padded to [`ROUTED_TILE_ROWS`] per active expert), each routed kind
/// once at its layers' count; and it reads from storage the misses of that
/// union a partial bank does not hold (`reads`, a pass's seconds by its rows;
/// none where the bank holds every expert). Fewer, longer passes read each
/// expert fewer times, from the device's memory and from storage alike, and
/// pay per-expert tile padding fewer times.
///
/// # Panics
/// Where `region_rows` or `launches` is zero, or their product overflows `u64`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn routed_prompt_seconds(
    passes: &ExpertPass,
    routed: &[PassLayers],
    windows: u64,
    region_rows: u64,
    prompt_rows: u64,
    launches: u64,
    reads: &dyn Fn(u64) -> f64,
) -> f64 {
    prompt_passes(passes, routed, windows, region_rows, prompt_rows, launches)
        .map(|(rows, count, compute)| count as f64 * (compute + reads(rows)))
        .fold(0., |sum, pass| sum + pass)
}

fn prompt_passes<'a>(
    passes: &'a ExpertPass,
    routed: &'a [PassLayers],
    windows: u64,
    region_rows: u64,
    prompt_rows: u64,
    launches: u64,
) -> impl Iterator<Item = (u64, u64, f64)> + 'a {
    assert!(region_rows > 0, "invariant violated: a prompt pass's region has at least one row");
    assert!(launches > 0, "invariant violated: a prompt pass runs at least one launch");
    let pass_rows = region_rows.checked_mul(launches).expect("invariant violated: a prompt pass's rows overflow u64");
    assert!(windows > 0, "a grouped pass requires at least one window");
    let windows = windows as f64;
    [(pass_rows, prompt_rows / pass_rows), (prompt_rows % pass_rows, 1)]
        .into_iter()
        .filter(|&(rows, count)| rows != 0 && count != 0)
        .map(move |(rows, count)| {
            let compute = routed
                .iter()
                .map(|kind| {
                    let union = expert_union(kind.experts, kind.selected, rows);
                    let experts = union / windows;
                    let padded = routed_padded_choices(kind.experts, kind.selected, rows) / windows;
                    let compute_and_weights = passes.kind_seconds(
                        kind.kind,
                        experts,
                        padded,
                    );
                    kind.layers as f64 * windows * compute_and_weights
                })
                .sum::<f64>();
            (rows, count, compute)
        })
}

/// The prices of one bank's holdings under the workload prior: its layers
/// and their passes, its routed kinds, its windows, the model store's read
/// line, `C` the step at the prior's row and depth in each form, the
/// prior's rates, and the rows of a pass's region and of a prompt.
pub struct BankPrices {
    layers: StreamedLayers,
    pass: ExpertPass,
    routed: Vec<PassLayers>,
    windows: u64,
    read: ReadLine,
    compute: FormSeconds,
    rates: WorkloadRates,
    region_rows: u64,
    prompt_rows: u64,
    decode_rows: u64,
    tier_transfer: TierTransfer,
}

impl BankPrices {
    /// The prices of a bank of `layers`, its passes `pass` over `routed`, in
    /// `windows` windows, its file reads along `read`, its step `compute`
    /// in each form, under `rates`, its passes' regions `region_rows` rows,
    /// its prompts `prompt_rows`, and decode/verify passes of up to
    /// `decode_rows` rows.
    ///
    /// # Panics
    /// Where `region_rows` or `decode_rows` is zero.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layers: StreamedLayers,
        pass: ExpertPass,
        routed: Vec<PassLayers>,
        windows: u64,
        read: ReadLine,
        compute: FormSeconds,
        rates: WorkloadRates,
        region_rows: u64,
        prompt_rows: u64,
        decode_rows: u64,
    ) -> Self {
        assert!(region_rows > 0, "invariant violated: a bank's prompt region has at least one row");
        assert!(decode_rows > 0, "invariant violated: a bank's decode row budget is at least one row");
        let tier_transfer = if layers
            .lines()
            .iter()
            .any(|l| matches!(l.host.tier, crate::expert_lines::HostTier::Discrete(_)))
        {
            TierTransfer::LinkZeroCopy
        } else {
            TierTransfer::UnifiedInPlace
        };
        Self {
            layers,
            pass,
            routed,
            windows,
            read,
            compute,
            rates,
            region_rows,
            prompt_rows,
            decode_rows,
            tier_transfer,
        }
    }

    /// Attach an explicit [`TierTransfer`] mode (e.g. [`TierTransfer::DiscreteDma`]
    /// for asynchronous CE H2D DMA fills in [`Self::prompt_seconds`]).
    ///
    /// # Panics
    /// Where `tier_transfer` conflicts with the layers' static [`crate::HostTier`].
    pub fn with_tier_transfer(mut self, tier_transfer: TierTransfer) -> Self {
        for lines in self.layers.lines() {
            tier_transfer.assert_matches_tier(&lines.host.tier);
        }
        self.tier_transfer = tier_transfer;
        self
    }

    /// Conservative time for any non-whole holding. Includes rounding
    /// of the file-backed timeline even when no particular misses are known.
    pub fn streamed_lower_bound(&self) -> f64 {
        self.layers.streamed_floor(self.compute.streamed)
    }

    /// Prepare lower bounds shared by all boxes of one pass geometry.
    pub fn residency_bounds(&self, launches: u64) -> ResidencyBounds<'_> {
        let mut bounds = self.layers.decode_envelope(self.compute, self.read);
        for (rows, count, compute) in prompt_passes(
            &self.pass, &self.routed, self.windows, self.region_rows, self.prompt_rows, launches,
        ) {
            bounds.add_pass(rows, count, compute, self.tier_transfer);
        }
        bounds
    }

    /// A decode step's seconds holding `held` of each layer's experts.
    pub fn step_seconds(&self, held: &HeldSlots) -> f64 {
        self.layers.step_seconds(RoutingModel::GenericPrior, self.read, held, 1.0, self.compute).total_seconds
    }

    /// Routed computation and storage misses of each prompt pass.
    pub fn prompt_seconds(&self, launches: u64, held: &HeldSlots) -> f64 {
        let reads = |rows: u64| self.layers.pass_reads(self.read, self.tier_transfer, held, rows as f64);
        routed_prompt_seconds(
            &self.pass,
            &self.routed,
            self.windows,
            self.region_rows,
            self.prompt_rows,
            launches,
            &reads,
        )
    }

    /// A whole-context prompt's resident routed seconds in the unwindowed
    /// resident form (`windows = 1`, `launches = 1` of `region_rows`, zero
    /// storage misses): the routed component inside
    /// [`WorkloadRates::prefill_tokens_per_s`].
    pub fn resident_routed_prompt_seconds(&self) -> f64 {
        routed_prompt_seconds(&self.pass, &self.routed, 1, self.region_rows, self.prompt_rows, 1, &|_| 0.0)
    }

    /// The prior's rates.
    pub fn rates(&self) -> WorkloadRates {
        self.rates
    }

    /// The model store's read line.
    pub fn read(&self) -> ReadLine {
        self.read
    }

    /// The free records the model store's path needs for moves of `bytes`
    /// stored bytes, the bank holding `held` ([`PathRecords::of`]), with
    /// lookahead hints spanning `hint_leads` layers ahead
    /// (`designs/streamed-decode.md` §5, §6.4): each read ahead holds its
    /// staging record across its own read `λ + b·D⁻¹` plus queueing behind
    /// the `hint_leads` layers of demand reads (`hint_leads · reads / L`),
    /// and each move's victim is released after the mean deadline-ordered
    /// wait ([`PathRecords::release`]) of a decode step at `held` and its
    /// reads; none where the line has no bandwidth term.
    ///
    /// Plan-time pricing: the size that minimises the step weighs a record
    /// more of reserve, a slot less (its misses' rise on the placement
    /// shadows' miss curve, times their read), against the reads it unblocks
    /// (the path's rate times the chance a move finds no free record).
    /// Neither marginal is priced before the load runs, so the plan holds
    /// the mean release's records and leaves that trade to the running
    /// load.
    pub fn paths(&self, bytes: u64, held: &HeldSlots, saturation_bytes: u64) -> Option<PathRecords> {
        let layers: u64 = self.routed.iter().map(|kind| kind.layers).sum();
        self.layers.path_records(self.read, self.compute, bytes, held, layers, self.decode_rows, saturation_bytes)
    }
}

/// The free records a path needs so that no move it starts is ever blocked
/// by a missing one: the records its moves hold from issue to landing at
/// the rate it reads them (`ahead`, staging records), and those beside them
/// whose victims the device still reads (`reserve`, the tier records kept
/// free). Each is the path's rate times a measured time: a move's read
/// plus its demand queue wait across the hint window, and its read with
/// its victim's release after it (`designs/streamed-decode.md` §5, §6.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathRecords {
    pub ahead: u64,
    pub reserve: u64,
}

impl PathRecords {
    /// No records: a bank that reads nothing ahead.
    pub const NONE: Self = Self { ahead: 0, reserve: 0 };

    /// The records of a path reading moves of `bytes` stored bytes along
    /// `line`, each read ahead queued `queue` seconds behind demand reads
    /// across the hint window (`hint_leads · reads / L`) and each move's
    /// victim released `release` seconds after the move lands
    /// (`designs/streamed-decode.md` §5, §6.4). By Little's Law at the path's
    /// rate `1 / (b·D⁻¹)`: a read ahead holds its staging record for
    /// `read + queue` (`ahead = ⌈(λ + b·D⁻¹ + queue)/(b·D⁻¹)⌉`), and its
    /// victim is held `release` beyond the read
    /// (`reserve = max(ahead, ⌈(λ + b·D⁻¹ + release)/(b·D⁻¹)⌉)`).
    /// None where a move costs no transfer time (a line without a bandwidth
    /// term, as memory's): its rate is no line's to give.
    pub fn of(line: ReadLine, bytes: u64, queue: f64, release: f64) -> Option<Self> {
        let transfer = line.transfer_seconds(bytes as f64);
        if transfer <= 0. {
            return None;
        }
        assert!(queue >= 0., "invariant violated: a move queued {queue} s behind demand");
        assert!(release >= 0., "invariant violated: a victim released {release} s after its move");
        let read = line.seconds(bytes);
        let records = |seconds: f64| (seconds / transfer).ceil() as u64;
        let ahead = records(read + queue);
        let reserve = records(read + release).max(ahead);
        Some(Self { ahead, reserve })
    }

    /// The mean time from a move's issue to its victim's release, for moves
    /// a decode step of `step` seconds issues earliest deadline first while
    /// its reads take `reads` of them. A move for layer fraction `x` of the
    /// next step evicts a victim of layer `x` of this one, free once the
    /// device passes `x`, at `x·step`; issued in layer order at the path's
    /// pace, it starts at `x·reads`. So it waits `x·(step − reads)`, whose
    /// mean over the layers is `(step − reads)/2`. A step its reads fill
    /// releases each victim as its move is issued.
    pub fn release(step: f64, reads: f64) -> f64 {
        (step - reads).max(0.) / 2.
    }

    /// Effective transfer-seconds of peak simultaneous unreleased victims
    /// across a decode step of `step` seconds whose reads take `reads` seconds.
    ///
    /// Issuing `N = reads / transfer` moves at the path's full rate during
    /// `[0, reads]` while victims release at `x·step` reaches its peak at
    /// `t = reads`, when all `N` moves are issued and `reads / step` of layers
    /// have already passed: `V_max = N · (1 − reads / step)`. Multiplied by
    /// `transfer` for [`Self::of`], this is `reads · (step − reads).max(0) / step`:
    /// zero when `reads == 0` (no moves, no victims) or `reads >= step`
    /// (drive-bound), equal to `release(step, reads)` at `reads == step / 2`,
    /// and strictly bounded by `reads` so high hit rates never inflate
    /// `reserve` past the step's actual miss count.
    pub fn release_load(step: f64, reads: f64) -> f64 {
        if step <= 0. || reads <= 0. {
            return 0.;
        }
        reads * (step - reads).max(0.) / step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::HostReads;
    use seismic_measure::pricing::{Format, Rates};

    fn empty_pass() -> ExpertPass {
        let rates = Rates {
            activation: Format("bf16"),
            weights: Vec::new(),
            flops: Vec::new(),
            history: Vec::new(),
            launch: 0.,
            decode: None,
        };
        ExpertPass::new(rates, Vec::new(), HostReads::Read).unwrap()
    }

    #[test]
    fn full_prompt_quote_preserves_units_and_launch_boundaries() {
        let quote = Prior::full_prompt(75, 32, 32).unwrap();
        assert_eq!(quote.launches().collect::<Vec<_>>(), [(32, 0), (32, 32), (11, 64)]);
        assert_eq!(quote.decode_depth(), 74);
        for scale in [1., 1024.] {
            let rates = quote.rates(2. * scale, |rows, depth| Ok::<_, ()>((rows + depth) as f64 * scale)).unwrap();
            assert_eq!(rates.requests_per_s * scale, 1. / (32. + 64. + 75. + 2.));
            assert_eq!(rates.decode_steps_per_s, rates.requests_per_s);
            assert_eq!(rates.prefill_tokens_per_s * scale, 75. / (32. + 64. + 75.));
        }
        let one = Prior::full_prompt(1, 32, 32).unwrap();
        assert_eq!(one.launches().collect::<Vec<_>>(), [(1, 0)]);
        assert_eq!(one.decode_depth(), 0);
        assert_eq!(Prior::full_prompt(u64::MAX, 32, 32), Err(PriorOverflow));
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn prior_rejects_zero_launch_rows() {
        let _ = Prior::full_prompt(1024, 0, 16);
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn prior_rejects_zero_region_rows() {
        let _ = Prior::full_prompt(1024, 16, 0);
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn routed_prompt_seconds_rejects_zero_region_rows() {
        let pass = empty_pass();
        let _ = routed_prompt_seconds(&pass, &[], 1, 0, 128, 1, &|_| 0.);
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn routed_prompt_seconds_rejects_zero_launches() {
        let pass = empty_pass();
        let _ = routed_prompt_seconds(&pass, &[], 1, 16, 128, 0, &|_| 0.);
    }
}
