//! The load's decode passes as measured ([`Passes`]): the one record of
//! what a pass takes, of which every decision priced by a pass's time
//! reads its own figure, and none keeps another.
//!
//! - **Read-ahead admission & miss stall** ([`Passes::read_admission`],
//!   `magnitude_cost_model::ReadAdmission`): the seconds a pass parked per
//!   file miss (falling back to plain-pass stall), the drive line, and
//!   whether the drive is the binding term, by which every read ahead is
//!   admitted (`ReadAdmission::break_even`) and the hint gate values what
//!   its reads save (`gate::HintGate`).
//! - **The terms** ([`Measured`], `magnitude_cost_model::Terms`): a pass's
//!   busy seconds on each resource, by how many front rows it ran a
//!   sequence (its depth): its resident compute (its time less what it
//!   parked on the drive and what its misses served on the CPU or over the
//!   link held it, [`Pass::served`]); the drive's (the reads its exact rows
//!   needed, read ahead or on demand, along the drive's line,
//!   `seismic_io::Line`); beside a host tier the link's (its reads in place
//!   and the moves beside it), the CPU site's and host memory's; and its
//!   whole time; the moves' share of each layer the route's lines carry
//!   ([`Passes::moves`]), and the shares of the time a promotion's copy is
//!   priced beside ([`Passes::beside`]).
//! - **The regime** ([`Measured`]): what the pass is decided on
//!   (`magnitude_cost_model::Regime`, the domain's `TwoRowPricing`): the
//!   resident compute for each observed single-chain form and depth,
//!   each term's seconds a miss of the memory the
//!   GPU computes from holds it ([`Pass::missed`]); the reads ahead nothing
//!   used, by the depth of the row whose name led them, at the drive's
//!   seconds a read, over the front passes that ran that depth; the stall a
//!   miss held a plain pass; whether the latest pass verified; and the
//!   guesses' stand rates, read from their one owner
//!   (`interest::Stands`).
//! - **The routes** ([`Routed`], [`Measured::routes`]): how a sequence's
//!   consecutive tokens share experts (the experts each lag's token adds to
//!   those of the tokens between) and the share of its picks the bank
//!   held. Route observations do not establish unmeasured pass times.
//!
//! Every figure is a mean over the decode passes of the bank-wide turnover's
//! window (`horizon::Window` on `horizon::Times::bank_epoch`): a pass's
//! terms price every group's reads, so they roll on the bank-wide turnover
//! rather than any single group's.

use super::telemetry::FRONT_DEPTHS;
use crate::experts::horizon::{self, RegimeEpoch, RegimeWindow, Time};
use crate::experts::interest::Stands;
#[cfg(test)]
use crate::experts::interest::Form;
use magnitude_cost_model::{
    DemandStall, FreshLagModel, HeldFraction, HostMemoryDomain, LiveObservation, NonNegativeF64,
    PathAdmission, ReadLine, StandObservation, StallObservation, Terms, UnitRate,
};
use std::ops::AddAssign;

/// One decode pass as timed: its launch's rows, its depth (the guessed rows
/// it ran a sequence, front or acceptable, 0 of a pass of none), whether
/// they were verify rows (`verifies`), its seconds, the seconds it
/// parked on its misses, its file misses, its exact rows' misses of the
/// memory the GPU computes from (`missed`: its file and host tier misses,
/// and on unified memory the reads ahead they used, which landed there),
/// the drive's reads they needed (`reads`: its file misses and the reads
/// ahead they used), the reads ahead its step spent that nothing used, by
/// the depth of the row whose name led them, those front and exact rows
/// led at index 0 and those verify rows led at 1 (`unused`, issued less
/// cancelled and used, so a step may show some below zero), its busy
/// seconds on every path and in-place tier, what its misses served on the
/// CPU or over the link held it past its hits (`served`), and what its
/// exact rows' routes showed. The paths and tiers: the drive's seconds of the reads its exact
/// rows needed; the link's of its reads in place and the moves beside them
/// (`link`), of which the moves' (`moved`, of `moved_records` records); the
/// CPU site's requests' (`cpu`); and host memory's reads and landings
/// (`memory`). None but the drive's on unified memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Pass {
    pub rows: u32,
    pub depth: usize,
    pub verifies: bool,
    pub seconds: f64,
    pub parked: f64,
    pub misses: f64,
    pub missed: f64,
    pub reads: f64,
    pub unused: [[f64; DEPTHS]; 2],
    pub drive: f64,
    pub link: f64,
    pub moved: f64,
    pub moved_records: f64,
    /// Opportunistic link staging busy seconds and record count, tracked
    /// separately from permanent `moved` (promotions/write-backs) so
    /// `POLICY_LINK_BUSY_NS` and promotion earning are never polluted.
    pub staged_link: f64,
    pub staged_records: f64,
    pub cpu: f64,
    pub memory: f64,
    pub served: f64,
    pub routed: Routed,
}

/// The lags a sequence's routes are measured at: one to the most front
/// rows a pass runs it.
pub(super) const LAGS: usize = DEPTHS - 1;

/// What a pass's exact rows' routes showed, summed over its streamed
/// layers: at each lag `j` (index `j − 1`), the experts its token chose
/// that none of its sequence's `j` tokens before chose (`fresh`), over the
/// layers whose tokens that far back were seen (`layers`); and its picks,
/// and those the bank held (resident or tier-held, every choice but a file
/// miss). A pass of several sequences' exact rows, which are not one
/// sequence's tokens, shows none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Routed {
    pub fresh: [f64; LAGS],
    pub layers: [f64; LAGS],
    pub picks: f64,
    pub held: f64,
}

impl Routed {
    /// `self + routed`.
    fn add(&mut self, routed: &Routed) {
        for lag in 0..LAGS {
            self.fresh[lag] += routed.fresh[lag];
            self.layers[lag] += routed.layers[lag];
        }
        self.picks += routed.picks;
        self.held += routed.held;
    }
}

/// Sums of passes, field by field: a window's, and the verify passes among
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sums {
    passes: f64,
    verifying: f64,
    by_depth: [[f64; DEPTHS]; 2],
    pass: Pass,
}

impl Pass {
    /// `self + pass`, of every summed field (a sum's rows, depth and form
    /// are none of a sum).
    fn add(&mut self, pass: &Pass) {
        self.seconds += pass.seconds;
        self.parked += pass.parked;
        self.misses += pass.misses;
        self.missed += pass.missed;
        self.reads += pass.reads;
        for (sum, unused) in self.unused.iter_mut().flatten().zip(pass.unused.iter().flatten()) {
            *sum += unused;
        }
        self.drive += pass.drive;
        self.link += pass.link;
        self.moved += pass.moved;
        self.moved_records += pass.moved_records;
        self.staged_link += pass.staged_link;
        self.staged_records += pass.staged_records;
        self.cpu += pass.cpu;
        self.memory += pass.memory;
        self.served += pass.served;
        self.routed.add(&pass.routed);
    }
}

impl Sums {
    /// One pass's.
    fn of(pass: &Pass) -> Self {
        let mut by_depth = [[0.; DEPTHS]; 2];
        by_depth[usize::from(pass.verifies)][pass.depth] = 1.;
        Self { passes: 1., verifying: f64::from(u8::from(pass.verifies)), by_depth, pass: Pass { rows: 0, depth: 0, verifies: false, ..*pass } }
    }

    /// `self + sums`.
    fn add(&mut self, sums: &Sums) {
        self.passes += sums.passes;
        self.verifying += sums.verifying;
        for (sum, other) in self.by_depth.iter_mut().flatten().zip(sums.by_depth.iter().flatten()) {
            *sum += other;
        }
        self.pass.add(&sums.pass);
    }

    /// The sum of a window's two tallies.
    fn over((previous, current): (&Sums, &Sums)) -> Self {
        let mut sum = *previous;
        sum += *current;
        sum
    }

    /// A pass's mean terms ([`Terms`]): its resident compute its time less
    /// what it parked and what its misses' service held it, every path's
    /// and tier's its busy seconds; none of no pass.
    fn terms(&self) -> Option<Terms> {
        let sum = &self.pass;
        assert!(
            sum.seconds + 1e-9 >= sum.parked,
            "parked time ({}) cannot exceed wall step time ({})",
            sum.parked,
            sum.seconds
        );
        let compute = ((sum.seconds - sum.parked).max(0.) - sum.served).max(0.);
        let terms = Terms { compute, drive: sum.drive, link: sum.link, cpu: sum.cpu, memory: sum.memory };
        (self.passes > 0.).then(|| terms.over(self.passes))
    }
}

impl horizon::Tally for Sums {
    fn is_empty(&self) -> bool {
        self.passes == 0.
    }
}

/// The depths a pass runs at: none to the most front rows the decode form
/// holds past an exact row.
pub(crate) const DEPTHS: usize = magnitude_kernels::entries::constants::VERIFY_ROWS as usize;

impl AddAssign for Sums {
    fn add_assign(&mut self, other: Self) {
        self.add(&other);
    }
}

/// The decode passes timed over the bank-wide turnover's window, their
/// sums overall and by `(form, depth)`, and the latest pass — all keyed to
/// the physical [`RegimeEpoch`] they were measured in so stale prices from a
/// prior tier/residency regime are inapplicable by construction.
pub(super) struct Passes {
    time: Time,
    latest: Option<(RegimeEpoch, Pass)>,
    plain_streak: u64,
    verify_streak: u64,
    all: RegimeWindow<Sums>,
    single: RegimeWindow<Sums>,
    sums: [Box<[RegimeWindow<Sums>]>; 2],
}

impl std::fmt::Debug for Passes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Passes").field("latest", &self.latest).finish_non_exhaustive()
    }
}

/// What the regime's pass is decided on (`magnitude_cost_model::Regime`),
/// as the decode passes of the latest turnover measured it: the streamed
/// layer count (`layers`), the latest's depth (`depth`,
/// the depth in effect) and whether it verified (`verifying`, after which
/// the next pass's chain is drafted to its own depth); a pass's mean terms
/// among the passes of each depth, front and verify alike
/// (`terms[k]`, none where the window holds no such pass), of which the
/// regime reads the resident compute; every term besides the GPU's over the
/// window (`paths`, none before a miss is counted): its seconds a miss
/// ([`Pass::missed`]), and on the drive's, the first, the seconds of a
/// pass's reads ahead nothing used that rows of each depth led, at its
/// seconds a read, of each form apart: a front pass's, its front and exact
/// rows' over the front passes that ran that depth, and a verify pass's,
/// its verify rows' lookahead hints' over the verify passes that ran it
/// (none where none did; their routes are the pass's own reads, counted in
/// `needed`); the seconds a miss held a plain pass past its compute, parked or
/// served (`stall`, none where no plain pass missed); the timed passes' misses
/// per expected emitted token at each observed depth (`needed`);
/// a front pass's first row's stand rate (`stand`, none unjudged),
/// a verify pass's rows' stand rates, at
/// index `i − 1` row `i`'s given the rows before it stood (`accepts`, none
/// at a depth unjudged), each read from their one owner
/// (`interest::Stands`); and its routes: each lag's fresh experts, a layer's
/// mean (`fresh`, none where no pass saw a sequence's tokens that far
/// back), and the share of picks the bank held (`held`, none of no pick).
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    pub layers: usize,
    pub depth: usize,
    pub verifying: bool,
    pub terms: [Option<Terms>; DEPTHS],
    pub verify_terms: [Option<Terms>; DEPTHS],
    pub plain_streak: u64,
    pub verify_streak: u64,
    pub paths: Option<Vec<magnitude_cost_model::PathTerm>>,
    pub stall: Option<f64>,
    pub front_stall: [Option<f64>; FRONT_DEPTHS],
    pub verify_stall: [Option<f64>; FRONT_DEPTHS],
    pub needed: [[Option<magnitude_cost_model::Needed>; DEPTHS]; 2],
    pub stand: Option<f64>,
    pub accepts: [Option<f64>; FRONT_DEPTHS],
    pub fresh: [Option<f64>; LAGS],
    pub held: Option<f64>,
}

impl Measured {
    /// Return observations for the requested form and depth only.
    pub fn terms_for(&self, verify: bool, depth: usize) -> Option<Terms> {
        if verify { self.verify_terms[depth] } else { self.terms[depth] }
    }

    /// The routes a front pass reads its experts by
    /// (`magnitude_cost_model::FrontRoutes`): the fresh experts of each lag
    /// up to the first unmeasured one, beyond which routing is taken as
    /// independent, and the held share.
    pub fn routes(&self) -> magnitude_cost_model::FrontRoutes {
        let fresh_vec: Vec<f64> = self.fresh.iter().map_while(|fresh| *fresh).collect();
        let fresh = if fresh_vec.is_empty() {
            FreshLagModel::IndependentUniform
        } else {
            FreshLagModel::ObservedWithIndependentTail(fresh_vec)
        };
        let held = match self.held.and_then(UnitRate::new) {
            Some(rate) => HeldFraction::Observed(rate),
            None => HeldFraction::UnobservedPriorOne,
        };
        magnitude_cost_model::FrontRoutes { fresh, held }
    }
}

impl Passes {
    /// None timed, rolling on `time`'s physical regime and bank-wide turnover epochs.
    pub fn new(time: Time) -> Self {
        let (regime, epoch) = {
            let times = time.lock();
            (times.regime_epoch(), times.bank_epoch())
        };
        Self {
            time,
            latest: None,
            plain_streak: 0,
            verify_streak: 0,
            all: RegimeWindow::new(regime, epoch),
            single: RegimeWindow::new(regime, epoch),
            sums: std::array::from_fn(|_| (0..DEPTHS).map(|_| RegimeWindow::new(regime, epoch)).collect()),
        }
    }

    fn regime_and_epoch(&self) -> (RegimeEpoch, u64) {
        let times = self.time.lock();
        (times.regime_epoch(), times.bank_epoch())
    }

    /// A decode pass was timed: counted into the bank-wide window overall
    /// and for its `(form, depth)` under the current physical regime.
    pub fn timed(&mut self, pass: Pass) {
        assert!(pass.depth < DEPTHS, "a pass of depth {} past the decode form's rows", pass.depth);
        let (regime, epoch) = self.regime_and_epoch();
        if self.latest.is_some_and(|(last, _)| last != regime) || pass.rows as usize != pass.depth + 1 {
            self.plain_streak = 0;
            self.verify_streak = 0;
        }
        let one = Sums::of(&pass);
        *self.all.count(regime, epoch) += one;
        self.latest = Some((regime, pass));
        // Depth is the longest chain. Every additional request contributes
        // another exact row, so a joint pass cannot price a single chain.
        if pass.rows as usize != pass.depth + 1 {
            return;
        }
        *self.single.count(regime, epoch) += one;
        // The turnover window admits each eligible timed pass once.
        // A switch of form is neither evidence of cold work nor a regime change.
        *self.sums[usize::from(pass.verifies)][pass.depth].count(regime, epoch) += one;
        if pass.depth == 0 {
            self.plain_streak = self.plain_streak.saturating_add(1);
            self.verify_streak = 0;
        } else {
            self.verify_streak = self.verify_streak.saturating_add(1);
            self.plain_streak = 0;
        }
    }

    /// One `(form, depth)`'s sums over its window within `regime` (keeping its
    /// last measured epoch while unrun in the same regime, and returning empty
    /// if `regime` has advanced).
    fn depth(&mut self, verify: bool, depth: usize, regime: RegimeEpoch, epoch: u64) -> Sums {
        self.sums[usize::from(verify)][depth].read(regime, epoch).map(Sums::over).unwrap_or_default()
    }

    /// Every pass of the bank-wide window in the current regime, together.
    fn all(&mut self) -> Sums {
        let (regime, epoch) = self.regime_and_epoch();
        self.all.read(regime, epoch).map(Sums::over).unwrap_or_default()
    }

    /// The mean terms a pass over the window ([`Terms`]) and the drive's
    /// seconds a read its exact rows needed: what a write-back into the
    /// host tier is priced on (`directory::WriteBack`). None before a pass
    /// that read is timed in the current regime.
    /// The mean terms a pass over the window ([`Terms`]), the drive's
    /// seconds a read its exact rows needed, and the exposed synchronous
    /// stall per demand miss (`parked / misses`, `0.0` when no misses parked):
    /// what a write-back into the host tier is priced on (`directory::WriteBack`).
    /// None before a pass that read is timed in the current regime.
    pub fn terms(&mut self) -> Option<(Terms, f64, f64)> {
        let all = self.all();
        let terms = all.terms()?;
        let demand_stall = if all.pass.misses > 0. { all.pass.parked / all.pass.misses } else { 0. };
        (all.pass.reads > 0.).then(|| (terms, all.pass.drive / all.pass.reads, demand_stall))
    }

    /// Per-pass cost terms whenever at least one decode pass has been timed
    /// (including 100%-RAM `tier_complete` loads where `all.pass.reads == 0`).
    pub fn pass_terms(&mut self) -> Option<Terms> {
        self.all().terms()
    }

    /// What a Drive-path read ahead is admitted by over the window
    /// ([`PathAdmission`]), given the drive's calibrated read line (`drive_line`)
    /// and static [`HostMemoryDomain`].
    pub fn read_admission(&mut self, drive_line: ReadLine, host_memory: HostMemoryDomain) -> PathAdmission {
        let (regime, epoch) = self.regime_and_epoch();
        let all = self.all.read(regime, epoch).map(Sums::over).unwrap_or_default();
        let plain = self.depth(false, 0, regime, epoch).pass;
        let terms = all.terms().unwrap_or_default();
        let stall = if all.pass.misses > 0. {
            NonNegativeF64::new(all.pass.parked / all.pass.misses)
                .map_or(DemandStall::Unobserved, DemandStall::LiveObserved)
        } else if plain.missed > 0. {
            NonNegativeF64::new(plain.parked / plain.missed)
                .map_or(DemandStall::Unobserved, DemandStall::PlainObserved)
        } else {
            DemandStall::Unobserved
        };
        PathAdmission::drive(terms, drive_line, stall, host_memory)
    }

    /// What a Link-path opportunistic staging move is admitted by over the
    /// window ([`PathAdmission`]), given the copy engine's calibrated transfer
    /// line (`link_line`) and static [`HostMemoryDomain`].
    pub fn link_admission(&mut self, link_line: ReadLine, host_memory: HostMemoryDomain) -> PathAdmission {
        let (regime, epoch) = self.regime_and_epoch();
        let all = self.all.read(regime, epoch).map(Sums::over).unwrap_or_default();
        let plain = self.depth(false, 0, regime, epoch).pass;
        let terms = all.terms().unwrap_or_default();
        let stall = if all.pass.missed > 0. {
            NonNegativeF64::new(all.pass.served / all.pass.missed)
                .map_or(DemandStall::Unobserved, DemandStall::LiveObserved)
        } else if plain.missed > 0. {
            NonNegativeF64::new(plain.served / plain.missed)
                .map_or(DemandStall::Unobserved, DemandStall::PlainObserved)
        } else {
            DemandStall::Unobserved
        };
        PathAdmission::link(terms, link_line, stall, host_memory)
    }

    /// The latest pass's rows, and a pass's mean time over the window: what
    /// a break of the pipeline of queued steps costs at most. None before a
    /// pass is timed in the current regime.
    pub fn latest(&mut self) -> Option<(u32, f64)> {
        let (regime, epoch) = self.regime_and_epoch();
        let latest = self.latest.filter(|(r, _)| *r == regime).map(|(_, pass)| pass)?;
        let all = self.all.read(regime, epoch).map(Sums::over).unwrap_or_default();
        (all.passes > 0.).then(|| (latest.rows, all.pass.seconds / all.passes))
    }

    /// The permanent promotion/write-back moves beside a decode step over the
    /// window: the seconds they held the link and the records they read; none
    /// before a pass is timed. Excludes opportunistic `staged_link` so
    /// `POLICY_LINK_BUSY_NS` is never polluted.
    pub fn moves(&mut self) -> Option<(f64, f64)> {
        let all = self.all();
        (all.passes > 0.).then(|| (all.pass.moved / all.passes, all.pass.moved_records / all.passes))
    }

    /// The shares of the decode's time over the window a promotion's copy
    /// is priced beside (`assessment::Beside`): the CPU site's reading host
    /// memory, and the link's reads in place; none of either before a pass
    /// is timed.
    pub fn beside(&mut self) -> crate::assessment::Beside {
        let Pass { seconds, link, moved, staged_link, cpu, .. } = self.all().pass;
        match seconds > 0. {
            true => crate::assessment::Beside {
                cpu: (cpu / seconds).clamp(0., 1.),
                link: ((link - moved - staged_link) / seconds).clamp(0., 1.),
            },
            false => crate::assessment::Beside::default(),
        }
    }

    /// What the regime is decided on ([`Measured`]), beside the streamed layer
    /// count (`layers`), the timed passes' misses at each depth
    /// (`needed`), and the guesses' stand rates as their one owner (`stands`)
    /// holds them: the first front row's and a verify pass's rows'; none before
    /// a pass is timed.
    pub fn measured(&mut self, layers: usize, stands: &Stands) -> Option<Measured> {
        let (regime, epoch) = self.regime_and_epoch();
        let latest = self.latest.filter(|(r, _)| *r == regime).map(|(_, pass)| pass)?;
        if latest.rows as usize != latest.depth + 1 {
            return None;
        }
        let window = self.single.read(regime, epoch)?;
        let plain_in_previous = window.0.by_depth[0][0] > 0.;
        let all = Sums::over(window);
        let routed = all.pass.routed;
        // Each depth's unused reads ahead per pass of each form that ran that
        // depth: exact-row lookahead hints (`depth == 0`, `Basis::Hint`,
        // always stored under `unused[0][0]`) run on ALL passes (both front
        // and verify), so their waste is divided by `all.passes` and shared by
        // both forms; deeper rows (`depth >= 1`) are divided by the passes of
        // their own form that ran that depth (`AheadUse`). Each of the 4
        // resources (`drive`, `link`, `cpu`, `memory`) attributes wasted reads
        // proportionally via its own per-read cost (`seconds / all.pass.reads`
        // when `all.pass.reads > 0.`).
        let unused_per_pass = |verify: bool| {
            let form = usize::from(verify);
            (0..DEPTHS)
                .map(|depth| {
                    if depth == 0 {
                        (all.passes > 0.).then(|| all.pass.unused[0][0] / all.passes)
                    } else {
                        let passes: f64 = all.by_depth[form][depth..DEPTHS].iter().sum();
                        (passes > 0.).then(|| all.pass.unused[form][depth] / passes)
                    }
                })
                .collect::<Vec<_>>()
        };
        let unused_front = unused_per_pass(false);
        let unused_verify = unused_per_pass(true);
        let paths = (all.pass.missed > 0.).then(|| {
            let terms = Terms { compute: 0., drive: all.pass.drive, link: all.pass.link, cpu: all.pass.cpu, memory: all.pass.memory };
            let scale = |unused: &[Option<f64>], per_read: f64| {
                unused
                    .iter()
                    .map(|count| match count.filter(|n| n.is_finite()).and_then(|n| NonNegativeF64::new((n * per_read).max(0.0))) {
                        Some(v) => LiveObservation::observed(v),
                        None => LiveObservation::unobserved(NonNegativeF64::ZERO),
                    })
                    .collect()
            };
            let path = |seconds: f64| {
                let per_read = if all.pass.reads > 0. { seconds / all.pass.reads } else { 0. };
                magnitude_cost_model::PathTerm {
                    seconds: seconds / all.pass.missed,
                    wasted: magnitude_cost_model::Waste {
                        front: scale(&unused_front, per_read),
                        verify: scale(&unused_verify, per_read),
                    },
                }
            };
            terms.each_path().into_iter().map(path).collect()
        });
        // An idle form retains its last nonempty epoch for historical
        // consumers such as read admission. For the executable baseline,
        // compare only plain passes from the same bank turnover window
        // as the path prices above. Without one the queued and host
        // selectors both run plain, observing it on the real request.
        // A new plain sample must not resurrect an older cold epoch.
        let front: [Sums; DEPTHS] = std::array::from_fn(|d| {
            if d == 0 && !plain_in_previous {
                self.sums[0][0].read(regime, epoch)
                    .map(|(_, current)| *current)
                    .unwrap_or_default()
            } else {
                self.depth(false, d, regime, epoch)
            }
        });
        let verify: [Sums; DEPTHS] = std::array::from_fn(|d| self.depth(true, d, regime, epoch));
        let (stand, accepts) = stands.live_rates((regime, epoch))?;
        // Pass::missed already counts all rows, including rejected guesses.
        // Regime consumes misses per expected emitted token for this form.
        let accepts_obs: Vec<StandObservation> = accepts
            .iter()
            .map(|&a| match a.and_then(UnitRate::new) {
                Some(rate) => StandObservation::Observed(rate),
                None => StandObservation::UnobservedCarryPrior,
            })
            .collect();
        let demand = |sums: &Sums, depth| {
            let emitted = magnitude_cost_model::Regime::emitted_for(depth, &accepts_obs)?;
            (sums.passes > 0.).then(|| magnitude_cost_model::Needed::Executed(
                sums.pass.missed / sums.passes / emitted
            ))
        };
        let needed = [
            std::array::from_fn(|d| demand(&front[d], 0)),
            std::array::from_fn(|d| demand(&verify[d], d)),
        ];
        let stall = |sum: &Sums| (sum.pass.missed > 0.).then(|| sum.pass.parked / sum.pass.missed);
        Some(Measured {
            layers,
            depth: latest.depth,
            verifying: latest.verifies,
            terms: std::array::from_fn(|d| front[d].terms()),
            verify_terms: std::array::from_fn(|d| verify[d].terms()),
            plain_streak: self.plain_streak,
            verify_streak: self.verify_streak,
            paths,
            stall: stall(&front[0]),
            front_stall: std::array::from_fn(|d| stall(&front[d + 1])),
            verify_stall: std::array::from_fn(|d| stall(&verify[d + 1])),
            needed,
            stand,
            accepts,
            fresh: std::array::from_fn(|lag| (routed.layers[lag] > 0.).then(|| routed.fresh[lag] / routed.layers[lag])),
            held: (routed.picks > 0.).then(|| (routed.held / routed.picks).clamp(0., 1.)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::horizon::{Advance, Tier, Tokens};

    /// A bank-wide time with `records` tier-0 records (each `records` moves
    /// closes one bank-wide epoch).
    fn time_of(records: u64) -> Time {
        Time::new(&[vec![records]], 16)
    }

    /// Close one bank-wide epoch on `time` (for a single-group bank of `records`).
    fn turn_epoch(time: &Time, step: u64, records: u64) {
        let mut times = time.lock();
        times.register(step, Advance::Known(Tokens::new(1.0)));
        for _ in 0..records {
            times.moved(0, Tier::COMPUTE);
        }
    }

    /// No pass timed, rolling on a bank of 2 tier-0 records.
    fn passes() -> (Passes, Time) {
        let time = time_of(2);
        (Passes::new(time.clone()), time)
    }

    /// Stand rates no verdict has judged.
    fn unjudged(time: Time) -> Stands {
        Stands::new(time)
    }

    /// A plain pass's time.
    fn plain(seconds: f64, parked: f64, misses: f64) -> Pass {
        Pass { rows: 1, depth: 0, seconds, parked, misses, drive: misses * 1e-3, ..Pass::default() }
    }

    /// A read ahead breaks even where its pipelined marginal bandwidth cost
    /// `w_net = (t_bw - min(t_bw, idle)).max(0)` on a binding drive pays
    /// against the demand stall `s_demand` it avoids: `p* = (w_net / s_demand).min(1)`.
    /// When prefetch achieves 100% hit rate (`misses == 0`), `demand_stall` is
    /// `None` and `ReadAdmission` falls back to `plain_stall` (`plain.parked / plain.missed`)
    /// so `break_even` never collapses to `1.0`.
    #[test]
    fn the_break_even_prices_waste_on_the_binding_term() {
        let bytes = 3_090_000_u64;
        // M4 Pro drive line: lambda = 0.14 ms, t_bw = 0.67 ms for 3.09 MB.
        let m4_line = ReadLine::new(0.14e-3, 0.67e-3 / bytes as f64).unwrap();
        let admission = |seconds: f64, parked: f64, misses: f64, drive: f64, line: ReadLine| {
            let (mut passes, _) = passes();
            passes.timed(Pass { rows: 1, depth: 0, seconds, parked, misses, missed: misses, drive, ..Pass::default() });
            passes.read_admission(line, HostMemoryDomain::Unified)
        };

        let bytes = magnitude_cost_model::Bytes(bytes);
        let s = magnitude_cost_model::Seconds::non_negative;

        // 1. M4 Pro (bandwidth-saturated): t_bw = 0.67 ms, s_demand = 0.81 ms -> p* = 0.67 / 0.81 ≈ 0.83.
        let m4 = admission(0.20, 0.081, 100., 0.160, m4_line);
        assert!((m4.break_even(bytes, s(0.)).unwrap() - 0.67 / 0.81).abs() < 1e-9, "{:?}", m4.break_even(bytes, s(0.)));
        // Partial idle overlap: idle = 0.27 ms -> w_net = 0.40 ms -> p* = 0.40 / 0.81.
        assert!((m4.break_even(bytes, s(0.27e-3)).unwrap() - 0.40 / 0.81).abs() < 1e-9);
        // Full idle overlap covers t_bw -> free (Some(0.0)).
        assert_eq!(m4.break_even(bytes, s(0.67e-3)), Some(0.));
        assert_eq!(m4.break_even(bytes, s(1.0e-3)), Some(0.));
        assert!((m4.terms.compute - 0.119).abs() < 1e-9, "{}", m4.terms.compute);

        // 2. GB10 (latency-bound): t_bw = 0.08 ms, lambda = 0.32 ms, s_demand = 0.40 ms -> p* = 0.20.
        let gb10_line = ReadLine::new(0.32e-3, 0.08e-3 / bytes.0 as f64).unwrap();
        let gb10 = admission(0.07, 0.040, 100., 0.100, gb10_line);
        assert!((gb10.break_even(bytes, s(0.)).unwrap() - 0.20).abs() < 1e-9, "{:?}", gb10.break_even(bytes, s(0.)));

        // 3. Non-binding drive with exhausted and unspent queue slack.
        let resident_bound = admission(0.05, 0.018, 21., 0.021, m4_line);
        assert!(resident_bound.break_even(bytes, s(0.)).is_some_and(|p| p > 0.));
        assert_eq!(resident_bound.break_even(bytes, s(resident_bound.slack_seconds())), Some(0.));

        // 4. An isolated transfer cannot price overlapped demand.
        assert_eq!(passes().0.read_admission(m4_line, HostMemoryDomain::Unified).break_even(bytes, s(0.)), None);

        // 5. 100% prefetch hit rate in later epochs: plain pass had stall = 0.81 ms,
        //    then two epochs of front passes have misses == 0 (no live misses)
        //    while drive still binds. `PlainObserved` keeps p* = 0.67 / 0.81 (never 1.0!).
        let (mut p, time) = passes();
        p.timed(Pass { rows: 1, depth: 0, seconds: 0.20, parked: 0.081, misses: 100., missed: 100., drive: 0.160, ..Pass::default() });
        turn_epoch(&time, 1, 2);
        p.timed(Pass { rows: 2, depth: 1, seconds: 0.16, parked: 0.0, misses: 0., missed: 100., drive: 0.160, ..Pass::default() });
        turn_epoch(&time, 2, 2);
        p.timed(Pass { rows: 2, depth: 1, seconds: 0.16, parked: 0.0, misses: 0., missed: 100., drive: 0.160, ..Pass::default() });
        let full_hit = p.read_admission(m4_line, HostMemoryDomain::Unified);
        assert!(matches!(full_hit.stall, DemandStall::PlainObserved(v) if (v.get() - 0.81e-3).abs() < 1e-12));
        assert!((full_hit.break_even(bytes, s(0.)).unwrap() - 0.67 / 0.81).abs() < 1e-9, "100% prefetch hit must not collapse to 1.0");

        // 6. layer_stall prices queued demand reads as reads * observed stall,
        //    or applies explicit `UnobservedStallPolicy` when unobserved.
        let (mut p, _) = passes();
        p.timed(plain(0.1, 0.05, 50.));
        let cost = p.read_admission(m4_line, HostMemoryDomain::Unified);
        let policy = magnitude_cost_model::UnobservedStallPolicy::WireTime(bytes);
        assert!((cost.layer_stall(3.0, policy).as_f64() - 3.0 * 1e-3).abs() < 1e-12);
        assert_eq!(cost.layer_stall(0.0, policy).as_f64(), 0.0);
        let unobs = PathAdmission::drive(Terms::default(), m4_line, DemandStall::Unobserved, HostMemoryDomain::Unified);
        assert!((unobs.layer_stall(4.0, policy).as_f64() - 4.0 * m4_line.seconds(bytes.0)).abs() < 1e-12);
    }

    /// The regime's figures are the window's: each kind's terms apart; each
    /// term's seconds a miss over every pass; the reads ahead nothing used
    /// each depth's rows led, over the passes that ran the depth, at a
    /// read's seconds; the stall of the plain passes' misses; the latest
    /// pass says which runs; the stand rates their owner's, unjudged none.
    /// Rolling two epochs with new passes drops old global sums, while an
    fn depths(values: &[f64]) -> [f64; DEPTHS] {
        let mut out = [0.; DEPTHS];
        out[..values.len()].copy_from_slice(values);
        out
    }

    /// unrun depth keeps its last measured compute.
    #[test]
    fn the_regime_is_measured_over_the_window_by_kind() {
        let (mut passes, time) = passes();
        let stands = unjudged(time.clone());
        assert_eq!(passes.measured(48, &stands), None);
        passes.timed(Pass { missed: 100., reads: 100., unused: [depths(&[2.]), [0.; DEPTHS]], ..plain(0.13, 0.1, 100.) });
        let deep = Pass { rows: 3, depth: 2, seconds: 0.1, parked: 0.06, misses: 60., missed: 80., reads: 80., drive: 0.08, ..Pass::default() };
        passes.timed(Pass { unused: [depths(&[2., 6., 4.]), [0.; DEPTHS]], ..deep });
        let measured = passes.measured(48, &stands).expect("passes timed");
        let compute = |depth: usize| measured.terms[depth].map(|terms| terms.compute);
        assert_eq!((measured.layers, measured.depth, measured.needed[0][0], measured.stand, measured.accepts), (48, 2, Some(magnitude_cost_model::Needed::Executed(100.)), None, [None; FRONT_DEPTHS]));
        assert!((compute(0).unwrap() - 0.03).abs() < 1e-12 && (compute(2).unwrap() - 0.04).abs() < 1e-12, "{measured:?}");
        assert_eq!(measured.terms[1], None, "no pass of depth 1: {measured:?}");
        let paths = measured.paths.as_ref().expect("a miss counted");
        assert_eq!(paths.len(), 4, "the drive, the link, the CPU, host memory");
        assert!((paths[0].seconds - 0.18 / 180.).abs() < 1e-15 && paths[1..].iter().all(|path| path.seconds == 0.), "{paths:?}");
        let wasted = paths[0].wasted.front.iter().map(|wasted| wasted.as_observed().map(|seconds| (seconds.get() * 1e6).round())).collect::<Vec<_>>();
        assert_eq!(wasted[..4], [Some(2000.), Some(6000.), Some(4000.), None], "depth 0 over both passes, 1 and 2 over the deep one, 3 none");
        assert!(paths[1].wasted.front.iter().all(|w| w.as_observed().map(|v| v.get()).unwrap_or(0.) == 0.), "link has zero busy seconds so zero waste");
        assert!((measured.stall.unwrap() - 0.1 / 100.).abs() < 1e-15, "the plain pass's parking a miss: {measured:?}");
        // Two bank-wide epochs of plain passes replace `all` and `by_depth[0]`,
        // while unrun depth 2 keeps its last measured compute.
        turn_epoch(&time, 1, 2);
        passes.timed(plain(0.05, 0.01, 1.));
        turn_epoch(&time, 2, 2);
        passes.timed(plain(0.05, 0.01, 1.));
        let measured = passes.measured(48, &stands).expect("passes timed");
        assert_eq!(measured.depth, 0);
        assert!((measured.terms[2].unwrap().compute - 0.04).abs() < 1e-12, "unrun depth keeps its last measured compute");
        assert!(measured.paths.is_none() && measured.stall.is_none(), "no miss of the memory the GPU computes from counted: {measured:?}");
        assert_eq!(passes.latest().map(|(rows, _)| rows), Some(1));
        assert!((measured.terms[0].unwrap().compute - 0.04).abs() < 1e-9, "{measured:?}");
    }

    #[test]
    fn joint_rows_do_not_price_a_single_chain() {
        let (mut passes, time) = passes();
        let stands = unjudged(time);
        let joint = Pass { rows: 3, depth: 1, seconds: 0.12, missed: 1., drive: 0.09, ..Pass::default() };
        passes.timed(joint);
        assert_eq!(passes.latest(), Some((3, 0.12)));
        assert!(passes.measured(1, &stands).is_none());
        passes.timed(Pass { rows: 2, seconds: 0.04, drive: 0.01, ..joint });
        let measured = passes.measured(1, &stands).unwrap();
        assert_eq!(measured.terms[1].unwrap().compute, 0.04);
        assert_eq!(measured.paths.unwrap()[0].seconds, 0.01);
    }

    /// Front and verify passes keep separate compute sums by `(form, depth)`
    /// rather than conflating them; when verify has no samples yet at a depth,
    /// `terms_for(true, depth)` leaves that evidence missing.
    /// The reads ahead nothing used are tracked per form apart, and the latest
    /// pass says whether it verified.
    #[test]
    fn front_and_verify_compute_are_keyed_by_form_and_depth() {
        let (mut passes, time) = passes();
        let front = Pass { rows: 2, depth: 1, seconds: 0.05, parked: 0.01, misses: 10., missed: 10., reads: 10., drive: 0.01, unused: [depths(&[0., 4.]), [0.; DEPTHS]], ..Pass::default() };
        passes.timed(front);
        // Depth 2 only has a front pass.
        passes.timed(Pass { rows: 3, depth: 2, seconds: 0.06, parked: 0.01, ..front });
        // Depth 1 has both front (compute = 0.04) and verify (compute = 0.06).
        passes.timed(Pass { verifies: true, seconds: 0.07, unused: [[0.; DEPTHS], depths(&[0., 2.])], ..front });
        let measured = passes.measured(48, &unjudged(time)).expect("passes timed");
        assert!(measured.verifying, "{measured:?}");
        assert!((measured.terms[1].unwrap().compute - 0.04).abs() < 1e-12, "front depth 1 compute alone: {measured:?}");
        assert!((measured.verify_terms[1].unwrap().compute - 0.06).abs() < 1e-12, "verify depth 1 compute alone: {measured:?}");
        assert_eq!(measured.verify_terms[2], None, "no verify pass at depth 2");
        assert_eq!(measured.terms_for(true, 2), None);
        assert!((measured.verify_stall[0].expect("verify depth 1 parked 0.01 over 10 missed") - 1e-3).abs() < 1e-12, "{measured:?}");
        assert_eq!(measured.verify_stall[1], None, "no verify pass at depth 2 -> verify_stall[1] is None");
        let wasted = &measured.paths.as_ref().expect("a miss counted")[0].wasted;
        let (front_w, verify_w) = (
            wasted.front[1].as_observed().expect("a front pass ran depth 1").get(),
            wasted.verify[1].as_observed().expect("a verify pass ran depth 1").get(),
        );
        assert!((front_w - 4. * 1e-3).abs() < 1e-15, "the front pass's four unused reads over its two passes (depth 1 and 2): {front_w}");
        assert!((verify_w - 2. * 1e-3).abs() < 1e-15, "the verify pass's two unused reads, over it alone: {verify_w}");
    }

    /// Wasted reads are attributed proportionally across all 4 resources
    /// (`drive`, `link`, `cpu`, `memory`) via each resource's per-read cost
    /// (`seconds / all.pass.reads`) when `reads > 0`.
    #[test]
    fn wasted_reads_are_attributed_proportionally_across_all_four_resources() {
        let (mut passes, time) = passes();
        passes.timed(Pass {
            rows: 2,
            depth: 1,
            seconds: 0.10,
            parked: 0.02,
            misses: 10.,
            missed: 20.,
            reads: 10.,
            drive: 0.020,  // 2.0 ms / read
            link: 0.015,   // 1.5 ms / read
            cpu: 0.005,    // 0.5 ms / read
            memory: 0.010, // 1.0 ms / read
            unused: [depths(&[2., 4.]), [0.; DEPTHS]],
            ..Pass::default()
        });
        let measured = passes
            .measured(48, &unjudged(time))
            .expect("passes timed");
        let paths = measured.paths.as_ref().expect("misses counted");
        assert_eq!(paths.len(), 4);
        let expected_per_read = [2.0e-3, 1.5e-3, 0.5e-3, 1.0e-3];
        for (idx, per_read) in expected_per_read.into_iter().enumerate() {
            let w0 = paths[idx].wasted.front[0].as_observed().expect("depth 0 waste").get();
            let w1 = paths[idx].wasted.front[1].as_observed().expect("depth 1 waste").get();
            assert!((w0 - 2. * per_read).abs() < 1e-15, "resource {idx} depth 0: {w0}");
            assert!((w1 - 4. * per_read).abs() < 1e-15, "resource {idx} depth 1: {w1}");
            assert!(!paths[idx].wasted.front[2].is_observed(), "unmeasured depth 2 stays unobserved");
        }
    }

    /// Exact-row lookahead hints (`depth == 0`, `unused[0][0]`) run on both
    /// front and verify passes, so their waste is divided by all passes (not
    /// front passes alone) and shared by `wasted.front[0]` and `wasted.verify[0]`.
    #[test]
    fn exact_row_hint_waste_divides_by_all_passes_not_front_passes_alone() {
        let (mut passes, time) = passes();
        let base = Pass { rows: 2, depth: 1, seconds: 0.05, parked: 0.01, misses: 10., missed: 10., reads: 10., drive: 0.01, ..Pass::default() };
        // 1 front pass + 9 verify passes, each with 2 unused exact-row hints in `unused[0][0]`.
        passes.timed(Pass { verifies: false, unused: [depths(&[2.]), [0.; DEPTHS]], ..base });
        for _ in 0..9 {
            passes.timed(Pass { verifies: true, unused: [depths(&[2.]), [0.; DEPTHS]], ..base });
        }
        let measured = passes.measured(48, &unjudged(time)).expect("passes timed");
        let wasted = &measured.paths.as_ref().expect("a miss counted")[0].wasted;
        let front_0 = wasted.front[0].as_observed().expect("depth 0 waste").get();
        let verify_0 = wasted.verify[0].as_observed().expect("depth 0 waste").get();
        // 20 unused reads / 10 total passes * 1 ms = 2 ms (NOT 20 / 1 front pass = 20 ms!).
        assert!((front_0 - 2. * 1e-3).abs() < 1e-15, "front[0] must divide by all passes, got {front_0}");
        assert!((verify_0 - 2. * 1e-3).abs() < 1e-15, "verify[0] must share exact-row hint waste, got {verify_0}");
    }

    /// The three regimes the terms tell apart, each a pass's busy seconds:
    /// on unified memory the drive (120 ms of reads under 30 ms of pass)
    /// or the GPU (a 33 ms pass over 2 ms of reads) binds. On a discrete
    /// host whose RAM holds the model nothing reads the drive: a 64 ms pass
    /// whose misses' service held it 30 ms (its reads in place 26 ms and
    /// its moves 18 ms on the link, the CPU 12 ms) computes 34 ms, and the
    /// link binds at 44 ms. With RAM short of the model the drive's 90 ms
    /// binds again. The resident compute excludes both what the pass parked
    /// and what its service held it, so a discrete host's C is its GPU's
    /// alone; and the copy's shares are the CPU's and the reads in place's.
    #[test]
    fn the_terms_bind_by_topology() {
        let binding = |pass: Pass| {
            let (mut passes, _) = passes();
            passes.timed(pass);
            let all = passes.all().terms().expect("a timed pass");
            (all.compute, all.paths(), passes.beside(), passes.moves())
        };
        let unified = Pass { rows: 1, seconds: 0.150, parked: 0.120, misses: 60., drive: 0.120, ..Pass::default() };
        let (compute, paths, _, _) = binding(unified);
        assert!((compute - 0.030).abs() < 1e-12 && (paths - 0.120).abs() < 1e-12, "the drive binds");
        let (compute, paths, ..) = binding(Pass { seconds: 0.035, parked: 0.002, drive: 0.002, ..unified });
        assert!(compute > paths, "the GPU binds: {compute} against {paths}");
        let fits = Pass { rows: 1, seconds: 0.064, served: 0.030, link: 0.044, moved: 0.018, moved_records: 9., cpu: 0.012, memory: 0.010, ..Pass::default() };
        let (compute, paths, beside, moves) = binding(fits);
        assert!((compute - 0.034).abs() < 1e-12 && (paths - 0.044).abs() < 1e-12, "the link binds: {compute} {paths}");
        assert!((beside.cpu - 0.012 / 0.064).abs() < 1e-12 && (beside.link - 0.026 / 0.064).abs() < 1e-12, "{beside:?}");
        assert_eq!(moves, Some((0.018, 9.)));
        let (_, paths, ..) = binding(Pass { seconds: 0.150, parked: 0.086, drive: 0.090, misses: 45., ..fits });
        assert!((paths - 0.090).abs() < 1e-12, "the drive binds again: {paths}");
    }

    /// On a discrete host whose RAM holds every expert (`parked == 0`,
    /// `served > 0`), `stall` excludes `served` (host-tier link/CPU service
    /// is already accounted in `paths` and is not hidden by front-row file
    /// read-ahead), so `Regime` does not double-count `served` or falsely
    /// select front rows.
    #[test]
    fn discrete_host_ram_complete_does_not_double_count_served_in_stall() {
        let (mut passes, time) = passes();
        let stands = unjudged(time);
        let fits = Pass {
            rows: 1,
            depth: 0,
            seconds: 0.064,
            parked: 0.,
            misses: 0.,
            missed: 40.,
            served: 0.030,
            link: 0.044,
            moved: 0.018,
            moved_records: 9.,
            cpu: 0.012,
            memory: 0.010,
            ..Pass::default()
        };
        passes.timed(fits);
        let measured = passes
            .measured(48, &stands)
            .expect("passes timed");
        assert_eq!(measured.stall, Some(0.), "no file-miss park stall when Host RAM holds every expert");
        let resident: Vec<f64> = (0..DEPTHS).map(|k| 0.034 + 0.002 * k as f64).collect();
        let to_stall = |s: Option<f64>| match s.and_then(NonNegativeF64::new) {
            Some(v) => StallObservation::Observed(v),
            None => StallObservation::Unobserved,
        };
        let regime = magnitude_cost_model::Regime {
            verify_resident: resident.clone(),
            resident,
            needed: magnitude_cost_model::NeededByForm::both(vec![magnitude_cost_model::Needed::Executed(40.); DEPTHS]),
            stand: LiveObservation::observed(UnitRate::new(0.9).unwrap()),
            accepts: vec![StandObservation::UnobservedCarryPrior; FRONT_DEPTHS],
            stall: to_stall(measured.stall),
            front_stall: measured.front_stall.iter().copied().map(to_stall).collect(),
            verify_stall: measured.verify_stall.iter().copied().map(to_stall).collect(),
            overhead: LiveObservation::unobserved(magnitude_cost_model::VerifyOverhead::ZERO),
            paths: measured.paths.expect("VRAM misses accounted in paths"),
            routes: magnitude_cost_model::VerifyRoutes::default(),
        };
        assert_eq!(regime.depth(), 0, "100% Host RAM with flat U(k) must stay plain (depth 0), not falsely front-row");
    }

    /// The routes are the window's: each lag's fresh experts over the
    /// layers that saw it, the held share over every pick; a lag no pass
    /// saw ends the measured routes, beyond which they are independent.
    #[test]
    fn the_routes_are_measured_over_the_window() {
        let (mut passes, time) = passes();
        let stands = unjudged(time.clone());
        let routed = |fresh: f64, picks: f64, held: f64| {
            let mut routed = Routed { picks, held, ..Routed::default() };
            routed.fresh[..2].fill(fresh * 48.);
            routed.layers[..2].fill(48.);
            routed
        };
        passes.timed(Pass { routed: routed(8., 480., 120.), ..plain(0.1, 0.05, 50.) });
        passes.timed(Pass { routed: routed(6., 480., 200.), ..plain(0.1, 0.05, 50.) });
        let measured = passes.measured(48, &stands).expect("passes timed");
        assert_eq!(measured.fresh[..3], [Some(7.), Some(7.), None]);
        assert!((measured.held.unwrap() - 320. / 960.).abs() < 1e-12, "{measured:?}");
        assert_eq!(
            measured.routes(),
            magnitude_cost_model::FrontRoutes::observed(vec![7., 7.], measured.held.unwrap()).unwrap(),
        );
        turn_epoch(&time, 1, 2);
        passes.timed(plain(0.05, 0.01, 1.));
        turn_epoch(&time, 2, 2);
        passes.timed(plain(0.05, 0.01, 1.));
        let measured = passes.measured(48, &stands).expect("passes timed");
        assert_eq!((measured.fresh, measured.held), ([None; LAGS], None), "the routed passes left the window");
    }

    #[test]
    fn verified_misses_use_only_timed_chain_and_accepted_prefix() {
        use magnitude_cost_model::Needed;
        let (mut passes, time) = passes();
        let stands = unjudged(time);
        passes.timed(Pass { rows: 2, depth: 1, verifies: true, seconds: 0.03, missed: 15., ..Pass::default() });
        assert_eq!(passes.measured(1, &stands).unwrap().needed[1][1], None);
        stands.count(1, Form::Verify, true);
        stands.count(1, Form::Verify, false);
        let measured = passes.measured(1, &stands).unwrap();
        assert_eq!(measured.needed[1][1], Some(Needed::Executed(10.)));
        assert_eq!(measured.needed[1][2], None);
        assert_eq!(measured.needed[0][1], None);
    }

    #[test]
    fn front_verdict_does_not_change_verify_rate() {
        let (mut passes, time) = passes();
        let stands = unjudged(time.clone());
        passes.timed(plain(0.05, 0.01, 10.));

        let before = passes.regime_and_epoch();
        // Warmup: Verify runs 7 steps at 5/7 = 0.714 on step 1.
        time.lock().register(1, Advance::Known(Tokens::new(1.0)));
        for stood in [true, true, true, true, true, false, false] {
            stands.count(1, Form::Verify, stood);
        }
        let during_verify = passes.measured(48, &stands).expect("passes timed");
        assert!((during_verify.accepts[0].unwrap() - 5.0 / 7.0).abs() < 1e-12);
        assert_eq!(during_verify.stand, None, "unjudged front stays None");

        turn_epoch(&time, 2, 2);
        stands.count(1, Form::Front, true);
        assert!(stands.live_rates(before).is_none(), "turnover invalidates an earlier snapshot");
        let during_front = passes.measured(48, &stands).expect("passes timed");
        assert_eq!(during_front.stand, Some(1.0));
        assert_eq!(during_front.accepts[0], during_verify.accepts[0]);

        // Once Verify runs again, Verify is freshest and uses its own rate.
        turn_epoch(&time, 3, 2);
        stands.count(1, Form::Verify, true);
        let reentered = passes.measured(48, &stands).expect("passes timed");
        assert!((reentered.accepts[0].unwrap() - 6.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn silent_verify_rows_do_not_adopt_shallower_rates() {
        use crate::experts::interest::STAND_STALE_BASE;
        let (mut passes, time) = passes();
        let stands = unjudged(time.clone());
        passes.timed(Pass { rows: 3, depth: 2, verifies: true, seconds: 0.03, missed: 15., ..Pass::default() });
        time.lock().register(1, Advance::Known(Tokens::new(1.0)));
        stands.count(1, Form::Verify, true);
        stands.count(2, Form::Verify, false);
        assert!(passes.measured(1, &stands).unwrap().needed[1][2].is_some());
        for step in 0..STAND_STALE_BASE as u64 {
            time.lock().register(2 + step, Advance::Known(Tokens::new(1.0)));
            stands.count(1, Form::Verify, true);
        }
        let measured = passes.measured(1, &stands).unwrap();
        assert_eq!(measured.accepts[..2], [Some(1.), None]);
        assert_eq!(measured.needed[1][2], None);
    }

    /// Opportunistic link staging (`staged_link`, `staged_records`) is tracked
    /// separately from permanent promotions (`moved`, `moved_records`) so
    /// `Passes::moves()` (`POLICY_LINK_BUSY_NS`) and `Passes::beside()`
    /// (in-place link read share for promotion earning) are never polluted.
    #[test]
    fn staged_link_is_separated_from_moved_promotions_and_beside() {
        let (mut passes, _) = passes();
        // Total link = 0.050: 0.010 in-place reads + 0.015 permanent promotions + 0.025 opportunistic staging.
        passes.timed(Pass {
            rows: 1,
            seconds: 0.100,
            served: 0.030,
            missed: 10.0,
            link: 0.050,
            moved: 0.015,
            moved_records: 3.0,
            staged_link: 0.025,
            staged_records: 5.0,
            cpu: 0.020,
            memory: 0.010,
            ..Pass::default()
        });
        assert_eq!(passes.moves(), Some((0.015, 3.0)), "moves() reports permanent promotions only");
        let beside = passes.beside();
        assert!((beside.link - 0.010 / 0.100).abs() < 1e-12, "beside.link excludes both moved and staged_link: {beside:?}");
        assert!((beside.cpu - 0.020 / 0.100).abs() < 1e-12);
        let pcie = ReadLine::new(5e-6, 1.0 / 50e9).unwrap();
        let link_adm = passes.link_admission(pcie, HostMemoryDomain::Unified);
        assert_eq!(link_adm.path, magnitude_cost_model::PathKind::Link);
        assert!((link_adm.terms.link - 0.050).abs() < 1e-12, "Terms::link still reflects total link load");
    }

    /// Reproduces `ae7bcf` (`rtx5090`, Qwen3.8 MTP): passes and stand rates
    /// measured before `tier_complete` becomes true (with heavy NVMe `drive`
    /// and `parked` stall) become inapplicable by construction the instant
    /// `tier_complete` flips to true, so the very next pass in the new regime
    /// sees zero NVMe drive/stall and immediately widens to optimal verify depth.
    #[test]
    fn tier_complete_regime_transition_drops_nvme_drive_and_widens_verify_immediately() {
        let (mut passes, time) = passes();
        let stands = Stands::new(time.clone());

        // Regime 0 (`tier_complete == false`): warmup passes suffer heavy NVMe
        // drive time and parked stall, and warmup stand rates at rows 2..=7 fall.
        time.lock().register(1, Advance::Known(Tokens::new(1.0)));
        passes.timed(Pass {
            rows: 1,
            depth: 0,
            verifies: false,
            seconds: 0.250,
            parked: 0.200,
            misses: 100.0,
            missed: 100.0,
            reads: 100.0,
            drive: 0.200,
            ..Pass::default()
        });
        stands.count(1, Form::Verify, true);
        for row in 2..=7 {
            stands.count(row, Form::Verify, false);
        }

        let before = passes.measured(48, &stands).expect("measured in regime 0");
        assert!(before.stall.is_some(), "NVMe plain stall present in regime 0");
        assert!(before.paths.as_ref().unwrap()[0].seconds > 0.0, "NVMe drive term present in regime 0");
        assert_eq!(before.accepts[1], Some(0.0), "warmup rejection present in regime 0");

        // Host tier finishes warming (`tier_complete: false -> true`):
        // RegimeEpoch advances; ALL regime-0 passes and stand rates become
        // inapplicable by construction with zero imperative resets.
        assert!(time.lock().update_residency(|s| s.tier_complete = true));
        assert!(passes.measured(48, &stands).is_none(), "old-regime passes must not leak after tier_complete");
        assert!(passes.latest().is_none(), "old-regime latest pass must not leak");
        for row in 1..=7 {
            assert_eq!(stands.live_rate(row, Form::Verify), None, "old-regime stand row {row} must return None");
        }

        // One pass completes in the new `tier_complete` regime (zero NVMe drive,
        // fast PCIe link service): `measured()` sees zero drive/stall and fresh
        // optimistic stands, so `Regime::pass()` immediately widens to Verify(7).
        time.lock().register(2, Advance::Known(Tokens::new(1.0)));
        passes.timed(Pass {
            rows: 1,
            depth: 0,
            verifies: false,
            seconds: 0.035,
            parked: 0.0,
            misses: 0.0,
            missed: 80.0,
            reads: 0.0,
            drive: 0.0,
            link: 0.004,
            served: 0.004,
            ..Pass::default()
        });
        let after = passes.measured(48, &stands).expect("measured in regime 1");
        assert_eq!(after.stall, Some(0.0), "no NVMe parked stall in tier_complete regime");
        assert_eq!(after.paths.as_ref().unwrap()[0].seconds, 0.0, "drive term is 0 after tier_complete");
        assert!(after.accepts.iter().all(Option::is_none), "fresh stands in new regime");

        let resident: Vec<f64> = (0..DEPTHS).map(|k| 0.031 + 0.002 * k as f64).collect();
        let to_stall = |s: Option<f64>| match s.and_then(NonNegativeF64::new) {
            Some(v) => StallObservation::Observed(v),
            None => StallObservation::Unobserved,
        };
        let to_stand = |s: Option<f64>| match s.and_then(UnitRate::new) {
            Some(r) => StandObservation::Observed(r),
            None => StandObservation::UnobservedCarryPrior,
        };
        let regime = magnitude_cost_model::Regime {
            verify_resident: resident.clone(),
            resident,
            needed: magnitude_cost_model::NeededByForm::both(vec![magnitude_cost_model::Needed::Shadow(80.0); DEPTHS]),
            stand: match after.stand.and_then(UnitRate::new) {
                Some(r) => LiveObservation::observed(r),
                None => LiveObservation::unobserved(UnitRate::ONE),
            },
            accepts: after.accepts.iter().copied().map(to_stand).collect(),
            stall: to_stall(after.stall),
            front_stall: after.front_stall.iter().copied().map(to_stall).collect(),
            verify_stall: after.verify_stall.iter().copied().map(to_stall).collect(),
            overhead: LiveObservation::observed(magnitude_cost_model::VerifyOverhead::fixed(0.003)),
            paths: after.paths.unwrap(),
            routes: magnitude_cost_model::VerifyRoutes { layers: 48, fresh: vec![3.5; DEPTHS - 1] },
        };
        assert_eq!(
            regime.pass(),
            magnitude_cost_model::Form::Verify(DEPTHS - 1),
            "after tier_complete, high-acceptance decode must immediately widen to optimal verify depth"
        );
    }

    /// Reproduces `20cf97` (`rtx5090`, Qwen3.8 MTP at 88.1% acceptance after
    /// `tier_complete`): when `Verify(5)` runs in the new regime and per-token
    /// decaying `fresh` routes are measured (rather than flat 6-row union lags),
    /// `shadow_verify_misses` scales sub-linearly (+14% from depth 5 to 7) while
    /// `emitted` grows +18%, so `Regime::pass()` widens from `Verify(5)` to
    /// `Verify(7)` instead of locking at `Verify(5)`.
    #[test]
    fn verify_5_after_tier_complete_widens_to_verify_7_with_sublinear_fresh_routes() {
        let (mut passes, time) = passes();
        let stands = Stands::new(time.clone());

        // Regime 1 (`tier_complete == true`): 4 bursts of Verify(5) at ~88%
        // conditional acceptance, with true per-token decaying `fresh` routes.
        assert!(time.lock().update_residency(|s| s.tier_complete = true));
        time.lock().register(1, Advance::Known(Tokens::new(5.0)));
        let mut routed = Routed::default();
        let per_token_fresh = [3.10, 1.73, 1.33, 1.10, 0.95, 0.85, 0.78];
        for (lag, &f) in per_token_fresh.iter().enumerate() {
            routed.fresh[lag] = f * 48.0;
            routed.layers[lag] = 48.0;
        }
        routed.picks = 480.0;
        routed.held = 320.0;
        passes.timed(Pass {
            rows: 6,
            depth: 5,
            verifies: true,
            seconds: 0.077,
            parked: 0.0,
            misses: 0.0,
            missed: 240.0,
            reads: 0.0,
            drive: 0.0,
            link: 0.048,
            cpu: 0.062,
            memory: 0.040,
            served: 0.012,
            routed,
            ..Pass::default()
        });
        // Judge rows 1..=5 at ~92% conditional acceptance (~88% overall across 5 rows);
        // rows 6..=7 are unjudged (`None`) and carry forward row 5's stand rate.
        for row in 1..=5 {
            for i in 0..12 {
                stands.count(row, Form::Verify, i != 0); // 11/12 = 91.7%
            }
        }

        let u_single = 240.0 / (1.0 + per_token_fresh[..5].iter().map(|&f| f / per_token_fresh[0]).sum::<f64>());
        let measured = passes.measured(48, &stands).expect("measured in tier_complete regime");

        // Resident compute for M=8 row class (depths 5, 6, 7 share the 8-row launch class).
        let resident = vec![0.032, 0.040, 0.048, 0.056, 0.062, 0.065, 0.067, 0.069];
        let to_stall = |s: Option<f64>| match s.and_then(NonNegativeF64::new) {
            Some(v) => StallObservation::Observed(v),
            None => StallObservation::Unobserved,
        };
        let to_stand = |s: Option<f64>| match s.and_then(UnitRate::new) {
            Some(r) => StandObservation::Observed(r),
            None => StandObservation::UnobservedCarryPrior,
        };
        let regime = magnitude_cost_model::Regime {
            verify_resident: resident.clone(),
            resident,
            needed: magnitude_cost_model::NeededByForm::both(vec![magnitude_cost_model::Needed::Shadow(u_single); DEPTHS]),
            stand: match measured.stand.and_then(UnitRate::new) {
                Some(r) => LiveObservation::observed(r),
                None => LiveObservation::unobserved(UnitRate::ONE),
            },
            accepts: measured.accepts.iter().copied().map(to_stand).collect(),
            stall: to_stall(measured.stall),
            front_stall: measured.front_stall.iter().copied().map(to_stall).collect(),
            verify_stall: measured.verify_stall.iter().copied().map(to_stall).collect(),
            overhead: LiveObservation::observed(magnitude_cost_model::VerifyOverhead::fixed(0.003)),
            paths: measured.paths.unwrap(),
            routes: magnitude_cost_model::VerifyRoutes {
                layers: 48,
                fresh: measured.fresh.iter().map_while(|f| *f).collect(),
            },
        };
        assert_eq!(
            regime.pass(),
            magnitude_cost_model::Form::Verify(7),
            "with true per-token fresh routes, Verify(7) ({:.4}s/tok) must beat Verify(5) ({:.4}s/tok)",
            regime.verify_time(7),
            regime.verify_time(5),
        );
    }

    #[test]
    fn turnover_refreshes_the_plain_baseline_after_front_or_verify() {
        use crate::{BuiltForm, FrontPass, RequestId, TwoRowPricing};
        use magnitude_cost_model::Form as Choice;

        for verifying in [false, true] {
            let (mut passes, time) = passes();
            let stands = unjudged(time.clone());
            let pricing = |passes: &mut Passes| {
                TwoRowPricing::one_guess(passes.measured(1, &stands).unwrap(), verifying)
            };
            let requests = [RequestId(1)];
            let baseline = Pass { rows: 1, seconds: 0.080, missed: 1., ..Pass::default() };
            let front = Pass { rows: 2, depth: 1, seconds: 0.040, ..baseline };
            let active = if verifying {
                stands.count(1, Form::Verify, true);
                Pass { verifies: true, ..front }
            } else {
                front
            };
            passes.timed(baseline);
            passes.timed(front);
            passes.timed(active);
            let winner = if verifying { Choice::Verify(1) } else { Choice::Front(1) };
            assert_eq!(pricing(&mut passes).selection(1, 1).unwrap().pass, winner);
            turn_epoch(&time, 1, 2);
            if verifying {
                // Both offered nonplain forms still have measured waste.
                passes.timed(front);
                stands.count(1, Form::Verify, true);
            }
            passes.timed(active);
            assert_eq!(pricing(&mut passes).selection(1, 1).unwrap().pass, winner);

            turn_epoch(&time, 2, 2);
            if verifying {
                stands.count(1, Form::Verify, true);
            }
            passes.timed(active);
            let refresh = pricing(&mut passes);
            assert!(matches!(refresh.selection(1, 1), Err(crate::FrontPending::Missing(forms))
                if forms == [Choice::Front(0)]));
            assert!(refresh.regime(1, 1).unwrap().is_none(), "queued continuation must run plain");
            assert_eq!(refresh.built(&requests, &requests).unwrap(),
                FrontPass::Built { form: BuiltForm::Plain, depths: Default::default() });
            let (regime, epoch) = passes.regime_and_epoch();
            assert_eq!(passes.depth(false, 0, regime, epoch).pass.seconds, baseline.seconds);

            passes.timed(Pass { seconds: 0.010, ..baseline });
            let updated = pricing(&mut passes);
            assert_eq!(updated.selection(1, 1).unwrap().pass, Choice::Front(0));
            assert!(!updated.breaks_plain_continuation(1).unwrap());
        }
    }

    #[test]
    fn timed_trials_survive_form_switches_without_discarding_observations() {
        let (mut passes, time) = passes();
        let stands = unjudged(time);
        let verify = Pass { rows: 2, depth: 1, verifies: true, seconds: 0.200, ..Pass::default() };
        let baseline = Pass { rows: 1, seconds: 0.030, missed: 56., ..Pass::default() };
        passes.timed(verify);
        for _ in 0..64 {
            passes.timed(baseline);
        }
        let measured = passes.measured(1, &stands).unwrap();
        assert_eq!(measured.plain_streak, 64);
        assert_eq!(measured.terms[1], None);
        assert_eq!(measured.verify_terms[1].unwrap().compute, 0.200);
        passes.timed(Pass { seconds: 0.040, ..verify });
        let measured = passes.measured(1, &stands).unwrap();
        assert!((measured.verify_terms[1].unwrap().compute - 0.120).abs() < 1e-12);
        for _ in 0..64 {
            passes.timed(verify);
        }
        passes.timed(Pass { seconds: 0.010, missed: 0., ..baseline });
        let measured = passes.measured(1, &stands).unwrap();
        assert_eq!(measured.plain_streak, 1);
        assert_eq!(measured.verify_streak, 0);
        assert!((measured.terms[0].unwrap().compute - (64. * 0.030 + 0.010) / 65.).abs() < 1e-12);
        assert_eq!(measured.needed[0][0], Some(magnitude_cost_model::Needed::Executed(64. * 56. / 65.)));
    }
}
