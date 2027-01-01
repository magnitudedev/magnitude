//! Staging, the landing pool, and the reads into it: each request's demand
//! reads, and reads ahead of demand, each landing as it ends
//! (`experts::landing`). A read ahead is one of two kinds: an interest's,
//! an expert whose file is on the path (nothing holds, keeps or lands it)
//! that a lookahead router's hint or an ahead row's route named
//! ([`Prefetch::rings`]) and whose read the interest ledger derives, orders
//! and cancels (`experts::interest`, [`Prefetch::drive`]); or a covering
//! tier's, an expert the tier lacks read at the load's priority below every
//! step's ([`Prefetch::cover`]) where the tier has a record for every
//! expert. A request publishes its own misses to the ledger as certain
//! interests ([`Prefetch::want`]), which hastens the read ahead it finds to
//! demand; a request that finds a cover's read of its miss waits for a read
//! no prediction made. A tier that cannot hold every expert keeps what the
//! steps' misses and the reads ahead land.
//!
//! Every read short of due is issued, repriced and cancelled in the
//! ledger's one order (`Ledger::schedule`): the soonest wanted step first,
//! then the likeliest used, as its link reads them (`seismic_io::Want`), so
//! where staging is short the reads issued are those the drive would read
//! first. A read ahead is issued only where its landing takes a free place
//! or displaces an expert of fewer expected uses within the turnover
//! (`Directory::claim_landing`, `Reuse::expected_with`): otherwise it adds a
//! move to the path.
//!
//! The interest ledger is Prefetch's own, on the request service's thread:
//! what other threads learn reaches it through its queue
//! (`interest::Told`), drained once the rings are read ([`Prefetch::rings`],
//! so every launch a ring names is told), so a request's exact interests
//! take no lock, and a due read is never priced (telemetry's lock is taken
//! only for a read short of due, [`Priced`]).
//!
//! Every read lands one expert, its own read engine request, so each
//! landing begins as its own read ends, however many its request reads.
//! A read's end lands it once the read's end is set and its record is
//! claimed ([`Join`]: a request's read is submitted before residency
//! claims it, and where the claim comes last the request service lands
//! it; each landing is tracked by its own `Ended` from its claim). Where the
//! host places into a tier, and for every read ahead, the host compute
//! executor converts the stored record into the tier record taken for it,
//! maps it, and answers the choices of the request that named it; where
//! the bank places, a request's read appends its entry to its layer's
//! landing list and answers, and the device's landing launch converts it
//! (`landing::DeviceLanding`), its DONE freeing the staging record as the
//! watcher reads it ([`Prefetch::settle`]), so a request of more misses than
//! free staging reads its later misses into the records its earlier ones
//! free while its launch runs. A read that failed fails exactly the rows of
//! the request whose choices named its expert (`Steps::fail_request_rows`),
//! before it answers them with no record, so before its step can complete.
//! A read ahead names no request and fails nothing: a request whose expert
//! it reads waits for its landing, hastened to demand, and reads it again
//! should it fail (`Decode::resume`). The watcher learns each landing once
//! it ended ([`Prefetch::settle`]): the tier record keeps its expert, or is
//! ready again, and the staging record frees, where the device's DONE has
//! not freed it already.

use super::Shared;
use super::core::{At, Core, ReadTable};
use crate::experts::Words;
use crate::experts::directory::{Directory, HostRecord, Point};
use crate::experts::horizon::{RegimeEpoch, RegimeWindow, Tally, Time};
use crate::experts::host_records::{Claim, Grant, Located, Taking};
use crate::experts::compute::Urgency;
use crate::experts::interest::{Act, Admit, Class, Ledger, Name, Origin, Read as ReadState, Scheduled, Source, When};
use super::Step;
use crate::experts::landing::{Answer, DeviceLanding, Ended, PipelinedLanding};
use crate::experts::source::{Outcome, Read, Ticket};
use crate::experts::staging::{Staged, StagingPool};
use seismic_io::{FabricHorizon, Want, LINK_STORAGE_NVME};
use magnitude_kernels::constants;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// What lands a read once it ended and its records are claimed.
type Lands = Box<dyn FnOnce(Outcome, &[usize]) + Send>;

/// Per-tensor callback invoked once each routed tensor's NVMe read ends.
type TensorLand = Arc<dyn Fn(usize, Outcome) + Send + Sync>;

/// A read's join ([`Join`]): what the claims registered while it ran, or
/// how it ended, plus per-tensor read completion for pipelined conversion.
struct JoinState {
    parties: Parties,
    tensor_ended: Vec<Option<Outcome>>,
    tensor_hook: Option<TensorLand>,
}

enum Parties {
    Reading(Vec<Lands>),
    Ended(Outcome, Vec<usize>),
}

/// The join of a read that lands experts into the host tier: its end,
/// per-tensor ends for pipelined conversion, and each claim of the records
/// some of its experts land into (`Prefetch::demand`, `Prefetch::read_ahead`,
/// and a request's accounting, [`account`]). A request's read is submitted by
/// the request service's look before residency decides its tier records
/// (`decode::Look`), so either may come first: whichever is second runs each
/// landing, so neither waits for the other, and an expert whose record is
/// short never holds back its request's others.
pub(super) struct Join(Mutex<JoinState>);

impl Join {
    fn state(&self) -> std::sync::MutexGuard<'_, JoinState> {
        self.0.lock().expect("a read's join is never left by a panic")
    }

    /// Tensor `tensor`'s NVMe read ended as `outcome`: dispatch to any
    /// registered per-tensor hook, or record it for replay when claimed.
    fn tensor_read_ended(&self, tensor: usize, outcome: Outcome) {
        let hook = {
            let mut state = self.state();
            if tensor < state.tensor_ended.len() {
                state.tensor_ended[tensor] = Some(outcome.clone());
            }
            state.tensor_hook.clone()
        };
        if let Some(hook) = hook {
            hook(tensor, outcome);
        }
    }

    /// Register a per-tensor callback for pipelined conversion: replays any
    /// tensors whose NVMe reads have already ended, and fires immediately for
    /// each remaining tensor as its read finishes.
    pub(super) fn claimed_per_tensor(&self, hook: impl Fn(usize, Outcome) + Send + Sync + 'static) {
        let hook: TensorLand = Arc::new(hook);
        let ready: Vec<(usize, Outcome)> = {
            let mut state = self.state();
            state.tensor_hook = Some(hook.clone());
            state
                .tensor_ended
                .iter()
                .enumerate()
                .filter_map(|(t, out)| out.clone().map(|o| (t, o)))
                .collect()
        };
        for (tensor, outcome) in ready {
            hook(tensor, outcome);
        }
    }

    /// Its read ended as `outcome`, the reads `failed` failing: every
    /// claim made lands.
    fn read_ended(&self, outcome: Outcome, failed: &[usize]) {
        let ended = Parties::Ended(outcome.clone(), failed.to_vec());
        let Parties::Reading(claims) = std::mem::replace(&mut self.state().parties, ended) else {
            unreachable!("a read ends once");
        };
        for land in claims {
            land(outcome.clone(), failed);
        }
    }

    /// Records are claimed for some of its experts: `land` lands them once
    /// its read ended, now where it has. It must not wait for a read.
    pub(super) fn claimed(&self, land: impl FnOnce(Outcome, &[usize]) + Send + 'static) {
        let mut state = self.state();
        match &mut state.parties {
            Parties::Reading(claims) => claims.push(Box::new(land)),
            Parties::Ended(outcome, failed) => {
                let (outcome, failed) = (outcome.clone(), failed.clone());
                drop(state);
                land(outcome, &failed);
            }
        }
    }
}

/// A read submitted, and its join.
pub(super) struct Posting {
    pub(super) ticket: Ticket,
    pub(super) join: Arc<Join>,
    /// Stored bytes per routed tensor (`tensor_idx -> bytes`), used to decrement
    /// `Inbound::remaining_bytes` as each tensor finishes on the drive.
    pub(super) tensor_bytes: Box<[u64]>,
}

/// Request `reads` across `tensor_count` routed tensors from `table`, wanted
/// as `want`, joined to the claim of what they land into ([`Join`]): the one
/// way the watcher reads experts into staging. Fails only where the read
/// engine takes no request.
pub(super) fn post(
    table: &ReadTable,
    reads: Vec<Read>,
    tensor_count: usize,
    want: Want,
    alignment: crate::experts::source::ReadAlignment,
) -> Result<Posting, String> {
    let mut tensor_bytes = vec![0u64; tensor_count];
    for read in &reads {
        if let Some(slot) = tensor_bytes.get_mut(read.tensor()) {
            *slot = slot.saturating_add(read.bytes());
        }
    }
    let ticket = table.source().request_per_tensor(reads, tensor_count, want, alignment)?;
    let join = Arc::new(Join(Mutex::new(JoinState {
        parties: Parties::Reading(Vec::new()),
        tensor_ended: vec![None; ticket.tensor_count()],
        tensor_hook: None,
    })));
    let tensor_join = join.clone();
    let ended = join.clone();
    ticket.on_end_with_tensors(
        move |tensor, outcome| tensor_join.tensor_read_ended(tensor, outcome),
        move |outcome, failed| ended.read_ended(outcome, failed),
    );
    Ok(Posting { ticket, join, tensor_bytes: tensor_bytes.into_boxed_slice() })
}

/// Request `naming`'s demand reads, accounted once the last of them ends
/// ([`account`]): those left, and whether every one so far read whole.
struct Accounted {
    left: Mutex<(usize, bool)>,
    started: Vec<Arc<std::sync::OnceLock<Instant>>>,
    submitted: Instant,
    timed: Option<(u64, Instant)>,
    naming: Naming,
}

/// Account request `naming`'s demand reads `postings` as the last of them
/// ends, once: a point of the read line over `timed` bytes where they read
/// all the request's misses, submitted together at its instant.
pub(super) fn account(postings: &[&Posting], naming: Naming, timed: Option<(u64, Instant)>, shared: &Arc<Shared>) {
    // When the volume began reading the jobs: from their submission, which
    // the request times where they read all its misses, else now, just
    // after.
    let accounted = Arc::new(Accounted {
        left: Mutex::new((postings.len(), true)),
        started: postings.iter().flat_map(|posting| posting.ticket.started()).collect(),
        submitted: timed.map_or_else(Instant::now, |(_, submitted)| submitted),
        timed,
        naming,
    });
    for posting in postings {
        let (shared, accounted) = (shared.clone(), accounted.clone());
        posting.join.claimed(move |outcome, _| {
            unpanicked(&outcome);
            let mut left = accounted.left.lock().expect("a request's reads' account");
            left.0 -= 1;
            left.1 &= matches!(outcome, Outcome::Read);
            if left.0 > 0 || !left.1 {
                return;
            }
            drop(left);
            let Accounted { started, submitted, timed, naming, .. } = &*accounted;
            let timed = timed.map(|(bytes, submitted)| (bytes, submitted.elapsed()));
            let first = started.iter().filter_map(|started| started.get().copied()).min();
            let queued = first.map_or(std::time::Duration::ZERO, |first| first.saturating_duration_since(*submitted));
            shared.landed(naming.layer, naming.sequence, naming.named.elapsed(), timed, queued);
        });
    }
}

/// What [`Ahead::begin_rings`] read, which [`Ahead::finish_rings`]
/// admits: each layer's names, the latest point a ring stood at, whether
/// any ring was read, and whether the ledger learned anything.
pub(super) struct RingsRead {
    named: Vec<(usize, Vec<RingName>)>,
    pub(super) latest: Option<Point>,
    pub(super) any: bool,
    told: bool,
}

/// A request that names reads: its step's layer and sequence, and when it
/// named them.
#[derive(Clone, Copy)]
pub(super) struct Naming {
    pub(super) layer: usize,
    pub(super) sequence: Step,
    pub(super) named: Instant,
}

/// A read a request named that lands one expert, its record claimed: the
/// expert, its posting, the staging record it reads into, the record its
/// claim took, the rows of the request whose choices named it, and the
/// choices it answers.
pub(super) struct Named {
    pub(super) expert: usize,
    pub(super) posting: Posting,
    pub(super) staged: u32,
    pub(super) grant: Grant,
    pub(super) rows: BTreeSet<usize>,
    pub(super) answer: Answer,
}

/// The host's landings of one request's demand reads (`FileLine`): from
/// the last read's end to the last landing's, a point of its group's
/// landing line, once every read and every landing have ended.
pub(super) struct Landings {
    layer: usize,
    count: usize,
    /// Remaining reads/landings and the latest read/landing timestamps.
    state: Mutex<LandingsState>,
}

struct LandingsState {
    reads_left: usize,
    landings_left: usize,
    last_read: Option<Instant>,
    last_landed: Option<Instant>,
}

impl LandingsState {
    fn finish(&self) -> Option<f64> {
        if self.reads_left == 0 && self.landings_left == 0 {
            let read = self.last_read?;
            let landed = self.last_landed?;
            Some(landed.saturating_duration_since(read).as_secs_f64())
        } else {
            None
        }
    }
}

impl Landings {
    pub(super) fn new(layer: usize, count: usize) -> Arc<Self> {
        Arc::new(Self {
            layer,
            count,
            state: Mutex::new(LandingsState {
                reads_left: count,
                landings_left: count,
                last_read: None,
                last_landed: None,
            }),
        })
    }

    fn record_read(&self, at: Instant) -> Option<f64> {
        let mut state = self.state.lock().expect("a request's landings");
        state.reads_left -= 1;
        state.last_read = Some(state.last_read.map_or(at, |prev| prev.max(at)));
        state.finish()
    }

    fn record_ended(&self, at: Instant) -> Option<f64> {
        let mut state = self.state.lock().expect("a request's landings");
        state.landings_left -= 1;
        state.last_landed = Some(state.last_landed.map_or(at, |prev| prev.max(at)));
        state.finish()
    }

    /// One of its reads ended whole.
    fn read(&self, shared: &Shared) {
        if let Some(seconds) = self.record_read(Instant::now()) {
            shared.telemetry.landings_ended(self.layer, self.count, seconds);
        }
    }

    /// One of them ended.
    fn ended(&self, shared: &Shared) {
        if let Some(seconds) = self.record_ended(Instant::now()) {
            shared.telemetry.landings_ended(self.layer, self.count, seconds);
        }
    }
}

/// Whether request `naming`'s read of one expert landed whole, its
/// ticket's `failed` reads none; failed, its end is recorded, the `rows`
/// that named it fail, then `answer` answers none.
fn read_named(shared: &Shared, naming: Naming, (rows, answer): (&BTreeSet<usize>, &Answer), outcome: &Outcome, failed: &[usize], ended: &Ended) -> bool {
    if failed.is_empty() {
        shared.landings.read(naming.named.elapsed());
        return true;
    }
    if let Outcome::Failed(reason) = outcome {
        shared.steps.fail_request_rows(naming.sequence, naming.layer, rows, reason.clone());
    }
    ended.set(false);
    answer.publish(None);
    false
}

/// No read of experts ends in a panic: the watcher's threads post them,
/// so a read's panic ends the process (`seismic::threads`) before
/// any outcome reports it.
fn unpanicked(outcome: &Outcome) {
    if let Outcome::Panicked(panic) = outcome {
        unreachable!("invariant violated: a read of experts the watcher posted ended in a panic: {panic:?}");
    }
}

/// An expert on its way into its record: read into staging record
/// `record` (none once the device's DONE freed it), landing into tier
/// record `tier`, for what [`Need`] says; its landing's end, once it
/// landed (or its read failed), and its urgency on the executor, the
/// read's own. Directory places one landing of an expert at a time
/// (`Located::Landing`), so an expert has one at most.
struct Inbound {
    record: Option<u32>,
    tier: u32,
    bytes: u64,
    need: Need,
    ended: Ended,
    urgency: Arc<Urgency>,
    /// True once this inbound's drive read has finished (even if its
    /// `DeviceLanding` or host `Converting` has not yet settled).
    read_done: Arc<AtomicBool>,
    /// Unfinished drive bytes remaining for this inbound read: initialized to
    /// `bytes`, decremented as each routed tensor finishes on the drive, and
    /// zeroed when `read_done` flips true. Lets `DriveIdleBudget` pipeline
    /// next-layer speculative reads behind the final tensor(s) of a layer's
    /// demand tail without waiting for a full `QD=0` drain.
    remaining_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// True once a parked request already counted this in-flight prefetch as a
    /// `staged_hits` hit in `Decode::serve` (prevents double-counting on land).
    counted_hit: bool,
    /// Raw uncalibrated hit probability predicted when this speculative read
    /// was issued (`0.0` for demand/cover reads), used to update closed-loop
    /// [`OnlineCalibration`] on hit or eviction/waste.
    predicted_p: f64,
}

fn subtract_remaining_bytes(remaining: &std::sync::atomic::AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let _ = remaining.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        Some(cur.saturating_sub(delta))
    });
}

/// Metadata for a prefetched expert that landed into the tier ahead of need,
/// held until routed (`landed_hits` / `carryover_hits`) or evicted unused
/// (`carryover_wasted`).
#[derive(Clone, Copy)]
pub(super) struct LandedPrefetch {
    pub(super) bytes: u64,
    pub(super) carryover: bool,
    pub(super) predicted_p: f64,
}

/// Per-turnover calibration tally for [`OnlineCalibration`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CalTally {
    hits: f64,
    predicted: f64,
}

impl Tally for CalTally {
    fn is_empty(&self) -> bool {
        self.predicted == 0.0
    }
}

/// Closed-loop online probability calibration for speculative drive prefetches
/// (`carryover` reads): tracks realized hits against the sum of raw predicted
/// probabilities `p_raw` over the bank-wide turnover window
/// (`horizon::RegimeWindow` on `(regime_epoch, bank_epoch)`) with a weak unit
/// conjugate prior (`1` pseudo-observation at nominal calibration `1.0`).
///
/// Calibration rolls automatically on bank turnover and physical regime
/// changes, and allows `cal -> 0.0` (no arbitrary floor) so a broken 0%-hit
/// predictor actually shuts off.
#[derive(Clone)]
struct OnlineCalibration {
    time: Time,
    window: RegimeWindow<CalTally>,
}

impl OnlineCalibration {
    fn new(time: Time) -> Self {
        let (regime, epoch) = {
            let times = time.lock();
            (times.regime_epoch(), times.bank_epoch())
        };
        Self { time, window: RegimeWindow::new(regime, epoch) }
    }

    fn regime_and_epoch(&self) -> (RegimeEpoch, u64) {
        let times = self.time.lock();
        (times.regime_epoch(), times.bank_epoch())
    }

    fn observe(&mut self, predicted_p: f64, hit: bool) {
        let p = predicted_p.clamp(0.0, 1.0);
        if !p.is_finite() || p <= 0.0 {
            return;
        }
        let (regime, epoch) = self.regime_and_epoch();
        let tally = self.window.count(regime, epoch);
        tally.predicted += p;
        if hit {
            tally.hits += 1.0;
        }
    }

    fn factor(&mut self) -> f64 {
        let (regime, epoch) = self.regime_and_epoch();
        let (hits, predicted) = match self.window.read(regime, epoch) {
            Some((prev, curr)) => (prev.hits + curr.hits, prev.predicted + curr.predicted),
            None => (0.0, 0.0),
        };
        // Weak unit conjugate prior (1 pseudo-observation at cal = 1.0):
        // unbiased before observations, converges to `hits / predicted`, and
        // reaches `0.0` when a predictor has 0% hits.
        ((hits + 1.0) / (predicted + 1.0)).clamp(0.0, 1.0)
    }

    fn calibrate(&mut self, p: f64) -> f64 {
        (p.clamp(0.0, 1.0) * self.factor()).clamp(0.0, 1.0)
    }

    /// Reset calibration window (used in unit tests).
    #[cfg(test)]
    fn reset(&mut self) {
        let (regime, epoch) = self.regime_and_epoch();
        self.window = RegimeWindow::new(regime, epoch);
    }
}

/// Why an expert is inbound, with the read that brings it.
enum Need {
    /// A request named it at step `read`, read by its own ticket;
    /// `device` where the device converts it (the bank places).
    Due { ticket: Ticket, read: Step, device: Option<Arc<DeviceLanding>> },
    /// Read ahead of demand, by its own ticket, for what `ahead` says.
    Ahead { ticket: Ticket, ahead: Ahead },
}

/// What a read ahead is for.
#[derive(Clone, Copy)]
enum Ahead {
    /// The interest that led its expert's aggregate as it was issued
    /// (`experts::interest`): its source, the route at `issued` that
    /// published it, and the target step it is read ahead for. The ledger
    /// orders, reprices and cancels it.
    Interest { source: Source, issued: At, target_step: Step },
    /// The covering tier's ([`Prefetch::cover`]), undated, which no
    /// interest names.
    Cover,
    /// Carryover prefetch from the reuse ranking (`Directory::reuse_now`),
    /// issued during an MTP `DraftWindow` (`target_step == 0`, bound to the
    /// next step on `Told::Began`) or continuously across the remaining
    /// non-drive pass window of an active verify/decode burst (`target_step`
    /// = current burst `B` for remaining visits `target_visit > current_layer`
    /// or `B+1` for `target_visit = first_visit`).
    /// Unbegun carryover reads are cancelled by `Prefetch::pass` once their
    /// exact logical deadline `(target_step, target_visit)` has passed, while
    /// `seismic_io` strictly serves `Want::now()` demand reads ahead of
    /// `Want::undated` carryover.
    Carryover { target_step: Step, target_visit: usize },
}

impl Ahead {
    /// How its landing takes its tier record.
    fn taking(self) -> Taking {
        match self {
            Self::Interest { .. } | Self::Carryover { .. } => Taking::Ahead,
            Self::Cover => Taking::Out,
        }
    }
}

impl Inbound {
    /// The read that brings it.
    fn ticket(&self) -> &Ticket {
        match &self.need {
            Need::Due { ticket, .. } => ticket,
            Need::Ahead { ticket, .. } => ticket,
        }
    }

    /// The step that will read it: a request's step for demand reads, or the
    /// target step for read-aheads; none for the cover's or carryover's.
    fn read(&self) -> Option<Step> {
        match &self.need {
            Need::Due { read, .. } => Some(*read),
            Need::Ahead { ahead: Ahead::Interest { target_step, .. }, .. } => Some(*target_step),
            Need::Ahead { ahead: Ahead::Cover | Ahead::Carryover { .. }, .. } => None,
        }
    }
}

/// A landing in flight a request waits for ([`Prefetch::reading`]): read
/// ahead for an interest the route at its `At` published, a carryover
/// prefetch from live reuse history, or one no prediction made (the cover's,
/// or another request's).
pub(super) enum Reading {
    Predicted(At),
    Carryover,
    Unpredicted,
}

/// What became of one name of a hint or front ring, as the read timeline
/// records it (`candidate`: the issuing step as its job; the named layer,
/// the expert, and `fate << 16 | lead << 8 | rank`, with the staging
/// records free as it was read from bit 32; `lead` a hint ring's row, or
/// `HINT_LEADS` plus an ahead row's index for a front ring's): read; not a
/// candidate (held, kept, or landing already, a longer lead's read among
/// them); named twice in its ring; or its ring read after its step's
/// request at the layer was noticed. Each fate keeps its number in every
/// recording.
#[derive(Clone, Copy)]
enum Fate {
    Read = 0,
    Held = 1,
    Repeated = 2,
    Passed = 6,
}

impl Fate {
    /// Note `source`'s name `(expert, rank)` of `target`, published by step
    /// `sequence`'s route, with `free` staging records free.
    fn note(self, sequence: Step, target: usize, source: Source, (expert, rank): (usize, u8), free: usize) {
        let lead = match source {
            Source::Ahead(row) => usize::from(row.index),
            Source::Token => crate::experts::DEPTHS,
            Source::CrossPass => crate::experts::DEPTHS + 1,
            Source::Exact => unreachable!("no ring names an exact request"),
        };
        let packed = (free as i64) << 32 | (self as i64) << 16 | (lead as i64) << 8 | i64::from(rank);
        seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("candidate"), sequence, (target as i64, expert as i64, packed));
    }
}

/// A ring's names as read whole ([`ring_entries`]): its step's low word,
/// its step's front rows' guess kinds (RING_GUESSES, STEP_GUESSES's
/// fields), and each entry's
/// expert, the rank of the choice that named it, and the batch row of that
/// choice (HINT_EXPERT, HINT_RANK, HINT_ROW).
type RingEntries = (i32, u32, Vec<(i32, i32, i32)>);

/// The ring at `base` of `ring` if it changed since its step's low word
/// `seen` (zero, none yet) and was read whole: the ring is a seqlock
/// (lib/streaming/hint), the device storing sequence 0 before it rewrites
/// the list and the step's after, so a list read under one unchanged
/// nonzero sequence is that step's whole; one read while the device rewrote
/// it is read again on the next pass. At most `choices` entries.
fn ring_entries(ring: &Words, base: usize, seen: i32, choices: u64) -> Option<RingEntries> {
    let low = ring.load(base + constants::RING_SEQUENCE as usize);
    if low == 0 || low == seen {
        return None;
    }
    let count = ring.load(base + constants::RING_COUNT as usize);
    let guesses = ring.load(base + constants::RING_GUESSES as usize) as u32;
    let Some(count) = usize::try_from(count).ok().filter(|&count| count as u64 <= choices) else {
        // Re-check the seqlock sequence before treating an out-of-range count
        // as an invariant violation: a concurrent writer sets sequence to 0
        // before rewriting and a new nonzero sequence after.
        if ring.load(base + constants::RING_SEQUENCE as usize) != low {
            return None;
        }
        panic!(
            "a ring of {count} entries (0x{:08x}, low={low}, seen={seen}, guesses=0x{guesses:08x}, max={choices})",
            count as u32
        );
    };
    let entry = |index: usize, word: u64| ring.load(base + (constants::HINT_ENTRY(index as u64) + word) as usize);
    let entries = (0..count)
        .map(|index| {
            let word = |word: u64| entry(index, word);
            (word(constants::HINT_EXPERT), word(constants::HINT_RANK), word(constants::HINT_ROW))
        })
        .collect();
    (ring.load(base + constants::RING_SEQUENCE as usize) == low).then_some((low, guesses, entries))
}

#[cfg(test)]
thread_local! {
    static PREFETCH_SETTLE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PREFETCH_PRUNE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Remaining carryover slots that may be newly issued in one `prefetch_carryover`
/// call without double-counting already-posted carryovers:
/// - `active_reads` (`engagement.active_reads()`) is the single-owner posted-read
///   occupancy counter: it increments at posting before insertion into `inbound`
///   and decrements on completion after `read_done` (covering demand, carryover,
///   and posted-but-unstarted reads alike).
/// - `remaining_qd = knee_cap.saturating_sub(active_reads)` is therefore the
///   exact remaining QD capacity without an extra `inbound` scan.
/// - When `drive_contended`, `inter_layer_idle <= 0.0` (including whenever
///   `active_reads > 0`) permits `0` new carryovers; otherwise the fit bound
///   `ceil(inter_layer_idle / t_ref)` is reduced once by `inflight_carryovers`
///   and capped by `remaining_qd`.
fn carryover_remaining_slots(
    knee_cap: usize,
    active_reads: usize,
    inflight_carryovers: usize,
    drive_contended: bool,
    inter_layer_idle: f64,
    t_ref: f64,
) -> usize {
    if drive_contended && inter_layer_idle <= 0.0 {
        return 0;
    }
    let remaining_qd = knee_cap.saturating_sub(active_reads);
    if remaining_qd == 0 {
        return 0;
    }
    if drive_contended {
        let fits = if t_ref > 0.0 {
            (inter_layer_idle / t_ref).ceil().max(1.0) as usize
        } else {
            1
        };
        fits.saturating_sub(inflight_carryovers).min(remaining_qd)
    } else {
        remaining_qd
    }
}

/// The staging records and the reads into them (Path 1: NVMe -> RAM / bank).
/// The shared `NameLedger` (`experts::interest::Ledger`) is owned by
/// `Residency` and passed in so both Path 1 (`Prefetch`) and Path 0
/// (`LinkMover`) schedule from one ledger.
pub(super) struct Prefetch {
    /// Staging record indices, valid in every pool, under their own lock:
    /// the request service's look takes a request's beside residency.
    pub(super) staging: Arc<StagingPool>,
    /// What is inbound, by `(physical_stack, expert)`, until the watcher
    /// learns its landing's end ([`Self::settle`]).
    inbound: HashMap<Staged, Inbound>,
    /// For each physical stack, its visit layer indices in decoder order.
    stack_visits: Vec<Vec<usize>>,
    /// Whether any physical stack is visited more than once per step.
    has_shared_stacks: bool,
    /// Whether `stack_visits` frequencies have been synced to `Directory`/`Reuse`.
    visit_counts_synced: bool,
    /// Completion queue pushed by [`Ended::set`] so [`Self::settle`] processes
    /// only ended landings (`O(completions)`), never scanning all `inbound`.
    completed: Arc<Mutex<Vec<Staged>>>,
    /// Lock-free fast-path flag set on [`Ended::set`] so zero-completion wakes
    /// skip locking `completed`.
    has_completed: Arc<AtomicBool>,
    /// Subset of `inbound` holding a `Need::Due { device: Some(_), .. }`
    /// device landing (empty on discrete GPUs).
    device_due: Vec<Staged>,
    /// How far the device is known to be (`Residency::advance`), which ends
    /// the landings it converted behind it.
    past: Point,
    /// Per layer, the low word of the last step its front ring was read for.
    seen: Vec<i32>,
    /// Speculative prefetch bytes issued during the current active decode/verify
    /// step (reset on `Told::Began` and `Told::DraftWindow`), capped by
    /// `PathAdmission::prefetch_byte_budget` in slack-bearing regimes.
    step_prefetch_bytes: u64,
    /// Set whenever a drive read completes (including `DeviceLanding` demand
    /// reads on unified memory that stay in `inbound` until the next layer
    /// parks), so `Residency::rings` / `Residency::hasten` immediately drives
    /// lookahead reads into the newly freed drive window.
    reads_finished: Arc<AtomicBool>,
    /// Prefetched experts that landed into the tier ahead of need, tracked
    /// until routed (`landed_hits` / `carryover_hits`) or evicted unused
    /// (`carryover_wasted`).
    landed_prefetches: HashMap<Staged, LandedPrefetch>,
    /// Closed-loop online probability calibration for carryover drive reads.
    carryover_cal: OnlineCalibration,
    /// Currently active decode/verify steps for `DriveEngagement`'s
    /// active-burst wall clock (excludes prompt steps and inter-request idle).
    active_decode_steps: HashSet<Step>,
    /// In-flight idle background warm reads targeting pageable `HostOverflow`
    /// (`(ticket, done)`), cancelled immediately when traffic is held or a
    /// decode/prefill step begins.
    overflow_warms: Vec<(Ticket, Arc<AtomicBool>)>,
}

/// What a read ahead is priced by, read from telemetry (under its lock) once
/// and only when a read short of due asks, so deriving the reads a request
/// finds due takes no lock.
struct Priced<'a> {
    telemetry: &'a super::telemetry::Telemetry,
    price: std::cell::OnceCell<super::telemetry::ReadPrice>,
}

impl<'a> Priced<'a> {
    fn new(telemetry: &'a super::telemetry::Telemetry) -> Self {
        Self { telemetry, price: std::cell::OnceCell::new() }
    }

    fn get(&self) -> &super::telemetry::ReadPrice {
        self.price.get_or_init(|| self.telemetry.price())
    }
}

/// Single-owner drive-contention predicate for speculative prefetch admission:
/// true when whole-step drive binds (`drive_binds()`) or per-layer drive demand
/// exceeds compute with exposed stalls (`drive_exceeds_compute()`). Deliberately
/// excludes compute-bound hosts with idle NVMe (e.g. DGX Spark GB10 at ~20%
/// drive utilization where `compute >> drive`) so an un-prefetched cold miss
/// (`has_exposed_stall()`) does not trigger a self-reinforcing catch-22 that
/// throttles prefetch down to a single inter-layer gap.
#[inline]
fn drive_contended(price: &super::telemetry::ReadPrice) -> bool {
    price.drive_binds() || price.drive_exceeds_compute()
}

/// Nonnegative replacement move cost (in miss-equivalent uses) charged against
/// a resident victim on a full tier when admitting a speculative read:
/// - Always strictly nonnegative (`>= 0.0`), so `cand_uses > victim_uses + cost`
///   is a strict Lyapunov order and unchanged predictions can never form an
///   `A -> B -> A` eviction cycle.
/// - On a drive-contended host (`contended == true`, e.g. M5/M4/3060/5090),
///   charges both unhidden wire cost `(p_eff - net_benefit).max(0)` and expected
///   unused-read drive burn `(1 - p_eff)`.
/// - On a compute-bound, idle-NVMe host (`contended == false`, e.g. GB10 at
///   ~20% drive utilization), an unused read hidden in idle NVMe slack does not
///   burn scarce bottleneck drive time, so only the nonnegative unhidden
///   shared-bus / wire cost `(p_eff - net_benefit).max(0)` is charged.
#[inline]
fn speculative_path_cost(p_eff: f64, net_benefit: f64, contended: bool) -> f64 {
    let unhidden_wire = (p_eff - net_benefit).max(0.0);
    if contended {
        unhidden_wire + (1.0 - p_eff).max(0.0)
    } else {
        unhidden_wire
    }
}

/// Nonnegative replacement move cost (in miss-equivalent uses) charged when a
/// speculative carryover read evicts a resident from a full tier
/// (`Directory::claim_carryover`).
///
/// Unlike route-predicted `Interest` lookahead, carryover guesses are unrouted
/// history predictions (`p_eff` often `0.10..0.30`): evicting a resident expert
/// from a full tier always risks an unused replacement `(1 - p_eff)` — burning
/// SSD I/O, host CPU conversion workers (which contend directly with
/// `cpu_site` on discrete tiers), and cache churn — even when the drive is not
/// the whole-step bottleneck (`!drive_contended`). Free slots (`Displaced::Free`)
/// bypass victim eviction altogether.
#[inline]
fn carryover_path_cost(p_eff: f64, net_benefit: f64) -> f64 {
    speculative_path_cost(p_eff, net_benefit, true)
}

/// Shared remaining-service budget for active-decode carryover prefetch.
///
/// Single owner of the active-decode remaining window (`pass_remaining` on
/// uncontended compute-bound hosts, `inter_layer_idle` on drive-contended
/// hosts) minus all unfinished inbound drive service (`queued_secs`). Once
/// remaining slack reaches `0.0`, NO further speculative carryover read is
/// admitted — regardless of whether `drive_binds()` or step byte quota still
/// has room.
struct ActiveCarryoverBudget {
    horizon: seismic_io::FabricHorizon,
    idle_window: f64,
    consumed_secs: f64,
    drive_contended: bool,
}

impl ActiveCarryoverBudget {
    fn new(
        price: &super::telemetry::ReadPrice,
        layers: usize,
        current_layer: usize,
        queued_secs: f64,
        inter_layer_idle: f64,
    ) -> Self {
        let drive_contended = drive_contended(price);
        let remaining_layers = layers.saturating_sub(current_layer.saturating_add(1)).max(1);
        let pass_remaining = if layers == 0 {
            0.0
        } else {
            (remaining_layers as f64 / layers as f64) * price.non_drive_pass_seconds()
        };
        let idle_window = if drive_contended {
            inter_layer_idle
        } else {
            pass_remaining.max(inter_layer_idle)
        };
        Self {
            horizon: seismic_io::FabricHorizon::new(idle_window, 0.0, queued_secs),
            idle_window,
            consumed_secs: queued_secs,
            drive_contended,
        }
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.horizon.remaining() <= 0.0
    }

    /// Remaining effective slack for a candidate of service time `t_read`, or
    /// `None` once the shared remaining window is exhausted.
    #[inline]
    fn effective_slack(&self, t_read: f64) -> Option<f64> {
        let free_slack = self.horizon.remaining();
        if free_slack <= 0.0 {
            return None;
        }
        if self.drive_contended {
            Some(stochastic_interlayer_slack_at(t_read, self.idle_window, self.consumed_secs))
        } else {
            Some(free_slack)
        }
    }

    #[inline]
    fn record_issued(&mut self, t_read: f64) {
        self.horizon.consume(t_read);
        self.consumed_secs += t_read;
    }
}

/// Build the unified [`seismic_io::FabricHorizon`] for the Drive path from the
/// active burst's remaining non-drive compute window, live inter-park gap,
/// measured idle drive fraction, `DraftWindow`, and queued unfinished service
/// seconds (`queued_secs`).
fn drive_fabric_horizon_secs(
    price: &super::telemetry::ReadPrice,
    layers: usize,
    remaining_layers: usize,
    queued_secs: f64,
    draft_idle: f64,
    inter_layer_idle: f64,
    drive_idle_fraction: f64,
) -> FabricHorizon {
    let idle_frac = drive_idle_fraction.clamp(0.0, 1.0);
    // On a drive-bound pass, or whenever live decode layers have `drive >= compute`
    // with exposed per-layer drive demand stalls (`drive_exceeds_compute()`),
    // open the closed-loop measured idle drive window floored by `inter_layer_idle`
    // (plus any `DraftWindow`) instead of treating the full multi-layer
    // `non_drive_pass_seconds()` as contention-free slack.
    let c_window = if layers == 0 {
        0.0
    } else if drive_contended(price) {
        let measured_idle = (remaining_layers.clamp(1, layers) as f64 / layers as f64)
            * price.non_drive_pass_seconds()
            * idle_frac;
        measured_idle.max(inter_layer_idle)
    } else {
        ((remaining_layers.clamp(1, layers) as f64 / layers as f64) * price.non_drive_pass_seconds())
            .max(inter_layer_idle)
    };
    FabricHorizon::new(c_window, draft_idle, queued_secs.max(0.0))
}

#[cfg(test)]
fn drive_fabric_horizon(
    price: &super::telemetry::ReadPrice,
    layers: usize,
    remaining_layers: usize,
    queued_bytes: &[u64],
    draft_idle: f64,
    inter_layer_idle: f64,
    drive_idle_fraction: f64,
) -> FabricHorizon {
    let queued_secs: f64 = queued_bytes.iter().map(|&bytes| price.transfer_seconds(bytes)).sum();
    drive_fabric_horizon_secs(price, layers, remaining_layers, queued_secs, draft_idle, inter_layer_idle, drive_idle_fraction)
}

/// Single-owner speculative drive budget for `Ahead::Interest`:
/// - `Deterministic`: `DraftWindow` or non-drive-contended active decode,
///   backed by [`FabricHorizon`].
/// - `StochasticInterlayer`: active decode on a drive-contended host
///   (`drive_binds() || has_exposed_stall()`), where `inter_layer_idle` is an
///   exponentially-distributed inter-park gap `X ~ Exp(mean = c_layer_tail)`.
#[derive(Clone, Copy)]
enum DriveBudget {
    Deterministic {
        horizon: FabricHorizon,
        measured: bool,
    },
    StochasticInterlayer {
        inter_layer_idle: f64,
        consumed_secs: f64,
        measured: bool,
    },
}

impl DriveBudget {
    fn for_derive(
        price: &super::telemetry::ReadPrice,
        layers: usize,
        remaining_layers: usize,
        queued_secs: f64,
        draft_idle: f64,
        inter_layer_idle: f64,
        drive_idle_fraction: f64,
    ) -> Self {
        let drive_contended = drive_contended(price);
        let has_window = price.non_drive_pass_seconds() > 0.0 || draft_idle > 0.0 || inter_layer_idle > 0.0;
        #[cfg(test)]
        let measured = !price.has_test_even() && has_window;
        #[cfg(not(test))]
        let measured = has_window;
        if draft_idle <= 0.0 && drive_contended {
            Self::StochasticInterlayer {
                inter_layer_idle: if inter_layer_idle.is_finite() && inter_layer_idle > 0.0 {
                    inter_layer_idle
                } else {
                    0.0
                },
                consumed_secs: if queued_secs.is_finite() && queued_secs > 0.0 { queued_secs } else { 0.0 },
                measured,
            }
        } else {
            Self::Deterministic {
                horizon: drive_fabric_horizon_secs(
                    price,
                    layers,
                    remaining_layers,
                    queued_secs,
                    draft_idle,
                    inter_layer_idle,
                    drive_idle_fraction,
                ),
                measured,
            }
        }
    }

    fn slack_for(&self, read_secs: f64) -> f64 {
        match *self {
            Self::Deterministic { horizon, .. } => horizon.remaining(),
            Self::StochasticInterlayer { inter_layer_idle, consumed_secs, .. } => {
                stochastic_interlayer_slack_at(read_secs, inter_layer_idle, consumed_secs)
            }
        }
    }

    /// True when a measured deterministic compute/draft window exists and has
    /// zero remaining slack (so compute-bound `ReadPrice::admits_with_idle`
    /// cannot admit extra speculative reads once the window is exhausted).
    /// On `StochasticInterlayer` (`drive_contended`), `admits_with_idle`
    /// already prices full drive service at `slack == 0.0` (admitting `p = 1.0`
    /// certain skips and rejecting speculative reads).
    fn exhausted(&self, _read_secs: f64) -> bool {
        match *self {
            Self::Deterministic { horizon, measured } => measured && horizon.remaining() <= 0.0,
            Self::StochasticInterlayer { .. } => false,
        }
    }

    fn consume(&mut self, read_secs: f64) {
        let secs = if read_secs.is_finite() && read_secs > 0.0 { read_secs } else { 0.0 };
        match self {
            Self::Deterministic { horizon, .. } => horizon.consume(secs),
            Self::StochasticInterlayer { consumed_secs, .. } => *consumed_secs += secs,
        }
    }
}

/// Admission of a read ahead of an expert's `bytes`, as the ledger asks it
/// ([`Admit`]): at the break-even of a read of them given the unified
/// [`DriveBudget`] (`ReadPrice::admits_with_idle`), consuming measured read
/// service (`ReadPrice::measured_read_seconds`) so scattered reads never
/// oversubscribe `DraftWindow` or stochastic inter-layer gaps.
/// `interest::Ledger` (`interest::Calibration`) is the single calibration owner
/// for `Ahead::Interest` probabilities.
struct Admitting<'a, F> {
    priced: &'a Priced<'a>,
    bytes: u64,
    budget: &'a std::cell::Cell<Option<DriveBudget>>,
    build_budget: &'a F,
}

impl<F: Fn(&super::telemetry::ReadPrice) -> DriveBudget> Admit for Admitting<'_, F> {
    fn admits(&self, p: f64) -> bool {
        let price = self.priced.get();
        let mut budget = self.budget.get().unwrap_or_else(|| (self.build_budget)(price));
        let p_eff = p.clamp(0.0, 1.0);
        let t_read = price.measured_read_seconds(self.bytes);
        let slack = budget.slack_for(t_read);
        let admitted = !budget.exhausted(t_read) && price.admits_with_idle(p_eff, self.bytes, slack);
        if admitted {
            budget.consume(t_read);
        }
        self.budget.set(Some(budget));
        admitted
    }
}

impl Prefetch {
    /// `records` staging records, every one free, for `layers` streamed layers
    /// sharing physical stacks mapped by `stack_visits`, with carryover
    /// calibration rolling on `time`'s bank-wide turnover.
    pub(super) fn new(records: u32, layers: usize, time: Time, stack_visits: Vec<Vec<usize>>) -> Self {
        let has_shared_stacks = stack_visits.iter().any(|visits| visits.len() > 1);
        Self {
            staging: Arc::new(StagingPool::new(records)),
            inbound: HashMap::new(),
            stack_visits,
            has_shared_stacks,
            visit_counts_synced: !has_shared_stacks,
            completed: Arc::new(Mutex::new(Vec::new())),
            has_completed: Arc::new(AtomicBool::new(false)),
            device_due: Vec::new(),
            past: Point::START,
            seen: vec![0; layers],
            step_prefetch_bytes: 0,
            reads_finished: Arc::new(AtomicBool::new(false)),
            landed_prefetches: HashMap::new(),
            carryover_cal: OnlineCalibration::new(time),
            active_decode_steps: HashSet::new(),
            overflow_warms: Vec::new(),
        }
    }

    /// Sync per-stack logical visit frequencies into `Directory`/`Reuse` once
    /// when shared (looped) physical stacks exist.
    #[inline]
    fn sync_visit_counts(&mut self, core: &mut Core) {
        if !self.visit_counts_synced {
            let counts: Vec<usize> = self.stack_visits.iter().map(|visits| visits.len().max(1)).collect();
            core.directory.set_visit_counts(&counts);
            self.visit_counts_synced = true;
        }
    }

    /// Track a decode/verify step beginning on `DriveEngagement`'s burst clock.
    pub(super) fn decode_step_began(&mut self, step: Step, shared: &Shared) {
        if self.active_decode_steps.insert(step) {
            shared.telemetry.engagement().on_decode_began(Instant::now());
        }
    }

    /// Track a step ending: if it was an active decode/verify step, close its
    /// burst clock span.
    pub(super) fn step_ended(&mut self, step: Step, shared: &Shared) {
        if self.active_decode_steps.remove(&step) {
            shared.telemetry.engagement().on_decode_ended(Instant::now());
        }
    }

    /// Consume whether any drive read finished since last checked.
    pub(super) fn take_reads_finished(&self) -> bool {
        self.reads_finished.swap(false, Ordering::AcqRel)
    }

    /// Called by `Residency::learn` when `Told::Began` arrives: reset per-step
    /// speculative byte accounting and bind any untargeted draft-window
    /// carryover reads (`target_step == 0`) to `step` without cancelling them.
    /// `seismic_io` already serves `Want::now()` demand reads strictly ahead of
    /// `Want::undated` carryover, and `Prefetch::pass` cancels unbegun reads
    /// once `(step, layer)` has passed.
    pub(super) fn on_began(&mut self, step: Step) {
        self.step_prefetch_bytes = 0;
        for inbound in self.inbound.values_mut() {
            if let Need::Ahead { ahead: Ahead::Carryover { target_step, .. }, .. } = &mut inbound.need {
                if *target_step == 0 {
                    *target_step = step;
                }
            }
        }
    }

    /// Called by `Residency::learn` when `Told::DraftWindow` arrives.
    pub(super) fn on_draft_window(&mut self) {
        self.step_prefetch_bytes = 0;
    }

    /// Called by `Residency::learn_told` when a request closes: keep
    /// `carryover_cal`'s in-regime `RegimeWindow` intact (it rolls naturally
    /// on bank turnover and resets on `regime_epoch` changes) so Request 2+
    /// does not forget Request 1's measured carryover calibration.
    pub(super) fn on_request_closed(&mut self) {}

    /// Consume a previously landed prefetch record when a step routes `staged`,
    /// feeding realized carryover hits back into closed-loop [`OnlineCalibration`].
    pub(super) fn take_landed_prefetch(&mut self, staged: Staged) -> Option<LandedPrefetch> {
        let lp = self.landed_prefetches.remove(&staged)?;
        if lp.carryover {
            self.carryover_cal.observe(lp.predicted_p, true);
        }
        Some(lp)
    }

    /// Mark an in-flight prefetch as already counted as a `staged_hits` hit so
    /// it is not double-counted when it subsequently lands, and feed carryover
    /// hits into closed-loop [`OnlineCalibration`].
    pub(super) fn mark_inbound_hit(&mut self, staged: Staged) {
        if let Some(inbound) = self.inbound.get_mut(&staged) {
            if !inbound.counted_hit {
                inbound.counted_hit = true;
                if matches!(inbound.need, Need::Ahead { ahead: Ahead::Carryover { .. }, .. }) {
                    self.carryover_cal.observe(inbound.predicted_p, true);
                }
            }
        }
    }

    /// Drop any landed prefetch entries that were evicted from the tier before
    /// being used, counting evicted carryover entries as `carryover_wasted`
    /// and feeding carryover evictions into [`OnlineCalibration`].
    /// Runs in `O(evictions)` by draining `Directory::take_evicted()` rather
    /// than scanning all `landed_prefetches` on every step.
    pub(super) fn prune_evicted_prefetches(&mut self, core: &mut Core, shared: &Shared) {
        self.prune_evicted_in(&mut core.directory, shared.telemetry.engagement());
    }

    fn prune_evicted_in(
        &mut self,
        directory: &mut Directory,
        engagement: &super::telemetry::DriveEngagement,
    ) {
        if self.landed_prefetches.is_empty() {
            directory.clear_evicted();
            return;
        }
        let carryover_cal = &mut self.carryover_cal;
        match directory.take_evicted() {
            Some(evicted) => {
                for staged in evicted {
                    #[cfg(test)]
                    PREFETCH_PRUNE_VISITS.with(|c| c.set(c.get() + 1));
                    if !self.landed_prefetches.contains_key(&staged) {
                        continue;
                    }
                    let (layer, expert) = staged;
                    let still_present =
                        directory.held(layer, expert).is_some() || directory.located(layer, expert) != Located::Lacked;
                    if !still_present {
                        if let Some(lp) = self.landed_prefetches.remove(&staged) {
                            if lp.carryover {
                                engagement.record_carryover_wasted();
                                carryover_cal.observe(lp.predicted_p, false);
                            }
                        }
                    }
                }
            }
            None => {
                self.landed_prefetches.retain(|&(layer, expert), lp| {
                    #[cfg(test)]
                    PREFETCH_PRUNE_VISITS.with(|c| c.set(c.get() + 1));
                    let still_present =
                        directory.held(layer, expert).is_some() || directory.located(layer, expert) != Located::Lacked;
                    if !still_present && lp.carryover {
                        engagement.record_carryover_wasted();
                        carryover_cal.observe(lp.predicted_p, false);
                    }
                    still_present
                });
            }
        }
    }

    /// The low word of the last step `layer`'s front ring was read for.
    #[cfg(test)]
    pub(super) fn front_read(&self, layer: usize) -> i32 {
        self.seen[layer]
    }

    /// Track request `naming`'s demand read `named` at `at`, its record
    /// claimed: its read's end lands it where its layer's bank places, on
    /// the device ([`DeviceLanding`]: appended to the layer's landing list,
    /// under the step's ownership, then answered) or else on the host
    /// (submitted to the executor, which converts and maps its record,
    /// records its end, then answers; one of the request's host `landings`,
    /// whose line it measures), or fails it. A request's reads are
    /// accounted apart, once ([`account`]).
    pub(super) fn demand(&mut self, core: &Core, named: Named, naming: Naming, at: Point, landings: &Arc<Landings>, shared: &Arc<Shared>) {
        let Named { expert, posting: Posting { ticket, join, tensor_bytes }, staged, grant, rows, answer } = named;
        let staged_key = (core.stack(naming.layer), expert);
        let (ended, urgency, tier) = (
            Ended::new_notifying(
                shared.events(),
                staged_key,
                self.completed.clone(),
                self.has_completed.clone(),
            ),
            Urgency::waited(),
            grant.record(),
        );
        let read_done = Arc::new(AtomicBool::new(false));
        let bytes = core.layers[naming.layer].expert_bytes();
        let remaining_bytes = Arc::new(std::sync::atomic::AtomicU64::new(bytes));
        let device = core.layers[naming.layer]
            .landing
            .as_ref()
            .map(|list| {
                Arc::new(DeviceLanding::new(
                    list.clone(),
                    at,
                    ended.clone(),
                    shared.landings.clone(),
                    shared.parks.kept(),
                ))
            });
        let (serving, end, done, rem, finished) = (
            shared.clone(),
            ended.clone(),
            read_done.clone(),
            remaining_bytes.clone(),
            self.reads_finished.clone(),
        );
        shared.telemetry.engagement().demand_read_started();
        match &device {
            Some(device) => {
                let device = device.clone();
                let tensor_leads = ticket.tensor_leads().to_vec();
                let (serving_t, rem_t, finished_t) = (serving.clone(), rem.clone(), finished.clone());
                join.claimed_per_tensor(move |tensor_idx, outcome| {
                    unpanicked(&outcome);
                    if let Some(&tb) = tensor_bytes.get(tensor_idx) {
                        subtract_remaining_bytes(&rem_t, tb);
                    }
                    // When on the layer's final in-flight demand read, wake
                    // `Residency::rings` as each tensor finishes so next-layer
                    // lookahead pipelines behind the tail tensor instead of
                    // waiting for `QD=0`.
                    if serving_t.telemetry.engagement().active_demand_reads() <= 1 {
                        finished_t.store(true, Ordering::Release);
                        serving_t.events().notify();
                    }
                });
                join.claimed(move |outcome, failed| {
                    let completed_bytes = if failed.is_empty() && matches!(outcome, Outcome::Read) {
                        bytes
                    } else {
                        bytes.saturating_sub(rem.load(Ordering::Acquire))
                    };
                    rem.store(0, Ordering::Release);
                    done.store(true, Ordering::Release);
                    finished.store(true, Ordering::Release);
                    serving.telemetry.engagement().demand_read_finished(completed_bytes);
                    if !read_named(&serving, naming, (&rows, &answer), &outcome, failed, &end) {
                        serving.events().notify();
                        return;
                    }
                    // Appended while the step owns its slot: a read ending
                    // after its step did appends nothing, its end not
                    // landed; one the list has moved past (the device past
                    // this step's launch) ends not landed and answers none.
                    match serving.steps.while_owned(naming.sequence, |_| device.append(grant, staged, &tensor_leads)) {
                        Some(true) => answer.publish(Some(tier)),
                        Some(false) => answer.publish(None),
                        None => end.set(false),
                    }
                    // Wake residency/requests now that the drive slot is free:
                    // `DeviceLanding::end` waits until the next layer parks, so
                    // without this notification lookahead reads cannot enter the
                    // idle compute window between layers on unified memory.
                    serving.events().notify();
                });
            }
            None => {
                let landing = core.landing_with_leads(grant, staged, ticket.tensor_leads());
                let tensor_count = landing.tensors.len();
                let group = core.layers[naming.layer].group;
                let gpu_repack = serving.transport.has_gpu_repack(naming.layer, group, naming.sequence);
                if gpu_repack {
                    // Direct raw-GGUF H2D + GPU `repack_weight` + full-duplex
                    // D2H HostTier warming path: publish raw pinned-staging
                    // regions to Phase B immediately upon NVMe read completion
                    // (`0.0 ms` CPU conversion wait, zero CPU core contention).
                    // `RawH2dHold::direct` retains a lazy `Urgency::waited()`
                    // CPU fallback ONLY if a rare VRAM `Overflow` occurs.
                    let raw_regions: Vec<crate::experts::landing::RawRegionSource> = landing
                        .tensors
                        .iter()
                        .map(|t| crate::experts::landing::RawRegionSource {
                            tensor: t.staging.tensor(t.staged),
                            lead: t.lead as u64,
                            bytes: t.bytes,
                        })
                        .collect();
                    let landings_fb = landings.clone();
                    let completed_fb = serving.clone();
                    let raw_hold = crate::experts::landing::RawH2dHold::direct(
                        landing.grant,
                        landing.tensors,
                        serving.landings.clone(),
                        serving.compute.clone(),
                        end.clone(),
                        move || {
                            landings_fb.ended(&completed_fb);
                        },
                    );
                    let (serving_t, rem_t, finished_t) = (serving.clone(), rem.clone(), finished.clone());
                    join.claimed_per_tensor(move |tensor_idx, outcome| {
                        unpanicked(&outcome);
                        if let Some(&tb) = tensor_bytes.get(tensor_idx) {
                            subtract_remaining_bytes(&rem_t, tb);
                        }
                        if serving_t.telemetry.engagement().active_demand_reads() <= 1 {
                            finished_t.store(true, Ordering::Release);
                            serving_t.events().notify();
                        }
                    });
                    let end_raw = end.clone();
                    let landings_raw = landings.clone();
                    let urgency_raw = urgency.clone();
                    join.claimed(move |outcome, failed| {
                        let completed_bytes = if failed.is_empty() && matches!(outcome, Outcome::Read) {
                            bytes
                        } else {
                            bytes.saturating_sub(rem.load(Ordering::Acquire))
                        };
                        rem.store(0, Ordering::Release);
                        done.store(true, Ordering::Release);
                        finished.store(true, Ordering::Release);
                        serving.telemetry.engagement().demand_read_finished(completed_bytes);
                        if failed.is_empty() {
                            serving.landings.read(naming.named.elapsed());
                            landings_raw.read(&serving);
                            let raw_entry = crate::experts::landing::RawFileEntry {
                                tier_record: tier as usize,
                                regions: raw_regions,
                                hold: Some(raw_hold),
                                urgency: urgency_raw,
                                ended: end_raw,
                            };
                            answer.publish_raw(tier, raw_entry);
                        } else {
                            drop(raw_hold);
                            if let Outcome::Failed(reason) = &outcome {
                                serving.steps.fail_request_rows(naming.sequence, naming.layer, &rows, reason.clone());
                            }
                            answer.publish(None);
                        }
                        serving.events().notify();
                    });
                } else {
                    let (landings, urgent) = (landings.clone(), urgency.clone());
                    let completed = serving.clone();
                    let answer_ok = answer.clone();
                    let landings_ok = landings.clone();
                    let pipelined = PipelinedLanding::new(
                        landing.grant,
                        tensor_count,
                        urgent,
                        serving.landings.clone(),
                        end,
                        move || {
                            answer_ok.publish(Some(tier));
                            landings_ok.ended(&completed);
                        },
                    );
                    let tensors: Arc<Mutex<Vec<Option<crate::experts::landing::LandingTensor>>>> =
                        Arc::new(Mutex::new(landing.tensors.into_iter().map(Some).collect()));
                    let (serving_t, rem_t, finished_t) = (serving.clone(), rem.clone(), finished.clone());
                    let pipelined_t = pipelined.clone();
                    join.claimed_per_tensor(move |tensor_idx, outcome| {
                        unpanicked(&outcome);
                        if let Some(&tb) = tensor_bytes.get(tensor_idx) {
                            subtract_remaining_bytes(&rem_t, tb);
                        }
                        let tensor = tensors
                            .lock()
                            .expect("pipelined landing tensors")
                            .get_mut(tensor_idx)
                            .and_then(Option::take);
                        let Some(tensor) = tensor else {
                            return;
                        };
                        if matches!(outcome, Outcome::Read) {
                            // SAFETY: `tensor_idx`'s NVMe read has ended, its
                            // staging record is not reused until `PipelinedLanding`
                            // sets `ended`, and its tier record is ready.
                            unsafe { pipelined_t.submit_tensor(tensor, &serving_t.compute) };
                        } else {
                            pipelined_t.fail_tensor();
                        }
                        if serving_t.telemetry.engagement().active_demand_reads() <= 1 {
                            finished_t.store(true, Ordering::Release);
                            serving_t.events().notify();
                        }
                    });
                    join.claimed(move |outcome, failed| {
                        let completed_bytes = if failed.is_empty() && matches!(outcome, Outcome::Read) {
                            bytes
                        } else {
                            bytes.saturating_sub(rem.load(Ordering::Acquire))
                        };
                        rem.store(0, Ordering::Release);
                        done.store(true, Ordering::Release);
                        finished.store(true, Ordering::Release);
                        serving.telemetry.engagement().demand_read_finished(completed_bytes);
                        if failed.is_empty() {
                            serving.landings.read(naming.named.elapsed());
                            landings.read(&serving);
                        } else {
                            if let Outcome::Failed(reason) = &outcome {
                                serving.steps.fail_request_rows(naming.sequence, naming.layer, &rows, reason.clone());
                            }
                            answer.publish(None);
                        }
                        serving.events().notify();
                    });
                }
            }
        }
        let need = Need::Due { ticket, read: naming.sequence, device };
        self.arrive(staged_key, Inbound { record: Some(staged), tier, bytes, need, ended, urgency, read_done, remaining_bytes, counted_hit: false, predicted_p: 0.0 });
    }

    /// The landing of `staged` in flight a request finds, by what read it:
    /// none where nothing lands it or its read failed (the request reads
    /// the expert anew once its end is learned).
    pub(super) fn reading(&self, staged: Staged) -> Option<Reading> {
        let inbound = self.inbound.get(&staged)?;
        if inbound.ended.get() == Some(false) {
            return None;
        }
        Some(match inbound.need {
            Need::Ahead { ahead: Ahead::Interest { issued, .. }, .. } => Reading::Predicted(issued),
            Need::Ahead { ahead: Ahead::Carryover { .. }, .. } => Reading::Carryover,
            Need::Due { .. } | Need::Ahead { ahead: Ahead::Cover, .. } => Reading::Unpredicted,
        })
    }

    /// Order the landing of `staged` in flight due: a step waits for it (a
    /// decode request's miss, the ledger's due class, [`Self::want`]; or a
    /// prompt group's pull, `Scratch::awaited`), so its read and its landing
    /// are at demand from now, its landing mapping the tier record the step
    /// is then served from. Nothing where staging lands none or its read
    /// failed. Parked from the step that first waits on it, repriced then
    /// alone: a hastened read orders before every read ahead, and never
    /// later than it was; a later wait finds it due already.
    pub(super) fn hasten(&self, staged: Staged) {
        let noted = |code: i64| seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("hasten"), 0, (staged.0 as i64, staged.1 as i64, code));
        let Some(inbound) = self.inbound.get(&staged) else {
            noted(-1);
            return;
        };
        if inbound.ended.get() == Some(false) {
            noted(-2);
            return;
        }
        noted(match inbound.need {
            Need::Due { .. } => 0,
            Need::Ahead { ahead: Ahead::Interest { source: Source::Ahead(_), .. }, .. } => 3,
            Need::Ahead { ahead: Ahead::Interest { source: Source::Token, .. }, .. } => 5,
            Need::Ahead { ahead: Ahead::Interest { .. }, .. } => 1,
            Need::Ahead { ahead: Ahead::Cover, .. } => 2,
            Need::Ahead { ahead: Ahead::Carryover { .. }, .. } => 4,
        });
        if !inbound.urgency.is_waited() {
            inbound.ticket().reprice(inbound.urgency.get().min(Want::now()));
            inbound.urgency.hasten();
        }
    }

    /// Step `at`'s exact rows requested `experts` of its layer absent: each
    /// is wanted now, certainly (`Source::Exact`), and any read ahead in
    /// flight for it is hastened to demand (`Self::hasten`), as is the
    /// cover's. The request reads an absent one itself (`Decode`). Certain
    /// and due, no read here is priced or scheduled through `derive`.
    pub(super) fn want(&mut self, core: &Core, ledger: &mut Ledger, shared: &Arc<Shared>, at: At, experts: &[usize]) {
        let (sequence, layer) = (at.point.sequence, at.point.layer);
        let stack = core.stack(layer);
        let next_visit = core.layers[layer].next_visit;
        let from_ord = next_visit.and_then(|_| self.stack_visits[stack].iter().position(|&v| v == layer));
        let max_rank = core.extents.selected.saturating_sub(1);
        ledger.reach(sequence, layer);
        let now = Instant::now();
        for (idx, &expert) in experts.iter().enumerate() {
            let staged = (stack, expert);
            let reading = matches!(self.read_state(core, staged), ReadState::Reading { .. });
            ledger.requested(layer, expert, reading);
            let name = Name { source: Source::Exact, when: When::Step(sequence), rank: 0, from: at, candidate: false, lineage: None };
            ledger.publish(layer, expert, name, now);
            if reading {
                self.hasten(staged);
            }
            // Cross-pass intra-token foresight: when this physical stack has a
            // subsequent visit later in the same step, emit a calibrated
            // `Source::CrossPass` interest for `next_visit` (exact logical
            // deadline) and protect the active expert from self-eviction in
            // `Reuse` until `next_visit` runs, using the learned ordered
            // visit-pair carry rate (`Pass 1 -> Pass 2`, `Pass 2 -> Pass 3`)
            // once observed.
            if let Some(next) = next_visit {
                let rank = idx.min(max_rank) as u8;
                let cross = Name {
                    source: Source::CrossPass,
                    when: When::Step(sequence),
                    rank,
                    from: at,
                    candidate: Self::candidate(core, staged),
                    lineage: None,
                };
                if let Some(p_ledger) = ledger.publish(next, expert, cross, now) {
                    let mut reuse = core.directory.reuse_now();
                    let p_eff = from_ord
                        .and_then(|ord| reuse.cross_pass_rate(stack, ord))
                        .unwrap_or(p_ledger);
                    reuse.set_intra_step(stack, expert, sequence, next, p_eff);
                }
            }
        }
        Self::spend(ledger, shared);
    }

    pub(super) fn pass(&mut self, core: &mut Core, ledger: &mut Ledger, shared: &Arc<Shared>, served: Option<(Step, usize)>) {
        self.sync_visit_counts(core);
        let steps = &shared.steps;
        let mut changed = Vec::new();
        for layer in 0..core.layers.len() {
            let (routed, file) = (ledger.routed(layer), &core.layers[layer].file);
            let passed = ledger.pass(layer, Instant::now(), |interest| {
                let step = interest.step();
                served.is_some_and(|(sequence, at)| (step, layer) <= (sequence, at))
                    || steps.ended(step)
                    || (routed >= step && !file.requested(step, 0))
            });
            changed.extend(passed.into_iter().map(|expert| (layer, expert)));
        }
        if self.has_shared_stacks {
            let mut reuse = core.directory.reuse_now();
            if let Some((sequence, at)) = served {
                let stack = core.stack(at);
                if self.stack_visits[stack].len() > 1 {
                    reuse.clear_intra_step(stack, sequence, at);
                }
            }
            reuse.expire_intra_step(|step| steps.ended(step));
        }
        if !changed.is_empty() {
            self.derive(core, ledger, shared, Some(changed.as_slice()));
        }
        // Cancel any unbegun carryover reads whose exact logical deadline
        // `(target_step, target_visit)` the device has already passed, freeing
        // staging for upcoming layers.
        for inbound in self.inbound.values_mut() {
            let Need::Ahead { ticket, ahead: Ahead::Carryover { target_step, target_visit } } = &mut inbound.need else {
                continue;
            };
            if *target_step == 0 || inbound.urgency.is_waited() || ticket.begun() || ticket.cancelled() {
                continue;
            }
            let passed = served.is_some_and(|(sequence, at)| (*target_step, *target_visit) <= (sequence, at))
                || steps.ended(*target_step);
            if passed {
                ticket.cancel();
            }
        }
    }

    /// Track `inbound`, the one landing of `staged`.
    fn arrive(&mut self, staged: Staged, inbound: Inbound) {
        if matches!(inbound.need, Need::Due { device: Some(_), .. }) {
            self.device_due.push(staged);
        }
        let previous = self.inbound.insert(staged, inbound);
        assert!(previous.is_none(), "expert {staged:?} lands twice at once");
    }

    /// Cancel the cover's reads no step waits for and that no read engine
    /// worker has begun: a resize or traffic hold waits only for the reads
    /// that run, never for the cover's queue. A cancelled read ends failed,
    /// freeing its staging record and its tier record, and the cover reads
    /// the expert again once nothing holds.
    pub(super) fn cancel_cover(&mut self) {
        for inbound in self.inbound.values_mut() {
            let Need::Ahead { ticket, ahead: Ahead::Cover | Ahead::Carryover { .. } } = &mut inbound.need else {
                continue;
            };
            if !inbound.urgency.is_waited() && !ticket.cancelled() {
                ticket.cancel();
            }
        }
        self.cancel_overflow_warms();
    }

    /// Cancel in-flight idle background warming targeting pageable `HostOverflow`
    /// as soon as a user step begins, so idle warming never competes with active
    /// decode/prefill NVMe or CPU conversion bandwidth.
    pub(super) fn cancel_overflow_warms(&mut self) {
        self.overflow_warms.retain_mut(|(ticket, done)| {
            if done.load(Ordering::Acquire) {
                return false;
            }
            if !ticket.cancelled() {
                ticket.cancel();
            }
            true
        });
    }

    /// Staging and what is in flight into it, for the exchange's watchdog.
    pub(super) fn describe(&self) -> String {
        let [mut hints, mut fronts, mut covers, mut carryover, mut due, mut running] = [0; 6];
        for inbound in self.inbound.values() {
            match inbound.need {
                Need::Due { .. } => due += 1,
                Need::Ahead { ahead: Ahead::Interest { source: Source::Ahead(_), .. }, .. } => fronts += 1,
                Need::Ahead { ahead: Ahead::Interest { .. }, .. } => hints += 1,
                Need::Ahead { ahead: Ahead::Cover, .. } => covers += 1,
                Need::Ahead { ahead: Ahead::Carryover { .. }, .. } => carryover += 1,
            }
            running += usize::from(inbound.ticket().running());
        }
        format!(
            "staging {} free of {}; inbound: hints {hints}, front {fronts}, covers {covers}, carryover {carryover}, due {due}; reads running for {running}",
            self.staging.free(),
            self.staging.records(),
        )
    }

    /// Number of drive reads or landings currently in flight (staging records held).
    pub(super) fn in_flight(&self) -> usize {
        self.staging.records().saturating_sub(self.staging.free())
    }

    /// Whether a read or its landing is outstanding: any staging record
    /// taken. Every read into staging holds its record from before it is
    /// submitted until its landing's end is learned, or, a read given up,
    /// until it ends: an expert inbound, a request's posted read before
    /// residency serves it, one waiting for tier records, or one discarded.
    /// Each record's freeing is an event of the load.
    pub(super) fn outstanding(&self) -> bool {
        self.in_flight() > 0 || !self.inbound.is_empty()
    }

    /// The device is at `progress`: the landings it converted before it have
    /// ended, as the next [`Self::settle`] learns.
    pub(super) fn past(&mut self, progress: Point) {
        self.past = self.past.max(progress);
    }

    /// How far the device is known to be.
    pub(super) fn reached(&self) -> Point {
        self.past
    }

    /// Settle the landings that ended: returns `(settled, newly_landed)` where
    /// `newly_landed` lists every `(layer, expert)` that just landed into
    /// Tier 1 (used for Path 1 -> Path 0 pipeline chain-through to `LinkMover`).
    /// Runs in `O(completions + device_due)` — zero `inbound` scan on empty wakes.
    pub(super) fn settle(&mut self, directory: &mut Directory, ledger: &mut Ledger, shared: &Shared) -> (bool, Vec<Staged>) {
        self.settle_in(directory, ledger, shared.telemetry.engagement())
    }

    fn settle_in(
        &mut self,
        directory: &mut Directory,
        ledger: &mut Ledger,
        engagement: &super::telemetry::DriveEngagement,
    ) -> (bool, Vec<Staged>) {
        let mut freed = false;
        if !self.device_due.is_empty() {
            let past = self.past;
            let staging = &self.staging;
            let inbound_map = &mut self.inbound;
            self.device_due.retain(|&staged| {
                #[cfg(test)]
                PREFETCH_SETTLE_VISITS.with(|c| c.set(c.get() + 1));
                let Some(inbound) = inbound_map.get_mut(&staged) else {
                    return false;
                };
                if let Need::Due { device: Some(device), .. } = &inbound.need {
                    if inbound.record.is_some() && device.converted(past) {
                        staging.release(inbound.record.take().expect("checked above"));
                        freed = true;
                    }
                    device.end(past);
                }
                inbound.ended.get().is_none()
            });
        }
        if !self.has_completed.swap(false, Ordering::AcqRel) {
            return (freed, Vec::new());
        }
        let batch = std::mem::take(&mut *self.completed.lock().expect("completed landings queue"));
        let mut ended = Vec::with_capacity(batch.len());
        for staged in batch {
            #[cfg(test)]
            PREFETCH_SETTLE_VISITS.with(|c| c.set(c.get() + 1));
            let Some(inbound) = self.inbound.remove(&staged) else {
                continue;
            };
            let Some(landed) = inbound.ended.get() else {
                unreachable!("staged {staged:?} was pushed to completed before Ended::set");
            };
            let is_cover = matches!(inbound.need, Need::Ahead { ahead: Ahead::Cover, .. });
            let prefetch_kind = match &inbound.need {
                Need::Ahead { ahead: Ahead::Interest { .. }, .. } => Some((false, false)),
                Need::Ahead { ticket, ahead: Ahead::Carryover { .. } } => Some((true, ticket.begun())),
                Need::Due { .. } | Need::Ahead { ahead: Ahead::Cover, .. } => None,
            };
            ended.push((inbound.record, staged, inbound.tier, inbound.read(), landed, is_cover, inbound.bytes, inbound.counted_hit, inbound.predicted_p, prefetch_kind));
        }
        let settled = freed || !ended.is_empty();
        let mut newly_landed = Vec::new();
        for (record, staged, tier, read, landed, is_cover, bytes, counted_hit, predicted_p, prefetch_kind) in ended {
            if landed {
                newly_landed.push(staged);
            }
            if let Some((carryover, begun)) = prefetch_kind {
                if landed && !counted_hit {
                    self.landed_prefetches.insert(staged, LandedPrefetch { bytes, carryover, predicted_p });
                } else if !landed && begun && !counted_hit && carryover {
                    engagement.record_carryover_wasted();
                    self.carryover_cal.observe(predicted_p, false);
                }
            }
            self.ended(directory, ledger, record, staged, tier, read, landed, is_cover);
        }
        (settled, newly_landed)
    }

    /// A landing of `staged` from staging record `record` (none, freed
    /// already) into tier record `tier`, read at step `read` (none for the
    /// cover's), ended: landed or not. Cover landings (`is_cover == true`) run
    /// while idle / off the decode token clock and therefore do not count a
    /// decode turnover move on `Time` (`Directory::landed_prompt`), preventing
    /// thousands of zero-token warmup landings from collapsing `τ_1`.
    #[allow(clippy::too_many_arguments)]
    fn ended(
        &mut self,
        directory: &mut Directory,
        ledger: &mut Ledger,
        record: Option<u32>,
        staged: Staged,
        tier: u32,
        read: Option<Step>,
        landed: bool,
        is_cover: bool,
    ) {
        let (stack, expert) = staged;
        match landed {
            true => {
                if is_cover {
                    directory.landed_prompt(stack, HostRecord(tier), expert, read);
                } else {
                    directory.landed(stack, HostRecord(tier), expert, read);
                }
                let now = Instant::now();
                for &visit in &self.stack_visits[stack] {
                    ledger.landed(visit, expert, now);
                }
            }
            false => directory.unlanded(stack, HostRecord(tier)),
        }
        if let Some(record) = record {
            self.staging.release(record);
        }
    }

    /// Read changed rings (before `Residency::learn` drains `Told`).
    /// Does not advance `self.seen`: `resolve_rings` updates `self.seen` once
    /// `Told` has been drained and the rings are actually resolved.
    pub(super) fn read_rings_raw(&self, core: &Core, shared: &Shared) -> Vec<RingRead> {
        self.read_rings(core, shared)
    }

    /// Resolve each live ring's step and device progress point after
    /// `Residency::learn` has drained `Told`.
    pub(super) fn resolve_rings(&mut self, core: &Core, ledger: &mut Ledger, shared: &Shared, read: Vec<RingRead>, told: bool) -> RingsRead {
        let any = !read.is_empty();
        let (named, latest) = self.name(core, ledger, shared, read);
        RingsRead { named, latest, any, told }
    }

    /// Admit `named` from `resolve_rings` into `ledger` and run `pass` while
    /// traffic is held or a resize is pending/waiting, without issuing any new
    /// speculative Drive reads.
    pub(super) fn finish_rings_paused(
        &mut self,
        core: &mut Core,
        ledger: &mut Ledger,
        shared: &Arc<Shared>,
        RingsRead { named, any, told, .. }: RingsRead,
        served: &[Step],
    ) {
        for (target, names) in named {
            self.admit(core, ledger, shared, target, names, served);
        }
        if any || told {
            self.pass(core, ledger, shared, None);
        }
    }

    /// Admit `named` from `resolve_rings` into `ledger`, and derive Drive reads
    /// whenever rings arrived, events were told, or capacity freed.
    pub(super) fn finish_rings(
        &mut self,
        core: &mut Core,
        ledger: &mut Ledger,
        shared: &Arc<Shared>,
        RingsRead { named, any, told, .. }: RingsRead,
        freed: bool,
        served: &[Step],
    ) -> bool {
        for (target, names) in named {
            self.admit(core, ledger, shared, target, names, served);
        }
        if any || told || freed {
            if !core.directory.keeps_every_expert() {
                self.drive(core, ledger, shared);
            } else {
                self.pass(core, ledger, shared, None);
            }
            true
        } else {
            false
        }
    }

    /// Whether `streamed.front[layer]` is quiescent for `sequence` on a
    /// boundary-parked backend (`parks.kept()`, e.g. Vulkan/RADV where shader
    /// barriers have device scope only and cross-cache-line writes to host
    /// memory are guaranteed coherent only after `DecodeFront` finishes its
    /// pipeline/submission boundary):
    /// 1. `DecodeFront(layer, sequence)` has completed its visibility boundary
    ///    (`sequence <= parks.decode_front_visible(layer)`), AND
    /// 2. No newer step `> sequence` can yet have entered `DecodeFront(layer)`
    ///    to overwrite the single-slot front ring concurrently: either
    ///    `sequence` is the latest begun step, or (on the single FIFO compute
    ///    queue, where each layer's gate opens strictly AFTER
    ///    `decode_front_visible` advances) no newer step has completed the
    ///    nearest earlier non-whole same-domain layer (or, for the first
    ///    non-whole layer, `sequence` has not yet completed the last non-whole
    ///    same-domain layer).
    fn front_ring_quiescent(core: &Core, shared: &Shared, layer: usize, sequence: Step) -> bool {
        if sequence > shared.parks.decode_front_visible(layer) {
            return false;
        }
        if shared.steps.latest(sequence) {
            return true;
        }
        let draft = core.layers[layer].draft;
        let active = |other: usize| {
            core.layers[other].draft == draft && !core.directory.group_whole(core.layers[other].group)
        };
        if let Some(prev) = (0..layer).rev().find(|&other| active(other)) {
            shared.parks.decode_front_visible(prev) <= sequence
        } else if let Some(later) = ((layer + 1)..core.layers.len()).rev().find(|&other| active(other)) {
            shared.parks.decode_front_visible(later) < sequence
        } else {
            false
        }
    }

    /// Each layer's front ring that changed since it was read.
    /// On boundary-parked backends (`parks.kept()`, Vulkan), only quiescent
    /// rings whose `DecodeFront` completion boundary is visible and not being
    /// overwritten by a subsequent step are read.
    fn read_rings(&self, core: &Core, shared: &Shared) -> Vec<RingRead> {
        let words = core.extents.words;
        let boundary_parked = shared.parks.kept();
        let mut read = Vec::new();
        for (layer, streamed) in core.layers.iter().enumerate() {
            if boundary_parked {
                let visible = shared.parks.decode_front_visible(layer);
                if visible == 0 || super::steps::low_word(visible) == self.seen[layer] {
                    continue;
                }
                if !Self::front_ring_quiescent(core, shared, layer, visible) {
                    continue;
                }
            }
            if let Some((low, guesses, entries)) = ring_entries(&streamed.front, 0, self.seen[layer], words.choices) {
                if boundary_parked
                    && !shared
                        .steps
                        .of_low_word(low)
                        .is_some_and(|sequence| Self::front_ring_quiescent(core, shared, layer, sequence))
                {
                    continue;
                }
                read.push(RingRead { layer, low, guesses, entries });
            }
        }
        read
    }

    /// The names the rings `read` make, by the layer each names, of the steps
    /// not ended: a ring of a step that ended is skipped, and the layers its
    /// route showed done are the ledger's to know ([`Ledger::route_seen`]).
    fn name(&mut self, core: &Core, ledger: &mut Ledger, shared: &Shared, read: Vec<RingRead>) -> (Vec<(usize, Vec<RingName>)>, Option<Point>) {
        let (experts, selected) = (|layer: usize| core.layers[layer].experts, core.extents.selected);
        // Each entry's expert, rank and row checked: a ring of another shape
        // is the device's broken invariant.
        let checked = |target: usize, (expert, rank, row): (i32, i32, i32)| {
            let expert = usize::try_from(expert).ok().filter(|&expert| expert < experts(target)).unwrap_or_else(|| panic!("a ring names expert {expert}"));
            let rank = u8::try_from(rank).ok().filter(|&rank| usize::from(rank) < selected).unwrap_or_else(|| panic!("a ring names choice rank {rank}"));
            let row = usize::try_from(row).unwrap_or_else(|_| panic!("a ring names row {row}"));
            (expert, rank, row)
        };
        let mut named = Vec::new();
        let mut latest: Option<Point> = None;
        let layers = core.layers.len();
        for RingRead { layer, low, guesses, entries } in read {
            self.seen[layer] = low;
            let Some(from) = shared.steps.at_low_word(low, layer, layers) else {
                continue;
            };
            latest = Some(latest.map_or(from.point, |prev| prev.max(from.point)));
            let sequence = from.point.sequence;
            // Published once the route's request was.
            ledger.route_seen(sequence, layer);
            // A front row that ran on no guess names nothing.
            let names = entries
                .into_iter()
                .filter_map(|entry| {
                    let (expert, rank, row) = checked(layer, entry);
                    let Origin::Ahead { row: ahead, when, lineage } = ledger.row(sequence, row, guesses)? else {
                        panic!("step {sequence}'s front ring at layer {layer} names row {row}, which is no ahead row");
                    };
                    assert!(!ahead.acceptable(), "step {sequence}'s front ring at layer {layer} names row {row}, an acceptable row");
                    let name = Name { source: Source::Ahead(ahead), when, rank, from, candidate: false, lineage: Some(lineage) };
                    Some(RingName { expert, name })
                })
                .collect::<Vec<_>>();
            // This pass's front rows guess every position its
            // request's earlier passes named here, anew: theirs at
            // this layer give way ([`Ledger::supersede`]).
            let requests = names.iter().filter_map(|name| name.name.lineage.map(|lineage| lineage.request)).collect::<BTreeSet<_>>();
            for request in requests {
                ledger.supersede(layer, request, sequence);
            }
            named.push((layer, names));
        }
        (named, latest)
    }

    /// Whether `staged` is a read ahead's candidate: an expert absent from
    /// VRAM that either lives only in the file (`Located::Lacked`) or, on a
    /// 100%-RAM link-only bank (`keeps_every_expert() && !all_groups_whole()`),
    /// lives in `HostTier` and is eligible for Path 0 `LinkMover` staging.
    fn candidate(core: &Core, staged: Staged) -> bool {
        let (layer, expert) = staged;
        if !core.owns_stack_expert(layer, expert) {
            return false;
        }
        if core.directory.held(layer, expert).is_some() {
            return false;
        }
        if core.directory.keeps_every_expert() && !core.directory.all_groups_whole() {
            return true;
        }
        core.directory.located(layer, expert) == Located::Lacked
    }

    /// Publish a ring's `names` of `target` to the ledger, each a candidate
    /// where its expert lives only in the file ([`Self::candidate`]), the
    /// held ones too, each with the probability the ranking carries its
    /// expert to its step should its guess fall (`Reuse::carried`), which
    /// prices a name of a later pass than its own past its stand rate. A
    /// name for a step that ended, or whose request
    /// at `target` was noticed (`served`: it names a layer the device has
    /// passed), is dropped, and one a ring repeats is published once. Each
    /// candidate an exact row's hint newly published counts with its step,
    /// with whether its probability reached the read-ahead break-even
    /// (`Telemetry::hints_named`).
    fn admit(&mut self, core: &Core, ledger: &mut Ledger, shared: &Arc<Shared>, target: usize, names: Vec<RingName>, served: &[Step]) {
        let recording = seismic_io::timeline::recording();
        let note = |fate: Fate, expert: usize, name: &Name| {
            if recording {
                fate.note(name.from.point.sequence, target, name.source, (expert, name.rank), 0);
            }
        };
        let mut seen = HashSet::new();
        let now = Instant::now();
        for RingName { expert, name } in names {
            if let When::Step(step) = name.when {
                if served[target] >= step || shared.steps.ended(step) {
                    note(Fate::Passed, expert, &name);
                    continue;
                }
            }
            let request = name.lineage.map(|lineage| lineage.request);
            let wanted = match name.when {
                When::Step(step) => (step, None),
                When::Pass { request, pass, .. } => (0, Some((request, pass))),
            };
            if !seen.insert((expert, name.source, request, wanted)) {
                note(Fate::Repeated, expert, &name);
                continue;
            }
            let candidate = Self::candidate(core, (core.stack(target), expert));
            if !candidate {
                note(Fate::Held, expert, &name);
            }
            ledger.reach(name.from.point.sequence, name.from.point.layer);
            ledger.publish(target, expert, Name { candidate, ..name }, now);
        }
    }

    /// What a read ahead leaves free for demand, the one rule of staging
    /// room: staging records beyond those a request takes for its own, and
    /// the ready tier records beyond what its group's reserve holds past
    /// the reads ahead's staging, which this names (none where the reserve
    /// is the reads ahead's alone, a load's: a request reclaims a kept
    /// record at its park where none is ready); a read
    /// ahead's landing then displaces the tier's least reused as the tier
    /// refills its reserve. The cover leaves the requests' staging and no
    /// tier records (none named), whatever the reads ahead hold.
    fn reserve(&self, core: &Core, cover: bool) -> (usize, Option<usize>) {
        let request = core.extents.demand;
        match cover {
            true => (request, None),
            false => (request, Some(self.staging.records().saturating_sub(request))),
        }
    }

    /// Mark routes and ended steps past, then derive every read from the
    /// ledger, the soonest wanted first ([`Self::derive`]), and fill any idle
    /// drive window (MTP `DraftWindow` or in-step slack between `routed_land`
    /// parks) with victim-admitted carryover prefetches
    /// ([`Self::prefetch_carryover`]). True when any was read.
    pub(super) fn drive(&mut self, core: &mut Core, ledger: &mut Ledger, shared: &Arc<Shared>) -> bool {
        self.pass(core, ledger, shared, None);
        let mut read = self.derive(core, ledger, shared, None);
        read |= self.prefetch_carryover(core, ledger, shared);
        read
    }

    /// Where `staged`'s read stands, as the ledger is told it: read ahead
    /// (the cover's among them), queued or begun; read by a request, or
    /// landing (a posted read the look made, or a landing of the
    /// conveyor's); absent, living only in the file; or held.
    fn read_state(&self, core: &Core, staged: Staged) -> ReadState {
        match self.inbound.get(&staged) {
            Some(Inbound { need: Need::Ahead { ticket, .. }, .. }) => ReadState::Reading { begun: ticket.begun() },
            Some(Inbound { need: Need::Due { .. }, .. }) => ReadState::Landing,
            None if Self::candidate(core, staged) => ReadState::Absent,
            None if core.directory.located(staged.0, staged.1) == Located::Landing => ReadState::Landing,
            None => ReadState::Held,
        }
    }

    /// Unfinished drive bytes of every inbound read currently occupying the
    /// shared drive: every active demand read (`Need::Due`), plus every
    /// already-begun active ahead read or unbegun, uncancelled ahead read
    /// outside `seen` (partial `derive` from `pass`), across all layers.
    /// Collect `(total_bytes, remaining_bytes)` for every unfinished inbound
    /// read that occupies the drive. When `exclude_unbegun_seen` is `Some(seen)`
    /// (during `derive`), unbegun non-cancelled `Ahead` reads in `seen` are
    /// excluded because `schedule_for_path` evaluates `tier == 0` first and
    /// consumes their `measured_read_seconds` in `Admitting::admits`.
    fn drive_queued_spans(&self, exclude_unbegun_seen: Option<&HashSet<Staged>>) -> Vec<(u64, u64)> {
        self.inbound
            .iter()
            .filter_map(|(staged, inbound)| {
                if inbound.read_done.load(Ordering::Acquire) {
                    return None;
                }
                let counts = match &inbound.need {
                    Need::Due { .. } => true,
                    Need::Ahead { ticket, .. } => match exclude_unbegun_seen {
                        Some(seen) => ticket.begun() || (!ticket.cancelled() && !seen.contains(staged)),
                        None => !ticket.cancelled(),
                    },
                };
                if !counts {
                    return None;
                }
                let rem = inbound.remaining_bytes.load(Ordering::Acquire);
                (rem > 0).then_some((inbound.bytes, rem))
            })
            .collect()
    }

    /// Remaining physical drive service (in seconds) across all unfinished
    /// inbound reads (demand, `Interest`, `Cover`, `Carryover`), priced by the
    /// exact same `ReadPrice::remaining_read_seconds` law used when admitting
    /// new reads.
    fn queued_drive_service(&self, price: &super::telemetry::ReadPrice, exclude_unbegun_seen: Option<&HashSet<Staged>>) -> f64 {
        self.drive_queued_spans(exclude_unbegun_seen)
            .into_iter()
            .map(|(total, rem)| price.remaining_read_seconds(total, rem))
            .sum()
    }

    #[cfg(test)]
    fn drive_queued_bytes(&self, seen: &HashSet<Staged>) -> Vec<u64> {
        self.inbound
            .iter()
            .filter_map(|(staged, inbound)| {
                if inbound.read_done.load(Ordering::Acquire) {
                    return None;
                }
                let counts = match &inbound.need {
                    Need::Due { .. } => true,
                    Need::Ahead { ticket, .. } => ticket.begun() || (!ticket.cancelled() && !seen.contains(staged)),
                };
                if !counts {
                    return None;
                }
                let rem = inbound.remaining_bytes.load(Ordering::Acquire);
                (rem > 0).then_some(rem)
            })
            .collect()
    }

    /// Current active `(step, layer)` in the running decode/verify pass,
    /// combining `self.past`, `ledger.reached()`, and `ledger.latest_active_step()`.
    fn active_point(&self, ledger: &Ledger) -> (Step, usize) {
        let (reached_step, reached_layer) = ledger.reached();
        let (step, current_layer) = if (self.past.sequence, self.past.layer) > (reached_step, reached_layer) {
            (self.past.sequence, self.past.layer)
        } else {
            (reached_step, reached_layer)
        };
        match ledger.latest_active_step() {
            Some(active) if active > step => (active, 0),
            _ => (step, current_layer),
        }
    }

    /// Derive the reads of `only`'s experts, or of every expert the ledger
    /// wants (`Ledger::wanted`), and of those a told event changed
    /// (`Ledger::take_owed`): each one's read state is told the ledger,
    /// which acts on its aggregate ([`Ledger::act`]) and orders the acts
    /// (`Ledger::schedule`, the soonest wanted first); then each read is
    /// cancelled, hastened to demand, repriced or issued in that order,
    /// each read leaving what demand needs ([`Self::reserve`]). Where the
    /// staging falls short the names left stay in the ledger, read as it
    /// frees. A certain interest's read of an absent expert is its
    /// request's own (`Decode`), which answers its choices and fails its
    /// rows should it fail; the cover's is the ledger's only to hasten. A
    /// due read is never priced, so deriving the reads requests find due
    /// reads nothing under telemetry's lock ([`Priced`]). True when any was
    /// read.
    /// Test-only direct entrypoint to [`Self::derive`].
    #[cfg(test)]
    pub(super) fn derive_for_test(&mut self, core: &mut Core, ledger: &mut Ledger, shared: &Arc<Shared>, only: Option<&[Staged]>) -> bool {
        self.derive(core, ledger, shared, only)
    }

    /// Test-only check for whether `staged` currently has an inbound ticket.
    #[cfg(test)]
    pub(super) fn has_inbound(&self, staged: Staged) -> bool {
        self.inbound.contains_key(&staged)
    }

    fn derive(&mut self, core: &mut Core, ledger: &mut Ledger, shared: &Arc<Shared>, only: Option<&[Staged]>) -> bool {
        let reserve = self.reserve(core, false);
        let price = Priced::new(&shared.telemetry);
        let owed = if only.is_none() { ledger.take_owed() } else { Vec::new() };
        let mut experts = match only {
            Some(only) => only.to_vec(),
            None => ledger.wanted(),
        };
        experts.extend(owed);
        let mut seen = HashSet::new();
        experts.retain(|&staged| seen.insert(staged));
        let draft_idle = ledger.draft_window_remaining(Instant::now());
        let inter_layer_idle = if shared.telemetry.engagement().active_reads() == 0 {
            shared.telemetry.engagement().c_layer_tail()
        } else {
            0.0
        };
        // During active decode bursts (`draft_idle == 0.0`), only open
        // `drive_idle_fraction` when the drive is not already the binding
        // resource (`!price.get().drive_binds()`), regardless of `Placer::Tier`
        // vs `Placer::Bank`. When the drive binds, residual `1 - drive_busy` is
        // inter-pass gap rather than active-burst headroom.
        // During `DraftWindow` (`draft_idle > 0.0`), `draft_idle` already supplies
        // the exact idle window, so keep `drive_idle_fraction = 0.0` to avoid
        // double-counting.
        let drive_idle_fraction = if draft_idle <= 0.0 {
            active_burst_drive_idle_fraction(
                price.get().drive_binds(),
                shared.telemetry.engagement().request_drive_idle_fraction(),
            )
        } else {
            0.0
        };
        let (_, current_layer) = self.active_point(ledger);
        let layers = core.layers.len();
        let remaining_layers = layers.saturating_sub(current_layer.saturating_add(1)).max(1);
        let seen_stacks: HashSet<Staged> = seen.iter().map(|&(layer, expert)| (core.stack(layer), expert)).collect();
        let queued_spans = self.drive_queued_spans(Some(&seen_stacks));
        let build_budget = |price: &super::telemetry::ReadPrice| {
            let queued_secs: f64 = queued_spans
                .iter()
                .map(|&(total, rem)| price.remaining_read_seconds(total, rem))
                .sum();
            DriveBudget::for_derive(
                price,
                layers,
                remaining_layers,
                queued_secs,
                draft_idle,
                inter_layer_idle,
                drive_idle_fraction,
            )
        };
        let scheduled = {
            let core: &Core = core;
            let budget = std::cell::Cell::new(None);
            // Each read's standing, taken before the ledger decides on it.
            let states = experts
                .iter()
                .map(|&(layer, expert)| ((layer, expert), self.read_state(core, (core.stack(layer), expert))))
                .collect::<HashMap<_, _>>();
            let read = |layer, expert| states[&(layer, expert)];
            ledger.schedule_for_path(
                magnitude_cost_model::PathKind::Drive,
                experts,
                read,
                |layer| Admitting {
                    priced: &price,
                    bytes: core.layers[layer].expert_bytes(),
                    budget: &budget,
                    build_budget: &build_budget,
                },
            )
        };
        let wanted = |class: Class| match class {
            Class::Due => Want::now(),
            // Ordered on its link as the ledger orders it: by the step
            // that wants it, the soonest first, then its probability of
            // use ("Order and depth").
            Class::Expected { step, p } => Want::expected(step, p),
        };
        let in_draft = ledger.in_draft_window();
        let (mut read, mut staging_full) = (false, false);
        // Phase 1: apply all cancellations, reprices, and keeps before building
        // the issue budget, so `issue_budget` measures actual all-unfinished
        // drive service (`queued_drive_service(p, None)`) — excluding newly
        // cancelled tickets and including every retained unbegun read.
        let mut to_issue = Vec::new();
        for item in scheduled {
            let stack = core.stack(item.layer);
            let staged = (stack, item.expert);
            match item.act {
                Act::Keep | Act::Issue(Class::Due) => {}
                Act::Reprice(Class::Due) => self.hasten(staged),
                // A read ahead takes its want's price; the cover's and
                // carryover's, undated, are only hastened by a want of their
                // expert.
                Act::Reprice(class) => {
                    if let Some(Inbound { need: Need::Ahead { ticket, ahead }, urgency, .. }) = self.inbound.get(&staged) {
                        if !urgency.is_waited() && !ticket.cancelled() {
                            let want = match ahead {
                                Ahead::Interest { .. } => wanted(class),
                                Ahead::Cover | Ahead::Carryover { .. } => urgency.get().min(wanted(class)),
                            };
                            ticket.reprice(want);
                            urgency.set(want);
                        }
                    }
                }
                Act::Cancel => {
                    if let Some(Inbound { need: Need::Ahead { ticket, ahead: Ahead::Interest { .. } }, urgency, .. }) = self.inbound.get_mut(&staged) {
                        if !urgency.is_waited() && !ticket.begun() && !ticket.cancelled() {
                            ticket.cancel();
                            ledger.cancelled(item.layer, item.expert);
                        }
                    }
                }
                Act::Issue(class) => {
                    to_issue.push((item.layer, item.expert, staged, class, item.leading));
                }
            }
        }
        // Phase 2: build the issue budget once from actual all-unfinished
        // drive service (after Phase 1 cancellations/reprices) and debit each
        // newly admitted read once on success.
        let mut issue_budget: Option<DriveBudget> = None;
        for (layer, expert, staged, class, leading) in to_issue {
            if staging_full {
                continue;
            }
            let p = price.get();
            let layer_bytes = core.layers[layer].expert_bytes();
            if !in_draft && !p.binds() {
                let budget = p.prefetch_byte_budget();
                if budget > 0 && self.step_prefetch_bytes.saturating_add(layer_bytes) > budget {
                    continue;
                }
            }
            let t_read = p.measured_read_seconds(layer_bytes);
            let budget = issue_budget.get_or_insert_with(|| {
                let queued_secs = self.queued_drive_service(p, None);
                DriveBudget::for_derive(
                    p,
                    layers,
                    remaining_layers,
                    queued_secs,
                    draft_idle,
                    inter_layer_idle,
                    drive_idle_fraction,
                )
            });
            let budget_slack = budget.slack_for(t_read);
            let (claim, predicted_p) = match class {
                Class::Expected { step, p: raw_p } => {
                    let p_eff = raw_p.clamp(0.0, 1.0);
                    if budget.exhausted(t_read) || !p.admits_with_idle(p_eff, layer_bytes, budget_slack) {
                        continue;
                    }
                    let net_benefit = p.expected_saving_uses(p_eff, layer_bytes, budget_slack);
                    if !(net_benefit.is_finite() && net_benefit > 0.0) {
                        continue;
                    }
                    let path_cost = speculative_path_cost(p_eff, net_benefit, drive_contended(p));
                    (AheadClaim::Interest { step, p: p_eff, path_cost }, p_eff)
                }
                Class::Due => (AheadClaim::None, 0.0),
            };
            let interest = leading.expect("an expected read has a leading interest");
            let target_step = match class {
                Class::Expected { step, .. } => step,
                Class::Due => interest.from.point.sequence,
            };
            let ahead = Ahead::Interest { source: interest.source, issued: interest.from, target_step };
            match self.read_ahead(core, shared, staged, wanted(class), ahead, claim, predicted_p, reserve) {
                Ok(bytes) => {
                    if let Some(budget) = issue_budget.as_mut() {
                        budget.consume(p.measured_read_seconds(bytes));
                    }
                    if !in_draft {
                        self.step_prefetch_bytes = self.step_prefetch_bytes.saturating_add(bytes);
                    }
                    ledger.issued(layer, expert, &interest, bytes, Instant::now());
                    shared.telemetry.read_ahead(interest.source, interest.step(), (layer, expert), interest.from.point.layer, bytes);
                    read = true;
                    if seismic_io::timeline::recording() {
                        Fate::Read.note(interest.from.point.sequence, layer, interest.source, (expert, interest.rank), self.staging.free());
                    }
                }
                Err(Short::Refused | Short::Tier) => {}
                Err(Short::Staging) => staging_full = true,
            }
        }
        Self::spend(ledger, shared);
        read
    }

    fn prefetch_carryover(&mut self, core: &mut Core, ledger: &mut Ledger, shared: &Arc<Shared>) -> bool {
        if core.steps.prompt_running() {
            return false;
        }
        let reserve = self.reserve(core, false);
        let room = self.staging.free().saturating_sub(reserve.0);
        if room == 0 || core.layers.is_empty() {
            return false;
        }
        let price = Priced::new(&shared.telemetry);
        let now = Instant::now();
        let draft_idle = ledger.draft_window_remaining(now);
        if draft_idle > 0.0 {
            let p = price.get();
            // Executor-owned queue snapshot: sum remaining physical service of
            // ALL unfinished inbound reads (demand, Interest, Cover, Carryover)
            // using the exact same `remaining_read_seconds` law as admission.
            let queued_secs = self.queued_drive_service(p, None);
            let mut snapshot = magnitude_cost_model::PathQueueSnapshot::new(
                magnitude_cost_model::Seconds::non_negative(draft_idle),
                magnitude_cost_model::Seconds::non_negative(queued_secs),
            );
            if snapshot.free_slack().as_f64() <= 0.0 {
                return false;
            }
            // Rank by `p_next` descending (`layer_order = false`) so the finite
            // draft window always fetches the highest-probability experts first.
            let candidates = {
                let reuse = core.directory.reuse_now();
                reuse.next_step_candidates(room, false, |stack, expert| Self::candidate(core, (stack, expert)))
            };
            let mut read = false;
            for cand in candidates {
                if self.staging.free() <= reserve.0 {
                    break;
                }
                let bytes = core.layers[core.stack_rep(cand.layer)].expert_bytes();
                let t_read = p.measured_read_seconds(bytes);
                let slack_for_wire = snapshot.free_slack().as_f64();
                // During `DraftWindow` the GPU touches zero routed experts, so
                // `slack_for_wire` is genuinely idle drive time on every host.
                let cal_factor = self.carryover_cal.factor();
                let p_raw = cand.p_next.clamp(0.0, 1.0);
                let p_eff = self.carryover_cal.calibrate(p_raw);
                let net_benefit = p.expected_saving_uses(p_eff, bytes, slack_for_wire);
                if net_benefit <= 0.0 {
                    continue;
                }
                let path_cost = carryover_path_cost(p_eff, net_benefit);
                let target_visit = self.stack_visits[cand.layer][0];
                let want = Want::undated(p_eff);
                let claim = AheadClaim::Carryover {
                    net_benefit,
                    cal_factor,
                    path_cost,
                };
                match self.read_ahead(core, shared, (cand.layer, cand.expert), want, Ahead::Carryover { target_step: 0, target_visit }, claim, p_raw, reserve) {
                    Ok(_) => {
                        read = true;
                        snapshot.consume(magnitude_cost_model::Seconds::non_negative(t_read));
                        if t_read > 0.0 && snapshot.free_slack().as_f64() <= 0.0 {
                            break;
                        }
                    }
                    Err(Short::Staging) => break,
                    Err(Short::Tier | Short::Refused) => {}
                }
            }
            return read;
        }

        // Continuous full-burst & per-layer inter-park carryover: keep the
        // drive busy across any genuine idle window — either the remaining
        // non-drive pass window (when `!drive_binds()`) or the live per-layer
        // inter-park compute gap `c_layer_tail` when `active_reads == 0`
        // (including when `drive_binds()`, capped at 1 in-flight next-layer
        // read so `Want::now()` + `tau_hol` strictly preempt it).
        let (step, current_layer) = self.active_point(ledger);
        if step == 0 || shared.steps.ended(step) {
            return false;
        }
        let p = price.get();
        let drive_contended = drive_contended(p);
        let layers = core.layers.len();
        let ref_bytes = core.layers[current_layer.min(layers - 1)].expert_bytes();
        let knee_cap = active_carryover_max_inflight(core.table.source().knee(), ref_bytes);
        let active_reads = shared.telemetry.engagement().active_reads();
        let t_ref = p.measured_read_seconds(ref_bytes);
        // When the drive is completely idle (`active_reads == 0`), use the
        // measured inter-layer gap `c_layer_tail()`. When active demand reads
        // occupy the path (`active_reads > 0`), the drive is NOT idle — treat
        // `knee_cap.saturating_sub(active_reads)` strictly as a cap on
        // outstanding requests, never as fabricated idle seconds.
        let inter_layer_idle = if active_reads == 0 {
            shared.telemetry.engagement().c_layer_tail()
        } else {
            0.0
        };
        // Single-owner occupancy accounting: `active_reads` already counts
        // every posted (active or queued-but-unstarted) read until completion.
        // Only scan `inbound` for `inflight_carryovers` when the separate
        // contended fit bound applies.
        let inflight_carryovers = if drive_contended && inter_layer_idle > 0.0 {
            self.inflight_carryover_reads()
        } else {
            0
        };
        let remaining_slots = carryover_remaining_slots(
            knee_cap,
            active_reads,
            inflight_carryovers,
            drive_contended,
            inter_layer_idle,
            t_ref,
        );
        if remaining_slots == 0 {
            return false;
        }
        let mut issued = 0usize;
        let binds = p.binds();
        let mut remaining_budget = if binds {
            u64::MAX
        } else {
            let b = p.prefetch_byte_budget().saturating_sub(self.step_prefetch_bytes);
            if b == 0 {
                return false;
            }
            b
        };
        // Always include ALL unfinished inbound reads (demand, Interest, Cover,
        // Carryover) ONCE in `queued_secs` at the same physical service rate as
        // newly admitted reads (`remaining_read_seconds`), and enforce shared
        // remaining window slack unconditionally (regardless of `drive_binds`).
        let queued_secs = self.queued_drive_service(p, None);
        let mut budget = ActiveCarryoverBudget::new(p, layers, current_layer, queued_secs, inter_layer_idle);
        if budget.exhausted() {
            return false;
        }
        let mut candidates: Vec<(usize, usize, f64)> = {
            let reuse = core.directory.reuse_now();
            let stack_visits = &self.stack_visits;
            reuse
                .next_step_candidates(room, false, |stack, expert| {
                    // When the drive is idle between layers (`active_reads == 0`),
                    // prefer upcoming visits of the active burst (`visit > current_layer`,
                    // sorted earliest-deadline-first below) rather than restricting
                    // strictly to `L+1..L+2`, which often have 0 absent candidates
                    // when VRAM+HostTier already cover ~50% of experts.
                    (!drive_contended
                        || stack_visits[stack].iter().any(|&visit| visit > current_layer || is_interlayer_target(visit, current_layer, layers)))
                        && Self::candidate(core, (stack, expert))
                })
                .into_iter()
                .map(|c| (c.layer, c.expert, c.p_next))
                .collect()
        };
        // Earliest-deadline-first across the burst boundary: remaining visits
        // of burst B (`visit > current_layer`) first, then early visits of
        // burst B+1 (`visit <= current_layer`), each ascending by next visit,
        // tie-broken by calibrated `p_next` descending.
        {
            let stack_visits = &self.stack_visits;
            let deadline = |stack: usize| -> (bool, usize) {
                match stack_visits[stack].iter().copied().find(|&v| v > current_layer) {
                    Some(visit) => (false, visit),
                    None => (true, stack_visits[stack][0]),
                }
            };
            candidates.sort_unstable_by(|a, b| {
                deadline(a.0)
                    .cmp(&deadline(b.0))
                    .then_with(|| b.2.total_cmp(&a.2))
            });
        }
        let mut read = false;
        for (cand_layer, cand_expert, cand_p_next) in candidates {
            if self.staging.free() <= reserve.0 {
                break;
            }
            let bytes = core.layers[core.stack_rep(cand_layer)].expert_bytes();
            if !binds && bytes > remaining_budget {
                continue;
            }
            let t_read = p.measured_read_seconds(bytes);
            let Some(effective_slack) = budget.effective_slack(t_read) else {
                break;
            };
            let cal_factor = self.carryover_cal.factor();
            let p_raw = cand_p_next.clamp(0.0, 1.0);
            let p_eff = self.carryover_cal.calibrate(p_raw);
            let net_benefit = p.expected_saving_uses(p_eff, bytes, effective_slack);
            if net_benefit <= 0.0 {
                continue;
            }
            let path_cost = carryover_path_cost(p_eff, net_benefit);
            let (target_step, target_visit) = match self.stack_visits[cand_layer].iter().copied().find(|&v| v > current_layer) {
                Some(visit) => (step, visit),
                None => (step.saturating_add(1), self.stack_visits[cand_layer][0]),
            };
            let want = Want::undated(p_eff);
            let claim = AheadClaim::Carryover {
                net_benefit,
                cal_factor,
                path_cost,
            };
            match self.read_ahead(core, shared, (cand_layer, cand_expert), want, Ahead::Carryover { target_step, target_visit }, claim, p_raw, reserve) {
                Ok(bytes) => {
                    self.step_prefetch_bytes = self.step_prefetch_bytes.saturating_add(bytes);
                    remaining_budget = remaining_budget.saturating_sub(bytes);
                    budget.record_issued(t_read);
                    issued += 1;
                    read = true;
                    if issued >= remaining_slots || (!binds && remaining_budget == 0) || (t_read > 0.0 && budget.exhausted()) {
                        break;
                    }
                }
                Err(Short::Staging) => break,
                Err(Short::Tier | Short::Refused) => {}
            }
        }
        read
    }

    /// Number of active or queued (unfinished, uncancelled, non-waited)
    /// carryover reads currently tracked in `self.inbound`.
    fn inflight_carryover_reads(&self) -> usize {
        self.inbound
            .values()
            .filter(|inbound| {
                !inbound.read_done.load(Ordering::Acquire)
                    && !inbound.urgency.is_waited()
                    && matches!(
                        inbound.need,
                        Need::Ahead { ref ticket, ahead: Ahead::Carryover { .. } }
                        if !ticket.cancelled()
                    )
            })
            .count()
    }

    /// Hand telemetry the reads ahead's fates the ledger learned
    /// (`Ledger::take_spent`).
    pub(super) fn spend(ledger: &mut Ledger, shared: &Shared) {
        let spent = ledger.take_spent();
        if !spent.is_empty() {
            shared.telemetry.spent(&spent);
        }
    }

    /// Cover the host tier: where a group's tier has a record for every
    /// expert of its layers (`HostRecords::covers`), each expert it lacks
    /// that nothing carries (`Directory::cover_order`) is landed into a
    /// tier record and read into a staging record undated, behind every
    /// step's reads, as a hint's read lands, so a request that waits for
    /// one hastens its read. `carried` names the experts a prompt group's
    /// conveyor carries, which land through it (`Scratch::carries`): no
    /// expert is read twice. Where the tier cannot hold every expert there
    /// is no choice to make ahead of use, and nothing is read: it fills by
    /// its misses and the reads ahead.
    ///
    /// It reads into every staging record beyond the demand reserve, the
    /// hints' among them it shares with hints, which each pass admits
    /// before it covers, so a hint takes each record as it frees. By the
    /// read engine's law (`seismic_io`, "Order and depth") a due read
    /// waits for at most the bytes read ahead already in flight, however
    /// much less urgent work is queued, so the depth of its queue costs no
    /// step anything. It gates nothing in serving: no growth, bank move or
    /// step waits for it, and a miss that arrives first takes its own read.
    /// Only a measurement waits for its end ([`Self::covering`]), so no
    /// timed span shares the drive with it.
    pub(super) fn cover(&mut self, core: &mut Core, shared: &Arc<Shared>, idle: bool, carried: impl Fn(Staged) -> bool) {
        self.overflow_warms.retain(|(_, done)| !done.load(Ordering::Acquire));
        if !core.has_tier() {
            return;
        }
        let reserve = self.reserve(core, true);
        let keep = reserve.0;
        let room = self.staging.free().saturating_sub(keep);
        if room == 0 {
            return;
        }
        // 1. Full covering tiers (`tier.covers()`): always cover as before.
        for staged in core.directory.cover_order(room, &carried) {
            if self.staging.free() <= keep {
                break;
            }
            match self.read_ahead(core, shared, staged, Want::undated(0.), Ahead::Cover, AheadClaim::None, 0.0, reserve) {
                Ok(_) => {}
                Err(Short::Refused | Short::Tier) => {}
                Err(Short::Staging) => break,
            }
        }
        if !idle || !core.overflow.active() {
            return;
        }
        // 2. Pageable `HostOverflow`: when idle and `HostOverflow` holds
        //    remaining `HostRam` capacity beyond the driver's pinned aperture
        //    (e.g. Windows WDDM 50% `SharedSystemMemory`), warm lacked experts
        //    round-robin across layers directly into pageable RAM without
        //    consuming pinned `HostTier`'s empty prefill-seeding slots (#460, #377).
        let room = self.staging.free().saturating_sub(keep);
        if room > 0 {
            let overflow = &core.overflow;
            let warm_list = core.directory.overflow_idle_warm_order(
                room,
                |group| overflow.free_slots(group),
                |staged| {
                    let group = core.layers[core.stack_rep(staged.0)].group;
                    overflow.contains(staged) || overflow.is_warming(group, staged) || carried(staged)
                },
            );
            for (group, staged) in warm_list {
                if self.staging.free() <= keep {
                    break;
                }
                if !self.warm_into_overflow(core, shared, group, staged, keep) {
                    break;
                }
            }
        }
    }

    /// Idle-warm `staged` directly from NVMe into pageable `HostOverflow`
    /// without consuming a pinned `HostTier` record. Returns `false` if staging
    /// is exhausted.
    fn warm_into_overflow(
        &mut self,
        core: &Core,
        shared: &Arc<Shared>,
        group: usize,
        staged: Staged,
        keep: usize,
    ) -> bool {
        let (target, expert) = staged;
        let rep = core.stack_rep(target);
        let Some(tier_tensors) = core.groups[group].tier.as_ref() else {
            return true;
        };
        let Some(record) = self.staging.take_beyond_within(keep, core.table.staging_limit(rep)) else {
            return false;
        };
        if !core.overflow.claim_warm(group, staged) {
            self.staging.release(record);
            return true;
        }
        let reads = core.table.reads(rep, expert, record);
        match post(
            &core.table,
            reads,
            core.table.tensor_count(rep),
            Want::undated(0.),
            crate::experts::source::ReadAlignment::AllowAlignedLead,
        ) {
            Ok(Posting { ticket, join, .. }) => {
                let leads = ticket.tensor_leads();
                let specs: Vec<(crate::experts::source::Records, usize, u64, u64, crate::experts::landing::Conversion)> =
                    core.layers[rep]
                        .stored
                        .iter()
                        .zip(tier_tensors.iter())
                        .enumerate()
                        .map(|(idx, (stored, tt))| {
                            (
                                core.table.staging(stored.pool).clone(),
                                leads.get(idx).copied().unwrap_or(0),
                                stored.bytes(),
                                tt.records.bytes(),
                                tt.conversion,
                            )
                        })
                        .collect();
                let done = Arc::new(AtomicBool::new(false));
                let done_cb = done.clone();
                let staging_pool = self.staging.clone();
                let overflow = core.overflow.clone();
                let serving = shared.clone();
                let finished = self.reads_finished.clone();
                join.claimed(move |outcome, failed| {
                    unpanicked(&outcome);
                    let ok = failed.is_empty() && matches!(outcome, Outcome::Read);
                    let payload = if ok {
                        let mut tensors = Vec::with_capacity(specs.len());
                        for (records, lead, stored_bytes, resident_bytes, conversion) in &specs {
                            let held = records.hold(u64::from(record));
                            let stored_len = usize::try_from(*stored_bytes).expect("stored bytes fit usize");
                            let resident_len = usize::try_from(*resident_bytes).expect("resident bytes fit usize");
                            // SAFETY: `record` is exclusively held by this warm read until
                            // `staging_pool.release(record)` below.
                            let src = unsafe {
                                std::slice::from_raw_parts(held.address().as_ptr().add(*lead), stored_len)
                            };
                            let mut dst = vec![0u8; resident_len].into_boxed_slice();
                            conversion.convert_into(src, &mut dst);
                            tensors.push(dst);
                        }
                        Some(Arc::new(crate::experts::overflow::OverflowPayload { tensors }))
                    } else {
                        None
                    };
                    staging_pool.release(record);
                    overflow.finish_warm(group, staged, payload);
                    done_cb.store(true, Ordering::Release);
                    finished.store(true, Ordering::Release);
                    serving.events().notify();
                });
                self.overflow_warms.push((ticket, done));
                true
            }
            Err(_) => {
                core.overflow.finish_warm(group, staged, None);
                self.staging.release(record);
                true
            }
        }
    }

    /// Whether the cover still reads ([`Self::cover`]): a cover's read is
    /// inbound, or (when staging has room beyond the demand reserve) a tier
    /// that covers its experts lacks one (`Directory::cover_pending`).
    pub(super) fn covering(&self, core: &Core) -> bool {
        if !core.has_tier() {
            return false;
        }
        if self.inbound.values().any(|inbound| matches!(inbound.need, Need::Ahead { ahead: Ahead::Cover, .. })) {
            return true;
        }
        let keep = self.reserve(core, true).0;
        if self.staging.records() <= keep {
            return false;
        }
        core.directory.cover_pending_for(|group| {
            core.groups.get(group).is_some_and(|g| g.tier.is_some())
                && core.layers.iter().enumerate().any(|(layer_idx, layer)| {
                    layer.group == group && core.table.staging_limit(layer_idx) > 0
                })
        })
    }

    /// Read `staged` ahead, `ahead` saying for what: into a staging record
    /// wanted as `want`, of those free beyond `staging`, landing into a
    /// tier record of its group the tier takes for it leaving `tier` ready
    /// (`Directory::claim_landing`), tracked inbound, so a step that waits
    /// for it hastens its read and its landing to demand
    /// ([`Self::hasten`]), and the watcher learns its end
    /// ([`Self::settle`]). Its bytes, or what it fell short of.
    #[allow(clippy::too_many_arguments)]
    fn read_ahead(
        &mut self,
        core: &mut Core,
        shared: &Arc<Shared>,
        staged: Staged,
        want: Want,
        ahead: Ahead,
        claim_kind: AheadClaim,
        predicted_p: f64,
        (staging, ahead_staging): (usize, Option<usize>),
    ) -> Result<u64, Short> {
        let (target, expert) = staged;
        let rep = core.stack_rep(target);
        let group = core.layers[rep].group;
        if core.groups[group].tier.is_none() {
            return Err(Short::Tier);
        }
        let host = core.directory.host(group);
        let keep = match claim_kind {
            AheadClaim::Carryover { .. } => host.reserve(),
            AheadClaim::Interest { .. } if host.capacity() > 0 => host.reserve(),
            AheadClaim::Interest { .. } | AheadClaim::None => {
                ahead_staging.map_or(0, |ahead| host.reserve().saturating_sub(ahead))
            }
        };
        // Zero-SSD fast path: if already held in pageable `HostOverflow`,
        // restore directly into a claimed `HostTier` record with 0 SSD I/O and
        // 0 staging slot consumed (~35 µs).
        if let Some(payload) = core.overflow.peek(staged) {
            let claim = match claim_kind {
                AheadClaim::Interest { step, p, path_cost } => {
                    core.directory.claim_ahead(target, expert, keep, ahead.taking(), step, p, path_cost)
                }
                AheadClaim::Carryover { net_benefit, cal_factor, path_cost } => {
                    core.directory.claim_carryover(
                        target,
                        expert,
                        keep,
                        ahead.taking(),
                        net_benefit,
                        cal_factor,
                        path_cost,
                    )
                }
                AheadClaim::None => core.directory.claim_cover(target, expert, keep, ahead.taking()),
            };
            let Claim::Taken(grant) = claim else {
                return Err(Short::Tier);
            };
            let tier = grant.record();
            let tier_tensors = core.groups[group].tier.as_ref().expect("HostTier checked above");
            // SAFETY: `grant` exclusively owns `Host::Landing` record `tier`.
            if !unsafe { crate::experts::overflow::HostOverflow::try_copy_to_tier(&payload, tier_tensors, tier) } {
                core.directory.unlanded(target, HostRecord(tier));
                return Err(Short::Tier);
            }
            core.overflow.finish_restore(staged, payload.bytes());
            grant.map();
            if matches!(ahead, Ahead::Cover) {
                core.directory.landed_prompt(target, HostRecord(tier), expert, None);
            } else {
                let read = match ahead {
                    Ahead::Interest { target_step, .. } => Some(target_step),
                    Ahead::Cover | Ahead::Carryover { .. } => None,
                };
                core.directory.landed(target, HostRecord(tier), expert, read);
            }
            if matches!(ahead, Ahead::Carryover { .. } | Ahead::Interest { .. }) {
                self.landed_prefetches.insert(
                    staged,
                    LandedPrefetch {
                        bytes: 0,
                        carryover: matches!(ahead, Ahead::Carryover { .. }),
                        predicted_p,
                    },
                );
            }
            return Ok(0);
        }
        let Some(record) = self.staging.take_beyond_within(staging, core.table.staging_limit(rep)) else {
            return Err(Short::Staging);
        };
        let claim = match claim_kind {
            AheadClaim::Interest { step, p, path_cost } => {
                core.directory.claim_ahead(target, expert, keep, ahead.taking(), step, p, path_cost)
            }
            AheadClaim::Carryover { net_benefit, cal_factor, path_cost } => {
                core.directory.claim_carryover(
                    target,
                    expert,
                    keep,
                    ahead.taking(),
                    net_benefit,
                    cal_factor,
                    path_cost,
                )
            }
            AheadClaim::None => core.directory.claim_cover(target, expert, keep, ahead.taking()),
        };
        let Claim::Taken(grant) = claim else {
            self.staging.release(record);
            return Err(Short::Tier);
        };
        let tier = grant.record();
        let reads = core.table.reads(rep, expert, record);
        let bytes = reads.iter().map(crate::experts::source::Read::bytes).sum::<u64>();
        match post(
            &core.table,
            reads,
            core.table.tensor_count(rep),
            want,
            crate::experts::source::ReadAlignment::AllowAlignedLead,
        ) {
            Ok(Posting { ticket, join, tensor_bytes }) => {
                for request in ticket.requests() {
                    seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("ahead"), request, (target as i64, expert as i64, i64::from(want.deadline() == seismic_io::Deadline::None)));
                }
                let landing = core.landing_with_leads(grant, record, ticket.tensor_leads());
                let tensor_count = landing.tensors.len();
                let ended = Ended::new_notifying(
                    shared.events(),
                    staged,
                    self.completed.clone(),
                    self.has_completed.clone(),
                );
                let urgency = Urgency::ahead(want);
                let read_done = Arc::new(AtomicBool::new(false));
                let remaining_bytes = Arc::new(std::sync::atomic::AtomicU64::new(bytes));
                let (end, serving, urgent, done, rem, finished) = (
                    ended.clone(),
                    shared.clone(),
                    urgency.clone(),
                    read_done.clone(),
                    remaining_bytes.clone(),
                    self.reads_finished.clone(),
                );
                shared.telemetry.engagement().read_started();
                let pipelined = PipelinedLanding::new(
                    landing.grant,
                    tensor_count,
                    urgent,
                    serving.landings.clone(),
                    end,
                    move || {
                        seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("ahead_landed"), 0, (target as i64, expert as i64, 0));
                    },
                );
                let tensors: Arc<Mutex<Vec<Option<crate::experts::landing::LandingTensor>>>> =
                    Arc::new(Mutex::new(landing.tensors.into_iter().map(Some).collect()));
                let (serving_t, rem_t) = (serving.clone(), rem.clone());
                join.claimed_per_tensor(move |tensor_idx, outcome| {
                    unpanicked(&outcome);
                    if let Some(&tb) = tensor_bytes.get(tensor_idx) {
                        subtract_remaining_bytes(&rem_t, tb);
                    }
                    let tensor = tensors
                        .lock()
                        .expect("pipelined ahead landing tensors")
                        .get_mut(tensor_idx)
                        .and_then(Option::take);
                    let Some(tensor) = tensor else {
                        return;
                    };
                    if matches!(outcome, Outcome::Read) {
                        // SAFETY: as a demand landing's on the host (`Self::demand`).
                        unsafe { pipelined.submit_tensor(tensor, &serving_t.compute) };
                    } else {
                        pipelined.fail_tensor();
                    }
                });
                // A read ahead's end: notify events and update engagement.
                join.claimed(move |outcome, failed| {
                    unpanicked(&outcome);
                    let read = failed.is_empty() && matches!(outcome, Outcome::Read);
                    let completed_bytes = if read {
                        bytes
                    } else {
                        bytes.saturating_sub(rem.load(Ordering::Acquire))
                    };
                    rem.store(0, Ordering::Release);
                    done.store(true, Ordering::Release);
                    finished.store(true, Ordering::Release);
                    serving.telemetry.engagement().read_finished(completed_bytes);
                    seismic_io::timeline::note(seismic_io::timeline::Kind::Noted("ahead_read"), 0, (target as i64, expert as i64, read as i64));
                    serving.events().notify();
                });
                self.arrive(staged, Inbound { record: Some(record), tier, bytes, need: Need::Ahead { ticket, ahead }, ended, urgency, read_done, remaining_bytes, counted_hit: false, predicted_p });
                Ok(bytes)
            }
            // The engine took no request: the read stages and lands nothing and
            // fails nothing (a demand for the expert reads it again, and
            // fails its own step if that read fails).
            Err(_) => {
                core.directory.unlanded(target, HostRecord(tier));
                self.staging.release(record);
                Err(Short::Refused)
            }
        }
    }
}

/// A front ring read whole ([`Prefetch::read_rings`]): the layer whose ring it
/// is, and the step's low word, front rows' guess kinds and entries it holds.
pub(super) struct RingRead {
    layer: usize,
    low: i32,
    guesses: u32,
    entries: Vec<(i32, i32, i32)>,
}

/// A ring's name of one expert ([`Prefetch::admit`]).
pub(super) struct RingName {
    expert: usize,
    name: Name,
}

/// How [`Prefetch::read_ahead`] claims a host-tier landing from `Directory`.
enum AheadClaim {
    None,
    Interest { step: Step, p: f64, path_cost: f64 },
    Carryover { net_benefit: f64, cal_factor: f64, path_cost: f64 },
}

/// Active-burst drive idle fraction for `drive_fabric_horizon`: returns `0.0`
/// whenever the drive is already the binding resource (`drive_binds`),
/// regardless of `Placer::Tier` vs `Placer::Bank`, because residual
/// `1 - drive_busy` on a drive-bound host is inter-pass gap rather than usable
/// active-burst headroom.
fn active_burst_drive_idle_fraction(drive_binds: bool, idle_fraction: f64) -> f64 {
    if drive_binds || !idle_fraction.is_finite() {
        0.0
    } else {
        idle_fraction.clamp(0.0, 1.0)
    }
}

/// What reading one expert ahead of its request fell short of
/// ([`Prefetch::read_ahead`]): refused by the read engine; no staging
/// record beyond what it leaves; or no record of its group's tier it may
/// take.
enum Short {
    Refused,
    Staging,
    Tier,
}

/// Whether `layer` is an immediate next-layer target (`L+1..=L+2`, wrapping
/// modulo `layers` at the end of a step) for drive-bound inter-park carryover.
/// When `current_layer >= layers` (e.g. `usize::MAX` sentinel after a step
/// finishes), the next immediate targets are the start of the next step (`0..=1`).
fn is_interlayer_target(layer: usize, current_layer: usize, layers: usize) -> bool {
    if layers == 0 {
        return false;
    }
    let next1 = if current_layer >= layers {
        0
    } else {
        (current_layer + 1) % layers
    };
    let next2 = (next1 + 1) % layers;
    layer == next1 || layer == next2
}

/// Expected hidden overlap `E[min(t_bw, X)] = c * (1 - exp(-t_bw / c))` for a
/// transfer of duration `t_bw` launched during a stochastic inter-layer compute
/// gap `X ~ Exp(mean = c)` on a contended drive.
fn stochastic_interlayer_slack_at(t_bw: f64, mean_gap: f64, queued_ahead: f64) -> f64 {
    if mean_gap > 0.0 && t_bw > 0.0 {
        let s = queued_ahead.max(0.0);
        mean_gap * (-s / mean_gap).exp() * (1.0 - (-t_bw / mean_gap).exp())
    } else {
        0.0
    }
}

#[cfg(test)]
fn stochastic_interlayer_slack(t_bw: f64, mean_gap: f64) -> f64 {
    stochastic_interlayer_slack_at(t_bw, mean_gap, 0.0)
}

/// Maximum concurrent in-flight `Ahead::Carryover` NVMe reads during an active
/// decode/verify step (`draft_idle == 0.0`), derived directly from the drive's
/// measured `knee` (`Source::knee()`).
///
/// `seismic_io` (`IoPlane` + `scheduler::queue`) enforces `Blocking` demand
/// preemption (`Want::now()` ahead of `Want::undated`), the `knee` in-flight
/// cap, and `tau_hol` residual service-time bounding; capping active carryover
/// at `ceil(knee_bytes / expert_bytes)` keeps the drive saturated at its
/// measured knee without piling excess unbegun carryover reads into staging.
fn active_carryover_max_inflight(knee_bytes: u64, bytes: u64) -> usize {
    if knee_bytes == 0 || bytes == 0 {
        return 1;
    }
    (knee_bytes.div_ceil(bytes).min(usize::MAX as u64) as usize).max(1)
}

#[cfg(test)]
mod tests {
    use super::{drive_fabric_horizon, Ahead, Inbound, Need, Prefetch};
    use crate::experts::compute::Urgency;
    use crate::experts::events::Events;
    use crate::experts::horizon::Time;
    use crate::experts::interest::{Ledger, Stands};
    use crate::experts::landing::Ended;
    use crate::experts::source::Ticket;
    use crate::experts::watcher::passes::{Pass, Passes};
    use crate::experts::watcher::telemetry::ReadPrice;
    use magnitude_cost_model::ReadLine;
    use seismic_io::Want;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[test]
    fn a_read_holding_staging_outside_the_landings_is_outstanding() {
        let prefetch = Prefetch::new(2, 1, Time::new(&[vec![4]], 8), vec![vec![0]]);
        assert!(!prefetch.outstanding(), "nothing read");
        let posted = prefetch.staging.take_up_to(1);
        assert!(prefetch.outstanding(), "a posted read's staging record is taken");
        posted.into_iter().for_each(|record| prefetch.staging.release(record));
        assert!(!prefetch.outstanding(), "its record freed as it ended");
    }

    #[test]
    fn shared_drive_idle_budget_counts_demand_and_cross_layer_reads() {
        let layers = 35;
        let bytes = 1_000_000_u64;
        let line = ReadLine::new(0.3e-3, 1e-9).expect("a line");
        let mut passes = Passes::new(Time::new(&[vec![1]], 8));
        // Drive-bound pass (`drive = 0.068 > compute = 0.035`): zero free active-pass
        // drive slack (`c_window = 0.0`) so speculative reads never congest a saturated SSD.
        passes.timed(Pass { rows: 1, depth: 0, seconds: 0.1, parked: 0.065, misses: 68., drive: 0.068, ..Pass::default() });
        let drive_bound = ReadPrice::priced(passes.read_admission(Some(line)));
        assert!(drive_bound.drive_binds());
        assert!((drive_bound.transfer_seconds(bytes) - 1e-3).abs() < 1e-12, "DriveIdleBudget uses pipelined t_bw, not lambda + t_bw");
        // `t_bw = 1.0 ms > s_demand = 0.065 / 68 ≈ 0.956 ms`: unhidden service exceeds
        // all possible savings, so even `p = 1.0` must be rejected (`break_even == None`).
        assert!(!drive_bound.admits_with_idle(0.30, bytes, 0.0) && !drive_bound.admits_with_idle(0.52, bytes, 0.0) && !drive_bound.admits_with_idle(1.0, bytes, 0.0));
        assert_eq!(drive_fabric_horizon(&drive_bound, layers, 20, &[], 0.0, 0.0, 0.0).remaining(), 0.0, "drive-bound pass has zero active-pass drive slack when inter_layer_idle=0");
        assert!((drive_fabric_horizon(&drive_bound, layers, 20, &[], 0.0, 1.5e-3, 0.0).remaining() - 1.5e-3).abs() < 1e-12, "drive-bound pass opens live inter-layer idle window when active_reads==0");
        assert!((drive_fabric_horizon(&drive_bound, layers, 20, &[], 5e-3, 0.0, 0.0).remaining() - 5e-3).abs() < 1e-12, "drive-bound pass still opens genuine DraftWindow slack");
        let half_idle = drive_fabric_horizon(&drive_bound, layers, 20, &[], 0.0, 0.0, 0.5).remaining();
        let expected_half_idle = (20.0 / layers as f64) * drive_bound.non_drive_pass_seconds() * 0.5;
        assert!(
            (half_idle - expected_half_idle).abs() < 1e-12 && half_idle > 0.0,
            "drive-bound pass with 50% measured idle drive fraction opens closed-loop overlap window"
        );

        // Non-drive-bound pass (`compute = 0.035 > drive = 0.020`): FabricHorizon
        // opens `remaining_layers * c_layer` and accounts queued demand + out-of-pass reads.
        let mut non_drive_passes = Passes::new(Time::new(&[vec![1]], 8));
        non_drive_passes.timed(Pass { rows: 1, depth: 0, seconds: 0.055, parked: 0.020, misses: 20., drive: 0.020, ..Pass::default() });
        let price = ReadPrice::priced(non_drive_passes.read_admission(Some(line)));
        assert!(!price.drive_binds());

        let mut prefetch = Prefetch::new(4, 2, Time::new(&[vec![4]], 8), vec![vec![0], vec![1]]);
        let events = Arc::new(Events::default());
        let seen = HashSet::from([(1, 0)]);

        let mut idle = drive_fabric_horizon(&price, layers, 1, &prefetch.drive_queued_bytes(&seen), 0.0, 0.0, 0.0);
        assert!((idle.remaining() - 1e-3).abs() < 1e-12);
        assert!(price.admits_with_idle(0.30, bytes, idle.remaining()));
        idle.consume(price.transfer_seconds(bytes));
        assert_eq!(idle.remaining(), 0.0);

        // Across a multi-layer remaining verify window (e.g. 20 layers left),
        // FabricHorizon opens `remaining_layers * c_layer`, so a single
        // demand read on layer l-1 does not stall lookahead for later layers.
        let due_done = Arc::new(AtomicBool::new(false));
        let due_rem = Arc::new(std::sync::atomic::AtomicU64::new(bytes));
        prefetch.inbound.insert(
            (0, 0),
            Inbound {
                record: Some(0),
                tier: 0,
                bytes,
                need: Need::Due { ticket: Ticket::empty(), read: 0, device: None },
                ended: Ended::new(&events),
                urgency: Urgency::waited(),
                read_done: due_done.clone(),
                remaining_bytes: due_rem.clone(),
                counted_hit: false,
                predicted_p: 0.0,
            },
        );
        let queued = prefetch.drive_queued_bytes(&seen);
        assert_eq!(queued, vec![bytes]);
        let idle = drive_fabric_horizon(&price, layers, 1, &queued, 0.0, 0.0, 0.0);
        assert_eq!(idle.remaining(), 0.0, "single-layer window saturated by demand read on layer l-1");

        // As tensors of the final demand read finish (2 of 3 tensors done),
        // `remaining_bytes` drops below `c_layer`, opening FabricHorizon
        // BEFORE `read_done` so next-layer lookahead pipelines without draining
        // to `QD=0`.
        let one_third = bytes / 3;
        super::subtract_remaining_bytes(&due_rem, bytes - one_third);
        let partial = prefetch.drive_queued_bytes(&seen);
        assert_eq!(partial, vec![one_third]);
        let partial_idle = drive_fabric_horizon(&price, layers, 1, &partial, 0.0, 0.0, 0.0);
        assert!(partial_idle.remaining() > 0.5e-3, "partial demand tail must open pipelined idle budget before QD=0");

        // Restore full remaining bytes for the multi-layer window assertion.
        due_rem.store(bytes, Ordering::Release);
        let queued = prefetch.drive_queued_bytes(&seen);
        let full_burst = drive_fabric_horizon(&price, layers, 20, &queued, 0.0, 0.0, 0.0);
        assert!((full_burst.remaining() - 19e-3).abs() < 1e-12, "remaining verify compute window stays open behind 1 demand read");
        assert!(price.admits_with_idle(0.30, bytes, full_burst.remaining()));

        // Once the demand read completes on the drive (even while its
        // DeviceLanding stays in `inbound` awaiting the next layer's park),
        // the shared drive is free and `FabricHorizon` opens `c_layer`.
        due_done.store(true, Ordering::Release);
        assert!(prefetch.drive_queued_bytes(&seen).is_empty(), "finished demand read no longer occupies the drive");
        let idle = drive_fabric_horizon(&price, layers, 1, &prefetch.drive_queued_bytes(&seen), 0.0, 0.0, 0.0);
        assert!((idle.remaining() - 1e-3).abs() < 1e-12, "full c_layer idle budget opens once demand read finishes");
        assert!(price.admits_with_idle(0.30, bytes, idle.remaining()));

        prefetch.inbound.clear();
        prefetch.inbound.insert(
            (1, 0),
            Inbound {
                record: Some(0),
                tier: 0,
                bytes,
                need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Cover },
                ended: Ended::new(&events),
                urgency: Urgency::ahead(Want::undated(0.)),
                read_done: Arc::new(AtomicBool::new(false)),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.0,
            },
        );
        assert!(prefetch.drive_queued_bytes(&seen).is_empty(), "in-pass unbegun ahead read is not pre-counted");
        prefetch.inbound.insert(
            (0, 1),
            Inbound {
                record: Some(1),
                tier: 1,
                bytes,
                need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Cover },
                ended: Ended::new(&events),
                urgency: Urgency::ahead(Want::undated(0.)),
                read_done: Arc::new(AtomicBool::new(false)),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.0,
            },
        );
        let queued = prefetch.drive_queued_bytes(&seen);
        assert_eq!(queued, vec![bytes], "out-of-pass ahead read on layer 0 counts against shared drive");
        assert_eq!(drive_fabric_horizon(&price, layers, 1, &queued, 0.0, 0.0, 0.0).remaining(), 0.0);
    }

    #[test]
    fn draft_window_opens_idle_budget_and_binds_unbegun_reads_on_began() {
        use crate::experts::interest::{Launched, Told};
        use std::time::Instant;

        let bytes = 3_090_000_u64;
        let line = ReadLine::new(0.14e-3, 1.0 / 4.6e9).expect("a line");
        let mut passes = Passes::new(Time::new(&[vec![1]], 8));
        passes.timed(Pass { rows: 1, depth: 0, seconds: 0.135, parked: 0.100, misses: 120., drive: 0.100, ..Pass::default() });
        let price = ReadPrice::priced(passes.read_admission(Some(line)));
        assert!(price.binds());
        assert!(!price.admits_with_idle(0.0, bytes, 0.0));

        let time = Time::new(&[vec![4, 4]], 32);
        let stands = Stands::new(time.clone());
        let mut ledger = Ledger::new(vec![0, 0], 4, time.clone(), stands);
        let mut prefetch = Prefetch::new(8, 2, time, vec![vec![0], vec![1]]);
        let events = Arc::new(Events::default());

        ledger.tell(Told::DraftWindow { estimated_seconds: 0.019 });
        assert!(ledger.in_draft_window());
        let rem = ledger.draft_window_remaining(Instant::now());
        assert!(rem > 0.010 && rem <= 0.019, "remaining draft window {rem}");

        let idle = drive_fabric_horizon(&price, 48, 1, &[], rem, 0.0, 0.0);
        assert!(price.admits_with_idle(0.0, bytes, idle.remaining()));

        // Insert an unbegun draft-window carryover read (`target_step == 0`).
        // `on_began(2)` must NOT cancel it (seismic_io serves `Want::now()`
        // strictly ahead of `Want::undated`), and must bind `target_step = 2`
        // so `Prefetch::pass` can cancel it once `(2, layer)` passes.
        prefetch.inbound.insert(
            (1, 0),
            Inbound {
                record: Some(0),
                tier: 0,
                bytes,
                need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Carryover { target_step: 0, target_visit: 1 } },
                ended: Ended::new(&events),
                urgency: Urgency::ahead(Want::undated(0.25)),
                read_done: Arc::new(AtomicBool::new(false)),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.25,
            },
        );
        prefetch.step_prefetch_bytes = 10_000_000;
        ledger.tell(Told::Began { step: 2, launch: Launched::Decode { rows: Box::new([]), padding: 0 } });
        prefetch.on_began(2);
        assert!(!ledger.in_draft_window());
        assert_eq!(ledger.draft_window_remaining(Instant::now()), 0.0);
        assert_eq!(prefetch.step_prefetch_bytes, 0);
        let inbound = prefetch.inbound.get(&(1, 0)).expect("draft carryover stays queued across on_began");
        assert!(!inbound.ticket().cancelled(), "on_began must not cancel unbegun draft carryover reads");
        assert!(
            matches!(inbound.need, Need::Ahead { ahead: Ahead::Carryover { target_step: 2, target_visit: 1 }, .. }),
            "on_began binds untargeted draft carryover to the new step"
        );
        let post_idle = drive_fabric_horizon(&price, 48, 1, &[bytes], 0.0, 0.0, 0.0);
        assert!(!price.admits_with_idle(0.0, bytes, post_idle.remaining()));
    }

    /// B-3: Slack-aware `ReadPrice` exposes per-layer idle slack and
    /// `B_budget = (C - U * t_bw) * P_peak`, admitting reads within slack and
    /// capping speculative bytes when compute exceeds pipelined drive bandwidth.
    #[test]
    fn slack_aware_read_price_computes_layer_idle_and_byte_budget() {
        let bytes = 3_090_000_u64;
        let line = ReadLine::new(0.14e-3, 1.0 / 4.6e9).expect("a line");
        let mut passes = Passes::new(Time::new(&[vec![1]], 8));
        // C = 0.075 s, U * t_bw = 0.035 s -> slack = 0.040 s, B_budget = 184 MB.
        // Note: parked = 0.060 s (exposed stall), seconds = 0.135 s -> C = 0.135 - 0.060 = 0.075 s,
        // while terms.drive = 0.035 s (pipelined U * t_bw, NOT parked).
        passes.timed(Pass {
            rows: 4,
            depth: 3,
            verifies: true,
            seconds: 0.135,
            parked: 0.060,
            misses: 52.,
            drive: 0.035,
            ..Pass::default()
        });
        let price = ReadPrice::priced(passes.read_admission(Some(line)));
        assert!(!price.binds(), "pipelined drive (35 ms) < C (75 ms), even though exposed parked was 60 ms");
        assert!((price.layer_idle(48) - 0.040 / 48.0).abs() < 1e-12);
        let budget = price.prefetch_byte_budget();
        assert!((budget as f64 - 184_000_000.0).abs() <= 1.0, "expected ~184 MB budget, got {budget}");
        assert!(price.admits_for_layers(0.10, bytes, 48));
    }

    /// When `ContentionDomain::HostMemory` binds on a discrete host (e.g.
    /// 2-ch DDR5 + PCIe Gen5 + NVMe), `DriveIdleBudget` keeps the non-drive
    /// pass overlap window (compute + RAM -> VRAM DMA) open instead of
    /// zeroing it, while `PathAdmission` prices actual DDR5 contention
    /// (`bytes / host_bw`) against exposed NVMe demand stall (`s_demand`)
    /// for both hints and active-step carryover.
    #[test]
    fn drive_prefetch_overlaps_non_drive_pass_and_prices_ddr_contention_when_host_memory_binds() {
        use crate::experts::compute::Urgency;
        use magnitude_cost_model::{PathAdmission, Terms};

        let bytes = 9_000_000u64;
        let drive_bw = 6.0e9;
        let host_bw = 80.0e9;
        let line = ReadLine::new(0.15e-3, 1.0 / drive_bw).expect("a line");

        // HostMemory binds (memory 60 ms >= compute 50 ms, link 35 ms, drive 25 ms).
        let mem_bound = ReadPrice::priced(
            PathAdmission::drive(
                Terms { compute: 0.050, drive: 0.025, link: 0.035, cpu: 0.010, memory: 0.060 },
                Some(line),
                Some(1.5e-3),
                None,
            )
            .with_host_memory_secs_per_byte(Some(1.0 / host_bw)),
        );
        assert!(mem_bound.host_memory_binds());
        assert!((mem_bound.non_drive_pass_seconds() - 0.060).abs() < 1e-12);

        // FabricHorizon spans the remaining non-drive pass window (24/48 * 60 ms = 30 ms).
        let idle = drive_fabric_horizon(&mem_bound, 48, 24, &[], 0.0, 0.0, 0.0);
        assert!((idle.remaining() - 0.030).abs() < 1e-12);

        // Break-even during NVMe overlap equals measured `t_mem / s_demand = drive_bw / host_bw = 0.075`.
        assert!(mem_bound.admits_with_idle(0.10, bytes, idle.remaining()));
        assert!(!mem_bound.admits_with_idle(0.05, bytes, idle.remaining()));

        // Active-step carryover with `budget.remaining()` admits SSD-only candidates
        // whose `p_next` clears DDR contention (`> ~0.075`), while rejecting noise.
        assert!(mem_bound.expected_saving_uses(0.20, bytes, idle.remaining()) > 0.0);
        assert!(mem_bound.expected_saving_uses(0.05, bytes, idle.remaining()) < 0.0);

        // Urgency::hasten() records a hasten timestamp so prior hint wait is not
        // mis-billed to demand.queued, and Urgency::streamed() is non-waited.
        let streamed = Urgency::streamed();
        assert!(!streamed.is_waited());
        assert_eq!(streamed.waited_since(), (false, None));

        let hint = Urgency::ahead(Want::expected(1, 0.5));
        assert_eq!(hint.waited_since(), (false, None));
        let before = std::time::Instant::now();
        hint.hasten();
        let (waited, hastened_at) = hint.waited_since();
        assert!(waited);
        assert!(hastened_at.is_some_and(|t| t >= before));
    }

    /// `Landings` emits a single calibration sample once every read AND every
    /// landing have ended, regardless of whether `ended` arrives before `read`
    /// (single-expert or multi-expert pipelined per-tensor landing).
    #[test]
    fn landings_emits_once_from_last_terminal_observation() {
        use super::Landings;
        use std::time::{Duration, Instant};

        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);

        // Single-expert: `ended` fires before aggregate `read` callback.
        let single = Landings::new(0, 1);
        assert_eq!(single.record_ended(ms(10)), None, "must wait for read callback");
        let secs = single.record_read(ms(12)).expect("must emit once when read arrives last");
        assert_eq!(secs, 0.0, "ended before read saturates to 0.0s");

        // Multi-expert: expert 0 finishes both, then expert 1's `ended` fires
        // before expert 1's `read` callback. Must NOT emit prematurely with
        // expert 0's read timestamp.
        let multi = Landings::new(0, 2);
        assert_eq!(multi.record_read(ms(10)), None);
        assert_eq!(multi.record_ended(ms(15)), None);
        assert_eq!(multi.record_ended(ms(25)), None, "must wait for expert 1's read");
        let secs = multi.record_read(ms(20)).expect("must emit once when expert 1's read arrives");
        assert!((secs - 0.005).abs() < 1e-9, "expected last_landed (25ms) - last_read (20ms) = 5ms, got {secs}");

        // Normal order: both reads finish before last landing ends.
        let normal = Landings::new(0, 2);
        assert_eq!(normal.record_read(ms(10)), None);
        assert_eq!(normal.record_read(ms(14)), None);
        assert_eq!(normal.record_ended(ms(18)), None);
        let secs = normal.record_ended(ms(22)).expect("must emit on last landing");
        assert!((secs - 0.008).abs() < 1e-9, "expected 22ms - 14ms = 8ms, got {secs}");
    }

    /// Continuous inter-park idle-window admission replaces the binary
    /// `!drive_binds()` cliff: when `drive_binds()`, a live per-layer
    /// `c_layer_tail` window (when `active_reads == 0`) feeds `DriveIdleBudget`
    /// and `carryover_net_benefit` for immediate next-layer targets (`L+1..L+2`),
    /// while `c_layer_tail == 0.0` (or `active_reads > 0`) keeps `free_slack == 0.0`.
    #[test]
    fn interlayer_idle_window_admits_next_layer_carryover_even_when_drive_binds() {
        use super::{is_interlayer_target, OnlineCalibration};
        use magnitude_cost_model::{PathAdmission, Terms};

        let bytes = 1_800_000u64; // ~0.27 ms at 6.6 GB/s
        let drive_bw = 6.6e9;
        let line = ReadLine::new(0.15e-3, 1.0 / drive_bw).expect("a line");
        let s_demand = 0.50e-3;
        let ssd_unified = ReadPrice::priced(PathAdmission::drive(
            Terms { compute: 0.050, drive: 0.150, link: 0.0, cpu: 0.0, memory: 0.0 },
            Some(line),
            Some(s_demand),
            None,
        ));
        assert!(ssd_unified.drive_binds());

        // When active_reads > 0 (`inter_layer_idle == 0.0`), zero slack -> rejects p = 0.40,
        // and active demand bytes are accounted ONCE in queued service (never excluded or
        // turned into fabricated idle seconds).
        let busy_budget = drive_fabric_horizon(&ssd_unified, 48, 24, &[bytes], 0.0, 0.0, 0.0);
        assert_eq!(busy_budget.remaining(), 0.0);
        assert!(ssd_unified.expected_saving_uses(0.40, bytes, busy_budget.remaining()) < 0.0);
        // Active-demand arrival: even with a 1.0 ms window, 4 queued demand reads (~1.09 ms)
        // consume the window once and collapse free_slack to 0.0.
        let active_demand_snap = magnitude_cost_model::PathQueueSnapshot::new(
            magnitude_cost_model::Seconds::non_negative(1.0e-3),
            magnitude_cost_model::Seconds::non_negative(4.0 * ssd_unified.transfer_seconds(bytes)),
        );
        assert_eq!(active_demand_snap.free_slack(), magnitude_cost_model::Seconds::ZERO);
        assert!(ssd_unified.expected_saving_uses(0.40, bytes, active_demand_snap.free_slack().as_f64()) < 0.0);

        // When active_reads == 0 and c_layer_tail = 1.0 ms >= t_bw (~0.27 ms),
        // `FabricHorizon` opens the live inter-layer window and admits p = 0.40 cleanly.
        let idle_budget = drive_fabric_horizon(&ssd_unified, 48, 24, &[], 0.0, 1.0e-3, 0.0);
        let slack = idle_budget.remaining();
        assert!((slack - 1.0e-3).abs() < 1e-12);
        assert!((ssd_unified.expected_saving_uses(0.40, bytes, slack) - 0.40).abs() < 1e-12);

        // Under stochastic inter-layer overlap `E[min(t_bw, X)] = c * (1 - exp(-t_bw / c))`,
        // a mean gap equal to `t_bw` still leaves `t_bw / e` (~36.8%) exposed
        // spillover, rejecting low-probability (`p = 0.15`) carryover that would
        // thrash a finite host tier while still admitting high-probability (`p = 0.60`)
        // candidates.
        let t_bw = ssd_unified.transfer_seconds(bytes);
        let stoch_slack = super::stochastic_interlayer_slack(t_bw, t_bw);
        assert!(
            ssd_unified.expected_saving_uses(0.15, bytes, stoch_slack) < 0.0,
            "stochastic inter-layer overlap must reject low-p carryover on contended drive"
        );
        assert!(
            ssd_unified.expected_saving_uses(0.60, bytes, stoch_slack) > 0.0,
            "stochastic inter-layer overlap must admit high-p carryover on contended drive"
        );

        // Immediate next-layer target selection wraps modulo `layers`.
        assert!(is_interlayer_target(5, 4, 48));
        assert!(is_interlayer_target(6, 4, 48));
        assert!(!is_interlayer_target(7, 4, 48));
        assert!(!is_interlayer_target(4, 4, 48));
        assert!(is_interlayer_target(0, 47, 48));
        assert!(is_interlayer_target(1, 47, 48));
        assert!(!is_interlayer_target(2, 47, 48));
        // Step-finished sentinel (`usize::MAX`) must wrap cleanly to layers 0..=1 without overflowing.
        assert!(is_interlayer_target(0, usize::MAX, 48));
        assert!(is_interlayer_target(1, usize::MAX, 48));
        assert!(!is_interlayer_target(2, usize::MAX, 48));

        // Request-boundary `reset` recovers `OnlineCalibration` from cold-start waste.
        let mut cal = OnlineCalibration::new(Time::new(&[vec![4]], 8));
        for _ in 0..80 {
            cal.observe(0.80, false);
        }
        let throttled = cal.factor();
        assert!(throttled < 0.05, "0%-hit predictor must drop well below old 0.25 floor, got {throttled}");
        cal.reset();
        assert!((cal.factor() - 1.0).abs() < 1e-12, "reset must restore unbiased unit prior, got {}", cal.factor());
    }

    /// Active-step carryover sizes concurrent in-flight NVMe reads directly to
    /// the drive's measured `knee` (`ceil(knee_bytes / expert_bytes)`),
    /// eliminating the `QD=1` throttle while `seismic_io` enforces `Blocking`
    /// preemption and knee/tau_hol bounds.
    #[test]
    fn active_carryover_sizes_inflight_reads_to_measured_knee() {
        use super::active_carryover_max_inflight;

        let bytes = 8_000_000u64;
        assert_eq!(active_carryover_max_inflight(32_000_000, bytes), 4);
        assert_eq!(active_carryover_max_inflight(48_000_000, bytes), 6);
        assert_eq!(active_carryover_max_inflight(36_000_000, bytes), 5);
        assert_eq!(active_carryover_max_inflight(4_000_000, bytes), 1);
        assert_eq!(active_carryover_max_inflight(0, bytes), 1);
        assert_eq!(active_carryover_max_inflight(32_000_000, 0), 1);

        // `inflight_carryover_reads` counts only active, uncompleted, uncancelled,
        // non-waited `Ahead::Carryover` reads.
        let mut prefetch = Prefetch::new(8, 4, Time::new(&[vec![4]], 8), vec![vec![0], vec![1], vec![2], vec![3]]);
        let events = Arc::new(Events::default());
        assert_eq!(prefetch.inflight_carryover_reads(), 0);

        let active_done = Arc::new(AtomicBool::new(false));
        prefetch.inbound.insert(
            (0, 0),
            Inbound {
                record: Some(0),
                tier: 0,
                bytes,
                need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Carryover { target_step: 1, target_visit: 0 } },
                ended: Ended::new(&events),
                urgency: Urgency::ahead(Want::undated(0.4)),
                read_done: active_done.clone(),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.4,
            },
        );
        assert_eq!(prefetch.inflight_carryover_reads(), 1);

        // Demand read, Cover read, and waited carryover do NOT count.
        prefetch.inbound.insert(
            (1, 0),
            Inbound {
                record: Some(1),
                tier: 1,
                bytes,
                need: Need::Due { ticket: Ticket::empty(), read: 1, device: None },
                ended: Ended::new(&events),
                urgency: Urgency::waited(),
                read_done: Arc::new(AtomicBool::new(false)),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.25,
            },
        );
        prefetch.inbound.insert(
            (2, 0),
            Inbound {
                record: Some(2),
                tier: 2,
                bytes,
                need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Cover },
                ended: Ended::new(&events),
                urgency: Urgency::ahead(Want::undated(0.0)),
                read_done: Arc::new(AtomicBool::new(false)),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.25,
            },
        );
        let waited_urgency = Urgency::ahead(Want::undated(0.4));
        waited_urgency.hasten();
        prefetch.inbound.insert(
            (3, 0),
            Inbound {
                record: Some(3),
                tier: 3,
                bytes,
                need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Carryover { target_step: 1, target_visit: 0 } },
                ended: Ended::new(&events),
                urgency: waited_urgency,
                read_done: Arc::new(AtomicBool::new(false)),
                remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(bytes)),
                counted_hit: false,
                predicted_p: 0.25,
            },
        );
        assert_eq!(prefetch.inflight_carryover_reads(), 1);

        // Once the active carryover read finishes on the drive (`read_done = true`),
        // slot frees immediately for the next carryover read.
        active_done.store(true, Ordering::Release);
        assert_eq!(prefetch.inflight_carryover_reads(), 0);
    }

    #[test]
    fn online_calibration_deflates_overconfident_carryover_and_ahead_probabilities() {
        use super::OnlineCalibration;
        use magnitude_cost_model::{PathAdmission, Terms};

        let bytes = 9_000_000u64;
        // Unpipelined demand stall (`3.0 ms = 2 * t_bw`) -> exact break-even `t_bw / s_demand = 0.50`.
        let line = ReadLine::new(0.15e-3, 1.0 / 6.0e9).expect("a line");
        let ssd_bound = ReadPrice::priced(PathAdmission::drive(
            Terms { compute: 0.050, drive: 0.150, link: 0.0, cpu: 0.0, memory: 0.0 },
            Some(line),
            Some(3.0e-3),
            None,
        ));
        assert!(ssd_bound.drive_binds());

        // Simulate 100 carryover resolutions where raw `p = 0.65` only realizes 41% hits.
        let time = Time::new(&[vec![2]], 8);
        let mut cal = OnlineCalibration::new(time.clone());
        for i in 0..100 {
            cal.observe(0.65, i < 41);
        }
        // Closed-loop factor converges to ~0.41 / 0.65 (~0.636 with unit prior).
        let p_65 = cal.calibrate(0.65);
        assert!(p_65 < 0.45, "overconfident raw p=0.65 must deflate below 0.50 break-even, got {p_65}");
        assert!(
            ssd_bound.expected_saving_uses(p_65, bytes, 0.0) < 0.0,
            "deflated carryover (realized ~41%) must be rejected on a saturated drive"
        );
        // Genuinely high-probability candidates (`p_raw = 0.90 -> p_cal ~ 0.57 > 0.50`) still pass.
        let p_90 = cal.calibrate(0.90);
        assert!(
            ssd_bound.expected_saving_uses(p_90, bytes, 0.0) > 0.0,
            "high-precision candidate must still be admitted, got p_cal={p_90}"
        );

        // Well-calibrated predictor (`p = 0.80` realizing 80% hits) stays at 1.0.
        let mut accurate = OnlineCalibration::new(Time::new(&[vec![2]], 8));
        for i in 0..100 {
            accurate.observe(0.80, i < 80);
        }
        assert!(accurate.factor() > 0.95, "well-calibrated predictor should not be suppressed: {}", accurate.factor());

        // Broken 0%-hit predictor converges toward 0.0 (no arbitrary 0.25 floor)
        // and ages out automatically over two bank-wide turnovers.
        let broken_time = Time::new(&[vec![2]], 8);
        let mut broken = OnlineCalibration::new(broken_time.clone());
        for _ in 0..200 {
            broken.observe(0.80, false);
        }
        assert!(broken.factor() < 0.01, "0%-hit predictor must shut off toward 0.0, got {}", broken.factor());
        // Advance two bank-wide turnovers with accurate hits -> old misses age out.
        for step in 1..=2u64 {
            {
                let mut times = broken_time.lock();
                times.register(step, crate::experts::horizon::Advance::Known(crate::experts::horizon::Tokens::ONE));
                times.moved(0, crate::experts::horizon::Tier::COMPUTE);
                times.moved(0, crate::experts::horizon::Tier::COMPUTE);
            }
            for _ in 0..10 {
                broken.observe(0.80, true);
            }
        }
        assert!(broken.factor() > 0.95, "old 0%-hit window must age out after two bank turnovers, got {}", broken.factor());
    }

    #[test]
    fn work_bound_prefetch_settle_and_prune_evicted_are_o_completions_1x_vs_16x() {
        use super::{PREFETCH_PRUNE_VISITS, PREFETCH_SETTLE_VISITS};
        use crate::experts::directory::{Directory, HostTier};
        use crate::experts::host_records::{Claim, Located, Taking};
        use crate::experts::watcher::telemetry::DriveEngagement;

        let measure = |n: usize| -> (usize, usize, usize, usize) {
            let events = Arc::new(Events::default());
            let mut directory = Directory::new(&[4], &[0], &[n + 8], HostTier::replay(vec![n as u32 + 4]));
            let time = Time::new(&[vec![(n + 8) as u64]], 32);
            let mut prefetch = Prefetch::new(n as u32 + 4, 1, time.clone(), vec![vec![0]]);
            let stands = Stands::new(time.clone());
            let mut ledger = Ledger::new(vec![0], 4, time, stands);
            let engagement = DriveEngagement::default();

            let mut ended_handles = Vec::with_capacity(n);
            for e in 0..n {
                let Claim::Taken(grant) = directory.claim_landing(0, e, 0, Taking::Ahead, (|_, _| (), |_, _| true)) else {
                    panic!("expected host tier slot for expert {e}");
                };
                let tier = grant.record();
                let record = prefetch.staging.take_beyond_within(0, u32::MAX).expect("staging slot");
                let ended = Ended::new_notifying(
                    &events,
                    (0, e),
                    prefetch.completed.clone(),
                    prefetch.has_completed.clone(),
                );
                ended_handles.push(ended.clone());
                prefetch.arrive(
                    (0, e),
                    Inbound {
                        record: Some(record),
                        tier,
                        bytes: 1024,
                        need: Need::Ahead { ticket: Ticket::empty(), ahead: Ahead::Carryover { target_step: 1, target_visit: 0 } },
                        ended,
                        urgency: Urgency::ahead(Want::undated(0.8)),
                        read_done: Arc::new(AtomicBool::new(false)),
                        remaining_bytes: Arc::new(std::sync::atomic::AtomicU64::new(1024)),
                        counted_hit: false,
                        predicted_p: 0.8,
                    },
                );
            }

            // 64 zero-completion wakes: must do ZERO inbound scans regardless of `n`.
            PREFETCH_SETTLE_VISITS.with(|c| c.set(0));
            for _ in 0..64 {
                let (settled, newly_landed) = prefetch.settle_in(&mut directory, &mut ledger, &engagement);
                assert!(!settled);
                assert!(newly_landed.is_empty());
            }
            let settle_zero = PREFETCH_SETTLE_VISITS.with(|c| c.get());

            // Complete exactly 1 landing: must visit exactly 1 entry.
            ended_handles[0].set(true);
            PREFETCH_SETTLE_VISITS.with(|c| c.set(0));
            let (settled, newly_landed) = prefetch.settle_in(&mut directory, &mut ledger, &engagement);
            assert!(settled);
            assert_eq!(newly_landed, vec![(0, 0)]);
            let settle_one = PREFETCH_SETTLE_VISITS.with(|c| c.get());

            // Finish all remaining landings so `landed_prefetches` has `n` entries.
            for handle in &ended_handles[1..] {
                handle.set(true);
            }
            let _ = prefetch.settle_in(&mut directory, &mut ledger, &engagement);
            assert_eq!(prefetch.landed_prefetches.len(), n);
            directory.clear_evicted();

            // Zero-eviction prune: must do ZERO work regardless of `n`.
            PREFETCH_PRUNE_VISITS.with(|c| c.set(0));
            for _ in 0..16 {
                prefetch.prune_evicted_in(&mut directory, &engagement);
            }
            let prune_zero = PREFETCH_PRUNE_VISITS.with(|c| c.get());
            assert_eq!(prefetch.landed_prefetches.len(), n);

            // Evict 1 entry from host tier: must visit exactly 1 entry and prune it.
            let Located::Kept(rec) = directory.located(0, 0) else {
                panic!("expert 0 must be kept in host tier");
            };
            directory.evict_host(0, &[rec], |_| None);
            PREFETCH_PRUNE_VISITS.with(|c| c.set(0));
            prefetch.prune_evicted_in(&mut directory, &engagement);
            let prune_one = PREFETCH_PRUNE_VISITS.with(|c| c.get());
            assert_eq!(prefetch.landed_prefetches.len(), n - 1);

            (settle_zero, settle_one, prune_zero, prune_one)
        };

        let (sz1, so1, pz1, po1) = measure(16);
        let (sz16, so16, pz16, po16) = measure(256);
        assert_eq!((sz1, sz16), (0, 0), "zero-completion settle wakes must do 0 visits");
        assert_eq!((so1, so16), (1, 1), "single-completion settle must do 1 visit at 1x and 16x");
        assert_eq!((pz1, pz16), (0, 0), "zero-eviction prune must do 0 visits");
        assert_eq!((po1, po16), (1, 1), "single-eviction prune must do 1 visit at 1x and 16x");
    }

    #[test]
    fn stochastic_interlayer_slack_telescopes_and_discounts_queued_tail() {
        let c = 1.5e-3;
        let t_bw = 0.15e-3;
        let mut sum = 0.0;
        let mut prev = f64::INFINITY;
        for k in 0..10 {
            let s = k as f64 * t_bw;
            let overlap = super::stochastic_interlayer_slack_at(t_bw, c, s);
            assert!(overlap < prev, "tail read {k} must have strictly less free overlap than read ahead of it");
            sum += overlap;
            prev = overlap;
        }
        let exact_total = c * (1.0 - (-(10.0 * t_bw) / c).exp());
        assert!((sum - exact_total).abs() < 1e-12, "sum {sum} must telescope to exact integral {exact_total}");
        assert!(sum < c, "total expected overlap across 10 reads must never exceed E[X] = c");
    }

    /// `carryover_remaining_slots` uses the single-owner posted-read counter
    /// `active_reads` (which `engagement` increments at posting before insertion
    /// into `inbound` and decrements after `read_done`, covering demand,
    /// carryover, and posted-but-unstarted reads alike) without double-counting
    /// carryovers against `knee_cap`.
    #[test]
    fn carryover_remaining_slots_counts_reservations_once_without_double_counting() {
        use super::{carryover_remaining_slots, Ahead, Ended, Inbound, Need, Prefetch, Urgency};
        use crate::experts::horizon::Time;
        use seismic_io::Want;
        use std::sync::atomic::{AtomicBool, AtomicU64};
        use std::sync::Arc;

        let events = Arc::new(Events::default());
        let mk_carryover = || Inbound {
            record: Some(0),
            tier: 0,
            bytes: 1_000_000,
            need: Need::Ahead {
                ticket: Ticket::empty(),
                ahead: Ahead::Carryover { target_step: 1, target_visit: 0 },
            },
            ended: Ended::new(&events),
            urgency: Urgency::ahead(Want::undated(0.5)),
            read_done: Arc::new(AtomicBool::new(false)),
            remaining_bytes: Arc::new(AtomicU64::new(1_000_000)),
            counted_hit: false,
            predicted_p: 0.5,
        };
        let mk_demand = || Inbound {
            record: Some(0),
            tier: 0,
            bytes: 1_000_000,
            need: Need::Due { ticket: Ticket::empty(), read: 0, device: None },
            ended: Ended::new(&events),
            urgency: Urgency::waited(),
            read_done: Arc::new(AtomicBool::new(false)),
            remaining_bytes: Arc::new(AtomicU64::new(1_000_000)),
            counted_hit: false,
            predicted_p: 0.0,
        };

        // (a) Noncontended, knee = 4, 2 active carryovers, 0 other reads:
        //     `active_reads = 2`, `inflight_carryovers = 2`.
        //     Must allow 2 new reads (previously returned 0 via double-counting!).
        let mut prefetch_a = Prefetch::new(8, 2, Time::new(&[vec![4]], 8), vec![vec![0], vec![1]]);
        prefetch_a.inbound.insert((0, 0), mk_carryover());
        prefetch_a.inbound.insert((0, 1), mk_carryover());
        assert_eq!(prefetch_a.inflight_carryover_reads(), 2);
        assert_eq!(
            carryover_remaining_slots(4, 2, prefetch_a.inflight_carryover_reads(), false, 0.0, 0.5e-3),
            2,
            "2 active carryovers with knee=4 and 0 other reads must leave 2 free slots"
        );

        // (b) Mixed demand + carryover reads:
        //     1 demand + 1 carryover posted (`active_reads = 2`) -> 2 free slots;
        //     plus 1 additional posted demand read (`active_reads = 3`) -> 1 free slot.
        let mut prefetch_b = Prefetch::new(8, 2, Time::new(&[vec![4]], 8), vec![vec![0], vec![1]]);
        prefetch_b.inbound.insert((0, 0), mk_demand());
        prefetch_b.inbound.insert((0, 1), mk_carryover());
        assert_eq!(prefetch_b.inflight_carryover_reads(), 1);
        assert_eq!(
            carryover_remaining_slots(4, 2, prefetch_b.inflight_carryover_reads(), false, 0.0, 0.5e-3),
            2
        );
        assert_eq!(
            carryover_remaining_slots(4, 3, prefetch_b.inflight_carryover_reads(), false, 0.0, 0.5e-3),
            1
        );

        // (c) Posted-but-unstarted carryover reads: `engagement` already accounts
        //     them in `active_reads = 2` -> 2 free slots noncontended. Under the
        //     separate contended policy (`inter_layer_idle = 1.5 ms`, `t_ref = 0.5 ms`
        //     -> fits = 3), 2 in-flight carryovers leave `min(3 - 2, 4 - 0) = 1`
        //     new slot; with `inter_layer_idle = 0` (active demand), returns 0.
        assert_eq!(
            carryover_remaining_slots(4, 2, prefetch_a.inflight_carryover_reads(), false, 0.0, 0.5e-3),
            2
        );
        assert_eq!(
            carryover_remaining_slots(4, 0, prefetch_a.inflight_carryover_reads(), true, 1.5e-3, 0.5e-3),
            1
        );
        assert_eq!(
            carryover_remaining_slots(4, 1, prefetch_a.inflight_carryover_reads(), true, 0.0, 0.5e-3),
            0
        );
    }

    #[test]
    fn active_burst_drive_idle_fraction_closes_whenever_drive_binds() {
        // Drive-bound hosts (whether discrete PCIe `Placer::Tier` or UMA
        // `Placer::Bank`) must never open active-burst `drive_idle_fraction`
        // regardless of residual `1 - drive_busy`.
        assert_eq!(super::active_burst_drive_idle_fraction(true, 0.14), 0.0);
        assert_eq!(super::active_burst_drive_idle_fraction(true, 0.40), 0.0);
        assert_eq!(super::active_burst_drive_idle_fraction(true, 0.85), 0.0);

        // Compute-bound hosts (`!drive_binds`) open their measured idle fraction.
        assert!((super::active_burst_drive_idle_fraction(false, 0.39) - 0.39).abs() < 1e-12);
        assert!((super::active_burst_drive_idle_fraction(false, 0.80) - 0.80).abs() < 1e-12);
        assert_eq!(super::active_burst_drive_idle_fraction(false, f64::NAN), 0.0);
    }

    #[test]
    fn measured_read_seconds_prices_scattered_stall_without_underpricing_bandwidth() {
        use super::super::telemetry::ReadPrice;
        use magnitude_cost_model::{PathAdmission, ReadLine, Terms};

        // 10 MB expert on a 7 GB/s drive (`t_bw ≈ 1.43 ms`), with APFS
        // `F_NOCACHE` measured scattered stall of `2.3 ms`.
        let bytes = 10_000_000u64;
        let line = ReadLine::new(0.1e-3, 1.0 / 7e9).expect("valid drive line");
        let terms = Terms { compute: 0.010, drive: 0.025, link: 0.0, cpu: 0.0, memory: 0.0 };
        let scattered = ReadPrice::priced(PathAdmission::drive(terms, Some(line), Some(2.3e-3), None));
        let t_bw = scattered.transfer_seconds(bytes);
        let t_read = scattered.measured_read_seconds(bytes);
        assert!((t_read - 2.3e-3).abs() < 1e-9, "expected measured 2.3ms stall, got {t_read}");
        assert!(t_read > t_bw, "measured scattered service must exceed pipelined t_bw");

        // When `demand_stall` is smaller than `t_bw` (e.g. amortized batch),
        // floor at `t_bw` so pipelined wire time is never underpriced.
        let fast_batch = ReadPrice::priced(PathAdmission::drive(terms, Some(line), Some(0.5e-3), None));
        assert!((fast_batch.measured_read_seconds(bytes) - t_bw).abs() < 1e-12);

        // When `demand_stall` is absent, falls back to `line.seconds(bytes) = λ + t_bw`.
        let no_stall = ReadPrice::priced(PathAdmission::drive(terms, Some(line), None, None));
        assert!((no_stall.measured_read_seconds(bytes) - line.seconds(bytes)).abs() < 1e-12);
    }

    #[test]
    fn drive_budget_uses_stochastic_interlayer_on_contended_drive_and_measured_service_in_draft() {
        use super::super::telemetry::ReadPrice;
        use super::DriveBudget;
        use magnitude_cost_model::{PathAdmission, ReadLine, Terms};

        let bytes = 10_000_000u64;
        let line = ReadLine::new(0.1e-3, 1.0 / 7e9).expect("valid drive line");
        let terms = Terms { compute: 0.010, drive: 0.025, link: 0.0, cpu: 0.0, memory: 0.0 };
        let price = ReadPrice::priced(PathAdmission::drive(terms, Some(line), Some(2.3e-3), None));
        let t_read = price.measured_read_seconds(bytes);
        assert!((t_read - 2.3e-3).abs() < 1e-9);

        // 1. Active decode on a drive-bound host (`draft_idle == 0.0`, `inter_layer_idle = 1.5 ms`):
        //    stochastic overlap `1.5 * (1 - exp(-2.3 / 1.5)) ≈ 1.176 ms < 1.5 ms` and strictly
        //    decays as reads are consumed (never treating `inter_layer_idle` as deterministic slack).
        let mut active = DriveBudget::for_derive(&price, 48, 24, 0.0, 0.0, 1.5e-3, 0.0);
        let s0 = active.slack_for(t_read);
        assert!(s0 > 0.0 && s0 < 1.5e-3, "expected stochastic overlap < 1.5ms, got {s0}");
        active.consume(t_read);
        let s1 = active.slack_for(t_read);
        assert!(s1 < s0 * 0.35, "second read must see exponentially decayed overlap: s0={s0}, s1={s1}");

        // 2. DraftWindow (`draft_idle = 5.0 ms`): deterministic budget consumes `t_read = 2.3 ms`
        //    per read, so 2 reads leave `0.4 ms` (preventing 1.5x APFS F_NOCACHE oversubscription).
        let mut draft = DriveBudget::for_derive(&price, 48, 24, 0.0, 5.0e-3, 0.0, 0.0);
        assert!((draft.slack_for(t_read) - 5.0e-3).abs() < 1e-12);
        draft.consume(t_read);
        draft.consume(t_read);
        assert!((draft.slack_for(t_read) - 0.4e-3).abs() < 1e-9);

        // 3. Conservation invariant across watcher passes and category handoff
        //    (`Interest` -> `Carryover`): inserting those exact unstarted reads
        //    into `prefetch.inbound` with unchanged `remaining_bytes == bytes`
        //    must yield the EXACT SAME remaining slack (zero phantom capacity!).
        let events = Arc::new(Events::default());
        let mut prefetch = Prefetch::new(8, 2, Time::new(&[vec![4]], 8), vec![vec![0], vec![1]]);
        let rem0 = Arc::new(std::sync::atomic::AtomicU64::new(bytes));
        let done0 = Arc::new(AtomicBool::new(false));
        let mk_interest = |rem: Arc<std::sync::atomic::AtomicU64>, done: Arc<AtomicBool>| Inbound {
            record: Some(0),
            tier: 0,
            bytes,
            need: Need::Ahead {
                ticket: Ticket::empty(),
                ahead: Ahead::Interest {
                    source: super::Source::Token,
                    issued: super::At::whole(1, 0),
                    target_step: 2,
                },
            },
            ended: Ended::new(&events),
            urgency: Urgency::ahead(Want::undated(0.8)),
            read_done: done,
            remaining_bytes: rem,
            counted_hit: false,
            predicted_p: 0.8,
        };
        prefetch.inbound.insert((0, 0), mk_interest(rem0.clone(), done0.clone()));
        prefetch.inbound.insert((0, 1), mk_interest(Arc::new(std::sync::atomic::AtomicU64::new(bytes)), Arc::new(AtomicBool::new(false))));

        // Offer carryover in DraftWindow with unchanged queue state:
        let queued_carryover = prefetch.queued_drive_service(&price, None);
        let draft_carryover = magnitude_cost_model::PathQueueSnapshot::new(
            magnitude_cost_model::Seconds::non_negative(5.0e-3),
            magnitude_cost_model::Seconds::non_negative(queued_carryover),
        );
        assert!(
            (draft_carryover.free_slack().as_f64() - draft.slack_for(t_read)).abs() < 1e-12,
            "DraftWindow slack must not increase on Interest -> Carryover handoff: draft={}, carryover={}",
            draft.slack_for(t_read),
            draft_carryover.free_slack().as_f64()
        );

        // Next derive watcher pass in StochasticInterlayer with unchanged queue state
        // (unseen by next derive's `only` slice): slack must match `active` after 2 consumes.
        active.consume(t_read);
        let empty_seen = HashSet::new();
        let queued_next_derive = prefetch.queued_drive_service(&price, Some(&empty_seen));
        let next_active = DriveBudget::for_derive(&price, 48, 24, queued_next_derive, 0.0, 1.5e-3, 0.0);
        assert!(
            (next_active.slack_for(t_read) - active.slack_for(t_read)).abs() < 1e-12,
            "StochasticInterlayer slack must not increase across watcher passes with zero progress"
        );

        // Partial progress (half bytes left on read 0) credits exactly 0.5 * t_read once;
        // completion (`read_done = true`) credits the remaining 0.5 * t_read once.
        rem0.store(bytes / 2, Ordering::Release);
        let queued_half = prefetch.queued_drive_service(&price, None);
        assert!((queued_half - 1.5 * t_read).abs() < 1e-9, "expected 1.5 * t_read, got {queued_half}");
        done0.store(true, Ordering::Release);
        let queued_one_done = prefetch.queued_drive_service(&price, None);
        assert!((queued_one_done - t_read).abs() < 1e-9, "expected 1.0 * t_read, got {queued_one_done}");
    }

    /// On a compute-bound host with mostly-idle NVMe (e.g. DGX Spark GB10 at
    /// `V=289/384`, `compute = 85 ms`, `drive = 18 ms`, `drive_busy = 0.21`),
    /// an un-prefetched cold miss sets `has_exposed_stall() == true`, yet
    /// `drive_binds() == false` and `drive_exceeds_compute() == false`.
    /// `DriveBudget::for_derive` must NOT treat this host as drive-contended:
    /// it must open the deterministic remaining compute window (`~42.5 ms`)
    /// rather than throttling prefetch to a single `inter_layer_idle` gap (`1.5 ms`).
    #[test]
    fn compute_bound_idle_nvme_uses_deterministic_horizon_despite_exposed_stall() {
        use super::super::telemetry::ReadPrice;
        use super::{drive_contended, DriveBudget};
        use magnitude_cost_model::{PathAdmission, ReadLine, Terms};

        let bytes = 10_000_000u64;
        let line = ReadLine::new(0.1e-3, 1.0 / 4.9e9).expect("valid drive line");
        // Compute-bound UMA (GB10): compute = 85 ms >> drive = 18 ms, with an
        // exposed 2.5 ms cold-miss stall.
        let gb10_terms = Terms { compute: 0.085, drive: 0.018, link: 0.0, cpu: 0.0, memory: 0.0 };
        let gb10_price = ReadPrice::priced(PathAdmission::drive(gb10_terms, Some(line), Some(2.5e-3), None));
        assert!(gb10_price.has_exposed_stall());
        assert!(!gb10_price.drive_binds());
        assert!(!gb10_price.drive_exceeds_compute());
        assert!(!drive_contended(&gb10_price));

        let t_read = gb10_price.measured_read_seconds(bytes);
        let budget = DriveBudget::for_derive(&gb10_price, 48, 24, 0.0, 0.0, 1.5e-3, 0.79);
        let slack = budget.slack_for(t_read);
        assert!(
            slack > 0.030,
            "compute-bound GB10 must use remaining compute window (~42.5ms), not 1.5ms StochasticInterlayer (got {slack})"
        );

        // Drive-exceeds-compute host (e.g. RTX 5090 where link binds whole step
        // but per-layer drive >= compute with exposed stall) remains contended.
        let rtx5090_terms = Terms { compute: 0.015, drive: 0.020, link: 0.030, cpu: 0.0, memory: 0.0 };
        let rtx5090_price = ReadPrice::priced(PathAdmission::drive(rtx5090_terms, Some(line), Some(2.5e-3), None));
        assert!(!rtx5090_price.drive_binds());
        assert!(rtx5090_price.drive_exceeds_compute());
        assert!(drive_contended(&rtx5090_price));
        let contended_budget = DriveBudget::for_derive(&rtx5090_price, 48, 24, 0.0, 0.0, 1.5e-3, 0.20);
        assert!(
            contended_budget.slack_for(t_read) < 1.5e-3,
            "drive_exceeds_compute host must stay in StochasticInterlayer"
        );

        // Nonnegative speculative_path_cost: contended hosts charge unhidden wire
        // + unused-read burn (1 - p); uncontended idle-NVMe hosts charge only
        // nonnegative unhidden wire cost (never negative, preventing A->B->A cycles).
        use super::{carryover_path_cost, speculative_path_cost};
        assert!((speculative_path_cost(0.90, 0.88, true) - 0.12).abs() < 1e-12);
        assert!((speculative_path_cost(0.90, 0.88, false) - 0.02).abs() < 1e-12);
        assert!(speculative_path_cost(0.90, 0.90, false) >= 0.0);
        // Carryover eviction always charges replacement risk (1 - p_eff) even
        // when `!drive_contended` so low-p guesses (e.g. p=0.14 on #377/#460)
        // cannot thrash a full HostTier with zero-cost evictions.
        assert!((carryover_path_cost(0.14, 0.14) - 0.86).abs() < 1e-12);
        assert!((carryover_path_cost(0.85, 0.85) - 0.15).abs() < 1e-12);

        // When queued work already saturates the remaining compute window
        // (slack == 0), FabricHorizon leaves zero slack for new speculative reads.
        let saturated = DriveBudget::for_derive(&gb10_price, 48, 24, 0.050, 0.0, 0.0, 0.0);
        assert_eq!(saturated.slack_for(t_read), 0.0, "saturated window must leave 0 slack");

        // Shared remaining-service exhaustion in the compute-bound regime:
        // At layer 46/48 (`pass_remaining = 1/48 * 85 ms = 1.77 ms` ~ 2 ms),
        // (a) with 5 ms already queued into the ~2 ms remaining window,
        //     ActiveCarryoverBudget is immediately exhausted (zero reads admitted),
        //     even though `!drive_binds()` and step byte quota still has room.
        use super::ActiveCarryoverBudget;
        let already_over = ActiveCarryoverBudget::new(&gb10_price, 48, 46, 5.0e-3, 0.0);
        assert!(already_over.exhausted(), "5 ms queued into ~1.8 ms window must exhaust budget");
        assert_eq!(already_over.effective_slack(t_read), None);

        // (b) With 0 ms queued into the ~1.8 ms remaining window, the 1st read
        //     (`t_read ~= 2.14 ms`) is admitted, exhausts the window, and the
        //     2nd claim is refused (`effective_slack == None`).
        let mut two_claims = ActiveCarryoverBudget::new(&gb10_price, 48, 46, 0.0, 0.0);
        assert!(two_claims.effective_slack(t_read).is_some(), "1st claim fits into open ~1.8 ms window");
        two_claims.record_issued(t_read);
        assert!(two_claims.exhausted(), "issuing 2.14 ms read must exhaust ~1.8 ms remaining window");
        assert_eq!(
            two_claims.effective_slack(t_read),
            None,
            "2nd speculative claim after window exhaustion must be refused"
        );
    }
}
