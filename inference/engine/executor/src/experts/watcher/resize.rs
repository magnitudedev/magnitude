//! The bank's resizes. A shrink evicts records, beside running steps or
//! not, and moves nothing: the bank's records allow holes, so the experts it
//! keeps stay where their bytes are, and those it evicts leave the map for
//! the steps not yet begun (beside a running scratch-served chain, those
//! its steps have yet to decide too) while the steps before still read
//! them where they are, until the bank releases their storage behind them.
//! Residency answers it at its next turn, waiting on no flight. A growth
//! asks nothing: each of its slots joins as soon as every record tensor
//! backs it ([`Shared::join`]), beside running steps, which reach a record
//! only once the host maps it. Each carries the bank's slots, which the
//! watcher's telemetry reads.

use super::Shared;
use super::steps::{ScratchGroup, Step, UnmapStep};
use super::core::PlacedWords;
use super::residency::Residency;
use super::telemetry::GroupReadWords;
use crate::experts::reuse::Reuse;
use crate::experts::source::Records;
use std::sync::{Condvar, Mutex};
use crate::domain::Trip;
use std::time::Instant;

/// Which records a shrink evicts: the bank's, which the device places into
/// beside a host tier, or those the host lands into (a host tier's, or the
/// one store's where the host places).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Evicting {
    Bank,
    Landed,
}

/// A shrink answered ([`Shared::shrink`]): the slots it commits the records
/// to, each group's records it evicted (holes from now, which the owner
/// releases the storage of behind the steps that may still read them), the
/// highest streamed layer whose hits a running chain's steps had decided at
/// it (none where they had decided none, or beside no chain), and its trip
/// through the watcher. No run a chain submits after every pass of that
/// layer resolves an evicted record.
pub(crate) struct Evicted {
    pub slots: usize,
    pub records: Vec<Vec<u32>>,
    pub decided: Option<usize>,
    /// First step not yet begun after every evicted expert was unmapped
    /// (`Steps::next_unbegun()`). No step `>= release_at` can resolve any
    /// evicted record; once `Steps::frontier() >= release_at`, every step
    /// (including its CPU site requests and boundary-parked GPU batches) that
    /// may have resolved an evicted record has completely ended, so their
    /// backing slabs can be freed without leaving holes under active readers.
    pub release_at: Step,
    pub trip: Trip,
}

/// A shrink's candidate commitments: from `shallowest` slots down to
/// `deepest` (the shrink's target), each group's records at a candidate's
/// slots formed by `records` only for the candidates the watcher weighs.
pub(crate) struct Candidates {
    pub shallowest: usize,
    pub deepest: usize,
    pub records: Box<dyn Fn(usize) -> Vec<usize> + Send>,
}

impl Candidates {
    /// One candidate: `records` at `slots`, the shrink's target.
    #[cfg(test)]
    pub(crate) fn one(slots: usize, records: Vec<usize>) -> Self {
        Self {
            shallowest: slots,
            deepest: slots,
            records: Box::new(move |_| records.clone()),
        }
    }

    fn count(&self) -> usize {
        self.shallowest - self.deepest + 1
    }

    /// The `index`th candidate, shallowest first: its slots.
    fn slots(&self, index: usize) -> usize {
        self.shallowest - index
    }
}

/// Completed physical rehome & home-fill operations for one group, handed back
/// to `expert-residency` via `Ask::CommitRehome` to atomically update
/// `Directory` and publish `POLICY_WHOLE = 1`.
#[derive(Debug, Default)]
pub(in crate::experts) struct CommittedGroupRehome {
    pub group: usize,
    pub moved: Vec<(crate::experts::directory::Staged, usize, usize)>,
    pub loaded: Vec<(crate::experts::directory::Staged, usize)>,
}

/// What the owner asks of the watcher to resize the bank.
pub(super) enum Ask {
    /// Evict `evicting`'s records down to the deepest of `candidates` whose
    /// records hold every one in flight, beside the running scratch-served
    /// chain, prompt group `chain`'s steps, where given.
    Evict { evicting: Evicting, candidates: Candidates, chain: Option<ScratchGroup> },
    /// Serve the places the bank holds from now by their words.
    Place(PlacedWords),
    /// Phase 1 of idle-boundary rehoming: wait for all flights and background
    /// moves to drain, pause background residency work (`self.rehoming = true`),
    /// and return per-group plans for the owner thread to execute outside
    /// `NoBlockingAllocationGuard`.
    BeginRehome,
    /// Phase 2 of idle-boundary rehoming: commit the physical moves and newly
    /// loaded home experts into `Directory`, resume residency (`rehoming = false`),
    /// and publish `POLICY_WHOLE = 1` atomically.
    CommitRehome(Vec<CommittedGroupRehome>),
}

/// A growth's slot, which the watcher's directory applies at its next pass
/// in the order posted ([`Shared::join`]), backed by every record tensor of
/// its holding.
pub(crate) enum Join {
    /// Each group of the bank holds `records` more, beside a host tier
    /// (holes or past every record): the directory takes them, free when
    /// `ready_at == 0` or `Pending { ready_at }` when their slab-table repoint
    /// was queued behind in-flight device steps (`moves::submit`), and
    /// promotions resolve their views on demand via `Group::bank`.
    Bank { records: Vec<Vec<usize>>, ready_at: Step },
    /// Each group's records the host lands into (its host tier's, or the
    /// one store's where the host places) hold `records` more, addressed by
    /// `views` (each group's record tensors' records the store holds now):
    /// the directory takes them, ready when `ready_at == 0` or `Pending`
    /// until `Steps::frontier() >= ready_at`.
    Landed { records: Vec<Vec<u32>>, views: Vec<Vec<Records>>, ready_at: Step },
}

/// The slots a running growth has joined, in order, until the watcher
/// takes them, and how many it took and has not applied yet.
pub(super) struct Joins(Mutex<JoinQueue>);

#[derive(Default)]
struct JoinQueue {
    posted: Vec<Join>,
    applying: usize,
}

impl Joins {
    pub(super) fn new() -> Self {
        Self(Mutex::new(JoinQueue::default()))
    }

    fn queue(&self) -> std::sync::MutexGuard<'_, JoinQueue> {
        self.0.lock().expect("watcher joins")
    }

    fn post(&self, join: Join) {
        self.queue().posted.push(join);
    }

    /// The joins posted since the last take, in order, applying until
    /// [`Self::applied`].
    pub(super) fn take(&self) -> Vec<Join> {
        let mut queue = self.queue();
        let taken = std::mem::take(&mut queue.posted);
        queue.applying += taken.len();
        taken
    }

    /// `count` joins taken are applied: the directory and telemetry hold
    /// what they joined.
    fn applied(&self, count: usize) {
        self.queue().applying -= count;
    }

    /// Wait until serving applied every join posted: any request published
    /// from then on is served beside what they joined (the request
    /// service's pass applies the joins before it reads a request).
    #[cfg(test)]
    pub(super) fn wait_taken(&self) {
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while {
            let queue = self.queue();
            !queue.posted.is_empty() || queue.applying > 0
        } {
            assert!(Instant::now() < deadline, "the watcher applies a join within its rest");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

impl Ask {
    /// Whether it is served only between flights, once nothing moves a
    /// record: the places' words (which every step binds) and idle-boundary
    /// home rehoming/filling. A shrink waits on nothing: it evicts only
    /// records none moves.
    fn waits(&self) -> bool {
        matches!(self, Self::Place(_) | Self::BeginRehome)
    }
}

/// Outcome of a single [`Shared::shrink_outcome`] / [`Residency::serve_evict`]
/// pass, distinguishing queued HostTier write-backs (which make strict
/// monotonic progress once drained via [`Shared::wait_traffic_quiet`]),
/// transient unavailability (pinned/in-flight slots or running steps where
/// enough non-quarantined records exist to reach a candidate once drained),
/// and permanent inability to reach even the shallowest candidate.
pub enum ShrinkOutcome {
    /// Eviction succeeded down to `Evicted::slots`.
    Evicted(Evicted),
    /// One or more `Record::Held` victims needed write-back to HostTier
    /// (`backs_queued` / `backing` non-empty); callers holding traffic should
    /// drain via `wait_traffic_quiet` and retry.
    WritingBack,
    /// No candidate could be evicted right now because of transient pins
    /// (`SlotReuse::Pinned`), in-flight warming/DMA/staging/landing records,
    /// running steps, or an advanced chain, while enough non-quarantined
    /// records exist to satisfy at least the shallowest candidate once
    /// transient work clears.
    Unavailable,
    /// No candidate can ever be evicted because permanently quarantined slots
    /// (or empty candidates) leave too few non-quarantined records to reach
    /// even the shallowest candidate.
    AtFloor,
}

impl ShrinkOutcome {
    pub fn into_evicted(self) -> Option<Evicted> {
        match self {
            Self::Evicted(evicted) => Some(evicted),
            Self::WritingBack | Self::Unavailable | Self::AtFloor => None,
        }
    }
}

enum Answer {
    Done(Trip),
    /// A shrink: evicted, writing back, unavailable, or refused.
    Evicted(Result<ShrinkOutcome, String>),
    /// Phase 1 rehome plans computed while residency is paused.
    RehomePlans(Vec<crate::experts::directory::GroupRehomePlan>),
}

enum Resize {
    None,
    /// Asked, at that instant.
    Asked(Ask, Instant),
    Answered(Answer),
    /// Serving ended: no further asks are accepted and `pending` stays false.
    Closed,
}

struct ResizeState {
    state: Resize,
    /// `(seq, posted_at, kind)` while an ask is outstanding (from `post`
    /// through `answer`/`wake`), read by the exchange watchdog so a stalled
    /// resize ask between flights cannot hang silently.
    waiting: Option<(u64, Instant, &'static str)>,
    next_seq: u64,
}

/// The resize the owner and the watcher exchange.
pub(super) struct ResizeHandoff {
    /// Serializes callers of [`Shared::ask`] so concurrent `shrink`/`place`
    /// requests never overwrite each other's `Resize::Asked` or steal each
    /// other's `Answer`. Never acquired by the watcher thread.
    ask_lock: Mutex<()>,
    resize: Mutex<ResizeState>,
    resized: Condvar,
    /// Lock-free flag set while `Resize::Asked` is waiting for `expert-residency`
    /// to pick it up, so `Residency::keep` and `Telemetry::feed_while` yield
    /// immediately to serve the resize without draining a multi-second backlog.
    pending: std::sync::atomic::AtomicBool,
}

impl ResizeHandoff {
    pub(super) fn new() -> Self {
        Self {
            ask_lock: Mutex::new(()),
            resize: Mutex::new(ResizeState {
                state: Resize::None,
                waiting: None,
                next_seq: 0,
            }),
            resized: Condvar::new(),
            pending: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Whether a resize request is currently waiting to be picked up by
    /// `expert-residency` (lock-free).
    pub(super) fn is_pending(&self) -> bool {
        self.pending.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    pub(super) fn set_pending_for_test(&self, pending: bool) {
        self.pending.store(pending, std::sync::atomic::Ordering::Release);
    }

    /// The currently outstanding resize ask `(seq, posted_at, kind)`, if any.
    pub(super) fn waiting(&self) -> Option<(u64, Instant, &'static str)> {
        self.resize.lock().expect("watcher resize").waiting
    }

    /// What the owner asks of a resize, and when it asked, taken.
    pub(super) fn asked(&self) -> Option<(Ask, Instant)> {
        let mut resize = self.resize.lock().expect("watcher resize");
        match std::mem::replace(&mut resize.state, Resize::None) {
            Resize::Asked(asked, at) => {
                self.pending.store(false, std::sync::atomic::Ordering::Release);
                Some((asked, at))
            }
            other => {
                resize.state = other;
                None
            }
        }
    }

    /// Answer the owner, once what the resize changed is published
    /// ([`Residency::publish_resized`]) and what each layer holds ([`Owed`]).
    fn answer(&self, answer: Answer, _: Published) {
        let mut resize = self.resize.lock().expect("watcher resize");
        self.pending.store(false, std::sync::atomic::Ordering::Release);
        resize.waiting = None;
        if !matches!(resize.state, Resize::Closed) {
            resize.state = Resize::Answered(answer);
        }
        self.resized.notify_all();
    }

    /// Close the handoff permanently and wake any owner waiting for an answer:
    /// serving ended or the watcher stopped. Taken under the resize's lock, so
    /// an owner that found serving going on is already waiting. Post-close asks
    /// fail immediately instead of leaving `pending` set (which would spin
    /// `Residency::keep` at 100% CPU) or blocking on `resized`.
    pub(super) fn close(&self) {
        let mut resize = self.resize.lock().expect("watcher resize");
        resize.state = Resize::Closed;
        resize.waiting = None;
        self.pending.store(false, std::sync::atomic::Ordering::Release);
        self.resized.notify_all();
    }
}

impl Shared {
    /// Evict `evicting`'s records down to the deepest of `candidates` whose
    /// every group keeps its records in flight, beside running steps or
    /// not, the running scratch-served chain, prompt group `chain`'s steps,
    /// where given: residency answers at its next
    /// turn, waiting on no flight ([`Residency::serve_evict`]). Nothing
    /// moves: each group keeps its most valuable experts where their bytes
    /// are, and evicts the rest, free records first. None where even the
    /// shallowest candidate keeps fewer records than those in flight,
    /// beside a chain it may not evict, or where a bank victim's exit
    /// writes it back, which holds its record until the copy ends.
    pub fn shrink(&self, evicting: Evicting, candidates: Candidates, chain: Option<ScratchGroup>) -> Result<Option<Evicted>, String> {
        self.shrink_outcome(evicting, candidates, chain).map(ShrinkOutcome::into_evicted)
    }

    /// Like [`Self::shrink`], returning a typed [`ShrinkOutcome`] so
    /// synchronous admission reclaim ([`crate::experts::bank::ExpertBank::reclaim`])
    /// can drain queued HostTier write-backs and retry across multi-batch
    /// evictions without race conditions or false `AtFloor` refusals.
    pub fn shrink_outcome(&self, evicting: Evicting, candidates: Candidates, chain: Option<ScratchGroup>) -> Result<ShrinkOutcome, String> {
        match self.ask(Ask::Evict { evicting, candidates, chain })? {
            Answer::Evicted(outcome) => outcome,
            Answer::Done(_) | Answer::RehomePlans(_) => unreachable!("a shrink is answered by its evictions"),
        }
    }

    /// Execute an idle-boundary rehome and home-fill transaction on the caller
    /// thread (outside `NoBlockingAllocationGuard`), holding `ask_lock` across
    /// `BeginRehome -> execute -> CommitRehome` so no concurrent resize can
    /// interleave and `rehoming` is always cleared even on error.
    pub(in crate::experts) fn run_rehome_transaction(
        &self,
        execute: impl FnOnce(
            &[crate::experts::directory::GroupRehomePlan],
            &mut Vec<CommittedGroupRehome>,
        ) -> Result<(), String>,
    ) -> Result<bool, String> {
        let ask_guard = self.resizing.ask_lock.lock().expect("watcher resize caller");
        let plans = match self.ask_locked(&ask_guard, Ask::BeginRehome)? {
            Answer::RehomePlans(plans) => plans,
            Answer::Done(_) | Answer::Evicted(_) => unreachable!("BeginRehome is answered by RehomePlans"),
        };
        if plans.is_empty() {
            return Ok(false);
        }
        let mut committed = Vec::with_capacity(plans.len());
        let exec_result = execute(&plans, &mut committed);
        let changed = committed.iter().any(|c| !c.moved.is_empty() || !c.loaded.is_empty());
        let commit_result = self.ask_locked(&ask_guard, Ask::CommitRehome(committed)).map(drop);
        exec_result?;
        commit_result?;
        Ok(changed)
    }

    /// Whether every streamed layer currently has `POLICY_WHOLE == 1` published
    /// (lock-free read of `Telemetry::whole_flags`).
    pub(in crate::experts) fn all_whole_published(&self) -> bool {
        let flags = self.telemetry.whole_flags();
        !flags.is_empty() && flags.iter().all(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
    }

    /// A growth's next slot is backed by every record tensor of its
    /// holding, beside running steps or not: residency takes it at its next
    /// turn, or the request service at its next pass, whichever is first
    /// (`Residency::join`), before either promotes, maps, lands or hints,
    /// and before any shrink asked after it is served. Nothing reaches its
    /// records until then: the device reaches a record only once the host
    /// maps it.
    pub(in crate::experts) fn join(&self, join: Join) {
        self.joins.post(join);
        self.events().notify();
    }

    /// The first step not yet begun (`Steps::next_unbegun`), used by background
    /// bank/host growth to fence device-ordered slab table repoints behind
    /// already-submitted steps.
    pub(in crate::experts) fn next_unbegun(&self) -> Step {
        self.steps.next_unbegun()
    }

    /// The least step not yet ended (`Steps::frontier`): every step below it
    /// (including its GPU batches and CPU site requests) has completely ended.
    pub(in crate::experts) fn frontier(&self) -> Step {
        self.steps.frontier()
    }

    /// The bank holds `words` for the places a group holds from now,
    /// between flights (`ExpertBank::hold_places`): every step retired, the
    /// watcher serves each place's scratch requests and the telemetry reads
    /// each record's group reads from them.
    pub(in crate::experts) fn place(&self, words: PlacedWords) -> Result<(), String> {
        self.ask(Ask::Place(words)).map(drop)
    }

    fn ask(&self, ask: Ask) -> Result<Answer, String> {
        let ask_guard = self.resizing.ask_lock.lock().expect("watcher resize caller");
        self.ask_locked(&ask_guard, ask)
    }

    fn ask_locked(&self, _ask: &std::sync::MutexGuard<'_, ()>, ask: Ask) -> Result<Answer, String> {
        let resizing = &self.resizing;
        let post = |ask: Ask| {
            let mut resize = resizing.resize.lock().expect("watcher resize");
            if matches!(resize.state, Resize::Closed)
                || self.life.ended().is_some()
                || self.life.stopping()
            {
                resize.state = Resize::Closed;
                resize.waiting = None;
                resizing.pending.store(false, std::sync::atomic::Ordering::Release);
                return;
            }
            assert!(matches!(resize.state, Resize::None), "invariant violated: a resize is already pending in ResizeHandoff");
            let now = Instant::now();
            let kind = match &ask {
                Ask::Evict { .. } => "evict",
                Ask::Place(_) => "place",
                Ask::BeginRehome => "begin_rehome",
                Ask::CommitRehome(_) => "commit_rehome",
            };
            resize.next_seq = resize.next_seq.wrapping_add(1).max(1);
            let seq = resize.next_seq;
            resize.waiting = Some((seq, now, kind));
            resize.state = Resize::Asked(ask, now);
            resizing.pending.store(true, std::sync::atomic::Ordering::Release);
        };
        match ask.waits() {
            true => self.steps.between_flights(|| post(ask))?,
            false => post(ask),
        }
        self.events().notify();
        // The watcher answers, or ends/stops serving (`Shared::end_serving`,
        // `Shared::stop_serving`), and either notifies under this lock.
        let mut resize = resizing.resize.lock().expect("watcher resize");
        loop {
            if let Some(reason) = self.life.ended() {
                resize.state = Resize::Closed;
                resize.waiting = None;
                resizing.pending.store(false, std::sync::atomic::Ordering::Release);
                return Err(format!("the expert watcher stopped serving: {reason}"));
            }
            match std::mem::replace(&mut resize.state, Resize::None) {
                Resize::Answered(answer) => return Ok(answer),
                Resize::Closed => {
                    resize.state = Resize::Closed;
                    resize.waiting = None;
                    resizing.pending.store(false, std::sync::atomic::Ordering::Release);
                    return Err("the expert watcher stopped serving: resize handoff closed".into());
                }
                asked => resize.state = asked,
            }
            resize = resizing.resized.wait(resize).expect("watcher resize");
        }
    }
}

/// A resize the owner asked at `at`, taken by residency at `taken`, served
/// once nothing moves a record where it waits ([`Residency::resize`]).
pub(super) struct Asked {
    ask: Ask,
    at: Instant,
    taken: Instant,
}

impl Asked {
    /// `asked`, taken now.
    pub(super) fn taken((ask, at): (Ask, Instant)) -> Self {
        Self { ask, at, taken: Instant::now() }
    }
}

/// That a resize's changes are published ([`Residency::publish_resized`]),
/// which answering its owner takes: none answers with a map change the
/// device has not been given.
struct Published(());

/// What waits on what each layer holds being published, answered once
/// residency has published it as it is released
/// (`super::residency::Held`): a resize's answer, whose owner reads the
/// holdings it left, the joins applied, whose holdings follow them, and any
/// replaced `Records` views deferred to drop outside `residency` and
/// `NoBlockingAllocationGuard` before answering.
#[derive(Default)]
pub(super) struct Owed {
    answer: Option<(Answer, Published)>,
    joined: usize,
    pub(super) deferred_records: Vec<crate::experts::source::Records>,
}

impl Owed {
    /// Take this `Owed`'s settlement state for [`Held::drop`]. When
    /// `take_deferred_records` is `false` (deferred/no-alloc threads such as
    /// `decode-dma-reactor`), displaced `source::Records` stay inside
    /// `Residency` until a subsequent allocation-capable guard drops them,
    /// avoiding synchronous `Allocation::drop` behind `active_host_gated > 0`.
    pub(super) fn take_for_drop(&mut self, take_deferred_records: bool) -> Self {
        Self {
            answer: self.answer.take(),
            joined: std::mem::take(&mut self.joined),
            deferred_records: if take_deferred_records {
                std::mem::take(&mut self.deferred_records)
            } else {
                Vec::new()
            },
        }
    }

    /// Answer what waits, what each layer holds published and deferred views
    /// dropped outside `residency`.
    pub(super) fn settle(mut self, shared: &Shared) {
        if let Some((answer, published)) = self.answer.take() {
            shared.resizing.answer(answer, published);
        }
        if self.joined > 0 {
            shared.joins.applied(std::mem::take(&mut self.joined));
        }
    }
}

impl Residency {
    /// Take each slot a growth joined since ([`Shared::join`]), in order:
    /// the directory takes its new records (free bank records it then
    /// promotes into, or ready landed records, which file misses and the
    /// hints' reads land into), and the landings and the CPU site address
    /// landed records by their views. Whether it took any.
    pub(super) fn join(&mut self) -> bool {
        let joins = self.shared.joins.take();
        let count = joins.len();
        let mut coalesced: Vec<Join> = Vec::new();
        for join in joins {
            match (coalesced.last_mut(), join) {
                (Some(Join::Bank { records: acc, ready_at: acc_ready }), Join::Bank { records, ready_at }) if *acc_ready == ready_at => {
                    for (dst, src) in acc.iter_mut().zip(records) {
                        dst.extend(src);
                    }
                }
                (Some(Join::Landed { records: acc, views: acc_views, ready_at: acc_ready }), Join::Landed { records, views, ready_at }) if *acc_ready == ready_at => {
                    for (dst, src) in acc.iter_mut().zip(records) {
                        dst.extend(src);
                    }
                    let displaced = std::mem::replace(acc_views, views);
                    self.owed.deferred_records.extend(displaced.into_iter().flatten());
                }
                (_, join) => coalesced.push(join),
            }
        }
        for join in coalesced {
            match join {
                Join::Bank { records, ready_at } => {
                    for (group, records) in records.into_iter().enumerate() {
                        self.core.directory.grow(group, records, ready_at);
                    }
                }
                Join::Landed { records, views, ready_at } => {
                    for (group, records) in records.into_iter().enumerate() {
                        self.core.directory.grow_host(group, records, ready_at);
                    }
                    if self.core.has_tier() {
                        self.address_tier(views);
                    }
                }
            }
        }
        if count > 0 {
            self.core.directory.drain_pending(self.shared.steps.frontier());
            self.owed.joined += count;
        }
        count > 0
    }

    /// Serve `asked`. One that waits ([`Ask::waits`]) is served between
    /// flights, every step ended, so the frontier is past the last flight
    /// and its steps retire, and only once nothing moves a record: the
    /// promotions in flight end (each copy's completion an event), then the
    /// reads in flight land (each landing's end an event), and a prompt
    /// group the device is past clears, returning the records it claimed;
    /// meanwhile nothing new is promoted or read ahead (`Residency::tend`).
    /// A shrink waits on nothing. The ask, while it waits; none once
    /// answered, or once serving ended (whose end wakes the owner).
    pub(super) fn resize(&mut self, asked: Asked, copier: Option<&super::link::Copier>) -> Option<Asked> {
        // Every slot a growth joined before the ask is the directory's.
        self.join();
        self.retire();
        if let Some(copier) = copier {
            self.link.settle(&mut self.core, &mut self.ledger, &self.shared, copier, self.prefetch.reached());
        } else {
            super::link::LinkMover::drain_directory(&mut self.core, &self.shared, self.prefetch.reached());
        }
        let _ = self.prefetch.settle(&mut self.core.directory, &mut self.ledger, &self.shared);
        if self.shared.life.ended().is_some() {
            return None;
        }
        // Whatever is asked, the cover's queued reads and unbegun link work
        // yield, and any queued write-backs are posted so a waiting resize
        // never stalls behind unposted `Back { batch: None }` or queued
        // promotion entries.
        self.prefetch.cancel_cover();
        if let Some(copier) = copier {
            self.link.cancel_unbegun(&mut self.core, copier);
            self.link.post_backs(&mut self.core, &self.shared, copier);
            if self.shared.life.ended().is_some() {
                return None;
            }
        }
        if asked.ask.waits() {
            if self.core.directory.moving() || self.prefetch.outstanding() {
                return Some(asked);
            }
            // A prompt group the device is past holds its records claimed
            // until its conveyor clears (its landings from the conveyor end,
            // each an event).
            if self.scratch.clearing() && !self.scratch.clear_past(&mut self.core, &self.shared) {
                return Some(asked);
            }
        }
        let Asked { ask, at, taken } = asked;
        let trip = || Trip {
            picked: taken - at,
            served: taken.elapsed(),
        };
        let answer = match ask {
            Ask::Evict { evicting, candidates, chain } => Answer::Evicted(self.serve_evict(evicting, &candidates, chain, trip)),
            Ask::Place(PlacedWords { flags, layers }) => {
                let places = flags.len();
                self.scratch.place(flags);
                self.shared.telemetry.place(GroupReadWords { layers, places });
                Answer::Done(trip())
            }
            Ask::BeginRehome => {
                self.core.directory.settle_idle_for_rehome(self.shared.steps.frontier(), |group, slot| {
                    self.shared
                        .transport
                        .try_release_hint_slot(crate::experts::transport::DestSlot { group, slot })
                });
                let mut plans = Vec::new();
                let group_count = self.core.groups.len();
                for group in 0..group_count {
                    if !self.core.directory.group_fits_all_experts(group) {
                        continue;
                    }
                    // Clear decode-miss splitting headroom before checking/filling
                    // so `demand_floor` never withholds home slots.
                    self.core.directory.set_group_splitting(group, false);
                    if let Some(plan) = self.core.directory.plan_group_rehome(group) {
                        plans.push(plan);
                    } else if !self.core.directory.group_at_home(group) {
                        tracing::debug!(
                            group,
                            "BeginRehome skipped full non-home group (records not idle)"
                        );
                    }
                }
                if !plans.is_empty() {
                    self.rehoming = true;
                }
                Answer::RehomePlans(plans)
            }
            Ask::CommitRehome(committed) => {
                for group_commit in committed {
                    if !group_commit.moved.is_empty() {
                        self.core.directory.commit_group_rehome(group_commit.group, &group_commit.moved);
                    }
                    if !group_commit.loaded.is_empty() {
                        self.core.directory.commit_group_home_experts(group_commit.group, &group_commit.loaded);
                    }
                }
                self.rehoming = false;
                Answer::Done(trip())
            }
        };
        let published = self.publish_resized();
        assert!(self.owed.answer.replace((answer, published)).is_none(), "a resize is answered before residency is released");
        None
    }

    /// Before the owner reads its answer, publish what a resize changed: the
    /// tier map of every record it evicted, so no step not yet begun
    /// resolves an expert at a hole; then, where no step runs, the policy
    /// words, the whole words learning which groups it left whole. The one
    /// way to the proof an answer takes.
    fn publish_resized(&mut self) -> Published {
        if !self.rehoming {
            self.refill_tier();
        }
        self.publish_policy();
        self.shared.write_staged();
        self.publish_lines();
        self.shared.telemetry.note_resized();
        Published(())
    }

    /// Evict `evicting`'s records at the deepest of `candidates` whose every
    /// group holds enough records no step writes or reads in place
    /// (`Directory::evictions`, `Directory::host_evictions`), moving
    /// nothing, beside running steps or not. Each evicted expert is unmapped
    /// from the first step not yet begun; beside the running scratch-served
    /// chain, prompt group `chain`'s steps, from the chain's first step
    /// ([`UnmapStep`]) where none of its requests taken so far routed it at
    /// its layer, so every step of the chain still to decide the layer's
    /// hits resolves it a miss and its rounds read it, as any cold expert.
    /// The steps before still read the
    /// rest where they are: the owner releases their storage once every
    /// pass that may read them is submitted (`Evicted::decided`).
    ///
    /// On every placement, beside running steps or not. While steps run, a
    /// group with a whole layer keeps its bank records: its runs read its
    /// experts at their homes without the map (`POLICY_WHOLE`), a word only
    /// a gap publishes anew, so none of its homes may leave under them; every
    /// other group, and a host tier's landed records (which no whole layer
    /// reads), evict as between flights. None beside a chain once a group
    /// began after it, whose steps decided their hits by the map before the
    /// eviction; nor where even the shallowest candidate keeps more records
    /// of some group than it may evict now; nor where a bank victim's exit
    /// writes it back (`Directory::evict`), whose record the next boundary
    /// evicts once the copy ends.
    fn serve_evict(&mut self, evicting: Evicting, candidates: &Candidates, chain: Option<ScratchGroup>, trip: impl Fn() -> Trip) -> Result<ShrinkOutcome, String> {
        let running = !self.shared.steps.idle();
        if chain.is_some_and(|chain| !self.shared.steps.latest(chain.last())) {
            return Ok(ShrinkOutcome::Unavailable);
        }
        // Ranked by every step that ended before it, fed by `Residency::keep`
        // outside the residency lock immediately before this turn.
        let ranking = self.core.directory.ranking();
        let last_read = |layer: usize, expert: usize| Reuse::of(&ranking).last(layer, expert);
        let groups = self.core.groups.len();
        let directory = &self.core.directory;
        let skip_landed_protected = running && self.core.extents.placer == crate::planning::Placer::Bank;
        let held = |group: usize| match evicting {
            Evicting::Bank => directory.records()[group],
            Evicting::Landed => directory.host(group).records() as usize,
        };
        let slot_reuse: Vec<Vec<crate::experts::transport::SlotReuse>> = match evicting {
            Evicting::Bank => self.shared.transport.with_slot_reuse_status(|status| {
                (0..groups)
                    .map(|group| {
                        (0..directory.bank_record_count(group))
                            .map(|record| status(crate::experts::transport::DestSlot { group, slot: record }))
                            .collect()
                    })
                    .collect()
            }),
            Evicting::Landed => Vec::new(),
        };
        let evictable = |group: usize, target: usize| match evicting {
            Evicting::Bank => directory
                .evictions_filtered_with(group, target, last_read, running, |record| {
                    slot_reuse[group].get(record).copied() == Some(crate::experts::transport::SlotReuse::Reusable)
                })
                .into_iter()
                .map(|record| u32::try_from(record).expect("bank records fit u32"))
                .collect::<Vec<_>>(),
            Evicting::Landed => directory.host_evictions_filtered(group, u32::try_from(target).expect("host records fit u32"), skip_landed_protected),
        };
        let most = (0..groups).map(|group| evictable(group, 0).len()).collect::<Vec<_>>();
        let Some((slots, targets)) = deepest(candidates, |group, records| held(group).saturating_sub(records) <= most[group], groups) else {
            let eventually = (0..groups)
                .map(|group| match evicting {
                    Evicting::Bank => directory.eventually_evictable_bank_records(group, |record| {
                        slot_reuse[group].get(record).copied() == Some(crate::experts::transport::SlotReuse::Quarantined)
                    }),
                    Evicting::Landed => held(group),
                })
                .collect::<Vec<_>>();
            return Ok(if deepest(candidates, |group, records| held(group).saturating_sub(records) <= eventually[group], groups).is_some() {
                ShrinkOutcome::Unavailable
            } else {
                ShrinkOutcome::AtFloor
            });
        };
        let evicted = targets.iter().enumerate().map(|(group, &target)| evictable(group, target)).collect::<Vec<_>>();
        // An expert the chain's steps routed at its layer stays mapped for
        // them, unmapped from the first step not yet begun; any other leaves
        // from the chain's first step.
        let scratch = &self.scratch;
        let leaves_first = |(layer, expert): (usize, usize)| chain.filter(|chain| !scratch.routed(chain.first(), layer, expert)).map(UnmapStep::from);
        let landed_views = match evicting {
            Evicting::Bank => {
                let (directory, steps) = (&mut self.core.directory, &self.core.steps);
                let records = evicted.iter().map(|records| records.iter().map(|&record| record as usize).collect::<Vec<_>>()).collect::<Vec<_>>();
                // A victim whose exit writes it back holds its record until
                // the copy ends: the shrink waits for write-backs to drain.
                if !steps.unbegun(|at| directory.evict(&records, last_read, |staged| leaves_first(staged).map_or(at.into(), |first| first.min(at.into())), at)) {
                    return Ok(if directory.backs_queued().is_empty() && directory.backing().is_empty() {
                        ShrinkOutcome::Unavailable
                    } else {
                        ShrinkOutcome::WritingBack
                    });
                }
                None
            }
            Evicting::Landed => {
                // The views without the evicted records are formed first, so a
                // refusal changes nothing.
                let views = self.core.has_tier().then(|| self.core.tier_views(&evicted)).transpose()?;
                let directory = &mut self.core.directory;
                for (group, records) in evicted.iter().enumerate() {
                    directory.evict_host(group, records, leaves_first);
                    for &record in records {
                        self.shared.transport.bump_source_generation(group, record as usize);
                    }
                }
                views
            }
        };
        // Drain host store buffers before sampling `next_unbegun` so every step
        // begun after this point is guaranteed to observe the unmap stores, and
        // once `frontier() >= release_at` every step (including its CPU site
        // requests and boundary-parked GPU batches) that could have resolved an
        // evicted record has ended.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let release_at = self.shared.steps.next_unbegun();
        if let Some(views) = landed_views {
            if self.shared.steps.frontier() >= release_at {
                self.address_tier(views);
            } else {
                self.deferred_tier_views.push((release_at, evicted.clone()));
            }
        }
        let decided = chain.and_then(|chain| self.scratch.decided(chain.first()));
        Ok(ShrinkOutcome::Evicted(Evicted { slots, records: evicted, decided, release_at, trip: trip() }))
    }
}

/// The deepest of `candidates` whose records each of the `groups` groups
/// may evict down to (`fits(group, records)`): its slots and each group's
/// records.
fn deepest(candidates: &Candidates, fits: impl Fn(usize, usize) -> bool, groups: usize) -> Option<(usize, Vec<usize>)> {
    (0..candidates.count()).rev().map(|index| candidates.slots(index)).find_map(|slots| {
        let records = (candidates.records)(slots);
        assert_eq!(records.len(), groups, "a candidate names each group's records");
        records.iter().enumerate().all(|(group, &records)| fits(group, records)).then_some((slots, records))
    })
}
