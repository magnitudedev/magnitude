//! The worker pool of one CPU device: its participants, job publication,
//! work-item claiming, and the barriers participants meet at.
//!
//! The pool has one participant per performance core the process may keep
//! busy ([`crate::open_host`]). The submitting thread is participant 0 and works
//! alongside the pool's threads (participants 1..): a job runs on every
//! participant and the submitter returns once every participant has left
//! it, so the frame, buffer table, words and scratch the job borrows stay
//! valid for its duration.
//!
//! Two kinds of job run on the pool:
//!
//! - one compiled launch ([`Workers::run`]): participants form teams of the
//!   launch's workgroup thread count; each team claims workgroups from the
//!   launch's counter, its members running one thread of the workgroup each;
//! - a sequence of authored native launches ([`Workers::run_native`]): every
//!   participant walks the steps in order; a step's participants (at most
//!   its item count) claim its work items from its counter and meet the next
//!   step's participants at a barrier after it. A whole native graph
//!   therefore wakes the pool once.
//!
//! Waiting participants spin for a short, fixed bound and then park. Job
//! state, counters and scratch are owned by the pool and reused.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::Thread;

use crate::buffer::WritableBuffer;
use seismic_native_target::errors::ExecutionError;
use seismic_memory::entry::Entry;
use crate::profile::SCRATCH_ALIGNMENT;

/// Chunks each active participant's share of a native step's items is split
/// into: fewer, larger chunks keep a participant streaming adjacent rows;
/// more chunks let faster participants take over a slower one's work.
const CLAIMS_PER_PARTICIPANT: u64 = 4;
/// Iterations a waiting participant spins on the condition.
const SPIN_LIMIT: u32 = 1 << 10;
/// Further checks, each after yielding the core, before it parks. Yielding
/// lets a descheduled participant, which every waiter depends on, run when
/// the host is oversubscribed.
const YIELD_LIMIT: u32 = 1 << 8;

/// Restores the caller's floating environment after forcing the reference
/// recipe's primitive contract: round-to-nearest-even, gradual underflow and
/// non-canonicalized NaNs. Every participant enters this guard before native
/// code.
struct StrictFloatEnvironment {
    saved: u64,
}

impl StrictFloatEnvironment {
    #[cfg(target_arch = "x86_64")]
    fn enter() -> Self {
        // MXCSR: DAZ=6, rounding-control=13..14, FTZ=15.
        let saved = unsafe { core::arch::x86_64::_mm_getcsr() };
        let strict = saved & !((1 << 6) | (3 << 13) | (1 << 15));
        unsafe { core::arch::x86_64::_mm_setcsr(strict) };
        Self {
            saved: u64::from(saved),
        }
    }
    #[cfg(target_arch = "aarch64")]
    fn enter() -> Self {
        let saved: u64;
        unsafe { core::arch::asm!("mrs {saved}, fpcr", saved = out(reg) saved) };
        // FPCR: FZ16=19, rounding-mode=22..23, FZ=24, DN=25.
        let strict = saved & !((1 << 19) | (3 << 22) | (1 << 24) | (1 << 25));
        unsafe { core::arch::asm!("msr fpcr, {strict}", strict = in(reg) strict) };
        Self { saved }
    }
}

/// Enter the same language arithmetic environment as pool participants
/// when a caller already owns the worker executing a compiled grid.
pub fn on_caller_thread<T>(execute: impl FnOnce() -> T) -> T {
    let _strict = StrictFloatEnvironment::enter();
    execute()
}

impl Drop for StrictFloatEnvironment {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_setcsr(self.saved as u32)
        };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("msr fpcr, {saved}", saved = in(reg) self.saved)
        };
    }
}

/// What a compiled kernel receives: the launch's bound buffer table (one
/// address per binding slot), the word table (nat/scalar arguments, view
/// geometry, local geometry, grid and workgroup sizes), and the result
/// slot words the elected participant writes.
#[repr(C)]
pub struct LaunchFrame {
    pub buffers: *const *mut u8,
    pub words: *const u64,
    pub results: *mut u64,
}

/// The compiled entry of one kernel: frame, team barrier, linear workgroup
/// index, linear local index, and the workgroup, participant, and register
/// scratch bases.
pub type LaunchEntry = unsafe extern "C-unwind" fn(
    *const LaunchFrame,
    *const TeamBarrier,
    u64,
    u64,
    *mut u8,
    *mut u8,
    *mut u8,
);

// ---------------------------------------------------------------------------
// Team barrier
// ---------------------------------------------------------------------------

struct BarrierState {
    arrived: usize,
    generation: u64,
    cancelled: bool,
}

/// A reusable barrier over the members of one team.
pub struct TeamBarrier {
    state: Mutex<BarrierState>,
    released: Condvar,
    /// Members of the current workgroup; `1` short-circuits every wait.
    size: AtomicUsize,
    /// Fast-path mirror of `BarrierState::cancelled`, always mutated under
    /// `self.state` so `cancel` can never lose a wakeup against `wait`.
    cancelled: AtomicBool,
}

impl TeamBarrier {
    fn new() -> Self {
        Self {
            state: Mutex::new(BarrierState {
                arrived: 0,
                generation: 0,
                cancelled: false,
            }),
            released: Condvar::new(),
            size: AtomicUsize::new(1),
            cancelled: AtomicBool::new(false),
        }
    }

    fn lock(&self) -> MutexGuard<'_, BarrierState> {
        // Cancellation retains and rethrows the original panic on the
        // submitting thread. Recovering this bookkeeping guard is safe: a
        // cancelled generation is never resumed and reset replaces its
        // arrival count before reuse.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn reset(&self, members: usize) {
        let mut state = self.lock();
        state.arrived = 0;
        state.cancelled = false;
        self.cancelled.store(false, Ordering::Release);
        self.size.store(members, Ordering::Release);
    }

    fn cancel(&self) {
        let mut state = self.lock();
        state.cancelled = true;
        self.cancelled.store(true, Ordering::Release);
        self.released.notify_all();
    }

    /// Returns false when another participant cancelled the current launch.
    fn wait(&self) -> bool {
        if self.cancelled.load(Ordering::Acquire) {
            return false;
        }
        if self.size.load(Ordering::Acquire) == 1 {
            return true;
        }
        let mut state = self.lock();
        if state.cancelled {
            return false;
        }
        state.arrived += 1;
        if state.arrived >= self.size.load(Ordering::Acquire) {
            state.arrived = 0;
            state.generation += 1;
            self.released.notify_all();
            return true;
        }
        let generation = state.generation;
        while state.generation == generation && !state.cancelled {
            // Cancellation retains the original panic payload on `Shared`.
            // Recovering a poisoned bookkeeping guard lets every peer
            // observe cancellation and leave instead of manufacturing a
            // second panic that could strand the team.
            state = self
                .released
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        !state.cancelled
    }
}

/// Discards the instructions this core fetched before it observed the
/// launch it is about to run. The launch's kernel may be code compiled at
/// an address this core ran other code at: compilation invalidated the
/// instruction caches (`CoherentCode`), but on aarch64 a core only stops
/// executing what it already fetched at a context synchronization, which a
/// participant that spun rather than parked has not passed. x86 instruction
/// fetch is coherent with data writes.
fn synchronize_instructions() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: an instruction synchronization barrier has no operands.
    unsafe {
        core::arch::asm!("isb")
    };
}

/// The host entry a workgroup barrier compiles to.
pub(crate) extern "C" fn seismic_cpu_barrier(team: *const TeamBarrier) -> i32 {
    // The kernel received this pointer from the participant that runs it;
    // the team outlives the job.
    i32::from(!unsafe { &*team }.wait())
}

// ---------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------

struct Team {
    /// Synchronizes the claim step; never left.
    claim: TeamBarrier,
    /// The workgroup's barrier; reset per workgroup, left on early exit.
    kernel: TeamBarrier,
    current: AtomicU64,
}

/// Work every participant runs its share of.
trait Job: Sync {
    /// Participant `ordinal`'s share. Returns when the participant's part of
    /// the job is complete or the job was cancelled.
    fn run(&self, shared: &Shared, ordinal: usize);
}

/// A job published to the pool's threads, and its submitter, as whose a
/// panic of the job ends ([`seismic_threads::Submitter`]). The submitter
/// keeps the pointee alive until every thread has left it.
#[derive(Clone, Copy)]
struct Published(*const (dyn Job + 'static), seismic_threads::Submitter);

/// Bits of [`Shared::published`] holding the participant count of the job.
const PARTICIPANT_BITS: u32 = 16;

struct Shared {
    participants: usize,
    /// On Linux SMT hosts where the process's allowed CPU mask spans at least
    /// `participants` distinct physical cores, one logical CPU per distinct
    /// physical core so participants 0..participants never co-schedule onto
    /// sibling hyperthreads (avoiding 2x L1D/L2 and AMX TMUL contention).
    #[cfg(target_os = "linux")]
    pinned_cpus: Option<Vec<usize>>,
    /// The latest job publication: its epoch (incremented once per
    /// published job) above [`PARTICIPANT_BITS`], and the participants it
    /// runs on below. One word, so a thread never pairs one job's epoch with
    /// another job's participant count.
    published: AtomicU64,
    /// The current job; written by the submitter before `published`
    /// advances and read by its participants after they observe the advance.
    job: UnsafeCell<Option<Published>>,
    /// Pool threads that have not yet left the current job.
    remaining: AtomicUsize,
    cancelled: AtomicBool,
    panic: Mutex<Option<seismic_threads::Panic>>,
    shutdown: AtomicBool,
    /// Whether each participant is parked, or about to park, in `wait_until`.
    parked: Vec<AtomicBool>,
    /// Participant 0's thread for the current job.
    submitter: Mutex<Option<Thread>>,
    /// Participants 1.. .
    threads: OnceLock<Vec<Thread>>,
    teams: Vec<Team>,
}

// SAFETY: `job` is written only by the submitter while no pool thread is in
// a job (`remaining == 0`), and published to the threads through the SeqCst
// `epoch` advance that follows the write. The pointee is `Sync`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    /// Spins, then yields, until `ready`; then parks participant `ordinal`
    /// until `ready`. An idle pool thread waits the same way for the next
    /// job, so back-to-back jobs find it running where it ran before.
    fn wait_until(&self, ordinal: usize, ready: impl Fn() -> bool) {
        for _ in 0..SPIN_LIMIT {
            if ready() {
                return;
            }
            std::hint::spin_loop();
        }
        for _ in 0..YIELD_LIMIT {
            if ready() {
                return;
            }
            std::thread::yield_now();
        }
        self.park_until(ordinal, ready);
    }

    /// Parks participant `ordinal` until `ready`. Every writer of a condition
    /// a participant waits on publishes it with a SeqCst store and then
    /// wakes the participants that wait on it.
    fn park_until(&self, ordinal: usize, ready: impl Fn() -> bool) {
        loop {
            self.parked[ordinal].store(true, Ordering::SeqCst);
            if ready() {
                self.parked[ordinal].store(false, Ordering::SeqCst);
                return;
            }
            #[cfg(test)]
            tests::PARKS.fetch_add(1, Ordering::Relaxed);
            std::thread::park();
            if ready() {
                self.parked[ordinal].store(false, Ordering::SeqCst);
                return;
            }
        }
    }

    /// Unparks every parked participant.
    fn wake(&self) {
        self.wake_range(0..self.participants);
    }

    /// Unparks the parked participants among `ordinals`.
    fn wake_range(&self, ordinals: std::ops::Range<usize>) {
        for ordinal in ordinals {
            if self.parked[ordinal].swap(false, Ordering::SeqCst) {
                self.thread(ordinal).unpark();
            }
        }
    }

    fn thread(&self, ordinal: usize) -> Thread {
        if ordinal == 0 {
            self.submitter
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .expect("participant 0 parks only inside a job")
        } else {
            self.threads
                .get()
                .expect("pool threads are registered before any job")[ordinal - 1]
                .clone()
        }
    }

    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Records the first panic of the job and makes every participant leave.
    fn cancel(&self, payload: seismic_threads::Panic) {
        {
            let mut panic = self
                .panic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if panic.is_none() {
                *panic = Some(payload);
            }
        }
        self.cancelled.store(true, Ordering::SeqCst);
        for team in &self.teams {
            team.claim.cancel();
            team.kernel.cancel();
        }
        self.wake();
    }

    /// Runs participant `ordinal`'s share of `job` for `submitter` in the
    /// strict floating environment, cancelling the job if it panics: a panic
    /// its submitter unwinds from, since one whose process ends never
    /// returns here.
    fn participate(&self, job: &dyn Job, ordinal: usize, submitter: seismic_threads::Submitter) {
        let result = submitter.run(|| {
            let _strict_float = StrictFloatEnvironment::enter();
            job.run(self, ordinal);
        });
        if let Err(panic) = result {
            self.cancel(panic);
        }
    }
}

fn work(shared: &Shared, ordinal: usize) {
    prefer_performance_cores();
    #[cfg(target_os = "linux")]
    if let Some(cpu) = shared.pinned_cpu(ordinal) {
        seismic_threads::affinity::pin_if_permitted(&[cpu]);
    }
    let mut seen = 0u64;
    loop {
        shared.wait_until(ordinal, || {
            shared.published.load(Ordering::SeqCst) >> PARTICIPANT_BITS != seen
                || shared.shutdown.load(Ordering::SeqCst)
        });
        if shared.shutdown.load(Ordering::SeqCst) {
            return;
        }
        let published = shared.published.load(Ordering::SeqCst);
        seen = published >> PARTICIPANT_BITS;
        if ordinal as u64 >= published & ((1 << PARTICIPANT_BITS) - 1) {
            // Not a participant of this job; it was not woken for it.
            continue;
        }
        // SAFETY: the submitter wrote the job before publishing it and
        // keeps it alive until `remaining`, which counts this thread,
        // reaches zero.
        let Published(job, submitter) = unsafe { *shared.job.get() }.expect("a publication carries a job");
        shared.participate(unsafe { &*job }, ordinal, submitter);
        if shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
            shared.wake_range(0..1);
        }
    }
}

/// Grow `scratch` to at least `bytes`, a new buffer charged to `entry`.
fn grow(scratch: &mut Option<WritableBuffer>, bytes: u64, entry: &Arc<dyn Entry>) -> Result<(), ExecutionError> {
    if scratch
        .as_ref()
        .is_some_and(|scratch| scratch.len() >= bytes)
    {
        return Ok(());
    }
    *scratch = Some(WritableBuffer::new(bytes, SCRATCH_ALIGNMENT, entry)?);
    Ok(())
}

fn scratch_pointer(scratch: &Option<WritableBuffer>) -> *mut u8 {
    scratch
        .as_ref()
        .map(|scratch| scratch.data_pointer_mut())
        .unwrap_or(std::ptr::NonNull::<u8>::dangling().as_ptr())
}

/// One participant's scratch of each class, with its current base address.
struct Scratch {
    buffer: Option<WritableBuffer>,
    base: *mut u8,
}

impl Scratch {
    fn new() -> Self {
        Self {
            buffer: None,
            base: std::ptr::NonNull::<u8>::dangling().as_ptr(),
        }
    }

    fn grow(&mut self, bytes: u64, entry: &Arc<dyn Entry>) -> Result<(), ExecutionError> {
        grow(&mut self.buffer, bytes, entry)?;
        self.base = scratch_pointer(&self.buffer);
        Ok(())
    }
}

/// One launch of a sequence of authored native launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeStep {
    /// Independent work items.
    pub items: u64,
    /// Private bytes each item receives.
    pub shared_bytes: u64,
    /// Participants that may claim the step's items, in `1..=count()`. No
    /// more participants than items take part.
    pub workers: usize,
}

impl NativeStep {
    /// Participants `0..active()` claim the step's items.
    fn active(&self) -> usize {
        self.workers
            .min(usize::try_from(self.items).unwrap_or(usize::MAX))
            .max(1)
    }
}

/// A sequence of authored native launches, each depending on the ones
/// before it.
pub trait NativeSteps: Sync {
    fn count(&self) -> usize;
    /// Step `index`; its `items` the most it runs, which fixes its
    /// participants before any step runs.
    fn step(&self, index: usize) -> NativeStep;
    /// The items step `index` runs, at most its `items`: read once every
    /// earlier step completed, so an earlier step may have written them.
    fn items(&self, index: usize) -> u64 {
        self.step(index).items
    }
    /// Runs work item `item` of step `index` with its private bytes.
    fn run(&self, index: usize, item: u64, shared: &mut [u8]);
}

/// Per-step state of a native job, reset before each job.
struct StepState {
    /// Next unclaimed item.
    claimed: AtomicU64,
    /// Participants that have arrived at the boundary after the step.
    arrived: AtomicUsize,
}

struct NativeJob<'a> {
    steps: &'a dyn NativeSteps,
    state: &'a [StepState],
    /// Private-bytes base of each participant, grown to every step's size.
    scratch: &'a [*mut u8],
}

// SAFETY: participant `ordinal` alone writes through `scratch[ordinal]`.
unsafe impl Sync for NativeJob<'_> {}

impl NativeJob<'_> {
    /// The boundary after step `index`: the participants of that step and
    /// of the next one meet, so the next step's participants see every
    /// write of that step. Others pass by; each boundary has its own count,
    /// so a participant that passes one cannot be counted at another. Every
    /// boundary includes participant 0, which chains the boundaries in step
    /// order. Returns false when the job was cancelled.
    fn boundary(&self, shared: &Shared, ordinal: usize, index: usize, active: usize) -> bool {
        let meeting = active.max(self.steps.step(index + 1).active());
        if ordinal >= meeting {
            return !shared.cancelled();
        }
        let arrived = &self.state[index].arrived;
        if arrived.fetch_add(1, Ordering::SeqCst) + 1 == meeting {
            shared.wake_range(0..meeting);
        } else {
            shared.wait_until(ordinal, || {
                arrived.load(Ordering::SeqCst) == meeting || shared.cancelled()
            });
        }
        !shared.cancelled()
    }
}

impl Job for NativeJob<'_> {
    fn run(&self, shared: &Shared, ordinal: usize) {
        let count = self.steps.count();
        for index in 0..count {
            let step = self.steps.step(index);
            let active = step.active();
            if ordinal < active {
                // SAFETY: the pool grew this participant's scratch to at
                // least `shared_bytes` before publishing the job.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.scratch[ordinal],
                        step.shared_bytes as usize,
                    )
                };
                // Items run in contiguous chunks of about a quarter of a
                // participant's share: consecutive items stream adjacent
                // weight rows, which a participant's prefetchers follow,
                // while later chunks still balance the load. Participant
                // `ordinal` owns chunk `ordinal`; the chunks past the first
                // `active` are claimed. A step with no more chunks than
                // participants touches no shared counter.
                let items = self.steps.items(index);
                // One preassigned range per participant needs no shared claims.
                if items == active as u64 {
                    if !shared.cancelled() {
                        self.steps.run(index, ordinal as u64, bytes);
                    }
                } else {
                    let chunk = (items / (active as u64 * CLAIMS_PER_PARTICIPANT)).max(1);
                    let chunks = items.div_ceil(chunk);
                    let mut claim = ordinal as u64;
                    while claim < chunks && !shared.cancelled() {
                        let first = claim * chunk;
                        for item in first..(first + chunk).min(items) {
                            self.steps.run(index, item, bytes);
                        }
                        claim =
                            active as u64 + self.state[index].claimed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            if index + 1 < count && !self.boundary(shared, ordinal, index, active) {
                return;
            }
        }
    }
}

struct LaunchJob {
    entry: LaunchEntry,
    frame: *const LaunchFrame,
    workgroups: u64,
    team_size: usize,
    teams: usize,
    next: AtomicU64,
    team_scratch: *const *mut u8,
    worker_scratch: *const *mut u8,
    register_scratch: *const *mut u8,
}

// SAFETY: the frame and scratch tables outlive the job; each participant
// writes only its own participant and register scratch and its team's
// workgroup scratch, as the compiled plan addresses them.
unsafe impl Sync for LaunchJob {}

impl Job for LaunchJob {
    fn run(&self, shared: &Shared, ordinal: usize) {
        let team = ordinal / self.team_size;
        let member = (ordinal % self.team_size) as u64;
        if team >= self.teams {
            return;
        }
        synchronize_instructions();
        let team_state = &shared.teams[team];
        let (team_scratch, my_scratch, my_registers) = unsafe {
            (
                *self.team_scratch.add(team),
                *self.worker_scratch.add(ordinal),
                *self.register_scratch.add(ordinal),
            )
        };
        if self.team_size == 1 {
            while !shared.cancelled() {
                let workgroup = self.next.fetch_add(1, Ordering::Relaxed);
                if workgroup >= self.workgroups {
                    break;
                }
                unsafe {
                    (self.entry)(
                        self.frame,
                        &team_state.kernel,
                        workgroup,
                        0,
                        team_scratch,
                        my_scratch,
                        my_registers,
                    )
                };
            }
            return;
        }
        loop {
            if !team_state.claim.wait() {
                break;
            }
            if member == 0 {
                team_state.kernel.reset(self.team_size);
                team_state
                    .current
                    .store(self.next.fetch_add(1, Ordering::Relaxed), Ordering::Release);
            }
            if !team_state.claim.wait() {
                break;
            }
            let workgroup = team_state.current.load(Ordering::Acquire);
            if workgroup >= self.workgroups {
                break;
            }
            unsafe {
                (self.entry)(
                    self.frame,
                    &team_state.kernel,
                    workgroup,
                    member,
                    team_scratch,
                    my_scratch,
                    my_registers,
                )
            };
            if shared.cancelled() {
                break;
            }
        }
    }
}

/// The participants of one CPU device.
pub struct Workers {
    shared: Arc<Shared>,
    /// Physical-core participant count reported as the CPU device's `units`.
    physical: usize,
    pub(crate) sibling_owners: Arc<[u32]>,
    threads: Vec<std::thread::JoinHandle<()>>,
    team_scratch: Vec<Scratch>,
    worker_scratch: Vec<Scratch>,
    register_scratch: Vec<Scratch>,
    /// Base addresses of the scratch above, in participant order.
    team_bases: Vec<*mut u8>,
    worker_bases: Vec<*mut u8>,
    register_bases: Vec<*mut u8>,
    /// Per-step state for the largest native job so far.
    steps: Vec<StepState>,
}

// SAFETY: the base tables mirror the owned scratch buffers; the pool is
// driven through `&mut self` by one submitter at a time.
unsafe impl Send for Workers {}

/// A pool the process's CPU devices share, one job at a time
/// ([`crate::open_host`]). A job that panics is resumed on its submitter
/// only after every participant has left it, and every job sets up the
/// state it runs from, so the pool is as ready for the next job as after
/// one that returned: the panic is that job's alone, and the lock does not
/// pass it on to every later user of the pool as poison.
pub struct SharedWorkers(Mutex<Workers>);

impl SharedWorkers {
    pub fn new(workers: Workers) -> Self {
        Self(Mutex::new(workers))
    }

    /// The pool, once no other job holds it.
    pub fn lock(&self) -> MutexGuard<'_, Workers> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Why a launch could not be submitted to the pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchFailure {
    /// Workgroup or participant scratch could not be grown to the launch's
    /// size: its entry refused it, or the host did.
    Scratch(ExecutionError),
}

impl Workers {
    /// A pool of `count` participants (at least one): the submitting thread
    /// and `count - 1` pool threads.
    pub fn new(count: usize) -> Result<Self, std::io::Error> {
        let count = count.clamp(1, seismic_lang::cpu::CPU_MAX_UNITS as usize);
        #[cfg(target_os = "linux")]
        let pinned = distinct_physical_cpus(count);
        #[cfg(not(target_os = "linux"))]
        let pinned: Option<Vec<usize>> = None;
        Self::build(count, Vec::new(), pinned)
    }

    /// A host pool of `physical` physical-core participants plus any available
    /// SMT sibling participants, ordered by their physical core.
    pub(crate) fn new_host(physical: usize, max_units: usize) -> Result<Self, std::io::Error> {
        assert!(max_units <= seismic_lang::cpu::CPU_MAX_UNITS as usize);
        assert!((1..=max_units).contains(&physical));
        #[cfg(target_os = "linux")]
        let (owners, pinned) = match seismic_threads::affinity::physical_then_smt_placement(physical, max_units) {
            Some((cpus, owners)) => (owners, Some(cpus)),
            None => (Vec::new(), distinct_physical_cpus(physical)),
        };
        #[cfg(not(target_os = "linux"))]
        let (owners, pinned) = (Vec::new(), None);
        Self::build(physical, owners, pinned)
    }

    fn build(physical: usize, owners: Vec<u32>, pinned: Option<Vec<usize>>) -> Result<Self, std::io::Error> {
        let count = physical + owners.len();
        const _: () = assert!(seismic_lang::cpu::CPU_MAX_UNITS < 1 << PARTICIPANT_BITS);
        #[cfg(not(target_os = "linux"))]
        let _ = pinned;
        let shared = Arc::new(Shared {
            participants: count,
            #[cfg(target_os = "linux")]
            pinned_cpus: pinned,
            published: AtomicU64::new(0),
            job: UnsafeCell::new(None),
            remaining: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            panic: Mutex::new(None),
            shutdown: AtomicBool::new(false),
            parked: (0..count).map(|_| AtomicBool::new(false)).collect(),
            submitter: Mutex::new(None),
            threads: OnceLock::new(),
            teams: (0..count)
                .map(|_| Team {
                    claim: TeamBarrier::new(),
                    kernel: TeamBarrier::new(),
                    current: AtomicU64::new(0),
                })
                .collect(),
        });
        // Own each started worker before the next spawn can fail. Drop
        // can shut down a partial pool even before publication is ready.
        let dangling = || vec![std::ptr::NonNull::<u8>::dangling().as_ptr(); count];
        let mut pool = Workers {
            shared,
            physical,
            sibling_owners: owners.into(),
            threads: Vec::with_capacity(count - 1),
            team_scratch: (0..count).map(|_| Scratch::new()).collect(),
            worker_scratch: (0..count).map(|_| Scratch::new()).collect(),
            register_scratch: (0..count).map(|_| Scratch::new()).collect(),
            team_bases: dangling(),
            worker_bases: dangling(),
            register_bases: dangling(),
            steps: Vec::new(),
        };

        for ordinal in 1..count {
            let shared = pool.shared.clone();
            let thread = seismic_threads::spawn(format!("seismic-cpu-{ordinal}"), move || work(&shared, ordinal))?;
            pool.threads.push(thread);
        }
        pool.shared
            .threads
            .set(
                pool.threads
                    .iter()
                    .map(|thread| thread.thread().clone())
                    .collect(),
            )
            .unwrap_or_else(|_| unreachable!("registered once, here"));
        Ok(pool)
    }

    /// Physical-core participants, the submitting thread included.
    pub fn count(&self) -> usize {
        self.physical
    }

    /// Total participants including SMT siblings, when present.
    pub fn smt_count(&self) -> usize {
        self.shared.participants
    }

    /// Runs `job` on participants `0..participants` (the submitter and the
    /// first `participants - 1` pool threads, which alone are woken); returns
    /// after all have left it, resuming the first panic of any participant.
    fn execute(&self, job: &dyn Job, participants: usize) {
        let shared = &*self.shared;
        debug_assert!((1..=shared.participants).contains(&participants));
        shared.cancelled.store(false, Ordering::SeqCst);
        *shared
            .submitter
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::thread::current());
        let pool = participants > 1;
        let submitter = seismic_threads::Submitter::here();
        if pool {
            // SAFETY: no pool thread is in a job (`remaining` is zero), and
            // `job` outlives the wait for `remaining` below. Only the
            // lifetime is erased; the pointer is cleared before returning.
            let job: *const (dyn Job + '_) = job;
            let job: *const (dyn Job + 'static) = unsafe { std::mem::transmute(job) };
            unsafe { *shared.job.get() = Some(Published(job, submitter)) };
            shared.remaining.store(participants - 1, Ordering::SeqCst);
            let epoch =
                (shared.published.load(Ordering::SeqCst) >> PARTICIPANT_BITS).wrapping_add(1);
            shared.published.store(
                epoch << PARTICIPANT_BITS | participants as u64,
                Ordering::SeqCst,
            );
            shared.wake_range(1..participants);
        }
        with_submitter_class(shared, pool, || {
            shared.participate(job, 0, submitter);
        });
        if pool {
            shared.wait_until(0, || shared.remaining.load(Ordering::SeqCst) == 0);
            unsafe { *shared.job.get() = None };
        }
        let panic = shared
            .panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(panic) = panic {
            panic.resume();
        }
    }

    /// Runs `workgroups` workgroups of `team_size` threads each and returns
    /// after all complete. `team_size` is at most the participant count: the
    /// profile bounds every workgroup by it, so a larger value contradicts
    /// the private prepared-kernel constructor (§13.3.6). Scratch the launch
    /// grows is charged to `charged`, and held by the pool.
    pub fn run(
        &mut self,
        charged: &Arc<dyn Entry>,
        entry: LaunchEntry,
        frame: &LaunchFrame,
        workgroups: u64,
        team_size: u64,
        workgroup_scratch_bytes: u64,
        participant_scratch_bytes: u64,
        register_scratch_bytes: u64,
    ) -> Result<(), LaunchFailure> {
        if workgroups == 0 || team_size == 0 {
            return Ok(());
        }
        let participants = self.count();
        let team_size = match usize::try_from(team_size) {
            Ok(size) if size <= participants => size,
            _ => panic!(
                "PreparedKernel coverage invariant violated: a launch asks for {team_size} workgroup threads on a profile of {participants} workers"
            ),
        };
        let teams =
            (participants / team_size).min(usize::try_from(workgroups).unwrap_or(usize::MAX));
        for (scratch, base) in self
            .team_scratch
            .iter_mut()
            .zip(&mut self.team_bases)
            .take(teams)
        {
            scratch
                .grow(workgroup_scratch_bytes, charged)
                .map_err(LaunchFailure::Scratch)?;
            *base = scratch.base;
        }
        let members = teams * team_size;
        for (scratch, base) in self
            .worker_scratch
            .iter_mut()
            .zip(&mut self.worker_bases)
            .take(members)
        {
            scratch
                .grow(participant_scratch_bytes, charged)
                .map_err(LaunchFailure::Scratch)?;
            *base = scratch.base;
        }
        for (scratch, base) in self
            .register_scratch
            .iter_mut()
            .zip(&mut self.register_bases)
            .take(members)
        {
            scratch
                .grow(register_scratch_bytes, charged)
                .map_err(LaunchFailure::Scratch)?;
            *base = scratch.base;
        }
        for team in self.shared.teams.iter().take(teams) {
            team.claim.reset(team_size);
            team.kernel.reset(team_size);
            team.current.store(0, Ordering::Release);
        }
        self.execute(
            &LaunchJob {
                entry,
                frame,
                workgroups,
                team_size,
                teams,
                next: AtomicU64::new(0),
                team_scratch: self.team_bases.as_ptr(),
                worker_scratch: self.worker_bases.as_ptr(),
                register_scratch: self.register_bases.as_ptr(),
            },
            members,
        );
        Ok(())
    }

    /// Runs `steps` in order as one job and returns after all complete: the
    /// participants of each step claim its items and meet the next step's
    /// participants after it. Only the participants some step uses are
    /// woken; a job whose steps each have one runs on the submitter alone.
    /// Scratch the job grows is charged to `charged`, and held by the pool.
    pub fn run_native(&mut self, charged: &Arc<dyn Entry>, steps: &dyn NativeSteps) -> Result<(), LaunchFailure> {
        let count = steps.count();
        if count == 0 {
            return Ok(());
        }
        let participants = self.smt_count();
        let mut max_at = [0u64; seismic_lang::cpu::CPU_MAX_UNITS as usize];
        let mut max_scratch_participant = 0usize;
        let mut max_active = 1usize;
        for index in 0..count {
            let step = steps.step(index);
            assert!(
                (1..=participants).contains(&step.workers),
                "a native step asks for {} workers on a pool of {participants}",
                step.workers
            );
            let active = step.active();
            max_active = max_active.max(active);
            if step.shared_bytes > 0 {
                max_at[active - 1] = max_at[active - 1].max(step.shared_bytes);
                max_scratch_participant = max_scratch_participant.max(active);
            }
        }
        let mut suffix_max = 0u64;
        for ordinal in (0..max_scratch_participant).rev() {
            suffix_max = suffix_max.max(max_at[ordinal]);
            if suffix_max > 0 {
                self.worker_scratch[ordinal]
                    .grow(suffix_max, charged)
                    .map_err(LaunchFailure::Scratch)?;
                self.worker_bases[ordinal] = self.worker_scratch[ordinal].base;
            }
        }
        if self.steps.len() < count {
            self.steps.resize_with(count, || StepState {
                claimed: AtomicU64::new(0),
                arrived: AtomicUsize::new(0),
            });
        }
        for state in &self.steps[..count] {
            state.claimed.store(0, Ordering::Relaxed);
            state.arrived.store(0, Ordering::Relaxed);
        }
        self.execute(
            &NativeJob {
                steps,
                state: &self.steps[..count],
                scratch: &self.worker_bases,
            },
            max_active,
        );
        Ok(())
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for thread in &self.threads {
            thread.thread().unpark();
        }
        for thread in self.threads.drain(..) {
            thread.join().expect("a pool worker's panic ends the process");
        }
    }
}

/// Asks the scheduler to keep the calling pool thread on performance cores.
/// On macOS a thread of default quality of service may run on an efficiency
/// core, and every barrier would wait for it.
#[cfg(target_os = "macos")]
fn prefer_performance_cores() {
    // SAFETY: sets the calling thread's own class; no pointers.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0)
    };
}

#[cfg(not(target_os = "macos"))]
fn prefer_performance_cores() {}

#[cfg(target_os = "linux")]
impl Shared {
    fn pinned_cpu(&self, ordinal: usize) -> Option<usize> {
        self.pinned_cpus.as_ref().and_then(|cpus| cpus.get(ordinal).copied())
    }
}

#[cfg(target_os = "linux")]
fn distinct_physical_cpus(count: usize) -> Option<Vec<usize>> {
    seismic_threads::affinity::distinct_physical_cpus(count)
}

/// Runs `f` with the submitting thread (participant 0) kept on its
/// performance/physical core for the duration of a multi-participant job,
/// restoring its class/affinity in strict LIFO order afterwards.
fn with_submitter_class<R>(shared: &Shared, pool: bool, f: impl FnOnce() -> R) -> R {
    #[cfg(not(target_os = "linux"))]
    let _ = shared;
    if !pool {
        return f();
    }
    #[cfg(target_os = "macos")]
    {
        struct QosRestore(Option<libc::qos_class_t>);
        impl Drop for QosRestore {
            fn drop(&mut self) {
                if let Some(saved) = self.0 {
                    // SAFETY: restores the calling thread's own class.
                    unsafe { libc::pthread_set_qos_class_self_np(saved, 0) };
                }
            }
        }
        let mut current = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut priority = 0;
        // SAFETY: reads the calling thread's own class into locals.
        unsafe {
            libc::pthread_get_qos_class_np(libc::pthread_self(), &mut current, &mut priority)
        };
        let _guard = if matches!(current, libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE) {
            QosRestore(None)
        } else {
            prefer_performance_cores();
            QosRestore(Some(current))
        };
        f()
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(cpu) = shared.pinned_cpu(0) {
            seismic_threads::affinity::with_scoped_pin(&[cpu], f)
        } else {
            f()
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = shared;
        f()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the tests' scratch is charged to.
    fn charged() -> Arc<dyn Entry> {
        Arc::new(seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam))
    }

    pub(super) static PARKS: AtomicU64 = AtomicU64::new(0);

    struct Counting {
        steps: Vec<NativeStep>,
        hits: Vec<Vec<AtomicU64>>,
        /// Items of the previous step seen complete when each step starts.
        ordered: AtomicBool,
    }

    impl NativeSteps for Counting {
        fn count(&self) -> usize {
            self.steps.len()
        }
        fn step(&self, index: usize) -> NativeStep {
            self.steps[index]
        }
        fn run(&self, index: usize, item: u64, shared: &mut [u8]) {
            assert_eq!(shared.len() as u64, self.steps[index].shared_bytes);
            shared.fill(item as u8);
            if index > 0 {
                let previous = &self.hits[index - 1];
                if previous.iter().any(|hit| hit.load(Ordering::SeqCst) != 1) {
                    self.ordered.store(false, Ordering::SeqCst);
                }
            }
            self.hits[index][item as usize].fetch_add(1, Ordering::SeqCst);
        }
    }

    fn counting(workers: &Workers, sizes: &[u64]) -> Counting {
        Counting {
            steps: sizes
                .iter()
                .enumerate()
                .map(|(index, items)| NativeStep {
                    items: *items,
                    shared_bytes: 16 * index as u64,
                    workers: 1 + index % workers.count(),
                })
                .collect(),
            hits: sizes
                .iter()
                .map(|items| (0..*items).map(|_| AtomicU64::new(0)).collect())
                .collect(),
            ordered: AtomicBool::new(true),
        }
    }

    #[test]
    fn a_native_job_runs_every_item_once_in_step_order() {
        let mut workers = Workers::new(4).expect("pool");
        for round in 0..50 {
            let job = counting(&workers, &[37, 0, 5, 128, 1, 64 + round]);
            workers.run_native(&charged(), &job).expect("run");
            assert!(job.ordered.load(Ordering::SeqCst));
            for hits in &job.hits {
                assert!(hits.iter().all(|hit| hit.load(Ordering::SeqCst) == 1));
            }
        }
    }

    #[test]
    fn a_single_participant_pool_runs_on_the_submitter() {
        let mut workers = Workers::new(1).expect("pool");
        let job = counting(&workers, &[3, 4]);
        workers.run_native(&charged(), &job).expect("run");
        assert!(job
            .hits
            .iter()
            .flatten()
            .all(|hit| hit.load(Ordering::SeqCst) == 1));
    }

    #[test]
    fn a_panicking_item_is_resumed_on_the_submitter_and_the_pool_recovers() {
        struct Panicking;
        impl NativeSteps for Panicking {
            fn count(&self) -> usize {
                3
            }
            fn step(&self, _: usize) -> NativeStep {
                NativeStep {
                    items: 64,
                    shared_bytes: 0,
                    workers: 3,
                }
            }
            fn run(&self, index: usize, item: u64, _: &mut [u8]) {
                if index == 1 && item == 7 {
                    panic!("item failed");
                }
            }
        }
        // Held as the process's devices hold it: the panic unwinds through
        // the lock, and the next job still takes the pool.
        let workers = SharedWorkers::new(Workers::new(3).expect("pool"));
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            workers.lock().run_native(&charged(), &Panicking).expect("run")
        }));
        let payload = caught.expect_err("the panic reaches the submitter");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"item failed"));
        let mut workers = workers.lock();
        let job = counting(&workers, &[9, 9, 9]);
        workers.run_native(&charged(), &job).expect("run");
        assert!(job
            .hits
            .iter()
            .flatten()
            .all(|hit| hit.load(Ordering::SeqCst) == 1));
    }

    #[test]
    fn parked_participants_are_woken_for_the_next_job() {
        let mut workers = Workers::new(4).expect("pool");
        for _ in 0..3 {
            // Long enough for every pool thread to exhaust its spin and park.
            std::thread::sleep(std::time::Duration::from_millis(20));
            let job = counting(&workers, &[16, 16]);
            workers.run_native(&charged(), &job).expect("run");
            assert!(job
                .hits
                .iter()
                .flatten()
                .all(|hit| hit.load(Ordering::SeqCst) == 1));
        }
    }

    #[test]
    fn an_idle_pool_parks_every_thread() {
        let mut workers = Workers::new(4).expect("pool");
        let job = counting(&workers, &[16, 16]);
        workers.run_native(&charged(), &job).expect("run");
        let parked = || {
            workers.shared.parked[1..]
                .iter()
                .all(|parked| parked.load(Ordering::SeqCst))
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !parked() {
            assert!(
                std::time::Instant::now() < deadline,
                "an idle pool thread kept running"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    #[ignore = "measurement; run with --ignored --nocapture"]
    fn step_boundary_cost() {
        struct Tiny {
            steps: usize,
            items: u64,
            workers: usize,
        }
        impl NativeSteps for Tiny {
            fn count(&self) -> usize {
                self.steps
            }
            fn step(&self, _: usize) -> NativeStep {
                NativeStep {
                    items: self.items,
                    shared_bytes: 0,
                    workers: self.workers,
                }
            }
            fn run(&self, _: usize, item: u64, _: &mut [u8]) {
                std::hint::black_box(item);
            }
        }
        let quota = std::thread::available_parallelism().expect("host parallelism");
        let mut workers = Workers::new(quota.get()).expect("pool");
        let count = workers.count();
        for items in [2, 3, 4, 6, 8, 12] {
            // Samples of about 5 ms, as the tuner takes them.
            let job = Tiny {
                steps: 20_000,
                items,
                workers: count,
            };
            let mut samples = (0..15)
                .map(|_| {
                    let started = std::time::Instant::now();
                    workers.run_native(&charged(), &job).expect("run");
                    started.elapsed().as_secs_f64()
                })
                .collect::<Vec<_>>();
            samples.sort_by(f64::total_cmp);
            let median = samples[7];
            let mut deviations = samples
                .iter()
                .map(|sample| (sample - median).abs())
                .collect::<Vec<_>>();
            deviations.sort_by(f64::total_cmp);
            eprintln!(
                "{items} items, 20000 steps: median {:.2} ms, MAD {:.1}%, range {:.2}..{:.2} ms",
                median * 1e3,
                deviations[7] / median * 100.0,
                samples[0] * 1e3,
                samples[14] * 1e3
            );
        }
        for items in [1, 2, 3, 4, 5, 6, 8, 12, 64] {
            let job = Tiny {
                steps: 2_000,
                items,
                workers: count,
            };
            let parks = PARKS.load(Ordering::Relaxed);
            let mut samples = (0..12)
                .map(|_| {
                    let started = std::time::Instant::now();
                    workers.run_native(&charged(), &job).expect("run");
                    started.elapsed().as_secs_f64() / job.steps as f64 * 1e6
                })
                .collect::<Vec<_>>();
            samples.sort_by(f64::total_cmp);
            eprintln!(
                "{count} participants, {items:>2} items: per step min {:.2} median {:.2} max {:.2} us; parks per job {:.1}",
                samples[0],
                samples[6],
                samples[11],
                (PARKS.load(Ordering::Relaxed) - parks) as f64 / 12.0
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn submitter_affinity_coordination_singleton_disjoint_and_concurrent_place_process() {
        let Some(phys) = distinct_physical_cpus(2) else {
            return;
        };
        let mut workers = Workers::new(2).expect("pool");
        assert_eq!(workers.shared.pinned_cpu(0), Some(phys[0]));
        assert_eq!(workers.shared.pinned_cpu(1), Some(phys[1]));

        fn current_cpus() -> Vec<usize> {
            let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            assert_eq!(
                unsafe {
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut mask)
                },
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &mask) })
                .collect()
        }

        fn set_cpus(cpus: &[usize]) {
            let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            unsafe {
                libc::CPU_ZERO(&mut set);
                for &cpu in cpus {
                    libc::CPU_SET(cpu, &mut set);
                }
                assert_eq!(
                    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set),
                    0
                );
            }
        }

        struct RecordMasks {
            submitter_tid: libc::pid_t,
            submitter_cpus: Mutex<Vec<usize>>,
            worker_cpus: Mutex<Vec<usize>>,
        }
        impl NativeSteps for RecordMasks {
            fn count(&self) -> usize {
                1
            }
            fn step(&self, _: usize) -> NativeStep {
                NativeStep {
                    items: 2,
                    shared_bytes: 0,
                    workers: 2,
                }
            }
            fn run(&self, _: usize, _: u64, _: &mut [u8]) {
                let tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::pid_t;
                let cpus = current_cpus();
                if tid == self.submitter_tid {
                    *self.submitter_cpus.lock().unwrap() = cpus;
                } else {
                    *self.worker_cpus.lock().unwrap() = cpus;
                }
            }
        }

        let orig = current_cpus();
        let submitter_tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::pid_t;

        // 1. Wide mask: submitter runs with singleton mask `{phys[0]}`, worker
        //    runs with `{phys[1]}`, and submitter restores `orig` on exit.
        let wide_rec = RecordMasks {
            submitter_tid,
            submitter_cpus: Mutex::new(Vec::new()),
            worker_cpus: Mutex::new(Vec::new()),
        };
        workers.run_native(&charged(), &wide_rec).expect("run");
        assert_eq!(*wide_rec.submitter_cpus.lock().unwrap(), vec![phys[0]]);
        assert_eq!(*wide_rec.worker_cpus.lock().unwrap(), vec![phys[1]]);
        assert_eq!(current_cpus(), orig);

        // 2. Disjoint narrow mask (`{phys[1]}` only, excluding `phys[0]`):
        //    submitter stays inside `{phys[1]}` and restores cleanly.
        set_cpus(&[phys[1]]);
        let disjoint_rec = RecordMasks {
            submitter_tid,
            submitter_cpus: Mutex::new(Vec::new()),
            worker_cpus: Mutex::new(Vec::new()),
        };
        workers.run_native(&charged(), &disjoint_rec).expect("run");
        assert_eq!(*disjoint_rec.submitter_cpus.lock().unwrap(), vec![phys[1]]);
        assert_eq!(current_cpus(), vec![phys[1]]);
        set_cpus(&orig);

        // 3. Concurrent `place_process` during a job, run in an isolated child
        //    process so process-wide mask mutation never perturbs parallel tests.
        if std::env::var_os("SEISMIC_TEST_ISOLATED_PLACE_PROCESS").is_none() {
            let exe = std::env::current_exe().expect("test binary path");
            let out = std::process::Command::new(exe)
                .arg("--exact")
                .arg("workers::tests::submitter_affinity_coordination_singleton_disjoint_and_concurrent_place_process")
                .arg("--nocapture")
                .env("SEISMIC_TEST_ISOLATED_PLACE_PROCESS", "1")
                .output()
                .expect("spawn isolated place_process test");
            assert!(
                out.status.success(),
                "isolated place_process test failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            return;
        }

        // Choose a placement target strictly distinct from both `phys[0]`
        // (submitter pin) and `phys[1]` (worker pin) when >= 3 cores exist.
        let Some(phys3) = distinct_physical_cpus(3) else {
            return;
        };
        let target_cpu = phys3[2];
        assert_ne!(target_cpu, phys[0]);
        assert_ne!(target_cpu, phys[1]);

        struct ConcurrentPlace {
            in_job: Arc<std::sync::Barrier>,
            placed: Arc<AtomicBool>,
            worker_tid_mismatch: libc::pid_t,
            worker_after_place: Mutex<Vec<usize>>,
        }
        impl NativeSteps for ConcurrentPlace {
            fn count(&self) -> usize {
                1
            }
            fn step(&self, _: usize) -> NativeStep {
                NativeStep {
                    items: 2,
                    shared_bytes: 0,
                    workers: 2,
                }
            }
            fn run(&self, _: usize, _: u64, _: &mut [u8]) {
                self.in_job.wait();
                while !self.placed.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                let tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::pid_t;
                if tid != self.worker_tid_mismatch {
                    *self.worker_after_place.lock().unwrap() = current_cpus();
                }
            }
        }
        let in_job = Arc::new(std::sync::Barrier::new(3));
        let placed = Arc::new(AtomicBool::new(false));
        let conc = ConcurrentPlace {
            in_job: in_job.clone(),
            placed: placed.clone(),
            worker_tid_mismatch: submitter_tid,
            worker_after_place: Mutex::new(Vec::new()),
        };
        std::thread::scope(|scope| {
            let placer = seismic_threads::spawn_scoped(scope, "test-place-process", move || {
                in_job.wait();
                seismic_threads::affinity::place_process(&[target_cpu])
                    .expect("concurrent place_process");
                placed.store(true, Ordering::Release);
            })
            .expect("spawn placer thread");
            workers.run_native(&charged(), &conc).expect("run");
            placer.join().expect("placer thread");
        });
        assert_eq!(
            *conc.worker_after_place.lock().unwrap(),
            vec![phys[1]],
            "worker must retain its persistent physical-core pin across concurrent place_process"
        );
        assert_eq!(
            current_cpus(),
            vec![target_cpu],
            "submitter must adopt concurrent place_process mask instead of restoring stale pre-job mask"
        );
        // Restoring the process mask via `place_process(&orig)` restores `orig`.
        seismic_threads::affinity::place_process(&orig).expect("restore process placement");
        assert_eq!(current_cpus(), orig);

        // 4. Startup-race witness: if `place_process` narrows to `C` (`target_cpu`)
        //    after `B` (`phys[1]`) was selected, `pin_if_permitted(&[B])` on a
        //    newly started thread must refuse to expand back to `B`, leave the
        //    thread on `C`, and keep it movable by subsequent `place_process`.
        seismic_threads::affinity::place_process(&[target_cpu]).expect("narrow to C");
        let (obs_tx, obs_rx) = std::sync::mpsc::channel();
        let (move_tx, move_rx) = std::sync::mpsc::channel();
        let b_cpu = phys[1];
        let a_cpu = phys[0];
        let c_cpu = target_cpu;
        let (pinned, before_move, after_move) = std::thread::scope(|scope| {
            let startup_worker =
                seismic_threads::spawn_scoped(scope, "test-startup-worker", move || {
                    let pinned = seismic_threads::affinity::pin_if_permitted(&[b_cpu]);
                    let before_move = current_cpus();
                    let _ = obs_tx.send((pinned, before_move));
                    let _ = move_rx.recv();
                    current_cpus()
                })
                .expect("spawn startup_worker");
            let (pinned, before_move) = obs_rx.recv().expect("worker initial observation");
            seismic_threads::affinity::place_process(&[a_cpu]).expect("move to A");
            move_tx.send(()).expect("signal worker after move");
            let after_move = startup_worker.join().expect("startup_worker");
            (pinned, before_move, after_move)
        });
        seismic_threads::affinity::place_process(&orig).expect("restore orig");
        assert!(!pinned, "pin_if_permitted must refuse excluded CPU B after narrowing to C");
        assert_eq!(before_move, vec![c_cpu], "worker must remain on C");
        assert_eq!(
            after_move,
            vec![a_cpu],
            "unpinned worker must remain movable by subsequent place_process"
        );
        assert_eq!(current_cpus(), orig);
    }

    #[test]
    fn native_scratch_charges_only_participating_cohort() {
        // Pool of 4 participants (2 physical + 2 SMT-like cohort) under a
        // bounded charge of 700 KiB:
        //  - Step 0: 2 workers, 256 KiB shared scratch (needs 512 KiB total)
        //  - Step 1: 4 workers,  64 KiB shared scratch (adds 128 KiB for workers 2..4)
        // Charging all 4 workers the max (4 * 256 = 1024 KiB) would fail; charging
        // each participant only for steps it participates in needs 640 KiB <= 700 KiB.
        let mut workers = Workers::new(4).expect("pool");
        let tally = Arc::new(seismic_memory::entry::Tally::limited(
            seismic_topology::StoreIdentity::HostRam,
            700 * 1024,
        ));
        let entry: Arc<dyn Entry> = tally.clone();

        struct MixedCohort;
        impl NativeSteps for MixedCohort {
            fn count(&self) -> usize {
                2
            }
            fn step(&self, index: usize) -> NativeStep {
                if index == 0 {
                    NativeStep { items: 4, shared_bytes: 256 * 1024, workers: 2 }
                } else {
                    NativeStep { items: 8, shared_bytes: 64 * 1024, workers: 4 }
                }
            }
            fn run(&self, index: usize, _: u64, shared: &mut [u8]) {
                let expected = if index == 0 { 256 * 1024 } else { 64 * 1024 };
                assert_eq!(shared.len(), expected);
                shared[0] = 1;
                shared[expected - 1] = 2;
            }
        }

        workers.run_native(&entry, &MixedCohort).expect("mixed cohort fits 700 KiB cap");
        assert_eq!(tally.held(), 2 * 256 * 1024 + 2 * 64 * 1024);
    }

    #[test]
    fn team_barrier_cancel_never_loses_wakeup() {
        let barrier = Arc::new(TeamBarrier::new());
        for _ in 0..2000 {
            barrier.reset(2);
            let b = Arc::clone(&barrier);
            let waiter = std::thread::spawn(move || b.wait());
            // Race `cancel()` directly against `wait()` entering `Condvar::wait`.
            barrier.cancel();
            assert!(!waiter.join().expect("waiter must not panic"));
        }
    }

    #[test]
    fn native_job_runs_distinct_items_in_parallel_across_workers() {
        const NUM_WORKERS: usize = 4;
        struct ParallelBarrier {
            barrier: std::sync::Barrier,
            ran: AtomicUsize,
        }
        impl NativeSteps for ParallelBarrier {
            fn count(&self) -> usize {
                1
            }
            fn step(&self, _: usize) -> NativeStep {
                NativeStep {
                    items: NUM_WORKERS as u64,
                    shared_bytes: 0,
                    workers: NUM_WORKERS,
                }
            }
            fn run(&self, _: usize, _: u64, _: &mut [u8]) {
                self.ran.fetch_add(1, Ordering::Relaxed);
                // Can only unblock when all `NUM_WORKERS` participants run concurrently.
                self.barrier.wait();
            }
        }
        let mut workers = Workers::new(NUM_WORKERS).expect("pool");
        let job = ParallelBarrier {
            barrier: std::sync::Barrier::new(NUM_WORKERS),
            ran: AtomicUsize::new(0),
        };
        workers.run_native(&charged(), &job).expect("parallel native run");
        assert_eq!(job.ran.load(Ordering::Relaxed), NUM_WORKERS);
    }
}
