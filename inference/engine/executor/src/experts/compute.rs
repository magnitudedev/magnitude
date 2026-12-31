//! The host compute executor: the one owner of every host thread that does
//! a streamed load's expert work.
//!
//! Two kinds of work run on its workers:
//!
//! - **Site requests** (`site`): the device writes a layer's
//!   request into its slot, and the one worker noticing finds it by polling
//!   the sequence words and issues it to the others by one word they poll
//!   (no thread relays it, no driver call is on its path). Any worker
//!   claims any unit of a request's stages, its own shares first, so a
//!   request waits only on its own units in progress, never on a worker
//!   inside a job's piece.
//! - **Jobs** ([`Job`]): work the host submits, cut into pieces any worker
//!   runs, then ended once by the worker that ran its last piece. A file
//!   miss's landing into the tier is one (`landing::Converting`).
//!
//! The measurement job sizes the workers ([`Machine::sized`]): among the pools
//! of whole memory nodes (a thread on each performance core of a node with
//! memory, where the tier lies, within the process's affinity) under its
//! quota less the runtime's other busy threads, the one whose site request,
//! measured alone, is the fastest, of the fewest workers on a flat curve.
//! Every other thread of the process runs on the CPUs the workers' cores
//! leave, so no thread shares a core with a worker ([`ComputeThreads`]).
//! While a flight is issued
//! ([`Compute::flight`], held by each decode step of a load with a site)
//! every worker spins (the noticing one on the sequence words, the others
//! on the site's issue word): during decode the site is the
//! misses' latency, and no wake is on a request's path. With no flight
//! issued they park until a job is submitted or a flight is.
//!
//! Liveness is the protocol's (`site`): every taken request ends in an
//! answer. Teardown closes the site's issuing before it stops the workers,
//! and a worker exits only once every request issued is answered, so none
//! is left with units no worker runs. A stuck host is caught by the
//! exchange's watchdog (`exchange::Watchdog`), which reports the site's
//! state ([`Compute::report`]). A panic in a unit or piece ends the
//! process (`seismic::threads`).

use super::site::{WorkerTurn, Site, SiteLayer};
use super::source::Records;
use seismic_io::{Deadline, Want};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Host work cut into pieces: each piece runs once, on any worker, in any
/// order and concurrently with the others; then [`Self::end`] runs once,
/// on the worker that completed the last piece. A worker takes its next
/// piece from the most urgent job ([`Self::priority_key`], read lock-free as
/// it takes one, matching `Want`'s order), in submission order among the
/// equally urgent: the read engine's order, so a step's miss converts ahead
/// of a hint's.
pub(in crate::experts) trait Job: Send + Sync {
    fn pieces(&self) -> usize;
    fn piece(&self, index: usize);
    fn end(&self);
    fn want(&self) -> Want;
    fn priority_key(&self) -> u64 {
        Urgency::key_of(self.want(), false)
    }
}

/// Process-wide monotonic epoch for packing `Instant` deadlines into `u64`.
fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Monotonic counter bumped whenever an `ahead` `Urgency` is hastened to
/// `due`, so `HostCompute::piece` only scans `ahead` for promoted jobs when
/// a hasten actually occurred (0 overhead on the common `O(1)` `due` path).
static HASTEN_EPOCH: AtomicU64 = AtomicU64::new(0);

const CLASS_SHIFT: u32 = 62;
const CLASS_DUE: u64 = 0 << CLASS_SHIFT;
const CLASS_EXPECTED: u64 = 1 << CLASS_SHIFT;
const CLASS_UNDATED: u64 = 2 << CLASS_SHIFT;
const NOT_WAITED_BIT: u64 = 1 << 61;
const PAYLOAD_MASK: u64 = (1u64 << 61) - 1;
const EXPECTED_STEP_MAX: u64 = (1u64 << 37) - 1;
const EXPECTED_VAL_MASK: u64 = (1u64 << 24) - 1;

/// A job's want, which only grows more urgent, and whether a step waits
/// on it: shared by its submitter, who may hasten it while it waits (a
/// hint's landing, once a request names its expert), and the job.
///
/// Packed lock-free into an [`AtomicU64`] ordered identically to [`Want`]
/// (smaller key = more urgent):
/// - bits 63..62: class (`0` = Due, `1` = Expected, `2` = Undated)
/// - bit 61: `0` when waited, `1` when ahead/unwaited
/// - bits 60..0: deadline/step + inverted value
pub(in crate::experts) struct Urgency {
    key: AtomicU64,
    /// Monotonic nanos since `epoch()` + 1 when first hastened from non-waited
    /// to waited; `0` if never hastened.
    hastened_nanos: AtomicU64,
}

impl Urgency {
    /// Pack a `Want` and `waited` flag into its lock-free ordering key.
    pub(in crate::experts) fn key_of(want: Want, waited: bool) -> u64 {
        let not_waited = if waited { 0 } else { NOT_WAITED_BIT };
        match want.deadline() {
            Deadline::Parked(at) => {
                let nanos = at.saturating_duration_since(epoch()).as_nanos() as u64;
                CLASS_DUE | not_waited | ((nanos << 1) & PAYLOAD_MASK)
            }
            Deadline::Streamed(at) => {
                let nanos = at.saturating_duration_since(epoch()).as_nanos() as u64;
                CLASS_DUE | not_waited | (((nanos << 1) | 1) & PAYLOAD_MASK)
            }
            Deadline::Expected(step) => {
                let step = step.min(EXPECTED_STEP_MAX);
                let inv_val = (!(want.value().to_bits() >> 40)) & EXPECTED_VAL_MASK;
                CLASS_EXPECTED | not_waited | (step << 24) | inv_val
            }
            Deadline::None => {
                let inv_val = (!(want.value().to_bits() >> 3)) & PAYLOAD_MASK;
                CLASS_UNDATED | not_waited | inv_val
            }
        }
    }

    /// Whether a packed priority key is in the `Due` class.
    #[inline]
    pub(in crate::experts) fn is_due_key(key: u64) -> bool {
        (key >> CLASS_SHIFT) == 0
    }

    /// A step's own: due now, waited on.
    pub(in crate::experts) fn waited() -> Arc<Self> {
        Arc::new(Self {
            key: AtomicU64::new(Self::key_of(Want::now(), true)),
            hastened_nanos: AtomicU64::new(0),
        })
    }

    /// A prompt conveyor's bulk landing: streamed priority, not waited on by
    /// a parked decode step so live decode demand strictly preempts it and
    /// `LandingAccount` does not bill prefill conversions to `demand`.
    pub(in crate::experts) fn streamed() -> Arc<Self> {
        Arc::new(Self {
            key: AtomicU64::new(Self::key_of(Want::streamed(), false)),
            hastened_nanos: AtomicU64::new(0),
        })
    }

    /// Ahead of any step's wait, wanted as `want`.
    pub(in crate::experts) fn ahead(want: Want) -> Arc<Self> {
        Arc::new(Self {
            key: AtomicU64::new(Self::key_of(want, false)),
            hastened_nanos: AtomicU64::new(0),
        })
    }

    /// Lock-free packed priority key (smaller = more urgent).
    #[inline]
    pub(in crate::experts) fn key(&self) -> u64 {
        self.key.load(Ordering::Acquire)
    }

    pub(in crate::experts) fn get(&self) -> Want {
        let bits = self.key.load(Ordering::Acquire);
        let payload = bits & PAYLOAD_MASK;
        match bits & (0b11 << CLASS_SHIFT) {
            CLASS_DUE => {
                let nanos = payload >> 1;
                let at = epoch() + Duration::from_nanos(nanos);
                let deadline = if (payload & 1) == 0 { Deadline::Parked(at) } else { Deadline::Streamed(at) };
                Want::new(deadline, 0.)
            }
            CLASS_EXPECTED => {
                let step = payload >> 24;
                let inv_val = payload & EXPECTED_VAL_MASK;
                let value = f64::from_bits(((!inv_val) & EXPECTED_VAL_MASK) << 40);
                Want::expected(step, value)
            }
            _ => {
                let value = f64::from_bits(((!payload) & PAYLOAD_MASK) << 3);
                Want::undated(value)
            }
        }
    }

    /// Whether a step waits on it.
    #[inline]
    pub(in crate::experts) fn is_waited(&self) -> bool {
        (self.key.load(Ordering::Acquire) & NOT_WAITED_BIT) == 0
    }

    /// Whether a step waits on it, and when it was hastened from an ahead
    /// landing (if ever) so `LandingAccount` does not bill prior ahead queue
    /// wait to `demand.queued`.
    pub(in crate::experts) fn waited_since(&self) -> (bool, Option<Instant>) {
        let waited = self.is_waited();
        let nanos = self.hastened_nanos.load(Ordering::Acquire);
        let hastened_at = (nanos != 0).then(|| epoch() + Duration::from_nanos(nanos - 1));
        (waited, hastened_at)
    }

    /// Its read is repriced as `want` (the ledger's aggregate): a job no step
    /// waits on follows its read's want, up or down; one a step waits on
    /// stays due.
    pub(in crate::experts) fn set(&self, want: Want) {
        let next = Self::key_of(want, false);
        let mut cur = self.key.load(Ordering::Acquire);
        loop {
            if (cur & NOT_WAITED_BIT) == 0 {
                return;
            }
            match self.key.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    if Self::is_due_key(next) && !Self::is_due_key(cur) {
                        HASTEN_EPOCH.fetch_add(1, Ordering::Release);
                    }
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// A step waits on it from now: due, if not due before. Records the
    /// hasten timestamp on the first transition to waited so prior ahead wait
    /// is not mis-billed to `demand.queued`.
    pub(in crate::experts) fn hasten(&self) {
        let key = Self::key_of(Want::now(), true);
        let prev = self.key.fetch_min(key, Ordering::AcqRel);
        if (prev & NOT_WAITED_BIT) != 0 {
            let nanos = Instant::now().saturating_duration_since(epoch()).as_nanos() as u64;
            let _ = self.hastened_nanos.compare_exchange(
                0,
                nanos.saturating_add(1),
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
        if !Self::is_due_key(prev) {
            HASTEN_EPOCH.fetch_add(1, Ordering::Release);
        }
    }
}

/// Where a load's host threads run: the executor's workers, a CPU each,
/// node by node ([`Machine::sized`]), and every other thread of the process
/// on the CPUs the workers' cores leave (`runtime`), so none shares a core
/// with a worker. The resize thread, which backs the host tier, runs on
/// every CPU so the tier spreads over every memory node
/// (`storage_thread::StorageThread`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ComputeThreads {
    /// Each memory node's CPUs the workers run on.
    pub nodes: Vec<Vec<usize>>,
    /// Every other thread of the process while the executor serves (the
    /// load's serving threads, the device's own, and every thread they
    /// start, `HostCompute::serving`): every CPU the process may run on but
    /// the threads of the workers' cores, so their SMT siblings stay free.
    pub runtime: Arc<[usize]>,
}

impl ComputeThreads {
    pub(crate) fn count(&self) -> usize {
        self.nodes.iter().map(Vec::len).sum()
    }

    /// `workers` threads on the memory-attached cores the process may run
    /// on, in turn (a core twice where there are fewer), the runtime's
    /// threads unplaced: a test's pool, whatever the host.
    #[cfg(test)]
    pub(crate) fn placeable(workers: usize) -> Self {
        let nodes = {
            let _placement = crate::test_support::process_placement();
            seismic::discover_processors().memory_cores()
        };
        let cpus = nodes.iter().flat_map(|(_, cores)| cores).map(|threads| threads[0]).collect::<Vec<_>>();
        Self::unplaced(vec![(0..workers).map(|worker| cpus[worker % cpus.len()]).collect()])
    }

    /// Workers on `nodes`, nothing else placed: a test's pool.
    #[cfg(test)]
    pub(crate) fn unplaced(nodes: Vec<Vec<usize>>) -> Self {
        Self { nodes, runtime: Arc::new([]) }
    }
}

/// The CPUs a load's executor may take, from the process's real limits:
/// each memory node with memory, its performance cores the process may run
/// on (a core's second thread shares its first's units, so a worker on it
/// would halve both; a node of CPUs alone reads every byte across the
/// fabric), as many cores as the quota (`seismic::Processors::quota`, which
/// follows a cgroup's CPU quota and the process's affinity) leaves beside
/// the runtime's busy threads ([`busy_threads`]). Never the process's thread
/// share: the pool's size is part of the device's identity, which the
/// measurement job sizes and serving then opens, so both must see the same
/// machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Machine {
    /// Each memory node's cores: the threads of each the process may run
    /// on, the first a worker's.
    nodes: Vec<Vec<Vec<usize>>>,
    /// Every CPU the process may run on.
    allowed: Vec<usize>,
    /// The most workers the quota leaves: at least one, where the runtime
    /// leaves none, since every file miss's landing runs only on a worker.
    limit: usize,
}

impl Machine {
    /// This machine's beside `device` and reads occupying `read_cores`
    /// (`seismic_io::read_cores`): the device's threads on the host
    /// (`Device::host_threads`: a discrete GPU's one submitting thread, a
    /// CPU device's pool) and the memory node it is attached to
    /// (`Device::host_node`).
    pub(crate) fn discover(device: &seismic::Device, read_cores: f64) -> Result<Self, String> {
        // Refresh allowed CPUs live when no `ProcessPlacement` is active so
        // dynamic container `cpuset` rebalancing (e.g. Proxmox LXC) never leaves
        // model load pinning onto stale startup CPU IDs; while a placement is
        // active (multi-GPU ranks 1..P), reuse the pre-placement snapshot.
        let processors = seismic::unplaced_processors();
        Ok(Self::of(
            &processors,
            processors.quota().get(),
            busy_threads(device.host_threads(), read_cores),
            device.host_node(),
        ))
    }

    /// The machine of `processors` under `quota` threads, of which `busy`
    /// run the runtime's work, beside a device attached to `device_node`:
    /// its nodes in the OS's order but the device's last, so the workers
    /// fill it only once every other node is full and the device's own
    /// threads (its submitter, its driver's) run beside it; a device of no
    /// known node orders none.
    pub(crate) fn of(processors: &seismic::Processors, quota: usize, busy: usize, device_node: seismic::HostNode) -> Self {
        let mut nodes = processors.memory_cores();
        nodes.sort_by_key(|&(id, _)| device_node == seismic::HostNode::Node(id));
        Self {
            nodes: nodes.into_iter().map(|(_, cores)| cores).collect(),
            allowed: processors.allowed().iter().copied().collect(),
            limit: quota.saturating_sub(busy).max(1),
        }
    }

    /// The pools the executor is sized among, fewest workers first: those
    /// that fill whole memory nodes (in the OS's order), and, within the
    /// first node, a power of two of its cores (a single-node machine's
    /// curve has its minimum within the node), each within the quota's
    /// limit.
    fn candidates(&self) -> Vec<ComputeThreads> {
        let cores = self.nodes.iter().map(Vec::len).sum::<usize>();
        let first = self.nodes.first().map_or(0, Vec::len);
        let whole = self.nodes.iter().scan(0, |filled, node| {
            *filled += node.len();
            Some(*filled)
        });
        let halves = std::iter::successors(Some(1usize), |count| count.checked_mul(2)).take_while(|&count| count <= first);
        let mut sizes = whole.chain(halves).filter(|&count| count <= self.limit.min(cores)).collect::<Vec<_>>();
        // Empty only where the process may run on no such core.
        sizes.sort_unstable();
        sizes.dedup();
        sizes.into_iter().map(|count| self.placed(count)).collect()
    }

    /// The most workers the quota leaves, on whole nodes and a power of two
    /// of the first's ([`Self::candidates`]' last): a pool whose stage time
    /// is not measured (a load without a site, whose workers only land file
    /// misses; a qualification).
    pub(crate) fn widest(&self) -> Result<ComputeThreads, String> {
        self.candidates().pop().ok_or_else(|| "the process may run on no memory-attached performance core".to_owned())
    }

    /// The widest pool the quota leaves ([`Self::candidates`]) of at most
    /// `workers` workers: the pool the measurement job sized, which it
    /// sized with no reads beside it, within what a load's reads leave.
    pub(crate) fn at_most(&self, workers: usize) -> Result<ComputeThreads, String> {
        let within = self.candidates().into_iter().rfind(|threads| threads.count() <= workers);
        within.ok_or_else(|| format!("no pool of at most {workers} workers on a memory-attached performance core"))
    }

    /// The pool selected for a CPU site: at most `workers` where a stored
    /// measurement sized it, otherwise `self.widest()`. Single owner shared by
    /// runtime pool opening (`experts::site::bank::site_lines`) and planning
    /// host-RAM demand (`Self::site_worker_bound`).
    pub(crate) fn site_pool(&self, workers: Option<usize>) -> Result<ComputeThreads, String> {
        match workers {
            Some(workers) => self.at_most(workers),
            None => self.widest(),
        }
    }

    /// Upper bound on CPU site worker threads on `topology` beside `executor`
    /// (`read_cores = 0.0`, optional stored `workers`), using the exact
    /// [`Self::site_pool`] sizing rule without querying
    /// `std::thread::available_parallelism()`.
    pub(crate) fn site_worker_bound(
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        workers: Option<usize>,
    ) -> u64 {
        let processors = &topology.host().processors;
        let host_node = topology
            .physical_device(executor.physical())
            .map_or(seismic::HostNode::Any, |device| device.host_node());
        let machine = Self::of(
            processors,
            processors.quota().get(),
            busy_threads(1, 0.),
            host_node,
        );
        machine
            .site_pool(workers)
            .or_else(|_| machine.widest())
            .map_or(1, |threads| threads.count() as u64)
    }

    /// The candidate ([`Self::candidates`]) whose site stage (`stage`, a
    /// request's time on a pool of its own, measured alone) is the least,
    /// of the fewest workers within the least's resolution ([`fewest_at_least`]).
    pub(crate) fn sized(
        &self,
        mut stage: impl FnMut(&ComputeThreads) -> Result<magnitude_cost_model::Sample, String>,
    ) -> Result<ComputeThreads, String> {
        let candidates = self.candidates();
        if candidates.is_empty() {
            return Err("the process may run on no memory-attached performance core".into());
        }
        let samples = candidates.iter().map(&mut stage).collect::<Result<Vec<_>, _>>()?;
        Ok(candidates.into_iter().nth(fewest_at_least(&samples)).expect("a pick among the candidates"))
    }

    /// `count` workers on the first cores, node by node, each on its core's
    /// first thread; the runtime on every other CPU but those cores'.
    fn placed(&self, count: usize) -> ComputeThreads {
        let mut remaining = count;
        let mut taken = std::collections::BTreeSet::new();
        let nodes = self
            .nodes
            .iter()
            .map(|cores| {
                let take = cores.len().min(remaining);
                remaining -= take;
                cores[..take].iter().inspect(|threads| taken.extend(threads.iter().copied())).map(|threads| threads[0]).collect::<Vec<_>>()
            })
            .filter(|cpus| !cpus.is_empty())
            .collect();
        let runtime = self.allowed.iter().copied().filter(|cpu| !taken.contains(cpu)).collect::<Vec<_>>();
        ComputeThreads { nodes, runtime: runtime.into() }
    }
}

/// The index of the least stage time of `samples` (fewest workers first),
/// or of the fewest workers within its resolution: on a flat curve, more
/// workers buy nothing a measurement resolves and cost the quota.
fn fewest_at_least(samples: &[magnitude_cost_model::Sample]) -> usize {
    let least = samples.iter().min_by(|a, b| a.seconds.total_cmp(&b.seconds)).expect("a sample of each candidate");
    samples.iter().position(|sample| sample.seconds <= least.seconds + least.resolution).expect("the least is within its own resolution")
}

/// The threads the runtime keeps busy beside the executor while a flight
/// runs, whose workers spin hot on the site and so get only what is left of
/// the quota. Each is stated by its owner:
/// - the device's own threads on the host (`device_threads`,
///   `Device::host_threads`): the submitting thread that drives the steps,
///   and a CPU device's worker pool;
/// - the watcher's (`watcher::THREADS`);
/// - the read engine's workers, `read_cores` as the probe of the volumes
///   read measured them (`seismic_io::read_cores`, the median of
///   its passes), to the nearest whole core: a share that sits near a
///   whole core (GB10 0.77–1.38) reserves the same core in every process,
///   where its ceiling flipped between one and two;
/// - the bank's resize thread, which backs the host tier beside early
///   decode (`bank::RESIZE_THREADS`).
///
/// Landings run on the executor's own workers, between site units.
fn busy_threads(device_threads: usize, read_cores: f64) -> usize {
    assert!(read_cores.is_finite() && read_cores >= 0., "read cores are a measured share of the host, {read_cores}");
    device_threads + super::watcher::THREADS + read_cores.round() as usize + super::bank::RESIZE_THREADS
}

/// A submitted job and how far its pieces are.
struct Running {
    job: Arc<dyn Job>,
    pieces: usize,
    /// The next piece to take (only grows: one taken past the last is
    /// none), and the pieces completed.
    next: AtomicUsize,
    done: AtomicUsize,
}

/// Priority-bucketed job queues: `due` jobs are popped in O(1) without
/// scanning `ahead` background jobs.
#[derive(Default)]
struct JobQueues {
    due: VecDeque<Arc<Running>>,
    ahead: VecDeque<Arc<Running>>,
    seen_hasten: u64,
}

impl JobQueues {
    fn clear(&mut self) {
        self.due.clear();
        self.ahead.clear();
    }

    fn push_due(&mut self, running: Arc<Running>, key: u64) {
        // Common case: deadlines are monotonically non-decreasing, so O(1) push_back.
        if self.due.back().is_none_or(|back| back.job.priority_key() <= key) {
            self.due.push_back(running);
        } else {
            let pos = self.due.iter().position(|j| j.job.priority_key() > key).unwrap_or(self.due.len());
            self.due.insert(pos, running);
        }
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.due.is_empty() && self.ahead.is_empty()
    }

    #[cfg(test)]
    fn iter(&self) -> impl Iterator<Item = &Arc<Running>> {
        self.due.iter().chain(self.ahead.iter())
    }
}

/// What the workers share.
struct Inner {
    site: Site,
    workers: usize,
    jobs: Mutex<JobQueues>,
    /// The jobs queued across `due` and `ahead`, read before taking `jobs`'
    /// lock, so spinning workers poll no lock while nothing is queued.
    queued: AtomicUsize,
    /// Background (`ahead`) jobs currently queued, used to bound opportunistic
    /// background submissions (`land_conveyed`) so they never backlog demand.
    ahead_queued: AtomicUsize,
    /// The flights with site work issued ([`Flight`]).
    flights: AtomicUsize,
    /// What a parked worker waits on: a job submitted, a flight issued, the
    /// executor stopping. Changed under `rest`'s lock, so no wake is lost.
    rest: Mutex<()>,
    wake: Condvar,
    /// Lock-free wake-pending latch & parked indicator so `wake_noticer()`
    /// never loses a wakeup into `NOTICER_PARK_INTERVAL` while incurring zero
    /// mutex lock overhead when the noticer is already spinning.
    noticer_woken: AtomicBool,
    noticer_parked: AtomicBool,
    stop: AtomicBool,
}

/// The executor: its workers, which serve until it drops.
pub(crate) struct HostCompute {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
    /// The process's placement off the workers' cores ([`Self::serving`]),
    /// which places its threads back as it drops, after the workers.
    placed: Option<seismic::ProcessPlacement>,
}

/// A handle on the executor's work: what the watcher, the steps and the
/// read engine's ends submit to and observe.
#[derive(Clone)]
pub(crate) struct Compute {
    inner: Arc<Inner>,
}

/// A flight with site work issued: while one is held every worker polls
/// the site's requests.
pub(crate) struct Flight {
    inner: Arc<Inner>,
}

impl Drop for Flight {
    fn drop(&mut self) {
        self.inner.flights.fetch_sub(1, Ordering::AcqRel);
    }
}

impl HostCompute {
    /// Workers on `threads`, each placed on its CPU (`seismic::pin`),
    /// serving the site over `layers` (each a streamed layer with a CPU
    /// site) and every job submitted, from now until the executor drops.
    pub(crate) fn start(layers: Vec<SiteLayer>, threads: &ComputeThreads) -> Result<Self, String> {
        let count = threads.count();
        let inner = Arc::new(Inner {
            site: Site::new(layers, threads)?,
            workers: count,
            jobs: Mutex::new(JobQueues {
                due: VecDeque::new(),
                ahead: VecDeque::new(),
                seen_hasten: HASTEN_EPOCH.load(Ordering::Acquire),
            }),
            queued: AtomicUsize::new(0),
            ahead_queued: AtomicUsize::new(0),
            flights: AtomicUsize::new(0),
            rest: Mutex::new(()),
            wake: Condvar::new(),
            noticer_woken: AtomicBool::new(false),
            noticer_parked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let mut compute = Self { inner, workers: Vec::with_capacity(count), placed: None };
        // Each worker pins itself before serving. If `sched_setaffinity` is
        // rejected (e.g. a container's `cpuset` was dynamically rebalanced
        // between discovery and spawn, or seccomp blocks pinning), continue
        // unpinned rather than failing model load.
        let (placed, placements) = std::sync::mpsc::channel();
        for (worker, cpu) in threads.nodes.iter().flatten().copied().enumerate() {
            let (shared, placed) = (compute.inner.clone(), placed.clone());
            let spawned = seismic::threads::spawn(format!("expert-compute-{cpu}"), move || {
                seismic_io::waited_on();
                if let Err(error) = seismic::pin(&[cpu]) {
                    tracing::warn!(
                        worker,
                        cpu,
                        %error,
                        "continuing expert compute worker without CPU pin (cpuset may have changed dynamically)"
                    );
                }
                let _ = placed.send(());
                drop(placed);
                work(&shared, worker)
            });
            compute.workers.push(spawned.map_err(|error| format!("an expert compute worker: {error}"))?);
        }
        drop(placed);
        for () in placements {}
        Ok(compute)
    }

    /// A load's executor ([`Self::start`]), every other thread of the
    /// process first placed off the workers' cores (`ComputeThreads::runtime`),
    /// so none shares a core with a worker: the load's serving threads and
    /// the device's own (a submitting thread, a Vulkan keeper), and every
    /// thread they start, which inherits it. As it drops, every thread of
    /// the process but those `seismic::pin` placed is placed back on every
    /// CPU it could run on, the threads started while it served among them;
    /// a pinned thread (a worker, the resize thread) keeps its CPUs. The
    /// placement is the process's one (`seismic::ProcessPlacement`): a
    /// second serving executor in one process is an invariant violation. An
    /// executor that measures (`site::measure`) places nothing.
    pub(crate) fn serving(layers: Vec<SiteLayer>, threads: &ComputeThreads) -> Result<Self, String> {
        Self::serving_with_placement(layers, threads, true)
    }

    /// Like [`Self::serving`], skipping [`seismic::place_process`] when
    /// `place` is `false` (used by ranks `1..P` in a multi-GPU process where
    /// rank 0 already holds the process-wide CPU placement).
    pub(crate) fn serving_with_placement(
        layers: Vec<SiteLayer>,
        threads: &ComputeThreads,
        place: bool,
    ) -> Result<Self, String> {
        let placed = if place {
            match &*threads.runtime {
                [] => None,
                runtime => match seismic::place_process(runtime) {
                    Ok(placement) => Some(placement),
                    Err(error) => {
                        tracing::warn!(
                            ?runtime,
                            %error,
                            "skipping process CPU placement (cpuset may have changed dynamically)"
                        );
                        None
                    }
                },
            }
        } else {
            None
        };
        let mut compute = Self::start(layers, threads)?;
        compute.placed = placed;
        Ok(compute)
    }

    pub(crate) fn handle(&self) -> Compute {
        Compute { inner: self.inner.clone() }
    }

}

impl Drop for HostCompute {
    /// Close the site's issuing, then stop the workers (each serves every
    /// request issued before it exits, [`work`]), then drop the jobs never
    /// run: their ends hold what submitted them, which holds this executor's
    /// handle.
    fn drop(&mut self) {
        self.inner.site.close();
        {
            let _rest = self.inner.rest.lock().expect("compute rest");
            self.inner.stop.store(true, Ordering::Release);
            self.inner.wake.notify_all();
        }
        for worker in self.workers.drain(..) {
            worker.join().expect("a compute worker's panic ends the process");
        }
        self.inner.jobs.lock().expect("compute jobs").clear();
        self.inner.queued.store(0, Ordering::Release);
        self.inner.ahead_queued.store(0, Ordering::Release);
        // The placement drops after this, the workers joined: the process's
        // threads go back on every CPU.
    }
}

impl Compute {
    /// Issue a flight with site work: the workers poll the site's requests
    /// and compute each taken, until the returned flight drops. None where
    /// the executor serves no site layer, as nothing would be asked of it.
    pub(crate) fn flight(&self) -> Option<Flight> {
        if self.inner.site.is_empty() {
            return None;
        }
        let _rest = self.inner.rest.lock().expect("compute rest");
        self.inner.flights.fetch_add(1, Ordering::AcqRel);
        // Only one noticing worker polls for incoming site requests; the
        // remaining workers stay parked until `site.take()` actually claims
        // work, avoiding burning all CPU cores when a flight issues zero
        // CPU-site misses (e.g. M7 async DMA decode).
        self.inner.wake.notify_one();
        Some(Flight { inner: self.inner.clone() })
    }

    /// Wake the parked noticing worker immediately when `DecodeFront` has
    /// published at least one CPU-site choice (`SOURCE_SITE >= 0`), eliminating
    /// the `NOTICER_PARK_INTERVAL` wakeup latency while `DecodeDma` is issued.
    pub(crate) fn wake_noticer(&self) {
        self.inner.noticer_woken.store(true, Ordering::Release);
        if self.inner.noticer_parked.load(Ordering::Acquire) {
            let _rest = self.inner.rest.lock().expect("compute rest");
            self.inner.wake.notify_one();
        }
    }

    /// Run `job`'s pieces on the workers, then its end. A job submitted once
    /// the executor stopped never runs.
    pub(in crate::experts) fn submit(&self, job: Arc<dyn Job>) {
        let pieces = job.pieces();
        let running = Arc::new(Running { job, pieces, next: AtomicUsize::new(0), done: AtomicUsize::new(0) });
        if pieces == 0 {
            running.job.end();
            return;
        }
        let _rest = self.inner.rest.lock().expect("compute rest");
        if self.inner.stop.load(Ordering::Acquire) {
            return;
        }
        {
            let mut jobs = self.inner.jobs.lock().expect("compute jobs");
            // Capture priority_key under the queue lock so a concurrent
            // hasten() cannot bump HASTEN_EPOCH before a stale key is pushed
            // into `jobs.ahead`.
            let key = running.job.priority_key();
            if Urgency::is_due_key(key) {
                jobs.push_due(running, key);
            } else {
                jobs.ahead.push_back(running);
                self.inner.ahead_queued.fetch_add(1, Ordering::AcqRel);
            }
        }
        self.inner.queued.fetch_add(1, Ordering::AcqRel);
        self.inner.wake.notify_all();
    }

    /// Background (`ahead`) jobs currently queued on the executor.
    pub(in crate::experts) fn ahead_queued(&self) -> usize {
        self.inner.ahead_queued.load(Ordering::Acquire)
    }

    /// Worker thread count of this executor.
    pub(in crate::experts) fn workers(&self) -> usize {
        self.inner.workers
    }

    /// Each group's tier records `views` address from now (a shrink's,
    /// between flights, or a growth's joined slot, beside the requests
    /// serving, which a growth leaves every record they name; in record
    /// order), for every site layer of the group.
    pub(crate) fn address(&self, views: &[Vec<Records>]) -> Vec<Records> {
        self.inner.site.address(views)
    }

    /// What gates the site's requests and observes its every answer from now
    /// on (`Site::gated`).
    pub(in crate::experts) fn gated(&self, gate: Arc<dyn super::site::SiteGate>) {
        self.inner.site.gated(gate);
    }

    /// Record that the site failed step `step`'s request at streamed layer
    /// `layer`, of its request's `rows` (`Site::failed`).
    #[cfg(test)]
    pub(crate) fn fail_site(&self, step: u64, layer: usize, rows: std::collections::BTreeSet<usize>) {
        self.inner.site.failed(step, layer, rows, "a test's failure");
    }

    /// What the site failed of step `step`, taken as the step
    /// completes; none where it failed none of its requests.
    pub(crate) fn take_site_failure(&self, step: u64) -> Option<super::site::SiteFailure> {
        self.inner.site.take_failure(step)
    }

    /// What streamed layer `layer`'s CPU site answered of step `step`,
    /// while its slot holds it (`SiteLayer::answered`): none of a layer
    /// without a site or of a step it served nothing of.
    #[cfg(test)]
    pub(crate) fn answered(&self, layer: usize, step: u64) -> Option<super::site::Answered> {
        self.inner.site.layers().iter().find(|site| site.layer() == layer)?.answered(step)
    }

    /// The site's layers.
    pub(crate) fn layers(&self) -> &[SiteLayer] {
        self.inner.site.layers()
    }

    /// The experts streamed layer `layer`'s CPU site served for step `step`,
    /// their rows and its path's time, once it has completed
    /// (`Site::sited`): none of a layer without one.
    pub(crate) fn sited(&self, layer: usize, step: u64) -> (u64, u64, std::time::Duration) {
        let site = &self.inner.site;
        site.layers().iter().position(|site| site.layer() == layer).map_or((0, 0, std::time::Duration::ZERO), |index| site.sited(index, step))
    }

    /// The site's state as the exchange's watchdog reports it: each request
    /// issued and not yet answered with its stages' progress, the flights
    /// and the jobs queued.
    pub(in crate::experts) fn report(&self) -> String {
        format!(
            "issued (site layer, step, each stage's units done of its units) {:?}; flights {}; jobs queued {}",
            self.inner.site.progress(),
            self.inner.flights.load(Ordering::Acquire),
            self.inner.queued.load(Ordering::Acquire),
        )
    }

    /// What the site's answered requests took since the load
    /// (`Site::served`).
    pub(in crate::experts) fn site_served(&self) -> super::site::SiteServed {
        self.inner.site.served()
    }

    /// Whether the compute pool has been stopped.
    pub(in crate::experts) fn is_stopped(&self) -> bool {
        self.inner.stop.load(Ordering::Acquire)
    }

    /// Whether the site has a request issued and not yet answered.
    #[cfg(test)]
    pub(crate) fn site_busy(&self) -> bool {
        self.inner.site.busy()
    }
}

/// Noticer spin-then-yield windows on non-macOS hosts:
/// - Spin tightly for 50 µs to catch back-to-back site requests with zero
///   scheduler overhead.
/// - Yield up to 2 ms so inter-layer GPU gaps (~100–400 µs) never fall into
///   `Condvar::wait_timeout` (which quantizes to 1.5–2 ms on Windows WDDM
///   where `DecodeReactor` is disabled and nothing calls `wake_noticer()`).
/// - Park via `wait_timeout(NOTICER_PARK_INTERVAL)` once idle exceeds 2 ms so
///   long prefill / non-site flights release the CPU cleanly.
#[cfg(any(not(target_os = "macos"), test))]
const NOTICER_SPIN_WINDOW: Duration = Duration::from_micros(50);
#[cfg(any(not(target_os = "macos"), test))]
const NOTICER_YIELD_WINDOW: Duration = Duration::from_millis(2);
/// Sibling worker spin-then-yield windows on non-macOS hosts:
/// - When waiting on sibling units (`WorkerTurn::Waiting`), spin 50 µs then
///   yield up to 500 µs before parking on `wait_timeout(WORKER_WAIT_INTERVAL)`,
///   preventing 1.5 ms Windows timer stalls on small intra-layer worker skew.
/// - When idle during a flight (`!noticing`), spin 50 µs before parking on
///   indefinite `wait_while` (woken immediately by `notify_all` on `site.take()`).
#[cfg(any(not(target_os = "macos"), test))]
const WORKER_SPIN_WINDOW: Duration = Duration::from_micros(50);
#[cfg(any(not(target_os = "macos"), test))]
const WORKER_YIELD_WINDOW: Duration = Duration::from_micros(500);
const NOTICER_PARK_INTERVAL: Duration = Duration::from_micros(100);
const WORKER_WAIT_INTERVAL: Duration = Duration::from_micros(50);

/// Next idle action chosen by [`AdaptiveIdle`].
#[cfg(any(not(target_os = "macos"), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdleStep {
    Spin,
    Yield,
    Park,
}

/// Time-bounded adaptive spin-then-yield state for non-macOS workers.
///
/// Tracks the timestamp of the first consecutive idle turn so busy turns incur
/// zero clock reads (`since` stays `None`), and once `yield_window` elapses,
/// subsequent timeouts stay in [`IdleStep::Park`] without re-spinning until
/// real work or an explicit wake calls [`Self::reset`].
#[cfg(any(not(target_os = "macos"), test))]
#[derive(Default)]
struct AdaptiveIdle {
    since: Option<Instant>,
}

#[cfg(any(not(target_os = "macos"), test))]
impl AdaptiveIdle {
    fn reset(&mut self) {
        self.since = None;
    }

    fn step_at(&mut self, now: Instant, spin_window: Duration, yield_window: Duration) -> IdleStep {
        let since = *self.since.get_or_insert(now);
        let elapsed = now.saturating_duration_since(since);
        if elapsed < spin_window {
            IdleStep::Spin
        } else if elapsed < yield_window {
            IdleStep::Yield
        } else {
            IdleStep::Park
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn step(&mut self, spin_window: Duration, yield_window: Duration) -> IdleStep {
        self.step_at(Instant::now(), spin_window, yield_window)
    }
}

/// Worker `worker`: a unit of an issued site request first (one issued in a
/// flight is served even should the flight end before), waiting only on a
/// request's units in progress elsewhere; else, in a flight and as the one
/// worker noticing requests (`Site::notice`), a newly published request
/// taken; else a piece of a job. While a flight is issued the noticing worker spins on
/// the sequence words and the others on the site's one issue word, so a
/// request is taken and computed with no wake on its path; with none it
/// parks until a job is submitted or a flight is issued, noticing no more,
/// as it does before it runs a piece. It exits once stopping with no
/// request issued: the stop is read before the requests, and is set only
/// once the site's issuing closed (`HostCompute::drop`), so no request is
/// issued after it found none but its own, which it serves first.
fn work(inner: &Inner, worker: usize) {
    // On Apple Silicon UMA (macOS), CPU cores share the SoC power and thermal
    // budget with the Metal GPU; active CPU busy-spinning steals GPU power, so
    // park passively via condvar instead of spinning.
    let mut seen = 0;
    #[cfg(not(target_os = "macos"))]
    let mut flight_idle = AdaptiveIdle::default();
    #[cfg(not(target_os = "macos"))]
    let mut wait_idle = AdaptiveIdle::default();
    loop {
        let stopping = inner.stop.load(Ordering::Acquire);
        let served = inner.site.serve(worker, &mut seen);
        match served {
            WorkerTurn::Ran => {
                #[cfg(not(target_os = "macos"))]
                {
                    flight_idle.reset();
                    wait_idle.reset();
                }
                continue;
            }
            WorkerTurn::Idle if stopping => {
                inner.site.release(worker);
                return;
            }
            WorkerTurn::Idle => {
                #[cfg(not(target_os = "macos"))]
                wait_idle.reset();
            }
            WorkerTurn::Waiting => {
                // A site request is actively being served; keep the inter-layer
                // flight idle window fresh once the request completes.
                #[cfg(not(target_os = "macos"))]
                flight_idle.reset();
            }
        }
        let flying = inner.flights.load(Ordering::Acquire) > 0;
        let noticing = flying && inner.site.notice(worker);
        if noticing && inner.site.take() {
            #[cfg(not(target_os = "macos"))]
            {
                flight_idle.reset();
                wait_idle.reset();
            }
            // Wake parked sibling workers now that an actual CPU-site request
            // has been taken (`inner.site.busy()` is true).
            let _rest = inner.rest.lock().expect("compute rest");
            inner.wake.notify_all();
            continue;
        }
        if served == WorkerTurn::Waiting {
            #[cfg(target_os = "macos")]
            {
                let rest = inner.rest.lock().expect("compute rest");
                let _ = inner.wake.wait_timeout(rest, WORKER_WAIT_INTERVAL).expect("compute rest");
            }
            #[cfg(not(target_os = "macos"))]
            match wait_idle.step(WORKER_SPIN_WINDOW, WORKER_YIELD_WINDOW) {
                IdleStep::Spin => std::hint::spin_loop(),
                IdleStep::Yield => std::thread::yield_now(),
                IdleStep::Park => {
                    let rest = inner.rest.lock().expect("compute rest");
                    let _ = inner.wake.wait_timeout(rest, WORKER_WAIT_INTERVAL).expect("compute rest");
                }
            }
            continue;
        }
        if inner.queued.load(Ordering::Acquire) > 0 {
            inner.site.release(worker);
            if noticing && flying {
                let _rest = inner.rest.lock().expect("compute rest");
                inner.wake.notify_one();
            }
        }
        if piece(inner) {
            #[cfg(not(target_os = "macos"))]
            flight_idle.reset();
            continue;
        }
        if flying {
            if noticing {
                #[cfg(not(target_os = "macos"))]
                match flight_idle.step(NOTICER_SPIN_WINDOW, NOTICER_YIELD_WINDOW) {
                    IdleStep::Spin => {
                        std::hint::spin_loop();
                        continue;
                    }
                    IdleStep::Yield => {
                        std::thread::yield_now();
                        continue;
                    }
                    IdleStep::Park => {}
                }
                let rest = inner.rest.lock().expect("compute rest");
                inner.noticer_parked.store(true, Ordering::Release);
                let woken = inner.noticer_woken.swap(false, Ordering::AcqRel);
                if !woken
                    && !inner.stop.load(Ordering::Acquire)
                    && inner.queued.load(Ordering::Acquire) == 0
                    && !inner.site.busy()
                    && inner.flights.load(Ordering::Acquire) > 0
                {
                    let _ = inner.wake.wait_timeout(rest, NOTICER_PARK_INTERVAL).expect("compute rest");
                }
                inner.noticer_parked.store(false, Ordering::Release);
                #[cfg(not(target_os = "macos"))]
                if woken || inner.noticer_woken.swap(false, Ordering::AcqRel) {
                    flight_idle.reset();
                }
                continue;
            }
            #[cfg(not(target_os = "macos"))]
            if flight_idle.step(WORKER_SPIN_WINDOW, WORKER_SPIN_WINDOW) == IdleStep::Spin {
                std::hint::spin_loop();
                continue;
            }
            let rest = inner.rest.lock().expect("compute rest");
            let idle = |_: &mut ()| {
                !inner.stop.load(Ordering::Acquire)
                    && inner.queued.load(Ordering::Acquire) == 0
                    && !inner.site.busy()
                    && (inner.flights.load(Ordering::Acquire) == 0 || inner.site.has_noticer())
            };
            drop(inner.wake.wait_while(rest, idle).expect("compute rest"));
            #[cfg(not(target_os = "macos"))]
            flight_idle.reset();
            continue;
        }
        #[cfg(not(target_os = "macos"))]
        flight_idle.reset();
        inner.site.release(worker);
        let rest = inner.rest.lock().expect("compute rest");
        let idle = |_: &mut ()| {
            !inner.stop.load(Ordering::Acquire)
                && inner.queued.load(Ordering::Acquire) == 0
                && inner.flights.load(Ordering::Acquire) == 0
                && !inner.site.busy()
        };
        drop(inner.wake.wait_while(rest, idle).expect("compute rest"));
    }
}

/// Run one piece of the most urgent job with a piece left (the first
/// submitted among the equally urgent), its end after its last. `due` jobs
/// pop in O(1) without scanning `ahead` jobs. True when it ran one.
fn piece(inner: &Inner) -> bool {
    if inner.queued.load(Ordering::Acquire) == 0 {
        return false;
    }
    let taken = {
        let mut jobs = inner.jobs.lock().expect("compute jobs");
        let hasten = HASTEN_EPOCH.load(Ordering::Acquire);
        if hasten != jobs.seen_hasten {
            jobs.seen_hasten = hasten;
            let mut i = 0;
            while i < jobs.ahead.len() {
                let key = jobs.ahead[i].job.priority_key();
                if Urgency::is_due_key(key) {
                    let promoted = jobs.ahead.remove(i).expect("index in bounds");
                    inner.ahead_queued.fetch_sub(1, Ordering::AcqRel);
                    jobs.push_due(promoted, key);
                } else {
                    i += 1;
                }
            }
        }
        let mut pick: Option<(Arc<Running>, usize)> = None;
        // O(1) pop from `due` queue.
        while let Some(front) = jobs.due.front() {
            let index = front.next.fetch_add(1, Ordering::AcqRel);
            if index < front.pieces {
                let running = front.clone();
                if index + 1 == front.pieces {
                    jobs.due.pop_front();
                    inner.queued.fetch_sub(1, Ordering::AcqRel);
                }
                pick = Some((running, index));
                break;
            }
            jobs.due.pop_front();
            inner.queued.fetch_sub(1, Ordering::AcqRel);
        }
        // Only when `due` is empty, select the most urgent `ahead` job via
        // lock-free atomic priority keys.
        if pick.is_none() {
            let mut best: Option<(usize, u64)> = None;
            let mut i = 0;
            while i < jobs.ahead.len() {
                if jobs.ahead[i].next.load(Ordering::Acquire) >= jobs.ahead[i].pieces {
                    jobs.ahead.remove(i);
                    inner.ahead_queued.fetch_sub(1, Ordering::AcqRel);
                    inner.queued.fetch_sub(1, Ordering::AcqRel);
                    continue;
                }
                let key = jobs.ahead[i].job.priority_key();
                if best.is_none_or(|(_, best_key)| key < best_key) {
                    best = Some((i, key));
                }
                i += 1;
            }
            if let Some((idx, _)) = best {
                let running = jobs.ahead[idx].clone();
                let index = running.next.fetch_add(1, Ordering::AcqRel);
                if index + 1 >= running.pieces {
                    jobs.ahead.remove(idx);
                    inner.ahead_queued.fetch_sub(1, Ordering::AcqRel);
                    inner.queued.fetch_sub(1, Ordering::AcqRel);
                }
                pick = Some((running, index));
            }
        }
        pick
    };
    let Some((running, index)) = taken else { return false };
    work_piece(&running, index);
    true
}

fn work_piece(running: &Running, index: usize) {
    running.job.piece(index);
    if running.done.fetch_add(1, Ordering::AcqRel) + 1 == running.pieces {
        running.job.end();
    }
}

#[cfg(test)]
mod tests;