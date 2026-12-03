//! Unified `P >= 1` [`DeviceGroup`] and [`MeshSubmitter`].
//!
//! - When `P == 1`:
//!   - [`DeviceGroup`] holds its single [`Device`] inline with
//!     [`CollectiveGroup::Local`] (zero pinned buffers, zero waits, zero
//!     AllReduce graph nodes).
//!   - [`MeshSubmitter`] executes inline on the caller thread — **zero host
//!     submission threads are spawned**.
//! - When `P > 1`:
//!   - [`DeviceGroup`] owns `P` opened [`Device`] handles in deterministic rank
//!     order `0..P-1` plus their [`CollectiveGroup`].
//!   - [`MeshSubmitter`] maintains a persistent 1-thread-per-rank worker pool
//!     started exclusively through [`seismic_threads::spawn`], preserving
//!     [`seismic_threads::Submitter`] panic semantics.

use seismic::Device;
use seismic_collectives::{CollectiveError, CollectiveGroup, CudaCollectiveConfig};
use seismic_threads::Submitter;
use std::sync::{Arc, Condvar, Mutex};

/// Non-empty per-rank container with zero heap indirection for `P == 1`.
enum PerRank<T> {
    Single(T),
    Multi(Vec<T>),
}

impl<T> PerRank<T> {
    fn from_vec(mut items: Vec<T>) -> Result<Self, String> {
        match items.len() {
            0 => Err("DeviceGroup requires at least one device".into()),
            1 => Ok(Self::Single(items.pop().expect("len == 1"))),
            _ => Ok(Self::Multi(items)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(items) => items.len(),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Single(item) => std::slice::from_ref(item),
            Self::Multi(items) => items.as_slice(),
        }
    }

    fn first(&self) -> &T {
        match self {
            Self::Single(item) => item,
            Self::Multi(items) => &items[0],
        }
    }
}

/// Unified `P >= 1` device group pairing opened [`Device`] handles with their
/// [`CollectiveGroup`] and [`MeshSubmitter`].
pub struct DeviceGroup {
    devices: PerRank<Device>,
    collectives: CollectiveGroup,
    submitter: MeshSubmitter,
}

impl DeviceGroup {
    /// Construct the zero-overhead `P == 1` device group:
    /// - `CollectiveGroup::Local` (0 pinned buffers, 0 waits, 0 AllReduce nodes)
    /// - inline [`MeshSubmitter`] (0 host threads spawned)
    pub fn single(device: Device) -> Self {
        Self {
            devices: PerRank::Single(device),
            collectives: CollectiveGroup::local(),
            submitter: MeshSubmitter::inline(),
        }
    }

    /// Construct a `P >= 1` device group with an explicit [`CollectiveGroup`].
    ///
    /// When `devices.len() == 1`, delegates to [`Self::single`] so `P == 1`
    /// never allocates a thread pool or collective buffers.
    pub fn new(devices: Vec<Device>, collectives: CollectiveGroup) -> Result<Self, String> {
        if devices.is_empty() {
            return Err("DeviceGroup requires at least one device".into());
        }
        if devices.len() == 1 {
            if !collectives.is_local() {
                return Err("P == 1 DeviceGroup must use CollectiveGroup::Local".into());
            }
            return Ok(Self::single(devices.into_iter().next().expect("len == 1")));
        }
        if collectives.rank_count() != devices.len() {
            return Err(format!(
                "CollectiveGroup rank count ({}) disagrees with DeviceGroup device count ({})",
                collectives.rank_count(),
                devices.len()
            ));
        }
        let rank_count = devices.len();
        let devices = PerRank::from_vec(devices)?;
        let submitter = MeshSubmitter::new(rank_count)?;
        Ok(Self {
            devices,
            collectives,
            submitter,
        })
    }

    /// Construct a `P >= 1` CUDA device group using `ordinals` in deterministic
    /// rank order `0..P-1`.
    pub fn cuda(
        devices: Vec<Device>,
        config: CudaCollectiveConfig,
    ) -> Result<Self, CollectiveError> {
        if devices.len() <= 1 {
            let device = devices.into_iter().next().ok_or(
                CollectiveError::RankCountMismatch {
                    expected: 1,
                    actual: 0,
                },
            )?;
            return Ok(Self::single(device));
        }
        if config.ordinals.len() != devices.len() {
            return Err(CollectiveError::RankCountMismatch {
                expected: devices.len(),
                actual: config.ordinals.len(),
            });
        }
        let collectives = CollectiveGroup::cuda(config)?;
        Self::new(devices, collectives).map_err(|_| CollectiveError::GraphMismatch)
    }

    /// Number of participating ranks (`P >= 1`).
    pub fn rank_count(&self) -> usize {
        self.devices.len()
    }

    /// True iff `P == 1`.
    pub fn is_single(&self) -> bool {
        self.devices.len() == 1
    }

    /// Rank 0's [`Device`].
    pub fn primary(&self) -> &Device {
        self.devices.first()
    }

    /// All devices in rank order `0..P-1`.
    pub fn devices(&self) -> &[Device] {
        self.devices.as_slice()
    }

    /// Rank `rank`'s [`Device`], or `None` if out of range.
    pub fn device(&self, rank: usize) -> Option<&Device> {
        self.devices.as_slice().get(rank)
    }

    /// The group's [`CollectiveGroup`] (`Local` when `P == 1`).
    pub fn collectives(&self) -> &CollectiveGroup {
        &self.collectives
    }

    /// Mutable access to the group's [`CollectiveGroup`].
    pub fn collectives_mut(&mut self) -> &mut CollectiveGroup {
        &mut self.collectives
    }

    /// The group's [`MeshSubmitter`] (inline when `P == 1`, 1 thread per rank
    /// when `P > 1`).
    pub fn submitter(&self) -> &MeshSubmitter {
        &self.submitter
    }

    /// Number of host submission threads owned by this group (`0` when `P == 1`,
    /// `P` when `P > 1`).
    pub fn host_thread_count(&self) -> usize {
        self.submitter.thread_count()
    }
}

/// Type-erased one-shot rank task executed on a persistent rank worker thread.
type BoxedTask = Box<dyn FnOnce() + Send>;

struct RankSlotState {
    generation: u64,
    task: Option<(Submitter, BoxedTask)>,
    done_generation: u64,
    panic: Option<seismic_threads::Panic>,
    shutdown: bool,
}

struct RankWorker {
    shared: Arc<(Mutex<RankSlotState>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl RankWorker {
    fn spawn(rank: usize) -> Result<Self, String> {
        let shared = Arc::new((
            Mutex::new(RankSlotState {
                generation: 0,
                task: None,
                done_generation: 0,
                panic: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let handle = seismic_threads::spawn(format!("mesh-rank-{rank}"), move || {
            let (lock, cv) = &*worker_shared;
            let mut last_seen = 0u64;
            loop {
                let (submitter, task, current_gen) = {
                    let mut guard = lock.lock().expect("rank worker mutex poisoned");
                    while guard.generation == last_seen && !guard.shutdown {
                        guard = cv.wait(guard).expect("rank worker condvar poisoned");
                    }
                    if guard.shutdown {
                        break;
                    }
                    let current_gen = guard.generation;
                    let (submitter, task) = guard
                        .task
                        .take()
                        .expect("invariant violated: generation bumped without task");
                    (submitter, task, current_gen)
                };
                last_seen = current_gen;
                let outcome = submitter.run(task);
                let mut guard = lock.lock().expect("rank worker mutex poisoned");
                if let Err(panic) = outcome {
                    guard.panic = Some(panic);
                }
                guard.done_generation = current_gen;
                cv.notify_all();
            }
        })
        .map_err(|e| format!("failed to spawn mesh rank {rank} thread: {e}"))?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    fn dispatch(&self, submitter: Submitter, task: BoxedTask) -> u64 {
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().expect("rank worker mutex poisoned");
        guard.generation += 1;
        let gen = guard.generation;
        guard.task = Some((submitter, task));
        guard.panic = None;
        cv.notify_all();
        gen
    }

    fn wait(&self, target_gen: u64) -> Result<(), seismic_threads::Panic> {
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().expect("rank worker mutex poisoned");
        while guard.done_generation < target_gen {
            guard = cv.wait(guard).expect("rank worker condvar poisoned");
        }
        if let Some(panic) = guard.panic.take() {
            return Err(panic);
        }
        Ok(())
    }
}

impl Drop for RankWorker {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut guard = lock.lock().expect("rank worker mutex poisoned");
            guard.shutdown = true;
            cv.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Per-rank parallel step submitter.
///
/// - When `P == 1`: executes inline on the caller thread with **zero threads
///   spawned** and zero synchronization overhead.
/// - When `P > 1`: dispatches rank `r` to its dedicated persistent worker
///   thread (`mesh-rank-{r}`), started via [`seismic_threads::spawn`], and
///   joins all ranks before returning.
pub struct MeshSubmitter {
    workers: Vec<RankWorker>,
}

impl MeshSubmitter {
    /// Zero-thread inline submitter for `P == 1`.
    pub const fn inline() -> Self {
        Self {
            workers: Vec::new(),
        }
    }

    /// Construct a submitter for `rank_count` ranks (`0` threads when
    /// `rank_count <= 1`, `rank_count` persistent threads when `rank_count > 1`).
    pub fn new(rank_count: usize) -> Result<Self, String> {
        if rank_count <= 1 {
            return Ok(Self::inline());
        }
        let mut workers = Vec::with_capacity(rank_count);
        for rank in 0..rank_count {
            workers.push(RankWorker::spawn(rank)?);
        }
        Ok(Self { workers })
    }

    /// Number of persistent host worker threads (`0` for `P == 1`).
    pub fn thread_count(&self) -> usize {
        self.workers.len()
    }

    /// True iff this submitter executes inline on the caller thread.
    pub fn is_inline(&self) -> bool {
        self.workers.is_empty()
    }

    /// Execute `work(rank)` across all `P` ranks and return results in rank
    /// order `0..P-1`.
    ///
    /// When `P == 1`, calls `work(0)` directly on the caller thread with zero
    /// synchronization or thread hops.
    pub fn run_per_rank<T, F>(&self, work: F) -> Vec<T>
    where
        T: Send + 'static,
        F: Fn(usize) -> T + Send + Sync + 'static,
    {
        if self.workers.is_empty() {
            return vec![work(0)];
        }
        let rank_count = self.workers.len();
        let work = Arc::new(work);
        let results: Arc<Vec<Mutex<Option<T>>>> =
            Arc::new((0..rank_count).map(|_| Mutex::new(None)).collect());
        let submitter = Submitter::here();
        let mut gens = Vec::with_capacity(rank_count);
        for (rank, worker) in self.workers.iter().enumerate() {
            let w = Arc::clone(&work);
            let r = Arc::clone(&results);
            let gen = worker.dispatch(
                submitter,
                Box::new(move || {
                    let val = w(rank);
                    *r[rank].lock().expect("result mutex poisoned") = Some(val);
                }),
            );
            gens.push(gen);
        }
        let mut first_panic = None;
        for (worker, gen) in self.workers.iter().zip(gens) {
            if let Err(panic) = worker.wait(gen) {
                if first_panic.is_none() {
                    first_panic = Some(panic);
                }
            }
        }
        if let Some(panic) = first_panic {
            panic.resume();
        }
        results
            .iter()
            .map(|slot| {
                slot.lock()
                    .expect("result mutex poisoned")
                    .take()
                    .expect("invariant violated: rank worker completed without result")
            })
            .collect()
    }
}
