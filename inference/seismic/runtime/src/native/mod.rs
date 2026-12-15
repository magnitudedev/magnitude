//! Device submission primitives shared by typed launches, storage moves and fills.
//! Compiled programs and their graph caches live in `execution`.

pub(crate) mod cpu;
mod cuda;
pub(crate) mod moves;
pub mod timeline;
pub mod trace;
pub mod transfer;
#[cfg(not(target_os = "macos"))]
pub(crate) mod vulkan;

use crate::api::tensor::TensorInner;
use crate::api::{device::DeviceInner, CallError};
use crate::backends::{cpu_buffer, OpenedKind};
use crate::completion::{Committed, DeviceCompletion, IssuedFailure, RouteSubmission};
use crate::storage::{Allocation, AllocationPermit};
use seismic_lang::registry::BackendName;
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::graph_cost::GraphCensus;
pub use seismic_native_target::workers::Workers;
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

/// Counts of captures and parameter updates made by compiled step plans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphReplays {
    pub recorded: u64,
    pub updated: u64,
}

impl GraphReplays {
    /// The two counts together.
    pub fn plus(self, other: Self) -> Self {
        Self {
            recorded: self.recorded + other.recorded,
            updated: self.updated + other.updated,
        }
    }

    /// What was counted since `earlier`, a reading of the same counts.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            recorded: self
                .recorded
                .checked_sub(earlier.recorded)
                .expect("graph counts only grow"),
            updated: self
                .updated
                .checked_sub(earlier.updated)
                .expect("graph counts only grow"),
        }
    }
}

#[derive(Default)]
pub(crate) struct NativeState {
    /// Held from encoding a submission to recording its allocation fences.
    order: Mutex<()>,
    #[cfg(not(target_os = "macos"))]
    vulkan_fill_queue: Mutex<Option<Arc<vulkan::VulkanFillQueue>>>,
    graph_budget: Mutex<GraphCensus>,
    recorded: AtomicU64,
    record_nanos: AtomicU64,
    updated: AtomicU64,
    exact_replays: AtomicU64,
    direct_fallback: AtomicU64,
}

impl NativeState {
    #[cfg(test)]
    pub(crate) fn order_available(&self) -> bool {
        self.order.try_lock().is_ok()
    }

    pub(crate) fn lock_order(&self) -> std::sync::MutexGuard<'_, ()> {
        self.order
            .lock()
            .expect("native submission order lock is never poisoned")
    }

    pub(crate) fn graph_replays(&self) -> GraphReplays {
        GraphReplays {
            recorded: self.recorded.load(Ordering::Relaxed),
            updated: self.updated.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn graph_record_seconds(&self) -> f64 {
        self.record_nanos.load(Ordering::Relaxed) as f64 * 1e-9
    }

    pub(crate) fn graph_budget(&self) -> GraphCensus {
        *self
            .graph_budget
            .lock()
            .expect("graph budget lock is never poisoned")
    }

    pub(crate) fn record_capture(&self, elapsed: std::time::Duration) {
        self.recorded.fetch_add(1, Ordering::Relaxed);
        self.record_nanos
            .fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_replay(&self, updated: bool) {
        let counter = if updated {
            &self.updated
        } else {
            &self.exact_replays
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_direct_fallback(&self) {
        self.direct_fallback.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn whole_step_counts(&self) -> (u64, u64) {
        (
            self.recorded.load(Ordering::Relaxed)
                + self.updated.load(Ordering::Relaxed)
                + self.exact_replays.load(Ordering::Relaxed),
            self.direct_fallback.load(Ordering::Relaxed),
        )
    }
}

/// A cached graph owns its contribution to the device census. Cache eviction
/// releases the contribution together with the backend graph.
pub(crate) struct GraphHold {
    device: Arc<DeviceInner>,
    census: GraphCensus,
}

impl GraphHold {
    pub(crate) fn new(
        device: &Arc<DeviceInner>,
        census: GraphCensus,
    ) -> Result<Self, ExecutionError> {
        let mut budget = device
            .native
            .graph_budget
            .lock()
            .expect("graph budget lock is never poisoned");
        let grown = budget
            .plus(census)
            .ok_or_else(|| ExecutionError::SubmissionFailed("graph census overflow".into()))?;
        device
            .graph_cost
            .bytes(grown)
            .ok_or_else(|| ExecutionError::SubmissionFailed("graph cost overflow".into()))?;
        *budget = grown;
        Ok(Self {
            device: Arc::clone(device),
            census,
        })
    }
}

impl Drop for GraphHold {
    fn drop(&mut self) {
        let mut budget = self
            .device
            .native
            .graph_budget
            .lock()
            .expect("graph budget lock is never poisoned");
        *budget = budget
            .minus(self.census)
            .expect("a live graph is charged to its device");
        if budget.graphs == 0 {
            *budget = GraphCensus::default();
        }
    }
}

/// What was formed, for tuning records and measurement attribution: the
/// backend, entry, element bindings, specialization, rendered-source digest
/// and toolchain.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeArtifactIdentity(pub String);
pub(crate) fn backend_name(kind: &OpenedKind) -> BackendName {
    match kind {
        OpenedKind::Cpu(_) => BackendName::Cpu,
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => BackendName::Metal,
        OpenedKind::Cuda(_) => BackendName::Cuda,
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(_) => BackendName::Vulkan,
    }
}

/// One entry per access group with merged write access, in group order:
/// the order device permits are taken in, so concurrent submitters cannot
/// deadlock. Slab regions and their address table share one group.
pub(crate) fn merge_access(
    access: impl IntoIterator<Item = (Arc<Allocation>, bool)>,
) -> Vec<(Arc<Allocation>, bool)> {
    let mut merged: BTreeMap<usize, (Arc<Allocation>, bool)> = BTreeMap::new();
    for (allocation, write) in access {
        merged
            .entry(allocation.access_identity())
            .and_modify(|(_, current)| *current |= write)
            .or_insert((allocation, write));
    }
    merged.into_values().collect()
}

/// A single submission owns host exclusion, queue ordering and fence
/// publication together. Acquire permits before entering submission order.
/// Release that order before waiting for the device or calling a host effect.
pub(crate) struct QueueIssue<'d, P = Vec<(AllocationPermit, bool)>> {
    _order: std::sync::MutexGuard<'d, ()>,
    permits: P,
    queue: NativeQueue,
    pub(crate) after: Vec<Arc<dyn DeviceCompletion>>,
    // Field order is the release order, including on partial acquisition.
    // A last-use destructor may itself need a Fill to make progress.
    displaced: crate::storage::DisplacedFences,
}

impl<'d> QueueIssue<'d> {
    pub(crate) fn acquire(
        device: &'d DeviceInner,
        queue: NativeQueue,
        access: &[(Arc<Allocation>, bool)],
    ) -> Result<Self, ExecutionError> {
        let permits = access
            .iter()
            .map(|(alloc, write)| {
                alloc
                    .acquire_for_device(*write)
                    .map(|permit| (permit, *write))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::with_permits(&device.native, queue, permits)
    }
}

impl<'d, P: AsRef<[(AllocationPermit, bool)]>> QueueIssue<'d, P> {
    pub(crate) fn with_permits(
        native: &'d NativeState,
        queue: NativeQueue,
        permits: P,
    ) -> Result<Self, ExecutionError> {
        let mut issue = Self {
            _order: native.lock_order(),
            permits,
            queue,
            after: Vec::new(),
            displaced: Default::default(),
        };
        issue.order_uses()?;
        Ok(issue)
    }

    fn order_uses(&mut self) -> Result<(), ExecutionError> {
        for (permit, write) in self.permits.as_ref() {
            permit.allocation().queue_order_into(
                self.queue, *write, &mut self.after, &mut self.displaced,
            )?;
        }
        Ok(())
    }

    /// Only after physically retiring the prefix. Keep host exclusion while
    /// the producer runs, but let other device work (including a pending
    /// slab repoint) acquire submission order. Recheck every access group
    /// under the new order, including uses that arrived during the wait.
    #[cfg(any(test, not(target_os = "macos")))]
    pub(crate) fn outside_order<T>(
        mut self,
        native: &'d NativeState,
        wait: impl FnOnce() -> T,
    ) -> (Self, Result<T, ExecutionError>) {
        drop(self._order);
        self.after.clear();
        drop(std::mem::take(&mut self.displaced));
        let answer = wait();
        self._order = native.lock_order();
        let result = self.order_uses().map(|()| answer);
        (self, result)
    }

    pub(crate) fn publish(mut self, fence: &Arc<dyn DeviceCompletion>) {
        for (permit, write) in self.permits.as_ref() {
            permit.allocation().record_device_use_into(
                crate::storage::DeviceQueue::Native(self.queue),
                Arc::clone(fence),
                *write,
                &mut self.displaced,
            );
        }
    }

    /// An encoder may issue a prefix without supplying a completion fence.
    /// Advance all possibly written generations before dropping any permits.
    pub(crate) fn invalidate_writes(&self) {
        for (permit, write) in self.permits.as_ref() {
            if *write {
                permit.allocation().bump_write_generation();
            }
        }
    }

    pub(crate) fn quarantine(&self, error: &ExecutionError) {
        for (permit, _) in self.permits.as_ref() {
            permit.allocation().quarantine_unfenced(error.clone());
        }
    }
}

/// A fill retains its backing allocations through physical completion.
pub struct FillCompletion {
    route: Arc<RouteSubmission>,
    views: Vec<Arc<TensorInner>>,
}

impl Drop for FillCompletion {
    fn drop(&mut self) {
        if let Err(error) = self.route.retire() {
            IssueOwners::Views(&self.views).quarantine(&error);
            std::mem::forget(Arc::clone(&self.route));
        }
    }
}

impl FillCompletion {
    /// A terminal fault can be collected by `wait`. Losing observation of
    /// the fence keeps the entry in flight and closes every alias.
    pub fn is_complete(&self) -> Result<bool, CallError> {
        self.route.retired().map_err(|error| {
            self.close_access(&error);
            CallError::Execution(error)
        })
    }

    fn close_access(&self, error: &ExecutionError) {
        for view in &self.views {
            view.allocation().quarantine_unfenced(error.clone());
        }
    }

    fn finish(&self) -> Result<(), CallError> {
        self.route.finish().inspect_err(|err| {
            if let Some(error) = err.unfenced_error() {
                self.close_access(error);
            }
        })
    }

    pub fn has_issue_failure(&self) -> bool {
        matches!(&*self.route, RouteSubmission::Failed(_))
    }

    pub fn wait(self) -> Result<(), CallError> {
        self.finish()
    }

    pub fn device_seconds(&self) -> Result<f64, CallError> {
        self.finish()?;
        self.route
            .committed()
            .device_seconds()
            .map_err(CallError::Execution)
    }
}

/// The device queue a native submission runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeQueue {
    /// The device's compute queue.
    Compute,
    /// Fill work: moves into device memory and their waits, which overlap
    /// compute where the backend runs a fill queue beside it
    /// ([`BackendName::fills_beside_compute`]), and are compute work
    /// elsewhere.
    ///
    /// [`BackendName::fills_beside_compute`]: seismic_lang::registry::BackendName::fills_beside_compute
    Fill,
}

impl NativeQueue {
    pub(crate) const ALL: [Self; 2] = [Self::Compute, Self::Fill];

    /// The queue fill-copy DMA runs on: `NativeQueue::Fill` wherever the
    /// opened device has a side/fill queue beside compute.
    fn on_fill_copies(device: &DeviceInner) -> Self {
        if device.fills_beside_compute() {
            Self::Fill
        } else {
            Self::Compute
        }
    }
}
/// One byte-identical copy in [`submit_fill_copies`].
pub struct FillCopyRun<'a> {
    pub source: &'a Arc<TensorInner>,
    pub source_offset: u64,
    pub destination: &'a Arc<TensorInner>,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// Queue `runs` as one hardware-ordered copy batch on `NativeQueue::Fill`
/// (on CUDA: `cuMemcpyHtoDAsync` / `cuMemcpyDtoDAsync` on `NativeStream::Fill`,
/// followed by `cuEventRecord` so subsequent `NativeQueue::Compute` work
/// reading any written allocation waits via `cuStreamWaitEvent`).
pub fn submit_fill_copies(
    device: &Arc<crate::api::device::DeviceInner>,
    runs: &[FillCopyRun<'_>],
) -> Result<FillCompletion, CallError> {
    submit_fill_copies_with(device, runs, |device, after, runs| match &device.kind {
        OpenedKind::Cuda(opened) => cuda::encode_fill_copies(opened.service(), after, runs),
        OpenedKind::Cpu(_) => {
            let start = trace::host_seconds();
            let mut steps = Vec::with_capacity(runs.len());
            for run in runs {
                if run.bytes == 0 {
                    continue;
                }
                let src_base = cpu_buffer(run.source.allocation()).data_pointer();
                let dst_base = run
                    .destination
                    .allocation()
                    .storage()
                    .host_address()
                    .ok_or_else(|| {
                        EncodeFailure::uncommitted(CallError::Execution(
                            ExecutionError::SubmissionFailed(
                                "a CPU fill copy destination has no host address".into(),
                            ),
                        ))
                    })?;
                let src_off = (run.source.byte_offset() + run.source_offset) as usize;
                let dst_off = (run.destination.byte_offset() + run.destination_offset) as usize;
                // SAFETY: bounds checked above.
                steps.push((
                    unsafe { src_base.add(src_off) },
                    unsafe { dst_base.as_ptr().add(dst_off) },
                    run.bytes as usize,
                ));
            }
            for (src, dst, len) in steps {
                // SAFETY: live, bounds-checked views held by `access` permits.
                unsafe { std::ptr::copy(src, dst, len) };
            }
            let end = trace::host_seconds();
            Ok(Committed::Cpu {
                outcome: Ok(()),
                interval: (start, end),
                launches: None,
            })
        }
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => Err(EncodeFailure::uncommitted(CallError::Execution(
            ExecutionError::SubmissionFailed("fill DMA copies are not supported on Metal".into()),
        ))),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => vulkan::encode_fill_copies(
            opened.service(),
            &device.native.vulkan_fill_queue,
            device.device_id(),
            after,
            runs,
        ),
    })
}

fn submit_fill_copies_with(
    device: &Arc<crate::api::device::DeviceInner>,
    runs: &[FillCopyRun<'_>],
    encode_runs: impl FnOnce(
        &Arc<crate::api::device::DeviceInner>,
        &[Arc<dyn DeviceCompletion>],
        &[FillCopyRun<'_>],
    ) -> Result<Committed, EncodeFailure>,
) -> Result<FillCompletion, CallError> {
    if runs.is_empty() {
        return Err(CallError::Execution(ExecutionError::SubmissionFailed(
            "empty fill copy batch".into(),
        )));
    }
    seismic_memory::assert_blocking_allocation_allowed("submit_fill_copies");
    let refused = |why: String| CallError::Execution(ExecutionError::SubmissionFailed(why));
    for run in runs {
        if !Arc::ptr_eq(run.source.device(), device)
            || !Arc::ptr_eq(run.destination.device(), device)
        {
            return Err(refused(
                "a fill copy tensor belongs to another device".into(),
            ));
        }
        if run.source.is_slab_view() || run.destination.is_slab_view() {
            return Err(refused(
                "a fill copy cannot transfer a slab view directly".into(),
            ));
        }
        if run.destination.is_read_only()
            && !(run.destination.is_host_mirror_of(run.source)
                && run.source_offset == run.destination_offset)
        {
            return Err(refused("a fill copy destination is read-only".into()));
        }
        let within = |tensor: &crate::api::tensor::TensorInner, offset: u64| {
            offset
                .checked_add(run.bytes)
                .is_some_and(|end| end <= tensor.byte_len())
        };
        if !within(run.source, run.source_offset)
            || !within(run.destination, run.destination_offset)
        {
            return Err(refused("a fill copy range lies outside its tensor".into()));
        }
    }
    for run in runs {
        run.source.wait_adopted().map_err(CallError::Execution)?;
        run.destination
            .wait_adopted()
            .map_err(CallError::Execution)?;
    }
    let access = merge_access(runs.iter().flat_map(|run| {
        [
            (run.source.allocation().clone(), false),
            (run.destination.allocation().clone(), true),
        ]
    }));
    // The access group identifies the queue hazard. Distinct views in
    // one group may still own independent pool leases, so retain each view.
    let views: Vec<_> = runs
        .iter()
        .flat_map(|run| [Arc::clone(run.source), Arc::clone(run.destination)])
        .collect();
    let mut issued = IssuedWork(None, IssueOwners::Views(&views));
    let issue = QueueIssue::acquire(device, NativeQueue::on_fill_copies(device), &access)
        .map_err(CallError::Execution)?;
    device.ran_work();
    let route = match encode_runs(device, &issue.after, runs)
        .map(RouteSubmission::Committed)
        .or_else(EncodeFailure::completion)
    {
        Ok(route) => Arc::new(route),
        Err(err) => {
            if let Some(error) = err.unfenced_error() {
                issued.quarantine(error);
            }
            return Err(err);
        }
    };
    let route = issued.0.insert(route);
    let completion: Arc<dyn DeviceCompletion> = route.clone();
    issue.publish(&completion);
    Ok(FillCompletion {
        route: issued.take(),
        views,
    })
}

/// Preserve all bindings when issued work loses its physical fence. A fill
/// owns individual slab leases, while moves cover entire hazard domains.
enum IssueOwners<'a> {
    Views(&'a [Arc<TensorInner>]),
    Domains(&'a [&'a Arc<Allocation>]),
}

impl IssueOwners<'_> {
    fn quarantine(&self, error: &ExecutionError) {
        match self {
            Self::Views(views) => {
                for view in *views {
                    view.allocation().quarantine_unfenced(error.clone());
                    std::mem::forget(Arc::clone(view));
                }
            }
            Self::Domains(domains) => {
                for domain in *domains {
                    domain.quarantine_unfenced(error.clone());
                    std::mem::forget(Arc::clone(domain));
                }
            }
        }
    }
}

/// Retire on unwind until the caller has published the completion.
struct IssuedWork<'a>(Option<Arc<RouteSubmission>>, IssueOwners<'a>);

impl<'a> IssuedWork<'a> {
    fn for_domains(domains: &'a [&'a Arc<Allocation>]) -> Self {
        Self(None, IssueOwners::Domains(domains))
    }

    fn quarantine(&self, error: &ExecutionError) {
        self.1.quarantine(error);
    }

    fn take(mut self) -> Arc<RouteSubmission> {
        self.0.take().expect("issued work has a route")
    }
}

impl Drop for IssuedWork<'_> {
    fn drop(&mut self) {
        if let Some(route) = self.0.take() {
            if let Err(error) = route.retire() {
                self.quarantine(&error);
                std::mem::forget(route);
            }
        }
    }
}

/// Encoding failed: the error, and the device work committed before it,
/// which runs on the storage the work touches ([`Self::completion`]).
pub(super) struct EncodeFailure {
    pub(super) error: CallError,
    pub(super) committed: Option<Committed>,
}

impl EncodeFailure {
    /// The submission's outcome: work committed before the failure is
    /// issued work whose completion reports the failure; only entirely
    /// unissued work is refused at once.
    fn completion(self) -> Result<RouteSubmission, CallError> {
        match self.committed {
            Some(submitted) => Ok(RouteSubmission::Failed(Box::new(IssuedFailure {
                submitted,
                issue: self.error,
            }))),
            None => Err(self.error),
        }
    }

    /// A failure before any device work was committed.
    fn uncommitted(error: CallError) -> Self {
        Self {
            error,
            committed: None,
        }
    }
}

#[cfg(test)]
mod issue_lifecycle_tests {
    use super::*;
    #[test]
    fn host_decision_releases_order_and_follows_intervening_fill() {
        let device = crate::devices::Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        let tensor = TensorInner::from_host(
            &crate::memory::Charges::tally(&device),
            seismic_lang::registry::dense(seismic_lang::types::DType::I32),
            &[1], &[0; 4],
        ).unwrap();
        let access = [(tensor.allocation().clone(), true)];
        let compute = QueueIssue::acquire(&device, NativeQueue::Compute, &access).unwrap();
        assert!(!device.native.order_available());
        let done = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let pending: Arc<dyn DeviceCompletion> =
            Arc::new(crate::execution::dispatch::BackendSubmission::Delayed(done.clone()));
        let (compute, result) = compute.outside_order(&device.native, || {
            assert!(device.native.order_available());
            QueueIssue::acquire(&device, NativeQueue::Fill, &access).unwrap().publish(&pending);
        });
        *done.0.lock().unwrap() = true;
        done.1.notify_all();
        result.unwrap();
        assert!(!device.native.order_available());
        assert!(compute.after.iter().any(|use_| Arc::ptr_eq(use_, &pending)));
    }

    #[test]
    fn issued_failure_returns_its_completion_and_reports_issue_and_retirement() {
        let issue =
            CallError::Execution(ExecutionError::SubmissionFailed("synthetic issue".into()));
        assert!(
            matches!(EncodeFailure::uncommitted(issue.clone()).completion(), Err(error) if error == issue)
        );
        for outcome in [
            Ok(()),
            Err(ExecutionError::SubmissionFailed("retire failed".into())),
            Err(ExecutionError::SynchronizationFailed("lost fence".into()).unfenced()),
        ] {
            let route = EncodeFailure {
                error: issue.clone(),
                committed: Some(Committed::Cpu {
                    outcome: outcome.clone(),
                    interval: (1., 2.),
                    launches: None,
                }),
            }
            .completion()
            .ok()
            .expect("issued work returns its completion");
            assert_eq!(route.completed(), outcome.clone().map(|()| true));
            let expected = match outcome {
                Ok(()) => issue.clone(),
                Err(completion) => CallError::Execution(ExecutionError::IssueAndCompletionFailed {
                    issue: Box::new(ExecutionError::SubmissionFailed("synthetic issue".into())),
                    completion: Box::new(completion),
                }),
            };
            assert_eq!(route.finish(), Err(expected));
        }
    }
    #[test]
    fn cuda_fill_commit_issue_and_completion_failure_quarantines_source_and_destination_on_owner_drop(
    ) {
        use super::*;
        use seismic_lang::registry::BackendName;
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(BackendName::Cpu)
            .unwrap();
        let make_tensor = |fill: u8| {
            let repr = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
            Arc::new(
                TensorInner::from_host(
                    &crate::memory::Charges::tally(&device),
                    repr,
                    &[4],
                    &[fill; 16],
                )
                .unwrap(),
            )
        };

        // A successfully issued route can lose its fence later. A poll
        // must report that failure before callers recycle a ring entry.
        for poll in [false, true] {
            let source = make_tensor(1);
            let destination = make_tensor(2);
            let weak_src = Arc::downgrade(source.allocation());
            let weak_dst = Arc::downgrade(destination.allocation());
            let lost = ExecutionError::SynchronizationFailed("lost fill".into()).unfenced();
            let run = FillCopyRun {
                source: &source, source_offset: 0, destination: &destination,
                destination_offset: 0, bytes: 16,
            };
            let completion = submit_fill_copies_with(&device, &[run], |_, _, _| {
                Ok(Committed::Cpu {
                    outcome: Err(lost.clone()), interval: (0., 1.), launches: None,
                })
            }).unwrap();
            if poll {
                assert_eq!(completion.is_complete(), Err(CallError::Execution(lost.clone())));
                assert_eq!(source.allocation().acquire(true).err(), Some(lost.clone()));
                assert_eq!(completion.wait(), Err(CallError::Execution(lost)));
            } else {
                drop(completion);
            }
            assert!(source.allocation().is_quarantined());
            assert!(destination.allocation().is_quarantined());
            drop(source);
            drop(destination);
            assert!(weak_src.upgrade().is_some() && weak_dst.upgrade().is_some());
        }

        // Pre-issue refusal releases both views.
        let src_ok = make_tensor(1);
        let dst_ok = make_tensor(2);
        let weak_src_ok = Arc::downgrade(src_ok.allocation());
        let weak_dst_ok = Arc::downgrade(dst_ok.allocation());
        let run_ok = FillCopyRun {
            source: &src_ok,
            source_offset: 0,
            destination: &dst_ok,
            destination_offset: 0,
            bytes: 16,
        };
        let Err(err_ok) = submit_fill_copies_with(&device, &[run_ok], |_, _, _| {
            Err(EncodeFailure::uncommitted(CallError::Execution(
                ExecutionError::SubmissionFailed("synthetic proven pre-issue failure".into()),
            )))
        }) else {
            panic!("proven pre-issue failure must return Err");
        };
        assert!(matches!(
            err_ok,
            CallError::Execution(ExecutionError::SubmissionFailed(_))
        ));
        drop(src_ok);
        drop(dst_ok);
        assert!(
            weak_src_ok.upgrade().is_none(),
            "proven pre-issue error must release source"
        );
        assert!(
            weak_dst_ok.upgrade().is_none(),
            "proven pre-issue error must release destination"
        );

        // A failed event record and lost stream drain quarantine both views.
        let src_unfenced = make_tensor(3);
        let dst_unfenced = make_tensor(4);
        let weak_src_unfenced = Arc::downgrade(src_unfenced.allocation());
        let weak_dst_unfenced = Arc::downgrade(dst_unfenced.allocation());
        let run_unfenced = FillCopyRun {
            source: &src_unfenced,
            source_offset: 0,
            destination: &dst_unfenced,
            destination_offset: 0,
            bytes: 16,
        };
        let Err(err_unfenced) = submit_fill_copies_with(&device, &[run_unfenced], |_, _, _| {
            Err(EncodeFailure::uncommitted(CallError::Execution(
                ExecutionError::IssueAndCompletionFailed {
                    issue: Box::new(ExecutionError::SubmissionFailed(
                        "synthetic end-event record failure".into(),
                    )),
                    completion: Box::new(ExecutionError::SynchronizationFailed(
                        "synthetic stream synchronize failure".into(),
                    ).unfenced()),
                },
            )))
        }) else {
            panic!("commit-time IssueAndCompletionFailed must return Err");
        };
        assert!(err_unfenced.unfenced_error().is_some());
        assert!(src_unfenced.allocation().acquire_for_device(false).is_err());
        assert!(dst_unfenced.allocation().acquire_for_device(true).is_err());
        drop(src_unfenced);
        drop(dst_unfenced);
        assert!(
            weak_src_unfenced.upgrade().is_some(),
            "unfenced IssueAndCompletionFailed must quarantine source allocation across owner drop"
        );
        assert!(
            weak_dst_unfenced.upgrade().is_some(),
            "unfenced IssueAndCompletionFailed must quarantine destination allocation across owner drop"
        );
    }

    #[test]
    fn graph_census_tracks_live_cache_entries() {
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(BackendName::Cpu)
            .unwrap();
        let census = GraphCensus::graph(GraphCensus::launch(32)).unwrap();
        let first = GraphHold::new(&device, census).unwrap();
        let second = GraphHold::new(&device, census).unwrap();
        assert_eq!(device.graph_budget(), census.times(2).unwrap());
        drop(first);
        assert_eq!(device.graph_budget(), census);
        drop(second);
        assert_eq!(device.graph_budget(), GraphCensus::default());
    }
}
