//! A streamed load's expert bank on the device: each group's records, a
//! slab store in the device's granule pool, every layer's and group's
//! words, the staging, and a discrete device's host tier in a pool of host
//! storage, all allocated at load and empty (no warming), and the watcher
//! that serves its steps.

mod flight;
mod open;
#[cfg(test)]
pub(in crate::experts) use open::group_tier_reserve;
mod reactor;
pub(crate) use flight::UnifiedDecodeFlight;
pub(crate) use reactor::DecodeReactor;
mod resize;
mod served;
pub(crate) mod derived;
pub(crate) mod cache;

pub use super::watcher::{GroupLend, ExpertCosts, GroupCost, GroupLayer, LayerTimeline, Span, StepTimeline, LayerCost, LayerExperts, RecordedRoutes, RoutedStep, StepCost, STEP_TRACE};
pub(crate) use super::watcher::{ExpertStep, PromptRoutes, Recording, StepFailure, StepRoute, StepTiming};
use super::watcher::{PlacedLayerWords, PlacedWords, Watcher};
use super::Words;
use crate::planning::{BankLayout, BankPart, BankTier, ExpertBankPlan, PlacedAllocations, RecordTensors, RoutedTensor};
use crate::domain::{BankResize, DomainError, ExpertResidency, HostResidency};
use crate::programs::Chain;
use magnitude_family_contracts::{WeightRole, WeightScope};
use seismic::{Device, Tensor};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use super::{copies, HostCompute, Machine};
pub(crate) use resize::LiveBankStep;
pub(in crate::experts) use resize::Stores;
#[cfg(test)]
pub(in crate::experts) use resize::{
    SYNC_RECLAIM_UNAVAILABLE_RETRIES, SYNC_RECLAIM_UNAVAILABLE_WAIT_STEP, SyncEvictStep,
    sync_reclaim_evict_step,
};
use resize::{Commitment, HostTier};
use crate::storage_thread::StorageThread;
pub use open::LoadPools;
pub(crate) use served::ServedBank;

/// Lightweight per-stack import descriptors retained on `may_hold_homes()`
/// elastic banks (`!plan.resident`) so post-startup settlement and post-shrink
/// regrowth can import missing experts directly into `home(stack) + expert`
/// via the bounded `<= 16 MiB` native import path (`import_expert_ranges_bounded`).
pub(crate) struct HomeRegionImport {
    pub(crate) region: usize,
    pub(crate) weight: crate::WeightPlan,
    pub(crate) stored: crate::Stored,
    pub(crate) entry: crate::native::AttestedImport,
}

pub(crate) struct HomeStackImport {
    pub(crate) group: usize,
    pub(crate) rep_layer: usize,
    pub(crate) home: u64,
    pub(crate) regions: Vec<HomeRegionImport>,
}

pub(crate) struct HomeImporter {
    /// Indexed by physical stack id (`0..stack_count`).
    pub(crate) stacks: Vec<HomeStackImport>,
}

/// Proof token that all mandatory load-phase allocations, uploads,
/// `bind_head`, `measure_load`, and `warm_up` have completed.
///
/// Constructible only at the single end-of-load barrier (`assemble_domain` for
/// `P = 1`, `ShardedMeshExecutor::load` for `P >= 2`, and test harnesses after
/// domain construction) and passed to `seal_load` to transition every
/// `ExpertBank` from `BankPhase::Loading` to `BankPhase::Serving`.
#[derive(Clone, Copy, Debug)]
pub struct LoadComplete(());

impl LoadComplete {
    /// Mint the load-completion seal once all committed load-phase work
    /// (target/head/vision uploads, domain state, pricing, and warmup) has
    /// finished.
    pub fn sealed() -> Self {
        Self(())
    }
}

/// Lifecycle phase of an [`ExpertBank`]:
/// - [`Self::Loading`]: streamed banks open strictly at `plan.floor()`;
///   elastic growth (`grow`, `grow_host`) and post-load host-tier backing
///   (`begin_host_backing`) are forbidden by construction.
/// - [`Self::Serving`]: entered only via [`ExpertBank::seal_load`]; elastic
///   device and host growth are permitted under the ledger's budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BankPhase {
    Loading,
    Serving,
}

const PHASE_LOADING: u8 = 0;
const PHASE_SERVING: u8 = 1;

/// The holdings the bank itself resizes (`BankHolding`): its experts'
/// slots and its host tier's host slots. A stored table's records are the
/// served bank's (`ServedBank`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum BankSlots {
    Experts,
    Host,
}

/// A stored table the bank holds: its plan and the table.
pub(crate) struct HeldTable {
    pub plan: crate::planning::BankTable,
    pub table: Arc<crate::stored_table::StoredTable>,
    /// Its records' last finished resize ([`ElasticBank::record_resize`]).
    pub last_resize: Mutex<Option<BankResize>>,
}

/// Write `blocks` as the first word of a list copy's `grid`, which is its
/// blocks: its row's threadgroups.
fn write_blocks(grid: &seismic::Tensor, blocks: u32) -> Result<(), seismic::TensorError> {
    let mut words = [0u8; 12];
    words[0..4].copy_from_slice(&(blocks as i32).to_le_bytes());
    words[4..8].copy_from_slice(&0i32.to_le_bytes());
    words[8..12].copy_from_slice(&1i32.to_le_bytes());
    grid.clone().write_from_host(&words)
}

/// How a chain [`ExpertBank::begin`] began is served, by each streamed layer's
/// `POLICY_WHOLE` word (`ExpertBank::resident`) and whether it has a grouped
/// step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChainServing {
    /// Per streamed layer, whether `POLICY_WHOLE` is set for this chain.
    /// Whole layers skip `routed_scratch_request` and `run_fill` in prompt
    /// groups, and run their resident decode form (`RunStage::Resident`) when
    /// `has_homes` holds.
    pub whole: Arc<[bool]>,
    /// Whether the bank holds home record views (`ExpertBank::homes`), so
    /// resident decode forms (`RunStage::Resident`) were sealed.
    pub has_homes: bool,
    grouped: bool,
}

impl ChainServing {
    /// Whether every streamed layer is whole.
    pub(crate) fn all_whole(&self) -> bool {
        self.whole.iter().all(|&w| w)
    }

    /// Whether streamed layer `layer` is whole for this chain.
    pub(crate) fn layer_whole(&self, layer: usize) -> bool {
        self.whole.get(layer).copied().unwrap_or(false)
    }

    /// Whether streamed layer `layer` runs its resident decode form
    /// (`RunStage::Resident`). When any later layer is non-whole, the layer
    /// that sets `BankPart::Step` (`sets_step`) stays on `RunStage::Whole`
    /// (with `POLICY_WHOLE = 1, POLICY_RESOLVED = 1`) so `routed_step` writes
    /// `BankPart::Step` for the non-whole layers.
    pub(crate) fn decode_resident(&self, layer: usize, sets_step: bool) -> bool {
        self.has_homes && self.layer_whole(layer) && (!sets_step || self.all_whole())
    }

    /// Whether its grouped steps are scratch-served: a group with at least one
    /// non-whole layer.
    pub(crate) fn scratch(&self) -> bool {
        self.grouped && !self.all_whole()
    }
}

/// A staging pool's conveyor, a view of the lender's lent records, which
/// reads land in, the converts read in place, and the scratch rounds' waits
/// bind as the host's (`BankPart::Conveyor`).
struct PoolConveyor {
    conveyor: Tensor,
}

pub(crate) struct ExpertBank {
    /// Every allocation the plan lays out (`ExpertBankPlan::layout`).
    layout: BankLayout<Tensor>,
    /// The placed parts' words of the floor's one place, held for the load,
    /// and those of a group's more places while one holds them
    /// (`Self::hold_places`), which every step binds then.
    floor: PlacedAllocations<Tensor>,
    held: Mutex<Option<PlacedAllocations<Tensor>>>,
    /// The device the bank's words are held on.
    device: Device,
    /// Each layer's staging pool of each routed tensor
    /// (`ExpertBankPlan::staging_pools`).
    pool_of: Vec<RecordTensors<usize>>,
    /// Per-pool typed strided views (`Tensor::carried_records`) over the
    /// unified byte-typed staging buffers (`layout.staging`), populated on
    /// `Placer::Bank` where device kernels bind `BankPart::Staging`.
    staging_views: Vec<Tensor>,
    /// Each staging pool's conveyor views.
    conveyors: Vec<PoolConveyor>,
    /// Each layer's scratch tier view of each routed tensor: its form's view
    /// of the scratch in the lender's lent records, its leading experts
    /// (`BankPart::Scratch`).
    scratch: Vec<RecordTensors<Tensor>>,
    /// Each layer's home records of each routed tensor, of a bank planned
    /// whole (`ExpertBankPlan::resident`): the leading view of its
    /// experts from its home record in its group's records, where a whole
    /// bank holds expert `e` at record `home + e`, which its resident form
    /// reads in place (`WeightPart::Home`). A view of its store's region,
    /// which reaches whatever records the store holds; bound, it is read
    /// only while the bank is whole, and so held.
    homes: Option<Vec<RecordTensors<Tensor>>>,
    /// The decode steps begun resident ([`Self::resident_decodes`]).
    #[cfg(test)]
    resident_decodes: std::sync::atomic::AtomicU64,
    /// Each group's records' store in the device's pool
    /// (`BankAllocation::Records`): what the bank's slots commit.
    stores: Arc<Stores>,
    /// Direct handle to the host tier's slab stores (same `Arc<Stores>` as
    /// `host.stores`), so prefill DMA resolves slab views without locking
    /// `host` during background host-tier resizes.
    host_stores: Option<Arc<Stores>>,
    /// A host tier's records' stores and the host slots they commit; none
    /// on unified memory.
    host: Option<Mutex<HostTier>>,
    /// Whether post-startup host-tier backing (`ExpertBank::begin_host_backing`)
    /// has already been started; makes `begin_host_backing` idempotent across
    /// both `P = 1` (`ServedBank`) and `P >= 2` (`ShardedMeshExecutor`).
    host_backing_started: std::sync::atomic::AtomicBool,
    /// Number of concurrent mesh ranks in this process sharing `HostRam` and
    /// any discrete host-RAM aperture (`1` for single-GPU, `P >= 2` set by
    /// `begin_host_backing_shared`), used by `host_guard` and
    /// `follow_live_target` so multi-GPU WDDM ranks never oversubscribe shared
    /// non-local segments (#714).
    shared_host_ranks: std::sync::atomic::AtomicUsize,
    /// Each layer's slot map: its view of its group's map
    /// (`BankPart::SlotMap`).
    slot_maps: Vec<Tensor>,
    /// Per-layer 1-word view of `policy[POLICY_WHOLE]` (`BankPart::Resident`),
    /// which `routed_scratch_request` (`unless (resident)`) reads so whole
    /// layers skip scratch requests independently of partial siblings.
    layer_residents: Vec<Tensor>,
    watcher: Watcher,
    /// Each streamed layer's scratch table as the host addresses it, which
    /// a step's fill is marked followed in ([`Self::fill_followed`]).
    scratch_tables: Vec<super::exchange::ExchangeTable>,
    /// Each streamed layer's lines as the load measured them
    /// (`assessment::BankLines::of_bank`), each sited layer's CPU lines and
    /// each layer's landing line among them where the bank measured them.
    lines: std::sync::Arc<[crate::assessment::BankLines]>,
    /// What the bank commits, and the resize running.
    commitment: Mutex<Commitment>,
    /// Its experts' slots' last finished resize
    /// ([`ElasticBank::record_resize`]).
    last_resize: Mutex<Option<BankResize>>,
    /// The thread its records' growths claim their storage on (a host
    /// tier's runs on its own, `HostTier::thread`).
    resize_thread: StorageThread,
    /// Held across every rise of the bank's charge off the domain's thread
    /// ([`Self::hold_rises`]).
    rises: Arc<Mutex<()>>,
    /// The plan the bank opened with: its ceiling, its granule and its
    /// layout.
    plan: ExpertBankPlan,
    /// What the plan derives of each count the bank may hold, derived as it
    /// opened (`ExpertBankPlan::counts`): its floor, and each group's
    /// records and their charge at any slots or host slots.
    counts: Arc<crate::planning::BankCounts>,
    /// Its cache on its stores' ledgers, which each growth's slots are
    /// recorded allocated in as their storage is backed, on the resize
    /// thread ([`resize::grow_by_slots`]).
    pub(super) cache: Arc<cache::BankCache>,
    /// Unified copy-engine-first `ExpertTransport` owning `LinkMover` hint
    /// tracking, M7 on-demand decode DMA, and producer-enqueued prefill DMA.
    transport: Arc<super::transport::ExpertTransport>,
    /// Dedicated async decode DMA reactor (present when M7 decode DMA is active),
    /// eliminating per-layer synchronous host barriers from `StepSubmitter`.
    decode_reactor: Option<DecodeReactor>,
    /// Single-owner device-VRAM mirror of `policy`, `tier`, and `map` words
    /// `0..5` on discrete CUDA (`None` on unified-memory / non-CUDA backends).
    mirror: Option<Arc<super::mirror::DeviceTableMirror>>,
    /// Bounded disk importer for elastic `may_hold_homes()` banks (`!plan.resident`).
    home_importer: Option<Arc<HomeImporter>>,
    /// Ledger reclaimer holding the `CacheKind::Table` claim for pageable
    /// `HostOverflow` RAM beyond the driver's pinned host-tier aperture.
    overflow_reclaimer: Mutex<Option<Arc<super::overflow::HostOverflowReclaimer>>>,
    /// Hard load-phase barrier (`PHASE_LOADING` until [`Self::seal_load`] is
    /// called with [`LoadComplete`], then `PHASE_SERVING`).
    phase: std::sync::atomic::AtomicU8,
}

/// The threads a bank's resizes keep busy beside decode: the host tier's
/// [`StorageThread`], which backs the tier beside early decode; its records'
/// own runs only a resize's storage work, never for a decode's length.
pub(in crate::experts) const RESIZE_THREADS: usize = 1;

impl Drop for ExpertBank {
    /// A running growth ends at its next slot, so the resize thread, which
    /// the bank's fields join as they drop, backs nothing more for a bank
    /// that is gone.
    fn drop(&mut self) {
        if let Some(reclaimer) = self.overflow_reclaimer.lock().expect("overflow reclaimer").take() {
            reclaimer.release_claim();
        }
        for tier in BankTier::ALL {
            self.stop_growth(tier);
        }
    }
}

impl ExpertBank {
    /// Starve the load's host for `duration` from now: its pulse does not
    /// beat and no answer is written meanwhile, so a wait that spins then
    /// ends before its answer (a test's; `Pulse::starve`).
    #[cfg(test)]
    pub(crate) fn starve(&self, duration: std::time::Duration) {
        self.watcher.starve(duration);
    }

    /// Import every expert of a whole bank (`ExpertBankPlan::whole`) into
    /// its home record before any step, as the watcher started holding it:
    /// each layer's stack of each routed tensor by `import` (its resident
    /// plan and the records it lands in, as the resident stack's
    /// `[E, N, K]`).
    pub fn import_whole<E>(
        &self,
        import: &mut dyn FnMut(
            &crate::WeightPlan,
            &Tensor,
            &dyn Fn(u64) -> Result<Tensor, String>,
        ) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<String>,
    {
        let homes = self
            .homes
            .as_ref()
            .ok_or_else(|| E::from("a whole bank's import beside no home records".to_owned()))?;
        for (index, (layer, homes)) in self.plan.layers().iter().zip(homes).enumerate() {
            if index != self.plan.stack_representative(layer.physical_stack) {
                continue;
            }
            let first = self.plan.home(index);
            for ((kind, home), (_, resident)) in homes.iter().zip(layer.resident.iter()) {
                let region = self
                    .plan
                    .regions(layer.group)
                    .iter()
                    .position(|(of, _)| *of == kind)
                    .ok_or_else(|| E::from("a home record of a tensor its group's regions lack".to_owned()))?;
                import(resident, home, &|expert| {
                    let slot = usize::try_from(first + expert)
                        .map_err(|_| "an expert record exceeds the host".to_owned())?;
                    self.stores
                        .view(layer.group, region, slot)
                        .ok_or_else(|| format!("home record {slot} of group {} is not held", layer.group))
                })?;
            }
        }
        Ok(())
    }


    /// The plan the bank opened with.
    pub fn plan(&self) -> &ExpertBankPlan {
        &self.plan
    }

    /// Current lifecycle phase (`BankPhase::Loading` until [`Self::seal_load`]).
    pub(crate) fn phase(&self) -> BankPhase {
        match self.phase.load(Ordering::Acquire) {
            PHASE_SERVING => BankPhase::Serving,
            _ => BankPhase::Loading,
        }
    }

    /// Whether load completion has been sealed (`BankPhase::Serving`).
    pub(crate) fn is_serving(&self) -> bool {
        self.phase() == BankPhase::Serving
    }

    /// Transition this bank from [`BankPhase::Loading`] to [`BankPhase::Serving`]
    /// once all mandatory load-phase allocations, uploads, `bind_head`,
    /// `measure_load`, and `warm_up` have finished. Idempotent.
    pub(crate) fn seal_load(&self, _seal: LoadComplete) {
        self.phase.store(PHASE_SERVING, Ordering::Release);
    }

    /// Whether every streamed layer currently has `POLICY_WHOLE == 1` published
    /// (every expert seated at `home(stack) + expert` and dispatching
    /// `RunStage::Resident`).
    pub(crate) fn all_whole_published(&self) -> bool {
        self.watcher.shared().all_whole_published()
    }

    /// Whether this elastic bank has grown enough backed VRAM records for at
    /// least one group to fit all of its experts (`group_fits_all_experts`)
    /// while `POLICY_WHOLE` is not yet published across all layers.
    pub(crate) fn needs_rehome(&self) -> bool {
        if !self.is_serving() || !self.plan.may_hold_homes() || self.all_whole_published() {
            return false;
        }
        let slots = self.slots();
        (0..self.plan.groups().len()).any(|group| {
            let total_experts: u64 = self.plan.member_experts(group).sum();
            total_experts > 0 && self.counts.records_at(group, slots) >= total_experts
        })
    }

}

/// Structured reason an idle-boundary home rehome / missing-expert fill paused
/// for headroom or a transient capacity refusal, carrying the exact condition
/// [`ExpertBank::can_begin_rehome`] must observe before retrying so background
/// rehome neither breaks the bank nor hot-spins on unchanged ledger readings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RehomeHeadroomBlock {
    pub(super) required_bytes: u64,
    pub(super) contract: Option<seismic::Contract>,
    pub(super) uma_slab_fault: bool,
    pub(super) blocked_readings: u64,
}

/// Outcome of one idle-boundary home rehome / missing-expert fill pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RehomeOutcome {
    /// Whether any expert was moved into its home slot or loaded from host/disk.
    pub(super) changed: bool,
    /// Structured headroom/capacity pause if rehome stopped early because live
    /// UMA slab-fault headroom dropped below the store's supply reserve or a
    /// transient allocation hit a capacity refusal; `None` otherwise.
    pub(super) headroom_block: Option<RehomeHeadroomBlock>,
    /// Whether at least one group was skipped solely because `allow_disk_fill`
    /// was `false` (active request decode) and missing experts remain on disk.
    pub(super) deferred_for_disk: bool,
}

/// Classify a [`seismic::ExecutionError`] as a transient memory-capacity
/// refusal (`Some(required_bytes)`), leaving terminal failures such as
/// `DeviceLost`, `SubmissionFailed`, `SynchronizationFailed`, and
/// `ConstructionContradiction` as `None`.
fn execution_capacity_refusal(error: &seismic::ExecutionError) -> Option<u64> {
    if error.is_device_lost() {
        return None;
    }
    if let Some((required, _)) = error.capacity_refusal() {
        return Some(required.max(1));
    }
    match error {
        seismic::ExecutionError::AllocationFailed(_) => Some(1),
        seismic::ExecutionError::IssueAndCompletionFailed { issue, completion } => {
            execution_capacity_refusal(issue).or_else(|| execution_capacity_refusal(completion))
        }
        _ => None,
    }
}

/// Classify a [`seismic::TensorError`] as a transient memory-capacity refusal
/// (`Some(required_bytes)`), leaving layout/IO/device-loss failures as `None`.
fn tensor_capacity_refusal(error: &seismic::TensorError) -> Option<u64> {
    match error {
        seismic::TensorError::Execution(execution) => execution_capacity_refusal(execution),
        _ => None,
    }
}

/// Classify a [`seismic::TransferError`] as a transient memory-capacity refusal
/// (`Some(required_bytes)`), leaving invalid runs, `InPlace`, and fatal device
/// errors as `None`.
fn transfer_capacity_refusal(error: &seismic::TransferError) -> Option<u64> {
    match error {
        seismic::TransferError::RefusedBeforeIssue(execution)
        | seismic::TransferError::Execution(execution) => execution_capacity_refusal(execution),
        seismic::TransferError::InPlace | seismic::TransferError::Run(_) => None,
    }
}

/// Classify a [`crate::WeightImportError`] as a transient memory-capacity
/// refusal (`Some((contract, required_bytes))`), leaving genuine fatal errors
/// (`Artifact`, `Read`, `Invalid`, `Device`, `DeviceLost`, `Invariant`, etc.)
/// as `None`.
fn weight_import_capacity_refusal(
    error: &crate::WeightImportError,
) -> Option<(seismic::Contract, u64)> {
    match error {
        crate::WeightImportError::Refused {
            contract,
            required,
            ..
        } => Some((*contract, (*required).max(1))),
        crate::WeightImportError::Allocation(
            crate::AllocationError::Tensor(tensor)
            | crate::AllocationError::Workflow(seismic::WorkflowError::TensorView(tensor)),
        ) => tensor_capacity_refusal(tensor).map(|required| (seismic::Contract::Upload, required)),
        crate::WeightImportError::Submit(crate::SubmitError::Capacity(cap)) => {
            let contract = match cap.resource {
                crate::ResourceKind::HostStaging => seismic::Contract::Upload,
                _ => seismic::Contract::DeviceOnly,
            };
            Some((contract, cap.required.max(cap.lacks())))
        }
        _ => None,
    }
}

/// Owned handles for executing [`execute_rehome`] either synchronously at
/// startup or asynchronously on [`ExpertBank::resize_thread`].
pub(super) struct RehomeWork {
    watcher: Arc<super::watcher::Shared>,
    stores: Arc<Stores>,
    host_stores: Option<Arc<Stores>>,
    device: Device,
    home_importer: Option<Arc<HomeImporter>>,
    homes: Option<Vec<RecordTensors<Tensor>>>,
    mirror: Option<Arc<super::mirror::DeviceTableMirror>>,
    slots: Arc<std::sync::atomic::AtomicU64>,
    max_slots: u64,
    tiered: bool,
}

/// Single-owner implementation of idle-boundary rehoming and missing-expert
/// home filling, shared between synchronous startup settlement and preemptible
/// background serving rehome on `ExpertBank::resize_thread`.
pub(super) fn execute_rehome(
    work: &RehomeWork,
    ledgers: &crate::memory::ledger::DeviceLedgers,
    allow_disk: bool,
    stop: &std::sync::atomic::AtomicBool,
) -> Result<RehomeOutcome, String> {
    if stop.load(Ordering::Acquire) {
        return Ok(RehomeOutcome::default());
    }
    let mut headroom_block: Option<RehomeHeadroomBlock> = None;
    let mut deferred_for_disk = false;
    let bank_ledger = ledgers.of(BankTier::Bank);
    let upload_ledger = ledgers.of_contract(&work.device, seismic::Contract::Upload);
    let changed = work.watcher.run_rehome_transaction(|plans, committed| {
        ledgers.with_transient_charges(&work.device, crate::memory::ledger::CommittedKind::Upload, |charges| {
            let mut transfer: Option<seismic::Transfer> = None;
            'plans: for plan in plans {
                if stop.load(Ordering::Acquire) {
                    break 'plans;
                }
                if !allow_disk && !plan.from_disk.is_empty() {
                    deferred_for_disk = true;
                    continue;
                }
                let group = plan.group;
                committed.push(super::watcher::CommittedGroupRehome {
                    group,
                    moved: Vec::new(),
                    loaded: Vec::new(),
                });
                let group_commit = committed.last_mut().expect("just pushed");
                const REHOME_BATCH_BYTES: u64 = 16 * 1024 * 1024;
                if !plan.moved.is_empty() {
                    let slot_moves: Vec<(usize, usize)> =
                        plan.moved.iter().map(|&(_, old, new)| (old, new)).collect();
                    let completed_moves = match work
                        .stores
                        .permute_slots_until(group, &slot_moves, plan.free_slot, charges, stop)
                    {
                        Ok(moves) => moves,
                        Err(error) => {
                            if let Some(required_bytes) = tensor_capacity_refusal(&error) {
                                let contract = seismic::Contract::DeviceOnly;
                                let blocked_readings =
                                    ledgers.of_contract(&work.device, contract).readings();
                                tracing::warn!(
                                    group,
                                    ?contract,
                                    required_bytes,
                                    blocked_readings,
                                    "idle rehome slot permutation paused on transient capacity refusal: {error}"
                                );
                                headroom_block = Some(RehomeHeadroomBlock {
                                    required_bytes,
                                    contract: Some(contract),
                                    uma_slab_fault: false,
                                    blocked_readings,
                                });
                                break 'plans;
                            }
                            return Err(format!(
                                "rehome permute_slots failed for group {group}: {error}"
                            ));
                        }
                    };
                    let planned_by_source: std::collections::HashMap<usize, (super::staging::Staged, usize)> = plan
                        .moved
                        .iter()
                        .map(|&(staged, old, new)| (old, (staged, new)))
                        .collect();
                    let mut all_reached_home = completed_moves.len() == plan.moved.len();
                    group_commit.moved.reserve(completed_moves.len());
                    for &(old, new) in &completed_moves {
                        let &(staged, planned_new) = planned_by_source
                            .get(&old)
                            .expect("permute_slots_until only reports planned source slots");
                        if new != planned_new {
                            all_reached_home = false;
                        }
                        group_commit.moved.push((staged, old, new));
                    }
                    if !all_reached_home || stop.load(Ordering::Acquire) {
                        break 'plans;
                    }
                }
                if !plan.from_host.is_empty() {
                    if let Some(host_stores) = &work.host_stores {
                        if transfer.is_none() {
                            transfer = Some(match seismic::Transfer::new(&work.device) {
                                Ok(transfer) => transfer,
                                Err(error) => {
                                    if let Some(required_bytes) = transfer_capacity_refusal(&error) {
                                        let contract = seismic::Contract::DeviceOnly;
                                        let blocked_readings =
                                            ledgers.of_contract(&work.device, contract).readings();
                                        tracing::warn!(
                                            group,
                                            ?contract,
                                            required_bytes,
                                            blocked_readings,
                                            "idle rehome host->bank transfer open paused on transient capacity refusal: {error}"
                                        );
                                        headroom_block = Some(RehomeHeadroomBlock {
                                            required_bytes,
                                            contract: Some(contract),
                                            uma_slab_fault: false,
                                            blocked_readings,
                                        });
                                        break 'plans;
                                    }
                                    return Err(format!(
                                        "rehome host->bank transfer open failed: {error}"
                                    ));
                                }
                            });
                        }
                        let transfer = transfer.as_ref().expect("transfer initialized");
                        let region_count = work.stores.region_count(group);
                        let expert_bytes: u64 = work.stores.region_bytes(group).iter().copied().sum::<u64>().max(1);
                        let batch_experts = (REHOME_BATCH_BYTES / expert_bytes).max(1) as usize;
                        for chunk in plan.from_host.chunks(batch_experts) {
                            if stop.load(Ordering::Acquire) {
                                break 'plans;
                            }
                            let mut pairs: Vec<(Tensor, Tensor)> = Vec::with_capacity(chunk.len() * region_count);
                            for &(_, host_rec, home_slot) in chunk {
                                for region in 0..region_count {
                                    let src = host_stores
                                        .view(group, region, host_rec as usize)
                                        .ok_or_else(|| format!("host record {host_rec} of group {group} region {region} not held"))?;
                                    let dst = work
                                        .stores
                                        .view(group, region, home_slot)
                                        .ok_or_else(|| format!("home record {home_slot} of group {group} region {region} not held"))?;
                                    pairs.push((src, dst));
                                }
                            }
                            let items: Vec<seismic::TransferItem<'_>> = pairs
                                .iter()
                                .map(|(src, dst)| {
                                    seismic::TransferItem::Run(seismic::TransferRun {
                                        source: src,
                                        source_offset: 0,
                                        destination: dst,
                                        destination_offset: 0,
                                        bytes: src.byte_len(),
                                    })
                                })
                                .collect();
                            let ticket = match transfer.copy(&items) {
                                Ok(ticket) => ticket,
                                Err(error) => {
                                    if let Some(required_bytes) = transfer_capacity_refusal(&error) {
                                        let contract = seismic::Contract::DeviceOnly;
                                        let blocked_readings =
                                            ledgers.of_contract(&work.device, contract).readings();
                                        tracing::warn!(
                                            group,
                                            ?contract,
                                            required_bytes,
                                            blocked_readings,
                                            "idle rehome host->bank copy paused on transient capacity refusal: {error}"
                                        );
                                        headroom_block = Some(RehomeHeadroomBlock {
                                            required_bytes,
                                            contract: Some(contract),
                                            uma_slab_fault: false,
                                            blocked_readings,
                                        });
                                        break 'plans;
                                    }
                                    return Err(format!(
                                        "rehome host->bank copy failed for group {group}: {error}"
                                    ));
                                }
                            };
                            let done = transfer
                                .wait(ticket, std::time::Duration::from_secs(60))
                                .map_err(|error| format!("rehome host->bank wait failed for group {group}: {error}"))?;
                            if !done {
                                return Err(format!("rehome host->bank copy timed out for group {group}"));
                            }
                            group_commit
                                .loaded
                                .extend(chunk.iter().map(|&(staged, _, home_slot)| (staged, home_slot)));
                        }
                    }
                }
                if !plan.from_disk.is_empty() {
                    let importer = work
                        .home_importer
                        .as_ref()
                        .ok_or_else(|| format!("rehome disk import requested for group {group} without HomeImporter"))?;
                    let homes = work
                        .homes
                        .as_ref()
                        .ok_or_else(|| format!("rehome disk import requested for group {group} without homes"))?;
                    for (stack, experts) in &plan.from_disk {
                        if experts.is_empty() {
                            continue;
                        }
                        let stack_import = importer
                            .stacks
                            .get(*stack)
                            .ok_or_else(|| format!("rehome disk import stack {stack} out of range"))?;
                        let region_expert_bytes: Vec<u64> = stack_import
                            .regions
                            .iter()
                            .map(|r| {
                                let total_experts = r.weight.shape.first().copied().unwrap_or(1).max(1);
                                let total = r.stored.source_bytes().saturating_add(
                                    r.stored
                                        .parts()
                                        .iter()
                                        .map(|p| p.nbytes.saturating_add(p.grid.as_ref().map_or(0, |g| g.nbytes)))
                                        .sum::<u64>(),
                                );
                                (total / total_experts).max(1)
                            })
                            .collect();
                        let expert_bytes: u64 = region_expert_bytes.iter().copied().sum::<u64>().max(1);
                        let max_region_expert_bytes: u64 =
                            region_expert_bytes.iter().copied().max().unwrap_or(1);
                        let batch_experts = (REHOME_BATCH_BYTES / expert_bytes).max(1) as usize;
                        let first = stack_import.home;
                        let first_usize = usize::try_from(first)
                            .map_err(|_| "an expert record exceeds the host".to_owned())?;
                        let home_tensors = &homes[stack_import.rep_layer];
                        for batch in experts.chunks(batch_experts) {
                            if stop.load(Ordering::Acquire) {
                                break 'plans;
                            }
                            let batch_bytes = (batch.len() as u64).saturating_mul(expert_bytes);
                            let upload_bytes = (batch.len() as u64)
                                .saturating_mul(max_region_expert_bytes)
                                .min(REHOME_BATCH_BYTES.max(max_region_expert_bytes));
                            let upload_room = upload_ledger.estimate().unclaimed_transient_room();
                            if upload_room < upload_bytes {
                                let blocked_readings = upload_ledger.readings();
                                tracing::info!(
                                    group,
                                    stack,
                                    upload_bytes,
                                    upload_room,
                                    blocked_readings,
                                    "idle rehome SSD fill paused: unclaimed upload room below batch upload requirement"
                                );
                                headroom_block = Some(RehomeHeadroomBlock {
                                    required_bytes: upload_bytes,
                                    contract: Some(seismic::Contract::Upload),
                                    uma_slab_fault: false,
                                    blocked_readings,
                                });
                                break 'plans;
                            }
                            if !work.tiered {
                                let sample = work.device.host_sample();
                                if !bank_ledger.estimate().allows_uma_slab_fault(&sample, batch_bytes) {
                                    tracing::info!(
                                        group,
                                        stack,
                                        batch_bytes,
                                        pressure = ?sample.pressure,
                                        free_beyond_target = sample.supply.free_beyond_target,
                                        clean_cache = sample.supply.clean_cache,
                                        "idle rehome SSD fill paused: live UMA headroom below supply reserve"
                                    );
                                    headroom_block = Some(RehomeHeadroomBlock {
                                        required_bytes: batch_bytes,
                                        contract: None,
                                        uma_slab_fault: true,
                                        blocked_readings: bank_ledger.readings(),
                                    });
                                    break 'plans;
                                }
                            }
                            let mut ranges: Vec<(u64, u64)> = Vec::new();
                            for &e in batch {
                                match ranges.last_mut() {
                                    Some((_, end)) if *end == e => *end = e + 1,
                                    _ => ranges.push((e, e + 1)),
                                }
                            }
                            for region_import in &stack_import.regions {
                                if stop.load(Ordering::Acquire) {
                                    break 'plans;
                                }
                                let (_, home_tensor) = home_tensors
                                    .iter()
                                    .nth(region_import.region)
                                    .ok_or_else(|| format!("home tensor missing for stack {stack} region {}", region_import.region))?;
                                let region = region_import.region;
                                if let Err(error) = crate::programs::native_import::import_expert_ranges_bounded(
                                    &region_import.entry,
                                    charges,
                                    &region_import.weight,
                                    &region_import.stored,
                                    home_tensor,
                                    &ranges,
                                    &|expert| {
                                        let slot = usize::try_from(first + expert)
                                            .map_err(|_| "an expert record exceeds the host".to_owned())?;
                                        work.stores
                                            .view(stack_import.group, region, slot)
                                            .ok_or_else(|| format!("home record {slot} of group {} is not held", stack_import.group))
                                    },
                                ) {
                                    if let Some((contract, required_bytes)) =
                                        weight_import_capacity_refusal(&error)
                                    {
                                        let blocked_readings =
                                            ledgers.of_contract(&work.device, contract).readings();
                                        tracing::warn!(
                                            group,
                                            stack,
                                            region,
                                            ?contract,
                                            required_bytes,
                                            blocked_readings,
                                            "idle rehome SSD fill paused on transient capacity refusal: {error}"
                                        );
                                        headroom_block = Some(RehomeHeadroomBlock {
                                            required_bytes,
                                            contract: Some(contract),
                                            uma_slab_fault: false,
                                            blocked_readings,
                                        });
                                        break 'plans;
                                    }
                                    return Err(error.to_string());
                                }
                            }
                            group_commit
                                .loaded
                                .extend(batch.iter().map(|&e| ((*stack, e as usize), first_usize + e as usize)));
                        }
                    }
                }
            }
            Ok(())
        })
    })?;
    if changed {
        if let Some(mirror) = &work.mirror {
            mirror.sync()?;
        }
        tracing::info!(
            slots = work.slots.load(Ordering::Acquire),
            max_slots = work.max_slots,
            all_whole = work.watcher.all_whole_published(),
            preempted = stop.load(Ordering::Acquire),
            headroom_blocked = headroom_block.is_some(),
            "rehomed elastic expert bank into home records"
        );
    }
    Ok(RehomeOutcome { changed, headroom_block, deferred_for_disk })
}

impl ExpertBank {
    pub(super) fn rehome_work(&self) -> RehomeWork {
        RehomeWork {
            watcher: self.watcher.shared().clone(),
            stores: self.stores.clone(),
            host_stores: self.host_stores.clone(),
            device: self.device.clone(),
            home_importer: self.home_importer.clone(),
            homes: self.homes.clone(),
            mirror: self.mirror.clone(),
            slots: self.commitment().slots.clone(),
            max_slots: self.plan.max_slots(),
            tiered: self.plan.tiered(),
        }
    }

    /// Synchronous startup/test rehome and missing-expert home fill to
    /// completion (never preempted). Serving callers MUST use
    /// [`Self::begin_rehome`] so the scheduler owner thread never blocks on
    /// multi-GB SSD imports.
    pub(crate) fn rehome_and_fill_homes(
        &self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        allow_disk_fill: bool,
    ) -> Result<bool, String> {
        if !self.needs_rehome() || !self.watcher.shared().in_gap() {
            return Ok(false);
        }
        self.stop_rehome_and_wait()?;
        let allow_disk = allow_disk_fill && !(self.plan.tiered() && self.host_growing());
        let work = self.rehome_work();
        let never_stop = std::sync::atomic::AtomicBool::new(false);
        let outcome = execute_rehome(&work, ledgers, allow_disk, &never_stop)?;
        self.commitment().rehome_headroom_block = outcome.headroom_block;
        Ok(outcome.changed)
    }

    /// A tier copy takes `blocks` from now on (`assessment::TierCopyCosts`,
    /// which the job measured).
    pub fn tier_copy_blocks(&self, blocks: u32) -> Result<(), seismic::TensorError> {
        write_blocks(&self.layout.load.tier_grid, blocks)
    }

    /// Unified copy-engine-first [`super::transport::ExpertTransport`].
    pub(crate) fn transport(&self) -> &Arc<super::transport::ExpertTransport> {
        &self.transport
    }

    /// Configure static Expert-Parallelism ownership `[start, end)` on every
    /// target streamed layer (`!layer.draft`) so `streaming_resolve` serves only
    /// `[start, end)` on this rank, or clear masking (`None`) for unsharded `P = 1`.
    pub(crate) fn configure_owned_experts(&self, owned: Option<(u64, u64)>) -> Result<(), String> {
        self.watcher.configure_owned_experts(owned)
    }

    /// Latest measured per-layer [`magnitude_cost_model::ExpertLines`] for this
    /// bank, if pricing has completed.
    pub(crate) fn priced_lines(
        &self,
    ) -> Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>> {
        self.watcher.shared().priced()
    }

    /// Prepare one unified zero-switch 3-tier streamed decode flight for
    /// streamed layer `layer` over `rows` rows.
    pub(crate) fn prepare_unified_decode_flight(
        &self,
        layer: usize,
        sequence: u64,
        rows: u64,
        mask_hits_back: bool,
        direct_tier: bool,
    ) -> Result<UnifiedDecodeFlight, String> {
        let group = self.plan.layers()[layer].group;
        let layer_resolved = self.watcher.shared().layer_resolved(layer);
        let reactor = self
            .decode_reactor
            .as_ref()
            .ok_or_else(|| "prepare_unified_decode_flight called without async DecodeReactor".to_string())?;
        reactor.prepare_flight(group, layer, sequence, rows, mask_hits_back, direct_tier, layer_resolved)
    }

    /// Commit a reserved unified decode flight after its GPU submission
    /// succeeded, publishing `submitted_gen` to `DecodeReactor`.
    pub(crate) fn commit_unified_decode_flight(&self, gen: u64) {
        if let Some(reactor) = &self.decode_reactor {
            reactor.commit_flight(gen);
        }
    }

    /// Cancel a reserved unified decode flight that was never submitted to the
    /// GPU (bind/attach/flush failure) so refusal drain never hangs.
    pub(crate) fn cancel_unified_decode_flight(&self, gen: u64) {
        if let Some(reactor) = &self.decode_reactor {
            reactor.cancel_flight(gen);
        }
    }

    /// Fail and unblock a batch of pending unified decode flights after a
    /// partial `NativeGraphSequence::submit` issue failure so any issued GPU
    /// `WAIT_VALUE_32` prefix cannot hang while unissued trailing flights never
    /// wedge `drain_decode_reactor`.
    pub(crate) fn fail_unified_decode_flights(&self, max_gen: u64, err: &str) {
        if let Some(reactor) = &self.decode_reactor {
            reactor.fail_flights(max_gen, err);
        }
    }

    /// Drain all unified decode flights through `target_gen` in the async
    /// [`DecodeReactor`], retiring `pending_landings` with `gen <= target_gen`,
    /// and return any reactor error.
    pub(crate) fn drain_decode_reactor_through(&self, target_gen: u64) -> Result<(), String> {
        match &self.decode_reactor {
            Some(reactor) => reactor.drain_through(target_gen),
            None => Ok(()),
        }
    }

    /// Highest unified decode flight generation reserved/issued on this bank's
    /// [`DecodeReactor`] (`0` when no reactor is active or no flight was issued).
    pub(crate) fn decode_last_issued_gen(&self) -> u64 {
        match &self.decode_reactor {
            Some(reactor) => reactor.last_issued_gen(),
            None => 0,
        }
    }

    /// Highest unified decode flight generation settled on this bank's
    /// [`DecodeReactor`] (`0` when no reactor is active or no flight has settled).
    pub(crate) fn decode_settled_gen(&self) -> u64 {
        match &self.decode_reactor {
            Some(reactor) => reactor.settled_gen(),
            None => 0,
        }
    }

    /// Drain all unified decode flights in the async [`DecodeReactor`], retire
    /// all pending landings, and return any reactor error.
    pub(crate) fn drain_decode_reactor(&self) -> Result<(), String> {
        match &self.decode_reactor {
            Some(reactor) => reactor.drain(),
            None => Ok(()),
        }
    }

    /// Wake the CPU site noticer when `DecodeReactor` takes the zero-DMA fast
    /// path on a layer with inline CPU-sited experts (`READY_FLAG_CPU_SITED`).
    pub(crate) fn wake_site_noticer(&self) {
        self.watcher.shared().wake_site_noticer();
    }

    /// Record that unified `DecodeFront` for `(layer, sequence)` has completed
    /// on the GPU on a boundary-parked backend (`parks.kept()`), exposing its
    /// `BankPart::Front` ring. Notifies `events` only when `layer`'s front ring
    /// actually published `sequence` (front/hybrid passes), avoiding condvar
    /// wakeups on plain/verify-only steps (`front == 0`).
    pub(crate) fn mark_decode_front_visible_if_kept(&self, layer: usize, sequence: u64) {
        let shared = self.watcher.shared();
        if !shared.parks.kept() {
            return;
        }
        shared.parks.mark_decode_front_visible_quiet(layer, sequence);
        if let Some(layer_layout) = self.layout.layers.get(layer) {
            let seq_word = layer_layout
                .front
                .load_acquire(magnitude_kernels::constants::RING_SEQUENCE * 4)
                .unwrap_or(0) as i32;
            if seq_word == super::watcher::low_word(sequence) {
                shared.events().notify();
            }
        }
    }

    /// Service residual `HOST_WORK` (`FILE_PENDING`, `CPU_SITED`, or `CE_DMA`
    /// overflow) for one unified streamed decode flight after `routed_stage_host`
    /// published `ready_ring[slot]`, preserving any SM-staged `back_sources`
    /// entries (`>= stage_base`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn land_decode_misses_unified(
        &self,
        layer: usize,
        sequence: u64,
        rows: u64,
        prev_landings: reactor::CompletedLandings<'_>,
        mask_hits_back: bool,
        direct_tier: bool,
        slot_idx: usize,
        signal_host_gate: impl FnMut(bool, &[seismic::TransferSync]) -> Result<(), String>,
        wait_host_done: impl FnMut() -> Result<(), String>,
        signal_file_gate: impl FnOnce(bool, &[seismic::TransferSync]) -> Result<(), String>,
    ) -> Result<super::transport::DecodeLanding, String> {
        land_decode_misses_unified_with(
            self.plan.layers()[layer].group,
            layer,
            sequence,
            rows,
            &self.watcher,
            &self.transport,
            prev_landings,
            mask_hits_back,
            direct_tier,
            slot_idx,
            signal_host_gate,
            wait_host_done,
            signal_file_gate,
        )
    }

    /// Complete a decode DMA landing once `DecodeBack` has finished on the GPU:
    /// releases transport leases + drains deferred syncs outside `Residency`,
    /// then performs zero-recopy O(1) promotion (`DemandLanding -> Held`) or
    /// releases unpromoted slots back to `Free`. Publishes layer-held telemetry
    /// once (used at step completion / teardown).
    pub(crate) fn complete_decode_landing(&self, landing: super::transport::DecodeLanding) {
        let (layer, sequence, demand_slots) = landing.release_transport(&self.transport);
        self.watcher.finish_demand_landings(layer, sequence, &demand_slots, true);
    }

    /// Same as [`Self::complete_decode_landing`], deferring `publish_held`
    /// telemetry publication (used mid-step).
    pub(crate) fn complete_decode_landing_deferred(&self, landing: super::transport::DecodeLanding) {
        let (layer, sequence, demand_slots) = landing.release_transport(&self.transport);
        self.watcher.finish_demand_landings(layer, sequence, &demand_slots, false);
    }

    /// Whether prefill fills copy host-tier experts into VRAM scratch via
    /// producer-enqueued hardware DMA instead of SM zero-copy `routed_copy`.
    pub fn tier_copy_dma(&self) -> bool {
        self.plan.tier_copy_dma()
    }

    /// Register an in-flight prefill `Pass` GPU reader on `key.generation`
    /// without closing reader admission (for non-final pass sets sharing a
    /// `windows == 1` generation).
    pub(crate) fn register_pass_reader(
        &self,
        key: super::transport::PassKey,
        completion: seismic::NativeGraphCompletion,
    ) {
        self.transport.register_pass_reader(key, completion);
    }

    /// Retire per-request token history and pass counters in this bank's
    /// watcher when a logical request/sequence is closed.
    pub(crate) fn closed(&self, request: crate::operation::RequestId) {
        self.watcher.shared().closed(request);
    }

    /// Commit an ephemeral transactional working request's per-request watcher
    /// history into the caller's logical request ID.
    pub(crate) fn commit_request(
        &self,
        from: crate::operation::RequestId,
        into: crate::operation::RequestId,
    ) {
        self.watcher.shared().merge_request(from, into);
    }

    /// Track an in-flight prefill `Pass` completion emitted immediately after
    /// `run_pass(L)` so `Requests::serve` releases its `ScratchRing` slots
    /// before `Combine(L)` and `Front(L+1)` finish.
    pub(crate) fn track_pass_completion(
        &self,
        key: super::transport::PassKey,
        completion: seismic::NativeGraphCompletion,
    ) {
        self.transport.track_pass_completion(key, completion);
    }

    /// Coalesce and enqueue hardware DMA copies on `NativeQueue::Fill` for
    /// all host-tier prefill plans published for `layer` across a merge set.
    /// Returns `Ok(None)` with zero device calls when no host-tier copies are
    /// needed.
    pub(crate) fn submit_prefill_dma(
        &self,
        layer: usize,
        plans: &[super::transport::PrefillPlan],
    ) -> Result<Option<seismic::NativeGraphCompletion>, String> {
        self.transport.submit_prefill_dma(
            &self.device,
            &self.plan,
            &self.scratch[layer],
            self.host_stores.as_ref(),
            &self.stores,
            layer,
            plans,
        )
    }

    /// Record wall time spent waiting on `DecodeFront` + submitting M7 decode DMA.
    pub(crate) fn record_dma_host_wait(&self, elapsed: std::time::Duration) {
        self.watcher.shared().record_dma_host_wait(elapsed);
    }

    pub(crate) fn add_decode_timeline(&self, idx: usize, delta: u64) {
        self.watcher.shared().add_decode_timeline(idx, delta);
    }

    pub(crate) fn decode_timeline_epoch(&self) -> u64 {
        self.watcher.shared().decode_timeline_epoch()
    }

    /// Each bank group's device convert takes its `lines` from now on
    /// (`assessment::ConvertCosts`, which the job measured): where the bank
    /// places, what a request's landing adds past its last read.
    pub fn device_convert(&self, lines: &[magnitude_cost_model::RecordLine]) {
        self.watcher.shared().device_convert(lines);
    }

    /// Install measured tier-copy launch blocks and copy costs (`TierCopyCosts`)
    /// into this bank, updating both GPU copy-grid block counts and
    /// `ExpertTransport`'s tier-service prices. Single owner shared by
    /// `ServedBank` (`P = 1`) and `ShardedMeshExecutor` (`P >= 2`).
    pub(crate) fn apply_tier_copy(&self, costs: &crate::assessment::TierCopyCosts) -> Result<(), seismic::TensorError> {
        // The grid first: a copy is priced only by the blocks the device
        // launches it with.
        self.tier_copy_blocks(costs.blocks)?;
        let shared = self.watcher.shared();
        if let Some(priced) = shared.priced() {
            let launch = shared.launch_prices();
            self.transport.update_tier_service_prices(
                costs,
                &priced,
                launch.as_ref(),
                self.slots(),
                self.plan.selected(),
            );
        }
        shared.price_copy(costs);
        Ok(())
    }

    /// Install measured per-layer expert lines, pass timings, and launch prices
    /// into this bank. Single owner shared by `ServedBank` (`P = 1`) and
    /// `ShardedMeshExecutor` (`P >= 2`).
    pub(crate) fn apply_price(
        &self,
        lines: Option<std::sync::Arc<[magnitude_cost_model::ExpertLines]>>,
        pass: Option<magnitude_cost_model::ExpertPass>,
        prices: Option<magnitude_cost_model::LaunchPrices>,
    ) {
        let shared = self.watcher.shared();
        if let (Some(copy), Some(priced)) = (shared.copy(), lines.as_deref()) {
            let launch = prices.clone().or_else(|| shared.launch_prices());
            self.transport.update_tier_service_prices(
                &copy,
                priced,
                launch.as_ref(),
                self.slots(),
                self.plan.selected(),
            );
        }
        shared.price(lines, pass, prices);
    }

    /// Apply a complete [`crate::LoadMeasures`] snapshot (`tier_copy`, `price`,
    /// `device_convert`) to this bank.
    pub fn apply_measures(&self, measures: &crate::LoadMeasures) -> Result<(), String> {
        let Some(experts) = measures.experts.as_ref() else {
            return Ok(());
        };
        tracing::info!(
            read = experts.read.why().as_deref().unwrap_or("measured"),
            lines = experts.lines.why().as_deref().unwrap_or("measured"),
            pass = experts.pass.why().as_deref().unwrap_or("measured"),
            tier_copy = experts.tier_copy.why().as_deref().unwrap_or("measured"),
            convert = experts.convert.why().as_deref().unwrap_or("measured"),
            "the experts are priced"
        );
        if let Some(Some(costs)) = experts.tier_copy.measured() {
            self.apply_tier_copy(costs)
                .map_err(|error| format!("a list grid's blocks: {error}"))?;
        }
        let prices = measures.costs.as_ref().ok().map(|costs| costs.prices.clone());
        self.apply_price(
            experts.lines.measured().cloned(),
            experts.pass.measured().cloned(),
            prices,
        );
        if let Some(Some(lines)) = experts.convert.measured() {
            self.device_convert(lines);
        }
        Ok(())
    }

    /// Notify this bank's watcher that a drafter pass is running for
    /// approximately `estimated_seconds`, opening idle carryover prefetching.
    pub(crate) fn draft_window(&self, estimated_seconds: f64) {
        self.watcher.shared().draft_window(estimated_seconds);
    }

    /// Notify this bank's watcher of drafted/anchor tokens for `request` so
    /// token-conditioned cross-burst foresight prefetches ahead of verify.
    pub(crate) fn draft_tokens(
        &self,
        request: crate::operation::RequestId,
        tokens: &[crate::operation::TokenId],
    ) {
        self.watcher.shared().draft_tokens(request, tokens.to_vec());
    }

    /// Each streamed layer's host lines as the load measured them: what the
    /// load's misses are priced along, with the GPU's.
    pub fn lines(&self) -> std::sync::Arc<[crate::assessment::BankLines]> {
        self.lines.clone()
    }

    /// A physical tier or cover transition makes a launch unsuitable for
    /// pricing steady speculative work.
    pub(crate) fn launch_epoch(&self) -> (u64, crate::ExpertCover) {
        let shared = self.watcher.shared();
        (shared.regime_epoch(), shared.cover())
    }

    /// The slots each layer commits now.
    pub fn slots(&self) -> u64 {
        self.commitment().slots.load(Ordering::Acquire)
    }

    /// The host slots the bank's host tier commits now, and the most it
    /// holds; none without a tier.
    pub fn host_tier(&self) -> Option<(u64, u64)> {
        self.host.as_ref().map(|host| {
            let tier = host.lock().expect("host tier");
            (tier.commitment.slots.load(Ordering::Acquire), tier.ceiling)
        })
    }

    /// The host slots the bank holds now: its host tier's, and none of a
    /// bank without a tier.
    pub fn host_slots(&self) -> u64 {
        self.host_tier().map_or(0, |(slots, _)| slots)
    }

    /// Record `resize` as the last of `slots`, its experts' or its host
    /// tier's ([`ElasticBank::record_resize`]).
    ///
    /// Expert-slot resizes arrive in raw 1D `ResidencyOrder` coordinates and
    /// are projected once into `0..=self.plan.widest()` via
    /// [`ExpertBankPlan::project_target_resize`] so `ExpertResidency::last_resize`
    /// shares the exact coordinate space of `slots`/`floor`/`ceiling` (#1006).
    /// Resizes that only move non-target (e.g. MTP/draft) slots preserve the
    /// previous target-slot resize.
    pub fn record_resize(&self, slots: BankSlots, resize: BankResize) {
        match slots {
            BankSlots::Experts => {
                if let Some(projected) = self.plan.project_target_resize(resize) {
                    *self.last_resize.lock().expect("the experts' last resize") = Some(projected);
                }
            }
            BankSlots::Host => {
                let tier = self.host.as_ref().expect("a host tier's resize is of a bank with one");
                tier.lock().expect("host tier").last_resize = Some(resize);
            }
        }
    }

    /// [`ElasticBank::residency`]: the slots committed now, and the records'
    /// charge in each store: the granules their pool's store charges the
    /// bank's records (`Stores::charged`), and the lent records' allocations
    /// as Seismic measures them.
    fn residency(&self) -> Result<ExpertResidency, DomainError> {
        let slots = self.slots();
        let topology = self.device.topology();
        let identity = |store| {
            topology
                .store_identity(store)
                .ok_or_else(|| DomainError::invariant("a charged store belongs to the topology"))
        };
        let mut stores = std::collections::BTreeMap::<(bool, seismic::StoreIdentity), u64>::new();
        let mut charge = |identity: seismic::StoreIdentity, bytes: u64| {
            *stores.entry((identity == seismic::StoreIdentity::HostRam, identity)).or_default() += bytes;
        };
        let pooled = |tier: BankTier| {
            let contract = match tier {
                BankTier::Bank => self.plan.bank_contract(),
                BankTier::Host => self.plan.lent_contract(tier),
            };
            topology
                .first_store(self.device.info(), contract)
                .ok_or_else(|| DomainError::invariant(format!("the {tier:?} pool's contract places in no store")))
                .and_then(identity)
        };
        let overflow = self.watcher.shared().overflow();
        let overflow_bytes = overflow.bytes_held();
        charge(pooled(BankTier::Bank)?, self.charged());
        if self.host.is_some() {
            charge(pooled(BankTier::Host)?, self.host_charged().saturating_add(overflow_bytes));
        }
        for tensor in self.layout.lent.iter().flat_map(|lent| lent.iter().map(|(_, tensor)| tensor)) {
            let charges = tensor
                .observe_storage()
                .store_charges()
                .ok_or_else(|| DomainError::invariant("a held allocation is charged"))?;
            for (store, bytes) in charges {
                charge(identity(store)?, bytes);
            }
        }
        // Each physical stack's experts the bank holds and those its host tier
        // or pageable `HostOverflow` holds alone (strictly disjoint:
        // `VRAM ⊥ HostTier ⊥ HostOverflow`): the rest only the file holds.
        // Count each physical stack once.
        let (held, alone) = self.watcher.shared().holdings();
        let mut disk_bytes = 0u64;
        for (stack, &rep) in self.plan.layers().stack_representatives().iter().enumerate() {
            let layer = &self.plan.layers()[rep];
            let resident = (held[rep] as u64)
                .saturating_add(alone[rep] as u64)
                .saturating_add(overflow.held_in_layer(stack) as u64);
            disk_bytes += layer.experts.saturating_sub(resident) * self.stored_bytes_of(layer.group)?;
        }
        Ok(ExpertResidency {
            experts: self.plan.widest(),
            slots: self.plan.target_vram_slots(slots),
            floor: self.plan.target_vram_slots(self.counts.floor()),
            ceiling: self.plan.target_vram_slots(self.plan.ceiling),
            stores: stores.into_iter().map(|((_, store), bytes)| (store, bytes)).collect(),
            disk_bytes,
            // A tier at its slots, up to its ceiling.
            host: self
                .host
                .as_ref()
                .map(|tier| {
                    let tier = tier.lock().expect("host tier");
                    let slots = tier.commitment.slots.load(Ordering::Acquire);
                    HostResidency {
                        slots,
                        ceiling: tier.ceiling,
                        bytes: tier.stores.charged().saturating_add(overflow_bytes),
                        backing: tier.commitment.backing_running(),
                        last_resize: tier.last_resize,
                    }
                }),
            cover: self.watcher.shared().cover(),
            // The tables are the served bank's (`ServedBank::residency`).
            tables: Vec::new(),
            last_resize: *self.last_resize.lock().expect("the experts' last resize"),
        })
    }

    /// The bytes the model file stores one expert of group `group` in,
    /// summed over its record's routed tensors.
    fn stored_bytes_of(&self, group: usize) -> Result<u64, DomainError> {
        self.plan.groups()[group]
            .record
            .iter()
            .try_fold(0u64, |sum, (_, tensor)| Ok::<_, String>(sum + tensor.stored_bytes()?))
            .map_err(DomainError::invariant)
    }

    /// Begin the steps of a chain of `launches`, each routed as `route`
    /// says, a group the device runs layer-major (a lone step a group of
    /// one), served as the bank's whole words say as they hold for the group
    /// (`Self::resident`, read where `Shared::begin` reads them): from now
    /// until each ends, the watcher serves it. Each launch comes with its
    /// step, and with them each streamed layer's scope and merge set, the
    /// steps the group ends with whose backs run in one pass, and how the
    /// chain is served; why the group cannot begin comes with the launches.
    pub fn begin<L>(
        &self,
        launches: Chain<L>,
        route: impl Fn(&L) -> StepRoute,
        work: impl Fn(&L) -> crate::operation::LaunchWork,
    ) -> Result<(Chain<(L, ExpertStep)>, Vec<(WeightScope, usize)>, ChainServing), (String, Chain<L>)> {
        // Any background idle rehome must stop and commit before a new flight
        // begins so GPU steps never race with `permute_slots` / `from_disk`.
        if let Err(err) = self.stop_rehome_and_wait() {
            return Err((err, launches));
        }
        let grouped = launches.iter().any(|launch| route(launch) == StepRoute::Grouped);
        #[cfg(test)]
        let decodes = launches.iter().filter(|launch| route(launch) == StepRoute::Decode).count() as u64;
        let has_homes = self.homes.is_some();
        let mut whole: Arc<[bool]> = Arc::from([]);
        let (steps, merges) = self.watcher.shared().begin(launches, &route, work, || {
            whole = self.resident()?;
            let serving = ChainServing { whole: Arc::clone(&whole), has_homes, grouped };
            Ok(super::watcher::GroupServing { scratch: serving.scratch(), all_whole: serving.all_whole() })
        })?;
        if let Some(mirror) = &self.mirror {
            if let Err(err) = mirror.sync() {
                let launches = steps.map(|(launch, step)| {
                    let _ = step.refuse();
                    launch
                });
                return Err((err, launches));
            }
        }
        let serving = ChainServing { whole, has_homes, grouped };
        #[cfg(test)]
        if serving.has_homes && serving.all_whole() {
            self.resident_decodes.fetch_add(decodes, Ordering::Relaxed);
        }
        let merges = self.plan.layers().iter().map(|layer| layer.scope).zip(merges).collect();
        Ok((steps, merges, serving))
    }

    /// The decode steps begun resident, which ran the resident forms.
    #[cfg(test)]
    pub(crate) fn resident_decodes(&self) -> u64 {
        self.resident_decodes.load(Ordering::Relaxed)
    }

    /// The steps a prompt group runs while decode waits, at most `capacity`
    /// (`Shared::group_size`).
    pub fn group_size(&self, capacity: usize) -> usize {
        self.watcher.shared().group_size(capacity)
    }

    /// Whether the group `begin` is beginning is resident, which its
    /// resident word then holds for its fronts (`BankPart::Resident`): every
    /// streamed layer's group is whole, each expert at its home record,
    /// which its resident forms read through their store's regions
    /// (`Self::homes`), and the bank holds resident forms
    /// (`ExpertBankPlan::resident`): one planned banked has none, and
    /// grown whole it is served streamed. Residency publishes the policy
    /// words only while no step runs (`Residency::publish_policy`), under the lock `begin` reads
    /// them in, and a shrink clears one before it evicts a record: what this
    /// reads holds until the group ends, so no record a resident group's
    /// runs read is evicted or released before they end.
    /// Per streamed layer, whether `POLICY_WHOLE` is set as `begin` begins
    /// this group: residency publishes policy words only while no step runs
    /// (`Residency::publish_policy`), under the lock `begin` reads them in,
    /// and a shrink clears one before evicting a record, so what this reads
    /// holds until the group ends.
    fn resident(&self) -> Result<Arc<[bool]>, String> {
        let word = |tensor: &Tensor| {
            tensor
                .load_acquire(4 * magnitude_kernels::constants::POLICY_WHOLE)
                .map_err(|error| format!("a policy's whole word: {error}"))
        };
        let mut whole = Vec::with_capacity(self.layout.layers.len());
        for words in &self.layout.layers {
            whole.push(word(&words.policy)? != 0);
        }
        let all_whole = whole.iter().all(|&w| w);
        self.layout
            .load
            .resident
            .store_release(0, u32::from(all_whole))
            .map_err(|error| format!("the resident word: {error}"))?;
        Ok(Arc::from(whole))
    }

    /// Step `sequence`'s runs serve the blocks from `block` on over a window
    /// of its rows starting at batch row `first`: the streamed layers there
    /// name their requests' rows within it.
    pub(crate) fn window(&self, sequence: u64, block: usize, first: u64) -> Result<(), String> {
        let from = self
            .plan
            .layers()
            .iter()
            .position(|layer| !layer.is_draft() && layer.sublayer().block as usize >= block);
        if let Some(layer) = from {
            let first = usize::try_from(first).map_err(|_| "a window's first row exceeds the host")?;
            self.watcher.shared().window(sequence, layer, first);
        }
        Ok(())
    }

    /// Record each streamed layer's first active chain place for prompt group
    /// `group` given per-place executed block counts (`windowed_tail`).
    pub(crate) fn set_group_first_places(&self, group: u64, executed_blocks: &[usize]) {
        let count = executed_blocks.len();
        let first_places: Vec<usize> = self
            .plan
            .layers()
            .iter()
            .map(|layer| {
                if layer.is_draft() {
                    0
                } else {
                    let block = layer.sublayer().block as usize;
                    executed_blocks.iter().position(|&exec| exec > block).unwrap_or(count)
                }
            })
            .collect();
        self.watcher.shared().set_group_first_places(group, first_places);
    }

    /// The streamed layer of `scope`: its index and its group.
    fn layer(&self, scope: WeightScope) -> Result<(usize, usize), String> {
        self.plan
            .layer(scope)
            .map(|(index, layer)| (index, layer.group))
            .ok_or_else(|| format!("{scope:?} is not a streamed routed layer"))
    }

    /// Whether `role` is a banked expert stack.
    pub fn holds(&self, role: WeightRole) -> bool {
        RoutedTensor::of(role.kind).is_some() && self.plan.layer(role.scope).is_some()
    }

    /// The group tensor a banked expert stack of `role` is bound as.
    pub fn records(&self, role: WeightRole) -> Result<&Tensor, String> {
        let kind = RoutedTensor::of(role.kind).ok_or_else(|| format!("{role:?} is no routed tensor of a record"))?;
        self.layout.groups[self.layer(role.scope)?.1]
            .records
            .get(kind)
            .ok_or_else(|| format!("{role:?} is no routed tensor of its layer's record"))
    }

    /// The home records of a banked expert stack of `role` (`Self::homes`),
    /// of a bank planned whole.
    pub fn home(&self, role: WeightRole) -> Result<&Tensor, String> {
        let kind = RoutedTensor::of(role.kind).ok_or_else(|| format!("{role:?} is no routed tensor of a record"))?;
        self.homes
            .as_ref()
            .ok_or_else(|| format!("{role:?}'s bank is never whole and has no home records"))?[self.layer(role.scope)?.0]
            .get(kind)
            .ok_or_else(|| format!("{role:?} is no routed tensor of its layer's record"))
    }

    /// The per-expert second-level scale of a banked expert stack of
    /// `role`.
    pub fn expert_scale(&self, role: WeightRole) -> Result<&Tensor, String> {
        let kind = RoutedTensor::of(role.kind).ok_or_else(|| format!("{role:?} is no routed tensor of a record"))?;
        let index = self.layer(role.scope)?.0;
        let rep = self.plan.stack_representative(self.plan.stack_of(index));
        self.layout.layers[rep]
            .expert_scales
            .get(kind)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("{role:?} has no second-level scale"))
    }

    /// The instance of the group reads (`BankPart::GroupReads`) of record
    /// `record` at chain place `place`, of the places the bank holds now.
    pub fn group_reads_at(&self, record: usize, place: usize) -> usize {
        record * self.placed_now(|placed| placed.places) as usize + place
    }

    /// What `read` reads of the placed parts' words every step binds now: a
    /// group's places' while one holds them, the floor's otherwise.
    fn placed_now<R>(&self, read: impl FnOnce(&PlacedAllocations<Tensor>) -> R) -> R {
        read(self.held.lock().expect("held places").as_ref().unwrap_or(&self.floor))
    }

    /// The tensor a run at instance `place` binds as placed `part`
    /// (`BankPart::placed`) of the streamed layer of `scope`: a chain
    /// place's, or a record's place's (`Self::group_reads_at`), words of the
    /// part's allocation of the places held now.
    pub fn placed(&self, scope: WeightScope, part: BankPart, place: usize) -> Result<Tensor, String> {
        let index = self.layer(scope)?.0;
        self.placed_now(|placed| {
            // A place's step words are their own allocation, its first
            // instance; the other parts' places lie end to end.
            let (tensor, instance) = match part {
                BankPart::Step => (
                    placed.step.get(place).ok_or_else(|| format!("chain place {place} of {} held", placed.step.len()))?,
                    0,
                ),
                BankPart::ScratchFlags => (&placed.flags, place),
                BankPart::GroupReads => (&placed.layers[index].group_reads, place),
                _ => return Err(format!("bank part {part:?} is bound whole")),
            };
            place_words(&self.plan, index, part, tensor, instance as u64)
        })
    }

    /// Step `sequence`'s fill of `window` of streamed layer `layer` is
    /// directly followed on the device's queue by a sibling fill (`followed`),
    /// which waits on nothing queued after it: that fill's arrival proves this
    /// one's converts done as soon as an arrival after its last round would,
    /// so its round after the last parks only where it is not
    /// (`routed_scratch_grids`). Stored before the fill is queued, while the
    /// step owns its slot (a slot's last step ended before this one began);
    /// the device reads it after the window's round 0 answer.
    pub(crate) fn fill_followed(&self, sequence: u64, layer: usize, window: u64, followed: bool) {
        let lane = magnitude_kernels::constants::ROUND_LANE(window * self.plan.window_rounds());
        self.scratch_tables[layer].store(sequence, lane, magnitude_kernels::constants::SCRATCH_FOLLOWED, i32::from(followed));
    }

    /// The tensor a run of `window` binds as windowed `part`
    /// (`BankPart::windowed`) of the streamed layer of `scope`.
    pub fn windowed(&self, scope: WeightScope, part: BankPart, window: u64) -> Result<Tensor, String> {
        let index = self.layer(scope)?.0;
        let w = usize::try_from(window).map_err(|_| "window index exceeds usize")?;
        match part {
            BankPart::Window => self
                .layout
                .load
                .window
                .get(w)
                .cloned()
                .ok_or_else(|| format!("window {window} out of range {}", self.layout.load.window.len())),
            BankPart::WindowTable => self.layout.layers[index]
                .windows
                .get(w)
                .cloned()
                .ok_or_else(|| format!("window {window} out of range {}", self.layout.layers[index].windows.len())),
            BankPart::RoundList { round } => {
                let window_rounds = self.plan.window_rounds();
                if u64::from(round) >= window_rounds {
                    return Err(format!("round {round} out of window_rounds {window_rounds}"));
                }
                let lane = window
                    .checked_mul(window_rounds)
                    .and_then(|base| base.checked_add(u64::from(round)))
                    .and_then(|lane| usize::try_from(lane).ok())
                    .ok_or_else(|| "round lane overflows usize".to_owned())?;
                self.layout.layers[index]
                    .rounds
                    .get(lane)
                    .cloned()
                    .ok_or_else(|| format!("round lane {lane} out of range {}", self.layout.layers[index].rounds.len()))
            }
            _ => Err(format!("bank part {part:?} is not bound per window")),
        }
    }

    /// The streamed entries' parks, which each run binds and registers with
    /// (`super::Parks`).
    pub(crate) fn parks(&self) -> &super::Parks {
        &self.watcher.shared().parks
    }

    /// Cloned `Arc` handle to [`Self::parks`] for deferred submission-scoped
    /// registration (`super::QueuedParks`).
    pub(crate) fn parks_arc(&self) -> Arc<super::Parks> {
        Arc::clone(&self.watcher.shared().parks)
    }

    /// Step `sequence`'s run of streamed layer `layer`'s block was sampled
    /// (`spans`, `marks` at its ends), whose device time its completion
    /// observes into the layer's block line.
    pub(crate) fn block_sampled(&self, sequence: u64, layer: usize, spans: seismic::NativeSpans, marks: (usize, usize)) {
        self.watcher.shared().block_sampled(sequence, layer, spans, marks);
    }

    /// The bank's index of the streamed routed layer of `scope`.
    pub(crate) fn streamed_layer(&self, scope: WeightScope) -> Result<usize, String> {
        self.layer(scope).map(|(index, _)| index)
    }

    /// The tensor `part` of the streamed layer of `scope` binds, of a part
    /// bound whole; a placed part is bound at its place (`Self::placed`).
    pub fn part(&self, scope: WeightScope, part: BankPart) -> Result<&Tensor, String> {
        let (index, group_index) = self.layer(scope)?;
        let (layer, group, load) = (&self.layout.layers[index], &self.layout.groups[group_index], &self.layout.load);
        Ok(match part {
            BankPart::Step | BankPart::GroupReads | BankPart::ScratchFlags => {
                return Err(format!("bank part {part:?} is bound at a chain place"));
            }
            BankPart::Window | BankPart::WindowTable | BankPart::RoundList { .. } => {
                return Err(format!("bank part {part:?} is bound at a window"));
            }
            BankPart::Resident => &self.layer_residents[index],
            BankPart::SlotMap => self.mirror.as_ref().map_or(&self.slot_maps[index], |mirror| mirror.slot_map_dev(index)),
            BankPart::Map => self.mirror.as_ref().map_or(&group.map, |mirror| mirror.map_dev(group_index)),
            BankPart::TierMap => {
                let rep = self.plan.stack_representative(self.plan.stack_of(index));
                self.layout.layers[rep]
                    .tier
                    .as_ref()
                    .ok_or_else(|| format!("bank part {part:?} of a bank without a host tier"))?
            }
            BankPart::Tier { kind } => self
                .layout
                .host
                .as_ref()
                .and_then(|tiers| tiers[group_index].get(kind))
                .ok_or_else(|| format!("bank part {part:?} of a bank without a host tier holding it"))?,
            BankPart::FileTable => &layer.file,
            BankPart::ScratchTable => &layer.scratch,
            BankPart::Routing => &layer.routing,
            BankPart::Keys => &layer.keys,
            BankPart::Front => &layer.front,
            BankPart::Policy => self.mirror.as_ref().map_or(&layer.policy, |mirror| mirror.policy_dev(index)),
            BankPart::SiteTable | BankPart::SiteRows | BankPart::SiteOutput => {
                let sited = layer.sited.as_ref().ok_or_else(|| format!("bank part {part:?} of a layer without a CPU site"))?;
                match part {
                    BankPart::SiteTable => &sited.table,
                    BankPart::SiteRows => &sited.rows,
                    _ => &sited.output,
                }
            }
            BankPart::Commits => &group.commits,
            BankPart::Conveyor { kind } => {
                let pool = self.pool_of[index].get(kind).ok_or_else(|| format!("bank part {part:?} of a record without it"))?;
                &self.conveyors[*pool].conveyor
            }
            BankPart::Scratch { kind } => self.scratch[index].get(kind).ok_or_else(|| format!("bank part {part:?} of a record without it"))?,
            BankPart::Staging { kind } => {
                let pool = self.pool_of[index].get(kind).ok_or_else(|| format!("bank part {part:?} of a record without it"))?;
                self.staging_views
                    .get(*pool)
                    .ok_or_else(|| format!("bank part {part:?} of a bank without device staging views"))?
            }
            BankPart::LandingList => &layer.landing,
            BankPart::LandGrid => &layer.land_grid,
            BankPart::TierList => &layer.tiered,
            BankPart::TierGrid => &load.tier_grid,
            BankPart::TierStaged => &load.tier_staged,
            BankPart::SeedList => &layer.seeds,
            BankPart::SeedGrid => &load.seed_grid,
            BankPart::SeedStaged => &load.seed_staged,
            BankPart::ScratchGrids => &load.grids,
        })
    }

    /// Visit every allocation the bank holds: its layout's but its records,
    /// which are views of their pool's granules (`Self::charged`), the
    /// floor's placed words and a group's more places'.
    pub fn visit_storage(&self, visit: &mut dyn FnMut(&Tensor)) {
        self.layout
            .owned()
            .into_iter()
            .filter(|(part, _)| !matches!(*part, "group: records" | "host tier"))
            .map(|(_, tensor)| tensor)
            .chain(self.floor.iter())
            .for_each(&mut *visit);
        if let Some(held) = self.held.lock().expect("held places").as_ref() {
            held.iter().for_each(&mut *visit);
        }
        if let Some(mirror) = &self.mirror {
            mirror.visit_storage(visit);
        }
    }

    /// The storage a group of `places` chain places holds of the bank beside
    /// the floor's (`Self::hold_places`): none of one place, which the
    /// floor's words serve.
    pub fn placed_demand(&self, places: std::num::NonZeroU64) -> Result<crate::memory::ClaimDemand, String> {
        match places.get() {
            1 => Ok(Default::default()),
            _ => self.plan.placed_demand(places),
        }
    }

    /// The placed parts' words of a group of `places` chain places, held
    /// once installed (`Self::hold_places`): none of one place, which the
    /// floor's serve. Why the device could not hold them, which leaves
    /// what is held now.
    pub fn place(&self, charges: &seismic::Charges, places: std::num::NonZeroU64) -> Result<Places, crate::resources::AllocationError> {
        Ok(Places(match places.get() {
            1 => None,
            _ => Some(allocate_placed(charges, &self.plan, places)?),
        }))
    }

    /// Hold `places` (`Self::place`) for every step from now, between
    /// flights, returning the previously held `Places` without dropping them
    /// so the caller can release pinned host backing off the scheduler thread.
    pub fn take_places(&self, places: Places) -> Result<Places, String> {
        self.stop_rehome_and_wait()?;
        let words = placed_words(&self.plan, places.0.as_ref().unwrap_or(&self.floor))?;
        self.watcher.shared().place(words)?;
        let prev = std::mem::replace(&mut *self.held.lock().expect("held places"), places.0);
        Ok(Places(prev))
    }

    /// Hold `places` (`Self::place`) for every step from now, between
    /// flights: the watcher serves each place's scratch requests, and the
    /// telemetry reads each record's group reads, from their words.
    pub fn hold_places(&self, places: Places) -> Result<(), String> {
        drop(self.take_places(places)?);
        Ok(())
    }

    /// Every byte the bank is charged: its records' granules in each pool,
    /// and every other allocation's bytes. Off the domain's thread its
    /// charge rises only under [`Self::hold_rises`], which the domain holds
    /// while it observes Seismic's charge and classifies the bank against
    /// it, so one reading and its classification are of one state; a
    /// release off the thread only ever lowers it.
    pub fn storage_bytes(&self) -> Result<u64, &'static str> {
        let mut bytes = self.charged().checked_add(self.host_charged());
        self.visit_storage(&mut |tensor| {
            let charged = tensor.observe_storage().charged_bytes().expect("a held allocation is charged");
            bytes = bytes.and_then(|bytes| bytes.checked_add(charged));
        });
        bytes.ok_or("the expert bank's charge overflows")
    }

    /// Hold every rise of the bank's charge off the domain's thread (a
    /// growth's claims on its resize thread, `resize::grow_by_slots`) until the
    /// guard drops: what the domain holds across one observation of
    /// Seismic's charge and the classification read against it.
    pub fn hold_rises(&self) -> std::sync::MutexGuard<'_, ()> {
        self.stores.rise_gate().hold_priority(&self.rises)
    }

    /// What streamed layer `layer`'s CPU site answered of step `step`
    /// (`Compute::answered`).
    #[cfg(test)]
    pub(crate) fn site_answered(&self, layer: usize, step: u64) -> Option<crate::experts::Answered> {
        self.watcher.shared().site_answered(layer, step)
    }

    /// What bank-served and scratch-served steps cost each streamed layer
    /// so far, in decoder order, and the last step completed.
    pub fn costs(&self) -> ExpertCosts {
        self.watcher.shared().costs()
    }

    /// The experts each streamed layer holds, ascending, as its slot map
    /// names them.
    pub fn held(&self) -> Vec<Vec<usize>> {
        self.watcher.shared().held()
    }

    /// Each group's lend and decode capacity (`Shared::lend`).
    pub fn lend(&self) -> Vec<GroupLend> {
        self.watcher.shared().lend()
    }

    /// What a load recording its routes recorded since last taken; none of
    /// a load that records none (`Shared::take_routes`).
    pub fn take_routes(&self) -> Option<RecordedRoutes> {
        self.watcher.shared().take_routes()
    }
}

/// Inner unified decode-miss landing helper taking explicit `watcher` and
/// `transport` so `DecodeReactor` unit tests can exercise real `CompletedLandings`
/// / `IoPlane` lifecycle without standing up a full `ExpertBank`.
#[allow(clippy::too_many_arguments)]
pub(super) fn land_decode_misses_unified_with(
    group: usize,
    layer: usize,
    sequence: u64,
    rows: u64,
    watcher: &Watcher,
    transport: &Arc<super::transport::ExpertTransport>,
    prev_landings: reactor::CompletedLandings<'_>,
    mask_hits_back: bool,
    direct_tier: bool,
    slot_idx: usize,
    mut signal_host_gate: impl FnMut(bool, &[seismic::TransferSync]) -> Result<(), String>,
    mut wait_host_done: impl FnMut() -> Result<(), String>,
    signal_file_gate: impl FnOnce(bool, &[seismic::TransferSync]) -> Result<(), String>,
) -> Result<super::transport::DecodeLanding, String> {
    let shared = watcher.shared();
    if shared.parks.kept() {
        // On boundary-parked backends (Vulkan), `DecodeReactor` waits for
        // `DecodeFront`'s `front_done` timeline semaphore (signalled after
        // `DirectBatch::end_command()`'s `SHADER_WRITE -> HOST_READ` barrier)
        // before calling `land_decode_misses_unified_with`, proving `DecodeFront`
        // for `(layer, sequence)` has completed and its `file` table writes are
        // host-visible: expose them to `Look::look` now (#663).
        shared.parks.mark_decode_front_visible(layer, sequence);
    }
    let park_guard = transport.io_plane().enter_demand_claim(copies::LINK_H2D);
    let pending_prev = std::cell::RefCell::new(Some(prev_landings));
    let retire_prev = || {
        if let Some(mut prev) = pending_prev.borrow_mut().take() {
            let prev_to_finish = prev.release_into_finishes(transport);
            if !prev_to_finish.is_empty() {
                watcher.finish_demand_landings_batch(&prev_to_finish, false);
            }
            drop(prev);
        }
    };
    let result = transport.land_decode_misses_slot(
        group,
        layer,
        sequence,
        rows,
        mask_hits_back,
        slot_idx,
        None,
        true,
        false,
        direct_tier,
        |g, tier_records, replenish_target, nonblocking| {
            // Fold completed `prev_landings` into the first blocking
            // `claim_demand_slots` call so layer `L-1`'s completed slots
            // are immediately returned to `Free` (or promoted in place)
            // in the SAME `Residency` lock hold before layer `L` claims,
            // eliminating cross-layer slot starvation and saving a lock.
            // Drop `taken_prev` immediately once `claim_demand_slots`
            // finishes retiring those prior slots so `drain_through` does
            // not stay blocked while this layer waits on `FILE_ANSWER` or host work.
            let mut taken_prev = if !nonblocking {
                pending_prev.borrow_mut().take()
            } else {
                None
            };
            let prev_to_finish = taken_prev
                .as_mut()
                .map(|prev| prev.release_into_finishes(transport))
                .unwrap_or_default();
            let claims = watcher.claim_demand_slots(
                g,
                layer,
                sequence,
                rows,
                tier_records,
                &prev_to_finish,
                replenish_target,
                None,
                nonblocking,
            );
            drop(taken_prev);
            claims
        },
        |aborted| watcher.abort_demand_slots(aborted),
        || shared.wake_site_noticer(),
        || {
            retire_prev();
            shared.events().notify();
        },
        || shared.is_ended(),
        |fast_path, experts, bytes, overflow| {
            shared.record_dma_call(fast_path, experts, bytes, overflow);
        },
        |has_own_dma, joined_syncs| {
            let res = signal_host_gate(has_own_dma, joined_syncs);
            retire_prev();
            res
        },
        || {
            retire_prev();
            wait_host_done()
        },
    );
    match result {
        Ok(landing) => {
            let sig_t0 = std::time::Instant::now();
            let gate_res = if mask_hits_back {
                signal_file_gate(landing.has_own_dma(), landing.joined_syncs())
            } else {
                signal_host_gate(landing.has_own_dma(), landing.joined_syncs())
            };
            let sig_ns = sig_t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            drop(park_guard);
            // Wake `Requests::serve` / `LinkMover` ONCE after `land_gate`
            // opens so background staging/prefetch overlaps with
            // `DecodeBack(L) + DecodeFront(L+1)` without contending on
            // `Residency` while `DecodeReactor` is parked.
            shared.events().notify();
            let p = landing.phases_ns;
            shared.record_dma_wait_phases([p[0], p[1], p[2], p[3], sig_ns]);
            retire_prev();
            gate_res?;
            Ok(landing)
        }
        Err(err) => {
            drop(park_guard);
            shared.events().notify();
            retire_prev();
            Err(err)
        }
    }
}

/// The granule pool a fixture's slab stores of `regions` (`rows_per_slab`
/// rows a slab over `logical_rows`) lie in: one of the store `contract`
/// places in on `charges`' device, in blocks of `block_granules` granules,
/// charged to their entry of that store: the claim a qualification or a
/// measurement allocates under. Each is a pool of its own, beside the
/// device's others.
///
/// # Panics
/// Through charges that allocate nothing ([`seismic::Charges::none`]): a
/// pool's blocks are bytes, which such charges never allocate.
pub(crate) fn fixture_pool(
    charges: &seismic::Charges,
    contract: seismic::Contract,
    rows_per_slab: u64,
    logical_rows: u64,
    regions: &[seismic::SlabRegion],
    block_granules: u64,
) -> Result<seismic::Pool, seismic::TensorError> {
    let slab = seismic::SlabLayout::for_regions(rows_per_slab, logical_rows, regions)?;
    let granule = slab.slab_bytes.next_multiple_of(slab.slab_alignment);
    seismic::Pool::open(&seismic::PoolCharges::one(charges), contract, granule, block_granules.max(1) * granule)
}

/// A slab store of `regions` in a fixture's pool ([`fixture_pool`]), every
/// slot free.
pub(crate) fn pooled_slabs(
    charges: &seismic::Charges,
    contract: seismic::Contract,
    rows_per_slab: u64,
    logical_rows: u64,
    regions: &[seismic::SlabRegion],
    block_granules: u64,
) -> Result<seismic::SlabTensor, seismic::TensorError> {
    let pool = fixture_pool(charges, contract, rows_per_slab, logical_rows, regions, block_granules)?;
    seismic::SlabTensor::in_pool(charges, &pool, rows_per_slab, logical_rows, regions)
}

/// A fixture's records as a load's bank holds a group's: a slab store of a
/// record a slab in a granule pool of its own, of the store `contract`
/// places in on `device`, charged to a tally of that store
/// (`seismic::memory::Tally`). What a fixture binds where a load binds a
/// bank's records (a qualification's, a measurement's).
pub(crate) struct PooledRecords {
    /// Its region, which kernels bind as the bank's records.
    pub records: Tensor,
    /// Each held record's view, which the host writes and reads.
    pub views: Vec<Tensor>,
    /// The store, whose granules the views lie in, held while they are.
    _store: seismic::SlabTensor,
}

/// `records` records of `element` rows of `row_shape`, the first `held`
/// claimed ([`PooledRecords`]).
pub(crate) fn pooled_records(
    charges: &seismic::Charges,
    contract: seismic::Contract,
    element: seismic::Element,
    row_shape: &[u64],
    records: u64,
    held: u64,
) -> Result<PooledRecords, seismic::TensorError> {
    let regions = [seismic::SlabRegion { element, row_shape: row_shape.to_vec() }];
    let store = pooled_slabs(charges, contract, 1, records, &regions, held)?;
    let views = (0..held)
        .map(|_| {
            let record = store.add_slab(seismic::SlabFill::Zeroed)?;
            store
                .slab_region(record, 0)?
                .ok_or_else(|| seismic::TensorError::SlabLayout("a claimed record has a region".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PooledRecords { records: store.logical_region(0)?, views, _store: store })
}

/// Instance `place` of placed part `part` of `layer` of its allocation
/// `tensor`: its planned words, from the instance's start at the part's
/// stride (`ExpertBankPlan::place_stride`, whole u64s). The one slicing of a
/// placed part, the bank's binding and the watcher's.
fn place_words(plan: &ExpertBankPlan, layer: usize, part: BankPart, tensor: &Tensor, place: u64) -> Result<Tensor, String> {
    let words = plan.part_shape(layer, part)?.1[0];
    let start = plan.place_stride(layer, part)? * place;
    tensor
        .slice_leading(start, start + words)
        .map_err(|error| format!("chain place {place} of bank part {part:?}: {error}"))
}

/// The placed parts' words of a group's places (`ExpertBank::place`), the
/// floor's where none: what `ExpertBank::hold_places` holds.
pub(crate) struct Places(Option<PlacedAllocations<Tensor>>);

impl Places {
    /// The floor's one place, whose words the bank always holds: nothing
    /// allocated.
    pub(crate) fn floor() -> Self {
        Self(None)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

/// The placed parts' words of `places` chain places on `device`, zeroed,
/// host-shared (`ExpertBankPlan::placed`).
fn allocate_placed(
    charges: &seismic::Charges,
    plan: &ExpertBankPlan,
    places: std::num::NonZeroU64,
) -> Result<PlacedAllocations<Tensor>, crate::resources::AllocationError> {
    let planned = plan.placed(places).map_err(|detail| {
        crate::resources::AllocationError::Plan(crate::error::InvariantError { context: "expert bank places", detail })
    })?;
    planned.try_map(|(element, extents)| {
        Tensor::words(charges, *element, extents).map_err(crate::resources::AllocationError::Tensor)
    })
}

/// The watcher's words of `placed`: each place's scratch flags
/// (`place_words`), and each streamed layer's group reads at their stride,
/// every word zero.
fn placed_words(plan: &ExpertBankPlan, placed: &PlacedAllocations<Tensor>) -> Result<PlacedWords, String> {
    let words = |tensor: &Tensor| Words::new(tensor.clone(), tensor.byte_len() / 4, 0);
    let each = |layer: usize, part: BankPart, tensor: &Tensor| {
        (0..placed.places)
            .map(|place| words(&place_words(plan, layer, part, tensor, place)?))
            .collect::<Result<Vec<_>, String>>()
    };
    Ok(PlacedWords {
        // The load's flags, of one shape at every layer.
        flags: each(0, BankPart::ScratchFlags, &placed.flags)?,
        layers: placed
            .layers
            .iter()
            .enumerate()
            .map(|(layer, words_of)| {
                Ok(PlacedLayerWords {
                    group_reads: words(&words_of.group_reads)?,
                    stride: usize::try_from(plan.place_stride(layer, BankPart::GroupReads)?)
                        .map_err(|_| "group reads exceed the host")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
    })
}

/// Each layer's slot map, its view of its group's map: its experts from the
/// map word of its expert 0 (`ExpertBankPlan::home`).
fn slot_maps(plan: &ExpertBankPlan, layout: &BankLayout<Tensor>) -> Result<Vec<Tensor>, String> {
    plan.layers()
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            let home = plan.home(index);
            layout.groups[layer.group]
                .map
                .slice_leading(home, home + layer.experts)
                .map_err(|error| format!("a layer's slot map view failed: {error}"))
        })
        .collect()
}

/// Each layer's home records of each routed tensor (`ExpertBank::homes`):
/// its group's records' region's view of its experts from its home record
/// (`ExpertBankPlan::home`), as its slot map is its map's.
fn homes(plan: &ExpertBankPlan, layout: &BankLayout<Tensor>) -> Result<Vec<RecordTensors<Tensor>>, String> {
    plan.layers()
        .iter()
        .enumerate()
        .map(|(index, layer)| {
            let home = plan.home(index);
            layout.groups[layer.group].records.as_ref().try_map(|_, records| {
                records
                    .slice_leading(home, home + layer.experts)
                    .map_err(|error| format!("a layer's home records view failed: {error}"))
            })
        })
        .collect()
}

#[cfg(test)]
#[test]
fn rehome_capacity_refusal_classifiers_preserve_typed_refusals_and_keep_fatal_errors() {
    const MIB: u64 = 1 << 20;

    // 1. ExecutionError classifier: preserves capacity refusals, rejects DeviceLost and fatal errors.
    let alloc_cap = seismic::ExecutionError::AllocationCapacity {
        required: (16 * MIB).into(),
        available: 0,
    };
    assert_eq!(execution_capacity_refusal(&alloc_cap), Some(16 * MIB));
    let dev_refused = seismic::ExecutionError::DeviceRefused {
        required: 4 * MIB,
        reading: seismic::RefusalReading::WorkingSet {
            recommended: 22 * 1024 * MIB,
            allocated: 22 * 1024 * MIB,
        },
    };
    assert_eq!(execution_capacity_refusal(&dev_refused), Some(4 * MIB));
    assert_eq!(
        execution_capacity_refusal(&seismic::ExecutionError::AllocationFailed("oom".into())),
        Some(1)
    );
    let compound_cap = seismic::ExecutionError::IssueAndCompletionFailed {
        issue: Box::new(alloc_cap.clone()),
        completion: Box::new(seismic::ExecutionError::SubmissionFailed("follow-up".into())),
    };
    assert_eq!(execution_capacity_refusal(&compound_cap), Some(16 * MIB));
    let compound_lost = seismic::ExecutionError::IssueAndCompletionFailed {
        issue: Box::new(alloc_cap.clone()),
        completion: Box::new(seismic::ExecutionError::DeviceLost("gpu hang".into())),
    };
    assert_eq!(execution_capacity_refusal(&compound_lost), None);
    assert_eq!(
        execution_capacity_refusal(&seismic::ExecutionError::DeviceLost("gpu hang".into())),
        None
    );
    assert_eq!(
        execution_capacity_refusal(&seismic::ExecutionError::SubmissionFailed("bad cmd".into())),
        None
    );
    assert_eq!(
        execution_capacity_refusal(&seismic::ExecutionError::SynchronizationFailed("timeout".into())),
        None
    );

    // 2. TensorError & TransferError classifiers.
    assert_eq!(
        tensor_capacity_refusal(&seismic::TensorError::Execution(alloc_cap.clone())),
        Some(16 * MIB)
    );
    assert_eq!(
        tensor_capacity_refusal(&seismic::TensorError::Execution(
            seismic::ExecutionError::DeviceLost("lost".into())
        )),
        None
    );
    assert_eq!(
        tensor_capacity_refusal(&seismic::TensorError::SlabLayout("corrupt".into())),
        None
    );
    assert_eq!(
        transfer_capacity_refusal(&seismic::TransferError::RefusedBeforeIssue(alloc_cap.clone())),
        Some(16 * MIB)
    );
    assert_eq!(
        transfer_capacity_refusal(&seismic::TransferError::Execution(dev_refused.clone())),
        Some(4 * MIB)
    );
    assert_eq!(transfer_capacity_refusal(&seismic::TransferError::InPlace), None);
    assert_eq!(
        transfer_capacity_refusal(&seismic::TransferError::Run("oob".into())),
        None
    );
    assert_eq!(
        transfer_capacity_refusal(&seismic::TransferError::Execution(
            seismic::ExecutionError::DeviceLost("lost".into())
        )),
        None
    );

    // 3. WeightImportError classifier: typed Refused, Allocation(Tensor), Submit(Capacity)
    //    preserve contract + required bytes; fatal errors return None.
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Refused {
            contract: seismic::Contract::Upload,
            required: 16 * MIB,
            available: 0,
            reason: "ledger refused".into(),
        }),
        Some((seismic::Contract::Upload, 16 * MIB))
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Refused {
            contract: seismic::Contract::DeviceOnly,
            required: 8 * MIB,
            available: 0,
            reason: "vram full".into(),
        }),
        Some((seismic::Contract::DeviceOnly, 8 * MIB))
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Allocation(
            crate::AllocationError::Tensor(seismic::TensorError::Execution(dev_refused)),
        )),
        Some((seismic::Contract::Upload, 4 * MIB))
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Submit(
            crate::SubmitError::Capacity(crate::CapacityError::new(
                crate::ResourceKind::HostStaging,
                12 * MIB,
                0,
            )),
        )),
        Some((seismic::Contract::Upload, 12 * MIB))
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Submit(
            crate::SubmitError::Capacity(crate::CapacityError::new(
                crate::ResourceKind::DeviceMemory,
                6 * MIB,
                0,
            )),
        )),
        Some((seismic::Contract::DeviceOnly, 6 * MIB))
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Submit(
            crate::SubmitError::Capacity(crate::CapacityError::unspecified(
                crate::ResourceKind::DeviceMemory,
            )),
        )),
        Some((seismic::Contract::DeviceOnly, 1))
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Invalid("corrupt".into())),
        None
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Device("driver error".into())),
        None
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Submit(
            crate::SubmitError::Device(crate::DeviceError::Lost("lost".into())),
        )),
        None
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Allocation(
            crate::AllocationError::Tensor(seismic::TensorError::Execution(
                seismic::ExecutionError::DeviceLost("lost".into()),
            )),
        )),
        None
    );
    assert_eq!(
        weight_import_capacity_refusal(&crate::WeightImportError::Allocation(
            crate::AllocationError::Thread("spawn failed".into()),
        )),
        None
    );
}

#[cfg(test)]
mod tests;
