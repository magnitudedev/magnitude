//! One allocation-free, checked numerical startup decision.

use super::{
    ArtifactComponent, ArtifactComponentKind, AssessmentMemoryCharge, CapabilityPlan,
    ComponentPlan, ComponentSelection, HostTier, MAX_DRAFT_PROPOSALS, ModelLoadPlan, PassLaunches, PlannedMethod,
    ProgramPlan, ReadoutClassChoice, ResourceLimits, ResourcePlan, WeightPlan,
};
#[cfg(test)]
use super::MemoryBudget;
use crate::{
    ExecutionPath, UnstreamedExperts,
    assessment::{Priced, stage_timer},
    error::PlanError,
    platform::{FitReading, SelectedDevice},
};
use crate::experts::derived::slots_within;
use magnitude_artifacts::PackageManifest;
use magnitude_family_contracts::ModelDefinition;
use magnitude_state::KvCodec;
use seismic::{BackendName, ExecutorSelector};
use std::num::{NonZeroU64, NonZeroUsize};

/// The planned device by Seismic identity. The selector, not a name or
/// ordinal, is what the executing process resolves and opens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedDevice {
    selector: ExecutorSelector,
    backend: BackendName,
    name: String,
    tensor_operations: bool,
    /// Its largest single allocation, as discovery reports it: every single
    /// device/upload allocation (workspace arena, prefill arena, weight tensor,
    /// state slab, graph slot buffer, and bank lent/pool allocation) must fit.
    max_allocation_bytes: u64,
    /// How its host tier is held, where it has one
    /// (`SelectedDevice::host_tier`).
    host: Option<HostTier>,
    /// The executor and what its selection's fit questions read
    /// (`SelectedDevice::reading`): what the assessment's room asks of `Fit`
    /// ([`StableRoom::of`]).
    executor: seismic::Executor,
    reading: FitReading,
    /// What its recorded graphs are priced at for their census, and
    /// whether that is the device's own cost or its backend's bound
    /// (`SelectedDevice::graph_cost`).
    graph_pricing: crate::platform::GraphPricing,
}

impl PlannedDevice {
    /// How it makes its native allocations, as discovery reports them
    /// (`seismic::Limits::allocations`): what its pools' blocks are.
    pub fn allocations(&self) -> seismic::NativeAllocations {
        self.executor.limits().allocations()
    }

    /// Maximum single device allocation size reported by the executor.
    pub fn max_allocation_bytes(&self) -> u64 {
        self.max_allocation_bytes
    }

    pub fn selector(&self) -> ExecutorSelector {
        self.selector
    }

    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn properties(&self) -> Option<seismic::device::DeviceProperties> {
        self.executor.properties()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the device forms Metal tensor operations
    /// (`Executor::forms_tensor_operations`).
    pub fn tensor_operations(&self) -> bool {
        self.tensor_operations
    }

    /// Whether large compute-heavy prefill runs bypass CUDA graph replay
    /// (`Executor::prefers_direct_prefill`).
    pub fn prefers_direct_prefill(&self) -> bool {
        self.executor.prefers_direct_prefill()
    }

    /// How its host tier is held, where it has one
    /// (`SelectedDevice::host_tier`).
    pub fn host_tier(&self) -> Option<HostTier> {
        self.host
    }

    /// What its recorded graphs hold for their census.
    pub fn graph_cost(&self) -> seismic::GraphCost {
        self.graph_pricing.cost()
    }

    /// Whether its graphs are priced at the device's own cost or its
    /// backend's bound.
    pub fn graph_pricing(&self) -> crate::platform::GraphPricing {
        self.graph_pricing
    }

    pub fn topology(&self) -> &seismic::DeviceTopology {
        &self.reading.topology
    }

    pub fn executor(&self) -> &seismic::Executor {
        &self.executor
    }

    pub fn status(&self) -> &seismic::Status {
        &self.reading.status
    }
}

/// Minimum `max_prefill_rows` rung tried before falling back from Whole
/// placement to Streamed (still GEMM-saturated).
pub(crate) const WHOLE_PREFILL_ROWS_FLOOR: usize = 256;

/// Maximum concurrent drafting slots for block drafters (`DFlash`/`DSpark`)
/// once a MoE bank streams from storage.
pub(crate) const STREAMED_BLOCK_DRAFTING_SLOTS_CAP: usize = 4;

/// Strictly smaller drafting-slot row classes below `max_drafting_slots`,
/// largest first (down to 1), derived from `magnitude_batching::row_classes`
/// so every step shrinks the drafter's maximum batched readout class.
fn drafting_slots_ladder(max_drafting_slots: usize) -> Vec<usize> {
    let mut classes = magnitude_batching::row_classes(max_drafting_slots);
    classes.retain(|&slots| slots < max_drafting_slots);
    classes.reverse();
    classes
}

/// Strictly smaller prefill row classes below `max_prefill_rows` down to
/// `VERIFY_ROWS` (inclusive), largest first, derived from
/// `magnitude_batching::row_classes` so single-allocation shortfalls on
/// `prefill_arena` step prefill rows down before rejecting.
fn prefill_rows_ladder(max_prefill_rows: usize) -> Vec<usize> {
    let floor = magnitude_kernels::constants::VERIFY_ROWS as usize;
    let mut classes = magnitude_batching::row_classes(max_prefill_rows);
    classes.retain(|&rows| rows < max_prefill_rows && rows >= floor);
    classes.reverse();
    classes
}

/// Placement stage requesting a memory-saving plan relaxation ladder from the
/// single owner [`ExecutionPlanDraft::relaxation_ladder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RelaxationStage {
    /// Non-banked / unstreamable whole-resident placement (`place` unstreamed
    /// branch and `FloorForms::Resident` in assessment).
    WholeUnstreamed,
    /// Streamable MoE whole placement (`place` streamable-whole branch and
    /// `FloorForms::Banked` whole check in assessment).
    WholeStreamable,
    /// Streamed expert-bank settlement (`settled_in` and `FloorForms::Banked`
    /// streamed fallback in assessment).
    StreamedBank,
}

/// One step in the single-owner memory relaxation ladder shared by placement
/// (`place`, `settled_in`) and assessment (`FloorForms`,
/// `assess_execution_fit_with_priced_bank`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RelaxationStep {
    /// Cap `max_drafting_slots` (`drafting_slots_ladder`), shrinking batched
    /// drafter readout workspace while preserving full proposal width.
    DraftingSlots(usize),
    /// Cap `max_prefill_rows` (`prefill_rows_ladder`, optionally also capping
    /// `max_drafting_slots` to `1`), shrinking target prefill workspace arena.
    PrefillRows {
        rows: usize,
        cap_drafting_slots_to_one: bool,
        single_allocation_only: bool,
    },
    /// Cap `decode_rows` to `8` (`with_decode_rows_cap(8)`), halving
    /// `shared_decode_stage` and verify scratch.
    DecodeRows(u64),
    /// Re-stream an untied target embedding opportunistically held whole
    /// (`with_streamed_embedding`), then walk the inner ladder on it.
    StreamedEmbedding,
}

/// Form subset materialized by [`ExecutionPlanDraft::floor_forms_at_bound`]:
/// primary preparation builds every form, while relaxed rungs build only the
/// exact form(s) their stage actually evaluates (eliminating unused sibling
/// certifications and peak memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FloorFormsMode {
    /// Primary preparation: full banked (with windowed rungs) + resident.
    Full,
    /// Relaxed `WholeStreamable`: bank only when `ceiling == experts` (no
    /// windowed rungs) + resident.
    WholeStreamable,
    /// Relaxed `StreamedBank`: bank only (with windowed rungs), skipping
    /// resident certification completely.
    StreamedBank,
    /// Relaxed `WholeUnstreamed`: resident only, skipping bank completely.
    ResidentOnly,
}

/// Cache key for lazily materialized relaxed [`FloorForms`] rungs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RelaxedFormKey {
    pub(crate) mode: FloorFormsMode,
    pub(crate) streamed_embedding: bool,
    pub(crate) streamed_normalized: bool,
    pub(crate) step: Option<RelaxationStep>,
}

/// Strict O(1) mathematical upper bounds on how many bytes each relaxation
/// axis can save from the unrelaxed primary charge's `deficit_bytes`. When
/// `!single_allocation_short` and an axis's upper bound is strictly below
/// `deficit_bytes`, that axis is mathematically unable to rescue the shortfall
/// and is pruned in O(1) with zero graph materializations.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RelaxableCeiling {
    pub(crate) deficit_bytes: u64,
    pub(crate) max_drafting_slots_savings: u64,
    pub(crate) max_decode_rows_savings: u64,
    pub(crate) max_streamed_embedding_alone_savings: u64,
}

/// The most launches a prompt group chains for `context_limit` under `limits`:
/// every chunk of a whole-context prompt. Single owner shared by execution
/// planning, assessment tier sizing, and group-class reservation.
pub fn prompt_places_at(limits: ResourceLimits, context_limit: u64) -> u64 {
    context_limit.div_ceil(limits.max_launch_rows as u64)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPolicy {
    path: ExecutionPath,
    method: PlannedMethod,
    codec: KvCodec,
    selection: ComponentSelection,
    limits: ResourceLimits,
}

impl ResolvedPolicy {
    pub fn path(&self) -> ExecutionPath {
        self.path
    }

    pub fn method(&self) -> PlannedMethod {
        self.method
    }

    pub fn codec(&self) -> KvCodec {
        self.codec
    }

    pub fn selection(&self) -> ComponentSelection {
        self.selection
    }

    pub fn limits(&self) -> ResourceLimits {
        self.limits
    }
}

/// The only startup value a program factory and allocator should consume.
/// Every field is immutable after the checked constructor returns.
///
/// Its device, load, program and resource plans are boxed, the draft's
/// boxes kept as it is admitted ([`ExecutionPlanDraft::admit`]): they are
/// nearly all of a plan's bytes, which every frame that moves or clones a
/// plan would otherwise hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    device: Box<PlannedDevice>,
    components: ComponentPlan,
    load: Box<ModelLoadPlan>,
    programs: Box<ProgramPlan>,
    resources: Box<ResourcePlan>,
    capabilities: CapabilityPlan,
    policy: ResolvedPolicy,
}

/// Model topology on a backend: everything planning derives without a
/// device. A load's [`ExecutionPlanDraft`] is this plan on its selected
/// device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendPlan {
    backend: BackendName,
    components: ComponentPlan,
    load: ModelLoadPlan,
    programs: ProgramPlan,
    capabilities: CapabilityPlan,
    policy: ResolvedPolicy,
}

impl BackendPlan {
    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn programs(&self) -> &ProgramPlan {
        &self.programs
    }

    pub fn policy(&self) -> &ResolvedPolicy {
        &self.policy
    }

    pub fn load(&self) -> &ModelLoadPlan {
        &self.load
    }
}

/// Model topology and device choice before physical storage admission. Native
/// programs and their Seismic-owned graph storage can be prepared from this
/// value; only `admit` constructs an executable plan with resource ownership.
///
/// Its device, load and program plans are boxed: they are nine tenths of a
/// draft's bytes, which every frame that moves, clones or compares a draft
/// (each candidate of a placement search) would otherwise hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlanDraft {
    device: Box<PlannedDevice>,
    components: ComponentPlan,
    load: Box<ModelLoadPlan>,
    programs: Box<ProgramPlan>,
    capabilities: CapabilityPlan,
    policy: ResolvedPolicy,
    /// Sharded multi-GPU ranks (`ShardedMeshExecutor`) do not park a drafter
    /// in host RAM during prefill, so `settle_bank` must never size `pass`
    /// assuming `parks_drafter_for_prefill`.
    forbid_drafter_parking: bool,
}

impl ExecutionPlanDraft {
    /// The draft of a load that traces its routes: the bank it streams
    /// through records each decode-form step's choices and keys, which every
    /// layer's route writes (`ExpertBankPlan::recording`).
    pub fn recording_routes(mut self) -> Self {
        self.load.recorded_routes = true;
        self
    }

    pub fn device(&self) -> &PlannedDevice {
        &self.device
    }

    pub fn programs(&self) -> &ProgramPlan {
        &self.programs
    }

    pub fn policy(&self) -> &ResolvedPolicy {
        &self.policy
    }

    pub fn load(&self) -> &ModelLoadPlan {
        &self.load
    }

    /// Derive a rank-sharded [`ExecutionPlanDraft`] by replacing its load plan
    /// with `sharded_load` and recomputing its [`ProgramPlan`] for
    /// `sharded_definition`.
    pub fn with_sharded_load(
        mut self,
        sharded_definition: &ModelDefinition,
        sharded_load: ModelLoadPlan,
    ) -> Result<Self, PlanError> {
        *self.programs = sharded_load.program_plan(sharded_definition, self.policy.codec)?;
        self.load = Box::new(sharded_load);
        self.forbid_drafter_parking = true;
        Ok(self)
    }

    /// Store each readout scope in its prepared form (planes where its
    /// readers certify classes) before graph resources or persistent
    /// residency are admitted; a load `room` does not hold them in keeps
    /// every scope packed.
    pub fn finalize_readout(
        mut self,
        definition: &ModelDefinition,
        choices: &[ReadoutClassChoice],
        budget: &super::MemoryBudget,
    ) -> Result<Self, PlanError> {
        let canonical = self.clone();
        self.load = Box::new(
            self.load
                .finalize_readout(choices)
                .map_err(PlanError::InvalidDefinition)?,
        );
        *self.programs = self.load.program_plan(definition, self.policy.codec)?;
        let check_budget = if self.load.bank.as_ref().is_none_or(|bank| bank.whole())
            && super::bank::routed_experts(definition).unwrap_or(0) > 0
        {
            budget.for_streamable_whole()
        } else {
            *budget
        };
        if !choices.is_empty()
            && check_budget
                .fit_whole(&self, &self.memory_charge_for_budget(definition, &check_budget)?)?
                .short
                .is_some()
        {
            return canonical.finalize_readout(definition, &[], budget);
        }
        Ok(self)
    }

    /// The draft whose expert bank, where it has one, holds a CPU site's
    /// words and buffers for exactly the streamed layers its qualification
    /// admitted one for or holds one awaiting its verdict (`sited` of the
    /// bank, `ExpertBankPlan::with_sites`),
    /// before graph resources or persistent residency are admitted: the
    /// charge follows admission.
    pub fn finalize_sites(
        mut self,
        sited: impl FnOnce(&super::ExpertBankPlan) -> Result<Vec<super::LayerSite>, String>,
    ) -> Result<Self, PlanError> {
        if let Some(bank) = self.load.bank.take() {
            let sited = sited(&bank).map_err(PlanError::ResourcePlanning)?;
            self.load.bank = Some(bank.with_sites(sited).map_err(PlanError::ResourcePlanning)?);
        }
        Ok(self)
    }

    /// Each streamed layer's request of its CPU site's verdict of the
    /// measurement job, where it holds a site: what a load prices the site
    /// on, and what a tool asks the job for before a load. The one
    /// derivation of the plan's sites: the kernels of the load's backend
    /// that serve one (`BankSite::served`), its form, and `profile`'s
    /// requirement of it (`site_requirement`: none where it approves no CPU
    /// site). By layer of the bank; none without one.
    pub fn site_requests(
        &self,
        profile: &crate::ResolvedNumericalProfile,
    ) -> Result<Vec<Option<crate::assessment::SiteRequest>>, String> {
        let Some(bank) = self.load.expert_bank() else {
            return Ok(Vec::new());
        };
        (0..bank.layers().len())
            .map(|layer| {
                let scope = bank.layers()[layer].scope;
                let index = bank.layers()[layer].sublayer();
                let (slot, binding) = match scope {
                    magnitude_family_contracts::WeightScope::DraftSublayer(_) => {
                        match self.programs.drafter() {
                            Some(crate::DrafterProgramPlan::Draft(draft)) => draft
                                .blocks()
                                .get(index.block as usize)
                                .and_then(|block| block.bank())
                                .ok_or_else(|| format!("{scope:?} has no bank entries"))?,
                            _ => return Err(format!("{scope:?} has no draft program")),
                        }
                    }
                    magnitude_family_contracts::WeightScope::HeadSublayer(_) => {
                        match self.programs.drafter() {
                            Some(crate::DrafterProgramPlan::Head(head)) => head
                                .bank(index.block as usize)
                                .ok_or_else(|| format!("{scope:?} has no bank entries"))?,
                            _ => return Err(format!("{scope:?} has no head program")),
                        }
                    }
                    _ => self
                        .programs
                        .target()
                        .blocks()
                        .get(index.block as usize)
                        .and_then(|block| block.bank())
                        .ok_or_else(|| format!("{scope:?} has no bank entries"))?,
                };
                if !bank.sited(layer) || !crate::native::BankSite::served(slot, binding, self.device.backend)? {
                    return Ok(None);
                }
                let form = crate::native::SiteForm::of(slot);
                let weights = binding
                    .record
                    .gate
                    .map(|t| t.resident)
                    .into_iter()
                    .chain([binding.record.up.resident, binding.record.down.resident]);
                Ok(profile
                    .site_requirement(form.activation.dtype(), weights)
                    .map(|requirement| crate::assessment::SiteRequest::of(&binding, form, requirement)))
            })
            .collect()
    }

    /// The draft's assessment charge at the model's context under structural capacity.
    fn memory_charge(&self, definition: &ModelDefinition) -> Result<AssessmentMemoryCharge, PlanError> {
        crate::assessment::execution_memory_charge(definition, self).map_err(charge_error)
    }

    /// The draft's assessment charge at the model's context priced against `budget`.
    fn memory_charge_for_budget(
        &self,
        definition: &ModelDefinition,
        budget: &super::MemoryBudget,
    ) -> Result<AssessmentMemoryCharge, PlanError> {
        crate::assessment::execution_memory_charge_for_budget(definition, self, budget).map_err(charge_error)
    }

    /// What the draft allocates in the device's allocation domain at the
    /// model's context, derived from the single [`StoreDemands`] owner.
    pub(crate) fn allocation_bytes(&self, definition: &ModelDefinition) -> Result<u64, PlanError> {
        self.memory_charge(definition)?
            .store_demands(self.device.topology(), self.device.executor())
            .map(|demands| demands.allocation_bytes())
            .map_err(PlanError::ResourcePlanning)
    }

    /// The draft with its linked host tier (its records in host storage)
    /// sized at load: the most host slots' records
    /// (`ExpertBankPlan::host_charge`, the steps where it rises, up to every
    /// expert, `ExpertBankPlan::host_ceiling`) the room host RAM holds beside
    /// the load's charge at the tier's floor
    /// (`room`'s [`SettleRoom::host_left`]: the load's held reading, the
    /// assessment's stable fit); none past its floor beside a bank
    /// of every expert, which misses nothing. The tier's
    /// size is this load-time decision. A tier of every expert is read in at
    /// load behind every step's reads (`Prefetch::cover`); a smaller one
    /// starts empty and fills by use (file misses, the hints' reads and a
    /// prompt's seeds land into it).
    ///
    /// `charge` is the draft's, which holds the tier at its floor, as the
    /// bank commits it at load: a size's charge is it with the tier's growth
    /// past the floor in host storage beside it, the one term the size
    /// moves.
    ///
    /// Every file miss lands in a tier record, so the tier's floor, its
    /// landing reserve (`ExpertBankPlan::host_records` at no host slot: a
    /// request's misses and the hints' records, every staging record's
    /// landing at once), is what makes a step live: a reading that admits
    /// not even the floor fails with a typed `HostStaging` capacity shortfall,
    /// never as an unsupported model.
    fn with_host_tier(
        mut self,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Result<Result<Self, crate::CapacityError>, PlanError> {
        if self.device.host != Some(HostTier::Linked) {
            return Ok(Ok(self));
        }
        let Some(ceiling) = self.bank().host_ceiling().filter(|&ceiling| ceiling > 0 && !self.bank().whole()) else {
            return Ok(Ok(self));
        };
        if let Some((required, available, _)) = budget.host_shortfall(&self, charge, 0)? {
            return Ok(Err(crate::CapacityError::new(
                crate::ResourceKind::HostStaging,
                required,
                available,
            )));
        }
        let bank = self.bank();
        let host_charge = |slots: u64| bank.host_charge(slots).map_err(PlanError::ResourcePlanning);
        let prefill_host = bank.prefill_idle_host_bytes;
        let left = |slots: u64| -> Result<i64, PlanError> {
            let growth = bank
                .host_cache(slots)
                .map_err(PlanError::ResourcePlanning)?
                .saturating_add(prefill_host);
            budget.host_left(&self, charge, growth)
        };
        // The most host memory admits.
        let points = rising(0, ceiling, &host_charge)?;
        let mut most = points[0];
        for &host in &points {
            if left(host)? < 0 {
                break;
            }
            most = host;
        }
        self.bank_mut().host_slots = most;
        Ok(Ok(self))
    }

    /// Clone only the draft's `ExpertBankPlan` resized to `slots` (preserving
    /// its unallocated-KV device-capacity `ceiling`) at `PassLaunches::FLOOR`
    /// and size its linked host tier against `budget` beside `charge`, without
    /// cloning `ModelLoadPlan` or `ProgramPlan`.
    pub(crate) fn bank_at_slots_with_host_tier(
        &self,
        slots: u64,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Result<Result<super::ExpertBankPlan, crate::CapacityError>, PlanError> {
        let mut bank = self.bank().clone();
        if slots < bank.floor() || slots > bank.max_slots() {
            return Err(PlanError::Topology(
                "an expert bank holds from its floor to its ceiling, at most every expert of each layer",
            ));
        }
        bank.slots = slots;
        bank.ceiling = bank.ceiling.max(slots).min(bank.max_slots());
        bank.resident = bank.whole_at(slots);
        bank.pass = PassLaunches::FLOOR;
        if self.device.host != Some(HostTier::Linked) {
            return Ok(Ok(bank));
        }
        let Some(ceiling) = bank.host_ceiling().filter(|&ceiling| ceiling > 0 && !bank.whole()) else {
            return Ok(Ok(bank));
        };
        if let Some((required, available, _)) = budget.host_shortfall(self, charge, 0)? {
            return Ok(Err(crate::CapacityError::new(
                crate::ResourceKind::HostStaging,
                required,
                available,
            )));
        }
        let host_charge = |host_slots: u64| bank.host_charge(host_slots).map_err(PlanError::ResourcePlanning);
        let left = |host_slots: u64| -> Result<i64, PlanError> {
            let growth = bank.host_cache(host_slots).map_err(PlanError::ResourcePlanning)?;
            budget.host_left(self, charge, growth)
        };
        let points = rising(0, ceiling, &host_charge)?;
        let mut most = points[0];
        for &host in &points {
            if left(host)? < 0 {
                break;
            }
            most = host;
        }
        bank.host_slots = most;
        Ok(Ok(bank))
    }

    /// The host RAM `charge`, the draft's with its tier at its floor, leaves
    /// in `budget` beside a tier of `slots`: negative where it does not fit.
    fn host_left(&self, charge: &AssessmentMemoryCharge, budget: &super::MemoryBudget, slots: u64) -> Result<i64, PlanError> {
        let growth = self.bank().host_cache(slots).map_err(PlanError::ResourcePlanning)?;
        budget.host_left(self, charge, growth)
    }

    /// Whether host memory fails to admit even the linked host tier's landing
    /// reserve beside `charge` (its tier at its floor): returns a typed
    /// `NoBank::Short` on `ResourceKind::HostStaging` rather than
    /// `UnstreamedExperts::Untiered`, since the device supports a host tier
    /// and is simply short of host RAM.
    fn host_short(&self, charge: &AssessmentMemoryCharge, budget: &super::MemoryBudget) -> Result<Option<NoBank>, PlanError> {
        let tiered = self.bank().host_ceiling().is_some_and(|ceiling| ceiling > 0) && !self.bank().whole();
        if self.device.host != Some(HostTier::Linked) || !tiered {
            return Ok(None);
        }
        Ok(budget.host_shortfall(self, charge, 0)?.map(|(required, available, deficit_bytes)| NoBank::Short {
            resource: crate::ResourceKind::HostStaging,
            deficit_bytes,
            required,
            available,
            single_allocation: false,
        }))
    }

    /// The draft's expert bank, which a streamed plan holds.
    fn bank_mut(&mut self) -> &mut super::ExpertBankPlan {
        self.load.bank.as_mut().expect("a streamed plan holds its bank")
    }

    /// The draft of an elastic load as its assessment plans it, in the
    /// stable fit's room ([`StableRoom`]), with its charge: its experts
    /// placed whole where they fit ([`Self::placed`]), else streamed at the
    /// pass the plan's `prices` settle ([`Unplaced::streamed`]). A load no
    /// plan holds is refused with why.
    pub fn with_bank<C: HeldCharge>(
        self,
        definition: &ModelDefinition,
        bound: Option<WeightBound>,
        prices: &Priced<super::PlanPrices>,
    ) -> Result<ChargedDraft<C>, PlanError> {
        let budget = super::MemoryBudget::of_stable(&self.device)?;
        match self.placed(definition, bound, prices, &budget)? {
            Placed::Whole(whole) => Ok(whole),
            Placed::Short(short) => short.streamed(definition, prices, &budget),
        }
    }

    /// A load's first stage, its placement: its experts whole, in a whole
    /// bank or as their own allocations, wherever `budget` holds them under
    /// the load's own `bound` ([`Self::place`]), decided from memory alone;
    /// or what streaming them starts from ([`Unplaced`]). The figures it
    /// decided on are reported (`the load's experts are placed`).
    pub fn placed<C: HeldCharge>(
        self,
        definition: &ModelDefinition,
        bound: Option<WeightBound>,
        prices: &Priced<super::PlanPrices>,
        budget: &super::MemoryBudget,
    ) -> Result<Placed<C>, PlanError> {
        let mut held = HeldCharges::default();
        let capacity = budget.capacity();
        let held_bound = HeldBound::of(bound, capacity);
        let Placement { figures, outcome } = self.place(definition, held_bound, prices, &mut held, budget, &mut load_confirm(budget))?;
        figures.report();
        Ok(match outcome {
            Placing::Whole { draft, charge, found: () } => Placed::Whole(ChargedDraft { draft, charge }),
            Placing::Short { ceiling, short } => Placed::Short(Unplaced { draft: self, ceiling, bound, held, short }),
            Placing::None(no) => return Err(refusal(no)),
        })
    }

    /// A load's experts streamed, whatever whole form `budget` holds them
    /// in: what a `PlanForm::Streamed` load streams from ([`Unplaced::streamed`]).
    /// A load whose experts cannot stream is refused with why.
    pub fn streaming<C: HeldCharge>(
        self,
        definition: &ModelDefinition,
        bound: Option<WeightBound>,
        budget: &super::MemoryBudget,
    ) -> Result<Unplaced<C>, PlanError> {
        let draft = self.with_streamed_embedding(definition)?.unwrap_or(self);
        let capacity = budget.capacity();
        match draft.bank_ceiling(definition, HeldBound::of(bound, capacity), None)? {
            Ok(ceiling) => Ok(Unplaced { draft, ceiling, bound, held: HeldCharges::default(), short: None }),
            Err(no) => Err(refusal(no)),
        }
    }

    /// How a load holds its experts under `bound` ([`HeldBound`]), the one
    /// decision a load and its assessment share, in two stages: placed
    /// whole where `budget` holds them so ([`Self::place`]), from memory
    /// alone; else streamed, in the bank and host tier `budget` holds beside
    /// the plan's mandatory part, its arena among it, at the pass `prices`
    /// settle ([`Self::streamed_in`]). Each way of holding the
    /// experts is charged once ([`HeldCharges`]), and each plan confirmed by
    /// `confirm`, which judges a plan by its charge, giving what it found or
    /// the bytes the plan is short. The draft held comes with the charge it
    /// admitted.
    pub fn with_held_experts<T, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        prices: &Priced<super::PlanPrices>,
        budget: &super::MemoryBudget,
        mut confirm: impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(ChargedDraft, T), NoBank>, E> {
        let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
        let ceiling = match self.place(definition, bound, prices, &mut held, budget, &mut confirm)?.outcome {
            Placing::Whole { draft, charge, found } => return Ok(Ok((ChargedDraft { draft, charge }, found))),
            Placing::Short { ceiling, .. } => ceiling,
            Placing::None(no) => return Ok(Err(no)),
        };
        Ok(self.streamed_in(ceiling, bound, definition, prices, &mut held, budget, &mut confirm)?
            .map(|(draft, charge, found)| (ChargedDraft { draft, charge }, found)))
    }

    fn place<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Placement<C, T>, E> {
        let mut figures = PlacementFigures { pricing: self.device.graph_pricing, form: None, bank: None, resident: None };
        let placed = |figures, outcome| Ok(Placement { figures, outcome });
        let ceiling = match self.bank_ceiling(definition, bound, Some(prices))? {
            Ok(ceiling) => ceiling,
            Err(NoBank::Unstreamed(reason)) => {
                let mut outcome = self.place_whole_resident(definition, bound, held, budget, confirm, &mut figures, &reason)?;
                let split_host = matches!(self.device.host, Some(HostTier::Linked));
                let whole_weight_floor = self
                    .load
                    .target_and_head_device_weight_bytes(split_host)
                    .map_err(PlanError::ResourcePlanning)?;
                let embed_reclaim = self.load.streamed_embedding_reclaim_bytes();
                let max_room = budget.device.available.max(budget.capacity());
                for step in self.relaxation_ladder(RelaxationStage::WholeUnstreamed, self.bank_decode_rows()) {
                    let short_single = match &outcome {
                        Ok(_) => break,
                        Err(NoBank::Short { single_allocation, .. }) => *single_allocation,
                        Err(_) => break,
                    };
                    match step {
                        RelaxationStep::PrefillRows { single_allocation_only: true, .. }
                            if !short_single =>
                        {
                            continue;
                        }
                        RelaxationStep::StreamedEmbedding => {
                            if whole_weight_floor.saturating_sub(embed_reclaim) > max_room {
                                continue;
                            }
                            if let Some(streamed) = self.apply_relaxation(step, definition)? {
                                let retry = streamed.place(definition, bound, prices, held, budget, confirm)?;
                                if matches!(retry.outcome, Placing::Whole { .. }) {
                                    return Ok(retry);
                                }
                            }
                            continue;
                        }
                        _ => {
                            if whole_weight_floor > max_room {
                                continue;
                            }
                        }
                    }
                    let Some(stepped) = self.apply_relaxation(step, definition)? else {
                        continue;
                    };
                    match stepped.place_whole_resident(definition, bound, held, budget, confirm, &mut figures, &reason)? {
                        Ok(found) => {
                            outcome = Ok(found);
                            break;
                        }
                        Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                            if let Err(NoBank::Short { deficit_bytes: least, .. }) = &outcome {
                                if deficit_bytes < *least {
                                    outcome = Err(short);
                                }
                            }
                        }
                        Err(_) => {}
                    }
                }
                return match outcome {
                    Ok((draft, charge, found)) => placed(figures, Placing::Whole { draft, charge, found }),
                    Err(no) => placed(figures, Placing::None(no)),
                };
            }
            Err(no @ NoBank::Bound { .. }) => {
                if let Some(streamed) = self.with_streamed_embedding(definition)? {
                    return streamed.place(definition, bound, prices, held, budget, confirm);
                }
                return placed(figures, Placing::None(no));
            }
            Err(no) => return placed(figures, Placing::None(no)),
        };
        if self.load.bank.as_ref().is_some_and(|bank| !bank.reaches_whole()) {
            return placed(figures, Placing::Short { ceiling, short: None });
        }
        let whole_budget = budget.for_streamable_whole();
        let mut last_short = match self.try_place_whole_streamable(
            &ceiling,
            definition,
            bound,
            held,
            &whole_budget,
            confirm,
            &mut figures,
        )? {
            Ok((draft, charge, found)) => return placed(figures, Placing::Whole { draft, charge, found }),
            Err(short) => short,
        };
        let keep_closer = |last: &mut Option<(u64, u64)>, next: Option<(u64, u64)>| {
            if let Some(short) = next {
                if last.is_none_or(|(req, avail)| short.0.saturating_sub(short.1) < req.saturating_sub(avail)) {
                    *last = Some(short);
                }
            }
        };
        let split_host = matches!(self.device.host, Some(HostTier::Linked));
        let whole_weight_floor = if self.load.bank.is_some() {
            self.load
                .clone()
                .unbanked()
                .target_and_head_device_weight_bytes(split_host)
                .map_err(PlanError::ResourcePlanning)?
        } else {
            self.load
                .target_and_head_device_weight_bytes(split_host)
                .map_err(PlanError::ResourcePlanning)?
        };
        let embed_reclaim = self.load.streamed_embedding_reclaim_bytes();
        let max_room = whole_budget.device.available.max(whole_budget.capacity());
        for step in self.relaxation_ladder(RelaxationStage::WholeStreamable, self.bank_decode_rows()) {
            if step == RelaxationStep::StreamedEmbedding {
                if whole_weight_floor.saturating_sub(embed_reclaim) > max_room {
                    continue;
                }
                if let Some(streamed) = self.apply_relaxation(step, definition)? {
                    let retry = streamed.place(definition, bound, prices, held, budget, confirm)?;
                    if matches!(retry.outcome, Placing::Whole { .. }) {
                        return Ok(retry);
                    }
                }
                continue;
            }
            if whole_weight_floor > max_room {
                continue;
            }
            let Some(stepped) = self.apply_relaxation(step, definition)? else {
                continue;
            };
            let stepped_ceiling = match step {
                RelaxationStep::DraftingSlots(slots) => BankCeiling {
                    whole: ceiling.whole.with_drafting_slots_cap(slots),
                    ceiling: ceiling.ceiling,
                    places: ceiling.places,
                },
                RelaxationStep::PrefillRows { rows, cap_drafting_slots_to_one, .. } => {
                    let base_whole = if cap_drafting_slots_to_one {
                        ceiling.whole.with_drafting_slots_cap(1)
                    } else {
                        ceiling.whole.clone()
                    };
                    let places = prompt_places_at(stepped.policy.limits, definition.decoder.context_limit).max(1);
                    let stepped_whole = base_whole.with_prefill_rows_cap(rows).with_chain(places)?;
                    BankCeiling {
                        whole: stepped_whole,
                        ceiling: ceiling.ceiling,
                        places: NonZeroUsize::new(usize::try_from(places).unwrap_or(usize::MAX))
                            .map_or(ceiling.places, PassLaunches::new),
                    }
                }
                RelaxationStep::DecodeRows(_) | RelaxationStep::StreamedEmbedding => unreachable!(),
            };
            let mut stepped_figures = PlacementFigures {
                pricing: self.device.graph_pricing,
                form: None,
                bank: None,
                resident: None,
            };
            match stepped.try_place_whole_streamable(
                &stepped_ceiling,
                definition,
                bound,
                held,
                &whole_budget,
                confirm,
                &mut stepped_figures,
            )? {
                Ok((draft, charge, found)) => {
                    return placed(stepped_figures, Placing::Whole { draft, charge, found });
                }
                Err(short) => keep_closer(&mut last_short, short),
            }
        }
        placed(figures, Placing::Short { ceiling, short: last_short })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_place_whole_streamable<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: &BankCeiling,
        definition: &ModelDefinition,
        bound: HeldBound,
        held: &mut HeldCharges<C>,
        whole_budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
        figures: &mut PlacementFigures,
    ) -> Result<Result<(Self, C, T), Option<(u64, u64)>>, E> {
        let mut last_short = None;
        let experts = ceiling.whole.bank().max_slots();
        let whole_cap = self.whole_pass_cap(definition)?;
        if ceiling.whole.bank().whole_at(ceiling.ceiling) {
            let mut fitting = Vec::new();
            for pass in super::pass_ladder(ceiling.places.min(whole_cap)) {
                let draft = ceiling.whole.resized(experts, experts, pass)?;
                let charge = held.charge(definition, &draft, whole_budget)?;
                let fit = whole_budget.fit_whole(&draft, charge.charge())?;
                figures.bank = Some(Need { fit: Some(fit), terms: NeedTerms::of(&draft, charge.charge())? });
                if fit.short.is_some() {
                    last_short = Some((fit.limiting_required, fit.limiting_available));
                    break;
                }
                fitting.push((draft, charge, fit));
            }
            for (draft, charge, fit) in fitting.into_iter().rev() {
                match confirm(&draft, charge.charge())? {
                    Ok(found) => {
                        debug_assert!(draft.bank().whole());
                        figures.form = Some(WholeForm::Bank);
                        return Ok(Ok((draft, charge, found)));
                    }
                    Err(_) => {
                        last_short = Some((fit.limiting_required, fit.limiting_available));
                    }
                }
            }
        }
        // Inelastic `WholeForm::Resident` holds zero elastic expert-bank cache
        // (`dev_bank_cache == 0`). When a streamable MoE falls back here after
        // elastic `WholeForm::Bank` missed (or was ineligible), require the
        // inelastic operating cushion (`for_streamable_resident()`) with no
        // startup-only fallback so tight loads choose elastic
        // `PlanForm::Streamed` instead of crashing with `FloorShort` on
        // Request 1 at the first OS RAM jitter or `dev_guarantee` rise.
        let resident_budget = whole_budget.for_streamable_resident();
        for places in self.whole_chains(definition, bound)?.into_iter().flatten() {
            let resident = self.held_whole_at(definition, places)?;
            let charge = held.charge(definition, &resident, &resident_budget)?;
            let fit = resident_budget.fit_whole_resident(&resident, charge.charge(), places)?;
            figures.resident = Some(Need { fit: Some(fit), terms: NeedTerms::of(&resident, charge.charge())? });
            if fit.short.is_some() {
                last_short = Some((fit.limiting_required, fit.limiting_available));
            } else {
                match confirm(&resident, charge.charge())? {
                    Ok(found) => {
                        figures.form = Some(WholeForm::Resident);
                        return Ok(Ok((resident, charge, found)));
                    }
                    Err(_) => {
                        last_short = Some((fit.limiting_required, fit.limiting_available));
                    }
                }
            }
        }
        Ok(Err(last_short))
    }

    /// The second stage, for experts no whole plan holds: the bank the room
    /// holds beside the arena from `ceiling`, at the pass `prices` settle
    /// ([`Self::settle_bank`]), with the free records its model store's
    /// path needs at the slots it settles at ([`Self::with_paths`]), and
    /// its host tier ([`Self::with_host_tier`]),
    /// whose size leaves the charge as it is: the charge holds the tier at
    /// its floor. Experts the host cannot stream beside their tier are held
    /// as their own allocations within `bound`, whether the device holds
    /// them `confirm`'s, as experts that cannot stream are
    /// ([`Self::place`]).
    fn streamed_in<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        // Once experts stream from storage, reclaim any untied target
        // embedding opportunistically held whole on Metal (`Layout::Rows32`):
        // keeping a ~500 MB embedding table whole steals resident expert slots
        // (~7 slots on Qwen4-35B-A3B), costing far more in expert SSD misses
        // than streaming the embedding costs under Metal's host-held `HoldQueue`.
        if let Some(streamed) = self.with_streamed_embedding(definition)? {
            let streamed_ceiling = match streamed.bank_ceiling(definition, bound, Some(prices))? {
                Ok(c) => c,
                Err(no) => return Ok(Err(no)),
            };
            return streamed.streamed_in(streamed_ceiling, bound, definition, prices, held, budget, confirm);
        }
        // `AdaptiveWidened` extends linear verify capacity (e.g. `M = 16` for
        // zero-cost PLD leaf-grafting) for resident/whole-bank loads where
        // wider verify rows carry zero streaming tax. Once experts stream from
        // storage (`streamed_in`), widening `decode_rows` past `proposals + 1`
        // doubles conveyor/staging VRAM (stealing resident expert slots) and
        // multiplies distinct SSD misses per verify pass, so collapse back to
        // the drafter's native width before settling the streamed bank.
        if let crate::PlannedMethod::DFlash {
            proposals,
            widths: crate::DraftWidths::AdaptiveWidened { .. },
        } = self.policy.method
        {
            let native_rows = u64::from(proposals).saturating_add(1);
            if ceiling.whole.bank().decode_rows() > native_rows {
                let narrowed = self.with_decode_rows_cap(native_rows);
                let narrow_ceiling = match narrowed.bank_ceiling_at(native_rows, definition, bound, Some(prices))? {
                    Ok(c) => c,
                    Err(no) => return Ok(Err(no)),
                };
                return narrowed.streamed_in(narrow_ceiling, bound, definition, prices, held, budget, confirm);
            }
        }
        // On a streamed MoE bank, target verify launches are bounded by
        // `decode_rows` (`<= VERIFY_ROWS = 16`). Keeping `max_drafting_slots`
        // at 16–32 for any drafter (DFlash/DSpark or chained MTP) inflates the
        // shared readout workspace (`slots * proposals * vocab`) and sealed
        // drafter graphs (up to 531 MB of host/UMA heap on MTP) for concurrent
        // draft batches that a streamed bank can never verify at once. Cap to
        // `STREAMED_BLOCK_DRAFTING_SLOTS_CAP` while preserving full proposal width.
        if self.policy.method.drafts()
            && self.policy.limits.max_drafting_slots > STREAMED_BLOCK_DRAFTING_SLOTS_CAP
        {
            let capped = self.with_drafting_slots_cap(STREAMED_BLOCK_DRAFTING_SLOTS_CAP);
            let capped_ceiling = BankCeiling {
                whole: ceiling.whole.with_drafting_slots_cap(STREAMED_BLOCK_DRAFTING_SLOTS_CAP),
                ceiling: ceiling.ceiling,
                places: ceiling.places,
            };
            return capped.streamed_in(capped_ceiling, bound, definition, prices, held, budget, confirm);
        }
        let (ceiling, settled) = match self.with_paths(ceiling, bound, definition, prices, held, budget, confirm)? {
            Ok(settled) => settled,
            Err(no) => return Ok(Err(no)),
        };
        let fallback_err = match settled {
            Ok((draft, charge, found)) => match draft.with_host_tier(charge.charge(), budget)? {
                Ok(draft) => return Ok(Ok((draft, charge, found))),
                Err(short) => {
                    let deficit_bytes = NonZeroU64::new(short.lacks())
                        .expect("invariant violated: host-tier shortfall has zero deficit");
                    NoBank::Short {
                        resource: short.resource,
                        deficit_bytes,
                        required: short.required,
                        available: short.available,
                        single_allocation: false,
                    }
                }
            },
            Err(err @ NoBank::Unstreamed(_)) => err,
            Err(no) => return Ok(Err(no)),
        };
        let Some(chains) = ceiling.whole.whole_chains(definition, bound)? else {
            return Ok(Err(fallback_err));
        };
        for places in chains {
            let resident = ceiling.whole.held_whole_at(definition, places)?;
            let charge = held.charge(definition, &resident, budget)?;
            if let Ok(found) = confirm(&resident, charge.charge())? {
                return Ok(Ok((resident, charge, found)));
            }
        }
        Ok(Err(fallback_err))
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn with_paths<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        mut ceiling: BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(BankCeiling, Result<(Self, C, T), NoBank>), NoBank>, E> {
        let mut bank_prices = super::prices::measured(match prices {
            Priced::Measured(prices) => prices.of_bank(&ceiling.whole, definition)?,
            Priced::Pending(reason) => Priced::Pending(reason.clone()),
            Priced::Unavailable(reason) => Priced::Unavailable(reason.clone()),
        })?;
        if ceiling.whole.bank().paths == super::BankPaths::Unpriced {
            let places = ceiling.places;
            // Re-run `bank_ceiling` under `Some(prices)` — the single owner of
            // `with_bank_residency`, `window_ladder` stepdown, and `decode_rows`
            // fallback — so priced staging/reserve bytes that push the unpriced
            // window's floor past `bound` step down `window_slots` cleanly
            // instead of refusing a feasible `WeightBound`.
            ceiling = match self.bank_ceiling(definition, bound, Some(prices))? {
                Ok(mut priced) => {
                    priced.places = priced.places.min(places);
                    priced
                }
                Err(no) => return Ok(Err(no)),
            };
            bank_prices = super::prices::measured(match prices {
                Priced::Measured(prices) => prices.of_bank(&ceiling.whole, definition)?,
                Priced::Pending(reason) => Priced::Pending(reason.clone()),
                Priced::Unavailable(reason) => Priced::Unavailable(reason.clone()),
            })?;
        }
        let initial = bank_paths(&bank_prices, ceiling.whole.bank(), ceiling.ceiling)?;
        let base_whole = ceiling.whole.clone();
        let base_slots = ceiling.ceiling;
        let mut current_places = ceiling.places;
        loop {
            ceiling.places = current_places;
            let mut max_pass: Option<PassLaunches> = None;
            let (settled_paths, outcome, settles) = settle_bank_paths::<_, E>(initial, |paths| {
                if ceiling.whole.bank().paths != paths {
                    let whole = ceiling.whole.clone();
                    match self.rebuilt_from(&whole, definition, bound, CeilingPaths::Fixed, |load| {
                        load.with_bank_paths(paths)
                    })? {
                        Ok(mut rebuilt) => {
                            rebuilt.places = rebuilt.places.min(current_places);
                            ceiling = rebuilt;
                        }
                        Err(no) => return Ok((Err(no), None)),
                    }
                }
                let settled = self.settled_in(&ceiling, bound, definition, prices, held, budget, confirm)?;
                let next = match &settled {
                    Ok((draft, ..)) => {
                        let pass = draft.bank().pass;
                        max_pass = Some(max_pass.map_or(pass, |prev| prev.max(pass)));
                        Some(bank_paths(&bank_prices, draft.bank(), draft.bank().slots)?)
                    }
                    Err(_) => None,
                };
                Ok((Ok(settled), next))
            })?;
            let short = matches!(
                &outcome,
                Err(NoBank::Short { .. }) | Ok(Err(NoBank::Short { .. }))
            );
            if short {
                if let Some(tried) = max_pass.filter(|&tried| tried > PassLaunches::FLOOR) {
                    if let Some(smaller) = super::pass_ladder(current_places)
                        .into_iter()
                        .take_while(|&p| p < tried)
                        .last()
                    {
                        tracing::info!(
                            tried = tried.get(),
                            next_max_pass = smaller.get(),
                            settles,
                            "backing off bank pass after path settlement shortfall"
                        );
                        current_places = smaller;
                        ceiling = BankCeiling {
                            whole: base_whole.clone(),
                            ceiling: base_slots,
                            places: current_places,
                        };
                        continue;
                    }
                }
            }
            match outcome {
                Err(no) => return Ok(Err(no)),
                Ok(settled) => {
                    if let Ok((draft, ..)) = &settled {
                        let records = settled_paths.records();
                        tracing::info!(
                            slots = draft.bank().slots,
                            ahead = records.ahead,
                            reserve = records.reserve,
                            conveyor = draft.bank().conveyor_records(),
                            settles,
                            pass = draft.bank().pass.get(),
                            direct_prefill_once = draft.bank().direct_prefill_once,
                            pass_chunk_div = draft.bank().pass_chunk_div,
                            pass_experts_shared = draft.bank().pass_experts_shared,
                            "the bank's path records are settled"
                        );
                    }
                    return Ok(Ok((ceiling, settled)));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_with_ladder<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: &BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let mut settled = Self::settle_bank(ceiling, bound, definition, prices, held, budget, confirm)?;
        if matches!(settled, Err(NoBank::Short { .. })) {
            for &w in &ceiling.whole.bank().window_ladder()[1..] {
                let candidate = match self.with_window(&ceiling.whole, definition, bound, w, CeilingPaths::Fixed)? {
                    Ok(mut c) => {
                        c.places = c.places.min(ceiling.places);
                        Self::settle_bank(&c, bound, definition, prices, held, budget, confirm)?
                    }
                    Err(no) => Err(no),
                };
                match candidate {
                    Ok(found) => {
                        settled = Ok(found);
                        break;
                    }
                    Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                        if let Err(NoBank::Short { deficit_bytes: least, .. }) = &settled {
                            if deficit_bytes < *least {
                                settled = Err(short);
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        Ok(settled)
    }

    #[allow(clippy::too_many_arguments)]
    fn place_whole_resident<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
        figures: &mut PlacementFigures,
        reason: &UnstreamedExperts,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let Some(chains) = self.whole_chains(definition, bound)? else {
            return Ok(Err(NoBank::Unstreamed(reason.clone())));
        };
        // The longest tile-saturated chain the budget holds, each as `confirm` decides it.
        // When live headroom sits below structural capacity (e.g. an idle
        // 16 GB Mac whose OS leaves 8.9-10.7 GB below Metal's working set),
        // elastic KV history is allocated on demand after load: if no chain
        // holds full-context KV upfront, admit the longest chain whose full
        // workload fits structural capacity and whose actual startup demand
        // (`fit_startup`) fits live headroom.
        let mut last_short = None;
        let mut startup_fallback: Option<Box<(Self, C, super::WholeFit)>> = None;
        for places in chains {
            let resident = self.held_whole_at(definition, places)?;
            let charge = held.charge(definition, &resident, budget)?;
            let fit = budget.fit_whole_resident(&resident, charge.charge(), places)?;
            figures.resident = Some(Need { fit: Some(fit), terms: NeedTerms::of(&resident, charge.charge())? });
            if let Some(deficit_bytes) = fit.short {
                if budget.live_below_capacity()
                    && budget.fits_resident_capacity(&resident, charge.charge(), places)?
                {
                    let startup_fit = budget.fit_startup(&resident, charge.charge())?;
                    if let Some(startup_deficit) = startup_fit.short {
                        last_short = Some(NoBank::Short {
                            resource: limiting_resource(startup_fit.limiting),
                            deficit_bytes: startup_deficit,
                            required: startup_fit.limiting_required,
                            available: startup_fit.limiting_available,
                            single_allocation: startup_fit.single_allocation_short,
                        });
                    } else if startup_fallback.is_none() {
                        startup_fallback = Some(Box::new((resident, charge, startup_fit)));
                    }
                } else {
                    last_short = Some(NoBank::Short {
                        resource: limiting_resource(fit.limiting),
                        deficit_bytes,
                        required: fit.limiting_required,
                        available: fit.limiting_available,
                        single_allocation: fit.single_allocation_short,
                    });
                }
            } else {
                match confirm(&resident, charge.charge())? {
                    Ok(found) => {
                        figures.form = Some(WholeForm::Resident);
                        return Ok(Ok((resident, charge, found)));
                    }
                    Err(deficit_bytes) => {
                        last_short = Some(NoBank::Short {
                            resource: limiting_resource(fit.limiting),
                            deficit_bytes,
                            required: fit.limiting_required,
                            available: fit.limiting_available,
                            single_allocation: false,
                        });
                    }
                }
            }
        }
        if let Some(fallback) = startup_fallback {
            let (resident, charge, fit) = *fallback;
            figures.resident = Some(Need { fit: Some(fit), terms: NeedTerms::of(&resident, charge.charge())? });
            match confirm(&resident, charge.charge())? {
                Ok(found) => {
                    figures.form = Some(WholeForm::Resident);
                    return Ok(Ok((resident, charge, found)));
                }
                Err(deficit_bytes) => {
                    last_short = Some(NoBank::Short {
                        resource: limiting_resource(fit.limiting),
                        deficit_bytes,
                        required: fit.limiting_required,
                        available: fit.limiting_available,
                        single_allocation: false,
                    });
                }
            }
        }
        Ok(Err(last_short.unwrap_or_else(|| NoBank::Unstreamed(reason.clone()))))
    }

    #[allow(clippy::too_many_arguments)]
    fn settled_in<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: &BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let mut settled = self.settle_with_ladder(ceiling, bound, definition, prices, held, budget, confirm)?;
        for step in self.relaxation_ladder(RelaxationStage::StreamedBank, ceiling.whole.bank().decode_rows()) {
            let short_single = match &settled {
                Ok(_) => break,
                Err(NoBank::Short { single_allocation, .. }) => *single_allocation,
                Err(_) => break,
            };
            if matches!(step, RelaxationStep::PrefillRows { single_allocation_only: true, .. }) && !short_single {
                continue;
            }
            if step == RelaxationStep::StreamedEmbedding {
                // `streamed_in` already re-streamed untied embeddings before `settled_in`.
                continue;
            }
            let Some(stepped) = self.apply_relaxation(step, definition)? else {
                continue;
            };
            let stepped_ceiling = match step {
                RelaxationStep::DraftingSlots(slots) => BankCeiling {
                    whole: ceiling.whole.with_drafting_slots_cap(slots),
                    ceiling: ceiling.ceiling,
                    places: ceiling.places,
                },
                RelaxationStep::PrefillRows { rows, .. } => {
                    let places = prompt_places_at(stepped.policy.limits, definition.decoder.context_limit).max(1);
                    let whole = ceiling.whole.with_prefill_rows_cap(rows).with_chain(places)?;
                    BankCeiling {
                        whole,
                        ceiling: ceiling.ceiling,
                        places: NonZeroUsize::new(usize::try_from(places).unwrap_or(usize::MAX))
                            .map_or(ceiling.places, PassLaunches::new),
                    }
                }
                RelaxationStep::DecodeRows(rows) => {
                    let Ok(mut c) = stepped.bank_ceiling_at(rows, definition, bound, Some(prices))? else {
                        continue;
                    };
                    c.places = c.places.min(ceiling.places);
                    c
                }
                RelaxationStep::StreamedEmbedding => unreachable!(),
            };
            match stepped.settle_with_ladder(&stepped_ceiling, bound, definition, prices, held, budget, confirm)? {
                Ok(found) => {
                    settled = Ok(found);
                    break;
                }
                Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                    if let Err(NoBank::Short { deficit_bytes: least, .. }) = &settled {
                        if deficit_bytes < *least {
                            settled = Err(short);
                        }
                    }
                }
                Err(_) => {}
            }
        }
        Ok(settled)
    }

    /// Single-owner declarative memory relaxation ladder shared by placement
    /// (`place`, `settled_in`) and assessment (`FloorForms`,
    /// `assess_execution_fit_with_priced_bank`).
    pub(crate) fn relaxation_ladder(
        &self,
        stage: RelaxationStage,
        current_decode_rows: u64,
    ) -> Vec<RelaxationStep> {
        let mut steps = Vec::new();
        let drafts = self.policy.method.drafts();
        let max_drafting_slots = self.policy.limits.max_drafting_slots;
        let max_prefill_rows = self.policy.limits.max_prefill_rows;
        match stage {
            RelaxationStage::WholeUnstreamed => {
                if drafts && max_drafting_slots > 1 {
                    for slots in drafting_slots_ladder(max_drafting_slots) {
                        steps.push(RelaxationStep::DraftingSlots(slots));
                    }
                }
                if max_prefill_rows > magnitude_kernels::constants::VERIFY_ROWS as usize {
                    for rows in prefill_rows_ladder(max_prefill_rows) {
                        steps.push(RelaxationStep::PrefillRows {
                            rows,
                            cap_drafting_slots_to_one: false,
                            single_allocation_only: true,
                        });
                    }
                }
                if current_decode_rows > 8 {
                    steps.push(RelaxationStep::DecodeRows(8));
                }
                if self.load.has_streamed_embedding_fallback() {
                    steps.push(RelaxationStep::StreamedEmbedding);
                }
            }
            RelaxationStage::WholeStreamable => {
                if drafts && max_drafting_slots > 1 {
                    for slots in drafting_slots_ladder(max_drafting_slots) {
                        steps.push(RelaxationStep::DraftingSlots(slots));
                    }
                }
                if max_prefill_rows > WHOLE_PREFILL_ROWS_FLOOR {
                    let cap_drafting = drafts && max_drafting_slots > 1;
                    for rows in prefill_rows_ladder(max_prefill_rows)
                        .into_iter()
                        .filter(|&rows| rows >= WHOLE_PREFILL_ROWS_FLOOR)
                    {
                        steps.push(RelaxationStep::PrefillRows {
                            rows,
                            cap_drafting_slots_to_one: cap_drafting,
                            single_allocation_only: false,
                        });
                    }
                }
                if self.load.has_streamed_embedding_fallback() {
                    steps.push(RelaxationStep::StreamedEmbedding);
                }
            }
            RelaxationStage::StreamedBank => {
                if drafts && max_drafting_slots > 1 {
                    for slots in drafting_slots_ladder(max_drafting_slots) {
                        steps.push(RelaxationStep::DraftingSlots(slots));
                    }
                }
                if max_prefill_rows > magnitude_kernels::constants::VERIFY_ROWS as usize {
                    for rows in prefill_rows_ladder(max_prefill_rows) {
                        steps.push(RelaxationStep::PrefillRows {
                            rows,
                            cap_drafting_slots_to_one: false,
                            single_allocation_only: true,
                        });
                    }
                }
                if current_decode_rows > 8 {
                    steps.push(RelaxationStep::DecodeRows(8));
                }
                if self.load.has_streamed_embedding_fallback() {
                    steps.push(RelaxationStep::StreamedEmbedding);
                }
            }
        }
        steps
    }

    /// Apply one [`RelaxationStep`] from [`Self::relaxation_ladder`] to this
    /// draft, returning `Ok(None)` when the step is a no-op (e.g. no streamed
    /// embedding fallback).
    pub(crate) fn apply_relaxation(
        &self,
        step: RelaxationStep,
        definition: &ModelDefinition,
    ) -> Result<Option<Self>, PlanError> {
        match step {
            RelaxationStep::DraftingSlots(slots) => Ok(Some(self.with_drafting_slots_cap(slots))),
            RelaxationStep::PrefillRows { rows, cap_drafting_slots_to_one, .. } => {
                let base = if cap_drafting_slots_to_one {
                    self.with_drafting_slots_cap(1)
                } else {
                    self.clone()
                };
                Ok(Some(base.with_prefill_rows_cap(rows)))
            }
            RelaxationStep::DecodeRows(rows) => Ok(Some(self.with_decode_rows_cap(rows))),
            RelaxationStep::StreamedEmbedding => self.with_streamed_embedding(definition),
        }
    }

    /// Normalize a draft for streamed-bank execution (the exact entry
    /// transformations `streamed_in` runs before `settled_in`: re-streaming an
    /// untied embedding, collapsing `AdaptiveWidened` verify rows to native
    /// `proposals + 1`, and capping `DFlash` `max_drafting_slots` to
    /// [`STREAMED_BLOCK_DRAFTING_SLOTS_CAP`]). Returns `Ok(None)` when none of
    /// those transformations apply.
    pub(crate) fn normalized_for_streamed(
        &self,
        definition: &ModelDefinition,
    ) -> Result<Option<Self>, PlanError> {
        let mut changed = false;
        let mut draft = if let Some(streamed) = self.with_streamed_embedding(definition)? {
            changed = true;
            streamed
        } else {
            self.clone()
        };
        if let crate::PlannedMethod::DFlash {
            proposals,
            widths: crate::DraftWidths::AdaptiveWidened { .. },
        } = draft.policy.method
        {
            let native_rows = u64::from(proposals).saturating_add(1);
            if draft.bank_decode_rows() > native_rows {
                draft = draft.with_decode_rows_cap(native_rows);
                changed = true;
            }
        }
        if draft.policy.method.drafts()
            && draft.policy.limits.max_drafting_slots > STREAMED_BLOCK_DRAFTING_SLOTS_CAP
        {
            draft = draft.with_drafting_slots_cap(STREAMED_BLOCK_DRAFTING_SLOTS_CAP);
            changed = true;
        }
        Ok(changed.then_some(draft))
    }

    /// The structure every plan of the draft's bank is granted from: its
    /// bank built once, of every expert, and its ceiling, the most slots
    /// whose weights the device holds under `bound` (at most a banked
    /// draft's ceiling, which re-planning never raises), where the bank's
    /// curve ends, and its host tier's cap, which only a weight cap sets (at
    /// most a banked draft's, which re-planning never raises either); or
    /// why no bank streams under `bound`. Its floor, its program plan and
    /// everything but its slots and pass are of its structure alone, so each
    /// bank is that one resized ([`Self::resized`]), and its weights at any
    /// slots are that bank's less what its record reservations release
    /// (`ExpertBankPlan::resident_charge`). Its record tensors are reserved
    /// for every expert and commit their slots, each within the device's
    /// single allocation. Its prompt groups chain every chunk of a
    /// whole-context prompt (`with_chain`): a group's places are granted
    /// when it opens.
    /// The widest decode step (rows) this draft's expert bank needs decode
    /// reserves for: `1..=VERIFY_ROWS`, derived from actual decode concurrency
    /// (`conversations` bounded by `max_selected_rows` and `max_launch_slots`)
    /// and the active drafting width so plain decode or narrower drafters never
    /// pay a `VERIFY_ROWS = 16` residency tax.
    pub(crate) fn bank_decode_rows(&self) -> u64 {
        let decode_slots = self
            .policy
            .limits
            .conversations
            .get()
            .min(self.policy.limits.max_selected_rows)
            .min(self.policy.limits.max_launch_slots) as u64;
        let rows = if self.policy.method.drafts() {
            decode_slots
                .min(self.policy.limits.max_drafting_slots as u64)
                .saturating_mul(self.policy.method.draft_rows() as u64 + 1)
                .max(decode_slots)
        } else {
            decode_slots
        };
        rows.clamp(1, magnitude_kernels::constants::VERIFY_ROWS)
    }

    /// Clone this draft with `max_drafting_slots` capped to `max_drafting_slots`
    /// (`1..=self.policy.limits.max_drafting_slots`), preserving full proposal
    /// width while shrinking the drafter's batched readout workspace arena
    /// (`slots * proposals * vocab`) on tight `max_allocation_bytes` devices.
    fn with_drafting_slots_cap(&self, max_drafting_slots: usize) -> Self {
        let mut policy = self.policy.clone();
        policy.limits.max_drafting_slots = policy
            .limits
            .max_drafting_slots
            .min(max_drafting_slots.max(1));
        Self {
            policy,
            ..self.clone()
        }
    }

    /// Clone this draft with `max_prefill_rows` and `max_launch_rows` capped to
    /// `max_prefill_rows` (down to `VERIFY_ROWS`), shrinking the target prefill
    /// workspace arena on devices whose `max_allocation_bytes` cannot hold a
    /// wider prefill class.
    pub(crate) fn with_prefill_rows_cap(&self, max_prefill_rows: usize) -> Self {
        let mut policy = self.policy.clone();
        let floor = magnitude_kernels::constants::VERIFY_ROWS as usize;
        let min_launch = policy.limits.exported_logits_rows.max(floor);
        let cap = max_prefill_rows.clamp(min_launch, policy.limits.max_prefill_rows);
        policy.limits.max_prefill_rows = cap;
        policy.limits.max_launch_rows = policy.limits.max_launch_rows.min(cap).max(min_launch);
        policy.limits.max_launch_slots = policy
            .limits
            .max_launch_slots
            .min(policy.limits.max_launch_rows);
        policy.limits.max_selected_rows = policy
            .limits
            .max_selected_rows
            .min(policy.limits.max_launch_rows);
        policy.limits.max_drafting_slots = policy
            .limits
            .max_drafting_slots
            .min(policy.limits.max_launch_slots);
        Self {
            policy,
            ..self.clone()
        }
    }

    /// Clone this draft with its policy capped so no decode or verify launch
    /// exceeds `decode_rows` rows (used when stepping down from `VERIFY_ROWS`
    /// to fit tight memory budgets).
    fn with_decode_rows_cap(&self, decode_rows: u64) -> Self {
        let mut policy = self.policy.clone();
        let cap = decode_rows.clamp(1, magnitude_kernels::constants::VERIFY_ROWS) as usize;
        policy.method = policy.method.capped_to_decode_rows(decode_rows);
        policy.limits.max_launch_slots = policy.limits.max_launch_slots.min(cap);
        let min_selected = policy.limits.exported_logits_rows.min(policy.limits.max_selected_rows);
        policy.limits.max_selected_rows = policy.limits.max_selected_rows.min(cap).max(min_selected);
        policy.limits.max_drafting_slots = policy.limits.max_drafting_slots.min(policy.limits.max_launch_slots);
        if policy.method.drafts() {
            let rows_per_slot = policy.method.draft_rows() + 1;
            policy.limits.max_drafting_slots = policy.limits.max_drafting_slots.min((cap / rows_per_slot).max(1));
        }
        Self {
            policy,
            ..self.clone()
        }
    }

    fn bank_ceiling(&self, definition: &ModelDefinition, bound: HeldBound, prices: Option<&Priced<super::PlanPrices>>) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let decode_rows = self.bank_decode_rows();
        let res = self.bank_ceiling_at(decode_rows, definition, bound, prices)?;
        if matches!(res, Err(NoBank::Bound { .. } | NoBank::Unstreamed(UnstreamedExperts::Allocation { .. }))) && decode_rows > 8 {
            let stepped = self.with_decode_rows_cap(8);
            if let Ok(found) = stepped.bank_ceiling_at(8, definition, bound, prices)? {
                return Ok(Ok(found));
            }
        }
        Ok(res)
    }

    fn bank_ceiling_at(&self, decode_rows: u64, definition: &ModelDefinition, bound: HeldBound, prices: Option<&Priced<super::PlanPrices>>) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let substrate = match bank_substrate(
            self.device.backend,
            self.device.executor.limits().allocations(),
            self.device.host_tier(),
            self.device.executor.has_side_queue(),
            self.device.executor.is_wddm(),
            definition,
        ) {
            Ok(substrate) => substrate
                .with_site_workers(crate::experts::Machine::site_worker_bound(
                    self.device.topology(),
                    &self.device.executor,
                    None,
                ))
                .with_mapped_bank(
                    self.device
                        .topology()
                        .upload_covers_device_memory(&self.device.executor),
                ),
            Err(error) => return unstreamed(error),
        };
        let places = self.prompt_places(definition);
        let whole = match self
            .load
            .clone()
            .unbanked()
            .with_decode_rows(decode_rows)
            .with_head_steps(self.policy.method.head_steps())
            .with_whole_expert_bank(
            definition,
            None,
            places,
            self.policy.limits.flights(),
            substrate,
        ).and_then(|load| {
            let load = match prices {
                Some(Priced::Measured(prices)) => match load.expert_bank().and_then(|bank| prices.layer_miss_s_per_byte(bank)) {
                    Some(costs) => load.with_bank_residency(&costs)?,
                    None => load,
                },
                _ => load,
            };
            let programs = load.program_plan(definition, self.policy.codec)?;
            self.with_load_and_programs(load, programs).with_chain(places)
        }) {
            Ok(whole) => whole,
            Err(error) => return unstreamed(error),
        };
        let bank_prices = match prices {
            Some(Priced::Measured(prices)) => match prices.of_bank(&whole, definition)? {
                Priced::Measured(bank_prices) => Some(bank_prices),
                Priced::Pending(_) | Priced::Unavailable(_) => None,
            },
            _ => None,
        };
        let mode = bank_prices.as_ref().map_or(CeilingPaths::Fixed, CeilingPaths::Priced);
        let w_hi = self.load.bank.as_ref().map_or(whole.bank().window_slots(), |bank| bank.window_slots());
        let w_lo = whole.bank().round_records();
        let (whole, mut res) = match w_hi == whole.bank().window_slots() {
            true => match self.ceiling_of(whole, definition, bound, places, mode)? {
                Ok(found) => return Ok(Ok(found)),
                Err((whole, no)) => (whole, Err(no)),
            },
            false => {
                let res = self.with_window(&whole, definition, bound, w_hi, mode)?;
                (whole, res)
            }
        };
        if matches!(res, Err(NoBank::Bound { .. } | NoBank::Unstreamed(UnstreamedExperts::Allocation { .. }))) {
            for &w in &window_ladder(w_hi, w_lo)[1..] {
                match self.with_window(&whole, definition, bound, w, mode)? {
                    Ok(found) => {
                        res = Ok(found);
                        break;
                    }
                    Err(next) => res = Err(next),
                }
            }
        }
        Ok(res)
    }

    /// Clone this draft's metadata with a replacement `load` and `programs`,
    /// avoiding cloning and immediately dropping `self.load` and `self.programs`.
    fn with_load_and_programs(&self, load: ModelLoadPlan, programs: ProgramPlan) -> Self {
        Self {
            device: self.device.clone(),
            components: self.components.clone(),
            load: Box::new(load),
            programs: Box::new(programs),
            capabilities: self.capabilities,
            policy: self.policy.clone(),
            forbid_drafter_parking: self.forbid_drafter_parking,
        }
    }

    /// Re-stream the target's untied embedding table when this draft carries a
    /// streamed fallback (opportunistically whole on Metal `Layout::Rows32`),
    /// rebuilding its target program plan to match.
    fn with_streamed_embedding(&self, definition: &ModelDefinition) -> Result<Option<Self>, PlanError> {
        let Some(load) = (*self.load).clone().with_streamed_embedding() else {
            return Ok(None);
        };
        let programs = load.program_plan(definition, self.policy.codec)?;
        Ok(Some(self.with_load_and_programs(load, programs)))
    }

    /// Clone this draft's metadata and programs with a replacement `load`,
    /// avoiding cloning and immediately dropping `self.load`.
    fn with_load(&self, load: ModelLoadPlan) -> Self {
        Self {
            device: self.device.clone(),
            components: self.components.clone(),
            load: Box::new(load),
            programs: self.programs.clone(),
            capabilities: self.capabilities,
            policy: self.policy.clone(),
            forbid_drafter_parking: self.forbid_drafter_parking,
        }
    }

    /// Rebuild `whole` with `window_slots` and compute its [`BankCeiling`]
    /// under `bound`, keeping its target program plan in sync.
    fn with_window(&self, whole: &Self, definition: &ModelDefinition, bound: HeldBound, window_slots: u64, mode: CeilingPaths<'_>) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        self.rebuilt_from(whole, definition, bound, mode, |load| load.banked_as(definition, whole.bank(), window_slots))
    }

    /// Prior bank ceiling applicable to `target` when re-planning a banked
    /// draft: omitted when the prior bank already reached whole (so switching
    /// residency schedules never turns an uncapped whole bank into a partial
    /// coordinate cap) or when the residency schedule changed.
    fn prior_ceiling_for(&self, target: &super::ExpertBankPlan) -> Option<u64> {
        self.load.bank.as_ref().and_then(|prior| {
            (!prior.reaches_whole() && prior.residency() == target.residency())
                .then_some(prior.ceiling)
        })
    }

    /// `whole` with its load plan changed by `change` and its target
    /// program plan and chain planned again, and its [`BankCeiling`] under
    /// `bound`.
    fn rebuilt_from(
        &self,
        whole: &Self,
        definition: &ModelDefinition,
        bound: HeldBound,
        mode: CeilingPaths<'_>,
        change: impl FnOnce(ModelLoadPlan) -> Result<ModelLoadPlan, PlanError>,
    ) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let prior_ceiling = self.prior_ceiling_for(whole.bank());
        let prior_host_cap = self.load.bank.as_ref().and_then(|bank| bank.host_cap);
        whole.rebuilt_under(definition, bound, mode, prior_ceiling, prior_host_cap, change)
    }

    /// Rebuild `self` (a banked draft) with `window_slots` at `experts` total
    /// slots and compute its [`BankCeiling`] under `bound`, respecting any
    /// prior ceiling/host_cap.
    fn with_window_from_experts(
        &self,
        definition: &ModelDefinition,
        experts: u64,
        bound: HeldBound,
        window_slots: u64,
        prior_ceiling: Option<u64>,
        prior_host_cap: Option<u64>,
    ) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let bank = self.bank();
        let (places, head_steps, flights, substrate, paths, residency) = (
            bank.places,
            bank.head_steps,
            bank.flights,
            bank.substrate(),
            bank.paths,
            bank.residency().clone(),
        );
        self.rebuilt_under(definition, bound, CeilingPaths::Fixed, prior_ceiling, prior_host_cap, |load| {
            let mut load = load
                .unbanked()
                .with_head_steps(head_steps)
                .with_whole_expert_bank(definition, Some(window_slots), places, flights, substrate)?;
            load.bank.as_mut().expect("the load was just banked").set_residency(residency);
            load.with_bank_slots(experts, experts)?
                .with_bank_paths(paths)
        })
    }

    /// Rebuild `self` (a whole-bank draft) with its load plan changed by
    /// `change`, its target program plan and chain planned again, and its
    /// [`BankCeiling`] under `bound`, respecting any prior ceiling/host_cap.
    fn rebuilt_under(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        mode: CeilingPaths<'_>,
        prior_ceiling: Option<u64>,
        prior_host_cap: Option<u64>,
        change: impl FnOnce(ModelLoadPlan) -> Result<ModelLoadPlan, PlanError>,
    ) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let places = self.bank().places;
        let load = change((*self.load).clone())?;
        let programs = load.program_plan(definition, self.policy.codec)?;
        let rebuilt = self.with_load_and_programs(load, programs).with_chain(places)?;
        Ok(rebuilt
            .ceiling_of_under(definition, bound, places, mode, prior_ceiling, prior_host_cap)?
            .map_err(|(_, no)| no))
    }

    /// Compute the [`BankCeiling`] of `whole` under `bound`, pricing each
    /// slot count's path records per `mode` so both refusal (`needed`) and
    /// admission (`ceiling`) evaluate the same function. Returns `whole` on
    /// failure so callers can retry smaller scratch windows without cloning
    /// on the happy path.
    fn ceiling_of(
        &self,
        whole: Self,
        definition: &ModelDefinition,
        bound: HeldBound,
        places: u64,
        mode: CeilingPaths<'_>,
    ) -> Result<Result<BankCeiling, (Self, NoBank)>, PlanError> {
        let prior_ceiling = self.prior_ceiling_for(whole.bank());
        let prior_host_cap = self.load.bank.as_ref().and_then(|bank| bank.host_cap);
        whole.ceiling_of_under(definition, bound, places, mode, prior_ceiling, prior_host_cap)
    }

    /// Compute the [`BankCeiling`] of `self` (a whole-bank draft) under
    /// `bound`, respecting any prior ceiling/host_cap.
    fn ceiling_of_under(
        mut self,
        definition: &ModelDefinition,
        bound: HeldBound,
        places: u64,
        mode: CeilingPaths<'_>,
        prior_ceiling: Option<u64>,
        prior_host_cap: Option<u64>,
    ) -> Result<Result<BankCeiling, (Self, NoBank)>, PlanError> {
        debug_assert!(self.bank().whole(), "ceiling_of_under expects a whole-bank draft");
        let (experts, floor) = (self.bank().max_slots(), self.bank().floor());
        // A banked draft's re-planning never raises its ceiling.
        let top = prior_ceiling.unwrap_or(experts).min(experts);
        // Its pooled records are granules of blocks the backend sizes within
        // its allocations; each lent allocation is one allocation.
        let (lent, most) = (self.bank().largest_lent().map_err(PlanError::ResourcePlanning)?, self.device.max_allocation_bytes);
        if lent > most {
            return Ok(Err((self, NoBank::Unstreamed(UnstreamedExperts::Allocation { lent, most }))));
        }
        // The load's own bound (a cap or a device room) below the floor's
        // weights holds no bank. The machine's room below them refuses
        // nothing here: the plan's settle finds it short.
        // The ceiling: the most slots whose weights fit under `bound`, where
        // the bank's curve ends, the floor at least: the bank grows to it as
        // memory frees, whatever the room at the load (`settle_bank`).
        // Device room (`bound.room` / `WeightBound::Room`) bounds only device
        // VRAM (`device_weight_bytes`), never host-RAM `shared`/`upload` on
        // discrete GPUs; `WeightBound::Cap` bounds total `weight_bytes`.
        let split_host = matches!(self.device.host, Some(HostTier::Linked));
        let whole_at_top = top >= floor && self.bank().whole_at(top);
        let base_prices = |load: &ModelLoadPlan, bank: &super::ExpertBankPlan| -> Result<CeilingPrice, PlanError> {
            let resident = bank.resident_charge(experts).map_err(PlanError::ResourcePlanning)?;
            let stage = bank.shared_decode_stage_bytes().map_err(PlanError::ResourcePlanning)?;
            let sub_bank = |bytes: u64| -> Result<u64, PlanError> {
                bytes
                    .checked_sub(resident)
                    .and_then(|bytes| bytes.checked_sub(stage))
                    .ok_or(PlanError::Arithmetic("a bank's weights hold less than its record reservations' charge"))
            };
            Ok(CeilingPrice {
                device: sub_bank(device_weight_bytes(load, split_host)?)?,
                total: sub_bank(weight_bytes(load)?)?,
            })
        };
        let add_bank = |base: CeilingPrice, bank: &super::ExpertBankPlan, slots: u64| -> Result<CeilingPrice, PlanError> {
            let reserved = bank.resident_charge(slots).map_err(PlanError::ResourcePlanning)?;
            let stage = bank
                .shared_decode_stage_bytes_at(bank.whole_at(slots))
                .map_err(PlanError::ResourcePlanning)?;
            let add = |bytes: u64| -> Result<u64, PlanError> {
                bytes
                    .checked_add(reserved)
                    .and_then(|bytes| bytes.checked_add(stage))
                    .ok_or(PlanError::Arithmetic("a bank's weights overflow"))
            };
            Ok(CeilingPrice { device: add(base.device)?, total: add(base.total)? })
        };
        let (ceiling, ceiling_price, ceiling_paths) = match mode {
            CeilingPaths::Fixed => {
                // Paths are fixed at `self.bank().paths`, so borrow `self.load`
                // directly without cloning `ModelLoadPlan` or `ExpertBankPlan`,
                // and binary-search the monotone partial `resident_charge` curve.
                let bank = self.bank();
                let paths = bank.paths;
                let base = base_prices(&self.load, bank)?;
                let bytes_at = |slots: u64| -> Result<(CeilingPrice, super::BankPaths), PlanError> {
                    Ok((add_bank(base, bank, slots)?, paths))
                };
                match resolve_ceiling(floor, top, whole_at_top, bound, true, bytes_at)? {
                    Ok(found) => found,
                    Err(no) => return Ok(Err((self, no))),
                }
            }
            CeilingPaths::Priced(prices) => {
                // The weights of the bank at `slots` with its path records at those
                // slots, cached per distinct `BankPaths` (which varies monotonically
                // across only a handful of levels). Borrow `self.load` when `paths`
                // matches `self.bank().paths` to avoid cloning `ModelLoadPlan`.
                let mut cached: Option<(super::BankPaths, Option<super::ExpertBankPlan>, CeilingPrice)> = None;
                let weights_at = |slots: u64| -> Result<(CeilingPrice, super::BankPaths), PlanError> {
                    let paths = bank_paths(prices, self.bank(), slots)?;
                    if cached.as_ref().is_none_or(|(of, _, _)| *of != paths) {
                        if paths == self.bank().paths {
                            let base = base_prices(&self.load, self.bank())?;
                            cached = Some((paths, None, base));
                        } else {
                            let load = (*self.load).clone().with_bank_paths(paths)?;
                            let loaded_bank = load.bank.as_ref().expect("a streamed plan holds its bank");
                            let base = base_prices(&load, loaded_bank)?;
                            let bank = load.bank.expect("a streamed plan holds its bank");
                            cached = Some((paths, Some(bank), base));
                        }
                    }
                    let (_, bank, base) = cached.as_ref().expect("just populated");
                    let bank = bank.as_ref().unwrap_or_else(|| self.bank());
                    Ok((add_bank(*base, bank, slots)?, paths))
                };
                match resolve_ceiling(floor, top, whole_at_top, bound, false, weights_at)? {
                    Ok(found) => found,
                    Err(no) => return Ok(Err((self, no))),
                }
            }
        };
        if self.bank().paths != ceiling_paths {
            let load = (*self.load).clone().with_bank_paths(ceiling_paths)?;
            let programs = load.program_plan(definition, self.policy.codec)?;
            self.load = Box::new(load);
            self.programs = Box::new(programs);
        }
        let bank = self.bank();
        // A cap bounds every weight byte the load holds: a host tier holds
        // what it leaves beside the bank at its ceiling, its landing
        // reserve (the tier at no slots) aside, as staging is. A banked
        // draft's re-planning never raises the cap it was planned under.
        let capped = match (bound, bank.tiered()) {
            (HeldBound { limit: Some(WeightBound::Cap(cap)), .. }, true) => {
                let left = cap - ceiling_price.total;
                let device_ref = if bank.whole_at(ceiling) { 0 } else { ceiling };
                let host = |slots: u64| {
                    bank.host_charge_at_with_paths(device_ref, slots, bank.paths)
                        .map_err(PlanError::ResourcePlanning)
                };
                let (empty, sat) = (host(0)?, bank.host_saturation_at(device_ref));
                let cap = if sat == 0 || host(sat)? - empty <= left {
                    sat
                } else {
                    let (mut lo, mut hi) = (0, sat);
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if host(mid)? - empty <= left {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                Some(cap)
            }
            _ => None,
        };
        let host_cap = match (capped, prior_host_cap) {
            (Some(capped), Some(planned)) => Some(capped.min(planned)),
            (capped, planned) => capped.or(planned),
        };
        self.bank_mut().host_cap = host_cap;
        let places = usize::try_from(places)
            .ok()
            .and_then(NonZeroUsize::new)
            .map(PassLaunches::new)
            .ok_or(PlanError::Arithmetic("a group's places exceed usize"))?;
        Ok(Ok(BankCeiling { whole: self, ceiling, places }))
    }

    /// The draft's bank (of every expert, [`Self::bank_ceiling`]) at
    /// `slots` under `ceiling`, its passes of `pass` launches.
    fn resized(&self, slots: u64, ceiling: u64, pass: PassLaunches) -> Result<Self, PlanError> {
        let mut draft = self.with_load(self.load.clone().with_bank_slots(slots, ceiling)?);
        let bank = draft.bank_mut();
        bank.pass = pass;
        bank.direct_prefill_once = false;
        bank.pass_chunk_div = 1;
        bank.pass_experts_shared = false;
        Ok(draft)
    }

    /// [`Self::resized`], also setting `direct_prefill_once`, `pass_chunk_div`,
    /// `pass_experts_shared`, and optional `elide_shortlist`.
    #[allow(clippy::too_many_arguments)]
    fn resized_with(
        &self,
        slots: u64,
        ceiling: u64,
        pass: PassLaunches,
        direct_prefill_once: bool,
        pass_chunk_div: u64,
        pass_experts_shared: bool,
        elide_shortlist: bool,
        definition: &ModelDefinition,
    ) -> Result<Self, PlanError> {
        let mut load = self.load.clone().with_bank_slots(slots, ceiling)?;
        let mut draft = if elide_shortlist && load.has_draft_shortlist() {
            load = load.without_draft_shortlist();
            let programs = load.program_plan(definition, self.policy.codec)?;
            self.with_load_and_programs(load, programs)
        } else {
            self.with_load(load)
        };
        let bank = draft.bank_mut();
        bank.pass = pass;
        bank.direct_prefill_once = direct_prefill_once;
        bank.pass_chunk_div = pass_chunk_div.max(1);
        bank.pass_experts_shared = pass_experts_shared;
        Ok(draft)
    }

    /// Consume this draft and resize its bank in place, avoiding a `ModelLoadPlan` clone.
    fn into_resized(mut self, slots: u64, ceiling: u64, pass: PassLaunches) -> Result<Self, PlanError> {
        let load = (*self.load).with_bank_slots(slots, ceiling)?;
        self.load = Box::new(load);
        self.bank_mut().pass = pass;
        Ok(self)
    }

    /// The draft with its routed experts streamed through an expert bank
    /// (the same slots per layer in every group, at least the bank's floor
    /// and at most each layer's experts, or a banked draft's ceiling) beside
    /// its arena, at the pass its prices settle, with its charge and what
    /// `confirm` found of it; or why no bank's does.
    ///
    /// A pass's buffers are held from the load, beside the bank, so each
    /// pass size of the ladder up to the whole chain's places
    /// ([`super::pass_ladder`]) holds the bank its room leaves: a larger
    /// pass merges more launches, each prompt's routed reads fewer, and
    /// leaves fewer slots, each decode step missing more. Each pass size is
    /// priced by its mandatory part's charge: the smallest pass's structure,
    /// certified once, with the target family certified at that pass
    /// (`StructuralCharge::at_pass`), the one term a pass moves; the bank
    /// the most slots the room beside it holds. The plan holds the pass whose bank
    /// serves the workload prior in the least time a second: its decode
    /// steps a second times a step's seconds at the bank's slots, beside
    /// its requests a second times a prompt's routed seconds in passes of
    /// that size, its misses read at the most slots any pass leaves
    /// (`BankPrices`). Of passes priced alike, the larger, as fewer
    /// submissions of the same work. Only that pass is certified
    /// ([`Self::settle_bank_at`]), its mandatory part charged as priced.
    /// The plan, its certified family and its bound graphs all take the
    /// pass the plan holds (`ModelLoadPlan::pass`). Short at the smallest
    /// pass, the load is short.
    /// Evaluate the `(direct_prefill_once, chunk_div, experts_shared)` ladder
    /// for one `pass` width in [`Self::settle_bank`], keeping each function's
    /// stack frame well under the workspace 64 KiB `large_stack_frames` limit.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn fit_bank_pass_candidates(
        whole: &Self,
        floor_slots: u64,
        ceiling: u64,
        pass: PassLaunches,
        candidates: &[(bool, u64, bool)],
        definition: &ModelDefinition,
        structure: &crate::assessment::StructuralCharge,
        floor_charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
        graph_cost: seismic::GraphCost,
        linked_host: bool,
        fits_within: u64,
        slot_margin: u64,
        whole_cap: PassLaunches,
        short_whole_reserve: Option<u64>,
    ) -> Result<Option<FittedPassCandidate>, PlanError> {
        let mut fitted: Option<FittedPassCandidate> = None;
        for &(direct, chunk_div, experts_shared) in candidates {
            // Always retain `Store::Device` wherever it fits.
            if experts_shared && fitted.as_ref().is_some_and(|f| !f.experts_shared) {
                break;
            }
            let candidate = whole.resized_with(
                floor_slots,
                ceiling,
                pass,
                direct,
                chunk_div,
                experts_shared,
                false,
                definition,
            )?;
            let mirrors = seismic::mirrors_upload_to_device(
                candidate.device.topology(),
                candidate.device.executor(),
            );
            let (charge, idle_demand, idle_class, one_place_idle, chained_window, idle_host) = match pass == PassLaunches::FLOOR {
                true => (floor_charge.clone(), crate::memory::ClaimDemand::default(), 0u64, 0u64, 0u64, 0u64),
                false => {
                    let pass_structure = structure.at_pass(definition, &candidate).map_err(charge_error)?;
                    let charge = pass_structure.charge(definition, &candidate).map_err(charge_error)?;
                    let demand = pass_structure
                        .idle_class_demand(
                            pass,
                            candidate.policy().limits(),
                            candidate.load(),
                            mirrors,
                            graph_cost,
                        )
                        .map_err(charge_error)?;
                    let idle = pass_structure
                        .idle_class_bytes(
                            pass,
                            candidate.policy().limits(),
                            candidate.load(),
                            graph_cost,
                            candidate.device.topology(),
                            candidate.device.executor(),
                        )
                        .map_err(charge_error)?;
                    let one_place = if short_whole_reserve.is_some() {
                        pass_structure
                            .idle_class_bytes(
                                PassLaunches::FLOOR,
                                candidate.policy().limits(),
                                candidate.load(),
                                graph_cost,
                                candidate.device.topology(),
                                candidate.device.executor(),
                            )
                            .map_err(charge_error)?
                    } else {
                        0
                    };
                    let chained_window = pass_structure
                        .chained_window_state_bytes(definition.decoder.context_limit, pass)
                        .map_err(charge_error)?;
                    let host = demand.upload.saturating_add(demand.shared);
                    (charge, demand, idle, one_place, chained_window, host)
                }
            };
            let demands = charge
                .store_demands(candidate.device.topology(), candidate.device.executor())
                .map_err(PlanError::ResourcePlanning)?;
            let mandatory_bytes = demands.allocation_bytes();
            if mandatory_bytes > fits_within
                || charge.largest_single_allocation_bytes > budget.max_allocation_bytes
            {
                continue;
            }
            let free = budget.room(&candidate, &charge)?;
            let elastic_budget = budget.for_elastic_bank();
            let elastic_free = elastic_budget.room(&candidate, &charge)?;
            let slack = charge
                .bank_growth_slack(candidate.device.topology(), candidate.device.executor())
                .map_err(PlanError::ResourcePlanning)?;
            // Preserve short-context whole-bank residency (`RunStage::Resident`)
            // when the floor pass can hold all experts beside startup state and
            // 1-place prefill: reject multi-place pass forms whose 1-place
            // device prefill buffers would overflow `elastic_budget` and evict
            // the whole bank, letting the candidate ladder step into
            // `pass_experts_shared` (host-mapped shared `merged.experts`) or a
            // smaller pass instead.
            if let Some(whole_above) = short_whole_reserve.filter(|_| pass > PassLaunches::FLOOR) {
                let short_budget = elastic_budget.for_streamable_whole();
                let short_steady = charge
                    .short_context_decode_steady_bytes(
                        whole_above,
                        candidate.device.topology(),
                        candidate.device.executor(),
                    )
                    .map_err(PlanError::ResourcePlanning)?;
                let short_headroom = short_budget.device.available.saturating_sub(short_steady);
                let short_margin = whole
                    .bank()
                    .tier_block_bytes(crate::planning::BankTier::Bank)
                    .saturating_mul(2);
                let required_short_idle = if pass > whole_cap {
                    // Beyond `whole_cap`, wider passes only exist to amortize
                    // streamed misses; when the bank runs whole at short
                    // contexts, require the full `pass`-place `idle_class` to
                    // fit beside the whole bank so multi-place prefill never
                    // bloats into a 2-4 GB arena that evicts `RunStage::Resident`.
                    one_place_idle.max(idle_class)
                } else {
                    one_place_idle
                };
                if required_short_idle.saturating_add(short_margin) > short_headroom {
                    continue;
                }
            }
            // Serving-phase elastic bank room above the bank floor once
            // transient startup upload slack is released, bounded by
            // `budget.for_elastic_bank()` so pass selection, shortlist elision,
            // and boundary pruning match `settle_bank_at`'s settled slots.
            let serving_room = if mandatory_bytes <= elastic_budget.device.available {
                elastic_free.saturating_add(slack)
            } else {
                0
            };
            // On split discrete devices (`HostTier::Linked`), post-open
            // driver/module overhead absorbs transient startup upload
            // `slack`, whereas lazy unloaded `B2-Vision` excess is physically
            // free at `open_group`; on unified memory (`host == None`),
            // `serving_room` applies.
            let vision_slack = charge
                .vision_only_slack(candidate.device.topology(), candidate.device.executor())
                .map_err(PlanError::ResourcePlanning)?;
            let pass_room = if linked_host {
                free.saturating_add(vision_slack)
            } else {
                serving_room
            };
            // Prefill-phase hard safety invariant: opening a `pass`-place
            // prompt group claims `idle_class` additional allocation-store
            // bytes (and `idle_host` host upload/shared bytes on split devices)
            // beyond the 1-place startup slots. On split discrete devices
            // (`linked_host`), a whole (non-streamed) drafter can be parked
            // in host RAM during single-stream target prefill, freeing its
            // unique device weight bytes (`head_device`) while requiring
            // `head_device` additional host RAM.
            let head_parkable = linked_host
                && !candidate.forbid_drafter_parking
                && candidate
                    .load()
                    .head()
                    .is_some_and(|w| !w.is_empty() && w.iter().all(|p| p.streamed().is_none()));
            let parkable_head_device = if head_parkable {
                candidate
                    .load()
                    .weight_demands()
                    .map_err(PlanError::ResourcePlanning)?[1]
                    .device
            } else {
                0
            };
            let effective_pass_room = pass_room.saturating_add(parkable_head_device);
            let pass_working_set = idle_class.saturating_add(chained_window);
            if pass_working_set > effective_pass_room {
                continue;
            }
            let parks_drafter = pass_working_set > pass_room;
            let park_host = if parks_drafter { parkable_head_device } else { 0 };
            let total_idle_host = idle_host.saturating_add(park_host);
            if linked_host
                && total_idle_host > 0
                && budget.host_left(&candidate, &charge, total_idle_host)? < 0
            {
                continue;
            }
            let idle_demands = crate::StoreDemands::from_claim_demand(
                candidate.device.topology(),
                candidate.device.executor(),
                idle_demand,
            )
            .map_err(PlanError::ResourcePlanning)?;
            let total_host = demands
                .host_store_bytes()
                .unwrap_or(0)
                .checked_add(idle_demands.host_store_bytes().unwrap_or(0))
                .and_then(|bytes| bytes.checked_add(park_host));
            if pass > PassLaunches::FLOOR {
                if let Some(host_budget) = budget.host {
                    if total_host.is_none_or(|need| need > host_budget.available) {
                        continue;
                    }
                }
            }
            tracing::info!(
                pass = pass.get(),
                direct,
                chunk_div,
                experts_shared,
                idle_class,
                chained_window,
                idle_host,
                pass_room,
                effective_pass_room,
                parks_drafter,
                park_host,
                serving_room,
                mandatory_bytes,
                fits_within,
                "settle_bank pass candidate fitted"
            );
            fitted = Some(FittedPassCandidate {
                direct,
                chunk_div,
                experts_shared,
                charge,
                mandatory_bytes,
                serving_room,
                parks_drafter,
                park_host,
                idle_class,
                chained_window,
                total_idle_host,
                total_host,
            });
            // Keep stepping `chunk_div` while headroom above `pass_working_set` is
            // tighter than one bank slot, while keeping `(false, 1, false)`
            // on ample VRAM and never stepping into `experts_shared` once
            // `Store::Device` already fits.
            if !direct || effective_pass_room.saturating_sub(pass_working_set) >= slot_margin {
                break;
            }
        }
        Ok(fitted)
    }

    /// Derive the mandatory floor charge and tighten `ceiling` against the
    /// device's structural elastic room beside the irreducible short-context
    /// steady-state footprint (zero elastic KV, zero `others`, zero
    /// `idle_class`, zero yieldable drafter).
    ///
    /// A weight-only ceiling can claim `whole_at(ceiling)` (`may_hold_homes()
    /// == true`) even when non-weight fixed overhead (`startup_state_bytes +
    /// prepared + graphs + process`) makes holding all experts physically
    /// impossible on this device — which would falsely seal unused
    /// `RunStage::Resident` graphs, omit `shared_decode_stage`, inflate
    /// `reserved_serving_device_bytes`, and suppress prefill row promotion.
    #[inline(never)]
    fn tighten_reachable_ceiling(
        whole: &Self,
        initial_ceiling: u64,
        bound: HeldBound,
        definition: &ModelDefinition,
        budget: &super::MemoryBudget,
    ) -> Result<Box<TightenedBankFloor>, PlanError> {
        let bank = whole.bank();
        let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
        let floor_direct = !whole.device.backend().graphs_update_in_flight();
        let make_floor = |slots: u64, ceiling: u64| {
            whole.resized_with(slots, ceiling, PassLaunches::FLOOR, floor_direct, 1, false, false, definition)
        };
        let mut effective_ceiling = initial_ceiling;
        let mut points = rising(bank.floor(), effective_ceiling, &reserved)?;
        let mut mandatory = make_floor(points[0], effective_ceiling)?;
        let mut structure = crate::assessment::StructuralCharge::of_for_budget(definition, &mandatory, budget)
            .map_err(charge_error)?;
        let mut floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
        let topology = whole.device.topology();
        let executor = whole.device.executor();
        let structural_room = if whole.device.host == Some(HostTier::Linked)
            && budget.elastic_bank_reserve_bytes() > 0
        {
            let policy = crate::memory::supply::DiscreteCacheReservePolicy::for_discrete_executor(
                executor,
            );
            bound.room.min(policy.safe_occupancy(bound.room, 0, bound.room, 0))
        } else {
            bound.room
        };
        let reachable_in = |charge: &AssessmentMemoryCharge, top: u64, floor_slot: u64| -> Result<u64, PlanError> {
            let floor_min_steady = charge
                .min_reachable_bank_steady_bytes(0, topology, executor)
                .map_err(PlanError::ResourcePlanning)?;
            let steady_room = structural_room.saturating_sub(floor_min_steady);
            slots_within(steady_room, (floor_slot, top), &reserved)
        };
        let reachable = reachable_in(&floor_charge, effective_ceiling, points[0])?;
        if reachable < effective_ceiling {
            let dropped_homes = bank.whole_at(effective_ceiling) && !bank.whole_at(reachable);
            effective_ceiling = reachable;
            points = rising(bank.floor(), effective_ceiling, &reserved)?;
            mandatory = make_floor(points[0], effective_ceiling)?;
            if dropped_homes {
                // Dropping below `max_slots` flips `may_hold_homes()` from
                // `true` to `false`, removing unused `RunStage::Resident`
                // graphs and enabling `shared_decode_stage_bytes`. Rebuild
                // `structure` (reusing non-target families and target layout
                // cache) and `floor_charge` so every pass candidate and
                // `settle_bank_at` match bit-for-bit.
                structure = structure.at_pass(definition, &mandatory).map_err(charge_error)?;
                floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
                let reclamped = reachable_in(&floor_charge, effective_ceiling, points[0])?;
                if reclamped < effective_ceiling {
                    effective_ceiling = reclamped;
                    points = rising(bank.floor(), effective_ceiling, &reserved)?;
                    mandatory = make_floor(points[0], effective_ceiling)?;
                    floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
                }
            } else {
                // Re-derive `floor_charge` against the tightened `mandatory`
                // load (e.g., if `vram_stage_bytes()` dropped to 0 when
                // `effective_ceiling` fell below the staging threshold).
                // `StructuralCharge::charge` keys its cached load terms on
                // `PreparedLoadKey` (including `ceiling`), and
                // `StructuralCharge::at_pass` rebuilds every load/process term
                // through `StructuralCharge::with_graph`, so pass pricing and
                // `settle_bank_at` match bit-for-bit by construction.
                floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
            }
        }
        Ok(Box::new(TightenedBankFloor {
            ceiling: effective_ceiling,
            points,
            mandatory,
            structure,
            floor_charge,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_bank<C: HeldCharge, T, E: From<PlanError>>(
        bank_ceiling: &BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let (stage_rates, device_weight_bps) = match prices {
            Priced::Measured(p) => (p.prefill_stage_rates(), p.device_weight_bytes_per_s()),
            _ => (None, None),
        };
        let park_restore_s = |bytes: u64| match prices {
            Priced::Measured(p) => p.park_restore_seconds(bytes),
            _ => 0.0,
        };
        let raw_prices = prices;
        let mut whole_with_rates = bank_ceiling.whole.clone();
        whole_with_rates.bank_mut().prefill_stage = stage_rates;
        let tightened = Self::tighten_reachable_ceiling(
            &whole_with_rates,
            bank_ceiling.ceiling,
            bound,
            definition,
            budget,
        )?;
        let TightenedBankFloor {
            ceiling: effective_ceiling,
            points,
            mandatory,
            structure,
            floor_charge,
        } = &*tightened;
        let effective_ceiling = *effective_ceiling;
        let bank_ceiling = BankCeiling {
            whole: whole_with_rates,
            ceiling: effective_ceiling,
            places: bank_ceiling.places,
        };
        let bank_ceiling = &bank_ceiling;
        let BankCeiling { whole, ceiling, places } = bank_ceiling;
        let bank = whole.bank();
        let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
        if let Some(short) = mandatory.host_short(floor_charge, budget)? {
            return Ok(Err(short));
        }
        if let Some(deficit_bytes) = budget.single_allocation_shortfall(floor_charge) {
            return Ok(Err(NoBank::Short {
                resource: crate::ResourceKind::DeviceMemory,
                deficit_bytes,
                required: floor_charge.largest_single_allocation_bytes,
                available: budget.max_allocation_bytes,
                single_allocation: true,
            }));
        }
        // Reject an infeasible bank floor immediately before running pass-ladder
        // search, boundary-site pruning, or `settle_bank_at`: otherwise
        // `floor_room` saturates to 0 and `fits_within = floor_bytes` exceeds
        // budget, causing `fit_bank_pass_candidates` to falsely "fit" an
        // over-budget pass=1 candidate on every relaxation rung. Only allow
        // proceeding when an optional `DraftOutput` shortlist could cover the
        // deficit once elided.
        let floor_fit = budget.fit(
            mandatory.device.topology(),
            mandatory.device.executor(),
            floor_charge,
        )?;
        if let crate::AssessmentFitVerdict::DoesNotFit {
            limiting,
            deficit_bytes,
        } = floor_fit.verdict
        {
            let shortlist_bytes = if whole.load().has_draft_shortlist() {
                whole
                    .load()
                    .draft_shortlist_bytes()
                    .map_err(PlanError::ResourcePlanning)?
            } else {
                0
            };
            if shortlist_bytes < deficit_bytes.get() {
                let domain = floor_fit
                    .domains
                    .iter()
                    .find(|d| d.domain == limiting);
                let resource = match domain.map(|d| d.role) {
                    Some(crate::platform::DomainRole::Staging) => crate::ResourceKind::HostStaging,
                    _ => crate::ResourceKind::DeviceMemory,
                };
                let (required, available) = domain.map_or(
                    (
                        budget.available().saturating_add(deficit_bytes.get()),
                        budget.available(),
                    ),
                    |d| (d.required_bytes, d.capacity_bytes),
                );
                return Ok(Err(NoBank::Short {
                    resource,
                    deficit_bytes,
                    required,
                    available,
                    single_allocation: false,
                }));
            }
        }
        let prices = super::prices::measured(match prices {
            Priced::Measured(prices) => prices.of_bank(whole, definition)?,
            Priced::Pending(reason) => Priced::Pending(reason.clone()),
            Priced::Unavailable(reason) => Priced::Unavailable(reason.clone()),
        })?;
        let rates = prices.rates();
        let floor_bytes = floor_charge
            .store_demands(mandatory.device.topology(), mandatory.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let floor_room = budget.room(mandatory, floor_charge)?;
        let fits_within = floor_bytes.saturating_add(floor_room);
        let whole_cap = whole.whole_pass_cap(definition)?;
        let streamed_tile_floor = whole.streamed_tile_pass_floor(definition)?;
        let current_paths_host = match budget.host {
            Some(_) => host_bytes_for_paths(
                bank,
                mandatory.device.topology(),
                mandatory.device.executor(),
                bank.paths,
            )?,
            None => 0,
        };
        let backend = mandatory.device.backend();
        let linked_host = mandatory.device.host == Some(HostTier::Linked);
        let graph_cost = mandatory.device.graph_cost();
        let short_whole_reserve = if *ceiling >= whole.bank().max_slots() {
            let whole_above = reserved(whole.bank().max_slots())?.saturating_sub(reserved(points[0])?);
            let short_budget = budget.for_elastic_bank().for_streamable_whole();
            let short_steady = floor_charge
                .short_context_decode_steady_bytes(
                    whole_above,
                    mandatory.device.topology(),
                    mandatory.device.executor(),
                )
                .map_err(PlanError::ResourcePlanning)?;
            let short_headroom = short_budget.device.available.saturating_sub(short_steady);
            let floor_one_place = structure
                .idle_class_bytes(
                    PassLaunches::FLOOR,
                    mandatory.policy().limits(),
                    mandatory.load(),
                    graph_cost,
                    mandatory.device.topology(),
                    mandatory.device.executor(),
                )
                .map_err(charge_error)?;
            (floor_one_place <= short_headroom).then_some(whole_above)
        } else {
            None
        };
        let mut chosen: Option<ChosenPassCandidate> = None;
        let floor_direct = !backend.graphs_update_in_flight();
        for pass in super::pass_ladder(*places) {
            // On backends whose graphs cannot update in flight (CUDA), always
            // submit streamed prefill plans directly (`direct_prefill_once = true`,
            // including `PassLaunches::FLOOR`) rather than recording per-slot
            // device graph executables: prefill kernels (M >= 65) run orders of
            // magnitude longer than a direct launch, while recording/updating/
            // evicting prefill graphs triggers repeated `device.drain()` and
            // `cuGraphInstantiate` stalls, wastes graph-pool VRAM, and would
            // otherwise make `PassLaunches::FLOOR` cost more mandatory VRAM than
            // `pass > 1`.
            // Only when headroom cannot hold unchunked device-resident
            // `merged.experts` (`(true, 1, false)`) do we step `pass_chunk_div`
            // (`2`, `4`) on CUDA and finally fall back to host-mapped shared
            // memory (`pass_experts_shared = true`) on split discrete devices
            // with spare host RAM.
            let candidates: &[(bool, u64, bool)] = if pass == PassLaunches::FLOOR {
                if floor_direct {
                    &[(true, 1, false)]
                } else {
                    &[(false, 1, false)]
                }
            } else if backend.supports_prefill_chunk_div() && linked_host {
                &[
                    (true, 1, false),
                    (true, 2, false),
                    (true, 4, false),
                    (true, 1, true),
                    (true, 2, true),
                    (true, 4, true),
                ]
            } else if backend.supports_prefill_chunk_div() {
                &[(true, 1, false), (true, 2, false), (true, 4, false)]
            } else if !backend.graphs_update_in_flight() {
                &[(true, 1, false)]
            } else {
                &[(false, 1, false)]
            };
            let slot_margin = bank.slot_bytes().unwrap_or(0);
            let fitted = Self::fit_bank_pass_candidates(
                whole,
                points[0],
                *ceiling,
                pass,
                candidates,
                definition,
                structure,
                floor_charge,
                budget,
                graph_cost,
                linked_host,
                fits_within,
                slot_margin,
                whole_cap,
                short_whole_reserve,
            )?;
            let Some(FittedPassCandidate {
                direct,
                chunk_div,
                experts_shared,
                charge,
                mandatory_bytes,
                serving_room,
                parks_drafter,
                park_host,
                idle_class,
                chained_window,
                total_idle_host,
                total_host,
            }) = fitted
            else {
                // A larger pass leaves no more room.
                break;
            };
            // Settled bank ceiling when no prompt group is open (matching
            // `settle_bank_at`'s `room + slack` bank sizing): used for the
            // whole-bank pass cap and settled host-path projection.
            let bank_slots = slots_within(serving_room, (points[0], *ceiling), &reserved)?;
            // On split (discrete GPU) topologies, a larger pass leaves fewer
            // VRAM bank slots, raising the miss rate and inflating `ahead`
            // (and thus the host-tier landing reserve) on the next `with_paths`
            // iteration. Gate passes beyond `FLOOR` against the host demand
            // projected at `bank_slots`'s settled `BankPaths` so higher live
            // host headroom never lures the ladder into a pass whose settled
            // `ahead` blows past `host_budget.available`.
            if pass > PassLaunches::FLOOR {
                if let Some(host_budget) = budget.host {
                    let target_paths = bank_paths(&prices, whole.bank(), bank_slots)?;
                    if target_paths != bank.paths {
                        let target_paths_host = host_bytes_for_paths(
                            bank,
                            mandatory.device.topology(),
                            mandatory.device.executor(),
                            target_paths,
                        )?;
                        let projected_host = total_host.and_then(|need| {
                            need.saturating_sub(current_paths_host)
                                .checked_add(target_paths_host)
                        });
                        if projected_host.is_none_or(|need| need > host_budget.available) {
                            break;
                        }
                    }
                }
            }
            // A bank that holds every expert whole (`bank_slots >= max_slots()`)
            // has zero streamed prompt misses to amortize; once passes saturate
            // one grouped-GEMM tile per expert (`whole_cap`), larger passes only
            // grow the workspace arena linearly with context length. Under
            // marginal-value residency, `widest()` is smaller than `max_slots()`,
            // so comparing against `widest()` falsely capped streamed banks.
            if bank_slots >= whole.bank().max_slots() && pass > whole_cap {
                break;
            }
            // Price the true decode + prefill cost of `pass_working_set`
            // (`idle_class + chained_window`):
            // 1. Keeping `IdleClass` (`CacheKind::GraphSlots`) warm across decode
            //    permanently leaves `serving_room - idle_class` for the expert
            //    bank (`warm_decode_slots`), since bank growth does not
            //    cannibalize warm `GraphSlots` (and WDDM `prefill_commit_reserve`
            //    holds `idle_class` out of VRAM bank headroom).
            // 2. Evicting `IdleClass` and regrowing the bank after each prompt
            //    recovers `bank_slots` eventually, but pays `refill_seconds`
            //    plus degraded decode while the `evicted_slots` cold slots
            //    re-populate after prefill.
            // Take the faster of the two regimes so oversized `pass` widths
            // (e.g. `pass=8..16` eating 2.8–4.9 GB of VRAM on a 100%-RAM
            // partial bank) are priced honestly against their decode cost.
            let decode_host = whole.bank().host_ceiling_at(bank_slots).unwrap_or(0);
            let decode_held = whole.bank().held_slots(bank_slots, decode_host);
            let warm_decode_slots = slots_within(
                serving_room.saturating_sub(idle_class),
                (points[0], *ceiling),
                &reserved,
            )?;
            let warm_decode_host = whole.bank().host_ceiling_at(warm_decode_slots).unwrap_or(0);
            let warm_decode_held = whole.bank().held_slots(warm_decode_slots, warm_decode_host);
            let pass_working_set = idle_class.saturating_add(chained_window);
            let prefill_room = serving_room
                .saturating_add(park_host)
                .saturating_sub(pass_working_set)
                .min(serving_room);
            let prefill_slots = slots_within(prefill_room, (points[0], *ceiling), &reserved)?;
            let prefill_host = whole.bank().host_ceiling_at(prefill_slots).unwrap_or(0);
            let prefill_held = whole.bank().held_slots(prefill_slots, prefill_host);
            let evicted_bytes = reserved(bank_slots)?.saturating_sub(reserved(prefill_slots)?);
            // Above the tile-saturation pass floor (`streamed_tile_floor`),
            // wider passes continue reducing cold-expert storage I/O as
            // `1 / pass` across long prompts (32K-128K+). Admit them only while
            // `pass_working_set` stays within 30% of `serving_room` (retaining
            // >= 70% of settled bank slots), never parks the drafter, and
            // obeys the I/O conservation bound `2 * evicted_bytes <= unresident_bytes`
            // (1x extra prefill misses + 1x post-prefill refill <= 1x eliminated
            // unresident pass read). This prevents 1M-context prompt arenas
            // from cannibalizing the bank (#378) while letting high-memory
            // hosts (128-512 GB) prefill long prompts in 1-2 passes instead of
            // 3-5 (#645).
            if pass > streamed_tile_floor {
                let unresident_bytes = reserved(whole.bank().max_slots())?
                    .saturating_sub(reserved(bank_slots)?);
                let exceeds_working_set_share =
                    u128::from(pass_working_set) * 10 > u128::from(serving_room) * 3;
                let starves_bank =
                    u128::from(prefill_slots) * 10 < u128::from(bank_slots) * 7;
                let exceeds_unresident_amortization =
                    u128::from(evicted_bytes) * 2 > u128::from(unresident_bytes);
                if parks_drafter
                    || exceeds_working_set_share
                    || starves_bank
                    || exceeds_unresident_amortization
                {
                    break;
                }
            }
            let refill_seconds = prices.refill_seconds(evicted_bytes, whole.bank().tiered());
            let park_seconds = park_restore_s(park_host);
            let pass_form = magnitude_cost_model::PassForm {
                chunk_div,
                experts_shared,
            };
            let prompt_seconds = prices.prompt_seconds_for(
                charge.held_pass.get() as u64,
                &prefill_held,
                pass_form,
            );
            let decode_step_full = prices.step_seconds(&decode_held);
            let decode_step_warm = prices.step_seconds(&warm_decode_held);
            let decode_step_prefill = prices.step_seconds(&prefill_held);
            let seconds_keep_warm = rates.decode_steps_per_s * decode_step_warm
                + rates.requests_per_s * (prompt_seconds + park_seconds);
            let evicted_slots = bank_slots.saturating_sub(prefill_slots);
            let selected = whole.bank().selected().max(1) as f64;
            let decode_per_req = (rates.decode_steps_per_s / rates.requests_per_s.max(1e-9)).max(0.0);
            let cold_steps = ((evicted_slots as f64) / (0.5 * selected)).min(decode_per_req);
            let cold_decode_penalty =
                cold_steps * 0.5 * (decode_step_prefill - decode_step_full).max(0.0);
            let seconds_evict_regrow = rates.decode_steps_per_s * decode_step_full
                + rates.requests_per_s
                    * (prompt_seconds + refill_seconds + cold_decode_penalty + park_seconds);
            let seconds = seconds_keep_warm.min(seconds_evict_regrow);
            if chosen.as_ref().is_none_or(|best| seconds <= best.seconds) {
                chosen = Some(ChosenPassCandidate {
                    pass,
                    direct_prefill_once: direct,
                    pass_chunk_div: chunk_div,
                    pass_experts_shared: experts_shared,
                    mandatory_bytes,
                    serving_room,
                    parks_drafter,
                    idle_class,
                    idle_host: total_idle_host,
                    seconds,
                });
            }
        }
        let ChosenPassCandidate {
            pass,
            direct_prefill_once,
            pass_chunk_div,
            pass_experts_shared,
            mandatory_bytes: mut priced,
            serving_room: mut chosen_serving_room,
            parks_drafter: parks_drafter_for_prefill,
            idle_class: chosen_idle_class,
            idle_host: chosen_idle_host,
            ..
        } = chosen.expect("invariant violated: the ladder holds the smallest pass");
        // Single-owner mandatory allocation pricing for post-selection mutations
        // (`elide_shortlist`, `prune_boundary_sited_layers`) so `priced` stays
        // exact against `settle_bank_at`'s certification invariant.
        let price_mandatory = |candidate: &Self, floor_slots: u64, elide: bool| -> Result<u64, PlanError> {
            let mandatory = candidate.resized_with(
                floor_slots,
                *ceiling,
                pass,
                direct_prefill_once,
                pass_chunk_div,
                pass_experts_shared,
                elide,
                definition,
            )?;
            let charge = crate::assessment::StructuralCharge::of_for_budget(definition, &mandatory, budget)
                .and_then(|s| s.charge(definition, &mandatory))
                .map_err(charge_error)?;
            charge
                .store_demands(mandatory.device.topology(), mandatory.device.executor())
                .map_err(PlanError::ResourcePlanning)
                .map(|demands| demands.allocation_bytes())
        };
        // Physics-priced `DraftOutput` shortlist admission on streamed banks:
        // when the expert bank is streamed (`bank_slots < max_slots`), compare
        // the marginal decode-step miss time saved by returning `DraftOutput`'s
        // bytes to the bank against the maximum DRAM readout speedup of reading
        // `DraftOutput` instead of `Target::Output`. Elide `DraftOutput` when
        // displaced bank residency costs more per step than it saves.
        let mut elide_shortlist = false;
        if whole.load().has_draft_shortlist() {
            let bank_slots = slots_within(chosen_serving_room, (points[0], *ceiling), &reserved)?;
            if bank_slots < whole.bank().max_slots() {
                let shortlist_bytes = whole
                    .load()
                    .draft_shortlist_bytes()
                    .map_err(PlanError::ResourcePlanning)?;
                let target_output_bytes = whole
                    .load()
                    .target_output_bytes()
                    .map_err(PlanError::ResourcePlanning)?;
                if let (Some(next_slots), Some(dram_bps)) = (
                    points.iter().copied().find(|&s| s > bank_slots),
                    device_weight_bps,
                ) {
                    let slot_delta = reserved(next_slots)?.saturating_sub(reserved(bank_slots)?);
                    if shortlist_bytes > 0 && slot_delta > 0 {
                        let host_cur = whole.bank().host_ceiling_at(bank_slots).unwrap_or(0);
                        let host_next = whole.bank().host_ceiling_at(next_slots).unwrap_or(0);
                        let held_cur = whole.bank().held_slots(bank_slots, host_cur);
                        let held_next = whole.bank().held_slots(next_slots, host_next);
                        let marginal_step_saving = (prices.step_seconds(&held_cur) - prices.step_seconds(&held_next)).max(0.0);
                        let residency_penalty = marginal_step_saving * (shortlist_bytes as f64 / slot_delta as f64);
                        // Block drafters (`DFlash`/`DSpark`) read `DraftOutput` once per
                        // batched block pass (amortizing the weight read across `proposals`
                        // rows), while sequential MTP reads it once per drafted token.
                        let tokens_per_readout = match whole.policy().method {
                            crate::PlannedMethod::DFlash { proposals, .. } => f64::from(proposals.max(1)),
                            _ => 1.0,
                        };
                        let shortlist_saving =
                            target_output_bytes.saturating_sub(shortlist_bytes) as f64 / dram_bps / tokens_per_readout;
                        if residency_penalty > shortlist_saving {
                            let elided_bytes = price_mandatory(whole, points[0], true)?;
                            if elided_bytes <= fits_within {
                                tracing::info!(
                                    shortlist_bytes,
                                    residency_penalty_ms = residency_penalty * 1e3,
                                    shortlist_saving_ms = shortlist_saving * 1e3,
                                    bank_slots,
                                    max_slots = whole.bank().max_slots(),
                                    "eliding DraftOutput shortlist: displaced streamed bank residency outweighs readout speedup"
                                );
                                elide_shortlist = true;
                                chosen_serving_room =
                                    chosen_serving_room.saturating_add(priced.saturating_sub(elided_bytes));
                                priced = elided_bytes;
                            }
                        }
                    }
                }
            }
        }
        let mut settle_ceiling = BankCeiling {
            whole: bank_ceiling.whole.clone(),
            ceiling: bank_ceiling.ceiling,
            places: bank_ceiling.places,
        };
        if let Priced::Measured(p) = raw_prices {
            let settled_slots = slots_within(chosen_serving_room, (points[0], *ceiling), &reserved)?;
            if p.prune_boundary_sited_layers(settle_ceiling.whole.bank_mut(), settled_slots) > 0 {
                let pruned_bank = settle_ceiling.whole.bank();
                let pruned_reserved = |slots| pruned_bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
                let pruned_points = rising(pruned_bank.floor(), *ceiling, &pruned_reserved)?;
                let pruned_bytes = price_mandatory(&settle_ceiling.whole, pruned_points[0], elide_shortlist)?;
                if pruned_bytes <= fits_within {
                    priced = pruned_bytes;
                } else {
                    settle_ceiling.whole = bank_ceiling.whole.clone();
                }
            }
        }
        let settled = Self::settle_bank_at(
            &settle_ceiling,
            pass,
            direct_prefill_once,
            pass_chunk_div,
            pass_experts_shared,
            elide_shortlist,
            chosen_idle_host,
            priced,
            definition,
            held,
            budget,
            confirm,
        )?;
        Ok(settled.map(|(mut draft, charge, confirmed)| {
            draft.load.parks_drafter_for_prefill = parks_drafter_for_prefill;
            draft.bank_mut().prefill_idle_class_bytes = chosen_idle_class;
            draft.bank_mut().prefill_idle_host_bytes = chosen_idle_host;
            (draft, charge, confirmed)
        }))
    }

    /// Remaining allocation-store headroom above a full whole-expert bank
    /// (`max_slots`) and `startup_state_bytes` inside
    /// `budget.for_elastic_bank().for_streamable_whole()` for an elastic
    /// streamed bank that can settle to `max_slots` (`may_hold_homes()`).
    /// Returns `None` for non-banked, already-whole, or capped banks.
    pub fn short_context_whole_headroom_bytes(
        &self,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Option<u64> {
        let bank = self.load.expert_bank()?;
        if bank.whole() || !bank.may_hold_homes() {
            return None;
        }
        let whole_bytes = bank.resident_charge(bank.max_slots()).ok()?;
        let settled_bytes = bank.resident_charge(bank.slots).ok()?;
        let extra_to_whole = whole_bytes.saturating_sub(settled_bytes);
        let short_budget = budget.for_elastic_bank().for_streamable_whole();
        let short_steady = charge
            .short_context_decode_steady_bytes(
                extra_to_whole,
                self.device.topology(),
                self.device.executor(),
            )
            .ok()?;
        Some(short_budget.device.available.saturating_sub(short_steady))
    }

    /// Post-settlement, capacity-neutral conveyor widening across both unified
    /// memory (`HostTier::Unified`) and discrete devices (`HostTier::Linked`):
    /// widens the settled bank's conveyor strictly without changing `slots`,
    /// growing device VRAM allocation bytes by even 1 byte, displacing any
    /// settled `HostTier` slot, consuming elastic prefill host headroom
    /// (`idle_host`), or exceeding `budget.max_allocation_bytes`. Falls back
    /// cleanly to `(draft, charge)` if certification violates any invariant;
    /// planning/invariant errors propagate.
    fn widen_conveyor_capacity_neutral<C: HeldCharge>(
        draft: Self,
        charge: C,
        idle_host: u64,
        definition: &ModelDefinition,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
    ) -> Result<(Self, C), PlanError> {
        let linked = draft.device.host == Some(HostTier::Linked);
        let (base_host_slots, host_slack_bytes) = if linked {
            match budget.host {
                Some(_) => {
                    if draft.host_left(charge.charge(), budget, 0)? <= 0 {
                        (0, Some(0))
                    } else {
                        let base_host_slots = match draft
                            .bank()
                            .host_ceiling()
                            .filter(|&ceiling| ceiling > 0 && !draft.bank().whole())
                        {
                            Some(ceiling) => {
                                let bank = draft.bank();
                                let host_charge = |slots: u64| {
                                    bank.host_charge(slots).map_err(PlanError::ResourcePlanning)
                                };
                                let points = rising(0, ceiling, &host_charge)?;
                                let mut most = points[0];
                                for &host in &points {
                                    if draft.host_left(charge.charge(), budget, host)? < 0 {
                                        break;
                                    }
                                    most = host;
                                }
                                most
                            }
                            None => 0,
                        };
                        let left_above_tier = draft.host_left(charge.charge(), budget, base_host_slots)?;
                        let left_above_prefill = budget.host_left(&draft, charge.charge(), idle_host)?;
                        (base_host_slots, Some(left_above_tier.min(left_above_prefill).max(0) as u64))
                    }
                }
                None => (0, None),
            }
        } else if !draft.bank().mapped_bank {
            let topology = draft.device.topology();
            let executor = &draft.device.executor;
            let heap_bytes = |contract| {
                let mut seen = Vec::new();
                executor
                    .placement(contract)
                    .iter()
                    .filter_map(|&id| match topology.kind(id)?.memory() {
                        seismic::KindMemory::Heap { index, bytes, .. } if !seen.contains(&index) => {
                            seen.push(index);
                            Some(bytes)
                        }
                        _ => None,
                    })
                    .sum::<u64>()
            };
            let upload_heap_bytes = heap_bytes(seismic::Contract::Upload);
            let slack = if upload_heap_bytes > 0 {
                let upload_cap = (upload_heap_bytes * 9 / 10).min(budget.device.available);
                let device_heap_bytes = heap_bytes(seismic::Contract::DeviceOnly);
                let unmapped_device_cap = device_heap_bytes.saturating_sub(upload_heap_bytes);
                let c = charge.charge();
                let mapped_used = c
                    .weight_demand
                    .upload
                    .saturating_add(c.weight_demand.shared)
                    .saturating_add(c.idle_class_demand.upload)
                    .saturating_add(c.idle_class_demand.shared);
                let device_spill = c
                    .weight_demand
                    .device
                    .saturating_add(c.state_bytes)
                    .saturating_add(c.idle_class_demand.device)
                    .saturating_sub(unmapped_device_cap * 85 / 100);
                upload_cap
                    .saturating_sub(mapped_used)
                    .saturating_sub(device_spill)
                    .min(upload_cap / 2)
            } else {
                0
            };
            (0, Some(slack))
        } else {
            (0, None)
        };
        let widened_bank = draft
            .bank()
            .with_capacity_neutral_conveyor(host_slack_bytes, Some(budget.max_allocation_bytes));
        if widened_bank.conveyor_records() == draft.bank().conveyor_records() {
            return Ok((draft, charge));
        }
        let base_bytes = charge
            .charge()
            .store_demands(draft.device.topology(), draft.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let places = draft.bank().places;
        let mut load = (*draft.load).clone();
        load.bank = Some(widened_bank);
        let programs = load.program_plan(definition, draft.policy.codec)?;
        let widened_draft = draft.with_load_and_programs(load, programs).with_chain(places)?;
        let widened_charge = held.charge(definition, &widened_draft, budget)?;
        let widened_bytes = widened_charge
            .charge()
            .store_demands(widened_draft.device.topology(), widened_draft.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let vram_ok = widened_bytes <= base_bytes && widened_draft.bank().slots == draft.bank().slots;
        let alloc_ok = budget.single_allocation_shortfall(widened_charge.charge()).is_none();
        let host_ok = if linked {
            widened_draft.host_left(widened_charge.charge(), budget, base_host_slots)? >= 0
                && budget.host_left(&widened_draft, widened_charge.charge(), idle_host)? >= 0
        } else {
            true
        };
        if vram_ok && alloc_ok && host_ok {
            Ok((widened_draft, widened_charge))
        } else {
            Ok((draft, charge))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_bank_at<C: HeldCharge, T, E: From<PlanError>>(
        bank_ceiling: &BankCeiling,
        pass: PassLaunches,
        direct_prefill_once: bool,
        pass_chunk_div: u64,
        pass_experts_shared: bool,
        elide_shortlist: bool,
        idle_host: u64,
        priced: u64,
        definition: &ModelDefinition,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let BankCeiling { whole, ceiling, .. } = bank_ceiling;
        let ceiling = *ceiling;
        let bank = whole.bank();
        let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
        let points = rising(bank.floor(), ceiling, &reserved)?;
        // The mandatory part: what the load holds whatever it releases.
        let mandatory = whole.resized_with(
            points[0],
            ceiling,
            pass,
            direct_prefill_once,
            pass_chunk_div,
            pass_experts_shared,
            elide_shortlist,
            definition,
        )?;
        let floor_charge = held.charge(definition, &mandatory, budget)?.charge().clone();
        // Host memory that admits not even the tier's floor streams nothing,
        // whatever the device holds.
        if let Some(short) = mandatory.host_short(&floor_charge, budget)? {
            return Ok(Err(short));
        }
        if let Some(deficit_bytes) = budget.single_allocation_shortfall(&floor_charge) {
            return Ok(Err(NoBank::Short {
                resource: crate::ResourceKind::DeviceMemory,
                deficit_bytes,
                required: floor_charge.largest_single_allocation_bytes,
                available: budget.max_allocation_bytes,
                single_allocation: true,
            }));
        }
        let mandatory_bytes = floor_charge
            .store_demands(mandatory.device.topology(), mandatory.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        assert_eq!(mandatory_bytes, priced, "invariant violated: a pass of {pass:?} certifies to other bytes than it is priced at");
        let room = budget.room(&mandatory, &floor_charge)?;
        let elastic_budget = budget.for_elastic_bank();
        let elastic_room = elastic_budget.room(&mandatory, &floor_charge)?;
        let elastic_fits_floor = mandatory_bytes <= elastic_budget.device.available;
        let short_error = |draft: &Self, charge: &AssessmentMemoryCharge, deficit_bytes: NonZeroU64| -> Result<NoBank, PlanError> {
            let fit = if budget.live_below_capacity() && budget.fits_capacity(draft, charge)? {
                budget.fit_startup(draft, charge)?
            } else {
                budget.fit_whole(draft, charge)?
            };
            Ok(NoBank::Short {
                resource: limiting_resource(fit.limiting),
                deficit_bytes,
                required: fit.limiting_required,
                available: fit.limiting_available,
                single_allocation: fit.single_allocation_short,
            })
        };
        // A draft of `slots` under `ceiling`, its charge, and what it leaves
        // of the room (`Ok`) or how far it exceeds it (`Err`). Mandatory bank
        // floor (`points[0]`) is admitted against full `budget`; elastic slots
        // above the floor are bounded by `budget.for_elastic_bank()`.
        let charged = |held: &mut HeldCharges<C>, slots: u64, ceiling: u64| -> Result<_, E> {
            let draft = whole.resized_with(
                slots,
                ceiling,
                pass,
                direct_prefill_once,
                pass_chunk_div,
                pass_experts_shared,
                elide_shortlist,
                definition,
            )?;
            let charge = held.charge(definition, &draft, budget)?;
            let grown = charge
                .charge()
                .store_demands(draft.device.topology(), draft.device.executor())
                .map_err(PlanError::ResourcePlanning)?
                .allocation_bytes()
                .saturating_sub(mandatory_bytes);
            let left = if slots == points[0] {
                match room.checked_sub(grown) {
                    Some(left) => Ok(left),
                    None => Err(grown - room),
                }
            } else if !elastic_fits_floor {
                Err(mandatory_bytes
                    .saturating_add(grown)
                    .saturating_sub(elastic_budget.device.available))
            } else {
                match elastic_room.checked_sub(grown) {
                    Some(left) => Ok(left),
                    None => Err(grown - elastic_room),
                }
            };
            Ok((draft, charge, left))
        };
        // The most slots whose reservation the elastic bank room holds
        // (including any slack where Phase A or Phase B1 exceeds Phase B2 at
        // the bank's floor), each found short by its real charge giving up a step.
        let slack = floor_charge
            .bank_growth_slack(mandatory.device.topology(), mandatory.device.executor())
            .map_err(PlanError::ResourcePlanning)?;
        let most = if elastic_fits_floor {
            slots_within(elastic_room.saturating_add(slack), (points[0], ceiling), &reserved)?
        } else {
            points[0]
        };
        let mut at = points
            .iter()
            .position(|&slots| slots == most)
            .expect("invariant violated: the most slots a room holds end a charge level");
        loop {
            let slots = points[at];
            let (draft, charge) = match charged(held, slots, ceiling)? {
                (draft, charge, Ok(_)) => (draft, charge),
                (draft, charge, Err(excess)) if at == 0 => {
                    let deficit = NonZeroU64::new(excess).expect("a nonzero excess");
                    return Ok(Err(short_error(&draft, charge.charge(), deficit)?));
                }
                (_, _, Err(_)) => {
                    at -= 1;
                    continue;
                }
            };
            let (draft, charge) =
                Self::widen_conveyor_capacity_neutral(draft, charge, idle_host, definition, held, budget)?;
            let deficit = match confirm(&draft, charge.charge())? {
                Ok(found) => return Ok(Ok((draft, charge, found))),
                Err(deficit) if at == 0 => {
                    return Ok(Err(short_error(&draft, charge.charge(), deficit)?));
                }
                Err(deficit) => deficit,
            };
            // The bank gives up at least the bytes the plan is short.
            let kept = reserved(slots)?.saturating_sub(deficit.get());
            let mut fewer = 0;
            for (index, &slots) in points[..at].iter().enumerate() {
                if reserved(slots)? <= kept {
                    fewer = index;
                }
            }
            at = fewer;
        }
    }

    /// The tile-saturated prompt-group pass ceiling for a whole (non-streamed)
    /// plan, as a [`PassLaunches`].
    fn whole_pass_cap(&self, definition: &ModelDefinition) -> Result<PassLaunches, PlanError> {
        let max = usize::try_from(self.whole_places(definition)?)
            .ok()
            .and_then(std::num::NonZeroUsize::new)
            .expect("invariant violated: whole_places is at least one launch");
        Ok(PassLaunches::new(max))
    }

    /// The tile-saturation prompt-group pass floor for a streamed (partial)
    /// expert bank: enough launches to amortize grouped-GEMM tile padding
    /// across 8 tiles per expert (`8 * whole_places`, clamped to `[16, 32]`
    /// launches, never below `whole_places`, and capped by
    /// `prompt_places(definition)`). Passes up to this floor are evaluated
    /// purely by the cost model; passes above it are additionally gated on
    /// `serving_room` working-set share, bank slot retention, and
    /// `2 * evicted_bytes <= unresident_bytes` so high-memory hosts amortize
    /// cold-expert storage I/O over long prompts without letting 1M-context
    /// arenas cannibalize the resident expert bank (#378, #645).
    fn streamed_tile_pass_floor(&self, definition: &ModelDefinition) -> Result<PassLaunches, PlanError> {
        let whole = self.whole_places(definition)?;
        let cap = whole
            .saturating_mul(8)
            .clamp(16, 32)
            .max(whole)
            .min(self.prompt_places(definition))
            .max(1);
        let max = usize::try_from(cap)
            .ok()
            .and_then(std::num::NonZeroUsize::new)
            .expect("invariant violated: streamed_tile_pass_floor is at least one launch");
        Ok(PassLaunches::new(max))
    }

    /// The chains a plan holding its experts whole may run, longest first,
    /// starting from its tile-saturated [`Self::whole_places`] and halving
    /// down to one launch, where `bound.limit` holds its unbanked weights.
    fn whole_chains(&self, definition: &ModelDefinition, bound: HeldBound) -> Result<Option<Vec<u64>>, PlanError> {
        if let Some(limit) = bound.limit {
            let split_host = matches!(self.device.host, Some(HostTier::Linked));
            let measure = |load: &ModelLoadPlan| match limit {
                WeightBound::Cap(_) => weight_bytes(load),
                WeightBound::Room(_) => device_weight_bytes(load, split_host),
            };
            let bytes = if self.load.bank.is_some() {
                measure(&self.load.clone().unbanked())?
            } else {
                measure(&self.load)?
            };
            if bytes > limit.bytes() {
                return Ok(None);
            }
        }
        let mut places = vec![self.whole_places(definition)?];
        while let Some(&last) = places.last().filter(|&&last| last > 1) {
            places.push(last.div_ceil(2));
        }
        Ok(Some(places))
    }

    /// The draft with its experts held whole: its prompt groups chain up to
    /// [`Self::whole_places`] launches.
    pub(crate) fn held_whole(&self, definition: &ModelDefinition) -> Result<Self, PlanError> {
        self.held_whole_at(definition, self.whole_places(definition)?)
    }

    /// The most launches a prompt group of a whole (non-streamed) plan chains:
    /// enough launches to fill one grouped-GEMM tile
    /// ([`magnitude_cost_model::ROUTED_TILE_ROWS`]) per expert at the sparsest
    /// routed layer (`ceil(experts * ROUTED_TILE_ROWS / (selected * max_launch_rows))`),
    /// capped by `prompt_places(definition)`. Beyond one tile per expert, a
    /// whole model has zero streaming misses to amortize, so larger passes
    /// only grow the workspace arena linearly with context length.
    fn whole_places(&self, definition: &ModelDefinition) -> Result<u64, PlanError> {
        let launch_rows = (self.policy.limits.max_launch_rows as u64).max(1);
        let needed = super::bank::routed_layers(definition)
            .map(|(_, _, routed)| super::bank::whole_tile_launches(routed.experts, routed.selected, launch_rows))
            .max();
        Ok(match needed {
            Some(launches) => launches.min(self.prompt_places(definition)).max(1),
            None => 1,
        })
    }

    /// The draft with its experts held whole, its prompt groups chaining up
    /// to `places` launches.
    fn held_whole_at(&self, definition: &ModelDefinition, places: u64) -> Result<Self, PlanError> {
        if self.load.bank.is_none() {
            return self.clone().with_chain(places);
        }
        let load = self.load.clone().unbanked();
        let programs = load.program_plan(definition, self.policy.codec)?;
        self.with_load_and_programs(load, programs).with_chain(places)
    }

    /// The draft holding its experts as `held` does, a plan of the same
    /// target that differs from this one only in its drafter (this one the
    /// target's plain plan, `held` the plan that drafts): through the same
    /// bank at the same slots, ceiling and host tier, or whole beside it. A
    /// bank is of the target's weights alone, so the bank built here is
    /// `held`'s, which is asserted. The one way to price a drafter: the two
    /// plans' charges at one holding of the experts.
    pub fn holding_as(&self, definition: &ModelDefinition, held: &Self) -> Result<Self, PlanError> {
        let draft = match held.load.bank.as_ref() {
            None => self.held_whole_at(definition, held.policy.limits.chain_capacity.get() as u64)?,
            Some(bank) => {
                let load = self.load.clone().banked_as(definition, bank, bank.window_slots())?;
                let programs = load.program_plan(definition, self.policy.codec)?;
                self.with_load_and_programs(load, programs).with_chain(bank.places)?
            }
        };
        assert_eq!(draft.load.bank, held.load.bank, "a plain plan's bank differs from its drafted plan's");
        assert_eq!(
            draft.policy.limits, held.policy.limits,
            "a plain plan's limits differ from its drafted plan's"
        );
        Ok(draft)
    }

    /// This drafted plan stripped of its drafter component, policy, and
    /// program slots, keeping its target weights, expert bank (if any), and
    /// limits intact: identical to `ExecutionPlanner::prepare` on the plain
    /// definition followed by [`Self::holding_as`], without re-planning every
    /// target weight from scratch.
    pub fn without_drafter(&self, plain_definition: &ModelDefinition) -> Result<Self, PlanError> {
        if plain_definition.draft.is_some() {
            return Err(PlanError::Topology(
                "without_drafter requires a plain model definition without a drafter",
            ));
        }
        let mut load = (*self.load).clone();
        load.head = None;
        load.target
            .retain(|weight| weight.component.kind != ArtifactComponentKind::Draft);
        load.unplaced_output.retain(|weight| {
            weight.component.kind != ArtifactComponentKind::Draft
                && !matches!(
                    weight.role.scope,
                    magnitude_family_contracts::WeightScope::HeadBlock(_)
                )
        });
        for weight in &mut load.target {
            if let super::Holding::Streamed(rows) = &mut weight.holding {
                if matches!(rows.fill, super::TableFill::Imported(_)) {
                    let slots = weight
                        .shape
                        .first()
                        .copied()
                        .and_then(|total| total.checked_sub(rows.landing_rows))
                        .ok_or(PlanError::Arithmetic("streamed table slots underflow"))?;
                    let plain_selected_rows =
                        magnitude_batching::row_class(self.policy.limits.max_selected_rows)
                            .ok_or_else(|| {
                                PlanError::InvalidDefinition(format!(
                                    "{} selected rows have no row class",
                                    self.policy.limits.max_selected_rows
                                ))
                            })? as u64;
                    let tile = weight.resident.tile_rows();
                    let landing_rows = plain_selected_rows.div_ceil(tile) * tile;
                    weight.shape[0] = slots + landing_rows;
                    weight.resident_bytes =
                        super::weights::representation_bytes(weight.resident, &weight.shape)
                            .map_err(PlanError::InvalidDefinition)?;
                    rows.landing_rows = landing_rows;
                    rows.fill = super::TableFill::Imported(super::TableFlights {
                        flights: self.policy.limits.flights(),
                        lanes: 1,
                        fronts: false,
                    });
                }
            }
        }
        load.readout_candidates.clear();
        load.rebuild_role_index();
        if self.policy.path == ExecutionPath::Native
            && crate::programs::graph::readout::reads_progressive_heads(self.device.backend)
                .map_err(PlanError::ResourcePlanning)?
        {
            load = load
                .with_readout_candidates(plain_definition)
                .map_err(PlanError::InvalidDefinition)?;
        }
        let programs = load.program_plan(plain_definition, self.policy.codec)?;
        Ok(Self {
            device: self.device.clone(),
            components: ComponentPlan {
                target: self.components.target,
                head: None,
                vision: self.components.vision,
            },
            load: Box::new(load),
            programs: Box::new(programs),
            capabilities: CapabilityPlan {
                max_draft_proposals: None,
                vision: self.capabilities.vision,
            },
            policy: ResolvedPolicy {
                path: self.policy.path,
                method: PlannedMethod::Plain,
                codec: self.policy.codec,
                selection: ComponentSelection {
                    head: false,
                    vision: self.policy.selection.vision,
                },
                limits: self.policy.limits,
            },
            forbid_drafter_parking: self.forbid_drafter_parking,
        })
    }

    /// A test draft whose target weights load through `substrate`'s expert
    /// bank at `slots` under `ceiling` (with `host_slots`, `host_cap`, and no
    /// CPU sites), keeping its resident `ProgramPlan` so CPU tests exercise
    /// banked residency (`import_whole`, empty and populated host-tier
    /// slices, and multi-slab home views) without needing a GPU.
    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn test_bank_substrate(
        backend: seismic::BackendName,
        host: super::bank::HostTier,
    ) -> super::bank::BankSubstrate {
        super::bank::BankSubstrate {
            backend,
            allocations: seismic::NativeAllocations::EXACT,
            host,
            has_side_queue: backend.fills_beside_compute(),
            wddm: false,
            site_workers: 1,
            mapped_bank: matches!(host, super::bank::HostTier::Unified(_)),
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn with_test_bank(
        &self,
        definition: &ModelDefinition,
        substrate: super::bank::BankSubstrate,
        slots: u64,
        ceiling: u64,
        host_slots: u64,
        host_cap: Option<u64>,
    ) -> Result<Self, PlanError> {
        let mut load = self
            .load
            .clone()
            .unbanked()
            .with_decode_rows(self.bank_decode_rows())
            .with_head_steps(self.policy.method.head_steps())
            .with_expert_bank(definition, ceiling, None, 1, self.policy.limits.flights(), substrate)?
            .with_bank_slots(slots, ceiling)?;
        let bank = load.bank.as_mut().expect("the load was just banked");
        bank.host_slots = host_slots;
        bank.host_cap = host_cap;
        let refused = (0..bank.layers().len())
            .map(|_| super::bank::LayerSite::Refused("test".into()))
            .collect();
        *bank = bank
            .clone()
            .with_sites(refused)
            .map_err(PlanError::ResourcePlanning)?;
        let programs = load.program_plan(definition, self.policy.codec)?;
        Ok(Self {
            load: Box::new(load),
            programs: Box::new(programs),
            ..self.clone()
        })
    }

    /// The draft with prompt groups of up to `chain` launches.
    fn with_chain(mut self, chain: u64) -> Result<Self, PlanError> {
        self.policy.limits.chain_capacity = usize::try_from(chain)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or(PlanError::Arithmetic("a prompt group's chain exceeds usize"))?;
        Ok(self)
    }

    /// The most launches a prompt group chains: every chunk of a
    /// whole-context prompt.
    fn prompt_places(&self, definition: &ModelDefinition) -> u64 {
        definition
            .decoder
            .context_limit
            .div_ceil(self.policy.limits.max_launch_rows as u64)
    }

    /// The bank of a draft that streams its experts.
    fn bank(&self) -> &super::ExpertBankPlan {
        self.load.bank.as_ref().expect("a streamed plan holds its bank")
    }

    /// The draft committing `slots` of its expert bank and `host_slots` of its
    /// host tier at the load, its ceiling kept ([`ModelLoadPlan::with_load_slots`]):
    /// what the target import's claim admits of the slots planned.
    pub fn with_load_slots(self, slots: u64, host_slots: u64) -> Result<Self, PlanError> {
        Ok(Self {
            load: Box::new(self.load.with_load_slots(slots, host_slots)?),
            ..self
        })
    }

    /// Cap physically backed tail decode-stage scratch slots per group to `cap`.
    pub fn with_decode_stage_cap(self, cap: u64) -> Result<Self, PlanError> {
        Ok(Self {
            load: Box::new(self.load.with_decode_stage_cap(cap)?),
            ..self
        })
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn with_load_for_test(self, load: ModelLoadPlan) -> Self {
        Self { load: Box::new(load), ..self }
    }

    pub fn admit(self, resources: ResourcePlan) -> Result<ExecutionPlan, PlanError> {
        let planned_weight_bytes = resources
            .bytes()
            .target_weights
            .checked_add(resources.bytes().head_weights)
            .and_then(|bytes| bytes.checked_add(resources.bytes().vision_weights))
            .ok_or(PlanError::Arithmetic("resident weight byte count overflow"))?;
        if planned_weight_bytes == 0 {
            return Err(PlanError::Topology(
                "resource plan has no resident target weights",
            ));
        }
        let largest_allocation = resources
            .largest_single_allocation()
            .map_err(PlanError::ResourcePlanning)?
            .max(
                self.load
                    .largest_single_device_allocation()
                    .map_err(PlanError::ResourcePlanning)?,
            );
        if largest_allocation > self.device.max_allocation_bytes {
            return Err(PlanError::Resource(crate::CapacityError::new(
                crate::ResourceKind::DeviceMemory,
                largest_allocation,
                self.device.max_allocation_bytes,
            )));
        }
        Ok(ExecutionPlan {
            device: self.device,
            components: self.components,
            load: self.load,
            programs: self.programs,
            resources: Box::new(resources),
            capabilities: self.capabilities,
            policy: self.policy,
        })
    }
}

impl ExecutionPlan {
    /// The plan of a component that opens no expert bank
    /// ([`ModelLoadPlan::without_expert_bank`]).
    pub fn without_expert_bank(self) -> Self {
        Self { load: Box::new(self.load.without_expert_bank()), ..self }
    }

    /// The plan committing `slots` of its expert bank and `host_slots` of its
    /// host tier at the load, its ceiling kept ([`ModelLoadPlan::with_load_slots`]).
    pub fn with_load_slots(self, slots: u64, host_slots: u64) -> Result<Self, PlanError> {
        Ok(Self { load: Box::new(self.load.with_load_slots(slots, host_slots)?), ..self })
    }

    /// Cap physically backed tail decode-stage scratch slots per group to `cap`.
    pub fn with_decode_stage_cap(self, cap: u64) -> Result<Self, PlanError> {
        Ok(Self { load: Box::new(self.load.with_decode_stage_cap(cap)?), ..self })
    }

    pub fn device(&self) -> &PlannedDevice {
        &self.device
    }

    pub fn components(&self) -> &ComponentPlan {
        &self.components
    }

    pub fn weights(&self) -> impl Iterator<Item = &WeightPlan> {
        self.load.weights()
    }

    pub fn load(&self) -> &ModelLoadPlan {
        &self.load
    }

    #[cfg(test)]
    pub(crate) fn set_test_prefill_idle_class_bytes(&mut self, bytes: u64) {
        if let Some(bank) = self.load.bank.as_mut() {
            bank.prefill_idle_class_bytes = bytes;
        }
    }

    pub fn programs(&self) -> &ProgramPlan {
        &self.programs
    }

    pub fn resources(&self) -> &ResourcePlan {
        &self.resources
    }

    pub fn capabilities(&self) -> CapabilityPlan {
        self.capabilities
    }

    pub fn policy(&self) -> &ResolvedPolicy {
        &self.policy
    }

    /// Upper bound on uncompleted command buffers this load can keep live on
    /// the device's ordered command queue at once.
    pub fn command_buffer_capacity(&self) -> usize {
        command_buffer_capacity(&self.programs, &self.load, self.policy.limits())
    }
}

/// Exact upper bound on uncompleted command buffers a load can keep live on a
/// device's single ordered command queue at once.
///
/// Derived from the plan's own owners with zero chosen constants:
/// - Per-step target decode: `SubmissionChunks::count(blocks + 2)` base
///   submissions (entry + blocks + exit) + `host_tables` gate cuts + per
///   streamed layer `2` cuts (`1` host-gate `wait_event` cut + `1` AGX
///   indirect-dispatch cut) + `1` site-gate cut per CPU-sited layer.
/// - Pipelined target decode: `decode_step_cbs * limits.flights().groups()`.
/// - Streamed/chained prefill: `SubmissionChunks::count_prefill(places * (blocks + 2))`
///   base submissions + `places * host_tables` gate cuts + per streamed layer
///   `fill_places * (windows * (1 + 2 * window_rounds + 1 + has_host_tier) + 1)`
///   fill/cut CBs (where `fill_places = 1` under `tier_copy_dma` and `places`
///   when fills run per-place on the compute queue, e.g. Metal) +
///   `(groups - 1) * decode_step_cbs` for any concurrent pipelined step.
/// - Concurrent non-target submissions from `limits.class_slots(places,
///   fronts)`: readout + drafter (if enabled) + vision (if enabled) + state +
///   `1` synchronous staging/service CB.
fn command_buffer_capacity(
    programs: &ProgramPlan,
    load: &ModelLoadPlan,
    limits: ResourceLimits,
) -> usize {
    use crate::programs::native_target::SubmissionChunks;

    let groups = limits.flights().groups();
    let blocks = programs.target().blocks().len();
    let host_tables = load.host_tables().len();
    let bank = load.expert_bank();
    let places = bank.map_or(limits.chain_capacity.get(), |bank| {
        usize::try_from(bank.places).unwrap_or(usize::MAX)
    });

    let runs_per_step = blocks.saturating_add(2);
    let decode_chunks = SubmissionChunks::count(runs_per_step);
    let streamed_decode_cuts = bank.map_or(0, |bank| {
        let layers = bank.layers().len();
        let sited = (0..layers).filter(|&layer| bank.sited(layer)).count();
        layers.saturating_mul(2).saturating_add(sited)
    });
    let decode_step_cbs = decode_chunks
        .saturating_add(host_tables)
        .saturating_add(streamed_decode_cuts);
    let decode_in_flight = decode_step_cbs.saturating_mul(groups);

    let chain_runs = places.saturating_mul(runs_per_step);
    let chain_chunks = SubmissionChunks::count_prefill(chain_runs);
    let streamed_chain_cuts = bank.map_or(0, |bank| {
        let layers = bank.layers().len();
        let windows = usize::try_from(bank.windows()).unwrap_or(usize::MAX);
        let rounds = usize::try_from(bank.window_rounds()).unwrap_or(usize::MAX);
        let tier_indirect = usize::from(bank.host_slots > 0);
        let per_window = 1usize
            .saturating_add(rounds.saturating_mul(2))
            .saturating_add(1)
            .saturating_add(tier_indirect);
        let per_layer = windows.saturating_mul(per_window).saturating_add(1);
        // On backends where `OnceStage::Fill` shares the compute queue
        // (`!tier_copy_dma`, e.g. Metal), `run_sets` submits one fill (with
        // pre-fill flush + round cuts) per chain place per window per layer.
        let fill_places = if bank.tier_copy_dma() { 1 } else { places };
        layers.saturating_mul(fill_places).saturating_mul(per_layer)
    });
    let chain_in_flight = chain_chunks
        .saturating_add(places.saturating_mul(host_tables))
        .saturating_add(streamed_chain_cuts)
        .saturating_add(decode_step_cbs.saturating_mul(groups.saturating_sub(1)));

    let target_cbs = decode_in_flight.max(chain_in_flight);

    let slots = limits.class_slots(places, load.chains_front());
    let readout_cbs = slots.readout.activations;
    let drafter_cbs = if programs.head().is_some() || programs.draft().is_some() {
        slots.head.activations
    } else {
        0
    };
    let vision_cbs = usize::from(programs.vision().is_some());
    let state_cbs = slots.state.activations;
    let service_cbs = 1;

    target_cbs
        .saturating_add(readout_cbs)
        .saturating_add(drafter_cbs)
        .saturating_add(vision_cbs)
        .saturating_add(state_cbs)
        .saturating_add(service_cbs)
}

/// Structural key for a cached banked charge: every field of a draft's bank
/// and policy that [`AssessmentMemoryCharge::at_bank_slots`] cannot derive
/// from a previously certified charge.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BankChargeKey {
    pass: PassLaunches,
    direct_prefill_once: bool,
    pass_chunk_div: u64,
    pass_experts_shared: bool,
    has_draft_shortlist: bool,
    streamed_embedding: bool,
    resident: bool,
    may_hold_homes: bool,
    places: u64,
    mapped_bank: bool,
    vram_stage_bytes: u64,
    window_slots: u64,
    decode_rows: u64,
    paths: super::BankPaths,
    sites: super::BankSites,
    limits: ResourceLimits,
    method: PlannedMethod,
}

/// Structural key for a cached whole-plan charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WholeChargeKey {
    limits: ResourceLimits,
    method: PlannedMethod,
    device_available: u64,
    streamed_embedding: bool,
}

/// The charge of each way [`ExecutionPlanDraft::with_held_experts`] holds
/// a draft's experts, once charged: through a bank, at whatever slots, or
/// whole. A bank search's plans differ only in their slots, whose charges
/// follow from any one's ([`AssessmentMemoryCharge::at_bank_slots`]), and a
/// whole plan is the one its draft's experts held whole make at one chain,
/// so each way is charged from its structure
/// ([`crate::assessment::StructuralCharge`]) once in a search, as a `C` ([`HeldCharge`]).
#[derive(Clone, Debug)]
pub struct HeldCharges<C = AssessmentMemoryCharge> {
    /// A bank's, by the structural inputs its certification depended on.
    banked: Option<(BankChargeKey, C)>,
    /// A whole plan's, by the policy limits (including chain launches) and
    /// method it was certified at.
    whole: Option<(WholeChargeKey, C)>,
}

impl<C> Default for HeldCharges<C> {
    fn default() -> Self {
        Self { banked: None, whole: None }
    }
}

/// What a search keeps of each way's charge ([`HeldCharges`]): the charge,
/// and what else its structure's one certification gives.
pub trait HeldCharge: Clone {
    /// The charge of `draft`, from its structure, priced against `budget`.
    fn of(definition: &ModelDefinition, draft: &ExecutionPlanDraft, budget: &super::MemoryBudget) -> Result<Self, PlanError>;

    fn charge(&self) -> &AssessmentMemoryCharge;

    /// This, of a draft of the same structure whose charge is `charge`.
    fn at(self, charge: AssessmentMemoryCharge) -> Self;
}

impl HeldCharge for AssessmentMemoryCharge {
    fn of(definition: &ModelDefinition, draft: &ExecutionPlanDraft, budget: &super::MemoryBudget) -> Result<Self, PlanError> {
        draft.memory_charge_for_budget(definition, budget)
    }

    fn charge(&self) -> &AssessmentMemoryCharge {
        self
    }

    fn at(self, charge: AssessmentMemoryCharge) -> Self {
        charge
    }
}

impl<C: HeldCharge> HeldCharges<C> {
    /// The charge of `draft`, of its way of holding its experts, priced against `budget`.
    fn charge(&mut self, definition: &ModelDefinition, draft: &ExecutionPlanDraft, budget: &super::MemoryBudget) -> Result<C, PlanError> {
        let Some(bank) = draft.load.bank.as_ref() else {
            let structure = WholeChargeKey {
                limits: draft.policy.limits,
                method: draft.policy.method,
                device_available: budget.available(),
                streamed_embedding: draft.load.has_streamed_embedding(),
            };
            return match &self.whole {
                Some((of, whole)) if *of == structure => Ok(whole.clone()),
                _ => Ok(self.whole.insert((structure, C::of(definition, draft, budget)?)).1.clone()),
            };
        };
        let structure = BankChargeKey {
            pass: bank.pass,
            direct_prefill_once: bank.direct_prefill_once,
            pass_chunk_div: bank.pass_chunk_div,
            pass_experts_shared: bank.pass_experts_shared,
            has_draft_shortlist: draft.load.has_draft_shortlist(),
            streamed_embedding: draft.load.has_streamed_embedding(),
            resident: bank.resident,
            may_hold_homes: bank.may_hold_homes(),
            places: bank.places,
            mapped_bank: bank.mapped_bank,
            vram_stage_bytes: bank.vram_stage_bytes().map_err(PlanError::ResourcePlanning)?,
            window_slots: bank.window_slots(),
            decode_rows: bank.decode_rows(),
            paths: bank.paths,
            sites: bank.sites.clone(),
            limits: draft.policy.limits,
            method: draft.policy.method,
        };
        match &self.banked {
            Some((of, held)) if *of == structure => {
                let charge = held
                    .charge()
                    .clone()
                    .at_bank_slots(&draft.load, draft.device.backend(), budget)
                    .map_err(PlanError::ResourcePlanning)?;
                Ok(held.clone().at(charge))
            }
            _ => Ok(self.banked.insert((structure, C::of(definition, draft, budget)?)).1.clone()),
        }
    }
}

/// A charge's refusal as planning's: a kernel domain the graphs violate is
/// the plan's.
fn charge_error(error: crate::assessment::AssessmentError) -> PlanError {
    match error {
        crate::assessment::AssessmentError::Graph(crate::GraphError::KernelDomain(violation)) => {
            PlanError::KernelDomain(violation)
        }
        error => PlanError::ResourcePlanning(error.to_string()),
    }
}

/// A draft and the checked memory charge of it at the model's context
/// (`assessment::execution_memory_charge`): what planning confirmed of it,
/// which a load reads rather than charging it again.
#[derive(Clone, Debug)]
pub struct ChargedDraft<C = AssessmentMemoryCharge> {
    draft: ExecutionPlanDraft,
    charge: C,
}

impl ChargedDraft {
    /// `draft` with its charge (`assessment::execution_memory_charge`).
    pub fn of(definition: &ModelDefinition, draft: ExecutionPlanDraft) -> Result<Self, PlanError> {
        let charge = draft.memory_charge(definition)?;
        Ok(Self { draft, charge })
    }

}

impl<C: HeldCharge> ChargedDraft<C> {
    pub fn draft(&self) -> &ExecutionPlanDraft {
        &self.draft
    }

    pub fn charge(&self) -> &AssessmentMemoryCharge {
        self.charge.charge()
    }

    pub fn into_draft(self) -> ExecutionPlanDraft {
        self.draft
    }
}

/// Why a load's experts are held in no plan ([`ExecutionPlanDraft::with_held_experts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoBank {
    /// The plan's experts cannot stream.
    Unstreamed(UnstreamedExperts),
    /// The load's own `bound` is below the weights the plan `needed` at the
    /// bank's floor.
    Bound { bound: WeightBound, needed: u64 },
    /// The plan at the bank's floor is still `deficit_bytes` short (`required`
    /// against live `available` room in `resource`).
    Short {
        resource: crate::ResourceKind,
        deficit_bytes: NonZeroU64,
        required: u64,
        available: u64,
        single_allocation: bool,
    },
}

/// A planning refusal that the experts cannot stream as [`NoBank`]; any
/// other as the failure it is.
fn unstreamed<T, E: From<PlanError>>(error: PlanError) -> Result<Result<T, NoBank>, E> {
    match error {
        PlanError::Unstreamed(reason) => Ok(Err(NoBank::Unstreamed(reason))),
        error => Err(error.into()),
    }
}

/// A load's own bound on its weights, one kind at once
/// (`ModelPolicy::weight_bound`): a weight cap bounds every weight byte the
/// load holds, wherever it lies, its host tier's among them; a device room
/// bounds only what the device holds, so a discrete GPU's host tier is left
/// to host memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightBound {
    /// A cap on every weight byte the load holds, in bytes.
    Cap(u64),
    /// A bound on the weight bytes the device holds, in bytes.
    Room(u64),
}

impl WeightBound {
    /// The bound's bytes, whichever its kind.
    pub fn bytes(self) -> u64 {
        match self {
            Self::Cap(bytes) | Self::Room(bytes) => bytes,
        }
    }
}

impl std::fmt::Display for WeightBound {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cap(bytes) => write!(formatter, "a weight cap of {bytes} bytes"),
            Self::Room(bytes) => write!(formatter, "a device room of {bytes} bytes"),
        }
    }
}

/// What bounds the weights a plan holds its experts in: always the
/// device's room for them, which no plan's bank exceeds, and the load's own
/// bound where it has one ([`WeightBound`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldBound {
    /// The device's room for the load's weights, in bytes.
    room: u64,
    /// The load's own bound (`ModelPolicy::weight_bound`).
    limit: Option<WeightBound>,
}

/// Weight footprint priced at one bank slot count for [`resolve_ceiling`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CeilingPrice {
    /// Bytes in the device's own memory store (`DeviceRam` on split GPUs,
    /// unified memory on unified hosts), bounded by `HeldBound::room` and
    /// `WeightBound::Room`.
    device: u64,
    /// Total weight bytes held by the load (`device + upload + shared`),
    /// bounded by `WeightBound::Cap`.
    total: u64,
}

impl HeldBound {
    /// The bound of a load under its own `limit`, when it has one, on a
    /// device of `room` bytes for its weights.
    pub fn of(limit: Option<WeightBound>, room: u64) -> Self {
        Self { room, limit }
    }

    /// The bound of `room` bytes of the device for a load's weights alone.
    pub fn room(room: u64) -> Self {
        Self { room, limit: None }
    }

    /// Whether `price` fits within both `self.room` and any explicit `self.limit`.
    fn admits(self, price: CeilingPrice) -> bool {
        price.device <= self.room && self.admits_limit(price)
    }

    /// Whether `price` satisfies the load's explicit `self.limit` (if any).
    fn admits_limit(self, price: CeilingPrice) -> bool {
        match self.limit {
            None => true,
            Some(WeightBound::Room(limit)) => price.device <= limit,
            Some(WeightBound::Cap(limit)) => price.total <= limit,
        }
    }

    /// The byte measure compared against `self.limit` when reporting `NoBank::Bound`.
    fn needed_for_limit(self, price: CeilingPrice) -> u64 {
        match self.limit {
            Some(WeightBound::Cap(_)) => price.total,
            _ => price.device,
        }
    }
}

/// The whole form a placement holds the experts in
/// ([`ExecutionPlanDraft::place`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WholeForm {
    /// A bank of every expert, which sheds slots under a memory press, as
    /// a streamed bank does while it serves.
    Bank,
    /// Each expert in its own allocation, where only that fits.
    Resident,
}

/// What a placement decided ([`ExecutionPlanDraft::place`]) and the figures
/// it decided on.
struct Placement<C, T> {
    figures: PlacementFigures,
    outcome: Placing<C, T>,
}

/// A placement's outcome: a whole plan, which holds no price; what a
/// streamed plan settles from; or why no plan holds the experts.
enum Placing<C, T> {
    Whole { draft: ExecutionPlanDraft, charge: C, found: T },
    Short { ceiling: BankCeiling, short: Option<(u64, u64)> },
    None(NoBank),
}

/// The figures a placement decided on: how the device's graphs are
/// priced, the form held, and, for each whole form tried (the bank at the
/// last pass tried, its smallest), its fit as the verdict that decided it
/// reads it and the terms of the charge that fit was of.
struct PlacementFigures {
    pricing: crate::platform::GraphPricing,
    form: Option<WholeForm>,
    bank: Option<Need>,
    resident: Option<Need>,
}

/// A whole form's fit, where `budget` judged it (none where `confirm` alone
/// did), and its charge's terms.
struct Need {
    fit: Option<super::WholeFit>,
    terms: NeedTerms,
}

/// The terms of a whole plan's charge (`AssessmentMemoryCharge`): its
/// weights and what of them lies in device storage, its state at the fit
/// depth, at startup and once loaded, its graph pools at its prompt groups'
/// chain places, its recorded
/// graphs in device and upload storage, its prepared resources, the
/// worker's device bytes, the startup and component import peaks, and the
/// allocation they compose to.
struct NeedTerms {
    weights: u64,
    weights_device: u64,
    state: u64,
    startup_state: u64,
    graph_pools: u64,
    chain_places: usize,
    recorded_graphs_device: u64,
    recorded_graphs_upload: u64,
    prepared: u64,
    process: u64,
    qualification_peak: u64,
    target_upload_peak: u64,
    head_upload_peak: u64,
    component_upload: u64,
    host_bytes: u64,
    allocation: u64,
}

impl NeedTerms {
    fn of(draft: &ExecutionPlanDraft, charge: &AssessmentMemoryCharge) -> Result<Self, PlanError> {
        let bounds = &charge.bounds;
        let allocation = charge
            .store_demands(draft.device.topology(), draft.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let resource = |result: Result<u64, String>| result.map_err(PlanError::ResourcePlanning);
        Ok(Self {
            weights: charge.weight_demand.checked_bytes().ok_or(PlanError::Arithmetic("weight demand overflows"))?,
            weights_device: charge.weight_demand.device,
            state: charge.state_bytes,
            startup_state: charge.startup_state_bytes,
            graph_pools: bounds.graph_bytes,
            chain_places: draft.policy.limits.chain_capacity.get(),
            recorded_graphs_device: bounds.recorded_graph_bytes - bounds.recorded_graph_upload_bytes,
            recorded_graphs_upload: bounds.recorded_graph_upload_bytes,
            prepared: resource(bounds.prepared_resource_bytes())?,
            process: resource(bounds.device_process.bytes())?,
            qualification_peak: bounds.qualification_peak_bytes,
            target_upload_peak: bounds.target_upload_peak_bytes,
            head_upload_peak: bounds.head_upload_peak_bytes,
            component_upload: bounds.component_upload_bytes,
            host_bytes: resource(charge.host_bytes())?,
            allocation,
        })
    }
}

impl std::fmt::Display for NeedTerms {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            weights,
            weights_device,
            state,
            startup_state,
            graph_pools,
            chain_places,
            recorded_graphs_device,
            recorded_graphs_upload,
            prepared,
            process,
            qualification_peak,
            target_upload_peak,
            head_upload_peak,
            component_upload,
            host_bytes,
            allocation,
        } = self;
        write!(
            formatter,
            "weights {weights} ({weights_device} in device storage), state {state} (startup {startup_state}), \
             graph pools {graph_pools} at {chain_places} chain places, \
             recorded graphs {recorded_graphs_device} device and {recorded_graphs_upload} upload, prepared {prepared}, process {process}, \
             qualification {qualification_peak}, target import {target_upload_peak}, head import {head_upload_peak}, component import {component_upload}, host {host_bytes}, allocation {allocation}"
        )
    }
}

impl PlacementFigures {
    /// One event of a load's placement.
    fn report(&self) {
        let fit = |need: &Option<Need>| need.as_ref().and_then(|need| need.fit);
        let available = fit(&self.bank).or(fit(&self.resident)).map(|fit| fit.available);
        tracing::info!(
            budget_available = ?available,
            whole_bank_bytes = ?fit(&self.bank).map(|fit| fit.needed),
            whole_bank_short = ?fit(&self.bank).and_then(|fit| fit.short).map(NonZeroU64::get),
            whole_bank_limiting = ?fit(&self.bank).and_then(|fit| fit.limiting),
            whole_bank_terms = %self.bank.as_ref().map_or("none".to_owned(), |need| need.terms.to_string()),
            resident_bytes = ?fit(&self.resident).map(|fit| fit.needed),
            resident_short = ?fit(&self.resident).and_then(|fit| fit.short).map(NonZeroU64::get),
            resident_limiting = ?fit(&self.resident).and_then(|fit| fit.limiting),
            resident_terms = %self.resident.as_ref().map_or("none".to_owned(), |need| need.terms.to_string()),
            graph_pricing = ?self.pricing,
            form = ?self.form,
            "the load's experts are placed"
        );
    }
}

/// A load's placement ([`ExecutionPlanDraft::placed`]): a whole plan, which
/// holds no price, or what streaming its experts settles from.
pub enum Placed<C = AssessmentMemoryCharge> {
    Whole(ChargedDraft<C>),
    Short(Unplaced<C>),
}

/// A load whose experts no whole plan holds: what its second stage
/// streams them from, on the machine's prices ([`Self::streamed`]).
pub struct Unplaced<C = AssessmentMemoryCharge> {
    draft: ExecutionPlanDraft,
    ceiling: BankCeiling,
    bound: Option<WeightBound>,
    held: HeldCharges<C>,
    /// The limiting store's `(required, available)` from whole placement when
    /// it did not fit, for `PlanForm::Whole` capacity errors.
    short: Option<(u64, u64)>,
}

impl<C: HeldCharge> Unplaced<C> {
    /// The load's plan before its bank.
    pub fn draft(&self) -> &ExecutionPlanDraft {
        &self.draft
    }

    /// Capacity error when a `PlanForm::Whole` load cannot fit the budget.
    pub fn whole_short_error(&self) -> PlanError {
        let (required, available) = self.short.unwrap_or((1, 0));
        PlanError::Resource(crate::CapacityError::new(
            crate::ResourceKind::DeviceMemory,
            required,
            available,
        ))
    }

    /// The load's second stage: its experts streamed through the bank and
    /// host tier `budget` holds beside its mandatory part, each plan
    /// confirmed by `budget`, at the pass the machine's `prices` settle. A
    /// load no plan holds is refused with why.
    pub fn streamed(
        self,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        budget: &super::MemoryBudget,
    ) -> Result<ChargedDraft<C>, PlanError> {
        let Self { draft, ceiling, bound, mut held, .. } = self;
        let capacity = budget.capacity();
        let streamed = draft.streamed_in(
            ceiling,
            HeldBound::of(bound, capacity),
            definition,
            prices,
            &mut held,
            budget,
            &mut load_confirm(budget),
        )?;
        match streamed {
            Ok((draft, charge, ())) => Ok(ChargedDraft { draft, charge }),
            Err(no) => Err(refusal(no)),
        }
    }
}

/// A load's confirm of each plan against `budget`: every plan, banked or
/// resident, must fit `budget` — either its full served-context workload, or
/// (when live headroom is below structural capacity and the full workload fits
/// structural capacity) its actual startup demand, since KV history grows
/// elastically on demand after load.
fn load_confirm<'a>(
    budget: &'a super::MemoryBudget,
) -> impl FnMut(&ExecutionPlanDraft, &AssessmentMemoryCharge) -> Result<Result<(), NonZeroU64>, PlanError> + 'a {
    move |draft: &ExecutionPlanDraft, charge: &AssessmentMemoryCharge| {
        let whole = budget.fit_whole(draft, charge)?;
        if whole.short.is_none() {
            return Ok(Ok(()));
        }
        if budget.live_below_capacity() && budget.fits_capacity(draft, charge)? {
            return Ok(budget.fit_startup(draft, charge)?.short.map_or(Ok(()), Err));
        }
        Ok(Err(whole.short.expect("whole.short is Some")))
    }
}

/// Map a `WholeFit`'s limiting domain role to its [`crate::ResourceKind`].
fn limiting_resource(limiting: Option<crate::platform::DomainRole>) -> crate::ResourceKind {
    match limiting {
        Some(crate::platform::DomainRole::Staging) => crate::ResourceKind::HostStaging,
        _ => crate::ResourceKind::DeviceMemory,
    }
}

/// A load's refusal where no plan holds its experts.
fn refusal(no: NoBank) -> PlanError {
    match no {
        NoBank::Unstreamed(reason) => PlanError::Unstreamed(reason),
        NoBank::Bound { bound, needed } => PlanError::WeightBound { bound, needed },
        NoBank::Short { resource, required, available, .. } => PlanError::Resource(crate::CapacityError::new(
            resource,
            required,
            available,
        )),
    }
}

/// The ways an assessment holds a draft's experts, each at its floor of
/// places (a pass of one launch, groups of one place): every place a load
/// adds beside the floor's is a group's class the load grants only when a
/// group opens, so a draft fits at some plan exactly when it fits at its
/// floor. Each form's structure is charged once
/// ([`crate::assessment::StructuralCharge`], an outline of every graph a
/// load prepares); every slot count, context and verdict is arithmetic over
/// it (`assessment::assess_execution_fit`). `T` is what else a form's
/// outline gives (a drafted plan's target alone).
///
/// Each form is boxed: a form carries a whole execution plan draft, and a
/// load passes its forms by value through deep frames, whose stacks hold
/// every by-value copy (`seismic_threads::STACK_BYTES`).
pub enum FloorForms<T = ()> {
    /// The experts streamed through a bank of every expert at the floor
    /// pass, at the most slots the load's own bound holds, and held whole
    /// as their own allocations at groups of one launch where that bound
    /// holds them so.
    Banked { bank: Box<BankForm<T>>, resident: Option<Box<HeldForm>> },
    /// Experts that cannot stream, held whole as their own allocations.
    Resident(Box<HeldForm<T>>),
}

/// One way of holding a draft's experts and its charge's structure.
pub struct HeldForm<T = ()> {
    pub draft: ExecutionPlanDraft,
    pub structure: crate::assessment::StructuralCharge,
    pub more: T,
    pub(crate) relaxed: Option<std::sync::Arc<RelaxedFloorCache>>,
}

/// Metadata for lazily materializing relaxed [`FloorForms`] rungs on
/// shortfall from the primary unrelaxed draft along
/// [`ExecutionPlanDraft::relaxation_ladder`].
///
/// Materialized rungs are never retained on [`RelaxedFloorCache`] itself (which
/// lives inside long-lived `PreparedModelAssessment` cache entries); instead
/// they are memoized transiently inside the active
/// [`crate::assessment::ContextBoundsCacheScope`] and dropped completely when
/// assessment finishes.
pub(crate) struct RelaxedFloorCache {
    base_draft: ExecutionPlanDraft,
    bound: HeldBound,
    #[cfg(test)]
    materialize_calls: std::sync::atomic::AtomicUsize,
}

impl RelaxedFloorCache {
    fn new(base_draft: ExecutionPlanDraft, bound: HeldBound) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            base_draft,
            bound,
            #[cfg(test)]
            materialize_calls: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn materialize(
        &self,
        key: RelaxedFormKey,
        draft: &ExecutionPlanDraft,
        definition: &ModelDefinition,
    ) -> Result<Option<std::sync::Arc<FloorForms>>, crate::assessment::AssessmentError> {
        let cache_id = std::ptr::from_ref(self) as usize;
        if let Some(cached) = crate::assessment::assess::scoped_relaxed_rung_get(cache_id, key) {
            return Ok(cached);
        }
        #[cfg(test)]
        self.materialize_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _scope = crate::programs::graph::sizing::SizingScope::enter_with_device(
            draft.device().properties(),
        );
        let built = match draft.floor_forms_at_bound::<(), (), crate::assessment::AssessmentError>(
            definition,
            self.bound,
            |d| crate::assessment::StructuralCharge::of(definition, d).map(|charge| (charge, ())),
            None::<fn(&HeldForm<()>)>,
            false,
            key.mode,
        ) {
            Ok((mut forms, _)) => {
                forms.release_target_cache();
                Some(std::sync::Arc::new(forms))
            }
            Err(crate::assessment::AssessmentError::Plan(_)) => None,
            Err(error) => return Err(error),
        };
        crate::assessment::assess::scoped_relaxed_rung_insert(cache_id, key, built.clone());
        Ok(built)
    }
}

/// A bank form ([`FloorForms::Banked`]): its draft at its ceiling, whose
/// charge at any slots is its structure's charge of [`Self::at_slots`],
/// beside smaller scratch-window rungs (`window_ladder`) materialized and
/// assessed lazily only when the full-layer scratch window's floor does not
/// fit.
pub struct BankForm<T = ()> {
    pub form: HeldForm<T>,
    /// The bank's experts: a bank of all of them holds them whole.
    pub experts: u64,
    /// The sizes the bank's charge steps through, its floor first and its
    /// ceiling last.
    pub points: Vec<u64>,
    /// Smaller `window_slots` rungs (`window_ladder`), descending down to
    /// `round_records`, each materialized lazily on demand.
    pub(crate) windowed: Vec<WindowedBankForm>,
}

/// Shared inputs for lazily materializing smaller `window_slots` rungs of a
/// [`BankForm`] only when the widest window's floor does not fit.
struct WindowedBankContext {
    bound: HeldBound,
    prior_ceiling: Option<u64>,
    prior_host_cap: Option<u64>,
    #[cfg(test)]
    whole: ExecutionPlanDraft,
    #[cfg(test)]
    definition: ModelDefinition,
}

/// Materialized rung of [`WindowedBankForm`].
pub(crate) struct WindowedBankRung {
    pub(crate) draft: ExecutionPlanDraft,
    pub(crate) points: Vec<u64>,
}

/// A smaller `window_slots` rung of [`BankForm`], materialized (`with_window`
/// + `rising`) and its target-family structure certified lazily
/// (`StructuralCharge::reusing_non_target`) only when needed.
pub(crate) struct WindowedBankForm {
    context: std::sync::Arc<WindowedBankContext>,
    window_slots: u64,
    rung: std::sync::OnceLock<Option<WindowedBankRung>>,
    structure: std::sync::OnceLock<crate::assessment::StructuralCharge>,
}

impl WindowedBankForm {
    pub(crate) fn materialize_from(
        &self,
        bank_draft: &ExecutionPlanDraft,
        experts: u64,
        definition: &ModelDefinition,
    ) -> Result<Option<&WindowedBankRung>, PlanError> {
        if let Some(rung) = self.rung.get() {
            return Ok(rung.as_ref());
        }
        let ctx = &*self.context;
        let materialized = match bank_draft.with_window_from_experts(
            definition,
            experts,
            ctx.bound,
            self.window_slots,
            ctx.prior_ceiling,
            ctx.prior_host_cap,
        )? {
            Ok(BankCeiling { whole: win_whole, ceiling: win_ceiling, .. }) => {
                let win_bank = win_whole.bank();
                let win_reserved = |slots| win_bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
                let win_points = rising(win_bank.floor(), win_ceiling, &win_reserved)?;
                let win_draft = win_whole.into_resized(win_ceiling, win_ceiling, PassLaunches::FLOOR)?;
                Some(WindowedBankRung {
                    draft: win_draft,
                    points: win_points,
                })
            }
            Err(_) => None,
        };
        let _ = self.rung.set(materialized);
        Ok(self.rung.get().expect("just initialized").as_ref())
    }

    pub(crate) fn structure(
        &self,
        bank_draft: &ExecutionPlanDraft,
        experts: u64,
        prepared_definition: &ModelDefinition,
        base: &crate::assessment::StructuralCharge,
    ) -> Result<Option<(&WindowedBankRung, &crate::assessment::StructuralCharge)>, crate::assessment::AssessmentError> {
        let Some(rung) = self.materialize_from(bank_draft, experts, prepared_definition)? else {
            return Ok(None);
        };
        if let Some(structure) = self.structure.get() {
            return Ok(Some((rung, structure)));
        }
        let mut certified = base.reusing_non_target(prepared_definition, &rung.draft)?;
        certified.release_target_cache();
        let _ = self.structure.set(certified);
        Ok(Some((rung, self.structure.get().expect("just initialized"))))
    }
}

#[cfg(test)]
impl std::ops::Deref for WindowedBankForm {
    type Target = WindowedBankRung;

    fn deref(&self) -> &Self::Target {
        let ctx = &*self.context;
        let experts = ctx.whole.bank().max_slots();
        self.materialize_from(&ctx.whole, experts, &ctx.definition)
            .expect("lazy windowed bank rung materializes")
            .expect("lazy windowed bank rung exists")
    }
}

impl<T> BankForm<T> {
    /// The form's draft with `slots` slots, a bank of at most that many.
    pub fn at_slots(&self, slots: u64) -> Result<ExecutionPlanDraft, PlanError> {
        self.form.draft.resized(slots, slots, PassLaunches::FLOOR)
    }

    /// The bank at `slots` with its linked host tier as host memory beside
    /// `charge` holds it (`ExecutionPlanDraft::with_host_tier`, sized by
    /// memory alone), or the host-memory capacity shortfall when host RAM
    /// admits not even the landing reserve.
    pub fn with_host_tier(
        &self,
        slots: u64,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Result<Result<ExecutionPlanDraft, crate::CapacityError>, PlanError> {
        self.at_slots(slots)?.with_host_tier(charge, budget)
    }

    /// Minimum mandatory bank floor (`floor_allocation_bytes`) and paired
    /// banked device overhead (`device_overhead_bytes`) across the primary
    /// bank form and its smaller `window_slots` rungs (`self.windowed`),
    /// minimizing `floor_bytes + banked_overhead` — matching the tightest
    /// rung [`ExecutionPlanDraft::settle_with_ladder`] can step down to at
    /// load time.
    pub fn minimum_floor_and_overhead(
        &self,
        definition: &ModelDefinition,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        pricing: crate::platform::GraphPricing,
    ) -> Option<(u64, u64)> {
        let eval = |draft: &ExecutionPlanDraft,
                    structure: &crate::assessment::StructuralCharge|
         -> Option<(u64, u64)> {
            let bank = draft.load().expert_bank()?;
            let floor = bank.floor_allocation_bytes(topology, executor).ok()?;
            let overhead = structure
                .charge_at_context_with_pricing(definition, context_limit, draft, pricing)
                .ok()
                .and_then(|charge| charge.device_overhead_bytes(topology, executor).ok())?;
            Some((floor, overhead))
        };
        let mut best = eval(&self.form.draft, &self.form.structure)?;
        let mut best_total = best.0.saturating_add(best.1);
        for win in &self.windowed {
            let Ok(Some((rung, structure))) =
                win.structure(&self.form.draft, self.experts, definition, &self.form.structure)
            else {
                continue;
            };
            if let Some(cand) = eval(&rung.draft, structure) {
                let total = cand.0.saturating_add(cand.1);
                if total < best_total {
                    best = cand;
                    best_total = total;
                }
            }
        }
        Some(best)
    }

    /// Like [`Self::minimum_floor_and_overhead`], returning the exact per-rank
    /// disjoint [`crate::MeshRankOverhead`] for multi-GPU placement and
    /// assessment (preventing Rank-0 `head`/`vision` double-counting and
    /// Rank-1..P vision-transient inflation).
    pub fn minimum_floor_and_mesh_overhead(
        &self,
        definition: &ModelDefinition,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        pricing: crate::platform::GraphPricing,
    ) -> Option<(u64, crate::MeshRankOverhead)> {
        let eval = |draft: &ExecutionPlanDraft,
                    structure: &crate::assessment::StructuralCharge|
         -> Option<(u64, crate::MeshRankOverhead)> {
            let bank = draft.load().expert_bank()?;
            let floor = bank.floor_allocation_bytes(topology, executor).ok()?;
            let mesh_oh = structure
                .charge_at_context_with_pricing(definition, context_limit, draft, pricing)
                .ok()
                .and_then(|charge| charge.mesh_rank_overhead(topology, executor).ok())?;
            Some((floor, mesh_oh))
        };
        let mut best = eval(&self.form.draft, &self.form.structure)?;
        let mut best_total = best.0.saturating_add(best.1.rank0_total_extra_bytes());
        for win in &self.windowed {
            let Ok(Some((rung, structure))) =
                win.structure(&self.form.draft, self.experts, definition, &self.form.structure)
            else {
                continue;
            };
            if let Some(cand) = eval(&rung.draft, structure) {
                let total = cand.0.saturating_add(cand.1.rank0_total_extra_bytes());
                if total < best_total {
                    best = cand;
                    best_total = total;
                }
            }
        }
        Some(best)
    }
}

impl<T> FloorForms<T> {
    /// Drop certified target-family layout caches on all forms once
    /// preparation has finished.
    pub fn release_target_cache(&mut self) {
        match self {
            Self::Banked { bank, resident } => {
                bank.form.structure.release_target_cache();
                if let Some(resident) = resident {
                    resident.structure.release_target_cache();
                }
            }
            Self::Resident(resident) => {
                resident.structure.release_target_cache();
            }
        }
    }

    /// The forms without what else their outlines gave.
    pub fn structures(self) -> FloorForms {
        let form = |HeldForm { draft, structure, relaxed, .. }: HeldForm<T>| HeldForm {
            draft,
            structure,
            more: (),
            relaxed,
        };
        match self {
            Self::Banked { bank, resident } => {
                let BankForm { form: held, experts, points, windowed } = *bank;
                FloorForms::Banked {
                    bank: Box::new(BankForm { form: form(held), experts, points, windowed }),
                    resident,
                }
            }
            Self::Resident(resident) => FloorForms::Resident(Box::new(form(*resident))),
        }
    }

    /// The form the plan's structure and demand are read from: its bank,
    /// else its experts whole.
    pub fn primary(&self) -> &HeldForm<T> {
        match self {
            Self::Banked { bank, .. } => &bank.form,
            Self::Resident(resident) => &**resident,
        }
    }

    /// Consume these forms, returning the primary form ([`Self::primary`]).
    pub fn into_primary(self) -> HeldForm<T> {
        match self {
            Self::Banked { bank, .. } => bank.form,
            Self::Resident(resident) => *resident,
        }
    }

    /// The bank form, where the experts stream.
    pub fn bank(&self) -> Option<&BankForm<T>> {
        match self {
            Self::Banked { bank, .. } => Some(&**bank),
            Self::Resident(_) => None,
        }
    }
}

impl FloorForms {
    /// The experts held whole as their own allocations, where the load's
    /// own bound holds them so.
    pub fn resident(&self) -> Option<&HeldForm> {
        match self {
            Self::Banked { resident, .. } => resident.as_deref(),
            Self::Resident(resident) => Some(&**resident),
        }
    }

    fn relaxed_cache(&self) -> Option<&std::sync::Arc<RelaxedFloorCache>> {
        self.primary().relaxed.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn relaxed_materialize_calls(&self) -> usize {
        self.relaxed_cache().map_or(0, |cache| {
            cache
                .materialize_calls
                .load(std::sync::atomic::Ordering::Relaxed)
        })
    }

    /// Strict O(1) mathematical lower bounds on device bytes required to hold
    /// this model whole at `context_limit`:
    /// `(exact_floor, prefill_relaxed_floor)`.
    ///
    /// - `exact_floor = target_dev + max(head_dev, vision_dev) + exact_target_state_bytes`,
    ///   which is invariant under `DraftingSlots`, `DecodeRows`, and (less
    ///   `embed_reclaim`) `StreamedEmbedding`.
    /// - `prefill_relaxed_floor = target_dev + max(head_dev, vision_dev) + min_target_history_bytes`,
    ///   which additionally bounds `PrefillRows` (where smaller `max_launch_rows`
    ///   can slightly reduce history granule rounding).
    pub(crate) fn min_whole_device_floor_bytes(
        &self,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
    ) -> (u64, u64) {
        if let Some(resident) = self.resident() {
            return resident
                .structure
                .min_whole_device_floor_bytes(context_limit, topology, executor);
        }
        match self.bank() {
            Some(bank) => bank.form.structure.min_bank_whole_device_floor_bytes(
                bank.experts,
                context_limit,
                topology,
                executor,
            ),
            None => (0, 0),
        }
    }

    /// Strict O(1) mathematical lower bounds on device bytes required to run
    /// this model streamed at `context_limit` (even at 0 bank slots):
    /// `(exact_floor, prefill_relaxed_floor)`.
    pub(crate) fn min_streamed_device_floor_bytes(
        &self,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
    ) -> (u64, u64) {
        self.primary()
            .structure
            .min_streamed_device_floor_bytes(context_limit, topology, executor)
    }

    /// Lazily walk [`RelaxationStage::WholeStreamable`] rungs (matching
    /// `ExecutionPlanDraft::place` before falling from Whole to Streamed),
    /// pruning impossible branches in O(1) and gating each monotone ladder
    /// (`DraftingSlots`, `PrefillRows`) by its tightest rung first so failing
    /// models never materialize intermediate rungs.
    pub(crate) fn for_each_relaxed_whole_streamable<R>(
        &self,
        definition: &ModelDefinition,
        min_whole_floors: (u64, u64),
        max_device_available: u64,
        mut try_rung: impl FnMut(&FloorForms) -> Result<std::ops::ControlFlow<R, ()>, crate::assessment::AssessmentError>,
    ) -> Result<Option<R>, crate::assessment::AssessmentError> {
        type TryRung<'a, R> = &'a mut dyn FnMut(
            &FloorForms,
        ) -> Result<
            std::ops::ControlFlow<R, ()>,
            crate::assessment::AssessmentError,
        >;
        let Some(cache) = self.relaxed_cache() else {
            return Ok(None);
        };
        let (exact_floor, prefill_floor) = min_whole_floors;
        let embed_reclaim = cache.base_draft.load().streamed_embedding_reclaim_bytes();
        if prefill_floor.saturating_sub(embed_reclaim) > max_device_available {
            return Ok(None);
        }
        let walk_inner = |base: &ExecutionPlanDraft,
                          streamed_embedding: bool,
                          base_exact_floor: u64,
                          base_prefill_floor: u64,
                          try_rung: TryRung<'_, R>|
         -> Result<Option<R>, crate::assessment::AssessmentError> {
            let steps = base.relaxation_ladder(RelaxationStage::WholeStreamable, base.bank_decode_rows());
            let try_step = |step: RelaxationStep, try_rung: TryRung<'_, R>|
             -> Result<Option<R>, crate::assessment::AssessmentError> {
                let Some(stepped) = base.apply_relaxation(step, definition)? else {
                    return Ok(None);
                };
                let key = RelaxedFormKey {
                    mode: FloorFormsMode::WholeStreamable,
                    streamed_embedding,
                    streamed_normalized: false,
                    step: Some(step),
                };
                let Some(forms) = cache.materialize(key, &stepped, definition)? else {
                    return Ok(None);
                };
                match try_rung(&forms)? {
                    std::ops::ControlFlow::Break(found) => Ok(Some(found)),
                    std::ops::ControlFlow::Continue(()) => Ok(None),
                }
            };
            // Monotonicity gate: test the tightest `DraftingSlots` rung first;
            // if even `DraftingSlots(1)` does not fit, skip all larger slot rungs.
            if base_exact_floor <= max_device_available {
                if let Some(&tightest_draft) = steps
                    .iter()
                    .rev()
                    .find(|s| matches!(s, RelaxationStep::DraftingSlots(_)))
                {
                    if let Some(found) = try_step(tightest_draft, try_rung)? {
                        return Ok(Some(found));
                    }
                }
            }
            // Monotonicity gate: test the tightest `PrefillRows` rung first;
            // if even `WHOLE_PREFILL_ROWS_FLOOR` does not fit, skip larger rungs.
            if base_prefill_floor <= max_device_available {
                if let Some(&tightest_prefill) = steps
                    .iter()
                    .rev()
                    .find(|s| matches!(s, RelaxationStep::PrefillRows { .. }))
                {
                    if let Some(found) = try_step(tightest_prefill, try_rung)? {
                        return Ok(Some(found));
                    }
                }
            }
            Ok(None)
        };
        if prefill_floor <= max_device_available {
            if let Some(found) = walk_inner(&cache.base_draft, false, exact_floor, prefill_floor, &mut try_rung)? {
                return Ok(Some(found));
            }
        }
        if embed_reclaim > 0 && prefill_floor.saturating_sub(embed_reclaim) <= max_device_available {
            if let Some(streamed) = cache.base_draft.with_streamed_embedding(definition)? {
                let s_exact = exact_floor.saturating_sub(embed_reclaim);
                let s_prefill = prefill_floor.saturating_sub(embed_reclaim);
                if s_exact <= max_device_available {
                    let key = RelaxedFormKey {
                        mode: FloorFormsMode::WholeStreamable,
                        streamed_embedding: true,
                        streamed_normalized: false,
                        step: None,
                    };
                    if let Some(forms) = cache.materialize(key, &streamed, definition)? {
                        if let std::ops::ControlFlow::Break(found) = try_rung(&forms)? {
                            return Ok(Some(found));
                        }
                    }
                }
                if let Some(found) = walk_inner(&streamed, true, s_exact, s_prefill, &mut try_rung)? {
                    return Ok(Some(found));
                }
            }
        }
        Ok(None)
    }

    /// Lazily walk [`RelaxationStage::WholeUnstreamed`] rungs (matching
    /// `ExecutionPlanDraft::place` unstreamed rescue ladder), pruning
    /// impossible branches in O(1) using both the exact non-relaxable floor
    /// and step-specific savings ceilings against `ceiling.deficit_bytes`, and
    /// gating each monotone ladder (`DraftingSlots`, `PrefillRows`) by its
    /// tightest rung first.
    pub(crate) fn for_each_relaxed_whole_unstreamed<R>(
        &self,
        definition: &ModelDefinition,
        min_whole_floors: (u64, u64),
        max_device_available: u64,
        ceiling: RelaxableCeiling,
        mut single_allocation_short: bool,
        mut try_rung: impl FnMut(&FloorForms) -> Result<std::ops::ControlFlow<R, bool>, crate::assessment::AssessmentError>,
    ) -> Result<Option<R>, crate::assessment::AssessmentError> {
        type TryRung<'a, R> = &'a mut dyn FnMut(
            &FloorForms,
        ) -> Result<
            std::ops::ControlFlow<R, bool>,
            crate::assessment::AssessmentError,
        >;
        let Some(cache) = self.relaxed_cache() else {
            return Ok(None);
        };
        let (exact_floor, prefill_floor) = min_whole_floors;
        let embed_reclaim = cache.base_draft.load().streamed_embedding_reclaim_bytes();
        let active_floor = if single_allocation_short { prefill_floor } else { exact_floor };
        if active_floor.saturating_sub(embed_reclaim) > max_device_available {
            return Ok(None);
        }
        let can_cover = |max_savings: u64, single_alloc: bool| {
            single_alloc || ceiling.deficit_bytes == 0 || max_savings >= ceiling.deficit_bytes
        };
        let walk_inner = |base: &ExecutionPlanDraft,
                          streamed_embedding: bool,
                          base_exact_floor: u64,
                          base_prefill_floor: u64,
                          extra_savings: u64,
                          single_alloc: &mut bool,
                          try_rung: TryRung<'_, R>|
         -> Result<Option<R>, crate::assessment::AssessmentError> {
            let steps = base.relaxation_ladder(RelaxationStage::WholeUnstreamed, base.bank_decode_rows());
            let try_step = |step: RelaxationStep, single_alloc: &mut bool, try_rung: TryRung<'_, R>|
             -> Result<Option<R>, crate::assessment::AssessmentError> {
                let Some(stepped) = base.apply_relaxation(step, definition)? else {
                    return Ok(None);
                };
                let key = RelaxedFormKey {
                    mode: FloorFormsMode::ResidentOnly,
                    streamed_embedding,
                    streamed_normalized: false,
                    step: Some(step),
                };
                let Some(forms) = cache.materialize(key, &stepped, definition)? else {
                    return Ok(None);
                };
                match try_rung(&forms)? {
                    std::ops::ControlFlow::Break(found) => Ok(Some(found)),
                    std::ops::ControlFlow::Continue(next_single) => {
                        *single_alloc = next_single;
                        Ok(None)
                    }
                }
            };
            // 1. Monotonicity gate for `DraftingSlots`: test `DraftingSlots(1)` only.
            if base_exact_floor <= max_device_available
                && can_cover(
                    ceiling.max_drafting_slots_savings.saturating_add(extra_savings),
                    *single_alloc,
                )
            {
                if let Some(&tightest_draft) = steps
                    .iter()
                    .rev()
                    .find(|s| matches!(s, RelaxationStep::DraftingSlots(_)))
                {
                    if let Some(found) = try_step(tightest_draft, single_alloc, try_rung)? {
                        return Ok(Some(found));
                    }
                }
            }
            // 2. Monotonicity gate for `PrefillRows` (only when `single_alloc` short).
            if *single_alloc && base_prefill_floor <= max_device_available {
                if let Some(&tightest_prefill) = steps
                    .iter()
                    .rev()
                    .find(|s| matches!(s, RelaxationStep::PrefillRows { .. }))
                {
                    if let Some(found) = try_step(tightest_prefill, single_alloc, try_rung)? {
                        return Ok(Some(found));
                    }
                }
            }
            // 3. `DecodeRows(8)` (single rung).
            if base_exact_floor <= max_device_available
                && can_cover(
                    ceiling.max_decode_rows_savings.saturating_add(extra_savings),
                    *single_alloc,
                )
            {
                if let Some(&decode_step) = steps
                    .iter()
                    .find(|s| matches!(s, RelaxationStep::DecodeRows(_)))
                {
                    if let Some(found) = try_step(decode_step, single_alloc, try_rung)? {
                        return Ok(Some(found));
                    }
                }
            }
            Ok(None)
        };
        if active_floor <= max_device_available {
            if let Some(found) = walk_inner(
                &cache.base_draft,
                false,
                exact_floor,
                prefill_floor,
                0,
                &mut single_allocation_short,
                &mut try_rung,
            )? {
                return Ok(Some(found));
            }
        }
        if embed_reclaim > 0 {
            let s_exact = exact_floor.saturating_sub(embed_reclaim);
            let s_prefill = prefill_floor.saturating_sub(embed_reclaim);
            let s_active = if single_allocation_short { s_prefill } else { s_exact };
            let max_streamed_total = ceiling
                .max_streamed_embedding_alone_savings
                .saturating_add(ceiling.max_decode_rows_savings);
            if s_active <= max_device_available
                && can_cover(max_streamed_total, single_allocation_short)
            {
                if let Some(streamed) = cache.base_draft.with_streamed_embedding(definition)? {
                    if s_exact <= max_device_available
                        && can_cover(
                            ceiling.max_streamed_embedding_alone_savings,
                            single_allocation_short,
                        )
                    {
                        let key = RelaxedFormKey {
                            mode: FloorFormsMode::ResidentOnly,
                            streamed_embedding: true,
                            streamed_normalized: false,
                            step: None,
                        };
                        if let Some(forms) = cache.materialize(key, &streamed, definition)? {
                            match try_rung(&forms)? {
                                std::ops::ControlFlow::Break(found) => return Ok(Some(found)),
                                std::ops::ControlFlow::Continue(next_single) => {
                                    single_allocation_short = next_single;
                                }
                            }
                        }
                    }
                    if let Some(found) = walk_inner(
                        &streamed,
                        true,
                        s_exact,
                        s_prefill,
                        ceiling.max_streamed_embedding_alone_savings,
                        &mut single_allocation_short,
                        &mut try_rung,
                    )? {
                        return Ok(Some(found));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Lazily walk streamed-bank normalization (`normalized_for_streamed`) and
    /// [`RelaxationStage::StreamedBank`] rungs (matching `streamed_in` +
    /// `settled_in`), pruning impossible branches in O(1) and gating each
    /// monotone ladder by its tightest rung first.
    pub(crate) fn for_each_relaxed_streamed_bank<R>(
        &self,
        definition: &ModelDefinition,
        min_streamed_floors: (u64, u64),
        max_device_available: u64,
        mut single_allocation_short: bool,
        mut try_rung: impl FnMut(&FloorForms) -> Result<std::ops::ControlFlow<R, bool>, crate::assessment::AssessmentError>,
    ) -> Result<Option<R>, crate::assessment::AssessmentError> {
        let Some(cache) = self.relaxed_cache() else {
            return Ok(None);
        };
        let (exact_floor, prefill_floor) = min_streamed_floors;
        let embed_reclaim = cache.base_draft.load().streamed_embedding_reclaim_bytes();
        let active_floor = if single_allocation_short { prefill_floor } else { exact_floor };
        if active_floor.saturating_sub(embed_reclaim) > max_device_available {
            return Ok(None);
        }
        let (streamed_base, streamed_normalized, reclaimed_embedding, eff_exact, eff_prefill) =
            match cache.base_draft.normalized_for_streamed(definition)? {
                Some(normalized) => {
                    let reclaimed = normalized.load.has_streamed_embedding_fallback()
                        != cache.base_draft.load.has_streamed_embedding_fallback();
                    let s_exact = if reclaimed {
                        exact_floor.saturating_sub(embed_reclaim)
                    } else {
                        exact_floor
                    };
                    let s_prefill = if reclaimed {
                        prefill_floor.saturating_sub(embed_reclaim)
                    } else {
                        prefill_floor
                    };
                    let s_active = if single_allocation_short { s_prefill } else { s_exact };
                    if s_active > max_device_available {
                        return Ok(None);
                    }
                    if s_exact <= max_device_available {
                        let key = RelaxedFormKey {
                            mode: FloorFormsMode::StreamedBank,
                            streamed_embedding: reclaimed,
                            streamed_normalized: true,
                            step: None,
                        };
                        if let Some(forms) = cache.materialize(key, &normalized, definition)? {
                            match try_rung(&forms)? {
                                std::ops::ControlFlow::Break(found) => return Ok(Some(found)),
                                std::ops::ControlFlow::Continue(next_single) => {
                                    single_allocation_short = next_single;
                                }
                            }
                        }
                    }
                    (normalized, true, reclaimed, s_exact, s_prefill)
                }
                None => {
                    if active_floor > max_device_available {
                        return Ok(None);
                    }
                    (cache.base_draft.clone(), false, false, exact_floor, prefill_floor)
                }
            };
        let current_decode_rows = self
            .bank()
            .and_then(|b| b.form.draft.load().expert_bank())
            .map_or_else(|| streamed_base.bank_decode_rows(), |bank| bank.decode_rows())
            .min(streamed_base.bank_decode_rows());
        let steps = streamed_base.relaxation_ladder(RelaxationStage::StreamedBank, current_decode_rows);
        let mut try_step = |step: RelaxationStep, single_alloc: &mut bool|
         -> Result<Option<R>, crate::assessment::AssessmentError> {
            let Some(stepped) = streamed_base.apply_relaxation(step, definition)? else {
                return Ok(None);
            };
            let key = RelaxedFormKey {
                mode: FloorFormsMode::StreamedBank,
                streamed_embedding: reclaimed_embedding,
                streamed_normalized,
                step: Some(step),
            };
            let Some(forms) = cache.materialize(key, &stepped, definition)? else {
                return Ok(None);
            };
            match try_rung(&forms)? {
                std::ops::ControlFlow::Break(found) => Ok(Some(found)),
                std::ops::ControlFlow::Continue(next_single) => {
                    *single_alloc = next_single;
                    Ok(None)
                }
            }
        };
        if eff_exact <= max_device_available {
            if let Some(&tightest_draft) = steps
                .iter()
                .rev()
                .find(|s| matches!(s, RelaxationStep::DraftingSlots(_)))
            {
                if let Some(found) = try_step(tightest_draft, &mut single_allocation_short)? {
                    return Ok(Some(found));
                }
            }
        }
        if single_allocation_short && eff_prefill <= max_device_available {
            if let Some(&tightest_prefill) = steps
                .iter()
                .rev()
                .find(|s| matches!(s, RelaxationStep::PrefillRows { .. }))
            {
                if let Some(found) = try_step(tightest_prefill, &mut single_allocation_short)? {
                    return Ok(Some(found));
                }
            }
        }
        if eff_exact <= max_device_available {
            if let Some(&decode_step) = steps
                .iter()
                .find(|s| matches!(s, RelaxationStep::DecodeRows(_)))
            {
                if let Some(found) = try_step(decode_step, &mut single_allocation_short)? {
                    return Ok(Some(found));
                }
            }
        }
        Ok(None)
    }
}

impl ExecutionPlanDraft {
    /// The draft with its recorded graphs priced at `pricing`: the one
    /// term of its charge the machine's graph cost records move
    /// (`AssessmentMemoryBounds::recorded_graph_bytes`, a group's class).
    pub fn with_graph_pricing(mut self, pricing: crate::platform::GraphPricing) -> Self {
        self.device.graph_pricing = pricing;
        self
    }

    /// The draft's [`FloorForms`] under the load's own `limit`, its primary
    /// form's structure charged by `structure` (any secondary resident form
    /// reuses non-target family bounds from the bank form); or why no form
    /// holds its experts, as a load's placement refuses them.
    pub fn floor_forms<T: Sync, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        limit: Option<WeightBound>,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
    ) -> Result<FloorForms<T>, E> {
        let (forms, _) = self.floor_forms_inner(
            definition,
            limit,
            structure,
            None::<fn(&HeldForm<T>)>,
        )?;
        Ok(forms)
    }

    /// [`Self::floor_forms`], also running `after_primary` against the primary
    /// form as soon as it is ready: for a banked model with a secondary
    /// resident form, `after_primary` overlaps with certifying that resident
    /// form (`reusing_non_target`) on the assessment pool.
    pub fn floor_forms_with_primary<T: Sync, U: Send, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        limit: Option<WeightBound>,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
        after_primary: impl FnOnce(&HeldForm<T>) -> U + Send,
    ) -> Result<(FloorForms<T>, U), E> {
        let (forms, out) = self.floor_forms_inner(definition, limit, structure, Some(after_primary))?;
        Ok((forms, out.expect("Some(after_primary) always produces Some(U)")))
    }

    fn floor_forms_inner<T: Sync, U: Send, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        limit: Option<WeightBound>,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
        after_primary: Option<impl FnOnce(&HeldForm<T>) -> U + Send>,
    ) -> Result<(FloorForms<T>, Option<U>), E> {
        let bound = HeldBound::of(limit, super::MemoryBudget::of_stable(&self.device)?.capacity());
        self.floor_forms_at_bound(definition, bound, structure, after_primary, true, FloorFormsMode::Full)
    }

    fn floor_forms_at_bound<T: Sync, U: Send, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
        after_primary: Option<impl FnOnce(&HeldForm<T>) -> U + Send>,
        attach_relaxation: bool,
        mode: FloorFormsMode,
    ) -> Result<(FloorForms<T>, Option<U>), E> {
        let relaxed_cache = attach_relaxation.then(|| RelaxedFloorCache::new(self.clone(), bound));
        let form = |draft: Self, relaxed: Option<std::sync::Arc<RelaxedFloorCache>>| -> Result<HeldForm<T>, E> {
            let (structure, more) = structure(&draft)?;
            Ok(HeldForm { draft, structure, more, relaxed })
        };
        if mode == FloorFormsMode::ResidentOnly {
            let has_resident = stage_timer::time_stage(
                |t, ns| t.ff_whole_chains_ns += ns,
                || self.whole_chains(definition, bound),
            )?
            .is_some();
            if !has_resident {
                return Err(PlanError::Unstreamed(UnstreamedExperts::Unrouted).into());
            }
            let resident = form(self.held_whole_at(definition, 1)?, relaxed_cache)?;
            let primary_out = after_primary.map(|f| f(&resident));
            return Ok((FloorForms::Resident(Box::new(resident)), primary_out));
        }
        let bank = match stage_timer::time_stage(
            |t, ns| t.ff_bank_ceiling_ns += ns,
            || self.bank_ceiling(definition, bound, None),
        )? {
            Ok(BankCeiling { whole, ceiling, .. }) => {
                let bank = whole.bank();
                if mode == FloorFormsMode::WholeStreamable && !bank.whole_at(ceiling) {
                    // Whole-streamable relaxation only evaluates whole banks
                    // (`ceiling == experts`); skip certifying a partial bank
                    // that `try_whole_on` will immediately ignore.
                    Err(UnstreamedExperts::Unrouted)
                } else {
                    let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
                    let points = stage_timer::time_stage(
                        |t, ns| t.ff_rising_ns += ns,
                        || rising(bank.floor(), ceiling, &reserved),
                    )?;
                    let experts = bank.max_slots();
                    let build_windowed = mode != FloorFormsMode::WholeStreamable;
                    let ladder = if build_windowed { bank.window_ladder() } else { Vec::new() };
                    let prior_ceiling = self.prior_ceiling_for(bank);
                    let prior_host_cap = self.load.bank.as_ref().and_then(|bank| bank.host_cap);
                    let (draft, windowed) = if ladder.len() > 1 {
                        #[cfg(test)]
                        let (draft, context) = {
                            let draft = whole.resized(ceiling, ceiling, PassLaunches::FLOOR)?;
                            let context = std::sync::Arc::new(WindowedBankContext {
                                bound,
                                prior_ceiling,
                                prior_host_cap,
                                whole,
                                definition: definition.clone(),
                            });
                            (draft, context)
                        };
                        #[cfg(not(test))]
                        let (draft, context) = {
                            let draft = whole.into_resized(ceiling, ceiling, PassLaunches::FLOOR)?;
                            let context = std::sync::Arc::new(WindowedBankContext {
                                bound,
                                prior_ceiling,
                                prior_host_cap,
                            });
                            (draft, context)
                        };
                        let windowed = ladder[1..]
                            .iter()
                            .map(|&window_slots| WindowedBankForm {
                                context: std::sync::Arc::clone(&context),
                                window_slots,
                                rung: std::sync::OnceLock::new(),
                                structure: std::sync::OnceLock::new(),
                            })
                            .collect();
                        (draft, windowed)
                    } else {
                        (whole.into_resized(ceiling, ceiling, PassLaunches::FLOOR)?, Vec::new())
                    };
                    Ok(BankForm { form: form(draft, relaxed_cache.clone())?, experts, points, windowed })
                }
            }
            Err(NoBank::Bound { bound: limit_bound, needed }) => {
                if let Some(streamed) = self.with_streamed_embedding(definition)? {
                    return streamed.floor_forms_at_bound(
                        definition,
                        bound,
                        structure,
                        after_primary,
                        attach_relaxation,
                        mode,
                    );
                }
                return Err(PlanError::WeightBound { bound: limit_bound, needed }.into());
            }
            Err(NoBank::Unstreamed(reason)) => Err(reason),
            Err(no @ NoBank::Short { .. }) => unreachable!("a bank's ceiling asks no room, so it is never {no:?}"),
        };
        let has_resident = if mode == FloorFormsMode::StreamedBank {
            false
        } else {
            stage_timer::time_stage(
                |t, ns| t.ff_whole_chains_ns += ns,
                || self.whole_chains(definition, bound),
            )?
            .is_some()
        };
        match (bank, has_resident) {
            (Ok(bank), true) => {
                let certify_resident = || -> Result<(Self, crate::assessment::StructuralCharge), E> {
                    let resident_draft = self.held_whole_at(definition, 1)?;
                    let resident_structure = bank
                        .form
                        .structure
                        .reusing_non_target(definition, &resident_draft)
                        .map_err(|error| E::from(charge_error(error)))?;
                    Ok((resident_draft, resident_structure))
                };
                let (primary_out, resident_res) = match after_primary {
                    Some(after_primary) => {
                        let bank_form = &bank.form;
                        let device_props = bank_form.draft.device().properties();
                        let (out, res) = crate::assessment::pool::join(
                            move || {
                                let _sizing =
                                    crate::programs::graph::sizing::SizingScope::enter_with_device(
                                        device_props,
                                    );
                                after_primary(bank_form)
                            },
                            certify_resident,
                        );
                        (Some(out), res)
                    }
                    None => (None, certify_resident()),
                };
                let (resident_draft, resident_structure) = resident_res?;
                Ok((
                    FloorForms::Banked {
                        bank: Box::new(bank),
                        resident: Some(Box::new(HeldForm {
                            draft: resident_draft,
                            structure: resident_structure,
                            more: (),
                            relaxed: None,
                        })),
                    },
                    primary_out,
                ))
            }
            (Ok(bank), false) => {
                let primary_out = after_primary.map(|f| f(&bank.form));
                Ok((FloorForms::Banked { bank: Box::new(bank), resident: None }, primary_out))
            }
            (Err(_), true) => {
                let resident = form(self.held_whole_at(definition, 1)?, relaxed_cache)?;
                let primary_out = after_primary.map(|f| f(&resident));
                Ok((FloorForms::Resident(Box::new(resident)), primary_out))
            }
            (Err(reason), false) => Err(PlanError::Unstreamed(reason).into()),
        }
    }
}

/// Resolve a bank's `(ceiling, ceiling_bytes, ceiling_paths)` over `[floor, top]`
/// under `bound`, evaluating an admissible whole endpoint (`whole_at_top`) with
/// its own paths before rejecting the staged floor or searching the partial
/// interval. Because `shared_decode_stage_bytes_at` drops to zero at `whole`
/// while `resident_charge` is block-rounded, `whole` can cost less than partial
/// candidates (including `floor` on a final block plateau).
fn resolve_ceiling<P>(
    floor: u64,
    top: u64,
    whole_at_top: bool,
    bound: HeldBound,
    binary_partial: bool,
    mut price: P,
) -> Result<Result<(u64, CeilingPrice, super::BankPaths), NoBank>, PlanError>
where
    P: FnMut(u64) -> Result<(CeilingPrice, super::BankPaths), PlanError>,
{
    let whole = if whole_at_top {
        let (whole_price, whole_paths) = price(top)?;
        if bound.admits(whole_price) {
            return Ok(Ok((top, whole_price, whole_paths)));
        }
        Some((whole_price, whole_paths))
    } else {
        None
    };
    if floor >= top {
        let (entry_price, paths) = match whole {
            Some(whole) => whole,
            None => price(floor)?,
        };
        if let Some(limit) = bound.limit.filter(|_| !bound.admits_limit(entry_price)) {
            return Ok(Err(NoBank::Bound { bound: limit, needed: bound.needed_for_limit(entry_price) }));
        }
        return Ok(Ok((floor, entry_price, paths)));
    }
    let partial_top = if whole.is_some() { top - 1 } else { top };
    if binary_partial {
        let (floor_price, floor_paths) = price(floor)?;
        if let Some(limit) = bound.limit.filter(|_| !bound.admits_limit(floor_price)) {
            if let Some((whole_price, whole_paths)) = whole {
                if bound.admits_limit(whole_price) {
                    return Ok(Ok((top, whole_price, whole_paths)));
                }
                let needed = bound
                    .needed_for_limit(floor_price)
                    .min(bound.needed_for_limit(whole_price));
                return Ok(Err(NoBank::Bound { bound: limit, needed }));
            }
            return Ok(Err(NoBank::Bound { bound: limit, needed: bound.needed_for_limit(floor_price) }));
        }
        if floor >= partial_top || !bound.admits(floor_price) {
            return Ok(Ok((floor, floor_price, floor_paths)));
        }
        let (mut lo, mut lo_price, mut lo_paths, mut hi) = (floor, floor_price, floor_paths, partial_top + 1);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let (mid_price, mid_paths) = price(mid)?;
            if bound.admits(mid_price) {
                lo = mid;
                lo_price = mid_price;
                lo_paths = mid_paths;
            } else {
                hi = mid;
            }
        }
        Ok(Ok((lo, lo_price, lo_paths)))
    } else {
        // In `Priced` mode, path reserve can decrease across a resident-charge
        // plateau, so partial cost is not monotone: scan `[floor, partial_top]`
        // to find the highest feasible candidate before rejecting or falling back.
        let mut floor_entry = None;
        let mut best_device = None;
        let mut first_limit = None;
        let mut min_needed = whole.map_or(u64::MAX, |(p, _)| bound.needed_for_limit(p));
        for slots in floor..=partial_top {
            let (entry_price, paths) = price(slots)?;
            if floor_entry.is_none() {
                floor_entry = Some((entry_price, paths));
            }
            min_needed = min_needed.min(bound.needed_for_limit(entry_price));
            if bound.admits(entry_price) {
                best_device = Some((slots, entry_price, paths));
            }
            if bound.limit.is_some() && first_limit.is_none() && bound.admits_limit(entry_price) {
                first_limit = Some((slots, entry_price, paths));
            }
        }
        if let Some(found) = best_device {
            return Ok(Ok(found));
        }
        if let Some(limit) = bound.limit {
            if let Some(found) = first_limit {
                return Ok(Ok(found));
            }
            if let Some((whole_price, whole_paths)) = whole {
                if bound.admits_limit(whole_price) {
                    return Ok(Ok((top, whole_price, whole_paths)));
                }
            }
            return Ok(Err(NoBank::Bound { bound: limit, needed: min_needed }));
        }
        let (floor_price, floor_paths) = floor_entry.expect("floor <= partial_top");
        Ok(Ok((floor, floor_price, floor_paths)))
    }
}

/// The path `bank` carries, priced on `prices` at `slots` held of each
/// layer (`BankPrices::paths`): its least move's stored bytes along the
/// stored read line.
fn bank_paths(prices: &magnitude_cost_model::BankPrices, bank: &super::ExpertBankPlan, slots: u64) -> Result<super::BankPaths, PlanError> {
    let bytes = bank.least_move_bytes().map_err(PlanError::ResourcePlanning)?;
    let held = bank.held_slots(slots, 0);
    let saturation_bytes = seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
    let records = prices
        .paths(bytes, &held, saturation_bytes)
        .unwrap_or(magnitude_cost_model::PathRecords::NONE);
    Ok(super::BankPaths::Priced { line: prices.read(), records })
}

/// Host-store bytes attributable to `bank`'s path-dependent allocations
/// (staging buffers, commit tables, and the linked host tier's landing
/// reserve) at `paths`.
fn host_bytes_for_paths(
    bank: &super::ExpertBankPlan,
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    paths: super::BankPaths,
) -> Result<u64, PlanError> {
    let mut demand = bank
        .paths_layout_demand(paths)
        .map_err(PlanError::ResourcePlanning)?;
    if bank.tiered() {
        let host_floor = bank
            .host_charge_with_paths(0, paths)
            .map_err(PlanError::ResourcePlanning)?;
        demand = demand
            .checked_plus(crate::memory::ClaimDemand::pooled(
                super::BankTier::Host,
                host_floor,
            ))
            .ok_or(PlanError::Arithmetic("bank path host demand overflows"))?;
    }
    Ok(crate::StoreDemands::from_claim_demand(topology, executor, demand)
        .map_err(PlanError::ResourcePlanning)?
        .host_store_bytes()
        .unwrap_or(0))
}

/// Componentwise covering envelope (`max` of `ahead` and `reserve`) over all
/// states in a detected `BankPaths` cycle (`cycle` plus `current`).
fn cycle_envelope(cycle: &[super::BankPaths], current: super::BankPaths) -> super::BankPaths {
    let mut ahead = current.records().ahead;
    let mut reserve = current.records().reserve;
    for path in cycle {
        let records = path.records();
        ahead = ahead.max(records.ahead);
        reserve = reserve.max(records.reserve);
    }
    match current {
        super::BankPaths::Priced { line, .. } => super::BankPaths::Priced {
            line,
            records: magnitude_cost_model::PathRecords { ahead, reserve },
        },
        super::BankPaths::Unpriced => super::BankPaths::Unpriced,
    }
}

fn covers(paths: super::BankPaths, next: super::BankPaths) -> bool {
    let a = paths.records();
    let b = next.records();
    a.ahead >= b.ahead && a.reserve >= b.reserve
}

fn with_records(base: super::BankPaths, ahead: u64, reserve: u64) -> super::BankPaths {
    match base {
        super::BankPaths::Priced { line, .. } => super::BankPaths::Priced {
            line,
            records: magnitude_cost_model::PathRecords {
                ahead,
                reserve: reserve.max(ahead),
            },
        },
        super::BankPaths::Unpriced => super::BankPaths::Unpriced,
    }
}

/// Settle `paths` to a fixed point of `step`.
///
/// Runs Picard iteration while `reserve` moves monotonically (settling the
/// common 1–2 step case with no extra probes). On a direction reversal in
/// `reserve` (anti-monotone negative feedback between `reserve` and settled
/// slots), switches to a bracketed binary search over `lo..=hi` that finds
/// either an exact fixed point or the tightest self-covering integer pair
/// (`paths >= step(paths)`) in `O(log(hi - lo))` steps. Any remaining cycle
/// (such as `ahead`-only oscillation at constant `reserve`) falls back to the
/// componentwise covering envelope over the cycle.
pub(crate) fn settle_bank_paths<T, E>(
    initial: super::BankPaths,
    mut step: impl FnMut(super::BankPaths) -> Result<(T, Option<super::BankPaths>), E>,
) -> Result<(super::BankPaths, T, usize), E> {
    let mut paths = initial;
    let mut seen = Vec::new();
    let mut settles = 0usize;
    let mut prev: Option<(super::BankPaths, super::BankPaths)> = None;
    let mut best: Option<(super::BankPaths, T)> = None;

    let bracket = loop {
        let (value, next) = step(paths)?;
        settles += 1;
        let Some(next) = next else {
            return Ok((paths, value, settles));
        };
        if next == paths {
            return Ok((paths, value, settles));
        }

        let r = paths.records().reserve;
        let r_next = next.records().reserve;
        if let Some((prev_p, prev_next)) = prev {
            let prev_r = prev_p.records().reserve;
            let prev_r_next = prev_next.records().reserve;
            // A direction reversal in `reserve` brackets a self-covering
            // transition: `lo` under-covers (`f(lo) > lo`) and `hi` covers
            // `reserve` (`f(hi) <= hi`), with `lo < hi`.
            if prev_r_next < prev_r && r_next > r {
                // DOWN then UP: `prev_p` is `hi`, `paths` is `lo`.
                if !best.as_ref().is_some_and(|(p, _)| *p == prev_p) {
                    best = None;
                }
                let ahead = paths.records().ahead.max(next.records().ahead);
                break (r, prev_r, ahead);
            }
            if prev_r_next > prev_r && r_next < r {
                // UP then DOWN: `prev_p` is `lo`, `paths` is `hi`.
                best = covers(paths, next).then_some((paths, value));
                let ahead = paths.records().ahead.max(next.records().ahead);
                break (prev_r, r, ahead);
            }
        }

        if let Some(cycle_start) = seen.iter().position(|&p| p == next) {
            let envelope = cycle_envelope(&seen[cycle_start..], paths);
            if envelope == paths {
                return Ok((paths, value, settles));
            }
            let (value, _) = step(envelope)?;
            settles += 1;
            return Ok((envelope, value, settles));
        }

        best = covers(paths, next).then_some((paths, value));
        prev = Some((paths, next));
        seen.push(paths);
        paths = next;
    };

    let (mut lo, mut hi, mut ahead) = bracket;
    lo = lo.max(ahead.saturating_sub(1));
    if hi <= ahead {
        hi = ahead;
    }

    while hi.saturating_sub(lo) > 1 {
        let mid = lo + (hi - lo) / 2;
        let probe = with_records(paths, ahead, mid);
        let (value, next) = step(probe)?;
        settles += 1;
        let Some(next) = next else {
            return Ok((probe, value, settles));
        };
        if next == probe {
            return Ok((probe, value, settles));
        }
        let next_rec = next.records();
        if next_rec.ahead > ahead {
            ahead = next_rec.ahead;
            if next_rec.reserve > probe.records().reserve {
                lo = probe.records().reserve;
            }
            lo = lo.max(ahead.saturating_sub(1));
            if hi <= ahead {
                hi = ahead;
                break;
            }
            continue;
        }
        if next_rec.reserve <= probe.records().reserve {
            best = Some((probe, value));
            hi = probe.records().reserve;
        } else {
            lo = probe.records().reserve;
        }
    }

    if let Some((best_paths, best_value)) = best {
        if best_paths.records().reserve <= hi.max(ahead) {
            return Ok((best_paths, best_value, settles));
        }
    }
    let envelope = with_records(paths, ahead, hi.max(ahead));
    let (value, _) = step(envelope)?;
    settles += 1;
    Ok((envelope, value, settles))
}

/// How [`ExecutionPlanDraft::ceiling_of`] prices a bank's path records at
/// each slot count.
#[derive(Clone, Copy)]
enum CeilingPaths<'a> {
    /// Held fixed at the bank's own `paths` (an unpriced plan, or one
    /// iteration of [`ExecutionPlanDraft::with_paths`]).
    Fixed,
    /// Priced at each slot count from the machine's measured bank prices.
    Priced(&'a magnitude_cost_model::BankPrices),
}

/// What every plan of a bank is granted from ([`ExecutionPlanDraft::bank_ceiling`]).
struct BankCeiling {
    /// The draft with its bank of every expert.
    whole: ExecutionPlanDraft,
    /// The most slots its weights' bound holds.
    ceiling: u64,
    /// Its prompt groups' places: the most launches a pass covers.
    places: PassLaunches,
}

/// Reachable bank ceiling and floor charge produced by
/// [`ExecutionPlanDraft::tighten_reachable_ceiling`], boxed so `settle_bank`
/// keeps its stack frame compact.
struct TightenedBankFloor {
    ceiling: u64,
    points: Vec<u64>,
    mandatory: ExecutionPlanDraft,
    structure: crate::assessment::StructuralCharge,
    floor_charge: AssessmentMemoryCharge,
}

/// Fitted `(direct_prefill_once, chunk_div, experts_shared)` candidate for one
/// `pass` width returned by [`ExecutionPlanDraft::fit_bank_pass_candidates`].
struct FittedPassCandidate {
    direct: bool,
    chunk_div: u64,
    experts_shared: bool,
    charge: AssessmentMemoryCharge,
    mandatory_bytes: u64,
    serving_room: u64,
    parks_drafter: bool,
    park_host: u64,
    idle_class: u64,
    chained_window: u64,
    total_idle_host: u64,
    total_host: Option<u64>,
}

/// Best-priced pass candidate selected across the pass ladder in
/// [`ExecutionPlanDraft::settle_bank`].
struct ChosenPassCandidate {
    pass: PassLaunches,
    direct_prefill_once: bool,
    pass_chunk_div: u64,
    pass_experts_shared: bool,
    mandatory_bytes: u64,
    serving_room: u64,
    parks_drafter: bool,
    idle_class: u64,
    idle_host: u64,
    seconds: f64,
}

/// Geometric scratch-window ladder from `widest` (`P = 1`) down to `floor`
/// (`round_records`), halving `ceil(widest / P)` across `P = 2, 4, 8, ...`:
/// shared identically by runtime planning (`bank_ceiling`, `streamed_in`)
/// and assessment (`floor_forms`, `assess_execution_fit`).
fn window_ladder(widest: u64, floor: u64) -> Vec<u64> {
    let floor = floor.min(widest);
    let mut ladder = vec![widest];
    let mut p = 2u64;
    while *ladder.last().expect("ladder begins with widest") > floor {
        let next = widest.div_ceil(p).max(floor);
        if ladder.last() != Some(&next) {
            ladder.push(next);
        }
        p = p.saturating_mul(2);
    }
    ladder
}

impl super::ExpertBankPlan {
    /// The scratch-window ladder (`window_ladder`) from the bank's window
    /// down to its round's records: the rungs a load and its assessment
    /// walk below the bank, its own window first.
    pub fn window_ladder(&self) -> Vec<u64> {
        window_ladder(self.window_slots(), self.round_records())
    }
}

/// The sizes of `from..=to` a holding steps through: the most of each
/// `charge` level, `from`'s first and `to` last. A size whose charge is
/// its predecessor's costs nothing more, so it is held with it.
///
/// `charge` is monotonically non-decreasing on `from..=to`; each distinct
/// charge plateau is jumped in $O(\log(\text{to} - \text{cur}))$ queries.
fn rising(from: u64, to: u64, charge: &impl Fn(u64) -> Result<u64, PlanError>) -> Result<Vec<u64>, PlanError> {
    let mut points = Vec::new();
    let mut cur = from;
    let mut level = charge(cur)?;
    if from >= to {
        points.push(to);
        return Ok(points);
    }
    let top = charge(to)?;
    while level < top {
        let next_charge = charge(cur + 1)?;
        if next_charge > level {
            points.push(cur);
            cur += 1;
            level = next_charge;
            continue;
        }
        // Invariant: `charge(lo) <= level` and `charge(hi) == hi_charge > level`.
        let mut lo = cur + 1;
        let mut hi = to;
        let mut hi_charge = top;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_charge = charge(mid)?;
            if mid_charge <= level {
                lo = mid;
            } else {
                hi = mid;
                hi_charge = mid_charge;
            }
        }
        points.push(lo);
        cur = hi;
        level = hi_charge;
    }
    points.push(to);
    Ok(points)
}

fn weight_bytes(load: &ModelLoadPlan) -> Result<u64, PlanError> {
    load.weight_bytes().map_err(PlanError::ResourcePlanning)
}

fn device_weight_bytes(load: &ModelLoadPlan, split_host: bool) -> Result<u64, PlanError> {
    load.device_weight_bytes(split_host).map_err(PlanError::ResourcePlanning)
}

/// Single-owner check for whether `selected` can stream routed experts of
/// `definition` through an [`ExpertBank`](crate::experts::ExpertBank)
/// (requires a host tier beside device storage and backend bank kernels for
/// every routed form in `definition`). Opens no device.
pub fn device_supports_streamed_experts(
    selected: &SelectedDevice,
    definition: &ModelDefinition,
) -> bool {
    let host = crate::platform::host_tier(&selected.reading.topology, &selected.info);
    bank_substrate(
        selected.info.backend(),
        selected.info.limits().allocations(),
        host,
        selected.info.has_side_queue(),
        selected.info.is_wddm(),
        definition,
    )
    .is_ok()
}

/// What a bank of `definition`'s experts streams on, of a device of
/// `backend` making its allocations as `allocations` and holding its host
/// tier `host`, or why they cannot stream: the
/// backend's entries ([`streams_experts`]) and a host tier, which every
/// miss lands in, so a bank streams only beside one.
pub(crate) fn bank_substrate(
    backend: BackendName,
    allocations: seismic::NativeAllocations,
    host: Option<HostTier>,
    has_side_queue: bool,
    wddm: bool,
    definition: &ModelDefinition,
) -> Result<super::BankSubstrate, PlanError> {
    streams_experts(backend, definition)?;
    let Some(host) = host else {
        return Err(PlanError::Unstreamed(UnstreamedExperts::Untiered {
            backend,
            reason: "its backend places no host storage beside its device's own".to_owned(),
        }));
    };
    Ok(super::BankSubstrate {
        backend,
        allocations,
        host,
        has_side_queue,
        wddm,
        site_workers: 1,
        mapped_bank: matches!(host, HostTier::Unified(_)),
    })
}

/// Refuse a backend without every entry of the bank of each routed form
/// the model has, or, beside a fused layer, without the shared-route decode
/// form its bank-served decode takes.
fn streams_experts(
    backend: BackendName,
    definition: &ModelDefinition,
) -> Result<(), PlanError> {
    use crate::native::{BankRouteForm, ExpertBankKernels};
    use crate::operators::routed::{fused_graph::DecodeForm, is_fused, routed_ffn};
    let refused = || PlanError::Unstreamed(crate::UnstreamedExperts::Backend(backend));
    let (mut has_fused, mut has_general) = (false, false);
    for (_, sublayer) in definition.decoder.sublayers() {
        if let Some(routed) = routed_ffn(&sublayer.op) {
            let plain_input = matches!(
                crate::operators::sublayer_source(&sublayer.input),
                Ok(crate::operators::SublayerSource::Mix(_))
            );
            if is_fused(routed) || plain_input {
                has_fused = true;
            } else {
                has_general = true;
            }
            if has_fused && has_general {
                break;
            }
        }
    }
    for (present, form) in [
        (has_fused, BankRouteForm::Fused),
        (has_general, BankRouteForm::General),
    ] {
        if !present {
            continue;
        }
        let declared = ExpertBankKernels::declared(backend, form)
            .map_err(|error| PlanError::ResourcePlanning(error.to_string()))?;
        let decodes = match form {
            BankRouteForm::Fused => {
                DecodeForm::of(backend).map_err(PlanError::ResourcePlanning)?
                    == DecodeForm::SharedRoute
            }
            BankRouteForm::General => true,
        };
        if !(declared && decodes) {
            return Err(refused());
        }
    }
    Ok(())
}

pub struct ExecutionPlanner;

impl ExecutionPlanner {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        device: &SelectedDevice,
        manifest: &PackageManifest,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        path: ExecutionPath,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
    ) -> Result<ExecutionPlanDraft, PlanError> {
        let BackendPlan {
            backend,
            components,
            load,
            programs,
            capabilities,
            policy,
        } = Self::backend_plan(
            device.info.backend(),
            manifest,
            definition,
            selection,
            path,
            method,
            codec,
            limits,
        )?;
        let load = load.with_prefill_submission(
            crate::programs::graph::PrefillSubmission::for_device(
                device.info.prefers_direct_prefill(),
            ),
        );
        Ok(ExecutionPlanDraft {
            device: Box::new(PlannedDevice {
                selector: device.info.selector(),
                backend,
                name: device.info.name().to_owned(),
                tensor_operations: device.info.forms_tensor_operations(),
                max_allocation_bytes: device.info.limits().max_allocation.bytes(),
                host: device.host_tier,
                executor: device.info.clone(),
                reading: device.reading.clone(),
                graph_pricing: device.graph_cost,
            }),
            components,
            load: Box::new(load),
            programs: Box::new(programs),
            capabilities,
            policy,
            forbid_drafter_parking: false,
        })
    }

    /// The model's plan on `backend`, which is all the planner reads of a
    /// device: [`Self::prepare`] adds the selected device to it.
    #[allow(clippy::too_many_arguments)]
    pub fn backend_plan(
        backend: BackendName,
        manifest: &PackageManifest,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        path: ExecutionPath,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
    ) -> Result<BackendPlan, PlanError> {
        if path == ExecutionPath::Native && codec == KvCodec::RotatedK4V4 {
            return Err(PlanError::Unsupported("native rotated K4/V4 KV codec"));
        }
        if selection.head != method.drafts() {
            return Err(PlanError::Topology("method and head selection disagree"));
        }
        match method {
            PlannedMethod::Mtp { .. }
                if definition.head.is_none() || definition.draft.is_some() =>
            {
                return Err(PlanError::Topology(
                    "MTP drafts with the definition's head alone",
                ));
            }
            PlannedMethod::DFlash { .. }
                if definition.draft.is_none() || definition.head.is_some() =>
            {
                return Err(PlanError::Topology(
                    "DFlash drafts with the definition's separate draft alone",
                ));
            }
            _ => {}
        }
        let layout = super::resident_layout(path, backend);
        let load = stage_timer::time_stage(
            |t, ns| t.pr_load_derive_ns += ns,
            || ModelLoadPlan::derive(manifest, definition, selection, layout, method, limits),
        )
        .map_err(PlanError::InvalidDefinition)?;
        // Native entries import the weights, through record ports.
        let load = match path {
            ExecutionPath::Native => stage_timer::time_stage(
                |t, ns| t.pr_record_ports_ns += ns,
                || load.with_record_ports(backend),
            ),
            ExecutionPath::Planned => load,
        };
        // The head in progressive planes, where the backend reads them.
        let load = if path == ExecutionPath::Native
            && crate::programs::graph::readout::reads_progressive_heads(backend)
                .map_err(PlanError::ResourcePlanning)?
        {
            stage_timer::time_stage(
                |t, ns| t.pr_readout_candidates_ns += ns,
                || load.with_readout_candidates(definition),
            )
            .map_err(PlanError::InvalidDefinition)?
        } else {
            load
        };
        let programs = stage_timer::time_stage(
            |t, ns| t.pr_program_plan_ns += ns,
            || load.program_plan(definition, codec),
        )?;
        let target = ArtifactComponent {
            kind: ArtifactComponentKind::Target,
            identity: manifest.target.identity,
        };
        let vision = if selection.vision {
            manifest
                .projector
                .as_ref()
                .map(|projector| ArtifactComponent {
                    kind: ArtifactComponentKind::Projector,
                    identity: projector.identity,
                })
        } else {
            None
        };
        if selection.vision && vision.is_none() {
            return Err(PlanError::Topology(
                "enabled vision has no projector component",
            ));
        }
        // The head block chains on the device, so the draft width is bounded
        // by the sealed head graphs, not by the head's depth.
        let max_draft_proposals = match method {
            PlannedMethod::Plain => None,
            PlannedMethod::Mtp {
                greedy_proposals,
                sampled_proposals,
                ..
            } => {
                if greedy_proposals == 0
                    || sampled_proposals == 0
                    || greedy_proposals.max(sampled_proposals) > MAX_DRAFT_PROPOSALS
                    || method.widest() > greedy_proposals.max(sampled_proposals)
                {
                    return Err(PlanError::Unsupported("MTP proposal width"));
                }
                Some(greedy_proposals.max(sampled_proposals))
            }
            // One block pass drafts every neural proposal, so `proposals` is
            // bounded by the draft's block, while `AdaptiveWidened` may extend
            // linear verification up to `MAX_DRAFT_PROPOSALS` (`VERIFY_ROWS - 1`)
            // for zero-cost PLD leaf-grafting.
            PlannedMethod::DFlash { proposals, widths } => {
                let most = definition.draft.as_ref().map_or(0, super::draft_proposals);
                let max_verify = match widths {
                    crate::DraftWidths::AdaptiveWidened { max_verify } => max_verify,
                    _ => proposals,
                };
                if proposals == 0
                    || proposals > most
                    || method.widest() > proposals
                    || max_verify < proposals
                    || max_verify > MAX_DRAFT_PROPOSALS
                {
                    return Err(PlanError::Unsupported("DFlash proposal width"));
                }
                Some(max_verify)
            }
        };
        if programs.drafts_with_head() != matches!(method, PlannedMethod::Mtp { .. })
            || programs.draft().is_some() != matches!(method, PlannedMethod::DFlash { .. })
            || programs.vision().is_some() != selection.vision
        {
            return Err(PlanError::Topology(
                "enabled components and program slots disagree",
            ));
        }
        // The drafter's component: the target's embedded head, or the
        // separate draft.
        let head = match method {
            PlannedMethod::Plain => None,
            PlannedMethod::Mtp { .. } => Some(target),
            PlannedMethod::DFlash { .. } => Some(ArtifactComponent {
                kind: ArtifactComponentKind::Draft,
                identity: manifest
                    .draft
                    .as_ref()
                    .ok_or(PlanError::Topology("DFlash has no draft component"))?
                    .identity,
            }),
        };
        Ok(BackendPlan {
            backend,
            components: ComponentPlan {
                target,
                head,
                vision,
            },
            load,
            programs,
            capabilities: CapabilityPlan {
                max_draft_proposals,
                vision: selection.vision,
            },
            policy: ResolvedPolicy {
                path,
                method,
                codec,
                selection,
                limits,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No measured figures: a placement from memory alone, its bank's path
    /// unpriced.
    fn memory_alone() -> Priced<crate::planning::PlanPrices> {
        Priced::Unavailable("the test places from memory alone".into())
    }

    /// The plan's prices on the synthetic machine's measurements.
    fn synthetic() -> Priced<super::super::PlanPrices> {
        Priced::Measured(crate::assessment::synthetic::plan_prices())
    }

    /// The plan's prices before the machine's costs are measured.
    fn pending() -> Priced<super::super::PlanPrices> {
        Priced::Pending(crate::assessment::PendingPrices::standing(crate::assessment::PointRequest::Costs(crate::assessment::CostWalk::Required)))
    }

    /// A holding steps where its charge rises, each step holding the most
    /// sizes of its charge: a size that costs nothing more comes free.
    #[test]
    fn a_holding_steps_only_where_its_charge_rises() {
        let linear = |from: u64, to: u64, charge: &dyn Fn(u64) -> u64| {
            let mut points = Vec::new();
            let mut level = charge(from);
            for size in from + 1..=to {
                let next = charge(size);
                if next > level {
                    points.push(size - 1);
                    level = next;
                }
            }
            points.push(to);
            points
        };
        let check = |from: u64, to: u64, f: &dyn Fn(u64) -> u64| {
            let got = rising(from, to, &|s| Ok::<_, PlanError>(f(s))).unwrap();
            assert_eq!(got, linear(from, to, f), "mismatch for range {from}..={to}");
        };

        let charge = |slots: u64| Ok::<_, PlanError>(slots.div_ceil(4) * 100);
        assert_eq!(rising(2, 13, &charge).unwrap(), vec![4, 8, 12, 13]);
        assert_eq!(rising(5, 5, &charge).unwrap(), vec![5]);

        // Edge cases: from == to, constant, every-slot jump, plateau at start/end.
        check(0, 0, &|s| s * 10);
        check(7, 7, &|_| 42);
        check(1, 200, &|_| 100);
        check(1, 50, &|s| s * 10);
        check(0, 100, &|s| if s == 0 { 10 } else { 20 });
        check(0, 100, &|s| if s < 100 { 10 } else { 20 });
        check(1, 100, &|s| if s < 30 { 10 } else if s < 70 { 20 } else { 30 });
        for step in [1u64, 2, 3, 4, 7, 16, 64] {
            check(0, 257, &|s| s.div_ceil(step) * 100);
            check(3, 257, &|s| s.div_ceil(step) * 100);
        }
    }

    /// The recorded RTX 3090 with `host` bytes of host RAM free, CUDA's
    /// pooled graph memory as it measured it.
    fn rtx3090(host: u64) -> (seismic::DeviceTopology, seismic::Status, crate::platform::SelectedDevice) {
        recorded(seismic::fixtures::recorded::rtx3090(), BackendName::Cuda, host, RTX3090_CUDA_GRAPHS)
    }

    /// `topology`'s `backend` executor with `host` bytes of host RAM free,
    /// its graphs costing `cost`.
    fn recorded(
        topology: seismic::DeviceTopology,
        backend: BackendName,
        host: u64,
        cost: seismic::GraphCost,
    ) -> (seismic::DeviceTopology, seismic::Status, crate::platform::SelectedDevice) {
        use crate::platform::{GraphPricing, ReleaseRate};
        let info = topology.executors().iter().find(|executor| executor.backend() == backend).unwrap().clone();
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, host),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(&topology, &status, &release, info, GraphPricing::Measured(cost));
        (topology, status, device)
    }

    /// [`recorded`] of the recorded RTX 3090 machine whose `backend` device
    /// grants `grant` bytes (`seismic::fixtures::rtx3090_granting`), the
    /// stable grant every plan and its assessment fit into
    /// (`FitMode::Stable`).
    fn rtx3090_granted(
        backend: BackendName,
        host: u64,
        cost: seismic::GraphCost,
        grant: u64,
    ) -> (seismic::DeviceTopology, seismic::Status, crate::platform::SelectedDevice) {
        recorded(seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(backend, grant)), backend, host, cost)
    }

    /// What the RTX 3090's recorded graphs hold on each backend: CUDA's
    /// pooled driver memory as the card measured it, and Vulkan's argument
    /// chunks as the recorded engine tests take them.
    const RTX3090_CUDA_GRAPHS: seismic::GraphCost = seismic::GraphCost::Pooled { graph: 92_663, launch: 8_102, granule: 2 << 20 };
    const RTX3090_VULKAN_GRAPHS: seismic::GraphCost = seismic::GraphCost::Chunked { launch: 0, chunk: 256 << 10 };

    /// The RTX 3090's graph cost on `backend`.
    fn rtx3090_graphs(backend: BackendName) -> seismic::GraphCost {
        match backend {
            BackendName::Cuda => RTX3090_CUDA_GRAPHS,
            BackendName::Vulkan => RTX3090_VULKAN_GRAPHS,
            other => panic!("the RTX 3090's graphs are measured on CUDA and Vulkan, not {other:?}"),
        }
    }

    /// Gemma 26B q4's routed shape on the recorded RTX 3090 (24 GB, CUDA,
    /// its graphs priced as the device measured them), uncapped, planned
    /// into the device's stable room: its bank holds every expert beside
    /// an arena whose pass merges at least 512 rows, the largest whose
    /// buffers fit beside the whole bank, the largest of all where the room
    /// holds that one's. The arena holds a group of one place; a group's
    /// class beyond it is claimed as the group opens, never charged at load
    /// (memory-failures items 7 and 27).
    #[test]
    fn gemma_q4_on_a_3090_keeps_its_bank_resident_beside_a_merged_pass() {
        use crate::planning::fixtures::{LIMITS, gemma_moe_fixture_definition, gemma_moe_fixture_manifest};
        use crate::platform::DomainRole;
        // Stable fit reads no headroom.
        let (topology, status, device) = rtx3090(0);
        let definition = gemma_moe_fixture_definition();
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let executor = topology.resolve(draft.device().selector()).unwrap();
        let fit = crate::assessment::execution_memory_charge(&definition, &draft)
            .unwrap()
            .assess_fit(&topology, executor, &status)
            .unwrap();
        let allocation = fit.domains.iter().find(|domain| domain.role == DomainRole::Allocation).unwrap();
        let bound = allocation.capacity_bytes;
        let budget = crate::MemoryBudget::fixed(bound, None);
        let (planned, ()) = draft
            .with_held_experts(&definition, HeldBound::room(bound), &synthetic(), &budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap_or_else(|no| panic!("Gemma 26B q4 streams on the RTX 3090: {no:?}"));
        let bank = planned.draft().load().expert_bank().expect("a routed load banks its experts");
        let allocated = planned.draft().allocation_bytes(&definition).unwrap();
        let limits = planned.draft().policy().limits();
        assert_eq!(
            (bank.slots, bank.ceiling),
            (128, 128),
            "the bank holds every expert: resident ({:?}, {} bytes a slot, {allocated} allocated of {bound})",
            bank.pass,
            bank.slot_bytes().unwrap(),
        );
        let region = *magnitude_batching::row_classes(limits.max_launch_rows).last().unwrap() as u64;
        assert!(bank.pass.get() as u64 * region >= 512, "{:?} of {region} rows", bank.pass);
        // The plan's charge at a pass size: its pass buffers, beside a
        // group of one place.
        let committed_at = |pass: PassLaunches| {
            let draft = planned.draft().resized(bank.slots, bank.ceiling, pass).unwrap();
            let charge = crate::assessment::execution_memory_charge(&definition, &draft).unwrap();
            assert!(charge.held_pass <= pass, "{:?} holds a pass above its budget {pass:?}", charge.held_pass);
            charge.store_demands(&topology, executor).unwrap().allocation_bytes()
        };
        assert!(committed_at(bank.pass) <= bound, "{:?} and its arena fit beside the whole bank", bank.pass);
        let expected_cap = draft.whole_pass_cap(&definition).unwrap();
        let ladder = super::super::pass_ladder(
            PassLaunches::new(NonZeroUsize::new(bank.places as usize).unwrap()).min(expected_cap),
        );
        if let Some(&next) = ladder.iter().find(|&&pass| pass > bank.pass) {
            let with_class = committed_at(next);
            assert!(with_class > bound, "{next:?} and its arena ({with_class} bytes) fit the room ({bound}) beside the whole bank");
        }
        // With room for the tile-saturated whole-bank pass cap and its arena
        // beside the whole bank, that pass cap is held.
        let largest = *ladder.last().unwrap();
        let wider = committed_at(largest).max(bound);
        let wider_budget = crate::MemoryBudget::fixed(wider, None);
        let (wide, ()) = draft
            .with_held_experts(&definition, HeldBound::room(wider), &synthetic(), &wider_budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap();
        let widened = wide.draft().load().expert_bank().unwrap();
        assert_eq!((widened.slots, widened.ceiling), (128, 128), "the wider room keeps the whole bank");
        assert_eq!(widened.pass, largest, "{:?} of {} places (whole_cap={expected_cap:?})", widened.pass, widened.places);
    }

    /// Qwen3.6 35B-A3B q4's routed shape (40 blocks of 256 experts choosing
    /// 8, hidden 2,048, intermediate 512: about 18.1 GB of Q4_0 expert
    /// stacks) on the recorded RTX 3090 (24 GB), planned as a load plans it
    /// (`with_bank`): the room holds every expert, so the bank is whole and
    /// the load never streams.
    #[test]
    fn qwen36_q4_on_an_unmeasured_3090_holds_every_expert() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let (_, _, device) = rtx3090(64 << 30);
        let definition = routed_fixture_definition(RoutedShape { layers: 40, experts: 256, selected: 8, hidden: 2048, intermediate: 512 });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        // The setup's precondition: the whole model's weights fit the
        // device with room to spare, as main's resident load of it does.
        let whole = draft.held_whole(&definition).unwrap();
        let bytes = weight_bytes(&whole.load).unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        assert!(bytes < capacity - (2 << 30), "the fixture's {bytes} weight bytes fit the 3090's {capacity} with room");
        let planned = draft
            .with_bank::<AssessmentMemoryCharge>(&definition, None, &pending())
            .unwrap_or_else(|error| panic!("Qwen3.6 35B-A3B q4 is not planned whole on an unmeasured 3090: {error:?}"));
        let bank = planned.draft().load().expert_bank().expect("a routed load banks its experts");
        assert_eq!((bank.slots, bank.ceiling), (256, 256), "every expert is held");
        assert!(bank.whole());
        assert_eq!(bank.host_slots, 0, "a whole bank holds no host tier");
    }

    /// Qwen3.6 35B-A3B q4's routed shape at 4k on the RTX 3090's Vulkan
    /// executor, its device-local heap reported as the card's budget
    /// (`VK_EXT_memory_budget`, 25,336,446,976 bytes left, read on the
    /// card) and its graphs as the RTX 3090's are taken (`RTX3090_VULKAN_GRAPHS`), planned as the load
    /// plans it before the executor's costs are measured: the room holds its
    /// experts whole, so the load holds them whole, in a whole bank or none,
    /// never a partial bank that streams what the room holds.
    #[test]
    fn qwen36_q4_on_a_vulkan_3090_at_its_budget_holds_no_partial_bank() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let (_, _, device) =
            rtx3090_granted(BackendName::Vulkan, 64 << 30, RTX3090_VULKAN_GRAPHS, 25_336_446_976);
        let mut definition = routed_fixture_definition(RoutedShape { layers: 40, experts: 256, selected: 8, hidden: 2048, intermediate: 512 });
        definition.decoder.context_limit = 4096;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        // The setup's precondition: the experts held whole, charged as every
        // way of holding them is, fit the budget's stable room.
        let whole = draft.held_whole(&definition).unwrap();
        let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
        let stable_budget = super::MemoryBudget::of_stable(&whole.device).unwrap();
        let charge = held.charge(&definition, &whole, &stable_budget).unwrap().charge().clone();
        let fit = stable_budget.fit(whole.device.topology(), whole.device.executor(), &charge).unwrap();
        assert!(
            matches!(fit.verdict, super::super::AssessmentFitVerdict::Fits),
            "the experts held whole fit the card's budget: {:?}",
            fit.verdict
        );
        // As the real load plans it: before the executor's costs are
        // measured.
        let planned = draft.clone().with_bank::<AssessmentMemoryCharge>(&definition, None, &pending()).unwrap();
        let held_as = |draft: &ExecutionPlanDraft| draft.load().expert_bank().map(|bank| (bank.slots, bank.ceiling));
        if let Some(held) = held_as(planned.draft()) {
            assert_eq!(held, (256, 256), "a bank of the experts the room holds whole is whole");
        }
        // Its assessment holds them as the load does: settled and confirmed
        // as `assess_execution_fit` settles and confirms it, from the draft
        // holding its experts as its largest plan does.
        let assessed = assessed_bank(&definition, &draft).map(|bank| (bank.slots, bank.ceiling));
        assert_eq!(assessed, held_as(planned.draft()), "the assessment holds the experts as the load does");
    }

    /// The stable room a plan fits into follows the grant the RTX 3090
    /// reports on each backend: a card planned at a grant is planned at it,
    /// not at the grant it recorded.
    #[test]
    fn the_stable_room_follows_the_grant_the_card_reports() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let mut definition = routed_fixture_definition(RoutedShape { layers: 40, experts: 256, selected: 8, hidden: 2048, intermediate: 512 });
        definition.decoder.context_limit = 4096;
        let manifest = gemma_moe_fixture_manifest(&definition);
        for backend in [BackendName::Cuda, BackendName::Vulkan] {
            let granted = |grant| rtx3090_granted(backend, 64 << 30, rtx3090_graphs(backend), grant);
            let most = seismic::fixtures::rtx3090_most_granted(backend);
            let (_, _, device) = granted(most);
            let draft = ExecutionPlanner::prepare(
                &device,
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                LIMITS,
            )
            .unwrap();
            let whole = draft.held_whole(&definition).unwrap();
            let stable_budget = super::MemoryBudget::of_stable(&whole.device).unwrap();
            let charge = HeldCharges::<AssessmentMemoryCharge>::default().charge(&definition, &whole, &stable_budget).unwrap().charge().clone();
            let room = |grant| {
                let (topology, status, device) = granted(grant);
                super::MemoryBudget::stable(&topology, &device.info, &status)
                    .unwrap()
                    .fit_whole(&whole, &charge)
                    .unwrap()
                    .available
            };
            let (less, more) = (room(most - (1 << 30)), room(most));
            assert!(less < more && more <= most, "{backend:?}: the room follows the card's grant: {less} at 1 GiB less, {more} at {most}");
        }
    }

    /// Qwen3.6 35B-A3B q4, from its catalog header, on a CUDA RTX 3090 at
    /// the room its cold load reported (`the load's experts are placed`:
    /// 24,910,168,064 bytes, its graphs at the cost that load measured), at
    /// the two workloads it is loaded for.
    ///
    /// - The KL harness decodes its eight fixtures of 4,096 tokens together
    ///   (`--batch 8`), lookahead off: eight conversations at a fit depth of
    ///   4,097, each its history and its recurrent banks (an accepted bank,
    ///   three checkpoints the prefix cache retains, and two successor
    ///   banks), with the seed beside them. Lookahead off still takes two
    ///   successors: a prompt's chunks chained across the load's places
    ///   alternate two banks (`OwnedChainedAdvance`), the second written by
    ///   the chain's second chunk. Those 54 state granules pack into 27
    ///   two-granule CUDA pool blocks (~3.57 GB), which no whole plan holds
    ///   beside the weights, so the experts stream.
    /// - The service loads one conversation (`standard_service_limits`),
    ///   lookahead on (`ModelPolicy::default`), here at 4,096, and holds the
    ///   experts whole.
    #[test]
    fn qwen36_q4_on_a_cuda_3090_streams_the_kl_harness_load_and_holds_the_served_load_whole() {
        use magnitude_family_contracts::ModelFamily;
        const ROOM: u64 = 24_910_168_064;
        const GRAPHS: seismic::GraphCost = seismic::GraphCost::Pooled { graph: 98_687, launch: 10_144, granule: 2 << 20 };
        let identity = magnitude_artifacts::PackageIdentity { target: magnitude_artifacts::ArtifactIdentity([7; 32]), projector: None };
        let target = magnitude_family_common::headers::target("qwen3.6-35b-a3b:gguf:q4");
        let declared = magnitude_family_qwen35::Qwen35Family.inspect(&target, None, identity).unwrap();
        let manifest = magnitude_artifacts::PackageManifest {
            identity,
            target: magnitude_artifacts::ComponentManifest {
                files: vec![magnitude_artifacts::ComponentFile {
                    path: "qwen3.6-35b-a3b-q4.gguf".into(),
                    size: target.tensors.iter().map(|tensor| tensor.nbytes).sum(),
                }],
                identity: identity.target,
                tensors: target.tensors.clone(),
            },
            projector: None,
            draft: None,
        };
        // The limits the engine plans a load of 512 prefill rows with
        // (`resource_limits`): `decode` rows a decode step, `exported` rows
        // of logits.
        let limits = |conversations: usize, decode: usize, exported: usize, lookahead: bool| crate::ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 512,
            max_selected_rows: decode,
            max_drafting_slots: decode,
            exported_logits_rows: exported,
            max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
            max_image_cells: 0,
            lookahead,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::new(conversations).unwrap(),
        };
        let (kl, served) = (limits(8, 8, 512, false), limits(1, 32, 0, true));
        let prepare = |device: &crate::platform::SelectedDevice, context: u64, limits| {
            let mut definition = declared.clone();
            definition.decoder.context_limit = context;
            let draft = ExecutionPlanner::prepare(
                device,
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::AffineK8V4,
                limits,
            )
            .unwrap();
            (definition, draft)
        };
        let granted = |grant| rtx3090_granted(BackendName::Cuda, 64 << 30, GRAPHS, grant);
        let most = seismic::fixtures::rtx3090_most_granted(BackendName::Cuda);
        let (_, _, card) = granted(most);
        let (definition, draft) = prepare(&card, 4097, kl);
        let whole = draft.held_whole(&definition).unwrap();
        let stable_budget = super::MemoryBudget::of_stable(&whole.device).unwrap();
        let charge = HeldCharges::<AssessmentMemoryCharge>::default().charge(&definition, &whole, &stable_budget).unwrap().charge().clone();
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            whole.load(),
            whole.policy().method(),
            whole.policy().codec(),
            whole.policy().limits(),
            crate::ResourceCapacity {
                domain_bytes: super::MemoryBudget::of_stable(whole.device()).unwrap().capacity(),
                tensor_operations: crate::TensorOperations::of(whole.device().tensor_operations()),
                allocations: whole.device().allocations(),
            },
        )
        .unwrap();
        let target_state = state.target_state();
        assert_eq!(target_state.block.granules(target_state.granule), 2, "two 62.6 MiB state granules pack into 63 × 2 MiB on CUDA");
        assert_eq!(
            (charge.state_bytes, charge.startup_state_bytes),
            (
                target_state.slab_charge(54 * target_state.granule).unwrap() + target_state.table_bytes().unwrap() + target_state.block.absent,
                target_state.slab_charge(4 * target_state.granule).unwrap() + target_state.table_bytes().unwrap() + target_state.block.absent,
            ),
            "the KL load's state at the harness's limits"
        );
        // The card at the least grant whose stable room is the cold load's.
        let room = |grant| {
            let (topology, status, device) = granted(grant);
            super::MemoryBudget::stable(&topology, &device.info, &status)
                .unwrap()
                .fit_whole(&whole, &charge)
                .unwrap()
                .available
        };
        let (mut short, mut held) = (0u64, most);
        assert!(room(held) >= ROOM, "the card's room at its most grant holds the cold load's");
        while held - short > 1 {
            let mid = short + (held - short) / 2;
            match room(mid) >= ROOM {
                true => held = mid,
                false => short = mid,
            }
        }
        let (_, _, card) = granted(held);
        let (definition, draft) = prepare(&card, 4097, kl);
        let planned = draft.device().clone();
        assert!(
            matches!(draft.placed::<AssessmentMemoryCharge>(&definition, None, &memory_alone(), &super::MemoryBudget::of_stable(&planned).unwrap()).unwrap(), Placed::Short(_)),
            "the KL harness's eight conversations stream the experts"
        );
        let (definition, draft) = prepare(&card, 4096, served);
        let planned = draft.device().clone();
        match draft.placed::<AssessmentMemoryCharge>(&definition, None, &memory_alone(), &super::MemoryBudget::of_stable(&planned).unwrap()).unwrap() {
            Placed::Whole(placed) => {
                assert!(placed.draft.load().expert_bank().is_none_or(|bank| bank.whole()), "the served load holds every expert");
                assert_eq!(placed.draft.policy.limits.chain_capacity.get(), 2, "the served whole load chains enough launches to saturate one 32-row tile per expert (256 experts / 8 selected / 512 rows = 2)");
            }
            Placed::Short(_) => panic!("the served load's one conversation holds the experts whole"),
        }
    }

    /// The bank the draft's assessment holds its experts in where it fits
    /// (`assess_execution_fit` over its floor forms, by memory alone): none
    /// where it holds them whole as their own allocations.
    fn assessed_bank(definition: &ModelDefinition, draft: &ExecutionPlanDraft) -> Option<crate::ExpertBankPlan> {
        let forms = draft
            .floor_forms(definition, None, |draft| {
                crate::assessment::StructuralCharge::of(definition, draft).map(|charge| (charge, ())).map_err(charge_error)
            })
            .unwrap();
        let prepared = crate::assessment::prepare_execution_assessment(definition.clone(), forms).unwrap();
        let FitReading { topology, status, .. } = &draft.device.reading;
        match crate::assessment::assess_execution_fit(definition, &prepared, draft.device.graph_pricing, topology, status).unwrap() {
            crate::assessment::ExecutionAssessment::Fits(fit) => fit.bank,
            crate::assessment::ExecutionAssessment::DoesNotFit(shortfall) => panic!("the assessment finds no plan: {shortfall:?}"),
        }
    }

    /// Qwen3.6 35B-A3B q4's routed shape at 4k on the recorded RTX 3090, on
    /// CUDA and on Vulkan, its graphs as the RTX 3090's are taken (`rtx3090_graphs`), its device
    /// reporting memory between the least grant
    /// at which admission's fit holds a bank of every expert and the least at
    /// which every slot also fits the settle's room beside the bank's
    /// mandatory part (the bank at its floor), both derived here and
    /// asserted of the draft planned at that grant: the load and its
    /// assessment hold the bank whole, as admission fits it.
    #[test]
    fn a_bank_admission_holds_whole_is_held_whole_before_any_price() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        use super::super::AssessmentFitVerdict::Fits;
        let mut definition = routed_fixture_definition(RoutedShape { layers: 40, experts: 256, selected: 8, hidden: 2048, intermediate: 512 });
        definition.decoder.context_limit = 4096;
        let manifest = gemma_moe_fixture_manifest(&definition);
        for backend in [BackendName::Cuda, BackendName::Vulkan] {
            let granted = |grant: Option<u64>| match grant {
                Some(grant) => rtx3090_granted(backend, 64 << 30, rtx3090_graphs(backend), grant),
                None => recorded(seismic::fixtures::recorded::rtx3090(), backend, 64 << 30, rtx3090_graphs(backend)),
            };
            let prepare = |device: &crate::platform::SelectedDevice| {
                ExecutionPlanner::prepare(
                    device,
                    &manifest,
                    &definition,
                    ComponentSelection { head: false, vision: false },
                    ExecutionPath::Native,
                    PlannedMethod::Plain,
                    KvCodec::Dense,
                    LIMITS,
                )
                .unwrap()
            };
            // A bank of every expert at its smallest pass with its charge,
            // its mandatory part's charge, and what its slots hold beyond
            // the floor's.
            let whole_bank = |draft: &ExecutionPlanDraft| {
                let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
                let stable = super::MemoryBudget::of_stable(&draft.device).unwrap();
                let bound = HeldBound::of(None, stable.capacity());
                let BankCeiling { whole, ceiling, .. } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
                let experts = whole.bank().slots;
                assert_eq!(ceiling, experts, "{backend:?}: the bound holds a bank of every expert");
                let reserved = |slots| whole.bank().resident_charge(slots).map_err(PlanError::ResourcePlanning);
                let floor = rising(whole.bank().floor(), experts, &reserved).unwrap()[0];
                let bank = whole.resized(experts, experts, PassLaunches::FLOOR).unwrap();
                let mandatory = whole.resized(floor, experts, PassLaunches::FLOOR).unwrap();
                let charge = held.charge(&definition, &bank, &stable).unwrap();
                let floor_charge = held.charge(&definition, &mandatory, &stable).unwrap();
                // Whole banks elide streamed staging/conveyor/shared-decode-stage
                // buffers and their unpooled block-packing slack that the streamed
                // floor bank charges, so the net growth from streamed floor to whole
                // bank is the exact `weight_demand.device` delta less any streamed-only
                // `device_process.slack` that vanishes at whole.
                let slack_drop = floor_charge
                    .bounds
                    .device_process
                    .slack
                    .saturating_sub(charge.bounds.device_process.slack);
                let net_growth = charge
                    .weight_demand
                    .device
                    .saturating_sub(floor_charge.weight_demand.device)
                    .saturating_sub(slack_drop);
                (bank, charge, floor_charge, net_growth)
            };
            type WholeBank = (ExecutionPlanDraft, AssessmentMemoryCharge, AssessmentMemoryCharge, u64);
            // Whether the card granted `grant` holds the whole bank when
            // grant-dependent block-packing slack is recomputed at `grant`.
            let admits_at = |grant: u64, (bank, charge, _, _): &WholeBank| {
                let (topology, status, device) = granted(Some(grant));
                let budget = super::MemoryBudget::stable(&topology, &device.info, &status).unwrap();
                let priced = charge
                    .clone()
                    .at_bank_slots(bank.load(), backend, &budget)
                    .unwrap();
                matches!(budget.fit(&topology, &device.info, &priced).unwrap().verdict, Fits)
            };
            // The least grant that holds the bank so.
            let least = |holds: &dyn Fn(u64) -> bool| {
                let (mut short, mut held) = (0u64, seismic::fixtures::rtx3090_most_granted(backend));
                assert!(holds(held), "{backend:?}: the card holds the bank at the most it grants");
                while held - short > 1 {
                    let mid = short + (held - short) / 2;
                    match holds(mid) {
                        true => held = mid,
                        false => short = mid,
                    }
                }
                held
            };
            let base_bank = whole_bank(&prepare(&granted(None).2));
            let mut boundary = least(&|grant| admits_at(grant, &base_bank));
            // Converge to the exact fixed-point boundary where `prepare(boundary)`'s
            // own grant-dependent state slab rounding and block-packing slack match
            // `boundary` to the single byte.
            for _ in 0..4 {
                let draft_at = prepare(&granted(Some(boundary)).2);
                let bank_at = whole_bank(&draft_at);
                let next = least(&|grant| admits_at(grant, &bank_at));
                if next == boundary {
                    break;
                }
                boundary = next;
            }
            let draft_ok = prepare(&granted(Some(boundary)).2);
            let bank_ok = whole_bank(&draft_ok);
            assert!(admits_at(boundary, &bank_ok), "{backend:?}: admission holds the bank at boundary {boundary}");
            assert!(!admits_at(boundary - 1, &bank_ok), "{backend:?}: admission refuses the bank at boundary - 1 ({})", boundary - 1);

            let whole = |planned: &ExecutionPlanDraft| planned.load().expert_bank().map(|bank| (bank.slots, bank.ceiling, bank.host_slots));
            // At the exact independently priced whole boundary: both unpriced
            // `with_bank` and `assessed_bank` hold the bank whole (256/256).
            let planned_ok = draft_ok
                .clone()
                .with_bank::<AssessmentMemoryCharge>(&definition, None, &pending())
                .unwrap_or_else(|error| panic!("{backend:?}: whole boundary {boundary} must hold: {error:?}"));
            assert_eq!(whole(planned_ok.draft()), Some((256, 256, 0)), "{backend:?}: with_bank holds whole at exact boundary {boundary}");
            let assessed_ok = assessed_bank(&definition, &draft_ok).map(|bank| (bank.slots, bank.ceiling, bank.host_slots));
            assert_eq!(assessed_ok, Some((256, 256, 0)), "{backend:?}: assessed_bank holds whole at exact boundary {boundary}");

            // One byte under the whole boundary: neither `with_bank` nor
            // `assessed_bank` may hold the bank whole at unstepped
            // `LIMITS.max_prefill_rows`. When inelastic `WholeForm::Resident`
            // is rejected by `for_streamable_resident()`, BOTH `with_bank` and
            // `assessed_bank` share the `WholeStreamable` relaxation ladder and
            // may legitimately step `max_prefill_rows` down (512 -> 256) to
            // fit elastic `WholeForm::Bank`.
            let under = boundary - 1;
            let draft_under = prepare(&granted(Some(under)).2);
            let mut stepped_whole_via_prefill = false;
            if let Ok(planned_under) = draft_under
                .clone()
                .with_bank::<AssessmentMemoryCharge>(&definition, None, &pending())
            {
                let planned_whole = whole(planned_under.draft());
                let planned_prefill = planned_under.draft().policy().limits().max_prefill_rows;
                assert_ne!(
                    (planned_whole, planned_prefill),
                    (Some((256, 256, 0)), LIMITS.max_prefill_rows),
                    "{backend:?}: with_bank must not hold whole at unstepped max_prefill_rows one byte under boundary ({under})"
                );
                stepped_whole_via_prefill =
                    planned_whole == Some((256, 256, 0)) && planned_prefill < LIMITS.max_prefill_rows;
            }
            let assessed_under = assessed_bank(&definition, &draft_under).map(|bank| (bank.slots, bank.ceiling, bank.host_slots));
            if stepped_whole_via_prefill {
                assert_eq!(
                    assessed_under,
                    Some((256, 256, 0)),
                    "{backend:?}: assessed_bank must match with_bank when WholeStreamable prefill step-down holds whole ({under})"
                );
            } else {
                assert_ne!(
                    assessed_under,
                    Some((256, 256, 0)),
                    "{backend:?}: assessed_bank must not hold whole one byte under boundary ({under})"
                );
            }
        }
    }

    /// Gemma 26B q4 on the recorded RTX 3090 with 64 GB of host RAM free,
    /// capped at its weights less half its experts, and the cap.
    fn capped_gemma() -> (ExecutionPlanDraft, u64) {
        use crate::planning::fixtures::{LIMITS, gemma_moe_fixture_definition, gemma_moe_fixture_manifest};
        let (_, _, device) = rtx3090(64 << 30);
        let definition = gemma_moe_fixture_definition();
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let (weights, half) = half_the_experts(&draft, &definition);
        let cap = weights - half;
        (draft.with_bank::<AssessmentMemoryCharge>(&definition, Some(WeightBound::Cap(cap)), &synthetic()).unwrap().into_draft(), cap)
    }

    /// The weights of `draft` with its bank of every expert, and half its
    /// experts' slots' bytes: the bank's own figures, however a whole plan
    /// holds the experts (a whole bank, or allocations of their own, which
    /// bank none).
    fn half_the_experts(draft: &ExecutionPlanDraft, definition: &ModelDefinition) -> (u64, u64) {
        let bound = HeldBound::of(None, super::MemoryBudget::of_stable(draft.device()).unwrap().capacity());
        let BankCeiling { whole, .. } = draft.bank_ceiling(definition, bound, None).unwrap().expect("a routed load banks its experts");
        let bank = whole.bank();
        (whole.load().weight_bytes().unwrap(), bank.slot_bytes().unwrap() * (bank.widest().get() / 2))
    }

    /// A weight cap bounds every weight byte the load holds, its host tier's
    /// among them: Gemma 26B q4 capped at its weights less half its experts
    /// ([`capped_gemma`]) holds within the cap, its host tier ended by what
    /// the cap leaves beside the bank, not by the host's room.
    #[test]
    fn a_weight_cap_bounds_the_host_tier_beside_the_bank() {
        let (capped, cap) = capped_gemma();
        let held = capped.load().expert_bank().unwrap();
        assert!(!held.whole() && held.host_ceiling().is_some(), "half the experts stream through a host tier");
        let bytes = capped.load().weight_bytes().unwrap();
        assert!(bytes <= cap, "{bytes} weight bytes held under a cap of {cap}");
        // The cap, not the host's room, ends the tier.
        let ceiling = held.host_ceiling().unwrap();
        assert!(ceiling < held.widest().get() && held.host_slots <= ceiling, "{} host slots under a ceiling of {ceiling}", held.host_slots);
    }

    /// A host tier's first slots cost nothing beyond its floor (it is charged
    /// at least its landing reserve): the load still claims their backing,
    /// of no bytes, which the bank opens holding as its host slots require,
    /// even from weights that claim nothing in host RAM.
    #[test]
    fn a_host_tier_of_free_slots_claims_its_backing() {
        use crate::memory::ledger::{CommittedKind, DeviceLedgers, Ledgers, LoadShape};
        let mut load = capped_gemma().0.load().clone();
        load.bank.as_mut().expect("a routed load banks its experts").host_slots = 1;
        assert_eq!(load.host_tier_bytes().unwrap(), 0, "the tier's first slot costs nothing beyond its floor");
        let scope = Ledgers::new();
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("the CPU backend opens");
        let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, std::sync::Arc::new(LoadShape { stores: Vec::new() }))
            .read_scripted(crate::memory::supply::Reading::device(64 << 30, 64 << 30, crate::domain::fixtures::NO_LAG));
        let mut weights = ledgers.changes().change(|keeping| ledgers.claim(&keeping.claims(), &device, CommittedKind::Load, crate::memory::ClaimDemand::default())).expect("nothing to claim");
        // The claim `BankCache::opened` requires of a bank with host slots.
        let backing = ledgers.host_backing(&mut weights, &load).unwrap();
        assert_eq!(backing.as_ref().map(crate::memory::ledger::Claim::bytes), Some(0), "a tier of host slots is claimed at no bytes");
    }

    /// A device room bounds only what the device holds: Gemma 26B q4 on the
    /// recorded RTX 3090, its device room its weights less half its experts,
    /// holds all half of its experts in device VRAM (without charging host-RAM
    /// staging tables against device room, unlike a total weight cap of the
    /// same bytes), while its host tier is left to host RAM: uncapped, it
    /// holds every expert the bank does not with 64 GB free, more than the
    /// cap's tier, none of it within the room.
    #[test]
    fn a_device_room_leaves_the_host_tier_to_host_memory() {
        use crate::planning::fixtures::{LIMITS, gemma_moe_fixture_definition, gemma_moe_fixture_manifest};
        let definition = gemma_moe_fixture_definition();
        let manifest = gemma_moe_fixture_manifest(&definition);
        let (_, _, device) = rtx3090(64 << 30);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let plan = |bound| draft.clone().with_bank::<AssessmentMemoryCharge>(&definition, Some(bound), &synthetic()).unwrap().into_draft();
        let (weights, half) = half_the_experts(&draft, &definition);
        let room = weights - half;
        let capped = plan(WeightBound::Cap(room));
        let roomy = plan(WeightBound::Room(room));
        let (capped, held) = (capped.load().expert_bank().unwrap(), roomy.load().expert_bank().unwrap());
        let widest = held.widest().get();
        assert_eq!((held.slots, held.ceiling), (widest / 2, widest / 2), "device room of weights minus half holds exactly half the experts in VRAM");
        assert!(held.slots >= capped.slots && held.ceiling >= capped.ceiling, "device room ({}, {}) is not charged host-RAM staging unlike total cap ({}, {})", held.slots, held.ceiling, capped.slots, capped.ceiling);
        let device_bytes = roomy.load().device_weight_bytes(true).unwrap();
        assert!(device_bytes <= room, "{device_bytes} device weight bytes must fit within device room {room}");
        assert_eq!(held.host_cap, None, "no device room caps a host tier");
        assert_eq!(held.host_ceiling(), Some(widest), "the tier may hold every expert");
        assert!(held.host_slots + held.slots >= widest, "64 GB of host RAM holds every expert the bank does not ({} host slots)", held.host_slots);
        assert!(capped.host_slots < held.host_slots, "the cap's tier ({}) is ended by the cap", capped.host_slots);
        let bytes = roomy.load().weight_bytes().unwrap();
        assert!(bytes > room, "{bytes} weight bytes held beside a device room of {room}: the tier lies outside it");
    }

    /// A streamed bank holds its arena's merged pass: Gemma 26B q4 on the
    /// recorded M4 Pro, uncapped (its structure's ceiling every expert) but
    /// with room beside its mandatory part for half its experts, streams
    /// the rest beside passes that merge launches. It commits only the forms
    /// it starts in: no decode block's resident form, since it starts
    /// banked.
    #[test]
    fn a_streamed_bank_holds_its_merged_pass() {
        use crate::planning::fixtures::{LIMITS, gemma_moe_fixture_definition, gemma_moe_fixture_manifest};
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = gemma_moe_fixture_definition();
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let (_, half) = half_the_experts(&draft, &definition);
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let BankCeiling { whole, ceiling, .. } = draft.bank_ceiling(&definition, HeldBound::of(None, capacity), None).unwrap().unwrap();
        let mandatory_bytes = whole
            .resized(whole.bank().floor(), ceiling, PassLaunches::FLOOR)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let budget = super::MemoryBudget::fixed(mandatory_bytes + half, None);
        let (planned, ()) = draft
            .with_held_experts(&definition, HeldBound::of(None, capacity), &synthetic(), &budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap_or_else(|no| panic!("Gemma 26B q4 streams beside half its experts: {no:?}"));
        let held = planned.draft().load().expert_bank().unwrap();
        assert!(held.slots < held.widest().get(), "{} of {} slots", held.slots, held.widest());
        assert!(held.pass > PassLaunches::FLOOR, "{:?} beside {} streamed slots", held.pass, held.widest().get() - held.slots);
        assert_eq!(planned.charge().held_pass, held.pass, "settled pass must match held_pass");
        let load = planned.draft().load();
        assert!(!held.resident, "a bank starting at {} of {} slots is not planned resident", held.slots, held.widest());
        assert!(held.may_hold_homes(), "a bank whose ceiling reaches max_slots may hold homes when grown whole");
        let resident = load
            .target
            .iter()
            .filter(|weight| crate::operators::routed::streamed::resident_form(load, weight.role.scope))
            .count();
        assert!(resident > 0, "a bank with may_hold_homes() seals resident-form graphs for runtime RunStage::Resident");
    }

    /// When a bank fits all experts whole (`slots == ceiling`), the planner
    /// bounds merged passes to the tile-saturation count (`whole_pass_cap`,
    /// 3 launches for 384 experts / top-8 / 512 rows) instead of tying upward
    /// to the full 128-place context chain and allocating tens of gigabytes of
    /// unused workspace arena.
    #[test]
    fn a_whole_bank_keeps_floor_pass_instead_of_allocating_full_chain_arena() {
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let (definition, draft) = far_larger(device);
        let bound = HeldBound::of(None, 512_000_000_000);
        let BankCeiling { whole, ceiling, places, .. } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        let expected_cap = draft.whole_pass_cap(&definition).unwrap();
        assert_eq!(expected_cap.get(), 3, "384 experts * 32 tile rows / (8 selected * 512 launch rows) = 3 launches");
        assert!(expected_cap < places, "setup: tile-saturation cap ({expected_cap:?}) must be far below full chain ({places:?})");
        let floor_bytes = whole
            .resized(ceiling, ceiling, PassLaunches::FLOOR)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let budget = super::MemoryBudget::fixed(floor_bytes + 128_000_000_000, None);
        let (planned, ()) = draft
            .with_held_experts(
                &definition,
                bound,
                &synthetic(),
                &budget,
                |_, _| Ok::<_, PlanError>(Ok(())),
            )
            .unwrap()
            .unwrap_or_else(|no| panic!("a whole bank fits with 128 GB headroom: {no:?}"));
        let held = planned.draft().load().expert_bank().unwrap();
        assert_eq!(held.slots, held.widest().get(), "all experts fit whole");
        assert_eq!(
            held.pass,
            expected_cap,
            "whole bank must cap merged passes at tile saturation ({expected_cap:?}), not full chain ({places:?})"
        );
    }

    /// A `WholeForm::Resident` large MoE load applies the exact same
    /// tile-saturation `whole_places` cap as `WholeForm::Bank`, refusing to
    /// scale its merged-pass workspace arena linearly with context length even
    /// when ample free RAM is available (#294, #238).
    #[test]
    fn a_large_whole_resident_moe_caps_merged_pass_arena() {
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Cpu, 0, seismic::GraphCost::None);
        let (definition, draft) = far_larger(device);
        let prompt_places = draft.prompt_places(&definition);
        let expected_places = draft.whole_places(&definition).unwrap();
        assert_eq!(expected_places, 3, "384 experts * 32 tile rows / (8 selected * 512 launch rows) = 3 launches");
        assert!(expected_places < prompt_places, "setup: whole_places ({expected_places}) must be far below prompt_places ({prompt_places})");
        let floor_bytes = draft
            .held_whole_at(&definition, 1)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let budget = super::MemoryBudget::fixed(floor_bytes + 128_000_000_000, None);
        let (planned, ()) = draft
            .with_held_experts(
                &definition,
                HeldBound::of(None, 512_000_000_000),
                &synthetic(),
                &budget,
                |_, _| Ok::<_, PlanError>(Ok(())),
            )
            .unwrap()
            .unwrap_or_else(|no| panic!("whole resident fits with 128 GB headroom: {no:?}"));
        assert!(planned.draft().load().expert_bank().is_none(), "CPU load is WholeForm::Resident");
        assert_eq!(
            planned.draft().policy().limits().chain_capacity.get() as u64,
            expected_places,
            "whole resident must cap chain_capacity at tile saturation ({expected_places}), not full prompt_places ({prompt_places})"
        );
    }

    /// A DeepSeek V4.1-sized routed model (40 layers of 384 experts
    /// choosing 8, 18.6 MB an expert, 285 GB of them) at a 64k context (a
    /// whole-context group of 128 places), prepared on `device`.
    fn far_larger(device: crate::platform::SelectedDevice) -> (ModelDefinition, ExecutionPlanDraft) {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let mut definition =
            routed_fixture_definition(RoutedShape { layers: 40, experts: 384, selected: 8, hidden: 4096, intermediate: 2688 });
        definition.decoder.context_limit = 65_536;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        (definition, draft)
    }

    /// [`far_larger`]'s bank on the recorded M4 Pro as a plan of it under
    /// `bound` holds it, with room beside its mandatory part for 16 GB (below
    /// M4 Pro's ~18 GB post-reserve capacity beside mandatory).
    fn far_larger_bank(bound: impl FnOnce(u64) -> HeldBound) -> super::super::ExpertBankPlan {
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let (definition, draft) = far_larger(device);
        let bound = bound(super::MemoryBudget::of_stable(draft.device()).unwrap().capacity());
        let BankCeiling { whole, ceiling, .. } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        let mandatory_bytes = whole
            .resized(whole.bank().floor(), ceiling, PassLaunches::FLOOR)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let budget = super::MemoryBudget::fixed(mandatory_bytes + FAR_ROOM, None);
        let (planned, ()) = draft
            .with_held_experts(
                &definition,
                bound,
                &synthetic(),
                &budget,
                |_, _| Ok::<_, PlanError>(Ok(())),
            )
            .unwrap()
            .unwrap_or_else(|no| panic!("a V4.1-sized model streams under {bound:?}: {no:?}"));
        planned.draft().load().expert_bank().unwrap().clone()
    }

    const FAR_ROOM: u64 = 16_000_000_000;

    /// On a machine whose prices are not measured, a load's plan of a bank
    /// waits for them.
    #[test]
    fn an_unmeasured_load_plan_waits_for_its_bank_prices() {
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let (definition, draft) = far_larger(device);
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let budget = super::MemoryBudget::fixed(FAR_ROOM, None);
        let waits = draft
            .with_held_experts(
                &definition,
                HeldBound::of(None, capacity),
                &pending(),
                &budget,
                |_, _| Ok::<_, PlanError>(Ok(())),
            )
            .err();
        assert!(matches!(waits, Some(PlanError::Pending(_))), "{waits:?}");
    }

    /// Capped at 29 GB, below a tenth of its experts' weights beside the
    /// rest, a model far larger than its machine streams a bank between
    /// what a step needs and that tenth: nothing a step can run on is
    /// refused. Its pass merges launches beside the bank: a pass of two
    /// holds the class of two places, not of the 128 the chain may hold.
    #[test]
    fn a_capped_load_far_larger_than_its_machine_streams_and_merges_its_passes() {
        let capped = far_larger_bank(|capacity| HeldBound::of(Some(WeightBound::Cap(29_000_000_000)), capacity));
        let tenth = capped.widest().get().div_ceil(10);
        let found = format!("{} slots (floor {}, a tenth {tenth}), ceiling {}, {:?} of {} places", capped.slots, capped.floor(), capped.ceiling, capped.pass, capped.places);
        assert!(capped.ceiling < tenth && capped.places == 128, "{found}");
        assert!(capped.pass > PassLaunches::FLOOR, "{found}");
    }

    /// A streamed bank settles its path records at its slots, carries them
    /// priced on the stored line, and its load logs them.
    #[test]
    fn a_streamed_bank_logs_the_path_records_it_settles_at() {
        let mut capped = None;
        let messages = logged(|| capped = Some(far_larger_bank(|capacity| HeldBound::of(Some(WeightBound::Cap(29_000_000_000)), capacity))));
        let capped = capped.expect("the load planned");
        let crate::planning::BankPaths::Priced { records, .. } = capped.paths else {
            panic!("a streamed bank's path is priced: {:?}", capped.paths);
        };
        let settled = messages.iter().filter(|message| message.contains("the bank's path records are settled")).collect::<Vec<_>>();
        let fields = format!("slots={} ahead={} reserve={}", capped.slots, records.ahead, records.reserve);
        assert!(settled.iter().any(|message| message.contains(&fields)), "{fields} in {messages:?}");
        assert!(records.ahead > 0 && records.reserve >= records.ahead, "{records:?}");
    }

    /// Every event `run` logs on this thread: its message and fields, as
    /// `message key=value ...`.
    fn logged(run: impl FnOnce()) -> Vec<String> {
        use std::sync::{Arc, Mutex};
        struct Fields(String);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                match field.name() {
                    "message" => self.0.insert_str(0, &format!("{value:?}")),
                    name => self.0.push_str(&format!(" {name}={value:?}")),
                }
            }
        }
        struct Events(Arc<Mutex<Vec<String>>>);
        impl tracing::Subscriber for Events {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                let mut fields = Fields(String::new());
                event.record(&mut fields);
                self.0.lock().unwrap().push(fields.0);
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }
        let events = Arc::new(Mutex::new(Vec::new()));
        crate::test_support::with_test_tracing_subscriber(Events(events.clone()), run);
        let logged = events.lock().unwrap().clone();
        logged
    }

    /// Item 5: uncapped, with room beside its mandatory part for 20 GB at
    /// the load, a model far larger than its machine loads a bank within
    /// that room, but its ceiling is structural (the most slots the device
    /// holds), never the room: memory that frees after the load lets its
    /// target grow past the load-time room. It merges its passes beside it.
    #[test]
    fn an_uncapped_load_far_larger_than_its_machine_grows_past_its_load_room() {
        let uncapped = far_larger_bank(|capacity| HeldBound::of(None, capacity));
        let charge = |slots| uncapped.resident_charge(slots).unwrap();
        let (loaded, reach) = (charge(uncapped.slots) - charge(uncapped.floor()), charge(uncapped.ceiling) - charge(uncapped.floor()));
        let found = format!(
            "{} of {} slots ({loaded} bytes past the floor), ceiling {} ({reach} bytes) beside the load room's {FAR_ROOM}, {:?} of {} places",
            uncapped.slots,
            uncapped.widest(),
            uncapped.ceiling,
            uncapped.pass,
            uncapped.places,
        );
        assert!(loaded <= FAR_ROOM && reach > FAR_ROOM, "{found}");
        assert!(uncapped.pass > PassLaunches::FLOOR, "{found}");
    }

    /// A host tier's link line is host storage's routes of the executor's
    /// costs, a standing request of the job: a bank on the recorded RTX
    /// 3090 whose costs have not read them yet plans pending, waiting for
    /// the job as the load does, and prices once they are read.
    #[test]
    fn a_bank_plans_pending_until_its_costs_read_host_storage() {
        use crate::assessment::executor_costs::{Placement, RouteCosts};
        use crate::assessment::synthetic::{costs, kind, plan_prices_on};
        let (_, _, device) = rtx3090(64 << 30);
        let (definition, draft) = far_larger(device);
        let along_host = |activation| {
            let mut costs = costs();
            costs.placements.host = Placement::along(kind(1));
            costs.routes.push(RouteCosts { route: kind(1), activation, formats: Vec::new() });
            Priced::Measured(plan_prices_on(costs))
        };
        let unread = draft.clone().with_bank::<AssessmentMemoryCharge>(&definition, None, &along_host(None)).err();
        assert!(matches!(unread, Some(PlanError::Pending(_))), "{unread:?}");
        let read = draft.with_bank::<AssessmentMemoryCharge>(&definition, None, &along_host(Some(costs().first.activation)));
        let loaded = read.unwrap_or_else(|error| panic!("a bank prices once its costs read host storage: {error}")).into_draft();
        assert!(loaded.load().expert_bank().is_some());
    }

    /// Planned as a load is, uncapped on the machine's own room (the
    /// recorded RTX 3090, 24 GB, with 64 GB of host RAM free, too little
    /// for a tenth of its experts beside the rest), a model far larger than
    /// its machine streams a bank of the slots the device holds, merging its
    /// passes, never imported whole.
    #[test]
    fn an_uncapped_load_far_larger_than_its_machine_streams_never_whole() {
        let (_, _, device) = rtx3090(64 << 30);
        let (definition, draft) = far_larger(device);
        let loaded = draft
            .with_bank::<AssessmentMemoryCharge>(&definition, None, &synthetic())
            .unwrap_or_else(|error| panic!("a V4.1-sized model plans uncapped on an RTX 3090: {error}"))
            .into_draft();
        let streamed = loaded.load().expert_bank().expect("an uncapped load larger than its machine streams its experts");
        assert!(streamed.slots < streamed.widest().get(), "{} of {} slots", streamed.slots, streamed.widest());
        assert!(streamed.pass > PassLaunches::FLOOR, "{:?} of {} places", streamed.pass, streamed.places);
    }

    /// A plan holding its experts whole, each in its own allocation, that
    /// the memory free at its import cannot hold, streams them instead
    /// ([`ExecutionPlanDraft::streaming`]): the import's admission refuses the
    /// whole plan and fits the streamed plan's bank, from its floor, into
    /// the same room. A small routed model planned on the recorded M4 Pro,
    /// its imports admitted by the test host's ledgers, which another
    /// program presses to midway between the streamed floor's import and
    /// the whole plan's.
    #[test]
    fn a_whole_plan_the_import_cannot_hold_streams_its_bank_fitted_by_the_admission() {
        use crate::memory::ClaimDemand;
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let mut definition =
            routed_fixture_definition(RoutedShape { layers: 8, experts: 64, selected: 4, hidden: 1024, intermediate: 512 });
        definition.decoder.context_limit = 4096;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let whole = draft.held_whole(&definition).unwrap();
        assert!(whole.load().expert_bank().is_none(), "the whole plan holds each expert in its own allocation");
        let device = draft.device().clone();
        let budget = super::MemoryBudget::of_stable(&device).unwrap();
        let streamed = draft
            .streaming::<AssessmentMemoryCharge>(&definition, None, &budget)
            .unwrap()
            .streamed(&definition, &synthetic(), &budget)
            .unwrap()
            .into_draft();
        let bank = streamed.load().expert_bank().expect("the streamed plan banks its experts").clone();
        // Each import's storage, admitted as device bytes.
        let import = |load: &ModelLoadPlan| ClaimDemand { device: load.target_weight_demand().unwrap().bytes(), ..ClaimDemand::default() };
        let at = |slots: u64| Ok::<_, std::convert::Infallible>(import(&streamed.load().clone().with_load_slots(slots, bank.host_slots).unwrap()));
        let (whole_bytes, floor_bytes) = (import(whole.load()).device, at(bank.floor()).unwrap().device);
        assert!(floor_bytes < whole_bytes, "the streamed floor imports {floor_bytes} bytes, the whole plan {whole_bytes}");
        // Another program holds all but midway between the two imports.
        let target = floor_bytes + (whole_bytes - floor_bytes) / 2;
        let shape = std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() });
        // The ledgers of the test host's CPU device, whose stores read as pressed.
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let host = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let (ledgers, reading) = crate::memory::ledger::DeviceLedgers::open_in(&crate::memory::ledger::Ledgers::new(), &host, shape)
            .read_scripted(crate::memory::supply::Reading::device(2 * whole_bytes, target, crate::domain::fixtures::NO_LAG));
        // The whole plan is refused for room ...
        let load = crate::memory::ledger::CommittedKind::Load;
        assert!(ledgers.changes().change(|keeping| ledgers.admit_most(&keeping.claims(), &reading, &host, load, 0, 0, |_| Ok::<_, std::convert::Infallible>(import(whole.load())))).unwrap().is_err());
        // ... and the streamed plan's bank is fitted into it: the most slots
        // that fit, and no more.
        let (slots, _held) = ledgers.changes().change(|keeping| ledgers.admit_most(&keeping.claims(), &reading, &host, load, bank.floor(), bank.slots, &at)).unwrap().unwrap();
        assert!(at(slots).unwrap().device <= target, "{slots} slots of {} fit the {target} bytes left", bank.slots);
        assert!(slots == bank.slots || at(slots + 1).unwrap().device > target, "{slots} slots are the most that fit");
    }

    /// When a device budget is below `W == widest`'s floor but above `W_min == round_records`'s
    /// floor, `with_held_experts` picks the largest `W ∈ [round_records, widest]` whose plan fits.
    #[test]
    fn tight_budget_shrinks_scratch_window_to_largest_fitting_w() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let mut definition =
            routed_fixture_definition(RoutedShape { layers: 4, experts: 128, selected: 2, hidden: 512, intermediate: 512 });
        definition.decoder.context_limit = 2048;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let budget = super::MemoryBudget::of_selected_stable(&device).unwrap();
        let prices = synthetic();
        // Exclude the unbanked resident plan and whole bank (`may_hold_homes == false`)
        // using the same partial-bank bound for both floor references and `with_held_experts`.
        let weight_cap = draft.load().weight_bytes().unwrap().saturating_sub(1);
        let ceiling_bound = HeldBound::of(Some(WeightBound::Cap(weight_cap)), budget.capacity());
        let ceiling = draft
            .bank_ceiling(&definition, ceiling_bound, Some(&prices))
            .unwrap()
            .unwrap();
        let widest = ceiling.whole.bank().widest().get();
        let round = ceiling.whole.bank().round_records();
        assert_eq!(ceiling.whole.bank().window_slots(), widest);

        // Compute the partial-bank floor allocation bytes at W = widest (at its
        // initial ceiling paths) and at W = round_records (at its floor's settled
        // paths so path settlement at low slots stays strictly under `cap`).
        let full_floor_draft = ceiling
            .whole
            .resized(ceiling.whole.bank().floor(), ceiling.ceiling, PassLaunches::FLOOR)
            .unwrap();
        let full_floor_alloc = full_floor_draft.allocation_bytes(&definition).unwrap();

        let min_ceiling = draft
            .with_window(&ceiling.whole, &definition, ceiling_bound, round, CeilingPaths::Fixed)
            .unwrap()
            .unwrap();
        let bank_prices = match &prices {
            Priced::Measured(p) => match p.of_bank(&min_ceiling.whole, &definition).unwrap() {
                Priced::Measured(bp) => bp,
                _ => unreachable!("synthetic prices are measured"),
            },
            _ => unreachable!("synthetic prices are measured"),
        };
        let min_floor_paths = bank_paths(&bank_prices, min_ceiling.whole.bank(), min_ceiling.whole.bank().floor()).unwrap();
        let min_settled_ceiling = draft
            .rebuilt_from(&min_ceiling.whole, &definition, ceiling_bound, CeilingPaths::Fixed, |load| {
                load.with_bank_paths(min_floor_paths)
            })
            .unwrap()
            .unwrap();
        let min_floor_draft = min_settled_ceiling
            .whole
            .resized(min_settled_ceiling.whole.bank().floor(), min_settled_ceiling.ceiling, PassLaunches::FLOOR)
            .unwrap();
        let min_floor_alloc = min_floor_draft.allocation_bytes(&definition).unwrap();
        assert!(
            min_floor_alloc < full_floor_alloc,
            "smaller W reduces floor allocation: {min_floor_alloc} < {full_floor_alloc}"
        );

        // Place a device memory budget halfway between W_min's floor and W_widest's floor,
        // with the same partial-bank weight cap so the bank must settle by shrinking W.
        let cap = min_floor_alloc + (full_floor_alloc - min_floor_alloc) / 2;
        let tight_budget = super::MemoryBudget::fixed(cap, None);
        let bound = HeldBound::of(Some(WeightBound::Cap(weight_cap)), tight_budget.capacity());
        let (settled, _) = draft
            .with_held_experts(&definition, bound, &prices, &tight_budget, |_, charge| {
                let bytes = charge
                    .store_demands(draft.device().topology(), draft.device().executor())
                    .unwrap()
                    .allocation_bytes();
                Ok::<_, PlanError>(if bytes <= cap { Ok(()) } else { Err(NonZeroU64::new(bytes - cap).unwrap()) })
            })
            .unwrap()
            .unwrap();
        let chosen_bank = settled.draft().load().expert_bank().unwrap();
        assert!(
            chosen_bank.window_slots() >= round && chosen_bank.window_slots() < widest,
            "expected W in [{round}, {widest}), got {}",
            chosen_bank.window_slots()
        );
    }

    #[test]
    fn command_buffer_capacity_scales_with_streamed_layers_and_flight_depth() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        use crate::programs::native_target::SubmissionChunks;

        assert_eq!(SubmissionChunks::count(0), 0);
        assert_eq!(SubmissionChunks::count(1), 1);
        assert_eq!(SubmissionChunks::count(4), 1);
        assert_eq!(SubmissionChunks::count(5), 2);
        assert_eq!(SubmissionChunks::count(12), 2);
        assert_eq!(SubmissionChunks::count(13), 3);
        assert_eq!(SubmissionChunks::count(28), 3);
        assert_eq!(SubmissionChunks::count(29), 4);
        assert_eq!(SubmissionChunks::count(50), 4);
        assert_eq!(SubmissionChunks::count(60), 4);
        assert_eq!(SubmissionChunks::count(61), 5);
        assert_eq!(SubmissionChunks::count(92), 5);
        assert_eq!(SubmissionChunks::count(93), 6);
        assert_eq!(SubmissionChunks::count_prefill(0), 0);
        assert_eq!(SubmissionChunks::count_prefill(4), 1);
        assert_eq!(SubmissionChunks::count_prefill(5), 2);
        assert_eq!(SubmissionChunks::count_prefill(8), 2);
        assert_eq!(SubmissionChunks::count_prefill(9), 3);

        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let budget = super::MemoryBudget::of_selected_stable(&device).unwrap();

        let streamed_draft = |layers: u64, lookahead: bool| {
            let mut definition = routed_fixture_definition(RoutedShape {
                layers,
                experts: 16,
                selected: 2,
                hidden: 256,
                intermediate: 256,
            });
            definition.decoder.context_limit = 512;
            let manifest = gemma_moe_fixture_manifest(&definition);
            let limits = ResourceLimits { lookahead, ..LIMITS };
            let resident = ExecutionPlanner::prepare(
                &device,
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
            )
            .unwrap();
            let streamed = resident
                .clone()
                .streaming::<AssessmentMemoryCharge>(&definition, None, &budget)
                .unwrap()
                .streamed(&definition, &synthetic(), &budget)
                .unwrap()
                .into_draft();
            (resident, streamed)
        };

        let (resident_4, streamed_4_serial) = streamed_draft(4, false);
        let (_, streamed_4_pipelined) = streamed_draft(4, true);
        let (_, streamed_48_pipelined) = streamed_draft(48, true);
        let (_, streamed_160_pipelined) = streamed_draft(160, true);

        let cap = |draft: &ExecutionPlanDraft| {
            command_buffer_capacity(draft.programs(), draft.load(), draft.policy().limits())
        };

        let cap_resident_4 = cap(&resident_4);
        let cap_4_serial = cap(&streamed_4_serial);
        let cap_4_pipelined = cap(&streamed_4_pipelined);
        let cap_48_pipelined = cap(&streamed_48_pipelined);
        let cap_160_pipelined = cap(&streamed_160_pipelined);

        // Streamed loads require strictly more command buffers than resident
        // loads of the same depth.
        assert!(cap_4_serial > cap_resident_4, "{cap_4_serial} > {cap_resident_4}");
        // Deeper pipelining (`lookahead: true`, 2 groups vs 1) strictly grows
        // the derived bound.
        assert!(cap_4_pipelined > cap_4_serial, "{cap_4_pipelined} > {cap_4_serial}");
        // More streamed layers strictly grow the derived bound, including past
        // 128 layers with no hardcoded ceiling.
        assert!(cap_48_pipelined > cap_4_pipelined, "{cap_48_pipelined} > {cap_4_pipelined}");
        assert!(cap_160_pipelined > cap_48_pipelined, "{cap_160_pipelined} > {cap_48_pipelined}");

        // Never under-provisions a streamed load: covers at least
        // (submission_chunks(layers + 2) + 2 cuts/layer) * groups + service CB.
        for (draft, layers) in [
            (&streamed_4_serial, 4usize),
            (&streamed_4_pipelined, 4usize),
            (&streamed_48_pipelined, 48usize),
            (&streamed_160_pipelined, 160usize),
        ] {
            let groups = draft.policy().limits().flights().groups();
            let decode_minimum = (SubmissionChunks::count(layers + 2) + layers * 2) * groups + 1;
            let derived = cap(draft);
            assert!(
                derived >= decode_minimum,
                "layers={layers}, groups={groups}: derived {derived} < decode minimum {decode_minimum}"
            );
        }

        // Multi-place Metal chains (`!tier_copy_dma`) run fills per place on
        // the compute queue: `command_buffer_capacity` must scale
        // `streamed_chain_cuts` by `places` so `newCommandQueueWithMaxCommandBufferCount:`
        // never deadlocks mid-prefill behind an unopened host gate.
        let multi_place_draft = |context_limit: u64, chain_places: usize| {
            let mut definition = routed_fixture_definition(RoutedShape {
                layers: 16,
                experts: 16,
                selected: 2,
                hidden: 256,
                intermediate: 256,
            });
            definition.decoder.context_limit = context_limit;
            let manifest = gemma_moe_fixture_manifest(&definition);
            let limits = ResourceLimits {
                chain_capacity: std::num::NonZeroUsize::new(chain_places).unwrap(),
                ..LIMITS
            };
            ExecutionPlanner::prepare(
                &device,
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
            )
            .unwrap()
            .streaming::<AssessmentMemoryCharge>(&definition, None, &budget)
            .unwrap()
            .streamed(&definition, &synthetic(), &budget)
            .unwrap()
            .into_draft()
        };
        let streamed_p1 = multi_place_draft(512, 1);
        let streamed_p4 = multi_place_draft(2048, 4);
        let bank_p1 = streamed_p1.load().expert_bank().expect("streamed bank (1 place)");
        let bank_p4 = streamed_p4.load().expert_bank().expect("streamed bank (multi-place)");
        assert!(!bank_p4.tier_copy_dma(), "Metal fixture must not use tier_copy_dma");
        let places_1 = usize::try_from(bank_p1.places).unwrap();
        let places_4 = usize::try_from(bank_p4.places).unwrap();
        assert_eq!(places_1, 1, "expected 1-place bank plan at context_limit=512");
        assert!(places_4 > 1, "expected multi-place bank plan at context_limit=2048, got places={places_4}");
        let per_window = 1
            + usize::try_from(bank_p4.window_rounds()).unwrap() * 2
            + 1
            + usize::from(bank_p4.host_slots > 0);
        let per_layer = usize::try_from(bank_p4.windows()).unwrap() * per_window + 1;
        let expected_chain_cuts = bank_p4.layers().len() * places_4 * per_layer;
        let cap_p1 = cap(&streamed_p1);
        let cap_p4 = cap(&streamed_p4);
        assert!(
            cap_p4 >= expected_chain_cuts,
            "multi-place capacity {cap_p4} must cover per-place chain fill cuts {expected_chain_cuts}"
        );
        assert!(
            cap_p4 > cap_p1,
            "multi-place capacity ({cap_p4}, places={places_4}) must strictly exceed single-place ({cap_p1}, places={places_1})"
        );
    }

    #[test]
    fn settle_bank_paths_converges_on_oscillations_and_cycles() {
        let line = magnitude_cost_model::ReadLine::new(9.2222412109375e-5, 1.425463706254959e-10).unwrap();
        let priced = |ahead, reserve| {
            crate::planning::BankPaths::Priced {
                line,
                records: magnitude_cost_model::PathRecords { ahead, reserve },
            }
        };

        // Exact M5 16 GB damped oscillation: naive Picard visits
        // 46 -> 9 -> 37 -> 15 -> 34 -> 19 -> 32 -> 22 before cycling.
        // Anti-monotone linear map matching the observed trajectory:
        // f(r) = round(43.8 - 0.75 * r), with exact fixed point at r = 25.
        let m5_exact = |p: crate::planning::BankPaths| {
            let r = p.records().reserve;
            let next_r = (43.8_f64 - 0.75 * r as f64).round().max(9.0) as u64;
            let next_a = if r >= 35 { 9 } else if r <= 12 { 8 } else { 9 };
            Ok::<_, PlanError>((p.records(), Some(priced(next_a, next_r))))
        };
        let (settled, value, count) = settle_bank_paths(priced(8, 46), m5_exact).unwrap();
        assert_eq!(settled, priced(9, 25));
        assert_eq!(value, settled.records());
        assert!(count <= 8, "bracketed bisection settles in O(log N) steps, got {count}");

        // Anti-monotone map reproducing the exact M5 16 GB observed sequence
        // (46 -> 9 -> 37 -> 15 -> 34 -> 19 -> 32 -> 22) where integer rounding
        // jumps across the diagonal at a discrete 2-cycle {26, 27}:
        // f(r) = 53 - r for r in 22..=32 (so 26 <-> 27).
        let m5_two_cycle = |p: crate::planning::BankPaths| {
            let r = p.records().reserve;
            let next_r = match r {
                46.. => 9,
                0..=9 => 37,
                37..=45 => 15,
                10..=15 => 34,
                34..=36 => 19,
                16..=19 => 32,
                20..=22 => 30,
                _ => 53u64.saturating_sub(r),
            };
            let next_a = if r <= 9 { 8 } else { 9 };
            Ok::<_, PlanError>((p.records(), Some(priced(next_a, next_r))))
        };
        let (settled, value, count) = settle_bank_paths(priced(8, 46), m5_two_cycle).unwrap();
        assert_eq!(settled, priced(9, 27), "must find tightest self-covering integer 27, not wide cycle envelope");
        assert_eq!(value, settled.records());
        assert!(count <= 9, "expected O(log N) steps, got {count}");

        // Adjacent integer 2-cycle {k, k+1} settles in 2 steps from either side.
        let p_26 = priced(9, 26);
        let p_27 = priced(9, 27);
        let (settled, value, count) = settle_bank_paths::<_, PlanError>(p_27, |p| {
            let next = if p == p_27 { p_26 } else { p_27 };
            Ok((p.records(), Some(next)))
        })
        .unwrap();
        assert_eq!(settled, p_27);
        assert_eq!(value, p_27.records());
        assert_eq!(count, 2);

        let (settled, value, count) = settle_bank_paths::<_, PlanError>(p_26, |p| {
            let next = if p == p_26 { p_27 } else { p_26 };
            Ok((p.records(), Some(next)))
        })
        .unwrap();
        assert_eq!(settled, p_27);
        assert_eq!(value, p_27.records());
        assert_eq!(count, 2);

        // Wide 2-cycle on a step threshold (r < 6 -> p_high, r >= 6 -> p_low):
        // converges to p_high from either side.
        let p_low = priced(2, 3);
        let p_high = priced(4, 6);
        let step_at_6 = |p: crate::planning::BankPaths| {
            let next = if p.records().reserve >= 6 { p_low } else { p_high };
            Ok::<_, PlanError>((p.records(), Some(next)))
        };
        let (settled, value, _) = settle_bank_paths(p_high, step_at_6).unwrap();
        assert_eq!(settled, p_high);
        assert_eq!(value, p_high.records());

        let (settled, value, _) = settle_bank_paths(p_low, step_at_6).unwrap();
        assert_eq!(settled, p_high);
        assert_eq!(value, p_high.records());

        // Step threshold at r = 4 (r <= 3 -> p_high, r >= 4 -> p_low):
        // bisection finds the strictly tighter self-covering state (4, 4)
        // instead of the wide cycle envelope (4, 6).
        let (settled, value, _) = settle_bank_paths::<_, PlanError>(p_low, |p| {
            let next = if p.records().reserve <= 3 { p_high } else { p_low };
            Ok((p.records(), Some(next)))
        })
        .unwrap();
        assert_eq!(settled, priced(4, 4));
        assert_eq!(value, settled.records());

        // Incomparable 2-cycle {(2, 5), (4, 3)} -> covering envelope (4, 5).
        let p_a = priced(2, 5);
        let p_b = priced(4, 3);
        let envelope = priced(4, 5);
        let (settled, value, _) = settle_bank_paths::<_, PlanError>(p_a, |p| {
            let next = if p == p_a { p_b } else { p_a };
            Ok((p.records(), Some(next)))
        })
        .unwrap();
        assert_eq!(settled, envelope);
        assert_eq!(value, envelope.records());

        // Ahead-only 2-cycle at constant reserve: (8, 20) <-> (9, 20) -> (9, 20).
        let a_lo = priced(8, 20);
        let a_hi = priced(9, 20);
        let (settled, value, count) = settle_bank_paths::<_, PlanError>(a_lo, |p| {
            let next = if p == a_lo { a_hi } else { a_lo };
            Ok((p.records(), Some(next)))
        })
        .unwrap();
        assert_eq!(settled, a_hi);
        assert_eq!(value, a_hi.records());
        assert_eq!(count, 2);
    }

    /// A `WholeForm::Resident` routed load retains its merged pass (`held_pass > 1`)
    /// when memory allows, and steps down `chain_capacity` / `held_pass` cleanly
    /// along `whole_chains` when room is tight so it never OOMs.
    #[test]
    fn resident_retains_merged_pass_and_steps_down_when_room_is_tight() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        let (topology, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Cpu, 0, seismic::GraphCost::None);
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 512,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        definition.decoder.context_limit = 8192;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let executor = draft.device().executor();
        let bytes_at = |places: u64| {
            let candidate = draft.held_whole_at(&definition, places).unwrap();
            let charge = candidate.memory_charge(&definition).unwrap();
            assert_eq!(charge.held_pass.get(), places as usize, "resident charge must honor places={places}");
            charge
                .resident_store_demands(&topology, executor, true)
                .unwrap()
                .allocation_bytes()
        };
        let full_places = draft.whole_places(&definition).unwrap();
        assert!(full_places >= 8, "setup: expected multi-chunk prompt places, got {full_places}");
        let floor_bytes = bytes_at(1);
        let mid_places = full_places / 2;
        let mid_bytes = bytes_at(mid_places);
        let full_bytes = bytes_at(full_places);
        assert!(
            full_bytes > floor_bytes,
            "merged pass ({full_bytes} bytes at {full_places} places) must charge more than floor ({floor_bytes} bytes)",
        );

        let place_in = |room_bytes: u64| {
            let budget = super::MemoryBudget::fixed(room_bytes, None);
            draft
                .with_held_experts(
                    &definition,
                    HeldBound::room(room_bytes),
                    &synthetic(),
                    &budget,
                    |_, _| Ok::<_, PlanError>(Ok(())),
                )
                .unwrap()
                .unwrap()
                .0
        };

        // Generous room retains the full merged pass.
        let wide = place_in(full_bytes + (64 << 20));
        assert!(wide.draft().load().expert_bank().is_none(), "CPU load is WholeForm::Resident");
        assert_eq!(wide.draft().policy().limits().chain_capacity.get(), full_places as usize);
        assert_eq!(wide.charge().held_pass.get(), full_places as usize);

        // Tight room below `full_bytes` but holding `mid_bytes` steps down cleanly.
        if mid_bytes < full_bytes {
            let tight = place_in(mid_bytes);
            assert!(tight.draft().load().expert_bank().is_none());
            assert_eq!(tight.draft().policy().limits().chain_capacity.get(), mid_places as usize);
            assert_eq!(tight.charge().held_pass.get(), mid_places as usize);
            assert!(
                tight.charge().store_demands(&topology, executor).unwrap().allocation_bytes() <= mid_bytes,
                "stepped-down resident plan must fit within tight room",
            );
        }

        // Room equal to floor steps down to the widest chain whose structural
        // demand (`max(qualification, loading, serving + idle)`) fits `floor_bytes`.
        let floor = place_in(floor_bytes);
        assert!(floor.draft().load().expert_bank().is_none());
        let expected_floor_places = draft
            .whole_chains(&definition, HeldBound::room(floor_bytes))
            .unwrap()
            .unwrap()
            .into_iter()
            .find(|&p| bytes_at(p) <= floor_bytes)
            .unwrap();
        assert_eq!(floor.draft().policy().limits().chain_capacity.get(), expected_floor_places as usize);
        assert_eq!(floor.charge().held_pass.get(), expected_floor_places as usize);
        assert!(
            expected_floor_places < full_places,
            "floor room must step down below full merged pass ({expected_floor_places} < {full_places})"
        );
    }

    /// `NoBank::Short` reports the exact `(required, available)` from `WholeFit`
    /// against live `device_room`, never `capacity + deficit_bytes` / `capacity`.
    #[test]
    fn no_bank_short_reports_exact_required_and_live_device_room() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let total_capacity = 64_u64 << 30; // 64 GiB total machine capacity
        let live_device_room = 1_u64 << 20; // 1 MiB live free room (far below floor)
        let mut budget = super::MemoryBudget::fixed(live_device_room, None);
        budget.device.capacity = total_capacity;
        let Placed::Short(unplaced) = draft.placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &budget).unwrap() else {
            panic!("expected Placed::Short when live device_room is 1 MiB");
        };
        let err = match unplaced.streamed(&definition, &synthetic(), &budget) {
            Err(PlanError::Resource(err)) => err,
            Err(other) => panic!("expected PlanError::Resource, got {other:?}"),
            Ok(_) => panic!("expected refusal when live device_room is 1 MiB"),
        };
        assert_eq!(err.resource, crate::ResourceKind::DeviceMemory);
        assert_eq!(
            err.available, live_device_room,
            "available must be live device_room, not total machine capacity",
        );
        assert!(
            err.required > live_device_room && err.required < total_capacity,
            "required ({}) must be the actual floor need (> {} and << total capacity {})",
            err.required,
            live_device_room,
            total_capacity,
        );
    }

    /// When a discrete CUDA device has enough VRAM for the streamed bank floor
    /// but host RAM cannot admit even the linked host tier's landing reserve,
    /// planning refuses with a typed `PlanError::Resource` on
    /// `ResourceKind::HostStaging` — never `PlanError::Unstreamed(Untiered)`,
    /// which would misclassify a host-RAM shortage as `unsupported_model`.
    #[test]
    fn host_tier_landing_shortfall_reports_host_staging_capacity_not_untiered() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(seismic::fixtures::recorded::rtx3090(), BackendName::Cuda, 64 << 30, RTX3090_CUDA_GRAPHS);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let whole_resident = draft.held_whole_at(&definition, 1).unwrap();
        let whole_charge = AssessmentMemoryCharge::of(
            &definition,
            &whole_resident,
            &super::MemoryBudget::of_stable(whole_resident.device()).unwrap(),
        )
        .unwrap();
        let whole_device = whole_charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .unwrap()
            .allocation_bytes();
        let live_device_room = whole_device.saturating_sub(1 << 20);
        let live_host_room = 1_u64 << 20;
        let budget = super::MemoryBudget::fixed(live_device_room, Some(live_host_room));
        let Placed::Short(unplaced) = draft.placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &budget).unwrap() else {
            panic!("expected Placed::Short when device room is below whole-resident weights");
        };
        let err = match unplaced.streamed(&definition, &synthetic(), &budget) {
            Err(PlanError::Resource(err)) => err,
            Err(PlanError::Unstreamed(reason)) => {
                panic!("host-RAM landing shortfall must not be misclassified as Unstreamed({reason:?})")
            }
            Err(other) => panic!("expected PlanError::Resource(HostStaging), got {other:?}"),
            Ok(_) => panic!("expected refusal when live host_room is 1 MiB"),
        };
        assert_eq!(err.resource, crate::ResourceKind::HostStaging);
        assert_eq!(err.available, live_host_room);
        assert!(
            err.required > live_host_room,
            "required ({}) must exceed live_host_room ({live_host_room})",
            err.required,
        );
    }

    /// Static catalog assessment (`StructuralCharge::of`) stays capacity-based
    /// regardless of live CUDA grants, while live admission
    /// (`StructuralCharge::of_for_budget` / `AssessmentMemoryCharge::of`) uses
    /// the budget's actual available room when pricing block-packing slack.
    #[test]
    fn structural_charge_stays_static_while_budgeted_charge_uses_live_room() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let (_, _, roomy_device) = recorded(seismic::fixtures::recorded::rtx3090(), BackendName::Cuda, 64 << 30, RTX3090_CUDA_GRAPHS);
        let roomy_draft = ExecutionPlanner::prepare(
            &roomy_device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap()
        .held_whole_at(&definition, 1)
        .unwrap();

        let static_roomy = crate::assessment::StructuralCharge::of(&definition, &roomy_draft)
            .unwrap()
            .charge(&definition, &roomy_draft)
            .unwrap();
        let roomy_budget = super::MemoryBudget::of_stable(roomy_draft.device()).unwrap();
        let budgeted_roomy = AssessmentMemoryCharge::of(&definition, &roomy_draft, &roomy_budget).unwrap();
        assert_eq!(
            static_roomy.bounds.device_process,
            budgeted_roomy.bounds.device_process,
            "static StructuralCharge::of must match stable capacity budget",
        );

        let committed_weights = roomy_draft
            .load()
            .weight_demands()
            .unwrap()
            .into_iter()
            .fold(0_u64, |acc, d| acc.saturating_add(d.device));
        let tight_grant = committed_weights.saturating_add(512 << 10);
        let mut tight_device = roomy_device.clone();
        let device_path = tight_device.info.paths(seismic::Contract::DeviceOnly)[0];
        tight_device.reading.status.sample.grants.push((
            device_path,
            Ok(seismic::Reported::new(tight_grant, seismic::ReportedBy::CudaFree)),
        ));
        let tight_draft = ExecutionPlanner::prepare(
            &tight_device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap()
        .held_whole_at(&definition, 1)
        .unwrap();

        let static_tight = crate::assessment::StructuralCharge::of(&definition, &tight_draft)
            .unwrap()
            .charge(&definition, &tight_draft)
            .unwrap();
        assert_eq!(
            static_tight.bounds.device_process,
            static_roomy.bounds.device_process,
            "static catalog assessment must stay static across equal-capacity devices with different live grants",
        );

        let tight_live = super::MemoryBudget::live_status(
            tight_draft.device().topology(),
            tight_draft.device().executor(),
            tight_draft.device().status(),
        )
        .unwrap();
        assert_eq!(tight_live.capacity(), roomy_budget.capacity());
        assert_eq!(tight_live.available(), tight_grant);
        let budgeted_tight = AssessmentMemoryCharge::of(&definition, &tight_draft, &tight_live).unwrap();
        assert!(
            budgeted_tight.bounds.device_process.bytes().unwrap()
                > budgeted_roomy.bounds.device_process.bytes().unwrap(),
            "tight live budget ({} B) must price more block-packing slack than roomy budget ({} B)",
            budgeted_tight.bounds.device_process.bytes().unwrap(),
            budgeted_roomy.bounds.device_process.bytes().unwrap(),
        );
    }

    /// A floor-primed `HeldCharges::charge` cache hit for a larger resident
    /// bank must reprice `device_process` (block-packing slack) against the
    /// larger bank's remaining live spare, matching a fresh
    /// `StructuralCharge::of_for_budget` byte-for-byte even when bank growth
    /// crosses a CUDA block-halving boundary.
    #[test]
    fn held_charges_reprices_packing_slack_when_bank_growth_crosses_halving_boundary() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1536,
            intermediate: 1024,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let (_, _, device) = recorded(seismic::fixtures::recorded::rtx3090(), BackendName::Cuda, 64 << 30, RTX3090_CUDA_GRAPHS);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let stable = super::MemoryBudget::of_stable(draft.device()).unwrap();
        let BankCeiling { whole, ceiling, .. } = draft
            .bank_ceiling(&definition, HeldBound::of(None, stable.capacity()), None)
            .unwrap()
            .unwrap();
        let floor_slots = whole.bank().floor();
        assert!(ceiling > floor_slots, "fixture must allow growing bank slots above floor");
        let floor_draft = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let larger_draft = whole.resized(ceiling, ceiling, PassLaunches::FLOOR).unwrap();

        let larger_fresh_stable = crate::assessment::StructuralCharge::of(&definition, &larger_draft)
            .unwrap()
            .charge(&definition, &larger_draft)
            .unwrap();
        let larger_committed = larger_fresh_stable
            .weight_demand
            .device
            .saturating_add(larger_fresh_stable.startup_state_bytes);
        // Live room leaves 512 KiB spare beside the larger bank (forcing
        // tight block-halving) while leaving roomy spare beside the floor bank.
        let straddling_budget = super::MemoryBudget::fixed(
            larger_committed.saturating_add(512 << 10),
            Some(64 << 30),
        );

        let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
        let floor_cached = held.charge(&definition, &floor_draft, &straddling_budget).unwrap();
        let larger_cached = held.charge(&definition, &larger_draft, &straddling_budget).unwrap();
        let larger_fresh = crate::assessment::StructuralCharge::of_for_budget(&definition, &larger_draft, &straddling_budget)
            .unwrap()
            .charge(&definition, &larger_draft)
            .unwrap();

        assert_eq!(
            larger_cached.bounds.device_process,
            larger_fresh.bounds.device_process,
            "floor-primed cache hit must match fresh budgeted packing slack at larger bank slots",
        );
        // With `Packing::stranded_bytes` reporting true uncarved shared-block
        // slack (`free_bytes()`), roomy spare at `floor` allocates larger
        // shared blocks with more uncarved slack than the tight 512 KiB spare
        // at `larger`, where block-halving tightens blocks toward 2 MiB
        // granules. Verify both that halving tightened slack relative to floor
        // and that it tightened slack relative to the roomy stable budget at
        // the same larger bank slots.
        assert!(
            larger_cached.bounds.device_process.bytes().unwrap()
                < floor_cached.bounds.device_process.bytes().unwrap(),
            "straddling live budget must cross halving boundary and tighten packing slack between floor ({} B) and larger bank ({} B)",
            floor_cached.bounds.device_process.bytes().unwrap(),
            larger_cached.bounds.device_process.bytes().unwrap(),
        );
        assert!(
            larger_cached.bounds.device_process.bytes().unwrap()
                < larger_fresh_stable.bounds.device_process.bytes().unwrap(),
            "tight live budget ({} B) must halve packing slack below stable budget ({} B) at the same bank slots",
            larger_cached.bounds.device_process.bytes().unwrap(),
            larger_fresh_stable.bounds.device_process.bytes().unwrap(),
        );
    }

    /// An unstreamable (dense) model whose resident charge exceeds the live
    /// budget fails immediately at `placed()` with `PlanError::Resource`
    /// (`required`, `available`), never deferred past program preparation and
    /// graph sealing.
    #[test]
    fn unstreamable_model_fails_immediately_when_live_budget_is_short() {
        use crate::planning::fixtures::{LIMITS, fixture_definition, fixture_manifest};

        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = fixture_definition();
        let manifest = fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let live_available = 1_u64 << 10; // 1 KiB — far below resident charge
        let mut budget = super::MemoryBudget::fixed(live_available, None);
        budget.device.capacity = 36_u64 << 30;
        let err = match draft.placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &budget) {
            Err(PlanError::Resource(err)) => err,
            Err(other) => panic!("expected PlanError::Resource for short unstreamable model, got {other:?}"),
            Ok(_) => panic!("unstreamable model must not be admitted when live budget is short"),
        };
        assert_eq!(err.resource, crate::ResourceKind::DeviceMemory);
        assert_eq!(err.available, live_available);
        assert!(err.required > live_available);
    }

    /// When live headroom sits below structural capacity (e.g. an idle 16 GB
    /// Mac with 8.9 GB live room under Metal's 11.45 GB working set), an
    /// unstreamable (dense) model whose full served context fits structural
    /// capacity and whose actual startup demand fits live headroom is admitted
    /// because KV history grows elastically on demand after load. It is still
    /// refused immediately when startup demand exceeds live room or when full
    /// served context exceeds structural capacity.
    #[test]
    fn unstreamable_model_admits_on_startup_demand_when_elastic_kv_exceeds_live_room() {
        use crate::planning::fixtures::{LIMITS, fixture_definition, fixture_manifest};

        let (topology, _, device) =
            recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let mut definition = fixture_definition();
        // Size the 1-layer fixture's KV history well past the startup slab so
        // full served-context allocation strictly exceeds startup demand.
        definition.decoder.context_limit = 1_048_576;
        let manifest = fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let floor_draft = draft.held_whole_at(&definition, 1).unwrap();
        let floor_charge = floor_draft.memory_charge(&definition).unwrap();
        let floor_full = floor_charge
            .store_demands(&topology, &device.info)
            .unwrap()
            .allocation_bytes();
        let floor_startup = floor_charge
            .startup_required_bytes(&topology, &device.info)
            .unwrap();
        assert!(
            floor_full > floor_startup + 1,
            "64K fixture must have elastic KV headroom above startup ({floor_full} vs {floor_startup})"
        );

        let live_available = floor_startup + (floor_full - floor_startup) / 2;
        let structural_capacity = floor_full + (64 << 20);
        let mut live_budget = super::MemoryBudget::fixed(live_available, None);
        live_budget.device.capacity = structural_capacity;
        let admitted = draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &live_budget);
        match admitted {
            Ok(Placed::Whole(_)) => {}
            Ok(Placed::Short(_)) => panic!("dense model must be Placed::Whole, not Placed::Short"),
            Err(error) => panic!(
                "dense model fitting structural capacity and live startup must be admitted, got {error:?}"
            ),
        }

        // Compute the stepped-down 8-row floor bounds (since `place` steps
        // dense plans from 16 -> 8 decode rows before refusing).
        let floor_8_charge = draft
            .with_decode_rows_cap(8)
            .held_whole_at(&definition, 1)
            .unwrap()
            .memory_charge(&definition)
            .unwrap();
        let floor_8_full = floor_8_charge
            .store_demands(&topology, &device.info)
            .unwrap()
            .allocation_bytes();
        let floor_8_startup = floor_8_charge
            .startup_required_bytes(&topology, &device.info)
            .unwrap();

        // If full served context exceeds structural capacity even after stepping
        // down to 8 decode rows, refuse even when startup fits live room.
        let mut over_capacity = super::MemoryBudget::fixed(live_available, None);
        over_capacity.device.capacity = floor_8_full - 1;
        assert!(
            matches!(
                draft
                    .clone()
                    .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &over_capacity),
                Err(PlanError::Resource(_))
            ),
            "dense model exceeding structural capacity must be refused"
        );

        // If startup demand itself exceeds live headroom even after stepping
        // down to 8 decode rows, refuse immediately reporting exact startup
        // required vs live available.
        let short_live = floor_8_startup - 1;
        let mut short_budget = super::MemoryBudget::fixed(short_live, None);
        short_budget.device.capacity = structural_capacity;
        let err = match draft.placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &short_budget) {
            Err(PlanError::Resource(err)) => err,
            Err(other) => panic!("expected PlanError::Resource when startup exceeds live room, got {other:?}"),
            Ok(_) => panic!("dense model must not be admitted when startup exceeds live room"),
        };
        assert_eq!(err.resource, crate::ResourceKind::DeviceMemory);
        assert_eq!(err.available, short_live);
        assert_eq!(err.required, floor_8_startup);
    }

    /// Stepping a plain (non-drafting) draft's decode rows cap down below
    /// `max_drafting_slots` must still preserve `max_drafting_slots <= max_launch_slots`
    /// so state validation never rejects the stepped-down draft.
    #[test]
    fn with_decode_rows_cap_clamps_max_drafting_slots_for_plain_and_drafting_models() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let plain_draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        assert!(plain_draft.policy().limits().max_launch_slots > 8);
        assert!(plain_draft.policy().limits().max_drafting_slots > 8);

        let stepped = plain_draft.with_decode_rows_cap(8);
        assert_eq!(stepped.policy().limits().max_launch_slots, 8);
        assert_eq!(stepped.policy().limits().max_drafting_slots, 8);
        stepped
            .memory_charge(&definition)
            .expect("stepped-down plain draft must pass state input validation");

        // Also verify a drafting method caps both proposals and max_drafting_slots.
        let mut drafting_draft = plain_draft.clone();
        drafting_draft.policy.method = PlannedMethod::DFlash {
            proposals: 15,
            widths: crate::planning::DraftWidths::Adaptive,
        };
        let stepped_drafting = drafting_draft.with_decode_rows_cap(8);
        assert_eq!(stepped_drafting.policy().limits().max_launch_slots, 8);
        assert_eq!(stepped_drafting.policy().method().draft_rows(), 7);
        assert_eq!(stepped_drafting.policy().limits().max_drafting_slots, 1);
    }

    /// Stepping a banked draft down from `decode_rows = 16` to `decode_rows = 8`
    /// in `settled_in` must not reuse the stale 16-row entry from `HeldCharges`,
    /// which otherwise disagrees with `settle_bank`'s fresh 8-row pricing.
    #[test]
    fn settled_in_stepdown_from_16_to_8_recomputes_held_charge() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (topology, _, device) =
            recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 64,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let mut limits = LIMITS;
        limits.conversations = NonZeroUsize::new(16).unwrap();
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();
        assert_eq!(draft.bank_decode_rows(), 16);

        let bound = HeldBound::room(u64::MAX);
        let prices = synthetic();
        let c16 = draft
            .bank_ceiling_at(16, &definition, bound, Some(&prices))
            .unwrap()
            .unwrap();
        let stepped = draft.with_decode_rows_cap(8);
        let c8 = stepped
            .bank_ceiling_at(8, &definition, bound, Some(&prices))
            .unwrap()
            .unwrap();

        let floor_16_draft = c16
            .whole
            .resized(c16.whole.bank().floor(), c16.ceiling, PassLaunches::FLOOR)
            .unwrap();
        let floor_8_draft = c8
            .whole
            .resized(c8.whole.bank().floor(), c8.ceiling, PassLaunches::FLOOR)
            .unwrap();

        // Direct HeldCharges regression check: same (pass, resident, window_slots)
        // across different decode_rows/limits must miss the cache and match fresh charge.
        let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
        let stable_16 = super::MemoryBudget::of_stable(floor_16_draft.device()).unwrap();
        let cached_16 = held.charge(&definition, &floor_16_draft, &stable_16).unwrap();
        let cached_8 = held.charge(&definition, &floor_8_draft, &stable_16).unwrap();
        let fresh_8 = floor_8_draft.memory_charge(&definition).unwrap();
        let bytes_16 = cached_16.store_demands(&topology, &device.info).unwrap().allocation_bytes();
        let bytes_8 = cached_8.store_demands(&topology, &device.info).unwrap().allocation_bytes();
        let fresh_bytes_8 = fresh_8.store_demands(&topology, &device.info).unwrap().allocation_bytes();
        assert_eq!(bytes_8, fresh_bytes_8, "HeldCharges must recompute when decode_rows/limits change");
        assert!(
            bytes_16 > bytes_8,
            "16-row floor ({bytes_16}) must exceed 8-row floor ({bytes_8}) to exercise stepdown"
        );

        // End-to-end settled_in regression check: pin c16 at its smallest
        // window (so the window ladder at decode_rows = 16 is exhausted) and
        // size room strictly below that 16-row floor but >= the 8-row floor.
        let min_window_16 = *c16.whole.bank().window_ladder().last().unwrap();
        let c16_min = draft
            .with_window(&c16.whole, &definition, bound, min_window_16, CeilingPaths::Fixed)
            .unwrap()
            .unwrap();
        let min_16_draft = c16_min
            .whole
            .resized(c16_min.whole.bank().floor(), c16_min.ceiling, PassLaunches::FLOOR)
            .unwrap();
        let min_bytes_16 = min_16_draft
            .memory_charge(&definition)
            .unwrap()
            .store_demands(&topology, &device.info)
            .unwrap()
            .allocation_bytes();
        let min_window_8 = *c8.whole.bank().window_ladder().last().unwrap();
        let c8_min = stepped
            .with_window(&c8.whole, &definition, bound, min_window_8, CeilingPaths::Fixed)
            .unwrap()
            .unwrap();
        let min_8_draft = c8_min
            .whole
            .resized(c8_min.whole.bank().floor(), c8_min.ceiling, PassLaunches::FLOOR)
            .unwrap();
        let min_bytes_8 = min_8_draft
            .memory_charge(&definition)
            .unwrap()
            .store_demands(&topology, &device.info)
            .unwrap()
            .allocation_bytes();
        assert!(
            min_bytes_16 > min_bytes_8,
            "minimum-window 16-row floor ({min_bytes_16}) must exceed 8-row floor ({min_bytes_8})"
        );

        let tight_room = min_bytes_8 + (min_bytes_16 - min_bytes_8) / 2;
        let budget = super::MemoryBudget::fixed(tight_room, None);
        let mut settle_held = HeldCharges::<AssessmentMemoryCharge>::default();
        let settled = draft
            .settled_in(&c16_min, HeldBound::room(tight_room), &definition, &prices, &mut settle_held, &budget, &mut |d, c| {
                Ok::<_, PlanError>(match budget.fit_whole(d, c)?.short {
                    None => Ok(()),
                    Some(deficit) => Err(deficit),
                })
            })
            .unwrap()
            .expect("settled_in must step down from 16 to 8 decode rows when room lies between their floors");
        assert_eq!(settled.0.bank().decode_rows(), 8);
        assert_eq!(settled.0.policy().limits().max_launch_slots, 8);
        assert_eq!(settled.0.policy().limits().max_drafting_slots, 8);
        assert!(
            settled.1.store_demands(&topology, &device.info).unwrap().allocation_bytes() <= tight_room
        );
    }

    /// A dense (unstreamable) model whose 16-row decode/verify graph pools exceed
    /// a tight budget steps down via `with_decode_rows_cap(8)` in `place()`,
    /// matching banked models and recomputing its charge cleanly.
    #[test]
    fn dense_whole_model_steps_down_from_16_to_8_decode_rows_under_tight_budget() {
        use crate::planning::fixtures::{LIMITS, fixture_definition, fixture_manifest};

        let (topology, _, device) =
            recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let mut definition = fixture_definition();
        // Size context above qualification_peak_bytes so serving_bytes governs
        // allocation_bytes (not the constant qualification phase peak).
        definition.decoder.context_limit = 512;
        let manifest = fixture_manifest(&definition);
        let mut limits = LIMITS;
        limits.conversations = NonZeroUsize::new(16).unwrap();
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();
        assert_eq!(draft.bank_decode_rows(), 16);

        let charge_16 = draft
            .held_whole_at(&definition, 1)
            .unwrap()
            .memory_charge(&definition)
            .unwrap();
        let bytes_16 = charge_16
            .resident_store_demands(&topology, &device.info, true)
            .unwrap()
            .allocation_bytes();
        let charge_8 = draft
            .with_decode_rows_cap(8)
            .held_whole_at(&definition, 1)
            .unwrap()
            .memory_charge(&definition)
            .unwrap();
        let bytes_8 = charge_8
            .resident_store_demands(&topology, &device.info, true)
            .unwrap()
            .allocation_bytes();
        assert!(
            bytes_16 > bytes_8,
            "16-row dense plan ({bytes_16}) must charge more than 8-row plan ({bytes_8})"
        );

        let tight_room = bytes_8 + (bytes_16 - bytes_8) / 2;
        let budget = super::MemoryBudget::fixed(tight_room, None);
        let Placed::Whole(admitted) = draft
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &budget)
            .expect("dense model must step down to 8 decode rows when tight room lies between 8-row and 16-row charges")
        else {
            panic!("dense model must be Placed::Whole");
        };
        assert_eq!(admitted.draft().policy().limits().max_launch_slots, 8);
        assert_eq!(admitted.draft().policy().limits().max_drafting_slots, 8);
        assert!(
            admitted
                .charge()
                .resident_store_demands(&topology, &device.info, true)
                .unwrap()
                .allocation_bytes()
                <= tight_room
        );
    }

    /// On M4 Pro 48 GiB with a Qwen3.8-shaped streamed MoE model (16 prompt
    /// places), `settle_bank` reaches `pass=16` instead of capping at `pass=4`
    /// because idle prompt-group `GraphSlots` (`IdleClass`) yield to decode
    /// bank growth rather than permanently reducing steady-state decode slots.
    /// When serving room is tightened below `pass=16`'s `idle_class_bytes`,
    /// `settle_bank` steps `pass` down so prefill never over-commits unified
    /// memory.
    #[test]
    fn m4_pro_streamed_bank_reaches_pass_16_and_enforces_prefill_idle_class_bound() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (topology, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 40,
            experts: 256,
            selected: 8,
            hidden: 4096,
            intermediate: 1536,
        });
        definition.decoder.context_limit = 8192;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let BankCeiling { whole, ceiling, places } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        assert_eq!(places.get(), 16, "8192 context should plan 16 prompt places");

        let floor_slots = whole.bank().floor();
        let mandatory_floor = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let structure = crate::assessment::StructuralCharge::of(&definition, &mandatory_floor).unwrap();
        let floor_charge = structure.charge(&definition, &mandatory_floor).unwrap();
        let floor_bytes = floor_charge
            .store_demands(&topology, mandatory_floor.device().executor())
            .unwrap()
            .allocation_bytes();

        let pass16 = PassLaunches::new(NonZeroUsize::new(16).unwrap());
        let mandatory_16 = whole.resized(floor_slots, ceiling, pass16).unwrap();
        let structure_16 = structure.at_pass(&definition, &mandatory_16).unwrap();
        let charge_16 = structure_16.charge(&definition, &mandatory_16).unwrap();
        let idle_16 = structure_16
            .idle_class_bytes(
                pass16,
                mandatory_16.policy().limits(),
                mandatory_16.load(),
                mandatory_16.device().graph_cost(),
                &topology,
                mandatory_16.device().executor(),
            )
            .unwrap();
        assert!(idle_16 > 0, "pass=16 must carry nonzero extra GraphSlots beyond 1-place floor");
        let mandatory_16_bytes = charge_16
            .store_demands(&topology, mandatory_16.device().executor())
            .unwrap()
            .allocation_bytes();
        let slack_16 = charge_16
            .bank_growth_slack(&topology, mandatory_16.device().executor())
            .unwrap();

        // With 32 GiB of serving room beyond pass=16's mandatory + idle-class
        // bytes (well below whole-model residency), settle_bank must reach
        // pass=16 rather than capping at pass=4.
        let wide_budget = super::MemoryBudget::fixed(mandatory_16_bytes + idle_16 + (32_u64 << 30), None);
        let (planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &wide_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap_or_else(|no| panic!("Qwen3.8-shaped MoE streams at pass=16 on M4 Pro: {no:?}"));
        let held = planned.draft().load().expert_bank().unwrap();
        assert!(held.slots < held.widest().get(), "expected streamed bank, got {} of {}", held.slots, held.widest());
        assert_eq!(held.pass, pass16, "M4 Pro streamed bank should reach pass=16, got {:?}", held.pass);
        assert_eq!(planned.charge().held_pass, pass16);

        // Tightening room strictly below pass=16's prefill-phase serving peak
        // (`mandatory_16_bytes - slack_16 + idle_16`) must step `pass` down
        // below 16 so cold prefill / alternating prefill-decode never
        // over-commits unified memory.
        let tight_bytes = (mandatory_16_bytes.saturating_sub(slack_16) + idle_16 - 1).max(floor_bytes);
        let tight_budget = super::MemoryBudget::fixed(tight_bytes, None);
        let (tight_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &tight_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap_or_else(|no| panic!("Qwen3.8-shaped MoE steps down pass cleanly under tight room: {no:?}"));
        let tight_held = tight_planned.draft().load().expert_bank().unwrap();
        assert!(
            tight_held.pass < pass16,
            "tight room ({tight_bytes} bytes) must step down below pass=16, got {:?}",
            tight_held.pass,
        );
    }

    /// On a split discrete CUDA GPU (RTX 3060 12 GB budget) running a
    /// DS4.1-Flash-shaped streamed MoE (`layers=40, experts=384, selected=8,
    /// hidden=4096, intermediate=1536, context=5120`), moving `merged.experts`
    /// (`PassBuffers`) out of permanent `binding_constant_bytes` into elastic
    /// `GroupBuffers` keeps `mandatory_bytes` invariant across `pass = 1/4/8`
    /// (freeing 100% of prefill pass storage for decode), and exact per-contract
    /// `ClaimDemand` allows `settle_bank` to reach `pass = 8` (4,096 tokens =
    /// 1 PassSet) within RTX 3060's observed serving room (~920 MB above bank=0).
    #[test]
    fn rtx3060_12gb_ds4_reaches_pass_8_and_frees_pass_buffers_for_decode() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            32_u64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 40,
            experts: 384,
            selected: 8,
            hidden: 4096,
            intermediate: 1536,
        });
        definition.decoder.context_limit = 5120;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let BankCeiling { whole, ceiling, places } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        assert_eq!(places.get(), 10, "5120 context should plan 10 prompt places");

        let floor_slots = whole.bank().floor();
        let pass4 = PassLaunches::new(NonZeroUsize::new(4).unwrap());
        let pass8 = PassLaunches::new(NonZeroUsize::new(8).unwrap());
        let mandatory_1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let mandatory_4 = whole.resized(floor_slots, ceiling, pass4).unwrap();
        let mandatory_8 = whole.resized(floor_slots, ceiling, pass8).unwrap();
        let s1 = crate::assessment::StructuralCharge::of(&definition, &mandatory_1).unwrap();
        let s4 = s1.at_pass(&definition, &mandatory_4).unwrap();
        let s8 = s1.at_pass(&definition, &mandatory_8).unwrap();
        let c1 = s1.charge(&definition, &mandatory_1).unwrap();
        let c4 = s4.charge(&definition, &mandatory_4).unwrap();
        let c8 = s8.charge(&definition, &mandatory_8).unwrap();
        let m1 = c1.store_demands(&topology, mandatory_1.device().executor()).unwrap().allocation_bytes();
        let m4 = c4.store_demands(&topology, mandatory_4.device().executor()).unwrap().allocation_bytes();
        let m8 = c8.store_demands(&topology, mandatory_8.device().executor()).unwrap().allocation_bytes();
        let idle_4 = s4
            .idle_class_bytes(
                pass4,
                mandatory_4.policy().limits(),
                mandatory_4.load(),
                mandatory_4.device().graph_cost(),
                &topology,
                mandatory_4.device().executor(),
            )
            .unwrap();
        let idle_8 = s8
            .idle_class_bytes(
                pass8,
                mandatory_8.policy().limits(),
                mandatory_8.load(),
                mandatory_8.device().graph_cost(),
                &topology,
                mandatory_8.device().executor(),
            )
            .unwrap();
        let demand_8 = s8
            .idle_class_demand(
                pass8,
                mandatory_8.policy().limits(),
                mandatory_8.load(),
                seismic::mirrors_upload_to_device(&topology, mandatory_8.device().executor()),
                mandatory_8.device().graph_cost(),
            )
            .unwrap();
        // Compare direct_prefill_once=true + pass_chunk_div=2/4 + pass_experts_shared=true
        // at pass=8 to verify every headroom lever strictly reduces device idle_class
        // and conserves total bytes (device + shared) with zero double-counting.
        let m8_direct = whole.resized_with(floor_slots, ceiling, pass8, true, 1, false, false, &definition).unwrap();
        let s8_direct = s1.at_pass(&definition, &m8_direct).unwrap();
        let c8_direct = s8_direct.charge(&definition, &m8_direct).unwrap();
        let idle_8_direct = s8_direct
            .idle_class_bytes(
                pass8,
                m8_direct.policy().limits(),
                m8_direct.load(),
                m8_direct.device().graph_cost(),
                &topology,
                m8_direct.device().executor(),
            )
            .unwrap();
        let m8_cd2 = whole.resized_with(floor_slots, ceiling, pass8, true, 2, false, false, &definition).unwrap();
        let s8_cd2 = s1.at_pass(&definition, &m8_cd2).unwrap();
        let demand_8_cd2 = s8_cd2
            .idle_class_demand(
                pass8,
                m8_cd2.policy().limits(),
                m8_cd2.load(),
                seismic::mirrors_upload_to_device(&topology, m8_cd2.device().executor()),
                m8_cd2.device().graph_cost(),
            )
            .unwrap();
        let idle_8_cd2 = s8_cd2
            .idle_class_bytes(
                pass8,
                m8_cd2.policy().limits(),
                m8_cd2.load(),
                m8_cd2.device().graph_cost(),
                &topology,
                m8_cd2.device().executor(),
            )
            .unwrap();
        let m8_cd4 = whole.resized_with(floor_slots, ceiling, pass8, true, 4, false, false, &definition).unwrap();
        let s8_cd4 = s1.at_pass(&definition, &m8_cd4).unwrap();
        let c8_cd4 = s8_cd4.charge(&definition, &m8_cd4).unwrap();
        let demand_8_cd4 = s8_cd4
            .idle_class_demand(
                pass8,
                m8_cd4.policy().limits(),
                m8_cd4.load(),
                seismic::mirrors_upload_to_device(&topology, m8_cd4.device().executor()),
                m8_cd4.device().graph_cost(),
            )
            .unwrap();
        let idle_8_cd4 = s8_cd4
            .idle_class_bytes(
                pass8,
                m8_cd4.policy().limits(),
                m8_cd4.load(),
                m8_cd4.device().graph_cost(),
                &topology,
                m8_cd4.device().executor(),
            )
            .unwrap();
        let m8_shared = whole.resized_with(floor_slots, ceiling, pass8, true, 4, true, false, &definition).unwrap();
        let s8_shared = s1.at_pass(&definition, &m8_shared).unwrap();
        let c8_shared = s8_shared.charge(&definition, &m8_shared).unwrap();
        let demand_8_shared = s8_shared
            .idle_class_demand(
                pass8,
                m8_shared.policy().limits(),
                m8_shared.load(),
                seismic::mirrors_upload_to_device(&topology, m8_shared.device().executor()),
                m8_shared.device().graph_cost(),
            )
            .unwrap();
        let idle_8_shared = s8_shared
            .idle_class_bytes(
                pass8,
                m8_shared.policy().limits(),
                m8_shared.load(),
                m8_shared.device().graph_cost(),
                &topology,
                m8_shared.device().executor(),
            )
            .unwrap();
        eprintln!(
            "rtx3060 ds4 fixture: m1={:.2}MB m4={:.2}MB m8={:.2}MB idle_4={:.2}MB idle_8={:.2}MB (dev={:.2}MB up={:.2}MB sh={:.2}MB) direct={:.2}MB cd2={:.2}MB cd4={:.2}MB shared={:.2}MB (dev={:.2}MB sh={:.2}MB)",
            m1 as f64 / 1e6,
            m4 as f64 / 1e6,
            m8 as f64 / 1e6,
            idle_4 as f64 / 1e6,
            idle_8 as f64 / 1e6,
            demand_8.device as f64 / 1e6,
            demand_8.upload as f64 / 1e6,
            demand_8.shared as f64 / 1e6,
            idle_8_direct as f64 / 1e6,
            idle_8_cd2 as f64 / 1e6,
            idle_8_cd4 as f64 / 1e6,
            idle_8_shared as f64 / 1e6,
            demand_8_shared.device as f64 / 1e6,
            demand_8_shared.shared as f64 / 1e6,
        );
        assert!(
            idle_8_direct < idle_8,
            "direct_prefill_once must strictly reduce pass=8 idle_class ({idle_8_direct} < {idle_8})"
        );
        assert!(
            idle_8_cd2 < idle_8_direct && idle_8_cd4 < idle_8_cd2,
            "pass_chunk_div=2/4 must strictly reduce pass=8 idle_class ({idle_8_cd4} < {idle_8_cd2} < {idle_8_direct})"
        );
        assert!(
            idle_8_shared < idle_8_cd4,
            "pass_experts_shared must strictly reduce pass=8 device idle_class ({idle_8_shared} < {idle_8_cd4})"
        );
        // Single-count conservation: moving merged.experts from device to shared
        // shifts the exact same bytes from `demand.device` to `demand.shared`.
        assert_eq!(
            demand_8_shared.device + demand_8_shared.shared,
            demand_8_cd4.device + demand_8_cd4.shared,
            "pass_experts_shared must conserve device + shared bytes exactly (zero double-counting)"
        );
        // Elastic `PassBuffers` keeps decode-phase `graph_bytes` (graph pools
        // + bound constants) invariant across pass=1/4/8; direct_prefill_once
        // also avoids inflating startup `recorded_graph_bytes`.
        assert_eq!(
            c1.bounds.graph_bytes,
            c4.bounds.graph_bytes,
            "pass=4 must not inflate permanent graph_bytes for decode"
        );
        assert_eq!(
            c1.bounds.graph_bytes,
            c8.bounds.graph_bytes,
            "pass=8 must not inflate permanent graph_bytes for decode"
        );
        assert!(
            c8_direct.bounds.recorded_graph_bytes < c8.bounds.recorded_graph_bytes,
            "direct_prefill_once must reduce startup recorded_graph_bytes"
        );

        // 1) Ample headroom (`m8 + idle_8 + 256 MiB`) on discrete CUDA
        // (`HostTier::Linked`) reaches `pass >= 8` with `direct_prefill_once=true`,
        // `pass_chunk_div=1`, and `Store::Device` (`pass_experts_shared=false`).
        let ample_budget = super::MemoryBudget::fixed(
            m8.saturating_add(idle_8).saturating_add(256 << 20),
            Some(32_u64 << 30),
        );
        let (ample_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &ample_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let ample_bank = ample_planned.draft().load().expert_bank().unwrap();
        assert!(
            ample_bank.pass >= pass8,
            "ample_budget must reach pass>=8, got pass={:?} slots={} direct={} cd={} shared={}",
            ample_bank.pass,
            ample_bank.slots,
            ample_bank.direct_prefill_once,
            ample_bank.pass_chunk_div,
            ample_bank.pass_experts_shared,
        );
        assert!(ample_bank.direct_prefill_once, "CUDA multi-launch prefill must use direct_prefill_once even with ample headroom");
        assert_eq!(ample_bank.pass_chunk_div, 1, "ample headroom must not chunk routed_experts");
        assert!(!ample_bank.pass_experts_shared, "ample headroom must retain Store::Device");

        // 1b) With sufficient retained decode room (full 12 GiB card budget),
        // settle_bank reaches `pass >= 8` with `direct_prefill_once=true`,
        // `pass_chunk_div=1`, and `Store::Device`.
        let full_card_budget = super::MemoryBudget::fixed(12_u64 << 30, Some(32_u64 << 30));
        let (full_card_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &full_card_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let full_card_bank = full_card_planned.draft().load().expert_bank().unwrap();
        assert!(
            full_card_bank.pass >= pass8,
            "full 12 GiB budget with retained decode room must reach pass>=8, got pass={:?} slots={} direct={} cd={} shared={}",
            full_card_bank.pass,
            full_card_bank.slots,
            full_card_bank.direct_prefill_once,
            full_card_bank.pass_chunk_div,
            full_card_bank.pass_experts_shared,
        );
        assert!(full_card_bank.direct_prefill_once);
        assert_eq!(full_card_bank.pass_chunk_div, 1);
        assert!(!full_card_bank.pass_experts_shared);

        // 2) Moderate headroom between `idle_8_cd4` and `idle_8_direct`:
        // settle_bank reaches at least `pass = 8` (and may reach `pass = 10`
        // via `pass_experts_shared`); when it settles at `pass = 8` it retains
        // `Store::Device`, and when host RAM is constrained to exclude
        // `pass_experts_shared` it still reaches `pass = 8` on `Store::Device`!
        let m8_cd4_bytes = c8_cd4
            .store_demands(&topology, m8_cd4.device().executor())
            .unwrap()
            .allocation_bytes();
        let dev_room = idle_8_cd4.saturating_add(16 << 20).min(idle_8_direct.saturating_sub(1));
        let dev_budget = super::MemoryBudget::fixed(
            m8_cd4_bytes.saturating_add(dev_room),
            Some(32_u64 << 30),
        );
        let (dev_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &dev_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let dev_bank = dev_planned.draft().load().expert_bank().unwrap();
        assert!(
            dev_bank.pass >= pass8,
            "moderate budget ({dev_room} >= {idle_8_cd4}) must reach pass>=8, got {:?}",
            dev_bank.pass,
        );
        assert!(dev_bank.direct_prefill_once, "moderate budget must activate direct_prefill_once");
        if dev_bank.pass == pass8 {
            assert!(dev_bank.pass_chunk_div >= 2, "moderate budget at pass=8 must activate pass_chunk_div >= 2");
            assert!(!dev_bank.pass_experts_shared, "moderate budget at pass=8 must retain Store::Device");
        } else {
            assert!(dev_bank.pass_experts_shared, "reaching pass>8 inside dev_room must use pass_experts_shared");
        }

        // 3) Tight RTX 3060 headroom between `idle_8_shared` and `idle_8_cd4`:
        // Store::Device does not fit, so settle_bank activates `pass_experts_shared=true`
        // to reach `pass = 8`. Price `m8_shared` against the tight budget (matching
        // `settle_bank`'s `StructuralCharge::of_for_budget` block-packing slack).
        let m8_shared_bytes = c8_shared
            .store_demands(&topology, m8_shared.device().executor())
            .unwrap()
            .allocation_bytes();
        let shared_room = idle_8_shared.saturating_add(16 << 20).min(idle_8_cd4.saturating_sub(1));
        let probe_budget = super::MemoryBudget::fixed(
            m8_shared_bytes.saturating_add(shared_room),
            Some(32_u64 << 30),
        );
        let m8_shared_tight_bytes = crate::assessment::execution_memory_charge_for_budget(
            &definition,
            &m8_shared,
            &probe_budget,
        )
        .unwrap()
        .store_demands(&topology, m8_shared.device().executor())
        .unwrap()
        .allocation_bytes();
        let shared_budget = super::MemoryBudget::fixed(
            m8_shared_tight_bytes.saturating_add(shared_room),
            Some(32_u64 << 30),
        );
        let (shared_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &shared_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let shared_bank = shared_planned.draft().load().expert_bank().unwrap();
        assert!(
            shared_bank.pass >= pass8,
            "tight 3060 budget ({shared_room} >= {idle_8_shared}) must reach pass=8, got {:?}",
            shared_bank.pass,
        );
        assert!(shared_bank.direct_prefill_once, "tight 3060 budget must activate direct_prefill_once");
        assert!(shared_bank.pass_experts_shared, "tight 3060 budget must activate pass_experts_shared");

        // 4) Just-under-bound budget (`idle_8_shared - 1`): settle_bank must step
        // down below `pass = 8` rather than over-committing VRAM.
        let under_budget = super::MemoryBudget::fixed(
            m8_shared_tight_bytes.saturating_add(idle_8_shared.saturating_sub(1)),
            Some(32_u64 << 30),
        );
        let (under_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &under_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let under_bank = under_planned.draft().load().expert_bank().unwrap();
        assert!(
            under_bank.pass < pass8,
            "just-under-bound budget must step down below pass=8, got {:?}",
            under_bank.pass,
        );

        // 5) Floor-exact budget (`m8_shared_tight_bytes`, zero spare headroom):
        // stepping down to `PassLaunches::FLOOR` on CUDA must keep
        // `direct_prefill_once == true` so mandatory `recorded_graph_bytes`
        // never jumps above `pass > 1` and refuses to load.
        let floor_budget = super::MemoryBudget::fixed(m8_shared_tight_bytes, Some(32_u64 << 30));
        let (floor_planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &floor_budget, |d, c| {
                Ok::<_, PlanError>(floor_budget.fit_whole(d, c)?.short.map_or(Ok(()), Err))
            })
            .unwrap()
            .expect("PassLaunches::FLOOR on CUDA must fit within direct_prefill_once mandatory bytes");
        let floor_bank = floor_planned.draft().load().expert_bank().unwrap();
        assert_eq!(floor_bank.pass, PassLaunches::FLOOR);
        assert!(
            floor_bank.direct_prefill_once,
            "PassLaunches::FLOOR on CUDA must keep direct_prefill_once=true"
        );
    }

    /// Combined tight-UMA Lane B + Lane C boundary fixture (`ms6xtj`): forces a
    /// nonzero Lane B capacity-neutral UMA conveyor extension AND a Lane C
    /// `class/places` boundary at the same unified-memory pressure, verifying
    /// that bound per-store bytes never grow by even 1 byte, the seedable
    /// suffix (`slots` and `conveyor_records`) stays coherent, and Request-2
    /// re-certification at the settled slots reproduces identical per-store
    /// demands.
    #[test]
    fn tight_uma_lane_b_conveyor_and_lane_c_pass_boundary() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (topology, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 40,
            experts: 256,
            selected: 8,
            hidden: 4096,
            intermediate: 1536,
        });
        definition.decoder.context_limit = 8192;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let BankCeiling { whole, ceiling, places } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        assert_eq!(places.get(), 16);

        let floor_slots = whole.bank().floor();
        let pass8 = PassLaunches::new(NonZeroUsize::new(8).unwrap());
        let pass16 = PassLaunches::new(NonZeroUsize::new(16).unwrap());
        let mandatory_floor = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let structure = crate::assessment::StructuralCharge::of(&definition, &mandatory_floor).unwrap();

        let m8 = whole.resized(floor_slots, ceiling, pass8).unwrap();
        let s8 = structure.at_pass(&definition, &m8).unwrap();
        let c8 = s8.charge(&definition, &m8).unwrap();
        let m8_bytes = c8.store_demands(&topology, m8.device().executor()).unwrap().allocation_bytes();
        let slack_8 = c8.bank_growth_slack(&topology, m8.device().executor()).unwrap();
        let idle_8 = s8
            .idle_class_bytes(
                pass8,
                m8.policy().limits(),
                m8.load(),
                m8.device().graph_cost(),
                &topology,
                m8.device().executor(),
            )
            .unwrap();

        let m16 = whole.resized(floor_slots, ceiling, pass16).unwrap();
        let s16 = structure.at_pass(&definition, &m16).unwrap();
        let idle_16 = s16
            .idle_class_bytes(
                pass16,
                m16.policy().limits(),
                m16.load(),
                m16.device().graph_cost(),
                &topology,
                m16.device().executor(),
            )
            .unwrap();
        assert!(idle_8 < idle_16);

        // Place unified-memory budget strictly between pass=8 and pass=16
        // (`idle_8 < serving_room < idle_16`) so Lane C hits its exact
        // `class/places` boundary (`pass = 8 < 16`) while leaving real bank
        // headroom for Lane B's capacity-neutral UMA conveyor widening.
        let target_room = idle_8 + (idle_16 - idle_8) / 2;
        let tight_uma_bytes = m8_bytes.saturating_sub(slack_8).saturating_add(target_room);
        let tight_uma_budget = super::MemoryBudget::fixed(tight_uma_bytes, None);
        let (planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &tight_uma_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let bank = planned.draft().load().expert_bank().unwrap();
        // Lane C boundary: steps down below pass=16 while holding pass >= 8.
        assert!(
            bank.pass >= pass8 && bank.pass < pass16,
            "tight UMA boundary must settle pass in [8, 16), got {:?}",
            bank.pass,
        );
        // Lane B capacity-neutral conveyor: verify widening never inflates
        // allocation bytes beyond the settled budget and preserves slots.
        let settled_bytes = planned
            .charge()
            .store_demands(&topology, planned.draft().device().executor())
            .unwrap()
            .allocation_bytes();
        assert!(
            settled_bytes <= tight_uma_bytes,
            "settled UMA bytes ({settled_bytes}) must stay within budget ({tight_uma_bytes})",
        );
        assert!(
            bank.conveyor_records() >= (2 * bank.round_records()).min(bank.window_slots()),
            "conveyor_records ({}) must be at least base conveyor",
            bank.conveyor_records(),
        );
        assert!(
            bank.conveyor_records() <= bank.window_slots(),
            "conveyor_records ({}) must stay within window_slots ({})",
            bank.conveyor_records(),
            bank.window_slots(),
        );
        // Verify Request-2 stability: re-charging the settled draft at its
        // settled slots produces identical per-store bytes.
        let recharged = planned.draft().memory_charge(&definition).unwrap();
        let recharged_bytes = recharged
            .store_demands(&topology, planned.draft().device().executor())
            .unwrap()
            .allocation_bytes();
        assert_eq!(settled_bytes, recharged_bytes, "Request-2 recharge must match settled per-store bytes");
    }

    /// `bank_decode_rows()` is bounded by actual decode concurrency
    /// (`conversations`, `max_selected_rows`, `max_drafting_slots`,
    /// `draft_rows`), never inflated to `VERIFY_ROWS = 16` by prefill
    /// `max_launch_slots = 512`.
    #[test]
    fn bank_decode_rows_uses_actual_decode_concurrency_not_prefill_launch_slots() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 64,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let mut limits = LIMITS;
        limits.max_launch_slots = 512;
        limits.max_launch_rows = 512;
        assert_eq!(limits.conversations.get(), 1);

        let mut draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();
        assert_eq!(draft.bank_decode_rows(), 1, "conversations=1 plain decode must size bank for 1 row, not VERIFY_ROWS");

        draft.policy.method = PlannedMethod::DFlash {
            proposals: 3,
            widths: crate::planning::DraftWidths::Adaptive,
        };
        assert_eq!(draft.bank_decode_rows(), 4, "conversations=1 proposals=3 must size bank for 4 rows, not VERIFY_ROWS");

        draft.policy.limits.conversations = NonZeroUsize::new(4).unwrap();
        draft.policy.method = PlannedMethod::Plain;
        assert_eq!(draft.bank_decode_rows(), 4, "conversations=4 plain decode must size bank for 4 rows");

        draft.policy.method = PlannedMethod::DFlash {
            proposals: 3,
            widths: crate::planning::DraftWidths::Adaptive,
        };
        assert_eq!(draft.bank_decode_rows(), 16, "conversations=4 proposals=3 reaches VERIFY_ROWS=16");
    }

    /// `PlanPrices::of_bank` passes `bank.decode_rows()` as the single source
    /// of truth so `BankPrices::paths` prices `ahead` for actual decode width
    /// rather than `VERIFY_ROWS = 16`.
    #[test]
    fn plan_prices_of_bank_uses_bank_decode_rows() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(seismic::fixtures::recorded::m4_pro(), BackendName::Metal, 0, seismic::GraphCost::None);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 16,
            experts: 128,
            selected: 6,
            hidden: 2048,
            intermediate: 1024,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let prices = synthetic();
        let Priced::Measured(plan_prices) = &prices else {
            panic!("synthetic prices must be measured");
        };

        let c1 = draft.bank_ceiling_at(1, &definition, bound, Some(&prices)).unwrap().unwrap();
        let c16 = draft.bank_ceiling_at(16, &definition, bound, Some(&prices)).unwrap().unwrap();
        assert_eq!(c1.whole.bank().decode_rows(), 1);
        assert_eq!(c16.whole.bank().decode_rows(), 16);

        let Priced::Measured(bp1) = plan_prices.of_bank(&c1.whole, &definition).unwrap() else {
            panic!("bank prices for decode_rows=1 must be measured");
        };
        let Priced::Measured(bp16) = plan_prices.of_bank(&c16.whole, &definition).unwrap() else {
            panic!("bank prices for decode_rows=16 must be measured");
        };

        let held = magnitude_cost_model::HeldSlots::bank(16);
        let least_move = c1.whole.bank().least_move_bytes().unwrap();
        let saturation_bytes = seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
        let p1 = bp1.paths(least_move, &held, saturation_bytes).unwrap();
        let p16 = bp16.paths(least_move, &held, saturation_bytes).unwrap();
        assert!(
            p1.ahead < p16.ahead,
            "decode_rows=1 ahead ({}) must be strictly smaller than decode_rows=16 ahead ({})",
            p1.ahead,
            p16.ahead,
        );
    }

    /// Mixed-quant two-group MoE (two 128-expert groups): unpriced default ties
    /// co-advance (`max_slots == 128`), while measured prices break the tie
    /// (`max_slots == 256`). Covers:
    /// 1) Whole admission at `(256, 256)` (`WholeForm::Bank`, 128/128 per group);
    /// 2) Partial settlement under tight live room still retains `ceiling == 256`
    ///    (never capped at stale `128`) and supports `banked_as` / window ladder;
    /// 3) Post-import `import_slots`, shrink, and regrow reach `256` (`128/128`);
    /// 4) Re-planning a tied whole banked draft under untied prices reaches `256`.
    #[test]
    fn measured_residency_untie_preserves_whole_and_partial_growth_range() {
        use crate::experts::derived::import_slots;
        use crate::memory::ClaimDemand;
        use crate::memory::ledger::{DeviceLedgers, Ledgers, LoadShape};
        use crate::memory::supply::Reading;
        use crate::planning::fixtures::{LIMITS, RoutedShape, mixed_quant_moe_fixture_manifest, routed_fixture_definition};
        use std::sync::Arc;

        let (_, _, device) = rtx3090(64 << 30);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 128,
            selected: 4,
            hidden: 1024,
            intermediate: 1024,
        });
        let manifest = mixed_quant_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let prices = synthetic();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);

        // Verify setup: default tied residency has max_slots == 128 while
        // measured synthetic prices untie the Q4_0 vs Q8_0 groups (`max_slots == 256`).
        let unpriced = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        assert_eq!(unpriced.whole.bank().groups().len(), 2);
        assert_eq!(unpriced.whole.bank().max_slots(), 128);

        let repriced = draft.bank_ceiling(&definition, bound, Some(&prices)).unwrap().unwrap();
        assert_eq!(repriced.whole.bank().max_slots(), 256, "measured prices must untie the two 128-expert groups");
        assert_eq!(repriced.ceiling, 256, "device ceiling must reach new max_slots == 256, not stale 128");
        assert!(repriced.whole.bank().whole_at(repriced.ceiling));

        // 1. Ample headroom: `with_held_experts` places WholeForm::Bank at 256/256
        //    (`128/128` VRAM experts per group, `resident == true`).
        let whole_bytes = repriced.whole.allocation_bytes(&definition).unwrap();
        let ample_budget = super::MemoryBudget::fixed(whole_bytes + (4 << 30), None);
        let (whole_planned, ()) = draft
            .with_held_experts(&definition, bound, &prices, &ample_budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap();
        let whole_bank = whole_planned.draft().load().expert_bank().unwrap();
        assert_eq!((whole_bank.slots, whole_bank.ceiling), (256, 256));
        assert!(whole_bank.whole() && whole_bank.resident);
        for layer in whole_bank.layers() {
            assert_eq!(whole_bank.layer_vram_slots(layer, whole_bank.slots), 128);
        }

        // 2. Tighter live room (between floor and whole): settles partial `slots < 256`
        //    with full structural ceiling `ceiling == 256` (`reaches_whole() == true`).
        let floor_slots = repriced.whole.bank().floor();
        let floor_bytes = repriced
            .whole
            .resized(floor_slots, 256, PassLaunches::FLOOR)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let tight_budget = super::MemoryBudget::fixed(floor_bytes + (whole_bytes - floor_bytes) / 2, None);
        let (partial_planned, ()) = draft
            .with_held_experts(&definition, bound, &prices, &tight_budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap();
        let partial_bank = partial_planned.draft().load().expert_bank().unwrap();
        assert!(partial_bank.slots < 256, "tight budget starts partial: {}", partial_bank.slots);
        assert_eq!(partial_bank.ceiling, 256, "partial bank must keep ceiling == 256, not stale 128");
        assert!(partial_bank.reaches_whole());
        assert!(!partial_bank.resident);

        // `banked_as` with an untied 256-slot bank works across smaller windows.
        let smaller_win = repriced.whole.bank().round_records();
        let rewindowed = repriced.whole.load().clone().banked_as(&definition, repriced.whole.bank(), smaller_win).unwrap();
        assert_eq!(rewindowed.expert_bank().unwrap().max_slots(), 256);

        // 3. Constrained startup -> full headroom `import_slots`, shrink, and regrow
        //    all reach `256` (`128/128` per group).
        let load_shape = Arc::new(LoadShape { stores: Vec::new() });
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let host = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let room = 32u64 << 30;
        let shrunk_slots = partial_bank.floor() + 8;
        let shrunk_room = partial_bank.resident_charge(shrunk_slots).unwrap();

        let (full_ledgers, full_reading) =
            DeviceLedgers::open_in(&Ledgers::new(), &host, load_shape.clone())
                .read_scripted(Reading::device(room, room, crate::domain::fixtures::NO_LAG));
        let full_estimate = full_reading.room_after(&full_ledgers);
        let grown = import_slots(&full_estimate, &full_ledgers, &host, partial_bank, ClaimDemand::default());
        assert_eq!(grown, 256, "import_slots with full headroom must grow all the way to 256");
        for layer in partial_bank.layers() {
            assert_eq!(partial_bank.layer_vram_slots(layer, grown), 128);
        }
        let (shrunk_ledgers, shrunk_reading) =
            DeviceLedgers::open_in(&Ledgers::new(), &host, load_shape.clone())
                .read_scripted(Reading::device(room, shrunk_room, crate::domain::fixtures::NO_LAG));
        let shrunk_estimate = shrunk_reading.room_after(&shrunk_ledgers);
        let shrunk = import_slots(&shrunk_estimate, &shrunk_ledgers, &host, partial_bank, ClaimDemand::default());
        assert!(shrunk < 256 && shrunk >= partial_bank.floor(), "shrunk slots {shrunk} < 256");
        let regrown = import_slots(&full_estimate, &full_ledgers, &host, partial_bank, ClaimDemand::default());
        assert_eq!(regrown, 256, "regrow after KV pressure must reach 256 again");

        // 4. Re-planning an already-banked tied whole draft (`max=128, ceiling=128, reaches_whole`)
        //    under untied measured prices must not let stale `prior_ceiling = 128` cap it.
        let tied_draft = unpriced.whole.resized(128, 128, PassLaunches::FLOOR).unwrap();
        assert!(tied_draft.bank().reaches_whole());
        let replanned = tied_draft.bank_ceiling(&definition, bound, Some(&prices)).unwrap().unwrap();
        assert_eq!(replanned.ceiling, 256, "re-planning a tied whole bank must reach untied max_slots == 256");
    }

    /// Regression for issue #156: on a discrete GPU with tight host RAM,
    /// raising `host_budget.available` must NEVER cause `with_paths` /
    /// `settle_bank` to pick a larger `pass` that eats VRAM slots, inflates
    /// `ahead` (host-tier landing reserve), and aborts Iteration 2 with an
    /// inflated `HostStaging` shortfall.
    ///
    /// Covers BOTH:
    /// 1) Layer 1 (`settle_bank` projected-paths host gate): increasing host
    ///    budget from `host_lo` to `host_mid` (above a larger pass's stale
    ///    Iteration-1 host demand, below its settled-paths host demand) still
    ///    succeeds cleanly instead of aborting with an inflated `required`.
    /// 2) Layer 2 (`with_paths` pass backoff loop): even when `confirm`
    ///    shrinks VRAM slots at a larger `pass`, inflating `next` paths past
    ///    `host_budget.available`, `with_paths` steps down `places`, resets
    ///    tainted paths, and settles at a smaller `pass`.
    #[test]
    fn discrete_gpu_tight_host_ram_backs_off_pass_instead_of_inflating_shortfall() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (topology, _, device) = rtx3090(64 << 30);
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 16,
            experts: 128,
            selected: 6,
            hidden: 2048,
            intermediate: 1024,
        });
        definition.decoder.context_limit = 8192;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let prices = synthetic();
        let Priced::Measured(plan_prices) = &prices else {
            panic!("synthetic prices must be measured");
        };
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let BankCeiling { whole, ceiling, places } = draft
            .bank_ceiling(&definition, bound, Some(&prices))
            .unwrap()
            .unwrap();
        assert!(places.get() >= 16, "8192 context should expose pass ladder >= 16");
        let Priced::Measured(bank_prices) = plan_prices.of_bank(&whole, &definition).unwrap() else {
            panic!("bank prices must be measured");
        };

        // Pick a discrete VRAM budget where a large pass (`pass = 16`) fits
        // in VRAM with FEWER bank slots than `pass = 1`, driving a strictly
        // larger `ahead` (and therefore strictly larger host landing reserve).
        let floor_slots = whole.bank().floor();
        let pass16 = PassLaunches::new(NonZeroUsize::new(16).unwrap());
        let mandatory_1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let structure = crate::assessment::StructuralCharge::of(&definition, &mandatory_1).unwrap();
        let mandatory_16 = whole.resized(floor_slots, ceiling, pass16).unwrap();
        let structure_16 = structure.at_pass(&definition, &mandatory_16).unwrap();
        let charge_16 = structure_16.charge(&definition, &mandatory_16).unwrap();
        let mirrors = seismic::mirrors_upload_to_device(&topology, mandatory_16.device().executor());
        let idle_16 = structure_16
            .idle_class_demand(
                pass16,
                mandatory_16.policy().limits(),
                mandatory_16.load(),
                mirrors,
                mandatory_16.device().graph_cost(),
            )
            .unwrap();
        let demands_16 = charge_16
            .store_demands(&topology, mandatory_16.device().executor())
            .unwrap();
        let idle_demands_16 = crate::StoreDemands::from_claim_demand(
            &topology,
            mandatory_16.device().executor(),
            idle_16,
        )
        .unwrap();
        let slack_16 = charge_16
            .bank_growth_slack(&topology, mandatory_16.device().executor())
            .unwrap();
        // Device VRAM just enough for pass=16's mandatory + idle_class (so
        // pass=16 lands near floor slots, while pass=1 keeps more VRAM slots).
        let vram_budget = demands_16.allocation_bytes() + idle_demands_16.allocation_bytes() + (16 << 20);

        // First settle with generous host RAM to observe the large-pass vs
        // floor-pass settled host demands.
        let ample_budget = super::MemoryBudget::fixed(vram_budget, Some(64 << 30));
        let (large_plan, ()) = draft
            .with_held_experts(&definition, bound, &prices, &ample_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .expect("ample host RAM settles cleanly");
        let large_bank = large_plan.draft().bank();
        let large_host_req = large_plan
            .charge()
            .store_demands(&topology, large_plan.draft().device().executor())
            .unwrap()
            .host_store_bytes()
            .unwrap();
        assert!(
            large_bank.pass > PassLaunches::FLOOR,
            "ample host RAM should choose pass > 1, got {:?}",
            large_bank.pass
        );

        // Also settle with `places` forced to FLOOR (by setting a tight host
        // cap around floor's requirement, or measuring `pass = 1` directly).
        let floor_only_budget = super::MemoryBudget::fixed(vram_budget, Some(64 << 30));
        let floor_ceiling = BankCeiling { whole: whole.clone(), ceiling, places: PassLaunches::FLOOR };
        let mut floor_held = HeldCharges::<AssessmentMemoryCharge>::default();
        let (_, floor_settled) = draft
            .with_paths(
                floor_ceiling,
                bound,
                &definition,
                &prices,
                &mut floor_held,
                &floor_only_budget,
                &mut |_, _| Ok::<_, PlanError>(Ok(())),
            )
            .unwrap()
            .unwrap();
        let (floor_draft, floor_charge, ()) = floor_settled.expect("floor pass settles");
        let floor_host_req = floor_charge
            .store_demands(&topology, floor_draft.device().executor())
            .unwrap()
            .host_store_bytes()
            .unwrap();
        let floor_slots_settled = floor_draft.bank().slots;
        assert!(
            floor_slots_settled >= large_bank.slots,
            "pass=1 ({floor_slots_settled} slots) must leave at least as many VRAM slots as {:?} ({} slots)",
            large_bank.pass,
            large_bank.slots,
        );

        // When a larger pass shrinks VRAM slots (raising settled `ahead` and
        // therefore host demand), verify that a tight host budget strictly
        // between `floor_host_req` and `large_host_req` settles cleanly at a
        // smaller pass instead of failing. When reclaimable `IdleClass` keeps
        // decode VRAM slots equal across passes, host demand does not inflate
        // and a budget at `floor_host_req` settles cleanly without shortfall.
        if large_host_req > floor_host_req {
            let tight_host = floor_host_req + (large_host_req - floor_host_req) / 2;
            let stale_host_16 = demands_16.host_store_bytes().unwrap()
                + idle_demands_16.host_store_bytes().unwrap();
            let tight_budget = super::MemoryBudget::fixed(vram_budget, Some(tight_host));
            let (settled, ()) = draft
                .with_held_experts(&definition, bound, &prices, &tight_budget, |_, _| {
                    Ok::<_, PlanError>(Ok(()))
                })
                .unwrap()
                .unwrap_or_else(|no| {
                    panic!(
                        "tight host budget ({tight_host}, stale pass=16={stale_host_16}, floor={floor_host_req}, large={large_host_req}) must settle at smaller pass instead of failing: {no:?}"
                    )
                });
            let settled_host = settled
                .charge()
                .store_demands(&topology, settled.draft().device().executor())
                .unwrap()
                .host_store_bytes()
                .unwrap();
            assert!(
                settled_host <= tight_host,
                "settled host demand {settled_host} must fit budget {tight_host}"
            );
            let ahead_inflated =
                large_bank.paths.records().ahead > floor_draft.bank().paths.records().ahead;
            if ahead_inflated {
                assert!(
                    settled.draft().bank().pass < large_bank.pass,
                    "when ahead inflated, must back off below {:?}, got {:?}",
                    large_bank.pass,
                    settled.draft().bank().pass,
                );
            } else {
                assert!(
                    settled.draft().bank().pass < large_bank.pass
                        || settled.draft().bank().conveyor_records() < large_bank.conveyor_records(),
                    "must either back off pass ({:?} vs {:?}) or adapt optional discrete conveyor ({} vs {}) to fit {tight_host}",
                    settled.draft().bank().pass,
                    large_bank.pass,
                    settled.draft().bank().conveyor_records(),
                    large_bank.conveyor_records(),
                );
            }
        } else {
            let tight_budget = super::MemoryBudget::fixed(vram_budget, Some(floor_host_req));
            let (settled, ()) = draft
                .with_held_experts(&definition, bound, &prices, &tight_budget, |_, _| {
                    Ok::<_, PlanError>(Ok(()))
                })
                .unwrap()
                .unwrap_or_else(|no| {
                    panic!(
                        "tight host budget ({floor_host_req}) must settle cleanly without shortfall: {no:?}"
                    )
                });
            let settled_host = settled
                .charge()
                .store_demands(&topology, settled.draft().device().executor())
                .unwrap()
                .host_store_bytes()
                .unwrap();
            assert!(
                settled_host <= floor_host_req,
                "settled host demand {settled_host} must fit budget {floor_host_req}"
            );
        }

        // Layer 2 test: even when VRAM budget is ample enough that
        // `settle_bank` initially thinks `pass > 1` keeps many slots, simulate
        // `confirm` shrinking VRAM slots on `pass > 1` so `next` paths inflate
        // `ahead` past `host_budget.available`. `with_paths` must back off
        // `places` cleanly to `PassLaunches::FLOOR` instead of aborting.
        let wide_vram = demands_16.allocation_bytes() + idle_demands_16.allocation_bytes() + (4 << 30) - slack_16.min(4 << 30);
        let floor_paths_high_slots = bank_paths(&bank_prices, whole.bank(), ceiling).unwrap();
        let floor_paths_low_slots = bank_paths(&bank_prices, whole.bank(), floor_slots).unwrap();
        assert!(
            floor_paths_low_slots.records().ahead > floor_paths_high_slots.records().ahead,
            "floor slots ({floor_slots}) must produce larger ahead ({}) than ceiling slots ({ceiling}, {})",
            floor_paths_low_slots.records().ahead,
            floor_paths_high_slots.records().ahead,
        );
        let host_at_high_slots = host_bytes_for_paths(
            whole.bank(),
            &topology,
            whole.device().executor(),
            floor_paths_high_slots,
        )
        .unwrap();
        let host_at_low_slots = host_bytes_for_paths(
            whole.bank(),
            &topology,
            whole.device().executor(),
            floor_paths_low_slots,
        )
        .unwrap();
        assert!(
            host_at_low_slots > host_at_high_slots,
            "low-slot paths must demand more host RAM ({host_at_low_slots}) than high-slot paths ({host_at_high_slots})"
        );
        // Set host budget strictly between high-slot mandatory host demand and
        // low-slot mandatory host demand (excluding optional post-settlement
        // conveyor widening into 64 GiB spare host RAM), and make `confirm`
        // force any `pass > 1` down to floor slots while accepting `pass == 1`
        // at high slots.
        let mandatory_1_host = structure
            .charge(&definition, &mandatory_1)
            .unwrap()
            .store_demands(&topology, mandatory_1.device().executor())
            .unwrap()
            .host_store_bytes()
            .unwrap();
        let base_host_overhead = mandatory_1_host.saturating_sub(
            host_bytes_for_paths(
                mandatory_1.bank(),
                &topology,
                mandatory_1.device().executor(),
                mandatory_1.bank().paths,
            )
            .unwrap(),
        );
        let layer2_host_budget = base_host_overhead + host_at_high_slots + (host_at_low_slots - host_at_high_slots) / 2;
        let layer2_budget = super::MemoryBudget::fixed(wide_vram, Some(layer2_host_budget));
        let mut saw_large_pass_confirm = false;
        let (backed_off, ()) = draft
            .with_held_experts(&definition, bound, &prices, &layer2_budget, |candidate, _| {
                if candidate.bank().pass > PassLaunches::FLOOR && candidate.bank().slots > candidate.bank().floor() {
                    saw_large_pass_confirm = true;
                    let excess = candidate
                        .bank()
                        .resident_charge(candidate.bank().slots)
                        .unwrap()
                        .saturating_sub(
                            candidate
                                .bank()
                                .resident_charge(candidate.bank().floor())
                                .unwrap(),
                        );
                    return Ok::<_, PlanError>(Err(NonZeroU64::new(excess.max(1)).unwrap()));
                }
                Ok(Ok(()))
            })
            .unwrap()
            .expect("with_paths must back off pass cleanly when confirm shrinks slots and inflates host paths");
        assert!(saw_large_pass_confirm, "test must exercise confirm shrinking slots on pass > 1");
        assert_eq!(
            backed_off.draft().bank().pass,
            PassLaunches::FLOOR,
            "with_paths must back off to FLOOR pass after confirm-induced host path shortfall"
        );
        let backed_off_host = backed_off
            .charge()
            .store_demands(&topology, backed_off.draft().device().executor())
            .unwrap()
            .host_store_bytes()
            .unwrap();
        assert!(
            backed_off_host <= layer2_host_budget,
            "backed-off host demand {backed_off_host} must fit budget {layer2_host_budget}"
        );
    }

    #[test]
    fn streamed_bank_elides_draft_shortlist_when_displaced_residency_outweighs_readout_speedup() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, routed_fixture_definition, with_mtp_head};

        // Build a routed MoE fixture on unified-memory Apple Silicon (M4 Pro,
        // no separate host RAM tier so evicted bank slots miss to SSD) with a
        // large vocabulary (`65_536`) and an MTP head sharing `Target::Output`
        // so `plan_head_shortlist` plans a `DraftOutput` shortlist weight.
        let (_, _, device) = recorded(
            seismic::fixtures::recorded::m4_pro(),
            BackendName::Metal,
            0,
            seismic::GraphCost::None,
        );
        let mut definition = with_mtp_head(routed_fixture_definition(RoutedShape {
            layers: 32,
            experts: 128,
            selected: 32,
            hidden: 1024,
            intermediate: 128,
        }));
        let vocab = 65_536u64;
        let hidden = definition.decoder.hidden;
        definition.decoder.vocabulary = vocab;
        definition.decoder.entry.embedding.shape = vec![vocab, hidden];
        definition.decoder.exit.output.shape = vec![vocab, hidden];
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Mtp {
                greedy_proposals: 3,
                sampled_proposals: 3,
                widths: crate::DraftWidths::Adaptive,
            },
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        assert!(
            draft.load().has_draft_shortlist(),
            "fixture must plan a DraftOutput shortlist by default"
        );
        let prices = synthetic();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let ceiling = draft.bank_ceiling(&definition, bound, Some(&prices)).unwrap().unwrap();
        let whole_bytes = ceiling.whole.allocation_bytes(&definition).unwrap();

        // 1. Whole-resident bank (ample budget): `DraftOutput` displaces zero
        //    bank slots, so it must stay enabled.
        let ample_budget = super::MemoryBudget::fixed(whole_bytes + (4 << 30), None);
        let (whole_planned, ()) = draft
            .with_held_experts(&definition, bound, &prices, &ample_budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap();
        assert!(
            whole_planned.draft().load().has_draft_shortlist(),
            "whole-resident bank must retain DraftOutput shortlist"
        );

        // 2. Streamed bank (tight budget): displaced bank residency costs more
        //    miss time per decode step than `DraftOutput` saves on DRAM readout,
        //    so `settle_bank` must elide `DraftOutput` to return its bytes to
        //    the streamed expert bank.
        let floor_slots = ceiling.whole.bank().floor();
        let floor_bytes = ceiling
            .whole
            .resized(floor_slots, ceiling.ceiling, PassLaunches::FLOOR)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let tight_budget = super::MemoryBudget::fixed(floor_bytes + (whole_bytes - floor_bytes) / 2, None);
        let (streamed_planned, ()) = draft
            .with_held_experts(&definition, bound, &prices, &tight_budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap();
        let streamed_bank = streamed_planned.draft().load().expert_bank().unwrap();
        assert!(
            streamed_bank.slots < streamed_bank.max_slots(),
            "tight budget must settle a streamed bank"
        );
        assert!(
            !streamed_planned.draft().load().has_draft_shortlist(),
            "streamed bank must elide DraftOutput when displaced residency outweighs readout speedup"
        );
    }

    /// `StructuralCharge::at_pass` must recompute `host_process` and
    /// `device_process` (including `graph.binding_constant_allocations` and
    /// `budget.device_spare_budget`) through the exact same single-owner
    /// derivation as `StructuralCharge::of_for_budget` so `settle_bank_at`'s
    /// `mandatory_bytes == priced` invariant holds across every pass rung
    /// (including `BlockAttnRes` where per-place prefill buffers grow
    /// `binding_constant_allocations` with `pass`).
    #[test]
    fn structural_charge_at_pass_matches_of_for_budget_across_passes() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 8,
            experts: 64,
            selected: 4,
            hidden: 2048,
            intermediate: 1024,
        });
        definition.decoder.context_limit = 8192;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let BankCeiling { whole, ceiling, .. } = draft.bank_ceiling(&definition, bound, None).unwrap().unwrap();
        let floor_slots = whole.bank().floor();
        let mandatory_1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let pass10 = PassLaunches::new(NonZeroUsize::new(10).unwrap());
        let mandatory_10 = whole.resized(floor_slots, ceiling, pass10).unwrap();

        // Test under a tight live budget so `device_spare_budget` is active and
        // any stale `device_process` / `host_process` in `at_pass` diverges.
        let floor_alloc = mandatory_1.allocation_bytes(&definition).unwrap();
        let tight_budget = super::MemoryBudget::fixed(floor_alloc + (128 << 20), Some(32 << 30));
        let structure_1 = crate::assessment::StructuralCharge::of_for_budget(&definition, &mandatory_1, &tight_budget).unwrap();
        let via_at_pass = structure_1
            .at_pass(&definition, &mandatory_10)
            .unwrap()
            .charge(&definition, &mandatory_10)
            .unwrap();
        let via_fresh = crate::assessment::StructuralCharge::of_for_budget(&definition, &mandatory_10, &tight_budget)
            .unwrap()
            .charge(&definition, &mandatory_10)
            .unwrap();

        assert_eq!(via_at_pass.bounds.host_process, via_fresh.bounds.host_process);
        assert_eq!(via_at_pass.bounds.device_process, via_fresh.bounds.device_process);
        assert_eq!(
            via_at_pass.binding_constant_allocations,
            via_fresh.binding_constant_allocations,
        );
        assert_eq!(
            via_at_pass.store_demands(&topology, mandatory_10.device().executor()).unwrap(),
            via_fresh.store_demands(&topology, mandatory_10.device().executor()).unwrap(),
        );
    }

    /// Because `shared_decode_stage_bytes_at` drops to zero when `whole_at(top)`
    /// is true while `resident_charge` is block-rounded, an admissible whole
    /// bank can cost `R` while partial slots on the final block plateau cost
    /// `R + S`. Both `Fixed` and `Priced` modes of `ceiling_of_under` must
    /// admit the whole bank for `room` in `[R, R + S)` and under hard bounds
    /// that admit whole (`R`) but not the staged floor (`R + S`), matching
    /// direct pricing.
    #[test]
    fn ceiling_of_under_admits_unstaged_whole_bank_before_staged_partial_and_floor() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let prices = synthetic();
        let direct_price = |whole: &ExecutionPlanDraft,
                            def: &ModelDefinition,
                            slots: u64,
                            priced: Option<&Priced<crate::planning::PlanPrices>>|
         -> CeilingPrice {
            let paths = match priced {
                Some(Priced::Measured(p)) => {
                    let bp = crate::planning::prices::measured(p.of_bank(whole, def).unwrap()).unwrap();
                    bank_paths(&bp, whole.bank(), slots).unwrap()
                }
                _ => whole.bank().paths,
            };
            let load = (*whole.load)
                .clone()
                .with_bank_paths(paths)
                .unwrap()
                .with_bank_slots(slots, slots)
                .unwrap();
            let split_host = matches!(whole.device.host, Some(HostTier::Linked));
            CeilingPrice {
                device: device_weight_bytes(&load, split_host).unwrap(),
                total: weight_bytes(&load).unwrap(),
            }
        };

        // 1. Final block plateau: partial penultimate (`experts - 1`) costs `R + S`
        //    while whole (`experts`) costs `R < R + S` (4 layers × 128 experts =
        //    512 granules keeps 508 and 512 on the exact same final CUDA VMM block
        //    across fused/gate_up/down pools under capacity-aware sizing).
        let mut def = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 128,
            selected: 4,
            hidden: 2048,
            intermediate: 1024,
        });
        def.decoder.context_limit = 8192;
        let manifest = gemma_moe_fixture_manifest(&def);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &def,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let BankCeiling { whole, ceiling, .. } = draft.bank_ceiling(&def, HeldBound::room(capacity), None).unwrap().unwrap();
        let experts = whole.bank().max_slots();
        assert_eq!(ceiling, experts);
        assert!(whole.bank().shared_decode_stage_bytes_at(false).unwrap() > 0);

        for mode_prices in [None, Some(&prices)] {
            let whole_price = direct_price(&whole, &def, experts, mode_prices);
            let penultimate_price = direct_price(&whole, &def, experts - 1, mode_prices);
            assert!(
                whole_price.device < penultimate_price.device && whole_price.total < penultimate_price.total,
                "expected final block plateau: whole ({whole_price:?}) < penultimate ({penultimate_price:?})"
            );
            for room in [
                whole_price.device,
                whole_price.device + (penultimate_price.device - whole_price.device) / 2,
            ] {
                for bound in [
                    HeldBound::room(room),
                    HeldBound::of(Some(WeightBound::Room(room)), capacity),
                ] {
                    let found = draft.bank_ceiling(&def, bound, mode_prices).unwrap().unwrap();
                    assert_eq!(found.ceiling, experts, "bound={bound:?} in [R, R+S) must admit whole bank");
                    assert_eq!(device_weight_bytes(&found.whole.load, true).unwrap(), whole_price.device);
                    assert!(whole_price.device <= room);
                }
            }
            for cap in [
                whole_price.total,
                whole_price.total + (penultimate_price.total - whole_price.total) / 2,
            ] {
                let bound = HeldBound::of(Some(WeightBound::Cap(cap)), capacity);
                let found = draft.bank_ceiling(&def, bound, mode_prices).unwrap().unwrap();
                assert_eq!(found.ceiling, experts, "cap={cap} in [R, R+S) must admit whole bank");
                assert_eq!(weight_bytes(&found.whole.load).unwrap(), whole_price.total);
                assert!(whole_price.total <= cap);
            }
            let below = draft
                .bank_ceiling(&def, HeldBound::room(whole_price.device - 1), mode_prices)
                .unwrap()
                .unwrap();
            assert!(below.ceiling < experts, "room below R cannot admit whole bank");
            assert!(
                direct_price(&whole, &def, below.ceiling, mode_prices).device <= whole_price.device - 1,
                "partial ceiling must fit below R"
            );
        }

        // 2. Hard bound on staged floor: `floor < top`, `whole_at_top == true`,
        //    and staged floor (`R + S`) exceeds unstaged whole (`R`). Both
        //    `Fixed` (`binary_partial = true`) and `Priced` (`binary_partial = false`)
        //    must evaluate `whole` before rejecting on staged floor.
        let r = 100u64 << 20;
        let s = 20u64 << 20;
        let floor = 4u64;
        let top = 8u64;
        let whole_paths = crate::planning::BankPaths::Unpriced;
        let partial_paths = crate::planning::BankPaths::Unpriced;
        let same = |bytes: u64| CeilingPrice { device: bytes, total: bytes };
        let price = |slots: u64| -> Result<(CeilingPrice, crate::planning::BankPaths), PlanError> {
            if slots == top {
                Ok((same(r), whole_paths))
            } else {
                Ok((same(r + s), partial_paths))
            }
        };
        for binary_partial in [true, false] {
            let limit_bytes = r + s / 2;
            // Hard bound in [R, R + S) with ample room: admits whole (top).
            for limit in [WeightBound::Cap(limit_bytes), WeightBound::Room(limit_bytes)] {
                let bound = HeldBound::of(Some(limit), r + 2 * s);
                let (c, found_price, _) =
                    resolve_ceiling(floor, top, true, bound, binary_partial, price)
                        .unwrap()
                        .unwrap();
                assert_eq!(
                    (c, found_price.device),
                    (top, r),
                    "hard bound {limit} admitting whole must not reject on staged floor"
                );
            }
            // Device room below whole while hard cap admits whole (but not staged floor).
            let cap_only = HeldBound::of(Some(WeightBound::Cap(limit_bytes)), r - 1);
            let (c, found_price, _) =
                resolve_ceiling(floor, top, true, cap_only, binary_partial, price)
                    .unwrap()
                    .unwrap();
            assert_eq!((c, found_price.total), (top, r));
            // Hard bound below both whole and floor reports the true minimum (`R`).
            let too_small = HeldBound::of(Some(WeightBound::Cap(r - 1)), r + 2 * s);
            let err = resolve_ceiling(floor, top, true, too_small, binary_partial, price)
                .unwrap()
                .unwrap_err();
            assert!(
                matches!(err, NoBank::Bound { needed, .. } if needed == r),
                "expected NoBank::Bound with needed={r}, got {err:?}"
            );
        }

        // 3. Non-monotone `Priced` partial curve on a resident-charge plateau
        //    (e.g. path reserve decreases at higher slots so partial cost dips
        //    back under the bound: 100 / 110 / 98 under 105, and over-budget
        //    floor 110 / 98 under Cap(105)).
        {
            let line = magnitude_cost_model::ReadLine::new(9.2222412109375e-5, 1.425463706254959e-10).unwrap();
            let p = |reserve: u64| {
                crate::planning::BankPaths::Priced {
                    line,
                    records: magnitude_cost_model::PathRecords { ahead: 1, reserve },
                }
            };
            let curve = |slots: u64| -> Result<(CeilingPrice, crate::planning::BankPaths), PlanError> {
                Ok(match slots {
                    4 => (same(100), p(4)),
                    5 => (same(110), p(4)),
                    6 => (same(98), p(1)),
                    7 => (same(120), p(0)),
                    _ => unreachable!(),
                })
            };
            // Room 105: must pick highest feasible partial slot (6 @ 98), not break at 5 (110) -> 4.
            let room_105 = HeldBound::room(105);
            let (c, found_price, paths) =
                resolve_ceiling(4, 7, true, room_105, false, curve)
                    .unwrap()
                    .unwrap();
            assert_eq!((c, found_price.device, paths), (6, 98, p(1)));

            // Over-budget floor (4 @ 110, 5 @ 98) under hard Cap(105): must not
            // reject early on floor, must admit 5 @ 98.
            let dip_from_floor = |slots: u64| -> Result<(CeilingPrice, crate::planning::BankPaths), PlanError> {
                Ok(match slots {
                    4 => (same(110), p(4)),
                    5 => (same(98), p(1)),
                    6 => (same(120), p(0)),
                    _ => unreachable!(),
                })
            };
            let cap_105 = HeldBound::of(Some(WeightBound::Cap(105)), 200);
            let (c, found_price, paths) =
                resolve_ceiling(4, 6, true, cap_105, false, dip_from_floor)
                    .unwrap()
                    .unwrap();
            assert_eq!((c, found_price.total, paths), (5, 98, p(1)));

            // Soft-room semantics preserved when bound.limit is None and nothing fits room.
            let soft_90 = HeldBound::room(90);
            let (c, found_price, paths) =
                resolve_ceiling(4, 7, true, soft_90, false, curve)
                    .unwrap()
                    .unwrap();
            assert_eq!((c, found_price.device, paths), (4, 100, p(4)));

            // Hard bound below every partial and whole candidate reports the true minimum (98).
            let cap_90 = HeldBound::of(Some(WeightBound::Cap(90)), 200);
            let err = resolve_ceiling(4, 7, true, cap_90, false, curve)
                .unwrap()
                .unwrap_err();
            assert!(
                matches!(err, NoBank::Bound { needed: 98, .. }),
                "expected NoBank::Bound with needed=98, got {err:?}"
            );
        }
    }

    /// Issue #382 regression: on a split discrete GPU (`HostTier::Linked`),
    /// `target.shared` (Keys, Staging, Routing tables, etc.) lives in host RAM,
    /// not GPU VRAM. `ceiling_of_under` must compare `device_weight_bytes`
    /// against `HeldBound::room` / `WeightBound::Room` so host-RAM `shared`
    /// never steals VRAM slots from `bank.ceiling`, while `WeightBound::Cap`
    /// continues to bound total `weight_bytes` (device + host).
    #[test]
    fn ceiling_of_under_does_not_charge_linked_host_shared_against_device_vram() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        let (_, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut def = routed_fixture_definition(RoutedShape {
            layers: 8,
            experts: 64,
            selected: 4,
            hidden: 2048,
            intermediate: 1024,
        });
        def.decoder.context_limit = 65_536;
        let manifest = gemma_moe_fixture_manifest(&def);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &def,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let BankCeiling { whole, .. } = draft.bank_ceiling(&def, HeldBound::room(capacity), None).unwrap().unwrap();
        let target_slots = 32u64;
        let partial_load = (*whole.load)
            .clone()
            .with_bank_slots(target_slots, target_slots)
            .unwrap();
        let dev_bytes = device_weight_bytes(&partial_load, true).unwrap();
        let tot_bytes = weight_bytes(&partial_load).unwrap();
        assert!(
            tot_bytes > dev_bytes,
            "expected non-zero linked host-RAM shared/upload overhead: total={tot_bytes}, device={dev_bytes}"
        );

        // Room equal to exact device bytes at `target_slots` must admit at least `target_slots`
        // (previously `tot_bytes > dev_bytes` subtracted host-RAM shared bytes from VRAM room).
        let by_room = draft
            .bank_ceiling(&def, HeldBound::room(dev_bytes), None)
            .unwrap()
            .unwrap();
        assert!(
            by_room.ceiling >= target_slots,
            "HeldBound::room({dev_bytes}) stole host-RAM shared bytes from VRAM ceiling: got {} < {target_slots}",
            by_room.ceiling
        );
        let by_explicit_room = draft
            .bank_ceiling(&def, HeldBound::of(Some(WeightBound::Room(dev_bytes)), capacity), None)
            .unwrap()
            .unwrap();
        assert_eq!(by_explicit_room.ceiling, by_room.ceiling);

        // WeightBound::Cap(dev_bytes) bounds TOTAL weight bytes (device + host shared) so it
        // must remain strictly tighter than `target_slots` when `tot_bytes > dev_bytes`.
        let by_cap = draft
            .bank_ceiling(&def, HeldBound::of(Some(WeightBound::Cap(dev_bytes)), capacity), None)
            .unwrap();
        if let Ok(found) = by_cap {
            let cap_load = (*found.whole.load)
                .clone()
                .with_bank_slots(found.ceiling, found.ceiling)
                .unwrap();
            assert!(
                weight_bytes(&cap_load).unwrap() <= dev_bytes,
                "WeightBound::Cap must bound total weight bytes including host shared"
            );
        }
    }

    /// Issue #413 Bug #1 regression: on a discrete CUDA GPU whose structural
    /// capacity holds `device_weight_bytes(max_slots)` (so weight-only
    /// `bank_ceiling` returns `ceiling == max_slots`) while the irreducible
    /// short-context steady-state footprint (`weights + startup_state +
    /// prepared + graphs + process`) exceeds device capacity (reproducing the
    /// 16 GB RTX 4080 SUPER `15.51 GB <= 16.01 GB < 16.63 GB` geometry):
    /// 1. `settle_bank` must tighten `bank.ceiling < max_slots` so
    ///    `may_hold_homes()` is `false` and zero unused `RunStage::Resident`
    ///    graphs are sealed.
    /// 2. `BankLayout::vram_stage` (`vram_stage_half_bytes()`) must be
    ///    admitted within one slot (`slot_bytes()`) so 16K prefill uses CE DMA
    ///    H2D (`28.80 GB/s`) instead of falling back to 0 B SM-pull (`11.01 GB/s`).
    /// 3. Even when a model genuinely *can* hold homes at 0 KV / 0 `others`
    ///    (`may_hold_homes() == true`) while starting partial (`!whole()`),
    ///    `vram_stage` must still be admitted for streamed prefill (including
    ///    after `with_load_slots(0, host_slots)`), whereas a truly whole bank
    ///    (`whole() == true`) keeps `0 B` (`None`).
    #[test]
    fn settle_bank_tightens_unreachable_whole_ceiling_and_admits_vram_stage() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        use magnitude_cost_model::ReadLine;

        let (_, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut def = routed_fixture_definition(RoutedShape {
            layers: 8,
            experts: 64,
            selected: 4,
            hidden: 2048,
            intermediate: 1024,
        });
        def.decoder.context_limit = 65_536;
        let manifest = gemma_moe_fixture_manifest(&def);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &def,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        // Measured RTX 4080 SUPER WDDM link/VRAM geometry from Issue #413:
        // H2D = 28.80 GB/s, SM-pull = 11.01 GB/s, VRAM = 628.6 GB/s, stall = 6%.
        // Zero H2D latency so small synthetic fixture records saturate the link
        // cleanly without needing multi-MB real tensors.
        let mut figures = crate::assessment::synthetic::streamed_figures();
        figures.transfer = Some(ReadLine::new(0.0, 1.0 / 28.80e9).unwrap());
        figures.sm_pull_bulk = Some(ReadLine::new(0.0, 1.0 / 11.01e9).unwrap());
        figures.transfer_stall_share = Some(0.06);
        let costs = crate::assessment::synthetic::costs();
        let steps = costs.clone();
        let prices = Priced::Measured(crate::PlanPrices::new(
            costs,
            figures,
            Box::new(move |definition, banked| {
                let lp = crate::assessment::launch_prices(definition, &banked.held_whole(definition)?, banked, &steps)?;
                Ok(Box::new(move |rows, depth| {
                    let forms = lp.launch(rows, depth)?;
                    let resident = 10e-3 + f64::from(rows) * 100e-6 + f64::from(depth) * 10e-9;
                    Ok(magnitude_cost_model::FormSeconds {
                        resident,
                        streamed: resident + forms.streamed - forms.resident,
                    })
                }))
            }),
        ));

        let large_cap = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let BankCeiling { whole, ceiling: whole_max, .. } = draft
            .bank_ceiling(&def, HeldBound::room(large_cap), Some(&prices))
            .unwrap()
            .unwrap();
        assert!(whole.bank().whole_at(whole_max), "setup: uncapped ceiling reaches whole");
        let whole_device_weights = whole.load().device_weight_bytes(true).unwrap();

        // Compute the irreducible short-context steady-state bytes at whole (`whole_max`),
        // matching `tighten_reachable_ceiling`'s `PassLaunches::FLOOR` form (`direct_prefill_once`).
        let floor_direct = !whole.device.backend().graphs_update_in_flight();
        let floor_draft = whole
            .resized_with(
                whole.bank().floor(),
                whole_max,
                PassLaunches::FLOOR,
                floor_direct,
                1,
                false,
                false,
                &def,
            )
            .unwrap();
        let large_budget = super::MemoryBudget::fixed(large_cap, Some(64 << 30));
        let floor_charge = crate::assessment::StructuralCharge::of_for_budget(&def, &floor_draft, &large_budget)
            .unwrap()
            .charge(&def, &floor_draft)
            .unwrap();
        let whole_above = whole
            .bank()
            .resident_charge(whole_max)
            .unwrap()
            .saturating_sub(whole.bank().resident_charge(whole.bank().floor()).unwrap());
        let whole_min_steady = floor_charge
            .min_reachable_bank_steady_bytes(whole_above, draft.device().topology(), draft.device().executor())
            .unwrap();
        let floor_alloc = floor_charge
            .store_demands(draft.device().topology(), draft.device().executor())
            .unwrap()
            .allocation_bytes();
        assert!(
            whole_device_weights < whole_min_steady,
            "setup: non-weight fixed floor must make min_reachable_bank_steady_bytes ({whole_min_steady}) exceed device_weight_bytes ({whole_device_weights})"
        );
        // Ensure a boundary room strictly between `whole_device_weights` and
        // `whole_min_steady` (while still fitting mandatory floor + >= 32 slots).
        let boundary_room = whole_min_steady.saturating_sub(1);
        assert!(
            boundary_room >= whole_device_weights,
            "setup: boundary_room ({boundary_room}) must fit whole device weights ({whole_device_weights})"
        );
        assert!(
            boundary_room > floor_alloc,
            "setup: boundary_room ({boundary_room}) must exceed mandatory floor ({floor_alloc})"
        );

        // Confirm weight-only `bank_ceiling` falsely reports `whole_max` at `boundary_room`.
        let weight_only = draft
            .bank_ceiling(&def, HeldBound::room(boundary_room), Some(&prices))
            .unwrap()
            .unwrap();
        assert_eq!(
            weight_only.ceiling, whole_max,
            "setup: weight-only ceiling_of_under returns max_slots when device_weight_bytes <= room"
        );

        // Case 1: `@cobase2010` boundary geometry (`device_weight_bytes <= room < whole_min_steady`).
        // `settle_bank` must tighten `ceiling < max_slots`, clear `may_hold_homes()`,
        // omit unused `RunStage::Resident` graphs, and admit `vram_stage`.
        let boundary_budget = super::MemoryBudget::fixed(boundary_room, Some(64 << 30));
        let (settled, ()) = draft
            .with_held_experts(&def, HeldBound::room(boundary_room), &prices, &boundary_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap_or_else(|no| panic!("boundary streamed bank must settle: {no:?}"));
        let bank = settled.draft().load().expert_bank().expect("banked streamed plan");
        assert!(
            bank.ceiling < bank.max_slots(),
            "unreachable whole ceiling must be tightened below max_slots ({} < {})",
            bank.ceiling,
            bank.max_slots()
        );
        assert!(
            !bank.may_hold_homes(),
            "bank whose whole min-steady ({whole_min_steady}) exceeds room ({boundary_room}) must not claim may_hold_homes()"
        );
        assert!(
            bank.ceiling >= 32,
            "fixture must stay above tight-VRAM 32-slot floor (got ceiling={})",
            bank.ceiling
        );
        let sealed_resident = settled
            .draft()
            .load()
            .target
            .iter()
            .filter(|w| crate::operators::routed::streamed::resident_form(settled.draft().load(), w.role.scope))
            .count();
        assert_eq!(
            sealed_resident, 0,
            "unreachable whole bank must not seal unused RunStage::Resident graphs"
        );
        let opened = settled
            .draft()
            .load()
            .clone()
            .with_load_slots(bank.floor(), bank.host_slots)
            .unwrap();
        let opened_bank = opened.expert_bank().unwrap();
        let (stage_records, halves) = opened_bank
            .vram_stage_half_bytes()
            .unwrap()
            .expect("CE DMA H2D vram_stage must be admitted on 4080S boundary geometry");
        assert!(stage_records >= 1);
        let stage_bytes: u64 = halves.iter().map(|(_, &h)| 2 * h).sum();
        assert!(stage_bytes <= opened_bank.slot_bytes().unwrap());
        assert!(opened_bank.layout().unwrap().vram_stage.is_some());

        // Case 2: Genuinely elastic whole-capable bank (`bound.room` comfortably
        // holds `whole_min_steady`, while live `budget` only holds partial slots
        // due to desktop `others` or long-context KV): keeps `may_hold_homes() == true`
        // AND still admits `vram_stage` while streaming (`!whole()`).
        let half_slots = (whole_max / 2).max(bank.floor());
        let partial_extra = whole
            .bank()
            .resident_charge(half_slots)
            .unwrap()
            .saturating_sub(whole.bank().resident_charge(whole.bank().floor()).unwrap());
        let partial_budget = super::MemoryBudget::fixed(floor_alloc + partial_extra, Some(64 << 30));
        let (elastic, ()) = draft
            .with_held_experts(&def, HeldBound::room(large_cap), &prices, &partial_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap_or_else(|no| panic!("genuinely elastic bank must settle: {no:?}"));
        let elastic_bank = elastic.draft().load().expert_bank().expect("banked elastic plan");
        assert!(!elastic_bank.whole() && !elastic_bank.resident);
        assert!(
            elastic_bank.may_hold_homes(),
            "genuinely whole-capable elastic bank must keep may_hold_homes() == true"
        );
        let elastic_opened = elastic
            .draft()
            .load()
            .clone()
            .with_load_slots(elastic_bank.floor(), elastic_bank.host_slots)
            .unwrap();
        let elastic_opened_bank = elastic_opened.expert_bank().unwrap();
        assert!(
            elastic_opened_bank.vram_stage_half_bytes().unwrap().is_some(),
            "elastic streamed bank starting partial must still admit CE DMA H2D vram_stage"
        );
        assert!(elastic_opened_bank.layout().unwrap().vram_stage.is_some());

        // Case 3: Truly whole bank (`whole() == true && resident == true`) keeps 0 B vram_stage.
        let mut whole_bank = whole.bank().clone();
        whole_bank.prefill_stage = match &prices {
            Priced::Measured(p) => p.prefill_stage_rates(),
            _ => None,
        };
        assert!(whole_bank.whole() && whole_bank.resident);
        assert!(
            whole_bank.vram_stage_half_bytes().unwrap().is_none(),
            "whole-resident bank must keep 0 B vram_stage"
        );
        assert!(whole_bank.layout().unwrap().vram_stage.is_none());
    }

    /// Issue #671 regression: when `tighten_reachable_ceiling` lowers a partial
    /// CUDA bank's ceiling across the `vram_stage` threshold (`initial_ceiling
    /// >= 32` tightened to `effective_ceiling < 32`, with `initial_ceiling <
    /// max_slots` so `dropped_homes == false`):
    /// 1. Previously, `StructuralCharge::charge` keyed its cached load terms
    ///    only on `(bank.slots, bank.host_slots)` (ignoring `bank.ceiling`),
    ///    and `StructuralCharge::at_pass` hand-copied `self.prepared_components`
    ///    from the pre-tightened `FLOOR` structure — so every pass candidate
    ///    (`PassLaunches(8)`, `PassLaunches(16)`, ...) still charged
    ///    `vram_stage_bytes()` while `settle_bank_at` recomputed a fresh
    ///    `StructuralCharge::of_for_budget` with `vram_stage_bytes() == 0`,
    ///    panicking at `assert_eq!(mandatory_bytes, priced)` by exact
    ///    `vram_stage_bytes()`.
    /// 2. With `PreparedLoadKey` and single-owner `StructuralCharge::with_graph`
    ///    in `at_pass`, `settle_bank` settles cleanly at `pass > FLOOR` with
    ///    `assert_eq!(mandatory_bytes, priced)` intact, `charge` and `at_pass`
    ///    agree bit-for-bit with `of_for_budget`, and `HeldCharges` never
    ///    collides across `may_hold_homes` or `vram_stage_bytes` changes.
    #[test]
    fn settle_bank_tightens_ceiling_across_vram_stage_threshold_without_pricing_drift() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
        use magnitude_cost_model::ReadLine;

        let (_, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut def = routed_fixture_definition(RoutedShape {
            layers: 8,
            experts: 128,
            selected: 4,
            hidden: 2048,
            intermediate: 512,
        });
        def.decoder.context_limit = 8_192;
        let manifest = gemma_moe_fixture_manifest(&def);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &def,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let mut figures = crate::assessment::synthetic::streamed_figures();
        figures.transfer = Some(ReadLine::new(0.0, 1.0 / 28.80e9).unwrap());
        figures.sm_pull_bulk = Some(ReadLine::new(0.0, 1.0 / 11.01e9).unwrap());
        figures.transfer_stall_share = Some(0.06);
        let costs = crate::assessment::synthetic::costs();
        let steps = costs.clone();
        let prices = Priced::Measured(crate::PlanPrices::new(
            costs,
            figures,
            Box::new(move |definition, banked| {
                let lp = crate::assessment::launch_prices(definition, &banked.held_whole(definition)?, banked, &steps)?;
                Ok(Box::new(move |rows, depth| {
                    let forms = lp.launch(rows, depth)?;
                    let resident = 10e-3 + f64::from(rows) * 100e-6 + f64::from(depth) * 10e-9;
                    Ok(magnitude_cost_model::FormSeconds {
                        resident,
                        streamed: resident + forms.streamed - forms.resident,
                    })
                }))
            }),
        ));

        let large_cap = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let BankCeiling { whole, ceiling: whole_max, .. } = draft
            .bank_ceiling(&def, HeldBound::room(large_cap), Some(&prices))
            .unwrap()
            .unwrap();
        let mut whole_with_rates = whole.clone();
        whole_with_rates.bank_mut().prefill_stage = match &prices {
            Priced::Measured(p) => p.prefill_stage_rates(),
            _ => None,
        };
        let floor_slots = whole_with_rates.bank().floor();
        let high_ceiling = 40u64;
        let low_ceiling = 24u64;
        assert!(high_ceiling < whole_max && high_ceiling >= 32 && low_ceiling < 32 && low_ceiling > floor_slots);

        let floor_direct = !whole_with_rates.device.backend().graphs_update_in_flight();
        let floor_high = whole_with_rates
            .resized_with(
                floor_slots,
                high_ceiling,
                PassLaunches::FLOOR,
                floor_direct,
                1,
                false,
                false,
                &def,
            )
            .unwrap();
        let floor_low = whole_with_rates
            .resized_with(
                floor_slots,
                low_ceiling,
                PassLaunches::FLOOR,
                floor_direct,
                1,
                false,
                false,
                &def,
            )
            .unwrap();
        let stage_bytes = floor_high.bank().vram_stage_bytes().unwrap();
        assert!(stage_bytes > 0, "setup: ceiling={high_ceiling} >= 32 must admit vram_stage");
        assert_eq!(
            floor_low.bank().vram_stage_bytes().unwrap(),
            0,
            "setup: ceiling={low_ceiling} < 32 must omit vram_stage"
        );

        // Compute a room where weight-only `bank_ceiling` admits `>= 32` slots
        // (strictly below `max_slots`, so `dropped_homes == false`) while
        // `tighten_reachable_ceiling` lowers `effective_ceiling` below `32`
        // (dropping `vram_stage` from `stage_bytes` to `0`).
        let probe_budget = super::MemoryBudget::fixed(large_cap, Some(64 << 30));
        let floor_high_struct =
            crate::assessment::StructuralCharge::of_for_budget(&def, &floor_high, &probe_budget).unwrap();
        let floor_high_charge = floor_high_struct.charge(&def, &floor_high).unwrap();
        let topology = draft.device().topology();
        let executor = draft.device().executor();
        let floor_min_steady = floor_high_charge
            .min_reachable_bank_steady_bytes(0, topology, executor)
            .unwrap();
        let reserved = |s: u64| whole_with_rates.bank().resident_charge(s).unwrap();
        let target_slots = 26u64;
        assert!(target_slots < 32 && target_slots > floor_slots);
        let room = floor_min_steady + reserved(target_slots) - reserved(floor_slots);

        // Verify the exact precondition of PR #671:
        // weight-only `bank_ceiling` produces `32 <= initial_ceiling < max_slots`,
        // while `room` can only hold `< 32` reachable steady slots.
        let initial = draft
            .bank_ceiling(&def, HeldBound::room(room), Some(&prices))
            .unwrap()
            .unwrap();
        assert!(
            initial.ceiling >= 32 && initial.ceiling < whole_max,
            "setup: weight-only ceiling ({}) must lie in [32, max_slots={whole_max})",
            initial.ceiling
        );

        // Direct unit assertions on `StructuralCharge::charge` and `at_pass`:
        // calling them on a `ceiling < 32` draft from a `ceiling >= 32`
        // structure must match fresh `of_for_budget` bit-for-bit (0 B drift,
        // NOT stale `+stage_bytes`).
        let tight_budget = super::MemoryBudget::fixed(room, Some(64 << 30));
        let high_struct =
            crate::assessment::StructuralCharge::of_for_budget(&def, &floor_high, &tight_budget).unwrap();
        let reused_floor_low = high_struct.charge(&def, &floor_low).unwrap();
        let fresh_floor_low = crate::assessment::StructuralCharge::of_for_budget(&def, &floor_low, &tight_budget)
            .unwrap()
            .charge(&def, &floor_low)
            .unwrap();
        assert_eq!(
            reused_floor_low.store_demands(topology, executor).unwrap().allocation_bytes(),
            fresh_floor_low.store_demands(topology, executor).unwrap().allocation_bytes(),
            "StructuralCharge::charge must recompute when ceiling drops vram_stage"
        );
        assert_eq!(
            reused_floor_low.weight_demand, fresh_floor_low.weight_demand,
            "StructuralCharge::charge must drop vram_stage weight_demand when ceiling < 32"
        );

        let pass8_low = whole_with_rates
            .resized_with(
                floor_slots,
                low_ceiling,
                PassLaunches::new(std::num::NonZeroUsize::new(8).unwrap()),
                true,
                1,
                false,
                false,
                &def,
            )
            .unwrap();
        let via_at_pass = high_struct
            .at_pass(&def, &pass8_low)
            .unwrap()
            .charge(&def, &pass8_low)
            .unwrap();
        let via_of_for_budget =
            crate::assessment::StructuralCharge::of_for_budget(&def, &pass8_low, &tight_budget)
                .unwrap()
                .charge(&def, &pass8_low)
                .unwrap();
        assert_eq!(
            via_at_pass.store_demands(topology, executor).unwrap().allocation_bytes(),
            via_of_for_budget.store_demands(topology, executor).unwrap().allocation_bytes(),
            "StructuralCharge::at_pass must match of_for_budget bit-for-bit across vram_stage ceiling transition"
        );
        assert_eq!(via_at_pass.weight_demand, via_of_for_budget.weight_demand);
        assert_eq!(via_at_pass.idle_class_demand, via_of_for_budget.idle_class_demand);

        // End-to-end `with_held_experts` -> `settle_bank` -> `settle_bank_at`:
        // previously panicked at `assert_eq!(mandatory_bytes, priced)` by
        // `stage_bytes` for `PassLaunches(8)` / `PassLaunches(16)`.
        let (settled, ()) = draft
            .with_held_experts(&def, HeldBound::room(room), &prices, &tight_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap_or_else(|no| panic!("ceiling crossing 32 must settle without pricing panic: {no:?}"));
        let settled_bank = settled.draft().load().expert_bank().expect("banked plan");
        assert!(
            settled_bank.ceiling < 32,
            "tightened ceiling ({}) must cross below 32",
            settled_bank.ceiling
        );
        assert_eq!(
            settled_bank.vram_stage_bytes().unwrap(),
            0,
            "tightened bank below 32 slots must have 0 B vram_stage"
        );
        assert!(
            settled_bank.pass > PassLaunches::FLOOR,
            "settlement must exercise multi-launch pass ladder (got {:?})",
            settled_bank.pass
        );

        // Verify `HeldCharges` never collides across `vram_stage_bytes` or
        // `may_hold_homes` changes when reusing one cache instance.
        let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
        let c_high = held.charge(&def, &floor_high, &tight_budget).unwrap();
        let c_low = held.charge(&def, &floor_low, &tight_budget).unwrap();
        assert_eq!(
            c_low.store_demands(topology, executor).unwrap().allocation_bytes(),
            fresh_floor_low.store_demands(topology, executor).unwrap().allocation_bytes(),
            "HeldCharges must not reuse cached vram_stage bytes when ceiling crosses 32"
        );
        assert!(
            c_high.store_demands(topology, executor).unwrap().allocation_bytes()
                >= c_low.store_demands(topology, executor).unwrap().allocation_bytes() + stage_bytes
        );

        let floor_whole_cap = whole_with_rates
            .resized(floor_slots, whole_max, PassLaunches::FLOOR)
            .unwrap();
        assert!(floor_whole_cap.bank().may_hold_homes() && !floor_high.bank().may_hold_homes());
        let mut homes_held = HeldCharges::<AssessmentMemoryCharge>::default();
        let _ = homes_held.charge(&def, &floor_whole_cap, &probe_budget).unwrap();
        let cached_non_home = homes_held.charge(&def, &floor_high, &probe_budget).unwrap();
        let fresh_non_home =
            crate::assessment::StructuralCharge::of_for_budget(&def, &floor_high, &probe_budget)
                .unwrap()
                .charge(&def, &floor_high)
                .unwrap();
        assert_eq!(
            cached_non_home.store_demands(topology, executor).unwrap().allocation_bytes(),
            fresh_non_home.store_demands(topology, executor).unwrap().allocation_bytes(),
            "HeldCharges must not collide when may_hold_homes flips from true to false"
        );
    }

    /// Verify `StructuralCharge::at_pass` matches `StructuralCharge::of_for_budget`
    /// bit-for-bit on a drafted CUDA model with a routed MTP head when stepping
    /// `pass_chunk_div` from `1` to `2` / `4` (exercising drafter graph
    /// re-certification in `AssessmentGraphResourceBounds::derive_reusing_non_target_with_cache`).
    #[test]
    fn at_pass_matches_of_for_budget_for_routed_mtp_head_with_pass_chunk_div() {
        use crate::planning::fixtures::{
            LIMITS, expert_stacks, qwen4exp_fixture_definition_of, relaid_manifest,
            stored_table_manifest, with_mtp_head,
        };

        let (_, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut def = with_mtp_head(qwen4exp_fixture_definition_of(3, 64));
        // Give the MTP head block its own untied routed FFN operator so its
        // `native_head` graph runs `routed_experts` under `load.pass_chunk_div()`.
        let mut head_routed = def.decoder.blocks[0].sublayers[1].op.clone();
        if let magnitude_family_contracts::Operator::RoutedFfn(routed) = &mut head_routed {
            routed.router.weight.name = format!("head_{}", routed.router.weight.name);
            if let magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } = &mut routed.expert_up {
                gate.name = format!("head_{}", gate.name);
                up.name = format!("head_{}", up.name);
            }
            routed.expert_down.name = format!("head_{}", routed.expert_down.name);
            if let Some(shared) = &mut routed.shared {
                if let magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } = &mut shared.up {
                    gate.name = format!("head_{}", gate.name);
                    up.name = format!("head_{}", up.name);
                }
                shared.down.name = format!("head_{}", shared.down.name);
                if let magnitude_family_contracts::SharedExpertGate::Sigmoid(w) = &mut shared.gate {
                    w.name = format!("head_{}", w.name);
                }
            }
        }
        def.head.as_mut().unwrap().blocks[0].blocks[0].sublayers[1].op = head_routed;
        def.decoder.context_limit = 32_768;
        let mut stacks: Vec<String> = expert_stacks(&def).into_iter().flatten().collect();
        let head_stacks: Vec<String> = expert_stacks(&def)[0]
            .iter()
            .map(|name| format!("head_{name}"))
            .collect();
        stacks.extend(head_stacks);
        let manifest = relaid_manifest(
            stored_table_manifest(&def),
            &stacks,
            magnitude_artifacts::gguf::Encoding::Q4_0,
            18,
        );
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &def,
            ComponentSelection { head: true, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Mtp {
                greedy_proposals: 3,
                sampled_proposals: 3,
                widths: crate::DraftWidths::Adaptive,
            },
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let prices = synthetic();
        let cap = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let budget = super::MemoryBudget::fixed(cap, Some(64 << 30));
        let BankCeiling { whole, ceiling, .. } = draft
            .bank_ceiling(&def, HeldBound::room(cap), Some(&prices))
            .unwrap()
            .unwrap();
        assert!(
            whole.programs().head().is_some_and(|h| h.has_bank()),
            "setup: MTP head must hold a banked routed layer"
        );
        let floor_slots = whole.bank().floor();
        let floor_cd1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let base_structure =
            crate::assessment::StructuralCharge::of_for_budget(&def, &floor_cd1, &budget).unwrap();
        let topology = draft.device().topology();
        let executor = draft.device().executor();

        for chunk_div in [2u64, 4u64] {
            let candidate = whole
                .resized_with(
                    floor_slots,
                    ceiling,
                    PassLaunches::new(std::num::NonZeroUsize::new(8).unwrap()),
                    true,
                    chunk_div,
                    false,
                    false,
                    &def,
                )
                .unwrap();
            let via_at_pass = base_structure
                .at_pass(&def, &candidate)
                .unwrap()
                .charge(&def, &candidate)
                .unwrap();
            let via_of_for_budget =
                crate::assessment::StructuralCharge::of_for_budget(&def, &candidate, &budget)
                    .unwrap()
                    .charge(&def, &candidate)
                    .unwrap();
            assert_eq!(
                via_at_pass.store_demands(topology, executor).unwrap().allocation_bytes(),
                via_of_for_budget.store_demands(topology, executor).unwrap().allocation_bytes(),
                "at_pass and of_for_budget must agree bit-for-bit at pass_chunk_div={chunk_div}"
            );
            assert_eq!(via_at_pass.weight_demand, via_of_for_budget.weight_demand);
            assert_eq!(via_at_pass.idle_class_demand, via_of_for_budget.idle_class_demand);
            assert_eq!(via_at_pass.bounds, via_of_for_budget.bounds);
        }
    }

    /// Issue #355 regression: a Qwen3.5-4B-shaped model (`V = 248_320`, `D = 2560`)
    /// with DFlash (`proposals = 15`, `max_drafting_slots = 32`) on a Vulkan
    /// device capped at `max_allocation_bytes = 2 GiB` (`strix_halo_windows`)
    /// previously reserved `2,386,329,856` B for the shared workspace arena due
    /// to dead `SPLIT = 4` partials scratch in `readout_project_rows` and then
    /// crashed at `ResourceAllocator::allocate` because planning never enforced
    /// `max_allocation_bytes` on arenas/allocations.
    ///
    /// Verifies:
    /// 1. At 2 GiB `max_allocation_bytes`, the Qwen3.5-4B + DFlash workspace
    ///    arena stays well below 2 GiB (~479 MiB, zero dead partials) and
    ///    `placed` succeeds as Resident with full `max_drafting_slots = 32` and
    ///    `proposals = 15`.
    /// 2. Under a tighter `max_allocation_bytes` (e.g. 256 MiB), `MemoryBudget::fit`
    ///    rejects the unstepped 32-slot charge with `DoesNotFit`, and `placed`
    ///    cleanly steps `max_drafting_slots` down (preserving full `proposals = 15`)
    ///    so every single allocation fits `<= max_allocation_bytes`.
    /// 3. Under an impossibly tight `max_allocation_bytes`, `placed` rejects
    ///    cleanly with `PlanError::Resource(CapacityError)` and `admit` enforces
    ///    the same structural invariant against any `ResourcePlan`.
    #[test]
    fn issue_355_qwen35_4b_dflash_max_allocation_fit_stepdown_and_admit() {
        use crate::planning::fixtures::{LIMITS, fixture_definition_of, fixture_manifest};
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
        use magnitude_family_contracts::{
            BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion, DraftMask,
            DraftMethod, ResidualForm, RmsNorm, TapPoint, TokenId, WeightDescriptor,
        };

        const VOCAB: u64 = 248_320;
        const HIDDEN: u64 = 2560;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let mut definition = fixture_definition_of(HIDDEN);
        definition.decoder.vocabulary = VOCAB;
        definition.decoder.context_limit = 4096;
        definition.decoder.entry.embedding.shape = vec![VOCAB, HIDDEN];
        definition.decoder.exit.output.shape = vec![VOCAB, HIDDEN];
        let norm = |name: &str| RmsNorm {
            weight: WeightDescriptor::stored(name, &[HIDDEN]),
            epsilon: 1e-6,
        };
        definition.draft = Some(DraftDefinition {
            method: DraftMethod::DFlash,
            convolutions: None,
            taps: vec![TapPoint::Exit],
            fusion: DraftFusion::Linear {
                projection: WeightDescriptor::stored("draft_fusion", &[HIDDEN, HIDDEN]),
                norm: norm("draft_fusion_norm"),
            },
            context_projections: None,
            embedding: DraftEmbedding::Target,
            output: Some(WeightDescriptor::stored("draft_output", &[VOCAB, HIDDEN])),
            embedding_scale: 1.0,
            residual: ResidualForm::Single,
            blocks: definition.decoder.blocks.clone(),
            block_attention: vec![BlockAttention::Bidirectional],
            output_norm: norm("draft_output_norm"),
            logit_softcap: Some(0.1),
            block_size: 16, // 15 DFlash proposals
            mask: DraftMask::Token(TokenId(0)),
            layout: BlockLayout::MaskSlots,
            input_basis: None,
        });
        definition.validate().unwrap();

        let make_component = |path: &str, id: u8, weights: Vec<WeightDescriptor>| {
            let mut offset = 0u64;
            let tensors = weights
                .into_iter()
                .map(|w| {
                    // Use Q4_0 for vocab projections (~350 MiB, realistic for Q4_K/Q2_G64)
                    // so single weight tensors stay well below 2 GiB.
                    let (encoding, nbytes) = if w.shape.first() == Some(&VOCAB) {
                        (Encoding::Q4_0, w.shape.iter().product::<u64>() / 32 * 18)
                    } else {
                        (Encoding::F16, w.shape.iter().product::<u64>() * 2)
                    };
                    let t = TensorDescriptor {
                        name: w.name,
                        shape: w.shape,
                        encoding,
                        offset,
                        nbytes,
                    };
                    offset += nbytes;
                    t
                })
                .collect();
            ComponentManifest {
                files: vec![ComponentFile { path: path.into(), size: offset }],
                identity: ArtifactIdentity([id; 32]),
                tensors,
            }
        };

        let target_weights = fixture_manifest(&definition)
            .target
            .tensors
            .into_iter()
            .map(|t| WeightDescriptor::stored(t.name, &t.shape[..]))
            .collect();
        let draft_ref = definition.draft.as_ref().unwrap();
        let draft_weights = crate::operators::draft::fusion_weights(draft_ref)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft_ref).unwrap())
            .map(|(_, d)| d.clone())
            .collect();
        let manifest = PackageManifest {
            identity: definition.artifact_identity.clone(),
            target: make_component("target.gguf", 7, target_weights),
            projector: None,
            draft: Some(make_component("draft.gguf", 9, draft_weights)),
        };

        // Windows AMD Vulkan topology with 2 GiB max_allocation_bytes (exact Issue #355 ceiling).
        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::strix_halo_windows(),
            BackendName::Vulkan,
            0,
            seismic::GraphCost::None,
        );
        assert_eq!(device.info.limits().max_allocation.bytes(), 2 * GIB);

        let mut limits = LIMITS;
        limits.max_drafting_slots = 32;
        limits.max_launch_slots = 32;
        limits.max_selected_rows = 32;

        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            ExecutionPath::Native,
            PlannedMethod::DFlash {
                proposals: 15,
                widths: crate::planning::DraftWidths::Adaptive,
            },
            KvCodec::Dense,
            limits,
        )
        .unwrap();

        // 1. At 2 GiB max_allocation_bytes, dead SPLIT=4 partials (~1.78 GiB)
        //    are eliminated: largest single allocation is ~479 MiB (<= 600 MiB)
        //    and `placed` admits full 32 drafting slots with 15 proposals.
        let unstepped_charge = draft.memory_charge(&definition).unwrap();
        assert!(
            unstepped_charge.largest_single_allocation_bytes <= 600 * MIB,
            "Qwen3.5-4B + DFlash largest single allocation should be ~479 MiB (not 2.22 GiB), got {} B",
            unstepped_charge.largest_single_allocation_bytes
        );
        assert!(
            unstepped_charge.largest_single_allocation_bytes <= device.info.limits().max_allocation.bytes(),
            "Qwen3.5-4B + DFlash must fit 2 GiB Vulkan max_allocation_bytes"
        );

        let stable = MemoryBudget::of_stable(draft.device()).unwrap();
        assert_eq!(stable.max_allocation_bytes, 2 * GIB);
        let placed = match draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &stable)
            .unwrap()
        {
            Placed::Whole(whole) => whole,
            Placed::Short(_) => panic!("dense Qwen3.5-4B + DFlash must be Placed::Whole"),
        };
        assert_eq!(placed.draft().policy().limits().max_drafting_slots, 32);
        assert_eq!(placed.draft().policy().method().draft_rows(), 15);

        // 2. Under a tighter max_allocation_bytes (384 MiB, smaller than the
        //    32-slot ~479 MiB logits workspace but larger than the 16-slot
        //    ~240 MiB workspace and weight tensors):
        //    - `MemoryBudget::fit` rejects the unstepped 32-slot charge even
        //      though total 16 GiB VRAM easily holds the model.
        //    - `placed` automatically steps `max_drafting_slots` down while
        //      preserving full `proposals = 15`.
        let tight_cap = 384 * MIB;
        assert!(
            unstepped_charge.largest_single_allocation_bytes > tight_cap,
            "unstepped 32-slot arena ({}) must exceed tight_cap ({tight_cap}) to test step-down",
            unstepped_charge.largest_single_allocation_bytes
        );
        let tight_budget = MemoryBudget::fixed(16 * GIB, None).with_max_allocation_bytes(tight_cap);
        let unstepped_fit = tight_budget
            .fit(&topology, &device.info, &unstepped_charge)
            .unwrap();
        assert!(
            matches!(
                unstepped_fit.verdict,
                crate::AssessmentFitVerdict::DoesNotFit { deficit_bytes, .. }
                    if deficit_bytes.get() == unstepped_charge.largest_single_allocation_bytes - tight_cap
            ),
            "MemoryBudget::fit must reject single allocations > max_allocation_bytes, got {unstepped_fit:?}"
        );

        let stepped = match draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &tight_budget)
            .unwrap()
        {
            Placed::Whole(whole) => whole,
            Placed::Short(_) => panic!("stepped dense draft must be Placed::Whole"),
        };
        assert!(
            stepped.draft().policy().limits().max_drafting_slots < 32,
            "expected max_drafting_slots step-down below 32, got {}",
            stepped.draft().policy().limits().max_drafting_slots
        );
        assert_eq!(
            stepped.draft().policy().method().draft_rows(),
            15,
            "stepping max_drafting_slots must preserve full 15 DFlash proposals"
        );
        assert!(
            stepped.charge().largest_single_allocation_bytes <= tight_cap,
            "stepped largest single allocation ({}) must fit tight_cap ({tight_cap})",
            stepped.charge().largest_single_allocation_bytes
        );

        // 3. Under an impossibly tight max_allocation_bytes (16 MiB, below even
        //    a single weight tensor / minimum workspace), `placed` cleanly
        //    rejects with PlanError::Resource reporting available == 16 MiB.
        let impossible_cap = 16 * MIB;
        let impossible_budget =
            MemoryBudget::fixed(16 * GIB, None).with_max_allocation_bytes(impossible_cap);
        let err = match draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &impossible_budget)
        {
            Err(PlanError::Resource(err)) => err,
            Err(other) => panic!("expected PlanError::Resource for impossible max_allocation_bytes, got {other:?}"),
            Ok(_) => panic!("impossible max_allocation_bytes must not be admitted"),
        };
        assert_eq!(err.resource, crate::ResourceKind::DeviceMemory);
        assert_eq!(err.available, impossible_cap);
        assert!(err.required > impossible_cap);

        // 4. `ExecutionPlanDraft::admit` enforces `max_allocation_bytes` as a
        //    hard structural gate: a ResourcePlan whose workspace arena exceeds
        //    `device.max_allocation_bytes` is rejected before ResourceAllocator.
        let mut small_cap_draft = placed.into_draft();
        small_cap_draft.device.max_allocation_bytes = impossible_cap;
        let state_plan = crate::ResourcePlanner::state_plan(
            &definition,
            small_cap_draft.load(),
            small_cap_draft.policy().method(),
            small_cap_draft.policy().codec(),
            small_cap_draft.policy().limits(),
            crate::ResourceCapacity {
                domain_bytes: 16 * GIB,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let oversized_resources = crate::ResourcePlan::for_test_arena(state_plan, 32 * MIB);
        let admit_err = match small_cap_draft.admit(oversized_resources) {
            Err(PlanError::Resource(err)) => err,
            other => panic!("admit must reject ResourcePlan exceeding max_allocation_bytes, got {other:?}"),
        };
        assert_eq!(admit_err.resource, crate::ResourceKind::DeviceMemory);
        assert_eq!(admit_err.available, impossible_cap);
        assert!(admit_err.required >= 32 * MIB);
    }

    /// When `prune_boundary_sited_layers` refuses boundary-parked CPU sites on
    /// a non-`parks_in_kernels` tiered Vulkan bank (shrinking `mandatory_bytes`
    /// by eliminating CPU site staging/work buffers), `settle_bank` must
    /// re-derive `priced` before `settle_bank_at` so certification succeeds
    /// without panicking on `mandatory_bytes != priced`.
    #[test]
    fn vulkan_boundary_site_pruning_reprices_mandatory_bytes_before_settle_bank_at() {
        use crate::planning::fixtures::{LIMITS, RoutedShape, routed_fixture_definition};

        let most = seismic::fixtures::rtx3090_most_granted(BackendName::Vulkan);
        let (_, _, device) = rtx3090_granted(BackendName::Vulkan, 64 << 30, seismic::GraphCost::None, most);
        let definition = routed_fixture_definition(RoutedShape {
            layers: 8,
            experts: 64,
            selected: 8,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        // High step round-trip tax (`5 ms` -> `10 ms` boundary tax) with a
        // measured Vulkan CPU site guarantees `prune_boundary_sited_layers`
        // prunes every boundary-parked CPU site.
        let prices = Priced::Measured(
            crate::assessment::synthetic::plan_prices().with_vulkan_boundary_site_costs(5e-3),
        );

        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let ceiling = draft.bank_ceiling(&definition, bound, Some(&prices)).unwrap().unwrap();
        let whole_bytes = ceiling.whole.allocation_bytes(&definition).unwrap();
        let floor_slots = ceiling.whole.bank().floor();
        let floor_bytes = ceiling
            .whole
            .resized(floor_slots, ceiling.ceiling, PassLaunches::FLOOR)
            .unwrap()
            .allocation_bytes(&definition)
            .unwrap();
        let tight_budget = super::MemoryBudget::fixed(
            floor_bytes + (whole_bytes - floor_bytes) / 2,
            Some(32 << 30),
        );

        let (settled, ()) = draft
            .with_held_experts(&definition, bound, &prices, &tight_budget, |_, _| Ok::<_, PlanError>(Ok(())))
            .unwrap()
            .unwrap();
        let bank = settled.draft().load().expert_bank().expect("streamed Vulkan bank");
        assert!(bank.slots < bank.max_slots(), "tight budget must settle a streamed bank");
        match &bank.sites {
            super::super::bank::BankSites::Admitted(sites) => {
                assert_eq!(sites.len(), 8);
                assert!(
                    sites.iter().all(|site| matches!(site, super::super::LayerSite::Refused(_))),
                    "all boundary-parked CPU sites must be pruned, got {sites:?}"
                );
            }
            other => panic!("expected pruned BankSites::Admitted, got {other:?}"),
        }
    }

    /// End-to-end discrete PCIe regression test matching RTX 3050 6 GB
    /// (`Qwen4-35B-A3B` geometry: 40 layers, 256 experts, K=8, H=2048, F=512,
    /// PCIe 4.0 x8 10 GB/s SM-pull vs 168 GB/s VRAM, 62 GiB host RAM, Plain
    /// `decode_rows = 1`):
    /// 1. When VRAM headroom fits `pass = 8` on `Store::Device` (`experts_shared=false,
    ///    pass_chunk_div=1`) while `pass = 16` only fits via `experts_shared=true,
    ///    pass_chunk_div=4`, `settle_bank` chooses VRAM-resident `pass = 8`
    ///    rather than falsely preferring PCIe-spilled `pass = 16`.
    /// 2. Post-settlement capacity-neutral conveyor widening widens Plain's
    ///    discrete `conveyor_records()` well past the `decode_rows = 1`
    ///    baseline (`8`) with zero extra VRAM charge and zero lost VRAM or
    ///    `HostTier` slots.
    /// 3. Under a tight host-RAM budget (zero spare host slack above settled
    ///    `host_slots`), discrete widening stays cleanly within host RAM
    ///    without triggering `HostStaging` shortfall.
    #[test]
    fn discrete_pcie_plain_prefers_vram_pass8_and_widens_conveyor_capacity_neutrally() {
        use crate::assessment::executor_costs::{FormatRates, MeasuredCost, Placement, RouteCosts, WeightRate};
        use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};

        // Discrete CUDA GPU with realistic PCIe 4.0 x8 (10 GB/s SM zero-copy,
        // 13.75 GB/s DMA) vs 168 GB/s VRAM bandwidth.
        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::rtx3090(),
            BackendName::Cuda,
            62_u64 << 30,
            RTX3090_CUDA_GRAPHS,
        );
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 40,
            experts: 256,
            selected: 8,
            hidden: 2048,
            intermediate: 512,
        });
        definition.decoder.context_limit = 32_768;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let pcie_prices = {
            let mut costs = crate::assessment::synthetic::costs();
            let device_route = crate::assessment::synthetic::kind(0);
            let host_route = crate::assessment::synthetic::kind(1);
            let rate = |bps: f64| WeightRate {
                bytes_per_second: MeasuredCost { value: bps, interval: None, samples: 1 },
                features: 16_384,
            };
            let vram_bps = 168e9;
            let host_bps = 10e9;
            costs.first.activation = rate(vram_bps);
            for (_, fr) in &mut costs.first.formats {
                fr.pilot = rate(vram_bps);
                fr.streamed = Some(rate(vram_bps));
            }
            let host_formats = costs
                .first
                .formats
                .iter()
                .map(|&(fmt, _)| (fmt, FormatRates { pilot: rate(host_bps), streamed: Some(rate(host_bps)) }))
                .collect();
            costs.routes.push(RouteCosts {
                route: host_route,
                activation: Some(rate(host_bps)),
                formats: host_formats,
            });
            costs.placements.device = Placement::along(device_route);
            costs.placements.host = Placement::along(host_route);
            let mut figures = crate::assessment::synthetic::streamed_figures();
            figures.transfer = Some(magnitude_cost_model::ReadLine::new(10e-6, 1.0 / 13.75e9).unwrap());
            figures.sm_pull_bulk = Some(magnitude_cost_model::ReadLine::new(0.0, 1.0 / host_bps).unwrap());
            let steps = costs.clone();
            Priced::Measured(super::super::PlanPrices::new(
                costs,
                figures,
                Box::new(move |def, banked| {
                    let prices = crate::assessment::launch_prices(def, &banked.held_whole(def)?, banked, &steps)?;
                    Ok(Box::new(move |rows, depth| {
                        let forms = prices.launch(rows, depth)?;
                        let resident = 10e-3 + f64::from(rows) * 100e-6 + f64::from(depth) * 10e-9;
                        Ok(magnitude_cost_model::FormSeconds { resident, streamed: resident + forms.streamed - forms.resident })
                    }))
                }),
            ))
        };

        let capacity = super::MemoryBudget::of_stable(draft.device()).unwrap().capacity();
        let bound = HeldBound::of(None, capacity);
        let BankCeiling { mut whole, ceiling, places } = draft.bank_ceiling(&definition, bound, Some(&pcie_prices)).unwrap().unwrap();
        whole.bank_mut().prefill_stage = match &pcie_prices {
            Priced::Measured(p) => p.prefill_stage_rates(),
            _ => None,
        };
        assert!(places.get() >= 16, "32K context must allow at least pass=16 in ladder");
        assert_eq!(whole.bank().decode_rows(), 1, "Plain load must have decode_rows=1");
        assert_eq!(whole.bank().conveyor_records(), 8, "Plain decode_rows=1 baseline conveyor is 8");

        let floor_slots = whole.bank().floor();
        let pass8 = PassLaunches::new(NonZeroUsize::new(8).unwrap());
        let pass16 = PassLaunches::new(NonZeroUsize::new(16).unwrap());
        let m1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let s1 = crate::assessment::StructuralCharge::of(&definition, &m1).unwrap();

        let m8_dev = whole.resized_with(floor_slots, ceiling, pass8, true, 1, false, false, &definition).unwrap();
        let s8_dev = s1.at_pass(&definition, &m8_dev).unwrap();
        let c8_dev = s8_dev.charge(&definition, &m8_dev).unwrap();
        let m8_dev_bytes = c8_dev.store_demands(&topology, m8_dev.device().executor()).unwrap().allocation_bytes();
        let idle_8_dev = s8_dev
            .idle_class_bytes(pass8, m8_dev.policy().limits(), m8_dev.load(), m8_dev.device().graph_cost(), &topology, m8_dev.device().executor())
            .unwrap();

        let m16_dev_cd4 = whole.resized_with(floor_slots, ceiling, pass16, true, 4, false, false, &definition).unwrap();
        let s16_dev_cd4 = s1.at_pass(&definition, &m16_dev_cd4).unwrap();
        let idle_16_dev_cd4 = s16_dev_cd4
            .idle_class_bytes(pass16, m16_dev_cd4.policy().limits(), m16_dev_cd4.load(), m16_dev_cd4.device().graph_cost(), &topology, m16_dev_cd4.device().executor())
            .unwrap();

        let m16_shared = whole.resized_with(floor_slots, ceiling, pass16, true, 4, true, false, &definition).unwrap();
        let s16_shared = s1.at_pass(&definition, &m16_shared).unwrap();
        let idle_16_shared = s16_shared
            .idle_class_bytes(pass16, m16_shared.policy().limits(), m16_shared.load(), m16_shared.device().graph_cost(), &topology, m16_shared.device().executor())
            .unwrap();

        // Pick VRAM room strictly inside the RTX 3050 regime where:
        // - pass=8 fits cleanly on Store::Device (`idle_8_dev`)
        // - pass=16 does NOT fit on Store::Device (`idle_16_dev_cd4`)
        // - pass=16 WOULD fit via `experts_shared=true, chunk_div=4` (`idle_16_shared`)
        assert!(
            idle_8_dev < idle_16_dev_cd4 && idle_16_shared < idle_16_dev_cd4,
            "expected idle_8_dev ({idle_8_dev}) and idle_16_shared ({idle_16_shared}) < idle_16_dev_cd4 ({idle_16_dev_cd4})"
        );
        let slot_margin = whole.bank().slot_bytes().unwrap_or(0);
        let target_room = idle_8_dev
            .max(idle_16_shared)
            .saturating_add(slot_margin)
            .saturating_add(8 << 20)
            .min(idle_16_dev_cd4.saturating_sub(1));
        assert!(
            target_room >= idle_8_dev && target_room >= idle_16_shared && target_room < idle_16_dev_cd4,
            "target_room ({target_room}) must admit pass=8 device and pass=16 shared, but reject pass=16 device"
        );
        let ample_host_budget = super::MemoryBudget::fixed(
            m8_dev_bytes.saturating_add(target_room),
            Some(62_u64 << 30),
        );

        let (planned, ()) = draft
            .with_held_experts(&definition, bound, &pcie_prices, &ample_host_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let settled_bank = planned.draft().load().expert_bank().unwrap();

        // Root cause 1 check: VRAM-resident pass=8 must beat PCIe-spilled pass=16.
        assert_eq!(
            settled_bank.pass, pass8,
            "discrete PCIe settle_bank must prefer VRAM-resident pass=8 over PCIe-spilled pass=16 (got pass={:?}, shared={}, cd={})",
            settled_bank.pass,
            settled_bank.pass_experts_shared,
            settled_bank.pass_chunk_div
        );
        assert!(
            !settled_bank.pass_experts_shared,
            "settled pass=8 must stay on Store::Device (pass_experts_shared=false)"
        );
        assert_eq!(
            settled_bank.pass_chunk_div, 1,
            "settled pass=8 with ample device room must keep pass_chunk_div=1"
        );

        // Root cause 2 check: discrete Plain load widens conveyor well past
        // baseline 8 with ZERO extra VRAM charge!
        assert!(
            settled_bank.conveyor_records() >= 64,
            "discrete Plain load with 62 GiB host RAM must widen conveyor_records >= 64 (got {})",
            settled_bank.conveyor_records()
        );
        let widened_vram = planned
            .charge()
            .store_demands(&topology, planned.draft().device().executor())
            .unwrap()
            .allocation_bytes();
        // Verify zero VRAM cost vs baseline conveyor_records = 8 at the exact same settled slots.
        let base_bank = settled_bank.with_conveyor_records(8).unwrap();
        let mut base_load = (*planned.draft().load()).clone();
        base_load.bank = Some(base_bank);
        let base_programs = base_load.program_plan(&definition, planned.draft().policy().codec).unwrap();
        let base_draft = planned
            .draft()
            .clone()
            .with_load_and_programs(base_load, base_programs)
            .with_chain(settled_bank.places)
            .unwrap();
        let base_charge = crate::assessment::execution_memory_charge_for_budget(
            &definition,
            &base_draft,
            &ample_host_budget,
        )
        .unwrap();
        let base_vram = base_charge
            .store_demands(&topology, base_draft.device().executor())
            .unwrap()
            .allocation_bytes();
        assert_eq!(
            widened_vram, base_vram,
            "discrete conveyor widening must be strictly VRAM capacity-neutral ({widened_vram} vs {base_vram})"
        );

        // Tight host-RAM check: when host budget leaves zero slack above the
        // baseline floor host demand, widening must not over-allocate host RAM
        // or cause a HostStaging shortfall.
        let base_host_bytes = base_charge
            .store_demands(&topology, base_draft.device().executor())
            .unwrap()
            .host_store_bytes()
            .unwrap();
        let tight_host_budget = super::MemoryBudget::fixed(
            m8_dev_bytes.saturating_add(target_room),
            Some(base_host_bytes.saturating_add(16 << 20)),
        );
        let (tight_planned, ()) = draft
            .with_held_experts(&definition, bound, &pcie_prices, &tight_host_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let tight_bank = tight_planned.draft().load().expert_bank().unwrap();
        assert!(
            tight_bank.conveyor_records() < settled_bank.conveyor_records(),
            "tight host RAM must bound discrete conveyor widening ({} < {})",
            tight_bank.conveyor_records(),
            settled_bank.conveyor_records()
        );
    }

    /// Regression for issue #378 (Bugs A & B): a 1M-context streamed MoE model
    /// with 40 `Window(128)` sliding-window layers on a 96 GiB unified-memory
    /// Mac Studio must:
    /// 1. Include chained tentative `Window(128)` state slabs (`chained_window`)
    ///    in prompt-pass memory demand (`fit_bank_pass_candidates`), stepping
    ///    `pass` down whenever `idle_class + chained_window > effective_pass_room`
    ///    even if `idle_class` alone would fit.
    /// 2. Bound streamed `pass` via `streamed_pass_cap` (never letting 1M
    ///    context's `prompt_places = 2048` drive `pass = 512` / 50 GB overhead)
    ///    so the settled prompt working set leaves the vast majority of the
    ///    resident expert bank intact during prefill.
    #[test]
    fn deepseek_1m_context_window_streamed_moe_bounds_pass_and_prices_chained_window_state() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };
        use magnitude_family_contracts::{
            HistoryRows, HistorySource, Operator, RowProducer, TokenDomain,
        };

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::m4_pro(),
            BackendName::Metal,
            0,
            seismic::GraphCost::None,
        );
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 40,
            experts: 256,
            selected: 8,
            hidden: 4096,
            intermediate: 1536,
        });
        definition.decoder.context_limit = 1_048_576;
        // Convert all 40 attention layers to `Window(128)` (matching
        // DeepSeek-V4.1-Flash's 40 sliding-window layers at 1M context).
        for block in &mut definition.decoder.blocks {
            for sublayer in &mut block.sublayers {
                if let Operator::Attention(attn) = &mut sublayer.op {
                    for src in &mut attn.history {
                        if let HistorySource {
                            rows: HistoryRows::Own(RowProducer::Projected(projected)),
                            ..
                        } = src
                        {
                            projected.domain = TokenDomain::Window { tokens: 128 };
                        }
                    }
                }
            }
        }
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let mac_studio_96gb = 96_u64 << 30;
        let bound = HeldBound::of(None, mac_studio_96gb);
        let BankCeiling { whole, ceiling, places } = draft
            .bank_ceiling(&definition, bound, None)
            .unwrap()
            .unwrap();
        assert_eq!(places.get(), 2048, "1M context has 2048 launches of 512 rows");
        let streamed_floor = whole.streamed_tile_pass_floor(&definition).unwrap();
        assert_eq!(
            streamed_floor.get(),
            16,
            "256-expert K=8 streamed MoE must have tile-saturation pass floor of 16 launches (8K tokens/pass), got {}",
            streamed_floor.get()
        );

        let floor_slots = whole.bank().floor();
        let mandatory_1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let structure = crate::assessment::StructuralCharge::of(&definition, &mandatory_1).unwrap();
        assert_eq!(
            structure
                .chained_window_state_bytes(definition.decoder.context_limit, PassLaunches::FLOOR)
                .unwrap(),
            0,
            "1-launch pass must add zero chained window state bytes"
        );

        let pass8 = PassLaunches::new(NonZeroUsize::new(8).unwrap());
        let pass16 = PassLaunches::new(NonZeroUsize::new(16).unwrap());
        let pass315 = PassLaunches::new(NonZeroUsize::new(315).unwrap());
        let win_8 = structure
            .chained_window_state_bytes(definition.decoder.context_limit, pass8)
            .unwrap();
        let win_16 = structure
            .chained_window_state_bytes(definition.decoder.context_limit, pass16)
            .unwrap();
        let win_315 = structure
            .chained_window_state_bytes(definition.decoder.context_limit, pass315)
            .unwrap();
        assert!(
            win_8 > 0 && win_16 > win_8 && win_315 > win_16,
            "chained window state bytes must grow with pass: win_8={win_8}, win_16={win_16}, win_315={win_315}"
        );

        // 1. Settle on a 96 GiB Mac Studio unified-memory budget (streaming ~50%
        //    of routed experts): `pass` must be bounded (<= 16), working set
        //    must stay a small fraction of serving room, and prefill must retain
        //    > 90% of the settled expert bank.
        let studio_budget = super::MemoryBudget::fixed(mac_studio_96gb, None);
        let (planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &studio_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let bank = planned.draft().load().expert_bank().unwrap();
        assert!(
            bank.slots < bank.max_slots(),
            "96 GiB Mac Studio must stream this 40L 256E MoE ({} < {})",
            bank.slots,
            bank.max_slots()
        );
        assert!(
            bank.pass < pass315,
            "streamed 1M-context MoE must never blow up to full-context pass (got {:?})",
            bank.pass
        );
        let settled_win = structure
            .chained_window_state_bytes(definition.decoder.context_limit, bank.pass)
            .unwrap();
        let settled_working_set = bank.prefill_idle_class_bytes.saturating_add(settled_win);
        let floor_charge = structure.charge(&definition, &mandatory_1).unwrap();
        let floor_bytes = floor_charge
            .store_demands(&topology, mandatory_1.device().executor())
            .unwrap()
            .allocation_bytes();
        let serving_room = mac_studio_96gb
            .saturating_sub(floor_bytes)
            .saturating_add(
                floor_charge
                    .bank_growth_slack(&topology, mandatory_1.device().executor())
                    .unwrap(),
            );
        let prefill_room = serving_room.saturating_sub(settled_working_set);
        let reserved = |slots| whole.bank().resident_charge(slots).unwrap();
        let prefill_slots = slots_within(
            prefill_room,
            (floor_slots, ceiling),
            &|s| Ok::<_, std::convert::Infallible>(reserved(s)),
        )
        .unwrap();
        eprintln!(
            "issue #378 96GiB Mac Studio settled: pass={} idle_class={:.2}MiB chained_window={:.2}MiB working_set={:.2}MiB serving_room={:.2}GiB slots={}/{} ({:.1}%) prefill_slots={}/{} ({:.1}%)",
            bank.pass.get(),
            bank.prefill_idle_class_bytes as f64 / (1024.0 * 1024.0),
            settled_win as f64 / (1024.0 * 1024.0),
            settled_working_set as f64 / (1024.0 * 1024.0),
            serving_room as f64 / (1024.0 * 1024.0 * 1024.0),
            bank.slots,
            bank.max_slots(),
            100.0 * bank.slots as f64 / bank.max_slots() as f64,
            prefill_slots,
            bank.max_slots(),
            100.0 * prefill_slots as f64 / bank.max_slots() as f64,
        );
        assert!(
            settled_working_set * 10 < serving_room,
            "prompt working set ({settled_working_set}) must stay < 10% of serving_room ({serving_room})"
        );
        assert!(
            prefill_slots * 10 >= bank.slots * 9,
            "prefill must retain >= 90% of settled bank slots ({prefill_slots} vs {})",
            bank.slots
        );

        // 2. Verify `fit_bank_pass_candidates` enforces `idle_class + chained_window`:
        //    place budget strictly between `idle_16` and `idle_16 + win_16` so
        //    `idle_16` alone would fit, but `idle_16 + win_16` overflows -> must
        //    step `pass` down strictly below `pass16`!
        let m16 = whole.resized(floor_slots, ceiling, pass16).unwrap();
        let s16 = structure.at_pass(&definition, &m16).unwrap();
        let c16 = s16.charge(&definition, &m16).unwrap();
        let m16_bytes = c16
            .store_demands(&topology, m16.device().executor())
            .unwrap()
            .allocation_bytes();
        let slack_16 = c16
            .bank_growth_slack(&topology, m16.device().executor())
            .unwrap();
        let idle_16 = s16
            .idle_class_bytes(
                pass16,
                m16.policy().limits(),
                m16.load(),
                m16.device().graph_cost(),
                &topology,
                m16.device().executor(),
            )
            .unwrap();
        let room_excluding_window = idle_16 + win_16 / 2;
        let window_tight_bytes = m16_bytes
            .saturating_sub(slack_16)
            .saturating_add(room_excluding_window);
        let window_tight_budget = super::MemoryBudget::fixed(window_tight_bytes, None);
        let (window_planned, ()) = draft
            .with_held_experts(
                &definition,
                bound,
                &synthetic(),
                &window_tight_budget,
                |_, _| Ok::<_, PlanError>(Ok(())),
            )
            .unwrap()
            .unwrap();
        let window_bank = window_planned.draft().load().expert_bank().unwrap();
        assert!(
            window_bank.pass < pass16,
            "budget between idle_16 ({idle_16}) and idle_16+win_16 ({}) must step pass below 16, got {:?}",
            idle_16 + win_16,
            window_bank.pass
        );
    }

    /// Regression for issue #645: on a high-memory unified Apple Silicon host
    /// (e.g., M5 Ultra 256 GB / 192 GiB wired Metal) streaming a large 1M-context
    /// MoE (`384 experts, K=6`, DeepSeek V4.1 Flash geometry), `settle_bank`
    /// must NOT hard-cap `pass` at `streamed_tile_pass_floor` (`32` launches =
    /// 16K tokens/pass) when ample `serving_room` and large unresident expert
    /// volume allow wider passes (`pass >= 64`) that cut cold long-prompt SSD
    /// passes 2-3x while keeping `pass_working_set <= 30%` of `serving_room`,
    /// retaining `>= 70%` of settled bank slots, and never evicting more
    /// resident expert bytes than unresident expert bytes.
    #[test]
    fn high_memory_streamed_moe_scales_pass_above_tile_floor_within_working_set_budget() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };
        use magnitude_family_contracts::{
            HistoryRows, HistorySource, Operator, RowProducer, TokenDomain,
        };

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::m4_pro(),
            BackendName::Metal,
            0,
            seismic::GraphCost::None,
        );
        // 40-layer, 384-expert, K=6, H=5120, I=2304, 1M-context Window(128) MoE
        // matching DeepSeek V4.1 Flash's routed geometry (~370 GiB total routed
        // experts so 192 GiB wired Metal streams ~50% of experts).
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 40,
            experts: 384,
            selected: 6,
            hidden: 5120,
            intermediate: 2304,
        });
        definition.decoder.context_limit = 1_048_576;
        for block in &mut definition.decoder.blocks {
            for sublayer in &mut block.sublayers {
                if let Operator::Attention(attn) = &mut sublayer.op {
                    for src in &mut attn.history {
                        if let HistorySource {
                            rows: HistoryRows::Own(RowProducer::Projected(projected)),
                            ..
                        } = src
                        {
                            projected.domain = TokenDomain::Window { tokens: 128 };
                        }
                    }
                }
            }
        }
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let m5_ultra_192gib = 192_u64 << 30;
        let bound = HeldBound::of(None, m5_ultra_192gib);
        let BankCeiling { whole, ceiling, places } = draft
            .bank_ceiling(&definition, bound, None)
            .unwrap()
            .unwrap();
        assert_eq!(places.get(), 2048);
        let tile_floor = whole.streamed_tile_pass_floor(&definition).unwrap();
        assert_eq!(
            tile_floor.get(),
            32,
            "384E K=6 @ 512 rows has whole=4 and tile floor=32 launches, got {}",
            tile_floor.get()
        );

        let ultra_budget = super::MemoryBudget::fixed(m5_ultra_192gib, None);
        let (planned, ()) = draft
            .with_held_experts(&definition, bound, &synthetic(), &ultra_budget, |_, _| {
                Ok::<_, PlanError>(Ok(()))
            })
            .unwrap()
            .unwrap();
        let bank = planned.draft().load().expert_bank().unwrap();
        assert!(
            bank.slots < bank.max_slots(),
            "192 GiB budget must stream 384E H=5120 I=2304 MoE ({} < {})",
            bank.slots,
            bank.max_slots()
        );
        assert!(
            bank.pass > tile_floor,
            "192 GiB high-memory streamed MoE must scale pass above tile floor ({tile_floor:?}) to avoid redundant long-prompt SSD passes, got {:?}",
            bank.pass
        );

        let floor_slots = whole.bank().floor();
        let mandatory_1 = whole.resized(floor_slots, ceiling, PassLaunches::FLOOR).unwrap();
        let structure = crate::assessment::StructuralCharge::of(&definition, &mandatory_1).unwrap();
        let floor_charge = structure.charge(&definition, &mandatory_1).unwrap();
        let floor_bytes = floor_charge
            .store_demands(&topology, mandatory_1.device().executor())
            .unwrap()
            .allocation_bytes();
        let serving_room = m5_ultra_192gib
            .saturating_sub(floor_bytes)
            .saturating_add(
                floor_charge
                    .bank_growth_slack(&topology, mandatory_1.device().executor())
                    .unwrap(),
            );
        let settled_win = structure
            .chained_window_state_bytes(definition.decoder.context_limit, bank.pass)
            .unwrap();
        let working_set = bank.prefill_idle_class_bytes.saturating_add(settled_win);
        let reserved = |slots| whole.bank().resident_charge(slots).unwrap();
        let prefill_slots = slots_within(
            serving_room.saturating_sub(working_set),
            (floor_slots, ceiling),
            &|s| Ok::<_, std::convert::Infallible>(reserved(s)),
        )
        .unwrap();
        let evicted_bytes = reserved(bank.slots).saturating_sub(reserved(prefill_slots));
        let unresident_bytes = reserved(bank.max_slots()).saturating_sub(reserved(bank.slots));
        eprintln!(
            "issue #645 192GiB M5 Ultra settled: pass={} working_set={:.2}GiB serving_room={:.2}GiB ({:.1}%) slots={}/{} ({:.1}%) prefill_slots={}/{} ({:.1}%) evicted={:.2}GiB unresident={:.2}GiB",
            bank.pass.get(),
            working_set as f64 / (1024.0 * 1024.0 * 1024.0),
            serving_room as f64 / (1024.0 * 1024.0 * 1024.0),
            100.0 * working_set as f64 / serving_room as f64,
            bank.slots,
            bank.max_slots(),
            100.0 * bank.slots as f64 / bank.max_slots() as f64,
            prefill_slots,
            bank.slots,
            100.0 * prefill_slots as f64 / bank.slots as f64,
            evicted_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            unresident_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert!(
            u128::from(working_set) * 10 <= u128::from(serving_room) * 3,
            "prompt working set ({working_set}) must stay <= 30% of serving_room ({serving_room})"
        );
        assert!(
            u128::from(prefill_slots) * 10 >= u128::from(bank.slots) * 7,
            "prefill must retain >= 70% of settled bank slots ({prefill_slots} vs {})",
            bank.slots
        );
        assert!(
            u128::from(evicted_bytes) * 2 <= u128::from(unresident_bytes),
            "2 * prefill eviction ({}) must not exceed unresident expert bytes ({unresident_bytes})",
            evicted_bytes * 2
        );
    }

    /// Regression for BUG-057: on unified-memory Metal (`unified_host_ram.is_some()`),
    /// when a streamable MoE's `resident_device` alone fits `budget.device.available`
    /// by a small margin while `resident_device + host` exceeds `budget.device.available`,
    /// `ExecutionPlanDraft::placed()` must reject `Whole` (`Placed::Short`) and
    /// `Unplaced::streamed()` must cleanly select a `Streamed` expert bank instead of
    /// over-admitting `Resident` and failing `target import in host-ram`.
    /// Conversely, when `budget.device.available` genuinely covers `resident_device + host`,
    /// `ExecutionPlanDraft::placed()` admits `Placed::Whole`.
    #[test]
    fn bug057_unified_metal_moe_rejects_resident_when_device_plus_host_exceeds_budget_and_selects_streamed() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::m4_pro(),
            BackendName::Metal,
            0,
            seismic::GraphCost::None,
        );
        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 64,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        // Measure the exact resident plan's unified `device` and `host` demands on Metal.
        let resident = draft.held_whole_at(&definition, 1).unwrap();
        let charge = resident.memory_charge(&definition).unwrap();
        let crate::StoreDemands::Unified { device: resident_device, host: resident_host } = charge
            .resident_store_demands(&topology, resident.device().executor(), false)
            .unwrap()
        else {
            panic!("Metal must produce StoreDemands::Unified");
        };
        assert!(
            resident_host > 0,
            "unified Metal fixture must have non-zero host bytes ({resident_host})"
        );
        let resident_total = resident_device + resident_host;

        // 1. Tight wired budget: strictly between `resident_device` (+1 MiB margin)
        //    and `resident_device + resident_host`, with generous physical host RAM
        //    (`unified_host_ram = resident_total + 4 GiB`).
        //    Previously, `for_streamable_whole()` left `unified_host_ram` intact and
        //    omitted `host`, over-admitting `Resident` by 1 MiB.
        let tight_wired = resident_device + (1 << 20).min(resident_host / 2);
        assert!(tight_wired > resident_device && tight_wired < resident_total);
        let tight_budget = super::MemoryBudget::fixed(tight_wired, None)
            .with_unified_host_ram(resident_total + (4 << 30))
            .credit_own_host_footprint(resident_host);
        let placed = draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &tight_budget)
            .unwrap();
        let Placed::Short(unplaced) = placed else {
            panic!(
                "tight Metal budget ({tight_wired} < device+host {resident_total}) must reject Whole/Resident and fall back to Streamed"
            );
        };
        let streamed = unplaced
            .streamed(&definition, &synthetic(), &tight_budget)
            .expect("streamed fallback must plan cleanly");
        let bank = streamed
            .draft()
            .load()
            .expert_bank()
            .expect("streamed fallback must hold an expert bank");
        assert!(
            bank.slots < bank.max_slots(),
            "streamed bank must stream ({} < {} slots)",
            bank.slots,
            bank.max_slots()
        );

        // 2. Roomy wired budget: covers `resident_device + resident_host` cleanly
        //    -> `placed()` admits `Placed::Whole`.
        let roomy_budget = super::MemoryBudget::fixed(resident_total + (64 << 20), None)
            .with_unified_host_ram(resident_total + (4 << 30));
        let roomy = draft
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &roomy_budget)
            .unwrap();
        assert!(
            matches!(roomy, Placed::Whole(_)),
            "Metal budget covering device+host ({resident_total}) must admit Whole cleanly"
        );
    }

    /// Regression for #458: Windows 11 Radeon 780M 3-heap iGPU (12.64 GB unmapped
    /// `DL` heap 0, 6.32 GB mapped shared heap 1, 256 MiB `DL|HV|HC` BAR heap 2):
    /// - `upload_covers_device_memory` is false on 3-heap 780M (and true on ReBAR
    ///   `strix_halo_windows` and unified `m4_pro`).
    /// - `MemoryBudget::of_selected_stable` exposes ~18.01 GiB (`heap[0] + heap[1]`
    ///   budgets, excluding the 256 MiB BAR window), so a model exceeding `heap[0]`
    ///   fits `Placed::Whole` while an oversized MoE settles `Streamed` with
    ///   `mapped_bank == false`, `bank_contract == DeviceOnly`, `lent_contract == Upload`,
    ///   empty `tables`, and bounded conveyor `upload + shared` demand within `heap[1]`.
    #[test]
    fn radeon_780m_3heap_resident_and_streamed_avoid_bar_window() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };

        let (m4_topo, _, m4_dev) = recorded(
            seismic::fixtures::recorded::m4_pro(),
            BackendName::Metal,
            0,
            seismic::GraphCost::None,
        );
        assert!(m4_topo.upload_covers_device_memory(&m4_dev.info));

        let (strix_topo, _, strix_dev) = recorded(
            seismic::fixtures::recorded::strix_halo_windows(),
            BackendName::Vulkan,
            0,
            seismic::GraphCost::None,
        );
        assert!(strix_topo.upload_covers_device_memory(&strix_dev.info));

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::radeon_780m_windows(),
            BackendName::Vulkan,
            0,
            seismic::GraphCost::None,
        );
        assert!(!topology.upload_covers_device_memory(&device.info));

        let budget = super::MemoryBudget::of_selected_stable(&device).unwrap();
        let expected_budget = seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[0]
            + seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[1];
        assert!(
            budget.capacity() > seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[0]
                && budget.capacity() <= expected_budget,
            "3-heap 780M budget ({}) must reach heap[0]+heap[1] ({expected_budget}) without BAR heap[2]",
            budget.capacity(),
        );

        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 64,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        // Resident placement succeeds cleanly under the ~18 GiB stable room.
        assert!(
            matches!(
                draft.clone().placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &budget).unwrap(),
                Placed::Whole(_)
            ),
            "resident model fitting inside heap[0]+heap[1] must admit Placed::Whole"
        );

        // Streamed fallback (simulating ~20 GiB Qwen4 exceeding capacity -> partial bank):
        // routes `bank_stores` to `DeviceOnly` (`heap[0]`), keeps `Conveyor` on
        // `Upload` (`heap[1]`), skips banked tables, and keeps `upload + shared`
        // bounded well inside `heap[1]` (`6.00 GB` budget).
        let cap = draft.load().weight_bytes().unwrap() * 3 / 4;
        let streamed = draft
            .streaming::<AssessmentMemoryCharge>(&definition, Some(super::WeightBound::Cap(cap)), &budget)
            .unwrap()
            .streamed(&definition, &synthetic(), &budget)
            .expect("partial streamed fallback on 3-heap 780M must settle cleanly");
        let bank = streamed.draft().load().expert_bank().unwrap();
        assert!(!bank.whole() && bank.slots < bank.max_slots());
        assert_eq!(bank.placer(), crate::planning::Placer::Bank);
        assert!(!bank.mapped_bank);
        assert_eq!(bank.bank_contract(), seismic::Contract::DeviceOnly);
        assert_eq!(bank.lent_contract(crate::BankTier::Bank), seismic::Contract::Upload);
        assert!(bank.tables.is_empty());
        let upload_plus_shared = streamed.charge().weight_demand.upload
            + streamed.charge().weight_demand.shared
            + streamed.charge().idle_class_demand.upload
            + streamed.charge().idle_class_demand.shared;
        assert!(
            upload_plus_shared < seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[1],
            "conveyor + shared ({upload_plus_shared}) must fit inside heap[1] ({})",
            seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[1],
        );
    }

    /// Regression for #630: Windows 11 ARM64 RTX Spark N1X (`sm_121`, 96 GiB DXGI
    /// GPU carve-out + 30.5 GiB Windows host RAM):
    /// - `upload_covers_device_memory` is `false` on split-carveout N1X (while
    ///   remaining `true` on non-carveout Linux GB10).
    /// - Streamed MoE settlement places `bank_stores` on `Contract::DeviceOnly`
    ///   (`cuMemAlloc` in the 96 GiB GPU pool, `mapped_bank == false`), skipping
    ///   host-RAM `BankTable`s and keeping host-pinned `upload + shared` tiny so
    ///   bank growth never exhausts Windows's 30.5 GiB host RAM.
    /// - Configuring `--ram-max 24GiB` clamps `MemoryBudget` capacity and available
    ///   budget to `<= 24 GiB` (never `24 + 96 = 120 GiB`).
    #[test]
    fn rtx_spark_n1x_windows_routes_bank_to_device_only_and_enforces_ram_max() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };
        const GIB: u64 = 1 << 30;

        let (gb10_topo, _, gb10_dev) = recorded(
            seismic::fixtures::recorded::gb10(),
            BackendName::Cuda,
            0,
            seismic::GraphCost::None,
        );
        assert!(gb10_topo.upload_covers_device_memory(&gb10_dev.info));

        let (topology, status, device) = recorded(
            seismic::fixtures::recorded::rtx_spark_n1x_windows(),
            BackendName::Cuda,
            0,
            seismic::GraphCost::None,
        );
        assert!(topology.shared_ranges_lie_in_device_memory(&device.info));
        assert!(!topology.upload_covers_device_memory(&device.info));

        let budget = super::MemoryBudget::of_selected_stable(&device).unwrap();
        assert!(
            budget.capacity() > seismic::fixtures::RTX_SPARK_N1X_WINDOWS_DEDICATED,
            "uncapped N1X stable budget ({}) must span past 96 GiB GPU carve-out",
            budget.capacity(),
        );

        // `--ram-max 24GiB` MUST clamp both stable and live budgets to <= 24 GiB.
        let mut capped_status = status.clone();
        capped_status.sample.host.user_cap = Some(24 * GIB);
        capped_status.sample.memory_limits.host.max_bytes = Some(24 * GIB);
        let capped_stable =
            super::MemoryBudget::stable(&topology, &device.info, &capped_status).unwrap();
        assert!(
            capped_stable.capacity() <= 24 * GIB && capped_stable.available() <= 24 * GIB,
            "N1X --ram-max 24GiB stable budget must be <= 24 GiB, got cap={} avail={}",
            capped_stable.capacity(),
            capped_stable.available(),
        );
        let capped_live =
            super::MemoryBudget::live_status(&topology, &device.info, &capped_status).unwrap();
        assert!(
            capped_live.capacity() <= 24 * GIB && capped_live.available() <= 24 * GIB,
            "N1X --ram-max 24GiB live budget must be <= 24 GiB, got cap={} avail={}",
            capped_live.capacity(),
            capped_live.available(),
        );

        let definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 64,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        });
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        let cap = draft.load().weight_bytes().unwrap() * 3 / 4;
        let streamed = draft
            .streaming::<AssessmentMemoryCharge>(&definition, Some(super::WeightBound::Cap(cap)), &budget)
            .unwrap()
            .streamed(&definition, &synthetic(), &budget)
            .expect("streamed MoE on Windows RTX Spark N1X must settle cleanly");
        let bank = streamed.draft().load().expert_bank().unwrap();
        assert_eq!(bank.placer(), crate::planning::Placer::Bank);
        assert!(!bank.mapped_bank);
        assert_eq!(bank.bank_contract(), seismic::Contract::DeviceOnly);
        assert!(bank.tables.is_empty());
        let host_pinned = streamed.charge().weight_demand.upload
            + streamed.charge().weight_demand.shared
            + streamed.charge().idle_class_demand.upload
            + streamed.charge().idle_class_demand.shared;
        assert!(
            host_pinned < seismic::fixtures::RTX_SPARK_N1X_WINDOWS_HOST / 4,
            "host-pinned upload+shared ({host_pinned}) must stay small relative to 30.5 GiB Windows host RAM",
        );
    }

    /// Issue #568 Pillar 3 (Planning & Admission `max_allocation_bytes` governance):
    /// when a model's `M = 512` `prefill_arena` exceeds a device's
    /// `max_allocation_bytes` while a smaller `row_classes` bucket fits,
    /// `ExecutionPlanDraft::placed` must step `max_prefill_rows` & `max_launch_rows`
    /// down along `row_classes` to admit `Placed::Whole` instead of failing with a
    /// single-allocation shortfall, AND `ResourcePlan::largest_single_allocation()`
    /// must enforce the exact same bound. When `max_allocation_bytes` fits full
    /// `M = 512`, `max_prefill_rows` stays untouched.
    #[test]
    fn placed_steps_down_max_prefill_rows_when_prefill_arena_exceeds_max_allocation() {
        use crate::planning::fixtures::{LIMITS, fixture_definition_of, fixture_manifest};

        let mut definition = fixture_definition_of(16_384);
        definition.decoder.context_limit = 4096;
        let manifest = fixture_manifest(&definition);

        // Measure the exact `M = 512` and `M = 64` largest single allocations on a roomy device.
        let (_, _, roomy_device) = recorded(
            seismic::fixtures::recorded::strix_halo_windows(),
            BackendName::Vulkan,
            0,
            seismic::GraphCost::None,
        );
        let roomy_draft = ExecutionPlanner::prepare(
            &roomy_device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();

        // 1. Roomy device: keeps full `max_prefill_rows` untouched.
        let roomy_budget = super::MemoryBudget::fixed(64 << 30, None);
        let Placed::Whole(roomy_placed) = roomy_draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &roomy_budget)
            .unwrap()
        else {
            panic!("roomy device must admit Placed::Whole");
        };
        assert_eq!(
            roomy_placed.draft().policy().limits().max_prefill_rows,
            LIMITS.max_prefill_rows,
            "roomy device must preserve full max_prefill_rows"
        );

        let max_512 = roomy_placed.charge().largest_single_allocation_bytes;
        let max_64 = roomy_draft
            .with_prefill_rows_cap(64)
            .memory_charge(&definition)
            .unwrap()
            .largest_single_allocation_bytes;
        assert!(
            max_512 > max_64,
            "fixture must scale largest_single_allocation_bytes with max_prefill_rows (512={max_512}, 64={max_64})"
        );

        // 2. Tight `max_allocation_bytes` strictly between `max_64` (which already
        //    covers every weight, state pool block, and M=64 workspace) and `max_512`.
        let tight_max_alloc = max_64 + (max_512 - max_64) / 2;
        let mut reports = seismic::fixtures::strix_halo_windows();
        reports.vulkan[0].max_allocation = tight_max_alloc;
        let (_, _, tight_device) = recorded(
            seismic::fixtures::topology(&reports),
            BackendName::Vulkan,
            0,
            seismic::GraphCost::None,
        );
        assert_eq!(tight_device.info.limits().max_allocation.bytes(), tight_max_alloc);

        let tight_draft = ExecutionPlanner::prepare(
            &tight_device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let tight_budget = super::MemoryBudget::of_selected_stable(&tight_device).unwrap();
        assert_eq!(tight_budget.max_allocation_bytes, tight_max_alloc);
        let Placed::Whole(tight_placed) = tight_draft
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &tight_budget)
            .unwrap()
        else {
            panic!("tight max_allocation_bytes must step down max_prefill_rows and admit Placed::Whole");
        };
        let stepped_rows = tight_placed.draft().policy().limits().max_prefill_rows;
        assert!(
            stepped_rows < LIMITS.max_prefill_rows,
            "max_prefill_rows must step down below {} (got {stepped_rows})",
            LIMITS.max_prefill_rows
        );
        assert!(
            tight_placed.charge().largest_single_allocation_bytes <= tight_max_alloc,
            "stepped plan largest_single_allocation_bytes ({}) must fit tight_max_alloc ({tight_max_alloc})",
            tight_placed.charge().largest_single_allocation_bytes
        );
    }

    /// Regression: two-stage `streaming()` (unpriced) -> `streamed()` (priced)
    /// must delegate `BankPaths::Unpriced -> Priced` ceiling promotion to
    /// `bank_ceiling(..., Some(prices))` so when priced read-ahead staging
    /// pushes the unpriced window's floor over a tight `WeightBound::Cap`
    /// (e.g. a 2-group 256-expert model on CUDA's 2 MiB VMM block plateau),
    /// `window_ladder` steps down `window_slots` instead of refusing with
    /// `PlanError::WeightBound`.
    #[test]
    fn streaming_then_streamed_steps_down_window_when_priced_paths_exceed_weight_cap() {
        use crate::planning::fixtures::{descriptor, fixture_definition_of, relaid_manifest, streamed_experts_manifest};
        use magnitude_family_contracts::{
            ActivationFunction, ExpertSelection, FeedForwardUp, Operator, RouteNormalization, RoutedFfn, Router,
            RouterInput, ScoreFunction, SharedExpert, SharedExpertGate,
        };

        let (_, _, device) = recorded(seismic::fixtures::recorded::rtx3090(), BackendName::Cuda, 64 << 30, RTX3090_CUDA_GRAPHS);
        let (features, hidden, experts) = (512u64, 512u64, 256u64);
        let silu = |gate: &str, up: &str, extents: &[u64]| FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate: descriptor(gate, extents),
            up: descriptor(up, extents),
        };
        let ffn = |block: u64| {
            let name = |part: &str| format!("blk.{block}.{part}");
            Operator::RoutedFfn(Box::new(RoutedFfn {
                experts,
                selected: 2,
                intermediate: features,
                routed_input: None,
                router: Router {
                    weight: descriptor(&name("ffn_gate_inp"), &[experts, hidden]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Softmax,
                    selection: ExpertSelection::TopK {
                        bias: None,
                        bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    normalization: RouteNormalization::Sum,
                    scale: 1.0,
                },
                expert_up: silu(&name("ffn_gate_exps"), &name("ffn_up_exps"), &[experts, features, hidden]),
                expert_down: descriptor(&name("ffn_down_exps"), &[experts, hidden, features]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: Some(SharedExpert {
                    intermediate: features,
                    up: silu(&name("ffn_gate_shexp"), &name("ffn_up_shexp"), &[features, hidden]),
                    down: descriptor(&name("ffn_down_shexp"), &[hidden, features]),
                    gate: SharedExpertGate::Sigmoid(descriptor(&name("ffn_gate_inp_shexp"), &[hidden])),
                    output_norm: None,
                    input_basis: None,
                }),
            }))
        };
        let mut definition = fixture_definition_of(hidden);
        let blocks = &mut definition.decoder.blocks;
        blocks.extend([blocks[0].clone(), blocks[0].clone()]);
        for (block, layer) in blocks.iter_mut().enumerate() {
            layer.sublayers[1].op = ffn(block as u64);
        }
        let manifest = relaid_manifest(
            streamed_experts_manifest(&definition),
            &["blk.1.ffn_down_exps".to_owned()],
            magnitude_artifacts::gguf::Encoding::Q4_0,
            18,
        );
        let limits = crate::ResourceLimits {
            max_launch_rows: 2,
            max_prefill_rows: 2,
            max_launch_slots: 2,
            max_selected_rows: 2,
            max_drafting_slots: 2,
            exported_logits_rows: 0,
            max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let plan = |bound: Option<crate::WeightBound>| {
            let prepared = ExecutionPlanner::prepare(
                &device,
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
            )
            .unwrap();
            let room = super::MemoryBudget::of_stable(prepared.device()).unwrap();
            prepared
                .streaming::<AssessmentMemoryCharge>(&definition, bound, &room)
                .unwrap()
                .streamed(&definition, &synthetic(), &room)
                .unwrap()
                .into_draft()
        };

        let whole = plan(None);
        let bank = whole.load().expert_bank().expect("routed load banks its experts");
        // Set `WeightBound::Cap` just below the full-window priced floor so
        // `streaming -> streamed` must step down `window_slots` instead of
        // refusing with `PlanError::WeightBound`.
        let full_window_floor_bytes = whole
            .load()
            .clone()
            .with_bank_slots(bank.floor(), bank.ceiling)
            .unwrap()
            .weight_bytes()
            .unwrap();
        let cap = full_window_floor_bytes.saturating_sub(1);
        let capped = plan(Some(crate::WeightBound::Cap(cap)));
        let capped_bank = capped.load().expert_bank().expect("capped load banks its experts");
        assert!(capped_bank.window_slots() < bank.window_slots(), "priced streaming must step down window_slots to satisfy WeightBound::Cap");
        assert!(capped_bank.slots < experts, "capped bank must be partial ({} < {experts})", capped_bank.slots);
        assert!(
            capped.load().weight_bytes().unwrap() <= cap,
            "capped load weight_bytes ({}) must respect WeightBound::Cap({cap})",
            capped.load().weight_bytes().unwrap(),
        );
    }

    /// Regression: on a discrete GPU (`host.is_some()`), when external GPU
    /// processes hold VRAM below structural capacity (`live_below_capacity()`),
    /// `try_place_whole_streamable` must NEVER admit `WholeForm::Resident` via
    /// `startup_fallback` above live VRAM. External discrete VRAM is not
    /// OS-reclaimable page cache, so locking all experts resident above live
    /// headroom leaves no room for KV cache or the elastic prefill arena
    /// (causing `prefill_16k` OOMs) instead of stepping down or streaming.
    #[test]
    fn discrete_streamable_moe_never_takes_startup_fallback_above_live_vram() {
        use crate::planning::fixtures::{descriptor, fixture_definition_of, streamed_experts_manifest};
        use magnitude_family_contracts::{
            ActivationFunction, ExpertSelection, FeedForwardUp, Operator, RouteNormalization, RoutedFfn, Router,
            RouterInput, ScoreFunction,
        };

        let (_, _, device) = recorded(seismic::fixtures::recorded::rtx3090(), BackendName::Cuda, 64 << 30, RTX3090_CUDA_GRAPHS);
        let (features, hidden, experts) = (512u64, 512u64, 64u64);
        let ffn = |block: u64| {
            let name = |part: &str| format!("blk.{block}.{part}");
            Operator::RoutedFfn(Box::new(RoutedFfn {
                experts,
                selected: 2,
                intermediate: features,
                routed_input: None,
                router: Router {
                    weight: descriptor(&name("ffn_gate_inp"), &[experts, hidden]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Softmax,
                    selection: ExpertSelection::TopK {
                        bias: None,
                        bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    normalization: RouteNormalization::Sum,
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: descriptor(&name("ffn_gate_exps"), &[experts, features, hidden]),
                    up: descriptor(&name("ffn_up_exps"), &[experts, features, hidden]),
                },
                expert_down: descriptor(&name("ffn_down_exps"), &[experts, hidden, features]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: None,
            }))
        };
        let mut definition = fixture_definition_of(hidden);
        definition.decoder.context_limit = 262_144;
        let blocks = &mut definition.decoder.blocks;
        let first = blocks[0].clone();
        blocks.extend(std::iter::repeat_n(first, 7));
        for (block, layer) in blocks.iter_mut().enumerate() {
            layer.sublayers[1].op = ffn(block as u64);
        }
        let manifest = streamed_experts_manifest(&definition);
        let limits = crate::ResourceLimits {
            max_launch_rows: 16,
            max_prefill_rows: 256,
            max_launch_slots: 1,
            max_selected_rows: 16,
            max_drafting_slots: 1,
            exported_logits_rows: 0,
            max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let prepared = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();
        let stable_budget = super::MemoryBudget::of_stable(prepared.device()).unwrap();
        let resident = prepared.held_whole_at(&definition, 1).unwrap();
        let resident_charge = resident.memory_charge(&definition).unwrap();
        let resident_dev = resident_charge
            .resident_store_demands(prepared.device().topology(), prepared.device().executor(), true)
            .unwrap()
            .allocation_bytes();
        let startup_dev = resident_charge
            .startup_store_demands(prepared.device().topology(), prepared.device().executor())
            .unwrap()
            .allocation_bytes();
        assert!(
            resident_dev > startup_dev,
            "fixture must have resident demand ({resident_dev}) > startup demand ({startup_dev})"
        );
        // Simulate a discrete GPU whose structural capacity easily holds the
        // full resident workload, while an external GPU process holds enough
        // VRAM to put live headroom strictly between `startup_dev` and `resident_dev`.
        let mut tight_live = stable_budget;
        tight_live.device.capacity = resident_dev + (512 << 20);
        tight_live.device.available = startup_dev + (resident_dev - startup_dev) / 2;
        assert!(tight_live.host.is_some(), "RTX 3090 CUDA must be a discrete Split budget");
        assert!(tight_live.live_below_capacity());

        let placed = prepared
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &tight_live)
            .unwrap();
        match placed {
            Placed::Whole(whole) => {
                let fit = tight_live
                    .for_streamable_whole()
                    .fit_whole_resident(whole.draft(), whole.charge(), 1)
                    .unwrap();
                assert!(
                    fit.short.is_none(),
                    "discrete GPU Whole placement must fit full resident demand against live VRAM (short={:?}, needed={}, avail={})",
                    fit.short,
                    fit.needed,
                    fit.available,
                );
            }
            Placed::Short(_) => {}
        }
    }

    /// Regression for Finding B (M5 Pro 48 GB `qwen3.8` `FloorShort { over: 1.83 GB }`):
    /// when a streamable MoE misses elastic `WholeForm::Bank` and inelastic
    /// `WholeForm::Resident` (`dev_bank_cache == 0`) only has ~300 MiB margin
    /// below `whole_budget`, `placed()` MUST reject inelastic `WholeForm::Resident`
    /// and fall back to elastic `PlanForm::Streamed` (holding nearly all experts
    /// with full `FloorShort` immunity), while models with ample headroom
    /// exceeding the inelastic cushion still admit `Whole` cleanly.
    #[test]
    fn streamable_moe_requires_inelastic_cushion_for_whole_resident_fallback() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, mixed_quant_moe_fixture_manifest, routed_fixture_definition,
        };

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let (topology, _, device) = recorded(
            seismic::fixtures::recorded::m4_pro(),
            BackendName::Metal,
            0,
            seismic::GraphCost::None,
        );
        // Large mixed-quant MoE on a 48 GB unified Mac (~44 GB weights: 128
        // layers, 128 experts, intermediate 512) with tied embedding/output
        // (so `with_streamed_embedding` does not drop 622 MiB behind the tight
        // WholeForm::Bank vs WholeForm::Resident band) where the expert bank's
        // pool-block, record-table, and directory overhead across 128 layers
        // exceeds `WholeForm::Resident`'s single-layer expert upload peak even
        // after front-loading oversized weights (#828).
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 128,
            experts: 128,
            selected: 8,
            hidden: 2048,
            intermediate: 512,
        });
        // Real Qwen3.8-scale vocabulary (`151,936`), tied with `output`.
        definition.decoder.vocabulary = 151_936;
        definition.decoder.entry.embedding.shape[0] = 151_936;
        definition.decoder.exit.output = definition.decoder.entry.embedding.clone();
        definition.decoder.context_limit = 8192;
        let manifest = mixed_quant_moe_fixture_manifest(&definition);
        let mut limits = LIMITS;
        limits.max_prefill_rows = limits.max_launch_rows;
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();

        // Measure exact `WholeForm::Resident` vs `WholeForm::Bank` unified
        // demand at both full `max_prefill_rows` (512) and the exact
        // `WHOLE_PREFILL_ROWS_FLOOR` (256) step-down that `placed()` tries
        // before giving up on Whole placement, so the tight budget genuinely
        // misses elastic `WholeForm::Bank` at both 512 and 256 rows while
        // sitting above inelastic `WholeForm::Resident` at both 512 and 256 rows.
        let resident = draft.held_whole_at(&definition, 1).unwrap();
        let resident_charge = resident.memory_charge(&definition).unwrap();
        let resident_total = resident_charge
            .resident_store_demands(&topology, resident.device().executor(), true)
            .unwrap()
            .allocation_bytes();

        let ceiling = draft
            .bank_ceiling(
                &definition,
                HeldBound::of(None, 48 * GIB),
                Some(&synthetic()),
            )
            .unwrap()
            .expect("streamable MoE has bank ceiling");
        let whole_bank = ceiling
            .whole
            .resized(
                ceiling.whole.bank().max_slots(),
                ceiling.whole.bank().max_slots(),
                PassLaunches::FLOOR,
            )
            .unwrap();
        let whole_bank_total = whole_bank
            .memory_charge(&definition)
            .unwrap()
            .store_demands(&topology, whole_bank.device().executor())
            .unwrap()
            .allocation_bytes();

        let min_draft = draft.with_prefill_rows_cap(256);
        let min_resident = min_draft.held_whole_at(&definition, 1).unwrap();
        let min_resident_charge = min_resident.memory_charge(&definition).unwrap();
        let min_resident_total = min_resident_charge
            .resident_store_demands(&topology, min_resident.device().executor(), true)
            .unwrap()
            .allocation_bytes();
        let stepped_places =
            prompt_places_at(min_draft.policy().limits(), definition.decoder.context_limit).max(1);
        let stepped_whole_bank = ceiling
            .whole
            .with_prefill_rows_cap(256)
            .with_chain(stepped_places)
            .unwrap()
            .resized(
                ceiling.whole.bank().max_slots(),
                ceiling.whole.bank().max_slots(),
                PassLaunches::FLOOR,
            )
            .unwrap();
        let stepped_whole_bank_total = stepped_whole_bank
            .memory_charge(&definition)
            .unwrap()
            .store_demands(&topology, stepped_whole_bank.device().executor())
            .unwrap()
            .allocation_bytes();
        let min_whole_bank_total = whole_bank_total.min(stepped_whole_bank_total);

        assert!(
            min_whole_bank_total > resident_total && resident_total >= min_resident_total,
            "fixture must model WholeForm::Bank@floor ({min_whole_bank_total}) > WholeForm::Resident@512 ({resident_total}) >= WholeForm::Resident@256 ({min_resident_total})"
        );

        // 1. Model M5 Pro 48 GB `qwen3.8`: `whole_budget` sits below
        //    `WholeForm::Bank` (even after `WHOLE_PREFILL_ROWS_FLOOR = 256`
        //    step-down) while sitting above inelastic `WholeForm::Resident`
        //    with only ~100 MiB margin (far less than the ~2 GiB cushion).
        let tight_avail = resident_total + (min_whole_bank_total - resident_total) / 2;
        let tight_margin = tight_avail - min_resident_total;
        assert!(
            tight_avail > resident_total && tight_avail < min_whole_bank_total,
            "tight_avail={tight_avail} must sit between resident@512={resident_total} and bank_min={min_whole_bank_total}"
        );
        let mut tight_budget = super::MemoryBudget::fixed(48 * GIB, None)
            .with_unified_host_ram(48 * GIB);
        tight_budget.device.available = tight_avail;
        tight_budget.unified_host_ram.as_mut().unwrap().available = tight_avail;
        assert!(
            tight_budget.streamable_resident_cushion_bytes() > tight_margin,
            "48 GiB store cushion ({}) must exceed tight margin ({tight_margin})",
            tight_budget.streamable_resident_cushion_bytes(),
        );
        assert!(
            tight_budget
                .for_streamable_resident()
                .fit_whole_resident(&min_resident, &min_resident_charge, 1)
                .unwrap()
                .short
                .is_some(),
            "inelastic WholeForm::Resident with only {tight_margin} B margin must be rejected"
        );

        let placed = draft
            .clone()
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &tight_budget)
            .unwrap();
        let Placed::Short(unplaced) = placed else {
            let Placed::Whole(whole) = placed else {
                unreachable!();
            };
            panic!(
                "tight 48 GiB Metal budget (avail={tight_avail}, resident@512={resident_total}, resident@256={min_resident_total}, bank@512={whole_bank_total}, bank@256={stepped_whole_bank_total}, margin={tight_margin}) must reject inelastic WholeForm::Resident and select Streamed, got Whole(bank={}, prefill_rows={})",
                whole.draft().load().expert_bank().is_some(),
                whole.draft().policy().limits().max_prefill_rows,
            );
        };
        let streamed = unplaced
            .streamed(&definition, &synthetic(), &tight_budget)
            .expect("streamed fallback must settle cleanly");
        let bank = streamed
            .draft()
            .load()
            .expert_bank()
            .expect("streamed fallback must hold an elastic expert bank");
        assert!(
            bank.slots < bank.max_slots(),
            "streamed fallback must be elastic ({} < {} slots)",
            bank.slots,
            bank.max_slots(),
        );

        // 2. When headroom genuinely exceeds `WholeForm::Resident + cushion`
        //    (e.g. a 25 GB model on 48 GB), both `for_streamable_resident` and
        //    `placed()` admit `Whole` cleanly.
        let cushion = tight_budget.streamable_resident_cushion_bytes();
        let mut roomy_budget = super::MemoryBudget::fixed(48 * GIB, None)
            .with_unified_host_ram(48 * GIB);
        roomy_budget.device.available = resident_total + cushion + 128 * MIB;
        assert!(
            roomy_budget
                .for_streamable_resident()
                .fit_whole_resident(&resident, &resident_charge, 1)
                .unwrap()
                .short
                .is_none(),
            "ample headroom beyond resident + cushion ({resident_total} + {cushion}) must fit WholeForm::Resident"
        );
        let roomy_placed = draft
            .placed::<AssessmentMemoryCharge>(&definition, None, &synthetic(), &roomy_budget)
            .unwrap();
        assert!(
            matches!(roomy_placed, Placed::Whole(_)),
            "ample headroom beyond resident + cushion ({resident_total} + {cushion}) must still admit Whole cleanly",
        );
    }

    #[test]
    fn of11_causal_mtp_uses_target_kv_codec_and_caps_streamed_drafting_slots() {
        let mut definition = crate::planning::fixtures::with_mtp_head(
            crate::planning::fixtures::fixture_definition(),
        );
        definition.decoder.context_limit = 65_536;
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let mtp = PlannedMethod::Mtp {
            greedy_proposals: 3,
            sampled_proposals: 3,
            widths: crate::DraftWidths::Adaptive,
        };
        let mut limits = crate::planning::fixtures::LIMITS;
        limits.max_drafting_slots = 16;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            seismic::Layout::Rows16,
            mtp,
            limits,
        )
        .unwrap();
        // 1. Causal MTP head KV layout must match target's AffineK8V4 codec rather than Dense BF16.
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            mtp,
            KvCodec::AffineK8V4,
            limits,
            crate::ResourceCapacity {
                domain_bytes: 4 * 1024 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let (_, _, head_history, _, _, _) = state.into_layout_parts();
        let head_comp = &head_history[0].components()[0];
        assert_eq!(
            head_comp.codec.encoding(),
            magnitude_state::HistoryEncoding::Affine,
            "O4-1/O2-1: causal MTP head attention must use target AffineK8V4 KV codec, got {:?}",
            head_comp.codec
        );
        // 2. Program plan's Head attention slot must also use AffineK8V4.
        let programs = load.program_plan(&definition, KvCodec::AffineK8V4).unwrap();
        let head_slot = programs.head().unwrap().blocks()[0];
        assert_eq!(
            head_slot.attention.history.encoding(),
            magnitude_state::HistoryEncoding::Affine,
            "causal MTP head program plan must use AffineK8V4 attention codec"
        );
    }
}
