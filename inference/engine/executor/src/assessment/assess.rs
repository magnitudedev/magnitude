//! One complete model assessment, from headers and the allocation-free
//! execution plan draft, as two questions with one owner each: whether the
//! standard workload fits ([`assess_execution_fit`]: the clean-load charge
//! against every domain the load touches, `DoesNotFit` naming the domain
//! with the largest deficit), and how fast a fitting model decodes
//! ([`estimate_execution`]: its per-call decode demand over the executor's
//! measured kernel costs).

use super::demand::{DecodeDemand, DraftDemand};
use super::estimate::{estimate_decode_speculative, performance_depths, PerformanceEstimate};
use magnitude_cost_model::{Census, DraftCensus, LaunchPrices, TargetCensus};
use seismic::measure::pricing::Pricing;
use super::executor_costs::ExecutorCosts;
use magnitude_cost_model::HeldSlots;
use super::AssessmentError;
use crate::memory::ClaimDemand;
use crate::platform::{DomainRole, ReleaseRate};
use crate::{
    AssessmentFitVerdict, AssessmentGraphResourceBounds, AssessmentHeaderBounds,
    AssessmentMemoryCharge, AttestedPrograms, DeviceProcessBytes, ExecutionPlanDraft,
    HostProcessBytes, ResourceCapacity, ResourcePlanner, UndraftedBounds,
};
use magnitude_family_contracts::ModelDefinition;
use seismic::{DeviceTopology, Executor, Status, StoreId};
use std::num::NonZeroU64;

/// Engine inputs to one assessment. No service profile or model identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssessmentRequest {
    /// The context the model is served at: its supported maximum or a
    /// served tier below it, the depth of the standard workload's
    /// conversations and the deepest decode estimated.
    pub context_limit: u32,
    /// Requested decode-speed depths before filtering.
    pub performance_depths: Vec<u32>,
    /// The conversations decoding together: the serving profile's decode
    /// concurrency.
    pub sequences: u32,
    pub release: ReleaseRate,
}

/// Fit of the standard workload in one memory domain the load touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainFit {
    pub role: DomainRole,
    pub domain: StoreId,
    /// What the executor's placements can hold in the store, within the
    /// store and the grants of the paths into it.
    pub capacity_bytes: u64,
    pub required_bytes: u64,
    /// `capacity − required`.
    pub remaining_bytes: i64,
}

/// What the standard workload's required bytes hold, summed across every
/// domain the load touches (`AssessmentMemoryCharge::breakdown`): the
/// weights as the plan holds them (of a streamed plan, its bank and host
/// tier), the conversation's state at the served context, and everything
/// else the load holds (prepared programs and graphs, workspace, process
/// bytes and the loading peak).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBreakdown {
    pub weights_bytes: u64,
    pub context_bytes: u64,
    pub overhead_bytes: u64,
}

impl MemoryBreakdown {
    /// Total required bytes summed across weights, context, and overhead.
    pub fn checked_total(&self) -> Option<u64> {
        self.weights_bytes
            .checked_add(self.context_bytes)?
            .checked_add(self.overhead_bytes)
    }

    /// Construct a breakdown from `domains` and explicit `weights_bytes` /
    /// `context_bytes`, deriving `overhead_bytes` as the exact remainder so
    /// `weights_bytes + context_bytes + overhead_bytes == sum(domains.required_bytes)`
    /// holds by construction.
    pub fn from_domains(
        domains: &[DomainFit],
        weights_bytes: u64,
        context_bytes: u64,
    ) -> Result<Self, String> {
        let required_bytes = domains
            .iter()
            .try_fold(0u64, |total, domain| total.checked_add(domain.required_bytes))
            .ok_or("required bytes overflow")?;
        let overhead_bytes = required_bytes
            .checked_sub(weights_bytes)
            .and_then(|bytes| bytes.checked_sub(context_bytes))
            .ok_or("the fit requires less than the weights and state it holds")?;
        Ok(Self {
            weights_bytes,
            context_bytes,
            overhead_bytes,
        })
    }
}

/// How a fitting plan holds the model's weights as it runs, as its files
/// store them, so the four sum to the weights' stored bytes: `device_bytes`
/// held in the serving device's memory (GPU memory, or unified memory on
/// Apple silicon), `host_bytes` held in host RAM beside a discrete device,
/// `disk_bytes` the routed experts neither holds, which its misses stream
/// from the model file, and `lookup_disk_bytes` the rows of tables read by
/// row (an embedding) that the OS cannot keep in host RAM beside the plan, so
/// steps look up their few rows on disk. Rows host RAM has room for are held
/// there, in the OS file cache (`ModelLoadPlan::weight_placement`). What the
/// plan holds beside its weights (the conversation's state, graphs, buffers)
/// is its [`MemoryBreakdown`]'s, not its placement's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelPlacement {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub disk_bytes: u64,
    pub lookup_disk_bytes: u64,
}

impl ModelPlacement {
    /// The placement of `load`'s weights in a fit of `domains`: its table
    /// rows no slot holds go where the OS file cache holds them, in host RAM
    /// when its remaining room beside any linked host expert tier cache takes
    /// them all (the device's memory, of unified memory), else on disk.
    pub fn of(load: &crate::ModelLoadPlan, domains: &[DomainFit], topology: &DeviceTopology) -> Result<Self, String> {
        let crate::WeightPlacement { held, host, streamed, tables } = load.weight_placement()?;
        let host_tier_cache = load
            .expert_bank()
            .map_or(Ok(0), |bank| bank.host_cache(bank.host_slots))?;
        Self::from_parts(held, host, streamed, tables, host_tier_cache, domains, topology)
    }

    pub(crate) fn of_bank(
        stored: u64,
        tables: u64,
        bank: Option<&crate::planning::ExpertBankPlan>,
        domains: &[DomainFit],
        topology: &DeviceTopology,
    ) -> Result<Self, String> {
        let host = bank.map_or(Ok(0), crate::planning::ExpertBankPlan::host_only_bytes)?;
        let streamed = bank.map_or(Ok(0), crate::planning::ExpertBankPlan::unheld_bytes)?;
        let host_tier_cache = bank.map_or(Ok(0), |bank| bank.host_cache(bank.host_slots))?;
        let held = [host, streamed, tables]
            .into_iter()
            .try_fold(stored, u64::checked_sub)
            .ok_or("a plan's tiers hold more than its weights")?;
        Self::from_parts(held, host, streamed, tables, host_tier_cache, domains, topology)
    }

    fn from_parts(
        held: u64,
        host: u64,
        streamed: u64,
        tables: u64,
        host_tier_cache: u64,
        domains: &[DomainFit],
        topology: &DeviceTopology,
    ) -> Result<Self, String> {
        let host_ram = domains.iter().find(|domain| {
            topology.store(domain.domain).is_some_and(|store| matches!(store.kind(), seismic::StoreKind::HostRam))
        });
        // `DomainFit::remaining_bytes` on HostRam only deducts the host tier's
        // required floor, not its elastic cache (`ExpertBankPlan::host_cache`).
        // Subtract `host_tier_cache` before deciding whether lookup tables also
        // fit in the OS file cache so host RAM is never double-spent between
        // the host expert tier and lookup tables (F-051).
        let cached = host_ram.is_none_or(|domain| {
            u64::try_from(domain.remaining_bytes)
                .is_ok_and(|room| room.saturating_sub(host_tier_cache) >= tables)
        });
        let overflow = || "placement bytes overflow".to_owned();
        Ok(match (cached, host_ram.map(|domain| domain.role)) {
            (false, _) => Self { device_bytes: held, host_bytes: host, disk_bytes: streamed, lookup_disk_bytes: tables },
            (true, Some(DomainRole::Allocation)) => {
                Self { device_bytes: held.checked_add(tables).ok_or_else(overflow)?, host_bytes: host, disk_bytes: streamed, lookup_disk_bytes: 0 }
            }
            (true, _) => Self { device_bytes: held, host_bytes: host.checked_add(tables).ok_or_else(overflow)?, disk_bytes: streamed, lookup_disk_bytes: 0 },
        })
    }
}

/// Whether the standard workload fits, each verdict with its own evidence.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionAssessment {
    Fits(ExecutionFit),
    DoesNotFit(ExecutionShortfall),
}

/// The standard workload fits every domain the load touches at the served
/// context `fit_context_tokens`, requiring `breakdown` across them, placed
/// by tier as `placement`, the plan's routed experts held in `bank`, whole
/// or streamed (none for a plan that banks no experts).
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionFit {
    pub fit_context_tokens: u32,
    pub domains: Vec<DomainFit>,
    pub breakdown: MemoryBreakdown,
    pub placement: ModelPlacement,
    pub bank: Option<crate::planning::ExpertBankPlan>,
    /// Whether this fit genuinely runs at full `RunStage::Resident` speed at
    /// short contexts: always `true` for wholly resident plans, and for
    /// elastic streamed banks `true` only when `max_slots` (all experts) +
    /// this context rung's mandatory `startup_state_bytes` + 1-place prefill
    /// floor fit inside `budget.for_elastic_bank()`.
    pub short_context_resident: bool,
}

impl ExecutionFit {
    /// The streamed expert bank if this fit streams its routed experts,
    /// without cloning the bank.
    pub fn streamed_bank(&self) -> Option<&crate::planning::ExpertBankPlan> {
        self.bank.as_ref().filter(|bank| !bank.whole())
    }

    /// Whether this fit executes at full `RunStage::Resident` speed at short
    /// contexts: either planned wholly resident (`streamed_bank().is_none()`),
    /// or an elastic bank verified to hold every expert beside this rung's
    /// mandatory startup state and 1-place prefill floor inside the elastic
    /// bank budget, settling to 100% VRAM (`POLICY_WHOLE = 1`) after startup
    /// and streaming only if actual KV grows past resident headroom.
    pub fn runs_resident_at_short_context(&self) -> bool {
        self.short_context_resident
    }

    /// How the fit holds its routed experts ([`Residency::of_bank`]).
    pub fn residency(&self) -> Residency {
        Residency::of_bank(self.bank.as_ref())
    }

    /// Per-layer `(vram, host)` expert-bank holdings for pricing decode speed
    /// at `(depth_tokens, sequences)`, sharing a single source of truth with
    /// [`Self::placement`]:
    ///
    /// - Elastic banks verified to run whole-resident at short contexts
    ///   (`runs_resident_at_short_context()`) report 100% device placement and
    ///   project depth-dependent slots via
    ///   [`PreparedExecutionAssessment::projected_held_slots_at_depth`].
    /// - Partial-offload streamed banks (`!runs_resident_at_short_context()`)
    ///   report [`Self::placement`] and [`ExpertShares`] at `fit.bank`'s
    ///   served-context slots (`bank.slots`), so decode speed is priced at
    ///   those same placed slots rather than fabricating higher VRAM residency
    ///   from a shallower comparison depth. When `sequences > 1`, multi-sequence
    ///   feasibility is still verified at `(depth_tokens, sequences)` via
    ///   [`PreparedExecutionAssessment::settled_bank_at_depth`] and capped to
    ///   `(bank.slots, bank.host_slots)`.
    ///
    /// Returns `Ok(None)` when this fit has no streamed bank or when the
    /// requested `(depth_tokens, sequences)` workload is infeasible even at the
    /// bank floor.
    pub fn performance_held_slots_at_depth(
        &self,
        execution: &PreparedExecutionAssessment,
        depth_tokens: u64,
        sequences: u32,
        pricing: crate::platform::GraphPricing,
        topology: &DeviceTopology,
        status: &Status,
    ) -> Result<Option<HeldSlots>, AssessmentError> {
        let Some(bank) = self.streamed_bank() else {
            return Ok(None);
        };
        if self.runs_resident_at_short_context() {
            return execution.projected_held_slots_at_depth(
                bank,
                depth_tokens,
                sequences,
                pricing,
                topology,
                status,
            );
        }
        if sequences <= 1 {
            return Ok(Some(bank.held_slots_runtime(bank.slots, bank.host_slots)));
        }
        let Some(settled) = execution.settled_bank_at_depth(
            bank,
            depth_tokens,
            sequences,
            pricing,
            topology,
            status,
        )? else {
            return Ok(None);
        };
        Ok(Some(bank.held_slots_runtime(
            settled.slots.min(bank.slots),
            settled.host_slots.min(bank.host_slots),
        )))
    }
}

/// How a fitting plan holds its routed experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Residency {
    /// Every weight in memory.
    Resident,
    /// The routed experts streamed through this expert bank, the bank of
    /// the plan that fits: what the fit classed streamed is what its
    /// shares ([`ExpertShares::of`]) and speed are read from.
    Streamed(crate::planning::ExpertBankPlan),
}

impl Residency {
    /// How `draft` holds its routed experts: a bank of every expert holds
    /// them as a resident load does.
    pub fn of(draft: &ExecutionPlanDraft) -> Self {
        Self::of_bank(draft.load().expert_bank())
    }

    /// How a plan holding `bank` holds its routed experts: no bank, or one
    /// of every expert, holds them as a resident load does.
    pub fn of_bank(bank: Option<&crate::planning::ExpertBankPlan>) -> Self {
        match bank.filter(|bank| !bank.whole()) {
            None => Self::Resident,
            Some(bank) => Self::Streamed(bank.clone()),
        }
    }
}

/// A streamed plan's expert bank: in every routed layer, `slots` of its
/// `experts` experts held, of which a load holds at least `floor`. A bank
/// keeps the same slots in every layer, so the shares are per layer; of a
/// model whose layers route over different counts, `experts` is the widest
/// layer's, whose share is the least. Where the experts the bank lacks come
/// from is `cold` ([`ColdSource`]). A streamed bank holds at least its floor
/// and fewer than every expert: `floor ≤ slots < experts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertShares {
    floor: u64,
    slots: u64,
    experts: NonZeroU64,
    cold: ColdSource,
}

/// Where a streamed plan's bank finds the experts it lacks, as its plan
/// holds them (`ExpertBankPlan::host`, `host_slots`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColdSource {
    /// A linked host tier of host RAM holding `slots` of each layer's
    /// experts at load (inclusive of the bank's), as many as host memory
    /// admits, growing as it lets it; the rest read from the model file.
    /// The floor's speed (`floor_performance`) is priced beside it.
    /// `cache_bytes` is what the tier holds past its floor
    /// (`ExpertBankPlan::host_cache`): cache the load grows into free host
    /// RAM, which no store's required bytes count, as the fit charges the
    /// tier at its floor.
    HostTier { slots: u64, cache_bytes: u64 },
    /// The model file, read on demand.
    File(FileOnly),
}

/// Why a streamed plan reads every cold expert from the model file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileOnly {
    /// Unified memory: device storage is host RAM, so the bank is the one
    /// store, and its misses land from the file straight into it.
    Unified,
    /// A discrete device's linked tier that host memory admits no slot of
    /// beside the load.
    NoHostRoom,
}

impl ExpertShares {
    /// The shares of a streamed `bank`, which holds fewer than every
    /// expert: its floor, its slots and where its cold experts lie.
    /// A linked tier's cache was computed when the plan sized the tier at
    /// its slots, so computing it again cannot fail.
    pub fn of(bank: &crate::planning::ExpertBankPlan) -> Self {
        Self::new(
            bank.floor(),
            bank.slots,
            NonZeroU64::new(bank.max_slots()).expect("a bank has positive max_slots"),
            match bank.host() {
                crate::planning::HostTier::Linked if bank.host_slots > 0 => {
                    let cache_bytes = bank
                        .host_cache(bank.host_slots)
                        .expect("a planned host tier's cache was computed when the plan sized it");
                    ColdSource::HostTier { slots: bank.host_slots, cache_bytes }
                }
                crate::planning::HostTier::Linked => ColdSource::File(FileOnly::NoHostRoom),
                crate::planning::HostTier::Unified(_) => ColdSource::File(FileOnly::Unified),
            },
        )
    }

    /// The shares of a bank of `slots` of `experts` experts, at least
    /// `floor`. A plan whose bank breaks `floor ≤ slots < experts` is a
    /// planning defect.
    pub fn new(floor: u64, slots: u64, experts: NonZeroU64, cold: ColdSource) -> Self {
        assert!(
            floor <= slots && slots < experts.get(),
            "a streamed bank holds at least its floor and fewer than every expert: {floor} ≤ {slots} < {experts}"
        );
        Self { floor, slots, experts, cold }
    }

    /// The slots a load holds at least.
    pub fn floor(&self) -> u64 {
        self.floor
    }

    /// The slots the plan holds.
    pub fn slots(&self) -> u64 {
        self.slots
    }

    /// The widest routed layer's experts.
    pub fn experts(&self) -> NonZeroU64 {
        self.experts
    }

    /// Where the experts the bank lacks come from.
    pub fn cold(&self) -> &ColdSource {
        &self.cold
    }

    /// What the plan holds of each routed layer's experts at `slots` bank
    /// slots: those, and its host tier as the plan sizes it at load and it
    /// fills (every expert where the host's memory holds them, the tier
    /// then complete; none without a tier). The holding a plan's estimate
    /// is of at steady state; a running load's is what it holds.
    pub fn held(&self, slots: u64) -> HeldSlots {
        let count = |value: u64| usize::try_from(value).expect("a layer's experts fit the host");
        let host = match self.cold {
            ColdSource::HostTier { slots, .. } => slots,
            ColdSource::File(_) => 0,
        };
        HeldSlots::tiered(count(slots), count(host))
    }

    /// The share of each routed layer's experts a load holds at least.
    pub fn floor_share(&self) -> f64 {
        self.floor as f64 / self.experts.get() as f64
    }

    /// The share of each routed layer's experts the plan holds.
    pub fn share(&self) -> f64 {
        self.slots as f64 / self.experts.get() as f64
    }
}

/// The standard workload exceeds some domain; `limiting` is the one with
/// the largest deficit.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionShortfall {
    pub fit_context_tokens: u32,
    pub domains: Vec<DomainFit>,
    pub limiting: StoreId,
    pub deficit_bytes: NonZeroU64,
}

/// Precomputed decode demands for [`PreparedExecutionAssessment::from_demands`].
pub struct PreparedDemands {
    pub demand: DecodeDemand,
    pub whole: Option<DecodeDemand>,
    pub draft: Option<DraftDemand>,
}

/// Basis-independent decode demand and the structure of the standard
/// workload's memory charge in each way of holding the experts
/// ([`crate::FloorForms`]), at the model's largest served context: every
/// fit is arithmetic over them ([`assess_execution_fit`]).
pub struct PreparedExecutionAssessment {
    /// The definition the forms plan, at the largest served context.
    definition: ModelDefinition,
    demand: DecodeDemand,
    /// Of a plan that banks its experts, its demand holding them whole: the
    /// resident form its decode runs while its bank holds every expert. None
    /// of a plan that holds them whole, whose own demand is that form.
    whole: Option<DecodeDemand>,
    /// Of a drafted plan, its drafter's demand across certified proposal
    /// widths, retained from `SizingOutline` at zero extra outlining cost.
    draft: Option<DraftDemand>,
    forms: crate::FloorForms,
    target_census: std::sync::OnceLock<TargetCensus>,
    draft_census: std::sync::OnceLock<Option<DraftCensus>>,
}

impl PreparedExecutionAssessment {
    /// The definition the forms plan, at the largest served context.
    pub fn definition(&self) -> &ModelDefinition {
        &self.definition
    }

    /// The plain decode step's demand under the planned history codec.
    pub fn demand(&self) -> &DecodeDemand {
        &self.demand
    }

    /// The form the demand and structure are read from
    /// ([`crate::FloorForms::primary`]).
    pub fn primary(&self) -> &crate::HeldForm {
        self.forms.primary()
    }

    /// The unbanked resident form, when prepared alongside a banked form
    /// ([`crate::FloorForms::resident`]).
    pub fn resident(&self) -> Option<&crate::HeldForm> {
        self.forms.resident()
    }

    /// The primary form's plan ([`Self::primary`]).
    pub fn draft(&self) -> &ExecutionPlanDraft {
        &self.primary().draft
    }

    /// Minimum mandatory bank floor (`floor_allocation_bytes`) and paired
    /// banked device overhead across the banked form's `window_slots` ladder
    /// (`None` when the prepared execution is not banked).
    pub fn minimum_bank_floor_and_overhead(
        &self,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        pricing: crate::platform::GraphPricing,
    ) -> Option<(u64, u64)> {
        self.forms.bank()?.minimum_floor_and_overhead(
            &self.definition,
            context_limit,
            topology,
            executor,
            pricing,
        )
    }

    pub fn minimum_bank_floor_and_mesh_overhead(
        &self,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        pricing: crate::platform::GraphPricing,
    ) -> Option<(u64, crate::MeshRankOverhead)> {
        self.forms.bank()?.minimum_floor_and_mesh_overhead(
            &self.definition,
            context_limit,
            topology,
            executor,
            pricing,
        )
    }

    /// Cached [`Self::censuses`], computed once per prepared execution.
    pub fn target_census(&self) -> &TargetCensus {
        self.target_census.get_or_init(|| match &self.whole {
            Some(whole) => {
                let (resident, streamed) = crate::assessment::pool::join(
                    || whole.census(),
                    || self.demand.census(),
                );
                TargetCensus::of(resident, Some(streamed))
            }
            None => TargetCensus::of(self.demand.census(), None),
        })
    }

    /// Cached drafter census, computed once per prepared execution (`None`
    /// when the plan does not draft).
    pub fn draft_census(&self) -> Option<&DraftCensus> {
        self.draft_census
            .get_or_init(|| self.draft.as_ref().map(DraftDemand::census))
            .as_ref()
    }

    /// Every census this preparation holds (target censuses plus any drafter
    /// width censuses), for [`ExecutorCosts::figures`].
    pub fn all_censuses(&self) -> Vec<&Census> {
        let mut censuses = self.target_census().censuses();
        if let Some(draft) = self.draft_census() {
            censuses.extend(draft.censuses());
        }
        censuses
    }

    /// The plan's censuses as they pair ([`TargetCensus::of`]): of a plan
    /// banking its experts, its census holding them whole beside its own;
    /// of one holding them whole, its own.
    pub fn censuses(&self) -> TargetCensus {
        self.target_census().clone()
    }

    /// The charge of the primary plan at `definition`'s context, its
    /// recorded graphs priced at `pricing` (the machine's graph cost as its
    /// records give it now, which the preparation does not read): what a
    /// load of it holds, shared with physical finalization.
    pub fn memory_charge(
        &self,
        definition: &ModelDefinition,
        pricing: crate::platform::GraphPricing,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        let primary = self.primary();
        primary.structure.charge_with_pricing(definition, &primary.draft, pricing)
    }
    /// Compute the plain, whole-bank, and drafter decode demands from
    /// `definition` and `primary` without consuming `FloorForms`, so callers
    /// can overlap this with independent work such as `target_alone`.
    pub fn compute_decode_demands<T>(
        definition: &ModelDefinition,
        primary: &crate::HeldForm<T>,
    ) -> Result<PreparedDemands, AssessmentError> {
        let draft_plan = &primary.draft;
        let codec = draft_plan.policy().codec();
        let method = draft_plan.policy().method();
        let load = draft_plan.load();
        let graph = primary.structure.graph();
        let draft = DraftDemand::from_census(definition, load, method, graph)?;
        if load.expert_bank().is_some() {
            let (whole, demand) = crate::assessment::pool::join(
                || DecodeDemand::from_census(definition, load, codec, graph, true),
                || DecodeDemand::from_census(definition, load, codec, graph, false),
            );
            let whole = whole?;
            let demand = demand?;
            Ok(PreparedDemands { demand, whole: Some(whole), draft })
        } else {
            let demand = DecodeDemand::from_census(definition, load, codec, graph, false)?;
            Ok(PreparedDemands { demand, whole: None, draft })
        }
    }

    /// Assemble a [`PreparedExecutionAssessment`] from precomputed decode
    /// demands ([`Self::compute_decode_demands`]).
    pub fn from_demands(
        definition: ModelDefinition,
        mut forms: crate::FloorForms,
        demands: PreparedDemands,
    ) -> Box<Self> {
        forms.release_target_cache();
        Box::new(Self {
            definition,
            demand: demands.demand,
            whole: demands.whole,
            draft: demands.draft,
            forms,
            target_census: std::sync::OnceLock::new(),
            draft_census: std::sync::OnceLock::new(),
        })
    }

    /// Resolve the prepared bank form `(draft, structure, ceiling_slots)` that
    /// matches `fit_bank.window_slots()`.
    fn matching_bank_form(
        &self,
        fit_bank: &crate::planning::ExpertBankPlan,
    ) -> Result<Option<(&ExecutionPlanDraft, &StructuralCharge, u64)>, AssessmentError> {
        let Some(bank) = self.forms.bank() else {
            return Ok(None);
        };
        let target_window = fit_bank.window_slots();
        let primary_window = bank
            .form
            .draft
            .load()
            .expert_bank()
            .expect("a bank form holds an expert bank")
            .window_slots();
        if primary_window == target_window {
            let ceiling = *bank
                .points
                .last()
                .expect("a bank form holds at least one slot point");
            return Ok(Some((&bank.form.draft, &bank.form.structure, ceiling)));
        }
        for windowed in &bank.windowed {
            let Some((rung, structure)) = windowed.structure(
                &bank.form.draft,
                bank.experts,
                &self.definition,
                &bank.form.structure,
            )? else {
                continue;
            };
            let rung_window = rung
                .draft
                .load()
                .expert_bank()
                .expect("a windowed bank rung holds an expert bank")
                .window_slots();
            if rung_window == target_window {
                let ceiling = *rung
                    .points
                    .last()
                    .expect("a windowed bank rung holds at least one slot point");
                return Ok(Some((&rung.draft, structure, ceiling)));
            }
        }
        Ok(None)
    }

    /// Settle the fitted bank's device and host slots at live decode depth
    /// `depth_tokens` with `sequences` concurrent conversations, holding the
    /// fitted plan's selected form, codec, `places`, `paths`, and `window_slots`
    /// fixed and re-evaluating only the depth-dependent state charge through
    /// the exact same store-specific [`crate::planning::MemoryBudget::fit`] and
    /// `size_bank_with_host_tier` path.
    ///
    /// Returns `Ok(Some(bank))` with `floor <= bank.slots <= ceiling` when the
    /// bank's floor fits at `(depth_tokens, sequences)`, or `Ok(None)` when the
    /// bank's floor does not fit (never fabricating capacity).
    pub fn settled_bank_at_depth(
        &self,
        fit_bank: &crate::planning::ExpertBankPlan,
        depth_tokens: u64,
        sequences: u32,
        pricing: crate::platform::GraphPricing,
        topology: &DeviceTopology,
        status: &Status,
    ) -> Result<Option<crate::planning::ExpertBankPlan>, AssessmentError> {
        let Some((draft, structure, ceiling_slots)) = self.matching_bank_form(fit_bank)? else {
            return Ok(None);
        };
        let device = planned_executor(self.draft(), topology)?;
        let budget = crate::planning::MemoryBudget::stable(topology, device, status)?;
        let conversations = std::num::NonZeroUsize::new(sequences.max(1) as usize)
            .expect("sequences.max(1) is non-zero");
        let state_bytes = structure
            .state_bytes_at_context_and_conversations(depth_tokens, conversations)?;
        let bounds = structure.context_bounds(&self.definition, draft, depth_tokens)?;
        let bank_plan = draft
            .load()
            .expert_bank()
            .expect("a bank form holds an expert bank");
        let Ok((slots, charge, _fit)) = fit_bank_slots_at_paths(
            bank_plan,
            structure,
            &bounds,
            ceiling_slots,
            state_bytes,
            fit_bank.places,
            fit_bank.paths,
            pricing,
            topology,
            device,
            &budget,
        )? else {
            return Ok(None);
        };
        match size_bank_with_host_tier(
            draft,
            slots,
            fit_bank.places,
            fit_bank.paths,
            fit_bank.prefill_stage,
            &charge,
            &budget,
        )? {
            Ok(sized) => Ok(Some(sized)),
            Err(_) => Ok(None),
        }
    }

    /// Projected per-layer `(vram, host)` holdings ([`HeldSlots`]) at live
    /// decode depth `depth_tokens` with `sequences` concurrent conversations
    /// ([`Self::settled_bank_at_depth`]).
    pub fn projected_held_slots_at_depth(
        &self,
        fit_bank: &crate::planning::ExpertBankPlan,
        depth_tokens: u64,
        sequences: u32,
        pricing: crate::platform::GraphPricing,
        topology: &DeviceTopology,
        status: &Status,
    ) -> Result<Option<HeldSlots>, AssessmentError> {
        Ok(self
            .settled_bank_at_depth(fit_bank, depth_tokens, sequences, pricing, topology, status)?
            .map(|sized| sized.held_slots_runtime(sized.slots, sized.host_slots)))
    }
}

/// Perform model-specific arithmetic while the fixed generic basis is
/// measured: the plain decode step's demand ([`decode_demand`]) of the
/// forms' primary plan, and of a plan that banks its experts its demand
/// holding them whole, beside the forms' charge structures. Boxed: a
/// preparation holds a whole definition and its demands, and is moved by
/// value through deep frames, whose stacks hold every by-value copy
/// (`seismic_threads::STACK_BYTES`).
pub fn prepare_execution_assessment(
    definition: ModelDefinition,
    forms: crate::FloorForms,
) -> Result<Box<PreparedExecutionAssessment>, AssessmentError> {
    let demands = PreparedExecutionAssessment::compute_decode_demands(&definition, forms.primary())?;
    Ok(PreparedExecutionAssessment::from_demands(definition, forms, demands))
}

/// The standard workload's checked memory charge of `definition` planned
/// as `draft`, at the model's context ([`StructuralCharge`] of the draft,
/// charged at its own bank). It outlines every graph a load prepares, so
/// this fails with `AssessmentError::Graph` exactly when the model's program
/// cannot be built on the planned backend.
pub fn execution_memory_charge(
    definition: &ModelDefinition,
    draft: &ExecutionPlanDraft,
) -> Result<AssessmentMemoryCharge, AssessmentError> {
    StructuralCharge::of(definition, draft)?.charge(definition, draft)
}

/// [`execution_memory_charge`] priced against a specific [`crate::planning::MemoryBudget`]
/// (e.g. live status headroom or opened-device ledger room with concurrent
/// commitments) rather than structural capacity.
pub fn execution_memory_charge_for_budget(
    definition: &ModelDefinition,
    draft: &ExecutionPlanDraft,
    budget: &crate::planning::MemoryBudget,
) -> Result<AssessmentMemoryCharge, AssessmentError> {
    StructuralCharge::of_for_budget(definition, draft, budget)?.charge(definition, draft)
}

/// The terms of a draft's charge that its expert bank's slots and the
/// served context leave as they are: its graph resource bound, which
/// outlines every graph a load prepares (no layout built), and its process
/// bytes. A bank's slots size only its record tensors' committed records
/// (`ExpertBankPlan::records_at`) and the banked stacks' resident bytes; its
/// records' extents, binding, conveyor, scratch and host tier, which the
/// program plan, the graphs and the kernels read, are of its structure
/// alone (`BankStructure`). The served context sizes only the state, which
/// [`Self::charge`] plans at the definition's context; the graphs outlined
/// at the largest served context bound every smaller one's. So the charge
/// of any draft that differs from this one's only in its bank's slots, at
/// any served context up to this one's, is this structure with that draft's
/// weights, state and header bounds ([`Self::charge`]).
#[derive(Debug)]
pub struct StructuralCharge {
    graph: AssessmentGraphResourceBounds,
    host_process: HostProcessBytes,
    device_process: DeviceProcessBytes,
    /// Optional live [`crate::planning::MemoryBudget`] that priced
    /// `device_process` (carried into [`Self::at_pass`] so pass transitions
    /// recompute `device_process` with the exact same budget as
    /// [`Self::of_for_budget`]).
    budget: Option<crate::planning::MemoryBudget>,
    /// Context limit at which `prepared_state_bytes` was planned.
    prepared_context: u64,
    /// `(workload_state_bytes, startup_state_bytes)` at `prepared_context`.
    prepared_state_bytes: (u64, u64),
    /// Largest single device allocation in the prepared state plan at
    /// `prepared_context` (monotone in context, so it bounds every smaller
    /// served tier).
    prepared_state_largest_allocation: u64,
    /// Precomputed context-invariant state layout for sizing state at any
    /// served tier without cloning `ModelDefinition` or re-deriving
    /// `ModelStateLayout`.
    state_sizer: std::sync::Arc<StateSizer>,
    /// Host-resident gathered tables (`load.host_table_bytes()`).
    host_table_bytes: u64,
    /// Upload windows invariant with bank slots and context.
    component_upload_bytes: u64,
    head_upload_peak_bytes: u64,
    target_upload_peak_bytes: u64,
    target_staging_peak_bytes: u64,
    /// Key of the load/bank fields for which `prepared_components`,
    /// `prepared_qualification_peak_bytes`, `prepared_deferred_bank_bytes`,
    /// `device_process`, and `prepared_load_largest_allocation` were derived.
    prepared_load_key: PreparedLoadKey,
    prepared_components: crate::planning::ComponentDemands,
    prepared_qualification_peak_bytes: u64,
    prepared_deferred_bank_bytes: u64,
    prepared_load_largest_allocation: u64,
    /// Precomputed O(layers) slot-scaling model for banked plans so `assess_execution_fit`
    /// can evaluate any bank slot count without cloning `ExecutionPlanDraft` / `ModelLoadPlan`
    /// or re-scanning all weights.
    bank_slot_model: Option<BankSlotModel>,
    /// Precomputed `(stored_weight_bytes, unheld_table_bytes)` so `assess_execution_fit`
    /// can derive `ModelPlacement` at any bank `(slots, host_slots)` without cloning
    /// `ExecutionPlanDraft` or re-scanning all weights.
    base_weight_placement: Option<(u64, u64)>,
    /// Shared target-family layout cache (`Mutex<FamilyLayouts<SizingOutline>>`)
    /// threaded across `bank`, `resident`, `WindowedBankForm`, and `at_pass`
    /// so invariant entry, per-layer, and block-shape layouts are certified once.
    target_cache: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Whether target graph resource bounds (e.g. sparse-indexer workspaces,
    /// affine history staging/listing, or prefill arenas exceeding startup
    /// workspace) vary with `context_limit < prepared_context`.
    context_sensitive_graphs: bool,
    /// Cached context-resolved graph and state single-allocation bounds for
    /// smaller evaluated contexts (`context_limit < prepared_context`), single
    /// owner for every assessment path (`ContextBounds`).
    context_bounds_cache: std::sync::Arc<
        std::sync::Mutex<std::collections::BTreeMap<u64, std::sync::Arc<ContextBoundsData>>>,
    >,
}

/// Context-resolved graph resource bounds and state single-allocation ceiling
/// for one evaluated served context (`StructuralCharge::context_bounds`).
#[derive(Clone, Debug)]
struct ContextBoundsData {
    graph: AssessmentGraphResourceBounds,
    state_largest_allocation: u64,
}

/// Single-owner context-resolved bounds passed unconditionally into
/// [`StructuralCharge::compose_charge`] and all assessment fit paths so
/// `prepared_context` bounds can never leak onto lower context rungs.
enum ContextBounds<'a> {
    Borrowed {
        graph: &'a AssessmentGraphResourceBounds,
        state_largest_allocation: u64,
    },
    Cached(std::sync::Arc<ContextBoundsData>),
}

impl<'a> ContextBounds<'a> {
    fn graph(&self) -> &AssessmentGraphResourceBounds {
        match self {
            Self::Borrowed { graph, .. } => graph,
            Self::Cached(data) => &data.graph,
        }
    }

    fn state_largest_allocation(&self) -> u64 {
        match self {
            Self::Borrowed {
                state_largest_allocation,
                ..
            } => *state_largest_allocation,
            Self::Cached(data) => data.state_largest_allocation,
        }
    }
}

fn has_selected_attention(definition: &ModelDefinition) -> bool {
    definition.decoder.sublayers().any(|(_, sublayer)| {
        matches!(
            &sublayer.op,
            magnitude_family_contracts::Operator::Attention(attention)
                if attention.history.iter().any(|source| {
                    matches!(
                        source.reads,
                        magnitude_family_contracts::HistoryReads::Selected(_)
                    )
                })
        )
    })
}

#[derive(Clone, Debug)]
struct StateSizer {
    target_history: Vec<magnitude_state::HistoryDomainLayout>,
    target_recurrent: Vec<magnitude_state::ComponentSpec>,
    head_history: Vec<magnitude_state::HistoryDomainLayout>,
    method: crate::PlannedMethod,
    limits: crate::ResourceLimits,
    capacity_bytes: ResourceCapacity,
    seeded_banks: Option<(u64, u32)>,
}

impl StateSizer {
    fn from_state(state: crate::StateResourcePlan, method: crate::PlannedMethod) -> Self {
        let (
            target_history,
            target_recurrent,
            head_history,
            limits,
            capacity_bytes,
            seeded_banks,
        ) = state.into_layout_parts();
        Self {
            target_history,
            target_recurrent,
            head_history,
            method,
            limits,
            capacity_bytes,
            seeded_banks,
        }
    }

    fn state_bytes_at_context(&self, context_limit: u64) -> Result<(u64, u64), AssessmentError> {
        self.state_bytes_at_context_and_conversations(context_limit, self.limits.conversations)
    }

    fn chained_window_state_bytes(
        &self,
        context_limit: u64,
        pass: crate::PassLaunches,
    ) -> Result<u64, AssessmentError> {
        ResourcePlanner::chained_window_state_bytes_from_layout(
            &self.target_history,
            &self.head_history,
            context_limit,
            self.limits,
            self.capacity_bytes,
            pass.get(),
        )
        .map_err(AssessmentError::Memory)
    }

    fn state_bytes_and_largest_allocation_at_context(
        &self,
        context_limit: u64,
    ) -> Result<((u64, u64), u64), AssessmentError> {
        ResourcePlanner::state_bytes_and_largest_allocation_from_layout(
            &self.target_history,
            &self.target_recurrent,
            &self.head_history,
            context_limit,
            self.method,
            self.limits,
            self.capacity_bytes,
            self.seeded_banks,
        )
        .map_err(AssessmentError::Plan)
    }

    fn state_bytes_at_context_and_conversations(
        &self,
        context_limit: u64,
        conversations: std::num::NonZeroUsize,
    ) -> Result<(u64, u64), AssessmentError> {
        let mut limits = self.limits;
        limits.conversations = conversations;
        ResourcePlanner::state_bytes_from_layout(
            &self.target_history,
            &self.target_recurrent,
            &self.head_history,
            context_limit,
            self.method,
            limits,
            self.capacity_bytes,
            self.seeded_banks,
        )
        .map_err(AssessmentError::Plan)
    }

    /// Strict O(1) mathematical lower bound on target history state bytes at
    /// `context_limit` across all memory-relaxation steps (`DraftingSlots`,
    /// `PrefillRows`, `DecodeRows`, `StreamedEmbedding`): raw unrounded bytes
    /// of `conversations` histories across `target_history` domains (ignoring
    /// slab/granule rounding, address tables, recurrent banks, and head state).
    fn min_target_history_bytes(&self, context_limit: u64) -> u64 {
        let conversations = self.limits.conversations.get() as u64;
        let mut per_conv = 0u64;
        for domain in &self.target_history {
            let rows = match domain.kind() {
                magnitude_state::HistoryDomainKind::Token => context_limit,
                magnitude_state::HistoryDomainKind::Window { rows } => {
                    context_limit.min(rows as u64)
                }
                magnitude_state::HistoryDomainKind::Block { rate } => {
                    context_limit / (rate.max(1) as u64)
                }
                magnitude_state::HistoryDomainKind::Shared { .. } => 0,
            };
            let Ok(row_bytes) = domain.row_bytes() else {
                return 0;
            };
            per_conv = per_conv.saturating_add(rows.saturating_mul(row_bytes));
        }
        per_conv.saturating_mul(conversations)
    }
}

/// Precomputed O(routed_layers) evaluator for banked `ModelLoadPlan` charges
/// at `(slots, places, paths)`: precomputes all slot/path/places-invariant
/// weight demands and qualification peak scopes once at preparation so fit
/// search evaluates any `(slots, places, paths)` in pure integer arithmetic
/// without cloning `ModelLoadPlan` or scanning all model weights.
#[derive(Clone, Debug)]
struct BankSlotModel {
    backend: seismic::BackendName,
    bank_template: crate::planning::ExpertBankPlan,
    /// Target `weight_demands[0]` minus `bank.storage_demand()` (all non-banked
    /// target weights plus invariant banked-weight/table metadata).
    target_base_weight_demand: ClaimDemand,
    /// Invariant drafter head weight demand (`weight_demands[1]`).
    head_weight_demand: ClaimDemand,
    /// Invariant vision encoder weight demand (`weight_demands[2]`).
    vision_weight_demand: ClaimDemand,
    /// Whether the drafter head's weights are all `Holding::Whole` (host-parkable).
    head_parkable: bool,
    /// `bank.storage_demand()` minus its `places`, `paths`, and `pooled`
    /// terms so `storage_demand` at any `(slots, places, paths)` is O(1).
    bank_storage_base: ClaimDemand,
    /// Non-bank resident weight device allocations `(owner, bytes)` so
    /// `DeviceProcessBytes::derive` can be re-evaluated at any fitted `(slots,
    /// places, paths)` and live spare budget without cloning `ModelLoadPlan`.
    non_bank_device_allocations: Vec<(usize, u64)>,
    /// Largest single non-bank device allocation (resident weight or upload
    /// staging window), invariant with bank `(slots, places, paths)`.
    non_bank_largest_allocation: u64,
    qual_peak: crate::native::QualificationPeakModel,
}

impl BankSlotModel {
    fn of(load: &crate::ModelLoadPlan, backend: seismic::BackendName) -> Result<Self, String> {
        let bank = load
            .expert_bank()
            .ok_or_else(|| "a bank slot model requires an expert bank".to_owned())?;
        let [target_demand, head_weight_demand, vision_weight_demand] = load.weight_demands()?;
        let initial_storage = bank.storage_demand()?;
        let target_base_weight_demand = target_demand
            .checked_minus(initial_storage)
            .ok_or_else(|| "base weight demand underflows".to_owned())?;

        let initial_places_demand = bank.places_storage_demand(bank.places)?;
        let initial_paths_demand = bank.paths_layout_demand(bank.paths)?;
        let initial_pooled_demand = bank.pooled_demand_at(bank.slots, bank.paths)?;
        let initial_shared_stage = ClaimDemand {
            device: bank.shared_decode_stage_bytes()?,
            ..ClaimDemand::default()
        };
        let initial_vram_stage = ClaimDemand {
            device: bank.vram_stage_bytes()?,
            ..ClaimDemand::default()
        };
        let bank_storage_base = initial_storage
            .checked_minus(initial_places_demand)
            .and_then(|d| d.checked_minus(initial_paths_demand))
            .and_then(|d| d.checked_minus(initial_pooled_demand))
            .and_then(|d| d.checked_minus(initial_shared_stage))
            .and_then(|d| d.checked_minus(initial_vram_stage))
            .ok_or_else(|| "bank storage base underflows".to_owned())?;

        let non_bank_device_allocations = load.non_bank_device_allocations()?;
        let non_bank_largest_allocation = non_bank_device_allocations
            .iter()
            .map(|&(_, bytes)| bytes)
            .max()
            .unwrap_or(0)
            .max(load.target_staging_peak_bytes())
            .max(load.head_upload_peak_bytes())
            .max(load.vision_upload_peak_bytes());
        let qual_peak = AttestedPrograms::qualification_peak_model(load)?;
        let bank_template = bank.clone();
        Ok(Self {
            backend,
            bank_template,
            target_base_weight_demand,
            head_weight_demand,
            vision_weight_demand,
            head_parkable: crate::planning::ComponentDemands::head_is_parkable(load),
            bank_storage_base,
            non_bank_device_allocations,
            non_bank_largest_allocation,
            qual_peak,
        })
    }

    fn sum_banked_records(bank: &crate::planning::ExpertBankPlan) -> Result<(u64, Vec<u64>), String> {
        let mut per_layer = Vec::with_capacity(bank.layers().len());
        for index in 0..bank.layers().len() {
            let banked = bank.banked_bytes(index)?;
            let mut layer_sum = 0u64;
            for (_, &bytes) in banked.iter() {
                layer_sum = layer_sum
                    .checked_add(bytes)
                    .ok_or("banked record bytes overflow")?;
            }
            per_layer.push(layer_sum);
        }
        // Physical total deduplicates looped visits sharing one physical stack,
        // matching `ExpertBankPlan::storage_beyond_records` and `weight_demands`.
        let mut total = 0u64;
        for &index in bank.layers().stack_representatives() {
            total = total
                .checked_add(per_layer[index])
                .ok_or("banked record bytes overflow")?;
        }
        Ok((total, per_layer))
    }

    fn bank_at(
        &self,
        slots: u64,
        places: u64,
        paths: crate::planning::BankPaths,
    ) -> Result<crate::planning::ExpertBankPlan, String> {
        let mut bank = self.bank_template.clone();
        let max_slots = bank.max_slots();
        bank.paths = paths;
        bank.places = places;
        if slots < bank.floor() || slots > max_slots {
            return Err(
                "an expert bank holds from its floor to its ceiling, at most every expert of each layer"
                    .to_owned(),
            );
        }
        bank.slots = slots;
        bank.ceiling = bank.ceiling.max(slots).min(max_slots);
        bank.resident = bank.whole_at(slots);
        Ok(bank)
    }

    fn target_weight_demand_for_bank(
        &self,
        bank: &crate::planning::ExpertBankPlan,
    ) -> Result<ClaimDemand, String> {
        let places_demand = bank.places_storage_demand(bank.places)?;
        let paths_demand = bank.paths_layout_demand(bank.paths)?;
        let pooled_demand = bank.pooled_demand_at(bank.slots, bank.paths)?;
        let shared_stage = ClaimDemand {
            device: bank.shared_decode_stage_bytes()?,
            ..ClaimDemand::default()
        };
        let vram_stage = ClaimDemand {
            device: bank.vram_stage_bytes()?,
            ..ClaimDemand::default()
        };
        self.target_base_weight_demand
            .checked_plus(self.bank_storage_base)
            .and_then(|d| d.checked_plus(places_demand))
            .and_then(|d| d.checked_plus(paths_demand))
            .and_then(|d| d.checked_plus(pooled_demand))
            .and_then(|d| d.checked_plus(shared_stage))
            .and_then(|d| d.checked_plus(vram_stage))
            .ok_or_else(|| "weight demand overflows".to_owned())
    }

    #[cfg(test)]
    fn weight_demand_at(
        &self,
        _bank: &crate::planning::ExpertBankPlan,
        slots: u64,
        places: u64,
        paths: crate::planning::BankPaths,
    ) -> Result<ClaimDemand, String> {
        let bank = self.bank_at(slots, places, paths)?;
        let target = self.target_weight_demand_for_bank(&bank)?;
        ClaimDemand::checked_sum([target, self.head_weight_demand, self.vision_weight_demand])
            .ok_or_else(|| "weight demand overflows".to_owned())
    }

    fn device_allocations_for_bank(
        &self,
        bank: &crate::planning::ExpertBankPlan,
    ) -> Result<Vec<(usize, u64)>, String> {
        let unpooled = bank.unpooled_device_allocations()?;
        let mut allocations = Vec::with_capacity(self.non_bank_device_allocations.len() + unpooled.len());
        allocations.extend_from_slice(&self.non_bank_device_allocations);
        for bytes in unpooled {
            allocations.push((0, bytes));
        }
        Ok(allocations)
    }

    fn largest_single_device_allocation(
        &self,
        bank: &crate::planning::ExpertBankPlan,
    ) -> Result<u64, String> {
        Ok(bank
            .largest_single_allocation()?
            .max(self.non_bank_largest_allocation))
    }

    fn charge_terms(
        &self,
        _bank: &crate::planning::ExpertBankPlan,
        slots: u64,
        places: u64,
        paths: crate::planning::BankPaths,
        head_binding_constants: u64,
        vision_binding_constants: u64,
    ) -> Result<(crate::planning::ExpertBankPlan, crate::planning::ComponentDemands, u64, u64), String> {
        let bank = self.bank_at(slots, places, paths)?;
        let (_, per_layer) = Self::sum_banked_records(&bank)?;
        let target = self.target_weight_demand_for_bank(&bank)?;
        let components = crate::planning::ComponentDemands {
            target,
            head: self.head_weight_demand,
            vision: self.vision_weight_demand,
            head_binding_constants,
            vision_binding_constants,
            head_parkable: self.head_parkable,
        };
        let qualification_peak = self.qual_peak.peak_bytes_from_layers(&per_layer)?;
        let deferred_bank_bytes = crate::planning::deferred_bank_bytes_of_bank(&bank)?;
        Ok((bank, components, qualification_peak, deferred_bank_bytes))
    }
}

/// Bank fields that can change `ComponentDemands`, qualification peak,
/// deferred bank bytes, device allocations (`DeviceProcessBytes`), or
/// `largest_single_device_allocation`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PreparedBankKey {
    slots: u64,
    ceiling: u64,
    resident: bool,
    host_slots: u64,
    places: u64,
    paths: crate::planning::BankPaths,
    decode_stage_cap: Option<u64>,
    window_slots: u64,
    conveyor_records: u64,
    mapped_bank: bool,
    prefill_stage: Option<crate::planning::PrefillStageRates>,
    sites: crate::planning::BankSites,
}

/// Complete key of the `ModelLoadPlan` fields cached into `StructuralCharge`'s
/// prepared load terms, ensuring [`StructuralCharge::charge`] never reuses
/// stale weight/stage/process terms when `ceiling` (e.g. `vram_stage` /
/// `shared_decode_stage`), `slots`, `paths`, `sites`, or shortlist change.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PreparedLoadKey {
    has_draft_shortlist: bool,
    has_head: bool,
    has_vision: bool,
    bank: Option<PreparedBankKey>,
}

impl PreparedLoadKey {
    fn of(load: &crate::ModelLoadPlan) -> Self {
        Self {
            has_draft_shortlist: load.has_draft_shortlist(),
            has_head: load.head().is_some(),
            has_vision: load.vision().is_some(),
            bank: load.expert_bank().map(|bank| PreparedBankKey {
                slots: bank.slots,
                ceiling: bank.ceiling,
                resident: bank.resident,
                host_slots: bank.host_slots,
                places: bank.places,
                paths: bank.paths,
                decode_stage_cap: bank.decode_stage_cap,
                window_slots: bank.window_slots(),
                conveyor_records: bank.conveyor_records(),
                mapped_bank: bank.mapped_bank,
                prefill_stage: bank.prefill_stage,
                sites: bank.sites.clone(),
            }),
        }
    }
}

/// Maximum transient target-family layout caches kept simultaneously inside one
/// [`ContextBoundsCacheScope`]. Primary `FloorForms` has at most 2 forms
/// (`bank` + `resident`); bounding to 4 prevents relaxed rungs from retaining
/// unbounded multi-hundred-MB `FamilyLayouts` caches during a single finish.
const MAX_CONTEXT_BOUNDS_TARGET_CACHES: usize = 4;

/// Maximum relaxed [`crate::FloorForms`] rungs cached transiently inside one
/// [`ContextBoundsCacheScope`], dropped completely when the scope exits so
/// cached `PreparedModelAssessment` entries retain zero relaxed forms.
const MAX_SCOPED_RELAXED_RUNGS: usize = 16;

#[derive(Default)]
struct ThreadContextBoundsCache {
    depth: usize,
    /// Transient target-family layout caches keyed by `StructuralCharge` pointer identity so
    /// distinct forms (`bank`, `resident`, `windowed` rungs) evaluated inside one finish scope
    /// never reuse another form's incompatible layout cache.
    caches: std::collections::BTreeMap<usize, std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Scoped transient relaxed [`crate::FloorForms`] rungs keyed by
    /// `(RelaxedFloorCache ptr, RelaxedFormKey)`, dropped completely when the
    /// outermost [`ContextBoundsCacheScope`] exits.
    relaxed_rungs: std::collections::HashMap<
        (usize, crate::planning::RelaxedFormKey),
        Option<std::sync::Arc<crate::FloorForms>>,
    >,
}

std::thread_local! {
    static CONTEXT_BOUNDS_TARGET_CACHE: std::cell::RefCell<ThreadContextBoundsCache> =
        std::cell::RefCell::new(ThreadContextBoundsCache {
            depth: 0,
            caches: std::collections::BTreeMap::new(),
            relaxed_rungs: std::collections::HashMap::new(),
        });
}

pub(crate) fn scoped_relaxed_rung_get(
    cache_id: usize,
    key: crate::planning::RelaxedFormKey,
) -> Option<Option<std::sync::Arc<crate::FloorForms>>> {
    CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
        let state = cell.borrow();
        if state.depth == 0 {
            return None;
        }
        state.relaxed_rungs.get(&(cache_id, key)).cloned()
    })
}

pub(crate) fn scoped_relaxed_rung_insert(
    cache_id: usize,
    key: crate::planning::RelaxedFormKey,
    value: Option<std::sync::Arc<crate::FloorForms>>,
) {
    CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
        let mut state = cell.borrow_mut();
        if state.depth == 0 {
            return;
        }
        if state.relaxed_rungs.len() >= MAX_SCOPED_RELAXED_RUNGS
            && !state.relaxed_rungs.contains_key(&(cache_id, key))
        {
            state.relaxed_rungs.clear();
        }
        state.relaxed_rungs.insert((cache_id, key), value);
    });
}

/// Scoped transient target-family layout cache reused across multiple
/// [`StructuralCharge::context_bounds`] context-rung evaluations within one
/// finish/rung-walk call, then dropped completely on exit so cached
/// [`PreparedExecutionAssessment`] entries retain zero certified graph layouts
/// and zero relaxed [`crate::FloorForms`] rungs.
pub struct ContextBoundsCacheScope {
    _not_send: std::marker::PhantomData<*const ()>,
}

impl ContextBoundsCacheScope {
    /// Enter a context-bounds cache scope on the current thread. Nested scopes
    /// share the transient cache until the outermost scope drops.
    pub fn enter() -> Self {
        CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
            cell.borrow_mut().depth += 1;
        });
        Self {
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Drop for ContextBoundsCacheScope {
    fn drop(&mut self) {
        CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
            let mut state = cell.borrow_mut();
            state.depth = state.depth.saturating_sub(1);
            if state.depth == 0 {
                state.caches.clear();
                state.relaxed_rungs.clear();
            }
        });
    }
}

impl Drop for StructuralCharge {
    fn drop(&mut self) {
        let self_key = std::ptr::from_ref(self) as usize;
        let _ = CONTEXT_BOUNDS_TARGET_CACHE.try_with(|cell| {
            if let Ok(mut state) = cell.try_borrow_mut() {
                state.caches.remove(&self_key);
            }
        });
    }
}

/// Opaque handle to a certified target-family layout cache, reusable across
/// plain and drafted plans of the same target.
#[derive(Clone)]
pub struct TargetLayoutCache(std::sync::Arc<dyn std::any::Any + Send + Sync>);

impl StructuralCharge {
    fn place_device_demand(
        demand: ClaimDemand,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> u64 {
        if crate::platform::is_unified_host(topology, executor) {
            demand.checked_bytes().unwrap_or(u64::MAX)
        } else {
            crate::planning::StoreDemands::from_claim_demand(topology, executor, demand)
                .map_or(0, crate::planning::StoreDemands::device_bytes)
        }
    }

    fn exact_target_state_bytes(&self, context_limit: u64) -> u64 {
        let total = self
            .state_bytes_at_context(context_limit)
            .map_or(0, |(workload, _)| workload);
        let head = self.head_state_bytes_at_context(context_limit).unwrap_or(0);
        total.saturating_sub(head)
    }

    /// Strict O(1) mathematical lower bounds on device bytes required by this
    /// whole-resident structure at `context_limit`:
    /// `(exact_floor, prefill_relaxed_floor)`.
    pub(crate) fn min_whole_device_floor_bytes(
        &self,
        context_limit: u64,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> (u64, u64) {
        let target_dev =
            Self::place_device_demand(self.prepared_components.target, topology, executor);
        let head_dev = Self::place_device_demand(self.prepared_components.head, topology, executor);
        let vision_dev =
            Self::place_device_demand(self.prepared_components.vision, topology, executor);
        let weights = target_dev.saturating_add(head_dev.max(vision_dev));
        let exact_state = self.exact_target_state_bytes(context_limit);
        let min_history = self.state_sizer.min_target_history_bytes(context_limit);
        (
            weights.saturating_add(exact_state),
            weights.saturating_add(min_history),
        )
    }

    /// Strict O(1) mathematical lower bounds on device bytes required to hold a
    /// banked model's experts whole at `context_limit`:
    /// `(exact_floor, prefill_relaxed_floor)`.
    pub(crate) fn min_bank_whole_device_floor_bytes(
        &self,
        experts: u64,
        context_limit: u64,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> (u64, u64) {
        let Some(model) = &self.bank_slot_model else {
            return self.min_whole_device_floor_bytes(context_limit, topology, executor);
        };
        let target_base_dev =
            Self::place_device_demand(model.target_base_weight_demand, topology, executor);
        let experts_dev = model.bank_template.resident_charge(experts).unwrap_or(0);
        let head_dev = Self::place_device_demand(model.head_weight_demand, topology, executor);
        let vision_dev = Self::place_device_demand(model.vision_weight_demand, topology, executor);
        let weights = target_base_dev
            .saturating_add(experts_dev)
            .saturating_add(head_dev.max(vision_dev));
        let exact_state = self.exact_target_state_bytes(context_limit);
        let min_history = self.state_sizer.min_target_history_bytes(context_limit);
        (
            weights.saturating_add(exact_state),
            weights.saturating_add(min_history),
        )
    }

    /// Strict O(1) mathematical lower bounds on device bytes required by this
    /// banked structure under ANY streamed-bank relaxation (even at 0 bank
    /// slots): `(exact_floor, prefill_relaxed_floor)`.
    pub(crate) fn min_streamed_device_floor_bytes(
        &self,
        context_limit: u64,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> (u64, u64) {
        let Some(model) = &self.bank_slot_model else {
            return self.min_whole_device_floor_bytes(context_limit, topology, executor);
        };
        let target_base_dev =
            Self::place_device_demand(model.target_base_weight_demand, topology, executor);
        let head_dev = Self::place_device_demand(model.head_weight_demand, topology, executor);
        let vision_dev = Self::place_device_demand(model.vision_weight_demand, topology, executor);
        let weights = target_base_dev.saturating_add(head_dev.max(vision_dev));
        let exact_state = self.exact_target_state_bytes(context_limit);
        let min_history = self.state_sizer.min_target_history_bytes(context_limit);
        (
            weights.saturating_add(exact_state),
            weights.saturating_add(min_history),
        )
    }

    pub(crate) fn graph(&self) -> &AssessmentGraphResourceBounds {
        &self.graph
    }

    /// Shared target-family layout cache populated during certification, if any.
    pub fn target_cache(&self) -> Option<TargetLayoutCache> {
        self.target_cache
            .as_ref()
            .map(|cache| TargetLayoutCache(std::sync::Arc::clone(cache)))
    }

    /// Drop the target-family layout cache once certification has finished so
    /// retained preparations do not hold certified graph layouts in memory.
    pub fn release_target_cache(&mut self) {
        self.target_cache = None;
    }

    /// The structure of `draft`'s charge under structural capacity (static
    /// catalog assessment).
    pub fn of(definition: &ModelDefinition, draft: &ExecutionPlanDraft) -> Result<Self, AssessmentError> {
        Self::of_with_cache(definition, draft, None)
    }

    /// The structure of `draft`'s charge priced against a live
    /// [`crate::planning::MemoryBudget`] (actual available ledger/status room
    /// and concurrent commitments).
    pub fn of_for_budget(
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        budget: &crate::planning::MemoryBudget,
    ) -> Result<Self, AssessmentError> {
        Self::with_graph(definition, draft, true, Some(budget), |state| {
            let policy = draft.policy();
            AssessmentGraphResourceBounds::derive_with_cache(
                definition,
                draft.load(),
                draft.programs(),
                state,
                policy.method(),
                policy.limits(),
                draft.device().backend(),
                None,
            )
            .map(|(graph, cache)| (graph, Some(cache), ()))
        })
        .map(|(structure, ())| structure)
    }

    /// [`Self::of`], optionally reusing a target-family layout cache from
    /// another plan of the same target (e.g., a pre-planned plain target).
    pub fn of_with_cache(
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        cache: Option<&TargetLayoutCache>,
    ) -> Result<Self, AssessmentError> {
        Self::with_graph(definition, draft, true, None, |state| {
            let policy = draft.policy();
            AssessmentGraphResourceBounds::derive_with_cache(
                definition,
                draft.load(),
                draft.programs(),
                state,
                policy.method(),
                policy.limits(),
                draft.device().backend(),
                cache.map(|c| &c.0),
            )
            .map(|(graph, cache)| (graph, Some(cache), ()))
        })
        .map(|(structure, ())| structure)
    }

    /// [`Self::of`], with the bounds of the draft's target family without
    /// its drafter's writes ([`AssessmentGraphResourceBounds::derive_with_undrafted`]),
    /// which [`Self::undrafted`] charges the target's plan alone with.
    pub fn with_undrafted(
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
    ) -> Result<(Self, UndraftedBounds), AssessmentError> {
        Self::with_undrafted_with_cache(definition, draft, None)
    }

    /// [`Self::with_undrafted`], optionally reusing a target-family layout cache
    /// from another plan of the same target.
    pub fn with_undrafted_with_cache(
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        cache: Option<&TargetLayoutCache>,
    ) -> Result<(Self, UndraftedBounds), AssessmentError> {
        Self::with_graph(definition, draft, true, None, |state| {
            let policy = draft.policy();
            AssessmentGraphResourceBounds::derive_with_undrafted_and_cache(
                definition,
                draft.load(),
                draft.programs(),
                state,
                policy.method(),
                policy.limits(),
                draft.device().backend(),
                cache.map(|c| &c.0),
            )
            .map(|(graph, undrafted, cache)| (graph, Some(cache), undrafted))
        })
    }

    /// The structure of `plain`'s charge, the target's plan alone at a
    /// drafted plan's holding of its experts
    /// (`ExecutionPlanDraft::holding_as`), whose target and vision families'
    /// bounds are the drafted plan's `undrafted` ([`Self::with_undrafted`]):
    /// every other family of `plain` is outlined here, those not again.
    pub fn undrafted(
        definition: &ModelDefinition,
        plain: &ExecutionPlanDraft,
        undrafted: UndraftedBounds,
    ) -> Result<Self, AssessmentError> {
        Self::with_graph(definition, plain, false, None, |state| {
            let policy = plain.policy();
            AssessmentGraphResourceBounds::of_target(
                definition,
                plain.load(),
                plain.programs(),
                state,
                policy.method(),
                policy.limits(),
                plain.device().backend(),
                undrafted.target,
                undrafted.vision,
                undrafted.readout,
            )
            .map(|graph| (graph, None, ()))
        })
        .map(|(structure, ())| structure)
    }

    /// Single-owner derivation reusing non-target graph families and
    /// `self.target_cache` while rebuilding every load, state, process, and
    /// context-sensitivity field through [`Self::with_graph`] under
    /// `self.budget` so no field can drift from [`Self::of_for_budget`].
    fn reusing_non_target_inner(
        &self,
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        build_fit_models: bool,
    ) -> Result<Self, AssessmentError> {
        Self::with_graph(definition, draft, build_fit_models, self.budget.as_ref(), |state| {
            let policy = draft.policy();
            self.graph
                .derive_reusing_non_target_with_cache(
                    definition,
                    draft.load(),
                    draft.programs(),
                    state,
                    policy.method(),
                    policy.limits(),
                    draft.device().backend(),
                    self.target_cache.as_ref(),
                )
                .map(|(graph, cache)| (graph, Some(cache), ()))
        })
        .map(|(structure, ())| structure)
    }

    /// The structure of `draft`'s charge, a draft that differs from this
    /// structure's only in how its target routed experts are held (banked vs
    /// resident, scratch window size, or pass): certifies only `draft`'s
    /// target family (reusing this structure's target-family layout cache,
    /// its state copy family when recurrent bank capacity is unchanged, and
    /// its drafter family when `pass_chunk_div` is unchanged), reusing
    /// `readout` and `vision` from `self`.
    pub fn reusing_non_target(
        &self,
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
    ) -> Result<Self, AssessmentError> {
        self.reusing_non_target_inner(definition, draft, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idle_class_demand(
        &self,
        pass: crate::PassLaunches,
        limits: crate::ResourceLimits,
        load: &crate::ModelLoadPlan,
        mirrors_upload: bool,
        graph_cost: seismic::GraphCost,
    ) -> Result<crate::memory::ClaimDemand, AssessmentError> {
        self.graph
            .idle_class_demand(pass, limits, load, mirrors_upload, graph_cost)
            .map_err(AssessmentError::Plan)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idle_class_bytes(
        &self,
        pass: crate::PassLaunches,
        limits: crate::ResourceLimits,
        load: &crate::ModelLoadPlan,
        graph_cost: seismic::GraphCost,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
    ) -> Result<u64, AssessmentError> {
        self.graph
            .idle_class_bytes(pass, limits, load, graph_cost, topology, executor)
            .map_err(AssessmentError::Plan)
    }

    /// Incremental device state-pool bytes demanded by a `pass`-launch prompt
    /// chain in `Window` history domains beyond what 1-launch `state_bytes`
    /// reserves (`StateSizer::chained_window_state_bytes`).
    pub fn chained_window_state_bytes(
        &self,
        context_limit: u64,
        pass: crate::PassLaunches,
    ) -> Result<u64, AssessmentError> {
        self.state_sizer
            .chained_window_state_bytes(context_limit, pass)
    }

    /// Single-owner derivation of `DeviceProcessBytes` from a backend, driver
    /// identity, kernel count, certified graph binding constants, device
    /// allocations, per-component weight/state demand, and optional budget
    /// spare room.
    #[allow(clippy::too_many_arguments)]
    fn derive_device_process(
        backend: seismic::BackendName,
        driver: Option<&str>,
        kernels: u64,
        graph: &AssessmentGraphResourceBounds,
        allocations: impl IntoIterator<Item = (usize, u64)>,
        components: crate::planning::ComponentDemands,
        deferred_bank_bytes: u64,
        startup_state_bytes: u64,
        budget: Option<&crate::planning::MemoryBudget>,
    ) -> Result<DeviceProcessBytes, AssessmentError> {
        let target_binding_constants = graph
            .binding_constant_allocations
            .iter()
            .filter(|&&(owner, _)| owner == 3)
            .fold(0u64, |acc, &(_, bytes)| acc.saturating_add(bytes));
        let device_spare_budget = budget.map(|budget| {
            let committed = components
                .peak_committed_device_bytes(deferred_bank_bytes, target_binding_constants)
                .saturating_add(startup_state_bytes);
            budget.device_spare_budget(committed)
        });
        DeviceProcessBytes::derive_for_driver(
            backend,
            driver,
            kernels,
            allocations
                .into_iter()
                .chain(graph.binding_constant_allocations.iter().copied()),
            device_spare_budget,
        )
        .map_err(AssessmentError::Memory)
    }

    /// Single-owner derivation of `(HostProcessBytes, DeviceProcessBytes)` from
    /// a draft, its certified `graph` bounds, its weight/state commitment, and
    /// its optional live `budget`. Shared by [`Self::with_graph`] and
    /// [`Self::at_pass`] so pass transitions can never drift from
    /// [`Self::of_for_budget`] when `graph.binding_constant_allocations` or
    /// `graph` kernel sets vary with `pass`.
    #[allow(clippy::too_many_arguments)]
    fn derive_process_bytes(
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        graph: &AssessmentGraphResourceBounds,
        components: crate::planning::ComponentDemands,
        deferred_bank_bytes: u64,
        startup_state_bytes: u64,
        budget: Option<&crate::planning::MemoryBudget>,
    ) -> Result<(HostProcessBytes, DeviceProcessBytes), AssessmentError> {
        let backend = draft.device().backend();
        let driver = draft.device().executor().driver();
        let load = draft.load();
        let host_process =
            HostProcessBytes::from_graph_bounds(definition, draft.programs(), graph, backend)
                .map_err(AssessmentError::Memory)?;
        let effective_budget = budget
            .copied()
            .or_else(|| crate::planning::MemoryBudget::of_stable(draft.device()).ok());
        let allocations = load
            .device_allocations()
            .map_err(AssessmentError::Memory)?;
        let device_process = Self::derive_device_process(
            backend,
            Some(driver),
            host_process.kernels,
            graph,
            allocations,
            components,
            deferred_bank_bytes,
            startup_state_bytes,
            effective_budget.as_ref(),
        )?;
        Ok((host_process, device_process))
    }

    /// The structure of `draft`'s charge, a draft that differs from this
    /// structure's in its pass (`ModelLoadPlan::pass`), pass form
    /// (`direct_prefill_once`, `pass_chunk_div`, `pass_experts_shared`), or
    /// bank ceiling: reuses non-target graph families and `self.target_cache`
    /// while deriving every load, state, process, and context-sensitivity term
    /// through [`Self::with_graph`] so pricing matches [`Self::of_for_budget`]
    /// by construction.
    pub fn at_pass(&self, definition: &ModelDefinition, draft: &ExecutionPlanDraft) -> Result<Self, AssessmentError> {
        self.reusing_non_target_inner(definition, draft, false)
    }

    /// The structure of `draft`'s charge with the graph bounds `graph`
    /// derives from its state plan, and what else `graph` gives.
    fn with_graph<T>(
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        build_fit_models: bool,
        budget: Option<&crate::planning::MemoryBudget>,
        graph: impl FnOnce(
            &crate::StateResourcePlan,
        ) -> Result<
            (
                AssessmentGraphResourceBounds,
                Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
                T,
            ),
            crate::GraphError,
        >,
    ) -> Result<(Self, T), AssessmentError> {
        let _scope =
            crate::programs::graph::sizing::SizingScope::enter_with_device(draft.device().properties());
        let policy = draft.policy();
        let load = draft.load();
        if policy.selection().head != policy.method().drafts() {
            return Err(AssessmentError::Memory(
                "assessment method and head selection disagree".into(),
            ));
        }
        if policy.selection().head != load.head().is_some()
            || policy.selection().vision != load.vision().is_some()
        {
            return Err(AssessmentError::Memory(
                "assessment selection disagrees with the load plan".into(),
            ));
        }
        let state = state_plan(definition, draft)?;
        let prepared_state_bytes = (
            state.capacity().workload_state_bytes,
            state.startup_state_bytes().map_err(AssessmentError::Memory)?,
        );
        let prepared_state_largest_allocation = state
            .largest_single_allocation()
            .map_err(AssessmentError::Memory)?;
        let (graph, target_cache, more) = graph(&state).map_err(AssessmentError::Graph)?;
        let state_sizer = std::sync::Arc::new(StateSizer::from_state(state, draft.policy().method()));
        let host_table_bytes = load.host_table_bytes().map_err(AssessmentError::Memory)?;
        let header = AssessmentHeaderBounds::derive(load).map_err(AssessmentError::Memory)?;
        let prepared_components = crate::planning::ComponentDemands::from_load_and_constants(
            load,
            &graph.binding_constant_allocations,
        )
        .map_err(AssessmentError::Memory)?;
        let prepared_deferred_bank_bytes =
            crate::planning::deferred_bank_bytes(load).map_err(AssessmentError::Memory)?;
        let prepared_load_largest_allocation = load
            .largest_single_device_allocation()
            .map_err(AssessmentError::Memory)?;
        let (host_process, device_process) = Self::derive_process_bytes(
            definition,
            draft,
            &graph,
            prepared_components,
            prepared_deferred_bank_bytes,
            prepared_state_bytes.1,
            budget,
        )?;
        let bank_slot_model = if build_fit_models && load.expert_bank().is_some() {
            Some(BankSlotModel::of(load, draft.device().backend()).map_err(AssessmentError::Memory)?)
        } else {
            None
        };
        let base_weight_placement = if build_fit_models {
            let crate::WeightPlacement { held, host, streamed, tables } =
                load.weight_placement().map_err(AssessmentError::Memory)?;
            let stored = held
                .checked_add(host)
                .and_then(|v| v.checked_add(streamed))
                .and_then(|v| v.checked_add(tables))
                .ok_or_else(|| AssessmentError::Memory("weight placement bytes overflow".to_owned()))?;
            Some((stored, tables))
        } else {
            None
        };
        let held_pass = graph.target.group_demand.most();
        // `group_largest_allocation` depends only on `largest_rows` / `places`
        // / model geometry except when selected attention (`PickedBuffers`) is
        // present, which `has_selected_attention` already covers.
        let context_sensitive_graphs = *graph.target.prefill_arena.at(held_pass)
            > graph.covered_workspace_bytes()
            || has_selected_attention(definition)
            || !matches!(draft.policy().codec(), magnitude_state::KvCodec::Dense);
        Ok((
            Self {
                graph,
                host_process,
                device_process,
                budget: budget.copied(),
                prepared_context: definition.decoder.context_limit,
                prepared_state_bytes,
                prepared_state_largest_allocation,
                state_sizer,
                host_table_bytes,
                component_upload_bytes: header.component_upload_bytes,
                head_upload_peak_bytes: header.head_upload_peak_bytes,
                target_upload_peak_bytes: header.target_upload_peak_bytes,
                target_staging_peak_bytes: header.target_staging_peak_bytes,
                prepared_load_key: PreparedLoadKey::of(load),
                prepared_components,
                prepared_qualification_peak_bytes: header.qualification_peak_bytes,
                prepared_deferred_bank_bytes,
                prepared_load_largest_allocation,
                bank_slot_model,
                base_weight_placement,
                target_cache,
                context_sensitive_graphs,
                context_bounds_cache: std::sync::Arc::new(std::sync::Mutex::new(
                    std::collections::BTreeMap::new(),
                )),
            },
            more,
        ))
    }

    /// Context-resolved graph bounds and state single-allocation ceiling at
    /// `context_limit`: O(1) borrow at `context_limit >= prepared_context` or
    /// for context-invariant models, and cached per `context_limit` (reusing
    /// `self.target_cache` when available) for context-sensitive models.
    fn context_bounds(
        &self,
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        context_limit: u64,
    ) -> Result<ContextBounds<'_>, AssessmentError> {
        if context_limit >= self.prepared_context {
            return Ok(ContextBounds::Borrowed {
                graph: &self.graph,
                state_largest_allocation: self.prepared_state_largest_allocation,
            });
        }
        if !self.context_sensitive_graphs {
            let (_, state_largest_allocation) = self
                .state_sizer
                .state_bytes_and_largest_allocation_at_context(context_limit)?;
            return Ok(ContextBounds::Borrowed {
                graph: &self.graph,
                state_largest_allocation,
            });
        }
        if let Some(cached) = self
            .context_bounds_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&context_limit)
            .cloned()
        {
            return Ok(ContextBounds::Cached(cached));
        }
        let _planning = seismic::PlanningSession::begin();
        let _scope = crate::programs::graph::sizing::SizingScope::enter_with_device(
            draft.device().properties(),
        );
        let mut ctx_definition = definition.clone();
        ctx_definition.decoder.context_limit = context_limit;
        let state = state_plan(&ctx_definition, draft)?;
        let state_largest_allocation = state
            .largest_single_allocation()
            .map_err(AssessmentError::Memory)?;
        let policy = draft.policy();
        let self_key = std::ptr::from_ref(self) as usize;
        let transient_cache = self.target_cache.clone().or_else(|| {
            CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| cell.borrow().caches.get(&self_key).cloned())
        });
        let (graph, certified_cache) = self
            .graph
            .derive_reusing_non_target_with_cache(
                &ctx_definition,
                draft.load(),
                draft.programs(),
                &state,
                policy.method(),
                policy.limits(),
                draft.device().backend(),
                transient_cache.as_ref(),
            )
            .map_err(AssessmentError::Graph)?;
        if self.target_cache.is_none() {
            CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
                let mut state = cell.borrow_mut();
                if state.depth > 0 {
                    if state.caches.len() >= MAX_CONTEXT_BOUNDS_TARGET_CACHES
                        && !state.caches.contains_key(&self_key)
                    {
                        state.caches.clear();
                    }
                    state.caches.insert(self_key, certified_cache);
                }
            });
        }
        let data = std::sync::Arc::new(ContextBoundsData {
            graph,
            state_largest_allocation,
        });
        self.context_bounds_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(context_limit, std::sync::Arc::clone(&data));
        Ok(ContextBounds::Cached(data))
    }

    pub(crate) fn state_bytes_at_context(
        &self,
        context_limit: u64,
    ) -> Result<(u64, u64), AssessmentError> {
        self.state_bytes_at_context_and_conversations(
            context_limit,
            self.state_sizer.limits.conversations,
        )
    }

    /// Marginal unsharded rank-0 drafter `head_state` bytes at `context_limit`
    /// (`0` when the model has no head history domains).
    pub fn head_state_bytes_at_context(&self, context_limit: u64) -> Result<u64, AssessmentError> {
        if self.state_sizer.head_history.is_empty() {
            return Ok(0);
        }
        let (with_head, _) = self.state_bytes_at_context(context_limit)?;
        let (without_head, _) = ResourcePlanner::state_bytes_from_layout(
            &self.state_sizer.target_history,
            &self.state_sizer.target_recurrent,
            &[],
            context_limit,
            self.state_sizer.method,
            self.state_sizer.limits,
            self.state_sizer.capacity_bytes,
            self.state_sizer.seeded_banks,
        )
        .map_err(AssessmentError::Plan)?;
        Ok(with_head.saturating_sub(without_head))
    }

    fn state_bytes_at_context_and_conversations(
        &self,
        context_limit: u64,
        conversations: std::num::NonZeroUsize,
    ) -> Result<(u64, u64), AssessmentError> {
        if context_limit == self.prepared_context
            && conversations == self.state_sizer.limits.conversations
        {
            Ok(self.prepared_state_bytes)
        } else {
            self.state_sizer
                .state_bytes_at_context_and_conversations(context_limit, conversations)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compose_charge(
        &self,
        context_bounds: &ContextBounds<'_>,
        state_bytes: (u64, u64),
        components: crate::planning::ComponentDemands,
        qualification_peak_bytes: u64,
        deferred_bank_bytes: u64,
        graph_cost: seismic::GraphCost,
        device_process: DeviceProcessBytes,
        load_largest_allocation: u64,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        let graph = context_bounds.graph();
        let header = AssessmentHeaderBounds {
            qualification_peak_bytes,
            target_upload_peak_bytes: self.target_upload_peak_bytes,
            target_staging_peak_bytes: self.target_staging_peak_bytes,
            head_upload_peak_bytes: self.head_upload_peak_bytes,
            component_upload_bytes: self.component_upload_bytes,
        };
        let bounds = header
            .with_graph_resource_bound(graph, graph_cost, self.host_process, device_process)
            .map_err(AssessmentError::Memory)?;
        let held_pass = graph.target.group_demand.most();
        let largest_single_allocation = graph
            .largest_single_allocation(held_pass)
            .max(context_bounds.state_largest_allocation())
            .max(load_largest_allocation);
        AssessmentMemoryCharge::compose_components(
            components,
            bounds,
            state_bytes.0,
            state_bytes.1,
            self.host_table_bytes,
            deferred_bank_bytes,
            held_pass,
        )
        .map(|charge| {
            charge
                .with_binding_constant_allocations(graph.binding_constant_allocations.clone())
                .with_largest_single_allocation(largest_single_allocation)
        })
        .map_err(AssessmentError::Memory)
    }

    /// The charge of `draft`, a draft of this structure, at `definition`'s
    /// context: reuses all form-invariant terms hoisted in [`Self::with_graph`]
    /// and only recomputes what varies with context or bank slots.
    pub fn charge(
        &self,
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        self.charge_with_pricing(definition, draft, draft.device().graph_pricing())
    }

    /// [`Self::charge`] priced at `pricing` without cloning `draft`.
    pub fn charge_with_pricing(
        &self,
        definition: &ModelDefinition,
        draft: &ExecutionPlanDraft,
        pricing: crate::platform::GraphPricing,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        self.charge_at_context_with_pricing(definition, definition.decoder.context_limit, draft, pricing)
    }

    /// [`Self::charge_with_pricing`] evaluated at `context_limit` without
    /// mutating `ModelDefinition`.
    pub fn charge_at_context_with_pricing(
        &self,
        definition: &ModelDefinition,
        context_limit: u64,
        draft: &ExecutionPlanDraft,
        pricing: crate::platform::GraphPricing,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        let state_bytes = self.state_bytes_at_context(context_limit)?;
        let bounds = self.context_bounds(definition, draft, context_limit)?;
        self.charge_with_state_and_pricing(context_limit, state_bytes, &bounds, draft, pricing)
    }

    fn charge_with_state_and_pricing(
        &self,
        context_limit: u64,
        state_bytes: (u64, u64),
        context_bounds: &ContextBounds<'_>,
        draft: &ExecutionPlanDraft,
        pricing: crate::platform::GraphPricing,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        let graph = context_bounds.graph();
        let load = draft.load();
        let (
            components,
            qualification_peak_bytes,
            deferred_bank_bytes,
            device_process,
            load_largest_allocation,
        ) = if PreparedLoadKey::of(load) == self.prepared_load_key
            && state_bytes.1 == self.prepared_state_bytes.1
            && std::ptr::eq(graph, &self.graph)
        {
            (
                self.prepared_components,
                self.prepared_qualification_peak_bytes,
                self.prepared_deferred_bank_bytes,
                self.device_process,
                self.prepared_load_largest_allocation,
            )
        } else {
            let components = crate::planning::ComponentDemands::from_load_and_constants(
                load,
                &graph.binding_constant_allocations,
            )
            .map_err(AssessmentError::Memory)?;
            let qualification_peak_bytes = AttestedPrograms::qualification_peak_bytes(load)
                .map_err(AssessmentError::Memory)?;
            let deferred_bank_bytes = crate::planning::deferred_bank_bytes(load)
                .map_err(AssessmentError::Memory)?;
            let effective_budget = self
                .budget
                .or_else(|| crate::planning::MemoryBudget::of_stable(draft.device()).ok());
            let allocations = load
                .device_allocations()
                .map_err(AssessmentError::Memory)?;
            let device_process = Self::derive_device_process(
                draft.device().backend(),
                Some(draft.device().executor().driver()),
                self.host_process.kernels,
                graph,
                allocations,
                components,
                deferred_bank_bytes,
                state_bytes.1,
                effective_budget.as_ref(),
            )?;
            let load_largest_allocation = load
                .largest_single_device_allocation()
                .map_err(AssessmentError::Memory)?;
            (
                components,
                qualification_peak_bytes,
                deferred_bank_bytes,
                device_process,
                load_largest_allocation,
            )
        };
        let held_pass = graph.target.group_demand.most();
        let mut idle_class_demand = graph
            .idle_class_demand(
                held_pass,
                draft.policy().limits(),
                load,
                seismic::mirrors_upload_to_device(
                    draft.device().topology(),
                    draft.device().executor(),
                ),
                pricing.cost(),
            )
            .map_err(AssessmentError::Plan)?;
        let chained_window = self.chained_window_state_bytes(context_limit, held_pass)?;
        if chained_window > 0 {
            idle_class_demand.device = idle_class_demand
                .device
                .checked_add(chained_window)
                .ok_or_else(|| {
                    AssessmentError::Memory(
                        "idle class demand with chained window state overflows".to_owned(),
                    )
                })?;
        }
        self.compose_charge(
            context_bounds,
            state_bytes,
            components,
            qualification_peak_bytes,
            deferred_bank_bytes,
            pricing.cost(),
            device_process,
            load_largest_allocation,
        )
        .map(|charge| charge.with_idle_class_demand(idle_class_demand))
    }

    /// The charge of this banked structure at `(slots, places, paths)` and
    /// `pricing`, using precomputed `state_bytes`, context-resolved
    /// `context_bounds`, and `BankSlotModel` without cloning `draft`, and
    /// re-deriving `DeviceProcessBytes` at the evaluated `budget` spare room
    /// (matching `AssessmentMemoryCharge::at_bank_slots`).
    #[allow(clippy::too_many_arguments)]
    fn charge_at_slots_places_and_paths(
        &self,
        context_bounds: &ContextBounds<'_>,
        state_bytes: (u64, u64),
        bank: &crate::planning::ExpertBankPlan,
        slots: u64,
        places: u64,
        paths: crate::planning::BankPaths,
        pricing: crate::platform::GraphPricing,
        budget: &crate::planning::MemoryBudget,
    ) -> Result<AssessmentMemoryCharge, AssessmentError> {
        let graph = context_bounds.graph();
        let model = self
            .bank_slot_model
            .as_ref()
            .expect("invariant violated: charge_at_slots_places_and_paths requires a banked StructuralCharge");
        let (sized_bank, components, qualification_peak, deferred_bank_bytes) = model
            .charge_terms(
                bank,
                slots,
                places,
                paths,
                self.prepared_components.head_binding_constants,
                self.prepared_components.vision_binding_constants,
            )
            .map_err(AssessmentError::Memory)?;
        let allocations = model
            .device_allocations_for_bank(&sized_bank)
            .map_err(AssessmentError::Memory)?;
        let target_binding_constants = graph
            .binding_constant_allocations
            .iter()
            .filter(|&&(owner, _)| owner == 3)
            .fold(0u64, |acc, &(_, bytes)| acc.saturating_add(bytes));
        let committed = components
            .peak_committed_device_bytes(deferred_bank_bytes, target_binding_constants)
            .saturating_add(state_bytes.1);
        let device_process = self
            .device_process
            .with_replayed_slack(
                model.backend,
                allocations
                    .into_iter()
                    .chain(graph.binding_constant_allocations.iter().copied()),
                Some(budget.device_spare_budget(committed)),
            )
            .map_err(AssessmentError::Memory)?;
        let load_largest_allocation = model
            .largest_single_device_allocation(&sized_bank)
            .map_err(AssessmentError::Memory)?;
        self.compose_charge(
            context_bounds,
            state_bytes,
            components,
            qualification_peak,
            deferred_bank_bytes,
            pricing.cost(),
            device_process,
            load_largest_allocation,
        )
    }
}

fn resource_capacity(draft: &ExecutionPlanDraft) -> Result<ResourceCapacity, AssessmentError> {
    Ok(ResourceCapacity {
        domain_bytes: crate::MemoryBudget::of_stable(draft.device())
            .map_err(|error| AssessmentError::Plan(error.to_string()))?
            .capacity(),
        tensor_operations: crate::TensorOperations::of(draft.device().tensor_operations()),
        allocations: draft.device().allocations(),
    })
}

/// The state plan of `definition` planned as `draft`, at its context.
fn state_plan(definition: &ModelDefinition, draft: &ExecutionPlanDraft) -> Result<crate::StateResourcePlan, AssessmentError> {
    let policy = draft.policy();
    ResourcePlanner::state_plan(
        definition,
        draft.load(),
        policy.method(),
        policy.codec(),
        policy.limits(),
        resource_capacity(draft)?,
    )
    .map_err(AssessmentError::Plan)
}

/// The plain decode step's demand of `definition` planned as `draft`,
/// under its planned history codec, derived directly from `SizingDraft`'s
/// decode-regime launch census.
pub fn decode_demand(definition: &ModelDefinition, draft: &ExecutionPlanDraft) -> Result<DecodeDemand, AssessmentError> {
    let _scope =
        crate::programs::graph::sizing::SizingScope::enter_with_device(draft.device().properties());
    let policy = draft.policy();
    let capacity = resource_capacity(draft)?;
    super::demand::decode_demand_direct(
        definition,
        draft.load(),
        policy.codec(),
        policy.method(),
        policy.limits(),
        capacity,
        draft.device().backend(),
        false,
    )
}

/// The executor the draft plans on.
fn planned_executor<'a>(
    draft: &ExecutionPlanDraft,
    topology: &'a DeviceTopology,
) -> Result<&'a Executor, AssessmentError> {
    topology.resolve(draft.device().selector()).ok_or_else(|| {
        AssessmentError::Memory(format!(
            "planned device {} is absent from the topology",
            draft.device().selector()
        ))
    })
}

/// Precomputed streamed-layer and executor-cost figures shared across every
/// served tier's bank path pricing and streamed decode estimation in one
/// assessment finish.
pub struct PricedBankContext {
    pub layers: magnitude_cost_model::StreamedLayers,
    pub figures: seismic::measure::pricing::Figures,
    pub read: magnitude_cost_model::ReadLine,
    pub prefill_stage: Option<crate::planning::PrefillStageRates>,
    pub lookahead: bool,
    pub num_layers: u64,
    pub least_move_bytes: u64,
}

impl PricedBankContext {
    /// Precompute the streamed layers and target census cost figures for
    /// `prepared` if it has an expert bank form. Returns `Ok(None)` for
    /// non-banked models or when `streamed_layers` is not yet measured.
    pub fn new(
        prepared: &PreparedExecutionAssessment,
        costs: &ExecutorCosts,
        figures: &super::StreamedFigures,
    ) -> Result<Option<Self>, AssessmentError> {
        let Some(bank) = prepared.forms.bank() else {
            return Ok(None);
        };
        let bank_plan = bank
            .form
            .draft
            .load()
            .expert_bank()
            .expect("a bank form holds an expert bank");
        let (layers, priced) = super::pool::join(
            || super::streamed_layers(bank_plan, costs, figures),
            || costs.figures(&prepared.all_censuses()),
        );
        let super::Priced::Measured(layers) = layers else {
            return Ok(None);
        };
        let least_move_bytes = bank_plan
            .least_move_bytes()
            .map_err(AssessmentError::Memory)?;
        Ok(Some(Self {
            layers,
            figures: priced,
            read: figures.read,
            prefill_stage: crate::planning::prefill_stage_rates_of(costs, figures),
            lookahead: lookahead(prepared.draft()),
            num_layers: bank_plan.layers().len() as u64,
            least_move_bytes,
        }))
    }
}

/// O(1)-per-slot path record pricer derived from a prepared assessment's
/// cached `TargetCensus` and measured executor/streamed figures, matching
/// `magnitude_cost_model::BankPrices::paths` bit-for-bit without re-certifying
/// graphs.
struct BankPathPricer<'a> {
    layers: &'a magnitude_cost_model::StreamedLayers,
    read: magnitude_cost_model::ReadLine,
    prefill_stage: Option<crate::planning::PrefillStageRates>,
    compute: magnitude_cost_model::FormSeconds,
    num_layers: u64,
    least_move_bytes: u64,
    decode_rows: u64,
}

impl<'a> BankPathPricer<'a> {
    fn from_context(
        context_limit: u64,
        prepared: &PreparedExecutionAssessment,
        context: &'a PricedBankContext,
        decode_rows: u64,
    ) -> Result<Self, AssessmentError> {
        let limits = prepared.draft().policy().limits();
        let prior = crate::planning::prior(context_limit, limits)?;
        let target = prepared.target_census();
        let pricing = Pricing {
            figures: &context.figures,
            lookahead: context.lookahead,
        };
        let compute = target.each(|census| {
            magnitude_cost_model::step_seconds(census, &pricing, 1, prior.decode_depth)
        })?;
        Ok(Self {
            layers: &context.layers,
            read: context.read,
            prefill_stage: context.prefill_stage,
            compute,
            num_layers: context.num_layers,
            least_move_bytes: context.least_move_bytes,
            decode_rows,
        })
    }

    fn paths_at(&self, held: &HeldSlots) -> Result<crate::planning::BankPaths, AssessmentError> {
        let saturation_bytes = seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
        let records = self
            .layers
            .path_records(
                self.read,
                self.compute,
                self.least_move_bytes,
                held,
                self.num_layers,
                self.decode_rows,
                saturation_bytes,
            )
            .unwrap_or(magnitude_cost_model::PathRecords::NONE);
        Ok(crate::planning::BankPaths::Priced {
            line: self.read,
            records,
        })
    }
}

/// Clone `draft`'s `ExpertBankPlan` at `(slots, places, paths)` and size its
/// linked host tier against `room` beside `charge`, without cloning
/// `ModelLoadPlan` or `ProgramPlan`.
fn size_bank_with_host_tier(
    draft: &ExecutionPlanDraft,
    slots: u64,
    places: u64,
    paths: crate::planning::BankPaths,
    prefill_stage: Option<crate::planning::PrefillStageRates>,
    charge: &AssessmentMemoryCharge,
    budget: &crate::planning::MemoryBudget,
) -> Result<Result<crate::planning::ExpertBankPlan, crate::CapacityError>, AssessmentError> {
    use crate::planning::{HostTier, PassLaunches};

    let mut bank = draft
        .load()
        .expert_bank()
        .expect("a bank form holds an expert bank")
        .clone();
    bank.places = places;
    bank.paths = paths;
    bank.prefill_stage = prefill_stage;
    if slots < bank.floor() || slots > bank.max_slots() {
        return Err(AssessmentError::Plan(
            "an expert bank holds from its floor to its ceiling, at most every expert of each layer".into(),
        ));
    }
    bank.slots = slots;
    // Preserve the device-capacity ceiling independent of unallocated KV so
    // `may_hold_homes()` remains true whenever all experts fit in VRAM alone.
    bank.ceiling = bank.ceiling.max(slots).min(bank.max_slots());
    bank.resident = bank.whole_at(slots);
    bank.pass = PassLaunches::FLOOR;
    if draft.device().host_tier() != Some(HostTier::Linked) {
        return Ok(Ok(bank));
    }
    let Some(ceiling) = bank.host_ceiling().filter(|&ceiling| ceiling > 0 && !bank.whole()) else {
        return Ok(Ok(bank));
    };
    if let Some((required, available, _)) = budget.host_shortfall(draft, charge, 0)? {
        return Ok(Err(crate::CapacityError::new(
            crate::ResourceKind::HostStaging,
            required,
            available,
        )));
    }
    let left = |host_slots: u64| -> Result<i64, AssessmentError> {
        let growth = bank.host_cache(host_slots).map_err(AssessmentError::Memory)?;
        Ok(budget.host_left(draft, charge, growth)?)
    };
    let most = if left(ceiling)? >= 0 {
        ceiling
    } else {
        let (mut lo, mut hi) = (0u64, ceiling);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if left(mid)? >= 0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    bank.host_slots = most;
    Ok(Ok(bank))
}

/// Fit `charge` against `budget`, falling back to unload-on-vision
/// (`without_head_park`, 0 `head_park_host` in host RAM and exact
/// `decode_reimport` on VRAM) when host RAM is the limiting store on a split
/// discrete GPU — matching runtime `evict_optional_component`.
fn fit_charge_with_head_park_fallback(
    budget: &crate::planning::MemoryBudget,
    topology: &DeviceTopology,
    executor: &seismic::Executor,
    charge: AssessmentMemoryCharge,
    resident_with_idle: bool,
) -> Result<(AssessmentMemoryCharge, crate::AssessmentFit), AssessmentError> {
    let run_fit = |c: &AssessmentMemoryCharge| {
        if resident_with_idle {
            budget.fit_resident(topology, executor, c)
        } else {
            budget.fit(topology, executor, c)
        }
    };
    let fit = run_fit(&charge)?;
    if let AssessmentFitVerdict::DoesNotFit { limiting, .. } = fit.verdict {
        if !crate::platform::is_unified_host(topology, executor)
            && limiting == topology.host_ram().id()
        {
            if let Some(unparked) = charge
                .without_head_park()
                .map_err(AssessmentError::Memory)?
            {
                let unparked_fit = run_fit(&unparked)?;
                if matches!(unparked_fit.verdict, AssessmentFitVerdict::Fits) {
                    return Ok((unparked, unparked_fit));
                }
            }
        }
    }
    Ok((charge, fit))
}

/// Binary-search the maximum bank slots in `floor..=ceiling_slots` that fit
/// `budget` at fixed `(state_bytes, tier_places, paths, pricing)`. Returns
/// `Ok(Ok((slots, charge, fit)))` when the floor fits, or `Ok(Err(floor_fit))`
/// when the floor does not fit (never fabricating capacity).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn fit_bank_slots_at_paths(
    bank_plan: &crate::planning::ExpertBankPlan,
    structure: &StructuralCharge,
    context_bounds: &ContextBounds<'_>,
    ceiling_slots: u64,
    state_bytes: (u64, u64),
    tier_places: u64,
    paths: crate::planning::BankPaths,
    pricing: crate::platform::GraphPricing,
    topology: &DeviceTopology,
    executor: &seismic::Executor,
    budget: &crate::planning::MemoryBudget,
) -> Result<
    Result<(u64, AssessmentMemoryCharge, crate::AssessmentFit), crate::AssessmentFit>,
    AssessmentError,
> {
    let holds = |fit: &crate::AssessmentFit| matches!(fit.verdict, AssessmentFitVerdict::Fits);
    let floor = bank_plan.floor_with_paths(paths);
    if floor > ceiling_slots {
        // Priced path records pushed the mandatory floor past `ceiling_slots`:
        // report a clean `DoesNotFit` shortfall instead of aborting assessment
        // with a hard `Plan` error, so windowed / relaxed rungs can still run.
        let device_store = budget
            .device
            .store
            .unwrap_or_else(|| topology.host_ram().id());
        if floor <= bank_plan.max_slots() {
            let floor_charge = structure.charge_at_slots_places_and_paths(
                context_bounds,
                state_bytes,
                bank_plan,
                floor,
                tier_places,
                paths,
                pricing,
                budget,
            )?;
            let (_, floor_fit) = fit_charge_with_head_park_fallback(
                budget,
                topology,
                executor,
                floor_charge,
                false,
            )?;
            if !holds(&floor_fit) {
                return Ok(Err(floor_fit));
            }
            let floor_bytes = bank_plan
                .resident_charge(floor)
                .map_err(AssessmentError::Memory)?;
            let ceiling_bytes = bank_plan
                .resident_charge(ceiling_slots)
                .map_err(AssessmentError::Memory)?;
            let deficit_bytes = NonZeroU64::new(floor_bytes.saturating_sub(ceiling_bytes).max(1))
                .expect("non-zero deficit");
            return Ok(Err(crate::AssessmentFit {
                verdict: AssessmentFitVerdict::DoesNotFit {
                    limiting: device_store,
                    deficit_bytes,
                },
                domains: floor_fit.domains,
            }));
        }
        let ceiling_charge = structure.charge_at_slots_places_and_paths(
            context_bounds,
            state_bytes,
            bank_plan,
            ceiling_slots,
            tier_places,
            bank_plan.paths,
            pricing,
            budget,
        )?;
        let ceiling_fit = budget.fit(topology, executor, &ceiling_charge)?;
        let slot_bytes = bank_plan
            .slot_bytes()
            .map_err(AssessmentError::Memory)?;
        let extra_bytes = (floor - ceiling_slots)
            .saturating_mul(slot_bytes)
            .max(1);
        let deficit_bytes = NonZeroU64::new(extra_bytes).expect("non-zero deficit");
        return Ok(Err(crate::AssessmentFit {
            verdict: AssessmentFitVerdict::DoesNotFit {
                limiting: device_store,
                deficit_bytes,
            },
            domains: ceiling_fit.domains,
        }));
    }
    let floor_charge = structure.charge_at_slots_places_and_paths(
        context_bounds,
        state_bytes,
        bank_plan,
        floor,
        tier_places,
        paths,
        pricing,
        budget,
    )?;
    let (floor_charge, floor_fit) =
        fit_charge_with_head_park_fallback(budget, topology, executor, floor_charge, false)?;
    if !holds(&floor_fit) {
        return Ok(Err(floor_fit));
    }
    let elastic_budget = budget.for_elastic_bank();
    let (mut lo, mut short) = (floor, ceiling_slots + 1);
    let mut best = (floor_charge, floor_fit);
    while short - lo > 1 {
        let mid = lo + (short - lo) / 2;
        let charge = structure.charge_at_slots_places_and_paths(
            context_bounds,
            state_bytes,
            bank_plan,
            mid,
            tier_places,
            paths,
            pricing,
            &elastic_budget,
        )?;
        let (charge, fit) =
            fit_charge_with_head_park_fallback(&elastic_budget, topology, executor, charge, false)?;
        if holds(&fit) {
            lo = mid;
            best = (charge, fit);
        } else {
            short = mid;
        }
    }
    let (charge, fit) = best;
    Ok(Ok((lo, charge, fit)))
}

/// Settle a streamed bank rung through the same `BankPaths` fixed-point as
/// runtime `ExecutionPlanDraft::with_paths`, binary-searching `floor..=ceiling_slots`
/// at each fixed `paths`. Returns `Ok(Ok((bank, charge, fit)))` when the rung
/// fits, or `Ok(Err(shortfall_fit))` when its floor does not fit.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn settle_bank_rung(
    draft: &ExecutionPlanDraft,
    structure: &StructuralCharge,
    context_bounds: &ContextBounds<'_>,
    ceiling_slots: u64,
    state_bytes: (u64, u64),
    tier_places: u64,
    path_pricer: Option<&BankPathPricer<'_>>,
    pricing: crate::platform::GraphPricing,
    topology: &DeviceTopology,
    executor: &seismic::Executor,
    budget: &crate::planning::MemoryBudget,
) -> Result<
    Result<(crate::planning::ExpertBankPlan, AssessmentMemoryCharge, crate::AssessmentFit), crate::AssessmentFit>,
    AssessmentError,
> {
    let bank_plan = draft
        .load()
        .expert_bank()
        .expect("a bank form holds an expert bank");
    let initial = match path_pricer {
        Some(pricer) => pricer.paths_at(&bank_plan.held_slots(ceiling_slots, 0))?,
        None => bank_plan.paths,
    };
    let (paths, settled, _) = crate::planning::settle_bank_paths(initial, |paths| {
        let fitted = fit_bank_slots_at_paths(
            bank_plan,
            structure,
            context_bounds,
            ceiling_slots,
            state_bytes,
            tier_places,
            paths,
            pricing,
            topology,
            executor,
            budget,
        )?;
        match fitted {
            Err(floor_fit) => Ok::<_, AssessmentError>((Err(floor_fit), None)),
            Ok((slots, charge, fit)) => {
                let next = match path_pricer {
                    Some(pricer) => pricer.paths_at(&bank_plan.held_slots(slots, 0))?,
                    None => paths,
                };
                Ok((Ok((slots, charge, fit)), Some(next)))
            }
        }
    })?;
    match settled {
        Ok((slots, charge, fit)) => {
            let prefill_stage = path_pricer.and_then(|p| p.prefill_stage);
            match size_bank_with_host_tier(draft, slots, tier_places, paths, prefill_stage, &charge, budget)? {
                Ok(sized) => Ok(Ok((sized, charge, fit))),
                Err(short) => {
                    let deficit_bytes = NonZeroU64::new(short.lacks())
                        .expect("invariant violated: host shortfall has zero deficit");
                    Ok(Err(crate::AssessmentFit {
                        verdict: AssessmentFitVerdict::DoesNotFit {
                            limiting: topology.host_ram().id(),
                            deficit_bytes,
                        },
                        domains: fit.domains,
                    }))
                }
            }
        }
        Err(shortfall) => Ok(Err(shortfall)),
    }
}

/// Whether the standard workload of one prepared model fits stable
/// capacity at `definition`'s context (a served context up to the one it
/// was prepared at), its experts held as a load holds them: whole where
/// the room holds them so (a bank of every expert, else their own
/// allocations), else streamed through the most bank slots the room holds,
/// each at its floor of places ([`crate::FloorForms`]); where none fits,
/// the shortfall of the least of them. Arithmetic over the prepared forms'
/// structures ([`StructuralCharge::charge`]), each plan confirmed as a
/// load's is (`StableRoom::fit`), its recorded graphs priced at `pricing`,
/// the machine's graph cost as its records give it now.
pub fn assess_execution_fit(
    definition: &ModelDefinition,
    prepared: &PreparedExecutionAssessment,
    pricing: crate::platform::GraphPricing,
    topology: &DeviceTopology,
    status: &Status,
) -> Result<ExecutionAssessment, AssessmentError> {
    assess_execution_fit_at_context(
        crate::planning::fit_depth(definition),
        prepared,
        pricing,
        topology,
        status,
        None,
    )
}

/// [`assess_execution_fit`] evaluated at `context_limit` without mutating or
/// cloning `ModelDefinition`.
///
/// Adjusts `places`-dependent bank parts (`FileTable`, `ScratchTable`,
/// `Routing`, `Keys`) to `prompt_places_at(limits, context_limit)`, and when
/// `bank_prices` is `Some((costs, figures))` prices `BankPaths::Priced`
/// staging/landing/reserve records via the same fixed-point as runtime
/// `ExecutionPlanDraft::with_paths`.
pub fn assess_execution_fit_at_context(
    context_limit: u64,
    prepared: &PreparedExecutionAssessment,
    pricing: crate::platform::GraphPricing,
    topology: &DeviceTopology,
    status: &Status,
    bank_prices: Option<(&ExecutorCosts, &super::StreamedFigures)>,
) -> Result<ExecutionAssessment, AssessmentError> {
    let owned_context = match bank_prices {
        Some((costs, figures)) => PricedBankContext::new(prepared, costs, figures)?,
        None => None,
    };
    assess_execution_fit_with_priced_bank(
        context_limit,
        prepared,
        pricing,
        topology,
        status,
        owned_context.as_ref(),
    )
}

/// [`assess_execution_fit_at_context`] reusing a precomputed
/// [`PricedBankContext`] across multiple served tiers so `streamed_layers` and
/// `costs.figures` are computed once per assessment finish.
pub fn assess_execution_fit_with_priced_bank(
    context_limit: u64,
    prepared: &PreparedExecutionAssessment,
    pricing: crate::platform::GraphPricing,
    topology: &DeviceTopology,
    status: &Status,
    priced_bank: Option<&PricedBankContext>,
) -> Result<ExecutionAssessment, AssessmentError> {
    let forms = &prepared.forms;
    let device = planned_executor(prepared.draft(), topology)?;
    let budget = crate::planning::MemoryBudget::stable(topology, device, status)?;
    let fit_context_tokens = u32::try_from(context_limit)
        .map_err(|_| AssessmentError::Memory("fit depth exceeds u32".into()))?;
    let fits_with_bank = |structure: &StructuralCharge,
                          load: &crate::ModelLoadPlan,
                          bank: Option<crate::planning::ExpertBankPlan>,
                          charge: &AssessmentMemoryCharge,
                          fit: crate::AssessmentFit,
                          short_context_resident: bool|
     -> Result<_, AssessmentError> {
        let placement = match structure.base_weight_placement {
            Some((stored, tables)) => {
                // Elastic banks verified to run resident at short context settle
                // to 100% VRAM (`HostTier = 0`) at startup/short contexts and
                // only stream if actual KV grows past resident headroom; report
                // settled short-context placement while `fit.bank` retains
                // worst-case full-context slot guarantees.
                let placement_bank = bank.as_ref().filter(|_| !short_context_resident);
                ModelPlacement::of_bank(stored, tables, placement_bank, &fit.domains, topology)
                    .map_err(AssessmentError::Memory)?
            }
            None => ModelPlacement::of(load, &fit.domains, topology)
                .map_err(AssessmentError::Memory)?,
        };
        Ok(ExecutionAssessment::Fits(ExecutionFit {
            fit_context_tokens,
            breakdown: charge.breakdown(&fit.domains).map_err(AssessmentError::Memory)?,
            placement,
            domains: fit.domains,
            bank,
            short_context_resident,
        }))
    };
    let holds = |fit: &crate::AssessmentFit| matches!(fit.verdict, AssessmentFitVerdict::Fits);
    let unified_host = crate::platform::is_unified_host(topology, device);
    let fits_short_context_resident = |structure: &StructuralCharge,
                                       context_bounds: &ContextBounds<'_>,
                                       draft: &ExecutionPlanDraft,
                                       sized: &crate::planning::ExpertBankPlan,
                                       charge: &AssessmentMemoryCharge|
     -> Result<bool, AssessmentError> {
        if sized.whole() {
            return Ok(true);
        }
        if !sized.may_hold_homes() {
            return Ok(false);
        }
        let elastic_budget = budget.for_elastic_bank().for_streamable_whole();
        // Verify short-context residency directly against the settled bank
        // `charge` + exact extra slots to `max_slots` (preserving standing
        // streaming path records instead of resetting `bank.resident = true`),
        // plus incremental KV for a short prompt (`<= 8K`), 1-place prefill
        // workspace, and discrete driver/split-buffer headroom so `Auto` never
        // selects a rung whose first 4K-8K prompt overflows `bank_free()`.
        let whole_bytes = sized
            .resident_charge(sized.max_slots())
            .map_err(AssessmentError::Memory)?;
        let settled_bytes = sized
            .resident_charge(sized.slots)
            .map_err(AssessmentError::Memory)?;
        let extra_to_whole = whole_bytes.saturating_sub(settled_bytes);
        let short_steady = charge
            .short_context_decode_steady_bytes(extra_to_whole, topology, device)
            .map_err(AssessmentError::Memory)?;
        let short_headroom = elastic_budget.device.available.saturating_sub(short_steady);
        let short_ctx = context_limit.min(8192);
        let short_ctx_state = structure.state_bytes_at_context(short_ctx)?;
        let short_kv = short_ctx_state.0.saturating_sub(short_ctx_state.1);
        let floor_idle = context_bounds
            .graph()
            .idle_class_demand(
                crate::planning::PassLaunches::FLOOR,
                draft.policy().limits(),
                draft.load(),
                seismic::mirrors_upload_to_device(topology, device),
                pricing.cost(),
            )
            .map_err(AssessmentError::Plan)?;
        let short_margin = sized
            .tier_block_bytes(crate::planning::BankTier::Bank)
            .saturating_mul(4)
            .max(256 * 1024 * 1024);
        // On discrete split GPUs, static `PassLaunches::FLOOR` assessment sees
        // unsplit graphs (`floor_idle == 0`), minimal conveyor, and pre-context
        // `device_process`; reserve space for the 1-place split prefill buffers
        // + post-tuning workspace + runtime CUDA/Vulkan context (`1 GiB`) so
        // `Auto` only claims short-context residency when a real 4K-8K prompt
        // stays 100% resident with zero bank shrinks.
        let prefill_and_context = if unified_host {
            floor_idle.device
        } else {
            floor_idle.device.max(512 * 1024 * 1024).saturating_add(512 * 1024 * 1024)
        };
        Ok(short_kv
            .saturating_add(prefill_and_context)
            .saturating_add(short_margin)
            <= short_headroom)
    };
    let keep_closer_fit = |best: &mut crate::AssessmentFit, cand: crate::AssessmentFit| {
        if let (
            AssessmentFitVerdict::DoesNotFit { deficit_bytes: c, .. },
            AssessmentFitVerdict::DoesNotFit { deficit_bytes: cur, .. },
        ) = (&cand.verdict, &best.verdict)
        {
            if c < cur {
                *best = cand;
            }
        }
    };
    let is_single_alloc_short = |charge: &AssessmentMemoryCharge, b: &crate::planning::MemoryBudget| {
        charge.largest_single_allocation_bytes > b.max_allocation_bytes
    };

    let is_streamable = forms.bank().is_some();
    let whole_budget = if is_streamable {
        budget.for_streamable_whole()
    } else {
        budget
    };
    let resident_budget = if is_streamable {
        budget.for_streamable_resident()
    } else {
        budget
    };

    struct WholeMiss {
        shortfall: Option<crate::AssessmentFit>,
        single_alloc: bool,
        ceiling: crate::planning::RelaxableCeiling,
    }

    // Try Whole placement (whole bank, else whole resident) on `candidate_forms`.
    // Returns `Ok(Ok(ExecutionAssessment::Fits(..)))` on fit, or
    // `Ok(Err(WholeMiss))` when whole misses.
    let try_whole_on = |candidate_forms: &crate::FloorForms|
     -> Result<Result<ExecutionAssessment, WholeMiss>, AssessmentError> {
        let primary_form = candidate_forms.primary();
        let state_bytes = primary_form
            .structure
            .state_bytes_at_context(context_limit)?;
        let tier_places = crate::planning::prompt_places_at(
            primary_form.draft.policy().limits(),
            context_limit,
        )
        .max(1);
        let path_pricer = match (candidate_forms.bank(), priced_bank) {
            (Some(bank), Some(context)) => Some(BankPathPricer::from_context(
                context_limit,
                prepared,
                context,
                bank.form
                    .draft
                    .load()
                    .expert_bank()
                    .expect("a bank form holds an expert bank")
                    .decode_rows(),
            )?),
            _ => None,
        };
        if let Some(bank) = candidate_forms
            .bank()
            .filter(|bank| bank.points.last() == Some(&bank.experts))
        {
            let bank_bounds = bank.form.structure.context_bounds(
                prepared.definition(),
                &bank.form.draft,
                context_limit,
            )?;
            let bank_plan = bank
                .form
                .draft
                .load()
                .expert_bank()
                .expect("a bank form holds an expert bank");
            let whole_paths = match &path_pricer {
                Some(pricer) => pricer.paths_at(&bank_plan.held_slots(bank.experts, 0))?,
                None => bank_plan.paths,
            };
            let charge = bank.form.structure.charge_at_slots_places_and_paths(
                &bank_bounds,
                state_bytes,
                bank_plan,
                bank.experts,
                tier_places,
                whole_paths,
                pricing,
                &whole_budget,
            )?;
            let (charge, fit) = fit_charge_with_head_park_fallback(
                &whole_budget,
                topology,
                device,
                charge,
                false,
            )?;
            if holds(&fit) {
                let sized = size_bank_with_host_tier(
                    &bank.form.draft,
                    bank.experts,
                    tier_places,
                    whole_paths,
                    priced_bank.and_then(|ctx| ctx.prefill_stage),
                    &charge,
                    &whole_budget,
                )?
                .expect("a whole bank needs no host tier");
                return Ok(Ok(fits_with_bank(
                    &bank.form.structure,
                    bank.form.draft.load(),
                    Some(sized),
                    &charge,
                    fit,
                    true,
                )?));
            }
        }
        let mut single_alloc_short = false;
        let mut relaxable_ceiling = crate::planning::RelaxableCeiling::default();
        let build_ceiling = |resident: &crate::HeldForm,
                             charge: &AssessmentMemoryCharge,
                             fit: &crate::AssessmentFit,
                             graph: &AssessmentGraphResourceBounds| {
            let deficit_bytes = match fit.verdict {
                AssessmentFitVerdict::DoesNotFit { deficit_bytes, .. } => deficit_bytes.get(),
                AssessmentFitVerdict::Fits => 0,
            };
            let head_state_bytes = resident
                .structure
                .head_state_bytes_at_context(context_limit)
                .unwrap_or(0);
            let head_bytes = graph
                .head
                .as_ref()
                .map_or(0, |h| h.committed_bytes)
                .saturating_add(charge.components.map_or(0, |c| c.head_binding_constants));
            let readout_bytes = graph.readout.committed_bytes;
            let common_host_and_proc = charge
                .bounds
                .recorded_graph_bytes
                .saturating_add(charge.bounds.sealed_graph_host_bytes.at_most)
                .saturating_add(charge.bounds.bound_graph_host_bytes)
                .saturating_add(charge.bounds.drafter_graph_host_bytes)
                .saturating_add(head_state_bytes)
                .saturating_add(charge.bounds.host_process.programs)
                .saturating_add(charge.bounds.device_process.programs)
                .saturating_add(charge.bounds.device_process.slack);
            let max_drafting_slots_savings = head_bytes
                .saturating_add(readout_bytes)
                .saturating_add(common_host_and_proc);
            let max_decode_rows_savings = charge
                .bounds
                .graph_bytes
                .saturating_add(common_host_and_proc);
            let embed_reclaim = resident.draft.load().streamed_embedding_reclaim_bytes();
            let max_streamed_embedding_alone_savings = embed_reclaim
                .saturating_add(charge.bounds.target_upload_peak_bytes)
                .saturating_add(charge.bounds.qualification_peak_bytes)
                .saturating_add(charge.bounds.device_process.slack)
                .saturating_add(charge.bounds.host_process.programs)
                .saturating_add(charge.bounds.device_process.programs);
            crate::planning::RelaxableCeiling {
                deficit_bytes,
                max_drafting_slots_savings,
                max_decode_rows_savings,
                max_streamed_embedding_alone_savings,
            }
        };
        let resident = match candidate_forms.resident() {
            Some(resident) => {
                let resident_bounds = resident.structure.context_bounds(
                    prepared.definition(),
                    &resident.draft,
                    context_limit,
                )?;
                let charge = resident.structure.charge_with_state_and_pricing(
                    context_limit,
                    state_bytes,
                    &resident_bounds,
                    &resident.draft,
                    pricing,
                )?;
                let (charge, base_fit) = fit_charge_with_head_park_fallback(
                    &resident_budget,
                    topology,
                    device,
                    charge,
                    false,
                )?;
                if !holds(&base_fit) {
                    single_alloc_short = is_single_alloc_short(&charge, &resident_budget);
                    relaxable_ceiling = build_ceiling(resident, &charge, &base_fit, resident_bounds.graph());
                    Some(base_fit)
                } else {
                    let floor_idle = resident_bounds
                        .graph()
                        .idle_class_demand(
                            crate::planning::PassLaunches::FLOOR,
                            resident.draft.policy().limits(),
                            resident.draft.load(),
                            seismic::mirrors_upload_to_device(topology, device),
                            pricing.cost(),
                        )
                        .map_err(AssessmentError::Plan)?;
                    if floor_idle == crate::memory::ClaimDemand::default() {
                        return Ok(Ok(fits_with_bank(
                            &resident.structure,
                            resident.draft.load(),
                            None,
                            &charge,
                            base_fit,
                            true,
                        )?));
                    }
                    let floor_charge = charge.clone().with_idle_class_demand(floor_idle);
                    let (_, fit) = fit_charge_with_head_park_fallback(
                        &resident_budget,
                        topology,
                        device,
                        floor_charge.clone(),
                        true,
                    )?;
                    if holds(&fit) {
                        return Ok(Ok(fits_with_bank(
                            &resident.structure,
                            resident.draft.load(),
                            None,
                            &charge,
                            fit,
                            true,
                        )?));
                    }
                    single_alloc_short = is_single_alloc_short(&floor_charge, &resident_budget);
                    relaxable_ceiling = build_ceiling(resident, &floor_charge, &fit, resident_bounds.graph());
                    Some(fit)
                }
            }
            None => None,
        };
        Ok(Err(WholeMiss {
            shortfall: resident,
            single_alloc: single_alloc_short,
            ceiling: relaxable_ceiling,
        }))
    };

    struct StreamedMiss {
        shortfall: Option<crate::AssessmentFit>,
        single_alloc: bool,
        max_relaxation_savings: u64,
    }

    // Try Streamed bank settlement (primary bank + `window_ladder` rungs) on
    // `candidate_forms`. Returns `Ok(Ok(ExecutionAssessment::Fits(..)))` on fit,
    // or `Ok(Err(StreamedMiss))` when streamed misses.
    let try_streamed_on = |candidate_forms: &crate::FloorForms|
     -> Result<Result<ExecutionAssessment, StreamedMiss>, AssessmentError> {
        let Some(bank) = candidate_forms.bank() else {
            return Ok(Err(StreamedMiss {
                shortfall: None,
                single_alloc: false,
                max_relaxation_savings: u64::MAX,
            }));
        };
        let state_bytes = bank
            .form
            .structure
            .state_bytes_at_context(context_limit)?;
        let tier_places = crate::planning::prompt_places_at(
            bank.form.draft.policy().limits(),
            context_limit,
        )
        .max(1);
        let bank_bounds = bank.form.structure.context_bounds(
            prepared.definition(),
            &bank.form.draft,
            context_limit,
        )?;
        let bank_plan = bank
            .form
            .draft
            .load()
            .expert_bank()
            .expect("a bank form holds an expert bank");
        let path_pricer = match priced_bank {
            Some(context) => Some(BankPathPricer::from_context(
                context_limit,
                prepared,
                context,
                bank_plan.decode_rows(),
            )?),
            None => None,
        };
        let ceiling_slots = *bank
            .points
            .last()
            .expect("a bank form holds at least one slot point");
        let mut least_fit = match settle_bank_rung(
            &bank.form.draft,
            &bank.form.structure,
            &bank_bounds,
            ceiling_slots,
            state_bytes,
            tier_places,
            path_pricer.as_ref(),
            pricing,
            topology,
            device,
            &budget,
        )? {
            Ok((sized, charge, fit)) => {
                let short_resident = fits_short_context_resident(
                    &bank.form.structure,
                    &bank_bounds,
                    &bank.form.draft,
                    &sized,
                    &charge,
                )?;
                return Ok(Ok(fits_with_bank(
                    &bank.form.structure,
                    bank.form.draft.load(),
                    Some(sized),
                    &charge,
                    fit,
                    short_resident,
                )?));
            }
            Err(shortfall) => shortfall,
        };
        let primary_floor_charge = bank
            .form
            .structure
            .charge_at_slots_places_and_paths(
                &bank_bounds,
                state_bytes,
                bank_plan,
                bank_plan.floor(),
                tier_places,
                bank_plan.paths,
                pricing,
                &budget,
            )
            .ok();
        let primary_single_alloc = primary_floor_charge
            .as_ref()
            .is_some_and(|c| is_single_alloc_short(c, &budget));
        let bank_storage_upper = bank_plan
            .storage_demand()
            .ok()
            .and_then(ClaimDemand::checked_bytes)
            .unwrap_or(u64::MAX);
        let max_window_savings = primary_floor_charge.as_ref().map_or(u64::MAX, |c| {
            bank_storage_upper
                .saturating_add(c.bounds.graph_bytes)
                .saturating_add(c.bounds.recorded_graph_bytes)
                .saturating_add(c.bounds.sealed_graph_host_bytes.at_most)
                .saturating_add(c.bounds.bound_graph_host_bytes)
                .saturating_add(c.bounds.device_process.slack)
        });
        let primary_deficit = match least_fit.verdict {
            AssessmentFitVerdict::DoesNotFit { deficit_bytes, .. } => deficit_bytes.get(),
            AssessmentFitVerdict::Fits => 0,
        };
        if !bank.windowed.is_empty()
            && (primary_single_alloc || primary_deficit <= max_window_savings)
        {
            let _scope = crate::programs::graph::sizing::SizingScope::enter_with_device(
                bank.form.draft.device().properties(),
            );
            // `window_slots` memory is U-shaped (issue #658: intermediate
            // windows can beat both endpoints), so walk the full ladder once
            // the O(1) upper bound confirms a window rung can cover the deficit.
            for windowed in &bank.windowed {
                let Some((rung, structure)) = windowed.structure(
                    &bank.form.draft,
                    bank.experts,
                    &prepared.definition,
                    &bank.form.structure,
                )? else {
                    continue;
                };
                let rung_bounds = structure.context_bounds(
                    prepared.definition(),
                    &rung.draft,
                    context_limit,
                )?;
                let win_ceiling = *rung
                    .points
                    .last()
                    .expect("a windowed bank rung holds at least one slot point");
                match settle_bank_rung(
                    &rung.draft,
                    structure,
                    &rung_bounds,
                    win_ceiling,
                    state_bytes,
                    tier_places,
                    path_pricer.as_ref(),
                    pricing,
                    topology,
                    device,
                    &budget,
                )? {
                    Ok((sized, charge, fit)) => {
                        let short_resident = fits_short_context_resident(
                            structure,
                            &rung_bounds,
                            &rung.draft,
                            &sized,
                            &charge,
                        )?;
                        return Ok(Ok(fits_with_bank(
                            structure,
                            rung.draft.load(),
                            Some(sized),
                            &charge,
                            fit,
                            short_resident,
                        )?));
                    }
                    Err(shortfall) => keep_closer_fit(&mut least_fit, shortfall),
                }
            }
        }
        let max_relaxation_savings = primary_floor_charge.as_ref().map_or(u64::MAX, |c| {
            let embed_reclaim = bank.form.draft.load().streamed_embedding_reclaim_bytes();
            let can_shrink_decode_rows =
                bank_plan.decode_rows() > 8 || bank.form.draft.policy().method().drafts();
            let bank_savings = if can_shrink_decode_rows {
                bank_storage_upper
            } else {
                0
            };
            let head_state = bank
                .form
                .structure
                .head_state_bytes_at_context(context_limit)
                .unwrap_or(0);
            embed_reclaim
                .saturating_add(bank_savings)
                .saturating_add(c.bounds.graph_bytes)
                .saturating_add(c.bounds.recorded_graph_bytes)
                .saturating_add(c.bounds.sealed_graph_host_bytes.at_most)
                .saturating_add(c.bounds.bound_graph_host_bytes)
                .saturating_add(c.bounds.drafter_graph_host_bytes)
                .saturating_add(c.bounds.target_upload_peak_bytes)
                .saturating_add(c.bounds.qualification_peak_bytes)
                .saturating_add(head_state)
                .saturating_add(c.bounds.host_process.programs)
                .saturating_add(c.bounds.device_process.programs)
                .saturating_add(c.bounds.device_process.slack)
        });
        Ok(Err(StreamedMiss {
            shortfall: Some(least_fit),
            single_alloc: primary_single_alloc,
            max_relaxation_savings,
        }))
    };

    // 1. Whole placement on the unrelaxed primary form (fast path: zero
    //    relaxation work when the model already fits).
    let WholeMiss {
        shortfall: resident_short,
        single_alloc: resident_single_alloc,
        ceiling: resident_relaxable_ceiling,
    } = match try_whole_on(forms)? {
        Ok(fits) => return Ok(fits),
        Err(miss) => miss,
    };

    let min_whole_device_floors =
        forms.min_whole_device_floor_bytes(context_limit, topology, device);

    // 2. For streamable MoEs, try Whole placement along the shared
    //    `WholeStreamable` relaxation ladder before falling into Streamed
    //    (matching `ExecutionPlanDraft::place`), pruned in O(1) whenever
    //    non-relaxable whole weights + state exceed device budget.
    if is_streamable {
        let max_whole_available = whole_budget
            .device
            .available
            .max(resident_budget.device.available);
        if let Some(fits) = forms.for_each_relaxed_whole_streamable(
            prepared.definition(),
            min_whole_device_floors,
            max_whole_available,
            |relaxed| match try_whole_on(relaxed)? {
                Ok(fits) => Ok(std::ops::ControlFlow::Break(fits)),
                Err(_) => Ok(std::ops::ControlFlow::Continue(())),
            },
        )? {
            return Ok(fits);
        }

        // 3. Streamed bank on primary + `window_ladder` rungs.
        let (mut least_fit, mut single_alloc_short, max_streamed_savings) =
            match try_streamed_on(forms)? {
                Ok(fits) => return Ok(fits),
                Err(StreamedMiss {
                    shortfall: Some(shortfall),
                    single_alloc,
                    max_relaxation_savings,
                }) => (shortfall, single_alloc, max_relaxation_savings),
                Err(StreamedMiss { shortfall: None, .. }) => unreachable!("banked form has a bank"),
            };

        // 4. Shared `StreamedBank` relaxation ladder (streamed normalization +
        //    `drafting_slots_ladder` + `prefill_rows_ladder` + `decode_rows(8)`),
        //    matching `streamed_in` + `settled_in`, pruned in O(1) whenever
        //    non-banked weights + state exceed device budget or relaxation
        //    savings cannot mathematically cover `least_fit`'s deficit.
        let streamed_deficit = match least_fit.verdict {
            AssessmentFitVerdict::DoesNotFit { deficit_bytes, .. } => deficit_bytes.get(),
            AssessmentFitVerdict::Fits => 0,
        };
        if single_alloc_short || streamed_deficit <= max_streamed_savings {
            let min_streamed_device_floors =
                forms.min_streamed_device_floor_bytes(context_limit, topology, device);
            if let Some(fits) = forms.for_each_relaxed_streamed_bank(
                prepared.definition(),
                min_streamed_device_floors,
                budget.device.available,
                single_alloc_short,
                |relaxed| match try_streamed_on(relaxed)? {
                    Ok(fits) => Ok(std::ops::ControlFlow::Break(fits)),
                    Err(StreamedMiss {
                        shortfall,
                        single_alloc: next_single,
                        ..
                    }) => {
                        if let Some(cand) = shortfall {
                            keep_closer_fit(&mut least_fit, cand);
                        }
                        single_alloc_short = next_single;
                        Ok(std::ops::ControlFlow::Continue(next_single))
                    }
                },
            )? {
                return Ok(fits);
            }
        }

        return match least_fit.verdict {
            AssessmentFitVerdict::DoesNotFit { limiting, deficit_bytes } => {
                Ok(ExecutionAssessment::DoesNotFit(ExecutionShortfall {
                    fit_context_tokens,
                    domains: least_fit.domains,
                    limiting,
                    deficit_bytes,
                }))
            }
            AssessmentFitVerdict::Fits => unreachable!("a form that fits is held above"),
        };
    }

    // 5. Unstreamable / non-banked resident model: walk the shared
    //    `WholeUnstreamed` relaxation ladder (`drafting_slots_ladder` ->
    //    `prefill_rows_ladder` -> `with_decode_rows_cap(8)` ->
    //    `with_streamed_embedding`), matching `ExecutionPlanDraft::place`,
    //    pruned in O(1) whenever non-relaxable whole weights + state exceed
    //    device budget or step-specific savings ceilings cannot cover deficit.
    let mut least = resident_short
        .expect("experts that cannot stream are held whole (`FloorForms::Resident`)");
    if let Some(fits) = forms.for_each_relaxed_whole_unstreamed(
        prepared.definition(),
        min_whole_device_floors,
        budget.device.available,
        resident_relaxable_ceiling,
        resident_single_alloc,
        |relaxed| match try_whole_on(relaxed)? {
            Ok(fits) => Ok(std::ops::ControlFlow::Break(fits)),
            Err(WholeMiss {
                shortfall,
                single_alloc: next_single,
                ..
            }) => {
                if let Some(cand) = shortfall {
                    keep_closer_fit(&mut least, cand);
                }
                Ok(std::ops::ControlFlow::Continue(next_single))
            }
        },
    )? {
        return Ok(fits);
    }
    match least.verdict {
        AssessmentFitVerdict::DoesNotFit { limiting, deficit_bytes } => Ok(ExecutionAssessment::DoesNotFit(ExecutionShortfall {
            fit_context_tokens,
            domains: least.domains,
            limiting,
            deficit_bytes,
        })),
        AssessmentFitVerdict::Fits => unreachable!("a form that fits is held above"),
    }
}

/// The drafter's decode demand for `definition` planned as `draft`, or
/// `Ok(None)` when `draft` does not draft.
pub fn draft_demand(
    definition: &ModelDefinition,
    draft: &ExecutionPlanDraft,
) -> Result<Option<DraftDemand>, AssessmentError> {
    if !draft.policy().method().drafts() {
        return Ok(None);
    }
    let _scope =
        crate::programs::graph::sizing::SizingScope::enter_with_device(draft.device().properties());
    let policy = draft.policy();
    let capacity = resource_capacity(draft)?;
    super::demand::draft_demand_direct(
        definition,
        draft.load(),
        policy.codec(),
        policy.method(),
        policy.limits(),
        capacity,
        draft.device().backend(),
    )
}

/// The prices of every launch of a load of `definition` planned as
/// `planned`, `resident` its plan holding its experts whole
/// ([`LaunchPrices`]): each plan's decode census ([`decode_demand`]) and,
/// when drafted, its drafter census ([`draft_demand`]), on `costs`' figures
/// under `resident`'s lookahead, which the two share.
pub fn launch_prices(
    definition: &ModelDefinition,
    resident: &ExecutionPlanDraft,
    planned: &ExecutionPlanDraft,
    costs: &ExecutorCosts,
) -> Result<LaunchPrices, AssessmentError> {
    let streamed = match planned.load().expert_bank() {
        Some(_) => Some(decode_demand(definition, planned)?.census()),
        None => None,
    };
    let target = TargetCensus::of(decode_demand(definition, resident)?.census(), streamed);
    let draft = draft_demand(definition, planned)?.map(|demand| demand.census());
    let mut censuses = target.censuses();
    if let Some(draft) = &draft {
        censuses.extend(draft.censuses());
    }
    let figures = costs.figures(&censuses);
    Ok(LaunchPrices::with_draft(target, draft, figures, lookahead(resident)))
}

/// Whether the draft's decode runs with lookahead: its resolved policy's.
pub fn lookahead(draft: &ExecutionPlanDraft) -> bool {
    draft.policy().limits().flights().pipelines()
}

/// One prepared model's resident decode speed at each requested depth, from
/// the planned executor's measured kernel costs.
///
/// A banked MoE model that fits resident executes its whole-resident form
/// (`TargetCensus::Banked { resident, .. }`), never its streamed form. When a
/// drafter is attached, speculative rounds are priced through
/// [`magnitude_cost_model::SpeculativePrice::resident`].
pub fn estimate_execution(
    prepared: &PreparedExecutionAssessment,
    costs: &ExecutorCosts,
    request: &AssessmentRequest,
) -> Result<Vec<PerformanceEstimate>, AssessmentError> {
    let census = match prepared.target_census() {
        TargetCensus::Resident(census) => census,
        TargetCensus::Banked { resident, .. } => resident,
    };
    let draft = prepared.draft_census();
    let mut censuses = vec![census];
    if let Some(draft) = draft {
        censuses.extend(draft.censuses());
    }
    let figures = costs.figures(&censuses);
    estimate_decode_speculative(
        census,
        draft,
        &Pricing { figures: &figures, lookahead: lookahead(prepared.draft()) },
        u64::from(request.sequences),
        &performance_depths(request.context_limit, &request.performance_depths),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        ComponentSelection, ExecutionPath, ExecutionPlanner, PlannedMethod,
    };
    use magnitude_state::KvCodec;

    /// The limits the tests plan with.
    pub(crate) use crate::planning::fixtures::LIMITS;

    struct Environment {
        topology: std::sync::Arc<DeviceTopology>,
        status: Status,
        draft: ExecutionPlanDraft,
        definition: ModelDefinition,
    }

    impl Environment {
        /// The draft prepared as assessment prepares it: each way of holding
        /// its experts outlined at its floor.
        fn prepared(&self) -> Box<PreparedExecutionAssessment> {
            let forms = self
                .draft
                .floor_forms::<(), AssessmentError>(&self.definition, None, |draft| {
                    StructuralCharge::of(&self.definition, draft).map(|charge| (charge, ()))
                })
                .unwrap();
            prepare_execution_assessment(self.definition.clone(), forms).unwrap()
        }

        /// The prepared draft's fit.
        fn fit(&self, prepared: &PreparedExecutionAssessment) -> Result<ExecutionAssessment, AssessmentError> {
            assess_execution_fit(
                &self.definition,
                prepared,
                self.draft.device().graph_pricing(),
                &self.topology,
                &self.status,
            )
        }
    }

    fn environment(context_limit: u64) -> Environment {
        environment_within(context_limit, None)
    }

    /// The fixture planned on the host's device, selected as if the host
    /// had exactly `host_room` bytes free where it is given
    /// (`test_support::selected_with_room`).
    fn environment_within(context_limit: u64, host_room: Option<u64>) -> Environment {
        let inventory = std::sync::Arc::new(seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap());
        let catalog = seismic::Devices::new(inventory.clone());
        let selected = match host_room {
            Some(bytes) => crate::test_support::selected_with_room(&catalog, bytes),
            None => crate::platform::select_device(
                &catalog,
                ExecutionPath::Native,
                crate::platform::DeviceRequest::Automatic,
                &ReleaseRate::of_machine(None),
            )
            .unwrap(),
        };
        let mut definition = crate::planning::fixtures::fixture_definition();
        definition.decoder.context_limit = context_limit;
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &selected,
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        Environment {
            status: catalog.status(&catalog.topology(), selected.info.id()),
            topology: catalog.topology(),
            draft,
            definition,
        }
    }

    fn request(context_limit: u32, depths: &[u32]) -> AssessmentRequest {
        AssessmentRequest {
            context_limit,
            performance_depths: depths.to_vec(),
            sequences: 1,
            release: ReleaseRate::of_machine(None),
        }
    }

    /// The fit, whatever depths `_asked` names: it reads none.
    fn assess(environment: &Environment, _asked: &AssessmentRequest) -> ExecutionAssessment {
        environment.fit(&environment.prepared()).unwrap()
    }

    #[test]
    fn fit_depth_is_independent_of_performance_depths() {
        let environment = environment(150_000);
        let ExecutionAssessment::Fits(fit) = assess(
            &environment,
            &request(150_000, &[25_000, 50_000, 50_000, 200_000]),
        )
        else {
            panic!("the fixture fits every supported host");
        };
        assert_eq!(fit.residency(), Residency::Resident);
        let ExecutionFit { fit_context_tokens, domains, breakdown, placement, .. } = fit;
        assert_eq!(fit_context_tokens, 150_000);
        // A resident plan holds every weight in the device's memory: none in
        // a host tier, none read from disk.
        assert_eq!((placement.host_bytes, placement.disk_bytes), (0, 0));
        assert!(placement.device_bytes > 0);
        assert!(breakdown.weights_bytes > 0 && breakdown.context_bytes > 0);
        assert_eq!(
            breakdown.weights_bytes + breakdown.context_bytes + breakdown.overhead_bytes,
            domains.iter().map(|domain| domain.required_bytes).sum::<u64>()
        );
        assert!(domains
            .iter()
            .any(|domain| domain.role == DomainRole::Allocation));
        assert!(domains.iter().all(|domain| domain.remaining_bytes >= 0));
        for domain in &domains {
            assert_eq!(
                i128::from(domain.remaining_bytes),
                i128::from(domain.capacity_bytes)
                    - i128::from(domain.required_bytes)
            );
        }
        // The charge depends on the fit depth only, not on the depths asked.
        let ExecutionAssessment::Fits(ExecutionFit {
            domains: other_domains,
            ..
        }) = assess(&environment, &request(150_000, &[1_000]))
        else {
            panic!("expected a fit");
        };
        assert_eq!(
            other_domains
                .iter()
                .map(|domain| domain.required_bytes)
                .collect::<Vec<_>>(),
            domains
                .iter()
                .map(|domain| domain.required_bytes)
                .collect::<Vec<_>>()
        );
    }

    /// The estimate covers the requested depths within the limit and the
    /// limit itself, slowing with depth.
    #[test]
    fn a_fitting_model_is_estimated_at_each_depth() {
        let environment = environment(150_000);
        let request = request(150_000, &[25_000, 50_000, 50_000, 200_000]);
        let prepared = environment.prepared();
        let costs = crate::assessment::fixtures::costs();
        let estimates = estimate_execution(&prepared, &costs, &request).unwrap();
        assert_eq!(
            estimates
                .iter()
                .map(|estimate| estimate.context_tokens)
                .collect::<Vec<_>>(),
            vec![25_000, 50_000, 150_000]
        );
        for pair in estimates.windows(2) {
            assert!(pair[0].tokens_per_second > pair[1].tokens_per_second);
        }
        assert!(estimates
            .iter()
            .all(|estimate| estimate.tokens_per_second.is_finite()));
    }

    /// A device whose domain cannot back one full context's history is
    /// assessed like any other, never failing to plan: the fit at the fit
    /// depth gives the verdict.
    #[test]
    fn a_context_beyond_the_domains_history_capacity_is_assessed() {
        // The fixture stores 256 bytes of history per token: 150,000 tokens
        // are 38.4 MB, beyond a 16 MiB domain.
        let environment = environment_within(150_000, Some(16 << 20));
        let fit_context_tokens = match environment.fit(&environment.prepared()).unwrap() {
            ExecutionAssessment::Fits(fit) => fit.fit_context_tokens,
            ExecutionAssessment::DoesNotFit(shortfall) => shortfall.fit_context_tokens,
        };
        assert_eq!(fit_context_tokens, 150_000);
    }

    fn rtx3090_cuda(host: u64) -> (DeviceTopology, Status, crate::platform::SelectedDevice) {
        use crate::platform::GraphPricing;
        const GRAPHS: seismic::GraphCost = seismic::GraphCost::Pooled {
            graph: 92_663,
            launch: 8_102,
            granule: 2 << 20,
        };
        let topology = seismic::fixtures::recorded::rtx3090();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cuda)
            .unwrap()
            .clone();
        let status = Status {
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
        let device = crate::platform::selected(&topology, &status, &release, info, GraphPricing::Measured(GRAPHS));
        (topology, status, device)
    }

    /// A 256K MoE model evaluated at a 32K tier charges
    /// `prompt_places_at(limits, 32768)` for `BankPart::{Keys, Routing,
    /// FileTable, ScratchTable}` (matching a fresh `ModelLoadPlan` at 32K)
    /// rather than freezing them at 256K.
    #[test]
    fn tier_scaled_bank_places_match_fresh_plan_at_smaller_context() {
        use crate::planning::fixtures::{
            gemma_moe_fixture_manifest, routed_fixture_definition, RoutedShape,
        };
        let (topology, status, device) = rtx3090_cuda(64 << 30);
        let shape = RoutedShape {
            layers: 4,
            experts: 64,
            selected: 8,
            hidden: 1024,
            intermediate: 512,
        };
        let prepare_at = |context_limit: u64| {
            let mut definition = routed_fixture_definition(shape);
            definition.decoder.context_limit = context_limit;
            let manifest = gemma_moe_fixture_manifest(&definition);
            let draft = ExecutionPlanner::prepare(
                &device,
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                LIMITS,
            )
            .unwrap();
            let forms = draft
                .floor_forms::<(), AssessmentError>(&definition, None, |draft| {
                    StructuralCharge::of(&definition, draft).map(|charge| (charge, ()))
                })
                .unwrap();
            prepare_execution_assessment(definition, forms).unwrap()
        };

        let prepared_256k = prepare_at(262_144);
        let prepared_32k = prepare_at(32_768);
        let places_256k = crate::planning::prompt_places_at(LIMITS, 262_144);
        let places_32k = crate::planning::prompt_places_at(LIMITS, 32_768);
        assert!(places_32k < places_256k);

        let ExecutionAssessment::Fits(fit_from_256k) = assess_execution_fit_at_context(
            32_768,
            &prepared_256k,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("the 4-layer MoE fixture fits the RTX 3090 at 32K");
        };
        let bank_from_256k = fit_from_256k
            .bank
            .expect("the routed fixture holds an expert bank");
        assert_eq!(bank_from_256k.places, places_32k);

        let bank_256k = prepared_256k
            .forms
            .bank()
            .unwrap()
            .form
            .draft
            .load()
            .expert_bank()
            .unwrap();
        let fresh_load_32k = prepared_32k.forms.bank().unwrap().form.draft.load();
        let fresh_bank_32k = fresh_load_32k.expert_bank().unwrap();
        assert_eq!(bank_256k.places, places_256k);
        assert_eq!(fresh_bank_32k.places, places_32k);
        assert!(
            bank_256k.places_storage_demand(places_32k).unwrap().shared
                < bank_256k.places_storage_demand(places_256k).unwrap().shared,
            "32K tier must charge strictly less for places-dependent bank parts than 256K"
        );
        assert_eq!(
            bank_256k
                .storage_demand_at(bank_from_256k.slots, places_32k, bank_from_256k.paths)
                .unwrap(),
            fresh_bank_32k
                .storage_demand_at(bank_from_256k.slots, fresh_bank_32k.places, bank_from_256k.paths)
                .unwrap(),
        );
        let model_256k = prepared_256k
            .forms
            .bank()
            .unwrap()
            .form
            .structure
            .bank_slot_model
            .as_ref()
            .unwrap();
        let tier_weight_demand = model_256k
            .weight_demand_at(bank_256k, bank_from_256k.slots, places_32k, bank_from_256k.paths)
            .unwrap();
        let fresh_weight_demand =
            ClaimDemand::checked_sum(fresh_load_32k.weight_demands().unwrap()).unwrap();
        assert_eq!(tier_weight_demand, fresh_weight_demand);
    }

    /// With measured executor/streamed figures,
    /// `assess_execution_fit_at_context` charges the exact same
    /// `BankPaths::Priced` staging/reserve/landing records as runtime
    /// `ExecutionPlanDraft::place` / `with_bank`.
    #[test]
    fn priced_assessment_matches_runtime_bank_paths_and_storage_demand() {
        use crate::planning::fixtures::{
            gemma_moe_fixture_manifest, routed_fixture_definition, RoutedShape,
        };
        let (topology, status, device) = rtx3090_cuda(64 << 30);
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 4,
            experts: 64,
            selected: 8,
            hidden: 1024,
            intermediate: 512,
        });
        definition.decoder.context_limit = 4096;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |draft| {
                StructuralCharge::of(&definition, draft).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition.clone(), forms).unwrap();

        let costs = crate::assessment::synthetic::costs();
        let figures = crate::assessment::synthetic::streamed_figures();
        let steps = costs.clone();
        let prices = crate::assessment::Priced::Measured(crate::PlanPrices::new(
            costs.clone(),
            figures.clone(),
            Box::new(move |def, banked| {
                let launch = crate::assessment::launch_prices(
                    def,
                    &banked.held_whole(def)?,
                    banked,
                    &steps,
                )?;
                Ok(Box::new(move |rows, depth| Ok(launch.launch(rows, depth)?)))
            }),
        ));

        let runtime = draft
            .clone()
            .with_bank::<AssessmentMemoryCharge>(&definition, None, &prices)
            .unwrap();
        let runtime_bank = runtime
            .draft()
            .load()
            .expert_bank()
            .expect("runtime plan holds an expert bank");
        assert!(
            matches!(
                runtime_bank.paths,
                crate::planning::BankPaths::Priced { records, .. }
                    if records.ahead > 0 && records.reserve > 0
            ),
            "synthetic prices must yield nonzero priced path records, got {:?}",
            runtime_bank.paths
        );

        let ExecutionAssessment::Fits(assessed_priced) = assess_execution_fit_at_context(
            4096,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            Some((&costs, &figures)),
        )
        .unwrap()
        else {
            panic!("priced assessment fits the RTX 3090");
        };
        let assessed_bank = assessed_priced
            .bank
            .expect("priced assessment holds an expert bank");
        assert_eq!(assessed_bank.paths, runtime_bank.paths);
        assert_eq!(assessed_bank.slots, runtime_bank.slots);
        assert_eq!(
            assessed_bank.storage_demand().unwrap(),
            runtime_bank.storage_demand().unwrap(),
        );
        let bank_form = prepared.forms.bank().unwrap();
        let prepared_bank = bank_form.form.draft.load().expert_bank().unwrap();
        let assessed_weight_demand = bank_form
            .form
            .structure
            .bank_slot_model
            .as_ref()
            .unwrap()
            .weight_demand_at(
                prepared_bank,
                assessed_bank.slots,
                assessed_bank.places,
                assessed_bank.paths,
            )
            .unwrap();
        let runtime_weight_demand =
            ClaimDemand::checked_sum(runtime.draft().load().weight_demands().unwrap()).unwrap();
        assert_eq!(assessed_weight_demand, runtime_weight_demand);

        let ExecutionAssessment::Fits(assessed_unpriced) = assess_execution_fit_at_context(
            4096,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("unpriced assessment fits the RTX 3090");
        };
        assert_eq!(
            assessed_unpriced.bank.unwrap().paths,
            crate::planning::BankPaths::Unpriced
        );
    }

    /// A banked MoE model that fits resident must be priced using its
    /// `TargetCensus::Banked { resident, .. }` census, never its `streamed`
    /// census (which carries streaming-only calls and submission boundaries).
    #[test]
    fn resident_banked_moe_estimate_execution_uses_resident_census() {
        let env = environment(4096);
        let mut prepared = env.prepared();
        let resident_demand = prepared.demand.clone();
        let mut streamed_demand = resident_demand.clone();
        streamed_demand.boundaries = resident_demand.boundaries + 100;
        prepared.whole = Some(resident_demand.clone());
        prepared.demand = streamed_demand.clone();
        prepared.target_census = std::sync::OnceLock::new();

        let costs = crate::assessment::fixtures::costs();
        let req = request(4096, &[1024]);
        let estimates = estimate_execution(&prepared, &costs, &req).unwrap();
        let resident_census = resident_demand.census();
        let streamed_census = streamed_demand.census();
        let figures = costs.figures(&[&resident_census, &streamed_census]);
        let pricing = Pricing {
            figures: &figures,
            lookahead: lookahead(prepared.draft()),
        };
        let expected_resident =
            1.0 / magnitude_cost_model::step_seconds(&resident_census, &pricing, 1, 1024)
                .unwrap()
                .total();
        let streamed_tps =
            1.0 / magnitude_cost_model::step_seconds(&streamed_census, &pricing, 1, 1024)
                .unwrap()
                .total();
        assert!(
            expected_resident > streamed_tps,
            "streamed boundaries must make streamed slower than resident"
        );
        assert!(
            (estimates[0].tokens_per_second - expected_resident).abs() < 1e-9,
            "estimate_execution returned {:.3} tok/s, expected resident {:.3} (streamed was {:.3})",
            estimates[0].tokens_per_second,
            expected_resident,
            streamed_tps,
        );
    }

    /// Reproduces F-051 on `cliqa-r3-cuda` (30.97 GiB host RAM, A10G 23 GiB,
    /// `qwen3.8-flash-next:gguf:q2`): `DomainFit::remaining_bytes` on `HostRam`
    /// excludes the host expert tier's elastic cache (`28.93 GB`), so checking
    /// `remaining_bytes (28.96 GB) >= tables (28.43 GB)` without subtracting
    /// `host_tier_cache` double-spent host RAM and reported an impossible
    /// `host_bytes = 49.64 GB` on a 30.97 GiB host.
    #[test]
    fn placement_subtracts_host_tier_cache_before_caching_lookup_tables_in_ram() {
        let (topology, _, _) = rtx3090_cuda(33_258_901_504);
        let host_ram = topology.host_ram().id();

        const TOTAL_RAM: u64 = 33_258_901_504; // 30.97 GiB
        const REQUIRED_RAM: u64 = 4_303_246_443;
        const REMAINING_RAM: i64 = (TOTAL_RAM - REQUIRED_RAM) as i64; // 28.96 GB
        const DEVICE_HELD: u64 = 14_799_694_272;
        const HOST_ONLY_EXPERTS: u64 = 21_211_968_640;
        const HOST_TIER_CACHE: u64 = 28_930_211_840; // inclusive host tier cache
        const STREAMED_EXPERTS: u64 = 5_507_481_600;
        const LOOKUP_TABLES: u64 = 28_430_000_000;

        let tight_domains = [DomainFit {
            role: DomainRole::Staging,
            domain: host_ram,
            capacity_bytes: TOTAL_RAM,
            required_bytes: REQUIRED_RAM,
            remaining_bytes: REMAINING_RAM,
        }];
        let tight = ModelPlacement::from_parts(
            DEVICE_HELD,
            HOST_ONLY_EXPERTS,
            STREAMED_EXPERTS,
            LOOKUP_TABLES,
            HOST_TIER_CACHE,
            &tight_domains,
            &topology,
        )
        .unwrap();
        assert_eq!(tight.device_bytes, DEVICE_HELD);
        assert_eq!(tight.host_bytes, HOST_ONLY_EXPERTS, "host_bytes must not double-spend RAM with host tier cache");
        assert!(tight.host_bytes < TOTAL_RAM, "host_bytes ({}) must not exceed physical RAM ({TOTAL_RAM})", tight.host_bytes);
        assert_eq!(tight.disk_bytes, STREAMED_EXPERTS);
        assert_eq!(tight.lookup_disk_bytes, LOOKUP_TABLES, "lookup tables stay on SSD when host tier cache consumes RAM");

        // When host RAM genuinely fits BOTH host tier cache and lookup tables
        // (e.g. 128 GiB host), lookup tables are cached in host RAM.
        const LARGE_RAM: u64 = 128 * (1 << 30);
        let large_domains = [DomainFit {
            role: DomainRole::Staging,
            domain: host_ram,
            capacity_bytes: LARGE_RAM,
            required_bytes: REQUIRED_RAM,
            remaining_bytes: (LARGE_RAM - REQUIRED_RAM) as i64,
        }];
        let large = ModelPlacement::from_parts(
            DEVICE_HELD,
            HOST_ONLY_EXPERTS,
            STREAMED_EXPERTS,
            LOOKUP_TABLES,
            HOST_TIER_CACHE,
            &large_domains,
            &topology,
        )
        .unwrap();
        assert_eq!(large.host_bytes, HOST_ONLY_EXPERTS + LOOKUP_TABLES);
        assert_eq!(large.lookup_disk_bytes, 0);
    }

    fn gb10_cuda(host: u64) -> (DeviceTopology, Status, crate::platform::SelectedDevice) {
        use crate::platform::GraphPricing;
        const GRAPHS: seismic::GraphCost = seismic::GraphCost::Pooled {
            graph: 92_663,
            launch: 8_102,
            granule: 2 << 20,
        };
        let topology = seismic::fixtures::recorded::gb10();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cuda)
            .unwrap()
            .clone();
        let status = Status {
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
        let device = crate::platform::selected(&topology, &status, &release, info, GraphPricing::Measured(GRAPHS));
        (topology, status, device)
    }

    fn prepare_routed_moe(
        device: &crate::platform::SelectedDevice,
        shape: crate::planning::fixtures::RoutedShape,
        context_limit: u64,
    ) -> Box<PreparedExecutionAssessment> {
        use crate::planning::fixtures::{gemma_moe_fixture_manifest, routed_fixture_definition};
        let mut definition = routed_fixture_definition(shape);
        definition.decoder.context_limit = context_limit;
        let manifest = gemma_moe_fixture_manifest(&definition);
        let draft = ExecutionPlanner::prepare(
            device,
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
        )
        .unwrap();
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |draft| {
                StructuralCharge::of(&definition, draft).map(|charge| (charge, ()))
            })
            .unwrap();
        prepare_execution_assessment(definition, forms).unwrap()
    }

    /// On a discrete GPU where 512K KV forces the routed MoE bank to stream
    /// below its ceiling, depth-aware projection preserves the 512K fit while
    /// settling strictly more device slots at shorter live depths, maintains
    /// `vram + host <= experts` disjointness, and accounts for concurrent
    /// `sequences` without fabricating infeasible capacity.
    #[test]
    fn depth_aware_projection_increases_slots_at_shorter_depths_on_discrete_gpu() {
        use crate::planning::fixtures::RoutedShape;
        let (topology, status, device) = rtx3090_cuda(64 << 30);
        let shape = RoutedShape {
            layers: 32,
            experts: 64,
            selected: 8,
            hidden: 2048,
            intermediate: 1024,
        };
        let prepared = prepare_routed_moe(&device, shape, 524_288);

        let ExecutionAssessment::Fits(fit) = assess_execution_fit_at_context(
            524_288,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("the routed MoE fixture must fit RTX 3090 at 512K via elastic bank shrink");
        };
        assert_eq!(fit.fit_context_tokens, 524_288);
        let bank = fit
            .streamed_bank()
            .expect("at 512K KV the routed MoE fixture must stream on 24 GiB VRAM");
        assert!(bank.slots >= bank.floor() && bank.slots < bank.max_slots());

        let at_512k = prepared
            .settled_bank_at_depth(bank, 524_288, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("512K depth must be feasible at sequences=1");
        assert_eq!(at_512k.slots, bank.slots, "max-context depth must match fitted bank slots");

        let at_128k = prepared
            .settled_bank_at_depth(bank, 131_072, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("128K depth must be feasible");
        let at_4k = prepared
            .settled_bank_at_depth(bank, 4_096, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("4K depth must be feasible");

        assert!(at_4k.slots >= at_128k.slots);
        assert!(at_128k.slots >= at_512k.slots);
        assert!(
            at_4k.slots > at_512k.slots,
            "shorter 4K depth ({}) must project strictly more slots than 512K ({})",
            at_4k.slots,
            at_512k.slots
        );
        assert!(at_4k.slots <= bank.max_slots());

        // Disjointness invariant: vram + host <= experts at every projected depth.
        for depth in [4_096u64, 131_072, 524_288] {
            let held = prepared
                .projected_held_slots_at_depth(bank, depth, 1, device.graph_cost, &topology, &status)
                .unwrap()
                .expect("feasible depth must yield HeldSlots");
            for layer_idx in 0..bank.layers().len() {
                let (vram, host) = held.layer(layer_idx);
                let experts = bank.layers()[layer_idx].experts as usize;
                assert!(
                    vram + host <= experts,
                    "depth {depth} layer {layer_idx}: vram ({vram}) + host ({host}) > experts ({experts})"
                );
            }
        }

        // Pricing decode speed with depth-aware projected holdings yields
        // strictly higher tok/s at 4K than fixed 512K slots, matches fixed
        // 512K slots at 512K, and leaves floor performance unchanged.
        let costs = crate::assessment::synthetic::costs();
        let figures = crate::assessment::synthetic::streamed_figures();
        let crate::assessment::Priced::Measured(layers) =
            crate::assessment::streamed_layers(bank, &costs, &figures)
        else {
            panic!("synthetic figures must produce measured streamed layers");
        };
        let priced_figures = costs.figures(&prepared.all_censuses());
        let step_pricing = Pricing {
            figures: &priced_figures,
            lookahead: lookahead(prepared.draft()),
        };
        let target = prepared.target_census();
        let tps_at = |depth: u32, held: &HeldSlots| -> f64 {
            let compute = target
                .each(|census| magnitude_cost_model::step_seconds(census, &step_pricing, 1, depth))
                .unwrap();
            1.0 / layers
                .step_seconds(None, figures.read, held, 1.0, compute)
                .total_seconds
        };
        let held_4k = prepared
            .projected_held_slots_at_depth(bank, 4_096, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .unwrap();
        let held_512k = prepared
            .projected_held_slots_at_depth(bank, 524_288, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .unwrap();
        let fixed_512k = bank.held_slots_runtime(bank.slots, bank.host_slots);
        let floor_held = bank.held_slots_runtime(bank.floor(), bank.host_slots);
        assert!(
            tps_at(4_096, &held_4k) > tps_at(4_096, &fixed_512k),
            "4K projected residency ({:.2} tok/s) must beat fixed 512K slots ({:.2} tok/s)",
            tps_at(4_096, &held_4k),
            tps_at(4_096, &fixed_512k)
        );
        assert!(
            (tps_at(524_288, &held_512k) - tps_at(524_288, &fixed_512k)).abs() < 1e-9,
            "512K projected residency must match fixed 512K slots"
        );
        assert!(
            tps_at(4_096, &held_4k) >= tps_at(4_096, &floor_held),
            "projected residency must be at least floor performance"
        );

        // Higher concurrency (`sequences`) charges more KV and must never
        // project more slots than `sequences = 1` (and returns `None` when
        // infeasible rather than fabricating capacity).
        let at_128k_seq4 = prepared
            .settled_bank_at_depth(bank, 131_072, 4, device.graph_cost, &topology, &status)
            .unwrap();
        if let Some(seq4) = at_128k_seq4 {
            assert!(seq4.slots <= at_128k.slots);
            assert!(seq4.slots >= bank.floor());
        }
        let infeasible = prepared
            .settled_bank_at_depth(bank, 524_288, 8, device.graph_cost, &topology, &status)
            .unwrap();
        assert!(
            infeasible.is_none(),
            "8x 512K KV exceeds 24 GiB VRAM and must return None rather than fabricating capacity"
        );
        assert!(
            prepared
                .projected_held_slots_at_depth(bank, 524_288, 8, device.graph_cost, &topology, &status)
                .unwrap()
                .is_none(),
            "projected_held_slots_at_depth must propagate None for infeasible 8x 512K"
        );
    }

    /// On a unified-memory topology (single shared store, no linked host tier),
    /// depth-aware projection scales device slots against the single unified
    /// store with zero host-tier slots, never double-counting UMA headroom.
    #[test]
    fn depth_aware_projection_respects_unified_memory_without_host_double_count() {
        use crate::planning::fixtures::RoutedShape;
        let (topology, status, device) = gb10_cuda(120 << 30);
        let shape = RoutedShape {
            layers: 32,
            experts: 128,
            selected: 8,
            hidden: 4096,
            intermediate: 4096,
        };
        let prepared = prepare_routed_moe(&device, shape, 524_288);

        let ExecutionAssessment::Fits(fit) = assess_execution_fit_at_context(
            524_288,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("the routed MoE fixture must fit GB10 UMA at 512K via elastic bank shrink");
        };
        assert_eq!(fit.fit_context_tokens, 524_288);
        let bank = fit
            .streamed_bank()
            .expect("at 512K KV the routed MoE fixture must stream on GB10 UMA");
        assert_eq!(bank.host_slots, 0, "unified memory must have no linked host tier");

        let at_4k = prepared
            .settled_bank_at_depth(bank, 4_096, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("4K depth must fit on GB10 UMA");
        let at_512k = prepared
            .settled_bank_at_depth(bank, 524_288, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("512K depth must fit on GB10 UMA");

        assert_eq!(at_512k.slots, bank.slots);
        assert_eq!(at_4k.host_slots, 0, "projected UMA bank must never add linked host slots");
        assert!(
            at_4k.slots > at_512k.slots,
            "shorter 4K depth ({}) must project more unified slots than 512K ({})",
            at_4k.slots,
            at_512k.slots
        );

        let held_4k = prepared
            .projected_held_slots_at_depth(bank, 4_096, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .unwrap();
        assert_eq!(held_4k.host, 0, "unified memory HeldSlots must have zero host tier");
        assert!(held_4k.slots > bank.slots as usize);
    }

    /// Issue #413 (Bug #3): For a partial-offload streamed MoE
    /// (`!runs_resident_at_short_context()`), `fit.placement` and `ExpertShares`
    /// report `fit.bank.slots` at the configured served context. Pricing decode
    /// speed at a 50K comparison depth must share that same `fit.bank` source of
    /// truth rather than re-settling to ~200+ VRAM slots from 50K state — so a
    /// squeezed 1M-context fit is strictly slower than a 128K-context fit and
    /// agrees with its placement bar, while infeasible multi-sequence workloads
    /// still return `None`.
    #[test]
    fn partial_offload_performance_held_slots_match_fitted_placement_across_contexts() {
        use crate::planning::fixtures::RoutedShape;
        use crate::platform::GraphPricing;
        const GIB: u64 = 1 << 30;
        const GRAPHS: seismic::GraphCost = seismic::GraphCost::Pooled {
            graph: 92_663,
            launch: 8_102,
            granule: 2 << 20,
        };
        // 16 GiB discrete CUDA GPU with 64 GiB host RAM (RTX 4080 SUPER class).
        let topology = seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(
            seismic::BackendName::Cuda,
            16 * GIB,
        ));
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cuda)
            .unwrap()
            .clone();
        let status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 64 * GIB),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device =
            crate::platform::selected(&topology, &status, &release, info, GraphPricing::Measured(GRAPHS));

        // Partial-offload MoE mirroring Qwen4 35B A3B on 16 GiB VRAM:
        // 10 attention layers (10 GiB KV at 1M, 1.25 GiB at 128K), 256 experts,
        // and >16 GiB total weights (`!short_context_resident`), so 1M squeezes
        // the bank far below 128K's bank slots.
        let shape = RoutedShape {
            layers: 10,
            experts: 256,
            selected: 8,
            hidden: 2048,
            intermediate: 2048,
        };
        let prepared = prepare_routed_moe(&device, shape, 1_048_576);

        let ExecutionAssessment::Fits(fit_1m) = assess_execution_fit_at_context(
            1_048_576,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("partial-offload MoE fixture must fit 16 GiB at 1M via streamed bank");
        };
        let ExecutionAssessment::Fits(fit_128k) = assess_execution_fit_at_context(
            131_072,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("partial-offload MoE fixture must fit 16 GiB at 128K via streamed bank");
        };

        assert!(
            !fit_1m.runs_resident_at_short_context(),
            "partial-offload MoE (>16 GiB weights) must not be short_context_resident at 1M"
        );
        assert!(
            !fit_128k.runs_resident_at_short_context(),
            "partial-offload MoE (>16 GiB weights) must not be short_context_resident at 128K"
        );
        let bank_1m = fit_1m.streamed_bank().expect("1M must stream");
        let bank_128k = fit_128k.streamed_bank().expect("128K must stream");
        assert!(
            bank_1m.slots < bank_128k.slots,
            "1M KV must squeeze VRAM slots ({}) strictly below 128K ({})",
            bank_1m.slots,
            bank_128k.slots
        );
        assert!(
            fit_1m.placement.device_bytes < fit_128k.placement.device_bytes,
            "1M GPU placement ({}) must be strictly smaller than 128K ({})",
            fit_1m.placement.device_bytes,
            fit_128k.placement.device_bytes
        );

        // At 50K comparison depth, performance_held_slots_at_depth matches the
        // fitted placement bank rather than re-settling to 50K elastic slots.
        let held_1m_at_50k = fit_1m
            .performance_held_slots_at_depth(&prepared, 50_000, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("1-sequence 50K depth must be feasible");
        let held_128k_at_50k = fit_128k
            .performance_held_slots_at_depth(&prepared, 50_000, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("1-sequence 50K depth must be feasible");
        assert_eq!(
            held_1m_at_50k,
            bank_1m.held_slots_runtime(bank_1m.slots, bank_1m.host_slots),
            "1M partial-offload speed holdings at 50K must match 1M placement bank"
        );
        assert_eq!(
            held_128k_at_50k,
            bank_128k.held_slots_runtime(bank_128k.slots, bank_128k.host_slots),
            "128K partial-offload speed holdings at 50K must match 128K placement bank"
        );
        assert!(held_1m_at_50k.slots < held_128k_at_50k.slots);

        // Price both at 50K comparison depth: 1M must be strictly slower than 128K.
        let costs = crate::assessment::synthetic::costs();
        let figures = crate::assessment::synthetic::streamed_figures();
        let crate::assessment::Priced::Measured(layers_1m) =
            crate::assessment::streamed_layers(bank_1m, &costs, &figures)
        else {
            panic!("synthetic figures must produce measured streamed layers");
        };
        let crate::assessment::Priced::Measured(layers_128k) =
            crate::assessment::streamed_layers(bank_128k, &costs, &figures)
        else {
            panic!("synthetic figures must produce measured streamed layers");
        };
        let priced_figures = costs.figures(&prepared.all_censuses());
        let step_pricing = Pricing {
            figures: &priced_figures,
            lookahead: lookahead(prepared.draft()),
        };
        let compute_50k = prepared
            .target_census()
            .each(|census| magnitude_cost_model::step_seconds(census, &step_pricing, 1, 50_000))
            .unwrap();
        let tps_1m = 1.0
            / layers_1m
                .step_seconds(None, figures.read, &held_1m_at_50k, 1.0, compute_50k)
                .total_seconds;
        let tps_128k = 1.0
            / layers_128k
                .step_seconds(None, figures.read, &held_128k_at_50k, 1.0, compute_50k)
                .total_seconds;
        assert!(
            tps_1m < tps_128k,
            "squeezed 1M fit ({tps_1m:.2} tok/s at {} slots) must be strictly slower than 128K ({tps_128k:.2} tok/s at {} slots)",
            bank_1m.slots,
            bank_128k.slots
        );

        // Multi-sequence checks: feasible concurrency never exceeds bank.slots,
        // and infeasible 8x 1M still propagates None without fabricating capacity.
        if let Some(seq2) = fit_1m
            .performance_held_slots_at_depth(&prepared, 50_000, 2, device.graph_cost, &topology, &status)
            .unwrap()
        {
            assert!(
                seq2.slots <= bank_1m.slots as usize,
                "multi-sequence holdings ({}) must never exceed fitted bank slots ({})",
                seq2.slots,
                bank_1m.slots
            );
        }
        assert!(
            fit_1m
                .performance_held_slots_at_depth(&prepared, 1_048_576, 8, device.graph_cost, &topology, &status)
                .unwrap()
                .is_none(),
            "infeasible 8x 1M workload must propagate None"
        );
    }

    /// Elastic banks verified to run whole-resident at short contexts
    /// (`runs_resident_at_short_context()`) report 100% GPU placement and keep
    /// depth-aware slot projection so 50K comparison speed stays consistent
    /// with their 100% GPU placement (preserving Explore speed sorting #485).
    #[test]
    fn short_context_resident_performance_held_slots_preserve_depth_projection() {
        use crate::planning::fixtures::RoutedShape;
        let (topology, status, device) = rtx3090_cuda(64 << 30);
        let shape = RoutedShape {
            layers: 32,
            experts: 64,
            selected: 8,
            hidden: 2048,
            intermediate: 1024,
        };
        let prepared = prepare_routed_moe(&device, shape, 524_288);

        let ExecutionAssessment::Fits(fit) = assess_execution_fit_at_context(
            524_288,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap()
        else {
            panic!("routed MoE fixture must fit RTX 3090 at 512K");
        };
        let bank = fit.streamed_bank().expect("512K KV forces streamed bank");
        assert!(
            fit.runs_resident_at_short_context(),
            "small MoE on 24 GiB RTX 3090 must be short_context_resident"
        );
        assert_eq!(fit.placement.host_bytes, 0);
        assert_eq!(fit.placement.disk_bytes, 0);

        let held_50k = fit
            .performance_held_slots_at_depth(&prepared, 50_000, 1, device.graph_cost, &topology, &status)
            .unwrap()
            .expect("50K depth must be feasible");
        assert!(
            held_50k.slots > bank.slots as usize,
            "short_context_resident fit must project more slots at 50K ({}) than full-context 512K ({})",
            held_50k.slots,
            bank.slots
        );
    }

    fn strix_halo_vulkan(host: u64) -> (DeviceTopology, Status, crate::platform::SelectedDevice) {
        use crate::platform::GraphPricing;
        let topology = seismic::fixtures::recorded::strix_halo_windows();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Vulkan)
            .unwrap()
            .clone();
        let status = Status {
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
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info,
            GraphPricing::Measured(seismic::GraphCost::None),
        );
        (topology, status, device)
    }

    fn deepseek_v41_sparse_indexer_definition_with_heads(
        context_limit: u64,
        heads: u64,
        width: u64,
        groups: u64,
        output_rank: u64,
    ) -> ModelDefinition {
        use crate::planning::fixtures::fixture_definition_of;
        use magnitude_family_contracts::{
            Attention, AttentionGate, AttentionSinks, Candidates, HeadNorm, HeadWeights,
            HistoryReads, HistoryRows, HistorySource, Indexer, IndexerInput, IndexerKeys,
            IndexerQuery, MediaRowAttention, Operator, OutputProjection, OutputRotary, Pool,
            PoolNorm, PooledRows, ProjectedRows, QueryKeys, QueryProjection, RmsNorm, Rotary,
            RotaryLayout, RotaryPair, RotaryPairing, RotaryPlacement, RowProducer, RowRounding,
            Selection, SublayerIndex, TokenDomain, ValueNorm, ValueSource, WeightDescriptor,
        };
        const HIDDEN: u64 = 512;
        const QUERY_RANK: u64 = 512;
        const WINDOW: u64 = 1024;
        const INDEX_HEADS: u64 = 32;
        const INDEX_WIDTH: u64 = 128;
        const INDEX_TOP: u64 = 512;
        let rotary_pairs: usize = (width / 8).min(64) as usize;

        let mut definition = fixture_definition_of(HIDDEN);
        definition.decoder.context_limit = context_limit;
        let w = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
        let rms = |name: &str, size: u64| RmsNorm {
            weight: w(name, &[size]),
            epsilon: 1e-6,
        };
        let rows = heads * width;
        let columns = rows / groups;
        let ranks = groups * output_rank;
        let rotary = Rotary::Table {
            pairs: (0..rotary_pairs)
                .map(|i| RotaryPair {
                    frequency: 1.0 / (10_000.0_f64).powf(i as f64 / rotary_pairs as f64),
                    amplitude: 1.0,
                })
                .collect(),
            layout: RotaryLayout {
                pairs: RotaryPairing::Adjacent,
                placement: RotaryPlacement::Trailing,
            },
            divisors: None,
            output: OutputRotary::Inverse,
        };
        let compressed = HistorySource {
            rows: HistoryRows::Own(RowProducer::Pooled(PooledRows {
                rate: 1,
                projection: w("blk.0.attn_compressor_kv.weight", &[width, HIDDEN]),
                pool: Pool::Identity,
                norm: PoolNorm::Pooled(rms("blk.0.attn_compressor_norm.weight", width)),
                rounding: RowRounding::None,
            })),
            reads: HistoryReads::Selected(Selection::Own(Box::new(Indexer {
                heads: INDEX_HEADS,
                width: INDEX_WIDTH,
                query: IndexerQuery {
                    input: IndexerInput::QueryRank,
                    pre_norm: None,
                    projection: w("blk.0.indexer.attn_q_b.weight", &[INDEX_HEADS * INDEX_WIDTH, QUERY_RANK]),
                    norm: HeadNorm::None,
                    rounding: RowRounding::None,
                },
                keys: IndexerKeys::Latent {
                    projection: w("blk.0.indexer.attn_k.weight", &[INDEX_WIDTH, width]),
                    norm: rms("blk.0.indexer.k_norm.weight", INDEX_WIDTH),
                    rounding: RowRounding::None,
                },
                head_weights: HeadWeights::Projected(w("blk.0.indexer.proj.weight", &[INDEX_HEADS, HIDDEN])),
                scale: ((INDEX_WIDTH * INDEX_HEADS) as f64).powf(-0.5),
                top: INDEX_TOP,
                candidates: Candidates::Produce {
                    blocks: 2048,
                    block_units: 8,
                },
            }))),
        };
        let attention = Attention {
            heads,
            kv_heads: 1,
            width,
            query: QueryProjection::LowRank {
                down: w("blk.0.attn_q_a.weight", &[QUERY_RANK, HIDDEN]),
                norm: rms("blk.0.attn_q_a_norm.weight", QUERY_RANK),
                up: w("blk.0.attn_q_b.weight", &[rows, QUERY_RANK]),
            },
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![
                HistorySource::visible(HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                    key: w("blk.0.attn_kv.weight", &[width, HIDDEN]),
                    value: ValueSource::StoredKey,
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::Rms(rms("blk.0.attn_kv_a_norm.weight", width)),
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Window { tokens: WINDOW },
                    rounding: RowRounding::None,
                }))),
                compressed,
            ],
            rotary: rotary.clone(),
            relative_bias: None,
            log_scale: None,
            scale: (width as f64).powf(-0.5),
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::Static(w("blk.0.attn_sinks.weight", &[heads])),
            output: OutputProjection::GroupedLowRank {
                groups,
                rank: output_rank,
                a: w("blk.0.attn_output_a.weight", &[ranks, columns]),
                b: w("blk.0.attn_output_b.weight", &[HIDDEN, ranks]),
            },
        };
        // Block 1 restricts to Block 0's candidate pool (exercising BOTH
        // `Candidates::Produce` with `candidate_blocks`/`candidate_rows` AND
        // `Candidates::Restrict`, matching real DeepSeek-V4.1-Flash).
        let source = SublayerIndex { block: 0, sublayer: 0 };
        let restricted = Attention {
            heads,
            kv_heads: 1,
            width,
            query: QueryProjection::LowRank {
                down: w("blk.1.attn_q_a.weight", &[QUERY_RANK, HIDDEN]),
                norm: rms("blk.1.attn_q_a_norm.weight", QUERY_RANK),
                up: w("blk.1.attn_q_b.weight", &[rows, QUERY_RANK]),
            },
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![
                HistorySource::visible(HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                    key: w("blk.1.attn_kv.weight", &[width, HIDDEN]),
                    value: ValueSource::StoredKey,
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::Rms(rms("blk.1.attn_kv_a_norm.weight", width)),
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Window { tokens: WINDOW },
                    rounding: RowRounding::None,
                }))),
                HistorySource {
                    rows: HistoryRows::Shared { source, part: 1 },
                    reads: HistoryReads::Selected(Selection::Own(Box::new(Indexer {
                        heads: INDEX_HEADS,
                        width: INDEX_WIDTH,
                        query: IndexerQuery {
                            input: IndexerInput::QueryRank,
                            pre_norm: None,
                            projection: w("blk.1.indexer.attn_q_b.weight", &[INDEX_HEADS * INDEX_WIDTH, QUERY_RANK]),
                            norm: HeadNorm::None,
                            rounding: RowRounding::None,
                        },
                        keys: IndexerKeys::Shared { source, part: 1 },
                        head_weights: HeadWeights::Projected(w("blk.1.indexer.proj.weight", &[INDEX_HEADS, HIDDEN])),
                        scale: ((INDEX_WIDTH * INDEX_HEADS) as f64).powf(-0.5),
                        top: INDEX_TOP,
                        candidates: Candidates::Restrict { source, part: 1 },
                    }))),
                },
            ],
            rotary,
            relative_bias: None,
            log_scale: None,
            scale: (width as f64).powf(-0.5),
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::Static(w("blk.1.attn_sinks.weight", &[heads])),
            output: OutputProjection::GroupedLowRank {
                groups,
                rank: output_rank,
                a: w("blk.1.attn_output_a.weight", &[ranks, columns]),
                b: w("blk.1.attn_output_b.weight", &[HIDDEN, ranks]),
            },
        };
        let mut block1 = definition.decoder.blocks[0].clone();
        // Give block 1 unique weight names for its norms/FFN.
        for sublayer in &mut block1.sublayers {
            if let magnitude_family_contracts::InputNorm::Rms(ref mut norm) = sublayer.input {
                norm.weight.name = format!("blk1.{}", norm.weight.name);
            }
            if let Operator::DenseFfn(ref mut ffn) = sublayer.op {
                match &mut ffn.up {
                    magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } => {
                        gate.name = format!("blk1.{}", gate.name);
                        up.name = format!("blk1.{}", up.name);
                    }
                    magnitude_family_contracts::FeedForwardUp::Plain { up, .. } => {
                        up.name = format!("blk1.{}", up.name);
                    }
                }
                ffn.down.name = format!("blk1.{}", ffn.down.name);
            }
        }
        definition.decoder.blocks[0].sublayers[0].op = Operator::Attention(Box::new(attention));
        block1.sublayers[0].op = Operator::Attention(Box::new(restricted));
        definition.decoder.blocks.push(block1);
        definition.validate().unwrap();
        definition
    }

    fn deepseek_v41_sparse_indexer_definition(context_limit: u64) -> ModelDefinition {
        deepseek_v41_sparse_indexer_definition_with_heads(context_limit, 64, 512, 4, 256)
    }

    /// Issue #568 regression test: DeepSeek-V4.1-Flash sparse indexer (both
    /// `Candidates::Produce` and `Candidates::Restrict`) at 1M context on
    /// Windows Strix Halo (`max_allocation_bytes = 2 GiB`).
    /// Before the fix, `prefill_arena_1m` exceeded 2 GiB (~2.19-2.45 GB) and
    /// falsely stamped that single-allocation shortfall onto every context
    /// rung including 32K and 24K. After Pillar 1 (`store_slice` row-tiling)
    /// + Pillar 2 (`ContextBounds`), the tiled 1M prefill workspace (~146 MiB)
    /// fits completely inside the startup decode workspace (`prefill_arena_1m == 0`)
    /// and every context rung (1M, 512K, 32K, 24K) fits cleanly at full M = 512.
    #[test]
    fn issue_568_deepseek_v41_sparse_indexer_fits_strix_halo_2gib_at_all_context_rungs() {
        use crate::planning::fixtures::{fixture_manifest, LIMITS};
        const TWO_GIB: u64 = 2 * (1 << 30);
        let (topology, status, device) = strix_halo_vulkan(120 << 30);
        assert_eq!(device.info.limits().max_allocation.bytes(), TWO_GIB);

        let definition = deepseek_v41_sparse_indexer_definition(1_048_576);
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
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |draft| {
                StructuralCharge::of(&definition, draft).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();
        let target_workspace_1m = prepared
            .primary()
            .structure
            .graph()
            .target
            .charge
            .workspace_bytes;
        let prefill_arena_1m = *prepared
            .primary()
            .structure
            .graph()
            .target
            .prefill_arena
            .at(crate::planning::PassLaunches::FLOOR);
        let peak_workspace_1m = target_workspace_1m.max(prefill_arena_1m);
        eprintln!(
            "ISSUE_568_FIXED: target_workspace_1m = {} B ({:.2} MiB), prefill_arena_1m = {} B ({:.2} MiB), peak_workspace_1m = {} B ({:.2} MiB)",
            target_workspace_1m,
            target_workspace_1m as f64 / (1024.0 * 1024.0),
            prefill_arena_1m,
            prefill_arena_1m as f64 / (1024.0 * 1024.0),
            peak_workspace_1m,
            peak_workspace_1m as f64 / (1024.0 * 1024.0),
        );
        assert_eq!(
            prefill_arena_1m, 0,
            "row-tiled 1M sparse-indexer prefill workspace (~146 MiB) must fit inside decode floor workspace (prefill_arena_1m == 0), got {prefill_arena_1m} B"
        );
        assert!(
            peak_workspace_1m < TWO_GIB,
            "1M peak workspace ({peak_workspace_1m} B) must fit well below Strix Halo 2 GiB limit"
        );
        for ctx in [1_048_576u64, 524_288, 32_768, 24_576] {
            let verdict = assess_execution_fit_at_context(
                ctx,
                &prepared,
                device.graph_cost,
                &topology,
                &status,
                None,
            )
            .unwrap();
            eprintln!("ISSUE_568_FIXED: ctx={ctx} -> {verdict:?}");
            let ExecutionAssessment::Fits(fit) = verdict else {
                panic!("DeepSeek-V4.1-Flash must fit Strix Halo 2 GiB at ctx={ctx}, got {verdict:?}");
            };
            assert_eq!(u64::from(fit.fit_context_tokens), ctx);
        }
    }

    /// Issue #568 Pillar 2 (`ContextBounds` single owner): when a
    /// context-scaling model's `prepared_context` `prefill_arena` exceeds a
    /// device's `max_allocation_bytes`, `assess_execution_fit_at_context` at
    /// shorter context rungs (`32K`, `24K`) must evaluate context-resolved
    /// `ContextBounds` instead of stamping `prepared_context`'s
    /// `largest_single_allocation` onto every rung.
    #[test]
    fn context_bounds_never_stamps_prepared_context_single_allocation_onto_shorter_rungs() {
        use crate::planning::fixtures::{fixture_manifest, LIMITS};
        use crate::platform::GraphPricing;

        const TIGHT_ALLOC: u64 = 100 * (1 << 20); // 100 MiB: below 1M tiled (~150+ MiB), above 32K (~70 MiB) & 24K (~55 MiB)
        let mut reports = seismic::fixtures::strix_halo_windows();
        reports.vulkan[0].max_allocation = TIGHT_ALLOC;
        let topology = seismic::fixtures::topology(&reports);
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Vulkan)
            .unwrap()
            .clone();
        assert_eq!(info.limits().max_allocation.bytes(), TIGHT_ALLOC);
        let status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 120 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info,
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        // Use narrow attention heads (8 x 128 -> ~32 MiB decode floor) and
        // `max_prefill_rows = VERIFY_ROWS (16)` (no further prefill step-down)
        // with `TIGHT_ALLOC` sized between 32K and 1M sparse-indexer workspace
        // so 1M genuinely exceeds `max_allocation` even at minimum prefill
        // rows while 32K & 24K fit via `ContextBounds`.
        let definition =
            deepseek_v41_sparse_indexer_definition_with_heads(1_048_576, 8, 128, 1, 128);
        let manifest = fixture_manifest(&definition);
        let mut limits = LIMITS;
        let verify_rows = magnitude_kernels::constants::VERIFY_ROWS as usize;
        limits.max_prefill_rows = verify_rows;
        limits.max_launch_rows = verify_rows;
        limits.max_launch_slots = limits.max_launch_slots.min(verify_rows);
        limits.max_selected_rows = limits.max_selected_rows.min(verify_rows);
        limits.max_drafting_slots = limits.max_drafting_slots.min(verify_rows);
        let draft_probe = ExecutionPlanner::prepare(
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
        let probe_structure = StructuralCharge::of(&definition, &draft_probe).unwrap();
        let ws_at = |ctx: u64| {
            let b = probe_structure.context_bounds(&definition, &draft_probe, ctx).unwrap();
            b.graph().target.charge.workspace_bytes.max(
                *b.graph().target.prefill_arena.at(crate::planning::PassLaunches::FLOOR),
            )
        };
        let ws_1m = ws_at(1_048_576);
        let ws_32k = ws_at(32_768);
        assert!(ws_1m > ws_32k, "1M workspace ({ws_1m}) must exceed 32K workspace ({ws_32k})");
        let tight_alloc = ws_32k + (ws_1m - ws_32k) / 2;
        reports.vulkan[0].max_allocation = tight_alloc;
        let topology = seismic::fixtures::topology(&reports);
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Vulkan)
            .unwrap()
            .clone();
        assert_eq!(info.limits().max_allocation.bytes(), tight_alloc);
        let status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 120 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info,
            GraphPricing::Measured(seismic::GraphCost::None),
        );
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
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |draft| {
                StructuralCharge::of(&definition, draft).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();

        let workspace_1m = prepared
            .primary()
            .structure
            .graph()
            .target
            .charge
            .workspace_bytes
            .max(
                *prepared
                    .primary()
                    .structure
                    .graph()
                    .target
                    .prefill_arena
                    .at(crate::planning::PassLaunches::FLOOR),
            );
        assert!(
            workspace_1m > tight_alloc,
            "fixture must exceed {tight_alloc} at 1M context (got {workspace_1m})"
        );

        let verdict_1m = assess_execution_fit_at_context(
            1_048_576,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap();
        assert!(
            matches!(verdict_1m, ExecutionAssessment::DoesNotFit(_)),
            "1M context exceeding {tight_alloc} single-allocation limit must report DoesNotFit, got {verdict_1m:?}"
        );

        for short_ctx in [32_768u64, 24_576] {
            let verdict = assess_execution_fit_at_context(
                short_ctx,
                &prepared,
                device.graph_cost,
                &topology,
                &status,
                None,
            )
            .unwrap();
            assert!(
                matches!(verdict, ExecutionAssessment::Fits(_)),
                "ContextBounds must resolve ctx={short_ctx} cleanly instead of stamping 1M single-allocation bound, got {verdict:?}"
            );
        }
    }

    /// Issue #658 regression test: on a Linux CUDA discrete GPU (RTX 3060 12 GB
    /// class with 64 GB host RAM and `GraphCost::Pooled`) running a wide-expert
    /// 40-layer DeepSeek-V4.1-Flash-shaped streamed MoE (`experts = 384`,
    /// `selected = 6`, `window_ladder = [384, 192, 96, 48, 24, 12, 6, 3]`),
    /// floor VRAM is U-shaped (non-monotonic) across `window_slots`:
    /// - The widest window (`W = 384`, `windows = 1`) overflows VRAM due to
    ///   `lent_records` (`O(W)`).
    /// - The narrowest window (`W = 3`, `windows = 128`) ALSO overflows VRAM
    ///   due to per-window recorded fill/pass CUDA graphs (`O(E / W)`).
    /// - Intermediate windows (`W = 96 / 48 / 24`) fit with multi-GiB headroom.
    ///
    /// Before the fix, `assess_execution_fit_with_priced_bank` probed only the
    /// narrowest window first and aborted on its shortfall, falsely refusing
    /// the model with a context-invariant VRAM deficit at 32K / 24K / 8K even
    /// though 64 GB host RAM and intermediate VRAM windows fit cleanly.
    #[test]
    fn issue_658_windowed_bank_u_curve_fits_intermediate_window_when_endpoints_short() {
        use crate::planning::fixtures::RoutedShape;
        use crate::platform::GraphPricing;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        const GRAPHS: seismic::GraphCost = seismic::GraphCost::Pooled {
            graph: 92_663,
            launch: 8_102,
            granule: 2 << 20,
        };
        let make_cuda = |vram_bytes: u64| {
            let topology = seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(
                seismic::BackendName::Cuda,
                vram_bytes,
            ));
            let info = topology
                .executors()
                .iter()
                .find(|executor| executor.backend() == seismic::BackendName::Cuda)
                .unwrap()
                .clone();
            let status = Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::now(),
                    host: crate::memory::ledger::tests::host_sample(u64::MAX, 64 * GIB),
                    volumes: Vec::new(),
                    executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                    grants: Vec::new(),
                    memory_limits: seismic::MemoryLimits::default(),
                },
                runtime: Default::default(),
            };
            let release = ReleaseRate::of_machine(None);
            let device = crate::platform::selected(
                &topology,
                &status,
                &release,
                info,
                GraphPricing::Measured(GRAPHS),
            );
            (topology, status, device)
        };

        // DeepSeek-V4.1-Flash-shaped streamed MoE: 40 routed layers, 384
        // experts, top-6 routing (`round_records = 3`, `windows = 128` at
        // `W = 3`), producing a pronounced U-curve between `W = 384` (lent
        // scratch) and `W = 3` (per-window recorded CUDA graphs).
        let shape = RoutedShape {
            layers: 40,
            experts: 384,
            selected: 6,
            hidden: 4096,
            intermediate: 1536,
        };
        // First prepare on a generous 24 GiB grant to measure the exact floor
        // device demand at every rung of the `window_ladder`.
        let (probe_topo, probe_status, probe_device) = make_cuda(22 * GIB);
        let probe_prepared = prepare_routed_moe(&probe_device, shape, 32_768);
        let bank_form = probe_prepared
            .forms
            .bank()
            .expect("wide routed MoE must have a banked form");
        assert!(
            bank_form.windowed.len() >= 4,
            "expected multi-rung window ladder, got {} rungs",
            bank_form.windowed.len()
        );
        let probe_executor = probe_topo
            .resolve(bank_form.form.draft.device().selector())
            .unwrap();
        let probe_budget =
            crate::planning::MemoryBudget::stable(&probe_topo, probe_executor, &probe_status)
                .unwrap();
        let state_32k = bank_form.form.structure.state_bytes_at_context(32_768).unwrap();
        let places_32k =
            crate::planning::prompt_places_at(bank_form.form.draft.policy().limits(), 32_768)
                .max(1);
        let floor_dev = |draft: &ExecutionPlanDraft, structure: &StructuralCharge| -> (u64, u64) {
            let bp = draft.load().expert_bank().unwrap();
            let bounds = structure
                .context_bounds(probe_prepared.definition(), draft, 32_768)
                .unwrap();
            let charge = structure
                .charge_at_slots_places_and_paths(
                    &bounds,
                    state_32k,
                    bp,
                    bp.floor(),
                    places_32k,
                    bp.paths,
                    probe_device.graph_cost,
                    &probe_budget,
                )
                .unwrap();
            let dev = charge
                .store_demands(&probe_topo, probe_executor)
                .unwrap()
                .allocation_bytes();
            (bp.window_slots(), dev)
        };
        let (w_widest, widest_floor) = floor_dev(&bank_form.form.draft, &bank_form.form.structure);
        let mut rung_floors = vec![(w_widest, widest_floor)];
        for win in &bank_form.windowed {
            let (rung, structure) = win
                .structure(
                    &bank_form.form.draft,
                    bank_form.experts,
                    probe_prepared.definition(),
                    &bank_form.form.structure,
                )
                .unwrap()
                .expect("windowed rung materializes");
            rung_floors.push(floor_dev(&rung.draft, structure));
        }
        let (w_smallest, smallest_floor) = *rung_floors.last().unwrap();
        let (w_min, min_floor) = *rung_floors.iter().min_by_key(|&&(_, dev)| dev).unwrap();
        let endpoints_min = widest_floor.min(smallest_floor);
        assert!(
            w_min < w_widest && w_min > w_smallest,
            "U-curve minimum must lie strictly between endpoints W={w_widest} and W={w_smallest}, got floors={rung_floors:?}"
        );
        assert!(
            min_floor + 512 * MIB < endpoints_min,
            "intermediate window W={w_min} ({min_floor} B) must beat both endpoints W={w_widest} ({widest_floor} B) and W={w_smallest} ({smallest_floor} B) by >512 MiB; floors={rung_floors:?}"
        );

        // 1. Place VRAM budget strictly between the U-curve minimum and BOTH
        //    endpoints (`min_floor < vram_fit < min(widest_floor, smallest_floor)`).
        //    Every context rung (32K, 24K, 8K) must fit at the LARGEST fitting
        //    intermediate `window_slots` (never falsely refusing on `W = 3`).
        let vram_fit = min_floor + (endpoints_min - min_floor) / 2;
        let expected_largest_w = rung_floors
            .iter()
            .find_map(|&(w, dev)| (dev <= vram_fit).then_some(w))
            .expect("at least one intermediate window fits vram_fit");
        assert!(expected_largest_w < w_widest && expected_largest_w > w_smallest);
        let (fit_topo, fit_status, fit_device) = make_cuda(vram_fit);
        let fit_prepared = prepare_routed_moe(&fit_device, shape, 32_768);
        for ctx in [32_768u64, 24_576, 8_192] {
            let verdict = assess_execution_fit_at_context(
                ctx,
                &fit_prepared,
                fit_device.graph_cost,
                &fit_topo,
                &fit_status,
                None,
            )
            .unwrap();
            let ExecutionAssessment::Fits(fit) = verdict else {
                panic!(
                    "U-curve intermediate window W={expected_largest_w} must fit vram={vram_fit} at ctx={ctx}, got {verdict:?}"
                );
            };
            let fitted_w = fit.bank.as_ref().expect("streamed bank").window_slots();
            assert_eq!(
                fitted_w, expected_largest_w,
                "ctx={ctx}: assessment must pick the largest fitting window_slots (matching settle_with_ladder)"
            );
        }

        // 2. When VRAM sits strictly below the U-curve minimum so NO window
        //    fits, assessment must report the true minimum deficit across the
        //    ladder (strictly smaller than both W=384 and W=3 shortfalls).
        let vram_short = min_floor.saturating_sub(256 * MIB);
        let (short_topo, short_status, short_device) = make_cuda(vram_short);
        let short_prepared = prepare_routed_moe(&short_device, shape, 32_768);
        let verdict_short = assess_execution_fit_at_context(
            32_768,
            &short_prepared,
            short_device.graph_cost,
            &short_topo,
            &short_status,
            None,
        )
        .unwrap();
        let ExecutionAssessment::DoesNotFit(shortfall) = verdict_short else {
            panic!("vram={vram_short} below min_floor={min_floor} must report DoesNotFit");
        };
        let worst_endpoint_deficit = endpoints_min.saturating_sub(vram_short);
        assert!(
            shortfall.deficit_bytes.get() < worst_endpoint_deficit,
            "DoesNotFit deficit ({}) must reflect U-curve minimum (~{}), strictly below both endpoint deficits (>= {worst_endpoint_deficit})",
            shortfall.deficit_bytes.get(),
            min_floor.saturating_sub(vram_short),
        );
    }

    #[test]
    fn context_bounds_cache_scope_clears_transient_cache_on_drop() {
        {
            let _outer = ContextBoundsCacheScope::enter();
            {
                let _inner = ContextBoundsCacheScope::enter();
                CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
                    let mut state = cell.borrow_mut();
                    assert_eq!(state.depth, 2);
                    state.caches.insert(1, std::sync::Arc::new(42usize));
                    state.caches.insert(2, std::sync::Arc::new(99usize));
                });
            }
            // Inner drop keeps per-charge caches isolated and alive while outer scope is active.
            CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
                let state = cell.borrow();
                assert_eq!(state.depth, 1);
                assert_eq!(state.caches.len(), 2);
                assert!(state.caches.contains_key(&1));
                assert!(state.caches.contains_key(&2));
            });
        }
        // Outermost drop releases all transient caches immediately.
        CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
            let state = cell.borrow();
            assert_eq!(state.depth, 0);
            assert!(state.caches.is_empty());
        });
    }

    /// Issue #808 regression test: `ContextBoundsCacheScope` reuses
    /// `FamilyLayouts` across `context_limit` probes during `served_tier`
    /// bisection. On windowed + pooled-indexer models (DeepSeek-V4.1-Flash),
    /// probing `32K` (`tile_tag = 0`) and then `262K` (`tile_tag >= 2`) inside
    /// one `ContextBoundsCacheScope` must not hit stale `32K` layouts or fail
    /// with `has no certified layout`.
    #[test]
    fn issue_808_context_bounds_cache_scope_windowed_pooled_indexer_across_tile_boundary() {
        use crate::operators::attention::tests::selected::{CompressedForm, compressed};
        use crate::platform::GraphPricing;
        use crate::ResourceLimits;

        let reports = seismic::fixtures::strix_halo_windows();
        let topology = seismic::fixtures::topology(&reports);
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Vulkan)
            .unwrap()
            .clone();
        let status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 120 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info,
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        let (mut definition, manifest) = compressed(CompressedForm::FullAndReuse);
        definition.decoder.context_limit = 524_288;
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            ..LIMITS
        };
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
        let structure = StructuralCharge::of(&definition, &draft).unwrap();
        assert!(
            structure.context_sensitive_graphs,
            "windowed + pooled-indexer model must be context-sensitive"
        );

        let cold_262k = {
            let cold_structure = StructuralCharge::of(&definition, &draft).unwrap();
            let bounds = cold_structure
                .context_bounds(&definition, &draft, 262_144)
                .unwrap();
            (
                bounds.graph().target.charge.workspace_bytes,
                bounds.graph().target.prefill_arena.clone(),
            )
        };

        let _scope = ContextBoundsCacheScope::enter();
        // First probe 32K (tile_tag = 0), populating the transient cache scope.
        let bounds_32k = structure
            .context_bounds(&definition, &draft, 32_768)
            .expect("32K probe must succeed");
        // Next probe 262K (tile_tag = 2), reusing the 32K transient cache.
        let bounds_262k = structure
            .context_bounds(&definition, &draft, 262_144)
            .expect("262K probe reusing 32K ContextBoundsCacheScope must not fail with missing layout");

        assert_eq!(bounds_262k.graph().target.charge.workspace_bytes, cold_262k.0);
        assert_eq!(bounds_262k.graph().target.prefill_arena, cold_262k.1);
        assert!(
            *bounds_262k
                .graph()
                .target
                .prefill_arena
                .at(crate::planning::PassLaunches::FLOOR)
                > *bounds_32k
                    .graph()
                    .target
                    .prefill_arena
                    .at(crate::planning::PassLaunches::FLOOR),
            "262K prefill arena must reflect larger pooled-indexer workspace than 32K"
        );
    }

    /// O8-B1a regression test: `assess_execution_fit_at_context` must apply the
    /// same planner relaxation ladder (`with_decode_rows_cap(8)`,
    /// `drafting_slots_ladder`, `prefill_rows_ladder`) that `ExecutionPlanDraft::placed`
    /// runs, instead of returning a false `DoesNotFit`.
    #[test]
    fn b1_assess_rescues_dense_model_via_decode_rows_cap_matching_placed() {
        use crate::planning::fixtures::{fixture_definition, fixture_manifest};
        use crate::platform::GraphPricing;
        use std::num::NonZeroUsize;

        let make_metal = |ram_bytes: u64| {
            let topology = seismic::fixtures::recorded::m4_pro();
            let info = topology
                .executors()
                .iter()
                .find(|executor| executor.backend() == seismic::BackendName::Metal)
                .unwrap()
                .clone();
            let status = Status {
                sample: seismic::Sample {
                    taken: std::time::SystemTime::now(),
                    host: crate::memory::ledger::tests::host_sample(u64::MAX, ram_bytes),
                    volumes: Vec::new(),
                    executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                    grants: Vec::new(),
                    memory_limits: seismic::MemoryLimits::default(),
                },
                runtime: Default::default(),
            };
            let release = ReleaseRate::of_machine(None);
            let device = crate::platform::selected(
                &topology,
                &status,
                &release,
                info,
                GraphPricing::Measured(seismic::GraphCost::None),
            );
            (topology, status, device)
        };

        let mut definition = fixture_definition();
        definition.decoder.context_limit = 512;
        let manifest = fixture_manifest(&definition);
        let mut limits = LIMITS;
        limits.conversations = NonZeroUsize::new(16).unwrap();

        let (probe_topo, _probe_status, probe_device) = make_metal(48u64 << 30);
        let draft = ExecutionPlanner::prepare(
            &probe_device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();

        let bytes_16 = StructuralCharge::of(&definition, &draft)
            .unwrap()
            .charge_at_context_with_pricing(&definition, 512, &draft, probe_device.graph_cost)
            .unwrap()
            .resident_store_demands(&probe_topo, &probe_device.info, true)
            .unwrap()
            .allocation_bytes();

        let mut limits_8 = limits;
        limits_8.max_launch_slots = limits_8.max_launch_slots.min(8);
        limits_8.max_selected_rows = limits_8.max_selected_rows.min(8);
        limits_8.max_drafting_slots = limits_8.max_drafting_slots.min(8);
        let draft_8 = ExecutionPlanner::prepare(
            &probe_device,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits_8,
        )
        .unwrap();
        let bytes_8 = StructuralCharge::of(&definition, &draft_8)
            .unwrap()
            .charge_at_context_with_pricing(&definition, 512, &draft_8, probe_device.graph_cost)
            .unwrap()
            .resident_store_demands(&probe_topo, &probe_device.info, true)
            .unwrap()
            .allocation_bytes();
        assert!(
            bytes_16 > bytes_8,
            "16-row dense charge ({bytes_16}) must exceed 8-row charge ({bytes_8})"
        );

        let tight_ram = bytes_8 + (bytes_16 - bytes_8) / 2;
        // Size the Metal stable budget so `stable_available` lands strictly
        // between `bytes_8` and `bytes_16`.
        let (tight_topo, mut tight_status, tight_device) = make_metal(48u64 << 30);
        tight_status.sample.host.user_cap = Some(tight_ram);
        let tight_budget =
            crate::planning::MemoryBudget::stable(&tight_topo, &tight_device.info, &tight_status)
                .unwrap();
        assert!(
            tight_budget.device.available >= bytes_8 && tight_budget.device.available < bytes_16,
            "tight budget ({}) must sit in [{bytes_8}, {bytes_16})",
            tight_budget.device.available
        );

        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |d| {
                StructuralCharge::of(&definition, d).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();
        let verdict = assess_execution_fit_at_context(
            512,
            &prepared,
            tight_device.graph_cost,
            &tight_topo,
            &tight_status,
            None,
        )
        .unwrap();
        assert!(
            matches!(verdict, ExecutionAssessment::Fits(_)),
            "O8-B1: assess must rescue tight dense model via with_decode_rows_cap(8), got {verdict:?}"
        );
    }

    /// O8-B1a regression test: on Metal unified memory with a large untied
    /// vocabulary (`151_936`), `with_streamed_embedding` reclaims hundreds of
    /// MiB. `assess_execution_fit_at_context` must run the same streamed-embedding
    /// rescue as `ExecutionPlanDraft::placed` instead of returning `DoesNotFit`.
    #[test]
    fn b1_assess_rescues_large_vocab_metal_model_via_streamed_embedding() {
        use crate::planning::fixtures::{fixture_definition, fixture_manifest};
        use crate::platform::GraphPricing;

        let topology = seismic::fixtures::recorded::m4_pro();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Metal)
            .unwrap()
            .clone();
        let mut status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 48u64 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info.clone(),
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        let mut definition = fixture_definition();
        definition.decoder.vocabulary = 151_936;
        definition.decoder.entry.embedding.shape[0] = 151_936;
        definition.decoder.exit.output.shape[0] = 151_936;
        // Untie output from embedding so Metal opportunistically holds the
        // untied embedding whole with a streamed fallback.
        definition.decoder.exit.output.name = "output.weight".into();
        definition.decoder.context_limit = 512;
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
        let streamed_load = draft
            .load()
            .clone()
            .with_streamed_embedding()
            .expect("Metal large untied vocab fixture must carry a streamed-embedding fallback");

        let whole_bytes = StructuralCharge::of(&definition, &draft)
            .unwrap()
            .charge_at_context_with_pricing(&definition, 512, &draft, device.graph_cost)
            .unwrap()
            .resident_store_demands(&topology, &info, true)
            .unwrap()
            .allocation_bytes();
        let streamed_draft = draft.clone().with_load_for_test(streamed_load);
        let streamed_bytes = StructuralCharge::of(&definition, &streamed_draft)
            .unwrap()
            .charge_at_context_with_pricing(&definition, 512, &streamed_draft, device.graph_cost)
            .unwrap()
            .resident_store_demands(&topology, &info, true)
            .unwrap()
            .allocation_bytes();
        assert!(
            whole_bytes > streamed_bytes + (10 << 20),
            "streamed embedding ({streamed_bytes}) must save >10 MiB vs whole ({whole_bytes})"
        );

        let tight_cap = streamed_bytes + (whole_bytes - streamed_bytes) / 2;
        status.sample.host.user_cap = Some(tight_cap);
        let tight_budget =
            crate::planning::MemoryBudget::stable(&topology, &info, &status).unwrap();
        assert!(
            tight_budget.device.available >= streamed_bytes
                && tight_budget.device.available < whole_bytes,
            "tight budget ({}) must sit in [{streamed_bytes}, {whole_bytes})",
            tight_budget.device.available
        );

        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |d| {
                StructuralCharge::of(&definition, d).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();
        let verdict = assess_execution_fit_at_context(
            512,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap();
        assert!(
            matches!(verdict, ExecutionAssessment::Fits(_)),
            "O8-B1: assess must rescue large-vocab Metal model via with_streamed_embedding, got {verdict:?}"
        );
    }

    /// O8-B1b regression test: when priced path records (`ahead + reserve`)
    /// push `bank_plan.floor_with_paths(paths)` above `ceiling_slots`,
    /// `fit_bank_slots_at_paths` must return `Ok(Err(DoesNotFit))` cleanly
    /// instead of aborting assessment with `Err(AssessmentError::Plan)`.
    #[test]
    fn b1_fit_bank_slots_at_paths_returns_does_not_fit_when_priced_floor_exceeds_ceiling() {
        use crate::planning::fixtures::RoutedShape;
        use crate::platform::GraphPricing;
        const GIB: u64 = 1 << 30;

        let topology = seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(
            seismic::BackendName::Cuda,
            12 * GIB,
        ));
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cuda)
            .unwrap()
            .clone();
        let status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 64 * GIB),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info.clone(),
            GraphPricing::Measured(seismic::GraphCost::None),
        );
        let shape = RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        };
        let prepared = prepare_routed_moe(&device, shape, 4096);
        let bank_form = prepared.forms.bank().expect("banked MoE fixture");
        let bank_plan = bank_form.form.draft.load().expert_bank().unwrap();
        let budget = crate::planning::MemoryBudget::stable(&topology, &info, &status).unwrap();
        let state_bytes = bank_form.form.structure.state_bytes_at_context(4096).unwrap();
        let bounds = bank_form
            .form
            .structure
            .context_bounds(prepared.definition(), &bank_form.form.draft, 4096)
            .unwrap();
        let priced_paths = crate::planning::BankPaths::Priced {
            line: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 5.0e9).unwrap(),
            records: magnitude_cost_model::PathRecords {
                ahead: 4,
                reserve: 4,
            },
        };
        let priced_floor = bank_plan.floor_with_paths(priced_paths);
        assert!(priced_floor > 1, "priced floor must exceed 1");
        let tight_ceiling = priced_floor - 1;

        let res = fit_bank_slots_at_paths(
            bank_plan,
            &bank_form.form.structure,
            &bounds,
            tight_ceiling,
            state_bytes,
            1,
            priced_paths,
            device.graph_cost,
            &topology,
            &info,
            &budget,
        )
        .expect("priced floor exceeding ceiling must return Ok(Err(DoesNotFit)), not Err(AssessmentError::Plan)");
        let Err(shortfall) = res else {
            panic!("ceiling below priced floor must not return Ok(Ok(_))");
        };
        assert!(
            matches!(shortfall.verdict, AssessmentFitVerdict::DoesNotFit { .. }),
            "expected DoesNotFit shortfall, got {shortfall:?}"
        );
    }

    /// O8-B1a regression test: when a model's `prefill_arena` at `max_prefill_rows = 512`
    /// exceeds the device's `max_allocation_bytes` single-allocation ceiling
    /// while stepping down `max_prefill_rows` via `prefill_rows_ladder` brings
    /// the single allocation below `max_allocation_bytes`, `assess_execution_fit_at_context`
    /// must rescue via the shared `prefill_rows_ladder` (matching `place()`)
    /// instead of returning a false `DoesNotFit`.
    #[test]
    fn b1_assess_rescues_via_prefill_rows_ladder() {
        use crate::planning::fixtures::{fixture_manifest, LIMITS};
        use crate::platform::GraphPricing;

        const TIGHT_ALLOC: u64 = 100 * (1 << 20);
        let mut reports = seismic::fixtures::strix_halo_windows();
        reports.vulkan[0].max_allocation = TIGHT_ALLOC;
        let topology = seismic::fixtures::topology(&reports);
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Vulkan)
            .unwrap()
            .clone();
        let status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 120 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info,
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        let definition =
            deepseek_v41_sparse_indexer_definition_with_heads(1_048_576, 8, 128, 1, 128);
        let manifest = fixture_manifest(&definition);
        let draft_512 = ExecutionPlanner::prepare(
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
        let forms = draft_512
            .floor_forms::<(), AssessmentError>(&definition, None, |d| {
                StructuralCharge::of(&definition, d).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();
        let unrelaxed_prefill = *prepared
            .primary()
            .structure
            .graph()
            .target
            .prefill_arena
            .at(crate::planning::PassLaunches::FLOOR);
        assert!(
            unrelaxed_prefill > TIGHT_ALLOC,
            "unrelaxed 512-row prefill arena ({unrelaxed_prefill}) must exceed {TIGHT_ALLOC}"
        );

        let verdict = assess_execution_fit_at_context(
            1_048_576,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap();
        assert!(
            matches!(verdict, ExecutionAssessment::Fits(_)),
            "O8-B1: assess must rescue single-allocation shortfall via prefill_rows_ladder, got {verdict:?}"
        );
    }

    /// OF12 P0 regression test: an oversized streamable MoE whose raw weights
    /// exceed device memory by far more than any relaxable overhead or
    /// streamed-embedding reclaim must perform ZERO relaxed graph
    /// materializations (`for_each_relaxed_whole_streamable` /
    /// `for_each_relaxed_streamed_bank`) instead of materializing every rung
    /// and exploding startup RSS/CPU.
    #[test]
    fn of12_oversized_moe_skips_relaxed_whole_materializations() {
        use crate::planning::fixtures::{
            gemma_moe_fixture_manifest, routed_fixture_definition, RoutedShape,
        };
        use crate::platform::GraphPricing;

        let topology = seismic::fixtures::recorded::m4_pro();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Metal)
            .unwrap()
            .clone();
        let mut status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 48u64 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info.clone(),
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        let shape = RoutedShape {
            layers: 4,
            experts: 32,
            selected: 4,
            hidden: 1024,
            intermediate: 512,
        };
        let mut definition = routed_fixture_definition(shape);
        definition.decoder.vocabulary = 151_936;
        definition.decoder.entry.embedding.shape[0] = 151_936;
        definition.decoder.exit.output.shape[0] = 151_936;
        definition.decoder.exit.output.name = "output.weight".into();
        definition.decoder.context_limit = 4096;
        let manifest = gemma_moe_fixture_manifest(&definition);

        let limits = crate::ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            ..LIMITS
        };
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
        assert!(
            draft.load().has_streamed_embedding_fallback(),
            "large untied vocab Metal MoE fixture must carry a streamed-embedding fallback"
        );
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |d| {
                StructuralCharge::of(&definition, d).map(|charge| (charge, ()))
            })
            .unwrap();
        assert!(forms.bank().is_some(), "fixture must be a banked MoE");
        let prepared = prepare_execution_assessment(definition, forms).unwrap();

        // Cap device memory strictly below non-banked output + attention weights
        // so neither Whole nor Streamed can mathematically fit even after
        // reclaiming the untied embedding table.
        status.sample.host.user_cap = Some(128 << 20);
        let _scope = ContextBoundsCacheScope::enter();
        let verdict = assess_execution_fit_at_context(
            4096,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap();
        assert!(
            matches!(verdict, ExecutionAssessment::DoesNotFit(_)),
            "oversized MoE on 128 MiB cap must return DoesNotFit, got {verdict:?}"
        );
        assert_eq!(
            prepared.forms.relaxed_materialize_calls(),
            0,
            "OF12: oversized MoE whose non-relaxable weights exceed device budget must perform 0 relaxed materializations"
        );
    }

    /// OF12 P0 regression test: an oversized dense/unstreamable model whose
    /// non-relaxable weights (even after reclaiming any streamed embedding)
    /// exceed device memory must perform ZERO relaxed graph materializations.
    #[test]
    fn of12_oversized_dense_skips_relaxed_unstreamed_materializations() {
        use crate::planning::fixtures::{fixture_definition, fixture_manifest};
        use crate::platform::GraphPricing;
        use std::num::NonZeroUsize;

        let topology = seismic::fixtures::recorded::m4_pro();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Metal)
            .unwrap()
            .clone();
        let mut status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 48u64 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info.clone(),
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        let mut definition = fixture_definition();
        definition.decoder.vocabulary = 151_936;
        definition.decoder.entry.embedding.shape[0] = 151_936;
        definition.decoder.exit.output.shape[0] = 151_936;
        definition.decoder.exit.output.name = "output.weight".into();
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
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |d| {
                StructuralCharge::of(&definition, d).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();

        // Cap device memory strictly below non-embedding weights (`output.weight`
        // alone is ~24 MiB+ on this fixture; 8 MiB is mathematically impossible).
        status.sample.host.user_cap = Some(8 << 20);
        let _scope = ContextBoundsCacheScope::enter();
        let verdict = assess_execution_fit_at_context(
            512,
            &prepared,
            device.graph_cost,
            &topology,
            &status,
            None,
        )
        .unwrap();
        assert!(
            matches!(verdict, ExecutionAssessment::DoesNotFit(_)),
            "oversized dense model on 8 MiB cap must return DoesNotFit, got {verdict:?}"
        );
        assert_eq!(
            prepared.forms.relaxed_materialize_calls(),
            0,
            "OF12: oversized dense model whose non-relaxable weights exceed device budget must perform 0 relaxed materializations"
        );
    }

    /// OF12 P0 regression test: when a genuinely tight-fit model DOES rescue
    /// via relaxation inside `ContextBoundsCacheScope`, both the transient
    /// target-layout cache and the scoped relaxed-rung cache must release 100%
    /// of their entries on scope drop so cached `PreparedModelAssessment`
    /// entries retain zero relaxed `FloorForms`.
    #[test]
    fn of12_relaxed_cache_releases_all_memory_after_context_bounds_scope_drop() {
        use crate::planning::fixtures::{fixture_definition, fixture_manifest};
        use crate::platform::GraphPricing;

        let topology = seismic::fixtures::recorded::m4_pro();
        let info = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Metal)
            .unwrap()
            .clone();
        let mut status = Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 48u64 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|executor| executor.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(
            &topology,
            &status,
            &release,
            info.clone(),
            GraphPricing::Measured(seismic::GraphCost::None),
        );

        let mut definition = fixture_definition();
        definition.decoder.vocabulary = 151_936;
        definition.decoder.entry.embedding.shape[0] = 151_936;
        definition.decoder.exit.output.shape[0] = 151_936;
        definition.decoder.exit.output.name = "output.weight".into();
        definition.decoder.context_limit = 512;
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
        let streamed_load = draft.load().clone().with_streamed_embedding().unwrap();
        let whole_bytes = StructuralCharge::of(&definition, &draft)
            .unwrap()
            .charge_at_context_with_pricing(&definition, 512, &draft, device.graph_cost)
            .unwrap()
            .resident_store_demands(&topology, &info, true)
            .unwrap()
            .allocation_bytes();
        let streamed_draft = draft.clone().with_load_for_test(streamed_load);
        let streamed_bytes = StructuralCharge::of(&definition, &streamed_draft)
            .unwrap()
            .charge_at_context_with_pricing(&definition, 512, &streamed_draft, device.graph_cost)
            .unwrap()
            .resident_store_demands(&topology, &info, true)
            .unwrap()
            .allocation_bytes();

        status.sample.host.user_cap = Some(streamed_bytes + (whole_bytes - streamed_bytes) / 2);
        let forms = draft
            .floor_forms::<(), AssessmentError>(&definition, None, |d| {
                StructuralCharge::of(&definition, d).map(|charge| (charge, ()))
            })
            .unwrap();
        let prepared = prepare_execution_assessment(definition, forms).unwrap();

        {
            let _scope = ContextBoundsCacheScope::enter();
            let verdict = assess_execution_fit_at_context(
                512,
                &prepared,
                device.graph_cost,
                &topology,
                &status,
                None,
            )
            .unwrap();
            assert!(
                matches!(verdict, ExecutionAssessment::Fits(_)),
                "tight-fit model must still rescue via StreamedEmbedding"
            );
            assert!(
                prepared.forms.relaxed_materialize_calls() >= 1,
                "tight-fit rescue must materialize the needed relaxed rung"
            );
            CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
                let state = cell.borrow();
                assert!(
                    !state.relaxed_rungs.is_empty(),
                    "relaxed rung must be memoized transiently while ContextBoundsCacheScope is active"
                );
            });
        }

        CONTEXT_BOUNDS_TARGET_CACHE.with(|cell| {
            let state = cell.borrow();
            assert_eq!(state.depth, 0);
            assert!(state.caches.is_empty());
            assert!(
                state.relaxed_rungs.is_empty(),
                "OF12: all transient relaxed rungs must be dropped when ContextBoundsCacheScope exits"
            );
        });
    }
}
