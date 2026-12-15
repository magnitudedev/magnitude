//! The one derivation of a model's execution plan draft from a resolved
//! execution manifest and a selected device. The production load and
//! metadata-only assessment both plan through here, so assessment sees
//! exactly the components, method, codec and resource limits a load uses.
//!
//! Only the manifest's device-free facts are read: the package manifest's
//! tensor directory (a header-only open is sufficient), the model
//! definition, the resolved model policy and the service limits.

use crate::assessment::Measurements;
use crate::options::{DraftPolicy, ExecutionManifest, ResolvedMethod, ResolvedModelPolicy};
use magnitude_batching::MAX_CLASS_ROWS;
use magnitude_executor::{
    image_cell_limit, max_image_cells,
    platform::{self, PlatformError, SelectedDevice},
    BackendPlan, ComponentSelection,
    DraftWidths,
    ChargedDraft, ExecutionPlanDraft, ExecutionPlanner, HeldCharge, MemoryBudget, PlanError, PlanForm, PlanPrices, Placed, PlannedMethod, PrefillAllowance, ResourceLimits,
    assessment::{
        launch_prices, ExecutorCosts, Priced,
    },
};
use magnitude_scheduler::ServiceLimits;
use seismic::Devices;
use std::fmt;

pub use magnitude_executor::mesh::{
    sharded_mesh_unsupported_feature, sharded_mesh_unsupported_output_form,
};
pub use magnitude_executor::platform::same_device_model;

#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionPlanningError {
    /// The service's token allowance needs more rows than one launch class admits.
    LaunchRows { required: usize, admitted: usize },
    /// The policy exports logits for more rows than one launch carries.
    LogitsRows { required: usize, admitted: usize },
    /// The execution planner rejected the model on this device.
    Plan(PlanError),
    Placement(magnitude_cost_model::PlacementError),
}

impl fmt::Display for ExecutionPlanningError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LaunchRows { required, admitted } => write!(
                formatter,
                "service policy requires {required} rows but the execution contract admits at most {admitted}"
            ),
            Self::LogitsRows { required, admitted } => write!(
                formatter,
                "model policy exports logits for {required} rows but a launch carries at most {admitted}"
            ),
            Self::Plan(error) => error.fmt(formatter),
            Self::Placement(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ExecutionPlanningError {}

/// Select without opening the device. A cold preview can request graph
/// memory alongside the rest of the executor's standing measurements.
pub(crate) fn select_load_device(
    catalog: &Devices,
    manifest: &ExecutionManifest,
) -> Result<SelectedDevice, PlatformError> {
    platform::select_recorded(
        catalog,
        manifest.path,
        manifest.primary_device_request(),
        &manifest.release,
        manifest.kernel_cache.as_deref(),
    )
}

/// Plan the manifest's model on the selected device using the static stable
/// capacity budget ([`MemoryBudget::of_selected_stable`]).
pub fn plan_execution<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<ChargedDraft<C>, ExecutionPlanningError> {
    let budget = MemoryBudget::of_selected_stable(selected).map_err(ExecutionPlanningError::Plan)?;
    plan_resident(manifest, selected).and_then(|resident| {
        plan_banked(manifest, selected, resident, manifest.plan_form, &budget)
            .map(|(draft, _)| draft)
    })
}

/// [`plan_execution`]'s plan before its expert bank: every expert resident.
pub fn plan_resident(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<ExecutionPlanDraft, ExecutionPlanningError> {
    let (selection, method, limits) = planner_inputs(manifest, selected.info.backend())?;
    // Extending a separate draft past its native block (`extended_max_proposals`)
    // to fill the next verify row class (`row_class = 8`) is free on unified
    // memory (`HostTier::Unified`), where `shared_decode_stage` is zero bytes.
    // On discrete tiered GPUs (`HostTier::Linked`), widening `decode_rows`
    // expands `shared_decode_stage` (stealing resident VRAM slots) and exposes
    // NVMe traffic on rejected lookahead tail positions, so keep the draft's
    // native block width.
    let is_linked = matches!(
        platform::host_tier(&selected.reading.topology, &selected.info),
        Some(magnitude_executor::HostTier::Linked)
    );
    let method = match method {
        PlannedMethod::DFlash { proposals, widths } if is_linked => {
            let native = manifest.definition.draft.as_ref().map_or(proposals, |draft| {
                draft
                    .max_proposals()
                    .min(u64::from(magnitude_executor::MAX_DRAFT_PROPOSALS)) as u8
            });
            let capped = proposals.min(native);
            let widths = match widths {
                DraftWidths::Adaptive | DraftWidths::AdaptiveWidened { .. } => {
                    DraftWidths::Adaptive
                }
                DraftWidths::Fixed(w) => DraftWidths::Fixed(w.min(capped)),
            };
            PlannedMethod::DFlash {
                proposals: capped,
                widths,
            }
        }
        // On unified memory (`HostTier::Unified`) or fully-resident loads,
        // widen linear target verify capacity up to `MAX_DRAFT_PROPOSALS` (15,
        // `M = 16`) for zero-cost PLD leaf-grafting onto DSpark's `G = 5..7`
        // neural spine without widening DSpark's neural block passes. Tight
        // memory budgets automatically step down via `with_decode_rows_cap(8)`.
        PlannedMethod::DFlash {
            proposals,
            widths: DraftWidths::Adaptive,
        } if proposals < magnitude_executor::MAX_DRAFT_PROPOSALS => PlannedMethod::DFlash {
            proposals,
            widths: DraftWidths::AdaptiveWidened {
                max_verify: magnitude_executor::MAX_DRAFT_PROPOSALS,
            },
        },
        other => other,
    };
    let resident = ExecutionPlanner::prepare(
        selected,
        &manifest.package,
        &manifest.definition,
        selection,
        manifest.path,
        method,
        manifest.model.kv_codec,
        limits,
    )
    .map_err(ExecutionPlanningError::Plan)?;
    Ok(match manifest.model.record_routes {
        true => resident.recording_routes(),
        false => resident,
    })
}

/// Whether `promoted` is a strict upgrade over `base` under measured bank and
/// compute prices: prefill must strictly improve and decode step cost (which
/// prices device hits, host-link transfers, and file-tier misses) must not
/// regress (`promoted.decode_step_s <= base.decode_step_s`). Returns `false`
/// on any non-finite or non-positive figure so unknown tradeoffs always retain
/// the baseline.
pub fn streamed_prefill_cost_improves(
    base: magnitude_executor::StreamedPrefillCosts,
    promoted: magnitude_executor::StreamedPrefillCosts,
) -> bool {
    let valid = |v: f64| v.is_finite() && v > 0.0;
    valid(base.decode_step_s)
        && valid(base.prefill_prompt_s)
        && valid(promoted.decode_step_s)
        && valid(promoted.prefill_prompt_s)
        && promoted.prefill_prompt_s < base.prefill_prompt_s
        && promoted.decode_step_s <= base.decode_step_s
}

/// Among strict upgrades, select the unique candidate that is `<=` every rival
/// on both `prefill_prompt_s` and `decode_step_s` with at least one strict
/// improvement over every rival (identical optima and incomparable prefill/decode
/// tradeoffs return `None`).
fn dominant_prefill_upgrade<T>(
    upgrades: &[(T, magnitude_executor::StreamedPrefillCosts)],
) -> Option<usize> {
    if upgrades.is_empty() {
        return None;
    }
    let mut winner = None;
    for (i, (_, a)) in upgrades.iter().enumerate() {
        assert!(
            a.prefill_prompt_s.is_finite()
                && a.prefill_prompt_s > 0.0
                && a.decode_step_s.is_finite()
                && a.decode_step_s > 0.0,
            "dominant_prefill_upgrade requires positive finite prefill and decode costs"
        );
        let dominates_all = upgrades.iter().enumerate().all(|(j, (_, b))| {
            i == j
                || (a.prefill_prompt_s <= b.prefill_prompt_s
                    && a.decode_step_s <= b.decode_step_s
                    && (a.prefill_prompt_s < b.prefill_prompt_s
                        || a.decode_step_s < b.decode_step_s))
        });
        if dominates_all {
            if winner.is_some() {
                return None;
            }
            winner = Some(i);
        }
    }
    winner
}

/// Auto is a request to improve prefill without slowing decode. Compare
/// each admitted launch class at its own charged plan. Incomparable gains
/// cannot establish one upgrade over all the others.
#[allow(clippy::too_many_arguments)]
fn promote_prefill<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    prices_for: &impl Fn(&ExecutionPlanDraft) -> Priced<PlanPrices>,
    base_prices: &Priced<PlanPrices>,
    form: Option<PlanForm>,
    base: ChargedDraft<C>,
    budget: &MemoryBudget,
    check_recording: &impl Fn(&ChargedDraft<C>) -> Result<(), ExecutionPlanningError>,
) -> ChargedDraft<C> {
    if !matches!(manifest.service.prefill, PrefillAllowance::Auto) {
        return base;
    }
    let current = base.draft().policy().limits().max_prefill_rows;
    let limit = admitted_launch_rows(selected.info.backend());
    if current >= limit || manifest.definition.decoder.context_limit <= current as u64 {
        return base;
    }
    let quote = |prices: &Priced<PlanPrices>, plan: &ChargedDraft<C>| {
        let prices = prices.measured()?;
        let draft = plan.draft();
        let held_pass = plan.charge().held_pass.get() as u64;
        let cost = if matches!(form, Some(PlanForm::Whole)) {
            prices.resident_prefill_costs(draft, &manifest.definition, held_pass)
        } else {
            prices.streamed_prefill_costs(draft, &manifest.definition, held_pass)
        };
        cost.ok()?.measured().copied()
    };
    let Some(baseline) = quote(base_prices, &base) else {
        return base;
    };
    let preserve_short_whole = base
        .draft()
        .load()
        .expert_bank()
        .is_some_and(|bank| !bank.whole() && bank.may_hold_homes());
    let mut upgrades = Vec::new();
    let context = usize::try_from(manifest.definition.decoder.context_limit).unwrap_or(usize::MAX);
    for class in magnitude_batching::row_classes(limit.min(context)) {
        let rows = class.min(context);
        if rows <= current {
            continue;
        }
        let mut candidate = manifest.clone();
        candidate.service.prefill = PrefillAllowance::Explicit(rows);
        let Ok(resident) = plan_resident(&candidate, selected) else {
            continue;
        };
        let prices = prices_for(&resident);
        let draft = match form {
            Some(PlanForm::Streamed) => resident
                .streaming(&candidate.definition, candidate.model.weight_bound, &prices, budget)
                .and_then(|short| short.streamed(&candidate.definition, &prices, budget)),
            _ => match resident.placed(&candidate.definition, candidate.model.weight_bound, &prices, budget) {
                Ok(Placed::Whole(whole)) if matches!(form, Some(PlanForm::Whole)) => Ok(whole),
                Ok(Placed::Short(short)) if form.is_none() => short.streamed(&candidate.definition, &prices, budget),
                Ok(_) => continue,
                Err(error) => Err(error),
            },
        };
        let draft = match draft {
            Ok(draft) => draft,
            Err(PlanError::Resource(_) | PlanError::WeightBound { .. } | PlanError::Unstreamed(_)) => continue,
            Err(_) => return base,
        };
        // Bank landing capacity can shrink the requested class. Compare
        // only wider executable launches, never a narrower fallback priced
        // as the original request.
        if draft.draft().policy().limits().max_prefill_rows <= current
            || check_recording(&draft).is_err()
        {
            continue;
        }
        // When `base` has an elastic home-bank (`!bank.whole() && bank.may_hold_homes()`),
        // refuse any promoted `rows` whose short-context whole-bank steady bytes +
        // 1-place prefill + two overlapping bank pool blocks (`2 * tier_block_bytes`)
        // exceeds `budget.for_elastic_bank().for_streamable_whole()`, so tight
        // discrete GPUs never crowd out short-context whole-bank residency (`max_slots`).
        if preserve_short_whole
            && matches!(
                draft.draft().short_context_whole_bank_fits(draft.charge(), budget),
                Ok(Some(false)) | Err(_)
            )
        {
            continue;
        }
        let Some(cost) = quote(&prices, &draft) else { return base };
        if streamed_prefill_cost_improves(baseline, cost) {
            upgrades.push((draft, cost));
        }
    }
    match dominant_prefill_upgrade(&upgrades) {
        Some(index) => upgrades.swap_remove(index).0,
        None => base,
    }
}

/// Plan `resident` against `budget`, honoring `form` when decided:
/// - `None`: decide the form against `budget` (whole if it fits, else streamed)
///   and return `(draft, form)`.
/// - `Some(PlanForm::Whole)`: require a whole plan fitting `budget`; fail
///   immediately with `CapacityError` if not.
/// - `Some(PlanForm::Streamed)`: plan a streamed bank sized to `budget`.
pub fn plan_banked<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    resident: ExecutionPlanDraft,
    form: Option<PlanForm>,
    budget: &MemoryBudget,
) -> Result<(ChargedDraft<C>, PlanForm), ExecutionPlanningError> {
    let measurements = match manifest.kernel_cache.as_deref() {
        None => Measurements::Unavailable {
            reason: "the load keeps no kernel cache, which holds the machine's figures".into(),
        },
        Some(kernels) => crate::assessment::stored_measurements(
            &selected.reading.topology,
            &selected.info,
            kernels,
            manifest.store(),
        ),
    };
    if let Measurements::Pending(pending) = measurements {
        return Err(ExecutionPlanningError::Plan(PlanError::Pending(pending)));
    }
    plan_banked_with_measurements(manifest, selected, resident, form, budget, &measurements)
}

fn plan_banked_with_measurements<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    resident: ExecutionPlanDraft,
    form: Option<PlanForm>,
    budget: &MemoryBudget,
    measurements: &Measurements,
) -> Result<(ChargedDraft<C>, PlanForm), ExecutionPlanningError> {
    plan_banked_with_prices(manifest, selected, resident, form, budget, &|draft| {
        plan_prices(measurements, draft, manifest.model.numerical_profile.as_ref())
    })
}

fn plan_banked_with_prices<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    resident: ExecutionPlanDraft,
    form: Option<PlanForm>,
    budget: &MemoryBudget,
    prices_for: &impl Fn(&ExecutionPlanDraft) -> Priced<PlanPrices>,
) -> Result<(ChargedDraft<C>, PlanForm), ExecutionPlanningError> {
    let prices = prices_for(&resident);
    let check_recording = |whole: &ChargedDraft<C>| -> Result<(), ExecutionPlanningError> {
        // A recording load reads its routing from its bank's routing
        // records, which a load of no bank keeps none of.
        if manifest.model.record_routes && whole.draft().load().expert_bank().is_none() {
            return Err(ExecutionPlanningError::Plan(PlanError::Topology(
                "a load recording its routes holds its experts in a bank: it reads them from the bank's routing records",
            )));
        }
        Ok(())
    };
    let planned = match form {
        Some(PlanForm::Streamed) => resident
            .streaming(&manifest.definition, manifest.model.weight_bound, &prices, budget)
            .and_then(|short| short.streamed(&manifest.definition, &prices, budget))
            .map(|draft| (draft, PlanForm::Streamed)),
        _ => match resident.placed(&manifest.definition, manifest.model.weight_bound, &prices, budget)
            .map_err(ExecutionPlanningError::Plan)?
        {
            Placed::Whole(whole) => Ok((whole, PlanForm::Whole)),
            Placed::Short(short) if form.is_none() => short
                .streamed(&manifest.definition, &prices, budget)
                .map(|draft| (draft, PlanForm::Streamed)),
            Placed::Short(short) => Err(short.whole_short_error()),
        },
    };
    let (draft, chosen_form) = planned.map_err(ExecutionPlanningError::Plan)?;
    check_recording(&draft)?;
    let promotion_form = match chosen_form {
        PlanForm::Whole => Some(PlanForm::Whole),
        PlanForm::Streamed => form,
    };
    let draft = promote_prefill(
        manifest, selected, prices_for, &prices, promotion_form, draft, budget, &check_recording,
    );
    Ok((draft, chosen_form))
}

/// Resolve the same policy for placement, preparation, and the load.
pub(crate) fn resolve_profile(
    profile: Option<&magnitude_executor::NumericalProfile>,
) -> Result<magnitude_executor::ResolvedNumericalProfile, String> {
    match profile {
        Some(profile) => profile.resolve(),
        None => Ok(magnitude_executor::ResolvedNumericalProfile::standard().clone()),
    }
}

/// The prices a plan of `definition` as `plan` (its plan before any bank)
/// settles its held pass on (`PlanPrices`): the executor's costs, the
/// streamed figures `measurements` hold, and its decode on those costs in
/// each form using verified calibrated `DevicePhysics` (`QuoteTarget::Calibrated`).
///
/// Uncalibrated devices (`physics.is_none()`) or mismatched physical identities
/// explicitly return `Priced::Unavailable` — never silently fabricating rates or
/// passing a `QuoteTarget::LegalityOnly` snapshot (`missing_launch = true`) as
/// `Priced::Measured`.
pub fn plan_prices_with_physics(
    measurements: &Measurements,
    plan: &ExecutionPlanDraft,
    physics: Option<&std::sync::Arc<seismic::DevicePhysics>>,
    profile: Option<&magnitude_executor::NumericalProfile>,
) -> Priced<PlanPrices> {
    match measurements {
        Measurements::Pending(pending) => Priced::Pending(pending.clone()),
        Measurements::Unavailable { reason } => Priced::Unavailable(reason.clone()),
        Measurements::Measured { costs, streamed, .. } => streamed.as_ref().and_then(|figures| {
            let profile = match resolve_profile(profile) {
                Ok(profile) => profile,
                Err(reason) => return Priced::Unavailable(reason),
            };
            let Some(physics) = physics else {
                return Priced::Unavailable(
                    "calibrated DevicePhysics is unavailable for this executor".into(),
                );
            };
            let Some(identity) = plan
                .device()
                .topology()
                .executor_identity(plan.device().executor().id())
            else {
                return Priced::Unavailable(
                    "planned executor has no topology identity for DevicePhysics verification"
                        .into(),
                );
            };
            if physics.spec().device_id() != &identity.physical {
                return Priced::Unavailable(format!(
                    "calibrated DevicePhysics physical identity ({}) does not match planned executor ({})",
                    physics.spec().device_id(),
                    identity.physical,
                ));
            }
            let physics_backend =
                seismic::step::assessment::backend_of_device_spec(physics.spec());
            if physics_backend != plan.device().backend() {
                return Priced::Unavailable(format!(
                    "calibrated DevicePhysics backend ({physics_backend:?}) does not match planned executor ({:?})",
                    plan.device().backend(),
                ));
            }
            let target = magnitude_executor::assessment::launches::QuoteTarget::for_calibrated(
                std::sync::Arc::clone(physics),
                profile.contract(),
            );
            let (resident, steps) = (plan.clone(), ExecutorCosts::clone(costs));
            Priced::Measured(PlanPrices::new(
                ExecutorCosts::clone(costs),
                figures.clone().with_profile(profile),
                Box::new(move |definition, banked| {
                    let prices = launch_prices(definition, &resident, banked, &steps, &target)?;
                    Ok(Box::new(move |rows, depth| Ok(prices.launch(rows, depth)?)))
                }),
            ))
        }),
    }
}

/// The prices a plan of `definition` as `plan` (its plan before any bank)
/// settles its held pass on (`PlanPrices`). Delegates to
/// [`plan_prices_with_physics`]; without calibrated `DevicePhysics`, returns
/// `Priced::Unavailable` rather than smuggling an uncalibrated
/// `QuoteTarget::LegalityOnly` target as `Priced::Measured`.
pub fn plan_prices(
    measurements: &Measurements,
    plan: &ExecutionPlanDraft,
    profile: Option<&magnitude_executor::NumericalProfile>,
) -> Priced<PlanPrices> {
    let stored = match measurements {
        Measurements::Measured { physics, .. } => physics.as_ref().map(|s| s.physics()),
        _ => None,
    };
    plan_prices_with_physics(measurements, plan, stored, profile)
}

/// Plan the manifest's model on `backend`, which is all planning reads of a
/// device: the plan a load on any device of that backend executes.
pub fn plan_backend(
    manifest: &ExecutionManifest,
    backend: seismic::BackendName,
) -> Result<BackendPlan, ExecutionPlanningError> {
    let (selection, method, limits) = planner_inputs(manifest, backend)?;
    ExecutionPlanner::backend_plan(
        backend,
        &manifest.package,
        &manifest.definition,
        selection,
        manifest.path,
        method,
        manifest.model.kv_codec,
        limits,
    )
    .map_err(ExecutionPlanningError::Plan)
}

/// The component selection, planned method and resource limits the
/// manifest resolves on `backend`.
fn planner_inputs(
    manifest: &ExecutionManifest,
    backend: seismic::BackendName,
) -> Result<(ComponentSelection, PlannedMethod, ResourceLimits), ExecutionPlanningError> {
    let selection = ComponentSelection {
        head: !matches!(manifest.model.method, ResolvedMethod::Plain),
        vision: manifest.definition.vision.is_some(),
    };
    // A fixed budget drafts its generated width, or a narrower one at a
    // request's end; an adaptive load any width its controller chooses.
    let widths = match manifest.model.draft_policy {
        Some(DraftPolicy::Fixed(budget)) => DraftWidths::Fixed(budget.generated as u8),
        Some(DraftPolicy::Adaptive) | None => DraftWidths::Adaptive,
    };
    let method = match manifest.model.method {
        ResolvedMethod::Plain => PlannedMethod::Plain,
        ResolvedMethod::Mtp {
            greedy_proposals,
            sampled_proposals,
            ..
        } => PlannedMethod::Mtp {
            greedy_proposals,
            sampled_proposals,
            widths,
        },
        ResolvedMethod::DFlash { proposals } => PlannedMethod::DFlash { proposals, widths },
    };
    let image_cells = image_cell_limit(
        &manifest.definition,
        manifest.service.launch_rows(),
        max_image_cells(backend),
    )
    .map_err(ExecutionPlanningError::Plan)?;
    let limits = resource_limits(&manifest.service, &manifest.model, image_cells, backend)?;
    Ok((selection, method, limits))
}

fn admitted_launch_rows(backend: seismic::BackendName) -> usize {
    match backend {
        seismic::BackendName::Cuda | seismic::BackendName::Metal => MAX_CLASS_ROWS,
        _ => 512,
    }
}

/// The resource limits a load of this manifest plans for, encoding images of
/// at most `image_cells` cells.
fn resource_limits(
    service: &ServiceLimits,
    model: &ResolvedModelPolicy,
    image_cells: usize,
    backend: seismic::BackendName,
) -> Result<ResourceLimits, ExecutionPlanningError> {
    let max_launch_rows = service.launch_rows();
    let admitted = admitted_launch_rows(backend);
    if max_launch_rows > admitted {
        return Err(ExecutionPlanningError::LaunchRows {
            required: max_launch_rows,
            admitted,
        });
    }
    if model.exported_logits_rows > max_launch_rows {
        return Err(ExecutionPlanningError::LogitsRows {
            required: model.exported_logits_rows,
            admitted: max_launch_rows,
        });
    }
    // A CPU launch completes during its submission, so a queued successor
    // would run before the owner could apply a cancellation, stop or
    // admission, and it overlaps nothing.
    let lookahead = model.lookahead && backend != seismic::BackendName::Cpu;
    Ok(ResourceLimits {
        max_launch_rows,
        max_prefill_rows: service.prefill_tokens(),
        max_launch_slots: service.steps().launch_slots(),
        max_selected_rows: service.selection_bound(),
        max_drafting_slots: service.selection_bound(),
        exported_logits_rows: model.exported_logits_rows,
        max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
        max_image_cells: image_cells,
        lookahead,
        // One launch until the load's chain is planned beside its weights
        // (`ExecutionPlanDraft::with_bank`).
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: service.conversations,
    })
}

/// Unified `P >= 1` mesh execution plan combining per-rank device selections,
/// [`MeshBudget`], cost-model [`magnitude_cost_model::PlacementPlan`], derived
/// [`magnitude_executor::MeshShardPlan`], for `P == 1` its [`ChargedDraft`]
/// (`None` for `P >= 2`, where each rank plans its own sliced shard so models
/// that fit only in aggregate across GPUs never fail unsliced rank-0 planning).
pub struct MeshExecutionPlan<C: HeldCharge> {
    pub devices: Vec<SelectedDevice>,
    pub budget: magnitude_executor::MeshBudget,
    pub placement: magnitude_cost_model::PlacementPlan,
    pub shards: magnitude_executor::MeshShardPlan,
    /// Evidence still required by the placement decision, with candidate identities.
    pub obligations: Vec<magnitude_cost_model::PlacementObligation>,
    /// Per-active-rank runtime/workspace/graph overhead bytes deducted before
    /// `solve_placement` (ordered identically to `devices`).
    pub per_rank_overhead_bytes: Vec<u64>,
    /// Mandatory per-rank streamed `ExpertBank` floor allocation bytes when
    /// `placement.streamed_experts` is `true` (`0` otherwise).
    pub min_streamed_bank_bytes: u64,
    pub primary_draft: Option<ChargedDraft<C>>,
}

fn selector_tie_key(selector: seismic::ExecutorSelector) -> (u8, u64, [u8; 16]) {
    match selector {
        seismic::ExecutorSelector::Cuda { uuid } => (0, 0, uuid),
        seismic::ExecutorSelector::Metal { registry_id } => (1, registry_id, [0; 16]),
        seismic::ExecutorSelector::Vulkan { uuid } => (2, 0, uuid),
        seismic::ExecutorSelector::HostCpu => (3, 0, [0; 16]),
    }
}

fn physical_tie_key<'a>(
    topology: &'a seismic::DeviceTopology,
    ex: &seismic::Executor,
) -> (Option<&'a seismic::PhysicalIdentity>, (u8, u64, [u8; 16])) {
    (
        topology
            .physical_device(ex.physical())
            .map(seismic::PhysicalDevice::identity),
        selector_tie_key(ex.selector()),
    )
}

/// Resolve the requested GPU backend once through the same Automatic
/// policy as a single device. The ordering within this backend is only
/// for reproducible identities, never a claim about placement cost.
pub(crate) fn auto_mesh_selectors(
    topology: &seismic::DeviceTopology,
    backend: Option<seismic::BackendName>,
) -> Vec<seismic::ExecutorSelector> {
    let Some(backend) = backend.or_else(|| {
        platform::select(topology, magnitude_executor::ExecutionPath::Native, platform::DeviceRequest::Automatic)
            .ok().map(|device| device.backend())
    }) else {
        return Vec::new();
    };
    let mut gpus = topology.executors().iter().filter(|ex| {
        ex.backend() == backend
            && matches!(ex.kind(), seismic::ExecutorKind::DiscreteGpu | seismic::ExecutorKind::IntegratedGpu)
            && platform::unusable_reason(ex).is_none()
    }).collect::<Vec<_>>();
    gpus.sort_by_key(|ex| physical_tie_key(topology, ex));
    gpus.dedup_by_key(|ex| ex.physical());
    gpus.into_iter().map(|ex| ex.selector()).collect()
}

/// Resolve explicit `DeviceSelection::Mesh` selectors against `topology`,
/// rejecting duplicate or cross-backend aliases of the same physical device
/// (e.g. CUDA + Vulkan handles on one GPU) BEFORE any capacity pricing.
pub(crate) fn resolve_explicit_mesh_executors(
    topology: &seismic::DeviceTopology,
    path: magnitude_executor::ExecutionPath,
    selectors: &[seismic::ExecutorSelector],
) -> Result<Vec<seismic::Executor>, PlatformError> {
    let mut resolved = Vec::with_capacity(selectors.len());
    let mut seen_physical: Vec<(
        seismic::PhysicalDeviceId,
        Option<seismic::PhysicalIdentity>,
        seismic::ExecutorSelector,
    )> = Vec::with_capacity(selectors.len());

    for &selector in selectors {
        let ex = platform::select(topology, path, platform::DeviceRequest::Selector(selector))
            .map_err(PlatformError::Selection)?;
        let phys_id = ex.physical();
        let phys_identity = topology
            .physical_device(phys_id)
            .map(|p| p.identity().clone());
        if let Some((_, _, prior)) = seen_physical.iter().find(|(id, ident, _)| {
            *id == phys_id
                || (phys_identity.is_some() && *ident == phys_identity)
        }) {
            let phys_desc = phys_identity
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("{phys_id:?}"));
            return Err(PlatformError::Selection(platform::SelectionError::NoCandidate {
                path,
                request: platform::DeviceRequest::Selector(selector),
                evidence: vec![format!(
                    "explicit mesh selectors {prior} and {selector} alias the same physical device ({phys_desc})"
                )],
            }));
        }
        seen_physical.push((phys_id, phys_identity, selector));
        resolved.push(ex);
    }
    Ok(resolved)
}

/// Select all participating devices for `selection` (`P >= 1`).
pub fn select_mesh_devices_for(
    catalog: &Devices,
    path: magnitude_executor::ExecutionPath,
    selection: &crate::options::DeviceSelection,
    fallback_request: platform::DeviceRequest,
    release: &platform::ReleaseRate,
    kernel_cache: Option<&std::path::Path>,
) -> Result<Vec<SelectedDevice>, PlatformError> {
    use crate::options::DeviceSelection;
    let select_one = |request: platform::DeviceRequest| {
        platform::select_recorded(catalog, path, request, release, kernel_cache)
    };
    match selection {
        DeviceSelection::Single(request) => Ok(vec![select_one(*request)?]),
        DeviceSelection::Mesh(selectors) => {
            if selectors.is_empty() {
                return Ok(vec![select_one(fallback_request)?]);
            }
            let topology = catalog.topology();
            let executors = resolve_explicit_mesh_executors(&topology, path, selectors)?;
            let mut out = Vec::with_capacity(executors.len());
            for ex in executors {
                out.push(select_one(platform::DeviceRequest::Selector(ex.selector()))?);
            }
            Ok(out)
        }
        DeviceSelection::AutoMesh { backend } => {
            let topology = catalog.topology();
            let selectors = auto_mesh_selectors(&topology, *backend);
            if selectors.is_empty() {
                return Ok(vec![select_one(fallback_request)?]);
            }
            let mut out = Vec::with_capacity(selectors.len());
            for selector in selectors {
                out.push(select_one(platform::DeviceRequest::Selector(selector))?);
            }
            Ok(out)
        }
    }
}

/// Select all participating devices for `manifest.device_selection` (`P >= 1`).
pub fn select_mesh_devices(
    catalog: &Devices,
    manifest: &ExecutionManifest,
) -> Result<Vec<SelectedDevice>, PlatformError> {
    select_mesh_devices_for(
        catalog,
        manifest.path,
        &manifest.device_selection,
        manifest.device,
        &manifest.release,
        manifest.kernel_cache.as_deref(),
    )
}

/// Candidate ordered device subsets for multi-device link probing and
/// read-only topology-derived link curves.
///
/// - Explicit `Mesh` (`auto_mesh == false`) exposes only the exact ordered
///   group `[0, 1, ..., device_count - 1]`.
/// - `AutoMesh` (`auto_mesh == true`) enumerates viable `k`-of-`N` ordered
///   subsets (`2..=N`) so `solve_placement` can select the optimal subset size
///   (`P = 1, 2, ..., N`) and survive partial link probe failures.
pub(crate) fn candidate_mesh_groups(device_count: usize, auto_mesh: bool) -> Vec<Vec<usize>> {
    if device_count < 2 {
        return Vec::new();
    }
    if !auto_mesh || device_count == 2 {
        return vec![(0..device_count).collect()];
    }
    fn push_subsets(
        start: usize,
        n: usize,
        target_len: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if cur.len() == target_len {
            out.push(cur.clone());
            return;
        }
        let remaining = target_len - cur.len();
        if start + remaining > n {
            return;
        }
        for idx in start..=(n - remaining) {
            cur.push(idx);
            push_subsets(idx + 1, n, target_len, cur, out);
            cur.pop();
        }
    }
    let mut groups = Vec::new();
    let mut cur = Vec::with_capacity(device_count);
    for len in 2..=device_count {
        push_subsets(0, device_count, len, &mut cur, &mut groups);
    }
    groups
}

/// Discover the strongest GPU-to-GPU interconnect reported by `topology` among `selected`.
pub fn topology_interconnect(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> Option<seismic::InterconnectKind> {
    let ids = selected.iter().map(|s| s.info.id()).collect::<Vec<_>>();
    seismic::group::topology_interconnect(topology, &ids)
}

pub use seismic::group::{stored_link_curve, store_link_curve};

/// Build read-only measured link curves (opening no device) for preview and assessment.
///
/// Only groups with a stored measured [`magnitude_cost_model::LinkCurve`] are inserted;
/// unmeasured groups are omitted rather than fabricated from static constants.
pub fn topology_group_links_for(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
    auto_mesh: bool,
) -> std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve> {
    let store = seismic::ProgramStore::user();
    topology_group_links_from_store(&*store, topology, selected, auto_mesh)
}

/// Store-parameterized variant of [`topology_group_links_for`] for tests and
/// isolated artifact stores.
pub fn topology_group_links_from_store(
    store: &dyn seismic::ArtifactStore,
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
    auto_mesh: bool,
) -> std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve> {
    let mut out = std::collections::BTreeMap::new();
    for group in candidate_mesh_groups(selected.len(), auto_mesh) {
        let sub_selected: Vec<SelectedDevice> =
            group.iter().map(|&idx| selected[idx].clone()).collect();
        let Some(kind) = topology_interconnect(topology, &sub_selected) else {
            continue;
        };
        let identities: Option<Vec<seismic::Identity>> = sub_selected
            .iter()
            .map(|dev| topology.executor_identity(dev.info.id()))
            .collect();
        let Some(identities) = identities else {
            continue;
        };
        if let Some(curve) = stored_link_curve(store, &identities, kind) {
            out.insert(group, curve);
        }
    }
    out
}

/// Build read-only measured link curve for the full explicit group `[0..selected.len()]`.
pub fn topology_group_links(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve> {
    topology_group_links_for(topology, selected, false)
}

/// Integer weight-share percentages (summing to 100) for a per-rank byte vector.
/// Returns an empty vector for single-device placements (`weights.len() <= 1`).
pub fn split_percents_from_bytes(weights: &[u64]) -> Vec<u8> {
    if weights.len() <= 1 {
        return Vec::new();
    }
    let total: u128 = weights.iter().map(|&b| u128::from(b)).sum();
    if total == 0 {
        let base = (100usize / weights.len()) as u8;
        let rem = 100usize % weights.len();
        return (0..weights.len())
            .map(|i| base + u8::from(i < rem))
            .collect();
    }
    let mut floors: Vec<u8> = Vec::with_capacity(weights.len());
    let mut remainders: Vec<(usize, u128)> = Vec::with_capacity(weights.len());
    let mut sum: u16 = 0;
    for (idx, &bytes) in weights.iter().enumerate() {
        let scaled = u128::from(bytes) * 100;
        let floor = (scaled / total) as u8;
        let rem = scaled % total;
        floors.push(floor);
        remainders.push((idx, rem));
        sum += u16::from(floor);
    }
    remainders.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut leftover = 100u16.saturating_sub(sum) as usize;
    for (idx, _) in remainders {
        if leftover == 0 {
            break;
        }
        floors[idx] = floors[idx].saturating_add(1);
        leftover -= 1;
    }
    floors
}

/// Integer weight-share percentages (summing to 100) for a multi-device [`PlacementPlan`].
/// Returns an empty vector for single-device placements.
pub fn split_percents(placement: &magnitude_cost_model::PlacementPlan) -> Vec<u8> {
    split_percents_from_bytes(&placement.device_weight_bytes)
}

/// Short explanation when multiple GPUs were available to the load, yet the placement
/// solver kept it on a single GPU.
pub fn single_gpu_fallback_reason(
    candidate_count: usize,
    placement: &magnitude_cost_model::PlacementPlan,
    interconnect: Option<seismic::InterconnectKind>,
) -> Option<String> {
    single_gpu_fallback_reason_for(candidate_count, placement, interconnect, None)
}

/// Short explanation when multiple GPUs were available to the load, yet the load
/// runs on a single GPU — either because the model's decoder output form is not
/// supported for sharded multi-device execution (`unsupported_output_form`), or
/// because the placement solver preferred a single GPU.
pub fn single_gpu_fallback_reason_for(
    candidate_count: usize,
    placement: &magnitude_cost_model::PlacementPlan,
    interconnect: Option<seismic::InterconnectKind>,
    unsupported_output_form: Option<&'static str>,
) -> Option<String> {
    if candidate_count < 2 || !placement.is_single_device() {
        return None;
    }
    let gpu_num = placement.rank0_device() + 1;
    if let Some(form) = unsupported_output_form {
        return Some(format!(
            "Running on GPU {gpu_num}. Multi-GPU sharding is not supported for {form} models."
        ));
    }
    let link_name = match interconnect {
        Some(seismic::InterconnectKind::NvLink) => "NVLink",
        Some(seismic::InterconnectKind::PcieP2p) => "PCIe P2P",
        Some(seismic::InterconnectKind::HostStaged) | None => "PCIe",
    };
    if placement.break_even.compared().is_some_and(|be| be.single_gpu_fits) {
        Some(format!(
            "Fits on GPU {gpu_num}. Splitting over {link_name} would be slower."
        ))
    } else {
        Some(format!("Running on GPU {gpu_num}."))
    }
}

/// Compute the actual effective bytes per weight element from `package`'s
/// admitted target tensor directory (total tensor `nbytes` / total tensor
/// elements), returning `None` if the directory has no non-empty tensors.
pub fn weight_bytes_per_elem_from_package(
    package: &magnitude_artifacts::PackageManifest,
) -> Option<f64> {
    let mut total_bytes: u128 = 0;
    let mut total_elems: u128 = 0;
    for t in &package.target.tensors {
        if t.nbytes == 0 {
            continue;
        }
        let elems: u128 = t
            .shape
            .iter()
            .copied()
            .fold(1u128, |acc, d| acc.saturating_mul(u128::from(d)));
        if elems == 0 {
            continue;
        }
        total_bytes = total_bytes.saturating_add(u128::from(t.nbytes));
        total_elems = total_elems.saturating_add(elems);
    }
    if total_bytes == 0 || total_elems == 0 {
        return None;
    }
    let ratio = (total_bytes as f64) / (total_elems as f64);
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

type WeightStorageKey<'a> = (&'a str, &'a [magnitude_family_contracts::ImportTransform]);

fn descriptor_key(w: &magnitude_family_contracts::WeightDescriptor) -> WeightStorageKey<'_> {
    (w.name.as_str(), w.transforms.as_slice())
}

fn attention_storage_keys(
    attn: &magnitude_family_contracts::Attention,
) -> [WeightStorageKey<'_>; 2] {
    let q = match &attn.query {
        magnitude_family_contracts::QueryProjection::Full(w) => descriptor_key(w),
        magnitude_family_contracts::QueryProjection::LowRank { up, .. } => descriptor_key(up),
    };
    let o = match &attn.output {
        magnitude_family_contracts::OutputProjection::Full(w) => descriptor_key(w),
        magnitude_family_contracts::OutputProjection::GroupedLowRank { b, .. } => descriptor_key(b),
    };
    [q, o]
}

fn visit_operator<'a>(
    op: &'a magnitude_family_contracts::Operator,
    visit: &mut impl FnMut(&'a magnitude_family_contracts::Operator),
) {
    match op {
        magnitude_family_contracts::Operator::Parallel(branches) => {
            for branch in branches {
                visit_operator(&branch.op, visit);
            }
        }
        other => visit(other),
    }
}

pub(crate) fn visit_block_operators<'a>(
    block: &'a magnitude_family_contracts::Block,
    mut f: impl FnMut(&'a magnitude_family_contracts::Operator),
) {
    for sublayer in &block.sublayers {
        visit_operator(&sublayer.op, &mut f);
    }
}

/// Derive a cost-model [`magnitude_cost_model::ModelGeometry`] from
/// `definition` and an effective `weight_bytes_per_elem`.
pub fn model_geometry_from_definition(
    definition: &magnitude_family_contracts::ModelDefinition,
    weight_bytes_per_elem: f64,
) -> magnitude_cost_model::ModelGeometry {
    use std::collections::HashSet;

    let decoder = &definition.decoder;
    let hidden = decoder.hidden;
    let layers = decoder.blocks.len().max(1) as u64;
    let vocab = decoder.vocabulary;
    let mut distinct_attn: Vec<magnitude_cost_model::AttentionLayerGeometry> = Vec::new();
    let mut dense_ffn_intermediate: Option<u64> = None;
    let mut dense_ffn_gating = magnitude_cost_model::FfnGating::Gated;
    let mut dense_ffn_layers = 0u64;
    let mut routed: Option<&magnitude_family_contracts::RoutedFfn> = None;
    let mut attn_layers = 0u64;
    let mut ffn_layers = 0u64;
    for block in &decoder.blocks {
        let mut block_has_attn = false;
        let mut block_has_dense_ffn = false;
        let mut block_has_ffn = false;
        visit_block_operators(block, |op| match op {
            magnitude_family_contracts::Operator::Attention(attn) => {
                block_has_attn = true;
                let spec = magnitude_executor::mesh::plan::attention_layer_geometry(attn);
                if !distinct_attn.contains(&spec) {
                    distinct_attn.push(spec);
                }
            }
            magnitude_family_contracts::Operator::DenseFfn(dense) => {
                block_has_dense_ffn = true;
                block_has_ffn = true;
                if dense_ffn_intermediate.is_none() {
                    dense_ffn_intermediate = Some(dense.intermediate);
                    dense_ffn_gating = match dense.up {
                        magnitude_family_contracts::FeedForwardUp::Plain { .. } => magnitude_cost_model::FfnGating::Plain,
                        magnitude_family_contracts::FeedForwardUp::Gated { .. } => magnitude_cost_model::FfnGating::Gated,
                    };
                }
            }
            magnitude_family_contracts::Operator::RoutedFfn(r) => {
                block_has_ffn = true;
                if routed.is_none() {
                    routed = Some(r);
                }
            }
            _ => {}
        });
        if block_has_attn {
            attn_layers += 1;
        }
        if block_has_dense_ffn {
            dense_ffn_layers += 1;
        }
        if block_has_ffn {
            ffn_layers += 1;
        }
    }
    let (q_heads, kv_heads, head_dim) = distinct_attn
        .first()
        .map(|a| (a.q_heads, a.kv_heads, a.head_dim))
        .unwrap_or((1, 1, hidden));
    let ffn_intermediate = dense_ffn_intermediate.unwrap_or_else(|| {
        if routed.is_some() {
            0
        } else {
            hidden.saturating_mul(4)
        }
    });
    let avg_ar_per_layer = ((attn_layers + ffn_layers).div_ceil(layers)).clamp(1, 2);
    let mut geom = magnitude_cost_model::ModelGeometry::dense(
        hidden,
        ffn_intermediate,
        kv_heads,
        q_heads,
        layers,
        vocab,
        weight_bytes_per_elem,
        magnitude_executor::mesh::UNIVERSAL_K_ALIGN,
    );
    geom.allreduces_per_layer = avg_ar_per_layer;
    geom.head_dim = std::num::NonZeroU64::new(head_dim).expect("non-zero attention head_dim");
    geom.attention_layers = match magnitude_cost_model::AttentionLayers::try_new(distinct_attn) {
        Ok(attn_layers) => attn_layers,
        Err(_) => magnitude_cost_model::AttentionLayers::uniform(q_heads, kv_heads, geom.head_dim),
    };
    geom.tied_embeddings = decoder.exit.output.name == decoder.entry.embedding.name;
    geom.ffn_gating = dense_ffn_gating;
    if let Some(r) = routed {
        let expert_gating = match r.expert_up {
            magnitude_family_contracts::FeedForwardUp::Plain { .. } => magnitude_cost_model::FfnGating::Plain,
            magnitude_family_contracts::FeedForwardUp::Gated { .. } => magnitude_cost_model::FfnGating::Gated,
        };
        let mut moe = magnitude_cost_model::MoeGeometry::resident(
            r.experts,
            r.selected,
            hidden,
            r.intermediate,
            geom.weight_bytes_per_elem,
        );
        moe.expert_gating = expert_gating;
        moe.expert_bytes = ((expert_gating.matrices() as f64
            * hidden as f64
            * r.intermediate as f64
            * weight_bytes_per_elem)
            .ceil() as u64)
            .max(1);
        geom.moe = magnitude_cost_model::MoeArch::Routed(moe);
        if let Some(shared) = &r.shared {
            geom.moe_shared_intermediate = shared.intermediate;
            geom.moe_shared_gating = match shared.up {
                magnitude_family_contracts::FeedForwardUp::Plain { .. } => magnitude_cost_model::FfnGating::Plain,
                magnitude_family_contracts::FeedForwardUp::Gated { .. } => magnitude_cost_model::FfnGating::Gated,
            };
        } else {
            geom.moe_shared_intermediate = 0;
        }
        geom.set_dense_ffn_layers(dense_ffn_layers);
    }
    let mut seen_mixer_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_dense_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_routed_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_shared_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_recurrent_weights: HashSet<WeightStorageKey<'_>> = HashSet::new();

    let mut rec_layers = 0u64;
    let mut rec_first: Option<(u64, u64, u64, bool, bool, bool)> = None;
    let mut rec_uniform = true;
    let mut total_sharded_weight_bytes = 0u64;
    let mut step_sharded_weight_bytes = 0u64;
    let mut total_sharded_state_bytes = 0u64;
    let mut total_state_flops_per_row = 0u64;
    for block in &decoder.blocks {
        let mut block_mixers: Vec<WeightStorageKey<'_>> = Vec::new();
        let mut block_dense_ffn: Vec<WeightStorageKey<'_>> = Vec::new();
        let mut block_routed_ffn: Vec<WeightStorageKey<'_>> = Vec::new();
        let mut block_shared_ffn: Vec<WeightStorageKey<'_>> = Vec::new();

        for sub in &block.sublayers {
            visit_operator(&sub.op, &mut |op| match op {
                magnitude_family_contracts::Operator::Attention(attn) => {
                    block_mixers.extend_from_slice(&attention_storage_keys(attn));
                }
                magnitude_family_contracts::Operator::ShortConv(conv) => {
                    block_mixers.push(descriptor_key(&conv.output));
                }
                magnitude_family_contracts::Operator::StateSpace(ssm) => {
                    block_mixers.push(descriptor_key(&ssm.output));
                }
                magnitude_family_contracts::Operator::DenseFfn(dense) => {
                    block_dense_ffn.push(descriptor_key(&dense.down));
                }
                magnitude_family_contracts::Operator::RoutedFfn(r) => {
                    block_routed_ffn.push(descriptor_key(&r.expert_down));
                    if let Some(shared) = &r.shared {
                        block_shared_ffn.push(descriptor_key(&shared.down));
                    }
                }
                magnitude_family_contracts::Operator::GatedDelta(delta) => {
                    let delta_key = descriptor_key(&delta.output);
                    block_mixers.push(delta_key);
                    rec_layers += 1;
                    let tiled = matches!(
                        delta.head_mapping,
                        magnitude_family_contracts::RecurrentHeadMapping::Tiled
                    );
                    let per_channel_decay = matches!(
                        delta.decay,
                        magnitude_family_contracts::RecurrentDecay::PerChannel { .. }
                    );
                    let low_rank_gate = matches!(
                        delta.output_gate.projection,
                        magnitude_family_contracts::GateProjection::LowRank(_)
                    );
                    let sig = (
                        delta.key_heads,
                        delta.value_heads,
                        delta.width,
                        tiled,
                        per_channel_decay,
                        low_rank_gate,
                    );
                    if let Some(first) = rec_first {
                        if first != sig {
                            rec_uniform = false;
                        }
                    } else {
                        rec_first = Some(sig);
                    }
                    let v_ch = delta.value_heads * delta.width;
                    let k_ch = delta.key_heads * delta.width;
                    // Sharded Q/K (Grouped only) + V + output + beta.
                    let qk_params = if tiled { 0 } else { 2 * k_ch * hidden };
                    let mut layer_sharded_params =
                        qk_params + v_ch * hidden + hidden * v_ch + delta.value_heads * hidden;
                    // Actual gate projection shape: Full `[NV*W, H]` vs LowRank up `[NV*W, rank]`.
                    layer_sharded_params += match &delta.output_gate.projection {
                        magnitude_family_contracts::GateProjection::Full(_) => v_ch * hidden,
                        magnitude_family_contracts::GateProjection::LowRank(lr) => {
                            lr.up.shape.iter().copied().product::<u64>()
                        }
                    };
                    // Actual decay projection shape: PerHead alpha `[NV, H]` vs PerChannel up `[NV*W, rank]`.
                    layer_sharded_params += match &delta.decay {
                        magnitude_family_contracts::RecurrentDecay::PerHead { .. } => {
                            delta.value_heads * hidden
                        }
                        magnitude_family_contracts::RecurrentDecay::PerChannel {
                            projection,
                            ..
                        } => projection.up.shape.iter().copied().product::<u64>(),
                    };
                    let layer_w_bytes =
                        ((layer_sharded_params as f64) * weight_bytes_per_elem).round() as u64;
                    let layer_s_bytes = (delta.value_heads * delta.width * delta.width
                        + v_ch * delta.convolution_width)
                        * 4;
                    let layer_s_flops = 2 * delta.value_heads * delta.width * delta.width;
                    step_sharded_weight_bytes =
                        step_sharded_weight_bytes.saturating_add(layer_w_bytes);
                    if seen_recurrent_weights.insert(delta_key) {
                        total_sharded_weight_bytes =
                            total_sharded_weight_bytes.saturating_add(layer_w_bytes);
                    }
                    total_sharded_state_bytes =
                        total_sharded_state_bytes.saturating_add(layer_s_bytes);
                    total_state_flops_per_row =
                        total_state_flops_per_row.saturating_add(layer_s_flops);
                }
                _ => {}
            });
        }

        if !block_mixers.is_empty() {
            seen_mixer_blocks.insert(block_mixers);
        }
        if !block_dense_ffn.is_empty() {
            seen_dense_ffn_blocks.insert(block_dense_ffn);
        }
        if !block_routed_ffn.is_empty() {
            seen_routed_ffn_blocks.insert(block_routed_ffn);
        }
        if !block_shared_ffn.is_empty() {
            seen_shared_ffn_blocks.insert(block_shared_ffn);
        }
    }
    let unique_attention_layers = if seen_mixer_blocks.is_empty() {
        layers
    } else {
        seen_mixer_blocks.len() as u64
    };
    let unique_dense_ffn_layers =
        if seen_dense_ffn_blocks.is_empty() && seen_routed_ffn_blocks.is_empty() {
            layers
        } else {
            seen_dense_ffn_blocks.len() as u64
        };
    let unique_moe_routed_layers = seen_routed_ffn_blocks.len() as u64;
    let unique_moe_shared_layers = seen_shared_ffn_blocks.len() as u64;
    let needs_physical_counts = unique_attention_layers != layers
        || unique_dense_ffn_layers != layers
        || (routed.is_some() && unique_moe_routed_layers != layers)
        || (geom.moe_shared_intermediate > 0 && unique_moe_shared_layers != layers);
    if needs_physical_counts {
        geom.physical_weight_layers = magnitude_cost_model::PhysicalWeightLayers {
            attention: unique_attention_layers,
            ffn: unique_dense_ffn_layers,
            moe_routed: unique_moe_routed_layers,
            moe_shared: unique_moe_shared_layers,
        };
    }
    if let Some((key_heads, value_heads, width, tiled, _, _)) = rec_first {
        geom.mixer = magnitude_cost_model::MixerArch::HybridRecurrent(
            magnitude_cost_model::RecurrentGeometry {
                layers: rec_layers,
                key_heads,
                value_heads,
                width,
                tiled,
                uniform: rec_uniform,
                total_sharded_weight_bytes,
                step_sharded_weight_bytes,
                total_sharded_state_bytes,
                total_state_flops_per_row,
            },
        );
    }
    geom
}

fn is_hyper_connection_weight(kind: magnitude_family_contracts::WeightKind) -> bool {
    use magnitude_family_contracts::WeightKind;
    matches!(
        kind,
        WeightKind::HyperConnectionNorm
            | WeightKind::HyperConnectionDown
            | WeightKind::HyperConnectionUp
            | WeightKind::HyperConnectionInject
            | WeightKind::HyperConnectionFunction
            | WeightKind::HyperConnectionBase
            | WeightKind::HyperConnectionScale
    )
}

/// Replace parameter-average `GatedDelta` weight-byte estimates on `geom.recurrent`
/// with exact tensor byte sizes looked up via `tensor_bytes(name)` when all
/// sharded tensors of every `GatedDelta` layer resolve to non-zero byte sizes.
fn apply_exact_recurrent_weight_bytes(
    definition: &magnitude_family_contracts::ModelDefinition,
    geom: &mut magnitude_cost_model::ModelGeometry,
    mut tensor_bytes: impl FnMut(&str) -> Option<u64>,
) {
    use std::collections::HashSet;
    let magnitude_cost_model::MixerArch::HybridRecurrent(rec) = &mut geom.mixer else {
        return;
    };
    let mut seen: HashSet<WeightStorageKey<'_>> = HashSet::new();
    let mut total_bytes = 0u64;
    let mut step_bytes = 0u64;
    let mut all_resolved = true;
    let mut saw_any = false;
    for block in &definition.decoder.blocks {
        visit_block_operators(block, |op| {
            if let magnitude_family_contracts::Operator::GatedDelta(delta) = op {
                saw_any = true;
                let tiled = matches!(
                    delta.head_mapping,
                    magnitude_family_contracts::RecurrentHeadMapping::Tiled
                );
                let Some(qkv_full) = tensor_bytes(delta.query_key_value.name.as_str()) else {
                    all_resolved = false;
                    return;
                };
                let qkv_bytes = if tiled {
                    let denom = 2 * delta.key_heads + delta.value_heads;
                    if denom == 0 {
                        0
                    } else {
                        ((u128::from(qkv_full) * u128::from(delta.value_heads)) / u128::from(denom))
                            as u64
                    }
                } else {
                    qkv_full
                };
                let Some(out_bytes) = tensor_bytes(delta.output.name.as_str()) else {
                    all_resolved = false;
                    return;
                };
                let Some(beta_bytes) = tensor_bytes(delta.beta.name.as_str()) else {
                    all_resolved = false;
                    return;
                };
                let gate_name = match &delta.output_gate.projection {
                    magnitude_family_contracts::GateProjection::Full(w) => w.name.as_str(),
                    magnitude_family_contracts::GateProjection::LowRank(lr) => lr.up.name.as_str(),
                };
                let Some(gate_bytes) = tensor_bytes(gate_name) else {
                    all_resolved = false;
                    return;
                };
                let decay_name = match &delta.decay {
                    magnitude_family_contracts::RecurrentDecay::PerHead { alpha, .. } => {
                        alpha.name.as_str()
                    }
                    magnitude_family_contracts::RecurrentDecay::PerChannel {
                        projection, ..
                    } => projection.up.name.as_str(),
                };
                let Some(decay_bytes) = tensor_bytes(decay_name) else {
                    all_resolved = false;
                    return;
                };
                let layer_bytes = qkv_bytes
                    .saturating_add(out_bytes)
                    .saturating_add(beta_bytes)
                    .saturating_add(gate_bytes)
                    .saturating_add(decay_bytes);
                if layer_bytes == 0 {
                    all_resolved = false;
                    return;
                }
                step_bytes = step_bytes.saturating_add(layer_bytes);
                if seen.insert(descriptor_key(&delta.output)) {
                    total_bytes = total_bytes.saturating_add(layer_bytes);
                }
            }
        });
    }
    if saw_any && all_resolved && total_bytes > 0 {
        rec.total_sharded_weight_bytes = total_bytes;
        rec.step_sharded_weight_bytes = step_bytes;
    }
}

/// Derive a cost-model [`magnitude_cost_model::ModelGeometry`] from
/// `manifest.definition` and `manifest.package`, pricing non-routed decoder
/// matrices, routed experts, extra replicated MoE/HyperConnection weights,
/// exact `GatedDelta` sharded tensor bytes, and rank-0 auxiliary components
/// (drafter, vision projector) from actual tensor byte sizes rather than a
/// single diluted global average (and excluding streamed `NGramInput` host/SSD
/// tables from resident VRAM BPE).
pub fn model_geometry_from_manifest<'a>(
    definition: &'a magnitude_family_contracts::ModelDefinition,
    package: &magnitude_artifacts::PackageManifest,
) -> magnitude_cost_model::ModelGeometry {
    use std::collections::{HashMap, HashSet};

    let mut routed_names: HashSet<&str> = HashSet::new();
    let mut replicated_extra_names: HashSet<&str> = HashSet::new();
    let mut streamed_table_names: HashSet<&str> = HashSet::new();
    for block in &definition.decoder.blocks {
        visit_block_operators(block, |op| match op {
            magnitude_family_contracts::Operator::RoutedFfn(r) => {
                match &r.expert_up {
                    magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } => {
                        routed_names.insert(gate.name.as_str());
                        routed_names.insert(up.name.as_str());
                    }
                    magnitude_family_contracts::FeedForwardUp::Plain { up, .. } => {
                        routed_names.insert(up.name.as_str());
                    }
                }
                routed_names.insert(r.expert_down.name.as_str());
                replicated_extra_names.insert(r.router.weight.name.as_str());
                if let magnitude_family_contracts::ExpertSelection::TopK { bias: Some(b) } =
                    &r.router.selection
                {
                    replicated_extra_names.insert(b.name.as_str());
                }
                if let Some(norm) = &r.expert_output_norm {
                    replicated_extra_names.insert(norm.weight.name.as_str());
                }
                if let Some(scale) = &r.expert_scale {
                    replicated_extra_names.insert(scale.name.as_str());
                }
            }
            magnitude_family_contracts::Operator::NGramInput(ngram) => {
                // `NGramInput.table` is a streamed host/SSD `StoredTable`, never
                // resident in device VRAM.
                streamed_table_names.insert(ngram.table.name.as_str());
            }
            _ => {}
        });
    }
    let insert_low_rank_site = |site: &'a magnitude_family_contracts::LowRankGatedSite,
                                set: &mut HashSet<&'a str>| {
        set.insert(site.norm.weight.name.as_str());
        set.insert(site.down.name.as_str());
        set.insert(site.up.name.as_str());
        if let Some(inj) = &site.inject {
            set.insert(inj.name.as_str());
        }
    };
    let insert_hc_weights = |hc: &'a magnitude_family_contracts::HyperConnectionWeights,
                             set: &mut HashSet<&'a str>| {
        match hc {
            magnitude_family_contracts::HyperConnectionWeights::LowRankGated(site) => {
                insert_low_rank_site(site, set);
            }
            magnitude_family_contracts::HyperConnectionWeights::Sinkhorn(site) => {
                set.insert(site.function.name.as_str());
                set.insert(site.base.name.as_str());
                set.insert(site.scale.name.as_str());
            }
        }
    };
    for block in &definition.decoder.blocks {
        for sublayer in &block.sublayers {
            if let magnitude_family_contracts::InputNorm::HyperConnectionMix(hc_in) =
                &sublayer.input
            {
                insert_hc_weights(&hc_in.site, &mut replicated_extra_names);
            }
        }
    }
    if let magnitude_family_contracts::ExitNorm::HyperConnectionHead(hc_exit) =
        &definition.decoder.exit.norm
    {
        if let magnitude_family_contracts::ExitSite::Own(site) = &hc_exit.site {
            insert_low_rank_site(site, &mut replicated_extra_names);
        }
    }

    let mut tensor_nbytes: HashMap<&str, u64> = HashMap::with_capacity(package.target.tensors.len());
    let mut routed_bytes: u128 = 0;
    let mut non_routed_bytes: u128 = 0;
    let mut non_routed_elems: u128 = 0;
    let mut extra_replicated_bytes: u64 = 0;
    for t in &package.target.tensors {
        if t.nbytes == 0 {
            continue;
        }
        tensor_nbytes.insert(t.name.as_str(), t.nbytes);
        if streamed_table_names.contains(t.name.as_str()) {
            continue;
        }
        let elems: u128 = t
            .shape
            .iter()
            .copied()
            .fold(1u128, |acc, d| acc.saturating_mul(u128::from(d)));
        if elems == 0 {
            continue;
        }
        if routed_names.contains(t.name.as_str()) {
            routed_bytes = routed_bytes.saturating_add(u128::from(t.nbytes));
        } else if replicated_extra_names.contains(t.name.as_str()) {
            extra_replicated_bytes = extra_replicated_bytes.saturating_add(t.nbytes);
        } else {
            non_routed_bytes = non_routed_bytes.saturating_add(u128::from(t.nbytes));
            non_routed_elems = non_routed_elems.saturating_add(elems);
        }
    }

    let global_bpe = weight_bytes_per_elem_from_package(package).unwrap_or(2.0);
    let non_routed_bpe = if (!routed_names.is_empty()
        || !streamed_table_names.is_empty()
        || !replicated_extra_names.is_empty())
        && non_routed_bytes > 0
        && non_routed_elems > 0
    {
        let r = (non_routed_bytes as f64) / (non_routed_elems as f64);
        if r.is_finite() && r > 0.0 {
            r
        } else {
            global_bpe
        }
    } else {
        global_bpe
    };

    let mut geom = model_geometry_from_definition(definition, non_routed_bpe);
    geom.extra_replicated_weight_bytes = extra_replicated_bytes;
    apply_exact_recurrent_weight_bytes(definition, &mut geom, |name| {
        tensor_nbytes.get(name).copied()
    });

    let mut rank0_aux: u64 = 0;
    if let Some(draft) = &package.draft {
        for t in &draft.tensors {
            rank0_aux = rank0_aux.saturating_add(t.nbytes);
        }
    }
    if let Some(proj) = &package.projector {
        for t in &proj.tensors {
            rank0_aux = rank0_aux.saturating_add(t.nbytes);
        }
    }
    geom.rank0_auxiliary_weight_bytes = rank0_aux;
    geom.rank0_full_lm_head = !geom.tied_embeddings
        && (definition.head.is_some()
            || definition.draft.as_ref().is_some_and(|d| d.output.is_none()));

    let routed_layers = geom.moe_routed_weight_layers();
    if let Some(moe) = geom.moe.as_mut() {
        let total_slots = routed_layers.saturating_mul(moe.routed_experts);
        if routed_bytes > 0 && total_slots > 0 {
            moe.expert_bytes = ((routed_bytes / u128::from(total_slots)) as u64).max(1);
        }
    }
    geom
}

/// Derive a cost-model [`magnitude_cost_model::ModelGeometry`] from an already
/// planned [`magnitude_executor::ModelLoadPlan`] (used during assessment),
/// separating non-routed decoder BPE, exact routed expert byte size, extra
/// replicated MoE weights, rank-0 auxiliary weights (drafter/vision), and
/// streamed bank floor bytes.
pub fn model_geometry_from_load(
    definition: &magnitude_family_contracts::ModelDefinition,
    load: &magnitude_executor::ModelLoadPlan,
) -> magnitude_cost_model::ModelGeometry {
    use magnitude_family_contracts::{WeightKind, WeightScope};
    use std::collections::{HashMap, HashSet};

    let mut seen_target: HashSet<&str> = HashSet::new();
    let mut target_weight_bytes: HashMap<&str, u64> = HashMap::new();
    let mut routed_bytes: u128 = 0;
    let mut non_routed_bytes: u128 = 0;
    let mut non_routed_elems: u128 = 0;
    let mut total_target_bytes: u128 = 0;
    let mut total_target_elems: u128 = 0;
    let mut extra_replicated_bytes: u64 = 0;
    let mut rank0_aux_bytes: u64 = 0;

    for w in load.weights() {
        let scale_bytes = w.scale.as_ref().map_or(0, |s| s.resident_bytes);
        let stored_bytes = w
            .stored_extent_bytes()
            .ok()
            .or_else(|| w.storage_bytes().ok())
            .unwrap_or(w.resident_bytes)
            .saturating_add(scale_bytes);
        let resident_bytes = w.resident_bytes.saturating_add(scale_bytes);
        let elems: u128 = w
            .descriptor
            .shape
            .iter()
            .copied()
            .fold(1u128, |acc, d| acc.saturating_mul(u128::from(d)));
        let is_target = matches!(
            w.role.scope,
            WeightScope::Target | WeightScope::TargetSublayer(_) | WeightScope::TargetBranch { .. }
        );
        if !is_target {
            rank0_aux_bytes = rank0_aux_bytes.saturating_add(resident_bytes);
            continue;
        }
        if !seen_target.insert(w.descriptor.name.as_str()) {
            continue;
        }
        let effective_bytes = if matches!(
            w.role.kind,
            WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
        ) {
            stored_bytes
        } else {
            resident_bytes
        };
        if effective_bytes > 0 {
            target_weight_bytes.insert(w.descriptor.name.as_str(), effective_bytes);
        }
        if effective_bytes > 0 && elems > 0 {
            total_target_bytes = total_target_bytes.saturating_add(u128::from(effective_bytes));
            total_target_elems = total_target_elems.saturating_add(elems);
        }
        match w.role.kind {
            WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown => {
                routed_bytes = routed_bytes.saturating_add(u128::from(stored_bytes));
            }
            WeightKind::Router
            | WeightKind::RouterSelectionBias
            | WeightKind::RouterMediaSelectionBias
            | WeightKind::ExpertOutputNorm
            | WeightKind::ExpertScale => {
                extra_replicated_bytes = extra_replicated_bytes.saturating_add(resident_bytes);
            }
            kind if is_hyper_connection_weight(kind) => {
                extra_replicated_bytes = extra_replicated_bytes.saturating_add(resident_bytes);
            }
            _ => {
                if resident_bytes > 0 && elems > 0 {
                    non_routed_bytes = non_routed_bytes.saturating_add(u128::from(resident_bytes));
                    non_routed_elems = non_routed_elems.saturating_add(elems);
                }
            }
        }
    }

    // The prepared representation already gives the physical byte count.
    // Out-of-range encodings and padding are real traffic too.
    let non_routed_bpe = if non_routed_bytes > 0 && non_routed_elems > 0 {
        non_routed_bytes as f64 / non_routed_elems as f64
    } else {
        assert!(total_target_bytes > 0 && total_target_elems > 0, "a prepared model has target weights");
        total_target_bytes as f64 / total_target_elems as f64
    };

    let mut geom = model_geometry_from_definition(definition, non_routed_bpe);
    geom.extra_replicated_weight_bytes = extra_replicated_bytes;
    geom.rank0_auxiliary_weight_bytes = rank0_aux_bytes;
    geom.rank0_full_lm_head = !geom.tied_embeddings
        && load
            .head()
            .is_some_and(|head| !head.iter().any(|w| w.role.kind == WeightKind::Output));
    apply_exact_recurrent_weight_bytes(definition, &mut geom, |name| {
        target_weight_bytes.get(name).copied()
    });
    let routed_layers = geom.moe_routed_weight_layers();
    if let Some(moe) = geom.moe.as_mut() {
        let total_slots = routed_layers.saturating_mul(moe.routed_experts);
        if routed_bytes > 0 && total_slots > 0 {
            moe.expert_bytes = ((routed_bytes / u128::from(total_slots)) as u64).max(1);
        }
        if let Some(bank) = load.expert_bank() {
            if let Ok(floor) = bank.floor_storage_demand() {
                moe.min_streamed_bank = std::num::NonZeroU64::new(floor.device).map_or(
                    magnitude_cost_model::MinStreamedBank::FloorFromSelected,
                    magnitude_cost_model::MinStreamedBank::ExplicitBytes,
                );
            }
        }
    }
    geom
}

/// Only a measured rank supplies placement service. Topology describes
/// supported operations and capacity but cannot establish sustained rates.
pub fn device_capability_for_device(
    _dev: &SelectedDevice,
    vram_available_bytes: u64,
    measured_costs: Option<&magnitude_executor::assessment::ExecutorCosts>,
) -> magnitude_cost_model::DeviceCapability {
    if let Some(costs) = measured_costs {
        let bw = costs.first.activation.bytes_per_second.value;
        let Some(flops) = costs.matrix_flops(seismic::Element::bf16()) else {
            return magnitude_cost_model::DeviceCapability::discovery(vram_available_bytes);
        };
        let launch = costs.launch();
        if bw.is_finite() && bw > 0.0 && flops.is_finite() && flops > 0.0
            && launch.is_finite() && launch >= 0.0
        {
            return magnitude_cost_model::DeviceCapability::measured(
                bw,
                flops,
                vram_available_bytes,
                launch,
            );
        }
    }

    magnitude_cost_model::DeviceCapability::discovery(vram_available_bytes)
}

/// Derive the capability from this executor's stored calibration, if present.
pub fn device_capability_for(
    manifest: &ExecutionManifest,
    dev: &SelectedDevice,
    vram_available_bytes: u64,
) -> magnitude_cost_model::DeviceCapability {
    let measured = manifest.kernel_cache.as_deref().and_then(|kernels| {
        match crate::assessment::stored_measurements(
            &dev.reading.topology,
            &dev.info,
            kernels,
            manifest.store(),
        ) {
            Measurements::Measured { costs, .. } => Some(costs),
            _ => None,
        }
    });
    device_capability_for_device(dev, vram_available_bytes, measured.as_deref())
}

/// Derive the requested total KV/state VRAM budget in bytes AND the single-owner
/// admitted history row count from `manifest.definition`,
/// `manifest.model.kv_codec`, and `manifest.service` using
/// [`magnitude_executor::StateResourcePlan`].
pub fn requested_kv_plan(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<(u64, usize), ExecutionPlanningError> {
    let resident = plan_resident(manifest, selected)?;
    let (bytes, rows, _) = requested_state(manifest, selected, &resident)?;
    Ok((bytes, rows))
}

fn requested_state(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    resident: &ExecutionPlanDraft,
) -> Result<(u64, usize, u64), ExecutionPlanningError> {
    let budget = MemoryBudget::of_selected_stable(selected).map_err(ExecutionPlanningError::Plan)?;
    let policy = resident.policy();
    let capacity = magnitude_executor::ResourceCapacity {
        domain_bytes: budget.available(),
        tensor_operations: magnitude_executor::TensorOperations::of(
            selected.info.forms_tensor_operations(),
        ),
        allocations: seismic::NativeAllocations::EXACT,
    };
    let state_plan = magnitude_executor::ResourcePlanner::state_plan(
        &manifest.definition,
        resident.load(),
        policy.method(),
        policy.codec(),
        policy.limits(),
        capacity,
    )
    .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let state = state_plan.target_state();
    let workload_bytes = state_plan.capacity().workload_state_bytes;
    let startup_bytes = state_plan
        .startup_state_bytes()
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let kv_rows = state
        .domains
        .iter()
        .filter(|d| matches!(d.kind, magnitude_state::HistoryDomainKind::Token))
        .map(|d| d.rows)
        .min()
        .or_else(|| state.domains.iter().map(|d| d.rows).max())
        .unwrap_or(manifest.definition.decoder.context_limit as usize);
    let admitted_rows = crate::execution::admitted_mesh_history_rows(
        manifest.definition.decoder.context_limit,
        Some(kv_rows),
    );
    let head = state_plan.head_workload_state_bytes()
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    Ok((workload_bytes.max(startup_bytes), admitted_rows, head))
}

/// Derive the requested total KV/state VRAM budget in bytes from
/// `manifest.definition`, `manifest.model.kv_codec`, and `manifest.service`
/// using the single-owner [`magnitude_executor::StateResourcePlan`] layout.
pub fn requested_kv_budget_bytes(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
) -> Result<u64, ExecutionPlanningError> {
    requested_kv_plan(manifest, selected).map(|(bytes, _)| bytes)
}

/// Estimate whether resident `ExpertOwned` EP across `per_rank_budgets` can fit
/// each rank's sliced weight footprint within its effective per-rank weight
/// budget (`min(budget.available(), weight_bound)`).
///
/// Used when an unsliced singleton `plan_banked` probe streams under
/// `weight_bound` on a multi-device mesh (`P >= 2`), so resident `ExpertOwned`
/// EP is not excluded solely because the full unsliced model exceeds one rank.
fn resident_ep_fits_per_rank(
    model: &magnitude_cost_model::ModelGeometry,
    load: &magnitude_executor::ModelLoadPlan,
    weight_bound: Option<magnitude_executor::WeightBound>,
    per_rank_budgets: &[MemoryBudget],
) -> bool {
    use magnitude_family_contracts::WeightKind;

    let Some(moe) = model.moe.as_ref() else {
        return false;
    };
    let p = per_rank_budgets.len() as u64;
    if p < 2 || moe.routed_experts < p {
        return false;
    }

    let Ok(total_bytes) = load.weight_bytes() else {
        return false;
    };
    let mut routed_bytes = 0u64;
    let mut shared_bytes = 0u64;
    let mut tp_sharded_bytes = 0u64;
    let mut seen = std::collections::HashSet::new();
    for weight in load.weights() {
        // Deduplicate by physical storage identity so looped-core visits and
        // tied weights are counted strictly once, matching `load.weight_bytes()`.
        if !seen.insert(weight.storage_identity()) {
            continue;
        }
        let Ok(bytes) = weight.storage_bytes() else {
            return false;
        };
        match weight.role.kind {
            WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown => {
                routed_bytes = routed_bytes.saturating_add(bytes);
            }
            WeightKind::SharedGate | WeightKind::SharedUp | WeightKind::SharedDown => {
                shared_bytes = shared_bytes.saturating_add(bytes);
            }
            WeightKind::Query
            | WeightKind::Key
            | WeightKind::Value
            | WeightKind::AttentionOutput
            | WeightKind::DenseGate
            | WeightKind::DenseUp
            | WeightKind::DenseDown => {
                tp_sharded_bytes = tp_sharded_bytes.saturating_add(bytes);
            }
            WeightKind::Output if !model.tied_embeddings => {
                tp_sharded_bytes = tp_sharded_bytes.saturating_add(bytes);
            }
            _ => {}
        }
    }
    if routed_bytes == 0 {
        return false;
    }
    let replicated_bytes = total_bytes
        .saturating_sub(routed_bytes)
        .saturating_sub(shared_bytes)
        .saturating_sub(tp_sharded_bytes);
    let base_per_rank = replicated_bytes.saturating_add(tp_sharded_bytes.div_ceil(p));
    let expert_step = routed_bytes.div_ceil(moe.routed_experts).max(1);

    let rank_limits: Vec<u64> = per_rank_budgets
        .iter()
        .map(|budget| {
            weight_bound.map_or(budget.available(), |bound| {
                bound.bytes().min(budget.available())
            })
        })
        .collect();

    let owner_candidates: Vec<Option<usize>> = if shared_bytes > 0 {
        (0..per_rank_budgets.len()).map(Some).collect()
    } else {
        vec![None]
    };
    owner_candidates.into_iter().any(|shared_owner| {
        let mut total_fit_experts = 0u64;
        for (rank, &limit) in rank_limits.iter().enumerate() {
            let base = if shared_owner == Some(rank) {
                base_per_rank.saturating_add(shared_bytes)
            } else {
                base_per_rank
            };
            let Some(spare) = limit.checked_sub(base) else {
                return false;
            };
            let fit_experts = spare / expert_step;
            if fit_experts == 0 {
                return false;
            }
            total_fit_experts = total_fit_experts.saturating_add(fit_experts);
        }
        total_fit_experts >= moe.routed_experts
    })
}

/// Single-owner parameters for constructing a [`magnitude_cost_model::PlacementInput`]
/// identically across static catalog assessment (`assessment.rs`), live load
/// preview (`preview.rs`), and live mesh execution planning (`planning.rs`).
pub(crate) struct PlacementInputParams<'a> {
    pub selected: &'a [SelectedDevice],
    pub budget: &'a magnitude_executor::MeshBudget,
    /// Per-rank runtime/workspace/graph overhead bytes deducted from each rank's
    /// `vram_available_bytes` before `solve_placement`.
    pub per_rank_overhead: &'a [u64],
    /// Measurements are scoped to each selected physical device.
    pub per_rank_costs: &'a [Option<&'a magnitude_executor::assessment::ExecutorCosts>],
    pub group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    pub model: magnitude_cost_model::ModelGeometry,
    pub target_kv_budget_bytes: u64,
    pub prefill_tokens: u64,
    /// Optional mandatory streamed bank floor charge applied to
    /// `model.moe.min_streamed_bank_bytes`.
    pub min_streamed_bank_bytes: Option<u64>,
}

/// Build the authoritative [`magnitude_cost_model::PlacementInput`] shared by
/// both static assessment (`assessment.rs`) and live execution planning
/// (`planning.rs` / `preview.rs`):
/// - deducts `per_rank_overhead[r]` from every candidate device's available VRAM
///   before `solve_placement` so optional spare-VRAM consumers never consume
///   mandatory per-rank runtime/workspace/graph overhead;
/// - attaches per-rank `elastic_bank_reserve_bytes` from `MeshBudget::rank_elastic_bank_reserve_bytes`
///   so streamed MoE slot sizing respects WDDM / TTM / UMA elastic reserves;
/// - uses only each rank’s measured `ExecutorCosts`;
/// - propagates any explicit `min_streamed_bank_bytes` floor onto `model.moe`.
pub(crate) fn build_placement_input(
    mut params: PlacementInputParams<'_>,
) -> magnitude_cost_model::PlacementInput {
    let ranks = params.selected.len();
    assert_eq!(ranks, params.budget.devices.len(), "each rank has its own budget");
    assert_eq!(ranks, params.per_rank_costs.len(), "each rank has a measurement state");
    assert_eq!(ranks, params.per_rank_overhead.len(), "each rank has a structural charge");
    let devices: Vec<magnitude_cost_model::DeviceCapability> = params
        .selected
        .iter()
        .zip(&params.budget.devices)
        .enumerate()
        .map(|(idx, (dev, store))| {
            let costs = params.per_rank_costs[idx];
            let overhead = params.per_rank_overhead[idx];
            let avail = store.available.saturating_sub(overhead);
            let elastic_reserve = params.budget.rank_elastic_bank_reserve_bytes(idx);
            device_capability_for_device(dev, avail, costs)
                .with_elastic_bank_reserve(elastic_reserve)
        })
        .collect();
    if let (Some(moe), Some(floor_bytes)) = (
        params.model.moe.as_mut(),
        params.min_streamed_bank_bytes,
    ) {
        moe.min_streamed_bank = std::num::NonZeroU64::new(floor_bytes).map_or(
            magnitude_cost_model::MinStreamedBank::FloorFromSelected,
            magnitude_cost_model::MinStreamedBank::ExplicitBytes,
        );
    }
    magnitude_cost_model::PlacementInput {
        devices,
        group_links: params.group_links,
        model: params.model,
        target_kv_budget_bytes: params.target_kv_budget_bytes,
        workload: magnitude_cost_model::WorkloadPrior::unspecified(params.prefill_tokens),
    }
}

fn device_overhead_for_resident(
    definition: &magnitude_family_contracts::ModelDefinition,
    resident: &magnitude_executor::ExecutionPlanDraft,
    dev: &SelectedDevice,
) -> Result<u64, ExecutionPlanningError> {
    dev.graph_cost.cost().map_err(ExecutionPlanningError::Plan)?;
    let fail = |why: String| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(why));
    let structure = magnitude_executor::assessment::StructuralCharge::of(definition, resident)
        .map_err(PlanError::from_assessment).map_err(ExecutionPlanningError::Plan)?;
    let charge = structure.charge_at_context_with_pricing(
        definition, definition.decoder.context_limit, resident, dev.graph_cost,
    ).map_err(PlanError::from_assessment).map_err(ExecutionPlanningError::Plan)?;
    charge.device_overhead_bytes(&dev.reading.topology, &dev.info)
        .map_err(|e| fail(e.to_string()))
}

/// Derive the single-owner streamed `ExpertBank` floor VRAM charge and banked
/// device runtime/workspace/graph overhead from [`ExecutionPlanDraft::floor_forms`]
/// (matching `assessment.rs` without running a slow unsliced `plan_banked`
/// search or failing on single-GPU VRAM shortage).
fn streamed_bank_floor_and_overhead(
    definition: &magnitude_family_contracts::ModelDefinition,
    resident: &magnitude_executor::ExecutionPlanDraft,
    dev: &SelectedDevice,
    rank: usize,
) -> Result<(u64, u64), ExecutionPlanningError> {
    let forms = resident
        .floor_forms(definition, None, |draft| {
            magnitude_executor::assessment::StructuralCharge::of(definition, draft)
                .map(|structure| (structure, ()))
                .map_err(PlanError::from_assessment)
        })
        .map_err(ExecutionPlanningError::Plan)?;
    let bank_form = forms.bank().ok_or_else(|| ExecutionPlanningError::Plan(
        PlanError::Unavailable(format!("rank {rank} admits only resident experts")),
    ))?;
    bank_form.minimum_floor_and_overhead(
        definition,
        definition.decoder.context_limit,
        &dev.reading.topology,
        &dev.info,
        dev.graph_cost,
    ).ok_or_else(|| ExecutionPlanningError::Plan(PlanError::Unavailable(
        format!("rank {rank} has no streamed bank floor and overhead"),
    )))
}

/// Plan unified `P >= 1` execution through `PlacementSolver` → `MeshShardPlan`
/// → `MeshBudget` → [`plan_execution`] for a single active rank.
///
/// Uses live device headroom (`MemoryBudget::of_selected_live`), deducts
/// per-rank runtime/workspace/graph overhead identically to static assessment
/// via [`build_placement_input`], and attaches per-rank `elastic_bank_reserve_bytes`.
///
/// When `selected.len() == 1`, `PlacementPlan::is_single_device()` is `true`
/// and this delegates directly to [`plan_execution`] with zero multi-device
/// overhead.
pub fn plan_mesh_execution<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: Vec<SelectedDevice>,
    group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    target_kv_budget_bytes: u64,
) -> Result<MeshExecutionPlan<C>, ExecutionPlanningError> {
    plan_mesh_execution_with(
        manifest, selected, group_links, target_kv_budget_bytes,
        |plan, link, payloads| {
            let shards = crate::execution::project_mesh_shards(manifest, plan)?;
            Ok((shards, (), payloads.map(|bytes| link.seconds(bytes))))
        },
    ).map(|(plan, _)| plan)
}

/// The actual decoder materializes hidden partials as F32 even when its
/// terminal activation is BF16/F16. Both planning and issue use these widths.
pub(crate) fn decoder_payloads(input: &magnitude_cost_model::PlacementInput) -> [u64; 2] {
    [1, input.workload.prefill_rows.max(1)].map(|rows| {
        rows.checked_mul(input.model.hidden).and_then(|n| n.checked_mul(4))
            .expect("decoder hidden payload exceeds the address space")
    })
}

pub(crate) fn decoder_exchange_times(
    shards: &magnitude_executor::MeshShardPlan,
    definition: &magnitude_family_contracts::ModelDefinition,
    times: [f64; 2],
) -> Result<magnitude_cost_model::placement::ExchangeTimes, String> {
    let sites = shards.decoder_sum_count(definition)? as f64;
    Ok(magnitude_cost_model::placement::ExchangeTimes {
        decode_seconds: sites * times[0],
        prefill_seconds: sites * times[1],
    })
}

/// Preview only has headers. Live calls (`execution::select_mesh_placement`)
/// retain the formed rank drafts and the same opened communicator that
/// supplied the two workload prices.
pub(crate) fn plan_mesh_execution_with<C: HeldCharge, T>(
    manifest: &ExecutionManifest,
    selected: Vec<SelectedDevice>,
    group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    target_kv_budget_bytes: u64,
    project: impl FnMut(
        &magnitude_cost_model::PlacementPlan,
        &magnitude_cost_model::LinkCurve,
        [u64; 2],
    ) -> Result<(magnitude_executor::MeshShardPlan, T, [f64; 2]), String>,
) -> Result<(MeshExecutionPlan<C>, Option<T>), ExecutionPlanningError> {
    compare_mesh(
        manifest,
        selected,
        group_links,
        target_kv_budget_bytes,
        project,
    )?
    .resolve()
}

/// Singleton measurement requests and mesh ordering obligations can
/// coexist. Keep both until the caller needs the next actionable error.
enum MeshDecision<T> {
    Ready(T),
    Unresolved {
        obligations: Vec<magnitude_cost_model::PlacementObligation>,
        pending: Option<magnitude_executor::assessment::PendingPrices>,
    },
}

impl<T> MeshDecision<T> {
    fn resolve(self) -> Result<T, ExecutionPlanningError> {
        match self {
            Self::Ready(value) => Ok(value),
            Self::Unresolved { pending: Some(prices), .. } => {
                Err(ExecutionPlanningError::Plan(PlanError::Pending(prices)))
            }
            Self::Unresolved { obligations, pending: None } => Err(ExecutionPlanningError::Placement(
                magnitude_cost_model::PlacementError::Unresolved { obligations },
            )),
        }
    }
}

fn compare_mesh<C: HeldCharge, T>(
    manifest: &ExecutionManifest,
    selected: Vec<SelectedDevice>,
    mut group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    target_kv_budget_bytes: u64,
    mut project: impl FnMut(
        &magnitude_cost_model::PlacementPlan,
        &magnitude_cost_model::LinkCurve,
        [u64; 2],
    ) -> Result<(magnitude_executor::MeshShardPlan, T, [f64; 2]), String>,
) -> Result<MeshDecision<(MeshExecutionPlan<C>, Option<T>)>, ExecutionPlanningError> {
    if selected.is_empty() {
        return Err(ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
            "mesh execution requires at least one selected device".into(),
        )));
    }
    // The decoder owns the exact feature gate, including replicated mixers.
    if sharded_mesh_unsupported_output_form(&manifest.definition).is_some() {
        group_links.clear();
    }
    let per_rank_budgets: Vec<MemoryBudget> = selected
        .iter()
        .map(MemoryBudget::of_selected_live)
        .collect::<Result<_, _>>()
        .map_err(ExecutionPlanningError::Plan)?;
    let initial_budget = magnitude_executor::MeshBudget::from_budgets(per_rank_budgets.clone())
        .map_err(ExecutionPlanningError::Plan)?;

    let residents = selected.iter()
        .map(|device| plan_resident(manifest, device))
        .collect::<Result<Vec<_>, _>>()?;
    let per_rank_overhead = selected.iter().zip(&residents)
        .map(|(dev, resident)| device_overhead_for_resident(&manifest.definition, resident, dev))
        .collect::<Result<Vec<_>, _>>()?;
    // The placement input removes ranks whose mandatory overhead already
    // consumes their allocation. They cannot constrain a surviving rank's
    // geometry, including its capacity-dependent history layout.
    let funded = |rank: usize| initial_budget.devices[rank].available > per_rank_overhead[rank];
    let primary = (0..selected.len()).find(|&r| funded(r)).ok_or_else(|| {
        ExecutionPlanningError::Placement(magnitude_cost_model::PlacementError::Infeasible {
            model_weight_bytes: model_geometry_from_load(&manifest.definition, residents[0].load()).resident_weight_bytes(),
            target_kv_budget_bytes,
            candidates_evaluated: selected.len() + group_links.len(),
        })
    })?;
    let primary_resident = &residents[primary];
    let mut model = model_geometry_from_load(&manifest.definition, primary_resident.load());
    // PlacementInput carries a single geometry. It may represent a set
    // of ranks only if each rank actually agrees on that geometry.
    let (drafter_admitted, _) = crate::execution::admitted_sharded_drafter_method(manifest);
    let state = requested_state(manifest, &selected[primary], primary_resident)?;
    for (rank, (device, resident)) in selected.iter().zip(&residents).enumerate() {
        if rank == primary || !funded(rank) { continue; }
        if model_geometry_from_load(&manifest.definition, resident.load()) != model
            || ((drafter_admitted || !group_links.is_empty()) && requested_state(manifest, device, resident)? != state)
        {
            return Err(ExecutionPlanningError::Plan(PlanError::Unavailable(format!(
                "rank {rank} requires different weight, history or head geometry"
            ))));
        }
    }
    if selected.len() >= 2 && !drafter_admitted {
        model.rank0_full_lm_head = false;
    }
    let head_kv_bytes = if drafter_admitted {
        state.2.min(target_kv_budget_bytes)
    } else {
        0
    };
    let shardable_kv_budget_bytes = target_kv_budget_bytes.saturating_sub(head_kv_bytes);
    model.rank0_unsharded_kv_bytes = head_kv_bytes;

    // Authoritative residency attestation:
    // - `PlanForm::Whole` forbids streaming (`allow_streamed_experts = false`).
    // - `PlanForm::Streamed` forces streaming (`streamed_experts = true`),
    //   propagating `PlanError::Pending` from stored measurements.
    // - `PlanForm::None` on streaming-capable devices enables streamed MoE
    //   admission (`allow_streamed_experts = true`) alongside resident
    //   `ExpertOwned` competition so multi-GPU planning is monotone with `P = 1`
    //   whenever routed experts exceed aggregate VRAM (while still preferring
    //   resident `ExpertOwned` whenever it fits and wins on price).
    // - When `weight_bound` is set without `PlanForm::Streamed`, exclude
    //   resident-only `ExpertOwned` only if unsliced weights exceed `weight_bound`
    //   AND per-rank sliced resident EP also fails to fit within per-rank weight
    //   budgets.
    // - Always derive exact `min_streamed_bank_bytes` and banked overhead from
    //   single-owner `ExecutionPlanDraft::floor_forms` (matching `assessment.rs`)
    //   so `solve_attention` and the feasibility gate see the true 63-layer
    //   streamed floor without running slow unsliced `plan_banked` probes.
    let forced_whole = matches!(manifest.plan_form, Some(PlanForm::Whole));
    let forced_streamed = matches!(manifest.plan_form, Some(PlanForm::Streamed));
    let mut min_streamed_bank_bytes: Option<u64> = None;
    let mut per_rank_banked_overhead = per_rank_overhead.clone();
    let mut streamed_overhead_delta: u64 = 0;
    if model.moe.is_routed() {
        let supports_streaming = !forced_whole
            && selected.iter().all(|dev| {
                magnitude_executor::device_supports_streamed_experts(dev, &manifest.definition)
            });
        let mut streamed_experts = forced_streamed;
        if forced_streamed || manifest.model.weight_bound.is_some() {
            if let Some(kernels) = manifest.kernel_cache.as_deref() {
                for dev in &selected {
                    if let Measurements::Pending(pending) = crate::assessment::stored_measurements(
                        &dev.reading.topology,
                        &dev.info,
                        kernels,
                        manifest.store(),
                    ) {
                        return Err(ExecutionPlanningError::Plan(PlanError::Pending(pending)));
                    }
                }
            }
            if !forced_streamed {
                if let Some(bound) = manifest.model.weight_bound {
                    let resident = primary_resident;
                    let unsliced_exceeds_bound = resident
                        .load()
                        .weight_bytes()
                        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e.to_string())))? > bound.bytes();
                    if unsliced_exceeds_bound
                        && !resident_ep_fits_per_rank(
                            &model,
                            resident.load(),
                            Some(bound),
                            &per_rank_budgets,
                        )
                    {
                        streamed_experts = true;
                    }
                }
            }
        }
        if selected.len() >= 2 && (supports_streaming || forced_streamed) {
            for (idx, (dev, resident)) in selected.iter().zip(&residents).enumerate() {
                if !funded(idx) { continue; }
                let (floor_b, banked_oh) = streamed_bank_floor_and_overhead(
                    &manifest.definition, resident, dev, idx,
                )?;
                min_streamed_bank_bytes = Some(
                    min_streamed_bank_bytes.map_or(floor_b, |prev| prev.max(floor_b)),
                );
                per_rank_banked_overhead[idx] = banked_oh.max(per_rank_overhead[idx]);
                streamed_overhead_delta = streamed_overhead_delta
                    .max(banked_oh.saturating_sub(per_rank_overhead[idx]));
            }
        }
        // A singleton's measured H2D rate cannot price an unknown mesh
        // route or an arbitrary peer. Keep the obligation for those cases.
        let measured_transfer_bw = if selected.len() == 1 {
            manifest.kernel_cache.as_deref().and_then(|kernels| {
                let records = magnitude_executor::KernelCache::measurement_records(kernels);
                let (streamed, _) = magnitude_executor::assessment::StreamedFigures::stored(
                    &selected[0].reading.topology,
                    &selected[0].info,
                    manifest.store(),
                    &records,
                );
                let slope = streamed.measured()?.transfer?.seconds_per_byte();
                (slope.is_finite() && slope > 0.0).then(|| 1.0 / slope)
            })
        } else {
            None
        };
        if let Some(moe) = model.moe.as_mut() {
            moe.residency = match (streamed_experts, supports_streaming) {
                (true, _) => magnitude_cost_model::MoeResidencyMode::StreamedOnly,
                (false, true) => magnitude_cost_model::MoeResidencyMode::ResidentOrStreamed,
                (false, false) => magnitude_cost_model::MoeResidencyMode::ResidentOnly,
            };
            if let Some(bw) = measured_transfer_bw {
                moe.streamed_transfer = magnitude_cost_model::StreamedTransferRate::measured(bw);
            }
            if !streamed_experts {
                moe.streamed_overhead_delta_bytes = streamed_overhead_delta;
            }
        }
    }
    let placement_overhead = if model
        .moe
        .as_ref()
        .is_some_and(magnitude_cost_model::MoeGeometry::is_bank_streamed)
    {
        &per_rank_banked_overhead
    } else {
        &per_rank_overhead
    };
    let per_device_costs: Vec<Option<std::sync::Arc<magnitude_executor::assessment::ExecutorCosts>>> =
        selected
            .iter()
            .map(|dev| {
                manifest.kernel_cache.as_deref().and_then(|kernels| {
                    match crate::assessment::stored_measurements(
                        &dev.reading.topology,
                        &dev.info,
                        kernels,
                        manifest.store(),
                    ) {
                        Measurements::Measured { costs, .. } => Some(costs),
                        _ => None,
                    }
                })
            })
            .collect();
    let per_rank_cost_refs: Vec<Option<&magnitude_executor::assessment::ExecutorCosts>> =
        per_device_costs.iter().map(|c| c.as_deref()).collect();
    let input = build_placement_input(PlacementInputParams {
        selected: &selected,
        budget: &initial_budget,
        per_rank_overhead: placement_overhead,
        per_rank_costs: &per_rank_cost_refs,
        group_links,
        model,
        target_kv_budget_bytes: shardable_kv_budget_bytes,
        prefill_tokens: manifest.service.prefill_tokens() as u64,
        min_streamed_bank_bytes,
    });
    let mut first_error = None;
    let mut singleton_drafts = std::collections::BTreeMap::new();
    let payloads = decoder_payloads(&input);
    let project_plan = |plan: &magnitude_cost_model::PlacementPlan| {
        if magnitude_executor::mesh::unsupported_decoder_fold(&manifest.definition, plan).is_some() {
            return Ok(None);
        }
        let rank = plan.rank0_device();
        let unresolved = |reason| magnitude_cost_model::PlacementObligation::Projection {
            devices: plan.active_devices.clone(),
            reason,
        };
        let projected = if plan.is_single_device() {
            let draft = singleton_drafts.entry(rank)
                .or_insert_with(|| plan_execution::<C>(manifest, &selected[rank]));
            let draft = match draft {
                Ok(draft) => draft,
                Err(error @ ExecutionPlanningError::Plan(
                    PlanError::Resource(_) | PlanError::WeightBound { .. }
                    | PlanError::Unsupported(_) | PlanError::UnsupportedOperator { .. }
                    | PlanError::Unstreamed(_)
                )) => {
                    first_error.get_or_insert_with(|| error.clone());
                    return Ok(None);
                }
                Err(error) => return Err(unresolved(error.to_string())),
            };
            if draft.draft().load().expert_bank().is_some_and(|b| !b.whole()) != plan.is_streamed_experts() {
                return Ok(None);
            }
            crate::execution::project_mesh_shards(manifest, plan)
                .map(|shards| (shards, None, None))
        } else {
            let link = &input.group_links[&plan.active_devices];
            project(plan, link, payloads).and_then(|(shards, witness, times)| {
                let exchange = decoder_exchange_times(&shards, &manifest.definition, times)?;
                Ok((shards, Some(witness), Some(exchange)))
            })
        };
        projected.map(|(shards, witness, times)| Some(((shards, witness), times)))
            .map_err(unresolved)
    };
    let choice = magnitude_cost_model::placement::select_placement(&input, project_plan);
    let choice = match choice {
        Ok(choice) => choice,
        Err(err @ magnitude_cost_model::PlacementError::Infeasible { .. }) => {
            return Err(first_error.unwrap_or(ExecutionPlanningError::Placement(err)));
        }
        Err(magnitude_cost_model::PlacementError::Unresolved { obligations }) => {
            // Keep the actionable measurements, including across repeated
            // projections of a rank at the two workload endpoints.
            let mut outstanding = magnitude_executor::assessment::Outstanding::default();
            for result in singleton_drafts.values() {
                if let Err(ExecutionPlanningError::Plan(PlanError::Pending(pending))) = result {
                    let requests = pending.outstanding();
                    for (out, required) in [
                        (&mut outstanding.standing, &requests.standing),
                        (&mut outstanding.loads, &requests.loads),
                    ] {
                        for request in required {
                            if !out.contains(request) {
                                out.push(request.clone());
                            }
                        }
                    }
                }
            }
            return Ok(MeshDecision::Unresolved {
                obligations,
                pending: magnitude_executor::assessment::PendingPrices::new(outstanding),
            });
        }
    };
    let placement = choice.plan;
    let primary_draft = placement.is_single_device().then(|| {
        singleton_drafts.remove(&placement.rank0_device()).and_then(Result::ok)
            .expect("admitted singleton owns its charged draft")
    });
    let (shards, witness) = choice.projection;
    drop(singleton_drafts);
    let ordered_devices: Vec<SelectedDevice> = placement
        .active_devices
        .iter()
        .map(|&idx| selected[idx].clone())
        .collect();
    let ordered_budgets: Vec<MemoryBudget> = placement
        .active_devices
        .iter()
        .map(|&idx| per_rank_budgets[idx].clone())
        .collect();
    let final_overhead = if placement.is_streamed_experts() {
        &per_rank_banked_overhead
    } else {
        &per_rank_overhead
    };
    let ordered_overheads: Vec<u64> = placement
        .active_devices
        .iter()
        .map(|&idx| final_overhead[idx])
        .collect();
    let effective_min_streamed_bank_bytes = if placement.is_streamed_experts() {
        min_streamed_bank_bytes.unwrap_or_else(|| {
            input.model.moe.as_ref().map_or(0, |moe| {
                moe.min_streamed_bank.floor_bytes(
                    moe.selected_experts,
                    moe.routed_experts,
                    moe.expert_bytes,
                )
            })
        })
    } else {
        0
    };
    let budget = magnitude_executor::MeshBudget::from_budgets(ordered_budgets)
        .map_err(ExecutionPlanningError::Plan)?;

    Ok(MeshDecision::Ready((MeshExecutionPlan {
        obligations: choice.obligations,
        devices: ordered_devices,
        budget,
        placement,
        shards,
        per_rank_overhead_bytes: ordered_overheads,
        min_streamed_bank_bytes: effective_min_streamed_bank_bytes,
        primary_draft,
    }, witness)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_state::KvCodec;

    fn model(exported_logits_rows: usize) -> ResolvedModelPolicy {
        ResolvedModelPolicy {
            draft_policy: None,
            method: ResolvedMethod::Plain,
            kv_codec: KvCodec::AffineK8V4,
            lookahead: false,
            exported_logits_rows,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        }
    }

    fn service(prefill_tokens: usize, decode_tokens: usize) -> ServiceLimits {
        ServiceLimits {
            prefill: PrefillAllowance::Explicit(prefill_tokens),
            decode_tokens,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        }
    }

    #[test]
    fn prefill_budget_admits_more_request_slots_than_decode_budget() {
        let limits =
            resource_limits(&service(64, 16), &model(0), 0, seismic::BackendName::Metal).unwrap();
        assert_eq!(limits.max_launch_rows, 64);
        assert_eq!(limits.max_launch_slots, 64);
    }

    #[test]
    fn the_selection_bound_is_the_decode_allowance() {
        let limits =
            resource_limits(&service(512, 32), &model(0), 0, seismic::BackendName::Metal).unwrap();
        assert_eq!(limits.max_selected_rows, 32);
        assert_eq!(limits.max_drafting_slots, 32);
        assert_eq!(limits.exported_logits_rows, 0);
    }

    #[test]
    fn logits_export_is_bounded_by_the_launch() {
        let limits = resource_limits(
            &service(512, 32),
            &model(512),
            0,
            seismic::BackendName::Metal,
        )
        .unwrap();
        assert_eq!(limits.exported_logits_rows, 512);
        assert_eq!(
            resource_limits(
                &service(512, 32),
                &model(513),
                0,
                seismic::BackendName::Metal
            ),
            Err(ExecutionPlanningError::LogitsRows {
                required: 513,
                admitted: 512,
            })
        );
    }

    #[test]
    fn synchronous_cpu_launches_queue_no_lookahead() {
        let model = ResolvedModelPolicy {
            lookahead: true,
            ..model(0)
        };
        for (backend, expected) in [
            (seismic::BackendName::Cpu, false),
            (seismic::BackendName::Metal, true),
            (seismic::BackendName::Cuda, true),
            (seismic::BackendName::Vulkan, true),
        ] {
            assert_eq!(
                resource_limits(&service(512, 32), &model, 0, backend)
                    .unwrap()
                    .lookahead,
                expected,
                "{backend:?}"
            );
        }
    }

    #[test]
    fn large_prefill_classes_admitted_on_cuda_and_metal() {
        for rows in [1024usize, 2048, 4096] {
            let service = service(rows, 32);
            for backend in [seismic::BackendName::Cuda, seismic::BackendName::Metal] {
                assert_eq!(
                    resource_limits(&service, &model(0), 0, backend)
                        .unwrap()
                        .max_launch_rows,
                    rows,
                    "{backend:?} at {rows}"
                );
            }
            for backend in [seismic::BackendName::Cpu, seismic::BackendName::Vulkan] {
                assert_eq!(
                    resource_limits(&service, &model(0), 0, backend),
                    Err(ExecutionPlanningError::LaunchRows {
                        required: rows,
                        admitted: 512,
                    }),
                    "{backend:?} at {rows}"
                );
            }
        }
    }

    #[test]
    fn explicit_prefill_allowance_survives_the_decode_floor_and_backend_defaults() {
        for backend in [
            seismic::BackendName::Cpu,
            seismic::BackendName::Metal,
            seismic::BackendName::Cuda,
            seismic::BackendName::Vulkan,
        ] {
            for rows in [8, 256, 512] {
                let limits = resource_limits(&service(rows, 32), &model(0), 0, backend).unwrap();
                assert_eq!(limits.max_launch_rows, rows.max(32), "{backend:?}");
                assert_eq!(limits.max_prefill_rows, rows, "{backend:?}");
                assert_eq!(limits.max_selected_rows, 32, "{backend:?}");
            }
        }
    }

    #[test]
    fn streamed_prefill_cost_improves_only_with_strict_prefill_gain_and_no_decode_loss() {
        let base_cost = magnitude_executor::StreamedPrefillCosts {
            decode_step_s: 0.012,
            prefill_prompt_s: 1.74,
            non_routed_prompt_s: 1.10,
            routed_prompt_s: 0.64,
            held_pass: 8,
        };
        // Strict upgrade: faster prefill, decode equal or better.
        assert!(streamed_prefill_cost_improves(
            base_cost,
            magnitude_executor::StreamedPrefillCosts {
                decode_step_s: 0.012,
                prefill_prompt_s: 1.58,
                non_routed_prompt_s: 0.98,
                routed_prompt_s: 0.60,
                held_pass: 4,
            },
        ));
        // Even a small modeled decode increase -> retain baseline (EP4).
        assert!(!streamed_prefill_cost_improves(
            base_cost,
            magnitude_executor::StreamedPrefillCosts {
                decode_step_s: 0.01202,
                prefill_prompt_s: 1.58,
                non_routed_prompt_s: 0.98,
                routed_prompt_s: 0.60,
                held_pass: 4,
            },
        ));
        assert!(!streamed_prefill_cost_improves(
            base_cost,
            magnitude_executor::StreamedPrefillCosts {
                decode_step_s: base_cost.decode_step_s * 1.05,
                prefill_prompt_s: 1.58,
                non_routed_prompt_s: 0.98,
                routed_prompt_s: 0.60,
                held_pass: 4,
            },
        ));
        // Prefill does not improve -> retain baseline.
        assert!(!streamed_prefill_cost_improves(
            base_cost,
            magnitude_executor::StreamedPrefillCosts {
                decode_step_s: 0.012,
                prefill_prompt_s: 1.74,
                non_routed_prompt_s: 1.10,
                routed_prompt_s: 0.64,
                held_pass: 4,
            },
        ));
        // Unknown / non-finite cost -> retain baseline.
        assert!(!streamed_prefill_cost_improves(
            base_cost,
            magnitude_executor::StreamedPrefillCosts {
                decode_step_s: f64::NAN,
                prefill_prompt_s: 1.50,
                non_routed_prompt_s: 0.90,
                routed_prompt_s: 0.60,
                held_pass: 4,
            },
        ));
    }

    // An independent oracle. Each metric has a minimum. Exactly one
    // common owner of both minima must exist for Auto to move.
    fn unique_prefill_minimum(
        priced: &[(usize, magnitude_executor::StreamedPrefillCosts)],
    ) -> Option<usize> {
        let prefill = priced.iter().map(|(_, p)| p.prefill_prompt_s).reduce(f64::min)?;
        let decode = priced.iter().map(|(_, p)| p.decode_step_s).reduce(f64::min)?;
        let mut both = priced.iter()
            .filter(|(_, p)| p.prefill_prompt_s == prefill && p.decode_step_s == decode);
        let &(rows, _) = both.next()?;
        both.next().is_none().then_some(rows)
    }

    #[test]
    fn auto_prefill_requires_one_owner_of_both_minima_in_every_order() {
        // Three ordered classes, both costs ranging from 1 to 4. Against a
        // baseline of (3, 3), this includes ties, crossed optima, all rejected,
        // and dominated duplicates below a unique optimum.
        let quote = |decode, prompt| magnitude_executor::StreamedPrefillCosts {
            decode_step_s: decode,
            prefill_prompt_s: prompt,
            non_routed_prompt_s: prompt / 2.0,
            routed_prompt_s: prompt / 2.0,
            held_pass: 1,
        };
        let baseline = quote(3.0, 3.0);
        for mut word in 0..4096 {
            let prices = [576, 640, 704].map(|rows| {
                let cost = quote(f64::from(word % 4 + 1), f64::from(word / 4 % 4 + 1));
                word /= 16;
                (rows, cost)
            });
            let admissible: Vec<_> = prices.iter().copied()
                .filter(|(_, p)| p.decode_step_s <= 3.0 && p.prefill_prompt_s < 3.0)
                .collect();
            let upgrades: Vec<_> = prices.into_iter()
                .filter(|(_, p)| streamed_prefill_cost_improves(baseline, *p))
                .collect();
            let choice = dominant_prefill_upgrade(&upgrades).map(|i| upgrades[i].0);
            assert_eq!(choice, unique_prefill_minimum(&admissible), "{prices:?}");
        }
    }

    /// Plan against an offline CUDA topology with synthetic service rates.
    #[test]
    fn plan_banked_streamed_prefill_prices_fitting_and_costlier_candidates() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, MemoryBudget, PlanForm,
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        let mut definition = magnitude_executor::fixtures::qwen4exp_fixture_definition_of(1, 128);
        definition.decoder.context_limit = 4096;
        let model = crate::options::ModelPolicy::default()
            .resolve(&definition)
            .unwrap();
        let package = magnitude_executor::fixtures::streamed_experts_manifest(&definition);
        let (_, mut ranks) = two_gpu_selected_with_low_gpu0(false);
        let selected = ranks.pop().unwrap();
        let manifest = ExecutionManifest::new(
            package,
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(selected.info.selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let meas_costs = magnitude_executor::assessment::synthetic::costs();
        let streamed_figures = magnitude_executor::assessment::StreamedFigures {
                read: magnitude_cost_model::ReadLine::new(1e-5, 1.0 / 5e9).unwrap(),
                memory: Some(1.0 / 60e9),
                site: None,
                convert: Some(0.0),
                transfer: Some(magnitude_cost_model::ReadLine::new(5e-6, 1.0 / 50e9).unwrap()),
                routed_zerocopy: Some(1.0 / 45e9),
                sm_pull_bulk: None,
                transfer_stall_share: Some(0.05),
                tier_copy: None,
        };
        let samples = |_: &ExecutionPlanDraft| {
            Priced::Measured(magnitude_executor::assessment::synthetic::plan_prices_with_figures(
                meas_costs.clone(), streamed_figures.clone(),
            ))
        };
        // Use explicit requests as independent witnesses for Auto. The selected
        // width depends on the measured backend and the workspace it can fund.
        let explicit = |rows, budget: &MemoryBudget| {
            let mut request = manifest.clone();
            request.service.prefill = PrefillAllowance::Explicit(rows);
            let resident = plan_resident(&request, &selected)?;
            let prices = samples(&resident);
            let (draft, form) = plan_banked_with_prices::<AssessmentMemoryCharge>(
                &request,
                &selected,
                resident,
                Some(PlanForm::Streamed),
                budget,
                &samples,
            )?;
            assert_eq!(form, PlanForm::Streamed);
            let admitted = draft.draft().policy().limits().max_prefill_rows;
            // This discrete GPU has a separate host tier. Enumerate the
            // classes whose worst-case distinct routes land at the device
            // floor, even after the elastic bank shrinks.
            let bank = draft.draft().load().expert_bank().unwrap();
            let expected = magnitude_batching::row_classes(rows).into_iter()
                .filter(|&width| bank.layers().iter().all(|layer| {
                    let distinct = layer.experts.min(width as u64 * layer.selected);
                    distinct <= bank.least_records(layer.group)
                }))
                .max().unwrap();
            assert_eq!(admitted, expected);
            let held = draft.charge().held_pass.get() as u64;
            assert!(held > 0 && held <= draft.draft().load().expert_bank().unwrap().places);
            let Priced::Measured(prices) = prices else {
                panic!("expected measured prices")
            };
            let costs = prices
                .streamed_prefill_costs(draft.draft(), &request.definition, held)
                .map_err(ExecutionPlanningError::Plan)?;
            let Priced::Measured(costs) = costs else {
                panic!("expected measured costs")
            };
            assert_eq!(costs.held_pass, held);
            assert!((costs.prefill_prompt_s - (costs.non_routed_prompt_s + costs.routed_prompt_s)).abs() < 1e-12);
            Ok::<_, ExecutionPlanningError>((draft, costs))
        };
        let generous = MemoryBudget::fixed(16 << 30, None);
        let (base_fit, _) = explicit(512, &generous).unwrap();
        let base_fit_held_pass = base_fit.charge().held_pass.get() as u64;
        let base_required = (16u64 << 30)
            .checked_sub(generous.room(base_fit.draft(), base_fit.charge()).unwrap())
            .unwrap();
        let tight = MemoryBudget::fixed(base_required, None);
        for (fitting, budget) in [(true, &generous), (false, &tight)] {
            let (_, base) = explicit(512, budget).unwrap();
            let mut improving = Vec::new();
            for rows in magnitude_batching::row_classes(MAX_CLASS_ROWS) {
                if rows <= 512 || rows > manifest.definition.decoder.context_limit as usize {
                    continue;
                }
                match explicit(rows, budget) {
                    Ok((draft, price))
                        if draft.draft().policy().limits().max_prefill_rows > 512
                            && price.prefill_prompt_s < base.prefill_prompt_s
                            && price.decode_step_s <= base.decode_step_s =>
                    {
                        improving.push((draft.draft().policy().limits().max_prefill_rows, price))
                    }
                    Ok(_) | Err(ExecutionPlanningError::Plan(PlanError::Resource(_))) => {}
                    Err(error) => panic!("explicit {rows} rows failed: {error:?}"),
                }
            }
            let expected = unique_prefill_minimum(&improving).unwrap_or(512);
            let (chosen, form) = plan_banked_with_prices::<AssessmentMemoryCharge>(
                &manifest,
                &selected,
                plan_resident(&manifest, &selected).unwrap(),
                Some(PlanForm::Streamed),
                budget,
                &samples,
            )
            .unwrap();
            assert_eq!(form, PlanForm::Streamed);
            assert_eq!(chosen.draft().policy().limits().max_prefill_rows, expected);
            if fitting {
                assert!(expected > 512, "fixture must exercise a priced promotion");
            }
        }

        // Inconsistent residual witness: when whole-resident prefill is
        //    smaller than resident routed compute (negative residual),
        //    streamed_prefill_costs must return Unavailable (never mask to 0.0)
        //    and promote_prefill must retain the 512-row baseline.
        let inconsistent_prices = magnitude_executor::PlanPrices::new(
            meas_costs.clone(),
            streamed_figures.clone(),
            Box::new(move |_, _| {
                Ok(Box::new(move |_, _| {
                    Ok(magnitude_cost_model::FormSeconds {
                        resident: 1e-9,
                        streamed: 0.01,
                    })
                }))
            }),
        );
        let res = inconsistent_prices
            .streamed_prefill_costs(base_fit.draft(), &manifest.definition, base_fit_held_pass)
            .unwrap();
        assert!(
            matches!(res, Priced::Unavailable(_)),
            "negative prefill residual must yield Unavailable, got {res:?}"
        );
        let retained = promote_prefill(
            &manifest,
            &selected,
            &samples,
            &Priced::Measured(inconsistent_prices),
            Some(PlanForm::Streamed),
            base_fit.clone(),
            &generous,
            &|_| Ok(()),
        );
        assert_eq!(
            retained.draft().policy().limits().max_prefill_rows,
            512,
            "inconsistent base prices must retain 512"
        );
    }

    /// `plan_banked` honors an already-decided `PlanForm`: `Some(PlanForm::Whole)`
    /// refuses with `PlanError::Resource` when the live budget cannot hold the
    /// whole model instead of silently toggling to streamed, and
    /// `Some(PlanForm::Streamed)` stays streamed even when whole would fit.
    #[test]
    fn plan_banked_honors_decided_plan_form_without_toggling() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, MemoryBudget, PlanForm,
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        let definition = magnitude_executor::fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            magnitude_executor::fixtures::tiny_manifest(&definition),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(seismic::BackendName::Cpu),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let catalog = Devices::discover(&[]).unwrap();
        let selected = select_load_device(&catalog, &manifest).unwrap();
        crate::execution::store_fixed_costs(&catalog.topology(), &selected.info, cache.path());
        let resident = plan_resident(&manifest, &selected).unwrap();

        // With generous budget, Whole succeeds and returns PlanForm::Whole.
        let generous = MemoryBudget::fixed(16 << 30, None);
        let (_, form) = plan_banked::<AssessmentMemoryCharge>(
            &manifest,
            &selected,
            resident.clone(),
            Some(PlanForm::Whole),
            &generous,
        )
        .unwrap();
        assert_eq!(form, PlanForm::Whole);

        // With a tiny live budget, Whole fails immediately with PlanError::Resource.
        let tight = MemoryBudget::fixed(1024, None);
        let err = plan_banked::<AssessmentMemoryCharge>(
            &manifest,
            &selected,
            resident,
            Some(PlanForm::Whole),
            &tight,
        )
        .err()
        .expect("PlanForm::Whole must fail when tight budget cannot hold it");
        assert!(
            matches!(err, ExecutionPlanningError::Plan(PlanError::Resource(ref c)) if c.available == 1024 && c.required > 1024),
            "expected PlanError::Resource with available=1024, got {err:?}"
        );
    }

    #[test]
    fn plan_mesh_execution_p1_matches_single_device_with_zero_overhead() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath,
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        let definition = magnitude_executor::fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            magnitude_executor::fixtures::tiny_manifest(&definition),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(seismic::BackendName::Cpu),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let catalog = Devices::discover(&[]).unwrap();
        let selected = select_mesh_devices(&catalog, &manifest).unwrap();
        assert_eq!(selected.len(), 1);
        crate::execution::store_fixed_costs(&catalog.topology(), &selected[0].info, cache.path());
        let mesh = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected,
            std::collections::BTreeMap::new(),
            0,
        )
        .unwrap();
        assert!(mesh.placement.is_single_device());
        assert!(mesh.shards.is_single());
        assert!(mesh.budget.is_single());
        assert!(mesh.primary_draft.is_some());
        mesh.shards.verify_prefill_decode_coverage(512, 1).unwrap();
    }

    #[test]
    fn model_geometry_uses_actual_package_weight_bytes_not_hardcoded_q4k() {
        let definition = magnitude_executor::fixtures::tiny_definition();
        let mut bf16_pkg = magnitude_executor::fixtures::tiny_manifest(&definition);
        for t in &mut bf16_pkg.target.tensors {
            let elems: u64 = t.shape.iter().copied().product();
            t.nbytes = elems * 2;
        }
        let geom_bf16 = model_geometry_from_manifest(&definition, &bf16_pkg);
        assert!(
            (geom_bf16.weight_bytes_per_elem.get() - 2.0).abs() < 1e-6,
            "expected BF16 package weight_bytes_per_elem == 2.0, got {}",
            geom_bf16.weight_bytes_per_elem.get()
        );

        let mut q8_pkg = bf16_pkg.clone();
        for t in &mut q8_pkg.target.tensors {
            let elems: u64 = t.shape.iter().copied().product();
            t.nbytes = elems;
        }
        let geom_q8 = model_geometry_from_manifest(&definition, &q8_pkg);
        assert!(
            (geom_q8.weight_bytes_per_elem.get() - 1.0).abs() < 1e-6,
            "expected 1-byte/weight package weight_bytes_per_elem == 1.0, got {}",
            geom_q8.weight_bytes_per_elem.get()
        );
        assert!(
            geom_bf16.total_weight_bytes() > geom_q8.total_weight_bytes(),
            "BF16 package must price strictly larger total weight bytes than 1B/weight package"
        );
    }

    /// Regression for Track 6 Bug #2: when `assess_mesh_pooled_fit` builds
    /// `ModelGeometry` from a 1-GPU streamed primary draft (`Holding::Banked`),
    /// `model_geometry_from_load` MUST read `stored_extent_bytes()` (the full
    /// routed expert stack) rather than `storage_bytes()` (which is 0 for banked
    /// weights), so multi-GPU assessment never underestimates MoE weights by >2x.
    #[test]
    fn model_geometry_from_load_includes_full_banked_routed_experts_for_streamed_moe() {
        use magnitude_executor::{
            ExecutionPath, WeightBound,
            fixtures::{qwen4exp_fixture_definition_of, streamed_experts_manifest},
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        let mut definition = qwen4exp_fixture_definition_of(1, 128);
        definition.decoder.context_limit = 4096;
        let pkg = streamed_experts_manifest(&definition);
        let geom_manifest = model_geometry_from_manifest(&definition, &pkg);
        let manifest_expert_bytes = geom_manifest
            .moe
            .as_ref()
            .expect("qwen4exp fixture is MoE")
            .expert_bytes;

        let catalog = Devices::discover(&[]).unwrap();
        let Some((manifest, selected)) = [
            seismic::BackendName::Cuda,
            seismic::BackendName::Metal,
            seismic::BackendName::Vulkan,
        ]
        .into_iter()
        .find_map(|backend| {
            let model = crate::options::ModelPolicy {
                weight_bound: Some(WeightBound::Room(16 << 20)),
                ..crate::options::ModelPolicy::default()
            }
            .resolve(&definition)
            .ok()?;
            let candidate = ExecutionManifest::new(
                pkg.clone(),
                definition.clone(),
                model,
                crate::options::standard_service_limits(),
                ExecutionPath::Native,
                DeviceRequest::Backend(backend),
                Some(cache.path().to_owned()),
                Some(cache.path().to_owned()),
                ReleaseRate::of_machine(None),
            )
            .ok()?;
            let selected = select_mesh_devices(&catalog, &candidate).ok()?;
            selected.into_iter().next().map(|s| (candidate, s))
        }) else {
            return;
        };
        let resident = plan_resident(&manifest, &selected).expect("streamed resident draft");
        if resident.load().expert_bank().is_none() {
            return;
        }
        let geom_load = model_geometry_from_load(&definition, resident.load());
        let load_expert_bytes = geom_load
            .moe
            .as_ref()
            .expect("streamed load geom is MoE")
            .expert_bytes;
        assert!(
            load_expert_bytes * 10 >= manifest_expert_bytes * 9
                && load_expert_bytes * 9 <= manifest_expert_bytes * 10,
            "streamed ModelLoadPlan must price full banked routed experts: load={load_expert_bytes} vs manifest={manifest_expert_bytes}"
        );
    }

    #[test]
    fn device_capability_requires_stored_device_costs() {
        use magnitude_cost_model::DeviceCapability;
        use magnitude_executor::{
            ExecutionPath,
            platform::{DeviceRequest, ReleaseRate},
        };
        let empty_cache = tempfile::tempdir().unwrap();
        let definition = magnitude_executor::fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            magnitude_executor::fixtures::tiny_manifest(&definition),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(seismic::BackendName::Cpu),
            Some(empty_cache.path().to_owned()),
            Some(empty_cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let catalog = Devices::discover(&[]).unwrap();
        let selected = select_mesh_devices(&catalog, &manifest).unwrap();

        let unmeas = device_capability_for(&manifest, &selected[0], 8 << 30);
        assert!(matches!(unmeas, DeviceCapability::Discovery(_)));
        assert!(!unmeas.is_calibrated());
        assert!(unmeas.calibrated().is_none());

        // Once ExecutorCosts are stored, capability must be explicitly Calibrated.
        crate::execution::store_fixed_costs(&catalog.topology(), &selected[0].info, empty_cache.path());
        let meas = device_capability_for(&manifest, &selected[0], 8 << 30);
        assert!(matches!(meas, DeviceCapability::Calibrated(_)));
        assert!(meas.is_calibrated());
        assert!(meas.calibrated().is_some());
    }

    #[test]
    fn aggregate_only_model_plans_cleanly_across_two_devices_without_unsliced_rank0_draft() {
        use magnitude_cost_model::{
            DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry, PlacementInput,
            WorkloadPrior, solve_placement,
        };
        // Model whose full weight footprint (~40 GiB) exceeds a single 24 GiB GPU
        // but fits comfortably in aggregate across 2 x 24 GiB GPUs (~20 GiB/GPU + KV).
        let model = ModelGeometry::dense(8192, 28672, 8, 64, 40, 128_256, 1.0, 256);
        let full_weights = model.total_weight_bytes();
        assert!(full_weights > (24u64 << 30), "model must exceed single 24 GiB GPU");
        assert!(full_weights < (44u64 << 30), "model must fit across two 24 GiB GPUs");

        let gpu = DeviceCapability::measured(1.0e12, 200e12, 24u64 << 30, 10e-6);
        let link = LinkCurve::single_regime(InterconnectKind::PcieP2p, 15e-6, 40e9, 20e-6);
        let mut group_links = std::collections::BTreeMap::new();
        // Only the forward measured key [0, 1] is installed (no unmeasured [1, 0] alias).
        group_links.insert(vec![0, 1], link);
        let plan = solve_placement(&PlacementInput {
            devices: vec![gpu.clone(), gpu],
            group_links,
            model,
            target_kv_budget_bytes: 2u64 << 30,
            workload: WorkloadPrior::request(2048, 1),
        })
        .expect("aggregate-only 2-GPU model must plan cleanly");
        assert_eq!(plan.active_devices, vec![0, 1]);
        assert!(!plan.is_single_device());
    }

    #[test]
    fn admitted_mesh_history_rows_honors_context_limit_above_4096_and_below_512() {
        // Context > 4096 must NOT be artificially capped at prefill_tokens * 8.
        assert_eq!(crate::execution::admitted_mesh_history_rows(8192, None), 8192);
        // Context < 512 must NOT be inflated to 512.
        assert_eq!(crate::execution::admitted_mesh_history_rows(256, None), 256);
        // Explicit KV capacity cap bounds admitted rows cleanly.
        assert_eq!(crate::execution::admitted_mesh_history_rows(8192, Some(6000)), 6000);
    }

    #[test]
    fn explicit_mesh_rejects_cuda_and_vulkan_aliases_of_same_physical_gpu_before_pricing() {
        use magnitude_executor::ExecutionPath;
        let topology = seismic::fixtures::recorded::rtx3090();
        let gpu_uuid = seismic::fixtures::rtx3090_uuid();
        let cuda_sel = seismic::ExecutorSelector::Cuda { uuid: gpu_uuid };
        let vulkan_sel = seismic::ExecutorSelector::Vulkan { uuid: gpu_uuid };

        // Cross-backend alias (CUDA + Vulkan on one RTX 3090) must fail explicitly.
        let err = resolve_explicit_mesh_executors(
            &topology,
            ExecutionPath::Native,
            &[cuda_sel, vulkan_sel],
        )
        .expect_err("CUDA + Vulkan alias of the same physical GPU must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("alias the same physical device"),
            "unexpected error: {msg}"
        );

        // Same-backend duplicate selector must also be rejected.
        let dup_err = resolve_explicit_mesh_executors(
            &topology,
            ExecutionPath::Native,
            &[cuda_sel, cuda_sel],
        )
        .expect_err("duplicate explicit selector must be rejected");
        assert!(
            dup_err.to_string().contains("alias the same physical device"),
            "unexpected error: {dup_err}"
        );
    }

    #[test]
    fn auto_mesh_breaks_equal_name_and_score_ties_by_physical_identity() {
        let uuid_low = [0x10; 16];
        let uuid_high = [0x20; 16];

        let mut forward = seismic::fixtures::rtx3090_host();
        forward.cuda.push(seismic::fixtures::rtx3090_cuda(uuid_low));
        forward.cuda.push(seismic::fixtures::rtx3090_cuda(uuid_high));
        let topo_forward = seismic::fixtures::topology(&forward);

        let mut reversed = seismic::fixtures::rtx3090_host();
        reversed.cuda.push(seismic::fixtures::rtx3090_cuda(uuid_high));
        reversed.cuda.push(seismic::fixtures::rtx3090_cuda(uuid_low));
        let topo_reversed = seismic::fixtures::topology(&reversed);

        let expected = vec![
            seismic::ExecutorSelector::Cuda { uuid: uuid_low },
            seismic::ExecutorSelector::Cuda { uuid: uuid_high },
        ];
        for backend in [None, Some(seismic::BackendName::Cuda)] {
            assert_eq!(
                auto_mesh_selectors(&topo_forward, backend),
                expected,
                "forward discovery order for backend={backend:?}"
            );
        assert_eq!(
            auto_mesh_selectors(&topo_reversed, backend),
            expected,
            "reversed discovery order must tie-break identically for backend={backend:?}"
        );
        }
    }

    #[test]
    fn plan_mesh_execution_propagates_pending_on_streamed_probe_and_honors_plan_form() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, PlanForm, WeightBound,
            fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest},
            platform::{DeviceRequest, ReleaseRate},
        };

        let cache = tempfile::tempdir().unwrap();
        let definition = qwen4exp_fixture_definition();
        let pkg_manifest = streamed_experts_manifest(&definition);
        let model = crate::options::ModelPolicy {
            weight_bound: Some(WeightBound::Room(64 << 20)),
            ..crate::options::ModelPolicy::default()
        }
        .resolve(&definition)
        .unwrap();
        let base = ExecutionManifest::new(
            pkg_manifest,
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(seismic::BackendName::Cpu),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap()
        .with_plan_form(PlanForm::Streamed);
        let catalog = Devices::discover(&[]).unwrap();
        let selected = select_mesh_devices(&catalog, &base).unwrap();

        // With empty kernel cache (Measurements::Pending), the streamed probe in
        // `plan_mesh_execution` must propagate `PlanError::Pending`, not swallow it.
        let err = plan_mesh_execution::<AssessmentMemoryCharge>(
            &base,
            selected,
            std::collections::BTreeMap::new(),
            0,
        )
        .err()
        .expect("plan_mesh_execution must propagate Pending during streamed probe");
        assert!(
            matches!(err, ExecutionPlanningError::Plan(PlanError::Pending(_))),
            "expected PlanError::Pending from streamed probe, got {err:?}"
        );
    }

    // Observe every actually projected mesh before the comparison. The
    // fixtures declare capacity and rates but no routing distribution.
    fn routed_offers(
        manifest: &ExecutionManifest,
        selected: Vec<SelectedDevice>,
        link: magnitude_cost_model::LinkCurve,
        kv_bytes: u64,
    ) -> Vec<magnitude_cost_model::PlacementPlan> {
        use magnitude_cost_model::PlacementObligation;
        let ranks: Vec<_> = (0..selected.len()).collect();
        let mut offers = Vec::new();
        let result = compare_mesh::<magnitude_executor::AssessmentMemoryCharge, _>(
            manifest,
            selected,
            std::collections::BTreeMap::from([(ranks.clone(), link)]),
            kv_bytes,
            |plan, link, payloads| {
                assert_eq!(plan.active_devices, ranks);
                let shards = crate::execution::project_mesh_shards(manifest, plan).unwrap();
                shards.verify_prefill_decode_coverage(512, 1).unwrap();
                offers.push(plan.clone());
                Ok((shards, (), payloads.map(|bytes| link.seconds(bytes))))
            },
        );
        let decision = result.unwrap_or_else(|error| panic!("routed projection failed: {error:?}"));
        let obligations = match &decision {
            MeshDecision::Ready((plan, _)) => {
                assert_eq!(offers.len(), 1);
                assert_eq!(plan.placement.active_devices, ranks);
                assert!(plan.placement.break_even.compared().is_none());
                &plan.obligations
            }
            MeshDecision::Unresolved { obligations, .. } => obligations,
        };
        assert!(obligations.iter().any(|o| matches!(
            o, PlacementObligation::RoutedWorkload { devices } if *devices == ranks
        )), "missing routing obligation for {ranks:?}: {obligations:?}");
        // The actionable singleton requests survive even when the mesh
        // also needs a routing distribution. Neither can authorize issue.
        if let MeshDecision::Unresolved { pending: Some(prices), .. } = &decision {
            assert!(obligations.iter().any(|o| matches!(
                o, PlacementObligation::Projection { devices, .. } if devices.len() == 1
            )));
            let expected = prices.clone();
            assert!(matches!(
                decision.resolve(),
                Err(ExecutionPlanningError::Plan(PlanError::Pending(actual))) if actual == expected
            ));
        }
        assert!(!offers.is_empty(), "no mesh covering {ranks:?}");
        offers
    }

    #[test]
    fn plan_mesh_execution_keeps_resident_ep_when_unsliced_streams_but_sliced_fits() {
        use magnitude_cost_model::{ExpertPlacement, InterconnectKind, LinkCurve};
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, WeightBound,
            fixtures::streamed_experts_manifest,
            platform::{DeviceRequest, ReleaseRate},
        };
        use magnitude_family_contracts::{
            ActivationFunction, ExpertSelection, FeedForwardUp, Operator, RouteNormalization,
            RoutedFfn, Router, RouterInput, ScoreFunction, WeightDescriptor,
        };

        let cache = tempfile::tempdir().unwrap();
        // Build a 4-layer standard-Residual MoE (no HyperConnections or host-resident
        // n-gram table) with 128 experts and intermediate 1024 so routed weights
        // dominate the streamed-bank floor, letting an unsliced singleton stream under
        // `mid_bound` while 2-rank sliced ExpertOwned EP fits.
        const LAYERS: u64 = 4;
        const EXPERTS: u64 = 128;
        const INTERMEDIATE: u64 = 1024;
        let mut definition = magnitude_executor::fixtures::tiny_definition();
        definition.decoder.context_limit = 128;
        let hidden = definition.decoder.hidden;
        let template_block = definition.decoder.blocks[0].clone();
        definition.decoder.blocks = (0..LAYERS)
            .map(|b| {
                let mut block = template_block.clone();
                let routed = RoutedFfn {
                    experts: EXPERTS,
                    selected: 2,
                    intermediate: INTERMEDIATE,
                    router: Router {
                        weight: WeightDescriptor::stored(
                            format!("blk.{b}.ffn_gate_inp"),
                            vec![EXPERTS, hidden],
                        ),
                        input: RouterInput::Operator,
                        score: ScoreFunction::Softmax,
                        selection: ExpertSelection::TopK { bias: None },
                        media_bias: None,
                        normalization: RouteNormalization::Sum,
                        scale: 1.0,
                    },
                    expert_up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit: None,
                        gate: WeightDescriptor::stored(
                            format!("blk.{b}.ffn_gate_exps"),
                            vec![EXPERTS, INTERMEDIATE, hidden],
                        ),
                        up: WeightDescriptor::stored(
                            format!("blk.{b}.ffn_up_exps"),
                            vec![EXPERTS, INTERMEDIATE, hidden],
                        ),
                    },
                    expert_down: WeightDescriptor::stored(
                        format!("blk.{b}.ffn_down_exps"),
                        vec![EXPERTS, hidden, INTERMEDIATE],
                    ),
                    expert_scale: None,
                    expert_output_norm: None,
                    input_basis: None,
                    latent: None,
                    shared: None,
                };
                block.sublayers[1].op = Operator::RoutedFfn(Box::new(routed));
                block
            })
            .collect();
        let pkg_manifest = streamed_experts_manifest(&definition);
        let base_model = crate::options::ModelPolicy::default()
            .resolve(&definition)
            .unwrap();
        let base_manifest = ExecutionManifest::new(
            pkg_manifest.clone(),
            definition.clone(),
            base_model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Automatic,
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let catalog = Devices::discover(&[]).unwrap();
        let dev = select_load_device(&catalog, &base_manifest).unwrap();
        crate::execution::store_fixed_costs(&catalog.topology(), &dev.info, cache.path());
        let budget = MemoryBudget::of_selected_stable(&dev).unwrap();
        let unsliced = plan_resident(&base_manifest, &dev).unwrap();
        let unsliced_bytes = unsliced.load().weight_bytes().unwrap();

        // Choose a weight_bound strictly below unsliced_bytes so the unsliced
        // singleton streams, while 2-rank sliced ExpertOwned EP fits comfortably.
        let mid_bound = unsliced_bytes - 1;
        let model_policy = crate::options::ModelPolicy {
            weight_bound: Some(WeightBound::Room(mid_bound)),
            ..crate::options::ModelPolicy::default()
        }
        .resolve(&definition)
        .unwrap();
        let bounded_manifest = ExecutionManifest::new(
            pkg_manifest,
            definition,
            model_policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Automatic,
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();

        let geom =
            model_geometry_from_manifest(&bounded_manifest.definition, &bounded_manifest.package);
        let resident_check = plan_resident(&bounded_manifest, &dev).unwrap();
        assert!(
            resident_ep_fits_per_rank(
                &geom,
                resident_check.load(),
                bounded_manifest.model.weight_bound,
                &[budget.clone(), budget.clone()],
            ),
            "2-rank sliced resident EP must fit within mid_bound ({mid_bound})"
        );
        // A tight bound above the streamed-bank floor (~16 MiB) yet below 2-rank
        // sliced ExpertOwned EP (~half of 32 experts) must fail the per-rank fit check.
        let tight_bound = unsliced_bytes / 3;
        assert!(
            !resident_ep_fits_per_rank(
                &geom,
                resident_check.load(),
                Some(WeightBound::Room(tight_bound)),
                &[budget.clone(), budget.clone()],
            ),
            "tight weight_bound ({tight_bound}) must report 2-rank sliced EP as not fitting"
        );

        // On GPU backends (Metal/CUDA/Vulkan) where expert streaming is supported,
        // satisfy any pending streamed-bank price records so `plan_banked` completes
        // and verify the unsliced singleton genuinely streams under `mid_bound`.
        if dev.info.backend() != seismic::BackendName::Cpu {
            let unsliced_charged = loop {
                match plan_banked::<AssessmentMemoryCharge>(
                    &bounded_manifest,
                    &dev,
                    unsliced.clone(),
                    None,
                    &budget,
                ) {
                    Ok((charged, _)) => break charged,
                    Err(ExecutionPlanningError::Plan(PlanError::Pending(pending))) => {
                        let device = catalog.open_backend(dev.info.backend()).unwrap();
                        let mut measurer = seismic::Measurer::new(
                            magnitude_executor::MEASUREMENT_ERROR_RATE,
                            magnitude_executor::MIN_SAMPLE_SECONDS,
                        );
                        magnitude_executor::assessment::requests::measure(
                            &mut measurer,
                            &seismic::Charges::tally(&device),
                            &magnitude_executor::KernelCache::measurement_records(cache.path()),
                            pending.outstanding(),
                            magnitude_executor::assessment::requests::JobDeadlines::new(
                                std::time::Instant::now(),
                                std::time::Duration::from_secs(60),
                            ),
                            &mut |_| seismic::measure::Attempt::Proceed,
                            &mut |_, _| {},
                        )
                        .unwrap();
                    }
                    Err(err) => panic!("unexpected unsliced plan_banked error: {err:?}"),
                }
            };
            assert!(
                unsliced_charged.draft().load().expert_bank().is_some(),
                "unsliced singleton must stream when weight_bound ({mid_bound}) < unsliced_bytes ({unsliced_bytes})"
            );
        }

        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 1e-6, 1e12, 1e-6);
        let offers = routed_offers(&bounded_manifest, vec![dev.clone(), dev.clone()], link.clone(), 0);
        assert!(offers.iter().any(|p| matches!(
            p.resident_expert_placement(),
            Some(ExpertPlacement::ExpertOwned { .. })
        )));

        if dev.info.backend() != seismic::BackendName::Cpu {
            let mut tight_manifest = bounded_manifest;
            tight_manifest.model.weight_bound = Some(WeightBound::Room(tight_bound));
            let offers = routed_offers(&tight_manifest, vec![dev.clone(), dev], link, 0);
            assert!(offers.iter().all(|p| {
                p.is_streamed_experts()
                    && !p.resident_expert_placement().is_some_and(ExpertPlacement::is_expert_owned)
            }));
        }
    }

    #[test]
    fn model_geometry_from_definition_uses_zero_dense_ffn_for_pure_moe_and_validates_mesh_shards() {
        use magnitude_cost_model::{
            DeviceCapability, InterconnectKind, LinkCurve, MoeResidencyMode, PlacementInput,
            StreamedTransferRate, WorkloadPrior, placement::select_placement,
        };
        use magnitude_executor::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};

        let definition = qwen4exp_fixture_definition();
        let pkg = streamed_experts_manifest(&definition);
        let mut geom = model_geometry_from_manifest(&definition, &pkg);
        assert_eq!(
            geom.ffn_intermediate, 0,
            "pure-MoE model without DenseFfn sublayers must have ffn_intermediate == 0 (no phantom dense FFN)"
        );
        let moe = geom.moe.as_mut().expect("qwen4exp fixture has RoutedFfn");
        moe.residency = MoeResidencyMode::StreamedOnly;
        moe.streamed_transfer = StreamedTransferRate::measured(14e9);

        // Verify P=1 -> P=2 -> P=3 -> P=4 placement + MeshShardPlan::from_definition_for_streamed
        // + verify_prefill_decode_coverage all succeed cleanly with ffn_intermediate == 0.
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 12e-6, 14e9, 18e-6);
        let gib = 1024u64 * 1024 * 1024;
        for p in 1..=4usize {
            let devices = vec![DeviceCapability::measured(936e9, 142e12, 21 * gib, 10e-6); p];
            let mut group_links = std::collections::BTreeMap::new();
            if p >= 2 {
                group_links.insert((0..p).collect(), link.clone());
            }
            // Each legal owner is a distinct shard projection on equal
            // devices. Validate all of them without asserting a price order.
            let mut owners = Vec::new();
            let result = select_placement(&PlacementInput {
                devices,
                group_links,
                model: geom.clone(),
                target_kv_budget_bytes: 512 << 20,
                workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
            }, |plan| {
                if plan.active_devices.len() != p { return Ok(None); }
                assert!(plan.is_streamed_experts());
                let shards = magnitude_executor::MeshShardPlan::from_definition_for_streamed(
                    &definition, plan, plan.is_streamed_experts(),
                ).unwrap_or_else(|e| panic!("P={p} MeshShardPlan must succeed: {e}"));
                shards.verify_prefill_decode_coverage(512, 1)
                    .unwrap_or_else(|e| panic!("P={p} coverage must pass: {e}"));
                owners.push(plan.streamed_shared_owner().rank());
                Ok(Some(((), None)))
            });
            let expected = if p == 1 { vec![None] } else { (0..p).map(Some).collect() };
            // Replicated and sharded recurrent mixers may share an owner.
            owners.sort();
            owners.dedup();
            assert_eq!(owners, expected);
            if let Err(error) = result {
                assert!(p > 1 && matches!(&error,
                    magnitude_cost_model::PlacementError::Unresolved { obligations }
                    if matches!(obligations.as_slice(), [magnitude_cost_model::PlacementObligation::EqualCost { .. }])
                ), "P={p} unexpected placement error: {error}");
            }
        }
    }

    #[test]
    fn plan_mesh_execution_p1_to_p4_monotonicity_for_oversized_moe_on_streaming_devices() {
        use magnitude_cost_model::{InterconnectKind, LinkCurve};
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, PlanForm,
            fixtures::streamed_experts_manifest,
            platform::{DeviceRequest, GraphPricing, ReleaseRate},
        };
        use magnitude_family_contracts::{FeedForwardUp, Operator};

        // Recorded 4x RTX 3090 (24 GiB VRAM each) + 384 GiB host RAM topology
        // (zero live GPU opens; deterministic across all hosts).
        let mut reports = seismic::fixtures::rtx3090_host();
        reports.host.value = 384u64 << 30;
        let base_uuid = seismic::fixtures::rtx3090_uuid();
        for i in 0..4u8 {
            let mut uuid = base_uuid;
            uuid[15] ^= i;
            reports.cuda.push(seismic::fixtures::rtx3090_cuda(uuid));
        }
        let topo = seismic::fixtures::topology(&reports);
        let now = std::time::Instant::now();
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4_096,
                    total: 384u64 << 30,
                    supply: seismic::Supply {
                        free_beyond_target: 342i64 << 30,
                        clean_cache: 0,
                        cold_reclaimable: 0,
                    },
                    reclaim_band: 0,
                    counted: seismic::Counted {
                        at: now,
                        lag: std::time::Duration::ZERO,
                    },
                    cold: seismic::ColdPages {
                        machine: 0,
                        own: None,
                    },
                    evicted_anon: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    user_reserve: 0,
                    user_cap: None,
                },
                volumes: Vec::new(),
                executors: topo.executors().iter().map(seismic::Executor::id).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let rtx3090s: Vec<SelectedDevice> = topo
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Cuda)
            .map(|e| {
                platform::selected(
                    &topo,
                    &status,
                    &release,
                    e.clone(),
                    GraphPricing::Measured(seismic::GraphCost::Pooled { graph: 92_663, launch: 8_102, granule: 2 << 20 }),
                )
            })
            .collect();
        assert_eq!(rtx3090s.len(), 4);

        let cache = tempfile::tempdir().unwrap();
        for rank in &rtx3090s {
            crate::execution::store_fixed_costs(&topo, &rank.info, cache.path());
        }

        let build_oversized_moe = |blocks: u64, experts: u64, intermediate: u64| {
            use magnitude_family_contracts::{
                ActivationFunction, ExpertSelection, RouteNormalization, RoutedFfn, Router,
                RouterInput, ScoreFunction, WeightDescriptor,
            };
            let mut def = magnitude_executor::fixtures::tiny_definition();
            def.decoder.context_limit = 16_384;
            let hidden = def.decoder.hidden;
            let template_block = def.decoder.blocks[0].clone();
            def.decoder.blocks = (0..blocks)
                .map(|b| {
                    let mut block = template_block.clone();
                    let routed = RoutedFfn {
                        experts,
                        selected: 2,
                        intermediate,
                        router: Router {
                            weight: WeightDescriptor::stored(
                                format!("blk.{b}.ffn_gate_inp"),
                                vec![experts, hidden],
                            ),
                            input: RouterInput::Operator,
                            score: ScoreFunction::Softmax,
                            selection: ExpertSelection::TopK { bias: None },
                            media_bias: None,
                            normalization: RouteNormalization::Sum,
                            scale: 1.0,
                        },
                        expert_up: FeedForwardUp::Gated {
                            activation: ActivationFunction::Silu,
                            limit: None,
                            gate: WeightDescriptor::stored(
                                format!("blk.{b}.ffn_gate_exps"),
                                vec![experts, intermediate, hidden],
                            ),
                            up: WeightDescriptor::stored(
                                format!("blk.{b}.ffn_up_exps"),
                                vec![experts, intermediate, hidden],
                            ),
                        },
                        expert_down: WeightDescriptor::stored(
                            format!("blk.{b}.ffn_down_exps"),
                            vec![experts, hidden, intermediate],
                        ),
                        expert_scale: None,
                        expert_output_norm: None,
                        input_basis: None,
                        latent: None,
                        shared: None,
                    };
                    block.sublayers[1].op = Operator::RoutedFfn(Box::new(routed));
                    block
                })
                .collect();
            assert_eq!(sharded_mesh_unsupported_feature(&def), None);
            let pkg = streamed_experts_manifest(&def);
            let model_policy = crate::options::ModelPolicy::default().resolve(&def).unwrap();
            ExecutionManifest::new(
                pkg,
                def,
                model_policy,
                crate::options::standard_service_limits(),
                ExecutionPath::Native,
                DeviceRequest::Automatic,
                Some(cache.path().to_owned()),
                Some(cache.path().to_owned()),
                release,
            )
            .unwrap()
        };

        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 12e-6, 14e9, 18e-6);

        // 1. qwen3.8-flash-next:gguf:q2 scale (~46-50 GB weights + ~4.2 GB KV):
        //    P=2 requires streaming. P=3 and P=4 admit resident ExpertOwned.
        let qwen38_manifest = build_oversized_moe(28, 512, 8192);
        let qwen38_geom =
            model_geometry_from_manifest(&qwen38_manifest.definition, &qwen38_manifest.package);
        assert!(
            qwen38_geom.resident_weight_bytes() > (44u64 << 30),
            "expected >44 GiB routed MoE weights, got {}",
            qwen38_geom.resident_weight_bytes()
        );
        let qwen38_kv = 4_194_841_552u64;
        for p in 2..=4usize {
            let offers = routed_offers(&qwen38_manifest, rtx3090s[..p].to_vec(), link.clone(), qwen38_kv);
            if p == 2 {
                assert!(offers.iter().all(|plan| {
                    plan.is_streamed_experts()
                        && !plan
                            .resident_expert_placement()
                            .is_some_and(magnitude_cost_model::ExpertPlacement::is_expert_owned)
                }));
            } else {
                assert!(offers.iter().any(|plan| {
                    !plan.is_streamed_experts()
                        && plan
                            .resident_expert_placement()
                            .is_some_and(magnitude_cost_model::ExpertPlacement::is_expert_owned)
                }));
            }
        }

        // The smaller model admits a covering projection at every size.
        let qwen4_manifest = build_oversized_moe(10, 512, 8192);
        for p in 2..=4usize {
            routed_offers(&qwen4_manifest, rtx3090s[..p].to_vec(), link.clone(), 12_187_440_032);
        }

        // PlanForm::Whole must still refuse oversized P=2 resident MoE.
        let whole_manifest = qwen38_manifest.with_plan_form(PlanForm::Whole);
        let mut group_links = std::collections::BTreeMap::new();
        group_links.insert(vec![0, 1], link);
        assert!(
            plan_mesh_execution::<AssessmentMemoryCharge>(
                &whole_manifest,
                rtx3090s[..2].to_vec(),
                group_links,
                qwen38_kv,
            )
            .is_err(),
            "PlanForm::Whole must still refuse oversized P=2 resident MoE"
        );
    }

    #[test]
    fn measured_link_curve_store_roundtrip_and_automesh_groups() {
        let store = seismic::MemoryStore::default();
        let ids = vec![
            seismic::Identity {
                physical: seismic::PhysicalIdentity::Registry(1),
                backend: seismic::BackendName::Cpu,
                driver: "rank0".into(),
            },
            seismic::Identity {
                physical: seismic::PhysicalIdentity::Registry(2),
                backend: seismic::BackendName::Cpu,
                driver: "rank1".into(),
            },
        ];
        // Unmeasured group returns None (never fabricates static link bandwidths).
        assert!(stored_link_curve(&store, &ids, seismic::InterconnectKind::PcieP2p).is_none());

        let curve = magnitude_cost_model::LinkCurve::single_regime(
            magnitude_cost_model::InterconnectKind::PcieP2p,
            12e-6,
            24e9,
            8e-6,
        );
        store_link_curve(&store, &ids, seismic::InterconnectKind::PcieP2p, &curve);
        let loaded = stored_link_curve(&store, &ids, seismic::InterconnectKind::PcieP2p)
            .expect("measured link curve round-trips");
        assert_eq!(loaded, curve);
        let mut reverse = ids.clone();
        reverse.reverse();
        assert!(stored_link_curve(&store, &reverse, seismic::InterconnectKind::PcieP2p).is_none());

        // AutoMesh enumerates all k-of-4 subsets (6 pairs + 4 triples + 1 quad = 11),
        // while explicit Mesh emits only [0, 1, 2, 3].
        assert_eq!(candidate_mesh_groups(4, false), vec![vec![0, 1, 2, 3]]);
        let auto4 = candidate_mesh_groups(4, true);
        assert_eq!(auto4.len(), 11);
        assert!(auto4.contains(&vec![0, 1]));
        assert!(auto4.contains(&vec![0, 1, 2]));
        assert!(auto4.contains(&vec![0, 1, 2, 3]));
    }

    #[test]
    fn model_geometry_from_definition_omits_phantom_dense_ffn_on_pure_moe() {
        let def = magnitude_executor::fixtures::qwen4exp_fixture_definition();
        let geom = model_geometry_from_definition(&def, 0.35);
        assert!(geom.moe.is_routed());
        assert_eq!(
            geom.ffn_intermediate, 0,
            "pure MoE model must not fabricate hidden*4 phantom dense FFN weights"
        );
    }

    fn fixture_status_for(topology: &seismic::DeviceTopology) -> seismic::Status {
        let at_once = std::time::Duration::ZERO;
        let at = std::time::Instant::now();
        let host = seismic::HostSample {
            at,
            page_bytes: 4096,
            total: topology.host_ram().capacity().value,
            supply: seismic::Supply {
                free_beyond_target: 0,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at, lag: at_once },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(seismic::PressureLevel::Normal),
            lag: seismic::Lag {
                release: at_once,
                growth: at_once,
            },
            user_reserve: 0,
            user_cap: None,
        };
        seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host,
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|e| e.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        }
    }

    fn two_gpu_selected_with_low_gpu0(
        heterogeneous: bool,
    ) -> (seismic::DeviceTopology, Vec<SelectedDevice>) {
        let mut fixture = seismic::fixtures::rtx3090_host();
        // Both devices can be calibrated at full capacity. Only the
        // current free-memory sample rules GPU 0 out for this load.
        let gpu0 = seismic::fixtures::rtx3090_cuda([0x11; 16]);
        let mut gpu1 = seismic::fixtures::rtx3090_cuda([0x22; 16]);
        if heterogeneous {
            gpu1.name = "NVIDIA GeForce RTX 4090".into();
        }
        fixture.cuda.push(gpu0);
        fixture.cuda.push(gpu1);
        let topology = seismic::fixtures::topology(&fixture);
        let mut status = fixture_status_for(&topology);
        let gpu0 = topology.executors().iter()
            .find(|e| e.backend() == seismic::BackendName::Cuda).unwrap();
        status.sample.grants.push((
            gpu0.paths(seismic::Contract::DeviceOnly)[0],
            Ok(seismic::Reported::new(1 << 20, seismic::ReportedBy::CudaFree)),
        ));
        let release = platform::ReleaseRate::of_machine(None);
        let selected: Vec<SelectedDevice> = topology
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Cuda)
            .map(|e| {
                platform::selected(
                    &topology,
                    &status,
                    &release,
                    e.clone(),
                    platform::GraphPricing::Measured(seismic::GraphCost::Pooled { graph: 92_663, launch: 8_102, granule: 2 << 20 }),
                )
            })
            .collect();
        assert_eq!(selected.len(), 2);
        (topology, selected)
    }

    #[test]
    fn plan_mesh_execution_requires_the_selected_homogeneous_gpu_for_unsupported_forms() {
        use magnitude_cost_model::{InterconnectKind, LinkCurve};
        use magnitude_executor::{AssessmentMemoryCharge, ExecutionPath, platform::DeviceRequest};
        use magnitude_family_contracts::{OutputForm, RmsNorm, WeightDescriptor};

        let cache = tempfile::tempdir().unwrap();
        let (topology, selected) = two_gpu_selected_with_low_gpu0(false);
        assert!(same_device_model(&selected[0].info, &selected[1].info));

        // Store standing costs ONLY on GPU 0 (GPU 1 has no records of its own).
        crate::execution::store_fixed_costs(&topology, &selected[0].info, cache.path());

        let base_def = magnitude_executor::fixtures::tiny_definition();
        let hidden = base_def.decoder.hidden;
        let norm = RmsNorm {
            weight: WeightDescriptor::stored("blk.0.post_attn_norm.weight", vec![hidden]),
            epsilon: 1e-6,
        };
        let cases: [(&str, OutputForm); 3] = [
            ("PostNorm", OutputForm::PostNorm(norm.clone())),
            (
                "ScaledPostNorm",
                OutputForm::ScaledPostNorm {
                    norm: norm.clone(),
                    layer_scale: WeightDescriptor::stored("blk.0.layer_scale.weight", vec![1]),
                },
            ),
            (
                "GatedPostNorm",
                OutputForm::GatedPostNorm {
                    norm,
                    residual_scale: WeightDescriptor::stored(
                        "blk.0.residual_scale.weight",
                        vec![hidden],
                    ),
                },
            ),
        ];

        for (label, output_form) in cases {
            let mut def = base_def.clone();
            def.decoder.blocks[0].sublayers[0].output = output_form;
            assert_eq!(
                sharded_mesh_unsupported_output_form(&def),
                None,
                "{label} must now be eligible for ShardedMeshExecutor multi-GPU placement"
            );
        }

        // Qwen4Exp (LowRankGated HyperConnections + GatedDelta) is now eligible.
        let qwen4_def = magnitude_executor::fixtures::qwen4exp_fixture_definition();
        assert_eq!(sharded_mesh_unsupported_output_form(&qwen4_def), None);

        // ShortConv now replicates. Its supported geometry stays eligible.
        let mut def = base_def.clone();
        def.decoder.blocks[0].sublayers[0].op = magnitude_family_contracts::Operator::ShortConv(
            Box::new(magnitude_family_contracts::ShortConv {
                channels: hidden,
                width: 3,
                input_gate: WeightDescriptor::stored("blk.0.shortconv.in_b", vec![hidden, hidden]),
                output_gate: WeightDescriptor::stored("blk.0.shortconv.in_c", vec![hidden, hidden]),
                value: WeightDescriptor::stored("blk.0.shortconv.in_x", vec![hidden, hidden]),
                convolution: WeightDescriptor::stored("blk.0.shortconv.conv", vec![hidden, 3]),
                output: WeightDescriptor::stored("blk.0.shortconv.out", vec![hidden, hidden]),
            }),
        );
        assert_eq!(sharded_mesh_unsupported_output_form(&def), None);
        // The local decoder can consume these taps while mesh cannot.
        let (def, pkg) = magnitude_executor::fixtures::multistream_draft_fixture();
        let label = "MultiStreamSublayerDraftTaps";
        assert_eq!(sharded_mesh_unsupported_output_form(&def), Some(label));
        let policy = crate::options::ModelPolicy::default().resolve(&def).unwrap();
        let manifest = ExecutionManifest::new(
            pkg,
            def,
            policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(selected[0].info.selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            platform::ReleaseRate::of_machine(None),
        )
        .unwrap()
        .with_device_selection(crate::options::DeviceSelection::Mesh(vec![
            selected[0].info.selector(),
            selected[1].info.selector(),
        ]));

        let mut group_links = std::collections::BTreeMap::new();
        group_links.insert(
            vec![0, 1],
            LinkCurve::single_regime(InterconnectKind::NvLink, 1e-6, 1e12, 1e-6),
        );
        let missing = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected.clone(),
            group_links.clone(),
            0,
        )
        .err()
        .expect("identical GPU models still need independent measurements");
        assert!(
            matches!(missing, ExecutionPlanningError::Plan(PlanError::Pending(_))),
            "expected pending measurements for GPU 1, got {missing:?}"
        );
        crate::execution::store_fixed_costs(&topology, &selected[1].info, cache.path());
        let plan = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected.clone(),
            group_links,
            0,
        )
        .unwrap_or_else(|e| {
            panic!("{label} single-device fallback on homogeneous GPU 1 must succeed: {e}")
        });
        assert!(plan.placement.is_single_device(), "{label} must collapse to P == 1");
        assert_eq!(plan.placement.active_devices, vec![1], "{label} must pick GPU 1");
        assert_eq!(plan.devices.len(), 1);
        assert_eq!(plan.devices[0].info.id(), selected[1].info.id());
        assert!(plan.primary_draft.is_some());
        let reason = single_gpu_fallback_reason_for(
            2,
            &plan.placement,
            Some(seismic::InterconnectKind::PcieP2p),
            sharded_mesh_unsupported_output_form(&manifest.definition),
        )
        .expect("fallback reason must be present");
        assert!(
            reason.contains("GPU 2") && reason.contains(label),
            "unexpected fallback reason for {label}: {reason}"
        );
    }

    #[test]
    fn plan_mesh_execution_heterogeneous_gpu1_fallback_reports_pending_until_measured() {
        use magnitude_executor::{AssessmentMemoryCharge, ExecutionPath, platform::DeviceRequest};
        use magnitude_family_contracts::{OutputForm, RmsNorm, WeightDescriptor};

        let cache = tempfile::tempdir().unwrap();
        let (topology, selected) = two_gpu_selected_with_low_gpu0(true);
        assert!(!same_device_model(&selected[0].info, &selected[1].info));

        // Store standing costs ONLY on GPU 0 (RTX 3090); GPU 1 (RTX 4090) is unmeasured.
        crate::execution::store_fixed_costs(&topology, &selected[0].info, cache.path());

        let mut def = magnitude_executor::fixtures::tiny_definition();
        let hidden = def.decoder.hidden;
        def.decoder.blocks[0].sublayers[0].output = OutputForm::PostNorm(RmsNorm {
            weight: WeightDescriptor::stored("blk.0.post_attn_norm.weight", vec![hidden]),
            epsilon: 1e-6,
        });
        let pkg = magnitude_executor::fixtures::tiny_manifest(&def);
        let policy = crate::options::ModelPolicy::default().resolve(&def).unwrap();
        let manifest = ExecutionManifest::new(
            pkg,
            def,
            policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(selected[0].info.selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            platform::ReleaseRate::of_machine(None),
        )
        .unwrap()
        .with_device_selection(crate::options::DeviceSelection::Mesh(vec![
            selected[0].info.selector(),
            selected[1].info.selector(),
        ]));

        // Before GPU 1 is measured, fallback to heterogeneous GPU 1 must report Pending
        // (never silently reuse GPU 0's costs).
        let err = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected.clone(),
            std::collections::BTreeMap::new(),
            0,
        )
        .err()
        .expect("unmeasured heterogeneous GPU 1 must return PlanError::Pending");
        assert!(
            matches!(err, ExecutionPlanningError::Plan(PlanError::Pending(_))),
            "expected PlanError::Pending on unmeasured heterogeneous GPU 1, got {err:?}"
        );

        // Once GPU 1 is measured, fallback to heterogeneous GPU 1 succeeds cleanly.
        crate::execution::store_fixed_costs(&topology, &selected[1].info, cache.path());
        let plan = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected.clone(),
            std::collections::BTreeMap::new(),
            0,
        )
        .expect("measured heterogeneous GPU 1 fallback must succeed");
        assert!(plan.placement.is_single_device());
        assert_eq!(plan.placement.active_devices, vec![1]);
        assert_eq!(plan.devices[0].info.id(), selected[1].info.id());
        assert!(plan.primary_draft.is_some());
    }

    #[test]
    fn model_geometry_from_definition_deduplicates_looped_core_weight_layers() {
        use magnitude_cost_model::{
            DeviceCapability, ExpertPlacement, InterconnectKind, LinkCurve, PlacementInput,
            WorkloadPrior, solve_placement,
        };
        use magnitude_family_contracts::{
            ActivationFunction, Attention, AttentionGate, AttentionSinks, Block, ExpertSelection,
            FeedForwardUp, HeadNorm, HistoryRows, HistorySource, InputNorm, MediaRowAttention,
            Operator, OutputForm, OutputProjection, ProjectedRows, QueryKeys, QueryProjection,
            RmsNorm, Rotary, RouteNormalization, RoutedFfn, Router, RouterInput, RowProducer,
            RowRounding, ScoreFunction, Sublayer, TokenDomain, ValueNorm, ValueSource,
            WeightDescriptor,
        };

        const H: u64 = 2304;
        const Q_HEADS: u64 = 24;
        const KV_HEADS: u64 = 8;
        const HEAD_DIM: u64 = 128;
        const EXPERTS: u64 = 128;
        const SELECTED: u64 = 8;
        const EXP_INTER: u64 = 1152;
        const VOCAB: u64 = 201_024;
        const BPE: f64 = 0.721059;
        const GIB: u64 = 1024 * 1024 * 1024;

        let make_physical_block = |ip: u64| -> Block {
            let p = format!("blk.{ip}.");
            let attn = Attention {
                heads: Q_HEADS,
                kv_heads: KV_HEADS,
                width: HEAD_DIM,
                query: QueryProjection::Full(WeightDescriptor::stored(
                    format!("{p}attn_q.weight"),
                    [Q_HEADS * HEAD_DIM, H],
                )),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::None,
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: WeightDescriptor::stored(
                            format!("{p}attn_k.weight"),
                            [KV_HEADS * HEAD_DIM, H],
                        ),
                        value: ValueSource::Projected(WeightDescriptor::stored(
                            format!("{p}attn_v.weight"),
                            [KV_HEADS * HEAD_DIM, H],
                        )),
                        key_conv: None,
                        value_conv: None,
                        key_norm: HeadNorm::None,
                        value_norm: ValueNorm::None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::None,
                relative_bias: None,
                log_scale: None,
                scale: 1.0 / (HEAD_DIM as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(WeightDescriptor::stored(
                    format!("{p}attn_output.weight"),
                    [H, Q_HEADS * HEAD_DIM],
                )),
            };
            let routed = RoutedFfn {
                experts: EXPERTS,
                selected: SELECTED,
                intermediate: EXP_INTER,
                router: Router {
                    weight: WeightDescriptor::stored(format!("{p}ffn_gate_inp.weight"), [EXPERTS, H]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK { bias: None },
                    media_bias: None,
                    normalization: RouteNormalization::Sum,
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: WeightDescriptor::stored(
                        format!("{p}ffn_gate_exps.weight"),
                        [EXPERTS, EXP_INTER, H],
                    ),
                    up: WeightDescriptor::stored(
                        format!("{p}ffn_up_exps.weight"),
                        [EXPERTS, EXP_INTER, H],
                    ),
                },
                expert_down: WeightDescriptor::stored(
                    format!("{p}ffn_down_exps.weight"),
                    [EXPERTS, H, EXP_INTER],
                ),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: None,
            };
            let norm = |name: String| {
                InputNorm::Rms(RmsNorm {
                    weight: WeightDescriptor::stored(name, [H]),
                    epsilon: 1e-6,
                })
            };
            Block {
                sublayers: vec![
                    Sublayer {
                        input: norm(format!("{p}attn_norm.weight")),
                        op: Operator::Attention(Box::new(attn)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: norm(format!("{p}ffn_norm.weight")),
                        op: Operator::RoutedFfn(Box::new(routed)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
                transition: None,
            }
        };

        // Inkling-2-Mini looped layout: 6 prelude + 12 core x 3 passes + 6 coda = 48 visits, 24 physical layers.
        let physical: Vec<Block> = (0..24).map(make_physical_block).collect();
        let mut looped_blocks = Vec::with_capacity(48);
        looped_blocks.extend(physical[0..6].iter().cloned());
        for _pass in 0..3 {
            looped_blocks.extend(physical[6..18].iter().cloned());
        }
        looped_blocks.extend(physical[18..24].iter().cloned());
        assert_eq!(looped_blocks.len(), 48);

        let mut looped_def = magnitude_executor::fixtures::tiny_definition();
        looped_def.decoder.hidden = H;
        looped_def.decoder.vocabulary = VOCAB;
        looped_def.decoder.entry.embedding =
            WeightDescriptor::stored("token_embd.weight", [VOCAB, H]);
        looped_def.decoder.exit.output = WeightDescriptor::stored("output.weight", [VOCAB, H]);
        looped_def.decoder.blocks = looped_blocks;

        let looped_geom = model_geometry_from_definition(&looped_def, BPE);
        assert_eq!(looped_geom.layers, 48, "logical visit count must stay 48");
        assert_eq!(looped_geom.attention_weight_layers(), 24);
        assert_eq!(looped_geom.moe_routed_weight_layers(), 24);
        assert_eq!(looped_geom.ffn_weight_layers(), 0);
        assert_eq!(looped_geom.total_allreduces(), 96);
        let looped_weights = looped_geom.resident_weight_bytes();
        assert!(
            looped_weights > 18_000_000_000 && looped_weights < 20_000_000_000,
            "Inkling-2-Mini physical resident weights must be ~18.6 GB (not ~36.6 GB), got {looped_weights}"
        );

        // Non-looped 48-layer sibling (Inkling-2-Small) must still price all 48 distinct physical layers.
        let mut non_looped_def = looped_def.clone();
        non_looped_def.decoder.blocks = (0..48).map(make_physical_block).collect();
        let non_looped_geom = model_geometry_from_definition(&non_looped_def, BPE);
        assert_eq!(non_looped_geom.layers, 48);
        assert_eq!(non_looped_geom.attention_weight_layers(), 48);
        assert_eq!(non_looped_geom.moe_routed_weight_layers(), 48);
        assert!(
            non_looped_geom.resident_weight_bytes() > 35_000_000_000,
            "non-looped 48-layer MoE must still price all 48 physical layers"
        );

        // Exact failing T5 Case 7A scenario: 2x RTX 5090 (~29 GiB usable each) + 27.26 GB KV budget.
        // Non-looped 48-layer sibling (~36.6 GB weights -> ~18.47 GB/rank + 13.63 GB/rank KV) overflows;
        // looped 24-physical-layer Inkling-2-Mini (~18.6 GB weights -> ~9.48 GB/rank + 13.63 GB/rank KV) fits!
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 29 * GIB, 12e-6);
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 12e-6, 14e9, 18e-6);
        assert!(
            solve_placement(&PlacementInput::two_device(
                [rtx5090.clone(), rtx5090.clone()],
                link.clone(),
                non_looped_geom,
                27_263_510_528,
                WorkloadPrior::request(2048, 1).uniform_scenario(),
            ))
            .is_err(),
            "non-looped 48-physical-layer geometry must overflow 2x 29 GiB usable VRAM"
        );
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            looped_geom,
            27_263_510_528,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("Inkling-2-Mini looped geometry must find feasible P=2 placement on 2x RTX 5090");
        assert_eq!(plan.active_devices, vec![0, 1]);
        assert!(matches!(
            plan.resident_expert_placement(),
            Some(ExpertPlacement::ExpertOwned { .. })
        ));
    }

    #[test]
    fn build_placement_input_deducts_overhead_attaches_elastic_reserve_and_plan_mesh_uses_live_budget() {
        use magnitude_cost_model::{DeviceCapability, InterconnectKind, LinkCurve};
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath,
            platform::{DeviceRequest, GraphPricing, ReleaseRate},
        };

        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // 4x WDDM 16 GiB discrete GPUs so `elastic_bank_reserve_bytes > 0` on every rank.
        let mut reports = seismic::fixtures::rtx3090_host();
        reports.host.value = 128 * GIB;
        for i in 0..4u8 {
            let luid = [0x50 + i, 0x80, 0x16, 0x00, 0, 0, 0, 0];
            let mut cuda = seismic::fixtures::rtx3090_cuda([0x40 + i; 16]);
            cuda.luid = Some(luid);
            cuda.total = 16 * GIB;
            cuda.max_allocation = 16 * GIB;
            reports.cuda.push(cuda);
            let mut adapter = seismic::fixtures::lunar_lake_windows().adapters.remove(0);
            adapter.luid = luid;
            adapter.dedicated = 16 * GIB;
            reports.adapters.push(adapter);
        }
        let topo = seismic::fixtures::topology(&reports);
        let now = std::time::Instant::now();
        let cuda_execs: Vec<seismic::Executor> = topo
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Cuda)
            .cloned()
            .collect();
        assert_eq!(cuda_execs.len(), 4);
        assert!(cuda_execs.iter().all(|e| e.is_wddm()));

        let live_dxgi = 12 * GIB;
        let grants: Vec<_> = cuda_execs
            .iter()
            .map(|e| {
                let path = e.paths(seismic::Contract::DeviceOnly)[0];
                (
                    path,
                    Ok(seismic::Reported::new(
                        live_dxgi,
                        seismic::ReportedBy::DxgiLocalBudget,
                    )),
                )
            })
            .collect();
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4096,
                    total: 128 * GIB,
                    supply: seismic::Supply {
                        free_beyond_target: (96 * GIB) as i64,
                        clean_cache: 0,
                        cold_reclaimable: 0,
                    },
                    reclaim_band: 0,
                    counted: seismic::Counted {
                        at: now,
                        lag: std::time::Duration::ZERO,
                    },
                    cold: seismic::ColdPages::default(),
                    evicted_anon: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    user_reserve: 0,
                    user_cap: None,
                },
                volumes: Vec::new(),
                executors: cuda_execs.iter().map(seismic::Executor::id).collect(),
                grants,
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let selected: Vec<SelectedDevice> = cuda_execs
            .iter()
            .map(|e| {
                platform::selected(
                    &topo,
                    &status,
                    &release,
                    e.clone(),
                    GraphPricing::Measured(seismic::GraphCost::Pooled { graph: 92_663, launch: 8_102, granule: 2 << 20 }),
                )
            })
            .collect();

        let definition = magnitude_executor::fixtures::tiny_definition();
        let pkg = magnitude_executor::fixtures::tiny_manifest(&definition);
        let model_policy = crate::options::ModelPolicy::default()
            .resolve(&definition)
            .unwrap();
        let manifest = ExecutionManifest::new(
            pkg,
            definition.clone(),
            model_policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Automatic,
            None,
            None,
            release,
        )
        .unwrap();

        let resident = plan_resident(&manifest, &selected[0]).unwrap();
        let geom = model_geometry_from_load(&definition, resident.load());
        let overhead = device_overhead_for_resident(&definition, &resident, &selected[0]).unwrap();

        for p in 1..=4usize {
            let per_rank: Vec<MemoryBudget> = selected[..p]
                .iter()
                .map(MemoryBudget::of_selected_live)
                .collect::<Result<_, _>>()
                .unwrap();
            let mesh_budget = magnitude_executor::MeshBudget::from_budgets(per_rank).unwrap();
            let overheads = vec![overhead; p];
            let no_costs: Vec<Option<&magnitude_executor::assessment::ExecutorCosts>> =
                vec![None; p];
            let input = build_placement_input(PlacementInputParams {
                selected: &selected[..p],
                budget: &mesh_budget,
                per_rank_overhead: &overheads,
                per_rank_costs: &no_costs,
                group_links: std::collections::BTreeMap::new(),
                model: geom.clone(),
                target_kv_budget_bytes: 512 * MIB,
                prefill_tokens: manifest.service.prefill_tokens() as u64,
                min_streamed_bank_bytes: None,
            });
            assert_eq!(input.devices.len(), p);
            for (r, cap) in input.devices.iter().enumerate() {
                assert_eq!(
                    cap.vram_available_bytes(),
                    live_dxgi.saturating_sub(overhead),
                    "P={p} rank {r} must use live DXGI budget minus per-rank overhead"
                );
                assert!(
                    cap.elastic_bank_reserve_bytes() > 0,
                    "P={p} rank {r} WDDM GPU must populate elastic_bank_reserve_bytes"
                );
                assert_eq!(
                    cap.elastic_bank_reserve_bytes(),
                    mesh_budget.rank_elastic_bank_reserve_bytes(r)
                );
                assert!(matches!(cap, DeviceCapability::Discovery(_)));
            }
        }

        // Verify `plan_mesh_execution` uses live budget (`12 GiB`) rather than static (`16 GiB`)
        // and populates `per_rank_overhead_bytes`.
        let mut links = std::collections::BTreeMap::new();
        links.insert(
            vec![0, 1],
            LinkCurve::single_regime(InterconnectKind::PcieP2p, 15e-6, 40e9, 20e-6),
        );
        let missing = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected[..2].to_vec(),
            links,
            512 * MIB,
        ).err().expect("no declared speeds on either device");
        let ExecutionPlanningError::Placement(magnitude_cost_model::PlacementError::Unresolved {
            obligations,
        }) = missing else { panic!("expected missing rank rates, got {missing:?}") };
        for device in 0..2 {
            assert!(obligations.contains(&magnitude_cost_model::PlacementObligation::DeviceRates { device }));
        }
        let mesh_plan = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected[..1].to_vec(),
            std::collections::BTreeMap::new(),
            512 * MIB,
        )
        .expect("the unique singleton needs no speed comparison");
        assert_eq!(mesh_plan.budget.devices[0].available, live_dxgi);
        assert_eq!(mesh_plan.per_rank_overhead_bytes.len(), mesh_plan.devices.len());
    }

    #[test]
    fn streamed_moe_requires_space_for_both_bank_floor_and_kv() {
        use magnitude_cost_model::{
            DeviceCapability, MinStreamedBank, ModelGeometry, MoeArch, MoeGeometry,
            MoeResidencyMode, PlacementInput, PositiveF64, StreamedTransferRate, WorkloadPrior,
            solve_placement,
        };
        use std::num::NonZeroU64;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let mut model = ModelGeometry::dense(2048, 0, 2, 16, 40, 248_320, 0.5625, 256);
        model.head_dim = NonZeroU64::new(256).unwrap();
        model.moe_shared_intermediate = 512;
        let mut moe =
            MoeGeometry::resident(256, 8, 2048, 512, PositiveF64::new(0.31).unwrap());
        moe.residency = MoeResidencyMode::StreamedOnly;
        moe.streamed_transfer = StreamedTransferRate::measured(14e9);
        moe.min_streamed_bank = MinStreamedBank::ExplicitBytes(NonZeroU64::new(2 * GIB).unwrap());
        moe.streamed_overhead_delta_bytes = 512 * MIB;
        model.moe = MoeArch::Routed(moe);

        let kv_budget = 1940 * MIB;
        let mut input = PlacementInput {
            devices: vec![
                DeviceCapability::measured(448e9, 16e12, 8 * GIB, 20e-6),
                DeviceCapability::measured(448e9, 16e12, 0, 20e-6),
            ],
            group_links: std::collections::BTreeMap::new(),
            model,
            target_kv_budget_bytes: kv_budget,
            workload: WorkloadPrior::request(512, 4).uniform_scenario(),
        };
        let plan = solve_placement(&input).expect("room for both bank and KV");
        assert!(plan.is_single_device());
        assert!(plan.is_streamed_experts());
        assert_eq!(plan.active_devices, vec![0]);

        input.devices[0] = DeviceCapability::measured(448e9, 16e12, 2 * GIB, 20e-6);
        assert!(matches!(
            solve_placement(&input),
            Err(magnitude_cost_model::PlacementError::Infeasible { .. })
        ));
    }

    /// V5: on a tight discrete GPU with an elastic home-bank
    /// (`!bank.whole() && bank.may_hold_homes()`), `promote_prefill` must admit
    /// promotion at the exact tight-fit boundary (including `2 * tier_block_bytes`
    /// for two overlapping bank pool blocks) and refuse promotion when the
    /// elastic whole-bank budget is 1 byte or 1 tier block short.
    #[test]
    fn promote_prefill_preserves_elastic_home_bank_short_context_whole_residency() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, MemoryBudget, PlanForm,
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        // Use a single prefill promotion candidate above 512 (`context_limit = 576`),
        // `qwen4exp(8, 128)` with `intermediate = 1024` (total bank ~1.5 GiB, ~13× `tier_block`),
        // and `conversations = 160` (4 attention layers -> full-context KV `K` ~320 MiB),
        // satisfying `2 * tier_block < K < bank_span + tier_block` with wide margin so
        // `req_576 - tier_block` still fits the 512-row floor while `req_576 < full_512_bytes`.
        let mut definition = magnitude_executor::fixtures::qwen4exp_fixture_definition_of(8, 128);
        definition.decoder.context_limit = 576;
        let wide_intermediate = 1024u64;
        for block in &mut definition.decoder.blocks {
            for sublayer in &mut block.sublayers {
                if let magnitude_family_contracts::Operator::RoutedFfn(ref mut ffn) = sublayer.op {
                    ffn.intermediate = wide_intermediate;
                    if let magnitude_family_contracts::FeedForwardUp::Gated {
                        ref mut gate,
                        ref mut up,
                        ..
                    } = ffn.expert_up
                    {
                        gate.shape[1] = wide_intermediate;
                        up.shape[1] = wide_intermediate;
                    }
                    ffn.expert_down.shape[2] = wide_intermediate;
                }
            }
        }
        let model = crate::options::ModelPolicy::default()
            .resolve(&definition)
            .unwrap();
        let package = magnitude_executor::fixtures::streamed_experts_manifest(&definition);
        let (_, mut ranks) = two_gpu_selected_with_low_gpu0(false);
        let selected = ranks.pop().unwrap();
        let mut service = crate::options::standard_service_limits();
        service.conversations = std::num::NonZeroUsize::new(160).unwrap();
        let manifest = ExecutionManifest::new(
            package,
            definition,
            model,
            service,
            ExecutionPath::Native,
            DeviceRequest::Selector(selected.info.selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let meas_costs = magnitude_executor::assessment::synthetic::costs();
        let streamed_figures = magnitude_executor::assessment::StreamedFigures {
            read: magnitude_cost_model::ReadLine::new(1e-5, 1.0 / 5e9).unwrap(),
            memory: Some(1.0 / 60e9),
            site: None,
            convert: Some(0.0),
            transfer: Some(magnitude_cost_model::ReadLine::new(5e-6, 1.0 / 50e9).unwrap()),
            routed_zerocopy: Some(1.0 / 45e9),
            sm_pull_bulk: None,
            transfer_stall_share: Some(0.05),
            tier_copy: None,
        };
        let samples = |_: &ExecutionPlanDraft| {
            Priced::Measured(magnitude_executor::assessment::synthetic::plan_prices_with_figures(
                meas_costs.clone(),
                streamed_figures.clone(),
            ))
        };

        // Measure full-context whole-bank 512 bytes on a roomy budget, then size
        // `probe_budget` just below it so `base_512` is an elastic home-bank
        // (`!bank.whole() && bank.may_hold_homes()`).
        let mut base_manifest = manifest.clone();
        base_manifest.service.prefill = PrefillAllowance::Explicit(512);
        let roomy = MemoryBudget::fixed(24 << 30, Some(64 << 30));
        let (roomy_512, form) = plan_banked_with_prices::<AssessmentMemoryCharge>(
            &base_manifest,
            &selected,
            plan_resident(&base_manifest, &selected).unwrap(),
            Some(PlanForm::Streamed),
            &roomy,
            &samples,
        )
        .unwrap();
        assert_eq!(form, PlanForm::Streamed);
        let roomy_bank = roomy_512.draft().load().expert_bank().unwrap();
        let tier_block = roomy_bank.tier_block_bytes(magnitude_executor::BankTier::Bank);
        assert!(tier_block > 0, "elastic home-bank must have positive tier_block_bytes");
        let full_512_bytes = (24u64 << 30)
            .checked_sub(roomy.room(roomy_512.draft(), roomy_512.charge()).unwrap())
            .unwrap();

        let probe_budget = MemoryBudget::fixed(full_512_bytes - 1, Some(64 << 30));
        let (base_512, _) = plan_banked_with_prices::<AssessmentMemoryCharge>(
            &base_manifest,
            &selected,
            plan_resident(&base_manifest, &selected).unwrap(),
            Some(PlanForm::Streamed),
            &probe_budget,
            &samples,
        )
        .unwrap();
        let base_bank = base_512.draft().load().expert_bank().unwrap();
        assert!(
            !base_bank.whole() && base_bank.may_hold_homes(),
            "tight discrete budget must yield an elastic home-bank (slots={}, max_slots={}, ceiling={})",
            base_bank.slots,
            base_bank.max_slots(),
            base_bank.ceiling
        );

        let base_prices = samples(base_512.draft());
        let promoted_probe = promote_prefill(
            &manifest,
            &selected,
            &samples,
            &base_prices,
            Some(PlanForm::Streamed),
            base_512.clone(),
            &probe_budget,
            &|_| Ok(()),
        );
        let promoted_rows = promoted_probe.draft().policy().limits().max_prefill_rows;
        assert_eq!(
            promoted_rows, 576,
            "probe budget ({full_512_bytes}-1, tier_block={tier_block}) must promote from 512 to 576 when short-context whole-bank fits"
        );
        let req_512 = base_512
            .draft()
            .short_context_whole_bank_required_bytes(base_512.charge())
            .unwrap()
            .expect("base elastic home-bank requirement");
        let req_promoted = promoted_probe
            .draft()
            .short_context_whole_bank_required_bytes(promoted_probe.charge())
            .unwrap()
            .expect("promoted elastic home-bank requirement");
        assert!(
            req_promoted > req_512,
            "promoted class ({promoted_rows} rows: {req_promoted} B) must exceed 512-row requirement ({req_512} B)"
        );

        let mut cand_manifest = manifest.clone();
        cand_manifest.service.prefill = PrefillAllowance::Explicit(576);
        let run_promote = |avail: u64| {
            let budget = MemoryBudget::fixed(avail, Some(64 << 30));
            let (base, _) = plan_banked_with_prices::<AssessmentMemoryCharge>(
                &base_manifest,
                &selected,
                plan_resident(&base_manifest, &selected).unwrap(),
                Some(PlanForm::Streamed),
                &budget,
                &samples,
            )
            .unwrap();
            let bank = base.draft().load().expert_bank().unwrap();
            assert!(
                !bank.whole() && bank.may_hold_homes(),
                "512-row baseline must remain an elastic home-bank at avail={avail}"
            );
            // Verify 576 itself is still admissible at `avail` with identical
            // short-context whole-bank requirement and strictly better prefill
            // cost, so refusal at `req_promoted - 1` and `req_promoted - tier_block`
            // is caused strictly by the V5 promotion gate (not admission or pass drift).
            let cand_resident = plan_resident(&cand_manifest, &selected).unwrap();
            let cand_prices = samples(&cand_resident);
            let cand = cand_resident
                .streaming::<AssessmentMemoryCharge>(
                    &cand_manifest.definition,
                    cand_manifest.model.weight_bound,
                    &cand_prices,
                    &budget,
                )
                .and_then(|short| short.streamed(&cand_manifest.definition, &cand_prices, &budget))
                .unwrap_or_else(|e| panic!("576-row candidate must fit mandatory floor at avail={avail}: {e:?}"));
            assert_eq!(
                cand.draft().policy().limits().max_prefill_rows,
                576,
                "576-row candidate must not step down at avail={avail}"
            );
            assert_eq!(
                cand.draft()
                    .short_context_whole_bank_required_bytes(cand.charge())
                    .unwrap(),
                Some(req_promoted),
                "recomputed 576-row short-context whole-bank requirement must stay invariant at avail={avail}"
            );
            let prices = samples(base.draft());
            let base_cost = prices
                .measured()
                .unwrap()
                .streamed_prefill_costs(
                    base.draft(),
                    &manifest.definition,
                    base.charge().held_pass.get() as u64,
                )
                .unwrap()
                .measured()
                .copied()
                .unwrap();
            let cand_cost = cand_prices
                .measured()
                .unwrap()
                .streamed_prefill_costs(
                    cand.draft(),
                    &cand_manifest.definition,
                    cand.charge().held_pass.get() as u64,
                )
                .unwrap()
                .measured()
                .copied()
                .unwrap();
            assert!(
                streamed_prefill_cost_improves(base_cost, cand_cost),
                "576-row candidate must improve prefill without regressing decode at avail={avail} (base={base_cost:?}, cand={cand_cost:?})"
            );
            promote_prefill(
                &manifest,
                &selected,
                &samples,
                &prices,
                Some(PlanForm::Streamed),
                base,
                &budget,
                &|_| Ok(()),
            )
            .draft()
            .policy()
            .limits()
            .max_prefill_rows
        };

        // 1. Exact tight-fit control: budget == req_promoted -> ADMITS 576.
        assert_eq!(
            run_promote(req_promoted),
            576,
            "exact tight fit including 2 * tier_block_bytes must admit promotion to 576"
        );

        // 2. One-byte-less control: budget == req_promoted - 1 -> REFUSES 576, stays at 512.
        assert_eq!(
            run_promote(req_promoted - 1),
            512,
            "one byte short of 576-row short-context whole-bank budget + 2 * tier_block_bytes must refuse promotion and stay at 512"
        );

        // 3. One-block-less control: budget == req_promoted - tier_block -> REFUSES 576, stays at 512.
        assert_eq!(
            run_promote(req_promoted - tier_block),
            512,
            "one tier_block_bytes short must refuse promotion and stay at 512"
        );
    }

    #[test]
    fn plan_prices_requires_calibrated_device_physics_and_prices_without_missing_launch() {
        use magnitude_executor::assessment::synthetic;
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let release = platform::ReleaseRate::of_machine(None);
        let selected = platform::select_device(
            &catalog,
            magnitude_executor::ExecutionPath::Native,
            platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
            &release,
        )
        .unwrap();
        let device = catalog
            .open(catalog.resolve(selected.info.selector()).unwrap())
            .unwrap();
        let definition = magnitude_executor::fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default()
            .resolve(&definition)
            .unwrap();
        let manifest = ExecutionManifest::new(
            magnitude_executor::fixtures::tiny_manifest(&definition),
            definition.clone(),
            model,
            crate::options::standard_service_limits(),
            magnitude_executor::ExecutionPath::Native,
            platform::DeviceRequest::Selector(selected.info.selector()),
            None,
            None,
            release,
        )
        .unwrap();
        let resident = plan_resident(&manifest, &selected).unwrap();
        let measurements = Measurements::Measured {
            costs: std::sync::Arc::new(synthetic::costs()),
            records: std::sync::Arc::default(),
            pending: false,
            streamed: Priced::Measured(synthetic::streamed_figures()),
            physics: None,
        };

        // Without calibrated DevicePhysics, `plan_prices` refuses cleanly as `Unavailable`
        // rather than smuggling a `QuoteTarget::LegalityOnly` snapshot (`missing_launch = true`).
        assert!(
            matches!(plan_prices(&measurements, &resident, None), Priced::Unavailable(_)),
            "uncalibrated plan_prices must stay Priced::Unavailable"
        );

        // With verified calibrated `DevicePhysics`, `plan_prices_with_physics` returns
        // `Priced::Measured(PlanPrices)` using `QuoteTarget::Calibrated` (`missing_launch = false`),
        // so launch quoting never fails with `MissingServiceRates::LAUNCH`.
        let Priced::Measured(priced) = plan_prices_with_physics(
            &measurements,
            &resident,
            Some(device.device_physics()),
            None,
        ) else {
            panic!("calibrated DevicePhysics must yield Priced::Measured(PlanPrices)");
        };
        let prefill = priced.resident_prefill_costs(&resident, &definition, 1);
        assert!(
            !matches!(
                prefill,
                Err(PlanError::Unavailable(ref msg)) if msg.contains("launch_overhead_us")
            ),
            "calibrated plan prices must never fail with missing launch_overhead_us, got {prefill:?}"
        );
        if let Ok(Priced::Measured(cost)) = prefill {
            assert!(cost.decode_step_s.is_finite() && cost.decode_step_s > 0.0);
            assert!(cost.prefill_prompt_s.is_finite() && cost.prefill_prompt_s > 0.0);
        }

        // Swapped physical identity fails closed as `Priced::Unavailable`.
        let (_, caps, limits, dialect, hierarchy) =
            seismic::step::assessment::device_spec_from_topology(&selected.info).into_parts();
        let wrong_spec = seismic::DeviceSpec::try_new(
            seismic::PhysicalIdentity::Registry(u64::MAX - 1),
            caps,
            limits,
            dialect,
            hierarchy,
        )
        .unwrap();
        let wrong_physics = std::sync::Arc::new(
            seismic::DevicePhysics::test_fixture(&wrong_spec, |_| Ok(1.0)).unwrap(),
        );
        assert!(
            matches!(
                plan_prices_with_physics(&measurements, &resident, Some(&wrong_physics), None),
                Priced::Unavailable(_)
            ),
            "mismatched physical DevicePhysics identity must fail closed as Priced::Unavailable"
        );
    }
}

