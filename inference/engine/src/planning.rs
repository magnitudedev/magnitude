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
    assessment::{launch_prices, ExecutorCosts, Priced},
};
use magnitude_scheduler::ServiceLimits;
use seismic::Devices;
use std::fmt;

pub use magnitude_executor::mesh::sharded_mesh_unsupported_feature;
pub use magnitude_executor::platform::same_device_model;

#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionPlanningError {
    /// The service's token allowance needs more rows than one launch class admits.
    LaunchRows { required: usize, admitted: usize },
    /// The policy exports logits for more rows than one launch carries.
    LogitsRows { required: usize, admitted: usize },
    /// The execution planner rejected the model on this device.
    Plan(PlanError),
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
        }
    }
}

impl std::error::Error for ExecutionPlanningError {}

/// Select the manifest's device as a load and its preview do, measuring
/// nothing: what its graphs hold is the measurement job's point, read from
/// its kernel cache's records, its backend's bound until stored there
/// (`platform::select_recorded`).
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

pub const PROMOTED_PREFILL_ROWS: [usize; 3] = [4096, 2048, 1024];

/// Only [`PrefillAllowance::Auto`] on CUDA and Metal promotes; explicit
/// prefill budgets (including explicit 512) and other backends preserve the
/// requested token allowance verbatim.
pub const fn prefill_promotes(backend: seismic::BackendName, prefill: PrefillAllowance) -> bool {
    matches!(prefill, PrefillAllowance::Auto)
        && matches!(backend, seismic::BackendName::Cuda | seismic::BackendName::Metal)
}

fn widens_prefill_alone(
    base: &ExecutionPlanDraft,
    promoted: &ExecutionPlanDraft,
    rows: usize,
) -> bool {
    let (held, limits) = (base.policy().limits(), promoted.policy().limits());
    let whole_bank = |plan: &ExecutionPlanDraft| plan.load().expert_bank().map(|bank| bank.whole());
    limits.max_prefill_rows == rows
        && limits.max_drafting_slots == held.max_drafting_slots
        && promoted.policy().method() == base.policy().method()
        && promoted.programs().target().embedding() == base.programs().target().embedding()
        && whole_bank(promoted) == whole_bank(base)
}

fn serves_beside_whole_bank<C: HeldCharge>(
    whole: &ChargedDraft<C>,
    budget: &MemoryBudget,
) -> Result<bool, ExecutionPlanningError> {
    let Some(bank) = whole.draft().load().expert_bank() else {
        return Ok(true);
    };
    let fit = budget
        .for_elastic_bank()
        .fit_whole_resident(whole.draft(), whole.charge(), bank.places)
        .map_err(ExecutionPlanningError::Plan)?;
    Ok(fit.short.is_none())
}

/// Promote a whole-resident load's `max_launch_rows` and `max_prefill_rows` on
/// CUDA and Metal to the largest of [`PROMOTED_PREFILL_ROWS`] that
/// [`widens_prefill_alone`] and [`serves_beside_whole_bank`], keeping the auto
/// 512-row plan if none does.
///
/// No further headroom is kept for the wider workspace: `prefill_arena` is
/// elastic, and each prefill launches the widest row class that fits beside
/// saved prompts and a resident bank (`ExecutorDomain::fitting_prefill_rows`).
fn promote_whole_prefill<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    measurements: &Measurements,
    whole: ChargedDraft<C>,
    budget: &MemoryBudget,
    check_recording: &impl Fn(&ChargedDraft<C>) -> Result<(), ExecutionPlanningError>,
) -> Result<ChargedDraft<C>, ExecutionPlanningError> {
    check_recording(&whole)?;
    let current_rows = whole.draft().policy().limits().max_prefill_rows;
    if !prefill_promotes(selected.info.backend(), manifest.service.prefill) {
        return Ok(whole);
    }
    for rows in PROMOTED_PREFILL_ROWS {
        if rows <= current_rows {
            break;
        }
        let mut promoted_manifest = manifest.clone();
        promoted_manifest.service.prefill = PrefillAllowance::Explicit(rows);
        let Ok(promoted_resident) = plan_resident(&promoted_manifest, selected) else {
            continue;
        };
        let promoted_prices = plan_prices(measurements, &promoted_resident);
        if let Ok(Placed::Whole(promoted_whole)) = promoted_resident.placed(
            &promoted_manifest.definition,
            promoted_manifest.model.weight_bound,
            &promoted_prices,
            budget,
        ) {
            if widens_prefill_alone(whole.draft(), promoted_whole.draft(), rows)
                && serves_beside_whole_bank(&promoted_whole, budget)?
                && check_recording(&promoted_whole).is_ok()
            {
                return Ok(promoted_whole);
            }
        }
    }
    Ok(whole)
}

/// Minimum committed resident expert slots a 512-row streamed bank must hold
/// before auto prefill promotion considers larger chunk sizes (`4096`/`2048`/`1024`),
/// ensuring tight-VRAM streamed caps never trade away a small expert bank.
pub const STREAMED_PREFILL_MIN_BASE_SLOTS: u64 = 64;

/// Minimum number of prompt chunks (`ExpertBankPlan::places`) a streamed load
/// keeps across its context window so the expert-streaming conveyor overlaps
/// PCIe transfers with GPU compute instead of collapsing to a serialized chunk.
pub const STREAMED_PREFILL_MIN_PLACES: u64 = 4;

/// Whether a 512-row streamed bank on `backend` with `base_slots` resident
/// slots out of `ceiling` is eligible for auto prefill chunk promotion.
pub const fn streamed_prefill_eligible(
    backend: seismic::BackendName,
    prefill: PrefillAllowance,
    base_slots: u64,
    ceiling: u64,
) -> bool {
    matches!(prefill, PrefillAllowance::Auto)
        && matches!(
            backend,
            seismic::BackendName::Cuda | seismic::BackendName::Metal | seismic::BackendName::Cpu
        )
        && base_slots >= STREAMED_PREFILL_MIN_BASE_SLOTS
        && base_slots * 2 >= ceiling
}

/// Largest candidate prefill chunk (`2048` or `1024`) given the 512-row bank's
/// `base_places` that still leaves at least [`STREAMED_PREFILL_MIN_PLACES`]
/// pipeline places.
pub const fn streamed_prefill_max_rows(current_rows: usize, base_places: u64) -> usize {
    let scale = (base_places / STREAMED_PREFILL_MIN_PLACES) as usize;
    let cap = current_rows.saturating_mul(scale);
    if cap >= 2048 {
        2048
    } else if cap >= 1024 {
        1024
    } else {
        current_rows
    }
}

/// Whether a promoted streamed bank retains at least 90% of the 512-row plan's
/// resident VRAM slots, preserves full host-tier slot coverage (never dropping
/// any host-tier slots and risking new file misses), keeps at least
/// [`STREAMED_PREFILL_MIN_PLACES`] pipeline places, and stays at or above the
/// bank's minimum progress floor (`ExpertBankPlan::floor`).
pub const fn streamed_prefill_retains_bank(
    base_slots: u64,
    base_host_slots: u64,
    promoted_slots: u64,
    promoted_host_slots: u64,
    promoted_floor: u64,
    promoted_places: u64,
) -> bool {
    promoted_places >= STREAMED_PREFILL_MIN_PLACES
        && promoted_slots >= promoted_floor
        && promoted_slots * 10 >= base_slots * 9
        && promoted_host_slots >= base_host_slots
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

/// When a streamed load on CUDA, Metal, or CPU holds an ample resident expert
/// bank under `PrefillAllowance::Auto`, promote `max_launch_rows` and
/// `max_prefill_rows` to the largest of `2048`, `1024` that keeps at least
/// [`STREAMED_PREFILL_MIN_PLACES`] pipeline places across context, fits
/// `budget` while retaining >= 90% of VRAM expert slots and 100% of host-tier
/// slots, stays at or above the bank's minimum progress floor, AND strictly
/// improves measured prefill cost without regressing measured decode cost
/// under [`PlanPrices::streamed_prefill_costs`]. Any adverse or unmeasured
/// tradeoff retains the baseline.
fn promote_streamed_prefill<C: HeldCharge>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    measurements: &Measurements,
    base_prices: &Priced<PlanPrices>,
    form: Option<PlanForm>,
    streamed: ChargedDraft<C>,
    budget: &MemoryBudget,
    check_recording: &impl Fn(&ChargedDraft<C>) -> Result<(), ExecutionPlanningError>,
) -> ChargedDraft<C> {
    let current_rows = streamed.draft().policy().limits().max_prefill_rows;
    let Some(base_bank) = streamed.draft().load().expert_bank() else {
        return streamed;
    };
    let (base_slots, base_host_slots, base_ceiling, base_places) = (
        base_bank.slots,
        base_bank.host_slots,
        base_bank.ceiling,
        base_bank.places,
    );
    if !streamed_prefill_eligible(
        selected.info.backend(),
        manifest.service.prefill,
        base_slots,
        base_ceiling,
    ) {
        return streamed;
    }
    let refused = |rows: usize, reason: std::fmt::Arguments<'_>| {
        tracing::info!("prompt launches stay at {current_rows} rows, not {rows}: {reason}");
    };
    // An elastic bank that reaches `max_slots` beside a short context runs it
    // at full `RunStage::Resident` speed (zero streaming misses to amortize).
    // A promotion keeps that beside the arena of its wider launches.
    let short_slots =
        |plan: &ChargedDraft<C>| plan.draft().short_context_slots(plan.charge(), budget);
    let base_short_slots = match short_slots(&streamed) {
        Ok(slots) => slots,
        Err(error) => {
            refused(PROMOTED_PREFILL_ROWS[2], format_args!("{error}"));
            return streamed;
        }
    };
    let base_elastic_home = !base_bank.whole() && base_short_slots == Some(base_bank.max_slots());
    let max_rows = if base_elastic_home && base_places >= 8 * STREAMED_PREFILL_MIN_PLACES {
        PROMOTED_PREFILL_ROWS[0]
    } else {
        streamed_prefill_max_rows(current_rows, base_places)
    };
    if max_rows <= current_rows {
        refused(PROMOTED_PREFILL_ROWS[2], format_args!("{base_places} places chain a prompt"));
        return streamed;
    }
    let unpriced = |rows| refused(rows, format_args!("the plan has no measured price"));
    let Priced::Measured(base_plan_prices) = base_prices else {
        unpriced(max_rows);
        return streamed;
    };
    let base_held_pass = streamed.charge().held_pass.get() as u64;
    let Ok(Priced::Measured(base_costs)) = base_plan_prices.streamed_prefill_costs(
        streamed.draft(),
        &manifest.definition,
        base_held_pass,
    ) else {
        unpriced(max_rows);
        return streamed;
    };
    for rows in PROMOTED_PREFILL_ROWS {
        if rows > max_rows || rows <= current_rows {
            continue;
        }
        let mut promoted_manifest = manifest.clone();
        promoted_manifest.service.prefill = PrefillAllowance::Explicit(rows);
        let promoted_resident = match plan_resident(&promoted_manifest, selected) {
            Ok(resident) => resident,
            Err(error) => {
                refused(rows, format_args!("{error}"));
                continue;
            }
        };
        let promoted_prices = plan_prices(measurements, &promoted_resident);
        let Priced::Measured(promoted_plan_prices) = &promoted_prices else {
            unpriced(rows);
            continue;
        };
        let promoted_short = match form {
            Some(PlanForm::Streamed) => promoted_resident
                .streaming(&promoted_manifest.definition, promoted_manifest.model.weight_bound, budget)
                .ok(),
            _ => match promoted_resident.placed(
                &promoted_manifest.definition,
                promoted_manifest.model.weight_bound,
                &promoted_prices,
                budget,
            ) {
                Ok(Placed::Short(short)) => Some(short),
                _ => None,
            },
        };
        let Some(promoted_short) = promoted_short else {
            refused(rows, format_args!("no streamed plan fits the budget"));
            continue;
        };
        let promoted_streamed = match promoted_short.streamed(
            &promoted_manifest.definition,
            &promoted_prices,
            budget,
        ) {
            Ok(streamed) => streamed,
            Err(error) => {
                refused(rows, format_args!("{error}"));
                continue;
            }
        };
        let Some(promoted_bank) = promoted_streamed.draft().load().expert_bank() else {
            continue;
        };
        if base_bank.whole() && !promoted_bank.whole()
            || !streamed_prefill_retains_bank(
                base_slots,
                base_host_slots,
                promoted_bank.slots,
                promoted_bank.host_slots,
                promoted_bank.floor(),
                promoted_bank.places,
            )
        {
            refused(
                rows,
                format_args!(
                    "the bank keeps {} of {base_slots} slots and {} of {base_host_slots} host slots, {} places",
                    promoted_bank.slots, promoted_bank.host_slots, promoted_bank.places,
                ),
            );
            continue;
        }
        match short_slots(&promoted_streamed) {
            Ok(slots) if slots >= base_short_slots => {}
            Ok(slots) => {
                refused(
                    rows,
                    format_args!(
                        "a short prompt leaves the bank {} of {} slots",
                        slots.unwrap_or(0),
                        base_short_slots.unwrap_or(0),
                    ),
                );
                continue;
            }
            Err(error) => {
                refused(rows, format_args!("{error}"));
                continue;
            }
        }
        if let Err(error) = check_recording(&promoted_streamed) {
            refused(rows, format_args!("{error}"));
            continue;
        }
        let promoted_held_pass = promoted_streamed.charge().held_pass.get() as u64;
        let Ok(Priced::Measured(promoted_costs)) = promoted_plan_prices.streamed_prefill_costs(
            promoted_streamed.draft(),
            &promoted_manifest.definition,
            promoted_held_pass,
        ) else {
            unpriced(rows);
            continue;
        };
        // Both plans run short contexts from a resident bank (zero
        // short-context decode delta between them); allow prefill promotion
        // when full-context worst-case streamed decode cost stays within 5%.
        let valid = |v: f64| v.is_finite() && v > 0.0;
        let elastic_home_upgrade = base_elastic_home
            && valid(base_costs.decode_step_s)
            && valid(base_costs.prefill_prompt_s)
            && valid(promoted_costs.decode_step_s)
            && valid(promoted_costs.prefill_prompt_s)
            && promoted_costs.prefill_prompt_s < base_costs.prefill_prompt_s
            && promoted_costs.decode_step_s <= base_costs.decode_step_s * 1.05;
        if streamed_prefill_cost_improves(base_costs, promoted_costs) || elastic_home_upgrade {
            return promoted_streamed;
        }
        refused(rows, format_args!("priced {promoted_costs:?} against {base_costs:?}"));
    }
    streamed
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
    let prices = plan_prices(measurements, &resident);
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
    let short = match form {
        None => match resident
            .placed(&manifest.definition, manifest.model.weight_bound, &prices, budget)
            .map_err(ExecutionPlanningError::Plan)?
        {
            Placed::Whole(whole) => {
                let whole = promote_whole_prefill(
                    manifest,
                    selected,
                    measurements,
                    whole,
                    budget,
                    &check_recording,
                )?;
                return Ok((whole, PlanForm::Whole));
            }
            Placed::Short(short) => short,
        },
        Some(PlanForm::Whole) => match resident
            .placed(&manifest.definition, manifest.model.weight_bound, &prices, budget)
            .map_err(ExecutionPlanningError::Plan)?
        {
            Placed::Whole(whole) => {
                let whole = promote_whole_prefill(
                    manifest,
                    selected,
                    measurements,
                    whole,
                    budget,
                    &check_recording,
                )?;
                return Ok((whole, PlanForm::Whole));
            }
            Placed::Short(short) => {
                return Err(ExecutionPlanningError::Plan(short.whole_short_error()));
            }
        },
        Some(PlanForm::Streamed) => resident
            .streaming(&manifest.definition, manifest.model.weight_bound, budget)
            .map_err(ExecutionPlanningError::Plan)?,
    };
    let streamed = short
        .streamed(&manifest.definition, &prices, budget)
        .map_err(ExecutionPlanningError::Plan)?;
    let streamed = promote_streamed_prefill(
        manifest,
        selected,
        measurements,
        &prices,
        form,
        streamed,
        budget,
        &check_recording,
    );
    Ok((streamed, PlanForm::Streamed))
}

/// The prices a plan of `definition` as `plan` (its plan before any bank)
/// settles its held pass on (`PlanPrices`): the executor's costs and the
/// streamed figures `measurements` hold, and its decode on those costs in
/// each form, `plan`'s and the banked plan's streamed form's
/// (`assessment::launch_prices`, `LaunchPrices::launch`). Pending or unavailable as the measurements
/// or their streamed figures are: a plan that holds a bank waits for them.
pub fn plan_prices(measurements: &Measurements, plan: &ExecutionPlanDraft) -> Priced<PlanPrices> {
    match measurements {
        Measurements::Pending(pending) => Priced::Pending(pending.clone()),
        Measurements::Unavailable { reason } => Priced::Unavailable(reason.clone()),
        Measurements::Measured { costs, streamed, .. } => streamed.as_ref().and_then(|figures| {
            let (resident, steps) = (plan.clone(), ExecutorCosts::clone(costs));
            Priced::Measured(PlanPrices::new(
                ExecutorCosts::clone(costs),
                *figures,
                Box::new(move |definition, banked| {
                    let prices = launch_prices(definition, &resident, banked, &steps)?;
                    Ok(Box::new(move |rows, depth| Ok(prices.launch(rows, depth)?)))
                }),
            ))
        }),
    }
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

/// The resource limits a load of this manifest plans for, encoding images of
/// at most `image_cells` cells.
fn resource_limits(
    service: &ServiceLimits,
    model: &ResolvedModelPolicy,
    image_cells: usize,
    backend: seismic::BackendName,
) -> Result<ResourceLimits, ExecutionPlanningError> {
    let max_launch_rows = service.launch_rows();
    // Larger prefill classes have a served gain and VRAM headroom gate on
    // CUDA and Metal. Other backends retain their 512-row admission bound.
    let admitted = match backend {
        seismic::BackendName::Cuda | seismic::BackendName::Metal => MAX_CLASS_ROWS,
        _ => 512,
    };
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
/// [`magnitude_executor::MeshShardPlan`], and for `P == 1` its [`ChargedDraft`]
/// (`None` for `P >= 2`, where each rank plans its own sliced shard so models
/// that fit only in aggregate across GPUs never fail unsliced rank-0 planning).
pub struct MeshExecutionPlan<C: HeldCharge> {
    pub devices: Vec<SelectedDevice>,
    pub budget: magnitude_executor::MeshBudget,
    pub placement: magnitude_cost_model::PlacementPlan,
    pub shards: magnitude_executor::MeshShardPlan,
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

fn auto_mesh_backend_rank(b: seismic::BackendName) -> u8 {
    match b {
        seismic::BackendName::Cuda => 3,
        seismic::BackendName::Metal => 2,
        seismic::BackendName::Vulkan => 1,
        seismic::BackendName::Cpu => 0,
    }
}

fn auto_mesh_cap_score(ex: &seismic::Executor) -> (u64, u64, u8) {
    let props = ex
        .properties()
        .map(|p| seismic::device::UniversalGpuProperties::of(&p))
        .unwrap_or_else(|| seismic::device::UniversalGpuProperties::floor(ex.backend()));
    let units = props.units.max(1) as f64;
    let (bw_per_unit, flops_per_unit) = estimated_unit_rates(ex.backend(), ex.kind());
    (
        (units * flops_per_unit) as u64,
        (units * bw_per_unit) as u64,
        auto_mesh_backend_rank(ex.backend()),
    )
}

/// Deterministic ordered selectors for `DeviceSelection::AutoMesh` over `topology`.
/// Ties on capability score and device name break by stable physical identity
/// (`PhysicalIdentity`), then selector identity, never by discovery/probe order.
pub(crate) fn auto_mesh_selectors(
    topology: &seismic::DeviceTopology,
    backend: Option<seismic::BackendName>,
) -> Vec<seismic::ExecutorSelector> {
    let mut by_physical: std::collections::BTreeMap<
        Option<&seismic::PhysicalIdentity>,
        &seismic::Executor,
    > = std::collections::BTreeMap::new();
    for ex in topology.executors().iter().filter(|ex| {
        if platform::unusable_reason(ex).is_some() {
            return false;
        }
        match backend {
            Some(b) => {
                ex.backend() == b
                    && matches!(
                        ex.kind(),
                        seismic::ExecutorKind::DiscreteGpu | seismic::ExecutorKind::IntegratedGpu
                    )
            }
            None => ex.kind() == seismic::ExecutorKind::DiscreteGpu,
        }
    }) {
        let phys_id = topology
            .physical_device(ex.physical())
            .map(seismic::PhysicalDevice::identity);
        // Prefer the highest-priority native backend per physical GPU (e.g. CUDA
        // over Vulkan for the same NVIDIA GPU), breaking ties deterministically.
        let preference = |cand: &seismic::Executor| {
            (
                auto_mesh_backend_rank(cand.backend()),
                std::cmp::Reverse(selector_tie_key(cand.selector())),
            )
        };
        by_physical
            .entry(phys_id)
            .and_modify(|prev| {
                if preference(ex) > preference(prev) {
                    *prev = ex;
                }
            })
            .or_insert(ex);
    }
    let mut gpus: Vec<&seismic::Executor> = by_physical.into_values().collect();
    gpus.sort_by(|a, b| {
        (a.kind() != seismic::ExecutorKind::DiscreteGpu)
            .cmp(&(b.kind() != seismic::ExecutorKind::DiscreteGpu))
            .then_with(|| auto_mesh_cap_score(b).cmp(&auto_mesh_cap_score(a)))
            .then_with(|| a.name().cmp(b.name()))
            .then_with(|| physical_tie_key(topology, a).cmp(&physical_tie_key(topology, b)))
    });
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

fn safe_mesh_cap_score(ex: &seismic::Executor) -> (u64, u64, u8) {
    match ex.kind() {
        seismic::ExecutorKind::DiscreteGpu | seismic::ExecutorKind::IntegratedGpu => {
            auto_mesh_cap_score(ex)
        }
        _ => (0, 0, 0),
    }
}

/// Sort `AutoMesh`-selected devices deterministically by discrete priority,
/// capability score, effective stable VRAM descending, name, and stable
/// physical identity (`#868`).
pub(crate) fn sort_auto_mesh_selected(
    topology: &seismic::DeviceTopology,
    devices: &mut [SelectedDevice],
) {
    devices.sort_by(|a, b| {
        let a_vram = MemoryBudget::of_selected_stable(a).map_or(0, |mb| mb.available());
        let b_vram = MemoryBudget::of_selected_stable(b).map_or(0, |mb| mb.available());
        (a.info.kind() != seismic::ExecutorKind::DiscreteGpu)
            .cmp(&(b.info.kind() != seismic::ExecutorKind::DiscreteGpu))
            .then_with(|| safe_mesh_cap_score(&b.info).cmp(&safe_mesh_cap_score(&a.info)))
            .then_with(|| b_vram.cmp(&a_vram))
            .then_with(|| a.info.name().cmp(b.info.name()))
            .then_with(|| {
                physical_tie_key(topology, &a.info).cmp(&physical_tie_key(topology, &b.info))
            })
    });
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
            sort_auto_mesh_selected(&topology, &mut out);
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
    if device_count <= 6 {
        for len in 2..=device_count {
            push_subsets(0, device_count, len, &mut cur, &mut groups);
        }
    } else {
        push_subsets(0, device_count, 2, &mut cur, &mut groups);
        push_subsets(0, device_count, 3, &mut cur, &mut groups);
        for len in 4..=device_count {
            groups.push((0..len).collect());
        }
    }
    groups
}

/// Discover the strongest GPU-to-GPU interconnect reported by `topology` among `selected`.
pub fn topology_interconnect(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> Option<seismic::InterconnectKind> {
    if selected.len() < 2 {
        return None;
    }
    let selected_ids: Vec<seismic::ExecutorId> = selected.iter().map(|s| s.info.id()).collect();
    let selected_stores: Vec<seismic::StoreId> = selected
        .iter()
        .filter_map(|s| {
            s.info
                .paths(seismic::Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .map(seismic::AccessPath::store)
        })
        .collect();
    let mut best: Option<seismic::InterconnectKind> = None;
    for path in topology.transfer_paths() {
        let within_subset = selected_stores.len() < 2
            || (path.from() != path.to()
                && selected_stores.contains(&path.from())
                && selected_stores.contains(&path.to()));
        if within_subset && selected_ids.contains(&path.by()) {
            if let Some(kind) = path.interconnect() {
                best = Some(match (best, kind) {
                    (Some(seismic::InterconnectKind::NvLink), _)
                    | (_, seismic::InterconnectKind::NvLink) => seismic::InterconnectKind::NvLink,
                    (Some(seismic::InterconnectKind::PcieP2p), _)
                    | (_, seismic::InterconnectKind::PcieP2p) => seismic::InterconnectKind::PcieP2p,
                    _ => seismic::InterconnectKind::HostStaged,
                });
            }
        }
    }
    best.or(Some(seismic::InterconnectKind::HostStaged))
}

/// Derive a physics-scaled two-regime read-only [`magnitude_cost_model::LinkCurve`]
/// for a collective across `rank_count >= 2` ranks over `kind`.
///
/// Accounts for ring/tree hop latency scaling `(P - 1)` and algorithmic ring
/// bandwidth efficiency `P / (2 * (P - 1))`, plus shared host-bus contention
/// (`2 / P`) on host-staged PCIe fabrics.
pub fn topology_link_curve(
    kind: seismic::InterconnectKind,
    rank_count: usize,
) -> magnitude_cost_model::LinkCurve {
    use magnitude_cost_model::{
        InterconnectKind as CostInterconnect, LinkCurve, LinkRegime, LINK_REGIME_CROSSOVER_BYTES,
    };
    let p = rank_count.max(2) as f64;
    let ring_eff = p / (2.0 * (p - 1.0));
    match kind {
        seismic::InterconnectKind::NvLink => {
            let lat = 4e-6 * (1.0 + 0.5 * (p - 2.0));
            let bw = 200e9 * ring_eff;
            let submit = 8e-6 * (1.0 + 0.25 * (p - 2.0));
            LinkCurve::single_regime(CostInterconnect::NvLink, lat, bw, submit)
        }
        seismic::InterconnectKind::PcieP2p => {
            let dec_lat = 14e-6 * (p - 1.0);
            let dec_bw = 20e9 * ring_eff;
            let pre_lat = 18e-6 * (p - 1.0);
            let pre_bw = 24e9 * ring_eff;
            let submit = 15e-6 * (p / 2.0);
            LinkCurve::two_regime(
                CostInterconnect::PcieP2p,
                LINK_REGIME_CROSSOVER_BYTES,
                LinkRegime::new(dec_lat, dec_bw),
                LinkRegime::new(pre_lat, pre_bw),
                submit,
            )
        }
        seismic::InterconnectKind::HostStaged => {
            let host_share = 2.0 / p;
            let dec_lat = 20e-6 * (p - 1.0);
            let dec_bw = 12e9 * host_share;
            let pre_lat = 24e-6 * (p - 1.0);
            let pre_bw = 14e9 * host_share;
            let submit = 18e-6 * (p / 2.0);
            LinkCurve::two_regime(
                CostInterconnect::HostStaged,
                LINK_REGIME_CROSSOVER_BYTES,
                LinkRegime::new(dec_lat, dec_bw),
                LinkRegime::new(pre_lat, pre_bw),
                submit,
            )
        }
    }
}

/// Build read-only topology-derived link curves (opening no device) for preview and assessment.
///
/// When `auto_mesh` is `true`, enumerates `k`-of-`N` candidate subsets (`2..=N`)
/// via [`candidate_mesh_groups`] with per-subset interconnect detection and
/// rank-scaled [`topology_link_curve`]s so `solve_placement` compares `P = 1..=N`.
pub fn topology_group_links_for(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
    auto_mesh: bool,
) -> std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve> {
    let mut out = std::collections::BTreeMap::new();
    for group in candidate_mesh_groups(selected.len(), auto_mesh) {
        let sub_selected: Vec<SelectedDevice> =
            group.iter().map(|&idx| selected[idx].clone()).collect();
        let kind = topology_interconnect(topology, &sub_selected)
            .unwrap_or(seismic::InterconnectKind::HostStaged);
        out.insert(group.clone(), topology_link_curve(kind, group.len()));
    }
    out
}

/// Build read-only topology-derived link curve for the full explicit group `[0..selected.len()]`.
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
    if placement.break_even.single_gpu_fits {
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

fn attention_layer_geometry(
    attn: &magnitude_family_contracts::Attention,
) -> magnitude_cost_model::AttentionLayerGeometry {
    let (query_row_stride, query_keys_absorbed) = match &attn.query_keys {
        magnitude_family_contracts::QueryKeys::Direct => {
            let mult = if matches!(
                attn.gate,
                magnitude_family_contracts::AttentionGate::Interleaved { .. }
            ) {
                2
            } else {
                1
            };
            (attn.width.saturating_mul(mult), false)
        }
        magnitude_family_contracts::QueryKeys::Absorbed { width, .. } => (*width, true),
    };
    let grouped_output = match &attn.output {
        magnitude_family_contracts::OutputProjection::Full(_) => None,
        magnitude_family_contracts::OutputProjection::GroupedLowRank { groups, rank, .. } => {
            Some((*groups, *rank))
        }
    };
    magnitude_cost_model::AttentionLayerGeometry {
        q_heads: attn.heads,
        kv_heads: attn.kv_heads,
        head_dim: attn.width,
        query_row_stride,
        query_keys_absorbed,
        grouped_output,
    }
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

fn visit_block_operators<'a>(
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
    let mut dense_ffn_matrices: u64 = 3;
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
                let spec = attention_layer_geometry(attn);
                if !distinct_attn.contains(&spec) {
                    distinct_attn.push(spec);
                }
            }
            magnitude_family_contracts::Operator::DenseFfn(dense) => {
                block_has_dense_ffn = true;
                block_has_ffn = true;
                if dense_ffn_intermediate.is_none() {
                    dense_ffn_intermediate = Some(dense.intermediate);
                    dense_ffn_matrices = match dense.up {
                        magnitude_family_contracts::FeedForwardUp::Plain { .. } => 2,
                        magnitude_family_contracts::FeedForwardUp::Gated { .. } => 3,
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
    geom.head_dim = Some(head_dim);
    geom.attention_layers = distinct_attn;
    geom.tied_embeddings = decoder.exit.output.name == decoder.entry.embedding.name;
    geom.ffn_matrices = dense_ffn_matrices;
    if let Some(r) = routed {
        let expert_matrices = match r.expert_up {
            magnitude_family_contracts::FeedForwardUp::Plain { .. } => 2u64,
            magnitude_family_contracts::FeedForwardUp::Gated { .. } => 3u64,
        };
        let expert_hidden = r.expert_hidden(hidden);
        let mut moe = magnitude_cost_model::MoeGeometry::resident(
            r.experts,
            r.selected,
            expert_hidden,
            r.intermediate,
            weight_bytes_per_elem,
        );
        moe.expert_matrices = expert_matrices;
        moe.latent_width = r.latent.as_ref().map_or(0, |l| l.width);
        moe.expert_bytes = ((expert_matrices as f64
            * expert_hidden as f64
            * r.intermediate as f64
            * weight_bytes_per_elem)
            .ceil() as u64)
            .max(1);
        geom.moe = Some(moe);
        if let Some(shared) = &r.shared {
            geom.moe_shared_intermediate = shared.intermediate;
            geom.moe_shared_matrices = match shared.up {
                magnitude_family_contracts::FeedForwardUp::Plain { .. } => 2,
                magnitude_family_contracts::FeedForwardUp::Gated { .. } => 3,
            };
        } else {
            geom.moe_shared_intermediate = 0;
        }
        if dense_ffn_layers > 0 {
            geom.dense_ffn_layers = Some(dense_ffn_layers);
        }
    }
    let mut seen_mixer_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_dense_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_routed_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_shared_ffn_blocks: HashSet<Vec<WeightStorageKey<'_>>> = HashSet::new();
    let mut seen_recurrent_weights: HashSet<WeightStorageKey<'_>> = HashSet::new();

    let mut rec_layers = 0u64;
    let mut rec_first: Option<(u64, u64, u64, u64, u64, bool, bool, bool)> = None;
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
                    let dk = delta.width;
                    let dv = delta.value_width();
                    let p_steps = delta.householder_steps;
                    let sig = (
                        delta.key_heads,
                        delta.value_heads,
                        dk,
                        dv,
                        p_steps,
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
                    let v_ch = delta.value_heads * dv;
                    let k_ch = delta.key_heads * dk;
                    // Sharded Q + P*K (Grouped only) + P*V + output + P*beta.
                    let qk_params = if tiled { 0 } else { (1 + p_steps) * k_ch * hidden };
                    let mut layer_sharded_params = qk_params
                        + p_steps * v_ch * hidden
                        + hidden * v_ch
                        + p_steps * delta.value_heads * hidden;
                    // Actual gate projection shape: Full `[NV*DV, H]` vs LowRank up `[NV*DV, rank]`.
                    layer_sharded_params += match &delta.output_gate.projection {
                        magnitude_family_contracts::GateProjection::Full(_) => v_ch * hidden,
                        magnitude_family_contracts::GateProjection::LowRank(lr) => {
                            lr.up.shape.iter().copied().product::<u64>()
                        }
                    };
                    // Actual decay projection shape: PerHead alpha `[NV, H]` vs PerChannel up `[NV*DV, rank]`.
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
                    let layer_s_bytes = (delta.value_heads * dv * dk
                        + p_steps * v_ch * delta.convolution_width)
                        * 4;
                    let layer_s_flops = p_steps * 2 * delta.value_heads * dv * dk;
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
        geom.physical_weight_layers = Some(magnitude_cost_model::PhysicalWeightLayers {
            attention: unique_attention_layers,
            ffn: unique_dense_ffn_layers,
            moe_routed: unique_moe_routed_layers,
            moe_shared: unique_moe_shared_layers,
        });
    }
    if let Some((key_heads, value_heads, width, value_width, householder_steps, tiled, _, _)) =
        rec_first
    {
        geom.recurrent = Some(magnitude_cost_model::RecurrentGeometry {
            layers: rec_layers,
            key_heads,
            value_heads,
            width,
            value_width: (value_width != width).then_some(value_width),
            householder_steps: (householder_steps != 1).then_some(householder_steps),
            tiled,
            uniform: rec_uniform,
            total_sharded_weight_bytes,
            step_sharded_weight_bytes: (step_sharded_weight_bytes != total_sharded_weight_bytes)
                .then_some(step_sharded_weight_bytes),
            total_sharded_state_bytes,
            total_state_flops_per_row,
        });
    }
    geom
}

/// Estimated per-hardware-unit `(bandwidth_bytes_per_sec, flops_per_sec)` rates
/// used for capability estimation before measurements exist and for ordering
/// discrete GPUs during automatic mesh selection.
fn estimated_unit_rates(
    backend: seismic::BackendName,
    kind: seismic::ExecutorKind,
) -> (f64, f64) {
    match backend {
        seismic::BackendName::Cuda => match kind {
            seismic::ExecutorKind::DiscreteGpu => (10.5e9, 1.25e12),
            _ => (6.0e9, 0.6e12),
        },
        seismic::BackendName::Metal => (12.0e9, 0.7e12),
        seismic::BackendName::Vulkan => (9.0e9, 0.8e12),
        seismic::BackendName::Cpu => (8.0e9, 0.08e12),
    }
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
            | WeightKind::HyperConnectionRead
            | WeightKind::HyperConnectionWrite
            | WeightKind::HyperConnectionMix
            | WeightKind::ShortcutStreamRead
    )
}

/// Sum the stored tensor byte sizes backing `desc`, including any `ScaleBlocks`
/// grid and `AppendRows` parts (and each part's optional scale grid). Returns
/// `None` if any referenced tensor is absent or zero-sized, so callers fall
/// back cleanly rather than undercounting a split projection.
fn descriptor_tensor_bytes(
    desc: &magnitude_family_contracts::WeightDescriptor,
    tensor_bytes: &mut impl FnMut(&str) -> Option<u64>,
) -> Option<u64> {
    let mut total = tensor_bytes(desc.name.as_str()).filter(|&b| b > 0)?;
    for transform in &desc.transforms {
        match transform {
            magnitude_family_contracts::ImportTransform::ScaleBlocks { tensor, .. } => {
                total = total.saturating_add(tensor_bytes(tensor.as_str()).filter(|&b| b > 0)?);
            }
            magnitude_family_contracts::ImportTransform::AppendRows { parts } => {
                for part in parts {
                    total =
                        total.saturating_add(tensor_bytes(part.tensor.as_str()).filter(|&b| b > 0)?);
                    if let Some(grid) = &part.grid {
                        total =
                            total.saturating_add(tensor_bytes(grid.as_str()).filter(|&b| b > 0)?);
                    }
                }
            }
            _ => {}
        }
    }
    Some(total)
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
    let Some(rec) = geom.recurrent.as_mut() else {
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
                let Some(qkv_full) =
                    descriptor_tensor_bytes(&delta.query_key_value, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let qkv_bytes = if tiled {
                    let denom = delta.channels().unwrap_or(0);
                    let v_channels = delta
                        .householder_steps
                        .saturating_mul(delta.value_heads)
                        .saturating_mul(delta.value_width());
                    if denom == 0 {
                        0
                    } else {
                        ((u128::from(qkv_full) * u128::from(v_channels)) / u128::from(denom)) as u64
                    }
                } else {
                    qkv_full
                };
                let Some(out_bytes) = descriptor_tensor_bytes(&delta.output, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let Some(beta_bytes) = descriptor_tensor_bytes(&delta.beta, &mut tensor_bytes)
                else {
                    all_resolved = false;
                    return;
                };
                let gate_desc = match &delta.output_gate.projection {
                    magnitude_family_contracts::GateProjection::Full(w) => w,
                    magnitude_family_contracts::GateProjection::LowRank(lr) => &lr.up,
                };
                let Some(gate_bytes) = descriptor_tensor_bytes(gate_desc, &mut tensor_bytes) else {
                    all_resolved = false;
                    return;
                };
                let decay_desc = match &delta.decay {
                    magnitude_family_contracts::RecurrentDecay::PerHead { alpha, .. } => alpha,
                    magnitude_family_contracts::RecurrentDecay::PerChannel {
                        projection, ..
                    } => &projection.up,
                };
                let Some(decay_bytes) = descriptor_tensor_bytes(decay_desc, &mut tensor_bytes)
                else {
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
        rec.step_sharded_weight_bytes = (step_bytes != total_bytes).then_some(step_bytes);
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
                if let magnitude_family_contracts::ExpertSelection::TopK {
                    bias: Some(b), ..
                } = &r.router.selection
                {
                    replicated_extra_names.insert(b.name.as_str());
                }
                if let Some(norm) = &r.expert_output_norm {
                    replicated_extra_names.insert(norm.weight.name.as_str());
                }
                if let Some(scale) = &r.expert_scale {
                    replicated_extra_names.insert(scale.name.as_str());
                }
                if let Some(latent) = &r.latent {
                    replicated_extra_names.insert(latent.down.name.as_str());
                    if let Some(norm) = &latent.norm {
                        replicated_extra_names.insert(norm.weight.name.as_str());
                    }
                    replicated_extra_names.insert(latent.up.name.as_str());
                }
                if let Some(shortcut) = &r.routed_input {
                    if let Some(read) = &shortcut.stream_read {
                        replicated_extra_names.insert(read.name.as_str());
                    }
                    replicated_extra_names.insert(shortcut.norm.weight.name.as_str());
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
            magnitude_family_contracts::HyperConnectionWeights::Static(site) => {
                set.insert(site.read.name.as_str());
                set.insert(site.write.name.as_str());
                set.insert(site.mix.name.as_str());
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
        match &hc_exit.site {
            magnitude_family_contracts::ExitSite::Own(site) => {
                insert_low_rank_site(site, &mut replicated_extra_names);
            }
            magnitude_family_contracts::ExitSite::Static { read } => {
                replicated_extra_names.insert(read.name.as_str());
            }
            magnitude_family_contracts::ExitSite::PreviousSite
            | magnitude_family_contracts::ExitSite::Mean => {}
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
            // Keep `model_geometry_from_load` invariant between banked
            // (`assessment.rs`) and unbanked (`planning.rs`) load plans when a
            // head/draft routed layer is held `Holding::Banked`.
            let aux_bytes = if matches!(w.holding, magnitude_executor::Holding::Banked { .. }) {
                stored_bytes
            } else {
                resident_bytes
            };
            rank0_aux_bytes = rank0_aux_bytes.saturating_add(aux_bytes);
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
            | WeightKind::ExpertScale
            | WeightKind::LatentDown
            | WeightKind::LatentNorm
            | WeightKind::LatentUp
            | WeightKind::ShortcutInputNorm => {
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

    let global_bpe = if total_target_bytes > 0 && total_target_elems > 0 {
        let r = (total_target_bytes as f64) / (total_target_elems as f64);
        if r.is_finite() && r > 0.05 && r <= 4.0 {
            r
        } else {
            0.5625
        }
    } else {
        0.5625
    };
    let non_routed_bpe = if (routed_bytes > 0 || extra_replicated_bytes > 0)
        && non_routed_bytes > 0
        && non_routed_elems > 0
    {
        let r = (non_routed_bytes as f64) / (non_routed_elems as f64);
        if r.is_finite() && r > 0.05 && r <= 4.0 {
            r
        } else {
            global_bpe
        }
    } else {
        global_bpe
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
                moe.min_streamed_bank_bytes = floor.device;
            }
        }
    }
    geom
}

/// Derive a [`magnitude_cost_model::DeviceCapability`] for `dev` from optional
/// measured [`ExecutorCosts`] or proportional discovered hardware properties.
pub fn device_capability_for_device(
    dev: &SelectedDevice,
    vram_available_bytes: u64,
    measured_costs: Option<&magnitude_executor::assessment::ExecutorCosts>,
) -> magnitude_cost_model::DeviceCapability {
    if let Some(costs) = measured_costs {
        let bw = costs.first.activation.bytes_per_second.value;
        let flops = costs.matrix_flops(seismic::Element::bf16());
        let launch = costs.step_round_trip_seconds.value.max(costs.launch());
        if bw.is_finite() && bw > 0.0 && flops.is_finite() && flops > 0.0 {
            return magnitude_cost_model::DeviceCapability::measured(
                bw,
                flops,
                vram_available_bytes,
                if launch.is_finite() && launch > 0.0 {
                    launch
                } else {
                    10e-6
                },
            );
        }
    }

    // Fallback before the measurement job stores `ExecutorCosts`: derive
    // proportional device rates from the executor's discovered hardware unit
    // count (`DeviceProperties::units`: SMs on CUDA, GPU cores on Metal,
    // CUs on Vulkan, worker cores on CPU) and backend/kind, explicitly tagged
    // `RateSource::Estimated`.
    let units = if dev.info.backend() == seismic::BackendName::Cpu {
        std::thread::available_parallelism()
            .map(|n| n.get() as f64)
            .unwrap_or(1.0)
    } else {
        let props = dev
            .info
            .properties()
            .map(|p| seismic::device::UniversalGpuProperties::of(&p))
            .unwrap_or_else(|| seismic::device::UniversalGpuProperties::floor(dev.info.backend()));
        props.units.max(1) as f64
    };
    let (bw_per_unit, flops_per_unit) = estimated_unit_rates(dev.info.backend(), dev.info.kind());
    let launch_overhead_seconds = match dev.info.backend() {
        seismic::BackendName::Cuda => match dev.info.kind() {
            seismic::ExecutorKind::DiscreteGpu => 10e-6,
            _ => 12e-6,
        },
        seismic::BackendName::Metal => 15e-6,
        seismic::BackendName::Vulkan => 20e-6,
        seismic::BackendName::Cpu => 25e-6,
    };
    magnitude_cost_model::DeviceCapability::estimated(
        units * bw_per_unit,
        units * flops_per_unit,
        vram_available_bytes,
        launch_overhead_seconds,
    )
}

/// Derive a [`magnitude_cost_model::DeviceCapability`] for `dev` from its
/// stored [`ExecutorCosts`] measurements when available
/// ([`magnitude_cost_model::RateSource::Measured`]), or proportionally from its
/// discovered hardware properties (`units`, backend, kind) when no measurement
/// record has been stored yet ([`magnitude_cost_model::RateSource::Estimated`]).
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
    let budget = MemoryBudget::of_selected_stable(selected).map_err(ExecutionPlanningError::Plan)?;
    let policy = resident.policy();
    let capacity = magnitude_executor::ResourceCapacity {
        domain_bytes: budget.capacity().max(1 << 30),
        tensor_operations: magnitude_executor::TensorOperations::of(
            resident.device().tensor_operations(),
        ),
        allocations: resident.device().allocations(),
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
    Ok((workload_bytes.max(startup_bytes), admitted_rows))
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
    /// Per-device peer (target-only) runtime/workspace/graph overhead bytes
    /// deducted from each device's `vram_available_bytes` before `solve_placement`.
    pub per_rank_overhead: &'a [u64],
    /// Optional per-device Rank-0 runtime/workspace/graph overhead bytes (used
    /// whenever a device serves as Rank 0 in `solve_placement`). When `None`,
    /// Rank 0 uses `per_rank_overhead`.
    pub per_rank_rank0_overhead: Option<&'a [u64]>,
    /// Optional per-device peer banked runtime/workspace/graph overhead bytes
    /// for bank-streamed MoE candidates. When `Some`, each device's
    /// [`magnitude_cost_model::DeviceCapability::streamed_vram_available_bytes`]
    /// is populated as `store.available.saturating_sub(banked_overhead[r])`,
    /// preserving exact per-rank budgets both when `banked_overhead > resident_overhead`
    /// and when `banked_overhead < resident_overhead`.
    pub per_rank_banked_overhead: Option<&'a [u64]>,
    /// Optional per-device Rank-0 banked overhead bytes for bank-streamed MoE
    /// candidates. When `None`, Rank 0 uses `per_rank_banked_overhead`.
    pub per_rank_banked_rank0_overhead: Option<&'a [u64]>,
    /// Per-rank measured [`ExecutorCosts`] (peer `same_device_model` fallback is
    /// applied uniformly when an entry is `None`).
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
/// - resolves per-rank measured `ExecutorCosts` with homogeneous peer fallback;
/// - propagates any explicit `min_streamed_bank_bytes` floor onto `model.moe`.
pub(crate) fn build_placement_input(
    mut params: PlacementInputParams<'_>,
) -> magnitude_cost_model::PlacementInput {
    let devices: Vec<magnitude_cost_model::DeviceCapability> = params
        .selected
        .iter()
        .zip(&params.budget.devices)
        .enumerate()
        .map(|(idx, (dev, store))| {
            let costs = params
                .per_rank_costs
                .get(idx)
                .copied()
                .flatten()
                .or_else(|| {
                    params
                        .selected
                        .iter()
                        .zip(params.per_rank_costs)
                        .find_map(|(peer, peer_costs)| {
                            peer_costs
                                .filter(|_| same_device_model(&dev.info, &peer.info))
                        })
                });
            let overhead = params.per_rank_overhead.get(idx).copied().unwrap_or(0);
            let avail = store.available.saturating_sub(overhead);
            let elastic_reserve = params.budget.rank_elastic_bank_reserve_bytes(idx);
            let mut cap = device_capability_for_device(dev, avail, costs)
                .with_elastic_bank_reserve(elastic_reserve);
            if let Some(rank0_overheads) = params.per_rank_rank0_overhead {
                let rank0_oh = rank0_overheads.get(idx).copied().unwrap_or(overhead);
                cap = cap.with_rank0_vram_available(store.available.saturating_sub(rank0_oh));
            }
            if let Some(banked_overheads) = params.per_rank_banked_overhead {
                let banked_oh = banked_overheads.get(idx).copied().unwrap_or(overhead);
                cap = cap.with_streamed_vram_available(store.available.saturating_sub(banked_oh));
                if let Some(banked_rank0_overheads) = params.per_rank_banked_rank0_overhead {
                    let banked_r0_oh = banked_rank0_overheads
                        .get(idx)
                        .copied()
                        .unwrap_or(banked_oh);
                    cap = cap.with_streamed_rank0_vram_available(
                        store.available.saturating_sub(banked_r0_oh),
                    );
                }
            }
            cap
        })
        .collect();
    if let (Some(moe), Some(floor_bytes)) = (
        params.model.moe.as_mut(),
        params.min_streamed_bank_bytes,
    ) {
        moe.min_streamed_bank_bytes = floor_bytes;
    }
    magnitude_cost_model::PlacementInput {
        devices,
        group_links: params.group_links,
        model: params.model,
        target_kv_budget_bytes: params.target_kv_budget_bytes,
        workload: magnitude_cost_model::WorkloadPrior::interactive(params.prefill_tokens),
    }
}

/// Single-owner memory budget mode shared across static multi-GPU assessment
/// ([`MeshBudgetMode::Stable`]) and live multi-GPU execution planning
/// ([`MeshBudgetMode::Live`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshBudgetMode {
    /// Static structural capacity (`MemoryBudget::of_selected_stable`), used
    /// by assessment and pre-load rank staging.
    Stable,
    /// Live available headroom (`MemoryBudget::of_selected_live`), used by
    /// `plan_mesh_execution` at load time.
    Live,
}

/// Derive per-rank [`MemoryBudget`]s and the aggregated [`MeshBudget`] for
/// `selected` under the explicit [`MeshBudgetMode`].
pub(crate) fn mesh_budgets_for(
    selected: &[SelectedDevice],
    mode: MeshBudgetMode,
) -> Result<(Vec<MemoryBudget>, magnitude_executor::MeshBudget), PlanError> {
    let per_rank: Vec<MemoryBudget> = selected
        .iter()
        .map(|dev| match mode {
            MeshBudgetMode::Stable => MemoryBudget::of_selected_stable(dev),
            MeshBudgetMode::Live => MemoryBudget::of_selected_live(dev),
        })
        .collect::<Result<_, _>>()?;
    let mesh = magnitude_executor::MeshBudget::from_budgets(per_rank.clone())?;
    Ok((per_rank, mesh))
}

fn mesh_rank_overhead_from_structure(
    definition: &magnitude_family_contracts::ModelDefinition,
    resident: &magnitude_executor::ExecutionPlanDraft,
    structure: &magnitude_executor::assessment::StructuralCharge,
    dev: &SelectedDevice,
) -> magnitude_executor::MeshRankOverhead {
    structure
        .charge_at_context_with_pricing(
            definition,
            definition.decoder.context_limit,
            resident,
            dev.graph_cost,
        )
        .ok()
        .and_then(|charge| {
            charge
                .mesh_rank_overhead(&dev.reading.topology, &dev.info)
                .ok()
        })
        .unwrap_or(magnitude_executor::MeshRankOverhead {
            rank0_auxiliary_weight_bytes: None,
            rank0_device_overhead_bytes: 0,
            peer_device_overhead_bytes: 0,
        })
}

fn mesh_rank_overhead_for_resident(
    definition: &magnitude_family_contracts::ModelDefinition,
    resident: &magnitude_executor::ExecutionPlanDraft,
    dev: &SelectedDevice,
) -> magnitude_executor::MeshRankOverhead {
    magnitude_executor::assessment::StructuralCharge::of(definition, resident)
        .ok()
        .map_or(
            magnitude_executor::MeshRankOverhead {
                rank0_auxiliary_weight_bytes: None,
                rank0_device_overhead_bytes: 0,
                peer_device_overhead_bytes: 0,
            },
            |structure| mesh_rank_overhead_from_structure(definition, resident, &structure, dev),
        )
}

/// Derive the single-owner streamed `ExpertBank` floor VRAM charge and disjoint
/// per-rank [`magnitude_executor::MeshRankOverhead`] from
/// [`ExecutionPlanDraft::floor_forms`] (matching `assessment.rs` without
/// running a slow unsliced `plan_banked` search or failing on single-GPU VRAM
/// shortage).
fn streamed_bank_floor_and_mesh_overhead(
    definition: &magnitude_family_contracts::ModelDefinition,
    resident: &magnitude_executor::ExecutionPlanDraft,
    dev: &SelectedDevice,
) -> Option<(u64, magnitude_executor::MeshRankOverhead)> {
    let forms = resident
        .floor_forms(definition, None, |draft| {
            let structure =
                magnitude_executor::assessment::StructuralCharge::of(definition, draft)?;
            Ok::<_, magnitude_executor::assessment::AssessmentError>((structure, ()))
        })
        .ok()?;
    let bank_form = forms.bank()?;
    bank_form.minimum_floor_and_mesh_overhead(
        definition,
        definition.decoder.context_limit,
        &dev.reading.topology,
        &dev.info,
        dev.graph_cost,
    )
}

fn head_workload_state_bytes_for_resident(
    manifest: &ExecutionManifest,
    resident: &magnitude_executor::ExecutionPlanDraft,
    selected: &SelectedDevice,
) -> u64 {
    if resident.load().head().is_none() {
        return 0;
    }
    let Ok(budget) = MemoryBudget::of_selected_stable(selected) else {
        return 0;
    };
    let policy = resident.policy();
    let capacity = magnitude_executor::ResourceCapacity {
        domain_bytes: budget.capacity().max(1 << 30),
        tensor_operations: magnitude_executor::TensorOperations::of(
            resident.device().tensor_operations(),
        ),
        allocations: resident.device().allocations(),
    };
    magnitude_executor::ResourcePlanner::state_plan(
        &manifest.definition,
        resident.load(),
        policy.method(),
        policy.codec(),
        policy.limits(),
        capacity,
    )
    .ok()
    .and_then(|state| state.head_workload_state_bytes().ok())
    .unwrap_or(0)
}

/// Plan unified `P >= 1` execution through `PlacementSolver` → `MeshShardPlan`
/// → `MeshBudget` → rank-0 [`plan_execution`].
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
    mut group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    target_kv_budget_bytes: u64,
) -> Result<MeshExecutionPlan<C>, ExecutionPlanningError> {
    if selected.is_empty() {
        return Err(ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
            "mesh execution requires at least one selected device".into(),
        )));
    }
    // Single-owner eligibility gate: models with unsupported decoder output forms
    // (`PostNorm`, `ScaledPostNorm`, `GatedPostNorm`) cannot run on
    // `ShardedMeshExecutor`, so force single-device placement by construction.
    if sharded_mesh_unsupported_feature(&manifest.definition).is_some() {
        group_links.clear();
    }
    let (per_rank_budgets, initial_budget) =
        mesh_budgets_for(&selected, MeshBudgetMode::Live).map_err(ExecutionPlanningError::Plan)?;

    let primary_resident = plan_resident(manifest, &selected[0]).ok();
    let mut model = match primary_resident.as_ref() {
        Some(resident) => model_geometry_from_load(&manifest.definition, resident.load()),
        None => model_geometry_from_manifest(&manifest.definition, &manifest.package),
    };
    let primary_structure = primary_resident.as_ref().and_then(|resident| {
        magnitude_executor::assessment::StructuralCharge::of(&manifest.definition, resident).ok()
    });
    let (drafter_admitted, _) = crate::execution::admitted_sharded_drafter_method(manifest);
    if selected.len() >= 2 && !drafter_admitted {
        model.rank0_full_lm_head = false;
    }
    let head_kv_bytes = if drafter_admitted {
        primary_structure
            .as_ref()
            .and_then(|structure| {
                structure
                    .head_state_bytes_at_context(manifest.definition.decoder.context_limit)
                    .ok()
            })
            .unwrap_or_else(|| {
                primary_resident.as_ref().map_or(0, |resident| {
                    head_workload_state_bytes_for_resident(manifest, resident, &selected[0])
                })
            })
            .min(target_kv_budget_bytes)
    } else {
        0
    };
    let shardable_kv_budget_bytes = target_kv_budget_bytes.saturating_sub(head_kv_bytes);
    model.rank0_unsharded_kv_bytes = head_kv_bytes;

    let primary_mesh_oh = match (primary_resident.as_ref(), primary_structure.as_ref()) {
        (Some(resident), Some(structure)) => {
            mesh_rank_overhead_from_structure(&manifest.definition, resident, structure, &selected[0])
        }
        _ => magnitude_executor::MeshRankOverhead {
            rank0_auxiliary_weight_bytes: None,
            rank0_device_overhead_bytes: 0,
            peer_device_overhead_bytes: 0,
        },
    };
    if let Some(disjoint_aux) = primary_mesh_oh.rank0_auxiliary_weight_bytes {
        model.rank0_auxiliary_weight_bytes = disjoint_aux;
    }
    let per_rank_mesh_overhead: Vec<magnitude_executor::MeshRankOverhead> = selected
        .iter()
        .enumerate()
        .map(|(idx, dev)| {
            if idx == 0
                || (same_device_model(&dev.info, &selected[0].info)
                    && dev.graph_cost == selected[0].graph_cost)
            {
                primary_mesh_oh
            } else {
                plan_resident(manifest, dev)
                    .ok()
                    .map_or(primary_mesh_oh, |res| {
                        mesh_rank_overhead_for_resident(&manifest.definition, &res, dev)
                    })
            }
        })
        .collect();
    let forced_whole = matches!(manifest.plan_form, Some(PlanForm::Whole));
    let forced_streamed = matches!(manifest.plan_form, Some(PlanForm::Streamed));
    let mut min_streamed_bank_bytes: Option<u64> = None;
    let mut per_rank_banked_mesh_overhead = per_rank_mesh_overhead.clone();
    let mut has_banked_overhead = false;
    if model.moe.is_some() {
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
                if let (Some(bound), Some(resident)) =
                    (manifest.model.weight_bound, primary_resident.as_ref())
                {
                    let unsliced_exceeds_bound = resident
                        .load()
                        .weight_bytes()
                        .is_ok_and(|bytes| bytes > bound.bytes());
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
            let primary_banked = primary_resident.as_ref().and_then(|resident| {
                streamed_bank_floor_and_mesh_overhead(&manifest.definition, resident, &selected[0])
            });
            if let Some((primary_floor, primary_banked_oh)) = primary_banked {
                has_banked_overhead = true;
                min_streamed_bank_bytes = Some(primary_floor);
                for (idx, dev) in selected.iter().enumerate() {
                    let (floor_b, banked_oh) = if idx == 0
                        || (same_device_model(&dev.info, &selected[0].info)
                            && dev.graph_cost == selected[0].graph_cost)
                    {
                        (primary_floor, primary_banked_oh)
                    } else {
                        plan_resident(manifest, dev)
                            .ok()
                            .and_then(|res| {
                                streamed_bank_floor_and_mesh_overhead(
                                    &manifest.definition,
                                    &res,
                                    dev,
                                )
                            })
                            .unwrap_or((primary_floor, primary_banked_oh))
                    };
                    min_streamed_bank_bytes = Some(
                        min_streamed_bank_bytes.map_or(floor_b, |prev| prev.max(floor_b)),
                    );
                    per_rank_banked_mesh_overhead[idx] = banked_oh;
                }
            }
        }
        let measured_transfer_bw = manifest.kernel_cache.as_deref().and_then(|kernels| {
            let records = magnitude_executor::KernelCache::measurement_records(kernels);
            let (streamed, _) = magnitude_executor::assessment::StreamedFigures::stored(
                &selected[0].reading.topology,
                &selected[0].info,
                manifest.store(),
                &records,
            );
            match streamed {
                Priced::Measured(figures) => {
                    let spb = figures
                        .transfer
                        .map(|line| line.seconds_per_byte())
                        .filter(|&s| s.is_finite() && s > 0.0)
                        .or_else(|| figures.memory.filter(|&s| s.is_finite() && s > 0.0))
                        .or_else(|| {
                            let s = figures.read.seconds_per_byte();
                            (s.is_finite() && s > 0.0).then_some(s)
                        })?;
                    Some(1.0 / spb)
                }
                _ => None,
            }
        });
        if let Some(moe) = model.moe.as_mut() {
            if streamed_experts {
                moe.streamed_experts = true;
            }
            if supports_streaming {
                moe.allow_streamed_experts = true;
            }
            if let Some(bw) = measured_transfer_bw {
                moe.streamed_transfer_bytes_per_sec = bw;
            }
        }
    }
    let per_rank_peer_oh: Vec<u64> = per_rank_mesh_overhead
        .iter()
        .map(|oh| oh.peer_device_overhead_bytes)
        .collect();
    let per_rank_rank0_oh: Vec<u64> = per_rank_mesh_overhead
        .iter()
        .map(|oh| oh.rank0_device_overhead_bytes)
        .collect();
    let per_rank_banked_peer_oh: Vec<u64> = per_rank_banked_mesh_overhead
        .iter()
        .map(|oh| oh.peer_device_overhead_bytes)
        .collect();
    let per_rank_banked_rank0_oh: Vec<u64> = per_rank_banked_mesh_overhead
        .iter()
        .map(|oh| oh.rank0_device_overhead_bytes)
        .collect();
    let is_forced_streamed_moe = model
        .moe
        .as_ref()
        .is_some_and(magnitude_cost_model::MoeGeometry::is_bank_streamed);
    let placement_peer_overhead = if is_forced_streamed_moe {
        &per_rank_banked_peer_oh
    } else {
        &per_rank_peer_oh
    };
    let placement_rank0_overhead = if is_forced_streamed_moe {
        &per_rank_banked_rank0_oh
    } else {
        &per_rank_rank0_oh
    };
    let placement_banked_peer_overhead =
        has_banked_overhead.then_some(per_rank_banked_peer_oh.as_slice());
    let placement_banked_rank0_overhead =
        has_banked_overhead.then_some(per_rank_banked_rank0_oh.as_slice());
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
        per_rank_overhead: placement_peer_overhead,
        per_rank_rank0_overhead: Some(placement_rank0_overhead),
        per_rank_banked_overhead: placement_banked_peer_overhead,
        per_rank_banked_rank0_overhead: placement_banked_rank0_overhead,
        per_rank_costs: &per_rank_cost_refs,
        group_links,
        model,
        target_kv_budget_bytes: shardable_kv_budget_bytes,
        prefill_tokens: manifest.service.prefill_tokens() as u64,
        min_streamed_bank_bytes,
    });
    let single_device_placement_for =
        |idx: usize,
         draft: &ChargedDraft<C>,
         base_input: &magnitude_cost_model::PlacementInput|
         -> Result<magnitude_cost_model::PlacementPlan, ExecutionPlanningError> {
            let mut fallback_input = base_input.clone();
            fallback_input.group_links.clear();
            if draft.draft().load().expert_bank().is_some() {
                if let Some(moe) = fallback_input.model.moe.as_mut() {
                    moe.streamed_experts = true;
                }
            }
            let needed = single_device_fallback_vram_needed(
                &fallback_input.model,
                target_kv_budget_bytes,
            );
            for (i, cap) in fallback_input.devices.iter_mut().enumerate() {
                cap.vram_available_bytes = if i == idx {
                    cap.vram_available_bytes.max(needed)
                } else {
                    0
                };
                cap.rank0_vram_available_bytes = None;
                cap.streamed_vram_available_bytes = None;
                cap.streamed_rank0_vram_available_bytes = None;
            }
            magnitude_cost_model::solve_placement(&fallback_input).map_err(|e| {
                ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e.to_string()))
            })
        };

    let try_single_device_candidates =
        |skip: Option<usize>| -> Result<Option<(usize, ChargedDraft<C>)>, ExecutionPlanningError> {
            let mut order: Vec<usize> = (0..selected.len())
                .filter(|&idx| Some(idx) != skip)
                .collect();
            order.sort_by(|&a, &b| {
                initial_budget.devices[b]
                    .available
                    .cmp(&initial_budget.devices[a].available)
                    .then_with(|| a.cmp(&b))
            });
            let mut first_err: Option<ExecutionPlanningError> = None;
            for idx in order {
                match plan_execution::<C>(manifest, &selected[idx]) {
                    Ok(draft) => return Ok(Some((idx, draft))),
                    Err(err @ ExecutionPlanningError::Plan(PlanError::Pending(_))) => {
                        return Err(err);
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(None),
            }
        };

    let (placement, primary_draft) = match magnitude_cost_model::solve_placement(&input) {
        Ok(placement) if !placement.is_single_device() => (placement, None),
        Ok(placement) => {
            let rank0_idx = placement.rank0_device();
            match plan_execution::<C>(manifest, &selected[rank0_idx]) {
                Ok(draft) => (placement, Some(draft)),
                Err(err @ ExecutionPlanningError::Plan(PlanError::Resource(_)))
                    if selected.len() >= 2 =>
                {
                    // Runtime/graph overhead on `rank0_idx` exceeded its live capacity;
                    // try the remaining candidate GPUs ordered by descending VRAM.
                    match try_single_device_candidates(Some(rank0_idx)) {
                        Ok(Some((idx, draft))) => {
                            let placement = single_device_placement_for(idx, &draft, &input)?;
                            (placement, Some(draft))
                        }
                        Err(pending @ ExecutionPlanningError::Plan(PlanError::Pending(_))) => {
                            return Err(pending);
                        }
                        _ => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Err(placement_err) => {
            let multi_gpu_error = if selected.len() >= 2 && !input.group_links.is_empty() {
                multi_gpu_infeasible_error(
                    &placement_err,
                    &initial_budget,
                    &per_rank_mesh_overhead,
                    &per_rank_banked_mesh_overhead,
                )
            } else {
                None
            };
            let try_single = multi_gpu_error.is_none()
                || single_device_could_plausibly_fit(
                    &input,
                    target_kv_budget_bytes,
                    &initial_budget,
                    &per_rank_rank0_oh,
                    &per_rank_banked_rank0_oh,
                    has_banked_overhead,
                );
            if try_single {
                match try_single_device_candidates(None) {
                    Ok(Some((idx, draft))) => {
                        let placement = single_device_placement_for(idx, &draft, &input)?;
                        (placement, Some(draft))
                    }
                    Err(pending @ ExecutionPlanningError::Plan(PlanError::Pending(_))) => {
                        return Err(pending);
                    }
                    Err(single_err) => {
                        return Err(multi_gpu_error.unwrap_or(single_err));
                    }
                    Ok(None) => {
                        return Err(multi_gpu_error.unwrap_or_else(|| {
                            ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
                                placement_err.to_string(),
                            ))
                        }));
                    }
                }
            } else {
                return Err(multi_gpu_error.unwrap_or_else(|| {
                    ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
                        placement_err.to_string(),
                    ))
                }));
            }
        }
    };
    let shards = magnitude_executor::MeshShardPlan::from_definition_for_streamed(
        &manifest.definition,
        &placement,
        placement.streamed_experts,
    )
    .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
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
    let final_mesh_oh = if placement.streamed_experts {
        &per_rank_banked_mesh_overhead
    } else {
        &per_rank_mesh_overhead
    };
    let ordered_overheads: Vec<u64> = placement
        .active_devices
        .iter()
        .enumerate()
        .map(|(rank_pos, &idx)| {
            if rank_pos == 0 {
                final_mesh_oh[idx].rank0_device_overhead_bytes
            } else {
                final_mesh_oh[idx].peer_device_overhead_bytes
            }
        })
        .collect();
    let effective_min_streamed_bank_bytes = if placement.streamed_experts {
        min_streamed_bank_bytes.unwrap_or_else(|| {
            input.model.moe.as_ref().map_or(0, |moe| {
                moe.selected_experts
                    .min(moe.routed_experts)
                    .saturating_mul(moe.expert_bytes)
                    .max(moe.min_streamed_bank_bytes)
            })
        })
    } else {
        0
    };
    let budget = magnitude_executor::MeshBudget::from_budgets(ordered_budgets)
        .map_err(ExecutionPlanningError::Plan)?;
    Ok(MeshExecutionPlan {
        devices: ordered_devices,
        budget,
        placement,
        shards,
        per_rank_overhead_bytes: ordered_overheads,
        min_streamed_bank_bytes: effective_min_streamed_bank_bytes,
        primary_draft,
    })
}

/// Convert a multi-GPU [`magnitude_cost_model::PlacementError::Infeasible`]
/// shortage into a [`PlanError::Resource`] capacity error using pooled active
/// multi-GPU VRAM totals (when aggregate demand exceeds aggregate live VRAM)
/// or the bottleneck rank's physical VRAM totals (when an individual rank
/// overflows despite aggregate slack), never falling back to a misleading
/// single-card requirement on a multi-GPU system (issue #453).
fn multi_gpu_infeasible_error(
    placement_err: &magnitude_cost_model::PlacementError,
    initial_budget: &magnitude_executor::MeshBudget,
    per_rank_mesh_overhead: &[magnitude_executor::MeshRankOverhead],
    per_rank_banked_mesh_overhead: &[magnitude_executor::MeshRankOverhead],
) -> Option<ExecutionPlanningError> {
    let magnitude_cost_model::PlacementError::Infeasible {
        shortage: Some(shortage),
        ..
    } = placement_err
    else {
        return None;
    };
    if shortage.active_devices.len() < 2 {
        return None;
    }
    let oh_for = |rank_pos: usize, dev_idx: usize| -> u64 {
        let table = if shortage.streamed_experts {
            per_rank_banked_mesh_overhead
        } else {
            per_rank_mesh_overhead
        };
        table.get(dev_idx).map_or(0, |oh| {
            if rank_pos == 0 {
                oh.rank0_device_overhead_bytes
            } else {
                oh.peer_device_overhead_bytes
            }
        })
    };
    let total_oh: u64 = shortage
        .active_devices
        .iter()
        .enumerate()
        .map(|(rank_pos, &dev_idx)| oh_for(rank_pos, dev_idx))
        .fold(0u64, u64::saturating_add);
    let pooled_required = shortage.total_required_bytes.saturating_add(total_oh);
    let pooled_available: u64 = shortage
        .active_devices
        .iter()
        .filter_map(|&dev_idx| initial_budget.devices.get(dev_idx).map(|d| d.available))
        .fold(0u64, u64::saturating_add);
    let (required, available) = if pooled_required > pooled_available {
        (pooled_required, pooled_available)
    } else {
        let lim_pos = shortage
            .active_devices
            .iter()
            .position(|&d| d == shortage.limiting_device)
            .unwrap_or(0);
        let lim_oh = oh_for(lim_pos, shortage.limiting_device);
        let lim_req = shortage.limiting_rank_required_bytes.saturating_add(lim_oh);
        let lim_avail = initial_budget
            .devices
            .get(shortage.limiting_device)
            .map_or(
                shortage.limiting_rank_available_bytes.saturating_add(lim_oh),
                |d| d.available,
            );
        (lim_req.max(lim_avail.saturating_add(1)), lim_avail)
    };
    Some(ExecutionPlanningError::Plan(PlanError::Resource(
        magnitude_executor::CapacityError::new(
            magnitude_executor::ResourceKind::DeviceMemory,
            required,
            available,
        ),
    )))
}

/// Conservative O(1) lower bound on whether any single candidate GPU could
/// plausibly fit `input` (even after parking `rank0_auxiliary_weight_bytes` in
/// host RAM on a single GPU). Prevents `plan_mesh_execution` from spending
/// minutes running futile single-GPU bank-ladder searches across every card
/// when full-context KV + mandatory non-expert weights already dwarf one GPU's
/// VRAM (issue #453).
fn single_device_could_plausibly_fit(
    input: &magnitude_cost_model::PlacementInput,
    target_kv_budget_bytes: u64,
    initial_budget: &magnitude_executor::MeshBudget,
    per_rank_overhead: &[u64],
    per_rank_banked_overhead: &[u64],
    has_banked_overhead: bool,
) -> bool {
    let max_single_avail = initial_budget
        .devices
        .iter()
        .map(|d| d.available)
        .max()
        .unwrap_or(0);
    let streamable = input
        .model
        .moe
        .as_ref()
        .is_some_and(|m| m.streamed_experts || m.allow_streamed_experts);
    let target_only_weights = if streamable {
        let mut streamed_model = input.model.clone();
        if let Some(moe) = streamed_model.moe.as_mut() {
            moe.streamed_experts = true;
        }
        streamed_model
            .resident_weight_bytes()
            .saturating_sub(streamed_model.rank0_auxiliary_weight_bytes)
    } else {
        input
            .model
            .resident_weight_bytes()
            .saturating_sub(input.model.rank0_auxiliary_weight_bytes)
    };
    let bank_floor = if streamable {
        input.model.moe.as_ref().map_or(0, |moe| {
            moe.selected_experts
                .min(moe.routed_experts)
                .saturating_mul(moe.expert_bytes)
                .max(moe.min_streamed_bank_bytes)
        })
    } else {
        0
    };
    let min_overhead = if streamable && has_banked_overhead {
        per_rank_banked_overhead.iter().copied().min().unwrap_or(0)
    } else {
        per_rank_overhead.iter().copied().min().unwrap_or(0)
    };
    let lower_bound = target_only_weights
        .saturating_add(target_kv_budget_bytes)
        .saturating_add(bank_floor)
        .saturating_add(min_overhead);
    lower_bound <= max_single_avail
}

/// Minimum synthetic VRAM floor needed by `single_device_placement_for` so a
/// single-device `PlacementPlan` built around an already-succeeded
/// `plan_execution` draft can never fail `solve_placement`'s streamed bank
/// floor or overhead gates (issue #453).
fn single_device_fallback_vram_needed(
    model: &magnitude_cost_model::ModelGeometry,
    target_kv_budget_bytes: u64,
) -> u64 {
    let streamed_reserve = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, |moe| {
            moe.selected_experts
                .min(moe.routed_experts)
                .saturating_mul(moe.expert_bytes)
                .max(moe.min_streamed_bank_bytes)
                .saturating_add(moe.streamed_overhead_delta_bytes)
        });
    model
        .total_weight_bytes()
        .max(model.resident_weight_bytes())
        .saturating_add(target_kv_budget_bytes)
        .saturating_add(streamed_reserve)
        .saturating_add(16 << 20)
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
    fn auto_prefill_promotes_on_cuda_and_metal() {
        for backend in [seismic::BackendName::Cuda, seismic::BackendName::Metal] {
            assert!(prefill_promotes(backend, PrefillAllowance::Auto));
            for rows in [8, 256, 512, 1024] {
                assert!(!prefill_promotes(backend, PrefillAllowance::Explicit(rows)));
            }
        }
        for backend in [seismic::BackendName::Cpu, seismic::BackendName::Vulkan] {
            assert!(!prefill_promotes(backend, PrefillAllowance::Auto));
        }
    }

    #[test]
    fn plan_banked_promotes_a_whole_plan_to_the_widest_launch_the_budget_holds() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, MemoryBudget, PlanForm,
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        let dense = magnitude_executor::fixtures::tiny_definition();
        let mut routed = magnitude_executor::fixtures::qwen4exp_fixture_definition_of(1, 128);
        routed.decoder.context_limit = 4096;
        let models = [
            (magnitude_executor::fixtures::tiny_manifest(&dense), dense, 0),
            (magnitude_executor::fixtures::streamed_experts_manifest(&routed), routed, 1 << 30),
        ];
        let catalog = Devices::discover(&[]).unwrap();
        for (package, definition, bank_reserve) in models {
            let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
            let Some((manifest, selected)) = [seismic::BackendName::Cuda, seismic::BackendName::Metal]
                .into_iter()
                .find_map(|backend| {
                    let candidate = ExecutionManifest::new(
                        package.clone(),
                        definition.clone(),
                        model.clone(),
                        crate::options::standard_service_limits(),
                        ExecutionPath::Native,
                        DeviceRequest::Backend(backend),
                        Some(cache.path().to_owned()),
                        Some(cache.path().to_owned()),
                        ReleaseRate::of_machine(None),
                    )
                    .ok()?;
                    let selected = select_load_device(&catalog, &candidate).ok()?;
                    Some((candidate, selected))
                })
            else {
                return;
            };
            let measurements = Measurements::Unavailable { reason: "a test measures nothing".into() };
            let planned = |prefill, budget: &MemoryBudget| {
                let mut manifest = manifest.clone();
                manifest.service.prefill = prefill;
                let resident = plan_resident(&manifest, &selected).unwrap();
                let (whole, form) = plan_banked_with_measurements::<AssessmentMemoryCharge>(
                    &manifest, &selected, resident, Some(PlanForm::Whole), budget, &measurements,
                )
                .unwrap();
                assert_eq!(form, PlanForm::Whole);
                assert_eq!(whole.draft().load().expert_bank().is_some(), bank_reserve > 0);
                whole
            };
            let required = |rows| {
                let whole = planned(
                    PrefillAllowance::Explicit(rows),
                    &MemoryBudget::fixed(16 << 30, None),
                );
                let device = whole.draft().device();
                whole
                    .charge()
                    .resident_store_demands(device.topology(), device.executor(), true)
                    .unwrap()
                    .allocation_bytes()
            };
            let promoted = |bytes: u64| {
                let budget = MemoryBudget::fixed(bytes + bank_reserve, None)
                    .with_bank_device_available(bytes);
                planned(PrefillAllowance::Auto, &budget)
                    .draft()
                    .policy()
                    .limits()
                    .max_prefill_rows
            };
            assert_eq!(promoted(required(512)), 512);
            for (rows, narrower) in [(1024, 512), (2048, 1024), (4096, 2048)] {
                assert_eq!(promoted(required(rows)), rows);
                assert_eq!(promoted(required(rows) - 1), narrower);
            }
        }
    }

    #[test]
    fn explicit_prefill_allowance_below_decode_and_explicit_512_are_preserved() {
        let small_prefill = service(8, 32);
        for backend in [
            seismic::BackendName::Cpu,
            seismic::BackendName::Metal,
            seismic::BackendName::Cuda,
            seismic::BackendName::Vulkan,
        ] {
            let limits = resource_limits(&small_prefill, &model(0), 0, backend).unwrap();
            assert_eq!(limits.max_launch_rows, 32, "{backend:?}");
            assert_eq!(limits.max_prefill_rows, 8, "{backend:?}");
            assert_eq!(limits.max_selected_rows, 32, "{backend:?}");
        }

        // Explicit 512 must not be promoted even when Metal or CUDA has generous headroom.
        let explicit_512 = service(512, 32);
        assert!(!prefill_promotes(seismic::BackendName::Metal, explicit_512.prefill));
        assert!(!prefill_promotes(seismic::BackendName::Cuda, explicit_512.prefill));
        // Standard auto 512 does promote on Metal/CUDA when headroom is available.
        let auto_service = crate::options::standard_service_limits();
        assert_eq!(auto_service.prefill_tokens(), 512);
        assert!(prefill_promotes(seismic::BackendName::Metal, auto_service.prefill));
    }

    #[test]
    fn streamed_prefill_promotion_guards_bank_slots_and_explicit_budgets() {
        for backend in [
            seismic::BackendName::Cuda,
            seismic::BackendName::Metal,
            seismic::BackendName::Cpu,
        ] {
            // Ample resident bank (>= 64 slots and >= 50% of ceiling) is eligible under Auto.
            assert!(streamed_prefill_eligible(backend, PrefillAllowance::Auto, 374, 512));
            // Tight VRAM caps (< 64 slots or < 50% of ceiling) stay at 512.
            assert!(!streamed_prefill_eligible(backend, PrefillAllowance::Auto, 24, 256));
            assert!(!streamed_prefill_eligible(backend, PrefillAllowance::Auto, 128, 512));
            // Explicit prefill budgets are never promoted.
            assert!(!streamed_prefill_eligible(backend, PrefillAllowance::Explicit(512), 374, 512));
        }
        assert!(!streamed_prefill_eligible(
            seismic::BackendName::Vulkan,
            PrefillAllowance::Auto,
            374,
            512
        ));
        // Pipeline-place cap keeps >= 4 chunks across context for streamed DMA overlap
        // (strict 3/4-place boundary: 7 base places cannot halve to 4, 8 base places can).
        assert_eq!(streamed_prefill_max_rows(512, 4), 512);
        assert_eq!(streamed_prefill_max_rows(512, 7), 512);
        assert_eq!(streamed_prefill_max_rows(512, 8), 1024);
        assert_eq!(streamed_prefill_max_rows(512, 15), 1024);
        assert_eq!(streamed_prefill_max_rows(512, 16), 2048);
        assert_eq!(streamed_prefill_max_rows(512, 64), 2048);
        // Retention requires >= 90% of VRAM slots, 100% of host slots (witness: losing
        // even 1 host slot from a full 512-slot host tier, or 512 -> 461, is rejected
        // so promotion never opens new file misses), >= 4 places (3 rejected), and >= floor.
        assert!(streamed_prefill_retains_bank(374, 512, 348, 512, 64, 4));
        assert!(!streamed_prefill_retains_bank(374, 512, 348, 511, 64, 4));
        assert!(!streamed_prefill_retains_bank(374, 512, 348, 461, 64, 4));
        assert!(!streamed_prefill_retains_bank(374, 512, 348, 512, 64, 3));
        assert!(!streamed_prefill_retains_bank(374, 512, 348, 512, 64, 1));
        assert!(!streamed_prefill_retains_bank(374, 512, 330, 512, 64, 4));
        assert!(!streamed_prefill_retains_bank(374, 512, 348, 400, 64, 4));
        assert!(!streamed_prefill_retains_bank(374, 512, 348, 512, 360, 4));

        // Strict cost guard: any modeled decode regression (even small) or
        // non-improving prefill or non-finite cost must retain the baseline.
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

    /// Real planner-level test exercising `plan_banked` + `promote_streamed_prefill`
    /// + `PlanPrices::streamed_prefill_costs` on a routed MoE model:
    /// - Fitting case: generous budget where 1024 keeps full bank slots and
    ///   strictly improves modeled prefill without regressing decode -> selects 1024.
    /// - Costlier case: tight budget where 1024's larger workspace displaces
    ///   expert slots (raising modeled decode/miss cost) -> retains 512.
    #[test]
    fn plan_banked_streamed_prefill_prices_fitting_and_costlier_candidates() {
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, MemoryBudget, PlanForm,
            platform::{DeviceRequest, ReleaseRate},
        };
        let cache = tempfile::tempdir().unwrap();
        let mut definition = magnitude_executor::fixtures::qwen4exp_fixture_definition_of(1, 128);
        definition.decoder.context_limit = 4096;
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let package = magnitude_executor::fixtures::streamed_experts_manifest(&definition);
        let catalog = Devices::discover(&[]).unwrap();
        let Some((manifest, selected)) = [seismic::BackendName::Cuda, seismic::BackendName::Metal]
            .into_iter()
            .find_map(|backend| {
                let candidate = ExecutionManifest::new(
                    package.clone(),
                    definition.clone(),
                    model.clone(),
                    crate::options::standard_service_limits(),
                    ExecutionPath::Native,
                    DeviceRequest::Backend(backend),
                    Some(cache.path().to_owned()),
                    Some(cache.path().to_owned()),
                    ReleaseRate::of_machine(None),
                )
                .ok()?;
                let selected = select_load_device(&catalog, &candidate).ok()?;
                Some((candidate, selected))
            })
        else {
            // No streaming-capable GPU backend (CUDA/Metal) on this host.
            return;
        };
        let costs = std::sync::Arc::new(magnitude_executor::assessment::synthetic::costs());
        let measurements = Measurements::Measured {
            costs,
            records: std::sync::Arc::new(Vec::new()),
            pending: false,
            streamed: Priced::Measured(magnitude_executor::assessment::StreamedFigures {
                read: magnitude_cost_model::ReadLine::new(1e-5, 1.0 / 5e9).unwrap(),
                memory: Some(1.0 / 60e9),
                site: None,
                convert: Some(0.0),
                transfer: Some(magnitude_cost_model::ReadLine::new(5e-6, 1.0 / 50e9).unwrap()),
                routed_zerocopy: Some(1.0 / 45e9),
                sm_pull_bulk: None,
                transfer_stall_share: Some(0.05),
                tier_copy: None,
            }),
        };
        let resident = plan_resident(&manifest, &selected).unwrap();

        // 1. Fitting case: generous budget so 1024 keeps the full bank ceiling
        //    with zero decode regression and strictly lower modeled prefill.
        let generous = MemoryBudget::fixed(16 << 30, None);
        let (chosen_fit, form_fit) = plan_banked_with_measurements::<AssessmentMemoryCharge>(
            &manifest,
            &selected,
            resident.clone(),
            Some(PlanForm::Streamed),
            &generous,
            &measurements,
        )
        .unwrap();
        assert_eq!(form_fit, PlanForm::Streamed);
        assert_eq!(
            chosen_fit.draft().policy().limits().max_prefill_rows,
            1024,
            "fitting streamed plan must promote from 512 to 1024"
        );
        let fit_bank = chosen_fit.draft().load().expert_bank().unwrap();
        let fit_held_pass = chosen_fit.charge().held_pass.get() as u64;
        assert!(fit_held_pass > 0 && fit_held_pass <= fit_bank.places);

        // Price explicit 512 baseline and promoted 1024 through PlanPrices
        // to assert actual cost terms and held_pass.
        let mut base_manifest = manifest.clone();
        base_manifest.service.prefill = PrefillAllowance::Explicit(512);
        let base_resident = plan_resident(&base_manifest, &selected).unwrap();
        let (base_fit, _) = plan_banked_with_measurements::<AssessmentMemoryCharge>(
            &base_manifest,
            &selected,
            base_resident.clone(),
            Some(PlanForm::Streamed),
            &generous,
            &measurements,
        )
        .unwrap();
        let base_fit_prices = match plan_prices(&measurements, &base_resident) {
            Priced::Measured(p) => p,
            other => panic!("expected measured base prices, got {other:?}"),
        };
        let base_fit_held_pass = base_fit.charge().held_pass.get() as u64;
        let base_fit_costs = match base_fit_prices
            .streamed_prefill_costs(base_fit.draft(), &base_manifest.definition, base_fit_held_pass)
            .unwrap()
        {
            Priced::Measured(c) => c,
            other => panic!("expected measured base costs, got {other:?}"),
        };
        let mut cand_manifest = manifest.clone();
        cand_manifest.service.prefill = PrefillAllowance::Explicit(1024);
        let cand_resident = plan_resident(&cand_manifest, &selected).unwrap();
        let cand_fit_prices = match plan_prices(&measurements, &cand_resident) {
            Priced::Measured(p) => p,
            other => panic!("expected measured candidate prices, got {other:?}"),
        };
        let cand_fit_costs = match cand_fit_prices
            .streamed_prefill_costs(chosen_fit.draft(), &cand_manifest.definition, fit_held_pass)
            .unwrap()
        {
            Priced::Measured(c) => c,
            other => panic!("expected measured candidate costs, got {other:?}"),
        };
        assert_eq!(base_fit_costs.held_pass, base_fit_held_pass);
        assert_eq!(cand_fit_costs.held_pass, fit_held_pass);
        assert!(
            cand_fit_costs.prefill_prompt_s < base_fit_costs.prefill_prompt_s,
            "fitting 1024 must strictly lower prefill cost: cand={cand_fit_costs:?} base={base_fit_costs:?}"
        );
        assert!(
            cand_fit_costs.decode_step_s <= base_fit_costs.decode_step_s,
            "fitting 1024 must not regress decode cost: cand={cand_fit_costs:?} base={base_fit_costs:?}"
        );
        assert!(
            (cand_fit_costs.prefill_prompt_s
                - (cand_fit_costs.non_routed_prompt_s + cand_fit_costs.routed_prompt_s))
                .abs()
                < 1e-12
        );

        // 2. Costlier case: set budget to the exact bytes needed by the 512-row
        //    plan at full ceiling (zero spare headroom), so 1024's larger
        //    workspace must displace resident expert slots and raise modeled
        //    decode/miss cost -> plan_banked must retain 512.
        let base_required = (16u64 << 30)
            .saturating_sub(generous.room(base_fit.draft(), base_fit.charge()).unwrap());
        let cand_required = (16u64 << 30)
            .saturating_sub(generous.room(chosen_fit.draft(), chosen_fit.charge()).unwrap());
        assert!(
            cand_required > base_required,
            "1024-row plan must require more bytes than 512-row plan: cand={cand_required} base={base_required}"
        );
        let tight = MemoryBudget::fixed(base_required, None);
        let (chosen_tight, form_tight) = plan_banked_with_measurements::<AssessmentMemoryCharge>(
            &manifest,
            &selected,
            resident,
            Some(PlanForm::Streamed),
            &tight,
            &measurements,
        )
        .unwrap();
        assert_eq!(form_tight, PlanForm::Streamed);
        assert_eq!(
            chosen_tight.draft().policy().limits().max_prefill_rows,
            512,
            "costlier tight-budget case must retain 512 instead of promoting to 1024"
        );
        let tight_base_bank = chosen_tight.draft().load().expert_bank().unwrap();
        assert!(
            streamed_prefill_eligible(
                selected.info.backend(),
                manifest.service.prefill,
                tight_base_bank.slots,
                tight_base_bank.ceiling,
            ),
            "tight-budget base plan must be eligible so retention is enforced by pricing/bank check: slots={} ceiling={}",
            tight_base_bank.slots,
            tight_base_bank.ceiling
        );
        // Verify candidate at the same tight budget has strictly worse modeled
        // decode cost (or fewer slots) than the retained 512 baseline.
        let tight_base_costs = match base_fit_prices
            .streamed_prefill_costs(
                chosen_tight.draft(),
                &base_manifest.definition,
                chosen_tight.charge().held_pass.get() as u64,
            )
            .unwrap()
        {
            Priced::Measured(c) => c,
            other => panic!("expected measured tight base costs, got {other:?}"),
        };
        if let Ok((cand_tight, _)) = plan_banked_with_measurements::<AssessmentMemoryCharge>(
            &cand_manifest,
            &selected,
            cand_resident,
            Some(PlanForm::Streamed),
            &tight,
            &measurements,
        ) {
            let cand_tight_costs = match cand_fit_prices
                .streamed_prefill_costs(
                    cand_tight.draft(),
                    &cand_manifest.definition,
                    cand_tight.charge().held_pass.get() as u64,
                )
                .unwrap()
            {
                Priced::Measured(c) => c,
                other => panic!("expected measured tight cand costs, got {other:?}"),
            };
            assert!(
                !streamed_prefill_cost_improves(tight_base_costs, cand_tight_costs),
                "tight 1024 candidate must not pass cost gate: base={tight_base_costs:?} cand={cand_tight_costs:?}"
            );
        }

        // 3. Inconsistent residual witness: when whole-resident prefill is
        //    smaller than resident routed compute (negative residual),
        //    streamed_prefill_costs must return Unavailable (never mask to 0.0)
        //    and promote_streamed_prefill must retain the 512-row baseline.
        let (meas_costs, streamed_figures) = match &measurements {
            Measurements::Measured {
                costs,
                streamed: Priced::Measured(f),
                ..
            } => (costs.clone(), f.clone()),
            _ => unreachable!(),
        };
        let inconsistent_prices = magnitude_executor::PlanPrices::new(
            (*meas_costs).clone(),
            streamed_figures,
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
            .streamed_prefill_costs(
                base_fit.draft(),
                &base_manifest.definition,
                base_fit_held_pass,
            )
            .unwrap();
        assert!(
            matches!(res, Priced::Unavailable(_)),
            "negative prefill residual must yield Unavailable, got {res:?}"
        );
        let retained = promote_streamed_prefill(
            &manifest,
            &selected,
            &measurements,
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
            (geom_bf16.weight_bytes_per_elem - 2.0).abs() < 1e-6,
            "expected BF16 package weight_bytes_per_elem == 2.0, got {}",
            geom_bf16.weight_bytes_per_elem
        );

        let mut q8_pkg = bf16_pkg.clone();
        for t in &mut q8_pkg.target.tensors {
            let elems: u64 = t.shape.iter().copied().product();
            t.nbytes = elems;
        }
        let geom_q8 = model_geometry_from_manifest(&definition, &q8_pkg);
        assert!(
            (geom_q8.weight_bytes_per_elem - 1.0).abs() < 1e-6,
            "expected 1-byte/weight package weight_bytes_per_elem == 1.0, got {}",
            geom_q8.weight_bytes_per_elem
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
    fn device_capability_distinguishes_measured_and_estimated_rate_sources() {
        use magnitude_cost_model::RateSource;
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

        // Without stored ExecutorCosts, capability must be explicitly tagged Estimated.
        let est = device_capability_for(&manifest, &selected[0], 8 << 30);
        assert_eq!(est.rate_source, RateSource::Estimated);
        assert!(!est.is_measured());

        // Once ExecutorCosts are stored, capability must be explicitly tagged Measured.
        crate::execution::store_fixed_costs(&catalog.topology(), &selected[0].info, empty_cache.path());
        let meas = device_capability_for(&manifest, &selected[0], 8 << 30);
        assert_eq!(meas.rate_source, RateSource::Measured);
        assert!(meas.is_measured());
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
            workload: WorkloadPrior::default(),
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
                    routed_input: None,
                    router: Router {
                        weight: WeightDescriptor::stored(
                            format!("blk.{b}.ffn_gate_inp"),
                            vec![EXPERTS, hidden],
                        ),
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
                            magnitude_executor::SEARCH_SETTINGS.error_rate,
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

        let mut group_links = std::collections::BTreeMap::new();
        group_links.insert(
            vec![0, 1],
            LinkCurve::single_regime(InterconnectKind::NvLink, 1e-6, 1e12, 1e-6),
        );
        let plan = plan_mesh_execution::<AssessmentMemoryCharge>(
            &bounded_manifest,
            vec![dev.clone(), dev.clone()],
            group_links.clone(),
            0,
        )
        .expect("2-rank mesh planning must succeed");
        assert!(
            matches!(
                plan.placement.expert_placement,
                ExpertPlacement::ExpertOwned { .. }
            ),
            "resident ExpertOwned EP must not be excluded when unsliced singleton streams but per-rank sliced experts fit: got {:?}",
            plan.placement.expert_placement
        );

        // Conversely, when `weight_bound` is too small even for per-rank sliced
        // experts on a streaming-capable backend, `plan_mesh_execution` must
        // exclude `ExpertOwned`.
        if dev.info.backend() != seismic::BackendName::Cpu {
            let mut tight_manifest = bounded_manifest;
            tight_manifest.model.weight_bound = Some(WeightBound::Room(tight_bound));
            let tight_plan = plan_mesh_execution::<AssessmentMemoryCharge>(
                &tight_manifest,
                vec![dev.clone(), dev],
                group_links,
                0,
            )
            .expect("streamed fallback planning must succeed");
            assert!(
                !matches!(
                    tight_plan.placement.expert_placement,
                    ExpertPlacement::ExpertOwned { .. }
                ),
                "tight weight_bound ({tight_bound}) that cannot fit per-rank sliced EP must exclude ExpertOwned: got {:?}",
                tight_plan.placement.expert_placement
            );
        }
    }

    #[test]
    fn model_geometry_from_definition_uses_zero_dense_ffn_for_pure_moe_and_validates_mesh_shards() {
        use magnitude_cost_model::{
            DeviceCapability, InterconnectKind, LinkCurve, PlacementInput, WorkloadPrior,
            solve_placement,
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
        moe.allow_streamed_experts = true;

        // Verify P=1 -> P=2 -> P=3 -> P=4 placement + MeshShardPlan::from_definition_for_streamed
        // + verify_prefill_decode_coverage all succeed cleanly with ffn_intermediate == 0.
        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 12e-6, 14e9, 18e-6);
        let gib = 1024u64 * 1024 * 1024;
        for p in 1..=4usize {
            let devices = vec![DeviceCapability::measured(936e9, 142e12, 21 * gib, 10e-6); p];
            let mut group_links = std::collections::BTreeMap::new();
            if p >= 2 {
                group_links.insert((0..p).collect(), link);
            }
            let placement = solve_placement(&PlacementInput {
                devices,
                group_links,
                model: geom.clone(),
                target_kv_budget_bytes: 512 << 20,
                workload: WorkloadPrior::default(),
            })
            .unwrap_or_else(|e| panic!("P={p} placement must succeed: {e}"));
            let shards = magnitude_executor::MeshShardPlan::from_definition_for_streamed(
                &definition,
                &placement,
                placement.streamed_experts,
            )
            .unwrap_or_else(|e| panic!("P={p} MeshShardPlan must succeed: {e}"));
            shards
                .verify_prefill_decode_coverage(512, 1)
                .unwrap_or_else(|e| panic!("P={p} coverage must pass: {e}"));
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
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor: 0,
                    user_reserve: 0,
                    user_cap: None,
                    commit_headroom: None,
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
                    GraphPricing::Bound(seismic::unmeasured_graph_cost(e.backend())),
                )
            })
            .collect();
        assert_eq!(rtx3090s.len(), 4);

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
                        routed_input: None,
                        router: Router {
                            weight: WeightDescriptor::stored(
                                format!("blk.{b}.ffn_gate_inp"),
                                vec![experts, hidden],
                            ),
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
                None,
                None,
                release,
            )
            .unwrap()
        };

        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 12e-6, 14e9, 18e-6);

        // 1. qwen3.8-flash-next:gguf:q2 scale (~46-50 GB weights + ~4.2 GB KV):
        //    P=2 must succeed streamed across both GPUs; P=3 and P=4 promote to resident ExpertOwned.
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
            let mut group_links = std::collections::BTreeMap::new();
            group_links.insert((0..p).collect(), link);
            let plan = plan_mesh_execution::<AssessmentMemoryCharge>(
                &qwen38_manifest,
                rtx3090s[..p].to_vec(),
                group_links,
                qwen38_kv,
            )
            .unwrap_or_else(|e| panic!("qwen3.8-scale plan_mesh_execution must succeed at P={p}: {e}"));
            plan.shards
                .verify_prefill_decode_coverage(512, 1)
                .unwrap_or_else(|e| panic!("qwen3.8-scale P={p} coverage must pass: {e}"));
            assert_eq!(plan.devices.len(), p, "P={p} should utilize all {p} GPUs");
            if p == 2 {
                assert!(
                    plan.placement.streamed_experts,
                    "48 GiB MoE on 2x 24 GiB must select streamed EP"
                );
                assert!(!plan.placement.expert_placement.is_expert_owned());
            } else {
                assert!(
                    !plan.placement.streamed_experts
                        && plan.placement.expert_placement.is_expert_owned(),
                    "48 GiB MoE on {p}x 24 GiB must promote to resident ExpertOwned"
                );
            }
        }

        // 2. qwen4-35b-a3b:gguf:q6 scale (~31 GB weights + ~12.2 GB KV):
        //    P=2, P=3, P=4 must all succeed cleanly without Infeasible.
        let qwen4_manifest = build_oversized_moe(10, 512, 8192);
        let qwen4_kv = 12_187_440_032u64;
        for p in 2..=4usize {
            let mut group_links = std::collections::BTreeMap::new();
            group_links.insert((0..p).collect(), link);
            let plan = plan_mesh_execution::<AssessmentMemoryCharge>(
                &qwen4_manifest,
                rtx3090s[..p].to_vec(),
                group_links,
                qwen4_kv,
            )
            .unwrap_or_else(|e| panic!("qwen4-scale plan_mesh_execution must succeed at P={p}: {e}"));
            plan.shards
                .verify_prefill_decode_coverage(512, 1)
                .unwrap_or_else(|e| panic!("qwen4-scale P={p} coverage must pass: {e}"));
            assert_eq!(plan.devices.len(), p);
        }

        // 3. PlanForm::Whole must still refuse oversized P=2 resident MoE.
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
    fn topology_link_curve_scales_monotonically_with_rank_count_and_automesh_groups() {
        for kind in [
            seismic::InterconnectKind::HostStaged,
            seismic::InterconnectKind::PcieP2p,
            seismic::InterconnectKind::NvLink,
        ] {
            let p2 = topology_link_curve(kind, 2);
            let p3 = topology_link_curve(kind, 3);
            let p4 = topology_link_curve(kind, 4);
            assert!(p2.is_valid() && p3.is_valid() && p4.is_valid());
            assert!(
                p2.decode_regime.latency_seconds < p3.decode_regime.latency_seconds
                    && p3.decode_regime.latency_seconds < p4.decode_regime.latency_seconds,
                "{kind:?}: decode collective latency must increase with rank count"
            );
            assert!(
                p2.prefill_regime.bandwidth_bytes_per_sec
                    > p3.prefill_regime.bandwidth_bytes_per_sec
                    && p3.prefill_regime.bandwidth_bytes_per_sec
                        > p4.prefill_regime.bandwidth_bytes_per_sec,
                "{kind:?}: algorithmic collective bandwidth must decrease with rank count"
            );
        }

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
        assert!(geom.moe.is_some());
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
            swap_used: 0,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag {
                release: at_once,
                growth: at_once,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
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
        // Give GPU 0 very low usable VRAM so single-device fallback selects GPU 1.
        let mut gpu0 = seismic::fixtures::rtx3090_granting(seismic::BackendName::Cuda, 1 << 20)
            .cuda
            .into_iter()
            .next()
            .unwrap();
        gpu0.uuid = [0x11; 16];
        let mut gpu1 = seismic::fixtures::rtx3090_cuda([0x22; 16]);
        if heterogeneous {
            gpu1.name = "NVIDIA GeForce RTX 4090".into();
        }
        fixture.cuda.push(gpu0);
        fixture.cuda.push(gpu1);
        let topology = seismic::fixtures::topology(&fixture);
        let status = fixture_status_for(&topology);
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
                    platform::GraphPricing::Bound(seismic::unmeasured_graph_cost(
                        seismic::BackendName::Cuda,
                    )),
                )
            })
            .collect();
        assert_eq!(selected.len(), 2);
        (topology, selected)
    }

    #[test]
    fn plan_mesh_execution_collapses_unsupported_output_forms_and_uses_homogeneous_peer_on_gpu1() {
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
                sharded_mesh_unsupported_feature(&def),
                None,
                "{label} must now be eligible for ShardedMeshExecutor multi-GPU placement"
            );
        }

        // Qwen4Exp (LowRankGated HyperConnections + GatedDelta) is now eligible.
        let qwen4_def = magnitude_executor::fixtures::qwen4exp_fixture_definition();
        assert_eq!(sharded_mesh_unsupported_feature(&qwen4_def), None);

        // Genuinely unsupported feature (`ShortConv`) must still enforce
        // `sharded_mesh_unsupported_feature`, collapse to P == 1 on GPU 1,
        // and reuse homogeneous GPU 0 standing costs.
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
        let label = "ShortConv";
        assert_eq!(sharded_mesh_unsupported_feature(&def), Some(label));
        let pkg = magnitude_executor::fixtures::streamed_experts_manifest(&def);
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
            sharded_mesh_unsupported_feature(&manifest.definition),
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
                routed_input: None,
                router: Router {
                    weight: WeightDescriptor::stored(format!("{p}ffn_gate_inp.weight"), [EXPERTS, H]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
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
                link,
                non_looped_geom,
                27_263_510_528,
                WorkloadPrior::default(),
            ))
            .is_err(),
            "non-looped 48-physical-layer geometry must overflow 2x 29 GiB usable VRAM"
        );
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            looped_geom,
            27_263_510_528,
            WorkloadPrior::default(),
        ))
        .expect("Inkling-2-Mini looped geometry must find feasible P=2 placement on 2x RTX 5090");
        assert_eq!(plan.active_devices, vec![0, 1]);
        assert!(matches!(
            plan.expert_placement,
            ExpertPlacement::ExpertOwned { .. }
        ));
    }

    #[test]
    fn build_placement_input_deducts_overhead_attaches_elastic_reserve_and_plan_mesh_uses_live_budget() {
        use magnitude_cost_model::{InterconnectKind, LinkCurve, RateSource};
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
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor: 0,
                    user_reserve: 0,
                    user_cap: None,
                    commit_headroom: None,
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
                    GraphPricing::Bound(seismic::unmeasured_graph_cost(e.backend())),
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
        let overhead = mesh_rank_overhead_for_resident(&definition, &resident, &selected[0])
            .rank0_device_overhead_bytes;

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
                per_rank_rank0_overhead: None,
                per_rank_banked_overhead: None,
                per_rank_banked_rank0_overhead: None,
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
                    cap.vram_available_bytes,
                    live_dxgi.saturating_sub(overhead),
                    "P={p} rank {r} must use live DXGI budget minus per-rank overhead"
                );
                assert!(
                    cap.elastic_bank_reserve_bytes > 0,
                    "P={p} rank {r} WDDM GPU must populate elastic_bank_reserve_bytes"
                );
                assert_eq!(
                    cap.elastic_bank_reserve_bytes,
                    mesh_budget.rank_elastic_bank_reserve_bytes(r)
                );
                assert_eq!(cap.rate_source, RateSource::Estimated);
            }
        }

        // Verify `plan_mesh_execution` uses live budget (`12 GiB`) rather than static (`16 GiB`)
        // and populates `per_rank_overhead_bytes`.
        let mut links = std::collections::BTreeMap::new();
        links.insert(
            vec![0, 1],
            LinkCurve::single_regime(InterconnectKind::PcieP2p, 15e-6, 40e9, 20e-6),
        );
        let mesh_plan = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            selected[..2].to_vec(),
            links,
            512 * MIB,
        )
        .expect("live mesh planning must succeed");
        assert_eq!(mesh_plan.budget.devices[0].available, live_dxgi);
        assert_eq!(mesh_plan.per_rank_overhead_bytes.len(), mesh_plan.devices.len());
    }

    #[test]
    fn single_device_fallback_succeeds_for_streamed_moe_with_min_streamed_bank_bytes() {
        use magnitude_cost_model::{
            DeviceCapability, ModelGeometry, MoeGeometry, PlacementInput, WorkloadPrior,
            solve_placement,
        };
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Issue #453 regression: 2x 8 GB GPUs (`devices set auto`) running a
        // streamed MoE collapsed to `P = 1` (empty `group_links`, e.g. a model
        // gated off multi-GPU or with unavailable peer links). Even when live
        // VRAM minus overhead cannot hold full-context KV + bank floor
        // simultaneously in `solve_placement`, once `plan_execution` succeeds
        // on GPU 0 the synthetic single-device fallback MUST include
        // `min_streamed_bank_bytes` + `streamed_overhead_delta_bytes` so
        // `solve_placement` never fails with
        // `no feasible placement found across 2/1 candidate(s)`.
        let mut model = ModelGeometry::dense(2048, 0, 2, 16, 40, 248_320, 0.5625, 256);
        model.head_dim = Some(256);
        model.moe_shared_intermediate = 512;
        let mut moe = MoeGeometry::resident(256, 8, 2048, 512, 0.31);
        moe.streamed_experts = true;
        moe.allow_streamed_experts = true;
        moe.min_streamed_bank_bytes = 2 * GIB;
        moe.streamed_overhead_delta_bytes = 512 * MIB;
        model.moe = Some(moe);

        let kv_budget = 1940 * MIB;
        let needed = single_device_fallback_vram_needed(&model, kv_budget);
        let gpu_fallback = DeviceCapability::measured(448e9, 16e12, needed, 20e-6);
        let gpu_disabled = DeviceCapability::measured(448e9, 16e12, 0, 20e-6);
        let fallback_input = PlacementInput {
            devices: vec![gpu_fallback, gpu_disabled],
            group_links: std::collections::BTreeMap::new(),
            model,
            target_kv_budget_bytes: kv_budget,
            workload: WorkloadPrior::interactive(512),
        };
        let plan = solve_placement(&fallback_input)
            .expect("single-device fallback with streamed bank floor must be feasible");
        assert!(plan.is_single_device());
        assert!(plan.streamed_experts);
        assert_eq!(plan.active_devices, vec![0]);
    }

    /// Issue #453 follow-up regression (`2x RTX 3060 Ti 8 GB`, `8_084_258_816` B
    /// usable per card, 44 GiB RAM):
    /// 1. `build_placement_input` preserves exact `per_rank_banked_overhead` via
    ///    `DeviceCapability::streamed_vram_available_bytes` even when
    ///    `banked_overhead < resident_overhead` (never clamping up to resident).
    /// 2. `plan_mesh_execution` pools both 8 GB cards for KV + weights that
    ///    exceed a single card (`9 GiB` KV -> `P = 2`, never single-card OOM).
    /// 3. When a load genuinely exceeds pooled `2x 8 GB` VRAM (`17 GiB` KV),
    ///    `plan_mesh_execution` surfaces `PlanError::Resource(DeviceMemory)`
    ///    reporting the pooled 2-card budget (`~16.17 GB`), never falling back
    ///    to a misleading single-card `8.08 GB` shortage.
    #[test]
    fn two_x_8gb_multi_gpu_plan_mesh_execution_preserves_banked_overhead_and_pooled_shortage() {
        use magnitude_cost_model::{InterconnectKind, LinkCurve};
        use magnitude_executor::{
            AssessmentMemoryCharge, ExecutionPath, ResourceKind,
            fixtures::{streamed_experts_manifest, tiny_definition},
            platform::{DeviceRequest, GraphPricing, ReleaseRate},
        };
        use magnitude_family_contracts::{
            ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block,
            Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId,
            FeedForwardUp, HeadNorm, HistoryRows, HistorySource, InputNorm, InputSemantics,
            MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection,
            ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
            RouteNormalization, RoutedFfn, Router, RouterInput, RowProducer, RowRounding,
            ScoreFunction, Sublayer, TokenDomain, ValueNorm, ValueSource, WeightDescriptor,
        };

        const GIB: u64 = 1 << 30;
        const CARD_VRAM: u64 = 8_084_258_816;

        let mut reports = seismic::fixtures::rtx3090_host();
        reports.host.value = 44 * GIB;
        let base_uuid = seismic::fixtures::rtx3090_uuid();
        for i in 0..2u8 {
            let mut uuid = base_uuid;
            uuid[15] ^= i;
            let mut cuda = seismic::fixtures::rtx3090_cuda(uuid);
            cuda.total = CARD_VRAM;
            cuda.max_allocation = CARD_VRAM;
            cuda.memory = seismic::fixtures::CudaMemory::Own {
                usable: Ok(CARD_VRAM),
            };
            reports.cuda.push(cuda);
        }
        let topo = seismic::fixtures::topology(&reports);
        let now = std::time::Instant::now();
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: seismic::HostSample {
                    at: now,
                    page_bytes: 4_096,
                    total: 44 * GIB,
                    supply: seismic::Supply {
                        free_beyond_target: (36 * GIB) as i64,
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
                    swap_used: 0,
                    own_reclaimed: None,
                    wired: None,
                    harm: None,
                    pressure: Some(seismic::PressureLevel::Normal),
                    psi_stall_us: None,
                    lag: seismic::Lag {
                        release: std::time::Duration::ZERO,
                        growth: std::time::Duration::ZERO,
                    },
                    applied_floor: 0,
                    user_reserve: 0,
                    user_cap: None,
                    commit_headroom: None,
                },
                volumes: Vec::new(),
                executors: topo.executors().iter().map(seismic::Executor::id).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let gpus: Vec<SelectedDevice> = topo
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Cuda)
            .map(|e| {
                platform::selected(
                    &topo,
                    &status,
                    &release,
                    e.clone(),
                    GraphPricing::Bound(seismic::unmeasured_graph_cost(e.backend())),
                )
            })
            .collect();
        assert_eq!(gpus.len(), 2);

        // 2-layer MoE with `kv_heads = 2` so attention KV shards cleanly across 2 GPUs.
        let hidden = 256u64;
        let heads = 8u64;
        let kv_heads = 2u64;
        let head_dim = 64u64;
        let vocab = 256u64;
        let experts = 32u64;
        let selected_experts = 4u64;
        let exp_inter = 128u64;
        let rms = |name: String, width: u64| RmsNorm {
            weight: WeightDescriptor::stored(name, vec![width]),
            epsilon: 1e-6,
        };
        let mut blocks = Vec::with_capacity(2);
        for l in 0..2u64 {
            let p = format!("blk.{l}.");
            blocks.push(Block {
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(rms(format!("{p}attn_norm.weight"), hidden)),
                        op: Operator::Attention(Box::new(Attention {
                            heads,
                            kv_heads,
                            width: head_dim,
                            query: QueryProjection::Full(WeightDescriptor::stored(
                                format!("{p}attn_q.weight"),
                                vec![heads * head_dim, hidden],
                            )),
                            query_keys: QueryKeys::Direct,
                            gate: AttentionGate::None,
                            query_norm: HeadNorm::None,
                            history: vec![HistorySource::visible(HistoryRows::Own(
                                RowProducer::Projected(ProjectedRows {
                                    key: WeightDescriptor::stored(
                                        format!("{p}attn_k.weight"),
                                        vec![kv_heads * head_dim, hidden],
                                    ),
                                    value: ValueSource::Projected(WeightDescriptor::stored(
                                        format!("{p}attn_v.weight"),
                                        vec![kv_heads * head_dim, hidden],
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
                            scale: 1.0 / (head_dim as f64).sqrt(),
                            media_rows: MediaRowAttention::Causal,
                            sinks: AttentionSinks::None,
                            output: OutputProjection::Full(WeightDescriptor::stored(
                                format!("{p}attn_output.weight"),
                                vec![hidden, heads * head_dim],
                            )),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(rms(format!("{p}ffn_norm.weight"), hidden)),
                        op: Operator::RoutedFfn(Box::new(RoutedFfn {
                            experts,
                            selected: selected_experts,
                            intermediate: exp_inter,
                            routed_input: None,
                            router: Router {
                                weight: WeightDescriptor::stored(
                                    format!("{p}ffn_gate_inp.weight"),
                                    vec![experts, hidden],
                                ),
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
                                gate: WeightDescriptor::stored(
                                    format!("{p}ffn_gate_exps.weight"),
                                    vec![experts, exp_inter, hidden],
                                ),
                                up: WeightDescriptor::stored(
                                    format!("{p}ffn_up_exps.weight"),
                                    vec![experts, exp_inter, hidden],
                                ),
                            },
                            expert_down: WeightDescriptor::stored(
                                format!("{p}ffn_down_exps.weight"),
                                vec![experts, hidden, exp_inter],
                            ),
                            expert_scale: None,
                            expert_output_norm: None,
                            input_basis: None,
                            latent: None,
                            shared: None,
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
                transition: None,
            });
        }
        let definition = ModelDefinition {
            family: FamilyId("issue-453-two-x-8gb-test".into()),
            artifact_identity: tiny_definition().artifact_identity,
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden,
                vocabulary: vocab,
                context_limit: 8192,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: WeightDescriptor::stored("token_embd.weight", vec![vocab, hidden]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks,
                exit: ExitForm {
                    norm: ExitNorm::Rms(rms("output_norm.weight".into(), hidden)),
                    output: WeightDescriptor::stored("output.weight", vec![vocab, hidden]),
                    softcap: None,
                    unpadded_vocabulary: None,
                },
                input_basis: None,
            },
            head: None,
            vision: None,
            draft: None,
        };
        let pkg = streamed_experts_manifest(&definition);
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

        // 1. Verify `build_placement_input` preserves `banked_overhead < resident_overhead`.
        let per_rank: Vec<MemoryBudget> = gpus
            .iter()
            .map(MemoryBudget::of_selected_live)
            .collect::<Result<_, _>>()
            .unwrap();
        let mesh_budget = magnitude_executor::MeshBudget::from_budgets(per_rank).unwrap();
        let live_card_vram = mesh_budget.devices[0].available;
        assert!(
            live_card_vram > 6 * GIB && live_card_vram <= CARD_VRAM,
            "expected ~8 GB live per-card VRAM, got {live_card_vram}"
        );
        assert_eq!(mesh_budget.devices[1].available, live_card_vram);
        let resident = plan_resident(&manifest, &gpus[0]).unwrap();
        let geom = model_geometry_from_load(&definition, resident.load());
        let no_costs: Vec<Option<&magnitude_executor::assessment::ExecutorCosts>> = vec![None; 2];
        let input = build_placement_input(PlacementInputParams {
            selected: &gpus,
            budget: &mesh_budget,
            per_rank_overhead: &[2 * GIB, 2 * GIB],
            per_rank_rank0_overhead: None,
            per_rank_banked_overhead: Some(&[GIB, GIB]),
            per_rank_banked_rank0_overhead: None,
            per_rank_costs: &no_costs,
            group_links: std::collections::BTreeMap::new(),
            model: geom,
            target_kv_budget_bytes: 4 * GIB,
            prefill_tokens: manifest.service.prefill_tokens() as u64,
            min_streamed_bank_bytes: None,
        });
        for (r, cap) in input.devices.iter().enumerate() {
            assert_eq!(
                cap.vram_available_bytes,
                live_card_vram - 2 * GIB,
                "rank {r} resident budget must deduct resident overhead"
            );
            assert_eq!(
                cap.streamed_vram_available_bytes,
                Some(live_card_vram - GIB),
                "rank {r} streamed budget must preserve exact lower banked overhead without clamping up"
            );
        }

        // 2. KV budget exceeding 1 card (`9 GiB > 8.08 GB`) yet fitting pooled
        //    `2x 8 GB` (`4.5 GiB/card`) must succeed on `P = 2`.
        let mut links = std::collections::BTreeMap::new();
        links.insert(
            vec![0, 1],
            LinkCurve::single_regime(InterconnectKind::HostStaged, 20e-6, 12e9, 18e-6),
        );
        let plan_p2 = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            gpus.clone(),
            links.clone(),
            9 * GIB,
        )
        .expect("9 GiB KV must pool across 2x 8 GB GPUs instead of failing against 1 card");
        assert_eq!(plan_p2.placement.active_devices, vec![0, 1]);
        assert_eq!(plan_p2.devices.len(), 2);

        // 3. KV budget genuinely exceeding pooled `2x 8 GB` (`17 GiB > 16.17 GB`)
        //    must report pooled 2-card VRAM (`2 * live_card_vram`), NOT single-card VRAM.
        let err = plan_mesh_execution::<AssessmentMemoryCharge>(
            &manifest,
            gpus,
            links,
            17 * GIB,
        )
        .err()
        .expect("17 GiB KV must be infeasible on 2x 8 GB");
        match err {
            ExecutionPlanningError::Plan(PlanError::Resource(cap)) => {
                assert_eq!(cap.resource, ResourceKind::DeviceMemory);
                assert_eq!(
                    cap.available,
                    2 * live_card_vram,
                    "2-GPU shortage must report pooled 2-card available VRAM ({}), not single-card ({})",
                    2 * live_card_vram,
                    live_card_vram
                );
                assert!(
                    cap.required > cap.available,
                    "pooled required ({}) must exceed pooled available ({})",
                    cap.required,
                    cap.available
                );
            }
            other => panic!("expected PlanError::Resource(DeviceMemory), got {other:?}"),
        }
    }

    #[test]
    fn apply_exact_recurrent_weight_bytes_matches_fused_for_split_append_rows() {
        use magnitude_family_contracts::{
            Block, GateFunction, GateNormOrder, GateProjection, GatedDelta, ImportTransform,
            InputNorm, Operator, OutputForm, RecurrentDecay, RecurrentGate, RecurrentHeadMapping,
            RmsNorm, RowPart, Sublayer, WeightDescriptor,
        };
        use std::collections::HashMap;

        const H: u64 = 1024;
        const NK: u64 = 8;
        const NV: u64 = 16;
        const DK: u64 = 64;
        const DV: u64 = 64;
        const P: u64 = 3;
        const Q_ROWS: u64 = NK * DK;
        const K_ROWS: u64 = P * NK * DK;
        const V_ROWS: u64 = P * NV * DV;
        const CH: u64 = Q_ROWS + K_ROWS + V_ROWS;
        const INNER: u64 = NV * DV;
        const BETA_ROWS: u64 = P * NV;

        let make_def = |qkv: WeightDescriptor| {
            let delta = GatedDelta {
                convolution_width: 4,
                key_heads: NK,
                value_heads: NV,
                width: DK,
                value_width: Some(DV),
                householder_steps: P,
                head_mapping: RecurrentHeadMapping::Grouped,
                query_key_value: qkv,
                convolution: WeightDescriptor::stored("blk.0.ssm_conv1d.weight", [CH, 4]),
                beta: WeightDescriptor::stored("blk.0.ssm_beta.weight", [BETA_ROWS, H]),
                decay: RecurrentDecay::PerHead {
                    alpha: WeightDescriptor::stored("blk.0.ssm_alpha.weight", [NV, H]),
                    time_bias: WeightDescriptor::stored("blk.0.ssm_dt.bias", [NV]),
                    decay: WeightDescriptor::stored("blk.0.ssm_a", [NV]),
                    decay_min: Some(-20.0),
                },
                key_norm_epsilon: 1e-6,
                norm: RmsNorm {
                    weight: WeightDescriptor::stored("blk.0.ssm_norm.weight", [INNER]),
                    epsilon: 1e-5,
                },
                gate_norm_order: GateNormOrder::GateBeforeNorm,
                output_gate: RecurrentGate {
                    projection: GateProjection::Full(WeightDescriptor::stored(
                        "blk.0.attn_gate.weight",
                        [INNER, H],
                    )),
                    function: GateFunction::Silu,
                },
                output: WeightDescriptor::stored("blk.0.attn_output.weight", [H, INNER]),
            };
            let mut def = magnitude_executor::fixtures::tiny_definition();
            def.decoder.hidden = H;
            def.decoder.blocks = vec![Block {
                sublayers: vec![Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: WeightDescriptor::stored("blk.0.attn_norm.weight", [H]),
                        epsilon: 1e-5,
                    }),
                    op: Operator::GatedDelta(Box::new(delta)),
                    post_conv: None,
                    output: OutputForm::Residual,
                }],
                transition: None,
            }];
            def
        };

        let fused_qkv = WeightDescriptor::stored("blk.0.attn_qkv.weight", [CH, H]);
        let mut split_qkv = WeightDescriptor::stored("blk.0.attn_q.weight", [Q_ROWS, H]);
        split_qkv.shape = vec![CH, H];
        split_qkv.transforms.push(ImportTransform::AppendRows {
            parts: vec![
                RowPart { tensor: "blk.0.attn_k.weight".into(), rows: K_ROWS, grid: None },
                RowPart { tensor: "blk.0.attn_v.weight".into(), rows: V_ROWS, grid: None },
            ],
        });

        let fused_def = make_def(fused_qkv);
        let split_def = make_def(split_qkv);

        let bytes: HashMap<&str, u64> = HashMap::from([
            ("blk.0.attn_qkv.weight", CH * H * 2),
            ("blk.0.attn_q.weight", Q_ROWS * H * 2),
            ("blk.0.attn_k.weight", K_ROWS * H * 2),
            ("blk.0.attn_v.weight", V_ROWS * H * 2),
            ("blk.0.attn_output.weight", H * INNER * 2),
            ("blk.0.ssm_beta.weight", BETA_ROWS * H * 2),
            ("blk.0.attn_gate.weight", INNER * H * 2),
            ("blk.0.ssm_alpha.weight", NV * H * 2),
        ]);

        let mut fused_geom = model_geometry_from_definition(&fused_def, 2.0);
        let mut split_geom = model_geometry_from_definition(&split_def, 2.0);
        apply_exact_recurrent_weight_bytes(&fused_def, &mut fused_geom, |n| bytes.get(n).copied());
        apply_exact_recurrent_weight_bytes(&split_def, &mut split_geom, |n| bytes.get(n).copied());

        let expected = (CH + INNER + BETA_ROWS + INNER + NV) * H * 2;
        assert_eq!(
            fused_geom.recurrent.as_ref().unwrap().total_sharded_weight_bytes,
            expected
        );
        assert_eq!(
            split_geom.recurrent.as_ref().unwrap().total_sharded_weight_bytes,
            expected,
            "split Q + AppendRows(K, V) must count all parts, not just Q"
        );

        // Missing any AppendRows part must fall back cleanly rather than undercounting.
        let mut missing_geom = model_geometry_from_definition(&split_def, 1.0);
        let baseline = missing_geom.recurrent.as_ref().unwrap().total_sharded_weight_bytes;
        apply_exact_recurrent_weight_bytes(&split_def, &mut missing_geom, |n| {
            (n != "blk.0.attn_v.weight").then(|| bytes.get(n).copied()).flatten()
        });
        assert_eq!(
            missing_geom.recurrent.as_ref().unwrap().total_sharded_weight_bytes,
            baseline
        );
    }
}

