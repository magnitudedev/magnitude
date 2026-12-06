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
    platform::select_recorded(catalog, manifest.path, manifest.device, &manifest.release, manifest.kernel_cache.as_deref())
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

/// Extra device memory headroom above a whole-resident 512-row plan required
/// to promote prefill launches to 2048 rows (+~570 MiB workspace).
pub const PREFILL_2048_HEADROOM_BYTES: u64 = 2 << 30;
/// Extra device memory headroom above a whole-resident 512-row plan required
/// to promote prefill launches to 4096 rows (+~1.33 GiB workspace).
pub const PREFILL_4096_HEADROOM_BYTES: u64 = 4 << 30;

/// The VRAM-gated prefill launch row count for a whole-resident load on
/// `backend` with `headroom_bytes` spare device memory beyond the 512-row
/// whole-resident plan (weights, KV state, and 512-row scratch).
///
/// Only [`PrefillAllowance::Auto`] on CUDA and Metal promotes; tight budgets,
/// streamed loads, explicit prefill budgets (including explicit 512), and
/// other backends preserve the requested token allowance verbatim.
pub const fn vram_gated_prefill_rows(
    backend: seismic::BackendName,
    prefill: PrefillAllowance,
    headroom_bytes: u64,
) -> usize {
    let PrefillAllowance::Auto = prefill else {
        return prefill.tokens();
    };
    let current_rows = prefill.tokens();
    if !matches!(backend, seismic::BackendName::Cuda | seismic::BackendName::Metal) {
        return current_rows;
    }
    if headroom_bytes >= PREFILL_4096_HEADROOM_BYTES {
        4096
    } else if headroom_bytes >= PREFILL_2048_HEADROOM_BYTES {
        2048
    } else {
        current_rows
    }
}

/// When a whole-resident load on CUDA or Metal has ample VRAM headroom beyond
/// its auto 512-row plan, promote `max_launch_rows` and `max_prefill_rows`
/// to `4096` (or `2048`), keeping the original 512-row whole plan if a larger
/// launch class would not fit whole.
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
    let headroom = budget
        .room(whole.draft(), whole.charge())
        .map_err(ExecutionPlanningError::Plan)?;
    let target_rows =
        vram_gated_prefill_rows(selected.info.backend(), manifest.service.prefill, headroom);
    if target_rows <= current_rows {
        return Ok(whole);
    }
    let candidates: &[usize] = if target_rows >= 4096 {
        &[4096, 2048]
    } else {
        &[2048]
    };
    for &rows in candidates {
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
            if check_recording(&promoted_whole).is_ok() {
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
    let max_rows = streamed_prefill_max_rows(current_rows, base_places);
    if max_rows <= current_rows {
        return streamed;
    }
    let Priced::Measured(base_plan_prices) = base_prices else {
        return streamed;
    };
    let base_held_pass = streamed.charge().held_pass.get() as u64;
    let Ok(Priced::Measured(base_costs)) = base_plan_prices.streamed_prefill_costs(
        streamed.draft(),
        &manifest.definition,
        base_held_pass,
    ) else {
        return streamed;
    };
    for &rows in &[2048usize, 1024] {
        if rows > max_rows || rows <= current_rows {
            continue;
        }
        let mut promoted_manifest = manifest.clone();
        promoted_manifest.service.prefill = PrefillAllowance::Explicit(rows);
        let Ok(promoted_resident) = plan_resident(&promoted_manifest, selected) else {
            continue;
        };
        let promoted_prices = plan_prices(measurements, &promoted_resident);
        let Priced::Measured(promoted_plan_prices) = &promoted_prices else {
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
            continue;
        };
        let Ok(promoted_streamed) =
            promoted_short.streamed(&promoted_manifest.definition, &promoted_prices, budget)
        else {
            continue;
        };
        let Some(promoted_bank) = promoted_streamed.draft().load().expert_bank() else {
            continue;
        };
        if !streamed_prefill_retains_bank(
            base_slots,
            base_host_slots,
            promoted_bank.slots,
            promoted_bank.host_slots,
            promoted_bank.floor(),
            promoted_bank.places,
        ) || check_recording(&promoted_streamed).is_err()
        {
            continue;
        }
        let promoted_held_pass = promoted_streamed.charge().held_pass.get() as u64;
        let Ok(Priced::Measured(promoted_costs)) = promoted_plan_prices.streamed_prefill_costs(
            promoted_streamed.draft(),
            &promoted_manifest.definition,
            promoted_held_pass,
        ) else {
            continue;
        };
        if streamed_prefill_cost_improves(base_costs, promoted_costs) {
            return promoted_streamed;
        }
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
    fn vram_gated_prefill_rows_promotes_by_headroom_and_backend() {
        for backend in [seismic::BackendName::Cuda, seismic::BackendName::Metal] {
            // Tight headroom stays at 512.
            assert_eq!(vram_gated_prefill_rows(backend, PrefillAllowance::Auto, 0), 512);
            assert_eq!(
                vram_gated_prefill_rows(backend, PrefillAllowance::Auto, PREFILL_2048_HEADROOM_BYTES - 1),
                512
            );
            // >= 2 GiB promotes to 2048.
            assert_eq!(
                vram_gated_prefill_rows(backend, PrefillAllowance::Auto, PREFILL_2048_HEADROOM_BYTES),
                2048
            );
            assert_eq!(
                vram_gated_prefill_rows(backend, PrefillAllowance::Auto, PREFILL_4096_HEADROOM_BYTES - 1),
                2048
            );
            // >= 4 GiB promotes to 4096.
            assert_eq!(
                vram_gated_prefill_rows(backend, PrefillAllowance::Auto, PREFILL_4096_HEADROOM_BYTES),
                4096
            );
            // Explicit budgets (including explicit 512 and sub-decode 8) are preserved verbatim.
            assert_eq!(vram_gated_prefill_rows(backend, PrefillAllowance::Explicit(8), 64 << 30), 8);
            assert_eq!(vram_gated_prefill_rows(backend, PrefillAllowance::Explicit(256), 64 << 30), 256);
            assert_eq!(vram_gated_prefill_rows(backend, PrefillAllowance::Explicit(512), 64 << 30), 512);
            assert_eq!(vram_gated_prefill_rows(backend, PrefillAllowance::Explicit(1024), 64 << 30), 1024);
        }
        // CPU and Vulkan stay at 512 regardless of headroom.
        for backend in [seismic::BackendName::Cpu, seismic::BackendName::Vulkan] {
            assert_eq!(vram_gated_prefill_rows(backend, PrefillAllowance::Auto, 128 << 30), 512);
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
        assert_eq!(
            vram_gated_prefill_rows(seismic::BackendName::Metal, explicit_512.prefill, 64 << 30),
            512
        );
        assert_eq!(
            vram_gated_prefill_rows(seismic::BackendName::Cuda, explicit_512.prefill, 64 << 30),
            512
        );
        // Standard auto 512 does promote on Metal/CUDA when headroom is available.
        let auto_service = crate::options::standard_service_limits();
        assert_eq!(auto_service.prefill_tokens(), 512);
        assert_eq!(
            vram_gated_prefill_rows(seismic::BackendName::Metal, auto_service.prefill, 64 << 30),
            4096
        );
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
                convert: 0.0,
                transfer: Some(magnitude_cost_model::ReadLine::new(5e-6, 1.0 / 50e9).unwrap()),
                routed_zerocopy: Some(1.0 / 45e9),
                sm_pull_bulk: None,
                transfer_stall_share: Some(0.05),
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
}

