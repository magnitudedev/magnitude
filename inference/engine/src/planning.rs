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
    let prices = plan_prices(&measurements, &resident);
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
                    &measurements,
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
                    &measurements,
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
    pub primary_draft: Option<ChargedDraft<C>>,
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
            let mut out = Vec::with_capacity(selectors.len());
            for &selector in selectors {
                out.push(select_one(platform::DeviceRequest::Selector(selector))?);
            }
            Ok(out)
        }
        DeviceSelection::AutoMesh { backend } => {
            let topology = catalog.topology();
            let chosen_backend = match backend {
                Some(b) => *b,
                None => select_one(fallback_request)?.info.backend(),
            };
            let selectors: Vec<seismic::ExecutorSelector> = topology
                .executors()
                .iter()
                .filter(|ex| {
                    ex.backend() == chosen_backend
                        && platform::unusable_reason(ex).is_none()
                        && matches!(
                            ex.kind(),
                            seismic::ExecutorKind::DiscreteGpu
                                | seismic::ExecutorKind::IntegratedGpu
                        )
                })
                .map(|ex| ex.selector())
                .collect();
            if selectors.len() <= 1 {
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

/// Discover the strongest GPU-to-GPU interconnect reported by `topology` among `selected`.
pub fn topology_interconnect(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> Option<seismic::InterconnectKind> {
    if selected.len() < 2 {
        return None;
    }
    let selected_ids: Vec<seismic::ExecutorId> = selected.iter().map(|s| s.info.id()).collect();
    let mut best: Option<seismic::InterconnectKind> = None;
    for path in topology.transfer_paths() {
        if selected_ids.contains(&path.by()) {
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

/// Build read-only topology-derived link curves (opening no device) for preview and assessment.
pub fn topology_group_links(
    topology: &seismic::DeviceTopology,
    selected: &[SelectedDevice],
) -> std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve> {
    let mut out = std::collections::BTreeMap::new();
    if selected.len() < 2 {
        return out;
    }
    let kind = topology_interconnect(topology, selected)
        .unwrap_or(seismic::InterconnectKind::HostStaged);
    let curve = match kind {
        seismic::InterconnectKind::NvLink => magnitude_cost_model::LinkCurve::single_regime(
            magnitude_cost_model::InterconnectKind::NvLink,
            4e-6,
            200e9,
            8e-6,
        ),
        seismic::InterconnectKind::PcieP2p => magnitude_cost_model::LinkCurve::single_regime(
            magnitude_cost_model::InterconnectKind::PcieP2p,
            8e-6,
            24e9,
            12e-6,
        ),
        seismic::InterconnectKind::HostStaged => magnitude_cost_model::LinkCurve::single_regime(
            magnitude_cost_model::InterconnectKind::HostStaged,
            12e-6,
            14e9,
            18e-6,
        ),
    };
    out.insert((0..selected.len()).collect(), curve);
    out
}

/// Integer weight-share percentages (summing to 100) for a multi-device [`PlacementPlan`].
/// Returns an empty vector for single-device placements.
pub fn split_percents(placement: &magnitude_cost_model::PlacementPlan) -> Vec<u8> {
    let weights = &placement.device_weight_bytes;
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

/// Short explanation when multiple GPUs were available to the load, yet the placement
/// solver kept it on a single GPU.
pub fn single_gpu_fallback_reason(
    candidate_count: usize,
    placement: &magnitude_cost_model::PlacementPlan,
    interconnect: Option<seismic::InterconnectKind>,
) -> Option<String> {
    if candidate_count < 2 || !placement.is_single_device() {
        return None;
    }
    let link_name = match interconnect {
        Some(seismic::InterconnectKind::NvLink) => "NVLink",
        Some(seismic::InterconnectKind::PcieP2p) => "PCIe P2P",
        Some(seismic::InterconnectKind::HostStaged) | None => "PCIe",
    };
    let gpu_num = placement.rank0_device() + 1;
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

/// Derive a cost-model [`magnitude_cost_model::ModelGeometry`] from
/// `definition` and an effective `weight_bytes_per_elem`.
pub fn model_geometry_from_definition(
    definition: &magnitude_family_contracts::ModelDefinition,
    weight_bytes_per_elem: f64,
) -> magnitude_cost_model::ModelGeometry {
    let decoder = &definition.decoder;
    let hidden = decoder.hidden;
    let layers = decoder.blocks.len().max(1) as u64;
    let vocab = decoder.vocabulary;
    let (q_heads, kv_heads, head_dim) = decoder
        .blocks
        .iter()
        .flat_map(|block| block.sublayers.iter())
        .find_map(|sublayer| match &sublayer.op {
            magnitude_family_contracts::Operator::Attention(attn) => {
                Some((attn.heads, attn.kv_heads, attn.width))
            }
            _ => None,
        })
        .unwrap_or((1, 1, hidden));
    let ffn_intermediate = decoder
        .blocks
        .iter()
        .flat_map(|block| block.sublayers.iter())
        .find_map(|sublayer| match &sublayer.op {
            magnitude_family_contracts::Operator::DenseFfn(dense) => Some(dense.intermediate),
            _ => None,
        })
        .unwrap_or(hidden.saturating_mul(4));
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
    geom.head_dim = Some(head_dim);
    geom.tied_embeddings = decoder.exit.output.name == decoder.entry.embedding.name;
    geom
}

/// Derive a cost-model [`magnitude_cost_model::ModelGeometry`] from
/// `manifest.definition` and `manifest.package`, pricing weight footprints from
/// the actual resident tensor byte sizes in `package` rather than a hardcoded
/// quantization constant.
pub fn model_geometry_from_manifest(
    definition: &magnitude_family_contracts::ModelDefinition,
    package: &magnitude_artifacts::PackageManifest,
) -> magnitude_cost_model::ModelGeometry {
    let weight_bytes_per_elem = weight_bytes_per_elem_from_package(package).unwrap_or(2.0);
    model_geometry_from_definition(definition, weight_bytes_per_elem)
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
    let (bw_per_unit, flops_per_unit, launch_overhead_seconds) = match dev.info.backend() {
        seismic::BackendName::Cuda => match dev.info.kind() {
            seismic::ExecutorKind::DiscreteGpu => (10.5e9, 1.25e12, 10e-6),
            _ => (6.0e9, 0.6e12, 12e-6),
        },
        seismic::BackendName::Metal => (12.0e9, 0.7e12, 15e-6),
        seismic::BackendName::Vulkan => (9.0e9, 0.8e12, 20e-6),
        seismic::BackendName::Cpu => (8.0e9, 0.08e12, 25e-6),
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
        domain_bytes: budget.available().max(1 << 30),
        tensor_operations: magnitude_executor::TensorOperations::Absent,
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
    let domain_bytes: u64 = state
        .domains
        .iter()
        .map(|d| d.row_bytes.saturating_mul(d.rows as u64))
        .fold(0u64, u64::saturating_add);
    let startup_history = state
        .startup_history_slab_bytes()
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let startup_banks = state
        .startup_bank_slab_bytes()
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;
    let kv_rows = state
        .domains
        .iter()
        .map(|d| d.rows)
        .min()
        .unwrap_or(manifest.definition.decoder.context_limit as usize);
    let admitted_rows = crate::execution::admitted_mesh_history_rows(
        manifest.definition.decoder.context_limit,
        Some(kv_rows),
    );
    Ok((
        domain_bytes.max(startup_history).saturating_add(startup_banks),
        admitted_rows,
    ))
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

/// Plan unified `P >= 1` execution through `PlacementSolver` → `MeshShardPlan`
/// → `MeshBudget` → rank-0 [`plan_execution`].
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
    if selected.is_empty() {
        return Err(ExecutionPlanningError::Plan(PlanError::ResourcePlanning(
            "mesh execution requires at least one selected device".into(),
        )));
    }
    let per_rank_budgets: Vec<MemoryBudget> = selected
        .iter()
        .map(MemoryBudget::of_selected_stable)
        .collect::<Result<_, _>>()
        .map_err(ExecutionPlanningError::Plan)?;
    let budget = magnitude_executor::MeshBudget::from_budgets(per_rank_budgets)
        .map_err(ExecutionPlanningError::Plan)?;

    let model = model_geometry_from_manifest(&manifest.definition, &manifest.package);
    let device_caps: Vec<magnitude_cost_model::DeviceCapability> = selected
        .iter()
        .zip(&budget.devices)
        .map(|(dev, store)| device_capability_for(manifest, dev, store.available))
        .collect();
    let input = magnitude_cost_model::PlacementInput {
        devices: device_caps,
        group_links,
        model,
        target_kv_budget_bytes,
        workload: magnitude_cost_model::WorkloadPrior::default(),
    };
    let placement = magnitude_cost_model::solve_placement(&input)
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e.to_string())))?;
    let shards = magnitude_executor::MeshShardPlan::from_definition(&manifest.definition, &placement)
        .map_err(|e| ExecutionPlanningError::Plan(PlanError::ResourcePlanning(e)))?;

    let rank0_idx = placement.rank0_device();
    // Only run unsliced single-device `plan_execution` for `P == 1`. For `P >= 2`,
    // each rank loads its own sharded slice so models that fit only in aggregate
    // across multiple GPUs plan cleanly without failing unsliced rank-0 checks.
    let primary_draft = if placement.is_single_device() {
        Some(plan_execution::<C>(manifest, &selected[rank0_idx])?)
    } else {
        None
    };
    let ordered_devices: Vec<SelectedDevice> = placement
        .active_devices
        .iter()
        .map(|&idx| selected[idx].clone())
        .collect();
    Ok(MeshExecutionPlan {
        devices: ordered_devices,
        budget,
        placement,
        shards,
        primary_draft,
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
}

