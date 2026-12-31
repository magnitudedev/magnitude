//! Metadata-only model assessment from a package path.
//!
//! Opens only the GGUF headers of the target, its optional projector and
//! drafter. Independent header checks (weight encodings, the family's
//! interpretation, the tokenizer and the chat templates) each run and their
//! refusals are reported together. An admitted target is planned through
//! [`crate::planning::plan_resident`] (the production planning inputs)
//! with its drafter, each way of holding its experts outlined once at its
//! floor (`ExecutionPlanDraft::floor_forms`), and the target's plan alone
//! is charged beside it from its headers; every served tier's fit, bank and
//! verdict is arithmetic over those outlines. A drafter that does not
//! bind or plan is `Rejected` without affecting the target, which is then
//! planned alone. A projector the family cannot bind is `Rejected`
//! the same way: the target is interpreted and planned without it, taking
//! text input only. The selected plan is assessed against stable memory
//! capacity and, once the measurement job has stored them, the selected
//! executor's measured costs. No device is opened, no weight payload is
//! read, nothing is decoded and nothing is measured.

use crate::error::{
    classify_catalog, classify_graph, classify_plan, classify_plan_on, PlanOutcome, UnsupportedModel,
    UnsupportedReason, WeightTypeCount,
};
use crate::fingerprint::ModelFingerprint;
use crate::host::{bind_draft, interpret_target, vocabulary_mismatch, InterpretedTarget};
use crate::options::{ExecutionManifest, ModelMethod, ModelPolicy, ResolvedMethod};
use crate::planning::{plan_backend, plan_resident, ExecutionPlanningError};
use magnitude_artifacts::{
    gguf::{Directory, FileHeaders, HeaderSource, TensorDescriptor},
    ArtifactIdentity, PackageHeaders, PackageIdentity, PackageManifest, TemplatePayload,
    TokenizerPayload,
};
use magnitude_chat::{
    artifacts::{gguf_templates, gguf_tokenizer_vocabulary},
    TemplateBundle, TemplateInspection, TokenizerError,
};
use magnitude_executor::{
    assessment::{
        assess_execution_fit_with_priced_bank, estimate_execution_with_lookup, lookahead, performance_depths,
        pool, streamed_layers, stage_timer, AssessmentError, PricedBankContext,
        SizingScope, StructuralCharge, AssessmentRequest,
        ExecutionAssessment, ExecutionFit, ExecutionShortfall,
        ExecutorCosts, ExpertShares, PerformanceEstimate, PreparedDemands, PreparedExecutionAssessment,
        PointRequests, Priced, StoredCosts, StreamedFigures,
    },
    platform::{self, DeviceRequest, GraphPricing, ReleaseRate, PlatformError, SelectedDevice},
    held_storage, resident_layout, scaled_source_element, stored_weights,
    ExpertBankPlan, ExecutionPath, ExecutionPlanDraft, FloorForms, HeldForm, KernelCache, UndraftedBounds,
};
use magnitude_family_contracts::{
    DraftVariant, ModelDefinition, ModelFamily, Operator, ScaledActivations,
};
use magnitude_scheduler::ServiceLimits;
use seismic::{DType, DeviceTopology, Devices, Layout, Status};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The package components to assess and the generation method the bundle
/// declares (`Auto` for a standalone package). Only their headers are read.
/// `target_shards` holds the target GGUF file(s) in shard order: one file for
/// an unsplit GGUF or the first shard of a standard-named split GGUF, or every
/// shard explicitly when shards have non-standard names or live across
/// directories; `draft` is a separate drafter (DFlash, DSpark, DFlash2,
/// LiLiCorr, a Gemma assistant or a prediction head). A drafter the method
/// cannot draft with is `Rejected` and the target is assessed without it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPackagePaths {
    pub target_shards: Vec<PathBuf>,
    pub projector: Option<PathBuf>,
    pub draft: Option<PathBuf>,
    pub method: ModelMethod,
}

impl ModelPackagePaths {
    pub fn single(
        target: PathBuf,
        projector: Option<PathBuf>,
        draft: Option<PathBuf>,
        method: ModelMethod,
    ) -> Self {
        Self {
            target_shards: vec![target],
            projector,
            draft,
            method,
        }
    }

    pub fn target(&self) -> &Path {
        self.target_shards
            .first()
            .map(PathBuf::as_path)
            .unwrap_or_else(|| Path::new(""))
    }
}

/// The structural part of the configuration every model is assessed on:
/// the device a native load selects, the topology, one status sample and
/// the serving policy. Discovery establishes it measuring nothing, so the
/// service has it at once; what of it the measurement job records (its
/// graphs' cost) is read again as the records land ([`Self::stored`]).
pub struct AssessmentStructure {
    pub topology: Arc<DeviceTopology>,
    pub status: Status,
    pub device: DeviceRequest,
    pub device_selection: crate::options::DeviceSelection,
    pub selected: SelectedDevice,
    /// All active devices in rank order (`[selected]` for single-device, all
    /// participating GPUs for multi-device assessment).
    pub devices: Vec<SelectedDevice>,
    pub release: ReleaseRate,
    pub policy: ModelPolicy,
    pub service: ServiceLimits,
    /// The one context every model is planned at, as a load serving it at
    /// that context holds it (`host::resolve_served_context`): when none,
    /// each is planned at its served tiers ([`served_contexts`]) from its
    /// declared limit down.
    pub served_context: Option<usize>,
}

impl AssessmentStructure {
    /// Select the device a native load would select, its graphs priced as
    /// a load prices them from the kernel cache at `kernels`
    /// (`platform::select_recorded`), and take one status sample. Opens no
    /// device and measures nothing.
    pub fn discover(
        catalog: &Devices,
        device: DeviceRequest,
        kernels: Option<&Path>,
        release: ReleaseRate,
        policy: ModelPolicy,
        service: ServiceLimits,
    ) -> Result<Self, ModelAssessmentError> {
        Self::discover_selection(
            catalog,
            crate::options::DeviceSelection::Single(device),
            kernels,
            release,
            policy,
            service,
        )
    }

    /// Discover an assessment structure for a single- or multi-device [`crate::options::DeviceSelection`].
    pub fn discover_selection(
        catalog: &Devices,
        device_selection: crate::options::DeviceSelection,
        kernels: Option<&Path>,
        release: ReleaseRate,
        policy: ModelPolicy,
        service: ServiceLimits,
    ) -> Result<Self, ModelAssessmentError> {
        let fallback_request = match &device_selection {
            crate::options::DeviceSelection::Single(req) => *req,
            _ => DeviceRequest::Automatic,
        };
        let devices = crate::planning::select_mesh_devices_for(
            catalog,
            ExecutionPath::Native,
            &device_selection,
            fallback_request,
            &release,
            kernels,
        )
        .map_err(ModelAssessmentError::Platform)?;
        let selected = devices[0].clone();
        let device = DeviceRequest::Selector(selected.info.selector());
        let topology = catalog.topology();
        Ok(Self {
            status: catalog.status(&topology, selected.info.id()),
            topology,
            device,
            device_selection,
            selected,
            devices,
            release,
            policy,
            service,
            served_context: None,
        })
    }

    /// What this machine's stored records give assessment now: this
    /// structure with what it reads of the records priced from them as they
    /// stand (its graphs, [`platform::graph_pricing`]; itself while they
    /// price them as it does), under its measurements
    /// ([`Self::stored_measurements`]). A record the job stores after
    /// discovery so revises every input of assessment it enters.
    pub fn stored(self: &Arc<Self>, kernels: &Path, storage: &Path) -> AssessmentSetup {
        let mut updated_devices = self.devices.clone();
        let mut changed = false;
        for dev in &mut updated_devices {
            match platform::graph_pricing(&self.topology, &dev.info, Some(kernels)) {
                Ok(pricing) => {
                    if pricing != dev.graph_cost {
                        dev.graph_cost = pricing;
                        changed = true;
                    }
                }
                Err(error) => {
                    return AssessmentSetup {
                        structure: Arc::clone(self),
                        measurements: Measurements::Unavailable {
                            reason: format!("the graph memory records: {error}"),
                        },
                    };
                }
            }
        }
        let mut updated_selected = self.selected.clone();
        if let Some(first) = updated_devices.first() {
            if first.graph_cost != updated_selected.graph_cost {
                updated_selected.graph_cost = first.graph_cost;
                changed = true;
            }
        } else {
            match platform::graph_pricing(&self.topology, &updated_selected.info, Some(kernels)) {
                Ok(pricing) => {
                    if pricing != updated_selected.graph_cost {
                        updated_selected.graph_cost = pricing;
                        changed = true;
                    }
                }
                Err(error) => {
                    return AssessmentSetup {
                        structure: Arc::clone(self),
                        measurements: Measurements::Unavailable {
                            reason: format!("the graph memory records: {error}"),
                        },
                    };
                }
            }
        }
        let structure = if changed {
            Arc::new(Self {
                topology: Arc::clone(&self.topology),
                status: self.status.clone(),
                device: self.device,
                device_selection: self.device_selection.clone(),
                selected: updated_selected,
                devices: updated_devices,
                release: self.release,
                policy: self.policy.clone(),
                service: self.service.clone(),
                served_context: self.served_context,
            })
        } else {
            Arc::clone(self)
        };
        let mut measurements = structure.stored_measurements(kernels, storage);
        if let Measurements::Measured {
            ref mut pending,
            ref mut records,
            ..
        } = measurements
        {
            let mut extra_records = Vec::new();
            for dev in structure.devices.iter().skip(1) {
                match stored_measurements(&structure.topology, &dev.info, kernels, storage) {
                    Measurements::Measured {
                        records: dev_records,
                        pending: dev_pending,
                        ..
                    } => {
                        if dev_pending {
                            *pending = true;
                        }
                        for entry in dev_records.iter() {
                            if !records.iter().any(|(k, _)| k == &entry.0)
                                && !extra_records.iter().any(|(k, _)| k == &entry.0)
                            {
                                extra_records.push(entry.clone());
                            }
                        }
                    }
                    Measurements::Pending(_) => {
                        *pending = true;
                    }
                    Measurements::Unavailable { .. } => {}
                }
            }
            if !extra_records.is_empty() {
                let mut combined = (**records).clone();
                combined.extend(extra_records);
                *records = Arc::new(combined);
            }
        }
        AssessmentSetup {
            structure,
            measurements,
        }
    }

    /// The next active serving device that needs a measurement job:
    /// 1. The first device in `self.devices` still `Pending` (missing required
    ///    baseline measurements, measuring primary rank 0 first and unmeasured
    ///    distinct-model secondary GPUs ahead of optional refinement).
    /// 2. Otherwise, the first device in `self.devices` still refining
    ///    (`Measured { pending: true }`).
    /// 3. Otherwise, `self.selected` (rank 0).
    pub fn next_measurement_device(&self, kernels: &Path, storage: &Path) -> &SelectedDevice {
        if self.devices.len() <= 1 {
            return &self.selected;
        }
        let mut refining = None;
        for dev in &self.devices {
            match stored_measurements(&self.topology, &dev.info, kernels, storage) {
                Measurements::Pending(_) => return dev,
                Measurements::Measured { pending: true, .. } if refining.is_none() => {
                    refining = Some(dev);
                }
                _ => {}
            }
        }
        refining.unwrap_or(&self.selected)
    }

    /// What this machine's stored records give assessment now: the selected
    /// executor's costs, derived from the records of its cost points in the
    /// kernel cache at `kernels`, and the streamed figures of the model store
    /// at `storage` ([`StreamedFigures`]), opening no device and measuring
    /// nothing.
    /// The costs are `Measured` once the probe and the figures no other
    /// prices are stored (`Required`), pending while a
    /// point request is outstanding (`PointRequests`: a load's, or a later
    /// point of the costs with no record yet, whose figure is priced from
    /// those read until the job takes it); before then they are `Pending`. Costs that
    /// cannot be derived from what is stored (a record store that cannot be
    /// read, or a required figure recorded unobtainable) are `Unavailable`.
    pub fn stored_measurements(&self, kernels: &Path, storage: &Path) -> Measurements {
        stored_measurements(&self.topology, &self.selected.info, kernels, storage)
    }

    /// The room a measurement job on the selected executor takes of its
    /// device's storage at most, its worker's own bytes among it
    /// (`ExecutorCosts::room`): what a job beside a resident model claims of
    /// it first.
    pub fn measurement_room(&self) -> Result<u64, String> {
        self.measurement_room_for(&self.selected)
    }

    /// The room a measurement job on `device` takes of its device's storage at
    /// most (`ExecutorCosts::room`).
    pub fn measurement_room_for(&self, device: &SelectedDevice) -> Result<u64, String> {
        ExecutorCosts::room(&self.topology, &device.info).map_err(|error| error.to_string())
    }
}

/// Walk `info`'s stored [`ExecutorCosts`] in `records`, falling back on
/// homogeneous multi-GPU hosts to an identical peer executor (`same_device_model`
/// and matching unified/discrete memory tier) that already has
/// `StoredCosts::Complete`.
///
/// Single owner of peer-shared executor-cost lookup across assessment,
/// planning, preview, and runtime load pricing (`execution::load_measures`).
pub(crate) fn stored_executor_costs_or_peer<'a>(
    topology: &'a DeviceTopology,
    info: &'a seismic::Executor,
    records: &dyn seismic::measure::RecordStore<seismic::PointKey>,
) -> (
    &'a seismic::Executor,
    Result<StoredCosts, magnitude_executor::assessment::ExecutorCostsError>,
) {
    let walked = ExecutorCosts::stored(topology, info, records);
    match walked {
        Ok(StoredCosts::Missing(_)) => {
            let unified = topology.shared_ranges_lie_in_device_memory(info);
            let peer_match = topology.executors().iter().find_map(|peer| {
                if peer.id() == info.id()
                    || !crate::planning::same_device_model(info, peer)
                    || topology.shared_ranges_lie_in_device_memory(peer) != unified
                {
                    return None;
                }
                match ExecutorCosts::stored(topology, peer, records) {
                    Ok(complete @ StoredCosts::Complete { .. }) => Some((peer, Ok(complete))),
                    _ => None,
                }
            });
            match peer_match {
                Some(matched) => matched,
                None => (info, walked),
            }
        }
        other => (info, other),
    }
}

/// What the stored records give `info` of `topology` now
/// ([`AssessmentStructure::stored_measurements`]): its costs from the
/// kernel cache at `kernels`, the streamed figures of the model store at
/// `storage`, and whether any backend device-property probes remain unrun in
/// the user's program store, opening no device and measuring nothing.
pub fn stored_measurements(topology: &DeviceTopology, info: &seismic::Executor, kernels: &Path, storage: &Path) -> Measurements {
    stored_measurements_in(topology, info, kernels, storage, &*seismic::ProgramStore::user())
}

/// [`stored_measurements`] reading stored probe results from `probes`.
pub fn stored_measurements_in(
    topology: &DeviceTopology,
    info: &seismic::Executor,
    kernels: &Path,
    storage: &Path,
    probes: &dyn seismic::ArtifactStore,
) -> Measurements {
    if let Some(reason) = seismic::probe_floor_failure(topology, info, probes) {
        return Measurements::Unavailable { reason };
    }
    let records = KernelCache::measurement_records(kernels);
    let (source_info, walked) = stored_executor_costs_or_peer(topology, info, &records);
    let costs_outstanding = StoredCosts::outstanding_of(&walked);
    let outstanding = match PointRequests::new(kernels).outstanding(topology, source_info, storage, &records, costs_outstanding) {
        Ok(outstanding) => outstanding,
        Err(error) => {
            return Measurements::Unavailable {
                reason: format!("the point requests: {error}"),
            };
        }
    };
    let probes_pending = seismic::has_unrun_probes(topology, info, probes);
    match walked {
        Ok(StoredCosts::Complete {
            costs,
            records: mut cost_records,
            pending,
        }) => {
            let (mut streamed, mut streamed_records) =
                StreamedFigures::stored(topology, info, storage, &records);
            if source_info.id() != info.id() && matches!(streamed, Priced::Pending(_)) {
                (streamed, streamed_records) =
                    StreamedFigures::stored(topology, source_info, storage, &records);
            }
            cost_records.extend(streamed_records);
            // The job has work left: a later point of the standing requests,
            // a load's runtime request, or an unrun device-property probe
            // (e.g. after a probe-revision upgrade on an already-measured host).
            let pending = pending || !outstanding.is_empty() || probes_pending;
            Measurements::Measured {
                costs: Arc::new(costs),
                records: Arc::new(cost_records),
                pending,
                streamed,
            }
        }
        Ok(StoredCosts::Missing(_)) => Measurements::Pending(
            magnitude_executor::assessment::PendingPrices::new(outstanding)
                .expect("missing executor costs must have outstanding requests"),
        ),
        Err(error) => Measurements::Unavailable {
            reason: error.to_string(),
        },
    }
}

/// What this machine's measurements give assessment. Only the measurement
/// job takes them (device topology spec §2.15); assessment reads what it
/// stored.
#[derive(Clone)]
pub enum Measurements {
    /// The job has not stored the probe or a figure no other prices yet:
    /// fit is assessed and speed is pending, carrying the non-empty
    /// outstanding requests.
    Pending(magnitude_executor::assessment::PendingPrices),
    /// The stored records give no costs, and why: the probe is recorded
    /// unobtainable (the executor cannot stream its own weights), the
    /// records cannot be read, or the measurement job could not open the
    /// device in two jobs in a row this service's run (it keeps retrying),
    /// and every fitting model's speed is unavailable.
    Unavailable { reason: String },
    /// The selected executor's costs and the streamed figures, and the
    /// stored records they were derived from, which identify them. Every
    /// model's speed is estimated from them; while `pending`, the job has a
    /// later point to measure, whose figure is priced until it is.
    Measured {
        costs: Arc<ExecutorCosts>,
        records: Arc<Vec<(seismic::PointKey, seismic::measure::Record)>>,
        pending: bool,
        streamed: Priced<StreamedFigures>,
    },
}

/// The configuration every model is assessed on: its structure, and what
/// is measured of this machine.
#[derive(Clone)]
pub struct AssessmentSetup {
    pub structure: Arc<AssessmentStructure>,
    pub measurements: Measurements,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReasoningCapabilities {
    /// Normalized reasoning efforts the template distinguishes, `none`
    /// included when reasoning can be disabled.
    pub efforts: Vec<String>,
    /// The effort an omitted control renders as, when it is unambiguous.
    pub default_effort: Option<String>,
}

impl ReasoningCapabilities {
    /// Reasoning is controllable when some effort other than `none` exists.
    pub fn supported(&self) -> bool {
        self.efforts.iter().any(|effort| effort != "none")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub vision: bool,
    pub tools: bool,
    pub structured_output: bool,
    pub reasoning: ReasoningCapabilities,
}

/// The speculative method a bound drafter runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeMethod {
    Mtp,
    DFlash,
    DSpark,
    DFlash2,
    LiLiCorr,
}

/// Whether the engine binds the package's drafter: none was declared or
/// present (`None`), it binds and plans with the target (`Bound`, with the
/// device memory it adds to the target served alone), or it does not
/// (`Rejected`, with every reason; the target is assessed and loads without
/// it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrafterVerdict {
    None,
    Bound {
        method: SpeculativeMethod,
        memory_bytes: u64,
    },
    Rejected(UnsupportedModel),
}

/// Whether the engine binds the package's projector: none was present
/// (`None`), it binds and the model takes image input (`Bound`), or it does
/// not (`Rejected`, with every reason; the target is assessed and loads
/// without it, taking text input only).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectorVerdict {
    None,
    Bound,
    Rejected(UnsupportedModel),
}

/// Multi-GPU placement summary derived by the placement solver when the
/// assessment environment offers `P >= 2` active GPUs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshAssessmentSummary {
    /// Active GPU count chosen by the placement solver (`1` when single-GPU wins).
    pub gpu_count: usize,
    /// Ordered selectors of the active GPUs chosen by the solver.
    pub devices: Vec<seismic::ExecutorSelector>,
    /// Per-GPU weight share percentages summing to 100 when `gpu_count > 1`; empty when `gpu_count <= 1`.
    pub split_percents: Vec<u8>,
    /// Per-GPU resident weight bytes when `gpu_count > 1`; empty when `gpu_count <= 1`.
    pub gpu_split_bytes: Vec<u64>,
    /// Physical interconnect across the candidate GPUs.
    pub interconnect: Option<seismic::InterconnectKind>,
    /// Short explanation when multiple GPUs were available yet single-GPU won.
    pub single_gpu_reason: Option<String>,
}

/// Host-side model facts established from headers, with the drafter's
/// verdict as `D`: a prepared model's drafter ([`PreparedDrafter`]) until
/// its assessment is finished.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFacts<D = DrafterVerdict> {
    pub capabilities: ModelCapabilities,
    /// [`magnitude_chat::TemplateInspection::fingerprint`] of the package's
    /// chat templates and reasoning profile.
    pub template_fingerprint: String,
    /// The model's supported context, or the one the structure fixes
    /// ([`AssessmentStructure::served_context`]): the largest it is served
    /// at ([`served_contexts`]).
    pub context_limit: u32,
    pub fingerprint: Option<ModelFingerprint>,
    pub projector: ProjectorVerdict,
    pub drafter: D,
    /// Present when assessed on a multi-GPU environment (`structure.devices.len() >= 2`).
    pub mesh: Option<MeshAssessmentSummary>,
}

impl<D> ModelFacts<D> {
    /// These facts with `drafter`'s verdict.
    fn with_drafter<E>(&self, drafter: E) -> ModelFacts<E> {
        ModelFacts {
            capabilities: self.capabilities.clone(),
            template_fingerprint: self.template_fingerprint.clone(),
            context_limit: self.context_limit,
            fingerprint: self.fingerprint.clone(),
            projector: self.projector.clone(),
            drafter,
            mesh: self.mesh.clone(),
        }
    }

    /// These facts with a multi-GPU [`MeshAssessmentSummary`].
    fn with_mesh(mut self, mesh: Option<MeshAssessmentSummary>) -> Self {
        self.mesh = mesh;
        self
    }
}

/// A prepared model's drafter: what [`DrafterVerdict`] its finished
/// assessment reports, a bound drafter's memory charged at the served tier
/// on the machine's graph pricing ([`finish_model_assessment`]).
pub enum PreparedDrafter {
    None,
    /// It binds and plans with the target: the target's plan alone at the
    /// drafted plan's holding of experts, which its memory is the drafted
    /// plan's charge less of.
    Bound {
        method: SpeculativeMethod,
        alone: Box<TargetAlone>,
    },
    Rejected(UnsupportedModel),
}

/// The target's plan alone at a drafted plan's holding of experts
/// (`ExecutionPlanDraft::holding_as`) and its charge's structure, whose
/// target and vision families are the drafted plan's without its drafter's
/// writes (`StructuralCharge::undrafted`). Boxed where it is made
/// ([`target_alone`]): it carries a whole definition, plan draft and charge
/// structure, and a preparation is moved by value through deep frames.
pub struct TargetAlone {
    draft: ExecutionPlanDraft,
    structure: StructuralCharge,
}

impl PreparedDrafter {
    /// The drafter's verdict at `context` tokens of the served context, its
    /// graphs priced at `pricing`: a bound drafter's memory is the drafted
    /// plan's serving and host charge (`execution`'s primary form of its
    /// definition) less the target's alone at the same holding of experts.
    fn verdict(
        &self,
        execution: &PreparedExecutionAssessment,
        context: u32,
        pricing: GraphPricing,
    ) -> Result<DrafterVerdict, ModelAssessmentError> {
        let (method, alone) = match self {
            Self::None => return Ok(DrafterVerdict::None),
            Self::Rejected(unsupported) => return Ok(DrafterVerdict::Rejected(unsupported.clone())),
            Self::Bound { method, alone } => (*method, alone),
        };
        let context = u64::from(context);
        let held = |draft: &ExecutionPlanDraft, structure: &StructuralCharge| {
            let charge = structure
                .charge_at_context_with_pricing(execution.definition(), context, draft, pricing)
                .map_err(ModelAssessmentError::Assessment)?;
            charge
                .host_bytes()
                .and_then(|host| charge.serving_bytes.checked_add(host).ok_or_else(|| "held charge overflows".to_owned()))
                .map_err(ModelAssessmentError::Planning)
        };
        let primary = execution.primary();
        let with = held(&primary.draft, &primary.structure)?;
        let without = held(&alone.draft, &alone.structure)?;
        assert!(
            with >= without,
            "a drafted plan holds {with} bytes, less than its target's plan alone ({without}) at the same holding of experts"
        );
        Ok(DrafterVerdict::Bound { method, memory_bytes: with - without })
    }
}

/// A complete assessment of one package on one execution environment.
/// `Assessed` assesses the drafted plan when the drafter is `Bound`, the
/// plain one otherwise. `Unsupported` is a target the engine cannot execute,
/// with every reason its header checks found, or the planner's or a kernel
/// domain's first refusal of an admitted definition, and the target's
/// fingerprint when its header has one.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelAssessment {
    Assessed {
        facts: ModelFacts,
        execution: ModelExecution,
    },
    Unsupported {
        unsupported: UnsupportedModel,
        fingerprint: Option<ModelFingerprint>,
    },
}

/// How a package executes on the setup's selected device: a fitting one
/// with how it holds its weights and its decode speed held so, its plan's
/// expert bank among them, or why it does not fit.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelExecution {
    /// It fits at the served context `fit.fit_context_tokens`, the largest
    /// of its served tiers ([`served_contexts`]) that fits, with what it
    /// requires there and its plan's expert bank, whole or streamed.
    Fits {
        fit: ExecutionFit,
        residency: ModelResidency,
    },
    /// It fits at none of its served tiers: the shortfall at the smallest.
    DoesNotFit(ExecutionShortfall),
}

/// How a fitting package holds its weights, and its decode speed held so.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelResidency {
    /// Every weight in memory.
    Resident { performance: Performance },
    /// The routed experts streamed through an expert bank of `shares`:
    /// `performance` at its share, `floor_performance` at its floor.
    Streamed {
        shares: ExpertShares,
        performance: Performance,
        floor_performance: Performance,
    },
}

/// A fitting model's decode speed, resident or streamed, as this machine's
/// measurements give it.
#[derive(Clone, Debug, PartialEq)]
pub enum Performance {
    /// The measurements it is estimated from are not stored yet.
    Pending,
    /// A measurement it is estimated from cannot be taken on this machine.
    Unavailable { reason: String },
    /// One estimate per requested depth, ascending.
    Estimated(Vec<PerformanceEstimate>),
}

/// An operational failure: no result is produced for the package. A
/// truncated or invalid GGUF is not one (it is `Unsupported` with
/// [`UnsupportedReason::Unreadable`]); a file that cannot be opened is.
#[derive(Debug)]
pub enum ModelAssessmentError {
    Artifact(magnitude_artifacts::Error),
    ContextLimit(u64),
    Configuration(String),
    /// The weight cap is below the load's least weights.
    WeightBound(crate::error::WeightBoundBelowWeights),
    Planning(String),
    Platform(PlatformError),
    Assessment(AssessmentError),
}

impl fmt::Display for ModelAssessmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Artifact(error) => write!(formatter, "artifact header: {error}"),
            Self::ContextLimit(limit) => {
                write!(
                    formatter,
                    "model context limit {limit} exceeds the assessment domain"
                )
            }
            Self::Configuration(error) => write!(formatter, "engine configuration: {error}"),
            Self::WeightBound(error) => error.fmt(formatter),
            Self::Planning(error) => write!(formatter, "execution planning: {error}"),
            Self::Platform(error) => write!(formatter, "platform: {error}"),
            Self::Assessment(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ModelAssessmentError {}

/// Evidence from the exact package and selected execution configuration.
pub enum PreparedModelAssessment {
    Unsupported {
        unsupported: UnsupportedModel,
        fingerprint: Option<ModelFingerprint>,
    },
    /// The package planned at its largest served tier, `facts.context_limit`
    /// (`execution` with the definition it plans, its drafter in `facts`):
    /// every served tier's fit and its drafter's memory are arithmetic over
    /// it ([`finish_model_assessment`]).
    ///
    /// Its facts and execution are boxed: each carries whole definitions and
    /// plan drafts, and a preparation is returned by value through deep
    /// frames, whose stacks hold every by-value copy
    /// (`seismic_threads::STACK_BYTES`).
    Planned {
        facts: Box<ModelFacts<PreparedDrafter>>,
        execution: Box<PreparedExecutionAssessment>,
        /// The package's served tiers, largest first: every one of
        /// [`served_contexts`], or the one
        /// [`AssessmentStructure::served_context`] fixes.
        tiers: Vec<u32>,
    },
}

/// The smallest context a model is served at automatically when its trained
/// limit allows more: a coding harness's prompt and tools alone fill much of 16K.
pub const SERVED_CONTEXT_FLOOR: u32 = 32_768;

/// The smallest context `Auto` will shrink down to in order to keep a model
/// fully resident rather than choosing a larger streamed context rung.
pub const RESIDENT_AUTO_CONTEXT_FLOOR: u32 = 65_536;

/// The smallest user-selectable context rung when a model's trained limit allows
/// more: matches the service's minimum external serving context.
pub const MINIMUM_CONTEXT_TOKENS: u32 = 4_096;

/// All selectable context rungs for a model trained for `context_limit` tokens,
/// largest first: `context_limit`, then every power of two (`2^k`) and half-step
/// (`3 * 2^(k-1)`, from `12K` upward) strictly below it down to
/// [`MINIMUM_CONTEXT_TOKENS`]. A model trained for at most
/// [`MINIMUM_CONTEXT_TOKENS`] has only its limit.
pub fn context_rungs(context_limit: u32) -> Vec<u32> {
    let mut contexts = vec![context_limit];
    let mut tier = MINIMUM_CONTEXT_TOKENS;
    let mut below = Vec::new();
    while tier < context_limit {
        below.push(tier);
        if tier >= 8_192 {
            if let Some(half) = tier.checked_add(tier / 2) {
                if half < context_limit {
                    below.push(half);
                }
            }
        }
        match tier.checked_mul(2) {
            Some(next) => tier = next,
            None => break,
        }
    }
    contexts.extend(below.into_iter().rev());
    contexts
}

/// The contexts a model trained for `context_limit` tokens may be served at
/// automatically, largest first: every rung of [`context_rungs`] at or above
/// [`SERVED_CONTEXT_FLOOR`]. A model trained for less than the floor is served
/// only at its limit.
pub fn served_contexts(context_limit: u32) -> Vec<u32> {
    let mut contexts: Vec<u32> = context_rungs(context_limit)
        .into_iter()
        .filter(|&tier| tier >= SERVED_CONTEXT_FLOOR)
        .collect();
    if contexts.is_empty() {
        contexts.push(context_limit);
    }
    contexts
}

/// Assessment outcome for one candidate context rung on a prepared package.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextRungAssessment {
    pub tokens: u32,
    pub execution: ModelExecution,
    pub drafter: DrafterVerdict,
    pub mesh: Option<MeshAssessmentSummary>,
}

/// Select the `Auto` context rung from an ordered (largest-first) slice of
/// [`ContextRungAssessment`]s:
/// 1. Prefer the largest wholly `Resident` rung at or above
///    [`RESIDENT_AUTO_CONTEXT_FLOOR`] (avoids elastic-bank overhead, oversized
///    streamed prefill arenas, and inflated `workload_state_bytes` when a high
///    context rung >= 64K already fits wholly resident);
/// 2. Otherwise prefer the largest elastic `Streamed` bank rung at or above
///    [`RESIDENT_AUTO_CONTEXT_FLOOR`] that runs at full `RunStage::Resident`
///    speed at short contexts (`fit.runs_resident_at_short_context()`);
/// 3. Otherwise prefer the largest partial-offload `Streamed` rung at or above
///    [`RESIDENT_AUTO_CONTEXT_FLOOR`] whose context state leaves >= 80% of
///    device capacity for weights and expert-bank residency
///    (`fit.preserves_streamed_bank_residency()`);
/// 4. Otherwise fall back to the largest fitting rung at or above
///    `native_limit.min(SERVED_CONTEXT_FLOOR)`.
pub fn select_auto_context_rung(
    native_limit: u32,
    rungs: &[ContextRungAssessment],
) -> Option<&ContextRungAssessment> {
    let floor = native_limit.min(SERVED_CONTEXT_FLOOR);
    rungs
        .iter()
        .find(|r| {
            r.tokens >= RESIDENT_AUTO_CONTEXT_FLOOR
                && matches!(
                    &r.execution,
                    ModelExecution::Fits {
                        residency: ModelResidency::Resident { .. },
                        ..
                    }
                )
        })
        .or_else(|| {
            rungs.iter().find(|r| {
                r.tokens >= RESIDENT_AUTO_CONTEXT_FLOOR
                    && matches!(
                        &r.execution,
                        ModelExecution::Fits { fit, .. } if fit.runs_resident_at_short_context()
                    )
            })
        })
        .or_else(|| {
            rungs.iter().find(|r| {
                r.tokens >= RESIDENT_AUTO_CONTEXT_FLOOR
                    && matches!(
                        &r.execution,
                        ModelExecution::Fits { fit, .. } if fit.preserves_streamed_bank_residency()
                    )
            })
        })
        .or_else(|| {
            rungs
                .iter()
                .find(|r| r.tokens >= floor && matches!(r.execution, ModelExecution::Fits { .. }))
        })
}

/// Complete a prepared model against stable capacity at the largest of its
/// served tiers it fits ([`served_contexts`], [`served_tier`]), and, when it
/// fits, estimate its decode speed at the requested depths within that
/// context with `sequences` conversations decoding at once from the setup's
/// measurements: arithmetic over the prepared structure and demand. A
/// smaller tier's charge is the prepared structure with its state planned
/// at that context; the graphs outlined at the largest tier bound every
/// smaller one's. A streamed model's tier does not trade its bank for
/// context: the bank is sized against the room the tier's state leaves.
pub fn finish_model_assessment(
    prepared: &PreparedModelAssessment,
    setup: &AssessmentSetup,
    performance_depths: &[u32],
    sequences: u32,
) -> Result<ModelAssessment, ModelAssessmentError> {
    finish_model_assessment_at_tiers(prepared, setup, None, performance_depths, sequences)
}

/// Complete a prepared model against stable capacity over an explicit tier list
/// (`tiers_override`, largest first) without invalidating or re-preparing the
/// cached [`PreparedModelAssessment`]. When `tiers_override` is `None`, uses
/// the preparation's default automatic tiers.
pub fn finish_model_assessment_at_tiers(
    prepared: &PreparedModelAssessment,
    setup: &AssessmentSetup,
    tiers_override: Option<&[u32]>,
    performance_depths: &[u32],
    sequences: u32,
) -> Result<ModelAssessment, ModelAssessmentError> {
    let (facts, execution, prepared_tiers) = match prepared {
        PreparedModelAssessment::Unsupported {
            unsupported,
            fingerprint,
        } => {
            return Ok(ModelAssessment::Unsupported {
                unsupported: unsupported.clone(),
                fingerprint: fingerprint.clone(),
            });
        }
        PreparedModelAssessment::Planned {
            facts,
            execution,
            tiers,
        } => (&**facts, &**execution, tiers),
    };
    let tiers = tiers_override.unwrap_or(prepared_tiers.as_slice());
    let _planning = seismic::PlanningSession::begin();
    let _context_cache = magnitude_executor::assessment::ContextBoundsCacheScope::enter();
    let _scope = SizingScope::enter();
    let structure = &setup.structure;
    let pricing = structure.selected.graph_cost;
    let priced_bank = match &setup.measurements {
        Measurements::Measured {
            costs,
            streamed: Priced::Measured(figures),
            ..
        } => PricedBankContext::new(execution, costs, figures)
            .map_err(ModelAssessmentError::Assessment)?,
        _ => None,
    };
    let (drafter, mesh, model_execution) = finish_tiers(
        facts,
        execution,
        setup,
        tiers,
        performance_depths,
        sequences,
        pricing,
        priced_bank.as_ref(),
    )?;
    Ok(ModelAssessment::Assessed {
        facts: facts.with_drafter(drafter).with_mesh(mesh),
        execution: model_execution,
    })
}

/// Evaluate every selectable context rung in [`context_rungs`] for a prepared
/// model in one pass, reusing the prepared outlines and [`PricedBankContext`].
/// Returns `None` if the prepared package is `Unsupported`.
pub fn assess_context_rungs(
    prepared: &PreparedModelAssessment,
    setup: &AssessmentSetup,
    performance_depths: &[u32],
    sequences: u32,
) -> Result<Option<Vec<ContextRungAssessment>>, ModelAssessmentError> {
    let (facts, execution) = match prepared {
        PreparedModelAssessment::Unsupported { .. } => return Ok(None),
        PreparedModelAssessment::Planned {
            facts, execution, ..
        } => (&**facts, &**execution),
    };
    let _planning = seismic::PlanningSession::begin();
    let _context_cache = magnitude_executor::assessment::ContextBoundsCacheScope::enter();
    let _scope = SizingScope::enter();
    let structure = &setup.structure;
    let pricing = structure.selected.graph_cost;
    let priced_bank = match &setup.measurements {
        Measurements::Measured {
            costs,
            streamed: Priced::Measured(figures),
            ..
        } => PricedBankContext::new(execution, costs, figures)
            .map_err(ModelAssessmentError::Assessment)?,
        _ => None,
    };
    let rungs = context_rungs(facts.context_limit);
    let mut results = Vec::with_capacity(rungs.len());
    for tokens in rungs {
        let single = [tokens];
        let (drafter, mesh, model_execution) = finish_tiers(
            facts,
            execution,
            setup,
            &single,
            performance_depths,
            sequences,
            pricing,
            priced_bank.as_ref(),
        )?;
        results.push(ContextRungAssessment {
            tokens,
            execution: model_execution,
            drafter,
            mesh,
        });
    }
    Ok(Some(results))
}

/// Find the largest context rung strictly below [`SERVED_CONTEXT_FLOOR`] that
/// fits on `setup`, for hinting rescue options when automatic assessment
/// returns `DoesNotFit`. Returns `None` if the model is unsupported, has no
/// rungs below the floor, or does not fit even at the smallest rung.
pub fn assess_tight_fit_context(
    prepared: &PreparedModelAssessment,
    setup: &AssessmentSetup,
    performance_depths: &[u32],
    sequences: u32,
) -> Result<Option<ModelExecution>, ModelAssessmentError> {
    let (facts, execution) = match prepared {
        PreparedModelAssessment::Unsupported { .. } => return Ok(None),
        PreparedModelAssessment::Planned {
            facts, execution, ..
        } => (&**facts, &**execution),
    };
    let below_floor: Vec<u32> = context_rungs(facts.context_limit)
        .into_iter()
        .filter(|&tier| tier < SERVED_CONTEXT_FLOOR)
        .collect();
    if below_floor.is_empty() {
        return Ok(None);
    }
    let _planning = seismic::PlanningSession::begin();
    let _context_cache = magnitude_executor::assessment::ContextBoundsCacheScope::enter();
    let _scope = SizingScope::enter();
    let structure = &setup.structure;
    let pricing = structure.selected.graph_cost;
    let priced_bank = match &setup.measurements {
        Measurements::Measured {
            costs,
            streamed: Priced::Measured(figures),
            ..
        } => PricedBankContext::new(execution, costs, figures)
            .map_err(ModelAssessmentError::Assessment)?,
        _ => None,
    };
    let (_, _, model_execution) = finish_tiers(
        facts,
        execution,
        setup,
        &below_floor,
        performance_depths,
        sequences,
        pricing,
        priced_bank.as_ref(),
    )?;
    match model_execution {
        fits @ ModelExecution::Fits { .. } => Ok(Some(fits)),
        ModelExecution::DoesNotFit(_) => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_tiers(
    facts: &ModelFacts<PreparedDrafter>,
    execution: &PreparedExecutionAssessment,
    setup: &AssessmentSetup,
    tiers: &[u32],
    performance_depths: &[u32],
    sequences: u32,
    pricing: GraphPricing,
    priced_bank: Option<&PricedBankContext>,
) -> Result<(DrafterVerdict, Option<MeshAssessmentSummary>, ModelExecution), ModelAssessmentError> {
    let definition = execution.definition();
    let structure = &setup.structure;
    let resident_cutoff = tiers
        .iter()
        .take_while(|&&t| t >= RESIDENT_AUTO_CONTEXT_FLOOR)
        .count();
    let served = select_served_tier_ranked(
        tiers,
        |fit: &ExecutionFit| fit.streamed_bank().is_none(),
        |fit: &ExecutionFit| fit.runs_resident_at_short_context(),
        |fit: &ExecutionFit| fit.preserves_streamed_bank_residency(),
        |index| {
            let tier = tiers[index];
            let fit = assess_execution_fit_with_priced_bank(
                u64::from(tier),
                execution,
                pricing,
                &structure.topology,
                &structure.status,
                priced_bank,
            )
            .map_err(ModelAssessmentError::Assessment)?;
            Ok::<_, ModelAssessmentError>(match fit {
                ExecutionAssessment::Fits(fit) => Ok(fit),
                ExecutionAssessment::DoesNotFit(shortfall) => Err(shortfall),
            })
        },
    )?;
    let (tier, mut fit) = match served {
        Ok((pos, fit)) => (tiers[pos], fit),
        Err((pos, shortfall)) => {
            let tier = tiers[pos];
            if structure.devices.len() >= 2 {
                if resident_cutoff > 0 {
                    if let Some((mesh_fit, mesh_residency, mesh_summary)) = assess_mesh_pooled_fit(
                        execution,
                        &tiers[..resident_cutoff],
                        structure,
                        &setup.measurements,
                        performance_depths,
                        sequences,
                        false,
                        priced_bank,
                    ) {
                        let drafter =
                            facts.drafter.verdict(execution, mesh_fit.fit_context_tokens, pricing)?;
                        return Ok((
                            drafter,
                            Some(mesh_summary),
                            ModelExecution::Fits {
                                fit: mesh_fit,
                                residency: mesh_residency,
                            },
                        ));
                    }
                }
                if let Some((mesh_fit, mesh_residency, mesh_summary)) = assess_mesh_pooled_fit(
                    execution,
                    tiers,
                    structure,
                    &setup.measurements,
                    performance_depths,
                    sequences,
                    true,
                    priced_bank,
                ) {
                    let drafter = facts.drafter.verdict(execution, mesh_fit.fit_context_tokens, pricing)?;
                    return Ok((
                        drafter,
                        Some(mesh_summary),
                        ModelExecution::Fits {
                            fit: mesh_fit,
                            residency: mesh_residency,
                        },
                    ));
                }
            }
            let drafter = facts.drafter.verdict(execution, tier, pricing)?;
            return Ok((drafter, None, ModelExecution::DoesNotFit(shortfall)));
        }
    };
    // When multiple GPUs are available, check if pooling VRAM upgrades either:
    // 1. A 1-GPU Streamed MoE fit into a pooled multi-GPU Resident fit at or
    //    above RESIDENT_AUTO_CONTEXT_FLOOR (or at `tier` if already smaller),
    // 2. A 1-GPU Resident fit that had to shrink below the largest context tier
    //    into a pooled multi-GPU Resident fit at a strictly larger context tier, or
    // 3. A 1-GPU Streamed MoE fit that had to shrink below the largest context
    //    tier into a pooled multi-GPU Streamed fit at a strictly larger context tier.
    if structure.devices.len() >= 2 {
        let pooled_tiers: &[u32] = if !fit.runs_resident_at_short_context() {
            let upgrade_cutoff = tiers
                .iter()
                .take_while(|&&t| t >= RESIDENT_AUTO_CONTEXT_FLOOR.min(tier))
                .count();
            &tiers[..upgrade_cutoff]
        } else if let Some(pos) = tiers.iter().position(|&t| t == tier) {
            &tiers[..pos]
        } else {
            &[]
        };
        if !pooled_tiers.is_empty() {
            if let Some((mesh_fit, mesh_residency, mesh_summary)) = assess_mesh_pooled_fit(
                execution,
                pooled_tiers,
                structure,
                &setup.measurements,
                performance_depths,
                sequences,
                false,
                priced_bank,
            ) {
                let drafter =
                    facts.drafter.verdict(execution, mesh_fit.fit_context_tokens, pricing)?;
                return Ok((
                    drafter,
                    Some(mesh_summary),
                    ModelExecution::Fits {
                        fit: mesh_fit,
                        residency: mesh_residency,
                    },
                ));
            }
        }
        if !fit.runs_resident_at_short_context() {
            if let Some(pos) = tiers.iter().position(|&t| t == tier) {
                let larger_tiers = &tiers[..pos];
                if !larger_tiers.is_empty() {
                    if let Some((mesh_fit, mesh_residency, mesh_summary)) = assess_mesh_pooled_fit(
                        execution,
                        larger_tiers,
                        structure,
                        &setup.measurements,
                        performance_depths,
                        sequences,
                        true,
                        priced_bank,
                    ) {
                        let drafter =
                            facts.drafter.verdict(execution, mesh_fit.fit_context_tokens, pricing)?;
                        return Ok((
                            drafter,
                            Some(mesh_summary),
                            ModelExecution::Fits {
                                fit: mesh_fit,
                                residency: mesh_residency,
                            },
                        ));
                    }
                }
            }
        }
    }
    let request = AssessmentRequest {
        context_limit: fit.fit_context_tokens,
        performance_depths: performance_depths.to_vec(),
        release: structure.release,
        sequences,
    };
    let compute_residency = || -> Result<ModelResidency, AssessmentError> {
        Ok(match fit.streamed_bank() {
            Some(bank) => {
                let shares = ExpertShares::of(bank);
                let floor_held = bank.held_slots_runtime(bank.floor(), bank.host_slots);
                let (performance, floor_performance) = streamed_performance_pair(
                    &setup.measurements,
                    execution,
                    bank,
                    &request,
                    fit.placement.lookup_disk_bytes,
                    |depth| {
                        let Some(held) = fit.performance_held_slots_at_depth(
                            execution,
                            u64::from(depth),
                            request.sequences,
                            pricing,
                            &structure.topology,
                            &structure.status,
                        )? else {
                            return Ok(None);
                        };
                        Ok(Some([held, floor_held.clone()]))
                    },
                    priced_bank,
                )?;
                ModelResidency::Streamed {
                    performance,
                    floor_performance,
                    shares,
                }
            }
            None => ModelResidency::Resident {
                performance: resident_performance(
                    &setup.measurements,
                    execution,
                    &request,
                    fit.placement.lookup_disk_bytes,
                )?,
            },
        })
    };
    let (drafter, mut residency) = if matches!(facts.drafter, PreparedDrafter::Bound { .. })
        && u64::from(tier) != definition.decoder.context_limit
    {
        let (residency, drafter) = pool::join(compute_residency, || {
            facts.drafter.verdict(execution, tier, pricing)
        });
        (drafter?, residency.map_err(ModelAssessmentError::Assessment)?)
    } else {
        let drafter = facts.drafter.verdict(execution, tier, pricing)?;
        let residency = compute_residency().map_err(ModelAssessmentError::Assessment)?;
        (drafter, residency)
    };
    let mesh = if structure.devices.len() >= 2 {
        if fit.streamed_bank().is_some()
            && crate::planning::sharded_mesh_unsupported_feature(execution.definition())
                .is_none()
        {
            upgrade_streamed_fit_to_mesh(
                execution,
                &mut fit,
                &mut residency,
                structure,
                &setup.measurements,
                &request,
                priced_bank,
            )
        } else {
            let (summary, speedup) =
                evaluate_mesh_summary_for_fit(execution, &fit, structure, &setup.measurements);
            if let Some(factor) = speedup {
                scale_residency_speed(&mut residency, factor);
            }
            summary
        }
    } else {
        None
    };
    Ok((drafter, mesh, ModelExecution::Fits { fit, residency }))
}

fn scale_performance_speed(perf: &mut Performance, factor: f64) {
    if !factor.is_finite() || factor <= 0.0 {
        return;
    }
    if let Performance::Estimated(samples) = perf {
        for sample in samples {
            sample.tokens_per_second *= factor;
        }
    }
}

fn scale_residency_speed(residency: &mut ModelResidency, factor: f64) {
    match residency {
        ModelResidency::Resident { performance } => scale_performance_speed(performance, factor),
        ModelResidency::Streamed { performance, .. } => {
            // Never scale `floor_performance` by a steady-state multi-GPU factor.
            scale_performance_speed(performance, factor);
        }
    }
}

/// Single-owner decode speed pricing for pooled multi-GPU streamed MoE fits
/// (shared by [`upgrade_streamed_fit_to_mesh`] and [`build_pooled_streamed_mesh_fit`]).
///
/// Prices `performance` directly from `pooled_bank` (`pooled_slots` across all
/// active GPUs + `host_slots`) and `floor_performance` at `floor` + `host_slots`
/// via [`streamed_performance_pair`], without multiplying again by
/// `break_even.single_gpu_decode_seconds / multi_gpu_decode_seconds` (which
/// already includes the pooled-VRAM hit-rate speedup and would double-count it
/// and corrupt `floor_performance`).
#[allow(clippy::too_many_arguments)]
fn price_pooled_streamed_mesh_performance(
    measurements: &Measurements,
    execution: &PreparedExecutionAssessment,
    pooled_bank: &ExpertBankPlan,
    request: &AssessmentRequest,
    lookup_disk_bytes: u64,
    pooled_slots: u64,
    floor: u64,
    host_slots: u64,
    priced_bank: Option<&PricedBankContext>,
) -> Result<(Performance, Performance), AssessmentError> {
    let held_steady = pooled_bank.held_slots_runtime(pooled_slots, host_slots);
    let held_floor = pooled_bank.held_slots_runtime(floor, host_slots);
    streamed_performance_pair(
        measurements,
        execution,
        pooled_bank,
        request,
        lookup_disk_bytes,
        |_depth| Ok(Some([held_steady.clone(), held_floor.clone()])),
        priced_bank,
    )
}

struct SliceRecords<'a>(&'a [(seismic::PointKey, seismic::measure::Record)]);

impl seismic::measure::RecordStore<seismic::PointKey> for SliceRecords<'_> {
    fn load(
        &self,
        key: &seismic::PointKey,
    ) -> Result<Option<seismic::measure::Record>, seismic::measure::StoreError> {
        Ok(self.0.iter().find(|(k, _)| k == key).map(|(_, r)| r.clone()))
    }

    fn store(
        &self,
        _key: &seismic::PointKey,
        _record: &seismic::measure::Record,
    ) -> Result<(), seismic::measure::StoreError> {
        unreachable!("SliceRecords is read-only")
    }
}

fn mesh_placement_context(
    structure: &AssessmentStructure,
    measurements: &Measurements,
) -> Option<(
    magnitude_executor::MeshBudget,
    Vec<Option<Arc<ExecutorCosts>>>,
    std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    Option<seismic::InterconnectKind>,
)> {
    let (_per_rank, budget) = crate::planning::mesh_budgets_for(
        &structure.devices,
        crate::planning::MeshBudgetMode::Stable,
    )
    .ok()?;
    let per_rank_costs: Vec<Option<Arc<ExecutorCosts>>> = match measurements {
        Measurements::Measured { costs, records, .. } => {
            let store = SliceRecords(records.as_slice());
            structure
                .devices
                .iter()
                .enumerate()
                .map(|(idx, dev)| {
                    if idx == 0 {
                        return Some(Arc::clone(costs));
                    }
                    match stored_executor_costs_or_peer(&structure.topology, &dev.info, &store) {
                        (_, Ok(StoredCosts::Complete { costs: dev_costs, .. })) => {
                            Some(Arc::new(dev_costs))
                        }
                        _ => None,
                    }
                })
                .collect()
        }
        _ => vec![None; structure.devices.len()],
    };
    let auto_mesh = matches!(
        structure.device_selection,
        crate::options::DeviceSelection::AutoMesh { .. }
    );
    let interconnect =
        crate::planning::topology_interconnect(&structure.topology, &structure.devices);
    let links = crate::planning::topology_group_links_for(
        &structure.topology,
        &structure.devices,
        auto_mesh,
    );
    Some((budget, per_rank_costs, links, interconnect))
}

/// Derive per-rank streamed-expert partition weights matching
/// `MeshShardPlan::apply_streamed_bank` (`ffn.residency` exclusive len, or
/// `vocab.ranges` len for pure-MoE models).
fn streamed_rank_weights(placement: &magnitude_cost_model::PlacementPlan) -> Vec<u64> {
    let p = placement.active_devices.len();
    let has_ffn = placement
        .sublayers
        .ffn
        .residency
        .iter()
        .any(|s| !s.exclusive.is_empty());
    if has_ffn && placement.sublayers.ffn.residency.len() == p {
        placement
            .sublayers
            .ffn
            .residency
            .iter()
            .map(|s| s.exclusive.len().max(1))
            .collect()
    } else if placement.sublayers.vocab.ranges.len() == p {
        placement
            .sublayers
            .vocab
            .ranges
            .iter()
            .map(|r| r.len().max(1))
            .collect()
    } else {
        vec![1u64; p]
    }
}

struct PooledStreamedRanks {
    gpu_domains: Vec<magnitude_executor::assessment::DomainFit>,
    rank_weights: Vec<u64>,
    seen_stores: Vec<seismic::StoreId>,
    sum_gpu_weights: u64,
    sum_kv: u64,
    sum_pooled_slots: u64,
    slot_bytes: u64,
    experts: u64,
}

/// Unified `P >= 1` multi-GPU VRAM pooling calculation for streamed MoEs:
/// - partitions `experts` across active ranks using weighted
///   [`magnitude_cost_model::partition_experts`] matching `MeshShardPlan`;
/// - sizes each rank's elastic bank slots against `rank_budget.for_elastic_bank()`
///   (respecting WDDM / TTM / UMA elastic reserves) while admitting the
///   mandatory `min_rank_bank_bytes` floor against full `rank_budget.device.available`.
#[allow(clippy::too_many_arguments)]
fn pool_streamed_mesh_ranks(
    bank: &ExpertBankPlan,
    model: &magnitude_cost_model::ModelGeometry,
    placement: &magnitude_cost_model::PlacementPlan,
    budget: &magnitude_executor::MeshBudget,
    structure: &AssessmentStructure,
    rank_overheads: &[u64],
    total_stored: u64,
    min_rank_bank_bytes: u64,
) -> Option<PooledStreamedRanks> {
    let p = placement.active_devices.len();
    if p == 0 || rank_overheads.len() != p {
        return None;
    }
    let experts = bank.max_slots().max(1);
    let total_routed_bytes = model.moe.as_ref().map_or(0, |moe| {
        model
            .moe_routed_weight_layers()
            .saturating_mul(moe.routed_experts)
            .saturating_mul(moe.expert_bytes)
    });
    let slot_bytes = if total_routed_bytes > 0 {
        total_routed_bytes.div_ceil(experts).max(1)
    } else {
        total_stored.div_ceil(experts).max(1)
    };
    let ep_weights = streamed_rank_weights(placement);
    let owned_experts_per_rank: Vec<u64> = if p == 1 {
        vec![experts]
    } else if let Some(ranges) = magnitude_cost_model::partition_experts(experts, &ep_weights) {
        ranges.into_iter().map(|r| r.len()).collect()
    } else {
        (0..p).map(|r| u64::from((r as u64) < experts)).collect()
    };

    let mut gpu_domains = Vec::with_capacity(p);
    let mut rank_weights = Vec::with_capacity(p);
    let mut seen_stores = Vec::with_capacity(p + 1);
    let mut sum_gpu_weights = 0u64;
    let mut sum_kv = 0u64;
    let mut sum_pooled_slots = 0u64;

    for (rank, &dev_idx) in placement.active_devices.iter().enumerate() {
        let store = rank_allocation_store(structure, budget, dev_idx)?;
        if seen_stores.contains(&store) {
            return None;
        }
        seen_stores.push(store);

        let w_nonbank = placement.device_weight_bytes.get(rank).copied().unwrap_or(0);
        let kv = placement.device_kv_bytes.get(rank).copied().unwrap_or(0);
        let rank_budget = budget.rank_budget(dev_idx)?;
        let cap = rank_budget.device.available;
        let elastic_cap = rank_budget.for_elastic_bank().device.available;
        let base_req = w_nonbank
            .checked_add(kv)?
            .checked_add(rank_overheads[rank])?;
        let resident_spare = cap.checked_sub(base_req)?;
        if resident_spare < min_rank_bank_bytes {
            return None;
        }
        let elastic_spare = elastic_cap
            .saturating_sub(base_req)
            .max(min_rank_bank_bytes.min(resident_spare));

        let owned_experts = owned_experts_per_rank[rank];
        let floor_slots = bank.floor().min(owned_experts);
        let extra_slots = (elastic_spare.saturating_sub(min_rank_bank_bytes) / slot_bytes)
            .min(owned_experts.saturating_sub(floor_slots));
        let rank_slots = floor_slots.saturating_add(extra_slots);
        let rank_bank_bytes = min_rank_bank_bytes
            .saturating_add(extra_slots.saturating_mul(slot_bytes))
            .min(resident_spare);
        let rank_w = w_nonbank.checked_add(rank_bank_bytes)?;
        let req = base_req.checked_add(rank_bank_bytes)?;
        if req > cap {
            return None;
        }

        rank_weights.push(rank_w);
        sum_gpu_weights = sum_gpu_weights.checked_add(rank_w)?;
        sum_kv = sum_kv.checked_add(kv)?;
        sum_pooled_slots = sum_pooled_slots.saturating_add(rank_slots);
        gpu_domains.push(magnitude_executor::assessment::DomainFit {
            role: magnitude_executor::platform::DomainRole::Allocation,
            domain: store,
            capacity_bytes: cap,
            required_bytes: req,
            remaining_bytes: i64::try_from(cap - req).ok()?,
        });
    }

    Some(PooledStreamedRanks {
        gpu_domains,
        rank_weights,
        seen_stores,
        sum_gpu_weights,
        sum_kv,
        sum_pooled_slots,
        slot_bytes,
        experts,
    })
}

#[cfg(test)]
fn deduct_per_rank_overhead(
    caps: &[magnitude_cost_model::DeviceCapability],
    per_rank_overhead_bytes: u64,
) -> Vec<magnitude_cost_model::DeviceCapability> {
    caps.iter()
        .map(|cap| {
            let mut adjusted = cap.clone();
            adjusted.vram_available_bytes = cap
                .vram_available_bytes
                .saturating_sub(per_rank_overhead_bytes);
            adjusted
        })
        .collect()
}

#[cfg(test)]
fn estimate_weight_bytes_per_elem(
    definition: &ModelDefinition,
    total_weight_bytes: u64,
) -> f64 {
    let geom_fp16 = crate::planning::model_geometry_from_definition(definition, 1.0);
    let approx_elems = geom_fp16.resident_weight_bytes().max(1) as f64;
    let ratio = (total_weight_bytes as f64) / approx_elems;
    if ratio.is_finite() && ratio > 0.05 && ratio <= 4.0 {
        ratio
    } else {
        0.5625
    }
}

/// Build per-rank [`DomainFit`] entries and the matching [`MemoryBreakdown`]
/// for a multi-device [`PlacementPlan`] so all memory evidence invariants hold
/// by construction:
///
/// - Every active rank maps to a distinct [`seismic::StoreId`].
/// - Every rank's required bytes equal
///   `(device_weight_bytes[r] + device_overlap_bytes[r]) + device_kv_bytes[r] + per_rank_overhead_bytes`
///   and fit within its capacity (`remaining_bytes == capacity - required >= 0`).
/// - `breakdown.weights_bytes + breakdown.context_bytes + breakdown.overhead_bytes`
///   equals `sum(domains[r].required_bytes)` to the single byte.
fn build_mesh_domains_and_breakdown(
    placement: &magnitude_cost_model::PlacementPlan,
    rank_overheads: &[u64],
    rank_domains: &[(seismic::StoreId, u64)],
) -> Option<(
    Vec<magnitude_executor::assessment::DomainFit>,
    magnitude_executor::assessment::MemoryBreakdown,
)> {
    let p = placement.active_devices.len();
    if p == 0 || rank_domains.len() != p || rank_overheads.len() != p {
        return None;
    }
    let mut domains = Vec::with_capacity(p);
    let mut seen_stores = Vec::with_capacity(p);
    let mut total_weights = 0u64;
    let mut total_context = 0u64;
    for (rank, &(store, cap)) in rank_domains.iter().enumerate() {
        if seen_stores.contains(&store) {
            return None;
        }
        seen_stores.push(store);
        let base_w = placement.device_weight_bytes.get(rank).copied().unwrap_or(0);
        let overlap_w = placement.device_overlap_bytes.get(rank).copied().unwrap_or(0);
        let w = base_w.checked_add(overlap_w)?;
        let kv = placement.device_kv_bytes.get(rank).copied().unwrap_or(0);
        let req = w.checked_add(kv)?.checked_add(rank_overheads[rank])?;
        if req > cap {
            return None;
        }
        let remaining_bytes = i64::try_from(cap - req).ok()?;
        total_weights = total_weights.checked_add(w)?;
        total_context = total_context.checked_add(kv)?;
        domains.push(magnitude_executor::assessment::DomainFit {
            role: magnitude_executor::platform::DomainRole::Allocation,
            domain: store,
            capacity_bytes: cap,
            required_bytes: req,
            remaining_bytes,
        });
    }
    let breakdown = magnitude_executor::assessment::MemoryBreakdown::from_domains(
        &domains,
        total_weights,
        total_context,
    )
    .ok()?;
    Some((domains, breakdown))
}

fn rank_allocation_store(
    structure: &AssessmentStructure,
    budget: &magnitude_executor::MeshBudget,
    dev_idx: usize,
) -> Option<seismic::StoreId> {
    budget.devices[dev_idx].store.or_else(|| {
        structure.devices[dev_idx]
            .info
            .paths(seismic::Contract::DeviceOnly)
            .first()
            .and_then(|&path_id| structure.topology.access_path(path_id))
            .map(seismic::AccessPath::store)
    })
}

fn build_mesh_summary_with_weights(
    structure: &AssessmentStructure,
    placement: &magnitude_cost_model::PlacementPlan,
    rank_weight_bytes: &[u64],
    interconnect: Option<seismic::InterconnectKind>,
    unsupported_output_form: Option<&'static str>,
) -> MeshAssessmentSummary {
    let devices: Vec<seismic::ExecutorSelector> = placement
        .active_devices
        .iter()
        .map(|&idx| structure.devices[idx].info.selector())
        .collect();
    let split_percents = crate::planning::split_percents_from_bytes(rank_weight_bytes);
    let gpu_split_bytes = if placement.is_single_device() {
        Vec::new()
    } else {
        rank_weight_bytes.to_vec()
    };
    let single_gpu_reason = crate::planning::single_gpu_fallback_reason_for(
        structure.devices.len(),
        placement,
        interconnect,
        unsupported_output_form,
    );
    MeshAssessmentSummary {
        gpu_count: devices.len(),
        devices,
        split_percents,
        gpu_split_bytes,
        interconnect,
        single_gpu_reason,
    }
}

fn build_mesh_summary(
    structure: &AssessmentStructure,
    placement: &magnitude_cost_model::PlacementPlan,
    interconnect: Option<seismic::InterconnectKind>,
    unsupported_output_form: Option<&'static str>,
) -> MeshAssessmentSummary {
    build_mesh_summary_with_weights(
        structure,
        placement,
        &placement.device_weight_bytes,
        interconnect,
        unsupported_output_form,
    )
}

fn primary_mesh_rank_overhead(
    execution: &PreparedExecutionAssessment,
    context_tokens: u32,
    structure: &AssessmentStructure,
) -> magnitude_executor::MeshRankOverhead {
    let primary = execution.primary();
    primary
        .structure
        .charge_at_context_with_pricing(
            execution.definition(),
            u64::from(context_tokens),
            &primary.draft,
            structure.selected.graph_cost,
        )
        .ok()
        .and_then(|charge| {
            charge
                .mesh_rank_overhead(&structure.topology, &structure.selected.info)
                .ok()
        })
        .unwrap_or(magnitude_executor::MeshRankOverhead {
            rank0_auxiliary_weight_bytes: None,
            rank0_device_overhead_bytes: 0,
            peer_device_overhead_bytes: 0,
        })
}

fn rank_overheads_from_mesh(
    mesh_oh: magnitude_executor::MeshRankOverhead,
    rank_count: usize,
) -> Vec<u64> {
    let mut out = vec![mesh_oh.peer_device_overhead_bytes; rank_count];
    if let Some(first) = out.first_mut() {
        *first = mesh_oh.rank0_device_overhead_bytes;
    }
    out
}

fn evaluate_mesh_summary_for_fit(
    execution: &PreparedExecutionAssessment,
    fit: &ExecutionFit,
    structure: &AssessmentStructure,
    measurements: &Measurements,
) -> (Option<MeshAssessmentSummary>, Option<f64>) {
    let Some((budget, per_rank_costs, mut links, interconnect)) =
        mesh_placement_context(structure, measurements)
    else {
        return (None, None);
    };
    let unsupported = crate::planning::sharded_mesh_unsupported_feature(execution.definition());
    if unsupported.is_some() {
        links.clear();
    }
    let mesh_oh = primary_mesh_rank_overhead(execution, fit.fit_context_tokens, structure);
    let peer_overheads = vec![mesh_oh.peer_device_overhead_bytes; structure.devices.len()];
    let rank0_overheads = vec![mesh_oh.rank0_device_overhead_bytes; structure.devices.len()];
    let cost_refs: Vec<Option<&ExecutorCosts>> =
        per_rank_costs.iter().map(|c| c.as_deref()).collect();
    let mut model = crate::planning::model_geometry_from_load(
        execution.definition(),
        execution.primary().draft.load(),
    );
    if let Some(disjoint_aux) = mesh_oh.rank0_auxiliary_weight_bytes {
        model.rank0_auxiliary_weight_bytes = disjoint_aux;
    }
    let head_kv = execution
        .primary()
        .structure
        .head_state_bytes_at_context(u64::from(fit.fit_context_tokens))
        .unwrap_or(0)
        .min(fit.breakdown.context_bytes);
    let shardable_kv = fit.breakdown.context_bytes.saturating_sub(head_kv);
    model.rank0_unsharded_kv_bytes = head_kv;
    let input = crate::planning::build_placement_input(crate::planning::PlacementInputParams {
        selected: &structure.devices,
        budget: &budget,
        per_rank_overhead: &peer_overheads,
        per_rank_rank0_overhead: Some(&rank0_overheads),
        per_rank_banked_overhead: None,
        per_rank_banked_rank0_overhead: None,
        per_rank_costs: &cost_refs,
        group_links: links,
        model,
        target_kv_budget_bytes: shardable_kv,
        prefill_tokens: structure.service.prefill_tokens() as u64,
        min_streamed_bank_bytes: None,
    });
    let Ok(placement) = magnitude_cost_model::solve_placement(&input) else {
        if let Some(form) = unsupported {
            return (
                Some(MeshAssessmentSummary {
                    gpu_count: 1,
                    devices: vec![structure.selected.info.selector()],
                    split_percents: Vec::new(),
                    gpu_split_bytes: Vec::new(),
                    interconnect,
                    single_gpu_reason: Some(format!(
                        "Running on GPU 1. Multi-GPU sharding is not supported for {form} models."
                    )),
                }),
                None,
            );
        }
        return (None, None);
    };
    let summary = build_mesh_summary(structure, &placement, interconnect, unsupported);
    let speedup = if !placement.is_single_device()
        && placement.break_even.prefer_multi_gpu_decode
        && placement.break_even.multi_gpu_decode_seconds > 0.0
        && placement.break_even.single_gpu_decode_seconds > 0.0
    {
        Some(
            (placement.break_even.single_gpu_decode_seconds
                / placement.break_even.multi_gpu_decode_seconds)
                .clamp(1.0, structure.devices.len() as f64),
        )
    } else {
        None
    };
    (Some(summary), speedup)
}

/// Upgrade a single-GPU streamed MoE fit (`fit.streamed_bank().is_some()`) to
/// multi-GPU disjoint streamed EP when pooling VRAM across `P >= 2` GPUs wins
/// under [`magnitude_cost_model::solve_placement`].
///
/// Updates `fit.domains`, `fit.breakdown`, `fit.placement`, and `residency`
/// while preserving `weights_bytes + context_bytes + overhead_bytes == sum(domains.required_bytes)`
/// and `device_bytes + host_bytes + disk_bytes + lookup_disk_bytes == total_stored`.
#[allow(clippy::too_many_arguments)]
fn upgrade_streamed_fit_to_mesh(
    execution: &PreparedExecutionAssessment,
    fit: &mut ExecutionFit,
    residency: &mut ModelResidency,
    structure: &AssessmentStructure,
    measurements: &Measurements,
    request: &AssessmentRequest,
    priced_bank: Option<&PricedBankContext>,
) -> Option<MeshAssessmentSummary> {
    if crate::planning::sharded_mesh_unsupported_feature(execution.definition()).is_some() {
        return None;
    }
    let bank = fit.streamed_bank()?.clone();
    let (budget, per_rank_costs, links, interconnect) =
        mesh_placement_context(structure, measurements)?;
    let total_stored = fit
        .placement
        .device_bytes
        .saturating_add(fit.placement.host_bytes)
        .saturating_add(fit.placement.disk_bytes)
        .saturating_add(fit.placement.lookup_disk_bytes);
    if total_stored == 0 {
        return None;
    }
    let (min_bank_floor, mesh_oh) = match execution.minimum_bank_floor_and_mesh_overhead(
        u64::from(fit.fit_context_tokens),
        &structure.topology,
        &structure.selected.info,
        structure.selected.graph_cost,
    ) {
        Some((floor, oh)) => (Some(floor), oh),
        None => (
            bank.floor_allocation_bytes(&structure.topology, &structure.selected.info)
                .ok(),
            primary_mesh_rank_overhead(execution, fit.fit_context_tokens, structure),
        ),
    };
    let peer_overheads = vec![mesh_oh.peer_device_overhead_bytes; structure.devices.len()];
    let rank0_overheads = vec![mesh_oh.rank0_device_overhead_bytes; structure.devices.len()];
    let cost_refs: Vec<Option<&ExecutorCosts>> =
        per_rank_costs.iter().map(|c| c.as_deref()).collect();
    let mut model = crate::planning::model_geometry_from_load(
        execution.definition(),
        execution.primary().draft.load(),
    );
    if let Some(disjoint_aux) = mesh_oh.rank0_auxiliary_weight_bytes {
        model.rank0_auxiliary_weight_bytes = disjoint_aux;
    }
    if let Some(moe) = model.moe.as_mut() {
        moe.streamed_experts = true;
        if let Some(bw) = streamed_transfer_bandwidth(measurements) {
            moe.streamed_transfer_bytes_per_sec = bw;
        }
    }
    let head_kv = execution
        .primary()
        .structure
        .head_state_bytes_at_context(u64::from(fit.fit_context_tokens))
        .unwrap_or(0)
        .min(fit.breakdown.context_bytes);
    let shardable_kv = fit.breakdown.context_bytes.saturating_sub(head_kv);
    model.rank0_unsharded_kv_bytes = head_kv;
    let input = crate::planning::build_placement_input(crate::planning::PlacementInputParams {
        selected: &structure.devices,
        budget: &budget,
        per_rank_overhead: &peer_overheads,
        per_rank_rank0_overhead: Some(&rank0_overheads),
        per_rank_banked_overhead: Some(&peer_overheads),
        per_rank_banked_rank0_overhead: Some(&rank0_overheads),
        per_rank_costs: &cost_refs,
        group_links: links,
        model: model.clone(),
        target_kv_budget_bytes: shardable_kv,
        prefill_tokens: structure.service.prefill_tokens() as u64,
        min_streamed_bank_bytes: min_bank_floor,
    });
    let placement = magnitude_cost_model::solve_placement(&input).ok()?;
    if placement.is_single_device() {
        return Some(build_mesh_summary(structure, &placement, interconnect, None));
    }

    let rank_overheads = rank_overheads_from_mesh(mesh_oh, placement.active_devices.len());
    let pooled = pool_streamed_mesh_ranks(
        &bank,
        &model,
        &placement,
        &budget,
        structure,
        &rank_overheads,
        total_stored,
        min_bank_floor.unwrap_or(0),
    )?;
    let mut seen_stores = pooled.seen_stores;

    // Preserve any non-GPU domains (e.g. Host RAM staging/tier floor) whose
    // StoreId is distinct from the active GPU allocation domains.
    let mut non_gpu_domains = Vec::new();
    let mut non_gpu_req_sum = 0u64;
    for dom in &fit.domains {
        let is_host = structure
            .topology
            .store(dom.domain)
            .is_some_and(|s| matches!(s.kind(), seismic::StoreKind::HostRam));
        if is_host && !seen_stores.contains(&dom.domain) {
            seen_stores.push(dom.domain);
            non_gpu_req_sum = non_gpu_req_sum.checked_add(dom.required_bytes)?;
            non_gpu_domains.push(*dom);
        }
    }

    let mut domains = pooled.gpu_domains;
    domains.extend(non_gpu_domains);
    let extra_host_weights = non_gpu_req_sum.min(
        fit.breakdown
            .weights_bytes
            .saturating_sub(fit.placement.device_bytes),
    );
    let weights_bytes = pooled.sum_gpu_weights.checked_add(extra_host_weights)?;
    let breakdown = magnitude_executor::assessment::MemoryBreakdown::from_domains(
        &domains,
        weights_bytes,
        pooled.sum_kv,
    )
    .ok()?;

    let non_lookup_stored = total_stored.saturating_sub(fit.placement.lookup_disk_bytes);
    let placed_device_bytes = pooled.sum_gpu_weights.min(non_lookup_stored);
    let remaining_cold = non_lookup_stored.saturating_sub(placed_device_bytes);
    let placed_host_bytes = remaining_cold.min(fit.placement.host_bytes);
    let placed_disk_bytes = remaining_cold.saturating_sub(placed_host_bytes);

    let experts = pooled.experts;
    let floor = bank.floor().min(experts.saturating_sub(1));
    let pooled_slots = if experts > 1 {
        let current_slots = match &*residency {
            ModelResidency::Streamed { shares, .. } => shares.slots(),
            ModelResidency::Resident { .. } => bank.slots,
        };
        pooled
            .sum_pooled_slots
            .max(current_slots)
            .clamp(floor, experts - 1)
    } else {
        0
    };
    let host_slots = bank.host_slots;
    let mut pooled_bank = bank.clone();
    pooled_bank.slots = pooled_slots;
    pooled_bank.host_slots = host_slots;

    // Price pooled steady-state & floor speeds through the single-owner helper
    // BEFORE mutating `fit` or `residency` so upgrade remains atomic.
    let priced_residency = if matches!(residency, ModelResidency::Streamed { .. }) {
        Some(
            price_pooled_streamed_mesh_performance(
                measurements,
                execution,
                &pooled_bank,
                request,
                fit.placement.lookup_disk_bytes,
                pooled_slots,
                floor,
                host_slots,
                priced_bank,
            )
            .ok()?,
        )
    } else {
        None
    };

    fit.domains = domains;
    fit.breakdown = breakdown;
    fit.placement = magnitude_executor::assessment::ModelPlacement {
        device_bytes: placed_device_bytes,
        host_bytes: placed_host_bytes,
        disk_bytes: placed_disk_bytes,
        lookup_disk_bytes: fit.placement.lookup_disk_bytes,
    };
    fit.bank = Some(pooled_bank);

    if let (
        ModelResidency::Streamed {
            performance,
            floor_performance,
            shares,
        },
        Some((pooled_perf, pooled_floor_perf)),
    ) = (residency, priced_residency)
    {
        if experts > 1 {
            if let Some(nz_experts) = std::num::NonZeroU64::new(experts) {
                *shares = ExpertShares::new(floor, pooled_slots, nz_experts, shares.cold().clone());
            }
        }
        *performance = pooled_perf;
        *floor_performance = pooled_floor_perf;
    }

    Some(build_mesh_summary_with_weights(
        structure,
        &placement,
        &pooled.rank_weights,
        interconnect,
        None,
    ))
}

fn streamed_transfer_bandwidth(measurements: &Measurements) -> Option<f64> {
    let Measurements::Measured {
        streamed: Priced::Measured(figures),
        ..
    } = measurements
    else {
        return None;
    };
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

#[allow(clippy::too_many_arguments)]
fn assess_mesh_pooled_fit(
    execution: &PreparedExecutionAssessment,
    tiers: &[u32],
    structure: &AssessmentStructure,
    measurements: &Measurements,
    performance_depths: &[u32],
    sequences: u32,
    allow_streamed: bool,
    priced_bank: Option<&PricedBankContext>,
) -> Option<(ExecutionFit, ModelResidency, MeshAssessmentSummary)> {
    if crate::planning::sharded_mesh_unsupported_feature(execution.definition()).is_some() {
        return None;
    }
    let (budget, per_rank_costs, links, interconnect) =
        mesh_placement_context(structure, measurements)?;
    let cost_refs: Vec<Option<&ExecutorCosts>> =
        per_rank_costs.iter().map(|c| c.as_deref()).collect();
    let primary = execution.primary();
    let total_weights = primary
        .draft
        .load()
        .weight_placement()
        .ok()
        .map(|wp| {
            wp.held
                .saturating_add(wp.host)
                .saturating_add(wp.streamed)
                .saturating_add(wp.tables)
        })
        .unwrap_or(0);
    if total_weights == 0 {
        return None;
    }
    let mut model =
        crate::planning::model_geometry_from_load(execution.definition(), primary.draft.load());
    let primary_bank = primary.draft.load().expert_bank();
    if allow_streamed
        && primary_bank.is_some()
        && structure.devices.iter().all(|dev| {
            magnitude_executor::device_supports_streamed_experts(dev, execution.definition())
        })
    {
        if let Some(moe) = model.moe.as_mut() {
            moe.allow_streamed_experts = true;
            if let Some(bw) = streamed_transfer_bandwidth(measurements) {
                moe.streamed_transfer_bytes_per_sec = bw;
            }
        }
    }
    let pricing = structure.selected.graph_cost;

    for &tier in tiers {
        let charge = primary
            .structure
            .charge_at_context_with_pricing(execution.definition(), u64::from(tier), &primary.draft, pricing)
            .ok()?;
        let kv_bytes = charge.state_bytes;
        let head_kv = primary
            .structure
            .head_state_bytes_at_context(u64::from(tier))
            .unwrap_or(0)
            .min(kv_bytes);
        let shardable_kv = kv_bytes.saturating_sub(head_kv);
        let mut tier_model = model.clone();
        tier_model.rank0_unsharded_kv_bytes = head_kv;
        let resident_mesh_oh = execution
            .resident()
            .and_then(|res| {
                res.structure
                    .charge_at_context_with_pricing(
                        execution.definition(),
                        u64::from(tier),
                        &res.draft,
                        pricing,
                    )
                    .ok()
                    .and_then(|res_charge| {
                        res_charge
                            .mesh_rank_overhead(&structure.topology, &structure.selected.info)
                            .ok()
                    })
            })
            .unwrap_or_else(|| {
                charge
                    .mesh_rank_overhead(&structure.topology, &structure.selected.info)
                    .unwrap_or(magnitude_executor::MeshRankOverhead {
                        rank0_auxiliary_weight_bytes: None,
                        rank0_device_overhead_bytes: 0,
                        peer_device_overhead_bytes: 0,
                    })
            });
        if let Some(disjoint_aux) = resident_mesh_oh.rank0_auxiliary_weight_bytes {
            tier_model.rank0_auxiliary_weight_bytes = disjoint_aux;
        }
        let (min_bank_floor, banked_mesh_oh) = match execution.minimum_bank_floor_and_mesh_overhead(
            u64::from(tier),
            &structure.topology,
            &structure.selected.info,
            pricing,
        ) {
            Some((floor, oh)) => (Some(floor), oh),
            None => (
                primary_bank.and_then(|b| {
                    b.floor_allocation_bytes(&structure.topology, &structure.selected.info)
                        .ok()
                }),
                resident_mesh_oh,
            ),
        };
        let resident_peer_overheads =
            vec![resident_mesh_oh.peer_device_overhead_bytes; structure.devices.len()];
        let resident_rank0_overheads =
            vec![resident_mesh_oh.rank0_device_overhead_bytes; structure.devices.len()];
        let banked_peer_overheads =
            vec![banked_mesh_oh.peer_device_overhead_bytes; structure.devices.len()];
        let banked_rank0_overheads =
            vec![banked_mesh_oh.rank0_device_overhead_bytes; structure.devices.len()];
        let input = crate::planning::build_placement_input(crate::planning::PlacementInputParams {
            selected: &structure.devices,
            budget: &budget,
            per_rank_overhead: &resident_peer_overheads,
            per_rank_rank0_overhead: Some(&resident_rank0_overheads),
            per_rank_banked_overhead: Some(&banked_peer_overheads),
            per_rank_banked_rank0_overhead: Some(&banked_rank0_overheads),
            per_rank_costs: &cost_refs,
            group_links: links.clone(),
            model: tier_model,
            target_kv_budget_bytes: shardable_kv,
            prefill_tokens: structure.service.prefill_tokens() as u64,
            min_streamed_bank_bytes: min_bank_floor,
        });
        let Ok(placement) = magnitude_cost_model::solve_placement(&input) else {
            continue;
        };
        if placement.is_single_device() {
            continue;
        }
        if placement.streamed_experts {
            let Some(bank) = primary_bank else {
                continue;
            };
            let banked_rank_overheads =
                rank_overheads_from_mesh(banked_mesh_oh, placement.active_devices.len());
            let Some((fit, residency, summary)) = build_pooled_streamed_mesh_fit(
                execution,
                tier,
                &charge,
                &banked_rank_overheads,
                min_bank_floor.unwrap_or(0),
                total_weights,
                bank,
                &model,
                &placement,
                &budget,
                structure,
                measurements,
                interconnect,
                performance_depths,
                sequences,
                priced_bank,
            ) else {
                continue;
            };
            return Some((fit, residency, summary));
        }

        let mut rank_domains = Vec::with_capacity(placement.active_devices.len());
        let mut stores_ok = true;
        for &dev_idx in &placement.active_devices {
            let cap = budget.devices[dev_idx].available;
            let Some(store) = rank_allocation_store(structure, &budget, dev_idx) else {
                stores_ok = false;
                break;
            };
            rank_domains.push((store, cap));
        }
        if !stores_ok {
            continue;
        }
        let resident_rank_overheads =
            rank_overheads_from_mesh(resident_mesh_oh, placement.active_devices.len());
        let Some((domains, breakdown)) =
            build_mesh_domains_and_breakdown(&placement, &resident_rank_overheads, &rank_domains)
        else {
            continue;
        };
        let fit = ExecutionFit {
            fit_context_tokens: tier,
            domains,
            breakdown,
            placement: magnitude_executor::assessment::ModelPlacement {
                device_bytes: total_weights,
                host_bytes: 0,
                disk_bytes: 0,
                lookup_disk_bytes: 0,
            },
            bank: None,
            short_context_resident: true,
        };
        let request = AssessmentRequest {
            context_limit: tier,
            performance_depths: performance_depths.to_vec(),
            release: structure.release,
            sequences,
        };
        let mut perf = resident_performance(measurements, execution, &request, 0).ok()?;
        if placement.break_even.multi_gpu_decode_seconds > 0.0
            && placement.break_even.single_gpu_decode_seconds > 0.0
        {
            let factor = (placement.break_even.single_gpu_decode_seconds
                / placement.break_even.multi_gpu_decode_seconds)
                .clamp(0.5, structure.devices.len() as f64);
            scale_performance_speed(&mut perf, factor);
        }
        let summary = build_mesh_summary(structure, &placement, interconnect, None);
        return Some((
            fit,
            ModelResidency::Resident { performance: perf },
            summary,
        ));
    }
    None
}

/// Build an authoritative pooled multi-GPU streamed MoE `ExecutionFit`,
/// `ModelResidency::Streamed`, and `MeshAssessmentSummary` for a
/// `PlacementPlan` with `streamed_experts == true` (including models whose
/// non-bank resident weights exceed any single GPU's VRAM and therefore require
/// `P >= 2` GPUs even to stream).
#[allow(clippy::too_many_arguments)]
fn build_pooled_streamed_mesh_fit(
    execution: &PreparedExecutionAssessment,
    tier: u32,
    charge: &magnitude_executor::AssessmentMemoryCharge,
    rank_overheads: &[u64],
    min_rank_bank_bytes: u64,
    total_stored: u64,
    bank: &ExpertBankPlan,
    model: &magnitude_cost_model::ModelGeometry,
    placement: &magnitude_cost_model::PlacementPlan,
    budget: &magnitude_executor::MeshBudget,
    structure: &AssessmentStructure,
    measurements: &Measurements,
    interconnect: Option<seismic::InterconnectKind>,
    performance_depths: &[u32],
    sequences: u32,
    priced_bank: Option<&PricedBankContext>,
) -> Option<(ExecutionFit, ModelResidency, MeshAssessmentSummary)> {
    let p = placement.active_devices.len();
    if p < 2 {
        return None;
    }
    let pooled = pool_streamed_mesh_ranks(
        bank,
        model,
        placement,
        budget,
        structure,
        rank_overheads,
        total_stored,
        min_rank_bank_bytes,
    )?;
    let experts = pooled.experts;
    let slot_bytes = pooled.slot_bytes;
    let sum_gpu_weights = pooled.sum_gpu_weights;
    let sum_kv = pooled.sum_kv;
    let sum_pooled_slots = pooled.sum_pooled_slots;
    let rank_weights = pooled.rank_weights;
    let mut seen_stores = pooled.seen_stores;
    let mut domains = pooled.gpu_domains;
    let mut host_slots = 0u64;
    let mut host_cache_bytes = 0u64;
    let mut extra_host_weights = 0u64;
    let cold = if let Some(host_budget) = budget.host {
        let single_rank_host_req = charge
            .store_demands(&structure.topology, &structure.selected.info)
            .ok()
            .and_then(|d| d.host_store_bytes())
            .unwrap_or(0);
        // Process-wide host baseline (runtime + vocab + programs) is paid once
        // across all P ranks sharing HostRam; per-rank host graphs/staging/tables
        // scale with P.
        let process_once = charge
            .bounds
            .host_process
            .runtime
            .saturating_add(charge.bounds.host_process.vocabulary)
            .saturating_add(charge.bounds.host_process.programs);
        let per_rank_host = single_rank_host_req.saturating_sub(process_once);
        let host_req = process_once.saturating_add(per_rank_host.saturating_mul(p as u64));
        if host_req > host_budget.available {
            return None;
        }
        let host_spare = host_budget.available - host_req;
        host_slots = (host_spare / slot_bytes).min(experts);
        host_cache_bytes = host_slots.saturating_mul(slot_bytes).min(host_spare);
        if let Some(host_store) = host_budget.store {
            if !seen_stores.contains(&host_store) {
                seen_stores.push(host_store);
                domains.push(magnitude_executor::assessment::DomainFit {
                    role: magnitude_executor::platform::DomainRole::Allocation,
                    domain: host_store,
                    capacity_bytes: host_budget.available,
                    required_bytes: host_req,
                    remaining_bytes: i64::try_from(host_spare).ok()?,
                });
                extra_host_weights = host_req;
            }
        }
        if host_slots > 0 {
            magnitude_executor::assessment::ColdSource::HostTier {
                slots: host_slots,
                cache_bytes: host_cache_bytes,
            }
        } else {
            magnitude_executor::assessment::ColdSource::File(
                magnitude_executor::assessment::FileOnly::NoHostRoom,
            )
        }
    } else {
        magnitude_executor::assessment::ColdSource::File(
            magnitude_executor::assessment::FileOnly::Unified,
        )
    };

    let weights_bytes = sum_gpu_weights.checked_add(extra_host_weights)?;
    let breakdown =
        magnitude_executor::assessment::MemoryBreakdown::from_domains(&domains, weights_bytes, sum_kv)
            .ok()?;

    let lookup_disk_bytes = execution
        .primary()
        .draft
        .load()
        .weight_placement()
        .ok()
        .map_or(0, |wp| wp.tables);
    let non_lookup_stored = total_stored.saturating_sub(lookup_disk_bytes);
    let placed_device_bytes = sum_gpu_weights.min(non_lookup_stored);
    let remaining_cold = non_lookup_stored.saturating_sub(placed_device_bytes);
    let placed_host_bytes = remaining_cold.min(host_cache_bytes);
    let placed_disk_bytes = remaining_cold.saturating_sub(placed_host_bytes);

    let floor = bank.floor().min(experts.saturating_sub(1));
    let pooled_slots = if experts > 1 {
        sum_pooled_slots.clamp(floor, experts - 1)
    } else {
        0
    };
    let mut pooled_bank = bank.clone();
    pooled_bank.slots = pooled_slots;
    pooled_bank.host_slots = host_slots;

    let shares = ExpertShares::new(
        floor,
        pooled_slots,
        std::num::NonZeroU64::new(experts)?,
        cold,
    );
    let request = AssessmentRequest {
        context_limit: tier,
        performance_depths: performance_depths.to_vec(),
        release: structure.release,
        sequences,
    };
    let (performance, floor_performance) = price_pooled_streamed_mesh_performance(
        measurements,
        execution,
        &pooled_bank,
        &request,
        lookup_disk_bytes,
        pooled_slots,
        floor,
        host_slots,
        priced_bank,
    )
    .ok()?;

    let fit = ExecutionFit {
        fit_context_tokens: tier,
        domains,
        breakdown,
        placement: magnitude_executor::assessment::ModelPlacement {
            device_bytes: placed_device_bytes,
            host_bytes: placed_host_bytes,
            disk_bytes: placed_disk_bytes,
            lookup_disk_bytes,
        },
        bank: Some(pooled_bank),
        short_context_resident: false,
    };
    let summary = build_mesh_summary_with_weights(
        structure,
        placement,
        &rank_weights,
        interconnect,
        None,
    );
    Some((
        fit,
        ModelResidency::Streamed {
            performance,
            floor_performance,
            shares,
        },
        summary,
    ))
}

/// The largest tier in `tiers` (largest first) that fits, preferring:
/// 1. the largest wholly-resident tier (`is_wholly_resident`) at or above
///    [`RESIDENT_AUTO_CONTEXT_FLOOR`],
/// 2. else the largest short-context-resident tier (`is_short_resident`) at or
///    above [`RESIDENT_AUTO_CONTEXT_FLOOR`],
/// 3. else the largest tier at or above [`RESIDENT_AUTO_CONTEXT_FLOOR`] that
///    preserves streamed bank residency (`preserves_bank_residency`),
/// 4. else the largest fitting tier (streamed or below the resident floor).
fn select_served_tier_ranked<F, S, E>(
    tiers: &[u32],
    is_wholly_resident: impl Fn(&F) -> bool,
    is_short_resident: impl Fn(&F) -> bool,
    preserves_bank_residency: impl Fn(&F) -> bool,
    mut assess: impl FnMut(usize) -> Result<Result<F, S>, E>,
) -> Result<Result<(usize, F), (usize, S)>, E> {
    let served = served_tier(tiers.len(), |index| {
        Ok(match assess(index)? {
            Ok(fit) => Ok((index, fit)),
            Err(shortfall) => Err((index, shortfall)),
        })
    })?;
    let Ok((pos, fit)) = served else {
        return Ok(served);
    };
    if is_wholly_resident(&fit) {
        return Ok(Ok((pos, fit)));
    }
    let resident_cutoff = tiers
        .iter()
        .take_while(|&&t| t >= RESIDENT_AUTO_CONTEXT_FLOOR)
        .count();
    if pos + 1 >= resident_cutoff {
        return Ok(Ok((pos, fit)));
    }
    let whole_resident = served_tier(resident_cutoff - (pos + 1), |offset| {
        let index = pos + 1 + offset;
        Ok(match assess(index)? {
            Ok(candidate) if is_wholly_resident(&candidate) => Ok((index, candidate)),
            _ => Err(()),
        })
    })?;
    if let Ok(found) = whole_resident {
        return Ok(Ok(found));
    }
    if is_short_resident(&fit) {
        return Ok(Ok((pos, fit)));
    }
    let short_resident = served_tier(resident_cutoff - (pos + 1), |offset| {
        let index = pos + 1 + offset;
        Ok(match assess(index)? {
            Ok(candidate) if is_short_resident(&candidate) => Ok((index, candidate)),
            _ => Err(()),
        })
    })?;
    if let Ok(found) = short_resident {
        return Ok(Ok(found));
    }
    if preserves_bank_residency(&fit) {
        return Ok(Ok((pos, fit)));
    }
    let bank_preserved = served_tier(resident_cutoff - (pos + 1), |offset| {
        let index = pos + 1 + offset;
        Ok(match assess(index)? {
            Ok(candidate) if preserves_bank_residency(&candidate) => Ok((index, candidate)),
            _ => Err(()),
        })
    })?;
    Ok(Ok(match bank_preserved {
        Ok(found) => found,
        Err(()) => (pos, fit),
    }))
}

#[cfg(test)]
fn select_served_tier<F, S, E>(
    tiers: &[u32],
    is_resident: impl Fn(&F) -> bool,
    assess: impl FnMut(usize) -> Result<Result<F, S>, E>,
) -> Result<Result<(usize, F), (usize, S)>, E> {
    select_served_tier_ranked(tiers, &is_resident, &is_resident, &is_resident, assess)
}

/// The largest of `count` served tiers, largest first, at which `assess`
/// finds a fit, or the shortfall at the smallest: the largest is assessed
/// first, then the smallest, then the tiers between by bisection, a smaller
/// context holding less.
fn served_tier<F, S, E>(
    count: usize,
    mut assess: impl FnMut(usize) -> Result<Result<F, S>, E>,
) -> Result<Result<F, S>, E> {
    assert!(count > 0, "a package is served at one tier at least");
    let shortfall = match assess(0)? {
        Ok(fit) => return Ok(Ok(fit)),
        Err(shortfall) => shortfall,
    };
    if count == 1 {
        return Ok(Err(shortfall));
    }
    let mut fit = match assess(count - 1)? {
        Ok(fit) => fit,
        Err(shortfall) => return Ok(Err(shortfall)),
    };
    let (mut short, mut fits) = (0, count - 1);
    while fits - short > 1 {
        let middle = short + (fits - short) / 2;
        match assess(middle)? {
            Ok(found) => (fit, fits) = (found, middle),
            Err(_) => short = middle,
        }
    }
    Ok(Ok(fit))
}

/// A resident fit's decode speed from the setup's measurements, including
/// uncached SSD lookup-table reads when `lookup_disk_bytes > 0` and the
/// volume's `ReadLine` is stored.
fn resident_performance(
    measurements: &Measurements,
    preparation: &PreparedExecutionAssessment,
    request: &AssessmentRequest,
    lookup_disk_bytes: u64,
) -> Result<Performance, AssessmentError> {
    Ok(match measurements {
        Measurements::Pending(_) => Performance::Pending,
        Measurements::Unavailable { reason } => Performance::Unavailable {
            reason: reason.clone(),
        },
        Measurements::Measured { costs, streamed, .. } => {
            let read = if lookup_disk_bytes > 0 {
                streamed.measured().map(|figures| figures.read)
            } else {
                None
            };
            Performance::Estimated(estimate_execution_with_lookup(
                preparation,
                costs,
                request,
                lookup_disk_bytes,
                read,
            )?)
        }
    })
}

/// Evaluate streamed decode performance for `N` depth-dependent slot holding
/// series (`holdings_for_depth`), sharing `streamed_layers`, `costs.figures`,
/// per-holding `StreamedPeriod`s, and the `held`-independent compute step time
/// across all holdings, and evaluating independent depths concurrently on the
/// assessment pool.
#[allow(clippy::too_many_arguments)]
fn streamed_estimates<const N: usize>(
    costs: &ExecutorCosts,
    figures: &StreamedFigures,
    preparation: &PreparedExecutionAssessment,
    bank: &ExpertBankPlan,
    request: &AssessmentRequest,
    lookup_disk_bytes: u64,
    mut holdings_for_depth: impl FnMut(u32) -> Result<Option<[magnitude_cost_model::HeldSlots; N]>, AssessmentError>,
    priced_bank: Option<&PricedBankContext>,
) -> Result<[Performance; N], AssessmentError> {
    let target = preparation.target_census();
    let draft = preparation.draft_census();
    let owned;
    let (layers, priced) = match priced_bank {
        Some(ctx) => (&ctx.layers, &ctx.figures),
        None => {
            let (layers, priced) = pool::join(
                || streamed_layers(bank, costs, figures),
                || costs.figures(&preparation.all_censuses()),
            );
            let layers = match layers {
                Priced::Measured(layers) => layers,
                Priced::Pending(_) => return Ok(std::array::from_fn(|_| Performance::Pending)),
                Priced::Unavailable(reason) => {
                    let msg = format!("the streamed layers: {reason}");
                    return Ok(std::array::from_fn(|_| Performance::Unavailable {
                        reason: msg.clone(),
                    }));
                }
            };
            owned = (layers, priced);
            (&owned.0, &owned.1)
        }
    };
    let pricing = seismic::measure::pricing::Pricing {
        figures: priced,
        lookahead: lookahead(preparation.draft()),
    };
    let depths = performance_depths(request.context_limit, &request.performance_depths);
    let seq_u64 = u64::from(request.sequences);
    let seq_f64 = f64::from(request.sequences);
    let read = figures.read;
    let mut unique_holdings: Vec<magnitude_cost_model::HeldSlots> = Vec::with_capacity(N);
    let mut depth_holdings: Vec<(u32, [usize; N])> = Vec::with_capacity(depths.len());
    for &depth in &depths {
        let Some(per_series) = holdings_for_depth(depth)? else {
            let reason = format!(
                "depth {depth} with {} sequences exceeds available memory even at the minimum expert bank",
                request.sequences
            );
            return Ok(std::array::from_fn(|_| Performance::Unavailable {
                reason: reason.clone(),
            }));
        };
        let mut indices = [0usize; N];
        for (dst, held) in indices.iter_mut().zip(per_series) {
            *dst = if let Some(pos) = unique_holdings.iter().position(|h| h == &held) {
                pos
            } else {
                let pos = unique_holdings.len();
                unique_holdings.push(held);
                pos
            };
        }
        depth_holdings.push((depth, indices));
    }
    let rows = if let Some(draft) = draft {
        pool::par_for_results(&depth_holdings, |&(depth, indices)| {
            let mut tps = [0.0f64; N];
            for i in 0..N {
                if let Some(prev) = indices[..i].iter().position(|&idx| idx == indices[i]) {
                    tps[i] = tps[prev];
                } else {
                    tps[i] = magnitude_cost_model::SpeculativePrice::streamed_with_target_io(
                        target,
                        draft,
                        &pricing,
                        layers,
                        read,
                        &unique_holdings[indices[i]],
                        seq_u64,
                        depth,
                        |rows| preparation.lookup_disk_step_seconds(lookup_disk_bytes, read, rows),
                    )?
                    .tokens_per_second;
                }
            }
            Ok::<_, seismic::measure::pricing::PriceError>(std::array::from_fn::<_, N, _>(|i| {
                PerformanceEstimate {
                    context_tokens: depth,
                    tokens_per_second: tps[i],
                }
            }))
        })?
    } else {
        let periods: Vec<_> = unique_holdings
            .iter()
            .map(|held| layers.prepare(None, held, seq_f64))
            .collect();
        let lookup_io = preparation.lookup_disk_step_seconds(lookup_disk_bytes, read, seq_u64);
        pool::par_for_results(&depth_holdings, |&(depth, indices)| {
            let compute = target.each(|census| {
                magnitude_cost_model::step_seconds(census, &pricing, seq_u64, depth)
            })?;
            let mut tps = [0.0f64; N];
            for i in 0..N {
                if let Some(prev) = indices[..i].iter().position(|&idx| idx == indices[i]) {
                    tps[i] = tps[prev];
                } else {
                    tps[i] = 1. / (periods[indices[i]].step_seconds(read, compute).total_seconds + lookup_io);
                }
            }
            Ok::<_, seismic::measure::pricing::PriceError>(std::array::from_fn::<_, N, _>(|i| {
                PerformanceEstimate {
                    context_tokens: depth,
                    tokens_per_second: tps[i],
                }
            }))
        })?
    };
    let mut estimates: [Vec<PerformanceEstimate>; N] =
        std::array::from_fn(|_| Vec::with_capacity(rows.len()));
    for row in rows {
        for (dst, est) in estimates.iter_mut().zip(row) {
            dst.push(est);
        }
    }
    Ok(estimates.map(Performance::Estimated))
}

/// A streamed fit's decode speeds at two depth-dependent slot holding series,
/// sharing `streamed_layers`, `costs.figures`, and the `held`-independent
/// compute step time across both evaluations, and evaluating independent
/// depths concurrently on the assessment pool.
#[allow(clippy::too_many_arguments)]
fn streamed_performance_pair(
    measurements: &Measurements,
    preparation: &PreparedExecutionAssessment,
    bank: &ExpertBankPlan,
    request: &AssessmentRequest,
    lookup_disk_bytes: u64,
    holdings_for_depth: impl FnMut(u32) -> Result<Option<[magnitude_cost_model::HeldSlots; 2]>, AssessmentError>,
    priced_bank: Option<&PricedBankContext>,
) -> Result<(Performance, Performance), AssessmentError> {
    match measurements {
        Measurements::Pending(_) => Ok((Performance::Pending, Performance::Pending)),
        Measurements::Unavailable { reason } => Ok((
            Performance::Unavailable { reason: reason.clone() },
            Performance::Unavailable { reason: reason.clone() },
        )),
        Measurements::Measured { costs, streamed, .. } => match streamed {
            Priced::Pending(_) => Ok((Performance::Pending, Performance::Pending)),
            Priced::Unavailable(reason) => Ok((
                Performance::Unavailable { reason: reason.clone() },
                Performance::Unavailable { reason: reason.clone() },
            )),
            Priced::Measured(figures) => {
                let [a, b] = streamed_estimates(
                    costs,
                    figures,
                    preparation,
                    bank,
                    request,
                    lookup_disk_bytes,
                    holdings_for_depth,
                    priced_bank,
                )?;
                Ok((a, b))
            }
        },
    }
}

/// A streamed decode's speed holding `held` of each routed layer's experts
/// (its bank's slots and its host tier's), at each depth `request` names:
/// the plan's streamed layers priced by the generic miss model and the one
/// step model ([`StreamedLayers::step_seconds`]) at the request's rows (a
/// row a sequence), their file reads along the model store's read line, on
/// `C` the step's estimate there in each form (`preparation` is the plan's,
/// `draft` the plan, `magnitude_cost_model::step_seconds` of each of its
/// censuses, `PreparedExecutionAssessment::censuses`), `bank`
/// the fit's: the plan's structure and the machine's stored figures alone.
pub fn streamed_estimate(
    costs: &ExecutorCosts,
    figures: &StreamedFigures,
    preparation: &PreparedExecutionAssessment,
    bank: &ExpertBankPlan,
    request: &AssessmentRequest,
    held: magnitude_cost_model::HeldSlots,
) -> Result<Performance, ModelAssessmentError> {
    let [performance] =
        streamed_estimates(costs, figures, preparation, bank, request, 0, |_| Ok(Some([held.clone()])), None)
            .map_err(ModelAssessmentError::Assessment)?;
    Ok(performance)
}

/// The executor's costs as a walk of the stored records found them
/// (`ExecutorCosts::stored`), which a streamed load's measures price on:
/// pending until the job stores the probe, unavailable where they cannot
/// be derived.
pub fn priced_costs(
    walked: Result<StoredCosts, magnitude_executor::assessment::ExecutorCostsError>,
) -> magnitude_executor::assessment::Priced<ExecutorCosts> {
    StoredCosts::priced(walked)
}

/// Assess one package on the setup's selected device.
pub fn assess_model(
    package: &ModelPackagePaths,
    setup: &AssessmentSetup,
    performance_depths: &[u32],
    sequences: u32,
) -> Result<ModelAssessment, ModelAssessmentError> {
    let _scope = SizingScope::enter();
    let prepared = prepare_model_assessment(package, &setup.structure)?;
    finish_model_assessment(&prepared, setup, performance_depths, sequences)
}

/// Prepare one package from its headers on the selected execution
/// configuration: admission (every header refusal at once), then the plan
/// assessed, with its decode demand and each way of holding its experts
/// outlined at its floor: the drafted plan when a drafter is admitted, the
/// target's plan alone otherwise, beside which a bound drafter keeps the
/// target's plan alone at the drafted plan's holding of experts
/// ([`PreparedDrafter`]). Reads only the structure, and nothing of it the
/// measurement records price (its graphs' cost, which finishing applies),
/// so a preparation holds under every measurement of it.
pub fn prepare_model_assessment(
    package: &ModelPackagePaths,
    structure: &AssessmentStructure,
) -> Result<PreparedModelAssessment, ModelAssessmentError> {
    prepare_model_assessment_with(package, HeaderInput::Files, structure)
}

/// [`prepare_model_assessment`] with the package's headers from `headers`,
/// so a host that already read them never has them read again.
pub fn prepare_model_assessment_from(
    package: &ModelPackagePaths,
    headers: &dyn HeaderSource,
    structure: &AssessmentStructure,
) -> Result<PreparedModelAssessment, ModelAssessmentError> {
    prepare_model_assessment_with(package, HeaderInput::Source(headers), structure)
}

fn prepare_model_assessment_with(
    package: &ModelPackagePaths,
    headers: HeaderInput<'_>,
    structure: &AssessmentStructure,
) -> Result<PreparedModelAssessment, ModelAssessmentError> {
    let _planning = seismic::PlanningSession::begin();
    let layout = resident_layout(ExecutionPath::Native, structure.selected.info.backend());
    let source = headers.as_source();
    let draft_prefetch_path = match headers {
        HeaderInput::Files if package.method != ModelMethod::Plain => package.draft.as_deref(),
        _ => None,
    };
    let (vision, projector, context_limit, fingerprint, chat, drafter, execution) =
        if let Some(draft_path) = draft_prefetch_path {
            // Overlap draft header inspection (`PackageHeaders::inspect_component`)
            // with target header admission, chat inspection, fingerprinting, and
            // (for dense models) plain target planning so target work starts
            // immediately instead of idling on draft I/O and populates the
            // target-family layout cache reused by drafted certification (and
            // `TargetAlone` / plain fallback). Routed MoE models skip plain
            // pre-planning because `can_reuse_plain_as_target_alone` requires
            // `expert_bank().is_none()`, so pre-planning would duplicate banked
            // certification before `admit_drafter` can start.
            let (prefetched, target_branch) = pool::join(
                move || prefetch_draft(draft_path, layout),
                || -> Result<PrefetchedTargetBranch, ModelAssessmentError> {
                    let target = match admit_target_headers_timed(package, source, layout)? {
                        TargetHeadersAdmission::Unsupported {
                            unsupported,
                            fingerprint,
                        } => {
                            return Ok(PrefetchedTargetBranch::Unsupported {
                                unsupported,
                                fingerprint,
                            });
                        }
                        TargetHeadersAdmission::Admitted(target) => *target,
                    };
                    let AdmittedTarget {
                        headers: pkg_headers,
                        family,
                        definition,
                        bundle,
                        projector,
                    } = target;
                    let recording = stage_timer::is_recording();
                    if has_routed_experts(&definition) {
                        // Defer chat inspection and fingerprinting until after
                        // `admit_drafter` so they overlap with `plan_package`
                        // instead of serializing cold template probing ahead of
                        // banked MoE planning.
                        return Ok(PrefetchedTargetBranch::Admitted(Box::new(PreplannedTarget {
                            headers: pkg_headers,
                            family,
                            definition,
                            projector,
                            chat: DeferredChat::Pending(bundle),
                            preplanned: None,
                        })));
                    }
                    let target_dir = pkg_headers.target();
                    let (((chat_res, chat_ns), (fingerprint, fp_ns)), (definition, preplanned)) =
                        pool::join(
                            move || inspect_chat_and_fingerprint(bundle, target_dir, recording),
                            || preplan_plain(&pkg_headers, definition, structure),
                        );
                    if recording {
                        stage_timer::record_stage(|t| {
                            t.chat_inspect_ns += chat_ns;
                            t.admit_fingerprint_ns += fp_ns;
                        });
                    }
                    Ok(PrefetchedTargetBranch::Admitted(Box::new(PreplannedTarget {
                        headers: pkg_headers,
                        family,
                        definition,
                        projector,
                        chat: DeferredChat::Done { chat_res, fingerprint },
                        preplanned,
                    })))
                },
            );
            let PreplannedTarget {
                headers: mut pkg_headers,
                family,
                mut definition,
                projector,
                chat,
                preplanned,
            } = match target_branch? {
                PrefetchedTargetBranch::Unsupported {
                    unsupported,
                    fingerprint,
                } => {
                    return Ok(PreparedModelAssessment::Unsupported {
                        unsupported,
                        fingerprint,
                    });
                }
                PrefetchedTargetBranch::Admitted(target) => *target,
            };
            let vision = definition.vision.is_some();
            let _ = u32::try_from(definition.decoder.context_limit)
                .map_err(|_| ModelAssessmentError::ContextLimit(definition.decoder.context_limit))?;
            let mut drafter = stage_timer::time_stage(
                |t, ns| t.admit_drafter_ns += ns,
                || {
                    admit_drafter(
                        package,
                        source,
                        &mut pkg_headers,
                        Some(prefetched),
                        family,
                        &definition,
                        layout,
                    )
                },
            )?;
            let context_limit =
                apply_served_context(&mut definition, &mut drafter, structure.served_context)?;
            let (chat_res, fingerprint, planned_res) = match chat {
                DeferredChat::Done { chat_res, fingerprint } => {
                    let chat = match chat_res {
                        Ok(chat) => chat,
                        Err(error) => {
                            return Ok(PreparedModelAssessment::Unsupported {
                                unsupported: UnsupportedModel::chat_template(error),
                                fingerprint,
                            });
                        }
                    };
                    let planned_res = plan_package(
                        &pkg_headers,
                        Box::new(definition),
                        drafter,
                        structure,
                        preplanned,
                    );
                    (Ok(chat), fingerprint, planned_res)
                }
                DeferredChat::Pending(bundle) => {
                    let recording = stage_timer::is_recording();
                    let target_dir = pkg_headers.target();
                    let (((chat_res, chat_ns), (fingerprint, fp_ns)), planned_res) = pool::join(
                        move || inspect_chat_and_fingerprint(bundle, target_dir, recording),
                        || plan_package(&pkg_headers, Box::new(definition), drafter, structure, preplanned),
                    );
                    if recording {
                        stage_timer::record_stage(|t| {
                            t.chat_inspect_ns += chat_ns;
                            t.admit_fingerprint_ns += fp_ns;
                        });
                    }
                    (chat_res, fingerprint, planned_res)
                }
            };
            let chat = match chat_res {
                Ok(chat) => chat,
                Err(error) => {
                    return Ok(PreparedModelAssessment::Unsupported {
                        unsupported: UnsupportedModel::chat_template(error),
                        fingerprint,
                    });
                }
            };
            let (drafter, execution) = match planned_res? {
                Ok(planned) => planned,
                Err(unsupported) => {
                    return Ok(PreparedModelAssessment::Unsupported {
                        unsupported,
                        fingerprint,
                    });
                }
            };
            (vision, projector, context_limit, fingerprint, chat, drafter, execution)
        } else {
            let target = match admit_target_headers_timed(package, source, layout)? {
                TargetHeadersAdmission::Unsupported {
                    unsupported,
                    fingerprint,
                } => {
                    return Ok(PreparedModelAssessment::Unsupported {
                        unsupported,
                        fingerprint,
                    });
                }
                TargetHeadersAdmission::Admitted(target) => target,
            };
            let vision = target.definition.vision.is_some();
            let projector = target.projector;
            let bundle = target.bundle;
            let mut pkg_headers = target.headers;
            let family = target.family;
            let mut definition = target.definition;
            let _ = u32::try_from(definition.decoder.context_limit)
                .map_err(|_| ModelAssessmentError::ContextLimit(definition.decoder.context_limit))?;
            let mut drafter = stage_timer::time_stage(
                |t, ns| t.admit_drafter_ns += ns,
                || {
                    admit_drafter(
                        package,
                        source,
                        &mut pkg_headers,
                        None,
                        family,
                        &definition,
                        layout,
                    )
                },
            )?;
            let context_limit =
                apply_served_context(&mut definition, &mut drafter, structure.served_context)?;
            let recording = stage_timer::is_recording();
            let target_dir = pkg_headers.target();
            // `bundle.inspect_cached()` and `ModelFingerprint::from_directory` are
            // independent of each other and of execution planning; overlap both with
            // each other and with `plan_package`.
            let (((chat_res, chat_ns), (fingerprint, fp_ns)), planned_res) = pool::join(
                move || inspect_chat_and_fingerprint(bundle, target_dir, recording),
                || plan_package(&pkg_headers, Box::new(definition), drafter, structure, None),
            );
            if recording {
                stage_timer::record_stage(|t| {
                    t.chat_inspect_ns += chat_ns;
                    t.admit_fingerprint_ns += fp_ns;
                });
            }
            let chat = match chat_res {
                Ok(chat) => chat,
                Err(error) => {
                    return Ok(PreparedModelAssessment::Unsupported {
                        unsupported: UnsupportedModel::chat_template(error),
                        fingerprint,
                    });
                }
            };
            let (drafter, execution) = match planned_res? {
                Ok(planned) => planned,
                Err(unsupported) => {
                    return Ok(PreparedModelAssessment::Unsupported {
                        unsupported,
                        fingerprint,
                    });
                }
            };
            (vision, projector, context_limit, fingerprint, chat, drafter, execution)
        };
    Ok(PreparedModelAssessment::Planned {
        facts: Box::new(ModelFacts {
            capabilities: ModelCapabilities {
                vision,
                tools: chat.tools,
                structured_output: chat.structured_output,
                reasoning: ReasoningCapabilities {
                    efforts: chat
                        .reasoning
                        .mappings
                        .into_iter()
                        .map(|mapping| mapping.effort)
                        .collect(),
                    default_effort: chat.reasoning.default_effort,
                },
            },
            template_fingerprint: chat.fingerprint,
            context_limit,
            fingerprint,
            projector,
            drafter,
            mesh: None,
        }),
        execution,
        tiers: match structure.served_context {
            Some(_) => vec![context_limit],
            None => served_contexts(context_limit),
        },
    })
}

enum PrefetchedTargetBranch {
    Unsupported {
        unsupported: UnsupportedModel,
        fingerprint: Option<ModelFingerprint>,
    },
    Admitted(Box<PreplannedTarget>),
}

enum DeferredChat {
    Pending(TemplateBundle),
    Done {
        chat_res: Result<TemplateInspection, String>,
        fingerprint: Option<ModelFingerprint>,
    },
}

struct PreplannedTarget {
    headers: PackageHeaders,
    family: &'static dyn ModelFamily,
    definition: ModelDefinition,
    projector: ProjectorVerdict,
    chat: DeferredChat,
    preplanned: Option<Result<FloorForms<()>, Refusal>>,
}

fn inspect_chat_and_fingerprint(
    bundle: TemplateBundle,
    target_dir: &Directory,
    recording: bool,
) -> (
    (Result<TemplateInspection, String>, u64),
    (Option<ModelFingerprint>, u64),
) {
    pool::join(
        move || {
            let chat_start = recording.then(std::time::Instant::now);
            let chat_res = bundle.inspect_cached();
            let chat_ns = chat_start.map_or(0, |s| {
                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });
            (chat_res, chat_ns)
        },
        move || {
            let fp_start = recording.then(std::time::Instant::now);
            let fp = ModelFingerprint::from_directory(target_dir).ok();
            let fp_ns = fp_start.map_or(0, |s| {
                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
            });
            (fp, fp_ns)
        },
    )
}

/// Whether `definition`'s decoder contains any routed expert sublayer (directly
/// or inside a parallel branch).
fn has_routed_experts(definition: &ModelDefinition) -> bool {
    fn op_is_routed(op: &Operator) -> bool {
        match op {
            Operator::RoutedFfn(_) => true,
            Operator::Parallel(branches) => branches.iter().any(|branch| op_is_routed(&branch.op)),
            _ => false,
        }
    }
    definition
        .decoder
        .sublayers()
        .any(|(_, layer)| op_is_routed(&layer.op))
}

/// Pre-plan the plain target while a separate draft component is being
/// prefetched, returning `definition` with its declared `context_limit`
/// restored alongside the plain target's [`FloorForms`].
fn preplan_plain(
    headers: &PackageHeaders,
    mut definition: ModelDefinition,
    structure: &AssessmentStructure,
) -> (ModelDefinition, Option<Result<FloorForms<()>, Refusal>>) {
    let declared_context_limit = definition.decoder.context_limit;
    if u32::try_from(declared_context_limit).is_err() {
        return (definition, None);
    }
    let served_limit = match crate::host::resolve_served_context(
        structure.served_context,
        declared_context_limit,
    ) {
        Ok(limit) if u32::try_from(limit).is_ok() => limit,
        _ => return (definition, None),
    };
    let environment = Environment {
        policy: &structure.policy,
        service: &structure.service,
        device: structure.device,
        release: structure.release,
    };
    definition.decoder.context_limit = served_limit;
    let mut package = headers.manifest();
    package.draft = None;
    let plain = match environment.plain_with_package_or_return(package, definition) {
        Ok(plain) => plain,
        Err((_error, mut definition)) => {
            definition.decoder.context_limit = declared_context_limit;
            return (definition, None);
        }
    };
    let _scope = SizingScope::enter();
    let outline = |definition: &ModelDefinition, draft: &ExecutionPlanDraft| {
        StructuralCharge::of(definition, draft).map(|charge| (charge, ()))
    };
    let forms = prepare_forms(&plain, &structure.selected, outline, |_| ())
        .map(|(forms, ())| forms);
    let mut definition = plain.definition;
    definition.decoder.context_limit = declared_context_limit;
    (definition, Some(forms))
}

/// Apply `served` context to the target definition and any drafter candidate
/// (which serves the same context as the target), returning the resolved limit.
fn apply_served_context(
    definition: &mut ModelDefinition,
    drafter: &mut DrafterAdmission,
    served: Option<usize>,
) -> Result<u32, ModelAssessmentError> {
    let limit = crate::host::resolve_served_context(served, definition.decoder.context_limit)
        .map_err(|error| ModelAssessmentError::Configuration(error.to_string()))?;
    definition.decoder.context_limit = limit;
    if let DrafterAdmission::Candidate { definition, .. } = drafter {
        definition.decoder.context_limit = limit;
    }
    u32::try_from(limit).map_err(|_| ModelAssessmentError::ContextLimit(limit))
}

/// Finalizes a drafted plan out of line to keep [`plan_package`]'s stack frame
/// below the clippy `large_stack_frames` limit.
#[inline(never)]
fn finish_drafted_plan(
    planned: Box<DraftedPlan>,
    mut preplanned_plain: Option<Result<FloorForms<()>, Refusal>>,
) -> Result<Result<(PreparedDrafter, Box<PreparedExecutionAssessment>), UnsupportedModel>, ModelAssessmentError> {
    let refused = |refusal| match refusal {
        Refusal::Unsupported(unsupported) => Ok(Err(unsupported)),
        Refusal::Failed(error) => Err(error),
    };
    let DraftedPlan {
        method,
        manifest,
        forms,
        demands,
        decode_demand_ns,
        alone,
    } = *planned;
    if stage_timer::is_recording() {
        stage_timer::record_stage(|t| t.decode_demand_ns += decode_demand_ns);
    }
    let (draft, mut structure) = match alone {
        Some(Ok(alone)) => alone,
        Some(Err(refusal)) => return refused(refusal),
        None => {
            let HeldForm { draft, structure, .. } = preplanned_plain
                .take()
                .expect("reused plain target_alone requires preplanned plain forms")
                .ok()
                .expect("reused plain target_alone came from Ok plain forms")
                .into_primary();
            (draft, structure)
        }
    };
    structure.release_target_cache();
    let demands = match demands {
        Ok(demands) => demands,
        Err(AssessmentError::Graph(error)) => return refused(Refusal::of(classify_graph(error))),
        Err(error) => return Err(ModelAssessmentError::Assessment(error)),
    };
    let alone = Box::new(TargetAlone {
        draft,
        structure,
    });
    let execution = PreparedExecutionAssessment::from_demands(
        manifest.definition,
        forms.structures(),
        demands,
    );
    Ok(Ok((PreparedDrafter::Bound { method, alone }, execution)))
}

/// `admitted` planned at its served context, as a load serving it there
/// plans it, each way of holding its experts outlined once
/// ([`prepare_forms`]): the drafted plan when its drafter plans, the
/// target's alone otherwise; or the target's refusal.
fn plan_package(
    headers: &PackageHeaders,
    plain_definition: Box<ModelDefinition>,
    drafter: DrafterAdmission,
    structure: &AssessmentStructure,
    preplanned_plain: Option<Result<FloorForms<()>, Refusal>>,
) -> Result<Result<(PreparedDrafter, Box<PreparedExecutionAssessment>), UnsupportedModel>, ModelAssessmentError> {
    let _scope = SizingScope::enter();
    let environment = Environment {
        policy: &structure.policy,
        service: &structure.service,
        device: structure.device,
        release: structure.release,
    };
    // The target's plan alone is a package's refusal: a drafter's own is
    // the drafter's.
    let refused = |refusal| match refusal {
        Refusal::Unsupported(unsupported) => Ok(Err(unsupported)),
        Refusal::Failed(error) => Err(error),
    };
    let manifest_package = headers.manifest();
    let plain_forms_ref = preplanned_plain.as_ref().and_then(|res| res.as_ref().ok());
    match drafted_plan(
        &environment,
        manifest_package,
        drafter,
        &plain_definition,
        &structure.selected,
        plain_forms_ref,
    ) {
        Ok(planned) => finish_drafted_plan(planned, preplanned_plain),
        Err((verdict, mut package)) => {
            let recording = stage_timer::is_recording();
            let (plain_definition, forms, demands_res, dd_ns) = match preplanned_plain {
                Some(Ok(forms)) => {
                    let start = recording.then(std::time::Instant::now);
                    let demands_res = PreparedExecutionAssessment::compute_decode_demands(
                        &plain_definition,
                        forms.primary(),
                    );
                    let dd_ns = start.map_or(0, |s| {
                        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                    });
                    (plain_definition, forms, demands_res, dd_ns)
                }
                Some(Err(refusal)) => return refused(refusal),
                None => {
                    package.draft = None;
                    let plain = environment
                        .plain_with_package(package, *plain_definition)
                        .map_err(ModelAssessmentError::Configuration)?;
                    let outline = |definition: &ModelDefinition, draft: &ExecutionPlanDraft| {
                        StructuralCharge::of(definition, draft).map(|charge| (charge, ()))
                    };
                    let def_ref = &plain.definition;
                    let (forms, (demands_res, dd_ns)) = match prepare_forms(
                        &plain,
                        &structure.selected,
                        outline,
                        move |primary| {
                            let start = recording.then(std::time::Instant::now);
                            let res = PreparedExecutionAssessment::compute_decode_demands(def_ref, primary);
                            let ns = start.map_or(0, |s| {
                                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                            });
                            (res, ns)
                        },
                    ) {
                        Ok(planned) => planned,
                        Err(refusal) => return refused(refusal),
                    };
                    (Box::new(plain.definition), forms, demands_res, dd_ns)
                }
            };
            if recording {
                stage_timer::record_stage(|t| t.decode_demand_ns += dd_ns);
            }
            let demands = match demands_res {
                Ok(demands) => demands,
                Err(AssessmentError::Graph(error)) => return refused(Refusal::of(classify_graph(error))),
                Err(error) => return Err(ModelAssessmentError::Assessment(error)),
            };
            let execution = PreparedExecutionAssessment::from_demands(
                *plain_definition,
                forms,
                demands,
            );
            Ok(Ok((verdict, execution)))
        }
    }
}

/// Output of [`drafted_plan`], boxed so its manifest and forms stay off
/// [`plan_package`]'s stack frame.
struct DraftedPlan {
    method: SpeculativeMethod,
    manifest: ExecutionManifest,
    forms: FloorForms<Option<UndraftedBounds>>,
    demands: Result<PreparedDemands, AssessmentError>,
    decode_demand_ns: u64,
    /// `None` when the pre-planned plain primary form already equals
    /// `target_alone` and is reused directly.
    alone: Option<Result<(ExecutionPlanDraft, StructuralCharge), Refusal>>,
}

/// Whether `plain`'s primary form already has the exact same target holding,
/// limits, codec, and pass as `drafted.without_drafter(plain_definition)`,
/// so it can be reused directly as `TargetAlone` without certifying undrafted
/// target/readout families.
fn can_reuse_plain_as_target_alone(
    drafted: &ExecutionPlanDraft,
    plain: &ExecutionPlanDraft,
) -> bool {
    drafted.load().expert_bank().is_none()
        && plain.load().expert_bank().is_none()
        && drafted.policy().limits() == plain.policy().limits()
        && drafted.policy().codec() == plain.policy().codec()
        && drafted.load().pass(drafted.policy().limits())
            == plain.load().pass(plain.policy().limits())
}

/// `admitted` drafting with its drafter, planned on `selected` with each
/// way of holding its experts outlined once (reusing any pre-planned plain
/// target-family layout cache, and reusing the pre-planned plain primary form
/// directly as `TargetAlone` when its holding matches), overlapping decode
/// demand and [`target_alone`] with any secondary resident form certification;
/// or the drafter's verdict (returning `package` for the plain fallback)
/// where there is no drafter, or it does not plan.
/// A frame of its own: its manifests are each a whole definition, which
/// [`plan_package`]'s frame would hold beside the target's.
fn drafted_plan(
    environment: &Environment<'_>,
    package: PackageManifest,
    drafter: DrafterAdmission,
    plain_definition: &ModelDefinition,
    selected: &SelectedDevice,
    plain_forms: Option<&FloorForms<()>>,
) -> Result<Box<DraftedPlan>, (PreparedDrafter, PackageManifest)> {
    match drafter {
        DrafterAdmission::None => Err((PreparedDrafter::None, package)),
        DrafterAdmission::Rejected(unsupported) => {
            Err((PreparedDrafter::Rejected(unsupported), package))
        }
        DrafterAdmission::Candidate { definition, method } => {
            let (manifest, method) = match environment.drafted_with_package(package, *definition, method) {
                Ok(resolved) => resolved,
                Err((unsupported, package)) => {
                    return Err((PreparedDrafter::Rejected(unsupported), package));
                }
            };
            let recording = stage_timer::is_recording();
            let def_ref = &manifest.definition;
            let plain_primary = plain_forms.map(FloorForms::primary);
            let plain_cache = plain_primary.and_then(|form| form.structure.target_cache());
            let outline = |definition: &ModelDefinition, draft: &ExecutionPlanDraft| {
                if plain_primary.is_some_and(|plain| can_reuse_plain_as_target_alone(draft, &plain.draft)) {
                    StructuralCharge::of_with_cache(definition, draft, plain_cache.as_ref())
                        .map(|charge| (charge, None))
                } else {
                    StructuralCharge::with_undrafted_with_cache(definition, draft, plain_cache.as_ref())
                        .map(|(charge, undrafted)| (charge, Some(undrafted)))
                }
            };
            match prepare_forms(
                &manifest,
                selected,
                outline,
                move |primary: &HeldForm<Option<UndraftedBounds>>| {
                    match primary.more.as_ref() {
                        Some(undrafted) => {
                            let (demands, alone) = pool::join(
                                move || {
                                    let start = recording.then(std::time::Instant::now);
                                    let res = PreparedExecutionAssessment::compute_decode_demands(def_ref, primary);
                                    let ns = start.map_or(0, |s| {
                                        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                                    });
                                    (res, ns)
                                },
                                || target_alone(plain_definition, selected, &primary.draft, undrafted.clone()),
                            );
                            (demands, Some(alone))
                        }
                        None => {
                            let start = recording.then(std::time::Instant::now);
                            let res = PreparedExecutionAssessment::compute_decode_demands(def_ref, primary);
                            let ns = start.map_or(0, |s| {
                                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                            });
                            ((res, ns), None)
                        }
                    }
                },
            ) {
                Ok((forms, ((demands, decode_demand_ns), alone))) => Ok(Box::new(DraftedPlan {
                    method,
                    manifest,
                    forms,
                    demands,
                    decode_demand_ns,
                    alone,
                })),
                Err(Refusal::Unsupported(unsupported)) => {
                    Err((PreparedDrafter::Rejected(unsupported), manifest.package))
                }
                Err(Refusal::Failed(error)) => Err((
                    PreparedDrafter::Rejected(UnsupportedModel::mismatch(error.to_string())),
                    manifest.package,
                )),
            }
        }
    }
}

/// The target's plan alone (`plain_definition`) at the drafted plan's holding
/// of experts (`ExecutionPlanDraft::without_drafter`), at the drafted plan's
/// primary form (`FloorForms::primary`), and its charge's structure: its
/// target and vision families are the drafted plan's without its drafter's
/// writes, outlined with it (`StructuralCharge::with_undrafted`); every other
/// term is the target's own, from its headers.
fn target_alone(
    plain_definition: &ModelDefinition,
    selected: &SelectedDevice,
    drafted_primary: &ExecutionPlanDraft,
    undrafted: UndraftedBounds,
) -> Result<(ExecutionPlanDraft, StructuralCharge), Refusal> {
    let draft = drafted_primary
        .without_drafter(plain_definition)
        .map_err(|error| Refusal::of(classify_plan_on(error, &selected.reading.topology, &selected.info)))?;
    let structure = StructuralCharge::undrafted(plain_definition, &draft, undrafted).map_err(|error| match error {
        AssessmentError::Graph(error) => Refusal::of(classify_graph(error)),
        error => Refusal::Failed(ModelAssessmentError::Assessment(error)),
    })?;
    Ok((draft, structure))
}

/// The native kernels a load of one package prepares on a backend, or why
/// the engine cannot execute the package there: the classification
/// assessment makes. A declared drafter the engine rejects makes the
/// package's inventory unsupported, since the load it describes drafts.
pub enum KernelInventory {
    Unsupported(UnsupportedModel),
    Requests(Vec<seismic::KernelRequest>),
}

/// The native kernels a load of `package` under `policy` prepares on
/// `backend`, derived from its headers without a device.
pub fn kernel_inventory(
    package: &ModelPackagePaths,
    policy: &ModelPolicy,
    service: &ServiceLimits,
    backend: seismic::BackendName,
) -> Result<KernelInventory, ModelAssessmentError> {
    let layout = resident_layout(ExecutionPath::Native, backend);
    let admitted = match admit(package, HeaderInput::Files, layout)? {
        Admission::Unsupported(unsupported) => {
            return Ok(KernelInventory::Unsupported(unsupported));
        }
        Admission::Admitted(admitted) => admitted,
    };
    let environment = Environment {
        policy,
        service,
        device: DeviceRequest::Backend(backend),
        release: ReleaseRate::of_machine(None),
    };
    let plain = environment
        .plain(&admitted, admitted.definition.clone())
        .map_err(ModelAssessmentError::Configuration)?;
    let requests = match inventory(&plain, backend)? {
        Ok(requests) => requests,
        Err(unsupported) => return Ok(KernelInventory::Unsupported(unsupported)),
    };
    let drafted = match &admitted.drafter {
        DrafterAdmission::None => return Ok(KernelInventory::Requests(requests)),
        DrafterAdmission::Rejected(unsupported) => Err(unsupported.clone()),
        DrafterAdmission::Candidate { definition, method } => environment
            .drafted(&admitted, definition, *method)
            .and_then(|(manifest, _)| {
                inventory(&manifest, backend)
                    .unwrap_or_else(|error| Err(UnsupportedModel::mismatch(error.to_string())))
            }),
    };
    Ok(match drafted {
        Ok(requests) => KernelInventory::Requests(requests),
        Err(unsupported) => KernelInventory::Unsupported(drafter_refusal(unsupported)),
    })
}

/// The kernels `manifest`'s load prepares on `backend`, or the planner's or
/// a kernel domain's refusal.
fn inventory(
    manifest: &ExecutionManifest,
    backend: seismic::BackendName,
) -> Result<Result<Vec<seismic::KernelRequest>, UnsupportedModel>, ModelAssessmentError> {
    let refused = |outcome: PlanOutcome| match outcome {
        PlanOutcome::Unsupported(unsupported) => Ok(Err(unsupported)),
        PlanOutcome::InsufficientMemory { store, memory } => {
            Err(ModelAssessmentError::Planning(format!("{store}: {memory}")))
        }
        PlanOutcome::WeightBound(error) => Err(ModelAssessmentError::WeightBound(error)),
        PlanOutcome::PricesPending(_) | PlanOutcome::PricesUnavailable(_) => {
            unreachable!("assessment plans without banking")
        }
        PlanOutcome::Internal(reason) => Err(ModelAssessmentError::Planning(reason)),
    };
    let plan = match plan_backend(manifest, backend) {
        Ok(plan) => plan,
        Err(ExecutionPlanningError::Plan(error)) => return refused(classify_plan(error, backend)),
        Err(error) => return Err(ModelAssessmentError::Planning(error.to_string())),
    };
    match magnitude_executor::kernel_inventory(&manifest.definition, &plan) {
        Ok(requests) => Ok(Ok(requests)),
        Err(error) => refused(classify_catalog(error)),
    }
}

/// A rejected drafter, reported as a package refusal.
fn drafter_refusal(unsupported: UnsupportedModel) -> UnsupportedModel {
    UnsupportedModel::new(
        unsupported.reasons,
        format!("the drafter is rejected: {}", unsupported.detail),
    )
}

/// Why a manifest has no plan here: the material is refused on this
/// execution path, or the engine itself failed.
enum Refusal {
    Unsupported(UnsupportedModel),
    Failed(ModelAssessmentError),
}

impl Refusal {
    /// A planner's or kernel domain's outcome as a refusal.
    fn of(outcome: PlanOutcome) -> Self {
        match outcome {
            PlanOutcome::Unsupported(unsupported) => Self::Unsupported(unsupported),
            PlanOutcome::InsufficientMemory { store, memory } => {
                Self::Failed(ModelAssessmentError::Planning(format!("{store}: {memory}")))
            }
            PlanOutcome::WeightBound(error) => Self::Failed(ModelAssessmentError::WeightBound(error)),
            PlanOutcome::PricesPending(_) | PlanOutcome::PricesUnavailable(_) => {
            unreachable!("assessment plans without banking")
        }
            PlanOutcome::Internal(reason) => Self::Failed(ModelAssessmentError::Planning(reason)),
        }
    }
}

/// `manifest` planned on the selected device, each way of holding its
/// experts outlined once by `structure` (`ExecutionPlanDraft::floor_forms_with_primary`),
/// running `after_primary` against the primary form as soon as it is ready
/// (overlapping with any secondary resident form certification).
/// Planner refusals and kernel domains classify exactly as a load's do.
fn prepare_forms<T: Sync, U: Send>(
    manifest: &ExecutionManifest,
    selected: &SelectedDevice,
    structure: impl Fn(&ModelDefinition, &ExecutionPlanDraft) -> Result<(StructuralCharge, T), AssessmentError>,
    after_primary: impl FnOnce(&HeldForm<T>) -> U + Send,
) -> Result<(FloorForms<T>, U), Refusal> {
    let resident = stage_timer::time_stage(|t, ns| t.plan_resident_ns += ns, || plan_resident(manifest, selected))
        .map_err(|error| planning_refusal(error, selected))?;
    resident
        .floor_forms_with_primary(
            &manifest.definition,
            manifest.model.weight_bound,
            |draft| structure(&manifest.definition, draft).map_err(FormError::Assessment),
            after_primary,
        )
        .map_err(|error| match error {
            FormError::Plan(error) => Refusal::of(classify_plan_on(error, &selected.reading.topology, &selected.info)),
            FormError::Assessment(AssessmentError::Graph(error)) => Refusal::of(classify_graph(error)),
            FormError::Assessment(error) => Refusal::Failed(ModelAssessmentError::Assessment(error)),
        })
}

/// Why a form of a plan has no outline: its planning's refusal, or its
/// charge's.
enum FormError {
    Plan(magnitude_executor::PlanError),
    Assessment(AssessmentError),
}

impl From<magnitude_executor::PlanError> for FormError {
    fn from(error: magnitude_executor::PlanError) -> Self {
        Self::Plan(error)
    }
}

/// A planning failure as a refusal: the planner's refusal classified as a
/// load's, any other the engine's.
fn planning_refusal(error: ExecutionPlanningError, selected: &SelectedDevice) -> Refusal {
    match error {
        ExecutionPlanningError::Plan(error) => {
            Refusal::of(classify_plan_on(error, &selected.reading.topology, &selected.info))
        }
        error => Refusal::Failed(ModelAssessmentError::Planning(error.to_string())),
    }
}

/// The serving configuration manifests are resolved under.
struct Environment<'a> {
    policy: &'a ModelPolicy,
    service: &'a ServiceLimits,
    device: DeviceRequest,
    release: ReleaseRate,
}

impl Environment<'_> {
    /// The target served alone: plain generation, without the drafter's
    /// component.
    fn plain(&self, admitted: &AdmittedPackage, definition: ModelDefinition) -> Result<ExecutionManifest, String> {
        let package = PackageManifest {
            draft: None,
            ..admitted.headers.manifest()
        };
        self.plain_with_package(package, definition)
    }

    fn plain_with_package(
        &self,
        package: PackageManifest,
        definition: ModelDefinition,
    ) -> Result<ExecutionManifest, String> {
        self.plain_with_package_or_return(package, definition)
            .map_err(|(error, _)| error)
    }

    fn plain_with_package_or_return(
        &self,
        package: PackageManifest,
        definition: ModelDefinition,
    ) -> Result<ExecutionManifest, (String, ModelDefinition)> {
        let policy = ModelPolicy {
            method: ModelMethod::Plain,
            draft_policy: None,
            mtp_proposals: None,
            ..self.policy.clone()
        };
        let model = match policy.resolve(&definition) {
            Ok(model) => model,
            Err(error) => return Err((error, definition)),
        };
        if let Err(error) = self.service.validate() {
            return Err((error, definition));
        }
        if package.identity != definition.artifact_identity {
            return Err((
                "package manifest and model definition identities differ".to_owned(),
                definition,
            ));
        }
        match self.manifest(package, definition, model) {
            Ok(manifest) => Ok(manifest),
            Err(_) => unreachable!("validated policy, service, and identity construct a manifest"),
        }
    }

    /// The target with its admitted drafter, under the method that drafts
    /// with it, and that method.
    fn drafted(
        &self,
        admitted: &AdmittedPackage,
        definition: &ModelDefinition,
        method: ModelMethod,
    ) -> Result<(ExecutionManifest, SpeculativeMethod), UnsupportedModel> {
        self.drafted_with_package(admitted.headers.manifest(), definition.clone(), method)
            .map_err(|(unsupported, _)| unsupported)
    }

    fn drafted_with_package(
        &self,
        package: PackageManifest,
        definition: ModelDefinition,
        method: ModelMethod,
    ) -> Result<(ExecutionManifest, SpeculativeMethod), (UnsupportedModel, PackageManifest)> {
        let policy = ModelPolicy {
            method,
            ..self.policy.clone()
        };
        let model = match policy.resolve(&definition) {
            Ok(model) => model,
            Err(error) => return Err((UnsupportedModel::mismatch(error), package)),
        };
        let method = match model.method {
            ResolvedMethod::Mtp { .. } => SpeculativeMethod::Mtp,
            ResolvedMethod::DFlash { .. } => {
                match definition
                    .draft
                    .as_ref()
                    .map(|draft| draft.method.variant())
                {
                    Some(DraftVariant::DSpark) => SpeculativeMethod::DSpark,
                    Some(DraftVariant::DFlash2) => SpeculativeMethod::DFlash2,
                    Some(DraftVariant::LiLiCorr) => SpeculativeMethod::LiLiCorr,
                    Some(DraftVariant::DFlash) | None => SpeculativeMethod::DFlash,
                }
            }
            ResolvedMethod::Plain => {
                return Err((
                    UnsupportedModel::mismatch("the drafter resolves to plain generation"),
                    package,
                ));
            }
        };
        if let Err(error) = self.service.validate() {
            return Err((UnsupportedModel::mismatch(error), package));
        }
        if package.identity != definition.artifact_identity {
            return Err((
                UnsupportedModel::mismatch("package manifest and model definition identities differ"),
                package,
            ));
        }
        match self.manifest(package, definition, model) {
            Ok(manifest) => Ok((manifest, method)),
            Err(_) => unreachable!("validated policy, service, and identity construct a manifest"),
        }
    }

    fn manifest(
        &self,
        package: PackageManifest,
        definition: ModelDefinition,
        model: crate::options::ResolvedModelPolicy,
    ) -> Result<ExecutionManifest, String> {
        ExecutionManifest::new(
            package,
            definition,
            model,
            self.service.clone(),
            ExecutionPath::Native,
            self.device,
            None,
            None,
            self.release,
        )
    }
}

enum Admission {
    Unsupported(UnsupportedModel),
    Admitted(Box<AdmittedPackage>),
}

/// A target the engine admits from its headers, with what its drafter's
/// headers decided.
struct AdmittedPackage {
    headers: PackageHeaders,
    definition: ModelDefinition,
    drafter: DrafterAdmission,
}

enum TargetAdmission {
    Unsupported {
        unsupported: UnsupportedModel,
        fingerprint: Option<ModelFingerprint>,
    },
    Admitted {
        target: Box<AdmittedTarget>,
        prefetched: Option<PrefetchedDraft>,
    },
}

enum TargetHeadersAdmission {
    Unsupported {
        unsupported: UnsupportedModel,
        fingerprint: Option<ModelFingerprint>,
    },
    Admitted(Box<AdmittedTarget>),
}

/// A target header admitted before chat template inspection, target
/// fingerprinting and drafter admission so callers can overlap
/// `bundle.inspect_cached()` and `ModelFingerprint::from_directory` with
/// execution planning.
struct AdmittedTarget {
    headers: PackageHeaders,
    family: &'static dyn ModelFamily,
    definition: ModelDefinition,
    bundle: TemplateBundle,
    projector: ProjectorVerdict,
}

/// What a drafter's headers decide: nothing to draft with, a definition
/// with the drafter bound and the method that drafts with it, or why it
/// cannot draft.
enum DrafterAdmission {
    None,
    Candidate {
        definition: Box<ModelDefinition>,
        method: ModelMethod,
    },
    Rejected(UnsupportedModel),
}

/// The verdict an artifact error is: weight types the parser doesn't know are unsupported weight
/// types, and a header that is truncated or not a valid GGUF container is unreadable. Any other
/// error (a source that couldn't be read) is no verdict.
fn artifact_refusal(error: &magnitude_artifacts::Error) -> Option<UnsupportedModel> {
    if let Some(types) = error.unknown_weight_types() {
        return Some(UnsupportedModel::reason(
            UnsupportedReason::WeightTypes { types },
            error.to_string(),
        ));
    }
    error
        .unreadable()
        .then(|| UnsupportedModel::unreadable(error.to_string()))
}

/// Where `admit` reads GGUF headers: directly from files (allowing draft
/// header inspection to overlap with target header inspection on the
/// assessment pool), or from a caller-provided [`HeaderSource`].
#[derive(Clone, Copy)]
enum HeaderInput<'a> {
    Files,
    Source(&'a dyn HeaderSource),
}

impl<'a> HeaderInput<'a> {
    fn as_source(&self) -> &dyn HeaderSource {
        match self {
            Self::Files => &FileHeaders,
            Self::Source(source) => *source,
        }
    }
}

type PrefetchedDraft = Result<
    (Directory, Vec<magnitude_artifacts::ComponentFile>, Option<UnsupportedModel>),
    magnitude_artifacts::Error,
>;

/// Admit `package` from its headers: the target's weight encodings, family
/// interpretation, tokenizer and chat templates are independent checks,
/// and every refusal among them is reported together. An admitted target's
/// drafter is admitted the same way, against the target's definition.
fn admit(
    package: &ModelPackagePaths,
    input: HeaderInput<'_>,
    layout: Layout,
) -> Result<Admission, ModelAssessmentError> {
    let (mut target, prefetched) = match admit_target(package, input, layout)? {
        TargetAdmission::Unsupported { unsupported, .. } => {
            return Ok(Admission::Unsupported(unsupported));
        }
        TargetAdmission::Admitted { target, prefetched } => (target, prefetched),
    };
    if let Err(error) = stage_timer::time_stage(
        |t, ns| t.chat_inspect_ns += ns,
        || target.bundle.inspect_cached(),
    ) {
        return Ok(Admission::Unsupported(UnsupportedModel::chat_template(
            error,
        )));
    }
    let _ = u32::try_from(target.definition.decoder.context_limit)
        .map_err(|_| ModelAssessmentError::ContextLimit(target.definition.decoder.context_limit))?;
    let drafter = stage_timer::time_stage(|t, ns| t.admit_drafter_ns += ns, || {
        admit_drafter(
            package,
            input.as_source(),
            &mut target.headers,
            prefetched,
            target.family,
            &target.definition,
            layout,
        )
    })?;
    Ok(Admission::Admitted(Box::new(AdmittedPackage {
        headers: target.headers,
        definition: target.definition,
        drafter,
    })))
}

fn prefetch_draft(path: &Path, layout: Layout) -> PrefetchedDraft {
    let (directory, files) = PackageHeaders::inspect_component(path)?;
    let weight_refusal = unsupported_weights(&directory.tensors, Residency::Packed, layout);
    Ok((directory, files, weight_refusal))
}

fn admit_target_headers_timed(
    package: &ModelPackagePaths,
    source: &dyn HeaderSource,
    layout: Layout,
) -> Result<TargetHeadersAdmission, ModelAssessmentError> {
    let recording = stage_timer::is_recording();
    let start = recording.then(std::time::Instant::now);
    let before_sub = if recording {
        let mut sub = 0u64;
        stage_timer::record_stage(|t| sub = t.header_open_ns + t.chat_inspect_ns);
        sub
    } else {
        0
    };
    let target_res = admit_target_headers(package, source, layout);
    if let Some(start) = start {
        let total = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        stage_timer::record_stage(|t| {
            let sub = (t.header_open_ns + t.chat_inspect_ns).saturating_sub(before_sub);
            t.admit_other_ns += total.saturating_sub(sub);
        });
    }
    target_res
}

/// Admit `package`'s target headers while prefetching its separate draft
/// component (if any) concurrently. When target headers have no refusals,
/// returns the parsed [`TemplateBundle`] uninspected and defers target
/// fingerprinting so callers can overlap `bundle.inspect_cached()` and
/// `ModelFingerprint::from_directory` with execution planning; when target
/// headers already have refusals, runs both immediately to preserve the
/// exact refusal union and unsupported fingerprint.
fn admit_target(
    package: &ModelPackagePaths,
    input: HeaderInput<'_>,
    layout: Layout,
) -> Result<TargetAdmission, ModelAssessmentError> {
    let source = input.as_source();
    let draft_prefetch_path = match input {
        HeaderInput::Files if package.method != ModelMethod::Plain => package.draft.as_deref(),
        _ => None,
    };
    let (prefetched, target_res) = if let Some(path) = draft_prefetch_path {
        let (prefetched, target_res) = pool::join(
            move || prefetch_draft(path, layout),
            || admit_target_headers_timed(package, source, layout),
        );
        (Some(prefetched), target_res)
    } else {
        (None, admit_target_headers_timed(package, source, layout))
    };
    match target_res? {
        TargetHeadersAdmission::Unsupported {
            unsupported,
            fingerprint,
        } => Ok(TargetAdmission::Unsupported {
            unsupported,
            fingerprint,
        }),
        TargetHeadersAdmission::Admitted(target) => Ok(TargetAdmission::Admitted {
            target,
            prefetched,
        }),
    }
}

fn admit_target_headers(
    package: &ModelPackagePaths,
    source: &dyn HeaderSource,
    layout: Layout,
) -> Result<TargetHeadersAdmission, ModelAssessmentError> {
    let headers = match stage_timer::time_stage(|t, ns| t.header_open_ns += ns, || {
        PackageHeaders::open_shards_from(&package.target_shards, package.projector.as_deref(), source)
    }) {
        Ok(headers) => headers,
        Err(error) => match artifact_refusal(&error) {
            Some(unsupported) => {
                return Ok(TargetHeadersAdmission::Unsupported {
                    unsupported,
                    fingerprint: None,
                });
            }
            None => return Err(ModelAssessmentError::Artifact(error)),
        },
    };
    let target_name = package.target().display().to_string();
    let (mut refusals, header_bundle) = {
        let target = headers.target();
        let projector_dir = headers.projector();
        let identity = headers.identity();
        let recording = stage_timer::is_recording();
        let (((weight_refusal, uw_ns), (tokenizer, vocabulary, bundle, tv_ns, gt_ns)), interpreted) =
            pool::join(
                || {
                    pool::join(
                        || {
                            let start = recording.then(std::time::Instant::now);
                            let res = unsupported_weights(&target.tensors, Residency::Packed, layout);
                            let ns = start.map_or(0, |s| {
                                u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                            });
                            (res, ns)
                        },
                        || parse_tokenizer_and_templates(target, &target_name, recording),
                    )
                },
                || {
                    stage_timer::time_stage(|t, ns| t.admit_interpret_target_ns += ns, || {
                        crate::families::recognize(target).and_then(|family| {
                            interpret_target(family, target, projector_dir, identity)
                                .map(|interpreted| (family, interpreted))
                        })
                    })
                },
            );
        if recording {
            stage_timer::record_stage(|t| {
                t.admit_unsupported_weights_ns += uw_ns;
                t.admit_tokenizer_vocab_ns += tv_ns;
                t.admit_gguf_templates_ns += gt_ns;
            });
        }
        let mut refusals = Vec::new();
        refusals.extend(weight_refusal);
        let header_bundle = assemble_header_bundle(interpreted, tokenizer, vocabulary, bundle);
        // A bound projector loads its weights; one that does not bind loads none.
        if let (HeaderBundle::Ready { interpreted, .. }, Some(projector)) =
            (&header_bundle, projector_dir)
        {
            if interpreted.projector_unavailable.is_none() {
                refusals.extend(stage_timer::time_stage(
                    |t, ns| t.admit_unsupported_weights_ns += ns,
                    || {
                        unsupported_weights(
                            &projector.tensors,
                            Residency::Projector,
                            layout,
                        )
                    },
                ));
            }
        }
        (refusals, header_bundle)
    };
    let finalize_refused = |mut refusals: Vec<UnsupportedModel>, bundle: Option<TemplateBundle>| {
        let target_dir = headers.target();
        let fingerprint = if let Some(bundle) = bundle {
            let recording = stage_timer::is_recording();
            let ((chat_res, chat_ns), (fp, fp_ns)) = pool::join(
                move || {
                    let chat_start = recording.then(std::time::Instant::now);
                    let chat_res = bundle.inspect_cached();
                    let chat_ns = chat_start.map_or(0, |s| {
                        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                    });
                    (chat_res, chat_ns)
                },
                || {
                    let fp_start = recording.then(std::time::Instant::now);
                    let fp = ModelFingerprint::from_directory(target_dir).ok();
                    let fp_ns = fp_start.map_or(0, |s| {
                        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
                    });
                    (fp, fp_ns)
                },
            );
            if recording {
                stage_timer::record_stage(|t| {
                    t.chat_inspect_ns += chat_ns;
                    t.admit_fingerprint_ns += fp_ns;
                });
            }
            if let Err(error) = chat_res {
                refusals.push(UnsupportedModel::chat_template(error));
            }
            fp
        } else {
            stage_timer::time_stage(
                |t, ns| t.admit_fingerprint_ns += ns,
                || ModelFingerprint::from_directory(target_dir).ok(),
            )
        };
        TargetHeadersAdmission::Unsupported {
            unsupported: UnsupportedModel::union(refusals)
                .expect("a refused admission has a refusal"),
            fingerprint,
        }
    };
    let (
        family,
        InterpretedTarget {
            definition,
            projector_unavailable,
        },
        bundle,
    ) = match header_bundle {
        HeaderBundle::Ready {
            family,
            interpreted,
            bundle,
        } if refusals.is_empty() => (family, interpreted, bundle),
        HeaderBundle::Ready { bundle, .. } => {
            return Ok(finalize_refused(refusals, Some(bundle)));
        }
        HeaderBundle::Refused {
            refusals: header_refusals,
            bundle,
        } => {
            refusals.extend(header_refusals);
            return Ok(finalize_refused(refusals, bundle));
        }
    };
    let projector = match (headers.projector(), projector_unavailable) {
        (_, Some(unsupported)) => ProjectorVerdict::Rejected(unsupported),
        (Some(_), None) => ProjectorVerdict::Bound,
        (None, None) => ProjectorVerdict::None,
    };
    Ok(TargetHeadersAdmission::Admitted(Box::new(AdmittedTarget {
        headers,
        family,
        definition,
        bundle,
        projector,
    })))
}

/// Result of interpreting a target header before [`TemplateBundle::inspect_cached`].
enum HeaderBundle {
    Ready {
        family: &'static dyn ModelFamily,
        interpreted: InterpretedTarget,
        bundle: TemplateBundle,
    },
    Refused {
        refusals: Vec<UnsupportedModel>,
        bundle: Option<TemplateBundle>,
    },
}

/// Parse a target header's tokenizer payload, vocabulary size, and chat template
/// bundle, timing each step when `recording` is enabled.
fn parse_tokenizer_and_templates(
    target: &Directory,
    name: &str,
    recording: bool,
) -> (
    TokenizerPayload,
    Result<usize, UnsupportedModel>,
    Result<TemplateBundle, UnsupportedModel>,
    u64,
    u64,
) {
    let tv_start = recording.then(std::time::Instant::now);
    let tokenizer = TokenizerPayload::from_directory(target);
    // Support and vocabulary are header facts; a load builds the tokenizer.
    let vocabulary = gguf_tokenizer_vocabulary(&tokenizer).map_err(UnsupportedModel::from);
    let tv_ns = tv_start.map_or(0, |s| {
        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
    });
    let gt_start = recording.then(std::time::Instant::now);
    let bundle = TemplatePayload::from_directory(target, name)
        .map_err(|error| error.to_string())
        .and_then(|templates| gguf_templates(&templates, &tokenizer))
        .map_err(UnsupportedModel::chat_template);
    let gt_ns = gt_start.map_or(0, |s| {
        u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX)
    });
    (tokenizer, vocabulary, bundle, tv_ns, gt_ns)
}

/// Assemble a [`HeaderBundle`] from the independent family interpretation,
/// tokenizer vocabulary check, and parsed template bundle.
fn assemble_header_bundle(
    interpreted: Result<(&'static dyn ModelFamily, InterpretedTarget), UnsupportedModel>,
    tokenizer: TokenizerPayload,
    vocabulary: Result<usize, UnsupportedModel>,
    bundle: Result<TemplateBundle, UnsupportedModel>,
) -> HeaderBundle {
    let mut refusals = Vec::new();
    if let (Ok((_, interpreted)), Ok(vocabulary)) = (&interpreted, &vocabulary) {
        if u64::try_from(*vocabulary).ok() != Some(interpreted.definition.decoder.active_vocabulary()) {
            refusals.push(vocabulary_mismatch(&tokenizer));
        }
    }
    match (interpreted, vocabulary, bundle) {
        (Ok((family, interpreted)), Ok(_), Ok(bundle)) if refusals.is_empty() => {
            HeaderBundle::Ready {
                family,
                interpreted,
                bundle,
            }
        }
        (interpreted, vocabulary, bundle) => {
            refusals.extend(interpreted.err());
            refusals.extend(vocabulary.err());
            let bundle = match bundle {
                Ok(bundle) => Some(bundle),
                Err(error) => {
                    refusals.push(error);
                    None
                }
            };
            HeaderBundle::Refused { refusals, bundle }
        }
    }
}

/// A target header's interpretation up to template bundle parsing: its family's
/// definition with its projector bound when the family binds it
/// ([`interpret_target`]), the tokenizer it declares (checked against the
/// definition's vocabulary) and its parsed [`TemplateBundle`].
fn interpret_header_bundle(
    target: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
    name: &str,
) -> HeaderBundle {
    let interpreted = stage_timer::time_stage(|t, ns| t.admit_interpret_target_ns += ns, || {
        crate::families::recognize(target).and_then(|family| {
            interpret_target(family, target, projector, identity)
                .map(|interpreted| (family, interpreted))
        })
    });
    let recording = stage_timer::is_recording();
    let (tokenizer, vocabulary, bundle, tv_ns, gt_ns) =
        parse_tokenizer_and_templates(target, name, recording);
    if recording {
        stage_timer::record_stage(|t| {
            t.admit_tokenizer_vocab_ns += tv_ns;
            t.admit_gguf_templates_ns += gt_ns;
        });
    }
    assemble_header_bundle(interpreted, tokenizer, vocabulary, bundle)
}

/// A target header's interpretation: its family's definition with its
/// projector bound when the family binds it ([`interpret_target`]), the
/// tokenizer it declares (checked against the definition's vocabulary) and
/// its chat templates, as independent checks whose refusals are reported
/// together. It never reads weight encodings, a drafter or a device.
fn interpret_header(
    target: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
    name: &str,
) -> Result<(&'static dyn ModelFamily, InterpretedTarget, TemplateInspection), Vec<UnsupportedModel>>
{
    match interpret_header_bundle(target, projector, identity, name) {
        HeaderBundle::Ready {
            family,
            interpreted,
            bundle,
        } => {
            let chat = stage_timer::time_stage(
                |t, ns| t.chat_inspect_ns += ns,
                || bundle.inspect_cached(),
            )
            .map_err(UnsupportedModel::chat_template);
            match chat {
                Ok(chat) => Ok((family, interpreted, chat)),
                Err(error) => Err(vec![error]),
            }
        }
        HeaderBundle::Refused {
            mut refusals,
            bundle,
        } => {
            if let Some(bundle) = bundle {
                if let Err(error) = stage_timer::time_stage(
                    |t, ns| t.chat_inspect_ns += ns,
                    || bundle.inspect_cached(),
                ) {
                    refusals.push(UnsupportedModel::chat_template(error));
                }
            }
            Err(refusals)
        }
    }
}

/// How much of a GGUF header a judgment has: all of it through its tensor
/// directory, or only its leading metadata entries (a prefix that ends
/// before the tokenizer's arrays, say).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderExtent {
    Whole,
    Leading,
}

/// Why no file with `target`'s header can run, whatever its weight types
/// and wherever it runs: the refusals of the header interpretation an
/// assessment admits a target by, without its weight encodings, a projector,
/// a drafter or a device. With the `Whole` header that is the family's
/// interpretation, the tokenizer and the chat templates. With `Leading`
/// metadata only, it is what those entries settle by themselves: the
/// architecture and the tokenizer scheme and flags they declare. Entries a
/// prefix doesn't reach refuse nothing, so it never refuses what the whole
/// header would admit. `None` when nothing is refused.
pub fn header_refusal(target: &Directory, extent: HeaderExtent) -> Option<UnsupportedModel> {
    let refusals = match extent {
        HeaderExtent::Whole => {
            let identity = PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            };
            interpret_header(target, None, identity, "header").err()?
        }
        HeaderExtent::Leading => {
            let tokenizer = match gguf_tokenizer_vocabulary(&TokenizerPayload::from_directory(target)) {
                Err(error @ TokenizerError::Unsupported(_)) => Some(UnsupportedModel::from(error)),
                Ok(_) | Err(TokenizerError::Invalid(_)) => None,
            };
            crate::families::recognize(target)
                .err()
                .into_iter()
                .chain(tokenizer)
                .collect()
        }
    };
    UnsupportedModel::union(refusals)
}

/// The package's drafter: its separate draft bound against the target
/// definition (its weight encodings and binding checked together), or the
/// target's own draft head. A plain package drafts with nothing; a method
/// that needs a drafter the package does not have is rejected.
fn admit_drafter(
    package: &ModelPackagePaths,
    source: &dyn HeaderSource,
    headers: &mut PackageHeaders,
    prefetched: Option<PrefetchedDraft>,
    family: &dyn ModelFamily,
    definition: &ModelDefinition,
    layout: Layout,
) -> Result<DrafterAdmission, ModelAssessmentError> {
    let rejected =
        |detail: &str| Ok(DrafterAdmission::Rejected(UnsupportedModel::mismatch(detail)));
    let Some(path) = &package.draft else {
        return match package.method {
            ModelMethod::Plain => Ok(DrafterAdmission::None),
            ModelMethod::Auto | ModelMethod::Mtp if definition.head.is_some() => {
                Ok(DrafterAdmission::Candidate {
                    definition: Box::new(definition.clone()),
                    method: ModelMethod::Mtp,
                })
            }
            ModelMethod::Auto => Ok(DrafterAdmission::None),
            ModelMethod::Mtp => rejected("MTP was requested but the target has no draft head"),
            ModelMethod::DFlash
            | ModelMethod::DSpark
            | ModelMethod::DFlash2
            | ModelMethod::LiLiCorr => {
                rejected("a separate-draft method was requested but the package has no draft")
            }
        };
    };
    if package.method == ModelMethod::Plain {
        return Ok(DrafterAdmission::None);
    }
    let weight_refusal = match prefetched {
        Some(Ok((directory, files, weight_refusal))) => {
            match headers.add_preopened_draft(path, directory, files) {
                Ok(()) => weight_refusal,
                Err(error) => match artifact_refusal(&error) {
                    Some(unsupported) => return Ok(DrafterAdmission::Rejected(unsupported)),
                    None => return Err(ModelAssessmentError::Artifact(error)),
                },
            }
        }
        Some(Err(error)) => match artifact_refusal(&error) {
            Some(unsupported) => return Ok(DrafterAdmission::Rejected(unsupported)),
            None => return Err(ModelAssessmentError::Artifact(error)),
        },
        None => {
            match headers.add_draft_from(path, source) {
                Ok(()) => {}
                Err(error) => match artifact_refusal(&error) {
                    Some(unsupported) => return Ok(DrafterAdmission::Rejected(unsupported)),
                    None => return Err(ModelAssessmentError::Artifact(error)),
                },
            }
            let draft = headers.draft().expect("the draft component was just added");
            unsupported_weights(&draft.tensors, Residency::Packed, layout)
        }
    };
    let draft = headers.draft().expect("the draft component was just added");
    let mut refusals = Vec::new();
    refusals.extend(weight_refusal);
    let bound = bind_draft(family, definition.clone(), Some(draft));
    refusals.extend(bound.draft_unavailable.map(|reason| reason.unsupported()));
    if let Some(unsupported) = UnsupportedModel::union(refusals) {
        return Ok(DrafterAdmission::Rejected(unsupported));
    }
    // An unspecified method drafts with whatever the draft bound as: a
    // separate block drafter, or a draft head.
    let method = match package.method {
        ModelMethod::Auto if bound.definition.draft.is_none() => ModelMethod::Mtp,
        method => method,
    };
    Ok(DrafterAdmission::Candidate {
        definition: Box::new(bound.definition),
        method,
    })
}

/// How a stored component's tensors are held: packed in the backend's resident
/// layout (`Packed`), or a projector component (`Projector`) whose quantized
/// linear matrices stay packed when admitted and whose remaining roles
/// dequantize on the host into a dense form.
#[derive(Clone, Copy)]
enum Residency {
    Packed,
    Projector,
}

/// Every tensor of a component (`tensors`) whose stored encoding has no
/// import here, counted per GGML type: the same classification weight
/// planning applies ([`stored_weights`], each weight with its scales and
/// a grid companion with its weight, then [`scaled_source_element`] and,
/// for a packed one, [`held_storage`] in `layout`), so a
/// type added to them is admitted here with no other change.
fn unsupported_weights(
    tensors: &[TensorDescriptor],
    residency: Residency,
    layout: Layout,
) -> Option<UnsupportedModel> {
    let mut counts = BTreeMap::<&'static str, u32>::new();
    for (tensor, scales) in stored_weights(tensors) {
        let width = tensor.shape.last().copied().unwrap_or(1);
        // A weight whose scales are read nowhere is imported nowhere.
        let imported = scales.is_some_and(|scales| match residency {
            // Every encoding with a resident element has a W4A16 one.
            Residency::Packed => held_storage(
                tensor.encoding,
                scales,
                width,
                ScaledActivations::Rounded,
                DType::F32,
                layout,
            )
            .is_some(),
            Residency::Projector => {
                scaled_source_element(tensor.encoding, scales, width).is_some()
            }
        });
        if !imported {
            *counts.entry(tensor.encoding.ggml_name()).or_default() += 1;
        }
    }
    if counts.is_empty() {
        return None;
    }
    let reason = UnsupportedReason::WeightTypes {
        types: counts
            .into_iter()
            .map(|(ggml_type, tensor_count)| WeightTypeCount {
                ggml_type: ggml_type.to_owned(),
                tensor_count,
            })
            .collect(),
    };
    let detail = format!(
        "{reason} have no import into the `{}` layout",
        layout.as_str()
    );
    Some(UnsupportedModel::reason(reason, detail))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An F8_E4M3 weight with its I8 `.scale` grid is admitted as planning
    /// holds it, the grid counted with its weight, on every backend's
    /// layout.
    #[test]
    fn a_grid_scaled_f8_weight_is_admitted_where_planning_holds_it() {
        use magnitude_artifacts::gguf::Encoding;
        let tensor = |name: &str, shape: Vec<u64>, encoding| TensorDescriptor {
            name: name.into(),
            shape,
            encoding,
            offset: 0,
            nbytes: 0,
        };
        let tensors = [
            tensor("blk.0.attn_q_b.weight", vec![64, 256], Encoding::F8E4M3),
            tensor("blk.0.attn_q_b.scale", vec![2, 8], Encoding::I8),
        ];
        for backend in seismic::BackendName::ALL {
            let layout = backend.resident_layout();
            let refused = unsupported_weights(&tensors, Residency::Packed, layout);
            assert!(refused.is_none(), "{backend:?} {refused:?}");
        }
    }

    #[test]
    fn context_rungs_and_served_contexts_share_one_half_step_ladder() {
        assert_eq!(
            context_rungs(262_144),
            vec![
                262_144, 196_608, 131_072, 98_304, 65_536, 49_152, 32_768, 24_576, 16_384, 12_288,
                8_192, 4_096,
            ]
        );
        assert_eq!(
            served_contexts(262_144),
            vec![262_144, 196_608, 131_072, 98_304, 65_536, 49_152, 32_768]
        );
        assert_eq!(
            served_contexts(1_048_576),
            vec![
                1_048_576, 786_432, 524_288, 393_216, 262_144, 196_608, 131_072, 98_304, 65_536,
                49_152, 32_768,
            ]
        );
        assert_eq!(served_contexts(40_960), vec![40_960, 32_768]);
        assert_eq!(
            context_rungs(40_960),
            vec![40_960, 32_768, 24_576, 16_384, 12_288, 8_192, 4_096]
        );
        assert_eq!(
            served_contexts(131_000),
            vec![131_000, 98_304, 65_536, 49_152, 32_768]
        );
        assert_eq!(served_contexts(SERVED_CONTEXT_FLOOR), vec![SERVED_CONTEXT_FLOOR]);
        assert_eq!(served_contexts(8_192), vec![8_192]);
        assert_eq!(context_rungs(8_192), vec![8_192, 4_096]);
        assert_eq!(context_rungs(4_096), vec![4_096]);
        assert_eq!(context_rungs(2_048), vec![2_048]);
        assert_eq!(served_contexts(u32::MAX).last(), Some(&SERVED_CONTEXT_FLOOR));
        assert_eq!(context_rungs(u32::MAX).last(), Some(&MINIMUM_CONTEXT_TOKENS));
        assert!(context_rungs(u32::MAX).windows(2).all(|pair| pair[0] > pair[1]));
        assert!(served_contexts(u32::MAX).windows(2).all(|pair| pair[0] > pair[1]));
    }

    /// The served tier is the largest that fits, found with the largest
    /// assessed first, then the smallest, then by bisection; a shortfall is
    /// the smallest tier's.
    #[test]
    fn the_served_tier_is_the_largest_that_fits() {
        for count in 1..=7usize {
            for first_fit in 0..=count {
                let mut assessed = Vec::new();
                let served = served_tier(count, |index| {
                    assessed.push(index);
                    Ok::<_, ()>(if index >= first_fit { Ok(index) } else { Err(index) })
                })
                .unwrap();
                match first_fit {
                    _ if first_fit == count => assert_eq!(served, Err(count - 1)),
                    _ => assert_eq!(served, Ok(first_fit)),
                }
                let mut once = assessed.clone();
                once.sort();
                once.dedup();
                assert_eq!(once.len(), assessed.len(), "no tier is assessed twice: {assessed:?}");
                assert!(assessed.len() <= 2 + count.next_power_of_two().trailing_zeros() as usize);
                match first_fit {
                    0 => assert_eq!(assessed, vec![0]),
                    _ if first_fit == count => assert_eq!(assessed, (0..count).filter(|i| *i == 0 || *i == count - 1).collect::<Vec<_>>()),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn select_served_tier_prefers_resident_at_or_above_64k_floor() {
        let tiers = served_contexts(1_048_576);
        assert_eq!(RESIDENT_AUTO_CONTEXT_FLOOR, 65_536);

        // Largest fitting tier is 1M streamed, 512K is resident -> picks 512K resident.
        let picked = select_served_tier(
            &tiers,
            |resident: &bool| *resident,
            |idx| Ok::<_, ()>(Ok::<_, ()>(tiers[idx] <= 524_288)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 524_288);
        assert!(picked.1);

        // Largest fitting tier is 1M streamed, 64K is resident -> picks 64K resident (at floor).
        let picked = select_served_tier(
            &tiers,
            |resident: &bool| *resident,
            |idx| Ok::<_, ()>(Ok::<_, ()>(tiers[idx] <= 65_536)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 65_536);
        assert!(picked.1);

        // Largest fitting tier is 256K streamed, only 48K/32K are resident (< 64K floor)
        // -> keeps 256K streamed instead of shrinking below 64K.
        let picked = select_served_tier(
            &tiers,
            |resident: &bool| *resident,
            |idx| {
                let t = tiers[idx];
                Ok::<_, ()>(if t > 262_144 { Err(t) } else { Ok(t <= 49_152) })
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 262_144);
        assert!(!picked.1);

        // Dense model that only fits at 48K/32K resident (nothing >= 64K fits at all)
        // -> still picks 48K resident.
        let picked = select_served_tier(
            &tiers,
            |resident: &bool| *resident,
            |idx| {
                let t = tiers[idx];
                Ok::<_, ()>(if t <= 49_152 { Ok(true) } else { Err(t) })
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 49_152);
        assert!(picked.1);

        // Model with native limit 48K (< 64K): 48K streamed vs 32K resident -> keeps 48K streamed.
        let small_tiers = served_contexts(49_152);
        let picked = select_served_tier(
            &small_tiers,
            |resident: &bool| *resident,
            |idx| Ok::<_, ()>(Ok::<_, ()>(small_tiers[idx] <= 32_768)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(small_tiers[picked.0], 49_152);
        assert!(!picked.1);

        // Elastic high-context bank that runs at Resident speed at short context
        // (`runs_resident_at_short_context() == true` at 1M) -> selects 1M directly!
        let picked = select_served_tier(
            &tiers,
            |resident_at_short_ctx: &bool| *resident_at_short_ctx,
            |_idx| Ok::<_, ()>(Ok::<_, ()>(true)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 1_048_576);
        assert!(picked.1);
    }

    /// Regression for Track 2 (Root Cause 4):
    /// `select_served_tier_ranked` and `select_auto_context_rung` must prefer
    /// a wholly `Resident` rung >= 64K (e.g. `128K Resident`) over a larger
    /// elastic `Streamed` bank rung (`512K` `short_context_resident`), while
    /// still selecting `512K` `short_context_resident` when no rung >= 64K
    /// fits wholly resident.
    #[test]
    fn select_served_tier_and_auto_context_prefer_wholly_resident_over_short_context_streamed() {
        let tiers = served_contexts(524_288);
        // (wholly_resident, short_context_resident)
        // Case 1: 512K & 256K are elastic short-context resident; 128K & 64K are wholly resident
        // -> picks 128K wholly resident instead of 512K elastic streamed.
        let picked = select_served_tier_ranked(
            &tiers,
            |&(whole, _)| whole,
            |&(_, short)| short,
            |&(_, short)| short,
            |idx| {
                let t = tiers[idx];
                Ok::<_, ()>(Ok::<_, ()>((t <= 131_072, true)))
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 131_072);
        assert!(picked.1.0, "must prefer 128K wholly resident over 512K elastic streamed");

        // Case 2: No rung >= 64K fits wholly resident (only <= 32K), while 512K
        // is elastic short-context resident -> selects 512K short-context resident!
        let picked = select_served_tier_ranked(
            &tiers,
            |&(whole, _)| whole,
            |&(_, short)| short,
            |&(_, short)| short,
            |idx| {
                let t = tiers[idx];
                Ok::<_, ()>(Ok::<_, ()>((t <= 32_768, true)))
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked.0], 524_288);
        assert!(picked.1.1, "must keep 512K short-context resident when no >=64K rung is wholly resident");

        // Case 3: `select_auto_context_rung` matches the exact same 3-tier priority.
        let mk_fit = |tokens: u32, whole: bool, short: bool| ContextRungAssessment {
            tokens,
            execution: ModelExecution::Fits {
                fit: ExecutionFit {
                    fit_context_tokens: tokens,
                    domains: Vec::new(),
                    breakdown: magnitude_executor::assessment::MemoryBreakdown {
                        weights_bytes: 16 << 30,
                        context_bytes: 0,
                        overhead_bytes: 0,
                    },
                    placement: magnitude_executor::assessment::ModelPlacement {
                        device_bytes: 16 << 30,
                        host_bytes: 0,
                        disk_bytes: 0,
                        lookup_disk_bytes: 0,
                    },
                    bank: None,
                    short_context_resident: short,
                },
                residency: if whole {
                    ModelResidency::Resident {
                        performance: Performance::Pending,
                    }
                } else {
                    ModelResidency::Streamed {
                        performance: Performance::Pending,
                        floor_performance: Performance::Pending,
                        shares: ExpertShares::new(
                            8,
                            96,
                            std::num::NonZeroU64::new(128).unwrap(),
                            magnitude_executor::assessment::ColdSource::File(
                                magnitude_executor::assessment::FileOnly::Unified,
                            ),
                        ),
                    }
                },
            },
            drafter: DrafterVerdict::None,
            mesh: None,
        };

        let rungs_with_128k_resident = vec![
            mk_fit(524_288, false, true),
            mk_fit(262_144, false, true),
            mk_fit(131_072, true, true),
            mk_fit(65_536, true, true),
        ];
        let selected = select_auto_context_rung(524_288, &rungs_with_128k_resident).unwrap();
        assert_eq!(selected.tokens, 131_072, "Auto must pick 128K Resident over 512K elastic Streamed");

        let rungs_only_short_resident = vec![
            mk_fit(524_288, false, true),
            mk_fit(262_144, false, true),
            mk_fit(131_072, false, true),
            mk_fit(65_536, false, true),
            mk_fit(32_768, true, true),
        ];
        let selected = select_auto_context_rung(524_288, &rungs_only_short_resident).unwrap();
        assert_eq!(selected.tokens, 524_288, "Auto must fall back to 512K short-context resident when no >=64K rung is wholly resident");
    }

    /// Partial-offload MoE `Auto` context selection (Tier 3:
    /// `ExecutionFit::preserves_streamed_bank_residency`):
    /// - On a 14 GiB live RTX 5080 running partial-offload Qwen4 35B-A3B EQ3
    ///   (1M trained context, ~11 GiB KV at 1M), `768K` fits on paper by
    ///   starving the expert bank to ~3 GiB VRAM, while `192K` keeps context
    ///   <= 20% of device capacity (`<= 2.8 GiB`) and preserves ~9.5 GiB of
    ///   resident GPU experts. Both `select_served_tier_ranked` and
    ///   `select_auto_context_rung` must pick `192K` instead of `768K`.
    /// - On a 96 GiB UMA host (`72 GiB` wired allocation domain), `1M` context
    ///   (~11 GiB <= 14.4 GiB = 20% of 72 GiB) preserves bank residency and
    ///   still selects `1M` (both for huge partial-offload MoEs and for
    ///   short-context-resident models).
    /// - When even `64K` exceeds 20% of a tiny device, Tier 4 falls back to
    ///   the largest fitting rung cleanly.
    #[test]
    fn partial_moe_auto_context_preserves_streamed_bank_residency_on_14g_gpu_and_keeps_1m_on_96g_uma() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let native_1m: u32 = 1_048_576;
        let tiers = served_contexts(native_1m);

        // Qwen4 35B-A3B hybrid attention KV + fixed recurrent state (~0.4 GiB + 11 KiB/tok).
        let qwen4_context_bytes = |tokens: u32| -> u64 {
            (400 * MIB) + u64::from(tokens) * 11 * 1024
        };
        let (_, stores) = multi_rtx3090_topology(1);
        let dev_store = stores[0];
        let mk_partial_fit = |tokens: u32, device_capacity: u64| -> ExecutionFit {
            let ctx = qwen4_context_bytes(tokens);
            let weights = 20 * GIB;
            let overhead = 512 * MIB;
            ExecutionFit {
                fit_context_tokens: tokens,
                domains: vec![magnitude_executor::assessment::DomainFit {
                    role: magnitude_executor::platform::DomainRole::Allocation,
                    domain: dev_store,
                    capacity_bytes: device_capacity,
                    required_bytes: device_capacity.min(ctx + overhead + 4 * GIB),
                    remaining_bytes: 0,
                }],
                breakdown: magnitude_executor::assessment::MemoryBreakdown {
                    weights_bytes: weights,
                    context_bytes: ctx,
                    overhead_bytes: overhead,
                },
                placement: magnitude_executor::assessment::ModelPlacement {
                    device_bytes: device_capacity.saturating_sub(ctx).saturating_sub(overhead),
                    host_bytes: weights.saturating_sub(device_capacity.saturating_sub(ctx)),
                    disk_bytes: 0,
                    lookup_disk_bytes: 0,
                },
                bank: None,
                short_context_resident: false,
            }
        };
        let mk_rung = |tokens: u32, device_capacity: u64, fits: bool| ContextRungAssessment {
            tokens,
            execution: if fits {
                ModelExecution::Fits {
                    fit: mk_partial_fit(tokens, device_capacity),
                    residency: ModelResidency::Streamed {
                        performance: Performance::Pending,
                        floor_performance: Performance::Pending,
                        shares: ExpertShares::new(
                            8,
                            96,
                            std::num::NonZeroU64::new(256).unwrap(),
                            magnitude_executor::assessment::ColdSource::File(
                                magnitude_executor::assessment::FileOnly::Unified,
                            ),
                        ),
                    },
                }
            } else {
                ModelExecution::DoesNotFit(ExecutionShortfall {
                    fit_context_tokens: tokens,
                    domains: Vec::new(),
                    limiting: dev_store,
                    deficit_bytes: std::num::NonZeroU64::new(1).unwrap(),
                })
            },
            drafter: DrafterVerdict::None,
            mesh: None,
        };

        // 1. 14 GiB RTX 5080 (20% = 2.8 GiB): 1M doesn't fit, 768K..=256K fit
        //    with bloated KV (> 2.8 GiB), 192K has ~2.55 GiB <= 2.8 GiB!
        let rtx5080_14g = 14 * GIB;
        assert!(!mk_partial_fit(786_432, rtx5080_14g).preserves_streamed_bank_residency());
        assert!(!mk_partial_fit(262_144, rtx5080_14g).preserves_streamed_bank_residency());
        assert!(mk_partial_fit(196_608, rtx5080_14g).preserves_streamed_bank_residency());
        assert!(mk_partial_fit(131_072, rtx5080_14g).preserves_streamed_bank_residency());

        let picked_5080 = select_served_tier_ranked(
            &tiers,
            |_| false,
            |fit: &ExecutionFit| fit.runs_resident_at_short_context(),
            |fit: &ExecutionFit| fit.preserves_streamed_bank_residency(),
            |idx| {
                let t = tiers[idx];
                if t > 786_432 {
                    Ok::<_, ()>(Err(()))
                } else {
                    Ok(Ok(mk_partial_fit(t, rtx5080_14g)))
                }
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            tiers[picked_5080.0], 196_608,
            "14 GiB RTX 5080 partial-offload Qwen4 must pick 192K instead of 768K"
        );

        let rungs_5080: Vec<_> = tiers
            .iter()
            .map(|&t| mk_rung(t, rtx5080_14g, t <= 786_432))
            .collect();
        let selected_5080 = select_auto_context_rung(native_1m, &rungs_5080).unwrap();
        assert_eq!(
            selected_5080.tokens, 196_608,
            "select_auto_context_rung must match select_served_tier_ranked (192K on 14 GiB RTX 5080)"
        );

        // 2. 96 GiB UMA host (72 GiB wired allocation domain; 20% = 14.4 GiB):
        //    1M context (~11.4 GiB <= 14.4 GiB) preserves bank residency -> keeps 1M!
        let uma_96g_wired = 72 * GIB;
        assert!(mk_partial_fit(native_1m, uma_96g_wired).preserves_streamed_bank_residency());
        let picked_uma = select_served_tier_ranked(
            &tiers,
            |_| false,
            |fit: &ExecutionFit| fit.runs_resident_at_short_context(),
            |fit: &ExecutionFit| fit.preserves_streamed_bank_residency(),
            |idx| Ok::<_, ()>(Ok::<_, ()>(mk_partial_fit(tiers[idx], uma_96g_wired))),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            tiers[picked_uma.0], native_1m,
            "96 GiB UMA host must keep full 1M context"
        );
        let rungs_uma: Vec<_> = tiers
            .iter()
            .map(|&t| mk_rung(t, uma_96g_wired, true))
            .collect();
        let selected_uma = select_auto_context_rung(native_1m, &rungs_uma).unwrap();
        assert_eq!(selected_uma.tokens, native_1m);

        // 3. Tiny 4 GiB GPU (20% = 819 MiB): even 64K (~1.09 GiB > 819 MiB)
        //    exceeds 20% -> Tier 4 falls back to the largest fitting rung (128K).
        let tiny_4g = 4 * GIB;
        assert!(!mk_partial_fit(65_536, tiny_4g).preserves_streamed_bank_residency());
        let picked_tiny = select_served_tier_ranked(
            &tiers,
            |_| false,
            |fit: &ExecutionFit| fit.runs_resident_at_short_context(),
            |fit: &ExecutionFit| fit.preserves_streamed_bank_residency(),
            |idx| {
                let t = tiers[idx];
                if t > 131_072 {
                    Ok::<_, ()>(Err(()))
                } else {
                    Ok(Ok(mk_partial_fit(t, tiny_4g)))
                }
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiers[picked_tiny.0], 131_072);
    }

    fn multi_rtx3090_topology(count: usize) -> (DeviceTopology, Vec<seismic::StoreId>) {
        let mut reports = seismic::fixtures::rtx3090_host();
        for i in 0..count {
            let mut uuid = seismic::fixtures::rtx3090_uuid();
            uuid[15] = uuid[15].wrapping_add(i as u8);
            reports.cuda.push(seismic::fixtures::rtx3090_cuda(uuid));
        }
        let topology = seismic::fixtures::topology(&reports);
        let stores: Vec<seismic::StoreId> = topology
            .executors()
            .iter()
            .filter(|ex| ex.backend() == seismic::BackendName::Cuda)
            .map(|ex| {
                ex.paths(seismic::Contract::DeviceOnly)
                    .first()
                    .and_then(|&id| topology.access_path(id))
                    .map(|p| p.store())
                    .expect("CUDA device has DeviceOnly store")
            })
            .collect();
        assert_eq!(stores.len(), count);
        (topology, stores)
    }

    /// Assert the exact `packages/acn-protocol/src/schemas/model-state.ts`
    /// `LocalModelMemorySchema` invariant on `(domains, breakdown)`.
    fn assert_memory_evidence_invariant(
        domains: &[magnitude_executor::assessment::DomainFit],
        breakdown: &magnitude_executor::assessment::MemoryBreakdown,
    ) {
        let mut unique_stores = Vec::with_capacity(domains.len());
        let mut total_required = 0u64;
        for domain in domains {
            assert!(
                !unique_stores.contains(&domain.domain),
                "duplicate memory domain {:?}",
                domain.domain
            );
            unique_stores.push(domain.domain);
            assert!(
                domain.required_bytes <= domain.capacity_bytes,
                "domain {:?} required {} > capacity {}",
                domain.domain,
                domain.required_bytes,
                domain.capacity_bytes
            );
            assert_eq!(
                domain.remaining_bytes,
                (domain.capacity_bytes - domain.required_bytes) as i64,
                "domain {:?} remaining_bytes must equal capacity - required",
                domain.domain
            );
            total_required = total_required
                .checked_add(domain.required_bytes)
                .expect("domain required_bytes sum must not overflow");
        }
        let breakdown_total = breakdown
            .checked_total()
            .expect("breakdown total must not overflow");
        assert_eq!(
            breakdown_total, total_required,
            "weights ({}) + context ({}) + overhead ({}) = {} != sum(domains.required_bytes) = {}",
            breakdown.weights_bytes,
            breakdown.context_bytes,
            breakdown.overhead_bytes,
            breakdown_total,
            total_required
        );
    }

    fn pcie_link_curve() -> magnitude_cost_model::LinkCurve {
        magnitude_cost_model::LinkCurve::single_regime(
            magnitude_cost_model::InterconnectKind::PcieP2p,
            25e-6,
            12e9,
            50e-6,
        )
    }

    fn rtx3090_cap(vram_bytes: u64) -> magnitude_cost_model::DeviceCapability {
        magnitude_cost_model::DeviceCapability::measured(820e9, 110e12, vram_bytes, 12e-6)
    }

    fn all_group_links(
        n: usize,
        link: magnitude_cost_model::LinkCurve,
    ) -> std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve> {
        let mut map = std::collections::BTreeMap::new();
        for k in 2..=n {
            map.insert((0..k).collect(), link);
        }
        map
    }

    /// Regression test for BUG-008: on `muse-glimmer` (~23.8 GB dense model,
    /// 3.56 GB KV at 131K context) across 4× RTX 3090 (25.006 GB each),
    /// deducting realistic per-rank runtime overhead before calling
    /// `solve_placement` prevents `FullModelOverlap` from falsely packing every
    /// GPU to 24.7 GB (98.9 GB total, 67.4 GB overlap), produces symmetric
    /// `[25, 25, 25, 25]` splits, and upholds the exact memory-evidence
    /// invariant.
    #[test]
    fn muse_glimmer_4x3090_reserves_overhead_avoids_false_full_overlap_and_holds_invariant() {
        const CAP: u64 = 25_006_000_000;
        const PER_RANK_OVERHEAD: u64 = 1_200_000_007; // intentionally non-divisible by 4
        const KV_BYTES: u64 = 3_561_000_000;

        let (_, stores) = multi_rtx3090_topology(4);
        let mut model = magnitude_cost_model::ModelGeometry::dense(
            6656,
            20_480,
            2,
            32,
            52,
            202_048,
            0.5625,
            256,
        );
        model.head_dim = Some(128);
        // Tune weight_bytes_per_elem so resident_weight_bytes() ≈ 23.828 GB.
        let scale = 23_828_000_000.0 / model.resident_weight_bytes() as f64;
        model.weight_bytes_per_elem *= scale;
        assert!(
            (model.resident_weight_bytes() as i64 - 23_828_000_000).abs() < 10_000_000,
            "expected ~23.828 GB resident weights, got {}",
            model.resident_weight_bytes()
        );

        let raw_caps = vec![rtx3090_cap(CAP); 4];
        let input = magnitude_cost_model::PlacementInput {
            devices: deduct_per_rank_overhead(&raw_caps, PER_RANK_OVERHEAD),
            group_links: all_group_links(4, pcie_link_curve()),
            model,
            target_kv_budget_bytes: KV_BYTES,
            workload: magnitude_cost_model::WorkloadPrior::default(),
        };
        let placement = magnitude_cost_model::solve_placement(&input)
            .expect("muse-glimmer must fit across 4x RTX 3090");
        assert_eq!(placement.active_devices.len(), 4);
        assert!(
            !placement.full_model_overlap_funded,
            "FullModelOverlap must NOT be funded when full weights + KV + overhead exceed 25 GB"
        );
        assert_eq!(
            placement.device_overlap_bytes,
            vec![0, 0, 0, 0],
            "homogeneous 4x RTX 3090 without FullModelOverlap must have zero overlap bytes"
        );
        assert_eq!(
            crate::planning::split_percents(&placement),
            vec![25, 25, 25, 25],
            "identical GPUs with shared measured costs must split symmetrically"
        );

        let rank_domains: Vec<(seismic::StoreId, u64)> = placement
            .active_devices
            .iter()
            .map(|&idx| (stores[idx], CAP))
            .collect();
        let rank_overheads = vec![PER_RANK_OVERHEAD; placement.active_devices.len()];
        let (domains, breakdown) =
            build_mesh_domains_and_breakdown(&placement, &rank_overheads, &rank_domains)
                .expect("mesh domains and breakdown must succeed");
        assert_memory_evidence_invariant(&domains, &breakdown);
        assert_eq!(breakdown.overhead_bytes, 4 * PER_RANK_OVERHEAD);
        for d in &domains {
            assert!(
                d.required_bytes < 12_000_000_000,
                "each RTX 3090 should need ~9 GB, not 24.7 GB; got {}",
                d.required_bytes
            );
        }
    }

    /// Verify the exact memory-evidence invariant across P = 1, 2, 3, 4 for:
    /// - resident dense placements (both sharded and FullModelOverlap-funded),
    /// - heterogeneous multi-GPU with non-zero FFN overlap band,
    /// - resident MoE (`ExpertOwned`) placements, and
    /// - streamed MoE placements (`streamed_experts = true`, `candidate_unique_slots > 0`).
    #[test]
    fn mesh_domains_and_breakdown_hold_memory_invariant_across_all_placement_modes() {
        const CAP: u64 = 25_000_000_000;
        const ODD_OVERHEAD: u64 = 1_000_000_007; // prime, never divisible by 2, 3, or 4

        let (_, stores) = multi_rtx3090_topology(4);
        let link = pcie_link_curve();

        // 1. P = 1, 2, 3, 4 resident dense placements (including prime overhead & FullModelOverlap).
        for p in 1..=4usize {
            let mut model = magnitude_cost_model::ModelGeometry::dense(
                4096,
                14_336,
                8,
                32,
                32,
                128_000,
                1.0,
                256,
            );
            // Make P=1 fit a smaller model and P>=2 exercise both sharded and overlap fits.
            if p >= 2 {
                model.layers = 64; // ~26 GB dense model -> forces multi-GPU on 25 GB cards
            }
            let raw_caps = vec![rtx3090_cap(CAP); p];
            let mut group_links = std::collections::BTreeMap::new();
            if p >= 2 {
                group_links.insert((0..p).collect(), link);
            }
            let input = magnitude_cost_model::PlacementInput {
                devices: deduct_per_rank_overhead(&raw_caps, ODD_OVERHEAD),
                group_links,
                model,
                target_kv_budget_bytes: 2_000_000_003,
                workload: magnitude_cost_model::WorkloadPrior::default(),
            };
            let placement = magnitude_cost_model::solve_placement(&input)
                .unwrap_or_else(|e| panic!("P={p} dense placement must succeed: {e}"));
            let rank_domains: Vec<(seismic::StoreId, u64)> = placement
                .active_devices
                .iter()
                .map(|&idx| (stores[idx], CAP))
                .collect();
            let rank_overheads = vec![ODD_OVERHEAD; placement.active_devices.len()];
            let (domains, breakdown) =
                build_mesh_domains_and_breakdown(&placement, &rank_overheads, &rank_domains)
                    .expect("dense placement domains/breakdown must succeed");
            assert_memory_evidence_invariant(&domains, &breakdown);
            assert_eq!(
                breakdown.overhead_bytes,
                placement.active_devices.len() as u64 * ODD_OVERHEAD
            );
        }

        // 2. Small model where FullModelOverlap genuinely fits WITH overhead reserved
        //    (rank 0 holds full weights + full 2 GB KV for single-GPU decode alongside
        //    multi-GPU prefill): device_overlap_bytes > 0 must appear in both domains
        //    and breakdown.weights_bytes.
        {
            let model = magnitude_cost_model::ModelGeometry::dense(
                4096,
                14_336,
                8,
                32,
                32,
                128_256,
                0.5625,
                256,
            ); // ~4.5 GB weights + 2 GB KV + 1 GB overhead <= 25 GB on rank 0
            let raw_caps = vec![
                magnitude_cost_model::DeviceCapability::measured(1792e9, 419e12, CAP, 10e-6);
                2
            ];
            let nvlink = magnitude_cost_model::LinkCurve::two_regime(
                magnitude_cost_model::InterconnectKind::NvLink,
                magnitude_cost_model::LINK_REGIME_CROSSOVER_BYTES,
                magnitude_cost_model::LinkRegime::new(22e-6, 12e9),
                magnitude_cost_model::LinkRegime::new(25e-6, 200e9),
                20e-6,
            );
            let mut group_links = std::collections::BTreeMap::new();
            group_links.insert(vec![0, 1], nvlink);
            let input = magnitude_cost_model::PlacementInput {
                devices: deduct_per_rank_overhead(&raw_caps, ODD_OVERHEAD),
                group_links,
                model,
                target_kv_budget_bytes: 2_000_000_000,
                workload: magnitude_cost_model::WorkloadPrior::default(),
            };
            let placement = magnitude_cost_model::solve_placement(&input)
                .expect("FullModelOverlap scenario must succeed");
            assert!(
                placement.full_model_overlap_funded,
                "expected FullModelOverlap to be funded when 4.5 GB weights + 2 GB KV + 1 GB overhead <= 25 GB"
            );
            assert!(
                placement.device_overlap_bytes.iter().copied().sum::<u64>() > 0,
                "expected non-zero device_overlap_bytes"
            );
            let rank_domains: Vec<(seismic::StoreId, u64)> = placement
                .active_devices
                .iter()
                .map(|&idx| (stores[idx], CAP))
                .collect();
            let rank_overheads = vec![ODD_OVERHEAD; placement.active_devices.len()];
            let (domains, breakdown) =
                build_mesh_domains_and_breakdown(&placement, &rank_overheads, &rank_domains)
                    .expect("FullModelOverlap domains/breakdown must succeed");
            assert_memory_evidence_invariant(&domains, &breakdown);
            let expected_weights: u64 = placement
                .device_weight_bytes
                .iter()
                .zip(&placement.device_overlap_bytes)
                .map(|(w, o)| w + o)
                .sum();
            assert_eq!(breakdown.weights_bytes, expected_weights);
        }

        // 3. Heterogeneous 2-GPU with non-zero FFN overlap band (different BW/FLOPS ratios).
        {
            let model = magnitude_cost_model::ModelGeometry::dense(
                5120,
                16_384,
                8,
                40,
                96,
                64_000,
                1.0,
                256,
            ); // ~28 GB -> 2 GPUs, cannot fit FullModelOverlap on 25 GB cards, exercises FFN overlap band
            let fast_bw =
                magnitude_cost_model::DeviceCapability::measured(1000e9, 60e12, CAP, 12e-6);
            let fast_flops =
                magnitude_cost_model::DeviceCapability::measured(450e9, 180e12, CAP, 12e-6);
            let raw_caps = vec![fast_bw, fast_flops];
            let mut group_links = std::collections::BTreeMap::new();
            group_links.insert(vec![0, 1], link);
            let input = magnitude_cost_model::PlacementInput {
                devices: deduct_per_rank_overhead(&raw_caps, ODD_OVERHEAD),
                group_links,
                model,
                target_kv_budget_bytes: 4_000_000_000,
                workload: magnitude_cost_model::WorkloadPrior::default(),
            };
            let placement = magnitude_cost_model::solve_placement(&input)
                .expect("heterogeneous FFN overlap scenario must succeed");
            assert!(!placement.is_single_device());
            assert!(!placement.full_model_overlap_funded);
            assert!(
                placement.device_overlap_bytes.iter().copied().sum::<u64>() > 0,
                "heterogeneous BW/FLOPS ratios should produce a funded FFN overlap band"
            );
            let rank_domains: Vec<(seismic::StoreId, u64)> = placement
                .active_devices
                .iter()
                .map(|&idx| (stores[idx], CAP))
                .collect();
            let rank_overheads = vec![ODD_OVERHEAD; placement.active_devices.len()];
            let (domains, breakdown) =
                build_mesh_domains_and_breakdown(&placement, &rank_overheads, &rank_domains)
                    .expect("heterogeneous domains/breakdown must succeed");
            assert_memory_evidence_invariant(&domains, &breakdown);
        }

        // 4. Resident MoE (ExpertOwned) across P = 2, 3, 4.
        for p in 2..=4usize {
            let mut model = magnitude_cost_model::ModelGeometry::dense(
                4096,
                0,
                8,
                32,
                32,
                64_000,
                0.5625,
                256,
            );
            model.moe = Some(magnitude_cost_model::MoeGeometry::resident(
                64, 4, 4096, 2048, 0.5625,
            ));
            let raw_caps = vec![rtx3090_cap(CAP); p];
            let mut group_links = std::collections::BTreeMap::new();
            group_links.insert((0..p).collect(), link);
            let input = magnitude_cost_model::PlacementInput {
                devices: deduct_per_rank_overhead(&raw_caps, ODD_OVERHEAD),
                group_links,
                model,
                target_kv_budget_bytes: 2_000_000_000,
                workload: magnitude_cost_model::WorkloadPrior::default(),
            };
            let placement = magnitude_cost_model::solve_placement(&input)
                .unwrap_or_else(|e| panic!("P={p} resident MoE placement must succeed: {e}"));
            let rank_domains: Vec<(seismic::StoreId, u64)> = placement
                .active_devices
                .iter()
                .map(|&idx| (stores[idx], CAP))
                .collect();
            let rank_overheads = vec![ODD_OVERHEAD; placement.active_devices.len()];
            let (domains, breakdown) =
                build_mesh_domains_and_breakdown(&placement, &rank_overheads, &rank_domains)
                    .expect("resident MoE domains/breakdown must succeed");
            assert_memory_evidence_invariant(&domains, &breakdown);
        }

        // 5. Streamed MoE placement (`streamed_experts = true` with spare-VRAM slots).
        {
            let mut model = magnitude_cost_model::ModelGeometry::dense(
                4096,
                10_240,
                8,
                32,
                40,
                64_000,
                0.5625,
                256,
            );
            let mut moe = magnitude_cost_model::MoeGeometry::resident(
                128, 8, 4096, 1536, 0.5625,
            );
            moe.streamed_experts = true;
            moe.candidate_unique_slots = 16;
            moe.unique_slot_seconds_saved = 1e-4;
            moe.hot_overlap_experts = 4;
            moe.hot_overlap_seconds_saved = 5e-5;
            model.moe = Some(moe);
            let raw_caps = vec![rtx3090_cap(CAP); 4];
            let mut group_links = std::collections::BTreeMap::new();
            group_links.insert(vec![0, 1, 2, 3], link);
            let input = magnitude_cost_model::PlacementInput {
                devices: deduct_per_rank_overhead(&raw_caps, ODD_OVERHEAD),
                group_links,
                model,
                target_kv_budget_bytes: 8_000_000_000,
                workload: magnitude_cost_model::WorkloadPrior::default(),
            };
            let placement = magnitude_cost_model::solve_placement(&input)
                .expect("streamed MoE placement must succeed");
            let rank_domains: Vec<(seismic::StoreId, u64)> = placement
                .active_devices
                .iter()
                .map(|&idx| (stores[idx], CAP))
                .collect();
            let rank_overheads = vec![ODD_OVERHEAD; placement.active_devices.len()];
            let (domains, breakdown) =
                build_mesh_domains_and_breakdown(&placement, &rank_overheads, &rank_domains)
                    .expect("streamed MoE domains/breakdown must succeed");
            assert_memory_evidence_invariant(&domains, &breakdown);
        }
    }

    /// `build_mesh_domains_and_breakdown` must reject duplicate domain stores
    /// (`uniqueDomains` invariant) and over-capacity placements by construction.
    #[test]
    fn mesh_domains_builder_rejects_duplicate_stores_and_over_capacity() {
        const CAP: u64 = 25_000_000_000;
        let (_, stores) = multi_rtx3090_topology(2);
        let model = magnitude_cost_model::ModelGeometry::dense(
            5120,
            16_384,
            8,
            40,
            60,
            64_000,
            1.0,
            256,
        );
        let raw_caps = vec![rtx3090_cap(CAP); 2];
        let mut group_links = std::collections::BTreeMap::new();
        group_links.insert(vec![0, 1], pcie_link_curve());
        let input = magnitude_cost_model::PlacementInput {
            devices: raw_caps,
            group_links,
            model,
            target_kv_budget_bytes: 2_000_000_000,
            workload: magnitude_cost_model::WorkloadPrior::default(),
        };
        let placement = magnitude_cost_model::solve_placement(&input).unwrap();
        assert_eq!(placement.active_devices.len(), 2);

        // Duplicate store ID must be rejected.
        assert!(
            build_mesh_domains_and_breakdown(
                &placement,
                &[1024, 1024],
                &[(stores[0], CAP), (stores[0], CAP)],
            )
            .is_none(),
            "duplicate StoreId must be rejected to enforce uniqueDomains"
        );
        // Over-capacity rank must be rejected.
        assert!(
            build_mesh_domains_and_breakdown(
                &placement,
                &[CAP, CAP],
                &[(stores[0], CAP), (stores[1], CAP)],
            )
            .is_none(),
            "rank requiring more than capacity must be rejected"
        );
    }

    #[test]
    fn same_device_model_matches_identical_rtx3090_peers() {
        let (topology, _) = multi_rtx3090_topology(4);
        let cudas: Vec<&seismic::Executor> = topology
            .executors()
            .iter()
            .filter(|ex| ex.backend() == seismic::BackendName::Cuda)
            .collect();
        assert_eq!(cudas.len(), 4);
        for peer in &cudas[1..] {
            assert!(
                crate::planning::same_device_model(cudas[0], peer),
                "identical RTX 3090 peers must share measured device capabilities"
            );
        }
        let cpu = topology
            .executors()
            .iter()
            .find(|ex| ex.backend() == seismic::BackendName::Cpu)
            .expect("host CPU executor");
        assert!(
            !crate::planning::same_device_model(cudas[0], cpu),
            "different backends must not share measured device capabilities"
        );
    }

    fn fixture_status(topology: &DeviceTopology) -> Status {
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
        Status {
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

    fn store_cuda_graph_cost(
        topology: &DeviceTopology,
        executor: &seismic::Executor,
        cache: &Path,
        graph: u64,
        launch: u64,
        granule: u64,
    ) {
        use seismic::measure::{Record, RecordStore, Timing};
        let identity = topology.executor_identity(executor.id()).unwrap();
        let records = KernelCache::measurement_records(cache);
        for (term, value) in [("graph", graph), ("launch", launch), ("granule", granule)] {
            let key = seismic::PointKey {
                subject: seismic::PointSubject::executor(&identity),
                kernels: Vec::new(),
                configuration: std::collections::BTreeMap::from([("graph_memory".into(), 1)]),
                point: std::collections::BTreeMap::from([(term.into(), 1)]),
            };
            RecordStore::store(
                &records,
                &key,
                &Record::Measured(Timing {
                    median: value as f64,
                    interval: None,
                    samples: 1,
                }),
            )
            .unwrap();
        }
    }

    fn two_gpu_structure(heterogeneous: bool) -> (Arc<AssessmentStructure>, seismic::Executor, seismic::Executor) {
        let mut fixture = seismic::fixtures::rtx3090_host();
        let gpu0_report = seismic::fixtures::rtx3090_cuda([0x10; 16]);
        let mut gpu1_report = seismic::fixtures::rtx3090_cuda([0x20; 16]);
        if heterogeneous {
            gpu1_report.name = "NVIDIA GeForce RTX 4090".into();
        }
        fixture.cuda.push(gpu0_report);
        fixture.cuda.push(gpu1_report);
        let topology = Arc::new(seismic::fixtures::topology(&fixture));
        let status = fixture_status(&topology);
        let cuda_execs: Vec<seismic::Executor> = topology
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Cuda)
            .cloned()
            .collect();
        assert_eq!(cuda_execs.len(), 2);
        let release = ReleaseRate::of_machine(None);
        let sel0 = platform::selected(
            &topology,
            &status,
            &release,
            cuda_execs[0].clone(),
            GraphPricing::Bound(seismic::unmeasured_graph_cost(seismic::BackendName::Cuda)),
        );
        let sel1 = platform::selected(
            &topology,
            &status,
            &release,
            cuda_execs[1].clone(),
            GraphPricing::Bound(seismic::unmeasured_graph_cost(seismic::BackendName::Cuda)),
        );
        let selectors = vec![sel0.info.selector(), sel1.info.selector()];
        let structure = Arc::new(AssessmentStructure {
            topology,
            status,
            device: DeviceRequest::Selector(sel0.info.selector()),
            device_selection: crate::options::DeviceSelection::Mesh(selectors),
            selected: sel0.clone(),
            devices: vec![sel0, sel1],
            release,
            policy: ModelPolicy::default(),
            service: crate::options::standard_service_limits(),
            served_context: None,
        });
        (structure, cuda_execs[0].clone(), cuda_execs[1].clone())
    }

    #[test]
    fn homogeneous_peer_shares_standing_measurements_and_graph_pricing() {
        let cache = tempfile::tempdir().unwrap();
        let (structure, gpu0, gpu1) = two_gpu_structure(false);
        assert!(crate::planning::same_device_model(&gpu0, &gpu1));

        // Store standing costs + graph memory ONLY for GPU 0.
        crate::execution::store_fixed_costs(&structure.topology, &gpu0, cache.path());
        store_cuda_graph_cost(&structure.topology, &gpu0, cache.path(), 92_663, 8_102, 2 << 20);

        // GPU 1 resolves GPU 0's graph pricing and standing measurements via peer sharing.
        let gpu1_graph =
            platform::graph_pricing(&structure.topology, &gpu1, Some(cache.path())).unwrap();
        assert_eq!(
            gpu1_graph,
            GraphPricing::Measured(seismic::GraphCost::Pooled {
                graph: 92_663,
                launch: 8_102,
                granule: 2 << 20,
            })
        );
        let gpu1_meas =
            stored_measurements(&structure.topology, &gpu1, cache.path(), cache.path());
        assert!(
            matches!(gpu1_meas, Measurements::Measured { .. }),
            "homogeneous peer GPU 1 must resolve GPU 0 standing measurements, never Pending"
        );
        // Runtime `load_measures` uses the same single-owner peer lookup.
        let records = KernelCache::measurement_records(cache.path());
        let (source, walked) =
            stored_executor_costs_or_peer(&structure.topology, &gpu1, &records);
        assert_eq!(source.id(), gpu0.id());
        assert!(
            matches!(priced_costs(walked), Priced::Measured(_)),
            "load_measures peer lookup on GPU 1 must resolve Measured costs from GPU 0"
        );

        // AssessmentStructure::stored refreshes graph_cost on BOTH devices and does not
        // falsely mark GPU 1 as needing a separate baseline measurement job.
        let setup = structure.stored(cache.path(), cache.path());
        assert_eq!(setup.structure.devices[0].graph_cost, gpu1_graph);
        assert_eq!(setup.structure.devices[1].graph_cost, gpu1_graph);
        assert!(matches!(setup.measurements, Measurements::Measured { .. }));
        assert_eq!(
            setup
                .structure
                .next_measurement_device(cache.path(), cache.path())
                .info
                .id(),
            gpu0.id()
        );
    }

    #[test]
    fn estimate_weight_bytes_per_elem_uses_resident_moe_weights_for_q2_iq3() {
        let def = magnitude_executor::fixtures::qwen4exp_fixture_definition();
        let geom_1 = crate::planning::model_geometry_from_definition(&def, 1.0);
        let elems = geom_1.resident_weight_bytes();
        assert!(elems > 0);
        for target_bpe in [0.25, 0.34, 0.43, 0.5625] {
            let total_bytes = (elems as f64 * target_bpe).round() as u64;
            let got = estimate_weight_bytes_per_elem(&def, total_bytes);
            assert!(
                (got - target_bpe).abs() < 0.01,
                "expected bpe ~{target_bpe}, got {got} (resident elems={elems})"
            );
        }
    }

    #[test]
    fn heterogeneous_secondary_gpu_remains_pending_and_is_selected_for_measurement() {
        let cache = tempfile::tempdir().unwrap();
        let (structure, gpu0, gpu1) = two_gpu_structure(true);
        assert!(!crate::planning::same_device_model(&gpu0, &gpu1));

        // Store standing costs + graph memory ONLY for GPU 0 (RTX 3090).
        crate::execution::store_fixed_costs(&structure.topology, &gpu0, cache.path());
        store_cuda_graph_cost(&structure.topology, &gpu0, cache.path(), 92_663, 8_102, 2 << 20);

        // GPU 1 (RTX 4090) must NOT inherit RTX 3090 measurements.
        let gpu1_meas =
            stored_measurements(&structure.topology, &gpu1, cache.path(), cache.path());
        assert!(
            matches!(gpu1_meas, Measurements::Pending(_)),
            "heterogeneous secondary GPU 1 must remain Pending until measured"
        );

        // AssessmentStructure::stored stays refining (`pending: true`) so ServiceMachine
        // keeps running and schedules GPU 1 next!
        let setup = structure.stored(cache.path(), cache.path());
        assert!(
            matches!(setup.measurements, Measurements::Measured { pending: true, .. }),
            "heterogeneous setup must stay refining while secondary GPU 1 is Pending"
        );
        assert_eq!(
            setup
                .structure
                .next_measurement_device(cache.path(), cache.path())
                .info
                .id(),
            gpu1.id(),
            "next_measurement_device must prioritize unmeasured heterogeneous GPU 1"
        );

        // Once GPU 1's standing costs are stored too, GPU 1 resolves Measured cleanly.
        crate::execution::store_fixed_costs(&structure.topology, &gpu1, cache.path());
        store_cuda_graph_cost(&structure.topology, &gpu1, cache.path(), 80_000, 7_500, 2 << 20);
        let gpu1_after =
            stored_measurements(&structure.topology, &gpu1, cache.path(), cache.path());
        assert!(matches!(gpu1_after, Measurements::Measured { .. }));
        let setup_after = structure.stored(cache.path(), cache.path());
        assert_eq!(
            setup_after.structure.devices[1].graph_cost,
            GraphPricing::Measured(seismic::GraphCost::Pooled {
                graph: 80_000,
                launch: 7_500,
                granule: 2 << 20,
            })
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn vulkan_with_cached_records_and_unrun_probes_stays_pending() {
        let cache = tempfile::tempdir().unwrap();
        let topology = seismic::fixtures::recorded::ryzen_7530u_windows();
        let gpu = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Vulkan)
            .expect("fixture Vulkan GPU")
            .clone();
        crate::execution::store_fixed_costs(&topology, &gpu, cache.path());
        let empty_probes = seismic::MemoryStore::default();
        let meas = stored_measurements_in(&topology, &gpu, cache.path(), cache.path(), &empty_probes);
        assert!(
            matches!(meas, Measurements::Measured { pending: true, .. }),
            "upgraded Vulkan host with cached records but unrun current-revision probes must remain pending so measure_job runs catalog.probe"
        );

        // If a floor-gating probe (e.g. compute_numerics) failed and is stored
        // at the current revision, stored_measurements_in immediately reports
        // Unavailable with the probe's diagnostic reason so multi-GPU
        // measurement does not deadlock retrying the disqualified GPU (#757).
        let failed_probes = seismic::MemoryStore::default();
        let identity = topology.executor_identity(gpu.id()).unwrap();
        seismic::store_vulkan_probes_for_test(
            &failed_probes,
            &identity,
            &[(
                "compute_numerics",
                seismic::device::ProbeResult::Unanswerable(
                    "gemv bfly row 0: got 0.0, expected 1.25 (16 mismatches)".into(),
                ),
            )],
        );
        let failed_meas =
            stored_measurements_in(&topology, &gpu, cache.path(), cache.path(), &failed_probes);
        match failed_meas {
            Measurements::Unavailable { reason } => {
                assert!(
                    reason.contains("compute_numerics") && reason.contains("gemv bfly row 0"),
                    "floor-probe-disqualified Vulkan GPU must preserve concrete diagnostic, got: {reason}"
                );
            }
            _ => panic!(
                "floor-probe-disqualified Vulkan GPU must resolve Unavailable with concrete diagnostic"
            ),
        }
    }

    #[test]
    fn post_norm_forms_are_mesh_eligible_and_unsupported_features_disable_mesh_pooling() {
        use magnitude_family_contracts::{OutputForm, RmsNorm, WeightDescriptor};

        let cache = tempfile::tempdir().unwrap();
        let (structure, gpu0, _gpu1) = two_gpu_structure(false);
        crate::execution::store_fixed_costs(&structure.topology, &gpu0, cache.path());
        let setup = structure.stored(cache.path(), cache.path());

        let base_def = magnitude_executor::fixtures::tiny_definition();
        let hidden = base_def.decoder.hidden;
        let norm = RmsNorm {
            weight: WeightDescriptor::stored("blk.0.post_attn_norm.weight", vec![hidden]),
            epsilon: 1e-6,
        };
        let supported_cases: [(&str, OutputForm); 3] = [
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

        for (label, output_form) in supported_cases {
            let mut def = base_def.clone();
            def.decoder.blocks[0].sublayers[0].output = output_form;
            assert_eq!(
                crate::planning::sharded_mesh_unsupported_feature(&def),
                None,
                "{label} must now be eligible for ShardedMeshExecutor multi-GPU pooling"
            );
        }

        // Qwen4Exp (LowRankGated HyperConnections + GatedDelta) is now eligible.
        let qwen4_def = magnitude_executor::fixtures::qwen4exp_fixture_definition();
        assert_eq!(
            crate::planning::sharded_mesh_unsupported_feature(&qwen4_def),
            None
        );

        // Genuinely unsupported feature (`ShortConv`) MUST still disable mesh
        // pooling and report an honest single-GPU fallback summary.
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
        assert_eq!(
            crate::planning::sharded_mesh_unsupported_feature(&def),
            Some(label)
        );
        let pkg = magnitude_executor::fixtures::streamed_experts_manifest(&def);
        let policy = ModelPolicy::default().resolve(&def).unwrap();
        let manifest = ExecutionManifest::new(
            pkg,
            def.clone(),
            policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(gpu0.selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let resident = crate::planning::plan_resident(&manifest, &structure.selected).unwrap();
        let forms = resident
            .floor_forms(&def, manifest.model.weight_bound, |draft| {
                StructuralCharge::of(&def, draft)
                    .map(|charge| (charge, ()))
                    .map_err(|error| {
                        magnitude_executor::PlanError::ResourcePlanning(format!("{error:?}"))
                    })
            })
            .unwrap();
        let prepared =
            magnitude_executor::assessment::prepare_execution_assessment(def, forms).unwrap();

        assert!(
            assess_mesh_pooled_fit(
                &prepared,
                &[2048],
                &setup.structure,
                &setup.measurements,
                &[0],
                1,
                true,
                None,
            )
            .is_none(),
            "{label} must never claim multi-GPU pooled fit"
        );

        let fit = ExecutionFit {
            fit_context_tokens: 2048,
            domains: Vec::new(),
            breakdown: magnitude_executor::assessment::MemoryBreakdown {
                weights_bytes: 16 << 20,
                context_bytes: 4 << 20,
                overhead_bytes: 4 << 20,
            },
            placement: magnitude_executor::assessment::ModelPlacement {
                device_bytes: 16 << 20,
                host_bytes: 0,
                disk_bytes: 0,
                lookup_disk_bytes: 0,
            },
            bank: None,
            short_context_resident: true,
        };
        let (summary, speedup) = evaluate_mesh_summary_for_fit(
            &prepared,
            &fit,
            &setup.structure,
            &setup.measurements,
        );
        let summary = summary.expect("single-GPU mesh summary must be produced");
        assert_eq!(summary.gpu_count, 1, "{label} must summarize as 1 GPU");
        assert!(summary.split_percents.is_empty(), "{label} must have empty split_percents");
        assert!(summary.gpu_split_bytes.is_empty(), "{label} must have empty gpu_split_bytes");
        assert!(speedup.is_none(), "{label} must not claim multi-GPU speedup");
        let reason = summary.single_gpu_reason.as_deref().unwrap_or("");
        assert!(
            reason.contains(label),
            "{label} fallback reason must name unsupported feature, got: {reason:?}"
        );
    }

    #[test]
    fn ergo_gated_post_norm_streamed_moe_admits_pooled_multi_gpu_when_single_gpu_fails() {
        use magnitude_family_contracts::{
            ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block,
            Decoder, DenseFfn, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection,
            FamilyId, FeedForwardUp, HeadNorm, HistoryRows, HistorySource, InputNorm,
            InputSemantics, MediaRowAttention, ModelDefinition, Operator, OutputForm,
            OutputProjection, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm,
            Rotary, RouteNormalization, RoutedFfn, RoutedInputBasis, Router, RouterInput,
            RowProducer, RowRounding, ScoreFunction, SharedExpert, SharedExpertGate, Sublayer,
            TokenDomain, ValueNorm, ValueSource, WeightDescriptor,
        };

        // 1. 4x 24 GB CUDA GPUs (96 GB total VRAM) + 256 GB host RAM: non-banked weights
        //    (~29.5 GB) exceed 1 GPU VRAM, and routed experts (~135 GB) exceed 4-GPU VRAM.
        let mut fixture = seismic::fixtures::linux_host(256u64 << 30);
        for i in 0u8..4 {
            let gpu = seismic::fixtures::rtx3090_cuda([0x30 + i; 16]);
            fixture.cuda.push(gpu);
        }
        let topology = Arc::new(seismic::fixtures::topology(&fixture));
        let mut status = fixture_status(&topology);
        status.sample.host.supply.free_beyond_target = 220i64 << 30;

        let cuda_execs: Vec<seismic::Executor> = topology
            .executors()
            .iter()
            .filter(|e| e.backend() == seismic::BackendName::Cuda)
            .cloned()
            .collect();
        assert_eq!(cuda_execs.len(), 4);
        let release = ReleaseRate::of_machine(None);
        let selected_devices: Vec<_> = cuda_execs
            .iter()
            .map(|ex| {
                platform::selected(
                    &topology,
                    &status,
                    &release,
                    ex.clone(),
                    GraphPricing::Bound(seismic::unmeasured_graph_cost(seismic::BackendName::Cuda)),
                )
            })
            .collect();
        let selectors: Vec<_> = selected_devices
            .iter()
            .map(|d| d.info.selector())
            .collect();
        let structure = Arc::new(AssessmentStructure {
            topology,
            status,
            device: DeviceRequest::Selector(selected_devices[0].info.selector()),
            device_selection: crate::options::DeviceSelection::Mesh(selectors),
            selected: selected_devices[0].clone(),
            devices: selected_devices,
            release,
            policy: ModelPolicy::default(),
            service: crate::options::standard_service_limits(),
            served_context: None,
        });

        let cache = tempfile::tempdir().unwrap();
        crate::execution::store_fixed_costs(&structure.topology, &cuda_execs[0], cache.path());
        store_cuda_graph_cost(
            &structure.topology,
            &cuda_execs[0],
            cache.path(),
            92_663,
            8_102,
            2 << 20,
        );
        let setup = structure.stored(cache.path(), cache.path());

        // 2. Construct an Ergo-architecture ModelDefinition (D=8192, L=64: 1 dense + 63 MoE,
        //    GatedPostNorm, Rht256, expert_output_norm, shared.output_norm, Plain ReluSquared)
        //    where non-banked weights (~29.5 GB) exceed 1x 20 GB GPU and routed experts (~135 GB)
        //    exceed 4x 20 GB = 80 GB VRAM, so ONLY pooled multi-GPU streamed MoE fits.
        let hidden = 8192u64;
        let heads = 64u64;
        let kv_heads = 8u64;
        let head_dim = 128u64;
        let vocab = 131_072u64;
        let dense_inter = 32_768u64;
        let experts = 32u64;
        let selected_experts = 8u64;
        let exp_inter = 2048u64;
        let shared_inter = 2048u64;
        let layers = 64u64;
        let rms = |name: String, shape: Vec<u64>| RmsNorm {
            weight: WeightDescriptor::stored(name, shape),
            epsilon: 1e-6,
        };

        let mut blocks = Vec::with_capacity(layers as usize);
        for l in 0..layers {
            let p = format!("blk.{l}.");
            let attn = Operator::Attention(Box::new(Attention {
                heads,
                kv_heads,
                width: head_dim,
                query: QueryProjection::Full(WeightDescriptor::stored(
                    format!("{p}attn_q.weight"),
                    vec![heads * head_dim, hidden],
                )),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::Rms(rms(format!("{p}attn_q_norm.weight"), vec![head_dim])),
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
                        key_norm: HeadNorm::Rms(rms(
                            format!("{p}attn_k_norm.weight"),
                            vec![head_dim],
                        )),
                        value_norm: ValueNorm::None,
                        domain: if l % 4 == 3 {
                            TokenDomain::Token
                        } else {
                            TokenDomain::Window { tokens: 1024 }
                        },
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
            }));
            let ffn = if l == 0 {
                Operator::DenseFfn(Box::new(DenseFfn {
                    intermediate: dense_inter,
                    up: FeedForwardUp::Plain {
                        activation: ActivationFunction::ReluSquared,
                        limit: None,
                        up: WeightDescriptor::stored(
                            format!("{p}ffn_up.weight"),
                            vec![dense_inter, hidden],
                        ),
                    },
                    down: WeightDescriptor::stored(
                        format!("{p}ffn_down.weight"),
                        vec![hidden, dense_inter],
                    ),
                }))
            } else {
                Operator::RoutedFfn(Box::new(RoutedFfn {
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
                        score: ScoreFunction::Sigmoid,
                        selection: ExpertSelection::TopK {
                            bias: Some(WeightDescriptor::stored(
                                format!("{p}exp_probs_b.bias"),
                                vec![experts],
                            )),
                            bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                        },
                        media_bias: None,
                        normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                        scale: 1.0,
                    },
                    expert_up: FeedForwardUp::Plain {
                        activation: ActivationFunction::ReluSquared,
                        limit: None,
                        up: WeightDescriptor::stored(
                            format!("{p}ffn_up_exps.rht256.weight"),
                            vec![experts, exp_inter, hidden],
                        ),
                    },
                    expert_down: WeightDescriptor::stored(
                        format!("{p}ffn_down_exps.rht256.weight"),
                        vec![experts, hidden, exp_inter],
                    ),
                    expert_scale: None,
                    expert_output_norm: Some(rms(
                        format!("{p}ffn_exp_out_norm.weight"),
                        vec![experts, hidden],
                    )),
                    input_basis: Some(RoutedInputBasis::Rht256 {
                        seed: 42,
                        layer: l as u32,
                    }),
                    latent: None,
                    shared: Some(SharedExpert {
                        intermediate: shared_inter,
                        up: FeedForwardUp::Plain {
                            activation: ActivationFunction::ReluSquared,
                            limit: None,
                            up: WeightDescriptor::stored(
                                format!("{p}ffn_up_shexp.weight"),
                                vec![shared_inter, hidden],
                            ),
                        },
                        down: WeightDescriptor::stored(
                            format!("{p}ffn_down_shexp.weight"),
                            vec![hidden, shared_inter],
                        ),
                        gate: SharedExpertGate::None,
                        output_norm: Some(rms(
                            format!("{p}ffn_shexp_out_norm.weight"),
                            vec![hidden],
                        )),
                        input_basis: None,
                    }),
                }))
            };
            blocks.push(Block {
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(rms(format!("{p}attn_norm.weight"), vec![hidden])),
                        op: attn,
                        post_conv: None,
                        output: OutputForm::GatedPostNorm {
                            norm: rms(format!("{p}post_attention_norm.weight"), vec![hidden]),
                            residual_scale: WeightDescriptor::stored(
                                format!("{p}post_attention_res_scale.weight"),
                                vec![hidden],
                            ),
                        },
                    },
                    Sublayer {
                        input: InputNorm::Rms(rms(format!("{p}ffn_norm.weight"), vec![hidden])),
                        op: ffn,
                        post_conv: None,
                        output: OutputForm::GatedPostNorm {
                            norm: rms(format!("{p}post_ffw_norm.weight"), vec![hidden]),
                            residual_scale: WeightDescriptor::stored(
                                format!("{p}post_ffw_res_scale.weight"),
                                vec![hidden],
                            ),
                        },
                    },
                ],
                transition: None,
            });
        }

        let def = ModelDefinition {
            family: FamilyId("ergo".into()),
            artifact_identity: magnitude_executor::fixtures::tiny_definition().artifact_identity,
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden,
                vocabulary: vocab,
                context_limit: 32_768,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: WeightDescriptor::stored(
                        "token_embd.weight",
                        vec![vocab, hidden],
                    ),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks,
                exit: ExitForm {
                    norm: ExitNorm::Rms(rms("output_norm.weight".into(), vec![hidden])),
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
        assert_eq!(
            crate::planning::sharded_mesh_unsupported_feature(&def),
            None,
            "Ergo GatedPostNorm + Rht256 must be mesh-eligible"
        );

        let pkg = magnitude_executor::fixtures::tiny_manifest(&def);
        let policy = ModelPolicy::default().resolve(&def).unwrap();
        let manifest = ExecutionManifest::new(
            pkg,
            def.clone(),
            policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(cuda_execs[0].selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let resident = crate::planning::plan_resident(&manifest, &structure.selected).unwrap();
        let forms = resident
            .floor_forms(&def, manifest.model.weight_bound, |draft| {
                StructuralCharge::of(&def, draft)
                    .map(|charge| (charge, ()))
                    .map_err(|error| {
                        magnitude_executor::PlanError::ResourcePlanning(format!("{error:?}"))
                    })
            })
            .unwrap();
        let prepared =
            magnitude_executor::assessment::prepare_execution_assessment(def, forms).unwrap();
        assert!(
            prepared.primary().draft.load().expert_bank().is_some(),
            "Ergo routed experts (~135 GB) must plan with an ExpertBank on 19.5 GB GPU"
        );

        // Resident-only multi-GPU pooling cannot fit ~165 GB in 4x 20 GB = 80 GB VRAM.
        assert!(
            assess_mesh_pooled_fit(
                &prepared,
                &[32_768],
                &setup.structure,
                &setup.measurements,
                &[0],
                1,
                false,
                None,
            )
            .is_none(),
            "100% resident multi-GPU must NOT falsely fit 165 GB into 80 GB VRAM"
        );

        // Streamed multi-GPU pooling MUST admit across >= 2 GPUs + HostTier RAM!
        let (fit, residency, summary) = assess_mesh_pooled_fit(
            &prepared,
            &[32_768],
            &setup.structure,
            &setup.measurements,
            &[0],
            1,
            true,
            None,
        )
        .expect("Ergo GatedPostNorm streamed MoE must admit pooled multi-GPU on 4x RTX A4500 + 256 GB RAM");

        assert!(
            matches!(residency, ModelResidency::Streamed { .. }),
            "expected Streamed residency, got {residency:?}"
        );
        assert!(
            summary.gpu_count >= 2 && summary.gpu_count <= 4,
            "expected 2..=4 active GPUs, got {}",
            summary.gpu_count
        );
        assert_eq!(fit.fit_context_tokens, 32_768);
        assert_eq!(
            fit.domains.len(),
            summary.gpu_count + 1,
            "expected N GPU domains + 1 Host RAM domain"
        );
        for d in &fit.domains {
            assert!(
                d.required_bytes <= d.capacity_bytes,
                "domain {:?} exceeded capacity ({} > {})",
                d.domain,
                d.required_bytes,
                d.capacity_bytes
            );
        }
        assert!(fit.placement.device_bytes > 0);
        assert!(fit.placement.host_bytes > 0);
        let bank_plan = fit.bank.expect("streamed pooled fit must populate ExpertBankPlan");
        assert!(bank_plan.host_slots > 0, "expected host_slots > 0 on 256 GB RAM machine");
        match residency {
            ModelResidency::Streamed { shares, .. } => {
                assert!(
                    matches!(
                        shares.cold(),
                        magnitude_executor::assessment::ColdSource::HostTier { slots, cache_bytes }
                        if *slots > 0 && *cache_bytes > 0
                    ),
                    "expected HostTier cold source on 256 GB RAM machine, got {:?}",
                    shares.cold()
                );
            }
            other => panic!("expected ModelResidency::Streamed, got {other:?}"),
        }
    }

    #[test]
    fn heterogeneous_multi_gpu_assessment_resolves_measured_secondary_gpu_costs() {
        let cache = tempfile::tempdir().unwrap();
        let (structure, gpu0, gpu1) = two_gpu_structure(true);
        assert!(!crate::planning::same_device_model(&gpu0, &gpu1));

        // Store distinct measured costs for BOTH heterogeneous GPUs in the kernel cache.
        crate::execution::store_fixed_costs(&structure.topology, &gpu0, cache.path());
        crate::execution::store_fixed_costs(&structure.topology, &gpu1, cache.path());

        let setup = structure.stored(cache.path(), cache.path());
        let (budget, per_rank_costs, links, _) =
            mesh_placement_context(&setup.structure, &setup.measurements)
                .expect("mesh placement context");
        assert_eq!(per_rank_costs.len(), 2);
        assert!(per_rank_costs[0].is_some(), "rank 0 must resolve measured costs");
        assert!(
            per_rank_costs[1].is_some(),
            "heterogeneous secondary GPU 1 must resolve measured costs from stored records"
        );

        let cost_refs: Vec<Option<&ExecutorCosts>> =
            per_rank_costs.iter().map(|c| c.as_deref()).collect();
        let def = magnitude_executor::fixtures::tiny_definition();
        let geom = crate::planning::model_geometry_from_definition(&def, 0.5625);
        let input = crate::planning::build_placement_input(crate::planning::PlacementInputParams {
            selected: &setup.structure.devices,
            budget: &budget,
            per_rank_overhead: &[128 << 20, 128 << 20],
            per_rank_rank0_overhead: None,
            per_rank_banked_overhead: None,
            per_rank_banked_rank0_overhead: None,
            per_rank_costs: &cost_refs,
            group_links: links,
            model: geom,
            target_kv_budget_bytes: 256 << 20,
            prefill_tokens: setup.structure.service.prefill_tokens() as u64,
            min_streamed_bank_bytes: None,
        });
        assert_eq!(input.devices.len(), 2);
        assert!(input.devices[0].is_measured());
        assert!(
            input.devices[1].is_measured(),
            "heterogeneous rank 1 DeviceCapability must be RateSource::Measured"
        );
        assert_eq!(
            input.devices[0].vram_available_bytes,
            budget.devices[0].available - (128 << 20)
        );
        assert_eq!(
            input.devices[1].vram_available_bytes,
            budget.devices[1].available - (128 << 20)
        );
    }

    #[test]
    fn pooled_streamed_mesh_pricing_does_not_double_count_hit_rate_or_scale_floor() {
        use magnitude_cost_model::ReadLine;

        // 1. 2x 24 GB homogeneous CUDA GPUs with synthetic measured executor costs AND
        //    measured streamed figures so `streamed_performance_pair` produces real numeric
        //    estimates without requiring host NVRTC.
        let cache = tempfile::tempdir().unwrap();
        let (structure, gpu0, _gpu1) = two_gpu_structure(false);
        let costs = Arc::new(magnitude_executor::assessment::synthetic::costs());
        let records = Arc::new(Vec::new());
        let streamed_figures = StreamedFigures {
            read: ReadLine::new(50e-6, 1.0 / 3e9).expect("read line"),
            memory: Some(1.0 / 24e9),
            site: None,
            convert: Some(1.0 / 100e9),
            transfer: Some(ReadLine::new(10e-6, 1.0 / 12e9).expect("transfer line")),
            routed_zerocopy: None,
            sm_pull_bulk: None,
            transfer_stall_share: None,
            tier_copy: None,
        };
        let measurements = Measurements::Measured {
            costs,
            records,
            pending: false,
            streamed: Priced::Measured(streamed_figures),
        };

        // 2. Build a 16-layer 64-expert MoE (~1.7 GB non-bank weights, ~49 GB routed experts)
        //    so 1x 24 GB GPU streams (~22/64 experts) and 2x 24 GB GPUs pool (~45/64 experts)
        //    with `floor < 1-GPU slots < pooled_slots < 64`.
        use magnitude_family_contracts::{
            ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block,
            Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId,
            FeedForwardUp, HeadNorm, HistoryRows, HistorySource, InputNorm, InputSemantics,
            MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection,
            ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
            RouteNormalization, RoutedFfn, Router, RouterInput, RowProducer, RowRounding,
            ScoreFunction, Sublayer, TokenDomain, ValueNorm, ValueSource, WeightDescriptor,
        };
        let hidden = 4096u64;
        let heads = 32u64;
        let kv_heads = 4u64;
        let head_dim = 128u64;
        let vocab = 32_768u64;
        let experts = 64u64;
        let selected_experts = 8u64;
        let exp_inter = 2048u64;
        let rms = |name: String, width: u64| RmsNorm {
            weight: WeightDescriptor::stored(name, vec![width]),
            epsilon: 1e-6,
        };
        let mut blocks = Vec::with_capacity(16);
        for l in 0..16u64 {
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
        let def = ModelDefinition {
            family: FamilyId("pooled-streamed-test".into()),
            artifact_identity: magnitude_executor::fixtures::tiny_definition().artifact_identity,
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden,
                vocabulary: vocab,
                context_limit: 8192,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: WeightDescriptor::stored(
                        "token_embd.weight",
                        vec![vocab, hidden],
                    ),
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
        let pkg = magnitude_executor::fixtures::tiny_manifest(&def);
        let policy = ModelPolicy::default().resolve(&def).unwrap();
        let manifest = ExecutionManifest::new(
            pkg,
            def.clone(),
            policy,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(gpu0.selector()),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let resident = crate::planning::plan_resident(&manifest, &structure.selected).unwrap();
        let forms = resident
            .floor_forms(&def, manifest.model.weight_bound, |draft| {
                StructuralCharge::of(&def, draft)
                    .map(|charge| (charge, ()))
                    .map_err(|error| {
                        magnitude_executor::PlanError::ResourcePlanning(format!("{error:?}"))
                    })
            })
            .unwrap();
        let prepared =
            magnitude_executor::assessment::prepare_execution_assessment(def, forms).unwrap();
        let primary = prepared.primary();
        let bank = primary
            .draft
            .load()
            .expert_bank()
            .expect("streamed_experts_definition plans with an ExpertBank");
        let tier = 2048u32;
        let pricing = structure.selected.graph_cost;
        let charge = primary
            .structure
            .charge_at_context_with_pricing(prepared.definition(), u64::from(tier), &primary.draft, pricing)
            .unwrap();
        let total_weights = primary
            .draft
            .load()
            .weight_placement()
            .unwrap();
        let total_stored = total_weights
            .held
            .saturating_add(total_weights.host)
            .saturating_add(total_weights.streamed)
            .saturating_add(total_weights.tables);

        let (budget, per_rank_costs, links, interconnect) =
            mesh_placement_context(&structure, &measurements).expect("mesh context");
        let cost_refs: Vec<Option<&ExecutorCosts>> =
            per_rank_costs.iter().map(|c| c.as_deref()).collect();
        let mut model =
            crate::planning::model_geometry_from_load(prepared.definition(), primary.draft.load());
        if let Some(moe) = model.moe.as_mut() {
            moe.streamed_experts = true;
            moe.allow_streamed_experts = true;
            moe.streamed_transfer_bytes_per_sec = 12e9;
        }
        let per_rank_overhead = charge
            .device_overhead_bytes(&structure.topology, &structure.selected.info)
            .unwrap_or(0);
        let min_bank_floor = bank
            .floor_allocation_bytes(&structure.topology, &structure.selected.info)
            .unwrap_or(0);
        let input = crate::planning::build_placement_input(crate::planning::PlacementInputParams {
            selected: &structure.devices,
            budget: &budget,
            per_rank_overhead: &[per_rank_overhead; 2],
            per_rank_rank0_overhead: None,
            per_rank_banked_overhead: Some(&[per_rank_overhead; 2]),
            per_rank_banked_rank0_overhead: None,
            per_rank_costs: &cost_refs,
            group_links: links,
            model: model.clone(),
            target_kv_budget_bytes: charge.state_bytes,
            prefill_tokens: structure.service.prefill_tokens() as u64,
            min_streamed_bank_bytes: Some(min_bank_floor),
        });
        let mut placement =
            magnitude_cost_model::solve_placement(&input).expect("2-GPU streamed placement");
        assert_eq!(placement.active_devices.len(), 2);
        // Set a pronounced steady-state single/multi ratio (1.8x) so any double-counting
        // or steady-state scaling of `floor_performance` is unmistakably exposed.
        placement.break_even.single_gpu_decode_seconds = 0.090;
        placement.break_even.multi_gpu_decode_seconds = 0.050;

        let (fit, residency, summary) = build_pooled_streamed_mesh_fit(
            &prepared,
            tier,
            &charge,
            &[per_rank_overhead; 2],
            min_bank_floor,
            total_stored,
            bank,
            &model,
            &placement,
            &budget,
            &structure,
            &measurements,
            interconnect,
            &[0, 1024],
            1,
            None,
        )
        .expect("build_pooled_streamed_mesh_fit");
        assert_eq!(summary.gpu_count, 2);
        let pooled_bank = fit.bank.clone().expect("pooled bank populated");
        let (perf, floor_perf, shares) = match residency {
            ModelResidency::Streamed {
                performance,
                floor_performance,
                shares,
            } => (performance, floor_performance, shares),
            other => panic!("expected Streamed residency, got {other:?}"),
        };

        // Ground-truth single evaluation on `pooled_bank` with ZERO extra `factor` multiplier.
        let request = AssessmentRequest {
            context_limit: tier,
            performance_depths: vec![0, 1024],
            release: structure.release,
            sequences: 1,
        };
        let held_steady = pooled_bank.held_slots_runtime(shares.slots(), pooled_bank.host_slots);
        let held_floor = pooled_bank.held_slots_runtime(shares.floor(), pooled_bank.host_slots);
        let (expected_perf, expected_floor) = streamed_performance_pair(
            &measurements,
            &prepared,
            &pooled_bank,
            &request,
            fit.placement.lookup_disk_bytes,
            |_depth| Ok(Some([held_steady.clone(), held_floor.clone()])),
            None,
        )
        .expect("ground truth streamed_performance_pair");

        let extract_tps = |p: &Performance| -> Vec<f64> {
            match p {
                Performance::Estimated(samples) => {
                    assert!(!samples.is_empty(), "expected non-empty estimated samples");
                    samples.iter().map(|s| s.tokens_per_second).collect()
                }
                other => panic!("expected Performance::Estimated, got {other:?}"),
            }
        };
        let got_tps = extract_tps(&perf);
        let exp_tps = extract_tps(&expected_perf);
        let got_floor_tps = extract_tps(&floor_perf);
        let exp_floor_tps = extract_tps(&expected_floor);

        for (got, exp) in got_tps.iter().zip(&exp_tps) {
            assert!(
                (*got - *exp).abs() < 1e-9,
                "build_pooled_streamed_mesh_fit double-counted steady speed: got={got}, expected={exp}"
            );
        }
        for (got, exp) in got_floor_tps.iter().zip(&exp_floor_tps) {
            assert!(
                (*got - *exp).abs() < 1e-9,
                "build_pooled_streamed_mesh_fit wrongly scaled floor_performance: got={got}, expected={exp}"
            );
        }

        // 3. Verify `upgrade_streamed_fit_to_mesh` shares the exact same single-owner pricing
        //    (no double-counting and unscaled `floor_performance`).
        let mut upgraded_fit = ExecutionFit {
            fit_context_tokens: tier,
            domains: fit.domains.clone(),
            breakdown: fit.breakdown,
            placement: fit.placement,
            bank: Some(bank.clone()),
            short_context_resident: false,
        };
        let mut upgraded_residency = ModelResidency::Streamed {
            performance: Performance::Pending,
            floor_performance: Performance::Pending,
            shares: ExpertShares::of(bank),
        };
        let upgrade_summary = upgrade_streamed_fit_to_mesh(
            &prepared,
            &mut upgraded_fit,
            &mut upgraded_residency,
            &structure,
            &measurements,
            &request,
            None,
        )
        .expect("upgrade_streamed_fit_to_mesh");
        assert_eq!(upgrade_summary.gpu_count, 2);
        let upgraded_bank = upgraded_fit.bank.as_ref().expect("upgraded fit bank");
        let (up_perf, up_floor_perf, up_shares) = match &upgraded_residency {
            ModelResidency::Streamed {
                performance,
                floor_performance,
                shares,
            } => (performance, floor_performance, shares),
            other => panic!("expected Streamed residency after upgrade, got {other:?}"),
        };
        let up_held_steady =
            upgraded_bank.held_slots_runtime(up_shares.slots(), upgraded_bank.host_slots);
        let up_held_floor =
            upgraded_bank.held_slots_runtime(up_shares.floor(), upgraded_bank.host_slots);
        let (exp_up_perf, exp_up_floor) = streamed_performance_pair(
            &measurements,
            &prepared,
            upgraded_bank,
            &request,
            upgraded_fit.placement.lookup_disk_bytes,
            |_depth| Ok(Some([up_held_steady.clone(), up_held_floor.clone()])),
            None,
        )
        .expect("ground truth upgrade streamed_performance_pair");
        assert_eq!(extract_tps(up_perf), extract_tps(&exp_up_perf));
        assert_eq!(extract_tps(up_floor_perf), extract_tps(&exp_up_floor));

        // 4. Verify `scale_residency_speed` never scales `floor_performance`.
        let before_floor = extract_tps(up_floor_perf);
        let before_steady = extract_tps(up_perf);
        scale_residency_speed(&mut upgraded_residency, 2.0);
        if let ModelResidency::Streamed {
            performance,
            floor_performance,
            ..
        } = &upgraded_residency
        {
            assert_eq!(extract_tps(floor_performance), before_floor);
            for (after, before) in extract_tps(performance).iter().zip(&before_steady) {
                assert!((*after - 2.0 * *before).abs() < 1e-9);
            }
        }
    }
}
